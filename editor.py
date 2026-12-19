import os
import re
import time
from character_bible import STYLE_PRESETS, generate_bible
from llm import generate_structured
from narration_generator import project_voice
from pipeline import load_state, save_state, list_versions
from languages import DEFAULT_LANGUAGE, language_name
from pydantic import BaseModel
from scene_breakdown import Scene, scene_rules, estimate_duration_seconds, missing_phrases
from performance import checked_performance, DELIVERY_CUES, strip_stage_directions
from languages import words_per_minute

POLLEN_PER_IMAGE = 0.005

EDIT_INSTRUCTION = """You edit an existing documentary, given as its list of scenes, to follow the user's request.

Return the COMPLETE new scene list in order. For every scene set "source_scene_id":
- the scene_id of the old scene it keeps or modifies, or
- 0 for a brand-new scene.

Make only the changes the request needs. Copy every scene the request does not affect EXACTLY, character for character (narration_text, visual_description, shot_type, characters, location), with its source_scene_id. A focused request should touch only a few scenes; a broad request ("make it about X", "change the whole tone") may rewrite many or all of them - follow what is asked.
Keep the six-beat structure (HOOK, SETUP, RISE, EVIDENCE, REVEAL, REFLECTION) and keep the total length roughly the same unless the user asks otherwise. Narration stays in {language}, in the same voice and tone. Reuse existing character and location names exactly; add new names only for genuinely new people or places.

These scene rules still apply:
"""


class EditedScene(Scene):
    source_scene_id: int


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _same_visual(a: dict, b: dict) -> bool:
    return (_norm(a["visual_description"]) == _norm(b["visual_description"])
            and a["shot_type"] == b["shot_type"]
            and sorted(a.get("characters", [])) == sorted(b.get("characters", []))
            and sorted(a.get("young_characters", [])) == sorted(b.get("young_characters", []))
            and a.get("location") == b.get("location"))


def script_from_scenes(scenes: list) -> str:
    """Readable script rebuilt from the scenes, grouped under beat headings."""
    blocks, beat, lines = [], None, []
    for s in scenes:
        if s["beat"] != beat:
            if lines:
                blocks.append(f"**{beat}**\n\n" + " ".join(lines))
            beat, lines = s["beat"], []
        lines.append(s["narration_text"].strip())
    if lines:
        blocks.append(f"**{beat}**\n\n" + " ".join(lines))
    return "\n\n".join(blocks)


def plan_edit(scenes: list, instruction: str, language: str = DEFAULT_LANGUAGE, style_choice: str = None) -> list:
    """One Gemini call: the full new scene list, each tagged with the old scene it came from."""
    lines = [
        f"[{s['scene_id']}] beat={s['beat']} shot={s['shot_type']} characters={s.get('characters', [])} "
        f"location={s.get('location')}\n  narration: {s['narration_text']}\n  visual: {s['visual_description']}"
        for s in scenes
    ]
    prompt = "CURRENT SCENES:\n" + "\n".join(lines) + f"\n\nUSER'S REQUEST: {instruction.strip()}"
    rules = EDIT_INSTRUCTION.replace("{language}", language_name(language)) + scene_rules(language, style_choice)
    planned = generate_structured(prompt, rules, list[EditedScene], label="Edit plan")
    if not planned:
        raise RuntimeError("Edit plan came back empty")
    return planned


def diff_versions(src: dict, planned: list, style_changed: bool) -> tuple:
    """Decides, in code, what can be reused from the source version.
    Returns (scenes, images, narration, summary) for the new version."""
    old_by_id = {s["scene_id"]: s for s in src["scenes"]}
    old_images, old_narration = src.get("images", {}), src.get("narration", {})
    scenes, images, narration = [], {}, {}
    used_sources, new_image_ids, new_audio_ids, added = set(), [], [], 0

    for i, planned_scene in enumerate(planned, start=1):
        scene = dict(planned_scene)
        source_id = scene.pop("source_scene_id", 0)
        scene["scene_id"] = i
        scene["duration_seconds"] = estimate_duration_seconds(scene["narration_text"], src.get("language", DEFAULT_LANGUAGE))
        old = old_by_id.get(source_id) if source_id not in used_sources else None
        if old:
            used_sources.add(source_id)
        else:
            added += 1

        same_words = old and _norm(scene["narration_text"]) == _norm(old["narration_text"])
        # Unchanged lines keep the performance their audio was recorded with; new ones are checked
        scene["performance_text"] = old.get("performance_text", "") if same_words else checked_performance(scene)
        audio = old_narration.get(source_id) or {}
        if same_words and audio.get("path") and os.path.exists(audio["path"]):
            narration[i] = dict(audio)
        else:
            new_audio_ids.append(i)

        image = old_images.get(source_id) or {}
        if old and not style_changed and _same_visual(scene, old) \
                and image.get("path") and os.path.exists(image["path"]):
            images[i] = dict(image)
        else:
            new_image_ids.append(i)

        scenes.append(scene)

    summary = {
        "scenes": len(scenes),
        "added": added,
        "removed": len(old_by_id) - len(used_sources),
        "new_image_scenes": new_image_ids,
        "new_audio_scenes": new_audio_ids,
        "unchanged": sum(1 for i in range(1, len(scenes) + 1) if i in images and i in narration),
        "style_changed": style_changed,
    }
    return scenes, images, narration, summary


def _merge_new_names(bible: dict, scenes: list, script: str, style_choice: str) -> dict:
    """Adds bible entries for characters/locations that only appear in the edit, leaving
    existing entries (and their reference sheets) untouched so people stay consistent."""
    known_chars = {c["name"] for c in bible["characters"]}
    known_locs = {l["name"] for l in bible["locations"]}
    new_chars = sorted({c for s in scenes for c in s.get("characters", [])} - known_chars)
    new_locs = sorted({s["location"] for s in scenes if s.get("location")} - known_locs)
    if not new_chars and not new_locs:
        return bible
    stub_scenes = [{"characters": [c], "location": ""} for c in new_chars] + \
                  [{"characters": [], "location": l} for l in new_locs]
    extra = generate_bible(script, stub_scenes, style_choice)
    bible["characters"] += [c for c in extra["characters"] if c["name"] in new_chars]
    bible["locations"] += [l for l in extra["locations"] if l["name"] in new_locs]
    return bible


def create_version(root: str, from_dir: str, instruction: str, style_choice: str = None) -> str:
    """Plans an edit of `from_dir` and writes it as the next version under `root`.
    Nothing is generated yet - the new version reuses every unchanged image and narration
    line, so running it only spends credits on what actually changed."""
    if not instruction.strip() and not style_choice:
        raise ValueError("Describe what should change, or pick a new style.")
    src = load_state(from_dir)
    style_choice = style_choice or src["style_choice"]
    style_changed = style_choice != src["style_choice"]

    language = src.get("language", DEFAULT_LANGUAGE)
    planned = plan_edit(src["scenes"], instruction or f"Keep the story; the visual style changes to {style_choice}.",
                        language, style_choice)
    scenes, images, narration, summary = diff_versions(src, planned, style_changed)
    script = script_from_scenes(scenes)

    if style_changed:
        bible = generate_bible(script, scenes, style_choice)  # fresh look - new reference sheets too
    else:
        bible = _merge_new_names(dict(src["bible"]), scenes, script, style_choice)

    number = max(load_state(v).get("version", 1) for v in list_versions(root)) + 1
    version_dir = os.path.join(root, "versions", f"v{number}")
    os.makedirs(version_dir, exist_ok=True)
    save_state(version_dir, {
        "topic": src["topic"],
        "language": language,
        "voice_id": project_voice(src),
        "style_choice": style_choice,
        "script": script,
        "seed": src["seed"],
        "scenes": scenes,
        "bible": bible,
        "images": images,
        "narration": narration,
        # A text-only edit has no new images to review
        "images_approved": not summary["new_image_scenes"],
        "version": number,
        "parent": from_dir,
        "edit_instruction": instruction.strip(),
        "created_at": time.strftime("%Y-%m-%d %H:%M"),
        "edit_summary": summary,
    })
    return version_dir


REVOICE_INSTRUCTION = """You put a NEW narration script onto an existing video whose pictures are already drawn.
You get the video's scenes in order (what each picture shows and what used to be said over it) and the new script.

Return exactly one item per existing scene, same order, same scene_id. Split the new script across them:
- Use EVERY word of the new script exactly once, unchanged and in its original order. Never drop, add or reword anything - asides and jokes included.
- Cut only between sentences or clear phrases, and give each scene the part of the new script that best fits its picture while keeping the order.
- Keep each part roughly as long as the old narration of that scene (about {min_words}-{max_words} words), so the pictures keep a natural pace.
- narration_text: that part with the beat headings and [PAUSE] markers removed.
- performance_text: the same words plus the script's [PAUSE] / [PAUSE-SHORT] markers where they were (add one where a punchline needs a beat), and at most two delivery cues from this list: {cues}. No other changes.
"""


class RevoicedScene(BaseModel):
    scene_id: int
    narration_text: str
    performance_text: str


def _fit_script(scenes: list, script: str, language: str) -> list:
    wpm = words_per_minute(language)
    rules = REVOICE_INSTRUCTION.replace("{min_words}", str(round(wpm * 4 / 60))) \
        .replace("{max_words}", str(round(wpm * 13 / 60))) \
        .replace("{cues}", " ".join(f"[{c}]" for c in DELIVERY_CUES))
    lines = "\n".join(f"[{s['scene_id']}] picture: {s['visual_description']}\n    old narration: {s['narration_text']}"
                      for s in scenes)
    prompt = f"EXISTING SCENES ({len(scenes)}):\n{lines}\n\nNEW SCRIPT:\n{script}"
    fitted, missing = None, None
    for attempt in range(2):
        extra = "" if not missing else ("\n\nIMPORTANT: a previous attempt dropped these words - every word must be used: "
                                        + " | ".join(missing))
        result = generate_structured(prompt + extra, rules, list[RevoicedScene], label="Re-voice plan")
        if len(result) != len(scenes):
            missing = [f"(returned {len(result)} scenes, need exactly {len(scenes)})"]
            continue
        missing = missing_phrases(script, result)
        fitted = result
        if not missing:
            break
    if fitted is None:
        raise RuntimeError(f"Couldn't fit the script onto {len(scenes)} scenes - try again")
    if missing:
        print(f"Re-voice still misses: {missing}")
    return fitted


def revoice_version(root: str, from_dir: str, new_script: str) -> str:
    """A new version with every image kept and the narration replaced by a new script, split across
    the existing scenes. Nothing is generated yet; running it only records narration and renders."""
    if not new_script.strip():
        raise ValueError("Paste the new script first.")
    src = load_state(from_dir)
    language = src.get("language", DEFAULT_LANGUAGE)
    fitted = _fit_script(src["scenes"], strip_stage_directions(new_script), language)

    scenes = []
    for old, new in zip(src["scenes"], fitted):
        scene = {**old, "narration_text": new["narration_text"].strip(), "performance_text": new["performance_text"]}
        scene["performance_text"] = checked_performance(scene)
        scene["duration_seconds"] = estimate_duration_seconds(scene["narration_text"], language)
        scenes.append(scene)

    number = max(load_state(v).get("version", 1) for v in list_versions(root)) + 1
    version_dir = os.path.join(root, "versions", f"v{number}")
    os.makedirs(version_dir, exist_ok=True)
    save_state(version_dir, {
        "topic": src["topic"],
        "language": language,
        "voice_id": project_voice(src),
        "style_choice": src["style_choice"],
        "script": new_script.strip(),
        "seed": src["seed"],
        "scenes": scenes,
        "bible": src["bible"],
        "images": {sid: dict(img) for sid, img in src.get("images", {}).items()},
        "narration": {},
        "images_approved": True,
        "version": number,
        "parent": from_dir,
        "edit_instruction": "New script, same images (re-voiced)",
        "created_at": time.strftime("%Y-%m-%d %H:%M"),
        "edit_summary": {"scenes": len(scenes), "added": 0, "removed": 0, "new_image_scenes": [],
                         "new_audio_scenes": [s["scene_id"] for s in scenes], "unchanged": 0,
                         "style_changed": False},
    })
    return version_dir


def describe_summary(summary: dict) -> str:
    images = len(summary["new_image_scenes"])
    parts = [
        f"{len(summary['new_audio_scenes'])} narration lines re-recorded",
        f"{images} images redrawn (~{images * POLLEN_PER_IMAGE:.3f} pollen)",
    ]
    if summary["added"]:
        parts.append(f"{summary['added']} scene{'s' if summary['added'] > 1 else ''} added")
    if summary["removed"]:
        parts.append(f"{summary['removed']} removed")
    parts.append(f"{summary['unchanged']} of {summary['scenes']} unchanged")
    if summary["style_changed"]:
        parts.append("new style")
    return " · ".join(parts)
