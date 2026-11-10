import os
import re
import time
from character_bible import STYLE_PRESETS, generate_bible
from llm import generate_structured
from narration_generator import project_voice
from pipeline import load_state, save_state, list_versions
from languages import DEFAULT_LANGUAGE, language_name
from scene_breakdown import Scene, scene_rules, estimate_duration_seconds
from performance import checked_performance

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
