import base64
import os
import re
import time
import requests
from typing import Literal
from urllib.parse import quote
from pydantic import BaseModel
from google.genai import types
from llm import generate_structured, DailyQuotaExceeded, QA_MODEL

# Keyed API (POLLINATIONS_TOKEN set): real model choice, exact size, no watermark,
# and reference-image conditioning for character consistency
GEN_API_URL = "https://gen.pollinations.ai/v1/images/generations"
KEYED_MODEL = os.getenv("POLLINATIONS_IMAGE_MODEL", "black-forest-labs/flux.2-klein-4b")
# Anonymous fallback: only serves the low-quality "sana" model at 1024x576 with a
# watermark, 1 image / 45s per IP - usable for testing, not for publishing
ANON_URL = "https://image.pollinations.ai/prompt/"
ANON_MIN_INTERVAL_SECONDS = 46

# 16:9; the motion step upscales to 1080p
IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 720
MAX_VISUAL_WORDS = 60
MAX_IMAGE_ATTEMPTS = 6
_last_request_time = 0.0
# Set once QA hits the daily quota, so the remaining scenes skip QA instead of each retrying
_qa_disabled_reason = None

QA_SYSTEM_INSTRUCTION = """You review an AI-generated documentary illustration against what it was supposed to show.
You will be given the intended description (characters, location, action, style) and the actual image.
Judge:
- style_ok: does it follow the required illustration style? A photo or photorealistic render when an illustrated look was required is NOT ok.
- has_garbled_text: does the image contain visible garbled or nonsense lettering?
- match: is the image an acceptable shot for this scene - right kind of subject(s), roughly right setting and action, style_ok is true, and no glaring nonsense (e.g. faces merged into objects, several people who are clones of the main character)?
Minor detail differences are fine. Keep "reason" to one short sentence.
- fix_prompt: only when match is false - rewrite the intended description as a corrected image prompt (at most 40 words) that states ONLY what should be visible, in positive words. Never name the unwanted elements (write "a single chip alone in an empty scene", never "no people"): image generators draw whatever a prompt names, even after "no". Empty when match is true.
"""

PICK_SYSTEM_INSTRUCTION = """You are given an intended scene description and two candidate illustrations, A then B.
Pick the one that better fits the description AND the required illustration style. Keep "reason" to one short sentence."""


class QAResult(BaseModel):
    match: bool
    style_ok: bool
    has_garbled_text: bool
    reason: str
    fix_prompt: str = ""


class PickResult(BaseModel):
    better: Literal["A", "B"]
    reason: str


def _token() -> str:
    return os.getenv("POLLINATIONS_TOKEN", "")


# Photographer vocabulary pulls an image model toward photorealism whatever the style says.
# The scene planner is told not to use it; this filter catches what slips through (defense in depth).
PHOTO_WORDS = re.compile(
    r"\b(photo-?realistic|hyper-?realistic|realistic|photograph(?:ic)?|cinematic|dramatic(?:ally)? lit|"
    r"(?:dramatic|soft|harsh|moody|studio|golden[- ]hour|rim|volumetric) lighting|lighting|illuminated|"
    r"gleaming|glossy|shiny|shimmering|reflective|reflections?|catching the light|bokeh|depth of field|"
    r"lens flare|hdr|4k|8k|ultra[- ]detailed|highly detailed|intricate)\b",
    re.IGNORECASE,
)


def _strip_photo_words(text: str) -> str:
    text = PHOTO_WORDS.sub("", text or "")
    # Tidy what removal leaves behind: doubled spaces, dangling commas, "a , b"
    text = re.sub(r"\s+,", ",", re.sub(r",\s*,+", ",", re.sub(r"\s{2,}", " ", text)))
    text = re.sub(r"\b(a|an|the),\s*", r"\1 ", text, flags=re.IGNORECASE)  # "A, chip" -> "A chip"
    # "dome under dramatic lighting" -> "dome under" -> "dome"
    text = re.sub(r"\s+(under|with|in|by|and|of)\s*(?=[,.]|$)", "", text, flags=re.IGNORECASE)
    return text.strip(" ,")


def _truncate_words(text: str, max_words: int) -> str:
    words = text.split()
    return text if len(words) <= max_words else " ".join(words[:max_words])


def build_prompt(scene: dict, bible: dict) -> tuple:
    """Builds a compact image prompt plus the reference image URLs to send with it.
    Order matters: style first (models weight the start most), then the shot, then
    character/location tokens, with the palette last since it's the most expendable."""
    chars = {c["name"]: c for c in bible["characters"]}
    loc_lookup = {l["name"]: l["visual_tokens"] for l in bible["locations"]}

    show_people = scene.get("show_people", True) or bool(scene.get("characters"))
    parts = [bible["style_tokens"]]
    if show_people and bible.get("people_tokens"):
        parts.append(bible["people_tokens"])
    parts.append(f"{scene['shot_type']} shot: "
                 f"{_truncate_words(_strip_photo_words(scene['visual_description']), MAX_VISUAL_WORDS)}")
    if not show_people:
        # Said positively - "no people" tends to make the model draw people
        parts.append("the subject shown on its own in an empty, uncluttered scene")

    # Only the characters the scene is actually about - forcing extra people in
    # caused wrong-subject images and attribute bleeding between characters
    present = [chars[n] for n in scene.get("characters", []) if n in chars][:2]
    young = set(scene.get("young_characters", []))
    refs = []
    for c in present:
        # A scene set decades earlier uses the character's younger look and sheet when there is one
        is_young = c["name"] in young and c.get("young_visual_tokens")
        tokens = c["young_visual_tokens"] if is_young else c["visual_tokens"]
        ref = reference_image(c, young=bool(is_young))
        if ref:
            refs.append(ref)
            parts.append(f"{c['name']} ({tokens}) must look exactly like the person in reference image {len(refs)}")
        else:
            parts.append(f"{c['name']}: {tokens}")
    if present:
        # Without this, models copy the main face onto every person in the frame
        names = " and ".join(c["name"] for c in present)
        # Older bibles have no distinct_rule; they keep the original wording
        distinct = bible.get("distinct_rule",
                             "any other people must look clearly different (different ages, faces, hair and clothing)")
        parts.append(
            f"Only {names} looks like that; {distinct}"
            + (". The reference only defines appearance, not pose or setting" if refs else "")
        )

    location = scene.get("location")
    if location in loc_lookup:
        parts.append(f"setting: {_strip_photo_words(loc_lookup[location])}")

    # Image models garble lettering, so no screen, sign or board should carry any
    parts.append("No text, letters, numbers or logos anywhere in the image")
    parts.append(_strip_photo_words(bible["palette"]))
    return ". ".join(p.strip().rstrip(".") for p in parts if p), refs


def reference_image(character: dict, young: bool = False) -> str:
    """The character's reference sheet for an image request. The saved file is sent inline: the
    URL Pollinations returned when the sheet was drawn expires after a few weeks (then every
    request using it fails with 404), while the local copy lasts. The URL is only a fallback."""
    path = character.get("young_ref_path" if young else "ref_path")
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            data = f.read()
        mime = _image_mime(data)
        if mime:
            return f"data:{mime};base64,{base64.b64encode(data).decode()}"
    return character.get("young_ref_url" if young else "ref_url") or ""


def _image_mime(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return ""


def _wait_for_rate_limit(min_interval: float):
    global _last_request_time
    wait = _last_request_time + min_interval - time.time()
    if wait > 0:
        time.sleep(wait)
    _last_request_time = time.time()


def _request_once(prompt: str, seed: int, refs: list, want_url: bool) -> tuple:
    """One HTTP attempt. Returns (image_bytes or None, stored_url or None, error, retry_hint_seconds)."""
    token = _token()
    try:
        if token:
            body = {
                "prompt": prompt,
                "model": KEYED_MODEL,
                "size": f"{IMAGE_WIDTH}x{IMAGE_HEIGHT}",
                "seed": seed,
                "response_format": "url" if want_url else "b64_json",
            }
            if refs:
                body["image"] = refs
            response = requests.post(
                GEN_API_URL, json=body, timeout=180,
                headers={"Authorization": f"Bearer {token}"},
            )
            if response.status_code == 200:
                item = response.json()["data"][0]
                if want_url:
                    url = item["url"]
                    return requests.get(url, timeout=60).content, url, None, None
                return base64.b64decode(item["b64_json"]), None, None, None
        else:
            _wait_for_rate_limit(ANON_MIN_INTERVAL_SECONDS)
            params = f"?width={IMAGE_WIDTH}&height={IMAGE_HEIGHT}&seed={seed}&nologo=true&enhance=false"
            response = requests.get(ANON_URL + quote(prompt) + params, timeout=180)
            if response.status_code == 200:
                return response.content, None, None, None
    except requests.RequestException as e:
        return None, None, f"network error: {e}", None

    text = response.text[:500]
    hint = re.search(r"[Rr]etry after (\d+)\s*s", text)
    return None, None, f"status {response.status_code}: {text[:200]}", int(hint.group(1)) + 2 if hint else None


def _generate_raw_image(prompt: str, path_stem: str, seed: int, refs: list = None, want_url: bool = False) -> tuple:
    """Generates and saves one image (extension matches the real format), retrying
    transient failures and honouring server retry hints. Returns (path, stored_url)."""
    for attempt in range(1, MAX_IMAGE_ATTEMPTS + 1):
        data, url, error, retry_hint = _request_once(prompt, seed, refs or [], want_url)
        if data is not None:
            mime = _image_mime(data)
            if mime and len(data) >= 5000:
                path = f"{path_stem}.{mime.split('/')[1].replace('jpeg', 'jpg')}"
                with open(path, "wb") as f:
                    f.write(data)
                return path, url
            error = "response was not a valid image"
        if error.startswith(("status 401", "status 403")):
            raise RuntimeError(f"Pollinations rejected the key: {error}")
        if error.startswith("status 402"):
            raise RuntimeError(f"Pollinations balance is used up - top up pollen and retry: {error}")
        if attempt == MAX_IMAGE_ATTEMPTS:
            raise RuntimeError(f"Pollinations image failed after {attempt} attempts: {error}")
        wait = retry_hint or 10 * attempt
        print(f"Pollinations image attempt {attempt} failed ({error[:120]}) - waiting {wait}s")
        time.sleep(wait)


def create_reference_sheets(bible: dict, images_dir: str, seed: int) -> dict:
    """Generates one character sheet per character (keyed API only) and records its stored
    URL on the bible so every scene with that character is conditioned on the same image.
    Without a key this is a no-op: the anonymous endpoint can't take reference images."""
    if not _token():
        return bible
    os.makedirs(images_dir, exist_ok=True)
    # A sheet always shows a person, so it needs the style's people wording - every scene copies the sheet
    style = ". ".join(t for t in (bible["style_tokens"], bible.get("people_tokens")) if t)
    for i, c in enumerate(bible["characters"]):
        if c.get("ref_url"):
            continue
        prompt = (
            f"{style}. Character reference sheet of one single person shown three times: "
            f"front view, three-quarter view and side profile, same outfit in each. {c['visual_tokens']}. "
            "Neutral expression, plain light background, no text, no labels"
        )
        path, url = _generate_raw_image(
            prompt, os.path.join(images_dir, f"ref_{i:02d}"), seed + 100_000 + i, want_url=True,
        )
        c["ref_path"], c["ref_url"] = path, url
    for i, c in enumerate(bible["characters"]):
        if not c.get("young_visual_tokens") or c.get("young_ref_url"):
            continue
        prompt = (
            f"{style}. Character reference sheet of one single person shown three times: "
            f"front view, three-quarter view and side profile, same outfit in each. {c['young_visual_tokens']}. "
            "Neutral expression, plain light background, no text, no labels"
        )
        path, url = _generate_raw_image(
            prompt, os.path.join(images_dir, f"ref_{i:02d}_young"), seed + 200_000 + i, want_url=True,
        )
        c["young_ref_path"], c["young_ref_url"] = path, url
    return bible


def _image_part(path: str) -> types.Part:
    with open(path, "rb") as f:
        data = f.read()
    return types.Part.from_bytes(data=data, mime_type=_image_mime(data))


def _scene_intent(scene: dict, bible: dict) -> str:
    # The judge needs each character's look to spot a bystander that copied it (a clone)
    looks = {c["name"]: c["visual_tokens"] for c in bible["characters"]}
    expected = [f"{n} ({looks[n]})" if n in looks else n for n in scene.get("characters", [])]
    people = "" if scene.get("show_people", True) or expected else " | People expected: none - an object or place shot"
    return (
        f"Intended: {scene['visual_description']} | Characters expected: {expected} "
        f"| Only these characters may have their listed look; any other person copying it is a clone{people} "
        f"| Location expected: {scene.get('location')} | Required style: {bible['style']}"
    )


# The QA model is shared and sometimes overloaded (503); waiting longer beats an unchecked image
QA_ATTEMPTS = 5
QA_BASE_DELAY = 5.0


def _qa_check_image(image_path: str, scene: dict, bible: dict) -> dict:
    """Uses Gemini vision to check the image. Fails closed: if QA can't run, the image is
    marked unverified (match=None) rather than silently passed."""
    global _qa_disabled_reason
    unverified = {"match": None, "style_ok": None, "has_garbled_text": None}
    if _qa_disabled_reason:
        return {**unverified, "reason": f"QA skipped: {_qa_disabled_reason}"}
    try:
        return generate_structured(
            [_scene_intent(scene, bible), _image_part(image_path)],
            QA_SYSTEM_INSTRUCTION,
            QAResult,
            label="Image QA",
            model=QA_MODEL,
            attempts=QA_ATTEMPTS,
            base_delay=QA_BASE_DELAY,
        )
    except DailyQuotaExceeded as e:
        _qa_disabled_reason = str(e)
        print(f"Image QA disabled for the rest of this run: {e}")
        return {**unverified, "reason": f"QA could not run: {e}"}
    except Exception as e:
        return {**unverified, "reason": f"QA could not run: {e}"}


def _pick_better(path_a: str, path_b: str, scene: dict, bible: dict) -> str:
    try:
        result = generate_structured(
            [_scene_intent(scene, bible), _image_part(path_a), _image_part(path_b)],
            PICK_SYSTEM_INSTRUCTION,
            PickResult,
            label="Image pick",
            model=QA_MODEL,
        )
        return path_b if result["better"] == "B" else path_a
    except Exception:
        return path_a


def generate_scene_image(scene: dict, bible: dict, images_dir: str, seed: int) -> tuple:
    """Generates a candidate, QA-checks it, and if it clearly fails, generates a second
    candidate with a different seed and keeps whichever is better (never blindly overwrites).
    Returns (file_path, qa_notes)."""
    prompt, refs = build_prompt(scene, bible)
    stem = os.path.join(images_dir, f"scene_{scene['scene_id']:02d}")

    path_a, _ = _generate_raw_image(prompt, f"{stem}_a", seed, refs)
    qa_a = _qa_check_image(path_a, scene, bible)
    if qa_a["match"] is not False:
        return path_a, {**qa_a, "outcome": "first_pass" if qa_a["match"] else "unverified"}

    # Retry with the judge's corrected description. Not its complaint: "has extra stick figures"
    # puts "stick figures" back into the prompt, and image models draw what a prompt names.
    fix = (qa_a.get("fix_prompt") or "").strip()
    repaired_scene = {**scene, "visual_description": fix} if fix else scene
    repaired, _ = build_prompt(repaired_scene, bible)
    path_b, _ = _generate_raw_image(repaired, f"{stem}_b", seed + 7919, refs)
    qa_b = _qa_check_image(path_b, scene, bible)
    if qa_b["match"] is True:
        return path_b, {**qa_b, "outcome": "fixed_by_retry"}

    best = _pick_better(path_a, path_b, scene, bible)
    qa = qa_b if best == path_b else qa_a
    return best, {**qa, "outcome": "flagged",
                  "reason": f"Both candidates flagged; kept the better one. {qa['reason']}"}


def image_stats(images: dict) -> dict:
    """Quality metrics for a run: how many scenes passed QA first time, were rescued by the
    retry, still look wrong, or could not be checked. First-pass rate is the headline number."""
    outcomes = [(v.get("qa") or {}).get("outcome") for v in images.values() if isinstance(v, dict) and v.get("path")]
    counts = {k: outcomes.count(k) for k in ("first_pass", "fixed_by_retry", "flagged", "unverified")}
    checked = counts["first_pass"] + counts["fixed_by_retry"] + counts["flagged"]
    counts["total"] = len(outcomes)
    # Human override rate: the images the reviewer rejected - the truest quality signal
    counts["user_redone"] = sum(1 for v in images.values() if isinstance(v, dict) and v.get("version"))
    counts["first_pass_rate"] = round(counts["first_pass"] / checked, 2) if checked else None
    counts["final_pass_rate"] = round((counts["first_pass"] + counts["fixed_by_retry"]) / checked, 2) if checked else None
    return counts


def generate_all_scene_images(scenes: list, bible: dict, images_dir: str, base_seed: int,
                              existing: dict = None, progress_callback=None, on_result=None) -> dict:
    """Generates images for every scene, skipping scenes already in `existing`.
    on_result(results) is called after each new scene so the caller can persist progress.
    Returns {scene_id: {"path": ..., "qa": {...}} or {"error": "..."}}."""
    global _qa_disabled_reason
    _qa_disabled_reason = None  # quotas reset daily; give QA a fresh chance each run
    os.makedirs(images_dir, exist_ok=True)
    results = dict(existing or {})
    total = len(scenes)

    for i, scene in enumerate(scenes):
        sid = scene["scene_id"]
        done = results.get(sid)
        if done and done.get("path") and os.path.exists(done["path"]):
            continue
        try:
            path, qa = generate_scene_image(scene, bible, images_dir, base_seed + sid)
            results[sid] = {"path": path, "qa": qa}
        except Exception as e:
            results[sid] = {"error": str(e)}
            print(f"Scene {sid} image failed: {e}")

        if on_result:
            on_result(results)
        if progress_callback:
            progress_callback(i + 1, total)

    return results


def redo_scene_image(scene: dict, bible: dict, images_dir: str, seed: int, version: int, note: str = "") -> str:
    """A fresh candidate for a scene the user rejected in review. No auto-QA: the user is the
    reviewer, and it keeps the Gemini quota for the automatic pass."""
    prompt, refs = build_prompt(scene, bible)
    if note.strip():
        prompt = f"{prompt}. Important: {note.strip()}"
    stem = os.path.join(images_dir, f"scene_{scene['scene_id']:02d}_r{version}")
    # The automatic second candidate uses seed + 7919, so start redo seeds past it
    path, _ = _generate_raw_image(prompt, stem, seed + 7919 * (version + 1), refs)
    return path
