import json
import os
import random
import re
import time
from scene_breakdown import breakdown_scenes
from character_bible import generate_bible
from image_generator import create_reference_sheets, generate_all_scene_images, redo_scene_image, image_stats
from narration_generator import generate_all_narration, project_voice
from motion_generator import apply_motion_to_all
from assembly import assemble_documentary
from thumbnail import make_thumbnail
from youtube_meta import generate_youtube_meta

PROJECTS_DIR = "projects"


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:40] or "untitled"


def create_project(topic: str, style_choice: str, script: str, language: str = "hi", voice_id: str = None) -> str:
    project_dir = os.path.join(PROJECTS_DIR, f"{time.strftime('%Y%m%d-%H%M%S')}_{_slug(topic)}")
    os.makedirs(project_dir, exist_ok=True)
    save_state(project_dir, {
        "topic": topic,
        "language": language,
        # None = the default voice from .env for this language
        "voice_id": voice_id,
        "style_choice": style_choice,
        "script": script,
        # One seed per project: reruns reproduce the same images, new projects vary
        "seed": random.randint(1, 10_000_000),
    })
    return project_dir


def load_state(project_dir: str) -> dict:
    with open(os.path.join(project_dir, "project.json"), encoding="utf-8") as f:
        state = json.load(f)
    # JSON object keys are strings; scene ids are ints everywhere else
    for key in ("images", "narration"):
        if key in state:
            state[key] = {int(k): v for k, v in state[key].items()}
    return state


def save_state(project_dir: str, state: dict):
    path = os.path.join(project_dir, "project.json")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    # Windows briefly locks a file that antivirus/indexing is scanning; don't crash a run over it
    for attempt in range(10):
        try:
            os.replace(path + ".tmp", path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.5)


def _errors(results: dict) -> dict:
    return {sid: r["error"] for sid, r in results.items() if r and "error" in r}


def run_pipeline(project_dir: str, log=print, progress=None) -> dict:
    """Runs (or resumes) every stage for a project. Finished stages and finished scenes are
    skipped, so rerunning after a failure only redoes what's missing.
    progress(stage, done, total) is called as scenes finish, for a live progress bar.
    Returns {"ok": True, "result": {...}, "image_qa": {...}} or {"ok": False, "stage": ..., "errors": {...}}."""
    def counter(stage: str):
        return (lambda done, total: progress(stage, done, total)) if progress else None

    state = load_state(project_dir)

    if "scenes" not in state:
        log("Breaking script into scenes...")
        state["scenes"] = breakdown_scenes(state["script"], state.get("language", "hi"), state["style_choice"])
        save_state(project_dir, state)
    scenes = state["scenes"]

    if "bible" not in state:
        log("Building style and character bible...")
        state["bible"] = generate_bible(state["script"], scenes, state["style_choice"])
        save_state(project_dir, state)

    if any(not c.get("ref_url") or (c.get("young_visual_tokens") and not c.get("young_ref_url"))
           for c in state["bible"]["characters"]):
        log("Drawing character reference sheets...")
        state["bible"] = create_reference_sheets(state["bible"], os.path.join(project_dir, "images"), state["seed"])
        save_state(project_dir, state)

    log(f"Generating images for {len(scenes)} scenes (with quality checks)...")

    # Save after every scene so a crash mid-run doesn't throw away finished images
    def save_images(images: dict):
        state["images"] = images
        save_state(project_dir, state)

    state["images"] = generate_all_scene_images(
        scenes, state["bible"], os.path.join(project_dir, "images"), state["seed"],
        existing=state.get("images"), on_result=save_images, progress_callback=counter("Images"),
    )
    # Keep the run's quality numbers with the project, so runs can be compared over time
    state["image_stats"] = image_stats(state["images"])
    save_state(project_dir, state)
    log(f"Image quality: {state['image_stats']}")

    image_errors = _errors(state["images"])
    if image_errors:
        return {"ok": False, "stage": "images", "errors": {"images": image_errors}}

    # Pause so the user can look at every image (and redo bad ones) before narration and render
    if not state.get("images_approved"):
        return {"ok": False, "stage": "review", "review": True}

    log("Generating narration...")

    # Save after every scene: narration costs credits, an interrupted run must never pay twice
    def save_narration(narration: dict):
        state["narration"] = narration
        save_state(project_dir, state)

    state["narration"] = generate_all_narration(
        scenes, os.path.join(project_dir, "audio"), existing=state.get("narration"),
        language=state.get("language", "hi"), voice_id=project_voice(state),
        on_result=save_narration, progress_callback=counter("Narration"),
    )
    save_state(project_dir, state)

    narration_errors = _errors(state["narration"])
    if narration_errors:
        return {"ok": False, "stage": "narration", "errors": {"narration": narration_errors}}

    log("Applying motion to scenes...")
    clips = apply_motion_to_all(scenes, state["images"], state["narration"], os.path.join(project_dir, "clips"),
                                progress_callback=counter("Motion"))
    motion_errors = {sid: c["error"] for sid, c in clips.items() if isinstance(c, dict)}
    if motion_errors:
        return {"ok": False, "stage": "motion", "errors": {"motion": motion_errors}}

    log("Assembling final video...")
    result = assemble_documentary(scenes, clips, state["narration"], os.path.join(project_dir, "out"),
                                  seed=state["seed"])
    state["result"] = result
    save_state(project_dir, state)

    # A thumbnail is a bonus - if it fails, the finished video still stands
    log("Designing a thumbnail...")
    try:
        state["thumbnail"] = make_thumbnail(state, os.path.join(project_dir, "out"))
        save_state(project_dir, state)
    except Exception as e:
        log(f"Thumbnail skipped: {e}")

    log("Writing the YouTube title and description...")
    try:
        state["youtube"] = generate_youtube_meta(state, state.get("youtube_footer", ""))
        save_state(project_dir, state)
    except Exception as e:
        log(f"YouTube title & description skipped: {e}")

    image_qa = {sid: r.get("qa") for sid, r in state["images"].items()}
    return {"ok": True, "result": result, "image_qa": image_qa}


def approve_images(project_dir: str):
    state = load_state(project_dir)
    state["images_approved"] = True
    save_state(project_dir, state)


def redo_image(project_dir: str, scene_id: int, note: str = "") -> str:
    """Replaces one scene's image with a fresh candidate (costs one image of pollen).
    Earlier versions stay on disk; only the project's pointer moves."""
    state = load_state(project_dir)
    scene = next(s for s in state["scenes"] if s["scene_id"] == scene_id)
    version = (state["images"].get(scene_id) or {}).get("version", 0) + 1
    path = redo_scene_image(scene, state["bible"], os.path.join(project_dir, "images"),
                            state["seed"] + scene_id, version, note)
    state["images"][scene_id] = {
        "path": path,
        "qa": {"match": None, "reason": "Redone in review - not auto-checked"},
        "version": version,
    }
    save_state(project_dir, state)
    return path


def list_project_dirs() -> list:
    """Every project folder, newest first."""
    if not os.path.isdir(PROJECTS_DIR):
        return []
    dirs = [os.path.join(PROJECTS_DIR, d) for d in os.listdir(PROJECTS_DIR)]
    return sorted((d for d in dirs if os.path.exists(os.path.join(d, "project.json"))), reverse=True)


def list_versions(root: str) -> list:
    """The project's versions, oldest first: the project folder itself is v1, edits live in versions/vN."""
    versions = [root]
    versions_dir = os.path.join(root, "versions")
    if os.path.isdir(versions_dir):
        found = [os.path.join(versions_dir, d) for d in os.listdir(versions_dir)
                 if re.fullmatch(r"v\d+", d) and os.path.exists(os.path.join(versions_dir, d, "project.json"))]
        versions += sorted(found, key=lambda d: int(os.path.basename(d)[1:]))
    return versions
