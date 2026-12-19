import math
import os
import subprocess

FPS = 25
OUT_WIDTH = 1920
OUT_HEIGHT = 1080
# zoompan crops whole pixels, which makes slow moves jitter; working on a 2x canvas halves it
WORK_WIDTH = OUT_WIDTH * 2
WORK_HEIGHT = OUT_HEIGHT * 2
MAX_ZOOM = 1.12

MOTIONS = ["zoom_in", "pan_right", "zoom_out", "pan_left"]

# Breathing room after each line, plus the tail the next scene's crossfade overlaps.
# Assembly's crossfade length must match XFADE_SECONDS.
PAUSE_SECONDS = 0.4
XFADE_SECONDS = 0.5


def _motion_expressions(motion: str, last_frame: int) -> tuple:
    """Returns zoompan (z, x, y) expressions. Progress runs 0 -> 1 across the WHOLE clip
    (the old version hit its zoom cap after ~5s and then froze)."""
    p = f"(on/{last_frame})"
    center_x = "iw/2-(iw/zoom/2)"
    center_y = "ih/2-(ih/zoom/2)"
    span = MAX_ZOOM - 1
    if motion == "zoom_in":
        return f"1+{span}*{p}", center_x, center_y
    if motion == "zoom_out":
        return f"{MAX_ZOOM}-{span}*{p}", center_x, center_y
    if motion == "pan_right":
        return f"{MAX_ZOOM}", f"(iw-iw/zoom)*{p}", center_y
    if motion == "pan_left":
        return f"{MAX_ZOOM}", f"(iw-iw/zoom)*(1-{p})", center_y
    raise ValueError(f"unknown motion {motion}")


def pick_motion(scene: dict) -> str:
    if scene.get("shot_type") in ("close-up", "insert"):
        return "zoom_in"
    return MOTIONS[scene["scene_id"] % len(MOTIONS)]


def apply_motion(image_path: str, duration_seconds: float, scene_id: int, clips_dir: str, motion: str = "zoom_in") -> str:
    """Turns a still into a 1080p clip lasting at least as long as the narration, with a
    slow camera move that continues for the full duration."""
    output_path = os.path.join(clips_dir, f"scene_{scene_id:02d}.mp4")
    total_frames = max(2, math.ceil(duration_seconds * FPS))
    z, x, y = _motion_expressions(motion, total_frames - 1)

    vf = (
        f"scale={WORK_WIDTH}:{WORK_HEIGHT}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={WORK_WIDTH}:{WORK_HEIGHT},"
        f"zoompan=z='{z}':x='{x}':y='{y}':d={total_frames}:s={OUT_WIDTH}x{OUT_HEIGHT}:fps={FPS},"
        f"format=yuv420p"
    )

    # Single input frame (no -loop): zoompan emits exactly d frames from it
    cmd = [
        "ffmpeg", "-y",
        "-i", image_path,
        "-vf", vf,
        "-frames:v", str(total_frames),
        "-c:v", "libx264", "-crf", "18", "-preset", "slow",
        "-r", str(FPS),
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 and "Invalid data found" in result.stderr:
        # Some generated JPEGs use encodings FFmpeg's decoder lacks ("Not yet implemented");
        # Pillow reads them, so re-save as PNG and try once more
        from PIL import Image
        png_path = os.path.join(clips_dir, f"scene_{scene_id:02d}_source.png")
        Image.open(image_path).convert("RGB").save(png_path)
        cmd[cmd.index(image_path)] = png_path
        result = subprocess.run(cmd, capture_output=True, text=True)
        os.remove(png_path)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg motion pass failed for scene {scene_id}: {result.stderr[-500:]}")
    return output_path


def apply_motion_to_all(scenes: list, images: dict, narration: dict, clips_dir: str, progress_callback=None) -> dict:
    """Applies motion to every scene's image, timed to its narration duration.
    Returns {scene_id: path} or {scene_id: {"error": ...}}."""
    os.makedirs(clips_dir, exist_ok=True)
    results = {}
    total = len(scenes)

    for i, scene in enumerate(scenes):
        sid = scene["scene_id"]
        image = images.get(sid) or {}
        audio = narration.get(sid) or {}

        if not image.get("path") or not audio.get("path"):
            results[sid] = {"error": "missing image or narration"}
        else:
            try:
                duration = audio["duration"] + PAUSE_SECONDS + XFADE_SECONDS
                results[sid] = apply_motion(image["path"], duration, sid, clips_dir, pick_motion(scene))
            except Exception as e:
                results[sid] = {"error": str(e)}
                print(f"Scene {sid} motion failed: {e}")

        if progress_callback:
            progress_callback(i + 1, total)

    return results
