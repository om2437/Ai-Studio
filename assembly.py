import os
import re
import subprocess
from collections import Counter
from motion_generator import XFADE_SECONDS

MUSIC_DIR = "music"
MUSIC_VOLUME_DB = -20
MUSIC_FADE_IN = 2
MUSIC_FADE_OUT = 3


class IncompleteVideoError(Exception):
    """Raised instead of silently shipping a video with scenes missing."""


def _probe_duration(path: str) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {result.stderr[-300:]}")
    return float(result.stdout.strip())


def scene_start_times(durations: list) -> list:
    """Where each clip starts in the final video: every crossfade overlaps the previous clip's tail."""
    starts, t = [], 0.0
    for d in durations:
        starts.append(t)
        t += d - XFADE_SECONDS
    return starts


def pick_music(scenes: list, seed: int) -> str:
    """A track from music/: one whose file name contains the video's most common mood word,
    otherwise a stable pick per project. None when the folder is empty."""
    if not os.path.isdir(MUSIC_DIR):
        return None
    tracks = sorted(f for f in os.listdir(MUSIC_DIR) if f.lower().endswith((".mp3", ".wav", ".m4a")))
    if not tracks:
        return None
    moods = Counter(w for s in scenes for w in re.findall(r"[a-z]+", (s.get("mood") or "").lower()))
    for mood, _ in moods.most_common():
        match = next((t for t in tracks if mood in t.lower()), None)
        if match:
            return os.path.join(MUSIC_DIR, match)
    return os.path.join(MUSIC_DIR, tracks[seed % len(tracks)])


def render_final_video(scenes: list, clips: dict, narration: dict, out_dir: str, output_name: str,
                       music_path: str = None) -> tuple:
    """Joins the silent scene clips with short crossfades and places each narration line at its
    clip's exact start time (sample-accurate, so voice and picture can't drift over many scenes).
    If a track is given, a soft music bed plays underneath and dips whenever the voice speaks.
    Returns (video_path, clip_start_times)."""
    clip_paths = [clips[s["scene_id"]] for s in scenes]
    durations = [_probe_duration(p) for p in clip_paths]
    starts = scene_start_times(durations)
    total = starts[-1] + durations[-1]
    n = len(scenes)

    cmd = ["ffmpeg", "-y"]
    for path in clip_paths:
        cmd += ["-i", path]
    for scene in scenes:
        cmd += ["-i", narration[scene["scene_id"]]["path"]]

    graph, v = [], "[0:v]"
    for i in range(1, n):
        graph.append(f"{v}[{i}:v]xfade=transition=fade:duration={XFADE_SECONDS}:offset={starts[i]:.3f}[v{i}]")
        v = f"[v{i}]"
    if n == 1:
        graph.append("[0:v]null[v0]")
        v = "[v0]"

    for i, start in enumerate(starts):
        graph.append(f"[{n + i}:a]aformat=sample_rates=44100:channel_layouts=stereo,"
                     f"adelay={int(round(start * 1000))}:all=1[n{i}]")
    graph.append("".join(f"[n{i}]" for i in range(n)) +
                 f"amix=inputs={n}:normalize=0:dropout_transition=0,apad,atrim=0:{total:.3f}[voice]")
    a = "[voice]"

    if music_path:
        cmd += ["-stream_loop", "-1", "-i", music_path]
        fade_out = max(total - MUSIC_FADE_OUT, 0)
        graph += [
            "[voice]asplit=2[vo][key]",
            f"[{2 * n}:a]atrim=0:{total:.3f},asetpts=PTS-STARTPTS,"
            f"aformat=sample_rates=44100:channel_layouts=stereo,volume={MUSIC_VOLUME_DB}dB,"
            f"afade=t=in:d={MUSIC_FADE_IN},afade=t=out:st={fade_out:.3f}:d={MUSIC_FADE_OUT}[bed]",
            # The bed dips whenever the narration speaks
            "[bed][key]sidechaincompress=threshold=0.03:ratio=6:attack=30:release=600[ducked]",
            "[vo][ducked]amix=inputs=2:duration=first:normalize=0[mix]",
        ]
        a = "[mix]"

    output_path = os.path.join(out_dir, f"{output_name}.mp4")
    cmd += [
        "-filter_complex", ";".join(graph), "-map", v, "-map", a,
        "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Final assembly failed: {result.stderr[-800:]}")
    return output_path, starts


def format_srt_timestamp(seconds: float) -> str:
    total_ms = int(round(seconds * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def generate_srt(scenes: list, narration: dict, starts: list, out_dir: str, output_name: str) -> str:
    """Captions timed exactly where each narration line is placed in the final video."""
    srt_path = os.path.join(out_dir, f"{output_name}.srt")
    with open(srt_path, "w", encoding="utf-8") as f:
        for i, (scene, start) in enumerate(zip(scenes, starts), start=1):
            end = start + narration[scene["scene_id"]]["duration"]
            f.write(f"{i}\n")
            f.write(f"{format_srt_timestamp(start)} --> {format_srt_timestamp(end)}\n")
            f.write(f"{scene['narration_text']}\n\n")
    return srt_path


def assemble_documentary(scenes: list, clips: dict, narration: dict, out_dir: str,
                         output_name: str = "documentary", seed: int = 0) -> dict:
    """Full assembly: crossfaded video, narration placed per scene, optional music, captions.
    Refuses to run if any scene is missing its clip or narration.
    Returns {"video": path, "srt": path, "duration": seconds, "music": track name or None}."""
    missing = [
        s["scene_id"] for s in scenes
        if not isinstance(clips.get(s["scene_id"]), str)
        or not (narration.get(s["scene_id"]) or {}).get("path")
    ]
    if missing:
        raise IncompleteVideoError(f"Scenes {missing} have no clip or narration - not assembling an incomplete video.")

    os.makedirs(out_dir, exist_ok=True)
    music = pick_music(scenes, seed)
    final_video, starts = render_final_video(scenes, clips, narration, out_dir, output_name, music)
    srt_path = generate_srt(scenes, narration, starts, out_dir, output_name)

    return {"video": final_video, "srt": srt_path, "duration": _probe_duration(final_video),
            "music": os.path.basename(music) if music else None}
