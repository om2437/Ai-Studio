import os
import subprocess
from dotenv import load_dotenv
from elevenlabs import VoiceSettings
from elevenlabs.client import ElevenLabs
from mutagen.mp3 import MP3
from llm import with_retries
from languages import default_voice
from performance import performance_chunks

load_dotenv()

MIN_VALID_MP3_BYTES = 2000
# eleven_v3 acts out cues like [whispers] and speaks Hindi and English; set ELEVENLABS_MODEL
# to eleven_multilingual_v2 for the older, steadier model
TTS_MODEL = os.getenv("ELEVENLABS_MODEL", "eleven_v3")


def voice_for(language: str) -> str:
    """The default narrator for a language: Bunty for Hindi, Bill for English."""
    return default_voice(language)


def project_voice(state: dict) -> str:
    """The voice a project narrates with. Projects from before the voice was saved per project
    were narrated with the .env voice, so they keep it - otherwise an edit would mix two voices."""
    if state.get("voice_id"):
        return state["voice_id"]
    if state.get("narration") and os.getenv("ELEVENLABS_VOICE_ID"):
        return os.getenv("ELEVENLABS_VOICE_ID")
    return voice_for(state.get("language", "hi"))


def list_voices() -> list:
    """Every voice on the ElevenLabs account, with the labels needed to choose one."""
    client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))
    voices = []
    for v in client.voices.get_all().voices:
        labels = v.labels or {}
        voices.append({
            "id": v.voice_id,
            "name": v.name,
            "language": labels.get("language", ""),
            "gender": labels.get("gender", ""),
            "accent": labels.get("accent", ""),
            "age": labels.get("age", "").replace("_", " "),
            "preview_url": v.preview_url,
        })
    return voices


def _voice_settings() -> VoiceSettings:
    """v3 only accepts stability 0 (creative), 0.5 (natural) or 1 (robust); lower = more acted.
    Older models: lower stability and some style give a livelier, less read-aloud delivery."""
    if TTS_MODEL == "eleven_v3":
        return VoiceSettings(stability=float(os.getenv("ELEVENLABS_STABILITY", "0.5")), similarity_boost=0.75)
    return VoiceSettings(stability=float(os.getenv("ELEVENLABS_STABILITY", "0.35")),
                         similarity_boost=0.75, style=0.4, use_speaker_boost=True)


def _tmp_path(path: str) -> str:
    """Where a file is written before it is complete: same folder, same extension (ffmpeg needs it)."""
    stem, ext = os.path.splitext(path)
    return f"{stem}.tmp{ext}"


def _write_atomic(path: str, data: bytes):
    """A file either exists complete or not at all - an interrupted run never leaves half a file."""
    with open(_tmp_path(path), "wb") as f:
        f.write(data)
    os.replace(_tmp_path(path), path)


def _join_with_silence(parts: list, out_path: str):
    """Concatenates mp3 chunks, putting each chunk's pause of silence after it."""
    cmd, graph, labels = ["ffmpeg", "-y"], [], []
    for i, (path, pause) in enumerate(parts):
        label = f"[c{i}]"
        if path is None:  # silence only (a beat before the first words)
            cmd += ["-f", "lavfi", "-t", f"{pause:.2f}", "-i", "anullsrc=r=44100:cl=mono"]
            graph.append(f"[{i}:a]aformat=sample_rates=44100:channel_layouts=mono{label}")
        else:
            cmd += ["-i", path]
            pad = f",apad=pad_dur={pause:.2f}" if pause > 0 else ""
            graph.append(f"[{i}:a]aformat=sample_rates=44100:channel_layouts=mono{pad}{label}")
        labels.append(label)
    graph.append("".join(labels) + f"concat=n={len(parts)}:v=0:a=1[out]")
    cmd += ["-filter_complex", ";".join(graph), "-map", "[out]", "-c:a", "libmp3lame", "-b:a", "128k", _tmp_path(out_path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Joining narration chunks failed: {result.stderr[-400:]}")
    os.replace(_tmp_path(out_path), out_path)


def generate_scene_narration(scene: dict, audio_dir: str, language: str = "hi", voice_id: str = None,
                             previous_text: str = None, next_text: str = None) -> tuple:
    """Generates narration audio for one scene, performed: [PAUSE] markers become real silence and,
    on v3, cues like [whispers] are acted. Returns (file_path, actual_duration_seconds)."""
    client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))
    voice_id = voice_id or voice_for(language)
    path = os.path.join(audio_dir, f"scene_{scene['scene_id']:02d}.mp3")
    v3 = TTS_MODEL == "eleven_v3"
    chunks = performance_chunks(scene, cues=v3)

    def speak(text: str, prev: str, nxt: str) -> bytes:
        def call():
            extra = {} if v3 else {"previous_text": prev, "next_text": nxt}  # v3 has no stitching
            audio_stream = client.text_to_speech.convert(
                voice_id=voice_id,
                model_id=TTS_MODEL,
                text=text,
                output_format="mp3_44100_128",
                voice_settings=_voice_settings(),
                **{k: v for k, v in extra.items() if v},
            )
            # Stream into memory first so a failure mid-stream never leaves a broken file behind
            data = b"".join(audio_stream)
            if len(data) < MIN_VALID_MP3_BYTES:
                raise RuntimeError(f"ElevenLabs returned only {len(data)} bytes of audio")
            return data
        return with_retries(call, label=f"Narration scene {scene['scene_id']}")

    if len(chunks) == 1 and chunks[0][1] == 0:
        _write_atomic(path, speak(chunks[0][0], previous_text, next_text))
    else:
        # Each chunk is spoken separately and joined with exact silences - a model can't be
        # trusted to hold a 0.9 s comic beat on its own
        parts = []
        for i, (text, pause) in enumerate(chunks):
            if not text:
                parts.append((None, pause))
                continue
            prev = chunks[i - 1][0] if i and chunks[i - 1][0] else previous_text
            nxt = chunks[i + 1][0] if i + 1 < len(chunks) else next_text
            part = os.path.join(audio_dir, f"scene_{scene['scene_id']:02d}_part{i}.mp3")
            _write_atomic(part, speak(text, prev, nxt))
            parts.append((part, pause))
        _join_with_silence(parts, path)
        for part, _ in parts:
            if part:
                os.remove(part)

    # Measure the REAL duration - this becomes the source of truth for timing
    actual_duration = MP3(path).info.length
    return path, actual_duration


def generate_all_narration(scenes: list, audio_dir: str, existing: dict = None, progress_callback=None,
                           language: str = "hi", voice_id: str = None, on_result=None) -> dict:
    """Generates narration for every scene, reusing audio already generated for this project
    (so a retry doesn't burn TTS credits twice). on_result(results) is called after each newly
    recorded scene so the caller can persist it - an interrupted run then never pays for it again.
    Returns {scene_id: {"path": ..., "duration": ...} or {"error": "..."}}."""
    os.makedirs(audio_dir, exist_ok=True)
    results = dict(existing or {})
    total = len(scenes)

    for i, scene in enumerate(scenes):
        sid = scene["scene_id"]
        done = results.get(sid)
        if done and done.get("path") and os.path.exists(done["path"]):
            scene["duration_seconds"] = done["duration"]
            continue
        try:
            # Neighbouring lines let older models keep one continuous delivery across scenes
            prev_text = scenes[i - 1]["narration_text"] if i else None
            next_text = scenes[i + 1]["narration_text"] if i + 1 < len(scenes) else None
            path, duration = generate_scene_narration(scene, audio_dir, language, voice_id, prev_text, next_text)
            results[sid] = {"path": path, "duration": duration}
            scene["duration_seconds"] = duration
            if on_result:
                on_result(results)
        except Exception as e:
            results[sid] = {"error": str(e)}
            print(f"Scene {sid} narration failed: {e}")
            if "quota" in str(e).lower():
                # Every remaining scene would fail the same way - stop and report clearly
                for later in scenes[i + 1:]:
                    results.setdefault(later["scene_id"], {"error": "skipped: ElevenLabs quota exhausted"})
                break

        if progress_callback:
            progress_callback(i + 1, total)

    return results
