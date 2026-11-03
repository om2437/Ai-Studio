import os
from dotenv import load_dotenv
from elevenlabs.client import ElevenLabs
from mutagen.mp3 import MP3
from llm import with_retries
from languages import default_voice

load_dotenv()

MIN_VALID_MP3_BYTES = 2000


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


def generate_scene_narration(scene: dict, audio_dir: str, language: str = "hi", voice_id: str = None) -> tuple:
    """Generates narration audio for one scene. Returns (file_path, actual_duration_seconds)."""
    client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))
    voice_id = voice_id or voice_for(language)
    path = os.path.join(audio_dir, f"scene_{scene['scene_id']:02d}.mp3")

    def call():
        audio_stream = client.text_to_speech.convert(
            voice_id=voice_id,
            model_id="eleven_multilingual_v2",  # speaks both Hindi and English
            text=scene["narration_text"],
            output_format="mp3_44100_128",
        )
        # Stream into memory first so a failure mid-stream never leaves a broken file behind
        data = b"".join(audio_stream)
        if len(data) < MIN_VALID_MP3_BYTES:
            raise RuntimeError(f"ElevenLabs returned only {len(data)} bytes of audio")
        return data

    data = with_retries(call, label=f"Narration scene {scene['scene_id']}")
    with open(path, "wb") as f:
        f.write(data)

    # Measure the REAL duration - this becomes the source of truth for timing
    actual_duration = MP3(path).info.length
    return path, actual_duration


def generate_all_narration(scenes: list, audio_dir: str, existing: dict = None, progress_callback=None,
                           language: str = "hi", voice_id: str = None) -> dict:
    """Generates narration for every scene, reusing audio already generated for this project
    (so a retry doesn't burn TTS credits twice).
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
            path, duration = generate_scene_narration(scene, audio_dir, language, voice_id)
            results[sid] = {"path": path, "duration": duration}
            scene["duration_seconds"] = duration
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
