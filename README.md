# Documentary Studio

**Type a topic and get back a narrated, illustrated documentary video in Hindi or English, ready for YouTube.**

An AI video pipeline built in Python. It writes the script, plans the scenes, draws consistent illustrations, records an acted voice-over and edits it all into a finished MP4 with captions and a thumbnail. You stay in control at the points that matter: you edit the script and approve every image before anything is rendered.

![Stills from a generated documentary on India's campus placement season](docs/demo_frames.jpg)
<sub>Stills from a generated 4-minute Hindi documentary on the campus placement season (graphic-novel style).</sub>

## What it does

- **Topic → script:** writes a documentary script with a hook, a rising story, evidence and a reveal. You can edit it by hand or ask for changes in plain words.
- **Script → scenes:** splits the script into scenes, each with a shot type, mood, location and cast.
- **Consistent characters:** builds a "character bible" and reference sheets, so the same person looks the same in every scene.
- **Illustrations with automatic QA:** every image is checked by a vision model for scene match, style and garbled text. Failed images are regenerated with a repair prompt, and the better of two candidates is kept. Quality numbers are tracked per run.
- **Acted narration:** ElevenLabs v3 voice-over with real timed pauses and delivery cues (`[whispers]`, `[PAUSE]`). Each scene's real audio length drives the video timing.
- **Video editing:** slow camera moves (zoom and pan), crossfades, optional mood-matched background music that dips under the voice, plus SRT captions.
- **Thumbnail:** generates a thumbnail idea and composes the title text over the artwork.
- **Prompt-based edits:** "focus on its products" re-plans the video, redoes only the scenes that changed and saves each edit as a new version. You can also re-voice an existing video with a new script.

## How it works

```mermaid
flowchart LR
    A[Topic] --> B[Script<br/>Gemini]
    B -->|you edit| C[Scene plan +<br/>character bible]
    C --> D[Images<br/>Pollinations]
    D --> E{Vision QA<br/>Gemini}
    E -->|fail| D
    E -->|pass| F[You review<br/>and redo any]
    F --> G[Narration<br/>ElevenLabs]
    G --> H[Motion + crossfades<br/>+ music · FFmpeg]
    H --> I[MP4 + SRT<br/>+ thumbnail]
```

Each project's state is saved to `project.json` after every stage. A failed or interrupted run picks up where it stopped and never pays twice for images or narration that already exist.

## Engineering highlights

- **Built to survive failures:** retries with exponential backoff, fallback to a second model when the main one is overloaded (503), and a clean stop when a daily quota runs out instead of failing scene by scene.
- **Cost-aware:** image QA runs on a separate model so it doesn't use up the free-tier quota the script stages need. Edits regenerate only the scenes that changed.
- **Timing from real audio:** clip lengths come from the measured narration, so the voice and visuals never drift.
- **Smooth motion:** the camera move is rendered on a 2× canvas to remove the jitter of FFmpeg's `zoompan`.
- **Handles odd inputs:** images FFmpeg can't decode are re-encoded with Pillow and retried.

## Tech stack

Python · Streamlit · Google Gemini (`google-genai`) · Pollinations (FLUX image models) · ElevenLabs · FFmpeg · Pillow · Pydantic · SQLite

## Setup

1. Python 3.11+ and [ffmpeg](https://ffmpeg.org/) (with `ffprobe`) on your PATH.
2. Install:
   ```
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Create `.env` in this folder:
   ```
   GEMINI_API_KEY=...          # scripts, scene planning, image checks (Google AI Studio)
   POLLINATIONS_TOKEN=sk_...   # illustrations (enter.pollinations.ai)
   ELEVENLABS_API_KEY=...      # narration voices
   ```
   Optional overrides:
   - `GEMINI_TEXT_MODEL`, `GEMINI_QA_MODEL` - change the Gemini models
   - `GEMINI_FALLBACK_MODEL` - used when the text model is overloaded (503); defaults to the QA model
   - `POLLINATIONS_IMAGE_MODEL` - change the image model (default `black-forest-labs/flux.2-klein-4b`)
   - `ELEVENLABS_MODEL` - narration model (default `eleven_v3`, which acts out cues like [whispers]; `eleven_multilingual_v2` for the steadier older model)
   - `ELEVENLABS_STABILITY` - lower = more acted delivery (v3 accepts only 0, 0.5 or 1)
   - `ELEVENLABS_VOICE_ID` - voice for projects made before voices were chosen per project

## Run

```
streamlit run app.py
```

Projects are listed on the left. Each project has **Script**, **Gallery** and **Versions** (when edited) in the top-right corner.

## Costs per ~4-minute video (approximate)

| Service | What | Cost |
|---|---|---|
| Pollinations | ~26 images (scenes + character sheets) + thumbnail | ~0.14 pollen (~₹20) |
| ElevenLabs | ~550 words of narration | from your ElevenLabs credits |
| Gemini | script, scenes, bible, image checks | free tier: 20 requests/day per model |

Redoing an image costs ~0.005 pollen. Edits only pay for the scenes that change.

## Background music (optional)

Put royalty-free tracks (e.g. from the YouTube Audio Library) in a `music/` folder.
A track whose file name contains the video's mood word is picked first - name them like
`tense_dark_pulse.mp3`, `hopeful_piano.mp3`, `mysterious_ambient.mp3`. Otherwise one is picked per project.
The music plays softly and dips automatically whenever the narrator speaks. With no `music/` folder, videos have narration only.

## Project structure

| File | Role |
|---|---|
| `app.py` | Streamlit interface |
| `pipeline.py` | Runs the stages, saves and resumes project state |
| `script_generator.py` | Script writing and refinement |
| `scene_breakdown.py` | Script → scenes |
| `character_bible.py` | Visual styles, characters and locations |
| `image_generator.py` | Image prompts, reference sheets, vision QA |
| `performance.py`, `narration_generator.py` | Pauses, delivery cues and text-to-speech |
| `motion_generator.py` | Camera moves on each still |
| `assembly.py` | Crossfades, music, captions, final render |
| `thumbnail.py` | Thumbnail idea and composition |
| `editor.py` | Prompt-based edits, versions, re-voicing |
| `llm.py` | Gemini calls, retries, fallbacks |

Generated projects live in `projects/<date>_<topic>/` (not committed).
