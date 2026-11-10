# Documentary Studio

Turns a topic into a narrated, illustrated documentary video in Hindi or English, ready for YouTube.

**Flow:** topic → script (you edit or refine it) → illustrations (you review and redo any) → narration, motion, crossfades and music → finished MP4 + captions + a recommended thumbnail.
Finished videos can be edited with a prompt ("focus on its products") - only the affected scenes are redone, and each edit is saved as a new version.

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

## Folders

- `projects/<date>_<topic>/` - each project's state (`project.json`), images, audio, clips and output; edits live in `versions/vN/`
- `style_samples/` - one-off style comparison images
- `generated_*`, `final_output/`, `muxed_clips/` - output of the first version of the tool (older videos)
