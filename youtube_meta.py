"""YouTube title, description, chapters and tags for a finished documentary.
The model writes the words; chapter timestamps are computed from the real clip timings."""
from pydantic import BaseModel
from llm import generate_structured
from assembly import scene_start_times
from motion_generator import PAUSE_SECONDS, XFADE_SECONDS

INSTRUCTION = """You write the YouTube title and description for an illustrated documentary. The goal is the click: a viewer scrolling past must feel they NEED to know what happens - but the video must deliver on every promise. Professional, never cheap.

Use the psychology that makes people click, picking what fits THIS story:
- Curiosity gap: hint at a hidden truth or twist without giving it away ("...jo cameras par nahi dikhaya jata").
- Stakes and tension: what someone stands to lose or win, and the clock running.
- Contrast: expectation vs reality, glamour vs the cost behind it.
- Specificity: one concrete detail from the video (a time, a number, a name, an object) beats a vague adjective.
- Relatability: make the viewer see themselves or someone they know.
Write each title in a different style: e.g. one twist/reality, one emotional/relatable, one bold claim or question.

Rules:
- Titles: at most 70 characters, the hook in the first ~40 characters. Title Case or sentence case, at most ONE word in caps. No emojis, no "|" spam, at most one "|" to add a short context tag.
- Language: for a Hindi video write natural Hinglish in Roman letters (common spellings: sach, kahani, haqeeqat) mixed with English the way Indian YouTube creators do; for an English video, English.
- Honesty: use only facts, numbers and names that appear in the video. Never invent statistics, quotes or events. No fake urgency, no shock words the video doesn't earn.
- description_hook: 1-2 lines that appear above "Show more" - the strongest tension or question from the video. It must make people keep reading.
- description_body: 2 short paragraphs (2-3 sentences each) on what the viewer will discover, ending on the video's core message, without spoiling the reveal.
- chapter_titles: exactly one short, intriguing title (2-6 words) per section given, in the same order and language.
- hashtags: 4-6, most specific first, no spaces inside a tag.
- tags: 10-15 search phrases people would actually type, in English and the video's language."""


class Title(BaseModel):
    title: str
    style: str  # which hook it uses, e.g. "twist", "relatable", "question"


class YouTubeMeta(BaseModel):
    titles: list[Title]
    description_hook: str
    description_body: str
    chapter_titles: list[str]
    hashtags: list[str]
    tags: list[str]


def _timestamp(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 60}:{seconds % 60:02d}" if seconds < 3600 else \
        f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def chapter_sections(scenes: list) -> list:
    """[(start_seconds, beat, narration of that section)], one per run of scenes with the same beat.
    Times match the assembled video: clip = narration + pause + crossfade tail."""
    durations = [s["duration_seconds"] + PAUSE_SECONDS + XFADE_SECONDS for s in scenes]
    starts = scene_start_times(durations)
    sections = []
    for scene, start in zip(scenes, starts):
        if sections and sections[-1][1] == scene["beat"]:
            sections[-1][2].append(scene["narration_text"])
        else:
            sections.append((start, scene["beat"], [scene["narration_text"]]))
    # YouTube ignores chapters shorter than 10 s: fold those into the previous one
    merged = []
    for i, sec in enumerate(sections):
        end = sections[i + 1][0] if i + 1 < len(sections) else starts[-1] + durations[-1]
        if merged and end - sec[0] < 10:
            merged[-1][2].extend(sec[2])
        else:
            merged.append(sec)
    return [(round(start), beat, " ".join(lines)) for start, beat, lines in merged]


def generate_youtube_meta(state: dict, footer: str = "") -> dict:
    """One Gemini call. Returns titles, a ready-to-paste description (with chapters) and tags."""
    sections = chapter_sections(state["scenes"])
    prompt = (
        f"TOPIC: {state['topic']}\nVIDEO LANGUAGE: {state.get('language', 'hi')}\n"
        + (f"THIS VERSION'S ANGLE: {state['edit_instruction']}\n" if state.get("edit_instruction") else "")
        + (f"THUMBNAIL TEXT (titles should complement it, not repeat it): {state['thumbnail']['hook_text']}\n"
           if state.get("thumbnail") else "")
        + f"\nTHE VIDEO, IN {len(sections)} SECTIONS (write one chapter title for each):\n"
        + "\n".join(f"[{i + 1}] {beat}: {text}" for i, (_, beat, text) in enumerate(sections))
    )
    meta = generate_structured(prompt, INSTRUCTION, YouTubeMeta, label="YouTube title & description")

    chapter_titles = meta["chapter_titles"]
    chapters = [f"{_timestamp(start)} {chapter_titles[i] if i < len(chapter_titles) else beat.title()}"
                for i, (start, beat, _) in enumerate(sections)]
    if len(chapters) < 3:  # YouTube needs at least three chapters starting at 0:00
        chapters = []
    hashtags = " ".join("#" + h.lstrip("#").replace(" ", "") for h in meta["hashtags"])

    parts = [meta["description_hook"].strip(), meta["description_body"].strip()]
    if chapters:
        parts.append("Chapters\n" + "\n".join(chapters))
    if footer.strip():
        parts.append(footer.strip())
    parts.append(hashtags)

    return {
        "titles": [t["title"].strip() for t in meta["titles"]][:3],
        "description": "\n\n".join(parts),
        "tags": ", ".join(t.strip() for t in meta["tags"]),
    }
