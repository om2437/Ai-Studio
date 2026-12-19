import difflib
import re
from typing import Literal
from pydantic import BaseModel
from llm import generate_structured
from languages import DEFAULT_LANGUAGE, words_per_minute
from performance import checked_performance, words_of, strip_stage_directions

SYSTEM_INSTRUCTION = """You break a documentary narration script into individual visual scenes.

RULES:
- Each scene should be 5-15 seconds of spoken narration (roughly {min_words}-{max_words} words at {wpm} words/min).
- If a beat's narration is longer than 15 seconds worth, split it into multiple scenes - never one giant scene.
- Every scene needs: the exact narration text for that scene, a visual description of what should be shown on screen, a mood tag, and which original beat it came from (HOOK/SETUP/RISE/EVIDENCE/REVEAL/REFLECTION).
- The visual description is an image-generation prompt: ONE clear, concrete, drawable moment in at most 40 words (subject, action, setting, camera angle). One main subject per image. For abstract lines, choose a concrete symbolic image instead of a literal one. Never ask for readable text, numbers, logos or signs in the image - image models garble text.
- CRITICAL: Every scene must also include a "characters" field (a list of exact character names present in that scene - use consistent naming for the same person across all scenes, e.g. always "Harshad Mehta" not sometimes "he" or "the broker") and a "location" field (a single exact location name, reused consistently across scenes that happen in the same place, e.g. always "Bombay Stock Exchange Trading Floor" not varying descriptions).
- If a scene has no clear named character (e.g. a pure text/data/establishing shot), use an empty list for "characters".
- "young_characters": the names from "characters" who appear noticeably younger in this scene than in most of the story (e.g. founders shown as students decades earlier). Use an empty list otherwise.
- Visual descriptions should vary shot type across the scene list - mix wide/establishing, medium, close-up, and detail/insert shots. Do not describe every scene as the same framing.
- Strip out [PAUSE] and [PAUSE-SHORT] markers from the narration_text field (it becomes the captions).
- "performance_text" is how the narrator should PERFORM narration_text: exactly the same words, plus
  * the script's [PAUSE] / [PAUSE-SHORT] markers where they were, and new ones where a joke needs a beat of silence before its punchline;
  * at most two delivery cues in square brackets, only from this list: [whispers] [sarcastic] [laughs] [chuckles] [sighs] [excited] [serious] [curious] [mischievously] [deadpan]. Put a cue right before the words it colours, e.g. "They were dreaming about his package. [PAUSE] [whispers] Of H200s." No other changes - do not add, drop or reword anything.
- Comic timing: a punchline may start its own short scene (from about 2 seconds), so the picture changes on the punch.
- scene_id is an integer starting at 1 and increasing by 1.
- "show_people": true if any person appears in the image (named or not), false for object, building or landscape shots. When false, the visual description must not mention any person, hand or figure.
- Never pick props that naturally carry writing or digits (clocks, newspapers, documents up close, screens with data, signs, brand names) - the image model turns them into garbled letters.
"""

# The scene planner writes before any image exists, so it must already think in the chosen style.
# Photographer words (lighting, lenses, materials) make the image model drift to photorealism.
STYLE_RULES = """
VISUAL STYLE OF THIS VIDEO (every visual description must be drawable in it): {style}
- Describe only shapes, subjects, actions, expressions and simple settings. Never use lighting, lens, camera-quality or material words (no "gleaming", "reflective", "glossy", "cinematic", "dramatic lighting", "bokeh", "photorealistic", "detailed", "dusk sky", "neon glow").
- Buildings, machines and objects should be described as simple drawn versions, never as realistic ones.
"""


def style_rules(style_choice: str = None) -> str:
    """Style-specific planning rules, or nothing when no style is known (older callers)."""
    from character_bible import STYLE_PRESETS  # local: character_bible is heavier and not always needed
    preset = STYLE_PRESETS.get(style_choice) if style_choice else None
    if not preset:
        return ""
    return STYLE_RULES.format(style=preset["description"]) + preset.get("scene_rule", "")


class Scene(BaseModel):
    scene_id: int
    beat: Literal["HOOK", "SETUP", "RISE", "EVIDENCE", "REVEAL", "REFLECTION"]
    narration_text: str
    visual_description: str
    mood: str
    shot_type: Literal["wide", "medium", "close-up", "insert"]
    characters: list[str]
    location: str
    young_characters: list[str] = []
    # Older projects have no flag; assume people may appear (the previous behaviour)
    show_people: bool = True
    # narration_text with pause markers and delivery cues; empty in older projects
    performance_text: str = ""


def scene_rules(language: str = DEFAULT_LANGUAGE, style_choice: str = None) -> str:
    """The breakdown rules with the word range matched to the language's speaking rate
    and, when known, the video's art style."""
    wpm = words_per_minute(language)
    rules = SYSTEM_INSTRUCTION.replace("{min_words}", str(round(wpm * 5 / 60))) \
        .replace("{max_words}", str(round(wpm * 15 / 60))).replace("{wpm}", str(wpm))
    return rules + style_rules(style_choice)


def estimate_duration_seconds(narration_text: str, language: str = DEFAULT_LANGUAGE) -> float:
    """Rough estimate from the language's natural narration pace."""
    word_count = len(narration_text.split())
    return round((word_count / words_per_minute(language)) * 60, 1)


def missing_phrases(script: str, scenes: list, min_words: int = 3) -> list:
    """Runs of script words that never made it into any scene's narration. Planners like to
    'tidy up' asides - which is often exactly where the joke was."""
    script = re.sub(r"^\W*(HOOK|SETUP|RISE|EVIDENCE|REVEAL|REFLECTION)\W*$", "", script, flags=re.M | re.I)
    a, b = words_of(script), words_of(" ".join(s["narration_text"] for s in scenes))
    ops = difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes()
    return [" ".join(a[i1:i2]) for op, i1, i2, _, _ in ops if op in ("delete", "replace") and i2 - i1 >= min_words]


def breakdown_scenes(approved_script: str, language: str = DEFAULT_LANGUAGE, style_choice: str = None) -> list:
    """Breaks an approved script into a structured list of scenes."""
    # Hand-edited or older scripts may still carry delivery notes; they must not be narrated
    approved_script = strip_stage_directions(approved_script)
    prompt = f"Break this script into scenes:\n\n{approved_script}"
    scenes = generate_structured(prompt, scene_rules(language, style_choice), list[Scene], label="Scene breakdown")

    # Completeness check: every word of the approved script must be narrated. One retry naming
    # what was dropped; if it still drops words, keep the result but say so in the log.
    missing = missing_phrases(approved_script, scenes)
    if missing:
        print(f"Scene breakdown dropped script words, retrying: {missing}")
        retry = generate_structured(
            prompt + "\n\nIMPORTANT: a previous attempt dropped these words. narration_text must contain EVERY "
                     "word of the script, unchanged, including: " + " | ".join(missing),
            scene_rules(language, style_choice), list[Scene], label="Scene breakdown (retry)")
        still = missing_phrases(approved_script, retry)
        if len(still) <= len(missing):
            scenes, missing = retry, still
        if missing:
            print(f"Scene breakdown still misses: {missing}")

    # Renumber defensively so file names and ordering never depend on the model counting right
    for i, scene in enumerate(scenes, start=1):
        scene["scene_id"] = i

    for scene in scenes:
        # Guardrail: a performance that changed the words is dropped, never narrated
        scene["performance_text"] = checked_performance(scene)
        scene["duration_seconds"] = estimate_duration_seconds(scene["narration_text"], language)

    return scenes
