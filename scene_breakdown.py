from typing import Literal
from pydantic import BaseModel
from llm import generate_structured
from languages import DEFAULT_LANGUAGE, words_per_minute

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
- Strip out [PAUSE] and [PAUSE-SHORT] markers from the narration_text field, but use their presence to inform pacing/mood.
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


def breakdown_scenes(approved_script: str, language: str = DEFAULT_LANGUAGE, style_choice: str = None) -> list:
    """Breaks an approved script into a structured list of scenes."""
    scenes = generate_structured(
        f"Break this script into scenes:\n\n{approved_script}",
        scene_rules(language, style_choice),
        list[Scene],
        label="Scene breakdown",
    )

    # Renumber defensively so file names and ordering never depend on the model counting right
    for i, scene in enumerate(scenes, start=1):
        scene["scene_id"] = i

    # Add calculated duration to each scene
    for scene in scenes:
        scene["duration_seconds"] = estimate_duration_seconds(scene["narration_text"], language)

    return scenes
