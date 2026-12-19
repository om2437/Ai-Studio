from llm import generate_text
from languages import DEFAULT_LANGUAGE, words_per_minute
from performance import strip_stage_directions

# This is our "style playbook" - baked in so every script follows it automatically.
# {language}, {tone} and {output_language} are filled in per project language.
PLAYBOOK = """You are an expert {language} documentary scriptwriter, writing for Indian YouTube audiences who enjoy true crime, mysteries, and unusual real-world stories.

You NEVER translate an existing script or video word-for-word. You always research and rebuild the story as an original narrative.

STRUCTURE - every script must follow these beats, clearly labeled. The notes after each beat tell YOU how to write it; they are never part of the script:
1. HOOK (first 10 seconds) - short, punchy sentences. A jarring detail or question. No wasted words.
2. SETUP - measured, clear pacing. Give essential context: who, where, when, why it matters.
3. RISE - tempo builds. Sentences get shorter as tension increases. Add layers and detail.
4. EVIDENCE - deliberate, matter-of-fact pacing. Let facts land without embellishment.
5. REVEAL - insert a [PAUSE] marker right before the key revelation line. Let it breathe.
6. REFLECTION - slow down. Softer tone. Leave room for the audience to sit with it.

TONE: {tone}

PAUSE MARKERS: Insert [PAUSE] wherever a beat of silence should land - especially before reveals or emotional turns. Insert [PAUSE-SHORT] for smaller breathing moments.

RESPECT RULE: If the story involves real victims or vulnerable people, humanize them before tragedy strikes. Never sensationalize suffering for shock value. Stay fact-based.

SPOKEN WORDS ONLY: every sentence under a heading is read aloud by the narrator, word for word. Never write directions about delivery, pacing, tone, music or the narrator - not in English, not in Hindi (e.g. "Pacing ab tez hoti hai", "Pacing ko thoda dheere kijiye", "Slow down here", "Softer tone"). Show pacing only through sentence length and [PAUSE] markers.

OUTPUT FORMAT: Write the script in {output_language}. Clearly label each beat with a heading. Include [PAUSE] markers inline. Do not add scene/visual directions yet - narration text only.
"""

LANGUAGE_RULES = {
    "hi": {
        "language": "Hindi",
        "tone": "Conversational-professional Hinglish (mix of Hindi and English as urban Indian audiences actually speak) - NOT formal news-anchor Hindi, NOT casual meme-speak. Think: a smart friend telling you a gripping true story.",
        "output_language": "Hindi/Hinglish (Roman or Devanagari, whichever renders more naturally - default to a natural mix)",
    },
    "en": {
        "language": "English",
        "tone": "Conversational-professional English documentary narration - NOT stiff news-anchor English, NOT casual slang. Simple, vivid words an Indian audience follows easily. Think: a smart friend telling you a gripping true story.",
        "output_language": "English only",
    },
}


def system_instruction(language: str = DEFAULT_LANGUAGE) -> str:
    return PLAYBOOK.format(**LANGUAGE_RULES.get(language, LANGUAGE_RULES[DEFAULT_LANGUAGE]))


def generate_script(topic: str, duration_minutes: int = 4, angle: str = "", language: str = DEFAULT_LANGUAGE) -> str:
    """Generates an original documentary script for a given topic in the chosen language,
    optionally steered by the user's own angle (what to focus on, tone, etc.)."""
    wpm = words_per_minute(language)
    name = LANGUAGE_RULES.get(language, LANGUAGE_RULES[DEFAULT_LANGUAGE])["language"]
    target_words = duration_minutes * wpm

    prompt = f"""Topic: {topic}
Target spoken duration: approximately {duration_minutes} minutes
Target word count: approximately {target_words} words (this is important - {name} narration runs about {wpm} words per minute when spoken naturally with pauses. Count roughly as you write and hit this target, do not fall significantly short.)

Research this topic conceptually from what you know, and write an original {name} documentary narration script following the structure and tone rules exactly. Distribute the word count across the six beats proportionally - HOOK and REVEAL can be slightly shorter and punchier, SETUP/RISE/EVIDENCE should carry most of the length since they build the story."""
    if angle.strip():
        prompt += f"\n\nUser's direction - follow it closely while keeping the structure and rules: {angle.strip()}"

    return strip_stage_directions(generate_text(prompt, system_instruction(language), label="Script generation"))


ROMANIZE_INSTRUCTION = """You convert Hindi/Hinglish text written in Devanagari into Roman (English) letters - the way Indians type Hinglish on WhatsApp, e.g. "Yeh kahani shuru hoti hai 1998 mein".
Transliterate only: keep the exact same words, word order and language. Do NOT translate anything into English and do not fix grammar. Words already in Roman letters stay as they are. Keep every beat heading and every [PAUSE] / [PAUSE-SHORT] marker exactly where it is. Output only the converted script."""


def romanize_script(script: str) -> str:
    """The same Hindi script written in English letters (no translation), for reading."""
    return generate_text(script, ROMANIZE_INSTRUCTION, label="Script romanization")


def revise_script(script: str, instructions: str, language: str = DEFAULT_LANGUAGE) -> str:
    """Rewrites a script to follow the user's instructions, keeping structure, rules and length."""
    prompt = f"""Here is the current script:

{script}

The user wants these changes: {instructions.strip()}

Return the full revised script. Change what the user asked for and keep everything else - the six labeled beats, [PAUSE] markers, tone rules and roughly the same word count. Output only the script."""
    return strip_stage_directions(generate_text(prompt, system_instruction(language), label="Script revision"))
