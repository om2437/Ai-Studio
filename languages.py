# Narration languages. Projects saved before this existed have no "language" and are Hindi.
DEFAULT_LANGUAGE = "hi"

LANGUAGES = {
    # Measured pace of our ElevenLabs voice with the scripts' short dramatic sentences;
    # English measured ~124 wpm (2026-11-03), so it is not faster than Hindi here
    # default_voice: ElevenLabs voice used unless the user picks another (Bunty / Bill)
    "hi": {"name": "Hindi", "wpm": 135, "default_voice": "7b9mYhmnp0y2qSH1FnBL"},
    "en": {"name": "English", "wpm": 130, "default_voice": "pqHfZKP75CvOlQylNhV4"},
}


def words_per_minute(language: str) -> int:
    return LANGUAGES.get(language, LANGUAGES[DEFAULT_LANGUAGE])["wpm"]


def default_voice(language: str) -> str:
    return LANGUAGES.get(language, LANGUAGES[DEFAULT_LANGUAGE])["default_voice"]


def language_name(language: str) -> str:
    return LANGUAGES.get(language, LANGUAGES[DEFAULT_LANGUAGE])["name"]
