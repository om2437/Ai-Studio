"""How a narration line is performed: pause markers and delivery cues on top of the plain words.

The scene planner writes `performance_text` (the words + [PAUSE] markers + cues like [whispers]).
Captions keep using the plain `narration_text`. Code - not the model - decides whether a
performance is safe to use, and splits it into chunks with real silence between them.
"""
import re

# Silence inserted for each marker. The script uses these to land punchlines.
PAUSE_SECONDS = {"PAUSE": 0.9, "PAUSE-SHORT": 0.35}

# Cues ElevenLabs v3 performs. Older models would read them aloud, so they are stripped there.
DELIVERY_CUES = ("whispers", "sarcastic", "laughs", "chuckles", "sighs", "excited", "serious",
                 "curious", "mischievously", "deadpan")

_PAUSE = re.compile(r"\[(PAUSE-SHORT|PAUSE)\]", re.IGNORECASE)
_CUE = re.compile(r"\[(" + "|".join(DELIVERY_CUES) + r")\]\s*", re.IGNORECASE)
_ANY_BRACKET = re.compile(r"\[[^\]]*\]")


# Writing notes a model sometimes leaves in the narration ("Pacing ab tez hoti hai.", "Softer tone.").
# A pacing word only counts when an instruction follows it: "the tempo of the investigation" and
# "he was pacing the room" are story; "camera" or "music" alone also appear in real narration.
_DIRECTION = re.compile(
    r"\b(?:(?:pacing|pace|tempo)\s+(?:ab|ko|now|here|should|is|gets?|becomes?|slows?|picks?|increases?|"
    r"builds?|quickens?|tez|dheere|dheemi|dheema|badh)|(?:soft|slow)(?:er)? tone|tone ko|slow down here|"
    r"narrator\s+(?:pauses|slows|whispers)|voice-?over|music (?:fades?|swells?|builds?|stops?|kicks in))\b",
    re.IGNORECASE)
_SENTENCE_END = re.compile(r"(?<=[.!?।])\s+")


def strip_stage_directions(script: str) -> str:
    """Removes sentences that direct the delivery instead of telling the story, so they are
    never narrated. Headings, [PAUSE] markers and every other sentence stay as written."""
    lines = []
    for line in (script or "").split("\n"):
        if line.lstrip().startswith("#"):
            lines.append(line)
            continue
        # Parenthesised asides like "(slow down)" are always directions
        line = re.sub(r"\s*\((?:[^()]*?)\)", lambda m: "" if _DIRECTION.search(m.group(0)) else m.group(0), line)
        kept = [s for s in _SENTENCE_END.split(line) if not _DIRECTION.search(_ANY_BRACKET.sub("", s))]
        cleaned = " ".join(kept)
        # A pause marker left at the start of a line, or two in a row, is noise
        cleaned = re.sub(r"(\[(?:PAUSE-SHORT|PAUSE)\]\s*){2,}", lambda m: m.group(0).split("]")[0] + "] ", cleaned)
        lines.append(cleaned.rstrip() if cleaned.strip() or not line.strip() else "")
    return "\n".join(lines)


def words_of(text: str) -> list:
    """The spoken words only, for comparing two versions of a line."""
    return re.findall(r"[^\W_]+(?:'[^\W_]+)?", _ANY_BRACKET.sub(" ", text or "").lower())


def checked_performance(scene: dict) -> str:
    """The scene's performance text if it says exactly the narration's words, else "".
    Unknown bracket cues are removed so they are never read aloud."""
    perf = scene.get("performance_text") or ""
    if not perf.strip():
        return ""
    perf = _ANY_BRACKET.sub(lambda m: m.group(0) if _PAUSE.fullmatch(m.group(0)) or _CUE.match(m.group(0)) else "", perf)
    perf = re.sub(r"\s{2,}", " ", perf).strip()
    return perf if words_of(perf) == words_of(scene.get("narration_text", "")) else ""


def performance_chunks(scene: dict, cues: bool) -> list:
    """[(text_to_speak, silence_after_seconds)] for a scene. Falls back to the plain narration.
    cues=False strips delivery cues (for models that would read them out)."""
    text = scene.get("performance_text") or scene["narration_text"]
    if not cues:
        text = _CUE.sub("", text)
    # Split into alternating text / pause-marker tokens; never edit the string while scanning it
    chunks, lead, held_cues = [], 0.0, ""
    for token in re.split(r"(\[(?:PAUSE-SHORT|PAUSE)\])", text, flags=re.IGNORECASE):
        piece = token.strip()
        pause = _PAUSE.fullmatch(piece)
        if pause:
            seconds = PAUSE_SECONDS[pause.group(1).upper()]
            if chunks:
                chunks[-1][1] += seconds
            else:
                lead += seconds  # a beat before the scene's first words
        elif piece and not words_of(piece):
            held_cues += piece + " "  # a cue with no words yet ("[whispers] [PAUSE] Shut up.") waits for them
        elif piece:
            chunks.append([(held_cues + piece).strip(), 0.0])
            held_cues = ""
    spoken = [(p, s) for p, s in chunks] or [(scene["narration_text"], 0.0)]
    # ("", seconds) = silence only, before the first words
    return ([("", lead)] if lead else []) + spoken
