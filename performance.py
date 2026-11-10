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
    chunks, pos, lead = [], 0, 0.0
    for m in _PAUSE.finditer(text):
        piece = text[pos:m.start()].strip()
        if piece and words_of(piece):
            chunks.append([piece, 0.0])
        elif piece:  # only a cue so far - keep it for the next words
            text = text[:m.end()] + " " + piece + text[m.end():]
        seconds = PAUSE_SECONDS[m.group(1).upper()]
        if chunks:
            chunks[-1][1] += seconds
        else:
            lead += seconds  # a beat before the scene's first words
        pos = m.end()
    tail = text[pos:].strip()
    if tail:
        chunks.append([tail, 0.0])
    # A chunk that is only a cue has nothing to say - fold it into the next chunk
    merged = []
    for piece, pause in chunks:
        if merged and not words_of(merged[-1][0]):
            merged[-1] = [f"{merged[-1][0]} {piece}", pause]
        else:
            merged.append([piece, pause])
    spoken = [(p, s) for p, s in merged if words_of(p)] or [(scene["narration_text"], 0.0)]
    # ("", seconds) = silence only, before the first words
    return ([("", lead)] if lead else []) + spoken
