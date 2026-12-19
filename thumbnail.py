import os
from typing import Literal
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel
from llm import generate_structured
from image_generator import _generate_raw_image, reference_image, IMAGE_WIDTH, IMAGE_HEIGHT

# Pillow here has no complex-script shaping (raqm), so Devanagari would render broken -
# the title is always in Latin letters (English, or Hinglish for Hindi videos)
FONT_PATHS = ["C:/Windows/Fonts/impact.ttf", "C:/Windows/Fonts/arialbd.ttf"]
TEXT_COLOR = "#FFFFFF"
HIGHLIGHT_COLOR = "#FFD400"

INSTRUCTION = """You design the YouTube thumbnail for an illustrated documentary so that it makes people want to click, while staying honest about what the video shows.

Return:
- hook_text: 2-4 words, at most 24 characters, curiosity-driven and specific to this story. Include the story's famous name (company, person, place) when it has one - e.g. "GOOGLE NE BADLA SAB", "HOW INFOSYS WON". Latin letters only: English, or punchy Hinglish in Roman letters with common spellings (jaankari, kahani, sach) for a Hindi video. No hashtags, no emojis, no misleading claims.
- highlight_word: the single most powerful word from hook_text (copied exactly).
- image_prompt: ONE bold, simple composition in at most 40 words that matches the video's overall tone (hopeful video -> confident or amazed faces, dark video -> tense ones) - either a close-up of the main named character with a strong, readable emotion, or the single most iconic object of the story. Prefer the real main character over generic or anonymous people. Dramatic lighting, high contrast, uncluttered. Put the subject on one side and leave the other ~45% of the frame as plain dark empty background for the title. Never ask for text, letters or logos in the image.
- characters: exact names (from the given list) who appear in the image, at most 2; empty for an object shot.
- text_side: "left" or "right" - the side that is left empty for the title."""


class ThumbnailIdea(BaseModel):
    hook_text: str
    highlight_word: str
    image_prompt: str
    characters: list[str]
    text_side: Literal["left", "right"]


def _idea(state: dict) -> dict:
    scenes = state["scenes"]
    key_lines = [s["narration_text"] for s in scenes if s["beat"] in ("HOOK", "REVEAL")] or \
                [s["narration_text"] for s in scenes[:3]]
    names = [c["name"] for c in state["bible"]["characters"]]
    prompt = (
        f"TOPIC: {state['topic']}\nVIDEO LANGUAGE: {state.get('language', 'hi')}\n"
        f"MAIN CHARACTER: {state['bible'].get('protagonist') or 'none'}\nCHARACTERS: {names}\n"
        + (f"THIS VERSION'S ANGLE: {state['edit_instruction']}\n" if state.get("edit_instruction") else "")
        + "KEY LINES FROM THE VIDEO:\n" + "\n".join(f"- {l}" for l in key_lines)
    )
    return generate_structured(prompt, INSTRUCTION, ThumbnailIdea, label="Thumbnail idea")


def _image_prompt(idea: dict, bible: dict) -> tuple:
    chars = {c["name"]: c for c in bible["characters"]}
    parts, refs = [bible["style_tokens"]], []
    if idea["characters"] and bible.get("people_tokens"):
        parts.append(bible["people_tokens"])
    parts.append(idea["image_prompt"])
    for name in idea["characters"][:2]:
        c = chars.get(name)
        if not c:
            continue
        ref = reference_image(c)
        if ref:
            refs.append(ref)
            parts.append(f"{name} ({c['visual_tokens']}) must look exactly like the person in reference image {len(refs)}")
        else:
            parts.append(f"{name}: {c['visual_tokens']}")
    parts += [f"Leave the {idea['text_side']} side of the frame as plain dark empty background",
              "No text, letters, numbers or logos anywhere in the image", bible.get("palette", "")]
    return ". ".join(p.strip().rstrip(".") for p in parts if p), refs


def _font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_PATHS:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def _wrap(words: list, font, max_width: float) -> list:
    lines, line = [], []
    for word in words:
        trial = " ".join(line + [word])
        if line and font.getlength(trial) > max_width:
            lines.append(line)
            line = [word]
        else:
            line.append(word)
    return lines + [line] if line else lines


def compose(base_path: str, hook_text: str, highlight_word: str, text_side: str, out_path: str) -> str:
    """Darkens the empty side and sets the title in big outlined letters, one word highlighted."""
    img = Image.open(base_path).convert("RGB").resize((IMAGE_WIDTH, IMAGE_HEIGHT), Image.LANCZOS)
    w, h = img.size

    # Gradient so the title stays readable over any image
    shade = Image.new("L", (w, 1))
    for x in range(w):
        t = x / w if text_side == "right" else 1 - x / w
        shade.putpixel((x, 0), int(210 * max(0.0, (t - 0.35) / 0.65) ** 0.8))
    img = Image.composite(Image.new("RGB", (w, h), "black"), img, shade.resize((w, h)))

    words = hook_text.upper().split()
    box_w, box_h = w * 0.46, h * 0.7
    for size in range(170, 40, -6):
        font = _font(size)
        lines = _wrap(words, font, box_w)
        line_h = size * 1.08
        if len(lines) <= 3 and len(lines) * line_h <= box_h and \
                all(font.getlength(" ".join(l)) <= box_w for l in lines):
            break

    draw = ImageDraw.Draw(img)
    margin = w * 0.05
    y = (h - len(lines) * line_h) / 2
    stroke = max(4, size // 14)
    for line in lines:
        line_w = font.getlength(" ".join(line))
        x = margin if text_side == "left" else w - margin - line_w
        for word in line:
            color = HIGHLIGHT_COLOR if word.strip(".,!?") == highlight_word.upper().strip(".,!?") else TEXT_COLOR
            draw.text((x, y), word, font=font, fill=color, stroke_width=stroke, stroke_fill="black")
            x += font.getlength(word + " ")
        y += line_h

    img.save(out_path, quality=92)
    return out_path


def make_thumbnail(state: dict, out_dir: str, attempt: int = 0) -> dict:
    """Designs and draws a click-worthy thumbnail that reflects the video. One Gemini call and
    one image (~0.005 pollen). Returns the info to store as state["thumbnail"]."""
    os.makedirs(out_dir, exist_ok=True)
    idea = _idea(state)
    prompt, refs = _image_prompt(idea, state["bible"])
    base, _ = _generate_raw_image(prompt, os.path.join(out_dir, f"thumbnail_base_{attempt}"),
                                  state["seed"] + 500_000 + attempt * 7919, refs)
    path = compose(base, idea["hook_text"], idea["highlight_word"], idea["text_side"],
                   os.path.join(out_dir, f"thumbnail_{attempt}.jpg"))
    return {"path": path, "hook_text": idea["hook_text"], "attempt": attempt}
