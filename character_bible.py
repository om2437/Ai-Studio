from collections import Counter
from pydantic import BaseModel
from llm import generate_structured

# Each preset has a human-readable description (shown in the UI and given to the bible
# writer) and short "tokens" that lead every image prompt. Image models weight the start
# of a prompt most heavily and may cut off long prompts, so the style goes first and short.
STYLE_PRESETS = {
    "flat_cartoon": {
        "description": "Flat 2D cartoon illustration, bold clean outlines, simple flat color fills, minimal shading, no photorealism - think modern animated explainer video style.",
        "tokens": "flat 2D vector cartoon illustration, bold clean outlines, flat color fills, minimal shading, animated explainer video style, not a photo",
    },
    "sketch": {
        "description": "Hand-drawn ink sketch style, loose expressive linework, cross-hatching for shading, limited muted color wash, storyboard/editorial illustration feel - explicitly NOT photorealistic.",
        "tokens": "hand-drawn pen and ink sketch, loose expressive linework, cross-hatching, muted watercolor wash, editorial storyboard illustration, not a photo",
    },
    "graphic_novel": {
        "description": "Bold graphic novel / comic book illustration style, strong black outlines, flat dramatic color blocking, halftone shading - stylized, explicitly not photorealistic or painterly.",
        "tokens": "graphic novel comic panel illustration, thick black ink outlines, flat dramatic color blocking, halftone shading, not a photo",
    },
    "paper_cutout": {
        "description": "Flat paper-cutout / collage illustration style, simple geometric shapes, layered flat colors, minimal detail - explicitly not realistic or photographic.",
        "tokens": "layered paper cutout collage illustration, simple geometric shapes, textured craft paper, flat layered colors, soft drop shadows, not a photo",
    },
    "stickman": {
        "description": "Simple stick figure doodle style - every person is a stick figure with a round white head, a minimal smiley-style face and thin black line limbs. People are told apart only by one signature item (hat, glasses, tie, hair tuft, prop or a single accent colour). Clean minimal line-drawn backgrounds with a few flat colour accents - fun explainer video look, explicitly not realistic.",
        "tokens": "simple black line doodle, flat 2D drawing on a clean white background, minimal line-drawn shapes, few flat colour accents, fun explainer video style, not a photo",
        # Only added when the scene shows people - in an object shot it would invite stray figures
        "people_tokens": "every person drawn as a stick figure with a round white head, dot eyes and thin black line limbs",
        "scene_rule": "- STICK FIGURE COMEDY: favour scenes where stick figures DO something funny and visual - exaggerated reactions (jaw on the floor, sweat drops, hands on head), slapstick, visual gags that land the narration's punchline. At most one scene in three may be an object-only shot. Objects are drawn as simple doodles.\n",
        # Stick figures have no faces or bodies to tell apart, so identity lives in one accessory
        "character_rule": "STICK FIGURE CHARACTERS: everyone is the same basic stick figure, so visual_tokens (and young_visual_tokens) must be: \"stick figure\" + ONE OR TWO signature items WORN ON THE HEAD OR FACE that make this person instantly recognisable and different from every other character. Pick items that are UNUSUAL for the story's setting and visible from far away - a brightly coloured hat or cap, a big hairstyle, a coloured headband, round glasses, a mustache (e.g. \"stick figure, bright yellow cap, thick black mustache\", \"stick figure, white turban, round glasses\"). Never use handheld props (cards, phones, briefcases) or ordinary clothing that bystanders would also wear (ties, suits, shirts) - the image model copies those onto everyone. Exception: if the person has a world-famous outfit trademark (e.g. Jensen Huang's black leather jacket), add it as the SECOND item - the first item must still be on the head or face. No two characters may share a signature item. No skin tone, face shape or build details.",
        # Phrased positively: image models often ignore \"no X\" and draw X anyway
        "distinct_rule": "every other figure is a completely plain stick figure with a bare round head and no accessories",
    },
}

# How scene images keep extra people from copying the main character, for styles without their own rule
DEFAULT_DISTINCT_RULE = "any other people must look clearly different (different ages, faces, hair and clothing)"

SYSTEM_INSTRUCTION = """You create a "Style and Character Bible" for an illustrated documentary.

You will be given: a locked art style description (do not change or reinterpret it), a list of exact character names, and a list of exact location names.

Our image generator has no reference-image upload, so consistency depends on reusing the EXACT SAME text every time a character or location appears. Image prompts must stay short, so for every character and location write BOTH:
- "description": a detailed art-director paragraph (face, hair, build, clothing, age, distinguishing features / architecture, colors, lighting, landmarks).
- "visual_tokens": a compressed version of at most 20 words - only the most visually distinctive, drawable traits (e.g. "Indian man, 70s, silver swept-back hair, rimless glasses, navy suit, slim build"). No names, no backstory, no style words.

"palette" is 1-2 sentences of colour palette and mood that fit the locked style - never drift toward photorealism.
"young_visual_tokens": ONLY for characters listed under YOUNG APPEARANCES - the same person at that younger age in at most 20 words (same ethnicity and face shape, younger features, hair and clothes of that era). Leave it empty for everyone else.

"protagonist" is the single central character - it must exactly match one name in the characters list (or be empty if there are no characters).

Use the EXACT names given to you - do not rename, shorten, or rephrase them.
"""


class Entity(BaseModel):
    name: str
    description: str
    visual_tokens: str
    young_visual_tokens: str = ""


class Bible(BaseModel):
    palette: str
    characters: list[Entity]
    locations: list[Entity]
    protagonist: str


def generate_bible(approved_script: str, scenes: list, style_choice: str) -> dict:
    """Generates a reusable style/character/location bible, with the art style locked
    by the user's choice rather than inferred, and character/location names taken
    directly from the scenes' own tags so they match exactly later."""
    preset = STYLE_PRESETS.get(style_choice, STYLE_PRESETS["flat_cartoon"])

    # Collect exact character/location names directly from scene tags
    character_names = set()
    location_names = set()
    character_counts = Counter()
    young_names = set()

    for s in scenes:
        for c in s.get("characters", []):
            character_names.add(c)
            character_counts[c] += 1
        if s.get("location"):
            location_names.add(s["location"])
        young_names.update(s.get("young_characters", []))

    prompt = f"""LOCKED STYLE: {preset['description']}

CHARACTER NAMES (use exactly): {sorted(character_names)}

LOCATION NAMES (use exactly): {sorted(location_names)}

YOUNG APPEARANCES (also write young_visual_tokens for these): {sorted(young_names & character_names) or 'none'}
{preset.get('character_rule', '')}
SCRIPT (for context only):
{approved_script}
"""

    bible = generate_structured(prompt, SYSTEM_INSTRUCTION, Bible, label="Style bible")

    # The style itself is never left to the model - it comes straight from the preset
    bible["style_tokens"] = preset["tokens"]
    bible["style"] = f"{preset['description']} {bible['palette']}"
    bible["distinct_rule"] = preset.get("distinct_rule", DEFAULT_DISTINCT_RULE)
    bible["people_tokens"] = preset.get("people_tokens", "")

    # Safety net: if the model didn't pick a valid protagonist, use whoever appears most
    names = {c["name"] for c in bible["characters"]}
    if bible.get("protagonist") not in names and character_counts:
        bible["protagonist"] = character_counts.most_common(1)[0][0]

    return bible
