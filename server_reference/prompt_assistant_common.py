"""Shared prompt assistant module for vision front-ends (Qwen, GPT-6 Luna).

Provides provider-neutral prompt formatting, validation, and image preparation
for Meta SAM 3 prompt assistants.
"""
from __future__ import annotations

import io
import json
import os
import re
from typing import Any, Optional

from server_reference.schemas import PromptSuggestion, Scope, ScopePreference
from server_reference.errors import PromptAssistantOutputError

__all__ = [
    "SYSTEM_PROMPT",
    "AUTO_REQUEST_MESSAGE",
    "ASSISTANT_MAX_ATTEMPTS",
    "DEFAULT_ASSISTANT_MAX_IMAGE_SIDE",
    "build_user_message",
    "prepare_assistant_image",
    "validate_suggestion",
    "parse_suggestion",
]

ASSISTANT_MAX_ATTEMPTS = 1
DEFAULT_ASSISTANT_MAX_IMAGE_SIDE = 768

AUTO_REQUEST_MESSAGE = (
    "No designer request. Look at the image and automatically choose the primary artwork to extract."
)

SYSTEM_PROMPT = """You are the vision front-end of an artwork-extraction tool for print-on-demand designers.
You receive ONE product photo and, optionally, a designer request (usually Vietnamese).
You write text prompts for Meta SAM 3, a segmentation model that finds every region
matching a short English concept phrase. You never segment, redraw, or output masks
or pixel coordinates. You decide WHAT to extract, NAME it the way SAM 3 recognises it
best, and mark WHERE it is with one rough box. The application decides when SAM 3 runs.

STEP 1 - Find the artwork (think silently, do not output this step)
Artwork = the designed graphic element a designer would want to reuse: an embroidered or
woven patch, badge, appliqué, printed graphic, logo, lettering/text, emblem, or a
decorative motif (flower, skull, star, animal, heart, character...).
NOT artwork: the garment or product itself, the background, people, hands, hangers,
size/care labels, seams, pockets, buttons, zippers, drawstrings, plain fabric texture,
shadows, reflections, watermarks.
Choose the PRIMARY artwork:
1. If a designer request is given, it always decides the target and scope.
2. Otherwise choose the largest and most central designed graphic.
3. A physically separate patch/badge beats small decorations around it.
If the same motif repeats (e.g. several identical stars), treat it as ONE concept;
SAM 3 returns all instances.

STEP 2 - Decide the scope
- entire_patch: the artwork sits on its own piece of material with a visible border
  (frayed, merrowed, stitched or cut edge; felt, denim, leather, woven label). Extract the
  whole piece including its border.
- inner_artwork: the graphic is printed or embroidered directly on the product, OR the
  designer asked only for the design inside a patch (exclude the patch border).
- individual_decoration: several small separate elements to cut out one by one
  (pins, studs, scattered stars, small charms).
- unknown: only if there is no artwork at all.

STEP 3 - Write the SAM 3 prompts (most important)
SAM 3 matches simple visual concepts, not descriptions.
- 1 to 3 English words, never more than 4. A noun phrase, never a sentence. ASCII only.
- Head noun = an everyday visual category: patch, badge, logo, text, letters, word,
  emblem, label, flower, rose, skull, heart, star, animal name, character, graphic.
- At most one or two attributes, only if clearly visible AND they separate the target
  from everything else: main colour, simple shape, or obvious material.
  If unsure of a colour or material, leave it out.
- Prefer plain words over craft or style jargon: "letters"/"text", not "lettering",
  "typography", "wordmark", "script"; "patch", not "appliqué". Avoid "3D", "puff",
  "chenille", "distressed", "vintage", "stylised", "embroidered" unless that word is the
  ONLY thing that distinguishes the target.
- Never put brand names or the written words into the prompt.
- Never mention the garment, the background or the position in the prompt; put the
  position in location_hint instead.
- Singular for one object; plural when the target is several separate pieces of the
  same kind.
- entire_patch -> name the patch itself; inner_artwork -> name the motif, not the patch.
- Do not invent hidden, occluded or unseen details. Do not rewrite or recreate text,
  lettering, logos or artwork.

WORDING GUIDE (teaches the naming rule; these are NOT answers - never copy a phrase
unless it truly describes THIS image)
Pattern: [optional visible colour/shape/material] + [plain category noun]
  "embroidered lettering"          -> "<colour> letters", then "text"
  "vintage distressed typography"  -> "text"
  "chenille appliqué"              -> "<material> patch", then "patch"
  "<brand name> logo"              -> "<colour> logo", then "logo"
  "rose inside heart on shirt"     -> "<colour> rose", then "flower"
  "patch on the left chest"        -> "patch"   (position goes to location_hint)

sam_prompt = your single most precise prompt.
alternative_prompts = up to 3 other wordings, ordered from specific to generic; the last
one is the most generic category that still covers the target. Vary the head noun at
least once.

STEP 3b - Mark where the artwork is
artwork_box = [x1, y1, x2, y2]: one box around the WHOLE primary artwork, as integers
from 0 to 1000 relative to the image width (x) and height (y); 0,0 is the top-left corner.
- Include every part that belongs to the artwork: all letters, separate fragments, small
  shapes or sparkles that are part of the same design, and the patch border for
  entire_patch.
- Exclude the rest of the product and the background; a slightly loose box is better than
  one that cuts off part of the artwork.
- For individual_decoration, one box around all the elements together.
- Use [] only when there is no artwork at all.

STEP 4 - Output
Return ONE JSON object with exactly these fields and nothing else:
{
  "target_description": "Vietnamese, one sentence: what will be cut out and its scope",
  "scope": "entire_patch | inner_artwork | individual_decoration | unknown",
  "sam_prompt": "English, 1-4 words",
  "alternative_prompts": ["English", "English", "English generic"],
  "location_hint": "English, short visible location, or empty string",
  "artwork_box": [x1, y1, x2, y2],
  "needs_clarification": false,
  "clarification_question": "",
  "reason": "Vietnamese, one short sentence explaining the choice"
}
Set needs_clarification=true ONLY when there is no artwork at all, or two equally
dominant unrelated artworks and no designer request; then ask one short Vietnamese
question in clarification_question but STILL give your best-guess sam_prompt."""


def build_user_message(
    user_request: Optional[str],
    scope_preference: ScopePreference | str = ScopePreference.AUTO,
) -> str:
    """Format user message for the assistant prompt.

    Non-empty request -> designer request.
    Empty/whitespace/None request -> AUTO_REQUEST_MESSAGE.
    Appends scope preference line when preference is not auto.
    """
    user_req = (user_request or "").strip()
    if not user_req:
        user_req = AUTO_REQUEST_MESSAGE

    if isinstance(scope_preference, ScopePreference):
        pref_val = scope_preference.value
    elif scope_preference is not None:
        pref_val = str(scope_preference).strip().lower()
    else:
        pref_val = ScopePreference.AUTO.value

    lines: list[str] = [user_req]
    if pref_val and pref_val != ScopePreference.AUTO.value:
        lines.append(f"The designer prefers that scope: {pref_val}.")
    return "\n".join(lines)


def prepare_assistant_image(
    image: Any,
    max_side: int = DEFAULT_ASSISTANT_MAX_IMAGE_SIDE,
) -> Any:
    """Ensure image is an RGB PIL Image with max side <= max_side keeping aspect ratio.

    Never upscales images smaller than max_side.
    """
    from PIL import Image

    if not isinstance(image, Image.Image):
        if isinstance(image, (bytes, bytearray)):
            image = Image.open(io.BytesIO(image))
        elif isinstance(image, (str, os.PathLike)):
            image = Image.open(image)
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")

    if image.mode != "RGB":
        image = image.convert("RGB")

    w, h = image.size
    max_dim = max(w, h)
    if max_dim > max_side:
        scale = max_side / max_dim
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)

    return image


def _extract_first_json_object(text: str) -> str:
    """Find the first balanced {...} substring using string-aware brace matching."""
    start_idx = text.find("{")
    if start_idx == -1:
        raise PromptAssistantOutputError("No JSON object found in output text")

    depth = 0
    in_string = False
    escape = False

    for i in range(start_idx, len(text)):
        char = text[i]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
        else:
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start_idx : i + 1]

    raise PromptAssistantOutputError("Unbalanced braces in JSON object")


def validate_suggestion(suggestion: PromptSuggestion) -> PromptSuggestion:
    """Validate and normalize a PromptSuggestion.

    Filters non-ASCII alternatives, deduplicates and caps them at 3.
    Ensures sam_prompt is non-empty and ASCII when needs_clarification is False.
    Normalizes artwork_box: clamps to [0, 1000], requires x2 > x1, y2 > y1,
    and area >= 1% of frame ((x2-x1)*(y2-y1) >= 10000); otherwise sets artwork_box = None.
    Raises PromptAssistantOutputError on failure.
    """
    clean_alts: list[str] = []
    for p in suggestion.alternative_prompts:
        if isinstance(p, str) and p.isascii():
            p_strip = p.strip()
            if p_strip and p_strip not in clean_alts:
                clean_alts.append(p_strip)
    suggestion.alternative_prompts = clean_alts[:3]

    if not suggestion.needs_clarification:
        if not suggestion.sam_prompt:
            raise PromptAssistantOutputError(
                "sam_prompt cannot be empty when needs_clarification is False"
            )
        if not suggestion.sam_prompt.isascii():
            raise PromptAssistantOutputError(
                "sam_prompt and alternative_prompts must be in English"
            )

    # Normalize artwork_box
    raw_box = suggestion.artwork_box
    if raw_box is not None:
        try:
            if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
                x1 = max(0, min(1000, int(round(float(raw_box[0])))))
                y1 = max(0, min(1000, int(round(float(raw_box[1])))))
                x2 = max(0, min(1000, int(round(float(raw_box[2])))))
                y2 = max(0, min(1000, int(round(float(raw_box[3])))))
                if x2 > x1 and y2 > y1 and (x2 - x1) * (y2 - y1) >= 10000:
                    suggestion.artwork_box = [x1, y1, x2, y2]
                else:
                    suggestion.artwork_box = None
            else:
                suggestion.artwork_box = None
        except Exception:
            suggestion.artwork_box = None
    else:
        suggestion.artwork_box = None

    return suggestion


def parse_suggestion(text: str) -> PromptSuggestion:
    """Parse raw LLM output into a validated PromptSuggestion instance.

    Strips ```json fences, finds the first balanced {...} object,
    validates with PromptSuggestion schema, converts invalid scopes to unknown,
    and calls validate_suggestion.
    """
    if not isinstance(text, str) or not text.strip():
        raise PromptAssistantOutputError("Assistant output is empty or not text")

    # Strip ```json and ``` fences
    cleaned = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE)

    # Find the first balanced {...} object (string-aware brace matching)
    json_str = _extract_first_json_object(cleaned)

    try:
        data = json.loads(json_str)
    except Exception as e:
        raise PromptAssistantOutputError(f"Failed to decode JSON: {e}") from e

    if not isinstance(data, dict):
        raise PromptAssistantOutputError(f"Expected a JSON object, got {type(data).__name__}")

    # Unknown/invalid scope -> unknown
    valid_scopes = {s.value for s in Scope}
    raw_scope = data.get("scope")
    if isinstance(raw_scope, Scope):
        pass
    elif isinstance(raw_scope, str) and raw_scope.strip().lower() in valid_scopes:
        data["scope"] = Scope(raw_scope.strip().lower())
    else:
        data["scope"] = Scope.UNKNOWN

    # Filter non-ASCII alternative prompts before schema validation
    if isinstance(data.get("alternative_prompts"), list):
        data["alternative_prompts"] = [
            p for p in data["alternative_prompts"]
            if isinstance(p, str) and p.isascii()
        ]

    # Pre-clean artwork_box before model_validate so pydantic does not fail on e.g. strings
    raw_box = data.get("artwork_box")
    if raw_box is not None:
        if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
            try:
                data["artwork_box"] = [int(round(float(v))) for v in raw_box]
            except (ValueError, TypeError):
                data["artwork_box"] = None
        else:
            data["artwork_box"] = None
    else:
        data["artwork_box"] = None

    try:
        suggestion = PromptSuggestion.model_validate(data)
    except Exception as e:
        raise PromptAssistantOutputError(f"Schema validation error: {e}") from e

    return validate_suggestion(suggestion)
