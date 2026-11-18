"""Tests for parse_suggestion in qwen_prompt_assistant."""
from __future__ import annotations

import pytest

from server_reference.qwen_prompt_assistant import (
    PromptAssistantOutputError,
    parse_suggestion,
)
from server_reference.schemas import PromptSuggestion, Scope


def test_parse_plain_json():
    """Parser handles clean, plain JSON without markdown fences."""
    raw = """
    {
        "target_description": "Square chest patch with flower",
        "scope": "entire_patch",
        "sam_prompt": "square embroidered fabric patch",
        "alternative_prompts": ["square badge", "fabric applique"],
        "location_hint": "chest area",
        "needs_clarification": false,
        "clarification_question": "",
        "reason": "Designer requested the complete outer patch"
    }
    """
    sug = parse_suggestion(raw)
    assert sug.target_description == "Square chest patch with flower"
    assert sug.scope == Scope.ENTIRE_PATCH
    assert sug.sam_prompt == "square embroidered fabric patch"
    assert sug.alternative_prompts == ["square badge", "fabric applique"]
    assert sug.location_hint == "chest area"
    assert sug.needs_clarification is False
    assert sug.clarification_question == ""
    assert sug.reason == "Designer requested the complete outer patch"


def test_parse_fenced_json():
    """Parser handles JSON wrapped in ```json ... ``` fences."""
    raw = """```json
    {
        "target_description": "Embroidered rose",
        "scope": "inner_artwork",
        "sam_prompt": "red embroidered rose flower",
        "alternative_prompts": ["embroidered rose"],
        "location_hint": "left collar",
        "needs_clarification": false,
        "clarification_question": "",
        "reason": "Extracted the inner rose motif"
    }
    ```"""
    sug = parse_suggestion(raw)
    assert sug.scope == Scope.INNER_ARTWORK
    assert sug.sam_prompt == "red embroidered rose flower"


def test_parse_fenced_json_without_lang():
    """Parser handles JSON wrapped in plain ``` ... ``` fences."""
    raw = """```
    {
        "target_description": "Embroidered star",
        "scope": "individual_decoration",
        "sam_prompt": "golden embroidered star decoration",
        "alternative_prompts": [],
        "needs_clarification": false
    }
    ```"""
    sug = parse_suggestion(raw)
    assert sug.scope == Scope.INDIVIDUAL_DECORATION
    assert sug.sam_prompt == "golden embroidered star decoration"


def test_parse_prose_around_json():
    """Parser extracts JSON when preceded and followed by assistant prose."""
    raw = """Here is the suggested segmentation prompt for SAM 3:

```json
{
    "target_description": "Circular hat patch",
    "scope": "entire_patch",
    "sam_prompt": "circular embroidered hat patch",
    "alternative_prompts": ["round patch"],
    "location_hint": "front visor",
    "needs_clarification": false,
    "clarification_question": "",
    "reason": "Identified the round patch on the front visor."
}
```

Please confirm or edit this prompt in the UI before segmenting!"""
    sug = parse_suggestion(raw)
    assert sug.target_description == "Circular hat patch"
    assert sug.sam_prompt == "circular embroidered hat patch"
    assert sug.scope == Scope.ENTIRE_PATCH


def test_parse_nested_braces_inside_strings():
    """Parser handles string values containing curly braces without breaking."""
    raw = """{
        "target_description": "A patch with {curly} and {nested} braces inside description",
        "scope": "entire_patch",
        "sam_prompt": "patch with {custom} embroidery",
        "alternative_prompts": ["patch with {alt} text"],
        "location_hint": "center",
        "needs_clarification": false,
        "clarification_question": "",
        "reason": "String has {braces} and escaped quotes \\"like {this}\\""
    }"""
    sug = parse_suggestion(raw)
    assert sug.target_description == "A patch with {curly} and {nested} braces inside description"
    assert sug.sam_prompt == "patch with {custom} embroidery"
    assert sug.alternative_prompts == ["patch with {alt} text"]
    assert "braces" in sug.reason


def test_parse_invalid_json_raises_error():
    """Malformed or non-JSON text raises PromptAssistantOutputError."""
    with pytest.raises(PromptAssistantOutputError):
        parse_suggestion("Sorry, I cannot identify any artwork in this image.")

    with pytest.raises(PromptAssistantOutputError):
        parse_suggestion("")

    with pytest.raises(PromptAssistantOutputError):
        parse_suggestion(None)  # type: ignore[arg-type]

    # Unbalanced braces
    with pytest.raises(PromptAssistantOutputError):
        parse_suggestion('{"sam_prompt": "patch", "scope": "entire_patch"')

    # Non-object JSON (array)
    with pytest.raises(PromptAssistantOutputError):
        parse_suggestion('["entire_patch", "square patch"]')


def test_parse_alternatives_trimmed_to_3_and_deduplicated():
    """alternative_prompts should be deduplicated and trimmed to max 3 items."""
    raw = """{
        "target_description": "Badge",
        "scope": "entire_patch",
        "sam_prompt": "main prompt",
        "alternative_prompts": ["alt1", "alt2", "alt1", "alt3", "alt4", "alt5"],
        "needs_clarification": false
    }"""
    sug = parse_suggestion(raw)
    assert sug.alternative_prompts == ["alt1", "alt2", "alt3"]


def test_parse_bad_scope_becomes_unknown():
    """Unknown, invalid, or missing scope should default to Scope.UNKNOWN."""
    # Unknown string scope
    raw_invalid = """{
        "target_description": "Test",
        "scope": "some_arbitrary_unsupported_scope",
        "sam_prompt": "valid prompt",
        "needs_clarification": false
    }"""
    sug_invalid = parse_suggestion(raw_invalid)
    assert sug_invalid.scope == Scope.UNKNOWN

    # Missing scope key
    raw_missing = """{
        "target_description": "Test",
        "sam_prompt": "valid prompt",
        "needs_clarification": false
    }"""
    sug_missing = parse_suggestion(raw_missing)
    assert sug_missing.scope == Scope.UNKNOWN

    # Non-string scope key
    raw_number = """{
        "target_description": "Test",
        "scope": 999,
        "sam_prompt": "valid prompt",
        "needs_clarification": false
    }"""
    sug_number = parse_suggestion(raw_number)
    assert sug_number.scope == Scope.UNKNOWN


def test_empty_sam_prompt_rule():
    """Empty or blank sam_prompt is invalid when needs_clarification is False, valid when True."""
    # Empty sam_prompt when needs_clarification is False -> error
    raw_empty = """{
        "target_description": "Unclear object",
        "scope": "unknown",
        "sam_prompt": "",
        "needs_clarification": false
    }"""
    with pytest.raises(PromptAssistantOutputError, match="sam_prompt cannot be empty"):
        parse_suggestion(raw_empty)

    # Whitespace only sam_prompt when needs_clarification is False -> error
    raw_whitespace = """{
        "target_description": "Unclear object",
        "scope": "unknown",
        "sam_prompt": "   ",
        "needs_clarification": false
    }"""
    with pytest.raises(PromptAssistantOutputError, match="sam_prompt cannot be empty"):
        parse_suggestion(raw_whitespace)

    # Empty sam_prompt when needs_clarification is True -> valid
    raw_clarify = """{
        "target_description": "Multiple patches detected",
        "scope": "unknown",
        "sam_prompt": "",
        "needs_clarification": true,
        "clarification_question": "Do you want the left patch or the right patch?",
        "reason": "Image has two distinct embroidered patches."
    }"""
    sug_clarify = parse_suggestion(raw_clarify)
    assert sug_clarify.needs_clarification is True
    assert sug_clarify.sam_prompt == ""
    assert sug_clarify.clarification_question == "Do you want the left patch or the right patch?"


def test_vietnamese_sam_prompt_rejected_when_not_clarifying():
    """Non-ASCII (e.g. Vietnamese) sam_prompt is rejected when needs_clarification is False."""
    raw = """{
        "target_description": "Bông hoa đỏ",
        "scope": "inner_artwork",
        "sam_prompt": "bông hoa thêu màu đỏ",
        "needs_clarification": false
    }"""
    with pytest.raises(PromptAssistantOutputError, match="must be in English"):
        parse_suggestion(raw)


def test_vietnamese_alternatives_dropped():
    """Non-ASCII alternatives are dropped, keeping only ASCII alternatives."""
    raw = """{
        "target_description": "Hoa thêu trên túi",
        "scope": "inner_artwork",
        "sam_prompt": "embroidered flower",
        "alternative_prompts": ["hoa thêu", "red flower", "hoa đỏ thêu", "embroidered poppy"],
        "needs_clarification": false
    }"""
    sug = parse_suggestion(raw)
    assert sug.sam_prompt == "embroidered flower"
    assert sug.alternative_prompts == ["red flower", "embroidered poppy"]


def test_vietnamese_fields_allowed_with_english_sam_prompt():
    """Vietnamese is allowed in target_description, reason, clarification_question."""
    raw = """{
        "target_description": "Miếng vá thêu hình hoa anh túc đỏ",
        "scope": "entire_patch",
        "sam_prompt": "embroidered red poppy patch",
        "alternative_prompts": ["red poppy patch"],
        "location_hint": "góc trên bên phải",
        "needs_clarification": false,
        "clarification_question": "",
        "reason": "Yêu cầu tách toàn bộ miếng vá có hoa đỏ"
    }"""
    sug = parse_suggestion(raw)
    assert sug.sam_prompt == "embroidered red poppy patch"
    assert sug.target_description == "Miếng vá thêu hình hoa anh túc đỏ"
    assert sug.location_hint == "góc trên bên phải"
    assert sug.reason == "Yêu cầu tách toàn bộ miếng vá có hoa đỏ"


def test_validate_suggestion_direct_cases():
    """Direct tests for validate_suggestion function."""
    from server_reference.prompt_assistant_common import validate_suggestion
    from server_reference.schemas import PromptSuggestion, Scope

    # 1. Valid suggestion passes
    valid = PromptSuggestion(
        target_description="Valid patch",
        scope=Scope.ENTIRE_PATCH,
        sam_prompt="embroidered patch",
        alternative_prompts=["cloth patch", "badge"],
        needs_clarification=False,
    )
    result = validate_suggestion(valid)
    assert result.sam_prompt == "embroidered patch"
    assert result.alternative_prompts == ["cloth patch", "badge"]

    # 2. Non-ASCII alternatives dropped, duplicates removed, capped at 3
    with_alts = PromptSuggestion(
        target_description="Patch",
        scope=Scope.ENTIRE_PATCH,
        sam_prompt="patch",
        alternative_prompts=["alt1", "alt2"],
        needs_clarification=False,
    )
    with_alts.alternative_prompts = ["hoa đỏ", "alt1", "alt2", "alt1", "alt3", "alt4"]
    res_alts = validate_suggestion(with_alts)
    assert res_alts.alternative_prompts == ["alt1", "alt2", "alt3"]

    # 3. Empty sam_prompt raises when needs_clarification is False
    empty_prompt = PromptSuggestion(
        target_description="Patch",
        scope=Scope.ENTIRE_PATCH,
        sam_prompt="",
        needs_clarification=False,
    )
    with pytest.raises(PromptAssistantOutputError, match="sam_prompt cannot be empty"):
        validate_suggestion(empty_prompt)

    # 4. Non-ASCII sam_prompt raises when needs_clarification is False
    non_ascii = PromptSuggestion(
        target_description="Patch",
        scope=Scope.ENTIRE_PATCH,
        sam_prompt="hoa thêu",
        needs_clarification=False,
    )
    with pytest.raises(PromptAssistantOutputError, match="must be in English"):
        validate_suggestion(non_ascii)

    # 5. Empty sam_prompt allowed when needs_clarification is True
    clarify = PromptSuggestion(
        target_description="Multiple patches",
        scope=Scope.UNKNOWN,
        sam_prompt="",
        needs_clarification=True,
        clarification_question="Which patch?",
    )
    res_clarify = validate_suggestion(clarify)
    assert res_clarify.sam_prompt == ""
    assert res_clarify.needs_clarification is True


def test_artwork_box_validation():
    """Verify artwork_box normalization rules: rounding, clamping, inverted/tiny/empty handling."""
    from server_reference.prompt_assistant_common import validate_suggestion

    base = PromptSuggestion(
        target_description="Patch",
        scope=Scope.ENTIRE_PATCH,
        sam_prompt="patch",
        needs_clarification=False,
    )

    # Good box kept
    base.artwork_box = [100, 100, 800, 800]
    assert validate_suggestion(base).artwork_box == [100, 100, 800, 800]

    # Floats rounded
    base.artwork_box = [100.2, 99.8, 800.4, 799.6]
    assert validate_suggestion(base).artwork_box == [100, 100, 800, 800]

    # Out-of-range clamped
    base.artwork_box = [-50, -20, 1200, 1500]
    assert validate_suggestion(base).artwork_box == [0, 0, 1000, 1000]

    # Inverted box -> None
    base.artwork_box = [800, 800, 100, 100]
    assert validate_suggestion(base).artwork_box is None

    # Tiny area (< 10000 = 1% frame) -> None
    base.artwork_box = [100, 100, 150, 150]
    assert validate_suggestion(base).artwork_box is None

    # Exact threshold area (100 * 100 = 10000) -> kept
    base.artwork_box = [100, 100, 200, 200]
    assert validate_suggestion(base).artwork_box == [100, 100, 200, 200]

    # Empty list -> None
    base.artwork_box = []
    assert validate_suggestion(base).artwork_box is None

    # Missing / None -> None
    base.artwork_box = None
    assert validate_suggestion(base).artwork_box is None


def test_parse_suggestion_with_garbage_box():
    """parse_suggestion tolerates missing or garbage artwork_box without failing."""
    raw_template = """{{
        "target_description": "Patch",
        "scope": "entire_patch",
        "sam_prompt": "patch",
        "alternative_prompts": ["badge"],
        {box_field}
        "needs_clarification": false,
        "reason": "Test"
    }}"""

    # String box
    sug1 = parse_suggestion(raw_template.format(box_field='"artwork_box": "not a box",'))
    assert sug1.artwork_box is None
    assert sug1.sam_prompt == "patch"

    # Dict box
    sug2 = parse_suggestion(raw_template.format(box_field='"artwork_box": {"x": 10},'))
    assert sug2.artwork_box is None

    # 2 elements
    sug3 = parse_suggestion(raw_template.format(box_field='"artwork_box": [100, 200],'))
    assert sug3.artwork_box is None

    # String elements in list
    sug4 = parse_suggestion(raw_template.format(box_field='"artwork_box": ["a", "b", "c", "d"],'))
    assert sug4.artwork_box is None

    # Null box
    sug5 = parse_suggestion(raw_template.format(box_field='"artwork_box": null,'))
    assert sug5.artwork_box is None

    # Missing field
    sug6 = parse_suggestion(raw_template.format(box_field=''))
    assert sug6.artwork_box is None

    # Good box in JSON
    sug7 = parse_suggestion(raw_template.format(box_field='"artwork_box": [150.2, 150.8, 850.1, 850.9],'))
    assert sug7.artwork_box == [150, 151, 850, 851]

