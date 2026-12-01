"""Tests for SYSTEM_PROMPT and build_user_message in prompt assistant."""
from __future__ import annotations

import hashlib
import pytest

from server_reference.prompt_assistant_common import (
    AUTO_REQUEST_MESSAGE,
    SYSTEM_PROMPT,
    build_user_message,
)
from server_reference.schemas import ScopePreference

EXPECTED_SYSTEM_PROMPT_SHA256 = "a6d60910a58ffe6b1cb698f87493f262eebf643407fc9aba17a07a4901c5df4c"


def test_system_prompt_sha256():
    """Verify SYSTEM_PROMPT matches the exact SHA-256 hash to catch accidental edits."""
    actual_hash = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()
    assert actual_hash == EXPECTED_SYSTEM_PROMPT_SHA256


def test_system_prompt_verbatim():
    """Verify SYSTEM_PROMPT contains key specification requirements and accents."""
    assert "You are the vision front-end of an artwork-extraction tool for print-on-demand designers." in SYSTEM_PROMPT
    assert "You receive ONE product photo and, optionally, a designer request" in SYSTEM_PROMPT
    assert "You write text prompts for Meta SAM 3" in SYSTEM_PROMPT
    assert "STEP 1 - Find the artwork" in SYSTEM_PROMPT
    assert "STEP 2 - Decide the scope" in SYSTEM_PROMPT
    assert "STEP 3 - Write the SAM 3 prompts" in SYSTEM_PROMPT
    assert "WORDING GUIDE" in SYSTEM_PROMPT
    assert "appliqué" in SYSTEM_PROMPT
    assert "STEP 4 - Output" in SYSTEM_PROMPT
    assert "Return ONE JSON object with exactly these fields and nothing else:" in SYSTEM_PROMPT
    assert '"target_description": "Vietnamese, one sentence: what will be cut out and its scope"' in SYSTEM_PROMPT
    assert '"scope": "entire_patch | inner_artwork | individual_decoration | unknown"' in SYSTEM_PROMPT
    assert '"sam_prompt": "English, 1-4 words"' in SYSTEM_PROMPT
    assert '"artwork_box": [x1, y1, x2, y2]' in SYSTEM_PROMPT


def test_build_user_message_auto_scope():
    """When scope_preference is auto, do not add a preference line."""
    req = "Tách logo bông hoa ở ngực áo"
    msg_enum = build_user_message(req, ScopePreference.AUTO)
    assert msg_enum == req

    msg_str = build_user_message(req, "auto")
    assert msg_str == req

    msg_none = build_user_message(req, None)
    assert msg_none == req


def test_build_user_message_specific_scopes():
    """When scope_preference != auto, add a line stating the designer preference."""
    req = "Tách huy hiệu trên mũ"

    msg_patch = build_user_message(req, ScopePreference.ENTIRE_PATCH)
    assert req in msg_patch
    assert "The designer prefers that scope: entire_patch." in msg_patch

    msg_inner = build_user_message(req, ScopePreference.INNER_ARTWORK)
    assert req in msg_inner
    assert "The designer prefers that scope: inner_artwork." in msg_inner

    msg_decor = build_user_message(req, ScopePreference.INDIVIDUAL_DECORATION)
    assert req in msg_decor
    assert "The designer prefers that scope: individual_decoration." in msg_decor


def test_build_user_message_string_scope():
    """String scope preferences should be handled case-insensitively."""
    req = "Tách patch"
    msg = build_user_message(req, "ENTIRE_PATCH")
    assert "The designer prefers that scope: entire_patch." in msg


def test_build_user_message_empty_request():
    """Empty, whitespace, or None request produces AUTO_REQUEST_MESSAGE (+scope line if not auto)."""
    msg_empty = build_user_message("", ScopePreference.AUTO)
    assert msg_empty == AUTO_REQUEST_MESSAGE

    msg_ws = build_user_message("   ", ScopePreference.AUTO)
    assert msg_ws == AUTO_REQUEST_MESSAGE

    msg_none = build_user_message(None, ScopePreference.AUTO)
    assert msg_none == AUTO_REQUEST_MESSAGE

    msg_pref = build_user_message("", ScopePreference.ENTIRE_PATCH)
    assert msg_pref == f"{AUTO_REQUEST_MESSAGE}\nThe designer prefers that scope: entire_patch."

    msg_pref_ws = build_user_message("   ", ScopePreference.INNER_ARTWORK)
    assert msg_pref_ws == f"{AUTO_REQUEST_MESSAGE}\nThe designer prefers that scope: inner_artwork."
