"""Tests for QwenPromptAssistant class and inference workflow."""
from __future__ import annotations

from typing import Any, List
from unittest.mock import MagicMock, patch
from PIL import Image
import pytest

from server_reference.qwen_prompt_assistant import (
    PromptAssistantOutputError,
    PromptAssistantUnavailable,
    QwenPromptAssistant,
    SYSTEM_PROMPT,
)
from server_reference.schemas import Scope, ScopePreference


class SubclassPromptAssistant(QwenPromptAssistant):
    """Subclass overriding load and _generate to test suggest() without GPU/torch."""

    def __init__(self, outputs: List[Any], **kwargs):
        super().__init__(**kwargs)
        self.outputs = list(outputs)
        self.call_count = 0
        self.received_messages: List[List[dict]] = []
        self.load_called = False

    def load(self) -> None:
        if not self.available:
            raise PromptAssistantUnavailable(
                f"Prompt assistant is unavailable (last error: {self.last_error or 'disabled'})."
            )
        self.load_called = True
        self.model = MagicMock()
        self.processor = MagicMock()

    def _generate(self, messages: list[dict[str, Any]]) -> tuple[str, int]:
        self.call_count += 1
        self.received_messages.append(messages)
        if not self.outputs:
            raise RuntimeError("No more outputs configured")
        next_output = self.outputs.pop(0)
        if isinstance(next_output, Exception):
            raise next_output
        if isinstance(next_output, tuple):
            text, tokens = next_output
            self._last_num_new_tokens = int(tokens)
            return text, int(tokens)
        tokens = getattr(self, "mock_tokens", len(next_output.split()))
        self._last_num_new_tokens = int(tokens)
        return next_output, int(tokens)


def test_init_defaults():
    """Verify default initialization parameters and attributes."""
    asst = QwenPromptAssistant()
    assert asst.model_id == "Qwen/Qwen3-VL-4B-Instruct"
    assert asst.enabled is True
    assert asst.available is True
    assert asst.loaded is False
    assert asst.min_free_vram_gb == 5.0
    assert asst.max_image_side == 768
    assert asst.max_new_tokens == 448
    assert asst.device == "cuda"
    assert asst.last_error == ""


def test_disabled_assistant_raises_unavailable():
    """Disabled assistant has available=False and raises PromptAssistantUnavailable on suggest and load."""
    asst = QwenPromptAssistant(enabled=False)
    assert asst.available is False
    assert asst.loaded is False

    dummy_img = Image.new("RGB", (100, 100), "white")
    with pytest.raises(PromptAssistantUnavailable):
        asst.suggest(dummy_img, "Tách logo")

    with pytest.raises(PromptAssistantUnavailable):
        asst.load()


def test_suggest_success():
    """Single-turn successful suggestion without retry."""
    valid_json = """{
        "target_description": "Embroidered badge on chest",
        "scope": "entire_patch",
        "sam_prompt": "square embroidered chest badge",
        "alternative_prompts": ["embroidered patch"],
        "location_hint": "chest",
        "needs_clarification": false,
        "clarification_question": "",
        "reason": "Clear user request"
    }"""
    asst = SubclassPromptAssistant(outputs=[valid_json])
    img = Image.new("RGB", (200, 200), "blue")

    res = asst.suggest(img, "Tách badge ở ngực", ScopePreference.ENTIRE_PATCH)

    assert asst.load_called is True
    assert asst.loaded is True
    assert asst.call_count == 1
    assert res.scope == Scope.ENTIRE_PATCH
    assert res.sam_prompt == "square embroidered chest badge"

    # Verify messages passed to _generate
    msgs = asst.received_messages[0]
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert msgs[0]["content"][0]["text"] == SYSTEM_PROMPT
    assert msgs[1]["role"] == "user"
    assert msgs[1]["content"][0]["type"] == "image"
    assert msgs[1]["content"][1]["type"] == "text"
    assert "Tách badge ở ngực" in msgs[1]["content"][1]["text"]
    assert "The designer prefers that scope: entire_patch." in msgs[1]["content"][1]["text"]


def test_suggest_retry_then_success():
    """Model returns non-JSON on 1st turn -> raises PromptAssistantOutputError with exactly 1 call (no retry)."""
    invalid_json = "I cannot determine the patch. Here is what I think: maybe a flower."
    valid_json = """{
        "target_description": "Flower motif",
        "scope": "inner_artwork",
        "sam_prompt": "embroidered red flower",
        "alternative_prompts": [],
        "needs_clarification": false
    }"""
    asst = SubclassPromptAssistant(outputs=[invalid_json, valid_json])
    img = Image.new("RGB", (100, 100), "red")

    with pytest.raises(PromptAssistantOutputError):
        asst.suggest(img, "Lấy bông hoa")

    assert asst.call_count == 1
    assert len(asst.received_messages) == 1


def test_suggest_double_failure_raises_output_error():
    """Model returns invalid JSON -> raises PromptAssistantOutputError on single attempt."""
    asst = SubclassPromptAssistant(outputs=["Not JSON at all"])
    img = Image.new("RGB", (100, 100), "green")

    with pytest.raises(PromptAssistantOutputError):
        asst.suggest(img, "Tách logo")

    assert asst.call_count == 1
    assert asst.available is True  # Output error does NOT disable the assistant (unlike OOM)


def test_suggest_vietnamese_sam_prompt_retry_then_english_accepted():
    """Vietnamese sam_prompt on 1st turn raises PromptAssistantOutputError immediately without retry."""
    vn_json = """{
        "target_description": "Bông hoa đỏ trên túi",
        "scope": "inner_artwork",
        "sam_prompt": "bông hoa đỏ trên túi",
        "alternative_prompts": ["hoa đỏ"],
        "needs_clarification": false
    }"""
    asst = SubclassPromptAssistant(outputs=[vn_json])
    img = Image.new("RGB", (100, 100), "red")

    with pytest.raises(PromptAssistantOutputError, match="must be in English"):
        asst.suggest(img, "lấy bông hoa đỏ trên túi")

    assert asst.call_count == 1


def test_suggest_vietnamese_sam_prompt_double_failure():
    """Vietnamese sam_prompt raises PromptAssistantOutputError on single turn."""
    vn_json = """{
        "target_description": "Bông hoa",
        "scope": "inner_artwork",
        "sam_prompt": "hoa thêu",
        "needs_clarification": false
    }"""
    asst = SubclassPromptAssistant(outputs=[vn_json])
    img = Image.new("RGB", (100, 100), "red")

    with pytest.raises(PromptAssistantOutputError, match="must be in English"):
        asst.suggest(img, "Lấy hoa")

    assert asst.call_count == 1
    assert asst.available is True


def test_suggest_vietnamese_alternatives_dropped():
    """Vietnamese alternatives are dropped while English sam_prompt and alternatives are kept."""
    mixed_json = """{
        "target_description": "Patch trên áo",
        "scope": "entire_patch",
        "sam_prompt": "embroidered badge",
        "alternative_prompts": ["huy hiệu thêu", "cloth patch", "miếng vá"],
        "needs_clarification": false
    }"""
    asst = SubclassPromptAssistant(outputs=[mixed_json])
    img = Image.new("RGB", (100, 100), "blue")

    res = asst.suggest(img, "Tách huy hiệu")
    assert res.sam_prompt == "embroidered badge"
    assert res.alternative_prompts == ["cloth patch"]



def test_suggest_simulated_oom_first_call():
    """CUDA OOM on 1st generation unloads model, sets available=False, and raises PromptAssistantUnavailable."""
    oom_error = RuntimeError("CUDA out of memory. Tried to allocate 2.50 GiB")
    asst = SubclassPromptAssistant(outputs=[oom_error])
    img = Image.new("RGB", (100, 100), "yellow")

    with pytest.raises(PromptAssistantUnavailable, match="CUDA Out of Memory"):
        asst.suggest(img, "Tách logo")

    assert asst.available is False
    assert asst.loaded is False
    assert "CUDA Out of Memory" in asst.last_error

    # Subsequent call immediately fails without generating
    with pytest.raises(PromptAssistantUnavailable):
        asst.suggest(img, "Tách logo lại")


def test_suggest_simulated_oom_on_retry():
    """Verify ASSISTANT_MAX_ATTEMPTS is 1 and single generation attempt is enforced."""
    from server_reference.prompt_assistant_common import ASSISTANT_MAX_ATTEMPTS
    assert ASSISTANT_MAX_ATTEMPTS == 1


def test_downscale_keeps_aspect():
    """Image resizing preserves aspect ratio and clamps maximum side to max_image_side."""
    asst = QwenPromptAssistant(max_image_side=768)

    # 1. Landscape image larger than max_image_side
    img_landscape = Image.new("RGB", (1536, 768), "white")
    res_landscape = asst._prepare_image(img_landscape, asst.max_image_side)
    assert res_landscape.size == (768, 384)
    assert res_landscape.width / res_landscape.height == pytest.approx(2.0, rel=1e-2)

    # 2. Portrait image larger than max_image_side
    img_portrait = Image.new("RGB", (600, 1200), "white")
    res_portrait = asst._prepare_image(img_portrait, asst.max_image_side)
    assert res_portrait.size == (384, 768)
    assert res_portrait.height / res_portrait.width == pytest.approx(2.0, rel=1e-2)

    # 3. Image smaller than max_image_side remains unchanged
    img_small = Image.new("RGB", (500, 300), "white")
    res_small = asst._prepare_image(img_small, asst.max_image_side)
    assert res_small.size == (500, 300)

    # 4. RGBA image converted to RGB
    img_rgba = Image.new("RGBA", (400, 400), (255, 0, 0, 128))
    res_rgb = asst._prepare_image(img_rgba, asst.max_image_side)
    assert res_rgb.mode == "RGB"
    assert res_rgb.size == (400, 400)


def test_unload():
    """Unload releases model and processor and marks loaded as False."""
    asst = SubclassPromptAssistant(outputs=[])
    asst.load()
    assert asst.loaded is True

    asst.unload()
    assert asst.loaded is False
    assert asst.model is None
    assert asst.processor is None


def test_load_cuda_unavailable():
    """Calling load() without CUDA raises PromptAssistantUnavailable and disables assistant."""
    asst = QwenPromptAssistant()
    with patch("torch.cuda.is_available", return_value=False):
        with pytest.raises(PromptAssistantUnavailable, match="CUDA is not available"):
            asst.load()

    assert asst.available is False
    assert asst.loaded is False
    assert "CUDA is not available" in asst.last_error


def test_load_insufficient_vram():
    """Calling load() with less than min_free_vram_gb raises PromptAssistantUnavailable."""
    asst = QwenPromptAssistant(min_free_vram_gb=5.0)
    with patch("torch.cuda.is_available", return_value=True), \
         patch("torch.cuda.mem_get_info", return_value=(3 * 1024**3, 16 * 1024**3)):
        with pytest.raises(PromptAssistantUnavailable, match="Insufficient VRAM"):
            asst.load()

    assert asst.available is False
    assert asst.loaded is False
    assert "Insufficient VRAM" in asst.last_error


def test_load_when_already_loaded_is_noop():
    """If already loaded, calling load() returns immediately without reloading."""
    asst = SubclassPromptAssistant(outputs=[])
    asst.load()
    assert asst.loaded is True
    # Second load should return immediately
    asst.load()
    assert asst.loaded is True


def test_vram_report():
    """vram_report returns {} when CUDA is not available or reports allocated/free/total."""
    asst = QwenPromptAssistant()

    # Without CUDA
    with patch("torch.cuda.is_available", return_value=False):
        assert asst.vram_report() == {}

    # With simulated CUDA
    with patch("torch.cuda.is_available", return_value=True), \
         patch("torch.cuda.mem_get_info", return_value=(8 * 1024**3, 16 * 1024**3)), \
         patch("torch.cuda.memory_allocated", return_value=4 * 1024**3):
        rep = asst.vram_report()
        assert rep["allocated_gb"] == 4.0
        assert rep["free_gb"] == 8.0
        assert rep["total_gb"] == 16.0
        assert rep["allocated"] == 4.0


def test_generate_casts_float_inputs():
    """_generate casts floating-point tensors to model.dtype and non-floating to device."""
    class FakeTensor:
        def __init__(self, is_float: bool, shape=(1, 4)):
            self._is_float = is_float
            self.shape = shape
            self.calls = []

        def is_floating_point(self) -> bool:
            return self._is_float

        def to(self, device, dtype=None):
            self.calls.append((device, dtype))
            return self

        def __getitem__(self, item):
            if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], slice):
                start = item[1].start or 0
                stop = item[1].stop if item[1].stop is not None else self.shape[1]
                return FakeTensor(self._is_float, shape=(self.shape[0], max(0, stop - start)))
            return self

    float_tensor = FakeTensor(is_float=True)
    int_tensor = FakeTensor(is_float=False)

    fake_processor = MagicMock()
    fake_processor.apply_chat_template.return_value = {
        "pixel_values": float_tensor,
        "input_ids": int_tensor,
    }
    fake_processor.batch_decode.return_value = ['{"sam_prompt": "patch"}']

    fake_model = MagicMock()
    fake_model.device = "cuda:0"
    fake_model.dtype = "fake_float16"
    fake_model.generate.return_value = FakeTensor(is_float=False, shape=(1, 8))

    asst = QwenPromptAssistant()
    asst.model = fake_model
    asst.processor = fake_processor

    output, num_tokens = asst._generate([{"role": "user", "content": "hi"}])

    assert output == '{"sam_prompt": "patch"}'
    assert num_tokens == 4
    assert asst._last_num_new_tokens == 4
    # Floating-point tensor cast to model.dtype
    assert float_tensor.calls == [("cuda:0", "fake_float16")]
    # Non-floating-point tensor moved to device without dtype
    assert int_tensor.calls == [("cuda:0", None)]
    # Verify generation kwargs
    gen_call_kwargs = fake_model.generate.call_args[1]
    assert gen_call_kwargs["do_sample"] is False
    assert gen_call_kwargs["temperature"] is None
    assert gen_call_kwargs["top_p"] is None
    assert gen_call_kwargs["top_k"] is None


def test_load_sets_dtype_and_calls_eval():
    """load() configures dtype=torch.float16 and calls model.eval()."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch
    import transformers

    asst = QwenPromptAssistant()
    mock_model = MagicMock()
    mock_processor = MagicMock()

    model_cls = getattr(transformers, "Qwen3VLForConditionalGeneration", transformers.AutoModelForImageTextToText)

    with patch("torch.cuda.is_available", return_value=True), \
         patch("torch.cuda.mem_get_info", return_value=(8 * 1024**3, 16 * 1024**3)), \
         patch.object(transformers.AutoProcessor, "from_pretrained", return_value=mock_processor), \
         patch.object(model_cls, "from_pretrained", return_value=mock_model) as mock_from_pretrained:
        asst.load()

    assert asst.loaded is True
    assert asst.model is mock_model
    mock_model.eval.assert_called_once()
    assert mock_from_pretrained.call_args[1].get("dtype") == torch.float16


def test_fake_prompt_assistant_empty_request():
    """FakePromptAssistant returns valid auto suggestion for empty/whitespace request."""
    from server_reference.fake_engines import FakePromptAssistant
    fake = FakePromptAssistant()
    img = Image.new("RGB", (100, 100), "white")

    # Empty request
    sug_empty = fake.suggest(img, "")
    assert sug_empty.sam_prompt == "patch"
    assert sug_empty.scope == Scope.ENTIRE_PATCH
    assert "thêu" in sug_empty.target_description
    assert sug_empty.needs_clarification is False

    # Whitespace request
    sug_ws = fake.suggest(img, "   ")
    assert sug_ws.sam_prompt == "patch"
    assert sug_ws.scope == Scope.ENTIRE_PATCH

    # Non-empty request retains previous behaviour
    sug_nonempty = fake.suggest(img, "Tách logo")
    assert sug_nonempty.sam_prompt == "embroidered fabric patch"


def test_suggest_truncation_warning_and_extended_detail():
    """When Qwen output is invalid and new_tokens >= max_new_tokens, log warning and extend detail."""
    truncated_json = '{"target_description": "Một bông hoa thêu trên túi vải canvas rất đẹp", "scope": "inner_artwork", "sam_prompt": "emb'
    asst = SubclassPromptAssistant(outputs=[(truncated_json, 448)], max_new_tokens=448)
    img = Image.new("RGB", (100, 100), "white")

    with patch("server_reference.qwen_prompt_assistant.logger.warning") as mock_warn:
        with pytest.raises(PromptAssistantOutputError) as exc_info:
            asst.suggest(img, "Tách bông hoa")

        assert "(output truncated at max_new_tokens=448)" in str(exc_info.value)
        assert asst._last_num_new_tokens == 448
        mock_warn.assert_called_once()
        args = mock_warn.call_args[0]
        assert "Qwen output invalid: %s | new_tokens=%d/%d truncated=%s | tail=%r" in args[0]
        # args: (fmt, reason, n, max, truncated, tail)
        assert args[2] == 448  # n
        assert args[3] == 448  # max
        assert args[4] is True  # truncated
        assert args[5] == truncated_json[-300:]  # tail


def test_suggest_invalid_not_truncated_logs_warning_without_extension():
    """When Qwen output is invalid but new_tokens < max_new_tokens, log warning with truncated=False and do not extend detail."""
    invalid_json = '{"not_json": true'
    asst = SubclassPromptAssistant(outputs=[(invalid_json, 120)], max_new_tokens=448)
    img = Image.new("RGB", (100, 100), "white")

    with patch("server_reference.qwen_prompt_assistant.logger.warning") as mock_warn:
        with pytest.raises(PromptAssistantOutputError) as exc_info:
            asst.suggest(img, "Tách logo")

        assert "(output truncated" not in str(exc_info.value)
        assert asst._last_num_new_tokens == 120
        mock_warn.assert_called_once()
        args = mock_warn.call_args[0]
        assert args[2] == 120  # n
        assert args[3] == 448  # max
        assert args[4] is False  # truncated


