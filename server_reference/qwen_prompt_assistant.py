"""Qwen3-VL-4B Prompt Assistant for Meta SAM 3 Segmentation.

Converts designer natural-language requests into concise object concepts
and noun phrases for SAM 3 text prompts.
"""
from __future__ import annotations

import io
import logging
import os
from typing import Any, List, Optional

from server_reference.schemas import PromptSuggestion, ScopePreference

try:
    from server_reference.errors import (
        PromptAssistantUnavailable,
        PromptAssistantOutputError,
    )
except ImportError:  # pragma: no cover - until server worker merges
    class PromptAssistantUnavailable(RuntimeError):
        pass

    class PromptAssistantOutputError(RuntimeError):
        pass

from server_reference.prompt_assistant_common import (
    SYSTEM_PROMPT,
    AUTO_REQUEST_MESSAGE,
    ASSISTANT_MAX_ATTEMPTS,
    DEFAULT_ASSISTANT_MAX_IMAGE_SIDE,
    build_user_message,
    prepare_assistant_image,
    validate_suggestion,
    parse_suggestion,
)

__all__ = [
    "PromptAssistantUnavailable",
    "PromptAssistantOutputError",
    "SYSTEM_PROMPT",
    "AUTO_REQUEST_MESSAGE",
    "ASSISTANT_MAX_ATTEMPTS",
    "DEFAULT_ASSISTANT_MAX_IMAGE_SIDE",
    "build_user_message",
    "prepare_assistant_image",
    "validate_suggestion",
    "parse_suggestion",
    "QwenPromptAssistant",
]

logger = logging.getLogger("server_reference.qwen_prompt_assistant")


class QwenPromptAssistant:
    """Assistant powered by Qwen3-VL-4B-Instruct for generating SAM 3 prompts."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-VL-4B-Instruct",
        enabled: bool = True,
        min_free_vram_gb: float = 5.0,
        max_image_side: int = DEFAULT_ASSISTANT_MAX_IMAGE_SIDE,
        max_new_tokens: int = 448,
        device: str = "cuda",
    ) -> None:
        self.model_id = model_id
        self.enabled = bool(enabled)
        self.min_free_vram_gb = float(min_free_vram_gb)
        self.max_image_side = int(max_image_side)
        self.max_new_tokens = int(max_new_tokens)
        self.device = device

        self._available = bool(enabled)
        self.last_error: str = ""
        self.model: Any = None
        self.processor: Any = None
        self._last_num_new_tokens: int = 0

    @property
    def available(self) -> bool:
        """Return True if enabled and not disabled by an error or OOM."""
        return self._available and self.enabled

    @available.setter
    def available(self, val: bool) -> None:
        self._available = bool(val)

    @property
    def loaded(self) -> bool:
        """Return True if model and processor are loaded."""
        return self.model is not None and self.processor is not None

    def load(self) -> None:
        """Load model and processor into GPU memory with 4-bit NF4 quantization."""
        if not self.available:
            raise PromptAssistantUnavailable(
                f"Prompt assistant is unavailable (last error: {self.last_error or 'disabled'})."
            )
        if self.loaded:
            return

        try:
            import torch
            from transformers import AutoProcessor, BitsAndBytesConfig

            try:
                from transformers import Qwen3VLForConditionalGeneration
            except ImportError:
                from transformers import (  # type: ignore[assignment]
                    AutoModelForImageTextToText as Qwen3VLForConditionalGeneration,
                )

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is not available")

            free_bytes, _ = torch.cuda.mem_get_info()
            free_gb = free_bytes / (1024 ** 3)
            if free_gb < self.min_free_vram_gb:
                raise RuntimeError(
                    f"Insufficient VRAM: {free_gb:.2f} GB free, required {self.min_free_vram_gb:.2f} GB"
                )

            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )

            self.processor = AutoProcessor.from_pretrained(self.model_id)
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                self.model_id,
                quantization_config=bnb_config,
                device_map="cuda:0",
                dtype=torch.float16,
            )
            self.model.eval()
        except Exception as e:
            self.unload()
            self.available = False
            self.last_error = f"Failed to load Qwen model '{self.model_id}': {e}"
            raise PromptAssistantUnavailable(self.last_error) from e

    def unload(self) -> None:
        """Unload model and processor from memory and release cached VRAM."""
        self.model = None
        self.processor = None
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _is_oom_error(self, e: BaseException) -> bool:
        """Check if an exception represents a CUDA Out Of Memory condition."""
        try:
            import torch

            if isinstance(e, torch.cuda.OutOfMemoryError):
                return True
        except (ImportError, AttributeError):
            pass

        msg = str(e).lower()
        return "out of memory" in msg or "cuda oom" in msg or "outofmemoryerror" in type(e).__name__.lower()

    @staticmethod
    def _prepare_image(image: Any, max_side: int) -> Any:
        """Ensure image is an RGB PIL Image with max side <= max_side keeping aspect ratio."""
        return prepare_assistant_image(image, max_side)

    def _generate(self, messages: list[dict[str, Any]]) -> tuple[str, int]:
        """Execute model generation using Hugging Face transformers.

        Overridable in subclasses for testing without GPU/torch.
        Returns a tuple of (generated_text, num_new_tokens).
        """
        import torch

        if not self.loaded:
            self.load()

        with torch.inference_mode():
            inputs = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            device = getattr(self.model, "device", self.device)
            model_dtype = getattr(self.model, "dtype", torch.float16)
            inputs = {
                k: (
                    v.to(device, dtype=model_dtype)
                    if hasattr(v, "is_floating_point") and v.is_floating_point()
                    else (v.to(device) if hasattr(v, "to") else v)
                )
                for k, v in inputs.items()
            }
            prompt_len = inputs["input_ids"].shape[1]
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )
            trimmed_ids = generated_ids[:, prompt_len:]
            num_new_tokens = (
                int(trimmed_ids.shape[1])
                if hasattr(trimmed_ids, "shape") and len(trimmed_ids.shape) > 1
                else 0
            )
            self._last_num_new_tokens = num_new_tokens
            output_texts = self.processor.batch_decode(
                trimmed_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            del inputs, generated_ids
            raw_text = output_texts[0] if output_texts else ""
            return raw_text, num_new_tokens

    def suggest(
        self,
        image: Any,
        user_request: str,
        scope_preference: ScopePreference | str = ScopePreference.AUTO,
    ) -> PromptSuggestion:
        """Suggest SAM 3 prompts from an image and designer request.

        Lazy-loads model if needed. Makes exactly ASSISTANT_MAX_ATTEMPTS (=1) call.
        Disables assistant on OOM.
        """
        if not self.available:
            raise PromptAssistantUnavailable(
                f"Prompt assistant is unavailable (last error: {self.last_error or 'disabled'})."
            )

        if not self.loaded:
            self.load()

        prepared_image = self._prepare_image(image, self.max_image_side)
        user_text = build_user_message(user_request, scope_preference)

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": [{"type": "text", "text": SYSTEM_PROMPT}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": prepared_image},
                    {"type": "text", "text": user_text},
                ],
            },
        ]

        try:
            gen_out = self._generate(messages)
            if isinstance(gen_out, tuple):
                raw_text, num_new_tokens = gen_out
            else:
                raw_text = gen_out
                num_new_tokens = getattr(self, "_last_num_new_tokens", 0)
            self._last_num_new_tokens = num_new_tokens
        except Exception as e:
            if self._is_oom_error(e):
                self.unload()
                self.available = False
                self.last_error = f"CUDA Out of Memory during generation: {e}"
                raise PromptAssistantUnavailable(self.last_error) from e
            raise

        try:
            return parse_suggestion(raw_text)
        except PromptAssistantOutputError as exc:
            reason = str(exc)
            n = num_new_tokens
            max_tokens = self.max_new_tokens
            truncated = n >= max_tokens
            logger.warning(
                "Qwen output invalid: %s | new_tokens=%d/%d truncated=%s | tail=%r",
                reason,
                n,
                max_tokens,
                truncated,
                raw_text[-300:],
            )
            if truncated:
                raise PromptAssistantOutputError(
                    f"{reason} (output truncated at max_new_tokens={max_tokens})"
                ) from exc
            raise

    def vram_report(self) -> dict[str, float]:
        """Report GPU VRAM usage in gigabytes, or empty dict if CUDA is unavailable."""
        try:
            import torch

            if not torch.cuda.is_available():
                return {}
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            allocated_bytes = torch.cuda.memory_allocated()
            gb = 1024 ** 3
            alloc_gb = round(allocated_bytes / gb, 3)
            free_gb = round(free_bytes / gb, 3)
            total_gb = round(total_bytes / gb, 3)
            return {
                "allocated_gb": alloc_gb,
                "free_gb": free_gb,
                "total_gb": total_gb,
                "allocated": alloc_gb,
                "free": free_gb,
                "total": total_gb,
            }
        except Exception:
            return {}
