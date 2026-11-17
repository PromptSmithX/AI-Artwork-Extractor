"""ViTMatte-S edge refinement and alpha matting engine.

Provides MattingEngine for GPU/CPU ViTMatte inference and FakeMattingEngine
for deterministic CPU testing without torch.
Per implementation brief §3.1–3.7 and §11.
"""
from __future__ import annotations

from collections.abc import Mapping
import contextlib
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import Image

from server_reference.postprocess.trimap_generator import generate_trimap

VITMATTE_MODEL_ID = "hustvl/vitmatte-small-composition-1k"


class MattingNotLoadedError(RuntimeError):
    """Raised when refine is called before loading the matting model."""


class MattingOOMError(RuntimeError):
    """Raised when CUDA runs out of memory during matting inference."""


@dataclass
class MattingResult:
    """Dataclass holding alpha matting output and execution metadata."""

    alpha: np.ndarray  # float32 [H, W] in [0, 1]
    trimap: np.ndarray  # uint8 [H, W] in {0, 128, 255}
    rgba: Image.Image  # PIL RGBA image, matching input size
    model_id: str
    elapsed_ms: float
    input_size: tuple[int, int]  # (width, height)
    trimap_params: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    dtype: str = "float32"
    device: str = "cpu"


def compose_rgba(image: Image.Image, alpha: np.ndarray) -> Image.Image:
    """Compose original RGB image with predicted alpha into an RGBA PIL Image.

    RGB pixels are preserved byte-exact from the input image.
    If the input has an alpha channel, A_out = alpha * original_alpha / 255.
    uint8 conversion is only done at the end with round (not truncate).
    Alpha is never thresholded.
    """
    if not isinstance(image, Image.Image):
        raise TypeError(f"Expected PIL Image, got {type(image)}")

    alpha_arr = np.asarray(alpha, dtype=np.float32)
    if alpha_arr.ndim != 2 or alpha_arr.shape != (image.height, image.width):
        raise ValueError(
            f"Alpha shape {alpha_arr.shape} does not match image dimensions (height={image.height}, width={image.width})"
        )

    # Extract RGB byte-exact
    if image.mode == "RGBA":
        img_np = np.asarray(image)
        rgb = img_np[:, :, :3]
        orig_alpha = img_np[:, :, 3].astype(np.float32)
        a_out = alpha_arr * (orig_alpha / 255.0)
    elif image.mode == "RGB":
        rgb = np.asarray(image)
        a_out = alpha_arr
    else:
        converted = image.convert("RGBA")
        img_np = np.asarray(converted)
        rgb = img_np[:, :, :3]
        orig_alpha = img_np[:, :, 3].astype(np.float32)
        a_out = alpha_arr * (orig_alpha / 255.0)

    # Convert to uint8 only at the end using round, never truncate or threshold
    a_u8 = np.clip(np.round(a_out * 255.0), 0, 255).astype(np.uint8)

    rgba_np = np.dstack([rgb, a_u8])
    return Image.fromarray(rgba_np, mode="RGBA")


class MattingEngine:
    """ViTMatte-S matting engine with lazy loading and optional fp16 autocast."""

    def __init__(
        self,
        model_id: str = VITMATTE_MODEL_ID,
        device: str | None = None,
        use_fp16: bool = True,
        max_side: int | None = None,
        model: Any = None,
        processor: Any = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.use_fp16 = use_fp16
        self.max_side = max_side
        self.model = model
        self.processor = processor
        self._loaded: bool = False

    @property
    def loaded(self) -> bool:
        """Whether the engine is currently loaded and ready for inference."""
        return self._loaded and self.model is not None

    def load(self) -> None:
        """Lazily load ViTMatte model and processor onto device. Idempotent."""
        if self._loaded and self.model is not None:
            return

        if self.model is None or self.processor is None:
            import torch
            from transformers import VitMatteForImageMatting, VitMatteImageProcessor

            if self.device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"

            if self.processor is None:
                self.processor = VitMatteImageProcessor.from_pretrained(self.model_id)
            if self.model is None:
                self.model = VitMatteForImageMatting.from_pretrained(self.model_id)
                self.model.to(self.device)
                self.model.eval()
        else:
            if self.device is None:
                try:
                    import torch

                    self.device = "cuda" if torch.cuda.is_available() else "cpu"
                except Exception:
                    self.device = "cpu"
            if hasattr(self.model, "to"):
                try:
                    self.model.to(self.device)
                except Exception:
                    pass
            if hasattr(self.model, "eval"):
                try:
                    self.model.eval()
                except Exception:
                    pass

        self._loaded = True

    def unload(self) -> None:
        """Release loaded model and processor and empty CUDA cache."""
        self.model = None
        self.processor = None
        self._loaded = False
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _runtime_device(self) -> str:
        """Return runtime device string for metadata."""
        return str(self.device) if self.device is not None else "cpu"

    def _runtime_dtype(self) -> str:
        """Return runtime dtype string for metadata."""
        dev = self._runtime_device()
        return "float16" if (dev.startswith("cuda") and self.use_fp16) else "float32"

    def _predict_alpha(self, image: Image.Image, trimap: np.ndarray) -> np.ndarray:
        """Run ViTMatte inference to predict alpha matte.

        Padded regions from processor are cropped away before returning.
        """
        rgb_pil = image.convert("RGB")
        trimap_pil = Image.fromarray(trimap, mode="L")

        try:
            import torch

            has_torch = True
        except ImportError:
            has_torch = False

        device = self.device or ("cuda" if (has_torch and torch.cuda.is_available()) else "cpu")
        is_cuda = str(device).startswith("cuda")

        inputs = self.processor(images=rgb_pil, trimaps=trimap_pil, return_tensors="pt")
        if hasattr(inputs, "to"):
            inputs = inputs.to(device) or inputs
        elif isinstance(inputs, Mapping):
            inputs = {
                k: v.to(device) if hasattr(v, "to") else v
                for k, v in inputs.items()
            }

        try:
            if has_torch and is_cuda:
                ctx = (
                    torch.autocast(device_type="cuda", dtype=torch.float16)
                    if self.use_fp16
                    else contextlib.nullcontext()
                )
            else:
                ctx = contextlib.nullcontext()

            if has_torch:
                with torch.inference_mode(), ctx:
                    output = self.model(**inputs)
            else:
                output = self.model(**inputs)
        except Exception as e:
            is_oom = False
            if has_torch:
                try:
                    if isinstance(e, torch.cuda.OutOfMemoryError):
                        is_oom = True
                except Exception:
                    pass
            if not is_oom and "out of memory" in str(e).lower():
                is_oom = True

            if is_oom:
                if has_torch:
                    try:
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
                raise MattingOOMError(f"CUDA out of memory during matting inference: {e}") from e
            raise

        alphas = getattr(output, "alphas", output)
        if hasattr(alphas, "detach"):
            alphas = alphas.detach().cpu().to(torch.float32).numpy()
        else:
            alphas = np.asarray(alphas, dtype=np.float32)

        if alphas.ndim == 4:
            alpha_raw = alphas[0, 0]
        elif alphas.ndim == 3:
            alpha_raw = alphas[0]
        elif alphas.ndim == 2:
            alpha_raw = alphas
        else:
            raise ValueError(f"Unexpected alpha output shape: {alphas.shape}")

        h, w = image.height, image.width
        if alpha_raw.shape[0] >= h and alpha_raw.shape[1] >= w:
            return alpha_raw[:h, :w]
        return cv2.resize(alpha_raw, (w, h), interpolation=cv2.INTER_LINEAR)

    def refine(
        self,
        image: Image.Image,
        binary_mask: np.ndarray,
        *,
        erode_kernel_px: int = 3,
        dilate_kernel_px: int = 5,
        erode_iterations: int = 1,
        dilate_iterations: int = 1,
    ) -> MattingResult:
        """Refine binary segmentation mask boundaries using ViTMatte matting."""
        mask_arr = np.asarray(binary_mask)
        if mask_arr.ndim != 2 or mask_arr.shape != (image.height, image.width):
            raise ValueError(
                f"Mask shape {mask_arr.shape} does not match image dimensions (height={image.height}, width={image.width})"
            )

        if not self.loaded:
            raise MattingNotLoadedError("MattingEngine is not loaded. Call .load() first.")

        t0 = time.perf_counter()
        trimap_res = generate_trimap(
            mask_arr,
            erode_kernel_px=erode_kernel_px,
            dilate_kernel_px=dilate_kernel_px,
            erode_iterations=erode_iterations,
            dilate_iterations=dilate_iterations,
        )
        warnings = list(trimap_res.warnings)

        orig_w, orig_h = image.size
        inf_image = image
        inf_trimap = trimap_res.trimap
        needs_resize = False

        if self.max_side is not None and self.max_side > 0:
            max_dim = max(orig_w, orig_h)
            if max_dim > self.max_side:
                scale = self.max_side / float(max_dim)
                inf_w = max(1, round(orig_w * scale))
                inf_h = max(1, round(orig_h * scale))
                inf_image = image.resize((inf_w, inf_h), resample=Image.Resampling.BILINEAR)
                inf_trimap = cv2.resize(inf_trimap, (inf_w, inf_h), interpolation=cv2.INTER_NEAREST)
                needs_resize = True
                warnings.append(
                    f"Image dimensions ({orig_w}, {orig_h}) exceeded max_side={self.max_side}; "
                    f"downscaled to ({inf_w}, {inf_h}) for inference"
                )

        alpha_raw = self._predict_alpha(inf_image, inf_trimap)

        if needs_resize:
            alpha = cv2.resize(alpha_raw, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        else:
            alpha = alpha_raw

        alpha = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)
        # Force alpha = 0 where trimap == 0 and alpha = 1 where trimap == 255 (standard matting practice)
        alpha[trimap_res.trimap == 0] = 0.0
        alpha[trimap_res.trimap == 255] = 1.0

        rgba = compose_rgba(image, alpha)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        device_str = self._runtime_device()
        dtype_str = self._runtime_dtype()

        return MattingResult(
            alpha=alpha,
            trimap=trimap_res.trimap,
            rgba=rgba,
            model_id=self.model_id,
            elapsed_ms=elapsed_ms,
            input_size=(orig_w, orig_h),
            trimap_params=trimap_res.params,
            warnings=warnings,
            dtype=dtype_str,
            device=device_str,
        )


class FakeMattingEngine(MattingEngine):
    """Deterministic, CPU-only fake matting engine for testing and non-GPU environments."""

    model_id: str = "fake-vitmatte"

    def __init__(
        self,
        model_id: str = "fake-vitmatte",
        device: str | None = "cpu",
        use_fp16: bool = False,
        max_side: int | None = None,
        model: Any = None,
        processor: Any = None,
    ) -> None:
        super().__init__(
            model_id=model_id,
            device="cpu",
            use_fp16=False,
            max_side=max_side,
            model=model,
            processor=processor,
        )
        self._loaded: bool = False

    @property
    def loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def _runtime_device(self) -> str:
        return "cpu"

    def _runtime_dtype(self) -> str:
        return "float32"

    def _predict_alpha(self, image: Image.Image, trimap: np.ndarray) -> np.ndarray:
        """Deterministic soft alpha computed via normalized distance transform."""
        dist_to_bg = cv2.distanceTransform((trimap > 0).astype(np.uint8), cv2.DIST_L2, 3)
        dist_to_fg = cv2.distanceTransform((trimap < 255).astype(np.uint8), cv2.DIST_L2, 3)
        total_dist = dist_to_bg + dist_to_fg
        alpha = np.zeros_like(dist_to_bg, dtype=np.float32)
        alpha[trimap == 255] = 1.0
        unk = trimap == 128
        alpha[unk] = np.where(total_dist[unk] > 0, dist_to_bg[unk] / total_dist[unk], 0.5)
        return alpha
