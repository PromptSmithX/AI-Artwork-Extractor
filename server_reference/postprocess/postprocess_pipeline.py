"""Post-processing pipeline orchestrating geometry dewarp and alpha matting.

Recommended order when both are used: dewarp first on crop, then matte on the warped cutout.
Per implementation brief §2, §3.6, §3.7, §4, §5.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from PIL import Image

from server_reference.postprocess.auto_quad import detect_artwork_quad
from server_reference.postprocess.matting_engine import compose_rgba
from server_reference.postprocess.mesh_warp import tps_warp
from server_reference.postprocess.perspective_transform import perspective_warp
from server_reference.postprocess.trimap_generator import (
    EmptyMaskError,
    compute_padded_crop_box,
    is_too_small_for_matting,
)


@dataclass
class MatteOutput:
    """Output of alpha matting refinement on an image region."""

    crop_box_xyxy_px: list[int]
    original_mask_crop: np.ndarray
    trimap: np.ndarray
    alpha: np.ndarray
    cutout: Image.Image
    warnings: list[str]
    metadata: dict[str, Any]


@dataclass
class DewarpOutput:
    """Output of geometry transformation (perspective or TPS mesh warp)."""

    rgb: Image.Image
    alpha: np.ndarray
    cutout: Image.Image
    geometry: dict[str, Any]
    metadata: dict[str, Any]


def run_matte(
    image: Image.Image,
    mask: np.ndarray,
    engine: Any,
    *,
    erode_kernel_px: int = 3,
    dilate_kernel_px: int = 5,
    erode_iterations: int = 1,
    dilate_iterations: int = 1,
    crop_padding_px: int = 32,
) -> MatteOutput:
    """Run edge refinement on mask ROI with ViTMatte matting engine.

    Crops ROI around mask foreground with crop_padding_px and runs engine.refine
    on the crop only. Skips model inference for tiny masks below threshold.
    """
    if not isinstance(image, Image.Image):
        raise TypeError(f"image must be a PIL Image, got {type(image)}")

    mask_arr = np.asarray(mask)
    if mask_arr.ndim != 2:
        raise ValueError(f"Mask must be a 2D array, got shape {mask_arr.shape}")
    if mask_arr.shape != (image.height, image.width):
        raise ValueError(
            f"Mask shape {mask_arr.shape} does not match image size (height={image.height}, width={image.width})"
        )

    bool_mask = mask_arr > 0 if mask_arr.dtype != bool else mask_arr
    if not np.any(bool_mask):
        raise EmptyMaskError("Mask is empty (contains no foreground pixels)")

    x0, y0, x1, y1 = compute_padded_crop_box(bool_mask, crop_padding_px, image.size)
    crop_box = [int(x0), int(y0), int(x1), int(y1)]

    image_crop = image.crop((x0, y0, x1, y1))
    mask_crop = bool_mask[y0:y1, x0:x1]

    if is_too_small_for_matting(bool_mask):
        alpha = mask_crop.astype(np.float32)
        trimap = np.where(mask_crop, np.uint8(255), np.uint8(0))
        cutout = compose_rgba(image_crop, alpha)
        warnings = ["mask too small for matting; returned original SAM alpha"]
        meta: dict[str, Any] = {
            "model_id": getattr(engine, "model_id", "none"),
            "elapsed_ms": 0.0,
            "input_size": [image_crop.width, image_crop.height],
            "trimap_params": {
                "erode_kernel_px": erode_kernel_px,
                "dilate_kernel_px": dilate_kernel_px,
                "erode_iterations": erode_iterations,
                "dilate_iterations": dilate_iterations,
            },
            "dtype": "float32",
            "device": "cpu",
            "crop_padding_px": crop_padding_px,
            "image_size": [image.width, image.height],
        }
        return MatteOutput(
            crop_box_xyxy_px=crop_box,
            original_mask_crop=mask_crop,
            trimap=trimap,
            alpha=alpha,
            cutout=cutout,
            warnings=warnings,
            metadata=meta,
        )

    res = engine.refine(
        image_crop,
        mask_crop,
        erode_kernel_px=erode_kernel_px,
        dilate_kernel_px=dilate_kernel_px,
        erode_iterations=erode_iterations,
        dilate_iterations=dilate_iterations,
    )

    meta = {
        "model_id": res.model_id,
        "elapsed_ms": res.elapsed_ms,
        "input_size": [image_crop.width, image_crop.height],
        "trimap_params": res.trimap_params,
        "dtype": res.dtype,
        "device": res.device,
        "crop_padding_px": crop_padding_px,
        "image_size": [image.width, image.height],
    }

    return MatteOutput(
        crop_box_xyxy_px=crop_box,
        original_mask_crop=mask_crop,
        trimap=res.trimap,
        alpha=res.alpha,
        cutout=res.rgba,
        warnings=list(res.warnings),
        metadata=meta,
    )


def run_dewarp(
    image: Image.Image,
    alpha_or_mask: np.ndarray,
    *,
    mode: str,
    source_points: Sequence[Sequence[float]] | np.ndarray | None = None,
    target_points: Sequence[Sequence[float]] | np.ndarray | None = None,
    output_size: tuple[int, int] | list[int] | None = None,
    interpolation: str = "linear",
) -> DewarpOutput:
    """Run perspective or Thin Plate Spline mesh dewarp on image and alpha/mask.

    Delegates to perspective_warp or tps_warp based on mode, or automatically
    detects artwork corners from mask in auto_perspective mode.
    """
    if not isinstance(image, Image.Image):
        raise TypeError(f"image must be a PIL Image, got {type(image)}")

    mode_str = mode.lower().strip() if isinstance(mode, str) else ""

    t0 = time.perf_counter()
    detection_result = None

    if mode_str == "auto_perspective":
        alpha_arr = np.asarray(alpha_or_mask)
        if alpha_arr.dtype == bool:
            bin_mask = alpha_arr
        elif np.issubdtype(alpha_arr.dtype, np.floating):
            bin_mask = alpha_arr > 0.5
        else:
            bin_mask = alpha_arr > 127

        detection_result = detect_artwork_quad(bin_mask)
        res = perspective_warp(
            image,
            alpha_or_mask,
            source_points=detection_result.points,
            output_size=output_size,
            interpolation=interpolation,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    elif mode_str == "perspective":
        if source_points is None:
            raise ValueError("source_points is required for perspective mode")
        res = perspective_warp(
            image,
            alpha_or_mask,
            source_points=source_points,
            output_size=output_size,
            interpolation=interpolation,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    elif mode_str == "tps":
        if source_points is None:
            raise ValueError("source_points is required for tps mode")
        if target_points is None:
            raise ValueError("target_points is required for tps mode")
        if output_size is None:
            raise ValueError("output_size is required for tps mode")
        res = tps_warp(
            image,
            alpha_or_mask,
            source_points=source_points,
            target_points=target_points,
            output_size=output_size,
            interpolation=interpolation,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    else:
        raise ValueError(f"Unsupported mode '{mode}'; must be 'perspective', 'tps', or 'auto_perspective'")

    geometry = dict(res.metadata)
    warnings: list[str] = []
    auto_dict = None

    if mode_str == "auto_perspective" and detection_result is not None:
        auto_dict = detection_result.to_dict()
        geometry["mode"] = "auto_perspective"
        geometry["auto_detection"] = auto_dict
        warnings.extend(detection_result.warnings)

    metadata: dict[str, Any] = {
        "operation": "dewarp",
        "mode": mode_str,
        "image_size": [image.width, image.height],
        "output_size": [res.rgb.width, res.rgb.height],
        "elapsed_ms": elapsed_ms,
        "interpolation": interpolation,
        "warnings": warnings,
    }
    if auto_dict is not None:
        metadata["auto_detection"] = auto_dict

    return DewarpOutput(
        rgb=res.rgb,
        alpha=res.alpha,
        cutout=res.rgba,
        geometry=geometry,
        metadata=metadata,
    )
