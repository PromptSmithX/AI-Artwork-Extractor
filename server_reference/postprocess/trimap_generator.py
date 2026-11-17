"""Trimap generator for alpha matting refinement.

Converts a 2-D binary segmentation mask into a 3-level trimap:
  - 0: sure background
  - 128: unknown transition band
  - 255: sure foreground
Per implementation brief §3.4.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


MIN_MATTING_PIXELS: int = 16


class EmptyMaskError(ValueError):
    """Raised when an empty binary mask (zero foreground pixels) is provided."""


@dataclass
class TrimapResult:
    """Dataclass holding trimap generation output and parameters."""

    trimap: np.ndarray  # uint8 [H, W], values in {0, 128, 255}
    warnings: list[str] = field(default_factory=list)
    effective_erode_kernel_px: int = 3
    effective_erode_iterations: int = 1
    params: dict[str, Any] = field(default_factory=dict)


def is_too_small_for_matting(mask: np.ndarray, min_pixels: int = MIN_MATTING_PIXELS) -> bool:
    """Check if the foreground pixel count is below the minimum recommended for matting."""
    return bool(np.count_nonzero(mask) < min_pixels)


def compute_padded_crop_box(
    mask: np.ndarray,
    padding_px: int,
    image_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Compute (x0, y0, x1, y1) bounding box around mask foreground with padding, clipped to image_size.

    Args:
        mask: 2-D boolean or uint8 mask array.
        padding_px: Non-negative padding in pixels around the mask bounding box.
        image_size: (width, height) of the image canvas.

    Returns:
        (x0, y0, x1, y1) pixel coordinates clipped to [0, width] and [0, height].
    """
    mask_arr = np.asarray(mask)
    if mask_arr.ndim != 2:
        raise ValueError(f"Mask must be 2-D, got shape {mask_arr.shape}")
    if isinstance(padding_px, bool) or not isinstance(padding_px, int) or padding_px < 0:
        raise ValueError(f"padding_px must be an integer >= 0, got {padding_px}")
    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError(f"image_size dimensions must be positive, got {image_size}")

    ys, xs = np.nonzero(mask_arr)
    if len(xs) == 0:
        raise EmptyMaskError("Cannot compute crop box for an empty mask")

    x0 = max(0, int(xs.min()) - padding_px)
    y0 = max(0, int(ys.min()) - padding_px)
    x1 = min(width, int(xs.max()) + 1 + padding_px)
    y1 = min(height, int(ys.max()) + 1 + padding_px)
    return (x0, y0, x1, y1)


def generate_trimap(
    mask: np.ndarray,
    *,
    erode_kernel_px: int = 3,
    dilate_kernel_px: int = 5,
    erode_iterations: int = 1,
    dilate_iterations: int = 1,
) -> TrimapResult:
    """Generate a 3-level trimap (0=BG, 128=Unknown, 255=Sure FG) from a binary mask.

    Args:
        mask: 2-D bool or uint8 array (any non-zero = foreground).
        erode_kernel_px: Odd positive int for erosion kernel size.
        dilate_kernel_px: Odd positive int for dilation kernel size.
        erode_iterations: Integer >= 0 for number of erosion passes.
        dilate_iterations: Integer >= 0 for number of dilation passes.

    Returns:
        TrimapResult with trimap array, warnings, effective erosion params, and params dict.
    """
    mask_arr = np.asarray(mask)
    if mask_arr.ndim != 2:
        raise ValueError(f"Mask must be a 2-D array, got shape {mask_arr.shape}")

    # Validate kernel sizes
    if (
        isinstance(erode_kernel_px, bool)
        or not isinstance(erode_kernel_px, int)
        or erode_kernel_px <= 0
        or erode_kernel_px % 2 == 0
    ):
        raise ValueError(f"erode_kernel_px must be an odd positive integer, got {erode_kernel_px}")
    if (
        isinstance(dilate_kernel_px, bool)
        or not isinstance(dilate_kernel_px, int)
        or dilate_kernel_px <= 0
        or dilate_kernel_px % 2 == 0
    ):
        raise ValueError(f"dilate_kernel_px must be an odd positive integer, got {dilate_kernel_px}")

    # Validate iterations
    if isinstance(erode_iterations, bool) or not isinstance(erode_iterations, int) or erode_iterations < 0:
        raise ValueError(f"erode_iterations must be an integer >= 0, got {erode_iterations}")
    if isinstance(dilate_iterations, bool) or not isinstance(dilate_iterations, int) or dilate_iterations < 0:
        raise ValueError(f"dilate_iterations must be an integer >= 0, got {dilate_iterations}")

    bool_mask = mask_arr > 0
    if not np.any(bool_mask):
        raise EmptyMaskError("Mask is empty (contains no foreground pixels)")

    u8_mask = np.where(bool_mask, np.uint8(255), np.uint8(0))
    warnings: list[str] = []

    # 1. Sure foreground via erosion with progressive fallback
    eff_k = erode_kernel_px
    eff_it = erode_iterations
    sure_fg: np.ndarray

    if erode_iterations == 0:
        sure_fg = u8_mask.copy()
    else:
        erode_element = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (erode_kernel_px, erode_kernel_px)
        )
        candidate_fg = cv2.erode(u8_mask, erode_element, iterations=erode_iterations)

        if np.count_nonzero(candidate_fg) > 0:
            sure_fg = candidate_fg
        else:
            # Erosion emptied foreground: progressively reduce erosion
            reduced = False
            for it in range(erode_iterations, 0, -1):
                for k in range(erode_kernel_px, 1, -2):
                    if (k, it) == (erode_kernel_px, erode_iterations):
                        continue
                    elem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                    test_fg = cv2.erode(u8_mask, elem, iterations=it)
                    if np.count_nonzero(test_fg) > 0:
                        sure_fg = test_fg
                        eff_k = k
                        eff_it = it
                        reduced = True
                        warnings.append(
                            f"Erosion emptied sure foreground; reduced erosion to kernel={eff_k}px, iterations={eff_it}"
                        )
                        break
                if reduced:
                    break

            if not reduced:
                # Fallback to zero erosion: mask itself is sure-FG
                sure_fg = u8_mask.copy()
                eff_k = 1
                eff_it = 0
                warnings.append(
                    "Erosion emptied sure foreground; fell back to zero erosion (mask is sure foreground)"
                )

    # 2. Dilated region (possible foreground)
    if dilate_iterations == 0:
        possible_fg = u8_mask.copy()
    else:
        dilate_element = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (dilate_kernel_px, dilate_kernel_px)
        )
        possible_fg = cv2.dilate(u8_mask, dilate_element, iterations=dilate_iterations)

    # Check if dilated region touches the array border
    h, w = mask_arr.shape
    border_touched = (
        np.any(possible_fg[0, :] > 0)
        or np.any(possible_fg[h - 1, :] > 0)
        or np.any(possible_fg[:, 0] > 0)
        or np.any(possible_fg[:, w - 1] > 0)
    )
    if border_touched:
        warnings.append("unknown region touches crop border; increase crop padding")

    # 3. Assemble trimap: 0 = BG, 128 = Unknown, 255 = Sure FG
    trimap = np.zeros(mask_arr.shape, dtype=np.uint8)
    trimap[possible_fg > 0] = 128
    trimap[sure_fg > 0] = 255

    params = {
        "erode_kernel_px": erode_kernel_px,
        "dilate_kernel_px": dilate_kernel_px,
        "erode_iterations": erode_iterations,
        "dilate_iterations": dilate_iterations,
        "effective_erode_kernel_px": eff_k,
        "effective_erode_iterations": eff_it,
    }

    return TrimapResult(
        trimap=trimap,
        warnings=warnings,
        effective_erode_kernel_px=eff_k,
        effective_erode_iterations=eff_it,
        params=params,
    )
