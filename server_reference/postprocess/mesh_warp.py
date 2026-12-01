"""Thin Plate Spline (TPS) / control-point mesh warp for curved artwork.

Provides 2D control-point dewarping via inverse Thin Plate Spline mapping,
ensuring consistent coordinate transformation across RGB, alpha, and mask.
Uses scipy.interpolate.RBFInterpolator with kernel='thin_plate_spline' and
OpenCV cv2.remap with chunked evaluation to bound memory.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import RBFInterpolator
from scipy.spatial.distance import pdist

MAX_CONTROL_POINTS: int = 256
MAX_OUTPUT_SIDE: int = 8192
DEFAULT_CHUNK_PIXELS: int = 131072


@dataclass
class TpsWarpResult:
    """Result of a Thin Plate Spline warp."""

    rgb: Image.Image
    alpha: np.ndarray  # float32 HxW [0, 1]
    mask: np.ndarray | None  # bool HxW or None
    rgba: Image.Image
    metadata: dict[str, Any]


def default_grid_points(
    width: float,
    height: float,
    cols: int,
    rows: int,
) -> np.ndarray:
    """Return a regular grid of control points of shape (rows * cols, 2).

    Points are ordered row-by-row: (x, y) coordinates spanning [0, width]
    and [0, height].
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"width and height must be positive, got width={width}, height={height}")
    if cols < 2 or rows < 2:
        raise ValueError(f"cols and rows must be at least 2, got cols={cols}, rows={rows}")

    xs = np.linspace(0.0, float(width), cols, dtype=np.float64)
    ys = np.linspace(0.0, float(height), rows, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)
    return np.column_stack([grid_x.ravel(), grid_y.ravel()])


def _check_not_collinear(pts: np.ndarray, name: str) -> None:
    """Validate that 2D points in pts are not all collinear."""
    if len(pts) < 3:
        return
    centered = pts - np.mean(pts, axis=0)
    _, s, _ = np.linalg.svd(centered)
    if len(s) < 2 or s[1] < 1e-4:
        raise ValueError(f"{name} are all collinear")


def _validate_control_points(
    source_points: Any,
    target_points: Any,
    *,
    input_size: tuple[int, int] | None = None,
    output_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate source and target control point sets."""
    src = np.asarray(source_points, dtype=np.float64)
    dst = np.asarray(target_points, dtype=np.float64)

    if src.ndim != 2 or src.shape[1] != 2:
        raise ValueError(f"source_points must have shape (N, 2), got {src.shape}")
    if dst.ndim != 2 or dst.shape[1] != 2:
        raise ValueError(f"target_points must have shape (N, 2), got {dst.shape}")

    n_src = len(src)
    n_dst = len(dst)

    if n_src != n_dst:
        raise ValueError(f"Mismatched control point counts: source has {n_src}, target has {n_dst}")
    if n_src < 3:
        raise ValueError(f"At least 3 control points required, got {n_src}")
    if n_src > MAX_CONTROL_POINTS:
        raise ValueError(f"Number of control points ({n_src}) exceeds MAX_CONTROL_POINTS ({MAX_CONTROL_POINTS})")

    if not np.all(np.isfinite(src)):
        raise ValueError("source_points must contain finite coordinates (no NaN or Inf)")
    if not np.all(np.isfinite(dst)):
        raise ValueError("target_points must contain finite coordinates (no NaN or Inf)")

    if n_src > 1:
        if np.any(pdist(src) < 0.5):
            raise ValueError("source_points contains duplicate points (within 0.5px)")
        if np.any(pdist(dst) < 0.5):
            raise ValueError("target_points contains duplicate points (within 0.5px)")

    _check_not_collinear(src, "source_points")
    _check_not_collinear(dst, "target_points")

    if input_size is not None:
        in_w, in_h = input_size
        tol = 1.0
        if (
            np.any(src[:, 0] < -tol)
            or np.any(src[:, 0] > in_w + tol)
            or np.any(src[:, 1] < -tol)
            or np.any(src[:, 1] > in_h + tol)
        ):
            raise ValueError(
                f"source_points coordinates out of bounds for input size ({in_w}, {in_h}) with 1px tolerance"
            )

    if output_size is not None:
        out_w, out_h = output_size
        tol = 1.0
        if (
            np.any(dst[:, 0] < -tol)
            or np.any(dst[:, 0] > out_w + tol)
            or np.any(dst[:, 1] < -tol)
            or np.any(dst[:, 1] > out_h + tol)
        ):
            raise ValueError(
                f"target_points coordinates out of bounds for output size ({out_w}, {out_h}) with 1px tolerance"
            )

    return src, dst


def build_inverse_maps(
    source_points: Any,
    target_points: Any,
    output_size: tuple[int, int] | Sequence[int],
    smoothing: float = 0.0,
    *,
    input_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build inverse coordinate maps (map_x, map_y) from output space to input space.

    Fits an RBFInterpolator(target_points, source_points, kernel='thin_plate_spline')
    and evaluates on the output pixel grid in row chunks to bound memory.

    Args:
        source_points: N×2 pixel coordinates in the input frame.
        target_points: N×2 pixel coordinates in the output frame.
        output_size: (width, height) of the output frame.
        smoothing: TPS smoothing parameter (>= 0.0).
        input_size: Optional (width, height) to validate source points bounds.

    Returns:
        (map_x, map_y): float32 arrays of shape (out_h, out_w).
    """
    if not isinstance(output_size, (tuple, list)) or len(output_size) != 2:
        raise ValueError(f"output_size must be a tuple or list of (width, height), got {output_size}")
    out_w, out_h = output_size
    if not isinstance(out_w, (int, np.integer)) or not isinstance(out_h, (int, np.integer)):
        raise ValueError(f"output_size components must be integers, got ({type(out_w).__name__}, {type(out_h).__name__})")
    if out_w < 1 or out_w > MAX_OUTPUT_SIDE or out_h < 1 or out_h > MAX_OUTPUT_SIDE:
        raise ValueError(f"output_size components must be in range 1..{MAX_OUTPUT_SIDE}, got ({out_w}, {out_h})")
    if smoothing < 0.0:
        raise ValueError(f"smoothing must be >= 0.0, got {smoothing}")

    src_pts, dst_pts = _validate_control_points(
        source_points,
        target_points,
        input_size=input_size,
        output_size=(int(out_w), int(out_h)),
    )

    rbf = RBFInterpolator(dst_pts, src_pts, kernel="thin_plate_spline", smoothing=float(smoothing))

    out_w_int = int(out_w)
    out_h_int = int(out_h)

    map_x = np.empty((out_h_int, out_w_int), dtype=np.float32)
    map_y = np.empty((out_h_int, out_w_int), dtype=np.float32)

    chunk_rows = max(1, min(out_h_int, DEFAULT_CHUNK_PIXELS // max(1, out_w_int)))

    for y_start in range(0, out_h_int, chunk_rows):
        y_end = min(y_start + chunk_rows, out_h_int)
        chunk_h = y_end - y_start

        ys = np.arange(y_start, y_end, dtype=np.float32)
        xs = np.arange(out_w_int, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)

        coords = np.column_stack([gx.ravel(), gy.ravel()])
        mapped = rbf(coords)

        map_x[y_start:y_end, :] = mapped[:, 0].reshape((chunk_h, out_w_int)).astype(np.float32)
        map_y[y_start:y_end, :] = mapped[:, 1].reshape((chunk_h, out_w_int)).astype(np.float32)

    return map_x, map_y


def tps_warp(
    image: Image.Image,
    alpha_or_mask: np.ndarray,
    source_points: Any,
    target_points: Any,
    output_size: tuple[int, int] | Sequence[int],
    *,
    interpolation: str = "linear",
    mask_is_binary: bool | None = None,
    smoothing: float = 0.0,
) -> TpsWarpResult:
    """Warp image and alpha/mask using Thin Plate Spline control points.

    Args:
        image: PIL Image in 'RGB' or 'RGBA' mode.
        alpha_or_mask: numpy 2D array matching image size.
        source_points: N×2 pixel coordinates in input image.
        target_points: N×2 pixel coordinates in output image.
        output_size: (width, height) of destination image.
        interpolation: 'linear' or 'cubic' for RGB warp.
        mask_is_binary: Optional override to treat alpha_or_mask as binary mask.
        smoothing: TPS regularization parameter (>= 0.0).

    Returns:
        TpsWarpResult with rgb, alpha, mask, rgba, and metadata.
    """
    if not isinstance(image, Image.Image):
        raise ValueError(f"image must be a PIL Image, got {type(image)}")
    if image.mode not in ("RGB", "RGBA"):
        raise ValueError(f"image mode must be 'RGB' or 'RGBA', got '{image.mode}'")

    in_w, in_h = image.size
    if in_w < 1 or in_h < 1:
        raise ValueError(f"image has invalid size ({in_w}, {in_h})")

    if not isinstance(alpha_or_mask, np.ndarray):
        raise ValueError(f"alpha_or_mask must be a numpy ndarray, got {type(alpha_or_mask)}")
    if alpha_or_mask.ndim != 2:
        raise ValueError(f"alpha_or_mask must be 2D array (HxW), got shape {alpha_or_mask.shape}")
    if alpha_or_mask.shape != (in_h, in_w):
        raise ValueError(
            f"alpha_or_mask shape {alpha_or_mask.shape} does not match image size (H={in_h}, W={in_w})"
        )

    interp_key = interpolation.lower().strip()
    if interp_key == "linear":
        cv2_interp = cv2.INTER_LINEAR
    elif interp_key == "cubic":
        cv2_interp = cv2.INTER_CUBIC
    else:
        raise ValueError(f"Unsupported interpolation '{interpolation}'. Supported: 'linear', 'cubic'.")

    map_x, map_y = build_inverse_maps(
        source_points,
        target_points,
        output_size,
        smoothing=smoothing,
        input_size=(in_w, in_h),
    )

    out_w, out_h = output_size
    out_w_int = int(out_w)
    out_h_int = int(out_h)

    # Determine whether alpha_or_mask is binary
    if mask_is_binary is not None:
        is_binary = bool(mask_is_binary)
    else:
        if alpha_or_mask.dtype == bool:
            is_binary = True
        elif np.issubdtype(alpha_or_mask.dtype, np.integer):
            unique_vals = np.unique(alpha_or_mask)
            is_binary = (
                np.isin(unique_vals, [0, 1]).all()
                or np.isin(unique_vals, [0, 255]).all()
            )
        else:
            is_binary = False

    # Extract mask and alpha float representations
    if is_binary:
        if alpha_or_mask.dtype == bool:
            mask_in = alpha_or_mask
        elif np.issubdtype(alpha_or_mask.dtype, np.integer):
            unique_vals = np.unique(alpha_or_mask)
            if np.isin(unique_vals, [0, 1]).all() or np.isin(unique_vals, [0, 255]).all():
                mask_in = alpha_or_mask > 0
            else:
                mask_in = alpha_or_mask > 127
        else:
            mask_in = alpha_or_mask > 0.5
        alpha_in = mask_in.astype(np.float32)
    else:
        mask_in = None
        if alpha_or_mask.dtype == bool:
            alpha_in = alpha_or_mask.astype(np.float32)
        elif np.issubdtype(alpha_or_mask.dtype, np.integer):
            unique_vals = np.unique(alpha_or_mask)
            if np.isin(unique_vals, [0, 1]).all() and 1 in unique_vals:
                alpha_in = alpha_or_mask.astype(np.float32)
            else:
                alpha_in = np.clip(alpha_or_mask.astype(np.float32) / 255.0, 0.0, 1.0)
        else:
            if alpha_or_mask.max() > 1.0:
                alpha_in = np.clip(alpha_or_mask.astype(np.float32) / 255.0, 0.0, 1.0)
            else:
                alpha_in = np.clip(alpha_or_mask.astype(np.float32), 0.0, 1.0)

    # Remap RGB
    rgb_np = np.asarray(image.convert("RGB"), dtype=np.uint8)
    warped_rgb = cv2.remap(
        rgb_np,
        map_x,
        map_y,
        cv2_interp,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    warped_rgb = np.clip(warped_rgb, 0, 255).astype(np.uint8)
    rgb_pil = Image.fromarray(warped_rgb, mode="RGB")

    # Remap Alpha
    warped_alpha = cv2.remap(
        alpha_in,
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    warped_alpha = np.clip(warped_alpha, 0.0, 1.0).astype(np.float32)

    # If RGBA, multiply input image alpha
    if image.mode == "RGBA":
        img_alpha = np.asarray(image, dtype=np.float32)[:, :, 3] / 255.0
        warped_img_alpha = cv2.remap(
            img_alpha,
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        warped_img_alpha = np.clip(warped_img_alpha, 0.0, 1.0).astype(np.float32)
        final_alpha = np.clip(warped_alpha * warped_img_alpha, 0.0, 1.0).astype(np.float32)
    else:
        final_alpha = warped_alpha

    # Remap Mask (if binary)
    if is_binary and mask_in is not None:
        mask_u8 = (mask_in.astype(np.uint8)) * 255
        warped_mask_u8 = cv2.remap(
            mask_u8,
            map_x,
            map_y,
            cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        result_mask: np.ndarray | None = (warped_mask_u8 > 127).astype(bool)
    else:
        result_mask = None

    # Construct RGBA
    alpha_u8 = np.clip(np.round(final_alpha * 255.0), 0, 255).astype(np.uint8)
    rgba_np = np.dstack([warped_rgb, alpha_u8])
    rgba_pil = Image.fromarray(rgba_np, mode="RGBA")

    # Build JSON-serializable metadata
    src_pts = np.asarray(source_points, dtype=np.float64)
    dst_pts = np.asarray(target_points, dtype=np.float64)
    metadata = {
        "mode": "tps",
        "source_points": src_pts.tolist(),
        "target_points": dst_pts.tolist(),
        "output_size": [out_w_int, out_h_int],
        "interpolation": interp_key,
        "smoothing": float(smoothing),
        "input_size": [int(in_w), int(in_h)],
        "kernel": "thin_plate_spline",
    }

    return TpsWarpResult(
        rgb=rgb_pil,
        alpha=final_alpha,
        mask=result_mask,
        rgba=rgba_pil,
        metadata=metadata,
    )
