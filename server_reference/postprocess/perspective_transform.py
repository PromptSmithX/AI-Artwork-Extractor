"""4-point perspective correction for AI Artwork Extractor.

Performs planar perspective homography warping for RGB images, alpha mattes,
and binary masks using OpenCV.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import cv2
import numpy as np
from PIL import Image

MAX_OUTPUT_SIDE: int = 8192


@dataclass
class GeometryResult:
    """Result of perspective warping."""

    rgb: Image.Image
    alpha: np.ndarray
    mask: Optional[np.ndarray]
    rgba: Image.Image
    metadata: dict[str, Any]


def apply_homography_to_points(
    H: np.ndarray | Sequence[Sequence[float]],
    points: np.ndarray | Sequence[Sequence[float]] | Sequence[float],
) -> np.ndarray:
    """Apply a 3x3 homography matrix to 2D points.

    Args:
        H: 3x3 homography matrix.
        points: Points of shape (N, 2) or a single point (2,).

    Returns:
        Transformed points as a numpy array.
    """
    H_mat = np.asarray(H, dtype=np.float64)
    if H_mat.shape != (3, 3):
        raise ValueError(f"Homography matrix H must have shape (3, 3), got {H_mat.shape}")

    pts = np.asarray(points, dtype=np.float64)
    single_point = False
    if pts.ndim == 1 and pts.shape[0] == 2:
        single_point = True
        pts = pts.reshape(1, 2)
    elif pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"points must have shape (N, 2) or (2,), got {pts.shape}")

    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    hom = np.hstack([pts, ones])
    transformed = (H_mat @ hom.T).T
    w = transformed[:, 2:3]
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    result = transformed[:, :2] / w

    if single_point:
        return result[0]
    return result


def _validate_source_points(
    source_points: Sequence[Sequence[float]] | np.ndarray,
    image_width: int,
    image_height: int,
    tol: float = 1.0,
) -> np.ndarray:
    """Validate source quadrilateral points."""
    pts = np.asarray(source_points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"source_points must have shape (4, 2), got {pts.shape}")
    if pts.shape[0] != 4:
        raise ValueError(f"source_points must contain exactly 4 points, got {pts.shape[0]}")

    if not np.all(np.isfinite(pts)):
        raise ValueError("source_points must contain finite numerical values")

    # Inside image bounds (allowing tolerance)
    min_x, max_x = -tol, float(image_width) + tol
    min_y, max_y = -tol, float(image_height) + tol
    for idx, (x, y) in enumerate(pts):
        if not (min_x <= x <= max_x and min_y <= y <= max_y):
            raise ValueError(
                f"source_points[{idx}] = ({x}, {y}) is outside image bounds "
                f"[0, {image_width}] x [0, {image_height}] with tolerance {tol}px"
            )

    # Cross products and signed area
    x = pts[:, 0]
    y = pts[:, 1]
    signed_area = 0.5 * (
        (x[0] * y[1] - x[1] * y[0])
        + (x[1] * y[2] - x[2] * y[1])
        + (x[2] * y[3] - x[3] * y[2])
        + (x[3] * y[0] - x[0] * y[3])
    )

    cp_list = []
    for i in range(4):
        p0 = pts[i]
        p1 = pts[(i + 1) % 4]
        p2 = pts[(i + 2) % 4]
        v1 = p1 - p0
        v2 = p2 - p1
        cp_list.append(v1[0] * v2[1] - v1[1] * v2[0])

    if any(abs(cp) < 1e-4 for cp in cp_list):
        raise ValueError("source_points are degenerate: collinear points detected")

    if abs(signed_area) < 1e-4:
        raise ValueError(f"source_points are degenerate: zero area detected ({signed_area})")

    if signed_area < -1e-4:
        raise ValueError("source_points must be ordered clockwise in image coordinates (got counter-clockwise)")

    if any(cp <= 1e-4 for cp in cp_list):
        raise ValueError("source_points do not form a strictly convex quadrilateral")

    return pts


def perspective_warp(
    image: Image.Image,
    alpha_or_mask: np.ndarray,
    source_points: Sequence[Sequence[float]] | np.ndarray,
    output_size: tuple[int, int] | list[int] | None = None,
    *,
    interpolation: str = "linear",
    mask_is_binary: bool | None = None,
) -> GeometryResult:
    """Apply 4-point perspective warp to image and mask/alpha."""
    if not isinstance(image, Image.Image):
        raise TypeError(f"image must be a PIL Image, got {type(image)}")

    if image.mode not in ("RGB", "RGBA"):
        raise ValueError(f"image mode must be 'RGB' or 'RGBA', got '{image.mode}'")

    if interpolation not in ("linear", "cubic"):
        raise ValueError(f"Unsupported interpolation '{interpolation}'; must be 'linear' or 'cubic'")

    alpha_arr = np.asarray(alpha_or_mask)
    if alpha_arr.ndim != 2:
        raise ValueError(f"alpha_or_mask must be a 2D array of shape (H, W), got {alpha_arr.shape}")

    if alpha_arr.shape != (image.height, image.width):
        raise ValueError(
            f"Shape of alpha_or_mask {alpha_arr.shape} does not match image dimensions (H={image.height}, W={image.width})"
        )

    pts = _validate_source_points(source_points, image.width, image.height)

    # Determine binary vs alpha
    if mask_is_binary is not None:
        is_binary = bool(mask_is_binary)
    else:
        if alpha_arr.dtype == bool:
            is_binary = True
        elif np.issubdtype(alpha_arr.dtype, np.integer):
            unique_vals = set(np.unique(alpha_arr))
            if unique_vals.issubset({0, 1}) or unique_vals.issubset({0, 255}):
                is_binary = True
            else:
                is_binary = False
        elif np.issubdtype(alpha_arr.dtype, np.floating):
            is_binary = False
        else:
            raise ValueError(f"Unsupported dtype for alpha_or_mask: {alpha_arr.dtype}")

    if is_binary:
        if alpha_arr.dtype == bool:
            mask_in = alpha_arr
        elif np.issubdtype(alpha_arr.dtype, np.floating):
            mask_in = alpha_arr > 0.5
        else:
            mask_in = alpha_arr != 0
        alpha_in = mask_in.astype(np.float32)
    else:
        mask_in = None
        if np.issubdtype(alpha_arr.dtype, np.floating):
            alpha_in = np.clip(alpha_arr.astype(np.float32), 0.0, 1.0)
        else:
            arr_f = alpha_arr.astype(np.float32)
            if arr_f.size > 0 and arr_f.max() > 1.0:
                arr_f = arr_f / 255.0
            alpha_in = np.clip(arr_f, 0.0, 1.0)

    # Derive or validate output size
    if output_size is None:
        len_top = float(np.linalg.norm(pts[1] - pts[0]))
        len_bottom = float(np.linalg.norm(pts[2] - pts[3]))
        len_left = float(np.linalg.norm(pts[3] - pts[0]))
        len_right = float(np.linalg.norm(pts[2] - pts[1]))
        w = max(1, int(round(max(len_top, len_bottom))))
        h = max(1, int(round(max(len_left, len_right))))
    else:
        if len(output_size) != 2:
            raise ValueError(f"output_size must be a 2-tuple (w, h), got {output_size}")
        w, h = int(output_size[0]), int(output_size[1])
        if w <= 0 or h <= 0:
            raise ValueError(f"output_size dimensions must be positive, got ({w}, {h})")

    if w > MAX_OUTPUT_SIDE or h > MAX_OUTPUT_SIDE:
        raise ValueError(f"output_size ({w}, {h}) exceeds MAX_OUTPUT_SIDE ({MAX_OUTPUT_SIDE})")

    dst_points = np.array(
        [[0.0, 0.0], [float(w - 1), 0.0], [float(w - 1), float(h - 1)], [0.0, float(h - 1)]],
        dtype=np.float32,
    )
    src_points = pts.astype(np.float32)
    H = cv2.getPerspectiveTransform(src_points, dst_points)

    # Split RGB and input alpha if RGBA
    if image.mode == "RGBA":
        rgb_pil = Image.merge("RGB", image.split()[:3])
        img_alpha = np.array(image.getchannel("A"), dtype=np.float32) / 255.0
    else:
        rgb_pil = image
        img_alpha = None

    rgb_arr = np.array(rgb_pil)

    # Warp RGB
    if interpolation == "cubic":
        warped_rgb_float = cv2.warpPerspective(
            rgb_arr.astype(np.float32),
            H,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        warped_rgb_arr = np.clip(np.round(warped_rgb_float), 0, 255).astype(np.uint8)
    else:
        warped_rgb_arr = cv2.warpPerspective(
            rgb_arr,
            H,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

    # Warp alpha and mask
    warped_alpha = cv2.warpPerspective(
        alpha_in,
        H,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )

    if mask_in is not None:
        warped_mask_u8 = cv2.warpPerspective(
            mask_in.astype(np.uint8),
            H,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        warped_mask: Optional[np.ndarray] = warped_mask_u8.astype(bool)
    else:
        warped_mask = None

    # Multiply in RGBA input alpha if present
    if img_alpha is not None:
        warped_img_alpha = cv2.warpPerspective(
            img_alpha,
            H,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        warped_alpha = warped_alpha * warped_img_alpha

    warped_alpha = np.clip(warped_alpha, 0.0, 1.0).astype(np.float32)

    # Build images
    warped_rgb = Image.fromarray(warped_rgb_arr, mode="RGB")
    alpha_u8 = np.clip(np.round(warped_alpha * 255.0), 0, 255).astype(np.uint8)
    warped_rgba_arr = np.dstack((warped_rgb_arr, alpha_u8))
    warped_rgba = Image.fromarray(warped_rgba_arr, mode="RGBA")

    metadata: dict[str, Any] = {
        "mode": "perspective",
        "homography": H.tolist(),
        "source_points": pts.tolist(),
        "target_points": dst_points.tolist(),
        "output_size": [int(w), int(h)],
        "interpolation": interpolation,
        "input_size": [int(image.width), int(image.height)],
    }

    return GeometryResult(
        rgb=warped_rgb,
        alpha=warped_alpha,
        mask=warped_mask,
        rgba=warped_rgba,
        metadata=metadata,
    )
