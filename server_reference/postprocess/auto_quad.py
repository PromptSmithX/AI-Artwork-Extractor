"""Automatic quadrilateral detection and ordering for perspective dewarp.

Provides corner detection for near-planar artwork masks and canonical clockwise ordering.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import cv2
import numpy as np

from server_reference.postprocess.perspective_transform import _validate_source_points

MIN_QUAD_MASK_PX: int = 64
RECTANGULARITY_WARNING: str = (
    "shape is not a clear quadrilateral; result is mostly a rotation/deskew - adjust the corners or use Mesh (TPS)"
)


@dataclass
class QuadDetection:
    """Result of automatic quadrilateral detection."""

    points: list[list[float]]  # [TL, TR, BR, BL]
    method: str  # "approx_poly" or "min_area_rect"
    rectangularity: float
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "rectangularity": self.rectangularity,
            "warnings": list(self.warnings),
            "source_points": self.points,
        }


def order_quad_clockwise(
    points: Sequence[Sequence[float]] | np.ndarray,
) -> list[list[float]]:
    """Order 4 quadrilateral points clockwise starting from top-left.

    Args:
        points: Exactly 4 finite [x, y] points in image pixel coordinates (y down).

    Returns:
        [TL, TR, BR, BL] as a list of 4 float coordinate pairs.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape != (4, 2):
        raise ValueError(f"points must have shape (4, 2), got {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("points must contain finite numerical values")

    # 1. Centroid
    cx = float(np.mean(pts[:, 0]))
    cy = float(np.mean(pts[:, 1]))

    # 2. Sort by angle atan2(y - cy, x - cx) ascending (clockwise in image coords where y is down)
    angles = [math.atan2(float(p[1]) - cy, float(p[0]) - cx) for p in pts]
    sorted_indices = sorted(range(4), key=lambda i: angles[i])
    pts_sorted = [pts[i] for i in sorted_indices]

    # 3. Find cyclic rotation whose first edge P0->P1 is most horizontal-and-rightward
    best_rot: list[np.ndarray] | None = None
    best_score = float("inf")
    best_xy_sum = float("inf")

    for i in range(4):
        rot = pts_sorted[i:] + pts_sorted[:i]
        p0 = rot[0]
        p1 = rot[1]
        score = abs(math.atan2(float(p1[1]) - p0[1], float(p1[0]) - p0[0]))
        xy_sum = float(p0[0] + p0[1])

        if best_rot is None:
            best_rot = rot
            best_score = score
            best_xy_sum = xy_sum
        else:
            diff = score - best_score
            if diff < -1e-9:
                best_rot = rot
                best_score = score
                best_xy_sum = xy_sum
            elif abs(diff) <= 1e-9:
                if xy_sum < best_xy_sum:
                    best_rot = rot
                    best_score = score
                    best_xy_sum = xy_sum

    assert best_rot is not None
    return [[float(p[0]), float(p[1])] for p in best_rot]


def rotate_quad_start(
    points: Sequence[Sequence[float]] | np.ndarray,
    k: int = 1,
) -> list[list[float]]:
    """Cyclic shift so the new TL is the point at index k. Order stays clockwise."""
    pts = [[float(p[0]), float(p[1])] for p in points]
    if len(pts) != 4:
        raise ValueError(f"points must contain exactly 4 points, got {len(pts)}")
    shift = k % 4
    return pts[shift:] + pts[:shift]


def is_convex_quad(points: Sequence[Sequence[float]] | np.ndarray) -> bool:
    """True iff all 4 consecutive cross products are > 1e-4 and polygon area > 1e-4."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape != (4, 2) or not np.all(np.isfinite(pts)):
        return False

    for i in range(4):
        p0 = pts[i]
        p1 = pts[(i + 1) % 4]
        p2 = pts[(i + 2) % 4]
        v1 = p1 - p0
        v2 = p2 - p1
        cp = v1[0] * v2[1] - v1[1] * v2[0]
        if cp <= 1e-4:
            return False

    x = pts[:, 0]
    y = pts[:, 1]
    signed_area = 0.5 * (
        (x[0] * y[1] - x[1] * y[0])
        + (x[1] * y[2] - x[2] * y[1])
        + (x[2] * y[3] - x[3] * y[2])
        + (x[3] * y[0] - x[0] * y[3])
    )
    return bool(signed_area > 1e-4)


def detect_artwork_quad(mask: np.ndarray) -> QuadDetection:
    """Detect 4 quadrilateral corners from an artwork mask.

    Args:
        mask: 2D array (bool, uint8 > 127, or float > 0.5).

    Returns:
        QuadDetection with ordered points [TL, TR, BR, BL], method, rectangularity, and warnings.
    """
    mask_arr = np.asarray(mask)
    if mask_arr.ndim != 2:
        raise ValueError(f"mask must be a 2D array, got shape {mask_arr.shape}")

    if mask_arr.dtype == bool:
        bin_mask = mask_arr
    elif np.issubdtype(mask_arr.dtype, np.floating):
        bin_mask = mask_arr > 0.5
    else:
        bin_mask = mask_arr > 127

    fg_count = int(np.count_nonzero(bin_mask))
    if fg_count == 0:
        raise ValueError("mask is empty")
    if fg_count < MIN_QUAD_MASK_PX:
        raise ValueError(f"mask too small for automatic quad detection (need >= {MIN_QUAD_MASK_PX} px)")

    height, width = mask_arr.shape
    mask_u8 = bin_mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("mask is empty")

    all_pts = np.concatenate(contours, axis=0)
    hull = cv2.convexHull(all_pts)

    peri = cv2.arcLength(hull, True)
    eps_ratios = np.linspace(0.005, 0.15, 30)

    candidate_pts: np.ndarray | None = None
    candidate_method: str | None = None
    mask_area = float(fg_count)

    for eps_ratio in eps_ratios:
        epsilon = float(eps_ratio * peri)
        approx = cv2.approxPolyDP(hull, epsilon, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            pts_tmp = approx.reshape(4, 2).astype(np.float64)
            x_tmp = pts_tmp[:, 0]
            y_tmp = pts_tmp[:, 1]
            approx_area = 0.5 * abs(
                (x_tmp[0] * y_tmp[1] - x_tmp[1] * y_tmp[0])
                + (x_tmp[1] * y_tmp[2] - x_tmp[2] * y_tmp[1])
                + (x_tmp[2] * y_tmp[3] - x_tmp[3] * y_tmp[2])
                + (x_tmp[3] * y_tmp[0] - x_tmp[0] * y_tmp[3])
            )
            if approx_area > 1e-4 and (mask_area / approx_area) <= 1.20:
                candidate_pts = pts_tmp
                candidate_method = "approx_poly"
                break

    if candidate_pts is None:
        rect = cv2.minAreaRect(hull)
        candidate_pts = cv2.boxPoints(rect).astype(np.float64)
        candidate_method = "min_area_rect"

    def _clip_and_order(pts_raw: np.ndarray) -> np.ndarray:
        clipped = pts_raw.copy()
        clipped[:, 0] = np.clip(clipped[:, 0], 0.0, float(width))
        clipped[:, 1] = np.clip(clipped[:, 1], 0.0, float(height))
        ordered = order_quad_clockwise(clipped)
        return np.asarray(ordered, dtype=np.float64)

    ordered_pts = _clip_and_order(candidate_pts)

    is_valid = False
    try:
        _validate_source_points(ordered_pts, width, height)
        is_valid = True
    except ValueError:
        is_valid = False

    if not is_valid:
        rect = cv2.minAreaRect(hull)
        candidate_pts = cv2.boxPoints(rect).astype(np.float64)
        candidate_method = "min_area_rect"
        ordered_pts = _clip_and_order(candidate_pts)
        try:
            _validate_source_points(ordered_pts, width, height)
        except ValueError as exc:
            raise ValueError(f"Failed to detect valid quadrilateral from mask: {exc}") from exc

    # 7. Rectangularity
    mask_area = float(fg_count)
    x = ordered_pts[:, 0]
    y = ordered_pts[:, 1]
    quad_area = 0.5 * abs(
        (x[0] * y[1] - x[1] * y[0])
        + (x[1] * y[2] - x[2] * y[1])
        + (x[2] * y[3] - x[3] * y[2])
        + (x[3] * y[0] - x[0] * y[3])
    )
    if quad_area <= 1e-6:
        rectangularity = 0.0
    else:
        rectangularity = round(float(np.clip(mask_area / quad_area, 0.0, 1.5)), 4)

    # 8. Warnings
    warnings: list[str] = []
    if candidate_method == "min_area_rect" or rectangularity < 0.80:
        warnings.append(RECTANGULARITY_WARNING)

    return QuadDetection(
        points=ordered_pts.tolist(),
        method=candidate_method,
        rectangularity=rectangularity,
        warnings=warnings,
    )
