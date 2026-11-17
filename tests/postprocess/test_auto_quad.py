"""Tests for automatic quadrilateral detection and ordering.

Covers:
- Synthetic perspective quads at various rotations with perspective skew and fringe noise
- Ellipse mask (FakeSam3 candidate 1) fallback to min_area_rect / warning
- Multi-component mask handling
- Empty and sub-threshold mask errors
- Mask touching image border
- Mask dtype invariance (uint8, bool, float)
- order_quad_clockwise permutation invariance and orientation
- rotate_quad_start cyclic shifts
- is_convex_quad validation
"""
from __future__ import annotations

import itertools
import math

import cv2
import numpy as np
from PIL import Image
import pytest

from server_reference.fake_engines import FakeSam3Engine
from server_reference.postprocess.auto_quad import (
    MIN_QUAD_MASK_PX,
    RECTANGULARITY_WARNING,
    detect_artwork_quad,
    is_convex_quad,
    order_quad_clockwise,
    rotate_quad_start,
)
from server_reference.postprocess.perspective_transform import _validate_source_points
from server_reference.schemas import Mode


def test_synthetic_perspective_quads():
    """Verify detection on synthetic quads across 0, 15, 30, 45, 80, 170 degrees with skew and fringe noise."""
    angles_deg = [0, 15, 30, 45, 80, 170]
    w_box, h_box = 200, 160
    side_len = max(w_box, h_box)
    rng = np.random.RandomState(42)

    for deg in angles_deg:
        rad = math.radians(deg)
        # Quad with mild perspective skew: top edge slightly tilted down by ~1.4 deg
        pts0 = np.array([[-100.0, -75.0], [100.0, -80.0], [90.0, 75.0], [-95.0, 80.0]])
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        R = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        pts_rot = (pts0 @ R.T) + np.array([300.0, 300.0])

        gt_ordered = np.array(order_quad_clockwise(pts_rot))

        mask = np.zeros((600, 600), dtype=np.uint8)
        cv2.fillPoly(mask, [pts_rot.astype(np.int32)], 255)

        # Add fringe noise within ~3% of side length (5x5 kernel dilation zone)
        dilated = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)
        fringe_zone = (dilated > 0) & (mask == 0)
        noise = (rng.rand(*mask.shape) < 0.08) & fringe_zone
        mask[noise] = 255

        det = detect_artwork_quad(mask)
        det_pts = np.array(det.points)

        # 1. Valid source points
        _validate_source_points(det_pts, 600, 600)
        assert is_convex_quad(det_pts)

        # 2. Angle |angle(TL->TR)| <= 45 degrees
        p0, p1 = det_pts[0], det_pts[1]
        edge_angle = math.degrees(abs(math.atan2(p1[1] - p0[1], p1[0] - p0[0])))
        assert edge_angle <= 45.0 + 1e-4, f"deg={deg} has edge_angle={edge_angle} > 45"

        # 3. Each corner within 3% of side length
        dists = [np.linalg.norm(det_pts[i] - gt_ordered[i]) for i in range(4)]
        max_dist = max(dists)
        assert max_dist <= 0.03 * side_len, f"deg={deg} max corner distance {max_dist} > {0.03 * side_len}"
        assert det.method == "approx_poly"
        assert len(det.warnings) == 0


def test_ellipse_mask_warning_and_validation():
    """Verify ellipse mask triggers min_area_rect or rectangularity < 0.80 and produces exact warning."""
    engine = FakeSam3Engine()
    img = Image.new("RGB", (64, 64))
    res = engine.segment(img, mode=Mode.TEXT)
    mask1 = res.masks[1]

    det = detect_artwork_quad(mask1)
    assert det.method == "min_area_rect" or det.rectangularity < 0.80
    assert RECTANGULARITY_WARNING in det.warnings
    # Passes validation without crash
    _validate_source_points(det.points, 64, 64)
    assert is_convex_quad(det.points)


def test_multi_component_mask():
    """Verify multi-component mask has convex hull covering all components."""
    mask = np.zeros((500, 500), dtype=np.uint8)
    cv2.rectangle(mask, (50, 50), (150, 150), 255, -1)
    cv2.rectangle(mask, (300, 300), (420, 420), 255, -1)

    det = detect_artwork_quad(mask)
    _validate_source_points(det.points, 500, 500)
    pts = np.array(det.points)
    # Hull should cover both blobs
    assert pts[:, 0].min() <= 55
    assert pts[:, 0].max() >= 415
    assert pts[:, 1].min() <= 55
    assert pts[:, 1].max() >= 415


def test_empty_and_too_small_mask():
    """Verify empty mask and mask < MIN_QUAD_MASK_PX raise descriptive ValueError."""
    # Empty mask
    empty = np.zeros((100, 100), dtype=np.uint8)
    with pytest.raises(ValueError, match="mask is empty"):
        detect_artwork_quad(empty)

    # Too small mask (< 64 px)
    small = np.zeros((100, 100), dtype=np.uint8)
    small[20:25, 20:25] = 255  # 25 pixels
    with pytest.raises(ValueError, match=rf"mask too small for automatic quad detection \(need >= {MIN_QUAD_MASK_PX} px\)"):
        detect_artwork_quad(small)


def test_mask_touching_image_border():
    """Verify points for a mask touching image border are clipped and valid."""
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(mask, (0, 0), (120, 150), 255, -1)

    det = detect_artwork_quad(mask)
    pts = np.array(det.points)
    assert np.all(pts[:, 0] >= 0.0) and np.all(pts[:, 0] <= 200.0)
    assert np.all(pts[:, 1] >= 0.0) and np.all(pts[:, 1] <= 200.0)
    _validate_source_points(det.points, 200, 200)


def test_mask_dtype_invariance():
    """Verify uint8 {0, 255}, bool, and float masks give identical detection results."""
    mask_u8 = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(mask_u8, (30, 40), (170, 160), 255, -1)

    mask_bool = mask_u8 > 127
    mask_float = (mask_u8 / 255.0).astype(np.float32)

    det_u8 = detect_artwork_quad(mask_u8)
    det_bool = detect_artwork_quad(mask_bool)
    det_float = detect_artwork_quad(mask_float)

    assert det_u8.points == det_bool.points == det_float.points
    assert det_u8.method == det_bool.method == det_float.method
    assert det_u8.rectangularity == det_bool.rectangularity == det_float.rectangularity
    assert det_u8.warnings == det_bool.warnings == det_float.warnings


def test_order_quad_clockwise():
    """Verify order_quad_clockwise is permutation invariant and produces canonical TL,TR,BR,BL."""
    # Axis-aligned rectangle
    rect = [[10.0, 20.0], [150.0, 20.0], [150.0, 90.0], [10.0, 90.0]]
    ordered = order_quad_clockwise(rect)
    assert ordered == rect

    # All 24 permutations give identical output
    known_quad = [[12.0, 15.0], [120.0, 10.0], [115.0, 95.0], [18.0, 85.0]]
    canonical = order_quad_clockwise(known_quad)
    for p in itertools.permutations(known_quad):
        assert order_quad_clockwise(p) == canonical

    # Counter-clockwise input becomes clockwise
    ccw = [known_quad[0], known_quad[3], known_quad[2], known_quad[1]]
    assert order_quad_clockwise(ccw) == canonical


def test_rotate_quad_start():
    """Verify rotate_quad_start shifts correctly, 4 rotations return original, and k=1 is valid."""
    pts = [[10.0, 20.0], [150.0, 20.0], [150.0, 90.0], [10.0, 90.0]]
    r1 = rotate_quad_start(pts, 1)
    assert r1 == [[150.0, 20.0], [150.0, 90.0], [10.0, 90.0], [10.0, 20.0]]

    # 4 rotations return original
    r4 = rotate_quad_start(pts, 4)
    assert r4 == pts

    r_iter = pts
    for _ in range(4):
        r_iter = rotate_quad_start(r_iter, 1)
    assert r_iter == pts

    # k=1 output passes convex quad validation
    assert is_convex_quad(r1)


def test_is_convex_quad():
    """Verify is_convex_quad identifies valid and invalid quads."""
    valid_cw = [[10.0, 10.0], [50.0, 10.0], [50.0, 50.0], [10.0, 50.0]]
    assert is_convex_quad(valid_cw) is True

    # CCW is False
    ccw = [[10.0, 10.0], [10.0, 50.0], [50.0, 50.0], [50.0, 10.0]]
    assert is_convex_quad(ccw) is False

    # Collinear points
    collinear = [[10.0, 10.0], [20.0, 10.0], [30.0, 10.0], [10.0, 50.0]]
    assert is_convex_quad(collinear) is False

    # Self-intersecting (bowtie)
    bowtie = [[10.0, 10.0], [50.0, 50.0], [50.0, 10.0], [10.0, 50.0]]
    assert is_convex_quad(bowtie) is False
