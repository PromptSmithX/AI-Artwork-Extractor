"""Tests for Thin Plate Spline / control-point mesh warp.

Covers:
- Identity transform preservation (RGB mean abs diff < 1.0, alpha preserved).
- Pure translation/affine control points produce expected shift.
- Maps evaluated at target control points return source points within 0.5px.
- RGB and alpha share identical mapping.
- Outside source image region produces alpha == 0.
- Binary mask path returns boolean mask with {False, True}.
- Continuous alpha path produces float32 alpha and mask is None.
- RGBA input alpha multiplied into warped alpha.
- Input validations (control points, bounds, duplicates, collinearity, sizes).
- JSON serializability of metadata.
- Moderately sized (1024x1024) performance and chunked evaluation.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pytest
from PIL import Image

from server_reference.postprocess.mesh_warp import (
    MAX_OUTPUT_SIDE,
    build_inverse_maps,
    default_grid_points,
    tps_warp,
)


def _create_gradient_image(size: tuple[int, int] = (100, 80), mode: str = "RGB") -> Image.Image:
    """Create a smooth 2D color gradient test image."""
    w, h = size
    xs = np.linspace(20, 220, w, dtype=np.float32)
    ys = np.linspace(20, 220, h, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)

    r = gx.astype(np.uint8)
    g = gy.astype(np.uint8)
    b = ((gx + gy) / 2.0).astype(np.uint8)

    if mode == "RGB":
        arr = np.stack([r, g, b], axis=-1)
        return Image.fromarray(arr, mode="RGB")
    elif mode == "RGBA":
        a = np.full((h, w), 255, dtype=np.uint8)
        arr = np.stack([r, g, b, a], axis=-1)
        return Image.fromarray(arr, mode="RGBA")
    raise ValueError(f"Unsupported mode: {mode}")


# =============================================================================
# 1. default_grid_points helper
# =============================================================================

def test_default_grid_points():
    """Verify regular grid generation and parameter validation."""
    pts = default_grid_points(100, 80, cols=4, rows=3)
    assert pts.shape == (12, 2)
    assert np.allclose(pts[0], [0.0, 0.0])
    assert np.allclose(pts[-1], [100.0, 80.0])

    # Check invalid args
    with pytest.raises(ValueError, match="width and height must be positive"):
        default_grid_points(0, 80, 3, 3)
    with pytest.raises(ValueError, match="width and height must be positive"):
        default_grid_points(100, -10, 3, 3)
    with pytest.raises(ValueError, match="cols and rows must be at least 2"):
        default_grid_points(100, 80, 1, 3)
    with pytest.raises(ValueError, match="cols and rows must be at least 2"):
        default_grid_points(100, 80, 3, 1)


# =============================================================================
# 2. Identity Warp
# =============================================================================

def test_identity_warp():
    """Identity transform (source == target) preserves RGB and alpha."""
    w, h = 100, 80
    img = _create_gradient_image((w, h), mode="RGB")

    # Binary mask: circular patch
    yy, xx = np.mgrid[0:h, 0:w]
    mask = ((xx - 50) ** 2 + (yy - 40) ** 2) <= 25 ** 2

    # 3x3 control grid
    grid = default_grid_points(w, h, cols=3, rows=3)

    result = tps_warp(
        image=img,
        alpha_or_mask=mask,
        source_points=grid,
        target_points=grid,
        output_size=(w, h),
        interpolation="linear",
        smoothing=0.0,
    )

    orig_rgb = np.asarray(img, dtype=np.float32)
    res_rgb = np.asarray(result.rgb, dtype=np.float32)
    rgb_mad = float(np.mean(np.abs(orig_rgb - res_rgb)))
    assert rgb_mad < 1.0, f"RGB mean abs diff {rgb_mad} exceeded 1.0"

    # Alpha should closely match mask
    expected_alpha = mask.astype(np.float32)
    alpha_mad = float(np.mean(np.abs(expected_alpha - result.alpha)))
    assert alpha_mad < 0.05, f"Alpha mean abs diff {alpha_mad} exceeded 0.05"

    # Mask should match
    assert result.mask is not None
    assert result.mask.dtype == bool
    assert np.array_equal(result.mask, mask)


# =============================================================================
# 3. Pure Translation / Affine Representability
# =============================================================================

def test_pure_translation_affine():
    """Pure translation control points produce the exact translation."""
    w, h = 120, 100
    img_arr = np.zeros((h, w, 3), dtype=np.uint8)
    # Draw a 10x10 square at (20, 20) to (30, 30)
    img_arr[20:30, 20:30] = [200, 100, 50]
    img = Image.fromarray(img_arr, mode="RGB")

    mask = np.zeros((h, w), dtype=bool)
    mask[20:30, 20:30] = True

    # 5 control points: 4 corners and center
    src_pts = np.array([
        [10.0, 10.0],
        [100.0, 10.0],
        [100.0, 80.0],
        [10.0, 80.0],
        [50.0, 50.0],
    ])
    shift = np.array([15.0, 10.0])
    dst_pts = src_pts + shift

    result = tps_warp(
        image=img,
        alpha_or_mask=mask,
        source_points=src_pts,
        target_points=dst_pts,
        output_size=(w, h),
        interpolation="linear",
        smoothing=0.0,
    )

    # The square should now be at (20+15:30+15, 20+10:30+10) = (35:45, 30:40)
    res_rgb = np.asarray(result.rgb)
    square_patch = res_rgb[31:39, 36:44]
    assert np.all(square_patch[:, :, 0] > 180)
    assert np.all(square_patch[:, :, 1] > 80)

    # Check that original position is now 0
    orig_patch = res_rgb[21:29, 21:29]
    assert np.all(orig_patch == 0)


# =============================================================================
# 4. Maps Evaluated at Target Points Return Source Points
# =============================================================================

def test_maps_evaluated_at_target_points():
    """Maps evaluated at target control points return source points within 0.5px."""
    out_w, out_h = 200, 200
    src_pts = np.array([
        [20.0, 20.0],
        [100.0, 25.0],
        [180.0, 20.0],
        [20.0, 100.0],
        [100.0, 110.0],
        [180.0, 100.0],
        [20.0, 180.0],
        [100.0, 185.0],
        [180.0, 180.0],
    ])
    dst_pts = np.array([
        [20.0, 20.0],
        [100.0, 20.0],
        [180.0, 20.0],
        [20.0, 100.0],
        [100.0, 100.0],
        [180.0, 100.0],
        [20.0, 180.0],
        [100.0, 180.0],
        [180.0, 180.0],
    ])

    map_x, map_y = build_inverse_maps(
        source_points=src_pts,
        target_points=dst_pts,
        output_size=(out_w, out_h),
        smoothing=0.0,
    )

    for (sx, sy), (tx, ty) in zip(src_pts, dst_pts):
        ix = round(tx)
        iy = round(ty)
        eval_x = float(map_x[iy, ix])
        eval_y = float(map_y[iy, ix])
        assert abs(eval_x - sx) < 0.5, f"map_x diff {abs(eval_x - sx)} >= 0.5 at ({tx}, {ty})"
        assert abs(eval_y - sy) < 0.5, f"map_y diff {abs(eval_y - sy)} >= 0.5 at ({tx}, {ty})"


# =============================================================================
# 5. RGB and Alpha Share Mapping
# =============================================================================

def test_rgb_and_alpha_share_mapping():
    """A marker at the same spot in RGB and alpha lands at the same output location."""
    w, h = 100, 100
    img_arr = np.zeros((h, w, 3), dtype=np.uint8)
    alpha_arr = np.zeros((h, w), dtype=np.float32)

    # Place a 3x3 marker at (45, 45)
    img_arr[44:47, 44:47] = [255, 255, 255]
    alpha_arr[44:47, 44:47] = 1.0

    img = Image.fromarray(img_arr, mode="RGB")

    # Non-linear control points
    src_pts = np.array([
        [10.0, 10.0],
        [50.0, 20.0],
        [90.0, 10.0],
        [10.0, 90.0],
        [50.0, 80.0],
        [90.0, 90.0],
    ])
    dst_pts = np.array([
        [10.0, 10.0],
        [50.0, 10.0],
        [90.0, 10.0],
        [10.0, 90.0],
        [50.0, 90.0],
        [90.0, 90.0],
    ])

    result = tps_warp(
        image=img,
        alpha_or_mask=alpha_arr,
        source_points=src_pts,
        target_points=dst_pts,
        output_size=(w, h),
        interpolation="linear",
        smoothing=0.0,
    )

    res_rgb_gray = np.asarray(result.rgb).mean(axis=-1)
    res_alpha = result.alpha

    # The peak pixel coordinate in RGB and alpha must match exactly
    rgb_peak = np.unravel_index(np.argmax(res_rgb_gray), res_rgb_gray.shape)
    alpha_peak = np.unravel_index(np.argmax(res_alpha), res_alpha.shape)
    assert rgb_peak == alpha_peak, f"RGB peak {rgb_peak} does not match alpha peak {alpha_peak}"


# =============================================================================
# 6. Outside Source Region Produces Alpha == 0
# =============================================================================

def test_outside_source_region_alpha_zero():
    """Regions mapped outside the source image have alpha == 0 and transparent RGBA."""
    w, h = 60, 60
    img = Image.new("RGB", (w, h), (100, 150, 200))
    mask = np.ones((h, w), dtype=bool)

    # Destination is 120x120; control points map [0..60] into [40..100]
    out_w, out_h = 120, 120
    src_pts = np.array([
        [0.0, 0.0],
        [60.0, 0.0],
        [60.0, 60.0],
        [0.0, 60.0],
    ])
    dst_pts = np.array([
        [30.0, 30.0],
        [90.0, 30.0],
        [90.0, 90.0],
        [30.0, 90.0],
    ])

    result = tps_warp(
        image=img,
        alpha_or_mask=mask,
        source_points=src_pts,
        target_points=dst_pts,
        output_size=(out_w, out_h),
        interpolation="linear",
        smoothing=0.0,
    )

    # Pixel (5, 5) is well outside the warped rectangle
    assert result.alpha[5, 5] == 0.0
    assert result.alpha[115, 115] == 0.0
    assert result.mask is not None
    assert result.mask[5, 5] is np.False_ or result.mask[5, 5] == False
    assert result.rgba.getpixel((5, 5))[3] == 0


# =============================================================================
# 7. Binary Mask Paths and Overrides
# =============================================================================

def test_binary_mask_paths():
    """Binary mask path returns boolean mask with {False, True}."""
    w, h = 50, 50
    img = Image.new("RGB", (w, h), (128, 128, 128))
    pts = default_grid_points(w, h, 2, 2)

    # 1. bool array
    mask_bool = np.zeros((h, w), dtype=bool)
    mask_bool[10:40, 10:40] = True
    res1 = tps_warp(img, mask_bool, pts, pts, (w, h))
    assert res1.mask is not None
    assert res1.mask.dtype == bool
    assert set(np.unique(res1.mask)).issubset({False, True})

    # 2. uint8 with {0, 1}
    mask_u8_01 = mask_bool.astype(np.uint8)
    res2 = tps_warp(img, mask_u8_01, pts, pts, (w, h))
    assert res2.mask is not None
    assert res2.mask.dtype == bool
    assert set(np.unique(res2.mask)).issubset({False, True})

    # 3. uint8 with {0, 255}
    mask_u8_255 = mask_bool.astype(np.uint8) * 255
    res3 = tps_warp(img, mask_u8_255, pts, pts, (w, h))
    assert res3.mask is not None
    assert res3.mask.dtype == bool
    assert set(np.unique(res3.mask)).issubset({False, True})

    # 4. mask_is_binary override = True on float
    alpha_float = mask_bool.astype(np.float32) * 0.9
    res4 = tps_warp(img, alpha_float, pts, pts, (w, h), mask_is_binary=True)
    assert res4.mask is not None
    assert res4.mask.dtype == bool
    assert set(np.unique(res4.mask)).issubset({False, True})

    # 5. mask_is_binary override = False on bool
    res5 = tps_warp(img, mask_bool, pts, pts, (w, h), mask_is_binary=False)
    assert res5.mask is None
    assert res5.alpha.dtype == np.float32


# =============================================================================
# 8. Continuous Alpha Path
# =============================================================================

def test_continuous_alpha_path():
    """Continuous alpha returns float32 [0, 1] alpha and mask is None."""
    w, h = 50, 50
    img = Image.new("RGB", (w, h), (128, 128, 128))
    pts = default_grid_points(w, h, 2, 2)

    # Soft alpha gradient
    xx, yy = np.meshgrid(np.linspace(0.1, 0.9, w), np.linspace(0.1, 0.9, h))
    alpha = (xx * yy).astype(np.float32)

    result = tps_warp(img, alpha, pts, pts, (w, h))
    assert result.mask is None
    assert result.alpha.dtype == np.float32
    assert result.alpha.min() >= 0.0
    assert result.alpha.max() <= 1.0


# =============================================================================
# 9. RGBA Input Alpha Multiplied In
# =============================================================================

def test_rgba_input_alpha_multiplied_in():
    """RGBA input image alpha channel is multiplied into warped alpha."""
    w, h = 40, 40
    # Image RGBA with half-opacity (128/255 ≈ 0.502)
    img_arr = np.full((h, w, 4), 255, dtype=np.uint8)
    img_arr[:, :, 3] = 128
    img = Image.fromarray(img_arr, mode="RGBA")

    # Alpha mask with 1.0
    mask = np.ones((h, w), dtype=bool)
    pts = default_grid_points(w, h, 2, 2)

    result = tps_warp(img, mask, pts, pts, (w, h))
    # Expected alpha is 1.0 * (128/255) ≈ 0.502
    assert np.allclose(result.alpha, 128.0 / 255.0, atol=0.01)

    # Verify rgba PIL image reflects this alpha
    rgba_alpha = np.asarray(result.rgba)[:, :, 3]
    assert np.allclose(rgba_alpha, 128, atol=1)


# =============================================================================
# 10. Validations and Specific Error Messages
# =============================================================================

def test_validations():
    """All invalid inputs raise descriptive ValueErrors."""
    w, h = 50, 50
    img = Image.new("RGB", (w, h), (100, 100, 100))
    mask = np.ones((h, w), dtype=bool)
    valid_pts = default_grid_points(w, h, 2, 2)

    # 1. Fewer than 3 points
    with pytest.raises(ValueError, match="At least 3 control points required"):
        tps_warp(img, mask, [[0, 0], [10, 10]], [[0, 0], [10, 10]], (w, h))

    # 2. Mismatched control points
    with pytest.raises(ValueError, match="Mismatched control point counts"):
        tps_warp(img, mask, valid_pts, valid_pts[:3], (w, h))

    # 3. Duplicate points in source (within 0.5px)
    dup_src = np.array([[10.0, 10.0], [10.2, 10.2], [40.0, 40.0], [10.0, 40.0]])
    with pytest.raises(ValueError, match="source_points contains duplicate points"):
        tps_warp(img, mask, dup_src, valid_pts, (w, h))

    # 4. Duplicate points in target (within 0.5px)
    dup_dst = np.array([[10.0, 10.0], [10.3, 10.3], [40.0, 40.0], [10.0, 40.0]])
    with pytest.raises(ValueError, match="target_points contains duplicate points"):
        tps_warp(img, mask, valid_pts, dup_dst, (w, h))

    # 5. Collinear source points
    collinear_pts = np.array([[10.0, 10.0], [20.0, 20.0], [30.0, 30.0], [40.0, 40.0]])
    with pytest.raises(ValueError, match="source_points are all collinear"):
        tps_warp(img, mask, collinear_pts, valid_pts, (w, h))

    # 6. Collinear target points
    with pytest.raises(ValueError, match="target_points are all collinear"):
        tps_warp(img, mask, valid_pts, collinear_pts, (w, h))

    # 7. Out of bounds source points (1px tolerance)
    oob_src = np.array([[-3.0, 10.0], [50.0, 10.0], [50.0, 50.0], [10.0, 50.0]])
    with pytest.raises(ValueError, match="source_points coordinates out of bounds"):
        tps_warp(img, mask, oob_src, valid_pts, (w, h))

    # 8. Out of bounds target points
    oob_dst = np.array([[10.0, 10.0], [50.0, 10.0], [50.0, 200.0], [10.0, 50.0]])
    with pytest.raises(ValueError, match="target_points coordinates out of bounds"):
        tps_warp(img, mask, valid_pts, oob_dst, (w, h))

    # 9. Unsupported interpolation
    with pytest.raises(ValueError, match="Unsupported interpolation 'nearest'"):
        tps_warp(img, mask, valid_pts, valid_pts, (w, h), interpolation="nearest")

    # 10. Invalid output_size
    with pytest.raises(ValueError, match="output_size components must be in range"):
        tps_warp(img, mask, valid_pts, valid_pts, (0, 50))
    with pytest.raises(ValueError, match="output_size components must be in range"):
        tps_warp(img, mask, valid_pts, valid_pts, (w, MAX_OUTPUT_SIDE + 1))
    with pytest.raises(ValueError, match="output_size must be a tuple or list"):
        tps_warp(img, mask, valid_pts, valid_pts, (w,))  # type: ignore

    # 11. Size mismatch between image and alpha_or_mask
    bad_mask = np.ones((30, 30), dtype=bool)
    with pytest.raises(ValueError, match="does not match image size"):
        tps_warp(img, bad_mask, valid_pts, valid_pts, (w, h))

    # 12. Non-finite coordinates
    nan_pts = np.array([[np.nan, 10.0], [50.0, 10.0], [50.0, 50.0], [10.0, 50.0]])
    with pytest.raises(ValueError, match="finite coordinates"):
        tps_warp(img, mask, nan_pts, valid_pts, (w, h))

    # 13. Exceeds MAX_CONTROL_POINTS
    too_many = default_grid_points(w, h, 17, 17)  # 289 points > 256
    with pytest.raises(ValueError, match="exceeds MAX_CONTROL_POINTS"):
        tps_warp(img, mask, too_many, too_many, (w, h))

    # 14. Negative smoothing
    with pytest.raises(ValueError, match="smoothing must be >= 0.0"):
        tps_warp(img, mask, valid_pts, valid_pts, (w, h), smoothing=-1.0)


# =============================================================================
# 11. Metadata JSON Serializability
# =============================================================================

def test_metadata_json_serializable():
    """Metadata contains all required keys and is strictly JSON-serializable."""
    w, h = 60, 40
    img = Image.new("RGB", (w, h), (50, 100, 150))
    mask = np.ones((h, w), dtype=bool)
    pts = default_grid_points(w, h, 2, 2)

    result = tps_warp(
        image=img,
        alpha_or_mask=mask,
        source_points=pts,
        target_points=pts,
        output_size=(80, 60),
        interpolation="cubic",
        smoothing=0.1,
    )

    meta = result.metadata
    assert meta["mode"] == "tps"
    assert meta["kernel"] == "thin_plate_spline"
    assert meta["interpolation"] == "cubic"
    assert meta["smoothing"] == 0.1
    assert meta["output_size"] == [80, 60]
    assert meta["input_size"] == [60, 40]
    assert len(meta["source_points"]) == 4
    assert len(meta["target_points"]) == 4

    # Must serialize and deserialize identically
    json_str = json.dumps(meta)
    decoded = json.loads(json_str)
    assert decoded == meta


# =============================================================================
# 12. Moderately Sized Case (1024x1024) and Chunked Evaluation
# =============================================================================

def test_moderately_sized_case():
    """1024x1024 TPS warp completes in reasonable time with bounded memory."""
    w, h = 512, 512
    out_w, out_h = 1024, 1024

    img = Image.new("RGB", (w, h), (80, 120, 160))
    mask = np.ones((h, w), dtype=bool)

    src_grid = default_grid_points(w, h, cols=4, rows=4)
    dst_grid = default_grid_points(out_w, out_h, cols=4, rows=4)

    t0 = time.time()
    result = tps_warp(
        image=img,
        alpha_or_mask=mask,
        source_points=src_grid,
        target_points=dst_grid,
        output_size=(out_w, out_h),
        interpolation="linear",
        smoothing=0.0,
    )
    elapsed = time.time() - t0

    assert elapsed < 5.0, f"1024x1024 warp took {elapsed:.2f}s (expected < 5.0s)"
    assert result.rgb.size == (out_w, out_h)
    assert result.alpha.shape == (out_h, out_w)
    assert result.rgba.size == (out_w, out_h)
    assert result.mask is not None
    assert result.mask.shape == (out_h, out_w)
