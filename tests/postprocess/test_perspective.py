"""Tests for 4-point perspective correction module."""
from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
from PIL import Image

from server_reference.postprocess.perspective_transform import (
    MAX_OUTPUT_SIDE,
    GeometryResult,
    apply_homography_to_points,
    perspective_warp,
)


def _create_gradient_image(width: int = 100, height: int = 80) -> Image.Image:
    """Create a smooth synthetic RGB gradient image."""
    x = np.linspace(0, 255, width, dtype=np.float32)
    y = np.linspace(0, 255, height, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    r = xx.astype(np.uint8)
    g = yy.astype(np.uint8)
    b = ((xx + yy) / 2.0).astype(np.uint8)
    arr = np.stack([r, g, b], axis=-1)
    return Image.fromarray(arr, mode="RGB")


def test_perspective_identity_warp():
    """Identity: 4 corners of WxH image with output_size=(W,H) preserves image and alpha."""
    w, h = 100, 80
    img = _create_gradient_image(w, h)
    original_arr = np.array(img, dtype=np.float32)

    # Smooth alpha in [0, 1]
    alpha = np.linspace(0.0, 1.0, w * h, dtype=np.float32).reshape(h, w)

    source_corners = [[0.0, 0.0], [float(w - 1), 0.0], [float(w - 1), float(h - 1)], [0.0, float(h - 1)]]

    result = perspective_warp(img, alpha, source_corners, output_size=(w, h), interpolation="linear")

    assert isinstance(result, GeometryResult)
    assert result.rgb.size == (w, h)
    assert result.alpha.shape == (h, w)
    assert result.rgba.size == (w, h)

    warped_arr = np.array(result.rgb, dtype=np.float32)
    mean_abs_diff = float(np.mean(np.abs(original_arr - warped_arr)))
    assert mean_abs_diff < 1.0

    np.testing.assert_allclose(result.alpha, alpha, atol=1e-2)


def test_four_source_corners_map_to_destination_corners():
    """Four source corners map to the four destination corners via apply_homography_to_points."""
    w, h = 120, 100
    img = Image.new("RGB", (w, h), color=(100, 150, 200))
    mask = np.ones((h, w), dtype=bool)

    src = [[15.0, 20.0], [95.0, 10.0], [105.0, 85.0], [10.0, 90.0]]
    out_w, out_h = 70, 60

    result = perspective_warp(img, mask, src, output_size=(out_w, out_h))

    H = result.metadata["homography"]
    mapped = apply_homography_to_points(H, src)

    expected = np.array(
        [[0.0, 0.0], [float(out_w - 1), 0.0], [float(out_w - 1), float(out_h - 1)], [0.0, float(out_h - 1)]],
        dtype=np.float64,
    )
    np.testing.assert_allclose(mapped, expected, atol=1e-3)


def test_apply_homography_to_points_single_point_and_validation():
    """apply_homography_to_points handles single points and validates input shapes."""
    H = np.eye(3, dtype=np.float64)
    # Scale x by 2, y by 3
    H[0, 0] = 2.0
    H[1, 1] = 3.0

    single = apply_homography_to_points(H, [10.0, 20.0])
    assert single.shape == (2,)
    np.testing.assert_allclose(single, [20.0, 60.0])

    multi = apply_homography_to_points(H, [[10.0, 20.0], [5.0, 15.0]])
    assert multi.shape == (2, 2)
    np.testing.assert_allclose(multi, [[20.0, 60.0], [10.0, 45.0]])

    # Invalid H
    with pytest.raises(ValueError, match="Homography matrix H must have shape \\(3, 3\\)"):
        apply_homography_to_points(np.eye(2), [10.0, 20.0])

    # Invalid points shape
    with pytest.raises(ValueError, match="points must have shape"):
        apply_homography_to_points(H, [1.0, 2.0, 3.0])


def test_synthetic_tilted_quad_color_and_outside_alpha():
    """Synthetic tilted quad warps back with correct color and 0 alpha outside."""
    canvas_w, canvas_h = 200, 200
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    # Draw solid blue quad
    quad_corners = np.array([[40, 30], [160, 50], [140, 170], [30, 150]], dtype=np.int32)
    target_color = (0, 100, 255)
    cv2.fillPoly(canvas, [quad_corners], target_color)

    # Create binary mask for the quad
    mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    cv2.fillPoly(mask, [quad_corners], 255)

    img = Image.fromarray(canvas, mode="RGB")

    # Warp the quad directly
    result = perspective_warp(img, mask, quad_corners.tolist(), output_size=(100, 100))

    out_arr = np.array(result.rgb)
    # The interior should be mostly the target color
    center_patch = out_arr[20:80, 20:80]
    mean_color = center_patch.mean(axis=(0, 1))
    np.testing.assert_allclose(mean_color, target_color, atol=2.0)
    assert np.all(result.alpha[20:80, 20:80] > 0.95)

    # Warp an enclosing region to verify that outside the quad, alpha == 0
    enclosing_quad = [[10.0, 10.0], [190.0, 10.0], [190.0, 190.0], [10.0, 190.0]]
    result_enclosing = perspective_warp(img, mask, enclosing_quad, output_size=(120, 120))

    # Corner (0,0) in enclosing quad corresponds to (10, 10) on canvas, well outside the quad
    assert result_enclosing.alpha[0, 0] == 0.0
    assert result_enclosing.alpha[0, 119] == 0.0
    assert result_enclosing.alpha[119, 0] == 0.0
    assert result_enclosing.alpha[119, 119] == 0.0


def test_rgb_and_alpha_share_mapping():
    """Marker pixel placed at same spot in RGB and alpha lands at same output coordinate."""
    w, h = 100, 100
    img_arr = np.zeros((h, w, 3), dtype=np.uint8)
    marker_x, marker_y = 45, 35
    img_arr[marker_y, marker_x] = [255, 255, 255]
    img = Image.fromarray(img_arr, mode="RGB")

    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[marker_y, marker_x] = 1.0

    src = [[10.0, 15.0], [85.0, 10.0], [90.0, 85.0], [15.0, 90.0]]
    result = perspective_warp(img, alpha, src, output_size=(70, 70))

    warped_rgb_arr = np.array(result.rgb)
    rgb_peak = np.unravel_index(np.argmax(warped_rgb_arr.sum(axis=-1)), (70, 70))
    alpha_peak = np.unravel_index(np.argmax(result.alpha), (70, 70))

    assert rgb_peak == alpha_peak


def test_binary_mask_path():
    """Binary mask path returns bool mask with only {False, True} and smooth alpha."""
    w, h = 60, 60
    img = Image.new("RGB", (w, h), color=(50, 50, 50))

    # Test bool array
    mask_bool = np.zeros((h, w), dtype=bool)
    mask_bool[10:50, 10:50] = True

    src = [[5.0, 5.0], [55.0, 5.0], [55.0, 55.0], [5.0, 55.0]]
    res_bool = perspective_warp(img, mask_bool, src, output_size=(50, 50))

    assert res_bool.mask is not None
    assert res_bool.mask.dtype == bool
    assert set(np.unique(res_bool.mask)).issubset({False, True})
    assert res_bool.alpha.dtype == np.float32
    assert (res_bool.alpha >= 0.0).all() and (res_bool.alpha <= 1.0).all()

    # Test uint8 with {0, 255}
    mask_u8_255 = mask_bool.astype(np.uint8) * 255
    res_u8_255 = perspective_warp(img, mask_u8_255, src, output_size=(50, 50))
    assert res_u8_255.mask is not None
    assert res_u8_255.mask.dtype == bool
    assert set(np.unique(res_u8_255.mask)).issubset({False, True})

    # Test uint8 with {0, 1}
    mask_u8_1 = mask_bool.astype(np.uint8)
    res_u8_1 = perspective_warp(img, mask_u8_1, src, output_size=(50, 50))
    assert res_u8_1.mask is not None
    assert res_u8_1.mask.dtype == bool
    assert set(np.unique(res_u8_1.mask)).issubset({False, True})


def test_continuous_alpha_path_and_override():
    """Continuous alpha path returns mask=None, and mask_is_binary override works."""
    w, h = 60, 60
    img = Image.new("RGB", (w, h), color=(100, 100, 100))
    src = [[5.0, 5.0], [55.0, 5.0], [55.0, 55.0], [5.0, 55.0]]

    # Float alpha in [0, 1]
    alpha_float = np.linspace(0.0, 1.0, w * h, dtype=np.float32).reshape(h, w)
    res_float = perspective_warp(img, alpha_float, src, output_size=(40, 40))
    assert res_float.mask is None
    assert res_float.alpha.dtype == np.float32

    # uint8 non-binary
    alpha_u8_non_binary = (alpha_float * 255.0).astype(np.uint8)
    res_u8 = perspective_warp(img, alpha_u8_non_binary, src, output_size=(40, 40))
    assert res_u8.mask is None
    assert res_u8.alpha.dtype == np.float32

    # Override: force binary on float
    res_forced_binary = perspective_warp(img, alpha_float, src, output_size=(40, 40), mask_is_binary=True)
    assert res_forced_binary.mask is not None
    assert res_forced_binary.mask.dtype == bool

    # Override: force continuous on uint8 binary
    mask_binary = (alpha_float > 0.5).astype(np.uint8) * 255
    res_forced_continuous = perspective_warp(img, mask_binary, src, output_size=(40, 40), mask_is_binary=False)
    assert res_forced_continuous.mask is None


def test_rgba_input_alpha_multiplied():
    """RGBA input image alpha channel is multiplied into warped alpha."""
    w, h = 60, 60
    # Left half opaque, right half transparent
    rgba_arr = np.full((h, w, 4), 255, dtype=np.uint8)
    rgba_arr[:, w // 2 :, 3] = 0
    rgba_img = Image.fromarray(rgba_arr, mode="RGBA")

    # Binary mask everywhere True
    mask = np.ones((h, w), dtype=bool)
    corners = [[0.0, 0.0], [float(w - 1), 0.0], [float(w - 1), float(h - 1)], [0.0, float(h - 1)]]

    result = perspective_warp(rgba_img, mask, corners, output_size=(w, h))

    # Left half should have alpha ~1.0, right half alpha == 0.0
    assert np.all(result.alpha[:, : w // 2 - 2] > 0.99)
    assert np.all(result.alpha[:, w // 2 + 2 :] == 0.0)

    # RGBA image mode check
    assert result.rgb.mode == "RGB"
    assert result.rgba.mode == "RGBA"


def test_derived_output_size():
    """Derived output size matches max edge lengths when output_size=None."""
    w, h = 100, 100
    img = Image.new("RGB", (w, h), color=(0, 0, 0))
    mask = np.ones((h, w), dtype=bool)

    # Quad with top=60, bottom=80, left=40, right=50
    pts = [[10.0, 20.0], [70.0, 20.0], [90.0, 70.0], [10.0, 60.0]]
    # top: (70-10)=60, bottom: (90-10, 70-60)=sqrt(80^2 + 10^2) = sqrt(6500) ≈ 80.62
    # left: (0, 40)=40, right: (90-70, 70-20)=sqrt(20^2 + 50^2) = sqrt(2900) ≈ 53.85
    expected_w = int(round(np.hypot(80.0, 10.0)))
    expected_h = int(round(np.hypot(20.0, 50.0)))

    result = perspective_warp(img, mask, pts, output_size=None)
    assert result.rgb.size == (expected_w, expected_h)
    assert result.metadata["output_size"] == [expected_w, expected_h]


def test_interpolation_modes():
    """linear and cubic interpolation behave properly; cubic clamps to [0, 255]."""
    w, h = 80, 80
    img = _create_gradient_image(w, h)
    mask = np.ones((h, w), dtype=bool)
    corners = [[0.0, 0.0], [float(w - 1), 0.0], [float(w - 1), float(h - 1)], [0.0, float(h - 1)]]

    res_linear = perspective_warp(img, mask, corners, output_size=(w, h), interpolation="linear")
    assert res_linear.metadata["interpolation"] == "linear"

    res_cubic = perspective_warp(img, mask, corners, output_size=(w, h), interpolation="cubic")
    assert res_cubic.metadata["interpolation"] == "cubic"
    cubic_arr = np.array(res_cubic.rgb)
    assert cubic_arr.min() >= 0 and cubic_arr.max() <= 255
    assert res_cubic.alpha.min() >= 0.0 and res_cubic.alpha.max() <= 1.0


def test_validation_errors():
    """All required validation failure modes raise descriptive ValueError."""
    w, h = 100, 100
    img = Image.new("RGB", (w, h), color=(0, 0, 0))
    mask = np.ones((h, w), dtype=bool)

    # 1. Exactly 3 points
    with pytest.raises(ValueError, match="exactly 4 points"):
        perspective_warp(img, mask, [[0, 0], [10, 0], [10, 10]])

    # 2. Out-of-bounds
    with pytest.raises(ValueError, match="outside image bounds"):
        perspective_warp(img, mask, [[-10, 0], [50, 0], [50, 50], [0, 50]])

    # 3. Wrong order (counter-clockwise)
    with pytest.raises(ValueError, match="counter-clockwise"):
        perspective_warp(img, mask, [[0, 0], [0, 50], [50, 50], [50, 0]])

    # 4. Degenerate (collinear)
    with pytest.raises(ValueError, match="collinear"):
        perspective_warp(img, mask, [[0, 0], [25, 0], [50, 0], [50, 50]])

    # 5. Size mismatch
    with pytest.raises(ValueError, match="does not match image dimensions"):
        bad_mask = np.ones((50, 50), dtype=bool)
        perspective_warp(img, bad_mask, [[0, 0], [50, 0], [50, 50], [0, 50]])

    # 6. Bad interpolation
    with pytest.raises(ValueError, match="Unsupported interpolation"):
        perspective_warp(img, mask, [[0, 0], [50, 0], [50, 50], [0, 50]], interpolation="nearest")

    # 7. Output too big
    with pytest.raises(ValueError, match="exceeds MAX_OUTPUT_SIDE"):
        perspective_warp(
            img,
            mask,
            [[0, 0], [50, 0], [50, 50], [0, 50]],
            output_size=(MAX_OUTPUT_SIDE + 1, 100),
        )

    # 8. Non-finite coordinates
    with pytest.raises(ValueError, match="finite numerical values"):
        perspective_warp(img, mask, [[0, 0], [float("nan"), 0], [50, 50], [0, 50]])


def test_metadata_json_serializable():
    """Metadata dictionary is fully JSON-serializable and matches required schema."""
    w, h = 100, 80
    img = Image.new("RGB", (w, h), color=(10, 20, 30))
    mask = np.ones((h, w), dtype=bool)
    src = [[10.0, 10.0], [80.0, 15.0], [85.0, 70.0], [15.0, 65.0]]

    result = perspective_warp(img, mask, src, output_size=(60, 50))

    serialized = json.dumps(result.metadata)
    deserialized = json.loads(serialized)

    assert deserialized["mode"] == "perspective"
    assert deserialized["output_size"] == [60, 50]
    assert deserialized["input_size"] == [w, h]
    assert deserialized["interpolation"] == "linear"
    assert len(deserialized["homography"]) == 3
    assert len(deserialized["homography"][0]) == 3
    assert len(deserialized["source_points"]) == 4
    assert len(deserialized["target_points"]) == 4
