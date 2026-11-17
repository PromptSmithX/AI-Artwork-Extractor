"""Unit tests for trimap generator.

Per implementation brief §3.4 and §11.
Tests verify:
- Output values are strictly in {0, 128, 255}
- Sure-FG is a subset of mask
- BG is strictly outside dilated mask
- Unknown band is between sure-FG and dilated boundary
- Empty mask raises EmptyMaskError
- One-pixel and tiny masks do not crash
- Erosion-empty fallback warns and yields non-empty FG
- Multiple connected components are preserved
- Border-touch warning triggers when dilation touches image edge
- Invalid kernel (even / zero / negative) raises ValueError
- compute_padded_crop_box bounds and clipping
"""
import numpy as np
import pytest

from server_reference.postprocess.trimap_generator import (
    MIN_MATTING_PIXELS,
    EmptyMaskError,
    compute_padded_crop_box,
    generate_trimap,
    is_too_small_for_matting,
)


def test_trimap_values_subset():
    """Trimap output must only contain values in {0, 128, 255}."""
    mask = np.zeros((60, 60), dtype=np.uint8)
    mask[20:40, 20:40] = 255

    res = generate_trimap(mask, erode_kernel_px=3, dilate_kernel_px=5)
    unique_vals = set(np.unique(res.trimap))
    assert unique_vals.issubset({0, 128, 255})
    assert res.trimap.dtype == np.uint8


def test_trimap_regions_containment():
    """Sure-FG must be subset of mask, BG outside dilation, unknown between."""
    mask = np.zeros((80, 80), dtype=bool)
    mask[30:50, 30:50] = True

    res = generate_trimap(
        mask,
        erode_kernel_px=3,
        dilate_kernel_px=5,
        erode_iterations=1,
        dilate_iterations=1,
    )
    trimap = res.trimap

    sure_fg = trimap == 255
    unknown = trimap == 128
    sure_bg = trimap == 0

    # Sure FG is strictly inside the original mask
    assert np.all(mask[sure_fg])
    assert np.count_nonzero(sure_fg) > 0

    # BG is strictly outside the original mask
    assert not np.any(mask[sure_bg])

    # Unknown region surrounds sure FG
    assert np.count_nonzero(unknown) > 0
    assert not np.any(sure_fg & unknown)
    assert not np.any(sure_fg & sure_bg)
    assert not np.any(unknown & sure_bg)


def test_empty_mask_raises():
    """Empty mask must raise EmptyMaskError."""
    empty_mask = np.zeros((50, 50), dtype=np.uint8)
    with pytest.raises(EmptyMaskError):
        generate_trimap(empty_mask)

    bool_empty = np.zeros((30, 30), dtype=bool)
    with pytest.raises(EmptyMaskError):
        generate_trimap(bool_empty)


def test_one_pixel_mask_does_not_crash():
    """One-pixel mask must not crash and fallback to non-empty sure-FG with a warning."""
    mask = np.zeros((50, 50), dtype=np.uint8)
    mask[25, 25] = 255

    res = generate_trimap(mask, erode_kernel_px=3, dilate_kernel_px=5)
    assert res.trimap.shape == (50, 50)
    assert np.count_nonzero(res.trimap == 255) == 1
    assert set(np.unique(res.trimap)).issubset({0, 128, 255})
    assert len(res.warnings) >= 1
    assert any("Erosion emptied sure foreground" in w for w in res.warnings)


def test_tiny_mask_helper_and_generation():
    """is_too_small_for_matting helper works and tiny mask generates valid trimap."""
    assert MIN_MATTING_PIXELS == 16
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[15:18, 15:18] = 255  # 9 pixels < MIN_MATTING_PIXELS (16)

    assert is_too_small_for_matting(mask)
    assert not is_too_small_for_matting(mask, min_pixels=5)

    res = generate_trimap(mask, erode_kernel_px=5, dilate_kernel_px=5)
    assert np.count_nonzero(res.trimap == 255) > 0
    assert len(res.warnings) >= 1


def test_erosion_empty_fallback():
    """When requested erosion would wipe out foreground, fallback yields non-empty FG and warns."""
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[18:22, 18:22] = 255  # 4x4 square

    # erode_kernel_px=9 will wipe out a 4x4 square
    res = generate_trimap(mask, erode_kernel_px=9, dilate_kernel_px=5, erode_iterations=1)
    assert np.count_nonzero(res.trimap == 255) > 0
    assert any("Erosion emptied sure foreground" in w for w in res.warnings)
    assert res.effective_erode_kernel_px < 9 or res.effective_erode_iterations == 0


def test_multiple_connected_components_preserved():
    """Multiple disjoint components must all have sure-FG retained."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    # Component 1 (top-left)
    mask[10:30, 10:30] = 255
    # Component 2 (bottom-right)
    mask[70:90, 70:90] = 255

    res = generate_trimap(mask, erode_kernel_px=3, dilate_kernel_px=5)
    trimap = res.trimap

    # Both component regions must have sure-FG pixels
    assert np.count_nonzero(trimap[10:30, 10:30] == 255) > 0
    assert np.count_nonzero(trimap[70:90, 70:90] == 255) > 0


def test_border_touch_warning():
    """Touching or dilating into the image border generates a specific warning."""
    # Mask right against the border (pixel at index 0)
    mask = np.zeros((50, 50), dtype=np.uint8)
    mask[0:10, 0:10] = 255

    res = generate_trimap(mask, erode_kernel_px=3, dilate_kernel_px=5)
    assert "unknown region touches crop border; increase crop padding" in res.warnings

    # Mask near border: dilation reaches border
    mask2 = np.zeros((50, 50), dtype=np.uint8)
    mask2[2:10, 2:10] = 255  # dilation with 5px kernel will reach 0
    res2 = generate_trimap(mask2, erode_kernel_px=3, dilate_kernel_px=5)
    assert "unknown region touches crop border; increase crop padding" in res2.warnings

    # Mask well inside center: no border warning
    mask3 = np.zeros((100, 100), dtype=np.uint8)
    mask3[40:60, 40:60] = 255
    res3 = generate_trimap(mask3, erode_kernel_px=3, dilate_kernel_px=5)
    assert "unknown region touches crop border; increase crop padding" not in res3.warnings


def test_invalid_parameters_raise():
    """Invalid kernel sizes or iteration counts raise ValueError."""
    mask = np.zeros((30, 30), dtype=np.uint8)
    mask[10:20, 10:20] = 255

    # Even kernel size
    with pytest.raises(ValueError, match="erode_kernel_px"):
        generate_trimap(mask, erode_kernel_px=4)
    with pytest.raises(ValueError, match="dilate_kernel_px"):
        generate_trimap(mask, dilate_kernel_px=6)

    # Zero or negative kernel size
    with pytest.raises(ValueError, match="erode_kernel_px"):
        generate_trimap(mask, erode_kernel_px=0)
    with pytest.raises(ValueError, match="dilate_kernel_px"):
        generate_trimap(mask, dilate_kernel_px=-3)

    # Negative iterations
    with pytest.raises(ValueError, match="erode_iterations"):
        generate_trimap(mask, erode_iterations=-1)
    with pytest.raises(ValueError, match="dilate_iterations"):
        generate_trimap(mask, dilate_iterations=-2)

    # Non 2-D mask
    with pytest.raises(ValueError, match="2-D"):
        generate_trimap(np.ones((5, 5, 3)))


def test_compute_padded_crop_box_clipping():
    """compute_padded_crop_box clips bounds to canvas size."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    # Mask near top-left: xs in [2, 11], ys in [3, 12]
    mask[3:13, 2:12] = 255

    # Large padding of 20px will overshoot left and top (clamped to 0)
    x0, y0, x1, y1 = compute_padded_crop_box(mask, padding_px=20, image_size=(100, 100))
    assert x0 == 0
    assert y0 == 0
    assert x1 == 11 + 1 + 20  # 32
    assert y1 == 12 + 1 + 20  # 33

    # Mask near bottom-right: xs in [88, 97], ys in [85, 94]
    mask_br = np.zeros((100, 100), dtype=np.uint8)
    mask_br[85:95, 88:98] = 255
    x0, y0, x1, y1 = compute_padded_crop_box(mask_br, padding_px=20, image_size=(100, 100))
    assert x0 == 88 - 20  # 68
    assert y0 == 85 - 20  # 65
    assert x1 == 100  # clamped to width
    assert y1 == 100  # clamped to height

    # Empty mask raises EmptyMaskError
    with pytest.raises(EmptyMaskError):
        compute_padded_crop_box(np.zeros((50, 50)), padding_px=5, image_size=(50, 50))

    # Invalid padding raises ValueError
    with pytest.raises(ValueError, match="padding_px"):
        compute_padded_crop_box(mask, padding_px=-1, image_size=(100, 100))
