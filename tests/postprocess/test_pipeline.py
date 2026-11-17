"""Unit tests for postprocess_pipeline.

Per implementation brief §2, §3.6, §3.7, §4, §5 and task W2 requirements:
- crop box + padding correctness
- RGB byte-exact inside cutout
- tiny-mask skip path
- dewarp perspective/tps delegation and argument validation
"""
from __future__ import annotations

import numpy as np
from PIL import Image
import pytest

from server_reference.postprocess.matting_engine import FakeMattingEngine
from server_reference.postprocess.postprocess_pipeline import (
    DewarpOutput,
    MatteOutput,
    run_dewarp,
    run_matte,
)
from server_reference.postprocess.trimap_generator import (
    EmptyMaskError,
    compute_padded_crop_box,
)


def test_crop_box_and_padding_correctness():
    """Verify run_matte computes padded crop box and clips to canvas boundaries."""
    engine = FakeMattingEngine()
    engine.load()

    # Image 200w x 150h
    img = Image.new("RGB", (200, 150), color=(50, 100, 150))
    mask = np.zeros((150, 200), dtype=bool)
    # Mask foreground from x=40..79, y=30..69 (40x40 square)
    mask[30:70, 40:80] = True

    padding = 20
    out = run_matte(img, mask, engine, crop_padding_px=padding)

    expected_box = list(compute_padded_crop_box(mask, padding, img.size))
    assert out.crop_box_xyxy_px == expected_box
    # (40-20, 30-20, 80+20, 70+20) = (20, 10, 100, 90)
    assert out.crop_box_xyxy_px == [20, 10, 100, 90]

    # Cutout size must match crop box dimensions
    crop_w = expected_box[2] - expected_box[0]
    crop_h = expected_box[3] - expected_box[1]
    assert out.cutout.size == (crop_w, crop_h)
    assert out.alpha.shape == (crop_h, crop_w)
    assert out.original_mask_crop.shape == (crop_h, crop_w)


def test_crop_box_clips_to_image_boundaries():
    """Verify crop box with large padding clips to image edges [0, 0, W, H]."""
    engine = FakeMattingEngine()
    engine.load()

    img = Image.new("RGB", (100, 100), color=(20, 40, 60))
    mask = np.zeros((100, 100), dtype=bool)
    mask[5:15, 5:15] = True  # Near top-left corner

    out = run_matte(img, mask, engine, crop_padding_px=50)
    # x0, y0 must clamp to 0
    assert out.crop_box_xyxy_px[0] == 0
    assert out.crop_box_xyxy_px[1] == 0


def test_rgb_byte_exact_inside_cutout():
    """Verify RGB pixels in cutout match original image crop byte-for-byte."""
    engine = FakeMattingEngine()
    engine.load()

    # Create image with pseudo-random RGB pattern
    rng = np.random.RandomState(42)
    rgb_data = rng.randint(0, 256, (120, 160, 3), dtype=np.uint8)
    img = Image.fromarray(rgb_data, mode="RGB")

    mask = np.zeros((120, 160), dtype=bool)
    mask[30:80, 40:110] = True

    out = run_matte(img, mask, engine, crop_padding_px=16)

    x0, y0, x1, y1 = out.crop_box_xyxy_px
    expected_crop_rgb = rgb_data[y0:y1, x0:x1]

    cutout_arr = np.array(out.cutout)
    cutout_rgb = cutout_arr[:, :, :3]

    assert np.array_equal(cutout_rgb, expected_crop_rgb), (
        "Cutout RGB pixels must be byte-for-byte identical to input crop"
    )


def test_tiny_mask_skip_path():
    """Verify foregrounds smaller than 16 pixels skip model inference."""
    class FailingEngine:
        model_id = "failing-engine"

        def refine(self, *args, **kwargs):
            raise AssertionError("Engine.refine must not be called for tiny masks!")

    img = Image.new("RGB", (80, 80), color=(10, 20, 30))
    mask = np.zeros((80, 80), dtype=bool)
    # Only 5 foreground pixels
    mask[40, 40:45] = True

    out = run_matte(img, mask, FailingEngine(), crop_padding_px=8)

    assert isinstance(out, MatteOutput)
    assert any("mask too small for matting; returned original SAM alpha" in w for w in out.warnings)

    # Alpha should equal the binary mask crop
    assert np.array_equal(out.alpha, out.original_mask_crop.astype(np.float32))

    # RGB must still be byte-exact
    x0, y0, x1, y1 = out.crop_box_xyxy_px
    expected_rgb = np.array(img.crop((x0, y0, x1, y1)))
    cutout_rgb = np.array(out.cutout)[:, :, :3]
    assert np.array_equal(cutout_rgb, expected_rgb)


def test_run_matte_empty_mask_raises():
    """Verify empty mask raises EmptyMaskError."""
    engine = FakeMattingEngine()
    engine.load()

    img = Image.new("RGB", (50, 50))
    mask = np.zeros((50, 50), dtype=bool)

    with pytest.raises(EmptyMaskError):
        run_matte(img, mask, engine)


def test_run_matte_dimension_mismatch_raises():
    """Verify mismatched image and mask sizes raise ValueError."""
    engine = FakeMattingEngine()
    engine.load()

    img = Image.new("RGB", (100, 80))
    mask = np.zeros((50, 50), dtype=bool)
    mask[10:20, 10:20] = True

    with pytest.raises(ValueError):
        run_matte(img, mask, engine)


def test_run_matte_non_pil_image_raises():
    """Verify non-PIL image input raises TypeError."""
    engine = FakeMattingEngine()
    engine.load()

    mask = np.zeros((50, 50), dtype=bool)
    mask[10:20, 10:20] = True

    with pytest.raises(TypeError):
        run_matte("not-an-image", mask, engine)  # type: ignore


def test_dewarp_perspective_delegation():
    """Verify run_dewarp delegates to perspective_warp with correct results."""
    img = Image.new("RGB", (100, 100), color=(100, 150, 200))
    alpha = np.ones((100, 100), dtype=np.float32)

    src_points = [[10.0, 10.0], [90.0, 10.0], [90.0, 90.0], [10.0, 90.0]]
    out = run_dewarp(
        img,
        alpha,
        mode="perspective",
        source_points=src_points,
        output_size=[80, 80],
        interpolation="linear",
    )

    assert isinstance(out, DewarpOutput)
    assert out.rgb.size == (80, 80)
    assert out.cutout.size == (80, 80)
    assert out.alpha.shape == (80, 80)
    assert out.geometry["mode"] == "perspective"
    assert "homography" in out.geometry
    assert out.metadata["operation"] == "dewarp"
    assert out.metadata["mode"] == "perspective"
    assert out.metadata["output_size"] == [80, 80]


def test_dewarp_tps_delegation():
    """Verify run_dewarp delegates to tps_warp with correct results."""
    img = Image.new("RGB", (60, 60), color=(80, 120, 160))
    alpha = np.ones((60, 60), dtype=np.float32)

    src_points = [[10.0, 10.0], [50.0, 10.0], [50.0, 50.0], [10.0, 50.0]]
    dst_points = [[0.0, 0.0], [40.0, 0.0], [40.0, 40.0], [0.0, 40.0]]

    out = run_dewarp(
        img,
        alpha,
        mode="tps",
        source_points=src_points,
        target_points=dst_points,
        output_size=[40, 40],
        interpolation="linear",
    )

    assert isinstance(out, DewarpOutput)
    assert out.rgb.size == (40, 40)
    assert out.cutout.size == (40, 40)
    assert out.alpha.shape == (40, 40)
    assert out.geometry["mode"] == "tps"
    assert out.metadata["mode"] == "tps"


def test_dewarp_tps_missing_required_args_raises():
    """Verify tps mode without target_points or output_size raises ValueError."""
    img = Image.new("RGB", (60, 60))
    alpha = np.ones((60, 60), dtype=np.float32)
    src_points = [[10.0, 10.0], [50.0, 10.0], [50.0, 50.0], [10.0, 50.0]]

    with pytest.raises(ValueError, match="target_points is required"):
        run_dewarp(img, alpha, mode="tps", source_points=src_points, target_points=None, output_size=[40, 40])

    with pytest.raises(ValueError, match="output_size is required"):
        run_dewarp(img, alpha, mode="tps", source_points=src_points, target_points=src_points, output_size=None)


def test_dewarp_invalid_mode_raises():
    """Verify unknown dewarp mode raises ValueError."""
    img = Image.new("RGB", (60, 60))
    alpha = np.ones((60, 60), dtype=np.float32)
    src_points = [[10.0, 10.0], [50.0, 10.0], [50.0, 50.0], [10.0, 50.0]]

    with pytest.raises(ValueError, match="Unsupported mode"):
        run_dewarp(img, alpha, mode="cylinder", source_points=src_points)


def test_dewarp_auto_perspective():
    """Verify run_dewarp with mode='auto_perspective' on a tilted quad image."""
    import json
    import cv2

    img = Image.new("RGB", (200, 200), color=(100, 150, 200))
    alpha = np.zeros((200, 200), dtype=np.uint8)

    pts = np.array([[30, 25], [170, 40], [150, 175], [20, 160]], dtype=np.int32)
    cv2.fillPoly(alpha, [pts], 255)

    out = run_dewarp(
        img,
        alpha,
        mode="auto_perspective",
    )

    assert isinstance(out, DewarpOutput)
    assert out.geometry["mode"] == "auto_perspective"
    assert "auto_detection" in out.geometry
    assert out.geometry["auto_detection"]["method"] in ("approx_poly", "min_area_rect")
    assert len(out.geometry["auto_detection"]["source_points"]) == 4

    assert out.metadata["mode"] == "auto_perspective"
    assert "auto_detection" in out.metadata
    assert out.metadata["auto_detection"] == out.geometry["auto_detection"]

    # Output alpha non-empty
    assert np.count_nonzero(out.alpha > 0.1) > 0

    # Metadata JSON-serialisable
    json_str = json.dumps(out.metadata)
    assert "auto_perspective" in json_str

