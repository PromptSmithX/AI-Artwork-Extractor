"""Unit tests for ViTMatte matting engine and FakeMattingEngine.

Per implementation brief §3.1–3.7 and §11.
Tests verify:
- FakeMattingEngine end-to-end functionality
- Image and mask size mismatch raises ValueError with clear message containing both sizes
- Alpha output is float32 and strictly clamped to [0, 1]
- Output size exactly matches input size
- RGB bytes of RGBA output are byte-for-byte identical to input RGB
- RGBA input alpha is multiplied correctly (A_out = alpha * orig_alpha / 255)
- Calling refine before load raises MattingNotLoadedError
- MattingEngine works with injected mock model/processor on CPU without real weights
- MattingEngine dispatches BatchFeature UserDict to engine device via .to(device)
- MattingEngine downscales when max_side is set and resizes alpha back
- MattingOOMError is raised when CUDA OOM occurs
"""
from collections import UserDict
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from server_reference.postprocess.matting_engine import (
    FakeMattingEngine,
    MattingEngine,
    MattingNotLoadedError,
    MattingOOMError,
    compose_rgba,
)


def test_fake_matting_engine_end_to_end():
    """FakeMattingEngine loads, refines, and produces predictable soft alpha."""
    engine = FakeMattingEngine()
    assert not engine.loaded

    engine.load()
    assert engine.loaded

    # Create synthetic RGB image (100w x 80h) and mask
    image = Image.new("RGB", (100, 80), color=(120, 150, 180))
    mask = np.zeros((80, 100), dtype=np.uint8)
    mask[20:60, 25:75] = 255

    res = engine.refine(image, mask, erode_kernel_px=3, dilate_kernel_px=5)

    assert res.model_id == "fake-vitmatte"
    assert res.device == "cpu"
    assert res.dtype == "float32"
    assert res.elapsed_ms >= 0.0
    assert res.input_size == (100, 80)
    assert res.alpha.shape == (80, 100)
    assert res.alpha.dtype == np.float32
    assert res.rgba.size == (100, 80)
    assert res.rgba.mode == "RGBA"

    # Check alpha bounds and strict trimap enforcement
    assert np.all(res.alpha >= 0.0)
    assert np.all(res.alpha <= 1.0)
    assert np.all(res.alpha[res.trimap == 0] == 0.0)
    assert np.all(res.alpha[res.trimap == 255] == 1.0)

    # Unknown region has smooth intermediate values
    unknown_mask = res.trimap == 128
    assert np.count_nonzero(unknown_mask) > 0
    unk_alphas = res.alpha[unknown_mask]
    assert np.any((unk_alphas > 0.0) & (unk_alphas < 1.0))


def test_image_mask_size_mismatch_raises_clear_message():
    """Mismatch between mask shape and image dimensions raises ValueError with both sizes."""
    engine = FakeMattingEngine()
    engine.load()

    image = Image.new("RGB", (100, 80))  # width=100, height=80
    wrong_mask = np.zeros((60, 60), dtype=np.uint8)

    with pytest.raises(ValueError) as excinfo:
        engine.refine(image, wrong_mask)

    msg = str(excinfo.value)
    # Check that both mask shape and image dimensions appear in the error message
    assert "60" in msg
    assert "80" in msg or "height" in msg
    assert "100" in msg or "width" in msg


def test_alpha_within_0_1_float32():
    """Alpha matte values are strictly in [0, 1] and dtype is float32."""
    engine = FakeMattingEngine()
    engine.load()

    image = Image.new("RGB", (50, 50), (200, 100, 50))
    mask = np.zeros((50, 50), dtype=bool)
    mask[15:35, 15:35] = True

    res = engine.refine(image, mask)
    assert res.alpha.dtype == np.float32
    assert float(res.alpha.min()) >= 0.0
    assert float(res.alpha.max()) <= 1.0


def test_output_size_matches_input_size():
    """Non-square input images maintain exact dimensions on output alpha and RGBA."""
    engine = FakeMattingEngine()
    engine.load()

    w, h = 137, 79
    image = Image.new("RGB", (w, h), (10, 20, 30))
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[20:60, 30:100] = 255

    res = engine.refine(image, mask)
    assert res.alpha.shape == (h, w)
    assert res.rgba.size == (w, h)


def test_rgb_bytes_identical_to_input_rgb():
    """RGB pixels of the output RGBA image must be byte-for-byte identical to input RGB."""
    np.random.seed(42)
    # Generate random RGB noise to ensure no channel alteration
    rand_rgb = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    image = Image.fromarray(rand_rgb, mode="RGB")
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:48, 16:48] = 255

    engine = FakeMattingEngine()
    engine.load()
    res = engine.refine(image, mask)

    out_rgb = np.asarray(res.rgba)[:, :, :3]
    assert np.array_equal(out_rgb, rand_rgb)


def test_rgba_input_alpha_multiplication():
    """When input has an alpha channel, A_out = alpha * original_alpha / 255 rounded to uint8."""
    # RGBA image with varying original alpha: 128 in left half, 255 in right half
    rgba_arr = np.zeros((40, 40, 4), dtype=np.uint8)
    rgba_arr[:, :, :3] = 100  # gray RGB
    rgba_arr[:, :20, 3] = 128
    rgba_arr[:, 20:, 3] = 255

    image = Image.fromarray(rgba_arr, mode="RGBA")
    test_alpha = np.full((40, 40), 0.5, dtype=np.float32)

    composed = compose_rgba(image, test_alpha)
    composed_arr = np.asarray(composed)

    # RGB must be preserved
    assert np.array_equal(composed_arr[:, :, :3], rgba_arr[:, :, :3])

    # Left half: 0.5 * 128 = 64
    assert np.all(composed_arr[:, :20, 3] == 64)
    # Right half: 0.5 * 255 = 127.5 -> rounded to 128
    assert np.all(composed_arr[:, 20:, 3] == 128)


def test_refine_before_load_raises_matting_not_loaded_error():
    """Calling refine before load must raise MattingNotLoadedError."""
    fake_engine = FakeMattingEngine()
    image = Image.new("RGB", (20, 20))
    mask = np.ones((20, 20), dtype=np.uint8)

    with pytest.raises(MattingNotLoadedError):
        fake_engine.refine(image, mask)

    real_engine = MattingEngine()
    with pytest.raises(MattingNotLoadedError):
        real_engine.refine(image, mask)

    # Calling unload also marks engine as not loaded
    fake_engine.load()
    assert fake_engine.loaded
    fake_engine.unload()
    assert not fake_engine.loaded
    with pytest.raises(MattingNotLoadedError):
        fake_engine.refine(image, mask)


def test_matting_engine_with_mock_model_and_processor():
    """MattingEngine with injected mock model and processor executes inference path on CPU."""
    # Mock processor simulating padding from 50x50 to 64x64
    class MockProcessor:
        def __call__(self, images=None, trimaps=None, return_tensors="pt"):
            return {
                "pixel_values": np.zeros((1, 4, 64, 64), dtype=np.float32)
            }

    # Mock model returning alphas tensor with padding (64x64)
    class MockModel:
        def __call__(self, **kwargs):
            # Soft prediction 0.8
            alphas = np.full((1, 1, 64, 64), 0.8, dtype=np.float32)
            return SimpleNamespace(alphas=alphas)

    engine = MattingEngine(model=MockModel(), processor=MockProcessor())
    assert not engine.loaded

    engine.load()
    assert engine.loaded

    image = Image.new("RGB", (50, 50), (10, 20, 30))
    mask = np.zeros((50, 50), dtype=np.uint8)
    mask[15:35, 15:35] = 255

    res = engine.refine(image, mask)
    # Dimensions match input (unpadded from 64x64 back to 50x50)
    assert res.alpha.shape == (50, 50)
    assert res.rgba.size == (50, 50)

    # Verify sure FG is forced to 1.0, sure BG to 0.0, and unknown retains model output (0.8)
    assert np.all(res.alpha[res.trimap == 0] == 0.0)
    assert np.all(res.alpha[res.trimap == 255] == 1.0)
    assert np.all(res.alpha[res.trimap == 128] == 0.8)


def test_matting_engine_userdict_processor_output_device_dispatch():
    """BatchFeature-like UserDict processor output moves to engine device via .to(device)."""
    class FakeBatchFeature(UserDict):
        def __init__(self, data):
            super().__init__(data)
            self.device_called_with = None

        def to(self, device):
            self.device_called_with = device
            return self

    class FakeProcessor:
        def __init__(self):
            self.last_output = None

        def __call__(self, images=None, trimaps=None, return_tensors="pt"):
            feat = FakeBatchFeature({
                "pixel_values": np.zeros((1, 4, 32, 32), dtype=np.float32)
            })
            self.last_output = feat
            return feat

    class FakeModel:
        def __call__(self, **kwargs):
            assert "pixel_values" in kwargs
            return SimpleNamespace(alphas=np.full((1, 1, 32, 32), 0.75, dtype=np.float32))

    proc = FakeProcessor()
    model = FakeModel()
    engine_device = "cpu"
    engine = MattingEngine(device=engine_device, model=model, processor=proc)
    engine.load()

    image = Image.new("RGB", (32, 32), (50, 100, 150))
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:24, 8:24] = 255

    res = engine.refine(image, mask)

    assert proc.last_output is not None
    assert proc.last_output.device_called_with == engine_device
    assert res.alpha.shape == (32, 32)
    assert res.rgba.size == (32, 32)
    assert np.all(res.alpha[res.trimap == 128] == 0.75)


def test_matting_engine_max_side_downscale():
    """MattingEngine downscales image and trimap when max_side is set, then resizes alpha back."""
    engine = FakeMattingEngine(max_side=40)
    engine.load()

    # Image larger than max_side (100w x 80h)
    image = Image.new("RGB", (100, 80), (40, 50, 60))
    mask = np.zeros((80, 100), dtype=np.uint8)
    mask[20:60, 25:75] = 255

    res = engine.refine(image, mask)
    # Output must still match original image dimensions
    assert res.alpha.shape == (80, 100)
    assert res.rgba.size == (100, 80)
    assert any("downscaled" in w for w in res.warnings)


def test_matting_engine_cuda_oom_handling():
    """CUDA OOM error is caught and raised as MattingOOMError."""
    class OOMModel:
        def __call__(self, **kwargs):
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

    class DummyProc:
        def __call__(self, images=None, trimaps=None, return_tensors="pt"):
            return {}

    engine = MattingEngine(model=OOMModel(), processor=DummyProc())
    engine.load()

    image = Image.new("RGB", (30, 30))
    mask = np.ones((30, 30), dtype=np.uint8)

    with pytest.raises(MattingOOMError, match="CUDA out of memory"):
        engine.refine(image, mask)
