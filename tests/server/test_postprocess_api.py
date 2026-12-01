"""Integration tests for postprocess FastAPI endpoints.

Per task W2 requirements:
- auth required (401) on both endpoints
- matting disabled -> 503
- happy path ZIP contents and metadata for matte (with and without return_debug) and both dewarp modes
- size mismatch / empty mask / bad JSON / bad mode / tps without target_points -> 422
- OOM simulated via a fake engine raising MattingOOMError -> 507
- lazy load() called on the first request
- before_matting hook called
- lock held -> 409 on both endpoints (acquire app.state.lock in the test)
- /health new fields for enabled/disabled
- /api/v1/segment with default create_app args still returns the same ZIP file list as before
"""
from __future__ import annotations

import io
import json
import zipfile

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from server_reference.api import create_app
from server_reference.fake_engines import FakePromptAssistant, FakeSam3Engine
from server_reference.postprocess.matting_engine import (
    FakeMattingEngine,
    MattingOOMError,
)
from server_reference.schemas import (
    DewarpMetadata,
    HealthResponse,
    MatteMetadata,
)

TEST_TOKEN = "test-secret-token-12345"
AUTH_HEADER = {"Authorization": f"Bearer {TEST_TOKEN}"}


def _make_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (64, 64), mode: str = "RGB") -> bytes:
    """Generate in-memory image bytes."""
    arr = np.zeros((size[1], size[0], 3 if mode == "RGB" else 4), dtype=np.uint8)
    arr[:, :, 0] = 100
    arr[:, :, 1] = 150
    arr[:, :, 2] = 200
    if mode == "RGBA":
        arr[:, :, 3] = 255
    img = Image.fromarray(arr, mode=mode)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _make_mask_bytes(size: tuple[int, int] = (64, 64), fg_box: tuple[int, int, int, int] = (16, 16, 48, 48)) -> bytes:
    """Generate binary mask PNG bytes."""
    arr = np.zeros((size[1], size[0]), dtype=np.uint8)
    x0, y0, x1, y1 = fg_box
    arr[y0:y1, x0:x1] = 255
    img = Image.fromarray(arr, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def fake_sam() -> FakeSam3Engine:
    return FakeSam3Engine(device="cpu")


@pytest.fixture
def fake_matting() -> FakeMattingEngine:
    return FakeMattingEngine()


@pytest.fixture
def app(fake_sam: FakeSam3Engine, fake_matting: FakeMattingEngine):
    return create_app(
        sam_engine=fake_sam,
        matting_engine=fake_matting,
        enable_matting=True,
        api_token=TEST_TOKEN,
        max_upload_mb=2,
    )


@pytest.fixture
def client(app) -> TestClient:
    return TestClient(app)


# 1. Health check fields
def test_health_postprocess_fields(fake_sam: FakeSam3Engine, fake_matting: FakeMattingEngine):
    """GET /health reports matting_enabled, matting_loaded, and dewarp_available."""
    # Disabled matting
    app_disabled = create_app(
        sam_engine=fake_sam,
        api_token=TEST_TOKEN,
        enable_matting=False,
    )
    client_dis = TestClient(app_disabled)
    resp = client_dis.get("/health")
    assert resp.status_code == 200
    health = HealthResponse.model_validate(resp.json())
    assert health.matting_enabled is False
    assert health.matting_loaded is False
    assert health.dewarp_available is True

    # Enabled matting, not yet loaded
    app_enabled = create_app(
        sam_engine=fake_sam,
        matting_engine=fake_matting,
        enable_matting=True,
        api_token=TEST_TOKEN,
    )
    client_en = TestClient(app_enabled)
    resp = client_en.get("/health")
    assert resp.status_code == 200
    health = HealthResponse.model_validate(resp.json())
    assert health.matting_enabled is True
    assert health.matting_loaded is False
    assert health.dewarp_available is True

    # After loading
    fake_matting.load()
    resp = client_en.get("/health")
    health = HealthResponse.model_validate(resp.json())
    assert health.matting_loaded is True


# 2. Auth required (401)
def test_auth_required_on_both_postprocess_endpoints(client: TestClient):
    """Missing or invalid bearer token returns 401 on both endpoints."""
    img_bytes = _make_image_bytes()
    mask_bytes = _make_mask_bytes()

    # Matte without auth
    resp = client.post(
        "/api/v1/postprocess/matte",
        files={"image": ("img.png", img_bytes, "image/png"), "mask": ("mask.png", mask_bytes, "image/png")},
    )
    assert resp.status_code == 401

    # Matte with invalid auth
    resp = client.post(
        "/api/v1/postprocess/matte",
        headers={"Authorization": "Bearer bad-token"},
        files={"image": ("img.png", img_bytes, "image/png"), "mask": ("mask.png", mask_bytes, "image/png")},
    )
    assert resp.status_code == 401

    # Dewarp without auth
    src_pts = json.dumps([[10, 10], [54, 10], [54, 54], [10, 54]])
    resp = client.post(
        "/api/v1/postprocess/dewarp",
        data={"mode": "perspective", "source_points": src_pts},
        files={"image": ("img.png", img_bytes, "image/png"), "alpha": ("alpha.png", mask_bytes, "image/png")},
    )
    assert resp.status_code == 401

    # Dewarp with invalid auth
    resp = client.post(
        "/api/v1/postprocess/dewarp",
        headers={"Authorization": "Bearer bad-token"},
        data={"mode": "perspective", "source_points": src_pts},
        files={"image": ("img.png", img_bytes, "image/png"), "alpha": ("alpha.png", mask_bytes, "image/png")},
    )
    assert resp.status_code == 401


# 3. Matting disabled -> 503
def test_matting_disabled_returns_503(fake_sam: FakeSam3Engine):
    """When matting is disabled or engine is None, POST /api/v1/postprocess/matte returns 503."""
    app_no_mat = create_app(
        sam_engine=fake_sam,
        api_token=TEST_TOKEN,
        enable_matting=False,
    )
    c = TestClient(app_no_mat)
    resp = c.post(
        "/api/v1/postprocess/matte",
        headers=AUTH_HEADER,
        files={
            "image": ("img.png", _make_image_bytes(), "image/png"),
            "mask": ("mask.png", _make_mask_bytes(), "image/png"),
        },
    )
    assert resp.status_code == 503
    assert resp.json()["detail"] == "Edge refinement (ViTMatte) is disabled on this server"


# 4. Happy path: Matte with return_debug=True and False
def test_matte_happy_path_with_and_without_debug(client: TestClient):
    """Verify matte ZIP contents and metadata with and without return_debug."""
    img_bytes = _make_image_bytes(size=(64, 64))
    mask_bytes = _make_mask_bytes(size=(64, 64))

    # 1. With return_debug=True (default)
    resp_debug = client.post(
        "/api/v1/postprocess/matte",
        headers=AUTH_HEADER,
        data={"return_debug": "true"},
        files={"image": ("img.png", img_bytes, "image/png"), "mask": ("mask.png", mask_bytes, "image/png")},
    )
    assert resp_debug.status_code == 200
    assert resp_debug.headers["content-type"] == "application/zip"
    assert 'filename="postprocess_matte.zip"' in resp_debug.headers.get("content-disposition", "")

    with zipfile.ZipFile(io.BytesIO(resp_debug.content), "r") as zf:
        file_list = zf.namelist()
        assert "original_mask.png" in file_list
        assert "refined_alpha.png" in file_list
        assert "refined_cutout.png" in file_list
        assert "trimap.png" in file_list
        assert "metadata.json" in file_list

        meta = MatteMetadata.model_validate_json(zf.read("metadata.json"))
        assert meta.operation == "matte"
        assert meta.image_size == [64, 64]
        assert len(meta.crop_box_xyxy_px) == 4
        assert "trimap" in meta.files
        assert meta.files["trimap"] == "trimap.png"

    # 2. With return_debug=False
    resp_nodebug = client.post(
        "/api/v1/postprocess/matte",
        headers=AUTH_HEADER,
        data={"return_debug": "false"},
        files={"image": ("img.png", img_bytes, "image/png"), "mask": ("mask.png", mask_bytes, "image/png")},
    )
    assert resp_nodebug.status_code == 200

    with zipfile.ZipFile(io.BytesIO(resp_nodebug.content), "r") as zf:
        file_list = zf.namelist()
        assert "original_mask.png" in file_list
        assert "refined_alpha.png" in file_list
        assert "refined_cutout.png" in file_list
        assert "metadata.json" in file_list
        assert "trimap.png" not in file_list

        meta = MatteMetadata.model_validate_json(zf.read("metadata.json"))
        assert "trimap" not in meta.files


# 5. Happy path: Dewarp perspective and TPS
def test_dewarp_perspective_happy_path(client: TestClient):
    """Verify dewarp perspective ZIP contents and metadata."""
    img_bytes = _make_image_bytes(size=(64, 64))
    alpha_bytes = _make_mask_bytes(size=(64, 64))
    src_pts = json.dumps([[10, 10], [54, 10], [54, 54], [10, 54]])
    out_sz = json.dumps([48, 48])

    resp = client.post(
        "/api/v1/postprocess/dewarp",
        headers=AUTH_HEADER,
        data={
            "mode": "perspective",
            "source_points": src_pts,
            "output_size": out_sz,
            "interpolation": "linear",
        },
        files={"image": ("img.png", img_bytes, "image/png"), "alpha": ("alpha.png", alpha_bytes, "image/png")},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/zip"
    assert 'filename="postprocess_dewarp.zip"' in resp.headers.get("content-disposition", "")

    with zipfile.ZipFile(io.BytesIO(resp.content), "r") as zf:
        file_list = zf.namelist()
        assert "warped_rgb.png" in file_list
        assert "warped_alpha.png" in file_list
        assert "warped_cutout.png" in file_list
        assert "geometry.json" in file_list
        assert "metadata.json" in file_list

        meta = DewarpMetadata.model_validate_json(zf.read("metadata.json"))
        assert meta.operation == "dewarp"
        assert meta.mode == "perspective"
        assert meta.output_size == [48, 48]
        assert "homography" in meta.geometry


def test_dewarp_tps_happy_path(client: TestClient):
    """Verify dewarp TPS ZIP contents and metadata."""
    img_bytes = _make_image_bytes(size=(64, 64))
    alpha_bytes = _make_mask_bytes(size=(64, 64))
    src_pts = json.dumps([[10, 10], [54, 10], [54, 54], [10, 54]])
    dst_pts = json.dumps([[0, 0], [40, 0], [40, 40], [0, 40]])
    out_sz = json.dumps([40, 40])

    resp = client.post(
        "/api/v1/postprocess/dewarp",
        headers=AUTH_HEADER,
        data={
            "mode": "tps",
            "source_points": src_pts,
            "target_points": dst_pts,
            "output_size": out_sz,
            "interpolation": "linear",
        },
        files={"image": ("img.png", img_bytes, "image/png"), "alpha": ("alpha.png", alpha_bytes, "image/png")},
    )
    assert resp.status_code == 200

    with zipfile.ZipFile(io.BytesIO(resp.content), "r") as zf:
        file_list = zf.namelist()
        assert "warped_rgb.png" in file_list
        assert "warped_alpha.png" in file_list
        assert "warped_cutout.png" in file_list
        assert "geometry.json" in file_list
        assert "metadata.json" in file_list

        meta = DewarpMetadata.model_validate_json(zf.read("metadata.json"))
        assert meta.operation == "dewarp"
        assert meta.mode == "tps"
        assert meta.output_size == [40, 40]


def test_dewarp_auto_perspective_happy_path(client: TestClient):
    """Verify auto_perspective mode without source_points returns 200 and expected metadata."""
    img_bytes = _make_image_bytes(size=(64, 64))
    alpha_bytes = _make_mask_bytes(size=(64, 64), fg_box=(16, 16, 48, 48))

    resp = client.post(
        "/api/v1/postprocess/dewarp",
        headers=AUTH_HEADER,
        data={
            "mode": "auto_perspective",
            "interpolation": "linear",
        },
        files={"image": ("img.png", img_bytes, "image/png"), "alpha": ("alpha.png", alpha_bytes, "image/png")},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/zip"
    assert 'filename="postprocess_dewarp.zip"' in resp.headers.get("content-disposition", "")

    with zipfile.ZipFile(io.BytesIO(resp.content), "r") as zf:
        file_list = zf.namelist()
        assert "warped_rgb.png" in file_list
        assert "warped_alpha.png" in file_list
        assert "warped_cutout.png" in file_list
        assert "geometry.json" in file_list
        assert "metadata.json" in file_list

        geom = json.loads(zf.read("geometry.json"))
        assert geom["mode"] == "auto_perspective"
        assert "auto_detection" in geom
        assert len(geom["auto_detection"]["source_points"]) == 4

        meta = DewarpMetadata.model_validate_json(zf.read("metadata.json"))
        assert meta.operation == "dewarp"
        assert meta.mode == "auto_perspective"
        assert meta.auto_detection is not None
        assert len(meta.auto_detection["source_points"]) == 4
        assert meta.auto_detection["method"] in ("approx_poly", "min_area_rect")


def test_dewarp_auto_perspective_empty_and_tiny_alpha(client: TestClient):
    """Verify auto_perspective with empty or tiny alpha returns 422."""
    img_bytes = _make_image_bytes(size=(64, 64))
    empty_alpha = _make_mask_bytes(size=(64, 64), fg_box=(0, 0, 0, 0))
    tiny_alpha = _make_mask_bytes(size=(64, 64), fg_box=(20, 20, 24, 24))  # 16 px < 64 px

    # Empty alpha
    resp_empty = client.post(
        "/api/v1/postprocess/dewarp",
        headers=AUTH_HEADER,
        data={"mode": "auto_perspective"},
        files={"image": ("img.png", img_bytes, "image/png"), "alpha": ("alpha.png", empty_alpha, "image/png")},
    )
    assert resp_empty.status_code == 422
    assert resp_empty.json()["detail"] == "mask is empty"

    # Tiny alpha
    resp_tiny = client.post(
        "/api/v1/postprocess/dewarp",
        headers=AUTH_HEADER,
        data={"mode": "auto_perspective"},
        files={"image": ("img.png", img_bytes, "image/png"), "alpha": ("alpha.png", tiny_alpha, "image/png")},
    )
    assert resp_tiny.status_code == 422
    assert "mask too small for automatic quad detection" in resp_tiny.json()["detail"]


def test_dewarp_auto_perspective_auth_and_busy(app, client: TestClient):
    """Verify auto_perspective requires auth (401) and returns 409 when lock is held."""
    img_bytes = _make_image_bytes(size=(64, 64))
    alpha_bytes = _make_mask_bytes(size=(64, 64))

    # 401 without auth
    resp_no_auth = client.post(
        "/api/v1/postprocess/dewarp",
        data={"mode": "auto_perspective"},
        files={"image": ("img.png", img_bytes, "image/png"), "alpha": ("alpha.png", alpha_bytes, "image/png")},
    )
    assert resp_no_auth.status_code == 401

    # 409 when lock is held
    assert app.state.lock.acquire(blocking=False)
    try:
        resp_busy = client.post(
            "/api/v1/postprocess/dewarp",
            headers=AUTH_HEADER,
            data={"mode": "auto_perspective"},
            files={"image": ("img.png", img_bytes, "image/png"), "alpha": ("alpha.png", alpha_bytes, "image/png")},
        )
        assert resp_busy.status_code == 409
        assert resp_busy.json()["detail"] == "busy"
    finally:
        app.state.lock.release()


# 6. Validation errors (422)
def test_validation_errors(client: TestClient):
    """Verify bad inputs return 422 with descriptive details."""
    img_bytes = _make_image_bytes(size=(64, 64))
    mask_bytes = _make_mask_bytes(size=(64, 64))
    mismatched_mask = _make_mask_bytes(size=(32, 32))
    empty_mask = _make_mask_bytes(size=(64, 64), fg_box=(0, 0, 0, 0))

    # Size mismatch on matte
    resp = client.post(
        "/api/v1/postprocess/matte",
        headers=AUTH_HEADER,
        files={"image": ("img.png", img_bytes, "image/png"), "mask": ("mask.png", mismatched_mask, "image/png")},
    )
    assert resp.status_code == 422
    assert "Image size (64, 64) and mask size (32, 32) do not match" in resp.json()["detail"]

    # Size mismatch on dewarp
    resp = client.post(
        "/api/v1/postprocess/dewarp",
        headers=AUTH_HEADER,
        data={"mode": "perspective", "source_points": json.dumps([[10, 10], [50, 10], [50, 50], [10, 50]])},
        files={"image": ("img.png", img_bytes, "image/png"), "alpha": ("alpha.png", mismatched_mask, "image/png")},
    )
    assert resp.status_code == 422
    assert "do not match" in resp.json()["detail"]

    # Empty mask on matte
    resp = client.post(
        "/api/v1/postprocess/matte",
        headers=AUTH_HEADER,
        files={"image": ("img.png", img_bytes, "image/png"), "mask": ("mask.png", empty_mask, "image/png")},
    )
    assert resp.status_code == 422
    assert "Mask is empty" in resp.json()["detail"]

    # Bad mode on dewarp
    resp = client.post(
        "/api/v1/postprocess/dewarp",
        headers=AUTH_HEADER,
        data={"mode": "cylindrical", "source_points": json.dumps([[10, 10], [50, 10], [50, 50], [10, 50]])},
        files={"image": ("img.png", img_bytes, "image/png"), "alpha": ("alpha.png", mask_bytes, "image/png")},
    )
    assert resp.status_code == 422
    assert "Invalid mode" in resp.json()["detail"]
    assert "auto_perspective" in resp.json()["detail"]

    # Perspective without source_points -> 422
    resp_no_src = client.post(
        "/api/v1/postprocess/dewarp",
        headers=AUTH_HEADER,
        data={"mode": "perspective"},
        files={"image": ("img.png", img_bytes, "image/png"), "alpha": ("alpha.png", mask_bytes, "image/png")},
    )
    assert resp_no_src.status_code == 422
    assert resp_no_src.json()["detail"] == "source_points is required"

    # TPS without target_points
    resp = client.post(
        "/api/v1/postprocess/dewarp",
        headers=AUTH_HEADER,
        data={
            "mode": "tps",
            "source_points": json.dumps([[10, 10], [50, 10], [50, 50], [10, 50]]),
            "output_size": json.dumps([40, 40]),
        },
        files={"image": ("img.png", img_bytes, "image/png"), "alpha": ("alpha.png", mask_bytes, "image/png")},
    )
    assert resp.status_code == 422
    assert "target_points is required for tps mode" in resp.json()["detail"]

    # Bad JSON in source_points
    resp = client.post(
        "/api/v1/postprocess/dewarp",
        headers=AUTH_HEADER,
        data={"mode": "perspective", "source_points": "not-valid-json"},
        files={"image": ("img.png", img_bytes, "image/png"), "alpha": ("alpha.png", mask_bytes, "image/png")},
    )
    assert resp.status_code == 422

    # Even erode_kernel_px
    resp = client.post(
        "/api/v1/postprocess/matte",
        headers=AUTH_HEADER,
        data={"erode_kernel_px": "4"},
        files={"image": ("img.png", img_bytes, "image/png"), "mask": ("mask.png", mask_bytes, "image/png")},
    )
    assert resp.status_code == 422
    assert "erode_kernel_px must be an odd positive integer" in resp.json()["detail"]


# 7. OOM simulated -> 507
def test_matting_oom_returns_507(fake_sam: FakeSam3Engine):
    """When MattingOOMError occurs during refinement, return 507 with specific message."""
    class OOMMattingEngine(FakeMattingEngine):
        def refine(self, *args, **kwargs):
            raise MattingOOMError("Simulated CUDA OOM")

    oom_engine = OOMMattingEngine()
    oom_app = create_app(
        sam_engine=fake_sam,
        matting_engine=oom_engine,
        enable_matting=True,
        api_token=TEST_TOKEN,
    )
    c = TestClient(oom_app)

    resp = c.post(
        "/api/v1/postprocess/matte",
        headers=AUTH_HEADER,
        files={
            "image": ("img.png", _make_image_bytes(), "image/png"),
            "mask": ("mask.png", _make_mask_bytes(), "image/png"),
        },
    )
    assert resp.status_code == 507
    assert resp.json()["detail"] == "GPU out of memory during edge refinement; original SAM cutout is unchanged"


# 8. Lazy load() called on first request
def test_lazy_load_called_on_first_request(fake_sam: FakeSam3Engine):
    """Engine.load() is called lazily on the first matte request."""
    fresh_engine = FakeMattingEngine()
    assert not fresh_engine.loaded

    app_lazy = create_app(
        sam_engine=fake_sam,
        matting_engine=fresh_engine,
        enable_matting=True,
        api_token=TEST_TOKEN,
    )
    c = TestClient(app_lazy)

    # Before request: not loaded
    health_before = HealthResponse.model_validate(c.get("/health").json())
    assert health_before.matting_loaded is False

    # First request
    resp = c.post(
        "/api/v1/postprocess/matte",
        headers=AUTH_HEADER,
        files={
            "image": ("img.png", _make_image_bytes(), "image/png"),
            "mask": ("mask.png", _make_mask_bytes(), "image/png"),
        },
    )
    assert resp.status_code == 200
    assert fresh_engine.loaded is True

    # After request: loaded
    health_after = HealthResponse.model_validate(c.get("/health").json())
    assert health_after.matting_loaded is True


# 9. before_matting hook called
def test_before_matting_hook_called(fake_sam: FakeSam3Engine, fake_matting: FakeMattingEngine):
    """Verify before_matting callback is invoked before inference."""
    hook_calls: list[str] = []

    app_hook = create_app(
        sam_engine=fake_sam,
        matting_engine=fake_matting,
        enable_matting=True,
        before_matting=lambda: hook_calls.append("called"),
        api_token=TEST_TOKEN,
    )
    c = TestClient(app_hook)

    resp = c.post(
        "/api/v1/postprocess/matte",
        headers=AUTH_HEADER,
        files={
            "image": ("img.png", _make_image_bytes(), "image/png"),
            "mask": ("mask.png", _make_mask_bytes(), "image/png"),
        },
    )
    assert resp.status_code == 200
    assert hook_calls == ["called"]


# 10. Lock held -> 409
def test_lock_held_returns_409(app, client: TestClient):
    """When app.state.lock is held, both matte and dewarp return 409 busy."""
    img_bytes = _make_image_bytes()
    mask_bytes = _make_mask_bytes()

    # Acquire lock
    assert app.state.lock.acquire(blocking=False)
    try:
        # Matte busy
        resp_matte = client.post(
            "/api/v1/postprocess/matte",
            headers=AUTH_HEADER,
            files={"image": ("img.png", img_bytes, "image/png"), "mask": ("mask.png", mask_bytes, "image/png")},
        )
        assert resp_matte.status_code == 409
        assert resp_matte.json()["detail"] == "busy"

        # Dewarp busy
        resp_dewarp = client.post(
            "/api/v1/postprocess/dewarp",
            headers=AUTH_HEADER,
            data={
                "mode": "perspective",
                "source_points": json.dumps([[10, 10], [50, 10], [50, 50], [10, 50]]),
            },
            files={"image": ("img.png", img_bytes, "image/png"), "alpha": ("alpha.png", mask_bytes, "image/png")},
        )
        assert resp_dewarp.status_code == 409
        assert resp_dewarp.json()["detail"] == "busy"
    finally:
        app.state.lock.release()

    # After releasing, requests succeed
    resp_ok = client.post(
        "/api/v1/postprocess/matte",
        headers=AUTH_HEADER,
        files={"image": ("img.png", img_bytes, "image/png"), "mask": ("mask.png", mask_bytes, "image/png")},
    )
    assert resp_ok.status_code == 200


# 11. /api/v1/segment behaviour unchanged
def test_existing_segment_endpoint_unchanged(fake_sam: FakeSam3Engine):
    """POST /api/v1/segment returns the same ZIP structure with default create_app args."""
    default_app = create_app(
        sam_engine=fake_sam,
        api_token=TEST_TOKEN,
    )
    c = TestClient(default_app)

    resp = c.post(
        "/api/v1/segment",
        headers=AUTH_HEADER,
        data={"mode": "text", "prompt": "patch"},
        files={"image": ("img.png", _make_image_bytes(), "image/png")},
    )
    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content), "r") as zf:
        namelist = zf.namelist()
        assert "result/metadata.json" in namelist
        assert "result/candidate_00_mask.png" in namelist
        assert "result/candidate_00_cutout_crop.png" in namelist
        assert "result/candidate_00_overlay.png" in namelist
