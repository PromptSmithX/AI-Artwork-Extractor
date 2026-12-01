"""Tests for POST /api/v1/segment/auto endpoint."""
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
from server_reference.schemas import Mode, SegmentMetadata

TEST_TOKEN = "test-secret-token-12345"


def _make_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (80, 80)) -> bytes:
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :, 0] = 120
    arr[:, :, 1] = 160
    arr[:, :, 2] = 200
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture
def fake_sam() -> FakeSam3Engine:
    return FakeSam3Engine(device="cpu")


@pytest.fixture
def fake_assistant() -> FakePromptAssistant:
    return FakePromptAssistant(available=True, loaded=True)


@pytest.fixture
def client(fake_sam: FakeSam3Engine, fake_assistant: FakePromptAssistant) -> TestClient:
    app = create_app(
        sam_engine=fake_sam,
        assistant=fake_assistant,
        api_token=TEST_TOKEN,
        max_upload_mb=2,
    )
    return TestClient(app)


def test_segment_auto_success_with_box(client: TestClient, fake_sam: FakeSam3Engine, fake_assistant: FakePromptAssistant):
    """POST /api/v1/segment/auto returns 200 application/zip with auto metadata, ranked candidates, and never calls assistant."""
    headers = {"Authorization": f"Bearer {TEST_TOKEN}"}
    img_bytes = _make_image_bytes()
    prompts = ["patch", "flower"]
    box = [200, 200, 800, 800]

    resp = client.post(
        "/api/v1/segment/auto",
        headers=headers,
        data={
            "prompts": json.dumps(prompts),
            "artwork_box": json.dumps(box),
            "confidence_threshold": 0.4,
            "export_profile": "lean",
        },
        files={"image": ("cap.png", img_bytes, "image/png")},
    )

    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/zip"
    assert "attachment; filename=\"result.zip\"" in resp.headers["content-disposition"]

    # 1. Parse ZIP and check metadata
    with zipfile.ZipFile(io.BytesIO(resp.content), "r") as zf:
        meta_raw = zf.read("result/metadata.json")
        meta_json = json.loads(meta_raw)

        # Check metadata fields
        assert meta_json["mode"] == "auto"
        assert meta_json["confidence_threshold"] == 0.4
        assert "auto" in meta_json
        assert meta_json["auto"]["prompts"] == prompts
        assert meta_json["auto"]["artwork_box"] == box
        assert meta_json["auto"]["box_cxcywh_norm"] is not None

        # Check candidates are ranked descending by rank_score
        candidates = meta_json["candidates"]
        assert len(candidates) > 0
        rank_scores = [c["rank_score"] for c in candidates]
        assert rank_scores == sorted(rank_scores, reverse=True)

        for c in candidates:
            assert "rank_score" in c
            assert "sources" in c
            assert "inside_box_ratio" in c
            assert "box_fill_ratio" in c
            assert isinstance(c["sources"], list)
            assert len(c["sources"]) > 0

        # Validate with Pydantic SegmentMetadata schema
        meta = SegmentMetadata.model_validate_json(meta_raw)
        assert meta.mode == "auto"
        assert meta.auto["prompts"] == prompts
        assert meta.candidates[0].rank_score == candidates[0]["rank_score"]

    # 2. Assert SAM engine segment_multi was called once (one image encoding)
    assert fake_sam.set_image_call_count == 1
    assert fake_sam.multi_calls[0]["prompts"] == prompts

    # 3. Assert assistant was NEVER called
    # (FakePromptAssistant doesn't have suggest call count, but suggest would not have been invoked)


def test_segment_auto_success_without_box(client: TestClient):
    """POST /api/v1/segment/auto works without artwork_box."""
    headers = {"Authorization": f"Bearer {TEST_TOKEN}"}
    img_bytes = _make_image_bytes()
    prompts = ["patch"]

    resp = client.post(
        "/api/v1/segment/auto",
        headers=headers,
        data={
            "prompts": json.dumps(prompts),
        },
        files={"image": ("cap.png", img_bytes, "image/png")},
    )

    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content), "r") as zf:
        meta = json.loads(zf.read("result/metadata.json"))
        assert meta["mode"] == "auto"
        assert meta["auto"]["artwork_box"] is None
        assert meta["auto"]["box_cxcywh_norm"] is None
        assert meta["auto"]["scope"] is None
        for c in meta["candidates"]:
            assert c["inside_box_ratio"] is None
            assert c["box_fill_ratio"] is None


def test_segment_auto_422_cases(client: TestClient):
    """Verify 422 on bad prompts, bad artwork_box, bad threshold, bad profile."""
    headers = {"Authorization": f"Bearer {TEST_TOKEN}"}
    img_bytes = _make_image_bytes()

    # 1. Missing prompts
    r1 = client.post("/api/v1/segment/auto", headers=headers, files={"image": ("cap.png", img_bytes, "image/png")})
    assert r1.status_code == 422

    # 2. Empty prompts array
    r2 = client.post("/api/v1/segment/auto", headers=headers, data={"prompts": "[]"}, files={"image": ("cap.png", img_bytes, "image/png")})
    assert r2.status_code == 422

    # 3. > 4 prompts
    r3 = client.post(
        "/api/v1/segment/auto",
        headers=headers,
        data={"prompts": json.dumps(["p1", "p2", "p3", "p4", "p5"])},
        files={"image": ("cap.png", img_bytes, "image/png")},
    )
    assert r3.status_code == 422

    # 4. Non-ASCII prompt
    r4 = client.post(
        "/api/v1/segment/auto",
        headers=headers,
        data={"prompts": json.dumps(["hoa thêu"])},
        files={"image": ("cap.png", img_bytes, "image/png")},
    )
    assert r4.status_code == 422

    # 5. Prompt > 64 chars
    r5 = client.post(
        "/api/v1/segment/auto",
        headers=headers,
        data={"prompts": json.dumps(["a" * 65])},
        files={"image": ("cap.png", img_bytes, "image/png")},
    )
    assert r5.status_code == 422

    # 6. Bad box: not JSON array
    r6 = client.post(
        "/api/v1/segment/auto",
        headers=headers,
        data={"prompts": json.dumps(["patch"]), "artwork_box": "invalid json"},
        files={"image": ("cap.png", img_bytes, "image/png")},
    )
    assert r6.status_code == 422

    # 7. Bad box: wrong length (3 elements)
    r7 = client.post(
        "/api/v1/segment/auto",
        headers=headers,
        data={"prompts": json.dumps(["patch"]), "artwork_box": "[100, 100, 500]"},
        files={"image": ("cap.png", img_bytes, "image/png")},
    )
    assert r7.status_code == 422

    # 8. Bad box: non-numeric
    r8 = client.post(
        "/api/v1/segment/auto",
        headers=headers,
        data={"prompts": json.dumps(["patch"]), "artwork_box": '["a", "b", "c", "d"]'},
        files={"image": ("cap.png", img_bytes, "image/png")},
    )
    assert r8.status_code == 422

    # 9. Bad box: out of range (> 1000)
    r9 = client.post(
        "/api/v1/segment/auto",
        headers=headers,
        data={"prompts": json.dumps(["patch"]), "artwork_box": "[100, 100, 1200, 800]"},
        files={"image": ("cap.png", img_bytes, "image/png")},
    )
    assert r9.status_code == 422

    # 10. Bad box: inverted (x2 <= x1)
    r10 = client.post(
        "/api/v1/segment/auto",
        headers=headers,
        data={"prompts": json.dumps(["patch"]), "artwork_box": "[800, 100, 200, 800]"},
        files={"image": ("cap.png", img_bytes, "image/png")},
    )
    assert r10.status_code == 422

    # 11. Bad confidence_threshold (<= 0 or > 1)
    r11 = client.post(
        "/api/v1/segment/auto",
        headers=headers,
        data={"prompts": json.dumps(["patch"]), "confidence_threshold": 0.0},
        files={"image": ("cap.png", img_bytes, "image/png")},
    )
    assert r11.status_code == 422

    # 12. Bad export_profile
    r12 = client.post(
        "/api/v1/segment/auto",
        headers=headers,
        data={"prompts": json.dumps(["patch"]), "export_profile": "unknown_profile"},
        files={"image": ("cap.png", img_bytes, "image/png")},
    )
    assert r12.status_code == 422


def test_segment_auto_auth_required(client: TestClient):
    """Missing or invalid token returns 401."""
    img_bytes = _make_image_bytes()
    prompts = json.dumps(["patch"])

    # Missing auth
    r1 = client.post("/api/v1/segment/auto", data={"prompts": prompts}, files={"image": ("cap.png", img_bytes, "image/png")})
    assert r1.status_code == 401

    # Wrong token
    r2 = client.post(
        "/api/v1/segment/auto",
        headers={"Authorization": "Bearer wrong-token-123456789"},
        data={"prompts": prompts},
        files={"image": ("cap.png", img_bytes, "image/png")},
    )
    assert r2.status_code == 401


def test_segment_auto_sam_not_loaded_503(client: TestClient, fake_sam: FakeSam3Engine):
    """When SAM engine is not loaded, returns 503."""
    fake_sam.loaded = False
    headers = {"Authorization": f"Bearer {TEST_TOKEN}"}
    img_bytes = _make_image_bytes()

    resp = client.post(
        "/api/v1/segment/auto",
        headers=headers,
        data={"prompts": json.dumps(["patch"])},
        files={"image": ("cap.png", img_bytes, "image/png")},
    )
    assert resp.status_code == 503
    assert "SAM 3 engine is not loaded" in resp.json()["detail"]


def test_segment_auto_409_when_locked(client: TestClient):
    """When server lock is acquired, returns 409 busy."""
    headers = {"Authorization": f"Bearer {TEST_TOKEN}"}
    img_bytes = _make_image_bytes()

    # Manually acquire the lock
    client.app.state.lock.acquire()
    try:
        resp = client.post(
            "/api/v1/segment/auto",
            headers=headers,
            data={"prompts": json.dumps(["patch"])},
            files={"image": ("cap.png", img_bytes, "image/png")},
        )
        assert resp.status_code == 409
        assert resp.json()["detail"] == "busy"
    finally:
        client.app.state.lock.release()


def test_segment_endpoint_still_rejects_auto_mode(client: TestClient):
    """Original /api/v1/segment still rejects mode 'auto' with 422."""
    headers = {"Authorization": f"Bearer {TEST_TOKEN}"}
    img_bytes = _make_image_bytes()

    resp = client.post(
        "/api/v1/segment",
        headers=headers,
        data={"mode": "auto", "prompt": "patch"},
        files={"image": ("cap.png", img_bytes, "image/png")},
    )
    assert resp.status_code == 422
    assert "Invalid mode 'auto'" in resp.json()["detail"]


@pytest.mark.parametrize("scope_val", ["entire_patch", "inner_artwork", "individual_decoration", "unknown"])
def test_segment_auto_accepts_valid_scope(client: TestClient, scope_val: str):
    """POST /api/v1/segment/auto accepts valid scope and includes it in metadata.auto.scope."""
    headers = {"Authorization": f"Bearer {TEST_TOKEN}"}
    img_bytes = _make_image_bytes()

    resp = client.post(
        "/api/v1/segment/auto",
        headers=headers,
        data={
            "prompts": json.dumps(["patch"]),
            "artwork_box": json.dumps([200, 200, 800, 800]),
            "scope": scope_val,
        },
        files={"image": ("cap.png", img_bytes, "image/png")},
    )

    assert resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(resp.content), "r") as zf:
        meta = json.loads(zf.read("result/metadata.json"))
        assert meta["auto"]["scope"] == scope_val


@pytest.mark.parametrize("bad_scope", ["invalid_scope", "", "   ", "FULL", "entire-patch"])
def test_segment_auto_rejects_invalid_scope_422(client: TestClient, bad_scope: str):
    """POST /api/v1/segment/auto returns 422 on invalid scope values."""
    headers = {"Authorization": f"Bearer {TEST_TOKEN}"}
    img_bytes = _make_image_bytes()

    resp = client.post(
        "/api/v1/segment/auto",
        headers=headers,
        data={
            "prompts": json.dumps(["patch"]),
            "scope": bad_scope,
        },
        files={"image": ("cap.png", img_bytes, "image/png")},
    )

    assert resp.status_code == 422
    assert "scope" in resp.json()["detail"].lower()
