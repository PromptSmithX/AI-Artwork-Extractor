"""Tests for tools/eval_auto_extract.py (no network)."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import tempfile
from typing import Any, Dict, List
import zipfile

import numpy as np
from PIL import Image
import pytest
import requests

from server_reference.fake_engines import FakeSam3Engine
from server_reference.image_export import build_result_zip
from server_reference.schemas import Mode
from tools.eval_auto_extract import (
    CSV_FIELDNAMES,
    CONFIG_KEYS,
    ConfigMetrics,
    build_arg_parser,
    dedupe_prompts,
    downscale_image,
    draw_vlm_box,
    extract_top1_from_zip,
    main,
    run_evaluation,
    sanitize_text,
)

SECRET_TOKEN = "SUPER_SECRET_TOKEN_XYZ_123456789"


@pytest.fixture
def tmp_path():
    """Custom tmp_path fixture using tempfile to avoid Windows permissions issues."""
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


def _create_dummy_image(path: Path, size: tuple[int, int] = (100, 80), color=(100, 150, 200)) -> None:
    """Create a dummy test image file."""
    img = Image.new("RGB", size, color=color)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def _build_fake_sam_zip(
    engine: FakeSam3Engine,
    prompt: str = "patch",
    mode: str = "text",
    artwork_box: list[int] | None = None,
    num_candidates: int = 2,
) -> bytes:
    """Build in-memory result.zip using FakeSam3Engine and build_result_zip."""
    img = Image.new("RGB", (200, 200), color=(120, 120, 120))
    if num_candidates == 0:
        seg_res = engine.segment(img, Mode.TEXT, prompt="nothing")
    else:
        seg_res = engine.segment(img, Mode.TEXT, prompt=prompt)

    candidate_extra = None
    auto_meta = None
    order_scores = None

    if mode == "auto":
        order_scores = np.array([0.96, 0.88][: len(seg_res.scores)], dtype=np.float32)
        candidate_extra = [
            {"rank_score": 0.96, "sources": [f"text:{prompt}"]},
            {"rank_score": 0.88, "sources": [f"text:{prompt}"]},
        ][: len(seg_res.scores)]
        auto_meta = {"prompts": [prompt], "artwork_box": artwork_box}

    return build_result_zip(
        img,
        seg_res,
        prompt=prompt,
        mode=mode,
        bbox_input=None,
        threshold=0.35,
        elapsed_ms=45,
        order_scores=order_scores,
        candidate_extra=candidate_extra,
        auto_meta=auto_meta,
    )


class MockHTTPResponse:
    """Mock requests.Response object."""

    def __init__(
        self,
        status_code: int = 200,
        json_data: Any = None,
        content: bytes = b"",
        headers: Dict[str, str] | None = None,
    ):
        self.status_code = status_code
        self._json_data = json_data
        self.content = content
        self.headers = headers or {}
        if json_data is not None and not content:
            self.content = json.dumps(json_data).encode("utf-8")
        self.text = self.content.decode("utf-8", errors="replace")

    def json(self):
        if self._json_data is not None:
            return self._json_data
        return json.loads(self.content.decode("utf-8"))


class MockSession(requests.Session):
    """Mock session intercepting HTTP POST calls without network."""

    def __init__(self):
        super().__init__()
        self.calls: List[Dict[str, Any]] = []
        self.engine = FakeSam3Engine()
        self.assistant_suggestion = {
            "sam_prompt": "embroidered patch",
            "alternative_prompts": ["patch", "badge"],
            "artwork_box": [150, 150, 850, 850],
            "needs_clarification": False,
        }
        self.sam_status_queue: Dict[str, List[int]] = {}
        self.assistant_status_queue: List[int] = []

    def post(self, url: str, **kwargs) -> MockHTTPResponse:
        self.calls.append({"url": url, **kwargs})
        headers = kwargs.get("headers", {})
        data = kwargs.get("data", {})

        # Verify Bearer token is passed in header
        auth = headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return MockHTTPResponse(401, json_data={"detail": "Unauthorized"})

        # Assistant Endpoint
        if "/api/v1/assistant/prompt" in url:
            if self.assistant_status_queue:
                status = self.assistant_status_queue.pop(0)
                if status != 200:
                    return MockHTTPResponse(status, json_data={"detail": "Assistant error"})
            return MockHTTPResponse(200, json_data=self.assistant_suggestion)

        # SAM text endpoint (/api/v1/segment)
        if "/api/v1/segment" in url and not url.endswith("/auto"):
            if "a_text" in self.sam_status_queue and self.sam_status_queue["a_text"]:
                status = self.sam_status_queue["a_text"].pop(0)
                if status != 200:
                    return MockHTTPResponse(status, json_data={"detail": "busy" if status == 409 else "err"})

            prompt = data.get("prompt", "patch")
            zip_bytes = _build_fake_sam_zip(self.engine, prompt=prompt, mode="text")
            return MockHTTPResponse(200, content=zip_bytes, headers={"Content-Type": "application/zip"})

        # SAM auto endpoint (/api/v1/segment/auto)
        if "/api/v1/segment/auto" in url:
            cfg_key = "b_box" if len(json.loads(data.get("prompts", "[]"))) == 1 else "c_multi"
            if cfg_key in self.sam_status_queue and self.sam_status_queue[cfg_key]:
                status = self.sam_status_queue[cfg_key].pop(0)
                if status != 200:
                    return MockHTTPResponse(status, json_data={"detail": "busy" if status == 409 else "err"})

            raw_prompts = json.loads(data.get("prompts", "[]"))
            p = raw_prompts[0] if raw_prompts else "patch"
            box = json.loads(data["artwork_box"]) if "artwork_box" in data else None
            zip_bytes = _build_fake_sam_zip(self.engine, prompt=p, mode="auto", artwork_box=box)
            return MockHTTPResponse(200, content=zip_bytes, headers={"Content-Type": "application/zip"})

        return MockHTTPResponse(404, json_data={"detail": "Not found"})


def test_dedupe_prompts():
    assert dedupe_prompts([]) == []
    assert dedupe_prompts(["patch", "patch", "logo"]) == ["patch", "logo"]
    assert dedupe_prompts(["  cat  ", "cat", "dog", ""]) == ["cat", "dog"]
    assert dedupe_prompts(["1", "2", "3", "4", "5", "6"]) == ["1", "2", "3", "4"]


def test_downscale_image():
    img_large = Image.new("RGB", (1600, 1200))
    down = downscale_image(img_large, max_side=768)
    assert max(down.size) == 768
    assert down.size == (768, 576)

    img_small = Image.new("RGB", (400, 300))
    down_small = downscale_image(img_small, max_side=768)
    assert down_small.size == (400, 300)


def test_draw_vlm_box():
    img = Image.new("RGB", (1000, 1000), color=(200, 200, 200))
    box = [200, 200, 800, 800]
    boxed = draw_vlm_box(img, box)
    assert boxed.size == (1000, 1000)
    # Check that pixel on the drawn border changed color
    arr_orig = np.array(img)
    arr_boxed = np.array(boxed)
    assert not np.array_equal(arr_orig, arr_boxed)


def test_eval_pipeline_happy_path(tmp_path: Path):
    """Comprehensive test: 2 images, assistant called once, 3 configs run, files created."""
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    _create_dummy_image(images_dir / "cap.jpg")
    _create_dummy_image(images_dir / "shirt.png")

    session = MockSession()
    results = run_evaluation(
        base_url="http://fake-colab-tunnel.internal",
        token=SECRET_TOKEN,
        images_dir=images_dir,
        out_dir=out_dir,
        threshold=0.35,
        session=session,
    )

    assert len(results) == 2

    # Check assistant was called exactly once per image (total 2 times)
    assistant_calls = [c for c in session.calls if "/api/v1/assistant/prompt" in c["url"]]
    assert len(assistant_calls) == 2

    # Check SAM endpoint calls: 3 configs per image = 6 total
    sam_text_calls = [c for c in session.calls if c["url"].endswith("/api/v1/segment")]
    assert len(sam_text_calls) == 2
    for c in sam_text_calls:
        assert c["data"]["mode"] == "text"
        assert c["data"]["prompt"] == "embroidered patch"
        assert c["data"]["confidence_threshold"] == "0.35"
        assert c["data"]["export_profile"] == "lean"

    sam_auto_calls = [c for c in session.calls if c["url"].endswith("/api/v1/segment/auto")]
    assert len(sam_auto_calls) == 4  # 2 for b_box, 2 for c_multi

    # Check b_box calls
    b_calls = [c for c in sam_auto_calls if json.loads(c["data"]["prompts"]) == ["embroidered patch"]]
    assert len(b_calls) == 2
    for c in b_calls:
        assert "artwork_box" in c["data"]
        assert json.loads(c["data"]["artwork_box"]) == [150, 150, 850, 850]

    # Check c_multi calls (deduped [sam_prompt] + alt_prompts)
    c_calls = [c for c in sam_auto_calls if len(json.loads(c["data"]["prompts"])) > 1]
    assert len(c_calls) == 2
    for c in c_calls:
        prompts = json.loads(c["data"]["prompts"])
        assert prompts == ["embroidered patch", "patch", "badge"]
        assert "artwork_box" in c["data"]

    # Verify written files on disk
    assert (out_dir / "results.csv").is_file()
    assert (out_dir / "index.html").is_file()

    for stem in ["cap", "shirt"]:
        stem_dir = out_dir / stem
        assert stem_dir.is_dir()
        assert (stem_dir / "original.png").is_file()
        assert (stem_dir / "vlm_box.png").is_file()
        assert (stem_dir / "a_text.png").is_file()
        assert (stem_dir / "b_box.png").is_file()
        assert (stem_dir / "c_multi.png").is_file()
        # Aliases
        assert (stem_dir / "a.png").is_file()
        assert (stem_dir / "b.png").is_file()
        assert (stem_dir / "c.png").is_file()

    # Verify CSV schema and contents
    with open(out_dir / "results.csv", mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == CSV_FIELDNAMES
        rows = list(reader)
        assert len(rows) == 2
        for r in rows:
            assert r["sam_prompt"] == "embroidered patch"
            assert json.loads(r["alternative_prompts"]) == ["patch", "badge"]
            assert json.loads(r["artwork_box"]) == [150, 150, 850, 850]
            assert r["needs_clarification"] == "False"
            # Metrics
            assert int(r["a_text_num_candidates"]) > 0
            assert float(r["a_text_top1_score"]) > 0
            assert int(r["b_box_num_candidates"]) > 0
            assert float(r["c_multi_top1_rank_score"]) > 0
            # User judgment columns empty
            assert r["a_ok"] == ""
            assert r["b_ok"] == ""
            assert r["c_ok"] == ""

    # Verify HTML contents
    html_text = (out_dir / "index.html").read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert "downloadCSV" in html_text
    assert 'data-config="a"' in html_text
    assert 'data-config="b"' in html_text
    assert 'data-config="c"' in html_text
    assert "cap.jpg" in html_text
    assert "shirt.png" in html_text


def test_artwork_box_omitted_when_null(tmp_path: Path):
    """When suggestion has artwork_box=None, SAM auto requests must omit artwork_box."""
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    _create_dummy_image(images_dir / "nobox.jpg")

    session = MockSession()
    session.assistant_suggestion = {
        "sam_prompt": "patch",
        "alternative_prompts": ["logo"],
        "artwork_box": None,
        "needs_clarification": False,
    }

    run_evaluation(
        base_url="http://fake-colab-tunnel.internal",
        token=SECRET_TOKEN,
        images_dir=images_dir,
        out_dir=out_dir,
        session=session,
    )

    # Check that no auto request included artwork_box
    sam_auto_calls = [c for c in session.calls if c["url"].endswith("/api/v1/segment/auto")]
    assert len(sam_auto_calls) == 2
    for c in sam_auto_calls:
        assert "artwork_box" not in c["data"]

    # Check vlm_box.png was not generated
    assert not (out_dir / "nobox" / "vlm_box.png").exists()
    assert (out_dir / "nobox" / "original.png").exists()


def test_needs_clarification_skips_segmentation(tmp_path: Path):
    """When needs_clarification=True, assistant is called once and SAM configs are skipped."""
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    _create_dummy_image(images_dir / "clarify.jpg")

    session = MockSession()
    session.assistant_suggestion = {
        "sam_prompt": "cap patch",
        "alternative_prompts": [],
        "artwork_box": None,
        "needs_clarification": True,
    }

    results = run_evaluation(
        base_url="http://fake-colab-tunnel.internal",
        token=SECRET_TOKEN,
        images_dir=images_dir,
        out_dir=out_dir,
        session=session,
    )

    assert len(results) == 1
    assert results[0].needs_clarification is True

    # Check only assistant was called; zero SAM calls
    assert len(session.calls) == 1
    assert "/api/v1/assistant/prompt" in session.calls[0]["url"]

    # Verify CSV recorded skip
    with open(out_dir / "results.csv", mode="r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        assert len(rows) == 1
        assert rows[0]["needs_clarification"] == "True"
        assert "Skipped" in rows[0]["a_text_error"]
        assert rows[0]["a_text_num_candidates"] == "0"


def test_empty_sam_prompt_skips_segmentation(tmp_path: Path):
    """When sam_prompt is empty, SAM configs are skipped."""
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    _create_dummy_image(images_dir / "noprompt.png")

    session = MockSession()
    session.assistant_suggestion = {
        "sam_prompt": "",
        "alternative_prompts": ["some alternate"],
        "artwork_box": None,
        "needs_clarification": False,
    }

    run_evaluation(
        base_url="http://fake-colab-tunnel.internal",
        token=SECRET_TOKEN,
        images_dir=images_dir,
        out_dir=out_dir,
        session=session,
    )

    # Only assistant call was made
    assert len(session.calls) == 1
    assert "/api/v1/assistant/prompt" in session.calls[0]["url"]


def test_409_retried_for_sam_only_never_assistant(tmp_path: Path):
    """409 busy is retried up to 3 times for SAM requests, but NEVER for assistant."""
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    _create_dummy_image(images_dir / "busy_test.jpg")

    session = MockSession()
    # Queue assistant to return 409
    session.assistant_status_queue = [409]

    # Track sleep calls
    sleep_calls: List[float] = []

    def mock_sleep(secs: float):
        sleep_calls.append(secs)

    # Run with assistant returning 409
    run_evaluation(
        base_url="http://fake-colab-tunnel.internal",
        token=SECRET_TOKEN,
        images_dir=images_dir,
        out_dir=out_dir,
        session=session,
        retry_delay_s=0.01,
        sleep_fn=mock_sleep,
    )

    # Assistant must NOT be retried (exactly 1 call)
    asst_calls = [c for c in session.calls if "/api/v1/assistant/prompt" in c["url"]]
    assert len(asst_calls) == 1
    assert len(sleep_calls) == 0  # No sleep triggered for assistant

    # Now test SAM retrying 409: assistant succeeds, SAM a_text returns 409 twice then 200
    session_sam = MockSession()
    session_sam.sam_status_queue["a_text"] = [409, 409]  # 2 busy responses, then 200 on 3rd attempt
    sleep_calls.clear()

    run_evaluation(
        base_url="http://fake-colab-tunnel.internal",
        token=SECRET_TOKEN,
        images_dir=images_dir,
        out_dir=out_dir,
        session=session_sam,
        retry_delay_s=0.01,
        sleep_fn=mock_sleep,
    )

    # SAM a_text should have 3 attempts (1 initial + 2 retries)
    sam_a_calls = [c for c in session_sam.calls if c["url"].endswith("/api/v1/segment")]
    assert len(sam_a_calls) == 3
    assert len(sleep_calls) == 2


def test_token_never_appears_in_any_written_file(tmp_path: Path):
    """Verify that the token NEVER leaks into CSV, HTML, logs, or error text."""
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    _create_dummy_image(images_dir / "secret_check.jpg")

    secret_key = "TOP_SECRET_AUTH_KEY_NEVER_LEAK_987654321"

    session = MockSession()
    # Inject error text that intentionally echoes something
    session.assistant_suggestion = {
        "sam_prompt": f"patch {secret_key}",  # Server returning malicious echo
        "alternative_prompts": ["alt"],
        "artwork_box": [100, 100, 500, 500],
        "needs_clarification": False,
    }

    run_evaluation(
        base_url="http://fake-colab-tunnel.internal",
        token=secret_key,
        images_dir=images_dir,
        out_dir=out_dir,
        session=session,
    )

    # Traverse all files in out_dir and ensure secret_key is not present anywhere
    for p in out_dir.rglob("*"):
        if p.is_file():
            content_bytes = p.read_bytes()
            assert secret_key.encode("utf-8") not in content_bytes, f"Token leaked in {p}"


def test_token_from_env_var(monkeypatch, tmp_path: Path):
    """Test reading token from AAE_TOKEN environment variable when --token is omitted."""
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    _create_dummy_image(images_dir / "env_img.jpg")

    monkeypatch.setenv("AAE_TOKEN", "ENV_PROVIDED_BEARER_TOKEN")

    session = MockSession()
    monkeypatch.setattr("tools.eval_auto_extract.requests.Session", lambda: session)

    ret = main([
        "--base-url", "http://fake-colab-tunnel.internal",
        "--images", str(images_dir),
        "--out", str(out_dir),
    ])
    assert ret == 0
    assert len(session.calls) > 0
    assert session.calls[0]["headers"]["Authorization"] == "Bearer ENV_PROVIDED_BEARER_TOKEN"


def test_cli_missing_token_fails(monkeypatch, tmp_path: Path, capsys):
    """CLI fails gracefully if token is missing from both --token and AAE_TOKEN."""
    monkeypatch.delenv("AAE_TOKEN", raising=False)
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    images_dir.mkdir()

    ret = main([
        "--base-url", "http://fake-colab-tunnel.internal",
        "--images", str(images_dir),
        "--out", str(out_dir),
    ])
    assert ret == 1
    err = capsys.readouterr().err
    assert "Bearer token must be provided" in err


def test_cli_limit_parameter(tmp_path: Path):
    """Verify --limit correctly caps the number of evaluated images."""
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    for i in range(5):
        _create_dummy_image(images_dir / f"img_{i:02d}.jpg")

    session = MockSession()
    results = run_evaluation(
        base_url="http://fake-colab-tunnel.internal",
        token=SECRET_TOKEN,
        images_dir=images_dir,
        out_dir=out_dir,
        limit=2,
        session=session,
    )

    assert len(results) == 2
    assert results[0].image_name == "img_00.jpg"
    assert results[1].image_name == "img_01.jpg"


def test_c_multi_payload_dedupe_and_max_4(tmp_path: Path):
    """Verify that c_multi prompts are deduped, capped at 4, and properly JSON-encoded."""
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    _create_dummy_image(images_dir / "multitest.png")

    session = MockSession()
    session.assistant_suggestion = {
        "sam_prompt": "patch",
        "alternative_prompts": ["patch", "embroidery", "badge", "crest", "logo", "insignia"],
        "artwork_box": [100, 100, 900, 900],
        "needs_clarification": False,
    }

    run_evaluation(
        base_url="http://fake-colab-tunnel.internal",
        token=SECRET_TOKEN,
        images_dir=images_dir,
        out_dir=out_dir,
        session=session,
    )

    c_calls = [
        c for c in session.calls
        if c["url"].endswith("/api/v1/segment/auto") and len(json.loads(c["data"].get("prompts", "[]"))) > 1
    ]
    assert len(c_calls) == 1
    prompts_sent = json.loads(c_calls[0]["data"]["prompts"])
    assert prompts_sent == ["patch", "embroidery", "badge", "crest"]
    assert len(prompts_sent) == 4


def test_sam_409_exceeded_retries_records_error(tmp_path: Path):
    """When SAM returns 409 persistently, it retries 3 times then records error without crashing."""
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    _create_dummy_image(images_dir / "always_busy.jpg")

    session = MockSession()
    # a_text returns 409 for 10 attempts
    session.sam_status_queue["a_text"] = [409] * 10

    results = run_evaluation(
        base_url="http://fake-colab-tunnel.internal",
        token=SECRET_TOKEN,
        images_dir=images_dir,
        out_dir=out_dir,
        session=session,
        retry_delay_s=0.001,
    )

    assert len(results) == 1
    assert "HTTP 409" in results[0].configs["a_text"].error
    assert "after 3 retries" in results[0].configs["a_text"].error
    # But b_box and c_multi still ran
    assert results[0].configs["b_box"].num_candidates > 0


def test_extract_top1_zero_candidates():
    """Verify handling when ZIP has num_candidates=0."""
    engine = FakeSam3Engine()
    zip_bytes = _build_fake_sam_zip(engine, prompt="nothing", mode="text", num_candidates=0)
    with tempfile.TemporaryDirectory() as d:
        out_path = Path(d) / "cand.png"
        metrics = extract_top1_from_zip(zip_bytes, out_path)
        assert metrics.num_candidates == 0
        assert metrics.top1_score == ""
        assert not out_path.exists()
        assert metrics.error == ""


def test_extract_top1_corrupted_zip():
    """Verify handling of invalid or corrupted ZIP bytes."""
    with tempfile.TemporaryDirectory() as d:
        out_path = Path(d) / "cand.png"
        metrics = extract_top1_from_zip(b"not a valid zip", out_path)
        assert "Bad ZIP" in metrics.error


def test_run_evaluation_with_scope(tmp_path: Path):
    """Evaluation extracts scope from assistant, sends it to b_box and c_multi, and includes in CSV/HTML."""
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    _create_dummy_image(images_dir / "cap.png")

    session = MockSession()
    session.assistant_suggestion = {
        "sam_prompt": "embroidered patch",
        "alternative_prompts": ["patch"],
        "artwork_box": [150, 150, 850, 850],
        "needs_clarification": False,
        "scope": "inner_artwork",
    }

    results = run_evaluation(
        base_url="http://fake-colab-tunnel.internal",
        token=SECRET_TOKEN,
        images_dir=images_dir,
        out_dir=out_dir,
        session=session,
    )

    assert len(results) == 1
    assert results[0].scope == "inner_artwork"

    # Verify b_box and c_multi calls include scope
    auto_calls = [c for c in session.calls if c["url"].endswith("/api/v1/segment/auto")]
    assert len(auto_calls) == 2
    for c in auto_calls:
        assert c["data"].get("scope") == "inner_artwork"

    # Verify CSV has scope
    with open(out_dir / "results.csv", mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        assert len(rows) == 1
        assert rows[0]["scope"] == "inner_artwork"

    # Verify HTML contact sheet has scope
    html_text = (out_dir / "index.html").read_text(encoding="utf-8")
    assert "inner_artwork" in html_text


def test_run_evaluation_reuse_results(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    """--reuse-results: assistant endpoint never called, configs use reused prompts/box/scope, missing images skipped."""
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    _create_dummy_image(images_dir / "item1.png")
    _create_dummy_image(images_dir / "missing_from_csv.png")

    # Create previous results.csv containing only item1.png
    prev_csv_path = tmp_path / "previous_results.csv"
    with open(prev_csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerow({
            "image": "item1.png",
            "sam_prompt": "reused emblem",
            "alternative_prompts": json.dumps(["crest", "shield"]),
            "artwork_box": json.dumps([220, 220, 780, 780]),
            "needs_clarification": "False",
            "scope": "individual_decoration",
            "a_text_num_candidates": "2",
            "a_text_top1_score": "0.95",
            "a_text_top1_rank_score": "",
            "a_text_top1_sources": "reused emblem",
            "a_text_elapsed_ms": "30",
            "a_text_error": "",
            "b_box_num_candidates": "2",
            "b_box_top1_score": "0.95",
            "b_box_top1_rank_score": "0.95",
            "b_box_top1_sources": "reused emblem",
            "b_box_elapsed_ms": "35",
            "b_box_error": "",
            "c_multi_num_candidates": "2",
            "c_multi_top1_score": "0.95",
            "c_multi_top1_rank_score": "0.95",
            "c_multi_top1_sources": "reused emblem",
            "c_multi_elapsed_ms": "40",
            "c_multi_error": "",
            "a_ok": "",
            "b_ok": "",
            "c_ok": "",
        })

    session = MockSession()
    # If assistant is called, fail the test immediately by putting a non-200 queue or check call count
    import logging
    with caplog.at_level(logging.INFO):
        results = run_evaluation(
            base_url="http://fake-colab-tunnel.internal",
            token=SECRET_TOKEN,
            images_dir=images_dir,
            out_dir=out_dir,
            session=session,
            reuse_results=prev_csv_path,
        )

    # 1. Assert assistant was NEVER called
    assistant_calls = [c for c in session.calls if "assistant" in c["url"]]
    assert len(assistant_calls) == 0

    # 2. Missing image 'missing_from_csv.png' was skipped with a log line
    assert any("missing_from_csv.png" in record.message and "missing" in record.message for record in caplog.records)
    # Only item1.png was evaluated
    assert len(results) == 1
    assert results[0].image_name == "item1.png"

    # 3. Reused prompt, box, and scope were used in SAM calls
    a_call = next(c for c in session.calls if c["url"].endswith("/api/v1/segment"))
    assert a_call["data"]["prompt"] == "reused emblem"

    auto_calls = [c for c in session.calls if c["url"].endswith("/api/v1/segment/auto")]
    assert len(auto_calls) == 2
    for c in auto_calls:
        assert json.loads(c["data"]["artwork_box"]) == [220, 220, 780, 780]
        assert c["data"]["scope"] == "individual_decoration"

    # 4. Results CSV and HTML contain item1 with reused scope
    with open(out_dir / "results.csv", mode="r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        assert len(rows) == 1
        assert rows[0]["image"] == "item1.png"
        assert rows[0]["sam_prompt"] == "reused emblem"
        assert rows[0]["scope"] == "individual_decoration"

    html_text = (out_dir / "index.html").read_text(encoding="utf-8")
    assert "individual_decoration" in html_text
    assert "reused emblem" in html_text

