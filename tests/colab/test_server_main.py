"""Unit tests for colab/server_main.py helper functions.

Tests run on CPU without requiring GPU, torch, or external network access.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import threading
from typing import Any
from unittest.mock import MagicMock, mock_open, patch

import pytest

from colab.server_main import (
    build_assistant,
    build_matting_engine,
    make_before_matting_hook,
    parse_tunnel_url_from_text,
    prefetch_matting_weights,
    start_cloudflared,
    start_uvicorn,
    stop_server_and_tunnel,
)
from server_reference.errors import PromptAssistantUnavailable


def test_parse_tunnel_url_from_text() -> None:
    """Test extracting https://*.trycloudflare.com from log text."""
    sample_log = (
        "2026-11-16T08:00:00Z INF Starting tunnel\n"
        "2026-11-16T08:00:02Z INF Your quick Tunnel has been created! Visit it at "
        "https://random-word-subdomain.trycloudflare.com\n"
        "2026-11-16T08:00:03Z INF Registered tunnel connection"
    )
    url = parse_tunnel_url_from_text(sample_log)
    assert url == "https://random-word-subdomain.trycloudflare.com"

    # No match case
    assert parse_tunnel_url_from_text("no tunnel url here") is None
    assert parse_tunnel_url_from_text("") is None


def test_stop_server_and_tunnel_with_none() -> None:
    """stop_server_and_tunnel should not raise when arguments are None."""
    stop_server_and_tunnel(server=None, tunnel_proc=None)


def test_stop_server_and_tunnel_terminates_proc_and_signals_server() -> None:
    """Verify tunnel proc is terminated, log file closed, and server.should_exit is set to True."""
    mock_proc = MagicMock(spec=subprocess.Popen)
    mock_log = MagicMock()
    mock_log.closed = False
    mock_proc.log_file = mock_log
    mock_server = MagicMock()
    mock_server.should_exit = False

    stop_server_and_tunnel(server=mock_server, tunnel_proc=mock_proc)

    mock_proc.terminate.assert_called_once()
    mock_proc.wait.assert_called_once_with(timeout=5)
    mock_log.close.assert_called_once()
    assert mock_server.should_exit is True


def test_stop_server_and_tunnel_joins_thread() -> None:
    """Verify uvicorn thread is joined when passed to stop_server_and_tunnel."""
    mock_server = MagicMock()
    mock_server.should_exit = False
    mock_thread = MagicMock(spec=threading.Thread)
    mock_thread.is_alive.return_value = True

    stop_server_and_tunnel(server=mock_server, thread=mock_thread, timeout=10.0)

    assert mock_server.should_exit is True
    mock_thread.is_alive.assert_called_once()
    mock_thread.join.assert_called_once_with(timeout=10.0)


def test_stop_server_and_tunnel_kills_on_timeout() -> None:
    """If process does not terminate within timeout, kill should be called."""
    mock_proc = MagicMock(spec=subprocess.Popen)
    mock_proc.wait.side_effect = subprocess.TimeoutExpired(cmd="tunnel", timeout=5)

    stop_server_and_tunnel(server=None, tunnel_proc=mock_proc)

    mock_proc.terminate.assert_called_once()
    mock_proc.kill.assert_called_once()


def test_build_assistant_disabled() -> None:
    """When enabled=False, assistant should not call load()."""
    with patch("server_reference.qwen_prompt_assistant.QwenPromptAssistant.load") as mock_load:
        assistant = build_assistant(enabled=False)
        assert assistant.enabled is False
        mock_load.assert_not_called()


def test_build_assistant_cleans_cache_before_load() -> None:
    """Verify gc.collect is invoked before assistant is loaded."""
    with patch("gc.collect") as mock_gc, \
         patch("server_reference.qwen_prompt_assistant.QwenPromptAssistant.load"):
        assistant = build_assistant(enabled=True)
        assert assistant is not None
        mock_gc.assert_called()


def test_build_assistant_handles_unavailable_gracefully() -> None:
    """When assistant.load() raises PromptAssistantUnavailable, function does not crash."""
    with patch("server_reference.qwen_prompt_assistant.QwenPromptAssistant.load") as mock_load:
        mock_load.side_effect = PromptAssistantUnavailable("Insufficient VRAM on device")
        assistant = build_assistant(enabled=True)
        assert assistant is not None
        mock_load.assert_called_once()


def test_build_assistant_default_max_new_tokens() -> None:
    """build_assistant default yields max_new_tokens == 448."""
    assistant = build_assistant(enabled=False)
    assert assistant.max_new_tokens == 448


def test_build_assistant_honours_explicit_max_new_tokens() -> None:
    """build_assistant honours explicit max_new_tokens parameter."""
    assistant = build_assistant(enabled=False, max_new_tokens=256)
    assert assistant.max_new_tokens == 256


def test_server_main_source_has_no_hardcoded_160() -> None:
    """Repo-wide guard test that server_main.py source does not contain max_new_tokens=160."""
    server_main_path = Path(__file__).resolve().parent.parent.parent / "colab" / "server_main.py"
    source = server_main_path.read_text(encoding="utf-8")
    assert "max_new_tokens=160" not in source


def test_start_cloudflared_download_failure() -> None:
    """Verify clear RuntimeError when cloudflared binary download fails."""
    nonexistent_bin = "/dummy/nonexistent/cloudflared_fail_bin"
    with patch("urllib.request.urlretrieve", side_effect=Exception("Network down")):
        with pytest.raises(RuntimeError, match="Failed to download cloudflared binary"):
            start_cloudflared(binary_path=nonexistent_bin, timeout=1.0)


def test_start_cloudflared_rerun_safe_stops_existing_proc() -> None:
    """Verify existing_proc is terminated when re-running start_cloudflared."""
    mock_old_proc = MagicMock()
    mock_new_proc = MagicMock()
    mock_new_proc.poll.return_value = None
    dummy_bin = "fake_cloudflared"

    with patch("os.path.exists", return_value=True), \
         patch("subprocess.Popen", return_value=mock_new_proc), \
         patch("builtins.open", mock_open(read_data="https://test.trycloudflare.com")):
        proc, url = start_cloudflared(
            binary_path=dummy_bin,
            timeout=2.0,
            existing_proc=mock_old_proc,
        )
        mock_old_proc.terminate.assert_called_once()
        assert url == "https://test.trycloudflare.com"
        assert hasattr(proc, "log_file")


def test_build_matting_engine_disabled() -> None:
    """When enabled=False, build_matting_engine returns None."""
    engine = build_matting_engine(
        enabled=False,
        model_id="hustvl/vitmatte-small-composition-1k",
        max_side=1536,
        device="cuda",
    )
    assert engine is None


def test_build_matting_engine_lazy_not_loaded() -> None:
    """When enabled=True, MattingEngine is built but NEVER loaded."""
    engine = build_matting_engine(
        enabled=True,
        model_id="hustvl/vitmatte-small-composition-1k",
        max_side=1536,
        device="cpu",
    )
    assert engine is not None
    assert engine.loaded is False
    assert engine.model_id == "hustvl/vitmatte-small-composition-1k"
    assert engine.max_side == 1536
    assert engine.device == "cpu"


def test_prefetch_matting_weights() -> None:
    """prefetch_matting_weights delegates to huggingface_hub.snapshot_download."""
    with patch("huggingface_hub.snapshot_download") as mock_download:
        prefetch_matting_weights("hustvl/vitmatte-small-composition-1k")
        mock_download.assert_called_once_with(repo_id="hustvl/vitmatte-small-composition-1k")


def test_make_before_matting_hook_sufficient_vram() -> None:
    """When free VRAM >= threshold, assistant is not unloaded."""
    mock_assistant = MagicMock()
    mock_assistant.loaded = True

    hook = make_before_matting_hook(
        assistant=mock_assistant,
        min_free_vram_gb=1.5,
        free_vram_fn=lambda: 2.0,
    )
    hook()
    mock_assistant.unload.assert_not_called()


def test_make_before_matting_hook_low_vram_unloads_assistant() -> None:
    """When free VRAM < threshold and assistant is loaded, assistant.unload() is called and logged."""
    mock_assistant = MagicMock()
    mock_assistant.loaded = True
    mock_logger = MagicMock()

    hook = make_before_matting_hook(
        assistant=mock_assistant,
        min_free_vram_gb=1.5,
        free_vram_fn=lambda: 1.0,
        logger=mock_logger,
    )
    hook()
    mock_assistant.unload.assert_called_once()
    mock_logger.info.assert_called_once()


def test_make_before_matting_hook_low_vram_assistant_not_loaded() -> None:
    """When assistant is not loaded, hook does not call unload()."""
    mock_assistant = MagicMock()
    mock_assistant.loaded = False

    hook = make_before_matting_hook(
        assistant=mock_assistant,
        min_free_vram_gb=1.5,
        free_vram_fn=lambda: 0.8,
    )
    hook()
    mock_assistant.unload.assert_not_called()


def test_make_before_matting_hook_tuple_mem_info() -> None:
    """free_vram_fn returning (free_bytes, total_bytes) is converted correctly."""
    mock_assistant = MagicMock()
    mock_assistant.loaded = True

    hook = make_before_matting_hook(
        assistant=mock_assistant,
        min_free_vram_gb=1.5,
        free_vram_fn=lambda: (int(1.0 * 1024**3), 16 * 1024**3),
    )
    hook()
    mock_assistant.unload.assert_called_once()


def test_make_before_matting_hook_none_assistant_safe() -> None:
    """When assistant is None, hook completes safely without crashing."""
    hook = make_before_matting_hook(
        assistant=None,
        min_free_vram_gb=1.5,
        free_vram_fn=lambda: 0.5,
    )
    hook()  # Should not raise


def test_make_before_matting_hook_no_cuda_no_op() -> None:
    """When free_vram_fn is None and CUDA is unavailable, hook is a safe no-op."""
    mock_assistant = MagicMock()
    mock_assistant.loaded = True

    hook = make_before_matting_hook(
        assistant=mock_assistant,
        min_free_vram_gb=1.5,
        free_vram_fn=None,
    )
    hook()
    mock_assistant.unload.assert_not_called()


def test_start_uvicorn_attaches_single_file_handler_on_rerun() -> None:
    """start_uvicorn with a tmp log_file attaches exactly one handler even when called twice."""
    import logging
    import os
    import tempfile

    target_names = ["uvicorn", "uvicorn.error", "uvicorn.access", "server_reference"]
    mock_app = MagicMock()
    mock_resp = MagicMock()
    mock_resp.status_code = 200

    with tempfile.TemporaryDirectory() as tmp_dir:
        log_path = os.path.join(tmp_dir, "server.log")

        try:
            with patch("uvicorn.Server") as mock_server_cls, \
                 patch("threading.Thread") as mock_thread_cls, \
                 patch("requests.get", return_value=mock_resp):

                mock_server_cls.return_value = MagicMock()
                mock_thread_cls.return_value = MagicMock()

                # First call
                s1, t1 = start_uvicorn(mock_app, log_file=log_path)
                assert s1 is not None

                # Verify handler attached to all 4 loggers and level is INFO
                for name in target_names:
                    lg = logging.getLogger(name)
                    matching = [
                        h for h in lg.handlers
                        if isinstance(h, logging.FileHandler)
                        and getattr(h, "baseFilename", None)
                        and os.path.abspath(h.baseFilename) == os.path.abspath(log_path)
                    ]
                    assert len(matching) == 1
                    assert matching[0].level == logging.INFO
                    assert matching[0].encoding.lower() == "utf-8"
                    assert "%(asctime)s" in matching[0].formatter._fmt

                assert logging.getLogger("server_reference").level == logging.INFO

                # Second call (re-run)
                s2, t2 = start_uvicorn(mock_app, log_file=log_path)
                assert s2 is not None

                # Verify still exactly one handler on each logger (no duplicates)
                for name in target_names:
                    lg = logging.getLogger(name)
                    matching = [
                        h for h in lg.handlers
                        if isinstance(h, logging.FileHandler)
                        and getattr(h, "baseFilename", None)
                        and os.path.abspath(h.baseFilename) == os.path.abspath(log_path)
                    ]
                    assert len(matching) == 1
        finally:
            # Cleanup handlers and close file so Windows tmp dir can be cleaned up
            for name in target_names:
                lg = logging.getLogger(name)
                for h in list(lg.handlers):
                    if (
                        isinstance(h, logging.FileHandler)
                        and getattr(h, "baseFilename", None)
                        and os.path.abspath(h.baseFilename) == os.path.abspath(log_path)
                    ):
                        lg.removeHandler(h)
                        h.close()


