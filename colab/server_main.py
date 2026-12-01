"""Colab server runner and helper utilities for AI Artwork Extractor.

Performs engine setup, app creation, background uvicorn server startup,
and Cloudflare Quick Tunnel exposure.
"""
from __future__ import annotations

import gc
import logging
import os
import re
import subprocess
import threading
import time
import urllib.request
from typing import Any, Callable, Optional, Tuple

logger = logging.getLogger("colab.server_main")


def build_sam_engine(
    device: str = "cuda",
    confidence_threshold: float = 0.35,
) -> Any:
    """Build and load Sam3Engine onto target device.

    Imports sam3 lazily so CPU/non-GPU test environments can import server_main.
    """
    from server_reference.sam3_engine import Sam3Engine

    engine = Sam3Engine(device=device, confidence_threshold=confidence_threshold)
    engine.load()
    return engine


def build_assistant(
    model_id: str = "Qwen/Qwen3-VL-4B-Instruct",
    enabled: bool = True,
    min_free_vram_gb: float = 5.0,
    device: str = "cuda",
    max_new_tokens: int = 448,
) -> Any:
    """Build and optionally load QwenPromptAssistant in 4-bit mode.

    Cleans GPU cache before measuring VRAM and loading, so previous SAM inference
    does not cause spurious VRAM check failures.
    """
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()

    from server_reference.errors import PromptAssistantUnavailable
    from server_reference.qwen_prompt_assistant import QwenPromptAssistant

    assistant = QwenPromptAssistant(
        model_id=model_id,
        enabled=enabled,
        min_free_vram_gb=min_free_vram_gb,
        max_image_side=768,
        max_new_tokens=max_new_tokens,
        device=device,
    )
    if enabled:
        try:
            assistant.load()
        except PromptAssistantUnavailable as err:
            logger.warning("Prompt assistant unavailable: %s", err)
        except Exception as err:
            logger.warning("Unexpected error loading assistant: %s", err)
    return assistant


def build_matting_engine(
    enabled: bool,
    model_id: str,
    max_side: int | None,
    device: str = "cuda",
) -> Any:
    """Build a MattingEngine without loading weights.

    Returns None when enabled is False.
    NEVER calls engine.load() — loading is deferred until first explicit refine request.
    """
    if not enabled:
        return None
    from server_reference.postprocess.matting_engine import MattingEngine

    return MattingEngine(
        model_id=model_id,
        device=device,
        max_side=max_side,
    )


def prefetch_matting_weights(model_id: str) -> None:
    """Download matting model weights to Hugging Face cache so lazy load does not download in-request.

    Imports huggingface_hub lazily.
    """
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=model_id)


def make_before_matting_hook(
    assistant: Any,
    *,
    min_free_vram_gb: float,
    free_vram_fn: Optional[Callable[[], Any]] = None,
    logger: Optional[logging.Logger] = None,
) -> Callable[[], None]:
    """Create a before_matting hook enforcing VRAM policy per brief §3.6.

    If free VRAM is below threshold and the assistant is loaded, unloads the assistant
    and logs it. Never touches SAM 3. Calls torch.cuda.empty_cache() afterwards when available.
    """
    hook_logger = logger or logging.getLogger("colab.server_main")

    def _hook() -> None:
        free_gb: Optional[float] = None
        if free_vram_fn is not None:
            try:
                res = free_vram_fn()
                if res is not None:
                    if isinstance(res, (tuple, list)):
                        free_gb = float(res[0]) / (1024 ** 3)
                    elif isinstance(res, (int, float)):
                        free_gb = float(res) / (1024 ** 3) if res > 1024 else float(res)
            except Exception as err:
                hook_logger.warning("Error measuring free VRAM from free_vram_fn: %s", err)
                return
        else:
            try:
                import torch

                if not torch.cuda.is_available():
                    return  # No-op when CUDA is unavailable
                free_bytes, _ = torch.cuda.mem_get_info()
                free_gb = float(free_bytes) / (1024 ** 3)
            except Exception:
                return  # No-op

        if free_gb is not None and free_gb < min_free_vram_gb:
            if assistant is not None and getattr(assistant, "loaded", False):
                try:
                    assistant.unload()
                    hook_logger.info(
                        "Free VRAM (%.2f GB) below threshold (%.2f GB); unloaded prompt assistant.",
                        free_gb,
                        min_free_vram_gb,
                    )
                except Exception as err:
                    hook_logger.warning("Failed to unload prompt assistant: %s", err)

            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    return _hook


def start_uvicorn(
    app: Any,
    host: str = "127.0.0.1",
    port: int = 8000,
    timeout: float = 30.0,
    log_file: str | None = "/content/server.log",
) -> Tuple[Any, threading.Thread]:
    """Start uvicorn server in a daemon background thread and wait for /health response."""
    import requests
    import uvicorn

    config = uvicorn.Config(
        app=app,
        host=host,
        port=port,
        log_level="info",
        loop="asyncio",
    )

    if log_file:
        log_path = os.path.abspath(log_file)
        log_dir = os.path.dirname(log_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

        target_loggers = [
            logging.getLogger("uvicorn"),
            logging.getLogger("uvicorn.error"),
            logging.getLogger("uvicorn.access"),
            logging.getLogger("server_reference"),
        ]
        logging.getLogger("server_reference").setLevel(logging.INFO)

        existing_handler: logging.FileHandler | None = None
        for lg in target_loggers:
            for h in lg.handlers:
                if isinstance(h, logging.FileHandler) and getattr(h, "baseFilename", None):
                    if os.path.abspath(h.baseFilename) == log_path:
                        existing_handler = h
                        break
            if existing_handler is not None:
                break

        if existing_handler is not None:
            file_handler = existing_handler
        else:
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setLevel(logging.INFO)
            file_handler.setFormatter(
                logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
            )

        for lg in target_loggers:
            if not any(
                isinstance(h, logging.FileHandler)
                and getattr(h, "baseFilename", None)
                and os.path.abspath(h.baseFilename) == log_path
                for h in lg.handlers
            ):
                lg.addHandler(file_handler)
    server = uvicorn.Server(config=config)
    thread = threading.Thread(target=server.run, daemon=True, name="uvicorn-worker-thread")
    thread.start()

    health_url = f"http://{host}:{port}/health"
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            resp = requests.get(health_url, timeout=1.0)
            if resp.status_code == 200:
                logger.info("Local server answered at %s", health_url)
                return server, thread
        except Exception:
            pass
        time.sleep(0.5)

    raise RuntimeError(f"Timed out waiting for uvicorn server to start at {health_url}")


def parse_tunnel_url_from_text(text: str) -> Optional[str]:
    """Extract https://*.trycloudflare.com from log text."""
    pattern = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
    match = pattern.search(text)
    return match.group(0) if match else None


def start_cloudflared(
    port: int = 8000,
    binary_path: str = "/content/cloudflared",
    log_path: str = "/content/cloudflared.log",
    timeout: float = 60.0,
    existing_proc: Optional[subprocess.Popen] = None,
) -> Tuple[subprocess.Popen, str]:
    """Download (if needed) and run cloudflared Quick Tunnel, returning process and URL.

    Re-run safe: cleanly terminates any existing_proc and its log handle.
    Keeps a reference to the opened log file on success (attached to proc.log_file)
    and closes the log file on failure to avoid leaking file descriptors.
    """
    if existing_proc is not None:
        stop_server_and_tunnel(tunnel_proc=existing_proc)

    if not os.path.exists(binary_path):
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
        logger.info("Downloading cloudflared from %s to %s", url, binary_path)
        try:
            urllib.request.urlretrieve(url, binary_path)
        except Exception as err:
            raise RuntimeError(f"Failed to download cloudflared binary from {url}: {err}") from err
        try:
            os.chmod(binary_path, 0o755)
        except Exception as err:
            raise RuntimeError(f"Failed to set executable permissions on {binary_path}: {err}") from err

    log_file = open(log_path, "w", encoding="utf-8")
    proc: Optional[subprocess.Popen] = None
    try:
        proc = subprocess.Popen(
            [binary_path, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )

        start_time = time.time()
        tunnel_url = None

        while time.time() - start_time < timeout:
            if os.path.exists(log_path):
                with open(log_path, "r", errors="ignore", encoding="utf-8") as f:
                    content = f.read()
                    tunnel_url = parse_tunnel_url_from_text(content)
                    if tunnel_url:
                        break
            if proc.poll() is not None:
                raise RuntimeError(f"cloudflared exited unexpectedly with code {proc.returncode}")
            time.sleep(1.0)

        if not tunnel_url:
            tail = ""
            if os.path.exists(log_path):
                with open(log_path, "r", errors="ignore", encoding="utf-8") as f:
                    tail = f.read()[-500:]
            raise RuntimeError(f"Failed to find Cloudflare tunnel URL within {timeout}s:\n{tail}")

        # Attach log file handle to process so it can be closed upon shutdown
        setattr(proc, "log_file", log_file)
        return proc, tunnel_url

    except Exception:
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if not log_file.closed:
            try:
                log_file.close()
            except Exception:
                pass
        raise


def stop_server_and_tunnel(
    server: Optional[Any] = None,
    tunnel_proc: Optional[subprocess.Popen] = None,
    thread: Optional[threading.Thread] = None,
    timeout: float = 10.0,
) -> None:
    """Terminate the cloudflared process, close its log file, signal uvicorn server to exit,
    and wait for the uvicorn background thread to join so port 8000 is freed for restart.
    """
    if tunnel_proc is not None:
        try:
            tunnel_proc.terminate()
            tunnel_proc.wait(timeout=5)
        except Exception:
            try:
                tunnel_proc.kill()
            except Exception:
                pass
        finally:
            log_file = getattr(tunnel_proc, "log_file", None)
            if log_file and not log_file.closed:
                try:
                    log_file.close()
                except Exception:
                    pass

    if server is not None:
        server.should_exit = True

    if thread is not None and thread.is_alive():
        thread.join(timeout=timeout)

    # Brief pause to ensure OS releases bound sockets
    if server is not None or thread is not None:
        time.sleep(0.5)
