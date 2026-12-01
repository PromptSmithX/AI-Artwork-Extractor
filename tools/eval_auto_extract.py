#!/usr/bin/env python3
"""Evaluation script for "Tự tách" (auto-extract) configurations.

Measures whether the VLM artwork box and multi-prompt ranking improve top-1 candidates
on product images across three configurations:
  - a_text:  POST /api/v1/segment mode text, prompt = sam_prompt
  - b_box:   POST /api/v1/segment/auto prompts = [sam_prompt], with artwork_box if present
  - c_multi: POST /api/v1/segment/auto prompts = dedupe([sam_prompt] + alternative_prompts)[:4],
             with artwork_box if present

Talks to an already running server via HTTP (Colab tunnel URL + bearer token).
Never loads models directly. Token is never printed or written to files.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import html
import io
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import zipfile

import numpy as np
from PIL import Image, ImageDraw
import requests

logger = logging.getLogger("eval_auto_extract")

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_THRESHOLD = 0.35
MAX_SIDE_PREVIEW = 768

CONFIG_KEYS = ["a_text", "b_box", "c_multi"]
CONFIG_ALIAS = {"a_text": "a", "b_box": "b", "c_multi": "c"}

CSV_FIELDNAMES = [
    "image",
    "sam_prompt",
    "alternative_prompts",
    "artwork_box",
    "needs_clarification",
    "scope",
    "a_text_num_candidates",
    "a_text_top1_score",
    "a_text_top1_rank_score",
    "a_text_top1_sources",
    "a_text_elapsed_ms",
    "a_text_error",
    "b_box_num_candidates",
    "b_box_top1_score",
    "b_box_top1_rank_score",
    "b_box_top1_sources",
    "b_box_elapsed_ms",
    "b_box_error",
    "c_multi_num_candidates",
    "c_multi_top1_score",
    "c_multi_top1_rank_score",
    "c_multi_top1_sources",
    "c_multi_elapsed_ms",
    "c_multi_error",
    "a_ok",
    "b_ok",
    "c_ok",
]


@dataclass
class ConfigMetrics:
    num_candidates: int = 0
    top1_score: str = ""
    top1_rank_score: str = ""
    top1_sources: str = ""
    elapsed_ms: str = ""
    error: str = ""


@dataclass
class ImageEvalResult:
    image_name: str
    stem: str
    sam_prompt: str = ""
    alternative_prompts: List[str] = None
    artwork_box: Optional[List[int]] = None
    needs_clarification: bool = False
    scope: str = ""
    assistant_error: str = ""
    configs: Dict[str, ConfigMetrics] = None

    def __post_init__(self):
        if self.alternative_prompts is None:
            self.alternative_prompts = []
        if self.configs is None:
            self.configs = {k: ConfigMetrics() for k in CONFIG_KEYS}


def get_mime_type(file_path: Path) -> str:
    """Return MIME type based on file suffix."""
    ext = file_path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    if ext == ".webp":
        return "image/webp"
    return "application/octet-stream"


def sanitize_text(text: Any, token: Optional[str]) -> str:
    """Scrub sensitive bearer token from strings before logging or writing."""
    if text is None:
        return ""
    res = str(text)
    if token and token in res:
        res = res.replace(token, "[REDACTED]")
    return res


def dedupe_prompts(prompts: List[str]) -> List[str]:
    """Deduplicate prompts preserving order, trimming whitespace, capped at 4 items."""
    seen = set()
    result = []
    for p in prompts:
        if not p:
            continue
        cleaned = str(p).strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result[:4]


def downscale_image(image: Image.Image, max_side: int = MAX_SIDE_PREVIEW) -> Image.Image:
    """Downscale PIL Image so max(width, height) <= max_side preserving aspect ratio."""
    w, h = image.size
    max_dim = max(w, h)
    if max_dim <= max_side:
        return image.copy()
    scale = float(max_side) / float(max_dim)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return image.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)


def draw_vlm_box(image: Image.Image, artwork_box_1000: List[int]) -> Image.Image:
    """Draw VLM box (0..1000 relative coords) onto a copy of the downscaled image."""
    img_copy = image.copy()
    if img_copy.mode not in ("RGB", "RGBA"):
        img_copy = img_copy.convert("RGB")
    w, h = img_copy.size
    bx1 = max(0, min(w, int(round(artwork_box_1000[0] * w / 1000.0))))
    by1 = max(0, min(h, int(round(artwork_box_1000[1] * h / 1000.0))))
    bx2 = max(0, min(w, int(round(artwork_box_1000[2] * w / 1000.0))))
    by2 = max(0, min(h, int(round(artwork_box_1000[3] * h / 1000.0))))

    draw = ImageDraw.Draw(img_copy)
    # Bright contrasting box outline (thickness 3)
    draw.rectangle([bx1, by1, bx2, by2], outline=(255, 50, 50), width=3)
    return img_copy


def extract_error_detail(resp: requests.Response, token: Optional[str] = None) -> str:
    """Safely extract error detail from HTTP response without leaking tokens."""
    try:
        data = resp.json()
        if isinstance(data, dict) and "detail" in data:
            return sanitize_text(data["detail"], token)
    except Exception:
        pass
    raw = resp.text[:120].strip() if resp.text else ""
    return sanitize_text(raw, token)


def call_assistant_once(
    session: requests.Session,
    base_url: str,
    token: str,
    image_path: Path,
    image_bytes: bytes,
    user_request: str = "",
    timeout: float = 60.0,
) -> Tuple[Optional[dict], Optional[str]]:
    """Call POST /api/v1/assistant/prompt ONCE. Never retry (paid call)."""
    url = f"{base_url.rstrip('/')}/api/v1/assistant/prompt"
    headers = {"Authorization": f"Bearer {token}"}
    files = {"image": (image_path.name, image_bytes, get_mime_type(image_path))}
    data = {"user_request": user_request, "scope_preference": "auto"}

    try:
        resp = session.post(url, headers=headers, files=files, data=data, timeout=timeout)
        if resp.status_code == 200:
            return resp.json(), None
        detail = extract_error_detail(resp, token)
        return None, f"HTTP {resp.status_code}: {detail}"
    except Exception as exc:
        msg = sanitize_text(f"{type(exc).__name__}: {str(exc)}", token)
        return None, f"Request failed: {msg}"


def call_sam_with_retry(
    session: requests.Session,
    url: str,
    token: str,
    image_path: Path,
    image_bytes: bytes,
    data: dict,
    max_retries: int = 3,
    retry_delay_s: float = 2.0,
    timeout: float = 120.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Tuple[Optional[bytes], Optional[str]]:
    """Call SAM endpoint. Retries 409 busy after retry_delay_s up to max_retries."""
    headers = {"Authorization": f"Bearer {token}"}

    for attempt in range(max_retries + 1):
        files = {"image": (image_path.name, image_bytes, get_mime_type(image_path))}
        try:
            resp = session.post(url, headers=headers, files=files, data=data, timeout=timeout)
            if resp.status_code == 200:
                return resp.content, None
            if resp.status_code == 409:
                if attempt < max_retries:
                    sleep_fn(retry_delay_s)
                    continue
                detail = extract_error_detail(resp, token)
                return None, f"HTTP 409: {detail} (after {max_retries} retries)"
            detail = extract_error_detail(resp, token)
            return None, f"HTTP {resp.status_code}: {detail}"
        except Exception as exc:
            msg = sanitize_text(f"{type(exc).__name__}: {str(exc)}", token)
            return None, f"Request failed: {msg}"

    return None, "HTTP 409: busy (exceeded retries)"


def extract_top1_from_zip(
    zip_bytes: bytes,
    out_img_path: Path,
    alias_img_path: Optional[Path] = None,
) -> ConfigMetrics:
    """Parse result.zip, write top-1 candidate preview image, and return metrics."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except Exception as exc:
        return ConfigMetrics(error=f"Bad ZIP archive: {exc}")

    meta_name = None
    for cand in ["result/metadata.json", "metadata.json"]:
        if cand in zf.namelist():
            meta_name = cand
            break
    if not meta_name:
        for name in zf.namelist():
            if Path(name).name == "metadata.json":
                meta_name = name
                break
    if not meta_name:
        return ConfigMetrics(error="metadata.json missing in ZIP")

    try:
        meta = json.loads(zf.read(meta_name).decode("utf-8"))
    except Exception as exc:
        return ConfigMetrics(error=f"Invalid metadata.json: {exc}")

    num_candidates = int(meta.get("num_candidates", 0))
    elapsed_ms = str(meta.get("elapsed_ms", ""))
    candidates = meta.get("candidates", [])

    if not candidates or num_candidates == 0:
        return ConfigMetrics(
            num_candidates=0,
            elapsed_ms=elapsed_ms,
        )

    top1 = candidates[0]
    top1_score = f"{float(top1.get('score', 0.0)):.4f}" if top1.get("score") is not None else ""
    top1_rank_score = (
        f"{float(top1.get('rank_score', 0.0)):.4f}"
        if top1.get("rank_score") is not None
        else ""
    )
    sources_val = top1.get("sources")
    if isinstance(sources_val, list):
        top1_sources = "; ".join(str(s) for s in sources_val)
    elif sources_val is not None:
        top1_sources = str(sources_val)
    else:
        top1_sources = ""

    files_map = top1.get("files", {})
    img_name = (
        files_map.get("overlay")
        or files_map.get("cutout_crop")
        or files_map.get("cutout")
        or files_map.get("mask")
    )

    if img_name:
        raw_img_bytes = None
        for p in [img_name, f"result/{img_name}", f"result/{Path(img_name).name}"]:
            if p in zf.namelist():
                raw_img_bytes = zf.read(p)
                break
        if not raw_img_bytes:
            for name in zf.namelist():
                if Path(name).name == Path(img_name).name:
                    raw_img_bytes = zf.read(name)
                    break

        if raw_img_bytes:
            out_img_path.parent.mkdir(parents=True, exist_ok=True)
            out_img_path.write_bytes(raw_img_bytes)
            if alias_img_path:
                alias_img_path.write_bytes(raw_img_bytes)

    return ConfigMetrics(
        num_candidates=num_candidates,
        top1_score=top1_score,
        top1_rank_score=top1_rank_score,
        top1_sources=top1_sources,
        elapsed_ms=elapsed_ms,
    )


def write_results_csv(
    results: List[ImageEvalResult], out_csv_path: Path, token: Optional[str] = None
) -> None:
    """Write out/results.csv strictly matching contract schema."""
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for r in results:
            row = {
                "image": sanitize_text(r.image_name, token),
                "sam_prompt": sanitize_text(r.sam_prompt, token),
                "alternative_prompts": sanitize_text(json.dumps(r.alternative_prompts), token),
                "artwork_box": json.dumps(r.artwork_box) if r.artwork_box else "",
                "needs_clarification": str(r.needs_clarification),
                "scope": sanitize_text(r.scope, token),
            }
            for cfg in CONFIG_KEYS:
                metrics = r.configs.get(cfg, ConfigMetrics())
                row[f"{cfg}_num_candidates"] = metrics.num_candidates
                row[f"{cfg}_top1_score"] = sanitize_text(metrics.top1_score, token)
                row[f"{cfg}_top1_rank_score"] = sanitize_text(metrics.top1_rank_score, token)
                row[f"{cfg}_top1_sources"] = sanitize_text(metrics.top1_sources, token)
                row[f"{cfg}_elapsed_ms"] = sanitize_text(metrics.elapsed_ms, token)
                row[f"{cfg}_error"] = sanitize_text(metrics.error, token)
            row["a_ok"] = ""
            row["b_ok"] = ""
            row["c_ok"] = ""
            writer.writerow(row)


def write_index_html(
    results: List[ImageEvalResult], out_html_path: Path, token: Optional[str] = None
) -> None:
    """Generate self-contained out/index.html contact sheet with inline JS judgment tools."""
    out_html_path.parent.mkdir(parents=True, exist_ok=True)

    rows_html = []
    for r in results:
        stem = r.stem
        box_text = f"[{', '.join(str(x) for x in r.artwork_box)}]" if r.artwork_box else "None"
        box_badge = (
            '<span class="badge badge-success">VLM Box</span>'
            if r.artwork_box
            else '<span class="badge badge-secondary">No Box</span>'
        )
        clarify_badge = (
            '<span class="badge badge-warning">Needs Clarification</span>'
            if r.needs_clarification
            else ""
        )

        # Col 1: Original + Box
        orig_img_rel = f"{stem}/vlm_box.png" if r.artwork_box else f"{stem}/original.png"
        col1_html = f"""
        <div class="col-card">
          <div class="col-header"><span>Original + VLM Box</span>{box_badge}</div>
          <div class="col-img-wrapper">
            <img src="{orig_img_rel}" alt="Original" loading="lazy" />
          </div>
          <div class="col-info">
            <div><strong>Box:</strong> {html.escape(box_text)}</div>
            <div><strong>Prompt:</strong> {html.escape(r.sam_prompt or "(none)")}</div>
            <div><strong>Scope:</strong> {html.escape(r.scope or "None")}</div>
          </div>
        </div>
        """

        # Columns for a_text, b_box, c_multi
        cols_cfg_html = []
        for cfg in CONFIG_KEYS:
            alias = CONFIG_ALIAS[cfg]
            metrics = r.configs.get(cfg, ConfigMetrics())
            cfg_img_rel = f"{stem}/{cfg}.png"
            has_error = bool(metrics.error)

            if has_error:
                img_block = f'<div class="error-msg">⚠️ {html.escape(metrics.error)}</div>'
            elif metrics.num_candidates == 0:
                img_block = '<div class="empty-msg">No candidates returned</div>'
            else:
                img_block = f'<img src="{cfg_img_rel}" alt="{cfg}" loading="lazy" />'

            score_line = f"<div><strong>Score:</strong> {metrics.top1_score or 'N/A'}</div>"
            rank_line = (
                f"<div><strong>Rank Score:</strong> {metrics.top1_rank_score}</div>"
                if metrics.top1_rank_score
                else ""
            )
            sources_line = (
                f"<div><strong>Sources:</strong> {html.escape(metrics.top1_sources)}</div>"
                if metrics.top1_sources
                else ""
            )
            time_line = f"<div><strong>Time:</strong> {metrics.elapsed_ms} ms</div>" if metrics.elapsed_ms else ""

            cols_cfg_html.append(f"""
            <div class="col-card">
              <div class="col-header">
                <span>Config {alias.upper()} ({cfg})</span>
                <span class="badge-cand">{metrics.num_candidates} cand</span>
              </div>
              <div class="col-img-wrapper">{img_block}</div>
              <div class="col-info">
                {score_line}
                {rank_line}
                {sources_line}
                {time_line}
              </div>
              <label class="checkbox-label" for="cb_{stem}_{alias}">
                <input type="checkbox" id="cb_{stem}_{alias}" class="judge-check" data-image="{html.escape(r.image_name)}" data-config="{alias}" />
                {alias.upper()} is OK
              </label>
            </div>
            """)

        rows_html.append(f"""
        <div class="eval-row" data-image="{html.escape(r.image_name)}">
          <div class="row-meta">
            <div class="row-title">
              <strong>{html.escape(r.image_name)}</strong>
              {clarify_badge}
            </div>
            <div class="row-sub">SAM Prompt: <em>{html.escape(r.sam_prompt or 'None')}</em> &bull; Scope: <em>{html.escape(r.scope or 'None')}</em></div>
          </div>
          <div class="row-grid">
            {col1_html}
            {''.join(cols_cfg_html)}
          </div>
        </div>
        """)

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AI Artwork Extractor — Tự tách Evaluation Contact Sheet</title>
<style>
  :root {{
    --bg: #0f172a;
    --card-bg: #1e293b;
    --border: #334155;
    --text: #f8fafc;
    --text-muted: #94a3b8;
    --primary: #38bdf8;
    --success: #22c55e;
    --warning: #f59e0b;
    --danger: #ef4444;
  }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    margin: 0;
    padding: 24px;
  }}
  .sticky-header {{
    position: sticky;
    top: 0;
    z-index: 100;
    background: rgba(15, 23, 42, 0.96);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
    padding: 12px 16px;
    margin: -24px -24px 24px -24px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
  }}
  .header-title h1 {{
    margin: 0;
    font-size: 1.25rem;
    font-weight: 700;
  }}
  .header-title p {{
    margin: 4px 0 0 0;
    font-size: 0.85rem;
    color: var(--text-muted);
  }}
  .stats-bar {{
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
  }}
  .stat-badge {{
    background: var(--card-bg);
    border: 1px solid var(--border);
    padding: 6px 14px;
    border-radius: 9999px;
    font-size: 0.875rem;
    font-weight: 600;
  }}
  .stat-badge span {{
    color: var(--primary);
  }}
  .btn-download {{
    background: var(--primary);
    color: #0f172a;
    border: none;
    font-weight: 700;
    padding: 8px 18px;
    border-radius: 8px;
    cursor: pointer;
    transition: opacity 0.2s;
  }}
  .btn-download:hover {{ opacity: 0.9; }}
  .eval-row {{
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 12px;
    margin-bottom: 24px;
    overflow: hidden;
  }}
  .row-meta {{
    padding: 10px 16px;
    background: rgba(0, 0, 0, 0.25);
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.875rem;
  }}
  .row-title {{
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .row-sub {{
    color: var(--text-muted);
  }}
  .row-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
    padding: 16px;
  }}
  @media (max-width: 1024px) {{
    .row-grid {{ grid-template-columns: 1fr 1fr; }}
  }}
  @media (max-width: 640px) {{
    .row-grid {{ grid-template-columns: 1fr; }}
  }}
  .col-card {{
    background: rgba(15, 23, 42, 0.6);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .col-header {{
    font-weight: 600;
    font-size: 0.85rem;
    margin-bottom: 8px;
    color: var(--primary);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .col-img-wrapper {{
    height: 240px;
    background: #090d16;
    border-radius: 6px;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    margin-bottom: 10px;
    border: 1px solid rgba(255, 255, 255, 0.05);
  }}
  .col-img-wrapper img {{
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
  }}
  .col-info {{
    font-size: 0.78rem;
    color: var(--text-muted);
    line-height: 1.4;
    margin-bottom: 8px;
    min-height: 60px;
  }}
  .col-info strong {{ color: var(--text); }}
  .checkbox-label {{
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.875rem;
    font-weight: 600;
    cursor: pointer;
    margin-top: 8px;
    padding: 6px 10px;
    background: rgba(255, 255, 255, 0.04);
    border-radius: 6px;
    user-select: none;
  }}
  .checkbox-label:hover {{
    background: rgba(255, 255, 255, 0.08);
  }}
  .checkbox-label input[type="checkbox"] {{
    width: 18px;
    height: 18px;
    accent-color: var(--primary);
    cursor: pointer;
  }}
  .badge {{
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.75rem;
    font-weight: 600;
  }}
  .badge-success {{ background: rgba(34, 197, 94, 0.2); color: var(--success); }}
  .badge-warning {{ background: rgba(245, 158, 11, 0.2); color: var(--warning); }}
  .badge-secondary {{ background: rgba(148, 163, 184, 0.2); color: var(--text-muted); }}
  .badge-cand {{ font-size: 0.75rem; color: var(--text-muted); }}
  .error-msg {{ color: var(--danger); font-size: 0.8rem; padding: 12px; text-align: center; }}
  .empty-msg {{ color: var(--text-muted); font-size: 0.8rem; padding: 12px; text-align: center; }}
</style>
</head>
<body>
  <div class="sticky-header">
    <div class="header-title">
      <h1>AI Artwork Extractor — "Tự tách" Evaluation</h1>
      <p>Compare Top-1 candidate across A (Text), B (Box), and C (Multi-prompt)</p>
    </div>
    <div class="stats-bar">
      <div class="stat-badge">Total Images: <span>{len(results)}</span></div>
      <div class="stat-badge">A OK: <span id="count-a">0</span></div>
      <div class="stat-badge">B OK: <span id="count-b">0</span></div>
      <div class="stat-badge">C OK: <span id="count-c">0</span></div>
      <button id="download-btn" class="btn-download">Download Judgments (CSV)</button>
    </div>
  </div>

  <div id="evaluation-container">
    {''.join(rows_html)}
  </div>

<script>
  function updateCounts() {{
    ['a', 'b', 'c'].forEach(cfg => {{
      const checked = document.querySelectorAll(`input.judge-check[data-config="${{cfg}}"]:checked`).length;
      const el = document.getElementById(`count-${{cfg}}`);
      if (el) el.textContent = checked;
    }});
  }}

  document.querySelectorAll('input.judge-check').forEach(cb => {{
    cb.addEventListener('change', () => {{
      updateCounts();
      saveJudgments();
    }});
  }});

  function saveJudgments() {{
    try {{
      const state = {{}};
      document.querySelectorAll('input.judge-check').forEach(cb => {{
        state[cb.id] = cb.checked;
      }});
      localStorage.setItem('aae_eval_judgments', JSON.stringify(state));
    }} catch (e) {{}}
  }}

  function loadJudgments() {{
    try {{
      const saved = localStorage.getItem('aae_eval_judgments');
      if (saved) {{
        const state = JSON.parse(saved);
        Object.entries(state).forEach(([id, checked]) => {{
          const el = document.getElementById(id);
          if (el) el.checked = checked;
        }});
      }}
    }} catch (e) {{}}
    updateCounts();
  }}

  function downloadCSV() {{
    const rows = [["image", "a_ok", "b_ok", "c_ok"]];
    const imageCards = document.querySelectorAll('.eval-row');
    imageCards.forEach(card => {{
      const imgName = card.getAttribute('data-image');
      const a = card.querySelector('input.judge-check[data-config="a"]')?.checked ? 1 : 0;
      const b = card.querySelector('input.judge-check[data-config="b"]')?.checked ? 1 : 0;
      const c = card.querySelector('input.judge-check[data-config="c"]')?.checked ? 1 : 0;
      rows.push([imgName, a, b, c]);
    }});
    const csvContent = rows.map(r => r.join(",")).join("\\n");
    const blob = new Blob([csvContent], {{ type: "text/csv;charset=utf-8;" }});
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "eval_judgments.csv";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }}

  document.getElementById("download-btn").addEventListener("click", downloadCSV);
  loadJudgments();
</script>
</body>
</html>
"""
    if token:
        full_html = sanitize_text(full_html, token)
    out_html_path.write_text(full_html, encoding="utf-8")


def run_evaluation(
    base_url: str,
    token: str,
    images_dir: Path,
    out_dir: Path,
    threshold: float = DEFAULT_THRESHOLD,
    user_request: str = "",
    limit: Optional[int] = None,
    session: Optional[requests.Session] = None,
    retry_delay_s: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    reuse_results: Optional[Path | str] = None,
) -> List[ImageEvalResult]:
    """Execute the full evaluation pipeline over images in images_dir."""
    if not token or not token.strip():
        raise ValueError("Token must be a non-empty string.")

    images_dir = Path(images_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    reuse_lookup: Optional[Dict[str, dict]] = None
    if reuse_results is not None:
        reuse_path = Path(reuse_results)
        if not reuse_path.is_file():
            raise FileNotFoundError(f"Reuse results file not found: {reuse_path}")
        reuse_lookup = {}
        with open(reuse_path, mode="r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_key = row.get("image", "").strip()
                if not img_key:
                    continue
                alt_raw = row.get("alternative_prompts", "")
                alt_list: List[str] = []
                if alt_raw:
                    try:
                        parsed_alts = json.loads(alt_raw)
                        if isinstance(parsed_alts, list):
                            alt_list = [str(x) for x in parsed_alts]
                        elif isinstance(parsed_alts, str):
                            alt_list = [parsed_alts]
                    except Exception:
                        alt_list = [alt_raw]

                box_raw = row.get("artwork_box", "")
                box_parsed: Optional[List[int]] = None
                if box_raw and box_raw.strip():
                    try:
                        b = json.loads(box_raw)
                        if isinstance(b, (list, tuple)) and len(b) == 4:
                            box_parsed = [int(round(float(x))) for x in b]
                    except Exception:
                        box_parsed = None

                nc_raw = row.get("needs_clarification", "").strip().lower()
                needs_clarification = nc_raw in ("true", "1", "yes")

                scope_val = row.get("scope", "").strip() if "scope" in row else ""

                entry = {
                    "sam_prompt": row.get("sam_prompt", "").strip(),
                    "alternative_prompts": alt_list,
                    "artwork_box": box_parsed,
                    "needs_clarification": needs_clarification,
                    "scope": scope_val,
                }
                reuse_lookup[img_key] = entry
                reuse_lookup[Path(img_key).name] = entry

    all_images = sorted(
        [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS],
        key=lambda p: p.name,
    )
    if limit is not None and limit > 0:
        all_images = all_images[:limit]

    logger.info("Found %d images to evaluate in %s", len(all_images), images_dir)

    sess = session or requests.Session()
    eval_results: List[ImageEvalResult] = []

    for img_idx, img_path in enumerate(all_images):
        if reuse_lookup is not None and img_path.name not in reuse_lookup:
            logger.info("Image %s missing from reuse CSV; skipping image", img_path.name)
            continue

        stem = img_path.stem
        img_out_dir = out_dir / stem
        img_out_dir.mkdir(parents=True, exist_ok=True)

        res = ImageEvalResult(image_name=img_path.name, stem=stem)

        logger.info("[%d/%d] Processing image %s", img_idx + 1, len(all_images), img_path.name)

        try:
            with Image.open(img_path) as pil_img:
                img_downscaled = downscale_image(pil_img, MAX_SIDE_PREVIEW)
                img_downscaled.save(img_out_dir / "original.png", format="PNG")
        except Exception as exc:
            logger.error("Failed to read image %s: %s", img_path.name, exc)
            res.assistant_error = f"Cannot open image: {exc}"
            eval_results.append(res)
            continue

        raw_bytes = img_path.read_bytes()

        # Step 1: Call assistant ONCE (or reuse previous results)
        if reuse_lookup is not None:
            reused = reuse_lookup[img_path.name]
            sam_prompt = reused["sam_prompt"]
            alt_prompts = reused["alternative_prompts"]
            artwork_box = reused["artwork_box"]
            needs_clarification = reused["needs_clarification"]
            scope = reused["scope"]
        else:
            sug_dict, asst_err = call_assistant_once(
                sess,
                base_url,
                token,
                img_path,
                raw_bytes,
                user_request=user_request,
            )

            if asst_err:
                res.assistant_error = asst_err
                for cfg in CONFIG_KEYS:
                    res.configs[cfg].error = f"Assistant failed: {asst_err}"
                logger.warning("Assistant failed for %s: %s", img_path.name, asst_err)
                eval_results.append(res)
                continue

            sam_prompt = str(sug_dict.get("sam_prompt") or "").strip()
            alt_prompts = sug_dict.get("alternative_prompts") or []
            if isinstance(alt_prompts, str):
                alt_prompts = [alt_prompts]
            artwork_box = sug_dict.get("artwork_box")
            if isinstance(artwork_box, (list, tuple)) and len(artwork_box) == 4:
                try:
                    artwork_box = [int(round(float(x))) for x in artwork_box]
                except (ValueError, TypeError):
                    artwork_box = None
            else:
                artwork_box = None

            needs_clarification = bool(sug_dict.get("needs_clarification", False))
            scope = str(sug_dict.get("scope") or "").strip()

        res.sam_prompt = sam_prompt
        res.alternative_prompts = list(alt_prompts)
        res.artwork_box = artwork_box
        res.needs_clarification = needs_clarification
        res.scope = scope
        eval_results.append(res)

        # Save VLM box overlay if artwork_box present
        if artwork_box is not None:
            try:
                with Image.open(img_out_dir / "original.png") as orig_saved:
                    boxed_img = draw_vlm_box(orig_saved, artwork_box)
                    boxed_img.save(img_out_dir / "vlm_box.png", format="PNG")
            except Exception as exc:
                logger.warning("Failed to draw VLM box on %s: %s", img_path.name, exc)

        # Step 2: Skip SAM segmentation if clarification needed or prompt empty
        if needs_clarification:
            logger.info("Image %s needs clarification; skipping SAM segmentation.", img_path.name)
            for cfg in CONFIG_KEYS:
                res.configs[cfg].error = "Skipped: needs_clarification"
            continue

        if not sam_prompt:
            logger.info("Image %s has empty sam_prompt; skipping SAM segmentation.", img_path.name)
            for cfg in CONFIG_KEYS:
                res.configs[cfg].error = "Skipped: empty sam_prompt"
            continue

        # Step 3: Run three SAM configurations
        # a_text: POST /api/v1/segment mode=text, prompt=sam_prompt
        a_data = {
            "mode": "text",
            "prompt": sam_prompt,
            "confidence_threshold": str(threshold),
            "export_profile": "lean",
        }
        zip_bytes_a, err_a = call_sam_with_retry(
            sess,
            f"{base_url.rstrip('/')}/api/v1/segment",
            token,
            img_path,
            raw_bytes,
            a_data,
            retry_delay_s=retry_delay_s,
            sleep_fn=sleep_fn,
        )
        if err_a:
            res.configs["a_text"].error = err_a
        elif zip_bytes_a:
            res.configs["a_text"] = extract_top1_from_zip(
                zip_bytes_a,
                img_out_dir / "a_text.png",
                alias_img_path=img_out_dir / "a.png",
            )

        # b_box: POST /api/v1/segment/auto prompts=[sam_prompt], with artwork_box if present
        b_data = {
            "prompts": json.dumps([sam_prompt]),
            "confidence_threshold": str(threshold),
            "export_profile": "lean",
        }
        if artwork_box is not None:
            b_data["artwork_box"] = json.dumps(artwork_box)
        if res.scope:
            b_data["scope"] = res.scope

        zip_bytes_b, err_b = call_sam_with_retry(
            sess,
            f"{base_url.rstrip('/')}/api/v1/segment/auto",
            token,
            img_path,
            raw_bytes,
            b_data,
            retry_delay_s=retry_delay_s,
            sleep_fn=sleep_fn,
        )
        if err_b:
            res.configs["b_box"].error = err_b
        elif zip_bytes_b:
            res.configs["b_box"] = extract_top1_from_zip(
                zip_bytes_b,
                img_out_dir / "b_box.png",
                alias_img_path=img_out_dir / "b.png",
            )

        # c_multi: POST /api/v1/segment/auto prompts=dedupe([sam_prompt] + alt_prompts)[:4]
        c_prompts = dedupe_prompts([sam_prompt] + list(alt_prompts))
        c_data = {
            "prompts": json.dumps(c_prompts),
            "confidence_threshold": str(threshold),
            "export_profile": "lean",
        }
        if artwork_box is not None:
            c_data["artwork_box"] = json.dumps(artwork_box)
        if res.scope:
            c_data["scope"] = res.scope

        zip_bytes_c, err_c = call_sam_with_retry(
            sess,
            f"{base_url.rstrip('/')}/api/v1/segment/auto",
            token,
            img_path,
            raw_bytes,
            c_data,
            retry_delay_s=retry_delay_s,
            sleep_fn=sleep_fn,
        )
        if err_c:
            res.configs["c_multi"].error = err_c
        elif zip_bytes_c:
            res.configs["c_multi"] = extract_top1_from_zip(
                zip_bytes_c,
                img_out_dir / "c_multi.png",
                alias_img_path=img_out_dir / "c.png",
            )

    # Step 4: Write CSV and HTML outputs
    write_results_csv(eval_results, out_dir / "results.csv", token=token)
    write_index_html(eval_results, out_dir / "index.html", token=token)
    logger.info("Evaluation complete. Outputs saved in %s", out_dir)
    return eval_results


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Evaluation script for Tu tach configurations (VLM box and multi-prompt ranking)"
    )
    parser.add_argument("--base-url", required=True, help="Base URL of running Colab API server")
    parser.add_argument(
        "--token",
        default=None,
        help="Bearer token for API auth (or set AAE_TOKEN environment variable)",
    )
    parser.add_argument("--images", required=True, type=Path, help="Directory containing product images")
    parser.add_argument("--out", required=True, type=Path, help="Output directory for reports and images")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Confidence threshold for segmentation (default: 0.35)",
    )
    parser.add_argument("--request", default="", help="User request string for assistant prompt")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of images to process",
    )
    parser.add_argument(
        "--reuse-results",
        type=Path,
        default=None,
        help="Path to previous results.csv to reuse assistant outputs without calling assistant",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    token = args.token or os.environ.get("AAE_TOKEN")
    if not token or not token.strip():
        sys.stderr.write(
            "Error: Bearer token must be provided via --token or AAE_TOKEN environment variable.\n"
        )
        return 1

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    try:
        run_evaluation(
            base_url=args.base_url,
            token=token.strip(),
            images_dir=args.images,
            out_dir=args.out,
            threshold=args.threshold,
            user_request=args.request,
            limit=args.limit,
            reuse_results=args.reuse_results,
        )
    except Exception as exc:
        safe_msg = sanitize_text(str(exc), token)
        sys.stderr.write(f"Evaluation failed: {safe_msg}\n")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
