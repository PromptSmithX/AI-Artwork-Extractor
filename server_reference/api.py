"""FastAPI application for AI Artwork Extractor reference server.

Implements contract §1 and project plan §7.
Endpoints:
  GET /health
  POST /api/v1/assistant/prompt
  POST /api/v1/segment
"""
from __future__ import annotations

import io
import json
import logging
import secrets
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
from PIL import Image, ImageOps

from server_reference.auto_rank import box_1000_to_cxcywh_norm, rank_candidates
from server_reference.errors import PromptAssistantOutputError, PromptAssistantUnavailable
from server_reference.image_export import build_dewarp_zip, build_matte_zip, build_result_zip
from server_reference.postprocess.matting_engine import MattingNotLoadedError, MattingOOMError
from server_reference.postprocess.postprocess_pipeline import run_dewarp, run_matte
from server_reference.postprocess.trimap_generator import EmptyMaskError
from server_reference.sam3_engine import SegResult, gpu_name
from server_reference.schemas import HealthResponse, Mode, PromptSuggestion, ScopePreference

if TYPE_CHECKING:
    from server_reference.sam3_engine import Sam3Engine

logger = logging.getLogger("server_reference.api")
ALLOWED_FORMATS = ("JPEG", "JPG", "PNG", "WEBP")


def _read_and_validate_image(file: UploadFile, max_upload_mb: int) -> Image.Image:
    """Read uploaded file with size cap and validate format.

    Raises:
        HTTPException 413 if upload exceeds max_upload_mb.
        HTTPException 415 if file is not a supported decodable image.
    """
    max_bytes = max_upload_mb * 1024 * 1024
    content = file.file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(status_code=413, detail=f"Upload exceeds maximum allowed size of {max_upload_mb}MB")

    try:
        img_probe = Image.open(io.BytesIO(content))
        img_probe.verify()
    except Exception:
        raise HTTPException(status_code=415, detail="Uploaded file is not a valid decodable image")

    fmt = (img_probe.format or "").upper()
    if fmt not in ALLOWED_FORMATS:
        raise HTTPException(status_code=415, detail=f"Image format '{fmt}' is not supported. Use JPG, PNG, or WebP.")

    # Re-open clean image after verify() and apply orientation
    img = Image.open(io.BytesIO(content))
    img = ImageOps.exif_transpose(img)
    return img


def create_app(
    sam_engine: Optional[Any] = None,
    assistant: Optional[Any] = None,
    api_token: str = "",
    max_upload_mb: int = 20,
    default_threshold: float = 0.35,
    max_candidates: int = 12,
    cors_origins: Optional[list[str]] = None,
    overlay_max_side: int = 768,
    matting_engine: Optional[Any] = None,
    enable_matting: bool = False,
    before_matting: Optional[Callable[[], None]] = None,
    max_postprocess_side: int = 4096,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    if not api_token or not api_token.strip() or len(api_token.strip()) < 16:
        raise ValueError("api_token must be a non-empty string of at least 16 characters")
    api_token = api_token.strip()

    app = FastAPI(title="AI Artwork Extractor Colab Server")
    lock = threading.Lock()
    app.state.lock = lock

    # Configure CORS for browser Web UI per contract §1
    allowed_origins = (
        list(cors_origins)
        if cors_origins is not None
        else ["http://localhost:5173", "http://127.0.0.1:5173"]
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
        expose_headers=["Content-Disposition"],
    )

    @app.exception_handler(RequestValidationError)
    def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        first_err = exc.errors()[0] if exc.errors() else {}
        msg = first_err.get("msg", "Validation error")
        loc = ".".join(str(x) for x in first_err.get("loc", []) if x != "body")
        detail = f"{loc}: {msg}" if loc else msg
        return JSONResponse(status_code=422, content={"detail": detail})

    def verify_auth(authorization: Optional[str] = Header(None)) -> None:
        """Enforce Bearer token authorization header case-insensitively per RFC 6750."""
        if not authorization:
            raise HTTPException(
                status_code=401,
                detail="Missing or invalid Bearer authorization header",
                headers={"WWW-Authenticate": "Bearer"},
            )
        parts = authorization.split(maxsplit=1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            raise HTTPException(
                status_code=401,
                detail="Missing or invalid Bearer authorization header",
                headers={"WWW-Authenticate": "Bearer"},
            )
        token = parts[1].strip()
        if not secrets.compare_digest(token, api_token):
            raise HTTPException(
                status_code=401,
                detail="Invalid API token",
                headers={"WWW-Authenticate": "Bearer"},
            )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Health check endpoint (no auth required)."""
        sam_loaded = bool(getattr(sam_engine, "loaded", False)) if sam_engine else False
        qwen_loaded = bool(getattr(assistant, "loaded", False)) if assistant else False
        asst_avail = bool(getattr(assistant, "available", False)) if assistant else False
        mat_loaded = bool(getattr(matting_engine, "loaded", False)) if matting_engine else False

        return HealthResponse(
            status="ok",
            gpu=gpu_name(),
            sam3_loaded=sam_loaded,
            qwen_loaded=qwen_loaded,
            prompt_assistant_available=asst_avail,
            busy=lock.locked(),
            matting_enabled=bool(enable_matting and matting_engine is not None),
            matting_loaded=mat_loaded,
            dewarp_available=True,
        )

    @app.post("/api/v1/assistant/prompt", response_model=PromptSuggestion)
    def assistant_prompt(
        image: UploadFile = File(...),
        user_request: str = Form(""),
        scope_preference: Optional[str] = Form("auto"),
        _: None = Depends(verify_auth),
    ) -> PromptSuggestion:
        """Ask prompt assistant to suggest refined prompts for SAM 3."""
        if assistant is None or not getattr(assistant, "available", False):
            raise HTTPException(status_code=503, detail="Prompt assistant is not available")

        # Validate user_request
        clean_request = user_request.strip() if user_request else ""
        if len(clean_request) > 1000:
            raise HTTPException(status_code=422, detail="user_request exceeds maximum length of 1000 characters")

        # Validate scope_preference
        valid_scopes = {s.value for s in ScopePreference}
        scope_str = (scope_preference or "auto").strip()
        if scope_str not in valid_scopes:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid scope_preference '{scope_str}'. Allowed: {sorted(valid_scopes)}",
            )
        scope_pref = ScopePreference(scope_str)

        # Validate uploaded image
        img = _read_and_validate_image(image, max_upload_mb)

        # Acquire lock non-blocking
        if not lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="busy")

        try:
            return assistant.suggest(img, clean_request, scope_pref)
        except PromptAssistantUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except PromptAssistantOutputError as exc:
            raise HTTPException(status_code=424, detail=str(exc))
        except HTTPException:
            raise
        except Exception:
            logger.exception("Unexpected error in prompt assistant inference")
            raise HTTPException(status_code=500, detail="Internal server error")
        finally:
            lock.release()

    @app.post("/api/v1/segment")
    def segment(
        image: UploadFile = File(...),
        mode: str = Form(...),
        prompt: Optional[str] = Form(None),
        bbox: Optional[str] = Form(None),
        confidence_threshold: Optional[float] = Form(None),
        export_profile: Optional[str] = Form("lean"),
        _: None = Depends(verify_auth),
    ) -> Response:
        """Run SAM 3 segmentation and return in-memory ZIP archive."""
        if sam_engine is None or not getattr(sam_engine, "loaded", False):
            raise HTTPException(status_code=503, detail="SAM 3 engine is not loaded")

        # Validate export_profile
        profile_clean = (export_profile or "lean").strip().lower()
        if profile_clean not in ("lean", "full"):
            raise HTTPException(
                status_code=422,
                detail=f"Invalid export_profile '{profile_clean}'. Allowed: ['full', 'lean']",
            )

        # Validate mode
        valid_modes = {m.value for m in Mode}
        mode_clean = (mode or "").strip()
        if mode_clean not in valid_modes:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid mode '{mode_clean}'. Allowed: {sorted(valid_modes)}",
            )
        mode_enum = Mode(mode_clean)

        # Validate prompt
        clean_prompt = prompt.strip() if prompt else ""
        if mode_enum in (Mode.TEXT, Mode.TEXT_BOX) and not clean_prompt:
            raise HTTPException(status_code=422, detail="prompt is required for text and text_box modes")
        if mode_enum == Mode.BOX:
            clean_prompt = ""

        # Validate bbox
        parsed_bbox: Optional[list[float]] = None
        if mode_enum in (Mode.BOX, Mode.TEXT_BOX):
            if not bbox or not bbox.strip():
                raise HTTPException(status_code=422, detail="bbox is required for box and text_box modes")
            try:
                raw_bbox = json.loads(bbox)
            except Exception:
                raise HTTPException(status_code=422, detail="bbox must be a valid JSON array")

            if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
                raise HTTPException(status_code=422, detail="bbox must be an array of 4 numbers [cx, cy, w, h]")

            try:
                cx, cy, bw, bh = [float(v) for v in raw_bbox]
            except (TypeError, ValueError):
                raise HTTPException(status_code=422, detail="bbox values must be numeric")

            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
                raise HTTPException(status_code=422, detail="bbox center coordinates cx, cy must be within [0, 1]")
            if not (0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                raise HTTPException(status_code=422, detail="bbox dimensions w, h must be in (0, 1]")

            parsed_bbox = [cx, cy, bw, bh]

        # Validate confidence_threshold
        if confidence_threshold is not None:
            if not (0.0 < confidence_threshold <= 1.0):
                raise HTTPException(status_code=422, detail="confidence_threshold must be in (0, 1]")
            threshold_val = float(confidence_threshold)
        else:
            threshold_val = default_threshold

        # Validate image upload
        img = _read_and_validate_image(image, max_upload_mb)

        # Prepare export image (preserve RGBA if transparent PNG) and RGB image for SAM engine
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            export_image = img.convert("RGBA")
        else:
            export_image = img.convert("RGB")
        engine_image = export_image.convert("RGB")

        # Acquire lock non-blocking
        if not lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="busy")

        t0 = time.perf_counter()
        try:
            seg_result = sam_engine.segment(
                engine_image,
                mode=mode_enum,
                prompt=clean_prompt,
                bbox_cxcywh_norm=parsed_bbox,
                threshold=threshold_val,
            )
            infer_ms = max(1, int((time.perf_counter() - t0) * 1000))
            num_candidates_total = (
                len(seg_result.scores)
                if hasattr(seg_result, "scores") and hasattr(seg_result.scores, "__len__")
                else (
                    seg_result.masks.shape[0]
                    if hasattr(seg_result, "masks") and hasattr(seg_result.masks, "shape")
                    else 0
                )
            )

            t_export_start = time.perf_counter()
            zip_bytes = build_result_zip(
                export_image,
                seg_result,
                prompt=clean_prompt,
                mode=mode_enum,
                bbox_input=parsed_bbox,
                threshold=threshold_val,
                elapsed_ms=infer_ms,
                max_candidates=max_candidates,
                export_profile=profile_clean,
                overlay_max_side=overlay_max_side,
            )
            export_ms = max(0, int((time.perf_counter() - t_export_start) * 1000))
            zip_bytes_len = len(zip_bytes)

            # Safe logging: mode, prompt, profile, infer_ms, export_ms, zip_bytes, num_candidates_total (never images/tokens)
            logger.info(
                "segment finished: mode=%s prompt=%r profile=%s infer_ms=%d export_ms=%d zip_bytes=%d num_candidates_total=%d",
                mode_enum.value,
                clean_prompt,
                profile_clean,
                infer_ms,
                export_ms,
                zip_bytes_len,
                num_candidates_total,
            )

            return Response(
                content=zip_bytes,
                media_type="application/zip",
                headers={"Content-Disposition": 'attachment; filename="result.zip"'},
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        except HTTPException:
            raise
        except Exception:
            logger.exception("Unexpected error during segmentation inference")
            raise HTTPException(status_code=500, detail="Internal server error")
        finally:
            lock.release()

    @app.post("/api/v1/segment/auto")
    def segment_auto(
        image: UploadFile = File(...),
        prompts: str = Form(...),
        artwork_box: Optional[str] = Form(None),
        confidence_threshold: Optional[float] = Form(None),
        export_profile: Optional[str] = Form("lean"),
        scope: Optional[str] = Form(None),
        _: None = Depends(verify_auth),
    ) -> Response:
        """Run multi-prompt and box SAM 3 segmentation with ranking."""
        if sam_engine is None or not getattr(sam_engine, "loaded", False):
            raise HTTPException(status_code=503, detail="SAM 3 engine is not loaded")

        # Validate export_profile
        profile_clean = (export_profile or "lean").strip().lower()
        if profile_clean not in ("lean", "full"):
            raise HTTPException(
                status_code=422,
                detail=f"Invalid export_profile '{profile_clean}'. Allowed: ['full', 'lean']",
            )

        # Validate scope: Optional form field in {entire_patch, inner_artwork, individual_decoration, unknown}
        clean_scope: Optional[str] = None
        if scope is not None:
            scope_str = scope.strip()
            if not scope_str or scope_str not in ("entire_patch", "inner_artwork", "individual_decoration", "unknown"):
                raise HTTPException(
                    status_code=422,
                    detail=f"Invalid scope '{scope_str}'. Allowed: ['entire_patch', 'individual_decoration', 'inner_artwork', 'unknown']",
                )
            clean_scope = scope_str

        # Validate prompts (JSON array of 1..4 non-empty ASCII strings, each <= 64 chars; dedupe)
        if not prompts or not prompts.strip():
            raise HTTPException(status_code=422, detail="prompts is required and cannot be empty")

        try:
            raw_prompts = json.loads(prompts)
        except Exception:
            raise HTTPException(status_code=422, detail="prompts must be a valid JSON array")

        if not isinstance(raw_prompts, list):
            raise HTTPException(status_code=422, detail="prompts must be a JSON array")

        if len(raw_prompts) == 0:
            raise HTTPException(status_code=422, detail="prompts must contain at least 1 prompt")

        if len(raw_prompts) > 4:
            raise HTTPException(status_code=422, detail="prompts array cannot exceed 4 items")

        clean_prompts: list[str] = []
        for idx, p in enumerate(raw_prompts):
            if not isinstance(p, str):
                raise HTTPException(status_code=422, detail=f"Prompt at index {idx} must be a string")
            p_str = p.strip()
            if not p_str:
                raise HTTPException(status_code=422, detail=f"Prompt at index {idx} cannot be empty")
            if not p_str.isascii():
                raise HTTPException(
                    status_code=422,
                    detail=f"Prompt at index {idx} must contain only ASCII characters",
                )
            if len(p_str) > 64:
                raise HTTPException(
                    status_code=422,
                    detail=f"Prompt at index {idx} exceeds maximum length of 64 characters",
                )
            if p_str not in clean_prompts:
                clean_prompts.append(p_str)

        if len(clean_prompts) < 1 or len(clean_prompts) > 4:
            raise HTTPException(status_code=422, detail="prompts must contain between 1 and 4 unique prompts")

        # Validate artwork_box (optional JSON [x1, y1, x2, y2] in 0..1000)
        parsed_box_1000: Optional[list[int]] = None
        box_cxcywh_norm: Optional[list[float]] = None
        if artwork_box is not None and artwork_box.strip():
            try:
                raw_box = json.loads(artwork_box)
            except Exception:
                raise HTTPException(status_code=422, detail="artwork_box must be a valid JSON array")

            if raw_box is not None:
                if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
                    raise HTTPException(
                        status_code=422,
                        detail="artwork_box must be an array of 4 numbers [x1, y1, x2, y2]",
                    )
                try:
                    coords = [int(round(float(v))) for v in raw_box]
                except (TypeError, ValueError):
                    raise HTTPException(status_code=422, detail="artwork_box values must be numeric")

                x1, y1, x2, y2 = coords
                if not (0 <= x1 <= 1000 and 0 <= y1 <= 1000 and 0 <= x2 <= 1000 and 0 <= y2 <= 1000):
                    raise HTTPException(
                        status_code=422,
                        detail="artwork_box coordinates must be within [0, 1000]",
                    )
                if not (x2 > x1 and y2 > y1):
                    raise HTTPException(status_code=422, detail="artwork_box must satisfy x2 > x1 and y2 > y1")
                parsed_box_1000 = [x1, y1, x2, y2]
                box_cxcywh_norm = box_1000_to_cxcywh_norm(parsed_box_1000)

        # Validate confidence_threshold
        if confidence_threshold is not None:
            if not (0.0 < confidence_threshold <= 1.0):
                raise HTTPException(status_code=422, detail="confidence_threshold must be in (0, 1]")
            threshold_val = float(confidence_threshold)
        else:
            threshold_val = default_threshold

        # Validate image upload
        img = _read_and_validate_image(image, max_upload_mb)

        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            export_image = img.convert("RGBA")
        else:
            export_image = img.convert("RGB")
        engine_image = export_image.convert("RGB")

        # Acquire lock non-blocking
        if not lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="busy")

        t0 = time.perf_counter()
        try:
            results = sam_engine.segment_multi(
                engine_image,
                prompts=clean_prompts,
                box_cxcywh_norm=box_cxcywh_norm,
                threshold=threshold_val,
            )
            infer_ms = max(1, int((time.perf_counter() - t0) * 1000))

            t_rank_start = time.perf_counter()
            ranked = rank_candidates(
                results,
                image_size=(engine_image.width, engine_image.height),
                artwork_box_1000=parsed_box_1000,
                max_candidates=max_candidates,
                scope=clean_scope,
            )
            rank_ms = max(0, int((time.perf_counter() - t_rank_start) * 1000))

            seg_res = SegResult(
                masks=ranked.masks,
                boxes_xyxy=ranked.boxes_xyxy,
                scores=ranked.sam_scores,
            )
            candidate_extra = [
                {
                    "rank_score": float(r),
                    "sources": s,
                    "inside_box_ratio": float(ib) if ib is not None else None,
                    "box_fill_ratio": float(fb) if fb is not None else None,
                }
                for r, s, ib, fb in zip(
                    ranked.rank_scores,
                    ranked.sources,
                    ranked.inside_box_ratios,
                    ranked.fill_ratios,
                )
            ]
            auto_meta = {
                "prompts": clean_prompts,
                "artwork_box": parsed_box_1000,
                "box_cxcywh_norm": box_cxcywh_norm,
                "scope": clean_scope,
            }

            t_export_start = time.perf_counter()
            zip_bytes = build_result_zip(
                export_image,
                seg_res,
                prompt=", ".join(clean_prompts),
                mode="auto",
                bbox_input=box_cxcywh_norm,
                threshold=threshold_val,
                elapsed_ms=infer_ms + rank_ms,
                max_candidates=max_candidates,
                export_profile=profile_clean,
                overlay_max_side=overlay_max_side,
                order_scores=ranked.rank_scores,
                candidate_extra=candidate_extra,
                auto_meta=auto_meta,
            )
            export_ms = max(0, int((time.perf_counter() - t_export_start) * 1000))

            # Safe logging like /segment (prompts, counts, timings; never images or tokens)
            logger.info(
                "segment_auto finished: prompts=%r scope=%s profile=%s infer_ms=%d rank_ms=%d export_ms=%d zip_bytes=%d num_candidates_total=%d",
                clean_prompts,
                clean_scope,
                profile_clean,
                infer_ms,
                rank_ms,
                export_ms,
                len(zip_bytes),
                len(ranked.rank_scores),
            )

            return Response(
                content=zip_bytes,
                media_type="application/zip",
                headers={"Content-Disposition": 'attachment; filename="result.zip"'},
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        except HTTPException:
            raise
        except Exception:
            logger.exception("Unexpected error during auto segmentation inference")
            raise HTTPException(status_code=500, detail="Internal server error")
        finally:
            lock.release()

    @app.post("/api/v1/postprocess/matte")
    def postprocess_matte(
        image: UploadFile = File(...),
        mask: UploadFile = File(...),
        erode_kernel_px: Optional[int] = Form(3),
        dilate_kernel_px: Optional[int] = Form(5),
        erode_iterations: Optional[int] = Form(1),
        dilate_iterations: Optional[int] = Form(1),
        crop_padding_px: Optional[int] = Form(32),
        return_debug: Optional[bool] = Form(True),
        _: None = Depends(verify_auth),
    ) -> Response:
        """Run edge refinement using ViTMatte matting engine."""
        if not enable_matting or matting_engine is None:
            raise HTTPException(
                status_code=503,
                detail="Edge refinement (ViTMatte) is disabled on this server",
            )

        k_erode = 3 if erode_kernel_px is None else erode_kernel_px
        k_dilate = 5 if dilate_kernel_px is None else dilate_kernel_px
        it_erode = 1 if erode_iterations is None else erode_iterations
        it_dilate = 1 if dilate_iterations is None else dilate_iterations
        pad_crop = 32 if crop_padding_px is None else crop_padding_px
        ret_debug = True if return_debug is None else return_debug

        if k_erode < 1 or k_erode > 51 or k_erode % 2 == 0:
            raise HTTPException(
                status_code=422,
                detail=f"erode_kernel_px must be an odd positive integer in [1, 51], got {k_erode}",
            )
        if k_dilate < 1 or k_dilate > 51 or k_dilate % 2 == 0:
            raise HTTPException(
                status_code=422,
                detail=f"dilate_kernel_px must be an odd positive integer in [1, 51], got {k_dilate}",
            )
        if it_erode < 0 or it_erode > 10:
            raise HTTPException(
                status_code=422,
                detail=f"erode_iterations must be an integer in [0, 10], got {it_erode}",
            )
        if it_dilate < 0 or it_dilate > 10:
            raise HTTPException(
                status_code=422,
                detail=f"dilate_iterations must be an integer in [0, 10], got {it_dilate}",
            )
        if pad_crop < 0 or pad_crop > 256:
            raise HTTPException(
                status_code=422,
                detail=f"crop_padding_px must be an integer in [0, 256], got {pad_crop}",
            )

        img = _read_and_validate_image(image, max_upload_mb)
        mask_img = _read_and_validate_image(mask, max_upload_mb)

        if (img.width, img.height) != (mask_img.width, mask_img.height):
            raise HTTPException(
                status_code=422,
                detail=f"Image size ({img.width}, {img.height}) and mask size ({mask_img.width}, {mask_img.height}) do not match",
            )

        if img.width > max_postprocess_side or img.height > max_postprocess_side:
            raise HTTPException(
                status_code=422,
                detail=f"Image side ({max(img.width, img.height)}) exceeds maximum allowed postprocess side of {max_postprocess_side}px",
            )

        mask_gray = mask_img.convert("L")
        mask_arr = np.array(mask_gray) > 127
        if not np.any(mask_arr):
            raise HTTPException(
                status_code=422,
                detail="Mask is empty (contains no foreground pixels)",
            )

        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGB")

        if not lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="busy")

        t0 = time.perf_counter()
        try:
            if before_matting is not None:
                before_matting()

            if not getattr(matting_engine, "loaded", False):
                try:
                    matting_engine.load()
                except Exception as exc:
                    raise HTTPException(
                        status_code=503,
                        detail=f"Failed to load matting engine: {exc}",
                    )

            matte_out = run_matte(
                img,
                mask_arr,
                matting_engine,
                erode_kernel_px=k_erode,
                dilate_kernel_px=k_dilate,
                erode_iterations=it_erode,
                dilate_iterations=it_dilate,
                crop_padding_px=pad_crop,
            )
            zip_bytes = build_matte_zip(matte_out, return_debug=ret_debug)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            logger.info(
                "postprocess matte finished: image_size=%s crop_box=%s return_debug=%s elapsed_ms=%.1f zip_bytes=%d",
                [img.width, img.height],
                matte_out.crop_box_xyxy_px,
                ret_debug,
                elapsed_ms,
                len(zip_bytes),
            )

            return Response(
                content=zip_bytes,
                media_type="application/zip",
                headers={"Content-Disposition": 'attachment; filename="postprocess_matte.zip"'},
            )
        except MattingOOMError:
            raise HTTPException(
                status_code=507,
                detail="GPU out of memory during edge refinement; original SAM cutout is unchanged",
            )
        except MattingNotLoadedError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except (ValueError, EmptyMaskError) as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        except HTTPException:
            raise
        except Exception:
            logger.exception("Unexpected error during edge refinement")
            raise HTTPException(status_code=500, detail="Internal server error")
        finally:
            lock.release()

    @app.post("/api/v1/postprocess/dewarp")
    def postprocess_dewarp(
        image: UploadFile = File(...),
        alpha: UploadFile = File(...),
        mode: str = Form(...),
        source_points: Optional[str] = Form(None),
        target_points: Optional[str] = Form(None),
        output_size: Optional[str] = Form(None),
        interpolation: Optional[str] = Form("linear"),
        _: None = Depends(verify_auth),
    ) -> Response:
        """Run geometry dewarp (perspective, TPS mesh warp, or auto perspective)."""
        mode_clean = (mode or "").strip().lower()
        if mode_clean not in ("perspective", "tps", "auto_perspective"):
            raise HTTPException(
                status_code=422,
                detail=f"Invalid mode '{mode_clean}'. Allowed: ['perspective', 'tps', 'auto_perspective']",
            )

        interp_clean = (interpolation or "linear").strip().lower()
        if interp_clean not in ("linear", "cubic"):
            raise HTTPException(
                status_code=422,
                detail=f"Invalid interpolation '{interp_clean}'. Allowed: ['linear', 'cubic']",
            )

        if mode_clean in ("perspective", "tps"):
            if not source_points or not source_points.strip():
                raise HTTPException(status_code=422, detail="source_points is required")
            try:
                parsed_src = json.loads(source_points)
            except Exception:
                raise HTTPException(status_code=422, detail="source_points must be a valid JSON array")
            if not isinstance(parsed_src, list):
                raise HTTPException(status_code=422, detail="source_points must be a JSON array")
        else:
            parsed_src = None

        if mode_clean == "tps":
            if not target_points or not target_points.strip():
                raise HTTPException(status_code=422, detail="target_points is required for tps mode")
            try:
                parsed_dst = json.loads(target_points)
            except Exception:
                raise HTTPException(status_code=422, detail="target_points must be a valid JSON array")
            if not isinstance(parsed_dst, list):
                raise HTTPException(status_code=422, detail="target_points must be a JSON array")

            if not output_size or not output_size.strip():
                raise HTTPException(status_code=422, detail="output_size is required for tps mode")
            try:
                parsed_out = json.loads(output_size)
            except Exception:
                raise HTTPException(status_code=422, detail="output_size must be a valid JSON array [w, h]")
            if not isinstance(parsed_out, list) or len(parsed_out) != 2:
                raise HTTPException(status_code=422, detail="output_size must be a JSON array of 2 integers [w, h]")
        else:
            parsed_dst = None
            parsed_out = None
            if output_size and output_size.strip():
                try:
                    parsed_out = json.loads(output_size)
                except Exception:
                    raise HTTPException(status_code=422, detail="output_size must be a valid JSON array [w, h]")
                if not isinstance(parsed_out, list) or len(parsed_out) != 2:
                    raise HTTPException(status_code=422, detail="output_size must be a JSON array of 2 integers [w, h]")

        img = _read_and_validate_image(image, max_upload_mb)
        alpha_img = _read_and_validate_image(alpha, max_upload_mb)

        if (img.width, img.height) != (alpha_img.width, alpha_img.height):
            raise HTTPException(
                status_code=422,
                detail=f"Image size ({img.width}, {img.height}) and alpha size ({alpha_img.width}, {alpha_img.height}) do not match",
            )

        if img.width > max_postprocess_side or img.height > max_postprocess_side:
            raise HTTPException(
                status_code=422,
                detail=f"Image side ({max(img.width, img.height)}) exceeds maximum allowed postprocess side of {max_postprocess_side}px",
            )

        alpha_arr = np.array(alpha_img.convert("L"))
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGB")

        if not lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="busy")

        t0 = time.perf_counter()
        try:
            dewarp_out = run_dewarp(
                img,
                alpha_arr,
                mode=mode_clean,
                source_points=parsed_src,
                target_points=parsed_dst,
                output_size=parsed_out,
                interpolation=interp_clean,
            )
            zip_bytes = build_dewarp_zip(dewarp_out)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            logger.info(
                "postprocess dewarp finished: mode=%s image_size=%s output_size=%s elapsed_ms=%.1f zip_bytes=%d",
                mode_clean,
                [img.width, img.height],
                [dewarp_out.rgb.width, dewarp_out.rgb.height],
                elapsed_ms,
                len(zip_bytes),
            )

            return Response(
                content=zip_bytes,
                media_type="application/zip",
                headers={"Content-Disposition": 'attachment; filename="postprocess_dewarp.zip"'},
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        except HTTPException:
            raise
        except Exception:
            logger.exception("Unexpected error during dewarp")
            raise HTTPException(status_code=500, detail="Internal server error")
        finally:
            lock.release()

    return app
