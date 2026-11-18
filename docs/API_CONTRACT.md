# API & Module Contract — AI Artwork Extractor MVP

Single source of truth for every worker. Background/rationale: `AI_Artwork_Extractor_MVP_Project_Plan.md`.
Shared Pydantic models live in `server_reference/schemas.py` (do not edit without coordinator approval).

> [!NOTE]
> **Backward Compatibility Guarantee:** Existing endpoints (`GET /health`, `POST /api/v1/assistant/prompt`, `POST /api/v1/segment`) are 100% backward-compatible and unchanged in their core schemas and behaviors. Post-processing endpoints (`/api/v1/postprocess/matte` and `/api/v1/postprocess/dewarp`) are additive and completely opt-in.

---

## 1. HTTP API (FastAPI in Colab, exposed via Cloudflare Quick Tunnel)

Base URL = `COLAB_API_URL` (e.g. `https://xxxx.trycloudflare.com`). JSON errors always `{"detail": "<message>"}`.

Auth: every endpoint except `GET /health` requires header `Authorization: Bearer <token>`.
Missing/wrong token → **401**. Token is never accepted via query string.

CORS: the browser Web UI (`web_app/`, Vite dev server) calls the API directly, so the server enables
`CORSMiddleware` with configurable `cors_origins` (default `["http://localhost:5173", "http://127.0.0.1:5173"]`),
methods `GET, POST, OPTIONS`, headers `Authorization, Content-Type`, `expose_headers=["Content-Disposition"]`,
`allow_credentials=False`. Preflight `OPTIONS` requests must not require auth.

Concurrency & Lock: every endpoint requiring GPU or CPU image computation (`assistant/prompt`, `segment`, `postprocess/matte`, `postprocess/dewarp`) acquires a shared single-request lock non-blocking. If the lock is held, returns **409** (`{"detail": "busy"}`). The server does not queue requests.

---

### `GET /health` (no auth)
Response `HealthResponse`:
```json
{
  "status": "ok",
  "gpu": "Tesla T4",
  "sam3_loaded": true,
  "qwen_loaded": false,
  "prompt_assistant_available": true,
  "busy": false,
  "matting_enabled": true,
  "matting_loaded": false,
  "dewarp_available": true
}
```

Fields:
| field | type | notes |
|---|---|---|
| `status` | str | `"ok"` |
| `gpu` | str or null | Detected GPU name (e.g. `"Tesla T4"`) or `null` on CPU |
| `sam3_loaded` | bool | Whether SAM 3 model weights are currently loaded in memory |
| `qwen_loaded` | bool | Whether Qwen3-VL-4B weights are currently loaded in VRAM |
| `prompt_assistant_available` | bool | Whether prompt assistant is enabled and has not experienced fatal OOM |
| `busy` | bool | Whether the server inference lock is currently acquired |
| `matting_enabled` | bool | *(Postprocess)* Whether ViTMatte edge refinement is enabled on the server (`ENABLE_VITMATTE = True`) |
| `matting_loaded` | bool | *(Postprocess)* Whether ViTMatte model weights are currently loaded in VRAM |
| `dewarp_available` | bool | *(Postprocess)* Always `true` (geometry transformations run on CPU via OpenCV/SciPy) |

---

### `POST /api/v1/assistant/prompt` (multipart/form-data)
| field | type | required | notes |
|---|---|---|---|
| `image` | file | yes | JPG/JPEG/PNG/WebP, max `max_upload_mb` (20MB) |
| `user_request` | str | yes | usually Vietnamese, non-empty, ≤ 1000 chars |
| `scope_preference` | str | no | `auto` (default) / `entire_patch` / `inner_artwork` / `individual_decoration` |

200 → `PromptSuggestion` JSON (plan §4.4). Includes optional `artwork_box: [x1, y1, x2, y2]` in 0..1000 relative coordinates (null if missing or invalid). **`sam_prompt` and every `alternative_prompts` item must be short
English noun phrases** (SAM 3 only understands English) even when the request is Vietnamese;
`target_description`, `reason`, `clarification_question` may be Vietnamese. The assistant treats a non-ASCII
`sam_prompt` as invalid output (retry once), and drops non-ASCII alternatives. 503 → assistant unavailable (not loaded / OOM / disabled);
424 → model produced invalid JSON (or output truncated). Never runs SAM (fallback 502 for older servers).

---

### `POST /api/v1/segment` (multipart/form-data)
| field | type | required | notes |
|---|---|---|---|
| `image` | file | yes | original image (JPG/JPEG/PNG/WebP, max 20MB) |
| `mode` | str | yes | `text` / `box` / `text_box` |
| `prompt` | str | text/text_box | user-confirmed prompt; ignored for `box` |
| `bbox` | str (JSON) | box/text_box | `[cx, cy, w, h]` normalized 0–1, w,h > 0 |
| `confidence_threshold` | float | no | default = server `DEFAULT_CONFIDENCE_THRESHOLD` (0.35), range (0,1] |
| `export_profile` | str | no | `lean` (default) / `full` — see §2 |

200 → `application/zip` (`Content-Disposition: attachment; filename="result.zip"`).
Zero candidates is still 200 with `num_candidates: 0` (UI shows "no candidate").
Only the top `max_candidates` (server config, default 12) by score are exported; `num_candidates_total`
holds how many SAM 3 returned. PNGs use fast compression (`compress_level=1`) and the ZIP uses `ZIP_STORED`
(PNG is already compressed) to keep large images fast over the tunnel.

---

### `POST /api/v1/segment/auto` (multipart/form-data)
Runs multi-prompt segmentation with VLM artwork box exemplars on a single SAM 3 image encoding, dedupes candidates across prompts, ranks candidates by overlap with the artwork box, and synthesizes union candidates for multi-part artwork.

| field | type | required | notes |
|---|---|---|---|
| `image` | file | yes | original image (JPG/JPEG/PNG/WebP, max 20MB) |
| `prompts` | str (JSON) | yes | JSON array of 1..4 non-empty ASCII strings, each ≤ 64 chars (deduplicated) |
| `artwork_box` | str (JSON) | no | optional JSON `[x1, y1, x2, y2]` in 0..1000 relative coordinates; invalid raises 422 |
| `confidence_threshold` | float | no | default = server `DEFAULT_CONFIDENCE_THRESHOLD` (0.35), range (0,1] |
| `export_profile` | str | no | `lean` (default) / `full` — see §2 |
| `scope` | str | no | optional scope in `{"entire_patch", "inner_artwork", "individual_decoration", "unknown"}`; invalid raises 422 |

200 → `application/zip` (`Content-Disposition: attachment; filename="result.zip"`).
Uses the same ZIP format that the web app already parses. `metadata.json` uses mode string `"auto"`, includes top-level `auto` block `{prompts, artwork_box, box_cxcywh_norm, scope}`, and orders candidates by `rank_score` descending with per-candidate metadata fields: `rank_score`, `sources`, `inside_box_ratio`, and `box_fill_ratio`.

---

### `POST /api/v1/postprocess/matte` (multipart/form-data)
Executes edge refinement using ViTMatte-S on a selected artwork region.

| field | type | required | default | bounds / validation | notes |
|---|---|---|---|---|---|
| `image` | file | yes | — | JPG/JPEG/PNG/WebP, max 20MB, max side ≤ 4096px | Original product image or candidate cutout crop |
| `mask` | file | yes | — | PNG, same (width, height) as `image` | Binary mask (8-bit grayscale). Must contain ≥ 1 foreground pixel |
| `erode_kernel_px` | int | no | 3 | Odd integer in `[1, 51]` | Kernel size for sure-foreground erosion |
| `dilate_kernel_px` | int | no | 5 | Odd integer in `[1, 51]` | Kernel size for unknown transition band dilation |
| `erode_iterations` | int | no | 1 | Integer in `[0, 10]` | Erosion iteration passes |
| `dilate_iterations` | int | no | 1 | Integer in `[0, 10]` | Dilation iteration passes |
| `crop_padding_px` | int | no | 32 | Integer in `[0, 256]` | Pixel padding around foreground bounding box for ROI crop |
| `return_debug` | bool | no | true | boolean | When `true`, includes `trimap.png` in response ZIP |

**Processing & Safeguards:**
1. Validates that `enable_matting` is `true` (returns **503** if disabled).
2. Validates image and mask dimensions match exactly and neither side exceeds `max_postprocess_side` (4096px). Returns **422** on violation.
3. Acquires request lock non-blocking (returns **409** if busy).
4. Calls `before_matting()` hook: measures free GPU VRAM; if `< VITMATTE_MIN_FREE_VRAM_GB` (1.5GB) and Qwen assistant is loaded, unloads Qwen and calls `torch.cuda.empty_cache()` (SAM 3 is never touched).
5. Lazily loads ViTMatte-S model to GPU on first call (returns **503** if weights fail to load).
6. Computes padded ROI crop box `[x0, y0, x1, y1)` clipped to image size.
7. If foreground has `< 16` pixels (`MIN_MATTING_PIXELS`), skips inference and returns original SAM alpha with warning.
8. If crop dimensions exceed `VITMATTE_MAX_SIDE` (1536px), downscales for inference and upscales predicted alpha back with linear interpolation, recording a warning in metadata.
9. Enforces standard matting clamp: `alpha = 0.0` where trimap == 0, `alpha = 1.0` where trimap == 255.
10. Composes RGBA: original RGB pixels are preserved byte-exact without color modification; if input has alpha, `A_out = alpha * orig_alpha / 255`; uint8 rounded only at export.
11. CUDA OOM is caught and cleanly raises **507**; memory is cleared and SAM 3 remains unaffected.

200 → `application/zip` (`Content-Disposition: attachment; filename="postprocess_matte.zip"`).

---

### `POST /api/v1/postprocess/dewarp` (multipart/form-data)
Executes planar perspective correction (homography, manual or automatic) or Thin Plate Spline (TPS) mesh dewarping.

| field | type | required | default | bounds / validation | notes |
|---|---|---|---|---|---|
| `image` | file | yes | — | JPG/JPEG/PNG/WebP, max 20MB, max side ≤ 4096px | Source RGB crop or full product image |
| `alpha` | file | yes | — | PNG, same (width, height) as `image` | Alpha matte or binary mask (8-bit grayscale) |
| `mode` | str | yes | — | `"auto_perspective"` / `"perspective"` / `"tps"` | Transformation mode |
| `source_points` | str (JSON) | mode-dependent | null | JSON array `[[x, y], ...]` | N×2 source pixel coordinates in image frame. Required for `perspective` (exactly 4 points) and `tps` (≥ 3 points); optional and ignored for `auto_perspective` |
| `target_points` | str (JSON) | mode-dependent | null | JSON array `[[x, y], ...]` | N×2 destination coordinates in output frame. Required for `tps`; optional for `perspective` and `auto_perspective` |
| `output_size` | str (JSON) | mode-dependent | null | JSON array `[w, h]` | Output dimensions `[width, height]`. Required for `tps`; optional for `perspective` and `auto_perspective` (auto-derived if null). Max dimension 8192px |
| `interpolation` | str | no | `"linear"` | `"linear"` / `"cubic"` | Interpolation method for RGB image warping |

**Coordinate Conventions & Point Rules:**
- **Pixel Coordinates:** All source points are in pixel coordinates of the uploaded image frame: `(0, 0)` is top-left, `x` ranges `[0, width]`, `y` ranges `[0, height]` with 1px boundary tolerance.
- **Auto Perspective Mode (`mode="auto_perspective"`):**
  - Automatically detects the 4 artwork corners directly from the binary `alpha` mask using `detect_artwork_quad`. Form fields `source_points` and `target_points` are optional and ignored if passed.
  - **Detection Algorithm:**
    1. Validates that foreground mask is non-empty (`fg_count > 0`, otherwise raises **422** `"mask is empty"`) and meets minimum threshold (`fg_count >= 64 px`, otherwise raises **422** `"mask too small for automatic quad detection (need >= 64 px)"`).
    2. Computes the convex hull of external contours (`cv2.findContours` + `cv2.convexHull`).
    3. Sweeps Douglas-Peucker polygon approximation (`cv2.approxPolyDP`) across 30 logarithmically-spaced epsilon ratios $\epsilon / \text{perimeter} \in [0.005, 0.15]$. If a strictly convex 4-point polygon with area ratio $\text{mask\_area} / \text{approx\_area} \le 1.20$ is found, selects method `"approx_poly"`.
    4. Otherwise falls back to minimum-area bounding box (`cv2.minAreaRect`), selecting method `"min_area_rect"`.
    5. Coordinates are clamped to image boundaries `[0, width]` and `[0, height]`, canonically ordered clockwise via `order_quad_clockwise`, and verified against `_validate_source_points`.
    6. Computes `rectangularity` as $\operatorname{clip}(\text{mask\_area} / \text{quad\_area}, 0.0, 1.5)$ rounded to 4 decimals.
    7. Appends warning `"shape is not a clear quadrilateral; result is mostly a rotation/deskew - adjust the corners or use Mesh (TPS)"` if method is `"min_area_rect"` or `rectangularity < 0.80`.
  - Output transformation is executed using `perspective_warp` with the detected source points.
- **Clockwise Ordering Algorithm (`order_quad_clockwise`):**
  Given 4 finite 2D vertices, the canonical clockwise ordering algorithm first computes the centroid $(c_x, c_y) = (\frac{1}{4}\sum x_i, \frac{1}{4}\sum y_i)$. Points are sorted by polar angle $\operatorname{atan2}(y_i - c_y, x_i - c_x)$ ascending (which advances clockwise in standard image pixel coordinates where the $y$-axis points downward). To ensure an upright orientation within $\pm 45^\circ$, all 4 cyclic permutations are evaluated to select the rotation whose first edge $P_0 \to P_1$ is most horizontal and rightward (minimizing $|\operatorname{atan2}(P_{1,y} - P_{0,y}, P_{1,x} - P_{0,x})|$), breaking ties with the smallest coordinate sum $x_0 + y_0$. The resulting sequence $[P_0, P_1, P_2, P_3]$ is strictly canonical $[TL, TR, BR, BL]$.
- **Perspective Mode (`mode="perspective"`):**
  - `source_points` must contain **exactly 4 points** ordered **clockwise**:
    `[0]: Top-Left (TL)` → `[1]: Top-Right (TR)` → `[2]: Bottom-Right (BR)` → `[3]: Bottom-Left (BL)`.
  - Must form a strictly convex quadrilateral with non-collinear vertices and positive clockwise signed area. Non-convex, counter-clockwise, or collinear quadrilaterals raise **422**.
  - If `output_size` is omitted, auto-calculated from the maximum edge lengths:
    `w = round(max(dist(TL, TR), dist(BL, BR)))`, `h = round(max(dist(TL, BL), dist(TR, BR)))`.
  - `target_points` defaults to the axis-aligned output rectangle:
    `[[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]`.
- **TPS Mode (`mode="tps"`):**
  - `source_points` and `target_points` must each contain `N` points where `3 <= N <= 256` with equal length.
  - Points must not be collinear and must not contain duplicates (within 0.5px distance).
  - Target points are in the output frame: `x in [0, out_w]`, `y in [0, out_h]`.
  - Inverse coordinate mapping is calculated via SciPy `RBFInterpolator(dst_pts, src_pts, kernel="thin_plate_spline")` and applied using `cv2.remap()` in row chunks (131,072 pixels per chunk) to bound memory.
- **Synchronized Warping:**
  - RGB and alpha are warped using the **identical** transformation / coordinate map.
  - RGB uses `cv2.INTER_LINEAR` or `cv2.INTER_CUBIC`.
  - Alpha uses `cv2.INTER_LINEAR` to maintain smooth anti-aliased transitions.
  - Binary mask (if present) uses `cv2.INTER_NEAREST`.
  - Outside the transformed area, border value is constant with `alpha = 0.0` (fully transparent).

200 → `application/zip` (`Content-Disposition: attachment; filename="postprocess_dewarp.zip"`).

---

### Status Codes Reference

| Code | Meaning | Endpoint(s) | Trigger Condition |
|---|---|---|---|
| **401** | Unauthorized | All except `/health` | Missing or invalid Bearer authorization token |
| **409** | Conflict | All inference endpoints | Another inference/postprocess request holds the GPU/server lock (`{"detail": "busy"}`) |
| **413** | Payload Too Large | All upload endpoints | Uploaded file size exceeds `MAX_UPLOAD_MB` (default 20MB) |
| **415** | Unsupported Media Type | All upload endpoints | Uploaded file is corrupt or not in allowed formats (JPG, PNG, WebP) |
| **422** | Unprocessable Entity | All endpoints | Validation failure: dimension mismatch, empty mask (`"mask is empty"`), mask < 64 px in auto_perspective (`"mask too small for automatic quad detection (need >= 64 px)"`), degenerate points, collinear points, non-convex quad, counter-clockwise quad, max side > 4096px, bad JSON syntax |
| **424** | Failed Dependency | `/api/v1/assistant/prompt` | Qwen assistant generated unparseable or truncated output (changed from 502 to avoid Cloudflare masking; older servers return 502) |
| **503** | Service Unavailable | `/segment`, `/assistant/prompt`, `/postprocess/matte` | Model not loaded, prompt assistant disabled, or ViTMatte disabled on server (`ENABLE_VITMATTE = False`) |
| **507** | Insufficient Storage | `/api/v1/postprocess/matte` | GPU Out of Memory (CUDA OOM) during edge refinement. Handled gracefully; original SAM cutout is unchanged |
| **500** | Internal Server Error | All endpoints | Unexpected runtime error (detail never leaks tokens or image buffers) |

---

## 2. ZIP Layouts

Fast compression (`compress_level=1`) and stored archive structure (`zipfile.ZIP_STORED`) are used for low-latency transfer over Cloudflare Quick Tunnel.

### A. Segmentation Response (`result.zip`)

Supports two export profiles (form field `export_profile`, default `lean`):

| file | lean (default) | full |
|---|---|---|
| `candidate_XX_mask.png` | L 0/255, ORIGINAL size (binary, compresses well) | same |
| `candidate_XX_cutout_crop.png` | RGBA crop = original pixels + alpha, bbox + padding (absent if mask empty) | same |
| `candidate_XX_overlay.png` | RGB review preview, downscaled so max side ≤ `overlay_max_side` (default 768) | full resolution |
| `candidate_XX_cutout.png` | **omitted** — Web UI rebuilds full-canvas cutout losslessly in-browser placing `cutout_crop` at `crop_box_xyxy_px` | RGBA full canvas |

```text
result/
  metadata.json
  candidate_00_mask.png
  candidate_00_overlay.png
  candidate_00_cutout_crop.png
  [candidate_00_cutout.png]       # full profile only
  ...
```

### B. Matte Refinement Response (`postprocess_matte.zip`)

```text
postprocess_matte.zip
├── original_mask.png     # 8-bit grayscale L: binary mask crop
├── refined_alpha.png     # 8-bit grayscale L: predicted soft alpha crop [0, 255]
├── refined_cutout.png    # 32-bit RGBA: original RGB pixels + refined alpha
├── [trimap.png]          # 8-bit grayscale L: {0, 128, 255} (present if return_debug=true)
└── metadata.json         # Serialized MatteMetadata
```

`metadata.json` fields (`MatteMetadata`):
```json
{
  "operation": "matte",
  "image_size": [1200, 900],
  "crop_box_xyxy_px": [398, 238, 793, 573],
  "files": {
    "original_mask": "original_mask.png",
    "refined_alpha": "refined_alpha.png",
    "refined_cutout": "refined_cutout.png",
    "trimap": "trimap.png"
  },
  "warnings": [],
  "elapsed_ms": 142.5,
  "model_id": "hustvl/vitmatte-small-composition-1k",
  "dtype": "float16",
  "device": "cuda",
  "trimap_params": {
    "erode_kernel_px": 3,
    "dilate_kernel_px": 5,
    "erode_iterations": 1,
    "dilate_iterations": 1,
    "effective_erode_kernel_px": 3,
    "effective_erode_iterations": 1
  },
  "crop_padding_px": 32
}
```

### C. Geometry Dewarp Response (`postprocess_dewarp.zip`)

```text
postprocess_dewarp.zip
├── warped_rgb.png        # 24-bit RGB: warped image pixels
├── warped_alpha.png      # 8-bit grayscale L: warped alpha / mask [0, 255]
├── warped_cutout.png     # 32-bit RGBA: warped RGB + warped alpha
├── geometry.json         # Transformation details (homography matrix or TPS metadata)
└── metadata.json         # Serialized DewarpMetadata
```

`geometry.json` fields:
- For auto perspective:
  ```json
  {
    "mode": "auto_perspective",
    "homography": [[...], [...], [...]],
    "source_points": [[x0, y0], [x1, y1], [x2, y2], [x3, y3]],
    "target_points": [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
    "output_size": [w, h],
    "interpolation": "linear",
    "input_size": [orig_w, orig_h],
    "auto_detection": {
      "method": "approx_poly",
      "rectangularity": 0.9421,
      "warnings": [],
      "source_points": [[x0, y0], [x1, y1], [x2, y2], [x3, y3]]
    }
  }
  ```
- For perspective: `{"mode": "perspective", "homography": [[...], [...], [...]], "source_points": [...], "target_points": [...], "output_size": [w, h], "interpolation": "linear", "input_size": [w, h]}`
- For TPS: `{"mode": "tps", "source_points": [...], "target_points": [...], "output_size": [w, h], "interpolation": "linear", "smoothing": 0.0, "input_size": [w, h], "kernel": "thin_plate_spline"}`

#### `auto_detection` Object Schema
| field | type | values / notes |
|---|---|---|
| `method` | str | `"approx_poly"` (contour Douglas-Peucker $\le 1.20$ area ratio) or `"min_area_rect"` (fallback bounding box) |
| `rectangularity` | float | Ratio of foreground mask area to detected quadrilateral area, clamped $[0.0, 1.5]$, rounded to 4 decimals |
| `warnings` | list[str] | Empty list, or `["shape is not a clear quadrilateral; result is mostly a rotation/deskew - adjust the corners or use Mesh (TPS)"]` if method is `"min_area_rect"` or `rectangularity < 0.80` |
| `source_points` | list[list[float]] | Exactly 4 coordinate pairs `[TL, TR, BR, BL]` in clockwise order |

`metadata.json` fields (`DewarpMetadata`):
```json
{
  "operation": "dewarp",
  "mode": "auto_perspective",
  "image_size": [1200, 900],
  "crop_box_xyxy_px": null,
  "output_size": [400, 320],
  "files": {
    "warped_rgb": "warped_rgb.png",
    "warped_alpha": "warped_alpha.png",
    "warped_cutout": "warped_cutout.png",
    "geometry": "geometry.json"
  },
  "warnings": [],
  "elapsed_ms": 38.2,
  "interpolation": "linear",
  "geometry": {
    "mode": "auto_perspective",
    "homography": [[...], [...], [...]],
    "source_points": [[100.0, 50.0], [500.0, 60.0], [480.0, 420.0], [90.0, 410.0]],
    "target_points": [[0, 0], [399, 0], [399, 319], [0, 319]],
    "output_size": [400, 320],
    "interpolation": "linear",
    "input_size": [1200, 900],
    "auto_detection": {
      "method": "approx_poly",
      "rectangularity": 0.9421,
      "warnings": [],
      "source_points": [[100.0, 50.0], [500.0, 60.0], [480.0, 420.0], [90.0, 410.0]]
    }
  },
  "auto_detection": {
    "method": "approx_poly",
    "rectangularity": 0.9421,
    "warnings": [],
    "source_points": [[100.0, 50.0], [500.0, 60.0], [480.0, 420.0], [90.0, 410.0]]
  }
}
```

---

## 3. Python Module Interfaces (server_reference/)

```python
# sam3_engine.py
@dataclass
class SegResult:
    masks: np.ndarray        # bool [N, H, W] at ORIGINAL image size
    boxes_xyxy: np.ndarray   # float32 [N, 4] pixel coords
    scores: np.ndarray       # float32 [N]

class Sam3Engine:
    def __init__(self, device: str = "cuda", confidence_threshold: float = 0.35): ...
    def load(self) -> None
    @property
    def loaded(self) -> bool
    def segment(self, image: PIL.Image.Image, mode: Mode, prompt: str | None,
                bbox_cxcywh_norm: list[float] | None, threshold: float | None = None) -> SegResult
    def segment_multi(self, image: PIL.Image.Image, prompts: list[str],
                      box_cxcywh_norm: list[float] | None = None,
                      threshold: float | None = None) -> list[tuple[str, SegResult]]

# auto_rank.py
@dataclass
class RankedCandidates:
    masks: np.ndarray        # bool [N, H, W]
    boxes_xyxy: np.ndarray   # float32 [N, 4]
    sam_scores: np.ndarray   # float32 [N]
    rank_scores: np.ndarray  # float32 [N]
    sources: list[list[str]]
    inside_box_ratios: list[float | None]

def box_1000_to_cxcywh_norm(box: list[int] | tuple[int, ...], pad: float = 0.05) -> list[float]: ...
def rank_candidates(results: list[tuple[str, SegResult]], image_size: tuple[int, int] | list[int],
                    artwork_box_1000: list[int] | None = None, max_candidates: int = 12) -> RankedCandidates: ...

# qwen_prompt_assistant.py
class PromptAssistantUnavailable(RuntimeError): ...
class PromptAssistantOutputError(RuntimeError): ...
class QwenPromptAssistant:
    def __init__(self, model_id="Qwen/Qwen3-VL-4B-Instruct", enabled=True,
                 min_free_vram_gb=5.0, max_image_side=768, max_new_tokens=448): ...
    available: bool
    loaded: bool
    def load(self) -> None
    def unload(self) -> None
    def suggest(self, image, user_request: str, scope_preference: ScopePreference) -> PromptSuggestion

# postprocess/trimap_generator.py
class EmptyMaskError(ValueError): ...
@dataclass
class TrimapResult:
    trimap: np.ndarray                     # uint8 [H, W] in {0, 128, 255}
    warnings: list[str]
    effective_erode_kernel_px: int
    effective_erode_iterations: int
    params: dict[str, Any]

def generate_trimap(mask: np.ndarray, *, erode_kernel_px: int = 3, dilate_kernel_px: int = 5,
                    erode_iterations: int = 1, dilate_iterations: int = 1) -> TrimapResult: ...
def compute_padded_crop_box(mask: np.ndarray, padding_px: int, image_size: tuple[int, int]) -> tuple[int, int, int, int]: ...
def is_too_small_for_matting(mask: np.ndarray, min_pixels: int = 16) -> bool: ...

# postprocess/matting_engine.py
class MattingNotLoadedError(RuntimeError): ...
class MattingOOMError(RuntimeError): ...
@dataclass
class MattingResult:
    alpha: np.ndarray                      # float32 [H, W] in [0, 1]
    trimap: np.ndarray                     # uint8 [H, W] in {0, 128, 255}
    rgba: PIL.Image.Image                  # RGBA matching input dimensions
    model_id: str
    elapsed_ms: float
    input_size: tuple[int, int]
    trimap_params: dict[str, Any]
    warnings: list[str]
    dtype: str
    device: str

def compose_rgba(image: PIL.Image.Image, alpha: np.ndarray) -> PIL.Image.Image: ...
class MattingEngine:
    def __init__(self, model_id: str = "hustvl/vitmatte-small-composition-1k", device: str | None = None,
                 use_fp16: bool = True, max_side: int | None = None): ...
    def load(self) -> None
    def unload(self) -> None
    @property
    def loaded(self) -> bool
    def refine(self, image: PIL.Image.Image, binary_mask: np.ndarray, *,
               erode_kernel_px: int = 3, dilate_kernel_px: int = 5,
               erode_iterations: int = 1, dilate_iterations: int = 1) -> MattingResult: ...
class FakeMattingEngine(MattingEngine): ...  # Deterministic CPU distance transform for testing

# postprocess/perspective_transform.py
@dataclass
class GeometryResult:
    rgb: PIL.Image.Image
    alpha: np.ndarray
    mask: np.ndarray | None
    rgba: PIL.Image.Image
    metadata: dict[str, Any]

def perspective_warp(image: PIL.Image.Image, alpha_or_mask: np.ndarray,
                     source_points: Sequence[Sequence[float]] | np.ndarray,
                     output_size: tuple[int, int] | list[int] | None = None, *,
                     interpolation: str = "linear", mask_is_binary: bool | None = None) -> GeometryResult: ...

# postprocess/mesh_warp.py
@dataclass
class TpsWarpResult:
    rgb: PIL.Image.Image
    alpha: np.ndarray
    mask: np.ndarray | None
    rgba: PIL.Image.Image
    metadata: dict[str, Any]

def default_grid_points(width: float, height: float, cols: int, rows: int) -> np.ndarray: ...
def build_inverse_maps(source_points: Any, target_points: Any, output_size: tuple[int, int] | Sequence[int],
                       smoothing: float = 0.0, *, input_size: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray]: ...
def tps_warp(image: PIL.Image.Image, alpha_or_mask: np.ndarray, source_points: Any, target_points: Any,
             output_size: tuple[int, int] | Sequence[int], *,
             interpolation: str = "linear", mask_is_binary: bool | None = None, smoothing: float = 0.0) -> TpsWarpResult: ...

# postprocess/auto_quad.py
MIN_QUAD_MASK_PX: int = 64
RECTANGULARITY_WARNING: str = (
    "shape is not a clear quadrilateral; result is mostly a rotation/deskew - adjust the corners or use Mesh (TPS)"
)

@dataclass
class QuadDetection:
    points: list[list[float]]  # [TL, TR, BR, BL]
    method: str  # "approx_poly" or "min_area_rect"
    rectangularity: float
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]: ...

def detect_artwork_quad(mask: np.ndarray) -> QuadDetection: ...
def order_quad_clockwise(points: Sequence[Sequence[float]] | np.ndarray) -> list[list[float]]: ...
def rotate_quad_start(points: Sequence[Sequence[float]] | np.ndarray, k: int = 1) -> list[list[float]]: ...
def is_convex_quad(points: Sequence[Sequence[float]] | np.ndarray) -> bool: ...

# postprocess/postprocess_pipeline.py
def run_matte(image: PIL.Image.Image, mask: np.ndarray, engine: Any, *,
              erode_kernel_px: int = 3, dilate_kernel_px: int = 5,
              erode_iterations: int = 1, dilate_iterations: int = 1, crop_padding_px: int = 32) -> MatteOutput: ...
def run_dewarp(image: PIL.Image.Image, alpha_or_mask: np.ndarray, *,
               mode: str, source_points: Sequence[Sequence[float]] | np.ndarray | None = None,
               target_points: Sequence[Sequence[float]] | np.ndarray | None = None,
               output_size: tuple[int, int] | list[int] | None = None, interpolation: str = "linear") -> DewarpOutput: ...

# image_export.py
def build_result_zip(image: PIL.Image.Image, result: SegResult, *, prompt: str, mode: Mode,
                     bbox_input: list[float] | None, threshold: float, elapsed_ms: int,
                     crop_padding_px: int = 12, max_candidates: int = 12,
                     export_profile: str = "lean", overlay_max_side: int = 768) -> bytes: ...
def build_matte_zip(matte_output: Any, *, return_debug: bool = True) -> bytes: ...
def build_dewarp_zip(dewarp_output: Any) -> bytes: ...

# api.py
def create_app(sam_engine, assistant, api_token: str, max_upload_mb: int = 20,
               default_threshold: float = 0.35, max_candidates: int = 12,
               cors_origins: list[str] | None = None, overlay_max_side: int = 768,
               matting_engine: Any = None, enable_matting: bool = False,
               before_matting: Callable[[], None] | None = None,
               max_postprocess_side: int = 4096) -> FastAPI: ...
```

---

## 4. Web UI Expectations (web_app/)

- **API Token & Settings:** Stored securely in `localStorage`; token sent strictly in `Authorization: Bearer <token>` header.
- **Post-process Panel:** Shown when a candidate is selected. Both Refine and Flatten options are opt-in and default OFF.
- **Interactive Flattening (Flatten Modes: `Auto` (default), `Perspective`, `Mesh (TPS)`):**
  - **Auto Flatten Mode:**
    - Selecting a candidate while Flatten is enabled in Auto mode triggers automatic corner detection and preview (`mode=auto_perspective`).
    - Badge display: `Tự dò: <method> · <rectangularity%>` (e.g. `Tự dò: approx_poly · 94%`).
    - Warning banner rendered if shape is non-quadrilateral (`method == "min_area_rect"` or `rectangularity < 0.80`).
    - Controls: **"Xoay 90°"** (rotates quad starting corner TL cyclically to orient upright), **"Dò lại"** (resets manual point edits and re-detects corners from candidate mask).
    - Dragging corner handles on canvas switches to manual edit state (`pointsEdited = true`).
  - **Perspective Mode & Robust Corner Ordering:**
    - Designer can click 4 corners on canvas in **any arbitrary order**; upon placing the 4th corner, `orderQuadClockwise` automatically sorts vertices into canonical clockwise `[TL, TR, BR, BL]` order upright within $\pm 45^\circ$.
    - Dragging corner handles on canvas re-orders vertices canonically on release.
    - Concave or self-intersecting quads are detected via `isConvexQuad`, blocking the Preview button and showing warning banner: *"4 góc tạo thành hình lõm/suy biến — hãy kéo lại góc"*.
  - **Mesh / TPS Mode:** Designer places control points or clicks `Lưới (3x3 Grid)` to generate a 9-point regular mesh. Supports point drag, undo, and reset.
- **Preference Persistence & Stale-Request Protection:**
  - Toggles and parameters (`refineEnabled`, `flattenEnabled`, `flattenMode`, `refineParams`) are preserved across candidate switches and new segmentation runs.
  - In-flight requests are automatically aborted via `AbortController` when switching candidates; stale responses are dropped via request ID verification.
- **Refinement Controls & Preview Tabs:**
  - Kernel sliders (odd numbers 1..51) and iteration number inputs.
  - Preview tabs: Original Mask, Trimap (if available), Refined Alpha, and Compare Slider (split before/after view).
- **Multi-version Export:**
  - `ExportPanel` provides SegmentedControl version switch: `Original`, `Refined`, and `Flattened` (only showing versions that have been computed and applied).
  - Web UI reconstructs `full-canvas refined cutout` losslessly by compositing `refined_cutout` at `crop_box_xyxy_px` on a transparent canvas of `image_size`.
- **Error Handling:** Maps API HTTP errors (401 auth, 409 busy, 422 invalid points, 503 disabled/unavailable, 507 OOM, network disconnect) to informative user toast notifications without application crash.
