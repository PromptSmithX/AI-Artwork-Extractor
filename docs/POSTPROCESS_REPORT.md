# AI Artwork Extractor — Post-processing Implementation Report

> **Document Status:** Complete Engineering Deliverable (Implementation Brief §15.9)  
> **Target Release:** AI Artwork Extractor MVP + Post-processing Layer  
> **Reference Brief:** [POSTPROCESSING_PIPELINE_IMPLEMENTATION_BRIEF.md](../POSTPROCESSING_PIPELINE_IMPLEMENTATION_BRIEF.md)  
> **Date:** 2026-11-17

---

## 1. Executive Summary

This report documents the implementation of the **Post-processing Layer** for the AI Artwork Extractor repository, designed to address the two primary limitations of Meta SAM 3 for print-on-demand (POD) and apparel design:
1. **Binary Edge Limitation:** SAM 3 outputs hard binary masks, which cut through embroidered thread fringes, feathered textile edges, and fuzzy embroidered patches.
2. **Surface Distortion Limitation:** Artwork photographed on tilted garments, baseball cap crowns, backpacks, or footwear exhibits perspective skew and curved distortion.

The implemented post-processing feature introduces:
- **Sub-pixel Edge Refinement via ViTMatte-S (`hustvl/vitmatte-small-composition-1k`):** Generates adaptive 3-level pseudo-trimaps from SAM masks and estimates continuous soft alpha values, preserving embroidery fibers without modifying RGB pixel data.
- **4-Point Perspective Correction:** Planar homography warping for tilted/skewed patches using interactive clockwise quad selection.
- **Mesh / Thin Plate Spline (TPS) Dewarping:** 2D control-point spline deformation with a 3×3 grid generator and chunked memory-bounded inverse coordinate mapping.
- **Multi-version Export:** Maintains independent artifacts for `Original SAM Cutout`, `Refined Cutout`, and `Flattened Artwork`.

### Core Architectural Guarantees
- **Default-OFF & Opt-in:** Every post-processing feature is default OFF (`ENABLE_VITMATTE = False` on Colab; toggles disabled in UI until activated).
- **Original SAM Cutout Always Preserved:** The original SAM 3 binary cutout and mask are never overwritten and remain downloadable at all times.
- **Strict Pixel Preservation:** RGB pixel values are derived 100% byte-exact from input pixels (or geometry-warped pixels). No generative hallucinations, diffusion redrawing, or inpainting are used.
- **Zero Regression Risk:** Existing endpoints (`GET /health`, `POST /api/v1/assistant/prompt`, `POST /api/v1/segment`) maintain 100% backward compatibility.

---

## 2. Source Code Changes & Files Added

Across the repository, source code changes are tracked across the following git ranges:

```text
Summary of Git Stats:
- Entire dev branch compared to main (git diff --shortstat main...dev):
  147 files changed, 32949 insertions(+), 1 deletion(-)
- Post-process feature scope (git diff --shortstat 1df9838..dev, Tasks W1-A through W3-B):
  49 files changed, 11677 insertions(+), 263 deletions(-)
```

### A. Backend Post-processing Package (`server_reference/postprocess/`)
| File | Responsibility | Key Classes / Functions |
|---|---|---|
| `server_reference/postprocess/__init__.py` | Package root | Package marker |
| `server_reference/postprocess/trimap_generator.py` | Morphological trimap generation from binary mask | `generate_trimap`, `compute_padded_crop_box`, `is_too_small_for_matting`, `EmptyMaskError`, `TrimapResult`. Implements progressive erosion reduction fallback when erosion empties sure-FG, and border contact detection. |
| `server_reference/postprocess/matting_engine.py` | ViTMatte-S wrapper with lazy loading and FP16 autocast | `MattingEngine`, `FakeMattingEngine` (deterministic CPU distance transform), `compose_rgba` (byte-exact RGB preservation, soft alpha blending, final uint8 round), `MattingResult`, `MattingNotLoadedError`, `MattingOOMError`. Automatic resolution downscale/upscale if image exceeds `max_side` (1536px). |
| `server_reference/postprocess/perspective_transform.py` | 4-point planar perspective correction (homography) | `perspective_warp`, `apply_homography_to_points`, `GeometryResult`. Strict clockwise order validation (TL, TR, BR, BL), strict convexity check, collinearity rejection, auto output size calculation, synchronized RGB/alpha warping. |
| `server_reference/postprocess/mesh_warp.py` | Thin Plate Spline 2D control-point dewarping | `tps_warp`, `build_inverse_maps`, `default_grid_points` (3×3 grid seeder), `TpsWarpResult`. Uses SciPy `RBFInterpolator(kernel='thin_plate_spline')` and OpenCV `cv2.remap` with chunked memory evaluation (131,072 px chunks). |
| `server_reference/postprocess/postprocess_pipeline.py` | Post-process execution coordinator | `run_matte` (padded ROI crop, small mask skip), `run_dewarp`, `MatteOutput`, `DewarpOutput`. |

### B. FastAPI Server, Schemas & Image Export (`server_reference/`)
| File | Changes Made |
|---|---|
| `server_reference/schemas.py` | Added Pydantic schemas: `MatteMetadata`, `DewarpMetadata`. Extended `HealthResponse` with `matting_enabled`, `matting_loaded`, `dewarp_available`. |
| `server_reference/api.py` | Added endpoints `POST /api/v1/postprocess/matte` and `POST /api/v1/postprocess/dewarp`. Integrated shared single-request lock, `before_matting` hook, `max_postprocess_side` (4096px) validation, and status code mappings (401, 409, 413, 415, 422, 503, 507, 500). |
| `server_reference/image_export.py` | Added in-memory ZIP packaging functions: `build_matte_zip` (original mask, refined alpha, refined cutout, optional trimap, metadata.json) and `build_dewarp_zip` (warped RGB, warped alpha, warped cutout, geometry.json, metadata.json). |
| `server_reference/run_local_fake.py` | Added CLI argument `--enable-matting` / `--no-enable-matting` to run local fake server with deterministic `FakeMattingEngine`. |

### C. Google Colab Runtime & Notebook Generation (`colab/`)
| File | Changes Made |
|---|---|
| `colab/server_main.py` | Added `build_matting_engine` (lazy engine creation), `prefetch_matting_weights` (Hugging Face cache prefetch), and `make_before_matting_hook` (monitors free GPU VRAM; unloads Qwen if free VRAM < 1.5GB, never touches SAM 3). |
| `colab/build_notebook.py` | Updated deterministic generator: Cell 1b config flags (`ENABLE_VITMATTE`, `VITMATTE_MODEL_ID`, `VITMATTE_MAX_SIDE`, `VITMATTE_MIN_FREE_VRAM_GB`, `MAX_POSTPROCESS_SIDE`), Cell 10 ViTMatte setup cell, Cell 11 server starter, Cell 16 public tunnel smoke test cell. |
| `colab/SAM3_Qwen_Artwork_Extraction_Server_Colab.ipynb` | Regenerated Colab notebook containing all postprocess runtime cells. |

### D. Frontend Web UI (`web_app/`)
| File | Changes Made |
|---|---|
| `web_app/src/features/postprocess/PostprocessPanel.tsx` | Post-process UI panel: Refine edges section (sliders for odd kernel sizes, iteration controls, reset defaults, preview tabs for mask/trimap/alpha/CompareSlider, Apply/Discard buttons) and Flatten artwork section (Perspective vs Mesh/TPS modes, output size inputs, 3×3 grid seeder, Undo/Reset, Preview/Apply/Cancel). |
| `web_app/src/features/postprocess/SvgFlattenOverlay.tsx` | Interactive SVG canvas overlay for 4 perspective corners and TPS control points, supporting point dragging, visual numbered markers, and connecting polygons. |
| `web_app/src/features/export/ExportPanel.tsx` | Updated with `SegmentedControl` version selector: `Original`, `Refined`, and `Flattened`, rendering download buttons for the selected version. |
| `web_app/src/state/store.ts` | Zustand store actions and state: `setRefineEnabled`, `setFlattenEnabled`, `previewRefine`, `applyRefine`, `discardRefine`, `setFlattenMode`, `previewFlatten`, `applyFlatten`, `discardFlatten`, `undoFlattenPoint`, `resetFlattenPoints`, `seedTpsGrid`, `setExportVersion`. |
| `web_app/src/core/api/client.ts` | Added `postprocessMatte` and `postprocessDewarp` API client methods with typed requests, responses, and abort signals. |
| `web_app/src/core/zip/parsePostprocess.ts` | In-memory JSZip unpacking for `postprocess_matte.zip` and `postprocess_dewarp.zip` creating managed Blob URLs. |
| `web_app/src/core/export/fullCutout.ts` | Added `composeFullRefinedCutout` and `composeFullAlphaMask` for lossless in-browser canvas compositing of full-resolution refined cutouts. |
| `web_app/src/core/types.ts` | Mirrored Pydantic schemas and UI state types. |

---

## 3. Dependencies Added & Environment Impact

### Python Dependencies
- **Added to `requirements-dev.txt`:**
  - `opencv-python-headless>=4.8.0`: Used for morphology (erosion/dilation of trimap), homography (`cv2.getPerspectiveTransform`, `cv2.warpPerspective`), and coordinate remapping (`cv2.remap`).
  - `scipy>=1.11.0`: Used for Thin Plate Spline interpolation via `scipy.interpolate.RBFInterpolator(kernel='thin_plate_spline')` and pairwise distance validation (`pdist`).
- **Colab GPU Runtime Only:**
  - `transformers` (ViTMatte classes: `VitMatteForImageMatting`, `VitMatteImageProcessor`).
  - `huggingface_hub` (snapshot download for model weights cache prefetching).
- **Local Dev Environment Isolation:**
  - **No PyTorch or Transformers required locally.** All real-model code uses lazy dynamic imports inside GPU execution paths. Local testing and development run 100% on CPU using `FakeMattingEngine` (which simulates soft alpha using distance transforms) and fake SAM/Qwen engines.

### Frontend Dependencies
- **Zero new npm packages added:** All UI components, SVG overlays, and canvas composition use existing packages: React 19, TypeScript, JSZip, and Vite.

---

## 4. Test Verification & Exact Test Counts

Every automated test suite was executed in the workspace environment before documentation handoff. All suites pass with zero regressions:

### Backend Python Suite (`pytest`)
```text
Command: C:\Users\TPV\miniconda3\python.exe -m pytest
Result : 183 passed in 15.23s
Exit   : 0
```

Exact per-file test counts (collected via `pytest --collect-only -q`):
- `tests/assistant/test_assistant.py`: 18
- `tests/assistant/test_parser.py`: 12
- `tests/assistant/test_system_prompt.py`: 5
- `tests/colab/test_notebook_generation.py`: 22
- `tests/colab/test_server_main.py`: 19
- `tests/postprocess/test_matting.py`: 11
- `tests/postprocess/test_mesh_warp.py`: 12
- `tests/postprocess/test_perspective.py`: 12
- `tests/postprocess/test_pipeline.py`: 11
- `tests/postprocess/test_trimap.py`: 10
- `tests/server/test_api.py`: 22
- `tests/server/test_export.py`: 13
- `tests/server/test_postprocess_api.py`: 12
- `tests/server/test_sam3_engine.py`: 4
Total: **183 passed** across 14 test files.

### Frontend Web UI Suite (`Vitest`)
```text
Command: npm test (in web_app/)
Result : 119 passed, 2 skipped (121 total tests in 20 test files)
Duration: 5.24s
Exit   : 0
```

Exact per-file test counts (verified via `npx vitest run --reporter=verbose`):
- `src/state/store.test.ts`: 31 passed
- `src/core/api/client.test.ts`: 22 passed
- `src/core/geometry/box.test.ts`: 12 passed
- `src/core/export/fullCutout.test.ts`: 7 passed, 1 skipped
- `src/core/zip/parseResult.test.ts`: 7 passed
- `src/core/config/storage.test.ts`: 6 passed
- `src/features/postprocess/PostprocessPanel.test.tsx`: 4 passed
- `src/features/postprocess/SvgFlattenOverlay.test.tsx`: 4 passed
- `src/features/export/ExportPanel.test.tsx`: 4 passed
- `src/core/zip/parsePostprocess.test.ts`: 4 passed
- `src/features/candidates/CandidateStrip.test.tsx`: 3 passed
- `src/features/canvas/SvgBoxOverlay.test.tsx`: 3 passed
- `src/features/prompt/SuggestionCard.test.tsx`: 3 passed
- `src/features/connection/ConnectionModal.test.tsx`: 2 passed
- `src/features/preview/CandidatePreviewModal.test.tsx`: 2 passed
- `src/features/prompt/SamPromptInput.test.tsx`: 2 passed
- `src/features/candidates/CandidateCard.test.tsx`: 1 passed
- `src/features/prompt/ModeSelector.test.tsx`: 1 passed
- `src/core/types.test.ts`: 1 passed
- `src/core/api/integration.test.ts`: 1 skipped
Total: **119 passed, 2 skipped** across 20 test files.

### Code Quality & Static Analysis
- **TypeScript (`tsc -b --noEmit`):** 0 errors.
- **Linter (`oxlint`):** 0 warnings, 0 errors across 83 files in 29ms.
- **Production Bundle Build (`vite build`):** Succeeded cleanly in 181ms.

---

## 5. VRAM & Latency Benchmark Table

> [!IMPORTANT]
> **Pending User Execution on Google Colab Tesla T4:**  
> The table below specifies the standardized benchmark protocol to be executed on a live Google Colab T4 (16GB) runtime. Run the smoke tests and record observed values into these columns.

| Run ID | Product / Image Description | Resolution (W×H px) | Crop ROI (W×H px) | Operation | Parameters (Kernels / Grid) | Pre-Op Free VRAM (GB) | Peak Alloc VRAM (GB) | Qwen Auto-Unloaded? | Latency (ms) | ZIP Size (KB) | Quality Rating (1–5) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **BM-01** | Fringed Patch (Mũ/Áo) | *Pending T4* | *Pending T4* | Matte (Conservative) | E=3, D=5, Iter=1 | *Pending T4* | *Pending T4* | No | *Pending T4* | *Pending T4* | *Pending T4* |
| **BM-02** | Fringed Patch (Mũ/Áo) | *Pending T4* | *Pending T4* | Matte (Wide) | E=5, D=9, Iter=2 | *Pending T4* | *Pending T4* | No | *Pending T4* | *Pending T4* | *Pending T4* |
| **BM-03** | Small Embroidered Text | *Pending T4* | *Pending T4* | Matte | E=3, D=5, Iter=1 | *Pending T4* | *Pending T4* | No | *Pending T4* | *Pending T4* | *Pending T4* |
| **BM-04** | White-on-White Embroidery | *Pending T4* | *Pending T4* | Matte | E=3, D=5, Iter=1 | *Pending T4* | *Pending T4* | No | *Pending T4* | *Pending T4* | *Pending T4* |
| **BM-05** | High Contrast Fabric Patch | *Pending T4* | *Pending T4* | Matte | E=3, D=7, Iter=1 | *Pending T4* | *Pending T4* | No | *Pending T4* | *Pending T4* | *Pending T4* |
| **BM-06** | Skewed Patch on Flat Table | *Pending T4* | *Pending T4* | Perspective | 4 Corners Homography | *Pending T4* | *Pending T4* | No (CPU) | *Pending T4* | *Pending T4* | *Pending T4* |
| **BM-07** | Curved Text on Baseball Cap | *Pending T4* | *Pending T4* | TPS Mesh Warp | 3×3 Grid (9 points) | *Pending T4* | *Pending T4* | No (CPU) | *Pending T4* | *Pending T4* | *Pending T4* |
| **BM-08** | Stress Test: Large 4K Crop | 4000×3000 | 2500×2000 | Matte (Downscaled) | E=3, D=5 (Scaled 1536) | < 1.5 GB | *Pending T4* | **Yes** (Hook Triggered) | *Pending T4* | *Pending T4* | *Pending T4* |

---

## 6. Qualitative Comparison: Original SAM Cutout vs. ViTMatte-S Refined Cutout

> [!NOTE]
> **Pending User Visual Evaluation:**  
> Once the notebook is run on real product images, visual comparison should be graded against the following criteria:

```text
Evaluation Rubric:
  1. Thread Fringe Retention (Khả năng giữ sợi chỉ tưa):
     - SAM 3 Original: Cuts threads sharply as binary jagged edges or omits thin outer fibers.
     - ViTMatte-S     : Expected to capture semi-transparent alpha values [0, 1] for individual thread strands.
  2. Edge Halo & Background Color Bleed (Khử viền màu nền):
     - SAM 3 Original: Shows sharp transition; pixels right on the boundary might carry garment color.
     - ViTMatte-S     : Evaluated on whether unknown transition band softens the garment color or creates a dark/light halo.
  3. Small Text & Delicate Holes (Chữ nhỏ và lỗ thủng chi tiết):
     - Evaluated on whether erosion empties fine letter strokes. The progressive erosion fallback is designed to protect delicate strokes.
  4. Overall Designer Preference:
     - Direct side-by-side assessment via the UI CompareSlider.
```

---

## 7. Comparison with Brief Proposals: What the Code Actually Does

The implementation followed the brief while adhering strictly to verified code and behavior:

| Area | Brief Proposal | Actual Implementation in Code | Rationale for Design in Code |
|---|---|---|---|
| **Perspective Point Validation** | Brief suggested accepting 4 points. | Strict clockwise strictly convex quad validation (`_validate_source_points`). Collinear points, non-convex quads, and counter-clockwise points raise HTTP 422. | Validation rejects degenerate, collinear, non-convex, and counter-clockwise quadrilaterals with a clear HTTP 422 error and descriptive detail, ensuring mathematically well-defined input before computing homography. |
| **TPS Memory Management** | Brief suggested `RBFInterpolator` and `cv2.remap`. | Evaluates `rbf(coords)` and `cv2.remap` in row-wise chunks (131,072 pixels per chunk). | Bounding memory during inverse map evaluation prevents large RAM allocations when processing high-resolution outputs in SciPy. |
| **VRAM Protection Policy** | Brief §3.6: Auto-unload Qwen if VRAM is low; never auto-unload SAM 3. | `before_matting` hook unloads Qwen when free VRAM < 1.5GB; SAM 3 is never touched. | Follows the brief §3.6 rule: SAM 3 remains resident as the core segmentation engine, while Qwen is unloaded on demand to free GPU memory headroom for ViTMatte. |
| **Matting Resolution Cap** | Brief suggested resizing crop if too large. | Implemented `VITMATTE_MAX_SIDE = 1536`. If ROI exceeds 1536px, image and trimap are downscaled for inference, and predicted alpha is resized back via bilinear interpolation. | Prevents potential CUDA OOM on large crops on a 16GB T4 GPU while returning output alpha at the original crop dimensions. |
| **doc-dewarping Integration (P4)** | Brief §6, §12: Optional P4 spike on curved cylindrical labels using doc-dewarping. | Skipped in this iteration by scope decision; not integrated. | Skipped by the user's scope decision for this iteration. As documented in brief §6, folded and non-cylindrical surfaces are known limitations of doc-dewarping's cylindrical model, so 2D TPS control-point warping was prioritized for curved apparel artwork. |
| **Pipeline Order** | Brief §2: Recommended order when both are used: dewarp first on crop, then matte on the warped cutout. | Frontend and pipeline support both independent and chained operations with recommended order: Flatten then Refine. | Follows brief §2 rationale: when dewarping is performed first, alpha matting predicts edge transparency directly in the final geometric coordinate system of the flattened artwork. |

---

## 8. Unresolved Limitations & Boundary Conditions

The following known physical and algorithmic boundaries must be kept in mind:

1. **No Color Decontamination / Despill:**
   The pipeline strictly preserves input RGB pixels byte-exact. If an embroidered patch was photographed on a bright red garment, reflected red lighting on white fringe threads will remain red; the engine does not perform color replacement or background despill.
2. **Matting Cannot Recover Regions Missed by SAM 3:**
   The pseudo-trimap is generated strictly by eroding and dilating the SAM 3 binary mask. If SAM 3 failed to segment a portion of the patch (e.g. cut off a corner), ViTMatte will treat that missing area as background.
3. **Perspective Transform is Planar Only:**
   Homography transformation assumes the target artwork lies on a flat plane. It cannot correct compound double-curvature or spherical distortions.
4. **TPS Dewarping Requires Manual Control Points:**
   There is no AI-based automated 3D mesh detection in this version. The designer must place control points or adjust the 3×3 grid.
5. **Deep Fabric Folds Cannot Be Flattened:**
   If a garment has deep physical creases where artwork is folded underneath itself, 2D dewarping cannot reconstruct hidden pixels.
6. **doc-dewarping Was Not Integrated:**
   As noted in Section 7, doc-dewarping was skipped by the user's scope decision for this iteration; its cylindrical model is documented to fail on folded or non-cylindrical surfaces.
7. **Real Colab T4 ViTMatte Inference Pending User Benchmark:**
   Automated unit tests verified `FakeMattingEngine` on CPU and verified that model classes import cleanly without PyTorch locally. Live validation of the real Hugging Face checkpoint weights on Tesla T4 remains to be executed by the user.

---

## 9. Default-OFF Guarantee & Zero-Risk Integration

To ensure zero disruption to designers who do not require edge refinement or dewarping:
1. `ENABLE_VITMATTE = False` is hardcoded in Cell 1b of the Colab notebook.
2. When matting is disabled on the server (`matting_enabled: false` in `/health`), `PostprocessPanel.tsx` disables the "Refine edges" checkbox (`disabled={isMattingDisabled}` with `cursor: 'not-allowed'`), renders the label in muted text (`var(--text-muted)`), and displays an italic note underneath: *"Edge refinement (ViTMatte) is disabled on this server."*
3. If a user calls `/api/v1/postprocess/matte` while disabled, the server returns a clean `503 Service Unavailable` with a descriptive message.
4. Calling `/api/v1/segment` executes the proven SAM 3 pipeline without touching any postprocess code.
5. The `Original` export option remains the primary, unchanged export path.
