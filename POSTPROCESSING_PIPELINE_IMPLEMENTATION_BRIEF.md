# AI Artwork Extractor — Post-processing & Dewarping Implementation Brief

> **Mục đích tài liệu:** Giao cho coding agent (Claude Code / Cursor / Codex / agent vibe-code) triển khai lớp xử lý sau SAM 3 cho repository hiện tại.  
> **Repository:** https://github.com/PromptSmithX/AI-Artwork-Extractor  
> **Phạm vi:** thêm edge refinement / alpha matting và công cụ làm phẳng artwork. Không thay SAM 3, Qwen hoặc kiến trúc API hiện tại.

---

## 0. Chỉ dẫn quan trọng cho coding agent

Trước khi sửa code:

1. Pull/fetch branch `main` mới nhất và đọc README, `docs/API_CONTRACT.md`, `AI_Artwork_Extractor_MVP_Project_Plan.md`, `server_reference/*`, `colab/build_notebook.py`, Colab notebook và frontend `web_app/src/*`.
2. Kiểm tra source thực tế; không dựa duy nhất vào tài liệu này nếu code trên branch đã thay đổi.
3. Giữ nguyên các luồng đang hoạt động: Qwen prompt assistant → SAM 3 segmentation → candidate selection → export PNG/ZIP.
4. Không thay checkpoint, cách load SAM 3, schema `SegResult`, hoặc logic SAM prompt nếu không thật sự cần.
5. **Không tải thêm SAM, GroundingDINO hay model segmentation khác.** SAM 3 hiện tại đã đảm nhiệm detection/segmentation.
6. Không gọi API inference trả phí. Các model bổ sung phải chạy local trên Colab T4 16GB.
7. Tính năng mới phải là **optional / opt-in**. Kết quả SAM 3 gốc luôn được giữ lại và có thể quay về.
8. Không dùng generative image editing để vẽ lại logo, chữ, đường thêu hoặc chi tiết bị thiếu. Đây là pipeline bảo toàn artwork gốc, không phải pipeline tái tạo hình ảnh.
9. Không tự động áp dụng dewarp/matting. Designer phải bật tính năng và duyệt kết quả trước khi export.
10. Sau khi triển khai, chạy toàn bộ pytest, frontend tests, typecheck và lint hiện có; bổ sung tests mới. Không xóa hoặc làm yếu tests hiện tại để làm CI pass.

**Mục tiêu kỹ thuật:** bổ sung một lớp `postprocess` nằm sau khi designer đã chọn candidate mask từ SAM 3. Không đưa các model post-processing vào trước SAM 3.

---

## 1. Tình trạng repository hiện tại (đã đọc source)

### Kiến trúc đang có

- Frontend: React 19 + Vite + TypeScript, nằm trong `web_app/`.
- Backend: FastAPI trên Google Colab T4, truy cập qua Cloudflare Quick Tunnel.
- LLM: `Qwen/Qwen3-VL-4B-Instruct`, dùng làm Prompt Assistant; có cơ chế kiểm tra VRAM và `assistant.unload()`.
- Segmentation: Meta SAM 3, được bọc trong `server_reference/sam3_engine.py`.
- Export hiện tại: `server_reference/image_export.py`.

### Các module liên quan cần giữ tương thích

| File hiện tại | Trách nhiệm | Yêu cầu khi mở rộng |
|---|---|---|
| `server_reference/sam3_engine.py` | `Sam3Engine`, `SegResult`; masks dạng bool `[N,H,W]` ở kích thước ảnh gốc | Không thay đổi ý nghĩa output; post-process nhận candidate mask đã chọn |
| `server_reference/qwen_prompt_assistant.py` | Qwen đề xuất prompt và scope | Không giao nhiệm vụ matting/dewarp cho Qwen |
| `server_reference/image_export.py` | Mask, overlay, crop RGBA, ZIP metadata | Giữ đường export hiện tại; bổ sung artifact post-process riêng |
| `server_reference/api.py` | `/health`, `/api/v1/assistant/prompt`, `/api/v1/segment`; có request lock | Bổ sung endpoint post-process, dùng chung cơ chế lock |
| `server_reference/schemas.py` | Pydantic request/response models | Thêm schema mới mà không phá API contract hiện tại |
| `colab/server_main.py` | Load SAM/Qwen, chạy Uvicorn và Cloudflare | Load post-process model theo kiểu lazy, không bắt buộc startup |
| `colab/build_notebook.py` | Sinh notebook Colab từ source Python | Thêm cell config/load/test post-process có kiểm soát |
| `docs/API_CONTRACT.md` | Contract API/frontend | Cập nhật endpoint và payload mới |
| `docs/TESTING.md` | Test plan | Thêm tests cho matting/dewarp |
| `web_app/src/` | Upload, canvas, prompt, candidates, preview, export | Bổ sung action Refine / Dewarp sau khi chọn candidate |

### Giới hạn hiện tại cần xử lý

- Output từ SAM 3 là binary mask, sau đó `image_export.py` áp mask làm alpha. Cách này bảo toàn RGB gốc nhưng không ước lượng alpha mềm ở các pixel biên.
- `image_export.py` đã có lean/full export profile. Không làm thay đổi lean export hiện tại.
- API hiện tại chỉ xử lý segmentation và prompt assistant; chưa có API post-processing.
- Project plan hiện liệt kê matting và dewarping trong phần chưa triển khai. Đây là phạm vi của tài liệu này.

---

## 2. Pipeline mục tiêu sau khi bổ sung

```text
Original Product Image
        |
        v
Qwen Prompt Assistant (optional)
        |
        v
SAM 3 Segmentation
        |
        v
Candidate Masks + Scores + Boxes
        |
        v
Designer Selects One Candidate
        |
        v
Selected Original Image Crop + Selected Mask
        |
        +-----------------------------+
        |                             |
        | Optional Geometry           | Optional Edge Refinement
        |                             |
        v                             v
Perspective / Mesh Dewarp       Trimap Generator
        |                             |
        |                             v
        |                         ViTMatte-S
        |                             |
        +-------------+---------------+
                      |
                      v
              Final RGBA Artwork
                      |
                      v
       Original / Refined / Flattened Preview
                      |
                      v
       Designer Approval → PNG / ZIP Export
```

### Nguyên tắc xử lý

- `SAM mask` là kết quả segmentation gốc; không bị ghi đè.
- `Refined alpha` là kết quả matting; lưu riêng.
- `Geometry transform` lưu riêng ma trận hoặc mapping/control points.
- `Final artwork` được tạo bằng pixel RGB từ ảnh đầu vào đã biến đổi hình học (nếu có), kết hợp alpha cuối cùng.
- Nếu không bật matting/dewarp, kết quả phải giống hệt hành vi hiện tại.
- Nếu bất kỳ bước hậu xử lý nào lỗi hoặc OOM, người dùng có thể quay lại `Original SAM Cutout` mà không cần chạy lại SAM 3.

**Thứ tự được khuyến nghị khi bật cả hai:**

1. Designer chọn candidate SAM 3.
2. Crop vùng xử lý theo bbox/mask với padding đủ rộng.
3. Nếu có dewarp: áp cùng phép biến đổi lên RGB và mask trước.
4. Tạo trimap từ mask sau biến đổi.
5. Chạy ViTMatte để dự đoán alpha.
6. Ghép RGB với alpha, đặt lại vào canvas và export.

Lý do: alpha được dự đoán trong đúng hệ tọa độ hình học cuối cùng. Nếu không dewarp thì bỏ qua bước 3.

---

## 3. Module 1 — Edge Refinement bằng ViTMatte-S

### 3.1 Model đề xuất

**Model:** `hustvl/vitmatte-small-composition-1k`  
**Transformers class:** `VitMatteImageProcessor` + `VitMatteForImageMatting`  
**Model card:** https://huggingface.co/hustvl/vitmatte-small-composition-1k  
**Official repository:** https://github.com/hustvl/ViTMatte  
**Transformers documentation:** https://huggingface.co/docs/transformers/model_doc/vitmatte

Model card hiện công bố 25.8M parameters, Safetensors và license Apache-2.0. Model nhận ảnh RGB + trimap và trả alpha matte. Tài liệu Transformers có ví dụ API chính thức dùng `processor(images=image, trimaps=trimap, return_tensors="pt")` và lấy `model(**inputs).alphas`.

Dùng checkpoint **Small** trước, không dùng ViTMatte-B ở giai đoạn đầu. Tuy model nhỏ, vẫn phải đo peak VRAM và thời gian thật trên Colab T4 ở các độ phân giải artwork thực tế.

### 3.2 Tại sao chọn matting thay vì thêm một segmentation model?

SAM 3 đã trả lời câu hỏi “đối tượng nằm ở pixel nào?”. ViTMatte giải quyết câu hỏi khác: “pixel nằm ở vùng biên này thuộc foreground bao nhiêu phần?”.

Matting phù hợp để thử với:

- Sợi vải và viền tua rua quanh patch.
- Các cạnh mềm hoặc pixel bị trộn giữa chỉ/vải và nền.
- Viền artwork có anti-aliasing.
- Những vùng biên mà binary mask trông quá cứng.

Matting **không** phải model sharpen, upscale hay phục hồi nội dung. Nếu SAM 3 đã bỏ mất một vùng artwork lớn hoặc cả một sợi chỉ không được đưa vào vùng unknown, ViTMatte không thể đảm bảo khôi phục phần đó.

### 3.3 Tham khảo bắt buộc: Matte Anything

**GitHub:** https://github.com/hustvl/Matte-Anything  
**README:** https://github.com/hustvl/Matte-Anything/blob/main/README.md  
**Implementation chính:** https://github.com/hustvl/Matte-Anything/blob/main/matte_anything.py  
**Config ViTMatte:** https://github.com/hustvl/Matte-Anything/blob/main/configs/matte_anything.py  

Coding agent cần đọc repo này trước khi viết `matting_engine.py`.

#### Những phần cần nghiên cứu trong Matte Anything

1. `generate_trimap(mask, erode_kernel_size, dilate_kernel_size)`:
   - Erode mask để tạo sure foreground.
   - Dilate mask để mở rộng vùng có thể chứa foreground.
   - Pixel trong vùng dilated nhưng ngoài vùng eroded là unknown.
   - Vùng bên ngoài dilated là background.
   - Trong implementation của repo, trimap dùng ba mức `0`, `128`, `255`.
2. `init_vitmatte()`:
   - Cách tạo model, load checkpoint và đưa model sang eval mode.
3. Phần `run_inference()`:
   - Cách đưa RGB image và trimap vào ViTMatte.
   - Cách lấy alpha prediction.
   - Cách ghép alpha thành RGBA.
4. UI interaction:
   - Repo cho người dùng thêm foreground/background points.
   - Có thể điều chỉnh erosion/dilation kernel để thay đổi trimap.

#### Phần KHÔNG được copy nguyên trạng

Matte Anything là một pipeline tương tác dựa trên **SAM đời cũ + GroundingDINO + ViTMatte + Detectron2**. README hướng dẫn tải SAM ViT-H, ViTMatte-B và GroundingDINO-T. Repository code dùng `detectron2`, SAM Predictor và GroundingDINO.

Dự án này đã có SAM 3 và Qwen. Vì vậy:

- Không cài lại SAM đời cũ.
- Không cài GroundingDINO.
- Không cần phần detection bằng text của Matte Anything.
- Không copy toàn bộ `requirements.txt` của họ nếu gây xung đột dependency với Colab hiện tại.
- Chỉ tham khảo thiết kế trimap, luồng ViTMatte, cách xử lý foreground/background points và tham số erosion/dilation.
- Ưu tiên dùng Transformers API chính thức của ViTMatte để tránh buộc hệ thống phụ thuộc Detectron2 nếu không cần.

**Điểm thích nghi cho artwork POD:** SAM 3 mask được chọn thủ công sẽ là mask đầu vào để sinh trimap. Không cần model khác tìm foreground lần nữa.

### 3.4 Trimap generation

Tạo file mới:

`server_reference/postprocess/trimap_generator.py`

Input:

- `mask`: binary mask bool hoặc uint8, đúng kích thước ảnh/crop.
- `erode_kernel_px`.
- `dilate_kernel_px`.
- `erode_iterations`.
- `dilate_iterations`.

Logic:

```python
sure_fg = cv2.erode(binary_mask, erode_kernel, iterations=erode_iterations)
possible_fg = cv2.dilate(binary_mask, dilate_kernel, iterations=dilate_iterations)

trimap = np.zeros(mask.shape, dtype=np.uint8)  # sure background = 0
trimap[possible_fg > 0] = 128                  # unknown band
trimap[sure_fg > 0] = 255                      # sure foreground
```

**Không copy mặc định kernel 10 × 10 và 5 iterations của demo Matte Anything.** Những thông số đó có thể quá mạnh với patch nhỏ, đường chỉ mảnh hoặc chữ thêu. Hãy cho phép điều chỉnh và benchmark các cấu hình bảo thủ.

Giá trị khởi đầu gợi ý cho prototype:

- `erode_kernel_px`: 3 hoặc 5 (odd size).
- `dilate_kernel_px`: 5 hoặc 7 (odd size).
- `erode_iterations`: 1.
- `dilate_iterations`: 1.

Đây chỉ là cấu hình khởi đầu để thử nghiệm, không phải tham số tối ưu đã được xác nhận cho dữ liệu POD.

Phải xử lý các edge case:

- Erosion làm sure foreground rỗng: tự giảm erosion hoặc báo cảnh báo, không crash.
- Dilation chạm sát toàn bộ crop: yêu cầu crop padding lớn hơn hoặc cảnh báo unknown region quá rộng.
- Mask quá nhỏ / chỉ có vài pixel: cho phép skip matting.
- Mask rỗng: trả lỗi rõ ràng.
- Mask có nhiều connected components: giữ nguyên các components theo candidate đã chọn; không tự xóa components nhỏ.

Có thể lưu trimap preview để designer kiểm tra ba vùng.

### 3.5 ViTMatte inference

Tạo file:

`server_reference/postprocess/matting_engine.py`

Dùng API Transformers chính thức theo dạng:

```python
from transformers import VitMatteImageProcessor, VitMatteForImageMatting

processor = VitMatteImageProcessor.from_pretrained(
    "hustvl/vitmatte-small-composition-1k"
)
model = VitMatteForImageMatting.from_pretrained(
    "hustvl/vitmatte-small-composition-1k"
)
model.eval()

inputs = processor(
    images=rgb_pil,
    trimaps=trimap_pil,
    return_tensors="pt",
).to(device)

with torch.inference_mode():
    output = model(**inputs)
    alpha = output.alphas[0, 0]
```

Lưu ý implementation thực tế:

- Kiểm tra phiên bản `transformers` đã cài và import class phù hợp; không cài nâng cấp mù quáng làm hỏng Qwen/SAM.
- Dùng `model.eval()` và `torch.inference_mode()`.
- Có thể thử FP16 autocast trên T4; nếu không ổn định thì dùng dtype an toàn hơn. Ghi log dtype đã dùng.
- Chuyển alpha về CPU float32, clamp `[0,1]`, resize về đúng kích thước crop gốc nếu processor thay đổi/pad size.
- Không threshold alpha thành binary khi xuất RGBA.
- Giữ alpha ở float trong quá trình xử lý; chỉ chuyển uint8 khi lưu PNG.
- Lưu checkpoint local/cache để không tải lại mỗi lần gọi.
- Không load model khi Colab server khởi động nếu chưa bật feature.

### 3.6 GPU / VRAM policy trên Colab T4 16GB

- Lazy-load ViTMatte khi user bấm **Refine Edge** lần đầu.
- Chỉ matting candidate người dùng đã chọn; không chạy toàn bộ 12 candidates.
- Ưu tiên crop ROI quanh artwork (bbox + padding) thay vì xử lý cả ảnh sản phẩm.
- Chỉ xử lý một candidate tại một thời điểm.
- Có cùng request lock với SAM 3 để tránh chạy nhiều inference GPU song song.
- Trước khi matting, kiểm tra VRAM còn trống. Nếu thiếu, cho phép unload Qwen qua `assistant.unload()` theo chính sách rõ ràng; không tự unload SAM 3.
- Sau inference, giải phóng tensor tạm và `torch.cuda.empty_cache()` khi phù hợp.
- Nếu OOM, trả lỗi thân thiện và vẫn giữ Original SAM Cutout.
- Ghi peak allocated/reserved VRAM và elapsed time trong log kỹ thuật.

### 3.7 Cách ghép alpha — bắt buộc bảo toàn pixel

- `RGB_out` phải lấy từ ảnh crop gốc (hoặc ảnh crop đã geometry-transform nếu dewarp được bật).
- `A_out = alpha_prediction * original_alpha` nếu ảnh đầu vào có alpha gốc; nếu không có thì `A_out = alpha_prediction`.
- Không dùng model tạo ảnh để tái tạo pixel RGB.
- Xuất cả:
  - `original_sam_mask.png` — mask nhị phân SAM 3.
  - `trimap.png` — debug trimap.
  - `refined_alpha.png` — alpha grayscale 8-bit.
  - `refined_cutout.png` — RGBA crop.
  - Tùy chọn `refined_full_canvas.png` nếu export profile yêu cầu.

**Cảnh báo kỹ thuật:** ViTMatte chủ yếu dự đoán alpha. Nếu pixel RGB ở rìa đã bị ám màu nền từ ảnh chụp, chỉ thay alpha không nhất thiết khử được color spill. Không thêm color decontamination tự động trong phase đầu; trước hết benchmark alpha riêng.

---

## 4. Module 2 — Perspective Correction (bề mặt gần phẳng)

Đây là phép biến đổi hình học, không cần AI model.

### Mục tiêu

Sửa ảnh artwork được chụp nghiêng trên bề mặt gần phẳng, ví dụ patch vuông trên áo hoặc một badge trên túi.

### Công nghệ

- OpenCV `cv2.getPerspectiveTransform()`.
- OpenCV `cv2.warpPerspective()`.
- Tài liệu: https://docs.opencv.org/4.x/da/d6e/tutorial_py_geometric_transformations.html

### UX đề xuất

- Designer bật `Flatten / Perspective`.
- Hiển thị crop artwork.
- Designer click/drag bốn góc theo thứ tự top-left, top-right, bottom-right, bottom-left.
- Hiển thị preview hình chữ nhật sau transform.
- Có nút Reset / Apply / Cancel.

### Yêu cầu kỹ thuật

- Tính homography từ bốn điểm nguồn sang bốn điểm đích.
- Áp dụng cùng phép biến đổi cho RGB và alpha/mask.
- RGB: interpolation `INTER_CUBIC` hoặc `INTER_LINEAR` (có thể benchmark).
- Binary mask: `INTER_NEAREST`.
- Alpha matte: `INTER_LINEAR`.
- Kích thước output do designer chọn hoặc suy ra từ cạnh đối diện; không tự stretch mất tỉ lệ mà không cho preview.
- Lưu ma trận homography, điểm nguồn/đích, output size vào metadata.
- Có nền transparent ngoài vùng artwork.

Không áp dụng homography cho trường hợp cong mạnh; homography chỉ phù hợp bề mặt gần phẳng hoặc planar perspective.

---

## 5. Module 3 — Mesh / Thin Plate Spline Dewarp (bề mặt cong)

### Mục tiêu

Cho phép designer làm phẳng chữ/logo trên bề mặt cong như:

- Chữ cong trên mặt trước mũ.
- Logo trên phần cong của balo.
- Artwork trên sneaker.
- Họa tiết trên bề mặt vải cong nhẹ.

Đây là **2D dewarping có điều khiển**, không phải tái dựng 3D thực sự.

### Hướng triển khai

Pha đầu dùng user control points thay vì model AI mới:

1. Crop artwork đã tách bằng SAM 3.
2. Designer đặt các source control points trên artwork cong.
3. Designer định vị các target points trong khung artwork phẳng.
4. Tính mapping bằng Thin Plate Spline (TPS) hoặc mesh warp.
5. Render inverse map để tránh lỗ pixel.
6. Áp cùng mapping lên RGB và alpha.
7. Preview trước/sau và cho phép chỉnh lại points.

### Implementation gợi ý

- Có thể dùng `scipy.interpolate.RBFInterpolator(kernel="thin_plate_spline")` để xây mapping từ control points, hoặc tự implement TPS nếu cần kiểm soát chính xác.
- Có thể dùng OpenCV `cv2.remap()` để render inverse coordinate maps.
- Không mặc định giả định `cv2.createThinPlateSplineShapeTransformer` có trong bản OpenCV hiện tại; kiểm tra module/version trước. Nếu thiếu, dùng SciPy hoặc implementation riêng.
- Lưu source points, destination points, output size, interpolation settings trong metadata.

### Đồng bộ RGB / alpha

- Tính một bộ inverse coordinate map duy nhất.
- Dùng map đó cho RGB và alpha.
- RGB dùng linear/cubic interpolation.
- Alpha dùng linear interpolation để giữ biên mềm; binary mask gốc nếu cần debug dùng nearest-neighbor.
- Không warp RGB và alpha bằng hai mapping khác nhau.

### UI tối thiểu

- Chế độ `Perspective (4 corners)`.
- Chế độ `Mesh / TPS (control points)`.
- Hiển thị lưới hoặc đường nối control points.
- Preview kết quả realtime hoặc sau khi bấm Apply.
- Undo / Reset.
- Chọn output aspect ratio / dimensions.

Không xây auto-mesh AI trong phiên bản này. Cần có thao tác người dùng để kiểm soát việc làm phẳng.

---

## 6. Công cụ thử nghiệm ngoài — doc-dewarping

**GitHub:** https://github.com/PINTO0309/doc-dewarping  
**README:** https://github.com/PINTO0309/doc-dewarping/blob/main/README.md

Đây là project dewarping dựa trên classical computer vision và numerical optimization; README nói không cần ML model weights. Project có `--scene` mode để xử lý chữ/nhãn trên vật thể cong như chai, lon, cốc và nhãn.

### Những phần coding agent nên đọc

- `src/dewarping/dewarp.py`
- `src/dewarping/model.py`
- `src/dewarping/optimize.py`
- `src/dewarping/textline.py`
- `src/dewarping/linesegs.py`
- `src/dewarping/saliency.py`
- `src/dewarping/cli.py`

### Cách sử dụng trong dự án này

- Không đưa thẳng vào default pipeline.
- Tạo một spike/benchmark riêng với ảnh nhãn cong trên chai/cốc và một vài ảnh chữ cong trên mũ.
- Repo dựa vào text lines, line segments và generalized cylindrical surface model; README nêu rõ folded/non-cylindrical surfaces là giới hạn.
- Vì vậy không mặc định nó sẽ làm phẳng được nếp vải, patch mềm hoặc bề mặt mũ bất kỳ.
- Nếu kết quả tốt với một nhóm sản phẩm cụ thể, mới tích hợp như một optional dewarp backend.

### Không nên nhầm

`doc-dewarping` không phải ViTMatte và không làm alpha matting. Nó xử lý hình học/độ cong của ảnh. Hai module phải tách riêng.

---

## 7. Cấu trúc source code đề xuất

Thêm các module sau, giữ nguyên module hiện tại:

```text
server_reference/
├── sam3_engine.py                 # Existing: unchanged
├── qwen_prompt_assistant.py      # Existing: unchanged
├── image_export.py               # Extend to package postprocess artifacts
├── api.py                        # Add optional postprocess endpoints
├── schemas.py                    # Add request/response metadata schemas
└── postprocess/
    ├── __init__.py
    ├── trimap_generator.py       # Binary SAM mask -> trimap
    ├── matting_engine.py         # Lazy-loaded ViTMatte-S wrapper
    ├── perspective_transform.py  # 4-point homography
    ├── mesh_warp.py              # TPS / control-point warp
    ├── postprocess_pipeline.py   # Orchestrates geometry -> matting -> export
    └── types.py                  # Typed result/config dataclasses
```

Có thể đổi tên nếu source convention hiện tại cần, nhưng giữ trách nhiệm module riêng biệt.

### Interface gợi ý

```python
class MattingEngine:
    def load(self) -> None: ...
    def unload(self) -> None: ...
    @property
    def loaded(self) -> bool: ...
    def refine(
        self,
        image: PIL.Image.Image,
        binary_mask: np.ndarray,
        *,
        erode_kernel_px: int = 3,
        dilate_kernel_px: int = 5,
        erode_iterations: int = 1,
        dilate_iterations: int = 1,
    ) -> MattingResult: ...
```

`MattingResult` nên chứa:

- `alpha`: float32 `[H,W]`, range `[0,1]`.
- `trimap`: uint8 `[H,W]`, values `{0,128,255}`.
- `rgba`: RGBA crop (hoặc để `postprocess_pipeline` compose).
- model id, elapsed ms, input size, trimap params.

Dewarp interfaces có thể là pure functions:

```python
def perspective_warp(image, alpha_or_mask, source_points, output_size): ...
def tps_warp(image, alpha_or_mask, source_points, target_points, output_size): ...
```

Hai hàm phải trả cả RGB đã warp, alpha/mask đã warp và geometry metadata.

---

## 8. API contract đề xuất

API hiện tại có `/health`, `/api/v1/assistant/prompt` và `/api/v1/segment`. Giữ nguyên các endpoint này.

### Endpoint A — Matte refinement

`POST /api/v1/postprocess/matte` (`multipart/form-data`)

Fields gợi ý:

| Field | Type | Required | Ý nghĩa |
|---|---|---:|---|
| `image` | file | yes | Original image hoặc selected crop |
| `mask` | file PNG | yes | Binary mask cùng kích thước với `image` |
| `erode_kernel_px` | int | no | Trimap sure-FG erosion |
| `dilate_kernel_px` | int | no | Trimap unknown-region dilation |
| `erode_iterations` | int | no | Default 1 |
| `dilate_iterations` | int | no | Default 1 |
| `return_debug` | bool | no | Có trả trimap/alpha preview không |

Response: ZIP gồm `original_mask.png`, `trimap.png`, `refined_alpha.png`, `refined_cutout.png`, `metadata.json`.

### Endpoint B — Geometry dewarp

`POST /api/v1/postprocess/dewarp` (`multipart/form-data`)

Fields gợi ý:

| Field | Type | Required | Ý nghĩa |
|---|---|---:|---|
| `image` | file | yes | RGB source crop |
| `alpha` hoặc `mask` | file PNG | yes | Alpha/mask cùng kích thước |
| `mode` | str | yes | `perspective` hoặc `tps` |
| `source_points` | JSON | yes | Điểm nguồn theo pixel coordinates |
| `target_points` | JSON | perspective/TPS | Điểm đích hoặc output quad |
| `output_size` | JSON | no | `[width,height]` |
| `interpolation` | str | no | `linear` / `cubic` |

Response: ZIP gồm `warped_rgb.png`, `warped_alpha.png`, `warped_cutout.png`, `geometry.json`, `metadata.json`.

### Tích hợp orchestration (có thể làm sau hai endpoint riêng)

Có thể thêm endpoint tổng hợp sau khi từng operation ổn định:

`POST /api/v1/postprocess/run`

Nó nhận image + mask + danh sách operations theo thứ tự. Không bắt buộc ở phase đầu; hai endpoint độc lập đủ để frontend thử nghiệm.

### API safeguards

- Validate image/mask sizes và coordinate bounds.
- Giới hạn upload bytes giống `_read_and_validate_image`.
- Dùng cùng request lock vì model inference chạy chung GPU.
- Không trả token/ảnh hoặc thông tin nhạy cảm trong log.
- Lỗi matting/dewarp không làm hỏng endpoint `/api/v1/segment`.
- Nếu model chưa load, trả status rõ ràng; không tự download/checkpoint bất ngờ trong request.

---

## 9. Frontend changes đề xuất

Sau khi user chọn một candidate SAM 3, bổ sung một panel/tab **Post-process**.

### A. Edge Refinement panel

- Toggle `Refine edges` (default OFF).
- Model hiển thị: `ViTMatte-S`.
- Trimap controls:
  - Erode kernel.
  - Dilate kernel.
  - Reset defaults.
- Button `Preview refinement`.
- Preview modes:
  - Original SAM mask.
  - Generated trimap.
  - Refined alpha.
  - Original cutout vs refined cutout.
- Buttons `Apply` và `Discard`.

### B. Flatten panel

- Toggle `Flatten artwork` (default OFF).
- Modes:
  - `Perspective (4 corners)`.
  - `Mesh / TPS (control points)`.
- Cho phép chỉnh/đặt điểm điều khiển, xem preview trước khi Apply.
- Có Undo/Reset.
- Không bắt buộc tự động xác định corner/control points bằng AI trong phiên bản đầu.

### C. Output state

Giữ ba output/version riêng:

1. `Original SAM Cutout` — không bao giờ bị ghi đè.
2. `Refined Cutout` — alpha đã được matting.
3. `Flattened Artwork` — geometry đã được chỉnh; nếu matting cũng bật thì alpha là alpha sau matting.

Designer chọn version cuối cùng để tải.

---

## 10. Colab / VRAM / dependency strategy

### Model loading

- SAM 3 và Qwen hiện tại giữ nguyên cách load.
- ViTMatte-S load lazy, không load ở startup mặc định.
- Thêm cấu hình `ENABLE_VITMATTE = False` hoặc tương đương để bật/tắt feature.
- Checkpoint model id cấu hình tập trung: `hustvl/vitmatte-small-composition-1k`.
- Dùng Hugging Face cache; không tải lại mỗi request.

### Memory management

- Qwen hiện đã có `assistant.unload()`. Dùng đúng method hiện có nếu cần giải phóng VRAM.
- Không unload/reload SAM 3 theo từng request.
- Chỉ process crop của candidate đã chọn.
- Nếu kích thước crop quá lớn, có thể resize matting input theo giới hạn cấu hình, sau đó resize alpha về kích thước gốc; phải ghi rõ trong metadata và benchmark việc mất chi tiết.
- Không batch nhiều crops.
- Log VRAM trước/sau matting và peak allocated memory.

### Dependencies

Ưu tiên tích hợp ViTMatte qua `transformers` API hiện có/được cập nhật có kiểm soát. Tránh cài full Detectron2 chỉ để dùng ViTMatte nếu Transformers class hoạt động ổn.

`doc-dewarping` README yêu cầu Python 3.12+ và chỉ cần NumPy + OpenCV Headless cho runtime; có thể benchmark riêng. Không cần kéo toàn bộ dependency vào image server nếu chỉ chạy một spike riêng.

Không nâng cấp `torch`, `torchvision`, `transformers`, CUDA hoặc các package lớn một cách không kiểm soát. Trước khi chỉnh `requirements`, ghi lại phiên bản đang chạy trong Colab và test lại cả SAM 3/Qwen.

---

## 11. Testing & acceptance criteria

### Phase A — Matting isolated test

Dùng 5–10 ảnh có mask SAM 3 đã được designer duyệt:

1. Patch có viền tua rua.
2. Chữ thêu nhỏ.
3. White-on-white embroidery.
4. Patch có nền vải tương phản rõ.
5. Graphic in phẳng, viền cứng.
6. Artwork trên áo tối màu.

Mỗi ảnh tạo ba kết quả:

- Original binary SAM alpha.
- ViTMatte alpha với trimap bảo thủ.
- ViTMatte alpha với trimap unknown rộng hơn.

Đánh giá bằng mắt ở zoom 100%, 200%, 400%:

- Có giữ được sợi vải/đường chỉ không?
- Có làm mất nét nhỏ không?
- Có xuất hiện halo hoặc background spill không?
- Alpha có mềm hợp lý hay bị trong suốt quá mức?
- Designer có thích output matting hơn original mask không?
- Processing time và peak VRAM có chấp nhận được không?

Không bật matting mặc định cho tới khi benchmark chứng minh nó hữu ích với POD artwork.

### Phase B — Geometry tests

- Một patch gần phẳng bị chụp nghiêng: kiểm tra homography.
- Một đường chữ cong trên mũ: thử TPS thủ công.
- Một nhãn trên chai/lon: thử `doc-dewarping --scene` riêng.
- Một mảnh vải nhăn/gấp: ghi nhận giới hạn; không cố ép dewarp nếu không có đủ landmarks.

Kiểm tra RGB và alpha luôn khớp nhau sau warp.

### Automated tests bắt buộc

**Trimap tests:**

- Output chỉ có `{0,128,255}`.
- Sure-FG nằm trong binary mask.
- Sure-BG nằm ngoài dilated mask.
- Unknown region nằm giữa.
- Empty mask / tiny mask / one-pixel details không crash.
- Erosion-empty fallback có test.

**Matting tests (mock model, CPU):**

- Input image/mask mismatch trả lỗi rõ.
- Alpha output được clamp `[0,1]`.
- Output size khớp input.
- Original RGB không bị thay đổi trong bước alpha composition.
- Original alpha được nhân đúng nếu input là RGBA.

**Dewarp tests:**

- Identity transform giữ kích thước và gần như giữ pixel.
- Perspective transform đưa bốn góc nguồn về vị trí đích.
- TPS identity control points không làm lệch ảnh quá mức.
- RGB và alpha dùng cùng mapping.
- Outside warped region có alpha = 0.

**API/frontend tests:**

- Endpoint post-process hoạt động với fake engine.
- Request lock ngăn hai GPU requests chạy đồng thời.
- Disabled feature không làm thay đổi `/api/v1/segment`.
- UI có thể quay lại original candidate nếu refine/dewarp thất bại.

---

## 12. Thứ tự triển khai bắt buộc

### P1 — ViTMatte-S prototype (ưu tiên đầu tiên)

1. Đọc Matte Anything README và `matte_anything.py`.
2. Tạo `trimap_generator.py`.
3. Tạo `matting_engine.py` dùng Transformers ViTMatte-S.
4. Viết notebook/Colab smoke test độc lập, chỉ chạy 1 selected mask.
5. So sánh output trên 5–10 ảnh POD thực tế.
6. Nếu kết quả cải thiện, mới tích hợp FastAPI + frontend.

### P2 — Perspective correction

1. Tạo `perspective_transform.py`.
2. Thêm UI chọn 4 góc.
3. Warp RGB + alpha/mask bằng một transform.
4. Thêm tests và metadata.

### P3 — TPS / Mesh Warp

1. Tạo `mesh_warp.py`.
2. UI cho designer thêm/move control points.
3. TPS inverse mapping.
4. Warp RGB + alpha đồng bộ.
5. Benchmark trên chữ cong và patch trên bề mặt cong.

### P4 — doc-dewarping benchmark

1. Chạy riêng trên chai/cốc/lon có nhãn cong.
2. Thử một số ảnh mũ/chữ cong để xác định giới hạn.
3. Chỉ tích hợp nếu một nhóm sản phẩm thực tế có kết quả đủ tốt.

---

## 13. Những việc KHÔNG làm trong task này

- Không thay SAM 3 hoặc Qwen.
- Không thêm GroundingDINO.
- Không chạy full Matte Anything stack.
- Không thêm BiRefNet ở phase đầu; chưa có bằng chứng nó giải quyết tốt hơn vấn đề hiện tại.
- Không thêm generative fill, diffusion redraw hoặc text/logo reconstruction.
- Không auto-flatten mọi artwork.
- Không ép dùng doc-dewarping cho vải/mũ/balo nếu geometry không phù hợp.
- Không fine-tune ViTMatte ngay; trước hết đánh giá pretrained checkpoint.
- Không thay đổi định dạng/API hiện tại gây breaking changes.
- Không bật matting/dewarp mặc định.

---

## 14. Tài liệu và repositories tham khảo

### A. Matte Anything — bắt buộc đọc

- GitHub: https://github.com/hustvl/Matte-Anything
- README: https://github.com/hustvl/Matte-Anything/blob/main/README.md
- Main implementation: https://github.com/hustvl/Matte-Anything/blob/main/matte_anything.py
- Config: https://github.com/hustvl/Matte-Anything/blob/main/configs/matte_anything.py

Dùng để tham khảo cách tạo pseudo-trimap, điều chỉnh erosion/dilation, nhận foreground/background hints và gọi ViTMatte. Không copy cả stack dependencies.

### B. ViTMatte — model chính cho edge refinement

- Official GitHub: https://github.com/hustvl/ViTMatte
- Official inference script: https://github.com/hustvl/ViTMatte/blob/main/inference.py
- Hugging Face checkpoint: https://huggingface.co/hustvl/vitmatte-small-composition-1k
- Transformers docs: https://huggingface.co/docs/transformers/model_doc/vitmatte

### C. doc-dewarping — benchmark curved labels/text

- GitHub: https://github.com/PINTO0309/doc-dewarping
- README: https://github.com/PINTO0309/doc-dewarping/blob/main/README.md
- Core dewarp implementation: https://github.com/PINTO0309/doc-dewarping/blob/main/src/dewarping/dewarp.py
- Geometry model: https://github.com/PINTO0309/doc-dewarping/blob/main/src/dewarping/model.py
- Scene mode / CLI: https://github.com/PINTO0309/doc-dewarping/blob/main/src/dewarping/cli.py

### D. OpenCV — perspective geometry

- Geometric transformations: https://docs.opencv.org/4.x/da/d6e/tutorial_py_geometric_transformations.html
- `getPerspectiveTransform` / `warpPerspective`: https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html
- `remap`: https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html

---

## 15. Deliverables sau khi coding agent hoàn tất

1. `server_reference/postprocess/` modules có unit tests.
2. ViTMatte-S lazy loader và Colab load/config integration.
3. Endpoint `/api/v1/postprocess/matte` hoạt động.
4. Perspective correction tool có preview và API.
5. TPS/mesh warp có prototype và tests (có thể feature-flag nếu chưa đạt chất lượng).
6. UI thêm Post-process panel sau khi chọn candidate.
7. Output giữ riêng Original / Refined / Flattened.
8. Cập nhật README, `docs/API_CONTRACT.md`, `docs/TESTING.md`, project plan và generated Colab notebook.
9. Report ngắn gồm:
   - Files changed.
   - Dependencies added/updated.
   - VRAM/time benchmark trên T4.
   - Kết quả so sánh original mask vs ViTMatte.
   - Ảnh ví dụ homography/TPS.
   - Những giới hạn chưa giải quyết.
10. Tất cả tests cũ và mới phải pass.

**Definition of done:** người dùng chọn một candidate SAM 3, có thể tùy chọn refine edge bằng ViTMatte-S, tùy chọn làm phẳng bằng perspective/TPS, so sánh kết quả và export PNG; nếu tắt post-processing thì hệ thống vẫn hoạt động đúng như trước khi có thay đổi.
