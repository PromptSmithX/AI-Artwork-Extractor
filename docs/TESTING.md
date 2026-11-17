# Kế hoạch & Danh mục Kiểm thử — AI Artwork Extractor MVP

Tài liệu này xác định danh mục kiểm thử chức năng (F01–F21), danh sách bộ dữ liệu mẫu (Dataset Smoke Test), tiêu chí nghiệm thu demo và quy trình kiểm thử thủ công (Phase A & Phase B) trên Colab T4 cho dự án **AI Artwork Extractor MVP** (bao gồm module Hậu xử lý Post-processing).

Căn cứ thiết kế:
- Kế hoạch tổng thể: [AI_Artwork_Extractor_MVP_Project_Plan.md](../AI_Artwork_Extractor_MVP_Project_Plan.md) (§12).
- Đặc tả kỹ thuật API: [API_CONTRACT.md](API_CONTRACT.md).
- Tài liệu thiết kế hậu xử lý: [POSTPROCESSING_PIPELINE_IMPLEMENTATION_BRIEF.md](../POSTPROCESSING_PIPELINE_IMPLEMENTATION_BRIEF.md) (§8, §11).
- Hướng dẫn vận hành: [README.md](../README.md).

---

## 1. Functional Test Checklist (F01–F21)

Bảng dưới đây ánh xạ chi tiết 21 ca kiểm thử chức năng cho giao diện **React Web UI** (`web_app/`, Vite + React 19 + TypeScript), Colab API backend FastAPI, và các module xử lý hậu kỳ (Edge Refinement & Geometry Dewarp). Các mục tự động hóa được kiểm thử qua:
- Bộ test backend Python: `pytest` trong thư mục `tests/` (183 tests passed trên CPU với fake/mock engines, không cần GPU).
- Bộ test frontend Web UI: `Vitest` trong `web_app/` (119 passed, 2 skipped).

| ID | Tên ca kiểm thử | Các bước thực hiện (Steps) | Kết quả mong đợi (Expected) | Trạng thái tự động hóa |
|---|---|---|---|---|
| **F01** | Kiểm tra kết nối khi Colab API online | 1. Khởi chạy FastAPI backend (hoặc fake server `python -m server_reference.run_local_fake --port 8765 --token <token>`).<br>2. Mở Web UI (`cd web_app && npm run dev` -> http://localhost:5173).<br>3. Bấm nút trạng thái 'Cài đặt kết nối API' trên header, nhập URL và token, bấm 'Lưu & Kiểm tra kết nối'. | Header hiển thị trạng thái **Đã kết nối (Connected)** màu xanh kèm GPU, SAM 3, Qwen; cấu hình được lưu vào `localStorage`; toast báo thành công. | **Automated** (`tests/server/test_api.py::test_health_without_auth`, `web_app/src/core/api/client.test.ts`, `web_app/src/state/store.test.ts`, `web_app/src/features/connection/ConnectionModal.test.tsx`) + Manual trên UI |
| **F02** | Upload ảnh định dạng JPG/JPEG | 1. Kéo thả hoặc click chọn file ảnh `.jpg` / `.jpeg` tại UploadDropzone panel bên trái.<br>2. Kiểm tra khung hiển thị ảnh và thông tin kích thước (ImageInfo). | Ảnh hiển thị rõ ràng trên Canvas trung tâm, đúng tỷ lệ khung hình gốc (aspect ratio); panel ImageInfo ghi nhận đúng kích thước `naturalWidth × naturalHeight` và dung lượng; ảnh tự động fit khung nhìn. | **Automated** (`tests/server/test_api.py::test_assistant_endpoints`, `web_app/src/state/store.test.ts`) + Manual trên UI |
| **F03** | Upload ảnh định dạng PNG có alpha | 1. Chọn file ảnh `.png` (có thể chứa sẵn kênh alpha trong suốt).<br>2. Xem hiển thị trên Canvas và gửi yêu cầu phân đoạn qua API. | Ảnh hiển thị mượt mà trên Canvas; API xử lý và bảo toàn giá trị alpha gốc (`orig_alpha * mask`); pixel RGB nguyên vẹn không bị lem, đổi màu hay bệt viền. | **Automated** (`tests/server/test_export.py::test_export_rgba_input_alpha_preserved`, `tests/server/test_api.py::test_segment_modes_success`) + Manual trên UI |
| **F04** | Trích xuất với Text Prompt | 1. Nhập prompt tiếng Anh (vd: `embroidered patch`) vào ô SAM Prompt.<br>2. Chọn mode `Text` (phím `T` hoặc click nút Text trong ModeSelector).<br>3. Bấm **Bóc tách Artwork** (hoặc nhấn `R` / `Ctrl+Enter`). | Server xử lý thành công, trả về file ZIP `result.zip`; Web UI giải nén bằng JSZip và hiển thị danh sách candidate mask tương ứng trên thanh CandidateStrip. | **Automated** (`tests/server/test_api.py::test_segment_modes_success`, `tests/server/test_sam3_engine.py`, `web_app/src/core/api/client.test.ts`, `web_app/src/state/store.test.ts`) + Manual trên Colab GPU |
| **F05** | Vẽ Bounding Box và chạy Box mode | 1. Chọn mode `Box` (phím `B` hoặc click nút Box).<br>2. Dùng chuột kéo vẽ khung chữ nhật bao quanh artwork trên Canvas (hỗ trợ resize và phím `Esc`/`Del` để xóa).<br>3. Bấm **Bóc tách Artwork** (hoặc `R` / `Ctrl+Enter`). | Tọa độ box được quy đổi sang pixel ảnh gốc dựa trên `naturalWidth/naturalHeight`, chuẩn hóa `[cx, cy, w, h]` trong khoảng `[0, 1]`; SAM 3 nhận đúng bbox và trả về mask bao quanh đối tượng. | **Automated** (`web_app/src/core/geometry/box.test.ts`, `web_app/src/state/store.test.ts`, `web_app/src/features/canvas/SvgBoxOverlay.test.tsx`, `tests/server/test_api.py::test_segment_modes_success`) + Manual trên Colab GPU |
| **F06** | Kết hợp Text + Box mode | 1. Chọn mode `Text + Box`.<br>2. Nhập prompt tiếng Anh (vd: `logo embroidery`).<br>3. Vẽ bounding box định vị vùng cần lấy trên Canvas.<br>4. Bấm **Bóc tách Artwork**. | Server nhận cả text prompt và bbox; kết quả candidate được cô lập chính xác theo cả ngữ nghĩa mô tả lẫn vị trí khoanh vùng mục tiêu. | **Automated** (`tests/server/test_api.py::test_segment_modes_success`, `web_app/src/state/store.test.ts`, `web_app/src/core/api/client.test.ts`) + Manual trên Colab GPU |
| **F07** | Yêu cầu Qwen gợi ý prompt bằng tiếng Việt | 1. Upload ảnh sản phẩm.<br>2. Nhập câu yêu cầu bằng tiếng Việt tự nhiên (vd: *"Lấy toàn bộ patch vuông ở ngực áo"*).<br>3. Bấm **Gợi ý prompt** (Ask Qwen). | Qwen3-VL-4B phân tích ảnh và trả về JSON: `target_description` (tiếng Việt), `sam_prompt` (tiếng Anh ngắn gọn), `alternative_prompts` (tiếng Anh); hiển thị trong thẻ SuggestionCard và tự động điền vào ô SAM Prompt nếu ô đang trống. | **Automated** (`tests/assistant/test_assistant.py`, `tests/assistant/test_parser.py`, `tests/server/test_api.py`, `web_app/src/core/api/client.test.ts`, `web_app/src/state/store.test.ts`, `web_app/src/features/prompt/SuggestionCard.test.tsx`) + Manual trên Colab GPU |
| **F08** | Chỉnh sửa prompt do Qwen đề xuất | 1. Nhận prompt do Qwen đề xuất trong ô SAM Prompt.<br>2. Sửa đổi nội dung prompt thủ công (hoặc click chọn chip alternative prompt trên SuggestionCard).<br>3. Bấm **Bóc tách Artwork**. | Khi click chip alternative prompt, ô SAM Prompt cập nhật ngay lập tức; không tự động ghi đè nếu designer đã tự sửa; hiển thị cảnh báo màu vàng nếu nhập ký tự tiếng Việt (non-ASCII); SAM 3 thực thi chính xác theo prompt cuối cùng đã xác nhận. | **Automated** (`web_app/src/features/prompt/SuggestionCard.test.tsx`, `web_app/src/state/store.test.ts`, `web_app/src/features/prompt/SamPromptInput.test.tsx`, `web_app/src/core/config/storage.test.ts`, `tests/server/test_api.py`) + Manual trên UI |
| **F09** | Xử lý khi có nhiều candidate masks | 1. Chạy prompt chung cho sản phẩm có nhiều chi tiết tương đồng.<br>2. Kiểm tra thanh CandidateStrip ở đáy màn hình. | UI hiển thị danh sách thẻ CandidateCard sắp xếp theo confidence score giảm dần, kèm thumbnail overlay, score % và kích thước px; hỗ trợ phím mũi tên `←` / `→` để duyệt nhanh; không tự chọn thay người dùng. | **Automated** (`tests/server/test_export.py`, `tests/server/test_api.py`, `web_app/src/core/zip/parseResult.test.ts`, `web_app/src/features/candidates/CandidateStrip.test.tsx`, `web_app/src/features/candidates/CandidateCard.test.tsx`) + Manual trên UI |
| **F10** | Chọn candidate và xem trước (Preview) | 1. Click chọn một candidate cụ thể trên CandidateStrip hoặc bấm 'Mở kiểm tra chi tiết ↗'.<br>2. Chuyển đổi qua lại giữa các tab: Overlay, Cutout, Mask.<br>3. Đổi chế độ nền (Lưới caro Checkerboard / Nền tối Dark). | Modal phóng to hiển thị chính xác ảnh; tab Overlay hiển thị viền phủ màu; tab Cutout hiển thị hình tách nền trên lưới trong suốt hoặc nền tối; tab Mask hiển thị nhị phân đen/trắng; hiển thị đầy đủ thông số kỹ thuật (score, bbox, mask area). | **Automated** (`web_app/src/features/preview/CandidatePreviewModal.test.tsx`, `tests/server/test_export.py`) + Manual trên UI |
| **F11** | Tải Transparent PNG giữ nguyên pixel gốc & Ghép Full Cutout in-browser | 1. Tại ExportPanel hoặc trong PreviewModal, bấm tải Cutout Crop (cắt sát viền kèm padding) hoặc Full Cutout (nguyên khổ canvas), hoặc tải file ZIP tổng hợp.<br>2. Mở kiểm tra file PNG trên Photoshop / viewer. | File PNG có kênh alpha thực sự; RGB trong vùng mask bảo toàn 100% pixel gốc; với profile `lean` (mặc định), Web UI tự ghép tái tạo `full cutout` nguyên khổ canvas bằng cách vẽ `cutout_crop` lên canvas trong suốt kích thước `image_size` tại vị trí `crop_box_xyxy_px`, bảo đảm pixel-exact. | **Automated** (`tests/server/test_export.py`, `web_app/src/core/export/fullCutout.test.ts`, `web_app/src/state/store.test.ts`) + Manual verification |
| **F12** | Ứng xử khi Colab / Tunnel bị ngắt kết nối | 1. Dừng Cloudflare tunnel hoặc tắt server backend.<br>2. Thao tác trên Web UI (bấm Bóc tách hoặc mở ConnectionModal). | Web UI không bị crash trắng trang; thanh trạng thái chuyển sang màu đỏ (**Disconnected**); hiển thị Toast thông báo lỗi mất kết nối; hướng dẫn mở 'Cài đặt kết nối API' để kiểm tra hoặc cập nhật URL mới. | **Automated** (`web_app/src/core/api/client.test.ts`, `web_app/src/state/store.test.ts`) + Manual simulation |
| **F13** | Kiểm tra phân quyền Bearer Token | 1. Gửi request không kèm header `Authorization` hoặc kèm sai token.<br>2. Thử nhập sai token trong ConnectionModal và bấm 'Lưu & Kiểm tra'. | Server từ chối request với mã lỗi HTTP **401 Unauthorized** (`{"detail": "..."}`); Web UI hiển thị Toast lỗi xác thực không thành công; không cho phép truy cập trái phép. | **Automated** (`tests/server/test_api.py`, `web_app/src/core/api/client.test.ts`, `web_app/src/features/connection/ConnectionModal.test.tsx`) |
| **F14** | Khả năng tự phục hồi khi Qwen OOM / tắt | 1. Giả lập trường hợp Qwen bị lỗi bộ nhớ VRAM hoặc bị tắt (`ENABLE_QWEN=False`).<br>2. Thực hiện trích xuất thủ công với SAM 3 trên Web UI. | Qwen tự ngắt tải an toàn, trả về 503 cho endpoint assistant; header/modal hiển thị Qwen không khả dụng; panel Assistant thông báo trạng thái; luồng trích xuất thủ công với SAM 3 (`text`, `box`, `text_box`) vẫn hoạt động độc lập bình thường. | **Automated** (`tests/server/test_api.py`, `tests/assistant/test_assistant.py`, `web_app/src/core/api/client.test.ts`) + Manual trên Colab |
| **F15** | Sinh Trimap và cơ chế Fallback thích ứng | 1. Truyền binary mask vào `generate_trimap` với kernel size và iterations tùy chỉnh.<br>2. Thử nghiệm các ca biên: mask rỗng (`EmptyMaskError`), mask quá nhỏ (<16px), chi tiết 1-pixel.<br>3. Thử nghiệm xói mòn (erosion) làm mất toàn bộ tiền cảnh. | Trimap tạo ra chỉ chứa 3 giá trị `{0, 128, 255}`; sure-FG nằm gọn trong mask; sure-BG nằm ngoài dilated mask; khi erosion làm rỗng sure-FG, thuật toán tự động giảm kernel/iterations và fallback an toàn về mask gốc kèm cảnh báo; phát hiện và cảnh báo vùng chạm biên crop. | **Automated** (`tests/postprocess/test_trimap.py` — 10 tests) |
| **F16** | Tinh chỉnh viền ViTMatte-S & Alpha Compositing | 1. Khởi tạo `MattingEngine` (lazy loading) và `FakeMattingEngine` trên CPU.<br>2. Chạy `refine()` với ảnh RGB/RGBA và mask.<br>3. Kiểm tra tự động thu nhỏ nếu kích thước > `max_side` (1536px) và phóng to alpha trở lại.<br>4. Ghép alpha với RGB qua `compose_rgba`. | Engine nạp lười thành công; alpha output được kẹp chặt trong `[0.0, 1.0]`; sure-FG=1.0, sure-BG=0.0; pixel RGB giữ nguyên byte-exact 100%; kênh alpha được nhân chính xác nếu ảnh đầu vào có alpha; uint8 chỉ được làm tròn ở bước cuối (không threshold). | **Automated** (`tests/postprocess/test_matting.py` — 11 tests) |
| **F17** | Nắn thẳng phối cảnh 4 góc (Perspective Transform) | 1. Đặt 4 điểm góc nguồn theo chiều kim đồng hồ (TL → TR → BR → BL).<br>2. Kiểm tra các điều kiện suy biến: điểm ngoài ảnh (>1px), điểm thẳng hàng, tứ giác không lồi (non-convex), thứ tự ngược chiều kim đồng hồ.<br>3. Warp đồng thời RGB và alpha/mask bằng ma trận Homography $H$. | Kiểm tra toán học bắt chính xác các tứ giác suy biến và trả về lỗi rõ ràng (HTTP 422); tự động suy ra kích thước đầu ra nếu chưa có; RGB và alpha được biến đổi bằng cùng một ánh xạ; vùng ngoài biên biến đổi nhận alpha = 0.0 (trong suốt). | **Automated** (`tests/postprocess/test_perspective.py` — 12 tests) |
| **F18** | Làm phẳng bằng lưới điểm điều khiển TPS Mesh Warp | 1. Cung cấp $N \ge 3$ điểm điều khiển nguồn và đích.<br>2. Kiểm tra các ca lỗi: số điểm lệch nhau, điểm trùng nhau (<0.5px), điểm thẳng hàng.<br>3. Sinh lưới tự động bằng `default_grid_points` (lưới 3×3 = 9 điểm).<br>4. Xây dựng inverse map bằng SciPy `RBFInterpolator` (kernel thin_plate_spline) và tính toán qua `cv2.remap` chia chunk (131,072 px/chunk). | Inverse map mượt mà, không sinh lỗ thủng pixel; chia chunk giúp khống chế đỉnh tiêu thụ RAM; RGB và alpha biến đổi đồng bộ tuyệt đối; vùng ngoài khung nhận alpha = 0.0. | **Automated** (`tests/postprocess/test_mesh_warp.py` — 12 tests) |
| **F19** | Pipeline hậu xử lý & Endpoints FastAPI Postprocess | 1. Gửi request `POST /api/v1/postprocess/matte` với image và mask.<br>2. Gửi request `POST /api/v1/postprocess/dewarp` với mode perspective/tps.<br>3. Kiểm tra khóa đơn nhiệm (409 Conflict khi gửi song song).<br>4. Kiểm tra khi `enable_matting = False` (HTTP 503) và khi CUDA OOM (HTTP 507). | Endpoints phản hồi HTTP 200 kèm file ZIP chứa PNGs và JSON metadata chuẩn schema Pydantic; bắt giữ lỗi OOM an toàn trả về 507 và không ảnh hưởng tới SAM 3; không log dữ liệu nhị phân hoặc token. | **Automated** (`tests/postprocess/test_pipeline.py` — 11 tests, `tests/server/test_postprocess_api.py` — 12 tests) |
| **F20** | Web UI Post-process Panel & Multi-version Export | 1. Chọn candidate mask để mở panel Hậu xử lý.<br>2. Bật 'Refine edges', chỉnh slider kernel lẻ, bấm 'Preview refinement', duyệt qua các tab xem trước và thanh trượt so sánh CompareSlider.<br>3. Bật 'Flatten artwork', click 4 góc (Perspective) hoặc dùng lưới 3×3 (TPS), bấm 'Preview flatten'.<br>4. Bấm Apply hoặc Discard.<br>5. Chọn phiên bản xuất (`Original`, `Refined`, `Flattened`) trong ExportPanel. | Giao diện điều khiển mượt mà, phản ánh đúng trạng thái opt-in; khi Apply, phiên bản xuất mới xuất hiện trong SegmentedControl; Web UI tự động ghép full-canvas refined cutout losslessly; tải về đúng asset đã chọn mà không bao giờ ghi đè kết quả gốc. | **Automated** (`web_app/src/features/postprocess/PostprocessPanel.test.tsx`, `SvgFlattenOverlay.test.tsx`, `web_app/src/features/export/ExportPanel.test.tsx`, `web_app/src/state/store.test.ts`, `web_app/src/core/zip/parsePostprocess.test.ts`, `web_app/src/core/export/fullCutout.test.ts`) |
| **F21** | Tích hợp Colab Runtime & Sinh Notebook tự động | 1. Chạy script sinh notebook `colab/build_notebook.py`.<br>2. Kiểm tra cell cấu hình 1b: `ENABLE_VITMATTE`, `VITMATTE_MAX_SIDE`, `VITMATTE_MIN_FREE_VRAM_GB`, `MAX_POSTPROCESS_SIDE`.<br>3. Kiểm tra hook `before_matting`: tự động giải phóng Qwen khi VRAM trống < 1.5GB.<br>4. Kiểm tra cell smoke test kiểm tra cả dewarp và matte qua Public Cloudflare Tunnel. | Notebook được sinh tự động đồng bộ 100% với mã nguồn tham chiếu; unit tests cho runtime Colab và notebook generator đều pass; smoke test Colab kiểm thử thành công qua tunnel. | **Automated** (`tests/colab/test_notebook_generation.py` — 22 tests, `tests/colab/test_server_main.py` — 19 tests) |

---

## 2. Dataset Smoke Test (Bộ ảnh thực tế)

Bộ ảnh mockup sản phẩm thực tế được mở rộng để đánh giá toàn diện cả tính năng phân đoạn SAM 3 lẫn các module hậu xử lý (Edge Refinement & Dewarping):

| STT | Loại sản phẩm & Đặc điểm test case | Mục tiêu kiểm thử SAM 3 & Prompt | Mục tiêu kiểm thử Hậu xử lý (Post-process) |
|---|---|---|---|
| **D01** | **Baseball Cap (Mũ lưỡi trai)**<br>Có patch thêu huy hiệu lớn ở mặt trước. | Tách trọn vẹn toàn bộ patch (`entire_patch`) bao gồm viền thêu nổi. | Thử nghiệm **Perspective** hoặc **TPS Mesh Warp** để làm phẳng bề mặt cong hình vòm của mũ. |
| **D02** | **T-Shirt (Áo thun)**<br>Họa tiết in lụa / kỹ thuật số đồ họa phẳng (graphic print). | Chế độ `inner_artwork` trích xuất đúng họa tiết in, đục thủng các vùng rỗng. | Thử nghiệm **ViTMatte** để làm mịn rìa hạt in lụa; kiểm tra không làm mất chi tiết mảnh. |
| **D03** | **Hoodie (Áo nỉ có mũ)**<br>Có chữ thêu nổi dạng cong và logo thương hiệu ở ngực. | Qwen diễn giải đúng câu lệnh tiếng Việt *"chữ thêu cong"* thành prompt SAM 3. | Dùng **TPS Mesh Warp** (đặt các điểm kiểm soát dọc theo dòng chữ cong) để nắn chữ thêu về dạng thẳng nằm ngang. |
| **D04** | **Backpack (Balo vải)**<br>Có patch cao su / da / vải gắn trên nền vải dù thô ráp. | Phân biệt chất liệu giữa bề mặt patch và chất liệu nền vải dù. | Nắn thẳng phối cảnh patch bị chụp từ góc nghiêng của túi balo. |
| **D05** | **Multi-Artwork Product**<br>Sản phẩm có nhiều nhãn mác, hình in và tem tag. | SAM 3 sinh nhiều candidate masks; UI hiển thị danh sách để designer chọn. | Sau khi chọn candidate mong muốn, áp dụng riêng biệt Refine hoặc Flatten cho candidate đó. |
| **D06** | **Fringed Patch (Patch viền xù / tua rua)**<br>Patch thêu có sợi chỉ tưa ra ngoài viền vải. | Thử thách độ chi tiết của mask tại đường biên phức tạp. | **Trường hợp trọng tâm của ViTMatte:** Đánh giá khả năng bóc tách sợi chỉ tưa và lông tơ viền vải mượt mà hơn mask nhị phân SAM 3. |
| **D07** | **White-on-White Challenge**<br>Patch nền vải trắng / thêu chỉ trắng trên áo trắng/kem. | Thử thách tách đối tượng có độ tương phản cực thấp so với nền. | Tinh chỉnh trimap và kiểm tra ViTMatte có giữ được viền nổi của sợi chỉ trắng mà không bị nuốt mất hay không. |

---

## 3. Tiêu chí Nghiệm thu Demo Thành công (Demo Success Criteria)

Phiên demo được xem là **thành công trọn vẹn** khi đạt được tất cả các tiêu chí sau:

- [ ] **Trải nghiệm Designer hoàn chỉnh trên Trình duyệt (Web UI):** Mở ứng dụng React Web UI (Vite + React 19 + TypeScript), kết nối ổn định tới Colab backend qua Cloudflare Quick Tunnel (hoặc Fake Server cục bộ khi phát triển).
- [ ] **Hỗ trợ 2 luồng trích xuất linh hoạt:** Luồng thủ công (Manual: nhập prompt tiếng Anh, vẽ box trên Canvas) và Luồng trợ lý (Assistant: hỏi Qwen tiếng Việt tự nhiên, duyệt prompt).
- [ ] **Đầy đủ 3 chế độ trích xuất:** Chạy ổn định cả 3 mode `text`, `box`, và `text_box`.
- [ ] **Đánh giá Candidates minh bạch:** Hiển thị danh sách tất cả các candidate mask do SAM 3 trả về kèm theo điểm số tự tin (`score`) và bounding box trên thanh CandidateStrip; designer toàn quyền chọn candidate chính xác.
- [ ] **Module Hậu xử lý Tùy chọn (Opt-in Post-process):**
  - Designer có thể tùy chọn bật **Refine edges (ViTMatte-S)** để làm mềm đường biên sợi chỉ.
  - Designer có thể tùy chọn bật **Flatten artwork** (Perspective 4 góc hoặc Mesh TPS control points) để nắn thẳng artwork bị nghiêng hoặc cong.
  - Các tính năng hậu xử lý mặc định TẮT và không can thiệp tự động khi chưa có sự duyệt của designer.
- [ ] **Nguyên tắc Bảo toàn Kết quả gốc (Original Preservation):**
  - Kết quả cutout gốc từ SAM 3 **luôn luôn được giữ lại nguyên vẹn** và có thể quay về hoặc tải về bất kỳ lúc nào.
  - Pixel RGB luôn được bảo toàn trung thực 100% từ ảnh đầu vào (hoặc ảnh sau khi warp hình học), không sử dụng bất kỳ công nghệ AI generative/inpainting vẽ lại nét nào.
- [ ] **Đa phiên bản Xuất ảnh (Multi-version Export):** ExportPanel hỗ trợ xuất linh hoạt theo phiên bản designer mong muốn: `Original SAM Cutout`, `Refined Cutout`, hoặc `Flattened Artwork`.
- [ ] **Cách ly & Chịu lỗi (Fault Tolerance):**
  - Nếu Qwen gặp sự cố VRAM OOM hoặc chưa được nạp, SAM 3 vẫn hoạt động bình thường.
  - Nếu ViTMatte gặp sự cố CUDA OOM, server trả về mã lỗi 507, giải phóng bộ nhớ và giữ nguyên vẹn kết quả SAM 3 mà không làm sập tiến trình.
- [ ] **Không phụ thuộc API trả phí:** Toàn bộ giải pháp vận hành hoàn toàn trên hạ tầng mã nguồn mở và GPU miễn phí (Google Colab Tesla T4 16GB).

---

## 4. Hướng dẫn Chạy Kiểm thử Tự động Local

Hệ thống được kiểm thử tự động toàn diện cả backend (Python) lẫn frontend (React TypeScript) trên máy phát triển mà không cần GPU:

### 1. Kiểm thử Backend Python (`pytest`)

Chuẩn bị môi trường (đã bao gồm `opencv-python-headless` và `scipy`):
```bash
pip install -r requirements-dev.txt
```

Chạy toàn bộ 183 bài test backend:
```bash
python -m pytest -v
```
*(Kết quả: `183 passed` trên môi trường CPU).*

Chạy riêng các nhóm test hậu xử lý:
```bash
# Kiểm thử trimap generator (10 tests)
python -m pytest tests/postprocess/test_trimap.py -v

# Kiểm thử ViTMatte engine và FakeMattingEngine (11 tests)
python -m pytest tests/postprocess/test_matting.py -v

# Kiểm thử 4-point perspective transform (12 tests)
python -m pytest tests/postprocess/test_perspective.py -v

# Kiểm thử Thin Plate Spline mesh warp (12 tests)
python -m pytest tests/postprocess/test_mesh_warp.py -v

# Kiểm thử postprocess pipeline (11 tests)
python -m pytest tests/postprocess/test_pipeline.py -v

# Kiểm thử FastAPI endpoints postprocess (12 tests)
python -m pytest tests/server/test_postprocess_api.py -v

# Kiểm thử sinh notebook Colab và server_main (41 tests: 22 notebook generation + 19 server_main)
python -m pytest tests/colab/ -v
```

### 2. Kiểm thử Frontend Web UI (`Vitest`)

Chuẩn bị môi trường:
```bash
cd web_app
npm ci
```

Chạy toàn bộ 121 bài test frontend:
```bash
npm test
```
*(Kết quả kỳ vọng: `119 passed, 2 skipped` trên 20 test files).*

Chạy kiểm tra kiểu dữ liệu TypeScript và linter:
```bash
npm run typecheck
npm run lint
```
*(Kết quả kỳ vọng: 0 errors, 0 warnings).*

---

## 5. Danh mục Kiểm thử Thủ công trên Google Colab T4 (Manual Checklists)

> [!NOTE]
> Đo đạc thực tế về dung lượng VRAM và thời gian thực thi (Benchmark) sẽ do người dùng trực tiếp thực hiện trên môi trường Colab T4 theo các bảng hướng dẫn dưới đây.

### Phase A — Matting Isolated Test Checklist (ViTMatte-S)

Chạy thử nghiệm trên 6 loại ảnh sản phẩm đã có mask SAM 3 được duyệt:
1. **Fringed patch** (Patch có viền tua rua / xù chỉ).
2. **Small embroidered text** (Chữ thêu nét nhỏ).
3. **White-on-white embroidery** (Thêu chỉ trắng trên nền vải trắng/kem).
4. **High-contrast patch** (Patch có viền tương phản mạnh với vải áo).
5. **Flat graphic print** (Hình in phẳng viền cứng).
6. **Dark fabric artwork** (Artwork trên áo/mũ tối màu).

Mỗi ảnh tạo ra bộ ba (triplet) kết quả:
- **(1) Original binary SAM alpha:** Alpha nhị phân cắt thô từ SAM 3.
- **(2) ViTMatte alpha (bảo thủ):** `erode_kernel_px=3`, `dilate_kernel_px=5`, `iterations=1`.
- **(3) ViTMatte alpha (vùng chuyển tiếp rộng):** `erode_kernel_px=5`, `dilate_kernel_px=9`, `iterations=2`.

**Checklist đánh giá bằng mắt ở các mức zoom 100%, 200%, 400%:**
- [ ] **Giữ sợi vải/đường chỉ:** Các sợi chỉ viền xù có được giữ lại mềm mại hay bị xén mất?
- [ ] **Giữ chi tiết nhỏ:** Các nét chữ nhỏ, chấm thêu có bị mờ hoặc đứt đoạn không?
- [ ] **Hiện tượng viền màu (Halo / Spill):** Có bị lem màu nền xung quanh vào rìa artwork không?
- [ ] **Độ mờ hợp lý:** Vùng bán trong suốt (translucent) có tự nhiên hay bị trong suốt quá mức?
- [ ] **Sự ưa thích của Designer:** Kết quả matting có vượt trội và thẩm mỹ hơn mask nhị phân gốc không?
- [ ] **Bộ nhớ VRAM & Thời gian:** Thời gian phản hồi và dung lượng VRAM thực tế đo được trên Colab T4 (kỳ vọng phù hợp tương tác designer, không gây OOM hay ngắt tunnel)?

### Phase B — Geometry Dewarp Test Checklist (Perspective & TPS)

- [ ] **Patch phẳng chụp nghiêng (Perspective):**
  - Click 4 góc theo thứ tự TL → TR → BR → BL.
  - Kiểm tra kết quả nắn thẳng: tỷ lệ cạnh có cân đối, các góc vuông có được phục hồi chính xác không.
- [ ] **Chữ thêu cong trên mũ (TPS Mesh Warp):**
  - Thử nghiệm đặt các điểm kiểm soát dọc theo đường cong của chữ hoặc dùng nút `Lưới (3x3 Grid)`.
  - Kéo các điểm target về đường thẳng; kiểm tra chữ thêu được duỗi thẳng mà nét chữ không bị gãy hoặc răng cưa.
- [ ] **Nhãn cong trên chai/lon:**
  - Đánh giá khả năng làm phẳng nhãn cong bằng TPS.
  - So sánh với mô hình mặt trụ cổ điển: ghi nhận `doc-dewarping` chỉ hoạt động với textline rõ trên mặt trụ hoàn hảo và không áp dụng được cho nếp vải mềm, nhãn thêu.
- [ ] **Vải bị nhăn / gập sâu:**
  - Xác nhận giới hạn hình học: 2D TPS và Homography không thể tái tạo lại phần artwork bị khuất trong nếp gập vải sâu nếu không có mô hình quét 3D.
- [ ] **Đồng bộ RGB và Alpha:**
  - Kiểm tra sau khi nắn phẳng, kênh RGB và kênh Alpha có khớp nối pixel-exact 100% không (không bị lệch rìa hoặc xuất hiện viền đen).
