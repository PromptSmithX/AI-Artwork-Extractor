# AI Artwork Extractor (MVP)

> **English Summary:**  
> AI Artwork Extractor is an MVP tool tailored for print-on-demand (POD) and apparel designers to extract embroidered patches, badges, and artwork prints from product mockup images into clean, transparent-background PNGs using Meta SAM 3 and Qwen3-VL-4B-Instruct. Heavy inference runs on Google Colab (Tesla T4 16GB) exposed via Cloudflare Quick Tunnel, while a modern React web interface (Vite + React 19 + TypeScript) runs locally on the designer's laptop / browser.
> 
> The system includes an optional, opt-in **Post-processing Layer**:
> 1. **Edge Refinement (ViTMatte-S):** Sub-pixel alpha matting via pseudo-trimap generation for soft embroidery threads, fabric fringes, and feathered edges.
> 2. **Perspective Flattening (4 Corners):** Planar homography transformation to square up tilted or skewed patches.
> 3. **Mesh / TPS Dewarping:** 2D Thin Plate Spline control-point mesh deformation to flatten curved typography or artwork on baseball caps, backpacks, and apparel.
> 
> All post-processing features are **opt-in and default OFF**. The original SAM 3 cutout is **always preserved** and never overwritten. Output RGB pixels are **100% strictly preserved** from the input (or geometry-warped) image without generative inpainting or redraw.
>
> *(Phần hướng dẫn chi tiết bên dưới được viết bằng tiếng Việt).*

---

## 1. Giới thiệu & Kiến trúc hệ thống

### 1.1. Mục tiêu dự án
**AI Artwork Extractor** là công cụ MVP hỗ trợ designer thời trang và Print-on-Demand (POD):
- Tải lên ảnh chụp hoặc mockup sản phẩm (áo thun, hoodie, mũ lưỡi trai, balo...).
- Mô tả bằng tiếng Việt tự nhiên để nhận gợi ý prompt tiếng Anh từ trợ lý **Qwen3-VL-4B-Instruct**.
- Hoặc nhập prompt thủ công và khoanh vùng đối tượng bằng **Bounding Box**.
- Chạy mô hình phân đoạn đối tượng tiên tiến **Meta SAM 3** trên Google Colab T4.
- Duyệt qua các mặt nạ ứng viên (candidate masks) kèm điểm tin cậy (confidence score) và bounding box.
- **Hậu xử lý tùy chọn (Opt-in Post-processing):** Tinh chỉnh viền sợi chỉ mềm bằng **ViTMatte-S** hoặc nắn phẳng hình học cong/nghiêng bằng **Perspective / TPS Mesh Warp**.
- Xuất file ảnh PNG nền trong suốt (RGBA) **bảo toàn nguyên vẹn 100% pixel gốc** (không dùng AI tái tạo hay vẽ lại nét) phục vụ thiết kế in ấn và lưu trữ tư liệu.

### 1.2. Sơ đồ kiến trúc tổng thể

```text
┌────────────────────────────────────────────────────────┐
│ LAPTOP / BROWSER                                       │
│                                                        │
│  React Web UI (web_app/)                               │
│  http://localhost:5173                                 │
│  - Upload product image                                │
│  - Interactive Canvas & Box drawing                    │
│  - Ask Qwen Prompt Assistant                           │
│  - Review candidates & live preview                    │
│  - Post-process Panel: Refine Edges / Flatten Artwork  │
│  - Lossless full-cutout composition in-browser         │
│  - Multi-version Export: Original / Refined / Flattened│
└───────────────────────────┬────────────────────────────┘
                            │ HTTPS request (CORS enabled)
                            │ multipart/form-data
                            ▼
┌────────────────────────────────────────────────────────┐
│ CLOUDFLARE QUICK TUNNEL                                │
│ temporary https://xxxxx.trycloudflare.com              │
└───────────────────────────┬────────────────────────────┘
                            │ tunnel to localhost:8000
                            ▼
┌────────────────────────────────────────────────────────┐
│ GOOGLE COLAB — T4 16GB                                 │
│                                                        │
│  FastAPI (Uvicorn background daemon, Single-lock)      │
│     │                                                  │
│     ├── Qwen3-VL-4B Prompt Assistant (4-bit NF4)       │
│     │      image + user intent                         │
│     │      → short English prompt(s)                   │
│     │                                                  │
│     ├── SAM 3 Segmentation Engine                      │
│     │      text / box / text + box                     │
│     │      → candidate masks + scores + boxes          │
│     │                                                  │
│     └── Post-processing Layer (Opt-in, Default OFF)    │
│            ├── Geometry Dewarp (/api/v1/postprocess/dewarp)
│            │     Perspective (4 corners) / TPS Mesh    │
│            │                                           │
│            ├── Edge Refinement (/api/v1/postprocess/matte)
│            │     Trimap Generator → ViTMatte-S Engine  │
│            │                                           │
│            └── Image Export (In-memory ZIP packages)   │
│                  result.zip / matte.zip / dewarp.zip   │
└────────────────────────────────────────────────────────┘
```

> [!NOTE]
> Ảnh sản phẩm không cần tải lên bất kỳ dịch vụ lưu trữ đám mây công khai nào trước. Trình duyệt gửi trực tiếp dữ liệu nhị phân của ảnh qua đường truyền HTTPS tới backend FastAPI trên Colab thông qua Cloudflare Quick Tunnel (đã được bật CORS).

### 1.3. Phạm vi tính năng MVP

#### Có trong MVP:
- Hỗ trợ tải lên ảnh sản phẩm định dạng JPG, JPEG, PNG trên giao diện Web UI (phía backend FastAPI hỗ trợ thêm WebP khi gọi trực tiếp qua API).
- Nhập prompt văn bản thủ công bằng tiếng Anh để SAM 3 tìm kiếm artwork (giao diện tự động cảnh báo màu vàng nếu người dùng nhập ký tự tiếng Việt / non-ASCII vì SAM 3 chỉ hiểu tiếng Anh).
- Vẽ hộp giới hạn (Bounding Box) trực tiếp trên canvas tương tác để định vị khu vực cần tách.
- Hỗ trợ 3 chế độ trích xuất linh hoạt:
  - `text`: Chỉ sử dụng text prompt.
  - `box`: Chỉ sử dụng bounding box.
  - `text_box`: Kết hợp cả text prompt và bounding box để định vị tối ưu.
- Trợ lý AI Qwen3-VL-4B phân tích ảnh và yêu cầu tiếng Việt tự nhiên, tự động gợi ý prompt tiếng Anh ngắn gọn cùng danh sách prompt thay thế (alternative prompts).
- Designer chủ động kiểm tra, chỉnh sửa hoặc lựa chọn prompt thay thế trước khi chạy trích xuất; hệ thống không tự động chạy khi chưa được xác nhận.
- Hiển thị danh sách các candidate masks SAM 3 sinh ra kèm confidence score và bounding box trên thanh Candidate Strip.
- Xem trước trực quan đa chế độ: Mask đen/trắng, Overlay viền màu trên ảnh gốc, và Cutout nền trong suốt (hỗ trợ chuyển đổi giữa nền lưới caro checkerboard và nền tối dark).
- **Hậu xử lý tùy chọn (Opt-in Post-processing):**
  - **Refine edges (ViTMatte-S):** Tinh chỉnh viền alpha matting bán trong suốt cho sợi chỉ thêu tua rua, lông tơ vải dựa trên pseudo-trimap sinh tự động.
  - **Flatten artwork (Perspective & Mesh TPS):** Nắn thẳng phối cảnh 4 góc hoặc làm phẳng chữ/họa tiết cong trên mũ, balo bằng Thin Plate Spline.
- **Xuất kết quả đa phiên bản (Versioned Export):**
  - **Lean Export Profile (mặc định)**: Tối ưu truyền tải siêu tốc qua Cloudflare Quick Tunnel. Server chỉ xuất mask gốc, transparent crop PNG và overlay xem trước thu nhỏ (max side ≤ 768px). Web UI sẽ tự động tái tạo full-canvas cutout losslessly (ghép crop PNG lên canvas trong suốt theo đúng tọa độ pixel gốc), bảo đảm chất lượng **pixel-exact**.
  - **Full Export Profile**: Server xuất đầy đủ file full-canvas cutout RGBA.
  - Cho phép chọn phiên bản xuất: `Original SAM Cutout`, `Refined Cutout`, hoặc `Flattened Artwork`.
  - Xuất gói nén ZIP chứa đầy đủ file ảnh và file `metadata.json` / `geometry.json`.
- Ghi nhận thông tin xử lý cơ bản: prompt, mode, số lượng candidate, thời gian hoàn thành (ms).

#### Chưa làm trong MVP:
- Tự động tách hàng loạt sản phẩm theo đợt (batch processing).
- Tự động chọn candidate thay thế cho designer.
- Bộ cọ quét / tẩy (brush / eraser) chỉnh sửa chi tiết mask từng pixel thủ công.
- Tinh chỉnh điểm tương tác trực tiếp trên SAM (positive / negative points refinement).
- Tự động tái dựng 3D hoặc auto-mesh không cần điểm điều khiển người dùng (công cụ `doc-dewarping` dựa trên textline và mô hình mặt trụ cổ điển đã được chủ động bỏ qua vì không phù hợp với nếp vải mềm, nhãn thêu và bề mặt cong phức tạp).
- Tái tạo ảnh bằng AI sinh hình ảnh mới (generative redraw / inpainting).
- Xuất file Photoshop PSD phân tầng (layered PSD) hoặc tiện ích Photoshop UXP.
- Tự động xếp mẫu khuôn in POD (POD template placement) hoặc tính toán DPI in ấn.
- Hệ thống tài khoản người dùng, đăng nhập, phân quyền hoặc lưu trữ cơ sở dữ liệu.
- Cơ chế hàng đợi (queue / job scheduler) phục vụ nhiều người dùng đồng thời.

---

### 1.4. Tính năng Hậu xử lý (Post-processing) — Opt-in & Default OFF

Lớp hậu xử lý được thiết kế tuân thủ nghiêm ngặt 3 nguyên tắc cốt lõi:
1. **Opt-in & Default OFF:** Mọi tính năng đều mặc định TẮT (`ENABLE_VITMATTE = False` trên Colab; toggles Tắt trên Web UI). Chỉ chạy khi designer chủ động kích hoạt cho candidate đã chọn.
2. **Luôn bảo toàn Cutout SAM 3 gốc:** Kết quả cutout từ SAM 3 không bao giờ bị ghi đè hay thay thế ngoài ý muốn. Designer luôn có thể tải lại bản gốc bất kỳ lúc nào.
3. **Bảo toàn pixel tuyệt đối (Pixel Preservation):** RGB đầu ra luôn trích xuất byte-exact 100% từ pixel ảnh gốc (hoặc pixel ảnh sau biến đổi hình học homography/TPS). Tuyệt đối không dùng mô hình khuếch tán (diffusion) hay inpainting để vẽ lại chữ hay logo.

---

## 2. Cấu trúc thư mục dự án

```text
ai-artwork-extractor/
├── colab/
│   ├── SAM3_Qwen_Artwork_Extraction_Server_Colab.ipynb  # Notebook Colab máy chủ inference
│   ├── build_notebook.py                                # Script đóng gói notebook tự động
│   └── server_main.py                                   # Helper functions hỗ trợ runtime Colab & VRAM hook
├── web_app/                                             # Giao diện Web UI (Vite + React 19 + TypeScript)
│   ├── src/
│   │   ├── core/           # API client, config storage, types, zip parsing, geometry, cutout composer
│   │   ├── state/          # Zustand store quản lý state (bao gồm postprocess state & actions)
│   │   ├── features/       # Feature modules: upload, canvas, prompt, candidates, preview, export, postprocess, connection
│   │   │   ├── postprocess/# PostprocessPanel, SvgFlattenOverlay, tabs, compare slider
│   │   │   └── export/     # ExportPanel hỗ trợ chọn version (Original/Refined/Flattened)
│   │   ├── components/     # UI primitives: Modal, Button, Slider, Toast, Kbd, EmptyState...
│   │   ├── styles/         # CSS design tokens & global themes (dark/light)
│   │   ├── App.tsx         # Layout chính ứng dụng
│   │   └── main.tsx        # Entry point ứng dụng
│   ├── package.json        # Cấu hình dependency npm & scripts (Vite, React, Vitest)
│   ├── vite.config.ts      # Cấu hình Vite dev server & test environment
│   └── tsconfig.json       # Cấu hình TypeScript
├── server_reference/
│   ├── api.py                  # Triển khai FastAPI server trên Colab (/segment, /matte, /dewarp, single-lock)
│   ├── sam3_engine.py          # Wrapper nạp và suy luận Meta SAM 3
│   ├── qwen_prompt_assistant.py# Wrapper nạp và gợi ý prompt Qwen3-VL-4B (4-bit NF4)
│   ├── image_export.py         # Hàm xử lý pixel RGB và xuất ZIP (hỗ trợ lean/full, build_matte_zip, build_dewarp_zip)
│   ├── schemas.py              # Pydantic schemas (HealthResponse, MatteMetadata, DewarpMetadata...)
│   ├── errors.py               # Định nghĩa các ngoại lệ chuẩn
│   ├── fake_engines.py         # Mock engines dùng cho local dev và unit test
│   ├── run_local_fake.py       # Script chạy server giả lập local (--enable-matting/--no-enable-matting)
│   └── postprocess/            # Package xử lý hậu kỳ (Edge Refinement & Dewarping)
│       ├── __init__.py
│       ├── trimap_generator.py # Sinh trimap 3 mức từ binary mask kèm fallback thích ứng
│       ├── matting_engine.py   # ViTMatte-S engine nạp lười (GPU/CPU) và FakeMattingEngine
│       ├── perspective_transform.py # Biến đổi phối cảnh 4 góc (homography) đồng bộ RGB/alpha
│       ├── mesh_warp.py        # Làm phẳng lưới điểm điều khiển Thin Plate Spline (TPS)
│       └── postprocess_pipeline.py  # Điều phối pipeline hậu xử lý (run_matte, run_dewarp)
├── tests/
│   ├── server/                 # Unit & integration tests cho FastAPI, SAM 3 và Postprocess API
│   ├── assistant/              # Unit tests cho Qwen Prompt Assistant
│   ├── colab/                  # Tests kiểm tra notebook generator và server_main
│   └── postprocess/            # Tests riêng biệt cho trimap, matting, perspective, mesh_warp, pipeline
├── docs/
│   ├── API_CONTRACT.md         # Đặc tả chi tiết chuẩn giao tiếp API giữa Web UI và Colab
│   ├── TESTING.md              # Kế hoạch kiểm thử F01–F21, smoke test và manual checklists
│   └── POSTPROCESS_REPORT.md   # Báo cáo kỹ thuật chi tiết về tính năng hậu xử lý
├── AI_Artwork_Extractor_MVP_Project_Plan.md  # Kế hoạch chi tiết dự án MVP
├── POSTPROCESSING_PIPELINE_IMPLEMENTATION_BRIEF.md # Bản đặc tả yêu cầu triển khai hậu xử lý
├── pytest.ini                  # Cấu hình thực thi bộ test pytest
├── requirements-dev.txt        # Thư viện cho môi trường phát triển & kiểm thử local (opencv, scipy)
└── README.md                   # Tài liệu hướng dẫn cài đặt và sử dụng dự án
```

---

## 3. Quick Start — Phần A: Khởi chạy Máy chủ Colab

Phần này hướng dẫn thiết lập máy chủ suy luận trên Google Colab có GPU Tesla T4 (miễn phí).

### Bước 1: Mở Notebook
1. Truy cập [Google Colab](https://colab.research.google.com/).
2. Tải lên hoặc mở notebook `colab/SAM3_Qwen_Artwork_Extraction_Server_Colab.ipynb` từ repository.

### Bước 2: Thiết lập Runtime
1. Trên menu Colab, chọn **Runtime** > **Change runtime type** (Thay đổi loại phiên bản thời gian chạy).
2. Tại mục **Hardware accelerator** (Phần cứng tăng tốc), chọn **T4 GPU**.
3. Khuyến nghị sử dụng Runtime version tiêu chuẩn (2026.07).

### Bước 3: Cấu hình Colab Secrets & Tham số Runtime
Mở biểu tượng chiếc chìa khóa (**Secrets**) ở thanh công cụ bên trái giao diện Colab và thêm các secret sau:
- **`HF_TOKEN`** (*Bắt buộc*): Điền Hugging Face User Access Token (loại **Read**). Tài khoản Hugging Face của bạn cần đã được cấp quyền truy cập vào repository có kiểm duyệt [facebook/sam3](https://huggingface.co/facebook/sam3). Bật quyền *Notebook access* cho secret này.
- **`ARTWORK_API_TOKEN`** (*Tùy chọn*): Khóa bảo vệ Bearer token tùy chỉnh (tối thiểu 16 ký tự). Nếu bỏ qua, notebook sẽ tự động sinh ngẫu nhiên một chuỗi token 32 ký tự an toàn.

> [!TIP]
> **Các cờ cấu hình tại Mục 1b của Notebook:**  
> - `ENABLE_QWEN = True`: Bật/tắt trợ lý Qwen3-VL-4B (4-bit). Nếu VRAM GPU hạn chế, chuyển thành `False` để chạy thuần SAM 3.
> - `MAX_CANDIDATES = 12`: Số lượng candidate tối đa đóng gói vào ZIP kết quả. Giảm xuống (ví dụ 4–6) nếu cần tối ưu tốc độ mạng.
> - `OVERLAY_MAX_SIDE = 768`: Kích thước cạnh lớn nhất của ảnh overlay trong profile `lean` giúp giảm tải dung lượng.
> - `CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]`: Danh sách origins được phép gọi API. Nếu bạn mở Web UI từ một port hoặc host khác (ví dụ qua mạng LAN), hãy thêm URL origin đó vào danh sách này.
> - `ENABLE_VITMATTE = False`: **Bật/tắt tính năng Edge Refinement (ViTMatte-S)** (mặc định: `False`). Nếu bạn muốn sử dụng tính năng làm mịn viền bằng ViTMatte, đổi thành `ENABLE_VITMATTE = True`.
> - `VITMATTE_MODEL_ID = "hustvl/vitmatte-small-composition-1k"`: Định danh model Hugging Face cho ViTMatte-S.
> - `VITMATTE_MAX_SIDE = 1536`: Giới hạn kích thước cạnh ROI khi matting (nếu ảnh lớn hơn, server tự động resize tỷ lệ để tiết kiệm VRAM và phóng to alpha trở lại; ghi nhận cảnh báo trong metadata).
> - `VITMATTE_MIN_FREE_VRAM_GB = 1.5`: Ngưỡng VRAM trống tối thiểu. Trước khi matting, `before_matting` hook sẽ kiểm tra VRAM; nếu dung lượng trống < 1.5GB và Qwen đang nạp, hệ thống sẽ **tự động giải phóng Qwen** để nhường chỗ cho ViTMatte mà **tuyệt đối không bao giờ chạm SAM 3**.
> - `MAX_POSTPROCESS_SIDE = 4096`: Giới hạn kích thước cạnh ảnh tối đa cho phép gửi tới các endpoint postprocess.
> - `STOP_SERVER = False`: Cờ an toàn bảo vệ cell dừng server. Cell dừng server sẽ bỏ qua khi bạn chọn **Run all** và chỉ dừng khi bạn đổi `STOP_SERVER = True`.

**Cơ chế Nạp lười (Lazy Loading) của ViTMatte:**
Khi `ENABLE_VITMATTE = True`, trọng số của mô hình được tải trước vào Hugging Face cache tại Cell 10, nhưng mô hình chỉ thực sự được nạp lên GPU khi người dùng gửi yêu cầu refine đầu tiên từ Web UI. Điều này giúp khởi động server cực nhanh và tiết kiệm tối đa VRAM.

### Bước 4: Chạy Notebook
1. Chọn **Runtime** > **Run all** (hoặc nhấn tổ hợp phím `Ctrl + F9`).
2. Quá trình chạy sẽ tuần tự: cài đặt thư viện cần thiết, tải checkpoint SAM 3, nạp Qwen (nếu bật), khởi chạy FastAPI server trên cổng nội bộ `8000`, và mở Cloudflare Quick Tunnel.

### Bước 5: Lấy thông tin kết nối
Tại cell thông tin kết nối, Colab sẽ in URL công khai từ Cloudflare Quick Tunnel cùng API Bearer Token:

```text
======================================================================
  AI ARTWORK EXTRACTOR — INFERENCE SERVER ONLINE
======================================================================
Public API Base URL: https://random-subdomain.trycloudflare.com
Bearer Token       : your-generated-secret-token-here
WARNING: Do NOT share this token. It grants full access to your GPU server.
======================================================================

# Dán URL và Token vào hộp thoại kết nối trên Web UI ('Cài đặt kết nối API'):
COLAB_API_URL=https://random-subdomain.trycloudflare.com
COLAB_API_TOKEN=your-generated-secret-token-here
----------------------------------------------------------------------
```
Hãy sao chép **Public API Base URL** và **Bearer Token** để kết nối trực tiếp trên Web UI của bạn.

---

## 4. Quick Start — Phần B: Khởi chạy Giao diện Web UI trên Laptop

Giao diện Web UI hiện đại được xây dựng bằng Vite + React 19 + TypeScript, kết nối trực tiếp tới máy chủ Colab (hoặc Fake Server local) thông qua API contract chuẩn.

### Yêu cầu hệ thống:
- **Node.js:** Phiên bản 20 trở lên (`Node.js 20+`, khuyến nghị LTS).
- Trình duyệt web hiện đại: Chrome, Edge, Safari hoặc Firefox.
- Kết nối Internet ổn định.

### Bước 1: Di chuyển vào thư mục web_app và cài đặt dependencies
Từ thư mục gốc của repository, mở terminal và thực hiện:
```bash
cd web_app
npm install
```

### Bước 2: Khởi chạy Vite Dev Server
```bash
npm run dev
```
Terminal sẽ khởi chạy server phát triển và cung cấp đường dẫn truy cập:
```text
  VITE v6.x.x  ready in 250 ms

  ➜  Local:   http://localhost:5173/
  ➜  Network: use --host to expose
```
Mở trình duyệt và truy cập `http://localhost:5173`.

### Bước 3: Cấu hình kết nối API trong giao diện
> [!IMPORTANT]
> **Không cần tạo hay cấu hình file `.env` trên local!**  
> Mọi thông tin kết nối được lưu an toàn trực tiếp trong `localStorage` của trình duyệt.

1. Trên thanh tiêu đề (Top Bar) của Web UI, bấm vào nút trạng thái kết nối **Cài đặt kết nối API** (hoặc biểu tượng trạng thái màu vàng/đỏ).
2. Nhập thông tin:
   - **Colab API Base URL:** Dán URL từ Cloudflare Quick Tunnel (ví dụ `https://random-subdomain.trycloudflare.com`).
   - **API Bearer Token:** Dán Bearer Token từ Colab.
3. Bấm nút **Lưu & Kiểm tra kết nối**.
4. Nút trạng thái trên header sẽ chuyển sang màu xanh **Đã kết nối (Connected)** hiển thị GPU và trạng thái SAM 3 / Qwen / Matting.

---

## 5. Phát triển & Kiểm thử Local không cần GPU

Dành cho lập trình viên muốn phát triển giao diện Web UI hoặc chạy trọn bộ kiểm thử tự động trên máy tính cá nhân không có GPU:

### 1. Khởi chạy Fake Server nội bộ
Kho mã nguồn cung cấp sẵn module `server_reference.run_local_fake` tích hợp mock engines với khả năng sinh kết quả chuẩn xác và nhanh chóng mà không cần tải model:

- **Bật Fake Matting Engine (mặc định):**
  ```powershell
  python -m server_reference.run_local_fake --port 8765 --token "dev-secret-token-12345" --enable-matting
  ```

- **Tắt Matting Engine (mô phỏng server chỉ chạy SAM/Dewarp):**
  ```powershell
  python -m server_reference.run_local_fake --port 8765 --token "dev-secret-token-12345" --no-enable-matting
  ```

Server giả lập sẽ hoạt động tại địa chỉ: `http://127.0.0.1:8765`. Kiểm tra sức khỏe server tại `http://127.0.0.1:8765/health`.

### 2. Dependencies mới trong môi trường phát triển local
- `requirements-dev.txt` được bổ sung:
  - `opencv-python-headless>=4.8.0` (xử lý hình thái học trimap, ma trận homography và remap TPS).
  - `scipy>=1.11.0` (tính toán nội suy Thin Plate Spline qua `RBFInterpolator`).
- **Ghi chú quan trọng:** Mã nguồn local hoàn toàn **không cài đặt và không yêu cầu PyTorch hay Transformers**. Việc import `torch` và `transformers` được thực hiện hoàn toàn lazy bên trong các hàm runtime GPU trên Colab. Trên máy local, `FakeMattingEngine` sử dụng thuật toán tính khoảng cách (distance transform) thuần túy trên CPU để tạo alpha mềm giả lập cực nhanh.

### 3. Chạy bộ kiểm thử tự động (Automated Tests)

- **Kiểm thử Backend Python (pytest):**
  ```bash
  python -m pytest -v
  ```
  *(Chạy toàn bộ **196 bài test passed** bao gồm API contract, export logic, Qwen parser, notebook generation, fake engines, trọn bộ test hậu xử lý trimap/matting/perspective/mesh_warp, và kiểm thử tự dò tứ giác auto_quad).*

- **Kiểm thử Frontend Web UI (Vitest):**
  ```bash
  cd web_app
  npm test
  ```
  *(Chạy toàn bộ **153 bài test passed** + 2 skipped trên 21 test files, bao gồm PostprocessPanel, SvgFlattenOverlay, ExportPanel, quadOrder, zustand store và zip parsing).*

- **Kiểm tra TypeScript & Linting:**
  ```bash
  cd web_app
  npm run typecheck
  npm run lint
  ```
  *(Kết quả: 0 warnings, 0 errors).*

---

## 6. Luồng làm việc của Designer (Workflows)

### Luồng A — Khi đã biết rõ đối tượng cần tách (Manual Mode)
1. **Mở giao diện:** Truy cập Web UI tại `http://localhost:5173` và đảm bảo header hiển thị trạng thái `Đã kết nối`.
2. **Tải ảnh:** Kéo thả hoặc click chọn ảnh sản phẩm vào khung UploadDropzone bên trái.
3. **Nhập mô tả:** Nhập text prompt tiếng Anh rõ ràng (ví dụ: `square embroidered fabric patch`).
4. **Chọn chế độ trích xuất:** `Text` (phím `T`), `Box` (phím `B`), hoặc `Text + Box`.
5. **Khoanh vùng Bounding Box:** Vẽ khung chữ nhật định vị trên Canvas trung tâm nếu cần.
6. **Thực thi:** Bấm **Bóc tách Artwork** (hoặc nhấn `R` / `Ctrl + Enter`).
7. **Duyệt kết quả (Candidates):** Xem danh sách candidate masks trên thanh Candidate Strip ở đáy màn hình.
8. **Xem trước chi tiết (Preview Modal):** Nhấp chọn candidate để xem Overlay, Cutout hoặc Mask.
9. **Tải kết quả:** Tải Cutout Crop PNG, Full-canvas cutout PNG, hoặc File ZIP tổng hợp.

### Luồng B — Khi chưa biết cách đặt prompt tiếng Anh (Prompt Assistant Mode)
1. **Tải ảnh:** Upload ảnh sản phẩm lên giao diện.
2. **Nhập yêu cầu bằng tiếng Việt:** Nhập câu miêu tả tự nhiên vào ô hỏi trợ lý.
3. **Yêu cầu trợ lý:** Bấm **Gợi ý prompt** (Ask Qwen).
4. **Nhận phân tích:** Qwen3-VL-4B phân tích trực quan bức ảnh cùng ngữ nghĩa câu hỏi, gợi ý prompt tiếng Anh ngắn gọn và danh sách alternative prompts.
5. **Xác nhận prompt:** Designer kiểm tra, chỉnh sửa hoặc click chọn chip gợi ý thay thế.
6. **Thực thi & Tải file:** Bấm **Bóc tách Artwork**, chọn candidate ưng ý và xuất ảnh PNG.

### Luồng C — Hậu xử lý: Làm phẳng & Tinh chỉnh viền (Post-process Workflow)
Sau khi chọn một candidate mask ưng ý, panel **HẬU XỬ LÝ (POST-PROCESS)** sẽ xuất hiện ở cột công cụ:

> [!TIP]
> **Thứ tự khuyến nghị:** Khi cần kết hợp cả làm phẳng và tinh chỉnh viền, khuyến nghị thực hiện **Làm phẳng trước, Tinh chỉnh viền sau (Flatten then Refine)**. Khi làm phẳng trước, ViTMatte sẽ tinh chỉnh viền trực tiếp trên ảnh và mask đã được nắn thẳng, đem lại đường biên tự nhiên nhất.

1. **Bước 1: Chọn Candidate:** Click chọn candidate mask cần xử lý trên Candidate Strip (ví dụ candidate `#0`).
2. **Bước 2: Làm phẳng hình học (Flatten Artwork — Tùy chọn):**
   - Đánh dấu chọn **Flatten artwork**. Mặc định hệ thống đặt chế độ làm phẳng là **Auto**.
   - **Quy trình làm việc chuẩn:**
     $$\text{Bật Flatten} \longrightarrow \text{Bấm chọn Candidate} \longrightarrow \text{Xem Preview tự động} \longrightarrow (\text{Xoay 90° / Kéo góc / Dò lại}) \longrightarrow \text{Apply} \longrightarrow \text{Export Flattened}$$
   - **Chế độ Auto (Tự dò 4 góc — Mặc định / Default):**
     - Khi Flatten được bật ở chế độ Auto, ngay khi designer click chọn bất kỳ candidate nào, hệ thống sẽ tự động gửi yêu cầu dò 4 góc từ mask (`mode=auto_perspective`) và hiển thị kết quả xem trước ngay lập tức mà không cần đặt điểm thủ công.
     - Phía trên panel hiển thị huy hiệu trạng thái: `Tự dò: <method> · <rectangularity%>` (ví dụ: `Tự dò: approx_poly · 94%`).
     - **Khi nào Auto hoạt động tốt:** Tối ưu nhất cho các mẫu thêu, huy hiệu, patch vải hoặc nhãn mác có dạng tứ giác gần phẳng (near-planar quadrilateral) bị chụp nghiêng hoặc phối cảnh xiên. Thuật toán xấp xỉ đa giác (`approx_poly`) sẽ bắt đúng 4 đỉnh và nắn thẳng vuông vức.
     - **Khi nào Auto không phù hợp & giải pháp:**
       - *Đối tượng hình tròn, oval hoặc hình dạng bất quy tắc:* Thuật toán tự động chuyển sang bounding box xoay (`min_area_rect`), chủ yếu thực hiện xoay thẳng (rotation/deskew) và hiển thị dòng cảnh báo màu vàng: *"shape is not a clear quadrilateral; result is mostly a rotation/deskew - adjust the corners or use Mesh (TPS)"*. Lúc này designer có thể kéo chỉnh lại 4 góc thủ công hoặc chuyển sang chế độ Mesh (TPS).
       - *Bề mặt uốn cong 3D (vòm mũ lưỡi trai, nếp nhăn áo, balo căng phồng):* Biến đổi phối cảnh 2D phẳng không thể xử lý độ cong không gian; khuyến nghị chuyển sang chế độ **Mesh (TPS)**.
     - **Các thao tác tinh chỉnh nhanh trong chế độ Auto:**
       - Nút **Xoay 90°**: Xoay đổi góc xuất phát TL theo chiều kim đồng hồ để lật đúng chiều đứng của artwork và tự động cập nhật preview.
       - **Kéo góc trực tiếp trên Canvas**: Designer có thể click và rê kéo bất kỳ góc nào trong 4 điểm để vi chỉnh theo ý muốn. Khi kéo, hệ thống tự chuyển sang chế độ hiệu chỉnh thủ công (`Đã chỉnh: 4 / 4 góc`).
       - Nút **Dò lại**: Hủy các điểm kéo tay và yêu cầu server tự dò lại 4 góc nguyên bản từ mặt nạ candidate.
       - Bấm **Apply** để áp dụng hoặc **Cancel** để hủy bỏ.
   - **Chế độ Perspective (4 góc thủ công — Manual Perspective):**
     - Dành cho các trường hợp designer muốn tự tay chỉ định 4 góc chính xác của hình in/patch trên canvas.
     - **Click tự do theo thứ tự tùy ý:** Designer có thể click 4 góc theo **bất kỳ thứ tự nào** (không bắt buộc phải nhớ đúng chiều). Khi click đủ 4 điểm, thuật toán `orderQuadClockwise` sẽ **tự động sắp xếp lại theo chiều kim đồng hồ** (`TL → TR → BR → BL`) và dựng góc thẳng đứng trong phạm vi $\pm 45^\circ$.
     - Khi kéo rê các góc trên canvas, hệ thống cũng tự động chuẩn hóa lại thứ tự góc khi nhả chuột.
     - **Bảo vệ chống hình lõm / suy biến:** Nếu 4 góc tạo thành tứ giác lõm, chéo cánh bướm (bowtie) hoặc thẳng hàng, hệ thống sẽ phát hiện ngay trên client (`isConvexQuad`), vô hiệu hóa nút Preview và hiển thị cảnh báo: *"4 góc tạo thành hình lõm/suy biến — hãy kéo lại góc"*.
     - Hỗ trợ nút **Xoay 90°**, **Undo** (hoàn tác điểm vừa chấm) và **Reset** (xóa hết điểm).
     - Nhập kích thước mong muốn `Output Width / Height` (hoặc để trống để hệ thống tự suy ra kích thước tối ưu).
     - Bấm **Preview flatten** -> Xem trước (`Cutout`, `RGB`, `Alpha`) -> Bấm **Apply**.
   - **Chế độ Mesh / TPS (Làm phẳng bằng lưới điểm điều khiển Thin Plate Spline):**
     - Giải pháp chuyên biệt cho các bề mặt uốn cong (dòng chữ cong trên mũ lưỡi trai, nhãn mác trên quai balo, hình in uốn lượn theo form áo).
     - Bấm nút **Lưới (3×3 Grid)** để sinh nhanh 9 điểm kiểm soát phủ đều bounding box của candidate, hoặc tự click bổ sung các điểm điều khiển nguồn $N \ge 4$.
     - Kéo thả các điểm đích (target points) trên canvas để kéo thẳng và định hình khung artwork phẳng.
     - Nhập `Output Width` và `Output Height` (bắt buộc trong chế độ TPS).
     - Bấm **Preview flatten** -> Xem trước -> Bấm **Apply**.
   - **Bảo toàn tùy chọn & Chống request cũ (Persistence & Stale Protection):**
     - Trạng thái bật/tắt Flatten, chế độ (`Auto`/`Perspective`/`TPS`), cũng như trạng thái Refine được **tự động ghi nhớ và bảo toàn** khi designer chuyển đổi qua lại giữa các candidate masks khác nhau hoặc khi chạy phân đoạn SAM 3 mới.
     - Khi chuyển đổi nhanh giữa các candidate, request xử lý của candidate cũ đang bay sẽ tự động bị hủy (`AbortController`) và các preview cũ được dọn dẹp sạch sẽ, loại bỏ hiện tượng giật lag hay kết quả của candidate này đè lên candidate khác.
3. **Bước 3: Tinh chỉnh viền sợi chỉ (Refine edges với ViTMatte-S — Tùy chọn):**
   - Đánh dấu chọn **Refine edges**.
   - Nếu tính năng bị tắt trên server (`ENABLE_VITMATTE = False`), giao diện sẽ làm mờ checkbox kèm dòng thông báo: *"Edge refinement (ViTMatte) is disabled on this server."*
   - Điều chỉnh tham số Trimap:
     - **Erode kernel:** Kích thước xói mòn tiền cảnh chắc chắn (số lẻ px: 1, 3, 5...).
     - **Dilate kernel:** Kích thước giãn nở vùng chuyển tiếp (số lẻ px: 1, 3, 5...).
     - **Erode / Dilate Iter:** Số lượt lặp co/giãn (mặc định 1).
     - Bấm **Reset defaults** nếu muốn quay về giá trị chuẩn.
   - Bấm **Preview refinement**.
   - Khung xem trước hiển thị với các tab:
     - Tab **Mask:** Mặt nạ gốc trước khi matting.
     - Tab **Trimap:** Vùng chuyển tiếp xám (128) giữa tiền cảnh trắng (255) và hậu cảnh đen (0).
     - Tab **Alpha:** Mặt nạ mờ alpha sau khi tinh chỉnh viền.
     - Tab **Compare:** Thanh trượt tương tác **CompareSlider** kéo qua lại để so sánh trực quan hai nửa giữa Cutout gốc và Cutout sau khi tinh chỉnh viền (hỗ trợ đổi nền caro / nền tối / nền sáng).
   - Bấm **Apply** để lưu kết quả tinh chỉnh viền (hoặc **Discard** để hủy).
4. **Bước 4: Chọn phiên bản xuất (Export Version):**
   - Tại panel **XUẤT FILE (EXPORT)**, thanh `SegmentedControl` hiển thị danh sách các phiên bản đã được xử lý:
     - **`Original`**: Xuất Cutout Crop PNG, Full-canvas cutout PNG (ghép lossless từ crop), Mask PNG, hoặc File ZIP kết quả ban đầu.
     - **`Refined`**: Xuất Full Refined Cutout PNG, Refined Crop PNG, Refined Alpha PNG, hoặc Matte ZIP (`original_mask.png`, `refined_alpha.png`, `refined_cutout.png`, `trimap.png`, `metadata.json`).
     - **`Flattened`**: Xuất Warped Cutout PNG, Warped RGB, Warped Alpha, hoặc Dewarp ZIP (`warped_rgb.png`, `warped_alpha.png`, `warped_cutout.png`, `geometry.json`, `metadata.json`).

---

## 7. Bảng phím tắt (Keyboard Shortcuts)

Web UI hỗ trợ hệ thống phím tắt trực quan giúp designer thao tác nhanh chóng và mượt mà:

| Phím tắt | Thao tác | Mô tả chi tiết |
|---|---|---|
| `R` hoặc `Ctrl + Enter` | **Bóc tách SAM 3** | Chạy phân đoạn artwork với các tham số hiện tại |
| `B` | **Chế độ Box** | Chuyển nhanh sang chế độ vẽ Bounding Box |
| `T` | **Chế độ Text** | Chuyển nhanh sang chế độ nhập SAM Text Prompt |
| `Esc` hoặc `Delete` | **Xóa Box** | Xóa khung Bounding Box hiện tại trên Canvas |
| `←` / `→` (Mũi tên) | **Duyệt Candidate** | Chuyển đổi qua lại giữa các Candidate Masks trên thanh đáy |
| `F` | **Fit Canvas** | Căn chỉnh kích thước ảnh vừa vặn khung nhìn Canvas |
| `Space` + Kéo chuột | **Di chuyển (Pan)** | Giữ phím cách và kéo chuột để di chuyển Canvas |
| `?` | **Mở bảng phím tắt** | Hiển thị modal tóm tắt các phím tắt |

---

## 8. Bảng tóm tắt API & Ví dụ cURL

Chi tiết đầy đủ về định dạng dữ liệu, quy ước trường và mã lỗi được ghi rõ trong tài liệu [docs/API_CONTRACT.md](docs/API_CONTRACT.md).

### 8.1. Bảng tóm tắt Endpoints

| Phương thức | Đường dẫn (Path) | Xác thực (Auth) | Định dạng Body | Mô tả chức năng |
|---|---|---|---|---|
| `GET` | `/health` | Không yêu cầu | Không có | Kiểm tra trạng thái server, GPU, SAM 3, Qwen, ViTMatte và cờ `busy`. |
| `POST` | `/api/v1/assistant/prompt` | `Bearer <token>` | `multipart/form-data` | Gửi ảnh + yêu cầu tiếng Việt; nhận JSON gợi ý prompt SAM 3 tiếng Anh. |
| `POST` | `/api/v1/segment` | `Bearer <token>` | `multipart/form-data` | Gửi ảnh + mode (`text`/`box`/`text_box`) + prompt/bbox; nhận file `result.zip`. |
| `POST` | `/api/v1/postprocess/matte` | `Bearer <token>` | `multipart/form-data` | *(Mới)* Gửi ảnh + mask PNG + tham số trimap; nhận file `postprocess_matte.zip` (ViTMatte alpha). |
| `POST` | `/api/v1/postprocess/dewarp` | `Bearer <token>` | `multipart/form-data` | *(Mới)* Gửi ảnh + alpha PNG + mode (`perspective`/`tps`) + points JSON; nhận file `postprocess_dewarp.zip`. |

### 8.2. Ví dụ gọi cURL

#### 1. Kiểm tra trạng thái hệ thống (`GET /health`):
```bash
curl -X GET "https://your-tunnel.trycloudflare.com/health"
```
*Phản hồi mẫu:*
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

#### 2. Yêu cầu gợi ý Prompt (`POST /api/v1/assistant/prompt`):
```bash
curl -X POST "https://your-tunnel.trycloudflare.com/api/v1/assistant/prompt" \
  -H "Authorization: Bearer YOUR_SECRET_TOKEN_HERE" \
  -F "image=@sample_cap.jpg" \
  -F "user_request=Lấy toàn bộ patch vuông thêu ở mặt trước mũ" \
  -F "scope_preference=auto"
```

#### 3. Phân đoạn đối tượng SAM 3 (`POST /api/v1/segment`):
```bash
curl -X POST "https://your-tunnel.trycloudflare.com/api/v1/segment" \
  -H "Authorization: Bearer YOUR_SECRET_TOKEN_HERE" \
  -F "image=@sample_cap.jpg" \
  -F "mode=text_box" \
  -F "prompt=square embroidered fabric patch" \
  -F 'bbox=[0.5, 0.45, 0.35, 0.3]' \
  -F "confidence_threshold=0.35" \
  -F "export_profile=lean" \
  --output result.zip
```

#### 4. Tinh chỉnh viền bằng ViTMatte-S (`POST /api/v1/postprocess/matte`):
```bash
curl -X POST "https://your-tunnel.trycloudflare.com/api/v1/postprocess/matte" \
  -H "Authorization: Bearer YOUR_SECRET_TOKEN_HERE" \
  -F "image=@patch_crop.png" \
  -F "mask=@patch_mask.png" \
  -F "erode_kernel_px=3" \
  -F "dilate_kernel_px=5" \
  -F "erode_iterations=1" \
  -F "dilate_iterations=1" \
  -F "return_debug=true" \
  --output postprocess_matte.zip
```

#### 5. Nắn thẳng hình học (`POST /api/v1/postprocess/dewarp`):
*Ví dụ chế độ Perspective (4 góc chiều kim đồng hồ TL, TR, BR, BL):*
```bash
curl -X POST "https://your-tunnel.trycloudflare.com/api/v1/postprocess/dewarp" \
  -H "Authorization: Bearer YOUR_SECRET_TOKEN_HERE" \
  -F "image=@patch_crop.png" \
  -F "alpha=@patch_mask.png" \
  -F "mode=perspective" \
  -F 'source_points=[[52.0, 48.0], [380.0, 65.0], [365.0, 395.0], [45.0, 370.0]]' \
  -F 'output_size=[400, 400]' \
  -F "interpolation=linear" \
  --output postprocess_dewarp.zip
```

---

## 9. An toàn thông tin & Bảo mật

Tuân thủ nghiêm ngặt theo các nguyên tắc an ninh của dự án (Kế hoạch §7.3, §8.2):
1. **Xác thực Bearer Token bắt buộc:** Mọi endpoint xử lý nghiệp vụ (`/api/v1/...`) đều bắt buộc phải có header `Authorization: Bearer <token>`. Request thiếu token hoặc sai token sẽ bị từ chối ngay lập tức với mã lỗi `401 Unauthorized`. Token không bao giờ được phép truyền qua URL query string.
2. **Không commit bí mật lên Git:** Tuyệt đối không commit Hugging Face token hay API Bearer token vào repository. Kho mã nguồn đã cấu hình sẵn quy tắc chặn trong `.gitignore`.
3. **Bản chất của Cloudflare Quick Tunnel:** Quick Tunnel là đường hầm công khai tạm thời phục vụ giai đoạn thử nghiệm (không yêu cầu domain riêng). Bất kỳ ai có đường link URL đều có thể truy cập tới cổng dịch vụ; do đó Bearer token là chốt chặn bảo vệ duy nhất và bắt buộc.
4. **Cấu hình CORS an toàn:** Server FastAPI Colab giới hạn các domain được phép gọi API thông qua danh sách `cors_origins` (mặc định cho phép `localhost:5173` và `127.0.0.1:5173`).
5. **Bảo mật dữ liệu khách hàng:** Không tải lên ảnh thiết kế độc quyền chưa công bố, hình ảnh nhạy cảm hoặc tư liệu khách hàng bí mật lên môi trường thử nghiệm khi chưa có sự phê duyệt chính thức từ ban quản lý.
6. **Giới hạn tải lên & Xử lý In-Memory:** Server giới hạn dung lượng upload tối đa (mặc định 20MB) và chỉ chấp nhận định dạng ảnh hợp lệ. Toàn bộ quá trình tạo ảnh cutout, overlay và đóng gói file ZIP kết quả đều được thực hiện hoàn toàn trong bộ nhớ RAM (`io.BytesIO`), không ghi file tạm ra ổ đĩa, giúp bảo vệ dữ liệu và giải phóng bộ nhớ ngay sau khi request hoàn tất.

---

## 10. Xử lý sự cố thường gặp (Troubleshooting)

| Tình huống / Mã lỗi | Nguyên nhân khả dĩ | Hướng dẫn khắc phục |
|---|---|---|
| **Lỗi CORS trong browser console**<br>(*Access-Control-Allow-Origin*) | Origin của trình duyệt (ví dụ `http://localhost:5173` hoặc IP mạng LAN) chưa được khai báo trong danh sách `CORS_ORIGINS` của server Colab. | 1. Mở lại notebook Colab, tìm đến **Mục 1b (Cell cấu hình chung)**.<br>2. Thêm origin của bạn vào danh sách `CORS_ORIGINS`.<br>3. Chạy lại cell khởi chạy FastAPI server. |
| **Phản hồi chậm / Quá thời gian chờ (Timeout > 100s)** | - Cloudflare Quick Tunnel tự động ngắt kết nối với các request kéo dài hơn ~100 giây.<br>- Ảnh có độ phân giải rất lớn sinh quá nhiều candidate masks làm nặng gói ZIP. | 1. Giảm `MAX_CANDIDATES` ở Mục 1b của Colab (ví dụ giảm từ 12 xuống 4–6).<br>2. Dùng chế độ `Box` hoặc `Text + Box` để khoanh vùng mục tiêu cụ thể.<br>3. Giữ nguyên chế độ export mặc định là `lean`. |
| **0 candidates tìm thấy**<br>(*num_candidates = 0*) | - Prompt mô tả bằng tiếng Việt.<br>- Prompt tiếng Anh quá chung chung hoặc sai ngữ nghĩa.<br>- Ngưỡng tin cậy (`confidence_threshold`) đang đặt quá cao. | 1. **Kiểm tra prompt tiếng Anh**: Đảm bảo dùng tiếng Anh; chú ý cảnh báo màu vàng trên Web UI.<br>2. Dùng trợ lý Qwen để nhận gợi ý từ khóa chuẩn xác.<br>3. Chuyển sang mode `Box` hoặc `Text + Box` và vẽ bounding box.<br>4. Kéo thanh trượt hạ nhẹ ngưỡng tin cậy trên UI (xuống 0.20–0.25). |
| **Mất kết nối / Expired Tunnel**<br>(*Web UI báo "Disconnected"*) | - Phiên làm việc Google Colab bị ngắt do hết hạn runtime hoặc mất mạng.<br>- Tiến trình `cloudflared` Quick Tunnel bị dừng. | 1. Kiểm tra lại tab Google Colab.<br>2. Nếu runtime bị ngắt, chạy lại notebook.<br>3. Sao chép URL mới, bấm nút trạng thái kết nối trên header của Web UI, dán URL mới và bấm **Lưu & Kiểm tra kết nối**. |
| **Lỗi 401 Unauthorized** | - Bearer Token chưa được nhập hoặc nhập sai trong Web UI.<br>- Token không khớp chính xác với Token được sinh trên Colab. | Kiểm tra lại thông báo ở cell Mục 13 của Colab, copy lại chính xác toàn bộ chuỗi token (không thừa dấu cách), dán vào ô **API Bearer Token** trong hộp thoại 'Cài đặt kết nối API' rồi bấm **Lưu & Kiểm tra kết nối**. |
| **Lỗi 409 Conflict ("busy")** | - GPU hoặc server đang bận xử lý một request phân đoạn, trợ lý hoặc postprocess khác.<br>- Hệ thống áp dụng khóa đơn nhiệm (`single-request lock`) để tránh cạn kiệt bộ nhớ VRAM. | Hệ thống không xếp hàng tự động. Đợi request trước hoàn tất rồi bấm thực hiện lại. |
| **Lỗi 413 Payload Too Large** | Kích thước file ảnh tải lên vượt quá giới hạn cấu hình của server (mặc định 20MB). | Dùng công cụ nén nhẹ ảnh hoặc giảm độ phân giải xuống dưới mức 20MB trước khi tải lên. |
| **Lỗi 422 Unprocessable Entity trên Dewarp**<br>(*Invalid control points / Mask errors*) | - Trong chế độ Auto: mặt nạ rỗng (`mask is empty`) hoặc kích thước diện tích mặt nạ < 64px (`mask too small for automatic quad detection`).<br>- Trong chế độ Perspective thủ công: 4 điểm bị đặt thẳng hàng, lệch ra ngoài biên ảnh quá 1px, hoặc tạo thành tứ giác lõm / chéo nhau (giao diện đã chủ động chặn nút Preview và báo vàng *"4 góc tạo thành hình lõm/suy biến"*).<br>- Điểm TPS bị trùng lặp (<0.5px) hoặc ít hơn 3 điểm. | 1. Trong chế độ Auto: chọn candidate có diện tích artwork rõ ràng ($\ge 64\text{ px}$); nếu hình dáng quá bất quy tắc, chuyển sang chế độ thủ công hoặc Mesh (TPS).<br>2. Trong chế độ Perspective: click 4 góc (hệ thống tự động sắp xếp lại theo chiều kim đồng hồ); nếu bị cảnh báo hình lõm/suy biến, kéo lại các đỉnh để tạo thành tứ giác lồi rõ ràng.<br>3. Bấm **Reset** hoặc **Dò lại** để khôi phục trạng thái ban đầu. |
| **Lỗi 503 trên /postprocess/matte**<br>(*Edge refinement is disabled*) | Cờ `ENABLE_VITMATTE` trong cell cấu hình 1b của Colab đang đặt là `False`. | Mở notebook Colab, sửa thành `ENABLE_VITMATTE = True` trong cell 1b, chạy lại cell tải model ViTMatte (Mục 10) và cell khởi động server Uvicorn (Mục 11). |
| **Lỗi 503 trên /api/v1/segment**<br>(*SAM 3 Not Loaded*) | Mô hình SAM 3 chưa được nạp vào bộ nhớ GPU trên Colab. | Mở lại notebook trên Colab, chạy lại cell nạp SAM 3 (`Sam3Engine.load()`), hoặc chọn **Runtime** > **Restart session and run all**. |
| **Lỗi 503 trên /api/v1/assistant/prompt**<br>(*Prompt Assistant Unavailable*) | Trợ lý Qwen bị tắt (`ENABLE_QWEN=False`) hoặc tự động ngắt để bảo vệ VRAM cho SAM 3 / ViTMatte. | Hệ thống tự động giải phóng Qwen để bảo vệ SAM 3. Chuyển sang **Luồng A (Manual Mode)** để tự nhập prompt tiếng Anh tiếp tục công việc. |
| **Lỗi 507 Insufficient Storage**<br>(*CUDA Out of Memory*) | GPU Colab T4 bị tràn bộ nhớ VRAM trong quá trình inference ViTMatte trên ảnh quá lớn. | Hệ thống đã bắt giữ lỗi an toàn và bảo toàn 100% cutout SAM 3 gốc. Hãy giảm kích thước ảnh hoặc crop sát vùng artwork hơn trước khi gửi refine. |
| **Qwen tự động bị ngắt khi Refine**<br>(*Auto-unloaded Qwen*) | Dung lượng VRAM trống đo được trước khi matting thấp hơn ngưỡng an toàn (`VITMATTE_MIN_FREE_VRAM_GB = 1.5 GB`). | Đây là cơ chế tự bảo vệ chủ động của hệ thống (`before_matting` hook) nhằm ưu tiên bộ nhớ cho ViTMatte mà không làm sập server hay ảnh hưởng tới SAM 3. Qwen sẽ tự nạp lại khi có yêu cầu trợ lý mới. |
| **Server dừng ngoài ý muốn khi Run all** | Cell dừng server bị chạy tự động. | Cell dừng server đã được bảo vệ bởi cờ `STOP_SERVER = False`. Nếu muốn dừng server Uvicorn và Cloudflare Tunnel, bạn chỉ cần sửa `STOP_SERVER = True` trong cell đó rồi chạy lại. |

---

## 11. Tài liệu tham khảo liên quan

- 📋 [AI Artwork Extractor MVP Project Plan](AI_Artwork_Extractor_MVP_Project_Plan.md) — Bản kế hoạch chi tiết, kiến trúc và phân tích rủi ro.
- 🔌 [API Contract Specification](docs/API_CONTRACT.md) — Chi tiết hợp đồng API, schema dữ liệu và cấu trúc gói ZIP.
- 🧪 [Testing & Validation Guide](docs/TESTING.md) — Danh mục kiểm thử chức năng F01–F21, dataset smoke test và tiêu chí nghiệm thu demo.
- 📑 [Post-processing Implementation Brief](POSTPROCESSING_PIPELINE_IMPLEMENTATION_BRIEF.md) — Tài liệu đặc tả kỹ thuật và cơ sở lý thuyết của pipeline hậu xử lý.
- 📊 [Post-process Engineering Report](docs/POSTPROCESS_REPORT.md) — Báo cáo chi tiết về thay đổi mã nguồn, độ phủ kiểm thử, benchmark và các giới hạn kỹ thuật.
