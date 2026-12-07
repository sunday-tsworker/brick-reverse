# Brick Reverse AI

Chuyển đổi **1 đến 6 ảnh chụp đa góc** của một mô hình LEGO thật thành file **LDraw (`.ldr`)** hoàn chỉnh, kèm **Bill of Materials (BOM)** và trình xem 3D tương tác theo từng bước lắp ráp ngay trên trình duyệt.

## Tính năng chính

- **Tái tạo 3D từ ảnh đa góc:** Nhận 1–6 ảnh (tùy chọn gắn nhãn góc chụp), tự động tách nền (`rembg`), dựng mesh 3D cục bộ bằng **TripoSR** (hoặc các provider API như Tripo3D, Replicate, Hugging Face Hunyuan3D-2mv) và chiếu màu đa góc lên bề mặt.
- **Nhận diện chi tiết & mảnh LEGO (Semantic Part Recognition):** Kết hợp **SlimSAM**, **DINOv2** và **CLIPSeg** để nhận diện vùng chi tiết (đèn pha, đèn hậu, lưới tản nhiệt, kính lái, vòm bánh, ống xả) và đối chiếu trực tiếp với thư viện part LDraw.
- **Voxel hóa & lắp mảnh LDraw không chồng chéo:**
  - Voxel hóa theo chuẩn LDraw (`1 stud = 20 LDU`, `1 plate = 8 LDU`, `1 brick = 24 LDU`), ánh xạ màu sang bảng màu LDraw bằng CIEDE2000.
  - Lắp đặt **69 specialized parts** (tiles, slopes, inverted slopes, wedges, arches/mudguards, windscreens, round parts, panels) + 4 cặp bánh xe/mâm với ràng buộc 0 chồng chéo.
  - Gộp các voxel còn lại bằng thuật toán **Greedy Meshing** từ lớn đến nhỏ (`2×8` đến `1×1`, bổ sung các plate cỡ lớn `4×6`, `2×10`, `4×4`).
- **Trình xem 3D & BOM trên Web:** Giao diện **Next.js 16 + Three.js** cho phép tải ảnh, tùy chỉnh độ phân giải (`16–48`), xoay/xem mô hình `.ldr` từng bước và tra cứu bảng danh sách mảnh (BOM).

## Kiến trúc hệ thống

```text
[1–6 Ảnh LEGO]
      │
      ▼
  backend/ (FastAPI)          POST /api/convert
      │
      ├──► ai-pipeline/       TripoSR / 3D API -> GLB + Chiếu màu đa góc
      │                       SlimSAM + DINOv2 + CLIPSeg -> Gợi ý vùng & mảnh
      │
      ├──► engine/            Voxelizer -> LDraw Catalog -> Part Fitter -> Greedy Mesher -> .ldr + BOM
      │
      ▼
  frontend/ (Next.js + Three.js)   Xem 3D LDraw từng bước & Bảng BOM
```

## Công nghệ sử dụng

- **Backend:** Python 3.13, FastAPI, Uvicorn, Pydantic
- **AI Pipeline:** PyTorch (MPS / CUDA / CPU), TripoSR, Transformers (SlimSAM, DINOv2, CLIPSeg), `rembg`, ONNX Runtime
- **3D & LDraw Engine:** NumPy, SciPy, Trimesh, Pillow, LDraw Parts Library (`.dat`)
- **Frontend:** Next.js 16, React 19, TypeScript, Tailwind CSS 4, Three.js

## Cấu trúc thư mục

```text
brick-reverse-ai/
├── backend/          # FastAPI server điều phối pipeline & lưu debug_runs/
├── ai-pipeline/      # Dựng mesh 3D (GLB), tách nền, chiếu màu & nhận diện part
├── engine/           # Voxelizer, LDraw catalog, Part Fitter, Greedy Mesher, xuất .ldr
├── frontend/         # Ứng dụng Next.js + Three.js LDraw Viewer & bảng BOM
├── scripts/          # Script đánh giá (eval), render .ldr & dựng cache Rebrickable
├── tests/            # Bộ fixture kiểm thử (ảnh đa góc + GLB mẫu)
├── .env.example      # Mẫu biến môi trường (provider 3D, API keys, thiết bị)
├── SETUP.md          # Hướng dẫn cài đặt chi tiết cho macOS & Windows
├── SHARED_CONTRACT.md # Giao ước hệ tọa độ LDraw & API contract
├── DEV_WORKFLOW.md   # Quy trình phát triển & kiểm thử
└── PROJECT_STRUCTURE.md # Tài liệu chi tiết cấu trúc mã nguồn
```

## Chạy nhanh (Quick Start)

> Xem hướng dẫn cài đặt đầy đủ (bao gồm PyTorch CUDA/MPS, tải thư viện LDraw `.dat` và biến môi trường) tại [`SETUP.md`](./SETUP.md).

### 1. Chuẩn bị môi trường Backend & AI Pipeline

```bash
# Tạo file cấu hình từ mẫu
cp .env.example .env

# Cài đặt thư viện Python (Python 3.11+, khuyến nghị 3.13)
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Khởi chạy FastAPI server (mặc định http://localhost:8000)
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

### 2. Khởi chạy Frontend

```bash
cd frontend
npm install
npm run dev
```

Mở trình duyệt tại `http://localhost:3000`, tải lên 1–6 ảnh mô hình LEGO và bấm chuyển đổi để xem mô hình 3D `.ldr` cùng bảng BOM.

### 3. Chạy kiểm thử

```bash
pytest -v engine/test_engine.py ai-pipeline/test_mesh_generator.py backend/test_backend.py
```

## API chính

- **`POST /api/convert`** (`multipart/form-data`)
  - `images`: 1 đến 6 file ảnh mô hình LEGO.
  - `views` *(tùy chọn)*: JSON array nhãn góc chụp (`front`, `back`, `left`, `right`, ...).
  - `resolution` *(tùy chọn)*: độ phân giải voxel `16..48` (mặc định `24`).
  - Trả về nội dung file LDraw (`.ldr`), danh sách BOM và thông tin phiên chạy.

## Tài liệu liên quan

- [`SETUP.md`](./SETUP.md) — Cài đặt môi trường trên macOS và Windows.
- [`SHARED_CONTRACT.md`](./SHARED_CONTRACT.md) — Chuẩn tọa độ LDraw, đơn vị LDU và API contract.
- [`PROJECT_STRUCTURE.md`](./PROJECT_STRUCTURE.md) — Bản đồ chi tiết các file và module.
- [`DEV_WORKFLOW.md`](./DEV_WORKFLOW.md) — Quy trình dev, eval và kiểm thử.
- [`PROJECT_HANDOFF.md`](./PROJECT_HANDOFF.md) — Tổng quan tiến độ và hướng phát triển tiếp theo.
