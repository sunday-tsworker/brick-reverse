# SHARED CONTRACT - BRICK REVERSE AI

Tài liệu này là giao ước bắt buộc giữa 4 module: `frontend`, `engine`, `ai-pipeline`, và `backend`. Mọi agent không được tự ý thay đổi cấu trúc API, hệ tọa độ hoặc định dạng dữ liệu dưới đây.

## 1. Quy chuẩn Hệ tọa độ & Đơn vị LDraw (LDU)
- **Đơn vị cơ sở:**
  - 1 stud (chiều rộng trục X, chiều sâu trục Z) = `20 LDU`.
  - 1 plate (chiều cao tối thiểu trục Y) = `8 LDU`.
  - 1 brick tiêu chuẩn = 3 plates = `24 LDU`.
- **Hệ trục tọa độ:**
  - File `.ldr` xuất ra phải tuân thủ chuẩn LDraw gốc: trục **`-Y` hướng lên trên**, trục `+X` hướng sang phải, trục `+Z` hướng về phía người nhìn.
  - Phía `frontend` (Three.js) có trục `+Y` hướng lên trên, do đó bắt buộc phải xoay group mô hình góc `Math.PI` (180 độ) quanh trục X khi render.
- **Gốc tọa độ mô hình:** Căn giữa theo trục X và Z (xung quanh `0, 0`), đáy mô hình đặt tại `Y = 0` và phát triển lên theo chiều âm (`Y <= 0`).

## 2. Định dạng File `.ldr`
- Mỗi dòng đại diện cho 1 viên gạch theo cú pháp chuẩn LDraw Type 1:
  `1 <color_id> <x> <y> <z> <a> <b> <c> <d> <e> <f> <g> <h> <i> <part_id>.dat`
- Trong đó `<x> <y> <z>` là tâm của viên gạch theo hệ LDU, và `<a>..<i>` là ma trận xoay 3x3 (chỉ xoay bội số 90 độ quanh trục Y: `0, 90, 180, 270`).
- Ví dụ gạch 2x4 đỏ tại gốc tọa độ:
  `1 4 0 -24 0 1 0 0 0 1 0 0 0 1 3001.dat`

## 3. Giao ước Interface nội bộ (Python)
- **`ai-pipeline/mesh_generator.py`**:
  - Hàm bắt buộc: `def image_to_glb(image_path: str | Sequence[str], output_glb_path: str, views: Sequence[str] | None = None) -> str:`
    (Hỗ trợ nhận 1 đường dẫn ảnh đơn `str` hoặc danh sách nhiều ảnh các góc `Sequence[str]`; `views` tùy chọn chỉ định góc chụp như `"front"`, `"left"`, `"back"`, `"right"`.)
  - Trả về đường dẫn file `.glb` đã tạo (có chứa vertex colors hoặc texture). Hỗ trợ biến môi trường `MOCK_MODE=true` để sinh khối 3D giả lập phục vụ test.
- **`engine/ldraw_exporter.py`**:
  - Hàm bắt buộc: `def glb_to_ldr(glb_path: str, resolution: int = 24) -> dict:`
  - `resolution`: số lượng stud tối đa theo chiều lớn nhất (X hoặc Z).
  - Giá trị trả về bắt buộc là dictionary:
    ```python
    {
        "ldr_content": str, # Toàn bộ nội dung text file .ldr
        "bom": [            # Danh sách mảnh ghép đã gộp nhóm
            {"part_id": str, "part_name": str, "color_id": int, "count": int}
        ],
        "stats": {
            "total_bricks": int,
            "dimensions_studs": {"x": int, "y_plates": int, "z": int}
        }
    }
    ```

## 4. Giao ước REST API (Backend <-> Frontend)
- **Base URL:** `http://localhost:8000`
- **Endpoint:** `POST /api/convert`
- **Request:** `multipart/form-data`
  - `images`: Danh sách 1 đến 6 file ảnh các góc (`.jpg`, `.png`, `.webp`) gửi lặp dưới field `images` (vẫn giữ tương thích ngược với field đơn `image`).
  - `views` (tùy chọn): Chuỗi JSON array các nhãn góc tương ứng với `images` (ví dụ `["front", "left", "back", "right"]`).
  - `resolution`: Integer (từ `16` đến `48`, mặc định `24`)
- **Response (`200 OK` - JSON):**
  Trả về đúng cấu trúc dictionary từ `glb_to_ldr()` ở Mục 3 (kèm header `X-Run-Id`, `X-Mock-Mode`).
- **Error Response (`400` / `500` - JSON):**
  `{ "detail": "Thông báo lỗi cụ thể" }`
