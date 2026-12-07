# Brick Reverse AI — Project Handoff Summary

> Tài liệu tổng hợp toàn bộ kiến trúc, tiến độ, trạng thái kiểm thử và hướng phát triển tiếp theo của **Brick Reverse AI**, đặt cùng cấp với [`SHARED_CONTRACT.md`](./SHARED_CONTRACT.md) để bàn giao sang công cụ/agent khác.

---

## 1. Mục tiêu dự án

Chuyển đổi **1 đến 6 ảnh chụp đa góc** của một mô hình LEGO thật (ví dụ dòng Speed Champions như Lamborghini Murciélago) thành **file LDraw (`.ldr`)** hoàn chỉnh kèm **Bill of Materials (BOM)** và xem/tương tác 3D trực tiếp trên trình duyệt.

- **Workspace root:** `/Users/do_thanh_son/Downloads/unbrick/brick-reverse-ai`
- **Giao ước chung bắt buộc:** [`SHARED_CONTRACT.md`](./SHARED_CONTRACT.md)
  - Hệ tọa độ LDraw: **`-Y` hướng lên**, `+X` sang phải, `+Z` về phía người nhìn; đáy mô hình tại `Y = 0`; xoay bội số `90°` quanh trục Y.
  - Đơn vị: `1 stud = 20 LDU`, `1 plate = 8 LDU`, `1 brick = 3 plates = 24 LDU`.
  - API: `POST http://localhost:8000/api/convert` (`multipart/form-data`: `images` 1..6 file, `views` JSON array tùy chọn, `resolution` `16..48` mặc định `24`).

---

## 2. Kiến trúc & Bản đồ các Module hiện có

### A. `backend/` (FastAPI Orchestrator)
- [`backend/main.py`](./backend/main.py): nhận ảnh upload, gọi `ai-pipeline/mesh_generator.image_to_glb()`, gọi `ai-pipeline/part_segmenter.detect_lego_semantic_regions()` (khi không ở `MOCK_MODE`), truyền sang `engine/ldraw_exporter.glb_to_ldr()`, và lưu artifact debug mỗi request tại `debug_runs/<timestamp>_<run_id>/` (`01_input_*`, `02_intermediate.glb`, `03_output.ldr`, `metadata.json`).
- [`backend/test_backend.py`](./backend/test_backend.py): kiểm thử CORS, validation multi-image/views, error logging, debug run cleanup.

### B. `ai-pipeline/` (2D→3D Reconstruction + Semantic Part Recognition)
- [`ai-pipeline/mesh_generator.py`](./ai-pipeline/mesh_generator.py):
  - Cấu hình hiện tại trong `.env`: `MOCK_MODE = false`, `AI_3D_PROVIDER = local` (TripoSR cục bộ trên Apple Silicon MPS/CPU; ngoài ra đã có sẵn client cho `tripo3d`, `replicate`, `huggingface` Hunyuan3D-2mv).
  - Các thành phần chính: `align_mesh_canonical`, `_normalize_shaded_vertex_colors`, `_apply_multiview_projection_to_mesh` (tách nền toàn bộ ảnh input bằng `rembg` / border-median fallback, chuẩn hóa hướng mũi/đuôi `+Z/-Z`, chiếu màu đa góc theo silhouette IoU, và `_carve_open_cockpit_from_side` để hạ đỉnh khoang giữa khi ảnh cạnh bên cho thấy mui mở).
- [`ai-pipeline/part_segmenter.py`](./ai-pipeline/part_segmenter.py):
  - `detect_lego_semantic_regions(image_paths, views)` kết hợp CLIPSeg / `visual_matcher.py` và `_detect_front_back_detail_regions` + `_infer_effective_view_role` (trích xuất `taillight`, `headlight`, `grille`, `exhaust` kèm `lego_color_id`, tự nhận diện góc thật khi người dùng gắn nhầm nhãn `front`/`back`/`left`).
- [`ai-pipeline/visual_matcher.py`](./ai-pipeline/visual_matcher.py):
  - Chạy **SlimSAM** (`Zigeng/SlimSAM-uniform-50`) + **DINOv2** (`facebook/dinov2-small`) trên `mps` (`torch.float32`), index ảnh render trực tiếp từ `.dat` của `LDrawCatalog` (cache tại `~/.cache/brick-reverse-ai/`).
  - `_select_plausible_part_match` lọc ứng viên top-K theo vị trí và tỷ lệ (tránh gán lốp `6581` cho xe con, chặn `windscreen` dưới `v_center=0.44`, nhận diện lưới nóc `2412b`, hỗ trợ `inverted_slope`, `wedge_slope`, `wedge_plate`, `mudguard`).
- [`ai-pipeline/test_mesh_generator.py`](./ai-pipeline/test_mesh_generator.py): **30 unit tests**.

### C. `engine/` (Voxelizer + Catalog + Part Fitter + Greedy Mesher)
- [`engine/ldraw_catalog.py`](./engine/ldraw_catalog.py):
  - Parse trực tiếp hình học `.dat` từ `frontend/public/ldraw/parts/` (thư viện trên đĩa có **25.235 file `.dat`**).
  - Catalog hiện index **69 specialized parts** + **4 cặp bánh xe/mâm** (`50951+50944`, `11209+11208`, `58090+55981`, `6581+6582`), gồm:
    - Tiles & corner tiles: `4162` (1×8), `87079` (2×4), `26603` (2×3), `6636` (1×6), `2431` (1×4), `63864` (1×3), `3068b` (2×2), `3069b` (1×2), `14719` (Corner 2×2), `2412b` (1×2 Grille), `3070b` (1×1).
    - Slopes & curved/corner slopes: `3037`, `3038`, `3039`, `3040b`, `3298`, `4286`, `85984`, `54200`, `30363`, `61409`, `93273`, `88930`, `85970`, `50950`, `47457`, `15068`, `11477`, `6081`, `3045`, `3046`.
    - Inverted slopes: `3660`, `3665`, `4287`, `24201`, `32803`.
    - Wedge slopes & wedge plates: `29119`, `29120`, `15672`, `43710`, `43711`, `41769`/`41770`, `43722`/`43723`, `24299`/`24307`.
    - Arches & mudguards: `3659`, `6182`, `50745`, `35789`, `18974`, `98282`, `49097`, `62361`.
    - Windscreens: `4176`, `3823`, `62360`, `2437`.
    - Round & panels: `3941`, `3062b`, `3943b`, `3942c`, `4589`, `98138`, `4073`, `4865`, `87552`.
- [`engine/voxelizer.py`](./engine/voxelizer.py):
  - Voxel hóa theo tỷ lệ `X:Y:Z = 20:8:20`, map màu sang LDraw qua CIEDE2000, làm rỗng lõi kín (`hollow_interior`), đối xứng hai bên (`_symmetrize_bilateral_grid`), gộp màu trôi sáng tối (`_consolidate_shading_variants`), bảo vệ cụm màu nhỏ tương phản cao (`ΔE >= 32`), và dọn gai/lỗ kim/bậc phẳng (`_despike_and_clean_occupied`).
- [`engine/part_fitter.py`](./engine/part_fitter.py):
  - Chuỗi lắp part chuyên dụng bảo toàn **0 chồng chéo**: `_fit_wheels_and_tires` (kèm dọn chân tối dưới gầm), `_fit_arches_over_wheels` (đồng nhất 4/4 vòm/mudguard), `_fit_windscreens` (cách ly `Trans-Black 40` chỉ cho kính lái, đặt đúng hướng dốc mũi xe), `_carve_open_cockpit_behind_windscreen`, `_apply_detail_color_hints`, `_fit_accent_round_parts` (`98138`/`4073`), `_fit_inverted_slopes`, `_fit_wedge_plates`, `_fit_exterior_slopes`, và `_fit_top_surface_tiles` (ưu tiên `2412b` trên nóc tối và tile lớn → nhỏ).
- [`engine/greedy_mesher.py`](./engine/greedy_mesher.py):
  - Gộp voxel còn lại từ lớn → nhỏ: `BRICK_SPECS` mở rộng tới **`2×8`, `2×6`, `1×8`, `1×6`** + `2×4`..`1×1`; các lớp plate (`is_plate=True`) bổ sung `PLATE_ONLY_SPECS` (`4×6` `3032`, `2×10` `3832`, `4×4` `3031`).
- [`engine/ldraw_exporter.py`](./engine/ldraw_exporter.py): entrypoint `glb_to_ldr()` xuất chuẩn `SHARED_CONTRACT.md`.
- [`engine/test_engine.py`](./engine/test_engine.py): **28 unit tests** (bao gồm kiểm tra không chồng chéo qua `_reconstruct_grid_from_ldr`).

### D. `frontend/` (Next.js 16 + Three.js LDraw Viewer)
- [`frontend/src/app/page.tsx`](./frontend/src/app/page.tsx): giao diện chính upload đa góc ảnh, chọn `resolution`, xem step-by-step `.ldr`.
- [`frontend/src/components/LdrViewer.tsx`](./frontend/src/components/LdrViewer.tsx): render 3D từ file `.dat` trong `frontend/public/ldraw/`.
- [`frontend/src/components/BomTable.tsx`](./frontend/src/components/BomTable.tsx): hiển thị bảng thống kê BOM.

---

## 3. Lệnh chạy môi trường & Trạng thái kiểm thử

- **Python virtualenv:** `.venv/bin/python`
- **Chạy toàn bộ unit test (77 tests):**
  ```bash
  cd /Users/do_thanh_son/Downloads/unbrick/brick-reverse-ai && .venv/bin/pytest -v engine/test_engine.py ai-pipeline/test_mesh_generator.py backend/test_backend.py
  ```
  Kết quả lần chạy xác minh cuối cùng: **77 passed, 0 failed** (`57.95s`).
- **Khởi chạy Backend (`uvicorn`):**
  ```bash
  cd /Users/do_thanh_son/Downloads/unbrick/brick-reverse-ai && .venv/bin/uvicorn backend.main:app --host 0.0.0.0 --port 8000
  ```
- **Khởi chạy Frontend (`Next.js`):**
  ```bash
  export PATH="$HOME/.local/node/bin:$PATH" && cd /Users/do_thanh_son/Downloads/unbrick/brick-reverse-ai/frontend && npm run dev
  ```
- **Dữ liệu test thật:** nằm trong `debug_runs/` (các mốc chính: `20261203_104959_c71c5021`, `20261203_134122_75f1ef80`, `20261203_140927_7a424759`, `20261203_143243_70ba638c`, và các lượt chạy gần nhất đến `20261203_150030_23c18e39`).

---

## 4. Vấn đề cốt lõi còn tồn tại & Việc cần làm tiếp

1. **Giới hạn của local TripoSR (`AI_3D_PROVIDER=local`):**
   - TripoSR vẫn chỉ tái tạo mesh 3D thô từ **1 ảnh chính** (`image_files[0]`), tạo bề mặt hữu cơ mượt và phình rộng (`~13` studs thay vì tỷ lệ xe Speed Champions `8` studs), khiến bước voxel hóa/lắp gạch vẫn cần nhiều plate `1×1`/`1×2`/`1×3` (`3024`/`3023`/`3623`) và có thể bị loang màu nhẹ khi chiếu từ ảnh góc chéo 3/4.
2. **2D→3D Part Mapping chưa khép vòng (Analysis-by-Synthesis / VLM Planner):**
   - `visual_matcher.py` hiện mới dừng ở gợi ý nhãn 2D, chưa tự render đối chiếu lại các tổ hợp part LDraw ở từng vùng chức năng (mũi, cửa, nắp máy, đuôi, vòm bánh) so với ảnh gốc, và chưa dùng VLM (`GEMINI_API_KEY`) hoặc 3D multi-view API (`tripo3d` v3 multiview / `Hunyuan3D-2mv`) để dựng hình chuẩn ngay từ đầu.

### Checklist công việc tiếp theo
- [ ] Kiểm tra các lượt chạy mới nhất trong `debug_runs/` (`20261203_150030_23c18e39`) để đánh giá output sau khi bật chiếu đa góc local.
- [ ] Chuẩn hóa tỷ lệ bề ngang theo LEGO thật (snap `width_studs` cho xe/kiến trúc thay vì bị mesh TripoSR phình to).
- [ ] Lọc góc ảnh 3/4 trong `_apply_multiview_projection_to_mesh` để tránh loang màu xám/tan từ rìa bánh/gầm lên thân vàng.
- [ ] Nâng cấp `part_fitter.py` sang lắp theo cụm vùng (zone-level assembly) có chấm điểm đối chiếu 2D↔3D, hoặc tích hợp thêm VLM / Multi-view 3D API.
