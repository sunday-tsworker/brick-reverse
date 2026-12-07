# Báo cáo INTEGRATE: fix-quality-speed (lần lặp 1, chưa có review.json)

Mọi số liệu dưới đây là số đo thật trên máy này (macOS, MPS), không ước tính. Không có git repo nên không commit.

## 1. Kết quả theo tiêu chí

| Tiêu chí | Run lỗi `163018` | Run mới (API, MOCK_MODE=false, local) | Đạt? |
|---|---|---|---|
| `y_plates` (stats) | 68 | **24** (x=14, z=24) | Đạt (<= ~25) |
| Trục dài nằm trên Z | X=24.5 stud, Z=18 (dài nằm trên X) | GLB extent xyz = [0.55, 0.386, 0.961]: **Z dài nhất**; tỷ lệ y/max(x,z) = **0.40** (cũ 1.14). LDR: X=15, Y=24 plate, Z=25.5 stud | Đạt |
| Green(2) | 44 part (4,5%) | **0** (và Dark Green 288 cũng 0) | Đạt |
| Đen (0) | 297/976 = 30,4% | 106/552 = **19,2%** | Giảm |
| Xám đậm (72) | 203/976 = 20,8% | 56/552 = **10,1%** | Giảm |
| Lime (27) | 40,8% | **69,7%** | |
| Tổng thời gian | 140,5 s (ai 110,2 / voxel 30,3 gồm segmentation) | **cold 75,3 s** (ai 58,7 / segment 7,5 / voxel 2,1); **warm 9,4 s và 8,9 s** | Đạt (< 140,5 s) |
| Test | 77 | **116 passed, 0 failed** | Đạt |

Số part: 976 -> 552. Kích thước ngang vẫn 14 stud (xe thật 6-8 stud). Đây là Q5 (snap chiều rộng), chưa nằm trong phạm vi lần này.

## 2. Test (task a)

Lệnh: `cd /Users/do_thanh_son/Downloads/unbrick/brick-reverse-ai && .venv/bin/pytest -q engine/test_engine.py ai-pipeline/test_mesh_generator.py ai-pipeline/test_part_segmenter_speed.py backend/test_backend.py`

- Lần chạy đầu (trước khi sửa): `2 failed, 112 passed` (88,7 s). Hai test lỗi: `test_detect_front_back_detail_regions_synthetic`, `test_detect_mislabeled_rear_three_quarter_view_extracts_taillights`.
- Lần chạy cuối (sau khi sửa): **`116 passed` (56,5 s)**. Gồm engine 32, test_mesh_generator + test_part_segmenter_speed 55 (42 + 13), backend 29.

### Nguyên nhân 2 test lỗi (hồi quy thật, không phải xung đột giữa gói A và B)
`part_segmenter._classify_silhouette_view` (gói B) coi ảnh là "side" khi aspect bbox >= 1.55. Ảnh tổng hợp trong test là thân 160x100 (aspect 1.6) có đèn hậu/đèn pha. `_infer_effective_view_role` nhận "side" và trả `right/left`, nên `_detect_front_back_detail_regions` không chạy và danh sách hint rỗng.
Ngưỡng 1.55 quá thấp: xe nhìn trước/sau có cánh gió, rộng 8 stud, dễ đạt ~1.6-1.7. Ảnh hông thật đo được 1.92 (run 163018, ảnh 01) và 2.23-3.84 (run 150030).

Sửa: `/Users/do_thanh_son/Downloads/unbrick/brick-reverse-ai/ai-pipeline/part_segmenter.py`, `_SIDE_VIEW_MIN_ASPECT = 1.8` (kèm comment số đo). Không sửa test. Sau sửa `test_mesh_generator.py` + `test_part_segmenter_speed.py` = 55 passed, gồm cả test ảnh thật `test_real_debug_run_inputs_if_present`.

### Sửa thêm trong `engine/voxelizer.py` (`_consolidate_shading_variants`)
Lần chạy thật đầu tiên vẫn còn Dark Green (288) 13 part (2,3%) và Green (2) bị gom chỉ nhờ bước prune cuối. Tìm ra 3 nguyên nhân:
1. `_is_dark_shade_of_dominant`: `dh <= 40` không phủ Dark Green (Lime hue 115, Dark Green hue 161, chênh 45.8). Đổi thành `dh <= 50`.
2. Thân Lime bị tách thành 27 (818 voxel) + 326 (296 voxel) nên share thô của 27 chỉ 35%, thấp hơn ngưỡng 0.50. Thêm `effective_counts` (cộng dồn biến thể đã gộp vào primary). Chỉ áp dụng cho primary có hue 100..140 (Lime, Yellowish Green).
3. Giới hạn hue 100..140 là có chủ đích: lần thử đầu áp dụng cho mọi hue (và khoảng 90..140) làm xe vàng baseline (hue Yellow 14 = 91) đổi từ 351 lên 357 brick và vi phạm `test_real_debug_glb_7a424759...` (`3023+3024 < 146`, thực tế 146). Với giới hạn 100..140, xe vàng quay lại 351 brick và 142 plate nhỏ, test đó pass mà không đổi test.
- Thêm 2 test mới trong `engine/test_engine.py`: `..._merges_dark_green_shadow_into_dominant_lime`, `..._lime_body_split_over_variants_absorbs_green_and_dark_green`.

### `.env`
`LOCAL_3D_MC_RESOLUTION` và `LOCAL_3D_CHUNK_SIZE` đúng là tên biến `mesh_generator.py` đọc (dòng 2150-2151, mặc định 256 và 8192). Không cần sửa `.env`.

## 3. Pipeline thật (task b)

Dữ liệu: 3 ảnh của run `163018` sao chép vào `/tmp/brick_verify/inputs/` (`01_input_01..03.png`), nhãn gốc `views=["right","front","back"]`, `resolution=24`.

### 3.1 Qua FastAPI TestClient `/api/convert` (đường code thật, có lifespan preload và segmentation song song)
Lệnh: `cd /Users/do_thanh_son/Downloads/unbrick/brick-reverse-ai && .venv/bin/python /tmp/brick_verify/api_run.py 3` (log: `/tmp/brick_verify/api_run.log`)

| Request | wall | ai_step | segment_step | voxel_step | total | stats |
|---|---|---|---|---|---|---|
| cold (process mới) | 75,35 s | 58,70 s | 7,49 s | 2,08 s | 75,31 s | 552 brick, x14 / y24 / z24 |
| warm 1 | 9,44 s | 3,31 s | 6,34 s | 3,07 s | 9,41 s | giống cold |
| warm 2 | 8,97 s | 4,21 s | 6,57 s | 2,37 s | 8,95 s | giống cold |

- Cold: preload nền ghi log `TripoSR + rembg 11.5s`, `DINOv2 0.5s`, `SlimSAM 0.5s`, `DINOv2 LDraw index 1.2s`, `CLIPSeg 0.9s`. `ai_step` cold gồm thời gian chờ preload và tải TripoSR lần đầu.
- Tổng nhỏ hơn tổng các bước vì `segment_step` chạy song song với `ai_step` (`total` ~ `ai_step` + `voxel_step` + phần segmentation chưa bị ẩn).

### 3.2 Từng stage (script `/tmp/brick_verify/time_stages.py`, sao chép từ script điều tra, trỏ ảnh về `/tmp/brick_verify/inputs`)
Chạy trước khi sửa voxelizer (không ảnh hưởng thời gian). Lệnh: `.venv/bin/python /tmp/brick_verify/time_stages.py` (log: `/tmp/brick_verify/stages.log`).

| Stage | cold | warm |
|---|---|---|
| `image_to_glb` | 64,42 s (load TripoSR + rembg 11,63 s) | 2,74 s |
| `detect_lego_semantic_regions` | 8,55 s | 4,59 s |
| `glb_to_ldr` | 2,02 s | 1,96 s |
| `align_mesh_canonical` | 0,02 s | 0,01 s |
| multiview projection | 0,08 s | 0,05 s |

Log cảnh báo của pipeline (đúng kỳ vọng): `Primary image changed from index 1 to 2 based on silhouette roles`, `View label 'front' disagrees with image content; treating image as 'top'`, `View label 'back' disagrees with image content; treating image as 'three_quarter'`.

## 4. Quan sát về dữ liệu đầu vào (lệch so với mô tả trong brief)
Xem trực tiếp từng file bằng `read_file` và qua mask foreground (`/tmp/brick_verify/fgmask_*.png`):
- `01_input_01.png` là **ảnh hông thuần** (mũi bên phải), nhãn gốc `right` là **đúng**.
- `01_input_02.png` là **ảnh trên cao nhìn từ phía mũi** (cánh gió ở đỉnh ảnh), nhãn `front` gần đúng.
- `01_input_03.png` là 3/4 sau từ trên cao, nhãn `back` gần đúng.

Brief (và báo cáo điều tra trước, vốn viết khi shell lỗi) mô tả ngược: 01 = top-front, 02 = side. Mapping đúng như trên cũng khớp `test_real_debug_run_inputs_if_present` (kỳ vọng `{1: right, 2: front, 3: top}`) và `metadata.json` (`filenames: "600x450 (1).png", "(2)", "600x450.png"`). Hệ quả: nguyên nhân tháp 68 plate là TripoSR nhận ảnh index 1 (ảnh trên cao nhìn từ mũi, nhãn `front`) làm ảnh chính, chứ không phải ảnh hông bị gắn nhãn `front`. Lần chạy mới đổi ảnh chính sang index 2 (log `Primary image changed from index 1 to 2`) và pipeline cho ra mesh dài trên Z, cao 24 plate. Kết luận về hiệu quả của Q1-Q4 không đổi.

## 5. PNG (task c)
Renderer PIL (`/tmp/brick_verify/render_pil.py`, tái dùng DIMS/parse từ `/tmp/brick_investigation/render_compare.py`, vì `matplotlib` không có trong `.venv`; không cài thêm gói). Lệnh: `.venv/bin/python /tmp/brick_verify/render_pil.py /tmp/brick_verify/api_cold /tmp/brick_verify/final` và tương tự cho `debug_runs/20261203_163018_e7115ec5` (prefix `old163018`).

| Nội dung | File |
|---|---|
| Ảnh input (3 ảnh cạnh nhau) | `/tmp/brick_verify/inputs_sheet.png` |
| LDR mới (front / side / top) | `/tmp/brick_verify/final_ldr_views.png` |
| GLB trung gian mới (front / side / top, màu đỉnh) | `/tmp/brick_verify/final_glb_views.png` |
| LDR cũ 163018 | `/tmp/brick_verify/old163018_ldr_views.png` |
| GLB cũ 163018 | `/tmp/brick_verify/old163018_glb_views.png` |
| Mask foreground (chẩn đoán) | `/tmp/brick_verify/fgmask_1.png`, `fgmask_2.png`, `fgmask_3.png` |

Đã xem các PNG:
- LDR mới có hình xe thấp, dài theo Z (view top thấy thân dọc, cánh gió đen ở một đầu, 2 vệt xám ở mũi, bánh ở 4 góc). Side view cho thấy mui dốc và gầm có bánh. Thân chủ yếu Lime, đen tập trung ở cản/gầm, không còn mảng xanh lá đậm.
- LDR cũ là tháp cao, mảng đỏ/xanh lá/đen/xám loang khắp thân.
- GLB mới: extent Z (0.961) > X (0.55) > Y (0.386), thân thấp và dài như xe thật.
- Còn lệch so với xe thật: rộng 14 stud (thật 6-8), cánh gió dài và khoang mui chưa tách rõ ở mức voxel 24 stud.

## 6. Thay đổi file (lần INTEGRATE này)
- `/Users/do_thanh_son/Downloads/unbrick/brick-reverse-ai/ai-pipeline/part_segmenter.py`: `_SIDE_VIEW_MIN_ASPECT` 1.55 -> 1.8.
- `/Users/do_thanh_son/Downloads/unbrick/brick-reverse-ai/engine/voxelizer.py`: `_is_dark_shade_of_dominant` (`dh <= 50`), `_consolidate_shading_variants` (`effective_counts` chỉ cho primary hue 100..140).
- `/Users/do_thanh_son/Downloads/unbrick/brick-reverse-ai/engine/test_engine.py`: thêm 2 test.
- Giao ước giữ nguyên: API, hệ tọa độ LDraw, 1 stud = 20 LDU, 1 plate = 8 LDU, xoay 90 độ quanh Y, chữ ký `image_to_glb` / `glb_to_ldr`.

## 7. Ghi chú
- Ba lần gọi API tạo thêm 3 thư mục trong `debug_runs/` (`20261204_0831...`, `20261204_0832...`, `20261204_0846...` và các lần warm). Hai run tham chiếu `163018` và `150030` vẫn còn nguyên.
- `/Users/do_thanh_son/Downloads/unbrick/brick-reverse-ai/.env` có dòng comment chứa một token Hugging Face dạng `hf_...`. Nên thu hồi/xoay token đó nếu file từng được chia sẻ.
- Chưa làm (ngoài phạm vi): Q5 snap chiều rộng 6/8 stud, Q6 chọn lốp theo cỡ, Q7/Q8.
