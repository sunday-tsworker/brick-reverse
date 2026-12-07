# Báo cáo: nhận diện part (R1 + R2 + R4)

## Kết quả thực tế (pipeline thật qua FastAPI TestClient, 3 ảnh xe vàng: right/front/back)

| Chỉ số | Trước | Sau | Mục tiêu |
|---|---|---|---|
| Tổng part | 247 | 249 | - |
| Part id khác nhau | 30 | 37 | >= 45 (CHƯA ĐẠT) |
| Tỉ lệ plate nhỏ 3023/3024/3623 | 54% | 44,6% | <= 40% (CHƯA ĐẠT) |
| Kích thước (stud x plate x stud) | 8 x 17 x 24 | 8 x 17 x 24 | x <= 9 (đạt) |
| Màu Yellow (14) / Dark Grey (72) / Black (0) / Red (28) | - | 79,5% / 7,6% / 5,2% / 4,8% | - |
| Green / Tan | - | 0% / 0% (không có trong BOM) | - |
| Số hint vùng | 31 | 180 (112 uncertain = 62%) | - |
| Hint id khác nhau (chắc chắn) | 15 | 36 | - |
| Build index một lần (775 part, 6200 view) | 2 s (76 part) | ~171 s, sau đó load 1-2 s | - |
| Cold | 22 s | 23,8 s | - |
| Warm | 8 s | 11,2 – 11,6 s | <= ~15 s (đạt) |
| Test | 134 | 158 pass | tất cả pass (đạt) |

Số liệu từ lần chạy cuối. Overlap: không có kiểm tra riêng cho lần chạy này; bộ test engine (reconstruct grid) pass và assembler chỉ đặt part vào voxel trống. R4 đã kiểm tra overlap trên GLB thật ở bước trước, kết quả không có overlap.

## Lỗi tích hợp đã sửa
- `part_segmenter._multiscale_region_detections` (R2) bỏ qua phần của R1: không gộp các view của mỗi part, không có `candidates`, `uncertain` chỉ dựa trên similarity < 0.5 (3% hint). Đã đổi sang `_collapse_by_part` và `_candidates_and_uncertainty` của R1. Hint uncertain giờ có `matched_part_id: None` và `candidates`.
- `engine/hint_assembler.py` (R4) bỏ qua mọi hint uncertain, nên sau thay đổi trên gần như không còn hint nào được dùng. Giờ hint uncertain vẫn được thử bằng top-K `candidates`; chúng phải qua cùng các điều kiện footprint, màu và lớp vỏ ngoài. Hint không có `candidates` vẫn bị bỏ qua.
- Tác động: id 33 -> 37, plate nhỏ 45,0% -> 44,6% (trước khi sửa assembler: 33 id, 45%).

## Vì sao chưa đạt >= 45 id và <= 40%
- Mô hình voxel chỉ rộng 8 stud và mỏng. Theo R4, ~10.000 vị trí ứng viên bị loại vì voxel không trống, ~250 bị loại vì màu hoặc đỉnh không mở.
- Độ chính xác nhận diện bằng DINOv2 cosine còn thấp: margin giữa top-1 và top-2 median 0,015. Nhiều id khớp không hợp lý về kích thước (ví dụ `6107`, 5x5x3 trên mô hình 8 stud).
- Id 2412b (grille) lặp 25 lần trước khi có `uncertain`.
- Đã lặp một lần theo yêu cầu. Cải thiện tiếp cần thay đổi cách khớp (R3) hoặc dữ liệu tham chiếu (R5), hoặc tăng độ rộng voxel, nên để hỏi người dùng.

## Hiệu năng
- Có lúc segment_step lên 80–146 s (và ai_step 134 s) do swap bộ nhớ: máy dùng ~10,5/12 GB swap khi đang chạy các agent khác. Sau khi máy rảnh: cold 23,8 s, warm 11,2 s (segment ~10 s).
- Segmenter warm 18 s khi chạy riêng lúc máy còn tải.

## Ảnh render (PIL)
- `/tmp/brick_verify/final_parts/fin_ldr_views.png` (LDR: front/side/top)
- `/tmp/brick_verify/final_parts/fin_glb_views.png` (GLB)
- Ảnh gốc: `/tmp/brick_verify/yellow_inputs/01_input_0{1,2,3}.png`
- Nhận xét: hình khối xe, 4 bánh, kính và phần xám/đen đúng vị trí. Chi tiết nhỏ (đèn, lưới) còn thô, mui và cánh gió dạng thấp vẫn bị gộp thành plate.

## Biến môi trường mới
- R1: `DINOV2_MODEL`, `PART_POOL_MAX` (800), `RECOG_UNCERTAIN_SCORE` (0.55), `RECOG_UNCERTAIN_MARGIN` (0.01), `RECOG_TOP_K` (5).
- R2: `BRICK_MULTISCALE_REGIONS` (true), `BRICK_MAX_REGIONS_PER_VIEW` (60), `BRICK_SAM_GRID` (14x8), `BRICK_SPLIT_AREA_RATIO` (0.08), `BRICK_REGION_WORK_SIZE` (384), `BRICK_REGION_TIME_BUDGET_S` (6.0).
- R4: `BRICK_DISABLE_HINT_ASSEMBLY` (tắt), `BRICK_HINT_MIN_CONF` (0.6).

## File đã sửa trong bước tích hợp
- `ai-pipeline/part_segmenter.py` (gộp view theo part, candidates, uncertain theo R1)
- `engine/hint_assembler.py` (thử candidates của hint uncertain)

## Giới hạn
- Part SNOT (lắp nghiêng/ngang) không thể biểu diễn do giao ước: chỉ stud-up, xoay 90° quanh Y.
- Part bị che khuất trong ảnh cho kết quả uncertain; 62% hint hiện uncertain.
- Pool 775 part là tập con LDraw (loại Pattern, Sticker, minifig, flexible…); part ngoài pool không bao giờ được nhận diện.
- Lần đầu build index mất ~171 s (cache ở `~/.cache/brick-reverse-ai/`).

## Còn lại (sẽ hỏi người dùng sau)
- R3: Brickognize (nhận diện ảnh qua dịch vụ ngoài).
- R5: Rebrickable (danh mục/giá/màu).
