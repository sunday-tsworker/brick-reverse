# Báo cáo tích hợp R3 (Brickognize) + R5 (Rebrickable prior)

## 1. Test
- `.venv/bin/pytest -q engine ai-pipeline backend`: **173 passed, 2 skipped**.
- 2 test skip (`engine/test_engine.py:888, :986`) vì thiếu fixture GLB trong `debug_runs/`. Nguyên nhân: các lần chạy API của tôi bật dump debug, cơ chế giữ tối đa 50 run đã xoá run cũ `7a424759`. Đây là tác dụng phụ của việc chạy pipeline thật, không phải lỗi code. Trước đó chạy là 175 passed.
- Đã nối `get_part_prior_weight` vào `_select_plausible_part_match` (`ai-pipeline/visual_matcher.py`): `rank_score += 0.2 * get_part_prior_weight(pid)`. Tối đa ~0.014, nhỏ hơn các boost 0.02 sẵn có, chỉ phá hòa. Lần đầu tôi cộng nguyên trọng số 0.07 và làm hỏng `test_select_plausible_part_match_new_categories`; đã giảm hệ số xuống 0.2 và test pass. Giá trị trả về (`sim`) không đổi. `PART_POOL_PRIOR=0` thì thêm 0.

## 2. Ba cấu hình (3 ảnh xe vàng, labels [right, front, back], resolution 24, MOCK_MODE=false, AI_3D_PROVIDER=local, FastAPI TestClient)
Script: `/tmp/brick_verify/api_run.py`, `analyze.py`. Kết quả JSON/LDR: `/tmp/brick_verify/final_r3r5/{A,B,C}_{cold,warm}.*`.

| | A (không Brickognize, không prior) | B (prior, không Brickognize) | C (prior + Brickognize) |
|---|---|---|---|
| Part id khác nhau | 37 | 39 | 38 |
| Tỉ lệ plate nhỏ 3023/3024/3623 | 44.6% | 45.5% | 45.4% |
| Tổng part | 249 | 257 | 262 |
| Kích thước (studs) | x8, y17 plates, z24 | giống A | giống A |
| Số hint | 180 | 180 | 180 |
| Hint uncertain | 112 (62%) | 128 (71%) | 114 (63%) |
| Latency cold (tiến trình mới, gồm preload) | 27.7 s | 26.6 s | 44.3 s |
| Latency warm | 11.3 s | 11.2 s | 14.6 s |
| Request Brickognize | 0 | 0 | 40 (cold, cache rỗng), 0 (warm) |

- Nguồn hint ở C: 17 hint `brickognize`, 160 `sam_dinov2`, 3 `dinov2`.
- Brickognize thêm ~17.7 s ở lần cold (40 request thật, cache rỗng) và ~3.4 s ở warm (xử lý crop + cache đọc).
- Kết quả A khớp số cũ (37 id, 44.6%), nên baseline tái lập được.

### Kiểm tra chồng lấn (overlap)
`/tmp/brick_verify/analyze.py` dựng lại lưới từ LDR, dùng hình học catalog (kể cả part ngoài catalog qua `load_extra_part`, như 5849, 3023b). Bánh xe 11208/11209 (test engine hiện fail trên 2 id này) được kiểm riêng bằng hình trụ (bán kính và nửa bề rộng từ `WheelAssemblySpec`, trục = cột Z của ma trận xoay, trừ 1 LDU), so với các ô đã có part.
- A, B, C: 0 chồng lấn giữa các part gạch; 6 bánh (3 trục), 0 va chạm hình trụ với ô đã chiếm.
- Hạn chế: kiểm theo tâm ô (voxel), không phải giao mesh chính xác.

## 3. Chọn cấu hình mặc định
- **Không đạt mục tiêu** (id >= 45, plate nhỏ <= 40%) ở bất kỳ cấu hình nào: tốt nhất là B với 39 id và 45.5%.
- Khác biệt giữa A, B, C nằm trong vùng nhiễu (±2 id, ±1 điểm %). C không cải thiện id hay tỉ lệ plate, tốn thêm 17.7 s cold, và R3 từng đo 0/16 kết quả Brickognize trùng top-5 DINOv2, nên độ tin cậy chưa kiểm chứng.
- Quyết định: **không bật Brickognize**. Không ghi `BRICK_USE_BRICKOGNIZE=1` vào `.env` (giữ mặc định tắt).
- `PART_POOL_PRIOR` giữ mặc định **1** (pool 911 part, B có 39 id so với 37 của A, warm không chậm hơn). Bằng chứng yếu; nếu muốn an toàn tuyệt đối đặt `PART_POOL_PRIOR=0`. Lưu ý B có tỉ lệ uncertain cao hơn A (71% so với 62%). Tôi chưa chạy riêng `RECOG_PRIOR_WEIGHT=0` với pool mở rộng.

## 4. Một vòng lặp tìm nguyên nhân gốc
Dùng GLB debug cũ + hint của B (`/tmp/brick_verify/asm_stat.py`):
- `hint_assembler`: 102 hint đủ điều kiện, chỉ **28 hint được đặt** (61 part, 19 id), 74 hint bị loại ở bước kiểm tra vừa khít/màu thuần (>= 80% một màu) trong mô hình chỉ 8x17x24.
- Khoảng 190/257 part còn lại là phần lấp của mesher, chủ yếu 3024/3023/3623.
- Thử `BRICK_HINT_MIN_CONF` 0.5 và 0.0: 38 id (không tăng). Thử nới `_MAX_MEAN_SHELL` 3.0 và 5.0: 39 id (không đổi). Không áp dụng thay đổi nào từ các thử nghiệm này.
- Kết luận: nút thắt nằm ở hình học và độ phân giải mô hình cùng bộ lấp mesher, không phải bộ nhận diện part. Cải thiện đa dạng part cần thay đổi hành vi lắp ráp hoặc mesher (quyết định sản phẩm, chưa làm).

## 5. Ảnh render
Renderer tự viết: `/tmp/brick_verify/render_pil.py` (file cũ không còn trong /tmp).
- Tổng hợp (hàng 1 là 3 ảnh input; hàng 2-4 là A, B, C với 2 góc iso, cạnh, trên): `/tmp/brick_verify/final_r3r5/sheet.png`
- Từng cấu hình: `/tmp/brick_verify/final_r3r5/{A,B,C}_views.png`

Nhận xét sau khi xem: ba cấu hình trông gần như giống nhau. Hình dáng xe thể thao (mũi thấp, cabin, cánh sau) và màu vàng ra đúng, phần kính tối và nóc đen có mặt. Sai khác lớn so với ảnh: mô hình có **3 trục bánh (6 bánh)** trong khi ảnh chỉ có 2 trục; bề mặt nhiều mảng plate nhỏ, có khe hở ở mặt bên; nắp và cửa sau dựng thô.

## 6. Biến môi trường
- Mới/đã có từ R5: `REBRICKABLE_API_KEY` (có sẵn), `PART_POOL_PRIOR` (mặc định 1), `RECOG_PRIOR_WEIGHT` (mặc định 0.07; khi re-rank nhân thêm 0.2).
- Từ R3: `BRICK_USE_BRICKOGNIZE` (mặc định tắt), `BRICK_BRICKOGNIZE_MAX_CROPS` (40), `BRICK_BRICKOGNIZE_TIME_BUDGET_S` (20), `BRICKOGNIZE_WEIGHT` (0.6), `BRICKOGNIZE_ACCEPT_SCORE` (0.6), `BRICKOGNIZE_ACCEPT_MARGIN` (0.05), `BRICKOGNIZE_MAX_RPS` (3), `BRICKOGNIZE_BASE_URL`.
- `.env` không bị sửa.

## 7. Riêng tư và số request
- Brickognize chỉ nhận ảnh crop vùng (256 px, nền trắng), không gửi ảnh gốc, không gửi key. Người dùng đã đồng ý. Key Rebrickable không được in hay ghi vào đâu.
- Request thật: Rebrickable **101** (R5, một lần, đã cache). Brickognize **40** trong lần chạy C cold ở bước này, cộng 40 của thí nghiệm R3 trước đó (tổng 80). Cache của lần chạy này ở `/tmp/brick_verify/bk_cache` (tạm).

## 8. Hạn chế còn lại
- Mục tiêu id >= 45 và plate <= 40% chưa đạt.
- Brickognize chưa có ground truth để đo đúng/sai; endpoint bị ghi là legacy, điều khoản chưa đọc; trường màu chưa xác nhận.
- Kiểm tra overlap là xấp xỉ theo ô, bánh xe dùng hình trụ.
- Chỉ đo trên một mẫu (3 ảnh xe vàng); lần cold C gồm 40 request thật nên chịu ảnh hưởng mạng.
- R3 #3 và R5 các phần để sau chưa làm.
