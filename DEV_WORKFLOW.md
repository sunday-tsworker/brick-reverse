# Dev workflow (nhanh)

Chạy từ thư mục gốc dự án. Cài công cụ dev một lần: `.venv/bin/pip install -r requirements-dev.txt`.

## 1. Test
| Mục đích | Lệnh | Thời gian (máy 12 GB) |
|---|---|---|
| Vòng nhanh (bỏ test `slow`) | `.venv/bin/pytest -q -m "not slow" -n 3` | ~31 s |
| Vòng gia tăng (chỉ test bị ảnh hưởng bởi code đổi) | `.venv/bin/pytest -q --testmon` | ~1 s (không đổi code) / ~28 s (đổi hint_assembler) |
| Đầy đủ trước khi giao | `.venv/bin/pytest -q` | ~70 s |

- Marker `slow` (test nạp model thật hoặc > ~2 s) và `realdata` được gán trong `conftest.py` (danh sách tên test).
- `--testmon` tự tắt khi dùng `-m`; lần đầu chạy tạo `.testmondata` (~105 s), các lần sau chỉ chạy test liên quan.
- Không dùng `-n auto` trên máy này (10 core nhưng 12 GB RAM, bị swap, chậm hơn). `-n 3` là hợp lý.
- Fixture cố định nằm ở `tests/fixtures/` (yellow_car, lime_car, speed_run_e7115ec5), không phụ thuộc `debug_runs/`.
- Hai test `test_real_debug_glb_75f1ef80...` và `..._7a424759...` vẫn skip: GLB gốc (`debug_runs/20261203_134122_75f1ef80`, `..._140927_7a424759`) đã bị xoá và không còn bản sao. Hai GLB Murcielago còn lại (145813, 150030) đã thử và không thoả assertion (6 vòm 3659 thay vì 4), nên không dùng thay thế.

## 2. Eval pipeline thật (`scripts/eval_run.py`)
```
.venv/bin/python scripts/eval_run.py                    # cold + warm, so với scripts/eval_baseline.json
.venv/bin/python scripts/eval_run.py --no-cold          # chỉ 1 lần warm
.venv/bin/python scripts/eval_run.py --engine-only      # dùng stage cache: chỉ chạy lại glb_to_ldr (~7 s tổng)
.venv/bin/python scripts/eval_run.py --refresh --engine-only   # xoá cache rồi tạo lại
.venv/bin/python scripts/eval_run.py --config PART_POOL_PRIOR=0 BRICK_DISABLE_HINT_ASSEMBLY=1
.venv/bin/python scripts/eval_run.py --config-set A:PART_POOL_PRIOR=0 --config-set C:BRICK_USE_BRICKOGNIZE=1
.venv/bin/python scripts/eval_run.py --strict           # exit 1 nếu có chỉ số xấu đi vượt ngưỡng
.venv/bin/python scripts/eval_run.py --update-baseline  # ghi lại baseline sau khi thay đổi có chủ đích
```
- Nhiều config chạy trong MỘT process (không restart). Kết quả JSON: `eval_out/latest.json`.
- Thêm ca test: sửa `scripts/eval_manifest.json` (`name`, `images`, `views`, `resolution`).
- Chỉ số: part khác nhau, tổng part, tỉ lệ plate nhỏ (3023/3024/3623), số hint, tỉ lệ uncertain, chồng chéo gạch, va chạm xi-lanh bánh xe, kích thước, màu, timing từng bước.
- `scripts/render_ldr.py OUT.png a.ldr [--inputs ...]` vẽ ảnh so sánh; `scripts/brick_analysis.py` chứa bộ kiểm tra chồng chéo.
- Eval luôn đặt `ENABLE_DEBUG_DUMP=false` nên không kích hoạt dọn `debug_runs/`.

## 3. Stage cache (mặc định TẮT)
- Bật: `BRICK_STAGE_CACHE=1` (thư mục `~/.cache/brick-reverse-ai/stage_cache/`, đổi bằng `BRICK_STAGE_CACHE_DIR`).
- Lưu (a) GLB của `image_to_glb`, (b) hints của `detect_lego_semantic_regions`. Khoá = sha256(bytes ảnh + views + env liên quan + hash mã nguồn module sinh ra + chữ ký index/pool với hints). Sửa `mesh_generator.py`, `part_segmenter.py`, `visual_matcher.py`, `external_recognizer.py`, `part_reference_pool.py` hoặc đổi env liên quan là tự vô hiệu.
- Sửa code engine/hint_assembler KHÔNG làm mất cache (đúng ý: engine luôn chạy lại).
- Xoá: `eval_run.py --refresh` hoặc xoá thư mục cache.
- Không bật cache khi đánh giá chất lượng nhận diện/mesh mà không `--refresh` sau khi đổi model ngoài danh sách khoá.

## 4. Biến môi trường (đọc lúc request, đổi được giữa các lần chạy trong một process)
`BRICK_USE_BRICKOGNIZE`, `PART_POOL_PRIOR` (bước tie-break điểm), `BRICK_DISABLE_HINT_ASSEMBLY`, `BRICK_HINT_MIN_CONF`, `BRICK_DISABLE_WIDTH_SNAP`, `BRICK_TARGET_WIDTH_STUDS`, `RECOG_*`, `BRICKOGNIZE_*`, `ENABLE_2D_PART_TAGGING`, `ENABLE_VISUAL_PART_MATCHER`.

Chỉ đọc lúc khởi động/nạp model (đổi cần process mới): `AI_3D_PROVIDER`, `LOCAL_3D_MODEL`, `DINOV2_MODEL_ID`, `SAM_MODEL_ID`, `CLIPSEG_MODEL_ID`, `BRICK_PRELOAD_WARMUP`, `DEBUG_DIR`. `PART_POOL_PRIOR` được đọc lúc request cho bước xếp hạng lại (`_load_part_prior`), nhưng thành phần pool của index DINOv2 có thể đã được dựng/cache từ lần đầu (trong bộ nhớ và `~/.cache/brick-reverse-ai/`); nếu cần so sánh pool khác nhau, chạy config đó trong process riêng.
