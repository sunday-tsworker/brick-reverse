# Báo cáo: dev-tooling (rút ngắn vòng integrate)

Phạm vi: chỉ công cụ. Không đổi hành vi nhận diện/lắp ráp; mặc định (cờ tắt) giữ nguyên. Assertion của test không đổi.

## Đã thêm
| Hạng mục | File |
|---|---|
| Fixtures cố định | `tests/fixtures/{yellow_car,lime_car,speed_run_e7115ec5}/` (ảnh input, `02_intermediate.glb`, metadata). `ai-pipeline/test_part_segmenter_speed.py` dùng fixture thay vì `debug_runs/` |
| Eval script | `scripts/eval_run.py`, `scripts/eval_manifest.json`, `scripts/eval_baseline.json`, `scripts/brick_analysis.py` (kiểm tra chồng chéo đầy đủ gồm xi-lanh bánh xe), `scripts/render_ldr.py` |
| Stage cache (opt-in) | `ai-pipeline/stage_cache.py`; hook trong `backend/main.py` (`_stage_cache_module`, `_timed_semantic_hints`, `_run_conversion_pipeline`); test `backend/test_stage_cache.py` (6 test offline: bật/tắt, khoá đổi theo ảnh/views/env/mã/pool, hit/miss/invalidate/clear) |
| Tăng tốc test | `pytest.ini` (marker `slow`, `realdata`), `conftest.py` (gán marker), `requirements-dev.txt` (pytest-xdist, pytest-testmon; đã cài vào `.venv`) |
| Hint contract | `ai-pipeline/hint_schema.py` (`validate_hint`, `validate_hints`), `ai-pipeline/test_hint_contract.py` (7 test: schema, producer `detect_lego_semantic_regions` trên ảnh synthetic, producer `external_recognizer` với HTTP mock, consumer `assemble_from_hints` + `fit_specialized_parts` với mọi tổ hợp khoá tuỳ chọn gồm `matched_part_id=None` + `candidates`) |
| Tài liệu | `DEV_WORKFLOW.md` |

## Cách dùng (tóm tắt, chi tiết trong `DEV_WORKFLOW.md`)
- Nhanh: `.venv/bin/pytest -q -m "not slow" -n 3`
- Gia tăng: `.venv/bin/pytest -q --testmon`
- Đầy đủ: `.venv/bin/pytest -q`
- Eval: `.venv/bin/python scripts/eval_run.py [--no-cold] [--engine-only] [--refresh] [--config K=V ...] [--config-set NAME:K=V,...] [--strict] [--update-baseline]`

## Thời gian
| | Trước | Sau |
|---|---|---|
| Bộ test | ~63-77 s (173 test) | nhanh `-m "not slow" -n 3`: **~27-31 s** (175 test); gia tăng `--testmon`: **~1 s** nếu không đổi code, **~28 s** sau khi đổi `engine/hint_assembler.py` (lần đầu tạo db ~105 s); đầy đủ: **~77 s** (186 test, thêm 13 test mới) |
| Kiểm tra pipeline thật | 10-25 s mỗi lần x 3 config + script /tmp | `eval_run.py` cold+warm: 41 s (cold 26.7 s, warm 10.9 s); `--engine-only` (cache): **~7 s** tổng (glb_to_ldr ~4-6 s lần đầu trong process) |
| Vòng integrate mới (`eval --engine-only` + test nhanh) | ~10-15 phút (suite + 3 config cold/warm + script ad hoc) | **~35-40 s** khi chỉ đổi engine/assembly; khi đổi nhận diện/mesh thì chạy `--refresh` (~30 s cho 1 config) |
| Nhiều config A/B/C | restart mỗi lần | 1 process, `--config-set` |

Số "trước" lấy từ các lần đo trước (không đo lại vòng cũ đầy đủ để giữ thời gian). `-n auto` chậm hơn (full 120 s) vì swap RAM nên tài liệu dùng `-n 3`.

## Xác minh
- Cùng đầu vào, cùng env: LDR sha256 giống nhau giữa lần cold, warm (không cache) và `--engine-only` (cache): `cb2185f13aa2ee31`. Mọi chỉ số bằng baseline (38 part khác nhau, 247 part, plate nhỏ 44,1%, 180 hint, 57,2% uncertain, 0 chồng chéo, 0 va chạm bánh xe).
- Full suite: 186 passed, 2 skipped.
- Baseline `scripts/eval_baseline.json` tạo từ output hiện tại của cấu hình `.env` hiện hành (yellow_car, res 24).

## Biến môi trường
Mới: `BRICK_STAGE_CACHE=1` (mặc định tắt), `BRICK_STAGE_CACHE_DIR`. Eval đặt `ENABLE_DEBUG_DUMP=false`. Danh sách cờ đọc lúc request / lúc khởi động có trong `DEV_WORKFLOW.md` §4. Không in hay ghi `REBRICKABLE_API_KEY`; `.env` không bị sửa.

## Giới hạn
- 2 test vẫn skip: `test_real_debug_glb_75f1ef80_zero_overlap_and_4of4_arches` (cần `debug_runs/20261203_134122_75f1ef80`) và `test_real_debug_glb_7a424759_zero_overlap_4of4_arches_and_reduced_parts` (cần `..._140927_7a424759`). Hai GLB đã bị retention xoá và không có bản sao. Hai GLB Murcielago cùng ngày (145813, 150030) đã thử: cho 6 vòm `3659` thay vì 4, không thoả assertion, nên không dùng thay thế và không nới assertion. Cần tạo lại GLB gốc (chạy lại ảnh Murcielago) nếu muốn bật lại.
- Khoá cache của hints dùng chữ ký tên+kích thước file trong `~/.cache/brick-reverse-ai/`, không băm nội dung index; thay model bên ngoài danh sách env khoá cần `--refresh`.
- `--testmon` không hoạt động cùng `-m`; test gán `slow` bằng danh sách tên trong `conftest.py` (cần cập nhật khi có test chậm mới).
- Engine-only vẫn ~4-6 s ở lần đầu mỗi process (nạp catalog); warm trong cùng process ~1 s.
- `PART_POOL_PRIOR` đổi giữa các config trong cùng process chỉ ảnh hưởng bước xếp hạng lại; pool của index có thể đã dựng sẵn.

## Next
1. Cache embedding theo từng part gia tăng cho index DINOv2 (hoãn): hiện đổi pool phải dựng lại 134-171 s.
2. Vấn đề sản phẩm còn mở từ báo cáo r3r5: xe ra 6 bánh thay vì 4 (mô hình có 3 trục); `hint_assembler` chỉ đặt 28/102 hint; mesher lấp ~190/257 part bằng plate nhỏ.
3. Tạo lại fixture GLB cho 2 test đang skip.
4. Thêm ca eval (lime_car, ảnh MOC khác) vào `eval_manifest.json`, rồi `--update-baseline` có chủ đích.
