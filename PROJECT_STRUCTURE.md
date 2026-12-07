# Brick Reverse AI: cấu trúc dự án

> Tài liệu cấu trúc hiện hành (cập nhật 2026-12-04, đối chiếu với code). [`PROJECT_HANDOFF.md`](./PROJECT_HANDOFF.md) là bản cũ hơn (ngày 2026-12-03): số test, danh sách module và vấn đề tồn đọng trong đó đã lỗi thời. Khi hai file khác nhau, dùng file này, và khi file này khác code thì code đúng.
> Cài đặt môi trường: xem [`SETUP.md`](./SETUP.md). Vòng dev/test nhanh: [`DEV_WORKFLOW.md`](./DEV_WORKFLOW.md). Giao ước bắt buộc: [`SHARED_CONTRACT.md`](./SHARED_CONTRACT.md).

## 1. Mục đích

Nhận 1 đến 6 ảnh chụp đa góc của một mô hình LEGO (xe MOC kiểu Speed Champions là ca chính), dựng mesh 3D, nhận diện part trên ảnh, rồi xuất file LDraw `.ldr` kèm BOM (danh sách part, màu, số lượng).
Backend FastAPI điều phối `ai-pipeline` (ảnh sang GLB, ảnh sang hint part) và `engine` (GLB sang `.ldr`). Frontend Next.js + Three.js cho upload ảnh và xem mô hình 3D từng bước.

## 2. Cây thư mục

Bỏ qua: `.venv/`, `node_modules/`, `__pycache__/`, `.next/`, nội dung `debug_runs/`, danh sách part LDraw.

```
brick-reverse-ai/
├── SHARED_CONTRACT.md        Giao ước bắt buộc: hệ trục LDU, định dạng .ldr, chữ ký hàm, REST API
├── PROJECT_STRUCTURE.md      (file này)
├── SETUP.md                  Hướng dẫn cài môi trường macOS / Windows
├── DEV_WORKFLOW.md           Lệnh test nhanh/gia tăng/đầy đủ, eval, stage cache
├── PROJECT_HANDOFF.md        Bản bàn giao cũ (2026-12-03), một phần lỗi thời
├── requirements.txt          Phụ thuộc Python runtime (giống backend/requirements.txt)
├── requirements-dev.txt      pytest-xdist, pytest-testmon (chỉ cho dev)
├── pytest.ini                testpaths = engine ai-pipeline backend; marker slow, realdata
├── conftest.py               Gán marker slow/realdata theo tên test
├── .env                      Cấu hình cục bộ (không commit, có API key)
├── .env.example              Mẫu .env chỉ có placeholder
├── backend/
│   ├── main.py               FastAPI app: /api/convert, /health, /api/debug/runs*, preload model, debug dump
│   ├── requirements.txt      Bản sao requirements.txt
│   ├── test_backend.py       CORS, validate input, error logging, dọn debug_runs, MOCK end-to-end
│   ├── test_stage_cache.py   Stage cache bật/tắt, khoá, hit/miss
│   └── test_warmup.py        Preload/warm-up
├── ai-pipeline/              (thư mục có dấu "-", backend nạp module theo đường dẫn file)
│   ├── mesh_generator.py     image_to_glb(): TripoSR local / Tripo3D / Replicate / HF Space, rembg, chiếu màu đa góc
│   ├── part_segmenter.py     detect_lego_semantic_regions(): vùng SAM đa tỉ lệ, CLIPSeg, chi tiết đèn/lưới
│   ├── visual_matcher.py     SlimSAM + DINOv2, index ảnh render part, prior Rebrickable
│   ├── part_reference_pool.py Chọn pool part nhận diện từ thư viện LDraw, render, nhúng DINOv2
│   ├── hint_schema.py        Schema dict "hint" dùng chung ai-pipeline ↔ engine
│   ├── stage_cache.py        Cache GLB + hints theo sha256 (opt-in)
│   ├── fs_utils.py           replace_with_retry(): os.replace thử lại khi Windows khoá file
│   ├── rebrickable_client.py Client Rebrickable API (≤1 req/s, cache đĩa)
│   ├── part_id_map.py        Map id BrickLink/Rebrickable ↔ LDraw
│   ├── brickognize_client.py Client Brickognize API (tắt mặc định)
│   ├── external_recognizer.py Cắt crop vùng, gọi Brickognize, gộp điểm với DINOv2
│   ├── tsr/                  Mã TripoSR (giấy phép MIT trong tsr/LICENSE)
│   └── test_*.py             Test mesh, segmenter, pool, Rebrickable, Brickognize, hint contract, chọn device (test_device_selection.py), fs_utils (test_fs_utils.py)
├── engine/
│   ├── ldraw_exporter.py     glb_to_ldr(): entrypoint theo SHARED_CONTRACT
│   ├── voxelizer.py          Voxel hoá 20:8:20 LDU, map màu CIEDE2000, width snap, gộp màu
│   ├── part_fitter.py        Lắp part chuyên dụng: bánh, vòm, kính, slope, tile...
│   ├── hint_assembler.py     Đặt part theo hint nhận diện vào voxel trống
│   ├── greedy_mesher.py      Lấp voxel còn lại bằng brick/plate lớn → nhỏ
│   ├── ldraw_catalog.py      Parse .dat từ frontend/public/ldraw, catalog part + bánh xe
│   └── test_*.py             Test engine, width snap, bánh xe, hint assembler
├── frontend/                 Next.js 16.4.6 + React 19.3 + three 0.187, Tailwind 4
│   ├── package.json          Scripts: dev, build, start, lint
│   ├── next.config.ts        Turbopack + Tailwind loader
│   ├── src/app/page.tsx      Trang chính: upload đa góc, chọn resolution, gọi API, tải .ldr
│   ├── src/components/LdrViewer.tsx  Render .ldr bằng Three.js LDrawLoader từ /ldraw/
│   ├── src/components/BomTable.tsx   Bảng BOM
│   ├── src/lib/ldrawColors.ts        Bảng màu LDraw
│   ├── src/lib/sampleLdr.ts          Mô hình mẫu
│   ├── src/types/brick.ts            Kiểu dữ liệu response
│   └── public/ldraw/         Thư viện LDraw đầy đủ (~617 MB, 25.235 file .dat; không commit)
├── scripts/
│   ├── eval_run.py           Chạy pipeline thật qua TestClient, so với baseline
│   ├── eval_manifest.json    Danh sách ca eval (hiện có yellow_car)
│   ├── eval_baseline.json    Chỉ số baseline
│   ├── brick_analysis.py     Kiểm tra chồng chéo part + xi-lanh bánh xe
│   ├── render_ldr.py         Vẽ PNG so sánh LDR (box render bằng PIL)
│   └── build_rebrickable_cache.py  Dựng prior Speed Champions + map id (chạy 1 lần)
├── tests/fixtures/           yellow_car, lime_car, speed_run_e7115ec5: ảnh input + 02_intermediate.glb + metadata
├── debug_runs/               Artifact mỗi request (tự dọn), không commit
├── eval_out/latest.json      Kết quả eval gần nhất
└── .agents/tasks/*/report.md Báo cáo các vòng phát triển trước
```

## 3. Luồng dữ liệu end-to-end

```mermaid
flowchart TD
    U[Frontend page.tsx<br/>1-6 ảnh + views + resolution] -->|POST /api/convert multipart| B[backend/main.py convert_image<br/>validate, lưu ảnh tạm / debug_runs]
    B --> W[_wait_for_model_preload<br/>preload chạy nền lúc khởi động]
    W --> SC{BRICK_STAGE_CACHE=1?}
    SC -->|hit| GLB
    SC -->|miss| M
    W --> S

    subgraph AI1 [ai-pipeline/mesh_generator.py · image_to_glb]
        M{AI_3D_PROVIDER} -->|local| T[TripoSR local<br/>mps / cuda / cpu, LOCAL_3D_DEVICE ghi đè]
        M -->|tripo3d / replicate / huggingface| C[Cloud provider]
        M -->|MOCK_MODE=true| MK[Khối giả lập]
        T --> R[rembg u2netp tách nền]
        R --> MC[Marching cubes<br/>shim skimage, MC_RESOLUTION]
        MC --> P[Chuẩn hoá: trục dài về Z, chiều cao,<br/>chiếu màu đa góc theo silhouette,<br/>khoét cockpit mở]
    end
    P --> GLB[(02_intermediate.glb)]
    C --> GLB
    MK --> GLB

    subgraph AI2 [ai-pipeline/part_segmenter.py · detect_lego_semantic_regions · chạy song song trong ThreadPool]
        S[Ảnh input] --> RG[Vùng SlimSAM đa tỉ lệ<br/>lưới 14x8, tối đa 60 vùng/ảnh]
        RG --> DM[DINOv2 so với index ~911 part<br/>+ prior Rebrickable phá hoà]
        DM --> UC[Gộp theo part, top-K candidates,<br/>đánh dấu uncertain]
        S --> DT[CLIPSeg + chi tiết đèn/lưới/ống xả]
        UC --> BK{BRICK_USE_BRICKOGNIZE?}
        BK -->|bật| BR[Brickognize crop 256px, gộp điểm]
        BK -->|tắt| H
        BR --> H
        DT --> H[(Danh sách hint)]
    end

    GLB --> E1
    H --> E1
    subgraph EN [engine/ldraw_exporter.py · glb_to_ldr]
        E1[voxelizer: lưới 20:8:20 LDU,<br/>width snap 8/6 stud, gộp biến thể màu] --> E2[part_fitter: bánh + lốp, vòm,<br/>kính lái, khoét cockpit]
        E2 --> E3[hint_assembler: đặt part theo hint]
        E3 --> E4[part_fitter: inverted slope, slope,<br/>wedge plate, round, tile mặt trên]
        E4 --> E5[greedy_mesher: brick/plate lớn → nhỏ]
        E5 --> E6[export: dòng LDraw type 1 + BOM + stats]
    end
    E6 --> RES[JSON ldr_content, bom, stats<br/>header X-Run-Id, X-Mock-Mode]
    RES --> V[LdrViewer.tsx + BomTable.tsx]
```

Ghi chú:
- Segmentation chỉ cần ảnh nên chạy đồng thời với `image_to_glb` (`backend/main.py:_run_conversion_pipeline`). Lỗi segmentation không làm hỏng request, engine chạy không có hint.
- Ở `MOCK_MODE=true` backend không preload model và không chạy segmentation (`backend/main.py:365`).
- Request đầu tiên chờ thread preload xong (tối đa 900 s, `_PRELOAD_WAIT_TIMEOUT_SECONDS`).

## 4. Mô tả từng module

### backend/main.py
| Thành phần | Mô tả |
|---|---|
| `POST /api/convert` | `images` (1-6 file `.jpg/.jpeg/.png/.webp`, vẫn nhận field cũ `image`), `views` (JSON array, nhãn `front/left/back/right/top/other`), `resolution` 16-48 (mặc định 24). Trả `ConvertResponse` theo SHARED_CONTRACT. |
| `GET /health` | `{"status": "ok"}` |
| `GET /api/debug/runs`, `/api/debug/runs/{run_id}`, `/api/debug/runs/{run_id}/ldr` | Liệt kê 20 run gần nhất, xem metadata, tải `.ldr` |
| `lifespan` | Nạp `.env` (không ghi đè env có sẵn), log cấu hình, dọn `debug_runs`, khởi động preload |
| `_preload_models()` | TripoSR + rembg (khi `AI_3D_PROVIDER=local`), DINOv2, SlimSAM, index LDraw DINOv2, CLIPSeg; warm-up nếu `BRICK_PRELOAD_WARMUP` |
| `_run_conversion_pipeline(...)` | Chạy mesh và segmentation song song, rồi `glb_to_ldr(..., semantic_hints=...)`; đo `latency_ms` (`ai_step`, `segment_step`, `voxel_step`, `total`) |
| `cleanup_debug_runs()` | Xoá run cũ hơn `DEBUG_RETENTION_DAYS` (7) và giữ tối đa `DEBUG_MAX_RUNS` (50). Chỉ chạy lúc khởi động. |
| CORS | Chỉ `http://localhost:3000` (`backend/main.py:918`) |

Mỗi request (khi `ENABLE_DEBUG_DUMP=true`) ghi `debug_runs/<YYYYmmdd_HHMMSS>_<run_id>/`: `01_input_*`, `02_intermediate.glb`, `03_output.ldr`, `metadata.json`.

### ai-pipeline
| File | Hàm public chính | Ghi chú |
|---|---|---|
| `mesh_generator.py` | `image_to_glb(image_path: str \| Sequence[str], output_glb_path: str, views: Sequence[str] \| None = None) -> str` (SHARED_CONTRACT); `warmup_local_triposr(model_id=None, device=None, chunk_size=None, mc_resolution=None) -> float`; `align_mesh_canonical(mesh) -> Trimesh` | Provider: `local` (TripoSR), `tripo3d`, `replicate`, `huggingface` (Hunyuan3D-2mv), `auto` theo tiền tố key. Nội bộ: `_generate_via_local`, `_orient_long_axis_to_z`, `_apply_multiview_projection_to_mesh`, `_carve_open_cockpit_from_side`, `_install_torchmcubes_shim` (marching cubes bằng scikit-image). |
| `part_segmenter.py` | `detect_lego_semantic_regions(image_paths: Sequence[str], views: Sequence[str] \| None = None) -> List[Dict]` | Wrapper gọi `_detect_lego_semantic_regions_impl`, sau đó `external_recognizer.refine_hints` nếu bật Brickognize. Có `_multiscale_region_detections`, `_infer_effective_view_role` (sửa nhãn góc sai), `_detect_front_back_detail_regions`. |
| `visual_matcher.py` | `match_lego_part_instances(image_paths, views=None, foreground_fn=None, view_norm_fn=None) -> List[Dict]`; `build_or_load_ldraw_reference_index(dino_model_id="facebook/dinov2-small") -> (ids, categories, embeddings)`; `get_part_prior_weight(part_id: str) -> float` | Device `mps` → `cuda` → `cpu` (`_select_device`). Model chỉ nạp từ cache cục bộ trừ khi `ALLOW_REMOTE_VISION_MODELS=true`. |
| `part_reference_pool.py` | `select_pool_parts(ldraw_root, max_parts=None)`, `categorize_name(name)`, `pool_signature(model_id, pool_ids)`, `build_pool_embeddings(...)` | Pool = tối đa `PART_POOL_MAX` (800) part liên quan xe, loại pattern/sticker/minifig; cộng top-300 part từ prior Rebrickable → ~911 part, 7.288 embedding. |
| `hint_schema.py` | `validate_hint(h) -> List[str]`, `validate_hints(hints) -> List[str]` | Xem mục 5 |
| `stage_cache.py` | `is_enabled()`, `cache_dir()`, `mesh_key(...)`, `hints_key(...)`, `get_mesh/put_mesh`, `get_hints/put_hints`, `clear()` | Khoá gồm byte ảnh, views, env liên quan, hash mã nguồn module, chữ ký index |
| `rebrickable_client.py` | `load_api_key()`, `RebrickableClient` (`get_all`, ...), lỗi `RebrickableAuthError`, `RebrickableRateLimited` | Key từ env hoặc `.env`, không bao giờ log |
| `part_id_map.py` | `bricklink_to_ldraw(id)`, `rebrickable_to_ldraw(id)`, `ldraw_to_rebrickable(id)`, `update_from_parts`, `save_map` | Fallback identity khi `parts/<id>.dat` tồn tại |
| `brickognize_client.py` | `predict_parts(images, top_k=5, predict_color=True, timeout=15, retries=2, deadline=None)`, `predict_one(...)`, `predict_sets_debug(...)` | Rate limit toàn cục, cache theo sha256 ảnh, lỗi trả `None` |
| `external_recognizer.py` | `refine_hints(hints, image_paths, views, foreground_fn, view_norm_fn, stats=None) -> List[Dict]`, `enabled()`, `crop_region`, `fuse`, `is_plausible` | Lỗi bất kỳ → trả hint gốc |

### engine
| File | Hàm public chính | Ghi chú |
|---|---|---|
| `ldraw_exporter.py` | `glb_to_ldr(glb_path: str, resolution: int = 24, allow_plates=True, semantic_hints=None, enable_special_parts=True, target_width_studs=None) -> dict` (SHARED_CONTRACT); `export_bricks_to_ldr`, `build_bom`, `format_ldr_line` | Trả `{ldr_content, bom, stats}` |
| `voxelizer.py` | `voxelize_mesh(mesh_path, resolution=24, fill_interior=True, ..., target_width_studs=None) -> VoxelizationResult`; `map_rgb_to_lego_color`, `ciede2000_distance`, `rgb_to_lab` | Width snap khi mesh dài (Z ≥ 1,6·X, cao ≤ 0,6·Z): 8 stud nếu `resolution ≥ 20`, ngược lại 6. Gộp biến thể sáng/tối, rỗng lõi, đối xứng hai bên. |
| `part_fitter.py` | `fit_specialized_parts(voxel_grid, semantic_hints=None, allow_plates=True, catalog=None) -> FitResult` | Thứ tự: bánh+lốp → vòm → kính lái → khoét cockpit → `assemble_from_hints` → inverted slope → slope → wedge plate → round → tile mặt trên |
| `hint_assembler.py` | `assemble_from_hints(grid, consumed, semantic_hints, catalog) -> (placements, stats)`, `hint_assembly_enabled()` | Hint uncertain được thử qua top-K `candidates`; phải khớp footprint, màu (≥ 80% một màu) và lớp vỏ |
| `greedy_mesher.py` | `greedy_merge_voxels(voxel_grid, allow_plates=True, initial_consumed=None) -> List[BrickPlacement]` | Brick tới 2×8, plate-only 4×6, 2×10, 4×4 |
| `ldraw_catalog.py` | `get_default_catalog() -> LDrawCatalog`, `parse_ldraw_part_triangles`, `render_triangles_to_image`, `compute_part_ldraw_origin`; `WheelAssemblySpec` | `DEFAULT_LDRAW_DIR = frontend/public/ldraw`. Cặp bánh: 50951+50944, 11209+11208, 58090+55981, 6581+6582 |

### frontend
- `page.tsx` gọi `${NEXT_PUBLIC_API_URL ?? "http://localhost:8000"}/api/convert`.
- `LdrViewer.tsx` nạp part từ `/ldraw/` (tức `frontend/public/ldraw/`), vật liệu từ `/ldraw/LDConfig.ldr`; xoay mô hình 180° quanh X theo SHARED_CONTRACT.
- Ghi chú trong `frontend/AGENTS.md`: Next.js 16 có thay đổi API, đọc `node_modules/next/dist/docs/` trước khi sửa code frontend.

## 5. Hint schema

Định nghĩa duy nhất: [`ai-pipeline/hint_schema.py`](./ai-pipeline/hint_schema.py). Producer: `detect_lego_semantic_regions`, `external_recognizer.refine_hints`. Consumer: `engine.hint_assembler`, `engine.part_fitter`.

| Khoá | Bắt buộc | Kiểu | Ý nghĩa |
|---|---|---|---|
| `category` | có | str | Nhóm vùng (wheel, windscreen, slope, taillight...) |
| `view` | có | str | Góc ảnh đã chuẩn hoá |
| `u_center`, `v_center`, `u_span`, `v_span` | có | số trong [0, 1] | Vị trí/kích thước vùng, chuẩn hoá theo bbox foreground |
| `confidence` | có | số | Độ tin |
| `matched_part_id` | không | str hoặc None | Part LDraw (None khi uncertain) |
| `candidates` | không | list `{part_id, score}` | Top-K ứng viên |
| `uncertain` | không | bool | Top-1 dưới ngưỡng điểm/margin |
| `lego_color_id` | không | int hoặc None | Màu LDraw |
| `visual_similarity`, `area_ratio`, `avg_luma` | không | số | Chỉ số phụ |
| `raw_category`, `region_id`, `source` | không | str / int / str | `source`: `sam_dinov2`, `dinov2`, `brickognize`, `fused` |

Test hợp đồng: `ai-pipeline/test_hint_contract.py`.

## 6. Cache và vị trí dữ liệu

| Vị trí | Nội dung | Kích thước đo trên máy này |
|---|---|---|
| `~/.cache/brick-reverse-ai/ldraw_dinov2_pool_*.npz`, `ldraw_dinov2_index_*.npz`, `part_pool_selection_*.json` | Index embedding DINOv2 của pool part (theo chữ ký model + pool). Dựng lần đầu 134-171 s. | 55 MB (cả thư mục) |
| `~/.cache/brick-reverse-ai/rebrickable/` | `speed_champions_part_prior.json`, `part_id_map.json`, `http/` (cache response) | 25 MB |
| `~/.cache/brick-reverse-ai/brickognize/` | Response Brickognize theo sha256 crop | 160 KB |
| `~/.cache/brick-reverse-ai/stage_cache/` | GLB + hints (khi `BRICK_STAGE_CACHE=1`; đổi bằng `BRICK_STAGE_CACHE_DIR`) | 456 KB |
| `~/.rembg/models/` (hoặc `$U2NET_HOME`) | Model rembg. Chỉ cần `u2netp` (4,4 MB); `bria-rmbg` 977 MB nếu chọn | 1,2 GB (có cả model cũ) |
| `~/.cache/huggingface/hub/` | TripoSR (`model.ckpt` 1,6 GB), CLIPSeg (575 MB), SlimSAM (107 MB), DINOv2-small (84 MB), config dino-vitb16 | 2,3 GB |
| `frontend/public/ldraw/` | Thư viện LDraw complete (25.235 `.dat` trong `parts/`, `LDConfig.ldr` ở gốc) | 617 MB |
| `debug_runs/` | Artifact mỗi request; giữ 7 ngày, tối đa 50 run (dọn lúc khởi động) | 59 MB |
| `tests/fixtures/` | 3 bộ ảnh + GLB cố định cho test và eval | 5,6 MB |
| `eval_out/latest.json` | Kết quả `eval_run.py` gần nhất | nhỏ |

Lưu ý: `.gitignore` bỏ qua `*.glb`, nhưng có ngoại lệ `!tests/fixtures/**/*.glb` nên GLB trong `tests/fixtures/` vẫn được commit.

## 7. Biến môi trường

"Khởi động" = đọc khi preload/nạp model hoặc model đã cache trong process, đổi giá trị cần restart. "Request" = đọc mỗi lần gọi.

### Chung, backend, debug
| Biến | Mặc định | Tác dụng | Đọc lúc | Module |
|---|---|---|---|---|
| `MOCK_MODE` | `false` | Sinh khối 3D giả, bỏ preload và segmentation | Request (preload: khởi động) | backend/main.py, mesh_generator.py |
| `MOCK_SHAPE` | `extrude` | Hình mock: `extrude`, `image`, `cube`, `sphere` | Request | mesh_generator.py |
| `ENABLE_DEBUG_DUMP` | `true` | Lưu artifact vào `DEBUG_DIR` | Request | backend/main.py |
| `DEBUG_DIR` | `./debug_runs` (tương đối với gốc dự án) | Thư mục debug | Khởi động + request | backend/main.py |
| `DEBUG_RETENTION_DAYS` | `7` | Xoá run cũ hơn N ngày | Khởi động | backend/main.py |
| `DEBUG_MAX_RUNS` | `50` | Số run tối đa giữ lại | Khởi động | backend/main.py |
| `BRICK_PRELOAD_WARMUP` | `false` | Chạy 1 lượt suy luận giả lúc preload | Khởi động | backend/main.py |

### Dựng 3D (mesh_generator.py)
| Biến | Mặc định | Tác dụng | Đọc lúc |
|---|---|---|---|
| `AI_3D_PROVIDER` | `auto` | `local`, `tripo3d`, `replicate`, `huggingface`; `auto` chọn theo tiền tố `AI_3D_API_KEY` (`r8_` → replicate, `hf_` hoặc có `HF_SPACE` → huggingface, còn lại tripo3d) | Request (preload TripoSR chỉ khi `local` lúc khởi động) |
| `AI_3D_API_KEY` | trống | Key Tripo3D/Replicate (bắt buộc cho 2 provider này) | Request |
| `AI_3D_MODEL` | `trellis` | Replicate: `trellis` hoặc `instantmesh` | Request |
| `AI_3D_POLL_INTERVAL` | `3` | Giây giữa các lần poll provider cloud | Request |
| `AI_3D_TIMEOUT_SECONDS` | `300` | Timeout provider cloud | Request |
| `TRIPO_BASE_URL` | `https://openapi.tripo3d.ai/v3` | Endpoint Tripo3D | Request |
| `TRIPO_MODEL_VERSION` | `v3.1-20260211` | Phiên bản model Tripo3D | Request |
| `REPLICATE_BASE_URL` | `https://api.replicate.com/v1` | Endpoint Replicate | Request |
| `REPLICATE_MODEL_VERSION` | trống | Ghi đè version Replicate | Request |
| `HF_SPACE` | `tencent/Hunyuan3D-2mv` (có fallback) | HF Space dùng cho provider huggingface | Request |
| `HF_TOKEN` | trống | Token HF tăng quota ZeroGPU | Request |
| `LOCAL_3D_MODEL` | `stabilityai/TripoSR` | Repo HF của TripoSR | Khởi động |
| `LOCAL_3D_DEVICE` | tự chọn `mps` → `cuda` → `cpu` | Chỉ ghi đè device TripoSR (`cpu`, `cuda`, `mps`); giá trị sai hoặc backend không có thì cảnh báo và tự chọn | Khởi động |
| `LOCAL_3D_MC_RESOLUTION` | `256` | Độ phân giải marching cubes (thấp hơn = nhanh, ít RAM) | Request |
| `LOCAL_3D_CHUNK_SIZE` | `8192` | Chunk renderer TripoSR | Khởi động (khoá cache model) |
| `LOCAL_3D_REMOVE_BG` | `true` | Tách nền bằng rembg | Khởi động |
| `BRICK_REMBG_MODEL` | `u2netp` | Model rembg (`u2netp`, `u2net`, `silueta`, `bria-rmbg`) | Khởi động |

### Nhận diện part (part_segmenter.py, visual_matcher.py, part_reference_pool.py)
| Biến | Mặc định | Tác dụng | Đọc lúc |
|---|---|---|---|
| `ENABLE_2D_PART_TAGGING` | `true` | Tắt toàn bộ segmentation khi `false` | Request |
| `ENABLE_VISUAL_PART_MATCHER` | `true` | Tắt SAM + DINOv2 | Request |
| `BRICK_MULTISCALE_REGIONS` | `true` | Vùng SAM đa tỉ lệ | Request |
| `BRICK_MAX_REGIONS_PER_VIEW` | `60` | Số vùng tối đa mỗi ảnh | Request |
| `BRICK_SAM_GRID` | `14x8` | Lưới điểm prompt SAM | Request |
| `BRICK_SPLIT_AREA_RATIO` | `0.08` | Ngưỡng tách vùng lớn | Request |
| `BRICK_REGION_WORK_SIZE` | `384` | Kích thước ảnh làm việc (px) | Request |
| `BRICK_REGION_TIME_BUDGET_S` | `6.0` | Ngân sách thời gian mỗi ảnh | Request |
| `DINOV2_MODEL` / `DINOV2_MODEL_ID` | `facebook/dinov2-small` | Model DINOv2 (`DINOV2_MODEL` ưu tiên; preload chỉ đọc `DINOV2_MODEL_ID`) | Khởi động |
| `SAM_MODEL_ID` | `Zigeng/SlimSAM-uniform-50` | Model SAM | Khởi động |
| `CLIPSEG_MODEL_ID` | `CIDAS/clipseg-rd64-refined` | Model CLIPSeg | Khởi động |
| `CLIPSEG_DEVICE` | tự chọn `mps` → `cuda` → `cpu` | Ép device CLIPSeg | Khởi động |
| `ALLOW_REMOTE_VISION_MODELS` | `false` | Cho phép tải DINOv2/SlimSAM từ HF nếu chưa có trong cache | Khởi động |
| `ALLOW_REMOTE_CLIPSEG` | `false` | Cho phép tải CLIPSeg từ HF | Khởi động |
| `PART_POOL_PRIOR` | `1` | `0` tắt mở rộng pool bằng prior và trọng số prior | Request (re-rank); pool của index dựng lúc khởi động |
| `PART_POOL_MAX` | `800` | Số part tối đa từ thư viện | Khởi động (index) |
| `RECOG_PRIOR_WEIGHT` | `0.07` | Trọng số prior tối đa (re-rank nhân 0,2) | Request |
| `RECOG_UNCERTAIN_SCORE` | `0.55` | Ngưỡng điểm uncertain | Request |
| `RECOG_UNCERTAIN_MARGIN` | `0.01` | Ngưỡng margin top-1/top-2 | Request |
| `RECOG_TOP_K` | `5` | Số candidates | Request |

### Dịch vụ ngoài
| Biến | Mặc định | Tác dụng | Đọc lúc | Module |
|---|---|---|---|---|
| `REBRICKABLE_API_KEY` | trống | Key Rebrickable, chỉ cần cho `scripts/build_rebrickable_cache.py` | Khi chạy script | rebrickable_client.py |
| `BRICK_USE_BRICKOGNIZE` | `false` | Gửi crop vùng tới Brickognize | Request | part_segmenter.py, external_recognizer.py |
| `BRICK_BRICKOGNIZE_MAX_CROPS` | `40` | Số crop tối đa | Request | external_recognizer.py |
| `BRICK_BRICKOGNIZE_TIME_BUDGET_S` | `20` | Ngân sách thời gian | Request | external_recognizer.py |
| `BRICKOGNIZE_WEIGHT` | `0.6` | Trọng số điểm Brickognize khi gộp | Request | external_recognizer.py |
| `BRICKOGNIZE_ACCEPT_SCORE` | `0.6` | Ngưỡng chấp nhận | Request | external_recognizer.py |
| `BRICKOGNIZE_ACCEPT_MARGIN` | `0.05` | Margin chấp nhận | Request | external_recognizer.py |
| `BRICKOGNIZE_MAX_RPS` | `3` | Giới hạn request/giây | Request | brickognize_client.py |
| `BRICKOGNIZE_BASE_URL` | `https://api.brickognize.com` | Endpoint | Request | brickognize_client.py |

### Engine và stage cache
| Biến | Mặc định | Tác dụng | Đọc lúc | Module |
|---|---|---|---|---|
| `BRICK_DISABLE_WIDTH_SNAP` | tắt | Tắt snap bề ngang | Request | engine/voxelizer.py |
| `BRICK_TARGET_WIDTH_STUDS` | tự động (8 nếu resolution ≥ 20, ngược lại 6) | Bề ngang mục tiêu | Request | engine/voxelizer.py |
| `BRICK_DISABLE_HINT_ASSEMBLY` | tắt | Tắt `hint_assembler` | Request | engine/hint_assembler.py |
| `BRICK_HINT_MIN_CONF` | `0.6` | Confidence tối thiểu của hint | Request | engine/hint_assembler.py |
| `BRICK_STAGE_CACHE` | tắt | Bật cache GLB + hints | Request | stage_cache.py |
| `BRICK_STAGE_CACHE_DIR` | `~/.cache/brick-reverse-ai/stage_cache` | Thư mục cache | Request | stage_cache.py |

### Frontend và thư viện bên thứ ba
| Biến | Mặc định | Tác dụng |
|---|---|---|
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | URL backend (nhúng lúc build/dev) |
| `HF_HOME`, `HF_HUB_OFFLINE` | `~/.cache/huggingface`, tắt | Thư mục cache và chế độ offline của huggingface_hub |
| `U2NET_HOME` | `~/.rembg` (rembg 2.0.88; bản cũ dùng `~/.u2net`) | Thư mục model rembg |

## 8. Test và công cụ

| Mục đích | Lệnh (macOS) | Kết quả đo 2026-12-04 |
|---|---|---|
| Nhanh, bỏ test `slow` | `.venv/bin/pytest -q -m "not slow" -n 3` | 175 passed, 2 skipped, 41 s |
| Gia tăng | `.venv/bin/pytest -q --testmon` | ~1 s khi không đổi code (theo DEV_WORKFLOW) |
| Đầy đủ | `.venv/bin/pytest -q` | 186 passed, 2 skipped, 80 s |

- Marker trong `pytest.ini`: `slow` (nạp model thật hoặc > ~3 s), `realdata` (cần fixture thật). Gán bằng danh sách tên trong `conftest.py`, cần cập nhật khi thêm test chậm.
- `--testmon` không chạy cùng `-m`. Không dùng `-n auto` trên máy RAM thấp.
- Eval pipeline thật (cần model, `MOCK_MODE=false`):
  - `.venv/bin/python scripts/eval_run.py` (cold + warm, so với `scripts/eval_baseline.json`)
  - `--no-cold`, `--engine-only` (dùng stage cache, ~7 s), `--refresh`, `--config K=V ...`, `--config-set NAME:K=V,K=V`, `--case NAME`, `--strict` (exit 1 khi xấu đi), `--update-baseline`
  - Kết quả: `eval_out/latest.json`. Eval luôn đặt `ENABLE_DEBUG_DUMP=false`.
- Baseline hiện tại (`default/yellow_car`, res 24): 38 part id, 247 part, plate nhỏ 44,1%, 180 hint, 57,2% uncertain, 0 chồng chéo, 6 bánh, 0 va chạm xi-lanh bánh, kích thước 8 × 17 plate × 24.
- `scripts/render_ldr.py OUT.png a.ldr [--inputs ảnh...]`: ảnh so sánh dạng hộp. `scripts/brick_analysis.py`: kiểm tra chồng chéo.

## 9. Dịch vụ ngoài

| Dịch vụ | Dùng khi | Ghi chú |
|---|---|---|
| Rebrickable API | Chạy 1 lần `scripts/build_rebrickable_cache.py` | Cần `REBRICKABLE_API_KEY`. Client giữ ≤ 1 req/s, tôn trọng `Retry-After`, dừng sau 3 lần 429. Lần dựng đã làm: 101 request (1 themes, 1 sets, 99 set parts). Kết quả cache trên đĩa, pipeline lúc chạy không gọi Rebrickable. |
| Brickognize | `BRICK_USE_BRICKOGNIZE=true` (mặc định tắt) | Gửi crop vùng 256 px nền trắng (không gửi ảnh gốc, không gửi key) tới dịch vụ bên thứ ba. Chỉ bật khi chủ ảnh đồng ý. Endpoint ghi là legacy, điều khoản chưa đọc. Thêm ~16-18 s ở lần chạy đầu (40 request), có cache. Đo trên 1 mẫu: 0/16 kết quả trùng top-5 DINOv2. |
| Hugging Face Hub | Lần đầu nạp model | TripoSR tự tải qua `hf_hub_download`. DINOv2, SlimSAM, CLIPSeg chỉ tải khi bật `ALLOW_REMOTE_VISION_MODELS` / `ALLOW_REMOTE_CLIPSEG` (xem SETUP.md). |
| rembg (GitHub release) | Lần đầu tạo session rembg | Tải `u2netp.onnx` (4,4 MB) |
| Tripo3D / Replicate / HF Space | `AI_3D_PROVIDER` cloud | Gửi ảnh input lên dịch vụ ngoài |

## 10. Chỉ số hiện tại và hạn chế

Từ `scripts/eval_baseline.json` và các báo cáo trong `.agents/tasks/` (dev-tooling, part-recognition-r3r5, width-wheels-warmup), mẫu xe vàng 3 ảnh:

| Chỉ số | Giá trị | Mục tiêu đã đặt |
|---|---|---|
| Part id khác nhau | 38 | ≥ 45 (chưa đạt) |
| Tỉ lệ plate nhỏ 3023/3024/3623 | 44,1% | ≤ 40% (chưa đạt) |
| Tổng part | 247 | |
| Kích thước | 8 stud × 17 plate × 24 stud | x ≤ 9 (đạt) |
| Hint / uncertain | 180 / 57% | |
| Latency cold / warm | ~27 s / ~11 s (máy rảnh) | |

Vấn đề còn mở:
- Mô hình ra 6 bánh trên 3 trục, ảnh chỉ có 2 trục (4 bánh).
- `hint_assembler` chỉ đặt được 28/102 hint đủ điều kiện (74 bị loại ở kiểm tra footprint/màu); mesher lấp ~190/257 part bằng plate nhỏ. Nút thắt là hình học/độ phân giải voxel, không phải bộ nhận diện.
- Chỉ hỗ trợ part stud-up, xoay bội số 90° quanh Y (theo SHARED_CONTRACT), nên không biểu diễn được SNOT.
- Part ngoài pool ~911 part không bao giờ được nhận diện. Đổi pool phải dựng lại index 134-171 s.
- 2 test skip (`engine/test_engine.py`: `test_real_debug_glb_75f1ef80_zero_overlap_and_4of4_arches`, `test_real_debug_glb_7a424759_zero_overlap_4of4_arches_and_reduced_parts`) vì GLB gốc trong `debug_runs/` đã bị retention xoá. Cần chạy lại ảnh Murcielago để tạo fixture.
- TripoSR dựng mesh từ ảnh chính; mesh mượt và phình, chi tiết nhỏ (đèn, lưới, cánh gió) chỉ thô. Kết quả TripoSR và segmentation không tất định giữa các lần chạy.
- Khe vòm-lốp vật lý 2-3,5 LDU (đường kính lốp không chia hết 8 LDU), đã được người dùng chấp nhận.
- Eval mới có 1 ca (`yellow_car`); kiểm tra chồng chéo là xấp xỉ theo ô voxel.
