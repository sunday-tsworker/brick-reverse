# Báo cáo điều tra run `20261203_163018_e7115ec5` (chất lượng + tốc độ)

> Phạm vi: chỉ đọc. Không sửa file nào trong repo, không commit, không khởi động server.
>
> **Giới hạn quan trọng của lần điều tra này:** trong phiên này công cụ shell (`execute_bash`) không chạy được. Mọi lệnh, kể cả `echo`, đều trả về exit code -1 và không có output. Vì vậy tôi **không render được PNG và không đo được thời gian từng stage**. Các kết luận dưới đây dựa trên: xem trực tiếp 3 ảnh input, đọc từng dòng `03_output.ldr`, đọc `metadata.json` của hai run, và đọc code. Tôi đã viết sẵn hai script ở `/tmp/brick_investigation/` (mục 4) để bạn tự chạy, lấy ảnh so sánh và số đo thật.

---

## 1. Tóm tắt

**Chất lượng: kém hơn baseline rất nhiều.** Output là một khối hộp rỗng cao **68 plate (~27 stud)**, dài ~23 stud, rộng 16 stud, gồm 976 part. Xe Speed Champions thật chỉ cao khoảng 12–15 plate (tính cả bánh) và rộng 6–8 stud. Mô hình ra cao hơn chính chiều dài của nó, nên không còn nhận ra là ô tô.

Nguyên nhân gốc nằm ở **giai đoạn mesh (TripoSR + định hướng)**, không nằm ở bước lắp part:
1. **Nhãn view bị gán sai** khi upload: `views = ["right","front","back"]`, nhưng thực tế:
   - `01_input_01.png`: nhìn từ trên cao phía mũi xe (gần như top/front), bị gán là `right`.
   - `01_input_02.png`: **nhìn ngang hông** (mũi xe quay sang phải ảnh), bị gán là `front`.
   - `01_input_03.png`: góc 3/4 phía sau, nhìn từ trên cao, gán là `back` (gần đúng).
2. `_select_mock_view_indices` chọn ảnh có nhãn `front` làm ảnh chính cho TripoSR, tức là **ảnh nhìn ngang hông**. Vì vậy chiều dài xe nằm trên trục **X** (metadata: `x=24, z=16`). Toàn bộ code phía sau lại giả định mũi/đuôi xe nằm trên trục **Z**: `_canonicalize_mesh_front_back`, các mapping UV trong `_apply_multiview_projection_to_mesh`, và `_carve_open_cockpit_from_side`. Hệ quả là chiếu màu và khoét cockpit bị sai trục.
3. `align_mesh_canonical` chỉ sửa độ nghiêng trong khoảng `2°..55°`. Hàm này không kiểm tra tỷ lệ cao/dài, cũng không xoay để trục dài nhất thành Z. `voxelize_mesh` lấy `stud_size = max(ex, ez)/resolution` và không ràng buộc chiều cao, nên mọi sai số chiều cao của mesh đi thẳng vào LDR.

**Tốc độ:** tổng **140,5 s** (`ai_step` 110,2 s, `voxel_step` 30,3 s), so với baseline 109,7 s (92,9 s và 16,8 s). Theo code, phần nặng nhất nhiều khả năng là TripoSR: marching cubes `256³` (16,7 triệu điểm truy vấn triplane, chunk 8192, tức khoảng 2.048 lượt gọi decoder trên MPS), marching cubes chạy bằng `skimage` trên CPU, và mesh có hàng trăm nghìn mặt rồi bị subdivide tiếp trong voxelizer. Lưu ý thêm: `voxel_step` **đã bao gồm cả** bước segmentation (CLIPSeg + SlimSAM + DINOv2). `voxel_step` tăng gấp đôi so với baseline vì grid cao gấp 3,6 lần (68 so với 19 plate). Các con số "ước tính" dưới đây chưa được đo; cần chạy `time_stages.py` để xác nhận.

**Ưu tiên sửa:**
- (1) Chuẩn hóa hướng mesh: trục dài nhất thành Z, và kiểm tra tỷ lệ cao/dài bằng silhouette ảnh hông.
- (2) Tự nhận diện view thay vì tin nhãn người dùng, và bỏ ảnh top/3-4 khỏi chiếu màu.
- (3) Snap tỷ lệ theo LEGO: rộng 6/8 stud, chiều cao lấy từ aspect của ảnh hông.
- (4) Về tốc độ: `LOCAL_3D_MC_RESOLUTION=128` và `LOCAL_3D_CHUNK_SIZE=65536` (chỉ đổi env), preload model khi startup, chạy segmentation song song với TripoSR, decimate mesh trước khi voxel hóa.

---

## 2. Chất lượng: so sánh input và output

### 2.1 Ảnh input (đã xem từng ảnh)
| File | Nhãn khai báo | Góc thực tế | Nội dung chính |
|---|---|---|---|
| `01_input_01.png` (600×450) | `right` | Nhìn từ trên cao phía mũi (top-front) | Thân Lime, nắp capo dốc, 2 tile đen trên nóc, cánh gió đen, cản trước đen có lưới, 2 mảng xám đậm ở góc mũi |
| `01_input_02.png` | `front` | **Ngang hông phải** (mũi bên phải ảnh) | Xe dài khoảng 2 lần chiều cao, mâm đen, vòm bánh, sọc đen chéo ở hông, cánh gió đen cao phía đuôi, khe gió đen trên nắp máy |
| `01_input_03.png` | `back` | 3/4 sau, từ trên cao | Cánh gió đen, đèn hậu đỏ dạng dải mảnh, 2 ống xả đen tròn, khe gió nắp máy |

Mô hình thật là một xe Lime kiểu Lamborghini, rộng khoảng 6–8 stud, dài khoảng 16–18 stud, cao khoảng 4 brick cộng cánh gió. Kính lái là phần **đen đục**, không phải kính trong.

### 2.2 Output `03_output.ldr` (phân tích từ tọa độ)
- **Kích thước:** X khoảng −230..+230 LDU (~23 stud, đây là trục chiều dài), Z ±150 (16 stud), Y từ 0 đến −536 LDU (**67–68 plate**). Khớp với `metadata.stats.dimensions_studs = {x:24, y_plates:68, z:16}`.
- **Hình khối:** hai vách hông thẳng đứng ở `z=±150`, chạy liên tục từ `y≈-72` đến `y≈-500` (ví dụ các dòng `3008/3009/3622/3004` ở `z=±150` trên mọi layer). Đây là một hộp rỗng dày 1 stud, không có đường mui, kính lái hay nắp capo dốc. Đầu `x=-190..-230` phình ra khi lên cao, đầu `x=+130..+230` co lại. Khối trông như một hình hộp nghiêng/kéo dài theo chiều đứng.
- **Bánh xe:** 4× `6581` (Tyre 20/40×33) + `6582` ở `y=-61`, `x=-140` và `x=+100`. Đây là lốp cỡ lớn, không phải lốp Speed Champions (`11209/11208` hay `50951/50944`). Part fitter chọn lốp lớn vì model quá cao.
- **Vòm bánh:** 4× `3659` ở `y=-152`, tức **cao hơn tâm bánh 11 plate** và lơ lửng tách khỏi bánh. Màu cũng không đồng nhất: 2 vòm màu 2 (Green) và 2 vòm màu 27 (Lime).
- **Đèn hậu:** 22× `4073` đỏ (màu 4) cùng `3024/3622/3623` đỏ tại `x=-190..-210`, rải từ `y=-152` đến `y=-288` (~17 plate chiều cao). Ảnh thật chỉ có một dải đèn mảnh. Đây là hệ quả của mesh bị kéo cao.
- **Khe gió nắp máy:** 20× `2412b` cùng 12× `61409` (màu 72 Dark Bluish Gray / 0 Black) nằm ở các layer `y=-488..-536`, tức đỉnh tháp. Chi tiết nhận diện đúng nhưng đặt sai vị trí.
- **Kính lái:** **không có** windscreen (`4176/3823/62360/2437` không xuất hiện). Baseline có 1× `4176`. Ở xe này phần kính là đen đục, nên thiếu Trans-Black không hẳn là lỗi. Lỗi thật là không có mảng đen nghiêng của kính/nóc ở đúng vị trí.
- **Đối xứng:** đối xứng gần như tuyệt đối theo Z (mọi part ở `z=+v` đều có cặp ở `z=-v`), do `_symmetrize_bilateral_grid`. Vì chiều dài xe nằm trên X, trục đối xứng này vẫn đúng (trái/phải xe). Không thấy chồng chéo hiển nhiên giữa các part. Vòm bánh lơ lửng như đã nêu.

### 2.3 Màu sắc
| Màu LDraw | Ý nghĩa | Số part | Nhận xét |
|---|---|---|---|
| 27 Lime | Thân xe | ~415 | Đúng màu chủ đạo |
| 0 Black | Viền, cản, cánh gió | ~330 | Quá nhiều. Ảnh thật chỉ có đen ở sườn dưới, sọc hông, cánh gió và kính |
| 72 Dark Bluish Gray | Mảng xám ở mũi | ~150 | Quá nhiều. Ảnh chỉ có 2 mảng nhỏ ở góc mũi; xám còn lan lên các tầng cao |
| 2 Green | **Màu sai** | ~45 | Bóng tối trên Lime bị map sang Green (CIEDE2000). `_consolidate_shading_variants` không gộp được |
| 4 Red | Đèn hậu | ~30 | Có ở đúng đầu xe nhưng bị kéo cao quá mức |
| 71 | Mâm | 4 | Mâm ảnh thật màu đen, output là xám |

Đen và xám tràn ra có hai nguyên nhân. Thứ nhất, ảnh top-front (nhãn `right`) và ảnh hông (nhãn `front`) được chiếu lên **sai mặt phẳng** trong `_apply_multiview_projection_to_mesh`: mapping `front` dùng `(x, y)`, còn `left/right` dùng `(z, y)`, trong khi trục dài thật là X. Thứ hai, bóng đổ của TripoSR lên vách hông.

### 2.4 BOM
| Chỉ số | Run mới `163018` | Baseline `150030` |
|---|---|---|
| Tổng part | **976** | 381 |
| Kích thước (x / y_plates / z) | 24 / **68** / 16 | 13 / 19 / 24 |
| Plate 1×1 `3024` | 186 | 76 |
| Plate 1×2 `3023` | 178 | 83 |
| Plate 1×3 `3623` | 63 | 54 |
| **Tỷ lệ 1×1/1×2/1×3** | **427 / 976 = 43,8%** | 213 / 381 = 55,9% |
| Brick 1×N `3005/3004/3622/3010/3009/3008` | ~260 | ~13 |
| Part chuyên dụng (tile, slope, curved, inverted, wedge, grille, arch, round, wheel) | ~232 (~24%) | ~110 (~29%) |
| Windscreen | 0 | 1 (`4176`) |
| Lốp/mâm | `6581/6582` (lốp lớn, sai cỡ) | `11209/11208` (đúng cỡ xe nhỏ) |
| Số màu | 6 (có Green sai) | 5 |

Tỷ lệ plate nhỏ giảm, nhưng không phải vì chất lượng tốt hơn. Vách hông thẳng đứng cao nên greedy mesher ghép được nhiều brick `1×N`. Tổng số part tăng 2,6 lần, chủ yếu vì "tháp" cao.

### 2.5 So với baseline
**Run mới kém hơn rõ rệt.** Baseline (xe vàng, ảnh `front/left/back` gán đúng) có tỷ lệ hợp lý về chiều cao (19 plate). Nhược điểm của baseline là rộng 13 stud thay vì khoảng 8, đúng như handoff đã ghi. Lưu ý: hai run dùng hai mẫu xe khác nhau, nên phép so sánh là về hành vi pipeline, không phải cùng một input. Run mới cho thấy pipeline **rất nhạy với ảnh nào được chọn làm ảnh chính và với nhãn view**. Đây là điểm yếu mới lộ ra, chưa có trong checklist của `PROJECT_HANDOFF.md`.

### 2.6 Lỗi bắt nguồn từ đâu
Lỗi bắt nguồn ở **giai đoạn mesh**. Căn cứ:
- Grid voxel cao 68 plate chỉ xảy ra khi `ey / max(ex, ez) ≈ 1,13` (68 × 0,4 / 24, theo `engine/voxelizer.py:voxelize_mesh`, dòng ~736–745). Voxelizer không tự kéo cao mesh.
- Ảnh hông có tỷ lệ cao/dài khoảng 0,5. Mesh lại có tỷ lệ khoảng 1,1, sai khoảng 2,3 lần.

Có hai giả thuyết cần render GLB để phân biệt:
- (a) TripoSR dựng từ ảnh hông chụp hơi cao bị "ảo giác" chiều sâu/chiều cao.
- (b) `align_mesh_canonical` chọn nhầm một mặt hull nghiêng (<55°) làm mặt đáy rồi xoay cả xe.

Hình dạng LDR (đầu `-X` phình ra khi lên cao, đầu `+X` co vào) gợi ý giả thuyết (b) một phần. Lệnh xác minh: `render_compare.py` in ra `ratio y/max(x,z)` của GLB và vẽ 3 view.

Phần voxel/part-fitting chỉ khuếch đại lỗi: chọn lốp `6581` vì model cao, vòm bánh đặt theo dark band ở `y=-152`, và đèn đỏ kéo dài theo vách.

---

## 3. Tốc độ

### 3.1 Số liệu có sẵn (`metadata.json`)
| Run | ai_step | voxel_step (có cả segmentation) | total |
|---|---|---|---|
| `150030` baseline | 92,9 s | 16,8 s | 109,7 s |
| `163018` mới | **110,2 s** | **30,3 s** | **140,5 s** |

`backend/main.py:_run_conversion_pipeline` đặt `voxel_start` **trước** `_detect_semantic_hints_safely(...)`. Vì vậy `voxel_step` = segmentation + `glb_to_ldr`, và metadata không tách riêng được hai phần này.

### 3.2 Điểm nóng trong code (chưa đo, cần chạy script để xác nhận)
1. **TripoSR extract mesh** (`ai-pipeline/mesh_generator.py:_generate_via_local`, `LOCAL_TRIPOSR_DEFAULT_MC_RESOLUTION = 256`, `LOCAL_TRIPOSR_DEFAULT_CHUNK_SIZE = 8192`; `.env` không override):
   - `tsr/system.py:extract_mesh` truy vấn triplane trên `256³ = 16,7M` điểm, chia chunk 8192, tức khoảng 2.048 lượt gọi decoder trên MPS. Lưới `grid_vertices` (~200 MB) được copy `.to(device)` ở mỗi request.
   - Marching cubes chạy qua shim `_install_torchmcubes_shim` → `skimage.measure.marching_cubes` **trên CPU** với volume `256³`.
   - Sau đó lại truy vấn màu cho toàn bộ đỉnh, mesh có thể vài trăm nghìn mặt.
   - Voxelizer chỉ dùng grid 24 stud × khoảng 20–70 plate, nên độ phân giải 256 thừa khoảng 4–8 lần.
2. **Cache model:** TripoSR + rembg được cache trong `_LOCAL_TRIPOSR_CACHE` (key `(model_id, device, chunk_size)`). SlimSAM/DINOv2 cache trong `_MODEL_CACHE`, CLIPSeg trong `_CLIPSEG_CACHE`, index DINOv2 trong `_INDEX_CACHE` và file `~/.cache/brick-reverse-ai/ldraw_dinov2_index_<hash>.npz`. Module được giữ trong `sys.modules` (`backend/main.py:_load_image_to_glb`, `_detect_semantic_hints_safely`).
   - Hệ quả: **chỉ request đầu tiên** sau khi khởi động uvicorn phải trả chi phí load model (TripoSR khoảng 1,6 GB + 3 model vision). Nếu chạy `uvicorn --reload` hoặc restart server giữa các lần thử, mỗi request đều là cold start.
   - Hiện **không có preload** trong `lifespan()`.
3. **rembg chạy lặp:** ảnh chính được tách nền một lần cho TripoSR, rồi lại một lần nữa trong `_extract_view_foreground_rgba`, tổng cộng N+1 lần u2net trên CPU. `part_segmenter` dùng foreground riêng (`_compute_tight_foreground_bbox`).
4. **Segmentation chạy tuần tự sau TripoSR**, dù chỉ phụ thuộc vào ảnh input.
   - CLIPSeg (`part_segmenter.py:_load_clipseg_pipeline`) **không được `.to(mps)`**, nên chạy trên CPU. Mỗi ảnh còn bị nhân bản theo số prompt (`images=[img] * len(flat_prompts)`, 4 prompt × 3 ảnh = 12 lượt encode ảnh).
   - SlimSAM chạy 1 embedding/ảnh với 28 điểm prompt; DINOv2 chạy trên các crop.
5. **Voxelizer** (`engine/voxelizer.py:voxelize_mesh`): `trimesh.remesh.subdivide_to_size(max_edge=0.25, max_iter=12)` chạy trên mesh TripoSR rất dày, sau đó `cKDTree` trên ≥40k mẫu màu. Chi phí tỷ lệ với số mặt và kích thước grid. Run mới cao 68 plate nên grid lớn gấp khoảng 2,5 lần baseline, và voxel_step tăng tương ứng từ 16,8 lên 30,3 s.

---

## 4. Script để tái hiện (đã ghi sẵn, chưa chạy được)
- `/tmp/brick_investigation/render_compare.py`: parse `03_output.ldr` (box xấp xỉ theo kích thước part, màu lấy từ `LDConfig.ldr`), vẽ 4 view front/side/top/back, và scatter `02_intermediate.glb` theo vertex color ra 3 view. Script cũng in extent, tỷ lệ plate nhỏ và phân bố màu.
  ```bash
  cd /Users/do_thanh_son/Downloads/unbrick/brick-reverse-ai
  .venv/bin/python /tmp/brick_investigation/render_compare.py debug_runs/20261203_163018_e7115ec5
  .venv/bin/python /tmp/brick_investigation/render_compare.py debug_runs/20261203_150030_23c18e39
  ```
  Ảnh sẽ được ghi ra:
  - `/tmp/brick_investigation/20261203_163018_e7115ec5_ldr_views.png`
  - `/tmp/brick_investigation/20261203_163018_e7115ec5_glb_views.png`
  - `/tmp/brick_investigation/20261203_150030_23c18e39_ldr_views.png`
  - `/tmp/brick_investigation/20261203_150030_23c18e39_glb_views.png`

  Hiện các file này **chưa tồn tại** vì shell không chạy được.
- `/tmp/brick_investigation/time_stages.py`: gọi riêng `image_to_glb`, `detect_lego_semantic_regions` và `glb_to_ldr` hai lần (cold/warm). Script hook thời gian quanh `_get_local_triposr_pipeline`, `align_mesh_canonical` và `_apply_multiview_projection_to_mesh`. Đặt `PROFILE=1` để có cProfile, đặt `LOCAL_3D_MC_RESOLUTION=128 LOCAL_3D_CHUNK_SIZE=65536` để so sánh. Mọi output ghi vào `/tmp/brick_investigation/`.
  ```bash
  .venv/bin/python /tmp/brick_investigation/time_stages.py
  LOCAL_3D_MC_RESOLUTION=128 LOCAL_3D_CHUNK_SIZE=65536 .venv/bin/python /tmp/brick_investigation/time_stages.py
  ```

---

## 5. Giải pháp đề xuất (theo thứ tự ưu tiên)

### A. Chất lượng

| # | Vấn đề / nguyên nhân gốc | Sửa ở đâu | Tác động dự kiến | Công sức | Rủi ro |
|---|---|---|---|---|---|
| **Q1** (quick win) | Trục dài của xe phụ thuộc ảnh chính, nên có lúc nằm trên X, có lúc trên Z. Code phía sau giả định Z | `mesh_generator.py:_generate_via_local`, ngay sau `align_mesh_canonical`. Thêm bước xoay 90° quanh Y khi `ex > ez` (cho xe) | Chiếu màu, khoét cockpit và đặt kính lái/vòm đúng trục ở mọi cách chọn ảnh | Thấp (~20 dòng + test) | Thấp. Cần test với mô hình không phải xe (nhà, mech): chỉ áp dụng khi `max/min` theo phương ngang > 1,3 |
| **Q2** (quick win) | Mesh cao bất thường (`ey/max(ex,ez)` khoảng 1,1 so với khoảng 0,5 trong ảnh). `align_mesh_canonical` không kiểm tra tỷ lệ | `align_mesh_canonical`, hoặc hàm mới `_fit_mesh_to_side_silhouette`: thử 6 hướng (±90° quanh X/Z), chọn hướng có IoU silhouette cao nhất so với ảnh hông/trước (đã có `_compute_projected_silhouette_iou`). Sau đó scale Y theo aspect bbox alpha của ảnh hông | Loại bỏ lỗi "tháp 68 plate". Chiều cao về đúng khoảng 12–15 plate | Trung bình | Trung bình. Phụ thuộc vào việc nhận diện đúng ảnh hông (xem Q3) |
| **Q3** (quick win) | Nhãn view sai. `_infer_multiview_role` chỉ dựa vào cue đèn đỏ/đèn trắng và tin nhãn `left/right` khi `aspect >= 1.35` | `mesh_generator.py:_infer_multiview_role` + `_select_mock_view_indices`: tính IoU silhouette của ảnh với **mọi** role và chọn role tốt nhất, thêm nhận diện `top`/3-4 (thấy nhiều mặt nóc, bbox gần vuông). `part_segmenter.py:_infer_effective_view_role` cũng cần cùng logic. Frontend `page.tsx` nên cảnh báo khi nhãn mâu thuẫn | Ảnh chính cho TripoSR được chọn đúng (front hoặc 3/4 front), không chiếu màu sai mặt | Trung bình | Thấp |
| **Q4** (quick win) | Ảnh 3/4 và top gây loang màu (đen/xám lan lên Lime, Green xuất hiện) | `_apply_multiview_projection_to_mesh`: bỏ view có role `top`/3-4 hoặc IoU < 0,65 khỏi bước chiếu màu, chỉ dùng chúng để voting màu chủ đạo. `voxelizer._consolidate_shading_variants`: gộp Green (2) vào Lime (27) khi Lime chiếm ưu thế và ΔE nhỏ | Giảm mạnh Black/DBG thừa, loại Green sai | Thấp | Thấp |
| **Q5** | Tỷ lệ rộng sai (baseline 13 stud, run mới 16 stud) | `engine/voxelizer.py:voxelize_mesh`: thêm tham số `target_width_studs` (snap 6 hoặc 8 cho xe), tính `stud_size` theo chiều rộng thay vì `max(ex, ez)/resolution`. Truyền qua `ldraw_exporter.glb_to_ldr` | Kích thước đúng chuẩn Speed Champions. Số part giảm khoảng 2–3 lần | Trung bình | Trung bình. Cần thêm UI hoặc heuristic để nhận biết vật thể là xe |
| **Q6** | Chọn lốp `6581` và vòm lơ lửng | `engine/part_fitter.py:_fit_wheels_and_tires`/`_fit_arches_over_wheels`: chọn lốp theo bề rộng model (≤8 stud thì chỉ `11209`/`50951`), đặt vòm ngay trên đỉnh lốp thay vì theo dark band | Bánh/vòm đúng kiểu Speed Champions | Thấp | Thấp, nhưng phần lớn sẽ tự hết sau Q1–Q2 |
| **Q7** (lớn) | TripoSR chỉ dùng 1 ảnh nên không thể chuẩn hình học | Đổi `AI_3D_PROVIDER` sang `huggingface` (Hunyuan3D-2mv) hoặc `tripo3d` multiview. Client đã có sẵn trong `mesh_generator.py`, chỉ cần đổi `.env` để thử | Hình học tốt hơn rõ rệt khi có front/side/back | Thấp để thử, trung bình để ổn định | Phụ thuộc mạng/quota, latency cloud dao động; cần API key |
| **Q8** (lớn) | Lắp part theo voxel nên nhiều plate nhỏ và thiếu chi tiết đặc trưng | `part_fitter.py`: lắp theo vùng (mũi/cửa/nóc/đuôi/vòm) có chấm điểm đối chiếu 2D↔3D (render lại so với ảnh) | Giảm plate nhỏ, có kính, đèn, cánh gió đúng kiểu | Cao | Cao |

### B. Tốc độ

| # | Hành động | Sửa ở đâu | Tác động dự kiến (chưa đo) | Công sức | Rủi ro |
|---|---|---|---|---|---|
| **S1** (quick win, chỉ đổi env) | Giảm `LOCAL_3D_MC_RESOLUTION` 256 → 128 | `.env` (hoặc default trong `mesh_generator.py`) | Giảm 8 lần số điểm truy vấn triplane và giảm mạnh thời gian `skimage` marching cubes. Mesh ít mặt hơn khoảng 4 lần nên voxelizer cũng nhanh hơn. Ước tính tiết kiệm vài chục giây | Rất thấp | Thấp. Grid LEGO 24 stud không cần chi tiết 256 |
| **S2** (quick win, chỉ đổi env) | `LOCAL_3D_CHUNK_SIZE` 8192 → 65536 (hoặc 131072 nếu RAM cho phép) | `.env` | Ít lượt gọi kernel MPS hơn 8–16 lần | Rất thấp | Tốn thêm RAM GPU dùng chung |
| **S3** | Preload TripoSR, rembg, SlimSAM, DINOv2, CLIPSeg và index DINOv2 trong `lifespan()` | `backend/main.py:lifespan` (gọi `_get_local_triposr_pipeline`, `_load_sam`, `_load_dinov2`, `_load_clipseg_pipeline`, `build_or_load_ldraw_reference_index`) | Loại bỏ cold start ở request đầu. Không dùng `--reload` khi test hiệu năng | Thấp | Startup chậm hơn, tốn RAM thường trực |
| **S4** | Chạy `_detect_semantic_hints_safely` song song với `image_to_glb` (ThreadPoolExecutor) | `backend/main.py:_run_conversion_pipeline` | Ẩn gần hết thời gian segmentation (vài giây đến hơn chục giây) | Thấp | Tranh chấp MPS. Nên giữ CLIPSeg trên CPU khi chạy song song |
| **S5** | Decimate mesh (ví dụ `simplify_quadric_decimation` về khoảng 30–50k mặt) trước khi voxel hóa | `mesh_generator._generate_via_local` (trước khi export) hoặc đầu `voxelizer.voxelize_mesh` | Giảm thời gian `subdivide_to_size`, convex hull, IoU và kích thước GLB | Thấp | Thấp. Cần giữ vertex color (decimate rồi resample màu) |
| **S6** | Tái dùng mask rembg của ảnh chính, cache foreground theo path | `_generate_via_local` / `_extract_view_foreground_rgba` | Bớt 1 lượt u2net trên CPU (~1–2 s) | Thấp | Thấp |
| **S7** | CLIPSeg: đưa lên `mps` và encode ảnh một lần cho mọi prompt | `part_segmenter.py:_load_clipseg_pipeline`, vòng lặp CLIPSeg | Giảm thời gian CLIPSeg vài lần | Thấp | Thấp |
| **S8** | Tách `segment_step` khỏi `voxel_step` trong `latency_ms` | `backend/main.py:_run_conversion_pipeline` | Quan sát chính xác hơn, không tự làm nhanh | Rất thấp | Phải cập nhật `backend/test_backend.py` nếu test kiểm tra key |
| **S9** (tùy chọn) | Dùng `torchmcubes`/`mcubes` bản native thay shim `skimage` | `mesh_generator._install_torchmcubes_shim` | Marching cubes nhanh hơn | Trung bình (cài đặt trên macOS) | Trung bình |

### C. Thứ tự đề xuất
1. **Ngay (không sửa code):** đặt `LOCAL_3D_MC_RESOLUTION=128` và `LOCAL_3D_CHUNK_SIZE=65536` trong `.env`. Upload lại với nhãn view đúng: `01_input_02` = `right`, `01_input_01` = `top`/`front`, `01_input_03` = `back`. Chạy `render_compare.py` và `time_stages.py` để có ảnh và số đo thật.
2. **Sprint ngắn:** Q1, Q3, Q4, Q2 (theo thứ tự đó), cùng S3, S4, S5, S8. Thêm unit test vào `ai-pipeline/test_mesh_generator.py` cho trường hợp ảnh chính là ảnh hông (trục dài X) và mesh quá cao.
3. **Tiếp theo:** Q5 (snap rộng 6/8 stud) và Q6.
4. **Dài hạn:** Q7 (multi-view 3D API) rồi Q8 (zone-level assembly).
