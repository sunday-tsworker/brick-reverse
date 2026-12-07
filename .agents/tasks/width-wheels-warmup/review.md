# Review: width snap, wheel/arch fit, cold-start changes (iteration 2)

Bộ test chạy lại đạt 134/134, và code khớp contract ở các điểm kiểm tra tĩnh. Các tiêu chí số của yêu cầu chưa được chứng minh bằng đo đạc cho cấu hình hiện tại (rembg u2netp, warm-up tắt mặc định). Số liệu cold/warm, chất lượng LDR và PNG kiểm chứng đều lấy từ iteration 1, chạy với bria-rmbg.

Watch for: (1) cold first request ~10-20 s chưa được đo (**confirmed**, report tự nhận); (2) chất lượng LDR với u2netp chưa được kiểm tra (**confirmed**); (3) tiêu chí "arch gap 0" bị đổi thành "gap 0 trên lưới plate", còn khe vật lý 2-3.5 LDU (**confirmed**).

**Verdict**: NEEDS_CHANGES

## High-level view

Width snap chạy trong `glb_to_ldr` với tham số tùy chọn `target_width_studs` ở cuối chữ ký, nên tương thích ngược. Lần chạy hẹp trên `debug_runs/20261204_093028_779dbacd/02_intermediate.glb` cho dims x=8, y_plates=24, z=24, 353 brick, Green(2)=0 (đạt tiêu chí x<=9, y<=25, Green 0).

Warm-up nằm trong luồng preload, chỉ chạy khi `BRICK_PRELOAD_WARMUP=1` và `AI_3D_PROVIDER=local`. `_PRELOAD_DONE.set()` nằm trong `finally`, lỗi chỉ được log, và `MOCK_MODE` không khởi động luồng preload. Điều này khớp yêu cầu (d) và (e).

Nguyên nhân cold-start được xác định là rembg mặc định bria-rmbg (khoảng 15,8 s/ảnh). Giải pháp là chuyển sang u2netp (0,21 s/ảnh, IoU >= 0,96 so với bria). Giải pháp này chưa được kiểm chứng end to end.

<details>
<summary>Issues (4)</summary>

1. **Cold latency chưa đo (MEDIUM, confirmed)**: chạy `/tmp/brick_verify/api_run.py 2` với cấu hình hiện tại và ghi lại thời gian cold/warm trên ảnh mới, không dùng `_FOREGROUND_CACHE`.
2. **Chất lượng LDR với u2netp chưa xác minh (MEDIUM, confirmed)**: chạy lại pipeline thật với u2netp, rồi đo dims, tỉ lệ Green(2), số brick, bộ bánh và vòm. Render lại PNG vì `/tmp/brick_verify/final2/*.png` tạo lúc 09:31, trước các thay đổi của iteration 2.
3. **Tiêu chí arch gap bị nới (MEDIUM, confirmed)**: yêu cầu là gap 0, report giờ chấp nhận khe 2-3.5 LDU do hình học part. Cần xác nhận chấp nhận, hoặc bổ sung bù dọc. Chạy `glb_to_ldr` hẹp không truyền semantic hints thì không có bánh/vòm trong BOM, nên tôi không tự đo được gap.
4. **Default u2netp cần tải model (LOW, likely)**: u2netp tải về `~/.rembg/models` ở lần dùng đầu. Môi trường offline sẽ lỗi ở request đầu. Cân nhắc tải sẵn trong preload.

</details>

<details>
<summary>Details</summary>

## Bằng chứng cold-start đã lỗi thời

Report ghi rõ không chạy lại pipeline thật. Các con số 110,1 s cold, 14,3 s warm, 45 s preload và PNG kiểm chứng đều thuộc cấu hình cũ (bria-rmbg, warm-up bật). Con số warm 14,3 s còn dựa vào `_FOREGROUND_CACHE`. Tiêu chí "cold gần warm (~10-20 s)" chưa được đo ở cấu hình hiện tại. Thiếu bằng chứng thì từ chối.

## Chất lượng đầu ra sau khi đổi mask

IoU của mask u2netp so với bria là 0,967-0,989, nên mask khác nhau ở phần viền. Mask ảnh hưởng đến voxel hóa, tức là tới kích thước, màu và vị trí bánh. Điều kiện "LDR không tệ đi" chưa được đo lại.

## Gap của vòm

Vòm đặt đúng trên hàng plate trên cùng của lốp (không chồng lấn), nhưng khe vật lý 2-3.5 LDU còn lại do đường kính lốp không chia hết cho 8 LDU. Đây là đánh đổi có chủ đích, nhưng trái với tiêu chí số "gap 0".

## Tests

Chạy lại bộ test được yêu cầu: 134 passed, 49 warnings (64 s). Report nói chỉ 77 test được chạy lại trong iteration 2, nhưng tổng 134 là đúng. Chưa có test nào cover việc chọn model rembg ngoài mock.

</details>

<details>
<summary>File map</summary>

engine/voxelizer.py, engine/ldraw_exporter.py (width snap, `target_width_studs`); engine/part_fitter.py (bánh/vòm); backend/main.py (preload/warm-up); ai-pipeline/mesh_generator.py (`BRICK_REMBG_MODEL`, u2netp); các file test tương ứng.

</details>
