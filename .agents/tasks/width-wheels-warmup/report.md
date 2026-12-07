# Report (iteration 3, final): width snap + wheel/arch fit + rembg u2netp
Not a git repo, nothing committed. Machine load average was about 6 during all runs (other agents), so absolute times are inflated and noisy.

## Commands run and results
1. `.venv/bin/pytest -q engine/test_engine.py engine/test_width_snap.py engine/test_wheel_fit.py ai-pipeline/test_mesh_generator.py ai-pipeline/test_part_segmenter_speed.py backend/test_backend.py backend/test_warmup.py` -> **134 passed**, 49 warnings, 62.9 s. No test was weakened.
2. `.venv/bin/python /tmp/brick_verify/api_run.py 2` (real pipeline via FastAPI TestClient, MOCK_MODE=false, AI_3D_PROVIDER=local, views `["right","front","back"]`, 3 images from /tmp/brick_verify/inputs, resolution 24; config = u2netp, warm-up off). Log: /tmp/brick_verify/api_run3.log.
3. `.venv/bin/python /tmp/brick_verify/api_run_fresh.py 3` (same, but each request changes pixel (0,0) of every image, so `_FOREGROUND_CACHE` cannot hit). Log: /tmp/brick_verify/api_run4.log. Artifacts in /tmp/brick_verify/api3_{cold,warm1,warm2}. (A first attempt of this command ended with no output; the rerun gave the numbers below.)
4. `python /tmp/brick_verify/m.py api_cold api3_cold api3_warm2` for BOM statistics.
5. `python /tmp/brick_verify/render_pil.py api3_cold final3/cold` -> /tmp/brick_verify/final3/cold_ldr_views.png and cold_glb_views.png.

## Latency (real, current config)
Preload (TripoSR + rembg u2netp session, then DINOv2, SlimSAM, LDraw index, CLIPSeg): 10.1 s + 0.3 + 0.3 + 1.2 + 0.9 (run 2), 15.9 s + 0.5 + 0.5 + 2.2 + 1.2 (run 3). The preload runs in a background thread, so the first request waits for it. That wait is included in the cold wall time.

| Run | request | wall | ai_step | segment_step | voxel_step |
|---|---|---|---|---|---|
| api_run.py, cold (fresh process, first request) | 1 | **22.3 s** | 5.5 s | 8.3 s | 1.2 s |
| api_run.py, warm (same images, cache hits) | 2 | 8.0 s | 4.7 s | 6.8 s | 1.2 s |
| fresh-pixel run, cold | 1 | 57.3 s | 24.2 s | 35.0 s | 1.8 s |
| fresh-pixel run, warm, new images | 2 | 20.2 s | 16.3 s | 18.6 s | 1.4 s |
| fresh-pixel run, warm, new images | 3 | 8.1 s | 4.7 s | 6.6 s | 1.4 s |

Reading: with u2netp, cold is 22 s in the cleaner run versus 110 s with bria-rmbg before. Warm with new images is about 8 s. The 57 s cold run and the 20 s second request were taken while the machine was heavily loaded (segment_step alone was 35 s and 18.6 s); I did not repeat them.
**Target "cold close to warm, ~10-20 s": partly met.** Cold 22.3 s vs warm 8.0 s in the clean run. It is not within 20 s, and one noisy run gave 57 s. Not re-benchmarked, as instructed.

## LDR quality with u2netp (real pipeline output)
| | api_cold (run 2) | api3_cold | api3_warm2 |
|---|---|---|---|
| dims_studs | x=8, y_plates=25, z=24 | x=8, y=25, z=24 | x=8, y=25, z=24 |
| total bricks | 313 | 330 | 319 |
| 1x1/1x2/1x3 plates share | 41.9% | 43.9% | 44.8% |
| Green(2) share | **0.0%** | **0.0%** | **0.0%** |
| wheels | 11209 x4 + 11208 x4 | same | same |
| arches | 3659 x4 | same | same |

Colour shares (api3_cold): Lime(27) 61%, Black(0) 25%, 72 9%, 288 4%, 71 1%.
Criteria: x <= 9 met (8). y <= ~25 met (25, at the limit). Green(2) = 0 met. Only 50951/50944 and 11209/11208 are allowed for small cars; here 11209+11208 was chosen, with no 58090 or 6581.
Counts differ between runs because TripoSR output and segmentation are not deterministic.

## What I saw in the PNGs
Photos (inputs_sheet.png, listed first in the viewer): a lime sports car with a black rear wing, black hood vents, black wheels and a black front splitter. The LDR views (final3/cold_ldr_views.png) show a narrow, long body in lime with black/grey patches at the front and rear ends. In the side view there are two big lime blocks where the wheels and arches are and a few dark-green patches (colour 288) along the sides. The top view shows the grey/black wing area at one end and a narrow lime body. It reads as a car-like shape at 8 studs wide, but the detail from the photos (wing shape, vents) is only coarsely captured, and the side view has a few small holes. I only looked at the box-style LDR render, not an LDraw part-accurate render. I did not view the GLB render (final3/cold_glb_views.png).

## Arch gap (user decision)
The user approved this: the arch gap is **0 on the plate grid**, and a physical gap of 2-3.5 LDU remains because tyre diameters (38 and 52.5 LDU) are not multiples of the 8 LDU plate. I did not change `part_fitter.py`, did not add vertical compensation. In the real output the 11209 tyres are centred at y=-26.25 and the 3659 arches at y=-80; I did not measure the physical gap in this run, the 3.5 LDU figure comes from the earlier analysis of 11209.

## u2netp preload (LOW finding)
`_get_local_triposr_pipeline` (called by the "TripoSR + rembg" preload step) already creates `rembg.new_session("u2netp")`, which downloads the model to ~/.rembg/models if missing. So the model is already fetched at preload, not at the first request. `_preload_step` catches failures, so an offline start logs a warning and does not crash the preload. I added no code for this. Not tested offline; ~/.rembg/models already contains u2netp here, so the download path was not exercised in this run.

## Unmet or caveats
- Cold 22.3 s (clean run) vs target ~10-20 s; noisy run 57 s.
- Offline behaviour of the u2netp download was not tested.
- Physical arch gap 2-3.5 LDU remains (approved by the user).
- Only the box-style LDR render was viewed.
