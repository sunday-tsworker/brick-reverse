# Orientation fix, Lime/Green shade merge, and overlapped segmentation with background model preload

The change makes the three-view lime sports car convert into a low, long-on-Z model (24 plates tall instead of 68), removes the spurious Green(2)/Dark Green parts, and cuts the cold request from 140.5 s to 75.3 s (warm 8.9 to 9.4 s). It does this by picking a better primary image for TripoSR, widening the dark-shade merge in `_consolidate_shading_variants`, raising the side-view aspect threshold in `part_segmenter` to 1.8, preloading models in a background thread, and running segmentation concurrently with mesh generation. I re-ran the 4 test files (116 passed) and recomputed stats, colour shares and GLB extents from the files in `debug_runs`; all of them match the report. A MOCK_MODE request with sockets blocked and HF offline returns 200 and loads no model modules.

Watch for: (1) the first request after server start still takes about 75 s and the report's explanation of why is wrong, the unexplained cost is the first inference, which preload does not warm (confirmed, LOW); (2) overlapping segmentation with TripoSR on MPS gives no measurable gain over the isolated stage times (likely, LOW); (3) output is still 14 studs wide against roughly 7 in the photos (confirmed, out of declared scope).

**Verdict**: APPROVED

## High-level view

The quality gain comes mostly from input handling, not from the voxelizer. `image_to_glb` now switches the TripoSR input to the side-ish image (index 2), so the mesh comes out long on Z and 0.40 as tall as it is long, where it was 1.14 before. The voxelizer change is a narrow heuristic: a small, darker, duller shade is folded into a Lime body that holds at least half the shell, with the hue gate widened and the Lime share counted across already-merged variants. Black and dark-grey shares dropped from 30.4% and 20.8% to 19.2% and 10.1%, and Green(2) is gone.

The speed gain has two sources. Segmentation fell from about 28 s inside the old voxel step to 4.6 s warm. The remaining cold cost is a fixed first-inference penalty of roughly 47 s that preload does not remove. Overlapping segmentation with mesh generation is correct and tested but yields about nothing net on this machine.

Thread safety is adequate for one request at a time. Preload is gated by an event with a 900 s timeout, segmentation is serialized by a lock, and the model caches are only unguarded where two requests overlap. SHARED_CONTRACT is intact: API shape, LDraw -Y up, 20 LDU stud, 8 LDU plate, Y-only 90-degree rotations (checked on every line of the new LDR), and the `image_to_glb` / `glb_to_ldr` signatures.

<details>
<summary>Issues (8)</summary>

1. **Cold first request still ~75 s, report misattributes it** (LOW, confirmed) — `ai_step` 58.7 s occurs after the preload wait, so it is not "waiting for preload and loading TripoSR". Add a dummy TripoSR forward in preload, or correct the report text.
2. **No net gain from overlapping segmentation and TripoSR on MPS** (LOW, likely) — warm total 8.9-9.4 s against 9.3 s for the isolated stage sum; each stage slows 20-35% under contention. Keep it, but do not cite it as a speed win without an A/B run.
3. **`_FOREGROUND_CACHE` is an unlocked dict with FIFO eviction** (LOW, possible) — two concurrent `/api/convert` requests can race on `pop(next(iter(...)))`. Add a small lock, or confirm single-request use.
4. **TripoSR inference is not serialized across requests** (LOW, likely) — only segmentation holds `_SEGMENTATION_LOCK`; two requests can run two TripoSR passes plus two segmentation threads on MPS. Not exercised by any test; decide whether to serialize `image_to_glb` when `provider == local`.
5. **Preload wait times out into a double-load window** (LOW, possible) — after 900 s `_wait_for_model_preload` proceeds while the preload thread may still be loading the unguarded `_CLIPSEG_CACHE` / `_LOCAL_TRIPOSR_CACHE`. Unlikely in practice; note it or fail the request instead of continuing.
6. **`dh <= 50` in `_is_dark_shade_of_dominant` applies to every hue** (LOW, possible) — only the effective-count change is gated to hue 100..140. A real dark accent within 50 degrees of a >=50% body colour is now absorbed. Add a negative test for a non-Lime body with a dark neighbouring-hue accent.
7. **Model is 14 studs wide against about 7 in the photos** (LOW, confirmed) — acknowledged by the report as Q5 and outside this iteration. Track it as the next quality item.
8. **Side-view threshold margin is about 6%** (LOW, possible) — the real side photo measures 1.92 against the 1.8 cut, so a slightly cropped side photo would be classed `oblique`/`top`. Check more side photos, or add a tolerance.

</details>

<details>
<summary>Details</summary>

## Primary-image switch and the 68 to 24 plate drop

The old run fed TripoSR the image at index 1, which is an overhead view from the nose labelled `front`. The new run logs `Primary image changed from index 1 to 2 based on silhouette roles`, and the GLB extents go from (0.84, 0.96, 0.57) to (0.55, 0.39, 0.96) in xyz, so Z is now the longest axis and height is 0.40 of the long axis. The LDR agrees: X span 260 LDU, Y 192 LDU (24 plates), Z 460 LDU, with `stats` of x14 / y24 / z24. The report's own prose line "LDR: X=15 ... Z=25.5 stud" disagrees with its stats row of 14 and 24; the files give 14 and 24 (min-max centre span plus one brick), so the prose is just the wrong measure.

The report's finding that the brief had the image roles reversed (01 is the side photo, 02 is the overhead nose view) is consistent with `metadata.json` and with the real-input test. Because the correct primary image is chosen by silhouette role rather than by label, this does not depend on the user labelling views correctly.

`_SIDE_VIEW_MIN_ASPECT` moved from 1.55 to 1.8 to fix two real regressions (synthetic 160x100 bodies were being classed as side views and suppressed front/back detail hints). Margin is thin: the real side photo in run 163018 measures 1.92 against the 1.8 cut (about 6%), so a slightly cropped side photo would be treated as `oblique`/`top` (possible, not demonstrated; run 150030 photos at 2.23-3.84 are safe).

## Colour consolidation for the Lime body

For the lime car, the body is split across Lime 27 and a shaded 326, so the raw share of 27 was 35%, under the 0.50 gate. `effective_counts` adds already-merged voxels back to the primary, but only when the primary hue is in 100..140. The report documents why the gate is there: applying it to all hues changed the yellow baseline from 351 to 357 bricks and broke `test_real_debug_glb_7a424759`. That is a sound reason, but it also means the fix is tuned to one hue band. The `dh <= 50` widening is not gated the same way (Issues 6), so its blast radius is larger than the effective-count change. Two tests were added (Dark Green into dominant Lime, and a split Lime body absorbing both greens), and an existing test keeps a green accent on a non-Lime body. There is no test for a dark accent of a hue between 40 and 50 degrees from a non-Lime dominant body.

Result on the real input: Lime 27 rises from 40.8% to 69.7%, black falls from 30.4% to 19.2%, dark grey from 20.8% to 10.1%, Green(2) and Dark Green are 0.

## Background preload and concurrent segmentation

`lifespan` starts a daemon thread that loads TripoSR + rembg (only when `AI_3D_PROVIDER=local`), DINOv2, SlimSAM, the DINOv2 LDraw index and CLIPSeg. Every request calls `_wait_for_model_preload()` before any model use, so the first request never races the loader. MOCK_MODE skips preload entirely, and my run with sockets blocked and `HF_HUB_OFFLINE=1` returned 200 with `transformers`, `tsr`, `part_segmenter` and `visual_matcher` all unloaded.

Within a request, segmentation runs on a single-worker executor while the request thread runs TripoSR. Both use MPS (CLIPSeg defaults to `mps`, `_select_local_device` picks `mps`). Six real runs completed without errors, so there is no sign of the MPS crashes that multi-threaded use can cause, but no test exercises real models concurrently. If TripoSR fails, `shutdown(wait=False, cancel_futures=True)` cannot stop a running segmentation task, so it keeps holding the segmentation lock and MPS after the 500 is returned, and the next request's segmentation waits behind it. The effect is latency only, since hints are optional.

Cross-request exposure (Issues 3, 4, 5): `_FOREGROUND_CACHE` and the two model caches have no locks, and `image_to_glb` itself is not serialized. For two overlapping uploads the likeliest failure is a rare `KeyError`/`RuntimeError` from the foreground cache eviction, surfaced as a `MeshGenerationError` 500, because the `_extract_view_foreground_rgba` call sits inside the broad `try`.

## Timing claims against the recorded data

Cold: `ai_step` 58.70 + `voxel_step` 2.08 = 60.8 s, and `total` is 75.31 s. The 14.5 s gap is the preload wait, which happens inside the pipeline timer but outside `ai_step`; it matches the logged preload steps (11.5 + 0.5 + 0.5 + 1.2 + 0.9 = 14.6 s). The report instead says the gap is segmentation that was not hidden and that `ai_step` includes the preload wait and the TripoSR load. Both statements are contradicted by the code order and by the logged numbers. Because TripoSR was already loaded by preload, the 58.7 s that remains is first-inference cost (MPS kernel build, first rembg run), which the stage script also shows (64.4 s cold against 2.7 s warm). A warm-up forward in preload would move that cost off the first user request.

Warm: `ai_step` 3.3 + `voxel_step` 3.1 + the part of segmentation that is not hidden (6.3 - 3.3 = 3.0) accounts for the 9.4 s total. Isolated stage times (`image_to_glb` 2.74, segmentation 4.59, `glb_to_ldr` 1.96) sum to 9.3 s, so overlap saves nothing here: segmentation grows from 4.6 to 6.3 s and mesh generation from 2.7 to 3.3 s under contention (Issues 2).

All numeric criteria hold: 24 plates (<= ~25), long axis on Z, Green(2) at 0 with black and grey reduced, 75.3 s cold (< 140.5 s), 116 passed (>= 77 plus new).

## Output against the input photos

The input photos show a lime car about 7 studs wide with a rear wing, two hood vents and four black wheels. The new LDR has the right proportions in length and height, the wing at one end, grey nose accents, and 4 each of parts 55981, 58090 and 61409, which are the wheel set. The width is 14 studs, about twice the photo, so the model looks like a slab from above. The report names this (Q5) and excludes it.

## Test coverage

Covered: preload gating and failure tolerance, segmentation concurrency (with a fake `image_to_glb`), hint forwarding, the view-role classifier, and two new voxelizer cases.

Not tested: concurrent real-model use of MPS, two overlapping `/api/convert` requests, preload timeout path, a first-inference warm-up, and a non-Lime body with a dark neighbour-hue accent.

## Report evidence and side notes

`.env` contains a commented-out Hugging Face token (`hf_...`); the report already flags it and it is not part of this change, but it should be revoked if the file was ever shared. The three-run API check also added six directories under `debug_runs/`, which the retention cleanup will handle.

</details>

<details>
<summary>File map</summary>

- `ai-pipeline/mesh_generator.py`: primary-view selection, foreground cache, local TripoSR path
- `ai-pipeline/part_segmenter.py`: single image encode for CLIPSeg, silhouette view classifier, `_SIDE_VIEW_MIN_ASPECT = 1.8`
- `backend/main.py`: preload thread and event, segmentation executor and lock, split latency keys
- `engine/voxelizer.py`: dark-shade merge widening and effective-count rule
- `engine/test_engine.py`: two new Lime/Green merge tests
- `ai-pipeline/test_mesh_generator.py`, `ai-pipeline/test_part_segmenter_speed.py`, `backend/test_backend.py`: coverage for the above

No git repo, so there is no diff; read the files directly.

</details>
