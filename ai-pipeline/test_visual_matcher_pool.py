"""Tests for the decoupled recognition pool and the uncertainty mechanism (no model downloads)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import part_reference_pool as pool  # noqa: E402
import visual_matcher  # noqa: E402


def test_categorize_name_covers_car_categories_and_excludes_noise():
    assert pool.categorize_name("Windscreen  2 x  4 x  2") == "windscreen"
    assert pool.categorize_name("Car Mudguard  4 x  2.5 x  2") == "mudguard"
    assert pool.categorize_name("Slope Brick 45  2 x  1 Inverted") == "inverted_slope"
    assert pool.categorize_name("Slope Brick Curved  2 x  1") == "curved_slope"
    assert pool.categorize_name("Tyre 14/50 x 17") == "wheel"
    assert pool.categorize_name("Plate  1 x  2") == "plate"
    assert pool.categorize_name("Minifig Torso") is None
    assert pool._EXCLUDE_NAME.search("Brick 1 x 2 with Pattern")
    assert pool._EXCLUDE_NAME.search("Sticker Sheet")


def test_select_pool_parts_is_deterministic_and_wider_than_catalog(tmp_path, monkeypatch):
    monkeypatch.setattr(pool, "CACHE_DIR", tmp_path)
    root = tmp_path / "ldraw"
    (root / "parts").mkdir(parents=True)
    names = {
        "3001": "Brick  2 x  4",
        "3024": "Plate  1 x  1",
        "3039": "Slope Brick 45  2 x  2",
        "3023": "~Moved to 3023b",
        "3069bp01": "Tile  1 x  2 with Pattern",
        "4176": "Windscreen  2 x  6 x  2",
        "x1": "Minifig Head",
    }
    for pid, name in names.items():
        (root / "parts" / f"{pid}.dat").write_text(f"0 {name}\n", encoding='utf-8')
    a = pool.select_pool_parts(root, max_parts=14)
    b = pool.select_pool_parts(root, max_parts=14)
    assert a == b
    ids = {pid for pid, _, _ in a}
    assert ids == {"3001", "3024", "3039", "4176"}


def test_render_colored_varies_with_color_and_view():
    tri = np.array([[[0, 0, 0], [40, 0, 0], [0, 40, 0]], [[0, 0, 0], [0, 40, 0], [0, 0, 40]]], dtype=np.float64)
    a = np.asarray(pool.render_colored(tri, 0, 15, "yellow", size=64))
    b = np.asarray(pool.render_colored(tri, 0, 15, "black", size=64))
    c = np.asarray(pool.render_colored(tri, 90, 15, "yellow", size=64))
    assert a.shape == (64, 64, 3)
    assert not np.array_equal(a, b) and not np.array_equal(a, c)
    assert len(pool.RENDER_VIEWS) >= 6


def test_collapse_by_part_and_candidates_uncertainty(monkeypatch):
    pids = ["a", "a", "b", "b", "c"]
    cats = ["brick", "brick", "slope", "slope", "tile"]
    sims = np.array([[0.2, 0.6, 0.58, 0.1, 0.3]], dtype=np.float32)
    pooled, part_ids, part_cats = visual_matcher._collapse_by_part(sims, pids, cats)
    assert part_ids == ["a", "b", "c"] and part_cats == ["brick", "slope", "tile"]
    assert np.allclose(pooled[0], [0.6, 0.58, 0.3])

    monkeypatch.delenv("RECOG_UNCERTAIN_SCORE", raising=False)
    monkeypatch.delenv("RECOG_UNCERTAIN_MARGIN", raising=False)
    cands, unc = visual_matcher._candidates_and_uncertainty(pooled[0], part_ids, 0.6, "a")
    assert cands[0] == {"part_id": "a", "score": 0.6} and len(cands) <= 5
    assert unc is False  # margin 0.02 >= 0.01 and score 0.6 >= 0.55
    monkeypatch.setenv("RECOG_UNCERTAIN_MARGIN", "0.05")
    assert visual_matcher._candidates_and_uncertainty(pooled[0], part_ids, 0.6, "a")[1] is True
    monkeypatch.setenv("RECOG_UNCERTAIN_MARGIN", "0.0")
    monkeypatch.setenv("RECOG_UNCERTAIN_SCORE", "0.9")
    assert visual_matcher._candidates_and_uncertainty(pooled[0], part_ids, 0.6, "a")[1] is True


def test_dino_model_env_override(monkeypatch):
    monkeypatch.delenv("DINOV2_MODEL", raising=False)
    monkeypatch.delenv("DINOV2_MODEL_ID", raising=False)
    assert visual_matcher._resolve_dino_id() == "facebook/dinov2-small"
    monkeypatch.setenv("DINOV2_MODEL", "facebook/dinov2-base")
    assert visual_matcher._resolve_dino_id() == "facebook/dinov2-base"


def test_per_request_matching_is_matrix_product_fast():
    rng = np.random.default_rng(0)
    refs = rng.normal(size=(6200, 384)).astype(np.float32)
    refs /= np.linalg.norm(refs, axis=1, keepdims=True)
    q = refs[:30] + 0.01
    pids = [str(i // 8) for i in range(6200)]
    cats = ["brick"] * 6200
    t = time.time()
    pooled, part_ids, part_cats = visual_matcher._collapse_by_part(q @ refs.T, pids, cats)
    assert time.time() - t < 0.5
    assert pooled.shape == (30, 775)
