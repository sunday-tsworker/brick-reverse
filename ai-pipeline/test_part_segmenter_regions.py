"""Tests for multi-granularity region helpers (no model downloads)."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import part_segmenter as ps  # noqa: E402


def _rect(y0, y1, x0, x1, shape=(100, 100)):
    m = np.zeros(shape, dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


def test_dedupe_masks_removes_high_iou_keeps_best_score():
    a, b = _rect(10, 50, 10, 50), _rect(11, 50, 10, 50)
    c = _rect(60, 90, 60, 90)
    out = ps._dedupe_masks([(a, 0.8), (b, 0.9), (c, 0.7)])
    assert len(out) == 2
    assert out[0][1] == 0.9


def test_drop_enclosing_parents_keeps_children_only_when_covered():
    parent = _rect(0, 60, 0, 60)
    kids = [(_rect(0, 30, 0, 60), 0.8), (_rect(30, 60, 0, 40), 0.8)]
    out = ps._drop_enclosing_parents([(parent, 0.9)] + kids)
    assert len(out) == 2
    # one tiny child (<60% coverage) must not erase the parent
    out2 = ps._drop_enclosing_parents([(parent, 0.9), (_rect(0, 5, 0, 5), 0.8)])
    assert len(out2) == 2


def test_merge_slivers_joins_touching_fragment_and_drops_isolated():
    base = _rect(10, 40, 10, 40)
    touching = _rect(10, 12, 41, 43)
    far = _rect(80, 82, 80, 82)
    out = ps._merge_slivers([(base, 0.8)], [touching, far])
    assert out[0][0][11, 42]
    assert not out[0][0][81, 81]


def test_split_large_regions_splits_big_mask_and_leaves_small():
    big = _rect(0, 60, 0, 60)  # 3600 of fg_area 5000 -> above 8%
    small = _rect(70, 80, 70, 80)

    def prompt_fn(points):
        return [(_rect(0, 30, 0, 60), 0.9), (_rect(30, 60, 0, 60), 0.85)]

    out = ps._split_large_regions([(big, 0.9), (small, 0.9)], 5000, 20, prompt_fn, 0.08)
    areas = sorted(int(m.sum()) for m, _ in out)
    assert areas == [100, 1800, 1800]


def test_split_keeps_parent_when_no_valid_children():
    big = _rect(0, 60, 0, 60)
    out = ps._split_large_regions([(big, 0.9)], 5000, 20, lambda pts: [(_rect(0, 59, 0, 59), 0.9)], 0.08)
    assert len(out) == 1 and int(out[0][0].sum()) == 3600


def test_residual_components_separates_tiny():
    fg = _rect(0, 50, 0, 50)
    covered = _rect(0, 50, 0, 40)
    covered[0:2, 45:47] = False  # leaves a 2x2 piece inside residual strip, still connected
    big, tiny = ps._residual_components(covered, fg, min_area=30)
    assert len(big) == 1 and tiny == []
    big, tiny = ps._residual_components(_rect(0, 50, 0, 49), fg, min_area=100)
    assert big == [] and len(tiny) == 1


def test_env_helpers(monkeypatch):
    monkeypatch.setenv("BRICK_MAX_REGIONS_PER_VIEW", "17")
    assert ps._env_int("BRICK_MAX_REGIONS_PER_VIEW", 60) == 17
    monkeypatch.setenv("BRICK_SAM_GRID", "9x5")
    assert ps._grid_shape() == (9, 5)
    monkeypatch.setenv("BRICK_SAM_GRID", "bad")
    assert ps._grid_shape() == (14, 8)


def test_assign_region_ids_keeps_existing():
    dets = [{"source": "x"}, {"source": "y", "region_id": 9}, {"category": "wheel"}]
    out = ps._assign_region_ids(dets)
    assert out[0]["region_id"] == 0 and out[1]["region_id"] == 9
    assert "region_id" not in out[2]
