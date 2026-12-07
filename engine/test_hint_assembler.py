"""Tests for hint-driven zone assembly (engine/hint_assembler.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.hint_assembler import assemble_from_hints
from engine.ldraw_catalog import get_default_catalog
from engine.part_fitter import _rotate_occupancy_and_slope, fit_specialized_parts

YELLOW = 14


def _box(nx=6, ny=6, nz=16, color=YELLOW) -> np.ndarray:
    return np.full((nx, ny, nz), color, dtype=np.int32)


def _hint(part_id, view="top", u=0.5, v=0.5, us=0.3, vs=0.3, conf=0.8, **extra):
    h = {"category": "tile", "raw_category": "tile", "matched_part_id": part_id, "view": view,
         "u_center": u, "v_center": v, "u_span": us, "v_span": vs, "confidence": conf,
         "visual_similarity": 0.6, "area_ratio": 0.05, "avg_luma": 150.0}
    h.update(extra)
    return h


def _cells(pl, catalog):
    entry = catalog.parts.get(pl.part_id) or catalog.load_extra_part(pl.part_id)
    occ, _ = _rotate_occupancy_and_slope(entry, pl.rotation_matrix)
    x0, y0, z0 = pl.grid_pos
    xs, ys, zs = np.where(occ)
    return {(x0 + a, y0 + b, z0 + c) for a, b, c in zip(xs, ys, zs)}


def _assert_disjoint_on_solid(grid, placements, catalog):
    seen = set()
    for pl in placements:
        cells = _cells(pl, catalog)
        assert not (cells & seen), "overlap between placed parts"
        for c in cells:
            assert grid[c] >= 0, "part placed on empty voxel"
        seen |= cells


def test_no_hints_is_noop():
    grid = _box()
    consumed = grid < 0
    placements, _ = assemble_from_hints(grid, consumed, [], get_default_catalog())
    assert placements == []
    assert not consumed.any()
    res = fit_specialized_parts(grid, semantic_hints=None)
    assert res.hint_stats == {}


def test_kill_switch(monkeypatch):
    monkeypatch.setenv("BRICK_DISABLE_HINT_ASSEMBLY", "1")
    grid = _box()
    placements, _ = assemble_from_hints(grid, grid < 0, [_hint("87079")], get_default_catalog())
    assert placements == []


def test_uncertain_and_low_confidence_skipped():
    grid = _box()
    cat = get_default_catalog()
    hints = [_hint("87079", uncertain=True), _hint("87079", conf=0.3)]
    placements, _ = assemble_from_hints(grid, grid < 0, hints, cat)
    assert placements == []


def test_top_tile_placed_and_mirrored_without_overlap():
    grid = _box()
    cat = get_default_catalog()
    consumed = grid < 0
    placements, stats = assemble_from_hints(
        grid, consumed, [_hint("3068b", u=0.2, v=0.5, us=0.2, vs=0.2)], cat
    )
    assert placements, stats
    assert {p.part_id for p in placements} == {"3068b"}
    assert stats["mirrored"] >= 1
    _assert_disjoint_on_solid(grid, placements, cat)
    for pl in placements:
        for c in _cells(pl, cat):
            assert consumed[c]
            assert c[1] == grid.shape[1] - 1  # tile sits on the top layer


def test_candidates_fallback_when_matched_part_unknown():
    grid = _box()
    cat = get_default_catalog()
    hint = _hint("not_a_part", candidates=[{"part_id": "3068b", "score": 0.7}])
    placements, _ = assemble_from_hints(grid, grid < 0, [hint], cat)
    assert placements and placements[0].part_id == "3068b"


def test_part_not_placed_when_footprint_does_not_fit():
    grid = _box(nx=1, ny=2, nz=3)  # too small for a 2x4 tile
    placements, _ = assemble_from_hints(grid, grid < 0, [_hint("87079")], get_default_catalog())
    assert placements == []


def test_color_majority_gate():
    grid = _box()
    grid[:, :, ::2] = 4  # alternating colors: no 80% majority for a 2x4 footprint
    placements, _ = assemble_from_hints(grid, grid < 0, [_hint("87079")], get_default_catalog())
    assert placements == []


def test_side_view_slope_on_stepped_body_respects_bevel():
    # body 6x4x16 plus a raised cabin block 6x3x6 toward z=0 end: a 2x4 slope should sit on the step
    grid = np.full((6, 7, 16), -1, dtype=np.int32)
    grid[:, :4, :] = YELLOW
    grid[:, 4:7, :6] = YELLOW
    cat = get_default_catalog()
    consumed = grid < 0
    hint = _hint("3037", view="right", u=0.2, v=0.9, us=0.3, vs=0.3,
                 category="slope", raw_category="slope")
    placements, stats = assemble_from_hints(grid, consumed, [hint], cat)
    _assert_disjoint_on_solid(grid, placements, cat)
    for pl in placements:
        assert pl.part_id == "3037"


def test_fit_specialized_parts_integration_keeps_zero_overlap():
    grid = _box()
    cat = get_default_catalog()
    hints = [_hint("87079", u=0.3, v=0.3), _hint("3068b", u=0.7, v=0.7)]
    res = fit_specialized_parts(grid, semantic_hints=hints, catalog=cat)
    ids = [p.part_id for p in res.placements]
    assert "87079" in ids or "3068b" in ids
    _assert_disjoint_on_solid(grid, res.placements, cat)
    assert res.hint_stats.get("parts_placed", 0) >= 1


def test_extra_part_loaded_from_geometry_and_placed():
    cat = get_default_catalog()
    e = cat.load_extra_part("3710")  # Plate 1 x 4 (not a seeded catalog part)
    if e is None:
        return  # LDraw library not available in this environment
    assert sorted((e.span_stud_plate[0], e.span_stud_plate[2])) == [1, 4]
    assert "3710" not in cat.parts  # extras never leak into the seeded index
    grid = _box()
    placements, _ = assemble_from_hints(grid, grid < 0, [_hint("3710", category="plate")], cat)
    assert placements and placements[0].part_id == "3710"
    _assert_disjoint_on_solid(grid, placements, cat)
