"""Wheel/tyre size selection and arch placement tests (synthetic grids)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.ldraw_catalog import get_default_catalog
from engine.part_fitter import _select_wheel_spec, fit_specialized_parts

SMALL_TYRES = {"50951", "11209"}
ALL_TYRES = {"50951", "11209", "58090", "6581"}
HINTS = [
    {"view": "left", "category": "wheel", "u_center": 0.25, "v_center": 0.25, "u_span": 0.16, "v_span": 0.35, "confidence": 0.94},
    {"view": "left", "category": "wheel", "u_center": 0.75, "v_center": 0.25, "u_span": 0.16, "v_span": 0.35, "confidence": 0.94},
]


def _car_grid(width: int, height: int, length: int = 24) -> np.ndarray:
    grid = np.full((width, height, length), -1, dtype=np.int32)
    grid[:, 2 : height - 2, :] = 14
    for z0, z1 in ((4, 8), (16, 20)):
        grid[0:2, 0:6, z0:z1] = 72
        grid[width - 2 : width, 0:6, z0:z1] = 72
    return grid


def _boxes_overlap(a, b) -> bool:
    (ax, ay, az), (asx, asy, asz) = a.grid_pos, a.span
    (bx, by, bz), (bsx, bsy, bsz) = b.grid_pos, b.span
    return (
        ax < bx + bsx and bx < ax + asx
        and ay < by + bsy and by < ay + asy
        and az < bz + bsz and bz < az + asz
    )


def test_small_car_uses_only_speed_champions_wheels():
    cat = get_default_catalog()
    grid = _car_grid(8, 14)
    fit = fit_specialized_parts(grid, semantic_hints=HINTS, allow_plates=True, catalog=cat)
    tyres = [p for p in fit.placements if p.part_id in ALL_TYRES]
    assert len(tyres) == 4
    assert {p.part_id for p in tyres} <= SMALL_TYRES


def test_small_selection_ignores_oversize_target_radius():
    cat = get_default_catalog()
    small = _car_grid(8, 14)
    assert _select_wheel_spec(small, cat, 61.0).tire_id in SMALL_TYRES
    assert _select_wheel_spec(small, cat, 38.0).tire_id in SMALL_TYRES
    # Short-but-wide model (height <= 20 plates) is also small
    assert _select_wheel_spec(_car_grid(14, 18), cat, 61.0).tire_id in SMALL_TYRES


def test_large_model_may_keep_large_wheels():
    cat = get_default_catalog()
    large = _car_grid(14, 30)
    assert _select_wheel_spec(large, cat, 61.0).tire_id == "6581"
    assert _select_wheel_spec(large, cat, 38.0).tire_id == "58090"


def test_arch_sits_directly_on_tyre_top_without_overlap():
    cat = get_default_catalog()
    grid = _car_grid(8, 14)
    fit = fit_specialized_parts(grid, semantic_hints=HINTS, allow_plates=True, catalog=cat)
    tyres = [p for p in fit.placements if p.part_id in SMALL_TYRES]
    arches = [p for p in fit.placements if p.part_id == "3659"]
    assert len(arches) == 4
    tyre_top = {p.grid_pos[1] + p.span[1] for p in tyres}
    for arch in arches:
        assert arch.grid_pos[1] in tyre_top, f"arch y={arch.grid_pos[1]} not adjacent to tyre tops {tyre_top}"
        for tyre in tyres:
            assert not _boxes_overlap(arch, tyre)
    for i, a in enumerate(arches):
        for b in arches[i + 1 :]:
            assert not _boxes_overlap(a, b)
