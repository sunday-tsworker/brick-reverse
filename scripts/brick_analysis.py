"""Analysis helpers for LDraw output (used by eval_run.py; importable on its own).

check_overlaps(ldr, dims) -> (parts_checked, brick_overlaps, wheel_pairs, wheel_cylinder_hits)
    Rebuilds the occupancy grid from the .ldr, counts parts that collide / leave the grid, and checks
    that each wheel cylinder (tire) does not intersect any non-wheel part.
bom_metrics(bom, ldr) -> dict of distinct part ids, totals, small-plate share, colour shares.
"""
from __future__ import annotations

import collections
import importlib
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from engine.ldraw_catalog import get_default_catalog  # noqa: E402

SMALL_PLATES = {"3023", "3024", "3623"}


def check_overlaps(ldr: str, dims: Dict[str, int]) -> Tuple[int, int, int, int]:
    nx, ny, nz = dims["x"], dims["y_plates"], dims["z"]
    cat = get_default_catalog()
    te = importlib.import_module("engine.test_engine")  # reuses the tested LDraw rotation/size helpers
    sizes = te._LDR_PART_SIZES
    grid = np.full((nx, ny, nz), -1, np.int32)
    bad = checked = 0
    wheels: List[Tuple[str, np.ndarray, np.ndarray]] = []
    wheel_ids = {w.tire_id for w in cat.wheels} | {w.rim_id for w in cat.wheels}
    for line in ldr.splitlines():
        if not line.startswith("1 "):
            continue
        t = line.split()
        cx, ty, cz = map(float, t[2:5])
        rot = np.array([int(v) for v in t[5:14]]).reshape(3, 3)
        dn = t[14]
        pid = dn[:-4] if dn.endswith(".dat") else dn
        if pid in wheel_ids:
            wheels.append((pid, np.array([cx, ty, cz]), rot))
            continue
        if dn in sizes:
            lx, ly, lz = sizes[dn]
            wx = abs(rot[0, 0]) * lx + abs(rot[0, 2]) * lz
            wz = abs(rot[2, 0]) * lx + abs(rot[2, 2]) * lz
            sx, sy, sz = int(wx // 20), int(ly // 8), int(wz // 20)
            ix = int(round(cx / 20 + nx / 2 - sx / 2))
            iz = int(round(cz / 20 + nz / 2 - sz / 2))
            iy = int(round(-ty / 8)) - sy
            occ = np.ones((sx, sy, sz), bool)
        elif pid in cat.parts or cat.load_extra_part(pid) is not None:
            e = cat.parts.get(pid) or cat.load_extra_part(pid)
            occ, _ = te._rotate_occupancy_and_slope(e, tuple(int(v) for v in t[5:14]))
            sx, sy, sz = occ.shape
            wc = np.array([cx, ty, cz]) + rot.astype(float) @ np.array(e.body_center_ldu)
            ix = int(round(wc[0] / 20 + nx / 2 - sx / 2))
            iy = int(round(-wc[1] / 8 - sy / 2))
            iz = int(round(wc[2] / 20 + nz / 2 - sz / 2))
        else:
            continue
        checked += 1
        if min(ix, iy, iz) < 0 or ix + sx > nx or iy + sy > ny or iz + sz > nz:
            bad += 1
            continue
        reg = grid[ix:ix + sx, iy:iy + sy, iz:iz + sz]
        if np.any(reg[occ] != -1):
            bad += 1
        reg[occ] = 1
    wheel_hits = 0
    for pid, p, rot in wheels:
        spec = next((w for w in cat.wheels if pid in (w.tire_id, w.rim_id)), None)
        if spec is None or pid != spec.tire_id:
            continue
        axis = rot @ np.array([0, 0, 1.0])
        ii, jj, kk = np.nonzero(grid >= 0)
        c = np.stack([(ii + 0.5 - nx / 2) * 20, -(jj + 0.5) * 8, (kk + 0.5 - nz / 2) * 20], 1) - p
        ax = c @ axis
        rad = np.linalg.norm(c - np.outer(ax, axis), axis=1)
        if ((np.abs(ax) < spec.half_width_ldu - 1) & (rad < spec.radius_ldu - 1)).any():
            wheel_hits += 1
    return checked, bad, len(wheels) // 2, wheel_hits


def bom_metrics(bom: List[Dict[str, Any]], ldr: str) -> Dict[str, Any]:
    parts: collections.Counter = collections.Counter()
    for b in bom:
        parts[str(b["part_id"])] += int(b["count"])
    total = sum(parts.values())
    small = sum(parts[p] for p in SMALL_PLATES)
    colors: collections.Counter = collections.Counter()
    for line in ldr.splitlines():
        if line.startswith("1 "):
            colors[line.split()[1]] += 1
    n_lines = sum(colors.values()) or 1
    return {
        "distinct_parts": len(parts),
        "total_parts": total,
        "small_plate_share": round(small / total, 4) if total else 0.0,
        "color_shares": {c: round(n / n_lines, 3) for c, n in colors.most_common(6)},
        "top_parts": parts.most_common(8),
    }
