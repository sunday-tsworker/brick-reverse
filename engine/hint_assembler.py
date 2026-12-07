"""Zone-level part assembly driven by 2D semantic hints (runs before the greedy mesher).

Each confident hint region (view + u/v center/span inside the foreground bbox) is projected onto the
voxel grid. The hinted catalog part (`matched_part_id`, then optional `candidates`) is placed into the
exposed shell voxels of that zone when its whole footprint fits in free, same-colored voxels. The
placement is mirrored across the side axis (bilateral symmetry). Parts only ever claim free solid
voxels, so the zero-overlap guarantee holds.

Env: BRICK_DISABLE_HINT_ASSEMBLY=1 turns the pass off; BRICK_HINT_MIN_CONF (default 0.6).
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from engine.greedy_mesher import BrickPlacement
from engine.ldraw_catalog import (
    ALL_Y_ROTATIONS,
    LDrawCatalog,
    LDrawPartEntry,
    ROT_0,
    ROT_90,
    ROT_180,
    ROT_270,
    compute_part_ldraw_origin,
)

# Categories owned by dedicated passes (wheels, arches, windscreens) or by detail-color logic.
_SKIP_HINT_CATEGORIES = frozenset(
    {"wheel", "tire", "rim", "transparent", "windscreen", "mudguard", "arch",
     "grille", "headlight", "taillight", "exhaust"}
)
_SKIP_PART_CATEGORIES = frozenset({"windscreen", "mudguard", "arch", "tire", "rim"})
_SKIP_PART_IDS = frozenset({"2412b"})  # grille roof tile keeps its dedicated decision
_SLOPE_LIKE = frozenset(
    {"slope", "curved_slope", "wedge_slope", "inverted_slope", "corner_slope", "curved_top", "cone"}
)
_TOP_OPEN_LIKE = frozenset({"tile", "corner_tile", "round_tile"})
_MIRROR_PAIRS = {
    "29119": "29120", "29120": "29119", "43710": "43711", "43711": "43710",
    "41769": "41770", "41770": "41769", "43722": "43723", "43723": "43722",
    "24299": "24307", "24307": "24299",
}
_MAX_REPEAT = 3
_MAX_MEAN_SHELL = 2.0


def hint_assembly_enabled() -> bool:
    return os.environ.get("BRICK_DISABLE_HINT_ASSEMBLY", "").strip().lower() not in {"1", "true", "yes", "on"}


def _min_conf() -> float:
    try:
        return float(os.environ.get("BRICK_HINT_MIN_CONF", "0.6"))
    except ValueError:
        return 0.6


def _rotated_occ(entry: LDrawPartEntry, rot: Tuple[int, ...]) -> np.ndarray:
    from engine.part_fitter import _rotate_occupancy_and_slope

    return _rotate_occupancy_and_slope(entry, rot)[0]


def _depth_toward(solid: np.ndarray, axis: int, positive: bool) -> np.ndarray:
    """Per cell: number of consecutive solid cells beyond it toward +/-axis (0 = outermost)."""
    s = np.moveaxis(solid, axis, 0)
    n = s.shape[0]
    d = np.zeros(s.shape, dtype=np.int16)
    order = range(n - 2, -1, -1) if positive else range(1, n)
    step = 1 if positive else -1
    for i in order:
        nb = i + step
        d[i] = np.where(s[nb], d[nb] + 1, 0)
    d = d * s
    return np.moveaxis(d, 0, axis)


def _unique_rotations(entry: LDrawPartEntry) -> List[Tuple[Tuple[int, ...], np.ndarray]]:
    seen = set()
    out: List[Tuple[Tuple[int, ...], np.ndarray]] = []
    for rot in ALL_Y_ROTATIONS:
        occ = _rotated_occ(entry, rot)
        key = (occ.shape, occ.tobytes())
        if key in seen:
            continue
        seen.add(key)
        out.append((rot, occ))
    return out


class _Assembler:
    def __init__(self, grid: np.ndarray, consumed: np.ndarray, catalog: LDrawCatalog) -> None:
        self.grid = grid
        self.consumed = consumed
        self.catalog = catalog
        self.shape = grid.shape
        nx, _, nz = grid.shape
        self.la = 0 if nx >= nz else 2
        self.sa = 2 if self.la == 0 else 0
        self.solid = grid >= 0
        idx = np.argwhere(self.solid)
        self.lo = idx.min(axis=0)
        self.hi = idx.max(axis=0)
        self.ext = self.hi - self.lo + 1
        self.d_up = _depth_toward(self.solid, 1, True)
        self.d_side_p = _depth_toward(self.solid, self.sa, True)
        self.d_side_n = _depth_toward(self.solid, self.sa, False)
        self.d_long_p = _depth_toward(self.solid, self.la, True)
        self.d_long_n = _depth_toward(self.solid, self.la, False)
        self.proj_side = self.solid.any(axis=self.sa)  # (long-or-x..., y) silhouette
        self._rot_cache: Dict[str, List[Tuple[Tuple[int, ...], np.ndarray]]] = {}
        self.placements: List[BrickPlacement] = []

    # ---------------------------------------------------------------- geometry helpers
    def _entry(self, pid: str) -> Optional[LDrawPartEntry]:
        e = self.catalog.parts.get(pid)
        if e is None and hasattr(self.catalog, "load_extra_part"):
            e = self.catalog.load_extra_part(pid)
        return e

    def _rots(self, entry: LDrawPartEntry):
        if entry.part_id not in self._rot_cache:
            self._rot_cache[entry.part_id] = _unique_rotations(entry)
        return self._rot_cache[entry.part_id]

    def _shell(self, view: str, end_sign: int) -> np.ndarray:
        if view in ("left", "right"):
            return np.minimum(np.minimum(self.d_side_p, self.d_side_n), self.d_up)
        if view == "top":
            return self.d_up
        end = self.d_long_p if end_sign > 0 else self.d_long_n
        return np.minimum(end, self.d_up)

    def _zone(self, hint: Dict[str, Any], flip: bool, end_sign: int) -> Optional[np.ndarray]:
        """Return zone as float array [[lo_x, hi_x], [lo_y, hi_y], [lo_z, hi_z]] (cell index ranges)."""
        view = str(hint.get("view", ""))
        u = float(hint.get("u_center", 0.5))
        v = float(hint.get("v_center", 0.5))
        us = float(hint.get("u_span", 0.1))
        vs = float(hint.get("v_span", 0.1))
        la, sa = self.la, self.sa
        z = np.zeros((3, 2), dtype=np.float64)
        z[:, 0] = self.lo
        z[:, 1] = self.hi + 1
        if view in ("left", "right"):
            uu = 1.0 - u if flip else u
            z[la] = self._span(self.lo[la], self.ext[la], uu, us, 1.0)
            z[1] = self._span(self.lo[1], self.ext[1], v, vs, 1.0)
        elif view in ("front", "back"):
            z[sa] = self._span(self.lo[sa], self.ext[sa], u, us, 1.0)
            z[1] = self._span(self.lo[1], self.ext[1], v, vs, 1.0)
            depth = max(3, int(self.ext[la]) // 4)
            if end_sign > 0:
                z[la] = (self.hi[la] + 1 - depth, self.hi[la] + 1)
            else:
                z[la] = (self.lo[la], self.lo[la] + depth)
        elif view == "top":
            vv = 1.0 - v if flip else v
            z[sa] = self._span(self.lo[sa], self.ext[sa], u, us, 1.0)
            z[la] = self._span(self.lo[la], self.ext[la], vv, vs, 1.0)
        else:
            return None
        return z

    @staticmethod
    def _span(lo: float, ext: float, c: float, sp: float, _unused: float) -> Tuple[float, float]:
        half = max(0.5 * sp * ext, 0.75)
        center = lo + c * ext
        return (center - half, center + half)

    # ---------------------------------------------------------------- placement search
    def _free(self) -> np.ndarray:
        return self.solid & ~self.consumed

    def _check_fit(self, entry: LDrawPartEntry, occ: np.ndarray, pos: Tuple[int, int, int], free: np.ndarray) -> Optional[int]:
        """Return dominant color if the part fits at `pos`, else None."""
        wsx, wsy, wsz = occ.shape
        x0, y0, z0 = pos
        nx, ny, nz = self.shape
        if x0 < 0 or y0 < 0 or z0 < 0 or x0 + wsx > nx or y0 + wsy > ny or z0 + wsz > nz:
            return None
        sub_free = free[x0:x0 + wsx, y0:y0 + wsy, z0:z0 + wsz]
        if not sub_free[occ].all():
            return None
        vals = self.grid[x0:x0 + wsx, y0:y0 + wsy, z0:z0 + wsz][occ]
        cols, cnts = np.unique(vals, return_counts=True)
        k = int(np.argmax(cnts))
        if cnts[k] < 0.8 * len(vals):
            return None
        cat = entry.category
        if cat in _SLOPE_LIKE or cat in _TOP_OPEN_LIKE:
            blocked_free = free[x0:x0 + wsx, y0:y0 + wsy, z0:z0 + wsz]
            if cat in _SLOPE_LIKE:
                rest = ~occ
                n_rest = int(rest.sum())
                if n_rest > 0 and int((blocked_free & rest).sum()) > 0.35 * n_rest:
                    return None
            if cat in _TOP_OPEN_LIKE:
                top = y0 + wsy
                if top < ny:
                    above = free[x0:x0 + wsx, top, z0:z0 + wsz][occ[:, wsy - 1, :]]
                    if above.size and above.mean() > 0.3:
                        return None
        return int(cols[k])

    def _search(
        self, entry: LDrawPartEntry, zone: np.ndarray, shell: np.ndarray, free: np.ndarray
    ) -> Optional[Tuple[Tuple[float, float], Tuple[int, ...], np.ndarray, Tuple[int, int, int], int]]:
        best = None
        zc = zone.mean(axis=1)
        for rot, occ in self._rots(entry):
            wsx, wsy, wsz = occ.shape
            w = np.array([wsx, wsy, wsz])
            start = np.floor(zone[:, 0] - 0.5 * w - 1).astype(int)
            stop = np.ceil(zone[:, 1] - 0.5 * w + 1).astype(int)
            start = np.maximum(start, 0)
            stop = np.minimum(stop, np.array(self.shape) - w)
            for x0 in range(start[0], stop[0] + 1):
                for y0 in range(start[1], stop[1] + 1):
                    for z0 in range(start[2], stop[2] + 1):
                        cen = np.array([x0, y0, z0]) + 0.5 * w
                        if np.any(cen < zone[:, 0] - 0.5) or np.any(cen > zone[:, 1] + 0.5):
                            continue
                        color = self._check_fit(entry, occ, (x0, y0, z0), free)
                        if color is None:
                            continue
                        mean_shell = float(shell[x0:x0 + wsx, y0:y0 + wsy, z0:z0 + wsz][occ].mean())
                        if mean_shell > _MAX_MEAN_SHELL:
                            continue
                        score = (mean_shell, float(np.abs(cen - zc).sum()))
                        if best is None or score < best[0]:
                            best = (score, rot, occ, (x0, y0, z0), color)
        return best

    def _commit(self, entry, rot, occ, pos, color, free) -> BrickPlacement:
        x0, y0, z0 = pos
        wsx, wsy, wsz = occ.shape
        self.consumed[x0:x0 + wsx, y0:y0 + wsy, z0:z0 + wsz] |= occ
        free[x0:x0 + wsx, y0:y0 + wsy, z0:z0 + wsz] &= ~occ
        px, py, pz = compute_part_ldraw_origin(entry, pos, self.shape, rot)
        pl = BrickPlacement(
            part_id=entry.part_id, part_name=entry.part_name, color_id=int(color),
            x=px, y=py, z=pz, rotation_matrix=rot, grid_pos=pos, span=(wsx, wsy, wsz),
        )
        self.placements.append(pl)
        return pl

    def _mirror(self, entry, occ, pos, color, free) -> Optional[BrickPlacement]:
        """Mirror a placement across the side axis (grid center) and place it when it fits."""
        sa = self.sa
        size = np.array(occ.shape)
        mpos = list(pos)
        mpos[sa] = self.shape[sa] - pos[sa] - int(size[sa])
        if mpos[sa] == pos[sa]:
            return None
        # skip if mirrored box overlaps the original box
        if abs(mpos[sa] - pos[sa]) < int(size[sa]):
            return None
        target = np.flip(occ, axis=sa)
        ids = [entry.part_id]
        if entry.part_id in _MIRROR_PAIRS and self._entry(_MIRROR_PAIRS[entry.part_id]) is not None:
            ids.append(_MIRROR_PAIRS[entry.part_id])
        for pid in ids:
            cand = self._entry(pid)
            for rot, o in self._rots(cand):
                if o.shape != target.shape or not np.array_equal(o, target):
                    continue
                col = self._check_fit(cand, o, tuple(mpos), free)
                if col is None:
                    continue
                return self._commit(cand, rot, o, tuple(mpos), col, free)
        return None

    # ---------------------------------------------------------------- orchestration
    def _flip_vote(self, hints: Sequence[Dict[str, Any]]) -> Optional[bool]:
        """Pick u flip for a side view by matching hint centers against the silhouette."""
        scores = {False: 0.0, True: 0.0}
        la = self.la
        proj = self.solid.any(axis=self.sa)
        for h in hints:
            u = float(h.get("u_center", 0.5))
            v = float(h.get("v_center", 0.5))
            for flip in (False, True):
                uu = 1.0 - u if flip else u
                li = int(np.clip(round(self.lo[la] + uu * (self.ext[la] - 1)), 0, self.shape[la] - 1))
                yi = int(np.clip(round(self.lo[1] + v * (self.ext[1] - 1)), 0, self.shape[1] - 1))
                if la == 0:
                    patch = proj[max(0, li - 1):li + 2, max(0, yi - 1):yi + 2]
                else:
                    patch = proj[max(0, li - 1):li + 2, max(0, yi - 1):yi + 2]
                if patch.any():
                    scores[flip] += float(h.get("confidence", 0.5))
        if abs(scores[True] - scores[False]) < 1e-6:
            return None
        return scores[True] > scores[False]

    def _front_ends(self, view: str) -> List[int]:
        from engine.part_fitter import _infer_longitudinal_front_sign

        fs = _infer_longitudinal_front_sign(self.grid)
        if fs == 0:
            return [1, -1]
        return [fs] if view == "front" else [-fs]

    def _part_ids(self, hint: Dict[str, Any]) -> List[str]:
        ids: List[str] = []
        mid = hint.get("matched_part_id")
        if mid:
            ids.append(str(mid))
        cands = hint.get("candidates") or []
        try:
            for c in sorted(cands, key=lambda c: -float(c.get("score", 0.0)))[:3]:
                pid = str(c.get("part_id", ""))
                if pid and pid not in ids:
                    ids.append(pid)
        except (TypeError, AttributeError, ValueError):
            pass
        out = []
        for pid in ids:
            e = self._entry(pid)
            if e is None or pid in _SKIP_PART_IDS or e.category in _SKIP_PART_CATEGORIES:
                continue
            out.append(pid)
        return out

    def _repeat_count(self, hint: Dict[str, Any], occ: np.ndarray) -> int:
        view = str(hint.get("view", ""))
        us, vs = float(hint.get("u_span", 0.1)), float(hint.get("v_span", 0.1))
        wl, wy, ws = (occ.shape[self.la], occ.shape[1], occ.shape[self.sa])
        if view in ("left", "right"):
            area = us * self.ext[self.la] * vs * self.ext[1]
            part = wl * wy
        elif view in ("front", "back"):
            area = us * self.ext[self.sa] * vs * self.ext[1]
            part = ws * wy
        else:
            area = us * self.ext[self.sa] * vs * self.ext[self.la]
            part = ws * wl
        return int(np.clip(round(area / max(part, 1)), 1, _MAX_REPEAT))

    def run(self, hints: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        stats: Dict[str, Any] = {"hints_total": len(hints), "hints_considered": 0, "hints_placed": 0,
                                 "parts_placed": 0, "mirrored": 0, "by_part": {}}
        min_conf = _min_conf()
        usable = []
        for h in hints:
            if not isinstance(h, dict):
                continue
            # uncertain hints carry no matched_part_id; their top-K candidates are still tried and
            # must pass the same geometry/colour gates, so only hints without candidates are skipped.
            if h.get("uncertain") and not h.get("candidates"):
                continue
            if str(h.get("category", "")).lower() in _SKIP_HINT_CATEGORIES:
                continue
            if str(h.get("view", "")) not in {"left", "right", "front", "back", "top"}:
                continue
            try:
                if float(h.get("confidence", 0.0)) < min_conf:
                    continue
            except (TypeError, ValueError):
                continue
            if not self._part_ids(h):
                continue
            usable.append(h)
        # highest confidence first, larger parts first within same confidence band
        usable.sort(key=lambda h: -float(h.get("confidence", 0.0)))
        stats["hints_considered"] = len(usable)

        by_view: Dict[str, List[Dict[str, Any]]] = {}
        for h in usable:
            if h["view"] in ("left", "right"):
                by_view.setdefault(h["view"], []).append(h)
        votes = {vw: self._flip_vote(hs) for vw, hs in by_view.items()}

        free = self._free()
        for h in usable:
            view = str(h["view"])
            if view in ("left", "right"):
                flips = [votes[view]] if votes.get(view) is not None else [False, True]
                ends = [0]
            elif view == "top":
                flips = [False, True]
                ends = [0]
            else:
                flips = [False]
                ends = self._front_ends(view)
            placed_any = False
            for pid in self._part_ids(h):
                entry = self._entry(pid)
                best = None
                for flip in flips:
                    for end in ends:
                        zone = self._zone(h, bool(flip), end)
                        if zone is None:
                            continue
                        res = self._search(entry, zone, self._shell(view, end), free)
                        if res is not None and (best is None or res[0] < best[0][0]):
                            best = (res, zone, flip, end)
                if best is None:
                    continue
                res, zone, flip, end = best
                n = self._repeat_count(h, res[2])
                shell = self._shell(view, end)
                cur = res
                for _ in range(n):
                    _, rot, occ, pos, color = cur
                    self._commit(entry, rot, occ, pos, color, free)
                    stats["parts_placed"] += 1
                    stats["by_part"][pid] = stats["by_part"].get(pid, 0) + 1
                    if self._mirror(entry, occ, pos, color, free) is not None:
                        stats["mirrored"] += 1
                        stats["parts_placed"] += 1
                        stats["by_part"][pid] = stats["by_part"].get(pid, 0) + 1
                    cur = self._search(entry, zone, shell, free)
                    if cur is None:
                        break
                placed_any = True
                break
            if placed_any:
                stats["hints_placed"] += 1
        return stats


def assemble_from_hints(
    grid: np.ndarray,
    consumed: np.ndarray,
    semantic_hints: Optional[Sequence[Dict[str, Any]]],
    catalog: LDrawCatalog,
) -> Tuple[List[BrickPlacement], Dict[str, Any]]:
    """Place hinted catalog parts into free voxels; mutates `consumed`. No-op without usable hints."""
    empty: Dict[str, Any] = {"hints_total": len(semantic_hints or ()), "hints_placed": 0, "parts_placed": 0}
    if not semantic_hints or not hint_assembly_enabled():
        return [], empty
    if grid.ndim != 3 or grid.size == 0 or not (grid >= 0).any():
        return [], empty
    asm = _Assembler(grid, consumed, catalog)
    stats = asm.run(semantic_hints)
    return asm.placements, stats
