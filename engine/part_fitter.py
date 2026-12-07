"""Hybrid 2D-semantic + 3D-geometric LEGO part fitter (Wheels, Windshields, Slopes, Tiles)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from engine.greedy_mesher import BrickPlacement, PLATE_LDU, STUD_LDU
from engine.ldraw_catalog import (
    ALL_Y_ROTATIONS,
    LDrawCatalog,
    LDrawPartEntry,
    ROT_0,
    ROT_90,
    ROT_180,
    ROT_270,
    get_default_catalog,
)

# Dark LDraw color IDs typical for rubber tires, smoked glass, and dark wheel hubs
_DARK_TIRE_COLORS = frozenset({0, 26, 72, 256, 308})
_DARK_CABIN_COLORS = frozenset({0, 26, 40, 71, 72, 256, 308})
_TRANS_BLACK_ID = 40
_BLACK_ID = 0
_RIM_GRAY_ID = 71
_ACCENT_PROTECTED_COLORS = (4, 47)
_DETAIL_DEFAULT_COLORS: Dict[str, int] = {
    "taillight": 4,
    "headlight": 47,
    "exhaust": 71,
    "grille": 0,
}


@dataclass(frozen=True)
class FitResult:
    """Outputs of pre-greedy special-part fitting."""

    grid: np.ndarray
    consumed: np.ndarray
    placements: List[BrickPlacement]
    hint_stats: Dict[str, Any] = field(default_factory=dict)


def _rotate_occupancy_and_slope(
    entry: LDrawPartEntry,
    rot: Tuple[int, ...],
) -> Tuple[np.ndarray, Optional[Tuple[int, int]]]:
    """Rotate `entry.local_occupancy` (sx, sy, sz) and slope vector by Y-axis LDraw matrix `rot`."""
    occ = entry.local_occupancy
    sx, sy, sz = occ.shape
    r00, _, r02, _, _, _, r20, _, r22 = rot

    xs, ys, zs = np.where(occ)
    nx_coords = r00 * xs + r02 * zs
    nz_coords = r20 * xs + r22 * zs
    min_x = int(nx_coords.min()) if len(nx_coords) else 0
    min_z = int(nz_coords.min()) if len(nz_coords) else 0

    wsx = sz if rot in (ROT_90, ROT_270) else sx
    wsz = sx if rot in (ROT_90, ROT_270) else sz
    out = np.zeros((wsx, sy, wsz), dtype=bool)
    out[nx_coords - min_x, ys, nz_coords - min_z] = True

    slope_rot: Optional[Tuple[int, int]] = None
    if entry.slope_axis_sign is not None:
        sdx, sdz = entry.slope_axis_sign
        slope_rot = (int(r00 * sdx + r02 * sdz), int(r20 * sdx + r22 * sdz))
    return out, slope_rot


def _compute_longitudinal_ymax(grid: np.ndarray) -> np.ndarray:
    """Compute max occupied plate index along the longitudinal axis (NaN for empty slices)."""
    nx, _, nz = grid.shape
    long_axis = 0 if nx >= nz else 2
    long_len = nx if long_axis == 0 else nz
    ymax = np.full(long_len, np.nan, dtype=np.float64)
    for idx in range(long_len):
        sl = grid[idx, :, :] if long_axis == 0 else grid[:, :, idx]
        occ_y = np.where(sl >= 0)[0 if long_axis == 0 else 1]
        if len(occ_y) > 0:
            ymax[idx] = float(occ_y.max())
    return ymax


def _infer_longitudinal_front_sign(grid: np.ndarray) -> int:
    """Infer longitudinal front direction: +1 (nose near long_len-1), -1 (near 0), or 0 (symmetric/flat)."""
    if grid.ndim != 3 or grid.size == 0:
        return 0
    nx, ny, nz = grid.shape
    long_axis = 0 if nx >= nz else 2
    long_len = nx if long_axis == 0 else nz
    if long_len < 6 or ny < 4:
        return 0

    ymax = _compute_longitudinal_ymax(grid)
    valid = ~np.isnan(ymax)
    if int(valid.sum()) < 6:
        return 0

    # Symmetric profile check (boxes, spheres, symmetric hulls)
    if float(np.nanmax(np.abs(ymax - ymax[::-1]))) <= 1.0:
        return 0

    third = max(2, long_len // 3)
    lo_vals = ymax[:third][valid[:third]]
    hi_vals = ymax[-third:][valid[-third:]]
    if len(lo_vals) == 0 or len(hi_vals) == 0:
        return 0

    thresh = max(1.5, 0.08 * ny)
    diff_third = float(lo_vals.mean()) - float(hi_vals.mean())
    if diff_third >= thresh:
        return 1
    if diff_third <= -thresh:
        return -1

    # Secondary check on outer quarters when cabin peak overlaps the outer third
    quarter = max(2, long_len // 4)
    q_lo = ymax[:quarter][valid[:quarter]]
    q_hi = ymax[-quarter:][valid[-quarter:]]
    if len(q_lo) > 0 and len(q_hi) > 0:
        diff_q = float(q_lo.mean()) - float(q_hi.mean())
        if diff_q >= thresh:
            return 1
        if diff_q <= -thresh:
            return -1

    # Tertiary check: slope span / gradient asymmetry around upper cabin peak (e.g. notchback with flat hood & trunk)
    peak_y = float(np.nanmax(ymax))
    peak_idxs = np.where(valid & (ymax >= peak_y - 1.0))[0]
    if len(peak_idxs) > 0:
        p_lo, p_hi = int(peak_idxs[0]), int(peak_idxs[-1])
        # Count sloped transition steps from peak down by >= 2 plates on each side
        lo_drop_steps = 0
        idx = p_lo
        while idx > 0 and valid[idx - 1] and ymax[idx - 1] < peak_y - 0.5:
            lo_drop_steps += 1
            if ymax[idx - 1] <= peak_y - 3.5:
                break
            idx -= 1
        hi_drop_steps = 0
        idx = p_hi
        while idx + 1 < long_len and valid[idx + 1] and ymax[idx + 1] < peak_y - 0.5:
            hi_drop_steps += 1
            if ymax[idx + 1] <= peak_y - 3.5:
                break
            idx += 1
        if hi_drop_steps >= lo_drop_steps + 2:
            return 1
        if lo_drop_steps >= hi_drop_steps + 2:
            return -1

    return 0


def _is_laterally_symmetric(grid: np.ndarray) -> bool:
    """Return True when occupied shell is >= 80% laterally symmetric across the short axis."""
    nx, _, nz = grid.shape
    side_axis = 2 if nx >= nz else 0
    occ = grid >= 0
    flipped = np.flip(occ, axis=side_axis)
    union = int((occ | flipped).sum())
    if union == 0:
        return False
    return (float((occ & flipped).sum()) / float(union)) >= 0.80


def _apply_transparent_hints(
    grid: np.ndarray,
    semantic_hints: Sequence[Dict[str, Any]],
) -> np.ndarray:
    """Recolor dark upper surface voxels inside 2D `transparent` detections to Trans-Black (40)."""
    trans_hints = [
        h for h in semantic_hints
        if h.get("category") == "transparent" and float(h.get("confidence", 0.0)) >= 0.55
    ]
    if not trans_hints:
        return grid

    out = grid.copy()
    nx, ny, nz = out.shape
    long_axis = 0 if nx >= nz else 2
    long_len = nx if long_axis == 0 else nz
    front_sign = _infer_longitudinal_front_sign(out)
    ymax = _compute_longitudinal_ymax(out)

    side_hints = [h for h in trans_hints if h.get("view") in {"left", "right"}]
    active = side_hints if side_hints else [max(trans_hints, key=lambda h: float(h.get("confidence", 0.0)))]

    for hint in active:
        u_c = float(hint.get("u_center", 0.5))
        v_c = float(hint.get("v_center", 0.7))
        u_sp = max(0.08, float(hint.get("u_span", 0.2)))
        v_sp = max(0.08, float(hint.get("v_span", 0.2)))
        # Only recolor upper cabin band (top half above bottom floor)
        y_lo = max(1, int(round((v_c - 0.5 * v_sp) * ny)))
        y_hi = min(ny, int(round((v_c + 0.5 * v_sp) * ny)) + 1)
        if y_hi <= y_lo:
            continue

        # Test u vs 1-u: prefer slices with dark upper voxels AND downhill windshield slope toward front_sign
        best_slice: Optional[Tuple[int, int]] = None
        best_score = -1.0
        best_slope_drop = 0.0
        for cand_u in (u_c, 1.0 - u_c):
            l0 = max(0, int(round((cand_u - 0.5 * u_sp) * long_len)))
            l1 = min(long_len, int(round((cand_u + 0.5 * u_sp) * long_len)) + 1)
            if l1 <= l0:
                continue
            sub = out[l0:l1, y_lo:y_hi, :] if long_axis == 0 else out[:, y_lo:y_hi, l0:l1]
            dark_cnt = int(np.isin(sub, tuple(_DARK_CABIN_COLORS)).sum())
            if dark_cnt < 4:
                continue

            score = float(dark_cnt)
            slope_drop = 0.0
            if front_sign != 0 and (l1 - l0) >= 2:
                seg_y = ymax[l0:l1]
                seg_y = seg_y[~np.isnan(seg_y)]
                if len(seg_y) >= 2:
                    half = max(1, len(seg_y) // 2)
                    if front_sign > 0:
                        rear_y = float(seg_y[:half].max())
                        front_y = float(seg_y[-half:].min())
                        ext_idx = min(long_len - 1, l1)
                    else:
                        rear_y = float(seg_y[-half:].max())
                        front_y = float(seg_y[:half].min())
                        ext_idx = max(0, l0 - 1)
                    slope_drop = rear_y - front_y
                    ext_y = ymax[ext_idx]
                    ext_drop = (rear_y - float(ext_y)) if not np.isnan(ext_y) else slope_drop
                    diffs = np.diff(seg_y) * (-front_sign)
                    downhill_steps = int((diffs >= 0.5).sum())
                    uphill_steps = int((diffs <= -0.5).sum())

                    if slope_drop >= 2.0 and downhill_steps >= 2 and uphill_steps == 0:
                        score = float(dark_cnt) + 50.0 * slope_drop + 20.0 * downhill_steps
                    elif slope_drop >= 2.0 and ext_drop >= 2.0:
                        score = float(dark_cnt) + 30.0 * slope_drop
                    elif slope_drop <= 1.0:
                        # Never pick a flat roof cap over a dark sloped windshield
                        score = float(dark_cnt) * 0.25
                    else:
                        score = float(dark_cnt) + 10.0 * slope_drop

            if score > best_score:
                best_score = score
                best_slice = (l0, l1)
                best_slope_drop = slope_drop

        if best_slice is not None:
            l0, l1 = best_slice
            if front_sign != 0 and best_slope_drop >= 2.0:
                seg_valid = ymax[l0:l1][~np.isnan(ymax[l0:l1])]
                if len(seg_valid) >= 2:
                    plateau_y = float(seg_valid.max())
                    if front_sign > 0:
                        while (
                            l0 + 2 < l1
                            and not np.isnan(ymax[l0])
                            and ymax[l0] >= plateau_y - 0.5
                            and (l0 == 0 or (not np.isnan(ymax[l0 - 1]) and ymax[l0 - 1] >= ymax[l0] - 0.5))
                        ):
                            l0 += 1
                    else:
                        while (
                            l1 - 2 > l0
                            and not np.isnan(ymax[l1 - 1])
                            and ymax[l1 - 1] >= plateau_y - 0.5
                            and (l1 == long_len or (not np.isnan(ymax[l1]) and ymax[l1] >= ymax[l1 - 1] - 0.5))
                        ):
                            l1 -= 1
            region = out[l0:l1, y_lo:y_hi, :] if long_axis == 0 else out[:, y_lo:y_hi, l0:l1]
            dark_mask = np.isin(region, tuple(_DARK_CABIN_COLORS))
            region[dark_mask] = _TRANS_BLACK_ID

    return out


def _apply_detail_color_hints(
    grid: np.ndarray,
    semantic_hints: Sequence[Dict[str, Any]],
) -> np.ndarray:
    """Project 2D front/back detail accents (taillight, headlight, exhaust, grille) onto outer 1-stud shell."""
    if not semantic_hints or grid.ndim != 3 or grid.size == 0:
        return grid

    front_sign = _infer_longitudinal_front_sign(grid)
    if front_sign == 0:
        return grid

    out = grid.copy()
    nx, ny, nz = out.shape
    long_axis = 0 if nx >= nz else 2
    long_len = nx if long_axis == 0 else nz
    side_len = nz if long_axis == 0 else nx
    sym = _is_laterally_symmetric(out)
    band_d = max(3, min(5, long_len // 5))
    cat_priority = {"grille": 0, "exhaust": 1, "headlight": 2, "taillight": 3}
    ordered_hints = sorted(
        semantic_hints,
        key=lambda h: cat_priority.get(str(h.get("category", "")).lower(), 99),
    )

    for hint in ordered_hints:
        cat = str(hint.get("category", "")).lower()
        if cat not in _DETAIL_DEFAULT_COLORS:
            continue
        if float(hint.get("confidence", 0.0)) < 0.45:
            continue

        vw = str(hint.get("view", "")).lower()
        if vw == "back" and cat in {"taillight", "grille", "exhaust"}:
            is_high_end = front_sign < 0
        elif vw == "front" and cat in {"headlight", "grille"}:
            is_high_end = front_sign > 0
        else:
            continue

        raw_cid = hint.get("lego_color_id")
        color_id = int(raw_cid) if raw_cid is not None else _DETAIL_DEFAULT_COLORS[cat]

        u_c = float(hint.get("u_center", 0.5))
        v_c = float(hint.get("v_center", 0.5))
        u_sp = max(0.06, float(hint.get("u_span", 0.14)))
        v_sp = max(0.06, float(hint.get("v_span", 0.14)))

        # In camera coordinates looking at front vs back with +Y up, back view flips horizontal u
        u_mapped = (1.0 - u_c) if vw == "back" else u_c
        s_lo = max(0, int(round((u_mapped - 0.5 * u_sp) * side_len)))
        s_hi = min(side_len, int(round((u_mapped + 0.5 * u_sp) * side_len)) + 1)
        y_lo = max(0, int(round((v_c - 0.5 * v_sp) * ny)))
        y_hi = min(ny, int(round((v_c + 0.5 * v_sp) * ny)) + 1)
        if s_hi <= s_lo or y_hi <= y_lo:
            continue

        s_indices = set(range(s_lo, s_hi))
        if sym:
            s_indices |= {side_len - 1 - s for s in list(s_indices)}

        l_range = (
            range(long_len - 1, max(-1, long_len - 1 - band_d), -1)
            if is_high_end
            else range(0, min(long_len, band_d))
        )
        for s_idx in sorted(s_indices):
            for y_idx in range(y_lo, y_hi):
                for l_idx in l_range:
                    cur = int(out[l_idx, y_idx, s_idx] if long_axis == 0 else out[s_idx, y_idx, l_idx])
                    if cur >= 0:
                        if cur != _TRANS_BLACK_ID and not (cat == "grille" and cur in _ACCENT_PROTECTED_COLORS):
                            if long_axis == 0:
                                out[l_idx, y_idx, s_idx] = color_id
                            else:
                                out[s_idx, y_idx, l_idx] = color_id
                        break

    return out


def _detect_geometric_wheel_stations(grid: np.ndarray) -> List[Tuple[float, float, float]]:
    """Detect longitudinal (u_norm, v_norm, radius_ldu) wheel centers from 3D lower dark flanks."""
    nx, ny, nz = grid.shape
    if min(nx, nz) < 8 or ny < 8:
        return []

    long_axis = 0 if nx >= nz else 2
    long_len = nx if long_axis == 0 else nz
    side_len = nz if long_axis == 0 else nx
    y_lim = max(3, int(round(ny * 0.45)))
    flank_w = max(2, min(4, side_len // 4))

    # Build 1D dark tire presence profile along long_axis on BOTH flanks simultaneously
    dark_arr = np.isin(grid[:, :y_lim, :], tuple(_DARK_TIRE_COLORS))
    if long_axis == 0:
        left_band = dark_arr[:, :, :flank_w].any(axis=(1, 2))
        right_band = dark_arr[:, :, -flank_w:].any(axis=(1, 2))
        both = dark_arr[:, :, :flank_w].sum(axis=(1, 2)) + dark_arr[:, :, -flank_w:].sum(axis=(1, 2))
    else:
        left_band = dark_arr[:flank_w, :, :].any(axis=(0, 1))
        right_band = dark_arr[-flank_w:, :, :].any(axis=(0, 1))
        both = dark_arr[:flank_w, :, :].sum(axis=(0, 1)) + dark_arr[-flank_w:, :, :].sum(axis=(0, 1))

    sym_profile = np.where(left_band & right_band, both, 0)
    if sym_profile.max() < 4:
        return []

    stations: List[Tuple[float, float, float]] = []
    # Greedily extract peaks separated by at least 20% of length
    min_sep = max(3, long_len // 5)
    work = sym_profile.astype(np.float32).copy()
    while work.max() >= 4.0 and len(stations) < 4:
        peak_i = int(np.argmax(work))
        # Expand cluster around peak
        lo, hi = peak_i, peak_i + 1
        while lo > 0 and work[lo - 1] > 0:
            lo -= 1
        while hi < long_len and work[hi] > 0:
            hi += 1
        span_studs = hi - lo
        if 2 <= span_studs <= max(6, long_len // 3):
            u_norm = (lo + hi) * 0.5 / float(long_len)
            max_model_r = min(62.0, 0.21 * ny * PLATE_LDU)
            r_ldu = max(18.0, min(max_model_r, 0.5 * span_studs * STUD_LDU))
            stations.append((u_norm, 0.25, r_ldu))
        s0 = max(0, lo - min_sep)
        s1 = min(long_len, hi + min_sep)
        work[s0:s1] = 0.0

    return stations if len(stations) >= 2 else []


def _resolve_wheel_stations(
    grid: np.ndarray,
    semantic_hints: Sequence[Dict[str, Any]],
) -> List[Tuple[float, float, float]]:
    """Combine 2D semantic `wheel` detections with 3D grid geometry to localize wheels."""
    nx, ny, nz = grid.shape
    long_axis = 0 if nx >= nz else 2
    long_len = nx if long_axis == 0 else nz
    side_len = nz if long_axis == 0 else nx

    wheel_hints = [
        h for h in semantic_hints
        if h.get("category") == "wheel" and float(h.get("confidence", 0.0)) >= 0.55
    ]
    if not wheel_hints:
        return _detect_geometric_wheel_stations(grid)

    # Group by view (and handle multiple shots sharing the same view name by grouping per view index/tag)
    by_view: Dict[str, List[Dict[str, Any]]] = {}
    for h in wheel_hints:
        by_view.setdefault(str(h.get("view", "unknown")), []).append(h)

    # Select true horizontal side views: wheels sit at almost equal ground height (`v_spread < 0.14`)
    # and span distinct longitudinal stations (`u_span_diff >= 0.30`), rejecting angled 3/4 views
    # regardless of whether the user mislabeled `views` (e.g., swapping "left" and "back").
    flat_candidates: List[Tuple[float, float, List[Dict[str, Any]]]] = []
    for vw, grp in by_view.items():
        # Within a view, prefer crisp SlimSAM+DINOv2 detections when >=2 exist cleanly
        sam_grp = [x for x in grp if x.get("source") == "sam_dinov2"]
        active_grp = sam_grp if len(sam_grp) >= 2 else grp
        if len(active_grp) < 2:
            continue
        vs = [float(x["v_center"]) for x in active_grp]
        us = [float(x["u_center"]) for x in active_grp]
        v_spread = max(vs) - min(vs)
        u_diff = max(us) - min(us)
        if u_diff >= 0.30 and v_spread < 0.14:
            side_bonus = 0.05 if vw in {"left", "right"} else 0.0
            sam_bonus = 0.04 if active_grp is sam_grp else 0.0
            conf_sum = sum(float(x.get("confidence", 0.0)) for x in active_grp)
            flat_candidates.append((v_spread - side_bonus - sam_bonus, -conf_sum, active_grp))

    if not flat_candidates:
        # No level side-view photo found: fall back to symmetric 3D wheel arch geometry
        return _detect_geometric_wheel_stations(grid)

    flat_candidates.sort(key=lambda item: (item[0], item[1]))
    chosen = flat_candidates[0][2]

    # Disambiguate u vs (1-u) alignment against actual 3D voxel dark/arch density
    y_lim = max(3, int(round(ny * 0.50)))
    flank_w = max(2, min(4, side_len // 4))

    def _score_flip(flip: bool) -> float:
        score = 0.0
        for h in chosen:
            u = 1.0 - float(h["u_center"]) if flip else float(h["u_center"])
            cx = int(np.clip(round(u * (long_len - 1)), 0, long_len - 1))
            r_idx = max(1, int(round(0.5 * float(h["u_span"]) * long_len)))
            l0, l1 = max(0, cx - r_idx), min(long_len, cx + r_idx + 1)
            sub = grid[l0:l1, :y_lim, :] if long_axis == 0 else grid[:, :y_lim, l0:l1]
            # Count dark voxels on outer flanks
            if long_axis == 0:
                dark = np.isin(sub[:, :, :flank_w], tuple(_DARK_TIRE_COLORS)).sum() + np.isin(
                    sub[:, :, -flank_w:], tuple(_DARK_TIRE_COLORS)
                ).sum()
            else:
                dark = np.isin(sub[:flank_w, :, :], tuple(_DARK_TIRE_COLORS)).sum() + np.isin(
                    sub[-flank_w:, :, :], tuple(_DARK_TIRE_COLORS)
                ).sum()
            score += float(dark)
        return score

    flip_u = _score_flip(True) > _score_flip(False)
    stations: List[Tuple[float, float, float]] = []
    for h in chosen:
        u = 1.0 - float(h["u_center"]) if flip_u else float(h["u_center"])
        v = float(h["v_center"])
        r_stud = 0.5 * float(h["u_span"]) * long_len * STUD_LDU
        r_height = 0.5 * float(h["v_span"]) * ny * PLATE_LDU
        max_model_r = min(62.0, 0.21 * ny * PLATE_LDU)
        target_r = float(np.clip(0.5 * (r_stud + r_height), 18.0, max(18.0, max_model_r)))
        stations.append((u, v, target_r))
    return stations


_SMALL_MODEL_MAX_SIDE_STUDS = 8
_SMALL_MODEL_MAX_HEIGHT_PLATES = 20
_SMALL_WHEEL_MAX_RADIUS_LDU = 30.0


def _select_wheel_spec(grid: np.ndarray, catalog: LDrawCatalog, target_r: float):
    """Pick a wheel assembly by target radius, limited to Speed-Champions-size sets on small models.

    Small = occupied width (short axis) <= 8 studs or occupied height <= 20 plates. Those models only
    use assemblies whose tyre radius (measured from the .dat geometry) is <= 30 LDU (50951, 11209).
    """
    occ = grid >= 0
    if not occ.any():
        return catalog.find_best_wheel(target_r)
    xs, ys, zs = np.where(occ)
    width_x = int(xs.max() - xs.min() + 1)
    width_z = int(zs.max() - zs.min() + 1)
    height = int(ys.max() - ys.min() + 1)
    is_small = min(width_x, width_z) <= _SMALL_MODEL_MAX_SIDE_STUDS or height <= _SMALL_MODEL_MAX_HEIGHT_PLATES
    if is_small:
        small = [w for w in catalog.wheels if w.radius_ldu <= _SMALL_WHEEL_MAX_RADIUS_LDU]
        if small:
            return min(small, key=lambda w: abs(w.radius_ldu - target_r))
    return catalog.find_best_wheel(target_r)


def _fit_wheels_and_tires(
    grid: np.ndarray,
    consumed: np.ndarray,
    semantic_hints: Sequence[Dict[str, Any]],
    catalog: LDrawCatalog,
) -> List[BrickPlacement]:
    """Place symmetrical Tire + Rim LDraw assemblies and carve wheel-well voxel clearance."""
    nx, ny, nz = grid.shape
    if min(nx, nz) < 8 or ny < 8:
        return []

    stations = _resolve_wheel_stations(grid, semantic_hints)
    if not stations:
        return []

    long_axis = 0 if nx >= nz else 2
    long_len = nx if long_axis == 0 else nz
    side_len = nz if long_axis == 0 else nx

    placements: List[BrickPlacement] = []
    wheel_carved = np.zeros(grid.shape, dtype=bool)
    s_mid0 = side_len // 4
    s_mid1 = max(s_mid0 + 1, (3 * side_len) // 4)
    mid_occ = grid[:, :, s_mid0:s_mid1] >= 0 if long_axis == 0 else grid[s_mid0:s_mid1, :, :] >= 0
    ys_mid = np.where(mid_occ)[1]
    body_floor_y = int(np.percentile(ys_mid, 10)) if len(ys_mid) else 0

    for u_norm, _, target_r in stations:
        wheel_spec = _select_wheel_spec(grid, catalog, target_r)
        r_ldu = wheel_spec.radius_ldu
        hw_ldu = wheel_spec.half_width_ldu
        r_stud = max(1, int(np.ceil(r_ldu / STUD_LDU)))
        w_stud = max(1, int(np.ceil((2.0 * hw_ldu) / STUD_LDU)))
        h_plates = max(2, int(np.ceil((2.0 * r_ldu) / PLATE_LDU)))
        if h_plates >= ny:
            continue

        c_long = int(np.clip(round(u_norm * long_len), r_stud, long_len - r_stud))
        l0 = max(0, c_long - r_stud)
        l1 = min(long_len, c_long + r_stud)
        if l1 <= l0:
            continue

        y0 = 0
        y1 = min(ny, h_plates)
        # Inspect lateral extent near this wheel band so wheels hug outside body edge cleanly
        band = grid[l0:l1, y0:min(ny, y1 + 3), :] if long_axis == 0 else grid[:, y0:min(ny, y1 + 3), l0:l1]
        if int((band >= 0).sum()) < 4:
            continue
        side_occ = np.where(band.max(axis=(0, 1)) >= 0)[0] if long_axis == 0 else np.where(band.max(axis=(1, 2)) >= 0)[0]
        if len(side_occ) < 4:
            s_min, s_max = 0, side_len - 1
        else:
            s_min, s_max = int(side_occ.min()), int(side_occ.max())

        # Carve left/min side & right/max side wheel wells cleanly and place LDraw Tire + Rim
        wheel_cy = round(-r_ldu, 4)
        for is_high_side in (False, True):
            if not is_high_side:
                s0 = max(0, s_min)
                s1 = min(side_len, s0 + w_stud)
                # Rim outer face points outward toward negative side
                rot = ROT_180 if long_axis == 0 else ROT_270
                center_side_ldu = ((s0 - side_len * 0.5) * STUD_LDU) + hw_ldu
            else:
                s1 = min(side_len, s_max + 1)
                s0 = max(0, s1 - w_stud)
                rot = ROT_0 if long_axis == 0 else ROT_90
                center_side_ldu = ((s1 - side_len * 0.5) * STUD_LDU) - hw_ldu

            if s1 <= s0:
                continue

            if long_axis == 0:
                ix0, ix1, iz0, iz1 = l0, l1, s0, s1
                wx = round((0.5 * (ix0 + ix1) - nx * 0.5) * STUD_LDU, 4)
                wz = round(center_side_ldu, 4)
            else:
                ix0, ix1, iz0, iz1 = s0, s1, l0, l1
                wx = round(center_side_ldu, 4)
                wz = round((0.5 * (iz0 + iz1) - nz * 0.5) * STUD_LDU, 4)

            # Skip if already carved by an earlier wheel station
            if np.mean(wheel_carved[ix0:ix1, y0:y1, iz0:iz1]) > 0.35:
                continue

            wheel_carved[ix0:ix1, y0:y1, iz0:iz1] = True
            # Carve circular wheel arch clearance in LDU (strictly vy < y1 so arches above stay unconsumed);
            # also clean residual dark tire-silhouette voxels and y<=1 ground legs near the wheel.
            c_long_ldu = ((c_long - long_len * 0.5) * STUD_LDU)
            r_clear_sq = (r_ldu + 3.0) ** 2
            r_dark_sq = max(r_ldu + 24.0, (r_stud + 1) * STUD_LDU) ** 2
            r_tab_sq = max(r_ldu + 24.0, (r_stud + 1) * STUD_LDU) ** 2
            l_dark_lo, l_dark_hi = max(0, l0 - 3), min(long_len, l1 + 3)
            s_dark_lo, s_dark_hi = max(0, s0 - 1), min(side_len, s1 + 1)
            x_dark_lo, x_dark_hi = (l_dark_lo, l_dark_hi) if long_axis == 0 else (s_dark_lo, s_dark_hi)
            z_dark_lo, z_dark_hi = (s_dark_lo, s_dark_hi) if long_axis == 0 else (l_dark_lo, l_dark_hi)
            for vx in range(x_dark_lo, x_dark_hi):
                for vy in range(y0, y1):
                    dy_ldu = (vy + 0.5) * PLATE_LDU - r_ldu
                    for vz in range(z_dark_lo, z_dark_hi):
                        v_long_idx = vx if long_axis == 0 else vz
                        v_long_ldu = (v_long_idx + 0.5 - long_len * 0.5) * STUD_LDU
                        d_sq = (v_long_ldu - c_long_ldu) ** 2 + dy_ldu ** 2
                        in_core = (ix0 <= vx < ix1) and (iz0 <= vz < iz1)
                        in_horiz_halo = (l0 - 2 <= v_long_idx < l1 + 2)
                        is_dark = int(grid[vx, vy, vz]) in _DARK_TIRE_COLORS
                        is_ground_tab = (
                            vy < body_floor_y
                            and abs((v_long_idx + 0.5) - c_long) <= (r_stud + 1.5)
                        ) or (
                            vy <= 1
                            and is_dark
                            and abs((v_long_idx + 0.5) - c_long) <= (r_stud + 1.5)
                            and d_sq <= r_tab_sq
                        )
                        if (in_core and d_sq <= r_clear_sq) or (
                            in_horiz_halo and d_sq <= r_dark_sq and is_dark
                        ) or is_ground_tab:
                            consumed[vx, vy, vz] = True
            span = (ix1 - ix0, y1 - y0, iz1 - iz0)
            gpos = (ix0, y0, iz0)
            placements.append(
                BrickPlacement(
                    part_id=wheel_spec.tire_id,
                    part_name=wheel_spec.tire_name,
                    color_id=_BLACK_ID,
                    x=wx,
                    y=wheel_cy,
                    z=wz,
                    rotation_matrix=rot,
                    grid_pos=gpos,
                    span=span,
                )
            )
            placements.append(
                BrickPlacement(
                    part_id=wheel_spec.rim_id,
                    part_name=wheel_spec.rim_name,
                    color_id=_RIM_GRAY_ID,
                    x=wx,
                    y=wheel_cy,
                    z=wz,
                    rotation_matrix=rot,
                    grid_pos=gpos,
                    span=span,
                )
            )

    return placements


def _use_grille_roof_tiles(
    semantic_hints: Sequence[Dict[str, Any]],
    catalog: LDrawCatalog,
) -> bool:
    """Return True when hints indicate a dark upper grille/roof texture matching 2412b."""
    if "2412b" not in catalog.parts:
        return False
    matched_pids = {str(h.get("matched_part_id", "")) for h in semantic_hints if h.get("matched_part_id")}
    if "2412b" in matched_pids:
        return True
    return any(
        str(h.get("category", "")).lower() == "grille"
        and float(h.get("confidence", 0.0)) >= 0.45
        and float(h.get("v_center", 0.0)) >= 0.58
        for h in semantic_hints
    )


def _fit_exterior_slopes(
    grid: np.ndarray,
    consumed: np.ndarray,
    catalog: LDrawCatalog,
    semantic_hints: Sequence[Dict[str, Any]] = (),
) -> List[BrickPlacement]:
    """Fit catalog Slope, Curved Slope, and Wedge Slope parts onto unconsumed exterior staircase steps."""
    nx, ny, nz = grid.shape
    if nx < 3 or ny < 2 or nz < 3:
        return []

    long_axis = 0 if nx >= nz else 2
    side_len = nz if long_axis == 0 else nx
    use_grille_roof = _use_grille_roof_tiles(semantic_hints, catalog)
    half_ny = int(0.5 * ny)
    upper_roof_y = int(0.65 * ny)

    matched_pids = {str(h.get("matched_part_id", "")) for h in semantic_hints if h.get("matched_part_id")}
    matched_cats = {str(h.get("raw_category", "")) for h in semantic_hints if h.get("raw_category")}
    slope_entries = [
        p for p in catalog.get_by_category("slope", "curved_slope", "wedge_slope", "corner_slope")
        if p.part_id != "61409" or use_grille_roof or p.part_id in matched_pids
    ]
    if not slope_entries:
        return []
    # Prioritize larger multi-stud slopes first so 1x1 slopes never fragment >=1x2 slopes;
    # prefer smooth curved_slope/slope over cutout wedge_slope on straight edges.
    slope_entries = sorted(
        slope_entries,
        key=lambda p: (
            1 if max(p.span_stud_plate[0], p.span_stud_plate[2]) >= 2 else 0,
            p.span_stud_plate[0] * p.span_stud_plate[1] * p.span_stud_plate[2],
            1 if p.part_id in matched_pids else 0,
            1 if p.category in matched_cats else 0,
            0 if p.category == "wedge_slope" else 1,
            p.part_id,
        ),
        reverse=True,
    )

    rotated_variants: List[Tuple[LDrawPartEntry, Tuple[int, ...], np.ndarray, Optional[Tuple[int, int]]]] = []
    for entry in slope_entries:
        for rot in ALL_Y_ROTATIONS:
            occ_rot, sdir = _rotate_occupancy_and_slope(entry, rot)
            if (sdir is not None or entry.category == "corner_slope") and not np.all(occ_rot):
                rotated_variants.append((entry, rot, occ_rot, sdir))

    from engine.ldraw_catalog import compute_part_ldraw_origin

    placements: List[BrickPlacement] = []
    # Bottom-up scan so slopes sit solidly supported
    for iy in range(ny - 1):
        for entry, rot, occ_rot, sdir in rotated_variants:
            wsx, wsy, wsz = occ_rot.shape
            if iy + wsy > ny:
                continue
            empty_bevel = ~occ_rot
            top_open = ~occ_rot[:, wsy - 1, :]
            if sdir is not None:
                sdx, sdz = sdir
                is_transverse = (long_axis == 2 and sdx != 0) or (long_axis == 0 and sdz != 0)
                is_micro_1stud = (sdx == 0 and wsz == 1) or (sdz == 0 and wsx == 1)
            else:
                sdx, sdz = 0, 0
                is_transverse = False
                is_micro_1stud = False

            for ix in range(nx - wsx + 1):
                for iz in range(nz - wsz + 1):
                    # Keep transverse side slopes outward-facing and skip micro-clutter on lower side doors
                    if is_transverse:
                        side_center = (iz + 0.5 * wsz) if long_axis == 0 else (ix + 0.5 * wsx)
                        s_dir = sdz if long_axis == 0 else sdx
                        if (side_center < 0.5 * side_len and s_dir > 0) or (
                            side_center >= 0.5 * side_len and s_dir < 0
                        ):
                            continue
                        if iy < half_ny:
                            if is_micro_1stud:
                                continue
                            bx = ix - sdx
                            bz = iz - sdz
                            if not (
                                0 <= bx < nx
                                and 0 <= bz < nz
                                and iy + wsy + 1 < ny
                                and np.all(grid[bx : bx + (1 if sdx != 0 else wsx), iy + wsy : iy + wsy + 2, bz : bz + (1 if sdz != 0 else wsz)] >= 0)
                            ):
                                continue

                    sub_grid = grid[ix : ix + wsx, iy : iy + wsy, iz : iz + wsz]
                    sub_cons = consumed[ix : ix + wsx, iy : iy + wsy, iz : iz + wsz]

                    # Wedge slopes with lateral cutouts (29119/29120/43710/43711) belong on tapered side edges
                    if entry.part_id in {"29119", "29120", "43710", "43711"}:
                        lat_dx, lat_dz = (0, 1) if sdx != 0 else (1, 0)
                        has_lat_air = False
                        for sign in (-1, 1):
                            lx, lz = ix + sign * lat_dx, iz + sign * lat_dz
                            if not (0 <= lx < nx and 0 <= lz < nz) or np.all(grid[lx : lx + wsx, iy : iy + wsy, lz : lz + wsz] < 0):
                                has_lat_air = True
                                break
                        if not has_lat_air:
                            continue

                    # Skip if any unconsumed voxel needed or inside bevel collides
                    if sub_grid[occ_rot].size == 0:
                        continue
                    if np.any(sub_cons & occ_rot):
                        continue
                    if np.any(sub_grid[empty_bevel] >= 0):
                        continue

                    # Open sky check above the diagonal bevel prevents slopes from facing into hollow cavities
                    if iy + wsy < ny:
                        sky_occ = np.any(grid[ix : ix + wsx, iy + wsy :, iz : iz + wsz] >= 0, axis=1)
                        if np.any(sky_occ & top_open):
                            continue

                    occ_valid = (sub_grid >= 0) & occ_rot
                    if float(occ_valid.sum()) / float(occ_rot.sum()) < 0.90:
                        continue

                    # Preserve compact accent colors (taillights 4, headlights 47) intact
                    if np.any(np.isin(sub_grid[occ_valid], _ACCENT_PROTECTED_COLORS)):
                        continue

                    # Require a true downhill exterior step in direction (sdx, sdz), or 2-edge corner air for corner_slope
                    if sdz != 0:
                        back_z = 0 if sdz > 0 else wsz - 1
                        if not np.all(sub_grid[:, wsy - 1, back_z] >= 0):
                            continue
                        ext_z = iz + (wsz if sdz > 0 else -1)
                        if 0 <= ext_z < nz and np.any(grid[ix : ix + wsx, iy + wsy - 1, ext_z] >= 0):
                            continue
                    elif sdx != 0:
                        back_x = 0 if sdx > 0 else wsx - 1
                        if not np.all(sub_grid[back_x, wsy - 1, :] >= 0):
                            continue
                        ext_x = ix + (wsx if sdx > 0 else -1)
                        if 0 <= ext_x < nx and np.any(grid[ext_x, iy + wsy - 1, iz : iz + wsz] >= 0):
                            continue
                    else:
                        top_studs = np.argwhere(occ_rot[:, wsy - 1, :])
                        if len(top_studs) != 1:
                            continue
                        tx, tz = int(top_studs[0, 0]), int(top_studs[0, 1])
                        if sub_grid[tx, wsy - 1, tz] < 0:
                            continue
                        dx_out = 1 if tx == 0 else -1
                        dz_out = 1 if tz == 0 else -1
                        ext_x = ix + (wsx if dx_out > 0 else -1)
                        ext_z = iz + (wsz if dz_out > 0 else -1)
                        if 0 <= ext_x < nx and np.any(grid[ext_x, iy + wsy - 1, iz : iz + wsz] >= 0):
                            continue
                        if 0 <= ext_z < nz and np.any(grid[ix : ix + wsx, iy + wsy - 1, ext_z] >= 0):
                            continue

                    colors = sub_grid[occ_valid]
                    u_cols, u_cnts = np.unique(colors, return_counts=True)
                    dom_idx = int(np.argmax(u_cnts))
                    if float(u_cnts[dom_idx]) / float(colors.size) < 0.85:
                        continue
                    dom_color = int(u_cols[dom_idx])
                    if dom_color in _ACCENT_PROTECTED_COLORS:
                        continue
                    if entry.part_id == "61409" and dom_color not in {0, 72}:
                        continue

                    # Preserve flat dark upper roof caps when 2412b roof grille tiles are active
                    if use_grille_roof and dom_color in {0, 72} and (iy + wsy - 1) >= upper_roof_y:
                        top_y = iy + wsy - 1
                        top_dark = (sub_grid[:, wsy - 1, :] == dom_color) & occ_rot[:, wsy - 1, :]
                        if int(top_dark.sum()) >= 2 and (top_y + 1 >= ny or np.all(grid[ix : ix + wsx, top_y + 1, iz : iz + wsz] < 0)):
                            continue

                    # For 1-stud-deep micro-slopes (54200, 85984), require a taller neighbor behind the tall edge
                    # so flat exposed terraces become Tiles instead of sawtooth wedges.
                    if is_micro_1stud:
                        bx = ix - sdx
                        bz = iz - sdz
                        if not (0 <= bx < nx and 0 <= bz < nz and grid[bx, iy + 1, bz] >= 0):
                            continue

                    px, py, pz = compute_part_ldraw_origin(entry, (ix, iy, iz), grid.shape, rot)
                    consumed[ix : ix + wsx, iy : iy + wsy, iz : iz + wsz] |= occ_valid
                    placements.append(
                        BrickPlacement(
                            part_id=entry.part_id,
                            part_name=entry.part_name,
                            color_id=dom_color,
                            x=px,
                            y=py,
                            z=pz,
                            rotation_matrix=rot,
                            grid_pos=(ix, iy, iz),
                            span=(wsx, wsy, wsz),
                        )
                    )

    return placements


def _expand_windscreen_slope_cluster(
    grid: np.ndarray,
    consumed: np.ndarray,
    comp: np.ndarray,
    front_sign: int,
    ymax: np.ndarray,
) -> np.ndarray:
    """Include adjacent unconsumed dark sloped cabin voxels bordering a Trans-Black cluster."""
    if front_sign == 0:
        return comp
    nx, ny, nz = grid.shape
    long_axis = 0 if nx >= nz else 2
    long_len = nx if long_axis == 0 else nz
    xs, ys, zs = np.where(comp)
    gx0, gx1 = int(xs.min()), int(xs.max()) + 1
    gy0 = int(ys.min())
    gz0, gz1 = int(zs.min()), int(zs.max()) + 1
    finite_y = ymax[~np.isnan(ymax)]
    if len(finite_y) == 0:
        return comp
    roof_peak = float(finite_y.max())

    expanded = comp.copy()
    queue: List[Tuple[int, int, int]] = [tuple(int(v) for v in pt) for pt in np.argwhere(comp)]
    min_y = max(1, gy0 - 2)
    l_lo = max(0, (gx0 if long_axis == 0 else gz0) - 2)
    l_hi = min(long_len, (gx1 if long_axis == 0 else gz1) + 2)

    neighbors: List[Tuple[int, int, int]] = [
        (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
    ]
    if long_axis == 2:
        neighbors.extend([(0, -1, front_sign), (0, 1, -front_sign)])
    else:
        neighbors.extend([(front_sign, -1, 0), (-front_sign, 1, 0)])

    while queue:
        cx, cy, cz = queue.pop(0)
        for dx, dy, dz in neighbors:
            vx, vy, vz = cx + dx, cy + dy, cz + dz
            if not (0 <= vx < nx and min_y <= vy < ny and 0 <= vz < nz):
                continue
            if expanded[vx, vy, vz] or consumed[vx, vy, vz]:
                continue
            if int(grid[vx, vy, vz]) not in _DARK_CABIN_COLORS:
                continue
            l_idx = vx if long_axis == 0 else vz
            if not (l_lo <= l_idx < l_hi):
                continue
            ym = ymax[l_idx]
            if np.isnan(ym) or ym >= roof_peak - 0.5 or vy < ym - 2.0:
                continue
            # Ensure this longitudinal slice sits on a downhill slope toward front_sign
            rear_l = l_idx - front_sign
            if 0 <= rear_l < long_len and not np.isnan(ymax[rear_l]) and ymax[rear_l] >= ym:
                expanded[vx, vy, vz] = True
                queue.append((vx, vy, vz))
    return expanded


def _fit_windscreens(
    grid: np.ndarray,
    consumed: np.ndarray,
    catalog: LDrawCatalog,
) -> List[BrickPlacement]:
    """Replace contiguous Trans-Black (40) canopy regions with solid LDraw Windscreen parts."""
    from scipy.ndimage import label as nd_label
    from engine.ldraw_catalog import compute_part_ldraw_origin

    nx, ny, nz = grid.shape
    trans_mask = (grid == _TRANS_BLACK_ID) & (~consumed)
    if int(trans_mask.sum()) < 6:
        return []

    lbl, n_comp = nd_label(trans_mask, structure=np.ones((3, 3, 3), dtype=np.int32))
    if n_comp == 0:
        return []
    # Pick largest contiguous transparent canopy cluster
    sizes = [int((lbl == i).sum()) for i in range(1, n_comp + 1)]
    best_cid = 1 + int(np.argmax(sizes))
    if sizes[best_cid - 1] < 6:
        return []

    front_sign = _infer_longitudinal_front_sign(grid)
    ymax = _compute_longitudinal_ymax(grid)
    comp = _expand_windscreen_slope_cluster(grid, consumed, lbl == best_cid, front_sign, ymax)

    xs, ys, zs = np.where(comp)
    gx0, gx1 = int(xs.min()), int(xs.max()) + 1
    gy0, gy1 = int(ys.min()), int(ys.max()) + 1
    gz0, gz1 = int(zs.min()), int(zs.max()) + 1
    gw, gh, gd = gx1 - gx0, gy1 - gy0, gz1 - gz0

    # Determine downhill slope facing direction along model length axis
    long_axis = 0 if nx >= nz else 2
    long_len = nx if long_axis == 0 else nz
    if front_sign != 0:
        target_sdir = (front_sign, 0) if long_axis == 0 else (0, front_sign)
    elif long_axis == 2:
        mid_z = gz0 + gd // 2
        mean_y_lo = float(ys[zs < mid_z].mean()) if np.any(zs < mid_z) else float(gy0)
        mean_y_hi = float(ys[zs >= mid_z].mean()) if np.any(zs >= mid_z) else float(gy0)
        target_sdir = (0, -1) if mean_y_lo <= mean_y_hi else (0, 1)
    else:
        mid_x = gx0 + gw // 2
        mean_y_lo = float(ys[xs < mid_x].mean()) if np.any(xs < mid_x) else float(gy0)
        mean_y_hi = float(ys[xs >= mid_x].mean()) if np.any(xs >= mid_x) else float(gy0)
        target_sdir = (-1, 0) if mean_y_lo <= mean_y_hi else (1, 0)

    windscreens = catalog.get_by_category("windscreen")
    if not windscreens:
        return []

    best_tall_candidate = None
    best_tall_score = -1e9
    best_any_candidate = None
    best_any_score = -1e9

    for entry in windscreens:
        for rot in ALL_Y_ROTATIONS:
            occ_rot, sdir = _rotate_occupancy_and_slope(entry, rot)
            if sdir != target_sdir:
                continue
            wsx, wsy, wsz = occ_rot.shape
            if wsx > nx or wsy > ny or wsz > nz:
                continue

            if long_axis == 2:
                ix0_center = int(np.clip(gx0 + (gw - wsx) // 2, 0, nx - wsx))
                ix0_cands = list(dict.fromkeys(int(np.clip(ix0_center + d, 0, nx - wsx)) for d in (0, -1, 1)))
                iz0_cands = list(range(max(0, gz0 - 1), min(nz - wsz, gz1 - wsz + 1) + 1))
                if not iz0_cands:
                    iz0_cands = [int(np.clip(gz0 + (gd - wsz) // 2, 0, nz - wsz))]
            else:
                iz0_center = int(np.clip(gz0 + (gd - wsz) // 2, 0, nz - wsz))
                iz0_cands = list(dict.fromkeys(int(np.clip(iz0_center + d, 0, nz - wsz)) for d in (0, -1, 1)))
                ix0_cands = list(range(max(0, gx0 - 1), min(nx - wsx, gx1 - wsx + 1) + 1))
                if not ix0_cands:
                    ix0_cands = [int(np.clip(gx0 + (gw - wsx) // 2, 0, nx - wsx))]

            iy0_base = int(np.clip(gy1 - wsy, 0, ny - wsy))
            iy0_cands = sorted({int(np.clip(iy0_base + d, 0, ny - wsy)) for d in (0, -1, 1)})

            for ix0 in ix0_cands:
                for iz0 in iz0_cands:
                    for iy0 in iy0_cands:
                        sub_comp = comp[ix0 : ix0 + wsx, iy0 : iy0 + wsy, iz0 : iz0 + wsz]
                        sub_grid = grid[ix0 : ix0 + wsx, iy0 : iy0 + wsy, iz0 : iz0 + wsz]
                        sub_cons = consumed[ix0 : ix0 + wsx, iy0 : iy0 + wsy, iz0 : iz0 + wsz]
                        if np.any(sub_cons & (sub_grid >= 0) & occ_rot):
                            continue
                        glass_hits = int(sub_comp.sum())
                        if glass_hits < 3:
                            continue

                        slope_edge_bonus = 0.0
                        if front_sign != 0:
                            l0 = ix0 if long_axis == 0 else iz0
                            l_span = wsx if long_axis == 0 else wsz
                            rear_l = l0 if front_sign > 0 else (l0 + l_span - 1)
                            front_l = (l0 + l_span - 1) if front_sign > 0 else l0
                            # Reject placements sitting entirely inside a flat roof plateau without front drop
                            ahead0 = max(0, min(long_len - 1, front_l + front_sign))
                            ahead1 = max(0, min(long_len - 1, front_l + 2 * front_sign))
                            y_rear = ymax[rear_l]
                            y_front_vals = [ymax[i] for i in (front_l, ahead0, ahead1) if not np.isnan(ymax[i])]
                            if np.isnan(y_rear) or not y_front_vals:
                                continue
                            front_drop = float(y_rear) - min(float(v) for v in y_front_vals)
                            if front_drop < 1.0:
                                continue
                            if not np.isnan(ymax[ahead0]) and ymax[ahead0] < y_rear:
                                slope_edge_bonus = 3.0

                        span_penalty = 0.5 * (abs(wsx - gw) + abs(wsz - gd)) + 2.0 * abs(wsy - gh)
                        center_err = (
                            abs((ix0 + 0.5 * wsx) - 0.5 * nx)
                            if long_axis == 2
                            else abs((iz0 + 0.5 * wsz) - 0.5 * nz)
                        )
                        center_weight = 2.5 if _is_laterally_symmetric(grid) else 0.2
                        roof_flush_bonus = 0.0
                        if front_sign != 0:
                            r_idxs = [
                                max(0, min(long_len - 1, rear_l - d * front_sign))
                                for d in (1, 2, 3)
                            ]
                            r_ys = [float(ymax[i]) for i in r_idxs if not np.isnan(ymax[i])]
                            if r_ys:
                                roof_ref = max(r_ys)
                                if iy0 + wsy <= int(round(roof_ref)):
                                    roof_flush_bonus = 4.0
                                else:
                                    roof_flush_bonus = -3.0 * float((iy0 + wsy) - int(round(roof_ref)))
                        flush_bonus = 2.0 if iy0 == iy0_base else 0.0
                        tall_bonus = 6.0 if (gh >= 4 and wsy >= 5) else 0.0
                        score = (
                            float(glass_hits)
                            - float(span_penalty)
                            - center_weight * float(center_err)
                            + tall_bonus
                            + flush_bonus
                            + roof_flush_bonus
                            + slope_edge_bonus
                        )
                        if wsy >= 4 and score > best_tall_score:
                            best_tall_score = score
                            best_tall_candidate = (entry, rot, occ_rot, ix0, iy0, iz0)
                        if score > best_any_score:
                            best_any_score = score
                            best_any_candidate = (entry, rot, occ_rot, ix0, iy0, iz0)

    best_candidate = best_tall_candidate if (gh >= 4 and best_tall_candidate is not None) else best_any_candidate
    if best_candidate is None:
        return []

    entry, rot, occ_rot, ix0, iy0, iz0 = best_candidate
    wsx, wsy, wsz = occ_rot.shape
    # Consume the windscreen footprint (including interior air/glass cells) so fragmented plates stay out
    consumed[ix0 : ix0 + wsx, iy0 : iy0 + wsy, iz0 : iz0 + wsz] = True
    px, py, pz = compute_part_ldraw_origin(entry, (ix0, iy0, iz0), grid.shape, rot)
    return [
        BrickPlacement(
            part_id=entry.part_id,
            part_name=entry.part_name,
            color_id=_TRANS_BLACK_ID,
            x=px,
            y=py,
            z=pz,
            rotation_matrix=rot,
            grid_pos=(ix0, iy0, iz0),
            span=(wsx, wsy, wsz),
        )
    ]


def _fit_arches_over_wheels(
    grid: np.ndarray,
    consumed: np.ndarray,
    semantic_hints: Sequence[Dict[str, Any]],
    catalog: LDrawCatalog,
) -> List[BrickPlacement]:
    """Place symmetrical Arch (3659) or Mudguard (50745/98282) parts over ALL wheel stations."""
    from engine.ldraw_catalog import compute_part_ldraw_origin

    stations = _resolve_wheel_stations(grid, semantic_hints)
    if not stations or "3659" not in catalog.parts:
        return []

    nx, ny, nz = grid.shape
    long_axis = 0 if nx >= nz else 2
    long_len = nx if long_axis == 0 else nz
    side_len = nz if long_axis == 0 else nx

    has_mudguard_hint = any(
        (
            str(h.get("category", "")).lower() == "mudguard"
            or str(h.get("raw_category", "")).lower() == "mudguard"
            or str(h.get("matched_part_id", "")) in {"50745", "98282"}
        )
        and float(h.get("confidence", 0.0)) >= 0.55
        for h in semantic_hints
    )

    arch_entry = catalog.parts["3659"]  # Arch 1 x 4, span=(4, 3, 1)
    arch_rot = ROT_90 if long_axis == 2 else ROT_0
    arch_occ, _ = _rotate_occupancy_and_slope(arch_entry, arch_rot)

    def _try_place_arch(
        entry: LDrawPartEntry,
        rot: Tuple[int, ...],
        occ_rot: np.ndarray,
        ix0: int,
        iy_target: int,
        iz0: int,
        min_valid: int,
        target_consumed: np.ndarray,
        fender_band: Optional[np.ndarray] = None,
    ) -> Optional[BrickPlacement]:
        wsx, wsy, wsz = occ_rot.shape
        if not (0 <= ix0 and ix0 + wsx <= nx and 0 <= iy_target and iy_target + wsy <= ny and 0 <= iz0 and iz0 + wsz <= nz):
            return None
        sub_grid = grid[ix0 : ix0 + wsx, iy_target : iy_target + wsy, iz0 : iz0 + wsz]
        sub_cons = target_consumed[ix0 : ix0 + wsx, iy_target : iy_target + wsy, iz0 : iz0 + wsz]
        if np.any(sub_cons & (sub_grid >= 0) & occ_rot):
            return None
        valid = (sub_grid >= 0) & occ_rot
        if int(valid.sum()) < min_valid:
            return None
        vals = sub_grid[valid]
        cols, cnts = np.unique(vals, return_counts=True)
        dom_color = int(cols[int(np.argmax(cnts))])
        if dom_color in _DARK_TIRE_COLORS:
            non_tire = vals[~np.isin(vals, list(_DARK_TIRE_COLORS))]
            if len(non_tire) >= 2:
                nt_cols, nt_cnts = np.unique(non_tire, return_counts=True)
                dom_color = int(nt_cols[int(np.argmax(nt_cnts))])
            elif fender_band is not None:
                band_vals = fender_band[fender_band >= 0]
                band_body = band_vals[~np.isin(band_vals, list(_DARK_TIRE_COLORS) + list(_ACCENT_PROTECTED_COLORS))]
                if len(band_body) > 0:
                    b_cols, b_cnts = np.unique(band_body, return_counts=True)
                    dom_color = int(b_cols[int(np.argmax(b_cnts))])
                else:
                    return None
            else:
                return None
        target_consumed[ix0 : ix0 + wsx, iy_target : iy_target + wsy, iz0 : iz0 + wsz] |= occ_rot
        px, py, pz = compute_part_ldraw_origin(entry, (ix0, iy_target, iz0), grid.shape, rot)
        return BrickPlacement(
            part_id=entry.part_id,
            part_name=entry.part_name,
            color_id=dom_color,
            x=px,
            y=py,
            z=pz,
            rotation_matrix=rot,
            grid_pos=(ix0, iy_target, iz0),
            span=(wsx, wsy, wsz),
        )

    def _run_uniform_pass(
        target_consumed: np.ndarray,
        mudguard_id: Optional[str],
    ) -> List[BrickPlacement]:
        pass_placements: List[BrickPlacement] = []
        for u_norm, _, target_r in stations:
            wheel_spec = _select_wheel_spec(grid, catalog, target_r)
            h_plates = max(2, int(np.ceil((2.0 * wheel_spec.radius_ldu) / PLATE_LDU)))
            c_long = int(np.clip(round(u_norm * long_len), 2, long_len - 2))
            l0 = int(np.clip(c_long - 2, 0, long_len - 4))

            placed_sides = [False, False]
            # Arch sits directly on the tyre's top plate row (no vertical gap, no overlap with the tyre)
            for iy_cand in (h_plates,):
                wsx, wsy, wsz = arch_occ.shape
                iy_target = int(np.clip(iy_cand, 1, max(1, ny - wsy)))
                if iy_target + wsy > ny:
                    continue

                band = grid[l0 : l0 + 4, iy_target : iy_target + wsy, :] if long_axis == 0 else grid[:, iy_target : iy_target + wsy, l0 : l0 + 4]
                side_occ = np.where(band.max(axis=(0, 1)) >= 0)[0] if long_axis == 0 else np.where(band.max(axis=(1, 2)) >= 0)[0]
                if len(side_occ) < 2:
                    wide_y0, wide_y1 = max(1, h_plates - 2), min(ny, h_plates + 3)
                    wide_band = grid[l0 : l0 + 4, wide_y0:wide_y1, :] if long_axis == 0 else grid[:, wide_y0:wide_y1, l0 : l0 + 4]
                    side_occ = np.where(wide_band.max(axis=(0, 1)) >= 0)[0] if long_axis == 0 else np.where(wide_band.max(axis=(1, 2)) >= 0)[0]
                    if len(side_occ) < 2:
                        continue

                s_min, s_max = int(side_occ.min()), int(side_occ.max())
                for side_idx, s_cands in enumerate(((s_min, min(side_len - 1, s_min + 1)), (s_max, max(0, s_max - 1)))):
                    if placed_sides[side_idx]:
                        continue
                    if mudguard_id is not None:
                        m_entry = catalog.parts[mudguard_id]
                        if long_axis == 2:
                            m_rot = ROT_90 if side_idx == 0 else ROT_270
                        else:
                            m_rot = ROT_0 if side_idx == 0 else ROT_180
                        m_occ, _ = _rotate_occupancy_and_slope(m_entry, m_rot)
                        _, m_sy, _ = m_occ.shape
                        m_iy = int(np.clip(h_plates + 2 - m_sy, 1, max(1, ny - m_sy)))
                        m_s = s_min if side_idx == 0 else max(0, s_max - 1)
                        mix0, miz0 = (l0, m_s) if long_axis == 0 else (m_s, l0)
                        placed = _try_place_arch(
                            m_entry, m_rot, m_occ, mix0, m_iy, miz0,
                            max(4, int(0.45 * m_occ.sum())),
                            target_consumed,
                            fender_band=band,
                        )
                        if placed is not None:
                            pass_placements.append(placed)
                            placed_sides[side_idx] = True
                    else:
                        for s_pos in s_cands:
                            ix0, iz0 = (l0, s_pos) if long_axis == 0 else (s_pos, l0)
                            placed = _try_place_arch(
                                arch_entry, arch_rot, arch_occ, ix0, iy_target, iz0,
                                max(3, int(0.45 * arch_occ.sum())),
                                target_consumed,
                                fender_band=band,
                            )
                            if placed is not None:
                                pass_placements.append(placed)
                                placed_sides[side_idx] = True
                                break
                if all(placed_sides):
                    break
        return pass_placements

    expected_count = len(stations) * 2
    if has_mudguard_hint:
        for mid in ("98282", "50745", "35789"):
            if mid not in catalog.parts:
                continue
            temp_consumed = consumed.copy()
            m_placements = _run_uniform_pass(temp_consumed, mudguard_id=mid)
            if len(m_placements) == expected_count:
                consumed[:] = temp_consumed
                return m_placements

    return _run_uniform_pass(consumed, mudguard_id=None)


def _fit_inverted_slopes(
    grid: np.ndarray,
    consumed: np.ndarray,
    catalog: LDrawCatalog,
) -> List[BrickPlacement]:
    """Fit catalog Inverted Slope parts onto overhanging lower bevels with solid support above."""
    nx, ny, nz = grid.shape
    if nx < 2 or ny < 3 or nz < 2:
        return []

    inv_entries = catalog.get_by_category("inverted_slope")
    if not inv_entries:
        return []

    inv_entries = sorted(
        inv_entries,
        key=lambda p: (
            p.span_stud_plate[0] * p.span_stud_plate[1] * p.span_stud_plate[2],
            max(p.span_stud_plate[0], p.span_stud_plate[2]),
            p.part_id,
        ),
        reverse=True,
    )

    rotated_variants: List[Tuple[LDrawPartEntry, Tuple[int, ...], np.ndarray, Tuple[int, int]]] = []
    for entry in inv_entries:
        for rot in ALL_Y_ROTATIONS:
            occ_rot, sdir = _rotate_occupancy_and_slope(entry, rot)
            if sdir is not None and not np.all(occ_rot):
                rotated_variants.append((entry, rot, occ_rot, sdir))

    from engine.ldraw_catalog import compute_part_ldraw_origin

    placements: List[BrickPlacement] = []
    for iy in range(ny - 2):
        for entry, rot, occ_rot, (sdx, sdz) in rotated_variants:
            wsx, wsy, wsz = occ_rot.shape
            if iy + wsy >= ny:
                continue
            # Avoid fragmenting lower chassis rails or upper hollow roofs with 1-stud-wide inverted slopes
            if min(wsx, wsz) == 1 and (iy < 2 or iy >= int(0.55 * ny) or (wsy == 2 and iy % 3 == 0)):
                continue
            empty_bevel = ~occ_rot
            bot_open = ~occ_rot[:, 0, :]
            for ix in range(nx - wsx + 1):
                for iz in range(nz - wsz + 1):
                    # Require solid support directly above the inverted slope top
                    if not np.all(grid[ix : ix + wsx, iy + wsy, iz : iz + wsz] >= 0):
                        continue
                    sub_grid = grid[ix : ix + wsx, iy : iy + wsy, iz : iz + wsz]
                    sub_cons = consumed[ix : ix + wsx, iy : iy + wsy, iz : iz + wsz]
                    if np.any(sub_cons & occ_rot):
                        continue
                    if np.any(sub_grid[empty_bevel] >= 0):
                        continue
                    # Require open air directly beneath the bottom bevel
                    if iy > 0 and np.any(grid[ix : ix + wsx, iy - 1, iz : iz + wsz][bot_open] >= 0):
                        continue
                    # Require exterior air open on the bevel side at the bottom layer
                    if sdz != 0:
                        ext_z = iz + (wsz if sdz > 0 else -1)
                        if 0 <= ext_z < nz and np.any(grid[ix : ix + wsx, iy, ext_z] >= 0):
                            continue
                    elif sdx != 0:
                        ext_x = ix + (wsx if sdx > 0 else -1)
                        if 0 <= ext_x < nx and np.any(grid[ext_x, iy, iz : iz + wsz] >= 0):
                            continue

                    occ_valid = (sub_grid >= 0) & occ_rot
                    if float(occ_valid.sum()) / float(occ_rot.sum()) < 0.90:
                        continue
                    if np.any(np.isin(sub_grid[occ_valid], _ACCENT_PROTECTED_COLORS)):
                        continue
                    colors = sub_grid[occ_valid]
                    u_cols, u_cnts = np.unique(colors, return_counts=True)
                    dom_idx = int(np.argmax(u_cnts))
                    if float(u_cnts[dom_idx]) / float(colors.size) < 0.85:
                        continue
                    dom_color = int(u_cols[dom_idx])

                    consumed[ix : ix + wsx, iy : iy + wsy, iz : iz + wsz] |= occ_valid
                    px, py, pz = compute_part_ldraw_origin(entry, (ix, iy, iz), grid.shape, rot)
                    placements.append(
                        BrickPlacement(
                            part_id=entry.part_id,
                            part_name=entry.part_name,
                            color_id=dom_color,
                            x=px,
                            y=py,
                            z=pz,
                            rotation_matrix=rot,
                            grid_pos=(ix, iy, iz),
                            span=(wsx, wsy, wsz),
                        )
                    )
    return placements


def _fit_wedge_plates(
    grid: np.ndarray,
    consumed: np.ndarray,
    catalog: LDrawCatalog,
) -> List[BrickPlacement]:
    """Fit catalog Wedge Plate (wing) parts onto 1-plate tapered horizontal edges."""
    nx, ny, nz = grid.shape
    if nx < 2 or ny < 2 or nz < 2:
        return []

    wedge_entries = catalog.get_by_category("wedge_plate")
    if not wedge_entries:
        return []

    wedge_entries = sorted(
        wedge_entries,
        key=lambda p: (
            p.span_stud_plate[0] * p.span_stud_plate[2],
            max(p.span_stud_plate[0], p.span_stud_plate[2]),
            p.part_id,
        ),
        reverse=True,
    )

    rotated_variants: List[Tuple[LDrawPartEntry, Tuple[int, ...], np.ndarray]] = []
    for entry in wedge_entries:
        for rot in ALL_Y_ROTATIONS:
            occ_rot, _ = _rotate_occupancy_and_slope(entry, rot)
            occ_2d = occ_rot[:, 0, :]
            if not np.all(occ_2d) and np.any(occ_2d):
                rotated_variants.append((entry, rot, occ_2d))

    from engine.ldraw_catalog import compute_part_ldraw_origin

    placements: List[BrickPlacement] = []
    for iy in range(1, ny):
        # Skip voxels belonging to an unconsumed aligned 3-plate brick starting at iy
        full_col = np.zeros((nx, nz), dtype=bool)
        if iy % 3 == 0 and iy + 2 < ny:
            full_col = (
                (grid[:, iy + 1, :] == grid[:, iy, :])
                & (grid[:, iy + 2, :] == grid[:, iy, :])
                & (~consumed[:, iy + 1, :])
                & (~consumed[:, iy + 2, :])
            )

        for entry, rot, occ_2d in rotated_variants:
            wsx, wsz = occ_2d.shape
            if wsx > nx or wsz > nz:
                continue
            empty_2d = ~occ_2d
            for ix in range(nx - wsx + 1):
                for iz in range(nz - wsz + 1):
                    sub_grid = grid[ix : ix + wsx, iy, iz : iz + wsz]
                    sub_cons = consumed[ix : ix + wsx, iy, iz : iz + wsz]
                    if np.any(sub_cons[occ_2d]) or np.any(full_col[ix : ix + wsx, iz : iz + wsz] & occ_2d):
                        continue
                    # Tapered geometry: occupied on wedge mask, empty air on cutout cells
                    if not np.all(sub_grid[occ_2d] >= 0) or np.any(sub_grid[empty_2d] >= 0):
                        continue
                    # Require support below and exposed top above the wedge plate
                    if not np.all(grid[ix : ix + wsx, iy - 1, iz : iz + wsz][occ_2d] >= 0):
                        continue
                    if iy + 1 < ny and np.any(grid[ix : ix + wsx, iy + 1, iz : iz + wsz][occ_2d] >= 0):
                        continue
                    patch_colors = sub_grid[occ_2d]
                    c0 = int(patch_colors[0])
                    if c0 in _ACCENT_PROTECTED_COLORS or not np.all(patch_colors == c0):
                        continue

                    consumed[ix : ix + wsx, iy, iz : iz + wsz] |= occ_2d
                    px, py, pz = compute_part_ldraw_origin(entry, (ix, iy, iz), grid.shape, rot)
                    placements.append(
                        BrickPlacement(
                            part_id=entry.part_id,
                            part_name=entry.part_name,
                            color_id=c0,
                            x=px,
                            y=py,
                            z=pz,
                            rotation_matrix=rot,
                            grid_pos=(ix, iy, iz),
                            span=(wsx, 1, wsz),
                        )
                    )
    return placements


def _fit_top_surface_tiles(
    grid: np.ndarray,
    consumed: np.ndarray,
    catalog: LDrawCatalog,
    semantic_hints: Sequence[Dict[str, Any]] = (),
) -> List[BrickPlacement]:
    """Convert exposed 1-plate horizontal top caps (>=1x2 and 2x2 corner) into smooth Tiles or Grilles."""
    nx, ny, nz = grid.shape
    if ny < 2:
        return []

    use_grille_roof = _use_grille_roof_tiles(semantic_hints, catalog)
    tile_entries = [
        p for p in catalog.get_by_category("tile", "corner_tile")
        if p.part_id != "2412b" and max(p.span_stud_plate[0], p.span_stud_plate[2]) >= 2
    ]
    if not tile_entries:
        return []

    # Sort strictly largest-first by footprint area so 1x8, 2x4, 2x3, 1x6, 1x4, 2x2 run before 1x3, 1x2
    tile_entries.sort(
        key=lambda p: (
            p.span_stud_plate[0] * p.span_stud_plate[2],
            max(p.span_stud_plate[0], p.span_stud_plate[2]),
            1 if p.category == "tile" else 0,
            p.part_id,
        ),
        reverse=True,
    )

    from engine.ldraw_catalog import compute_part_ldraw_origin

    placements: List[BrickPlacement] = []
    for iy in range(1, ny):
        # Candidate cells at layer iy: occupied, unconsumed, empty air directly above, solid support below
        layer_occ = (grid[:, iy, :] >= 0) & (~consumed[:, iy, :]) & (grid[:, iy - 1, :] >= 0)
        if iy + 1 < ny:
            layer_occ &= grid[:, iy + 1, :] < 0
        if int(layer_occ.sum()) < 2:
            continue

        # Also skip voxels belonging to an unconsumed aligned 3-plate brick starting at iy
        if iy % 3 == 0 and iy + 2 < ny:
            full_col = (
                (grid[:, iy + 1, :] == grid[:, iy, :])
                & (grid[:, iy + 2, :] == grid[:, iy, :])
                & (~consumed[:, iy + 1, :])
                & (~consumed[:, iy + 2, :])
            )
            layer_occ &= ~full_col

        for entry in tile_entries:
            sx0, _, sz0 = entry.span_stud_plate
            if entry.category == "corner_tile":
                rots: Tuple[Tuple[int, ...], ...] = ALL_Y_ROTATIONS
            elif sx0 == sz0:
                rots = (ROT_0,)
            else:
                rots = (ROT_0, ROT_90)
            for rot in rots:
                occ_rot, _ = _rotate_occupancy_and_slope(entry, rot)
                occ_2d = occ_rot[:, 0, :]
                wsx, wsz = occ_2d.shape
                if wsx > nx or wsz > nz:
                    continue
                for ix in range(nx - wsx + 1):
                    for iz in range(nz - wsz + 1):
                        if not np.all(layer_occ[ix : ix + wsx, iz : iz + wsz][occ_2d]):
                            continue
                        patch_colors = grid[ix : ix + wsx, iy, iz : iz + wsz][occ_2d]
                        c0 = int(patch_colors[0])
                        if not np.all(patch_colors == c0):
                            continue
                        if use_grille_roof and c0 in {0, 72} and iy >= int(0.65 * ny) and entry.part_id != "3069b":
                            # Defer dark upper roof caps to 1x2 slot so 2412b grilles fit cleanly
                            continue
                        chosen_entry = entry
                        if use_grille_roof and entry.part_id == "3069b" and c0 in {0, 72} and iy >= int(0.65 * ny):
                            chosen_entry = catalog.parts["2412b"]
                        layer_occ[ix : ix + wsx, iz : iz + wsz] &= ~occ_2d
                        consumed[ix : ix + wsx, iy, iz : iz + wsz] |= occ_2d
                        px, py, pz = compute_part_ldraw_origin(chosen_entry, (ix, iy, iz), grid.shape, rot)
                        placements.append(
                            BrickPlacement(
                                part_id=chosen_entry.part_id,
                                part_name=chosen_entry.part_name,
                                color_id=c0,
                                x=px,
                                y=py,
                                z=pz,
                                rotation_matrix=rot,
                                grid_pos=(ix, iy, iz),
                                span=(wsx, 1, wsz),
                            )
                        )

    return placements


def _carve_open_cockpit_behind_windscreen(
    grid: np.ndarray,
    consumed: np.ndarray,
    windscreen_placements: Sequence[BrickPlacement],
    semantic_hints: Sequence[Dict[str, Any]],
) -> None:
    """Carve an open cockpit recess behind a windscreen when no flat >=4x4 coupe roof covers it."""
    if not windscreen_placements or grid.ndim != 3:
        return
    nx, ny, nz = grid.shape
    long_axis = 0 if nx >= nz else 2
    long_len = nx if long_axis == 0 else nz
    side_len = nz if long_axis == 0 else nx
    if side_len < 8 or long_len < 12:
        return

    front_sign = _infer_longitudinal_front_sign(grid)
    if front_sign == 0:
        return
    ymax = _compute_longitudinal_ymax(grid)
    has_side_hint = any(
        str(h.get("view", "")).lower() in {"left", "right"}
        for h in semantic_hints
    )

    for ws in windscreen_placements:
        ix0, iy0, iz0 = ws.grid_pos
        wsx, wsy, wsz = ws.span
        l0, l_span = (ix0, wsx) if long_axis == 0 else (iz0, wsz)
        s0, s_span = (iz0, wsz) if long_axis == 0 else (ix0, wsx)
        if s_span < 3 or wsy < 3:
            continue

        rear_l = l0 if front_sign > 0 else (l0 + l_span - 1)
        l_indices = [
            rear_l - d * front_sign
            for d in range(1, 5)
            if 0 <= rear_l - d * front_sign < long_len
        ]
        if len(l_indices) < 2:
            continue

        s_in0, s_in1 = s0 + 1, s0 + s_span - 1
        y_top = min(ny, iy0 + wsy)
        y_carve0 = iy0 + 2
        if s_in1 <= s_in0 or y_carve0 >= y_top:
            continue

        # Preserve enclosed coupe roofs: >=4 longitudinal studs with flat >=4-stud dark {0, 72} roof cap
        roof_y0 = max(0, y_top - 1)
        roof_y1 = min(ny, y_top + 1)
        flat_roof_cols = 0
        roof_ys: List[float] = []
        for l_idx in l_indices:
            col_slice = grid[l_idx, roof_y0:roof_y1, s0 : s0 + s_span] if long_axis == 0 else grid[s0 : s0 + s_span, roof_y0:roof_y1, l_idx]
            dark_lat = int(np.any(np.isin(col_slice, (0, 72)), axis=0 if long_axis == 2 else 1).sum())
            if dark_lat >= 4:
                flat_roof_cols += 1
            if not np.isnan(ymax[l_idx]):
                roof_ys.append(float(ymax[l_idx]))
        if flat_roof_cols >= 4 and len(roof_ys) >= 4 and (max(roof_ys) - min(roof_ys)) <= 0.5:
            continue

        # Verify side door/fender flanks exist on both sides of the cockpit
        flank_lo = max(0, s0 - 1)
        flank_hi = min(side_len - 1, s0 + s_span)
        y_flank1 = min(ny, iy0 + 2)
        has_flank_lo = False
        has_flank_hi = False
        has_dip = has_side_hint
        for l_idx in l_indices:
            if long_axis == 0:
                if np.any(grid[l_idx, iy0:y_flank1, s0] >= 0) or np.any(grid[l_idx, iy0:y_flank1, flank_lo] >= 0):
                    has_flank_lo = True
                if np.any(grid[l_idx, iy0:y_flank1, s0 + s_span - 1] >= 0) or np.any(grid[l_idx, iy0:y_flank1, flank_hi] >= 0):
                    has_flank_hi = True
            else:
                if np.any(grid[s0, iy0:y_flank1, l_idx] >= 0) or np.any(grid[flank_lo, iy0:y_flank1, l_idx] >= 0):
                    has_flank_lo = True
                if np.any(grid[s0 + s_span - 1, iy0:y_flank1, l_idx] >= 0) or np.any(grid[flank_hi, iy0:y_flank1, l_idx] >= 0):
                    has_flank_hi = True
            if not np.isnan(ymax[l_idx]) and ymax[l_idx] < y_top:
                has_dip = True

        if not (has_flank_lo and has_flank_hi and has_dip):
            continue

        # Carve inner upper cockpit recess [y_carve0 : y_top]
        for l_idx in l_indices:
            if long_axis == 0:
                inner = grid[l_idx, iy0 + 1 : y_top, s_in0:s_in1]
                if np.any(inner >= 0):
                    consumed[l_idx, y_carve0:y_top, s_in0:s_in1] = True
            else:
                inner = grid[s_in0:s_in1, iy0 + 1 : y_top, l_idx]
                if np.any(inner >= 0):
                    consumed[s_in0:s_in1, y_carve0:y_top, l_idx] = True


def _fit_accent_round_parts(
    grid: np.ndarray,
    consumed: np.ndarray,
    catalog: LDrawCatalog,
) -> List[BrickPlacement]:
    """Place 98138 (Round Tile 1x1) or 4073 (Round Plate 1x1) on exposed front/rear accent voxels."""
    from engine.ldraw_catalog import compute_part_ldraw_origin

    has_tile = "98138" in catalog.parts
    has_plate = "4073" in catalog.parts
    if not has_tile and not has_plate:
        return []

    nx, ny, nz = grid.shape
    long_axis = 0 if nx >= nz else 2
    placements: List[BrickPlacement] = []

    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                if consumed[ix, iy, iz]:
                    continue
                cid = int(grid[ix, iy, iz])
                if cid not in {4, 47, 71}:
                    continue

                # Check if exposed on front/rear outer face along longitudinal axis
                if long_axis == 2:
                    is_outer_face = (iz == 0 or grid[ix, iy, iz - 1] < 0) or (iz == nz - 1 or grid[ix, iy, iz + 1] < 0)
                else:
                    is_outer_face = (ix == 0 or grid[ix - 1, iy, iz] < 0) or (ix == nx - 1 or grid[ix + 1, iy, iz] < 0)
                if not is_outer_face:
                    continue

                # Only convert compact 1x1/1x2 accent clusters (taillight 4, headlight 47, exhaust 71),
                # never large same-color body panels or spheres.
                if cid == 71 and iy > max(2, ny // 3):
                    continue
                x0, x1 = max(0, ix - 1), min(nx, ix + 2)
                y0, y1 = max(0, iy - 1), min(ny, iy + 2)
                z0, z1 = max(0, iz - 1), min(nz, iz + 2)
                if int((grid[x0:x1, y0:y1, z0:z1] == cid).sum()) > 4:
                    continue

                top_open = (iy + 1 >= ny) or (grid[ix, iy + 1, iz] < 0)
                if cid == 71 and has_plate:
                    entry = catalog.parts["4073"]
                elif top_open and has_tile:
                    entry = catalog.parts["98138"]
                elif has_plate:
                    entry = catalog.parts["4073"]
                else:
                    entry = catalog.parts["98138"]

                consumed[ix, iy, iz] = True
                px, py, pz = compute_part_ldraw_origin(entry, (ix, iy, iz), grid.shape, ROT_0)
                placements.append(
                    BrickPlacement(
                        part_id=entry.part_id,
                        part_name=entry.part_name,
                        color_id=cid,
                        x=px,
                        y=py,
                        z=pz,
                        rotation_matrix=ROT_0,
                        grid_pos=(ix, iy, iz),
                        span=(1, 1, 1),
                    )
                )

    return placements


def fit_specialized_parts(
    voxel_grid: np.ndarray,
    semantic_hints: Optional[Sequence[Dict[str, Any]]] = None,
    allow_plates: bool = True,
    catalog: Optional[LDrawCatalog] = None,
) -> FitResult:
    """Fit open LEGO catalog parts (Wheels, Arches, Windscreens, Inverted Slopes, Slopes, Wedge Plates, Tiles) before brick merging."""
    grid = np.asarray(voxel_grid, dtype=np.int32).copy()
    if semantic_hints:
        grid = _apply_detail_color_hints(grid, semantic_hints)

    consumed = grid < 0
    placements: List[BrickPlacement] = []
    if grid.ndim != 3 or grid.size == 0:
        return FitResult(grid=grid, consumed=consumed, placements=placements)

    cat = catalog or get_default_catalog()
    hint_stats: Dict[str, Any] = {}

    if allow_plates:
        placements.extend(_fit_wheels_and_tires(grid, consumed, semantic_hints or (), cat))
        placements.extend(_fit_arches_over_wheels(grid, consumed, semantic_hints or (), cat))
        trans_grid = _apply_transparent_hints(grid, semantic_hints) if semantic_hints else grid
        ws_placements = _fit_windscreens(trans_grid, consumed, cat)
        placements.extend(ws_placements)
        _carve_open_cockpit_behind_windscreen(grid, consumed, ws_placements, semantic_hints or ())
        if semantic_hints:
            from engine.hint_assembler import assemble_from_hints

            hint_placements, hint_stats = assemble_from_hints(grid, consumed, semantic_hints, cat)
            placements.extend(hint_placements)
        placements.extend(_fit_inverted_slopes(grid, consumed, cat))
        placements.extend(_fit_exterior_slopes(grid, consumed, cat, semantic_hints or ()))
        placements.extend(_fit_wedge_plates(grid, consumed, cat))
        placements.extend(_fit_accent_round_parts(grid, consumed, cat))
        placements.extend(_fit_top_surface_tiles(grid, consumed, cat, semantic_hints or ()))

    return FitResult(grid=grid, consumed=consumed, placements=placements, hint_stats=hint_stats)
