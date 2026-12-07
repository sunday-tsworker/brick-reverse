"""Refine DINOv2 region hints with Brickognize predictions (opt-in, fail-soft).

Flow: crop each (prioritised) hint region from its view image -> Brickognize -> BrickLink id ->
LDraw id -> plausibility filter -> fuse with DINOv2 candidates -> accept only if score and margin pass.
"""
from __future__ import annotations

import io
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import brickognize_client as bc  # noqa: E402

try:  # owned by the parallel package (R5); optional here
    from part_id_map import bricklink_to_ldraw as _bricklink_to_ldraw  # type: ignore  # noqa: E402
except ImportError:
    _bricklink_to_ldraw = None

logger = logging.getLogger(__name__)

LDRAW_PARTS_DIR = _HERE.parent / "frontend" / "public" / "ldraw" / "parts"
MIN_CROP_PX = 48
MIN_AREA_RATIO = 0.004
MODEL_STUDS_WIDE = 8.0
MODEL_STUDS_LONG = 24.0
MODEL_STUDS_HIGH = 6.0

# BrickLink color name -> LDraw color id (common car colours only; optional hint)
_COLOR_NAME_TO_LDRAW = {
    "black": 0, "blue": 1, "green": 2, "dark turquoise": 3, "red": 4, "dark pink": 5, "brown": 6,
    "light gray": 7, "light bluish gray": 71, "gray": 7, "dark gray": 8, "dark bluish gray": 72,
    "light blue": 9, "bright green": 10, "light turquoise": 11, "salmon": 12, "pink": 13,
    "yellow": 14, "white": 15, "tan": 19, "light yellow": 18, "orange": 25, "dark red": 320,
    "dark blue": 272, "dark green": 288, "dark tan": 28, "reddish brown": 70, "lime": 27,
    "trans-clear": 47, "trans-black": 40, "trans-red": 36, "trans-light blue": 43,
    "trans-yellow": 46, "trans-orange": 57, "trans-green": 34, "trans-dark blue": 33,
}


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def enabled() -> bool:
    return os.environ.get("BRICK_USE_BRICKOGNIZE", "false").strip().lower() in {"1", "true", "yes", "on"}


def to_ldraw_id(bricklink_id: str) -> Optional[str]:
    """BrickLink id -> LDraw id (None if unknown)."""
    bid = str(bricklink_id).strip()
    if not bid:
        return None
    if _bricklink_to_ldraw is not None:
        try:
            mapped = _bricklink_to_ldraw(bid)
            if mapped:
                return str(mapped)
        except Exception:
            pass
    if (LDRAW_PARTS_DIR / f"{bid}.dat").is_file():
        return bid
    return None


_SIZE_RE = re.compile(r"(?<![/\d.])(\d+)\s+x\s+(\d+)(?!\s*/)")
_size_cache: Dict[str, Optional[Tuple[int, int]]] = {}


def part_footprint(ldraw_id: str) -> Optional[Tuple[int, int]]:
    """(long, short) stud footprint parsed from the .dat title ('Brick 2 x 4'); None if not a plain NxM part."""
    if ldraw_id in _size_cache:
        return _size_cache[ldraw_id]
    res: Optional[Tuple[int, int]] = None
    try:
        with open(LDRAW_PARTS_DIR / f"{ldraw_id}.dat", "r", encoding='utf-8', errors="ignore") as fh:
            title = fh.readline().lstrip("0").strip()
        if not re.search(r"tyre|tire|wheel|dish|cylinder|cone|round|dome", title, re.I):
            m = _SIZE_RE.search(title)
            if m:
                a, b = int(m.group(1)), int(m.group(2))
                res = (max(a, b), min(a, b))
    except OSError:
        pass
    _size_cache[ldraw_id] = res
    return res


def is_plausible(ldraw_id: str, hint: Dict[str, Any]) -> bool:
    """Reject parts whose stud footprint is far larger than the region can hold."""
    fp = part_footprint(ldraw_id)
    if fp is None:
        return True
    view = str(hint.get("view", "unknown"))
    horiz = MODEL_STUDS_WIDE if view in {"front", "back"} else MODEL_STUDS_LONG
    u_sp = float(hint.get("u_span", 0.2))
    v_sp = float(hint.get("v_span", 0.2))
    allowed = max(u_sp * horiz, v_sp * MODEL_STUDS_HIGH) + 1.5
    return fp[0] <= allowed and fp[1] <= MODEL_STUDS_WIDE


def crop_region(
    img: Image.Image,
    hint: Dict[str, Any],
    foreground_fn: Callable[[Image.Image], Tuple[Any, Tuple[int, int, int, int]]],
    pad: float = 0.12,
    out_size: int = 256,
) -> Optional[bytes]:
    """PNG bytes of the region on white, square padded; None if smaller than MIN_CROP_PX."""
    _, (x0, y0, x1, y1) = foreground_fn(img)
    bw, bh = max(x1 - x0, 1), max(y1 - y0, 1)
    cx = x0 + float(hint["u_center"]) * bw
    cy = y1 - float(hint["v_center"]) * bh
    w = float(hint["u_span"]) * bw
    h = float(hint["v_span"]) * bh
    if min(w, h) < MIN_CROP_PX * 0.5 or max(w, h) < MIN_CROP_PX:
        return None
    side = max(w, h) * (1.0 + 2.0 * pad)
    box = (int(round(cx - side / 2)), int(round(cy - side / 2)), int(round(cx + side / 2)), int(round(cy + side / 2)))
    piece = img.convert("RGBA").crop(box)  # crop pads out-of-image areas with transparent
    canvas = Image.new("RGBA", piece.size, (255, 255, 255, 255))
    canvas.alpha_composite(piece)
    out = canvas.convert("RGB").resize((out_size, out_size), Image.LANCZOS)
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


def _color_id(resp: Dict[str, Any]) -> Optional[int]:
    for key in ("colors", "candidate_colors", "items_colors", "predicted_colors"):
        cols = resp.get(key)
        if isinstance(cols, list) and cols and isinstance(cols[0], dict):
            best = max(cols, key=lambda c: float(c.get("score", 0.0) or 0.0))
            if float(best.get("score", 0.0) or 0.0) < 0.5:
                return None
            name = str(best.get("name", "")).strip().lower()
            return _COLOR_NAME_TO_LDRAW.get(name)
    return None


def brick_candidates(resp: Optional[Dict[str, Any]], hint: Dict[str, Any], top_k: int = 5) -> List[Dict[str, Any]]:
    """Response -> [{part_id (LDraw), score}] sorted desc, mapped and plausibility-filtered."""
    out: Dict[str, float] = {}
    for it in (resp or {}).get("items", []) or []:
        try:
            ld = to_ldraw_id(str(it.get("id", "")))
            sc = float(it.get("score", 0.0))
        except (TypeError, ValueError, AttributeError):
            continue
        if not ld or not is_plausible(ld, hint):
            continue
        out[ld] = max(out.get(ld, 0.0), sc)
    ranked = sorted(out.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return [{"part_id": p, "score": round(s, 4)} for p, s in ranked]


def fuse(
    hint: Dict[str, Any], brick: List[Dict[str, Any]], weight: float, accept_score: float, accept_margin: float, top_k: int = 5
) -> Dict[str, Any]:
    """Return an updated copy of ``hint`` with fused candidates. Pure function (no I/O)."""
    new = dict(hint)
    dino = [dict(c) for c in (hint.get("candidates") or [])]
    if not brick or brick[0]["score"] < 0.5:
        new.setdefault("source", "dinov2")
        return new
    if not dino and hint.get("matched_part_id"):
        dino = [{"part_id": str(hint["matched_part_id"]), "score": float(hint.get("visual_similarity", 0.0))}]
    d_map = {str(c["part_id"]): float(c["score"]) for c in dino}
    b_map = {c["part_id"]: float(c["score"]) for c in brick}
    d_floor = min(d_map.values()) if d_map else 0.0
    fused: List[Tuple[str, float]] = []
    for pid in set(d_map) | set(b_map):
        d = d_map.get(pid, d_floor)
        b = b_map.get(pid, 0.0)
        fused.append((pid, (1.0 - weight) * d + weight * b))
    fused.sort(key=lambda kv: kv[1], reverse=True)
    fused = fused[:top_k]
    new["candidates"] = [{"part_id": p, "score": round(s, 4)} for p, s in fused]
    top_id, top_s = fused[0]
    margin = top_s - fused[1][1] if len(fused) > 1 else 1.0
    in_d, in_b = top_id in d_map, top_id in b_map
    new["source"] = "fused" if (in_d and in_b) else ("brickognize" if in_b else "dinov2")
    if top_s >= accept_score and margin >= accept_margin:
        new["matched_part_id"] = top_id
        new["uncertain"] = False
        new["visual_similarity"] = round(top_s, 4)
    else:
        new["uncertain"] = True
        if hint.get("uncertain", True):
            new["matched_part_id"] = hint.get("matched_part_id")
    return new


def _priority(h: Dict[str, Any]) -> Tuple[int, float]:
    return (0 if h.get("uncertain") else 1, -float(h.get("area_ratio", 0.0)))


def refine_hints(
    hints: List[Dict[str, Any]],
    image_paths: Sequence[str],
    views: Optional[Sequence[str]],
    foreground_fn: Callable[[Image.Image], Tuple[Any, Tuple[int, int, int, int]]],
    view_norm_fn: Callable[[Optional[str]], str],
    stats: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Return refined hints (same length/order). On any failure the original hints are returned."""
    if not hints or not image_paths:
        return hints
    t0 = time.monotonic()
    deadline = t0 + _env_float("BRICK_BRICKOGNIZE_TIME_BUDGET_S", 20.0)
    max_crops = _env_int("BRICK_BRICKOGNIZE_MAX_CROPS", 40)
    weight = min(max(_env_float("BRICKOGNIZE_WEIGHT", 0.6), 0.0), 1.0)
    accept = _env_float("BRICKOGNIZE_ACCEPT_SCORE", 0.6)
    margin = _env_float("BRICKOGNIZE_ACCEPT_MARGIN", 0.05)

    images: Dict[str, Image.Image] = {}
    for idx, p in enumerate(image_paths):
        label = view_norm_fn(views[idx] if views and idx < len(views) else None)
        if label in images or not Path(p).is_file():
            continue
        try:
            with Image.open(p) as raw:
                images[label] = ImageOps.exif_transpose(raw).convert("RGBA")
        except Exception:
            continue

    order = sorted(
        (i for i, h in enumerate(hints) if float(h.get("area_ratio", 0.0)) >= MIN_AREA_RATIO and h.get("view") in images),
        key=lambda i: _priority(hints[i]),
    )
    crops: List[Tuple[int, bytes]] = []
    for i in order:
        if len(crops) >= max_crops:
            break
        try:
            data = crop_region(images[hints[i]["view"]], hints[i], foreground_fn)
        except Exception:
            data = None
        if data:
            crops.append((i, data))
    if not crops:
        return hints

    responses = bc.predict_parts([d for _, d in crops], top_k=5, predict_color=True, deadline=deadline)
    out = list(hints)
    n_ok = n_top = n_acc = 0
    for (i, _), resp in zip(crops, responses):
        if resp is None:
            continue
        n_ok += 1
        cands = brick_candidates(resp, hints[i])
        if cands and cands[0]["score"] >= 0.5:
            n_top += 1
        new = fuse(hints[i], cands, weight, accept, margin)
        if hints[i].get("uncertain") and not new.get("uncertain"):
            n_acc += 1
        col = _color_id(resp)
        if col is not None and "lego_color_id" not in new and not new.get("uncertain"):
            new["lego_color_id"] = col
        out[i] = new
    if stats is not None:
        stats.update(hint_idx=[i for i, _ in crops], responses=responses)
        stats.update(crops=len(crops), answered=n_ok, top_ge_05=n_top, newly_accepted=n_acc, seconds=round(time.monotonic() - t0, 2))
    logger.info("Brickognize: %d crops, %d answered, %d top>=0.5, %d newly accepted, %.1fs",
                len(crops), n_ok, n_top, n_acc, time.monotonic() - t0)
    return out
