"""Instance-level LEGO part recognition using SlimSAM segmentation + DINOv2 LDraw retrieval."""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_DINOV2_MODEL = "facebook/dinov2-small"
DEFAULT_SAM_MODEL = "Zigeng/SlimSAM-uniform-50"
INDEX_CACHE_DIR = Path.home() / ".cache" / "brick-reverse-ai"
# Uncertainty defaults (env: RECOG_UNCERTAIN_SCORE, RECOG_UNCERTAIN_MARGIN, RECOG_TOP_K).
DEFAULT_UNCERTAIN_SCORE = 0.55
DEFAULT_UNCERTAIN_MARGIN = 0.01
DEFAULT_TOP_K = 5
_RENDER_ANGLES: Tuple[Tuple[float, float], ...] = (
    (0.0, 15.0),
    (35.0, 22.0),
    (90.0, 15.0),
    (145.0, 22.0),
)

_MODEL_CACHE: Dict[str, Any] = {}
_INDEX_CACHE: Optional[Tuple[str, Tuple[str, ...], Tuple[str, ...], np.ndarray]] = None


def _select_device(torch_mod: Any) -> str:
    if hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available():
        return "mps"
    if torch_mod.cuda.is_available():
        return "cuda"
    return "cpu"


def _load_dinov2(model_id: str, device: str = "cpu") -> Tuple[Any, Any]:
    key = f"dino:{model_id}:{device}"
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    from transformers import AutoImageProcessor, AutoModel

    allow_remote = os.environ.get("ALLOW_REMOTE_VISION_MODELS", "false").strip().lower() in {"1", "true", "yes"}
    try:
        proc = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
        model = AutoModel.from_pretrained(model_id, local_files_only=True)
    except Exception:
        if not allow_remote:
            raise
        proc = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id)
    model.eval()
    try:
        model = model.to(device)
    except Exception:
        model = model.to("cpu")
    _MODEL_CACHE[key] = (proc, model)
    return proc, model


def _load_sam(model_id: str, device: str = "cpu") -> Tuple[Any, Any]:
    key = f"sam:{model_id}:{device}"
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    from transformers import SamModel, SamProcessor

    allow_remote = os.environ.get("ALLOW_REMOTE_VISION_MODELS", "false").strip().lower() in {"1", "true", "yes"}
    try:
        proc = SamProcessor.from_pretrained(model_id, local_files_only=True)
        model = SamModel.from_pretrained(model_id, local_files_only=True)
    except Exception:
        if not allow_remote:
            raise
        proc = SamProcessor.from_pretrained(model_id)
        model = SamModel.from_pretrained(model_id)
    model.eval()
    try:
        model = model.to(device)
    except Exception:
        model = model.to("cpu")
    _MODEL_CACHE[key] = (proc, model)
    return proc, model


def _pool_module() -> Any:
    """Load part_reference_pool from the sibling file (works with file-path loaded modules too)."""
    mod = sys.modules.get("part_reference_pool")
    if mod is not None:
        return mod
    import importlib.util

    path = Path(__file__).resolve().parent / "part_reference_pool.py"
    spec = importlib.util.spec_from_file_location("part_reference_pool", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["part_reference_pool"] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _resolve_dino_id(default: str = DEFAULT_DINOV2_MODEL) -> str:
    """DINOV2_MODEL (new) or DINOV2_MODEL_ID (legacy) override the default dinov2-small."""
    for key in ("DINOV2_MODEL", "DINOV2_MODEL_ID"):
        val = os.environ.get(key, "").strip()
        if val:
            return val
    return default


PRIOR_FILE = Path(os.path.expanduser("~/.cache/brick-reverse-ai/rebrickable/speed_champions_part_prior.json"))
PRIOR_POOL_TOP_N = 300
_PRIOR_CACHE: Optional[Dict[str, Dict[str, float]]] = None


def _load_part_prior() -> Dict[str, Dict[str, float]]:
    """Speed Champions part prior {ldraw_id: {sets, qty}} (empty when absent/disabled)."""
    global _PRIOR_CACHE
    if os.environ.get("PART_POOL_PRIOR", "1").strip().lower() in {"0", "false", "no"}:
        return {}
    if _PRIOR_CACHE is None:
        try:
            import json

            data = json.loads(PRIOR_FILE.read_text(encoding="utf-8"))
            _PRIOR_CACHE = {str(k): dict(v) for k, v in (data.get("parts") or {}).items()}
        except (OSError, ValueError, AttributeError, TypeError):
            _PRIOR_CACHE = {}
    return _PRIOR_CACHE


def _prior_pool_ids(ldraw_dir: Path, top_n: int = PRIOR_POOL_TOP_N) -> List[str]:
    """Most frequent prior parts that have a .dat on disk (deterministic order)."""
    prior = _load_part_prior()
    ranked = sorted(prior.items(), key=lambda kv: (-kv[1].get("sets", 0), -kv[1].get("qty", 0), kv[0]))
    parts_dir = Path(ldraw_dir) / "parts"
    return [pid for pid, _ in ranked if (parts_dir / f"{pid}.dat").is_file()][:top_n]


def _prior_category(pool: Any, pid: str, ldraw_dir: Path) -> str:
    try:
        return pool.categorize_name(pool._first_name(Path(ldraw_dir) / "parts" / f"{pid}.dat")) or "other"
    except Exception:
        return "other"


def get_part_prior_weight(part_id: str) -> float:
    """Re-ranking boost in [0, RECOG_PRIOR_WEIGHT] from Speed Champions set frequency; 0 when prior unavailable."""
    prior = _load_part_prior()
    entry = prior.get(str(part_id))
    if not entry:
        return 0.0
    try:
        w = float(os.environ.get("RECOG_PRIOR_WEIGHT", "0.07"))
    except ValueError:
        w = 0.07
    top = max((v.get("sets", 0) for v in prior.values()), default=0)
    if top <= 0 or w <= 0:
        return 0.0
    return float(w * (entry.get("sets", 0) / top) ** 0.5)


def build_or_load_ldraw_reference_index(
    dino_model_id: str = DEFAULT_DINOV2_MODEL,
) -> Tuple[Tuple[str, ...], Tuple[str, ...], np.ndarray]:
    """Build or load cached DINOv2 embeddings of the recognition pool (car-relevant LDraw parts, coloured renders).

    Returns (part_ids, categories, embeddings) with one row per (part, render view); rows of a part are contiguous.
    The pool is independent from the engine fitting catalog (catalog parts are always included).
    """
    global _INDEX_CACHE
    from engine.ldraw_catalog import (
        DEFAULT_LDRAW_DIR,
        get_default_catalog,
        parse_ldraw_part_triangles,
    )

    dino_model_id = _resolve_dino_id(dino_model_id)
    pool = _pool_module()
    catalog = get_default_catalog()
    selected = pool.select_pool_parts(DEFAULT_LDRAW_DIR)
    cat_of: Dict[str, str] = {pid: cat for pid, cat, _ in selected}
    for pid, entry in catalog.parts.items():
        cat_of[pid] = entry.category
    for pid in ("3001", "3003", "3004"):
        cat_of.setdefault(pid, "brick")
    for pid in _prior_pool_ids(DEFAULT_LDRAW_DIR):
        cat_of.setdefault(pid, _prior_category(pool, pid, DEFAULT_LDRAW_DIR))
    wheel_pairs = {w.tire_id: w for w in catalog.wheels}
    for tid in wheel_pairs:
        cat_of[tid] = "wheel"
    ordered_ids = sorted(cat_of)
    sig_hash = pool.pool_signature(
        dino_model_id,
        [f"{i}:{cat_of[i]}" for i in ordered_ids] + [f"{w.rim_id}" for w in wheel_pairs.values()],
    )

    if _INDEX_CACHE is not None and _INDEX_CACHE[0] == sig_hash:
        return _INDEX_CACHE[1], _INDEX_CACHE[2], _INDEX_CACHE[3]

    cache_file = INDEX_CACHE_DIR / f"ldraw_dinov2_pool_{sig_hash}.npz"
    if cache_file.is_file():
        try:
            data = np.load(cache_file, allow_pickle=False)
            pids = tuple(str(x) for x in data["part_ids"].tolist())
            cats = tuple(str(x) for x in data["categories"].tolist())
            embs = np.asarray(data["embeddings"], dtype=np.float32)
            _INDEX_CACHE = (sig_hash, pids, cats, embs)
            return pids, cats, embs
        except Exception as exc:
            logger.debug("Rebuilding reference pool index cache (%s)", exc)

    t0 = time.time()
    import torch

    device = _select_device(torch)
    proc, model = _load_dinov2(dino_model_id, device=device)
    entries: List[Tuple[str, str, Optional[np.ndarray]]] = []
    logger.info("Reference pool: parsing geometry for %d parts", len(ordered_ids))
    for pid in ordered_ids:
        tris = parse_ldraw_part_triangles(f"{pid}.dat", DEFAULT_LDRAW_DIR)
        if pid in wheel_pairs and tris is not None:
            r_tris = parse_ldraw_part_triangles(f"{wheel_pairs[pid].rim_id}.dat", DEFAULT_LDRAW_DIR)
            if r_tris is not None:
                tris = np.vstack([tris, r_tris])
        entries.append((pid, cat_of[pid], tris))
    logger.info("Reference pool: geometry parsed in %.0fs; rendering + embedding", time.time() - t0)
    try:
        pids_t, cats_t, embs = pool.build_pool_embeddings(entries, sig_hash, proc, model, device=device)
    except Exception as exc:
        if device == "cpu":
            raise
        logger.warning("Pool embedding on %s failed (%s); retrying on cpu", device, exc)
        proc, model = _load_dinov2(dino_model_id, device="cpu")
        pids_t, cats_t, embs = pool.build_pool_embeddings(entries, sig_hash, proc, model, device="cpu")

    try:
        INDEX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_file, part_ids=np.array(pids_t), categories=np.array(cats_t), embeddings=embs)
    except Exception as exc:
        logger.debug("Could not persist reference pool index cache: %s", exc)
    logger.info("Reference pool built: %d parts, %d rows, %.0fs", len(set(pids_t)), len(pids_t), time.time() - t0)
    _INDEX_CACHE = (sig_hash, pids_t, cats_t, embs)
    return pids_t, cats_t, embs


def _collapse_by_part(
    sims: np.ndarray, pids: Sequence[str], cats: Sequence[str]
) -> Tuple[np.ndarray, List[str], List[str]]:
    """Max-pool view rows into one score per part (rows of a part are contiguous). sims: (n, rows)."""
    starts = [0]
    for i in range(1, len(pids)):
        if pids[i] != pids[i - 1]:
            starts.append(i)
    idx = np.asarray(starts, dtype=np.int64)
    pooled = np.maximum.reduceat(sims, idx, axis=-1)
    return pooled, [str(pids[i]) for i in starts], [str(cats[i]) for i in starts]


def _uncertainty_thresholds() -> Tuple[float, float]:
    """(min_top_score, min_margin); env RECOG_UNCERTAIN_SCORE / RECOG_UNCERTAIN_MARGIN."""
    try:
        t = float(os.environ.get("RECOG_UNCERTAIN_SCORE", DEFAULT_UNCERTAIN_SCORE))
    except ValueError:
        t = DEFAULT_UNCERTAIN_SCORE
    try:
        m = float(os.environ.get("RECOG_UNCERTAIN_MARGIN", DEFAULT_UNCERTAIN_MARGIN))
    except ValueError:
        m = DEFAULT_UNCERTAIN_MARGIN
    return t, m


def _candidates_and_uncertainty(
    sim_row: np.ndarray, pids: Sequence[str], top_sim: float, chosen: Optional[str]
) -> Tuple[List[Dict[str, Any]], bool]:
    """Top-K candidates (per part) and whether the choice is uncertain (low score or small margin)."""
    try:
        k = max(1, int(os.environ.get("RECOG_TOP_K", DEFAULT_TOP_K)))
    except ValueError:
        k = DEFAULT_TOP_K
    order = np.argsort(sim_row)[::-1][:k]
    cands = [{"part_id": str(pids[int(i)]), "score": round(float(sim_row[int(i)]), 4)} for i in order]
    min_score, min_margin = _uncertainty_thresholds()
    others = [c["score"] for c in cands if c["part_id"] != chosen]
    margin = (top_sim - others[0]) if others else 1.0
    return cands, bool(top_sim < min_score or margin < min_margin)


_COMPACT_WHEEL_IDS = frozenset({"11209", "58090", "50951"})
_OVERSIZED_WHEEL_ID = "6581"
_GRILLE_PART_ID = "2412b"


def _map_catalog_cat_to_semantic(cat: str, avg_luma: float, v_c: float = 1.0) -> str:
    if cat == "wheel":
        return "wheel"
    if cat == "windscreen" and avg_luma < 145.0 and v_c >= 0.44:
        return "transparent"
    return cat


def _grille_score_window(
    gray: np.ndarray,
    dark_neutral: np.ndarray,
) -> float:
    if int(dark_neutral.sum()) < 24:
        return 0.0
    scores: List[float] = []
    # Multi-scale 1-px diffs + sign reversals at step 1..6 (captures 2-7 px ribbed LEGO grille ridges)
    dx = gray[:, 1:] - gray[:, :-1]
    mx = dark_neutral[:, 1:] & dark_neutral[:, :-1]
    for step in range(1, 7):
        if mx.shape[1] > step and mx[:, step:].any():
            rev_x = (
                mx[:, step:]
                & mx[:, :-step]
                & (dx[:, step:] * dx[:, :-step] < -20.0)
                & (np.abs(dx[:, step:]) >= 5.0)
            )
            scores.append(float(rev_x.sum()) / float(max(int(mx[:, step:].sum()), 1)))

    dy = gray[1:, :] - gray[:-1, :]
    my = dark_neutral[1:, :] & dark_neutral[:-1, :]
    for step in range(1, 7):
        if my.shape[0] > step and my[step:, :].any():
            rev_y = (
                my[step:, :]
                & my[:-step, :]
                & (dy[step:, :] * dy[:-step, :] < -20.0)
                & (np.abs(dy[step:, :]) >= 5.0)
            )
            scores.append(float(rev_y.sum()) / float(max(int(my[step:, :].sum()), 1)))

    return max(scores) if scores else 0.0


def _compute_grille_score(crop_arr: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Measure repeating high-frequency dark-neutral stripe gradient on a crop."""
    if crop_arr.ndim != 3 or crop_arr.shape[0] < 6 or crop_arr.shape[1] < 6:
        return 0.0
    rgb = crop_arr.astype(np.float32)
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    chroma = np.max(rgb, axis=2) - np.min(rgb, axis=2)
    if mask is None:
        valid = gray < 248.0
    else:
        valid = np.asarray(mask, dtype=bool)
    dark_neutral = valid & (gray < 145.0) & (chroma < 35.0)
    if int(dark_neutral.sum()) < 24:
        return 0.0

    best = _grille_score_window(gray, dark_neutral)
    h, w = gray.shape
    # Also scan 2x2 sub-blocks so roof grilles merged with smooth windshields still register
    if h >= 24 and w >= 24:
        hy, hx = h // 2, w // 2
        for y0, y1 in ((0, hy), (hy, h)):
            for x0, x1 in ((0, hx), (hx, w)):
                sub_dn = dark_neutral[y0:y1, x0:x1]
                if int(sub_dn.sum()) >= 48:
                    best = max(best, _grille_score_window(gray[y0:y1, x0:x1], sub_dn))
    return best


def _unpack_crop_meta(meta: Any) -> Tuple[float, float, float, float, float, float, float, float, float]:
    """Normalize crop metadata from tuple or dict into (u_c, v_c, u_sp, v_sp, sam_sc, area_r, avg_luma, grille_score, dark_core_v_span)."""
    if isinstance(meta, dict):
        u_c = float(meta.get("u_center", meta.get("u_c", 0.5)))
        v_c = float(meta.get("v_center", meta.get("v_c", 0.5)))
        u_sp = float(meta.get("u_span", meta.get("u_sp", 0.2)))
        v_sp = float(meta.get("v_span", meta.get("v_sp", 0.2)))
        sam_sc = float(meta.get("sam_score", meta.get("sam_sc", 0.8)))
        area_r = float(meta.get("area_ratio", meta.get("area_r", 0.05)))
        avg_luma = float(meta.get("avg_luma", 128.0))
        grille_score = float(meta.get("grille_score", 0.0))
        dark_core_v = float(meta.get("dark_core_v_span", v_sp))
        return u_c, v_c, u_sp, v_sp, sam_sc, area_r, avg_luma, grille_score, dark_core_v

    u_c = float(meta[0])
    v_c = float(meta[1])
    u_sp = float(meta[2])
    v_sp = float(meta[3])
    sam_sc = float(meta[4])
    area_r = float(meta[5])
    avg_luma = float(meta[6])
    grille_score = float(meta[7]) if len(meta) > 7 else 0.0
    dark_core_v = float(meta[8]) if len(meta) > 8 else v_sp
    return u_c, v_c, u_sp, v_sp, sam_sc, area_r, avg_luma, grille_score, dark_core_v


def _select_plausible_part_match(
    sim_row: np.ndarray,
    pids: Sequence[str],
    cats: Sequence[str],
    catalog: Any,
    meta: Any,
    min_sim: float = 0.45,
    top_k: int = 8,
) -> Optional[Tuple[str, str, float]]:
    """Select the highest-scoring visually & spatially plausible LDraw match from top-K DINOv2 candidates."""
    if len(sim_row) == 0 or len(pids) == 0:
        return None

    u_c, v_c, u_sp, v_sp, _, area_r, avg_luma, grille_score, dark_core_v = _unpack_crop_meta(meta)
    order = np.argsort(sim_row)[::-1][: max(1, top_k)]
    top_raw_sim = float(sim_row[int(order[0])])
    if top_raw_sim < min_sim:
        return None

    is_dark_wheel_cue = avg_luma < 110.0 and v_c < 0.50 and v_sp < 0.52
    # Giant off-road tire (6581, radius=61 LDU) requires oversized vertical/dark core AND large footprint
    allow_oversized_wheel = (
        v_sp >= 0.52 and dark_core_v >= 0.50 and (area_r >= 0.10 or u_sp >= 0.18)
    )

    plausible: List[Tuple[float, float, str, str]] = []
    for idx_np in order:
        idx = int(idx_np)
        sim = float(sim_row[idx])
        if sim < min_sim:
            continue
        pid = str(pids[idx])
        cat = str(cats[idx])

        if pid == _OVERSIZED_WHEEL_ID and (v_sp < 0.42 or not allow_oversized_wheel):
            continue
        if cat in {"windscreen", "transparent"} and v_c < 0.44:
            continue
        if cat == "mudguard" and not (0.15 <= v_c <= 0.58):
            continue
        if cat == "inverted_slope" and v_c > 0.58 and abs(u_c - 0.5) < 0.25:
            continue
        if cat == "tile" and v_sp > 2.2 * max(u_sp, 1e-4) and v_c < 0.50:
            continue

        rank_score = sim
        if is_dark_wheel_cue and cat == "wheel" and pid in _COMPACT_WHEEL_IDS:
            rank_score += 0.03
        elif cat == "inverted_slope" and (v_c <= 0.55 or abs(u_c - 0.5) >= 0.25):
            rank_score += 0.02
        rank_score += 0.2 * get_part_prior_weight(pid)  # tie-break only (<= 0.014, below the 0.02 category boosts); 0 when PART_POOL_PRIOR=0
        plausible.append((rank_score, sim, pid, cat))

    catalog_parts = getattr(catalog, "parts", {}) or {}
    if v_c >= 0.56 and avg_luma < 130.0 and _GRILLE_PART_ID in catalog_parts:
        grille_cat = getattr(catalog_parts[_GRILLE_PART_ID], "category", "tile")
        grille_in_top = [item for item in plausible if item[2] == _GRILLE_PART_ID]
        best_non_grille = max(plausible, key=lambda x: x[0]) if plausible else None
        is_strong_wheel = best_non_grille is not None and best_non_grille[3] == "wheel" and best_non_grille[1] >= 0.60
        if grille_in_top and grille_score >= 0.05 and not is_strong_wheel:
            best_g = max(grille_in_top, key=lambda x: x[1])
            return best_g[2], best_g[3], best_g[1]
        if grille_score >= 0.075 and not is_strong_wheel and 0.18 <= u_c <= 0.82:
            g_indices = [i for i, p in enumerate(pids) if str(p) == _GRILLE_PART_ID]
            g_sim = max((float(sim_row[i]) for i in g_indices), default=0.0)
            return _GRILLE_PART_ID, grille_cat, max(g_sim, min(top_raw_sim, 0.58))

    if not plausible:
        return None
    _, best_sim, best_pid, best_cat = max(plausible, key=lambda item: item[0])
    return best_pid, best_cat, best_sim


def match_lego_part_instances(
    image_paths: Sequence[str],
    views: Optional[Sequence[str]] = None,
    foreground_fn: Optional[Any] = None,
    view_norm_fn: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Segment assembled LEGO photos into piece masks (SlimSAM) and retrieve .dat IDs (DINOv2)."""
    enabled = os.environ.get("ENABLE_VISUAL_PART_MATCHER", "true").strip().lower() not in {"0", "false", "no"}
    if not enabled or not image_paths:
        return []

    dino_id = _resolve_dino_id()
    sam_id = os.environ.get("SAM_MODEL_ID", DEFAULT_SAM_MODEL).strip() or DEFAULT_SAM_MODEL

    try:
        import torch
        from engine.ldraw_catalog import get_default_catalog

        device = _select_device(torch)
        catalog = get_default_catalog()
        ref_pids, ref_cats, ref_embs = build_or_load_ldraw_reference_index(dino_id)
        if len(ref_pids) == 0:
            return []
        dino_proc, dino_model = _load_dinov2(dino_id, device=device)
        sam_proc, sam_model = _load_sam(sam_id, device=device)
    except Exception as exc:
        logger.debug("Skipping SlimSAM + DINOv2 instance matcher: %s", exc)
        return []

    results: List[Dict[str, Any]] = []
    for idx, path_str in enumerate(image_paths):
        path = Path(path_str)
        if not path.is_file():
            continue
        raw_view = views[idx] if views and idx < len(views) else None
        view_label = view_norm_fn(raw_view) if view_norm_fn else (raw_view or "unknown").strip().lower()

        try:
            with Image.open(path) as raw_img:
                img = ImageOps.exif_transpose(raw_img).convert("RGB")
        except Exception:
            continue

        w, h = img.size
        if foreground_fn is not None:
            fg_mask, (x0, y0, x1, y1) = foreground_fn(img)
        else:
            fg_mask = np.ones((h, w), dtype=bool)
            x0, y0, x1, y1 = 0, 0, max(w - 1, 1), max(h - 1, 1)

        fg_area = max(int(fg_mask.sum()), 1)
        box_w = max(x1 - x0, 1)
        box_h = max(y1 - y0, 1)

        # Prompt SlimSAM strictly at foreground interior grid points
        gx = np.linspace(x0 + 0.08 * box_w, x1 - 0.08 * box_w, 7)
        gy = np.linspace(y0 + 0.12 * box_h, y1 - 0.10 * box_h, 4)
        pts_grid = [
            [[int(px), int(py)]]
            for py in gy
            for px in gx
            if fg_mask[int(np.clip(py, 0, h - 1)), int(np.clip(px, 0, w - 1))]
        ]
        if not pts_grid:
            continue

        sam_in = sam_proc(img, input_points=[pts_grid], return_tensors="pt")
        sam_dev = next(sam_model.parameters()).device
        with torch.no_grad():
            img_emb = sam_model.get_image_embeddings(
                sam_in["pixel_values"].to(device=sam_dev, dtype=torch.float32)
            )
            out = sam_model(
                image_embeddings=img_emb,
                input_points=sam_in["input_points"].to(device=sam_dev, dtype=torch.float32),
                multimask_output=True,
            )

        masks_up = sam_proc.image_processor.post_process_masks(
            out.pred_masks.cpu(),
            sam_in["original_sizes"],
            sam_in["reshaped_input_sizes"],
        )[0]
        iou_scores = out.iou_scores[0].cpu().numpy()

        kept: List[Tuple[np.ndarray, float]] = []
        min_area = max(220, int(0.008 * fg_area))
        max_area = max(min_area + 1, int(0.32 * fg_area))
        for pi in range(masks_up.shape[0]):
            valid_cands = []
            for k in range(masks_up.shape[1]):
                sc = float(iou_scores[pi, k])
                if sc < 0.78:
                    continue
                mk = masks_up[pi, k].cpu().numpy().astype(bool)
                area = int(mk.sum())
                if not (min_area <= area <= max_area):
                    continue
                # Require >= 72% inside object foreground to drop floor shadows cleanly
                if float((mk & fg_mask).sum()) / float(area) < 0.72:
                    continue
                valid_cands.append((k, sc, mk))
            if not valid_cands:
                continue
            _, best_sc, best_mk = max(valid_cands, key=lambda item: item[1])
            if any(
                float((best_mk & prev_mk).sum()) / float(max((best_mk | prev_mk).sum(), 1)) > 0.62
                for prev_mk, _ in kept
            ):
                continue
            kept.append((best_mk, best_sc))

        if not kept:
            continue

        arr = np.asarray(img)
        arr_luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        crops: List[Image.Image] = []
        meta_list: List[Tuple[float, float, float, float, float, float, float, float, float]] = []
        for mk, sam_sc in kept:
            ys, xs = np.where(mk)
            mx0, mx1 = int(xs.min()), int(xs.max())
            my0, my1 = int(ys.min()), int(ys.max())
            sub = arr[max(0, my0 - 6) : min(h, my1 + 7), max(0, mx0 - 6) : min(w, mx1 + 7)].copy()
            sub_mk = mk[max(0, my0 - 6) : min(h, my1 + 7), max(0, mx0 - 6) : min(w, mx1 + 7)]
            sub[~sub_mk] = 255
            crops.append(Image.fromarray(sub))

            avg_luma = float(arr_luma[mk].mean())
            u_c = float(np.clip((0.5 * (mx0 + mx1) - x0) / box_w, 0.0, 1.0))
            v_c = float(np.clip((y1 - 0.5 * (my0 + my1)) / box_h, 0.0, 1.0))
            u_sp = float(np.clip((mx1 - mx0 + 1) / box_w, 0.02, 1.0))
            v_sp = float(np.clip((my1 - my0 + 1) / box_h, 0.02, 1.0))
            area_r = float(mk.sum()) / float(fg_area)
            dark_ys = np.where(mk & (arr_luma < 90.0))[0]
            dark_core_v = float((dark_ys.max() - dark_ys.min() + 1) / box_h) if len(dark_ys) > 10 else 0.0
            grille_score = _compute_grille_score(sub, sub_mk)
            meta_list.append((u_c, v_c, u_sp, v_sp, sam_sc, area_r, avg_luma, grille_score, dark_core_v))

        dino_in = dino_proc(images=crops, return_tensors="pt")
        dino_dev = next(dino_model.parameters()).device
        with torch.no_grad():
            c_feats = dino_model(
                pixel_values=dino_in["pixel_values"].to(device=dino_dev, dtype=torch.float32)
            ).last_hidden_state[:, 0]
            c_feats = c_feats / c_feats.norm(dim=-1, keepdim=True)
        sims = c_feats.cpu().numpy().astype(np.float32) @ ref_embs.T
        sims, part_ids, part_cats = _collapse_by_part(sims, ref_pids, ref_cats)

        for meta, sim_row in zip(meta_list, sims):
            selected = _select_plausible_part_match(sim_row, part_ids, part_cats, catalog, meta)
            if selected is None:
                continue
            pid, raw_cat, top_sim = selected
            cands, uncertain = _candidates_and_uncertainty(sim_row, part_ids, top_sim, pid)
            u_c, v_c, u_sp, v_sp, sam_sc, area_r, avg_luma, _, _ = meta
            sem_cat = _map_catalog_cat_to_semantic(raw_cat, avg_luma, v_c=v_c)
            conf = float(np.clip(0.5 * sam_sc + 0.5 * top_sim, 0.0, 1.0))
            results.append(
                {
                    "category": sem_cat,
                    "raw_category": raw_cat,
                    "matched_part_id": None if uncertain else pid,
                    "candidates": cands,
                    "uncertain": uncertain,
                    "region_id": len(results),
                    "view": view_label,
                    "u_center": round(u_c, 4),
                    "v_center": round(v_c, 4),
                    "u_span": round(u_sp, 4),
                    "v_span": round(v_sp, 4),
                    "confidence": round(conf, 4),
                    "visual_similarity": round(top_sim, 4),
                    "area_ratio": round(area_r, 4),
                    "avg_luma": round(avg_luma, 2),
                    "source": "sam_dinov2",
                }
            )

    return results
