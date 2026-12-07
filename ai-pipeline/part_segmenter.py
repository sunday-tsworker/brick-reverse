"""Open-vocabulary 2D semantic LEGO part detection using local CLIPSeg."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import binary_closing, binary_fill_holes, label

logger = logging.getLogger(__name__)

DEFAULT_CLIPSEG_MODEL = "CIDAS/clipseg-rd64-refined"

# General cross-domain LEGO part categories (not restricted to any object class)
_SEMANTIC_PROMPT_SPECS: Tuple[Tuple[str, Tuple[str, ...], float, float], ...] = (
    ("wheel", ("wheel and rubber tire", "round wheel rim"), 0.48, 0.008),
    ("transparent", ("transparent glass windshield or window",), 0.45, 0.008),
    ("round", ("cylindrical column dome or cone",), 0.50, 0.010),
)

_CLIPSEG_CACHE: Dict[str, Tuple[Any, Any]] = {}


@dataclass(frozen=True)
class SemanticRegion:
    """Normalized 2D bounding region of a semantic LEGO part class within a single view."""

    category: str  # "wheel" | "transparent" | "round"
    view: str  # "front" | "back" | "left" | "right" | "top" | "unknown"
    u_center: float  # [0, 1] left -> right of object foreground bbox
    v_center: float  # [0, 1] bottom -> top of object foreground bbox
    u_span: float
    v_span: float
    confidence: float
    area_ratio: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _compute_tight_foreground_bbox(img: Image.Image) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Return foreground mask and tight bbox (x0, y0, x1, y1), excluding soft drop shadows."""
    rgba = img.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.float32)
    alpha = arr[:, :, 3]
    rgb = arr[:, :, :3]
    h, w = rgb.shape[:2]

    if float(alpha.min()) < 245.0:
        fg = alpha > 24.0
    else:
        border = np.concatenate(
            [rgb[0, :, :], rgb[-1, :, :], rgb[:, 0, :], rgb[:, -1, :]],
            axis=0,
        )
        bg_rgb = np.median(border, axis=0)
        dist = np.linalg.norm(rgb - bg_rgb[None, None, :], axis=2)
        chroma = np.max(rgb, axis=2) - np.min(rgb, axis=2)
        # Reject faint neutral floor shadows while keeping black tires / dark windshields
        bg_luma = float(np.mean(bg_rgb))
        is_neutral_shadow = (chroma < 14.0) & (np.mean(rgb, axis=2) > bg_luma * 0.58)
        fg = (dist > 32.0) & (~is_neutral_shadow | (dist > 72.0))

    ys, xs = np.where(fg)
    if len(ys) < 16:
        return np.ones((h, w), dtype=bool), (0, 0, max(w - 1, 1), max(h - 1, 1))
    return fg, (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def _load_clipseg_pipeline(model_id: str) -> Tuple[Any, Any]:
    """Load cached CLIPSeg processor & model cleanly (offline cache first)."""
    if model_id in _CLIPSEG_CACHE:
        return _CLIPSEG_CACHE[model_id]

    from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

    allow_remote = os.environ.get("ALLOW_REMOTE_CLIPSEG", "false").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    try:
        processor = CLIPSegProcessor.from_pretrained(model_id, local_files_only=True)
        model = CLIPSegForImageSegmentation.from_pretrained(model_id, local_files_only=True)
    except Exception:
        if not allow_remote:
            raise
        processor = CLIPSegProcessor.from_pretrained(model_id)
        model = CLIPSegForImageSegmentation.from_pretrained(model_id)

    model.eval()
    device = _select_clipseg_device()
    if device != "cpu":
        try:
            model = model.to(device)
        except Exception as exc:
            logger.debug("CLIPSeg could not move to %s, staying on CPU: %s", device, exc)
    _CLIPSEG_CACHE[model_id] = (processor, model)
    return processor, model


def _select_clipseg_device() -> str:
    """Pick 'mps' / 'cuda' when available, else 'cpu'. CLIPSEG_DEVICE overrides."""
    requested = os.environ.get("CLIPSEG_DEVICE", "").strip().lower()
    if requested:
        return requested
    try:
        import torch

        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _clipseg_probs(processor: Any, model: Any, img: Image.Image, prompts: Sequence[str]) -> np.ndarray:
    """Return per-prompt sigmoid probability maps (P, H, W) for one image.

    The image is encoded once and shared across all prompts. If the model internals do not
    match the expected layout, falls back to the original per-prompt image replication.
    """
    import torch

    prompts = list(prompts)
    try:
        device = next(model.parameters()).device
    except Exception:
        device = torch.device("cpu")

    def _run(dev: Any) -> np.ndarray:
        try:
            inputs = processor(text=prompts, images=[img], padding=True, return_tensors="pt")
            with torch.no_grad():
                text_out = model.clip.get_text_features(
                    input_ids=inputs["input_ids"].to(dev),
                    attention_mask=inputs["attention_mask"].to(dev) if "attention_mask" in inputs else None,
                )
                cond = getattr(text_out, "pooler_output", text_out)
                vis = model.clip.vision_model(
                    pixel_values=inputs["pixel_values"].to(dev),
                    output_hidden_states=True,
                )
                n = len(prompts)
                acts = [vis.hidden_states[i + 1].expand(n, -1, -1) for i in model.extract_layers]
                logits = model.decoder(acts, cond).logits
        except Exception as exc:
            logger.debug("CLIPSeg single-encode path unavailable, using per-prompt batch: %s", exc)
            inputs = processor(text=prompts, images=[img] * len(prompts), padding=True, return_tensors="pt")
            inputs = {k: v.to(dev) for k, v in inputs.items()}
            with torch.no_grad():
                logits = model(**inputs).logits
        return torch.sigmoid(logits).cpu().numpy()

    try:
        return _run(device)
    except Exception as exc:
        if device.type == "cpu":
            raise
        logger.warning("CLIPSeg failed on %s (%s); retrying on CPU", device, exc)
        model.to("cpu")
        return _run(torch.device("cpu"))


def _normalize_view_label(raw_view: Optional[str]) -> str:
    if not raw_view:
        return "unknown"
    v = raw_view.strip().lower()
    if v in {"front", "back", "left", "right", "top", "bottom"}:
        return v
    if v.startswith("front"):
        return "front"
    if v.startswith("back"):
        return "back"
    if v.startswith("left"):
        return "left"
    if v.startswith("right"):
        return "right"
    if v.startswith("top"):
        return "top"
    return "unknown"


def _comp_box_metrics(
    cy: np.ndarray,
    cx: np.ndarray,
    x0: int,
    y1: int,
    box_w: int,
    box_h: int,
    fg_area: int,
) -> Tuple[float, float, float, float, float]:
    u_min = (float(cx.min()) - x0) / box_w
    u_max = (float(cx.max()) - x0) / box_w
    v_min = (y1 - float(cy.max())) / box_h
    v_max = (y1 - float(cy.min())) / box_h
    u_c = float(np.clip(0.5 * (u_min + u_max), 0.0, 1.0))
    v_c = float(np.clip(0.5 * (v_min + v_max), 0.0, 1.0))
    u_sp = float(np.clip(u_max - u_min, 0.02, 1.0))
    v_sp = float(np.clip(v_max - v_min, 0.02, 1.0))
    area_ratio = float(len(cy)) / float(fg_area)
    return u_c, v_c, u_sp, v_sp, area_ratio


def _make_detail_hint(
    view: str,
    category: str,
    u_c: float,
    v_c: float,
    u_sp: float,
    v_sp: float,
    confidence: float,
    area_ratio: float,
    avg_luma: float,
    lego_color_id: int,
) -> Dict[str, Any]:
    return {
        "view": view,
        "category": category,
        "raw_category": category,
        "matched_part_id": None,
        "u_center": round(u_c, 4),
        "v_center": round(v_c, 4),
        "u_span": round(u_sp, 4),
        "v_span": round(v_sp, 4),
        "confidence": round(float(np.clip(confidence, 0.0, 1.0)), 4),
        "area_ratio": round(area_ratio, 4),
        "avg_luma": round(avg_luma, 2),
        "lego_color_id": int(lego_color_id),
        "source": "color_detail",
    }


def _ring_context_stats(
    cy: np.ndarray,
    cx: np.ndarray,
    comp_mask: np.ndarray,
    fg_ctx: np.ndarray,
    luma: np.ndarray,
    chroma: np.ndarray,
    pad: int = 6,
) -> Tuple[float, float]:
    """Measure dark-tire enclosure and colored-body/splitter flanking around a component."""
    h, w = fg_ctx.shape
    py0 = max(0, int(cy.min()) - pad)
    py1 = min(h, int(cy.max()) + pad + 1)
    px0 = max(0, int(cx.min()) - pad)
    px1 = min(w, int(cx.max()) + pad + 1)
    ring = fg_ctx[py0:py1, px0:px1] & (~comp_mask[py0:py1, px0:px1])
    if not ring.any():
        return 0.0, 0.0
    ring_luma = luma[py0:py1, px0:px1][ring]
    ring_chroma = chroma[py0:py1, px0:px1][ring]
    dark_frac = float((ring_luma < 85.0).mean())
    body_frac = float(((ring_chroma >= 22.0) | (ring_luma < 95.0)).mean())
    return dark_frac, body_frac


def _encloses_bright_rim(
    cy: np.ndarray,
    cx: np.ndarray,
    comp_mask: np.ndarray,
    luma: np.ndarray,
    chroma: np.ndarray,
) -> bool:
    """Detect whether a dark neutral component wraps around a bright silver wheel rim."""
    my0, my1 = int(cy.min()), int(cy.max()) + 1
    mx0, mx1 = int(cx.min()), int(cx.max()) + 1
    sub_mask = comp_mask[my0:my1, mx0:mx1]
    holes = binary_fill_holes(sub_mask) & (~sub_mask)
    sub_luma = luma[my0:my1, mx0:mx1]
    sub_chroma = chroma[my0:my1, mx0:mx1]
    if holes.any():
        rim_in_hole = holes & (sub_luma >= 115.0) & (sub_chroma < 28.0)
        if int(rim_in_hole.sum()) >= max(10, int(0.05 * len(cy))):
            return True
    # Also check central 50% core of component bbox in case tire ring has a bottom floor gap
    bh_c = my1 - my0
    bw_c = mx1 - mx0
    if bh_c >= 8 and bw_c >= 8:
        iy0, iy1 = my0 + bh_c // 4, my1 - bh_c // 4
        ix0, ix1 = mx0 + bw_c // 4, mx1 - bw_c // 4
        core = (~comp_mask[iy0:iy1, ix0:ix1]) & (luma[iy0:iy1, ix0:ix1] >= 115.0) & (chroma[iy0:iy1, ix0:ix1] < 28.0)
        if float(core.mean()) >= 0.18:
            return True
    return False


def _detect_front_back_detail_regions(
    img_rgb: Any,
    fg_mask: np.ndarray,
    bbox: Tuple[int, int, int, int],
    view_name: str,
) -> List[Dict[str, Any]]:
    """Extract fast CPU color/detail accents (taillight, grille, exhaust, headlight) from front/back views."""
    view = _normalize_view_label(view_name)
    if view not in {"front", "back"}:
        return []

    arr = np.asarray(img_rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return []
    arr = arr[:, :, :3]
    fg = np.asarray(fg_mask, dtype=bool)
    if not fg.any():
        return []

    x0, y0, x1, y1 = bbox
    box_w = max(int(x1 - x0), 1)
    box_h = max(int(y1 - y0), 1)
    fg_area = max(int(fg.sum()), 1)
    fg_filled = binary_fill_holes(fg)

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = np.max(arr, axis=2) - np.min(arr, axis=2)

    detections: List[Dict[str, Any]] = []

    if view == "back":
        # 1. Red taillights (bright red or dark trans-red; reject yellow where G is high)
        bright_red = (r > 125.0) & ((r - g) > 40.0) & ((r - b) > 40.0) & (r > 1.5 * g)
        dark_red = (r >= 32.0) & (g < 55.0) & (b < 55.0) & ((r - g) >= 14.0) & ((r - b) >= 14.0) & (r > 1.5 * np.maximum(g, b))
        tl_mask = binary_closing(fg & (bright_red | dark_red), structure=np.ones((3, 3), dtype=bool))
        lbl, n = label(tl_mask)
        rear_us: List[float] = []
        for cid in range(1, n + 1):
            cy, cx = np.where(lbl == cid)
            u_c, v_c, u_sp, v_sp, area_ratio = _comp_box_metrics(cy, cx, x0, y1, box_w, box_h, fg_area)
            if not (0.20 <= v_c <= 0.72 and 0.0007 <= area_ratio <= 0.08):
                continue
            avg_luma = float(luma[lbl == cid].mean())
            red_excess = float((r[lbl == cid] - np.maximum(g[lbl == cid], b[lbl == cid])).mean())
            conf = 0.65 + min(0.30, red_excess / 150.0)
            rear_us.append(u_c)
            detections.append(
                _make_detail_hint("back", "taillight", u_c, v_c, u_sp, v_sp, conf, area_ratio, avg_luma, 4)
            )

        # 2. Rear dark grille / diffuser
        dark_mask = fg & (luma < 72.0) & (chroma < 26.0)
        lbl, n = label(dark_mask)
        for cid in range(1, n + 1):
            comp = lbl == cid
            cy, cx = np.where(comp)
            u_c, v_c, u_sp, v_sp, area_ratio = _comp_box_metrics(cy, cx, x0, y1, box_w, box_h, fg_area)
            if not (0.06 <= v_c <= 0.62 and 0.004 <= area_ratio <= 0.16):
                continue
            if _encloses_bright_rim(cy, cx, comp, luma, chroma):
                continue
            avg_luma = float(luma[comp].mean())
            color_id = 0 if avg_luma < 45.0 else 72
            conf = 0.72 + min(0.20, (72.0 - avg_luma) / 140.0)
            rear_us.append(u_c)
            detections.append(
                _make_detail_hint("back", "grille", u_c, v_c, u_sp, v_sp, conf, area_ratio, avg_luma, color_id)
            )

        # 3. Exhaust (compact light-neutral gray/silver spot near lower-center rear)
        exh_mask = fg & (luma >= 120.0) & (luma <= 220.0) & (chroma < 24.0)
        lbl, n = label(exh_mask)
        rear_u_mean = float(np.mean(rear_us)) if rear_us else 0.5
        for cid in range(1, n + 1):
            comp = lbl == cid
            cy, cx = np.where(comp)
            u_c, v_c, u_sp, v_sp, area_ratio = _comp_box_metrics(cy, cx, x0, y1, box_w, box_h, fg_area)
            if not (v_c <= 0.42 and 0.001 <= area_ratio <= 0.04):
                continue
            in_center = 0.30 <= u_c <= 0.70
            in_shifted_rear = bool(rear_us) and abs(u_c - rear_u_mean) <= 0.20 and 0.20 <= u_c <= 0.88 and v_c <= 0.36
            if not (in_center or in_shifted_rear):
                continue
            dark_ring, body_flank = _ring_context_stats(cy, cx, comp, fg_filled, luma, chroma)
            if dark_ring >= 0.58 or body_flank < 0.15:
                continue
            avg_luma = float(luma[comp].mean())
            conf = 0.76 - 0.15 * abs(u_c - rear_u_mean)
            detections.append(
                _make_detail_hint("back", "exhaust", u_c, v_c, u_sp, v_sp, conf, area_ratio, avg_luma, 71)
            )

    elif view == "front":
        # 1. Headlights (bright/silver neutral outer spots flanked by colored body or lower splitter)
        hl_mask = binary_closing(fg_filled & (luma >= 135.0) & (chroma < 42.0), structure=np.ones((3, 3), dtype=bool))
        lbl, n = label(hl_mask)
        for cid in range(1, n + 1):
            comp = lbl == cid
            cy, cx = np.where(comp)
            u_c, v_c, u_sp, v_sp, area_ratio = _comp_box_metrics(cy, cx, x0, y1, box_w, box_h, fg_area)
            if not (0.20 <= v_c <= 0.70 and abs(u_c - 0.5) >= 0.14 and 0.0012 <= area_ratio <= 0.06):
                continue
            dark_ring, body_flank = _ring_context_stats(cy, cx, comp, fg_filled, luma, chroma)
            if dark_ring >= 0.45 or body_flank < 0.20:
                continue
            avg_luma = float(luma[comp].mean())
            color_id = 47 if avg_luma >= 175.0 else 71
            conf = 0.72 + min(0.22, max(0.0, avg_luma - 135.0) / 220.0)
            detections.append(
                _make_detail_hint("front", "headlight", u_c, v_c, u_sp, v_sp, conf, area_ratio, avg_luma, color_id)
            )

        # 2. Front dark intake / splitter grille
        dark_mask = fg & (luma < 72.0) & (chroma < 26.0)
        lbl, n = label(dark_mask)
        for cid in range(1, n + 1):
            comp = lbl == cid
            cy, cx = np.where(comp)
            u_c, v_c, u_sp, v_sp, area_ratio = _comp_box_metrics(cy, cx, x0, y1, box_w, box_h, fg_area)
            if not (0.05 <= v_c <= 0.55 and 0.002 <= area_ratio <= 0.16):
                continue
            if _encloses_bright_rim(cy, cx, comp, luma, chroma):
                continue
            avg_luma = float(luma[comp].mean())
            color_id = 0 if avg_luma < 45.0 else 72
            conf = 0.72 + min(0.20, (72.0 - avg_luma) / 140.0)
            detections.append(
                _make_detail_hint("front", "grille", u_c, v_c, u_sp, v_sp, conf, area_ratio, avg_luma, color_id)
            )

    return detections


# Measured fg aspect: real side views 1.9-3.8; front/rear views of wide cars (8 studs + wing) reach ~1.7.
_SIDE_VIEW_MIN_ASPECT = 1.8
_AXIAL_VIEW_MIN_SYMMETRY = 0.8


def _classify_silhouette_view(fg_mask: np.ndarray, bbox: Tuple[int, int, int, int]) -> str:
    """Classify a foreground silhouette as 'side', 'axial' (front/rear) or 'oblique' (top / 3-4).

    Side views of vehicles are wide (bbox aspect >= _SIDE_VIEW_MIN_ASPECT). Narrower silhouettes that are
    left-right mirror symmetric are front/rear views. Asymmetric ones are 3/4 or top views.
    """
    x0, y0, x1, y1 = bbox
    crop = np.asarray(fg_mask, dtype=bool)[y0 : y1 + 1, x0 : x1 + 1]
    if crop.size == 0 or int(crop.sum()) < 16 or bool(np.asarray(fg_mask, dtype=bool).all()):
        return "axial"  # no usable silhouette: keep the declared-label logic
    aspect = float(crop.shape[1]) / float(max(crop.shape[0], 1))
    if aspect >= _SIDE_VIEW_MIN_ASPECT:
        return "side"
    mirrored = crop[:, ::-1]
    union = int((crop | mirrored).sum())
    symmetry = float((crop & mirrored).sum()) / float(max(union, 1))
    return "axial" if symmetry >= _AXIAL_VIEW_MIN_SYMMETRY else "oblique"


def _infer_effective_view_role(
    img_rgb: Any,
    fg_mask: np.ndarray,
    bbox: Tuple[int, int, int, int],
    declared_view: Optional[str],
) -> str:
    """Infer effective front/back role from taillight and headlight color/spatial cues."""
    declared = _normalize_view_label(declared_view)
    arr = np.asarray(img_rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return declared
    arr = arr[:, :, :3]
    fg = np.asarray(fg_mask, dtype=bool)
    if not fg.any():
        return declared

    x0, y0, x1, y1 = bbox
    box_w = max(int(x1 - x0), 1)
    box_h = max(int(y1 - y0), 1)
    fg_area = max(int(fg.sum()), 1)
    fg_filled = binary_fill_holes(fg)

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = np.max(arr, axis=2) - np.min(arr, axis=2)

    # Strong "back" cue: paired or compact high-saturation red regions in mid-height
    bright_red = (r > 125.0) & (r > 1.5 * g) & ((r - b) > 40.0)
    tl_mask = binary_closing(fg & bright_red, structure=np.ones((3, 3), dtype=bool))
    lbl_tl, n_tl = label(tl_mask)
    red_cands: List[float] = []
    for cid in range(1, n_tl + 1):
        cy, cx = np.where(lbl_tl == cid)
        u_c, v_c, u_sp, v_sp, area_ratio = _comp_box_metrics(cy, cx, x0, y1, box_w, box_h, fg_area)
        if 0.20 <= v_c <= 0.72 and 0.0007 <= area_ratio <= 0.08 and u_sp <= 0.35 and v_sp <= 0.30:
            red_cands.append(u_c)
    has_back_cue = len(red_cands) >= 2 or (len(red_cands) == 1 and declared not in {"front", "back"})

    # Strong "front" cue: paired bright neutral headlights on outer flanks without red taillights
    hl_mask = binary_closing(fg_filled & (luma >= 145.0) & (chroma < 30.0), structure=np.ones((3, 3), dtype=bool))
    lbl_hl, n_hl = label(hl_mask)
    hl_us: List[float] = []
    for cid in range(1, n_hl + 1):
        comp = lbl_hl == cid
        cy, cx = np.where(comp)
        u_c, v_c, _, _, area_ratio = _comp_box_metrics(cy, cx, x0, y1, box_w, box_h, fg_area)
        if not (0.22 <= v_c <= 0.68 and abs(u_c - 0.5) >= 0.14 and 0.0012 <= area_ratio <= 0.06):
            continue
        dark_ring, body_flank = _ring_context_stats(cy, cx, comp, fg_filled, luma, chroma)
        if dark_ring >= 0.45 or body_flank < 0.20:
            continue
        hl_us.append(u_c)
    has_front_cue = (not red_cands) and len(hl_us) >= 2 and (max(hl_us) - min(hl_us) >= 0.28)

    # Do not trust the user label blindly: the foreground silhouette decides the view family.
    shape = _classify_silhouette_view(fg, bbox)
    if shape == "side":
        return declared if declared in {"left", "right"} else "right"
    if shape == "oblique":
        return "top"
    if declared in {"left", "right"}:
        # Narrow symmetric silhouette cannot be a side view; fall back to front/back cues.
        if has_back_cue and not has_front_cue:
            return "back"
        return "front"

    if declared == "back":
        return "front" if (has_front_cue and not has_back_cue) else "back"
    if declared == "front":
        return "back" if (has_back_cue and not has_front_cue) else "front"
    if has_back_cue:
        return "back"
    if has_front_cue:
        return "front"
    return declared


# --------------------------------------------------------------------------- multi-granularity regions
# Env: BRICK_MULTISCALE_REGIONS (default true), BRICK_MAX_REGIONS_PER_VIEW (60), BRICK_SAM_GRID ("14x8"),
# BRICK_SPLIT_AREA_RATIO (0.08), BRICK_REGION_WORK_SIZE (384), BRICK_REGION_TIME_BUDGET_S (6.0 per view)
_MIN_REGION_FRAC = 0.0012


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "").strip() or default)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    return int(_env_float(name, float(default)))


def _grid_shape() -> Tuple[int, int]:
    raw = os.environ.get("BRICK_SAM_GRID", "14x8").strip().lower()
    try:
        gx, gy = raw.split("x")
        return max(1, int(gx)), max(1, int(gy))
    except ValueError:
        return 14, 8


def _pairwise_overlap(masks: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Return (intersection matrix, area vector) for boolean masks of equal shape."""
    mat = np.stack([m.reshape(-1) for m in masks]).astype(np.float32)
    return mat @ mat.T, mat.sum(axis=1)


def _dedupe_masks(items: List[Tuple[np.ndarray, float]], iou_thresh: float = 0.6) -> List[Tuple[np.ndarray, float]]:
    """Greedy NMS by score using mask IoU."""
    if len(items) < 2:
        return list(items)
    order = sorted(range(len(items)), key=lambda i: -items[i][1])
    inter, area = _pairwise_overlap([items[i][0] for i in order])
    keep: List[int] = []
    for a in range(len(order)):
        if all(inter[a, b] / max(area[a] + area[b] - inter[a, b], 1.0) <= iou_thresh for b in keep):
            keep.append(a)
    return [items[order[a]] for a in keep]


def _drop_enclosing_parents(
    items: List[Tuple[np.ndarray, float]], contain: float = 0.85, cover: float = 0.6
) -> List[Tuple[np.ndarray, float]]:
    """Drop a mask when sub-masks (>=contain inside it, at most half its size) cover >=cover of its area."""
    n = len(items)
    if n < 2:
        return list(items)
    inter, area = _pairwise_overlap([m for m, _ in items])
    drop = set()
    for a in range(n):
        children = [b for b in range(n) if b != a and area[b] * 2.0 <= area[a] and inter[a, b] >= contain * area[b]]
        if not children:
            continue
        union = np.zeros_like(items[a][0], dtype=bool)
        for b in children:
            union |= items[b][0]
        if float((union & items[a][0]).sum()) >= cover * area[a]:
            drop.add(a)
    return [it for i, it in enumerate(items) if i not in drop]


def _merge_slivers(
    items: List[Tuple[np.ndarray, float]], slivers: List[np.ndarray]
) -> List[Tuple[np.ndarray, float]]:
    """OR each tiny fragment into the kept mask it touches most (3px dilation); drop it if none touches."""
    from scipy.ndimage import binary_dilation

    out = [(m.copy(), s) for m, s in items]
    for sl in slivers:
        if not out:
            break
        ys, xs = np.where(sl)
        ya, yb = max(0, ys.min() - 4), ys.max() + 5
        xa, xb = max(0, xs.min() - 4), xs.max() + 5
        grown = binary_dilation(sl[ya:yb, xa:xb], iterations=3)
        ov = [int((grown & m[ya:yb, xa:xb]).sum()) for m, _ in out]
        j = int(np.argmax(ov))
        if ov[j] > 0:
            out[j] = (out[j][0] | sl, out[j][1])
    return out


def _residual_components(
    cover_mask: np.ndarray, fg: np.ndarray, min_area: int
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Connected pieces of fg not covered by cover_mask: (big enough, tiny)."""
    lbl, num = label(fg & ~cover_mask)
    big: List[np.ndarray] = []
    tiny: List[np.ndarray] = []
    for cid in range(1, num + 1):
        comp = lbl == cid
        (big if int(comp.sum()) >= min_area else tiny).append(comp)
    return big, tiny


def _split_large_regions(
    items: List[Tuple[np.ndarray, float]],
    fg_area: int,
    min_area: int,
    prompt_fn: Any,
    split_ratio: float,
    deadline: Optional[float] = None,
) -> List[Tuple[np.ndarray, float]]:
    """Re-segment masks above split_ratio of the foreground with SAM point prompts placed inside them.

    prompt_fn(points_xy_work) -> list of (mask, score) at working resolution.
    """
    import time

    out: List[Tuple[np.ndarray, float]] = []
    for mk, sc in items:
        area = int(mk.sum())
        if area < split_ratio * fg_area or (deadline is not None and time.time() > deadline):
            out.append((mk, sc))
            continue
        ys, xs = np.where(mk)
        gx = np.linspace(xs.min(), xs.max(), 6)[1:-1] if xs.max() > xs.min() else [xs.min()]
        gy = np.linspace(ys.min(), ys.max(), 5)[1:-1] if ys.max() > ys.min() else [ys.min()]
        pts = [(float(x), float(y)) for y in gy for x in gx if mk[int(y), int(x)]]
        if not pts:
            out.append((mk, sc))
            continue
        subs = []
        for sm, ss in prompt_fn(pts):
            sa = int(sm.sum())
            if sa < min_area or sa > 0.6 * area:
                continue
            if float((sm & mk).sum()) / sa < 0.85:
                continue
            subs.append((sm & mk, ss))
        subs = _dedupe_masks(subs)
        if not subs:
            out.append((mk, sc))
            continue
        union = np.zeros_like(mk)
        for sm, _ in subs:
            union |= sm
        out.extend(subs)
        big, tiny = _residual_components(union, mk, min_area)
        out.extend((comp, sc * 0.9) for comp in big)
        if tiny:
            out = _merge_slivers(out, tiny)
    return out


def _multiscale_region_detections(
    image_paths: Sequence[str],
    views: Optional[Sequence[str]],
    vm_mod: Any,
) -> List[Dict[str, Any]]:
    """SAM at several granularities + split/dedupe + DINOv2 retrieval. Raises if models are unavailable."""
    import time

    import torch
    import torch.nn.functional as F
    from engine.ldraw_catalog import get_default_catalog

    dino_id = os.environ.get("DINOV2_MODEL_ID", vm_mod.DEFAULT_DINOV2_MODEL).strip() or vm_mod.DEFAULT_DINOV2_MODEL
    sam_id = os.environ.get("SAM_MODEL_ID", vm_mod.DEFAULT_SAM_MODEL).strip() or vm_mod.DEFAULT_SAM_MODEL
    device = vm_mod._select_device(torch)
    catalog = get_default_catalog()
    ref_pids, ref_cats, ref_embs = vm_mod.build_or_load_ldraw_reference_index(dino_id)
    if len(ref_pids) == 0:
        return []
    dino_proc, dino_model = vm_mod._load_dinov2(dino_id, device=device)
    sam_proc, sam_model = vm_mod._load_sam(sam_id, device=device)
    sam_dev = next(sam_model.parameters()).device

    max_regions = max(1, _env_int("BRICK_MAX_REGIONS_PER_VIEW", 60))
    work_size = max(128, _env_int("BRICK_REGION_WORK_SIZE", 384))
    split_ratio = _env_float("BRICK_SPLIT_AREA_RATIO", 0.08)
    budget = _env_float("BRICK_REGION_TIME_BUDGET_S", 6.0)
    grid_x, grid_y = _grid_shape()

    results: List[Dict[str, Any]] = []
    for idx, path_str in enumerate(image_paths):
        path = Path(path_str)
        if not path.is_file():
            continue
        raw_view = views[idx] if views and idx < len(views) else None
        view_label = _normalize_view_label(raw_view)
        try:
            with Image.open(path) as raw_img:
                img = ImageOps.exif_transpose(raw_img).convert("RGB")
        except Exception:
            continue
        w, h = img.size
        fg_full, (x0, y0, x1, y1) = _compute_tight_foreground_bbox(img)
        sc_w = min(1.0, work_size / float(max(w, h)))
        ww, wh = max(1, int(round(w * sc_w))), max(1, int(round(h * sc_w)))
        fg = np.asarray(Image.fromarray(fg_full.astype(np.uint8) * 255).resize((ww, wh), Image.NEAREST)) > 127
        fg_area = max(int(fg.sum()), 1)
        min_area = max(12, int(_MIN_REGION_FRAC * fg_area))
        max_area = int(0.32 * fg_area)
        bx0, by0, bx1, by1 = x0 * sc_w, y0 * sc_w, x1 * sc_w, y1 * sc_w
        box_w, box_h = max(bx1 - bx0, 1.0), max(by1 - by0, 1.0)

        sam_in = sam_proc(img, return_tensors="pt")
        scale = float(sam_in["reshaped_input_sizes"][0][0]) / float(sam_in["original_sizes"][0][0])
        rh, rw = [int(v) for v in sam_in["reshaped_input_sizes"][0]]
        lh, lw = int(np.ceil(rh / 4.0)), int(np.ceil(rw / 4.0))
        t_view = time.time()
        with torch.no_grad():
            emb = sam_model.get_image_embeddings(sam_in["pixel_values"].to(device=sam_dev, dtype=torch.float32))

        def prompt_fn(points_work: Sequence[Tuple[float, float]], chunk: int = 56) -> List[Tuple[np.ndarray, float]]:
            found: List[Tuple[np.ndarray, float]] = []
            pts = np.asarray(points_work, dtype=np.float32) / sc_w * scale
            for i in range(0, len(pts), chunk):
                p = torch.tensor(pts[i : i + chunk], dtype=torch.float32, device=sam_dev).reshape(1, -1, 1, 2)
                with torch.no_grad():
                    out = sam_model(image_embeddings=emb, input_points=p, multimask_output=True)
                    logits = out.pred_masks[0][..., :lh, :lw].float()
                    n, k = logits.shape[:2]
                    up = F.interpolate(
                        logits.reshape(n * k, 1, lh, lw), size=(wh, ww), mode="bilinear", align_corners=False
                    )
                    masks = (up[:, 0] > 0).reshape(n, k, wh, ww).cpu().numpy()
                scores = out.iou_scores[0].cpu().numpy()
                for a in range(n):
                    for b in range(k):
                        if float(scores[a, b]) < 0.72:
                            continue
                        mk = masks[a, b]
                        area = int(mk.sum())
                        if area < min_area or area > max_area:
                            continue
                        if float((mk & fg).sum()) / area < 0.72:
                            continue
                        found.append((mk & fg, float(scores[a, b])))
            return found

        gxs = np.linspace(bx0 + 0.04 * box_w, bx1 - 0.04 * box_w, grid_x)
        gys = np.linspace(by0 + 0.06 * box_h, by1 - 0.05 * box_h, grid_y)
        grid_pts = [
            (float(px), float(py))
            for py in gys
            for px in gxs
            if fg[int(np.clip(py, 0, wh - 1)), int(np.clip(px, 0, ww - 1))]
        ]
        if not grid_pts:
            continue
        cands = _dedupe_masks(prompt_fn(grid_pts))
        cands = _drop_enclosing_parents(cands)
        cands = _split_large_regions(cands, fg_area, min_area, prompt_fn, split_ratio, deadline=t_view + budget)
        covered = np.zeros_like(fg)
        for mk, _ in cands:
            covered |= mk
        big, tiny = _residual_components(covered, fg, min_area)
        cands.extend((comp, 0.5) for comp in big if int(comp.sum()) <= max_area)
        if tiny:
            cands = _merge_slivers(cands, tiny)
        cands = [(m, s) for m, s in _dedupe_masks(cands) if int(m.sum()) >= min_area]
        cands.sort(key=lambda it: -it[1])
        cands = cands[:max_regions]
        if not cands:
            continue

        arr_w = np.asarray(img.resize((ww, wh), Image.BILINEAR), dtype=np.float32)
        luma = 0.299 * arr_w[:, :, 0] + 0.587 * arr_w[:, :, 1] + 0.114 * arr_w[:, :, 2]
        arr_full = np.asarray(img)
        crops: List[Image.Image] = []
        metas: List[Tuple[float, ...]] = []
        mean_rgbs: List[np.ndarray] = []
        for mk, ssc in cands:
            ys, xs = np.where(mk)
            mx0, mx1, my0, my1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
            fx0, fx1 = max(0, int(mx0 / sc_w) - 6), min(w, int((mx1 + 1) / sc_w) + 7)
            fy0, fy1 = max(0, int(my0 / sc_w) - 6), min(h, int((my1 + 1) / sc_w) + 7)
            sub = arr_full[fy0:fy1, fx0:fx1].copy()
            m_up = np.asarray(Image.fromarray(mk.astype(np.uint8) * 255).resize((w, h), Image.NEAREST))
            m_up = m_up[fy0:fy1, fx0:fx1] > 127
            sub[~m_up] = 255
            crops.append(Image.fromarray(sub))
            avg_luma = float(luma[mk].mean())
            mean_rgbs.append(np.median(arr_w[mk], axis=0))
            u_c = float(np.clip((0.5 * (mx0 + mx1) - bx0) / box_w, 0.0, 1.0))
            v_c = float(np.clip((by1 - 0.5 * (my0 + my1)) / box_h, 0.0, 1.0))
            u_sp = float(np.clip((mx1 - mx0 + 1) / box_w, 0.02, 1.0))
            v_sp = float(np.clip((my1 - my0 + 1) / box_h, 0.02, 1.0))
            dark_ys = np.where(mk & (luma < 90.0))[0]
            dark_core_v = float((dark_ys.max() - dark_ys.min() + 1) / box_h) if len(dark_ys) > 10 else 0.0
            grille = vm_mod._compute_grille_score(sub, m_up)
            metas.append((u_c, v_c, u_sp, v_sp, ssc, float(mk.sum()) / fg_area, avg_luma, grille, dark_core_v))

        feats = []
        dino_dev = next(dino_model.parameters()).device
        for i in range(0, len(crops), 32):
            dino_in = dino_proc(images=crops[i : i + 32], return_tensors="pt")
            with torch.no_grad():
                f = dino_model(
                    pixel_values=dino_in["pixel_values"].to(device=dino_dev, dtype=torch.float32)
                ).last_hidden_state[:, 0]
                feats.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32))
        sims = np.concatenate(feats) @ ref_embs.T
        sims, part_ids, part_cats = vm_mod._collapse_by_part(sims, ref_pids, ref_cats)
        from engine.voxelizer import map_rgb_to_lego_color

        color_ids = map_rgb_to_lego_color(np.stack(mean_rgbs))

        for meta, sim_row, color_id in zip(metas, sims, color_ids):
            selected = vm_mod._select_plausible_part_match(sim_row, part_ids, part_cats, catalog, meta)
            if selected is None:
                continue
            pid, raw_cat, top_sim = selected[0], selected[1], float(selected[2])
            cands, uncertain = vm_mod._candidates_and_uncertainty(sim_row, part_ids, top_sim, pid)
            u_c, v_c, u_sp, v_sp, sam_sc, area_r, avg_luma = meta[:7]
            sem_cat = vm_mod._map_catalog_cat_to_semantic(raw_cat, avg_luma, v_c=v_c)
            conf = float(np.clip(0.5 * sam_sc + 0.5 * top_sim, 0.0, 1.0))
            results.append(
                {
                    "category": sem_cat,
                    "raw_category": raw_cat,
                    "matched_part_id": None if uncertain else pid,
                    "candidates": cands,
                    "view": view_label,
                    "u_center": round(u_c, 4),
                    "v_center": round(v_c, 4),
                    "u_span": round(u_sp, 4),
                    "v_span": round(v_sp, 4),
                    "confidence": round(conf, 4),
                    "visual_similarity": round(top_sim, 4),
                    "area_ratio": round(area_r, 4),
                    "avg_luma": round(avg_luma, 2),
                    "lego_color_id": int(color_id),
                    "source": "sam_dinov2",
                    "uncertain": bool(uncertain),
                }
            )
    return results


def _assign_region_ids(detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Number hints that carry a ``source`` tag (bare CLIPSeg hints keep their legacy key set)."""
    for rid, det in enumerate(detections):
        if "source" in det:
            det.setdefault("region_id", rid)
    return detections


def detect_lego_semantic_regions(
    image_paths: Sequence[str],
    views: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Region hints (see ``_detect_lego_semantic_regions_impl``), optionally refined by Brickognize."""
    hints = _detect_lego_semantic_regions_impl(image_paths, views)
    if hints and os.environ.get("BRICK_USE_BRICKOGNIZE", "false").strip().lower() in {"1", "true", "yes", "on"}:
        try:
            here = str(Path(__file__).resolve().parent)
            if here not in sys.path:
                sys.path.insert(0, here)
            import external_recognizer

            hints = external_recognizer.refine_hints(
                hints, image_paths, views, _compute_tight_foreground_bbox, _normalize_view_label
            )
        except Exception as exc:
            logger.warning("Brickognize refinement skipped: %s", type(exc).__name__)
    return hints


def _detect_lego_semantic_regions_impl(
    image_paths: Sequence[str],
    views: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Detect normalized 2D bounding regions for semantic LEGO part categories across views.

    Returns an empty list cleanly if disabled via ENABLE_2D_PART_TAGGING=false or if local
    CLIPSeg weights are unavailable offline.
    """
    enabled = os.environ.get("ENABLE_2D_PART_TAGGING", "true").strip().lower() not in {
        "0",
        "false",
        "no",
    }
    if not enabled or not image_paths:
        return []

    detections: List[Dict[str, Any]] = []
    # 1. High-precision instance-level segmentation + DINOv2 LDraw retrieval (SlimSAM + DINOv2)
    try:
        import importlib.util

        vm_path = Path(__file__).resolve().parent / "visual_matcher.py"
        if vm_path.is_file():
            vm_name = "ai_pipeline.visual_matcher"
            vm_mod = sys.modules.get(vm_name)
            if vm_mod is None:
                vm_spec = importlib.util.spec_from_file_location(vm_name, str(vm_path))
                if vm_spec is not None and vm_spec.loader is not None:
                    vm_mod = importlib.util.module_from_spec(vm_spec)
                    sys.modules[vm_name] = vm_mod
                    vm_spec.loader.exec_module(vm_mod)
            match_fn = getattr(vm_mod, "match_lego_part_instances", None)
            multiscale_ok = False
            if os.environ.get("BRICK_MULTISCALE_REGIONS", "true").strip().lower() not in {"0", "false", "no"}:
                try:
                    ms = _multiscale_region_detections(image_paths, views, vm_mod)
                    if ms:
                        detections.extend(ms)
                        multiscale_ok = True
                except Exception as exc:
                    logger.warning("Multi-granularity region pass failed, using single-pass matcher: %s", exc)
            if callable(match_fn) and not multiscale_ok:
                detections.extend(
                    match_fn(
                        image_paths,
                        views=views,
                        foreground_fn=_compute_tight_foreground_bbox,
                        view_norm_fn=_normalize_view_label,
                    )
                )
    except Exception as exc:
        logger.debug("Visual instance matcher skipped cleanly: %s", exc)

    # 2. Fast CPU color/detail accents (taillight, grille, exhaust, headlight) on front/back views
    prepared_views: List[Tuple[str, Image.Image, np.ndarray, Tuple[int, int, int, int]]] = []
    for idx, img_path_str in enumerate(image_paths):
        path = Path(img_path_str)
        if not path.is_file():
            continue
        raw_view = views[idx] if views and idx < len(views) else None
        view_label = _normalize_view_label(raw_view)
        try:
            with Image.open(path) as raw_img:
                img = ImageOps.exif_transpose(raw_img).convert("RGB")
        except Exception as exc:
            logger.warning("Could not open image for 2D semantic tagging %s: %s", path, exc)
            continue

        fg_mask, bbox = _compute_tight_foreground_bbox(img)
        prepared_views.append((view_label, img, fg_mask, bbox))
        effective_view = _infer_effective_view_role(img, fg_mask, bbox, view_label)
        if effective_view in {"front", "back"}:
            detections.extend(_detect_front_back_detail_regions(img, fg_mask, bbox, effective_view))

    # 3. Complementary open-vocab CLIPSeg tagging (especially for transparent glass & fallback wheels)
    model_id = os.environ.get("CLIPSEG_MODEL_ID", DEFAULT_CLIPSEG_MODEL).strip() or DEFAULT_CLIPSEG_MODEL
    try:
        processor, model = _load_clipseg_pipeline(model_id)
    except Exception as exc:
        logger.debug("Skipping CLIPSeg fallback tagging (%s): %s", model_id, exc)
        return _assign_region_ids(detections)

    flat_prompts: List[str] = []
    prompt_meta: List[Tuple[str, float, float]] = []
    for cat, prompts, thresh, min_area in _SEMANTIC_PROMPT_SPECS:
        for prompt_text in prompts:
            flat_prompts.append(prompt_text)
            prompt_meta.append((cat, thresh, min_area))

    sam_wheel_views = {d["view"] for d in detections if d.get("source") == "sam_dinov2" and d.get("category") == "wheel"}
    for view_label, img, fg_mask, (x0, y0, x1, y1) in prepared_views:
        fg_area = max(int(fg_mask.sum()), 1)
        box_w = max(x1 - x0, 1)
        box_h = max(y1 - y0, 1)

        probs = _clipseg_probs(processor, model, img, flat_prompts)

        # Combine prompts per category by pixelwise max probability
        cat_probs: Dict[str, Tuple[np.ndarray, float, float]] = {}
        for p_idx, (cat, thresh, min_area) in enumerate(prompt_meta):
            pr_img = Image.fromarray((np.clip(probs[p_idx], 0.0, 1.0) * 255.0).astype(np.uint8)).resize(
                img.size,
                Image.BILINEAR,
            )
            pr_arr = (np.asarray(pr_img, dtype=np.float32) / 255.0) * fg_mask
            if cat not in cat_probs:
                cat_probs[cat] = (pr_arr, thresh, min_area)
            else:
                prev_arr, prev_t, prev_a = cat_probs[cat]
                cat_probs[cat] = (np.maximum(prev_arr, pr_arr), prev_t, prev_a)

        for cat, (pr_map, thresh, min_area) in cat_probs.items():
            if cat == "wheel" and view_label in sam_wheel_views:
                continue
            binary = pr_map >= thresh
            lbl, num_comp = label(binary)
            for comp_id in range(1, num_comp + 1):
                cy, cx = np.where(lbl == comp_id)
                area_ratio = float(len(cy)) / float(fg_area)
                if area_ratio < min_area:
                    continue
                u_min = (float(cx.min()) - x0) / box_w
                u_max = (float(cx.max()) - x0) / box_w
                # v = 0 at bottom (y1), v = 1 at top (y0)
                v_min = (y1 - float(cy.max())) / box_h
                v_max = (y1 - float(cy.min())) / box_h
                u_c = float(np.clip(0.5 * (u_min + u_max), 0.0, 1.0))
                v_c = float(np.clip(0.5 * (v_min + v_max), 0.0, 1.0))
                u_sp = float(np.clip(u_max - u_min, 0.02, 1.0))
                v_sp = float(np.clip(v_max - v_min, 0.02, 1.0))
                peak = float(pr_map[lbl == comp_id].max())
                detections.append(
                    SemanticRegion(
                        category=cat,
                        view=view_label,
                        u_center=round(u_c, 4),
                        v_center=round(v_c, 4),
                        u_span=round(u_sp, 4),
                        v_span=round(v_sp, 4),
                        confidence=round(peak, 4),
                        area_ratio=round(area_ratio, 4),
                    ).to_dict()
                )

    return _assign_region_ids(detections)
