"""Single shared definition of the semantic-hint dict exchanged between ai-pipeline and engine.

Producers: part_segmenter.detect_lego_semantic_regions (+ external_recognizer.refine_hints).
Consumers: engine.hint_assembler.assemble_from_hints, engine.part_fitter.*.
No heavy imports. `validate_hint(h)` returns a list of error strings (empty = valid).
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

NUMERIC = (int, float)

REQUIRED_KEYS: Dict[str, Any] = {
    "category": str,
    "view": str,
    "u_center": NUMERIC,
    "v_center": NUMERIC,
    "u_span": NUMERIC,
    "v_span": NUMERIC,
    "confidence": NUMERIC,
}

# value = accepted type(s); None is always accepted for matched_part_id / lego_color_id.
OPTIONAL_KEYS: Dict[str, Any] = {
    "raw_category": str,
    "matched_part_id": str,
    "visual_similarity": NUMERIC,
    "area_ratio": NUMERIC,
    "avg_luma": NUMERIC,
    "lego_color_id": int,
    "candidates": list,
    "uncertain": bool,
    "region_id": (int, str),
    "source": str,
}
NULLABLE = {"matched_part_id", "lego_color_id", "raw_category"}
UNIT_KEYS = ("u_center", "v_center", "u_span", "v_span")


def validate_hint(h: Any) -> List[str]:
    """Return a list of schema violations for one hint (empty list if valid)."""
    if not isinstance(h, dict):
        return [f"hint is {type(h).__name__}, expected dict"]
    errs: List[str] = []
    for k, t in REQUIRED_KEYS.items():
        if k not in h:
            errs.append(f"missing required key '{k}'")
        elif isinstance(h[k], bool) or not isinstance(h[k], t):
            errs.append(f"'{k}' has type {type(h[k]).__name__}")
    for k in UNIT_KEYS:
        v = h.get(k)
        if isinstance(v, NUMERIC) and not isinstance(v, bool) and not (-0.01 <= v <= 1.01):
            errs.append(f"'{k}'={v} outside [0, 1]")
    for k, t in OPTIONAL_KEYS.items():
        if k not in h:
            continue
        v = h[k]
        if v is None and k in NULLABLE:
            continue
        if not isinstance(v, t) or (t is not bool and isinstance(v, bool) and k != "uncertain"):
            errs.append(f"optional '{k}' has type {type(v).__name__}")
    cands = h.get("candidates")
    if isinstance(cands, list):
        for i, c in enumerate(cands):
            if not isinstance(c, dict) or "part_id" not in c or "score" not in c:
                errs.append(f"candidates[{i}] must be {{part_id, score}}")
    return errs


def validate_hints(hints: Sequence[Any]) -> List[str]:
    out: List[str] = []
    for i, h in enumerate(hints):
        out.extend(f"hint[{i}]: {e}" for e in validate_hint(h))
    return out
