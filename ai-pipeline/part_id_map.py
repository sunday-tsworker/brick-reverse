"""BrickLink / Rebrickable -> LDraw part id mapping, built from Rebrickable part 'external_ids' and cached locally."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

logger = logging.getLogger(__name__)

MAP_PATH = Path(os.path.expanduser("~/.cache/brick-reverse-ai/rebrickable/part_id_map.json"))
LDRAW_PARTS_DIR = Path(__file__).resolve().parent.parent / "frontend" / "public" / "ldraw" / "parts"

_MAP: Optional[Dict[str, Dict[str, str]]] = None


def _empty() -> Dict[str, Dict[str, str]]:
    return {"bricklink": {}, "rebrickable": {}}


def _dat_exists(part_id: str) -> bool:
    return bool(part_id) and (LDRAW_PARTS_DIR / f"{part_id}.dat").is_file()


def _ext_list(ext: Dict[str, Any], key: str) -> list:
    vals = ext.get(key) or []
    return [str(v) for v in vals] if isinstance(vals, (list, tuple)) else [str(vals)]


def update_from_parts(parts: Iterable[Dict[str, Any]], mapping: Optional[Dict[str, Dict[str, str]]] = None):
    """Add entries from Rebrickable part dicts (part_num + external_ids). Returns the mapping."""
    m = mapping if mapping is not None else _empty()
    for p in parts:
        rb = str(p.get("part_num", ""))
        ext = p.get("external_ids") or {}
        lds = _ext_list(ext, "LDraw")
        ld = next((x for x in lds if _dat_exists(x)), lds[0] if lds else "")
        if not ld and _dat_exists(rb):
            ld = rb
        if not ld:
            continue
        if rb:
            m["rebrickable"].setdefault(rb, ld)
        for bl in _ext_list(ext, "BrickLink"):
            m["bricklink"].setdefault(bl, ld)
    return m


def save_map(mapping: Dict[str, Dict[str, str]], path: Optional[Path] = None) -> None:
    global _MAP
    path = path or MAP_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(mapping, sort_keys=True), encoding="utf-8")
    tmp.replace(path)
    if path == MAP_PATH:
        _MAP = mapping


def _load() -> Dict[str, Dict[str, str]]:
    global _MAP
    if _MAP is None:
        try:
            data = json.loads(MAP_PATH.read_text(encoding="utf-8"))
            _MAP = {"bricklink": dict(data.get("bricklink", {})), "rebrickable": dict(data.get("rebrickable", {}))}
        except (OSError, ValueError):
            _MAP = _empty()
    return _MAP


def reset_cache() -> None:
    global _MAP
    _MAP = None


def bricklink_to_ldraw(bl_id: str) -> Optional[str]:
    bl_id = str(bl_id).strip()
    if not bl_id:
        return None
    hit = _load()["bricklink"].get(bl_id)
    if hit:
        return hit
    return bl_id if _dat_exists(bl_id) else None


def rebrickable_to_ldraw(rb_id: str) -> Optional[str]:
    rb_id = str(rb_id).strip()
    if not rb_id:
        return None
    hit = _load()["rebrickable"].get(rb_id)
    if hit:
        return hit
    return rb_id if _dat_exists(rb_id) else None


def ldraw_to_rebrickable(ld_id: str) -> Optional[str]:
    ld_id = str(ld_id).strip()
    if not ld_id:
        return None
    for rb, ld in _load()["rebrickable"].items():
        if ld == ld_id:
            return rb
    return ld_id if _dat_exists(ld_id) else None
