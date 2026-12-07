"""Recognition reference pool: car-relevant LDraw parts, decoupled from the engine fitting catalog.

Selection is deterministic (parsed from '0 <name>' headers of the LDraw library) and cached.
Rendering is Stud.io-like (several LDraw colours, soft shading, edge outlines, >= 6 angles).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

POOL_VERSION = "pool-v1"
CACHE_DIR = Path.home() / ".cache" / "brick-reverse-ai"
DEFAULT_POOL_MAX = 800

# (yaw, pitch) and the colour used at that angle (colours cycle so each part is seen in several colours)
RENDER_VIEWS: Tuple[Tuple[float, float, str], ...] = (
    (0.0, 15.0, "yellow"),
    (35.0, 22.0, "black"),
    (90.0, 15.0, "grey"),
    (145.0, 22.0, "red"),
    (-40.0, 30.0, "dark_grey"),
    (180.0, 12.0, "trans_blue"),
    (60.0, 50.0, "white"),
    (0.0, 70.0, "yellow"),
)
COLORS: Dict[str, Tuple[int, int, int]] = {
    "yellow": (245, 205, 47),
    "black": (40, 40, 44),
    "grey": (160, 165, 169),
    "dark_grey": (99, 95, 98),
    "red": (196, 40, 27),
    "white": (242, 243, 242),
    "trans_blue": (150, 205, 230),
}
# ordered: first match wins. (regex on lower-cased name, category)
_HEAD = r"^(slope|wedge|brick|plate|tile)\b"
_CATEGORY_RULES: Tuple[Tuple[str, str], ...] = (
    (r"^(tyre|tire)\b|^wheel (rim )?\d", "wheel"),
    (r"^windscreen|^windshield", "windscreen"),
    (r"mudguard|^car fender", "mudguard"),
    (r"^arch\b", "arch"),
    (r"^cone\b", "cone"),
    (_HEAD + r".*\binverted\b", "inverted_slope"),
    (_HEAD + r".*\bcurved\b|^wedge.*round", "curved_slope"),
    (r"^(slope|wedge)\b", "slope"),
    (_HEAD + r".*\bround\b|^round\b", "round"),
    (r"^tile\b", "tile"),
    (r"^plate\b", "plate"),
    (r"^brick\b", "brick"),
    (r"^panel\b", "panel"),
    (r"^(technic )?(brick|plate)?.*\blight\b|headlight", "light"),
)
# Per-category quota of the default 800-part pool (scaled when PART_POOL_MAX differs).
_CATEGORY_QUOTA = {
    "brick": 110, "plate": 110, "tile": 110, "slope": 90, "curved_slope": 70, "inverted_slope": 40,
    "wheel": 70, "windscreen": 50, "mudguard": 30, "arch": 30, "cone": 20, "round": 40, "panel": 20, "light": 10,
}
_EXCLUDE_NAME = re.compile(
    r"pattern|sticker|minifig|flexible|hose|string|obsolete|\bdecorated\b|\bprint|"
    r"\blegoland\b|\bduplo\b|\bscala\b|\bbelville\b|\bbionicle\b|\bhead\b|\bhair\b|\bleg\b|\btorso\b|\barm\b|"
    r"\bhand\b|\bhelmet\b|\banimal\b|\bcreature\b|\bfigure\b|\bbaseplate\b|\bgear\b|\bspring\b|\bchain\b|\blever\b|"
    r"trolley|\bcover\b|holder|\bdome\b",
    re.I,
)
_EXCLUDE_FILE = re.compile(r"^\d+[a-z]?(p|pr|pb|px|ps|c|d)\w*\.dat$|^(s|u)\d|^stud|^\d+s\d+\.dat$", re.I)
_DIM = re.compile(r"(\d+(?:\.\d+)?)\s*x\s*(\d+(?:\.\d+)?)")


def _first_name(path: Path) -> str:
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            line = f.readline().strip()
    except OSError:
        return ""
    return line[1:].strip() if line.startswith("0") else ""


def categorize_name(name: str) -> Optional[str]:
    low = re.sub(r"\s+", " ", name.lower()).strip()
    for pat, cat in _CATEGORY_RULES:
        if re.search(pat, low):
            return cat
    return None


def _size_penalty(name: str) -> float:
    m = _DIM.search(name)
    if not m:
        return 4.0
    a, b = float(m.group(1)), float(m.group(2))
    return max(a, b) + 0.1 * min(a, b) + (3.0 if "with" in name.lower() else 0.0)


def select_pool_parts(ldraw_root: Path, max_parts: Optional[int] = None) -> List[Tuple[str, str, str]]:
    """Deterministic list of (part_id, category, name); cached as JSON keyed by library size + version."""
    max_parts = int(max_parts or int(os.environ.get("PART_POOL_MAX", DEFAULT_POOL_MAX)))
    parts_dir = ldraw_root / "parts"
    files = sorted(p for p in parts_dir.glob("*.dat") if p.is_file())
    key = hashlib.sha256(f"{POOL_VERSION}:{len(files)}:{max_parts}".encode()).hexdigest()[:10]
    cache = CACHE_DIR / f"part_pool_selection_{key}.json"
    if cache.is_file():
        try:
            return [tuple(x) for x in json.loads(cache.read_text(encoding='utf-8'))]
        except Exception:
            pass
    by_cat: Dict[str, List[Tuple[Tuple[float, str], str, str]]] = {}
    for p in files:
        if _EXCLUDE_FILE.match(p.name):
            continue
        name = _first_name(p)
        if not name or name[0] in "~=_" or _EXCLUDE_NAME.search(name):
            continue
        cat = categorize_name(name)
        if cat is None:
            continue
        by_cat.setdefault(cat, []).append(((_size_penalty(name), p.stem), p.stem, name))
    scale = max_parts / float(sum(_CATEGORY_QUOTA.values()))
    out: List[Tuple[str, str, str]] = []
    for cat in sorted(_CATEGORY_QUOTA):
        items = sorted(by_cat.get(cat, []))
        for _, pid, name in items[: max(1, int(round(_CATEGORY_QUOTA[cat] * scale)))]:
            out.append((pid, cat, name))
    out.sort(key=lambda x: x[0])
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(out), encoding='utf-8')
    except OSError:
        pass
    return out
    return out


def render_colored(tris: np.ndarray, yaw_deg: float, pitch_deg: float, color: str, size: int = 160) -> Any:
    """Stud.io-like render: coloured flat shading with rim light, edge outlines, white background."""
    from PIL import Image, ImageDraw

    base = np.array(COLORS.get(color, COLORS["grey"]), dtype=np.float64)
    arr = np.asarray(tris, dtype=np.float64)
    img = Image.new("RGB", (size, size), (255, 255, 255))
    if arr.size == 0:
        return img
    pts = arr.reshape(-1, 3)
    mn, mx = pts.min(axis=0), pts.max(axis=0)
    arr = (arr - 0.5 * (mn + mx)) * (0.80 * size / max(float((mx - mn).max()), 1e-6))
    ry, rp = np.radians(yaw_deg), np.radians(pitch_deg)
    rot_y = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    rot_p = np.array([[1, 0, 0], [0, np.cos(rp), -np.sin(rp)], [0, np.sin(rp), np.cos(rp)]])
    rot = rot_p @ rot_y @ np.diag([1.0, -1.0, 1.0])
    rotated = np.einsum("ij,nkj->nki", rot, arr)
    v0, v1, v2 = rotated[:, 0], rotated[:, 1], rotated[:, 2]
    nrm = np.cross(v1 - v0, v2 - v0)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
    nrm *= np.where(nrm[:, 2:3] < 0, -1.0, 1.0)  # face the viewer (+z toward camera after sort)
    light = np.array([0.35, 0.65, 0.68])
    light /= np.linalg.norm(light)
    lam = np.clip(nrm @ light, 0.0, 1.0)
    shade = 0.55 + 0.45 * lam + 0.12 * (nrm[:, 2] ** 6)
    order = np.argsort(rotated[:, :, 2].mean(axis=1))
    trans = color.startswith("trans")
    draw = ImageDraw.Draw(img)
    cx = size * 0.5
    for i in order:
        c = np.clip(base * shade[i], 0, 255)
        if trans:
            c = 0.55 * c + 0.45 * 255.0
        p0, p1, p2 = rotated[i]
        poly = [(cx + p0[0], cx - p0[1]), (cx + p1[0], cx - p1[1]), (cx + p2[0], cx - p2[1])]
        draw.polygon(poly, fill=tuple(int(x) for x in c), outline=tuple(int(x * 0.62) for x in c))
    return img


def pool_signature(model_id: str, pool_ids: Sequence[str]) -> str:
    raw = f"{POOL_VERSION}:{model_id}:{len(RENDER_VIEWS)}:{'|'.join(pool_ids)}"
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


def build_pool_embeddings(
    entries: Sequence[Tuple[str, str, Optional[np.ndarray]]],
    sig: str,
    proc: Any,
    model: Any,
    device: str = "cpu",
    batch: int = 64,
) -> Tuple[Tuple[str, ...], Tuple[str, ...], np.ndarray]:
    """Embed entries (pid, category, triangles) x RENDER_VIEWS. Resumable via a partial cache file."""
    import torch

    partial_file = CACHE_DIR / f"ref_pool_partial_{sig}.npz"
    done: Dict[str, np.ndarray] = {}
    if partial_file.is_file():
        try:
            d = np.load(partial_file, allow_pickle=False)
            for pid, emb in zip(d["part_ids"].tolist(), d["embeddings"]):
                done[str(pid)] = emb
            logger.info("Reference pool: resuming with %d/%d parts cached", len(done), len(entries))
        except Exception:
            done = {}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pending = [e for e in entries if e[0] not in done and e[2] is not None and len(e[2]) > 0]
    nv = len(RENDER_VIEWS)

    def _flush() -> None:
        if not done:
            return
        ids = list(done.keys())
        np.savez(partial_file, part_ids=np.array(ids), embeddings=np.stack([done[i] for i in ids]))

    chunk_parts = max(1, batch // nv * 2)
    for s in range(0, len(pending), chunk_parts):
        chunk = pending[s : s + chunk_parts]
        imgs = [
            render_colored(tris, yaw, pitch, col)
            for _, _, tris in chunk
            for (yaw, pitch, col) in RENDER_VIEWS
        ]
        inputs = proc(images=imgs, return_tensors="pt")
        with torch.no_grad():
            f = model(pixel_values=inputs["pixel_values"].to(device)).last_hidden_state[:, 0]
            f = f / f.norm(dim=-1, keepdim=True)
        f = f.cpu().numpy().astype(np.float32).reshape(len(chunk), nv, -1)
        for (pid, _, _), e in zip(chunk, f):
            done[pid] = e
        if (s // chunk_parts) % 5 == 4 or s + chunk_parts >= len(pending):
            _flush()
        logger.info(
            "Reference pool: %d/%d parts embedded (%.0fs)", min(s + chunk_parts, len(pending)), len(pending), time.time() - t0
        )

    pids: List[str] = []
    cats: List[str] = []
    rows: List[np.ndarray] = []
    for pid, cat, _ in entries:
        if pid in done:
            for v in range(nv):
                pids.append(pid)
                cats.append(cat)
            rows.append(done[pid])
    embs = np.concatenate(rows, axis=0) if rows else np.zeros((0, 384), dtype=np.float32)
    try:
        partial_file.unlink()
    except OSError:
        pass
    return tuple(pids), tuple(cats), embs.astype(np.float32)
