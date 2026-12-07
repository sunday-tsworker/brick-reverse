"""Opt-in on-disk cache for expensive pipeline stages (mesh GLB, semantic hints).

Enabled only when BRICK_STAGE_CACHE=1 (default OFF => production behaviour unchanged).
Directory: BRICK_STAGE_CACHE_DIR or ~/.cache/brick-reverse-ai/stage_cache/.
Keys are sha256 over input bytes + views + relevant env values + a code-version string
(hash of the source files that produce the stage), so editing a producer invalidates it.
No heavy imports here.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

_TRUE = {"1", "true", "yes", "on"}
_HERE = Path(__file__).resolve().parent

# Env that influences each stage (value is part of the key).
MESH_ENV = (
    "AI_3D_PROVIDER", "LOCAL_3D_MODEL", "LOCAL_3D_MC_RESOLUTION", "LOCAL_3D_REMOVE_BG",
    "LOCAL_3D_CHUNK_SIZE", "BRICK_REMBG_MODEL", "MOCK_MODE", "MOCK_SHAPE",
)
HINT_ENV = (
    "ENABLE_2D_PART_TAGGING", "ENABLE_VISUAL_PART_MATCHER", "PART_POOL_PRIOR", "PART_POOL_MAX",
    "RECOG_PRIOR_WEIGHT", "RECOG_TOP_K", "RECOG_UNCERTAIN_MARGIN", "RECOG_UNCERTAIN_SCORE",
    "BRICK_USE_BRICKOGNIZE", "BRICKOGNIZE_WEIGHT", "BRICKOGNIZE_ACCEPT_SCORE",
    "BRICKOGNIZE_ACCEPT_MARGIN", "BRICK_BRICKOGNIZE_MAX_CROPS", "BRICK_MULTISCALE_REGIONS",
    "BRICK_SAM_GRID", "BRICK_MAX_REGIONS_PER_VIEW", "BRICK_REGION_WORK_SIZE",
    "BRICK_SPLIT_AREA_RATIO", "DINOV2_MODEL_ID", "SAM_MODEL_ID", "CLIPSEG_MODEL_ID",
)
MESH_CODE = ("mesh_generator.py",)
HINT_CODE = ("part_segmenter.py", "visual_matcher.py", "external_recognizer.py", "part_reference_pool.py")


def is_enabled() -> bool:
    return os.environ.get("BRICK_STAGE_CACHE", "").strip().lower() in _TRUE


def cache_dir() -> Path:
    raw = os.environ.get("BRICK_STAGE_CACHE_DIR", "").strip()
    return Path(raw).expanduser() if raw else Path.home() / ".cache" / "brick-reverse-ai" / "stage_cache"


def code_version(files: Iterable[str]) -> str:
    h = hashlib.sha256()
    for name in files:
        p = _HERE / name
        h.update(name.encode())
        h.update(p.read_bytes() if p.is_file() else b"-")
    return h.hexdigest()[:16]


def pool_signature() -> str:
    """Cheap signature of the on-disk recognition index/pool (names + sizes, no hashing of big files)."""
    root = Path.home() / ".cache" / "brick-reverse-ai"
    parts: List[str] = []
    if root.is_dir():
        for p in sorted(root.glob("*")):
            if p.is_file():
                parts.append(f"{p.name}:{p.stat().st_size}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def make_key(
    stage: str,
    image_paths: Sequence[Any],
    views: Optional[Sequence[str]],
    env_names: Iterable[str],
    code_files: Iterable[str],
    extra: str = "",
) -> str:
    h = hashlib.sha256()
    h.update(stage.encode())
    for p in image_paths:
        h.update(hashlib.sha256(Path(p).read_bytes()).digest())
    h.update(json.dumps(list(views) if views is not None else None).encode())
    for name in env_names:
        h.update(f"{name}={os.environ.get(name, '')}".encode())
    h.update(code_version(code_files).encode())
    h.update(extra.encode())
    return h.hexdigest()


def mesh_key(image_paths: Sequence[Any], views: Optional[Sequence[str]]) -> str:
    return make_key("mesh", image_paths, views, MESH_ENV, MESH_CODE)


def hints_key(image_paths: Sequence[Any], views: Optional[Sequence[str]]) -> str:
    return make_key("hints", image_paths, views, HINT_ENV, HINT_CODE, extra=pool_signature())


def _path(stage: str, key: str, ext: str) -> Path:
    return cache_dir() / f"{stage}_{key}{ext}"


def get_mesh(key: str, dest: Path) -> bool:
    """Copy cached GLB to `dest`; True on hit."""
    src = _path("mesh", key, ".glb")
    if src.is_file() and src.stat().st_size > 0:
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        return True
    return False


def put_mesh(key: str, src: Path) -> None:
    dst = _path("mesh", key, ".glb")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def get_hints(key: str) -> Optional[List[Dict[str, Any]]]:
    p = _path("hints", key, ".json")
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, list) else None


def put_hints(key: str, hints: List[Dict[str, Any]]) -> None:
    dst = _path("hints", key, ".json")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(hints, default=str), encoding="utf-8")
    os.replace(tmp, dst)


def clear() -> int:
    d = cache_dir()
    n = 0
    if d.is_dir():
        for p in d.glob("*"):
            if p.is_file() and p.suffix in {".glb", ".json", ".tmp"}:
                p.unlink()
                n += 1
    return n
