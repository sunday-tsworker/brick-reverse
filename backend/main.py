"""FastAPI backend connecting ai-pipeline/ and engine/ per SHARED_CONTRACT.md."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
import importlib.util
import inspect
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Sequence, Tuple
import uuid

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel

# Ensure brick-reverse-ai root is on sys.path so `engine` is importable from any cwd.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ENV_FILE = PROJECT_ROOT / ".env"


def load_project_env(env_path: Optional[Path] = None) -> bool:
    """Load environment variables from `.env` without overriding existing OS env vars."""
    target = env_path if env_path is not None else ENV_FILE
    if not target.is_file():
        return False
    return bool(load_dotenv(dotenv_path=target, override=False))


load_project_env()

from engine.ldraw_exporter import glb_to_ldr  # noqa: E402

logger = logging.getLogger(__name__)
if not logging.getLogger().handlers and not logger.handlers:
    logging.basicConfig(level=logging.INFO)
logger.setLevel(logging.INFO)

MIN_RESOLUTION = 16
MAX_RESOLUTION = 48
DEFAULT_RESOLUTION = 24
MAX_IMAGES = 6
MAX_DEBUG_RUNS_LIST = 20
DEFAULT_DEBUG_RETENTION_DAYS = 7.0
DEFAULT_DEBUG_MAX_RUNS = 50

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_VIEWS = {"front", "left", "back", "right", "top", "other"}
CONTENT_TYPE_TO_EXT = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}
SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")

# Serializes dynamic loading of ai-pipeline modules (preload thread vs. request threads).
_AI_MODULE_LOAD_LOCK = threading.RLock()
# Only one semantic-segmentation run at a time across requests (limits MPS/CPU contention).
_SEGMENTATION_LOCK = threading.Lock()
# Preload state: set once the background model preload thread has finished (or never started).
_PRELOAD_DONE = threading.Event()
_PRELOAD_DONE.set()
_PRELOAD_WAIT_TIMEOUT_SECONDS = 900.0


class BomItem(BaseModel):
    part_id: str
    part_name: str
    color_id: int
    count: int


class DimensionsStuds(BaseModel):
    x: int
    y_plates: int
    z: int


class ModelStats(BaseModel):
    total_bricks: int
    dimensions_studs: DimensionsStuds


class ConvertResponse(BaseModel):
    run_id: str
    ldr_content: str
    bom: List[BomItem]
    stats: ModelStats


class ErrorResponse(BaseModel):
    detail: str


class DebugRunSummary(BaseModel):
    run_id: str
    status: str
    timestamp: Optional[str] = None
    total_bricks: Optional[int] = None


class DebugRunDetailResponse(BaseModel):
    run_id: str
    metadata: Dict[str, Any]
    ldr_content: Optional[str] = None
    ldr_url: Optional[str] = None


def _is_truthy(value: Optional[str], default: bool = False) -> bool:
    """Parse boolean-like environment variable strings."""
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def _is_mock_mode() -> bool:
    """Check whether MOCK_MODE is enabled."""
    return _is_truthy(os.environ.get("MOCK_MODE"), default=False)


def _is_debug_dump_enabled() -> bool:
    """Check whether Run Artifact Logger is enabled (defaults to true in dev)."""
    return _is_truthy(os.environ.get("ENABLE_DEBUG_DUMP"), default=True)


def _get_debug_dir() -> Path:
    """Resolve the root directory for debug run artifacts."""
    raw = os.environ.get("DEBUG_DIR", "./debug_runs").strip() or "./debug_runs"
    path = Path(raw)
    if not path.is_absolute():
        return (PROJECT_ROOT / path).resolve()
    return path.resolve()


def _get_debug_retention_days() -> float:
    """Read DEBUG_RETENTION_DAYS from env (defaults to 7 days)."""
    raw = os.environ.get("DEBUG_RETENTION_DAYS")
    if raw is None or not raw.strip():
        return DEFAULT_DEBUG_RETENTION_DAYS
    try:
        return max(0.0, float(raw.strip()))
    except ValueError:
        logger.warning(
            "Invalid DEBUG_RETENTION_DAYS=%r, falling back to %s",
            raw,
            DEFAULT_DEBUG_RETENTION_DAYS,
        )
        return DEFAULT_DEBUG_RETENTION_DAYS


def _get_debug_max_runs() -> int:
    """Read DEBUG_MAX_RUNS from env (defaults to 50 runs)."""
    raw = os.environ.get("DEBUG_MAX_RUNS")
    if raw is None or not raw.strip():
        return DEFAULT_DEBUG_MAX_RUNS
    try:
        return max(0, int(raw.strip()))
    except ValueError:
        logger.warning(
            "Invalid DEBUG_MAX_RUNS=%r, falling back to %s",
            raw,
            DEFAULT_DEBUG_MAX_RUNS,
        )
        return DEFAULT_DEBUG_MAX_RUNS


def cleanup_debug_runs() -> int:
    """
    Áp dụng Retention Policy cho DEBUG_DIR:
    1. Xóa các thư mục con có st_mtime cũ hơn DEBUG_RETENTION_DAYS ngày.
    2. Nếu số lượng còn lại vượt quá DEBUG_MAX_RUNS, sắp xếp từ mới nhất đến cũ nhất
       và xóa các thư mục dư thừa ở cuối danh sách.
    """
    debug_dir = _get_debug_dir()
    if not debug_dir.is_dir():
        return 0

    retention_days = _get_debug_retention_days()
    max_runs = _get_debug_max_runs()
    cutoff_ts = time.time() - (retention_days * 86400.0)

    deleted_count = 0
    remaining: List[Tuple[Path, float]] = []

    for entry in debug_dir.iterdir():
        if not entry.is_dir():
            continue
        try:
            mtime = entry.stat().st_mtime
        except OSError:
            continue

        if mtime < cutoff_ts:
            shutil.rmtree(entry, ignore_errors=True)
            deleted_count += 1
        else:
            remaining.append((entry, mtime))

    if len(remaining) > max_runs:
        remaining.sort(key=lambda item: (item[1], item[0].name), reverse=True)
        for entry, _ in remaining[max_runs:]:
            shutil.rmtree(entry, ignore_errors=True)
            deleted_count += 1

    if deleted_count > 0:
        logger.info(
            "Dọn dẹp %s: đã xóa %d thư mục debug cũ/dư thừa (retention=%s ngày, max_runs=%d).",
            debug_dir,
            deleted_count,
            retention_days,
            max_runs,
        )

    return deleted_count


def _generate_run_id(now: Optional[datetime] = None) -> Tuple[str, str]:
    """Generate `{YYYYMMDD_HHMMSS}_{short_uuid}` run_id and ISO timestamp."""
    current = now or datetime.now().astimezone()
    run_id = f"{current.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    return run_id, current.isoformat()


def _load_image_to_glb() -> Callable[..., str]:
    """Thread-safe wrapper: load `image_to_glb` once even when preload and requests race."""
    with _AI_MODULE_LOAD_LOCK:
        return _load_image_to_glb_unlocked()


def _load_image_to_glb_unlocked() -> Callable[..., str]:
    """Dynamically load `image_to_glb` from `ai-pipeline/mesh_generator.py`."""
    ai_pipeline_dir = PROJECT_ROOT / "ai-pipeline"
    mesh_generator_path = ai_pipeline_dir / "mesh_generator.py"
    if not mesh_generator_path.is_file():
        raise RuntimeError(
            f"Không tìm thấy module ai-pipeline tại {mesh_generator_path}."
        )

    if str(ai_pipeline_dir) not in sys.path:
        sys.path.insert(0, str(ai_pipeline_dir))

    package_name = "ai_pipeline"
    module_name = f"{package_name}.mesh_generator"

    existing_module = sys.modules.get(module_name)
    if existing_module is not None:
        existing_fn = getattr(existing_module, "image_to_glb", None)
        if callable(existing_fn):
            return existing_fn

    if package_name not in sys.modules:
        init_path = ai_pipeline_dir / "__init__.py"
        pkg_spec = importlib.util.spec_from_file_location(
            package_name,
            str(init_path) if init_path.is_file() else None,
            submodule_search_locations=[str(ai_pipeline_dir)],
        )
        if pkg_spec is not None:
            pkg_module = importlib.util.module_from_spec(pkg_spec)
            pkg_module.__path__ = [str(ai_pipeline_dir)]
            sys.modules[package_name] = pkg_module
            if pkg_spec.loader is not None:
                pkg_spec.loader.exec_module(pkg_module)

    spec = importlib.util.spec_from_file_location(
        module_name, str(mesh_generator_path)
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Không thể nạp module ai-pipeline từ {mesh_generator_path}."
        )

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise

    fn = getattr(module, "image_to_glb", None)
    if not callable(fn):
        sys.modules.pop(module_name, None)
        raise RuntimeError(
            "Hàm image_to_glb() chưa được định nghĩa trong ai-pipeline/mesh_generator.py."
        )
    return fn


def _supports_views_arg(fn: Callable[..., Any]) -> bool:
    """Return True when `fn` accepts a `views` parameter or arbitrary keyword args."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return any(
        param.kind == inspect.Parameter.VAR_KEYWORD or param.name == "views"
        for param in sig.parameters.values()
    )


def _supports_kwarg(fn: Callable[..., Any], kwarg_name: str) -> bool:
    """Return True when `fn` accepts `kwarg_name` or arbitrary keyword args."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return any(
        param.kind == inspect.Parameter.VAR_KEYWORD or param.name == kwarg_name
        for param in sig.parameters.values()
    )


def _load_ai_pipeline_module(name: str) -> Optional[Any]:
    """Load `ai-pipeline/<name>.py` as `ai_pipeline.<name>` once (thread-safe); None if missing."""
    path = PROJECT_ROOT / "ai-pipeline" / f"{name}.py"
    if not path.is_file():
        return None
    module_name = f"ai_pipeline.{name}"
    with _AI_MODULE_LOAD_LOCK:
        mod = sys.modules.get(module_name)
        if mod is not None:
            return mod
        spec = importlib.util.spec_from_file_location(module_name, str(path))
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = mod
        try:
            spec.loader.exec_module(mod)
        except Exception:
            sys.modules.pop(module_name, None)
            raise
        return mod


def _detect_semantic_hints_safely(
    input_image_paths: Sequence[Path],
    views: Optional[Sequence[str]] = None,
) -> Optional[List[Dict[str, Any]]]:
    """Run local 2D LEGO semantic segmentation when real inference is active; return None on skip."""
    if _is_mock_mode() or not input_image_paths:
        return None
    seg_path = PROJECT_ROOT / "ai-pipeline" / "part_segmenter.py"
    if not seg_path.is_file():
        return None
    try:
        mod = _load_ai_pipeline_module("part_segmenter")
        if mod is None:
            return None
        detect_fn = getattr(mod, "detect_lego_semantic_regions", None)
        if not callable(detect_fn):
            return None
        return detect_fn([str(p) for p in input_image_paths], views=views)
    except Exception as exc:
        logger.warning("2D semantic part tagging skipped cleanly: %s", exc)
        return None


def _invoke_image_to_glb(
    fn: Callable[..., str],
    image_paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    output_glb_path: str | os.PathLike[str],
    views: Optional[Sequence[str]] = None,
) -> str:
    """Invoke an `image_to_glb`-compatible callable while supporting legacy 2-arg mocks."""
    if isinstance(image_paths, (str, os.PathLike)):
        paths = [str(image_paths)]
    else:
        paths = [str(p) for p in image_paths]

    if not paths:
        raise ValueError("Cần ít nhất 1 đường dẫn ảnh đầu vào.")

    out_str = str(output_glb_path)
    if _supports_views_arg(fn):
        image_arg: str | List[str] = paths[0] if len(paths) == 1 else paths
        views_arg = list(views) if views is not None else None
        return fn(image_arg, out_str, views=views_arg)

    return fn(paths[0], out_str)


def image_to_glb(
    image_path: str | Sequence[str],
    output_glb_path: str,
    views: Optional[Sequence[str]] = None,
) -> str:
    """Call `ai-pipeline/mesh_generator.py:image_to_glb` to generate a .glb mesh."""
    generator = _load_image_to_glb()
    return _invoke_image_to_glb(generator, image_path, output_glb_path, views=views)


def _is_empty_upload_placeholder(upload: UploadFile) -> bool:
    """Return True for empty upload placeholders lacking both filename and bytes."""
    return not (upload.filename or "").strip() and upload.size == 0


def _parse_views(views_raw: Optional[str], expected_count: int) -> Optional[List[str]]:
    """Parse and validate optional JSON array of view labels matching uploaded images."""
    if views_raw is None:
        return None
    try:
        parsed = json.loads(views_raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise HTTPException(
            status_code=400,
            detail='Tham số views phải là chuỗi JSON array hợp lệ, ví dụ ["front", "left"].',
        ) from exc

    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise HTTPException(
            status_code=400,
            detail='Tham số views phải là một mảng JSON gồm các chuỗi góc chụp (ví dụ ["front", "left"]).',
        )

    if len(parsed) != expected_count:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Số lượng nhãn góc chụp trong views ({len(parsed)}) "
                f"phải khớp với số lượng ảnh tải lên ({expected_count})."
            ),
        )

    normalized: List[str] = []
    for item in parsed:
        label = item.strip().lower()
        if label not in ALLOWED_VIEWS:
            allowed_str = ", ".join(sorted(ALLOWED_VIEWS))
            raise HTTPException(
                status_code=400,
                detail=f"Nhãn góc chụp '{item}' không hợp lệ. Chỉ hỗ trợ: {allowed_str}.",
            )
        normalized.append(label)

    return normalized


def _resolve_image_extension(filename: Optional[str], content_type: Optional[str]) -> str:
    """Validate and return a normalized image extension (.jpg, .jpeg, .png, .webp)."""
    suffix = Path(filename).suffix.lower() if filename else ""
    if suffix in ALLOWED_EXTENSIONS:
        return suffix
    normalized_ct = content_type.split(";")[0].strip().lower() if content_type else ""
    if not suffix and normalized_ct in CONTENT_TYPE_TO_EXT:
        return CONTENT_TYPE_TO_EXT[normalized_ct]
    raise HTTPException(
        status_code=400,
        detail="Định dạng ảnh không hợp lệ. Chỉ hỗ trợ .jpg, .png hoặc .webp.",
    )


class _PipelineExecutionError(Exception):
    """Carries HTTP status, user detail, traceback, and partial latencies on failure."""

    def __init__(
        self,
        status_code: int,
        detail: str,
        error_traceback: str,
        latency_ms: Dict[str, Optional[float]],
        external_glb_path: Optional[Path] = None,
    ) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.error_traceback = error_traceback
        self.latency_ms = latency_ms
        self.external_glb_path = external_glb_path


def _stage_cache_module() -> Optional[Any]:
    """Return ai-pipeline/stage_cache.py when BRICK_STAGE_CACHE is on (opt-in dev cache); else None."""
    try:
        mod = _load_ai_pipeline_module("stage_cache")
        if mod is not None and mod.is_enabled():
            return mod
    except Exception as exc:
        logger.warning("Stage cache unavailable: %s", exc)
    return None


def _timed_semantic_hints(
    input_image_paths: Sequence[Path],
    views: Optional[Sequence[str]],
) -> Tuple[Optional[List[Dict[str, Any]]], float]:
    """Run semantic-hint detection (serialized across requests); never raises. Returns (hints, ms)."""
    start = time.perf_counter()
    hints: Optional[List[Dict[str, Any]]] = None
    try:
        cache = None if _is_mock_mode() else _stage_cache_module()
        key = None
        if cache is not None:
            try:
                key = cache.hints_key(input_image_paths, views)
                hints = cache.get_hints(key)
            except Exception as exc:
                logger.warning("Stage cache (hints) read failed: %s", exc)
                key = None
        if hints is None:
            with _SEGMENTATION_LOCK:
                hints = _detect_semantic_hints_safely(input_image_paths, views=views)
            if cache is not None and key is not None and hints is not None:
                try:
                    cache.put_hints(key, hints)
                except Exception as exc:
                    logger.warning("Stage cache (hints) write failed: %s", exc)
    except Exception as exc:
        logger.warning("2D semantic part tagging failed, continuing without hints: %s", exc)
        hints = None
    return hints, round((time.perf_counter() - start) * 1000.0, 2)


def _wait_for_model_preload() -> None:
    """Block until the background preload finishes so models are never loaded twice concurrently."""
    if _PRELOAD_DONE.is_set():
        return
    logger.info("Chờ preload model nền hoàn tất trước khi xử lý request...")
    if not _PRELOAD_DONE.wait(timeout=_PRELOAD_WAIT_TIMEOUT_SECONDS):
        logger.warning(
            "Preload model chưa xong sau %.0fs; tiếp tục xử lý request.",
            _PRELOAD_WAIT_TIMEOUT_SECONDS,
        )


def _run_conversion_pipeline(
    input_image_paths: Sequence[Path],
    intermediate_glb_path: Path,
    output_ldr_path: Path,
    resolution: int,
    save_artifacts: bool,
    views: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Execute AI mesh generation and LEGO conversion while measuring per-step latency."""
    pipeline_start = time.perf_counter()
    latency_ms: Dict[str, Optional[float]] = {
        "ai_step": None,
        "segment_step": None,
        "voxel_step": None,
        "total": None,
    }
    external_glb_path: Optional[Path] = None

    # Avoid racing the background preload thread on first-time model loading.
    _wait_for_model_preload()

    # Segmentation only needs the input images, so it overlaps with mesh generation.
    segment_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="segmentation")
    segment_future = segment_executor.submit(
        _timed_semantic_hints, list(input_image_paths), views
    )

    ai_start = time.perf_counter()
    try:
        mesh_cache = _stage_cache_module()
        mesh_key = None
        generated_path_str = None
        if mesh_cache is not None:
            try:
                mesh_key = mesh_cache.mesh_key(input_image_paths, views)
                if mesh_cache.get_mesh(mesh_key, intermediate_glb_path):
                    generated_path_str = str(intermediate_glb_path)
            except Exception as exc:
                logger.warning("Stage cache (mesh) read failed: %s", exc)
                mesh_key = None
        if generated_path_str is None:
            generated_path_str = _invoke_image_to_glb(
                image_to_glb,
                input_image_paths,
                intermediate_glb_path,
                views=views,
            )
            if mesh_cache is not None and mesh_key is not None and generated_path_str:
                try:
                    mesh_cache.put_mesh(mesh_key, Path(generated_path_str))
                except Exception as exc:
                    logger.warning("Stage cache (mesh) write failed: %s", exc)
    except Exception as exc:
        segment_executor.shutdown(wait=False, cancel_futures=True)
        latency_ms["ai_step"] = round((time.perf_counter() - ai_start) * 1000.0, 2)
        latency_ms["total"] = round((time.perf_counter() - pipeline_start) * 1000.0, 2)
        logger.exception("3D mesh generation failed in ai-pipeline")
        raise _PipelineExecutionError(
            status_code=500,
            detail=f"Quá trình dựng mô hình 3D thất bại: {exc}",
            error_traceback=traceback.format_exc(),
            latency_ms=latency_ms,
        ) from exc

    latency_ms["ai_step"] = round((time.perf_counter() - ai_start) * 1000.0, 2)

    generated_glb_path = (
        Path(generated_path_str) if generated_path_str else intermediate_glb_path
    )
    if not generated_glb_path.is_file() or generated_glb_path.stat().st_size == 0:
        segment_executor.shutdown(wait=False, cancel_futures=True)
        latency_ms["total"] = round((time.perf_counter() - pipeline_start) * 1000.0, 2)
        try:
            raise RuntimeError("Missing or empty output .glb file from image_to_glb().")
        except RuntimeError:
            tb = traceback.format_exc()
        raise _PipelineExecutionError(
            status_code=500,
            detail="Quá trình dựng mô hình 3D thất bại: không tìm thấy file .glb đầu ra hợp lệ.",
            error_traceback=tb,
            latency_ms=latency_ms,
        )

    # Track external path if image_to_glb wrote elsewhere, and normalize to 02_intermediate.glb
    if generated_glb_path.resolve() != intermediate_glb_path.resolve():
        external_glb_path = generated_glb_path
        if save_artifacts:
            shutil.copy2(generated_glb_path, intermediate_glb_path)
            glb_for_engine = intermediate_glb_path
        else:
            glb_for_engine = generated_glb_path
    else:
        glb_for_engine = intermediate_glb_path

    # Join the concurrent segmentation (non-fatal: failures yield no hints).
    semantic_hints: Optional[List[Dict[str, Any]]] = None
    try:
        semantic_hints, segment_ms = segment_future.result()
        latency_ms["segment_step"] = segment_ms
    except Exception as exc:
        logger.warning("Semantic segmentation task failed, continuing without hints: %s", exc)
    finally:
        segment_executor.shutdown(wait=False)

    voxel_start = time.perf_counter()
    try:
        if semantic_hints is not None and _supports_kwarg(glb_to_ldr, "semantic_hints"):
            result = glb_to_ldr(
                str(glb_for_engine),
                resolution=resolution,
                semantic_hints=semantic_hints,
            )
        else:
            result = glb_to_ldr(str(glb_for_engine), resolution=resolution)
    except Exception as exc:
        latency_ms["voxel_step"] = round(
            (time.perf_counter() - voxel_start) * 1000.0, 2
        )
        latency_ms["total"] = round((time.perf_counter() - pipeline_start) * 1000.0, 2)
        logger.exception("Engine voxelization/LDraw export failed")
        raise _PipelineExecutionError(
            status_code=500,
            detail=f"Quá trình chuyển đổi sang gạch LEGO (.ldr) thất bại: {exc}",
            error_traceback=traceback.format_exc(),
            latency_ms=latency_ms,
            external_glb_path=external_glb_path,
        ) from exc

    latency_ms["voxel_step"] = round((time.perf_counter() - voxel_start) * 1000.0, 2)

    if save_artifacts:
        output_ldr_path.write_text(result["ldr_content"], encoding="utf-8")

    latency_ms["total"] = round((time.perf_counter() - pipeline_start) * 1000.0, 2)
    return {
        "result": result,
        "latency_ms": latency_ms,
        "external_glb_path": external_glb_path,
    }


def _write_metadata(
    run_dir: Path,
    run_id: str,
    timestamp: str,
    resolution: int,
    filenames: List[Optional[str]],
    views: Optional[List[str]],
    latency_ms: Dict[str, Optional[float]],
    status: str,
    bom: Optional[List[Dict[str, Any]]] = None,
    stats: Optional[Dict[str, Any]] = None,
    error_traceback: Optional[str] = None,
) -> None:
    """Persist structured run metadata to `{run_dir}/metadata.json`."""
    metadata = {
        "run_id": run_id,
        "timestamp": timestamp,
        "input_params": {
            "resolution": resolution,
            "mock_mode": _is_mock_mode(),
            "filename": filenames[0] if filenames else None,
            "filenames": filenames,
            "image_count": len(filenames),
            "views": views,
        },
        "latency_ms": latency_ms,
        "bom": bom,
        "stats": stats,
        "status": status,
        "error_traceback": error_traceback,
    }
    metadata_path = run_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _resolve_safe_run_dir(run_id: str) -> Path:
    """Validate `run_id` and return the resolved directory inside `DEBUG_DIR`."""
    if not SAFE_RUN_ID_RE.match(run_id):
        raise HTTPException(
            status_code=400,
            detail="Mã run_id không hợp lệ.",
        )
    debug_dir = _get_debug_dir()
    run_dir = (debug_dir / run_id).resolve()
    if run_dir.parent != debug_dir:
        raise HTTPException(
            status_code=400,
            detail="Mã run_id không hợp lệ.",
        )
    return run_dir


def _log_startup_config() -> None:
    """Log active runtime configuration without exposing secret API keys."""
    mock_mode = _is_mock_mode()
    ai_provider = os.environ.get("AI_3D_PROVIDER", "").strip() or "auto"
    if mock_mode:
        mock_shape = os.environ.get("MOCK_SHAPE", "").strip() or "extrude"
        logger.info(
            "Startup config: MOCK_MODE=true, MOCK_SHAPE=%s, AI_3D_PROVIDER=%s",
            mock_shape,
            ai_provider,
        )
    else:
        api_key_status = "configured" if os.environ.get("AI_3D_API_KEY", "").strip() else "unset"
        logger.info(
            "Startup config: MOCK_MODE=false, AI_3D_PROVIDER=%s, AI_3D_API_KEY=%s",
            ai_provider,
            api_key_status,
        )


def _preload_step(label: str, fn: Callable[[], Any]) -> None:
    """Run one preload step, logging duration; failures are logged and never propagate."""
    start = time.perf_counter()
    try:
        fn()
        logger.info("Preload %s xong trong %.1fs", label, time.perf_counter() - start)
    except Exception as exc:
        logger.warning("Preload %s thất bại (bỏ qua, sẽ nạp lười khi cần): %s", label, exc)


def _is_warmup_enabled() -> bool:
    """BRICK_PRELOAD_WARMUP (default off); '1' enables the dummy first-inference warm-up."""
    return _is_truthy(os.environ.get("BRICK_PRELOAD_WARMUP"), default=False)


def _warmup_segmentation(seg_mod: Any) -> None:
    """Run the real semantic-hint path once on a tiny synthetic image (CLIPSeg/SlimSAM/DINOv2)."""
    detect_fn = getattr(seg_mod, "detect_lego_semantic_regions", None)
    if not callable(detect_fn):
        return
    import numpy as np
    from PIL import Image

    canvas = np.full((160, 240, 3), 235, dtype=np.uint8)
    canvas[75:125, 30:210] = (60, 160, 60)
    canvas[50:75, 70:170] = (90, 190, 90)
    canvas[112:145, 50:85] = (20, 20, 20)
    canvas[112:145, 155:190] = (20, 20, 20)
    with tempfile.TemporaryDirectory(prefix="brick_warmup_") as tmp:
        img_path = Path(tmp) / "warmup.png"
        Image.fromarray(canvas, mode="RGB").save(img_path)
        with _SEGMENTATION_LOCK:
            detect_fn([str(img_path)], views=["front"])


def _run_warmup(seg_mod: Any) -> None:
    """Warm first-inference cost (MPS kernel build) with dummy passes; failures are only logged.

    The cold-start gap of the first request was first-inference cost of TripoSR/rembg (model
    weights were already loaded by preload), not segmentation.
    """
    mesh_mod = _load_ai_pipeline_module("mesh_generator")
    warm_fn = getattr(mesh_mod, "warmup_local_triposr", None) if mesh_mod is not None else None
    if callable(warm_fn):
        _preload_step("warm-up TripoSR + rembg", warm_fn)
    if seg_mod is not None:
        _preload_step("warm-up segmentation", lambda: _warmup_segmentation(seg_mod))


def _preload_models() -> None:
    """Warm model caches via the ai-pipeline loader functions. Never raises; sets `_PRELOAD_DONE`."""
    try:
        provider = os.environ.get("AI_3D_PROVIDER", "").strip().lower()
        if provider == "local":

            def _triposr() -> None:
                import torch

                mesh_mod = _load_ai_pipeline_module("mesh_generator")
                if mesh_mod is None:
                    raise RuntimeError("Không tìm thấy ai-pipeline/mesh_generator.py")
                device = mesh_mod._select_local_device(torch)
                model_id = (
                    os.environ.get("LOCAL_3D_MODEL", mesh_mod.LOCAL_TRIPOSR_DEFAULT_MODEL).strip()
                    or mesh_mod.LOCAL_TRIPOSR_DEFAULT_MODEL
                )
                chunk_size = int(
                    os.environ.get(
                        "LOCAL_3D_CHUNK_SIZE", str(mesh_mod.LOCAL_TRIPOSR_DEFAULT_CHUNK_SIZE)
                    )
                )
                mesh_mod._get_local_triposr_pipeline(model_id, device, chunk_size)

            _preload_step("TripoSR + rembg", _triposr)

        seg_mod = None
        vm_mod = None
        try:
            seg_mod = _load_ai_pipeline_module("part_segmenter")
            vm_mod = _load_ai_pipeline_module("visual_matcher")
        except Exception as exc:
            logger.warning("Preload: không nạp được module segmentation: %s", exc)

        if vm_mod is not None:
            import torch

            dino_id = (
                os.environ.get("DINOV2_MODEL_ID", vm_mod.DEFAULT_DINOV2_MODEL).strip()
                or vm_mod.DEFAULT_DINOV2_MODEL
            )
            sam_id = (
                os.environ.get("SAM_MODEL_ID", vm_mod.DEFAULT_SAM_MODEL).strip()
                or vm_mod.DEFAULT_SAM_MODEL
            )
            device = vm_mod._select_device(torch)
            _preload_step("DINOv2", lambda: vm_mod._load_dinov2(dino_id, device=device))
            _preload_step("SlimSAM", lambda: vm_mod._load_sam(sam_id, device=device))
            _preload_step(
                "DINOv2 LDraw index",
                lambda: vm_mod.build_or_load_ldraw_reference_index(dino_id),
            )

        if seg_mod is not None:
            clipseg_id = (
                os.environ.get("CLIPSEG_MODEL_ID", seg_mod.DEFAULT_CLIPSEG_MODEL).strip()
                or seg_mod.DEFAULT_CLIPSEG_MODEL
            )
            _preload_step("CLIPSeg", lambda: seg_mod._load_clipseg_pipeline(clipseg_id))

        # Warm-up runs inside the same thread, before `_PRELOAD_DONE` is set, so requests wait for it.
        if _is_warmup_enabled() and provider == "local":
            _run_warmup(seg_mod)
    except Exception as exc:
        logger.warning("Preload model nền gặp lỗi (bỏ qua): %s", exc)
    finally:
        _PRELOAD_DONE.set()


def _start_model_preload() -> Optional[threading.Thread]:
    """Start the background preload thread unless MOCK_MODE is enabled; startup is not blocked."""
    if _is_mock_mode():
        return None
    _PRELOAD_DONE.clear()
    thread = threading.Thread(target=_preload_models, name="model-preload", daemon=True)
    try:
        thread.start()
    except Exception as exc:
        logger.warning("Không khởi động được thread preload model: %s", exc)
        _PRELOAD_DONE.set()
        return None
    return thread


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load `.env`, log config, run retention cleanup, and preload models in the background."""
    load_project_env()
    _log_startup_config()
    cleanup_debug_runs()
    _start_model_preload()
    yield


app = FastAPI(
    title="Brick Reverse AI Backend",
    description="API chuyển đổi ảnh 2D sang mô hình gạch LEGO (.ldr) và danh sách BOM.",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Run-Id", "X-Mock-Mode"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Normalize FastAPI request validation errors to SHARED_CONTRACT.md 400 format."""
    errors = exc.errors()
    message = "; ".join(
        f"{'.'.join(str(loc) for loc in err.get('loc', []))}: {err.get('msg', '')}"
        for err in errors
    )
    return JSONResponse(
        status_code=400,
        content={"detail": f"Tham số đầu vào không hợp lệ: {message}"},
    )


@app.get("/health")
async def health_check() -> Dict[str, str]:
    """Simple health check endpoint."""
    return {"status": "ok"}


@app.post(
    "/api/convert",
    response_model=ConvertResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
async def convert_image(
    response: Response,
    background_tasks: BackgroundTasks,
    images: Optional[List[UploadFile]] = File(
        default=None,
        description="Danh sách 1-6 ảnh đầu vào (.jpg, .png, .webp)",
    ),
    image: Optional[List[UploadFile]] = File(
        default=None,
        description="Tương thích ngược cho single/multi image dưới key 'image'",
    ),
    views: Optional[str] = Form(
        default=None,
        description='JSON array các góc chụp tương ứng, ví dụ ["front", "left", "back", "right"]',
    ),
    resolution: int = Form(
        DEFAULT_RESOLUTION,
        description="Số stud tối đa theo chiều ngang lớn nhất (16 - 48)",
    ),
) -> Dict[str, Any]:
    """
    Nhận 1-6 ảnh 2D (cùng tùy chọn views) và tham số resolution, sinh mesh .glb qua ai-pipeline,
    sau đó voxel hóa và xuất .ldr + BOM qua engine.
    Khi ENABLE_DEBUG_DUMP=true, lưu toàn bộ artifacts vào debug_runs/{run_id}/.
    """
    raw_uploads: List[UploadFile] = [*(images or []), *(image or [])]
    debug_dump_enabled = _is_debug_dump_enabled()
    work_dir: Optional[Path] = None
    external_glb_path: Optional[Path] = None
    run_id = ""
    timestamp_iso = ""
    filenames: List[Optional[str]] = []
    parsed_views: Optional[List[str]] = None

    try:
        if resolution < MIN_RESOLUTION or resolution > MAX_RESOLUTION:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Tham số resolution phải nằm trong khoảng từ "
                    f"{MIN_RESOLUTION} đến {MAX_RESOLUTION} (nhận được: {resolution})."
                ),
            )

        has_valid_images = any(
            not _is_empty_upload_placeholder(upload) for upload in (images or [])
        )
        has_valid_image = any(
            not _is_empty_upload_placeholder(upload) for upload in (image or [])
        )
        images_filtered = (
            [u for u in (images or []) if not _is_empty_upload_placeholder(u)]
            if (has_valid_image or not has_valid_images)
            else list(images or [])
        )
        image_filtered = (
            [u for u in (image or []) if not _is_empty_upload_placeholder(u)]
            if (has_valid_images or not has_valid_image)
            else list(image or [])
        )
        uploaded_files = images_filtered + image_filtered

        if not uploaded_files:
            raise HTTPException(
                status_code=400,
                detail="Vui lòng tải lên ít nhất 1 ảnh đầu vào.",
            )
        if len(uploaded_files) > MAX_IMAGES:
            raise HTTPException(
                status_code=400,
                detail=f"Chỉ hỗ trợ tối đa {MAX_IMAGES} ảnh các góc trong một lần chuyển đổi.",
            )

        parsed_views = _parse_views(views, expected_count=len(uploaded_files))

        validated_images: List[Tuple[Optional[str], str, bytes]] = []
        for upload in uploaded_files:
            ext = _resolve_image_extension(upload.filename, upload.content_type)
            image_bytes = await upload.read()
            if not image_bytes:
                raise HTTPException(
                    status_code=400,
                    detail="File ảnh tải lên bị rỗng.",
                )
            validated_images.append((upload.filename, ext, image_bytes))

        run_id, timestamp_iso = _generate_run_id()
        filenames = [item[0] for item in validated_images]

        if debug_dump_enabled:
            work_dir = _get_debug_dir() / run_id
            work_dir.mkdir(parents=True, exist_ok=True)
            intermediate_glb_path = work_dir / "02_intermediate.glb"
            output_ldr_path = work_dir / "03_output.ldr"
        else:
            work_dir = Path(tempfile.mkdtemp(prefix="brick_reverse_"))
            intermediate_glb_path = work_dir / "model.glb"
            output_ldr_path = work_dir / "output.ldr"

        input_image_paths: List[Path] = []
        total_images = len(validated_images)
        for idx, (_, ext, image_bytes) in enumerate(validated_images, start=1):
            if debug_dump_enabled:
                filename_on_disk = (
                    f"01_input{ext}"
                    if total_images == 1
                    else f"01_input_{idx:02d}{ext}"
                )
            else:
                filename_on_disk = (
                    f"input{ext}"
                    if total_images == 1
                    else f"input_{idx:02d}{ext}"
                )
            img_path = work_dir / filename_on_disk
            img_path.write_bytes(image_bytes)
            input_image_paths.append(img_path)

        pipeline_out = await run_in_threadpool(
            _run_conversion_pipeline,
            input_image_paths,
            intermediate_glb_path,
            output_ldr_path,
            resolution,
            debug_dump_enabled,
            parsed_views,
        )
        result = pipeline_out["result"]
        latency_ms = pipeline_out["latency_ms"]
        external_glb_path = pipeline_out["external_glb_path"]

        if debug_dump_enabled:
            _write_metadata(
                run_dir=work_dir,
                run_id=run_id,
                timestamp=timestamp_iso,
                resolution=resolution,
                filenames=filenames,
                views=parsed_views,
                latency_ms=latency_ms,
                status="success",
                bom=result["bom"],
                stats=result["stats"],
                error_traceback=None,
            )
            background_tasks.add_task(cleanup_debug_runs)

        response.headers["X-Run-Id"] = run_id
        response.headers["X-Mock-Mode"] = "true" if _is_mock_mode() else "false"

        return {
            "run_id": run_id,
            **result,
        }
    except _PipelineExecutionError as exc:
        external_glb_path = exc.external_glb_path
        if debug_dump_enabled and work_dir is not None:
            _write_metadata(
                run_dir=work_dir,
                run_id=run_id,
                timestamp=timestamp_iso,
                resolution=resolution,
                filenames=filenames,
                views=parsed_views,
                latency_ms=exc.latency_ms,
                status="failed",
                error_traceback=exc.error_traceback,
            )
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected error during /api/convert")
        if debug_dump_enabled and work_dir is not None:
            _write_metadata(
                run_dir=work_dir,
                run_id=run_id,
                timestamp=timestamp_iso,
                resolution=resolution,
                filenames=filenames,
                views=parsed_views,
                latency_ms={
                    "ai_step": None,
                    "segment_step": None,
                    "voxel_step": None,
                    "total": None,
                },
                status="failed",
                error_traceback=traceback.format_exc(),
            )
        raise HTTPException(
            status_code=500,
            detail=f"Lỗi xử lý chuyển đổi mô hình 3D: {exc}",
        ) from exc
    finally:
        for upload in raw_uploads:
            await upload.close()
        if external_glb_path is not None and work_dir is not None:
            try:
                resolved_ext = external_glb_path.resolve()
                resolved_work = work_dir.resolve()
                if resolved_ext.is_file() and not resolved_ext.is_relative_to(resolved_work):
                    resolved_ext.unlink(missing_ok=True)
            except OSError:
                logger.warning("Failed to remove external temporary GLB: %s", external_glb_path)
        if not debug_dump_enabled and work_dir is not None:
            shutil.rmtree(work_dir, ignore_errors=True)


@app.get("/api/debug/runs", response_model=List[DebugRunSummary])
async def list_debug_runs() -> List[Dict[str, Any]]:
    """Trả về danh sách 20 lần chạy gần nhất từ DEBUG_DIR."""
    debug_dir = _get_debug_dir()
    if not debug_dir.is_dir():
        return []

    summaries: List[Dict[str, Any]] = []
    for entry in debug_dir.iterdir():
        if not entry.is_dir():
            continue
        metadata_path = entry / "metadata.json"
        run_id = entry.name
        status = "unknown"
        timestamp: Optional[str] = None
        total_bricks: Optional[int] = None

        if metadata_path.is_file():
            try:
                data = json.loads(metadata_path.read_text(encoding="utf-8"))
                run_id = str(data.get("run_id") or entry.name)
                status = str(data.get("status") or "unknown")
                timestamp = data.get("timestamp")
                stats = data.get("stats")
                if isinstance(stats, dict) and stats.get("total_bricks") is not None:
                    total_bricks = int(stats["total_bricks"])
            except Exception:
                logger.warning("Failed to parse metadata.json in %s", entry)

        summaries.append(
            {
                "run_id": run_id,
                "status": status,
                "timestamp": timestamp,
                "total_bricks": total_bricks,
            }
        )

    summaries.sort(
        key=lambda item: (item["timestamp"] or "", item["run_id"]),
        reverse=True,
    )
    return summaries[:MAX_DEBUG_RUNS_LIST]


@app.get(
    "/api/debug/runs/{run_id}",
    response_model=DebugRunDetailResponse,
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
async def get_debug_run_detail(run_id: str) -> Dict[str, Any]:
    """Trả về chi tiết metadata.json và nội dung/link file .ldr của một phiên chạy."""
    run_dir = _resolve_safe_run_dir(run_id)
    metadata_path = run_dir / "metadata.json"
    if not run_dir.is_dir() or not metadata_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Không tìm thấy dữ liệu debug cho phiên chạy '{run_id}'.",
        )

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Không thể đọc metadata.json của phiên chạy '{run_id}': {exc}",
        ) from exc

    ldr_path = run_dir / "03_output.ldr"
    ldr_content: Optional[str] = None
    ldr_url: Optional[str] = None
    if ldr_path.is_file():
        ldr_content = ldr_path.read_text(encoding="utf-8")
        ldr_url = f"/api/debug/runs/{run_id}/ldr"

    return {
        "run_id": run_id,
        "metadata": metadata,
        "ldr_content": ldr_content,
        "ldr_url": ldr_url,
    }


@app.get(
    "/api/debug/runs/{run_id}/ldr",
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
async def get_debug_run_ldr_file(run_id: str) -> PlainTextResponse:
    """Trả về trực tiếp nội dung file 03_output.ldr để tải hoặc xem lại trên trình duyệt."""
    run_dir = _resolve_safe_run_dir(run_id)
    ldr_path = run_dir / "03_output.ldr"
    if not ldr_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Không tìm thấy file .ldr cho phiên chạy '{run_id}'.",
        )

    return PlainTextResponse(
        content=ldr_path.read_text(encoding="utf-8"),
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'inline; filename="{run_id}.ldr"'},
    )
