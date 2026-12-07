"""AI Pipeline module for converting 2D MOC/object photos into colored 3D .glb meshes."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import mimetypes
import os
from pathlib import Path
import sys
import tempfile
import time
import types
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union
import urllib.error
import urllib.request
import uuid

import numpy as np
from PIL import Image, ImageOps
import trimesh

try:
    from fs_utils import replace_with_retry
except ImportError:  # module loaded by file path: make the sibling importable
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from fs_utils import replace_with_retry

TRIPO_DEFAULT_BASE_URL = "https://openapi.tripo3d.ai/v3"
TRIPO_DEFAULT_MODEL = "v3.1-20260211"

REPLICATE_DEFAULT_BASE_URL = "https://api.replicate.com/v1"
REPLICATE_TRELLIS_VERSION = "e8f6c45206993f297372f5436b90350817bd9b4a0d52d2a76df50c1c8afa2b3c"
REPLICATE_INSTANTMESH_VERSION = "4f151757fd04d508b84f2192a17f58d11673971f05d9cb1fd8bd8149c6fc7cbb"

HUGGINGFACE_DEFAULT_SPACE = "tencent/Hunyuan3D-2mv"
HUGGINGFACE_DEFAULT_SPACES = (
    "tencent/Hunyuan3D-2mv",
    "trellis-community/TRELLIS",
)

LOCAL_TRIPOSR_DEFAULT_MODEL = "stabilityai/TripoSR"
LOCAL_TRIPOSR_DEFAULT_MC_RESOLUTION = 256
LOCAL_TRIPOSR_DEFAULT_CHUNK_SIZE = 8192
LOCAL_TRIPOSR_DECIMATE_TRIGGER_FACES = 50000
LOCAL_TRIPOSR_DECIMATE_TARGET_FACES = 40000

LONG_AXIS_ELONGATION_RATIO = 1.3
SIDE_HEIGHT_TOLERANCE_RATIO = 1.5
ABSURD_HEIGHT_RATIO = 0.9
PROJECTION_MIN_SILHOUETTE_IOU = 0.65
_PROJECTION_EXCLUDED_ROLES = {"top", "three_quarter"}
_PRIMARY_ROLE_SCORES = {
    "front": 3.0,
    "three_quarter": 2.8,
    "back": 2.6,
    "top": 1.0,
    "left": 0.5,
    "right": 0.5,
}

_LOGGER = logging.getLogger(__name__)
_FOREGROUND_CACHE: Dict[Tuple[str, int, bool], Optional[Tuple[np.ndarray, np.ndarray]]] = {}
_FOREGROUND_CACHE_MAX_ENTRIES = 24

DEFAULT_POLL_INTERVAL_SECONDS = 3.0
DEFAULT_TIMEOUT_SECONDS = 300.0
REPLICATE_INLINE_DATA_URI_LIMIT_BYTES = 512 * 1024
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_INPUT_IMAGES = 6
ALLOWED_VIEWS = {"front", "left", "back", "right", "top", "other"}
TRIPO_CANONICAL_VIEWS = ("front", "left", "back", "right")

# Vibrant sRGB colors aligned with common LEGO LDraw palette entries
_MOCK_LEGO_PALETTE_RGBA = np.array(
    [
        [201, 26, 9, 255],     # Red (4)
        [0, 85, 191, 255],     # Blue (1)
        [242, 205, 55, 255],   # Yellow (14)
        [35, 120, 65, 255],    # Green (2)
        [254, 138, 24, 255],   # Orange (25)
        [255, 255, 255, 255],  # White (15)
        [146, 57, 120, 255],   # Magenta (26)
        [7, 139, 201, 255],    # Dark Azure (321)
    ],
    dtype=np.uint8,
)


class MeshGenerationError(RuntimeError):
    """Raised when remote 3D mesh generation, polling, or download fails."""


def _is_truthy(value: Optional[str]) -> bool:
    """Return True for truthy environment flag strings (e.g. 'true', 'True', '1')."""
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _get_float_env(name: str, default: float) -> float:
    """Parse a positive float from environment variables with a safe fallback."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        parsed = float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}") from exc
    if parsed <= 0:
        raise ValueError(f"Environment variable {name} must be positive, got {parsed}")
    return parsed


def _validate_image_path(image_path: str) -> Path:
    """Validate that image_path points to an existing, non-empty supported image file."""
    if not image_path or not isinstance(image_path, str):
        raise ValueError("image_path must be a non-empty file path string.")
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Input image file is empty: {image_path}")
    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported image extension {path.suffix!r}; "
            f"expected one of {sorted(SUPPORTED_IMAGE_EXTENSIONS)}"
        )
    return path


def _normalize_image_inputs(
    image_path: Union[str, Sequence[str]],
    views: Optional[Sequence[str]] = None,
) -> Tuple[List[Path], Optional[List[str]]]:
    """Normalize and validate 1..6 image paths and optional view labels."""
    if isinstance(image_path, str):
        raw_paths: List[str] = [image_path]
    elif isinstance(image_path, Sequence) and not isinstance(image_path, (bytes, bytearray)):
        raw_paths = list(image_path)
    else:
        raise ValueError("image_path must be a file path string or a sequence of file path strings.")

    if not raw_paths:
        raise ValueError("At least 1 input image path is required.")
    if len(raw_paths) > MAX_INPUT_IMAGES:
        raise ValueError(f"At most {MAX_INPUT_IMAGES} input images are supported, got {len(raw_paths)}.")

    image_files = [_validate_image_path(path_item) for path_item in raw_paths]

    if views is None:
        return image_files, None

    if isinstance(views, (str, bytes, bytearray)) or not isinstance(views, Sequence):
        raise ValueError("views must be a sequence of view labels matching image_path.")

    raw_views = list(views)
    if len(raw_views) != len(image_files):
        raise ValueError(
            f"views length ({len(raw_views)}) must match number of input images ({len(image_files)})."
        )

    normalized_views: List[str] = []
    for raw_view in raw_views:
        if not isinstance(raw_view, str):
            raise ValueError(f"Invalid view label {raw_view!r}; expected a string.")
        view_key = raw_view.strip().lower()
        if view_key not in ALLOWED_VIEWS:
            raise ValueError(
                f"Unsupported view label {raw_view!r}; expected one of {sorted(ALLOWED_VIEWS)}."
            )
        normalized_views.append(view_key)

    return image_files, normalized_views


def _prepare_output_path(output_glb_path: str) -> Path:
    """Validate output_glb_path and ensure its parent directory exists."""
    if not output_glb_path or not isinstance(output_glb_path, str):
        raise ValueError("output_glb_path must be a non-empty file path string.")
    out_path = Path(output_glb_path)
    if out_path.suffix.lower() != ".glb":
        raise ValueError(f"output_glb_path must have a .glb extension, got {output_glb_path!r}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return out_path


def _guess_mime_type(file_path: Path) -> str:
    """Determine image MIME type from file extension."""
    mime_type, _ = mimetypes.guess_type(str(file_path))
    if mime_type:
        return mime_type
    ext_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }
    return ext_map.get(file_path.suffix.lower(), "application/octet-stream")


def _write_glb_bytes(data: bytes, output_path: Path) -> str:
    """Verify binary glTF (.glb) header and write atomically to output_path."""
    if len(data) < 12 or data[:4] != b"glTF":
        raise MeshGenerationError("Downloaded payload is not a valid binary .glb (missing 'glTF' header).")

    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".glb", dir=str(output_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        replace_with_retry(tmp_path, output_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return str(output_path)


def _encode_multipart_form_data(
    field_name: str,
    filename: str,
    content: bytes,
    content_type: str,
) -> Tuple[bytes, str]:
    """Build a multipart/form-data request body and its Content-Type header."""
    boundary = f"----BrickReverseBoundary{uuid.uuid4().hex}"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8") + content + f"\r\n--{boundary}--\r\n".encode("utf-8")
    return body, f"multipart/form-data; boundary={boundary}"


def _http_request(
    url: str,
    method: str = "GET",
    headers: Optional[Dict[str, str]] = None,
    data: Optional[bytes] = None,
    timeout: float = 60.0,
) -> bytes:
    """Execute an HTTP request using urllib and translate errors into MeshGenerationError."""
    req = urllib.request.Request(url=url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise MeshGenerationError(
            f"HTTP {exc.code} calling {url}: {err_body[:500]}"
        ) from exc
    except urllib.error.URLError as exc:
        raise MeshGenerationError(f"Network error calling {url}: {exc.reason}") from exc


def _http_json(
    url: str,
    method: str = "GET",
    headers: Optional[Dict[str, str]] = None,
    json_payload: Optional[Dict[str, Any]] = None,
    raw_body: Optional[bytes] = None,
    timeout: float = 60.0,
) -> Dict[str, Any]:
    """Send an HTTP request and parse a JSON object response."""
    req_headers = dict(headers or {})
    body = raw_body
    if json_payload is not None:
        body = json.dumps(json_payload).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")

    raw_resp = _http_request(url=url, method=method, headers=req_headers, data=body, timeout=timeout)
    try:
        parsed = json.loads(raw_resp.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MeshGenerationError(f"Invalid JSON response from {url}: {exc}") from exc

    if not isinstance(parsed, dict):
        raise MeshGenerationError(f"Expected JSON object from {url}, got {type(parsed).__name__}")
    return parsed


def _validate_glb_geometry(glb_path: Path) -> None:
    """Verify via trimesh.load that a .glb file contains at least one non-empty Trimesh."""
    try:
        loaded = trimesh.load(str(glb_path), force=None)
        if isinstance(loaded, trimesh.Scene):
            meshes = [
                m
                for m in loaded.dump(concatenate=False)
                if isinstance(m, trimesh.Trimesh) and len(m.vertices) > 0 and len(m.faces) > 0
            ]
        elif isinstance(loaded, trimesh.Trimesh):
            meshes = [loaded] if len(loaded.vertices) > 0 and len(loaded.faces) > 0 else []
        else:
            meshes = []
    except Exception as exc:
        raise MeshGenerationError(f"Downloaded .glb failed geometry validation: {exc}") from exc

    if not meshes:
        raise MeshGenerationError(
            "Downloaded .glb contains no valid Trimesh geometry (empty vertices or faces)."
        )


def _download_glb(url: str, output_path: Path, headers: Optional[Dict[str, str]] = None) -> str:
    """Download a remote .glb file, persist it atomically, and validate its 3D geometry."""
    glb_bytes = _http_request(url=url, method="GET", headers=headers, timeout=120.0)
    saved_path = _write_glb_bytes(glb_bytes, output_path)
    try:
        _validate_glb_geometry(output_path)
    except Exception:
        output_path.unlink(missing_ok=True)
        raise
    return saved_path


def _extract_foreground_mask(rgba: np.ndarray) -> np.ndarray:
    """
    Compute a boolean foreground mask (H, W) from an RGBA image array.
    Uses alpha >= 128 when meaningful transparency exists; otherwise segments against
    median border RGB with Euclidean distance > 28 (and strips soft gray studio shadows
    on bright neutral backgrounds), falling back to full image if empty.
    """
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3]

    if np.any(alpha < 128):
        mask = alpha >= 128
    else:
        rgb_f = rgb.astype(np.float32)
        border_pixels = np.concatenate(
            [rgb_f[0, :], rgb_f[-1, :], rgb_f[:, 0], rgb_f[:, -1]],
            axis=0,
        )
        bg_rgb = np.median(border_pixels, axis=0)
        dist = np.linalg.norm(rgb_f - bg_rgb, axis=2)
        mask = dist > 28.0

        # Strip soft near-achromatic studio shadows on bright neutral backgrounds
        bg_min = float(np.min(bg_rgb))
        bg_chroma = float(np.max(bg_rgb) - np.min(bg_rgb))
        if bg_min > 200.0 and bg_chroma < 25.0:
            px_chroma = np.max(rgb_f, axis=2) - np.min(rgb_f, axis=2)
            luma_weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
            px_luma = rgb_f @ luma_weights
            bg_luma = float(bg_rgb @ luma_weights)
            shadow_mask = (px_chroma < 22.0) & (dist < 68.0) & (px_luma <= bg_luma)
            mask &= ~shadow_mask

    min_fg_pixels = max(1, int(0.005 * mask.size))
    if int(mask.sum()) < min_fg_pixels:
        mask = np.ones(mask.shape, dtype=bool)
    return mask


def _load_rgba_thumbnailed(image_path: Path, max_dim: int = 56) -> np.ndarray:
    """Open image, apply EXIF orientation, convert to RGBA, and cap max dimension."""
    with Image.open(image_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img).convert("RGBA")
        if max(img.size) > max_dim:
            img.thumbnail((max_dim, max_dim), Image.Resampling.NEAREST)
        return np.asarray(img, dtype=np.uint8)


def _select_mock_view_indices(
    num_images: int,
    views: Optional[Sequence[str]],
    image_paths: Optional[Sequence[Path]] = None,
    rembg_session: Optional[Any] = None,
) -> Tuple[int, Optional[int]]:
    """Choose primary (front) index and optional back index from view labels.

    When image_paths is given, silhouettes are compared against candidate roles so a mislabeled
    side/top photo is not picked as the primary image.
    """
    if views and "front" in views:
        primary_idx = list(views).index("front")
    else:
        primary_idx = 0

    if num_images < 2:
        return primary_idx, None

    if image_paths is not None and len(image_paths) == num_images:
        try:
            infos = _analyze_views(image_paths, views, rembg_session)
            primary_idx = _choose_primary_view_index(infos, views, primary_idx)
        except Exception:
            pass

    if views:
        for idx, view_name in enumerate(views):
            if idx != primary_idx and view_name == "back":
                return primary_idx, idx

    fallback_back = next(idx for idx in range(num_images) if idx != primary_idx)
    return primary_idx, fallback_back


def _project_back_view_rgb(
    back_path: Path,
    front_rgb: np.ndarray,
    x_min_grid: int,
    x_max_grid: int,
    y_min_grid: int,
    y_max_grid: int,
    max_dim: int = 56,
) -> np.ndarray:
    """Crop/mirror/resize a secondary back-view image to match the primary foreground bbox."""
    back_rgba = _load_rgba_thumbnailed(back_path, max_dim=max_dim)
    back_mask = _extract_foreground_mask(back_rgba)
    bys, bxs = np.nonzero(back_mask)
    bx0, bx1 = int(bxs.min()), int(bxs.max()) + 1
    by0, by1 = int(bys.min()), int(bys.max()) + 1

    # Mirror horizontally so left of back photo aligns with +X of front silhouette
    crop_rgb = back_rgba[by0:by1, bx0:bx1, :3][:, ::-1, :]
    crop_mask = back_mask[by0:by1, bx0:bx1][:, ::-1]

    fg_w = x_max_grid - x_min_grid
    fg_h = y_max_grid - y_min_grid
    resized_rgb = np.asarray(
        Image.fromarray(crop_rgb, mode="RGB").resize((fg_w, fg_h), Image.Resampling.NEAREST),
        dtype=np.uint8,
    )
    resized_mask = (
        np.asarray(
            Image.fromarray((crop_mask.astype(np.uint8) * 255), mode="L").resize(
                (fg_w, fg_h), Image.Resampling.NEAREST
            ),
            dtype=np.uint8,
        )
        >= 128
    )

    projected_rgb = front_rgb.copy()
    target_region = projected_rgb[y_min_grid:y_max_grid, x_min_grid:x_max_grid]
    target_region[resized_mask] = resized_rgb[resized_mask]
    return projected_rgb


def _build_extruded_mock_mesh(
    image_paths: Union[Path, Sequence[Path]],
    views: Optional[Sequence[str]] = None,
    max_dim: int = 56,
) -> trimesh.Trimesh:
    """
    Build a symmetric, centered (+Y up, facing +Z) 3D extruded relief mesh from 1..N images.
    Uses the primary ('front' or index 0) image for silhouette/+Z/side faces, and when >=2
    images are provided, projects the 'back' (or 2nd) image onto -Z back faces.
    """
    paths = [image_paths] if isinstance(image_paths, Path) else list(image_paths)
    primary_idx, back_idx = _select_mock_view_indices(len(paths), views)

    rgba = _load_rgba_thumbnailed(paths[primary_idx], max_dim=max_dim)
    mask = _extract_foreground_mask(rgba)
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    fg_w = int(xs.max() - xs.min() + 1)
    fg_h = int(ys.max() - ys.min() + 1)
    fg_max = max(fg_w, fg_h)

    pixel_size = 1.0 / float(fg_max)
    half_z = 0.20  # Total thickness = 0.40 of max foreground dimension (within 0.35-0.45)

    x_min_grid = int(xs.min())
    x_max_grid = int(xs.max()) + 1
    y_min_grid = int(ys.min())
    y_max_grid = int(ys.max()) + 1
    center_x = 0.5 * (x_min_grid + x_max_grid) * pixel_size
    center_y = 0.5 * ((h - y_max_grid) + (h - y_min_grid)) * pixel_size

    front_rgb = rgba[:, :, :3]
    if back_idx is not None:
        back_rgb = _project_back_view_rgb(
            back_path=paths[back_idx],
            front_rgb=front_rgb,
            x_min_grid=x_min_grid,
            x_max_grid=x_max_grid,
            y_min_grid=y_min_grid,
            y_max_grid=y_max_grid,
            max_dim=max_dim,
        )
    else:
        back_rgb = front_rgb

    # Exposed face masks (only outer boundary of the extruded silhouette)
    right_mask = mask.copy()
    right_mask[:, :-1] &= ~mask[:, 1:]
    left_mask = mask.copy()
    left_mask[:, 1:] &= ~mask[:, :-1]
    top_mask = mask.copy()
    top_mask[1:, :] &= ~mask[:-1, :]
    bottom_mask = mask.copy()
    bottom_mask[:-1, :] &= ~mask[1:, :]

    # Each entry: (face_mask, 4 quad corner offsets (ox, oy, oz) in outward CCW order, source_rgb)
    face_specs = [
        (mask, ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)), front_rgb),           # +Z front
        (mask, ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)), back_rgb),            # -Z back
        (right_mask, ((1, 0, 1), (1, 0, 0), (1, 1, 0), (1, 1, 1)), front_rgb),     # +X right
        (left_mask, ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)), front_rgb),      # -X left
        (top_mask, ((0, 1, 1), (1, 1, 1), (1, 1, 0), (0, 1, 0)), front_rgb),       # +Y top
        (bottom_mask, ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)), front_rgb),    # -Y bottom
    ]

    all_vertices = []
    all_faces = []
    all_vcolors = []
    vertex_offset = 0

    for face_mask, corners, color_rgb in face_specs:
        rr, cc = np.nonzero(face_mask)
        count = len(rr)
        if count == 0:
            continue

        x0 = cc.astype(np.float64) * pixel_size - center_x
        x1 = x0 + pixel_size
        y0 = (h - 1 - rr).astype(np.float64) * pixel_size - center_y
        y1 = y0 + pixel_size
        z0 = np.full(count, -half_z, dtype=np.float64)
        z1 = np.full(count, half_z, dtype=np.float64)

        xs_pair = (x0, x1)
        ys_pair = (y0, y1)
        zs_pair = (z0, z1)

        quad_verts = np.empty((count, 4, 3), dtype=np.float64)
        for idx, (ox, oy, oz) in enumerate(corners):
            quad_verts[:, idx, 0] = xs_pair[ox]
            quad_verts[:, idx, 1] = ys_pair[oy]
            quad_verts[:, idx, 2] = zs_pair[oz]

        base = vertex_offset + np.arange(count, dtype=np.int64) * 4
        tri_1 = np.column_stack([base, base + 1, base + 2])
        tri_2 = np.column_stack([base, base + 2, base + 3])

        px_rgba = np.empty((count, 4), dtype=np.uint8)
        px_rgba[:, :3] = color_rgb[rr, cc, :3]
        px_rgba[:, 3] = 255

        all_vertices.append(quad_verts.reshape(-1, 3))
        all_faces.append(np.vstack([tri_1, tri_2]))
        all_vcolors.append(np.repeat(px_rgba[:, np.newaxis, :], 4, axis=1).reshape(-1, 4))
        vertex_offset += count * 4

    vertices = np.vstack(all_vertices)
    faces = np.vstack(all_faces)
    vertex_colors = np.vstack(all_vcolors)

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=vertex_colors)
    return mesh


def _generate_mock_glb(
    output_path: Path,
    shape: str = "extrude",
    image_paths: Optional[Sequence[Path]] = None,
    views: Optional[Sequence[str]] = None,
) -> str:
    """
    Generate a colorful 3D .glb mesh ('extrude'/'image', 'sphere', or 'cube') using trimesh
    for free E2E testing. Vertices are unmerged per face/quad so each region keeps crisp colors.
    """
    normalized_shape = shape.strip().lower()
    if normalized_shape in {"extrude", "image"}:
        if not image_paths:
            raise ValueError("image_paths is required when MOCK_SHAPE is 'extrude' or 'image'.")
        mesh = _build_extruded_mock_mesh(image_paths, views=views)
    elif normalized_shape == "cube":
        mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
        mesh.unmerge_vertices()
        # A triangulated box has 12 faces (2 triangles per face of the cube)
        face_indices = np.arange(len(mesh.faces)) // 2
        face_rgba = _MOCK_LEGO_PALETTE_RGBA[face_indices % len(_MOCK_LEGO_PALETTE_RGBA)]
        vertex_colors = np.repeat(face_rgba, 3, axis=0)
        mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=vertex_colors)
    elif normalized_shape == "sphere":
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        mesh.unmerge_vertices()
        centroids = mesh.triangles_center
        octant_idx = (
            (centroids[:, 0] >= 0).astype(np.int64) * 4
            + (centroids[:, 1] >= 0).astype(np.int64) * 2
            + (centroids[:, 2] >= 0).astype(np.int64)
        )
        face_rgba = _MOCK_LEGO_PALETTE_RGBA[octant_idx]
        vertex_colors = np.repeat(face_rgba, 3, axis=0)
        mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=vertex_colors)
    else:
        raise ValueError(
            f"Unsupported MOCK_SHAPE {shape!r}; expected 'extrude', 'image', 'sphere', or 'cube'."
        )

    glb_bytes = mesh.export(file_type="glb")
    if isinstance(glb_bytes, str):
        glb_bytes = glb_bytes.encode("utf-8")
    return _write_glb_bytes(bytes(glb_bytes), output_path)


def _resolve_provider(api_key: str) -> str:
    """Select 'tripo3d', 'replicate', 'huggingface', or 'local' from AI_3D_PROVIDER or key prefix."""
    provider = os.environ.get("AI_3D_PROVIDER", "auto").strip().lower()
    if provider in {"tripo", "tripo3d"}:
        return "tripo3d"
    if provider == "replicate":
        return "replicate"
    if provider in {"huggingface", "hf", "hf_space", "gradio"}:
        return "huggingface"
    if provider in {"local", "triposr", "local_triposr"}:
        return "local"
    if provider in {"", "auto"}:
        if api_key.startswith("r8_"):
            return "replicate"
        if api_key.startswith("hf_") or (not api_key and os.environ.get("HF_SPACE", "").strip()):
            return "huggingface"
        return "tripo3d"
    raise ValueError(
        f"Unsupported AI_3D_PROVIDER {provider!r}; "
        "expected 'auto', 'tripo3d', 'replicate', 'huggingface', or 'local'."
    )


def _extract_tripo_model_url(task_data: Dict[str, Any]) -> Optional[str]:
    """Extract the .glb download URL from Tripo3D task output."""
    output = task_data.get("output")
    if not isinstance(output, dict):
        return None
    for key in ("model_url", "pbr_model_url", "pbr_model", "model", "base_model"):
        val = output.get(key)
        if isinstance(val, str) and val.startswith("http"):
            return val
        if isinstance(val, dict) and isinstance(val.get("url"), str):
            return val["url"]
    return None


def _upload_tripo_file(
    image_file: Path,
    base_url: str,
    auth_headers: Dict[str, str],
) -> str:
    """Upload a single image to Tripo3D /files and return its file_token."""
    img_bytes = image_file.read_bytes()
    body, content_type = _encode_multipart_form_data(
        field_name="file",
        filename=image_file.name,
        content=img_bytes,
        content_type=_guess_mime_type(image_file),
    )
    upload_resp = _http_json(
        url=f"{base_url}/files",
        method="POST",
        headers={**auth_headers, "Content-Type": content_type},
        raw_body=body,
    )
    if upload_resp.get("code") != 0:
        raise MeshGenerationError(f"Tripo3D file upload failed: {upload_resp}")

    file_token = (upload_resp.get("data") or {}).get("file_token")
    if not file_token:
        raise MeshGenerationError(f"Tripo3D upload response missing file_token: {upload_resp}")
    return str(file_token)


def _map_canonical_views(
    items: Sequence[Any],
    views: Optional[Sequence[str]],
) -> Dict[str, Any]:
    """Map up to 4 items onto canonical ('front', 'left', 'back', 'right') view keys."""
    if views is None:
        return {
            view_key: item
            for view_key, item in zip(TRIPO_CANONICAL_VIEWS, items[:4])
        }

    mapped: Dict[str, Any] = {}
    for view_name, item in zip(views, items):
        if view_name in TRIPO_CANONICAL_VIEWS and view_name not in mapped:
            mapped[view_name] = item

    if "front" not in mapped and items:
        mapped["front"] = items[0]
    return mapped


def _build_tripo_multiview_input(
    file_tokens: Sequence[str],
    views: Optional[Sequence[str]],
) -> List[Dict[str, str]]:
    """Build Tripo3D v3 multiview-to-model input list ([{view_key: token}, ...]) up to 4 views."""
    view_to_token = _map_canonical_views(file_tokens, views)
    return [
        {view_key: view_to_token[view_key]}
        for view_key in TRIPO_CANONICAL_VIEWS
        if view_key in view_to_token
    ][:4]


def _generate_via_tripo3d(
    image_files: Sequence[Path],
    output_path: Path,
    api_key: str,
    poll_interval: float,
    timeout_seconds: float,
    views: Optional[Sequence[str]] = None,
) -> str:
    """Upload 1..N images to Tripo3D API v3, generate textured PBR .glb, poll, and download."""
    base_url = os.environ.get("TRIPO_BASE_URL", TRIPO_DEFAULT_BASE_URL).strip().rstrip("/")
    model_version = os.environ.get("TRIPO_MODEL_VERSION", TRIPO_DEFAULT_MODEL).strip()
    auth_headers = {"Authorization": f"Bearer {api_key}"}

    # 1. Upload each image file to collect file_tokens
    file_tokens = [_upload_tripo_file(img_file, base_url, auth_headers) for img_file in image_files]

    # 2. Submit single-view or multi-view generation task with textures & PBR enabled
    if len(file_tokens) == 1:
        gen_endpoint = f"{base_url}/generation/image-to-model"
        gen_input: Any = {"file_token": file_tokens[0]}
    else:
        gen_endpoint = f"{base_url}/generation/multiview-to-model"
        gen_input = _build_tripo_multiview_input(file_tokens, views)

    gen_payload: Dict[str, Any] = {
        "input": gen_input,
        "texture": True,
        "pbr": True,
    }
    if model_version:
        gen_payload["model"] = model_version

    gen_resp = _http_json(
        url=gen_endpoint,
        method="POST",
        headers=auth_headers,
        json_payload=gen_payload,
    )
    if gen_resp.get("code") != 0:
        raise MeshGenerationError(f"Tripo3D task creation failed: {gen_resp}")

    task_id = (gen_resp.get("data") or {}).get("task_id")
    if not task_id:
        raise MeshGenerationError(f"Tripo3D generation response missing task_id: {gen_resp}")

    # 3. Poll task until completion or timeout
    deadline = time.monotonic() + timeout_seconds
    task_url = f"{base_url}/tasks/{task_id}"
    while True:
        status_resp = _http_json(url=task_url, method="GET", headers=auth_headers)
        if status_resp.get("code") != 0:
            raise MeshGenerationError(f"Tripo3D task status check failed: {status_resp}")

        task_data = status_resp.get("data") or {}
        status = str(task_data.get("status", "")).lower()
        if status == "success":
            model_url = _extract_tripo_model_url(task_data)
            if not model_url:
                raise MeshGenerationError(
                    f"Tripo3D task {task_id} succeeded without a model URL: {task_data}"
                )
            return _download_glb(model_url, output_path)

        if status in {"failed", "cancelled", "banned", "expired"}:
            raise MeshGenerationError(f"Tripo3D task {task_id} ended with status={status}: {task_data}")

        if time.monotonic() >= deadline:
            raise MeshGenerationError(
                f"Tripo3D task {task_id} timed out after {timeout_seconds}s (last status={status!r})."
            )
        time.sleep(poll_interval)


def _prepare_replicate_image_uri(
    image_file: Path,
    base_url: str,
    auth_headers: Dict[str, str],
) -> str:
    """Upload larger images via Replicate Files API or encode smaller ones as Data URIs."""
    img_bytes = image_file.read_bytes()
    mime_type = _guess_mime_type(image_file)
    if len(img_bytes) <= REPLICATE_INLINE_DATA_URI_LIMIT_BYTES:
        encoded = base64.b64encode(img_bytes).decode("ascii")
        return f"data:{mime_type};base64,{encoded}"

    body, content_type = _encode_multipart_form_data(
        field_name="content",
        filename=image_file.name,
        content=img_bytes,
        content_type=mime_type,
    )
    file_resp = _http_json(
        url=f"{base_url}/files",
        method="POST",
        headers={**auth_headers, "Content-Type": content_type},
        raw_body=body,
    )
    get_url = (file_resp.get("urls") or {}).get("get")
    if not get_url:
        raise MeshGenerationError(f"Replicate file upload response missing urls.get: {file_resp}")
    return str(get_url)


def _find_glb_url_in_output(output: Any) -> Optional[str]:
    """Locate a .glb URL inside Replicate prediction output (dict, list, or string)."""
    if isinstance(output, str):
        return output if output.startswith("http") else None

    if isinstance(output, dict):
        for preferred_key in ("model_file", "glb", "mesh", "model"):
            val = output.get(preferred_key)
            if isinstance(val, str) and val.startswith("http"):
                return val
        for val in output.values():
            found = _find_glb_url_in_output(val)
            if found and ".glb" in found.lower():
                return found
        for val in output.values():
            found = _find_glb_url_in_output(val)
            if found:
                return found
        return None

    if isinstance(output, Iterable) and not isinstance(output, (bytes, bytearray)):
        items = list(output)
        for item in items:
            if isinstance(item, str) and ".glb" in item.lower() and item.startswith("http"):
                return item
        for item in items:
            found = _find_glb_url_in_output(item)
            if found:
                return found
    return None


def _generate_via_replicate(
    image_files: Sequence[Path],
    output_path: Path,
    api_key: str,
    poll_interval: float,
    timeout_seconds: float,
) -> str:
    """Run TRELLIS or InstantMesh on Replicate REST API and download the generated .glb."""
    base_url = os.environ.get("REPLICATE_BASE_URL", REPLICATE_DEFAULT_BASE_URL).strip().rstrip("/")
    auth_headers = {"Authorization": f"Bearer {api_key}"}

    model_choice = os.environ.get("AI_3D_MODEL", "trellis").strip().lower()
    custom_version = os.environ.get("REPLICATE_MODEL_VERSION", "").strip()

    if model_choice == "instantmesh":
        if len(image_files) > 1:
            raise ValueError(
                "InstantMesh only supports a single input image; use AI_3D_MODEL=trellis or Tripo3D for multi-view."
            )
        image_uris = [_prepare_replicate_image_uri(image_files[0], base_url, auth_headers)]
        version = custom_version or REPLICATE_INSTANTMESH_VERSION
        model_input: Dict[str, Any] = {
            "image_path": image_uris[0],
            "remove_background": True,
            "export_texmap": True,
            "export_video": False,
        }
    elif model_choice in {"trellis", ""}:
        image_uris = [
            _prepare_replicate_image_uri(img_file, base_url, auth_headers)
            for img_file in image_files
        ]
        version = custom_version or REPLICATE_TRELLIS_VERSION
        model_input = {
            "images": image_uris,
            "generate_model": True,
            "texture_size": 1024,
            "mesh_simplify": 0.95,
        }
    else:
        if not custom_version:
            raise ValueError(
                f"Unsupported AI_3D_MODEL {model_choice!r}; use 'trellis', 'instantmesh', "
                "or set REPLICATE_MODEL_VERSION."
            )
        image_uris = [
            _prepare_replicate_image_uri(img_file, base_url, auth_headers)
            for img_file in image_files
        ]
        version = custom_version
        model_input = {"images": image_uris, "generate_model": True}

    pred_resp = _http_json(
        url=f"{base_url}/predictions",
        method="POST",
        headers=auth_headers,
        json_payload={"version": version, "input": model_input},
    )

    pred_id = pred_resp.get("id")
    poll_url = (pred_resp.get("urls") or {}).get("get") or (
        f"{base_url}/predictions/{pred_id}" if pred_id else None
    )
    if not poll_url:
        raise MeshGenerationError(f"Replicate prediction response missing poll URL: {pred_resp}")

    deadline = time.monotonic() + timeout_seconds
    current = pred_resp
    while True:
        status = str(current.get("status", "")).lower()
        if status == "succeeded":
            glb_url = _find_glb_url_in_output(current.get("output"))
            if not glb_url:
                raise MeshGenerationError(
                    f"Replicate prediction {pred_id} succeeded without a .glb output URL: {current}"
                )
            return _download_glb(glb_url, output_path)

        if status in {"failed", "canceled"}:
            raise MeshGenerationError(
                f"Replicate prediction {pred_id} ended with status={status}: {current.get('error')}"
            )

        if time.monotonic() >= deadline:
            raise MeshGenerationError(
                f"Replicate prediction {pred_id} timed out after {timeout_seconds}s (last status={status!r})."
            )

        time.sleep(poll_interval)
        current = _http_json(url=poll_url, method="GET", headers=auth_headers)


_TRUSTSTORE_INJECTED = False


def _inject_os_truststore() -> None:
    """Inject macOS/OS certificate trust store when available so HTTPS checks system CAs."""
    global _TRUSTSTORE_INJECTED
    if _TRUSTSTORE_INJECTED:
        return
    try:
        import truststore

        truststore.inject_into_ssl()
        _TRUSTSTORE_INJECTED = True
    except ImportError:
        pass


def _extract_gradio_file_path(item: Any) -> Optional[str]:
    """Extract a local file path or URL string from a Gradio predict() file/gallery item."""
    if isinstance(item, str) and item.strip():
        return item.strip()
    if isinstance(item, Path):
        return str(item)
    if isinstance(item, dict):
        for key in ("path", "name", "url"):
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        if "image" in item:
            return _extract_gradio_file_path(item["image"])
    return None


def _extract_glb_path_from_gradio_result(result: Any) -> Optional[str]:
    """Locate the generated .glb file path inside a Gradio predict() return tuple/dict."""
    if isinstance(result, (str, Path, dict)):
        candidate = _extract_gradio_file_path(result)
        if candidate and candidate.lower().endswith(".glb"):
            return candidate
        if isinstance(result, dict):
            for val in result.values():
                found = _extract_glb_path_from_gradio_result(val)
                if found:
                    return found
        return None
    if isinstance(result, Iterable) and not isinstance(result, (bytes, bytearray)):
        items = list(result)
        for item in reversed(items):
            found = _extract_glb_path_from_gradio_result(item)
            if found:
                return found
    return None


def _is_hunyuan3d_space(client: Any, space_id: str) -> bool:
    """Detect whether a Gradio Space exposes Hunyuan3D's `/generation_all` endpoint."""
    endpoints = getattr(client, "endpoints", None)
    if isinstance(endpoints, dict) and endpoints:
        for ep in endpoints.values():
            if getattr(ep, "api_name", None) == "/generation_all":
                return True
        return False
    return "hunyuan3d" in space_id.lower()


def _has_gradio_endpoint(client: Any, api_name: str) -> bool:
    """Check whether a connected Gradio Client advertises a named endpoint."""
    endpoints = getattr(client, "endpoints", None)
    if not isinstance(endpoints, dict) or not endpoints:
        return True
    return any(getattr(ep, "api_name", None) == api_name for ep in endpoints.values())


def _run_hunyuan3d_space(
    client: Any,
    handle_file_fn: Any,
    image_files: Sequence[Path],
    views: Optional[Sequence[str]],
) -> Any:
    """Run single- or multi-view textured mesh generation on Hunyuan3D-2/2mv Spaces."""
    if len(image_files) == 1:
        primary_handle = handle_file_fn(str(image_files[0]))
        mv_front = primary_handle
        mv_back = None
        mv_left = None
        mv_right = None
    else:
        view_map = _map_canonical_views(image_files, views)
        primary_path = view_map.get("front", image_files[0])
        primary_handle = handle_file_fn(str(primary_path))
        mv_front = handle_file_fn(str(view_map["front"])) if "front" in view_map else None
        mv_back = handle_file_fn(str(view_map["back"])) if "back" in view_map else None
        mv_left = handle_file_fn(str(view_map["left"])) if "left" in view_map else None
        mv_right = handle_file_fn(str(view_map["right"])) if "right" in view_map else None

    return client.predict(
        image=primary_handle,
        mv_image_front=mv_front,
        mv_image_back=mv_back,
        mv_image_left=mv_left,
        mv_image_right=mv_right,
        steps=5,
        guidance_scale=5.0,
        seed=1234,
        octree_resolution=196,
        check_box_rembg=True,
        num_chunks=8000,
        randomize_seed=True,
        api_name="/generation_all",
    )


def _run_trellis_space(
    client: Any,
    handle_file_fn: Any,
    space_id: str,
    image_files: Sequence[Path],
    views: Optional[Sequence[str]],
) -> Any:
    """Run single- or multi-view GLB generation on TRELLIS Gradio Spaces."""
    client.predict(api_name="/start_session")

    if len(image_files) == 1:
        if _has_gradio_endpoint(client, "/lambda"):
            try:
                client.predict(api_name="/lambda")
            except Exception:
                pass
        pre = client.predict(
            image=handle_file_fn(str(image_files[0])),
            api_name="/preprocess_image",
        )
        pre_path = _extract_gradio_file_path(pre)
        if not pre_path:
            raise MeshGenerationError(
                f"Hugging Face Space {space_id} /preprocess_image returned unexpected payload: {pre!r}"
            )
        primary_handle = handle_file_fn(pre_path)
        multi_handles: List[Dict[str, Any]] = []
    else:
        if _has_gradio_endpoint(client, "/lambda_1"):
            client.predict(api_name="/lambda_1")
        gallery_in = [{"image": handle_file_fn(str(p)), "caption": None} for p in image_files]
        pre_list = client.predict(
            images=gallery_in,
            api_name="/preprocess_images",
        )
        if not isinstance(pre_list, list) or len(pre_list) == 0:
            raise MeshGenerationError(
                f"Hugging Face Space {space_id} /preprocess_images returned unexpected payload: {pre_list!r}"
            )
        pre_paths: List[str] = []
        for item in pre_list:
            extracted = _extract_gradio_file_path(item)
            if not extracted:
                raise MeshGenerationError(
                    f"Hugging Face Space {space_id} /preprocess_images item missing path: {item!r}"
                )
            pre_paths.append(extracted)

        primary_idx, _ = _select_mock_view_indices(len(pre_paths), views)
        primary_handle = handle_file_fn(pre_paths[primary_idx])
        multi_handles = [{"image": handle_file_fn(p), "caption": None} for p in pre_paths]

    return client.predict(
        image=primary_handle,
        multiimages=multi_handles,
        seed=0,
        ss_guidance_strength=7.5,
        ss_sampling_steps=12,
        slat_guidance_strength=3.0,
        slat_sampling_steps=12,
        multiimage_algo="stochastic",
        mesh_simplify=0.95,
        texture_size=1024,
        api_name="/generate_and_extract_glb",
    )


def _generate_via_huggingface(
    image_files: Sequence[Path],
    output_path: Path,
    api_key: str,
    views: Optional[Sequence[str]] = None,
) -> str:
    """Run free image-to-3D via Hugging Face Spaces (Hunyuan3D-2mv / TRELLIS)."""
    try:
        from gradio_client import Client, handle_file
    except ImportError as exc:
        raise MeshGenerationError(
            "gradio_client is required for AI_3D_PROVIDER=huggingface. "
            "Install it with `pip install gradio_client`."
        ) from exc

    _inject_os_truststore()

    raw_space = os.environ.get("HF_SPACE", "").strip()
    if not raw_space or raw_space.lower() == "auto":
        space_candidates = list(HUGGINGFACE_DEFAULT_SPACES)
    else:
        space_candidates = [raw_space]

    hf_token = os.environ.get("HF_TOKEN", "").strip() or (api_key if api_key.startswith("hf_") else None)
    client_kwargs: Dict[str, Any] = {"verbose": False}
    if hf_token:
        client_kwargs["token"] = hf_token

    last_exc: Optional[Exception] = None
    result: Any = None
    used_space = space_candidates[0]

    for space_id in space_candidates:
        used_space = space_id
        # TRELLIS Spaces can sporadically raise FileNotFoundError when ZeroGPU workers
        # miss `/start_session`; retry once on a fresh session before falling back.
        max_attempts = 2 if "trellis" in space_id.lower() else 1
        for attempt in range(max_attempts):
            try:
                client = Client(space_id, **client_kwargs)
                if _is_hunyuan3d_space(client, space_id):
                    result = _run_hunyuan3d_space(client, handle_file, image_files, views)
                else:
                    result = _run_trellis_space(client, handle_file, space_id, image_files, views)
                last_exc = None
                break
            except MeshGenerationError as exc:
                last_exc = exc
                break
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < max_attempts and "FileNotFoundError" in str(exc):
                    continue
                break
        if last_exc is None:
            break

    if last_exc is not None:
        if isinstance(last_exc, MeshGenerationError):
            raise last_exc
        raise MeshGenerationError(f"Hugging Face Space {used_space} generation failed: {last_exc}") from last_exc

    glb_src = _extract_glb_path_from_gradio_result(result)
    if not glb_src:
        raise MeshGenerationError(
            f"Hugging Face Space {used_space} succeeded without a .glb file output: {result!r}"
        )

    if glb_src.startswith("http://") or glb_src.startswith("https://"):
        return _download_glb(glb_src, output_path)

    src_path = Path(glb_src)
    if not src_path.is_file():
        raise MeshGenerationError(f"Hugging Face output .glb file not found at {glb_src}")
    written = _write_glb_bytes(src_path.read_bytes(), output_path)
    _validate_glb_geometry(output_path)
    return written


_LOCAL_TRIPOSR_CACHE: Dict[Tuple[str, str, int], Tuple[Any, Any]] = {}


def _install_torchmcubes_shim() -> None:
    """
    Install a pure-Python `torchmcubes` compatibility shim backed by `skimage.measure.marching_cubes`
    so TripoSR's MarchingCubeHelper runs natively on macOS Apple Silicon / CPU without CUDA builds.
    """
    if "torchmcubes" in sys.modules:
        return

    try:
        import torchmcubes  # noqa: F401
        return
    except ImportError:
        pass

    import torch
    from skimage.measure import marching_cubes as sk_marching_cubes

    shim = types.ModuleType("torchmcubes")

    def _marching_cubes(volume: Any, threshold: float = 0.0) -> Tuple[Any, Any]:
        vol_np = (
            volume.detach().cpu().numpy()
            if isinstance(volume, torch.Tensor)
            else np.asarray(volume, dtype=np.float32)
        )
        vmin = float(vol_np.min())
        vmax = float(vol_np.max())
        level = float(threshold)
        if level < vmin or level > vmax:
            raise MeshGenerationError(
                f"TripoSR marching_cubes found no surface at threshold={level} "
                f"(density range [{vmin:.3f}, {vmax:.3f}])."
            )
        verts, faces, _, _ = sk_marching_cubes(vol_np, level=level)
        # TripoSR's MarchingCubeHelper swaps [..., [2, 1, 0]] after calling torchmcubes.marching_cubes
        verts_zyx = np.ascontiguousarray(verts[:, [2, 1, 0]], dtype=np.float32)
        faces_i64 = np.ascontiguousarray(faces, dtype=np.int64)
        return torch.from_numpy(verts_zyx), torch.from_numpy(faces_i64)

    shim.marching_cubes = _marching_cubes  # type: ignore[attr-defined]
    sys.modules["torchmcubes"] = shim


_DEVICE_ENV_VALUES = ("cpu", "cuda", "mps")


def _backend_available(torch_mod: Any, name: str) -> bool:
    """True when the torch backend `name` (mps or cuda) is usable."""
    if name == "cuda":
        cuda = getattr(torch_mod, "cuda", None)
        return bool(cuda is not None and cuda.is_available())
    mps_backend = getattr(getattr(torch_mod, "backends", None), "mps", None)
    if mps_backend is None or not mps_backend.is_available():
        return False
    try:
        torch_mod.empty(1, device=name)
        return True
    except Exception:
        return False


def _select_local_device(torch_mod: Any) -> str:
    """Resolve device for local TripoSR: valid LOCAL_3D_DEVICE override, else mps, cuda, cpu."""
    requested = os.environ.get("LOCAL_3D_DEVICE", "").strip().lower()
    if requested:
        base = requested.split(":")[0]
        if base not in _DEVICE_ENV_VALUES:
            _LOGGER.warning("LOCAL_3D_DEVICE=%s is not cpu/cuda/mps; using automatic selection.", requested)
        elif base == _DEVICE_ENV_VALUES[0] or _backend_available(torch_mod, base):
            return requested
        else:
            _LOGGER.warning("LOCAL_3D_DEVICE=%s is unavailable; using automatic selection.", requested)
    for name in ("mps", "cuda"):
        if _backend_available(torch_mod, name):
            return name
    return "cpu"


def _get_local_triposr_pipeline(model_id: str, device: str, chunk_size: int) -> Tuple[Any, Any]:
    """Load and cache the local TripoSR model and rembg session."""
    cache_key = (model_id, device, chunk_size)
    if cache_key in _LOCAL_TRIPOSR_CACHE:
        return _LOCAL_TRIPOSR_CACHE[cache_key]

    _inject_os_truststore()
    _install_torchmcubes_shim()

    ai_pipeline_dir = str(Path(__file__).resolve().parent)
    if ai_pipeline_dir not in sys.path:
        sys.path.insert(0, ai_pipeline_dir)

    try:
        import rembg
        from tsr.system import TSR
    except ImportError as exc:
        raise MeshGenerationError(
            "Local TripoSR dependencies are missing (need torch, transformers, einops, omegaconf, "
            f"scikit-image, rembg, and ai-pipeline/tsr): {exc}"
        ) from exc

    model = TSR.from_pretrained(
        model_id,
        config_name="config.yaml",
        weight_name="model.ckpt",
    )
    model.renderer.set_chunk_size(chunk_size)
    model.to(device)
    model.eval()

    remove_bg = _is_truthy(os.environ.get("LOCAL_3D_REMOVE_BG", "true"))
    # rembg's own default is bria-rmbg (~8-16 s/img on CPU); u2netp is ~0.2 s/img (benchmarked IoU >= 0.967 vs bria).
    # BRICK_REMBG_MODEL=bria-rmbg restores the previous behaviour; u2net / silueta are also accepted.
    rembg_model = os.environ.get("BRICK_REMBG_MODEL", "u2netp").strip() or "u2netp"
    rembg_session = rembg.new_session(rembg_model) if remove_bg else None

    _LOCAL_TRIPOSR_CACHE[cache_key] = (model, rembg_session)
    return model, rembg_session


def warmup_local_triposr(
    model_id: Optional[str] = None,
    device: Optional[str] = None,
    chunk_size: Optional[int] = None,
    mc_resolution: Optional[int] = None,
) -> float:
    """Run one dummy rembg + TripoSR forward + marching cubes so first-inference cost is paid early.

    Uses the same env-driven settings as `_generate_via_local` (model, device, chunk size,
    LOCAL_3D_MC_RESOLUTION). The first real inference otherwise spends ~50 s building MPS
    kernels. Returns elapsed seconds; raises on failure (callers decide whether to ignore).
    """
    start = time.perf_counter()
    import torch

    if device is None:
        device = _select_local_device(torch)
    if model_id is None:
        model_id = (
            os.environ.get("LOCAL_3D_MODEL", LOCAL_TRIPOSR_DEFAULT_MODEL).strip()
            or LOCAL_TRIPOSR_DEFAULT_MODEL
        )
    if chunk_size is None:
        chunk_size = int(os.environ.get("LOCAL_3D_CHUNK_SIZE", str(LOCAL_TRIPOSR_DEFAULT_CHUNK_SIZE)))
    if mc_resolution is None:
        mc_resolution = int(
            os.environ.get("LOCAL_3D_MC_RESOLUTION", str(LOCAL_TRIPOSR_DEFAULT_MC_RESOLUTION))
        )

    model, rembg_session = _get_local_triposr_pipeline(model_id, device, chunk_size)

    # Synthetic car-like silhouette on a light background (content is irrelevant, shapes matter).
    canvas = np.full((320, 480, 3), 235, dtype=np.uint8)
    canvas[150:250, 60:420] = (60, 160, 60)
    canvas[100:150, 140:340] = (90, 190, 90)
    canvas[225:290, 100:170] = (20, 20, 20)
    canvas[225:290, 310:380] = (20, 20, 20)
    dummy = Image.fromarray(canvas, mode="RGB")

    if rembg_session is not None:
        from tsr.utils import remove_background

        dummy = remove_background(dummy, rembg_session).convert("RGB")

    with torch.no_grad():
        scene_codes = model([dummy], device=device)
        model.extract_mesh(scene_codes, has_vertex_color=True, resolution=mc_resolution)
    return time.perf_counter() - start


def _rotation_between_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Return a 4x4 homogeneous rotation matrix aligning unit vector v_from to v_to."""
    a = np.asarray(v_from, dtype=np.float64)
    b = np.asarray(v_to, dtype=np.float64)
    a_norm = float(np.linalg.norm(a))
    b_norm = float(np.linalg.norm(b))
    if a_norm < 1e-9 or b_norm < 1e-9:
        return np.eye(4)
    a = a / a_norm
    b = b / b_norm
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1.0 - 1e-8:
        return np.eye(4)
    if c < -1.0 + 1e-8:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        return trimesh.transformations.rotation_matrix(np.pi, np.cross(a, ortho))
    return trimesh.transformations.rotation_matrix(float(np.arccos(c)), np.cross(a, b))


def align_mesh_canonical(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Level a tilted 3D mesh flat onto its bottom support plane (+Y up) and square yaw to X/Z.

    Preserves flat-bottomed models (pyramids, houses, vehicles, mechs) and leaves isotropic or
    already axis-aligned shapes untouched.
    """
    out = mesh.copy()
    if len(out.vertices) < 4:
        return out

    try:
        hull = out.convex_hull
        fn = hull.face_normals
        fa = hull.area_faces
        total_area = float(np.sum(fa))
        down_mask = fn[:, 1] < -0.45
        if total_area > 1e-9 and np.any(down_mask):
            cand_idx = np.where(down_mask)[0]
            fn_d = fn[down_mask]
            fa_d = fa[down_mask]
            best_score = -1.0
            best_n = np.array([0.0, -1.0, 0.0])
            for idx in cand_idx:
                near = (fn_d @ fn[idx]) > 0.978  # ~12 deg support plane cluster
                score = float(np.sum(fa_d[near])) * float(-fn[idx, 1])
                if score > best_score:
                    best_score = score
                    avg = np.sum(fn_d[near] * fa_d[near, None], axis=0)
                    avg_norm = float(np.linalg.norm(avg))
                    if avg_norm > 1e-9:
                        best_n = avg / avg_norm
            support_frac = best_score / total_area
            tilt_deg = float(np.degrees(np.arccos(np.clip(-best_n[1], -1.0, 1.0))))
            if support_frac >= 0.04 and 2.0 < tilt_deg < 55.0:
                out.apply_transform(_rotation_between_vectors(best_n, np.array([0.0, -1.0, 0.0])))
    except Exception:
        pass

    pts_xz = out.vertices[:, [0, 2]]
    if len(pts_xz) >= 3:
        try:
            aabb_xz = pts_xz.max(axis=0) - pts_xz.min(axis=0)
            aabb_area = float(aabb_xz[0] * aabb_xz[1])
            t2, ext2 = trimesh.bounds.oriented_bounds_2D(pts_xz)
            obb_area = float(ext2[0] * ext2[1])
            if aabb_area > 1e-9 and (obb_area / aabb_area) < 0.90:
                r2 = t2[:2, :2]
                best_trace = -1e18
                best_rot = np.eye(4)
                for k in range(4):
                    theta = k * (np.pi / 2.0)
                    rk = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]) @ r2
                    rot4 = np.eye(4)
                    rot4[0, 0], rot4[0, 2] = rk[0, 0], rk[0, 1]
                    rot4[2, 0], rot4[2, 2] = rk[1, 0], rk[1, 1]
                    if np.linalg.det(rot4[:3, :3]) < 0:
                        continue
                    trace = rot4[0, 0] + rot4[2, 2]
                    if trace > best_trace:
                        best_trace = trace
                        best_rot = rot4
                yaw_deg = float(np.degrees(np.arccos(np.clip((best_rot[0, 0] + best_rot[2, 2]) * 0.5, -1.0, 1.0))))
                if yaw_deg > 2.0:
                    out.apply_transform(best_rot)
        except Exception:
            pass

    return out


def _normalize_shaded_vertex_colors(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Lift diffuse NeRF/TripoSR shadow darkening on chromatic surfaces while keeping blacks/grays intact.

    Single-view 3D reconstructions often dim side and underside faces by 20-45%, shifting
    bright plastics (e.g., LEGO Yellow) toward Brown or Olive in CIELAB. Lifting Value on
    saturated chromatic vertices restores true LEGO hues without washing out tires or windows.
    """
    visual = getattr(mesh, "visual", None)
    vcolors = getattr(visual, "vertex_colors", None)
    if vcolors is None or len(vcolors) == 0:
        return mesh

    vc = np.asarray(vcolors, dtype=np.uint8).copy()
    rgb = vc[:, :3].astype(np.float32) / 255.0
    cmax = rgb.max(axis=1)
    cmin = rgb.min(axis=1)
    sat = np.where(cmax > 1e-6, (cmax - cmin) / np.maximum(cmax, 1e-6), 0.0)
    chrom_mask = (sat > 0.28) & (cmax > 0.14)
    if not np.any(chrom_mask):
        return mesh

    p90_v = float(np.percentile(cmax[chrom_mask], 90))
    gain = min(1.45, 0.94 / max(p90_v, 0.50))
    lifted_v = np.where(chrom_mask, np.clip((cmax ** 0.62) * gain, 0.0, 1.0), cmax)
    scale = np.where(cmax > 1e-6, lifted_v / np.maximum(cmax, 1e-6), 1.0)
    vc[:, :3] = np.clip(rgb * scale[:, None] * 255.0, 0.0, 255.0).astype(np.uint8)

    out = mesh.copy()
    out.visual = trimesh.visual.ColorVisuals(mesh=out, vertex_colors=vc)
    return out


def _image_content_key(image_path: Path) -> Optional[str]:
    """Return a content hash for an image file, or None if it cannot be read."""
    try:
        return hashlib.blake2b(Path(image_path).read_bytes(), digest_size=16).hexdigest()
    except OSError:
        return None


def _extract_view_foreground_rgba(
    image_path: Path,
    rembg_session: Optional[Any] = None,
    max_dim: int = 512,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Extract tight-bbox foreground (rgb_uint8, alpha_float32), cached by image content hash."""
    digest = _image_content_key(image_path)
    key = (digest, max_dim, rembg_session is not None) if digest else None
    if key is not None and key in _FOREGROUND_CACHE:
        return _FOREGROUND_CACHE[key]
    result = _compute_view_foreground_rgba(image_path, rembg_session, max_dim)
    if key is not None:
        if len(_FOREGROUND_CACHE) >= _FOREGROUND_CACHE_MAX_ENTRIES:
            _FOREGROUND_CACHE.pop(next(iter(_FOREGROUND_CACHE)))
        _FOREGROUND_CACHE[key] = result
    return result


def _compute_view_foreground_rgba(
    image_path: Path,
    rembg_session: Optional[Any] = None,
    max_dim: int = 512,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Extract tight-bbox foreground (rgb_uint8, alpha_float32) using rembg or solid-bg fallback."""
    with Image.open(image_path) as raw_img:
        pil_img = ImageOps.exif_transpose(raw_img)
        if max(pil_img.size) > max_dim:
            pil_img = pil_img.copy()
            pil_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

        if rembg_session is not None:
            from tsr.utils import remove_background

            rgba_img = remove_background(pil_img, rembg_session)
            rgba_arr = np.asarray(rgba_img.convert("RGBA"), dtype=np.uint8)
            fg_mask = rgba_arr[:, :, 3] >= 128
            alpha_arr = rgba_arr[:, :, 3].astype(np.float32) / 255.0
        else:
            rgba_arr = np.asarray(pil_img.convert("RGBA"), dtype=np.uint8)
            raw_alpha = rgba_arr[:, :, 3]
            if np.any(raw_alpha < 128):
                fg_mask = raw_alpha >= 128
                alpha_arr = raw_alpha.astype(np.float32) / 255.0
            else:
                # Compute border-median foreground mask; skip uniform dummy swatches
                rgb_f = rgba_arr[:, :, :3].astype(np.float32)
                border_pixels = np.concatenate(
                    [rgb_f[0, :], rgb_f[-1, :], rgb_f[:, 0], rgb_f[:, -1]],
                    axis=0,
                )
                bg_rgb = np.median(border_pixels, axis=0)
                dist = np.linalg.norm(rgb_f - bg_rgb, axis=2)
                raw_mask = dist > 28.0
                if int(raw_mask.sum()) < max(1, int(0.005 * raw_mask.size)):
                    return None
                fg_mask = _extract_foreground_mask(rgba_arr)
                alpha_arr = fg_mask.astype(np.float32)

    if not np.any(fg_mask):
        return None
    ys, xs = np.nonzero(fg_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return rgba_arr[y0:y1, x0:x1, :3], alpha_arr[y0:y1, x0:x1]


def _view_geometry_features(rgb_fg: np.ndarray, alpha_fg: np.ndarray) -> Dict[str, float]:
    """Silhouette aspect (w/h), left-right mirror IoU, and count of dark wheel-like clusters at the bottom."""
    fg = alpha_fg > 0.5
    h, w = fg.shape
    aspect = float(w) / float(max(h, 1))
    flipped = fg[:, ::-1]
    union = int(np.logical_or(fg, flipped).sum())
    symmetry = float(np.logical_and(fg, flipped).sum()) / float(union) if union > 0 else 0.0

    wheel_clusters = 0
    y0 = int(h * 0.55)
    if h - y0 >= 2 and w >= 8:
        luma = rgb_fg.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        band = fg[y0:] & (luma[y0:] < 75.0)
        cols = band.sum(axis=0) >= max(2, 0.12 * band.shape[0])
        padded = np.concatenate([[0], cols.astype(np.int8), [0]])
        edges = np.diff(padded)
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0]
        min_run = max(2, int(0.06 * w))
        wheel_clusters = int(np.sum((ends - starts) >= min_run))
    return {"aspect": aspect, "symmetry": symmetry, "wheel_clusters": float(wheel_clusters)}


def _classify_view_geometry(geo: Dict[str, float], context_elongated: bool = False) -> Optional[str]:
    """Return 'side', 'top' or 'three_quarter' when the silhouette clearly indicates it, else None."""
    aspect = geo["aspect"]
    symmetry = geo["symmetry"]
    if aspect >= 1.8 or (aspect >= 1.55 and geo["wheel_clusters"] >= 2 and symmetry < 0.88):
        return "side"
    if context_elongated and aspect < 0.95:
        return "top"
    if symmetry < 0.72 and 0.9 <= aspect < 1.9:
        return "three_quarter"
    return None


def _infer_multiview_role(
    rgb_fg: np.ndarray,
    alpha_fg: np.ndarray,
    declared_view: Optional[str],
    context_elongated: bool = False,
) -> str:
    """Disambiguate effective view role ('front', 'back', 'left', 'right', 'top', 'three_quarter').

    Declared labels are checked against the foreground silhouette. The silhouette role wins when it is
    unambiguous and a warning is logged on disagreement.
    """
    declared = (declared_view or "").strip().lower()
    if declared not in {"front", "back", "left", "right", "top"}:
        declared = ""
    if declared == "top":
        return "top"

    geo_role = _classify_view_geometry(_view_geometry_features(rgb_fg, alpha_fg), context_elongated)
    if geo_role is not None:
        if geo_role == "side":
            role = declared if declared in {"left", "right"} else "left"
        else:
            role = geo_role
    else:
        role = _infer_multiview_role_from_cues(rgb_fg, alpha_fg, declared)
    if declared and role != declared:
        _LOGGER.warning("View label %r disagrees with image content; treating image as %r", declared, role)
    return role


def _infer_multiview_role_from_cues(
    rgb_fg: np.ndarray,
    alpha_fg: np.ndarray,
    declared: str,
) -> str:
    """Role from taillight/headlight cues and aspect ratio, trusting the declared label otherwise."""

    h, w = rgb_fg.shape[:2]
    aspect = float(w) / float(max(h, 1))
    fg = alpha_fg > 0.5
    fg_area = max(int(fg.sum()), 1)

    rgb_f = rgb_fg.astype(np.float32)
    r, g, b = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = np.max(rgb_f, axis=2) - np.min(rgb_f, axis=2)

    y_rel = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x_rel = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    mid_band = (y_rel >= 0.20) & (y_rel <= 0.75)

    red_mask = fg & mid_band & (r > 125.0) & (r > 1.5 * g) & ((r - b) > 40.0)
    red_left = int((red_mask & (x_rel < 0.45)).sum())
    red_right = int((red_mask & (x_rel > 0.55)).sum())
    red_frac = float(red_mask.sum()) / float(fg_area)
    has_back_cue = (
        (red_left >= 2 and red_right >= 2 and 0.001 <= red_frac <= 0.14)
        or (0.002 <= red_frac <= 0.10 and declared not in {"front", "back"})
    )

    hl_mask = fg & (y_rel >= 0.20) & (y_rel <= 0.72) & (np.abs(x_rel - 0.5) >= 0.14) & (luma >= 145.0) & (chroma < 30.0)
    hl_left = int((hl_mask & (x_rel < 0.40)).sum())
    hl_right = int((hl_mask & (x_rel > 0.60)).sum())
    hl_frac = float(hl_mask.sum()) / float(fg_area)
    has_front_cue = (not has_back_cue) and hl_left >= 2 and hl_right >= 2 and (0.001 <= hl_frac <= 0.12)

    if declared == "back":
        return "front" if (has_front_cue and not has_back_cue) else "back"
    if declared == "front":
        return "back" if (has_back_cue and not has_front_cue) else "front"
    if declared in {"left", "right"}:
        if aspect < 1.35 and has_back_cue:
            return "back"
        return declared

    if has_back_cue:
        return "back"
    if has_front_cue:
        return "front"
    if aspect >= 1.65:
        return "left"
    return "front"


def _analyze_views(
    image_files: Sequence[Path],
    views: Optional[Sequence[str]],
    rembg_session: Optional[Any] = None,
) -> List[Optional[Dict[str, Any]]]:
    """Extract each image's foreground and infer its effective role (None where no foreground exists)."""
    extracted: List[Optional[Tuple[np.ndarray, np.ndarray]]] = []
    for img_path in image_files:
        extracted.append(_extract_view_foreground_rgba(Path(img_path), rembg_session=rembg_session))

    context_elongated = any(
        fg is not None and _classify_view_geometry(_view_geometry_features(*fg)) == "side" for fg in extracted
    )
    infos: List[Optional[Dict[str, Any]]] = []
    for idx, fg in enumerate(extracted):
        if fg is None:
            infos.append(None)
            continue
        declared = views[idx] if (views is not None and idx < len(views)) else None
        role = _infer_multiview_role(fg[0], fg[1], declared, context_elongated=context_elongated)
        infos.append({"index": idx, "declared": declared, "role": role, "rgb": fg[0], "alpha": fg[1]})
    return infos


def _choose_primary_view_index(
    infos: Sequence[Optional[Dict[str, Any]]],
    views: Optional[Sequence[str]],
    label_idx: int,
) -> int:
    """Pick the best front-ish or 3/4 image as main 3D input; keep label_idx unless a better role exists."""
    best_idx = label_idx
    best_score = -1.0
    for idx, info in enumerate(infos):
        if info is None:
            continue
        score = _PRIMARY_ROLE_SCORES.get(info["role"], 0.0)
        if info["declared"] == info["role"]:
            score += 0.2
        if score > best_score + 1e-9:
            best_score = score
            best_idx = idx
    if best_idx != label_idx:
        _LOGGER.warning(
            "Primary image changed from index %d to %d based on silhouette roles", label_idx, best_idx
        )
    return best_idx


def _pick_side_alpha(infos: Sequence[Optional[Dict[str, Any]]]) -> Optional[np.ndarray]:
    """Return the foreground alpha of the widest side-view image, if any."""
    best: Optional[np.ndarray] = None
    best_aspect = 0.0
    for info in infos:
        if info is None or info["role"] not in {"left", "right"}:
            continue
        h, w = info["alpha"].shape
        aspect = float(w) / float(max(h, 1))
        if aspect > best_aspect:
            best_aspect = aspect
            best = info["alpha"]
    return best


def _orient_long_axis_to_z(
    mesh: trimesh.Trimesh,
    ratio: float = LONG_AXIS_ELONGATION_RATIO,
) -> trimesh.Trimesh:
    """Rotate 90 deg about Y when the horizontal long axis is X so nose/tail lies on Z."""
    ex, _, ez = (float(v) for v in mesh.extents)
    if ez <= 1e-9 or ex <= ratio * ez:
        return mesh
    out = mesh.copy()
    center = out.bounds.mean(axis=0)
    out.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [0.0, 1.0, 0.0], point=center))
    return out


def _fit_mesh_height_to_side_view(
    mesh: trimesh.Trimesh,
    side_alpha: Optional[np.ndarray] = None,
    tall_ratio: float = SIDE_HEIGHT_TOLERANCE_RATIO,
    absurd_ratio: float = ABSURD_HEIGHT_RATIO,
) -> trimesh.Trimesh:
    """Rescale Y when mesh height/length is implausible versus the side-view silhouette aspect.

    Without a side view only absurdly tall elongated meshes are clamped.
    """
    ex, ey, ez = (float(v) for v in mesh.extents)
    horiz = max(ex, ez)
    if horiz <= 1e-9 or ey <= 1e-9:
        return mesh
    ratio = ey / horiz

    target: Optional[float] = None
    if side_alpha is not None and side_alpha.ndim == 2 and side_alpha.shape[1] > 0:
        side_ratio = float(np.clip(side_alpha.shape[0] / float(side_alpha.shape[1]), 0.2, 0.9))
        if ratio > tall_ratio * side_ratio:
            target = side_ratio
    elif ratio > absurd_ratio and min(ex, ez) * LONG_AXIS_ELONGATION_RATIO <= horiz:
        target = absurd_ratio

    if target is None:
        return mesh
    out = mesh.copy()
    verts = np.asarray(out.vertices, dtype=np.float64).copy()
    y_min = float(verts[:, 1].min())
    verts[:, 1] = y_min + (verts[:, 1] - y_min) * (target / ratio)
    out.vertices = verts
    return out


def _cluster_decimate_mesh(mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
    """Vertex-clustering decimation fallback (grid cell size grows until face count is near target)."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    vmin = verts.min(axis=0)
    cell = float(np.mean(np.linalg.norm(verts[faces[:, 0]] - verts[faces[:, 1]], axis=1)))
    cell = max(cell, 1e-6)
    new_verts, new_faces = verts, faces
    for _ in range(8):
        keys = np.floor((verts - vmin) / cell).astype(np.int64)
        _, inv = np.unique(keys, axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        counts = np.bincount(inv).astype(np.float64)
        sums = np.zeros((len(counts), 3), dtype=np.float64)
        np.add.at(sums, inv, verts)
        new_verts = sums / counts[:, None]
        cf = inv[faces]
        keep = (cf[:, 0] != cf[:, 1]) & (cf[:, 1] != cf[:, 2]) & (cf[:, 0] != cf[:, 2])
        new_faces = cf[keep]
        if len(new_faces) <= int(target_faces * 1.25):
            break
        cell *= max(1.1, float(np.sqrt(len(new_faces) / float(target_faces))))
    return trimesh.Trimesh(vertices=new_verts, faces=new_faces, process=True)


def _decimate_mesh_preserving_colors(
    mesh: trimesh.Trimesh,
    target_faces: int = LOCAL_TRIPOSR_DECIMATE_TARGET_FACES,
    trigger_faces: int = LOCAL_TRIPOSR_DECIMATE_TRIGGER_FACES,
) -> trimesh.Trimesh:
    """Reduce dense meshes to ~target_faces and resample vertex colors from the original vertices."""
    if len(mesh.faces) <= trigger_faces:
        return mesh

    vcolors = getattr(getattr(mesh, "visual", None), "vertex_colors", None)
    simplified: Optional[trimesh.Trimesh] = None
    try:
        simplified = mesh.simplify_quadric_decimation(face_count=target_faces)
    except Exception:
        simplified = None
    if simplified is None or len(simplified.faces) == 0:
        simplified = _cluster_decimate_mesh(mesh, target_faces)
    if len(simplified.faces) == 0:
        return mesh

    if vcolors is not None and len(vcolors) == len(mesh.vertices):
        from scipy.spatial import cKDTree

        _, nearest = cKDTree(np.asarray(mesh.vertices)).query(np.asarray(simplified.vertices))
        simplified.visual = trimesh.visual.ColorVisuals(
            mesh=simplified, vertex_colors=np.asarray(vcolors, dtype=np.uint8)[nearest]
        )
    return simplified


def _dominant_body_color(fg_views: Sequence[Tuple[np.ndarray, np.ndarray]]) -> Optional[np.ndarray]:
    """Vote for the dominant saturated color across foregrounds (quantized RGB histogram)."""
    chunks: List[np.ndarray] = []
    for rgb_fg, alpha_fg in fg_views:
        px = rgb_fg[alpha_fg > 0.5].astype(np.float32)
        if len(px) == 0:
            continue
        cmax, cmin = px.max(axis=1), px.min(axis=1)
        sat = np.where(cmax > 1e-6, (cmax - cmin) / np.maximum(cmax, 1e-6), 0.0)
        chunks.append(px[(sat > 0.35) & (cmax > 80.0)])
    if not chunks:
        return None
    px = np.concatenate(chunks, axis=0)
    if len(px) < 50:
        return None
    q = (px // 32.0).astype(np.int64)
    bins = q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]
    top_bin = int(np.bincount(bins).argmax())
    return px[bins == top_bin].mean(axis=0)


def _apply_dominant_color_vote(
    mesh: trimesh.Trimesh,
    vnorm: np.ndarray,
    dominant_rgb: Optional[np.ndarray],
    weight: float = 0.5,
) -> trimesh.Trimesh:
    """Pull neutral mid-gray side vertices (wheel-arch/underside bleed) toward the voted body color."""
    if dominant_rgb is None:
        return mesh
    raw_vc = getattr(getattr(mesh, "visual", None), "vertex_colors", None)
    if raw_vc is None or len(raw_vc) != len(mesh.vertices):
        return mesh
    vc = np.asarray(raw_vc, dtype=np.uint8).copy()
    rgb = vc[:, :3].astype(np.float32)
    luma = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    chroma = rgb.max(axis=1) - rgb.min(axis=1)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    bleed = (chroma < 20.0) & (luma > 60.0) & (luma < 180.0) & (vnorm[:, 1] >= 0.25) & (np.abs(normals[:, 1]) < 0.6)
    if not np.any(bleed):
        return mesh
    vc[bleed, :3] = np.clip((1.0 - weight) * rgb[bleed] + weight * dominant_rgb[None, :], 0.0, 255.0).astype(np.uint8)
    out = mesh.copy()
    out.visual = trimesh.visual.ColorVisuals(mesh=out, vertex_colors=vc)
    return out


def _canonicalize_mesh_front_back(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Ensure +Z is the lower nose/front and -Z is the higher rear by flipping 180 deg around Y if needed."""
    out = mesh.copy()
    verts = np.asarray(out.vertices, dtype=np.float64)
    if len(verts) < 4:
        return out
    z_min, z_max = float(verts[:, 2].min()), float(verts[:, 2].max())
    y_min, y_max = float(verts[:, 1].min()), float(verts[:, 1].max())
    z_span = z_max - z_min
    y_span = y_max - y_min
    if z_span <= 1e-6 or y_span <= 1e-6:
        return out

    z_norm = (verts[:, 2] - z_min) / z_span
    pos_mask = z_norm >= 0.72
    neg_mask = z_norm <= 0.28
    if np.any(pos_mask) and np.any(neg_mask):
        y_pos_z = float(np.percentile(verts[pos_mask, 1], 90))
        y_neg_z = float(np.percentile(verts[neg_mask, 1], 90))
        if (y_pos_z - y_neg_z) / y_span > 0.08:
            out.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0.0, 1.0, 0.0]))
    return out


def _compute_projected_silhouette_iou(
    verts_norm: np.ndarray,
    faces: np.ndarray,
    alpha_fg: np.ndarray,
    u_fn: Callable[[np.ndarray], np.ndarray],
    v_fn: Callable[[np.ndarray], np.ndarray],
    grid_size: int = 48,
) -> float:
    """Compute 2D IoU between the projected mesh silhouette and a view's foreground alpha mask."""
    h, w = alpha_fg.shape
    if h == 0 or w == 0 or len(verts_norm) == 0:
        return 0.0

    scale = float(grid_size) / float(max(h, w))
    gh = max(4, int(round(h * scale)))
    gw = max(4, int(round(w * scale)))
    photo_sil = (
        np.asarray(
            Image.fromarray(((alpha_fg > 0.5).astype(np.uint8) * 255), mode="L").resize(
                (gw, gh), Image.Resampling.NEAREST
            ),
            dtype=np.uint8,
        )
        >= 128
    )

    sample_pts = verts_norm
    if len(faces) > 0:
        tri = verts_norm[faces]
        if len(faces) <= 4000:
            # Barycentric sampling so flat/low-poly faces fill their 2D projection
            steps = 6 if len(faces) <= 500 else 4
            bary = []
            for i in range(steps + 1):
                for j in range(steps + 1 - i):
                    w0 = i / steps
                    w1 = j / steps
                    w2 = 1.0 - w0 - w1
                    bary.append((w0, w1, w2))
            bary_arr = np.asarray(bary, dtype=np.float64)
            tri_pts = np.einsum("bk,fkd->fbd", bary_arr, tri).reshape(-1, 3)
            sample_pts = np.concatenate([verts_norm, tri_pts], axis=0)
        else:
            centroids = tri.mean(axis=1)
            sample_pts = np.concatenate([verts_norm, centroids], axis=0)

    u = np.clip(u_fn(sample_pts), 0.0, 1.0)
    v = np.clip(v_fn(sample_pts), 0.0, 1.0)
    ix = np.clip(np.round(u * (gw - 1)).astype(np.int64), 0, gw - 1)
    iy = np.clip(np.round((1.0 - v) * (gh - 1)).astype(np.int64), 0, gh - 1)

    mesh_sil = np.zeros((gh, gw), dtype=bool)
    mesh_sil[iy, ix] = True
    try:
        from scipy.ndimage import binary_closing, binary_fill_holes

        mesh_sil = binary_closing(mesh_sil, structure=np.ones((3, 3), dtype=bool))
        mesh_sil = binary_fill_holes(mesh_sil)
    except Exception:
        pass

    inter = int(np.logical_and(mesh_sil, photo_sil).sum())
    union = int(np.logical_or(mesh_sil, photo_sil).sum())
    return float(inter) / float(union) if union > 0 else 0.0


def _carve_open_cockpit_from_side(
    verts: np.ndarray,
    side_alpha: np.ndarray,
    u_is_z: bool,
) -> np.ndarray:
    """Depress central upper cockpit vertices where the mesh rises above the side-view silhouette."""
    h, w = side_alpha.shape
    if h < 4 or w < 4 or len(verts) < 8:
        return verts

    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    vspan = np.maximum(vmax - vmin, 1e-6)
    vnorm = (verts - vmin) / vspan

    fg = side_alpha > 0.5
    col_top_y = np.full(w, np.nan, dtype=np.float64)
    for col in range(w):
        ys = np.where(fg[:, col])[0]
        if len(ys) > 0:
            col_top_y[col] = 1.0 - (float(ys.min()) / float(max(h - 1, 1)))

    valid_cols = np.where(~np.isnan(col_top_y))[0]
    if len(valid_cols) < 4:
        return verts
    all_cols = np.arange(w, dtype=np.float64)
    col_top_y = np.interp(all_cols, valid_cols.astype(np.float64), col_top_y[valid_cols])

    # Map column profile to z_norm in [0, 1]
    z_photo_profile = col_top_y if u_is_z else col_top_y[::-1]

    out_verts = verts.copy()
    num_bins = min(32, w)
    z_edges = np.linspace(0.0, 1.0, num_bins + 1)
    x_n = vnorm[:, 0]
    y_n = vnorm[:, 1]
    z_n = vnorm[:, 2]
    central_x = (x_n >= 0.20) & (x_n <= 0.80)

    for b in range(num_bins):
        z0, z1 = float(z_edges[b]), float(z_edges[b + 1])
        z_mid = 0.5 * (z0 + z1)
        if z_mid < 0.20 or z_mid > 0.78:
            continue
        c0 = max(0, int(np.floor(z0 * (w - 1))))
        c1 = min(w, int(np.ceil(z1 * (w - 1))) + 1)
        if c1 <= c0:
            continue
        y_photo_top = float(np.median(z_photo_profile[c0:c1]))

        in_bin = central_x & (z_n >= z0) & (z_n <= z1)
        if not np.any(in_bin):
            continue
        y_mesh_top = float(y_n[in_bin].max())
        if y_mesh_top > y_photo_top + 0.04:
            target_y_norm = max(0.15, y_photo_top)
            depress_mask = in_bin & (y_n > target_y_norm)
            out_verts[depress_mask, 1] = vmin[1] + target_y_norm * vspan[1]

    return out_verts


def _apply_multiview_projection_to_mesh(
    mesh: trimesh.Trimesh,
    image_files: Sequence[Path],
    views: Optional[Sequence[str]] = None,
    rembg_session: Optional[Any] = None,
) -> trimesh.Trimesh:
    """Project multi-view photo colors onto mesh vertices and carve open-cockpit dips from side views."""
    if len(image_files) < 2 or len(mesh.vertices) == 0:
        return mesh

    out = _canonicalize_mesh_front_back(mesh)
    verts = np.asarray(out.vertices, dtype=np.float64)
    faces = np.asarray(out.faces, dtype=np.int64) if hasattr(out, "faces") else np.empty((0, 3), dtype=np.int64)

    # Top/3-4 views and low-IoU views only vote on the dominant body color, never project onto the mesh
    role_views: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    vote_views: List[Tuple[np.ndarray, np.ndarray]] = []
    has_excluded_view = False
    for info in _analyze_views(image_files, views, rembg_session):
        if info is None:
            continue
        role = info["role"]
        vote_views.append((info["rgb"], info["alpha"]))
        if role in _PROJECTION_EXCLUDED_ROLES:
            has_excluded_view = True
            continue
        if role not in role_views:
            role_views[role] = (info["rgb"], info["alpha"])

    if not role_views:
        return out

    def _norm_mesh(v: np.ndarray) -> np.ndarray:
        vmin = v.min(axis=0)
        vmax = v.max(axis=0)
        return (v - vmin) / np.maximum(vmax - vmin, 1e-6)

    def _uv_mapping_for_role(role: str, alpha_fg: np.ndarray, vnorm: np.ndarray) -> Tuple[
        Callable[[np.ndarray], np.ndarray],
        Callable[[np.ndarray], np.ndarray],
        float,
        bool,
    ]:
        if role == "front":
            u_fn = lambda p: p[:, 0]
            v_fn = lambda p: p[:, 1]
            return u_fn, v_fn, _compute_projected_silhouette_iou(vnorm, faces, alpha_fg, u_fn, v_fn), True
        if role == "back":
            u_fn = lambda p: 1.0 - p[:, 0]
            v_fn = lambda p: p[:, 1]
            return u_fn, v_fn, _compute_projected_silhouette_iou(vnorm, faces, alpha_fg, u_fn, v_fn), True
        if role in {"left", "right"}:
            u_z = lambda p: p[:, 2]
            u_1mz = lambda p: 1.0 - p[:, 2]
            v_fn = lambda p: p[:, 1]
            iou_z = _compute_projected_silhouette_iou(vnorm, faces, alpha_fg, u_z, v_fn)
            iou_1mz = _compute_projected_silhouette_iou(vnorm, faces, alpha_fg, u_1mz, v_fn)
            if iou_z >= iou_1mz:
                return u_z, v_fn, iou_z, True
            return u_1mz, v_fn, iou_1mz, False
        # top
        u_fn = lambda p: p[:, 0]
        v_z = lambda p: p[:, 2]
        v_1mz = lambda p: 1.0 - p[:, 2]
        iou_z = _compute_projected_silhouette_iou(vnorm, faces, alpha_fg, u_fn, v_z)
        iou_1mz = _compute_projected_silhouette_iou(vnorm, faces, alpha_fg, u_fn, v_1mz)
        if iou_z >= iou_1mz:
            return u_fn, v_z, iou_z, True
        return u_fn, v_1mz, iou_1mz, False

    vnorm = _norm_mesh(verts)

    # Open-cockpit / upper silhouette carving using best side view with IoU >= 0.60
    best_side_iou = 0.0
    best_side_alpha: Optional[np.ndarray] = None
    best_side_u_is_z = True
    for side_role in ("left", "right"):
        if side_role in role_views:
            _, side_alpha = role_views[side_role]
            _, _, side_iou, u_is_z = _uv_mapping_for_role(side_role, side_alpha, vnorm)
            if side_iou > best_side_iou:
                best_side_iou = side_iou
                best_side_alpha = side_alpha
                best_side_u_is_z = u_is_z

    if best_side_alpha is not None and best_side_iou >= 0.60:
        verts = _carve_open_cockpit_from_side(verts, best_side_alpha, u_is_z=best_side_u_is_z)
        out.vertices = verts
        vnorm = _norm_mesh(verts)

    # Recompute view mappings and filter by silhouette IoU >= 0.55
    valid_views: List[Tuple[str, np.ndarray, np.ndarray, Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray], np.ndarray, bool]] = []
    has_left = "left" in role_views
    has_right = "right" in role_views
    axis_map = {
        "front": np.array([0.0, 0.0, 1.0], dtype=np.float64),
        "back": np.array([0.0, 0.0, -1.0], dtype=np.float64),
        "left": np.array([-1.0, 0.0, 0.0], dtype=np.float64),
        "right": np.array([1.0, 0.0, 0.0], dtype=np.float64),
        "top": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    }

    for role, (rgb_fg, alpha_fg) in role_views.items():
        u_fn, v_fn, sil_iou, _ = _uv_mapping_for_role(role, alpha_fg, vnorm)
        if sil_iou >= PROJECTION_MIN_SILHOUETTE_IOU:
            symmetric_x = (role in {"left", "right"}) and not (has_left and has_right)
            valid_views.append((role, rgb_fg, alpha_fg, u_fn, v_fn, axis_map[role], symmetric_x))
        else:
            has_excluded_view = True

    dominant_rgb = _dominant_body_color(vote_views) if has_excluded_view else None

    if not valid_views:
        return _apply_dominant_color_vote(out, vnorm, dominant_rgb)

    # Multi-view vertex color projection
    normals = np.asarray(out.vertex_normals, dtype=np.float64)
    visual = getattr(out, "visual", None)
    raw_vc = getattr(visual, "vertex_colors", None)
    if raw_vc is not None and len(raw_vc) == len(verts):
        vc = np.asarray(raw_vc, dtype=np.uint8).copy()
    else:
        vc = np.full((len(verts), 4), [180, 180, 180, 255], dtype=np.uint8)

    # Score each vertex against each valid view's camera axis
    scores = np.full((len(verts), len(valid_views)), -1.0, dtype=np.float64)
    for v_idx, (_, _, _, _, _, cam_axis, symmetric_x) in enumerate(valid_views):
        if symmetric_x:
            scores[:, v_idx] = np.abs(normals[:, 0])
        else:
            scores[:, v_idx] = normals @ cam_axis

    best_view_idx = np.argmax(scores, axis=1)
    best_scores = scores[np.arange(len(verts)), best_view_idx]

    for v_idx, (_, rgb_fg, alpha_fg, u_fn, v_fn, _, _) in enumerate(valid_views):
        sel = (best_view_idx == v_idx) & (best_scores > 0.25)
        if not np.any(sel):
            continue
        sel_pts = vnorm[sel]
        u = np.clip(u_fn(sel_pts), 0.0, 1.0)
        v = np.clip(v_fn(sel_pts), 0.0, 1.0)
        vh, vw = rgb_fg.shape[:2]
        px = np.clip(np.round(u * (vw - 1)).astype(np.int64), 0, vw - 1)
        py = np.clip(np.round((1.0 - v) * (vh - 1)).astype(np.int64), 0, vh - 1)

        inside = alpha_fg[py, px] > 0.5
        if not np.any(inside):
            continue

        sel_indices = np.where(sel)[0][inside]
        photo_rgb = rgb_fg[py[inside], px[inside]].astype(np.float32)
        orig_rgb = vc[sel_indices, :3].astype(np.float32)

        pr, pg, pb = photo_rgb[:, 0], photo_rgb[:, 1], photo_rgb[:, 2]
        is_high_contrast = (
            ((pr > 130.0) & (pr > 1.45 * pg) & ((pr - pb) > 35.0))
            | (np.max(photo_rgb, axis=1) < 65.0)
            | (np.min(photo_rgb, axis=1) > 205.0)
        )
        weight = np.where(is_high_contrast, 1.0, 0.75)[:, None]
        blended = np.clip(weight * photo_rgb + (1.0 - weight) * orig_rgb, 0.0, 255.0).astype(np.uint8)
        vc[sel_indices, :3] = blended

    out.visual = trimesh.visual.ColorVisuals(mesh=out, vertex_colors=vc)
    return _apply_dominant_color_vote(out, vnorm, dominant_rgb)


def _generate_via_local(
    image_files: Sequence[Path],
    output_path: Path,
    views: Optional[Sequence[str]] = None,
) -> str:
    """Run free local image-to-3D using TripoSR on Apple Silicon MPS or CPU."""
    try:
        import torch
    except ImportError as exc:
        raise MeshGenerationError(
            "PyTorch is required for AI_3D_PROVIDER=local. Install torch and local 3D dependencies."
        ) from exc

    ai_pipeline_dir = str(Path(__file__).resolve().parent)
    if ai_pipeline_dir not in sys.path:
        sys.path.insert(0, ai_pipeline_dir)

    device = _select_local_device(torch)
    model_id = os.environ.get("LOCAL_3D_MODEL", LOCAL_TRIPOSR_DEFAULT_MODEL).strip() or LOCAL_TRIPOSR_DEFAULT_MODEL
    mc_resolution = int(os.environ.get("LOCAL_3D_MC_RESOLUTION", str(LOCAL_TRIPOSR_DEFAULT_MC_RESOLUTION)))
    chunk_size = int(os.environ.get("LOCAL_3D_CHUNK_SIZE", str(LOCAL_TRIPOSR_DEFAULT_CHUNK_SIZE)))

    primary_idx, _ = _select_mock_view_indices(len(image_files), views)
    view_infos: List[Optional[Dict[str, Any]]] = []

    try:
        model, rembg_session = _get_local_triposr_pipeline(model_id, device, chunk_size)
        from tsr.utils import resize_foreground

        if len(image_files) >= 2:
            try:
                view_infos = _analyze_views(image_files, views, rembg_session)
                primary_idx = _choose_primary_view_index(view_infos, views, primary_idx)
            except Exception:
                view_infos = []
        primary_image_path = image_files[primary_idx]

        # rembg foreground of the main image comes from the cache filled by _analyze_views (single rembg pass)
        cached_fg = _extract_view_foreground_rgba(primary_image_path, rembg_session=rembg_session)
        if rembg_session is not None and cached_fg is not None:
            rgb_fg, alpha_fg = cached_fg
            rgba_arr = np.dstack([rgb_fg, (np.clip(alpha_fg, 0.0, 1.0) * 255.0).astype(np.uint8)])
            rgba_img = resize_foreground(Image.fromarray(rgba_arr, mode="RGBA"), 0.85)
            arr = np.asarray(rgba_img, dtype=np.float32) / 255.0
            rgb = arr[:, :, :3] * arr[:, :, 3:4] + (1.0 - arr[:, :, 3:4]) * 0.5
            prepared_img = Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8))
        else:
            with Image.open(primary_image_path) as raw_img:
                prepared_img = ImageOps.exif_transpose(raw_img).convert("RGB")

        with torch.no_grad():
            scene_codes = model([prepared_img], device=device)
            meshes = model.extract_mesh(scene_codes, has_vertex_color=True, resolution=mc_resolution)
    except MeshGenerationError:
        raise
    except Exception as exc:
        raise MeshGenerationError(f"Local TripoSR 3D generation failed on device={device}: {exc}") from exc

    if not meshes:
        raise MeshGenerationError("Local TripoSR produced no output mesh.")

    mesh = meshes[0]
    # TripoSR uses +Z up (Blender convention); rotate -90 deg around X so +Y is up for glTF / voxelizer
    rot_x_neg90 = trimesh.transformations.rotation_matrix(-np.pi / 2.0, [1.0, 0.0, 0.0])
    mesh.apply_transform(rot_x_neg90)
    mesh = align_mesh_canonical(mesh)
    mesh = _orient_long_axis_to_z(mesh)
    mesh = _fit_mesh_height_to_side_view(mesh, _pick_side_alpha(view_infos))
    if len(image_files) >= 2:
        try:
            mesh = _apply_multiview_projection_to_mesh(
                mesh,
                image_files=image_files,
                views=views,
                rembg_session=rembg_session,
            )
        except Exception:
            pass
    mesh = _normalize_shaded_vertex_colors(mesh)
    try:
        mesh = _decimate_mesh_preserving_colors(mesh)
    except Exception:
        pass

    glb_bytes = mesh.export(file_type="glb")
    if isinstance(glb_bytes, str):
        glb_bytes = glb_bytes.encode("utf-8")
    written = _write_glb_bytes(bytes(glb_bytes), output_path)
    _validate_glb_geometry(output_path)
    return written


def image_to_glb(
    image_path: Union[str, Sequence[str]],
    output_glb_path: str,
    views: Optional[Sequence[str]] = None,
) -> str:
    """
    SHARED_CONTRACT.md entry point:
    Convert 1..6 2D MOC/object images into a colored 3D .glb mesh file.

    Behavior is controlled by environment variables:
      - MOCK_MODE: When truthy ('true', 'True', '1'), skips paid APIs and generates
        a colored 3D .glb locally using trimesh.
      - MOCK_SHAPE: Optional ('extrude', 'image', 'sphere', or 'cube'; default 'extrude')
        when MOCK_MODE is enabled.
      - AI_3D_PROVIDER: Optional ('auto', 'tripo3d', 'replicate', 'huggingface', 'local', default 'auto').
      - AI_3D_API_KEY: API key for Tripo3D or Replicate (optional for 'huggingface' and 'local').
      - HF_SPACE: Optional Hugging Face Space ID (default 'tencent/Hunyuan3D-2mv' with fallback).
      - HF_TOKEN: Optional Hugging Face token to increase free ZeroGPU quota.
      - AI_3D_MODEL: Optional for Replicate ('trellis' or 'instantmesh', default 'trellis').

    Args:
        image_path: Single input image path or sequence of 1..6 image paths (.jpg, .png, .webp).
        output_glb_path: Destination path for the generated .glb file.
        views: Optional sequence of view labels ('front', 'left', 'back', 'right', 'top', 'other')
            matching image_path.

    Returns:
        Path string of the generated .glb file.
    """
    image_files, normalized_views = _normalize_image_inputs(image_path, views=views)
    out_path = _prepare_output_path(output_glb_path)

    if _is_truthy(os.environ.get("MOCK_MODE")):
        mock_shape = os.environ.get("MOCK_SHAPE", "").strip() or "extrude"
        return _generate_mock_glb(
            out_path,
            shape=mock_shape,
            image_paths=image_files,
            views=normalized_views,
        )

    api_key = os.environ.get("AI_3D_API_KEY", "").strip()
    provider = _resolve_provider(api_key)

    if provider == "local":
        return _generate_via_local(
            image_files=image_files,
            output_path=out_path,
            views=normalized_views,
        )

    if provider == "huggingface":
        return _generate_via_huggingface(
            image_files=image_files,
            output_path=out_path,
            api_key=api_key,
            views=normalized_views,
        )

    if not api_key:
        raise ValueError(
            "AI_3D_API_KEY environment variable is required when MOCK_MODE is disabled "
            "(or set AI_3D_PROVIDER=huggingface or AI_3D_PROVIDER=local for free inference)."
        )

    poll_interval = _get_float_env("AI_3D_POLL_INTERVAL", DEFAULT_POLL_INTERVAL_SECONDS)
    timeout_seconds = _get_float_env("AI_3D_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS)

    if provider == "replicate":
        return _generate_via_replicate(
            image_files=image_files,
            output_path=out_path,
            api_key=api_key,
            poll_interval=poll_interval,
            timeout_seconds=timeout_seconds,
        )
    return _generate_via_tripo3d(
        image_files=image_files,
        output_path=out_path,
        api_key=api_key,
        poll_interval=poll_interval,
        timeout_seconds=timeout_seconds,
        views=normalized_views,
    )


__all__ = [
    "MeshGenerationError",
    "image_to_glb",
]
