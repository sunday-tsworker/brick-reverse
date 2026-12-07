"""LDraw .dat geometry parser and part shape catalog backed by frontend/public/ldraw."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

STUD_LDU = 20.0
PLATE_LDU = 8.0

# Default LDraw library inside the workspace frontend
DEFAULT_LDRAW_DIR = Path(__file__).resolve().parent.parent / "frontend" / "public" / "ldraw"

# 4 proper 90-degree Y-axis LDraw rotation matrices (det = +1)
ROT_0 = (1, 0, 0, 0, 1, 0, 0, 0, 1)
ROT_90 = (0, 0, 1, 0, 1, 0, -1, 0, 0)
ROT_180 = (-1, 0, 0, 0, 1, 0, 0, 0, -1)
ROT_270 = (0, 0, -1, 0, 1, 0, 1, 0, 0)
ALL_Y_ROTATIONS: Tuple[Tuple[int, ...], ...] = (ROT_0, ROT_90, ROT_180, ROT_270)


@dataclass(frozen=True)
class LDrawPartEntry:
    """Indexed geometry and stud-grid placement profile for a single LDraw part."""

    part_id: str
    part_name: str
    category: str  # tile | slope | curved_slope | round | cone | arch | windscreen | tire | rim
    body_min_ldu: Tuple[float, float, float]
    body_max_ldu: Tuple[float, float, float]
    span_stud_plate: Tuple[int, int, int]  # (span_x_studs, span_y_plates, span_z_studs) in ROT_0
    local_occupancy: np.ndarray  # bool array shape (sx, sy_plates, sz) in ROT_0
    slope_axis_sign: Optional[Tuple[int, int]] = None  # local (dx, dz) facing lower side of slope in ROT_0

    @property
    def body_center_ldu(self) -> Tuple[float, float, float]:
        return (
            0.5 * (self.body_min_ldu[0] + self.body_max_ldu[0]),
            0.5 * (self.body_min_ldu[1] + self.body_max_ldu[1]),
            0.5 * (self.body_min_ldu[2] + self.body_max_ldu[2]),
        )


@dataclass(frozen=True)
class WheelAssemblySpec:
    """Co-centered matching LEGO tire + rim pair indexed from LDraw .dat files."""

    name: str
    tire_id: str
    tire_name: str
    rim_id: str
    rim_name: str
    radius_ldu: float
    half_width_ldu: float


# Curated open primitive definitions: (part_id, part_name, category, fallback_dims_stud_plate, slope_dir_xz)
# Dimensions and local geometry are refined automatically from real .dat files when available.
_CORE_PART_SEEDS: Tuple[Tuple[str, str, str, Tuple[int, int, int], Optional[Tuple[int, int]]], ...] = (
    # Tiles (flat smooth top surfaces, 1 plate thick)
    ("4162", "Tile 1 x 8", "tile", (8, 1, 1), None),
    ("87079", "Tile 2 x 4", "tile", (4, 1, 2), None),
    ("26603", "Tile 2 x 3", "tile", (3, 1, 2), None),
    ("6636", "Tile 1 x 6", "tile", (6, 1, 1), None),
    ("2431", "Tile 1 x 4", "tile", (4, 1, 1), None),
    ("3068b", "Tile 2 x 2", "tile", (2, 1, 2), None),
    ("63864", "Tile 1 x 3", "tile", (3, 1, 1), None),
    ("14719", "Tile 2 x 2 Corner", "corner_tile", (2, 1, 2), None),
    ("3069b", "Tile 1 x 2", "tile", (2, 1, 1), None),
    ("2412b", "Tile 1 x 2 Grille", "tile", (2, 1, 1), None),
    ("3070b", "Tile 1 x 1", "tile", (1, 1, 1), None),
    # Standard Slopes (sloped face points toward -Z in local ROT_0)
    ("3037", "Slope Brick 45 2 x 4", "slope", (4, 3, 2), (0, -1)),
    ("3038", "Slope Brick 45 2 x 3", "slope", (3, 3, 2), (0, -1)),
    ("3039", "Slope Brick 45 2 x 2", "slope", (2, 3, 2), (0, -1)),
    ("3040b", "Slope Brick 45 2 x 1", "slope", (1, 3, 2), (0, -1)),
    ("3298", "Slope Brick 33 3 x 2", "slope", (2, 3, 3), (0, -1)),
    ("4286", "Slope Brick 33 3 x 1", "slope", (1, 3, 3), (0, -1)),
    ("61409", "Slope Brick 18 2 x 1 Grille", "slope", (1, 2, 2), (0, -1)),
    ("85984", "Slope Brick 31 1 x 2 x 2/3", "slope", (2, 2, 1), (0, -1)),
    ("54200", "Slope Brick 31 1 x 1 x 2/3", "slope", (1, 2, 1), (0, -1)),
    # Inverted Slopes (bottom narrower, bevel open toward -Z in local ROT_0)
    ("3660", "Slope Brick 45 2 x 2 Inverted", "inverted_slope", (2, 3, 2), (0, -1)),
    ("3665", "Slope Brick 45 2 x 1 Inverted", "inverted_slope", (1, 3, 2), (0, -1)),
    ("4287", "Slope Brick 33 3 x 1 Inverted", "inverted_slope", (1, 3, 3), (0, -1)),
    ("24201", "Slope Brick Curved 2 x 1 Inverted", "inverted_slope", (1, 2, 2), (0, -1)),
    ("32803", "Slope Brick Curved 2 x 2 Inverted", "inverted_slope", (2, 2, 2), (0, -1)),
    # Curved & Wedge Slopes
    ("88930", "Slope Brick Curved 4 x 2 No Studs", "curved_slope", (4, 2, 2), (0, -1)),
    ("43710", "Slope Brick Curved 4 x 2 Wedge Right", "wedge_slope", (2, 3, 4), (0, -1)),
    ("43711", "Slope Brick Curved 4 x 2 Wedge Left", "wedge_slope", (2, 3, 4), (0, -1)),
    ("30363", "Slope Brick 18 4 x 2", "slope", (2, 3, 4), (0, -1)),
    ("3045", "Slope Brick 45 2 x 2 Double Convex", "corner_slope", (2, 3, 2), None),
    ("3046", "Slope Brick 45 2 x 2 Double Concave", "corner_slope", (2, 3, 2), None),
    ("93273", "Slope Brick Curved 4 x 1 Double", "curved_slope", (1, 2, 4), None),
    ("85970", "Slope Brick Curved 1 x 8 with Plate 1 x 2", "curved_slope", (1, 3, 10), (0, -1)),
    ("24309", "Slope Brick Curved 3 x 2", "curved_slope", (2, 3, 3), (0, -1)),
    ("50950", "Slope Brick Curved 3 x 1", "curved_slope", (1, 3, 3), (0, -1)),
    ("47457", "Slope Brick Curved 2 x 2 x 2/3", "curved_slope", (2, 2, 2), (0, -1)),
    ("15068", "Slope Brick Curved 2 x 2 x 2/3", "curved_slope", (2, 2, 2), (0, -1)),
    ("11477", "Slope Brick Curved 2 x 1", "curved_slope", (1, 2, 2), (0, -1)),
    ("29119", "Slope Brick Curved 2 x 1 Wedge Right", "wedge_slope", (1, 2, 2), (0, -1)),
    ("29120", "Slope Brick Curved 2 x 1 Wedge Left", "wedge_slope", (1, 2, 2), (0, -1)),
    ("15672", "Slope Plate 45 2 x 1", "wedge_slope", (1, 3, 2), (0, -1)),
    ("6081", "Brick 2 x 4 Curved Top", "curved_top", (4, 4, 2), None),
    # Wedge Plates (1 plate thick tapered wing plates)
    ("41769", "Plate 4 x 2 Wing Right", "wedge_plate", (2, 1, 4), None),
    ("41770", "Plate 4 x 2 Wing Left", "wedge_plate", (2, 1, 4), None),
    ("43722", "Plate 3 x 2 Wing Right", "wedge_plate", (2, 1, 3), None),
    ("43723", "Plate 3 x 2 Wing Left", "wedge_plate", (2, 1, 3), None),
    ("24299", "Plate 2 x 2 Wing Right", "wedge_plate", (2, 1, 2), None),
    ("24307", "Plate 2 x 2 Wing Left", "wedge_plate", (2, 1, 2), None),
    # Round Bricks, Tiles, Plates, Cones & Panels
    ("98138", "Tile 1 x 1 Round", "round_tile", (1, 1, 1), None),
    ("4073", "Plate 1 x 1 Round", "round_plate", (1, 1, 1), None),
    ("4865", "Panel 1 x 2 x 1", "panel", (2, 3, 1), None),
    ("87552", "Panel 1 x 2 x 2", "panel", (2, 6, 1), None),
    ("3941", "Brick 2 x 2 Round", "round", (2, 3, 2), None),
    ("3062b", "Brick 1 x 1 Round", "round", (1, 3, 1), None),
    ("3943b", "Cone 4 x 4 x 2", "cone", (4, 6, 4), None),
    ("3942c", "Cone 2 x 2 x 2", "cone", (2, 6, 2), None),
    ("4589", "Cone 1 x 1", "cone", (1, 3, 1), None),
    # Arches & Mudguards
    ("6182", "Arch 1 x 4 x 2", "arch", (4, 6, 1), None),
    ("3659", "Arch 1 x 4", "arch", (4, 3, 1), None),
    ("50745", "Car Mudguard 4 x 2.5 x 2", "mudguard", (4, 6, 2), None),
    ("35789", "Car Mudguard 4 x 2.5 x 2 Rounded", "mudguard", (4, 6, 2), None),
    ("18974", "Car Mudguard 4 x 2.5 x 2.333", "mudguard", (4, 7, 2), None),
    ("98282", "Car Mudguard 4 x 2.5 x 1", "mudguard", (4, 4, 2), None),
    ("49097", "Car Mudguard 3 x 2.5 x 1", "mudguard", (3, 3, 2), None),
    ("62361", "Car Mudguard 6 x 1.5 x 1", "mudguard", (2, 4, 6), None),
    # Windscreens
    ("4176", "Windscreen 2 x 6 x 2", "windscreen", (6, 6, 2), (0, -1)),
    ("3823", "Windscreen 2 x 4 x 2", "windscreen", (4, 6, 2), (0, -1)),
    ("62360", "Windscreen 3 x 6 x 1 Curved", "windscreen", (6, 3, 3), (0, -1)),
    ("2437", "Windscreen 3 x 4 x 1.333", "windscreen", (4, 4, 3), (0, -1)),
)

# Verified co-centered Wheel + Tire assemblies (sorted small -> large)
_WHEEL_SEED_PAIRS: Tuple[Tuple[str, str, str, str, str, float, float], ...] = (
    ("Classic Small Wheel", "50951", "Tyre 6/30 x 11", "50944", "Wheel Rim 6.4 x 11", 19.0, 8.0),
    ("Compact Sports Wheel", "11209", "Tyre 10/32 x 14", "11208", "Wheel Rim 10 x 14", 26.3, 12.5),
    ("Wide Street Wheel", "58090", "Tyre 14/50 x 17", "55981", "Wheel Rim 14 x 18", 38.0, 17.0),
    ("Off-Road Large Wheel", "6581", "Tyre 20/40 x 33", "6582", "Wheel Rim 20 x 33", 61.0, 25.0),
)


def _resolve_ldraw_file(name: str, ldraw_root: Path) -> Optional[Path]:
    """Locate a .dat file within standard LDraw folders (parts/, p/, parts/s/)."""
    clean = name.replace("\\", "/").lstrip("/")
    candidates = [clean, clean.lower()]
    if not clean.lower().endswith(".dat"):
        candidates.extend([f"{clean}.dat", f"{clean.lower()}.dat"])

    for base in (ldraw_root / "parts", ldraw_root / "p", ldraw_root / "parts" / "s"):
        for cand in candidates:
            path = base / cand
            if path.is_file():
                return path
    return None


def parse_ldraw_part_triangles(
    part_name: str,
    ldraw_root: Path = DEFAULT_LDRAW_DIR,
    _max_depth: int = 10,
) -> Optional[np.ndarray]:
    """Recursively collect triangle soup (N, 3, 3) in LDU for an LDraw .dat part."""
    root_file = _resolve_ldraw_file(part_name, ldraw_root)
    if root_file is None:
        return None

    tris: List[np.ndarray] = []

    def _walk(dat_path: Path, mat: np.ndarray, depth: int) -> None:
        if depth > _max_depth:
            return
        with dat_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                toks = line.strip().split()
                if not toks:
                    continue
                cmd = toks[0]
                if cmd == "1" and len(toks) >= 15:
                    vals = [float(x) for x in toks[2:14]]
                    sub_mat = np.array(
                        [
                            [vals[3], vals[4], vals[5], vals[0]],
                            [vals[6], vals[7], vals[8], vals[1]],
                            [vals[9], vals[10], vals[11], vals[2]],
                            [0.0, 0.0, 0.0, 1.0],
                        ],
                        dtype=np.float64,
                    )
                    sub_file = _resolve_ldraw_file(toks[14], ldraw_root)
                    if sub_file is not None:
                        _walk(sub_file, mat @ sub_mat, depth + 1)
                elif cmd == "3" and len(toks) >= 11:
                    tri = np.array(
                        [
                            [float(toks[2]), float(toks[3]), float(toks[4]), 1.0],
                            [float(toks[5]), float(toks[6]), float(toks[7]), 1.0],
                            [float(toks[8]), float(toks[9]), float(toks[10]), 1.0],
                        ],
                        dtype=np.float64,
                    )
                    tris.append((mat @ tri.T).T[:, :3])
                elif cmd == "4" and len(toks) >= 14:
                    quad = np.array(
                        [
                            [float(toks[2]), float(toks[3]), float(toks[4]), 1.0],
                            [float(toks[5]), float(toks[6]), float(toks[7]), 1.0],
                            [float(toks[8]), float(toks[9]), float(toks[10]), 1.0],
                            [float(toks[11]), float(toks[12]), float(toks[13]), 1.0],
                        ],
                        dtype=np.float64,
                    )
                    q_pts = (mat @ quad.T).T[:, :3]
                    tris.append(q_pts[[0, 1, 2]])
                    tris.append(q_pts[[0, 2, 3]])

    _walk(root_file, np.eye(4, dtype=np.float64), 0)
    if not tris:
        return None
    return np.asarray(tris, dtype=np.float64)


def parse_ldraw_part_vertices(
    part_name: str,
    ldraw_root: Path = DEFAULT_LDRAW_DIR,
    _max_depth: int = 10,
) -> Optional[np.ndarray]:
    """Recursively sample vertices (M, 3) in LDU for an LDraw .dat part."""
    tris = parse_ldraw_part_triangles(part_name, ldraw_root=ldraw_root, _max_depth=_max_depth)
    if tris is None or len(tris) == 0:
        return None
    return tris.reshape(-1, 3)


def render_triangles_to_image(
    tris: np.ndarray,
    yaw_deg: float = 35.0,
    pitch_deg: float = 20.0,
    size: int = 128,
) -> "Image.Image":
    """Render an LDraw triangle soup (N, 3, 3) to a shaded RGB PIL thumbnail on white background."""
    from PIL import Image, ImageDraw

    arr = np.asarray(tris, dtype=np.float64)
    if arr.size == 0:
        return Image.new("RGB", (size, size), (255, 255, 255))
    pts = arr.reshape(-1, 3)
    mn, mx = pts.min(axis=0), pts.max(axis=0)
    center = 0.5 * (mn + mx)
    scale = 0.78 * size / max(float((mx - mn).max()), 1e-6)
    arr = (arr - center) * scale

    ry, rp = np.radians(yaw_deg), np.radians(pitch_deg)
    rot_y = np.array(
        [[np.cos(ry), 0.0, np.sin(ry)], [0.0, 1.0, 0.0], [-np.sin(ry), 0.0, np.cos(ry)]],
        dtype=np.float64,
    )
    rot_p = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(rp), -np.sin(rp)], [0.0, np.sin(rp), np.cos(rp)]],
        dtype=np.float64,
    )
    rot_mat = rot_p @ rot_y @ np.diag([1.0, -1.0, 1.0])
    rotated = np.einsum("ij,nkj->nki", rot_mat, arr)

    v0, v1, v2 = rotated[:, 0], rotated[:, 1], rotated[:, 2]
    nrm = np.cross(v1 - v0, v2 - v0)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
    light = np.array([0.4, 0.7, 0.58], dtype=np.float64)
    light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.abs(nrm @ light)
    order = np.argsort(rotated[:, :, 2].mean(axis=1))

    img = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    cx = size * 0.5
    for idx in order:
        p0, p1, p2 = rotated[idx]
        val = int(np.clip(shade[idx] * 215.0, 40.0, 235.0))
        draw.polygon(
            [(cx + p0[0], cx - p0[1]), (cx + p1[0], cx - p1[1]), (cx + p2[0], cx - p2[1])],
            fill=(val, val, val),
        )
    return img


def _triangle_hit_test_xz(
    tris_ldu: np.ndarray,
    body_min: Tuple[float, float, float],
    sx: int,
    sz: int,
) -> np.ndarray:
    """Return a (sx, sz) boolean mask of stud centers covered by any 2D XZ triangle."""
    t2 = tris_ldu[:, :, [0, 2]]
    v0 = t2[:, 2] - t2[:, 0]
    v1 = t2[:, 1] - t2[:, 0]
    d00 = np.sum(v0 * v0, axis=1)
    d01 = np.sum(v0 * v1, axis=1)
    d11 = np.sum(v1 * v1, axis=1)
    denom = d00 * d11 - d01 * d01
    valid = np.abs(denom) > 1e-6
    mask_2d = np.zeros((sx, sz), dtype=bool)
    for ix in range(sx):
        for iz in range(sz):
            p = np.array([body_min[0] + (ix + 0.5) * STUD_LDU, body_min[2] + (iz + 0.5) * STUD_LDU])
            v2 = p - t2[:, 0]
            d02 = np.sum(v0 * v2, axis=1)
            d12 = np.sum(v1 * v2, axis=1)
            u = np.zeros_like(denom)
            v = np.zeros_like(denom)
            u[valid] = (d11[valid] * d02[valid] - d01[valid] * d12[valid]) / denom[valid]
            v[valid] = (d00[valid] * d12[valid] - d01[valid] * d02[valid]) / denom[valid]
            if np.any(valid & (u >= -1e-4) & (v >= -1e-4) & (u + v <= 1.0001)):
                mask_2d[ix, iz] = True
    return mask_2d


def _rasterize_local_occupancy(
    pts_ldu: Optional[np.ndarray],
    body_min: Tuple[float, float, float],
    span: Tuple[int, int, int],
    category: str,
    slope_dir: Optional[Tuple[int, int]],
    tris_ldu: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build a stud-x-plate boolean occupancy mask representing a part's body footprint."""
    sx, sy, sz = span
    if category in ("round_tile", "round_plate") or span == (1, 1, 1):
        return np.ones((sx, sy, sz), dtype=bool)

    # Analytical bevel cutout for slopes/curved slopes/wedge slopes whose boundary faces touch grid corners
    if category in ("slope", "curved_slope", "wedge_slope") and slope_dir == (0, -1):
        mask = np.ones((sx, sy, sz), dtype=bool)
        for z_idx in range(sz):
            frac = (z_idx + 1) / float(sz)
            h_lim = max(1, int(np.floor(frac * sy))) if z_idx < sz - 1 else sy
            if h_lim < sy:
                mask[:, h_lim:, z_idx] = False
        if np.all(mask) and sy >= 2:
            # 1-stud deep micro-slopes (e.g. 54200, 85984): leave top half open so top bevel faces -Z
            mask[:, sy - 1 :, 0] = False
        if category == "wedge_slope" and sx >= 2 and tris_ldu is not None and len(tris_ldu) > 0:
            mask_2d = _triangle_hit_test_xz(tris_ldu, body_min, sx, sz)
            if np.any(mask_2d):
                mask &= mask_2d[:, np.newaxis, :]
        return mask

    # Analytical bevel cutout for inverted slopes (bottom narrower, top full width, bevel open toward -Z)
    if category == "inverted_slope" and slope_dir == (0, -1):
        mask = np.ones((sx, sy, sz), dtype=bool)
        for z_idx in range(sz):
            frac = (z_idx + 1) / float(sz)
            h_occ = max(1, int(np.floor(frac * sy))) if z_idx < sz - 1 else sy
            if h_occ < sy:
                mask[:, : sy - h_occ, z_idx] = False
        if np.all(mask) and sy >= 2:
            mask[:, :1, 0] = False
        return mask

    # Corner slopes (3045 convex / 3046 concave): top layer occupied only where top studs exist
    if category == "corner_slope" and pts_ldu is not None and len(pts_ldu) > 0 and sy >= 2:
        stud_pts = pts_ldu[pts_ldu[:, 1] < body_min[1] - 0.5]
        if len(stud_pts) > 0:
            mask = np.ones((sx, sy, sz), dtype=bool)
            top_2d = np.zeros((sx, sz), dtype=bool)
            s_ix = np.clip(np.floor((stud_pts[:, 0] - body_min[0]) / STUD_LDU).astype(int), 0, sx - 1)
            s_iz = np.clip(np.floor((stud_pts[:, 2] - body_min[2]) / STUD_LDU).astype(int), 0, sz - 1)
            top_2d[s_ix, s_iz] = True
            if np.any(top_2d) and not np.all(top_2d):
                mask[:, sy - 1, :] = top_2d
                return mask

    # Exact 2D stud-center triangle hit-test for 1-plate tapered wedge plates and corner tiles
    if category in ("wedge_plate", "corner_tile") and tris_ldu is not None and len(tris_ldu) > 0:
        mask_2d = _triangle_hit_test_xz(tris_ldu, body_min, sx, sz)
        if np.any(mask_2d):
            return np.broadcast_to(mask_2d[:, np.newaxis, :], (sx, sy, sz)).copy()

    if pts_ldu is not None and len(pts_ldu) > 0:
        rel_x = (pts_ldu[:, 0] - body_min[0]) / STUD_LDU
        rel_y = (body_min[1] + sy * PLATE_LDU - pts_ldu[:, 1]) / PLATE_LDU  # 0 at bottom, sy at top (-Y up)
        rel_z = (pts_ldu[:, 2] - body_min[2]) / STUD_LDU
        ix = np.clip(np.floor(rel_x).astype(int), 0, sx - 1)
        iy = np.clip(np.floor(rel_y).astype(int), 0, sy - 1)
        iz = np.clip(np.floor(rel_z).astype(int), 0, sz - 1)
        mask = np.zeros((sx, sy, sz), dtype=bool)
        mask[ix, iy, iz] = True
        if np.any(mask):
            return mask

    return np.ones((sx, sy, sz), dtype=bool)


def compute_part_ldraw_origin(
    entry: LDrawPartEntry,
    grid_pos: Tuple[int, int, int],
    grid_shape: Tuple[int, int, int],
    rot: Tuple[int, ...],
) -> Tuple[float, float, float]:
    """Compute exact LDraw (x, y, z) translation placing `entry` at rotated `grid_pos`."""
    nx, _, nz = grid_shape
    sx0, sy0, sz0 = entry.span_stud_plate
    # Determine rotated span in world grid
    if rot in (ROT_90, ROT_270):
        wsx, wsy, wsz = sz0, sy0, sx0
    else:
        wsx, wsy, wsz = sx0, sy0, sz0

    ix, iy, iz = grid_pos
    target_cx = (ix + wsx * 0.5 - nx * 0.5) * STUD_LDU
    target_cy = -(iy + wsy * 0.5) * PLATE_LDU
    target_cz = (iz + wsz * 0.5 - nz * 0.5) * STUD_LDU

    rmat = np.array(rot, dtype=np.float64).reshape(3, 3)
    local_center = np.array(entry.body_center_ldu, dtype=np.float64)
    offset = rmat @ local_center
    return (
        round(float(target_cx - offset[0]), 4),
        round(float(target_cy - offset[1]), 4),
        round(float(target_cz - offset[2]), 4),
    )


def _entry_from_geometry(part_id: str, tris: Optional[np.ndarray]) -> Optional[LDrawPartEntry]:
    """Build a stud-up LDrawPartEntry from raw triangles (no hard-coded dimensions)."""
    if tris is None or len(tris) == 0:
        return None
    pts = tris.reshape(-1, 3)
    mn, mx = pts.min(axis=0), pts.max(axis=0)
    ext_x, ext_z = float(mx[0] - mn[0]), float(mx[2] - mn[2])
    sx, sz = int(round(ext_x / STUD_LDU)), int(round(ext_z / STUD_LDU))
    sy = int(round(float(mx[1]) / PLATE_LDU))
    if sx < 1 or sz < 1 or sy < 1 or sx > 8 or sz > 8 or sy > 12:
        return None
    if abs(ext_x - sx * STUD_LDU) > 2.5 or abs(ext_z - sz * STUD_LDU) > 2.5:
        return None
    if abs(float(mx[1]) - sy * PLATE_LDU) > 1.5 or float(mn[1]) < -4.5:
        return None  # not seated at y=0..h with studs facing up (-Y)
    has_studs = float(mn[1]) < -0.5
    cx, cz = 0.5 * (float(mn[0]) + float(mx[0])), 0.5 * (float(mn[2]) + float(mx[2]))
    body_min = (round(cx - 0.5 * sx * STUD_LDU, 2), 0.0, round(cz - 0.5 * sz * STUD_LDU, 2))
    body_max = (round(cx + 0.5 * sx * STUD_LDU, 2), round(sy * PLATE_LDU, 2), round(cz + 0.5 * sz * STUD_LDU, 2))

    # Densify (vertices + edge midpoints + centroids) and build per-column top/bottom plate heights
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    dense = np.concatenate([pts, (a + b) / 2, (b + c) / 2, (a + c) / 2, (a + b + c) / 3])
    dense = dense[dense[:, 1] >= -0.5]  # drop stud cylinders above the body top
    ix = np.clip(np.floor((dense[:, 0] - body_min[0]) / STUD_LDU).astype(int), 0, sx - 1)
    iz = np.clip(np.floor((dense[:, 2] - body_min[2]) / STUD_LDU).astype(int), 0, sz - 1)
    h_up = (sy * PLATE_LDU - dense[:, 1]) / PLATE_LDU  # height above part bottom, in plates
    top = np.full((sx, sz), float(sy))
    bot = np.zeros((sx, sz))
    for i in range(sx):
        for k in range(sz):
            sel = (ix == i) & (iz == k)
            if sel.any():
                top[i, k] = float(h_up[sel].max())
                bot[i, k] = float(h_up[sel].min())
    n_top = np.clip(np.rint(top).astype(int), 1, sy)
    n_bot = np.clip(np.rint(bot).astype(int), 0, sy - 1)
    n_bot = np.minimum(n_bot, n_top - 1)
    occ = np.zeros((sx, sy, sz), dtype=bool)
    for i in range(sx):
        for k in range(sz):
            occ[i, n_bot[i, k]:n_top[i, k], k] = True
    top_varies = bool((n_top < sy).any())
    bot_varies = bool((n_bot > 0).any())
    if top_varies:
        category = "slope"
    elif bot_varies:
        category = "inverted_slope"
    elif not has_studs:
        category = "tile"
    else:
        category = "plate" if sy == 1 else "brick"
    return LDrawPartEntry(
        part_id=part_id,
        part_name=f"{category.replace('_', ' ').title()} {sx} x {sz} ({part_id})",
        category=category,
        body_min_ldu=body_min,
        body_max_ldu=body_max,
        span_stud_plate=(sx, sy, sz),
        local_occupancy=occ,
        slope_axis_sign=None,
    )


class LDrawCatalog:
    """Indexed catalog of core LEGO primitive parts and wheel+tire assemblies."""

    def __init__(self, ldraw_root: Path = DEFAULT_LDRAW_DIR) -> None:
        self.ldraw_root = ldraw_root
        self.parts: Dict[str, LDrawPartEntry] = {}
        self.wheels: List[WheelAssemblySpec] = []
        self._build_index()

    def _build_index(self) -> None:
        for pid, name, category, fallback_span, slope_dir in _CORE_PART_SEEDS:
            tris = parse_ldraw_part_triangles(f"{pid}.dat", self.ldraw_root) if self.ldraw_root.is_dir() else None
            pts = tris.reshape(-1, 3) if tris is not None and len(tris) > 0 else None
            sx, sy, sz = fallback_span
            if pts is not None and len(pts) > 0:
                mn = pts.min(axis=0)
                mx = pts.max(axis=0)
                # Strip stud extrusion above y=0 when the part sits downward (y in [0, sy*8])
                if mx[1] >= 4.0 and mn[1] < 0.0:
                    if abs(mx[1] - sy * PLATE_LDU) <= 4.5:
                        body_min_y = 0.0
                        body_max_y = round(sy * PLATE_LDU, 2)
                    else:
                        body_max_y = round(float(mx[1]), 2)
                        body_min_y = round(body_max_y - sy * PLATE_LDU, 2)
                elif mx[1] <= 0.5 and mn[1] < -4.0:
                    # Parts anchored with bottom at y=0 and extending upward (-Y), e.g. 54200 / 11477
                    body_max_y = 0.0
                    body_min_y = round(-sy * PLATE_LDU, 2)
                else:
                    body_min_y = round(float(mn[1]), 2)
                    body_max_y = round(float(body_min_y + sy * PLATE_LDU), 2)
                cx = 0.5 * (float(mn[0]) + float(mx[0]))
                cz = 0.5 * (float(mn[2]) + float(mx[2]))
                # Snap horizontal body bounds to exact stud multiples around center
                body_min_x = round(cx - 0.5 * sx * STUD_LDU, 2)
                body_max_x = round(cx + 0.5 * sx * STUD_LDU, 2)
                body_min_z = round(cz - 0.5 * sz * STUD_LDU, 2)
                body_max_z = round(cz + 0.5 * sz * STUD_LDU, 2)
                body_min = (body_min_x, body_min_y, body_min_z)
                body_max = (body_max_x, body_max_y, body_max_z)
            else:
                body_min = (-0.5 * sx * STUD_LDU, 0.0, -0.5 * sz * STUD_LDU)
                body_max = (0.5 * sx * STUD_LDU, sy * PLATE_LDU, 0.5 * sz * STUD_LDU)

            occ = _rasterize_local_occupancy(pts, body_min, fallback_span, category, slope_dir, tris_ldu=tris)
            self.parts[pid] = LDrawPartEntry(
                part_id=pid,
                part_name=name,
                category=category,
                body_min_ldu=body_min,
                body_max_ldu=body_max,
                span_stud_plate=fallback_span,
                local_occupancy=occ,
                slope_axis_sign=slope_dir,
            )

        for name, tire_id, tire_name, rim_id, rim_name, radius_ldu, half_w_ldu in _WHEEL_SEED_PAIRS:
            pts = parse_ldraw_part_vertices(f"{tire_id}.dat", self.ldraw_root) if self.ldraw_root.is_dir() else None
            if pts is not None and len(pts) > 0:
                r_meas = float(max(abs(pts[:, 0]).max(), abs(pts[:, 1]).max()))
                hw_meas = float(abs(pts[:, 2]).max())
                radius_ldu = round(r_meas, 2)
                half_w_ldu = round(hw_meas, 2)
            self.wheels.append(
                WheelAssemblySpec(
                    name=name,
                    tire_id=tire_id,
                    tire_name=tire_name,
                    rim_id=rim_id,
                    rim_name=rim_name,
                    radius_ldu=radius_ldu,
                    half_width_ldu=half_w_ldu,
                )
            )
        self.wheels.sort(key=lambda w: w.radius_ldu)

    def load_extra_part(self, part_id: str) -> Optional[LDrawPartEntry]:
        """Index a stud-up part straight from its .dat geometry (cached, NOT added to `self.parts`).

        Footprint (studs), height (plates) and per-cell occupancy come from the triangles; parts that
        are not stud-up, not on the stud/plate grid, or have sideways studs/clips are rejected (None).
        """
        cache = self.__dict__.setdefault("_extra_parts", {})
        if part_id in cache:
            return cache[part_id]
        entry = None
        if self.ldraw_root.is_dir():
            try:
                tris = parse_ldraw_part_triangles(f"{part_id}.dat", self.ldraw_root)
                entry = _entry_from_geometry(part_id, tris)
            except Exception:
                entry = None
        cache[part_id] = entry
        return entry

    def get_by_category(self, *categories: str) -> List[LDrawPartEntry]:
        cat_set = set(categories)
        items = [p for p in self.parts.values() if p.category in cat_set]
        return sorted(
            items,
            key=lambda p: (
                p.span_stud_plate[0] * p.span_stud_plate[1] * p.span_stud_plate[2],
                p.part_id,
            ),
            reverse=True,
        )

    def find_best_wheel(self, target_radius_ldu: float) -> WheelAssemblySpec:
        """Select the verified Tire + Rim assembly closest in outer radius."""
        return min(self.wheels, key=lambda w: abs(w.radius_ldu - target_radius_ldu))


_CACHED_CATALOG: Optional[LDrawCatalog] = None


def get_default_catalog() -> LDrawCatalog:
    """Return a cached singleton LDrawCatalog indexed from frontend/public/ldraw."""
    global _CACHED_CATALOG
    if _CACHED_CATALOG is None:
        _CACHED_CATALOG = LDrawCatalog()
    return _CACHED_CATALOG
