"""Voxelizer for converting colored 3D meshes (.glb / .obj) into LEGO plate-scaled voxel grids."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, binary_fill_holes, convolve, generate_binary_structure, label
from scipy.spatial import cKDTree
import trimesh
from trimesh.visual.color import uv_to_color


# ~34 most common opaque LEGO colors using LDraw Color IDs (matching SHARED_CONTRACT.md)
# and official LDraw ldconfig.ldr sRGB values alongside BrickLink names/IDs.
LEGO_PALETTE: List[Dict[str, object]] = [
    {"color_id": 0, "bricklink_id": 11, "name": "Black", "rgb": (5, 19, 29)},
    {"color_id": 15, "bricklink_id": 1, "name": "White", "rgb": (255, 255, 255)},
    {"color_id": 71, "bricklink_id": 86, "name": "Light Bluish Gray", "rgb": (160, 165, 169)},
    {"color_id": 72, "bricklink_id": 85, "name": "Dark Bluish Gray", "rgb": (108, 110, 104)},
    {"color_id": 4, "bricklink_id": 5, "name": "Red", "rgb": (201, 26, 9)},
    {"color_id": 320, "bricklink_id": 59, "name": "Dark Red", "rgb": (114, 14, 15)},
    {"color_id": 1, "bricklink_id": 7, "name": "Blue", "rgb": (0, 85, 191)},
    {"color_id": 272, "bricklink_id": 63, "name": "Dark Blue", "rgb": (10, 52, 99)},
    {"color_id": 73, "bricklink_id": 42, "name": "Medium Blue", "rgb": (90, 147, 219)},
    {"color_id": 212, "bricklink_id": 105, "name": "Bright Light Blue", "rgb": (159, 195, 233)},
    {"color_id": 321, "bricklink_id": 153, "name": "Dark Azure", "rgb": (7, 139, 201)},
    {"color_id": 322, "bricklink_id": 156, "name": "Medium Azure", "rgb": (54, 174, 191)},
    {"color_id": 3, "bricklink_id": 39, "name": "Dark Turquoise", "rgb": (0, 143, 155)},
    {"color_id": 2, "bricklink_id": 6, "name": "Green", "rgb": (35, 120, 65)},
    {"color_id": 288, "bricklink_id": 80, "name": "Dark Green", "rgb": (24, 70, 50)},
    {"color_id": 10, "bricklink_id": 36, "name": "Bright Green", "rgb": (75, 159, 74)},
    {"color_id": 27, "bricklink_id": 34, "name": "Lime", "rgb": (187, 233, 11)},
    {"color_id": 378, "bricklink_id": 48, "name": "Sand Green", "rgb": (160, 188, 172)},
    {"color_id": 326, "bricklink_id": 155, "name": "Olive Green", "rgb": (155, 154, 90)},
    {"color_id": 14, "bricklink_id": 3, "name": "Yellow", "rgb": (242, 205, 55)},
    {"color_id": 226, "bricklink_id": 103, "name": "Bright Light Yellow", "rgb": (255, 240, 58)},
    {"color_id": 191, "bricklink_id": 110, "name": "Bright Light Orange", "rgb": (248, 187, 61)},
    {"color_id": 25, "bricklink_id": 4, "name": "Orange", "rgb": (254, 138, 24)},
    {"color_id": 484, "bricklink_id": 68, "name": "Dark Orange", "rgb": (169, 85, 0)},
    {"color_id": 19, "bricklink_id": 2, "name": "Tan", "rgb": (228, 205, 158)},
    {"color_id": 28, "bricklink_id": 69, "name": "Dark Tan", "rgb": (149, 138, 115)},
    {"color_id": 70, "bricklink_id": 88, "name": "Reddish Brown", "rgb": (88, 42, 18)},
    {"color_id": 308, "bricklink_id": 120, "name": "Dark Brown", "rgb": (53, 33, 0)},
    {"color_id": 84, "bricklink_id": 150, "name": "Medium Nougat", "rgb": (170, 125, 85)},
    {"color_id": 78, "bricklink_id": 90, "name": "Light Nougat", "rgb": (246, 215, 179)},
    {"color_id": 85, "bricklink_id": 89, "name": "Dark Purple", "rgb": (63, 54, 145)},
    {"color_id": 26, "bricklink_id": 71, "name": "Magenta", "rgb": (146, 57, 120)},
    {"color_id": 222, "bricklink_id": 104, "name": "Bright Pink", "rgb": (228, 173, 200)},
    {"color_id": 379, "bricklink_id": 55, "name": "Sand Blue", "rgb": (96, 116, 161)},
]

LEGO_COLOR_NAMES: Dict[int, str] = {
    int(entry["color_id"]): str(entry["name"]) for entry in LEGO_PALETTE
}


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert an (N, 3) array of sRGB [0..255] values to CIE L*a*b* (D65/2 deg)."""
    srgb = np.asarray(rgb, dtype=np.float64)
    if srgb.ndim == 1:
        srgb = srgb[np.newaxis, :]
    srgb = np.clip(srgb / 255.0, 0.0, 1.0)

    # Inverse sRGB companding
    linear = np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        ((srgb + 0.055) / 1.055) ** 2.4,
    )

    # sRGB (D65) -> CIE XYZ
    xyz_matrix = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float64,
    )
    xyz = linear @ xyz_matrix.T

    # Normalize by D65 reference white
    d65_white = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    xyz_norm = xyz / d65_white

    epsilon = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f_xyz = np.where(
        xyz_norm > epsilon,
        np.cbrt(xyz_norm),
        (kappa * xyz_norm + 16.0) / 116.0,
    )

    L = 116.0 * f_xyz[:, 1] - 16.0
    a = 500.0 * (f_xyz[:, 0] - f_xyz[:, 1])
    b = 200.0 * (f_xyz[:, 1] - f_xyz[:, 2])
    return np.column_stack([L, a, b])


def ciede2000_distance(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """
    Compute pairwise CIEDE2000 Delta E between lab1 (N, 3) and lab2 (M, 3).
    Returns an (N, M) matrix of perceptual color distances.
    """
    lab1 = np.asarray(lab1, dtype=np.float64)
    lab2 = np.asarray(lab2, dtype=np.float64)
    L1, a1, b1 = lab1[:, 0:1], lab1[:, 1:2], lab1[:, 2:3]
    L2, a2, b2 = lab2[:, 0][np.newaxis, :], lab2[:, 1][np.newaxis, :], lab2[:, 2][np.newaxis, :]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))

    a1_prime = (1.0 + G) * a1
    a2_prime = (1.0 + G) * a2
    C1_prime = np.hypot(a1_prime, b1)
    C2_prime = np.hypot(a2_prime, b2)

    h1_prime = np.degrees(np.arctan2(b1, a1_prime)) % 360.0
    h2_prime = np.degrees(np.arctan2(b2, a2_prime)) % 360.0
    # Zero chroma implies zero hue angle by convention
    h1_prime = np.where(C1_prime == 0.0, 0.0, h1_prime)
    h2_prime = np.where(C2_prime == 0.0, 0.0, h2_prime)

    dL_prime = L2 - L1
    dC_prime = C2_prime - C1_prime

    C_prod = C1_prime * C2_prime
    dh_diff = h2_prime - h1_prime
    dh_prime = np.where(
        C_prod == 0.0,
        0.0,
        np.where(
            np.abs(dh_diff) <= 180.0,
            dh_diff,
            np.where(dh_diff > 180.0, dh_diff - 360.0, dh_diff + 360.0),
        ),
    )
    dH_prime = 2.0 * np.sqrt(C_prod) * np.sin(np.radians(dh_prime / 2.0))

    L_bar_prime = 0.5 * (L1 + L2)
    C_bar_prime = 0.5 * (C1_prime + C2_prime)

    h_sum = h1_prime + h2_prime
    h_bar_prime = np.where(
        C_prod == 0.0,
        h_sum,
        np.where(
            np.abs(dh_diff) <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_prime - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_prime))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_prime + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_prime - 63.0))
    )

    d_theta = 30.0 * np.exp(-(((h_bar_prime - 275.0) / 25.0) ** 2))
    C_bar_prime7 = C_bar_prime ** 7
    R_C = 2.0 * np.sqrt(C_bar_prime7 / (C_bar_prime7 + 25.0 ** 7))

    L_offset2 = (L_bar_prime - 50.0) ** 2
    S_L = 1.0 + (0.015 * L_offset2) / np.sqrt(20.0 + L_offset2)
    S_C = 1.0 + 0.045 * C_bar_prime
    S_H = 1.0 + 0.015 * C_bar_prime * T
    R_T = -np.sin(np.radians(2.0 * d_theta)) * R_C

    term_L = dL_prime / S_L
    term_C = dC_prime / S_C
    term_H = dH_prime / S_H

    return np.sqrt(
        np.maximum(
            0.0,
            term_L ** 2 + term_C ** 2 + term_H ** 2 + R_T * term_C * term_H,
        )
    )


_PALETTE_IDS = np.array([int(c["color_id"]) for c in LEGO_PALETTE], dtype=np.int32)
_PALETTE_RGB = np.array([c["rgb"] for c in LEGO_PALETTE], dtype=np.float64)
_PALETTE_LAB = rgb_to_lab(_PALETTE_RGB)
_PALETTE_ID_TO_LAB: Dict[int, np.ndarray] = {
    int(cid): _PALETTE_LAB[idx] for idx, cid in enumerate(_PALETTE_IDS)
}


def map_rgb_to_lego_color(rgb_array: np.ndarray) -> np.ndarray:
    """
    Map an (N, 3) array of RGB [0..255] values to nearest LEGO LDraw color IDs
    using CIELAB CIEDE2000 Delta E.
    """
    rgb_arr = np.asarray(rgb_array, dtype=np.float64)
    if rgb_arr.size == 0:
        return np.empty((0,), dtype=np.int32)
    if rgb_arr.ndim == 1:
        rgb_arr = rgb_arr[np.newaxis, :]
    lab = rgb_to_lab(rgb_arr[:, :3])
    delta_e = ciede2000_distance(lab, _PALETTE_LAB)
    nearest_idx = np.argmin(delta_e, axis=1)
    return _PALETTE_IDS[nearest_idx]


@dataclass
class VoxelizationResult:
    """Container holding the LEGO plate-grid and metadata."""

    grid: np.ndarray  # Shape (nx, ny_plates, nz), int32, -1 = empty, >=0 = LDraw color_id
    stud_size: float
    plate_height: float


def _load_meshes(file_path: str) -> List[trimesh.Trimesh]:
    """Load a .glb/.gltf/.obj file into a list of non-empty Trimesh objects in world coords."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Mesh file not found: {file_path}")

    loaded = trimesh.load(str(path), force=None, process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [
            m for m in loaded.dump(concatenate=False)
            if isinstance(m, trimesh.Trimesh) and len(m.faces) > 0 and len(m.vertices) > 0
        ]
    elif isinstance(loaded, trimesh.Trimesh):
        meshes = [loaded] if len(loaded.faces) > 0 and len(loaded.vertices) > 0 else []
    else:
        raise ValueError(f"Unsupported loaded mesh type: {type(loaded).__name__}")

    if not meshes:
        raise ValueError(f"Mesh file contains no valid triangle geometry: {file_path}")
    return meshes


def _extract_material_tint_rgba(material: object) -> Optional[np.ndarray]:
    """Extract explicit multiplicative tint factor (baseColorFactor) in [0..1] if present."""
    if material is None:
        return None
    val = getattr(material, "baseColorFactor", None)
    if val is None:
        return None
    arr = np.asarray(val, dtype=np.float64).ravel()
    if arr.size < 3:
        return None
    if arr.max() > 1.0:
        arr = arr / 255.0
    return np.append(arr, 1.0) if arr.size == 3 else arr[:4]


def _extract_material_base_rgba(material: object) -> Optional[np.ndarray]:
    """Extract normalized float [0..1] fallback base color from a trimesh material."""
    if material is None:
        return None
    for attr in ("baseColorFactor", "diffuse", "main_color"):
        val = getattr(material, attr, None)
        if val is not None:
            arr = np.asarray(val, dtype=np.float64).ravel()
            if arr.size >= 3:
                if arr.max() > 1.0:
                    arr = arr / 255.0
                if arr.size == 3:
                    return np.append(arr, 1.0)
                return arr[:4]
    return None


def _extract_texture_image(visual: object) -> Optional[Image.Image]:
    """Retrieve PIL Image from TextureVisuals or its attached material."""
    img = getattr(visual, "image", None)
    if isinstance(img, Image.Image):
        return img
    material = getattr(visual, "material", None)
    if material is not None:
        for attr in ("image", "baseColorTexture"):
            tex = getattr(material, attr, None)
            if isinstance(tex, Image.Image):
                return tex
    return None


def _sample_mesh_surface_colors(
    mesh: trimesh.Trimesh,
    num_samples: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sample surface points and exact RGB [0..255] colors from a single Trimesh,
    handling TextureVisuals (UV + texture), vertex colors, face colors, and material colors.
    """
    face_areas = mesh.area_faces
    total_area = float(face_areas.sum())
    if total_area <= 0.0:
        pts = np.asarray(mesh.vertices, dtype=np.float64)
        return pts, np.full((len(pts), 3), 200.0, dtype=np.float64)

    # Random area-weighted surface samples + face centroids for full coverage
    probs = face_areas / total_area
    sampled_faces = rng.choice(len(mesh.faces), size=num_samples, p=probs)
    r1 = np.sqrt(rng.random(num_samples))
    r2 = rng.random(num_samples)
    bary_rand = np.column_stack([1.0 - r1, r1 * (1.0 - r2), r1 * r2])

    all_faces = np.concatenate([sampled_faces, np.arange(len(mesh.faces), dtype=np.int64)])
    centroid_bary = np.full((len(mesh.faces), 3), 1.0 / 3.0, dtype=np.float64)
    all_bary = np.vstack([bary_rand, centroid_bary])

    tri_verts = mesh.vertices[mesh.faces[all_faces]]  # (M, 3, 3)
    points = np.einsum("ij,ijk->ik", all_bary, tri_verts)

    visual = getattr(mesh, "visual", None)
    default_rgb = np.full((len(points), 3), 200.0, dtype=np.float64)

    if visual is None:
        return points, default_rgb

    kind = getattr(visual, "kind", None)

    if kind == "texture":
        uv = getattr(visual, "uv", None)
        tex_img = _extract_texture_image(visual)
        tint_factor = _extract_material_tint_rgba(getattr(visual, "material", None))
        base_factor = _extract_material_base_rgba(getattr(visual, "material", None))
        if tex_img is not None and uv is not None and len(uv) == len(mesh.vertices):
            tri_uvs = uv[mesh.faces[all_faces]]
            sample_uv = np.einsum("ij,ijk->ik", all_bary, tri_uvs)
            rgba = uv_to_color(sample_uv, tex_img).astype(np.float64)
            rgb = rgba[:, :3]
            if tint_factor is not None:
                rgb = np.clip(rgb * tint_factor[:3], 0.0, 255.0)
            return points, rgb
        if base_factor is not None:
            rgb = np.tile(np.clip(base_factor[:3] * 255.0, 0.0, 255.0), (len(points), 1))
            return points, rgb

    if kind == "vertex":
        vcolors = getattr(visual, "vertex_colors", None)
        if vcolors is not None and len(vcolors) == len(mesh.vertices):
            tri_colors = np.asarray(vcolors, dtype=np.float64)[mesh.faces[all_faces], :3]
            if tri_colors.max() <= 1.0:
                tri_colors = tri_colors * 255.0
            rgb = np.einsum("ij,ijk->ik", all_bary, tri_colors)
            return points, np.clip(rgb, 0.0, 255.0)

    if kind == "face":
        fcolors = getattr(visual, "face_colors", None)
        if fcolors is not None and len(fcolors) == len(mesh.faces):
            rgb = np.asarray(fcolors, dtype=np.float64)[all_faces, :3]
            if rgb.max() <= 1.0:
                rgb = rgb * 255.0
            return points, np.clip(rgb, 0.0, 255.0)

    # Fallback: try visual.to_color() or material color
    base_factor = _extract_material_base_rgba(getattr(visual, "material", None))
    if base_factor is not None:
        return points, np.tile(np.clip(base_factor[:3] * 255.0, 0.0, 255.0), (len(points), 1))

    return points, default_rgb


DEFAULT_CORE_COLOR_ID = 71  # Light Bluish Gray
DEFAULT_MIN_COLOR_SHARE = 0.03
DEFAULT_MAX_SURFACE_COLORS = 8


def _is_dark_shade_of_dominant(
    p_lab: np.ndarray,
    p_chroma: float,
    p_hue: float,
    p_share: float,
    lab: np.ndarray,
    chroma: float,
    hue: float,
    share: float,
) -> bool:
    """True when a small, much darker and duller color is likely shadow on a dominant body color.

    Example: Green 2 (L 44, C 45) drifting out of shadowed Lime 27 (L 86, C 92). Their CIEDE2000 delta
    is large because of the lightness gap, so the check uses hue/lightness/chroma/share instead.
    A genuine accent has a different hue family or a large share, so it is kept.
    """
    dh = abs((hue - p_hue + 180.0) % 360.0 - 180.0)
    return (
        p_share >= 0.50
        and share <= 0.15
        and dh <= 50.0  # Lime 27 (h 115) -> Green 2 (h 149) -> Dark Green 288 (h 161)
        and float(lab[0]) <= float(p_lab[0]) - 30.0
        and chroma <= 0.60 * p_chroma
    )


def _consolidate_shading_variants(
    color_grid: np.ndarray,
    shell_mask: np.ndarray,
    counts_by_color: Dict[int, int],
) -> None:
    """Merge shaded/desaturated variants into dominant vivid LEGO plastic colors in-place.

    Eliminates TripoSR shadow drift (e.g. Yellow 14 fragmenting into 191/84/326/308) while
    preserving distinct vivid LEGO hues (e.g. Yellow 14 vs Orange 25 or Red 4 vs Blue 1).
    """
    ordered = sorted(counts_by_color.items(), key=lambda kv: -kv[1])
    total = float(sum(cnt for _, cnt in ordered))
    if total <= 0.0 or len(ordered) <= 1:
        return

    # Running counts: voxels merged into a primary raise that primary's share in later checks.
    # Only Lime-family primaries (hue 100..140, Yellow 14 is 91) use them: a Lime body is split over several shaded
    # variants (27/326/...), so its raw share understates the body. Other hues keep the raw share.
    effective_counts: Dict[int, int] = dict(counts_by_color)

    def _primary_share(pid: int, p_hue: float) -> float:
        counts = effective_counts if 100.0 <= p_hue <= 140.0 else counts_by_color
        return counts.get(pid, 0) / total

    primaries: List[Tuple[int, np.ndarray, float, float]] = []
    for cid, cnt in ordered:
        lab = _PALETTE_ID_TO_LAB.get(cid)
        if lab is None:
            continue
        chroma = float(np.hypot(lab[1], lab[2]))
        if (cnt / total) >= 0.04 and chroma >= 40.0 and float(lab[0]) >= 35.0:
            hue = float(np.degrees(np.arctan2(lab[2], lab[1])) % 360.0)
            # If this vivid color is a near-duplicate tint (dE < 11.5) of a larger primary, merge into it
            merged_into = None
            for pid, p_lab, _, p_hue in primaries:
                de = float(ciede2000_distance(p_lab[np.newaxis, :], lab[np.newaxis, :]).item())
                dh = abs((hue - p_hue + 180.0) % 360.0 - 180.0)
                if de < 11.5 and dh <= 18.0:
                    merged_into = pid
                    break
                if _is_dark_shade_of_dominant(
                    p_lab,
                    float(np.hypot(p_lab[1], p_lab[2])),
                    p_hue,
                    _primary_share(pid, p_hue),
                    lab,
                    chroma,
                    hue,
                    cnt / total,
                ):
                    merged_into = pid
                    break
            if merged_into is not None:
                color_grid[shell_mask & (color_grid == cid)] = merged_into
                effective_counts[merged_into] = effective_counts.get(merged_into, 0) + cnt
            else:
                primaries.append((cid, lab, chroma, hue))

    if not primaries:
        return

    for cid, cnt in ordered:
        if any(pid == cid for pid, _, _, _ in primaries):
            continue
        lab = _PALETTE_ID_TO_LAB.get(cid)
        if lab is None:
            continue
        chroma = float(np.hypot(lab[1], lab[2]))
        if chroma < 14.0:
            # Never merge neutral grays/blacks/whites (e.g. Dark Bluish Gray 72) into chromatic colors
            continue
        hue = float(np.degrees(np.arctan2(lab[2], lab[1])) % 360.0)
        best_target: Optional[int] = None
        best_de = 1e9
        for pid, p_lab, p_chroma, p_hue in primaries:
            if counts_by_color.get(pid, 0) < cnt:
                continue
            de = float(ciede2000_distance(p_lab[np.newaxis, :], lab[np.newaxis, :]).item())
            dh = abs((hue - p_hue + 180.0) % 360.0 - 180.0)
            p_share = _primary_share(pid, p_hue)
            is_near_tint = de < 11.5 and dh <= 18.0
            is_shaded_tint = dh <= 25.0 and chroma < 0.62 * p_chroma and float(lab[0]) < float(p_lab[0])
            is_deep_shaded_tint = (
                p_share >= 0.30
                and dh <= 32.0
                and float(lab[0]) <= float(p_lab[0]) - 22.0
                and chroma <= p_chroma
            )
            is_dominant_shadow = _is_dark_shade_of_dominant(
                p_lab, p_chroma, p_hue, p_share, lab, chroma, hue, cnt / total
            )
            if (is_near_tint or is_shaded_tint or is_deep_shaded_tint or is_dominant_shadow) and de < best_de:
                best_de = de
                best_target = pid
        if best_target is not None:
            color_grid[shell_mask & (color_grid == cid)] = best_target
            effective_counts[best_target] = effective_counts.get(best_target, 0) + cnt


def _despike_and_clean_occupied(occupied: np.ndarray) -> np.ndarray:
    """Clean 1-voxel mesh jitter pits/spikes and sparse dangling floor tabs on filled solids."""
    nx, ny, nz = occupied.shape
    if nx < 3 or ny < 3 or nz < 3:
        return occupied

    occ = occupied.copy()
    # 1. Trim sparse dangling bottom floor tabs (e.g. <25% area of a broad floor >=36 voxels right above)
    for iy in (0, 1):
        if iy + 1 < ny:
            above_cnt = int(occ[:, iy + 1, :].sum())
            cur_cnt = int(occ[:, iy, :].sum())
            if above_cnt >= 36 and 0 < cur_cnt < 0.25 * above_cnt:
                occ[:, iy, :] = False

    # 2. Fill isolated 1-voxel 3D pinholes surrounded by >=5 occupied 6-neighbors
    k6 = np.zeros((3, 3, 3), dtype=np.int32)
    k6[1, 1, 0] = k6[1, 1, 2] = k6[1, 0, 1] = k6[1, 2, 1] = k6[0, 1, 1] = k6[2, 1, 1] = 1
    n6 = convolve(occ.astype(np.int32), k6, mode="constant", cval=0)
    occ |= (~occ) & (n6 >= 5)

    # 3. Planar top-surface pit-fill & isolated 1x1 / 1x2 spike removal on broad platforms (>=16 voxels below)
    k4 = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.int32)
    k5 = np.ones((5, 5), dtype=np.int32)
    for iy in range(1, ny):
        below = occ[:, iy - 1, :]
        if int(below.sum()) < 16:
            continue
        cur = occ[:, iy, :]
        n4 = convolve(cur.astype(np.int32), k4, mode="constant", cval=0)
        # Fill 1x1 pits surrounded by >=3 occupied planar neighbors
        cur = cur | ((~cur) & below & (n4 >= 3))
        # Trim isolated 1x1 studs and isolated 1x2/2x1 1-plate bumps on broad flat upper surfaces
        empty_above = np.ones((nx, nz), dtype=bool) if iy + 1 == ny else ~occ[:, iy + 1, :]
        n4_after = convolve(cur.astype(np.int32), k4, mode="constant", cval=0)
        below_n25 = convolve(below.astype(np.int32), k5, mode="constant", cval=0)
        cand = cur & below & empty_above & (below_n25 >= 12) & (n4_after <= 1)
        cand_n4 = convolve(cand.astype(np.int32), k4, mode="constant", cval=0)
        isolated_bump = (cur & below & empty_above & (n4_after == 0)) | (cand & (cand_n4 == 1))
        cur = cur & ~isolated_bump
        occ[:, iy, :] = cur

    return occ


def _prune_and_smooth_surface_colors(
    color_grid: np.ndarray,
    shell_mask: np.ndarray,
    min_color_share: float = DEFAULT_MIN_COLOR_SHARE,
    max_surface_colors: Optional[int] = DEFAULT_MAX_SURFACE_COLORS,
    smooth_passes: int = 2,
) -> None:
    """
    Clean shading noise on surface shell voxels in-place:
      1. Merge desaturated/near-hue lighting variants into dominant vivid plastic colors.
      2. Prune minority colors below `min_color_share` (and beyond `max_surface_colors`),
         remapping them to the perceptually nearest kept color via CIEDE2000.
      3. Apply 3D 26-neighbor majority smoothing over `shell_mask` to remove isolated
         1-voxel color speckles so bricks merge into larger runs.
    """
    if not np.any(shell_mask):
        return

    shell_vals = color_grid[shell_mask]
    uniq, counts = np.unique(shell_vals, return_counts=True)
    if len(uniq) > 1:
        _consolidate_shading_variants(
            color_grid,
            shell_mask,
            {int(c): int(cnt) for c, cnt in zip(uniq, counts)},
        )
        shell_vals = color_grid[shell_mask]
        uniq, counts = np.unique(shell_vals, return_counts=True)

    if len(uniq) > 1 and (min_color_share > 0.0 or max_surface_colors is not None):
        order = np.argsort(-counts)
        uniq_sorted = uniq[order]
        counts_sorted = counts[order]
        total = float(len(shell_vals))

        kept = [
            int(c)
            for c, cnt in zip(uniq_sorted, counts_sorted)
            if (cnt / total) >= min_color_share
        ]
        if max_surface_colors is not None and max_surface_colors > 0:
            kept = kept[:max_surface_colors]
        if not kept:
            kept = [int(uniq_sorted[0])]

        # Protect compact high-contrast accent clusters (e.g. Red taillights, White helmet, Silver exhaust)
        # even if below `min_color_share`, provided share >= 0.4%, cluster >= 3 voxels, and dE >= 32.
        protected_accent_mask = np.zeros_like(shell_mask, dtype=bool)
        struct_26 = generate_binary_structure(3, 3)
        kept_labs_base = np.array([_PALETTE_ID_TO_LAB[c] for c in kept if c in _PALETTE_ID_TO_LAB], dtype=np.float64)
        for raw_c, cnt in zip(uniq_sorted, counts_sorted):
            cid = int(raw_c)
            if cid in kept or cid not in _PALETTE_ID_TO_LAB or len(kept_labs_base) == 0:
                continue
            if (float(cnt) / total) < 0.004:
                continue
            min_de = float(
                np.min(ciede2000_distance(_PALETTE_ID_TO_LAB[cid][np.newaxis, :], kept_labs_base)[0])
            )
            if min_de < 32.0:
                continue
            lbl, num_comp = label(shell_mask & (color_grid == cid), structure=struct_26)
            accent_kept = False
            for comp_id in range(1, num_comp + 1):
                comp_mask = lbl == comp_id
                if int(comp_mask.sum()) >= 3:
                    protected_accent_mask |= comp_mask
                    accent_kept = True
            if accent_kept and (max_surface_colors is None or len(kept) < max_surface_colors):
                kept.append(cid)

        kept_set = set(kept)
        if len(kept_set) < len(uniq_sorted):
            kept_labs = np.array([_PALETTE_ID_TO_LAB[c] for c in kept], dtype=np.float64)
            for raw_c in uniq_sorted:
                cid = int(raw_c)
                if cid in kept_set or cid not in _PALETTE_ID_TO_LAB:
                    continue
                dists = ciede2000_distance(_PALETTE_ID_TO_LAB[cid][np.newaxis, :], kept_labs)[0]
                target_cid = kept[int(np.argmin(dists))]
                color_grid[shell_mask & (color_grid == cid)] = target_cid
    else:
        protected_accent_mask = np.zeros_like(shell_mask, dtype=bool)

    if smooth_passes <= 0:
        return

    nx, ny, nz = color_grid.shape
    shell_coords = np.argwhere(shell_mask & ~protected_accent_mask)
    for _ in range(smooth_passes):
        updated = color_grid.copy()
        changed = False
        for x, y, z in shell_coords:
            x0, x1 = max(0, int(x) - 1), min(nx, int(x) + 2)
            y0, y1 = max(0, int(y) - 1), min(ny, int(y) + 2)
            z0, z1 = max(0, int(z) - 1), min(nz, int(z) + 2)
            patch_vals = color_grid[x0:x1, y0:y1, z0:z1][shell_mask[x0:x1, y0:y1, z0:z1]]
            if patch_vals.size < 4:
                continue
            cur_color = int(color_grid[x, y, z])
            u_colors, u_counts = np.unique(patch_vals, return_counts=True)
            best_idx = int(np.argmax(u_counts))
            best_color = int(u_colors[best_idx])
            best_cnt = int(u_counts[best_idx])
            cur_cnt = int(u_counts[u_colors == cur_color][0])
            if best_color != cur_color and (cur_cnt - 1) <= 3 and best_cnt >= cur_cnt + 3:
                updated[x, y, z] = best_color
                changed = True
        color_grid[:, :, :] = updated
        if not changed:
            break


def _harmonize_brick_bands(
    color_grid: np.ndarray,
    shell_mask: Optional[np.ndarray] = None,
) -> None:
    """Snap 2-of-3 vertical majority color within aligned 3-plate brick bands in-place.

    Eliminates single-plate color flicker inside 3-plate vertical columns so the
    greedy mesher emits full Bricks (e.g. 1x2, 1x4, 2x4) instead of 3 stacked Plates.
    """
    ny = color_grid.shape[1]
    for iy in range(0, ny - 2, 3):
        band = color_grid[:, iy : iy + 3, :]
        valid_band = np.all(band >= 0, axis=1)
        if shell_mask is not None:
            valid_band = valid_band & np.all(shell_mask[:, iy : iy + 3, :], axis=1)
        xs, zs = np.where(valid_band)
        for x, z in zip(xs, zs):
            c0 = int(band[x, 0, z])
            c1 = int(band[x, 1, z])
            c2 = int(band[x, 2, z])
            if c0 == c1 == c2:
                continue
            if c0 == c1 or c0 == c2:
                color_grid[x, iy : iy + 3, z] = c0
            elif c1 == c2:
                color_grid[x, iy : iy + 3, z] = c1


def _symmetrize_bilateral_grid(
    color_grid: np.ndarray,
    occupied: np.ndarray,
    min_shape_iou: float = 0.72,
    min_color_agreement: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray]:
    """Mirror the cleaner/fuller half across the lateral axis when geometry & colors are bilateral.

    Leaves intentionally asymmetrical shapes (`shape_iou < 0.72`) and multi-color split
    shapes (`color_agree < 0.45`, e.g., left/right color test benchmarks) untouched.
    """
    nx, _, nz = color_grid.shape
    side_axis = 0 if nz >= nx else 2
    side_len = nx if side_axis == 0 else nz
    if side_len < 4:
        return color_grid, occupied

    occ_flip = np.flip(occupied, axis=side_axis)
    union = int(np.logical_or(occupied, occ_flip).sum())
    if union == 0:
        return color_grid, occupied
    shape_iou = float(np.logical_and(occupied, occ_flip).sum()) / float(union)
    if shape_iou < min_shape_iou:
        return color_grid, occupied

    col_flip = np.flip(color_grid, axis=side_axis)
    both = occupied & occ_flip & (color_grid >= 0) & (col_flip >= 0)
    if not np.any(both):
        return color_grid, occupied
    color_agree = float((color_grid[both] == col_flip[both]).mean())
    if color_agree < min_color_agreement:
        return color_grid, occupied

    # Compare the two halves strictly across the lateral axis and copy the fuller/cleaner half
    mid = side_len // 2
    slicer_lo: List[slice] = [slice(None), slice(None), slice(None)]
    slicer_hi: List[slice] = [slice(None), slice(None), slice(None)]
    slicer_lo[side_axis] = slice(0, mid)
    slicer_hi[side_axis] = slice(side_len - mid, side_len)

    occ_lo = occupied[tuple(slicer_lo)]
    occ_hi = occupied[tuple(slicer_hi)]
    # Score fuller volume + brighter non-neutral surface colors
    grid_lo = color_grid[tuple(slicer_lo)]
    grid_hi = color_grid[tuple(slicer_hi)]
    bright_lo = int((grid_lo == 14).sum() + (grid_lo == 191).sum() + (grid_lo == 15).sum())
    bright_hi = int((grid_hi == 14).sum() + (grid_hi == 191).sum() + (grid_hi == 15).sum())
    score_lo = int(occ_lo.sum()) + 0.25 * bright_lo
    score_hi = int(occ_hi.sum()) + 0.25 * bright_hi

    new_occ = occupied.copy()
    new_grid = color_grid.copy()
    if score_lo >= score_hi:
        new_occ[tuple(slicer_hi)] = np.flip(occ_lo, axis=side_axis)
        new_grid[tuple(slicer_hi)] = np.flip(grid_lo, axis=side_axis)
    else:
        new_occ[tuple(slicer_lo)] = np.flip(occ_hi, axis=side_axis)
        new_grid[tuple(slicer_lo)] = np.flip(grid_hi, axis=side_axis)
    return new_grid, new_occ


# --- Width snapping for elongated vehicle-like meshes ---------------------------------
# Image-to-3D models often bloat cars sideways. When the mesh is elongated along Z
# (long/short horizontal ratio >= WIDTH_SNAP_MIN_ASPECT) and low (height/long <=
# WIDTH_SNAP_MAX_HEIGHT_RATIO) the X extent is shrunk about its center to a target width:
# 8 studs if the length is >= 20 studs, else 6. Only shrinks; never widens.
# Overrides: target_width_studs argument, env BRICK_TARGET_WIDTH_STUDS; kill switch
# env BRICK_DISABLE_WIDTH_SNAP=1.
WIDTH_SNAP_MIN_ASPECT = 1.6
WIDTH_SNAP_MAX_HEIGHT_RATIO = 0.6
WIDTH_SNAP_LONG_LENGTH_STUDS = 20


def _width_snap_target_studs(
    ex: float, ey: float, ez: float, resolution: int, target_width_studs: Optional[int]
) -> Optional[int]:
    """Return the target width in studs, or None when no snapping should happen."""
    if os.environ.get("BRICK_DISABLE_WIDTH_SNAP", "").strip().lower() in {"1", "true", "yes", "on"}:
        return None
    if ex <= 1e-9 or ez <= 1e-9 or ez < ex * WIDTH_SNAP_MIN_ASPECT:
        return None
    if ey > ez * WIDTH_SNAP_MAX_HEIGHT_RATIO:
        return None
    target = target_width_studs
    if target is None:
        env = os.environ.get("BRICK_TARGET_WIDTH_STUDS", "").strip()
        if env:
            try:
                target = int(env)
            except ValueError:
                target = None
    if target is not None and (isinstance(target, bool) or int(target) < 1):
        target = None
    if target is None:
        target = 8 if resolution >= WIDTH_SNAP_LONG_LENGTH_STUDS else 6
    return int(target)


def _apply_width_snap(
    meshes: List[trimesh.Trimesh], resolution: int, target_width_studs: Optional[int]
) -> None:
    """Shrink meshes along X about the bounding-box center (in place) if snapping applies."""
    mn = np.min([m.bounds[0] for m in meshes], axis=0)
    mx = np.max([m.bounds[1] for m in meshes], axis=0)
    ex, ey, ez = (float(v) for v in (mx - mn))
    target = _width_snap_target_studs(ex, ey, ez, resolution, target_width_studs)
    if target is None:
        return
    stud = ez / float(resolution)  # Z is the long axis, so it spans `resolution` studs
    target_ex = target * stud
    if ex <= target_ex:
        return
    factor = target_ex / ex
    cx = float((mn[0] + mx[0]) / 2.0)
    T = np.eye(4)
    T[0, 0] = factor
    T[0, 3] = cx * (1.0 - factor)
    for m in meshes:
        m.apply_transform(T)


def voxelize_mesh(
    mesh_path: str,
    resolution: int = 24,
    fill_interior: bool = True,
    unify_core_color: bool = True,
    core_color_id: Optional[int] = DEFAULT_CORE_COLOR_ID,
    smooth_surface_colors: bool = True,
    min_color_share: float = DEFAULT_MIN_COLOR_SHARE,
    max_surface_colors: Optional[int] = DEFAULT_MAX_SURFACE_COLORS,
    hollow_interior: bool = True,
    harmonize_brick_bands: bool = True,
    symmetrize_bilateral: bool = True,
    target_width_studs: Optional[int] = None,
) -> VoxelizationResult:
    """
    Load a .glb or .obj mesh, voxelize it using LEGO anisotropic proportions
    (X : Y : Z = 20 : 8 : 20, i.e., plate height = 0.4 * stud width), and
    quantize each occupied voxel's RGB color to the nearest LEGO LDraw color ID
    via CIELAB Delta E (CIEDE2000).

    When `fill_interior=True` and `unify_core_color=True` (with a non-None
    `core_color_id`), a >=2-voxel outer surface shell retains exact mapped surface
    colors while deeper interior voxels are unified to `core_color_id` (default
    71, Light Bluish Gray) so internal bricks merge into large standard runs.

    Returns VoxelizationResult with grid shape (nx, ny_plates, nz), where
    axis 1 (Y) runs bottom-to-top (0 = floor). Empty cells are -1.
    """
    if not isinstance(resolution, int) or resolution < 1:
        raise ValueError(f"resolution must be a positive integer, got {resolution!r}")
    if core_color_id is not None and (
        isinstance(core_color_id, bool) or not isinstance(core_color_id, int) or core_color_id < 0
    ):
        raise ValueError(f"core_color_id must be a non-negative integer or None, got {core_color_id!r}")

    meshes = _load_meshes(mesh_path)
    _apply_width_snap(meshes, resolution, target_width_studs)

    min_xyz = np.min([m.bounds[0] for m in meshes], axis=0)
    max_xyz = np.max([m.bounds[1] for m in meshes], axis=0)
    extents = max_xyz - min_xyz
    ex, ey, ez = float(extents[0]), float(extents[1]), float(extents[2])

    max_horiz = max(ex, ez)
    if max_horiz <= 1e-9:
        raise ValueError("Mesh horizontal extent is degenerate (zero width and depth).")

    stud_size = max_horiz / float(resolution)
    plate_height = stud_size * 0.4  # Ratio X : Y : Z = 20 : 8 : 20

    nx = max(1, int(np.round(ex / stud_size)))
    ny = max(1, int(np.round(ey / plate_height)))
    nz = max(1, int(np.round(ez / stud_size)))

    scale_vec = np.array([1.0 / stud_size, 1.0 / plate_height, 1.0 / stud_size], dtype=np.float64)
    grid_dims = np.array([nx, ny, nz], dtype=np.float64)

    surface_grid = np.zeros((nx, ny, nz), dtype=bool)
    all_sample_pts: List[np.ndarray] = []
    all_sample_rgbs: List[np.ndarray] = []

    rng = np.random.default_rng(42)
    total_area = sum(max(0.0, float(m.area)) for m in meshes)
    target_color_samples = max(40000, nx * ny * nz * 4)

    for mesh in meshes:
        # 1. Transform vertices into anisotropic LEGO voxel-index space [0, nx] x [0, ny] x [0, nz]
        scaled_verts = (mesh.vertices - min_xyz) * scale_vec
        sub_v, sub_f = trimesh.remesh.subdivide_to_size(
            scaled_verts,
            mesh.faces,
            max_edge=0.25,
            max_iter=12,
        )
        centroids = sub_v[sub_f].mean(axis=1)
        geom_pts = np.vstack([sub_v, centroids])

        # Clamp boundary points sitting exactly on the upper bounding planes into [0, dim - 1]
        shifted = np.where(geom_pts >= grid_dims - 1e-6, geom_pts - 1e-5, geom_pts)
        indices = np.floor(shifted).astype(np.int64)
        indices[:, 0] = np.clip(indices[:, 0], 0, nx - 1)
        indices[:, 1] = np.clip(indices[:, 1], 0, ny - 1)
        indices[:, 2] = np.clip(indices[:, 2], 0, nz - 1)
        surface_grid[indices[:, 0], indices[:, 1], indices[:, 2]] = True

        # 2. Sample surface points + colors for nearest-surface color lookup
        mesh_samples = (
            max(2000, int(target_color_samples * (float(mesh.area) / total_area)))
            if total_area > 0.0
            else 2000
        )
        pts_world, rgbs = _sample_mesh_surface_colors(mesh, mesh_samples, rng)
        pts_scaled = (pts_world - min_xyz) * scale_vec
        all_sample_pts.append(pts_scaled)
        all_sample_rgbs.append(rgbs)

    if fill_interior:
        # Pad with 1-voxel False border so exterior always connects to array boundary
        occupied = binary_fill_holes(np.pad(surface_grid, pad_width=1, mode="constant", constant_values=False))[
            1:-1, 1:-1, 1:-1
        ]
        occupied = _despike_and_clean_occupied(occupied)
    else:
        occupied = surface_grid

    color_grid = np.full((nx, ny, nz), -1, dtype=np.int32)
    if not np.any(occupied):
        return VoxelizationResult(grid=color_grid, stud_size=stud_size, plate_height=plate_height)

    if fill_interior and hollow_interior:
        # Remove completely unseen deep interior voxels (all 18 face+edge neighbors occupied)
        # to drastically reduce hidden brick count while preserving a sealed watertight outer shell.
        struct_18 = generate_binary_structure(3, 2)
        deep_interior_mask = binary_erosion(occupied, structure=struct_18, iterations=1, border_value=0)
        active_occupied = occupied & ~deep_interior_mask
        use_unified_core = False
        query_mask = active_occupied
        outer_shell_mask = active_occupied
    elif fill_interior:
        # Solid core mode: erode occupied volume twice with a 6-connected kernel (border=0) so every
        # voxel within Manhattan distance <= 2 of empty space or grid bounds keeps its surface color.
        struct_6 = generate_binary_structure(3, 1)
        deep_interior_mask = binary_erosion(occupied, structure=struct_6, iterations=2, border_value=0)
        use_unified_core = unify_core_color and core_color_id is not None
        query_mask = occupied & ~deep_interior_mask if use_unified_core else occupied
        outer_shell_mask = occupied & ~deep_interior_mask
    else:
        deep_interior_mask = np.zeros_like(occupied, dtype=bool)
        use_unified_core = False
        query_mask = occupied
        outer_shell_mask = occupied

    shell_coords = np.argwhere(query_mask)
    if len(shell_coords) > 0:
        sample_pts = np.vstack(all_sample_pts)
        sample_rgbs = np.vstack(all_sample_rgbs)

        tree = cKDTree(sample_pts)
        voxel_centers = shell_coords.astype(np.float64) + 0.5
        _, nearest_idx = tree.query(voxel_centers, workers=-1)
        voxel_rgbs = sample_rgbs[nearest_idx]
        voxel_color_ids = map_rgb_to_lego_color(voxel_rgbs)
        color_grid[shell_coords[:, 0], shell_coords[:, 1], shell_coords[:, 2]] = voxel_color_ids

    if symmetrize_bilateral:
        color_grid, occupied = _symmetrize_bilateral_grid(color_grid, occupied)
        if fill_interior and hollow_interior:
            struct_18 = generate_binary_structure(3, 2)
            deep_interior_mask = binary_erosion(occupied, structure=struct_18, iterations=1, border_value=0)
            outer_shell_mask = occupied & ~deep_interior_mask
            color_grid[~outer_shell_mask] = -1
        elif fill_interior:
            struct_6 = generate_binary_structure(3, 1)
            deep_interior_mask = binary_erosion(occupied, structure=struct_6, iterations=2, border_value=0)
            outer_shell_mask = occupied & ~deep_interior_mask
        else:
            outer_shell_mask = occupied

        missing_coords = np.argwhere(outer_shell_mask & (color_grid < 0))
        if len(missing_coords) > 0 and len(shell_coords) > 0:
            _, miss_idx = tree.query(missing_coords.astype(np.float64) + 0.5, workers=-1)
            color_grid[missing_coords[:, 0], missing_coords[:, 1], missing_coords[:, 2]] = map_rgb_to_lego_color(
                sample_rgbs[miss_idx]
            )

    if smooth_surface_colors:
        _prune_and_smooth_surface_colors(
            color_grid=color_grid,
            shell_mask=outer_shell_mask,
            min_color_share=min_color_share,
            max_surface_colors=max_surface_colors,
        )

    if harmonize_brick_bands:
        _harmonize_brick_bands(color_grid, shell_mask=outer_shell_mask)

    if use_unified_core and np.any(deep_interior_mask):
        color_grid[deep_interior_mask] = int(core_color_id)

    return VoxelizationResult(grid=color_grid, stud_size=stud_size, plate_height=plate_height)
