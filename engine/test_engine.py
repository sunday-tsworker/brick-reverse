"""Unit tests for the Brick Reverse AI computational geometry engine."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
from scipy.ndimage import binary_erosion, generate_binary_structure
import trimesh

# Ensure brick-reverse-ai root is importable when running pytest directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.greedy_mesher import ROT_0, ROT_90, greedy_merge_voxels
from engine.ldraw_catalog import ROT_180, get_default_catalog
from engine.ldraw_exporter import export_bricks_to_ldr, glb_to_ldr
from engine.part_fitter import (
    _apply_detail_color_hints,
    _apply_transparent_hints,
    _fit_arches_over_wheels,
    _fit_windscreens,
    _infer_longitudinal_front_sign,
    _resolve_wheel_stations,
    _rotate_occupancy_and_slope,
    fit_specialized_parts,
)
from engine.voxelizer import (
    LEGO_PALETTE,
    _consolidate_shading_variants,
    _despike_and_clean_occupied,
    _prune_and_smooth_surface_colors,
    _symmetrize_bilateral_grid,
    map_rgb_to_lego_color,
    voxelize_mesh,
)


def _write_vertex_colored_cube_obj(path: Path, size=(1.0, 1.0, 1.0)) -> None:
    """Write a vertex-colored cube .obj (bottom vertices red, top vertices blue)."""
    hx, hy, hz = size[0] / 2.0, size[1] / 2.0, size[2] / 2.0
    # 8 vertices of a box centered at origin, bottom at y=-hy, top at y=+hy
    verts = [
        (-hx, -hy, -hz, 201, 26, 9),   # bottom -> Red (LDraw 4)
        (hx, -hy, -hz, 201, 26, 9),
        (hx, -hy, hz, 201, 26, 9),
        (-hx, -hy, hz, 201, 26, 9),
        (-hx, hy, -hz, 0, 85, 191),    # top -> Blue (LDraw 1)
        (hx, hy, -hz, 0, 85, 191),
        (hx, hy, hz, 0, 85, 191),
        (-hx, hy, hz, 0, 85, 191),
    ]
    faces = [
        (1, 3, 2), (1, 4, 3),  # bottom (-Y)
        (5, 6, 7), (5, 7, 8),  # top (+Y)
        (1, 2, 6), (1, 6, 5),  # back (-Z)
        (3, 4, 8), (3, 8, 7),  # front (+Z)
        (1, 5, 8), (1, 8, 4),  # left (-X)
        (2, 3, 7), (2, 7, 6),  # right (+X)
    ]
    lines = ["# Vertex-colored test cube"]
    for x, y, z, r, g, b in verts:
        lines.append(f"v {x} {y} {z} {r / 255.0:.6f} {g / 255.0:.6f} {b / 255.0:.6f}")
    for a, b, c in faces:
        lines.append(f"f {a} {b} {c}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_textured_glb(path: Path) -> None:
    """Create a textured .glb box (left half Yellow, right half Green) via trimesh."""
    box = trimesh.creation.box(extents=[2.0, 1.0, 1.0])
    # Assign simple planar UVs based on X coordinate so left is u<0.5 and right is u>=0.5
    u = (box.vertices[:, 0] + 1.0) / 2.0
    v = (box.vertices[:, 1] + 0.5)
    uv = np.column_stack([u, v])

    tex = Image.new("RGB", (64, 64))
    for px in range(64):
        color = (242, 205, 55) if px < 32 else (35, 120, 65)  # Yellow vs Green
        for py in range(64):
            tex.putpixel((px, py), color)

    material = trimesh.visual.material.PBRMaterial(baseColorTexture=tex)
    box.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    box.export(str(path))


def test_cielab_color_mapping():
    """Verify CIELAB CIEDE2000 maps primary LEGO RGBs to exact LDraw color IDs."""
    rgbs = np.array([
        [201, 26, 9],     # Red -> 4
        [0, 85, 191],     # Blue -> 1
        [242, 205, 55],   # Yellow -> 14
        [255, 255, 255],  # White -> 15
        [5, 19, 29],      # Black -> 0
        [35, 120, 65],    # Green -> 2
    ])
    mapped = map_rgb_to_lego_color(rgbs)
    assert mapped.tolist() == [4, 1, 14, 15, 0, 2]

    # Slightly noisy orange should map to LEGO Orange (25)
    noisy_orange = map_rgb_to_lego_color(np.array([[250, 135, 28]]))
    assert int(noisy_orange[0]) == 25
    assert len(LEGO_PALETTE) >= 30


def test_voxelizer_anisotropic_ratio_and_colors(tmp_path: Path):
    """Verify 20:8:20 LEGO scaling and color extraction from a vertex-colored .obj."""
    obj_path = tmp_path / "cube.obj"
    _write_vertex_colored_cube_obj(obj_path, size=(1.0, 1.0, 1.0))

    res = voxelize_mesh(str(obj_path), resolution=16)
    nx, ny_plates, nz = res.grid.shape
    # 16 studs wide -> height in plates = 16 / 0.4 = 40
    assert (nx, ny_plates, nz) == (16, 40, 16)
    assert pytest.approx(res.plate_height / res.stud_size) == 0.4

    # Bottom layer should be Red (4), top layer should be Blue (1)
    bottom_colors = set(res.grid[:, 0, :][res.grid[:, 0, :] >= 0].tolist())
    top_colors = set(res.grid[:, -1, :][res.grid[:, -1, :] >= 0].tolist())
    assert 4 in bottom_colors
    assert 1 in top_colors


def test_voxelizer_textured_glb(tmp_path: Path):
    """Verify textured .glb loading and UV color extraction."""
    glb_path = tmp_path / "textured_box.glb"
    _write_textured_glb(glb_path)

    res = voxelize_mesh(str(glb_path), resolution=12)
    nx, ny_plates, nz = res.grid.shape
    assert nx == 12
    assert nz == 6
    assert ny_plates == 15  # 6 / 0.4 = 15 plates

    left_colors = set(res.grid[0, :, :][res.grid[0, :, :] >= 0].tolist())
    right_colors = set(res.grid[-1, :, :][res.grid[-1, :, :] >= 0].tolist())
    assert 14 in left_colors   # Yellow
    assert 2 in right_colors   # Green


def test_greedy_mesher_contract_origin_and_rotation():
    """Verify 2x4 brick exact SHARED_CONTRACT placement and 90-degree Y rotation."""
    # 4 studs X, 3 plates Y (1 brick tall), 2 studs Z -> single 2x4 brick (3001.dat) at (0, -24, 0)
    grid_x = np.full((4, 3, 2), 4, dtype=np.int32)
    bricks_x = greedy_merge_voxels(grid_x)
    assert len(bricks_x) == 1
    b = bricks_x[0]
    assert b.dat_filename == "3001.dat"
    assert (b.color_id, b.x, b.y, b.z) == (4, 0.0, -24.0, 0.0)
    assert b.rotation_matrix == ROT_0

    # 2 studs X, 3 plates Y, 4 studs Z -> single 2x4 brick rotated 90 deg around Y
    grid_z = np.full((2, 3, 4), 4, dtype=np.int32)
    bricks_z = greedy_merge_voxels(grid_z)
    assert len(bricks_z) == 1
    bz = bricks_z[0]
    assert bz.dat_filename == "3001.dat"
    assert (bz.color_id, bz.x, bz.y, bz.z) == (4, 0.0, -24.0, 0.0)
    assert bz.rotation_matrix == ROT_90

    # Check determinant of rotation matrix is +1 (orthonormal, no mirroring)
    mat = np.array(bz.rotation_matrix, dtype=np.float64).reshape(3, 3)
    assert pytest.approx(np.linalg.det(mat)) == 1.0


def test_greedy_mesher_priority_sizes_and_exact_coverage():
    """Verify priority order (2x4 -> 2x3 -> 2x2 -> 1x4 -> 1x3 -> 1x2 -> 1x1) and zero overlap."""
    # Construct a single brick layer (ny=3) with isolated color regions of exact standard shapes:
    # - 2x4 Red (4)
    # - 2x3 Blue (1)
    # - 2x2 Yellow (14)
    # - 1x4 Green (2)
    # - 1x3 Orange (25)
    # - 1x2 White (15)
    # - 1x1 Black (0)
    grid = np.full((10, 3, 10), -1, dtype=np.int32)
    grid[0:4, :, 0:2] = 4     # 2x4 -> 3001
    grid[5:8, :, 0:2] = 1     # 2x3 -> 3002
    grid[0:2, :, 3:5] = 14    # 2x2 -> 3003
    grid[3:7, :, 3:4] = 2     # 1x4 -> 3010
    grid[0:3, :, 6:7] = 25    # 1x3 -> 3622
    grid[4:6, :, 6:7] = 15    # 1x2 -> 3004
    grid[9:10, :, 9:10] = 0   # 1x1 -> 3005

    placements = greedy_merge_voxels(grid)
    part_ids = {p.color_id: p.dat_filename for p in placements}
    assert len(placements) == 7
    assert part_ids == {
        4: "3001.dat",
        1: "3002.dat",
        14: "3003.dat",
        2: "3010.dat",
        25: "3622.dat",
        15: "3004.dat",
        0: "3005.dat",
    }

    # Verify exact non-overlapping coverage
    reconstructed = np.full_like(grid, -1)
    for p in placements:
        ix, iy, iz = p.grid_pos
        sx, sy, sz = p.span
        assert np.all(reconstructed[ix : ix + sx, iy : iy + sy, iz : iz + sz] == -1)
        reconstructed[ix : ix + sx, iy : iy + sy, iz : iz + sz] = p.color_id
    assert np.array_equal(reconstructed, grid)


def test_obj_to_ldr_end_to_end_shared_contract(tmp_path: Path):
    """End-to-end unit test on a .obj solid verifying SHARED_CONTRACT.md output format."""
    obj_path = tmp_path / "tower.obj"
    _write_vertex_colored_cube_obj(obj_path, size=(2.0, 1.2, 1.0))

    result = glb_to_ldr(str(obj_path), resolution=16)

    # Top-level keys
    assert set(result.keys()) == {"ldr_content", "bom", "stats"}
    assert isinstance(result["ldr_content"], str)
    assert isinstance(result["bom"], list)
    assert isinstance(result["stats"], dict)

    # Stats contract
    dims = result["stats"]["dimensions_studs"]
    assert dims == {"x": 16, "y_plates": 24, "z": 8}  # 1.2 / (2.0/16 * 0.4) = 24 plates
    total_bricks = result["stats"]["total_bricks"]
    assert total_bricks > 0
    assert sum(item["count"] for item in result["bom"]) == total_bricks

    # BOM entry schema
    for item in result["bom"]:
        assert set(item.keys()) == {"part_id", "part_name", "color_id", "count"}
        assert isinstance(item["part_id"], str)
        assert isinstance(item["part_name"], str)
        assert isinstance(item["color_id"], int)
        assert isinstance(item["count"], int) and item["count"] > 0

    # Parse every Type 1 line in .ldr content
    type1_lines = [
        line for line in result["ldr_content"].splitlines() if line.startswith("1 ")
    ]
    assert len(type1_lines) == total_bricks

    for line in type1_lines:
        tokens = line.split()
        assert len(tokens) == 15
        assert tokens[0] == "1"
        int(tokens[1])  # color_id
        x, y, z = float(tokens[2]), float(tokens[3]), float(tokens[4])
        assert y <= 0.0  # -Y is UP, model sits on Y=0 and grows toward Y<=0
        assert abs(x) <= dims["x"] * 10.0
        assert abs(z) <= dims["z"] * 10.0
        rot = np.array([int(t) for t in tokens[5:14]], dtype=np.float64).reshape(3, 3)
        assert pytest.approx(np.linalg.det(rot)) == 1.0
        assert tokens[14].endswith(".dat")


_LDR_PART_SIZES = {
    "3007.dat": (160, 24, 40),
    "2456.dat": (120, 24, 40),
    "3001.dat": (80, 24, 40),
    "3008.dat": (160, 24, 20),
    "3002.dat": (60, 24, 40),
    "3009.dat": (120, 24, 20),
    "3003.dat": (40, 24, 40),
    "3010.dat": (80, 24, 20),
    "3622.dat": (60, 24, 20),
    "3004.dat": (40, 24, 20),
    "3005.dat": (20, 24, 20),
    "3034.dat": (160, 8, 40),
    "3795.dat": (120, 8, 40),
    "3020.dat": (80, 8, 40),
    "3460.dat": (160, 8, 20),
    "3021.dat": (60, 8, 40),
    "3666.dat": (120, 8, 20),
    "3022.dat": (40, 8, 40),
    "3710.dat": (80, 8, 20),
    "3623.dat": (60, 8, 20),
    "3023.dat": (40, 8, 20),
    "3024.dat": (20, 8, 20),
    "3032.dat": (120, 8, 80),
    "3832.dat": (200, 8, 40),
    "3031.dat": (80, 8, 80),
}


def _reconstruct_grid_from_ldr(ldr_content: str, dims: dict) -> np.ndarray:
    """
    Parse every LDraw Type 1 line, validate syntax/bounds/rotation determinants,
    assert zero volumetric overlap across bricks/plates/slopes/tiles, and return the
    reconstructed voxel color grid.
    """
    nx, ny, nz = int(dims["x"]), int(dims["y_plates"]), int(dims["z"])
    reconstructed = np.full((nx, ny, nz), -1, dtype=np.int32)
    catalog = get_default_catalog()

    for line in ldr_content.splitlines():
        if not line.startswith("1 "):
            continue
        tokens = line.split()
        assert len(tokens) == 15
        color_id = int(tokens[1])
        cx, ty, cz = float(tokens[2]), float(tokens[3]), float(tokens[4])
        assert ty <= 0.0  # -Y is UP, model sits on Y=0 and grows toward Y<=0
        assert abs(cx) <= nx * 10.0
        assert abs(cz) <= nz * 10.0

        rot = np.array([int(t) for t in tokens[5:14]], dtype=int).reshape(3, 3)
        assert pytest.approx(np.linalg.det(rot.astype(np.float64))) == 1.0

        dat_name = tokens[14]
        pid = dat_name[:-4] if dat_name.endswith(".dat") else dat_name
        if dat_name in _LDR_PART_SIZES:
            lx, ly, lz = _LDR_PART_SIZES[dat_name]
            wx = abs(rot[0, 0]) * lx + abs(rot[0, 2]) * lz
            wz = abs(rot[2, 0]) * lx + abs(rot[2, 2]) * lz
            span_x = wx // 20
            span_y = ly // 8
            span_z = wz // 20
            ix0 = int(round(cx / 20.0 + nx / 2.0 - span_x / 2.0))
            iz0 = int(round(cz / 20.0 + nz / 2.0 - span_z / 2.0))
            iy0 = int(round(-ty / 8.0)) - span_y
            assert 0 <= ix0 and ix0 + span_x <= nx
            assert 0 <= iy0 and iy0 + span_y <= ny
            assert 0 <= iz0 and iz0 + span_z <= nz

            region = reconstructed[ix0 : ix0 + span_x, iy0 : iy0 + span_y, iz0 : iz0 + span_z]
            assert np.all(region == -1), f"Overlap detected at ({ix0}, {iy0}, {iz0})"
            reconstructed[ix0 : ix0 + span_x, iy0 : iy0 + span_y, iz0 : iz0 + span_z] = color_id
        elif pid in catalog.parts:
            entry = catalog.parts[pid]
            rot_tuple = tuple(int(v) for v in tokens[5:14])
            occ_rot, _ = _rotate_occupancy_and_slope(entry, rot_tuple)
            wsx, wsy, wsz = occ_rot.shape
            wcenter = np.array([cx, ty, cz], dtype=np.float64) + rot.astype(np.float64) @ np.array(
                entry.body_center_ldu, dtype=np.float64
            )
            ix0 = int(round(wcenter[0] / 20.0 + nx / 2.0 - wsx / 2.0))
            iy0 = int(round(-wcenter[1] / 8.0 - wsy / 2.0))
            iz0 = int(round(wcenter[2] / 20.0 + nz / 2.0 - wsz / 2.0))
            assert 0 <= ix0 and ix0 + wsx <= nx
            assert 0 <= iy0 and iy0 + wsy <= ny
            assert 0 <= iz0 and iz0 + wsz <= nz

            region = reconstructed[ix0 : ix0 + wsx, iy0 : iy0 + wsy, iz0 : iz0 + wsz]
            assert np.all(region[occ_rot] == -1), f"Overlap detected at ({ix0}, {iy0}, {iz0}) for {dat_name}"
            region[occ_rot] = color_id
        else:
            raise AssertionError(f"Unexpected LDraw part {dat_name}")

    return reconstructed


def test_curved_obj_sphere_no_ldraw_overlap(tmp_path: Path):
    """Verify curved .obj solid (icosphere) produces non-overlapping LDraw bricks & plates."""
    obj_path = tmp_path / "sphere.obj"
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    # Color upper hemisphere Red (201, 26, 9), lower hemisphere Blue (0, 85, 191)
    vcolors = np.where(
        sphere.vertices[:, 1:2] >= 0.0,
        np.array([[201, 26, 9, 255]], dtype=np.uint8),
        np.array([[0, 85, 191, 255]], dtype=np.uint8),
    )
    sphere.visual = trimesh.visual.ColorVisuals(mesh=sphere, vertex_colors=vcolors)
    sphere.export(str(obj_path))

    result = glb_to_ldr(str(obj_path), resolution=16)
    assert result["stats"]["dimensions_studs"]["x"] == 16
    assert result["stats"]["total_bricks"] > 0

    reconstructed = _reconstruct_grid_from_ldr(
        result["ldr_content"],
        result["stats"]["dimensions_studs"],
    )
    assert np.any(reconstructed >= 0)


def _write_octant_icosphere_glb(path: Path) -> None:
    """Create an 8-octant colored icosphere .glb matching the mock sphere benchmark."""
    palette = np.array(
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
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    mesh.unmerge_vertices()
    centroids = mesh.triangles_center
    octant_idx = (
        (centroids[:, 0] >= 0).astype(np.int64) * 4
        + (centroids[:, 1] >= 0).astype(np.int64) * 2
        + (centroids[:, 2] >= 0).astype(np.int64)
    )
    mesh.visual = trimesh.visual.ColorVisuals(
        mesh=mesh,
        vertex_colors=np.repeat(palette[octant_idx], 3, axis=0),
    )
    mesh.export(str(path))


def test_voxelizer_core_color_unification_preserves_surface_shell(tmp_path: Path):
    """Verify unify_core_color=True preserves the >=2-voxel surface shell and unifies deep core."""
    glb_path = tmp_path / "octant_sphere_shell.glb"
    _write_octant_icosphere_glb(glb_path)

    vox_raw = voxelize_mesh(str(glb_path), resolution=24, fill_interior=True, unify_core_color=False, hollow_interior=False)
    vox_unified = voxelize_mesh(str(glb_path), resolution=24, fill_interior=True, unify_core_color=True, hollow_interior=False)

    occupied = vox_raw.grid >= 0
    assert np.array_equal(occupied, vox_unified.grid >= 0)

    deep_core = binary_erosion(occupied, structure=generate_binary_structure(3, 1), iterations=2, border_value=0)
    assert np.any(deep_core)
    assert np.all(vox_unified.grid[deep_core] == 71)

    outer_shell = occupied & (~deep_core)
    assert np.array_equal(vox_unified.grid[outer_shell], vox_raw.grid[outer_shell])


def test_octant_icosphere_24_benchmark_and_exact_coverage(tmp_path: Path):
    """Benchmark 24-stud 8-octant icosphere: verify exact coverage, 0 overlaps, and <35% 1x1 ratio."""
    glb_path = tmp_path / "octant_sphere_24.glb"
    _write_octant_icosphere_glb(glb_path)

    vox = voxelize_mesh(str(glb_path), resolution=24, fill_interior=True)
    result = glb_to_ldr(str(glb_path), resolution=24, enable_special_parts=False)

    dims = result["stats"]["dimensions_studs"]
    assert dims == {"x": 24, "y_plates": 60, "z": 24}

    reconstructed = _reconstruct_grid_from_ldr(result["ldr_content"], dims)
    assert np.array_equal(reconstructed, vox.grid)

    # Bottom of model sits at Y=0 (plate iy=0 -> top at Y=-8 or -24) and grows toward Y<=0
    type1_lines = [line for line in result["ldr_content"].splitlines() if line.startswith("1 ")]
    total_bricks = result["stats"]["total_bricks"]
    assert len(type1_lines) == total_bricks

    bom = result["bom"]
    count_3005 = sum(item["count"] for item in bom if item["part_id"] == "3005")
    count_3024 = sum(item["count"] for item in bom if item["part_id"] == "3024")
    ratio_1x1 = (count_3005 + count_3024) / total_bricks
    assert ratio_1x1 < 0.35, f"Expected 1x1 ratio < 0.35, got {ratio_1x1:.3f}"


def test_error_handling_and_brick_only_mode(tmp_path: Path):
    """Verify invalid arguments raise appropriate errors and allow_plates=False emits bricks only."""
    with pytest.raises(FileNotFoundError):
        glb_to_ldr(str(tmp_path / "missing.obj"), resolution=16)

    obj_path = tmp_path / "box.obj"
    _write_vertex_colored_cube_obj(obj_path, size=(1.0, 1.0, 1.0))

    with pytest.raises(ValueError):
        glb_to_ldr(str(obj_path), resolution=0)

    brick_only = glb_to_ldr(str(obj_path), resolution=8, allow_plates=False)
    brick_ids = {"3007", "2456", "3001", "3008", "3002", "3009", "3003", "3010", "3622", "3004", "3005"}
    for item in brick_only["bom"]:
        assert item["part_id"] in brick_ids


def test_surface_color_pruning_and_majority_smoothing(tmp_path: Path):
    """Minority noise colors (<3%) and isolated single-voxel speckles are cleaned."""
    # Build a 10x10x10 textured box: almost entirely Yellow (14), with a tiny 1% Green dot
    box = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    u = (box.vertices[:, 0] + 0.5)
    v = (box.vertices[:, 1] + 0.5)
    tex = Image.new("RGB", (64, 64), color=(242, 205, 55))
    # Tiny 3x3 Green noise patch (~0.2% area)
    for px in range(30, 33):
        for py in range(30, 33):
            tex.putpixel((px, py), (35, 120, 65))
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=tex)
    box.visual = trimesh.visual.TextureVisuals(uv=np.column_stack([u, v]), material=material)
    glb_path = tmp_path / "noisy_yellow_box.glb"
    box.export(str(glb_path))

    res_cleaned = voxelize_mesh(str(glb_path), resolution=10, unify_core_color=False)
    shell_colors = set(res_cleaned.grid[res_cleaned.grid >= 0].tolist())
    assert shell_colors == {14}  # Tiny green speckle pruned/smoothed into Yellow (14)


def test_voxelizer_hollow_interior_reduces_parts_and_seals_shell(tmp_path: Path):
    """Hollow interior removes unseen core bricks while keeping all 6 orthographic views sealed."""
    glb_path = tmp_path / "octant_sphere_hollow.glb"
    _write_octant_icosphere_glb(glb_path)

    vox_solid = voxelize_mesh(str(glb_path), resolution=24, fill_interior=True, hollow_interior=False)
    vox_hollow = voxelize_mesh(str(glb_path), resolution=24, fill_interior=True, hollow_interior=True)

    occ_solid = vox_solid.grid >= 0
    occ_hollow = vox_hollow.grid >= 0
    assert int(occ_hollow.sum()) < int(occ_solid.sum())

    # Outer orthographic silhouettes and first-hit depths match 100% along all 6 directions.
    for axis in range(3):
        for rev in (False, True):
            a = np.flip(occ_solid, axis=axis) if rev else occ_solid
            b = np.flip(occ_hollow, axis=axis) if rev else occ_hollow
            assert np.array_equal(a.any(axis=axis), b.any(axis=axis))
            assert np.array_equal(np.argmax(a, axis=axis), np.argmax(b, axis=axis))

    solid_parts = greedy_merge_voxels(vox_solid.grid, allow_plates=True)
    hollow_result = glb_to_ldr(str(glb_path), resolution=24, enable_special_parts=False)
    assert hollow_result["stats"]["total_bricks"] < int(0.65 * len(solid_parts))
    reconstructed = _reconstruct_grid_from_ldr(
        hollow_result["ldr_content"],
        hollow_result["stats"]["dimensions_studs"],
    )
    assert np.array_equal(reconstructed, vox_hollow.grid)


def test_ldraw_catalog_parses_real_dat_parts_and_wheels():
    """Verify LDrawCatalog loads real .dat bounds and matching Tire+Rim pairs."""
    catalog = get_default_catalog()
    assert "3039" in catalog.parts
    assert "54200" in catalog.parts
    assert "3069b" in catalog.parts
    assert catalog.parts["3039"].category == "slope"
    assert catalog.parts["3069b"].category == "tile"
    assert not np.all(catalog.parts["3039"].local_occupancy)
    assert len(catalog.wheels) >= 4
    sports_wheel = catalog.find_best_wheel(26.0)
    assert sports_wheel.tire_id == "11209" and sports_wheel.rim_id == "11208"


def test_hybrid_part_fitter_places_wheels_slopes_tiles_with_zero_overlap():
    """Combined 2D hints + 3D voxel geometry places Wheels, Trans glass, Slopes, Tiles cleanly."""
    nx, ny, nz = 12, 14, 24
    grid = np.full((nx, ny, nz), -1, dtype=np.int32)
    # Main yellow chassis body (12x6x24 bottom) + upper cabin (10x8x8)
    grid[:, 2:7, :] = 14  # Yellow chassis
    grid[1:11, 7:12, 7:15] = 0  # Dark upper cabin / windshield
    # Flat smooth hood at top of nose (1 plate layer y=7)
    grid[2:10, 7, 1:6] = 14
    # Front stepped bevel so exterior slope fitting engages
    grid[2:10, 0:4, 0] = 14
    grid[2:10, 4:7, 0] = -1
    # Symmetrical dark wheel pockets near front & rear on both sides
    for z_lo, z_hi in ((3, 7), (17, 21)):
        grid[0:2, 0:5, z_lo:z_hi] = 0
        grid[10:12, 0:5, z_lo:z_hi] = 0

    hints = [
        {"category": "wheel", "view": "left", "u_center": 0.21, "v_center": 0.22, "u_span": 0.16, "v_span": 0.35, "confidence": 0.92},
        {"category": "wheel", "view": "left", "u_center": 0.79, "v_center": 0.22, "u_span": 0.16, "v_span": 0.35, "confidence": 0.91},
        {"category": "transparent", "view": "left", "u_center": 0.45, "v_center": 0.72, "u_span": 0.30, "v_span": 0.32, "confidence": 0.85},
    ]
    fit = fit_specialized_parts(grid, semantic_hints=hints, allow_plates=True)
    placements = fit.placements + greedy_merge_voxels(fit.grid, allow_plates=True, initial_consumed=fit.consumed)
    exported = export_bricks_to_ldr(placements, grid.shape, model_name="hybrid_test.ldr")

    part_ids = {item["part_id"] for item in exported["bom"]}
    color_ids = {item["color_id"] for item in exported["bom"]}
    # Verify real tire & rim, slopes, tiles, and trans-black glass are emitted
    wheel_tires = {w.tire_id for w in get_default_catalog().wheels}
    wheel_rims = {w.rim_id for w in get_default_catalog().wheels}
    assert bool(part_ids & wheel_tires)
    assert bool(part_ids & wheel_rims)
    assert 40 in color_ids
    assert bool(part_ids & {"3069b", "2431", "6636", "3068b"})

    # Verify non-wheel LDraw output has zero overlap (filter out concentric wheel parts by tire/rim ID)
    wheel_set = {f"{pid}.dat" for pid in (wheel_tires | wheel_rims)}
    non_wheel_lines = "\n".join(
        line for line in exported["ldr_content"].splitlines()
        if not line.startswith("1 ") or line.split()[14] not in wheel_set
    )
    reconstructed = _reconstruct_grid_from_ldr(non_wheel_lines, exported["stats"]["dimensions_studs"])
    assert np.any(reconstructed >= 0)


def test_bilateral_symmetry_mirrors_noisy_symmetric_shell_and_skips_multicolor():
    """Bilateral symmetrization repairs single-side 3D blur while sparing intentional multi-color splits."""
    # Mostly symmetric 10x8x16 yellow model with a 1-voxel bulge/dropout on right half
    grid = np.full((10, 8, 16), -1, dtype=np.int32)
    grid[1:9, 0:6, 2:14] = 14
    grid[9, 0:4, 4:10] = -1  # Right side missing outer fender thickness
    grid[0, 0:4, 4:10] = 14
    occ = grid >= 0
    sym_grid, sym_occ = _symmetrize_bilateral_grid(grid, occ)
    assert np.array_equal(sym_occ, np.flip(sym_occ, axis=0))
    assert np.array_equal(sym_grid, np.flip(sym_grid, axis=0))

    # Intentionally different colors left vs right (Yellow vs Blue) must NOT be mirrored
    split_grid = np.full((10, 8, 16), -1, dtype=np.int32)
    split_grid[:5, :, :] = 14
    split_grid[5:, :, :] = 1
    out_grid, _ = _symmetrize_bilateral_grid(split_grid, split_grid >= 0)
    assert np.array_equal(out_grid, split_grid)


def test_wheel_fitter_prefers_level_side_view_over_mislabeled_angled_view():
    """Wheel station resolver rejects slanted 3/4 views even if mislabeled 'left'."""
    grid = np.full((12, 16, 24), -1, dtype=np.int32)
    grid[:, 0:6, :] = 14
    # User accidentally tagged a 3/4 rear photo (slanted v_spread=0.36) as 'left'
    # and the true level side photo (v_spread=0.01) as 'back'.
    hints = [
        {"category": "wheel", "view": "left", "u_center": 0.12, "v_center": 0.64, "u_span": 0.13, "v_span": 0.23, "confidence": 0.93},
        {"category": "wheel", "view": "left", "u_center": 0.52, "v_center": 0.27, "u_span": 0.13, "v_span": 0.23, "confidence": 0.92},
        {"category": "wheel", "view": "back", "u_center": 0.24, "v_center": 0.29, "u_span": 0.13, "v_span": 0.48, "confidence": 0.94},
        {"category": "wheel", "view": "back", "u_center": 0.76, "v_center": 0.28, "u_span": 0.13, "v_span": 0.47, "confidence": 0.93},
    ]
    stations = _resolve_wheel_stations(grid, hints)
    us = sorted(round(s[0], 2) for s in stations)
    assert us == [0.24, 0.76]


def test_consolidate_shading_variants_merges_shadow_drift_keeps_vivid_hues():
    """Shading drift colors (191, 84, 326, 308) collapse into dominant Yellow (14), keeping Orange (25)."""
    grid = np.full((10, 4, 10), -1, dtype=np.int32)
    grid[:6, :, :] = 14
    grid[6:8, :, :] = 191  # Near-tint
    grid[8, :, :] = 326    # Muted olive shadow
    grid[9, :2, :] = 308   # Deep brown shadow
    grid[9, 2:, :] = 84    # Medium nougat shadow
    mask = grid >= 0
    vals, cnts = np.unique(grid[mask], return_counts=True)
    _consolidate_shading_variants(grid, mask, {int(c): int(n) for c, n in zip(vals, cnts)})
    assert set(grid[mask].tolist()) == {14}

    # Distinct vivid Orange (25) next to Yellow (14) must remain separate
    duo = np.full((10, 4, 10), -1, dtype=np.int32)
    duo[:5, :, :] = 14
    duo[5:, :, :] = 25
    duo_mask = duo >= 0
    dvals, dcnts = np.unique(duo[duo_mask], return_counts=True)
    _consolidate_shading_variants(duo, duo_mask, {int(c): int(n) for c, n in zip(dvals, dcnts)})
    assert set(duo[duo_mask].tolist()) == {14, 25}


def _run_consolidate(grid: np.ndarray) -> np.ndarray:
    mask = grid >= 0
    vals, cnts = np.unique(grid[mask], return_counts=True)
    _consolidate_shading_variants(grid, mask, {int(c): int(n) for c, n in zip(vals, cnts)})
    return grid


def test_consolidate_shading_variants_merges_green_shadow_into_dominant_lime():
    """Shadow on a mostly Lime (27) body mapped to Green (2) must collapse into Lime."""
    grid = np.full((10, 4, 10), -1, dtype=np.int32)
    grid[:8, :, :] = 27   # 80% dominant Lime body
    grid[8, :, :] = 2     # 10% Green shadow band (above the 4% primary threshold)
    grid[9, :, :] = 0     # 10% Black trim stays
    _run_consolidate(grid)
    assert set(np.unique(grid).tolist()) == {0, 27}
    assert int((grid == 2).sum()) == 0

    # A Green (2) body-sized share on Lime is a real second color, not shadow
    big = np.full((10, 4, 10), -1, dtype=np.int32)
    big[:6, :, :] = 27
    big[6:, :, :] = 2
    _run_consolidate(big)
    assert set(np.unique(big).tolist()) == {2, 27}


def test_consolidate_shading_variants_merges_dark_green_shadow_into_dominant_lime():
    """Deep shadow on Lime 27 can map to Dark Green (288, hue ~161); it must collapse into Lime."""
    grid = np.full((10, 4, 10), -1, dtype=np.int32)
    grid[:8, :, :] = 27
    grid[8, :, :] = 288
    grid[9, :, :] = 0
    _run_consolidate(grid)
    assert set(np.unique(grid).tolist()) == {0, 27}


def test_consolidate_shading_variants_lime_body_split_over_variants_absorbs_green_and_dark_green():
    """Real run 163018 shape: Lime body split over 27 (35%) + 326 (14%); Green 2 / Dark Green 288 are shadow."""
    grid = np.full((40, 4, 10), -1, dtype=np.int32)
    grid[:14, :, :] = 27     # 35%
    grid[14:22, :, :] = 326  # 20% Yellowish Green variant of the same body
    grid[22:26, :, :] = 72   # 10% gray
    grid[26:35, :, :] = 0    # 22.5% black
    grid[35, :, :] = 2       # 2.5% Green shadow
    grid[36:, :, :] = 288    # 10% Dark Green shadow
    _run_consolidate(grid)
    present = set(np.unique(grid).tolist())
    assert 2 not in present and 288 not in present


def test_consolidate_shading_variants_keeps_distinct_green_accent_on_non_lime_body():
    """A genuine Green (2) accent must stay when the dominant body color is not Lime."""
    for body in (14, 4):  # Yellow, Red
        grid = np.full((10, 4, 10), -1, dtype=np.int32)
        grid[:9, :, :] = body
        grid[9, :, :] = 2
        _run_consolidate(grid)
        assert set(np.unique(grid).tolist()) == {body, 2}


def test_despike_floor_cleanup_and_accent_preservation():
    """Wave A+C: despike trims sparse floor tabs/spikes, fills pinholes, and keeps compact high-contrast accents."""
    occ = np.zeros((10, 7, 10), dtype=bool)
    occ[1:9, 1:5, 1:9] = True  # Broad 8x8 platform (64 voxels >= 36)
    occ[4, 0, 4] = True        # Sparse 1-voxel dangling floor tab (< 25% of 64)
    occ[4, 2, 4] = False       # Interior 6-neighbor pinhole
    occ[4, 5, 4] = True        # Isolated 1x1 top stud spike

    cleaned = _despike_and_clean_occupied(occ)
    assert not np.any(cleaned[:, 0, :])
    assert bool(cleaned[4, 2, 4]) is True
    assert bool(cleaned[4, 5, 4]) is False

    # Compact 6-voxel Red (4) taillight accent on a Yellow (14) shell must survive min_color_share=0.03
    grid = np.full((10, 6, 14), -1, dtype=np.int32)
    grid[:, :, :] = 14
    grid[2:5, 2:4, 0] = 4  # 6 contiguous high-contrast red voxels (6/840 = 0.71% >= 0.4%)
    grid[0, 0, 13] = 25    # Isolated 1-voxel orange speck should be pruned
    _prune_and_smooth_surface_colors(grid, grid >= 0, min_color_share=0.03)
    assert int((grid == 4).sum()) == 6
    assert int((grid == 25).sum()) == 0


def test_windscreen_and_arch_fitting_zero_overlap():
    """Wave B: windscreens fit over hollow cabins and 3659 arches fit cleanly above wheel clearances."""
    catalog = get_default_catalog()
    grid = np.full((12, 18, 24), -1, dtype=np.int32)
    grid[:, 2:10, :] = 14
    # Hollow cabin with Trans-Black (40) sloped windscreen shell at z=10..15, y=10..14
    grid[2:10, 10:15, 10:16] = 40
    grid[3:9, 10:14, 11:16] = -1  # Hollow interior air (-1)
    grid[2:10, 10:15, 16:20] = 72  # Dark roof behind windscreen

    hints = [
        {"category": "wheel", "view": "left", "u_center": 0.24, "v_center": 0.28, "u_span": 0.14, "v_span": 0.35, "confidence": 0.94},
        {"category": "wheel", "view": "left", "u_center": 0.76, "v_center": 0.28, "u_span": 0.14, "v_span": 0.35, "confidence": 0.94},
    ]
    res = fit_specialized_parts(grid, semantic_hints=hints, catalog=catalog)
    placements = res.placements
    pids = [p.part_id for p in placements]
    assert any(pid in {"3823", "4176", "62360", "2437", "65633", "2507"} for pid in pids), f"Expected windscreen, got {pids}"
    assert pids.count("3659") >= 2, f"Expected >=2 3659 arches, got {pids}"

    # Verify non-wheel specialized placements have zero voxel overlap
    occ_seen = np.zeros(grid.shape, dtype=bool)
    for p in placements:
        if p.part_id not in catalog.parts:
            continue
        entry = catalog.parts[p.part_id]
        occ_rot, _ = _rotate_occupancy_and_slope(entry, p.rotation_matrix)
        x0, y0, z0 = p.grid_pos
        sx, sy, sz = occ_rot.shape
        sub = occ_seen[x0 : x0 + sx, y0 : y0 + sy, z0 : z0 + sz]
        assert not np.any(sub & occ_rot), f"Overlap detected for {p.part_id} at {p.grid_pos}"
        sub |= occ_rot


def test_canonical_front_sign_and_sloped_windscreen_orientation():
    """Canonical front_sign identifies hood vs rear, guiding transparent hints and 4176/3823 windscreen onto slope."""
    # Symmetric box must return 0
    sym_box = np.full((10, 8, 16), 14, dtype=np.int32)
    assert _infer_longitudinal_front_sign(sym_box) == 0

    # Sports-car profile with tall rear deck (z=0..6), flat dark roof (z=7..12), sloped windshield (z=13..17), low hood (z=18..23)
    grid = np.full((12, 18, 24), -1, dtype=np.int32)
    grid[:, 2:11, 0:7] = 14
    grid[2:10, 11:16, 0:7] = 14
    grid[:, 2:11, 7:24] = 14
    grid[2:10, 11:17, 7:13] = 72  # Thick flat dark roof plateau (more dark voxels than sloped windshield!)
    grid[3:9, 11:15, 8:17] = -1   # Hollow cabin interior
    # Downhill sloped dark windshield at z=13..16 (ymax: 15 -> 14 -> 13 -> 12)
    for z_idx, y_top in ((13, 15), (14, 14), (15, 13), (16, 12)):
        grid[2:10, y_top, z_idx] = 72
    grid[4:8, 12, 16] = 0
    grid[4:8, 13, 15] = 0
    # Lower front hood at z=17..23
    grid[:, 2:10, 18:24] = 14

    assert _infer_longitudinal_front_sign(grid) == 1
    assert _infer_longitudinal_front_sign(np.flip(grid, axis=2)) == -1

    # Ambiguous u_center=0.4479 (hits flat roof z=9..12 directly, while 1-u=0.5521 hits real slope z=13..16)
    hints = [
        {"view": "left", "category": "transparent", "u_center": 0.4479, "v_center": 0.72, "u_span": 0.18, "v_span": 0.25, "confidence": 0.88},
    ]
    tinted = _apply_transparent_hints(grid, hints)
    # Must recolor the sloped windshield (z=13..16), NOT the flat roof (z=9..11)
    assert int((tinted[:, :, 13:17] == 40).sum()) >= 12
    assert int((tinted[:, :, 9:12] == 40).sum()) == 0

    fit = fit_specialized_parts(grid, semantic_hints=hints, allow_plates=True)
    windscreens = [p for p in fit.placements if p.part_id in {"4176", "3823", "62360", "2437", "65633", "2507"}]
    assert len(windscreens) == 1
    ws = windscreens[0]
    assert ws.part_id in {"4176", "3823", "65633"}, f"Expected sloped windscreen on sloped cabin, got {ws.part_id}"
    assert ws.rotation_matrix == ROT_180, f"Expected ROT_180 facing +Z hood, got {ws.rotation_matrix}"
    assert ws.grid_pos[2] >= 12, f"Windscreen placed back on flat roof: {ws.grid_pos}"


def test_four_arches_and_ground_tire_tab_cleanup():
    """4/4 wheel arches (3659) fit over rear + lower-front axles and y<=1 dark tire tabs are removed."""
    cat = get_default_catalog()
    grid = np.full((12, 18, 24), -1, dtype=np.int32)
    grid[:, 2:10, :] = 14
    grid[2:10, 10:15, 7:15] = 72
    grid[:, 2:10, 16:24] = 14
    # Simulate dark tire/fender shadows at y=0..7 on both rear (z=4..7) and front (z=16..19) axles
    for z0, z1 in ((4, 8), (16, 20)):
        grid[0:2, 0:6, z0:z1] = 72
        grid[10:12, 0:6, z0:z1] = 72
    # Protruding dark gray ground legs at y=0..1 outside the wheel core (z=3 and z=19) + y=7 fender shadow
    grid[0, 0:2, 3] = 72
    grid[11, 0:2, 3] = 72
    grid[0, 6:9, 18] = 72
    grid[11, 6:9, 18] = 72

    hints = [
        {"view": "left", "category": "wheel", "u_center": 0.25, "v_center": 0.25, "u_span": 0.16, "v_span": 0.35, "confidence": 0.94},
        {"view": "left", "category": "wheel", "u_center": 0.75, "v_center": 0.25, "u_span": 0.16, "v_span": 0.35, "confidence": 0.94},
    ]
    fit = fit_specialized_parts(grid, semantic_hints=hints, allow_plates=True, catalog=cat)
    placements = fit.placements + greedy_merge_voxels(fit.grid, allow_plates=True, initial_consumed=fit.consumed)
    exp = export_bricks_to_ldr(placements, grid.shape, model_name="arches_test.ldr")

    wheel_tires = {w.tire_id for w in cat.wheels}
    wheel_rims = {w.rim_id for w in cat.wheels}
    wheel_set = {f"{pid}.dat" for pid in (wheel_tires | wheel_rims)}
    non_wheel_lines = "\n".join(
        line for line in exp["ldr_content"].splitlines()
        if not line.startswith("1 ") or line.split()[14] not in wheel_set
    )
    recon = _reconstruct_grid_from_ldr(non_wheel_lines, exp["stats"]["dimensions_studs"])

    arches = [p for p in fit.placements if p.part_id == "3659"]
    assert len(arches) == 4, f"Expected 4/4 3659 arches, got {len(arches)}: {[a.grid_pos for a in arches]}"
    # No residual dark gray/black ground legs protruding at y=0..1 on the flanks
    assert int(np.isin(recon[[0, 1, 10, 11], 0:2, :], [0, 72]).sum()) == 0


def test_detail_color_projection_and_roof_grille_and_clean_slopes():
    """2D back/front detail hints recolor outer shell, 2412b fits dark roof grilles, and slopes spare hollow interior & accents."""
    cat = get_default_catalog()
    grid = np.full((12, 18, 24), -1, dtype=np.int32)
    # Hollow yellow car body with flat dark roof (z=7..12, y=15..16) and sloped windshield (z=13..16)
    grid[:, 2:10, :] = 14
    grid[2:10, 3:9, 2:21] = -1  # Hollow interior cavity
    grid[2:10, 10:17, 7:13] = 72
    grid[3:9, 10:15, 8:16] = -1
    for z_idx, y_top in ((13, 15), (14, 14), (15, 13), (16, 12)):
        grid[2:10, y_top, z_idx] = 72
    grid[:, 2:10, 18:24] = 14

    hints = [
        {"view": "back", "category": "taillight", "u_center": 0.18, "v_center": 0.45, "u_span": 0.18, "v_span": 0.12, "confidence": 0.85, "lego_color_id": 4},
        {"view": "back", "category": "grille", "u_center": 0.50, "v_center": 0.30, "u_span": 0.36, "v_span": 0.12, "confidence": 0.82, "lego_color_id": 0},
        {"view": "back", "category": "exhaust", "u_center": 0.32, "v_center": 0.12, "u_span": 0.14, "v_span": 0.10, "confidence": 0.80, "lego_color_id": 71},
        {"view": "front", "category": "headlight", "u_center": 0.16, "v_center": 0.38, "u_span": 0.16, "v_span": 0.12, "confidence": 0.84, "lego_color_id": 47},
        {"view": "back", "category": "grille", "u_center": 0.50, "v_center": 0.85, "u_span": 0.30, "v_span": 0.12, "confidence": 0.80, "matched_part_id": "2412b"},
    ]
    tinted = _apply_detail_color_hints(grid, hints)
    assert int((tinted[:, :, 0] == 4).sum()) >= 2   # Symmetrical rear taillights
    assert int((tinted[:, :, 0] == 0).sum()) >= 2   # Rear grille
    assert int((tinted[:, :, 0] == 71).sum()) >= 2  # Rear exhausts
    assert int((tinted[:, :, 23] == 47).sum()) >= 2 # Symmetrical front headlights

    fit = fit_specialized_parts(grid, semantic_hints=hints, allow_plates=True, catalog=cat)
    placements = fit.placements + greedy_merge_voxels(fit.grid, allow_plates=True, initial_consumed=fit.consumed)
    exp = export_bricks_to_ldr(placements, grid.shape, model_name="details_test.ldr")
    recon = _reconstruct_grid_from_ldr(exp["ldr_content"], exp["stats"]["dimensions_studs"])

    part_ids = {p.part_id for p in placements}
    assert "2412b" in part_ids
    # Accent colors preserved through slope/tile/greedy merging
    assert int((recon[:, :, 0] == 4).sum()) >= 2
    assert int((recon[:, :, 23] == 47).sum()) >= 2
    # No transverse micro-slopes placed on flat lateral side doors below 0.5 * ny
    for p in fit.placements:
        if p.part_id in {"54200", "85984"} and p.grid_pos[1] < int(0.5 * grid.shape[1]):
            assert p.rotation_matrix not in (ROT_90, ), f"Unexpected lower side-door micro-slope: {p}"


def test_real_debug_glb_75f1ef80_zero_overlap_and_4of4_arches():
    """Verify real Murcielago GLB produces 0 overlaps, 4/4 wheels + 4/4 arches, and centered sloped windscreen."""
    glb_path = PROJECT_ROOT / "debug_runs" / "20261203_134122_75f1ef80" / "02_intermediate.glb"
    if not glb_path.is_file():
        pytest.skip("Debug GLB fixture not present")

    cat = get_default_catalog()
    wheel_tires = {w.tire_id for w in cat.wheels}
    wheel_rims = {w.rim_id for w in cat.wheels}
    wheel_set = {f"{pid}.dat" for pid in (wheel_tires | wheel_rims)}

    hints = [
        {"view": "left", "category": "wheel", "u_center": 0.25, "v_center": 0.25, "u_span": 0.16, "v_span": 0.35, "confidence": 0.94},
        {"view": "left", "category": "wheel", "u_center": 0.75, "v_center": 0.25, "u_span": 0.16, "v_span": 0.35, "confidence": 0.94},
        {"view": "left", "category": "transparent", "u_center": 0.4479, "v_center": 0.72, "u_span": 0.18, "v_span": 0.26, "confidence": 0.88},
        {"view": "back", "category": "taillight", "u_center": 0.18, "v_center": 0.56, "u_span": 0.20, "v_span": 0.12, "confidence": 0.85, "lego_color_id": 4},
        {"view": "front", "category": "headlight", "u_center": 0.16, "v_center": 0.40, "u_span": 0.18, "v_span": 0.14, "confidence": 0.82, "lego_color_id": 47},
    ]

    for res in (24, 32):
        vox = voxelize_mesh(str(glb_path), resolution=res)
        assert _infer_longitudinal_front_sign(vox.grid) == 1
        fit = fit_specialized_parts(vox.grid, semantic_hints=hints, allow_plates=True, catalog=cat)
        placements = fit.placements + greedy_merge_voxels(fit.grid, allow_plates=True, initial_consumed=fit.consumed)
        exp = export_bricks_to_ldr(placements, vox.grid.shape, model_name=f"75f1ef80_{res}.ldr")

        non_wheel_lines = "\n".join(
            line for line in exp["ldr_content"].splitlines()
            if not line.startswith("1 ") or line.split()[14] not in wheel_set
        )
        recon = _reconstruct_grid_from_ldr(non_wheel_lines, exp["stats"]["dimensions_studs"])

        tires = [p for p in fit.placements if p.part_id in wheel_tires]
        arches = [p for p in fit.placements if p.part_id == "3659"]
        windscreens = [p for p in fit.placements if p.part_id in {"4176", "3823", "65633", "2507"}]
        assert len(tires) == 4
        assert len(arches) == 4
        assert len(windscreens) == 1
        assert windscreens[0].rotation_matrix == ROT_180
        # Zero dark ground columns protruding at y=0..1 beside wheels
        assert int(np.isin(recon[[0, 1, -2, -1], 0:2, :], [0, 72]).sum()) == 0
        assert int((recon == 4).sum()) >= 2
        assert int((recon == 47).sum()) >= 2


def test_expanded_catalog_and_larger_brick_specs():
    """Verify expanded 60+ part LDrawCatalog and larger 2x6/1x8 BRICK_SPECS."""
    cat = get_default_catalog()
    for pid in ("4162", "87079", "93273", "3660", "41769", "29119", "35789", "14719"):
        assert pid in cat.parts, f"Missing {pid} in catalog"
        entry = cat.parts[pid]
        assert np.any(entry.local_occupancy)

    # Inverted slope 3660 must have narrower bottom (open bevel at -Z, y=0) and full top (y=2)
    inv_occ = cat.parts["3660"].local_occupancy
    assert not np.all(inv_occ[:, 0, :])
    assert np.all(inv_occ[:, 2, :])

    # Wedge plate 41769 and corner tile 14719 must have non-rectangular 2D masks
    assert not np.all(cat.parts["41769"].local_occupancy)
    assert int(cat.parts["14719"].local_occupancy.sum()) == 3

    # Larger BRICK_SPECS: 2x6 (2456/3795) and 1x8 (3008/3460)
    grid_2x6 = np.full((6, 3, 2), 14, dtype=np.int32)
    bricks = greedy_merge_voxels(grid_2x6, allow_plates=True)
    assert len(bricks) == 1
    assert bricks[0].part_id == "2456"

    grid_1x8 = np.full((8, 1, 1), 4, dtype=np.int32)
    plates = greedy_merge_voxels(grid_1x8, allow_plates=True)
    assert len(plates) == 1
    assert plates[0].part_id == "3460"


def test_inverted_slopes_and_wedge_plates_zero_overlap():
    """Verify _fit_inverted_slopes and _fit_wedge_plates place parts with zero overlap."""
    from engine.part_fitter import _fit_inverted_slopes, _fit_wedge_plates

    cat = get_default_catalog()
    # 1. Inverted slope 3660 (2x3x2) on an overhanging lower bevel at y=0..2 with solid top at y=3
    grid_inv = np.full((4, 5, 4), -1, dtype=np.int32)
    grid_inv[1:3, 3:5, :] = 14
    grid_inv[1:3, 2, 1:3] = 14
    grid_inv[1:3, 0:2, 2:3] = 14
    cons_inv = grid_inv < 0
    inv_placed = _fit_inverted_slopes(grid_inv, cons_inv, cat)
    assert any(p.part_id == "3660" for p in inv_placed), f"Expected 3660, got {[p.part_id for p in inv_placed]}"

    # 2. Wedge plate 41769 (2x1x4) on an exposed 1-plate tapered wing at y=1
    grid_w = np.full((4, 2, 6), -1, dtype=np.int32)
    grid_w[1:3, 0, 1:5] = 14
    w_occ = cat.parts["41769"].local_occupancy[:, 0, :]
    grid_w[1:3, 1, 1:5] = np.where(w_occ, 14, -1)
    cons_w = grid_w < 0
    w_placed = _fit_wedge_plates(grid_w, cons_w, cat)
    assert any(p.part_id in {"41769", "41770"} for p in w_placed), f"Expected 41769/41770, got {[p.part_id for p in w_placed]}"


def test_real_debug_glb_7a424759_zero_overlap_4of4_arches_and_reduced_parts():
    """Verify 7a424759 GLB at res=24 achieves 0 overlaps, 4/4 arches, fewer 3023+3024, and <365 total bricks."""
    glb_path = PROJECT_ROOT / "debug_runs" / "20261203_140927_7a424759" / "02_intermediate.glb"
    if not glb_path.is_file():
        pytest.skip("Debug GLB fixture 7a424759 not present")

    cat = get_default_catalog()
    wheel_set = {f"{w.tire_id}.dat" for w in cat.wheels} | {f"{w.rim_id}.dat" for w in cat.wheels}

    res = glb_to_ldr(str(glb_path), resolution=24)
    non_wheel_lines = "\n".join(
        line for line in res["ldr_content"].splitlines()
        if not line.startswith("1 ") or line.split()[14] not in wheel_set
    )
    _reconstruct_grid_from_ldr(non_wheel_lines, res["stats"]["dimensions_studs"])

    pids = [
        line.split()[14][:-4]
        for line in res["ldr_content"].splitlines()
        if line.startswith("1 ")
    ]
    assert pids.count("3659") == 4
    assert (pids.count("3023") + pids.count("3024")) < 146
    assert res["stats"]["total_bricks"] < 365

    # Verify zero Trans-Black (40) leaked onto non-windscreen bricks/plates
    ws_pids = {"4176.dat", "3823.dat", "62360.dat", "2437.dat"}
    leaked_40 = [
        line for line in res["ldr_content"].splitlines()
        if line.startswith("1 ") and line.split()[1] == "40" and line.split()[14] not in ws_pids
    ]
    assert not leaked_40, f"Trans-Black (40) leaked onto non-windscreen parts: {leaked_40}"


def test_new_catalog_parts_and_large_plate_merging():
    """Verify new catalog parts (88930, 43710, 3045, 98138, 4073, 4865) and 4x6/4x4/2x10 plate merging."""
    cat = get_default_catalog()
    for pid in ("88930", "43710", "43711", "30363", "3045", "3046", "98138", "4073", "4865", "87552"):
        assert pid in cat.parts, f"Missing {pid} in catalog"
        assert np.any(cat.parts[pid].local_occupancy)

    # 3045 Double Convex corner slope has 1 top stud cell; 43710 is tapered in X and Y; 98138/4073 are (1,1,1)
    assert int(cat.parts["3045"].local_occupancy[:, 2, :].sum()) == 1
    assert not np.all(cat.parts["43710"].local_occupancy)
    assert cat.parts["98138"].local_occupancy.shape == (1, 1, 1)
    assert cat.parts["4073"].local_occupancy.shape == (1, 1, 1)

    # Large plate merging: 4x6 (3032), 4x4 (3031), 2x10 (3832)
    p_4x6 = greedy_merge_voxels(np.full((6, 1, 4), 72, dtype=np.int32), allow_plates=True)
    assert len(p_4x6) == 1 and p_4x6[0].part_id == "3032"

    p_4x4 = greedy_merge_voxels(np.full((4, 1, 4), 72, dtype=np.int32), allow_plates=True)
    assert len(p_4x4) == 1 and p_4x4[0].part_id == "3031"

    p_2x10 = greedy_merge_voxels(np.full((10, 1, 2), 72, dtype=np.int32), allow_plates=True)
    assert len(p_2x10) == 1 and p_2x10[0].part_id == "3832"


def test_trans_black_isolation_and_round_1x1_accents():
    """Verify Trans-Black (40) stays isolated to windscreens and 98138/4073 place on 4/47/71 accents."""
    from engine.part_fitter import fit_specialized_parts

    # Build a dark cabin car with sloped front windshield and exposed 4/47/71 accents
    grid = np.full((6, 8, 12), -1, dtype=np.int32)
    grid[:, 0:3, :] = 72
    grid[1:5, 3:6, 3:9] = 72  # dark cabin/windscreen region
    grid[1:5, 6:8, 6:9] = 72  # roof edge
    # Exposed headlight (47) on front +Z, taillight (4) and exhaust (71) on rear -Z
    grid[1, 2, 11] = 47
    grid[1, 2, 0] = 4
    grid[4, 1, 0] = 71

    hints = [
        {"category": "transparent", "confidence": 0.9, "view": "left", "u_center": 0.45, "v_center": 0.65, "u_span": 0.3, "v_span": 0.35},
    ]
    cat = get_default_catalog()
    fit = fit_specialized_parts(grid, semantic_hints=hints, allow_plates=True, catalog=cat)

    # Unconsumed cabin cells in fit.grid must remain solid 72, never 40
    assert not np.any(fit.grid == 40), "Trans-Black (40) must not overwrite fit.grid"
    # Placed windscreen gets color 40
    ws_parts = [p for p in fit.placements if p.part_id in {"4176", "3823", "62360", "2437"}]
    assert all(p.color_id == 40 for p in ws_parts)

    # Round 1x1 accents placed for 4, 47, 71
    round_accents = [p for p in fit.placements if p.part_id in {"98138", "4073"}]
    accent_colors = {p.color_id for p in round_accents}
    assert {4, 47, 71}.issubset(accent_colors), f"Expected round 1x1 accents for 4/47/71, got {round_accents}"

    # Verify zero overlap across all specialized + merged placements
    merged = greedy_merge_voxels(fit.grid, allow_plates=True, initial_consumed=fit.consumed)
    all_parts = fit.placements + merged
    ldr_lines = [
        f"1 {p.color_id} {p.x} {p.y} {p.z} {' '.join(str(v) for v in p.rotation_matrix)} {p.dat_filename}"
        for p in all_parts
    ]
    _reconstruct_grid_from_ldr("\n".join(ldr_lines), {"x": 6, "y_plates": 8, "z": 12})
