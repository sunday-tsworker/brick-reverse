"""Greedy 2D/3D brick merging algorithm for LEGO voxel grids."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

# LDraw units from SHARED_CONTRACT.md
STUD_LDU = 20
PLATE_LDU = 8
BRICK_HEIGHT_PLATES = 3
BRICK_LDU = BRICK_HEIGHT_PLATES * PLATE_LDU  # 24 LDU

# Standard 90-degree Y-axis rotation matrices in LDraw (a, b, c, d, e, f, g, h, i)
# All determinants = +1 (proper orthonormal rotations, no reflection).
ROT_0 = (1, 0, 0, 0, 1, 0, 0, 0, 1)      # Length along World X, Width along World Z
ROT_90 = (0, 0, 1, 0, 1, 0, -1, 0, 0)    # Length along World Z, Width along World X

# Ordered strictly largest-first:
# 2x8, 2x6, 2x4, 1x8, 2x3, 1x6, 2x2, 1x4, 1x3, 1x2, 1x1
# Format: (width_z_local, length_x_local, brick_part_id, brick_name, plate_part_id, plate_name)
BRICK_SPECS: List[Tuple[int, int, str, str, str, str]] = [
    (2, 8, "3007", "Brick 2 x 8", "3034", "Plate 2 x 8"),
    (2, 6, "2456", "Brick 2 x 6", "3795", "Plate 2 x 6"),
    (2, 4, "3001", "Brick 2 x 4", "3020", "Plate 2 x 4"),
    (1, 8, "3008", "Brick 1 x 8", "3460", "Plate 1 x 8"),
    (2, 3, "3002", "Brick 2 x 3", "3021", "Plate 2 x 3"),
    (1, 6, "3009", "Brick 1 x 6", "3666", "Plate 1 x 6"),
    (2, 2, "3003", "Brick 2 x 2", "3022", "Plate 2 x 2"),
    (1, 4, "3010", "Brick 1 x 4", "3710", "Plate 1 x 4"),
    (1, 3, "3622", "Brick 1 x 3", "3623", "Plate 1 x 3"),
    (1, 2, "3004", "Brick 1 x 2", "3023", "Plate 1 x 2"),
    (1, 1, "3005", "Brick 1 x 1", "3024", "Plate 1 x 1"),
]

# Large plate-only sizes (used on is_plate=True layers before 2x8 fallback)
PLATE_ONLY_SPECS: List[Tuple[int, int, str, str, str, str]] = [
    (4, 6, "", "", "3032", "Plate 4 x 6"),
    (2, 10, "", "", "3832", "Plate 2 x 10"),
    (4, 4, "", "", "3031", "Plate 4 x 4"),
]


@dataclass(frozen=True)
class BrickPlacement:
    """Represents a single placed LEGO brick or plate in LDraw coordinates."""

    part_id: str  # e.g., "3001" (without .dat, matching SHARED_CONTRACT.md BOM & Type 1)
    part_name: str
    color_id: int
    x: float
    y: float
    z: float
    rotation_matrix: Tuple[int, int, int, int, int, int, int, int, int]
    grid_pos: Tuple[int, int, int]
    span: Tuple[int, int, int]  # (span_x_studs, span_y_plates, span_z_studs)

    @property
    def dat_filename(self) -> str:
        return f"{self.part_id}.dat"


def _compute_valid_slice_mask(
    grid: np.ndarray,
    consumed: np.ndarray,
    iy: int,
    span_y: int,
) -> np.ndarray:
    """
    Return a (nx, nz) int32 mask where each cell holds its uniform color_id >= 0
    if all `span_y` layers in [iy, iy + span_y) are unconsumed and share that color,
    or -1 otherwise.
    """
    slice_colors = grid[:, iy : iy + span_y, :]
    slice_consumed = consumed[:, iy : iy + span_y, :]
    base_colors = slice_colors[:, 0, :]
    valid = (
        (base_colors >= 0)
        & (~np.any(slice_consumed, axis=1))
        & np.all(slice_colors == base_colors[:, np.newaxis, :], axis=1)
    )
    return np.where(valid, base_colors, -1).astype(np.int32)


def _count_3d_orphans(
    grid: np.ndarray,
    consumed: np.ndarray,
    ix0: int,
    iy0: int,
    iz0: int,
    span_x: int,
    span_y: int,
    span_z: int,
    color_id: int,
) -> int:
    """
    Count unconsumed perimeter voxels of `color_id` across layers [iy0, iy0 + span_y)
    that would lose their last remaining same-color horizontal neighbor if the
    candidate box [ix0:ix0+span_x, iy0:iy0+span_y, iz0:iz0+span_z] is consumed.
    """
    nx, _, nz = grid.shape
    ix1 = ix0 + span_x
    iz1 = iz0 + span_z

    border_coords: List[Tuple[int, int]] = []
    if iz0 - 1 >= 0:
        border_coords.extend((x, iz0 - 1) for x in range(ix0, ix1))
    if iz1 < nz:
        border_coords.extend((x, iz1) for x in range(ix0, ix1))
    if ix0 - 1 >= 0:
        border_coords.extend((ix0 - 1, z) for z in range(iz0, iz1))
    if ix1 < nx:
        border_coords.extend((ix1, z) for z in range(iz0, iz1))

    orphans = 0
    for y in range(iy0, iy0 + span_y):
        for cx, cz in border_coords:
            if consumed[cx, y, cz] or grid[cx, y, cz] != color_id:
                continue
            has_other = (
                (cx - 1 >= 0 and not (ix0 <= cx - 1 < ix1 and iz0 <= cz < iz1)
                 and not consumed[cx - 1, y, cz] and grid[cx - 1, y, cz] == color_id)
                or (cx + 1 < nx and not (ix0 <= cx + 1 < ix1 and iz0 <= cz < iz1)
                    and not consumed[cx + 1, y, cz] and grid[cx + 1, y, cz] == color_id)
                or (cz - 1 >= 0 and not (ix0 <= cx < ix1 and iz0 <= cz - 1 < iz1)
                    and not consumed[cx, y, cz - 1] and grid[cx, y, cz - 1] == color_id)
                or (cz + 1 < nz and not (ix0 <= cx < ix1 and iz0 <= cz + 1 < iz1)
                    and not consumed[cx, y, cz + 1] and grid[cx, y, cz + 1] == color_id)
            )
            if not has_other:
                orphans += 1
    return orphans


def _greedy_merge_slice(
    grid: np.ndarray,
    consumed: np.ndarray,
    iy: int,
    span_y: int,
    is_plate: bool,
    y_ldu_override: Optional[float] = None,
    specs: Sequence[Tuple[int, int, str, str, str, str]] = BRICK_SPECS,
    max_orphans: Optional[int] = None,
) -> List[BrickPlacement]:
    """
    Greedily merge unconsumed voxels starting at layer `iy` with vertical thickness `span_y`
    into standard LEGO parts ordered from largest footprint to smallest.

    When `max_orphans` is provided, candidate placements creating more than `max_orphans`
    isolated 1x1 perimeter neighbors across [iy, iy + span_y) are deferred so larger
    adjacent runs (e.g. 1x3 + 1x2 instead of 1x4 + 1x1) or plates can claim them.
    """
    nx, _, nz = grid.shape
    placements: List[BrickPlacement] = []
    valid_mask = _compute_valid_slice_mask(grid, consumed, iy, span_y)
    if not np.any(valid_mask >= 0):
        return placements

    # Alternate preferred orientation across layers so brick seams interlock naturally.
    prefer_rotated = (iy % 2) == 1
    y_ldu = y_ldu_override if y_ldu_override is not None else float(-(iy + span_y) * PLATE_LDU)

    for width_w, length_l, brick_id, brick_name, plate_id, plate_name in specs:
        part_id = plate_id if is_plate else brick_id
        part_name = plate_name if is_plate else brick_name

        if length_l == width_w:
            orientations = [(length_l, width_w, ROT_0)]
        elif prefer_rotated:
            orientations = [(width_w, length_l, ROT_90), (length_l, width_w, ROT_0)]
        else:
            orientations = [(length_l, width_w, ROT_0), (width_w, length_l, ROT_90)]

        for ix in range(nx):
            for iz in range(nz):
                color_id = int(valid_mask[ix, iz])
                if color_id < 0:
                    continue

                for span_x, span_z, rot_mat in orientations:
                    if ix + span_x > nx or iz + span_z > nz:
                        continue
                    if not np.all(valid_mask[ix : ix + span_x, iz : iz + span_z] == color_id):
                        continue
                    if max_orphans is not None:
                        if _count_3d_orphans(grid, consumed, ix, iy, iz, span_x, span_y, span_z, color_id) > max_orphans:
                            continue

                    valid_mask[ix : ix + span_x, iz : iz + span_z] = -1
                    consumed[ix : ix + span_x, iy : iy + span_y, iz : iz + span_z] = True
                    placements.append(
                        BrickPlacement(
                            part_id=part_id,
                            part_name=part_name,
                            color_id=color_id,
                            x=float((ix + span_x / 2.0 - nx / 2.0) * STUD_LDU),
                            y=y_ldu,
                            z=float((iz + span_z / 2.0 - nz / 2.0) * STUD_LDU),
                            rotation_matrix=rot_mat,
                            grid_pos=(ix, iy, iz),
                            span=(span_x, span_y, span_z),
                        )
                    )
                    break

    return placements


def greedy_merge_voxels(
    voxel_grid: np.ndarray,
    allow_plates: bool = True,
    initial_consumed: Optional[np.ndarray] = None,
) -> List[BrickPlacement]:
    """
    Merge a 3D LEGO voxel grid (nx, ny, nz) into standard LEGO bricks and plates.

    Empty voxels must be < 0 (e.g. -1), occupied voxels must hold LDraw color IDs >= 0.
    Prioritizes larger parts first:
      2x4 (3001.dat), 2x3 (3002.dat), 2x2 (3003.dat),
      1x4 (3010.dat), 1x3 (3622.dat), 1x2 (3004.dat), 1x1 (3005.dat).

    When `allow_plates=True` (default, matching 20:8:20 plate resolution):
      - Aligns 3-plate brick bands (iy = 0, 3, 6, ...) first so large solid cores and flat
        slabs merge cleanly into 2x4..1x2 Bricks without staggered layer fragmentation, then
        captures unaligned 3-plate stacks and orphan-aware horizontal Plates (3020..3023)
        before emitting any remaining 1x1 bricks (3005) and 1x1 plates (3024).
    When `allow_plates=False`:
      - Each Y layer is treated as a full 24-LDU brick layer and merged strictly into Bricks (3001..3005).
    """
    grid = np.asarray(voxel_grid, dtype=np.int32)
    if grid.ndim != 3:
        raise ValueError(f"Expected 3D voxel grid, got shape {grid.shape}")

    nx, ny, nz = grid.shape
    if nx == 0 or ny == 0 or nz == 0:
        return []

    consumed = (grid < 0) if initial_consumed is None else (np.asarray(initial_consumed, dtype=bool) | (grid < 0))
    placements: List[BrickPlacement] = []
    specs_ge1x2 = BRICK_SPECS[:-1]
    plate_specs_ge1x2 = PLATE_ONLY_SPECS + specs_ge1x2
    specs_ge2x2 = BRICK_SPECS[:3]
    specs_1x1 = BRICK_SPECS[-1:]

    if allow_plates:
        brick_max_iy = ny - BRICK_HEIGHT_PLATES + 1
        # 1. Aligned 3-plate bands (0, 3, 6, ...) with zero-orphan >=1x2 bricks
        for iy in range(0, brick_max_iy, BRICK_HEIGHT_PLATES):
            placements.extend(
                _greedy_merge_slice(grid, consumed, iy, BRICK_HEIGHT_PLATES, False, specs=specs_ge1x2, max_orphans=0)
            )
        # 2. Remaining unaligned 3-plate stacks with zero-orphan >=1x2 bricks
        for iy in range(brick_max_iy):
            placements.extend(
                _greedy_merge_slice(grid, consumed, iy, BRICK_HEIGHT_PLATES, False, specs=specs_ge1x2, max_orphans=0)
            )
        # 3. Large >=2x2 bricks on aligned bands (curved core/shell transitions)
        for iy in range(0, brick_max_iy, BRICK_HEIGHT_PLATES):
            placements.extend(
                _greedy_merge_slice(grid, consumed, iy, BRICK_HEIGHT_PLATES, False, specs=specs_ge2x2, max_orphans=None)
            )
        # 4. Remaining >=1x2 bricks on aligned bands creating at most 1 perimeter orphan
        for iy in range(0, brick_max_iy, BRICK_HEIGHT_PLATES):
            placements.extend(
                _greedy_merge_slice(grid, consumed, iy, BRICK_HEIGHT_PLATES, False, specs=specs_ge1x2, max_orphans=1)
            )
        # 5. Clean horizontal Plates >=1x2 that introduce zero orphans
        for iy in range(ny):
            placements.extend(
                _greedy_merge_slice(grid, consumed, iy, 1, True, specs=plate_specs_ge1x2, max_orphans=0)
            )
        # 6. Remaining vertical 3-plate stacks into Bricks >=1x2 before fragmenting into orphan plates
        for iy in range(brick_max_iy):
            placements.extend(
                _greedy_merge_slice(grid, consumed, iy, BRICK_HEIGHT_PLATES, False, specs=specs_ge1x2, max_orphans=None)
            )
        # 7. Remaining single-plate layers into Plates >=1x2 (any orphan count)
        for iy in range(ny):
            placements.extend(
                _greedy_merge_slice(grid, consumed, iy, 1, True, specs=plate_specs_ge1x2, max_orphans=None)
            )
        # 8. Remaining vertical 3-plate 1x1 columns into 1x1 Bricks (3005)
        for iy in range(brick_max_iy):
            placements.extend(
                _greedy_merge_slice(grid, consumed, iy, BRICK_HEIGHT_PLATES, False, specs=specs_1x1, max_orphans=None)
            )
        # 9. Remaining single voxels into 1x1 Plates (3024)
        for iy in range(ny):
            placements.extend(
                _greedy_merge_slice(grid, consumed, iy, 1, True, specs=specs_1x1, max_orphans=None)
            )
    else:
        for iy in range(ny):
            y_ldu = float(-(iy + 1) * BRICK_LDU)
            for specs, max_orph in ((specs_ge1x2, 0), (specs_ge1x2, None), (specs_1x1, None)):
                placements.extend(
                    _greedy_merge_slice(
                        grid,
                        consumed,
                        iy,
                        1,
                        False,
                        y_ldu_override=y_ldu,
                        specs=specs,
                        max_orphans=max_orph,
                    )
                )

    return placements
