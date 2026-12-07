"""LDraw (.ldr) exporter and Bill of Materials (BOM) generator."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .greedy_mesher import BrickPlacement, greedy_merge_voxels
from .part_fitter import fit_specialized_parts
from .voxelizer import LEGO_COLOR_NAMES, voxelize_mesh


def _format_ldu(value: float) -> str:
    """Format an LDU coordinate cleanly (integers without .0, avoiding -0)."""
    rounded = round(value)
    if abs(value - rounded) < 1e-6:
        return str(int(rounded))  # int(0) avoids "-0"
    formatted = f"{value:.3f}".rstrip("0").rstrip(".")
    return "0" if formatted == "-0" else formatted


def format_ldr_line(brick: BrickPlacement) -> str:
    """Format a single BrickPlacement as an LDraw Type 1 line."""
    rot_str = " ".join(str(int(v)) for v in brick.rotation_matrix)
    return (
        f"1 {int(brick.color_id)} "
        f"{_format_ldu(brick.x)} {_format_ldu(brick.y)} {_format_ldu(brick.z)} "
        f"{rot_str} {brick.dat_filename}"
    )


def build_bom(placements: Sequence[BrickPlacement]) -> List[Dict[str, Any]]:
    """
    Aggregate a sequence of BrickPlacement items into a grouped Bill of Materials (BOM).
    Each entry matches SHARED_CONTRACT.md:
      {"part_id": str, "part_name": str, "color_id": int, "count": int}
    """
    counts: Counter[Tuple[str, str, int]] = Counter()
    for brick in placements:
        counts[(brick.part_id, brick.part_name, int(brick.color_id))] += 1

    bom: List[Dict[str, Any]] = [
        {
            "part_id": part_id,
            "part_name": part_name,
            "color_id": color_id,
            "count": count,
        }
        for (part_id, part_name, color_id), count in counts.items()
    ]
    bom.sort(key=lambda item: (-item["count"], item["part_id"], item["color_id"]))
    return bom


def export_bricks_to_ldr(
    placements: Sequence[BrickPlacement],
    grid_shape: Tuple[int, int, int],
    model_name: str = "model.ldr",
) -> Dict[str, Any]:
    """
    Convert a list of BrickPlacement objects and grid shape (nx, ny_plates, nz)
    into the SHARED_CONTRACT.md dictionary containing .ldr content, BOM, and stats.
    """
    nx, ny_plates, nz = (int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2]))

    header_lines = [
        "0 Brick Reverse AI Model",
        f"0 Name: {model_name}",
        "0 Author: Brick Reverse AI Engine",
        "0 !LDRAW_ORG Model",
        "0 // Coordinate system: -Y is UP, +X is RIGHT, +Z is FRONT, 1 stud = 20 LDU, 1 plate = 8 LDU",
    ]

    # Sort bricks bottom-to-top (Y descending toward negative) for clean build-step ordering
    ordered = sorted(
        placements,
        key=lambda b: (-b.y, b.grid_pos[0], b.grid_pos[2], b.part_id),
    )
    body_lines = [format_ldr_line(b) for b in ordered]
    ldr_content = "\n".join(header_lines + body_lines) + "\n"

    bom = build_bom(ordered)
    return {
        "ldr_content": ldr_content,
        "bom": bom,
        "stats": {
            "total_bricks": len(ordered),
            "dimensions_studs": {
                "x": nx,
                "y_plates": ny_plates,
                "z": nz,
            },
        },
    }


def glb_to_ldr(
    glb_path: str,
    resolution: int = 24,
    allow_plates: bool = True,
    semantic_hints: Optional[Sequence[Dict[str, Any]]] = None,
    enable_special_parts: bool = True,
    target_width_studs: Optional[int] = None,
) -> Dict[str, Any]:
    """
    SHARED_CONTRACT.md entry point:
    Convert a colored .glb or .obj 3D mesh into an LDraw (.ldr) model dictionary.

    Args:
        glb_path: Path to the input .glb or .obj file.
        resolution: Maximum number of studs along the larger horizontal axis (X or Z).
        allow_plates: Whether to emit 8-LDU plates and specialized surface/wheel parts.
        semantic_hints: Optional 2D semantic detections from ai-pipeline/part_segmenter.py.
        enable_special_parts: Fit open LDraw catalog parts (Wheels, Slopes, Tiles, Glass).
        target_width_studs: Optional width (studs) for elongated vehicle meshes; default auto.

    Returns:
        Dictionary matching SHARED_CONTRACT.md:
          {
              "ldr_content": str,
              "bom": [{"part_id": str, "part_name": str, "color_id": int, "count": int}],
              "stats": {
                  "total_bricks": int,
                  "dimensions_studs": {"x": int, "y_plates": int, "z": int}
              }
          }
    """
    vox_result = voxelize_mesh(
        glb_path,
        resolution=resolution,
        fill_interior=True,
        target_width_studs=target_width_studs,
    )
    if enable_special_parts and allow_plates:
        fit_result = fit_specialized_parts(
            vox_result.grid,
            semantic_hints=semantic_hints,
            allow_plates=allow_plates,
        )
        placements = fit_result.placements + greedy_merge_voxels(
            fit_result.grid,
            allow_plates=allow_plates,
            initial_consumed=fit_result.consumed,
        )
    else:
        placements = greedy_merge_voxels(vox_result.grid, allow_plates=allow_plates)

    model_name = f"{Path(glb_path).stem}.ldr"
    return export_bricks_to_ldr(
        placements=placements,
        grid_shape=vox_result.grid.shape,
        model_name=model_name,
    )


__all__ = [
    "LEGO_COLOR_NAMES",
    "build_bom",
    "export_bricks_to_ldr",
    "format_ldr_line",
    "glb_to_ldr",
]
