"""Brick Reverse AI - Computational Geometry LEGO Conversion Engine."""

from .greedy_mesher import BrickPlacement, greedy_merge_voxels
from .ldraw_exporter import build_bom, export_bricks_to_ldr, format_ldr_line, glb_to_ldr
from .voxelizer import (
    LEGO_COLOR_NAMES,
    LEGO_PALETTE,
    VoxelizationResult,
    ciede2000_distance,
    map_rgb_to_lego_color,
    rgb_to_lab,
    voxelize_mesh,
)

__all__ = [
    "BrickPlacement",
    "LEGO_COLOR_NAMES",
    "LEGO_PALETTE",
    "VoxelizationResult",
    "build_bom",
    "ciede2000_distance",
    "export_bricks_to_ldr",
    "format_ldr_line",
    "glb_to_ldr",
    "greedy_merge_voxels",
    "map_rgb_to_lego_color",
    "rgb_to_lab",
    "voxelize_mesh",
]
