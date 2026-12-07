"""Tests for width snapping of elongated vehicle-like meshes in engine.voxelizer."""
from pathlib import Path

import numpy as np
import pytest
import trimesh

from engine.voxelizer import voxelize_mesh


def _box_obj(path: Path, ex: float, ey: float, ez: float) -> str:
    mesh = trimesh.creation.box(extents=(ex, ey, ez))
    mesh.export(str(path))
    return str(path)


def _occupied_dims(grid: np.ndarray):
    occ = grid >= 0
    xs, ys, zs = np.where(occ)
    return (
        int(xs.max() - xs.min() + 1),
        int(ys.max() - ys.min() + 1),
        int(zs.max() - zs.min() + 1),
    )


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("BRICK_TARGET_WIDTH_STUDS", raising=False)
    monkeypatch.delenv("BRICK_DISABLE_WIDTH_SNAP", raising=False)


def test_elongated_box_snapped_to_8_studs(tmp_path):
    # 14 : 8 : 24 stud-like proportions, long axis Z, low height
    path = _box_obj(tmp_path / "car.obj", 14.0, 4.0, 24.0)
    res = voxelize_mesh(path, resolution=24)
    nx, _, nz = res.grid.shape
    assert nz == 24
    assert nx == 8
    assert _occupied_dims(res.grid)[0] == 8


def test_short_length_uses_6_studs(tmp_path):
    path = _box_obj(tmp_path / "car.obj", 9.0, 4.0, 16.0)
    res = voxelize_mesh(path, resolution=16)
    assert res.grid.shape[0] == 6
    assert res.grid.shape[2] == 16


def test_cube_is_noop(tmp_path):
    path = _box_obj(tmp_path / "cube.obj", 10.0, 10.0, 10.0)
    assert voxelize_mesh(path, resolution=24).grid.shape[0] == 24


def test_tall_building_is_noop(tmp_path):
    # Elongated footprint but tall: not a vehicle
    path = _box_obj(tmp_path / "tower.obj", 10.0, 30.0, 20.0)
    assert voxelize_mesh(path, resolution=24).grid.shape[0] == 12


def test_narrow_mesh_not_widened(tmp_path):
    path = _box_obj(tmp_path / "thin.obj", 3.0, 4.0, 24.0)
    assert voxelize_mesh(path, resolution=24).grid.shape[0] == 3


def test_override_param(tmp_path):
    path = _box_obj(tmp_path / "car.obj", 14.0, 4.0, 24.0)
    res = voxelize_mesh(path, resolution=24, target_width_studs=6)
    assert res.grid.shape[0] == 6


def test_env_target(tmp_path, monkeypatch):
    path = _box_obj(tmp_path / "car.obj", 14.0, 4.0, 24.0)
    monkeypatch.setenv("BRICK_TARGET_WIDTH_STUDS", "6")
    assert voxelize_mesh(path, resolution=24).grid.shape[0] == 6
    # explicit parameter wins over env
    assert voxelize_mesh(path, resolution=24, target_width_studs=8).grid.shape[0] == 8


def test_kill_switch(tmp_path, monkeypatch):
    path = _box_obj(tmp_path / "car.obj", 14.0, 4.0, 24.0)
    monkeypatch.setenv("BRICK_DISABLE_WIDTH_SNAP", "1")
    assert voxelize_mesh(path, resolution=24).grid.shape[0] == 14
