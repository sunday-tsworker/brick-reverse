"""Offline tests for the opt-in stage cache (ai-pipeline/stage_cache.py) and its hooks in backend/main.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "ai-pipeline")):
    if p not in sys.path:
        sys.path.insert(0, p)

import backend.main as bm  # noqa: E402
import stage_cache as sc  # noqa: E402


def _img(tmp_path: Path, name: str, value: int) -> Path:
    p = tmp_path / name
    p.write_bytes(bytes([value]) * 64)
    return p


def _glb(path: str) -> str:
    box = trimesh.creation.box(extents=[2.0, 1.0, 1.0])
    colors = np.tile(np.array([201, 26, 9, 255], dtype=np.uint8), (len(box.vertices), 1))
    box.visual = trimesh.visual.ColorVisuals(vertex_colors=colors)
    box.export(path)
    return path


@pytest.fixture()
def cache_env(tmp_path, monkeypatch):
    monkeypatch.setenv("BRICK_STAGE_CACHE", "1")
    monkeypatch.setenv("BRICK_STAGE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("MOCK_MODE", "false")
    return tmp_path


def test_disabled_by_default_and_dir_override(monkeypatch, tmp_path):
    monkeypatch.delenv("BRICK_STAGE_CACHE", raising=False)
    assert not sc.is_enabled()
    monkeypatch.setenv("BRICK_STAGE_CACHE_DIR", str(tmp_path / "x"))
    assert sc.cache_dir() == tmp_path / "x"
    monkeypatch.delenv("BRICK_STAGE_CACHE_DIR")
    assert sc.cache_dir() == Path.home() / ".cache" / "brick-reverse-ai" / "stage_cache"


def test_keys_change_with_image_views_env_and_code(monkeypatch, tmp_path):
    a, b = _img(tmp_path, "a.png", 1), _img(tmp_path, "b.png", 2)
    monkeypatch.delenv("LOCAL_3D_MC_RESOLUTION", raising=False)
    k = sc.mesh_key([a], ["front"])
    assert k == sc.mesh_key([a], ["front"])
    assert k != sc.mesh_key([b], ["front"])
    assert k != sc.mesh_key([a], ["back"])
    monkeypatch.setenv("LOCAL_3D_MC_RESOLUTION", "128")
    assert k != sc.mesh_key([a], ["front"])
    # hints key reacts to recognition env, mesh key does not
    monkeypatch.delenv("PART_POOL_PRIOR", raising=False)
    mk, hk = sc.mesh_key([a], None), sc.hints_key([a], None)
    monkeypatch.setenv("PART_POOL_PRIOR", "0")
    assert sc.mesh_key([a], None) == mk and sc.hints_key([a], None) != hk
    # code version change invalidates
    monkeypatch.setattr(sc, "code_version", lambda files: "other")
    assert sc.hints_key([a], None) != sc.make_key("hints", [a], None, (), (), "")


def test_pool_signature_changes_hints_key(monkeypatch, tmp_path):
    a = _img(tmp_path, "a.png", 1)
    monkeypatch.setattr(sc, "pool_signature", lambda: "sig1")
    k1 = sc.hints_key([a], None)
    monkeypatch.setattr(sc, "pool_signature", lambda: "sig2")
    assert sc.hints_key([a], None) != k1


def test_mesh_and_hints_roundtrip_and_clear(cache_env):
    src = Path(_glb(str(cache_env / "m.glb")))
    assert not sc.get_mesh("k", cache_env / "out.glb")
    sc.put_mesh("k", src)
    assert sc.get_mesh("k", cache_env / "o" / "out.glb")
    assert (cache_env / "o" / "out.glb").read_bytes() == src.read_bytes()
    assert sc.get_hints("h") is None
    sc.put_hints("h", [{"category": "tile"}])
    assert sc.get_hints("h") == [{"category": "tile"}]
    assert sc.clear() == 2
    assert sc.get_hints("h") is None and not sc.get_mesh("k", cache_env / "o2.glb")


def _run(tmp_path, tag):
    imgs = [_img(tmp_path, "in.png", 7)]
    out = tmp_path / f"{tag}.glb"
    res = bm._run_conversion_pipeline(imgs, out, tmp_path / f"{tag}.ldr", 16, True, ["front"])
    return res


def test_pipeline_hits_cache_on_second_run_and_misses_after_env_change(cache_env, monkeypatch):
    calls = {"mesh": 0, "hints": 0}

    def fake_mesh(paths, out, views=None):
        calls["mesh"] += 1
        return _glb(str(out))

    def fake_hints(paths, views=None):
        calls["hints"] += 1
        return [{"category": "tile", "view": "front", "u_center": 0.5, "v_center": 0.5,
                 "u_span": 0.2, "v_span": 0.2, "confidence": 0.9}]

    monkeypatch.setattr(bm, "image_to_glb", fake_mesh)
    monkeypatch.setattr(bm, "_detect_semantic_hints_safely", fake_hints)
    r1 = _run(cache_env, "a")
    assert calls == {"mesh": 1, "hints": 1}
    r2 = _run(cache_env, "b")
    assert calls == {"mesh": 1, "hints": 1}  # both stages served from cache
    assert r1["result"]["bom"] == r2["result"]["bom"]
    # mesh env change invalidates only the mesh; hints env change only the hints
    monkeypatch.setenv("LOCAL_3D_MC_RESOLUTION", "99")
    _run(cache_env, "c")
    assert calls == {"mesh": 2, "hints": 1}
    monkeypatch.setenv("PART_POOL_PRIOR", "0")
    _run(cache_env, "d")
    assert calls == {"mesh": 2, "hints": 2}
    # clear() invalidates everything
    sc.clear()
    _run(cache_env, "e")
    assert calls == {"mesh": 3, "hints": 3}


def test_pipeline_ignores_cache_when_disabled(cache_env, monkeypatch):
    monkeypatch.delenv("BRICK_STAGE_CACHE")
    calls = {"mesh": 0}

    def fake_mesh(paths, out, views=None):
        calls["mesh"] += 1
        return _glb(str(out))

    monkeypatch.setattr(bm, "image_to_glb", fake_mesh)
    monkeypatch.setattr(bm, "_detect_semantic_hints_safely", lambda p, views=None: None)
    _run(cache_env, "a")
    _run(cache_env, "b")
    assert calls["mesh"] == 2
    assert not (cache_env / "cache").exists()
