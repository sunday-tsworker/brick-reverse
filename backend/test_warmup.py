"""Offline unit tests for the preload warm-up (BRICK_PRELOAD_WARMUP). All models are fakes."""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace
from typing import List

import pytest

import backend.main as backend_main


@pytest.fixture(autouse=True)
def restore_preload_state():
    yield
    backend_main._PRELOAD_DONE.set()


def _modules(calls: List[str], warm_fail: bool = False):
    def _rec(name):
        def _inner(*a, **k):
            calls.append(name)
            return (object(), object())

        return _inner

    def _warm(*a, **k):
        calls.append("warmup_triposr")
        if warm_fail:
            raise RuntimeError("boom")
        return 0.0

    def _detect(paths, views=None):
        calls.append("warmup_seg")
        assert len(paths) == 1 and views == ["front"]
        return []

    mesh = SimpleNamespace(
        LOCAL_TRIPOSR_DEFAULT_MODEL="m",
        LOCAL_TRIPOSR_DEFAULT_CHUNK_SIZE=8192,
        _select_local_device=lambda _t: "cpu",
        _get_local_triposr_pipeline=_rec("triposr"),
        warmup_local_triposr=_warm,
    )
    seg = SimpleNamespace(
        DEFAULT_CLIPSEG_MODEL="c",
        _load_clipseg_pipeline=_rec("clipseg"),
        detect_lego_semantic_regions=_detect,
    )
    vm = SimpleNamespace(
        DEFAULT_DINOV2_MODEL="d",
        DEFAULT_SAM_MODEL="s",
        _select_device=lambda _t: "cpu",
        _load_dinov2=_rec("dinov2"),
        _load_sam=_rec("sam"),
        build_or_load_ldraw_reference_index=_rec("index"),
    )
    return {"mesh_generator": mesh, "part_segmenter": seg, "visual_matcher": vm}


def _setup(monkeypatch, calls, provider="local", warm_fail=False):
    monkeypatch.setenv("MOCK_MODE", "false")
    monkeypatch.setenv("AI_3D_PROVIDER", provider)
    monkeypatch.setitem(sys.modules, "torch", object())
    monkeypatch.setattr(
        backend_main, "_load_ai_pipeline_module", _modules(calls, warm_fail).get
    )
    backend_main._PRELOAD_DONE.clear()


def test_warmup_runs_after_loading_when_enabled(monkeypatch):
    calls: List[str] = []
    monkeypatch.setenv("BRICK_PRELOAD_WARMUP", "1")
    _setup(monkeypatch, calls)
    backend_main._preload_models()
    assert "warmup_triposr" in calls and "warmup_seg" in calls
    assert calls.index("warmup_triposr") > calls.index("clipseg")
    assert backend_main._PRELOAD_DONE.is_set()


def test_warmup_off_by_default(monkeypatch):
    calls: List[str] = []
    monkeypatch.delenv("BRICK_PRELOAD_WARMUP", raising=False)
    _setup(monkeypatch, calls)
    backend_main._preload_models()
    assert "warmup_triposr" not in calls and "warmup_seg" not in calls
    assert "triposr" in calls
    assert backend_main._PRELOAD_DONE.is_set()


def test_warmup_skipped_when_provider_not_local(monkeypatch):
    calls: List[str] = []
    monkeypatch.setenv("BRICK_PRELOAD_WARMUP", "1")
    _setup(monkeypatch, calls, provider="tripo3d")
    backend_main._preload_models()
    assert "warmup_triposr" not in calls and "warmup_seg" not in calls


def test_warmup_failure_logged_and_event_still_set(monkeypatch, caplog):
    calls: List[str] = []
    monkeypatch.setenv("BRICK_PRELOAD_WARMUP", "1")
    _setup(monkeypatch, calls, warm_fail=True)
    with caplog.at_level(logging.WARNING, logger=backend_main.logger.name):
        backend_main._preload_models()
    assert backend_main._PRELOAD_DONE.is_set()
    assert "warmup_seg" in calls  # later warm-up steps still run
    assert any("warm-up TripoSR" in r.getMessage() for r in caplog.records)


def test_mock_mode_loads_and_warms_nothing(monkeypatch):
    monkeypatch.setenv("MOCK_MODE", "true")
    monkeypatch.setattr(
        backend_main,
        "_load_ai_pipeline_module",
        lambda name: pytest.fail("must not load modules in MOCK_MODE"),
    )
    assert backend_main._start_model_preload() is None
    assert backend_main._PRELOAD_DONE.is_set()


def test_warmup_segmentation_uses_real_synthetic_image(monkeypatch):
    seen = {}

    def detect(paths, views=None):
        from PIL import Image

        with Image.open(paths[0]) as im:
            seen["size"] = im.size
        return []

    backend_main._warmup_segmentation(SimpleNamespace(detect_lego_semantic_regions=detect))
    assert seen["size"] == (240, 160)
