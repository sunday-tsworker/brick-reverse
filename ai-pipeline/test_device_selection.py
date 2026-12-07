"""Offline tests for mesh_generator._select_local_device (fake torch module)."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mesh_generator as mg  # noqa: E402


def fake_torch(mps: bool = False, cuda: bool = False, mps_alloc_ok: bool = True):
    def empty(*_a, device=None, **_k):
        if device == "mps" and not mps_alloc_ok:
            raise RuntimeError("mps alloc failed")
        return object()

    return types.SimpleNamespace(
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps)),
        cuda=types.SimpleNamespace(is_available=lambda: cuda),
        empty=empty,
    )


@pytest.fixture(autouse=True)
def _clear_env(monkeypatch):
    monkeypatch.delenv("LOCAL_3D_DEVICE", raising=False)


@pytest.mark.parametrize(
    "mps,cuda,expected",
    [(True, True, "mps"), (True, False, "mps"), (False, True, "cuda"), (False, False, "cpu")],
)
def test_automatic_order(mps, cuda, expected):
    assert mg._select_local_device(fake_torch(mps, cuda)) == expected


def test_mps_alloc_failure_falls_through_to_cuda():
    assert mg._select_local_device(fake_torch(mps=True, cuda=True, mps_alloc_ok=False)) == "cuda"


def test_torch_without_backends_attribute():
    bare = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True))
    assert mg._select_local_device(bare) == "cuda"


def test_override_valid(monkeypatch):
    monkeypatch.setenv("LOCAL_3D_DEVICE", "CUDA")
    assert mg._select_local_device(fake_torch(mps=True, cuda=True)) == "cuda"
    monkeypatch.setenv("LOCAL_3D_DEVICE", "cpu")
    assert mg._select_local_device(fake_torch(mps=True, cuda=True)) == "cpu"


def test_override_unavailable_warns_and_falls_back(monkeypatch, caplog):
    monkeypatch.setenv("LOCAL_3D_DEVICE", "cuda")
    with caplog.at_level("WARNING"):
        assert mg._select_local_device(fake_torch(mps=True, cuda=False)) == "mps"
    assert "LOCAL_3D_DEVICE" in caplog.text


def test_override_invalid_value_warns_and_falls_back(monkeypatch, caplog):
    monkeypatch.setenv("LOCAL_3D_DEVICE", "tpu")
    with caplog.at_level("WARNING"):
        assert mg._select_local_device(fake_torch(cuda=True)) == "cuda"
    assert "tpu" in caplog.text
