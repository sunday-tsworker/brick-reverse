"""Offline tests for fs_utils.replace_with_retry."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fs_utils  # noqa: E402


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(fs_utils.time, "sleep", lambda _s: None)


def test_replace_works_normally(tmp_path):
    src, dst = tmp_path / "a.tmp", tmp_path / "a.json"
    src.write_text("x", encoding="utf-8")
    fs_utils.replace_with_retry(src, dst)
    assert dst.read_text(encoding="utf-8") == "x" and not src.exists()


def test_retries_then_succeeds(monkeypatch):
    calls = []
    real = os.replace

    def flaky(src, dst):
        calls.append((src, dst))
        if len(calls) <= 2:
            raise PermissionError("locked")
        return real(src, dst)

    monkeypatch.setattr(fs_utils.os, "replace", flaky)
    # Use real files via a tiny stand-in so the third call really succeeds.
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d) / "s", Path(d) / "d"
        src.write_text("1", encoding="utf-8")
        fs_utils.replace_with_retry(src, dst)
        assert dst.read_text(encoding="utf-8") == "1"
    assert len(calls) == 3


def test_always_failing_reraises_after_attempts(monkeypatch):
    calls = []

    def boom(src, dst):
        calls.append(1)
        raise PermissionError("locked")

    monkeypatch.setattr(fs_utils.os, "replace", boom)
    with pytest.raises(PermissionError):
        fs_utils.replace_with_retry("a", "b", attempts=4, delay=0)
    assert len(calls) == 4
