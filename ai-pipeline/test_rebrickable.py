"""Offline tests for the Rebrickable client, id map and part prior (fakes only, no network, no real key)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import part_id_map  # noqa: E402
import rebrickable_client as rc  # noqa: E402
import visual_matcher  # noqa: E402

FAKE_KEY = "fake-test-key-123"


class _Resp:
    def __init__(self, status=200, data=None, headers=None):
        self.status_code = status
        self._data = data if data is not None else {"results": [], "next": None}
        self.headers = headers or {}

    def json(self):
        return self._data


class _Session:
    def __init__(self, resps):
        self.resps = list(resps)
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append((url, params, headers))
        return self.resps.pop(0)


def _client(tmp_path, resps):
    sleeps = []
    sess = _Session(resps)
    c = rc.RebrickableClient(api_key=FAKE_KEY, cache_dir=tmp_path, session=sess, sleep=sleeps.append)
    return c, sess, sleeps


def test_get_caches_and_sends_auth_header(tmp_path):
    c, sess, _ = _client(tmp_path, [_Resp(data={"results": [1]})])
    assert c.get("lego/themes/", {"page_size": 5}) == {"results": [1]}
    assert c.get("lego/themes/", {"page_size": 5}) == {"results": [1]}
    assert len(sess.calls) == 1 and c.cache_hits == 1
    assert sess.calls[0][2]["Authorization"] == f"key {FAKE_KEY}"
    assert FAKE_KEY not in "".join(p.read_text(encoding='utf-8') for p in tmp_path.rglob("*.json"))


def test_429_honours_retry_after_then_succeeds(tmp_path):
    c, sess, sleeps = _client(tmp_path, [_Resp(429, headers={"Retry-After": "7"}), _Resp(data={"ok": 1})])
    assert c.get("x/") == {"ok": 1}
    assert 7.0 in sleeps


def test_repeated_429_stops(tmp_path):
    c, sess, _ = _client(tmp_path, [_Resp(429, headers={"Retry-After": "1"})] * 5)
    with pytest.raises(rc.RebrickableRateLimited):
        c.get("x/")
    assert len(sess.calls) == rc.MAX_CONSECUTIVE_429


def test_auth_error_reports_status_only(tmp_path):
    c, _, _ = _client(tmp_path, [_Resp(401)])
    with pytest.raises(rc.RebrickableAuthError) as ei:
        c.get("x/")
    assert ei.value.status == 401 and FAKE_KEY not in str(ei.value)


def test_rate_limit_spacing(tmp_path):
    t = [0.0]
    sleeps = []
    sess = _Session([_Resp(), _Resp()])
    c = rc.RebrickableClient(api_key=FAKE_KEY, cache_dir=tmp_path, session=sess, sleep=sleeps.append, clock=lambda: t[0])
    c.get("a/")
    c.get("b/")
    assert any(s >= 1.0 for s in sleeps)


def test_get_all_follows_next(tmp_path):
    c, sess, _ = _client(
        tmp_path,
        [_Resp(data={"results": [1], "next": "https://rebrickable.com/api/v3/p2"}), _Resp(data={"results": [2], "next": None})],
    )
    assert c.get_all("lego/parts/") == [1, 2]


def test_part_id_map_from_external_ids(tmp_path, monkeypatch):
    ldir = tmp_path / "parts"
    ldir.mkdir()
    (ldir / "3001.dat").write_text("0 Brick 2 x 4\n", encoding='utf-8')
    monkeypatch.setattr(part_id_map, "LDRAW_PARTS_DIR", ldir)
    monkeypatch.setattr(part_id_map, "MAP_PATH", tmp_path / "map.json")
    part_id_map.reset_cache()
    m = part_id_map.update_from_parts(
        [{"part_num": "RB1", "external_ids": {"LDraw": ["3001"], "BrickLink": ["BL9"]}}, {"part_num": "3001", "external_ids": {}}]
    )
    part_id_map.save_map(m, tmp_path / "map.json")
    part_id_map.reset_cache()
    assert part_id_map.bricklink_to_ldraw("BL9") == "3001"
    assert part_id_map.rebrickable_to_ldraw("RB1") == "3001"
    assert part_id_map.ldraw_to_rebrickable("3001") in {"RB1", "3001"}
    assert part_id_map.bricklink_to_ldraw("3001") == "3001"  # identity fallback (dat exists)
    assert part_id_map.bricklink_to_ldraw("nope") is None
    part_id_map.reset_cache()


def _write_prior(tmp_path, monkeypatch, parts):
    f = tmp_path / "prior.json"
    f.write_text(json.dumps({"parts": parts}), encoding='utf-8')
    monkeypatch.setattr(visual_matcher, "PRIOR_FILE", f)
    monkeypatch.setattr(visual_matcher, "_PRIOR_CACHE", None)


def test_prior_weight_and_pool_ids(tmp_path, monkeypatch):
    _write_prior(tmp_path, monkeypatch, {"A": {"sets": 100, "qty": 500}, "B": {"sets": 25, "qty": 30}, "C": {"sets": 50, "qty": 1}})
    monkeypatch.delenv("PART_POOL_PRIOR", raising=False)
    monkeypatch.delenv("RECOG_PRIOR_WEIGHT", raising=False)
    assert visual_matcher.get_part_prior_weight("A") == pytest.approx(0.07)
    assert visual_matcher.get_part_prior_weight("B") == pytest.approx(0.035)
    assert visual_matcher.get_part_prior_weight("ZZ") == 0.0
    monkeypatch.setenv("RECOG_PRIOR_WEIGHT", "0.1")
    assert visual_matcher.get_part_prior_weight("A") == pytest.approx(0.1)
    ldir = tmp_path / "ld"
    (ldir / "parts").mkdir(parents=True)
    for pid in ("A", "C"):
        (ldir / "parts" / f"{pid}.dat").write_text("0 x\n", encoding='utf-8')
    assert visual_matcher._prior_pool_ids(ldir) == ["A", "C"]
    monkeypatch.setenv("PART_POOL_PRIOR", "0")
    assert visual_matcher.get_part_prior_weight("A") == 0.0
    assert visual_matcher._prior_pool_ids(ldir) == []


def test_prior_missing_degrades_to_zero(tmp_path, monkeypatch):
    monkeypatch.setattr(visual_matcher, "PRIOR_FILE", tmp_path / "missing.json")
    monkeypatch.setattr(visual_matcher, "_PRIOR_CACHE", None)
    monkeypatch.delenv("PART_POOL_PRIOR", raising=False)
    assert visual_matcher.get_part_prior_weight("3001") == 0.0
