"""Brickognize client + recognizer tests. HTTP is mocked; no network."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import brickognize_client as bc  # noqa: E402
import external_recognizer as er  # noqa: E402
import part_segmenter as ps  # noqa: E402


class _Resp:
    def __init__(self, code=200, body=None):
        self.status_code = code
        self._body = body if body is not None else {"items": []}

    def json(self):
        return self._body


def _png(color=(200, 30, 30), size=(80, 80)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _setup(monkeypatch, tmp_path):
    monkeypatch.setattr(bc, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setenv("BRICKOGNIZE_MAX_RPS", "1000")
    monkeypatch.setattr(bc.time, "sleep", lambda s: None)


def test_client_cache_and_retry(monkeypatch, tmp_path):
    import requests

    _setup(monkeypatch, tmp_path)
    calls = []

    def fake_post(url, **kw):
        calls.append(url)
        if len(calls) == 1:
            return _Resp(503)
        return _Resp(200, {"items": [{"id": "3001", "score": 0.9, "extra": 1}]})

    monkeypatch.setattr(requests, "post", fake_post)
    data = _png()
    r1 = bc.predict_parts(data)[0]
    assert r1["items"][0]["id"] == "3001" and len(calls) == 2
    r2 = bc.predict_parts(data)[0]  # cache hit, no new request
    assert r2 == r1 and len(calls) == 2


def test_client_fail_soft_on_http_error_and_exception(monkeypatch, tmp_path):
    import requests

    _setup(monkeypatch, tmp_path)
    monkeypatch.setattr(requests, "post", lambda url, **kw: _Resp(404))
    assert bc.predict_parts(_png(size=(30, 30))) == [None]

    def boom(url, **kw):
        raise requests.exceptions.Timeout()

    monkeypatch.setattr(requests, "post", boom)
    assert bc.predict_parts([_png(size=(31, 31)), _png(size=(32, 32))]) == [None, None]


def test_id_mapping_identity_requires_ldraw_file():
    assert er.to_ldraw_id("3001") in {"3001"} or er._bricklink_to_ldraw is not None
    assert er.to_ldraw_id("zzz-not-a-part") is None


def test_plausibility_rejects_oversized_footprint():
    small = {"view": "front", "u_span": 0.1, "v_span": 0.1}
    big = {"view": "right", "u_span": 0.5, "v_span": 0.5}
    # 3001 = Brick 2 x 4 : footprint 4 long
    assert not er.is_plausible("3001", small)
    assert er.is_plausible("3001", big)
    assert er.is_plausible("not_a_known_part_id", small)  # unknown size: not rejected


def test_fuse_accepts_agreement_and_keeps_uncertain_on_disagreement():
    hint = {
        "matched_part_id": None, "uncertain": True, "visual_similarity": 0.5,
        "candidates": [{"part_id": "3001", "score": 0.55}, {"part_id": "3002", "score": 0.54}],
    }
    out = er.fuse(hint, [{"part_id": "3001", "score": 0.9}], 0.6, 0.6, 0.05)
    assert out["matched_part_id"] == "3001" and out["uncertain"] is False and out["source"] == "fused"
    assert out["candidates"][0]["part_id"] == "3001"
    # weak Brickognize answer: hint stays DINOv2
    out2 = er.fuse(hint, [{"part_id": "3001", "score": 0.3}], 0.6, 0.6, 0.05)
    assert out2["uncertain"] is True and out2["source"] == "dinov2" and out2["candidates"] == hint["candidates"]
    # tie -> margin fails -> stays uncertain
    tie = {"matched_part_id": None, "uncertain": True,
           "candidates": [{"part_id": "3001", "score": 0.5}, {"part_id": "3002", "score": 0.5}]}
    out3 = er.fuse(tie, [{"part_id": "3001", "score": 0.9}, {"part_id": "3002", "score": 0.9}], 0.6, 0.6, 0.05)
    assert out3["uncertain"] is True and out3["matched_part_id"] is None


def test_crop_region_skips_small_and_returns_png():
    img = Image.new("RGB", (400, 300), (255, 255, 255))
    for x in range(100, 300):
        for y in range(100, 200):
            img.putpixel((x, y), (200, 0, 0))
    big = {"u_center": 0.5, "v_center": 0.5, "u_span": 0.5, "v_span": 0.6}
    tiny = {"u_center": 0.5, "v_center": 0.5, "u_span": 0.03, "v_span": 0.03}
    data = er.crop_region(img, big, ps._compute_tight_foreground_bbox)
    assert data and Image.open(io.BytesIO(data)).size == (256, 256)
    assert er.crop_region(img, tiny, ps._compute_tight_foreground_bbox) is None


def test_refine_hints_with_mocked_client_and_failure(monkeypatch, tmp_path):
    img_path = tmp_path / "a.png"
    img = Image.new("RGB", (400, 300), (255, 255, 255))
    arr = np.asarray(img).copy()
    arr[100:200, 100:300] = (200, 0, 0)
    Image.fromarray(arr).save(img_path)
    hint = {
        "category": "plate", "view": "right", "u_center": 0.5, "v_center": 0.5, "u_span": 0.5, "v_span": 0.6,
        "area_ratio": 0.2, "uncertain": True, "matched_part_id": None, "visual_similarity": 0.5,
        "candidates": [{"part_id": "3001", "score": 0.55}, {"part_id": "3002", "score": 0.5}],
    }
    monkeypatch.setattr(bc, "predict_parts", lambda imgs, **kw: [{"items": [{"id": "3001", "score": 0.95}]} for _ in imgs])
    stats = {}
    out = er.refine_hints([dict(hint)], [str(img_path)], ["right"], ps._compute_tight_foreground_bbox, ps._normalize_view_label, stats)
    assert out[0]["matched_part_id"] == "3001" and out[0]["uncertain"] is False
    assert stats["crops"] == 1 and stats["newly_accepted"] == 1
    # failure: client returns None -> hints unchanged
    monkeypatch.setattr(bc, "predict_parts", lambda imgs, **kw: [None for _ in imgs])
    out2 = er.refine_hints([dict(hint)], [str(img_path)], ["right"], ps._compute_tight_foreground_bbox, ps._normalize_view_label)
    assert out2[0] == hint


def test_hook_is_off_by_default_and_fail_soft(monkeypatch):
    base = [{"category": "plate", "view": "right", "uncertain": True}]
    monkeypatch.setattr(ps, "_detect_lego_semantic_regions_impl", lambda p, v=None: [dict(h) for h in base])
    monkeypatch.delenv("BRICK_USE_BRICKOGNIZE", raising=False)
    monkeypatch.setattr(er, "refine_hints", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not run")))
    assert ps.detect_lego_semantic_regions(["x.png"], ["right"]) == base
    monkeypatch.setenv("BRICK_USE_BRICKOGNIZE", "true")
    monkeypatch.setattr(er, "refine_hints", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("net down")))
    assert ps.detect_lego_semantic_regions(["x.png"], ["right"]) == base
