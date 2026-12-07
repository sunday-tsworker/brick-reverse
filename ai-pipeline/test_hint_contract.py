"""Hint contract: producers emit the shared schema, consumers accept every optional-key combination."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import external_recognizer as er  # noqa: E402
import brickognize_client as bc  # noqa: E402
import hint_schema  # noqa: E402
import part_segmenter  # noqa: E402
from engine.hint_assembler import assemble_from_hints  # noqa: E402
from engine.ldraw_catalog import get_default_catalog  # noqa: E402
from engine.part_fitter import fit_specialized_parts  # noqa: E402

BASE = {"category": "tile", "view": "top", "u_center": 0.5, "v_center": 0.5,
        "u_span": 0.3, "v_span": 0.3, "confidence": 0.8}
OPTIONAL_SAMPLES = {
    "raw_category": "tile",
    "matched_part_id": "4162",
    "visual_similarity": 0.6,
    "area_ratio": 0.05,
    "avg_luma": 150.0,
    "lego_color_id": 14,
    "candidates": [{"part_id": "4162", "score": 0.6}, {"part_id": "87079", "score": 0.5}],
    "uncertain": False,
    "region_id": 3,
    "source": "dinov2",
}


def test_schema_accepts_base_and_all_optionals_and_rejects_bad():
    assert hint_schema.validate_hint(BASE) == []
    assert hint_schema.validate_hint({**BASE, **OPTIONAL_SAMPLES}) == []
    assert hint_schema.validate_hint({**BASE, "matched_part_id": None, "candidates": OPTIONAL_SAMPLES["candidates"], "uncertain": True}) == []
    assert any("missing required key 'view'" in e for e in hint_schema.validate_hint({k: v for k, v in BASE.items() if k != "view"}))
    assert hint_schema.validate_hint({**BASE, "u_center": "x"})
    assert hint_schema.validate_hint({**BASE, "candidates": [{"part_id": "1"}]})
    assert hint_schema.validate_hint("nope")


def test_producer_detect_regions_synthetic_matches_schema(tmp_path, monkeypatch):
    monkeypatch.setenv("ENABLE_2D_PART_TAGGING", "true")
    monkeypatch.setenv("ENABLE_VISUAL_PART_MATCHER", "false")
    monkeypatch.setattr(part_segmenter, "_load_clipseg_pipeline",
                        lambda _m: (_ for _ in ()).throw(RuntimeError("offline test")))
    back = np.full((160, 240, 3), 255, dtype=np.uint8)
    back[30:130, 40:200] = [242, 205, 55]
    back[72:84, 52:74] = [210, 28, 28]
    back[72:84, 166:188] = [210, 28, 28]
    back[92:112, 85:155] = [25, 25, 25]
    path = tmp_path / "back.png"
    Image.fromarray(back).save(path)
    hints = part_segmenter.detect_lego_semantic_regions([str(path)], views=["back"])
    assert hints
    assert hint_schema.validate_hints(hints) == []


def test_producer_external_recognizer_merge_matches_schema(tmp_path, monkeypatch):
    img = np.full((300, 400, 3), 255, dtype=np.uint8)
    img[100:200, 100:300] = (200, 0, 0)
    path = tmp_path / "a.png"
    Image.fromarray(img).save(path)
    hint = {**BASE, "category": "plate", "view": "right", "area_ratio": 0.2, "uncertain": True,
            "matched_part_id": None, "visual_similarity": 0.5, "source": "dinov2",
            "candidates": [{"part_id": "3001", "score": 0.55}, {"part_id": "3002", "score": 0.5}]}
    monkeypatch.setattr(bc, "predict_parts", lambda imgs, **kw: [{"items": [{"id": "3001", "score": 0.95}]} for _ in imgs])
    out = er.refine_hints([dict(hint)], [str(path)], ["right"],
                          part_segmenter._compute_tight_foreground_bbox, part_segmenter._normalize_view_label)
    assert out[0]["matched_part_id"] == "3001"
    assert hint_schema.validate_hints(out) == []
    # fuse with weak answer keeps a valid hint too
    assert hint_schema.validate_hint(er.fuse(hint, [{"part_id": "3001", "score": 0.3}], 0.6, 0.6, 0.05)) == []


def _combos():
    keys = list(OPTIONAL_SAMPLES)
    yield {}
    for k in keys:
        yield {k: OPTIONAL_SAMPLES[k]}
    yield dict(OPTIONAL_SAMPLES)
    # matched_part_id None with candidates (uncertain hint), with and without other keys
    yield {"matched_part_id": None, "candidates": OPTIONAL_SAMPLES["candidates"], "uncertain": True}
    yield {"matched_part_id": None, "uncertain": True, "lego_color_id": None}
    for a, b in itertools.combinations(keys, 2):
        yield {a: OPTIONAL_SAMPLES[a], b: OPTIONAL_SAMPLES[b]}


@pytest.mark.parametrize("category,view", [("tile", "top"), ("wheel", "right"), ("headlight", "front"), ("plate", "back")])
def test_consumers_accept_every_optional_key_combination(category, view):
    cat = get_default_catalog()
    grid = np.full((6, 6, 16), 14, dtype=np.int32)
    batch = []
    for extra in _combos():
        h = {**BASE, "category": category, "view": view, **extra}
        assert hint_schema.validate_hint(h) == []
        batch.append(h)
    # all combinations at once, and each alone
    consumed = grid < 0
    assemble_from_hints(grid, consumed, batch, cat)
    fit_specialized_parts(grid, semantic_hints=batch)
    for h in batch[:: max(1, len(batch) // 12)]:
        assemble_from_hints(grid, grid < 0, [dict(h)], cat)
        fit_specialized_parts(grid, semantic_hints=[dict(h)])
