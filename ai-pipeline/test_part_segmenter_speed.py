"""Tests for CLIPSeg speed-ups and silhouette-based view-role inference (no model downloads)."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import part_segmenter as ps  # noqa: E402


# --------------------------------------------------------------------------- helpers
def _canvas(w: int = 600, h: int = 450) -> np.ndarray:
    return np.full((h, w, 3), 235, dtype=np.uint8)


def _fg_and_bbox(arr: np.ndarray):
    img = Image.fromarray(arr)
    fg, bbox = ps._compute_tight_foreground_bbox(img)
    return img, fg, bbox


def _side_car() -> np.ndarray:
    arr = _canvas()
    arr[200:320, 40:560] = (140, 200, 40)  # wide body, aspect ~4
    return arr


def _front_car() -> np.ndarray:
    arr = _canvas()
    arr[60:400, 200:400] = (140, 200, 40)  # narrow and mirror symmetric
    return arr


def _three_quarter_car() -> np.ndarray:
    arr = _canvas()
    # asymmetric parallelogram-ish blob with mid aspect (~1.3)
    for i, y in enumerate(range(80, 380)):
        x0 = 120 + int(0.35 * i)
        x1 = x0 + 280 - int(0.0 * i)
        arr[y, x0 : x1 - int(0.25 * i)] = (140, 200, 40)
    return arr


# --------------------------------------------------------------------------- view role
def test_classify_silhouette_view_families():
    for maker, expected in (
        (_side_car, "side"),
        (_front_car, "axial"),
        (_three_quarter_car, "oblique"),
    ):
        _, fg, bbox = _fg_and_bbox(maker())
        assert ps._classify_silhouette_view(fg, bbox) == expected


def test_side_silhouette_overrides_front_label():
    img, fg, bbox = _fg_and_bbox(_side_car())
    assert ps._infer_effective_view_role(img, fg, bbox, "front") == "right"
    assert ps._infer_effective_view_role(img, fg, bbox, "back") == "right"
    # a declared side label keeps its direction
    assert ps._infer_effective_view_role(img, fg, bbox, "left") == "left"


def test_front_silhouette_overrides_side_label():
    img, fg, bbox = _fg_and_bbox(_front_car())
    assert ps._infer_effective_view_role(img, fg, bbox, "right") == "front"
    assert ps._infer_effective_view_role(img, fg, bbox, "front") == "front"
    assert ps._infer_effective_view_role(img, fg, bbox, "back") == "back"


def test_rear_cue_beats_side_label_on_narrow_view():
    arr = _front_car()
    # two compact red taillights at mid height
    arr[200:230, 220:260] = (220, 20, 20)
    arr[200:230, 340:380] = (220, 20, 20)
    img, fg, bbox = _fg_and_bbox(arr)
    assert ps._infer_effective_view_role(img, fg, bbox, "right") == "back"


def test_oblique_view_is_top_regardless_of_label():
    img, fg, bbox = _fg_and_bbox(_three_quarter_car())
    for label in ("front", "back", "right", "left"):
        assert ps._infer_effective_view_role(img, fg, bbox, label) == "top"


def test_empty_foreground_keeps_declared_label():
    arr = _canvas()
    img = Image.fromarray(arr)
    fg = np.zeros(arr.shape[:2], dtype=bool)
    assert ps._infer_effective_view_role(img, fg, (0, 0, 10, 10), "left") == "left"


def test_real_debug_run_inputs_if_present():
    run = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "speed_run_e7115ec5"
    if not (run / "01_input_01.png").is_file():
        pytest.skip("debug run not available")
    expected = {1: "right", 2: "front", 3: "top"}
    for idx, role in expected.items():
        img = Image.open(run / f"01_input_0{idx}.png").convert("RGB")
        fg, bbox = ps._compute_tight_foreground_bbox(img)
        declared = {1: "right", 2: "front", 3: "back"}[idx]
        assert ps._infer_effective_view_role(img, fg, bbox, declared) == role


# --------------------------------------------------------------------------- device
def test_select_device_prefers_mps_then_cuda_then_cpu(monkeypatch):
    monkeypatch.delenv("CLIPSEG_DEVICE", raising=False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert ps._select_clipseg_device() == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert ps._select_clipseg_device() == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert ps._select_clipseg_device() == "cpu"
    monkeypatch.setenv("CLIPSEG_DEVICE", "cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert ps._select_clipseg_device() == "cpu"


def test_load_clipseg_moves_model_to_selected_device(monkeypatch):
    moved = []

    class FakeModel:
        def eval(self):
            return self

        def to(self, device):
            moved.append(device)
            return self

    fake_tf = SimpleNamespace(
        CLIPSegProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: "proc"),
        CLIPSegForImageSegmentation=SimpleNamespace(from_pretrained=lambda *a, **k: FakeModel()),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setattr(ps, "_select_clipseg_device", lambda: "mps")
    monkeypatch.setattr(ps, "_CLIPSEG_CACHE", {})
    proc, model = ps._load_clipseg_pipeline("fake/model")
    assert proc == "proc" and moved == ["mps"]


def test_load_clipseg_stays_on_cpu_when_move_fails(monkeypatch):
    class FakeModel:
        def eval(self):
            return self

        def to(self, device):
            raise RuntimeError("no device")

    fake_tf = SimpleNamespace(
        CLIPSegProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: "proc"),
        CLIPSegForImageSegmentation=SimpleNamespace(from_pretrained=lambda *a, **k: FakeModel()),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setattr(ps, "_select_clipseg_device", lambda: "cuda")
    monkeypatch.setattr(ps, "_CLIPSEG_CACHE", {})
    proc, model = ps._load_clipseg_pipeline("fake/model2")
    assert isinstance(model, FakeModel)


# --------------------------------------------------------------------------- single encode
class _FakeProcessor:
    def __init__(self):
        self.calls = []

    def __call__(self, text, images, padding, return_tensors):
        self.calls.append((len(text), len(images)))
        return {
            "input_ids": torch.zeros((len(text), 4), dtype=torch.long),
            "attention_mask": torch.ones((len(text), 4), dtype=torch.long),
            "pixel_values": torch.zeros((len(images), 3, 8, 8)),
        }


class _FakeClip:
    def __init__(self):
        self.vision_calls = []
        self.vision_model = self._vision

    def get_text_features(self, input_ids, attention_mask=None):
        # prompt i gets a constant embedding i
        emb = torch.arange(input_ids.shape[0], dtype=torch.float32).unsqueeze(1).repeat(1, 3)
        return SimpleNamespace(pooler_output=emb)

    def _vision(self, pixel_values, output_hidden_states):
        self.vision_calls.append(pixel_values.shape[0])
        hs = tuple(torch.ones((pixel_values.shape[0], 5, 3)) * k for k in range(4))
        return SimpleNamespace(hidden_states=hs)


class _FakeDecoder:
    def __call__(self, acts, cond):
        # logits (P, 6, 6) = cond value broadcast; proves per-prompt embeddings are used
        n = cond.shape[0]
        assert all(a.shape[0] == n for a in acts)
        return SimpleNamespace(logits=cond[:, :1].unsqueeze(-1).repeat(1, 6, 6))


class _FakeModel:
    extract_layers = [1, 2]

    def __init__(self):
        self.clip = _FakeClip()
        self.decoder = _FakeDecoder()
        self._p = torch.nn.Parameter(torch.zeros(1))
        self.batch_calls = 0

    def parameters(self):
        return iter([self._p])

    def __call__(self, **kw):
        self.batch_calls += 1
        n = kw["input_ids"].shape[0]
        return SimpleNamespace(logits=torch.zeros((n, 6, 6)))

    def to(self, device):
        return self


def test_clipseg_encodes_image_once_for_all_prompts():
    proc, model = _FakeProcessor(), _FakeModel()
    prompts = ["a", "b", "c", "d"]
    probs = ps._clipseg_probs(proc, model, Image.new("RGB", (32, 32)), prompts)
    assert proc.calls == [(4, 1)]  # one image for four prompts
    assert model.clip.vision_calls == [1]  # vision encoder ran once
    assert model.batch_calls == 0
    assert probs.shape == (4, 6, 6)
    expected = 1.0 / (1.0 + np.exp(-np.arange(4, dtype=np.float32)))
    np.testing.assert_allclose(probs[:, 0, 0], expected, rtol=1e-5)


def test_clipseg_falls_back_to_batched_images_when_internals_differ():
    proc, model = _FakeProcessor(), _FakeModel()
    model.clip = SimpleNamespace()  # no get_text_features -> fast path raises
    probs = ps._clipseg_probs(proc, model, Image.new("RGB", (32, 32)), ["a", "b"])
    assert model.batch_calls == 1
    assert proc.calls[-1] == (2, 2)
    assert probs.shape == (2, 6, 6)
    np.testing.assert_allclose(probs, 0.5)


def test_detect_regions_uses_single_encode_and_keeps_output_format(tmp_path, monkeypatch):
    img_path = tmp_path / "side.png"
    Image.fromarray(_side_car()).save(img_path)

    seen = {}

    def fake_probs(processor, model, img, prompts):
        seen["n_prompts"] = len(prompts)
        maps = np.zeros((len(prompts), 32, 32), dtype=np.float32)
        maps[0, 20:28, 4:12] = 0.9  # wheel prompt blob
        return maps

    monkeypatch.setenv("ENABLE_2D_PART_TAGGING", "true")
    monkeypatch.setattr(ps, "_load_clipseg_pipeline", lambda model_id: ("proc", "model"))
    monkeypatch.setattr(ps, "_clipseg_probs", fake_probs)
    monkeypatch.setitem(sys.modules, "ai_pipeline.visual_matcher", SimpleNamespace())

    out = ps.detect_lego_semantic_regions([str(img_path)], views=["front"])
    assert seen["n_prompts"] == sum(len(spec[1]) for spec in ps._SEMANTIC_PROMPT_SPECS)
    wheels = [d for d in out if d["category"] == "wheel" and "source" not in d]
    assert wheels
    assert set(wheels[0]) == {
        "category",
        "view",
        "u_center",
        "v_center",
        "u_span",
        "v_span",
        "confidence",
        "area_ratio",
    }
    assert wheels[0]["view"] == "front"  # declared label kept in the output contract
