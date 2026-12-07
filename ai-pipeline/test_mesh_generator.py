"""Unit and integration tests for ai-pipeline/mesh_generator.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw
import numpy as np
import pytest
import trimesh

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AI_PIPELINE_DIR = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(AI_PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_PIPELINE_DIR))

import mesh_generator  # noqa: E402
from mesh_generator import MeshGenerationError, image_to_glb  # noqa: E402
from engine.ldraw_exporter import glb_to_ldr  # noqa: E402


def _make_sample_image(path: Path, size: Tuple[int, int] = (32, 32)) -> Path:
    img = Image.new("RGB", size, color=(201, 26, 9))
    img.save(str(path))
    return path


def _make_valid_glb_bytes() -> bytes:
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    data = box.export(file_type="glb")
    return data.encode("utf-8") if isinstance(data, str) else bytes(data)


@pytest.fixture(autouse=True)
def _isolate_ai_pipeline_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep ai-pipeline unit tests isolated from host/loaded `.env` variables."""
    for key in (
        "MOCK_MODE",
        "MOCK_SHAPE",
        "AI_3D_PROVIDER",
        "AI_3D_API_KEY",
        "AI_3D_MODEL",
        "HF_SPACE",
        "HF_TOKEN",
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.mark.parametrize("mock_flag,mock_shape", [("True", "sphere"), ("true", "cube"), ("1", "sphere")])
def test_mock_mode_generates_colorful_glb_and_converts_to_ldr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mock_flag: str,
    mock_shape: str,
):
    """MOCK_MODE creates a multi-colored .glb via trimesh that passes end-to-end glb_to_ldr."""
    img_path = _make_sample_image(tmp_path / "moc_photo.png")
    out_glb = tmp_path / "nested" / "mock_model.glb"

    monkeypatch.setenv("MOCK_MODE", mock_flag)
    monkeypatch.setenv("MOCK_SHAPE", mock_shape)
    monkeypatch.delenv("AI_3D_API_KEY", raising=False)

    returned_path = image_to_glb(str(img_path), str(out_glb))
    assert returned_path == str(out_glb)
    assert out_glb.is_file()
    assert out_glb.read_bytes()[:4] == b"glTF"

    # End-to-end check with engine.ldraw_exporter.glb_to_ldr
    ldr_result = glb_to_ldr(returned_path, resolution=16)
    assert ldr_result["stats"]["total_bricks"] > 0
    unique_colors = {entry["color_id"] for entry in ldr_result["bom"]}
    assert len(unique_colors) >= 4
    assert "1 " in ldr_result["ldr_content"]


def test_validation_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify proper errors for missing image, bad extension, bad output path, and missing key."""
    monkeypatch.setenv("MOCK_MODE", "false")
    monkeypatch.delenv("AI_3D_API_KEY", raising=False)

    with pytest.raises(FileNotFoundError):
        image_to_glb(str(tmp_path / "does_not_exist.png"), str(tmp_path / "out.glb"))

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("not an image", encoding="utf-8")
    with pytest.raises(ValueError):
        image_to_glb(str(bad_ext), str(tmp_path / "out.glb"))

    empty_img = tmp_path / "empty.png"
    empty_img.write_bytes(b"")
    with pytest.raises(ValueError):
        image_to_glb(str(empty_img), str(tmp_path / "out.glb"))

    valid_img = _make_sample_image(tmp_path / "valid.jpg")
    with pytest.raises(ValueError):
        image_to_glb(str(valid_img), str(tmp_path / "out.obj"))

    with pytest.raises(ValueError, match="AI_3D_API_KEY"):
        image_to_glb(str(valid_img), str(tmp_path / "out.glb"))


def test_tripo3d_client_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify Tripo3D v3 upload -> task submit -> poll -> download flow."""
    img_path = _make_sample_image(tmp_path / "moc.png")
    out_glb = tmp_path / "tripo_out.glb"
    glb_bytes = _make_valid_glb_bytes()

    monkeypatch.setenv("MOCK_MODE", "false")
    monkeypatch.setenv("AI_3D_API_KEY", "tsk_test_key_123")
    monkeypatch.setenv("AI_3D_PROVIDER", "auto")
    monkeypatch.setenv("AI_3D_POLL_INTERVAL", "0.01")

    calls: List[Tuple[str, str]] = []
    poll_count = {"n": 0}

    def fake_http_request(
        url: str,
        method: str = "GET",
        headers: Optional[Dict[str, str]] = None,
        data: Optional[bytes] = None,
        timeout: float = 60.0,
    ) -> bytes:
        calls.append((method, url))
        if url.endswith("/v3/files"):
            assert headers and headers.get("Authorization") == "Bearer tsk_test_key_123"
            assert b'name="file"' in (data or b"")
            return json.dumps({"code": 0, "data": {"file_token": "tok_abc"}}).encode("utf-8")

        if url.endswith("/v3/generation/image-to-model"):
            payload = json.loads((data or b"{}").decode("utf-8"))
            assert payload["input"] == {"file_token": "tok_abc"}
            assert payload["texture"] is True
            assert payload["pbr"] is True
            return json.dumps({"code": 0, "data": {"task_id": "task_999"}}).encode("utf-8")

        if url.endswith("/v3/tasks/task_999"):
            poll_count["n"] += 1
            if poll_count["n"] == 1:
                return json.dumps({"code": 0, "data": {"status": "running", "progress": 50}}).encode("utf-8")
            return json.dumps(
                {
                    "code": 0,
                    "data": {
                        "status": "success",
                        "progress": 100,
                        "output": {"model_url": "https://cdn.example.com/model.glb"},
                    },
                }
            ).encode("utf-8")

        if url == "https://cdn.example.com/model.glb":
            return glb_bytes

        raise AssertionError(f"Unexpected URL: {method} {url}")

    monkeypatch.setattr(mesh_generator, "_http_request", fake_http_request)

    result = image_to_glb(str(img_path), str(out_glb))
    assert result == str(out_glb)
    assert out_glb.read_bytes() == glb_bytes
    assert [c[1].split("https://")[-1] for c in calls] == [
        "openapi.tripo3d.ai/v3/files",
        "openapi.tripo3d.ai/v3/generation/image-to-model",
        "openapi.tripo3d.ai/v3/tasks/task_999",
        "openapi.tripo3d.ai/v3/tasks/task_999",
        "cdn.example.com/model.glb",
    ]


def test_replicate_trellis_and_instantmesh_flows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify Replicate auto-selection (r8_ prefix) for TRELLIS and InstantMesh."""
    img_path = _make_sample_image(tmp_path / "moc.webp")
    out_glb = tmp_path / "rep_out.glb"
    glb_bytes = _make_valid_glb_bytes()

    monkeypatch.setenv("MOCK_MODE", "false")
    monkeypatch.setenv("AI_3D_API_KEY", "r8_test_token_xyz")
    monkeypatch.setenv("AI_3D_PROVIDER", "auto")
    monkeypatch.setenv("AI_3D_MODEL", "trellis")
    monkeypatch.setenv("AI_3D_POLL_INTERVAL", "0.01")

    captured_payloads: List[Dict[str, Any]] = []

    def fake_http_request(
        url: str,
        method: str = "GET",
        headers: Optional[Dict[str, str]] = None,
        data: Optional[bytes] = None,
        timeout: float = 60.0,
    ) -> bytes:
        if url.endswith("/v1/predictions"):
            payload = json.loads((data or b"{}").decode("utf-8"))
            captured_payloads.append(payload)
            return json.dumps(
                {
                    "id": "pred_1",
                    "status": "starting",
                    "urls": {"get": "https://api.replicate.com/v1/predictions/pred_1"},
                }
            ).encode("utf-8")

        if url.endswith("/v1/predictions/pred_1"):
            return json.dumps(
                {
                    "id": "pred_1",
                    "status": "succeeded",
                    "output": {"model_file": "https://replicate.delivery/out/model.glb"},
                }
            ).encode("utf-8")

        if url == "https://replicate.delivery/out/model.glb":
            return glb_bytes

        raise AssertionError(f"Unexpected URL: {method} {url}")

    monkeypatch.setattr(mesh_generator, "_http_request", fake_http_request)

    result = image_to_glb(str(img_path), str(out_glb))
    assert result == str(out_glb)
    assert out_glb.read_bytes() == glb_bytes
    assert captured_payloads[0]["input"]["generate_model"] is True
    assert captured_payloads[0]["input"]["images"][0].startswith("data:image/webp;base64,")

    # Now test InstantMesh mode with a large image (>512KB) triggering /v1/files upload
    large_img = tmp_path / "large.png"
    large_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * (600 * 1024))
    monkeypatch.setenv("AI_3D_MODEL", "instantmesh")

    def fake_http_request_large(
        url: str,
        method: str = "GET",
        headers: Optional[Dict[str, str]] = None,
        data: Optional[bytes] = None,
        timeout: float = 60.0,
    ) -> bytes:
        if url.endswith("/v1/files"):
            assert b'name="content"' in (data or b"")
            return json.dumps({"id": "file_1", "urls": {"get": "https://api.replicate.com/v1/files/file_1"}}).encode("utf-8")
        if url.endswith("/v1/predictions"):
            payload = json.loads((data or b"{}").decode("utf-8"))
            captured_payloads.append(payload)
            return json.dumps(
                {
                    "id": "pred_2",
                    "status": "succeeded",
                    "output": ["https://replicate.delivery/out/preview.mp4", "https://replicate.delivery/out/mesh.glb"],
                }
            ).encode("utf-8")
        if url == "https://replicate.delivery/out/mesh.glb":
            return glb_bytes
        raise AssertionError(f"Unexpected URL: {method} {url}")

    monkeypatch.setattr(mesh_generator, "_http_request", fake_http_request_large)
    out_glb_2 = tmp_path / "instant_out.glb"
    assert image_to_glb(str(large_img), str(out_glb_2)) == str(out_glb_2)
    assert captured_payloads[1]["input"]["image_path"] == "https://api.replicate.com/v1/files/file_1"
    assert captured_payloads[1]["input"]["export_texmap"] is True


def test_corrupt_downloaded_glb_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Ensure non-glTF payloads downloaded from remote URLs raise MeshGenerationError."""
    img_path = _make_sample_image(tmp_path / "moc.png")
    out_glb = tmp_path / "bad.glb"

    monkeypatch.setenv("MOCK_MODE", "false")
    monkeypatch.setenv("AI_3D_API_KEY", "r8_test_token")
    monkeypatch.setenv("AI_3D_POLL_INTERVAL", "0.01")

    def fake_http_request(url: str, method: str = "GET", headers=None, data=None, timeout=60.0) -> bytes:
        if url.endswith("/v1/predictions"):
            return json.dumps(
                {
                    "id": "pred_bad",
                    "status": "succeeded",
                    "output": {"model_file": "https://replicate.delivery/bad.glb"},
                }
            ).encode("utf-8")
        return b"<html>not a glb</html>"

    monkeypatch.setattr(mesh_generator, "_http_request", fake_http_request)

    with pytest.raises(MeshGenerationError, match="not a valid binary .glb"):
        image_to_glb(str(img_path), str(out_glb))
    assert not out_glb.exists()


@pytest.mark.parametrize("shape_env", [None, "extrude", "image"])
def test_mock_extrude_solid_background_car_silhouette(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shape_env: Optional[str],
):
    """Default MOCK_MODE (extrude/image) segments a yellow car silhouette on white background."""
    img = Image.new("RGB", (120, 80), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Yellow car body + roof + dark wheels
    draw.rectangle([18, 42, 102, 62], fill=(242, 205, 55))
    draw.rectangle([38, 22, 82, 42], fill=(242, 205, 55))
    draw.rectangle([26, 56, 42, 68], fill=(5, 19, 29))
    draw.rectangle([78, 56, 94, 68], fill=(5, 19, 29))
    img_path = tmp_path / "yellow_car.png"
    img.save(str(img_path))

    out_glb = tmp_path / "car_extrude.glb"
    monkeypatch.setenv("MOCK_MODE", "true")
    if shape_env is None:
        monkeypatch.delenv("MOCK_SHAPE", raising=False)
    else:
        monkeypatch.setenv("MOCK_SHAPE", shape_env)

    returned = image_to_glb(str(img_path), str(out_glb))
    assert returned == str(out_glb)
    assert out_glb.is_file()

    loaded = trimesh.load(returned, force=None)
    meshes = loaded.dump(concatenate=False) if isinstance(loaded, trimesh.Scene) else [loaded]
    assert len(meshes) == 1
    mesh = meshes[0]
    assert len(mesh.vertices) > 0 and len(mesh.faces) > 0

    # Symmetric around origin, +Y up, thickness ~0.35-0.45 of max dimension
    bounds = mesh.bounds
    center = (bounds[0] + bounds[1]) * 0.5
    assert np.allclose(center, [0.0, 0.0, 0.0], atol=1e-4)
    extents = mesh.extents
    max_xy = max(extents[0], extents[1])
    assert 0.35 * max_xy <= extents[2] <= 0.45 * max_xy

    # Convert to LDraw and verify Yellow (14) and Black (0) bricks without White (15) background
    ldr_result = glb_to_ldr(returned, resolution=20)
    assert ldr_result["stats"]["total_bricks"] > 0
    bom_colors = {entry["color_id"] for entry in ldr_result["bom"]}
    assert 14 in bom_colors  # Yellow
    assert 0 in bom_colors   # Black wheels
    assert 15 not in bom_colors  # White background segmented out


def test_mock_extrude_alpha_masked_and_solid_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Alpha-masked PNG uses alpha >= 128; uniform solid RGB image falls back to full image."""
    monkeypatch.setenv("MOCK_MODE", "true")
    monkeypatch.delenv("MOCK_SHAPE", raising=False)

    # 1. Alpha-masked image: top red bar, bottom blue bar on transparent background
    rgba_img = Image.new("RGBA", (40, 40), color=(0, 0, 0, 0))
    draw = ImageDraw.Draw(rgba_img)
    draw.rectangle([8, 6, 31, 19], fill=(201, 26, 9, 255))    # Red top (+Y)
    draw.rectangle([8, 20, 31, 33], fill=(0, 85, 191, 255))   # Blue bottom (-Y)
    alpha_path = tmp_path / "alpha_sprite.png"
    rgba_img.save(str(alpha_path))

    alpha_glb = tmp_path / "alpha.glb"
    image_to_glb(str(alpha_path), str(alpha_glb))

    ldr_alpha = glb_to_ldr(str(alpha_glb), resolution=16)
    alpha_colors = {entry["color_id"] for entry in ldr_alpha["bom"]}
    assert {4, 1}.issubset(alpha_colors)  # Red (4) and Blue (1) on surface shell
    assert alpha_colors.issubset({4, 1, 71})  # Optional unified core Light Bluish Gray (71)

    # Verify +Y up orientation: Red vertices should have higher Y than Blue vertices
    loaded = trimesh.load(str(alpha_glb), force=None)
    mesh = loaded.dump(concatenate=False)[0] if isinstance(loaded, trimesh.Scene) else loaded
    vcols = np.asarray(mesh.visual.vertex_colors)[:, :3]
    red_mask = (vcols[:, 0] > 150) & (vcols[:, 2] < 50)
    blue_mask = (vcols[:, 2] > 150) & (vcols[:, 0] < 50)
    assert mesh.vertices[red_mask, 1].mean() > mesh.vertices[blue_mask, 1].mean()

    # 2. Completely uniform solid RGB image -> falls back to full image instead of empty mesh
    solid_path = _make_sample_image(tmp_path / "solid_red.png", size=(24, 24))
    solid_glb = tmp_path / "solid.glb"
    image_to_glb(str(solid_path), str(solid_glb))
    ldr_solid = glb_to_ldr(str(solid_glb), resolution=12)
    assert ldr_solid["stats"]["total_bricks"] > 0
    solid_colors = {entry["color_id"] for entry in ldr_solid["bom"]}
    assert 4 in solid_colors
    assert solid_colors.issubset({4, 71})


@pytest.mark.parametrize(
    "bad_glb_bytes",
    [
        b"glTF" + b"\x02\x00\x00\x00" + b"\x00" * 32,
        bytes(trimesh.PointCloud([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]).export(file_type="glb")),
    ],
)
def test_invalid_remote_glb_geometry_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_glb_bytes: bytes,
):
    """Remote .glb files that are corrupt or have no Trimesh faces raise MeshGenerationError."""
    img_path = _make_sample_image(tmp_path / "moc.png")
    out_glb = tmp_path / "invalid_geom.glb"

    monkeypatch.setenv("MOCK_MODE", "false")
    monkeypatch.setenv("AI_3D_API_KEY", "r8_test_token")
    monkeypatch.setenv("AI_3D_POLL_INTERVAL", "0.01")

    def fake_http_request(url: str, method: str = "GET", headers=None, data=None, timeout=60.0) -> bytes:
        if url.endswith("/v1/predictions"):
            return json.dumps(
                {
                    "id": "pred_invalid_geom",
                    "status": "succeeded",
                    "output": {"model_file": "https://replicate.delivery/invalid_geom.glb"},
                }
            ).encode("utf-8")
        return bad_glb_bytes

    monkeypatch.setattr(mesh_generator, "_http_request", fake_http_request)

    with pytest.raises(MeshGenerationError):
        image_to_glb(str(img_path), str(out_glb))
    assert not out_glb.exists()


def test_multi_image_and_views_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Validate sequence length limits (1..6) and views length/label validation."""
    monkeypatch.setenv("MOCK_MODE", "true")
    imgs = [_make_sample_image(tmp_path / f"img_{i}.png") for i in range(7)]

    with pytest.raises(ValueError, match="At least 1"):
        image_to_glb([], str(tmp_path / "empty.glb"))

    with pytest.raises(ValueError, match="At most 6"):
        image_to_glb([str(p) for p in imgs], str(tmp_path / "too_many.glb"))

    with pytest.raises(ValueError, match="views length"):
        image_to_glb([str(imgs[0]), str(imgs[1])], str(tmp_path / "mismatch.glb"), views=["front"])

    with pytest.raises(ValueError, match="Unsupported view label"):
        image_to_glb(
            [str(imgs[0]), str(imgs[1])],
            str(tmp_path / "bad_view.glb"),
            views=["front", "diagonal"],
        )

    # Case-insensitive views normalization succeeds
    out_ok = tmp_path / "ok_views.glb"
    assert image_to_glb(
        [str(imgs[0]), str(imgs[1])],
        str(out_ok),
        views=["FRONT", "Back"],
    ) == str(out_ok)


def test_tripo3d_multiview_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify Tripo3D v3 multiview-to-model uploads each image and sends View-Key input."""
    img_paths = [_make_sample_image(tmp_path / f"view_{i}.png") for i in range(3)]
    out_glb = tmp_path / "tripo_mv.glb"
    glb_bytes = _make_valid_glb_bytes()

    monkeypatch.setenv("MOCK_MODE", "false")
    monkeypatch.setenv("AI_3D_API_KEY", "tsk_mv_key")
    monkeypatch.setenv("AI_3D_PROVIDER", "tripo3d")
    monkeypatch.setenv("AI_3D_POLL_INTERVAL", "0.01")

    upload_idx = {"n": 0}
    captured_payloads: List[Dict[str, Any]] = []
    endpoints: List[str] = []

    def fake_http_request(
        url: str,
        method: str = "GET",
        headers: Optional[Dict[str, str]] = None,
        data: Optional[bytes] = None,
        timeout: float = 60.0,
    ) -> bytes:
        endpoints.append(url)
        if url.endswith("/v3/files"):
            upload_idx["n"] += 1
            return json.dumps(
                {"code": 0, "data": {"file_token": f"tok_{upload_idx['n']}"}}
            ).encode("utf-8")
        if url.endswith("/v3/generation/multiview-to-model"):
            payload = json.loads((data or b"{}").decode("utf-8"))
            captured_payloads.append(payload)
            return json.dumps({"code": 0, "data": {"task_id": "task_mv_1"}}).encode("utf-8")
        if url.endswith("/v3/tasks/task_mv_1"):
            return json.dumps(
                {
                    "code": 0,
                    "data": {
                        "status": "success",
                        "output": {"model_url": "https://cdn.example.com/mv.glb"},
                    },
                }
            ).encode("utf-8")
        if url == "https://cdn.example.com/mv.glb":
            return glb_bytes
        raise AssertionError(f"Unexpected URL: {method} {url}")

    monkeypatch.setattr(mesh_generator, "_http_request", fake_http_request)

    # 1. Positional order when views is omitted
    result = image_to_glb([str(p) for p in img_paths], str(out_glb))
    assert result == str(out_glb)
    assert captured_payloads[0]["input"] == [
        {"front": "tok_1"},
        {"left": "tok_2"},
        {"back": "tok_3"},
    ]
    assert any(u.endswith("/v3/generation/multiview-to-model") for u in endpoints)

    # 2. Explicit views out of order + non-canonical views ('top', 'other') + >4 images
    upload_idx["n"] = 0
    six_imgs = [_make_sample_image(tmp_path / f"six_{i}.png") for i in range(6)]
    out_glb_2 = tmp_path / "tripo_mv6.glb"
    image_to_glb(
        [str(p) for p in six_imgs],
        str(out_glb_2),
        views=["back", "top", "left", "front", "right", "other"],
    )
    assert captured_payloads[1]["input"] == [
        {"front": "tok_4"},
        {"left": "tok_3"},
        {"back": "tok_1"},
        {"right": "tok_5"},
    ]

    # 3. Missing 'front' view falls back to first image as 'front'
    upload_idx["n"] = 0
    out_glb_3 = tmp_path / "tripo_no_front.glb"
    image_to_glb(
        [str(img_paths[0]), str(img_paths[1])],
        str(out_glb_3),
        views=["left", "back"],
    )
    assert captured_payloads[2]["input"] == [
        {"front": "tok_1"},
        {"left": "tok_1"},
        {"back": "tok_2"},
    ]


def test_replicate_multiview_trellis_and_instantmesh_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify Replicate TRELLIS sends multi-image list and InstantMesh rejects >1 image."""
    img_paths = [_make_sample_image(tmp_path / f"rep_{i}.png") for i in range(3)]
    out_glb = tmp_path / "rep_mv.glb"
    glb_bytes = _make_valid_glb_bytes()

    monkeypatch.setenv("MOCK_MODE", "false")
    monkeypatch.setenv("AI_3D_API_KEY", "r8_mv_token")
    monkeypatch.setenv("AI_3D_PROVIDER", "auto")
    monkeypatch.setenv("AI_3D_MODEL", "trellis")
    monkeypatch.setenv("AI_3D_POLL_INTERVAL", "0.01")

    captured_inputs: List[Dict[str, Any]] = []

    def fake_http_request(url: str, method: str = "GET", headers=None, data=None, timeout=60.0) -> bytes:
        if url.endswith("/v1/predictions"):
            payload = json.loads((data or b"{}").decode("utf-8"))
            captured_inputs.append(payload["input"])
            return json.dumps(
                {
                    "id": "pred_mv",
                    "status": "succeeded",
                    "output": {"model_file": "https://replicate.delivery/out/mv.glb"},
                }
            ).encode("utf-8")
        if url == "https://replicate.delivery/out/mv.glb":
            return glb_bytes
        raise AssertionError(f"Unexpected URL: {method} {url}")

    monkeypatch.setattr(mesh_generator, "_http_request", fake_http_request)

    assert image_to_glb([str(p) for p in img_paths], str(out_glb)) == str(out_glb)
    assert len(captured_inputs[0]["images"]) == 3
    assert all(uri.startswith("data:image/png;base64,") for uri in captured_inputs[0]["images"])

    monkeypatch.setenv("AI_3D_MODEL", "instantmesh")
    with pytest.raises(ValueError, match="InstantMesh only supports a single input image"):
        image_to_glb([str(p) for p in img_paths[:2]], str(tmp_path / "instant_mv.glb"))


def test_mock_extrude_removes_soft_gray_shadow_halo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Soft near-achromatic gray studio shadows on white background do not become White bricks."""
    img = Image.new("RGB", (120, 80), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Soft studio shadow under car: RGB (228, 228, 228) has dist ~46.8 > 28 from white
    draw.rectangle([14, 62, 108, 72], fill=(228, 228, 228))
    # Yellow car body + roof + dark black wheels
    draw.rectangle([20, 40, 100, 60], fill=(242, 205, 55))
    draw.rectangle([40, 22, 80, 40], fill=(242, 205, 55))
    draw.rectangle([28, 54, 42, 66], fill=(5, 19, 29))
    draw.rectangle([78, 54, 92, 66], fill=(5, 19, 29))
    img_path = tmp_path / "yellow_car_shadow.png"
    img.save(str(img_path))

    out_glb = tmp_path / "car_no_shadow.glb"
    monkeypatch.setenv("MOCK_MODE", "true")
    monkeypatch.setenv("MOCK_SHAPE", "extrude")

    returned = image_to_glb(str(img_path), str(out_glb))
    ldr_result = glb_to_ldr(returned, resolution=20)
    bom_colors = {entry["color_id"] for entry in ldr_result["bom"]}
    assert 14 in bom_colors  # Yellow body preserved
    assert 0 in bom_colors   # Black wheels preserved
    assert 15 not in bom_colors  # Soft gray shadow NOT converted into White (15) bricks


def test_mock_extrude_multi_image_samples_front_and_back_views(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Multi-angle mock extrude uses 'front' for +Z and projects 'back' onto -Z faces."""
    front_img = Image.new("RGB", (80, 80), color=(255, 255, 255))
    ImageDraw.Draw(front_img).rectangle([16, 16, 63, 63], fill=(242, 205, 55))  # Yellow front
    front_path = tmp_path / "front.png"
    front_img.save(str(front_path))

    side_img = Image.new("RGB", (80, 80), color=(255, 255, 255))
    ImageDraw.Draw(side_img).rectangle([20, 20, 59, 59], fill=(201, 26, 9))  # Red side
    side_path = tmp_path / "left.png"
    side_img.save(str(side_path))

    back_img = Image.new("RGB", (100, 100), color=(255, 255, 255))
    ImageDraw.Draw(back_img).rectangle([15, 15, 84, 84], fill=(0, 85, 191))  # Blue back
    back_path = tmp_path / "back.png"
    back_img.save(str(back_path))

    out_glb = tmp_path / "multi_mock.glb"
    monkeypatch.setenv("MOCK_MODE", "true")
    monkeypatch.setenv("MOCK_SHAPE", "extrude")

    returned = image_to_glb(
        [str(side_path), str(front_path), str(back_path)],
        str(out_glb),
        views=["left", "front", "back"],
    )

    loaded = trimesh.load(returned, force=None)
    mesh = loaded.dump(concatenate=False)[0] if isinstance(loaded, trimesh.Scene) else loaded
    vcols = np.asarray(mesh.visual.vertex_colors)[:, :3]
    verts = mesh.vertices

    plus_z_colors = vcols[verts[:, 2] > 0.1]
    minus_z_colors = vcols[verts[:, 2] < -0.1]
    # +Z front face should be Yellow (high R & G, low B)
    assert np.mean(plus_z_colors[:, 0]) > 200 and np.mean(plus_z_colors[:, 2]) < 80
    # -Z back face should be Blue (low R, high B)
    assert np.mean(minus_z_colors[:, 2]) > 150 and np.mean(minus_z_colors[:, 0]) < 50

    ldr_result = glb_to_ldr(returned, resolution=16)
    bom_colors = {entry["color_id"] for entry in ldr_result["bom"]}
    assert 14 in bom_colors  # Yellow from front
    assert 1 in bom_colors   # Blue from back
    assert 15 not in bom_colors


def test_huggingface_space_single_and_multiview_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """AI_3D_PROVIDER=huggingface works with Hunyuan3D-2mv default and TRELLIS fallback/override."""
    import gradio_client

    img1 = _make_sample_image(tmp_path / "car_front.png")
    img2 = _make_sample_image(tmp_path / "car_left.png")
    img3 = _make_sample_image(tmp_path / "car_back.png")
    out_single = tmp_path / "hf_single.glb"
    out_multi = tmp_path / "hf_multi.glb"
    out_trellis = tmp_path / "hf_trellis.glb"

    white_glb = tmp_path / "white_mesh.glb"
    white_glb.write_bytes(_make_valid_glb_bytes())
    textured_glb = tmp_path / "textured_mesh.glb"
    box = trimesh.creation.box(extents=(2.0, 1.0, 1.0))
    textured_glb.write_bytes(bytes(box.export(file_type="glb")))

    recorded_clients: List[Dict[str, Any]] = []
    recorded_calls: List[Tuple[str, Dict[str, Any]]] = []
    trellis_attempts = {"n": 0}

    class FakeClient:
        def __init__(self, space_id: str, **kwargs: Any) -> None:
            self.space_id = space_id
            recorded_clients.append({"space_id": space_id, "kwargs": kwargs})
            if "hunyuan3d" in space_id.lower():
                self.endpoints = {0: type("Ep", (), {"api_name": "/generation_all"})()}
            else:
                self.endpoints = {
                    4: type("Ep", (), {"api_name": "/start_session"})(),
                    6: type("Ep", (), {"api_name": "/lambda"})(),
                    7: type("Ep", (), {"api_name": "/lambda_1"})(),
                    8: type("Ep", (), {"api_name": "/preprocess_image"})(),
                    9: type("Ep", (), {"api_name": "/preprocess_images"})(),
                    11: type("Ep", (), {"api_name": "/generate_and_extract_glb"})(),
                }

        def predict(self, *args: Any, api_name: str, **kwargs: Any) -> Any:
            recorded_calls.append((api_name, kwargs))
            if api_name == "/generation_all":
                return (str(white_glb), str(textured_glb), "<html></html>", {}, 1234)
            if api_name in {"/start_session", "/lambda", "/lambda_1"}:
                return None
            if api_name == "/preprocess_image":
                return str(img1)
            if api_name == "/preprocess_images":
                return [
                    {"image": str(item["image"]).removeprefix("file://"), "caption": None}
                    for item in kwargs["images"]
                ]
            if api_name == "/generate_and_extract_glb":
                trellis_attempts["n"] += 1
                if trellis_attempts["n"] == 1:
                    raise RuntimeError("FileNotFoundError")
                return ({"video": "preview.mp4", "subtitles": None}, str(textured_glb), str(textured_glb))
            raise AssertionError(f"Unexpected api_name: {api_name}")

    monkeypatch.setattr(gradio_client, "Client", FakeClient)
    monkeypatch.setattr(gradio_client, "handle_file", lambda path: f"file://{path}")

    monkeypatch.setenv("MOCK_MODE", "false")
    monkeypatch.setenv("AI_3D_PROVIDER", "huggingface")
    monkeypatch.delenv("HF_SPACE", raising=False)
    monkeypatch.delenv("AI_3D_API_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    # 1. Default space (tencent/Hunyuan3D-2mv) single-image flow (no API key required)
    ret_single = image_to_glb(str(img1), str(out_single))
    assert ret_single == str(out_single)
    assert out_single.read_bytes() == textured_glb.read_bytes()  # Picks textured GLB over white GLB
    assert recorded_clients[0]["space_id"] == "tencent/Hunyuan3D-2mv"
    assert "token" not in recorded_clients[0]["kwargs"]
    assert recorded_calls[-1][0] == "/generation_all"
    assert recorded_calls[-1][1]["mv_image_front"] == f"file://{img1}"
    assert recorded_calls[-1][1]["steps"] == 5
    assert recorded_calls[-1][1]["octree_resolution"] == 196

    # 2. Default space multi-view flow with HF_TOKEN + auto detection via hf_ prefix
    recorded_clients.clear()
    recorded_calls.clear()
    monkeypatch.setenv("AI_3D_PROVIDER", "auto")
    monkeypatch.setenv("AI_3D_API_KEY", "hf_test_token_123")

    ret_multi = image_to_glb(
        [str(img2), str(img1), str(img3)],
        str(out_multi),
        views=["left", "front", "back"],
    )
    assert ret_multi == str(out_multi)
    assert recorded_clients[0]["kwargs"].get("token") == "hf_test_token_123"
    mv_kwargs = recorded_calls[-1][1]
    assert mv_kwargs["mv_image_front"] == f"file://{img1}"
    assert mv_kwargs["mv_image_left"] == f"file://{img2}"
    assert mv_kwargs["mv_image_back"] == f"file://{img3}"
    assert mv_kwargs["mv_image_right"] is None

    # 3. Explicit TRELLIS Space calls /lambda_1 for multi-image and retries once on FileNotFoundError
    recorded_clients.clear()
    recorded_calls.clear()
    monkeypatch.setenv("HF_SPACE", "trellis-community/TRELLIS")

    ret_trellis = image_to_glb([str(img2), str(img1)], str(out_trellis), views=["left", "front"])
    assert ret_trellis == str(out_trellis)
    assert out_trellis.is_file()
    assert trellis_attempts["n"] == 2
    assert "/lambda_1" in [c[0] for c in recorded_calls]
    assert recorded_calls[-1][1]["image"] == f"file://{img1}"
    assert len(recorded_calls[-1][1]["multiimages"]) == 2


def test_huggingface_space_fallback_and_error_wrapping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Falls back across default HF Spaces and wraps total failure as MeshGenerationError."""
    import gradio_client

    img = _make_sample_image(tmp_path / "car.png")
    out_glb = tmp_path / "hf_fail.glb"
    tried_spaces: List[str] = []

    class FailingClient:
        def __init__(self, space_id: str, **kwargs: Any) -> None:
            tried_spaces.append(space_id)

        def predict(self, *args: Any, api_name: str, **kwargs: Any) -> Any:
            if api_name == "/start_session":
                return None
            raise RuntimeError("ZeroGPU quota exceeded")

    monkeypatch.setattr(gradio_client, "Client", FailingClient)
    monkeypatch.setattr(gradio_client, "handle_file", lambda path: f"file://{path}")
    monkeypatch.setenv("MOCK_MODE", "false")
    monkeypatch.setenv("AI_3D_PROVIDER", "huggingface")
    monkeypatch.delenv("HF_SPACE", raising=False)
    monkeypatch.delenv("AI_3D_API_KEY", raising=False)

    with pytest.raises(MeshGenerationError, match="ZeroGPU quota exceeded"):
        image_to_glb(str(img), str(out_glb))

    assert tried_spaces == ["tencent/Hunyuan3D-2mv", "trellis-community/TRELLIS"]


def test_local_triposr_provider_and_torchmcubes_shim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """AI_3D_PROVIDER=local runs local TripoSR flow, installs torchmcubes shim, and rotates +Z up to +Y up."""
    import sys
    import torch

    # Verify pure-Python torchmcubes shim works with MarchingCubeHelper axis convention
    monkeypatch.delitem(sys.modules, "torchmcubes", raising=False)
    mesh_generator._install_torchmcubes_shim()
    assert "torchmcubes" in sys.modules
    mc_mod = sys.modules["torchmcubes"]

    # Build a synthetic sphere density grid where inside < 0 (after MarchingCubeHelper negation)
    coords = np.linspace(-1.0, 1.0, 16, dtype=np.float32)
    gx, gy, gz = np.meshgrid(coords, coords, coords, indexing="ij")
    vol = torch.from_numpy(0.5 - (gx ** 2 + gy ** 2 + gz ** 2))
    verts_zyx, faces = mc_mod.marching_cubes(vol, 0.0)
    assert verts_zyx.ndim == 2 and verts_zyx.shape[1] == 3 and len(verts_zyx) > 0
    assert faces.ndim == 2 and faces.shape[1] == 3 and len(faces) > 0

    # Mock local TripoSR pipeline to verify image selection, +Z->+Y rotation, and GLB export
    img_front = _make_sample_image(tmp_path / "car_front.png", size=(32, 32))
    img_left = _make_sample_image(tmp_path / "car_left.png", size=(32, 32))
    out_glb = tmp_path / "local_out.glb"

    # Box taller along +Z (height 2.0 along Z, square 0.5 x 0.5 base) -> after -90 deg X rot, Y extent should be 2.0
    raw_box = trimesh.creation.box(extents=(0.5, 0.5, 2.0))
    raw_box.visual = trimesh.visual.ColorVisuals(
        mesh=raw_box,
        vertex_colors=np.tile(np.array([242, 205, 55, 255], dtype=np.uint8), (len(raw_box.vertices), 1)),
    )

    class FakeModel:
        def __call__(self, images: List[Image.Image], device: str = "cpu") -> str:
            assert len(images) == 1
            return "fake_scene_code"

        def extract_mesh(self, scene_codes: Any, has_vertex_color: bool = True, resolution: int = 256) -> List[trimesh.Trimesh]:
            assert scene_codes == "fake_scene_code"
            assert has_vertex_color is True
            assert resolution == 128
            return [raw_box.copy()]

    monkeypatch.setattr(
        mesh_generator,
        "_get_local_triposr_pipeline",
        lambda model_id, device, chunk_size: (FakeModel(), None),
    )

    monkeypatch.setenv("MOCK_MODE", "false")
    monkeypatch.setenv("AI_3D_PROVIDER", "local")
    monkeypatch.setenv("LOCAL_3D_MC_RESOLUTION", "128")
    monkeypatch.setenv("LOCAL_3D_REMOVE_BG", "false")

    ret = image_to_glb([str(img_left), str(img_front)], str(out_glb), views=["left", "front"])
    assert ret == str(out_glb)
    assert out_glb.is_file() and out_glb.read_bytes()[:4] == b"glTF"

    loaded = trimesh.load(str(out_glb), force=None)
    mesh = loaded.dump(concatenate=False)[0] if isinstance(loaded, trimesh.Scene) else loaded
    # Extents should now have Y ~ 2.0 (rotated from +Z up to +Y up)
    assert np.allclose(mesh.extents, [0.5, 2.0, 0.5], atol=1e-4)

    ldr = glb_to_ldr(ret, resolution=12)
    assert ldr["stats"]["total_bricks"] > 0
    assert 14 in {entry["color_id"] for entry in ldr["bom"]}


def test_align_mesh_canonical_levels_pitch_and_squares_yaw():
    """Tilted elongated meshes snap flat onto bottom support plane and square with X/Z axes."""
    box = trimesh.creation.box(extents=(0.45, 0.25, 0.90))
    tilt = trimesh.transformations.rotation_matrix(np.radians(28.0), [0.0, 0.0, 1.0])
    yaw = trimesh.transformations.rotation_matrix(np.radians(35.0), [0.0, 1.0, 0.0])
    tilted = box.copy()
    tilted.apply_transform(yaw @ tilt)

    aligned = mesh_generator.align_mesh_canonical(tilted)
    assert np.allclose(sorted(aligned.extents), [0.25, 0.45, 0.90], atol=0.02)

    # Isotropic sphere remains unchanged
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    assert np.allclose(mesh_generator.align_mesh_canonical(sphere).extents, sphere.extents, atol=1e-4)


def test_part_segmenter_disabled_and_tight_bbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """2D LEGO semantic tagger skips cleanly when disabled and strips floor shadows from fg bbox."""
    import part_segmenter

    img_path = tmp_path / "lego_shadow.png"
    arr = np.full((100, 120, 3), 255, dtype=np.uint8)
    arr[20:70, 20:100] = [242, 205, 55]  # Bright yellow LEGO body
    arr[70:88, 25:95] = [225, 225, 225]  # Soft neutral white/gray floor shadow
    Image.fromarray(arr).save(img_path)

    _, (x0, y0, x1, y1) = part_segmenter._compute_tight_foreground_bbox(Image.open(img_path))
    assert (x0, y0, x1) == (20, 20, 99)
    assert y1 <= 71

    monkeypatch.setenv("ENABLE_2D_PART_TAGGING", "false")
    assert part_segmenter.detect_lego_semantic_regions([str(img_path)], views=["left"]) == []


def test_normalize_shaded_vertex_colors_lifts_dark_yellow_preserving_black():
    """Shadow-darkened TripoSR chromatic colors lift back to bright hues while black stays black."""
    sphere = trimesh.creation.icosphere(subdivisions=1, radius=0.5)
    n = len(sphere.vertices)
    vc = np.zeros((n, 4), dtype=np.uint8)
    vc[: n // 2] = [137, 110, 40, 255]  # Shadow-darkened Yellow
    vc[n // 2 :] = [20, 20, 20, 255]    # Dark rubber tire
    sphere.visual = trimesh.visual.ColorVisuals(mesh=sphere, vertex_colors=vc)

    lifted = mesh_generator._normalize_shaded_vertex_colors(sphere)
    out_vc = lifted.visual.vertex_colors[:, :3]
    assert out_vc[: n // 2, 0].mean() > 200.0
    assert out_vc[n // 2 :].mean() < 30.0


def test_ldraw_software_renderer_and_visual_matcher_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """LDraw software triangle renderer generates crisp shaded images and visual_matcher skips when disabled."""
    import visual_matcher
    from engine.ldraw_catalog import DEFAULT_LDRAW_DIR, parse_ldraw_part_triangles, render_triangles_to_image

    tris = parse_ldraw_part_triangles("3039.dat", DEFAULT_LDRAW_DIR)
    assert tris is not None and len(tris) > 0
    thumb = render_triangles_to_image(tris, yaw_deg=35.0, pitch_deg=20.0, size=64)
    arr = np.asarray(thumb)
    assert arr.shape == (64, 64, 3)
    assert arr.min() < 220 and arr.max() == 255  # Shaded part on white background

    monkeypatch.setenv("ENABLE_VISUAL_PART_MATCHER", "false")
    assert visual_matcher.match_lego_part_instances([str(tmp_path / "none.png")]) == []


def test_select_plausible_part_match_filters_and_roof_grille():
    """Plausibility filter rejects oversized 6581/low windscreens/tall tiles and promotes 2412b roof grilles."""
    import visual_matcher
    from engine.ldraw_catalog import get_default_catalog

    catalog = get_default_catalog()
    pids = ("6581", "11209", "62360", "50745", "2431", "3039", "2412b")
    cats = ("wheel", "wheel", "windscreen", "mudguard", "tile", "slope", "tile")

    # 1. Compact wheel rejects oversized 6581 even when 6581 has highest raw similarity
    sim_wheel = np.array([0.78, 0.72, 0.20, 0.30, 0.15, 0.18, 0.10], dtype=np.float32)
    matched_compact = visual_matcher._select_plausible_part_match(
        sim_wheel, pids, cats, catalog, (0.25, 0.28, 0.13, 0.36, 0.85, 0.05, 72.0)
    )
    assert matched_compact is not None and matched_compact[0] == "11209"

    # Also reject 6581 on low-slung side-view wheels (v_sp=0.47, small area_ratio=0.069)
    matched_side = visual_matcher._select_plausible_part_match(
        sim_wheel, pids, cats, catalog, (0.23, 0.28, 0.13, 0.47, 0.85, 0.069, 74.0)
    )
    assert matched_side is not None and matched_side[0] == "11209"

    # Genuine oversized monster tire (v_sp>=0.52, area_ratio>=0.10) still keeps 6581
    matched_monster = visual_matcher._select_plausible_part_match(
        sim_wheel, pids, cats, catalog, (0.30, 0.35, 0.28, 0.58, 0.88, 0.15, 50.0)
    )
    assert matched_monster is not None and matched_monster[0] == "6581"

    # 2. Windscreen rejected below v_c=0.44 and semantic transparent guard respects v_c>=0.44
    sim_fender = np.array([0.10, 0.15, 0.62, 0.55, 0.20, 0.30, 0.10], dtype=np.float32)
    matched_fender = visual_matcher._select_plausible_part_match(
        sim_fender, pids, cats, catalog, (0.23, 0.42, 0.21, 0.45, 0.85, 0.05, 148.0)
    )
    assert matched_fender is not None and matched_fender[0] == "50745"
    assert visual_matcher._map_catalog_cat_to_semantic("windscreen", 110.0, v_c=0.40) == "windscreen"
    assert visual_matcher._map_catalog_cat_to_semantic("windscreen", 110.0, v_c=0.60) == "transparent"

    # 3. Tall narrow lower crop rejects tile and falls back to slope
    sim_tall = np.array([0.10, 0.10, 0.10, 0.10, 0.66, 0.58, 0.15], dtype=np.float32)
    matched_tall = visual_matcher._select_plausible_part_match(
        sim_tall, pids, cats, catalog, (0.50, 0.35, 0.10, 0.30, 0.85, 0.03, 150.0)
    )
    assert matched_tall is not None and matched_tall[0] == "3039"

    # 4. Upper dark textured roof crop promotes 2412b (Tile 1 x 2 Grille)
    roof_crop = np.full((32, 48, 3), 38, dtype=np.uint8)
    for col in range(0, 48, 6):
        roof_crop[:, col : col + 3] = 88
    grille_score = visual_matcher._compute_grille_score(roof_crop)
    assert grille_score >= 0.08
    sim_roof = np.array([0.10, 0.10, 0.40, 0.20, 0.35, 0.60, 0.54], dtype=np.float32)
    matched_roof = visual_matcher._select_plausible_part_match(
        sim_roof,
        pids,
        cats,
        catalog,
        {
            "u_center": 0.50,
            "v_center": 0.72,
            "u_span": 0.35,
            "v_span": 0.20,
            "sam_score": 0.88,
            "area_ratio": 0.08,
            "avg_luma": 65.0,
            "grille_score": grille_score,
        },
    )
    assert matched_roof is not None and matched_roof[0] == "2412b"


def test_detect_front_back_detail_regions_synthetic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """2D detail extractor detects taillights, grilles, exhaust, and headlights on synthetic front/back views."""
    import part_segmenter

    # Force CPU detail-only path without loading SlimSAM/CLIPSeg
    monkeypatch.setenv("ENABLE_2D_PART_TAGGING", "true")
    monkeypatch.setenv("ENABLE_VISUAL_PART_MATCHER", "false")
    monkeypatch.setattr(
        part_segmenter,
        "_load_clipseg_pipeline",
        lambda _model_id: (_ for _ in ()).throw(RuntimeError("offline test")),
    )

    # Synthetic back view (160x240): yellow body + 2 red taillights + dark grille + lower-center exhaust
    back_arr = np.full((160, 240, 3), 255, dtype=np.uint8)
    back_arr[30:130, 40:200] = [242, 205, 55]  # Yellow LEGO body
    back_arr[72:84, 52:74] = [210, 28, 28]    # Left red taillight (v_c ~ 0.52)
    back_arr[72:84, 166:188] = [210, 28, 28]  # Right red taillight
    back_arr[92:112, 85:155] = [25, 25, 25]   # Rear dark grille/diffuser (v_c ~ 0.28)
    back_arr[116:126, 112:128] = [165, 165, 165]  # Lower-center silver exhaust (u_c=0.5, v_c~0.09)
    back_path = tmp_path / "back.png"
    Image.fromarray(back_arr).save(back_path)

    # Synthetic front view (160x240): yellow body + 2 bright outer headlights + lower front dark grille
    front_arr = np.full((160, 240, 3), 255, dtype=np.uint8)
    front_arr[30:130, 40:200] = [242, 205, 55]
    front_arr[72:86, 52:76] = [225, 225, 225]   # Left outer headlight (u_c ~ 0.15)
    front_arr[72:86, 164:188] = [225, 225, 225]  # Right outer headlight (u_c ~ 0.85)
    front_arr[102:122, 75:165] = [30, 30, 30]   # Front dark intake grille
    front_path = tmp_path / "front.png"
    Image.fromarray(front_arr).save(front_path)

    hints = part_segmenter.detect_lego_semantic_regions(
        [str(back_path), str(front_path)],
        views=["back", "front"],
    )
    required_keys = {
        "view",
        "category",
        "u_center",
        "v_center",
        "u_span",
        "v_span",
        "confidence",
        "source",
        "matched_part_id",
        "raw_category",
        "avg_luma",
        "lego_color_id",
    }
    assert hints
    for h in hints:
        assert required_keys.issubset(h.keys())

    back_cats = [h for h in hints if h["view"] == "back"]
    assert len([h for h in back_cats if h["category"] == "taillight" and h["lego_color_id"] == 4]) == 2
    assert any(h["category"] == "grille" and h["lego_color_id"] in {0, 72} for h in back_cats)
    assert any(h["category"] == "exhaust" and h["lego_color_id"] == 71 for h in back_cats)

    front_cats = [h for h in hints if h["view"] == "front"]
    assert len([h for h in front_cats if h["category"] == "headlight" and h["lego_color_id"] in {47, 71}]) == 2
    assert any(h["category"] == "grille" and h["lego_color_id"] in {0, 72} for h in front_cats)


def test_detect_mislabeled_rear_three_quarter_view_extracts_taillights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A 3/4 rear photo mislabeled as 'left' still emits back taillight + grille hints via _infer_effective_view_role."""
    import part_segmenter

    monkeypatch.setenv("ENABLE_2D_PART_TAGGING", "true")
    monkeypatch.setenv("ENABLE_VISUAL_PART_MATCHER", "false")
    monkeypatch.setattr(
        part_segmenter,
        "_load_clipseg_pipeline",
        lambda _model_id: (_ for _ in ()).throw(RuntimeError("offline test")),
    )

    rear_3q = np.full((160, 240, 3), 255, dtype=np.uint8)
    rear_3q[30:130, 40:200] = [242, 205, 55]  # Yellow LEGO body
    rear_3q[70:84, 62:86] = [210, 28, 28]     # Left red taillight
    rear_3q[70:84, 150:174] = [210, 28, 28]   # Right red taillight
    rear_3q[94:114, 82:154] = [25, 25, 25]    # Rear black diffuser / grille
    rear_path = tmp_path / "rear_mislabeled_left.png"
    Image.fromarray(rear_3q).save(rear_path)

    hints = part_segmenter.detect_lego_semantic_regions([str(rear_path)], views=["left"])
    back_hints = [h for h in hints if h["view"] == "back"]
    assert len([h for h in back_hints if h["category"] == "taillight" and h["lego_color_id"] == 4]) == 2
    assert any(h["category"] == "grille" and h["lego_color_id"] in {0, 72} for h in back_hints)


def test_select_plausible_part_match_new_categories():
    """Plausibility filter handles inverted_slope, wedge_plate, wedge_slope, and mudguard height guards."""
    import visual_matcher
    from engine.ldraw_catalog import get_default_catalog

    catalog = get_default_catalog()
    pids = ("3665", "41747", "43722", "50745", "3039")
    cats = ("inverted_slope", "wedge_slope", "wedge_plate", "mudguard", "slope")

    # 1. inverted_slope is preferred in lower half (v_c <= 0.55) over regular slope when close
    sim_lower = np.array([0.62, 0.40, 0.35, 0.20, 0.63], dtype=np.float32)
    matched_lower = visual_matcher._select_plausible_part_match(
        sim_lower, pids, cats, catalog, (0.50, 0.30, 0.18, 0.24, 0.85, 0.04, 150.0)
    )
    assert matched_lower is not None and matched_lower[0] == "3665" and matched_lower[1] == "inverted_slope"

    # 2. inverted_slope is rejected in upper-center roof/hood (v_c > 0.58, abs(u_c - 0.5) < 0.25)
    sim_upper = np.array([0.75, 0.40, 0.65, 0.55, 0.50], dtype=np.float32)
    matched_upper = visual_matcher._select_plausible_part_match(
        sim_upper, pids, cats, catalog, (0.50, 0.72, 0.22, 0.20, 0.85, 0.05, 160.0)
    )
    assert matched_upper is not None and matched_upper[0] == "43722" and matched_upper[1] == "wedge_plate"

    # 3. mudguard is rejected above v_c=0.58, allowing wedge_slope on roof/hood
    sim_roof_mg = np.array([0.20, 0.62, 0.30, 0.78, 0.40], dtype=np.float32)
    matched_roof_ws = visual_matcher._select_plausible_part_match(
        sim_roof_mg, pids, cats, catalog, (0.48, 0.68, 0.25, 0.20, 0.85, 0.05, 165.0)
    )
    assert matched_roof_ws is not None and matched_roof_ws[0] == "41747" and matched_roof_ws[1] == "wedge_slope"


def test_apply_multiview_projection_projects_back_taillights_and_carves_cockpit(tmp_path: Path):
    """Multi-view projection transfers rear red taillights onto -Z and carves open-cockpit dip from side view."""
    car_mesh = trimesh.creation.box(extents=(0.8, 0.4, 1.8)).subdivide().subdivide()
    car_mesh.visual = trimesh.visual.ColorVisuals(
        mesh=car_mesh,
        vertex_colors=np.tile(np.array([242, 205, 55, 255], dtype=np.uint8), (len(car_mesh.vertices), 1)),
    )

    front_path = tmp_path / "car_front.png"
    front_arr = np.full((50, 80, 3), 255, dtype=np.uint8)
    front_arr[10:40, 15:65] = [242, 205, 55]
    front_arr[18:24, 20:28] = [245, 245, 245]
    front_arr[18:24, 52:60] = [245, 245, 245]
    Image.fromarray(front_arr).save(front_path)

    back_path = tmp_path / "car_back.png"
    back_arr = np.full((50, 80, 3), 255, dtype=np.uint8)
    back_arr[10:40, 15:65] = [242, 205, 55]
    back_arr[18:26, 18:28] = [210, 20, 20]
    back_arr[18:26, 52:62] = [210, 20, 20]
    Image.fromarray(back_arr).save(back_path)

    left_path = tmp_path / "car_left.png"
    left_arr = np.full((60, 140, 3), 255, dtype=np.uint8)
    left_arr[12:50, 15:125] = [242, 205, 55]
    # Open convertible cockpit dip in the central longitudinal band
    left_arr[12:28, 45:95] = [255, 255, 255]
    Image.fromarray(left_arr).save(left_path)

    projected = mesh_generator._apply_multiview_projection_to_mesh(
        car_mesh,
        image_files=[front_path, left_path, back_path],
        views=["front", "left", "back"],
        rembg_session=None,
    )

    verts = np.asarray(projected.vertices, dtype=np.float64)
    normals = np.asarray(projected.vertex_normals, dtype=np.float64)
    vc = np.asarray(projected.visual.vertex_colors, dtype=np.uint8)

    # 1. Rear -Z vertices should receive red taillight colors from back_path
    rear_mask = (verts[:, 2] < -0.85) & (normals[:, 2] < -0.5)
    assert np.any(rear_mask)
    rear_rgb = vc[rear_mask, :3]
    red_hits = (rear_rgb[:, 0] > 180) & (rear_rgb[:, 1] < 60) & (rear_rgb[:, 2] < 60)
    assert np.any(red_hits)

    # 2. Central cockpit upper vertices should be depressed while outer side walls stay high
    x_norm = (verts[:, 0] - verts[:, 0].min()) / (verts[:, 0].max() - verts[:, 0].min())
    z_norm = (verts[:, 2] - verts[:, 2].min()) / (verts[:, 2].max() - verts[:, 2].min())
    central_cockpit = (x_norm >= 0.25) & (x_norm <= 0.75) & (z_norm >= 0.35) & (z_norm <= 0.65)
    outer_walls = (x_norm < 0.10) | (x_norm > 0.90)
    assert np.any(central_cockpit) and np.any(outer_walls)
    assert float(verts[central_cockpit, 1].max()) < float(verts[outer_walls, 1].max()) - 0.10


def _save_view(path: Path, kind: str, color: Tuple[int, int, int] = (242, 205, 55)) -> Path:
    """Synthetic car-like silhouettes on a white background: side, front, top, three_quarter."""
    img = Image.new("RGB", (300, 240), (255, 255, 255))
    d = ImageDraw.Draw(img)
    if kind == "side":
        img = Image.new("RGB", (300, 160), (255, 255, 255))
        d = ImageDraw.Draw(img)
        d.rectangle([20, 40, 280, 110], fill=color)
        d.ellipse([50, 90, 95, 130], fill=(15, 15, 15))
        d.ellipse([205, 90, 250, 130], fill=(15, 15, 15))
    elif kind == "front":
        d.rectangle([60, 60, 240, 180], fill=color)
    elif kind == "top":
        d.rectangle([110, 20, 190, 220], fill=color)
    else:
        d.polygon([(40, 60), (40, 200), (260, 200), (260, 170), (150, 60)], fill=color)
    img.save(path)
    return path


def test_env_names_match_local_triposr_settings():
    """`.env` local TripoSR speed settings use the variable names mesh_generator.py reads."""
    source = (AI_PIPELINE_DIR / "mesh_generator.py").read_text(encoding='utf-8')
    env_file = PROJECT_ROOT / ".env"
    if not env_file.is_file():
        pytest.skip("no .env file")
    keys = {line.split("=", 1)[0].strip() for line in env_file.read_text(encoding='utf-8').splitlines() if "=" in line}
    for name in ("LOCAL_3D_MC_RESOLUTION", "LOCAL_3D_CHUNK_SIZE"):
        assert f'"{name}"' in source
        assert name in keys


def test_orient_long_axis_to_z_rotates_only_clearly_elongated_meshes():
    """Long X axis becomes Z; near-square footprints are untouched."""
    long_x = trimesh.creation.box(extents=(2.0, 0.5, 1.0))
    rotated = mesh_generator._orient_long_axis_to_z(long_x)
    assert np.allclose(rotated.extents, [1.0, 0.5, 2.0], atol=1e-6)
    assert np.allclose(rotated.bounds.mean(axis=0), long_x.bounds.mean(axis=0), atol=1e-6)
    assert np.isclose(rotated.bounds[0, 1], long_x.bounds[0, 1])

    for extents in [(1.2, 0.5, 1.0), (1.0, 0.5, 2.0), (1.0, 1.0, 1.0)]:
        box = trimesh.creation.box(extents=extents)
        assert np.allclose(mesh_generator._orient_long_axis_to_z(box).extents, extents, atol=1e-6)


def test_infer_roles_detect_side_top_and_three_quarter_when_mislabeled(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    """Silhouettes override wrong labels: side photo labeled front, top photo labeled right, etc."""
    paths = [
        _save_view(tmp_path / "a.png", "top"),
        _save_view(tmp_path / "b.png", "side"),
        _save_view(tmp_path / "c.png", "three_quarter"),
        _save_view(tmp_path / "d.png", "front"),
    ]
    with caplog.at_level("WARNING", logger=mesh_generator.__name__):
        infos = mesh_generator._analyze_views(paths, ["right", "front", "back", "front"], None)
    assert [i["role"] for i in infos] == ["top", "left", "three_quarter", "front"]
    assert "disagrees" in " ".join(r.getMessage() for r in caplog.records)

    assert mesh_generator._infer_multiview_role(infos[1]["rgb"], infos[1]["alpha"], "right") == "right"
    # Vertical silhouette is only called top when an elongated side view exists in the set
    assert mesh_generator._infer_multiview_role(infos[0]["rgb"], infos[0]["alpha"], "front") != "top"


def test_select_primary_view_prefers_front_or_three_quarter_over_side_and_top(tmp_path: Path):
    """Labels [right, front, back] on top/side/3-4 photos choose the 3/4 photo as TripoSR input."""
    paths = [
        _save_view(tmp_path / "top.png", "top"),
        _save_view(tmp_path / "side.png", "side"),
        _save_view(tmp_path / "tq.png", "three_quarter"),
    ]
    labels = ["right", "front", "back"]
    assert mesh_generator._select_mock_view_indices(3, labels, image_paths=paths) == (2, 0)
    assert mesh_generator._select_mock_view_indices(3, labels) == (1, 2)

    correct = [
        _save_view(tmp_path / "f.png", "front"),
        _save_view(tmp_path / "s.png", "side"),
        _save_view(tmp_path / "f2.png", "front"),
    ]
    assert mesh_generator._select_mock_view_indices(3, ["front", "left", "back"], image_paths=correct)[0] == 0


def test_projection_excludes_top_and_three_quarter_views_from_color_projection(tmp_path: Path):
    """Red top/3-4 photos never paint the mesh; they only vote on the dominant body color."""
    car = trimesh.creation.box(extents=(0.8, 0.4, 1.8)).subdivide().subdivide()
    car.visual = trimesh.visual.ColorVisuals(
        mesh=car, vertex_colors=np.tile(np.array([242, 205, 55, 255], dtype=np.uint8), (len(car.vertices), 1))
    )
    side = _save_view(tmp_path / "side.png", "side")
    front = _save_view(tmp_path / "front.png", "front")
    top_red = _save_view(tmp_path / "top.png", "top", color=(200, 20, 20))
    tq_red = _save_view(tmp_path / "tq.png", "three_quarter", color=(200, 20, 20))

    out = mesh_generator._apply_multiview_projection_to_mesh(
        car, image_files=[front, side, top_red, tq_red], views=["front", "left", "top", "back"], rembg_session=None
    )
    vc = np.asarray(out.visual.vertex_colors, dtype=np.uint8)
    assert not np.any((vc[:, 0] > 180) & (vc[:, 1] < 60))


def test_dominant_color_vote_pulls_gray_bleed_toward_body_color():
    """Neutral mid-gray body-height side vertices move toward the voted dominant color."""
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    vc = np.tile(np.array([120, 120, 120, 255], dtype=np.uint8), (len(sphere.vertices), 1))
    sphere.visual = trimesh.visual.ColorVisuals(mesh=sphere, vertex_colors=vc)
    vnorm = (sphere.vertices - sphere.vertices.min(axis=0)) / np.ptp(sphere.vertices, axis=0)

    fg = (np.full((20, 40, 3), (120, 200, 30), dtype=np.uint8), np.ones((20, 40), dtype=np.float32))
    dominant = mesh_generator._dominant_body_color([fg])
    assert dominant is not None and dominant[1] > 190

    out = mesh_generator._apply_dominant_color_vote(sphere, vnorm, dominant)
    out_vc = np.asarray(out.visual.vertex_colors, dtype=np.uint8)
    changed = np.any(out_vc[:, :3] != 120, axis=1)
    assert changed.any()
    assert np.all(out_vc[changed, 1] > 120)
    assert mesh_generator._apply_dominant_color_vote(sphere, vnorm, None) is sphere


def test_fit_mesh_height_to_side_view_and_absurd_clamp():
    """Too-tall meshes are rescaled in Y from the side silhouette; no side view only clamps absurd heights."""
    tower = trimesh.creation.box(extents=(1.0, 2.7, 2.4))
    tower.apply_translation([0.0, 5.0, 0.0])
    side_alpha = np.ones((40, 100), dtype=np.float32)  # height/length = 0.4

    fitted = mesh_generator._fit_mesh_height_to_side_view(tower, side_alpha)
    assert np.allclose(fitted.extents, [1.0, 0.96, 2.4], atol=1e-6)
    assert np.isclose(fitted.bounds[0, 1], tower.bounds[0, 1])

    plausible = trimesh.creation.box(extents=(1.0, 1.0, 2.4))
    assert np.allclose(mesh_generator._fit_mesh_height_to_side_view(plausible, side_alpha).extents, plausible.extents)
    assert np.allclose(mesh_generator._fit_mesh_height_to_side_view(plausible).extents, plausible.extents)

    clamped = mesh_generator._fit_mesh_height_to_side_view(tower)
    assert np.isclose(clamped.extents[1] / 2.4, 0.9)

    square_tower = trimesh.creation.box(extents=(1.0, 3.0, 1.0))
    assert np.allclose(mesh_generator._fit_mesh_height_to_side_view(square_tower).extents, square_tower.extents)


@pytest.mark.parametrize("force_cluster", [False, True])
def test_decimate_mesh_preserving_colors(force_cluster: bool, monkeypatch: pytest.MonkeyPatch):
    """Dense meshes shrink toward ~40k faces and keep the top/bottom vertex color split."""
    sphere = trimesh.creation.icosphere(subdivisions=6, radius=1.0)
    assert len(sphere.faces) > mesh_generator.LOCAL_TRIPOSR_DECIMATE_TRIGGER_FACES
    vc = np.tile(np.array([20, 20, 200, 255], dtype=np.uint8), (len(sphere.vertices), 1))
    vc[sphere.vertices[:, 1] > 0] = [220, 30, 30, 255]
    sphere.visual = trimesh.visual.ColorVisuals(mesh=sphere, vertex_colors=vc)
    if force_cluster:
        def no_quadric(self: Any, *args: Any, **kwargs: Any) -> Any:
            raise ImportError("no fast_simplification")

        monkeypatch.setattr(trimesh.Trimesh, "simplify_quadric_decimation", no_quadric)

    out = mesh_generator._decimate_mesh_preserving_colors(sphere)
    assert 10000 < len(out.faces) <= 60000
    out_vc = np.asarray(out.visual.vertex_colors, dtype=np.uint8)
    top = out.vertices[:, 1] > 0.2
    bottom = out.vertices[:, 1] < -0.2
    assert np.all(out_vc[top, 0] > 150) and np.all(out_vc[bottom, 2] > 150)

    small = trimesh.creation.icosphere(subdivisions=2)
    assert mesh_generator._decimate_mesh_preserving_colors(small) is small


def test_foreground_cache_reuses_result_by_image_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Identical image bytes under different paths trigger a single foreground computation."""
    mesh_generator._FOREGROUND_CACHE.clear()
    first = _save_view(tmp_path / "one.png", "front")
    second = tmp_path / "two.png"
    second.write_bytes(first.read_bytes())
    calls = {"n": 0}
    real = mesh_generator._compute_view_foreground_rgba

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(mesh_generator, "_compute_view_foreground_rgba", counting)
    a = mesh_generator._extract_view_foreground_rgba(first)
    b = mesh_generator._extract_view_foreground_rgba(second)
    assert a is not None and b is a
    assert calls["n"] == 1

    mesh_generator._extract_view_foreground_rgba(_save_view(tmp_path / "other.png", "top"))
    assert calls["n"] == 2


def test_generate_via_local_picks_front_reorients_long_axis_and_reuses_rembg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Mislabeled side photo is not the TripoSR input; long axis ends on Z, height fits the side view, one rembg pass per image."""
    import tsr.utils

    mesh_generator._FOREGROUND_CACHE.clear()
    side = _save_view(tmp_path / "side.png", "side", color=(30, 60, 200))
    front = _save_view(tmp_path / "front.png", "front", color=(240, 120, 20))

    remove_calls = {"n": 0}

    def fake_remove_background(image: Image.Image, session: Any = None, **kwargs: Any) -> Image.Image:
        remove_calls["n"] += 1
        rgba = np.asarray(image.convert("RGBA")).copy()
        rgba[:, :, 3] = np.where(rgba[:, :, :3].min(axis=2) > 245, 0, 255)
        return Image.fromarray(rgba, mode="RGBA")

    monkeypatch.setattr(tsr.utils, "remove_background", fake_remove_background)

    seen: Dict[str, Any] = {}
    raw_box = trimesh.creation.box(extents=(2.4, 0.9, 2.0))  # TripoSR frame: +Z up
    raw_box.visual = trimesh.visual.ColorVisuals(
        mesh=raw_box, vertex_colors=np.tile(np.array([242, 205, 55, 255], dtype=np.uint8), (len(raw_box.vertices), 1))
    )

    class FakeModel:
        def __call__(self, images: List[Image.Image], device: str = "cpu") -> str:
            seen["pixels"] = np.asarray(images[0])
            return "codes"

        def extract_mesh(self, scene_codes: Any, has_vertex_color: bool = True, resolution: int = 256) -> List[trimesh.Trimesh]:
            return [raw_box.copy()]

    monkeypatch.setattr(
        mesh_generator, "_get_local_triposr_pipeline", lambda model_id, device, chunk_size: (FakeModel(), object())
    )
    monkeypatch.setenv("LOCAL_3D_DEVICE", "cpu")

    out_glb = tmp_path / "out.glb"
    mesh_generator._generate_via_local([side, front], out_glb, views=["front", "back"])

    assert remove_calls["n"] == 2
    px = seen["pixels"].reshape(-1, 3)
    assert np.sum((px[:, 0] > 200) & (px[:, 2] < 80)) > 0
    assert np.sum((px[:, 2] > 150) & (px[:, 0] < 80)) == 0

    loaded = trimesh.load(str(out_glb), force="mesh")
    ex, ey, ez = loaded.extents
    assert ez > ex * 1.3
    assert ey / ez == pytest.approx(0.4, abs=0.06)


def test_mock_mode_keeps_label_based_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """MOCK_MODE keeps label-based selection and produces a valid GLB."""
    side = _save_view(tmp_path / "side.png", "side")
    front = _save_view(tmp_path / "front.png", "front")
    assert mesh_generator._select_mock_view_indices(2, ["front", "left"]) == (0, 1)
    monkeypatch.setenv("MOCK_MODE", "true")
    out = tmp_path / "mock.glb"
    assert image_to_glb([str(side), str(front)], str(out), views=["front", "back"]) == str(out)
    assert out.read_bytes()[:4] == b"glTF"
