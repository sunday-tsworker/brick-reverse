"""Tests for the Brick Reverse AI FastAPI backend and Run Artifact Logger."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
from pathlib import Path
import re
import sys
import time
from typing import List, Optional, Sequence

from fastapi import BackgroundTasks, Response, UploadFile
from fastapi.testclient import TestClient
from starlette.datastructures import Headers
import numpy as np
import pytest
import trimesh

# Ensure brick-reverse-ai root is importable when running pytest directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import backend.main as backend_main


def _create_colored_glb(output_glb_path: str) -> str:
    """Create a real colored .glb box using trimesh for end-to-end engine testing."""
    box = trimesh.creation.box(extents=[2.0, 1.0, 1.0])
    colors = np.tile(np.array([201, 26, 9, 255], dtype=np.uint8), (len(box.vertices), 1))
    box.visual = trimesh.visual.ColorVisuals(vertex_colors=colors)
    box.export(output_glb_path)
    return output_glb_path


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("DEBUG_DIR", str(tmp_path / "debug_runs"))
    monkeypatch.setenv("ENABLE_DEBUG_DUMP", "true")
    return TestClient(backend_main.app)


def test_cors_allows_localhost_3000(client: TestClient) -> None:
    response = client.options(
        "/api/convert",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_convert_success_dumps_all_artifacts_and_returns_run_id(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MOCK_MODE", "true")
    monkeypatch.setenv("MOCK_SHAPE", "sphere")

    def fake_image_to_glb(image_path: str, output_glb_path: str) -> str:
        img_p = Path(image_path)
        assert img_p.is_file()
        assert img_p.name == "01_input.png"
        assert img_p.read_bytes() == b"fake-png-content"
        return _create_colored_glb(output_glb_path)

    monkeypatch.setattr(backend_main, "image_to_glb", fake_image_to_glb)

    response = client.post(
        "/api/convert",
        files={"image": ("sample.png", b"fake-png-content", "image/png")},
        data={"resolution": "16"},
    )
    assert response.status_code == 200
    payload = response.json()

    run_id = payload["run_id"]
    assert re.match(r"^\d{8}_\d{6}_[0-9a-f]{8}$", run_id)
    assert isinstance(payload["ldr_content"], str)
    assert "1 4 " in payload["ldr_content"]
    assert len(payload["bom"]) > 0
    assert payload["stats"]["total_bricks"] > 0
    assert payload["stats"]["dimensions_studs"]["x"] == 16

    run_dir = tmp_path / "debug_runs" / run_id
    assert run_dir.is_dir()
    assert (run_dir / "01_input.png").read_bytes() == b"fake-png-content"
    assert (run_dir / "02_intermediate.glb").is_file()
    assert (run_dir / "02_intermediate.glb").stat().st_size > 0
    assert (run_dir / "03_output.ldr").read_text(encoding="utf-8") == payload["ldr_content"]

    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["run_id"] == run_id
    assert metadata["status"] == "success"
    assert metadata["error_traceback"] is None
    assert metadata["input_params"]["resolution"] == 16
    assert metadata["input_params"]["mock_mode"] is True
    assert metadata["latency_ms"]["ai_step"] >= 0
    assert metadata["latency_ms"]["voxel_step"] >= 0
    assert metadata["latency_ms"]["total"] >= 0
    assert metadata["bom"] == payload["bom"]
    assert metadata["stats"] == payload["stats"]


def test_convert_cleans_up_temp_files_when_debug_dump_disabled(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENABLE_DEBUG_DUMP", "false")
    captured_paths: List[Path] = []

    def fake_image_to_glb(image_path: str, output_glb_path: str) -> str:
        img_p = Path(image_path)
        glb_p = Path(output_glb_path)
        captured_paths.extend([img_p, glb_p, img_p.parent])
        return _create_colored_glb(output_glb_path)

    monkeypatch.setattr(backend_main, "image_to_glb", fake_image_to_glb)

    response = client.post(
        "/api/convert",
        files={"image": ("sample.png", b"fake-png-content", "image/png")},
        data={"resolution": "16"},
    )
    assert response.status_code == 200
    assert "run_id" in response.json()
    assert not (tmp_path / "debug_runs").exists()
    for p in captured_paths:
        assert not p.exists()


def test_convert_rejects_invalid_resolution(client: TestClient) -> None:
    for bad_res in ("8", "64"):
        response = client.post(
            "/api/convert",
            files={"image": ("sample.png", b"fake-png", "image/png")},
            data={"resolution": bad_res},
        )
        assert response.status_code == 400
        assert isinstance(response.json().get("detail"), str)


def test_convert_rejects_invalid_file_type(client: TestClient) -> None:
    response = client.post(
        "/api/convert",
        files={"image": ("malware.exe", b"mz", "application/octet-stream")},
        data={"resolution": "24"},
    )
    assert response.status_code == 400
    assert isinstance(response.json().get("detail"), str)


def test_convert_rejects_empty_file(client: TestClient) -> None:
    response = client.post(
        "/api/convert",
        files={"image": ("empty.jpg", b"", "image/jpeg")},
        data={"resolution": "24"},
    )
    assert response.status_code == 400
    assert isinstance(response.json().get("detail"), str)


def test_convert_logs_failed_metadata_and_traceback_when_ai_fails(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_image_to_glb(image_path: str, output_glb_path: str) -> str:
        raise RuntimeError("AI GPU out of memory")

    monkeypatch.setattr(backend_main, "image_to_glb", failing_image_to_glb)

    response = client.post(
        "/api/convert",
        files={"image": ("model.webp", b"webp-bytes", "image/webp")},
        data={"resolution": "24"},
    )
    assert response.status_code == 500
    detail = response.json().get("detail", "")
    assert "AI GPU out of memory" in detail

    run_dirs = list((tmp_path / "debug_runs").iterdir())
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    assert (run_dir / "01_input.webp").read_bytes() == b"webp-bytes"
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "failed"
    assert "AI GPU out of memory" in metadata["error_traceback"]
    assert metadata["latency_ms"]["ai_step"] >= 0
    assert metadata["latency_ms"]["voxel_step"] is None


def test_convert_logs_failed_metadata_when_engine_fails(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def bad_glb_generator(image_path: str, output_glb_path: str) -> str:
        Path(output_glb_path).write_bytes(b"corrupted-not-a-glb")
        return output_glb_path

    monkeypatch.setattr(backend_main, "image_to_glb", bad_glb_generator)

    response = client.post(
        "/api/convert",
        files={"image": ("model.jpg", b"jpg-bytes", "image/jpeg")},
        data={"resolution": "24"},
    )
    assert response.status_code == 500
    assert isinstance(response.json().get("detail"), str)

    run_dirs = list((tmp_path / "debug_runs").iterdir())
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    assert (run_dir / "01_input.jpg").read_bytes() == b"jpg-bytes"
    assert (run_dir / "02_intermediate.glb").read_bytes() == b"corrupted-not-a-glb"
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "failed"
    assert metadata["error_traceback"]
    assert metadata["latency_ms"]["ai_step"] >= 0
    assert metadata["latency_ms"]["voxel_step"] >= 0


def test_convert_default_resolution_and_non_int_validation(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_image_to_glb(image_path: str, output_glb_path: str) -> str:
        return _create_colored_glb(output_glb_path)

    monkeypatch.setattr(backend_main, "image_to_glb", fake_image_to_glb)

    ok_resp = client.post(
        "/api/convert",
        files={"image": ("sample.png", b"fake-png", "image/png")},
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["stats"]["dimensions_studs"]["x"] == 24

    bad_resp = client.post(
        "/api/convert",
        files={"image": ("sample.png", b"fake-png", "image/png")},
        data={"resolution": "not-an-int"},
    )
    assert bad_resp.status_code == 400
    assert isinstance(bad_resp.json().get("detail"), str)


def test_debug_runs_list_limit_20_and_detail_endpoints(
    client: TestClient,
    tmp_path: Path,
) -> None:
    debug_dir = tmp_path / "debug_runs"
    debug_dir.mkdir(parents=True, exist_ok=True)

    # Seed 25 runs to verify newest-20 limit and ordering
    for idx in range(25):
        run_id = f"20261202_{idx:06d}_abcd{idx:04x}"
        run_dir = debug_dir / run_id
        run_dir.mkdir()
        ldr_text = f"0 Run {idx}\n1 4 0 -24 0 1 0 0 0 1 0 0 0 1 3001.dat\n"
        (run_dir / "03_output.ldr").write_text(ldr_text, encoding="utf-8")
        (run_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "timestamp": f"2026-12-02T15:{idx:02d}:00+07:00",
                    "input_params": {"resolution": 24, "mock_mode": True},
                    "latency_ms": {"ai_step": 1.0, "voxel_step": 2.0, "total": 3.0},
                    "bom": [{"part_id": "3001", "part_name": "Brick 2 x 4", "color_id": 4, "count": 1}],
                    "stats": {"total_bricks": idx + 1, "dimensions_studs": {"x": 4, "y_plates": 3, "z": 2}},
                    "status": "success" if idx % 2 == 0 else "failed",
                    "error_traceback": None,
                }
            ),
            encoding="utf-8",
        )

    list_resp = client.get("/api/debug/runs")
    assert list_resp.status_code == 200
    runs = list_resp.json()
    assert len(runs) == 20
    # Most recent run (idx=24) must come first
    assert runs[0]["run_id"] == "20261202_000024_abcd0018"
    assert runs[0]["total_bricks"] == 25
    assert set(runs[0].keys()) == {"run_id", "status", "timestamp", "total_bricks"}

    target_run_id = runs[0]["run_id"]
    detail_resp = client.get(f"/api/debug/runs/{target_run_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["run_id"] == target_run_id
    assert detail["metadata"]["stats"]["total_bricks"] == 25
    assert "1 4 0 -24 0" in detail["ldr_content"]
    assert detail["ldr_url"] == f"/api/debug/runs/{target_run_id}/ldr"

    raw_ldr_resp = client.get(detail["ldr_url"])
    assert raw_ldr_resp.status_code == 200
    assert raw_ldr_resp.text == detail["ldr_content"]

    assert client.get("/api/debug/runs/20261202_000000_notfound").status_code == 404
    assert client.get("/api/debug/runs/invalid.run!").status_code == 400


def test_convert_real_ai_pipeline_mock_mode_end_to_end(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MOCK_MODE", "true")
    monkeypatch.setenv("MOCK_SHAPE", "sphere")
    monkeypatch.setenv("MOCK_SHAPE", "cube")

    response = client.post(
        "/api/convert",
        files={"image": ("real_mock.png", b"dummy-image-bytes", "image/png")},
        data={"resolution": "16"},
    )
    assert response.status_code == 200
    payload = response.json()
    run_id = payload["run_id"]
    run_dir = tmp_path / "debug_runs" / run_id
    assert (run_dir / "01_input.png").is_file()
    assert (run_dir / "02_intermediate.glb").is_file()
    assert (run_dir / "03_output.ldr").is_file()
    assert (run_dir / "metadata.json").is_file()

    # Reload via debug endpoint
    replay = client.get(f"/api/debug/runs/{run_id}").json()
    assert replay["ldr_content"] == payload["ldr_content"]
    assert replay["metadata"]["status"] == "success"
    assert replay["metadata"]["input_params"]["mock_mode"] is True


def test_cleanup_debug_runs_retention_days_and_max_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    debug_dir = tmp_path / "debug_runs"
    debug_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DEBUG_DIR", str(debug_dir))
    monkeypatch.setenv("DEBUG_RETENTION_DAYS", "7")
    monkeypatch.setenv("DEBUG_MAX_RUNS", "2")

    now = time.time()
    old_dir = debug_dir / "20261101_000000_old00001"
    recent_1 = debug_dir / "20261202_100000_rec00001"
    recent_2 = debug_dir / "20261202_110000_rec00002"
    recent_3 = debug_dir / "20261202_120000_rec00003"

    for d, age_seconds in (
        (old_dir, 8 * 86400),
        (recent_1, 3 * 3600),
        (recent_2, 2 * 3600),
        (recent_3, 1 * 3600),
    ):
        d.mkdir()
        (d / "metadata.json").write_text("{}", encoding="utf-8")
        mtime = now - age_seconds
        os.utime(d, (mtime, mtime))

    with caplog.at_level(logging.INFO, logger=backend_main.logger.name):
        deleted = backend_main.cleanup_debug_runs()

    # old_dir removed by age (>7 days), recent_1 removed by max_runs (keep 2 newest)
    assert deleted == 2
    assert not old_dir.exists()
    assert not recent_1.exists()
    assert recent_2.exists()
    assert recent_3.exists()
    assert "2 thư mục" in caplog.text


def test_lifespan_startup_and_background_task_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    debug_dir = tmp_path / "debug_runs"
    debug_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DEBUG_DIR", str(debug_dir))
    monkeypatch.setenv("ENABLE_DEBUG_DUMP", "true")
    monkeypatch.setenv("DEBUG_RETENTION_DAYS", "7")
    monkeypatch.setenv("DEBUG_MAX_RUNS", "2")
    monkeypatch.setenv("MOCK_MODE", "true")
    monkeypatch.setenv("MOCK_SHAPE", "sphere")

    now = time.time()
    stale_dir = debug_dir / "20261001_000000_stale001"
    keep_1 = debug_dir / "20261202_100000_keep0001"
    keep_2 = debug_dir / "20261202_110000_keep0002"
    for d, age_seconds in (
        (stale_dir, 10 * 86400),
        (keep_1, 7200),
        (keep_2, 3600),
    ):
        d.mkdir()
        os.utime(d, (now - age_seconds, now - age_seconds))

    # Entering TestClient triggers FastAPI lifespan startup cleanup
    with TestClient(backend_main.app) as c:
        assert not stale_dir.exists()
        assert keep_1.exists()
        assert keep_2.exists()

        # Converting adds a 3rd recent run -> BackgroundTasks runs cleanup_debug_runs() -> keeps 2 newest
        resp = c.post(
            "/api/convert",
            files={"image": ("cube.png", b"dummy-bytes", "image/png")},
            data={"resolution": "16"},
        )
        assert resp.status_code == 200
        new_run_dir = debug_dir / resp.json()["run_id"]

    remaining_dirs = sorted(p.name for p in debug_dir.iterdir() if p.is_dir())
    assert len(remaining_dirs) == 2
    assert not keep_1.exists()
    assert keep_2.exists()
    assert new_run_dir.exists()


def test_convert_exposes_run_id_and_mock_mode_headers_with_cors(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_image_to_glb(image_path: str, output_glb_path: str) -> str:
        return _create_colored_glb(output_glb_path)

    monkeypatch.setattr(backend_main, "image_to_glb", fake_image_to_glb)

    monkeypatch.setenv("MOCK_MODE", "true")
    monkeypatch.setenv("MOCK_SHAPE", "sphere")
    mock_resp = client.post(
        "/api/convert",
        headers={"Origin": "http://localhost:3000"},
        files={"image": ("sample.png", b"fake-png-content", "image/png")},
        data={"resolution": "16"},
    )
    assert mock_resp.status_code == 200
    mock_payload = mock_resp.json()
    assert mock_resp.headers.get("x-run-id") == mock_payload["run_id"]
    assert mock_resp.headers.get("x-mock-mode") == "true"
    assert mock_resp.headers.get("access-control-allow-origin") == "http://localhost:3000"
    exposed = {
        h.strip().lower()
        for h in mock_resp.headers.get("access-control-expose-headers", "").split(",")
        if h.strip()
    }
    assert {"x-run-id", "x-mock-mode"}.issubset(exposed)

    monkeypatch.setenv("MOCK_MODE", "false")
    live_resp = client.post(
        "/api/convert",
        headers={"Origin": "http://localhost:3000"},
        files={"image": ("sample.png", b"fake-png-content", "image/png")},
        data={"resolution": "16"},
    )
    assert live_resp.status_code == 200
    live_payload = live_resp.json()
    assert live_resp.headers.get("x-run-id") == live_payload["run_id"]
    assert live_resp.headers.get("x-mock-mode") == "false"


def test_load_project_env_does_not_override_existing_vars_and_logs_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    env_file = tmp_path / ".env"
    secret_key = "super-secret-api-key-do-not-log"
    env_file.write_text(
        "\n".join(
            [
                "MOCK_MODE=true",
                "MOCK_SHAPE=cube",
                "AI_3D_PROVIDER=tripo3d",
                f"AI_3D_API_KEY={secret_key}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(backend_main, "ENV_FILE", env_file)
    monkeypatch.setenv("DEBUG_DIR", str(tmp_path / "debug_runs"))
    # Pre-set AI_3D_PROVIDER in OS environment; .env must NOT overwrite it.
    monkeypatch.setenv("AI_3D_PROVIDER", "replicate")

    managed_keys = ("MOCK_MODE", "MOCK_SHAPE", "AI_3D_API_KEY")
    previous_values = {key: os.environ.get(key) for key in managed_keys}
    for key in managed_keys:
        os.environ.pop(key, None)

    try:
        with caplog.at_level(logging.INFO, logger=backend_main.logger.name):
            with TestClient(backend_main.app):
                assert os.environ.get("MOCK_MODE") == "true"
                assert os.environ.get("MOCK_SHAPE") == "cube"
                assert os.environ.get("AI_3D_API_KEY") == secret_key
                assert os.environ.get("AI_3D_PROVIDER") == "replicate"

        assert "MOCK_MODE=true" in caplog.text
        assert "MOCK_SHAPE=cube" in caplog.text
        assert "AI_3D_PROVIDER=replicate" in caplog.text
        assert secret_key not in caplog.text

        # Also verify non-mock startup logging never logs the API key value
        caplog.clear()
        os.environ["MOCK_MODE"] = "false"
        with caplog.at_level(logging.INFO, logger=backend_main.logger.name):
            with TestClient(backend_main.app):
                pass

        assert "MOCK_MODE=false" in caplog.text
        assert "AI_3D_PROVIDER=replicate" in caplog.text
        assert "AI_3D_API_KEY=configured" in caplog.text
        assert secret_key not in caplog.text
    finally:
        for key, prev in previous_values.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev


def test_convert_multi_image_with_views_dumps_artifacts_and_passes_args(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_call: dict = {}

    def fake_image_to_glb(
        image_paths: str | Sequence[str],
        output_glb_path: str,
        views: Optional[Sequence[str]] = None,
    ) -> str:
        captured_call["image_paths"] = image_paths
        captured_call["views"] = views
        return _create_colored_glb(output_glb_path)

    monkeypatch.setattr(backend_main, "image_to_glb", fake_image_to_glb)

    response = client.post(
        "/api/convert",
        files=[
            ("images", ("front.png", b"png-front", "image/png")),
            ("images", ("left.jpg", b"jpg-left", "image/jpeg")),
        ],
        data={"views": '["Front", "LEFT"]', "resolution": "16"},
    )
    assert response.status_code == 200
    payload = response.json()
    run_id = payload["run_id"]

    assert isinstance(captured_call["image_paths"], list)
    assert [Path(p).name for p in captured_call["image_paths"]] == [
        "01_input_01.png",
        "01_input_02.jpg",
    ]
    assert captured_call["views"] == ["front", "left"]

    run_dir = tmp_path / "debug_runs" / run_id
    assert (run_dir / "01_input_01.png").read_bytes() == b"png-front"
    assert (run_dir / "01_input_02.jpg").read_bytes() == b"jpg-left"
    assert not (run_dir / "01_input.png").exists()

    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    input_params = metadata["input_params"]
    assert input_params["filename"] == "front.png"
    assert input_params["filenames"] == ["front.png", "left.jpg"]
    assert input_params["image_count"] == 2
    assert input_params["views"] == ["front", "left"]


def test_convert_multi_image_without_views_passes_none(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_call: dict = {}

    def fake_image_to_glb(
        image_paths: str | Sequence[str],
        output_glb_path: str,
        views: Optional[Sequence[str]] = None,
    ) -> str:
        captured_call["image_paths"] = image_paths
        captured_call["views"] = views
        return _create_colored_glb(output_glb_path)

    monkeypatch.setattr(backend_main, "image_to_glb", fake_image_to_glb)

    response = client.post(
        "/api/convert",
        files=[
            ("images", ("a.png", b"img-a", "image/png")),
            ("images", ("b.webp", b"img-b", "image/webp")),
        ],
        data={"resolution": "16"},
    )
    assert response.status_code == 200
    run_id = response.json()["run_id"]

    assert isinstance(captured_call["image_paths"], list)
    assert len(captured_call["image_paths"]) == 2
    assert captured_call["views"] is None

    metadata = json.loads(
        (tmp_path / "debug_runs" / run_id / "metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["input_params"]["image_count"] == 2
    assert metadata["input_params"]["filenames"] == ["a.png", "b.webp"]
    assert metadata["input_params"]["views"] is None


def test_convert_multi_image_validation_errors(client: TestClient) -> None:
    # No image uploaded
    no_img_resp = client.post("/api/convert", data={"resolution": "24"})
    assert no_img_resp.status_code == 400
    assert no_img_resp.json()["detail"] == "Vui lòng tải lên ít nhất 1 ảnh đầu vào."

    # > 6 images uploaded
    too_many_files = [
        ("images", (f"view_{i}.png", b"png-bytes", "image/png")) for i in range(7)
    ]
    too_many_resp = client.post(
        "/api/convert",
        files=too_many_files,
        data={"resolution": "24"},
    )
    assert too_many_resp.status_code == 400
    assert "tối đa 6 ảnh" in too_many_resp.json()["detail"]

    two_valid_files = [
        ("images", ("front.png", b"png-1", "image/png")),
        ("images", ("left.png", b"png-2", "image/png")),
    ]

    # Invalid views JSON
    for bad_views in ("not-json", '{"front": 1}', "[1, 2]"):
        bad_json_resp = client.post(
            "/api/convert",
            files=two_valid_files,
            data={"views": bad_views, "resolution": "24"},
        )
        assert bad_json_resp.status_code == 400
        assert isinstance(bad_json_resp.json().get("detail"), str)

    # Mismatched views count
    mismatch_resp = client.post(
        "/api/convert",
        files=two_valid_files,
        data={"views": '["front"]', "resolution": "24"},
    )
    assert mismatch_resp.status_code == 400
    assert "khớp" in mismatch_resp.json()["detail"]

    # Invalid view label
    bad_label_resp = client.post(
        "/api/convert",
        files=two_valid_files,
        data={"views": '["front", "bottom_diagonal"]', "resolution": "24"},
    )
    assert bad_label_resp.status_code == 400
    assert "không hợp lệ" in bad_label_resp.json()["detail"]


def test_convert_ignores_empty_placeholder_when_valid_image_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEBUG_DIR", str(tmp_path / "debug_runs"))
    monkeypatch.setenv("ENABLE_DEBUG_DUMP", "true")

    def fake_image_to_glb(image_path: str, output_glb_path: str) -> str:
        assert Path(image_path).name == "01_input.png"
        return _create_colored_glb(output_glb_path)

    monkeypatch.setattr(backend_main, "image_to_glb", fake_image_to_glb)

    placeholder = UploadFile(
        file=io.BytesIO(b""),
        filename="",
        size=0,
        headers=Headers({"content-type": "application/octet-stream"}),
    )
    valid_upload = UploadFile(
        file=io.BytesIO(b"valid-png"),
        filename="valid.png",
        size=9,
        headers=Headers({"content-type": "image/png"}),
    )

    payload = asyncio.run(
        backend_main.convert_image(
            response=Response(),
            background_tasks=BackgroundTasks(),
            images=[placeholder],
            image=[valid_upload],
            views=None,
            resolution=16,
        )
    )
    run_dir = tmp_path / "debug_runs" / payload["run_id"]
    assert (run_dir / "01_input.png").read_bytes() == b"valid-png"
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["input_params"]["image_count"] == 1
    assert metadata["input_params"]["filenames"] == ["valid.png"]


# ---------------------------------------------------------------------------
# S3: background model preload in lifespan()
# ---------------------------------------------------------------------------


@pytest.fixture()
def restore_preload_state():
    """Leave the module-level preload event in the 'done' state after each test."""
    yield
    backend_main._PRELOAD_DONE.set()


def _fake_preload_modules(calls: List[str], fail: Optional[str] = None):
    """Build fake ai-pipeline modules whose loader functions record calls."""
    from types import SimpleNamespace

    def _rec(name: str):
        def _inner(*args, **kwargs):
            calls.append(name)
            if fail == name:
                raise RuntimeError(f"boom {name}")
            return (object(), object())

        return _inner

    mesh = SimpleNamespace(
        LOCAL_TRIPOSR_DEFAULT_MODEL="stabilityai/TripoSR",
        LOCAL_TRIPOSR_DEFAULT_CHUNK_SIZE=8192,
        _select_local_device=lambda _torch: "cpu",
        _get_local_triposr_pipeline=_rec("triposr"),
    )
    seg = SimpleNamespace(
        DEFAULT_CLIPSEG_MODEL="CIDAS/clipseg-rd64-refined",
        _load_clipseg_pipeline=_rec("clipseg"),
    )
    vm = SimpleNamespace(
        DEFAULT_DINOV2_MODEL="facebook/dinov2-small",
        DEFAULT_SAM_MODEL="Zigeng/SlimSAM-uniform-50",
        _select_device=lambda _torch: "cpu",
        _load_dinov2=_rec("dinov2"),
        _load_sam=_rec("sam"),
        build_or_load_ldraw_reference_index=_rec("index"),
    )
    return {"mesh_generator": mesh, "part_segmenter": seg, "visual_matcher": vm}


def test_preload_skipped_entirely_in_mock_mode(
    monkeypatch: pytest.MonkeyPatch,
    restore_preload_state,
) -> None:
    monkeypatch.setenv("MOCK_MODE", "true")
    monkeypatch.setattr(
        backend_main,
        "_load_ai_pipeline_module",
        lambda name: pytest.fail("models must not be loaded in MOCK_MODE"),
    )
    assert backend_main._start_model_preload() is None
    assert backend_main._PRELOAD_DONE.is_set()


def test_preload_loads_all_models_in_background_thread(
    monkeypatch: pytest.MonkeyPatch,
    restore_preload_state,
) -> None:
    monkeypatch.setenv("MOCK_MODE", "false")
    monkeypatch.setenv("AI_3D_PROVIDER", "local")
    monkeypatch.setitem(sys.modules, "torch", object())
    calls: List[str] = []
    modules = _fake_preload_modules(calls)
    monkeypatch.setattr(backend_main, "_load_ai_pipeline_module", modules.get)

    thread = backend_main._start_model_preload()
    assert thread is not None
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert backend_main._PRELOAD_DONE.is_set()
    assert sorted(calls) == sorted(["triposr", "dinov2", "sam", "index", "clipseg"])


def test_preload_skips_triposr_when_provider_not_local(
    monkeypatch: pytest.MonkeyPatch,
    restore_preload_state,
) -> None:
    monkeypatch.setenv("MOCK_MODE", "false")
    monkeypatch.setenv("AI_3D_PROVIDER", "tripo3d")
    monkeypatch.setitem(sys.modules, "torch", object())
    calls: List[str] = []
    monkeypatch.setattr(
        backend_main, "_load_ai_pipeline_module", _fake_preload_modules(calls).get
    )
    backend_main._preload_models()
    assert "triposr" not in calls
    assert {"dinov2", "sam", "index", "clipseg"} <= set(calls)


def test_preload_failures_are_logged_and_never_fatal(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    restore_preload_state,
) -> None:
    monkeypatch.setenv("MOCK_MODE", "false")
    monkeypatch.setenv("AI_3D_PROVIDER", "local")
    monkeypatch.setitem(sys.modules, "torch", object())
    calls: List[str] = []
    monkeypatch.setattr(
        backend_main,
        "_load_ai_pipeline_module",
        _fake_preload_modules(calls, fail="triposr").get,
    )
    backend_main._PRELOAD_DONE.clear()
    with caplog.at_level(logging.WARNING, logger=backend_main.logger.name):
        backend_main._preload_models()  # must not raise
    assert backend_main._PRELOAD_DONE.is_set()
    assert {"sam", "dinov2", "index", "clipseg"} <= set(calls)
    assert any("TripoSR" in rec.getMessage() for rec in caplog.records)

    # A catastrophic module-loading failure still leaves the event set and does not raise.
    def exploding_loader(name: str):
        raise RuntimeError("cannot import")

    monkeypatch.setattr(backend_main, "_load_ai_pipeline_module", exploding_loader)
    backend_main._PRELOAD_DONE.clear()
    backend_main._preload_models()
    assert backend_main._PRELOAD_DONE.is_set()


def test_startup_not_blocked_and_requests_wait_for_preload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    restore_preload_state,
) -> None:
    import threading

    monkeypatch.setenv("DEBUG_DIR", str(tmp_path / "debug_runs"))
    monkeypatch.setenv("MOCK_MODE", "false")
    release = threading.Event()
    started = threading.Event()

    def slow_preload() -> None:
        started.set()
        release.wait(timeout=10)
        backend_main._PRELOAD_DONE.set()

    monkeypatch.setattr(backend_main, "_preload_models", slow_preload)

    begin = time.perf_counter()
    with TestClient(backend_main.app) as c:
        # Lifespan startup returned while preload is still running.
        assert time.perf_counter() - begin < 5
        assert started.wait(timeout=5)
        assert not backend_main._PRELOAD_DONE.is_set()
        assert c.get("/health").json() == {"status": "ok"}

        waiter = threading.Thread(target=backend_main._wait_for_model_preload)
        waiter.start()
        time.sleep(0.1)
        assert waiter.is_alive()  # request path blocks until preload is done
        release.set()
        waiter.join(timeout=5)
        assert not waiter.is_alive()


# ---------------------------------------------------------------------------
# S4: concurrent semantic-hint detection; S8: split latency keys
# ---------------------------------------------------------------------------


def _pipeline_paths(tmp_path: Path):
    img = tmp_path / "01_input.png"
    img.write_bytes(b"fake-png")
    return [img], tmp_path / "02_intermediate.glb", tmp_path / "03_output.ldr"


def test_segmentation_runs_concurrently_with_image_to_glb(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    monkeypatch.setenv("MOCK_MODE", "true")
    seg_started = threading.Event()
    seen_during_ai: List[bool] = []

    def fake_detect(paths, views=None):
        seg_started.set()
        return None

    def fake_image_to_glb(image_path, output_glb_path, views=None):
        # Segmentation must start while mesh generation is still running.
        seen_during_ai.append(seg_started.wait(timeout=5))
        return _create_colored_glb(output_glb_path)

    monkeypatch.setattr(backend_main, "_detect_semantic_hints_safely", fake_detect)
    monkeypatch.setattr(backend_main, "image_to_glb", fake_image_to_glb)

    images, glb, ldr = _pipeline_paths(tmp_path)
    out = backend_main._run_conversion_pipeline(images, glb, ldr, 16, True, ["front"])
    assert seen_during_ai == [True]
    assert out["result"]["stats"]["total_bricks"] > 0


def test_segmentation_exception_is_non_fatal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MOCK_MODE", "true")

    def boom(paths, views=None):
        raise RuntimeError("segmentation exploded")

    monkeypatch.setattr(backend_main, "_detect_semantic_hints_safely", boom)
    monkeypatch.setattr(
        backend_main,
        "image_to_glb",
        lambda image_path, output_glb_path, views=None: _create_colored_glb(output_glb_path),
    )

    images, glb, ldr = _pipeline_paths(tmp_path)
    out = backend_main._run_conversion_pipeline(images, glb, ldr, 16, True, None)
    assert out["result"]["bom"]
    assert out["latency_ms"]["segment_step"] is not None


def test_segmentation_hints_are_forwarded_to_engine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MOCK_MODE", "true")
    hints = [{"category": "wheel", "view": "left"}]
    captured = {}

    def fake_glb_to_ldr(glb_path, resolution=24, semantic_hints=None):
        captured["hints"] = semantic_hints
        return {
            "ldr_content": "0 test\n",
            "bom": [],
            "stats": {
                "total_bricks": 0,
                "dimensions_studs": {"x": 1, "y_plates": 1, "z": 1},
            },
        }

    monkeypatch.setattr(backend_main, "_detect_semantic_hints_safely", lambda p, views=None: hints)
    monkeypatch.setattr(backend_main, "glb_to_ldr", fake_glb_to_ldr)
    monkeypatch.setattr(
        backend_main,
        "image_to_glb",
        lambda image_path, output_glb_path, views=None: _create_colored_glb(output_glb_path),
    )
    images, glb, ldr = _pipeline_paths(tmp_path)
    backend_main._run_conversion_pipeline(images, glb, ldr, 16, True, None)
    assert captured["hints"] == hints


def test_ai_failure_reports_latency_keys_including_segment_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MOCK_MODE", "true")

    def failing_image_to_glb(image_path, output_glb_path, views=None):
        raise RuntimeError("AI GPU out of memory")

    monkeypatch.setattr(backend_main, "image_to_glb", failing_image_to_glb)
    images, glb, ldr = _pipeline_paths(tmp_path)
    with pytest.raises(backend_main._PipelineExecutionError) as exc_info:
        backend_main._run_conversion_pipeline(images, glb, ldr, 16, True, None)
    lat = exc_info.value.latency_ms
    assert lat["ai_step"] is not None
    assert {"segment_step", "voxel_step", "total"} <= set(lat)


def test_latency_split_keys_written_to_metadata(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MOCK_MODE", "true")

    def fake_image_to_glb(image_path: str, output_glb_path: str) -> str:
        return _create_colored_glb(output_glb_path)

    monkeypatch.setattr(backend_main, "image_to_glb", fake_image_to_glb)
    response = client.post(
        "/api/convert",
        files={"image": ("cube.png", b"fake-png-content", "image/png")},
        data={"resolution": "16"},
    )
    assert response.status_code == 200
    run_dir = tmp_path / "debug_runs" / response.json()["run_id"]
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    latency = metadata["latency_ms"]
    # Legacy keys are kept; segment_step is the new addition.
    assert set(latency) >= {"ai_step", "segment_step", "voxel_step", "total"}
    for key in ("ai_step", "segment_step", "voxel_step", "total"):
        assert isinstance(latency[key], (int, float)) and latency[key] >= 0
