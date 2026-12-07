"""Root pytest hooks: assign the `slow` / `realdata` markers without touching test files.

Fast loop:  pytest -q -m "not slow" -n auto
Full run:   pytest -q -n auto
Lists below come from `pytest --durations=25` (tests > ~2 s or loading real models).
"""
from __future__ import annotations

import pytest

SLOW_TESTS = (
    "test_detect_front_back_detail_regions_synthetic",
    "test_local_triposr_provider_and_torchmcubes_shim",
    "test_detect_mislabeled_rear_three_quarter_view_extracts_taillights",
    "test_convert_default_resolution_and_non_int_validation",
    "test_convert_cleans_up_temp_files_when_debug_dump_disabled",
    "test_convert_real_ai_pipeline_mock_mode_end_to_end",
    "test_curved_obj_sphere_no_ldraw_overlap",
    "test_mock_mode_generates_colorful_glb_and_converts_to_ldr",
    "test_producer_detect_regions_synthetic_matches_schema",
)
REALDATA_TESTS = (
    "test_real_debug_glb_",
    "test_real_debug_run_inputs_if_present",
)


def pytest_collection_modifyitems(config, items):
    for item in items:
        name = item.originalname or item.name
        if any(name == s or name.startswith(s) for s in SLOW_TESTS):
            item.add_marker(pytest.mark.slow)
        if any(name.startswith(s) for s in REALDATA_TESTS):
            item.add_marker(pytest.mark.realdata)
