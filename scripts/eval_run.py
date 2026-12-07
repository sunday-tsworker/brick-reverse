#!/usr/bin/env python
"""Run the real conversion on a fixed image set, in-process, and compare with a stored baseline.

Examples (from the project root):
  .venv/bin/python scripts/eval_run.py                       # cold + warm run of the default case
  .venv/bin/python scripts/eval_run.py --no-cold             # skip the cold run (one warm run)
  .venv/bin/python scripts/eval_run.py --engine-only         # stage cache on: reuse mesh + hints, rerun glb_to_ldr only
  .venv/bin/python scripts/eval_run.py --refresh --engine-only   # clear stage cache first, then repopulate
  .venv/bin/python scripts/eval_run.py --config PART_POOL_PRIOR=0 BRICK_DISABLE_HINT_ASSEMBLY=1
  .venv/bin/python scripts/eval_run.py --config-set A:PART_POOL_PRIOR=0 --config-set C:BRICK_USE_BRICKOGNIZE=1
  .venv/bin/python scripts/eval_run.py --strict              # exit 1 if a metric regresses beyond tolerance
  .venv/bin/python scripts/eval_run.py --update-baseline     # overwrite scripts/eval_baseline.json

Cases come from scripts/eval_manifest.json (default: tests/fixtures/yellow_car, views right/front/back).
Debug dumps are disabled (ENABLE_DEBUG_DUMP=false) so runs never trigger debug_runs retention cleanup.
Secrets are never printed; only an allow-list of non-secret flags is recorded in the result file.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

MANIFEST = SCRIPTS / "eval_manifest.json"
BASELINE = SCRIPTS / "eval_baseline.json"
OUT_DIR = ROOT / "eval_out"

# Non-secret flags worth recording / overriding. Flags marked (startup) are read once at import/model load.
FLAG_NAMES = (
    "BRICK_USE_BRICKOGNIZE", "PART_POOL_PRIOR", "PART_POOL_MAX", "RECOG_PRIOR_WEIGHT", "RECOG_TOP_K",
    "RECOG_UNCERTAIN_MARGIN", "RECOG_UNCERTAIN_SCORE", "BRICK_DISABLE_HINT_ASSEMBLY", "BRICK_HINT_MIN_CONF",
    "BRICK_DISABLE_WIDTH_SNAP", "BRICK_TARGET_WIDTH_STUDS", "ENABLE_2D_PART_TAGGING", "ENABLE_VISUAL_PART_MATCHER",
    "BRICK_MULTISCALE_REGIONS", "BRICK_SAM_GRID", "LOCAL_3D_MC_RESOLUTION", "BRICK_REMBG_MODEL",
    "AI_3D_PROVIDER", "MOCK_MODE", "BRICK_STAGE_CACHE",
)

# name -> (direction, absolute tolerance). "lower"/"higher" = which way is better.
METRICS = {
    "distinct_parts": ("higher", 0),
    "total_parts": ("lower", 3),
    "small_plate_share": ("lower", 0.01),
    "hints_count": ("higher", 0),
    "uncertain_share": ("lower", 0.02),
    "brick_overlaps": ("lower", 0),
    "wheel_cyl_hits": ("lower", 0),
}


@contextmanager
def env_overrides(overrides: Dict[str, str]):
    saved = {k: os.environ.get(k) for k in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def parse_kv(items: List[str]) -> Dict[str, str]:
    out = {}
    for it in items:
        if "=" not in it:
            raise SystemExit(f"bad KEY=VAL: {it}")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def load_cases(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data["cases"] if isinstance(data, dict) else data
    for c in cases:
        c["images"] = [str((ROOT / p) if not os.path.isabs(p) else p) for p in c["images"]]
        c.setdefault("resolution", 24)
        c.setdefault("views", None)
    return cases


class Harness:
    """Holds the TestClient and captures per-request latency and hints from backend.main."""

    def __init__(self, skip_preload: bool = False) -> None:
        os.environ.setdefault("MOCK_MODE", "false")
        os.environ["ENABLE_DEBUG_DUMP"] = "false"
        import backend.main as bm
        from fastapi.testclient import TestClient

        self.bm = bm
        if skip_preload:  # models then load lazily, only if a stage-cache miss needs them
            bm._start_model_preload = lambda: None
        self.latency: Dict[str, Any] = {}
        self.hints: Optional[List[Dict[str, Any]]] = None
        orig_run, orig_hints = bm._run_conversion_pipeline, bm._timed_semantic_hints

        def run(*a, **k):
            out = orig_run(*a, **k)
            self.latency = dict(out["latency_ms"])
            return out

        def hints(*a, **k):
            h, ms = orig_hints(*a, **k)
            self.hints = h
            return h, ms

        bm._run_conversion_pipeline, bm._timed_semantic_hints = run, hints
        self.client_cm = TestClient(bm.app)
        self.client = self.client_cm.__enter__()

    def close(self) -> None:
        self.client_cm.__exit__(None, None, None)

    def convert(self, case: Dict[str, Any]) -> Dict[str, Any]:
        from brick_analysis import bom_metrics, check_overlaps

        self.latency, self.hints = {}, None
        files = [("images", (Path(p).name, open(p, "rb"), "image/png")) for p in case["images"]]
        data = {"resolution": str(case["resolution"])}
        if case["views"]:
            data["views"] = json.dumps(case["views"])
        t0 = time.perf_counter()
        r = self.client.post("/api/convert", files=files, data=data)
        wall = time.perf_counter() - t0
        for _, (_, fh, _) in files:
            fh.close()
        if r.status_code != 200:
            raise RuntimeError(f"/api/convert failed: {r.status_code} {r.text[:300]}")
        d = r.json()
        ldr = d["ldr_content"]
        hints = self.hints or []
        n_unc = sum(1 for h in hints if h.get("uncertain"))
        checked, bad, wheels, wheel_hits = check_overlaps(ldr, d["stats"]["dimensions_studs"])
        m = bom_metrics(d["bom"], ldr)
        m.update(
            dims_studs=d["stats"]["dimensions_studs"],
            hints_count=len(hints),
            uncertain_share=round(n_unc / len(hints), 4) if hints else 0.0,
            parts_checked=checked, brick_overlaps=bad, wheels=wheels, wheel_cyl_hits=wheel_hits,
        )
        lat = {k: self.latency.get(k) for k in ("ai_step", "segment_step", "voxel_step", "total")}
        lat["wall_ms"] = round(wall * 1000.0, 1)
        return {"metrics": m, "timings_ms": lat, "ldr_sha": __import__("hashlib").sha256(ldr.encode()).hexdigest()[:16]}


def compare(cur: Dict[str, Any], base: Optional[Dict[str, Any]]):
    """Return rows (metric, base, cur, verdict) and whether any metric regressed."""
    rows, regress = [], False
    for name, (direction, tol) in METRICS.items():
        c = cur.get(name)
        b = None if base is None else base.get(name)
        if b is None:
            rows.append((name, "-", c, "new"))
            continue
        diff = c - b
        if abs(diff) <= tol:
            verdict = "equal"
        elif (diff < 0) == (direction == "lower"):
            verdict = "better"
        else:
            verdict = "WORSE"
            regress = True
        rows.append((name, b, c, f"{verdict} ({diff:+.4g})"))
    if base is not None and cur.get("dims_studs") != base.get("dims_studs"):
        rows.append(("dims_studs", base.get("dims_studs"), cur.get("dims_studs"), "changed"))
    return rows, regress


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--case", action="append", help="only run these case names")
    ap.add_argument("--no-cold", action="store_true", help="skip the cold run")
    ap.add_argument("--engine-only", action="store_true", help="BRICK_STAGE_CACHE=1, reuse cached mesh+hints, one run")
    ap.add_argument("--refresh", action="store_true", help="clear the stage cache before running")
    ap.add_argument("--config", nargs="*", default=[], metavar="KEY=VAL", help="env overrides for the 'default' config")
    ap.add_argument("--config-set", action="append", default=[], metavar="NAME:K=V,K=V",
                    help="additional named config (repeatable); all configs run in this one process")
    ap.add_argument("--baseline", default=str(BASELINE))
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--strict", action="store_true", help="exit 1 when a metric regresses beyond tolerance")
    ap.add_argument("--out", default=str(OUT_DIR / "latest.json"))
    a = ap.parse_args()

    configs: Dict[str, Dict[str, str]] = {"default": parse_kv(a.config)}
    for spec in a.config_set:
        name, _, kvs = spec.partition(":")
        configs[name] = parse_kv([x for x in kvs.split(",") if x])
    if a.engine_only:
        os.environ["BRICK_STAGE_CACHE"] = "1"

    cases = load_cases(Path(a.manifest))
    if a.case:
        cases = [c for c in cases if c["name"] in a.case]
    h = Harness(skip_preload=a.engine_only)
    if a.refresh:
        import importlib.util
        spec = importlib.util.spec_from_file_location("stage_cache", ROOT / "ai-pipeline" / "stage_cache.py")
        sc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sc)
        print(f"stage cache cleared: {sc.clear()} files")

    results: Dict[str, Any] = {"flags": {}, "runs": {}}
    try:
        for cname, overrides in configs.items():
            with env_overrides(overrides):
                results["flags"][cname] = {k: os.environ[k] for k in FLAG_NAMES if k in os.environ}
                for case in cases:
                    tags = ["warm"] if (a.no_cold or a.engine_only) else ["cold", "warm"]
                    key = f"{cname}/{case['name']}"
                    runs = {}
                    for tag in tags:
                        runs[tag] = h.convert(case)
                        t = runs[tag]["timings_ms"]
                        print(f"[{key}] {tag}: wall={t['wall_ms'] / 1000:.1f}s ai={t['ai_step']} seg={t['segment_step']} vox={t['voxel_step']}", flush=True)
                    results["runs"][key] = runs
    finally:
        h.close()

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")

    base_path = Path(a.baseline)
    baseline = json.loads(base_path.read_text(encoding='utf-8')) if base_path.is_file() else {}
    any_regress = False
    for key, runs in results["runs"].items():
        cur = runs.get("warm") or runs["cold"]
        rows, regress = compare(cur["metrics"], baseline.get(key))
        any_regress |= regress
        print(f"\n== {key} vs baseline ==")
        print(f"{'metric':<20}{'baseline':>12}{'current':>12}  verdict")
        for name, b, c, v in rows:
            print(f"{name:<20}{str(b):>12}{str(c):>12}  {v}")
        print(f"top parts: {cur['metrics']['top_parts'][:5]}")
    if a.update_baseline or not base_path.is_file():
        new = dict(baseline)
        for key, runs in results["runs"].items():
            new[key] = (runs.get("warm") or runs["cold"])["metrics"]
        base_path.write_text(json.dumps(new, indent=2, default=str), encoding="utf-8")
        print(f"\nbaseline {'updated' if a.update_baseline else 'created'}: {base_path}")
    print(f"\nresult: {out_path}")
    return 1 if (a.strict and any_regress) else 0


if __name__ == "__main__":
    sys.exit(main())
