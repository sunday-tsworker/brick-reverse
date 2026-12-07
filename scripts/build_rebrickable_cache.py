#!/usr/bin/env python3
"""Build the Speed Champions part prior + BrickLink/Rebrickable->LDraw id map from the Rebrickable API (run once).

Usage: .venv/bin/python scripts/build_rebrickable_cache.py [--max-sets 100] [--max-requests 380] [--max-seconds 420]
All HTTP responses are cached on disk, so re-running costs no requests. The API key is never printed.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ai-pipeline"))

import part_id_map  # noqa: E402
import rebrickable_client as rc  # noqa: E402

PRIOR_PATH = rc.CACHE_DIR / "speed_champions_part_prior.json"
_SKIP_NAME = re.compile(r"minifig|sticker|decal|printed|\bpattern\b|torso|\bhair\b|\bhead\b|\blegs?\b", re.I)


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def theme_ids(client: rc.RebrickableClient) -> list:
    themes = client.get_all("lego/themes/", {"page_size": 1000})
    roots = [t["id"] for t in themes if str(t.get("name", "")).strip().lower() == "speed champions"]
    ids, frontier = set(roots), list(roots)
    while frontier:
        cur = frontier.pop()
        for t in themes:
            if t.get("parent_id") == cur and t["id"] not in ids:
                ids.add(t["id"])
                frontier.append(t["id"])
    return sorted(ids)


def pick_sets(sets: list, n: int) -> list:
    sets = [s for s in sets if int(s.get("num_parts") or 0) >= 60]
    sets.sort(key=lambda s: (int(s.get("year") or 0), s["set_num"]))
    if len(sets) <= n:
        return sets
    return [sets[round(i * (len(sets) - 1) / (n - 1))] for i in range(n)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-sets", type=int, default=100)
    ap.add_argument("--max-requests", type=int, default=380)
    ap.add_argument("--max-seconds", type=float, default=420)
    args = ap.parse_args()
    client = rc.RebrickableClient()
    if not client.has_key:
        log("REBRICKABLE_API_KEY missing; feature stays off")
        return 2
    t0 = time.time()
    try:
        tids = theme_ids(client)
        log(f"themes: {len(tids)} Speed Champions theme ids")
        all_sets = {}
        for tid in tids:
            for s in client.get_all("lego/sets/", {"theme_id": tid, "page_size": 1000}):
                all_sets[s["set_num"]] = s
        chosen = pick_sets(list(all_sets.values()), args.max_sets)
        log(f"sets available: {len(all_sets)}, chosen: {len(chosen)} (requests so far: {client.requests_made})")
        agg: dict = {}
        mapping = part_id_map._empty()
        covered = 0
        for i, s in enumerate(chosen, 1):
            if client.requests_made >= args.max_requests or time.time() - t0 > args.max_seconds:
                log("budget reached; stopping early")
                break
            rows = client.get_all(f"lego/sets/{s['set_num']}/parts/", {"page_size": 1000, "inc_part_details": 1})
            part_id_map.update_from_parts([r["part"] for r in rows if r.get("part")], mapping)
            seen = set()
            for r in rows:
                p = r.get("part") or {}
                if r.get("is_spare") or _SKIP_NAME.search(str(p.get("name", ""))) or p.get("print_of"):
                    continue
                ld = mapping["rebrickable"].get(str(p.get("part_num")))
                if not ld or not part_id_map._dat_exists(ld):
                    continue
                e = agg.setdefault(ld, {"sets": 0, "qty": 0})
                e["qty"] += int(r.get("quantity") or 0)
                if ld not in seen:
                    seen.add(ld)
                    e["sets"] += 1
            covered += 1
            if i % 10 == 0:
                log(f"set {i}/{len(chosen)}; requests={client.requests_made}; parts so far={len(agg)}")
        part_id_map.save_map(mapping)
        PRIOR_PATH.parent.mkdir(parents=True, exist_ok=True)
        meta = {"sets_covered": covered, "requests": client.requests_made, "cache_hits": client.cache_hits,
                "parts": len(agg), "built_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        PRIOR_PATH.write_text(json.dumps({"meta": meta, "parts": agg}, sort_keys=True), encoding="utf-8")
        log(f"done: {meta}; mapping bricklink={len(mapping['bricklink'])} rebrickable={len(mapping['rebrickable'])}")
        return 0
    except rc.RebrickableAuthError as exc:
        log(f"Rebrickable key rejected: HTTP {exc.status}. Feature off.")
        return 3
    except rc.RebrickableError as exc:
        log(f"Rebrickable error: {exc}")
        return 4


if __name__ == "__main__":
    sys.exit(main())
