"""Render .ldr files to PNG contact sheets with PIL only (no GPU, no browser).

Usage: python scripts/render_ldr.py OUT.png FILE.ldr [FILE2.ldr ...] [--inputs IMG1 IMG2 ...]
Each .ldr becomes one row of 4 views (2 isometric, side, top); optional input images form the first row.
"""
from __future__ import annotations

import argparse
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.ldraw_catalog import DEFAULT_LDRAW_DIR, parse_ldraw_part_triangles  # noqa: E402

COL = {0: (30, 30, 30), 1: (0, 85, 191), 2: (35, 120, 65), 4: (201, 26, 9), 14: (242, 205, 55), 15: (240, 240, 240),
       25: (254, 138, 24), 27: (187, 233, 11), 71: (160, 165, 169), 72: (99, 95, 98), 288: (39, 70, 44),
       320: (123, 46, 47), 272: (0, 29, 104), 85: (52, 43, 117), 19: (215, 197, 153), 70: (88, 42, 18),
       36: (180, 0, 0), 47: (200, 200, 200), 40: (60, 60, 60)}
SIZE = 420


@lru_cache(maxsize=None)
def _tris(name):
    t = parse_ldraw_part_triangles(name, DEFAULT_LDRAW_DIR)
    return None if t is None or len(t) == 0 else np.asarray(t, float)


def load(ldr_path):
    parts = []
    for line in open(ldr_path, encoding='utf-8'):
        if not line.startswith("1 "):
            continue
        t = line.split()
        tr = _tris(t[14])
        if tr is None:
            continue
        rot = np.array(t[5:14], float).reshape(3, 3)
        parts.append((int(t[1]), tr @ rot.T + np.array(t[2:5], float)))
    return parts


def render(parts, yaw, pitch):
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    m = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    allv = np.concatenate([w.reshape(-1, 3) for _, w in parts]) @ m.T
    mn, mx = allv[:, :2].min(0), allv[:, :2].max(0)
    scale = (SIZE - 20) / max((mx - mn).max(), 1e-6)
    light = np.array([-0.4, -0.8, -0.5])
    light /= np.linalg.norm(light)
    polys = []
    for c, w in parts:
        v = w @ m.T
        n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        n = n / (np.linalg.norm(n, axis=1) + 1e-9)[:, None]
        shade = 0.55 + 0.45 * np.abs(n @ (m @ light))
        base = np.array(COL.get(c, (150, 150, 150)), float)
        for i in np.nonzero(n[:, 2] <= 0)[0]:
            polys.append((v[i, :, 2].mean(), v[i, :, :2], tuple((base * shade[i]).astype(int))))
    polys.sort(key=lambda p: -p[0])
    img = Image.new("RGB", (SIZE, SIZE), (245, 245, 245))
    d = ImageDraw.Draw(img)
    for _, xy, col in polys:
        d.polygon([((x - mn[0]) * scale + 10, (y - mn[1]) * scale + 10) for x, y in xy], fill=col)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    ap.add_argument("ldr", nargs="+")
    ap.add_argument("--inputs", nargs="*", default=[])
    a = ap.parse_args()
    rows = []
    if a.inputs:
        rows.append([Image.open(p).convert("RGB").resize((SIZE, SIZE)) for p in a.inputs][:4])
    for f in a.ldr:
        parts = load(f)
        rows.append([render(parts, np.radians(y), np.radians(p)) for y, p in ((35, 25), (-145, 25), (90, 0), (0, 89.9))])
    sheet = Image.new("RGB", (SIZE * 4, SIZE * len(rows)), (255, 255, 255))
    for r, row in enumerate(rows):
        for c, im in enumerate(row):
            sheet.paste(im, (SIZE * c, SIZE * r))
    sheet.save(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
