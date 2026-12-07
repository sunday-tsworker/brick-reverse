import sys, json, collections
sys.path.insert(0, '.')
import numpy as np
import engine.hint_assembler as ha
from engine.voxelizer import voxelize_mesh
from engine.part_fitter import fit_specialized_parts
from engine.ldraw_catalog import get_default_catalog
h = json.load(open('.agents/r4_work/hints_real.json'))
g = 'debug_runs/20261204_103115_aca07512/02_intermediate.glb'
v = voxelize_mesh(g, resolution=24, fill_interior=True)
C = collections.Counter()
orig = ha._Assembler._check_fit
def cf(self, entry, occ, pos, free):
    wsx, wsy, wsz = occ.shape; x0, y0, z0 = pos; nx, ny, nz = self.shape
    if x0 < 0 or y0 < 0 or z0 < 0 or x0 + wsx > nx or y0 + wsy > ny or z0 + wsz > nz:
        C['bounds'] += 1; return None
    if not free[x0:x0+wsx, y0:y0+wsy, z0:z0+wsz][occ].all():
        C['not_free'] += 1; return None
    r = orig(self, entry, occ, pos, free)
    C['ok' if r is not None else 'color_or_open'] += 1
    return r
ha._Assembler._check_fit = cf
fr = fit_specialized_parts(v.grid, semantic_hints=h)
print(C, fr.hint_stats)
cat = get_default_catalog()
rows = collections.Counter()
for x in h:
    pid = x.get('matched_part_id')
    if not pid or x.get('uncertain') or x['confidence'] < 0.6: continue
    e = cat.parts.get(pid) or cat.load_extra_part(pid)
    rows[(pid, e.category if e else None, e.span_stud_plate if e else None)] += 1
print(rows.most_common(40))
