import sys, json, time, collections
sys.path.insert(0, '.')
import numpy as np
from engine.ldraw_exporter import glb_to_ldr
from engine.test_engine import _reconstruct_grid_from_ldr
h = json.load(open('.agents/r4_work/hints_real.json'))
g = 'debug_runs/20261204_103115_aca07512/02_intermediate.glb'
from engine.voxelizer import voxelize_mesh
from engine.part_fitter import fit_specialized_parts
for label, hints in (('baseline(no hints)', None), ('hints-disabled', h), ('hints', h)):
    import os
    os.environ['BRICK_DISABLE_HINT_ASSEMBLY'] = '1' if label == 'hints-disabled' else '0'
    t = time.time()
    r = glb_to_ldr(g, semantic_hints=hints)
    bom = r['bom']
    tot = sum(b['count'] for b in bom)
    ids = collections.Counter()
    for b in bom:
        ids[b['part_id']] += b['count']
    small = sum(ids[k] for k in ('3023', '3024', '3623'))
    from engine.ldraw_catalog import get_default_catalog
    _c = get_default_catalog()
    for _l in r['ldr_content'].splitlines():
        if _l.startswith('1 '):
            _p = _l.split()[14][:-4]
            if _p not in _c.parts and _c.load_extra_part(_p) is not None:
                _c.parts[_p] = _c.load_extra_part(_p)
    wid = {w.tire_id + '.dat' for w in get_default_catalog().wheels} | {w.rim_id + '.dat' for w in get_default_catalog().wheels}
    lines = [l for l in r['ldr_content'].splitlines() if not (l.startswith('1 ') and l.split()[14] in wid)]
    _reconstruct_grid_from_ldr('\n'.join(lines), r['stats']['dimensions_studs'])
    print(label, 'total', tot, 'distinct', len(ids), 'small', small, round(small / tot, 3), 'overlap OK', round(time.time() - t, 1), 's', flush=True)
    print(dict(ids.most_common()), flush=True)
v = voxelize_mesh(g, resolution=24, fill_interior=True)
fr = fit_specialized_parts(v.grid, semantic_hints=h)
print(v.grid.shape, fr.hint_stats)
