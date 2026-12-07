import json,collections,sys
sys.path.insert(0,'.')
from engine.ldraw_catalog import get_default_catalog
cat=get_default_catalog()
h=json.load(open('.agents/r4_work/hints_real.json'))
c=collections.Counter((x['matched_part_id'],x['category']) for x in h if x.get('matched_part_id') and x['matched_part_id'] not in cat.parts and x['confidence']>=0.6 and x['category'] not in ('wheel','transparent','windscreen','mudguard','arch'))
print(len(c), c.most_common(80))
print(sorted(k for k in cat.parts if k in {x['matched_part_id'] for x in h}))
