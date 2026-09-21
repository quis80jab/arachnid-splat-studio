#!/usr/bin/env python3
"""Compact derivative of immutable receiver audit; no execution."""
import hashlib,itertools,json,sys
from pathlib import Path
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'source-ops-v2'))
from site_model import add,bits,value
I=H/'evidence-v1';O=H/'compact-v1';O.mkdir(exist_ok=False)
rows=json.loads((I/'residuals.json').read_text());out=[]
for r in rows:
    # Original audit retained the complete native output plane in apple_bits.
    # This derivative gives the individual raw word explicitly, without editing it.
    one={k:v for k,v in r.items()if k!='apple_bits'};one['apple_bits']=r['apple_bits'][r['index']]
    outcomes=[]
    for perm in itertools.permutations(r['terms']):
        n=value(r['seed_bits'])
        for t in perm:n=add(n,value(t['term_bits']))
        if bits(n)==r['cuda_bits']:outcomes.append([t['direction']for t in perm])
    one['exact_cuda_direction_orders']=outcomes
    assert outcomes
    out.append(one)
(O/'residual-components.json').write_text(json.dumps(out,indent=2)+'\n')
w=[r for r in out if r['case']=='small_depth_exact_seeded'and r['cuda_repeat']==1][:3]
(O/'witnesses.json').write_text(json.dumps(w,indent=2)+'\n')
(O/'manifest.json').write_text(json.dumps(dict(authority='Compact CPU-derived interpretation of actual raw words, not measured scheduling',inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest()for p in [Path(__file__),I/'residuals.json']},files={p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in O.iterdir()if p.is_file()}),indent=2)+'\n')
print(json.dumps(w,indent=2))
