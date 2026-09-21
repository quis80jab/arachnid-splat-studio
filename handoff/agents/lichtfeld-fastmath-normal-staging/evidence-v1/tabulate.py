import json,sys
from collections import Counter, defaultdict
def table(path):
    d=json.load(open(path))
    raw=defaultdict(Counter); fail=defaultdict(Counter); order=[]
    for c in d['cases']:
        if 'differences' not in c: continue
        order.append(c['name'])
        for x in c['differences']:
            raw[c['name']][x['field']]+=1
            if not x['withinPolicy']: fail[c['name']][x['field']]+=1
    return d,order,raw,fail
d,order,raw,fail=table(sys.argv[1])
print({k:d[k] for k in ('checks','failures','finiteComponents','rawBitDifferences','comparedApplications','refusals')}, 'sm75FastMath=',d.get('sm75FastMath'))
print(f"{'case':38s} {'raw n/d/a/l/f':>28s}   {'fail n/d/a/l/f':>28s}")
for n in order:
    if not raw[n]: continue
    r=raw[n]; f=fail[n]
    print(f"{n:38s} {r['normal']:5d}/{r['depth']:5d}/{r['alpha']:5d}/{r['loss']:3d}/{r['diagnostic']:3d}      {f['normal']:5d}/{f['depth']:5d}/{f['alpha']:5d}/{f['loss']:3d}/{f['diagnostic']:3d}")
tot=Counter(); totf=Counter()
for n in raw: tot.update(raw[n]); totf.update(fail[n])
print('TOTAL raw', dict(tot), 'fail', dict(totf), 'cases with raw diffs', sum(1 for n in raw if raw[n]))
