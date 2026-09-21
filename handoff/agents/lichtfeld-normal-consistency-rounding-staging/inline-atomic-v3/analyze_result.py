#!/usr/bin/env python3
"""Offline audit of the completed inline-atomic attempt. No device operations."""
import collections,hashlib,json,math,struct
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent;P=H/'prepared-v1';A=P/'attempt';O=H/'results-v1'
CAP=Path('/Users/ben/work/lichtfeld-normal-consistency-cuda-staging/evidence/20260921T014159930094Z')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def val(x):return struct.unpack('<f',struct.pack('<I',x))[0]
def actual(c,field,app):
    if field=='diagnostic':return c['finals_bits'][:5]
    if field=='loss':return c['loss_bits']
    return c[('first_grad_'if app==1 else 'grad_')+field+'_bits']
def run():
    O.mkdir(exist_ok=False);r=read(P/'request.json');release=read(A/'gpu-slot-release.json')
    assert release['completed']and release['gpu_slot_released']and release['live_owned_child_processes']==[]
    assert release['request_sha256']==sha(P/'request.json')
    for name,digest in read(CAP/'manifest.json')['files'].items():assert sha(CAP/name)==digest
    cuda=[{c['name']:c for c in read(CAP/f'run-{i}.json')}for i in (1,2)]
    old=R/'source-ops-v2/prepared-v2/attempt/division_atomic-repeat-1.json';oldreport=read(old)
    keys=dict(normal='normalBits',depth='depthBits',alpha='alphaBits',loss='lossBits',diagnostic='diagnosticsBits')
    stats=[];failures=[];reports=[]
    for row in release['runs']:
        repeat=row['repeat'];file=A/f'inline_atomic-repeat-{repeat}.json';report=read(file);reports.append(report)
        assert sha(file)==row['report_sha256'];assert file.stat().st_size==row['report_bytes'];assert report['tolerances']==r['policy']['primary']['tolerances']
        before=read(A/f'shader-admission-inline_atomic-{repeat}-before.json');after=read(A/f'shader-admission-inline_atomic-{repeat}-after.json')
        assert len(before)==5 and before==after
        for path,digest in before.items():assert r['inputs'][path]==digest==sha(Path(path))
        counts=collections.Counter()
        for c in report['cases']:
            if c.get('refused')or 'outputs'not in c:continue
            diffs={(d['field'],d['application'],d['repeat'],d['index']):d for d in c['differences']}
            for output in c['outputs']:
                app=output['application']
                for cr,source in enumerate(cuda,1):
                    for field,key in keys.items():
                        want=actual(source[c['name']],field,app);got=output[key];assert len(want)==len(got)
                        at,rt=report['tolerances']['diagnostics'if field=='diagnostic'else field]
                        for i,(a,b)in enumerate(zip(got,want)):
                            av,bv=val(a),val(b);finite=math.isfinite(av)and math.isfinite(bv);limit=at+rt*abs(bv);passed=finite and abs(av-bv)<=limit
                            counts['finite_components']+=finite;counts['raw_differences']+=a!=b;counts['failed_components']+=not passed
                            d=diffs.get((field,app,cr,i))
                            if a!=b or not finite:assert d and d['appleBits']==a and d['cudaBits']==b and d['withinPolicy']==passed
                            else:assert d is None
                            if not passed:failures.append(dict(apple_repeat=repeat,case=c['name'],field=field,application=app,cuda_repeat=cr,index=i,
                                apple_bits=a,cuda_bits=b,apple_hex=f'0x{a:08x}',cuda_hex=f'0x{b:08x}',apple_value=av,cuda_value=bv,absolute_error=abs(av-bv),original_bound=limit,ratio=abs(av-bv)/limit))
        assert counts['failed_components']==report['failures']and counts['raw_differences']==report['rawBitDifferences']and counts['finite_components']==report['finiteComponents']
        stats.append(dict(repeat=repeat,checks=report['checks'],failures=report['failures'],refusals=report['refusals'],api_gaps=report['explicitCoverageGaps'],applications=report['comparedApplications'],report_sha256=sha(file),equal_previous_report_bytes=file.read_bytes()==old.read_bytes(),shader_admissions_match=True,**counts))
    repeat_differences=[]
    for a,b in zip(reports[0]['cases'],reports[1]['cases']):
        assert a['name']==b['name']
        for x,y in zip(a.get('outputs',[]),b.get('outputs',[])):
            for field,key in keys.items():
                for i,(v,w)in enumerate(zip(x[key],y[key])):
                    if v!=w:repeat_differences.append(dict(case=a['name'],field=field,application=x['application'],index=i,first=v,second=w))
    unique=[f for f in failures if f['apple_repeat']==1]
    first=[f for f in unique if f['cuda_repeat']==1][:12]
    summary=dict(authority='Actual full Foundation Apple inline-CAS attempt versus both immutable pinned CUDA repeats',request_sha256=release['request_sha256'],baseline=r['baseline'],
        started_at=release['started_at'],finished_at=release['finished_at'],elapsed_seconds=release['elapsed_seconds'],gpu_slot_released=True,live_owned_children=[],no_retry=True,
        repeats=stats,raw_repeat_differences=len(repeat_differences),equal_previous_control_and_separate_cas_reports=all(s['equal_previous_report_bytes']for s in stats),
        remaining_failures=1048,failed_cases=len({x['case']for x in unique}),failed_fields=dict(collections.Counter(x['field']for x in unique)),
        ordinary_failures=sum(c.get('failures',0)for c in reports[0]['cases']if c['name'].startswith('ordinary')),
        primary_cuda_qualified=False,co_location_changed_observed_output=False,numeric_policy_unchanged=True,independent_mathematics='Separate original diagnostic; no bounds or references changed',
        scheduler_conclusion='No scheduler equivalence demonstrated; identical reports do not identify a schedule. File hashes support selected module bytes, not runtime trace.',
        first_failing_words=first[:3])
    save(O/'summary.json',summary);save(O/'failed-components.json',failures);save(O/'first-failing-words.json',first);save(O/'repeat-differences.json',repeat_differences)
    save(O/'topology.json',dict(sorted(collections.Counter(f['case']for f in unique).items())))
    inputs=[Path(__file__),P/'request.json',old,*sorted(A.iterdir()),*[CAP/f'run-{i}.json'for i in (1,2)]]
    save(O/'manifest.json',dict(inputs={str(p):sha(p)for p in inputs if p.is_file()},files={p.name:sha(p)for p in O.iterdir()if p.is_file()}))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':run()
