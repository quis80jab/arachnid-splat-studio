#!/usr/bin/env python3
"""Offline recomputation of actual Apple/CUDA observations; original bounds."""
import argparse,collections,hashlib,json,math,sys
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'full-foundation-v1'))
from analyze_full_result import FIELD_KEYS,actual,failure_keys,val,BASELINE,CAPTURE
from audit_sites import outputs
from site_model import SiteOps,ROLES

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def run(out):
    assert out.resolve().is_relative_to(HERE);out.mkdir(exist_ok=False)
    attempt=HERE/'prepared-v2/attempt';r=read(HERE/'prepared-v2/request.json');release=read(attempt/'gpu-slot-release.json')
    assert release['completed'] and release['gpu_slot_released'] and not release['live_owned_child_processes']
    assert release['request_sha256']==sha(HERE/'prepared-v2/request.json')
    for name,h in read(CAPTURE/'manifest.json')['files'].items():assert sha(CAPTURE/name)==h
    cuda=[{c['name']:c for c in read(CAPTURE/f'run-{i}.json')}for i in (1,2)]
    bounds=r['policy']['primary']['tolerances'];reports=[];stats=[];failed=[];model_cache={}
    for entry in release['runs']:
        p=attempt/f"{entry['variant']}-repeat-{entry['repeat']}.json";assert sha(p)==entry['report_sha256']
        report=read(p);assert report['tolerances']==bounds;reports.append(report);counts=collections.Counter()
        for c in report['cases']:
            if c.get('refused') or 'outputs'not in c:continue
            name=c['name'];source=cuda[0][name]
            if name not in model_cache:model_cache[name]=outputs(source,SiteOps(ROLES))[0]
            diffs={(d['field'],d['application'],d['repeat'],d['index']):d for d in c['differences']}
            for o in c['outputs']:
                app=o['application']
                for field,key in FIELD_KEYS.items():
                    for a,b in zip(o[key],model_cache[name][app-1][field]):
                        counts['model_words']+=1;counts['model_word_mismatches']+=a!=b
                for repeat,cc in enumerate(cuda,1):
                    for field,key in FIELD_KEYS.items():
                        want=actual(cc[name],field,app);assert len(want)==len(o[key])
                        for i,(a,b)in enumerate(zip(o[key],want)):
                            av,bv=val(a),val(b);at,rt=bounds['diagnostics'if field=='diagnostic'else field]
                            limit=at+rt*abs(bv);finite=math.isfinite(av)and math.isfinite(bv);passed=finite and abs(av-bv)<=limit
                            counts['finite_components']+=finite;counts['raw_differences']+=a!=b;counts['failures']+=not passed
                            d=diffs.get((field,app,repeat,i))
                            if a!=b or not finite:assert d and d['appleBits']==a and d['cudaBits']==b and d['withinPolicy']==passed
                            else:assert d is None
                            if not passed:failed.append(dict(variant=entry['variant'],apple_repeat=entry['repeat'],case=name,application=app,cuda_repeat=repeat,field=field,index=i,
                                row=i//source['width'],column=i%source['width'],width=source['width'],height=source['height'],apple_bits=a,cuda_bits=b,absolute_error=abs(av-bv),bound=limit,ratio=abs(av-bv)/limit))
        assert counts['failures']==report['failures']and counts['finite_components']==report['finiteComponents']and counts['raw_differences']==report['rawBitDifferences']
        stats.append(dict(variant=entry['variant'],repeat=entry['repeat'],report_sha256=sha(p),checks=report['checks'],refusals=report['refusals'],api_gaps=report['explicitCoverageGaps'],applications=report['comparedApplications'],**counts))
    repeat_differences=[]
    for number,report in enumerate(reports[1:],1):
        for a,b in zip(reports[0]['cases'],report['cases']):
            assert a['name']==b['name']
            for x,y in zip(a.get('outputs',[]),b.get('outputs',[])):
                for field,key in FIELD_KEYS.items():
                    for i,(v,w)in enumerate(zip(x[key],y[key])):
                        if v!=w:repeat_differences.append(dict(report=number,case=a['name'],application=x['application'],field=field,index=i,control_bits=v,other_bits=w))
    transitions={}
    current=failure_keys(reports[0])
    for label,path in [('original',BASELINE),('tangent_fma',ROOT/'full-foundation-v1/prepared/attempt/apple-full-repeat-1.json')]:
        previous=failure_keys(read(path));transitions[label]=dict(previous=len(previous),resolved=len(previous-current),persistent=len(previous&current),new=len(current-previous))
    first=[f for f in failed if f['variant']=='division_gather'and f['apple_repeat']==1]
    summary=dict(authority='Actual Apple Foundation outputs compared to both immutable actual CUDA repeats',request_sha256=release['request_sha256'],slot_released=True,live_owned_children=[],elapsed_seconds=release['elapsed_seconds'],
       results=stats,transitions=transitions,failed_cases=len({x['case']for x in first}),failed_fields=dict(collections.Counter(x['field']for x in first)),
       all_report_bytes_identical=len({s['report_sha256']for s in stats})==1,raw_output_repeat_or_variant_differences=len(repeat_differences),
       primary_cuda_qualified=not bool(first),independent_math='Separate diagnostic under explicit user choice; original bounds, results and disjoint intervals preserved',
       no_new_execution=True,no_tolerance_changes=True,no_fixture_changes=True,ordinary_failures=sum(c.get('failures',0)for c in reports[0]['cases']if c['name'].startswith('ordinary')))
    write(out/'summary.json',summary);write(out/'failed-components.json',failed);write(out/'repeat-differences.json',repeat_differences)
    write(out/'topology.json',[dict(case=name,failures=sum(x['case']==name for x in first),indices=sorted({x['index']for x in first if x['case']==name}))for name in sorted({x['case']for x in first})])
    inp=[Path(__file__),HERE/'site_model.py',HERE/'audit_sites.py',HERE/'prepared-v2/request.json',BASELINE,ROOT/'full-foundation-v1/prepared/attempt/apple-full-repeat-1.json',*[CAPTURE/f'run-{i}.json'for i in (1,2)],*sorted(attempt.iterdir())]
    write(out/'manifest.json',dict(inputs={str(p):sha(p)for p in inp if p.is_file()},files={p.name:sha(p)for p in out.iterdir()if p.is_file()}))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);run(p.parse_args().out)
