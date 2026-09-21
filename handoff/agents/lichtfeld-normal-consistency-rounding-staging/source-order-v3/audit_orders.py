#!/usr/bin/env python3
"""Offline order feasibility; authored CPU terms are NOT CUDA scheduling proof.

Uses each actual CUDA repeat's preceding output as the seed for application2.
Enumerates all receiver-local permutations, and separately a warp-cohort model.
Warp lockstep is only a hypothesis, not guaranteed by source per-thread order.
"""
import argparse,collections,hashlib,itertools,json,math,sys
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;OPS=HERE.parent/'source-ops-v2'
sys.path.insert(0,str(OPS))
from site_model import SiteOps,ROLES,model,bits,value,add,CAPTURE
from audit_rounding_v2 import eligibility,actual_words
from analyze_capture import POLICY

def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sum_terms(seed,terms):
    v=value(seed)
    for _,_,t in terms:v=add(v,t)
    return bits(v)
def within(a,b,field):
    x,y=value(a),value(b);at,rt=POLICY[field];return math.isfinite(x)and math.isfinite(y)and abs(x-y)<=at+rt*abs(y)
def warp_cohort(order):
    # If each warp executes the direction loop in lockstep, directions at one
    # receiver from centers of the same warp cannot appear in reverse order.
    return all(a[1]//32!=b[1]//32 or a[0]<b[0] for i,a in enumerate(order)for b in order[i+1:])
def run(out):
    assert out.resolve().is_relative_to(HERE);out.mkdir(exist_ok=False)
    cuda=[{c['name']:c for c in read(CAPTURE/f'run-{i}.json')}for i in (1,2)]
    apple=read(OPS/'prepared-v2/attempt/division_atomic-repeat-1.json')
    native={c['name']:c for c in apple['cases']}
    residuals={(c['name'],d['field'],d['application'],d['repeat'],d['index'])for c in apple['cases']for d in c.get('differences',[])if not d['withinPolicy']}
    totals=collections.Counter();rows=[];isolated=[];global_direction_orders=set(itertools.permutations(range(4)));per_case_orders={}
    # Fixed direction permutations are audit hypotheses only; none proposed as patch.
    fixed_counts={o:0 for o in global_direction_orders}
    for name,c in cuda[0].items():
        if c['route']==1:
            got,terms,samples=model(c,SiteOps(ROLES));parts=[]
            for field in ('depth','alpha'):
                for i,t in enumerate(terms[field]):
                    if not t:continue
                    assert len(t)==1
                    for repeat,cc in enumerate(cuda,1):
                        oracle=actual_words(cc[name],field,1)[i]
                        parts.append(dict(field=field,index=i,cuda_repeat=repeat,model_bits=got[field][i],cuda_bits=oracle,exact=got[field][i]==oracle))
            isolated.append(dict(case=name,active_centers=[s['i']for s in samples],parts=parts))
            continue
        if eligibility(c):continue
        _,terms,_=model(c,SiteOps(ROLES))
        for app in range(1,c['applications']+1):
            for field in ('depth','alpha'):
                for i,t in enumerate(terms[field]):
                    if not t:continue
                    permutations=list(itertools.permutations(t))
                    for repeat,cc in enumerate(cuda,1):
                        source=cc[name];seed=(source['seed_'+field+'_bits'] if app==1 else source['first_grad_'+field+'_bits'])[i]
                        wanted=actual_words(source,field,app)[i]
                        candidates=[(o,sum_terms(seed,o))for o in permutations]
                        words={word for _,word in candidates};exact=[o for o,word in candidates if word==wanted];fit=[o for o,word in candidates if within(word,wanted,field)]
                        cohort=[(o,w)for o,w in candidates if warp_cohort(o)];cohortfit=[o for o,w in cohort if within(w,wanted,field)]
                        key=(name,field,app,repeat,i);failed=key in residuals
                        totals['active_receiver_comparisons']+=1;totals['no_exact_word_under_any_order']+=not exact;totals['no_policy_fit_under_any_order']+=not fit
                        totals['no_policy_fit_under_cohort_hypothesis']+=not cohortfit
                        if failed:
                            totals['failed_comparisons']+=1;totals['failed_without_exact_order']+=not exact;totals['failed_without_policy_order']+=not fit
                            totals['failed_without_cohort_policy_order']+=not cohortfit
                            totals['failed_with_outside_policy_possible_order']+=any(not within(w,wanted,field)for w in words)
                            rows.append(dict(case=name,application=app,field=field,cuda_repeat=repeat,index=i,seed_bits=seed,cuda_bits=wanted,
                                apple_bits=native[name]['outputs'][app-1][field+'Bits'],
                                terms=[dict(center=x[1],direction=x[0],warp=x[1]//32,term_bits=bits(x[2]))for x in t],
                                possible_words=sorted(words),exact_order_count=len(exact),policy_order_count=len(fit),
                                cohort_policy_order_count=len(cohortfit),policy_orders=[[x[0]for x in o]for o in fit],
                                source_authority='CPU local terms; application seed from actual CUDA preceding output. Not measured CUDA per-center terms or scheduler.'))
                        if c['applications']==1:
                            for order in fixed_counts:
                                ranked=sorted(t,key=lambda x:order.index(x[0]));fixed_counts[order]+=not within(sum_terms(seed,ranked),wanted,field)
    summary=dict(authority='CPU receiver-order feasibility using verified Apple output model, actual CUDA prior seeds and fixed CUDA bounds; not CUDA scheduler measurement',
       counts=dict(totals),isolated_cuda_term_checks=sum(len(c['parts'])for c in isolated),isolated_cuda_term_exact=sum(p['exact']for c in isolated for p in c['parts']),
       fixed_direction_hypotheses_single_application=[dict(order=list(o),failures=n)for o,n in sorted(fixed_counts.items(),key=lambda item:(item[1],item[0]))],
       warp_cohort_caveat='Requires lockstep direction progression across lanes of one warp; independent-thread scheduling is not established by source, so this is an additional hypothesis.',
       no_scheduler_correction_established=True,no_new_gpu_or_remote=True,no_new_request_sealed=True)
    write(out/'summary.json',summary);write(out/'residuals.json',rows);write(out/'isolated-terms.json',isolated)
    write(out/'manifest.json',dict(inputs={str(p):sha(p)for p in [Path(__file__),OPS/'site_model.py',OPS/'prepared-v2/attempt/division_atomic-repeat-1.json',*[CAPTURE/f'run-{i}.json'for i in (1,2)]]},files={p.name:sha(p)for p in out.iterdir()if p.is_file()}))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);run(p.parse_args().out)
