"""Offline CPU candidates vs frozen CUDA and Apple bits; no device execution."""
from arithmetic_model import *

POLICY={'normal':(3e-7,6e-5),'depth':(5e-7,1e-4),'alpha':(1e-6,1e-4),'diagnostic':(4e-6,1e-5),'loss':(3e-6,1e-4)}
def within(a,b,field):
    a,b=value(a),value(b);at,rt=POLICY[field]
    return math.isfinite(a) and math.isfinite(b) and abs(a-b)<=at+rt*abs(b)
def model(c,op):
    n=c['height']*c['width'];ss=[s for i in range(n) if (s:=sample(c,i,op))]
    count=len(ss);aw=sum(s['aw'] for s in ss);cos=sum(s['aw']*s['cos'] for s in ss)
    valid=count>=64 and aw>=16
    final=[float(valid),aw,float(count),cos/aw if aw>0 else 0.,divide(value(c['weight_bits']),max(aw,1)) if valid else 0.]
    final=list(map(lambda x:value(bits(x)),final));inv=final[4]
    if c['route']==1:final=list(map(value,c['finals_bits'][:5]));inv=final[4];ss=[s for s in ss if s['i']==c['isolate_center']]
    terms={'depth':[[] for _ in range(n)],'alpha':[[] for _ in range(n)]}
    gn=[value(x) for x in c['seed_normal_bits']];loss=0
    if inv!=0:
        for s in ss:
            g=gradients(s,inv,op);loss+=s['aw']*(1.-s['cos'])
            scale=op.div(-mul(inv,s['aw']),s['nn'])
            for j in range(3):
                at=j*n+s['i'];gn[at]=add(gn[at],mul(scale,add(s['nd'][j],-mul(s['cos'],s['nh'][j]))))
            for j,nb in enumerate(s['nb']):
                terms['depth'][nb].append((j,s['i'],g['gd'][j]));terms['alpha'][nb].append((j,s['i'],g['ga'][j]))
    result={'normal':list(map(bits,gn)),'diagnostic':list(map(bits,final)),'loss':[bits(mul(inv,value(bits(loss))))]}
    for field in terms:
        out=[]
        for i,parts in enumerate(terms[field]):
            v=value(c['seed_'+field+'_bits'][i])
            for _,_,term in sorted(parts):v=add(v,term)
            out.append(bits(v))
        result[field]=out
    return result,terms,ss

def run():
    runs=[json.loads((CAPTURE/f'run-{r}.json').read_text()) for r in (1,2)]
    config_list=[(0,0,0,0),(1,0,0,0),(1,0,1,0),(1,1,1,0),(1,0,1,1)]
    results=[]
    for cfg in config_list:
        cases=[];total=0;possible_fail=0
        for c in runs[0]:
            if not c['kernel_executed'] or c['route']==1 or any(not math.isfinite(value(c[k])) for k in ('fx_bits','fy_bits','cx_bits','cy_bits','weight_bits')) or c['name'].startswith('finite_huge'):continue
            got,terms,ss=model(c,Ops(*cfg));diff=[];impossible=[]
            for repeat in runs:
                actual=next(x for x in repeat if x['name']==c['name'])
                for field in ('normal','depth','alpha','loss','diagnostic'):
                    want=actual['finals_bits'][:5] if field=='diagnostic' else actual['loss_bits'] if field=='loss' else actual['first_grad_'+field+'_bits']
                    for i,(g,w) in enumerate(zip(got[field],want)):
                        if not within(g,w,field):
                            diff.append(dict(field=field,index=i,model_bits=g,cuda_bits=w))
                            if field in terms:
                                candidates=[]
                                for perm in itertools.permutations(terms[field][i]):
                                    v=value(c['seed_'+field+'_bits'][i])
                                    for _,_,t in perm:v=add(v,t)
                                    candidates.append(bits(v))
                                if not any(within(v,w,field) for v in candidates):impossible.append(dict(field=field,index=i,model_bits=g,cuda_bits=w,possible_bits=sorted(set(candidates))))
            total+=len(diff);possible_fail+=len(impossible)
            cases.append(dict(name=c['name'],count=len(ss),first_application_failures=len(diff),failures_unexplained_by_serial_order=len(impossible),differences=diff,impossible=impossible))
        eligible=failed=unexplained=0
        lookup={c['name']:c for c in runs[0]}
        for row in cases:
            c=lookup[row['name']]
            ok=c['dtype']==0 and c['route']==0 and all(math.isfinite(value(c[k])) for k in ('fx_bits','fy_bits','cx_bits','cy_bits','weight_bits')) and value(c['fx_bits'])>0 and value(c['fy_bits'])>0 and value(c['weight_bits'])>=0
            row['native_api_config_eligible']=ok
            if ok:eligible+=1;failed+=row['first_application_failures'];unexplained+=row['failures_unexplained_by_serial_order']
        results.append(dict(config=cfg,first_application_failures=total,failures_unexplained_by_serial_order=possible_fail,cases=cases,eligible_summary=dict(cases=eligible,first_application_failures=failed,failures_unexplained_by_serial_order=unexplained)))
        print(cfg,'fails',total,'unexplained by order',possible_fail,flush=True)
        for row in cases:
            if row['name'] in ('small_depth_exact_seeded','small_depth_zero_seed','cross_boundary_near'):print(row['name'],row['count'],row['first_application_failures'],row['failures_unexplained_by_serial_order'],flush=True)
    (ROOT/'validation/full-model-comparison.json').write_text(json.dumps(dict(authority='CPU model vs existing CUDA; no current GPU execution; first applications only; CUDA scheduling/approximation not emulated',frozen_policy=POLICY,results=results),indent=2)+'\n')
if __name__=='__main__':run()
