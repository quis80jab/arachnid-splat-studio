#!/usr/bin/env python3
"""Offline audit only. Stored actual CUDA is authority; CPU hypotheses are labeled.
Writes one NEW staging evidence directory, never old reports or source snapshots.
"""
import argparse,collections,hashlib,itertools,json,math,sys
from pathlib import Path
from fractions import Fraction
sys.dont_write_bytecode=True
from arithmetic_model import ROOT,CAPTURE,Ops,bits,value,add,mul,gradients
from analyze_capture import POLICY,model
sys.path.insert(0,str(ROOT/'source-evidence'))
from normal_consistency_cpu import reference

PARENT=Path('/Users/ben/dev/arachnid-lichtfeld')
MODELS={'separate_rn':[0,0,0,0], 'candidate_tangent_fma_rn':[1,0,0,0], 'diagnostic_only_tangent_dot_reciprocal':[1,0,1,1]}
INPUTS=('normal_bits','depth_bits','alpha_bits','roi_bits','seed_normal_bits','seed_depth_bits','seed_alpha_bits')
FIELDS=('normal','depth','alpha','loss','diagnostic')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def acceptable(a,b,policy):return math.isfinite(a) and math.isfinite(b) and abs(a-b)<=policy[0]+policy[1]*abs(b)
def interval(v,policy):
    r=policy[0]+policy[1]*abs(v)
    return [v-r,v+r]
def gap(a,b):return max(a[0],b[0])-min(a[1],b[1])
def eligibility(c):
    if c['route']==1:return 'frozen-final isolated launch; no equivalent public API'
    if c['route']==2 or not c['kernel_executed']:return 'wrapper refusal/skip; no actual full kernel output'
    if c['dtype']!=0 or c['name']=='unsupported_layout':return 'native metadata refusal'
    if any(not math.isfinite(value(c[k])) for k in ('fx_bits','fy_bits','cx_bits','cy_bits','weight_bits')) or value(c['fx_bits'])<=0 or value(c['fy_bits'])<=0 or value(c['weight_bits'])<0:return 'native options refusal'
    if c['name'] in ('finite_huge_depth','finite_huge_normal'):return 'native nonfinite-intermediate refusal; raw CUDA retained'
    return None

def applications(c,cfg):
    op=Ops(*cfg);first,terms,samples=model(c,op);outputs=[first]
    for application in range(2,c['applications']+1):
        previous=outputs[-1];out={k:list(v) for k,v in previous.items()}
        inv=value(first['diagnostic'][4])
        if inv!=0:
            n=c['width']*c['height']
            for s in samples:
                scale=op.div(-mul(inv,s['aw']),s['nn'])
                for j in range(3):
                    at=j*n+s['i'];term=mul(scale,add(s['nd'][j],-mul(s['cos'],s['nh'][j])))
                    out['normal'][at]=bits(add(value(previous['normal'][at]),term))
            for field in ('depth','alpha'):
                for i,parts in enumerate(terms[field]):
                    v=value(previous[field][i])
                    for _,_,term in sorted(parts):v=add(v,term)
                    out[field][i]=bits(v)
        outputs.append(out)
    return outputs,terms,samples

def actual_words(c,field,application):
    if field=='diagnostic':return c['finals_bits'][:5]
    if field=='loss':return c['loss_bits']
    return c[('first_grad_' if application==1 else 'grad_')+field+'_bits']
def possible_sums(seed,parts,applications_count):
    if len(parts)>4 or applications_count>2:raise ValueError('serial order enumeration bound')
    values={seed}
    for _ in range(applications_count):
        next_values=set()
        for initial in values:
            for permutation in itertools.permutations(parts):
                v=value(initial)
                for _,_,term in permutation:v=add(v,term)
                next_values.add(bits(v))
        values=next_values
    return sorted(values)

def verify_inputs():
    checked=[]
    for rec in json.loads((ROOT/'source-evidence/manifest.json').read_text())['files']:
        p=ROOT/rec['copy'] if 'copy'in rec else Path(rec['original'])
        if sha(p)!=rec['sha256']:raise ValueError('Preserved evidence changed: '+str(p))
        checked.append({'path':str(p),'sha256':sha(p)})
    for rel,h in json.loads((CAPTURE/'manifest.json').read_text())['files'].items():
        if sha(CAPTURE/rel)!=h:raise ValueError('Actual CUDA manifest changed: '+rel)
    original=json.loads((ROOT/'HANDOFF.json').read_text())
    for rec in original['files']:
        if sha(rec['path'])!=rec['sha256']:raise ValueError('Original candidate delivery changed: '+rec['path'])
    current=[]
    for rel in ('src/training/vulkan/shaders/normal_consistency.slang','src/training/vulkan/shaders/normal_prior_depth.slang','tests/mac_normal_consistency_test.cpp','tests/mac_normal_consistency_cuda_test.cpp'):
        baseline=ROOT/'source-evidence/native'/rel;p=PARENT/rel
        current.append({'path':str(p),'sha256':sha(p),'matches_old_baseline':sha(p)==sha(baseline)})
        if sha(p)!=sha(baseline):raise ValueError('Comparator or baseline drift requires new audit: '+rel)
    return {'original_files':checked,'actual_cuda_manifest_entries':len(json.loads((CAPTURE/'manifest.json').read_text())['files']),'current_baseline':current,'current_build_identity':Path('/Users/ben/work/lichtfeld-local-build/training/build_identity.hpp').read_text().strip()}

def run(out):
    provenance=verify_inputs();runs=[json.loads((CAPTURE/f'run-{i}.json').read_text()) for i in (1,2)]
    lookup=[{c['name']:c for c in r} for r in runs]
    if list(lookup[0])!=list(lookup[1]):raise ValueError('CUDA workloads differ')
    repeat_differences=[];skipped=[];audits={};summary={}
    for c in runs[0]:
        other=lookup[1][c['name']]
        for k in INPUTS:
            if c[k]!=other[k]:raise ValueError('CUDA repeat inputs differ')
        for field in ('first_grad_normal_bits','first_grad_depth_bits','first_grad_alpha_bits','grad_normal_bits','grad_depth_bits','grad_alpha_bits','finals_bits','loss_bits','stats_partial_words','loss_partial_words'):
            if len(c[field])!=len(other[field]):raise ValueError('CUDA repeat output shapes differ')
            for i,(a,b) in enumerate(zip(c[field],other[field])):
                if a!=b:repeat_differences.append({'case':c['name'],'field':field,'index':i,'repeat1_bits':a,'repeat2_bits':b})
        reason=eligibility(c)
        if reason:skipped.append({'name':c['name'],'reason':reason,'kernel_executed':bool(c['kernel_executed'])})
    for name,cfg in MODELS.items():
        records=[];counts=collections.Counter()
        for c in runs[0]:
            if eligibility(c):continue
            outputs,terms,samples=applications(c,cfg);diff=[]
            for application,got in enumerate(outputs,1):
                for repeat in (1,2):
                    actual=lookup[repeat-1][c['name']]
                    for field in FIELDS:
                        want=actual_words(actual,field,application)
                        if len(got[field])!=len(want):raise ValueError('model shape mismatch')
                        for i,(g,w) in enumerate(zip(got[field],want)):
                            counts['components']+=1;okay=acceptable(value(g),value(w),POLICY[field]);counts['outside_policy']+=not okay
                            if g==w and okay:continue
                            counts['raw_differences']+=g!=w
                            d={'field':field,'application':application,'repeat':repeat,'index':i,'model_bits':g,'cuda_bits':w,'within_policy':okay}
                            if not okay and field in terms:
                                possible=possible_sums(c['seed_'+field+'_bits'][i],terms[field][i],application)
                                d['any_serial_order_within_policy']=any(acceptable(value(v),value(w),POLICY[field]) for v in possible)
                                d['possible_bits']=possible
                                counts['unexplained_by_any_serial_order']+=not d['any_serial_order_within_policy']
                            diff.append(d)
            counts['cases']+=1;counts['applications']+=c['applications'];records.append({'name':c['name'],'centers':len(samples),'differences':diff})
        audits[name]={'cpu_hypothesis_only':True,'config':cfg,'summary':dict(counts),'cases':records};summary[name]=dict(counts)
        print(name,dict(counts),flush=True)
    repeat_conflicts=[]
    for c in runs[0]:
        if eligibility(c):continue
        for application in range(1,c['applications']+1):
            for field in FIELDS:
                for i,(a,b) in enumerate(zip(actual_words(c,field,application),actual_words(lookup[1][c['name']],field,application))):
                    x,y=value(a),value(b)
                    if not(math.isfinite(x) and math.isfinite(y)):continue
                    ai,bi=interval(x,POLICY[field]),interval(y,POLICY[field]);g=gap(ai,bi)
                    if g>0:repeat_conflicts.append({'case':c['name'],'application':application,'field':field,'index':i,'repeat1_bits':a,'repeat2_bits':b,'repeat1_interval':ai,'repeat2_interval':bi,'gap':g})
    # Full independent Decimal50 reference only on the implicated tiny/boundary
    # and ordinary control fixtures. Its arithmetic is never called CUDA.
    names=['small_depth_exact_seeded','small_depth_seeded_two_applications','cross_boundary_near','ordinary_w0_11x12','ordinary_seeded_two_applications']
    independent=[];conflicts=[]
    for name in names:
        c=lookup[0][name];ref=reference(c,'decimal');rows=[]
        for application in range(1,c['applications']+1):
            for field in FIELDS:
                key='finals_bits' if field=='diagnostic' else 'loss_bits' if field=='loss' else ('first_grad_' if application==1 else 'grad_')+field+'_bits'
                vals=ref['outputs'][key][:5] if field=='diagnostic' else ref['outputs'][key]
                # Native independent test explicitly widens the second-addition
                # bound; actual CUDA comparator keeps its original bound.
                native_policy=POLICY[field] if application==1 or field not in ('normal','depth','alpha') else {'normal':(6e-7,1e-4),'depth':(1e-6,2e-4),'alpha':(2e-6,2e-4)}[field]
                for repeat in (1,2):
                    words=actual_words(lookup[repeat-1][name],field,application)
                    for i,(v,w) in enumerate(zip(vals,words)):
                        actual=value(w);okay=acceptable(actual,v,native_policy)
                        if bits(v)!=w or not okay:rows.append({'field':field,'application':application,'repeat':repeat,'index':i,'independent_value':v,'independent_rounded_bits':bits(v),'cuda_bits':w,'within_independent_policy':okay})
                        if not(math.isfinite(v) and math.isfinite(actual)):continue
                        a,b=interval(actual,POLICY[field]),interval(v,native_policy);g=gap(a,b)
                        if g>0:conflicts.append({'case':name,'field':field,'application':application,'repeat':repeat,'index':i,'cuda_bits':w,'cuda_value':actual,'independent_value':v,'cuda_policy':POLICY[field],'independent_policy':native_policy,'cuda_interval':a,'independent_interval':b,'gap':g})
        independent.append({'name':name,'centers':len(ref['centers']),'differences':rows})
    exact=lookup[0]['small_depth_exact_seeded'];ref=reference(exact,'decimal')
    witness={'case':exact['name'],'index':14,'seed_bits':exact['seed_depth_bits'][14],'terms_decimal50':[{'center':i,'term':str(t)}for i,t in ref['depth_terms'][14]],'mathematical_increment_exact_rational':str(sum((Fraction(t) for _,t in ref['depth_terms'][14]),Fraction(0))),'witnesses':[c for c in conflicts if c['case']==exact['name'] and c['field']=='depth' and c['index']==14]}
    dump(out/'candidate-audit.json',{'authority':'CPU arithmetic hypotheses against both immutable actual CUDA repeats; no new GPU execution; host RN is not NVIDIA approximate arithmetic; order existence is not an atomic scheduling claim','frozen_cuda_policy':POLICY,'models':audits,'excluded':skipped})
    dump(out/'independent-intervals.json',{'authority':'Independent Decimal50 geometry and detached adjoints; separate native second-addition bounds retained; no criteria waived','cases':independent,'disjoint_intervals':conflicts,'exact_witness':witness})
    dump(out/'repeat-differences.json',{'authority':'Stored actual CUDA repeat raw differences, including scheduling nondeterminism','differences':repeat_differences,'disjoint_cuda_repeat_intervals':repeat_conflicts})
    result={'gpu_executed':False,'remote_executed':False,'central_build_executed':False,'numeric_policy_changed':False,'source_changed':False,'provenance':provenance,'model_summary':summary,'excluded_cases':len(skipped),'stored_repeat_differences':len(repeat_differences),'disjoint_interval_count':len(conflicts),'disjoint_cuda_repeat_intervals':len(repeat_conflicts),'witness':witness}
    dump(out/'summary.json',result);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve()
    if not out.is_relative_to(ROOT) or out==ROOT:raise ValueError('new staging child required')
    out.mkdir(parents=True,exist_ok=False);run(out)
    dump(out/'manifest.json',{'files':{q.name:sha(q) for q in sorted(out.iterdir()) if q.is_file()}})
if __name__=='__main__':main()
