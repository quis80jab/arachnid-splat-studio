#!/usr/bin/env python3
"""Offline analysis of immutable actual Apple diagnostic and stored CUDA.
No device execution. CPU reconstruction is explicitly not a full GPU API result.
"""
import argparse,collections,hashlib,json,math,sys
from pathlib import Path
sys.dont_write_bytecode=True
from arithmetic_model import ROOT,CAPTURE,Ops,bits,value,add,mul,sample,gradients
from audit_rounding_v2 import POLICY,acceptable,interval,gap
REQUEST=ROOT/'prepared-apple-v3/request.json'
REQUEST_SHA='612182614599a7966d078f7920c56cdb844b09929b8f006c3236370aa967ed2a'
REPORT=REQUEST.parent/'attempt/apple-probe.json'
REPORT_SHA='ed7524a125e239fa064395bf94d3974cb1cc28088367988ae395bd375b6dd488'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def label(k):
    for start,end,name in [(0,0,'active'),(1,1,'effective_alpha'),(2,4,'tx'),(5,7,'ty'),(8,10,'raw_cross'),(11,11,'norm_squared'),(12,12,'raw_norm'),(13,13,'facing_sign'),(14,16,'depth_normal'),(17,19,'rendered_unit_normal'),(20,20,'rendered_norm'),(21,21,'cosine'),(22,22,'g_weight'),(23,23,'raw_adjoint_scale'),(24,26,'raw_adjoint'),(27,29,'tx_adjoint'),(30,32,'ty_adjoint'),(33,36,'expected_depth_adjoint'),(37,40,'depth_contribution'),(41,44,'alpha_contribution'),(45,48,'neighbor_expected_depth'),(49,52,'neighbor_alpha'),(53,63,'padding')]:
        if start<=k<=end:return name,k-start
    raise ValueError(k)
def active_trace(c,i,variant,inv):
    op=Ops(variant=='candidate');s=sample(c,i,op)
    if s is None:return None
    g=gradients(s,inv,op);gw=mul(inv,s['aw']);scale=op.div(mul(-gw,s['sign']),s['norm'])
    return list(map(bits,[1.,s['aw'],*s['tx'],*s['ty'],*s['raw'],s['normsq'],s['norm'],s['sign'],*s['nd'],*s['nh'],s['nn'],s['cos'],gw,scale,*g['gr'],*g['gx'],*g['gy'],*g['ge'],*g['gd'],*g['ga'],*s['e'],*s['a']]))
def reconstruct(c,row):
    # No GPU gather/reduction was launched. Readbacks supply these local terms;
    # Python f32 serial-add and host double stats are authored offline control.
    n=c['height']*c['width'];op=Ops();words=row['words'];inv=value(row['frozenInvNormBits'])
    terms={f:[[]for _ in range(n)]for f in ('depth','alpha')};gn=list(c['seed_normal_bits']);aw=cs=ls=0.;count=0
    for i in range(n):
        v=list(map(value,words[64*i:64*i+53]))
        if v[0]!=1:continue
        count+=1;aw+=v[1];cs+=v[1]*v[21]
        if inv==0:continue
        ls+=v[1]*(1.-v[21]);scale=op.div(-v[22],v[20])
        for j in range(3):
            at=j*n+i;gn[at]=bits(add(value(gn[at]),mul(scale,add(v[14+j],-mul(v[21],v[17+j])))))
        for j,receiver in enumerate((i+1,i-1,i+c['width'],i-c['width'])):
            for field,slot in [('depth',37),('alpha',41)]:terms[field][receiver].append((j,i,words[64*i+slot+j]))
    output={'normal':gn,'loss':[bits(mul(inv,value(bits(ls))))],'diagnostic':list(map(bits,[float(count>=64 and aw>=16),aw,float(count),cs/aw if aw else 0.,value(bits(value(c['weight_bits'])/max(aw,1))) if count>=64 and aw>=16 else 0.]))}
    for field,rows in terms.items():
        result=[]
        for i,parts in enumerate(rows):
            v=value(c['seed_'+field+'_bits'][i])
            for _,_,word in sorted(parts):v=add(v,value(word))
            result.append(bits(v))
        output[field]=result
    return output,terms

def analyze(out):
    if sha(REQUEST)!=REQUEST_SHA or sha(REPORT)!=REPORT_SHA:raise ValueError('Prepared request or raw Apple report drift')
    release=json.loads((REQUEST.parent/'attempt/gpu-slot-release.json').read_text());request=json.loads(REQUEST.read_text());report=json.loads(REPORT.read_text())
    if release.get('exit_code')!=0 or release.get('live_owned_child_processes') or not release.get('gpu_slot_released') or release['report_sha256']!=REPORT_SHA:raise ValueError('Device completion/reap not proven')
    runs=[json.loads((CAPTURE/f'run-{i}.json').read_text())for i in (1,2)];sources={c['name']:c for c in runs[0]}
    records={(r['name'],r['shader'],r['repeat']):r for r in report['records']}
    expected={(name,variant,repeat) for name in request['cases'] for variant in ('baseline','candidate')for repeat in (1,2)}
    if set(records)!=expected or len(report['records'])!=12:raise ValueError('Probe coverage drift')
    repeat_differences=[];variant_differences=[];cpu_differences=[];memberships=[];reconstructions=[];cpu_checked=0;raw_words=0;padding_words=0
    stored=json.loads(Path('/Users/ben/work/lichtfeld-local-build/training-evidence/normal-consistency-cuda-apple-initial-20260921.json').read_text());apple={c['name']:c for c in stored['cases']}
    summaries=[]
    for name in request['cases']:
        c=sources[name];n=c['height']*c['width'];summary={'name':name,'cuda_active_counts':[value(next(x for x in run if x['name']==name)['finals_bits'][2])for run in runs]}
        for variant in ('baseline','candidate'):
            first=records[name,variant,1];second=records[name,variant,2]
            for i,(a,b)in enumerate(zip(first['words'],second['words'])):
                if a!=b:repeat_differences.append({'name':name,'shader':variant,'pixel':i//64,'slot':i%64,'repeat1_bits':a,'repeat2_bits':b})
            totals=collections.Counter();all_reconstruction_diffs=[]
            for repeat in (1,2):
                row=records[name,variant,repeat]
                if row['status']!=0 or len(row['words'])!=64*n or row['frozenInvNormBits']!=c['finals_bits'][4]:raise ValueError('status/extent/normalization differs')
                raw_words+=len(row['words']);active=0
                for i in range(n):
                    words=row['words'][64*i:64*i+64];model=active_trace(c,i,variant,value(row['frozenInvNormBits']));active+=words[0]==0x3f800000
                    if words[0]not in (0,0x3f800000):raise ValueError('invalid activity word')
                    if bool(model)!=(words[0]==0x3f800000):memberships.append({'name':name,'shader':variant,'repeat':repeat,'pixel':i,'gpu_active_bits':words[0],'cpu_active':bool(model)})
                    if model is not None:
                        for k,(actual,predicted)in enumerate(zip(words,model)):
                            cpu_checked+=1
                            if actual!=predicted:cpu_differences.append({'name':name,'shader':variant,'repeat':repeat,'pixel':i,'slot':k,'field':label(k)[0],'gpu_bits':actual,'cpu_model_bits':predicted})
                    if any(words[53:]):raise ValueError('padding not zero')
                    padding_words+=11
                summary[variant+'_active']=active
                reconstructed,terms=reconstruct(c,row)
                for cuda_repeat,run in enumerate(runs,1):
                    actual=next(x for x in run if x['name']==name)
                    for field in ('normal','depth','alpha','loss','diagnostic'):
                        expected_words=actual['finals_bits'][:5] if field=='diagnostic' else actual['loss_bits'] if field=='loss' else actual['first_grad_'+field+'_bits']
                        for i,(a,b)in enumerate(zip(reconstructed[field],expected_words)):
                            totals['cuda_components']+=1;okay=acceptable(value(a),value(b),POLICY[field]);totals['outside_cuda_policy']+=not okay;totals['raw_vs_cuda']+=a!=b
                            if a!=b or not okay:all_reconstruction_diffs.append({'apple_repeat':repeat,'cuda_repeat':cuda_repeat,'field':field,'index':i,'cpu_reconstructed_bits':a,'cuda_bits':b,'within_policy':okay})
                baseline_difference=[]
                if variant=='baseline':
                    native=apple[name]['outputs'][0]
                    for field in ('normal','depth','alpha','loss','diagnostic'):
                        expected_words=native[('diagnostics' if field=='diagnostic' else field)+'Bits']
                        for i,(a,b)in enumerate(zip(reconstructed[field],expected_words)):
                            totals['stored_apple_components']+=1;totals['raw_vs_stored_apple']+=a!=b
                            if a!=b:baseline_difference.append({'field':field,'index':i,'cpu_reconstructed_bits':a,'original_apple_bits':b})
                witness=None
                if name=='small_depth_exact_seeded':
                    witness={'receiver':14,'seed_bits':c['seed_depth_bits'][14],'terms':[{'center':i,'direction':j,'measured_gpu_bits':b,'measured_gpu_value':value(b)}for j,i,b in sorted(terms['depth'][14])],'cpu_reconstructed_bits':reconstructed['depth'][14],'cpu_reconstructed_value':value(reconstructed['depth'][14]),'cuda_bits':[next(x for x in run if x['name']==name)['first_grad_depth_bits'][14]for run in runs]}
                reconstructions.append({'name':name,'shader':variant,'apple_repeat':repeat,'authority':'CPU reconstruction using actual Apple trace contributions; not a full GPU Foundation run','outputs':reconstructed,'stored_baseline_differences':baseline_difference,'receiver14':witness})
            summary[variant+'_reconstruction_summary']=dict(totals);summary[variant+'_reconstruction_differences']=all_reconstruction_diffs
        summaries.append(summary)
        for repeat in (1,2):
            a,b=records[name,'baseline',repeat],records[name,'candidate',repeat]
            for i,(x,y)in enumerate(zip(a['words'],b['words'])):
                if x!=y:variant_differences.append({'name':name,'repeat':repeat,'pixel':i//64,'slot':i%64,'field':label(i%64)[0],'component':label(i%64)[1],'baseline_bits':x,'candidate_bits':y})
    # Compare identical local input/frozen-normalizer fields before asserting
    # trace contributions equal a stored isolated CUDA launch's output words.
    isolated=[];isolated_counts={v:{'compared':0,'exact':0}for v in ('baseline','candidate')}
    for cuda_repeat,run in enumerate(runs,1):
        for c in run:
            if c['route']!=1 or c['isolate_center']==2:continue
            center=c['isolate_center'];base=sources['small_depth_exact_seeded']
            for key in ('depth_bits','alpha_bits','roi_bits','height','width','weighted','fx_bits','fy_bits','cx_bits','cy_bits','weight_bits'):
                if c[key]!=base[key]:raise ValueError('isolated CUDA input mismatch '+key)
            n=c['height']*c['width']
            for k in range(3):
                if c['normal_bits'][k*n+center]!=base['normal_bits'][k*n+center]:raise ValueError('isolated center normal mismatch')
                if any(c['normal_bits'][k*n+i]!=0 for i in range(n) if i!=center):raise ValueError('isolated fixture has other nonzero normals')
            if c['finals_bits'][4]!=base['finals_bits'][4]:raise ValueError('isolated CUDA frozen inv mismatch')
            for variant in ('baseline','candidate'):
                for apple_repeat in (1,2):
                    row=records[base['name'],variant,apple_repeat];words=row['words']
                    for j,receiver in enumerate((center+1,center-1,center+c['width'],center-c['width'])):
                        for field,slot in [('depth',37),('alpha',41)]:
                            a,b=words[64*center+slot+j],c['grad_'+field+'_bits'][receiver]
                            isolated_counts[variant]['compared']+=1;isolated_counts[variant]['exact']+=a==b
                            isolated.append({'name':c['name'],'center':center,'receiver':receiver,'direction':j,'field':field,'shader':variant,'apple_repeat':apple_repeat,'cuda_repeat':cuda_repeat,'apple_contribution_bits':a,'cuda_isolated_output_bits':b,'exact':a==b})
    result={'request_sha256':REQUEST_SHA,'report_sha256':REPORT_SHA,'device':report['device'],'peakSessionBytes':report['peakSessionBytes'],'status':'actual Apple diagnostic completed; no full Foundation comparison claimed','dispatches':12,'raw_words':raw_words,'padding_words_zero':padding_words,'repeat_raw_differences':len(repeat_differences),'variant_raw_differences':len(variant_differences),'cpu_active_trace_words_compared':cpu_checked,'cpu_active_trace_raw_differences':len(cpu_differences),'cpu_membership_differences':len(memberships),'isolated_actual_cuda_comparison':isolated_counts,'isolated_input_scope':'Depth/alpha/ROI/intrinsics and frozen normalization identical; three locally-read normal words identical; 131 other isolated centers have authored zero normals to suppress their gradients, verified explicitly.','cases':summaries,'policy_changed':False,'disjoint_policy_resolution':'OPEN: no scalar satisfies both first-application depth[14] intervals; actual local FMA correction does not waive this conflict','release_file':str(REQUEST.parent/'attempt/gpu-slot-release.json')}
    dump(out/'summary.json',result);dump(out/'variant-differences.json',variant_differences);dump(out/'repeat-differences.json',repeat_differences);dump(out/'cpu-trace-comparison.json',{'differences':cpu_differences,'membership_differences':memberships});dump(out/'cpu-reconstructed-outputs.json',reconstructions);dump(out/'isolated-cuda-comparison.json',isolated)
    dump(out/'manifest.json',{'inputs':{str(p):sha(p)for p in [REQUEST,REPORT,REQUEST.parent/'attempt/gpu-slot-release.json',CAPTURE/'run-1.json',CAPTURE/'run-2.json',Path(__file__),ROOT/'normal_consistency_rounding_probe.slang']},'files':{p.name:sha(p)for p in sorted(out.iterdir())if p.is_file()}})
    print(json.dumps({k:v for k,v in result.items()if k!='cases'},indent=2))
    for c in summaries:print(c['name'],{k:v for k,v in c.items()if not k.endswith('differences')})

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args();out=a.out.resolve()
    if not out.is_relative_to(ROOT)or out==ROOT:raise ValueError('new staging child required')
    out.mkdir(parents=True,exist_ok=False);analyze(out)
if __name__=='__main__':main()
