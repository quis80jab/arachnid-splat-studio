#!/usr/bin/env python3
"""Offline structural/raw-bit audit; no math or scheduling claims from a fit."""
import base64,collections,hashlib,json,math,struct
from pathlib import Path
H=Path(__file__).resolve().parent
CAP=Path('/Users/ben/work/lichtfeld-normal-consistency-cuda-staging/evidence/20260921T014159930094Z')
def read(p):return json.loads(p.read_text())
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def words(v):return struct.pack('<'+'I'*len(v),*v)
def value(v):return struct.unpack('<f',struct.pack('<I',v))[0]
def write(p,v):p.write_bytes(canonical(v)+b'\n')
def check_case(c,inp,request):
    errors=[]
    def check(ok,what):
        if not ok:errors.append(what)
    check(c['name']==inp['name'],'name');n=inp['height']*inp['width'];g=(n+255)//256
    for name,v in inp.items():check(c.get(name)==v or name in ('kernel_executed','stats_authority','gradient_authority','loss_authority','finals_authority'),'input/metadata '+name)
    expected=2 if inp['route']==1 else 4
    check(c['kernel_executed']==1 and len(c['launches'])==expected,'execution/launch count')
    for row in c['launches']:check(row['threads']==256 and row['groups']in (1,g),'launch shape')
    check(c['gradient_authority']==1 and c['loss_authority']==1,'kernel authority')
    check(c['finals_authority']==(2 if inp['route']==1 else 1),'normalization authority')
    for field in request['array_fields']:check(c['output_sha256'][field]==sha(words(c[field])),'word hash '+field)
    check(len(c['grad_normal_bits'])==3*n and len(c['grad_depth_bits'])==n and len(c['grad_alpha_bits'])==n,'output extents')
    for name in ('normal','depth','alpha','roi'):check(c['readonly_after'][name]==inp[name+'_bits'],'readonly '+name)
    check(all(v==request['guards']for b in c['guards'].values()for v in b.values()),'guards')
    check(c['padding_words']==[request['canary']]*request['tail_words'],'tail canaries')
    check(c['finals_bits'][5]==request['canary'],'unused final slot')
    check(c['workspace_after_words']==c['finals_bits']+c['loss_partial_words']+c['padding_words'],'workspace')
    if inp['route']==1:
        check(c['stats_partial_words']==[request['canary']]*(6*g),'unexecuted stats canaries')
        check(c['loss_partial_words'][2*g:]==[request['canary']]*(4*g),'unwritten partials')
        center=inp['isolate_center'];w=inp['width'];neighbors={center-1,center+1,center-w,center+w}
        for field in ('depth','alpha'):check(all(word==0 for i,word in enumerate(c['grad_'+field+'_bits'])if i not in neighbors),'non-neighbor write '+field)
        check(all(word==0 for i,word in enumerate(c['grad_normal_bits'])if i%n!=center),'non-center normal write')
    return errors

def audit(prepared,out):
    request=read(prepared/'request.json');result=read(out/'raw-remote-result.json');runs=result.get('runs',[]);errors=[];raw=[];baselines=[];norm=[]
    build=result.get('build',{})
    if build:
        for ext,row in build.get('artifacts',{}).items():
            if ext not in ('ptx','cubin'):raise ValueError('Unknown compiler artifact')
            data=base64.b64decode(row['base64'],validate=True)
            if sha(data)!=row['sha256']:raise ValueError('Compiler artifact digest')
            (out/('compiled.'+ext)).write_bytes(data)
        write(out/'compiler-provenance.json',dict(flags=build.get('options'),flags_sha256=sha(canonical(build.get('options'))),compiler_log_sha256=sha(build.get('compiler_log','').encode()),libraries=build.get('dlls'),driver=result.get('host',{}).get('driver'),nvrtc_version=build.get('nvrtc_version')))
        (out/'compiler.log').write_text(build.get('compiler_log',''))
    old=[{c['name']:c for c in read(CAP/f'run-{i}.json')}for i in (1,2)]
    predictions={c['case']:c for c in read(prepared/'cpu-predictions-NOT-CUDA.json')}
    if runs and len(runs)!=2:errors.append('incomplete repeated workload')
    for repeat,run in enumerate(runs,1):
        write(out/f'run-{repeat}.json',run)
        if len(run)!=len(request['inputs']):errors.append('case count');continue
        for i,(c,inp)in enumerate(zip(run,request['inputs'])):
            errors.extend(f'{repeat}:{c.get("name")}:{e}'for e in check_case(c,inp,request))
            if inp['route']==1:
                base=run[inp['frozen_from_index']];old_base=old[0][base['name']]
                if c['finals_bits']!=base['finals_bits']:errors.append('same-repeat normalization copy differs')
                compatible=c['finals_bits'][4]==old_base['finals_bits'][4]
                norm.append(dict(repeat=repeat,case=c['name'],new_finals=c['finals_bits'],original_finals=old_base['finals_bits'],inv_norm_bit_equal=compatible,interpretation='comparable_stored_inv_norm'if compatible else 'normalization_changed_not_compared_to_stored_model'))
                if compatible:
                    prediction=predictions[c['name']]
                    for field in ('depth','alpha'):
                        for index,want in prediction['predicted_isolated_'+field].items():
                            at=int(index);got=c['grad_'+field+'_bits'][at]
                            if got!=want:raw.append(dict(repeat=repeat,case=c['name'],field=field,index=at,actual_cuda_bits=got,cpu_model_bits=want,finite=math.isfinite(value(got))and math.isfinite(value(want)),authority='Actual isolated CUDA output versus authored CPU prediction; no source-order fit'))
            else:
                for old_repeat,cc in enumerate(old,1):
                    for field in ('normal','depth','alpha'):
                        at,rt=request['analysis_policy']['primary_policy']['primary']['tolerances'][field]
                        for index,(got,want)in enumerate(zip(c['grad_'+field+'_bits'],cc[c['name']]['first_grad_'+field+'_bits'])):
                            if got!=want:
                                a,b=value(got),value(want);finite=math.isfinite(a)and math.isfinite(b)
                                baselines.append(dict(repeat=repeat,old_repeat=old_repeat,case=c['name'],field=field,index=index,new_cuda_bits=got,old_cuda_bits=want,within_original_bound=finite and abs(a-b)<=at+rt*abs(b)))
    repeat_diff=[]
    if len(runs)==2 and len(runs[0])==len(runs[1]):
        for a,b in zip(*runs):
            for field in request['array_fields']:
                for i,(x,y)in enumerate(zip(a[field],b[field])):
                    if x!=y:repeat_diff.append(dict(case=a['name'],field=field,index=i,first=x,second=y))
    if result.get('peak_owned_device_payload_bytes',0)>request['bounds']['maximum_owned_device_bytes']:errors.append('payload ceiling')
    partial=result.get('partial_observations',{})
    observed=any(c.get('kernel_executed')for run in runs for c in run) or any(c.get('kernel_executed')for run in partial.get('completed_runs',[])for c in run) or any(c.get('kernel_executed')for c in partial.get('current_cases',[]))
    execution=True if observed else (None if result.get('supervisor_child_started') else False)
    summary=dict(status=result.get('status'),actual_cuda_executed=execution,actual_cuda_outputs_observed=observed,structural_passed=bool(runs)and not errors,
        structural_errors=errors,repeats_received=len(runs),raw_local_model_differences=len(raw),normalization_changes=sum(not x['inv_norm_bit_equal']for x in norm),
        new_vs_original_baseline_raw_differences=len(baselines),new_baseline_outside_original_bound=sum(not x['within_original_bound']for x in baselines),repeat_raw_differences=len(repeat_diff),
        source_sha256=request['source']['sha256'],request_sha256=sha((prepared/'request.json').read_bytes()),scheduler_proof=False,apple_parity_claim=False,
        caveat='Zero-seeded isolated atomic results, not registers before atomicAdd. CPU predictions are not CUDA authority. All raw differences retained; no tolerances revised.')
    for name,data in [('summary.json',summary),('local-model-differences.json',raw),('normalization-observations.json',norm),('baseline-differences.json',baselines),('repeat-differences.json',repeat_diff)]:write(out/name,data)
    write(out/'manifest.json',dict(files={p.name:sha(p.read_bytes())for p in sorted(out.iterdir())if p.is_file()and p.name!='manifest.json'}))
    return summary
