#!/usr/bin/env python3
"""Prepare inputs/source only; contains NO transport or execution entry point."""
import copy,hashlib,itertools,json,sys
from pathlib import Path
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent;R=H.parent;OLD=Path('/Users/ben/work/lichtfeld-normal-consistency-cuda-staging')
CAP=OLD/'evidence/20260921T014159930094Z';PREP=OLD/'prepared/20260921T014135871838Z'
sys.path.insert(0,str(R/'source-ops-v2'))
from site_model import SiteOps,ROLES,model,bits,value,add
NAMES=('small_depth_exact_seeded','small_fx_bits_1065353215','small_depth_all_ulp_1','small_single_depth_65_64','ordinary_w0_11x12','ordinary_w1_11x12','ordinary_w0_32x33')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def digest(c):return hashlib.sha256(json.dumps({k:v for k,v in c.items()if k!='input_sha256'},sort_keys=True,separators=(',',':')).encode()).hexdigest()
def sum_bits(seed,ts):
    v=value(seed)
    for _,_,term in ts:v=add(v,term)
    return bits(v)
def run():
    O=H/'offline-v3';O.mkdir(exist_ok=False)
    old=read(CAP/'request.json');cases={c['name']:c for c in old['inputs']};cuda={c['name']:c for c in read(CAP/'run-1.json')}
    for name,h in read(CAP/'manifest.json')['files'].items():assert sha(CAP/name)==h
    assert (PREP/'extracted.cu').read_text()==old['source']['text']
    (O/'extracted.cu').write_text(old['source']['text']);save(O/'source-provenance.json',old['source'])
    # Snapshot reviewed, unmodified CPU dispatch machinery for future review;
    # never invoke/import its remote worker in this preparation.
    (O/'reviewed-worker.py.txt').write_bytes((PREP/'authored-worker.py').read_bytes())
    compile((PREP/'authored-worker.py').read_text(),'reviewed-worker.py','exec')
    rows=[];selection=[];predictions=[];peak=0
    topology=read(R/'source-ops-v2/results-v1/topology.json');fails={x['case']:x['indices']for x in topology}
    for name in NAMES:
        baseline=copy.deepcopy(cases[name]);baseline_index=len(rows);baseline['applications']=1
        baseline['input_sha256']=digest(baseline);rows.append(baseline)
        _,terms,ss=model(cuda[name],SiteOps(ROLES));active={s['i']for s in ss};targets=[]
        if name in fails and fails[name]:
            f=fails[name];targets=sorted({f[0],f[len(f)//2],f[-1]});reason='First/median/last failed receiver from immutable actual Apple/CUDA report'
        else:
            # Select raw arithmetic gaps despite passing numerical bounds.
            for field in ('depth','alpha'):
                for i,t in enumerate(terms[field]):
                    wanted=cuda[name]['first_grad_'+field+'_bits'][i]
                    possible={sum_bits(cuda[name]['seed_'+field+'_bits'][i],perm)for perm in itertools.permutations(t)}
                    if wanted not in possible and i not in targets:targets.append(i)
                    if len(targets)>=3:break
                if len(targets)>=3:break
            reason='First three receiver indices with raw CUDA word not obtainable under any modeled local-term permutation'
        # Include the changed receiver for a single-depth perturbation, found
        # from raw source inputs rather than a hard-coded source-center rule.
        base=cases['small_depth_exact_seeded']
        if len(baseline['depth_bits'])==len(base['depth_bits']) and all(baseline[k]==base[k] for k in ('normal_bits','alpha_bits','fx_bits','fy_bits','cx_bits','cy_bits')):
            changed=[i for i,(a,b)in enumerate(zip(baseline['depth_bits'],base['depth_bits']))if a!=b]
            if len(changed)==1:
                targets=sorted(set(targets+changed));reason+='; also the uniquely perturbed depth receiver'
        assert targets,(name,'No diagnostic targets')
        w,h=baseline['width'],baseline['height'];n=w*h
        # Include every geometric contributor, even if the CPU model says it
        # is inactive; otherwise a CUDA/CPU validity discrepancy is hidden.
        centers=sorted({j for i in targets for j in (i-1,i+1,i-w,i+w)if 0<=j<n})
        # One inactive border control per scene, matching the existing route1 method.
        centers=sorted(set(centers)|{0})
        selection.append(dict(case=name,reason=reason,receivers=targets,centers=centers,source_input_sha256=cases[name]['input_sha256'],captured_final_bits=cuda[name]['finals_bits'],normalization_policy='Future execution must compare fresh baseline finals to captured words before interpreting isolated cases; discrepancies retained. No synthetic finals.'))
        for center in centers:
            q=copy.deepcopy(baseline);q.update(name=name+'__isolated_'+str(center),route=1,frozen_from_index=baseline_index,isolate_center=center,
                pattern='Authored frozen-normalization diagnostic: keep original center normal and all original depth/alpha/ROI/intrinsics; other center normals zero; all adjoint seeds +0. Unmodified source gradient/loss kernels; not trainer wrapper.')
            q['normal_bits']=[0]*(3*n)
            for ch in range(3):q['normal_bits'][ch*n+center]=baseline['normal_bits'][ch*n+center]
            for field in ('normal','depth','alpha'):q['seed_'+field+'_bits']=[0]*len(q['seed_'+field+'_bits'])
            q['input_sha256']=digest(q);rows.append(q)
            modeled=dict(q,finals_bits=cuda[name]['finals_bits']);output,part,_=model(modeled,SiteOps(ROLES))
            # Model is explicitly CPU and uses captured finals only for prediction.
            receivers=sorted({center-1,center+1,center-w,center+w}&set(range(n)))
            predictions.append(dict(case=q['name'],center=center,modeled_active=center in active,cpu_model_only=True,
                predicted_isolated_depth={str(i):output['depth'][i]for i in receivers},predicted_isolated_alpha={str(i):output['alpha'][i]for i in receivers},
                output_semantics='Source atomicAdd result with +0 seed, not raw pre-atomic register; no concurrent writer at a receiver'))
        # Exact reviewed worker allocation accounting with guard/padding words.
        for c in rows[baseline_index:]:
            lengths=[len(c[k])for k in ('normal_bits','depth_bits','alpha_bits','roi_bits','seed_normal_bits','seed_depth_bits','seed_alpha_bits')]+[1,6+6*c['groups']+old['tail_words']]
            peak=max(peak,4*(sum(lengths)+2*len(old['guards'])*len(lengths)))
    assert len(rows)<=256 and peak<=1048576
    policy=dict(primary_cuda_bounds_unchanged=True,primary_policy=read(R/'full-foundation-v1/acceptance-policy.json'),
      contribution_analysis='Record every raw CUDA repeat word and compare bitwise to each CPU arithmetic model separately. No invented tolerance or local-term pass claim. Full seeded baseline comparisons keep original frozen component bounds.',
      repeats='Two actual workloads if separately granted; preserve any differences, never require invented equality.',
      authority='Authored input isolation and same-repeat actual normalization reuse. Unmodified pinned gradient/loss kernels would be CUDA authority only after actual execution.',
      exclusions=['No original trainer/host wrapper execution','No scheduler proof or timed atomic-order trace','No Apple execution','No captured register before atomicAdd(+0,term)','No full trainer parity'])
    spec=dict(status='OFFLINE_INPUT_SOURCE_DESIGN_ONLY_NOT_EXECUTABLE_REQUEST',pinned_ref=old['pinned_ref'],source_sha256=old['source']['sha256'],inputs=rows,selection=selection,numeric_policy=policy,
      cases=len(rows),planned_launches_per_repeat=sum(4 if c['route']==0 else 2 for c in rows),planned_repeats=2,maximum_owned_device_bytes=peak,hard_payload_ceiling=1048576,
      cuda_executed=False,remote_executed=False,request_sealed=False,transport_authored=False,
      future_admission=old['execution_admission'],reviewed_packages=old['packages'],
      next_required='Review selection, write separately admitted local controller/output auditor, seal exact cache/source/runtime closure, obtain fresh coordinator slot before any remote query or device execution.')
    save(O/'workload-design.json',spec);save(O/'cpu-predictions-NOT-CUDA.json',predictions)
    ptx=(CAP/'compiled.ptx').read_text();matches=[dict(line=i,text=line.strip())for i,line in enumerate(ptx.splitlines(),1)if any(op in line for op in ('div.approx.ftz.f32','rcp.approx.ftz.f32','sqrt.approx.ftz.f32','fma.rn.ftz.f32','atom.global.add.f32','red.global.add.f32'))]
    save(O/'existing-ptx-anchors.json',dict(ptx_sha256=sha(CAP/'compiled.ptx'),authority='Previously captured PTX only, no new compiler/device observation',instructions=matches))
    inp=[Path(__file__),CAP/'request.json',CAP/'run-1.json',CAP/'compiled.ptx',PREP/'authored-worker.py',R/'source-ops-v2/site_model.py',R/'source-ops-v2/results-v1/topology.json']
    save(O/'manifest.json',dict(inputs={str(p):sha(p)for p in inp},files={p.name:sha(p)for p in O.iterdir()if p.is_file()}))
    print(json.dumps({k:spec[k]for k in ('status','cases','planned_launches_per_repeat','planned_repeats','maximum_owned_device_bytes','source_sha256')},indent=2));print(json.dumps(selection,indent=2))
if __name__=='__main__':run()
