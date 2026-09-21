#!/usr/bin/env python3
"""Complete-term capture v5: chunked, separately admitted requests that isolate
EVERY in-range geometric contributor of EVERY failing depth receiver in the 32
tiny DepthConsistency cases (1,048 failing words). Offline preparation only:
no transport, no device. Everything numerical (kernels, worker, bootstrap,
admission policy, isolation pattern, numeric policy, bounds) is byte-identical
to cuda-contributions-v4/prepared-v4; only the case list differs.
"""
import copy,datetime,hashlib,json,sys,uuid
from pathlib import Path
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent;STAGE=H.parent
V4=Path('/Users/ben/work/lichtfeld-normal-consistency-rounding-staging/cuda-contributions-v4')
R=V4.parent
OLD=Path('/Users/ben/work/lichtfeld-normal-consistency-cuda-staging');CAP=OLD/'evidence/20260921T014159930094Z'
sys.path.insert(0,str(R/'source-ops-v2'))
from site_model import SiteOps,ROLES,model
CASES_PER_CHUNK=2
BOUNDS=dict(cases=256,pixels=4096,maximum_owned_device_bytes=1048576,repeats=2,preflight_seconds=12,remote_process_seconds=90,capture_ssh_seconds=105,total_remote_seconds=117)
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def digest(c):return hashlib.sha256(json.dumps({k:v for k,v in c.items()if k!='input_sha256'},sort_keys=True,separators=(',',':')).encode()).hexdigest()

def design(k,names,cases,cuda,plan,old):
    rows=[];selection=[];predictions=[];peak=0
    for name in names:
        baseline=copy.deepcopy(cases[name]);bi=len(rows);baseline['applications']=1
        baseline['input_sha256']=digest(baseline);rows.append(baseline)
        w,h=baseline['width'],baseline['height'];n=w*h
        targets=sorted(plan[name]['failing_receivers'])
        # Every in-range geometric contributor of every failing receiver, plus
        # the inactive border control 0 (same method as prepared-v4).
        centers=sorted({j for i in targets for j in (i-1,i+1,i-w,i+w)if 0<=j<n}|{0})
        selection.append(dict(case=name,reason='All failing depth receivers of this case from the immutable inline-atomic-v3 Apple/CUDA report (complete-term capture)',receivers=targets,centers=centers,source_input_sha256=cases[name]['input_sha256'],captured_final_bits=cuda[name]['finals_bits'],normalization_policy='Future execution must compare fresh baseline finals to captured words before interpreting isolated cases; discrepancies retained. No synthetic finals.'))
        for center in centers:
            q=copy.deepcopy(baseline);q.update(name=name+'__isolated_'+str(center),route=1,frozen_from_index=bi,isolate_center=center,
                pattern='Authored frozen-normalization diagnostic: keep original center normal and all original depth/alpha/ROI/intrinsics; other center normals zero; all adjoint seeds +0. Unmodified source gradient/loss kernels; not trainer wrapper.')
            q['normal_bits']=[0]*(3*n)
            for ch in range(3):q['normal_bits'][ch*n+center]=baseline['normal_bits'][ch*n+center]
            for field in ('normal','depth','alpha'):q['seed_'+field+'_bits']=[0]*len(q['seed_'+field+'_bits'])
            q['input_sha256']=digest(q);rows.append(q)
            modeled=dict(q,finals_bits=cuda[name]['finals_bits']);output,part,ss=model(modeled,SiteOps(ROLES))
            active={s['i']for s in ss}
            receivers=sorted({center-1,center+1,center-w,center+w}&set(range(n)))
            predictions.append(dict(case=q['name'],center=center,modeled_active=center in active,cpu_model_only=True,
                predicted_isolated_depth={str(i):output['depth'][i]for i in receivers},predicted_isolated_alpha={str(i):output['alpha'][i]for i in receivers},
                output_semantics='Source atomicAdd result with +0 seed, not raw pre-atomic register; no concurrent writer at a receiver'))
        for c in rows[bi:]:
            lengths=[len(c[x])for x in ('normal_bits','depth_bits','alpha_bits','roi_bits','seed_normal_bits','seed_depth_bits','seed_alpha_bits')]+[1,6+6*c['groups']+old['tail_words']]
            peak=max(peak,4*(sum(lengths)+2*len(old['guards'])*len(lengths)))
    assert len(rows)<=256 and peak<=1048576,(len(rows),peak)
    policy=dict(primary_cuda_bounds_unchanged=True,primary_policy=read(R/'full-foundation-v1/acceptance-policy.json'),
      contribution_analysis='Record every raw CUDA repeat word and compare bitwise to each CPU arithmetic model separately. No invented tolerance or local-term pass claim. Full seeded baseline comparisons keep original frozen component bounds.',
      repeats='Two actual workloads if separately granted; preserve any differences, never require invented equality.',
      authority='Authored input isolation and same-repeat actual normalization reuse. Unmodified pinned gradient/loss kernels would be CUDA authority only after actual execution.',
      exclusions=['No original trainer/host wrapper execution','No scheduler proof or timed atomic-order trace','No Apple execution','No captured register before atomicAdd(+0,term)','No full trainer parity'])
    spec=dict(status='OFFLINE_INPUT_SOURCE_DESIGN_ONLY_NOT_EXECUTABLE_REQUEST',chunk=k,chunk_cases=list(names),pinned_ref=old['pinned_ref'],source_sha256=old['source']['sha256'],inputs=rows,selection=selection,numeric_policy=policy,
      cases=len(rows),planned_launches_per_repeat=sum(4 if c['route']==0 else 2 for c in rows),planned_repeats=2,maximum_owned_device_bytes=peak,hard_payload_ceiling=1048576,
      cuda_executed=False,remote_executed=False,request_sealed=False,transport_authored=False,future_admission=old['execution_admission'],reviewed_packages=old['packages'],
      next_required='Chunk-level exact-hash admission by the coordinator, then one serialized RTX 2080 grant per chunk.')
    return spec,predictions

def package(k,spec,predictions,old):
    O=H/'prepared-v5'/f'chunk-{k:02d}';O.mkdir(parents=True,exist_ok=False)
    v4m=read(V4/'prepared-v4/manifest.json')['files']
    for name in ('authored-worker.py','authored-bootstrap.py','windows_ui_admission.py','extracted.cu'):
        data=(V4/'prepared-v4'/name).read_bytes();assert hashlib.sha256(data).hexdigest()==v4m[name],name;(O/name).write_bytes(data)
    assert (O/'extracted.cu').read_text()==old['source']['text']
    (O/'source-provenance.json').write_bytes(canonical(old['source'])+b'\n');save(O/'cpu-predictions-NOT-CUDA.json',predictions)
    compile((O/'authored-worker.py').read_text(),'authored-worker','exec');compile((O/'authored-bootstrap.py').read_text(),'authored-bootstrap','exec')
    r={x:v for x,v in old.items()if x not in ('attempt_identity','inputs','owned_code_sha256')}
    r.update(reference_kind='unmodified_pinned_cuda_kernels_isolated_center_diagnostic',
        attempt_identity=dict(uuid=str(uuid.uuid4()),prepared_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),inputs=spec['inputs'],
        analysis_policy=spec['numeric_policy'],selection=spec['selection'],expected_device_payload_bytes=spec['maximum_owned_device_bytes'],planned_cases=spec['cases'],planned_launches_per_repeat=spec['planned_launches_per_repeat'],
        normalization_check='Retain fresh actual same-repeat baseline finals. Compare all words to immutable old capture. If inv_norm word differs, do not compare isolated results to stored-inv CPU predictions; label normalization_changed. No substitute finals or rerun.',
        grant_required=True,gpu_executed=False,capture_series='complete-term-v5',chunk=k,chunk_cases=spec['chunk_cases'],
        not_validated=old['not_validated']+['Isolated output is atomicAdd(+0,term), so a zero term sign is not preserved. No register-level instrumentation or scheduler proof.',
        'Zeroing other center normals and zero-seeding gradients is authored control; thresholds/stats wrapper would reject these centers without deliberately reused full-scene CUDA normalization.'],bounds=BOUNDS)
    D=H/'offline-v5'/f'chunk-{k:02d}'
    tracked=[Path(__file__),H/'capture_controller_v5.py',V4/'audit_capture_v2.py',CAP/'request.json',CAP/'run-1.json',CAP/'run-2.json',CAP/'compiled.ptx',CAP/'compiled.cubin',CAP/'compiler-provenance.json',
             *sorted(p for p in D.iterdir()if p.is_file()),*sorted(p for p in O.iterdir()if p.is_file())]
    r['local_admission_sha256']={str(p):sha(p)for p in tracked}
    (O/'request.json').write_bytes(canonical(r)+b'\n')
    info=dict(status='PREPARED_NOT_EXECUTED_NEW_GRANT_REQUIRED',chunk=k,request_sha256=sha(O/'request.json'),source_sha256=r['source']['sha256'],cases=len(r['inputs']),launches_per_repeat=r['planned_launches_per_repeat'],repeats=2,peak_owned_bytes=spec['maximum_owned_device_bytes'],bounds=BOUNDS,
        kernel_source_identical_to_original_capture=True,worker_identical_to_reviewed_capture=True,device_or_remote_executed=False)
    (O/'preparation-summary.json').write_bytes(canonical(info)+b'\n')
    (O/'manifest.json').write_bytes(canonical(dict(files={p.name:sha(p)for p in O.iterdir()if p.is_file()and p.name!='manifest.json'}))+b'\n')
    return info

def run():
    old=read(CAP/'request.json');cases={c['name']:c for c in old['inputs']};cuda={c['name']:c for c in read(CAP/'run-1.json')}
    for name,h in read(CAP/'manifest.json')['files'].items():assert sha(CAP/name)==h
    plan=read(STAGE/'capture-plan-v1-receivers.json');names=list(plan)
    chunks=[names[i:i+CASES_PER_CHUNK]for i in range(0,len(names),CASES_PER_CHUNK)]
    summaries=[]
    for k,group in enumerate(chunks):
        D=H/'offline-v5'/f'chunk-{k:02d}';D.mkdir(parents=True,exist_ok=False)
        spec,predictions=design(k,group,cases,cuda,plan,old)
        save(D/'workload-design.json',spec);save(D/'cpu-predictions-NOT-CUDA.json',predictions)
        save(D/'manifest.json',dict(files={p.name:sha(p)for p in D.iterdir()if p.is_file()and p.name!='manifest.json'}))
        summaries.append(package(k,spec,predictions,old))
    save(H/'PREPARED-CHUNKS.json',summaries)
    for s in summaries:print(json.dumps({k:s[k]for k in ('chunk','cases','launches_per_repeat','peak_owned_bytes','request_sha256')}))
if __name__=='__main__':run()
