#!/usr/bin/env python3
"""Offline request packager. No SSH, CUDA, process discovery, or device launch."""
import ast,datetime,hashlib,json,shutil,uuid
from pathlib import Path
H=Path(__file__).resolve().parent;OLD=Path('/Users/ben/work/lichtfeld-normal-consistency-cuda-staging');CAP=OLD/'evidence/20260921T014159930094Z'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def function_literal(p,name):
    tree=ast.parse(p.read_text());node=next(x for x in tree.body if isinstance(x,ast.FunctionDef)and x.name==name)
    return ast.literal_eval(next(x for x in node.body if isinstance(x,ast.Return)).value)
def run():
    O=H/'prepared-v4';O.mkdir(exist_ok=False);design=read(H/'offline-v3/workload-design.json');old=read(CAP/'request.json')
    for n,d in read(H/'offline-v3/manifest.json')['files'].items():assert sha(H/'offline-v3'/n)==d
    r={k:v for k,v in old.items()if k not in ('attempt_identity','inputs','owned_code_sha256')}
    r.update(reference_kind='unmodified_pinned_cuda_kernels_isolated_center_diagnostic',
        attempt_identity=dict(uuid=str(uuid.uuid4()),prepared_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),inputs=design['inputs'],
        analysis_policy=design['numeric_policy'],selection=design['selection'],
        expected_device_payload_bytes=design['maximum_owned_device_bytes'],planned_cases=design['cases'],planned_launches_per_repeat=design['planned_launches_per_repeat'],
        normalization_check='Retain fresh actual same-repeat baseline finals. Compare all words to immutable old capture. If inv_norm word differs, do not compare isolated results to stored-inv CPU predictions; label normalization_changed. No substitute finals or rerun.',
        grant_required=True,gpu_executed=False,
        not_validated=old['not_validated']+['Isolated output is atomicAdd(+0,term), so a zero term sign is not preserved. No register-level instrumentation or scheduler proof.',
        'Zeroing other center normals and zero-seeding gradients is authored control; thresholds/stats wrapper would reject these centers without deliberately reused full-scene CUDA normalization.'])
    r['bounds']=dict(cases=256,pixels=4096,maximum_owned_device_bytes=1048576,repeats=2,preflight_seconds=12,remote_process_seconds=90,capture_ssh_seconds=105,total_remote_seconds=117)
    (O/'authored-worker.py').write_bytes((H/'offline-v3/reviewed-worker.py.txt').read_bytes())
    (O/'authored-bootstrap.py').write_text(function_literal(OLD/'cuda_normal_consistency_reference.py','bootstrap_source'))
    shutil.copyfile(OLD/'windows_ui_admission.py',O/'windows_ui_admission.py')
    (O/'extracted.cu').write_bytes((H/'offline-v3/extracted.cu').read_bytes())
    (O/'source-provenance.json').write_bytes(canonical(r['source'])+b'\n')
    (O/'cpu-predictions-NOT-CUDA.json').write_bytes((H/'offline-v3/cpu-predictions-NOT-CUDA.json').read_bytes())
    compile((O/'authored-worker.py').read_text(),'authored-worker','exec');compile((O/'authored-bootstrap.py').read_text(),'authored-bootstrap','exec')
    tracked=[Path(__file__),H/'capture_controller_v4.py',H/'audit_capture_v2.py',*sorted(p for p in (H/'offline-v3').iterdir()if p.is_file()),
             CAP/'request.json',CAP/'run-1.json',CAP/'run-2.json',CAP/'compiled.ptx',CAP/'compiled.cubin',CAP/'compiler-provenance.json',
             *sorted(p for p in O.iterdir()if p.is_file())]
    r['local_admission_sha256']={str(p):sha(p)for p in tracked}
    (O/'request.json').write_bytes(canonical(r)+b'\n')
    info=dict(status='PREPARED_NOT_EXECUTED_NEW_GRANT_REQUIRED',request_sha256=sha(O/'request.json'),source_sha256=r['source']['sha256'],cases=len(r['inputs']),launches_per_repeat=r['planned_launches_per_repeat'],repeats=2,peak_owned_bytes=design['maximum_owned_device_bytes'],bounds=r['bounds'],
        kernel_source_identical_to_original_capture=True,worker_identical_to_reviewed_capture=True,device_or_remote_executed=False)
    (O/'preparation-summary.json').write_bytes(canonical(info)+b'\n')
    (O/'manifest.json').write_bytes(canonical(dict(files={p.name:sha(p)for p in O.iterdir()if p.is_file()and p.name!='manifest.json'}))+b'\n')
    print(json.dumps(info,indent=2))
if __name__=='__main__':run()
