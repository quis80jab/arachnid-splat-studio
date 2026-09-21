#!/usr/bin/env python3
"""One cache-only pinned DepthConsistency capture, with a separate offline prepare.

capture requires a new coordinator GPU grant AND the exact prepared identity.
No implicit preflight, unchanged retries, downloads, repairs or central builds.
"""
import argparse
import ast
import datetime
import json
from pathlib import Path
import subprocess
import sys
import uuid
sys.dont_write_bytecode = True
from normal_consistency_common import *
from normal_consistency_source import prepare_source
from normal_consistency_cases import fixture_inputs
import windows_ui_admission as admission

EXCLUSIONS = [
    'Original Tensor/host launch wrappers, CUDA check macros, trainer scheduling/camera scaling and rasterizer are not executed.',
    'PriorDepth/PriorMap/Flatten kernels are separate tasks, not captured.',
    'Apple execution/comparison and full trainer parity are not claimed.',
    'Metadata empty/dtype/layout skips are authored control, not observed original-wrapper/native refusal.',
    'Unsafe pointers, deliberate GPU alias/OOB/stride/capacity faults and native transactional refusal are not executed.',
    'Source grid-stride block cap above262144 pixels is not covered; bounded input N<=4096.',
    'Frozen isolated-center experiments copy actual baseline finals via authored host control; not original full-wrapper calls.',
]
OWNED_CODE = ['cuda_normal_consistency_reference.py', 'normal_consistency_common.py', 'normal_consistency_source.py',
              'normal_consistency_cases.py', 'normal_consistency_cpu.py', 'normal_consistency_audit.py',
              'normal_consistency_remote.py', 'windows_ui_admission.py', 'mac_normal_consistency_cuda_fixture.hpp']


def build_worker():
    verify_sources()
    reviewed = ROOT/'reviewed/cuda_runtime_oracle.py'
    original = function_source(reviewed.read_text(), 'remote_worker')
    first = original.index('            if not cached:\n')
    last = original.index('            with zipfile.ZipFile(archive)', first)
    worker = original[:first] + '            if not cached:\n                raise RuntimeError("Verified cache required; downloads forbidden")\n' + original[last:]
    first = worker.index('            offset = ptx.index(".entry "')
    last = worker.index('        finally:\n            nv("nvrtcDestroyProgram"', first)
    worker = worker[:first]+worker[last:]
    first = worker.index('            def l1_case(u8):')
    last = worker.index('        finally:\n            if module:', first)
    worker = worker[:first]+'''            result["stage"] = "kernel_execution"
            result.update(remote_cases(request,C,cu,upload,download,launch,free_all,scratch))
            result["status"] = "actual_cuda_executed_pending_offline_audit"
            result["stage"] = "complete"
'''+worker[last:]
    first = worker.index('    result["not_validated"] = ')
    last = worker.index('    (scratch / "result.json")', first)
    worker = worker[:first]+'''    result["not_validated"] = request["not_validated"]
    progress = scratch / "partial-observations.json"
    if progress.is_file() and "runs" not in result:
        result["partial_observations"] = json.loads(progress.read_text())
'''+worker[last:]
    assembled='import json,sys\nfrom pathlib import Path\n'+(ROOT/'normal_consistency_remote.py').read_text()+'\n'+worker+'''
request_path=Path(sys.argv[1])
request=json.loads(request_path.read_text())
print(json.dumps(remote_worker(request,request_path.parent),allow_nan=False))
'''
    compile(assembled, 'authored-worker.py', 'exec')
    return assembled, dict(reviewed_snapshot_sha256=sha(reviewed.read_bytes()), original_function_sha256=sha(original.encode()),
        worker_sha256=sha(assembled.encode()), remote_control_sha256=sha((ROOT/'normal_consistency_remote.py').read_bytes()),
        changes=['Cache misses refuse; download body removed', 'Remove unrelated uint8 PTX assertion',
                 'Replace only workload dispatch with guarded DepthConsistency controls', 'Retain raw partial observations on failure'],
        authority='Compiler/driver/allocation/launch machinery retained from reviewed cached route; all dispatch, fixture initialization, authority labels and snapshotting authored.')


def bootstrap_source():
    return '''import hashlib,json,pathlib,shutil,subprocess,sys,tempfile
scratch=pathlib.Path(tempfile.gettempdir())/SCRATCH_NAME
scratch.mkdir(exist_ok=False)
cache=pathlib.Path(tempfile.gettempdir())/'lfs-cuda-runtime-oracle-12.8.93-02f40876803a'
result={};child_started=False;child_completed=False;child_timeout=False
try:
 for p in REQUEST['packages']:
  archive=cache/p['filename']
  if not archive.is_file() or archive.stat().st_size!=p['size'] or hashlib.sha256(archive.read_bytes()).hexdigest()!=p['sha256']:
   raise RuntimeError('Verified cached wheel missing or changed; no downloads permitted')
  shutil.copyfile(archive,scratch/p['filename'])
 (scratch/'worker.py').write_text(WORKER)
 (scratch/'request.json').write_text(json.dumps(REQUEST,sort_keys=True,separators=(',',':'),allow_nan=False)+'\\n')
 child_started=True
 proc=subprocess.run([sys.executable,'-B',str(scratch/'worker.py'),str(scratch/'request.json')],capture_output=True,text=True,timeout=90)
 child_completed=True
 (scratch/'worker.stdout').write_text(proc.stdout);(scratch/'worker.stderr').write_text(proc.stderr)
 if proc.returncode:
  result={'status':'remote_worker_failed','exit_code':proc.returncode,'stderr_tail':proc.stderr[-6000:],'stdout_tail':proc.stdout[-2000:]}
 else:result=json.loads(proc.stdout)
except subprocess.TimeoutExpired:
 child_timeout=True
 result={'status':'remote_worker_timeout','timeout_seconds':90}
except Exception as e:
 result={'status':'blocked_or_failed','error_type':type(e).__name__,'error':str(e)}
if 'runs' not in result and (scratch/'partial-observations.json').is_file():
 result['partial_observations']=json.loads((scratch/'partial-observations.json').read_text())
result['scratch']=str(scratch)
result['supervisor_child_started']=child_started
result['supervisor_child_completed']=child_completed
result['supervisor_child_timeout_killed']=child_timeout
(scratch/'supervisor-result.json').write_text(json.dumps(result,allow_nan=False))
print(json.dumps(result,allow_nan=False))
'''


def prepare():
    verify_sources();source=prepare_source();worker,scaffold=build_worker();inputs=fixture_inputs()
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder=ROOT/'prepared'/stamp;folder.mkdir(parents=True,exist_ok=False)
    request=dict(schema_version=1,pinned_ref=PIN,reference_kind='extracted_pinned_cuda_kernels_nvrtc',
        attempt_identity=dict(uuid=str(uuid.uuid4()),prepared_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),
        source=source,inputs=inputs,packages=json.loads((ROOT/'reviewed/cached-packages.json').read_text()),
        numeric_policy=POLICY,execution_admission=admission.POLICY,guards=GUARDS,canary=CANARY,tail_words=TAIL,
        array_fields=list(ARRAYS),metadata_fields=list(META),not_validated=EXCLUSIONS,
        bounds=dict(cases=256,pixels=4096,maximum_owned_device_bytes=1048576,repeats=2,
                    preflight_seconds=12,remote_process_seconds=90,capture_ssh_seconds=105,total_remote_seconds=117),
        original_source_wrapper_executed=False,
        owned_code_sha256={p:sha((ROOT/p).read_bytes()) for p in OWNED_CODE})
    for name,data in [('request.json',canonical(request)+b'\n'),('extracted.cu',source['text'].encode()),
                      ('source-provenance.json',canonical(source)+b'\n'),('numeric-policy.json',canonical(POLICY)+b'\n'),
                      ('execution-admission.json',canonical(admission.POLICY)+b'\n'),('authored-worker.py',worker.encode()),
                      ('authored-bootstrap.py',bootstrap_source().encode()),('scaffold-provenance.json',canonical(scaffold)+b'\n')]:
        (folder/name).write_bytes(data)
    for name in OWNED_CODE: (folder/name).write_bytes((ROOT/name).read_bytes())
    summary=dict(status='READY_FOR_CUDA_CAPTURE_NO_EXECUTION_YET',prepared=str(folder),
        request_sha256=sha((folder/'request.json').read_bytes()),source_sha256=source['sha256'],
        numeric_policy_sha256=sha(canonical(POLICY)),worker_sha256=sha(worker.encode()),
        admission_policy_sha256=sha(canonical(admission.POLICY)),cases=len(inputs),
        actual_kernel_cases_planned=sum(c['route']<2 and c['dtype']==0 and c['height']*c['width']>0 for c in inputs),
        launches_per_repeat=sum((2 if c['route']==1 else 4)*c['applications'] for c in inputs if c['route']<2 and c['height']*c['width']>0),
        designed_repeats=2,maximum_owned_device_bytes=1048576,preflight_seconds=12,worker_seconds=90,
        capture_ssh_seconds=105,total_remote_bound_seconds=117,downloads=False,
        grant_required=True,atomic_repeat_equality_required=False)
    (folder/'preparation-summary.json').write_bytes(canonical(summary)+b'\n');manifest(folder)
    print(json.dumps(summary,indent=2));return folder


def verify_prepared(folder):
    folder=folder.resolve()
    if not folder.is_relative_to(ROOT/'prepared'): raise ValueError('Prepared request must be under exclusive staging root')
    verify_manifest(folder);r=json.loads((folder/'request.json').read_text())
    if r['source']!=prepare_source() or r['numeric_policy']!=POLICY or r['execution_admission']!=admission.POLICY:
        raise ValueError('Source/numerical/admission policy drift')
    if r['inputs']!=fixture_inputs(): raise ValueError('Input workload drift')
    for name,digest in r['owned_code_sha256'].items():
        if sha((ROOT/name).read_bytes())!=digest: raise ValueError('Prepared controller/audit code drift: '+name)
    if build_worker()[0]!=(folder/'authored-worker.py').read_text(): raise ValueError('Worker drift')
    return r


def capture(prepared,expected_hash,authorized):
    if not authorized: raise ValueError('A new coordinator GPU-slot grant is required')
    request=verify_prepared(prepared)
    if sha((prepared/'request.json').read_bytes())!=expected_hash: raise ValueError('Explicit request identity mismatch')
    with (ROOT/'attempts'/(expected_hash+'.json')).open('x') as stream:
        json.dump(dict(prepared=str(prepared),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),stream)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder=ROOT/'evidence'/stamp;folder.mkdir(parents=True,exist_ok=False)
    payload='WORKER='+ascii((prepared/'authored-worker.py').read_text())+'\nREQUEST='+ascii(request)+'\nSCRATCH_NAME='+ascii('lfs-cuda-normal-consistency-'+stamp)+'\n'+(prepared/'authored-bootstrap.py').read_text()
    for name,data in [('request.json',(prepared/'request.json').read_bytes()),('transport.py',payload.encode()),
                      ('controller-at-capture.py',Path(__file__).read_bytes()),('admission-at-capture.py',Path(admission.__file__).read_bytes())]:
        (folder/name).write_bytes(data)
    result=dict(status='not_run',request_sha256=expected_hash,prepared=str(prepared),pinned_ref=PIN,
        source_sha256=request['source']['sha256'],controller_sha256=sha(Path(__file__).read_bytes()),
        transport_sha256=sha(payload.encode()),admission_code_sha256=sha(Path(admission.__file__).read_bytes()),
        gpu_slot_authorized=True,execution_admission=admission.POLICY)
    child_state='No worker started';released=True
    try:
        print('FRESH PREFLIGHT: exact RTX2080 capacity plus verified System32 UI identities; no retry.',flush=True)
        p=subprocess.run(['ssh',*SSH_OPTIONS,'scanstation2','python -c "import sys;exec(sys.stdin.read())"'],
            input=Path(admission.__file__).read_text(),capture_output=True,text=True,timeout=12)
        (folder/'preflight-response.txt').write_text(p.stdout)
        if p.returncode: raise RuntimeError('Preflight SSH failure; stderr discarded, no retry')
        preflight=json.loads(p.stdout);result['preflight']=preflight
        (folder/'preflight.json').write_bytes(canonical(preflight)+b'\n')
        if preflight.get('policy')!=admission.POLICY: raise ValueError('Remote policy mismatch')
        allowed,reasons=admission.decision(preflight)
        if (allowed,reasons)!=(preflight.get('idle_enough'),preflight.get('refusal_reasons')): raise ValueError('Remote identity decision mismatch')
        if not allowed: result['status']='blocked_identity_or_capacity_no_retry'
        else:
            print('CAPTURE IN PROGRESS: one isolated cache-only NVRTC child; two designed workloads; atomic differences retained.',flush=True)
            child_state='Capture child completion not yet proven';released=False
            p=subprocess.run(['ssh',*SSH_OPTIONS,'scanstation2','python -c "import sys;exec(sys.stdin.read())"'],
                input=payload,capture_output=True,text=True,timeout=105)
            if p.returncode:
                result.update(status='capture_ssh_failed_no_retry',ssh_exit_code=p.returncode)
            else:
                (folder/'remote-response.json').write_text(p.stdout)
                if len(p.stdout.encode())>32000000: raise ValueError('Remote response exceeds bound; retained without retry')
                result.update(json.loads(p.stdout))
                if result.get('supervisor_child_completed'):
                    child_state='Supervisor completed and waited for isolated child; no live capture child';released=True
                elif result.get('supervisor_child_timeout_killed'):
                    child_state='Supervisor timed out and reaped its isolated child; no live capture child';released=True
                elif result.get('supervisor_child_started') is False:
                    child_state='Supervisor reports no child started';released=True
    except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired) as exc:
        result.update(status='blocked_or_failed_no_retry',error_type=type(exc).__name__,error=str(exc)[:2000])
    slot=dict(device_phase_finished_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              slot_released=released,child_state=child_state,retry_planned=False,cuda_runs_returned=len(result.get('runs',[])))
    result['slot_status']=slot;(folder/'gpu-slot-release.json').write_bytes(canonical(slot)+b'\n')
    print('GPU SLOT STATUS: '+json.dumps(slot),flush=True)
    # First persist all remote evidence. CPU audits occur after slot release.
    (folder/'raw-remote-result.json').write_bytes(canonical(result)+b'\n')
    from normal_consistency_audit import finalize
    try: summary=finalize(folder,request,result)
    except Exception as exc:
        summary=dict(status='offline_audit_failed_raw_retained',error_type=type(exc).__name__,error=str(exc),cuda_executed=bool(result.get('runs')))
        (folder/'audit-failure.json').write_bytes(canonical(summary)+b'\n');manifest(folder)
    print(json.dumps(dict(evidence=str(folder),**summary),indent=2))
    return 0 if summary.get('structural_passed') else 2


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('prepare');cap=sub.add_parser('capture');cap.add_argument('--prepared',type=Path,required=True)
    cap.add_argument('--request-sha256',required=True);cap.add_argument('--gpu-slot-authorized',action='store_true')
    args=parser.parse_args()
    if args.command=='prepare': prepare();return 0
    return capture(args.prepared,args.request_sha256,args.gpu_slot_authorized)

if __name__=='__main__': sys.exit(main())
