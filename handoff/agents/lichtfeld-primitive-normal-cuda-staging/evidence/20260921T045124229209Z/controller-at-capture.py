#!/usr/bin/env python3
"""One cache-only pinned per-primitive normal capture, with a separate offline prepare.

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
from primitive_normal_common import *
from primitive_normal_source import prepare_source
from primitive_normal_protocol import *
from primitive_normal_process import bounded_run
from primitive_normal_cases import inputs as fixture_inputs
import windows_ui_admission as admission

EXCLUSIONS = [
    'Full source preprocessing/covariance/tile visibility, compositor, image losses, original host wrappers and fused Adam are not executed.',
    'Final touched-tile counts and other rotation-matrix adjoints are authored seam inputs, not claimed renderer-produced data.',
    'Source scalar device excerpts are unchanged; native transactional refusal and additive accumulation are separate API semantics.',
    'Mac GPU execution/comparison, native CUDA application and full trainer/strategy/checkpoint parity remain false.',
    'No deliberately invalid device pointers, alias/OOB faults, or component repair/download/install is performed.',
]
OWNED_CODE = ['cuda_primitive_normal_reference.py','primitive_normal_common.py','primitive_normal_source.py',
    'primitive_normal_cases.py','primitive_normal_remote.py','primitive_normal_audit.py',
    'windows_ui_admission.py','mac_primitive_normal_cuda_fixture.hpp','mac_primitive_normal_cuda_test.cpp',
    'primitive_normal_protocol.py','primitive_normal_process.py','primitive_normal_sha256.hpp','primitive_normal_compare.hpp',
    'primitive_normal_fixture_test.cpp','test_primitive_normal_oracle.py','verify_offline.py',
    'primitive_normal_windows_file.py','test_primitive_normal_file_identity.py']


def build_worker():
    verify_sources()
    reviewed = ROOT/'reviewed/cuda_runtime_oracle.py'
    original = function_source(reviewed.read_text(encoding='utf-8'), 'remote_worker')
    first = original.index('            if not cached:\n')
    last = original.index('            with zipfile.ZipFile(archive)', first)
    worker = original[:first] + '            if not cached:\n                raise RuntimeError("Verified cache required; downloads forbidden")\n' + original[last:]
    worker = worker.replace('    import urllib.request\n', '')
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
        result["partial_observations"] = json.loads(progress.read_text(encoding='utf-8'))
'''+worker[last:]
    writer='(scratch / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\\n")'
    if worker.count(writer)!=1:raise ValueError('Reviewed worker artifact writer drift')
    worker=worker.replace(writer,'(scratch / "result.json").write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\\n").encode("utf-8"))')
    host_entry='"python_executable": sys.executable, "os": platform.platform()'
    if worker.count(host_entry)!=1:raise ValueError('Reviewed worker host metadata drift')
    worker=worker.replace(host_entry,'"python_executable": sys.executable, "python_utf8_mode": sys.flags.utf8_mode, "stdin_encoding": sys.stdin.encoding, "stdout_encoding": sys.stdout.encoding, "os": platform.platform()')
    common=(ROOT/'primitive_normal_common.py').read_text(encoding='utf-8').replace('from primitive_normal_windows_file import read_windows_regular','')
    windows_file=(ROOT/'primitive_normal_windows_file.py').read_text(encoding='utf-8')
    protocol=(ROOT/'primitive_normal_protocol.py').read_text(encoding='utf-8').replace('from primitive_normal_common import *','')
    expected=dict(expected_inputs=fixture_inputs(),expected_source=prepare_source(),
        expected_packages=json.loads((ROOT/'reviewed/cached-packages.json').read_text(encoding='utf-8')),
        expected_admission=admission.POLICY,expected_exclusions=EXCLUSIONS,owned_names=OWNED_CODE)
    assembled=windows_file+'\n'+common+'\n'+protocol+'\n'+(ROOT/'primitive_normal_remote.py').read_text(encoding='utf-8')+'\n'+worker+\
        '\nEXPECTED='+repr(expected)+\
        '\nimport sys\nrequest_path=Path(sys.argv[1])\nrequest=strict_json(read_regular(request_path))\nvalidate_request(request,**EXPECTED)\nprint(json.dumps(remote_worker(request,request_path.parent),allow_nan=False))\n'
    compile(assembled, 'authored-worker.py', 'exec')
    return assembled, dict(reviewed_snapshot_sha256=sha(reviewed.read_bytes()), original_function_sha256=sha(original.encode()),
        worker_sha256=sha(assembled.encode()), remote_control_sha256=sha((ROOT/'primitive_normal_remote.py').read_bytes()),
        changes=['Cache misses refuse; download body removed', 'Remove unrelated uint8 PTX assertion',
                 'Replace only workload dispatch with guarded per-primitive normal controls', 'Retain raw partial observations on failure', 'Explicit UTF-8 artifact bytes/readers and Python UTF-8 startup evidence', 'Windows same-API descriptor/path proof with read-only share locks and final handle paths'],
        authority='Compiler/driver/allocation/launch machinery retained from reviewed cached route; all dispatch, fixture initialization, authority labels and snapshotting authored.')


def bootstrap_source():
    return (ROOT/'primitive_normal_process.py').read_text(encoding='utf-8')+'''\nimport hashlib,json,pathlib,shutil,subprocess,sys,tempfile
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
 (scratch/'worker.py').write_bytes(WORKER.encode('utf-8'))
 (scratch/'request.json').write_bytes((json.dumps(REQUEST,sort_keys=True,separators=(',',':'),allow_nan=False)+'\\n').encode('utf-8'))
 child_started=True
 proc=bounded_run([sys.executable,'-E','-X','utf8','-B',str(scratch/'worker.py'),str(scratch/'request.json')],timeout=90)
 child_completed=proc['child_reaped'];child_timeout=proc['failure']=='timeout'
 (scratch/'worker.stdout').write_bytes(proc['stdout']);(scratch/'worker.stderr').write_bytes(proc['stderr'])
 if proc['failure'] or proc['returncode']:
  result={'status':'remote_worker_failed','exit_code':proc['returncode'],'transport_failure':proc['failure'],'stderr_tail':proc['stderr'][-6000:].decode(errors='replace')}
 else:result=json.loads(proc['stdout'])
except subprocess.TimeoutExpired:
 child_timeout=True
 result={'status':'remote_worker_timeout','timeout_seconds':90}
except Exception as e:
 result={'status':'blocked_or_failed','error_type':type(e).__name__,'error':str(e)}
if 'runs' not in result and (scratch/'partial-observations.json').is_file():
 result['partial_observations']=json.loads((scratch/'partial-observations.json').read_text(encoding='utf-8'))
result['scratch']=str(scratch)
result['supervisor_child_started']=child_started
result['supervisor_child_completed']=child_completed
result['supervisor_child_timeout_killed']=child_timeout
(scratch/'supervisor-result.json').write_bytes(json.dumps(result,allow_nan=False).encode('utf-8'))
print(json.dumps(result,allow_nan=False))
'''


def prepare():
    verify_sources();source=prepare_source();worker,scaffold=build_worker();inputs=fixture_inputs()
    qualification=strict_json(read_regular(ROOT/'verification/offline-verification.json'))
    if qualification.get('passed') is not True or qualification.get('code_sha256')!={p:sha(read_regular(ROOT/p)) for p in OWNED_CODE} or qualification.get('source_sha256')!=source['sha256']:
        raise ValueError('Current offline qualification required before sealing request')
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder=ROOT/'prepared'/stamp;folder.mkdir(parents=True,exist_ok=False)
    request=dict(schema_version=1,pinned_ref=PIN,reference_kind='extracted_pinned_cuda_kernels_nvrtc',
        attempt_identity=dict(uuid=str(uuid.uuid4()),prepared_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),
        source=source,inputs=inputs,packages=json.loads((ROOT/'reviewed/cached-packages.json').read_text(encoding='utf-8')),
        numeric_policy=POLICY,execution_admission=admission.POLICY,guards=GUARDS,canary=CANARY,
        array_fields=list(ARRAYS),input_fields=list(INPUTS),output_fields=list(OUTPUTS),metadata_fields=list(META),not_validated=EXCLUSIONS,
        bounds=BOUNDS,
        original_source_wrapper_executed=False,
        owned_code_sha256={p:sha((ROOT/p).read_bytes()) for p in OWNED_CODE})
    validate_request(request,inputs,source,request['packages'],admission.POLICY,EXCLUSIONS,OWNED_CODE)
    for name,data in [('request.json',canonical(request)+b'\n'),('extracted.cu',source['text'].encode()),
                      ('source-provenance.json',canonical(source)+b'\n'),('numeric-policy.json',canonical(POLICY)+b'\n'),
                      ('offline-verification.json',canonical(qualification)+b'\n'),('execution-admission.json',canonical(admission.POLICY)+b'\n'),('authored-worker.py',worker.encode()),
                      ('authored-bootstrap.py',bootstrap_source().encode()),('scaffold-provenance.json',canonical(scaffold)+b'\n')]:
        (folder/name).write_bytes(data)
    for name in OWNED_CODE: (folder/name).write_bytes((ROOT/name).read_bytes())
    summary=dict(status='READY_FOR_CUDA_CAPTURE_NO_EXECUTION_YET',prepared=str(folder),
        request_sha256=sha((folder/'request.json').read_bytes()),source_sha256=source['sha256'],
        numeric_policy_sha256=sha(canonical(POLICY)),worker_sha256=sha(worker.encode()),
        admission_policy_sha256=sha(canonical(admission.POLICY)),cases=len(inputs),
        actual_kernel_cases_planned=len(inputs),
        launches_per_repeat=sum(1+2*c['applications'] for c in inputs),
        designed_repeats=2,maximum_owned_device_bytes=1048576,preflight_seconds=12,worker_seconds=90,
        capture_ssh_seconds=105,total_remote_bound_seconds=117,downloads=False,
        grant_required=True,repeat_equality_required=False)
    (folder/'preparation-summary.json').write_bytes(canonical(summary)+b'\n');manifest(folder)
    verify_prepared(folder)
    for p in folder.iterdir():p.chmod(0o444)
    folder.chmod(0o555)
    print(json.dumps(summary,indent=2));return folder


def verify_prepared(folder):
    original=folder
    for p in (original,*original.parents):
        if p.is_symlink():raise ValueError('Prepared symlink')
    folder=folder.resolve()
    if not folder.is_relative_to(ROOT/'prepared'): raise ValueError('Prepared request must be under exclusive staging root')
    verify_manifest(folder);r=strict_json(read_regular(folder/'request.json'))
    validate_request(r,fixture_inputs(),prepare_source(),strict_json(read_regular(ROOT/'reviewed/cached-packages.json')),admission.POLICY,EXCLUSIONS,OWNED_CODE)
    if r['source']!=prepare_source() or r['numeric_policy']!=POLICY or r['execution_admission']!=admission.POLICY:
        raise ValueError('Source/numerical/admission policy drift')
    if r['inputs']!=fixture_inputs(): raise ValueError('Input workload drift')
    for name,digest in r['owned_code_sha256'].items():
        if sha((ROOT/name).read_bytes())!=digest: raise ValueError('Prepared controller/audit code drift: '+name)
    if bootstrap_source()!=(folder/'authored-bootstrap.py').read_text(encoding='utf-8'):raise ValueError('Bootstrap drift')
    if build_worker()[0]!=(folder/'authored-worker.py').read_text(encoding='utf-8'): raise ValueError('Worker drift')
    return r


def capture(prepared,expected_hash,authorized):
    if not authorized: raise ValueError('A new coordinator GPU-slot grant is required')
    request=verify_prepared(prepared)
    if sha((prepared/'request.json').read_bytes())!=expected_hash: raise ValueError('Explicit request identity mismatch')
    with (ROOT/'attempts'/(expected_hash+'.json')).open('x') as stream:
        json.dump(dict(prepared=str(prepared),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),stream)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder=ROOT/'evidence'/stamp;folder.mkdir(parents=True,exist_ok=False)
    payload='WORKER='+ascii((prepared/'authored-worker.py').read_text(encoding='utf-8'))+'\nREQUEST='+ascii(request)+'\nSCRATCH_NAME='+ascii('lfs-cuda-primitive-normal-'+stamp)+'\n'+(prepared/'authored-bootstrap.py').read_text(encoding='utf-8')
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
        p=bounded_run(['ssh',*SSH_OPTIONS,'scanstation2','python -E -X utf8 -c "import sys;exec(sys.stdin.buffer.read().decode(\'utf-8\'))"'],
            input_data=Path(admission.__file__).read_bytes(),timeout=12,stdout_limit=1048576)
        (folder/'preflight-response.txt').write_bytes(p['stdout'])
        if p['failure'] or p['returncode']: raise RuntimeError('Preflight SSH failure; stderr discarded, no retry')
        preflight=strict_json(p['stdout'],BOUNDS['response_bytes']);result['preflight']=preflight
        (folder/'preflight.json').write_bytes(canonical(preflight)+b'\n')
        if preflight.get('policy')!=admission.POLICY: raise ValueError('Remote policy mismatch')
        allowed,reasons=admission.decision(preflight)
        if (allowed,reasons)!=(preflight.get('idle_enough'),preflight.get('refusal_reasons')): raise ValueError('Remote identity decision mismatch')
        if not allowed: result['status']='blocked_identity_or_capacity_no_retry'
        else:
            print('CAPTURE IN PROGRESS: one isolated cache-only NVRTC child; two designed workloads; all observed differences retained.',flush=True)
            child_state='Capture child completion not yet proven';released=False
            p=bounded_run(['ssh',*SSH_OPTIONS,'scanstation2','python -E -X utf8 -c "import sys;exec(sys.stdin.buffer.read().decode(\'utf-8\'))"'],
                input_data=payload.encode(),timeout=105)
            if p['failure'] or p['returncode']:
                result.update(status='capture_ssh_failed_no_retry',ssh_exit_code=p['returncode'],transport_failure=p['failure'])
            else:
                (folder/'remote-response.json').write_bytes(p['stdout'])
                if len(p['stdout'])>32000000: raise ValueError('Remote response exceeds bound; retained without retry')
                remote=strict_json(p['stdout'],BOUNDS['response_bytes'])
                protected=set(result)-{'status','pinned_ref'}
                if protected.intersection(remote):raise ValueError('Remote attempted to override local provenance')
                if remote.get('pinned_ref',PIN)!=PIN:raise ValueError('Remote pin mismatch')
                result.update(remote)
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
    from primitive_normal_audit import finalize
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
