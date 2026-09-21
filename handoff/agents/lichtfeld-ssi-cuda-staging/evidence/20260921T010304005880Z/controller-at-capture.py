#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""One newly authorized SSI capture with exact Windows UI image admission.

Original prepared requests, journals, evidence and oracle source stay immutable.
Only admission and the fresh request identity differ; no numerical-policy change.
"""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys
import uuid
sys.dont_write_bytecode=True
import cuda_ssi_depth_reference as original
import ssi_cuda_admission_v2 as admission

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'prepared/20260921T004708793118Z'
PARENT_HASH='271605e669708c01f18bc68d81d043f5e0b5c85aa88195278067f7b00082e5b0'
REVISION=ROOT/'revisions/20260921T005831801537Z'
sha=original.sha
canonical=original.canonical


def assert_preserved():
    rows=(REVISION/'previous-delivery-manifest.txt').read_text().splitlines()
    for line in rows:
        digest,name=line.split('  ',1)
        if sha((ROOT/name).read_bytes())!=digest:raise ValueError('Original delivery artifact changed: '+name)
    return len(rows)


def prepare():
    assert_preserved();base=original.verify_prepared(BASE)
    if sha((BASE/'request.json').read_bytes())!=PARENT_HASH:raise ValueError('Original request identity changed')
    if original.prepare_source()!=base['source'] or original.POLICY!=base['numeric_policy']:
        raise ValueError('CUDA source or numerical policy drift')
    worker,scaffold=original.build_worker()
    if worker!=(BASE/'authored-worker.py').read_text():raise ValueError('CUDA worker arithmetic/control changed')
    if original.fixture_inputs()!=base['inputs']:raise ValueError('Workload changed')
    now=datetime.datetime.now(datetime.timezone.utc);stamp=now.strftime('%Y%m%dT%H%M%S%fZ')
    request=json.loads(json.dumps(base))
    request['attempt_identity']={'uuid':str(uuid.uuid4()),'prepared_at_utc':now.isoformat(),'parent_request_sha256':PARENT_HASH,
        'reason':admission.POLICY['reason'],'coordinator_grant':'New bounded assignment explicitly authorizes one fresh admission/capture and deterministic repeat'}
    request['execution_admission']=admission.POLICY
    folder=ROOT/'prepared'/stamp;folder.mkdir(parents=True,exist_ok=False)
    files={'request.json':canonical(request)+b'\n','source-provenance.json':canonical(request['source'])+b'\n',
       'extracted.cu':request['source']['text'].encode(),'authored-worker.py':worker.encode(),
       'authored-bootstrap.py':(BASE/'authored-bootstrap.py').read_bytes(),'numeric-policy.json':canonical(request['numeric_policy'])+b'\n',
       'execution-admission.json':canonical(admission.POLICY)+b'\n','admission-at-prepare.py':Path(admission.__file__).read_bytes(),
       'controller-at-prepare.py':Path(__file__).read_bytes(),'original-controller-snapshot.py':Path(original.__file__).read_bytes(),
       'scaffold-provenance.json':canonical(scaffold)+b'\n','mac_ssi_depth_cuda_fixture.hpp':(ROOT/'mac_ssi_depth_cuda_fixture.hpp').read_bytes()}
    for name,data in files.items():(folder/name).write_bytes(data)
    summary={'status':'READY_NEW_UI_IDENTITY_ADMISSION_NO_EXECUTION_YET','prepared':str(folder),
       'request_sha256':sha(files['request.json']),'source_sha256':request['source']['sha256'],
       'numeric_policy_sha256':sha(canonical(request['numeric_policy'])),'admission_policy_sha256':sha(canonical(admission.POLICY)),
       'admission_revision':admission.POLICY['revision'],'admission_code_sha256':sha(files['admission-at-prepare.py']),
       'worker_sha256':sha(worker.encode()),'cases':len(request['inputs']),'launches_per_repeat':730,'repeats':2,
       'owned_device_payload_bound_bytes':160000,'preflight_seconds':12,'worker_seconds':90,'capture_ssh_seconds':105,
       'downloads':False,'source_changed':False,'numeric_policy_changed':False,'original_delivery_preserved_files':57}
    (folder/'preparation-summary.json').write_bytes(canonical(summary)+b'\n');original.manifest(folder)
    print(json.dumps(summary,indent=2));return folder


def capture(prepared,expected_hash,authorized):
    if not authorized:raise ValueError('A new coordinator GPU-slot grant is required')
    assert_preserved();prepared=original.within(prepared);request=original.verify_prepared(prepared)
    if sha((prepared/'request.json').read_bytes())!=expected_hash:raise ValueError('Explicit prepared request hash mismatch')
    if request.get('execution_admission')!=admission.POLICY:raise ValueError('Execution-admission policy mismatch')
    if request.get('attempt_identity',{}).get('parent_request_sha256')!=PARENT_HASH:raise ValueError('Missing new request identity')
    if (prepared/'controller-at-prepare.py').read_bytes()!=Path(__file__).read_bytes():raise ValueError('Controller changed after preparation')
    if (prepared/'admission-at-prepare.py').read_bytes()!=Path(admission.__file__).read_bytes():raise ValueError('Admission code changed after preparation')
    if (prepared/'original-controller-snapshot.py').read_bytes()!=Path(original.__file__).read_bytes():raise ValueError('Original controller changed')
    if request['numeric_policy']!=original.POLICY or request['source']!=original.prepare_source():raise ValueError('Numeric/source drift')
    # Single preflight/single capture per NEW identity, without deleting old locks.
    with (ROOT/'attempts'/(expected_hash+'.json')).open('x') as f:
        json.dump({'prepared':str(prepared),'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   'admission_revision':admission.POLICY['revision'],'parent_request_sha256':PARENT_HASH},f)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder=ROOT/'evidence'/stamp;folder.mkdir(parents=True,exist_ok=False)
    worker=(prepared/'authored-worker.py').read_text();bootstrap=(prepared/'authored-bootstrap.py').read_text()
    payload='WORKER='+ascii(worker)+'\nREQUEST='+ascii(request)+'\nSCRATCH_NAME='+ascii('lfs-cuda-ssi-depth-'+stamp)+'\n'+bootstrap
    admission_source=(prepared/'admission-at-prepare.py').read_text()
    for name,data in [('request.json',(prepared/'request.json').read_bytes()),('controller-at-capture.py',Path(__file__).read_bytes()),
       ('admission-at-capture.py',admission_source.encode()),('transport.py',payload.encode())]:(folder/name).write_bytes(data)
    result={'status':'not_run','pinned_ref':original.PIN,'request_sha256':expected_hash,'parent_request_sha256':PARENT_HASH,
       'source_sha256':request['source']['sha256'],'transport_sha256':sha(payload.encode()),'prepared':str(prepared),
       'controller_sha256':sha(Path(__file__).read_bytes()),'admission_code_sha256':sha(admission_source.encode()),
       'execution_admission':admission.POLICY,'gpu_slot_authorized':True}
    child_state='No capture worker started'
    try:
        print('FRESH PREFLIGHT: exact RTX2080 limits and live full executable identity verification.',flush=True)
        p=subprocess.run(['ssh',*original.SSH_OPTIONS,'scanstation2','python -c "import sys;exec(sys.stdin.read())"'],
                         input=admission_source,text=True,capture_output=True,timeout=12)
        if p.returncode:raise RuntimeError('Preflight SSH failed; stderr discarded; no retry')
        (folder/'preflight-response.json').write_text(p.stdout)
        preflight=json.loads(p.stdout)
        if preflight.get('policy')!=request['execution_admission']:raise ValueError('Remote admission policy mismatch')
        allowed,reasons=admission.decision(preflight)
        if allowed!=preflight.get('idle_enough') or reasons!=preflight.get('refusal_reasons'):raise ValueError('Remote admission result mismatch')
        result['preflight']=preflight;(folder/'preflight.json').write_bytes(canonical(preflight)+b'\n')
        if not allowed:result['status']='blocked_v2_admission_no_retry'
        else:
            print('CAPTURE IN PROGRESS: verified exact System32 UI identities admitted; one cached NVRTC worker, two repeats, 90-second bound.',flush=True)
            p=subprocess.run(['ssh',*original.SSH_OPTIONS,'scanstation2','python -c "import sys;exec(sys.stdin.read())"'],
                             input=payload,text=True,capture_output=True,timeout=105)
            if p.returncode:
                result.update(status='capture_ssh_failed_no_retry',ssh_exit_code=p.returncode)
                child_state='SSH failed; remote child completion unknown, no blind retry'
            else:
                if len(p.stdout.encode())>32000000:raise ValueError('Result transport bound; preserve remote scratch, no retry')
                (folder/'remote-response.json').write_text(p.stdout);result.update(json.loads(p.stdout))
                child_state=('Isolated supervisor completed and waited for child; no live capture child' if result.get('supervisor_child_completed') else
                             'Supervisor killed/waited for its timed-out child; no live capture child' if result.get('supervisor_child_timeout_killed') else
                             'Supervisor response lacks child completion proof')
    except (OSError,RuntimeError,ValueError,subprocess.TimeoutExpired) as exc:
        result.update(status='blocked_or_failed_no_retry',error_type=type(exc).__name__,error=str(exc)[:2000])
        if isinstance(exc,subprocess.TimeoutExpired) and exc.timeout==105:
            child_state='Capture SSH timed out; remote child completion unknown; supervisor has 90-second child timeout'
    # Publish device-slot state BEFORE local numerical audit/fixture packaging.
    slot={'device_phase_finished_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'child_state':child_state,'retry_planned':False,'cuda_runs_returned':len(result.get('runs',[])),
          'slot_released':child_state in ('No capture worker started','Isolated supervisor completed and waited for child; no live capture child','Supervisor killed/waited for its timed-out child; no live capture child')}
    (folder/'gpu-slot-release.json').write_bytes(canonical(slot)+b'\n')
    print('GPU SLOT STATUS: '+json.dumps(slot),flush=True)
    result['slot_status']=slot
    try:summary=original.finalize_capture(folder,request,result)
    except Exception as exc:
        summary={'status':'offline_audit_failed_raw_retained','error_type':type(exc).__name__,'error':str(exc),'cuda_executed':bool(result.get('runs'))}
        (folder/'audit-failure.json').write_bytes(canonical(summary)+b'\n');original.manifest(folder)
    assert_preserved()
    print(json.dumps({'evidence':str(folder),**summary},indent=2))
    return 0 if summary.get('structural_passed') and summary.get('repeat_equal') else 2


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('prepare');cap=sub.add_parser('capture');cap.add_argument('--prepared',type=Path,required=True)
    cap.add_argument('--request-sha256',required=True);cap.add_argument('--gpu-slot-authorized',action='store_true')
    args=parser.parse_args()
    if args.command=='prepare':prepare();return 0
    return capture(args.prepared,args.request_sha256,args.gpu_slot_authorized)

if __name__=='__main__':sys.exit(main())
