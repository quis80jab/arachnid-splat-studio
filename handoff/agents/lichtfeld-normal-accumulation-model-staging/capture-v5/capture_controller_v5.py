#!/usr/bin/env python3
"""v5 chunked complete-term capture controller: identical transport, admission and bounds to v4; the workload design is read per chunk. Default is offline."""
import argparse,datetime,hashlib,importlib.util,json,subprocess,sys
from pathlib import Path
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent;V4=Path('/Users/ben/work/lichtfeld-normal-consistency-rounding-staging/cuda-contributions-v4')
SSH_OPTIONS=['-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=5','-o','ConnectionAttempts=1','-o','UpdateHostKeys=no','-o','ControlMaster=no','-o','ControlPath=none','-o','ForwardAgent=no','-o','ClearAllForwardings=yes','-o','PermitLocalCommand=no']
BOUNDS=dict(cases=256,pixels=4096,maximum_owned_device_bytes=1048576,repeats=2,preflight_seconds=12,remote_process_seconds=90,capture_ssh_seconds=105,total_remote_seconds=117)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def write(p,v):p.write_bytes(canonical(v)+b'\n')
def scope(p):
    p=Path(p).resolve()
    if not p.is_relative_to(H)or p==H:raise ValueError('Prepared child must be scoped')
    return p

def admit(prepared,expected):
    prepared=scope(prepared);r=read(prepared/'request.json')
    if sha(prepared/'request.json')!=expected:raise ValueError('Exact request SHA mismatch')
    for name,h in read(prepared/'manifest.json')['files'].items():
        if sha(prepared/name)!=h:raise ValueError('Prepared file drift: '+name)
    for name,h in r['local_admission_sha256'].items():
        if sha(name)!=h:raise ValueError('Local closure drift: '+name)
    if r['pinned_ref']!='02f40876803a2cfb78c9602be2dc05a4e433280f'or r['bounds']!=BOUNDS:raise ValueError('Pin/limit drift')
    design=read(H/'offline-v5'/prepared.name/'workload-design.json')
    if r['inputs']!=design['inputs']or r['source']['sha256']!=design['source_sha256']or len(r['inputs'])!=design['cases'] or r['planned_launches_per_repeat']!=design['planned_launches_per_repeat']:raise ValueError('Workload/source drift')
    spec=importlib.util.spec_from_file_location('prepared_windows_identity',prepared/'windows_ui_admission.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    if r['execution_admission']!=module.POLICY:raise ValueError('UI identity policy drift')
    return r,module

def capture(prepared,expected,authorized):
    if not authorized:raise ValueError('Fresh exact-hash coordinator grant required before ANY remote operation')
    prepared=scope(prepared);out=prepared/'attempt';out.mkdir(exist_ok=False)
    write(out/'claim.json',dict(request_sha256=expected,started_at=now(),no_retry=True))
    result=dict(status='not_started',request_sha256=expected);released=True;child_state='No remote child started'
    try:
        r,admission=admit(prepared,expected)
        stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        payload='WORKER='+ascii((prepared/'authored-worker.py').read_text())+'\nREQUEST='+ascii(r)+'\nSCRATCH_NAME='+ascii('lfs-cuda-contributions-'+stamp)+'\n'+(prepared/'authored-bootstrap.py').read_text()
        (out/'transport.py').write_text(payload);write(out/'request.json',r)
        command=['ssh',*SSH_OPTIONS,'scanstation2','python -c "import sys;exec(sys.stdin.read())"']
        print('FRESH exact-identity RTX2080 preflight; no retry.',flush=True)
        pre=subprocess.run(command,input=(prepared/'windows_ui_admission.py').read_text(),capture_output=True,text=True,timeout=12)
        (out/'preflight-response.txt').write_text(pre.stdout)
        if pre.returncode:raise RuntimeError('Preflight SSH failed; no retry')
        pf=json.loads(pre.stdout);write(out/'preflight.json',pf)
        if pf.get('policy')!=admission.POLICY:raise ValueError('Remote policy differs')
        allowed,reasons=admission.decision(pf)
        if (allowed,reasons)!=(pf.get('idle_enough'),pf.get('refusal_reasons')):raise ValueError('Remote admission decision differs')
        if not allowed:result.update(status='blocked_identity_or_capacity_no_retry',preflight=pf)
        else:
            released=False;child_state='Remote child completion not proven'
            print('CAPTURE IN PROGRESS: one cache-only CUDA contribution attempt, two repeats.',flush=True)
            remote=subprocess.run(command,input=payload,capture_output=True,text=True,timeout=105)
            (out/'remote-response.txt').write_text(remote.stdout)
            if remote.returncode:raise RuntimeError('Capture SSH failed; remote child state unproven, no retry')
            if len(remote.stdout.encode())>32000000:raise ValueError('Remote response over32MB; retained, no retry')
            result.update(json.loads(remote.stdout))
            if result.get('supervisor_child_completed'):
                released=True;child_state='Remote supervisor completed and reaped owned worker'
            elif result.get('supervisor_child_timeout_killed'):
                released=True;child_state='Remote supervisor timed out, killed and reaped owned worker'
            elif result.get('supervisor_child_started')is False:
                released=True;child_state='Supervisor confirms no worker started'
    except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired)as error:
        result.update(status='blocked_or_failed_no_retry',error_type=type(error).__name__,error=str(error)[:2000])
    finally:
        release=dict(device_phase_finished_at_utc=now(),slot_released=released,child_state=child_state,retry_planned=False,
            cuda_runs_returned=len(result.get('runs',[])),local_ssh_subprocess_reaped=True)
        write(out/'gpu-slot-release.json',release)
        print('GPU SLOT STATUS: '+json.dumps(release),flush=True)
        write(out/'raw-remote-result.json',result)
    # Packaging is offline and occurs after the release/status marker.
    sys.path.insert(0,str(V4));from audit_capture_v2 import audit
    summary=audit(prepared,out);print(json.dumps(summary,indent=2))
    return 0 if summary.get('structural_passed')else 2

def main():
    a=argparse.ArgumentParser();a.add_argument('--prepared',type=Path,required=True);a.add_argument('--request-sha256',required=True)
    a.add_argument('--capture',action='store_true');a.add_argument('--gpu-slot-authorized',action='store_true');x=a.parse_args()
    if x.capture:return capture(x.prepared,x.request_sha256,x.gpu_slot_authorized)
    if x.gpu_slot_authorized:a.error('Grant flag only valid with --capture')
    r,_=admit(x.prepared,x.request_sha256);print('PASS OFFLINE admission;',len(r['local_admission_sha256']),'hashes; no remote/device work');return 0
if __name__=='__main__':sys.exit(main())
