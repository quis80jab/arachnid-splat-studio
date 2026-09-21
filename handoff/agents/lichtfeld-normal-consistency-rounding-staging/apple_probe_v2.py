#!/usr/bin/env python3
"""Prepare/check entirely offline. Execute requires a NEW coordinator grant.
No remote commands, process queries, central builds, repairs or retries.
Preparation links one isolated binary only; it never executes that binary.
"""
import argparse,datetime,hashlib,json,os,re,shlex,signal,subprocess,sys,time
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
BUILD=Path('/Users/ben/work/lichtfeld-local-build/training')
PARENT=Path('/Users/ben/dev/arachnid-lichtfeld')
CAPTURE=Path('/Users/ben/work/lichtfeld-normal-consistency-cuda-staging/evidence/20260921T014159930094Z')
BASELINE='653cf81764cdaf13985c754cb71576de3dde13ae132cfc0d83e303f5019135e1'
CASES=['small_depth_exact_seeded','cross_boundary_near','ordinary_w0_11x12']
LIMITS={'device_seconds':30,'logical_gpu_payload_bytes':1048576,'session_budget_bytes':33554432,'report_bytes':4194304,'log_bytes':262144,'dispatches':12,'attempts':1}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def scoped(path):
    p=Path(path).resolve()
    if not p.is_relative_to(ROOT) or p==ROOT:raise ValueError('new absolute staging child required')
    return p

def context():
    entry=next(x for x in json.loads((BUILD/'compile_commands.json').read_text()) if x['file'].endswith('/regularization.cpp'))
    argv=shlex.split(entry['command']);flags=[];i=1
    while i<len(argv):
        if argv[i]=='-o':i+=2;continue
        if argv[i] not in ('-c',entry['file']):flags.append(argv[i].replace('\\"','"'))
        i+=1
    ninja=(BUILD/'build.ninja').read_text();at=ninja.index('build lichtfeld_mac_normal_consistency_cuda_test:');block=ninja[at:ninja.index('\n\n',at)]
    libs=shlex.split(next(s.split(' = ',1)[1] for s in block.splitlines() if s.strip().startswith('LINK_LIBRARIES =')))
    libs=[str(BUILD/x) if not x.startswith(('/','-')) else x for x in libs]
    return argv[0],flags,libs

def prepare(out,expected_baseline=BASELINE):
    from audit_rounding_v2 import verify_inputs
    provenance=verify_inputs()
    if not re.fullmatch('[0-9a-f]{64}',expected_baseline) or expected_baseline not in (BUILD/'build_identity.hpp').read_text():raise ValueError('build drift; exact prepared baseline required for parent review')
    out=scoped(out);out.mkdir(parents=True,exist_ok=False)
    source=ROOT/'mac_normal_consistency_rounding_probe_v2.cpp';compiler,flags,libs=context()
    binary=out/'apple-rounding-probe';dep=out/'dependencies.d'
    command=[compiler,*flags,'-I'+str(ROOT),'-Wall','-Wextra','-Werror','-Wno-missing-field-initializers','-MD','-MF',str(dep),'--ld-path=/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/ld',str(source),*libs,'-o',str(binary)]
    # Compilation/link only. No invocation of a Vulkan-linked executable.
    link_inputs=[BUILD/'build_identity.hpp',BUILD/'compile_commands.json',BUILD/'build.ninja',source,*[Path(p) for p in libs if p.startswith('/')]]
    before={str(p):sha(p) for p in link_inputs}
    result=subprocess.run(command,cwd=ROOT,text=True,capture_output=True,timeout=45)
    if any(sha(p)!=h for p,h in before.items()):raise RuntimeError('link inputs changed during preparation; binary not admitted')
    (out/'link.log').write_text(result.stdout+result.stderr)
    if result.returncode:raise RuntimeError('Isolated offline link failed; see '+str(out/'link.log'))
    dependencies=shlex.split(dep.read_text().replace('\\\n',' ').split(':',1)[1])
    tracked={Path(p).resolve() for p in dependencies}
    tracked.update(Path(p).resolve() for p in libs if p.startswith('/'))
    tracked.update([Path(compiler).resolve(),Path('/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/ld'),Path(__file__).resolve(),source,ROOT/'normal_consistency_rounding_probe.slang',ROOT/'normal_consistency.slang',ROOT/'normal_depth_tangent.slangh',ROOT/'normal_loss_soft64.slangh',ROOT/'source-evidence/native/src/training/vulkan/shaders/normal_consistency.slang',ROOT/'source-evidence/native/src/training/vulkan/shaders/normal_loss_soft64.slangh',ROOT/'validation/rounding_probe_baseline.spv',ROOT/'validation/rounding_probe_candidate.spv',ROOT/'validation/offline-verification.json',ROOT/'mac_normal_consistency_cuda_fixture.hpp',BUILD/'build_identity.hpp',BUILD/'compile_commands.json',BUILD/'build.ninja',PARENT/'tests/mac_normal_consistency_test.cpp',PARENT/'tests/mac_normal_consistency_cuda_test.cpp',PARENT/'src/training/vulkan/runtime.cpp',PARENT/'src/training/vulkan/shaders/normal_consistency.slang',PARENT/'src/training/vulkan/shaders/normal_prior_depth.slang',binary])
    # Explicit shader and ICD paths remove environment-dependent discovery.
    renderer=BUILD/'src/rendering/rasterizer/vulkan/shader'
    tracked.update(renderer.rglob('*.spv'))
    icd=Path('/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json');info=json.loads(icd.read_text());icd_lib=Path(info['ICD']['library_path']);icd_lib=icd_lib if icd_lib.is_absolute() else (icd.parent/icd_lib).resolve()
    tracked.update([icd.resolve(),icd_lib.resolve()])
    for p in (CAPTURE/'fixtures-run-1.bin',CAPTURE/'fixtures-run-2.bin',CAPTURE/'manifest.json'):tracked.add(p)
    original_artifacts={Path(a['path']).name:a['sha256'] for a in json.loads((ROOT/'validation/offline-verification.json').read_text())['artifacts']}
    for name in ('baseline','candidate'):
        shader=ROOT/'validation'/('rounding_probe_'+name+'.spv')
        if sha(shader)!=original_artifacts[shader.name]:raise ValueError('probe shader no longer matches validated source delivery')
    raw=(CAPTURE/'fixtures-run-1.bin').read_bytes();h=14695981039346656037
    for b in raw:h=((h^b)*1099511628211)&((1<<64)-1)
    command=[str(binary),'--execute-gpu','--fixture',str(CAPTURE/'fixtures-run-1.bin'),'--fnv64',str(h),'--shader-dir',str(ROOT/'validation'),'--renderer-shader-dir',str(renderer),'--report','{REPORT}']
    request={'schema':'normal-consistency-apple-probe-request-v2','prepared_at':now(),'source_pin':'02f40876803a2cfb78c9602be2dc05a4e433280f','baseline':expected_baseline,'baseline_status':'observed, pending explicit parent runtime approval','cases':CASES,'limits':LIMITS,'command':command,'link_command_record':str(out/'link-command.json'),'environment':{'VK_DRIVER_FILES':str(icd),'VK_ICD_FILENAMES':str(icd)},'inputs':{str(p):sha(p) for p in sorted(tracked)},'aliases':{str(Path(p)):str(Path(p).resolve()) for p in [str(icd),*libs] if p.startswith('/')},'gpu_executed':False,'parent_owns_runtime_admission':True,'protected_studio_child':71659,'no_process_queries_or_mutations':True,'wrapper_authority':'Three cases, frozen CUDA inv_norm, trace stores, two shader variants and deterministic repeat are authored diagnostic control. Sampler/helper bytes are admitted by hash. This is not a full Foundation or trainer comparison.'}
    write(out/'link-command.json',{'command':result.args,'exit_code':result.returncode})
    write(out/'request.json',request);write(out/'preparation.json',{'gpu_executed':False,'remote_executed':False,'central_build_executed':False,'request_sha256':sha(out/'request.json'),'provenance':provenance})
    print('OFFLINE READY',out/'request.json','SHA256',sha(out/'request.json'))

def admit(path,expected):
    path=scoped(path)
    if sha(path)!=expected:raise ValueError('Request hash mismatch')
    request=json.loads(path.read_text())
    if request['schema']!='normal-consistency-apple-probe-request-v2' or not re.fullmatch('[0-9a-f]{64}',request['baseline']) or request['limits']!=LIMITS or request['cases']!=CASES:raise ValueError('Unreviewed probe contract')
    for name,target in request['aliases'].items():
        if str(Path(name).resolve())!=target:raise ValueError('Admission alias drift: '+name)
    for name,digest in request['inputs'].items():
        if sha(name)!=digest:raise ValueError('Admission hash drift: '+name)
    return request

def execute(path,expected):
    # Claim exactly one attempt BEFORE preflight; a refusal also consumes it.
    path=scoped(path);out=path.parent/'attempt';out.mkdir(exist_ok=False)
    journal={'started_at':now(),'request_sha256':expected,'gpu_started':False,'gpu_slot_released':False,'live_owned_child_processes':[],'no_retry':True}
    child=None
    try:
        request=admit(path,expected)
        report=out/'apple-probe.json';command=[str(report) if v=='{REPORT}' else v for v in request['command']]
        env=os.environ.copy()
        for key in list(env):
            if key.startswith(('VK_','MVK_','DYLD_','LFS_MAC_PREVIEW_')):env.pop(key)
        env.update(request['environment']);journal['command']=command;journal['environment_overrides']=request['environment']
        with (out/'device.log').open('wb') as log:
            child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
            journal['gpu_started']=True;journal['live_owned_child_processes']=[child.pid];write(out/'journal.json',journal)
            deadline=time.monotonic()+LIMITS['device_seconds']
            while child.poll() is None:
                if time.monotonic()>deadline:raise RuntimeError('device timeout')
                if (out/'device.log').stat().st_size>LIMITS['log_bytes'] or report.exists() and report.stat().st_size>LIMITS['report_bytes']:raise RuntimeError('bounded output exceeded')
                time.sleep(.025)
            journal['exit_code']=child.wait()
        if (out/'device.log').stat().st_size>LIMITS['log_bytes']:raise RuntimeError('bounded log output exceeded')
        if journal['exit_code']!=0:raise RuntimeError('device process failed; no retry')
        if not report.is_file() or report.stat().st_size>LIMITS['report_bytes']:raise RuntimeError('missing/oversized report')
        journal['report_sha256']=sha(report);journal['completed']=True
    except BaseException as e:
        journal['error']=str(e)
    finally:
        if child is not None:
            if child.poll() is None:os.killpg(child.pid,signal.SIGKILL)
            child.wait()
        journal['live_owned_child_processes']=[];journal['gpu_slot_released']=True;journal['finished_at']=now()
        write(out/'gpu-slot-release.json',journal)
        print('GPU SLOT RELEASED; no live owned child; no retry:',out,flush=True)
    if 'error'in journal:raise SystemExit(journal['error'])

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',type=Path);p.add_argument('--baseline',default=BASELINE);p.add_argument('--request',type=Path);p.add_argument('--request-sha256');p.add_argument('--execute-after-coordinator-grant',action='store_true');a=p.parse_args()
    if a.prepare:
        if a.request or a.request_sha256 or a.execute_after_coordinator_grant:p.error('prepare is offline and cannot execute')
        prepare(a.prepare,a.baseline);return
    if not a.request or not a.request_sha256:p.error('request and its reviewed SHA256 required')
    if a.execute_after_coordinator_grant:execute(a.request,a.request_sha256)
    else:request=admit(a.request,a.request_sha256);print('PASS hash admission; NO GPU executed;',len(request['inputs']),'inputs')
if __name__=='__main__':main()
