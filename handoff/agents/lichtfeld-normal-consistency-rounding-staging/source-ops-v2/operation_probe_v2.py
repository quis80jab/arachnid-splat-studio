#!/usr/bin/env python3
"""Prepare/link offline; a new sealed request needs a specific coordinator grant.

No remote operations, central build, process inventory, repairs or retries.
Two predeclared variants: reciprocal/gather control and reciprocal/CAS source
accumulation. Both run twice; numerical failures and nondeterminism are retained.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BUILD=Path('/Users/ben/work/lichtfeld-local-build/training')
PARENT=Path('/Users/ben/dev/arachnid-lichtfeld')
CAPTURE=Path('/Users/ben/work/lichtfeld-normal-consistency-cuda-staging/evidence/20260921T014159930094Z')
BASELINE='e19d9063848acccfb2aab6239b4afb3224911703a89df35bdd96c7c31f29f8a3'
PIN='02f40876803a2cfb78c9602be2dc05a4e433280f'
VARIANTS=('division_gather','division_atomic')
LIMITS=dict(attempts=1,variants=2,repeats_each=2,slot_seconds=60,device_seconds_total=30,
            session_budget_bytes=256*1024*1024,fixture_cases_each=119,pixels_per_case=1056,
            evaluate_calls_total_upper=468,compute_dispatches_total_upper=2340,
            report_bytes_each=16*1024*1024,log_bytes_total=256*1024)
FIXTURES=[('fixtures-run-1.bin','a9ad8da50eef6d0eeefb461e920115daf4247cf1e071f31ced8e29114a6bb669','17612836410702631837'),
          ('fixtures-run-2.bin','acdde4bd8c30b4fed3b5750370d24024c147d4a11234b9ff5ee4ea066d3fd301','6568609268283255781')]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def scoped(p):
    p=Path(p).resolve()
    if not p.is_relative_to(HERE) or p==HERE:raise ValueError('New local staging child required')
    return p
def command(out,variant):
    binary='parent-comparator' if variant=='division_gather' else 'atomic-comparator'
    return [str(out/binary),'--fixture',str(CAPTURE/FIXTURES[0][0]),'--sha256',FIXTURES[0][1],'--fnv64',FIXTURES[0][2],
            '--fixture2',str(CAPTURE/FIXTURES[1][0]),'--sha2562',FIXTURES[1][1],'--fnv642',FIXTURES[1][2],
            '--shader-dir',str(out/variant),'--report','{REPORT}']

def prepare(out):
    out=scoped(out)
    if BASELINE not in (BUILD/'build_identity.hpp').read_text():raise ValueError('New parent build identity required')
    sys.path.insert(0,str(ROOT))
    from audit_rounding_v2 import verify_inputs
    from apple_probe_v2 import context
    provenance=verify_inputs()
    for rel in ('src/training/vulkan/normal_consistency.cpp','src/training/vulkan/normal_consistency.hpp'):
        if sha(PARENT/rel)!=sha(ROOT/'source-evidence/native'/rel):raise ValueError('Foundation source changed')
    original=(PARENT/'src/training/vulkan/normal_consistency.cpp').read_text()
    changed=(HERE/'atomic-candidate-v2/normal_consistency.cpp').read_text()
    added='''        // Source atomic adds start from caller seeds, in PRIVATE device buffers.
        // Both transfers participate in the existing barrier/allocation ledger.
        copy(s,out.depth,depth);copy(s,out.alpha,alpha);
'''
    if changed.replace(added,'').replace('rd(out.depth),rd(out.alpha),rw(depth),rw(alpha),rw(status)','rd(out.depth),rd(out.alpha),wr(depth),wr(alpha),rw(status)')!=original or changed.count(added)!=1:raise ValueError('Unexpected Foundation change')
    out.mkdir(exist_ok=False)
    for variant,validation in [('division_gather','shader-validation-v1'),('division_atomic','atomic-validation-v1')]:
        dest=out/variant;dest.mkdir()
        manifest=json.loads((HERE/validation/'manifest.json').read_text())
        for row in manifest['shaders']:
            name='normal_consistency_'+row['stage']+'.spv';source=HERE/validation/name
            if sha(source)!=row['sha256']:raise ValueError('Validated shader hash drift')
            shutil.copyfile(source,dest/name)
    shutil.copy2(BUILD/'lichtfeld_mac_normal_consistency_cuda_test',out/'parent-comparator')
    compiler,flags,libs=context()
    binary=out/'atomic-comparator';dependency=out/'dependencies.d'
    comparator=PARENT/'tests/mac_normal_consistency_cuda_test.cpp'
    source=HERE/'atomic-candidate-v2/normal_consistency.cpp'
    # Source/comparator are byte-admitted; only this isolated executable is linked.
    cmd=[compiler,*flags,'-I'+str(PARENT/'src/training/vulkan'),'-Wall','-Wextra','-Werror','-Wno-missing-field-initializers',
         '-MD','-MF',str(dependency),'--ld-path=/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/ld',
         str(comparator),str(source),*libs,'-o',str(binary)]
    # Separate dependency files are emitted by clang for multi-source links;
    # admit the compiler's full header inventory from the reviewed prior capture
    # in addition to this new source and its explicit module/header identities.
    before={str(p):sha(p)for p in [source,comparator,BUILD/'build_identity.hpp',BUILD/'compile_commands.json',BUILD/'build.ninja',*[Path(p)for p in libs if p.startswith('/')]]}
    result=subprocess.run(cmd,cwd=HERE,text=True,capture_output=True,timeout=45)
    (out/'link.log').write_text(result.stdout+result.stderr);write(out/'link-command.json',dict(command=cmd,exit_code=result.returncode))
    if result.returncode:raise RuntimeError('Isolated atomic comparator link failed')
    if any(sha(Path(p))!=h for p,h in before.items()):raise ValueError('Link input changed during preparation')
    previous=json.loads((ROOT/'full-foundation-v1/prepared/request.json').read_text())
    tracked={Path(p)for p in previous['inputs'] if not Path(p).is_relative_to(ROOT)}
    dependencies=shlex.split(dependency.read_text().replace('\\\n',' ').split(':',1)[1])
    tracked.update(Path(p).resolve()for p in dependencies)
    tracked.update(Path(p).resolve()for p in libs if p.startswith('/'))
    tracked.update([Path(compiler).resolve(),Path(__file__),source,comparator,
                    ROOT/'full-foundation-v1/acceptance-policy.json',ROOT/'full-foundation-v1/results-v1/summary.json',
                    ROOT/'full-foundation-v1/prepared/attempt/apple-full-repeat-1.json',
                    ROOT/'full-foundation-v1/prepared/attempt/apple-full-repeat-2.json'])
    tracked.update(p for folder in ('candidate','atomic-candidate-v2','shader-validation-v1','atomic-validation-v1','site-audit-v1','accumulation-audit-v1')for p in (HERE/folder).rglob('*')if p.is_file())
    tracked.update([HERE/'site_model.py',HERE/'audit_sites.py',HERE/'audit_accumulation.py',HERE/'division-witnesses.json'])
    tracked.update(p for p in out.rglob('*')if p.is_file())
    renderer=BUILD/'src/rendering/rasterizer/vulkan/shader';tracked.update(renderer.rglob('*.spv'))
    aliases=dict(previous['aliases'])
    for p in libs:
        if p.startswith('/'):aliases[p]=str(Path(p).resolve())
    # Alias targets are new explicit admissions under the new parent baseline.
    aliases={p:str(Path(p).resolve())for p in aliases}
    policy=json.loads((ROOT/'full-foundation-v1/acceptance-policy.json').read_text())
    request=dict(schema='normal-consistency-source-operations-request-v2',prepared_at=now(),baseline=BASELINE,source_pin=PIN,
        limits=LIMITS,variants=list(VARIANTS),commands={v:command(out,v)for v in VARIANTS},
        inputs={str(p):sha(p)for p in sorted(tracked)},aliases=aliases,environment=previous['environment'],policy=policy,
        authority='Same unmodified parent comparator and actual CUDA fixtures. Division/gather control uses parent Foundation. Atomic variant changes only private GPU seed copies and source-center CAS accumulation; no NVIDIA scheduling/approximation equivalence assumed.',
        uncertainty='RN reciprocal is a candidate for CUDA fast division, not a proof of rcp.approx. Atomic schedules may differ; retain all repeat differences and failed primary comparisons.',
        prior_full_candidate_failures=1668,division_control_cpu_predicted_failures=1048,
        gpu_executed=False,remote_executed=False,central_build_executed=False)
    write(out/'source-audit.json',dict(provenance=provenance,foundation_only_change='two private GPU seed copies plus read/write access declarations on private atomic destinations',
        comparator_sha256=sha(comparator),policy_unchanged=True,old_request_preserved=True))
    request['inputs'][str(out/'source-audit.json')]=sha(out/'source-audit.json')
    write(out/'request.json',request)
    print('OFFLINE READY',out/'request.json','SHA256',sha(out/'request.json'))

def admit(path,expected):
    path=scoped(path)
    if sha(path)!=expected:raise ValueError('Request SHA256 differs')
    r=json.loads(path.read_text())
    if r['schema']!='normal-consistency-source-operations-request-v2' or r['baseline']!=BASELINE or r['source_pin']!=PIN or r['limits']!=LIMITS or r['variants']!=list(VARIANTS) or r['commands']!={v:command(path.parent,v)for v in VARIANTS}:raise ValueError('Unreviewed request contract')
    for p,target in r['aliases'].items():
        if str(Path(p).resolve())!=target:raise ValueError('Runtime alias changed: '+p)
    for p,digest in r['inputs'].items():
        if sha(p)!=digest:raise ValueError('Admitted file changed: '+p)
    return r

def execute(path,expected):
    path=scoped(path);out=path.parent/'attempt';out.mkdir(exist_ok=False)
    start=time.monotonic();child=None
    journal=dict(started_at=now(),request_sha256=expected,gpu_started=False,gpu_slot_released=False,
                 live_owned_child_processes=[],no_retry=True,runs=[])
    try:
        r=admit(path,expected);env=os.environ.copy()
        for key in list(env):
            if key.startswith(('VK_','MVK_','DYLD_','LFS_MAC_PREVIEW_')):env.pop(key)
        env.update(r['environment']);deadline=min(start+LIMITS['slot_seconds'],time.monotonic()+LIMITS['device_seconds_total'])
        for variant in VARIANTS:
            for repeat in (1,2):
                report=out/f'{variant}-repeat-{repeat}.json';log_path=out/f'device-{variant}-{repeat}.log'
                def bounded():
                    if time.monotonic()>deadline:raise RuntimeError('Total device deadline exceeded')
                    if sum(p.stat().st_size for p in out.glob('device-*.log'))>LIMITS['log_bytes_total']:raise RuntimeError('Total log bound exceeded')
                    if report.exists() and report.stat().st_size>LIMITS['report_bytes_each']:raise RuntimeError('Report bound exceeded')
                bounded();args=[str(report)if x=='{REPORT}'else x for x in r['commands'][variant]]
                with log_path.open('wb')as log:
                    child=subprocess.Popen(args,cwd=BUILD,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    journal['gpu_started']=True;journal['live_owned_child_processes']=[child.pid];write(out/'journal.json',journal)
                    while child.poll()is None:bounded();time.sleep(.025)
                    code=child.wait()
                bounded()
                if code not in (0,1)or not report.is_file():raise RuntimeError('Structural comparator failure; no retry')
                result=json.loads(report.read_text())
                if result.get('schema')!='apple-cuda-normal-consistency-comparison-v1' or result.get('tolerances')!=r['policy']['primary']['tolerances'] or (result['failures']==0)!=(code==0):raise RuntimeError('Report contract differs; no retry')
                journal['runs'].append(dict(variant=variant,repeat=repeat,command=args,exit_code=code,
                    checks=result['checks'],failures=result['failures'],report_bytes=report.stat().st_size,report_sha256=sha(report)))
        journal['completed']=True
    except BaseException as error:journal['error']=str(error)
    finally:
        if child is not None:
            if child.poll()is None:os.killpg(child.pid,signal.SIGKILL)
            child.wait()
        journal.update(finished_at=now(),elapsed_seconds=time.monotonic()-start,gpu_slot_released=True,live_owned_child_processes=[])
        write(out/'gpu-slot-release.json',journal)
        print('GPU SLOT RELEASED; no live owned child; no retry:',out/'gpu-slot-release.json',flush=True)
    if 'error'in journal:raise SystemExit(journal['error'])

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',type=Path);p.add_argument('--request',type=Path);p.add_argument('--request-sha256');p.add_argument('--execute-after-coordinator-grant',action='store_true');a=p.parse_args()
    if a.prepare:
        if a.request or a.request_sha256 or a.execute_after_coordinator_grant:p.error('Preparation is offline only')
        prepare(a.prepare)
    elif not a.request or not a.request_sha256:p.error('Exact request identity required')
    elif a.execute_after_coordinator_grant:execute(a.request,a.request_sha256)
    else:r=admit(a.request,a.request_sha256);print('PASS read-only admission;',len(r['inputs']),'hashes; NO GPU')
if __name__=='__main__':main()
