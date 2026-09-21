#!/usr/bin/env python3
"""Prepare/link offline; a new sealed request needs a specific coordinator grant.

No remote operations, central build, process inventory, repairs or retries.
One source-co-located CAS variant, two declared repeats. Numerical failures
and nondeterminism are retained; no CUDA scheduler equivalence assumed.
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
BASELINE='8ba461b44c524b1d20c2b5029948a1e36da5d8d83b566b9d36aedd6552f54b61'
PIN='02f40876803a2cfb78c9602be2dc05a4e433280f'
VARIANTS=('inline_atomic',)
LIMITS=dict(attempts=1,variants=1,repeats_each=2,slot_seconds=60,device_seconds_total=30,
            session_budget_bytes=256*1024*1024,fixture_cases_each=119,pixels_per_case=1056,
            evaluate_calls_total_upper=234,compute_dispatches_total_upper=1170,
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
    return [str(out/'candidate-comparator'),'--fixture',str(CAPTURE/FIXTURES[0][0]),'--sha256',FIXTURES[0][1],'--fnv64',FIXTURES[0][2],
            '--fixture2',str(CAPTURE/FIXTURES[1][0]),'--sha2562',FIXTURES[1][1],'--fnv642',FIXTURES[1][2],
            '--shader-dir',str(out/variant),'--report','{REPORT}']

def prepare(out):
    out=scoped(out)
    if BASELINE not in (BUILD/'build_identity.hpp').read_text():raise ValueError('New parent identity required')
    sys.path.insert(0,str(ROOT))
    from audit_rounding_v2 import verify_inputs
    from apple_probe_v2 import context
    provenance=verify_inputs()
    original=(PARENT/'src/training/vulkan/normal_consistency.cpp').read_text()
    changed=(HERE/'candidate/normal_consistency.cpp').read_text()
    added='''        // Source atomic adds start from caller seeds, in PRIVATE device buffers.
        // Both transfers participate in the existing barrier/allocation ledger.
        copy(s,out.depth,depth);copy(s,out.alpha,alpha);
'''
    restored=changed.replace(added,'').replace('{"normal_consistency_gradient",13}','{"normal_consistency_gradient",11}').replace('wr(active),wr(partials),rw(status),rw(depth),rw(alpha)','wr(active),wr(partials),rw(status)').replace('rd(out.depth),rd(out.alpha),rw(depth),rw(alpha),rw(status)','rd(out.depth),rd(out.alpha),wr(depth),wr(alpha),rw(status)')
    if restored!=original or changed.count(added)!=1:raise ValueError('Unexpected Foundation/source drift')
    for rel in ('src/training/vulkan/normal_consistency.cpp','src/training/vulkan/normal_consistency.hpp','src/training/vulkan/shaders/normal_consistency.slang'):
        if sha(PARENT/rel)!=sha(ROOT/'source-evidence/native'/rel):raise ValueError('Parent normal source changed')
    out.mkdir(exist_ok=False);dest=out/'inline_atomic';dest.mkdir()
    validation=json.loads((HERE/'validation-v1/manifest.json').read_text())
    for row in validation['shaders']:
        source=HERE/'validation-v1'/('normal_consistency_'+row['stage']+'.spv')
        if sha(source)!=row['sha256']:raise ValueError('Validated shader drift')
        shutil.copyfile(source,dest/source.name)
    for p,digest in validation['inputs'].items():
        if sha(p)!=digest:raise ValueError('Validated source/compiler drift')
    compiler,flags,libs=context();source=HERE/'candidate/normal_consistency.cpp';comparator=PARENT/'tests/mac_normal_consistency_cuda_test.cpp'
    previous=json.loads((ROOT/'source-ops-v2/prepared-v2/request.json').read_text())
    if sha(comparator)!=previous['inputs'][str(comparator)]:raise ValueError('Comparator changed')
    binary=out/'candidate-comparator';dependency=out/'dependencies.d'
    cmd=[compiler,*flags,'-I'+str(PARENT/'src/training/vulkan'),'-Wall','-Wextra','-Werror','-Wno-missing-field-initializers',
        '-MD','-MF',str(dependency),'--ld-path=/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/ld',str(comparator),str(source),*libs,'-o',str(binary)]
    inputs_before=[source,comparator,BUILD/'build_identity.hpp',BUILD/'compile_commands.json',BUILD/'build.ninja',*[Path(p)for p in libs if p.startswith('/')]]
    before={str(p):sha(p)for p in inputs_before}
    result=subprocess.run(cmd,cwd=HERE,text=True,capture_output=True,timeout=45)
    (out/'link.log').write_text(result.stdout+result.stderr);write(out/'link-command.json',dict(command=cmd,exit_code=result.returncode))
    if result.returncode:raise RuntimeError('Isolated link failed')
    if any(sha(p)!=h for p,h in before.items()):raise ValueError('Link inputs changed')
    tracked={Path(p)for p in previous['inputs']if not Path(p).is_relative_to(ROOT)}
    tracked.update(Path(p).resolve()for p in shlex.split(dependency.read_text().replace('\\\n',' ').split(':',1)[1]))
    tracked.update(Path(p).resolve()for p in libs if p.startswith('/'))
    tracked.update([Path(compiler).resolve(),Path(__file__),HERE/'prepare_candidate.py',HERE/'source-manifest.json',HERE/'incremental.patch',
        ROOT/'source-ops-v2/prepared-v2/request.json',ROOT/'source-ops-v2/results-v1/summary.json',ROOT/'full-foundation-v1/acceptance-policy.json',
        PARENT/'src/rendering/rasterizer/vulkan/src/gs_pipeline.cpp'])
    tracked.update(p for folder in ('candidate','validation-v1')for p in (HERE/folder).rglob('*')if p.is_file())
    tracked.update(p for p in out.rglob('*')if p.is_file());tracked.update((BUILD/'src/rendering/rasterizer/vulkan/shader').rglob('*.spv'))
    aliases={p:str(Path(p).resolve())for p in previous['aliases']}
    for p in libs:
        if p.startswith('/'):aliases[p]=str(Path(p).resolve())
    write(out/'source-audit.json',dict(provenance=provenance,source_pin=PIN,foundation_change='private seed copies, RW destination binding declarations, gradient bindings11/12; other host semantics unchanged',
        shader_change='move byte-identical CAS helpers into source-center gradient loop; final ABI pass validates seeds only',comparator_sha256=sha(comparator),old_evidence_unchanged=True,
        numeric_policy_unchanged=True,math_diagnostic_separate=True,gpu_executed=False))
    tracked.add(out/'source-audit.json')
    policy=json.loads((ROOT/'full-foundation-v1/acceptance-policy.json').read_text())
    request=dict(schema='normal-consistency-inline-atomic-request-v1',prepared_at=now(),baseline=BASELINE,source_pin=PIN,
        limits=LIMITS,variants=list(VARIANTS),commands={v:command(out,v)for v in VARIANTS},inputs={str(p):sha(p)for p in sorted(tracked)},aliases=aliases,environment=previous['environment'],policy=policy,
        authority='Unmodified parent comparator, both immutable actual CUDA fixtures; same gradient arithmetic plus source-co-located CAS, not proof of CUDA scheduling.',
        uncertainty='Previous separate CAS and gather reports identical. CPU feasible orders are not CUDA scheduler measurements. Preserve all repeat differences and failed criteria.',
        shader_admission='Record exact five SPIR-V path hashes immediately before and after each child; this is file admission, not per-dispatch tracing.',
        gpu_executed=False,remote_executed=False,central_build_executed=False)
    write(out/'request.json',request);print('OFFLINE READY',out/'request.json','SHA256',sha(out/'request.json'))

def shader_snapshot(path,r,variant):
    paths=sorted((path.parent/variant).glob('*.spv'))
    if len(paths)!=5:raise ValueError('Shader module count changed')
    values={str(p):sha(p)for p in paths}
    if any(r['inputs'].get(p)!=h for p,h in values.items()):raise ValueError('Shader byte admission changed')
    return values

def admit(path,expected):
    path=scoped(path)
    if sha(path)!=expected:raise ValueError('Request SHA256 differs')
    r=json.loads(path.read_text())
    if r['schema']!='normal-consistency-inline-atomic-request-v1' or r['baseline']!=BASELINE or r['source_pin']!=PIN or r['limits']!=LIMITS or r['variants']!=list(VARIANTS) or r['commands']!={v:command(path.parent,v)for v in VARIANTS}:raise ValueError('Unreviewed request contract')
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
                before_shaders=shader_snapshot(path,r,variant)
                write(out/f'shader-admission-{variant}-{repeat}-before.json',before_shaders)
                with log_path.open('wb')as log:
                    child=subprocess.Popen(args,cwd=BUILD,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    journal['gpu_started']=True;journal['live_owned_child_processes']=[child.pid];write(out/'journal.json',journal)
                    while child.poll()is None:bounded();time.sleep(.025)
                    code=child.wait()
                after_shaders=shader_snapshot(path,r,variant)
                write(out/f'shader-admission-{variant}-{repeat}-after.json',after_shaders)
                if after_shaders!=before_shaders:raise RuntimeError('Shader admission drift')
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
