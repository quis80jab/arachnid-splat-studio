#!/usr/bin/env python3
"""Author next controller from reviewed bounded controller; no runtime launch."""
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent
old=(R/'source-ops-v2/operation_probe_v2.py').read_text()
head=old[:old.index('def command(')].replace("BASELINE='e19d9063848acccfb2aab6239b4afb3224911703a89df35bdd96c7c31f29f8a3'","BASELINE='8ba461b44c524b1d20c2b5029948a1e36da5d8d83b566b9d36aedd6552f54b61'").replace("VARIANTS=('division_gather','division_atomic')","VARIANTS=('inline_atomic',)").replace('variants=2,repeats_each=2','variants=1,repeats_each=2').replace('evaluate_calls_total_upper=468,compute_dispatches_total_upper=2340','evaluate_calls_total_upper=234,compute_dispatches_total_upper=1170')
head=head.replace('Two predeclared variants: reciprocal/gather control and reciprocal/CAS source\naccumulation. Both run twice; numerical failures and nondeterminism are retained.','One source-co-located CAS variant, two declared repeats. Numerical failures\nand nondeterminism are retained; no CUDA scheduler equivalence assumed.')
body=r'''def command(out,variant):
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
    added='''+"'''"+'''        // Source atomic adds start from caller seeds, in PRIVATE device buffers.
        // Both transfers participate in the existing barrier/allocation ledger.
        copy(s,out.depth,depth);copy(s,out.alpha,alpha);
'''+"'''"+r'''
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

'''
tail=old[old.index('def admit('):].replace('normal-consistency-source-operations-request-v2','normal-consistency-inline-atomic-request-v1')
tail=tail.replace("with log_path.open('wb')as log:","before_shaders=shader_snapshot(path,r,variant)\n                write(out/f'shader-admission-{variant}-{repeat}-before.json',before_shaders)\n                with log_path.open('wb')as log:")
tail=tail.replace("code=child.wait()\n                bounded()","code=child.wait()\n                after_shaders=shader_snapshot(path,r,variant)\n                write(out/f'shader-admission-{variant}-{repeat}-after.json',after_shaders)\n                if after_shaders!=before_shaders:raise RuntimeError('Shader admission drift')\n                bounded()")
(H/'inline_probe.py').write_text(head+body+tail)
print('Authored CPU preparation / explicitly gated device controller.')
