#!/usr/bin/env python3
"""CPU-only staged validation. No GPU initialization, remote commands or central build."""
from pathlib import Path
import hashlib
import json
import re
import shlex
import subprocess

root=Path(__file__).resolve().parent
out=root/'validation'
out.mkdir(exist_ok=True)
commands=[]
def run(name,args):
    args=list(map(str,args))
    r=subprocess.run(args,cwd=root,text=True,capture_output=True)
    (out/(name+'.log')).write_text(r.stdout+r.stderr)
    commands.append(dict(name=name,command=args,returncode=r.returncode))
    print(name,r.returncode,('saved disassembly' if name=='spirv-dis' else r.stdout.strip()),r.stderr.strip(),flush=True)
    if r.returncode:raise RuntimeError(name+' failed')
    return r.stdout

manifest=json.loads((root/'source-evidence/manifest.json').read_text())
for f in manifest['files']:
    raw=(root/'source-evidence'/f['path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==f['sha256']
    assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==f['git_blob']
source=(root/'source-evidence/src/training/kernels/depth_loss.cu').read_text()
inc=(root/'ssi_anchor_pinned.inc').read_text()
excerpts=[]
for start,end in [('        struct RobustFit {','        __global__ void depth_loss_finalize_loss_kernel('),('    DepthAnchor fit_depth_anchor_from_samples(','    DepthAnchor fit_depth_anchor(')]:
    a=source.index(start);b=source.index(end,a);body=source[a:b].rstrip()+'\n'
    assert body in inc
    excerpts.append(dict(first_line=source[:a].count('\n')+1,last_line=source[:a+len(body)].count('\n'),sha256=hashlib.sha256(body.encode()).hexdigest()))
print('Verbatim CPU source excerpts and 8 source Git/SHA identities verified',flush=True)
db=json.loads(Path('/Users/ben/work/lichtfeld-local-build/training/compile_commands.json').read_text())
e=next(x for x in db if x['file'].endswith('/regularization.cpp'))
a=shlex.split(e['command']);flags=[];i=1
while i<len(a):
    if a[i]=='-o':i+=2;continue
    if a[i] not in ('-c',e['file']):flags.append(a[i].replace('\\"','"'))
    i+=1
common=[a[0],*flags,'-I'+str(root),'-Wall','-Wextra','-Werror','-Wno-missing-field-initializers','-fno-fast-math','-ffp-contract=off']
for filename in ('ssi_anchor_host.cpp','ssi_anchor.cpp','mac_ssi_anchor_test.cpp'):
    run(filename+'.syntax',[*common,'-fsyntax-only',root/filename])
compiler=Path('/opt/homebrew/opt/llvm/bin/clang++')
linker='/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/ld'
base=[compiler,'-std=c++20','-O2','-Wall','-Wextra','-Werror','-fno-fast-math','-ffp-contract=off','--ld-path='+linker,'-DSSI_ANCHOR_CPU_ONLY']
for sanitize in (False,True):
    name='cpu-sanitized' if sanitize else 'cpu'
    extra=['-O1','-g','-fsanitize=address,undefined','-fno-omit-frame-pointer'] if sanitize else []
    run(name+'-compile',[*base,*extra,root/'ssi_anchor_host.cpp',root/'mac_ssi_anchor_test.cpp','-o',out/(name+'-test')])
    run(name+'-test',[out/(name+'-test'),'--cpu-only'])
linkage=run('cpu-linkage',['/usr/bin/otool','-L',out/'cpu-test'])
assert not any(s in linkage.lower() for s in ('vulkan','molten','cuda'))
slang='/Users/ben/work/lichtfeld-local-build/deps/slang/bin/slangc'
run('shader-compile',[slang,root/'ssi_anchor.slang','-stage','compute','-target','spirv','-O','-fp-mode','precise','-line-directive-mode','none','-entry','ssi_anchor_collect_main','-o',out/'ssi_anchor_collect.spv'])
run('spirv-val',['/opt/homebrew/bin/spirv-val',out/'ssi_anchor_collect.spv'])
dis=run('spirv-dis',['/opt/homebrew/bin/spirv-dis',out/'ssi_anchor_collect.spv'])
(out/'ssi_anchor_collect.spvasm').write_text(dis)
assert set(re.findall(r'OpCapability (\w+)',dis))=={'Shader'}
assert 'OpTypeFloat 64' not in dis and 'OpTypeInt 64' not in dis
assert 'LocalSize 256 1 1' in dis and 'OpAtomicIAdd' in dis and 'OpAtomicOr' in dis
assert 'OpIsNan' in dis and 'OpIsInf' in dis
assert 'OpFMul' in dis and 'OpFAdd' in dis and 'OpFDiv' in dis and ' Floor ' in dis
assert sorted(map(int,re.findall(r'OpDecorate %\w+ Binding (\d+)',dis)))==list(range(5))
assert re.findall(r'OpMemberDecorate %Push_std430 (\d+) Offset (\d+)',dis)==[(str(i),str(i*4)) for i in range(16)]
versions={}
for name,args in [('clang',[compiler,'--version']),('slang',[slang,'-version']),('spirv-val',['/opt/homebrew/bin/spirv-val','--version'])]:
    run(name+'-version',args)
    versions[name]=(out/(name+'-version.log')).read_text().strip()
report=dict(commit=manifest['commit'],gpu_executed=False,cuda_executed=False,central_build_executed=False,
            commands=commands,versions=versions,verbatim_excerpts=excerpts,
            shader_sha256=hashlib.sha256((root/'ssi_anchor.slang').read_bytes()).hexdigest(),
            spirv_sha256=hashlib.sha256((out/'ssi_anchor_collect.spv').read_bytes()).hexdigest())
report['floating_point_observations']={'requested_mode':'precise',
    'no_contraction_decorations':len(re.findall(r'\bNoContraction\b',dis)),
    'explicit_fma_instructions':len(re.findall(r'\bFma\b',dis)),
    'claim':'separate SPIR-V multiply/add is observed, hardware non-contraction is NOT established'}
(out/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
print('PASS staged source, strict syntax, independent CPU, ASan/UBSan, SPIR-V structure. NO GPU execution.')
