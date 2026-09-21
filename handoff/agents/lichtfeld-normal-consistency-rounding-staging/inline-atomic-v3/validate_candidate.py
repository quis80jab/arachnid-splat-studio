#!/usr/bin/env python3
"""Compile/validate SPIR-V and syntax-only C++; no link/device/central build."""
import hashlib,json,re,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent;O=H/'validation-v1';O.mkdir(exist_ok=False)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def call(cmd,log):
    x=subprocess.run(cmd,text=True,capture_output=True,timeout=30);log.write_text(x.stdout+x.stderr)
    if x.returncode:raise RuntimeError('Failed: '+str(log))
    return x.stdout
slang=Path('/Users/ben/work/lichtfeld-local-build/deps/slang/bin/slangc');val=Path('/opt/homebrew/bin/spirv-val');dis=Path('/opt/homebrew/bin/spirv-dis')
source=H/'candidate/normal_consistency.slang';rows=[]
inputs={str(p):sha(p)for p in [Path(__file__),*sorted((H/'candidate').iterdir()),slang.resolve(),val.resolve(),dis.resolve()]}
for i,stage in enumerate(('stats','finalize','gradient','loss','gather')):
    spv=O/f'normal_consistency_{stage}.spv'
    cmd=[str(slang),str(source),'-stage','compute','-target','spirv','-O','-fp-mode','precise','-line-directive-mode','none','-entry',f'normal_consistency_{stage}_main',f'-DNORMAL_CONSISTENCY_PASS={i}','-o',str(spv)]
    call(cmd,O/(stage+'-compile.log'));call([str(val),str(spv)],O/(stage+'-validate.log'))
    asm=call([str(dis),str(spv)],O/(stage+'.spvasm'))
    cas=asm.count('OpAtomicCompareExchange');assert cas==(2 if stage=='gradient'else 0)
    if stage=='gradient':
        assert 'OpDecorate %depth_out Binding 11'in asm and 'OpDecorate %alpha_out Binding 12'in asm
    if stage in ('stats','finalize','loss'):assert sha(spv)==sha(R/'source-ops-v2/prepared-v2/division_atomic'/spv.name)
    assert 'OpTypeFloat 64'not in asm
    fma=len(re.findall(r'\bFma\b',asm));assert fma==(6 if stage in ('stats','gradient')else 0)
    rows.append(dict(stage=stage,command=cmd,sha256=sha(spv),cas_count=cas,explicit_fma=fma,validated=True))
link=json.loads((R/'source-ops-v2/prepared-v2/link-command.json').read_text())['command']
flags=link[1:link.index('-MD')];compiler=Path(link[0]);inputs[str(compiler.resolve())]=sha(compiler.resolve())
cmd=[str(compiler),*flags,'-fsyntax-only',str(H/'candidate/normal_consistency.cpp')]
call(cmd,O/'cpp-syntax.log')
assert all(sha(Path(p))==v for p,v in inputs.items())
(O/'manifest.json').write_text(json.dumps(dict(inputs=inputs,shaders=rows,syntax_command=cmd,syntax_exit=0,gpu_executed=False,binary_linked=False,request_sealed=False),indent=2)+'\n')
print('PASS: five SPIR-V modules; strict C++ syntax. CAS exists only in gradient. Three unaffected modules byte-identical. No GPU/link/request.')
