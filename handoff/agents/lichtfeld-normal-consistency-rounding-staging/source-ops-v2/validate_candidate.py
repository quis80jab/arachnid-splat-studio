#!/usr/bin/env python3
"""Isolated shader compilation/validation; never seal a runtime/GPU request."""
import hashlib
import json
from pathlib import Path
import re
import subprocess

HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    out=HERE/'shader-validation-v1';out.mkdir(exist_ok=False)
    slang=Path('/Users/ben/work/lichtfeld-local-build/deps/slang/bin/slangc')
    validator=Path('/opt/homebrew/bin/spirv-val');disassembler=Path('/opt/homebrew/bin/spirv-dis')
    sources=[*sorted((HERE/'candidate').iterdir()),slang.resolve(),validator.resolve(),disassembler.resolve()]
    before={str(p):sha(p)for p in sources};records=[]
    for index,stage in enumerate(('stats','finalize','gradient','loss','gather')):
        file=out/f'normal_consistency_{stage}.spv'
        command=[str(slang),str(HERE/'candidate/normal_consistency.slang'),'-stage','compute','-target','spirv','-O','-fp-mode','precise','-line-directive-mode','none','-entry',f'normal_consistency_{stage}_main',f'-DNORMAL_CONSISTENCY_PASS={index}','-o',str(file)]
        result=subprocess.run(command,text=True,capture_output=True,timeout=30)
        (out/f'{stage}-compile.log').write_text(result.stdout+result.stderr)
        if result.returncode:raise RuntimeError('Shader compile failed: '+stage)
        result=subprocess.run([str(validator),str(file)],text=True,capture_output=True,timeout=10)
        (out/f'{stage}-val.log').write_text(result.stdout+result.stderr)
        if result.returncode:raise RuntimeError('SPIR-V validation failed: '+stage)
        dis=subprocess.run([str(disassembler),str(file)],text=True,capture_output=True,check=True,timeout=10).stdout
        file.with_suffix('.spvasm').write_text(dis)
        divides=[line.strip()for line in dis.splitlines()if 'OpFDiv'in line]
        if any(not re.search(r'OpFDiv %float %float_1 ',line)for line in divides):raise ValueError('Non-reciprocal float division remains')
        fma=len(re.findall(r'\bFma\b',dis))
        if fma!=(6 if stage in ('stats','gradient')else 0):raise ValueError('Unintended FMA change')
        if 'OpTypeFloat 64'in dis:raise ValueError('Unintended float64 shader type')
        records.append(dict(stage=stage,sha256=sha(file),command=command,validation_exit=0,
                            explicit_fma=fma,reciprocal_divides=len(divides),division_instructions=divides))
    if any(sha(Path(p))!=h for p,h in before.items()):raise ValueError('Compiler/source changed during validation')
    (out/'manifest.json').write_text(json.dumps(dict(inputs=before,shaders=records,
        gpu_executed=False,central_build_executed=False,runtime_request_sealed=False,
        awaiting_new_parent_build_identity=True),indent=2)+'\n')
    print('PASS: five isolated shaders compile and validate; all OpFDiv numerators are1; no new GPU request')
if __name__=='__main__':main()
