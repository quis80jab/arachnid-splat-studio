#!/usr/bin/env python3
"""Isolated compiler/validator only. No linking, Session, device or central build."""
import hashlib
import json
import re
import subprocess
from pathlib import Path

H = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run():
    out = H / 'validation-v1'
    out.mkdir(exist_ok=False)
    slang = Path('/Users/ben/work/lichtfeld-local-build/deps/slang/bin/slangc')
    val, dis = Path('/opt/homebrew/bin/spirv-val'), Path('/opt/homebrew/bin/spirv-dis')
    source = H / 'candidate/normal_consistency.slang'
    previous = H.parent / 'inline-atomic-v3/validation-v1'
    inputs = {str(p): sha(p) for p in [Path(__file__), *sorted((H / 'candidate').iterdir()), slang.resolve(), val.resolve(), dis.resolve()]}
    rows = []
    for i, name in enumerate(('stats', 'finalize', 'gradient', 'loss', 'gather')):
        spv = out / ('normal_consistency_' + name + '.spv')
        commands = [[str(slang), str(source), '-stage', 'compute', '-target', 'spirv', '-O', '-fp-mode', 'precise',
                     '-line-directive-mode', 'none', '-entry', 'normal_consistency_' + name + '_main',
                     '-DNORMAL_CONSISTENCY_PASS=' + str(i), '-o', str(spv)], [str(val), str(spv)], [str(dis), str(spv)]]
        for stage, command in zip(('compile', 'validate', 'disassemble'), commands):
            result = subprocess.run(command, capture_output=True, text=True, timeout=30)
            (out / (name + '-' + stage + ('.spvasm' if stage == 'disassemble' else '.log'))).write_text(result.stdout + result.stderr)
            if result.returncode:
                raise RuntimeError('Compiler/validator failure; outputs retained: ' + name + '/' + stage)
        asm = result.stdout
        before = (previous / (name + '.spvasm')).read_text()
        bindings = sorted(re.findall(r'OpDecorate %\S+ Binding (\d+)', asm))
        old_bindings = sorted(re.findall(r'OpDecorate %\S+ Binding (\d+)', before))
        if bindings != old_bindings or 'OpTypeFloat 64' in asm:
            raise ValueError('Interface or float64 drift')
        cas = asm.count('OpAtomicCompareExchange')
        if cas != (2 if name == 'gradient' else 0):
            raise ValueError('Atomic placement drift')
        identical = sha(spv) == sha(previous / spv.name)
        if name in ('finalize', 'loss', 'gather') and not identical:
            raise ValueError('Unrelated shader changed')
        fmas, old_fmas = len(re.findall(r'\bFma\b', asm)), len(re.findall(r'\bFma\b', before))
        if name in ('stats', 'gradient') and fmas <= old_fmas:
            raise ValueError('Expected explicit dot FMA absent')
        rows.append(dict(stage=name, commands=commands, sha256=sha(spv), baseline_identical=identical,
            bindings_unchanged=True, cas_count=cas, fma_count=fmas, previous_fma_count=old_fmas, validated=True))
    if not all(sha(Path(p)) == digest for p, digest in inputs.items()):
        raise ValueError('Compile input drift')
    manifest = dict(inputs=inputs, shaders=rows, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()},
        gpu_executed=False, binary_linked=False, central_build=False, request_sealed=False)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps([dict(stage=r['stage'], fma=r['fma_count'], cas=r['cas_count'], baseline_identical=r['baseline_identical']) for r in rows], indent=2))


if __name__ == '__main__':
    run()
