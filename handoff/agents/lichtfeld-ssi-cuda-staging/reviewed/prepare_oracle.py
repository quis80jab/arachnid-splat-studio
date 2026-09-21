#!/usr/bin/env python3
"""Prepare a standalone oracle from exact Git kernel excerpts, optionally run NVCC.

No remote writes. On a CUDA host, prepare here then run the emitted compile command.
A source preparation is not a CUDA fixture, compilation, or Apple parity pass.
"""
import argparse
import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys

from freeze import ROOT, PIN, sha, git, uncomment

HERE = Path(__file__).resolve().parent
ADAM = 'src/training/rasterization/fastgs/optimizer/include/adam_kernels.cuh'
L1 = 'src/training/kernels/l1_loss.cu'
CODEC = 'src/training/include/lfs/training/joint_adam_codec.cuh'
WARP = 'src/training/include/lfs/core/warp_reduce.cuh'


def function_excerpt(text, token, start_token=None):
    """Brace-aware extraction using a comment/string mask; retains original bytes."""
    code = uncomment(text)
    code = __import__('re').sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
                               lambda m: ' ' * len(m[0]), code)
    where = code.index(token)
    start = code.rfind(start_token, 0, where) if start_token else code.rfind('\n', 0, where)+1
    if start < 0:
        raise ValueError('Missing excerpt start')
    opening = code.index('{', where)
    depth = 1
    end = opening+1
    while depth:
        if code[end] == '{': depth += 1
        if code[end] == '}': depth -= 1
        end += 1
    return text[start:end], text[:start].count('\n')+1, text[:end].count('\n')+1


def prepare(output):
    raw = {p: git('show', PIN+':'+p).decode() for p in (ADAM,L1,CODEC,WARP)}
    excerpts=[]
    parts=['// Generated from '+PIN+'; SPDX-License-Identifier: GPL-3.0-or-later',
           '#include <cuda_runtime.h>\n#include <cstdint>\n#include <type_traits>']
    for p in (WARP,CODEC):
        parts.append(raw[p].replace('#pragma once',''))
        excerpts.append({'path':p,'start_line':1,'end_line':len(raw[p].splitlines()),
                         'source_sha256':sha(raw[p].encode()),'excerpt_sha256':sha(raw[p].encode())})
    groups=[(ADAM,'fast_lfs::optimizer::kernels::adam', [('adam_step_joint_contiguous_cu(', 'template <int BITS>')]),
            (L1,'lfs::training::kernels', [('target_value(', 'template <typename T>'),
                                          ('fused_l1_kernel(', 'template <typename TargetT>'),
                                          ('final_reduce_kernel(', '__global__')])]
    for p,namespace,tokens in groups:
        parts.append('namespace '+namespace+' {')
        if p==L1: parts.append('constexpr float UINT8_TO_FLOAT = 1.0f/255.0f;')
        for token,start in tokens:
            excerpt,first,last=function_excerpt(raw[p],token,start)
            parts.append(excerpt)
            excerpts.append({'path':p,'start_line':first,'end_line':last,
                             'source_sha256':sha(raw[p].encode()),'excerpt_sha256':sha(excerpt.encode())})
        parts.append('}')
    harness=(HERE/'oracle_main.cu').read_bytes()
    parts.append(harness.decode())
    source=('\n\n'.join(parts).rstrip()+'\n').encode()
    output.mkdir(parents=True,exist_ok=True)
    (output/'oracle.cu').write_bytes(source)
    provenance={'commit':PIN, 'kind':'extracted_kernel_oracle_not_full_application',
                'status':'prepared_not_compiled', 'excerpts':excerpts,
                'oracle_source_sha256':sha(source),'harness_sha256':sha(harness),
                'compile_argv':['nvcc','-std=c++20','-O3','--use_fast_math','-arch=sm_75','oracle.cu','-o','oracle'],
                'coverage':['L1 float32/uint8 mean and gradient, N=513, sign zero and tail reduction',
                            'joint Adam q8/q16 contiguous, N=257 A=3, 3 updates, block boundary, freeze/crop scales'],
                'not_covered':['Tensor wrappers/stream ownership and invalid inputs','fused FastGS backward/SH-rest swizzle/value codec',
                               'PPISP and bilateral optimizers','full training and checkpoint resume','Apple GPU execution'],
                'numeric_policy':{'l1_cpu_sanity_abs_tolerance':2e-6,'gradient_abs_tolerance':1e-7,
                                  'apple_tolerances':'not established; measure per backend and kernel; packed bytes/bounds retained'},
                'fixtures':[]}
    (output/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    return provenance


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=HERE/'oracle')
    p.add_argument('--run',action='store_true',help='Compile/run locally only when NVCC is already installed')
    args=p.parse_args()
    provenance=prepare(args.output)
    if args.run:
        nvcc=shutil.which('nvcc')
        if not nvcc:
            print('BLOCKED: NVCC not found; no CUDA fixture generated',file=sys.stderr)
            return 2
        command=provenance['compile_argv'].copy();command[0]=nvcc
        subprocess.run(command,cwd=args.output,check=True,timeout=60)
        binary=args.output/('oracle.exe' if sys.platform=='win32' else 'oracle')
        runs=[subprocess.check_output([str(binary.resolve())],timeout=10) for _ in range(2)]
        parsed=[json.loads(r) for r in runs]
        if parsed[0]!=parsed[1]:
            raise RuntimeError('CUDA oracle repeated runs differ')
        provenance.update(status='cuda_kernel_oracle_executed',
                          captured_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                          nvcc_version=subprocess.check_output([nvcc,'--version'],text=True),
                          executable_sha256=sha(binary.read_bytes()),repeat_equal=True)
        (args.output/'cuda-fixtures.json').write_bytes(runs[0])
        provenance['fixtures']=[{'path':'cuda-fixtures.json','sha256':sha(runs[0])}]
        (args.output/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(json.dumps({'status':provenance['status'],'source_sha256':provenance['oracle_source_sha256']}))
    return 0


if __name__=='__main__':
    sys.exit(main())
