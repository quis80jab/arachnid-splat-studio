#!/usr/bin/env python3
"""Actual pinned CUDA mask kernels using cached NVRTC, no toolchain installation.

--run performs one bounded remote invocation with two full workloads. Without
--run, extracts/prepares in memory only. No retry after host/runtime failure.
Artifacts are outside the repository; shared scaffolds are read-only.
"""
import argparse
import base64
import datetime
import inspect
import json
import math
from pathlib import Path
import struct
import subprocess
import sys

sys.dont_write_bytecode = True
import cuda_runtime_oracle as previous
from cuda_regularization_oracle import preflight
from cuda_sh_value_oracle import BOOTSTRAP
from freeze import ROOT, PIN, git, sha
from prepare_oracle import WARP, function_excerpt
from probe_reference import SSH_OPTIONS, configured_aliases

HERE = Path(__file__).resolve().parent
EVIDENCE = Path('/Users/ben/work/lichtfeld-local-build/training-evidence/cuda-mask-reference')
HEADER = ROOT / 'tests/mac_mask_cuda_fixture.hpp'
MASK = 'src/training/kernels/mask_preprocess.cu'
MASK_H = 'src/training/kernels/mask_preprocess.hpp'
GRAD = 'src/training/kernels/grad_alpha.cu'
IO = 'src/io/cuda/image_format_kernels.cu'
SOURCES = (MASK, MASK_H, GRAD, 'src/training/kernels/grad_alpha.hpp', WARP, IO,
           'src/training/losses/mask_loss.cpp', 'src/training/trainer.cpp',
           'src/training/include/lfs/kernels/loss_tensor_contract.hpp',
           'src/core/camera.cpp', 'src/io/pipelined_image_loader.cpp', 'src/training/CMakeLists.txt')
GUARDS = [0x4b123456, 0xcb765432, 0xdeadbeef, 0x13579bdf]
ARRAY_FIELDS = ('mask_words', 'roi_bits', 'alpha_bits', 'image_gradient_bits', 'background_bits',
                'photo_bits', 'gradient_bits', 'loss_bits', 'prepared_bits', 'partial_bits')
META_FIELDS = ('operation', 'mode', 'dtype', 'height', 'width', 'n', 'has_mask', 'has_roi', 'has_alpha',
               'layout', 'background_kind', 'invert', 'power_bits', 'scale_bits', 'weight_bits',
               'threshold_bits', 'expect_mac_refusal', 'kernel_executed',
               'photo_authority', 'gradient_authority', 'loss_authority', 'prepared_authority')
ORIGINS = {0: 'untouched initialized canary', 1: 'actual pinned CUDA kernel',
           2: 'authored scaffold constant initialization, not pinned CUDA computation',
           3: 'authored scaffold device copy/pass-through, not pinned CUDA computation'}
NUMERIC_POLICY = {'atol': 2e-6, 'rtol': 3e-5,
                  'meaning': 'Predeclared independent binary64 sanity bound, NOT a Mac parity tolerance. All rounded-bit differences and out-of-bound discrepancies are retained.'}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def words_bytes(words):
    return struct.pack('<' + 'I'*len(words), *words)


def bits(value):
    try:
        return struct.unpack('<I', struct.pack('<f', value))[0]
    except OverflowError:
        return 0xff800000 if value < 0 else 0x7f800000


def value(word):
    return struct.unpack('<f', struct.pack('<I', word))[0]


def f32(x):
    return value(bits(x))


def prepare_source():
    raw = {p: git('show', PIN+':'+p) for p in SOURCES}
    excerpts = []
    def take(path, token, start=None, semicolon=False):
        body, first, last = function_excerpt(raw[path].decode(), token, start)
        if semicolon:
            body += ';'
            assert body in raw[path].decode()
        excerpts.append({'path': path, 'symbol': token.rstrip('('), 'start_line': first, 'end_line': last,
                         'source_sha256': sha(raw[path]), 'excerpt_sha256': sha(body.encode()), 'text': body})
        return body
    preamble = '''// SPDX-License-Identifier: GPL-3.0-or-later
// Authored includes/alias/namespace assembly only; every helper/kernel verbatim.
#include <cuda/std/type_traits>
#include <cuda/std/cstdint>
using cuda::std::uint8_t;
namespace std {
using cuda::std::is_same_v;
using cuda::std::remove_cv_t;
}
static_assert(sizeof(uint8_t)==1 && sizeof(float)==4 && sizeof(size_t)==8);
'''
    parts = [preamble, 'namespace lfs::core::warp_ops {',
             take(WARP, 'warp_reduce_sum(', 'template <typename T>'),
             take(WARP, 'block_reduce_sum(', 'template <typename T>'), '}',
             'namespace lfs::training::kernels {',
             take(MASK_H, 'enum class MaskPhotoMode', semicolon=True),
             take(MASK_H, 'enum class MaskOpacityMode', semicolon=True)]
    for symbol in ('load_mask_raw', 'mask_as_float', 'photo_weight', 'opacity_bg',
                   'fuse_photometric_mask_weight_kernel', 'fuse_mask_opacity_penalty_kernel',
                   'fuse_alpha_consistent_kernel'):
        parts.append(take(MASK, symbol+'(', 'template <typename MaskT>'))
    parts.append(take(MASK, 'final_mean_scale_reduce_kernel(', '__global__'))
    symbols = {'reduce': '&lfs::training::kernels::final_mean_scale_reduce_kernel'}
    for key, symbol in (('photo', 'fuse_photometric_mask_weight_kernel'),
                        ('opacity', 'fuse_mask_opacity_penalty_kernel'), ('alpha', 'fuse_alpha_consistent_kernel')):
        for dtype in ('float', 'uint8_t'):
            symbols[key+'_'+dtype] = '&lfs::training::kernels::'+symbol+'<'+dtype+'>'
    for key, symbol in (('background_chw', 'fused_grad_alpha_chw_kernel'),
                        ('background_hwc', 'fused_grad_alpha_hwc_kernel'),
                        ('background_hwc_vec', 'fused_grad_alpha_hwc_vectorized_kernel'),
                        ('background_image', 'fused_grad_alpha_with_image_kernel')):
        parts.append(take(GRAD, symbol+'(', '__global__'))
        symbols[key] = '&lfs::training::kernels::'+symbol
    parts.extend(['}', 'namespace lfs::io::cuda {'])
    for key in ('invert', 'threshold'):
        symbol = 'mask_'+key+'_kernel'
        parts.append(take(IO, symbol+'(', '__global__'))
        symbols[key] = '&lfs::io::cuda::'+symbol
    parts.append('}')
    source = '\n\n'.join(parts)+'\n'
    return {'text': source, 'sha256': sha(source.encode()), 'pinned_ref': PIN, 'symbols': symbols,
            'excerpts': excerpts, 'preamble': preamble, 'preamble_sha256': sha(preamble.encode()),
            'sources': [{'path': p, 'sha256': sha(b), 'git_blob': git('rev-parse', PIN+':'+p).decode().strip()} for p,b in raw.items()],
            'upstream_fast_math_lines': [{'line': i, 'text': line} for i,line in enumerate(raw[SOURCES[-1]].decode().splitlines(),1) if 'use_fast_math' in line],
            'adaptation': 'Verbatim enums, device helpers, warp reductions and kernel bodies. Flattened namespaces and official cuda::std aliases only. No Tensor/trainer/launch wrapper is compiled; routing, host grad_scale, zero/skip/copy/absence and allocation behavior are authored scaffold.'}


def fixture_inputs():
    def case(name, n=33, mode=1, dtype=0, roi=True):
        seq = ([-.25, 0, .125, .5, 1, 1.25] if dtype==0 else
               [0,127,128,250,251,255] if dtype==1 else [0,1,0,1,1,0])
        raw = [seq[i%len(seq)] for i in range(n)]
        c = {k: 0 for k in META_FIELDS}
        c.update(name=name, n=n, height=1, width=n, mode=mode, dtype=dtype,
                 has_mask=1, has_roi=int(roi), has_alpha=1,
                 power_bits=bits(2), scale_bits=bits(.75), weight_bits=bits(10),
                 raw_mask_bits=[bits(x) for x in raw],
                 roi_bits=[bits((i%5)/4) for i in range(n)] if roi else [],
                 alpha_bits=[bits((i%7+1)/8) for i in range(n)],
                 image_gradient_bits=[], background_bits=[], pattern='regular',
                 expected_refusal_reason='')
        return c
    cases=[]
    for dtype in range(3):
        for mode in range(5):
            for roi in (False,True):
                cases.append(case(f'mode{mode}_dtype{dtype}_roi{int(roi)}',mode=mode,dtype=dtype,roi=roi))
    for n in (0,1,31,32,33,255,256,257):
        for dtype in range(3):
            cases.append(case(f'boundary_n{n}_dtype{dtype}',n,3,dtype))
    for power in (-1,0,.5,2):
        for scale in (0,.75,2):
            c=case(f'power{power}_scale{scale}',17)
            c.update(power_bits=bits(power),scale_bits=bits(scale));cases.append(c)
    for weight in (0,-2,10):
        c=case(f'alpha_weight{weight}',7,4);c['weight_bits']=bits(weight);cases.append(c)
    for mode in range(5):
        for absent in ('mask','roi','alpha','all'):
            c=case(f'mode{mode}_absent_{absent}',7,mode)
            for item in ('mask','roi','alpha'):
                if absent in (item,'all'): c['has_'+item]=0
            cases.append(c)
    for mode in (1,3,4):
        for pattern in ('roi_zero','alpha_zero','equality','raw_float_bands'):
            c=case(f'{pattern}_mode{mode}',6,mode)
            if pattern=='roi_zero': c['roi_bits']=[bits(0)]*6
            if pattern=='alpha_zero': c['alpha_bits']=[bits(0)]*6
            if pattern=='equality': c['alpha_bits']=c['raw_mask_bits'][:]
            if pattern=='raw_float_bands': c['raw_mask_bits']=[bits(x) for x in (0,127,128,250,251,255)]
            c['pattern']=pattern;cases.append(c)
    c=case('alpha_subnormal_sign',6,4,0,False)
    c.update(raw_mask_bits=[0]*6,alpha_bits=[1,0x80000001,0,0x80000000,0x007fffff,0x00800000],pattern='subnormal');cases.append(c)
    for field in ('mask','roi','alpha'):
        for word,label in ((0x7fc12345,'nan'),(0x7f800000,'infinity')):
            c=case(field+'_'+label,7,4)
            key='raw_mask_bits' if field=='mask' else field+'_bits'
            c[key][-1]=word;c.update(expect_mac_refusal=1,expected_refusal_reason='nonfinite supplied '+field,pattern='nonfinite');cases.append(c)
    for label in ('power_overflow','reduction_overflow','photo_overflow'):
        c=case(label,33,1)
        if label=='power_overflow': c.update(raw_mask_bits=[bits(.999999)]*33,power_bits=bits(-100))
        if label=='reduction_overflow': c.update(mode=4,alpha_bits=[0x7f7fffff]*33)
        if label=='photo_overflow': c.update(mode=2,raw_mask_bits=[0x7f7fffff]*33,roi_bits=[bits(2)]*33)
        c.update(expect_mac_refusal=1,expected_refusal_reason=label,pattern='overflow');cases.append(c)
    # Real CUDA objective perturbations; CPU checks also differentiate separately.
    for mode in (1,4):
        for perturb in (0,-1,1):
            c=case(f'fd_mode{mode}_{perturb}',3,mode,0)
            c.update(raw_mask_bits=[bits(x) for x in (.2,.5,.8)],roi_bits=[bits(x) for x in (1,.3,.7)],
                     alpha_bits=[bits(.4+perturb*.002),bits(.7),bits(.3)],pattern='finite_difference')
            cases.append(c)
    for n in (1,33,257):
        for layout,kind,vectorized in ((0,0,0),(1,0,0),(1,0,1),(0,1,0)):
            c=case(f'background_n{n}_layout{layout}_kind{kind}_vec{vectorized}',n)
            c.update(operation=1,layout=layout,background_kind=kind,vectorized=vectorized,
                     image_gradient_bits=[bits(((i*7)%23-11)/16) for i in range(3*n)],
                     background_bits=[bits((i%9)/8) for i in range(3*n)] if kind else [bits(.125),bits(.5),bits(.875)])
            cases.append(c)
    for invert in (0,1):
        for threshold in (-1,0,.5,1,2):
            c=case(f'io_invert{invert}_threshold{threshold}',7)
            c.update(operation=2,invert=invert,threshold_bits=bits(threshold),
                     raw_mask_bits=[bits(x) for x in (0,.25,.499,.5,.501,.75,1)])
            cases.append(c)
    for c in cases:
        if not c['n']: c.update(expect_mac_refusal=1,expected_refusal_reason='positive spatial image contract; launch skip only')
        c['mask_words']=c['raw_mask_bits'][:]
        if c['dtype']:
            raw=bytes(int(value(b)) for b in c['raw_mask_bits'])
            raw+=bytes([0xa5])*((-len(raw))%4)
            c['mask_words']=list(struct.unpack('<'+'I'*(len(raw)//4),raw))
        for key,field in (('mask','mask_words'),('roi','roi_bits'),('alpha','alpha_bits')):
            if not c['has_'+key]: c[field]=[]
        c['input_sha256']=sha(canonical(c))
    return cases


def contracts_only():
    return [{'case': name, 'authority': 'source/ABI audit only; not executed by CUDA or Mac', 'kernel_executed': False}
            for name in ('negative opacity scale asserts in source wrapper', 'nonfinite scalar settings assert in source wrapper',
                         'mask/image shape mismatch asserts in loss contract', 'unsupported dtype asserts in loss contract',
                         'empty image rejected by positive image contract', 'signed image-index budget',
                         'HWC plus image background unsupported by the source API',
                         'SegmentAndIgnore inversion warned/ignored in trainer; Mac foundation rejects',
                         'SegmentAndIgnore threshold forced to zero by trainer',
                         'Mac alias/view/budget and nonfinite refusals require native test execution')]


def remote_cases(request,C,cu,upload,download,launch,free_all):
    """Injected scaffold: no CPU loss, gradient or expected-output arithmetic."""
    import hashlib
    import json
    import struct
    import time
    def fv(word): return struct.unpack('<f',struct.pack('<I',word))[0]
    def digest(words): return hashlib.sha256(struct.pack('<'+'I'*len(words),*words)).hexdigest()
    runs,timings=[],[]
    guard=request['guards']
    for repeat in range(2):
        results=[]
        for inp in request['inputs']:
            start=time.perf_counter();c=dict(inp);n=c['n'];mode=c['mode'];buffers={}
            c.update(launches=[],wrapper_actions=[],photo_authority=0,gradient_authority=0,loss_authority=0,prepared_authority=0)
            def alloc(name,words):
                ptr=upload(words+guard,C.c_uint32);buffers[name]=(ptr,len(words),words);return ptr
            def read(name):
                ptr,count,_=buffers[name];return download(ptr,count,C.c_uint32) if count else []
            def execute(key,blocks,args):
                launch(key,blocks,args);c['launches'].append({'kernel':key,'blocks':blocks,'threads':256})
            def fill(name,word):
                ptr,count,_=buffers[name]
                if count: cu('cuMemsetD32_v2',[C.c_uint64,C.c_uint,C.c_size_t],ptr,word,count)
            mask=alloc('mask',c['mask_words']);roi=alloc('roi',c['roi_bits']);alpha=alloc('alpha',c['alpha_bits'])
            photo=alloc('photo',[0x41f80000]*n);gradient=alloc('gradient',[0x42140000]*n);loss=alloc('loss',[0x42240000])
            groups=min((n+255)//256,1024);partial=alloc('partial',[0x421c0000]*groups)
            prepared=alloc('prepared',c['mask_words'] if c['operation']==2 else [])
            image=alloc('image',c['image_gradient_bits']);bg=alloc('background',c['background_bits'])
            null=C.c_uint64(0);rp=roi if c['has_roi'] else null
            if not n:
                c['wrapper_actions'].append('n<=0 authored launch-wrapper skip; initialized output canaries retained; no CUDA kernel')
            elif c['operation']==0:
                dtype='float' if c['dtype']==0 else 'uint8_t'
                if c['has_mask'] and mode in (1,2,3):
                    execute('photo_'+dtype,(n+255)//256,[mask,rp,photo,C.c_int(n),C.c_int(mode==3)])
                    c['photo_authority']=1
                    if mode!=3 and not c['has_roi']:
                        c['wrapper_actions'].append('direct fused photo kernel exercised; real Tensor wrapper would return original mask when ROI absent')
                else:
                    if c['has_roi']:
                        cu('cuMemcpyDtoD_v2',[C.c_uint64,C.c_uint64,C.c_size_t],photo,roi,n*4);c['photo_authority']=3
                    else: fill('photo',0x3f800000);c['photo_authority']=2
                    c['wrapper_actions'].append('photo absent/ROI-only tensor materialized by scaffold for Foundation comparison')
                term=c['has_mask'] and c['has_alpha'] and mode in (1,3,4)
                scale=fv(c['weight_bits'] if mode==4 else c['scale_bits'])
                if term and (mode==4 or scale!=0):
                    args=[alpha,mask,rp,gradient,partial,C.c_int(n)]
                    if mode in (1,3):
                        args += [C.c_float(fv(c['power_bits'])),C.c_float(scale/n),C.c_int(mode==3)]
                        execute('opacity_'+dtype,groups,args)
                    else: execute('alpha_'+dtype,groups,args+[C.c_float(scale/n)])
                    execute('reduce',1,[partial,loss,C.c_int(groups),C.c_float(scale),C.c_int(n)])
                    c['gradient_authority']=c['loss_authority']=1
                else:
                    fill('gradient',0);fill('loss',0);c['gradient_authority']=c['loss_authority']=2
                    c['wrapper_actions'].append('opacity scale-zero wrapper memset' if term else 'absent auxiliary term materialized as zeros by scaffold')
            elif c['operation']==1:
                key='background_image' if c['background_kind'] else 'background_chw' if not c['layout'] else 'background_hwc_vec' if c.get('vectorized') else 'background_hwc'
                execute(key,(n+255)//256,[image,bg,gradient,C.c_int(c['height']),C.c_int(c['width'])]);c['gradient_authority']=1
                c['wrapper_actions'].append('explicit scalar/vectorized entry selection; all allocations aligned, original pointer-alignment wrapper not executed')
            else:
                c['prepared_authority']=3
                if c['invert']:
                    execute('invert',(n+255)//256,[prepared,C.c_size_t(n)]);c['prepared_authority']=1
                threshold=fv(c['threshold_bits'])
                if threshold>0:
                    execute('threshold',(n+255)//256,[prepared,C.c_size_t(n),C.c_float(threshold)]);c['prepared_authority']=1
                c['wrapper_actions'].append('normalized FP32 inversion/positive-threshold primitives only; no Camera/Pipeline Tensor normalization, clamp, byte conversion or geometry')
            for field,name in (('photo_bits','photo'),('gradient_bits','gradient'),('loss_bits','loss'),('partial_bits','partial'),('prepared_bits','prepared')):
                c[field]=read(name)
            c['guards']={name:download(ptr,count+len(guard),C.c_uint32)[count:] for name,(ptr,count,_) in buffers.items()}
            c['readonly_unchanged']={name:read(name)==initial for name,(ptr,_,initial) in buffers.items() if name in ('mask','roi','alpha','image','background')}
            c['kernel_executed']=int(bool(c['launches']))
            c['output_sha256']={field:digest(c[field]) for field in request['array_fields']}
            results.append(c);free_all()
            timings.append({'repeat':repeat+1,'case':c['name'],'synchronized_wall_seconds':time.perf_counter()-start})
        runs.append(results)
    blobs=[json.dumps(run,sort_keys=True,separators=(',',':'),allow_nan=False).encode() for run in runs]
    return {'runs':runs,'repeat_sha256':[hashlib.sha256(b).hexdigest() for b in blobs],
            'repeat_equal':blobs[0]==blobs[1],'timings':timings,
            'timing_scope':'synchronized host allocations/transfers/dispatch, not kernel benchmark'}


def build_worker():
    original=inspect.getsource(previous.remote_worker)
    a=original.index('            if not cached:\n');b=original.index('            with zipfile.ZipFile(archive)',a)
    worker=original[:a]+'            if not cached:\n                raise RuntimeError("Verified cache required; downloads forbidden")\n'+original[b:]
    a=worker.index('            offset = ptx.index(".entry "');b=worker.index('        finally:\n            nv("nvrtcDestroyProgram"',a)
    worker=worker[:a]+worker[b:]
    a=worker.index('            def l1_case(u8):');b=worker.index('        finally:\n            if module:',a)
    worker=worker[:a]+'''            result["stage"] = "kernel_execution"
            result.update(remote_cases(request,C,cu,upload,download,launch,free_all))
            result["status"] = "actual_cuda_executed_pending_local_audit"
            result["stage"] = "complete"
'''+worker[b:]
    a=worker.index('    result["not_validated"] = ');b=worker.index('    (scratch / "result.json")',a)
    worker=worker[:a]+'    result["not_validated"] = request["not_validated"]\n'+worker[b:]
    worker='import json,sys\nfrom pathlib import Path\n'+inspect.getsource(remote_cases)+'\n'+worker+'\nrequest=json.loads(Path(sys.argv[1]).read_text())\nprint(json.dumps(remote_worker(request,Path(sys.argv[1]).parent),allow_nan=False))\n'
    compile(worker,'cuda-mask-worker.py','exec')
    return worker,{'path':str(Path(previous.__file__).relative_to(ROOT)),'file_sha256':sha(Path(previous.__file__).read_bytes()),
                   'original_remote_worker_sha256':sha(original.encode()),'derived_worker_sha256':sha(worker.encode()),
                   'changes':['Cache-only refusal replaces download branch','Remove unrelated L1 PTX assertion','Replace workloads/exclusions only; compiler/driver/memory/launch helpers unchanged']}


def references(c, alpha_override=None):
    """Independent binary64 scalar math, deliberately not CUDA fast-math emulation."""
    n=c['n'];out={}
    if not n: return out
    m=[value(x) for x in c['raw_mask_bits']]
    mf=m if not c['dtype'] else [float(x!=0) for x in m]
    r=[value(x) for x in c['roi_bits']] if c['has_roi'] else [1.]*n
    a=alpha_override if alpha_override is not None else [value(x) for x in c['alpha_bits']]
    if c['operation']==0:
        photo=r[:]
        if c['has_mask'] and c['mode'] in (1,2,3):
            photo=[(float(x>250) if c['mode']==3 else y)*z for x,y,z in zip(m,mf,r)]
        grad=[0.]*n;terms=[0.]*n;scale=0.
        if c['has_mask'] and c['has_alpha'] and c['mode'] in (1,3,4):
            scale=value(c['weight_bits'] if c['mode']==4 else c['scale_bits'])
            if c['mode']==4:
                diffs=[x-y for x,y in zip(a,mf)]
                grad=[(1 if x>0 else -1 if x<0 else 0)*z*scale/n for x,z in zip(diffs,r)]
                terms=[abs(x)*z for x,z in zip(diffs,r)]
            elif scale:
                power=value(c['power_bits']);effective=[]
                for x,y,z in zip(m,mf,r):
                    bg=float(128<=x<=250) if c['mode']==3 else 1-y
                    try: pen=0 if bg<=0 else 1 if bg>=1 and power>0 else math.pow(bg,power)
                    except OverflowError: pen=math.inf
                    effective.append(pen*z)
                grad=[x*scale/n for x in effective];terms=[x*y for x,y in zip(a,effective)]
        out.update(photo_bits=photo,gradient_bits=grad,loss_bits=[scale*sum(terms)/n])
    elif c['operation']==1:
        g=[value(x) for x in c['image_gradient_bits']];b=[value(x) for x in c['background_bits']]
        out['gradient_bits']=[-sum(g[channel*n+i if not c['layout'] else 3*i+channel]*b[channel*n+i if c['background_kind'] else channel] for channel in range(3)) for i in range(n)]
    else:
        v=[1-x if c['invert'] else x for x in m];t=value(c['threshold_bits'])
        out['prepared_bits']=[float(x>=t) for x in v] if t>0 else v
    return out


def audit_case(c):
    errors=[]
    def check(ok,label):
        if not ok: errors.append(label)
    check(all(g==GUARDS for g in c['guards'].values()),'guard changed')
    check(all(c['readonly_unchanged'].values()),'read-only input changed')
    check(bool(c['kernel_executed'])==bool(c['launches']),'kernel authority')
    for field in ARRAY_FIELDS: check(sha(words_bytes(c[field]))==c['output_sha256'][field],field+' hash')
    check(len(c['photo_bits'])==c['n'] and len(c['gradient_bits'])==c['n'] and len(c['loss_bits'])==1,'output shape')
    if not c['n']:
        check(not c['launches'] and c['loss_bits']==[bits(41)],'empty must retain canary/no kernel')
    for field,code in (('photo_bits','photo_authority'),('gradient_bits','gradient_authority'),('loss_bits','loss_authority'),('prepared_bits','prepared_authority')):
        check(c[code] in ORIGINS,code)
        if c[code]==1: check(bool(c['launches']),field+' false CUDA claim')
    diagnostics=[]
    for field,expected in references(c).items():
        check(len(c[field])==len(expected),field+' reference extent')
        count=0;max_abs=0.;max_rel=0.;outside=[];samples=[]
        for i,(word,want) in enumerate(zip(c[field],expected)):
            actual=value(word);rounded=value(bits(want));same=word==bits(want)
            if not same:
                count+=1
                if len(samples)<8: samples.append({'index':i,'actual_bits':word,'reference_rounded_bits':bits(want)})
            finite=math.isfinite(actual) and math.isfinite(want)
            equivalent_nonfinite=(math.isnan(actual) and math.isnan(want)) or actual==want
            if finite:
                delta=abs(actual-want);max_abs=max(max_abs,delta);max_rel=max(max_rel,delta/max(abs(want),1e-300))
                ok=delta<=NUMERIC_POLICY['atol']+NUMERIC_POLICY['rtol']*abs(want)
                if field in ('photo_bits','prepared_bits'): ok=(actual==rounded) # pointwise exact finite expectation
            else: ok=equivalent_nonfinite
            if not ok:
                outside.append({'index':i,'actual_bits':word,'reference_rounded_bits':bits(want),
                                'reference_binary64':repr(want),'actual':repr(actual)})
        diagnostics.append({'field':field,'count':len(expected),'rounded_bit_differences':count,'samples':samples,
                            'max_finite_abs_error':max_abs,'max_finite_relative_error':max_rel,
                            'outside_numeric_policy_count':len(outside),'outside_numeric_policy_samples':outside[:16]})
    # CPU objective finite differences are independent of the analytic reference.
    fd=[]
    if c['operation']==0 and c['n'] and c['has_alpha'] and not c['expect_mac_refusal'] and c['pattern']!='subnormal':
        a=[value(x) for x in c['alpha_bits']]
        for i in sorted({0,len(a)//2,len(a)-1}):
            h=1e-5;old=a[i];a[i]=old+h;plus=references(c,a)['loss_bits'][0]
            a[i]=old-h;minus=references(c,a)['loss_bits'][0];a[i]=old
            slope=(plus-minus)/(2*h);got=value(c['gradient_bits'][i]);ok=abs(got-slope)<=2e-5+3e-5*abs(slope)
            fd.append({'index':i,'slope':slope,'actual':got,'passed':ok})
    return {'structural_passed':not errors,'structural_errors':errors,'numeric':diagnostics,'objective_finite_differences':fd,
            'numeric_passed':all(d['outside_numeric_policy_count']==0 for d in diagnostics) and all(d['passed'] for d in fd)}


def binary_fixture(cases):
    data=bytearray(b'LFSMK001'+struct.pack('<I',len(cases)))
    for c in cases:
        name=c['name'].encode();data+=struct.pack('<I',len(name))+name
        data+=words_bytes([int(c[k]) for k in META_FIELDS])
        for k in ARRAY_FIELDS: data+=struct.pack('<I',len(c[k]))+words_bytes(c[k])
    return bytes(data)


def generate_header(result,fixture,binary):
    constants={'pinned_ref':PIN,'source_sha256':result['source_provenance']['sha256'],
               'fixture_path':str(fixture),'fixture_sha256':sha(fixture.read_bytes()),
               'binary_path':str(binary),'binary_sha256':sha(binary.read_bytes())}
    lines=['// Actual pinned CUDA evidence; wrapper-origin fields are explicitly tagged. SPDX-License-Identifier: GPL-3.0-or-later',
           '#pragma once','#include <cstdint>','#include <filesystem>','#include <fstream>','#include <stdexcept>',
           '#include <string>','#include <utility>','#include <vector>','namespace mac_mask_cuda_fixture {']
    lines+=['inline constexpr const char* '+k+' = '+json.dumps(v)+';' for k,v in constants.items()]
    lines+=['// All vectors hold raw uint32 words. Use bit_cast<float>, never numeric casts.',
            '// operation: 0 evaluate, 1 background adjoint, 2 IO float invert/threshold primitives.',
            '// mode/dtype/layout/background_kind match mask.hpp enum values.',
            '// authority: 0 untouched canary, 1 pinned kernel, 2 scaffold constant, 3 scaffold copy.',
            '// operation 2 is NOT the complete prepare_no_resample implementation.',
            '// expect_mac_refusal labels the ABI contract, never an observed Mac/CUDA refusal.',
            'struct Case { std::string name;', '    std::uint32_t '+', '.join(META_FIELDS)+';',
            '    std::vector<std::uint32_t> '+', '.join(ARRAY_FIELDS)+';','};',
            'inline std::vector<Case> load(const std::filesystem::path& file) {',
            '    std::ifstream s(file,std::ios::binary);',
            '    if (!s || std::filesystem::file_size(file)>16*1024*1024) throw std::runtime_error("Mask fixture path/size");',
            '    auto bytes=[&](char* p,std::size_t n) { if(!s.read(p,n)) throw std::runtime_error("Truncated mask fixture"); };',
            '    auto u32=[&]() { unsigned char b[4];bytes(reinterpret_cast<char*>(b),4);return std::uint32_t(b[0])|(std::uint32_t(b[1])<<8)|(std::uint32_t(b[2])<<16)|(std::uint32_t(b[3])<<24); };',
            '    char magic[8];bytes(magic,8);if(std::string(magic,8)!="LFSMK001")throw std::runtime_error("Mask fixture magic");',
            '    auto count=u32();if(count>512)throw std::runtime_error("Mask fixture count");std::vector<Case> result;',
            '    for(std::uint32_t i=0;i<count;++i) { Case c{};auto n=u32();if(n>128)throw std::runtime_error("Mask fixture name");',
            '        c.name.resize(n);bytes(c.name.data(),n);']
    lines+=['        c.'+k+'=u32();' for k in META_FIELDS]
    lines+=['        for(auto* v:{'+', '.join('&c.'+k for k in ARRAY_FIELDS)+'}) {',
            '            auto n=u32();if(n>250000)throw std::runtime_error("Mask fixture array");v->resize(n);for(auto& word:*v)word=u32();',
            '        } result.push_back(std::move(c));','    }',
            '    if(s.peek()!=std::char_traits<char>::eof())throw std::runtime_error("Trailing mask fixture data");',
            '    return result;','}','} // namespace mac_mask_cuda_fixture','']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');args=parser.parse_args()
    source=prepare_source();worker,reused=build_worker();inputs=fixture_inputs()
    if not args.run:
        print(json.dumps({'status':'prepared_not_executed','source_sha256':source['sha256'],'cases':len(inputs),'worker_sha256':sha(worker.encode())}));return 0
    if 'scanstation2' not in configured_aliases(): parser.error('Existing scanstation2 alias required')
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output=EVIDENCE/stamp;output.mkdir(parents=True,exist_ok=False)
    protected=[Path(previous.__file__),previous.FIXTURE,previous.EVIDENCE,HERE/'cuda_regularization_oracle.py',
               HERE/'cuda_sh_value_oracle.py',ROOT/'src/training/vulkan/mask.hpp',ROOT/'src/training/vulkan/mask.cpp',
               ROOT/'src/training/vulkan/shaders/mask.slang']
    before={str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in protected}
    packages=json.loads(previous.FIXTURE.read_text())['packages']
    assert [(p['name'],p['version'],p['sha256']) for p in packages]==list(previous.PACKAGES)
    request={'source':source,'packages':packages,'inputs':inputs,'guards':GUARDS,'array_fields':list(ARRAY_FIELDS),
             'numeric_policy':NUMERIC_POLICY,'contracts_only':contracts_only(),
             'not_validated':['Full CUDA application or trainer parity','Mac GPU comparison or refusal execution',
                              'Tensor/trainer/stream/launch-wrapper execution','Complete Camera/Pipeline normalization/geometry/byte conversion',
                              'Production masked RGB L1/SSIM or ROI geometry','Device-invalid pointers/alias/OOB requests']}
    payload='WORKER='+ascii(worker)+'\nREQUEST='+ascii(request)+'\nSCRATCH_NAME='+ascii('lfs-cuda-mask-'+stamp)+'\n'+BOOTSTRAP
    (output/'request.json').write_bytes(canonical(request)+b'\n');(output/'controller-at-capture.py').write_bytes(Path(__file__).read_bytes())
    (output/'extracted.cu').write_text(source['text']);(output/'authored-worker.py').write_text(worker);(output/'authored-bootstrap.py').write_text(BOOTSTRAP)
    result={'status':'not_run','full_cuda_app_parity':False,'apple_comparison':'not_run','pinned_ref':PIN}
    try:
        result['preflight']=preflight()
        if not result['preflight']['idle_enough']: result['status']='blocked_remote_busy_or_unavailable'
        else:
            process=subprocess.run(['ssh',*SSH_OPTIONS,'scanstation2','python -c "import sys;exec(sys.stdin.read())"'],
                                   input=payload,text=True,capture_output=True,timeout=105)
            if process.returncode: result.update(status='ssh_failed',exit_code=process.returncode)
            else: result.update(json.loads(process.stdout))
        for ext,record in result.get('build',{}).get('artifacts',{}).items():
            data=base64.b64decode(record.pop('base64'));assert sha(data)==record['sha256'];(output/('compiled.'+ext)).write_bytes(data)
        if result.get('runs'):
            runs=result.pop('runs')
            for i,run in enumerate(runs,1): (output/f'run-{i}.json').write_bytes(canonical(run)+b'\n')
            result['cases']=runs[0];result['audits']=[audit_case(c) for c in runs[0]]
            structure=result['repeat_equal'] and all(a['structural_passed'] for a in result['audits'])
            numeric=all(a['numeric_passed'] for a in result['audits'])
            result.update(evidence_integrity_passed=structure,numeric_policy_passed=numeric,
                          status=('actual_cuda_repeated_no_numeric_discrepancies' if numeric else 'actual_cuda_repeated_numeric_discrepancies_open') if structure else 'actual_cuda_integrity_audit_failed')
    except (OSError,RuntimeError,ValueError,AssertionError,subprocess.TimeoutExpired) as exc:
        result.update(status='blocked_or_failed',error={'type':type(exc).__name__,'message':str(exc)[:2000]})
    after={str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in protected}
    result.update(source_provenance=source,scaffold_provenance=reused,controller_sha256=sha(Path(__file__).read_bytes()),
                  request_sha256=sha((output/'request.json').read_bytes()),transport_payload_sha256=sha(payload.encode()),
                  preserved_files={'before':before,'after':after,'unchanged':before==after},
                  contracts_only=contracts_only(),output_authorities=ORIGINS,numeric_policy=NUMERIC_POLICY)
    if 'options' in result.get('build',{}):result['build']['options_sha256']=sha(canonical(result['build']['options']))
    if before!=after: result.update(status='protected_file_changed_during_run',evidence_integrity_passed=False)
    fixture=output/'fixtures.json';fixture.write_bytes(canonical(result)+b'\n')
    summary={k:result.get(k) for k in ('status','repeat_equal','repeat_sha256','evidence_integrity_passed','numeric_policy_passed')}
    summary.update(fixture_path=str(fixture),fixture_sha256=sha(fixture.read_bytes()),source_sha256=source['sha256'],
                   cases=len(result.get('cases',[])),actual_kernel_cases=sum(c['kernel_executed'] for c in result.get('cases',[])),
                   full_trainer_parity=False,apple_gpu_executed=False)
    summary['numeric_discrepancy_cases']=[c['name'] for c,a in zip(result.get('cases',[]),result.get('audits',[])) if not a['numeric_passed']]
    if result.get('evidence_integrity_passed'):
        binary=output/'fixtures.bin';binary.write_bytes(binary_fixture(result['cases']))
        HEADER.write_text(generate_header(result,fixture,binary))
        summary.update(binary_path=str(binary),binary_sha256=sha(binary.read_bytes()),header_path=str(HEADER),header_sha256=sha(HEADER.read_bytes()))
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
    return 0 if result.get('evidence_integrity_passed') else 2


if __name__=='__main__': sys.exit(main())
