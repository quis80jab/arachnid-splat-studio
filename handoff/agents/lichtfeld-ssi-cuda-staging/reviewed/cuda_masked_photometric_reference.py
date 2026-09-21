#!/usr/bin/env python3
"""One cache-only NVRTC capture of pinned coupled masked L1/SSIM on scanstation2.

Preparation is local unless --run is given. --run preflights idle, executes one
bounded remote process containing two workloads, and never retries/repairs.
CPU audits are independent diagnostics, not fabricated CUDA/Apple evidence.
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
from cuda_mask_reference import canonical, words_bytes, bits, value, f32
from cuda_regularization_oracle import preflight
from cuda_sh_value_oracle import BOOTSTRAP
from freeze import ROOT, PIN, git, sha
from prepare_oracle import WARP, function_excerpt
from probe_reference import SSH_OPTIONS, configured_aliases

HERE = Path(__file__).resolve().parent
EVIDENCE = Path('/Users/ben/work/lichtfeld-local-build/training-evidence/cuda-masked-photometric-reference')
HEADER = ROOT / 'tests/mac_masked_photometric_cuda_fixture.hpp'
SSIM = 'src/training/kernels/ssim.cu'
REDUCE = 'src/training/kernels/ssim_reduction.cu'
SOURCES = (SSIM, REDUCE, WARP, 'src/training/include/lfs/kernels/ssim.cuh',
           'src/training/include/lfs/kernels/ssim_reduction.cuh',
           'src/training/include/lfs/kernels/loss_tensor_contract.hpp',
           'src/training/trainer.cpp', 'src/training/losses/mask_loss.cpp',
           'src/training/kernels/mask_preprocess.cu', 'src/training/CMakeLists.txt')
GUARDS = [0x4b123456, 0xcb765432, 0xdeadbeef, 0x13579bdf]
CANARY = 0x41f80000
HALF_CANARY = 0x3555
ARRAY_FIELDS = ('input_bits', 'target_words', 'mask_words', 'ssim_map_bits',
                'gradient_bits', 'loss_bits', 'denominator_bits', 'partial_mu_half',
                'partial_xx_half', 'partial_xy_half', 'reduction_bits')
META_FIELDS = ('height', 'width', 'target_dtype', 'mask_dtype', 'lambda_bits', 'route',
               'native_expectation', 'kernel_executed', 'forward_authority',
               'scalar_authority', 'gradient_authority', 'wrapper_refusal',
               'inv_denominator_bits', 'loss_groups', 'mask_groups')
NUMERIC_POLICY = {
    'scope': 'Predeclared binary64 CPU sanity only; NOT Apple parity thresholds. No post-capture tolerance changes.',
    'loss_bits': [6e-6, 6e-5], 'denominator_bits': [1e-12, 2e-6],
    'ssim_map_bits': [4e-5, 8e-5], 'gradient_bits': [2e-5, 3e-3],
    'finite_difference': [2e-4, 2e-2],
    'differences': 'Every differing rounded bit and every outside-policy value retained, including nonfinite classifications; no pass waiver for diagnostic cases.'}
EXCLUSIONS = ['Full trainer/application parity', 'Apple execution/comparison or refusal execution',
              'Official cuda_fp16/cooperative_groups header ABI (authored device glue instead)',
              'Tensor/stream/arena/launch-wrapper execution', 'Decoupled appearance, unmasked branch, N>1 or C!=3',
              'ROI geometry/mask preparation/alpha auxiliaries', 'Invalid pointers, deliberate alias/OOB GPU execution']


def prepare_source():
    raw = {p: git('show', PIN+':'+p) for p in SOURCES}
    excerpts = []
    def record(path, token, text, first, last):
        assert text in raw[path].decode()
        excerpts.append(dict(path=path, symbol=token, text=text, start_line=first, end_line=last,
                             source_sha256=sha(raw[path]), excerpt_sha256=sha(text.encode())))
        return text
    def take(path, token, start=None, semicolon=False):
        text, first, last = function_excerpt(raw[path].decode(), token, start)
        if semicolon: text += ';'
        return record(path, token, text, first, last)
    def line(path, token):
        rows = [(i, s) for i, s in enumerate(raw[path].decode().splitlines(), 1) if token in s]
        assert len(rows) == 1, token
        i, text = rows[0]
        return record(path, token, text, i, i)
    # Cache lacks runtime headers. These types expose ONLY the operations used
    # by the verbatim bodies; half arithmetic/conversion executes CUDA PTX.
    glue = '''// Authored NVRTC device type/block glue, NOT pinned source or official headers.
#include <cuda/std/type_traits>
#include <cuda/std/cstdint>
using cuda::std::uint8_t;
namespace std { using cuda::std::is_same_v; using cuda::std::remove_cv_t; }
struct __half {
    unsigned short storage;
    __device__ __half() = default;
    __device__ explicit __half(float v) { asm("cvt.rn.f16.f32 %0, %1;" : "=h"(storage) : "f"(v)); }
    __device__ operator float() const { float v; asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(storage)); return v; }
};
namespace cg {
struct thread_block {
    __device__ uint3 group_index() const { return uint3{blockIdx.x,blockIdx.y,blockIdx.z}; }
    __device__ uint3 thread_index() const { return uint3{threadIdx.x,threadIdx.y,threadIdx.z}; }
    __device__ unsigned thread_rank() const { return (threadIdx.z*blockDim.y+threadIdx.y)*blockDim.x+threadIdx.x; }
    __device__ void sync() const { __syncthreads(); }
};
__device__ thread_block this_thread_block() { return {}; }
}
static_assert(sizeof(__half)==2 && alignof(__half)==2 && sizeof(float)==4 && sizeof(uint8_t)==1 && sizeof(size_t)==8);
'''
    parts = ['// SPDX-License-Identifier: GPL-3.0-or-later\n// Pin '+PIN, glue,
             'namespace lfs::core::warp_ops {',
             take(WARP, 'warp_reduce_sum(', 'template <typename T>'),
             take(WARP, 'block_reduce_sum(', 'template <typename T>'), '}',
             'namespace oracle_ssim {', take(SSIM, 'cGauss[11]', semicolon=True)]
    for token in ('#define BLOCK_X', '#define BLOCK_Y', '#define HALO', '#define SHARED_X',
                  '#define SHARED_Y', '#define CONV_X', '#define CONV_Y', 'constexpr float UINT8_TO_FLOAT'):
        parts.append(line(SSIM, token))
    for token in ('pixel_value(', 'mask_value(', 'get_pix_value('):
        parts.append(take(SSIM, token, 'template <typename T>'))
    parts += [take(SSIM, 'maskedFusedL1SSIMForwardCUDA(', 'template <typename TargetT>'),
              take(SSIM, 'maskedFusedL1SSIMBackwardCUDA(', 'template <typename TargetT, typename MaskT'),
              '}', 'namespace oracle_reduce {', line(REDUCE, 'constexpr float UINT8_TO_FLOAT'),
              line(SOURCES[3], 'inline constexpr float SSIM_EPSILON')]
    for token in ('target_value(', 'mask_value('):
        parts.append(take(REDUCE, token, 'template <typename T>'))
    parts += [take(REDUCE, 'masked_fused_l1_ssim_sum_kernel(', 'template <typename TargetT, typename MaskT>'),
              take(REDUCE, 'mask_sum_kernel(', 'template <typename MaskT>'),
              take(REDUCE, 'final_masked_mean_reduce_kernel(', '__global__'), '}']
    symbols = {'final': '&oracle_reduce::final_masked_mean_reduce_kernel'}
    for t in ('float', 'uint8_t'):
        symbols['forward_'+t] = '&oracle_ssim::maskedFusedL1SSIMForwardCUDA<'+t+'>'
        symbols['mask_sum_'+t] = '&oracle_reduce::mask_sum_kernel<'+t+'>'
        for m in ('float', 'uint8_t'):
            symbols['sum_'+t+'_'+m] = '&oracle_reduce::masked_fused_l1_ssim_sum_kernel<'+t+','+m+'>'
            symbols['backward_'+t+'_'+m] = '&oracle_ssim::maskedFusedL1SSIMBackwardCUDA<'+t+','+m+',true>'
    source = '\n\n'.join(parts)+'\n'
    return dict(text=source, sha256=sha(source.encode()), pinned_ref=PIN, excerpts=excerpts,
                symbols=symbols, authored_device_glue=glue, authored_device_glue_sha256=sha(glue.encode()),
                sources=[dict(path=p, sha256=sha(b), git_blob=git('rev-parse', PIN+':'+p).decode().strip()) for p,b in raw.items()],
                adaptation='All selected constants/macros/helpers/kernel bodies verbatim. Namespace assembly and explicit CUDA PTX half/thread-block glue are authored. Host allocation, dispatch, normalization reciprocal, refusal gates and canaries are authored; Tensor/trainer wrappers are NOT executed.')


def packed_bytes(values):
    b = bytes(values)
    b += b'\xa5' * (-len(b) % 4)
    return list(struct.unpack('<'+'I'*(len(b)//4), b))


def fixture_inputs():
    cases = []
    def make(name, h=4, w=7, target=0, mask=0, lam=.2, pattern='regular'):
        n = h*w
        c = {k: 0 for k in META_FIELDS}
        c.update(name=name, height=h, width=w, target_dtype=target, mask_dtype=mask,
                 lambda_bits=bits(lam), pattern=pattern, native_expectation=0,
                 input_bits=[bits(.15+((i*17)%67)/100) for i in range(3*n)],
                 target_words=[bits(.1+((i*31+3)%73)/100) for i in range(3*n)] if target==0 else
                              packed_bytes([(i*23+3)%256 for i in range(3*n)]),
                 mask_words=[bits((i%5)/4) for i in range(n)] if mask==0 else
                            packed_bytes([([0,127,128,250,251,255] if mask==1 else [0,1,0,1,1,0])[i%6] for i in range(n)]))
        cases.append(c)
        return c
    for t in (0,1):
        for m in (0,1,2):
            for l in (0,.2,1): make(f'dtypes_t{t}_m{m}_lambda{l}', target=t, mask=m, lam=l)
    for h,w in ((1,1),(1,9),(9,1),(10,10),(11,11),(13,17),(16,16),(17,17),
                (1,31),(1,32),(1,33),(1,255),(1,256),(1,257),(32,33)):
        for t in (0,1): make(f'shape_{h}x{w}_t{t}',h,w,t)
    for pattern in ('zero','tiny','roi_like','negative_positive_sum','sparse','ones','constant','all_zero'):
        for l in (0,.2,1):
            c=make(f'{pattern}_lambda{l}',13,17,lam=l,pattern=pattern);n=c['height']*c['width']
            if pattern=='zero': c['mask_words']=[0]*n
            if pattern=='tiny': c['mask_words']=[bits(1e-12)]*n
            if pattern=='roi_like': c['mask_words']=[bits((i%5)/4 if 3<=i//17<10 and 4<=i%17<14 else 0) for i in range(n)]
            if pattern=='negative_positive_sum': c['mask_words']=[bits(-.25)]+[bits(1)]*(n-1)
            if pattern=='sparse': c['mask_words']=[bits(int(i==6*17+8)) for i in range(n)]
            if pattern in ('ones','constant','all_zero'): c['mask_words']=[bits(1)]*n
            if pattern in ('constant','all_zero'):
                c['input_bits']=c['target_words']=[bits(.3 if pattern=='constant' else 0)]*(3*n)
    for t in (0,1):
        for l in (0,.2,1):
            c=make(f'equality_t{t}_lambda{l}',1,6,t,lam=l,pattern='equality');c['mask_words']=[bits(1)]*6
            if t:
                v=[0,127,128,250,251,255]*3;c['target_words']=packed_bytes(v)
                c['input_bits']=[bits(x*f32(1/255)) for x in v]
            else: c['input_bits']=c['target_words'][:]
    for l in (0,.2,1):
        c=make(f'subnormal_lambda{l}',1,6,lam=l,pattern='subnormal')
        c.update(input_bits=[1,0x80000001,0,0x80000000,0x007fffff,0x00800000]*3,
                 target_words=[0]*18,mask_words=[bits(1)]*6)
    c=make('subnormal_weights',1,6,pattern='subnormal');c['mask_words']=[1,2,0x007fffff,0x00800000,0x80000001,0]
    for field in ('input_bits','target_words','mask_words'):
        for word,name in ((0x7fc12345,'nan'),(0x7f800000,'infinity')):
            c=make(field+'_'+name,3,7,pattern='nonfinite');c[field][-1]=word;c['native_expectation']=2
    for magnitude in (32.,1024.,1e10,3.4028234663852886e38):
        c=make('finite_boundary_'+str(magnitude),11,11,pattern='finite_boundary')
        c['input_bits']=[bits(magnitude)]*363;c['target_words']=[bits(magnitude)]*363
        c['native_expectation']=3 # diagnostic: let parent inspect numerical refusal versus finite result
    c=make('weight_reduction_overflow',1,33,pattern='overflow');c['mask_words']=[0x7f7fffff]*33;c['native_expectation']=2
    c=make('negative_denominator',1,7,pattern='invalid_normalization');c['mask_words']=[bits(-1)]*7;c['native_expectation']=2
    c=make('zero_denominator_cancellation',1,1,pattern='invalid_normalization');c['mask_words']=[bits(-f32(1e-8)/3)];c['native_expectation']=3
    for perturb in (-1,0,1):
        c=make(f'fd_{perturb}',5,7,pattern='finite_difference');c['input_bits'][17]=bits(value(c['input_bits'][17])+perturb*.002)
    for name,h,w in (('empty_0x0',0,0),('empty_0x7',0,7)):
        make(name,h,w,pattern='metadata')['native_expectation']=1
    for l,name in ((-1,'negative'),(1.01,'too_large'),(math.nan,'nan')):
        c=make('lambda_'+name,lam=l,pattern='metadata');c['native_expectation']=1
    c=make('decoupled_route',pattern='metadata');c.update(route=1,native_expectation=1)
    c=make('bool_target',target=2,pattern='metadata');c['native_expectation']=1
    for c in cases:
        c['input_sha256']=sha(canonical(c))
    assert len(cases)<=256 and max(c['height']*c['width'] for c in cases)<=4096
    return cases


def remote_cases(request,C,cu,upload,download,launch,free_all):
    """Authored allocation/dispatch/gates only. No CPU tensor math/reference."""
    import hashlib,json,math,struct,time
    def fv(b): return struct.unpack('<f',struct.pack('<I',b))[0]
    def fb(v): return struct.unpack('<I',struct.pack('<f',C.c_float(v).value))[0]
    def digest(words): return hashlib.sha256(struct.pack('<'+'I'*len(words),*words)).hexdigest()
    runs,timings=[],[];guard=request['guards'];canary=request['canary'];half_canary=request['half_canary']
    for repeat in range(2):
        results=[]
        for inp in request['inputs']:
            start=time.perf_counter();c=dict(inp);h=c['height'];w=c['width'];n=h*w;buffers={}
            c.update(launches=[],wrapper_actions=[],kernel_executed=0,forward_authority=0,scalar_authority=0,gradient_authority=0,wrapper_refusal=0)
            def alloc(name,words):
                base=upload(guard+words+guard,C.c_uint32);ptr=C.c_uint64(base.value+4*len(guard))
                buffers[name]=(base,ptr,len(words),words);return ptr
            def read(name):
                _,ptr,count,_=buffers[name];return download(ptr,count,C.c_uint32) if count else []
            def execute(key,grid,block,args):
                launch(key,grid,args,block);c['launches'].append(dict(kernel=key,grid=grid,block=block))
            x=alloc('input',c['input_bits']);y=alloc('target',c['target_words']);mask=alloc('mask',c['mask_words'])
            smap=alloc('map',[canary]*n);grad=alloc('gradient',[canary]*(3*n))
            loss=alloc('loss',[canary]);denom=alloc('denominator',[canary]);temp=alloc('reduction',[canary]*2048)
            for name in ('mu','xx','xy'): alloc(name,[(half_canary<<16)|half_canary]*((3*n+1)//2))
            halfs=[buffers[name][1] for name in ('mu','xx','xy')]
            lam=fv(c['lambda_bits'])
            valid=n>0 and c['route']==0 and c['target_dtype'] in (0,1) and c['mask_dtype'] in (0,1,2) and math.isfinite(lam) and 0<=lam<=1
            if not valid:
                c['wrapper_refusal']=1;c['wrapper_actions'].append('Authored metadata gate: no CUDA launch; not a real Tensor-wrapper refusal')
            else:
                td='float' if c['target_dtype']==0 else 'uint8_t';md='float' if c['mask_dtype']==0 else 'uint8_t'
                grid=[(w+15)//16,(h+15)//16,1];block=[16,16,1]
                C1=C.c_float(C.c_float(.01).value**2);C2=C.c_float(C.c_float(.03).value**2)
                execute('forward_'+td,grid,block,[C.c_int(h),C.c_int(w),C.c_int(3),C1,C2,x,y,*halfs,smap])
                c['forward_authority']=1;c['loss_groups']=min((3*n+255)//256,1024);c['mask_groups']=min((n+255)//256,1024)
                mask_temp=C.c_uint64(temp.value+1024*4)
                execute('sum_'+td+'_'+md,[c['loss_groups'],1,1],[256,1,1],
                        [x,y,smap,mask,temp,C.c_float(lam),C.c_int(1),C.c_int(3),C.c_int(h),C.c_int(w)])
                execute('mask_sum_'+md,[c['mask_groups'],1,1],[256,1,1],[mask,mask_temp,C.c_int(h),C.c_int(w)])
                execute('final',[1,1,1],[256,1,1],[temp,mask_temp,loss,denom,C.c_int(c['loss_groups']),C.c_int(c['mask_groups']),C.c_int(3)])
                c['scalar_authority']=1
                d=fv(read('denominator')[0])
                if math.isfinite(d) and d>0:
                    inv=C.c_float(1.0/d);c['inv_denominator_bits']=fb(inv.value)
                    c['wrapper_actions'].append('Authored host read/FP32 reciprocal of actual CUDA denominator, matching pinned backward wrapper; not GPU arithmetic')
                    execute('backward_'+td+'_'+md,grid,block,[C.c_float(lam),inv,C.c_int(h),C.c_int(w),C.c_int(3),C1,C2,x,y,mask,grad,*halfs])
                    c['gradient_authority']=1
                else:
                    c['wrapper_refusal']=2;c['wrapper_actions'].append('Authored positive-finite denominator gate skips backward, as pinned host assertion; forward/scalar are actual CUDA')
            for field,name in (('ssim_map_bits','map'),('gradient_bits','gradient'),('loss_bits','loss'),('denominator_bits','denominator'),('reduction_bits','reduction')):
                c[field]=read(name)
            c['half_padding']={}
            for field,name in (('partial_mu_half','mu'),('partial_xx_half','xx'),('partial_xy_half','xy')):
                words=read(name);halves=[v for word in words for v in (word&65535,word>>16)]
                c[field]=halves[:3*n];c['half_padding'][name]=halves[3*n:]
            c['guards']={name:{'prefix':download(base,len(guard),C.c_uint32),'suffix':download(C.c_uint64(ptr.value+count*4),len(guard),C.c_uint32)} for name,(base,ptr,count,_) in buffers.items()}
            c['readonly_after']={name:read(name) for name in ('input','target','mask')}
            c['readonly_unchanged']={name:read(name)==buffers[name][3] for name in ('input','target','mask')}
            c['device_payload_sha256']={name:digest(read(name)) for name in buffers}
            c['kernel_executed']=int(bool(c['launches']))
            c['output_sha256']={field:digest(c[field]) for field in request['array_fields']}
            results.append(c);free_all();timings.append(dict(repeat=repeat+1,case=c['name'],synchronized_wall_seconds=time.perf_counter()-start))
        runs.append(results)
    blobs=[json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False).encode() for r in runs]
    return dict(runs=runs,repeat_sha256=[hashlib.sha256(b).hexdigest() for b in blobs],repeat_equal=blobs[0]==blobs[1],timings=timings,
                timing_scope='Synchronized host allocations/transfers/dispatch; not kernel benchmark')


def build_worker():
    original=inspect.getsource(previous.remote_worker)
    a=original.index('            if not cached:\n');b=original.index('            with zipfile.ZipFile(archive)',a)
    worker=original[:a]+'            if not cached:\n                raise RuntimeError("Verified cache required; downloads forbidden")\n'+original[b:]
    a=worker.index('            offset = ptx.index(".entry "');b=worker.index('        finally:\n            nv("nvrtcDestroyProgram"',a)
    worker=worker[:a]+worker[b:]
    worker=worker.replace('def launch(key, blocks, args):','def launch(key, grid, args, block):')
    old='functions[key], blocks, 1, 1, 256, 1, 1, 0, None, pointers, None)'
    assert worker.count(old)==1
    worker=worker.replace(old,'functions[key], *grid, *block, 0, None, pointers, None)')
    a=worker.index('            def l1_case(u8):');b=worker.index('        finally:\n            if module:',a)
    worker=worker[:a]+'''            result["stage"] = "kernel_execution"
            result.update(remote_cases(request,C,cu,upload,download,launch,free_all))
            result["status"] = "actual_cuda_executed_pending_local_audit"
            result["stage"] = "complete"
'''+worker[b:]
    a=worker.index('    result["not_validated"] = ');b=worker.index('    (scratch / "result.json")',a)
    worker=worker[:a]+'    result["not_validated"] = request["not_validated"]\n'+worker[b:]
    worker='import json,sys\nfrom pathlib import Path\n'+inspect.getsource(remote_cases)+'\n'+worker+'\nrequest=json.loads(Path(sys.argv[1]).read_text())\nprint(json.dumps(remote_worker(request,Path(sys.argv[1]).parent),allow_nan=False))\n'
    compile(worker,'masked-photometric-worker.py','exec')
    return worker,dict(path=str(Path(previous.__file__).relative_to(ROOT)),file_sha256=sha(Path(previous.__file__).read_bytes()),
                       original_remote_worker_sha256=sha(original.encode()),derived_worker_sha256=sha(worker.encode()),
                       changes=['Cache-only dependency refusal','Remove unrelated L1 PTX assertion','Explicit 3D grid/block launch dimensions','Replace workloads/exclusions; compiler/driver/memory helpers unchanged'])


GAUSSIAN = tuple(f32(x) for x in (.001028380123898387,.0075987582094967365,.036000773310661316,
                 .10936068743467331,.21300552785396576,.26601171493530273,.21300552785396576,
                 .10936068743467331,.036000773310661316,.0075987582094967365,.001028380123898387))


class Dual:
    """Independent raw-moment AD; no copied kernel derivative expressions."""
    def __init__(self,v,d=(0.,0.,0.)): self.v=v;self.d=d
    def __add__(self,b):
        if not isinstance(b,Dual): b=Dual(b)
        return Dual(self.v+b.v,tuple(x+y for x,y in zip(self.d,b.d)))
    __radd__=__add__
    def __neg__(self): return Dual(-self.v,tuple(-x for x in self.d))
    def __sub__(self,b): return self+-b
    def __rsub__(self,b): return -self+b
    def __mul__(self,b):
        if not isinstance(b,Dual): b=Dual(b)
        return Dual(self.v*b.v,tuple(x*b.v+self.v*y for x,y in zip(self.d,b.d)))
    __rmul__=__mul__
    def __truediv__(self,b):
        if not isinstance(b,Dual): b=Dual(b)
        return Dual(self.v/b.v,tuple((x*b.v-self.v*y)/(b.v*b.v) for x,y in zip(self.d,b.d)))


def unpack(words,count,dtype):
    return [value(b) for b in words] if dtype==0 else list(words_bytes(words)[:count])


def half_value(x):
    try: return struct.unpack('<e',struct.pack('<e',f32(x)))[0]
    except OverflowError: return math.copysign(math.inf,x)


def reference(c, perturb=None):
    """Binary64 2D stencil/scatter with AD, not a CUDA fast-math emulator."""
    h,w=c['height'],c['width'];n=h*w;lam=value(c['lambda_bits'])
    x=[value(b) for b in c['input_bits']]
    if perturb:
        i,delta=perturb;x[i]+=delta
    raw_y=unpack(c['target_words'],3*n,c['target_dtype'])
    y=[f32(v*f32(1/255)) for v in raw_y] if c['target_dtype'] else raw_y
    weight=unpack(c['mask_words'],n,c['mask_dtype'])
    if c['mask_dtype']: weight=[float(v!=0) for v in weight]
    denominator=3*math.fsum(weight)+f32(1e-8)
    result={'ssim_map_bits':[0.]*n,'gradient_bits':[0.]*(3*n),'loss_bits':[0.],'denominator_bits':[denominator]}
    exact_gradient=[0.]*(3*n);c1=f32(f32(.01)**2);c2=f32(f32(.03)**2)
    for py in range(h):
        for px in range(w):
            p=py*w+px
            neighbors=[(qy*w+qx,float(GAUSSIAN[qy-py+5])*GAUSSIAN[qx-px+5])
                       for qy in range(max(0,py-5),min(h,py+6)) for qx in range(max(0,px-5),min(w,px+6))]
            for ch in range(3):
                j=ch*n+p;mx=xx=my=yy=xy=0.
                for q,g in neighbors:
                    k=ch*n+q;a,b=x[k],y[k]
                    mx+=g*a;xx+=g*a*a;my+=g*b;yy+=g*b*b;xy+=g*a*b
                X=Dual(mx,(1,0,0));XX=Dual(xx,(0,1,0));XY=Dual(xy,(0,0,1))
                score=((2*X*my+c1)*(2*(XY-X*my)+c2))/((X*X+my*my+c1)*(XX-X*X+yy-my*my+c2))
                result['ssim_map_bits'][p]+=score.v/3
                # Real-valued extension of the contracted uint8 residual. Keep
                # rounded y separately for source equality and SSIM statistics.
                target=raw_y[j]*f32(1/255) if c['target_dtype'] else y[j]
                diff=x[j]-target
                result['loss_bits'][0]+=weight[p]*((1-lam)*abs(diff)+lam*(1-score.v))/denominator
                exact_sign=1 if diff>0 else -1 if diff<0 else 0
                source_sign=0 if x[j]==y[j] else math.copysign(1,diff)
                result['gradient_bits'][j]+=(1-lam)*source_sign*weight[p]/denominator
                exact_gradient[j]+=(1-lam)*exact_sign*weight[p]/denominator
                ds=[half_value(d) for d in score.d]
                for q,g in neighbors:
                    k=ch*n+q;scale=-lam*weight[p]/denominator*g
                    result['gradient_bits'][k]+=scale*(ds[0]+2*x[k]*ds[1]+y[k]*ds[2])
                    exact_gradient[k]+=scale*(score.d[0]+2*x[k]*score.d[1]+y[k]*score.d[2])
    return result,exact_gradient


def audit_case(c):
    errors=[]
    def check(ok,label):
        if not ok: errors.append(label)
    n=c['height']*c['width']
    check(all(side==GUARDS for g in c['guards'].values() for side in g.values()),'guard mutated')
    check(all(c['readonly_unchanged'].values()),'read-only mutation')
    for field,name in (('input_bits','input'),('target_words','target'),('mask_words','mask')):
        check(c[field]==c['readonly_after'][name],field+' mutation')
    check(all(v==[HALF_CANARY]*(n%2) for v in c['half_padding'].values()),'half tail padding mutated')
    for field in ARRAY_FIELDS: check(sha(words_bytes(c[field]))==c['output_sha256'][field],field+' hash')
    for name in ('partial_mu_half','partial_xx_half','partial_xy_half'):
        check(len(c[name])==3*n and all(0<=b<=65535 for b in c[name]),name+' shape/range')
    lg,mg=c['loss_groups'],c['mask_groups'];r=c['reduction_bits']
    check(len(r)==2048,'reduction extent')
    check(all(v==CANARY for v in r[lg:1024]+r[1024+mg:]),'unused reduction padding mutated')
    check(c['kernel_executed']==int(bool(c['launches'])),'authority')
    check(len(c['launches'])==(0 if c['wrapper_refusal']==1 else 4 if c['wrapper_refusal']==2 else 5),'launch count')
    if c['gradient_authority']==0: check(c['gradient_bits']==[CANARY]*(3*n),'skipped adjoint changed')
    actual_nonfinite={f:[i for i,b in enumerate(c[f]) if not math.isfinite(value(b))] for f in ('ssim_map_bits','gradient_bits','loss_bits','denominator_bits')}
    half_nonfinite={f:[i for i,b in enumerate(c[f]) if (b&0x7c00)==0x7c00] for f in ('partial_mu_half','partial_xx_half','partial_xy_half')}
    diagnostics=[];reference_error=None
    if c['forward_authority']:
        try:
            expected,_=reference(c)
            for field,wants in expected.items():
                if field=='gradient_bits' and not c['gradient_authority']: continue
                atol,rtol=NUMERIC_POLICY[field];different=[];outside=[];maximum=0.
                for i,(b,want) in enumerate(zip(c[field],wants)):
                    got=value(b);rb=bits(want);finite=math.isfinite(got) and math.isfinite(want)
                    item=dict(index=i,actual_bits=b,reference_rounded_bits=rb,reference_binary64=repr(want))
                    if b!=rb: different.append(item)
                    if finite:
                        error=abs(got-want);maximum=max(maximum,error);ok=error<=atol+rtol*abs(want)
                    else: ok=False # nonfinite is never a finite-policy pass
                    if not ok: outside.append(item)
                diagnostics.append(dict(field=field,rounded_bit_differences=different,outside_policy=outside,max_finite_abs_error=maximum))
        except (ValueError,OverflowError,ZeroDivisionError) as exc:
            reference_error=type(exc).__name__+': '+str(exc)
    return dict(structural_passed=not errors,structural_errors=errors,numeric=diagnostics,reference_error=reference_error,
                nonfinite_float_indices=actual_nonfinite,nonfinite_half_indices=half_nonfinite,
                numeric_policy_passed=bool(c['forward_authority']) and reference_error is None and
                not any(d['outside_policy'] for d in diagnostics) and not any(actual_nonfinite.values()) and not any(half_nonfinite.values()))


def binary_fixture(cases):
    data=bytearray(b'LFSMP001'+struct.pack('<I',len(cases)))
    for c in cases:
        name=c['name'].encode();data+=struct.pack('<I',len(name))+name
        data+=words_bytes([c[k] for k in META_FIELDS])
        for f in ARRAY_FIELDS: data+=struct.pack('<I',len(c[f]))+words_bytes(c[f])
    return bytes(data)


def fnv64(data):
    h=14695981039346656037
    for b in data: h=((h^b)*1099511628211)&0xffffffffffffffff
    return h


def generate_header(result,fixture,binary):
    constants=dict(pinned_ref=PIN,source_sha256=result['source_provenance']['sha256'],
                   fixture_path=str(fixture),fixture_sha256=sha(fixture.read_bytes()),
                   binary_path=str(binary),binary_sha256=sha(binary.read_bytes()))
    lines=['// SPDX-License-Identifier: GPL-3.0-or-later','// Actual CUDA kernel outputs; authored wrapper/type glue is documented separately.',
           '#pragma once','#include <cstdint>','#include <filesystem>','#include <fstream>','#include <stdexcept>',
           '#include <string>','#include <utility>','#include <vector>','namespace mac_masked_photometric_cuda_fixture {']
    lines += ['inline constexpr const char* '+k+' = '+json.dumps(v)+';' for k,v in constants.items()]
    lines += ['// Raw uint32 float bits / packed bytes; *_half vectors hold one raw uint16 per uint32.',
              '// Dtypes: 0 float32, 1 uint8, 2 bool. Route 0 coupled, 1 explicitly unsupported.',
              '// native_expectation: 0 ordinary, 1 metadata refusal, 2 numerical refusal, 3 boundary diagnostic.',
              '// Authorities: 0 initialized untouched canary, 1 actual CUDA kernel; reciprocal is authored host glue.',
              '// wrapper_refusal: 0 none, 1 authored metadata skip, 2 authored denominator gate; NOT observed Tensor refusal.',
              'struct Case { std::string name;', '    std::uint32_t '+', '.join(META_FIELDS)+';',
              '    std::vector<std::uint32_t> '+', '.join(ARRAY_FIELDS)+';', '};',
              'inline std::vector<Case> load(const std::filesystem::path& path) {',
              '    std::ifstream s(path,std::ios::binary); const auto size=std::filesystem::file_size(path);',
              '    if(!s || size<12 || size>32*1024*1024)throw std::runtime_error("Photometric fixture file bound");',
              '    std::vector<unsigned char> data(static_cast<std::size_t>(size));',
              '    if(!s.read(reinterpret_cast<char*>(data.data()),data.size()) || s.peek()!=std::char_traits<char>::eof())throw std::runtime_error("Photometric fixture read");',
              '    std::uint64_t hash=14695981039346656037ull;for(auto b:data)hash=(hash^b)*1099511628211ull;',
              '    // FNV is a bounded-loader corruption check, not cryptographic provenance; SHA-256 is verified offline.',
              f'    if(hash!={fnv64(binary.read_bytes())}ull)throw std::runtime_error("Photometric fixture checksum");',
              '    if(std::string(reinterpret_cast<const char*>(data.data()),8)!="LFSMP001")throw std::runtime_error("Photometric fixture magic");',
              '    std::size_t at=8;auto u32=[&](){if(data.size()-at<4)throw std::runtime_error("Truncated photometric fixture");',
              '        std::uint32_t v=std::uint32_t(data[at])|(std::uint32_t(data[at+1])<<8)|(std::uint32_t(data[at+2])<<16)|(std::uint32_t(data[at+3])<<24);at+=4;return v;};',
              '    auto count=u32();if(!count || count>256)throw std::runtime_error("Photometric fixture count");std::vector<Case> result;',
              '    for(std::uint32_t i=0;i<count;++i){Case c{};auto n=u32();if(!n || n>128 || n>data.size()-at)throw std::runtime_error("Photometric fixture name");',
              '        c.name.assign(reinterpret_cast<const char*>(data.data()+at),n);at+=n;']
    lines += ['        c.'+k+'=u32();' for k in META_FIELDS]
    lines += ['        const std::uint64_t pixels=std::uint64_t(c.height)*c.width;',
              '        if(pixels>4096 || c.target_dtype>2 || c.mask_dtype>2 || c.route>1 || c.native_expectation>3 || c.wrapper_refusal>2 || c.kernel_executed>1 || c.forward_authority>1 || c.scalar_authority>1 || c.gradient_authority>1 || c.loss_groups>1024 || c.mask_groups>1024)throw std::runtime_error("Photometric fixture metadata");',
              '        for(auto* v:{'+', '.join('&c.'+k for k in ARRAY_FIELDS)+'}){',
              '            auto n=u32();if(n>12288 || n>(data.size()-at)/4)throw std::runtime_error("Photometric fixture array");',
              '            v->resize(n);for(auto& word:*v)word=u32();}',
              '        if(c.input_bits.size()!=3*pixels || c.target_words.size()!=(c.target_dtype?((3*pixels+3)/4):3*pixels) || c.mask_words.size()!=(c.mask_dtype?((pixels+3)/4):pixels) || c.ssim_map_bits.size()!=pixels || c.gradient_bits.size()!=3*pixels || c.loss_bits.size()!=1 || c.denominator_bits.size()!=1 || c.reduction_bits.size()!=2048)throw std::runtime_error("Photometric fixture extents");',
              '        for(const auto* v:{&c.partial_mu_half,&c.partial_xx_half,&c.partial_xy_half}){',
              '            if(v->size()!=3*pixels)throw std::runtime_error("Photometric half extent");for(auto b:*v)if(b>65535)throw std::runtime_error("Photometric half range");}',
              '        result.push_back(std::move(c));}',
              '    if(at!=data.size())throw std::runtime_error("Trailing photometric fixture data");return result;',
              '}', '} // namespace mac_masked_photometric_cuda_fixture','']
    return '\n'.join(lines)


def contracts_only():
    return [dict(case=c,authority='source/API audit only; no CUDA or Apple execution',kernel_executed=False) for c in
            ('alias/view/budget refusal', 'shape/stride mismatch adapters', 'signed indexing overflow',
             'absent effective mask selects unmasked trainer branch', 'raw-rendered lambda>0 selects decoupled trainer branch',
             'native nonfinite/half-overflow refusal requires actual Apple test')]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');args=parser.parse_args()
    source=prepare_source();worker,reused=build_worker();inputs=fixture_inputs()
    if not args.run:
        print(json.dumps(dict(status='prepared_not_executed',cases=len(inputs),symbols=len(source['symbols']),source_sha256=source['sha256'],worker_sha256=sha(worker.encode()))));return 0
    if 'scanstation2' not in configured_aliases(): parser.error('Existing scanstation2 alias required')
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');output=EVIDENCE/stamp;output.mkdir(parents=True,exist_ok=False)
    packages=json.loads(previous.FIXTURE.read_text())['packages']
    assert [(p['name'],p['version'],p['sha256']) for p in packages]==list(previous.PACKAGES)
    protected=[Path(previous.__file__),HERE/'cuda_mask_reference.py',HERE/'cuda_sh_value_oracle.py',HERE/'cuda_regularization_oracle.py']
    before={str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in protected}
    request=dict(source=source,packages=packages,inputs=inputs,guards=GUARDS,canary=CANARY,half_canary=HALF_CANARY,
                 array_fields=list(ARRAY_FIELDS),numeric_policy=NUMERIC_POLICY,contracts_only=contracts_only(),not_validated=EXCLUSIONS)
    payload='WORKER='+ascii(worker)+'\nREQUEST='+ascii(request)+'\nSCRATCH_NAME='+ascii('lfs-cuda-masked-photometric-'+stamp)+'\n'+BOOTSTRAP
    for name,data in [('request.json',canonical(request)+b'\n'),('controller-at-capture.py',Path(__file__).read_bytes()),
                      ('extracted.cu',source['text'].encode()),('authored-worker.py',worker.encode()),('authored-bootstrap.py',BOOTSTRAP.encode())]:
        (output/name).write_bytes(data)
    result=dict(status='not_run',full_trainer_parity=False,apple_comparison='not_run',pinned_ref=PIN)
    try:
        result['preflight']=preflight()
        if not result['preflight']['idle_enough']: result['status']='blocked_remote_busy_or_unavailable'
        else:
            process=subprocess.run(['ssh',*SSH_OPTIONS,'scanstation2','python -c "import sys;exec(sys.stdin.read())"'],input=payload,text=True,capture_output=True,timeout=105)
            if process.returncode: result.update(status='ssh_failed',exit_code=process.returncode)
            else: result.update(json.loads(process.stdout))
        for ext,record in result.get('build',{}).get('artifacts',{}).items():
            data=base64.b64decode(record.pop('base64'));assert sha(data)==record['sha256'];(output/('compiled.'+ext)).write_bytes(data)
        if result.get('runs'):
            runs=result.pop('runs')
            for i,run in enumerate(runs,1): (output/f'run-{i}.json').write_bytes(canonical(run)+b'\n')
            result['cases']=runs[0];result['audits']=[audit_case(c) for c in runs[0]]
            structure=result['repeat_equal'] and all(a['structural_passed'] for a in result['audits'])
            numeric=all(a['numeric_policy_passed'] for c,a in zip(runs[0],result['audits']) if c['kernel_executed'])
            result.update(evidence_integrity_passed=structure,numeric_policy_passed=numeric,
                          status=('actual_cuda_repeated_numeric_discrepancies_open' if not numeric else 'actual_cuda_repeated_cpu_sanity_passed') if structure else 'actual_cuda_integrity_audit_failed')
    except (OSError,RuntimeError,ValueError,AssertionError,subprocess.TimeoutExpired) as exc:
        result.update(status='blocked_or_failed',error=dict(type=type(exc).__name__,message=str(exc)[:2000]))
    after={str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in protected}
    result.update(source_provenance=source,scaffold_provenance=reused,controller_sha256=sha(Path(__file__).read_bytes()),
                  request_sha256=sha((output/'request.json').read_bytes()),transport_payload_sha256=sha(payload.encode()),
                  preserved_scaffolds=dict(before=before,after=after,unchanged=before==after),
                  numeric_policy=NUMERIC_POLICY,contracts_only=contracts_only())
    if 'options' in result.get('build',{}): result['build']['options_sha256']=sha(canonical(result['build']['options']))
    if before!=after: result.update(status='shared_scaffold_changed_during_run',evidence_integrity_passed=False)
    fixture=output/'fixtures.json';fixture.write_bytes(canonical(result)+b'\n')
    summary={k:result.get(k) for k in ('status','repeat_equal','repeat_sha256','evidence_integrity_passed','numeric_policy_passed')}
    summary.update(fixture_path=str(fixture),fixture_sha256=sha(fixture.read_bytes()),source_sha256=source['sha256'],
                   cases=len(result.get('cases',[])),actual_kernel_cases=sum(c['kernel_executed'] for c in result.get('cases',[])),
                   launches_per_workload=sum(len(c['launches']) for c in result.get('cases',[])),full_trainer_parity=False,apple_gpu_executed=False)
    summary['numeric_discrepancy_cases']=[c['name'] for c,a in zip(result.get('cases',[]),result.get('audits',[])) if c['kernel_executed'] and not a['numeric_policy_passed']]
    if result.get('evidence_integrity_passed'):
        binary=output/'fixtures.bin';binary.write_bytes(binary_fixture(result['cases']));HEADER.write_text(generate_header(result,fixture,binary))
        summary.update(binary_path=str(binary),binary_sha256=sha(binary.read_bytes()),header_path=str(HEADER),header_sha256=sha(HEADER.read_bytes()))
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
    return 0 if result.get('evidence_integrity_passed') else 2


if __name__=='__main__': sys.exit(main())
