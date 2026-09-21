#!/usr/bin/env python3
"""Staged pinned SSI CUDA oracle. `prepare` is strictly local/offline.

`capture` requires a separately coordinated GPU slot, an exact prepared request
hash, and an explicit flag. It makes ONE idle preflight and ONE bounded attempt.
No downloads, installers, repairs, retries, or edits outside this staging tree
(except the future authorized isolated Windows TEMP capture directory).
"""
import argparse
import ast
import base64
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent
PIN = '02f40876803a2cfb78c9602be2dc05a4e433280f'
CU = 'src/training/kernels/depth_loss.cu'
HPP = 'src/training/kernels/depth_loss.hpp'
WARP = 'src/training/include/lfs/core/warp_reduce.cuh'
GUARDS = [0x4b123456, 0xcb765432, 0xdeadbeef, 0x13579bdf] # 16-byte prefix preserves double alignment
CANARY = 0x41f80000
TAIL_WORDS = 8
NO_BASELINE = 0xffffffff
META = ('height','width','weighted','anchor_present','anchor_valid','model','mode',
        'scale_bits','shift_bits','floor_bits','weight_bits','lambda_bits','qstep_bits',
        'dtype','route','native_expectation','frozen_from_index','groups',
        'kernel_executed','wrapper_refusal','stats_authority','finals_authority',
        'gradient_authority','loss_authority','clamped_qstep_bits')
ARRAYS = ('depth_bits','alpha_bits','target_bits','pixel_weight_bits','primary_partial_words',
          'primary_finals_bits','inverse_partial_words','aligned_finals_bits',
          'loss_partial_words','grad_depth_bits','grad_alpha_bits','loss_bits')
POLICY = {
 'scope':'Predeclared independent CPU sanity; not Apple/CUDA parity qualification. Never adjusted after capture.',
 'loss_bits':[3e-6,8e-5], 'grad_depth_bits':[5e-6,2e-4], 'grad_alpha_bits':[5e-6,2e-4],
 'aligned_finals_bits':[2e-6,8e-5],
 'double_partial_words':[1e-12,3e-6],
 'frozen_finite_difference':[2e-4,2e-2],
 'classification':'Finite comparisons only. Any actual/reference nonfinite is recorded, never counted as a finite-policy pass.',
 'raw_differences':'Every differing rounded bit is retained, including both binary64 words, zeros, NaNs and infinities. No diagnostic-case waiver.',
 'reference':'Independent Python binary64 objective/edge-scatter with explicit source Float32 storage boundaries; not CUDA fast-math/FMA emulation.',
 'repeat':'Exact canonical JSON/raw word equality; preserve both runs even if unequal.'}
SSH_OPTIONS = ['-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=5',
 '-o','ConnectionAttempts=1','-o','UpdateHostKeys=no','-o','ControlMaster=no','-o','ControlPath=none',
 '-o','ForwardAgent=no','-o','ClearAllForwardings=yes','-o','PermitLocalCommand=no']
EXCLUSIONS = ['Full trainer, startup projection/RANSAC, cache/sidecar or dataset mode/sign resolution',
 'Original host launch/Tensor wrappers and CUDA launch-check macros are extracted but NOT executed',
 'Apple shader/runtime execution or comparison',
 'GPU-invalid pointers, aliases, bad strides/capacities/budget exhaustion are NOT launched',
 'Source block-cap grid stride above 262144 pixels is source-audited only; bounded capture N<=4096',
 'Empty and unsupported metadata cases are authored host skips, not observed original-wrapper refusals']


def canonical(x): return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b): return hashlib.sha256(b).hexdigest()
def words_bytes(a): return struct.pack('<'+'I'*len(a),*a)
def f32(x):
    try: return struct.unpack('<f',struct.pack('<f',x))[0]
    except OverflowError: return math.copysign(math.inf,x)
def bits(x): return struct.unpack('<I',struct.pack('<f',f32(x)))[0]
def value(x): return struct.unpack('<f',struct.pack('<I',x))[0]
def double_value(a): return struct.unpack('<d',words_bytes(a))[0]
def double_words(x): return list(struct.unpack('<II',struct.pack('<d',x)))
def fnv64(b):
    h=14695981039346656037
    for v in b: h=((h^v)*1099511628211)&0xffffffffffffffff
    return h

def within(path):
    path=Path(path).resolve()
    if not path.is_relative_to(ROOT): raise ValueError('All local oracle output must stay under staging root')
    return path

def verify_inventory(directory):
    inv=json.loads((ROOT/directory/'inventory.json').read_text())
    for f in inv['files']:
        b=(ROOT/f['snapshot']).read_bytes()
        if sha(b)!=f['sha256']: raise ValueError('Frozen snapshot hash mismatch: '+f['snapshot'])
        if 'git_blob' in f and hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()!=f['git_blob']:
            raise ValueError('Git blob mismatch: '+f['path'])
    return inv

def python_function(text,name):
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)
    return ast.get_source_segment(text,node)+'\n'

def excerpt(text,token,start=None,semicolon=False):
    # Comment/string mask retains byte offsets; copied bodies stay byte-for-byte.
    code=re.sub(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
                lambda m:''.join('\n' if c=='\n' else ' ' for c in m[0]),text)
    where=code.index(token);a=code.rfind(start,0,where) if start else code.rfind('\n',0,where)+1
    if a<0: raise ValueError('Excerpt start not found')
    i=code.index('{',where);depth=1;j=i+1
    while depth:
        if code[j]=='{':depth+=1
        if code[j]=='}':depth-=1
        j+=1
    if semicolon:
        if text[j]!=';': raise ValueError('Expected source semicolon')
        j+=1
    return text[a:j],text[:a].count('\n')+1,text[:j].count('\n')+1

def prepare_source():
    inv=verify_inventory('sources');assert inv['pin']==PIN
    raw={e['path']:(ROOT/e['snapshot']).read_text() for e in inv['files']};records=[]
    def record(path,symbol,text,first,last,compiled=True):
        assert text in raw[path]
        records.append(dict(path=path,symbol=symbol,text=text,start_line=first,end_line=last,
             source_sha256=sha(raw[path].encode()),excerpt_sha256=sha(text.encode()),compiled=compiled))
        return text
    def take(path,token,start=None,semicolon=False,compiled=True):
        text,a,b=excerpt(raw[path],token,start,semicolon)
        return record(path,token,text,a,b,compiled)
    def line(path,token):
        rows=[(i,s) for i,s in enumerate(raw[path].splitlines(),1) if token in s]
        assert len(rows)==1,token
        i,text=rows[0];return record(path,token,text,i,i)
    glue='''// Authored namespace/type glue only; not pinned source or original host wrapper execution.
#include <cuda/std/cstdint>
static_assert(sizeof(float)==4 && sizeof(double)==8 && sizeof(size_t)==8);
static_assert(alignof(double)==8);
'''
    parts=['// SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors\n// SPDX-License-Identifier: GPL-3.0-or-later\n// Pin '+PIN,glue,
           'namespace lfs::core::warp_ops {',take(WARP,'warp_reduce_sum(','template <typename T>'),
           take(WARP,'block_reduce_sum(','template <typename T>'),'}','namespace lfs::training::kernels {',
           take(HPP,'namespace depth_loss_slots')]
    for name in ('kDepthLossFloorFraction','kDepthLossMinAlpha','kDepthLossResidualScale'):
        parts.append(line(HPP,'constexpr float '+name+' ='))
    parts+=['namespace {','namespace slots = depth_loss_slots;']
    for token in ('constexpr int kThreadsPerBlock','constexpr size_t kMaxBlocks','constexpr float kMinFloorAbs',
                  'constexpr double kMinVariance','constexpr int kPrimaryStatCount','constexpr int kInverseStatCount','constexpr int kLossStatCount'):
        parts.append(line(CU,token))
    for token in ('sign_of(','robust_rho(','robust_psi(','deadband_signed_residual(','pixel_active('):
        parts.append(take(CU,token,'__device__'))
    parts+=[take(CU,'load_pixel_weight(','template <bool Weighted>'),
            take(CU,'reduce_and_store(','template <int N>'),take(CU,'reduce_block_partials(','template <int N>')]
    for name,start in [('depth_loss_stats_primary_kernel','template <bool Weighted>'),
                       ('depth_loss_finalize_primary_kernel','__global__'),
                       ('depth_loss_stats_inverse_kernel','template <bool Weighted>'),
                       ('depth_loss_finalize_alignment_kernel','__global__')]:
        parts.append(take(CU,name+'(',start))
    parts+=[take(CU,'struct PixelSample',semicolon=True),take(CU,'load_sample(','template <bool Weighted>'),
            take(CU,'depth_loss_grad_kernel(','template <bool Weighted>'),
            take(CU,'depth_loss_finalize_loss_kernel(','__global__'),'}','}']
    # Retain exact host/control/fitting authority, without falsely compiling it
    # as a device body. No stubbed Tensor/CUDA host API substitutes are supplied.
    for name,start in [('depth_loss_block_count(',None),('depth_loss_partial_count(',None),
        ('launch_depth_loss_impl(','template <bool Weighted>'),('void launch_depth_loss(',None),
        ('ransac_affine_fit(',None),('fit_depth_anchor_from_samples(',None)]:
        take(CU,name,start,compiled=False)
    symbols={}
    for weight in (False,True):
        for key,name in [('primary','depth_loss_stats_primary_kernel'),('inverse','depth_loss_stats_inverse_kernel'),('gradient','depth_loss_grad_kernel')]:
            symbols[key+('_weighted' if weight else '_unweighted')]='&lfs::training::kernels::'+name+'<'+str(weight).lower()+'>'
    for key,name in [('primary_reduce','depth_loss_finalize_primary_kernel'),('alignment','depth_loss_finalize_alignment_kernel'),('loss_reduce','depth_loss_finalize_loss_kernel')]:
        symbols[key]='&lfs::training::kernels::'+name
    text='\n\n'.join(parts)+'\n'
    return dict(pinned_ref=PIN,text=text,sha256=sha(text.encode()),excerpts=records,symbols=symbols,
                sources=inv['files'],authored_device_glue=glue,authored_device_glue_sha256=sha(glue.encode()),
                authority='Verbatim six kernel bodies, constants, structs and reduction helpers. Namespace/include/static-assert glue authored. Host wrappers retained as unexecuted excerpts; Python dispatch is authored.')


def fixture_inputs():
    out=[]
    def make(name,h=3,w=7,model=0,weighted=True,route=0,pattern='ordinary'):
        n=h*w;c={x:0 for x in META}
        c.update(name=name,height=h,width=w,weighted=int(weighted),anchor_present=1,anchor_valid=1,model=model,mode=model+1,
             scale_bits=bits(.3 if model==0 else .8),shift_bits=bits(.2),floor_bits=bits(.12),weight_bits=bits(.7),lambda_bits=bits(1),
             qstep_bits=bits(1/255),dtype=0,route=route,native_expectation=0,frozen_from_index=NO_BASELINE,
             depth_bits=[],alpha_bits=[],target_bits=[],pixel_weight_bits=[],pattern=pattern)
        for i in range(n):
            a=f32(.25+.11*(i%6));c['alpha_bits'].append(bits(a));c['depth_bits'].append(bits(a*f32(.4+.17*(i%13))))
            c['target_bits'].append(bits(.3+.07*((i*7)%17)));c['pixel_weight_bits'].append(bits(.2+.13*(i%9)))
        out.append(c);return c
    for model in (0,1):
        for weighted in (False,True):
            for h,w in ((1,1),(1,31),(32,1),(1,33),(15,17),(16,16),(1,257),(17,19),(32,33)):
                c=make(f'm{model}_w{int(weighted)}_{h}x{w}',h,w,model,weighted)
                if h==1 and w==31:c['mode']=0
        for q in (0,1/65535,-1,.5,1000):
            c=make(f'm{model}_q{q}',model=model);c['qstep_bits']=bits(q)
        for lam in (0,.2,1):
            c=make(f'm{model}_lambda{lam}',model=model);c['lambda_bits']=bits(lam)
        for pattern in ('roi','zero_roi','sparse_roi','weights_over_one','negative_weights','nonfinite_weights',
                        'negative_scale','fit_nonpositive','raw_negative','alpha_threshold','zero_prior','flat_p','equality',
                        'absent_anchor','invalid_anchor','floor_zero','floor_negative','scale_nan','shift_inf','zero_loss'):
            c=make(f'm{model}_{pattern}',model=model,pattern=pattern);n=c['height']*c['width']
            if pattern=='roi': c['pixel_weight_bits']=[bits((i%3)/2 if i//7==1 and 1<=i%7<6 else 0) for i in range(n)]
            if pattern=='zero_roi': c['pixel_weight_bits']=[0]*n
            if pattern=='sparse_roi': c['pixel_weight_bits']=[bits(i==10) for i in range(n)]
            if pattern=='weights_over_one': c['pixel_weight_bits']=[bits(2.5)]*n
            if pattern=='negative_weights': c['pixel_weight_bits']=[bits(-1 if i%3==0 else 1) for i in range(n)]
            if pattern=='nonfinite_weights': c['pixel_weight_bits'][:6]=[0x7fc12345,0x7f800000,0xff800000,0,0x80000000,bits(-1)]
            if pattern=='negative_scale': c.update(scale_bits=bits(-.3),shift_bits=bits(1))
            if pattern=='fit_nonpositive': c.update(scale_bits=0,shift_bits=bits(-1))
            if pattern=='raw_negative': c['depth_bits'][:4]=[bits(-1),0,0x80000000,bits(-1e-8)]
            if pattern=='alpha_threshold':
                a=bits(.001);c['alpha_bits'][:7]=[a-1,a,a+1,0,0x80000000,0x7fc12345,0x7f800000]
            if pattern=='zero_prior': c['target_bits']=[0]*n
            if pattern in ('flat_p','equality'):
                c['alpha_bits']=[bits(1)]*n;c['depth_bits']=[bits(1)]*n;c['pixel_weight_bits']=[bits(1)]*n
                if pattern=='equality':c.update(scale_bits=0,shift_bits=bits(1/f32(1+.12)) if model==0 else bits(1))
            if pattern=='absent_anchor':c['anchor_present']=0
            if pattern=='invalid_anchor':c['anchor_valid']=0
            if pattern=='floor_zero':c['floor_bits']=0
            if pattern=='floor_negative':c['floor_bits']=bits(-1)
            if pattern=='scale_nan':c['scale_bits']=0x7fc12345
            if pattern=='shift_inf':c['shift_bits']=0x7f800000
            if pattern=='zero_loss':c['weight_bits']=0
    for field in ('depth_bits','alpha_bits','target_bits'):
        for word,label in ((0x7fc12345,'nan'),(0x7f800000,'posinf'),(0xff800000,'neginf')):
            c=make(field+'_'+label,pattern='invalid_pixel');c[field][0]=word
    for pattern in ('subnormal_depth','subnormal_prior','subnormal_weight','sum_alpha_overflow','expected_depth_overflow',
                    'fit_overflow','huge_residual','tiny_floor','floor_inf','floor_nan','nan_quantization','negative_lambda','negative_loss'):
        c=make(pattern,pattern=pattern);c['native_expectation']=2
        if pattern=='subnormal_depth':c['depth_bits'][:6]=[1,0x80000001,0x007fffff,0x00800000,0,0x80000000];c['native_expectation']=3
        if pattern=='subnormal_prior':c['target_bits'][:6]=[1,0x80000001,0x007fffff,0x00800000,0,0x80000000];c['native_expectation']=3
        if pattern=='subnormal_weight':c['pixel_weight_bits']=[1,2,0x007fffff,0x00800000,0,0x80000001,bits(1)]*3;c['native_expectation']=3
        if pattern=='sum_alpha_overflow':c['alpha_bits']=[0x7f7fffff]*21;c['pixel_weight_bits']=[bits(2)]*21
        if pattern=='expected_depth_overflow':c['depth_bits'][0]=0x7f7fffff;c['alpha_bits'][0]=bits(.002)
        if pattern=='fit_overflow':c['scale_bits']=0x7f7fffff;c['target_bits']=[bits(2)]*21
        if pattern=='huge_residual':c.update(scale_bits=bits(1e30),floor_bits=bits(1e-30))
        if pattern=='tiny_floor':c['floor_bits']=1;c['depth_bits'][0]=0
        if pattern=='floor_inf':c['floor_bits']=0x7f800000
        if pattern=='floor_nan':c['floor_bits']=0x7fc12345
        if pattern=='nan_quantization':c['qstep_bits']=0x7fc12345
        if pattern=='negative_lambda':c['lambda_bits']=bits(-1)
        if pattern=='negative_loss':c['weight_bits']=bits(-1)
    # Exact dyadic residual == deadband, with immediate float neighbors.
    for model in (0,1):
        for side in (-1,0,1):
            c=make(f'deadband_m{model}_{side}',1,3,model,False,pattern='deadband')
            c.update(scale_bits=bits(1),shift_bits=0,floor_bits=bits(.5),qstep_bits=bits(.5 if model==0 else 1))
            c['alpha_bits']=[bits(1)]*3;c['depth_bits']=[bits(1.5)+side,bits(3.5),bits(7.5)]
            c['target_bits']=[bits(.25 if model==0 else 3.5)]*3
    # A baseline plus two fixed-finals gradient-only evaluations. Final state is
    # copied from the actual baseline capture; no CPU normalizer substitutes.
    base_index=len(out);base=make('detachment_baseline',3,5,1,True,pattern='detachment')
    base['qstep_bits']=0
    for side in (-1,1):
        c=json.loads(json.dumps(base));c.update(name=f'detached_depth_fd_{side}',route=1,frozen_from_index=base_index,native_expectation=3)
        c['depth_bits'][7]=bits(value(c['depth_bits'][7])+side*.0005);out.append(c)
    for name,h,w,dtype,route in [('empty_0x0',0,0,0,0),('empty_0x7',0,7,0,0),('unsupported_uint8',3,7,1,0),
                                ('unsupported_half',3,7,2,0),('unsupported_layout',3,7,0,2)]:
        c=make(name,h,w,route=route,pattern='metadata_only');c.update(dtype=dtype,native_expectation=1)
    assert len(out)<=256 and max(c['height']*c['width'] for c in out)<=4096
    for c in out:c['input_sha256']=sha(canonical(c))
    return out


def contracts_only():
    return [dict(case=x,authority='Unexecuted original-wrapper/native contract audit only',kernel_executed=False) for x in
      ('Native output/input and disjoint-view alias rejection','Native shape/stride/capacity/index/budget refusal preservation',
       'Source original host launch-wrapper empty grid behavior (not safely executed)',
       'Source startup projection/RANSAC and sidecars','Dataset auto mode and majority sign filtering',
       'Native finite-overflow refusal versus actual CUDA nonfinite output')]


def build_worker():
    inv=verify_inventory('reviewed')
    path=ROOT/'reviewed/cuda_runtime_oracle.py';original=python_function(path.read_text(),'remote_worker')
    a=original.index('            if not cached:\n');b=original.index('            with zipfile.ZipFile(archive)',a)
    worker=original[:a]+'            if not cached:\n                raise RuntimeError("Verified cache required; downloads forbidden")\n'+original[b:]
    a=worker.index('            offset = ptx.index(".entry "');b=worker.index('        finally:\n            nv("nvrtcDestroyProgram"',a)
    worker=worker[:a]+worker[b:]
    a=worker.index('            def l1_case(u8):');b=worker.index('        finally:\n            if module:',a)
    worker=worker[:a]+'''            result["stage"] = "kernel_execution"
            result.update(remote_cases(request,C,cu,upload,download,launch,free_all,scratch))
            result["status"] = "actual_cuda_executed_pending_offline_audit"
            result["stage"] = "complete"
'''+worker[b:]
    a=worker.index('    result["not_validated"] = ');b=worker.index('    (scratch / "result.json")',a)
    worker=worker[:a]+'    result["not_validated"] = request["not_validated"]\n'+worker[b:]
    # Raw partial runs survive a diagnosed mid-capture failure and are returned
    # even if the outer reviewed worker catches the exception.
    marker='    (scratch / "result.json").write_text'
    at=worker.index(marker)
    worker=worker[:at]+'''    progress = scratch / "partial-observations.json"
    if progress.is_file() and "runs" not in result:
        result["partial_observations"] = json.loads(progress.read_text())
'''+worker[at:]
    helper=(ROOT/'remote_workload.py').read_text()
    assembled='import json,sys\nfrom pathlib import Path\n'+helper+'\n'+worker+'''
request_path=Path(sys.argv[1])
request=json.loads(request_path.read_text())
print(json.dumps(remote_worker(request,request_path.parent),allow_nan=False))
'''
    compile(assembled,'authored-worker.py','exec')
    return assembled,dict(snapshot=str(path.relative_to(ROOT)),snapshot_sha256=sha(path.read_bytes()),
          original_function_sha256=sha(original.encode()),worker_sha256=sha(assembled.encode()),
          changes=['Cache miss refuses; download body removed','Remove unrelated uint8 L1 PTX assertion',
                   'Replace workloads only; retain compiler/driver/memory/launch machinery','Retain partial observations on failure'],
          reviewed_inventory_sha256=sha(canonical(inv)))


def bootstrap_source():
    # Reviewed isolation route, with timeout/progress preservation added. Does
    # not touch installers, parity-toolchain, old evidence or active processes.
    return '''import hashlib,json,pathlib,shutil,subprocess,sys,tempfile
scratch=pathlib.Path(tempfile.gettempdir())/SCRATCH_NAME
scratch.mkdir(exist_ok=False)
cache=pathlib.Path(tempfile.gettempdir())/'lfs-cuda-runtime-oracle-12.8.93-02f40876803a'
result={}
try:
 for p in REQUEST['packages']:
  archive=cache/p['filename']
  if not archive.is_file() or archive.stat().st_size!=p['size'] or hashlib.sha256(archive.read_bytes()).hexdigest()!=p['sha256']:
   raise RuntimeError('Verified cached wheel missing or changed; no downloads permitted')
  shutil.copyfile(archive,scratch/p['filename'])
 (scratch/'worker.py').write_text(WORKER)
 (scratch/'request.json').write_text(json.dumps(REQUEST,sort_keys=True,separators=(',',':'),allow_nan=False)+'\\n')
 proc=subprocess.run([sys.executable,'-B',str(scratch/'worker.py'),str(scratch/'request.json')],capture_output=True,text=True,timeout=90)
 (scratch/'worker.stdout').write_text(proc.stdout)
 (scratch/'worker.stderr').write_text(proc.stderr)
 if proc.returncode:
  result={'status':'remote_worker_failed','exit_code':proc.returncode,'stderr_tail':proc.stderr[-6000:],'stdout_tail':proc.stdout[-2000:]}
 else:result=json.loads(proc.stdout)
except subprocess.TimeoutExpired:
 result={'status':'remote_worker_timeout','timeout_seconds':90}
except Exception as e:
 result={'status':'blocked_or_failed','error_type':type(e).__name__,'error':str(e)}
if 'runs' not in result and (scratch/'partial-observations.json').is_file():
 result['partial_observations']=json.loads((scratch/'partial-observations.json').read_text())
result['scratch']=str(scratch)
result['supervisor_child_completed']=result.get('status') not in ('remote_worker_timeout',)
result['supervisor_child_timeout_killed']=result.get('status')=='remote_worker_timeout'
(scratch/'supervisor-result.json').write_text(json.dumps(result,allow_nan=False))
print(json.dumps(result,allow_nan=False))
'''


def manifest(directory):
    files={str(p.relative_to(directory)):sha(p.read_bytes()) for p in sorted(directory.rglob('*')) if p.is_file() and p.name!='manifest.json'}
    (directory/'manifest.json').write_bytes(canonical({'files':files})+b'\n')

def verify_prepared(path):
    path=within(path)
    for name,digest in json.loads((path/'manifest.json').read_text())['files'].items():
        p=(path/name).resolve()
        if not p.is_relative_to(path) or sha(p.read_bytes())!=digest:raise ValueError('Prepared artifact changed: '+name)
    request=json.loads((path/'request.json').read_text())
    if request['source']['pinned_ref']!=PIN:raise ValueError('Wrong pin')
    return request

def prepare():
    source=prepare_source();worker,scaffold=build_worker();cases=fixture_inputs()
    packages=json.loads((ROOT/'reviewed/cached-packages.json').read_text())
    expected=[('nvidia-cuda-nvrtc-cu12','12.8.93','7a4b6b2904850fe78e0bd179c4b655c404d4bb799ef03ddc60804247099ae909'),
              ('nvidia-cuda-cccl-cu12','12.8.90','33c87915430299b024f5c1426e757dd24ba497094caae7a6c3398b81d921e3ec')]
    assert [(p['name'],p['version'],p['sha256']) for p in packages]==expected
    request=dict(source=source,packages=packages,inputs=cases,guards=GUARDS,canary=CANARY,tail_words=TAIL_WORDS,
                 array_fields=list(ARRAYS),numeric_policy=POLICY,contracts_only=contracts_only(),not_validated=EXCLUSIONS,
                 bounds={'cases':256,'pixels':4096,'repeats':2,'remote_process_seconds':90,'maximum_owned_device_bytes':160000})
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder=ROOT/'prepared'/stamp;folder.mkdir(parents=True,exist_ok=False)
    for name,data in [('request.json',canonical(request)+b'\n'),('source-provenance.json',canonical(source)+b'\n'),
                     ('extracted.cu',source['text'].encode()),('authored-worker.py',worker.encode()),
                     ('authored-bootstrap.py',bootstrap_source().encode()),('scaffold-provenance.json',canonical(scaffold)+b'\n'),
                     ('controller-at-prepare.py',Path(__file__).read_bytes()),('remote-workload-at-prepare.py',(ROOT/'remote_workload.py').read_bytes()),
                     ('numeric-policy.json',canonical(POLICY)+b'\n')]: (folder/name).write_bytes(data)
    launches=sum(0 if c['height']*c['width']==0 or c['dtype']!=0 or c['route']>1 else 2 if c['route']==1 else 6 for c in cases)
    summary=dict(status='READY_FOR_CUDA_CAPTURE_NOT_EXECUTED',prepared=str(folder),request_sha256=sha((folder/'request.json').read_bytes()),
                 source_sha256=source['sha256'],worker_sha256=sha(worker.encode()),cases=len(cases),launches_per_repeat=launches,repeats=2,
                 device_payload_bound_bytes=160000,preflight_seconds=12,remote_worker_seconds=90,ssh_attempt_seconds=105,
                 expected_gpu_slot_seconds=120,downloads_bytes=0,cached_wheel_copy_bytes=sum(p['size'] for p in packages),
                 projected_remote_scratch_bound_bytes=600000000,projected_result_transport_bound_bytes=32000000,
                 cuda_executed=False,apple_executed=False)
    (folder/'preparation-summary.json').write_bytes(canonical(summary)+b'\n');manifest(folder)
    print(json.dumps(summary,indent=2));return folder

# The following is TEST/AUDIT-ONLY. It is never shipped to the remote worker.
def div(a,b):
    if math.isnan(a) or math.isnan(b):return math.nan
    if b==0:return math.nan if a==0 else math.copysign(math.inf,a)*math.copysign(1.,b)
    return a/b

def fm(a,b):
    if math.isnan(a):return b
    if math.isnan(b):return a
    return max(a,b)

def band(r,d):
    excess=abs(r)-d
    return (1 if r>0 else -1 if r<0 else 0)*excess if excess>0 else 0.

def robust(x):
    x2=f32(x*x);den=f32(1+x2)
    return f32(div(f32(.5*x2),den)),f32(div(x,f32(den*den)))

def block_partials(values,g):
    # Independent lane array reduction using the source's public 256/32 xor
    # grouping. Native Python binary64, not the staged Slang software helpers.
    output=[]
    for group in range(g):
        lanes=[0.]*256
        for lane in range(256):
            for i in range(group*256+lane,len(values),g*256):lanes[lane]+=values[i]
        for stride in (16,8,4,2,1):lanes=[v+lanes[i^stride] for i,v in enumerate(lanes)]
        warp=[lanes[i*32] if i<8 else 0. for i in range(32)]
        for stride in (16,8,4,2,1):warp=[v+warp[i^stride] for i,v in enumerate(warp)]
        output.append(warp[0])
    return output

def reduce_partials(parts):return block_partials(parts,1)[0]

def reference(c,frozen=None):
    n=c['height']*c['width'];g=min((n+255)//256,1024)
    raw,a,t,w=([value(x) for x in c[k]] for k in ('depth_bits','alpha_bits','target_bits','pixel_weight_bits'))
    if not c['weighted']:w=[1.]*n
    else:w=[x if math.isfinite(x) and x>0 else 0. for x in w]
    eligible=[t[i]>0 and a[i]>.0010000000474974513 and all(math.isfinite(v) for v in (t[i],raw[i],a[i])) and w[i]>0 for i in range(n)]
    wa64=[a[i]*w[i] if eligible[i] else 0. for i in range(n)]
    e=[f32(div(max(raw[i],0.),a[i])) if eligible[i] else 0. for i in range(n)]
    primary=[block_partials(x,g) for x in (wa64,[wa64[i]*e[i] if eligible[i] else 0 for i in range(n)],[float(v) for v in eligible])]
    sums=[reduce_partials(x) for x in primary];A=sums[0]
    f=[value(CANARY)]*10;f[0]=float(A>0);f[8]=f32(div(sums[1],A)) if A>0 else 0.
    f[4]=fm(f32(1e-8),f32(f32(.05)*f[8]));f[6]=f32(A);f[7]=f32(sums[2]);pf=f[:]
    present=bool(c['anchor_present'] and c['anchor_valid'])
    model=c['model'] if present else 0
    scale=value(c['scale_bits']) if present else 0.;shift=value(c['shift_bits']) if present else 0.
    floor=value(c['floor_bits']) if present else 0.;inverse_floor=floor if floor>0 else f[4]
    p=[f32(div(1.,f32(e[i]+inverse_floor))) if eligible[i] else 0. for i in range(n)]
    inverse=[block_partials([wa64[i]*p[i] if eligible[i] else 0. for i in range(n)],g),
             block_partials([(wa64[i]*p[i])*p[i] if eligible[i] else 0. for i in range(n)],g),primary[2][:]]
    valid=A>0 and floor>0 and math.isfinite(scale) and math.isfinite(shift)
    sigma=invnorm=0.
    if valid:
        sp,sp2=reduce_partials(inverse[0]),reduce_partials(inverse[1]);mean=div(sp,f[6])
        variance=fm(div(sp2,f[6])-mean*mean,0.)
        sigma=f32(math.sqrt(fm(variance,1e-20)));invnorm=f32(div(1.,f[6]));f[4]=floor
    f[0]=float(valid);f[1]=float(model);f[2]=scale;f[3]=shift;f[5]=invnorm;f[9]=sigma
    if frozen is not None:
        f=[value(x) for x in frozen];valid=f[0]>.5;model=int(f[1]);scale=f[2];shift=f[3];floor=f[4]
        p=[f32(div(1.,f32(e[i]+floor))) if eligible[i] else 0. for i in range(n)]
        primary=[[double_value([CANARY,CANARY])]*g for _ in range(3)]
        inverse=[x[:] for x in primary];pf=[value(CANARY)]*10
    q=fm(value(c['qstep_bits']),0.);half=f32(f32(.5*q)*abs(scale))
    inv=f32(div(1.,f32(2*f[9]))) if valid and f[9]>0 else 0.
    active=[False]*n;wa=[0.]*n;d=[0.]*n;delta=[0.]*n
    if valid:
        for i in range(n):
            if not eligible[i]:continue
            fit=f32(f32(scale*t[i])+shift)
            if not fit>0:continue
            active[i]=True;wa[i]=f32(a[i]*w[i])
            d[i]=min(fit,f32(div(1.,floor))) if model==0 else f32(div(1.,f32(fit+floor)))
            delta[i]=half if model==0 else f32(f32(half*d[i])*d[i])
    gp=[0.]*n;points=[0.]*n;edges=[0.]*n;lam=value(c['lambda_bits']);weight=value(c['weight_bits'])
    for i in range(n):
        if not active[i]:continue
        x=f32(band(f32(p[i]-d[i]),delta[i])*inv)
        if x!=0:
            rho,psi=robust(x);points[i]=wa[i]*rho;gp[i]+=f32(f32(wa[i]*psi)*inv)
        # Each edge scatters to both endpoints, independently from CUDA's
        # four-neighbor gather and subtraction order.
        for j in (i+1 if i%c['width']+1<c['width'] else n,i+c['width'] if i//c['width']+1<c['height'] else n):
            if j>=n or not active[j]:continue
            h=f32(f32(p[j]-p[i])-f32(d[j]-d[i]));xh=f32(band(h,f32(delta[i]+delta[j]))*inv)
            if xh!=0:
                w2=min(wa[i],wa[j]);rho,psi=robust(xh);edges[i]+=w2*rho
                v=f32(f32(f32(lam*w2)*psi)*inv);gp[i]-=v;gp[j]+=v
    loss_parts=[block_partials(points,g),block_partials(edges,g),primary[2][:]]
    loss=f32(f32(weight*f[5])*f32(reduce_partials(loss_parts[0])+lam*reduce_partials(loss_parts[1]))) if valid else 0.
    gd=[0.]*n;ga=[0.]*n
    for i in range(n):
        if active[i] and gp[i]!=0:
            v=f32(f32(f32(weight*f[5])*f32(gp[i]))*f32(-p[i]*p[i]))
            gd[i]=f32(div(v,a[i]));ga[i]=f32(div(f32(-v*e[i]),a[i]))
    return dict(primary_partial_words=sum(primary,[]),primary_finals_bits=pf,
                inverse_partial_words=sum(inverse,[]),aligned_finals_bits=f,
                loss_partial_words=sum(loss_parts,[]),grad_depth_bits=gd,grad_alpha_bits=ga,loss_bits=[loss])


def reference_values(c,frozen=None):
    # Keep a plain dict return at the public audit boundary.
    return reference(c,frozen)

def frozen_objective(c,finals,depth=None,alpha=None):
    raw=[value(x) for x in c['depth_bits']];aa=[value(x) for x in c['alpha_bits']]
    target=[value(x) for x in c['target_bits']];ww=[value(x) for x in c['pixel_weight_bits']]
    d0=raw if depth is None else depth;a0=aa if alpha is None else alpha
    f=[value(x) for x in finals]
    if f[0]<=.5:return 0.
    n=len(raw);active=[];wa=[];p=[];mapped=[];delta=[]
    q=fm(value(c['qstep_bits']),0.);half=.5*q*abs(f[2]);inv=1/(2*f[9])
    for i in range(n):
        w=ww[i] if c['weighted'] else 1.
        ok=target[i]>0 and aa[i]>f32(.001) and all(math.isfinite(v) for v in (target[i],aa[i],raw[i],w)) and w>0
        fit=f[2]*target[i]+f[3];ok=ok and fit>0;active.append(ok)
        wa.append(f32(aa[i]*w) if ok else 0.);p.append(1/(d0[i]/a0[i]+f[4]) if ok else 0.)
        y=min(fit,1/f[4]) if int(f[1])==0 else 1/(fit+f[4]);mapped.append(y)
        delta.append(half if int(f[1])==0 else half*y*y)
    def rho(res,corridor):
        z=max(abs(res)-corridor,0)*inv;return .5*z*z/(1+z*z)
    total=0.
    for i in range(n):
        if not active[i]:continue
        total+=wa[i]*rho(p[i]-mapped[i],delta[i])
        for j in (i+1 if i%c['width']+1<c['width'] else n,i+c['width'] if i//c['width']+1<c['height'] else n):
            if j<n and active[j]:total+=value(c['lambda_bits'])*min(wa[i],wa[j])*rho((p[j]-p[i])-(mapped[j]-mapped[i]),delta[i]+delta[j])
    return value(c['weight_bits'])*f[5]*total


def audit_case(c):
    errors=[]
    def check(ok,message):
        if not ok:errors.append(message)
    n=c['height']*c['width'];g=c['groups']
    check(g==min((n+255)//256,1024),'groups')
    check(all(x==GUARDS for guard in c['guards'].values() for x in guard.values()),'guard mutation')
    check(c['padding_words']==[CANARY]*TAIL_WORDS,'workspace padding mutation')
    for name,field in [('depth','depth_bits'),('alpha','alpha_bits'),('target','target_bits'),('pixel_weight','pixel_weight_bits')]:
        check(c['readonly_after'][name]==c[field],name+' mutation')
    for field in ARRAYS:check(sha(words_bytes(c[field]))==c['output_sha256'][field],field+' hash')
    check(len(c['launches'])==(0 if c['wrapper_refusal'] else 2 if c['route']==1 else 6),'launch count')
    check(c['kernel_executed']==int(bool(c['launches'])),'kernel authority')
    if c['stats_authority']:
        for field in ('inverse_partial_words','loss_partial_words'):
            check(c[field][4*g:]==c['primary_partial_words'][4*g:],'unchanged third partial plane '+field)
        for i in (1,2,3,5,9):check(c['primary_finals_bits'][i]==CANARY,'unwritten primary diagnostic')
    else:
        check(c['primary_partial_words']==[CANARY]*(6*g),'unexecuted primary partial canary')
        check(c['inverse_partial_words']==[CANARY]*(6*g),'unexecuted inverse partial canary')
        check(c['primary_finals_bits']==[CANARY]*10,'unexecuted primary finals canary')
        check(c['loss_partial_words'][4*g:]==[CANARY]*(2*g),'unwritten frozen loss third plane')
    if not c['gradient_authority']:
        check(c['grad_depth_bits']==[CANARY]*n and c['grad_alpha_bits']==[CANARY]*n,'unexecuted adjoint canary')
        check(c['loss_bits']==[CANARY],'unexecuted scalar canary')
    diagnostics=[];reference_error=None
    if c['kernel_executed']:
        try:
            refs=reference_values(c,c['aligned_finals_bits'] if c['route']==1 else None)
            for field,wants in refs.items():
                is_double=field.endswith('_words');width=2 if is_double else 1
                tol=POLICY['double_partial_words' if is_double else 'aligned_finals_bits' if field=='primary_finals_bits' else field]
                actual=[double_value(c[field][i:i+2]) for i in range(0,len(c[field]),2)] if is_double else [value(x) for x in c[field]]
                different=[];outside=[];maximum=0.
                for i,(got,want) in enumerate(zip(actual,wants)):
                    rb=double_words(want) if is_double else [bits(want)];ab=c[field][width*i:width*(i+1)]
                    item=dict(index=i,actual_words=ab,reference_rounded_words=rb,reference_binary64=repr(want))
                    if ab!=rb:different.append(item)
                    finite=math.isfinite(got) and math.isfinite(want)
                    if finite:
                        error=abs(got-want);maximum=max(maximum,error);ok=error<=tol[0]+tol[1]*abs(want)
                    else:ok=False
                    if not ok:outside.append(item)
                diagnostics.append(dict(field=field,rounded_bit_differences=different,outside_policy=outside,max_finite_abs_error=maximum))
        except (ValueError,OverflowError,ZeroDivisionError) as exc:reference_error=type(exc).__name__+': '+str(exc)
    nonfinite={field:[i for i,x in enumerate(c[field]) if not math.isfinite(value(x))]
               for field in ('aligned_finals_bits','grad_depth_bits','grad_alpha_bits','loss_bits')}
    return dict(structural_passed=not errors,structural_errors=errors,numeric=diagnostics,reference_error=reference_error,
                nonfinite_indices=nonfinite,numeric_policy_passed=bool(c['kernel_executed']) and reference_error is None and
                not any(d['outside_policy'] for d in diagnostics) and not any(nonfinite.values()))


def detachment_audit(cases):
    by={c['name']:c for c in cases};base=by['detachment_baseline'];minus=by['detached_depth_fd_-1'];plus=by['detached_depth_fd_1']
    i=7;step=value(plus['depth_bits'][i])-value(minus['depth_bits'][i])
    fd=(value(plus['loss_bits'][0])-value(minus['loss_bits'][0]))/step
    grad=value(base['grad_depth_bits'][i]);atol,rtol=POLICY['frozen_finite_difference']
    aa=[value(x) for x in base['alpha_bits']];h=1e-6;before=aa[i]
    aa[i]=before+h;p=frozen_objective(base,base['aligned_finals_bits'],alpha=aa)
    aa[i]=before-h;m=frozen_objective(base,base['aligned_finals_bits'],alpha=aa)
    afd=(p-m)/(2*h);ag=value(base['grad_alpha_bits'][i])
    return dict(index=i,depth_fd=fd,depth_gradient=grad,depth_policy_passed=math.isfinite(fd) and abs(fd-grad)<=atol+rtol*abs(grad),
                depth_authority='Two actual pinned gradient/loss kernel executions with actual baseline CUDA finals copied unchanged; source full wrapper NOT executed for perturbations',
                alpha_fd=afd,alpha_gradient=ag,alpha_policy_passed=math.isfinite(afd) and abs(afd-ag)<=atol+rtol*abs(ag),
                alpha_authority='Independent CPU frozen objective finite difference; actual CUDA alpha adjoint compared, NOT CUDA FD',
                detached=['anchor','floor','sigma','normalizer','alpha/ROI weights','edge minimum weights','validity gates','corridor'])


def binary_fixture(cases):
    data=bytearray(b'LFSSSI01'+struct.pack('<I',len(cases)))
    for c in cases:
        name=c['name'].encode();data+=struct.pack('<I',len(name))+name
        data+=words_bytes([c[k] for k in META])
        for field in ARRAYS:data+=struct.pack('<I',len(c[field]))+words_bytes(c[field])
    return bytes(data)


def preflight():
    # One probe only, and no attempt to stop other processes. No process command
    # lines, environment, credentials, installers or service state are queried.
    script='''import json,subprocess
r={}
try:
 p=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
 rows=[x.strip().split(', ') for x in p.stdout.strip().splitlines()]
 if p.returncode or len(rows)!=1 or len(rows[0])!=5:raise RuntimeError('gpu_query_failed')
 name,driver,util,used,total=rows[0]
 r.update(name=name,driver=driver,utilization_percent=int(util),used_mib=int(used),total_mib=int(total))
 p=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
 if p.returncode:raise RuntimeError('compute_process_query_unavailable')
 lines=[x for x in p.stdout.strip().splitlines() if x.strip()]
 r['compute_process_count']=len(lines)
 r['idle_enough']=name=='NVIDIA GeForce RTX 2080' and int(util)<=10 and int(used)<=1024 and int(total)-int(used)>=256 and len(lines)==0
except Exception as e:r.update(idle_enough=False,error_type=type(e).__name__,error=str(e))
print(json.dumps(r))
'''
    p=subprocess.run(['ssh',*SSH_OPTIONS,'scanstation2','python -c "import sys;exec(sys.stdin.read())"'],input=script,text=True,capture_output=True,timeout=12)
    if p.returncode:raise RuntimeError('preflight_ssh_failed; stderr discarded, no retry')
    r=json.loads(p.stdout);r['checked_at_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    r['policy']='RTX2080 only; utilization<=10%, used<=1024MiB, free>=256MiB, zero compute-app rows. Query failure refuses; no retries.'
    return r


def binding_header(folder,binary):
    # Generated only after real remote outputs exist; generic loader itself has
    # no embedded synthetic reference values or stale fixture path.
    return '\n'.join(['// Actual capture binding; raw discrepancies remain in evidence.','#pragma once',
      '#include "mac_ssi_depth_cuda_fixture.hpp"','namespace mac_ssi_depth_cuda_fixture {',
      'inline constexpr const char* captured_binary = '+json.dumps(str(binary))+';',
      'inline constexpr const char* captured_sha256 = '+json.dumps(sha(binary.read_bytes()))+';',
      'inline constexpr std::uint64_t captured_fnv64 = '+str(fnv64(binary.read_bytes()))+'ull;',
      'inline auto load_captured() { return load(captured_binary,captured_fnv64); }','}',''])


def finalize_capture(folder,request,result):
    # Preserve the received raw result first, before any parsing/classification
    # or independent math. A failed audit cannot destroy numerical observations.
    (folder/'raw-remote-result.json').write_bytes(canonical(result)+b'\n')
    for ext,record in result.get('build',{}).get('artifacts',{}).items():
        data=base64.b64decode(record['base64'],validate=True)
        if sha(data)!=record['sha256'] or len(data)!=record['bytes']:raise ValueError('Compiler artifact hash mismatch')
        (folder/('compiled.'+ext)).write_bytes(data)
    if 'options' in result.get('build',{}):result['build']['options_sha256']=sha(canonical(result['build']['options']))
    if 'compiler_log' in result.get('build',{}):
        log=result['build']['compiler_log'].encode();(folder/'compiler.log').write_bytes(log)
        result['build']['compiler_log_sha256']=sha(log)
    summary=dict(status=result.get('status','failed'),cuda_executed=bool(result.get('runs')),apple_executed=False,
                 full_trainer_parity=False,source_sha256=request['source']['sha256'],numeric_policy_sha256=sha(canonical(request['numeric_policy'])))
    if result.get('runs'):
        runs=result['runs']
        for repeat,run in enumerate(runs,1):
            (folder/f'run-{repeat}.json').write_bytes(canonical(run)+b'\n')
            (folder/f'fixtures-run-{repeat}.bin').write_bytes(binary_fixture(run))
        binary=folder/'fixtures-run-1.bin';(folder/'capture_binding.hpp').write_text(binding_header(folder,binary))
        audits=[[audit_case(c) for c in run] for run in runs]
        (folder/'numeric-observations.json').write_bytes(canonical({'policy':POLICY,'runs':audits})+b'\n')
        detach=[detachment_audit(run) for run in runs]
        (folder/'detachment-observations.json').write_bytes(canonical(detach)+b'\n')
        digests=[sha(canonical(run)) for run in runs]
        structure=len(runs)==2 and all(a['structural_passed'] for run in audits for a in run)
        repeats=len(runs)==2 and runs[0]==runs[1] and result.get('repeat_sha256')==digests
        summary.update(status='actual_cuda_captured_discrepancies_preserved',cases=len(runs[0]),
           kernel_cases=sum(c['kernel_executed'] for c in runs[0]),launches_per_repeat=sum(len(c['launches']) for c in runs[0]),
           repeat_sha256=digests,repeat_equal=repeats,structural_passed=structure,
           numeric_discrepancy_cases=[[c['name'] for c,a in zip(run,audits[i]) if c['kernel_executed'] and not a['numeric_policy_passed']] for i,run in enumerate(runs)],
           finite_difference=detach,fixture_path=str(binary),fixture_sha256=sha(binary.read_bytes()),fixture_fnv64=fnv64(binary.read_bytes()))
    result['source_provenance']=request['source'];result['numeric_policy']=request['numeric_policy']
    (folder/'annotated-result.json').write_bytes(canonical(result)+b'\n');(folder/'summary.json').write_bytes(canonical(summary)+b'\n')
    manifest(folder);return summary


def capture(prepared,expected_hash,authorized):
    if not authorized:raise ValueError('GPU slot authorization flag required; prepare/tests are offline')
    prepared=within(prepared);request=verify_prepared(prepared)
    if sha((prepared/'request.json').read_bytes())!=expected_hash:raise ValueError('Explicit prepared request hash mismatch')
    # Refuse controller drift: the numerical policy, cases and compiler worker
    # must be reviewed/prepared again before an independently authorized retry.
    if (prepared/'controller-at-prepare.py').read_bytes()!=Path(__file__).read_bytes():raise ValueError('Controller changed after preparation')
    config=Path.home()/'.ssh/config'
    aliases=set()
    for line in config.read_text().splitlines():
        if re.match(r'^\s*Host\s+',line,re.I):aliases.update(line.split()[1:])
    if 'scanstation2' not in aliases:raise ValueError('Existing explicit scanstation2 alias required')
    attempts=ROOT/'attempts';attempts.mkdir(exist_ok=True)
    # A request can never silently repeat its preflight or capture attempt.
    with (attempts/(expected_hash+'.json')).open('x') as f:
        json.dump({'prepared':str(prepared),'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},f)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder=ROOT/'evidence'/stamp;folder.mkdir(parents=True,exist_ok=False)
    worker=(prepared/'authored-worker.py').read_text();bootstrap=(prepared/'authored-bootstrap.py').read_text()
    payload='WORKER='+ascii(worker)+'\nREQUEST='+ascii(request)+'\nSCRATCH_NAME='+ascii('lfs-cuda-ssi-depth-'+stamp)+'\n'+bootstrap
    (folder/'request.json').write_bytes((prepared/'request.json').read_bytes())
    (folder/'controller-at-capture.py').write_bytes(Path(__file__).read_bytes())
    (folder/'transport.py').write_text(payload)
    result=dict(status='not_run',pinned_ref=PIN,source_sha256=request['source']['sha256'],
                request_sha256=expected_hash,transport_sha256=sha(payload.encode()),prepared=str(prepared),
                controller_sha256=sha(Path(__file__).read_bytes()),gpu_slot_authorized=True)
    try:
        result['preflight']=preflight();(folder/'preflight.json').write_bytes(canonical(result['preflight'])+b'\n')
        if not result['preflight']['idle_enough']:
            result['status']='blocked_idle_or_capacity_preflight_no_retry'
        else:
            print('CAPTURE IN PROGRESS: one cache-only NVRTC attempt, two workloads, 90-second worker bound.',flush=True)
            p=subprocess.run(['ssh',*SSH_OPTIONS,'scanstation2','python -c "import sys;exec(sys.stdin.read())"'],input=payload,text=True,capture_output=True,timeout=105)
            if p.returncode:result.update(status='ssh_failed_no_retry',exit_code=p.returncode)
            else:
                if len(p.stdout.encode())>32000000:raise ValueError('Result transport bound exceeded; retained remote evidence, no retry')
                # Preserve the raw remote JSON bytes before enriching the result.
                (folder/'remote-response.json').write_text(p.stdout)
                result.update(json.loads(p.stdout))
    except (OSError,RuntimeError,ValueError,subprocess.TimeoutExpired) as exc:
        result.update(status='blocked_or_failed_no_retry',error_type=type(exc).__name__,error=str(exc)[:2000])
    try:summary=finalize_capture(folder,request,result)
    except Exception as exc:
        summary=dict(status='offline_audit_failed_raw_retained',error_type=type(exc).__name__,error=str(exc),cuda_executed=bool(result.get('runs')))
        (folder/'audit-failure.json').write_bytes(canonical(summary)+b'\n');manifest(folder)
    print(json.dumps(dict(evidence=str(folder),**summary),indent=2))
    return 0 if summary.get('structural_passed') and summary.get('repeat_equal') else 2


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('prepare')
    cap=sub.add_parser('capture');cap.add_argument('--prepared',type=Path,required=True);cap.add_argument('--request-sha256',required=True)
    cap.add_argument('--gpu-slot-authorized',action='store_true')
    args=parser.parse_args()
    if args.command=='prepare':prepare();return 0
    return capture(args.prepared,args.request_sha256,args.gpu_slot_authorized)

if __name__=='__main__':sys.exit(main())
