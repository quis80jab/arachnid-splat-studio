#!/usr/bin/env python3
"""Owned, bounded native CLI process verification, v2 (loss-boundary control).
Derived from the frozen integration-verification-v1 harness with ONE gate change:
the zero-alpha / zero-opacity versus None control no longer asserts bitwise
Adam-moment equality across independent training processes (raster backward is
not bitwise repeatable; see the masked boundary diagnostic). It requires bitwise
equality of scene parameters, RNG state and losses, RECORDS the moment
differences as an observation, and adds a loss-boundary control: the boundary
diagnostic executable must show bitwise route identity (scalar and all HWC4
gradient words) on the same resident GPU state. Zero-ROI controls and all other
checks are unchanged. Preparation never executes native code."""
import argparse
import copy
import datetime
import hashlib
import json
import os
from pathlib import Path
import selectors
import signal
import stat
import struct
import subprocess
import sys
import time
import uuid

from artifact_checks import (PIN, SEED, MAX_ARTIFACT, RNG_PROFILE, audit_success, capabilities,
                             checkpoint, expected_recipe, f32, ply, require, sha, strict_json)
ROOT = Path(__file__).resolve().parent
FROZEN = Path('/Users/ben/work/lichtfeld-masked-cli-staging')
SCHEMA = 'apple-masked-cli-integration-request-v2-loss-boundary'
CONTROL_POLICY = 'loss-boundary-v2'
LIMITS = dict(cpu_wall_seconds=90, gpu_wall_seconds=120, child_seconds=12,
              stdout_bytes=262144, stderr_bytes=262144, budget_mib=256,
              iterations=2, max_artifact_bytes=MAX_ARTIFACT, max_case_output_bytes=8*1024*1024,
              max_prepared_bytes=4*1024*1024)

def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',',':'), allow_nan=False)+'\n').encode()

def put(path, data):
    path = Path(path)
    with path.open('xb') as f: f.write(data)

def frozen_check():
    manifest = strict_json((FROZEN/'DELIVERY-SHA256.json').read_bytes())
    for name, proof in manifest.items():
        data = (FROZEN/name).read_bytes()
        require(len(data) == proof['bytes'] and sha(data) == proof['sha256'], 'frozen delivery changed: '+name)

def identity(st):
    return (st.st_dev,st.st_ino,st.st_mode,st.st_nlink,st.st_size,st.st_mtime_ns,st.st_ctime_ns)

def stable_file(path, limit=MAX_ARTIFACT, collect=True):
    path = Path(path)
    require(path.is_absolute() and path == Path(os.path.normpath(path)), 'canonical absolute path required')
    parents = []
    for p in reversed(path.parents):
        st = p.lstat();require(stat.S_ISDIR(st.st_mode),'symlink/non-directory ancestor')
        parents.append((p,st.st_dev,st.st_ino))
    before = path.lstat()
    require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and 0 <= before.st_size <= limit, 'regular single-link file byte bound')
    fd = os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    try:
        require(identity(before) == identity(os.fstat(fd)), 'file changed before read')
        digest = hashlib.sha256(); chunks = []; count = 0
        while True:
            block = os.read(fd,min(65536,limit-count+1))
            if not block: break
            count += len(block);require(count <= limit,'file grew beyond bound');digest.update(block)
            if collect:chunks.append(block)
        require(count == before.st_size and identity(before) == identity(os.fstat(fd)) == identity(path.lstat()),'file identity changed during read')
        for p,dev,ino in parents:
            now=p.lstat();require(stat.S_ISDIR(now.st_mode) and (now.st_dev,now.st_ino)==(dev,ino),'parent identity changed')
        return {'path':str(path),'bytes':count,'sha256':digest.hexdigest()}, b''.join(chunks)
    finally:os.close(fd)

def proof(path):return stable_file(Path(path),collect=False)[0]

def gpu_cases():
    cases=[]
    for mi,mode in enumerate(('none','segment','ignore','segment-and-ignore','alpha-consistent')):
        for di,dtype in enumerate(('float32','uint8')):
            lam=(0.,.2,1.)[(2*mi+di)%3]
            mask_type=('float32-le','bool8')[di] if mode!='segment-and-ignore' else ('float32-le','uint8')[di]
            cases.append(dict(name=mode+'-'+dtype,mode=mode,rgb=dtype,mask_type=mask_type,roi='ones' if mode=='none' else
                ('pattern' if mode=='alpha-consistent' or di else 'absent'),background=[.03,.07,.11],
                loss='l1' if lam==0 else 'l1-ssim',lambda_=lam,opacity_scale=1.,alpha_weight=10.,zero=False,target='a'))
    for name,target in (('zero-roi-a','a'),('zero-roi-b','b')):
        cases.append(dict(name=name,mode='ignore',rgb='float32',mask_type='float32-le',roi='zero',background=[.03,.07,.11],
                          loss='l1',lambda_=0.,opacity_scale=1.,alpha_weight=10.,zero=True,target=target))
    for name,mode in (('zero-alpha','alpha-consistent'),('zero-opacity','segment')):
        cases.append(dict(name=name,mode=mode,rgb='float32',mask_type='ones',roi='ones',background=[.03,.07,.11],
                          loss='l1',lambda_=0.,opacity_scale=0. if mode=='segment' else 1.,alpha_weight=0. if mode=='alpha-consistent' else 10.,zero=False,target='a'))
    for loss in ('l1','l2','l1-ssim'):
        cases.append(dict(name='unmasked-'+loss,mode=None,rgb='uint8' if loss!='l2' else 'float32',mask_type='none',roi='absent',background=[0.,0.,0.],
                          loss=loss,lambda_=.2 if loss=='l1-ssim' else 0.,opacity_scale=1.,alpha_weight=10.,zero=False,target='a'))
    for c in cases:c['lambda']=c.pop('lambda_')
    return cases

# The message is part of the acceptance gate: an ICD/loader error is not a pass.
CPU_CASES = [
 ('wrong-kind','Masked CLI: expected explicit masked dataset v2'),
 ('missing-mask','Masked CLI: mask presence must match explicit mode'),
 ('missing-file','Masked CLI: payload must be an existing regular file'),
 ('corrupt-mask','Masked CLI: plane checksum mismatch'),
 ('wrong-hash','Masked CLI: plane checksum mismatch'),
 ('truncated-mask','Masked CLI: truncated or oversized plane payload'),
 ('oversized-mask','Resume inspection: input file type, links or byte limit refused'),
 ('shape','Masked CLI: plane requires exact contiguous HW camera shape'),
 ('roi-dtype','Masked CLI: ROI requires float32-le'),
 ('nonfinite-mask','Masked CLI: nonfinite prepared Float32 pixel'),
 ('alias','Masked CLI: duplicate or aliased payload filename'),
 ('case-alias','Masked CLI: duplicate or aliased payload filename'),
 ('symlink','Masked CLI: payload must be an existing regular file'),
 ('hardlink','Masked CLI: hard-linked payload is unsupported'),
 ('unknown-field','Masked CLI: unknown or missing metadata fields'),
 ('no-opt-in','Masked CLI: masked dataset requires explicit --mask-mode'),
 ('unknown-mode','Masked CLI: unsupported mask mode'),
 ('ignored-opacity','Masked CLI: opacity options require segment'),
 ('ignored-alpha','Masked CLI: alpha weight requires alpha-consistent'),
 ('orphan-option','Masked CLI: mask options require explicit --mask-mode'),
 ('threshold','Unsupported training option: --mask-threshold'),
 ('duplicate-flag','Missing or duplicate argument: --mask-mode'),
 ('background','Masked CLI: background requires exactly r,g,b'),
 ('l2','Masked CLI: masked route supports coupled L1/SSIM only'),
 ('refine','Masked CLI: first masked slice requires fixed-count'),
 ('depth','Masked CLI: first masked slice requires fixed-count'),
 ('regularizer','Masked CLI: first masked slice requires fixed-count'),
 ('resume','Masked CLI: masked resume/inspection unsupported'),
 ('none-no-roi','Masked CLI: None/AlphaConsistent require real ROI'),
 ('alpha-no-roi','Masked CLI: None/AlphaConsistent require real ROI'),
 ('inspection-flags','Resume inspection: unsupported, duplicate or malformed recipe argument'),
 ('inspection-kind','Masked CLI: masked dataset requires explicit --mask-mode'),
]

def seed_bytes():
    properties=['x','y','z','f_dc_0','f_dc_1','f_dc_2','opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3']
    header='ply\nformat binary_little_endian 1.0\nelement vertex 1\n'+''.join('property float '+p+'\n' for p in properties)+'end_header\n'
    values=SEED['xyz']+SEED['sh0']+SEED['opacity']+SEED['scaling']+SEED['rotation']
    return header.encode()+struct.pack('<14f',*values)

def plane(directory, filename, values, dtype, h, w):
    data=struct.pack('<'+'f'*len(values),*values) if dtype=='float32-le' else bytes(values)
    put(directory/filename,data)
    return dict(file=filename,bytes=len(data),sha256=sha(data),dtype=dtype,layout='HW',shape=[h,w])

def dataset(directory, case):
    directory.mkdir()
    frames=[]
    for index,(w,h,split) in enumerate(((17,15,'train'),(13,19,'holdout'))):
        n=w*h
        # Byte-derived Float32 uses original loader's correctly rounded double/255.
        rgb=bytes((215+(p%5) if case['target']=='a' else 20+(p%7)) for p in range(3*n))
        f32rgb=struct.pack('<'+'f'*len(rgb),*(v/255. for v in rgb))
        name=str(index);put(directory/(name+'.rgb32'),f32rgb)
        record=dict(name=f'{split}-{w}x{h}',split=split,rgb=name+'.rgb32',sha256=sha(f32rgb),
                    camera=dict(width=w,height=h,fx=float(w),fy=float(h),cx=(w-1)/2.,cy=(h-1)/2.,
                                world_to_camera=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]))
        if case['rgb']=='uint8':
            put(directory/(name+'.rgb8'),rgb);record.update(rgb8=name+'.rgb8',rgb8_sha256=sha(rgb))
        if case['mode'] is not None:
            if case['mode']!='none':
                dt=case['mask_type'];dt='float32-le' if dt=='ones' else dt
                values=[1]*n if case['mask_type']=='ones' else (
                    [[0,127,128,250,251,255][i%6] for i in range(n)] if case['mode']=='segment-and-ignore' else
                    ([.25,.5,.75,1.]*((n+3)//4))[:n] if dt=='float32-le' else
                    [i%2 for i in range(n)] if dt=='bool8' else [0 if i%4==0 else 255 for i in range(n)])
                record['prepared_mask']=plane(directory,name+'.mask',values,dt,h,w)
            if case['roi']!='absent':
                values=[0.]*n if case['roi']=='zero' else [1.]*n if case['roi']=='ones' else [0. if i%9==0 else .5 if i%3==0 else 1. for i in range(n)]
                record['roi']=plane(directory,name+'.roi',values,'float32-le',h,w)
        frames.append(record)
    obj=dict(schema_version=1 if case['mode'] is None else 2,kind='lichtfeld-apple-experimental-'+('rgb' if case['mode'] is None else 'masked-rgb'),
             rgb_encoding='uint8-div-255-no-gamma-transform',frames=frames)
    if case['mode'] is not None:obj['masked_loss']=dict(schema='apple-prepared-masks-v1',preparation='evaluate-ready-no-transform',rgb_layout='HWC')
    return obj

def recipe_args(case):
    result=['--loss',case['loss'],'--lr-scale','1','--depth-weight','0','--scale-reg','0','--opacity-reg','0','--strategy','fixed-count']
    if case['loss']=='l1-ssim':result+=['--ssim-weight',str(case['lambda'])]
    if case['mode'] is not None:
        result+=['--mask-mode',case['mode'],'--mask-background',','.join(str(v) for v in case['background'])]
        if case['mode'] in ('segment','segment-and-ignore'):result+=['--mask-opacity-power','2','--mask-opacity-scale',str(case['opacity_scale'])]
        if case['mode']=='alpha-consistent':result+=['--mask-alpha-weight',str(case['alpha_weight'])]
    return result

def cpu_fixture(directory, name):
    case=dict(gpu_cases()[2]);case.update(roi='ones',loss='l1');case['lambda']=0.
    obj=dataset(directory,case); f=obj['frames'][0];mask=directory/f['prepared_mask']['file']
    args=recipe_args(case)
    def replace(key,value):args[args.index(key)+1]=value
    if name=='wrong-kind':obj['kind']='lichtfeld-apple-experimental-rgb'
    elif name=='missing-mask':del f['prepared_mask']
    elif name=='missing-file':mask.unlink()
    elif name=='corrupt-mask':
        raw=bytearray(mask.read_bytes());raw[0]^=1;mask.write_bytes(raw)
    elif name=='wrong-hash':f['prepared_mask']['sha256']='0'*64
    elif name=='truncated-mask':mask.write_bytes(mask.read_bytes()[:-1])
    elif name=='oversized-mask':mask.write_bytes(mask.read_bytes()+b'\0')
    elif name=='shape':f['prepared_mask']['shape']=[17,15]
    elif name=='roi-dtype':f['roi']['dtype']='uint8'
    elif name=='nonfinite-mask':
        raw=b'\x00\x00\xc0\x7f'+mask.read_bytes()[4:];mask.write_bytes(raw);f['prepared_mask']['sha256']=sha(raw)
    elif name in ('alias','case-alias'):f['prepared_mask']['file']=f['rgb'].upper() if name=='case-alias' else f['rgb']
    elif name=='symlink':
        saved=mask.with_suffix('.saved');mask.rename(saved);mask.symlink_to(saved.name)
    elif name=='hardlink':os.link(mask,mask.with_suffix('.link'))
    elif name=='unknown-field':f['prepared_mask']['invert']=True
    elif name=='no-opt-in':args=recipe_args(gpu_cases()[-3])
    elif name=='unknown-mode':replace('--mask-mode','mystery')
    elif name=='ignored-opacity':replace('--mask-mode','ignore')
    elif name=='ignored-alpha':args+=['--mask-alpha-weight','1']
    elif name=='orphan-option':
        i=args.index('--mask-mode');del args[i:i+2]
    elif name=='threshold':args+=['--mask-threshold','.5']
    elif name=='duplicate-flag':args+=['--mask-mode','segment']
    elif name=='background':replace('--mask-background','1,2')
    elif name=='l2':replace('--loss','l2')
    elif name=='refine':replace('--strategy','gradient-refine')
    elif name=='depth':replace('--depth-weight','.1')
    elif name=='regularizer':replace('--scale-reg','.1')
    elif name in ('none-no-roi','alpha-no-roi'):
        # Use no opacity options so the ROI refusal is the actual reached guard.
        alt=dict(case,mode='none' if name.startswith('none') else 'alpha-consistent');args=recipe_args(alt)
        for frame in obj['frames']:
            frame.pop('roi',None)
            if alt['mode']=='none':frame.pop('prepared_mask',None)
    elif name in ('resume','inspection-flags','inspection-kind'):pass
    else:raise ValueError('unknown authored CPU case')
    put(directory/'dataset.json',encode(obj))
    return args

def tree_inventory(directory):
    entries={};total=0
    for p in sorted(directory.rglob('*')):
        st=p.lstat();rel=str(p.relative_to(directory))
        if stat.S_ISDIR(st.st_mode):entries[rel]={'kind':'directory'}
        elif stat.S_ISLNK(st.st_mode):
            target=os.readlink(p)
            require(Path(target).name==target and (p.parent/target).is_file(),'only owned direct-child refusal symlink allowed')
            entries[rel]={'kind':'symlink','target':target}
        else:
            require(stat.S_ISREG(st.st_mode) and st.st_nlink in (1,2) and st.st_size<=MAX_ARTIFACT,'inventory type/size/link bound')
            raw=p.read_bytes();total+=len(raw)
            entries[rel]={'kind':'file','bytes':len(raw),'sha256':sha(raw),'links':st.st_nlink}
    require(total<=LIMITS['max_prepared_bytes'],'prepared byte bound')
    return entries

def sources():
    return {p:sha((ROOT/p).read_bytes()) for p in ('harness_v2.py','artifact_checks.py')}

def prepare(binary=None, build=None, runtime_evidence=None, boundary_tool=None):
    frozen_check()
    binding=None;tool=None
    if boundary_tool is not None:tool=stable_file(Path(boundary_tool).resolve(),64*1024*1024,False)[0]
    if binary is not None:
        require(type(build) is str and len(build)==64 and all(c in '0123456789abcdef' for c in build),'64-hex build identity required')
        binding=stable_file(Path(binary).resolve(),512*1024*1024,False)[0];binding['buildIdentity']=build
    prepared=ROOT/'prepared';prepared.mkdir(exist_ok=True)
    target=prepared/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'-'+uuid.uuid4().hex[:8]);target.mkdir(mode=0o700)
    data=target/'inputs';data.mkdir();source_dir=target/'source';source_dir.mkdir()
    for name in sources():put(source_dir/name,(ROOT/name).read_bytes())
    put(data/'seed.ply',seed_bytes())
    put(data/'inspection-placeholder.bin',b'Authored placeholder; never native-created; must be refused before checkpoint parsing.\n')
    gpu=[];cpu=[]
    for case in gpu_cases():
        path=data/('gpu-'+case['name']);obj=dataset(path,case);put(path/'dataset.json',encode(obj))
        gpu.append(case)
    for name,message in CPU_CASES:
        args=cpu_fixture(data/('cpu-'+name),name);cpu.append(dict(name=name,message=message,args=args))
    request=dict(schema=SCHEMA,prepared=str(target),binary=binding,runtime=read_runtime_evidence(runtime_evidence,binding) if runtime_evidence else None,limits=LIMITS,sourceSHA256=sources(),
        frozenDeliverySHA256=sha((FROZEN/'DELIVERY-SHA256.json').read_bytes()),gpuEnvironment={k:os.environ.get(k) for k in ('VK_ICD_FILENAMES','VK_DRIVER_FILES')},cpu=cpu,gpu=gpu,inventory=tree_inventory(data),
        postGPU=['masked-flags-refusal','masked-kind-refusal','unmasked-real-inspection','unmasked-recipe-mismatch'],
        checkpointRNGProfile=RNG_PROFILE,fixtureKind='authored-synthetic-inputs-not-native-produced',gpuExecuted=False,fullParity=False,cudaCheckpointTransfer=False,
        controlPolicy=CONTROL_POLICY,boundaryTool=tool)
    put(target/'request.json',encode(request));put(target/'request.sha256',(sha(encode(request))+'\n').encode())
    # Read-only sealing is an accidental-mutation guard, not an authority claim.
    for p in data.rglob('*'):
        if p.is_file() and not p.is_symlink():p.chmod(0o400)
    (target/'request.json').chmod(0o400)
    return target,sha(encode(request))

def verify_prepared(path,digest):
    frozen_check();path=Path(path)
    require(path.parent==ROOT/'prepared' and path.resolve()==path,'prepared scope')
    raw=stable_file(path/'request.json')[1];require(sha(raw)==digest,'request SHA mismatch')
    r=strict_json(raw)
    require(r['schema']==SCHEMA and r['prepared']==str(path) and r['limits']==LIMITS and r['sourceSHA256']==sources(),'request schema/limits/source changed')
    require(r['checkpointRNGProfile']==RNG_PROFILE,'unverified checkpoint RNG library profile')
    require(r['frozenDeliverySHA256']==sha((FROZEN/'DELIVERY-SHA256.json').read_bytes()),'frozen manifest changed')
    require(r['gpu']==gpu_cases() and [(x['name'],x['message']) for x in r['cpu']]==CPU_CASES,'workload changed')
    require(r['postGPU']==['masked-flags-refusal','masked-kind-refusal','unmasked-real-inspection','unmasked-recipe-mismatch'],'post-check workload changed')
    require(r['controlPolicy']==CONTROL_POLICY,'control policy changed')
    for name,d in r['sourceSHA256'].items():require(sha(stable_file(path/'source'/name)[1])==d,'sealed source changed')
    require(tree_inventory(path/'inputs')==r['inventory'],'prepared inventory changed')
    return r

def group_exists(pid):
    try:os.killpg(pid,0);return True
    except ProcessLookupError:return False
    except PermissionError:return None  # Unknown, never evidence of disappearance.

def child(argv,env,timeout,cwd):
    """One owned process group; bounded pipes, cleanup and leader reaping on all exits."""
    started=time.monotonic();p=subprocess.Popen(argv,cwd=cwd,env=env,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                                              shell=False,start_new_session=True,close_fds=True)
    sel=selectors.DefaultSelector();streams={'stdout':bytearray(),'stderr':bytearray()};reason='exit';aborted=None
    for name,pipe in (('stdout',p.stdout),('stderr',p.stderr)):
        os.set_blocking(pipe.fileno(),False);sel.register(pipe,selectors.EVENT_READ,name)
    try:
        while sel.get_map() or p.poll() is None:
            if time.monotonic()-started>=timeout:reason='timeout';break
            for key,_ in sel.select(min(.05,max(0.,timeout-(time.monotonic()-started)))):
                b=os.read(key.fd,65536)
                if not b:sel.unregister(key.fileobj);continue
                out=streams[key.data];bound=LIMITS[key.data+'_bytes']
                if len(out)+len(b)>bound:out.extend(b[:bound-len(out)]);reason='output-limit';break
                out.extend(b)
            if reason!='exit':break
    except BaseException as e:reason='cancelled';aborted=e
    finally:
        p.poll()  # Reap before probing: Darwin can report EPERM for dying groups.
        state=group_exists(p.pid)
        if state is not False:
            try:os.killpg(p.pid,signal.SIGTERM)
            except (ProcessLookupError,PermissionError):pass
            until=time.monotonic()+.4
            while time.monotonic()<until:
                p.poll()
                if group_exists(p.pid) is False:break
                time.sleep(.01)
            if group_exists(p.pid) is not False:
                try:os.killpg(p.pid,signal.SIGKILL)
                except (ProcessLookupError,PermissionError):pass
        # Always reap the exact Popen leader even if group signalling/probing was
        # denied. A surviving/unknown group stays explicitly unresolved.
        if p.poll() is None:
            try:p.kill()
            except ProcessLookupError:pass
        try:p.wait(timeout=2)
        finally:sel.close();p.stdout.close();p.stderr.close()
    result=dict(argv=argv,returncode=p.returncode,reason=reason,seconds=time.monotonic()-started,
                leaderReaped=True,ownedGroupGone=group_exists(p.pid) is False,pid=p.pid,
                stdout=bytes(streams['stdout']).decode('utf-8','replace'),stderr=bytes(streams['stderr']).decode('utf-8','replace'),
                outputUTF8Valid=all(utf8_valid(bytes(v)) for v in streams.values()))
    if aborted:result['cancelledException']=type(aborted).__name__
    return result

def utf8_valid(data):
    try:data.decode('utf-8','strict');return True
    except UnicodeDecodeError:return False

def json_lines(text):
    # Native stdout is JSONL in these paths. No permissive skip of unexpected logs.
    return [strict_json(line.encode()) for line in text.splitlines() if line]

def check_refusal(result,expected,output):
    require(result['reason']=='exit' and result['returncode']==2,'specific refusal requires clean exit 2')
    require(result['stdout']=='','refusal unexpectedly emitted stdout/training events')
    rows=json_lines(result['stderr']);require(len(rows)==1 and rows[0].get('status')=='failed' and expected in rows[0].get('message',''),'specific refusal message mismatch')
    require('Vulkan device:' not in result['stdout']+result['stderr'],'Session/device log appeared')
    require(not output.exists() and not output.is_symlink(),'refusal created output')

def inspect_request(binary,cp,dataset_path,args,recipe):
    data=strict_json(stable_file(dataset_path)[1]);files=[proof(dataset_path)]
    for frame in data['frames']:
        for key in ('rgb','rgb8','depth'):
            if key in frame:files.append(proof(dataset_path.parent/frame[key]))
    return dict(schema='apple-resume-inspection-request-v1',binary={k:binary[k] for k in ('path','bytes','sha256')},
                checkpoint=proof(cp),dataset=files[0],preparedFiles=files,recipeArguments=args,
                expectedRecipeJSON=json.dumps(recipe,sort_keys=True,separators=(',',':'),allow_nan=False))

def audit_inspection(result,request,build):
    require(result['returncode']==0 and result['reason']=='exit' and result['stderr']=='','real CPU inspection failed')
    rows=json_lines(result['stdout']);require(len(rows)==1,'inspection response count');r=rows[0]
    require(r['schema']=='apple-resume-inspection-v1' and r['complete'] is True and r['gpuInitialized'] is False and
            r['buildIdentity']==build and r['pinnedRevision']==PIN and r['binarySha256']==request['binary']['sha256'],'inspection identity/claims')
    expected={'crc32','finitePayload','allAdamMoments','strategyState','rngRoundTrip','recipeMatch','datasetPayloads','cameraOrder'}
    require(set(r['checks'])==expected and all(v is True for v in r['checks'].values()),'inspection checks')
    require(r['preparedFiles']==request['preparedFiles'] and r['recipeArguments']==request['recipeArguments'] and
            r['datasetId']==request['dataset']['sha256'] and r['recipeSha256']==sha(request['expectedRecipeJSON'].encode()),'inspection proof binding')
    for k in ('path','bytes','sha256'):require(r['checkpoint'][k]==request['checkpoint'][k],'inspection checkpoint binding')
    raw=stable_file(Path(request['checkpoint']['path']))[1];cp=checkpoint(raw)
    n=struct.unpack_from('<Q',raw,16)[0]
    require(r['checkpoint']['headerSha256']==sha(raw[:32]) and r['checkpoint']['metadataSha256']==sha(raw[32:32+n]) and
            r['rngStateSha256']==sha(cp['metadata']['random_state']['mt19937_64'].encode()),'inspection header/metadata/RNG digest binding')
    return r

def observe_checkpoint_file(path):
    """Record file production before parsing, without masking an earlier failure."""
    try:
        p, _ = stable_file(path, collect=False)
        return {'status':'bytes-proven','proof':p}
    except FileNotFoundError:
        return {'status':'absent'}
    except (ValueError, OSError) as error:
        return {'status':'unverified','error':type(error).__name__+': '+str(error)}

def execution_evidence(mode, records, training):
    """Evidence stages remain independent of run success and artifact parsing."""
    processes=[r for r in records if r.get('cpuOnly') is False]
    observed=[]
    for r in processes:
        # Best-effort observation only: normal output validation still fails
        # closed separately. An exit code or a device-selection log alone does
        # not establish GPU training. A native train progress event does.
        for line in r.get('stdout','').splitlines():
            try: event=strict_json(line)
            except (ValueError, RecursionError):continue
            if type(event) is dict and event.get('stage')=='train' and type(event.get('iteration')) is int and event['iteration']>0:
                observed.append(r.get('case','unnamed'));break
    return dict(nativeTrainingProcessAttempts=len(processes),
        nativeTrainingProcessesSucceeded=sum(r.get('reason')=='exit' and r.get('returncode')==0 for r in processes),
        gpuExecutionAttempted=bool(processes),
        gpuExecuted=True if observed else None if processes else False,
        gpuExecutionEvidence='native-training-progress-observed' if observed else 'unconfirmed' if processes else 'no-training-process-attempt',
        gpuObservedCases=observed,
        checkpointFilesProduced=sum(e['checkpointFile']['status']=='bytes-proven' for e in training.values()),
        checkpointFileObservationsUnverified=sum(e['checkpointFile']['status']=='unverified' for e in training.values()),
        checkpointsParsed=sum(e['checkpointParsed'] for e in training.values()),
        checkpointsFullyAudited=sum(e['checkpointFullyAudited'] for e in training.values()),
        trainingEvidence=training)

def execute(prepared,digest,mode,authorized=False):
    require(authorized,'separate explicit execution authorization required');require(mode in ('cpu','gpu'),'unknown execution mode')
    request=verify_prepared(prepared,digest);binding=request['binary'];require(binding is not None,'unbound preparation cannot execute')
    actual=stable_file(Path(binding['path']),512*1024*1024,False)[0]
    require(actual=={k:binding[k] for k in actual},'attested executable changed')
    binary=Path(binding['path']);build=binding['buildIdentity'];inputs=Path(prepared)/'inputs'
    if mode=='gpu':require(request['runtime'] is not None,'GPU execution requires a separately sealed CPU runtime inventory proof')
    root=ROOT/'runs';root.mkdir(exist_ok=True);run=root/(mode+'-'+uuid.uuid4().hex);run.mkdir(mode=0o700)
    deadline=time.monotonic()+LIMITS[mode+'_wall_seconds'];records=[];audits={};cps={};training={};status='failed';error=None
    env={k:v for k,v in os.environ.items() if not k.startswith(('DYLD_','LD_','VK_'))}
    # A deliberately absent ICD disables the future CPU mode; we don't weaken it
    # to make a loader failure count as a semantic refusal.
    invalid=str(run/'INVALID-NO-ICD.json');cpuenv={**env,'VK_ICD_FILENAMES':invalid,'VK_DRIVER_FILES':invalid}
    # GPU startup runtime/ICD paths must be explicitly supplied by the coordinator
    # environment, rather than inherited from an unrelated test's invalid ICD.
    gpuenv=dict(env)
    for k in ('VK_ICD_FILENAMES','VK_DRIVER_FILES'):
        if mode=='gpu':require(os.environ.get(k)==request['gpuEnvironment'][k],'GPU ICD environment changed since sealing')
        if request['gpuEnvironment'][k] is not None:gpuenv[k]=request['gpuEnvironment'][k]
    def invoke(name,args,cpumode=True):
        require(time.monotonic()<deadline,'global process deadline exhausted')
        require(proof_small_identity(binary)==binary_stat,'executable identity changed between children')
        try:
            result=child([str(binary),*args],cpuenv if cpumode else gpuenv,min(LIMITS['child_seconds'],deadline-time.monotonic()),run)
        except BaseException as error:
            # Never turn a missing cleanup result into a vacuous slot release.
            result=dict(argv=[str(binary),*args],case=name,cpuOnly=cpumode,leaderReaped=False,ownedGroupGone=False,reason='ownership-unresolved',error=type(error).__name__+': '+str(error))
            records.append(result);put(run/(name+'.process.json'),encode(result));raise
        # Termination evidence is saved BEFORE parsing native output/artifacts.
        result['case']=name;result['cpuOnly']=cpumode;records.append(result);put(run/(name+'.process.json'),encode(result))
        require(result['leaderReaped'] and result['ownedGroupGone'],'owned process termination unresolved')
        require(result['reason']=='exit','child deadline/output/cancellation failure')
        require(result['outputUTF8Valid'],'native output is not UTF-8')
        return result
    binary_stat=proof_small_identity(binary)
    try:
        cap=invoke('capabilities',['--capabilities']);require(cap['returncode']==0 and cap['stderr']=='','capabilities failed')
        rows=json_lines(cap['stdout']);require(len(rows)==1,'capability response count');cap_obj=rows[0];capabilities(cap_obj,build)
        runtime_result=invoke('runtime-files',['--runtime-files-json'])
        runtime=runtime_proof(runtime_result,binding)
        put(run/'runtime-evidence.json',encode(runtime))
        if request['runtime'] is not None:require(runtime==request['runtime'],'runtime declarations/files changed since CPU evidence')
        if mode=='cpu':
            for case in request['cpu']:
                name=case['name'];directory=inputs/('cpu-'+name);output=run/('output-'+name)
                if name.startswith('inspection-'):
                    args=recipe_args(gpu_cases()[-3])
                    if name=='inspection-flags':args+=['--mask-mode','segment']
                    req=inspect_request(binding,inputs/'inspection-placeholder.bin',directory/'dataset.json',args,{})
                    req_path=run/(name+'.request.json');put(req_path,encode(req))
                    result=invoke(name,['--inspect-resume-json',str(req_path)])
                else:
                    origin=['--resume',str(inputs/'inspection-placeholder.bin')] if name=='resume' else ['--seed-ply',str(inputs/'seed.ply')]
                    result=invoke(name,['--experimental','--dataset',str(directory/'dataset.json'),*origin,'--output',str(output),'--iterations','2','--budget-mib','256',*case['args']])
                check_refusal(result,case['message'],output)
                require(not list(run.rglob('*.part')),'refusal left staged artifact')
                audits[name]={'specificRefusal':True,'outputAbsent':True,'sessionEvidence':'source-order + no device log under invalid ICD; not native allocation tracing'}
        else:
            for case in request['gpu']:
                name=case['name'];directory=inputs/('gpu-'+name);output=run/('output-'+name)
                entry=dict(checkpointFile={'status':'not-observed'},checkpointParsed=False,checkpointFullyAudited=False)
                training[name]=entry
                try:
                    result=invoke(name,['--experimental','--dataset',str(directory/'dataset.json'),'--seed-ply',str(inputs/'seed.ply'),
                        '--output',str(output),'--iterations','2','--seed','1','--budget-mib','256',*recipe_args(case)],False)
                finally:
                    entry['checkpointFile']=observe_checkpoint_file(output/'state.lfapple')
                require(result['returncode']==0,'native GPU CLI failed')
                require(output.is_dir() and not output.is_symlink() and set(p.name for p in output.iterdir())=={'capabilities.json','report.json','state.lfapple','trained.ply'},'unexpected/missing output tree')
                require(sum(p.stat().st_size for p in output.iterdir())<=LIMITS['max_case_output_bytes'],'case output byte limit')
                blobs={p.name:stable_file(p)[1] for p in output.iterdir()}
                require(entry['checkpointFile']['status']=='bytes-proven' and
                        sha(blobs['state.lfapple'])==entry['checkpointFile']['proof']['sha256'],'checkpoint changed after production observation')
                cp=checkpoint(blobs['state.lfapple']);cps[name]=cp;entry['checkpointParsed']=True
                events=json_lines(result['stdout']);progress=[e for e in events if e.get('stage')=='train']
                report=strict_json(blobs['report.json']);require(events[-1]==report,'stdout/file final report differs')
                audits[name]=audit_success(case,build,proof(directory/'dataset.json')['sha256'],cp,ply(blobs['trained.ply']),report,strict_json(blobs['capabilities.json']),progress)
                entry['checkpointFullyAudited']=True
            for a,b in (('zero-roi-a','zero-roi-b'),):
                require(cps[a]['words']==cps[b]['words'],'zero-ROI equivalent state/moment control failed: '+a)
                require(cps[a]['metadata']['random_state']==cps[b]['metadata']['random_state'],'control RNG draws differ')
            controls={}
            for a,b in (('zero-alpha','none-float32'),('zero-opacity','none-float32')):
                wa,wb=cps[a]['words'],cps[b]['words']
                scene_diff=[k for k in wa if k.startswith('scene.') and wa[k]!=wb[k]]
                require(not scene_diff,'zero-weight scene parameter control failed: '+a+' '+','.join(scene_diff))
                require(cps[a]['metadata']['random_state']==cps[b]['metadata']['random_state'],'control RNG draws differ')
                require(cps[a]['metadata']['iteration']==cps[b]['metadata']['iteration'],'control iteration differs')
                moments=[]
                for k in wa:
                    if k.startswith(('m.','v.')) and wa[k]!=wb[k]:
                        va=struct.unpack('<'+'f'*(len(wa[k])//4),wa[k]);vb=struct.unpack('<'+'f'*(len(wb[k])//4),wb[k])
                        moments.append(dict(array=k,differingWords=sum(x!=y for x,y in zip(va,vb)),maxAbsDifference=max(abs(x-y) for x,y in zip(va,vb))))
                controls[a]=dict(versus=b,sceneWordsBitEqual=True,rngBitEqual=True,adamMomentObservation=moments,
                    policy='Adam moments are recorded, not gated: same-input raster backward is not bitwise repeatable (boundary diagnostic); no tolerance is applied')
            # Loss-boundary control on resident GPU state: route identity must be bitwise.
            tool=request['boundaryTool'];require(tool is not None,'sealed boundary tool required')
            tool_path=Path(tool['path']);require(stable_file(tool_path,64*1024*1024,False)[0]==tool,'boundary tool changed')
            report=run/'loss-boundary-report.json'
            bres=child([str(tool_path),'--inputs',str(inputs),'--report',str(report),'--budget-mib','256'],gpuenv,min(LIMITS['child_seconds'],deadline-time.monotonic()),run)
            bres['case']='loss-boundary';bres['cpuOnly']=False;bres['tool']=tool;records.append(bres);put(run/'loss-boundary.process.json',encode(bres))
            require(bres['leaderReaped'] and bres['ownedGroupGone'] and bres['reason']=='exit' and bres['returncode']==0,'loss-boundary diagnostic failed')
            b=strict_json(stable_file(report)[1])
            require(b['schema']=='apple-masked-boundary-diagnostic-v1' and b['buildIdentity']==build and b['optimizerCalls']==0 and b['forwardCalls']==1,'boundary report identity')
            require(b['inputsIdentical']=={'mask':True,'rgb32':True,'roi':True},'boundary inputs differ between routes')
            for group in ('withinRouteRepeats','crossRouteVsNone'):
                for route,cmp in b[group].items():
                    for name,c in cmp.items():require(c.get('differing')==0,f'loss-boundary control failed: {group}/{route}/{name} differing={c.get("differing")}')
            backward={name:max(v['1_vs_2']['max_abs_difference'],v['1_vs_3']['max_abs_difference'],v['2_vs_3']['max_abs_difference']) for name,v in b['backwardRepeats'].items()}
            controls['lossBoundary']=dict(passed=True,lossCalls=b['lossCallCount'],backwardCalls=b['backwardCallCount'],reportSha256=sha(stable_file(report)[1]),
                sameInputBackwardMaxAbsDifference=backward,policy='Bitwise route identity at the loss/image-adjoint boundary is the gate; backward variation is an observation')
            audits['controls']=controls
            # CPU-only inspection of genuine native-created artifacts, inside the
            # separately granted GPU request's explicitly declared post-checks.
            for label in request['postGPU']:
                masked=label.startswith('masked-');case=next(c for c in gpu_cases() if c['name']==('zero-opacity' if masked else 'unmasked-l1'))
                cp=run/('output-'+case['name'])/'state.lfapple';ds=inputs/('gpu-'+case['name'])/'dataset.json'
                args=recipe_args(case if label=='masked-flags-refusal' else gpu_cases()[-3])
                recipe=copy.deepcopy(cps[case['name']]['metadata']['schedule_state']['recipe'])
                if label=='unmasked-recipe-mismatch':recipe['adam_epsilon']=1e-12
                req=inspect_request(binding,cp,ds,args,recipe);path=run/(label+'.request.json');put(path,encode(req))
                result=invoke(label,['--inspect-resume-json',str(path)])
                if label=='unmasked-real-inspection':audits[label]=audit_inspection(result,req,build)
                else:
                    message='unsupported, duplicate or malformed recipe argument' if label=='masked-flags-refusal' else 'masked dataset requires explicit --mask-mode' if masked else 'expected recipe differs from native parsed recipe'
                    check_refusal(result,message,run/('forbidden-'+label));audits[label]={'specificRefusal':True}
        require(tree_inventory(inputs)==request['inventory'],'input fixture bytes/links changed')
        require(stable_file(binary,512*1024*1024,False)[0]==actual,'executable changed during run')
        for item in runtime['proofs']:
            require(stable_file(Path(item['path']),128*1024*1024,False)[0]==item,'runtime file changed during run')
        frozen_check();status='passed'
    except BaseException as e:error=type(e).__name__+': '+str(e)
    finally:
        # Saved even on assertion/cancellation, before any follow-up packaging.
        release=dict(mode=mode,ownedChildren=len(records),allOwnedLeadersReaped=all(r['leaderReaped'] for r in records),
                     allOwnedGroupsGone=all(r['ownedGroupGone'] for r in records),
                     gpuSlotReleased=mode=='gpu' and all(r['ownedGroupGone'] for r in records),timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat())
        put(run/'RELEASE.json',encode(release))
        summary=dict(status=status,error=error,mode=mode,requestSHA256=digest,binary=binding,cases=audits,controlPolicy=CONTROL_POLICY,
                     nativeProcessCount=len(records),**execution_evidence(mode,records,training),fixtureInputs='authored synthetic',
                     artifacts='native file production, parsing and full auditing counted separately',fullParity=False,cudaCheckpointTransfer=False)
        put(run/'summary.json',encode(summary))
    if status!='passed':raise RuntimeError(str(run)+': '+str(error))
    return run

def runtime_proof(result,binding):
    require(result['reason']=='exit' and result['returncode']==0 and result['stderr']=='','runtime inventory failed')
    rows=json_lines(result['stdout']);require(len(rows)==1,'runtime response count');r=rows[0]
    require(r['schema']=='apple-runtime-files-v1' and r['buildIdentity']==binding['buildIdentity'] and r['pinnedRevision']==PIN and
            r['gpuInitialized'] is False and r['runtimeAttested'] is False and r['resumeAuthorized'] is False,'runtime inventory identity/claims')
    require(type(r['files']) is list and 1<=len(r['files'])<=256,'runtime file count')
    entries=[];seen=set();total=0
    for row in r['files']:
        root=Path(r['roots'][row['root']]);rel=Path(row['relative'])
        require(root.is_absolute() and not rel.is_absolute() and '..' not in rel.parts,'runtime root/relative path')
        path=root/rel
        require(path.is_relative_to(Path(binding['path']).parent),'shader/executable outside declared build tree')
        entries.append((path,row['bytes']))
    startup=r['startupLibraries']
    require(startup['schema']=='apple-startup-libraries-v1' and startup['phase']=='pre-gpu' and startup['loadedImageBytesHashed'] is False and
            type(startup['images']) is list and len(startup['images'])<=512,'startup observation schema')
    for row in startup['images']:
        if 'file' in row:
            f=row['file'];rel=Path(f['relative']);root=Path(f['root'])
            require(root.is_absolute() and rel.name==str(rel) and str(rel) not in ('.','..'),'startup file path')
            entries.append((root/rel,f['bytes']))
    proofs=[]
    for path,size in entries:
        if str(path) in seen:continue
        seen.add(str(path));require(type(size) is int and 0<size<=128*1024*1024,'runtime size cap')
        total+=size;require(total<=640*1024*1024,'runtime total cap')
        p=stable_file(path,128*1024*1024,False)[0];require(p['bytes']==size,'runtime extent changed');proofs.append(p)
    return dict(schema='masked-cli-runtime-evidence-v1',binary=binding,inventory=r,proofs=proofs,
                loadedPagesAttested=False,lateLibrariesAttested=False,driverAttested=False)

def read_runtime_evidence(path,binding):
    path=Path(path)
    require(path.is_relative_to(ROOT/'runs') and path.name=='runtime-evidence.json','runtime evidence must be owned CPU-run output')
    r=strict_json(stable_file(path)[1])
    require(r['schema']=='masked-cli-runtime-evidence-v1' and r['binary']==binding,'runtime evidence binary mismatch')
    for p in r['proofs']:require(stable_file(Path(p['path']),128*1024*1024,False)[0]==p,'runtime evidence stale')
    return r

def proof_small_identity(path):
    s=path.lstat();require(stat.S_ISREG(s.st_mode) and s.st_nlink==1,'binary path replaced')
    return identity(s)

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--binary');p.add_argument('--build-identity');p.add_argument('--runtime-evidence',type=Path);p.add_argument('--boundary-tool')
    p=sub.add_parser('verify');p.add_argument('--prepared',required=True,type=Path);p.add_argument('--request-sha256',required=True)
    p=sub.add_parser('run');p.add_argument('--prepared',required=True,type=Path);p.add_argument('--request-sha256',required=True);p.add_argument('--mode',choices=('cpu','gpu'),required=True);p.add_argument('--execution-authorized',action='store_true')
    args=parser.parse_args()
    if args.command=='prepare':
        path,digest=prepare(args.binary,args.build_identity,args.runtime_evidence,args.boundary_tool);print(json.dumps({'prepared':str(path),'sha256':digest,'bound':bool(args.binary)}))
    elif args.command=='verify':verify_prepared(args.prepared,args.request_sha256);print('sealed preparation verified; no native execution')
    else:print(execute(args.prepared,args.request_sha256,args.mode,args.execution_authorized))
if __name__=='__main__':main()
