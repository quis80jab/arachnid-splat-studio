#!/usr/bin/env python3
"""Portable, allowlisted LichtFeld v0.5.3 RGB worker; never installs or writes .done.

capabilities --target scanstation2
execute --request /run/request.json --request-sha256 SHA --target scanstation2 --out /run/staging
cancel --out /run/staging

Only execute can train. stdout is NDJSON (capabilities/cancel return one JSON object).
The subprocess boundary is injectable; tests never require SSH, CUDA or a trainer.
"""
import argparse
import base64
import csv
import datetime as dt
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import signal
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
import zlib

sys.dont_write_bytecode = True
from lichtfeld_cuda_baseline import checkpoint_params, validate_ply

HERE = Path(__file__).resolve().parent
PROFILE = 'lichtfeld-v0.5.3-windows-cuda'
BINARY = r'C:\Splat\LichtFeld-Studio\bin\LichtFeld-Studio.exe'
BINARY_SHA = '8825d3ae6149089b5bea307f74ec06848ee9572944046786f9a84dfee75e770e'
TARGET = 'scanstation2'
SSH_OPTIONS = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'ConnectionAttempts=1',
               '-o', 'ServerAliveInterval=5', '-o', 'ServerAliveCountMax=2']
MAX_ARCHIVE = 8 * 1024**3
INVENTORY_PATH = re.compile(r'(?:images/[A-Za-z0-9_.-]+\.(?:jpg|jpeg|png)|sparse/0/(?:cameras|images|points3D|rigs|frames)\.bin|meta/(?:frames|geo|evaluation-split)\.json)\Z')


class WorkerError(RuntimeError):
    pass


class SSHConnectionError(WorkerError):
    """Transport failure, distinct from a remote binary or capability refusal."""
    pass


class Cancelled(WorkerError):
    pass


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False) + '\n').encode()


def save(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.part')
    with temp.open('xb') as stream:
        stream.write(canonical(value)); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)


def emit(stage, **fields):
    print(json.dumps({'stage': stage, **fields}, allow_nan=False), flush=True)


def sha(path, check=lambda: None):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(1024 * 1024):
            check(); digest.update(block)
    return digest.hexdigest()


def no_links(path):
    path = Path(os.path.abspath(path))
    for part in (path, *path.parents):
        if part.is_symlink():
            raise WorkerError('Symlink path refused: ' + str(part))
    return path


def safe_relative(name):
    if not isinstance(name, str) or not name or '\\' in name or ':' in name or '\x00' in name:
        raise WorkerError('Unsafe relative path')
    parts = name.split('/')
    if any(p in ('', '.', '..') or p.endswith(('.', ' ')) or re.search(r'[\x00-\x1f<>"|?*]', p)
           or re.match(r'(?i)^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)', p) for p in parts):
        raise WorkerError('Unsafe Windows/relative path: ' + name)
    return name


def hex_sha(value):
    if not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value):
        raise WorkerError('Expected lowercase SHA256')
    return value


def strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise WorkerError('Duplicate JSON key: ' + key)
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=pairs,
                      parse_constant=lambda s: (_ for _ in ()).throw(WorkerError('Nonfinite JSON')))


def trainer_argv(options):
    return ['--headless', '--undistort', '--eval', '--data-path', 'dataset',
            '--output-path', 'artifacts/train', '--output-name', 'scene',
            '--iter', str(options['iterations']), '--strategy', 'mrnf',
            '--max-cap', str(options['maxGaussians']), '--test-every', str(options['testEvery']),
            '--resize_factor', '1', '--config', 'optimization.json']


def load_request(path, expected_sha, check=lambda: None):
    """Verify exact envelope bytes before parsing and every snapshot member before SSH."""
    path = no_links(path)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != hex_sha(expected_sha):
        raise WorkerError('Exact request SHA256 mismatch')
    request = strict_json(raw)
    if request.get('schema') != 'arachnid.reconstruction-request/v2' or request.get('job_kind') != 'reconstruct_v2' or request.get('state') != 'prepared':
        raise WorkerError('Unsupported request schema/state/job kind')
    profile = request.get('profile', {})
    if request.get('profileId') != PROFILE or profile.get('id') != PROFILE or profile.get('executableSha256') != BINARY_SHA or profile.get('available') is not True:
        raise WorkerError('Unsupported/unavailable profile or binary SHA256')
    if profile.get('terminalFormat') != 'legacy-v0.5.3-text' or profile.get('exportSemantics') != 'native-final-ply-and-resume':
        raise WorkerError('Unsupported trainer/export contract')
    options = request['options']
    if set(options) != {'iterations', 'maxGaussians', 'strategy', 'depthMode', 'testEvery'}:
        raise WorkerError('Unknown or missing training option')
    for key, low, high in [('iterations', 1, 7000), ('maxGaussians', 50000, 1500000), ('testEvery', 2, 100000)]:
        if type(options[key]) is not int or not low <= options[key] <= high:
            raise WorkerError('Training option out of bounds: ' + key)
    if options['strategy'] != 'mrnf' or options['depthMode'] != 'off' or request.get('resources') != {'timeoutSeconds': 1200}:
        raise WorkerError('Only bounded MRNF RGB/depth-off execution is supported')
    for mode in ('depth', 'thermal'):
        if request.get(mode, {}).get('enabled') is not False or request[mode].get('status') != 'unavailable':
            raise WorkerError('Unsupported ' + mode + ' request')
    if request['trainer']['argv'] != trainer_argv(options):
        raise WorkerError('Trainer argv does not match the literal allowlisted profile')
    config_path=no_links(path.parent/'optimization.json')
    config=request['trainer']['optimizationConfig']
    if (request['trainer']['optimizationConfigPath']!='optimization.json'
            or sha(config_path,check)!=hex_sha(request['trainer']['optimizationConfigSha256'])
            or strict_json(config_path.read_bytes())!=config):
        raise WorkerError('Optimization config bytes/SHA256 mismatch')
    template_path=HERE.parent/'profiles/lichtfeld-v0.5.3.json'
    if sha(template_path)!='91777e4b3236f0de069feea6c2ad1e9536442aa918bfce4ec3dfc83ae8f1fdd5':
        raise WorkerError('Pinned optimization template changed')
    template=strict_json(template_path.read_bytes())
    expected_config=template.get('optimization',template).copy()
    expected_config.update(iterations=options['iterations'],max_cap=options['maxGaussians'],
                           eval_steps=[options['iterations']],save_steps=[options['iterations']],
                           use_depth_loss=False,enable_eval=True,enable_save_eval_images=True,
                           headless=True,strategy='mrnf',undistort=True)
    if config!=expected_config: raise WorkerError('Optimization config differs from the pinned profile and allowed overrides')
    expected_outputs = {'splat': 'artifacts/train/scene.ply', 'checkpoint': 'artifacts/train/checkpoints/checkpoint.resume',
                        'metrics': 'artifacts/train/metrics.csv', 'log': 'artifacts/train.log',
                        'exportSemantics': 'native-final-ply-and-resume', 'mesh': None}
    if request['outputs'] != expected_outputs:
        raise WorkerError('Output path/export semantics mismatch')
    dataset = request['dataset']
    if dataset['root'] != 'dataset':
        raise WorkerError('Dataset root must be dataset')
    root = no_links(path.parent / 'dataset')
    inventory = dataset['inventory']
    if not isinstance(inventory, list) or not inventory:
        raise WorkerError('Empty dataset inventory')
    files = {}; folded = set()
    for item in inventory:
        name = safe_relative(item['path'])
        if not INVENTORY_PATH.fullmatch(name) or '..' in name or name.casefold() in folded:
            raise WorkerError('Unallowlisted or duplicate input path: ' + name)
        folded.add(name.casefold())
        full = no_links(root / name)
        if type(item['bytes']) is not int or item['bytes'] <= 0 or not full.is_file() or full.stat().st_size != item['bytes'] or sha(full, check) != hex_sha(item['sha256']):
            raise WorkerError('Input bytes/SHA256 mismatch: ' + name)
        files[name] = item
    actual = set()
    for p in root.rglob('*'):
        no_links(p)
        if p.is_file(): actual.add(p.relative_to(root).as_posix())
        elif not p.is_dir(): raise WorkerError('Special dataset input refused')
    if actual != set(files):
        raise WorkerError('Dataset inventory must cover every input file exactly')
    for name in ('cameras', 'images', 'points3D'):
        p = root / 'sparse/0' / (name + '.bin')
        if 'sparse/0/' + name + '.bin' not in files:
            raise WorkerError('Missing COLMAP input')
        with p.open('rb') as stream:
            count, = struct.unpack('<Q', stream.read(8))
        if count != dataset['summary'][name] or count < 1:
            raise WorkerError('COLMAP count/summary mismatch')
    if dataset['calibrationSha256'] != files['sparse/0/cameras.bin']['sha256'] or dataset['posesSha256'] != files['sparse/0/images.bin']['sha256']:
        raise WorkerError('Calibration/pose hash mismatch')
    order, ids = read_image_order(root / 'sparse/0/images.bin', dataset['summary']['images'])
    evaluation = dataset['evaluation']; every = options['testEvery']
    train = [name for i, name in enumerate(order) if i % every]
    heldout = order[::every]
    if (evaluation['binaryImageOrder'] != order or evaluation['testEvery'] != every or evaluation['indexBase'] != 0
            or evaluation['train'] != train or evaluation['heldout'] != heldout or not train or not heldout
            or evaluation['trainImageIds'] != [i for k, i in enumerate(ids) if k % every]
            or evaluation['heldoutImageIds'] != ids[::every]):
        raise WorkerError('Evaluation split does not match exact COLMAP binary record order')
    if set('images/' + n for n in order) != {n for n in files if n.startswith('images/')}:
        raise WorkerError('RGB inventory differs from registered image order')
    frames = dataset['frames']
    if len(frames) != len(order) or len({f['name'] for f in frames}) != len(order):
        raise WorkerError('Frame identity inventory mismatch')
    for f in frames:
        if (f['name'] not in order or f['imageId'] != ids[order.index(f['name'])]
                or f['imageSha256'] != files['images/' + f['name']]['sha256']
                or f['split'] != ('heldout' if f['name'] in heldout else 'train')
                or not re.fullmatch(r'\d+', str(f.get('timestamp_ns', '')))
                or int(f['timestamp_ns']) < 0 or not f.get('clock', {}).get('domain') or not f['clock'].get('source')):
            raise WorkerError('Frame hash/split/source clock mismatch')
    source = request['source']
    hex_sha(source['sha256'])
    if source.get('clockVerification', {}).get('verified') is not True or type(source['bytes']) is not int or source['bytes'] <= 0 or not source['id']:
        raise WorkerError('Source provenance not verified')
    # Producer owns calibration/pose/source-byte audit; hashes bind those audited bytes.
    check()
    return request, root


def read_image_order(path, count):
    names, ids = [], []
    with path.open('rb') as stream:
        stream.read(8)
        for _ in range(count):
            raw = stream.read(64)
            if len(raw) != 64: raise WorkerError('Truncated COLMAP image')
            ident, = struct.unpack_from('<i', raw)
            name = bytearray()
            while True:
                char = stream.read(1)
                if not char or len(name) > 255: raise WorkerError('Invalid COLMAP image name')
                if char == b'\0': break
                name.extend(char)
            name = name.decode('utf8'); safe_relative(name)
            if '/' in name: raise WorkerError('Nested COLMAP RGB paths are unsupported')
            n, = struct.unpack('<Q', stream.read(8))
            if stream.tell() + n * 24 > path.stat().st_size: raise WorkerError('Truncated COLMAP observations')
            stream.seek(n * 24, 1)
            names.append(name); ids.append(ident)
        if stream.read(1) or len(set(names)) != count or len(set(ids)) != count:
            raise WorkerError('Duplicate or trailing COLMAP records')
    return names, ids


def verify_input_archive(archive,request,request_sha,check=lambda:None):
    """Prevent a packaging-time symlink/race from reaching Windows tar extraction."""
    expected={'request.json':request_sha,'optimization.json':request['trainer']['optimizationConfigSha256']}
    expected.update({'dataset/'+f['path']:f['sha256'] for f in request['dataset']['inventory']})
    with tarfile.open(archive,'r:gz') as tar:
        members=tar.getmembers()
        if len(members)!=len(expected) or {m.name for m in members}!=set(expected):
            raise WorkerError('Input archive member inventory mismatch')
        for member in members:
            if not member.isfile(): raise WorkerError('Input archive links/special files refused')
            digest=hashlib.sha256()
            with tar.extractfile(member) as stream:
                while block:=stream.read(1024*1024): check(); digest.update(block)
            if digest.hexdigest()!=expected[member.name]: raise WorkerError('Input archive content differs from immutable request')


def safe_extract(archive, destination, check=lambda: None):
    """Preflight *all* members, forbid links/devices/ADS/case collisions and expansion bombs."""
    destination = no_links(destination)
    if destination.exists(): raise WorkerError('Collection destination already exists')
    with tarfile.open(archive, 'r:gz') as tar:
        members = tar.getmembers(); seen = {}; total = 0
        if len(members) > 20000: raise WorkerError('Too many archive members')
        for member in members:
            name = safe_relative(member.name.rstrip('/') if member.isdir() else member.name)
            if not (name == 'artifacts' or name.startswith('artifacts/') or name in ('completion.json','trainer-owner.json','input-verification.json')):
                raise WorkerError('Unexpected archive root')
            if not member.isfile() and not member.isdir(): raise WorkerError('Archive links/special files refused')
            key = name.casefold()
            if key in seen: raise WorkerError('Duplicate/colliding archive member')
            seen[key] = member; total += member.size
            if member.size < 0 or total > MAX_ARCHIVE: raise WorkerError('Archive expansion limit exceeded')
        for key in seen:
            for parent in PurePosixPath(key).parents:
                if str(parent) in seen and not seen[str(parent)].isdir(): raise WorkerError('Archive file/directory collision')
        destination.mkdir()
        for member in members:
            check(); target = destination / member.name
            if member.isdir(): target.mkdir(parents=True, exist_ok=True); continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, target.open('xb') as output:
                while block := source.read(1024 * 1024): check(); output.write(block)
            if target.stat().st_size != member.size: raise WorkerError('Truncated archive member')


def validate_png(path):
    """Validate every PNG chunk CRC and the entire decompressed scanline body, stdlib only."""
    data = path.read_bytes()
    if data[:8] != b'\x89PNG\r\n\x1a\n': raise WorkerError('Invalid evaluation PNG')
    pos = 8; compressed = bytearray(); header = None; ended = False
    while pos < len(data):
        if pos + 12 > len(data): raise WorkerError('Truncated PNG chunk')
        size, = struct.unpack_from('>I', data, pos); kind = data[pos+4:pos+8]
        body = data[pos+8:pos+8+size]
        if pos + size + 12 > len(data): raise WorkerError('Truncated PNG body')
        crc, = struct.unpack_from('>I', data, pos+8+size)
        if zlib.crc32(kind+body) & 0xffffffff != crc: raise WorkerError('PNG chunk CRC mismatch')
        if kind == b'IHDR':
            if header is not None or pos != 8 or size != 13: raise WorkerError('Invalid PNG IHDR')
            header = struct.unpack('>IIBBBBB', body)
        elif kind == b'IDAT': compressed.extend(body)
        elif kind == b'IEND':
            if size != 0 or pos+12 != len(data): raise WorkerError('Trailing PNG bytes')
            ended=True; break
        pos += size+12
    if not header or not ended: raise WorkerError('Incomplete PNG')
    width,height,depth,color,compression,filtering,interlace=header
    if (not 0 < width <= 20000 or not 0 < height <= 20000 or depth != 8 or color not in (0,2,4,6)
            or compression or filtering or interlace): raise WorkerError('Unsupported evaluation PNG layout')
    stride = width * {0:1,2:3,4:2,6:4}[color] + 1; expected = stride*height
    if expected > 256*1024**2: raise WorkerError('Evaluation PNG expansion limit')
    decoder=zlib.decompressobj(); raw=decoder.decompress(compressed, expected+1)
    if len(raw) != expected or not decoder.eof or decoder.unused_data or any(raw[i] > 4 for i in range(0,len(raw),stride)):
        raise WorkerError('Invalid PNG scanline body')
    return {'width':width,'height':height,'bytes':len(data),'sha256':sha(path)}


def validate_ply_cancellable(path,check):
    """Baseline validator's complete-body rules, with a cancellation point each 4096 rows."""
    with path.open('rb') as stream:
        lines=[]
        while True:
            line=stream.readline()
            if not line or stream.tell()>65536: raise WorkerError('Missing/excessive PLY header')
            lines.append(line.decode('ascii').strip())
            if lines[-1]=='end_header': break
        elements=[s for s in lines if s.startswith('element ')]
        if lines[0]!='ply' or 'format binary_little_endian 1.0' not in lines or len(elements)!=1 or not elements[0].startswith('element vertex '):
            raise WorkerError('Expected binary little-endian Gaussian PLY')
        count=int(elements[0].split()[-1]); props=[s.split() for s in lines if s.startswith('property ')]
        if any(len(p)!=3 or p[1] not in ('float','float32') for p in props): raise WorkerError('Invalid PLY property type')
        names=[p[2] for p in props]
        required=['x','y','z','f_dc_0','f_dc_1','f_dc_2','opacity',*[f'scale_{i}' for i in range(3)],*[f'rot_{i}' for i in range(4)]]
        if count<=0 or len(names)!=len(set(names)) or not set(required)<=set(names): raise WorkerError('Missing/duplicate Gaussian properties')
        header=stream.tell(); stride=4*len(names)
        if path.stat().st_size!=header+count*stride: raise WorkerError('PLY body length mismatch')
        rot=[names.index(f'rot_{i}') for i in range(4)]; checked=0
        lo=[math.inf]*len(names); hi=[-math.inf]*len(names)
        while block:=stream.read(stride*4096):
            check()
            for row in struct.iter_unpack('<'+'f'*len(names),block):
                if not all(math.isfinite(v) for v in row) or sum(row[i]**2 for i in rot)<1e-12:
                    raise WorkerError('Nonfinite Gaussian or zero quaternion at row '+str(checked))
                for i,v in enumerate(row): lo[i]=min(lo[i],v); hi[i]=max(hi[i],v)
                checked+=1
        if checked!=count: raise WorkerError('PLY Gaussian row count mismatch')
    return {'path':str(path),'valid':True,'gaussians':count,'rows_checked':checked,'bytes':path.stat().st_size,
            'sha256':sha(path,check),'header_bytes':header,'stride':stride,'properties':names,
            'ranges':{n:[lo[i],hi[i]] for i,n in enumerate(names)}}


def validate_outputs(out, request, check=lambda: None):
    steps=request['options']['iterations']; cap=request['options']['maxGaussians']
    completion = strict_json((out/'completion.json').read_bytes())
    if completion['exitCode'] != 0 or completion.get('error') or completion.get('treeClosed') is not True:
        raise WorkerError('Trainer did not exit cleanly with a closed tree')
    if (out/'artifacts/exitcode.txt').read_text(encoding='utf-8-sig').strip()!='0':
        raise WorkerError('Missing or nonzero trainer exitcode artifact')
    log = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', (out/'artifacts/train.log').read_text(errors='replace'))
    final = re.findall(r'Final splats:\s*(\d+)',log)
    perf = re.findall(r'Training completed in ([\d.]+)s \(avg ([\d.]+) iter/s\)',log)
    checkpoints = re.findall(r'Checkpoint saved:[^\r\n]*\((\d+) Gaussians, iter (\d+)\)',log)
    split = re.findall(r'(\d+) train \+ (\d+) val cameras',log)
    if not final or not perf or not checkpoints or not split: raise WorkerError('Missing trainer completion/checkpoint/split evidence')
    count = int(final[-1])
    if not 0 < count <= cap or tuple(map(int,checkpoints[-1])) != (count,steps): raise WorkerError('Final count/iteration exceeds or differs from request')
    if tuple(map(int, split[-1])) != (len(request['dataset']['evaluation']['train']),len(request['dataset']['evaluation']['heldout'])):
        raise WorkerError('Trainer split differs from immutable request')
    check(); ply=validate_ply_cancellable(out/'artifacts/train/scene.ply',check); check()
    checkpoint_path=out/'artifacts/train/checkpoints/checkpoint.resume'
    checkpoint=checkpoint_params(checkpoint_path); check()
    if ply['gaussians'] != count or checkpoint['gaussians'] != count or checkpoint['iteration'] != steps:
        raise WorkerError('Full PLY/checkpoint/terminal iteration or Gaussian count mismatch')
    opt=checkpoint['params']['optimization']; data=checkpoint['params']['dataset']
    if (opt['iterations'] != steps or opt['max_cap'] != cap or opt['strategy'] != 'mrnf' or opt['use_depth_loss'] is not False
            or opt.get('enable_eval') is not True or data['test_every'] != request['options']['testEvery'] or data['resize_factor'] != 1):
        raise WorkerError('Checkpoint actual training parameters differ from request')
    def config_equal(actual,expected):
        if type(expected) in (int,float):
            return type(actual) in (int,float) and math.isfinite(actual) and math.isclose(actual,expected,rel_tol=2e-6,abs_tol=1e-10)
        if isinstance(expected,list):
            return isinstance(actual,list) and len(actual)==len(expected) and all(config_equal(a,b) for a,b in zip(actual,expected))
        return type(actual) is type(expected) and actual==expected
    if any(not config_equal(opt.get(k),v) for k,v in request['trainer']['optimizationConfig'].items()):
        raise WorkerError('Checkpoint optimization differs from exact intended configuration')
    evaluations=[]; metrics=out/'artifacts/train/metrics.csv'
    if metrics.exists():
        with metrics.open(newline='') as stream:
            for row in csv.DictReader(stream):
                e={'iteration':int(row['iteration']),'psnr':float(row['psnr']),'ssim':float(row['ssim']),
                   'secondsPerImage':float(row['time_per_image']),'gaussians':int(row['num_gaussians'])}
                if (not all(math.isfinite(e[k]) for k in ('psnr','ssim','secondsPerImage')) or not -1<=e['ssim']<=1
                        or e['secondsPerImage']<0 or not 0<e['gaussians']<=cap or not 0<e['iteration']<=steps):
                    raise WorkerError('Invalid evaluation metrics')
                evaluations.append(e)
    if len({e['iteration'] for e in evaluations}) != len(evaluations): raise WorkerError('Duplicate evaluation iteration')
    if not evaluations or evaluations[-1]['iteration'] != steps or evaluations[-1]['gaussians'] != count:
        raise WorkerError('Missing/mismatched final scheduled evaluation')
    pngs=[]
    dimensions={(f['width']*2+4,f['height']) for f in request['dataset']['frames'] if f['split']=='heldout'}
    for e in evaluations:
        folder=out/'artifacts/train'/f'eval_step_{e["iteration"]}'
        images=sorted(folder.glob('*.png'))
        if len(images) != len(request['dataset']['evaluation']['heldout']): raise WorkerError('Incomplete heldout evaluation images')
        for p in images:
            check(); png=validate_png(p)
            if (png['width'],png['height']) not in dimensions: raise WorkerError('Evaluation comparison dimensions differ from input cameras')
            pngs.append({'path':p.relative_to(out/'artifacts').as_posix(),**png})
    if set(out.glob('artifacts/train/eval_step_*')) != {out/'artifacts/train'/f'eval_step_{e["iteration"]}' for e in evaluations}:
        raise WorkerError('Evaluation folder lacks matching metrics')
    inventory=[]
    for p in sorted((out/'artifacts').rglob('*')):
        if p.is_file(): inventory.append({'path':p.relative_to(out/'artifacts').as_posix(),'bytes':p.stat().st_size,'sha256':sha(p,check)})
    undistortion=[{'inputWidth':int(w),'inputHeight':int(h),'outputWidth':int(ow),'outputHeight':int(oh)}
                  for w,h,ow,oh in re.findall(r'Undistort: (\d+)x(\d+) -> (\d+)x(\d+)',log)]
    return {'finalGaussians':count,'requestedIterations':steps,'checkpointIteration':checkpoint['iteration'],
            'evaluations':evaluations,'evaluationStatus':'measured-at-trainer-iteration' if evaluations else 'not-measured',
            'trainingSeconds':float(perf[-1][0]),'averageIterationsPerSecond':float(perf[-1][1]),
            'bodyValidationMatchesTrainer':True,'trainViews':int(split[-1][0]),'validationViews':int(split[-1][1]),
            'actualTrainingParameters':opt,'artifacts':inventory,'plyValidation':ply,'evaluationImages':pngs,
            'splatPaths':['artifacts/train/scene.ply'],'trainOutput':'artifacts/train',
            'evaluationIdentityEvidence':{'status':'input-split-count-and-dimensions-verified',
                'heldoutImageIds':request['dataset']['evaluation']['heldoutImageIds'],
                'heldoutNames':request['dataset']['evaluation']['heldout'],'undistortion':undistortion,
                'exactRawSourcePixelMatch':False,
                'limitations':'Native asynchronous evaluation PNG numbering is not an image ID. Input camera IDs/split hashes, output count and dimensions are verified; per-PNG source identity is not proven. Undistortion can alter Orin GT pixels.'}}


class CommandBoundary:
    """No shell=True; bounded SSH with cancellable upload/download/remote commands."""
    def run(self, argv, *, input_bytes=b'', timeout=30, check=lambda: None):
        with tempfile.TemporaryFile() as stdin, tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            stdin.write(input_bytes); stdin.seek(0)
            proc=subprocess.Popen(argv,stdin=stdin,stdout=stdout,stderr=stderr,start_new_session=True)
            end=time.monotonic()+timeout
            try:
                while proc.poll() is None:
                    check()
                    if time.monotonic()>=end:
                        error_type=SSHConnectionError if argv[0]=='ssh' else WorkerError
                        raise error_type('Command deadline exceeded: '+argv[0])
                    time.sleep(.1)
                stdout.seek(0); stderr.seek(0)
                body=stdout.read().decode('utf8',errors='replace'); error=stderr.read().decode('utf8',errors='replace')
                if proc.returncode:
                    error_type=SSHConnectionError if argv[0]=='ssh' and proc.returncode==255 else WorkerError
                    raise error_type(f'{argv[0]} exited {proc.returncode}: {(body+error)[-2000:]}')
                return body
            finally:
                if proc.poll() is None:
                    # This is the local SSH/SCP subprocess group created above, never a remote PID.
                    os.killpg(proc.pid,signal.SIGTERM)
                    try: proc.wait(timeout=1)
                    except subprocess.TimeoutExpired: os.killpg(proc.pid,signal.SIGKILL); proc.wait()


class Remote:
    ACTIONS={'probe','initialize','unpack','start','status','cancel','cleanup','archive'}
    def __init__(self,boundary=None): self.boundary=boundary or CommandBoundary()
    def call(self,action,spec=None,*,timeout=30,check=lambda:None):
        if action not in self.ACTIONS: raise WorkerError('Remote action not allowlisted')
        if action!='probe' and spec is None: raise WorkerError('Remote action requires validated ownership')
        if spec is not None: validate_spec(spec)
        source=remote_script_bytes()
        if action in ('initialize','unpack','start') and hashlib.sha256(source).hexdigest()!=spec.get('remoteSha256'):
            raise WorkerError('Remote script differs from the hash-bound launch control')
        code=source.decode('utf8')
        native=base64.b64encode((HERE/'reconstruct_v2_job.cs').read_bytes()).decode()
        data=base64.b64encode(canonical(spec or {})).decode()
        script=f"& {{\n{code}\n}} -Action '{action}' -SpecBase64 '{data}' -NativeBase64 '{native}'\n"
        bootstrap='$c=[Console]::In.ReadToEnd(); & ([scriptblock]::Create($c))'
        encoded=base64.b64encode(bootstrap.encode('utf-16le')).decode()
        argv=['ssh',*SSH_OPTIONS,TARGET,'"C:\\Program Files\\PowerShell\\7\\pwsh.exe" -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -EncodedCommand '+encoded]
        output=self.boundary.run(argv,input_bytes=script.encode(),timeout=timeout,check=check)
        try: response=strict_json(output.strip().lstrip('\ufeff'))
        except (ValueError,WorkerError) as exc: raise WorkerError('Invalid remote JSON response') from exc
        if not response.get('ok'): raise WorkerError(response.get('error','Remote command failed'))
        return response['result']
    def transfer(self,local,remote_name,spec,*,download=False,timeout=300,check=lambda:None):
        validate_spec(spec)
        if remote_name not in {'input.tar.gz','reconstruct_v2_remote.ps1','reconstruct_v2_job.cs','control.json','outputs.tar.gz'}:
            raise WorkerError('Transfer name not allowlisted')
        if not download and remote_name=='reconstruct_v2_remote.ps1' and sha(no_links(local),check)!=spec.get('remoteSha256'):
            raise WorkerError('Staged remote script hash mismatch; upload refused')
        endpoint=TARGET+':'+spec['remote'].replace('\\','/')+'/'+remote_name
        paths=[endpoint,str(no_links(local))] if download else [str(no_links(local)),endpoint]
        return self.boundary.run(['scp','-O',*SSH_OPTIONS,*paths],timeout=timeout,check=check)


def task_arguments(spec):
    root=spec['remote']
    return ('-NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File '+root+'\\reconstruct_v2_remote.ps1'
            +' -Action guardian -SpecPath '+root+'\\control.json -SpecSha256 '+spec['specHash'])


def validate_spec(spec):
    run=spec.get('runId','')
    if (not re.fullmatch('[0-9a-f]{32}',run) or spec.get('remote') != 'C:\\Splat\\splat-sites\\reconstruct-v2-'+run
            or spec.get('task') != 'Codex-ReconstructV2-'+run or spec.get('job') != 'Global\\Arachnid-ReconstructV2-'+run
            or spec.get('binary') != BINARY or spec.get('binarySha256') != BINARY_SHA):
        raise WorkerError('Durable ownership state failed allowlist validation')
    hex_sha(spec['requestSha256']); hex_sha(spec['specHash'])
    core={k:v for k,v in spec.items() if k not in ('specHash','taskArguments')}
    if hashlib.sha256(canonical(core)).hexdigest() != spec['specHash'] or spec['taskArguments'] != task_arguments(spec):
        raise WorkerError('Durable ownership state hash mismatch')


def load_gpu_policy(source=None):
    """Read the literal JSON used by the actual PowerShell probe and guardian."""
    source=no_links(HERE/'reconstruct_v2_remote.ps1').read_bytes() if source is None else source
    code=source.decode('utf8').replace('\r\n','\n')
    begin="$GpuIdlePolicyJson = @'\n"; end="\n'@\n$GpuIdlePolicy ="
    if code.count(begin)!=1 or code.count(end)!=1:
        raise WorkerError('Missing or ambiguous shared GPU policy in remote worker')
    raw=code.split(begin,1)[1].split(end,1)[0]
    policy=strict_json(raw)
    if (not isinstance(policy,dict) or policy.get('maxUsedMemoryMiB')!=1024 or policy.get('maxUtilizationPercent')!=10
            or policy.get('maxPid')!=4294967295 or not isinstance(policy.get('processRowPattern'),str)
            or not isinstance(policy.get('desktopPaths'),list) or not policy['desktopPaths']
            or any(not isinstance(p,str) or not p.startswith('c:\\') or any(c in p for c in '*?[]') or '..' in p.split('\\')
                   for p in policy['desktopPaths'])):
        raise WorkerError('Invalid shared GPU policy; explicit trusted paths and idle limits required')
    return raw,policy


GPU_IDLE_POLICY_JSON,GPU_IDLE_POLICY=load_gpu_policy()


def gpu_policy_sha():
    return hashlib.sha256(GPU_IDLE_POLICY_JSON.encode('utf8')).hexdigest()


def remote_script_bytes():
    source=no_links(HERE/'reconstruct_v2_remote.ps1').read_bytes()
    if load_gpu_policy(source)[0]!=GPU_IDLE_POLICY_JSON:
        raise WorkerError('Remote GPU policy changed; reload worker before invoking')
    return source


def gpu_availability(probe):
    """Reassess the legacy desktop-name veto without weakening telemetry gates."""
    gpu=probe.get('gpu')
    if not isinstance(gpu,dict) or not isinstance(gpu.get('name'),str) or not gpu['name'].strip():
        raise WorkerError('CUDA idle state is unverifiable: missing GPU identity')
    for key in ('memoryMiB','usedMemoryMiB','utilizationPercent'):
        number=gpu.get(key)
        if type(number) not in (int,float) or not math.isfinite(number):
            raise WorkerError('CUDA idle state is unverifiable: invalid '+key)
    total,used,util=(gpu[k] for k in ('memoryMiB','usedMemoryMiB','utilizationPercent'))
    if not (total>0 and 0<=used<=total and 0<=util<=100):
        raise WorkerError('CUDA idle state is unverifiable: GPU telemetry out of range')
    if type(probe.get('idle')) is not bool or not isinstance(probe.get('apps'),list):
        raise WorkerError('CUDA idle state is unverifiable: missing idle/process evidence')
    desktop=[]; blocking=[]
    for line in probe['apps']:
        if not isinstance(line,str): raise WorkerError('CUDA idle state is unverifiable: invalid GPU process row')
        if not line.strip(): continue
        match=re.fullmatch(GPU_IDLE_POLICY['processRowPattern'],line)
        if not match:
            raise WorkerError('CUDA idle state is unverifiable: malformed GPU process row')
        pid=int(match[1]); name=(match[2] if match[2] is not None else match[3]).strip()
        if not name: raise WorkerError('CUDA idle state is unverifiable: missing GPU process name')
        if pid>GPU_IDLE_POLICY['maxPid']: raise WorkerError('CUDA idle state is unverifiable: invalid GPU PID')
        entry={'pid':pid,'name':name}
        (desktop if name.lower() in GPU_IDLE_POLICY['desktopPaths'] else blocking).append(entry)
    reasons=[]
    if used>GPU_IDLE_POLICY['maxUsedMemoryMiB']: reasons.append(f'{used:g} MiB used (idle limit {GPU_IDLE_POLICY["maxUsedMemoryMiB"]} MiB)')
    if util>GPU_IDLE_POLICY['maxUtilizationPercent']: reasons.append(f'{util:g}% utilization (idle limit {GPU_IDLE_POLICY["maxUtilizationPercent"]}%)')
    if blocking:
        reasons.append('compute or unknown GPU processes: '+', '.join(f'{p["name"]} (PID {p["pid"]})' for p in blocking))
    if not reasons and not probe['idle'] and not desktop:
        raise WorkerError('CUDA idle state is unverifiable: remote busy state has no desktop explanation')
    if 'idlePolicySha256' in probe and (probe['idlePolicySha256']!=gpu_policy_sha() or probe['idle']!=(not reasons)):
        raise WorkerError('CUDA idle state is unverifiable: remote policy/classification mismatch')
    return {**probe,'reportedIdle':probe['idle'],'idle':not reasons,
            'desktopProcesses':desktop,'blockingProcesses':blocking}, 'CUDA GPU is occupied: '+'; '.join(reasons) if reasons else None


def local_tailscale_status(*,run=None):
    """Read only the local backend state; never expose peers or an auth URL."""
    try:
        result=(run or subprocess.run)(['tailscale','status','--json'],capture_output=True,text=True,timeout=2,check=False)
    except FileNotFoundError as exc: raise WorkerError('Tailscale CLI not found') from exc
    except subprocess.TimeoutExpired as exc: raise WorkerError('Tailscale status timed out after 2 seconds') from exc
    try:
        state=strict_json(result.stdout).get('BackendState')
        if not isinstance(state,str) or not state: raise ValueError('Missing BackendState')
    except (ValueError,AttributeError,WorkerError) as exc:
        raise WorkerError(f'Tailscale status returned invalid JSON/state (exit {result.returncode})') from exc
    # NeedsLogin can be reported with a nonzero exit; the JSON state is the evidence.
    return {'backendState':state}


def capabilities(remote=None,target=TARGET,*,local_status=None):
    if target != TARGET: raise WorkerError('Target is not allowlisted')
    value={'id':TARGET,'label':'Scanstation 2 · Windows RTX 2080','available':False,'reason':None,'profileId':PROFILE,
           'jobKinds':['reconstruct_v2'],'limits':{'minIterations':1,'maxIterations':7000,'minGaussians':50000,'maxGaussians':1500000,
           'iterations':{'min':1,'max':7000},'gaussians':{'min':50000,'max':1500000},
           'timeoutSeconds':1200,'strategy':['mrnf'],'depthModes':['off']},'gpu':None,
           'binary':{'path':BINARY,'sha256':BINARY_SHA,'version':'0.5.3'},'binarySha256':BINARY_SHA,
           'unavailableProfiles':[{'id':'lichtfeld-current-fork-cuda','reason':'Separate current-fork runtime has not been verified'}]}
    # An injected remote must never trigger an implicit probe of the developer's Mac.
    diagnose=local_status if local_status is not None else local_tailscale_status if remote is None else None
    try:
        probe=(remote if remote is not None else Remote()).call('probe',timeout=35)
        if not isinstance(probe,dict): raise WorkerError('Invalid remote capability response')
        if probe['executableSha256'] != BINARY_SHA: raise WorkerError('Pinned executable changed')
        value.update(gpu=probe.get('gpu'),probe=probe)
        probe,reason=gpu_availability(probe)
        value.update(available=probe['idle'],probe=probe,reason=reason)
    except Exception as exc:
        value['reason']=str(exc)
        if isinstance(exc,SSHConnectionError) and diagnose is not None:
            try:
                status=diagnose()
                state=status.get('backendState')
                if not isinstance(state,str) or not state: raise WorkerError('Tailscale backend state is unverifiable')
                value['diagnostics']={'tailscale':{'backendState':state}}
                if state=='NeedsLogin':
                    value['hint']='Tailscale sign-in required. Open Tailscale on this Mac, sign in, then check GPU again.'
            except Exception as diagnostic_error:
                value['diagnostics']={'tailscale':{'error':str(diagnostic_error)}}
    return value


def reconcile(out,remote=None,seconds=30):
    """Cancellation tombstone persists across uploads, process crashes and reconnects."""
    out=no_links(out); remote=remote or Remote(); end=time.monotonic()+seconds
    (out/'cancel.flag').touch(exist_ok=True)
    state_path=out/'worker-state.json'
    if not state_path.exists():
        # Never infer no remote launch from missing/corrupt ownership state.
        result={'confirmed':False,'reason':'Ownership state missing; remote closure unknown'}
        save(out/'cancellation-result.json',result); return result
    try:
        state=strict_json(no_links(state_path).read_bytes())
        if (state.get('schema')!='arachnid.reconstruction-worker-ownership/v1' or state.get('out')!=str(out)
                or state.get('target')!=TARGET or type(state.get('remoteAttempted')) is not bool
                or type(state.get('localPID')) is not int or state['localPID']<=0
                or not re.fullmatch('[0-9a-f]{32}',state.get('localOwnerId',''))):
            raise WorkerError('Unknown or inconsistent durable ownership state')
        hex_sha(state['requestSha256'])
        if state['remoteAttempted'] is False and (state.get('spec') or state.get('state') not in ('validating','verifying','packaging','cancelled','failed')):
            raise WorkerError('Cannot establish pre-remote cancellation ownership')
    except Exception as exc:
        result={'confirmed':False,'reason':'Unreadable/unknown ownership: '+str(exc)}
        save(out/'cancellation-result.json',result); return result
    if state['remoteAttempted'] is False:
        result={'confirmed':True,'reason':'Cancelled before any remote launch or initialization'}
    else:
        try:
            spec=state['spec']; validate_spec(spec)
            status=remote.call('cancel',spec,timeout=min(12,max(.1,end-time.monotonic())))
            while not status.get('closed') and time.monotonic()<end-3:
                time.sleep(.5)
                status=remote.call('status',spec,timeout=min(8,max(.1,end-time.monotonic()-2)))
            if not status.get('closed'): raise WorkerError('Owned remote task/process tree closure not yet verified')
            status=remote.call('cleanup',spec,timeout=min(8,max(.1,end-time.monotonic())))
            if not status.get('closed') or status.get('taskState') != 'Absent': raise WorkerError('Task removal/remote closure unverified')
            result={'confirmed':True,'reason':'Owned remote trainer tree closed and owned task removed'}
        except Exception as exc: result={'confirmed':False,'reason':str(exc)}
    save(out/'cancellation-result.json',result)
    return result


def record_reconciliation(out,result):
    """After a crashed worker, reconcile its receipt without racing a still-live writer."""
    out=no_links(out); state_path=out/'worker-state.json'
    if not state_path.is_file(): return
    with (out/'worker.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: return
        try: state=strict_json(no_links(state_path).read_bytes())
        except Exception: return
        if state.get('schema')!='arachnid.reconstruction-worker-ownership/v1' or state.get('out')!=str(out): return
        path=out/'result.json'
        try: receipt=strict_json(no_links(path).read_bytes()) if path.exists() else {}
        except Exception: receipt={}
        status='cancelled' if result['confirmed'] else 'interrupted'
        if receipt.get('state')=='completed' and result['confirmed']: return
        receipt.update(schema='arachnid.reconstruction-worker-result/v2',state=status,status=status,
                       qualityStatus='review-required',requestSha256=state.get('requestSha256'),
                       host=TARGET,profileId=PROFILE,binarySha256=BINARY_SHA,remoteCleanup=result)
        state.update(state=status,remoteCleanup=result,reconciledAt=now())
        save(state_path,state); save(path,receipt); save(out/'report.json',receipt)


class Worker:
    def __init__(self,request_path,request_sha,out,*,target=TARGET,remote=None):
        if target!=TARGET: raise WorkerError('Target is not allowlisted')
        self.path=no_links(request_path); self.request_sha=request_sha; self.out=no_links(out)
        self.remote=remote or Remote(); self.cancelled=False; self.deadline=time.monotonic()+1200
        self.state={'schema':'arachnid.reconstruction-worker-ownership/v1','requestSha256':request_sha,
                    'requestPath':str(self.path),'out':str(self.out),'target':target,'localPID':os.getpid(),
                    'localOwnerId':uuid.uuid4().hex,'remoteAttempted':False,'state':'validating','createdAt':now()}
    def check(self):
        if self.cancelled or (self.out/'cancel.flag').exists(): raise Cancelled('Cancellation requested')
        if time.monotonic()>=self.deadline: raise WorkerError('Local hard deadline reached')
    def stage(self,stage,**fields):
        self.check(); self.state['state']=stage; save(self.out/'worker-state.json',self.state); emit(stage,**fields)
    def call(self,action,timeout=30):
        self.check()
        return self.remote.call(action,self.state['spec'],timeout=min(timeout,max(.1,self.deadline-time.monotonic())),check=self.check)
    def download_progress(self,path,total_bytes):
        last_emitted=None
        def check_download():
            nonlocal last_emitted
            self.check() # Cancellation/deadline must run even during the throttle interval.
            tick=time.monotonic()
            if last_emitted is not None and tick-last_emitted<1: return
            try: received=path.stat().st_size
            except FileNotFoundError: received=0
            self.state['collection']={'bytes':received,'totalBytes':total_bytes}
            save(self.out/'worker-state.json',self.state)
            emit('collecting',bytes=received,totalBytes=total_bytes,progress=min(received/total_bytes,1),
                 message=f'Receiving output archive · {received/1024**2:.1f} / {total_bytes/1024**2:.1f} MiB')
            last_emitted=tick
        return check_download
    def execute(self):
        self.out.mkdir(parents=True,exist_ok=True)
        lock=(self.out/'worker.lock').open('a')
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: lock.close(); raise WorkerError('Another worker owns this staging path')
        if any(p.name!='worker.lock' for p in self.out.iterdir()):
            lock.close(); raise WorkerError('Existing worker state: use cancel --out to reconcile; never relaunch in place')
        old_handlers={}
        def stop(signum,frame): self.cancelled=True
        for s in (signal.SIGTERM,signal.SIGINT): old_handlers[s]=signal.signal(s,stop)
        result={'schema':'arachnid.reconstruction-worker-result/v2','status':'failed','state':'failed',
                'qualityStatus':'review-required','requestSha256':self.request_sha,'sourceDataset':str(self.path.parent/'dataset'),
                'host':TARGET,'profileId':PROFILE,'binary':BINARY,'binarySha256':BINARY_SHA,'executableSha256':BINARY_SHA,
                'exitCode':None,'bodyValidationMatchesTrainer':False,'artifacts':[],'remoteCleanup':{'confirmed':False,'reason':'Not checked'}}
        save(self.out/'worker-state.json',self.state)
        try:
            self.stage('verifying',message='Verifying exact request bytes and complete immutable input hashes')
            request,dataset=load_request(self.path,self.request_sha,self.check)
            result.update(requestedIterations=request['options']['iterations'],sourceDataset=str(dataset),
                          sourceCapture=request['source'],initialization=request['dataset']['initialization'],scale=request['dataset']['scale'])
            self.stage('packaging',message='Packaging verified snapshot')
            archive=self.out/'input.tar.gz'
            with tarfile.open(archive,'w:gz') as tar:
                tar.add(self.path,arcname='request.json',recursive=False)
                tar.add(self.path.parent/'optimization.json',arcname='optimization.json',recursive=False)
                for item in request['dataset']['inventory']:
                    self.check(); tar.add(dataset/item['path'],arcname='dataset/'+item['path'],recursive=False)
            # Hash again after archive creation; the remote additionally verifies each extracted byte.
            load_request(self.path,self.request_sha,self.check)
            verify_input_archive(archive,request,self.request_sha,self.check)
            run=uuid.uuid4().hex; root='C:\\Splat\\splat-sites\\reconstruct-v2-'+run
            argv=[BINARY,*trainer_argv(request['options'])]
            argv[argv.index('--data-path')+1]=root+'\\dataset'
            argv[argv.index('--output-path')+1]=root+'\\artifacts\\train'
            argv[argv.index('--config')+1]=root+'\\optimization.json'
            remote_script=self.out/'reconstruct_v2_remote.ps1'
            remote_script.write_bytes(remote_script_bytes())
            core={'runId':run,'remote':root,'task':'Codex-ReconstructV2-'+run,'job':'Global\\Arachnid-ReconstructV2-'+run,
                  'binary':BINARY,'binarySha256':BINARY_SHA,'requestSha256':self.request_sha,
                  'inputArchiveSha256':sha(archive,self.check),'remoteSha256':sha(remote_script,self.check),
                  'nativeSha256':sha(HERE/'reconstruct_v2_job.cs'),'commandLine':subprocess.list2cmdline(argv)}
            save(self.out/'control.json',core)
            spec={**core,'specHash':sha(self.out/'control.json')}; spec['taskArguments']=task_arguments(spec)
            self.state.update(spec=spec,remoteAttempted=True)
            self.stage('uploading',message='Staging to unique owned Windows directory')
            self.call('initialize')
            for path in (archive,remote_script,HERE/'reconstruct_v2_job.cs',self.out/'control.json'):
                self.remote.transfer(path,path.name,spec,timeout=min(300,max(.1,self.deadline-time.monotonic())),check=self.check)
            self.stage('remote-verification',message='Verifying request SHA256, binary and every extracted input on Windows')
            self.call('unpack',timeout=300)
            self.stage('launching',message='Registering owned task with remote 1200-second deadline')
            self.call('start',timeout=60)
            self.stage('training',message='Polling actual trainer output')
            last=None
            while True:
                self.check(); status=self.call('status')
                clean=re.sub(r'\x1b\[[0-9;]*[A-Za-z]','',status.get('logTail',''))
                progress=re.findall(r'(\d+)/(\d+)\s*\|\s*Loss:',clean)
                if progress:
                    it,total=map(int,progress[-1])
                    if total != request['options']['iterations'] or not 0<=it<=total: raise WorkerError('Trainer progress iteration mismatch')
                    if it!=last: emit('training',iteration=it,total=total,progress=it/total); last=it
                if status.get('closed') and status.get('completion'):
                    completion=status['completion']
                    save(self.out/'remote-completion.json',completion)
                    if completion.get('exitCode')!=0 or completion.get('error') or completion.get('treeClosed') is not True:
                        detail=completion.get('error') or f'exitCode {completion.get("exitCode", "unknown")}'
                        raise WorkerError('Remote trainer failure: '+str(detail))
                    break
                time.sleep(.5)
            self.stage('collecting',message='Collecting hash-verified output archive')
            package=self.call('archive',timeout=180); hex_sha(package['sha256'])
            if type(package['bytes']) is not int or not 0<package['bytes']<=MAX_ARCHIVE: raise WorkerError('Output archive size outside limit')
            local_archive=self.out/'outputs.tar.gz'
            self.state['outputArchive']={'path':'outputs.tar.gz','bytes':package['bytes'],'sha256':package['sha256']}
            self.state['collection']={'bytes':0,'totalBytes':package['bytes']}
            self.stage('collecting',message='Output archive ready for transfer',bytes=0,
                       totalBytes=package['bytes'],archiveSha256=package['sha256'])
            check_download=self.download_progress(local_archive,package['bytes'])
            self.remote.transfer(local_archive,'outputs.tar.gz',spec,download=True,
                                 timeout=min(600,max(.1,self.deadline-time.monotonic())),check=check_download)
            self.check()
            self.state['collection']['bytes']=local_archive.stat().st_size
            self.stage('validating',message='Verifying output archive SHA256 and extracting artifacts',
                       bytes=self.state['collection']['bytes'],totalBytes=package['bytes'])
            if local_archive.stat().st_size!=package['bytes'] or sha(local_archive,self.check)!=package['sha256']:
                raise WorkerError('Collected archive SHA256/size mismatch')
            unpacked=self.out/'collection'; safe_extract(local_archive,unpacked,self.check)
            for name in ('completion.json','input-verification.json'):
                meta=strict_json((unpacked/name).read_bytes())
                if meta.get('requestSha256')!=self.request_sha: raise WorkerError('Collected request identity mismatch')
            self.stage('validating',message='Checking complete PLY body, checkpoint, terminal and scheduled evaluation')
            validated=validate_outputs(unpacked,request,self.check)
            closure=self.call('cleanup')
            if not closure.get('closed') or closure.get('taskState')!='Absent': raise WorkerError('Remote closure/task removal not confirmed')
            self.check()
            os.replace(unpacked/'artifacts',self.out/'artifacts')
            result.update(validated,status='success',state='completed',exitCode=0,runId=run,
                          remoteCleanup={'confirmed':True,'reason':'Owned trainer tree closed and task removed'},
                          outputArchiveSha256=package['sha256'],depthLossEnabled=False,
                          limits=['RGB objective; depth/thermal losses unavailable.',
                                  'Quality requires review; training completion is not geometry acceptance.',
                                  'Metrics are trainer-iteration evaluations, not independent post-export renders.'])
            result['plyValidation']['path']='artifacts/train/scene.ply'
            exit_code=0
        except Exception as exc:
            cleanup=reconcile(self.out,self.remote,seconds=30)
            state='cancelled' if isinstance(exc,Cancelled) or self.cancelled or (self.out/'cancel.flag').exists() and str(exc)=='Cancellation requested' else 'failed'
            if not cleanup['confirmed']: state='interrupted'
            result.update(state=state,status=state,error=str(exc),remoteCleanup=cleanup)
            exit_code=130 if state=='cancelled' else 2
        finally:
            self.state.update(state=result['state'],remoteCleanup=result['remoteCleanup'],finishedAt=now())
            save(self.out/'worker-state.json',self.state)
            save(self.out/'result.json',result); save(self.out/'report.json',result)
            (self.out/'REPORT.md').write_text('Reconstruction V2 worker\n\nState: '+result['state']+'. Quality: review-required.\n\n'
                                            +'Request SHA256: '+str(self.request_sha)+'\n\n'
                                            +result['remoteCleanup']['reason']+'\n\n'
                                            +(result.get('error') or 'Execution artifacts await the main staging gate and visual review.')+'\n')
            for s,handler in old_handlers.items(): signal.signal(s,handler)
            lock.close()
        emit(result['state'],message=result.get('error','Validated artifacts staged for the main gate'),
             resultPath=str(self.out/'result.json'),remoteCleanup=result['remoteCleanup'])
        return exit_code


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub=parser.add_subparsers(dest='action',required=True)
    probe=sub.add_parser('capabilities'); probe.add_argument('--target',required=True,choices=[TARGET])
    execute=sub.add_parser('execute'); execute.add_argument('--target',required=True,choices=[TARGET])
    execute.add_argument('--request',type=Path,required=True); execute.add_argument('--request-sha256',required=True)
    execute.add_argument('--out',type=Path,required=True)
    cancel=sub.add_parser('cancel'); cancel.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(argv)
    try:
        if args.action=='capabilities': print(json.dumps(capabilities(target=args.target))); return 0
        if args.action=='cancel':
            result=reconcile(args.out); record_reconciliation(args.out,result)
            print(json.dumps(result)); return 0 if result['confirmed'] else 2
        return Worker(args.request,args.request_sha256,args.out,target=args.target).execute()
    except Exception as exc:
        emit('failed',message=str(exc)); return 2


if __name__=='__main__': sys.exit(main())
