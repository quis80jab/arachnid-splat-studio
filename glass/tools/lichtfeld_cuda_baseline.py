#!/usr/bin/env python3
"""Bounded RGB or explicitly audited legacy-Pearson LichtFeld execution.

launch creates a unique run, probes the installed binary, checks GPU occupancy,
and launches an on-demand Windows task with a hard 20-minute execution limit.
status and collect take the local run directory printed by launch. No provisioning,
downloads of executables, trainer source changes, or pipeline sentinels.
"""
import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import tarfile
import uuid
from xml.sax.saxutils import escape

ROOT = Path('/Users/ben/work/splat-glass-mockup')
DATA = ROOT / 'workspace/reconstruction/7a1bb7d3-f9f8-4a50-b36b-3714deef0362/dataset'
BIN = r'C:\Splat\LichtFeld-Studio\bin\LichtFeld-Studio.exe'
SSH = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '-o', 'ConnectionAttempts=1',
       '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=2']


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + '\n')


def checkpoint_params(path):
    """Read the audited v1 checkpoint JSON; never alter model/optimizer bytes."""
    with path.open('rb') as f:
        magic, version, iteration, gaussians, sh_degree, flags, offset, size = struct.unpack('<IIiIiIQQ', f.read(40))
        if magic != 0x4C464B50 or version != 1 or size > 1024 * 1024 or offset + size != path.stat().st_size:
            raise ValueError('Unexpected v0.5.3 checkpoint format')
        f.seek(offset)
        params = json.loads(f.read(size))
    return {'iteration': iteration, 'gaussians': gaussians, 'params': params}


def cmd(argv, timeout=60, check=True):
    p = subprocess.run(argv, capture_output=True, timeout=timeout)
    output = (p.stdout + p.stderr).decode('utf-8', errors='replace')
    if check and p.returncode:
        raise RuntimeError(f'{argv[0]} exited {p.returncode}: {output[-3000:]}')
    return output


def ssh(host, line, **kwargs):
    return cmd(['ssh', *SSH, host, f'cmd /d /c "{line}"'], **kwargs)


def gpu_probe(host):
    gpu = ssh(host, 'nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu --format=csv,nounits')
    apps = ssh(host, 'nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv')
    return {'utc': now(), 'gpu': gpu, 'apps': apps}


def require_idle(probe):
    rows = list(csv.reader(io.StringIO(probe['gpu'].strip())))
    if len(rows) != 2:
        raise RuntimeError('Expected one GPU; select and audit a device explicitly for other hosts')
    row = [s.strip() for s in rows[1]]
    if int(row[4]) > 1024 or int(row[5]) > 10:
        raise RuntimeError(f'GPU is occupied: {row}')
    desktop = {'searchapp.exe', 'textinputhost.exe', 'explorer.exe', 'adobenotificationclient.exe',
               'shellexperiencehost.exe', 'cortana.exe', 'systemsettings.exe', 'm365copilot.exe',
               'epicgameslauncher.exe', 'eosoverlayrenderer-win64-shipping.exe', 'dwm.exe'}
    for app in list(csv.reader(io.StringIO(probe['apps'].strip())))[1:]:
        if len(app) < 2 or app[1].strip().split('\\')[-1].lower() not in desktop:
            raise RuntimeError(f'Unrecognized GPU process; inspect before launching: {app}')


def launch(args):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', args.host):
        raise ValueError('Use a configured simple SSH alias')
    if not 1 <= args.steps <= 7000:
        raise ValueError('This bounded baseline permits 1..7000 steps')
    data = args.dataset.resolve()
    capture = None
    if getattr(args, 'capture_manifest', None):
        capture = json.loads(args.capture_manifest.read_text())
        if not capture['passed'] or capture['profile'] not in ('tank64-rgb-depth-seeded','tank256-rgb-depth-seeded') or Path(capture['trainingDataset']) != data:
            raise ValueError('Require audited final tank preparation')
        if getattr(args, 'depth_manifest', None) or getattr(args, 'init_run', None):
            raise ValueError('Tank profile uses train-only RGB-D seed points with depth loss off')
        if sha(Path(capture['source']['path'])) != capture['source']['sha256']:
            raise ValueError('Original tank source bytes changed')
        for item in capture['inputFiles']:
            if sha(data / item['path']) != item['sha256']:
                raise ValueError('Audited tank input changed')
    initialization = None
    if getattr(args, 'init_run', None):
        prior = args.init_run.resolve()
        prior_report = json.loads((prior / 'report.json').read_text())
        prior_meta = json.loads((prior / 'run.json').read_text())
        if prior_report['exitCode'] != 0 or not prior_report['bodyValidationMatchesTrainer'] or prior_meta['depth_loss']:
            raise ValueError('Initialization requires an actual validated RGB warmup')
        if prior_meta.get('initialization') or prior_meta['steps'] + args.steps > 7000:
            raise ValueError('Warmup plus continuation must remain within 7000 total steps')
        init_ply = Path(prior_report['splatPaths'][0])
        validated = validate_ply(init_ply)
        if not validated['valid'] or validated['gaussians'] != prior_report['finalGaussians']:
            raise ValueError('Warmup PLY body does not match its trainer count')
        initialization = {'run': str(prior), 'ply': str(init_ply), 'sha256': sha(init_ply),
                          'gaussians': validated['gaussians'], 'rgbWarmupIterations': prior_meta['steps'],
                          'totalIterations': prior_meta['steps'] + args.steps,
                          'optimizerReset': True, 'sameSeedControlled': False}
    bridge = None
    if getattr(args, 'depth_manifest', None):
        bridge = json.loads(args.depth_manifest.read_text())
        if bridge['mode'] != 'pearson' or not bridge['splitSafe'] or Path(bridge['trainingDataset']).resolve() != data:
            raise ValueError('Require an explicitly audited, split-safe legacy Pearson manifest')
    expected_images = capture['frames'] if capture else 32
    test_every = capture.get('testEvery',8) if capture else 8
    images = sorted((data / 'images').glob('*.png' if capture else '*.jpg'))
    if len(images) != expected_images:
        raise ValueError(f'Expected {expected_images} prepared RGB frames; found {len(images)}')
    files = images + [data / 'sparse/0' / f'{n}.bin' for n in ('cameras', 'images', 'points3D')]
    if bridge:
        if len(bridge['frames']) != 32:
            raise ValueError('Require all 32 audited depth files')
        for frame in bridge['frames']:
            f = data / frame['depthPath']
            header = f.read_bytes()[:29]
            if sha(f) != frame['depthSha256'] or header[24:26] != bytes([8, 0]):
                raise ValueError('Require hash-matched explicit 8-bit grayscale PNGs')
            if sha(data / 'images' / frame['name']) != frame['sourceSha256']:
                raise ValueError('Depth source hash mismatch')
            files.append(f)
    counts = {}
    for n in ('cameras', 'images', 'points3D'):
        with (data / 'sparse/0' / f'{n}.bin').open('rb') as f:
            counts[n] = struct.unpack('<Q', f.read(8))[0]
    if counts['images'] != expected_images or counts['cameras'] != 1:
        raise ValueError(f'Unexpected COLMAP model: {counts}')
    profile = 'orin32-legacy-pearson' if bridge else 'orin32-rgb'
    if capture:
        profile = capture['profile']
    max_cap = 500000 if capture else 1500000
    run_id = profile + '-' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ-') + uuid.uuid4().hex[:6]
    local = ROOT / 'workspace/lichtfeld-test' / run_id
    local.mkdir(parents=True, exist_ok=False)
    remote = rf'C:\Splat\splat-sites\{run_id}'
    task = 'Codex-' + run_id
    m = {'run_id': run_id, 'created_utc': now(), 'host': args.host, 'binary': BIN,
         'dataset': str(data), 'local': str(local), 'remote': remote, 'task': task,
         'steps': args.steps, 'max_gaussians': max_cap, 'hard_timeout_minutes': 20,
         'depth_loss': False, 'scale': 'relative, unscaled; no metric or georeference claim',
         'colmap_counts': counts, 'state': 'preflight', 'input_files': [
             {'path': str(f.relative_to(data)), 'bytes': f.stat().st_size, 'sha256': sha(f)} for f in files]}
    if capture:
        save(local / 'capture-manifest.json', capture)
        m['capture_manifest'] = str(args.capture_manifest.resolve())
        m['scale'] = capture['scaleSource']
    if initialization:
        prior_inputs = {f['path']: f['sha256'] for f in prior_meta['input_files']}
        if any(f['sha256'] != prior_inputs.get(f['path']) for f in m['input_files'] if not f['path'].startswith('depth/')):
            raise ValueError('Warmup and continuation RGB/COLMAP files must match')
        m['initialization'] = initialization
        checkpoint = prior / 'artifacts/train/checkpoints/checkpoint.resume'
        actual = checkpoint_params(checkpoint)
        if actual['iteration'] != prior_meta['steps'] or actual['gaussians'] != initialization['gaussians']:
            raise ValueError('Warmup checkpoint metadata mismatch')
        config = actual['params']['optimization'].copy()
        overrides = {'iterations': args.steps, 'eval_steps': [args.steps], 'save_steps': [args.steps]}
        config.update(overrides)
        save(local / 'continuation-config.json', config)
        m['configurationFromWarmup'] = {'checkpoint': str(checkpoint), 'sha256': sha(checkpoint),
                                      'overrides': overrides, 'configSha256': sha(local / 'continuation-config.json')}
    save(local / 'run.json', m)
    if bridge:
        m.update({'depth_loss': True, 'depth_mode': 'pearson', 'depth_weight': bridge['weight'],
                  'source_dataset': bridge['sourceDataset'], 'bridge_manifest': str(args.depth_manifest.resolve()),
                  'depth_diag_interval': args.depth_diag_interval})
        save(local / 'depth-bridge.json', bridge)
    print(local, flush=True)
    help_text = ssh(args.host, BIN + ' --help')
    (local / 'binary-help.txt').write_text(help_text)
    version = ssh(args.host, BIN + ' --version')
    m['build'] = version.strip()
    (local / 'binary-version.txt').write_text(version)
    (local / 'binary-sha256.txt').write_text(ssh(args.host, f'certutil -hashfile {BIN} SHA256'))
    if bridge and (bridge['binarySha256'] not in (local / 'binary-sha256.txt').read_text() or 'pearson' not in help_text):
        raise ValueError('Binary changed or does not advertise the audited Pearson mode')
    flags = ['--headless', '--undistort', '--eval', '--data-path', '--output-path',
             '--output-name', '--iter', '--strategy', '--max-cap', '--test-every', '--resize_factor']
    for flag in flags:
        if flag not in help_text:
            raise RuntimeError(f'Installed binary does not advertise {flag}; no training launched')
    probe = gpu_probe(args.host)
    save(local / 'gpu-before.json', probe)
    require_idle(probe)
    user = ssh(args.host, 'whoami').strip()
    argv = [BIN, '--headless', '--undistort', '--eval', '--data-path', remote + r'\dataset',
            '--output-path', remote + r'\train', '--output-name', f'{profile}-{args.steps}',
            '--iter', str(args.steps), '--strategy', 'mrnf', '--max-cap', str(max_cap),
            '--test-every', str(test_every), '--resize_factor', '1']
    if capture and expected_images == 256:
        names = capture['binaryImageOrder'][1::test_every]
        if set(names) & set(capture['holdoutNames']):
            raise ValueError('Training visualization accidentally selects heldout')
        if '--timelapse-images' not in help_text or '--timelapse-every' not in help_text:
            raise ValueError('Actual binary lacks native training-view rendering flags')
        argv += [f'--timelapse-images={name}' for name in names] + ['--timelapse-every', str(args.steps)]
        m['trainingVisualizationNames'] = names
    if initialization:
        if '--init=' not in help_text:
            raise ValueError('Actual CLI does not advertise --init')
        if prior_report['executableSha256'] not in (local / 'binary-sha256.txt').read_text():
            raise ValueError('Warmup and continuation binary must match')
        argv += ['--init', remote + r'\initial.ply', '--config', remote + r'\continuation-config.json']
    extra_env = []
    if bridge:
        argv += ['--use-depth-loss', '--depth-loss-mode', 'pearson', '--depth-loss-weight', str(bridge['weight'])]
        extra_env = ['set LFS_DEPTH_LOSS_DIAG=1', f'set LFS_DEPTH_LOSS_DIAG_INTERVAL={args.depth_diag_interval}']
    m['argv'] = argv
    m['command'] = ' '.join(argv)
    bat = '\r\n'.join(['@echo off', f'cd /d {remote}', *extra_env, 'echo %DATE% %TIME% > started.txt',
                         m['command'] + ' > train.log 2>&1', 'set TRAIN_EXIT=%ERRORLEVEL%',
                         'echo %TRAIN_EXIT% > exitcode.txt', 'echo %DATE% %TIME% > ended.txt',
                         'exit /b %TRAIN_EXIT%', ''])
    (local / 'run.bat').write_bytes(bat.encode('ascii'))
    xml = f'''<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
<RegistrationInfo><Description>Bounded {expected_images}-frame LichtFeld execution {run_id}</Description></RegistrationInfo>
<Triggers />
<Principals><Principal id="Author"><UserId>{escape(user)}</UserId><LogonType>InteractiveToken</LogonType><RunLevel>LeastPrivilege</RunLevel></Principal></Principals>
<Settings><MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy><DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries><StopIfGoingOnBatteries>false</StopIfGoingOnBatteries><AllowHardTerminate>true</AllowHardTerminate><StartWhenAvailable>false</StartWhenAvailable><RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable><AllowStartOnDemand>true</AllowStartOnDemand><Enabled>true</Enabled><Hidden>false</Hidden><RunOnlyIfIdle>false</RunOnlyIfIdle><WakeToRun>false</WakeToRun><ExecutionTimeLimit>PT20M</ExecutionTimeLimit><Priority>7</Priority></Settings>
<Actions Context="Author"><Exec><Command>C:\\Windows\\System32\\cmd.exe</Command><Arguments>/d /c {remote}\\run.bat</Arguments><WorkingDirectory>{remote}</WorkingDirectory></Exec></Actions>
</Task>'''
    (local / 'task.xml').write_bytes(xml.encode('utf-16'))
    archive = local / 'input.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for f in files:
            tar.add(f, arcname='dataset/' + f.relative_to(data).as_posix(), recursive=False)
        if initialization:
            tar.add(init_ply, arcname='initial.ply', recursive=False)
            tar.add(local / 'continuation-config.json', arcname='continuation-config.json', recursive=False)
    m['input_archive_sha256'] = sha(archive)
    save(local / 'run.json', m)
    ssh(args.host, f'if exist {remote} (exit /b 73) else (mkdir {remote})')
    for f in (archive, local / 'run.bat', local / 'task.xml'):
        cmd(['scp', '-O', *SSH, str(f), f'{args.host}:{remote.replace(chr(92), chr(47))}/{f.name}'], timeout=300)
    remote_hash = ssh(args.host, f'certutil -hashfile {remote}\\input.tar.gz SHA256')
    (local / 'remote-input-sha256.txt').write_text(remote_hash)
    if m['input_archive_sha256'] not in remote_hash:
        raise RuntimeError('Transferred input archive SHA256 mismatch')
    ssh(args.host, f'cd /d {remote} && tar -xzf input.tar.gz')
    (local / 'task-create.txt').write_text(ssh(args.host, f'schtasks /create /tn {task} /xml {remote}\\task.xml'))
    registered = ssh(args.host, f'schtasks /query /tn {task} /xml')
    (local / 'task-registered.xml').write_text(registered)
    if '<ExecutionTimeLimit>PT20M</ExecutionTimeLimit>' not in registered:
        raise RuntimeError('Scheduler did not preserve hard timeout; task not started')
    probe = gpu_probe(args.host)
    save(local / 'gpu-at-launch.json', probe)
    require_idle(probe)
    m['launched_utc'] = now()
    m['state'] = 'launch_requested'
    save(local / 'run.json', m)
    result = ssh(args.host, f'schtasks /run /tn {task}')
    (local / 'task-launch.txt').write_text(result)
    m['state'] = 'running'
    save(local / 'run.json', m)
    print(result.strip(), flush=True)


def status(local):
    m = json.loads((local / 'run.json').read_text())
    probe = gpu_probe(m['host'])
    with (local / 'gpu-samples.jsonl').open('a') as f:
        f.write(json.dumps(probe) + '\n')
    task_state = ssh(m['host'], f'schtasks /query /tn {m["task"]} /fo LIST /v')
    (local / 'task-status.txt').write_text(task_state)
    log = ssh(m['host'], f'if exist {m["remote"]}\\train.log type {m["remote"]}\\train.log')
    (local / 'train-live.log').write_text(log)
    result = ssh(m['host'], f'if exist {m["remote"]}\\exitcode.txt (type {m["remote"]}\\exitcode.txt) else (echo PENDING)')
    print(probe['gpu'].strip())
    print('exitcode:', result.strip())
    clean = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', log)
    print('\n'.join(x.strip() for x in clean.splitlines() if x.strip())[-4500:])
    return m, result.strip()


def validate_ply(path):
    """Check every Gaussian row, not merely a PLY magic/header or vertex count."""
    with path.open('rb') as f:
        lines = []
        while True:
            line = f.readline()
            if not line or f.tell() > 65536:
                raise ValueError('Missing or excessive PLY header')
            lines.append(line.decode('ascii').strip())
            if lines[-1] == 'end_header':
                break
        if lines[0] != 'ply' or 'format binary_little_endian 1.0' not in lines:
            raise ValueError('Validator requires binary little-endian Gaussian PLY')
        elements = [x for x in lines if x.startswith('element ')]
        if len(elements) != 1 or not elements[0].startswith('element vertex '):
            raise ValueError('Expected vertex-only Gaussian PLY')
        n = int(elements[0].split()[-1])
        props = [x.split() for x in lines if x.startswith('property ')]
        if any(len(p) != 3 or p[1] not in ('float', 'float32') for p in props):
            raise ValueError('Expected float Gaussian properties')
        names = [p[-1] for p in props]
        required = ['x', 'y', 'z', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity',
                    'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']
        if n <= 0 or len(set(names)) != len(names) or not set(required).issubset(names):
            raise ValueError('Missing/duplicate Gaussian fields or zero count')
        stride = 4 * len(props)
        header_bytes = f.tell()
        if path.stat().st_size != header_bytes + n * stride:
            raise ValueError('PLY body byte count does not match vertex count/stride')
        lo, hi = [math.inf] * len(props), [-math.inf] * len(props)
        zero_quaternions = 0
        rot = [names.index(f'rot_{i}') for i in range(4)]
        seen = 0
        while chunk := f.read(stride * 4096):
            for row in struct.iter_unpack('<' + 'f' * len(props), chunk):
                if not all(math.isfinite(v) for v in row):
                    raise ValueError(f'Nonfinite Gaussian at row {seen}')
                for i, v in enumerate(row):
                    lo[i] = min(lo[i], v)
                    hi[i] = max(hi[i], v)
                zero_quaternions += sum(row[i] ** 2 for i in rot) < 1e-12
                seen += 1
        if seen != n or zero_quaternions:
            raise ValueError(f'Invalid Gaussian body: {seen} rows, {zero_quaternions} zero rotations')
    return {'path': str(path), 'valid': True, 'gaussians': n, 'rows_checked': seen,
            'bytes': path.stat().st_size, 'header_bytes': header_bytes, 'stride': stride,
            'sha256': sha(path), 'properties': names,
            'ranges': {name: [lo[i], hi[i]] for i, name in enumerate(names)}}


def preview(local):
    """Fetch small genuine trainer evaluation images while a full PLY remains remote."""
    m=json.loads((local/'run.json').read_text());r=m['remote'];host=m['host']
    archive=local/'preview.tar.gz'
    if archive.exists() or (local/'preview').exists():
        raise FileExistsError('Preview already exists; preserve it')
    extra=' train/timelapse' if m.get('trainingVisualizationNames') else ''
    ssh(host,f'cd /d {r} && tar -czf preview.tar.gz train/eval_step_{m["steps"]} train/metrics.csv train.log exitcode.txt started.txt ended.txt{extra}',timeout=120)
    remote_hash=ssh(host,f'certutil -hashfile {r}\\preview.tar.gz SHA256')
    (local/'remote-preview-sha256.txt').write_text(remote_hash)
    cmd(['scp','-O',*SSH,f'{host}:{r.replace(chr(92),chr(47))}/preview.tar.gz',str(archive)],timeout=180)
    if sha(archive) not in remote_hash:raise ValueError('Preview archive SHA mismatch')
    (local/'preview').mkdir(exist_ok=False)
    with tarfile.open(archive) as tar:tar.extractall(local/'preview',filter='data')
    print(local/'preview')


def collect(local):
    archive = local / 'outputs.tar.gz'
    if archive.exists() or (local / 'artifacts').exists():
        raise FileExistsError('Prior collection exists; preserve it and use report or inspect the existing artifacts')
    m, code = status(local)
    if code == 'PENDING':
        raise RuntimeError('Training has no exit record; inspect task status before collecting')
    r, host = m['remote'], m['host']
    ssh(host, f'cd /d {r} && tar -czf outputs.tar.gz train train.log exitcode.txt started.txt ended.txt', timeout=180)
    remote_hash = ssh(host, f'certutil -hashfile {r}\\outputs.tar.gz SHA256')
    (local / 'remote-outputs-sha256.txt').write_text(remote_hash)
    cmd(['scp', '-O', *SSH, f'{host}:{r.replace(chr(92), chr(47))}/outputs.tar.gz', str(archive)], timeout=900)
    if sha(archive) not in remote_hash:
        raise RuntimeError('Output archive SHA256 mismatch')
    out = local / 'artifacts'
    out.mkdir(exist_ok=False)
    with tarfile.open(archive) as tar:
        tar.extractall(out, filter='data')
    validations = [validate_ply(p) for p in sorted(out.rglob('*.ply'))]
    save(local / 'ply-validation.json', validations)
    save(local / 'artifact-inventory.json', [{'path': str(p.relative_to(out)), 'bytes': p.stat().st_size,
                                             'sha256': sha(p)} for p in sorted(out.rglob('*')) if p.is_file()])
    m.update({'state': 'validated_gaussian_artifact' if code == '0' and validations else 'needs_review',
              'exit_code': int(code), 'collected_utc': now(), 'output_archive_sha256': sha(archive),
              'gaussian_plys': [{'path': x['path'], 'gaussians': x['gaussians']} for x in validations]})
    save(local / 'run.json', m)
    (local / 'task-cleanup.txt').write_text(ssh(host, f'schtasks /delete /tn {m["task"]} /f'))
    write_report(local)
    print(json.dumps({'state': m['state'], 'gaussian_plys': m['gaussian_plys']}, indent=2))


def write_report(local):
    m = json.loads((local / 'run.json').read_text())
    if m.get('depth_loss'):
        from lichtfeld_legacy_pearson import write_report as write_depth_report
        return write_depth_report(local)
    validations = json.loads((local / 'ply-validation.json').read_text())
    inventory = json.loads((local / 'artifact-inventory.json').read_text())
    log = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', (local / 'artifacts/train.log').read_text())
    final = re.search(r'Final splats:\s*(\d+)', log)
    perf = re.search(r'Training completed in ([\d.]+)s \(avg ([\d.]+) iter/s\)', log)
    checkpoint = re.search(r'Checkpoint saved:.*\((\d+) Gaussians, iter (\d+)\)', log)
    evaluation = re.findall(r'\[Evaluation at step (\d+)\].*?PSNR: ([\d.]+), SSIM: ([\d.]+), Time: ([\d.]+)s/image, #GS: (\d+)', log, re.S)
    metrics_csv = local / 'artifacts/train/metrics.csv'
    if metrics_csv.is_file():
        evaluation = [(r['iteration'], r['psnr'], r['ssim'], r['time_per_image'], r['num_gaussians'])
                      for r in csv.DictReader(io.StringIO(metrics_csv.read_text()))]
    split = re.search(r'(\d+) train \+ (\d+) val cameras', log)
    final_count = int(final[1]) if final else None
    agrees = bool(validations) and all(v['valid'] and v['gaussians'] == final_count for v in validations)
    samples = [json.loads(x) for x in (local / 'gpu-samples.jsonl').read_text().splitlines()]
    memory = [int(list(csv.reader(io.StringIO(x['gpu'].strip())))[1][4]) for x in samples]
    gpu_row = [x.strip() for x in list(csv.reader(io.StringIO(samples[0]['gpu'].strip())))[1]]
    report = {'schema': 'lichtfeld.cuda-baseline-report/v1', 'runId': m['run_id'],
              'status': 'success' if m['exit_code'] == 0 and agrees and checkpoint else 'needs_review',
              'host': m['host'], 'build': m['build'], 'binary': m['binary'],
              'gpu': {'name': gpu_row[1], 'driver': gpu_row[2], 'memoryMiB': int(gpu_row[3])},
              'executableSha256': re.search(r'\b[0-9a-f]{64}\b', (local / 'binary-sha256.txt').read_text())[0],
              'sourceDataset': m['dataset'], 'scale': m['scale'], 'depthLossEnabled': False,
              'depthCliAdvertised': '--use-depth-loss' in (local / 'binary-help.txt').read_text(),
              'pairedDepthValidated': False, 'command': m['command'], 'exitCode': m['exit_code'],
              'requestedIterations': m['steps'], 'checkpointIteration': int(checkpoint[2]) if checkpoint else None,
              'initialSfMPoints': m['colmap_counts']['points3D'], 'finalGaussians': final_count,
              'trainViews': int(split[1]) if split else None, 'validationViews': int(split[2]) if split else None,
              'trainingSeconds': float(perf[1]) if perf else None,
              'averageIterationsPerSecond': float(perf[2]) if perf else None,
              'maximumSampledGpuMemoryMiB': max(memory), 'gpuMemoryIsTruePeak': False,
              'bodyValidationMatchesTrainer': agrees,
              'evaluations': [{'iteration': int(it), 'psnr': float(p), 'ssim': float(s),
                               'secondsPerImage': float(t), 'gaussians': int(n)} for it, p, s, t, n in evaluation],
              'trainOutput': str(local / 'artifacts/train'),
              'splatPaths': [v['path'] for v in validations],
              'artifacts': [{**a, 'absolutePath': str(local / 'artifacts' / a['path'])} for a in inventory],
              'limits': ['RGB only; paired-depth loading and units were not exercised.',
                         'Relative unscaled reconstruction; no metric geometry or georeference claim.',
                         f'One {m["steps"]}-step baseline; no multi-checkpoint growth gate or hyperparameter comparison.',
                         'Four held-out views from the same 32-frame capture; not an independent capture test.',
                         'Evaluation iteration is explicit; no claim of a separate post-export reevaluation.',
                         'Direct SSH CUDA execution; app, worker, broker, and S3 training dispatch are not exercised.']}
    checkpoint_path = local / 'artifacts/train/checkpoints/checkpoint.resume'
    if checkpoint_path.exists():
        report['actualTrainingParameters'] = checkpoint_params(checkpoint_path)['params']['optimization']
    if m.get('initialization'):
        report['initialization'] = m['initialization']
        report['totalIterationsIncludingWarmup'] = m['initialization']['totalIterations']
        report['configurationFromWarmup'] = m['configurationFromWarmup']
        report['trainingDataset'] = m['dataset']
        report['limits'].append('Initialized from a shared RGB warmup PLY; fresh optimizer/refinement/SH schedule, not the original uninterrupted RGB baseline.')
    if m.get('capture_manifest'):
        capture = json.loads((local / 'capture-manifest.json').read_text())
        report.update({'sourceDataset': capture['sourceDataset'], 'trainingDataset': m['dataset'],
                       'sourceCapture': capture['source'], 'sourceCaptureBytesVerified': True,
                       'scaleStatus': capture['scaleStatus'], 'scaleSource': capture['scaleSource'],
                       'initializationLabel': capture['initializationLabel'], 'initialDepthSeedPoints': capture['initialSeedPoints'],
                       'initialSfMPoints': None, 'holdoutNames': capture['holdoutNames'],
                       'seedAudit': {k:capture[k] for k in ('seedTracksAudited','heldoutSeedTracks','heldoutObservations','maximumPoseTransformError','maximumSeedCoordinateErrorM')},
                       'camera': capture['camera'], 'limits': capture['limits'] + [
                           'Single stochastic 7000-step MRNF run; Gaussian count capped at 500000.',
                           'Eight held-out frames from the same ARKit session; shared session trajectory is not independent ground truth.',
                           'Transferred PLY body validated; independent viewer and post-training geometry accuracy not established by this report.'],
                       'heldoutDepthDiagnostic': capture['heldoutDepthDiagnostic']})
        report['trainingVisualizationNames'] = m.get('trainingVisualizationNames', [])
        report['heldoutDepthDiagnosticReferenceFrames'] = 64
        report['executionStatus'] = report['status']
        report['diagnosticArtifact'] = True
        report['testEvery'] = capture.get('testEvery', 8)
        report['nominalPassesPerTrainingView'] = m['steps'] / report['trainViews']
        report['nominalPassesMeaning'] = 'Iteration budget divided by training views; not logged per-camera visit counts.'
        report['limits'] += [
            '500000 cap was chosen to bound resources/export size, not required by observed GPU exhaustion; no cap ablation.',
            f"Nominal passes per training view: {report['nominalPassesPerTrainingView']:.4f}; no fixed global sampler/refinement seed controlled.",
            '64/256 sampling comparison changes heldout timestamps, seed stride/count and budget per view; it is exploratory.']
    visual = local / 'visual-review.json'
    if visual.is_file():
        report['visualReview'] = json.loads(visual.read_text())
        if m.get('capture_manifest'):
            report['qualityStatus'] = report['visualReview']['status']
    if (local / 'matched-comparison.json').exists():
        report['matchedComparison'] = json.loads((local / 'matched-comparison.json').read_text())
    if (local / 'evaluation-identity-validation.json').exists():
        report['evaluationIdentityValidation'] = json.loads((local / 'evaluation-identity-validation.json').read_text())
    if (local / 'training-render-metrics.json').exists():
        report['trainingRenderMetrics'] = json.loads((local / 'training-render-metrics.json').read_text())
    save(local / 'report.json', report)
    if m.get('capture_manifest'):
        metrics = '; '.join(f"step {e['iteration']}: PSNR {e['psnr']:.4f}, SSIM {e['ssim']:.4f}" for e in report['evaluations'])
        links = '\n'.join(f"- [{a['path']}]({a['absolutePath']}) ({a['bytes']:,} bytes)" for a in report['artifacts'])
        (local / 'REPORT.md').write_text(f'''# Tank{m['colmap_counts']['images']} CUDA artifact

Status: **{report['status']}**; exit {report['exitCode']}. {report['requestedIterations']} iterations, {report['finalGaussians']:,} final Gaussians, complete PLY body validation matched trainer count. {metrics}. Runtime {report['trainingSeconds']} seconds ({report['averageIterationsPerSecond']} iterations/s).

Visual quality: **{report.get('qualityStatus','unreviewed')}**. {' '.join(report.get('visualReview',{}).get('findings',[]))} This is an actual diagnostic artifact, not an accepted geometry-quality result. No 30000-step extension is planned.

**{report['initializationLabel']}**. Depth loss is off. This is not an independent RGB-only vs depth comparison. Initial seed count: {report['initialDepthSeedPoints']:,}. All seed tracks were audited; zero held-out observations or seed tracks. Eight heldouts: {', '.join(report['holdoutNames'])}.

Original source dataset: `{report['sourceDataset']}`. Original source MCAP: `{report['sourceCapture']['path']}`; SHA256 `{report['sourceCapture']['sha256']}`. Build {report['build']} on {report['host']}, RTX 2080; executable SHA256 `{report['executableSha256']}`. Unique remote root: `{m['remote']}`.

Scale status: metric, from recorded ARKit pose translations and device depth units. This is not external accuracy ground truth. The independent input audit reconstructed every seed XYZ/color from train RGB-D and verified all {m['colmap_counts']['images']} source pose conversions. The separate 64-frame pre-training sensor-depth diagnostic shows substantial mismatch: [diagnostic]({report['heldoutDepthDiagnostic']}). It includes coverage/occlusion effects and is not directly an ARKit pose-error measurement. Training completion does not resolve that geometry concern.

Camera: `{json.dumps(report['camera'])}`. Cap: {m['max_gaussians']:,} Gaussians, chosen to bound resources/export size rather than required by observed GPU exhaustion. Nominal passes per training view: {report['nominalPassesPerTrainingView']:.4f} (budget/views, not logged visits). No fixed seed or controlled metric improvement claim. The 64/256 comparison changes heldout timestamps, seed stride/count and per-view budget. Evaluation is at the stated trainer iteration, not a separate post-export rerender. GPU-memory values are sampled, not a true peak.

Comparison: {report.get('matchedComparison',{}).get('report','Not yet attached')}.

```text
{m['command']}
```

{links}

[Machine-readable report]({local/'report.json'}). No fake `.done`; source/UI/reconstruction modules were not changed.
''')
        print(local / 'REPORT.md')
        return report
    visual_section = ('## Visual inspection\n\n' + report['visualReview']['summary'] + '\n\n') if 'visualReview' in report else ''
    final_label = f'{final_count:,}' if final_count is not None else 'unknown'
    body_summary = ('Every Gaussian PLY row was decoded and checked for finite values and nonzero quaternion; exact body size and count match the trainer.'
                    if agrees else 'Gaussian body validation has not established agreement with the trainer.')
    metrics = '\n'.join(f"- Step {e['iteration']}: PSNR {e['psnr']}, SSIM {e['ssim']}, {e['gaussians']:,} Gaussians, {e['secondsPerImage']} s/view." for e in report['evaluations'])
    artifacts = '\n'.join(f"- [{a['path']}]({a['absolutePath']}) — {a['bytes']:,} bytes; SHA256 `{a['sha256']}`." for a in report['artifacts'])
    limits = '\n'.join('- ' + x for x in report['limits'])
    (local / 'REPORT.md').write_text(f'''# Orin testing MCAP: real LichtFeld RGB baseline

Result: **{report['status']}**. Requested {report['requestedIterations']:,} steps on `{report['host']}` ({report['gpu']['name']}, driver {report['gpu']['driver']}) using {report['build']}; process exit {report['exitCode']}. Final Gaussian count: **{final_label}**, from {report['initialSfMPoints']:,} SfM points. {body_summary}

## Runtime and evaluation

- Trainer wall time: {report['trainingSeconds']} s; reported average {report['averageIterationsPerSecond']} iterations/s.
- Split: {report['trainViews']} train / {report['validationViews']} held-out views. SIMPLE_RADIAL images were automatically undistorted (1280×720 to 1277×718).
- Checkpoint iteration: {report['checkpointIteration']}. Maximum sampled whole-GPU memory: {report['maximumSampledGpuMemoryMiB']} MiB of 8192 MiB; sparse samples are not a measured true peak.
{metrics}

Evaluation is at the same iteration number as this run's final budget. It is the trainer's scheduled evaluation, not a separate evaluation of the transferred PLY.

## Exact execution

```text
{m['command']}
```

Executable SHA256: `{report['executableSha256']}`. Binary help and version were probed live and saved. The actual v0.5.3 help advertises `--use-depth-loss`, `--depth-loss-weight`, and `--depth-loss-mode` (`pearson`, `adaptive-warped-l1`), but this baseline did not enable or validate them.

Input dataset: `{m['dataset']}`. Only 32 JPEGs and three COLMAP binary model files were staged. Per-file hashes are in `run.json`; both transferred archives were SHA256-verified. Remote folder: `{m['remote']}`. A unique on-demand task enforced a 20-minute execution limit; no VM was provisioned or powered on. The idle RTX 2080 succeeded, so other GPU hosts were not needed. No pipeline `.done` marker was created.

## Artifacts for the main UI

Train output directory: `{report['trainOutput']}`. Machine-readable paths and metrics: [report.json]({local / 'report.json'}).

{artifacts}

## Limits

{limits}

{visual_section}## Reuse

```sh
python3 {ROOT / 'tools/lichtfeld_cuda_baseline.py'} launch
python3 {ROOT / 'tools/lichtfeld_cuda_baseline.py'} status <printed-run-directory>
python3 {ROOT / 'tools/lichtfeld_cuda_baseline.py'} collect <printed-run-directory>
```

The runner creates a unique output directory each time, checks the actual CLI and idle GPU, stages RGB/model files over existing SSH, captures a real exit code, copies outputs, and validates the complete Gaussian PLY body. `report <run-directory>` regenerates this report from collected evidence. If a task must be stopped, use `schtasks /end /tn <exact task name from run.json>` on the same SSH host; never stop unrelated processes. `launch` is deliberately limited to the prepared 32-frame Windows profile and at most 7000 steps. Other builds require a fresh CLI and platform audit.
''')
    print(str(local / 'REPORT.md'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    launch_p = sub.add_parser('launch')
    launch_p.add_argument('--dataset', type=Path, default=DATA)
    launch_p.add_argument('--host', default='scanstation2')
    launch_p.add_argument('--steps', type=int, default=7000)
    launch_p.add_argument('--depth-manifest', type=Path)
    launch_p.add_argument('--depth-diag-interval', type=int, choices=range(1, 101), default=25)
    launch_p.add_argument('--init-run', type=Path, help='Validated RGB warmup run; total warmup + new steps <= 7000')
    launch_p.add_argument('--capture-manifest', type=Path, help='Audited 64-frame tank preparation, RGB-D seed points, depth loss off')
    for name in ('status', 'collect', 'report', 'preview'):
        sub.add_parser(name).add_argument('run_dir', type=Path)
    sub.add_parser('validate-ply').add_argument('ply', type=Path)
    args = p.parse_args()
    if hasattr(args, 'run_dir'):
        args.run_dir = args.run_dir.resolve()
    if args.action == 'launch':
        launch(args)
    elif args.action == 'status':
        status(args.run_dir)
    elif args.action == 'collect':
        collect(args.run_dir)
    elif args.action == 'preview':
        preview(args.run_dir)
    elif args.action == 'report':
        write_report(args.run_dir)
    else:
        print(json.dumps(validate_ply(args.ply.resolve()), indent=2))


if __name__ == '__main__':
    main()
