#!/usr/bin/env python3
"""Stage and audit the real DA3/LichtFeld v0.5.3 bridge; never launch training.

Requires numpy and Pillow from the existing depth-anything environment. Preserves
the RGB baseline, producer artifacts, and source checkout. A missing explicit
SSI-depth implementation is a hard blocker, not permission to substitute a loss.
"""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import uuid
import numpy as np
from PIL import Image

ROOT = Path('/Users/ben/work/splat-glass-mockup')
BASE = ROOT / 'workspace/lichtfeld-test/orin32-rgb-20260908T224259Z-949639'
REPO = Path('/Users/ben/dev/arachnid-lichtfeld')
REV = 'd8c50c6a'
BIN = r'C:\Splat\LichtFeld-Studio\bin\LichtFeld-Studio.exe'
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '-o', 'ConnectionAttempts=1',
       '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=1', 'scanstation2']


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(p, data):
    p.write_text(json.dumps(data, indent=2) + '\n')


def run(argv, timeout=30):
    p = subprocess.run(argv, capture_output=True, timeout=timeout)
    return {'returncode': p.returncode, 'stdout': p.stdout.decode(errors='replace'),
            'stderr': p.stderr.decode(errors='replace')}


def colmap_names(p):
    names = []
    with p.open('rb') as f:
        count, = struct.unpack('<Q', f.read(8))
        for _ in range(count):
            f.read(64)  # id, qvec, tvec, camera id
            name = bytearray()
            while (c := f.read(1)) != b'\0':
                if not c:
                    raise ValueError('Truncated COLMAP image record')
                name.extend(c)
            names.append(name.decode())
            n, = struct.unpack('<Q', f.read(8))
            f.seek(n * 24, 1)
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--producer-report', type=Path, default=ROOT / 'workspace/depth-anything-test/orin32/report.json')
    args = parser.parse_args()
    producer_path = args.producer_report.resolve()
    producer = json.loads(producer_path.read_text())
    baseline = json.loads((BASE / 'run.json').read_text())
    source = Path(baseline['dataset'])
    root = ROOT / 'workspace/lichtfeld-test' / ('orin32-da3-paired-' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ-') + uuid.uuid4().hex[:6])
    root.mkdir(exist_ok=False)
    evidence = root / 'evidence'
    evidence.mkdir()
    print(root, flush=True)

    # Read exact historical blobs without changing or checking out the source tree.
    paths = {
        'src/core/argument_parser.cpp': [(280, 291), (833, 844)],
        'src/core/include/core/parameters.hpp': [(125, 135)],
        'src/io/include/io/filesystem_utils.hpp': [(69, 81), (340, 419)],
        'src/io/formats/colmap.cpp': [(1260, 1323)],
        'src/training/kernels/depth_loss.hpp': [(1, 33)],
        'src/training/kernels/depth_loss.cu': [(12, 48), (70, 94), (145, 191), (217, 254)],
        'src/training/trainer.cpp': [(159, 178), (3348, 3465), (4173, 4182)],
        'src/io/pipelined_image_loader.cpp': [(940, 965), (1408, 1496), (1651, 1662)],
        'src/io/nvcodec_image_loader.cpp': [(895, 933), (1015, 1027)],
        'src/io/cuda/image_format_kernels.cu': [(8, 12), (118, 140)],
        'src/core/camera.cpp': [(475, 531)],
        'src/core/cuda/undistort/undistort.cu': [(151, 181), (215, 240), (817, 838)],
        'src/training/dataset.hpp': [(81, 108), (590, 604), (644, 667)],
        'src/training/strategies/mrnf.cpp': [(740, 748), (1090, 1105), (1142, 1147)],
        'src/core/tensor/tensor_random_ops.cpp': [(38, 50), (67, 94)],
        'src/training/training_setup.cpp': [(490, 535)],
    }
    blobs = {}
    excerpts = []
    for path, ranges in paths.items():
        p = run(['git', '-C', str(REPO), 'show', REV + ':' + path])
        if p['returncode']:
            raise RuntimeError(p['stderr'])
        blobs[path] = p['stdout']
        lines = p['stdout'].splitlines()
        excerpts.append(f'\n=== {REV}:{path} ===')
        for start, end in ranges:
            excerpts.extend(f'{i}: {lines[i-1]}' for i in range(start, min(end, len(lines)) + 1))
    (evidence / 'source-excerpts.txt').write_text('\n'.join(excerpts) + '\n')
    revision = run(['git', '-C', str(REPO), 'rev-parse', REV])['stdout'].strip()
    save(evidence / 'source-provenance.json', {'revision': revision, 'repository': str(REPO),
         'files': {p: hashlib.sha256(b.encode()).hexdigest() for p, b in blobs.items()}})
    probes = {}
    for name, command in {
        'help': BIN + ' --help',
        'version': BIN + ' --version',
        'sha256': 'certutil -hashfile ' + BIN + ' SHA256',
        'depth-loss-type-rejection': BIN + ' --headless --depth-loss-type ssi-depth',
        'seed-rejection': BIN + ' --headless --seed 42',
    }.items():
        result = run([*SSH, f'cmd /d /c "{command}"'])
        save(evidence / (name + '.json'), {'command': command, **result})
        probes[name] = result
    if probes['help']['returncode'] or probes['version']['returncode']:
        raise RuntimeError('Runtime binary unavailable; source audit cannot establish live profile')
    actual_hash = re.search(r'\b[0-9a-f]{64}\b', probes['sha256']['stdout'])
    baseline_hash = re.search(r'\b[0-9a-f]{64}\b', (BASE / 'binary-sha256.txt').read_text())[0]
    if not actual_hash or actual_hash[0] != baseline_hash:
        raise RuntimeError('Executable changed since baseline; audit required for new build')
    modes = re.findall(r'if \(mode == "([^"]+)"\)', blobs['src/training/trainer.cpp'].split('depth_loss_mode_from_name', 1)[1].split('depth_loss_mode_name', 1)[0])
    if 'ssi-depth' in modes:
        raise RuntimeError('This v0.5.3-only audit encountered a different implementation')

    if producer['representation'] != 'depth' or producer['isMetric'] or producer['units'] != 'relative':
        raise ValueError('Expected relative Z producer')
    expected = {Path(f['path']).name: f for f in baseline['input_files'] if f['path'].startswith('images/')}
    frames = producer['frames']
    if len(frames) != 32 or {f['name'] for f in frames} != set(expected):
        raise ValueError('Require exactly all 32 distinct baseline source images')
    dataset = root / 'dataset'
    for f in baseline['input_files']:
        origin = source / f['path']
        if digest(origin) != f['sha256']:
            raise ValueError('Baseline source changed: ' + f['path'])
        dest = dataset / f['path']
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin, dest)
        if digest(dest) != f['sha256']:
            raise ValueError('Staged input mismatch')
    # Preserve originals in an unbound directory; do not make unsupported priors
    # automatically discoverable by an accidental trainer invocation.
    priors = root / 'priors'
    priors.mkdir()
    shutil.copyfile(producer_path, priors / 'producer-report.json')
    validations = []
    for frame in frames:
        if frame['sourceSha256'] != expected[frame['name']]['sha256']:
            raise ValueError('DA3 source hash differs from RGB baseline')
        dpath = producer_path.parent / frame['depthPath']
        rawpath = producer_path.parent / frame['rawDepthPath']
        raw = np.load(rawpath, allow_pickle=False)
        with Image.open(dpath) as image:
            codes = np.asarray(image).copy()
        if raw.shape != (720, 1280) or codes.shape != raw.shape or raw.dtype != np.float32:
            raise ValueError('Depth dimensions/type mismatch')
        valid = np.isfinite(raw) & (raw > 0)
        if not np.array_equal(valid, codes > 0) or np.any(codes == 65535):
            raise ValueError('Invalid/reserved PNG codes mismatch raw depth')
        enc = frame['encoding']
        decoded = codes.astype(np.float64) * enc['scale'] + enc['offset']
        error = float(np.max(np.abs(decoded[valid] - raw[valid])))
        if error > enc['maxQuantizationError'] + 1e-6 or float(codes[valid].std()) < 1:
            raise ValueError('Affine decode or dynamic range validation failed')
        # Bound likely 16->8 integer conversions; the exact decoder rounding is
        # not represented as a runtime measurement.
        floor_u8 = (codes.astype(np.uint32) >> 8).astype(np.uint8)
        round_u8 = np.rint(codes.astype(np.float64) / 257).astype(np.uint8)
        item = {'name': frame['name'], 'sourceSha256': frame['sourceSha256'],
                'depthSha256': digest(dpath), 'rawSha256': digest(rawpath),
                'validFraction': float(valid.mean()), 'codeStd16': float(codes[valid].std()),
                'rawMin': float(raw[valid].min()), 'rawMax': float(raw[valid].max()),
                'maxAffineDecodeError': error,
                'estimatedFloor8ValidFraction': float((floor_u8 > 0).mean()),
                'estimatedRound8ValidFraction': float((round_u8 > 0).mean()),
                'estimatedFloor8CodeStd': float(floor_u8.std()),
                'normalizationAudit': 'Source-based estimate; actual decoder tensor not sampled',
                'confidenceThresholdApplied': False}
        validations.append(item)
        for origin, rel in ((dpath, frame['depthPath']), (rawpath, frame['rawDepthPath'])):
            dest = priors / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origin, dest)
            if digest(origin) != digest(dest):
                raise ValueError('Staged prior copy hash mismatch')
    names = colmap_names(dataset / 'sparse/0/images.bin')
    holdout = names[::8]
    mixed_windows = [w for w in producer['windows'] if set(w['names']) & set(holdout)
                     and set(w['names']) - set(holdout)]
    save(root / 'depth-validation.json', validations)
    report = {
        'schema': 'lichtfeld.da3-bridge-audit/v1', 'status': 'blocked_explicit_ssi_depth_not_implemented',
        'root': str(root), 'dataset': str(dataset), 'priors': str(priors),
        'baselineRun': str(BASE), 'producerReport': str(producer_path),
        'producerReportSha256': digest(producer_path), 'producerFramesValidated': len(validations),
        'sourceCommit': revision, 'binarySha256': actual_hash[0],
        'binaryVersion': probes['version']['stdout'].strip(),
        'advertisedModes': modes, 'requiredMode': 'ssi-depth', 'explicitSsiDepthSupported': False,
        'unknownModeFallback': 'adaptive-warped-l1', 'depthLossEnabled': False,
        'pairedTrainingExecuted': False, 'depthLoadedRuntimeVerified': False,
        'nonzeroDepthLossRuntimeVerified': False, 'runtimeDepthCoverageMeasured': False,
        'depthFolderBoundToDataset': False, 'depthLossTypeFlagProbe': probes['depth-loss-type-rejection']['returncode'],
        'validFractionMin': min(v['validFraction'] for v in validations),
        'codeStd16Min': min(v['codeStd16'] for v in validations),
        'estimatedFloor8ValidFractionMin': min(v['estimatedFloor8ValidFraction'] for v in validations),
        'estimatedFloor8CodeStdMin': min(v['estimatedFloor8CodeStd'] for v in validations),
        'rgbPoseFilesHashMatched': len(baseline['input_files']),
        'requestedIterations': 7000, 'strategy': 'mrnf', 'maxGaussians': 1500000,
        'holdoutEvery': 8, 'colmapOrder': names, 'holdoutNames': holdout,
        'globalSeedControlled': False, 'seedRecordedInBaseline': False,
        'seedConcern': 'Tensor RNG default 42 does not control random_device camera sampling or clock-seeded MRNF operations.',
        'mixedTrainValidationDepthWindows': mixed_windows,
        'independentGaussianPlyRenderVerified': False,
        'comparisonLimit': 'A future independent run is stochastic, not a controlled same-seed causal depth ablation. Joint DA3 windows also condition some training priors on held-out RGB.',
        'reasonNotRun': 'User requires explicit SSI-depth support. This unchanged v0.5.3 implements two other losses and silently substitutes an unknown mode after warning.'}
    save(root / 'bridge-report.json', report)
    print(json.dumps({k: report[k] for k in ('status','producerFramesValidated','holdoutNames','codeStd16Min','estimatedFloor8ValidFractionMin','estimatedFloor8CodeStdMin')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
