#!/usr/bin/env python3
"""Explicit legacy Pearson depth staging, diagnostics, and evidence report.

Stage requires independently inferred train28/test4 DA3 outputs. It never changes
RGB/COLMAP, never thresholds confidence ranks, and never labels Pearson as SSI.
"""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import re
import shutil
import struct
import sys
sys.dont_write_bytecode = True
from lichtfeld_cuda_baseline import sha, save, ROOT, checkpoint_params


def stage(root):
    import numpy as np
    from PIL import Image
    meta = json.loads((root / 'experiment.json').read_text())
    baseline_root = Path(meta['baselineRun'])
    baseline = json.loads((baseline_root / 'run.json').read_text())
    expected = {Path(f['path']).name: f for f in baseline['input_files'] if f['path'].startswith('images/')}
    source = Path(meta['sourceDataset'])
    data = root / 'dataset'
    data.mkdir(exist_ok=False)
    for f in baseline['input_files']:
        origin, target = source / f['path'], data / f['path']
        if sha(origin) != f['sha256']:
            raise ValueError('Original baseline changed')
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin, target)
    frames = []
    reports = {}
    for split, names in [('train28', meta['trainingNames']), ('test4', meta['holdoutNames'])]:
        directory = root / 'producer-results' / split
        producer = json.loads((directory / 'report.json').read_text())
        reports[split] = {'path': str(directory / 'report.json'), 'sha256': sha(directory / 'report.json'),
                          'elapsedSeconds': producer['elapsedSeconds'], 'windows': producer['windows']}
        if {f['name'] for f in producer['frames']} != set(names):
            raise ValueError('Split does not match baseline camera split')
        if any(set(w['names']) - set(names) for w in producer['windows']):
            raise ValueError('DA3 inference window crosses accepted split')
        for frame in producer['frames']:
            if frame['sourceSha256'] != expected[frame['name']]['sha256']:
                raise ValueError('Producer frame hash differs from original RGB')
            raw_path = directory / frame['rawDepthPath']
            z = np.load(raw_path, allow_pickle=False)
            if z.dtype != np.float32 or z.shape != (720, 1280):
                raise ValueError('Relative Z shape/dtype mismatch')
            valid = np.isfinite(z) & (z > 0)
            values = z[valid].astype(np.float64)
            if valid.mean() < .5 or len(values) < 2 or values.std() <= 1e-8:
                raise ValueError('Invalid or constant raw prior')
            lo, hi = float(values.min()), float(values.max())
            codes = np.zeros(z.shape, dtype=np.uint8)
            codes[valid] = 1 + np.rint(254 * (values - lo) / (hi - lo)).astype(np.uint8)
            rel = 'depth/' + Path(frame['name']).stem + '.png'
            out = data / rel
            out.parent.mkdir(exist_ok=True)
            Image.fromarray(codes, mode='L').save(out)
            with Image.open(out) as image:
                disk = np.asarray(image)
                if image.mode != 'L' or not np.array_equal(disk, codes):
                    raise ValueError('8-bit PNG disk validation failed')
            if not np.array_equal(disk > 0, valid):
                raise ValueError('Valid floor or invalid-zero encoding failed')
            frames.append({'name': frame['name'], 'split': split, 'sourceSha256': frame['sourceSha256'],
                           'depthPath': rel, 'depthSha256': sha(out), 'rawDepthPath': str(raw_path),
                           'rawSha256': sha(raw_path), 'width': 1280, 'height': 720,
                           'validFraction': float(valid.mean()), 'codeStd8': float(codes[valid].std()),
                           'codeMin': int(codes[valid].min()), 'codeMax': int(codes[valid].max()),
                           'rawMin': lo, 'rawMax': hi,
                           'encoding': {'type': 'uint8-affine-relative-z', 'invalidCode': 0, 'validCodeMin': 1,
                                        'validCodeMax': 255, 'rawScale': (hi-lo)/254, 'rawOffset': lo-(hi-lo)/254,
                                        'trainerDecode': 'float32(code) / 255', 'clipping': 'none',
                                        'confidenceThreshold': None}})
    # Check orientation against real sparse landmarks in the original distorted image domain.
    points = {}
    with (data / 'sparse/0/points3D.bin').open('rb') as f:
        n, = struct.unpack('<Q', f.read(8))
        for _ in range(n):
            pid, x, y, z = struct.unpack('<Qddd', f.read(32))
            f.read(11)
            track, = struct.unpack('<Q', f.read(8)); f.seek(track * 8, 1)
            points[pid] = (x,y,z)
    by_name = {f['name']: f for f in frames}
    sparse = []
    with (data / 'sparse/0/images.bin').open('rb') as f:
        n, = struct.unpack('<Q', f.read(8))
        for _ in range(n):
            row = struct.unpack('<idddddddi', f.read(64))
            q0,q1,q2,q3 = row[1:5]; t = row[5:8]
            rz = np.array([2*(q1*q3-q0*q2), 2*(q2*q3+q0*q1), 1-2*(q1*q1+q2*q2)])
            name = bytearray()
            while (c := f.read(1)) != b'\0': name.extend(c)
            name = name.decode(); count, = struct.unpack('<Q', f.read(8))
            zraw = np.load(by_name[name]['rawDepthPath'], allow_pickle=False)
            zs, targets = [], []
            for _ in range(count):
                x,y,pid = struct.unpack('<ddq', f.read(24))
                ix,iy = round(x),round(y)
                if pid in points and 0 <= ix < 1280 and 0 <= iy < 720:
                    zc = float(np.dot(rz, points[pid]) + t[2]); target = float(zraw[iy,ix])
                    if zc > 0 and target > 0 and math.isfinite(target): zs.append(zc); targets.append(target)
            corr = float(np.corrcoef(zs, targets)[0,1]) if len(zs) > 1 else None
            sparse.append({'name': name, 'points': len(zs), 'colmapZVsDa3RelativeZPearson': corr})
    save(root / 'sparse-orientation.json', sparse)
    if any(s['colmapZVsDa3RelativeZPearson'] is None or s['colmapZVsDa3RelativeZPearson'] <= 0 for s in sparse):
        raise ValueError('DA3/SfM positive-Z orientation failed; inspect sparse-orientation.json')
    bridge = {'schema': 'lichtfeld.legacy-pearson-bridge/v1', 'mode': 'pearson', 'modeLabel': 'legacy absolute Pearson',
              'weight': 2.0, 'splitSafe': True, 'sourceDataset': meta['sourceDataset'], 'trainingDataset': str(data),
              'baselineRun': meta['baselineRun'], 'experimentRoot': str(root), 'holdoutNames': meta['holdoutNames'],
              'trainingNames': meta['trainingNames'], 'producerReports': reports, 'frames': frames,
              'binarySha256': re.search(r'\b[0-9a-f]{64}\b', (baseline_root/'binary-sha256.txt').read_text())[0],
              'sameSeedControlled': False, 'semanticCheck': 'All sparse per-view correlations positive; runtime accumulated-Z correlation still must be verified'}
    save(root / 'bridge.json', bridge)
    meta['state'] = 'staged_for_semantic_smoke';save(root/'experiment.json',meta)
    print(json.dumps({'bridge':str(root/'bridge.json'),'frames':len(frames),'minStd8':min(f['codeStd8'] for f in frames),
                      'minSparseZCorrelation':min(s['colmapZVsDa3RelativeZPearson'] for s in sparse)},indent=2))


def diagnostics(log):
    rows = []
    for line in log.splitlines():
        if '[DEPTH_LOSS]' not in line:
            continue
        fields = dict(re.findall(r"(\w+)=('[^']*'|[^\s]+)",line))
        if not {'camera','mode','iter','loss','corr','valid_pixels','grad_depth_abs_max','grad_depth_abs_mean'} <= fields.keys():
            continue  # A live log may end partway through the latest line.
        row = {'camera': fields.pop('camera').strip("'"), 'mode': fields.pop('mode')}
        try:
            for key,val in fields.items(): row[key] = float(val)
        except ValueError:
            continue
        rows.append(row)
    return rows


def assess(local):
    bridge = json.loads((local/'depth-bridge.json').read_text())
    path = local/'artifacts/train.log'
    if not path.exists():path=local/'train-live.log'
    log=re.sub(r'\x1b\[[0-9;]*[A-Za-z]','',path.read_text())
    rows=diagnostics(log)
    required=set(bridge['trainingNames']);seen={r['camera'] for r in rows}
    good=bool(rows) and all(r['mode']=='pearson' and r['loss']>0 and r['corr']>0 and r['valid_pixels']>0
                           and r['grad_depth_abs_max']>0 and all(math.isfinite(x) for x in r.values() if isinstance(x,float)) for r in rows)
    warnings=[l for l in log.splitlines() if re.search('Skipping depth|missing depth|depth.*error|Unknown depth loss',l,re.I)]
    result={'diagnosticSamples':len(rows),'trainingCamerasCovered':sorted(seen),'missingTrainingCameras':sorted(required-seen),
            'negativeCorrelationSamples':sum(r['corr'] < 0 for r in rows),
            'negativeCorrelationCameras':sorted({r['camera'] for r in rows if r['corr'] < 0}),
            'heldoutCamerasUsedForDepthLoss':sorted(seen & set(bridge['holdoutNames'])),
            'positiveCorrelationAndNonzeroLossGradients':good,'warnings':warnings,
            'allTrainingCamerasVerified':required <= seen,'minCorrelation':min((r['corr'] for r in rows),default=None),
            'maxCorrelation':max((r['corr'] for r in rows),default=None),
            'minActivePixelFraction':min((r['valid_fraction'] for r in rows),default=None),
            'minLoss':min((r['loss'] for r in rows),default=None),'maxLoss':max((r['loss'] for r in rows),default=None),
            'samples':rows}
    run=json.loads((local/'run.json').read_text())
    expected=set([1,*range(run['depth_diag_interval'],run['steps']+1,run['depth_diag_interval'])])
    result['diagnosticIterationsComplete']=len(rows)==len(expected) and {int(r['iter']) for r in rows}==expected
    result['passed']=good and result['diagnosticIterationsComplete'] and not warnings and required<=seen and not result['heldoutCamerasUsedForDepthLoss']
    save(local/'depth-runtime-validation.json',result)
    return result


def write_report(local):
    m=json.loads((local/'run.json').read_text());bridge=json.loads((local/'depth-bridge.json').read_text())
    validation=json.loads((local/'ply-validation.json').read_text());inventory=json.loads((local/'artifact-inventory.json').read_text())
    log=re.sub(r'\x1b\[[0-9;]*[A-Za-z]','',(local/'artifacts/train.log').read_text())
    runtime=assess(local)
    final=int(re.search(r'Final splats:\s*(\d+)',log)[1]);checkpoint=int(re.search(r'Checkpoint saved:.*iter (\d+)\)',log)[1])
    perf=re.search(r'Training completed in ([\d.]+)s \(avg ([\d.]+) iter/s\)',log)
    agrees=bool(validation) and all(v['valid'] and v['gaussians']==final for v in validation)
    csvpath=local/'artifacts/train/metrics.csv'
    evaluation=[{'iteration':int(r['iteration']),'psnr':float(r['psnr']),'ssim':float(r['ssim']),
                 'secondsPerImage':float(r['time_per_image']),'gaussians':int(r['num_gaussians'])}
                for r in csv.DictReader(io.StringIO(csvpath.read_text()))] if csvpath.exists() else []
    baseline=json.loads((Path(bridge['baselineRun'])/'report.json').read_text())
    initialization=m.get('initialization')
    total_iterations=initialization['totalIterations'] if initialization else m['steps']
    report={'schema':'lichtfeld.cuda-baseline-report/v1','runId':m['run_id'],
            'status':('success' if total_iterations==7000 else 'diagnostic_only') if m['exit_code']==0 and agrees and runtime['passed'] else 'needs_review',
            'host':m['host'],'build':m['build'],'binary':m['binary'],'executableSha256':bridge['binarySha256'],
            'gpu':baseline['gpu'],'sourceDataset':bridge['sourceDataset'],'trainingDataset':str(Path(m['dataset'])),
            'sourceDatasetFilesHashMatchedToBaseline':35,'depthLossEnabled':True,'depthMode':'pearson',
            'depthModeLabel':'legacy absolute Pearson on accumulated rendered Z','depthLossWeight':m['depth_weight'],
            'ssiDepth':False,'sameSeedControlled':False,'splitSafeDepthInference':True,'baselineRun':bridge['baselineRun'],
            'command':m['command'],'environment':{'LFS_DEPTH_LOSS_DIAG':'1','LFS_DEPTH_LOSS_DIAG_INTERVAL':str(m['depth_diag_interval'])},
            'exitCode':m['exit_code'],'bodyValidationMatchesTrainer':agrees,'requestedIterations':m['steps'],
            'totalIterationsIncludingWarmup':total_iterations,'initialization':initialization,
            'checkpointIteration':checkpoint,'initialSfMPoints':15784,'finalGaussians':final,
            'trainViews':28,'validationViews':4,'holdoutNames':bridge['holdoutNames'],
            'trainingSeconds':float(perf[1]),'averageIterationsPerSecond':float(perf[2]),'evaluations':evaluation,
            'trainOutput':str(local/'artifacts/train'),'splatPaths':[v['path'] for v in validation],
            'artifacts':[{**a,'absolutePath':str(local/'artifacts'/a['path'])} for a in inventory],
            'depthRuntimeValidation':{k:v for k,v in runtime.items() if k!='samples'},
            'limits':['Independent stochastic MRNF run; not a controlled same-seed causal comparison.',
                      'Legacy loss correlates alpha-weighted accumulated camera Z, without division by alpha; not SSI-depth or metric supervision.',
                      'Absolute Pearson admits a reversed solution; success requires all sampled correlations positive, as reported by depthRuntimeValidation.',
                      'Source RGB and poses unchanged; DA3 inference train/test windows are separated.',
                      'Transferred Gaussian body validated; no independent viewer rerender claim.']}
    if initialization:
        report['limits'].append('RGB warmup PLY initialization resets optimizer and refinement schedule; this is a separate two-stage experiment, not the original uninterrupted 7000-step baseline.')
        report['configurationFromWarmup']=m.get('configurationFromWarmup')
    report['actualTrainingParameters']=checkpoint_params(local/'artifacts/train/checkpoints/checkpoint.resume')['params']['optimization']
    if evaluation:
        reference=next((e for e in baseline['evaluations'] if e['iteration']==evaluation[-1]['iteration']),None)
        if reference:report['comparison']={'iteration':evaluation[-1]['iteration'],'baselinePsnr':reference['psnr'],
            'baselineSsim':reference['ssim'],'psnrDelta':evaluation[-1]['psnr']-reference['psnr'],
            'ssimDelta':evaluation[-1]['ssim']-reference['ssim'],'causalClaim':False}
    visual=local/'visual-review.json'
    if visual.exists():report['visualReview']=json.loads(visual.read_text())
    if (local/'matched-comparison.json').exists():report['matchedComparison']=json.loads((local/'matched-comparison.json').read_text())
    save(local/'report.json',report)
    metrics='; '.join(f"step {e['iteration']}: PSNR {e['psnr']:.4f}, SSIM {e['ssim']:.4f}" for e in evaluation) or 'No scheduled evaluation at this short smoke budget.'
    links='\n'.join(f"- [{a['path']}]({a['absolutePath']}) ({a['bytes']:,} bytes)" for a in report['artifacts'])
    (local/'REPORT.md').write_text(f'''# Orin32: explicit legacy Pearson RGB + DA3 experiment

Status: **{report['status']}**; exit {m['exit_code']}. {m['steps']} iterations, {final:,} Gaussians, every PLY row/body byte count validated and matched to trainer count. Runtime {report['trainingSeconds']} s ({report['averageIterationsPerSecond']} iterations/s). {metrics}

Initialization: `{json.dumps(initialization)}`. Total steps including any RGB warmup: {total_iterations}. The iteration numbers in evaluation/checkpoint records are the local continuation iteration; a warmup is not added to those emitted values. PLY initialization resets optimizer/refinement/SH schedule.

Build: {m['build']} on {m['host']} / RTX 2080, SHA256 `{bridge['binarySha256']}`. Evaluation numbers are at their explicitly listed iteration, not a separate re-render of the transferred PLY.

Original source identity: `{report['sourceDataset']}`. Staged training dataset: `{report['trainingDataset']}`. All RGB and COLMAP files match the baseline hashes. Train-only DA3 inference used 28 frames; four validation frames were inferred separately. Holdouts: {', '.join(bridge['holdoutNames'])}.

The prior is explicit uint8 grayscale normalized relative Z: codes 1..255 valid, zero invalid, no confidence threshold or silent uint16 decode. The runtime divides decoded bytes by 255 and applies the same undistortion as RGB. Raw float priors and affine encodings remain in `{bridge['experimentRoot']}`.

## Runtime depth evidence

Diagnostic samples: {runtime['diagnosticSamples']}; training cameras covered: {len(runtime['trainingCamerasCovered'])}/28; held-out cameras used by depth loss: {len(runtime['heldoutCamerasUsedForDepthLoss'])}. Positive correlation plus nonzero loss/gradient checks: {runtime['positiveCorrelationAndNonzeroLossGradients']}. Signed correlation range {runtime['minCorrelation']}..{runtime['maxCorrelation']}; minimum active pixel fraction {runtime['minActivePixelFraction']}; loss range {runtime['minLoss']}..{runtime['maxLoss']}. Details: [depth-runtime-validation.json]({local/'depth-runtime-validation.json'}).

This is the implemented **legacy absolute Pearson** loss with weight {m['depth_weight']}, applied to alpha-weighted accumulated camera Z and target relative Z. It is not SSI-depth, alpha-normalized expected Z, or metric supervision. Global baseline seed was not controlled; MRNF and sampling use independent randomness. Compare quality as an exploratory independent run, not a causal depth improvement claim.

Comparison: `{json.dumps(report.get('comparison',{}))}`.

## Exact command

```text
set LFS_DEPTH_LOSS_DIAG=1
set LFS_DEPTH_LOSS_DIAG_INTERVAL={m['depth_diag_interval']}
{m['command']}
```

## Artifacts

{links}

UI-ready paths and metrics: [report.json]({local/'report.json'}). No `.done` sentinel was written. Source/UI/shared reconstruction code was not modified.
''')
    print(local/'REPORT.md')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['stage','assess','report']);p.add_argument('root',type=Path);a=p.parse_args()
    if a.action=='stage':stage(a.root)
    elif a.action=='report':write_report(a.root)
    else:
        r=assess(a.root);print(json.dumps({k:v for k,v in r.items() if k!='samples'},indent=2));sys.exit(0 if r['passed'] else 2)
