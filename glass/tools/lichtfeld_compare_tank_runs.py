#!/usr/bin/env python3
"""Publish a local comparison only after both real tank artifacts validate.

No GPU execution, dataset changes, or UI edits. Existing artifact bytes are
rehashed against collection records. Output is a new report directory.
"""
import argparse
import json
from pathlib import Path

from lichtfeld_cuda_baseline import sha


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def verify(run):
    report = read(run / 'report.json')
    metadata = read(run / 'run.json')
    capture = read(run / 'capture-manifest.json')
    validation = read(run / 'ply-validation.json')
    assert report['status'] == 'success' and report['exitCode'] == 0
    assert report['bodyValidationMatchesTrainer']
    assert report['checkpointIteration'] == report['requestedIterations'] == 7000
    assert report['qualityStatus'] == 'poor'
    assert report['evaluationIdentityValidation']['passed']
    assert all(f['sourcePanelMaxAbsoluteByteDifference'] == 0
               for f in report['evaluationIdentityValidation']['frames'])
    assert report['depthLossEnabled'] is False
    params = report['actualTrainingParameters']
    assert params['iterations'] == 7000 and params['max_cap'] == 500000
    assert params['strategy'] == 'mrnf' and params['use_depth_loss'] is False
    assert capture['heldoutSeedTracks'] == capture['heldoutObservations'] == 0
    assert sha(run / 'outputs.tar.gz') == metadata['output_archive_sha256']
    assert metadata['output_archive_sha256'] in (run / 'remote-outputs-sha256.txt').read_text()
    for item in validation:
        assert item['valid'] and item['rows_checked'] == item['gaussians'] == 500000
        assert sha(Path(item['path'])) == item['sha256']
    for item in report['artifacts']:
        path = run / 'artifacts' / item['path']
        assert path.stat().st_size == item['bytes'] and sha(path) == item['sha256']
    source = Path(capture['source']['path'])
    assert sha(source) == capture['source']['sha256']
    return report, metadata, capture, validation


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run64', type=Path)
    ap.add_argument('run256', type=Path)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    paths = [args.run64.resolve(), args.run256.resolve()]
    output = args.output.resolve()
    assert not output.exists(), 'Preserve prior report; choose a new output directory'
    checked = [verify(p) for p in paths]
    reports = [x[0] for x in checked]
    captures = [x[2] for x in checked]
    assert [c['frames'] for c in captures] == [64, 256]
    assert reports[0]['executableSha256'] == reports[1]['executableSha256']
    prep = [read(Path(c['preparationReport'])) for c in captures]
    frame_sets = [[f for f in p['frames'] if f['split'] == 'heldout'] for p in prep]
    shifts = [(int(b['timestamp_ns']) - int(a['timestamp_ns'])) / 1e6
              for a, b in zip(*frame_sets)]
    differences = {k: [reports[0]['actualTrainingParameters'].get(k),
                       reports[1]['actualTrainingParameters'].get(k)]
                   for k in set(reports[0]['actualTrainingParameters']) | set(reports[1]['actualTrainingParameters'])
                   if reports[0]['actualTrainingParameters'].get(k) != reports[1]['actualTrainingParameters'].get(k)}
    review_root = Path(captures[0]['preparationRoot']).parent / 'read-only-review'
    canonical = read(review_root / 'canonical-report.json')
    entries = []
    for path, (r, m, c, v) in zip(paths, checked):
        entries.append({'runId': r['runId'], 'report': str(path / 'report.json'),
                        'executionStatus': r['status'], 'qualityStatus': r['qualityStatus'],
                        'frames': c['frames'], 'trainViews': r['trainViews'],
                        'heldoutViews': r['validationViews'], 'iterations': r['requestedIterations'],
                        'nominalPassesPerTrainingView': r['requestedIterations'] / r['trainViews'],
                        'passCountMeaning': 'Budget divided by training views; not logged per-camera visit counts.',
                        'initialDepthSeedPoints': r['initialDepthSeedPoints'],
                        'testEvery': c.get('testEvery', 8), 'finalGaussians': r['finalGaussians'],
                        'trainingSeconds': r['trainingSeconds'], 'evaluations': r['evaluations'],
                        'outputArchiveSha256': m['output_archive_sha256'],
                        'plyValidation': [{k: x[k] for k in ('path', 'sha256', 'gaussians', 'rows_checked', 'bytes')} for x in v],
                        'sourceCapture': r['sourceCapture'], 'sourceDataset': r['sourceDataset'],
                        'sampling': canonical['sampling'][Path(c['preparationRoot']).name]})
    recommendation = ('Keep both diagnostic artifacts; 256 is more recognizable but remains poor. '
                      'Density was a useful first test and supports a coverage contribution. '
                      'Training-view defects also persist, so review local multi-view depth/pose consistency '
                      'and training fit before choosing a controlled pose-refinement or budget test. '
                      'No further GPU run or BA was performed; do not prescribe BA from sparse global RMS alone.')
    comparison = {'schema': 'lichtfeld.tank-comparison/v1', 'status': 'success', 'qualityStatus': 'poor',
                  'runs': entries, 'actualOptimizationParameterDifferences': differences,
                  'heldoutTimestampShift256Minus64Ms': shifts,
                  'controlledComparison': False, 'fixedSeed': False,
                  'confounds': ['Different held-out timestamps, up to 2.0742 seconds apart.',
                               'Seed pixel stride changed from 4 to 8; initial point counts differ.',
                               'Same iteration budget means 125 versus 28.23 nominal passes per training view.',
                               'Stochastic sampler and refinement; no recorded reproducible global seed.',
                               'Both hit the chosen 500000-Gaussian cap; no cap ablation.',
                               'Same-session holdouts, recorded ARKit scale; no external geometry ground truth.'],
                  'recommendation': recommendation}
    output.mkdir()
    write(output / 'comparison.json', comparison)
    rows = []
    for path, r, e in zip(paths, reports, entries):
        metric = r['evaluations'][-1]
        rows.append(f"| [{e['frames']} frames]({path/'REPORT.md'}) | {r['trainViews']}/8 | {r['initialDepthSeedPoints']:,} | {e['nominalPassesPerTrainingView']:.2f} | {r['trainingSeconds']:.3f} s | {metric['psnr']:.6f} | {metric['ssim']:.6f} | poor |")
    artifact_lines = '\n'.join(f"- {e['frames']} frames: [Gaussian PLY]({e['plyValidation'][0]['path']}), [full run report]({p/'report.json'}), [held-out identity verification]({p/'evaluation-identity-validation.json'})." for p, e in zip(paths, entries))
    depth_diagnostic = captures[0]['heldoutDepthDiagnostic']
    text = f'''# Tank: 64 versus 256 frames

Both executions succeeded and their complete Gaussian bodies and transferred artifact SHA256 hashes validate. **Both remain poor-quality diagnostic results, with no inspection-quality pass.** Native evaluation at final step 7000 improves from PSNR 11.236341 / SSIM 0.218591 to 15.434544 / 0.427126; changed inputs prevent a controlled causal claim.

| Run | Train/held-out | RGB-D seed points | Nominal passes/view | Training time | Held-out PSNR | Held-out SSIM | Quality |
|---|---:|---:|---:|---:|---:|---:|---|
{chr(10).join(rows)}

Both used **RGB training with RGB-D-seeded initialization from training frames only**, depth loss off, MRNF, 7000 steps, resize factor 1, PINHOLE 256×192, and a 500,000-Gaussian cap; both ended at that cap. The actual checkpoint optimization parameter differences are `{json.dumps(differences, sort_keys=True)}`. Build {reports[0]['build']} on scanstation2 / RTX 2080; full commands, executable hash, checkpoints, logs, final counts and artifact hashes are in each run report. The cap was chosen to bound resources/export size, not forced by measured GPU exhaustion; it is lower than Orin's 1.5M profile and remains an untested limitation. Memory samples are not measured peaks.

All eight evaluation RGB source panels per run match prepared heldouts byte-for-byte; asynchronous save order explains reordered panel numbers. Every seed point/track and source pose conversion was audited, with zero held-out seed tracks or observations. This excludes direct held-out RGB-D seeding, not dependence on the shared ARKit session trajectory.

Visual review found recognizable green plates and tank silhouettes, but severe streaks, ghost surfaces, blurred wheels and smeared edges. All eight 256 heldouts and eight selected native training views were inspected. Held-out 0193 has a severe foreground/occlusion blob; nearby training 0194 is better, still soft. The selected training JPEG diagnostic averages 19.4702 dB; this is neither a native trainer aggregate nor an independent PLY evaluation. Parent separately reports the corrected full-viewer 64 training camera 0002 is upright, error-free, and still crosshatched/blurred; parent also confirms poor 256 native training 0002 and eval 0/4. The viewer's ARKit Y-up adapter changed display orientation only, with no dataset/PLY changes. Independent full-viewer 256 inspection remains with parent.

Sampling over the same recorded 198.14-second / 116.83-m trajectory changed median gaps from 3.148 to 0.780 seconds, camera motion from 1.675 to 0.454 m, and rotation from 29.83° to 9.48°. Holdouts use every 8th versus every 32nd frame; their timestamps differ by up to 2.0742 seconds. Seed stride changed 4→8 and seed count changed. Budget/view is 7000/56=125 versus 7000/248=28.23 nominal passes, not logged per-camera visits. No fixed global seed was controlled.

Independent [clock audit]({review_root/'clock-report.json'}) found no RGB/depth stamp or ordinal mismatch across 10,960 triples; source timestamp conversion precision is not exposure accuracy. [Canonical geometry parity]({review_root/'canonical-report.json'}) supports the conversion, without ruling out ARKit drift. The [64-frame global sparse-depth diagnostic]({depth_diagnostic}) has large residuals but mixes coverage holes and occlusions; it is not direct pose error. Scale is recorded metric ARKit translation/device depth, **not external accuracy ground truth**.

Recommendation: {recommendation}

{artifact_lines}
- [All native held-out panels and selected final training renders]({output/'VISUALS.md'}). The timelapse directory contains final step 7000 only, not a training-progress video.
- [Machine-readable comparison]({output/'comparison.json'}).

No source/UI/reconstruction modules or shared plan were edited by this worker. No further GPU work is queued.
'''
    (output / 'REPORT.md').write_text(text)
    visual = ['# Native tank diagnostic renders\n', 'These are genuine trainer outputs. Evaluation panels show source RGB on the left and rendered RGB on the right. All source panels match the held-out set exactly. Both results remain poor.\n']
    for path, r, e in zip(paths, reports, entries):
        visual.append(f"## {e['frames']} frames: held-out, step 7000\n")
        for f in r['evaluationIdentityValidation']['frames']:
            visual.append(f"Panel {f['panel']}, source {f['sourceName']}\n\n![Native evaluation {f['sourceName']}]({f['evaluationImage']})\n")
        if r['trainingRenderMetrics']['frames']:
            visual.append('## 256 frames: selected training views, final step 7000\n\nSource and native final JPEG are separately linked; decoded JPEG PSNR is diagnostic only.\n')
            for f in r['trainingRenderMetrics']['frames']:
                visual.append(f"### {f['name']} — diagnostic JPEG PSNR {f['decodedJpegPsnr']:.2f}\n\nSource:\n\n![Source {f['name']}]({f['groundTruth']})\n\nFinal training render:\n\n![Final training {f['name']}]({f['render']})\n")
    (output / 'VISUALS.md').write_text('\n'.join(visual))
    for path in paths:
        write(path / 'matched-comparison.json', {'report': str(output / 'REPORT.md'),
                                                'comparison': str(output / 'comparison.json'),
                                                'controlledComparison': False, 'qualityStatus': 'poor'})
    print(output / 'REPORT.md')


if __name__ == '__main__':
    main()
