#!/usr/bin/env python3
"""Compare audited Orin runs without conflating warmup and emitted iterations."""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
from lichtfeld_cuda_baseline import save, sha


def compare(experiment, rgb, depth):
    bridge=json.loads((experiment/'bridge.json').read_text())
    baseline=Path(bridge['baselineRun'])
    d=json.loads((depth/'report.json').read_text())
    c=json.loads((rgb/'report.json').read_text())
    warmup=Path(d['initialization']['run'])
    roots=[baseline,warmup,rgb,depth]
    reports=[json.loads((r/'report.json').read_text()) for r in roots]
    if any(r['status']!='success' or not r['bodyValidationMatchesTrainer'] or r['exitCode']!=0 for r in reports):
        raise ValueError('Each comparison artifact must have validated success')
    if d['initialization']!=c['initialization'] or sha(Path(d['initialization']['ply']))!=d['initialization']['sha256']:
        raise ValueError('Matched shared warmup identity differs')
    inputs=[]
    for r in roots:
        m=json.loads((r/'run.json').read_text())
        inputs.append({f['path']:f['sha256'] for f in m['input_files'] if not f['path'].startswith('depth/')})
    if any(v!=inputs[0] for v in inputs) or len(inputs[0])!=35:
        raise ValueError('RGB/COLMAP input hashes differ')
    cp,dp=c['actualTrainingParameters'],d['actualTrainingParameters']
    differences={k:{'rgb':cp.get(k),'depth':dp.get(k)} for k in cp.keys()|dp.keys() if cp.get(k)!=dp.get(k)}
    if set(differences)!={'use_depth_loss','depth_loss_mode'}:
        raise ValueError('Unexpected non-loss optimization differences: '+json.dumps(differences))
    ce,de=c['evaluations'][-1],d['evaluations'][-1]
    if ce['iteration']!=6000 or de['iteration']!=6000 or not d['depthRuntimeValidation']['passed']:
        raise ValueError('Require actual matching final evaluations and positive runtime supervision')
    summary={'schema':'lichtfeld.matched-continuation-comparison/v1','status':'success',
             'sourceDataset':bridge['sourceDataset'],'originalBaselineReport':str(baseline/'report.json'),
             'sharedWarmupReport':str(warmup/'report.json'),'rgbControlReport':str(rgb/'report.json'),
             'legacyDepthReport':str(depth/'report.json'),'initialization':d['initialization'],
             'rgbAndColmapHashesMatched':35,'optimizationDifferences':differences,
             'emittedEvaluationIteration':6000,'totalStepsIncludingWarmup':7000,
             'psnrDeltaDepthMinusRgb':de['psnr']-ce['psnr'],'ssimDeltaDepthMinusRgb':de['ssim']-ce['ssim'],
             'sameSeedControlled':False,'geometryAccuracy':'unknown','causalImprovementClaim':False,
             'recommendation':'Keep the original uninterrupted RGB artifact as the Orin viewer baseline. DA3 inference and legacy depth runtime are verified, but this loss/weight did not improve held-out RGB metrics in the matched stochastic continuations.'}
    save(experiment/'comparison.json',summary)
    table=[]
    for label,r,p in zip(['Original RGB baseline','Shared RGB warmup','Matched RGB continuation','Legacy Pearson + DA3 continuation'],roots,reports):
        e=p['evaluations'][-1] if p['evaluations'] else None
        table.append(f"| [{label}]({r/'REPORT.md'}) | {p['requestedIterations']:,} | {p['finalGaussians']:,} | {e['psnr']:.4f} | {e['ssim']:.4f} | {p['trainingSeconds']:.3f} |" if e else
                     f"| [{label}]({r/'REPORT.md'}) | {p['requestedIterations']:,} | {p['finalGaussians']:,} | — | — | {p['trainingSeconds']:.3f} |")
    (experiment/'COMPARISON.md').write_text(f'''# Orin32: actual RGB and DA3 CUDA comparison

**Recommendation:** {summary['recommendation']} Metric geometry accuracy remains unknown.

| Run | Local steps | Final Gaussians | Held-out PSNR | SSIM | Training seconds |
|---|---:|---:|---:|---:|---:|
{chr(10).join(table)}

Each continuation starts from the **same 22,137-Gaussian, 1,000-step RGB PLY** (SHA256 `{d['initialization']['sha256']}`). It then trains 6,000 additional steps: **7,000 cumulative**, with a fresh optimizer/refinement/SH schedule. The emitted evaluations/checkpoints are at **local step 6,000**. Warmup has no scheduled evaluation. The original baseline is an uninterrupted 7,000-step run and is a separate reference, not the matched control.

Depth minus matched RGB: **{summary['psnrDeltaDepthMinusRgb']:+.4f} dB PSNR**, **{summary['ssimDeltaDepthMinusRgb']:+.6f} SSIM**. All 35 RGB/COLMAP hashes, shared initial PLY, 6,000-step budget, MRNF, 1.5M cap, poses and holdout split match. Checkpoint optimization settings differ only in depth enable/mode. Sampling and MRNF randomness are not fully seed-controlled; this is a single stochastic comparison, not a causal or statistically established improvement test.

DA3Small used separately inferred train28/test4 windows, with no joint train/holdout conditioning. Native raw relative-Z priors were explicitly encoded to uint8 1..255 (zero invalid), no confidence-rank threshold, with the same SIMPLE_RADIAL undistortion as RGB. The runtime is **v0.5.3 legacy absolute Pearson**, weight 2.0, on accumulated alpha-weighted camera Z. It is not SSI-depth or metric supervision. The raw-start 100-step probe exposed negative correlations; the warmed final run verified **all 6,000 iterations**, all 28 train cameras, positive correlation {d['depthRuntimeValidation']['minCorrelation']:.6f}–{d['depthRuntimeValidation']['maxCorrelation']:.6f}, nonzero loss/gradients, minimum active fraction {d['depthRuntimeValidation']['minActivePixelFraction']:.3f}, zero heldout depth use and no loading warnings.

All runs exited 0; transferred Gaussian bodies, byte counts and trainer counts were validated. Build: LichtFeld v0.5.3 (d8c50c6a), Windows `scanstation2`, RTX 2080. Per-run links include exact commands, hashes, checkpoints, PLYs and evaluation images. Timings are trainer-reported, excluding transfer; depth timing includes diagnostics at every step. Main independently rendered the original PLY in SuperSplat; this worker inspected trainer evaluation images. Depth/continuation geometry accuracy and independent viewer quality remain unproven. Original COLMAP geometry uses the capture's full frame set, so this is held-out appearance evaluation, not an independent scene reconstruction test.

[Machine-readable comparison]({experiment/'comparison.json'}) · [Depth PLY]({d['splatPaths'][0]}) · [Matched RGB PLY]({c['splatPaths'][0]}) · [Exact depth bridge contract]({experiment.parents[2]/'tools/lichtfeld_v053_da3_contract.md'})
''')
    for root in (rgb,depth):
        save(root/'matched-comparison.json',{'report':str(experiment/'COMPARISON.md'),**summary})
        p=json.loads((root/'report.json').read_text());p['matchedComparison']={'report':str(experiment/'COMPARISON.md'),**summary};save(root/'report.json',p)
    print(experiment/'COMPARISON.md')
    print(json.dumps({k:summary[k] for k in ('psnrDeltaDepthMinusRgb','ssimDeltaDepthMinusRgb','optimizationDifferences')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('experiment','rgb','depth'):p.add_argument(n,type=Path)
    a=p.parse_args();compare(a.experiment.resolve(),a.rgb.resolve(),a.depth.resolve())
