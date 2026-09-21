#!/usr/bin/env python3
"""Summarize the measurement runs: held-out PSNR/SSIM before/after, regularizer trajectories."""
import json,math,os,statistics
E='/Users/ben/work/lichtfeld-normal-wiring-staging/evidence-v1/'
def beats(name,stage='train'):
    return [json.loads(l) for l in open(E+name+'.log') if l.startswith('{') and json.loads(l).get('stage')==stage]
def mean(xs): return statistics.fmean(xs) if xs else float('nan')
rows={}
for name in sorted(os.listdir(E)):
    p=E+name+'/report.json'
    if not os.path.isfile(p): continue
    r=json.load(open(p))
    hb,ha=r['heldoutBefore'],r['heldoutAfter']
    row={'iterations':r['iteration'],'gaussians':r['gaussians'],'buildIdentity':r['buildIdentity'][:12],'seconds':round(r['seconds'],1),
         'heldout_frames':len(ha),
         'psnr_before':mean([f['psnr_db'] for f in hb]),'psnr_after':mean([f['psnr_db'] for f in ha]),
         'ssim_before':mean([f['ssim'] for f in hb]),'ssim_after':mean([f['ssim'] for f in ha])}
    nr=r.get('normalRegularizers')
    if nr:
        row['flattenActive']=nr['flattenActive']; row['flattenStart']=nr['flattenStartIteration']; row['ssiActive']=nr['ssiActive']
        if 'ssiDepthAnchors' in nr:
            a=nr['ssiDepthAnchors']; row['anchors']={k:a[k] for k in ('cloudPoints','framesWithPrior','fitted','valid','droppedUnusable','droppedSign','resolvedPrior','meanAbsCorr')}
        tr=nr['trajectory']
        row['trajectory']=[{k:t[k] for k in ('iteration','flattenWeight','ssiWeight','ssiLoss','loss')} for t in tr]
    b=beats(name)
    row['train_loss_first_last']=[b[0]['loss'],b[-1]['loss']] if b else None
    row['ssi_loss_samples']=[(x['iteration'],x.get('ssiDepthLoss')) for x in b if x.get('ssiDepthLoss') is not None][:40]
    rows[name]=row
json.dump(rows,open(E+'summary.json','w'),indent=2)
print(f"{'run':22} {'it':>4} {'psnr_b':>8} {'psnr_a':>8} {'ssim_b':>7} {'ssim_a':>7}  notes")
for n,r in rows.items():
    note=''
    if 'anchors' in r: note=f"anchors valid {r['anchors']['valid']}/{r['anchors']['framesWithPrior']} prior={r['anchors']['resolvedPrior']} |corr|={r['anchors']['meanAbsCorr']:.3f}"
    if r.get('flattenActive'): note+=f" flatten from {r['flattenStart']}"
    print(f"{n:22} {r['iterations']:>4} {r['psnr_before']:8.3f} {r['psnr_after']:8.3f} {r['ssim_before']:7.4f} {r['ssim_after']:7.4f}  {note}")
