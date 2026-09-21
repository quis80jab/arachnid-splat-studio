#!/usr/bin/env python3
import json,statistics,os
E='/Users/ben/work/lichtfeld-quantized-optimizer-staging/evidence-v1/'
P='/Users/ben/work/lichtfeld-normal-wiring-staging/evidence-v1/'
def rep(p): return json.load(open(p+'/report.json'))
def beats(p): return [json.loads(l) for l in open(p+'.log') if l.startswith('{') and json.loads(l).get('stage')=='train']
out={}
rows=[('baseline200 (pre-C10 binary, dense)',P+'baseline200'),('after200 (C10 binary, dense)',P+'after200'),('dense200 (this binary, dense)',E+'dense200'),('joint200',E+'joint200'),('joint200-B',E+'joint200-B')]
print(f"{'run':38} {'psnr_b':>8} {'psnr_a':>8} {'ssim_b':>7} {'ssim_a':>7} {'peakMiB':>8} {'sec':>6}  optimizer")
for name,p in rows:
    if not os.path.isfile(p+'/report.json'): print(name,'MISSING'); continue
    r=rep(p); hb,ha=r['heldoutBefore'],r['heldoutAfter']
    row={'psnr_before':statistics.fmean(f['psnr_db'] for f in hb),'psnr_after':statistics.fmean(f['psnr_db'] for f in ha),
         'ssim_before':statistics.fmean(f['ssim'] for f in hb),'ssim_after':statistics.fmean(f['ssim'] for f in ha),
         'peakBufferBytes':r['peakBufferBytes'],'seconds':r['seconds'],'optimizer':r['optimizer'],'buildIdentity':r['buildIdentity'][:12]}
    if 'quantizedOptimizer' in r:
        q=r['quantizedOptimizer']; row['quantized']={k:q[k] for k in ('stepsApplied','learningRates','gamma','sceneScale')}; row['quantized']['groups']=[(g['name'],g['bits'],g['stepCount'],g['packedWords']) for g in q['groups']]
    b=beats(p); row['iteration1_loss']=b[0]['loss']; row['last_loss']=b[-1]['loss']
    if 'optimizer' in b[0]: row['beats']=[(x['iteration'],x['optimizer']['stepsApplied'],x['optimizer']['meansLearningRate'],x['optimizer']['shNStepCount']) for x in b[::5]]
    out[name]=row
    print(f"{name:38} {row['psnr_before']:8.4f} {row['psnr_after']:8.4f} {row['ssim_before']:7.4f} {row['ssim_after']:7.4f} {row['peakBufferBytes']/2**20:8.1f} {row['seconds']:6.1f}  {row['optimizer']}")
json.dump(out,open(E+'summary.json','w'),indent=2)
d=rep(E+'dense200'); a=rep(P+'after200')
print('dense200 vs after200: heldoutBefore identical', d['heldoutBefore']==a['heldoutBefore'], 'iteration1 loss identical', beats(E+'dense200')[0]['loss']==beats(P+'after200')[0]['loss'])
