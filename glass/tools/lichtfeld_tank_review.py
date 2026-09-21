#!/usr/bin/env python3
"""Identify asynchronous eval panels and measure selected final training renders."""
import argparse
import json
import math
from pathlib import Path
import sys
sys.dont_write_bytecode=True
from lichtfeld_cuda_baseline import sha, save


def review(root):
    import numpy as np
    from PIL import Image
    capture=json.loads((root/'capture-manifest.json').read_text())
    run=json.loads((root/'run.json').read_text())
    source=Path(capture['sourceDataset'])
    base=root/('artifacts' if (root/'artifacts').exists() else 'preview')
    images={}
    for name in capture['binaryImageOrder']:
        with Image.open(source/'images'/name) as im:images[name]=np.asarray(im.convert('RGB')).astype(np.int16)
    rows=[]
    for i in range(8):
        path=base/f'train/eval_step_{run["steps"]}/{i}.png'
        with Image.open(path) as im:panel=np.asarray(im.convert('RGB'))
        gt=panel[:,:256].astype(np.int16)
        scores=sorted((float(np.abs(gt-im).mean()),name,int(np.abs(gt-im).max())) for name,im in images.items())
        mae,name,maximum=scores[0]
        if maximum>1 or name not in capture['holdoutNames']:
            raise ValueError(f'Evaluation panel {i} is not a verified holdout: {scores[:2]}')
        rows.append({'panel':i,'evaluationImage':str(path),'sourceName':name,'sha256':sha(path),
                     'sourceSha256':sha(source/'images'/name),'sourcePanelMeanAbsoluteByteDifference':mae,
                     'sourcePanelMaxAbsoluteByteDifference':maximum})
    if {r['sourceName'] for r in rows}!=set(capture['holdoutNames']):raise ValueError('Heldout set mismatch')
    identity={'passed':True,'actualHeldoutViews':8,'sourcePanelVerifiedForEveryView':True,
              'note':'Panel numbering follows asynchronous save/iteration order, not the binary split order.','frames':rows}
    save(root/'evaluation-identity-validation.json',identity)
    train=[]
    for name in run.get('trainingVisualizationNames',[]):
        if name in capture['holdoutNames']:raise ValueError('Training render selects a holdout')
        path=base/'train/timelapse'/Path(name).stem/f'{run["steps"]:06d}.jpg'
        with Image.open(path) as im:render=np.asarray(im.convert('RGB')).astype(np.float32)/255.
        gt=images[name].astype(np.float32)/255.
        mse=float(np.square(render-gt).mean())
        train.append({'name':name,'render':str(path),'groundTruth':str(source/'images'/name),'renderSha256':sha(path),
                      'decodedJpegPsnr':-10*math.log10(max(mse,1e-20)), 'mse':mse})
    result={'iteration':run['steps'],'count':len(train),'frames':train,
            'meanDecodedJpegPsnr':sum(r['decodedJpegPsnr'] for r in train)/len(train) if train else None,
            'limits':'Selected training views, decoded JPEG diagnostic; not the trainer native metric, all-training aggregate, or independent PLY rerender.'}
    save(root/'training-render-metrics.json',result)
    print(json.dumps({'heldoutPanelMapping':{r['panel']:r['sourceName'] for r in rows},
                      'trainingRenders':len(train),'meanDecodedTrainingJpegPsnr':result['meanDecodedJpegPsnr']},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args();review(a.run.resolve())
