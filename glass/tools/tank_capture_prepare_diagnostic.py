#!/usr/bin/env python3
"""CPU-only train-seed -> heldout recorded sensor-Z diagnostic; never a pose gate.
Reuses the production JS COLMAP binary reader through Node. Does not write to the dataset.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import uuid
import numpy as np
from PIL import Image, ImageDraw, ImageFont

READER = '/Users/ben/work/splatstudio-build/orin-drone/splatstudio/main/poses/colmap-bin.mjs'

def sha(file):
    h = hashlib.sha256()
    with open(file, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def quaternion_rotation(q):
    w,x,y,z=np.asarray(q,dtype=float)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def project_nearest_z(points, camera, image):
    """No interpolation/surface fill. Each point hits its nearest pixel center; nearest Z wins."""
    w,h=int(camera['width']),int(camera['height'])
    pc=np.asarray(points,dtype=float) @ quaternion_rotation(image['qvec']).T + image['tvec']
    pc=pc[np.isfinite(pc).all(axis=1)&(pc[:,2]>0)]
    u=np.floor(camera['fx']*pc[:,0]/pc[:,2]+camera['cx']+.5)
    v=np.floor(camera['fy']*pc[:,1]/pc[:,2]+camera['cy']+.5)
    inside=np.isfinite(u)&np.isfinite(v)&(u>=0)&(u<w)&(v>=0)&(v<h)
    z=np.full(w*h,np.inf,dtype=float)
    np.minimum.at(z, v[inside].astype(int)*w+u[inside].astype(int), pc[inside,2])
    z[~np.isfinite(z)]=0
    return z.reshape(h,w), int(inside.sum())

def residual_metrics(predicted,sensor):
    valid=np.isfinite(sensor)&(sensor>0)
    projected=np.isfinite(predicted)&(predicted>0)
    common=valid&projected
    p,s=predicted[common],sensor[common]
    err=p-s
    return {'pixels':int(sensor.size),'sensorObservedPixels':int(valid.sum()),
            'projectedPixels':int(projected.sum()),'matchedPixels':int(common.sum()),
            'coverageOfSensorObserved':float(common.sum()/valid.sum()) if valid.any() else None,
            'sensorObservedFraction':float(valid.mean()),
            'rmseM':float(np.sqrt(np.mean(err**2))) if err.size else None,
            'medianAbsoluteResidualM':float(np.median(np.abs(err))) if err.size else None,
            'meanAbsoluteResidualM':float(np.mean(np.abs(err))) if err.size else None,
            'p90AbsoluteResidualM':float(np.quantile(np.abs(err),.9)) if err.size else None,
            'meanSignedResidualM':float(err.mean()) if err.size else None,
            'AbsRel':float(np.mean(np.abs(err)/s)) if err.size else None}, common

def gray(values, maximum, valid):
    q=(np.clip(values/maximum,0,1)*255).astype(np.uint8)
    q[~valid]=0
    return Image.fromarray(q).convert('RGB')

def error_image(error,valid):
    v=np.clip(error,0,1)
    rgb=np.stack([np.minimum(v*2,1),np.clip(v*2-1,0,1),np.zeros_like(v)],axis=-1)
    rgb[~valid]=0
    return Image.fromarray((rgb*255).astype(np.uint8))

def contact_sheet(rows, out):
    w,h=256,192; gap=12; margin=18; rowh=h+58
    sheet=Image.new('RGB',(4*w+3*gap+2*margin,126+len(rows)*rowh),(248,249,251))
    draw=ImageDraw.Draw(sheet)
    try:
        font=ImageFont.truetype('/System/Library/Fonts/Menlo.ttc',12)
        title=ImageFont.truetype('/System/Library/Fonts/Menlo.ttc',16)
    except OSError:
        font=title=ImageFont.load_default()
    draw.text((margin,15),'iPad tank: heldout RGB + recorded Z vs training seed projection',fill='black',font=title)
    draw.text((margin,44),'MEASURED diagnostic. All residuals retained; occlusions, gaps and ARKit drift may contribute.',fill='black',font=font)
    draw.text((margin,64),'Black = no observation/projected point. Depth display 0..12m; error display clips at 1m only.',fill='black',font=font)
    for col,label in enumerate(['Heldout RGB (256 x 192)','Recorded sensor Z (0..12m)','Train-only nearest Z (0..12m)','Absolute Z residual (0..1m)']):
        draw.text((margin+col*(w+gap),94),label,fill='black',font=font)
    for i,r in enumerate(rows):
        y=126+i*rowh
        metric=r['metrics']
        coverage='not observed' if metric['coverageOfSensorObserved'] is None else f"{metric['coverageOfSensorObserved']:.1%}"
        rmse='unmeasured' if metric['rmseM'] is None else f"{metric['rmseM']:.3f}m"
        median='unmeasured' if metric['medianAbsoluteResidualM'] is None else f"{metric['medianAbsoluteResidualM']:.3f}m"
        line=f"{r['name']}  MEASURED | coverage {coverage} | RMSE {rmse} | median abs {median}"
        draw.text((margin,y),line,fill='black',font=font)
        sensor,pred,common=r['sensor'],r['projected'],r['common']
        imgs=[r['color'],gray(sensor,12,sensor>0),gray(pred,12,pred>0),error_image(np.abs(pred-sensor),common)]
        for col,img in enumerate(imgs):sheet.paste(img.resize((w,h),Image.Resampling.NEAREST),(margin+col*(w+gap),y+29))
    sheet.save(out)

def diagnose(root,out):
    root,out=Path(root).resolve(),Path(out).resolve()
    if out.exists():raise ValueError('output already exists')
    r=json.loads((root/'report.json').read_text()); split=r['evaluation']; model=root/'dataset/sparse/0'
    for filename,key in [('images.bin','imagesBinSha256'),('points3D.bin','points3DBinSha256')]:
        if sha(model/filename)!=split[key]:raise ValueError('dataset changed after split audit: '+filename)
    # Dynamic import permits path as data, with no shell interpolation or new binary decoder.
    code="""const {readImagesBin,readPoints3DBin}=await import(process.env.READER);
const images=readImagesBin(process.argv[1]+'/images.bin').images;
const points=readPoints3DBin(process.argv[1]+'/points3D.bin',{withTracks:true}).points;
console.log(JSON.stringify({images,points:points.map(p=>({xyz:p.xyz,track:p.track}))}));"""
    result=subprocess.run(['node','--input-type=module','-e',code,str(model)],env={**os.environ,'READER':READER},capture_output=True,text=True,check=True,timeout=60)
    binary=json.loads(result.stdout); images=binary['images']; points=binary['points']
    if [i['name'] for i in images]!=split['binaryImageOrder']:raise ValueError('binary image order mismatch')
    train_ids={i['imageId'] for i in images if i['name'] in split['train']}
    if any(not p['track'] or any(t['imageId'] not in train_ids for t in p['track']) for p in points):raise ValueError('points reference heldout or unknown source')
    xyz=np.array([p['xyz'] for p in points],dtype=float)
    camera=r['calibration']['color']; rows=[]; all_pred=[];all_sensor=[]
    for image in images:
        if image['name'] not in split['heldout']:continue
        f=next(f for f in r['frames'] if f['name']==image['name'])
        if f['seedCount'] or image['numPoints2D']:raise ValueError('heldout seeds/observations present')
        color_path=root/'dataset/images'/image['name']
        if sha(color_path)!=f['sourceImageSha256']:raise ValueError('source image changed')
        sensor=np.asarray(Image.open(root/'sensor-depth'/image['name']),dtype=float)*r['depthUnitM']
        predicted,projection_count=project_nearest_z(xyz,camera,image)
        if sensor.shape!=predicted.shape:raise ValueError('sensor calibration shape mismatch')
        metrics,common=residual_metrics(predicted,sensor)
        row={'name':image['name'],'timestamp_ns':f['timestamp_ns'],'sourceOrdinal':f['sourceOrdinal'],
             'sourceImageSha256':f['sourceImageSha256'],'metrics':metrics,'inFrameSeedProjections':projection_count,
             'color':Image.open(color_path).convert('RGB'),'sensor':sensor,'projected':predicted,'common':common}
        rows.append(row);all_pred.append(predicted);all_sensor.append(sensor)
        print(json.dumps({'stage':'heldout-depth-diagnostic','name':image['name'],**metrics}),flush=True)
    aggregate,_=residual_metrics(np.concatenate(all_pred),np.concatenate(all_sensor))
    tmp=out.with_name(out.name+'.part-'+str(uuid.uuid4())); tmp.mkdir(parents=True)
    try:
        contact_sheet(rows,tmp/'heldout-depth.png')
        report={'schema':'arachnid.tank-heldout-depth-diagnostic/v1','state':'measured','qualityVerdict':'not-assessed',
                'preparedReport':str(root/'report.json'),'source':r['source'],'derivedSource':r['derivedSource'],
                'split':split,'calibration':camera,'depthUnitM':r['depthUnitM'],'seedPoints':len(points),
                'method':'Project all train-only depth seeds through heldout recorded optical camera poses. Round nearest pixel center and take smallest positive Z. Compare only where projected seed and real heldout sensor Z both exist. No clipping, trimming, interpolation, affine fit or depth filling.',
                'aggregate':aggregate,'frames':[{k:v for k,v in row.items() if k not in ['color','sensor','projected','common']} for row in rows],
                'contactSheet':'heldout-depth.png','displayOnly':{'depthMaximumM':12,'errorMaximumM':1},
                'limitations':['Diagnostic includes occlusion, sparse projection and possible ARKit drift; neither camera poses nor sensor depth is independent ground truth.',
                               'Self-projection residual in preparation verifies coordinate math only, not ARKit geometric accuracy.',
                               'Sensor depth and all heldout frames are used only by this read-only diagnostic, never by initialization.',
                               'Unobserved pixels do not count as accurate depth or improved density.','Training and heldout share one capture and measured pose system; this is not a cross-capture evaluation.']}
        (tmp/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        if out.exists():raise ValueError('output appeared during diagnostic')
        tmp.rename(out)
    finally:
        if tmp.exists():shutil.rmtree(tmp)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepared',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    report=diagnose(a.prepared,a.out);print(json.dumps({'stage':'complete','report':str(Path(a.out).resolve()/'report.json'),'aggregate':report['aggregate']}))
