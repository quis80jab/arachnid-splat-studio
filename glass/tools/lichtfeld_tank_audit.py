#!/usr/bin/env python3
"""Audit the prepared train-only RGB-D seed model without editing its dataset."""
import argparse
import datetime as dt
import json
from pathlib import Path
import struct
import sys
import uuid
sys.dont_write_bytecode = True
from lichtfeld_cuda_baseline import ROOT, sha, save


def rotation(q):
    import numpy as np
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                     [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                     [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])


def audit(root):
    import numpy as np
    from PIL import Image
    data=root/'dataset'
    report=json.loads((root/'report.json').read_text())
    request=json.loads((root/'request.json').read_text())
    split=json.loads((data/'meta/evaluation-split.json').read_text())
    frame_count=report['dataset']['frames'];test_every=split['testEvery']
    if (frame_count,test_every) not in ((64,8),(256,32)):
        raise ValueError('Only the two explicitly authorized tank profiles are permitted')
    if request['state']!='prepared' or request['mode']!='rgb-depth-seeded' or report['dataset']['depthSupervision']:
        raise ValueError('Require final RGB-D-seeded, depth-loss-off preparation')
    source=request['source'];mcap=Path(source['path'])
    if sha(mcap)!=source['sha256'] or mcap.stat().st_size!=source['bytes']:
        raise ValueError('Source capture bytes changed')
    if abs(mcap.stat().st_mtime*1000-source['mtimeMs'])>0.01:
        raise ValueError('Source capture mtime changed')
    if sha(data/'sparse/0/images.bin')!=split['imagesBinSha256'] or sha(data/'sparse/0/points3D.bin')!=split['points3DBinSha256']:
        raise ValueError('Split binary hash changed')
    with (data/'sparse/0/cameras.bin').open('rb') as f:
        n,=struct.unpack('<Q',f.read(8));cid,model,width,height=struct.unpack('<iiQQ',f.read(24));intrinsics=struct.unpack('<dddd',f.read(32))
        if n!=1 or model!=1 or (width,height)!=(256,192) or f.read(1):
            raise ValueError('Expected one actual 256x192 PINHOLE camera')
    calibration=report['calibration']['depth']
    if not np.allclose(intrinsics,[calibration[k] for k in ('fx','fy','cx','cy')],rtol=0,atol=1e-9):
        raise ValueError('Prepared intrinsics differ from recorded depth calibration')
    fx,fy,cx,cy=intrinsics
    frame_by_name={f['name']:f for f in report['frames']}
    records={};order=[];pose_errors=[]
    with (data/'sparse/0/images.bin').open('rb') as f:
        n,=struct.unpack('<Q',f.read(8))
        for _ in range(n):
            row=struct.unpack('<idddddddi',f.read(64));iid=row[0];R=rotation(row[1:5]);t=np.array(row[5:8])
            name=bytearray()
            while (c:=f.read(1))!=b'\0':
                if not c:raise ValueError('Truncated image name')
                name.extend(c)
            name=name.decode();count,=struct.unpack('<Q',f.read(8))
            obs=np.frombuffer(f.read(count*24),dtype=[('x','<f8'),('y','<f8'),('pid','<i8')]).copy()
            image=data/'images'/name
            if sha(image)!=frame_by_name[name]['sourceImageSha256']:
                raise ValueError('Image differs from original prepared source frame')
            with Image.open(image) as im: rgb=np.asarray(im.convert('RGB'))
            with Image.open(root/'sensor-depth'/name) as im: depth=np.asarray(im)
            if rgb.shape!=(192,256,3) or depth.shape!=(192,256) or depth.dtype!=np.uint16:
                raise ValueError('RGB/depth domain mismatch')
            source_pose=json.loads((root/'source-poses'/Path(name).with_suffix('.json')).read_text())
            source_R=np.array(source_pose['R']).reshape(3,3)
            expected_R=(source_R@np.diag([1,-1,-1])).T
            expected_t=-expected_R@np.array(source_pose['translation'])
            pose_error=max(float(np.abs(R-expected_R).max()),float(np.abs(t-expected_t).max()))
            if pose_error>1e-7:raise ValueError('Prepared pose differs from recorded ARKit optical transform')
            pose_errors.append(pose_error)
            records[iid]={'name':name,'R':R,'t':t,'obs':obs,'rgb':rgb,'depth':depth}
            order.append(name)
    if order!=split['binaryImageOrder'] or order[::test_every]!=split['heldout'] or len(order)!=frame_count:
        raise ValueError('Final serialized evaluation order differs')
    held=set(split['heldout']);held_ids={i for i,v in records.items() if v['name'] in held}
    if any(len(records[i]['obs']) for i in held_ids):raise ValueError('Heldout has seed observations')
    maximum_xyz_error=0.;tracks=0;used_ids=set()
    unit=report['depthUnitM']
    if not 0.00099<unit<0.00101 or report['dataset']['scaleSource']!='arkit':
        raise ValueError('Expected recorded ARKit and millimetre depth scale')
    with (data/'sparse/0/points3D.bin').open('rb') as f:
        points,=struct.unpack('<Q',f.read(8))
        for _ in range(points):
            pid,x,y,z,r,g,b,error,length=struct.unpack('<QdddBBBdQ',f.read(51))
            if length<1:raise ValueError('Seed lacks provenance track')
            for _ in range(length):
                iid,index=struct.unpack('<ii',f.read(8))
                if iid in held_ids or iid not in records:raise ValueError('Seed uses heldout/unknown RGB-D')
                v=records[iid];obs=v['obs'][index];px,py=int(obs['x']),int(obs['y'])
                if obs['pid']!=pid or px!=obs['x'] or py!=obs['y']:raise ValueError('Seed observation mismatch')
                raw=int(v['depth'][py,px]);Z=raw*unit
                expected=v['R'].T@(np.array([(px-cx)*Z/fx,(py-cy)*Z/fy,Z])-v['t'])
                err=float(np.abs(expected-[x,y,z]).max());maximum_xyz_error=max(maximum_xyz_error,err)
                if raw in (0,65535) or err>1e-5 or tuple(v['rgb'][py,px])!=(r,g,b):
                    raise ValueError('Seed XYZ/color differs from train-only recorded RGB-D')
                tracks+=1;used_ids.add(iid)
        if f.read(1):raise ValueError('Unexpected trailing point data')
    if points!=report['dataset']['points'] or len(used_ids)!=frame_count-8:raise ValueError('Unexpected train-only seed size')
    out=ROOT/'workspace/lichtfeld-test'/(f'tank{frame_count}-preflight-'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ-')+uuid.uuid4().hex[:6])
    out.mkdir(exist_ok=False)
    files=sorted((data/'images').glob('*.png'))+[data/'sparse/0'/f'{n}.bin' for n in ('cameras','images','points3D')]
    result={'schema':'lichtfeld.tank-capture-audit/v1','passed':True,'profile':f'tank{frame_count}-rgb-depth-seeded',
            'sourceDataset':str(data),'trainingDataset':str(data),'preparationRoot':str(root),
            'preparationReport':str(root/'report.json'),'preparationReportSha256':sha(root/'report.json'),
            'source':source,'sourceRequestSha256':sha(root/'request.json'),'frames':frame_count,'testEvery':test_every,
            'inputFiles':[{'path':str(p.relative_to(data)),'sha256':sha(p),'bytes':p.stat().st_size} for p in files],
            'holdoutNames':split['heldout'],'binaryImageOrder':order,'trainViews':frame_count-8,'validationViews':8,
            'initializationLabel':f'RGB training with RGB-D-seeded initialization from {frame_count-8} train frames only',
            'initialSeedPoints':points,'seedTracksAudited':tracks,'heldoutSeedTracks':0,'heldoutObservations':0,
            'camera':{'model':'PINHOLE','width':width,'height':height,'fx':fx,'fy':fy,'cx':cx,'cy':cy},
            'scaleStatus':'metric','scaleSource':'ARKit poses and recorded depth units; no external accuracy ground truth',
            'maximumPoseTransformError':max(pose_errors),'maximumSeedCoordinateErrorM':maximum_xyz_error,
            'depthUnitM':unit,'depthLossEnabled':False,
            'limits':['RGB-D-seeded model, not an independent RGB-only vs depth comparison.',
                      'Metric units from ARKit/device calibration do not establish external accuracy.',
                      'Trainseed-to-heldout sensor depth diagnostic indicates substantial mismatch; preserve its separate report.'],
            'heldoutDepthDiagnostic':str(ROOT/'workspace/tank-test/ipad-may27-64-heldout-diagnostic/report.json')}
    save(out/'capture-manifest.json',result)
    print(out/'capture-manifest.json')
    print(json.dumps({k:result[k] for k in ('passed','initialSeedPoints','seedTracksAudited','maximumPoseTransformError','maximumSeedCoordinateErrorM','heldoutSeedTracks')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('preparation_root',type=Path);a=p.parse_args();audit(a.preparation_root.resolve())
