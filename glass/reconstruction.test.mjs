import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import {pathToFileURL} from 'node:url';
import {FRONTEND,topicRole,depthSample,poseMotion,baselineRequest,prepareRecoveredDataset} from './reconstruction.mjs';
const {encodeImagesBin,encodeCamerasBin,encodePoints3DBin,cameraAt}=await import(pathToFileURL(path.join(FRONTEND,'test/colmap-fixture.mjs')));

function fixture(t){
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'reconstruct-'));t.after(()=>fs.rmSync(root,{recursive:true,force:true}));
  const recoveryDir=path.join(root,'recovery');fs.mkdirSync(path.join(recoveryDir,'images'),{recursive:true});fs.mkdirSync(path.join(recoveryDir,'sparse','0'),{recursive:true});
  const frames=Array.from({length:8},(_,i)=>({name:String(i+1).padStart(4,'0')+'.jpg',logTime:String(1700000000000000123n+BigInt(i)*100000000n),publishTime:String(1700000000000000122n+BigInt(i)*100000000n),sequence:i}));
  frames.forEach(f=>fs.writeFileSync(path.join(recoveryDir,'images',f.name),Buffer.from([255,216,255,217])));
  const images=frames.map((f,i)=>cameraAt(i+1,f.name,[i,0,0]));
  fs.writeFileSync(path.join(recoveryDir,'sparse','0','images.bin'),encodeImagesBin(images));
  fs.writeFileSync(path.join(recoveryDir,'sparse','0','cameras.bin'),encodeCamerasBin([{cameraId:1,modelId:1,width:2,height:2,params:[2,2,1,1]}]));
  fs.writeFileSync(path.join(recoveryDir,'sparse','0','points3D.bin'),encodePoints3DBin(Array.from({length:30},(_,i)=>({pointId:i+1,xyz:[i,0,1],rgb:[100,100,100],error:.4,track:[]}))));
  fs.writeFileSync(path.join(recoveryDir,'frames.json'),JSON.stringify({frames}));fs.writeFileSync(path.join(recoveryDir,'gate.json'),JSON.stringify({pass:true}));
  return {recoveryDir,outDir:path.join(root,'prepared'),frames,images};
}

test('depth audit honors padded rows, units, zero and saturation without inventing range',()=>{
  const data=Buffer.alloc(12,255);[0,1000,2000,65535].forEach((n,i)=>data.writeUInt16LE(n,Math.floor(i/2)*6+i%2*2));
  const report=depthSample({width:2,height:2,step:6,encoding:'mono16',depth_scale_m:.001,data});
  assert.equal(report.validFraction,.5);assert.equal(report.saturatedFraction,.25);assert.equal(report.minM,1);assert.equal(report.maxM,2);
  assert.equal(depthSample({width:1,height:1,encoding:'mono16',depth_scale_m:.001,data:Buffer.alloc(2)}).minM,null);
  assert.throws(()=>depthSample({width:2,height:2,step:4,encoding:'mono16',data}),/metres-per-unit/);
  assert.throws(()=>depthSample({width:2,height:2,encoding:'mono16',depth_scale_m:.001,data:Buffer.alloc(2)}),/Truncated/);
});
test('big endian depth is decoded from its declared byte order',()=>{
  const data=Buffer.from([3,232]);assert.equal(depthSample({width:1,height:1,encoding:'16UC1',depth_scale_m:.001,is_bigendian:true,data}).maxM,1);
});
test('255 fixed poses are not accepted as a usable motion track',()=>{
  const p=poseMotion(Array.from({length:255},()=>[0,0,0]));assert.equal(p.moving,false);assert.equal(p.translationSpan,0);
  assert.equal(poseMotion([[0,0,0],[1,2,2]]).translationSpan,3);assert.equal(poseMotion([]).translationSpan,null);
});
test('topic roles distinguish camera calibration from depth pixels',()=>{
  assert.equal(topicRole({topic:'/d455/depth/camera_info',schema:'arachnid.sensor.CameraInfo'}),'calibration');
  assert.equal(topicRole({topic:'/thermal/image',schema:'arachnid.sensor.ThermalImage'}),'thermal');
  assert.equal(topicRole({topic:'/color/3',schema:'arachnid.sensor.ColorImage'}),'color');
});
test('current LichtFeld profile exports from project.licht and cannot dispatch as legacy mesh',()=>{
  const request=baselineRequest('scene',{}, {images:Array(8),points:30,meanReprojPx:.4});
  assert.equal(request.job_kind,'reconstruct_v2');assert.equal(request.dispatch.enabled,false);assert.equal(request.depth.enabled,false);
  assert.equal(request.trainer.checkpoint,'artifacts/train/project.licht');assert.equal(request.exports.length,4);
  assert.deepEqual(request.exports[0].argv,['convert','artifacts/train/project.licht','artifacts/scene.ply']);
  assert.ok(!request.trainer.argv.includes('--use-depth-loss'));assert.ok(!request.trainer.argv.includes('--save-project-at-iter'));
});
test('preparation copies the registered model, keeps exact clocks and never marks training done',t=>{
  const f=fixture(t);const r=prepareRecoveredDataset({...f,source:{id:'test'},mode:'rgb-baseline'});
  assert.equal(r.state,'prepared');assert.equal(r.contract.conformant,true);assert.equal(r.files,11);
  const meta=JSON.parse(fs.readFileSync(path.join(r.dataset,'meta','frames.json')));assert.equal(meta.frames[0].timestamp_ns,f.frames[0].logTime);assert.equal(meta.frames[0].a,null);
  assert.equal(JSON.parse(fs.readFileSync(path.join(r.dataset,'meta','geo.json'))).scale_source,'none');
  assert.equal(fs.existsSync(path.join(f.outDir,'.train.done')),false);assert.equal(fs.existsSync(path.join(r.dataset,'depth')),false);
  assert.deepEqual(fs.readFileSync(path.join(r.dataset,'sparse','0','images.bin')),fs.readFileSync(path.join(f.recoveryDir,'sparse','0','images.bin')));
  assert.throws(()=>prepareRecoveredDataset({...f,mode:'rgb-baseline'}),/already exists/);
});
test('depth/thermal requests and stale failed recoveries cannot silently become RGB success',t=>{
  const f=fixture(t);assert.throws(()=>prepareRecoveredDataset({...f,mode:'rgbd-thermal'}),/Only the explicit RGB baseline/);
  fs.writeFileSync(path.join(f.recoveryDir,'gate.json'),JSON.stringify({pass:false}));
  assert.throws(()=>prepareRecoveredDataset({...f,mode:'rgb-baseline'}),/did not pass/);assert.equal(fs.existsSync(f.outDir),false);
});
test('missing images and escaping names refuse before installing a dataset',t=>{
  const f=fixture(t);f.images[0].name='../outside.jpg';f.frames[0].name='../outside.jpg';
  fs.writeFileSync(path.join(f.recoveryDir,'frames.json'),JSON.stringify({frames:f.frames}));
  fs.writeFileSync(path.join(f.recoveryDir,'sparse','0','images.bin'),encodeImagesBin(f.images));
  assert.throws(()=>prepareRecoveredDataset({...f,mode:'rgb-baseline'}),/escapes/);assert.equal(fs.existsSync(f.outDir),false);
});
