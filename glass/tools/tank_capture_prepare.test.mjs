import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {inflateSync} from 'node:zlib';
import {arkitToColmap,cameraToWorld,projectWorld,matrixQuaternion,splitTrajectory,evaluationSplit,assertSeedSplit,depthPng,prepareTankCapture} from './tank_capture_prepare.mjs';
import {cameraCenter} from '/Users/ben/work/splatstudio-build/orin-drone/splatstudio/main/poses/colmap-bin.mjs';
const near=(a,b,t=1e-10)=>a.forEach((v,i)=>assert.ok(Math.abs(v-b[i])<t,`${a} != ${b}`));
const eye=[1,0,0,0,1,0,0,0,1];
test('ARKit optical conversion reverses y/z before inverting the recorded camera pose',()=>{
 const model=arkitToColmap({R:eye,translation:[1,2,3]});
 near(cameraToWorld(model,[.5,.25,2]),[1.5,1.75,1]);
 near(projectWorld(model,{fx:100,fy:80,cx:50,cy:40},[1.5,1.75,1]),[75,50,2]);
 near(cameraCenter({qvec:model.qvec,tvec:model.t}),[1,2,3]);
 near(model.qvec,[0,1,0,0]);
});
test('a measured 90-degree roll preserves world position and pixel correspondence',()=>{
 const model=arkitToColmap({R:[0,-1,0,1,0,0,0,0,1],translation:[4,5,6]});
 near(cameraToWorld(model,[.1,.2,2]),[4.2,5.1,4]);
 near(projectWorld(model,{fx:200,fy:200,cx:128,cy:96},[4.2,5.1,4]),[138,116,2]);
 near(cameraCenter({qvec:model.qvec,tvec:model.t}),[4,5,6]);
});
test('quaternion conversion handles 180-degree rotations around all axes',()=>{
 for(const [r,q] of [[eye,[1,0,0,0]],[[1,0,0,0,-1,0,0,0,-1],[0,1,0,0]],[[-1,0,0,0,1,0,0,0,-1],[0,0,1,0]],[[-1,0,0,0,-1,0,0,0,1],[0,0,0,1]]])near(matrixQuaternion(r),q);
});
const pose=(x,t)=>({translation:[x,0,0],logTimeNs:String(BigInt(t)*1000000000n)});
test('trajectory partitions real jumps and gaps without stitching artificial motion',()=>{
 const t=splitTrajectory([pose(0,0),pose(.1,1),pose(4,2),pose(4.1,3),pose(4.2,7)]);
 assert.deepEqual(t.segments.map(s=>[s.start,s.end]),[[0,2],[2,4],[4,5]]);
 assert.equal(t.breaks.length,2);near(t.segments.map(s=>s.pathM),[.1,.1,0]);
 assert.throws(()=>splitTrajectory([pose(0,1),pose(.1,0)]),/backwards/);
});
test('every8 split follows binary record order rather than sorting names',()=>{
 const a=Array.from({length:32},(_,i)=>({name:String(32-i).padStart(4,'0')+'.png'}));
 const s=evaluationSplit(a);assert.deepEqual(s.heldout,['0032.png','0024.png','0016.png','0008.png']);assert.equal(s.train.length,28);
 assert.deepEqual(s.requiredFlags,['--eval','--test-every','8']);
 assert.throws(()=>evaluationSplit(a,0),/testEvery/);assert.throws(()=>evaluationSplit(a.slice(0,3)),/too few/);
 assert.throws(()=>evaluationSplit(Array(8).fill({name:'same'})),/duplicate/);
});
function auditFixture(){const images=Array.from({length:8},(_,i)=>({name:`${i}.png`,imageId:i+1,numPoints2D:i?1:0}));return {images,split:evaluationSplit(images),points:images.slice(1).map(i=>({track:[{imageId:i.imageId,point2DIdx:0}]}))};}
test('seed audit permits only train observation references',()=>{const a=auditFixture();assert.deepEqual(assertSeedSplit(a.images,a.points,a.split),{verified:true,seedPoints:7,heldoutSeedPoints:0,heldoutObservations:0,trainFrames:7,heldoutFrames:1});});
test('seed audit refuses heldout RGB/depth seed leakage and unknown image references',()=>{
 for(const id of [1,999]){const a=auditFixture();a.points[0].track[0].imageId=id;assert.throws(()=>assertSeedSplit(a.images,a.points,a.split),/heldout or unknown/);}
 const a=auditFixture();a.images[0].numPoints2D=1;assert.throws(()=>assertSeedSplit(a.images,a.points,a.split),/heldout image/);
});
test('seed audit detects post-converter order changes and unproven points',()=>{
 const a=auditFixture();assert.throws(()=>assertSeedSplit([...a.images].reverse(),a.points,a.split),/order changed/);
 a.points[0].track=[];assert.throws(()=>assertSeedSplit(a.images,a.points,a.split),/missing/);
});
test('sensor PNG preserves measured uint16, respects row padding, invalidates saturation',()=>{
 const data=Buffer.alloc(12,255);[0,1000,65535,4000].forEach((v,i)=>data.writeUInt16LE(v,Math.floor(i/2)*6+(i%2)*2));
 const png=depthPng({width:2,height:2,step:6,data});assert.equal(png[24],16);assert.equal(png[25],0);
 let offset=8,idat=[];while(offset<png.length){const n=png.readUInt32BE(offset);if(png.toString('ascii',offset+4,offset+8)==='IDAT')idat.push(png.subarray(offset+8,offset+8+n));offset+=n+12;}
 assert.deepEqual([...inflateSync(Buffer.concat(idat))],[0,0,0,3,232,0,0,0,15,160]);
});
test('refusal leaves existing outputs and source untouched',async()=>{
 const root=fs.mkdtempSync(path.join(os.tmpdir(),'tank-prepare-'));try{
 const file=path.join(root,'bad.bag'),outDir=path.join(root,'out');fs.writeFileSync(file,'not a rosbag file\n');
 await assert.rejects(prepareTankCapture({file,outDir,maxFrames:1}),/maxFrames/);
 await assert.rejects(prepareTankCapture({file,outDir,maxFrames:257}),/maxFrames/);
 await assert.rejects(prepareTankCapture({file,outDir,maxFrames:256,testEvery:32,seedStride:8}),/not a rosbag/);
 await assert.rejects(prepareTankCapture({file,outDir}),/not a rosbag/);
 assert.deepEqual(fs.readdirSync(root),['bad.bag']);fs.mkdirSync(outDir);fs.writeFileSync(path.join(outDir,'keep'),'unchanged');
 await assert.rejects(prepareTankCapture({file,outDir}),/already exists/);assert.equal(fs.readFileSync(path.join(outDir,'keep'),'utf8'),'unchanged');
 }finally{fs.rmSync(root,{recursive:true,force:true})}
});
