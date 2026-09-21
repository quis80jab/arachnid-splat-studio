import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {encodePng} from './tools/rig_bag_sample.mjs';
import {validateWorkerOutput,finalEvaluation,readLegacyCheckpoint} from './reconstruction-output.mjs';

const sha=b=>createHash('sha256').update(b).digest('hex');
function fixture(t){
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'v2-output-'));t.after(()=>fs.rmSync(root,{recursive:true,force:true}));
  const expected={requestHash:'a'.repeat(64),profileId:'pinned',binarySha256:'b'.repeat(64),iterations:50,maxGaussians:50000,testEvery:8,trainFrames:7,heldoutFrames:1,datasetDir:'/immutable/dataset',optimizationConfig:{iterations:50,max_cap:50000,strategy:'mrnf',use_depth_loss:false,eval_steps:[50],save_steps:[50],means_lr:.00016}};
  const params={optimization:{...expected.optimizationConfig},dataset:{test_every:8,resize_factor:1}};
  const report={status:'success',exitCode:0,requestSha256:expected.requestHash,profileId:expected.profileId,binarySha256:expected.binarySha256,requestedIterations:50,depthLossEnabled:false,sourceDataset:expected.datasetDir,remoteCleanup:{confirmed:true},finalGaussians:2,trainingSeconds:1,evaluations:[{iteration:50,psnr:20,ssim:.7,gaussians:2}],artifacts:[]};
  const write=(name,bytes)=>{const full=path.join(root,'artifacts',name);fs.mkdirSync(path.dirname(full),{recursive:true});fs.writeFileSync(full,bytes);const a={path:name,bytes:Buffer.byteLength(bytes),sha256:sha(bytes)};report.artifacts=report.artifacts.filter(x=>x.path!==name).concat(a)};
  const checkpoint=()=>{const json=Buffer.from(JSON.stringify(params)),h=Buffer.alloc(40);h.writeUInt32LE(0x4c464b50,0);h.writeUInt32LE(1,4);h.writeInt32LE(50,8);h.writeUInt32LE(2,12);h.writeBigUInt64LE(40n,24);h.writeBigUInt64LE(BigInt(json.length),32);write('train/checkpoints/checkpoint.resume',Buffer.concat([h,json]))};
  const names=['x','y','z','f_dc_0','f_dc_1','f_dc_2','opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3'];
  const h=Buffer.from(`ply\nformat binary_little_endian 1.0\nelement vertex 2\n${names.map(n=>'property float '+n).join('\n')}\nend_header\n`),body=Buffer.alloc(2*names.length*4);body.writeFloatLE(1,10*4);body.writeFloatLE(1,(names.length+10)*4);
  write('train/scene.ply',Buffer.concat([h,body]));checkpoint();
  write('train/metrics.csv','iteration,psnr,ssim,time_per_image,num_gaussians\n50,20,0.7,0.001,2\n');
  write('train.log','7 train + 1 val cameras\nFinal splats: 2\nTraining completed in 1s\n');write('exitcode.txt','0');
  write('train/eval_step_50/0.png',encodePng({width:2,height:1,data:Buffer.from([1,2,3,4,5,6])}));
  const gate=()=>validateWorkerOutput({root,expected,report});
  return {root,expected,params,report,write,checkpoint,gate};
}
test('completed execution requires independently readable checkpoint, metrics, PNGs and full PLY',t=>{const f=fixture(t);const gate=f.gate();assert.equal(gate.pass,true);assert.equal(gate.metrics.psnr,20);assert.match(gate.reason,/quality requires review/)});
test('a success report cannot bypass remote cleanup or request/binary identity',t=>{const f=fixture(t);for(const [key,value] of [['requestSha256','0'.repeat(64)],['binarySha256','0'.repeat(64)],['sourceDataset','/other'],['remoteCleanup',{confirmed:false}],['exitCode',1]]){const old=f.report[key];f.report[key]=value;assert.throws(f.gate);f.report[key]=old}});
test('a new digest cannot bless a corrupt or nonfinite Gaussian body',t=>{const f=fixture(t),file=path.join(f.root,'artifacts/train/scene.ply'),bytes=fs.readFileSync(file);bytes.writeFloatLE(NaN,bytes.length-4);f.write('train/scene.ply',bytes);assert.throws(f.gate,/nonfinite/)});
test('different final budget, split, or a less visible optimization field refuses',t=>{const f=fixture(t);for(const [obj,key,value] of [[f.params.optimization,'iterations',49],[f.params.dataset,'test_every',4],[f.params.optimization,'means_lr',.16],[f.params.optimization,'eval_steps',[7000]]]){const old=obj[key];obj[key]=value;f.checkpoint();assert.throws(f.gate);obj[key]=old}f.checkpoint();assert.equal(f.gate().pass,true)});
test('float32 parameter serialization is accepted within the trainer precision',t=>{const f=fixture(t);f.params.optimization.means_lr=Math.fround(f.params.optimization.means_lr);f.checkpoint();assert.equal(f.gate().pass,true)});
test('final evaluation is mandatory and cannot be duplicated or claimed at an earlier step',t=>{const f=fixture(t);for(const rows of ['49,20,.7,.001,2\n','50,20,.7,.001,2\n50,20,.7,.001,2\n','50,NaN,.7,.001,2\n']){f.write('train/metrics.csv','iteration,psnr,ssim,time_per_image,num_gaussians\n'+rows);assert.throws(f.gate,/finite final/)}assert.throws(()=>finalEvaluation('wrong\n50,20,.7,.001,2',50),/schema/)});
test('digest-matched truncated PNG or missing held-out comparisons still refuse',t=>{const f=fixture(t),name='train/eval_step_50/0.png';const bytes=fs.readFileSync(path.join(f.root,'artifacts',name));f.write(name,bytes.subarray(0,33));assert.throws(f.gate);f.report.artifacts=f.report.artifacts.filter(x=>x.path!==name);assert.throws(f.gate,/incomplete/)});
test('artifact inventory cannot escape to another job',t=>{const f=fixture(t);f.report.artifacts.push({path:'../outside',bytes:1,sha256:'a'.repeat(64)});assert.throws(f.gate,/relative path/)});
test('checkpoint JSON must end at its declared byte range',t=>{const f=fixture(t),file=path.join(f.root,'artifacts/train/checkpoints/checkpoint.resume');fs.appendFileSync(file,'unexpected');assert.throws(()=>readLegacyCheckpoint(file),/range/)});
