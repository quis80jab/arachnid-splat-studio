import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {createArtifactVerifier,createHistoryReader,fileSignature} from './server-history.mjs';
import {DEPTH_MODEL_PROFILES,validateDepthStudyArtifacts,safeStudyArtifact} from './depth-pipeline.mjs';
import {encodePng} from './tools/rig_bag_sample.mjs';

const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
const save=(file,value)=>fs.writeFileSync(file,JSON.stringify(value));
function fixture(t) {
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'studio-history-'));
  t.after(()=>fs.rmSync(root,{recursive:true,force:true}));
  const capture={id:'capture-1',path:path.join(root,'capture.mcap')};
  fs.writeFileSync(capture.path,'real-capture-placeholder-for-stat-test');
  fs.utimesSync(capture.path,1700000000,1700000000);
  const stat=fs.statSync(capture.path),source={id:capture.id,bytes:stat.size,mtimeMs:stat.mtimeMs,fileSignature:fileSignature(capture.path)};
  const depthRoot=path.join(root,'depth-studies'),trainedRoot=path.join(root,'trained');
  fs.mkdirSync(depthRoot);fs.mkdirSync(trainedRoot);
  let hashes=0,validations=0;
  const reader=createHistoryReader({depthRoot,trainedRoot,safeArtifact:safeStudyArtifact,getCapture:id=>id===capture.id?capture:null,
    verifyArtifact:createArtifactVerifier({onHash:()=>hashes++}),
    validateDepthStudyArtifacts:(...args)=>{validations++;return validateDepthStudyArtifacts(...args)}});
  return {root,capture,source,depthRoot,trainedRoot,reader,get hashes(){return hashes},get validations(){return validations}};
}
function gaussianPly({count=2,value=0}={}) {
  const names=['x','y','z','f_dc_0','f_dc_1','f_dc_2','opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3'];
  const header=Buffer.from(`ply\nformat binary_little_endian 1.0\nelement vertex ${count}\n${names.map(n=>'property float '+n).join('\n')}\nend_header\n`);
  const body=Buffer.alloc(count*names.length*4);
  for(let i=0;i<count;i++){body.writeFloatLE(value,i*names.length*4);body.writeFloatLE(1,(i*names.length+names.indexOf('rot_0'))*4)}
  return Buffer.concat([header,body]);
}
function training(f) {
  const id='real-format-run',root=path.join(f.trainedRoot,id),dataset=path.join(f.root,'reconstruction','dataset');
  fs.mkdirSync(path.join(root,'artifacts','train'),{recursive:true});fs.mkdirSync(dataset,{recursive:true});
  save(path.join(dataset,'..','request.json'),{source:f.source});
  const file=path.join(root,'artifacts','train','scene.ply'),bytes=gaussianPly();fs.writeFileSync(file,bytes);
  const report={status:'success',exitCode:0,bodyValidationMatchesTrainer:true,sourceDataset:dataset,finalGaussians:2,artifacts:[{path:'train/scene.ply',bytes:bytes.length,sha256:sha(bytes)}]};
  const reportPath=path.join(root,'report.json');save(reportPath,report);
  return {id,root,file,bytes,report,reportPath};
}
function rawNpy(values) {
  let header="{'descr': '<f4', 'fortran_order': False, 'shape': (2, 2), }";
  header+=' '.repeat((64-(10+header.length+1)%64)%64)+'\n';
  const bytes=Buffer.alloc(10+header.length+values.length*4);
  Buffer.from('934e554d5059','hex').copy(bytes);bytes[6]=1;bytes.writeUInt16LE(header.length,8);bytes.write(header,10);
  values.forEach((v,i)=>bytes.writeFloatLE(v,10+header.length+i*4));return bytes;
}
function depth(f) {
  const id='12345678-1234-1234-1234-123456789abc',root=path.join(f.depthRoot,id),images=path.join(root,'inputs','images'),prediction=path.join(root,'prediction');
  fs.mkdirSync(images,{recursive:true});fs.mkdirSync(prediction);
  const rgb=encodePng({width:2,height:2,data:Buffer.from([1,2,3,4,5,6,7,8,9,10,11,12])});
  fs.writeFileSync(path.join(images,'0001.png'),rgb);fs.writeFileSync(path.join(prediction,'preview.png'),rgb);
  const codes=[0,1,32768,65534],scale=1/65533,offset=1-scale,pixels=Buffer.alloc(8);
  codes.forEach((q,i)=>pixels.writeUInt16BE(q,i*2));
  fs.writeFileSync(path.join(prediction,'depth.png'),encodePng({width:2,height:2,data:pixels,bitDepth:16,colorType:0}));
  const npy=path.join(prediction,'depth.npy');fs.writeFileSync(npy,rawNpy(codes.map(q=>q?q*scale+offset:0)));
  const report={schema:'arachnid.depth-producer/v1',model:'da3-small',...DEPTH_MODEL_PROFILES['da3-small'],representation:'depth',units:'relative',isMetric:false,lichtfeldDepthMode:'ssi-depth',frames:[{name:'0001.png',sourceSha256:sha(rgb),width:2,height:2,validFraction:.75,depthPath:'depth.png',previewPath:'preview.png',rawDepthPath:'depth.npy',encoding:{type:'uint16-affine-relative-depth',units:'relative',invalid:0,reserved:65535,validCodeMin:1,validCodeMax:65534,scale,offset}}]};
  const reportPath=path.join(prediction,'report.json');save(reportPath,report);
  const record={state:'done',model:'da3-small',provenance:{...f.source,captureId:f.capture.id},report,comparison:{state:'measured'},finished:'2026-09-08T22:00:00.000Z'};
  const resultPath=path.join(root,'result.json');save(resultPath,record);
  return {id,root,images,prediction,npy,record,report,reportPath,resultPath};
}

test('trained history hashes full bytes once across repeated history and viewer requests',t=>{
  const f=fixture(t),run=training(f);
  for(let i=0;i<4;i++){assert.equal(f.reader.trainedRuns(f.capture).length,1);assert.equal(f.reader.validatedTraining(run.id).splat.sha256,sha(run.bytes))}
  assert.equal(f.hashes,1);
});
test('V2 history cannot bypass its immutable request and completion gate',t=>{
  const f=fixture(t),run=training(f),id='v2-12345678-1234-1234-1234-123456789abc';fs.renameSync(run.root,path.join(f.trainedRoot,id));
  assert.equal(f.reader.trainedRuns(f.capture).length,0);assert.throws(()=>f.reader.validatedTraining(id),/request and completion gate/);
  let calls=0;const reader=createHistoryReader({depthRoot:f.depthRoot,trainedRoot:f.trainedRoot,getCapture:()=>f.capture,safeArtifact:safeStudyArtifact,validateTrainingRun:()=>{calls++;throw Error('checkpoint changed')}});
  assert.throws(()=>reader.validatedTraining(id),/checkpoint changed/);assert.equal(calls,1);
});
test('same-length PLY corruption invalidates a cached success even with restored mtime',t=>{
  const f=fixture(t),run=training(f);fs.utimesSync(run.file,1700000000,1700000000);
  const before=fs.statSync(run.file,{bigint:true});assert.equal(f.reader.trainedRuns(f.capture).length,1);
  const stat=fs.statSync(run.file),bytes=Buffer.from(run.bytes);bytes[bytes.length-12]^=1;
  fs.writeFileSync(run.file,bytes);fs.utimesSync(run.file,stat.atime,stat.mtime);
  assert.equal(fs.statSync(run.file,{bigint:true}).mtimeNs,before.mtimeNs,'mtime is restored exactly, so only ctime can reveal this write');
  assert.equal(fs.statSync(run.file).size,run.report.artifacts[0].bytes);
  assert.equal(f.reader.trainedRuns(f.capture).length,0);assert.throws(()=>f.reader.validatedTraining(run.id),/SHA256/);
  assert.ok(f.hashes>=2);
});
test('replacement inode, truncation, missing file and changed expected hash invalidate PLY proof',t=>{
  const f=fixture(t),run=training(f);f.reader.validatedTraining(run.id);
  fs.writeFileSync(run.file+'.new',gaussianPly({value:2}));fs.renameSync(run.file+'.new',run.file);
  assert.throws(()=>f.reader.validatedTraining(run.id),/SHA256/);
  fs.writeFileSync(run.file,run.bytes);f.reader.validatedTraining(run.id);
  run.report.artifacts[0].sha256='0'.repeat(64);save(run.reportPath,run.report);
  assert.throws(()=>f.reader.validatedTraining(run.id),/SHA256/);
  run.report.artifacts[0].sha256=sha(run.bytes);save(run.reportPath,run.report);f.reader.validatedTraining(run.id);
  fs.truncateSync(run.file,run.bytes.length-1);assert.throws(()=>f.reader.validatedTraining(run.id),/length/);
  fs.unlinkSync(run.file);assert.equal(f.reader.trainedRuns(f.capture).length,0);
});
test('saved validation boolean cannot bless garbage or reject independently verified bytes',t=>{
  const f=fixture(t),run=training(f);run.report.bodyValidationMatchesTrainer=false;save(run.reportPath,run.report);
  assert.equal(f.reader.trainedRuns(f.capture).length,1);
  run.report.bodyValidationMatchesTrainer=true;const garbage=Buffer.from('not a Gaussian artifact');fs.writeFileSync(run.file,garbage);
  Object.assign(run.report.artifacts[0],{sha256:sha(garbage),bytes:garbage.length});save(run.reportPath,run.report);
  assert.equal(f.reader.trainedRuns(f.capture).length,0);assert.throws(()=>f.reader.validatedTraining(run.id),/PLY/);
});
test('digest-matched nonfinite vertices, zero quaternions and trainer-count mismatch still refuse',t=>{
  const f=fixture(t),run=training(f);
  for(const bytes of [gaussianPly({value:NaN}),gaussianPly({value:Infinity}),Buffer.concat([run.bytes,Buffer.alloc(4)])]){
    fs.writeFileSync(run.file,bytes);Object.assign(run.report.artifacts[0],{sha256:sha(bytes),bytes:bytes.length});save(run.reportPath,run.report);
    assert.throws(()=>f.reader.validatedTraining(run.id),/nonfinite|length/);
  }
  const zero=Buffer.from(run.bytes);zero.fill(0,zero.indexOf('end_header\n')+11);
  fs.writeFileSync(run.file,zero);Object.assign(run.report.artifacts[0],{sha256:sha(zero),bytes:zero.length});save(run.reportPath,run.report);
  assert.throws(()=>f.reader.validatedTraining(run.id),/quaternion/);
  fs.writeFileSync(run.file,run.bytes);Object.assign(run.report.artifacts[0],{sha256:sha(run.bytes),bytes:run.bytes.length});run.report.finalGaussians=999;save(run.reportPath,run.report);
  assert.throws(()=>f.reader.validatedTraining(run.id),/count/);
});
test('capture signature is rechecked even when trained PLY is cached',t=>{
  const f=fixture(t),run=training(f);f.reader.validatedTraining(run.id);
  const before=fs.statSync(f.capture.path);fs.writeFileSync(f.capture.path,Buffer.alloc(before.size,7));fs.utimesSync(f.capture.path,before.atime,before.mtime);
  assert.equal(f.reader.trainedRuns(f.capture).length,0);assert.throws(()=>f.reader.validatedTraining(run.id),/capture/);assert.equal(f.hashes,1);
});
test('saved depth runs use the real exported validator and cache only unchanged artifacts',t=>{
  const f=fixture(t),study=depth(f);
  fs.utimesSync(study.npy,1700000000,1700000000);const before=fs.statSync(study.npy,{bigint:true});
  for(let i=0;i<3;i++)assert.equal(f.reader.previousDepthStudies(f.capture)[0].state,'done');
  assert.equal(f.validations,1);
  const stat=fs.statSync(study.npy),bytes=fs.readFileSync(study.npy);bytes.writeFloatLE(50,bytes.length-4);
  fs.writeFileSync(study.npy,bytes);fs.utimesSync(study.npy,stat.atime,stat.mtime);
  assert.equal(fs.statSync(study.npy,{bigint:true}).mtimeNs,before.mtimeNs);
  const failed=f.reader.readDepthStudy(study.id,f.capture);
  assert.equal(failed.state,'failed');assert.match(failed.error,/affine disagrees/);assert.equal(failed.report,undefined);assert.equal(failed.comparison,undefined);assert.equal(f.validations,2);
  assert.equal(JSON.parse(fs.readFileSync(study.resultPath)).state,'done','history validation must not rewrite the stored evidence');
});
test('missing preview, invalid source RGB and extra source frame revoke saved depth success',t=>{
  const f=fixture(t),study=depth(f);f.reader.readDepthStudy(study.id,f.capture);
  const preview=path.join(study.prediction,'preview.png'),good=fs.readFileSync(preview);fs.unlinkSync(preview);
  assert.equal(f.reader.readDepthStudy(study.id,f.capture).state,'failed');fs.writeFileSync(preview,good);
  fs.writeFileSync(path.join(study.images,'0001.png'),Buffer.from('corrupt input'));
  assert.match(f.reader.readDepthStudy(study.id,f.capture).error,/different input/);
  fs.writeFileSync(path.join(study.images,'0001.png'),good);fs.writeFileSync(path.join(study.images,'0002.png'),good);
  assert.match(f.reader.readDepthStudy(study.id,f.capture).error,/do not match/);
});
test('edited prediction report, saved model or embedded report cannot reuse cached depth verdict',t=>{
  const f=fixture(t),study=depth(f);f.reader.readDepthStudy(study.id,f.capture);
  study.report.frames[0].validFraction=1;save(study.reportPath,study.report);
  assert.match(f.reader.readDepthStudy(study.id,f.capture).error,/differs/);
  study.record.report=study.report;save(study.resultPath,study.record);
  assert.match(f.reader.readDepthStudy(study.id,f.capture).error,/validity/);
  study.report.frames[0].validFraction=.75;save(study.reportPath,study.report);save(study.resultPath,study.record);
  assert.equal(f.reader.readDepthStudy(study.id,f.capture).state,'done');
  study.record.model='wrong-model';save(study.resultPath,study.record);
  assert.match(f.reader.readDepthStudy(study.id,f.capture).error,/pinned/);
});
test('restarted unfinished depth runs are interrupted, and changed captures do not inherit history',t=>{
  const f=fixture(t),study=depth(f);study.record.state='processing';save(study.resultPath,study.record);
  assert.equal(f.reader.readDepthStudy(study.id,f.capture).state,'interrupted');
  fs.appendFileSync(f.capture.path,'changed');assert.deepEqual(f.reader.previousDepthStudies(f.capture),[]);
});
test('artifact hash cache is bounded and detects mutation during validation',t=>{
  const f=fixture(t),run=training(f);let hashes=0;
  const verify=createArtifactVerifier({limit:1,onHash:()=>hashes++});
  const other=path.join(f.root,'other.ply');fs.writeFileSync(other,run.bytes);
  verify(run.file,run.report.artifacts[0]);verify(other,run.report.artifacts[0]);verify(run.file,run.report.artifacts[0]);assert.equal(hashes,3);
  const mutating=createArtifactVerifier({onHash:file=>fs.writeFileSync(file,gaussianPly({value:2}))});
  assert.throws(()=>mutating(run.file,run.report.artifacts[0]),/changed during validation/);
});
test('training history recorded before a reboot (legacy dev-prefixed signature) still validates',t=>{
  const f=fixture(t),s=fs.statSync(f.capture.path,{bigint:true});
  f.source.fileSignature=[s.dev+7n,s.ino,s.mode,s.size,s.mtimeNs,s.ctimeNs].join(':');
  const run=training(f);
  assert.equal(f.reader.validatedTraining(run.id).splat.path,'train/scene.ply');assert.equal(f.reader.trainedRuns(f.capture).length,1);
  fs.appendFileSync(f.capture.path,'x');assert.throws(()=>f.reader.validatedTraining(run.id),/capture/);
});
