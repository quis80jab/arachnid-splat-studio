import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createPreparationService} from './reconstruction-prepare.mjs';
const read=file=>JSON.parse(fs.readFileSync(file));
function fixture(t,overrides={}){
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'prepare-job-'));t.after(()=>fs.rmSync(root,{recursive:true,force:true}));
  const capture={id:'capture',name:'camera.bag',kind:'bag',path:path.join(root,'camera.bag')};fs.writeFileSync(capture.path,'ORIGINAL CAPTURE');
  const calls=[];
  const options={workRoot:root,getCapture:id=>{assert.equal(id,capture.id);return capture},
    recover:async args=>{calls.push(args);fs.mkdirSync(args.dir,{recursive:true});const out=path.join(args.dir,'recovered-poses.mcap');fs.writeFileSync(out,'derived poses');return {out,gate:{pass:true,registered:32}}},
    prepare:async args=>{calls.push(args);const dataset=path.join(args.outDir,'dataset');fs.mkdirSync(dataset,{recursive:true});fs.writeFileSync(path.join(dataset,'source.json'),JSON.stringify(args.source));return {dataset}},
    inspect:async()=>({frames:32,trainFrames:28,heldoutFrames:4,points:100,scaleSource:'none'}),...overrides};
  const service=createPreparationService(options);
  const submit=()=>service.submit({id:'capture',topic:'/color',maxFrames:32});
  const done=async job=>{await service.tasks.get(job.id);return service.get(job.id)};
  return {root,capture,calls,options,service,submit,done};
}
test('prepare runs recovery, installs a dataset and publishes selectable id without training',async t=>{
  const f=fixture(t),job=await f.done(f.submit());
  assert.equal(job.state,'completed');assert.equal(job.result.datasetId,'prepared:'+job.id);assert.equal(job.result.dataset.frames,32);
  const source=read(path.join(f.root,'reconstruction',job.id,'dataset/source.json'));
  assert.equal(source.format,'bag');assert.equal(source.clockSource,'rosbag.recordTime');assert.match(source.publishTimeSource,/original publish time not recorded/);
  assert.equal(f.calls[0].kind,'bag');assert.equal(f.calls[1].mode,'rgb-baseline');assert.ok(f.calls[0].signal);
  assert.equal(fs.existsSync(path.join(f.root,'reconstruction',job.id,'.train.done')),false);
  assert.equal(fs.readFileSync(f.capture.path,'utf8'),'ORIGINAL CAPTURE');assert.equal(f.service.tasks.size,0);
  assert.equal(createPreparationService(f.options).get(job.id).state,'completed');
});
test('failed gate stays failed, creates no dataset, and keeps previous output',async t=>{
  const f=fixture(t,{recover:async()=>({gate:{pass:false}})});
  const previous=path.join(f.root,'reconstruction/previous');fs.mkdirSync(previous,{recursive:true});fs.writeFileSync(path.join(previous,'good.ply'),'GOOD');
  const job=await f.done(f.submit());assert.equal(job.state,'failed');assert.match(job.error,/gate/);
  assert.equal(fs.existsSync(path.join(f.root,'reconstruction',job.id)),false);assert.equal(fs.readFileSync(path.join(previous,'good.ply'),'utf8'),'GOOD');
});
test('capture changes after extraction prevent dataset installation',async t=>{
  const f=fixture(t);f.options.recover=async args=>{fs.appendFileSync(f.capture.path,'CHANGED');return {out:path.join(args.dir,'poses.mcap'),gate:{pass:true}}};
  const service=createPreparationService(f.options),job=service.submit({id:'capture',topic:'/color'});await service.tasks.get(job.id);
  assert.equal(service.get(job.id).state,'failed');assert.match(service.get(job.id).error,/Capture changed/);assert.equal(fs.existsSync(path.join(f.root,'reconstruction',job.id)),false);
});
test('capture changes during final inspection remove only this new dataset',async t=>{
  const f=fixture(t);f.options.inspect=async()=>{fs.appendFileSync(f.capture.path,'changed');return {frames:32}};
  const service=createPreparationService(f.options),job=service.submit({id:'capture',topic:'/color'});await service.tasks.get(job.id);
  assert.equal(service.get(job.id).state,'failed');assert.equal(fs.existsSync(path.join(f.root,'reconstruction',job.id)),false);
});
test('cancellation reaches the running recovery and prevents publication',async t=>{
  let started;const ready=new Promise(r=>{started=r});
  const f=fixture(t,{recover:args=>new Promise((resolve,reject)=>{started();args.signal.addEventListener('abort',()=>reject(args.signal.reason),{once:true})})});
  const job=f.submit();await ready;assert.throws(()=>f.submit(),/current preparation/);f.service.cancel(job.id);
  const result=await f.done(job);assert.equal(result.state,'cancelled');assert.equal(result.result,undefined);assert.equal(f.service.controllers.size,0);assert.throws(()=>f.service.cancel(job.id),/not running/);
});
test('persisted running job becomes interrupted and does not block a fresh attempt',async t=>{
  const f=fixture(t),id='12345678-1234-1234-1234-123456789abc';
  fs.writeFileSync(path.join(f.root,'preparation-jobs',id+'.json'),JSON.stringify({id,captureId:'capture',state:'preparing',started:'2026-01-01'}));
  const service=createPreparationService(f.options);assert.equal(service.get(id).state,'interrupted');assert.equal(service.busy,false);assert.equal(read(path.join(f.root,'preparation-jobs',id+'.json')).state,'interrupted');
});
test('reuse current matching recovery; a changed sample budget requests a new one',async t=>{
  const f=fixture(t);const first=await f.done(f.submit()),recovery=read(path.join(f.root,'recovery',first.id,'result.json'));
  const service=createPreparationService({...f.options,getRecovery:()=>recovery});
  const job=service.submit({id:'capture',topic:'/color',maxFrames:32});await service.tasks.get(job.id);assert.equal(service.get(job.id).result.recoveryId,first.id);
  assert.equal(f.calls.filter(c=>c.file).length,1);
  const another=service.submit({id:'capture',topic:'/color',maxFrames:16});await service.tasks.get(another.id);assert.equal(service.get(another.id).state,'completed');assert.equal(f.calls.filter(c=>c.file).length,2);
});
test('invalid inputs and server shutdown refuse before starting recovery',t=>{
  const f=fixture(t);
  for(const spec of [{id:'capture'}, {id:'capture',topic:'/color',maxFrames:7},{id:'capture',topic:'/color',maxFrames:401},{id:'capture',topic:'/color',maxFrames:7.5},{id:'capture',topic:'/color',maxFrames:'32'},{id:'capture',topic:'/color',command:'sh'}])assert.throws(()=>f.service.submit(spec));
  f.capture.kind='video';assert.throws(()=>f.submit(),/MCAP or rosbag/);f.capture.kind='bag';
  f.service.stopAccepting();assert.throws(()=>f.submit(),/shutting down/);assert.equal(f.calls.length,0);
});
