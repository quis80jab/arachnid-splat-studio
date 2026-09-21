import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createFrameInference,frameSpec,imageDimensions,frameSourceIdentity} from './segmentation-inference.mjs';
import {createRequire} from 'node:module';
import {APP} from './weave.mjs';
import {PNG} from 'pngjs';
const png=(width=3,height=2)=>PNG.sync.write({width,height,data:Buffer.alloc(width*height*4,255)});
const spec={captureId:'capture',topic:'/color',frameIndex:1,timestampNs:'1700000000033333333',modelId:'local/model.pt',confidence:.25,imgsz:512};
function fixture(t,run){const root=fs.mkdtempSync(path.join(os.tmpdir(),'frame-inference-'));t.after(()=>fs.rmSync(root,{recursive:true,force:true}));const weights=path.join(root,'model.pt'),capture=path.join(root,'capture.mcap');fs.writeFileSync(weights,'model bytes');fs.writeFileSync(capture,'capture bytes');const models={resolve:id=>{if(id!=='local/model.pt')throw Error('Unknown model');return {id,path:weights,name:'model.pt',mtime:fs.statSync(weights).mtime.toISOString(),bytes:11}}};const getCapture=id=>{if(id!=='capture')throw Error('Unknown capture');return {path:capture,kind:'mcap'}};const service=createFrameInference({workRoot:root,models,getCapture,run,resolveFrame:async()=>({timestampNs:spec.timestampNs,timestampSource:'test index'})});return {root,weights,capture,service,models,getCapture}}
function writeResult(args,{width=3}={}){const dir=args[args.indexOf('--out')+1];for(const file of ['overlay.png','mask.png','labels.png'])fs.writeFileSync(path.join(dir,file),png(width));fs.writeFileSync(path.join(dir,'result.json'),JSON.stringify({width:3,height:2,classes:['class 0','class 1','class 2'],framework:'transformers'}))}
async function settled(f){await Promise.all([...f.service.managedGroup.tasks.values()])}
test('frame result retains exact time, model digest and native dimensions; only completed artifacts publish',async t=>{
 let launch;const f=fixture(t,async args=>{launch=args;writeResult(args)}),job=f.service.submit(spec,png());
 assert.throws(()=>f.service.artifact(job.id,'overlay.png'),/no completed/);await settled(f);
 const result=f.service.get(job.id);assert.equal(result.state,'done');assert.equal(result.request.timestampNs,spec.timestampNs);assert.equal(result.model.sha256.length,64);assert.equal(result.input.sha256.length,64);assert.equal(launch[0],'infer');assert.deepEqual(imageDimensions(fs.readFileSync(f.service.artifact(job.id,'overlay.png'))),{width:3,height:2});assert.throws(()=>f.service.artifact(job.id,'../../model.pt'),/Unknown artifact/);
});
test('invalid PNG, overlarge dimensions, unknown model/capture and non-image spec refuse before spawning',t=>{
 const f=fixture(t,async()=>assert.fail('must not spawn'));
 assert.throws(()=>f.service.submit(spec,Buffer.from('not png')),/PNG/);
 const giant=Buffer.from(png());giant.writeUInt32BE(10000000,16);assert.throws(()=>imageDimensions(giant),/megapixel/);
 for(const patch of [{confidence:NaN},{confidence:2},{frameIndex:-1},{timestampNs:'oops'},{imgsz:500},{topic:'x'}])assert.throws(()=>frameSpec({...spec,...patch}));
 assert.throws(()=>f.service.submit({...spec,modelId:'../arbitrary.pt'},png()),/Unknown model/);assert.throws(()=>f.service.submit({...spec,captureId:'other'},png()),/Unknown capture/);
});
test('cancel prevents publishing even when the process leaves output behind; concurrent submit refuses',async t=>{
 let unblock;const f=fixture(t,async args=>{await new Promise(r=>{unblock=r});writeResult(args)});const job=f.service.submit(spec,png());
 assert.throws(()=>f.service.submit(spec,png()),/already processing/);
 while(!unblock)await new Promise(r=>setImmediate(r));f.service.cancel(job.id);unblock();await settled(f);
 assert.equal(f.service.get(job.id).state,'cancelled');assert.throws(()=>f.service.artifact(job.id,'overlay.png'),/no completed/);
});
test('wrong-size output and clean exit without outputs fail instead of publishing',async t=>{
 for(const run of [async()=>{},async args=>writeResult(args,{width:4})]){const f=fixture(t,run),job=f.service.submit(spec,png());await settled(f);assert.equal(f.service.get(job.id).state,'failed');assert.throws(()=>f.service.artifact(job.id,'overlay.png'),/no completed/)}
});
test('changed weights or capture invalidate a run',async t=>{
 for(const which of ['weights','capture']){let f;f=fixture(t,async args=>{writeResult(args);fs.appendFileSync(f[which],'modified')});const job=f.service.submit(spec,png());await settled(f);assert.equal(f.service.get(job.id).state,'failed');assert.match(f.service.get(job.id).error,/changed/)}
});
test('completed runs survive restart; interrupted records become failed; shutdown refuses submission',async t=>{
 const f=fixture(t,async args=>writeResult(args)),job=f.service.submit(spec,png());await settled(f);
 const restored=createFrameInference({workRoot:f.root,models:f.models,getCapture:f.getCapture});assert.equal(restored.get(job.id).state,'done');
 const record=path.join(f.root,'segmentation-runs',job.id,'job.json');fs.writeFileSync(record,JSON.stringify({...job,state:'processing'}));const next=createFrameInference({workRoot:f.root,models:f.models,getCapture:f.getCapture});assert.equal(next.get(job.id).state,'failed');assert.match(next.get(job.id).error,/restarted/);next.stopAccepting();assert.throws(()=>next.submit(spec,png()),/shutting down/);
});
test('capture clock lookup restores u64 precision lost by the browser and refuses unmatched times',async t=>{
 const root=fs.mkdtempSync(path.join(os.tmpdir(),'segmentation-clock-'));t.after(()=>fs.rmSync(root,{recursive:true,force:true}));
 const {McapWriter}=createRequire(path.join(APP,'package.json'))('@mcap/core'),parts=[];let position=0n;
 const writer=new McapWriter({writable:{position:()=>position,write:async b=>{parts.push(Buffer.from(b));position+=BigInt(b.length)}},useStatistics:true,useChunks:true,useChunkIndex:true,useMessageIndex:true,useSummaryOffsets:true});
 await writer.start({profile:'test',library:'test'});const channelId=await writer.registerChannel({topic:'/color',schemaId:0,messageEncoding:'json',metadata:new Map()});const time=1779909273577651739n;
 await writer.addMessage({channelId,logTime:time,publishTime:time,sequence:0,data:Buffer.from('{}')});await writer.end();const file=path.join(root,'source.mcap');fs.writeFileSync(file,Buffer.concat(parts));
 const captured=await frameSourceIdentity({kind:'mcap',path:file},{...spec,timestampNs:String(Number(time))});assert.equal(captured.timestampNs,String(time));
 await assert.rejects(frameSourceIdentity({kind:'mcap',path:file},{...spec,timestampNs:String(time+1000000n)}),/cannot be resolved/);
});
