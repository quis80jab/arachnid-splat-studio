import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {EventEmitter} from 'node:events';
import {Transform} from 'node:stream';
import {pipeline} from 'node:stream/promises';
import {createImportProgress,formatImportProgress,createImportJobStore,importCloudCapture,mountImportProgress} from './import-progress.js';
const id='11111111-1111-4111-8111-111111111111';
test('moving byte rate/ETA, stall decay and unknown denominators never imply indexing completion',()=>{
 let time=0;const p=createImportProgress({now:()=>time});p.phase('uploading');p.transfer(0,1000);
 time=1000;let state=p.transfer(100,1000);assert.equal(state.rateBytesPerSecond,100);assert.equal(state.etaSeconds,9);assert.equal(state.fraction,.1);
 time=2000;state=p.transfer(400,1000);assert.equal(state.rateBytesPerSecond,200);assert.equal(state.etaSeconds,3);
 time=3000;state=p.snapshot();assert.equal(state.rateBytesPerSecond,400/3);assert.equal(state.etaSeconds,4.5);
 time=11000;assert.equal(p.snapshot().etaSeconds,null);assert.equal(p.snapshot().rateBytesPerSecond,null);
 p.transfer(500,null);assert.equal(p.snapshot().fraction,null);assert.match(formatImportProgress(p.snapshot()),/500 B received.*ETA unavailable/);
 p.transfer(1000,1000);state=p.phase('indexing');assert.equal(state.fraction,null);assert.equal(state.etaSeconds,null);assert.equal(state.terminal,false);assert.equal(state.receivedBytes,1000);
 assert.equal(p.finish().phase,'done');assert.equal(p.phase('uploading').phase,'done');
});
test('invalid/stale totals, regressions, zero elapsed and cancelling cannot invent an ETA',()=>{
 let time=0;const p=createImportProgress({now:()=>time});p.phase('downloading');p.transfer(10,10);assert.equal(p.snapshot().etaSeconds,null);
 p.transfer(11,10);assert.equal(p.snapshot().totalBytes,null);p.transfer(4,100);assert.equal(p.snapshot().receivedBytes,11);
 p.transfer(12,Infinity);assert.equal(p.snapshot().totalBytes,null);p.phase('cancelling');time=1000;p.phase('downloading');p.transfer(100,100);
 assert.equal(p.snapshot().phase,'cancelling');assert.equal(p.snapshot().terminal,false);assert.equal(p.finish('cancelled').fraction,null);
});
test('job cancellation is pending until work settles; a completed publication is not relabelled cancelled',async()=>{
 const store=createImportJobStore({idFactory:()=>id});let release,context;
 const start=store.start('a.bag',c=>{context=c;return new Promise(r=>{release=r})});await Promise.resolve();
 assert.equal(store.cancel(id).state,'cancelling');assert.equal(context.signal.aborted,true);assert.equal(store.get(id).terminal,false);
 release({id:'published'});await start.task;assert.equal(store.get(id).state,'done');assert.equal(store.get(id).item.id,'published');
 const other=createImportJobStore({idFactory:()=>id});const failed=other.start('a.bag',async({signal})=>{await Promise.resolve();signal.throwIfAborted()});other.cancel(id);await failed.task;assert.equal(other.get(id).state,'cancelled');
});
test('job limits, status loss and failure reason',async()=>{
 let n=0;const store=createImportJobStore({idFactory:()=>String(++n),maxActive:1,maxJobs:1});let finish;
 const a=store.start('a',()=>new Promise(r=>{finish=r}));await Promise.resolve();assert.throws(()=>store.start('b',()=>{}),/Wait/);finish({id:'a'});await a.task;
 const b=store.start('b',async()=>{throw Error('truncated')});await b.task;assert.throws(()=>store.get('1'),/restarted/);assert.equal(store.get('2').error,'truncated');
});
test('cloud polling sends async spec, reports real phases and completes only with item',async()=>{
 const seen=[],calls=[];const replies=[{id,state:'processing',phase:'downloading',receivedBytes:5,totalBytes:10},{id,state:'processing',phase:'indexing',etaSeconds:null},{id,state:'done',phase:'done',item:{id:'imported'}}];
 const item=await importCloudCapture({provider:'s3',id:'source'},{onProgress:p=>seen.push(p),wait:async()=>{},fetchImpl:async(url,opts)=>{calls.push([url,opts]);return {ok:true,json:async()=>replies.shift()}}});
 assert.equal(JSON.parse(calls[0][1].body).async,true);assert.equal(item.id,'imported');assert.deepEqual(seen.map(p=>p.phase),['preparing','downloading','indexing','done']);
});
test('abort during cloud creation waits for identity and acknowledged cancellation',async()=>{
 const controller=new AbortController(),seen=[],calls=[];let send;
 const pending=importCloudCapture({provider:'s3',id:'source'},{signal:controller.signal,onProgress:p=>seen.push(p),wait:async()=>{},fetchImpl:async(url,opts)=>{
  calls.push([url,opts]);if(calls.length===1)return new Promise(r=>{send=r});return {ok:true,json:async()=>({id,state:calls.length===2?'cancelling':'cancelled',phase:calls.length===2?'cancelling':'cancelled'})};
 }});
 controller.abort();send({ok:true,json:async()=>({id,state:'processing',phase:'downloading'})});await assert.rejects(pending,{name:'AbortError'});
 assert.equal(calls[1][0],`/api/source-import/${id}/cancel`);assert.notEqual(calls[1][1].signal,controller.signal);assert.equal(calls[1][1].signal.aborted,false);assert.equal(seen.at(-1).state,'cancelled');
});
test('poll transport failure never claims remote cancelled or complete',async()=>{
 const seen=[];let n=0;await assert.rejects(importCloudCapture({},{wait:async()=>{},onProgress:p=>seen.push(p),fetchImpl:async()=>{if(n++)throw Error('offline');return {ok:true,json:async()=>({id,state:'processing',phase:'downloading'})}}}),/offline/);
 assert.match(seen.at(-1).error,/may still be active/);assert.equal(seen.at(-1).phase,'failed');
});
// Execute ONLY the owned import helper, never the live server module or secret loader.
function importFixture(t,{source,index=async()=>{}}={}){
 const WORK=fs.mkdtempSync(path.join(os.tmpdir(),'glass-import-progress-'));t.after(()=>fs.rmSync(WORK,{recursive:true,force:true}));const published=[];
 const code=fs.readFileSync(new URL('./server.mjs',import.meta.url),'utf8');const body=code.slice(code.indexOf('async function receiveCloudImport('),code.indexOf('// END IMPORT PROGRESS'));
 const receive=new Function('fs','path','WORK','createSourceRegistry','withDriveAccess','sourceEnv','upstreamFetch','Transform','pipeline','describeRecording','catalogImported','return '+body)(fs,path,WORK,()=>({content:async()=>source(),driveStatus:()=>({ready:true})}),x=>x,{},()=>assert.fail('no network'),Transform,pipeline,index,async(provenance,name)=>{published.push(provenance);return {id:'catalog',name,bytes:fs.statSync(path.join(WORK,provenance.relativePath)).size}});
 return {WORK,published,receive};
}
test('actual local-file streaming reports exact bytes, indexes separately, and leaves source unchanged',async t=>{
 let sourcePath;const states=[];const f=importFixture(t,{source:()=>({kind:'file',path:sourcePath,size:11}),index:async file=>{assert.equal(fs.readFileSync(file,'utf8'),'hello world');assert.equal(states.at(-1).phase,'indexing');assert.equal(states.at(-1).etaSeconds,null)}});
 sourcePath=path.join(f.WORK,'original.mcap');fs.writeFileSync(sourcePath,'hello world');const controller=new AbortController();
 const result=await f.receive({provider:'local',id:'source',name:'capture.mcap'},{id,signal:controller.signal,progress:createImportProgress({onChange:p=>states.push(p)})});
 assert.equal(result.bytes,11);assert.ok(states.some(s=>s.receivedBytes===11&&s.totalBytes===11));assert.equal(fs.readFileSync(sourcePath,'utf8'),'hello world');assert.equal(f.published.length,1);
});
test('actual response stream with no length has unknown total; mismatch refuses and cleans only new import',async t=>{
 let response;const f=importFixture(t,{source:()=>({kind:'response',response})});const states=[];
 response=new Response(new TextEncoder().encode('abc'));await f.receive({provider:'s3',id:'capture',name:'a.bag'},{id,signal:new AbortController().signal,progress:createImportProgress({onChange:p=>states.push(p)})});
 assert.ok(states.some(s=>s.receivedBytes===3&&s.totalBytes===null));
 response=new Response('abc',{headers:{'content-length':'4'}});await assert.rejects(f.receive({provider:'s3',id:'capture',name:'b.bag'},{id:'22222222-2222-4222-8222-222222222222',signal:new AbortController().signal,progress:createImportProgress()}),/incomplete/);
 assert.equal(f.published.length,1);assert.equal(fs.existsSync(path.join(f.WORK,'inputs',id,'a.bag')),true);
});
test('cancel while indexing finishes no catalog publication and removes newly received recording',async t=>{
 const controller=new AbortController();let sourcePath;const f=importFixture(t,{source:()=>({kind:'file',path:sourcePath,size:3}),index:async()=>{controller.abort();}});
 sourcePath=path.join(f.WORK,'original');fs.writeFileSync(sourcePath,'abc');await assert.rejects(f.receive({provider:'local',id:'capture',name:'a.mcap'},{id,signal:controller.signal,progress:createImportProgress()}),{name:'AbortError'});
 assert.equal(f.published.length,0);assert.equal(fs.readFileSync(sourcePath,'utf8'),'abc');assert.equal(fs.existsSync(path.join(f.WORK,'inputs',id)),false);
});

test('GCS owned child has no shell, unknown total, cancellation waits for exit and keeps originals',async t=>{
 const f=importFixture(t),controller=new AbortController(),states=[],kills=[];let child,output;
 const pending=f.receive({provider:'gcs',id:'gs://bucket/a.bag',name:'a.bag'},
  {id,signal:controller.signal,progress:createImportProgress({onChange:p=>states.push(p)}),spawnGcs:(cmd,args,options)=>{
   assert.equal(cmd,'gcloud');assert.deepEqual(args.slice(0,3),['storage','cp','gs://bucket/a.bag']);assert.equal(options.shell,false);
   output=args[3];fs.writeFileSync(output,'received');child=new EventEmitter();child.kill=s=>{kills.push(s);return true};return child;
  }});
 let settled=false;pending.catch(()=>{settled=true});controller.abort();await Promise.resolve();assert.equal(settled,false);assert.equal(fs.existsSync(output),true);
 assert.deepEqual(kills,['SIGTERM']);child.emit('exit',null);await assert.rejects(pending,{name:'AbortError'});
 assert.equal(f.published.length,0);assert.equal(fs.existsSync(output),false);assert.ok(states.every(p=>p.totalBytes===null));
});
test('GCS success reports measured destination bytes and failure is not published',async t=>{
 for(const code of [0,1]){
  const f=importFixture(t),states=[];
  const pending=f.receive({provider:'gcs',id:'gs://bucket/a.bag',name:'a.bag'},
   {id,signal:new AbortController().signal,progress:createImportProgress({onChange:p=>states.push(p)}),spawnGcs:(_cmd,args)=>{
    fs.writeFileSync(args[3],'abc');const child=new EventEmitter();child.kill=()=>assert.fail('no kill');queueMicrotask(()=>child.emit('exit',code));return child;
   }});
  if(code)await assert.rejects(pending,/GCS download failed/);else assert.equal((await pending).bytes,3);
  assert.equal(f.published.length,code?0:1);assert.ok(states.some(p=>p.receivedBytes===3&&p.totalBytes===null));
 }
});
test('mounted hook updates actual fraction, indeterminate phases, text-safe failure and cancel lifecycle',()=>{
 const element=()=>({attrs:{},dataset:{},children:[],setAttribute(k,v){this.attrs[k]=v},removeAttribute(k){delete this.attrs[k];if(k==='value')delete this.value},append(...v){this.children.push(...v)},addEventListener(k,f){this[k]=f},remove(){this.removed=true}});
 const host=element();host.ownerDocument={createElement:element};let cancelled=0;
 const panel=mountImportProgress(host,{onCancel:()=>cancelled++}),[root]=host.children,[bar,status,cancel]=root.children;
 panel.update({phase:'uploading',receivedBytes:50,totalBytes:100,fraction:.5,etaSeconds:1});assert.equal(bar.value,.5);assert.match(status.textContent,/50 B \/ 100 B/);
 cancel.click();assert.equal(cancelled,1);panel.update({phase:'indexing',fraction:null});assert.equal(bar.value,undefined);assert.match(status.textContent,/Indexing.*ETA unavailable/);
 panel.update({phase:'cancelling',fraction:null});assert.equal(cancel.disabled,true);
 panel.update({phase:'failed',terminal:true,error:'<b>refused</b>',fraction:null});assert.match(status.textContent,/<b>refused<\/b>/);assert.equal(bar.hidden,true);assert.equal(cancel.hidden,true);
 panel.destroy();assert.equal(root.removed,true);
});
