import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {Readable} from 'node:stream';
import {pathToFileURL} from 'node:url';
import {APP} from './weave.mjs';
import {createSegmentationModels,uploadModelName,modelCard} from './segmentation-models.mjs';
const registry=await import(pathToFileURL(path.join(APP,'lib/models.mjs')));
const valid={ok:true,supported:true,task:'segment',framework:'ultralytics',classes:['crack'],imgsz:640};
test('legacy SegFormer refusals become recheckable; only the new runtime can make them selectable',()=>{
 const entry={id:'local/segformer.pt',probe:{...valid,framework:'transformers',supported:false,reason:'needs transformers'}};
 assert.equal(modelCard(entry).probe,null);assert.equal(modelCard(entry).selectable,false);
 assert.equal(modelCard({...entry,probe:{...entry.probe,supported:true,runtimeVersion:'segformer-v1'}}).selectable,true);
});
function fixture(t,{probe=async()=>valid,maxBytes=1024,extraEnv={}}={}){
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'model-upload-'));t.after(()=>fs.rmSync(root,{recursive:true,force:true}));
  const env={SPLAT_STUDIO_MODELS_LOCAL:path.join(root,'models'),SPLAT_STUDIO_MODELS_ROOT:path.join(root,'drive'),...extraEnv};
  const service=createSegmentationModels({siteDir:path.join(root,'site'),env,api:{...registry,probeModel:probe},maxBytes});
  const upload=(bytes,name='weights.pt')=>service.upload(Readable.from([Buffer.from(bytes)]),{name,contentLength:Buffer.byteLength(bytes)});
  return {root,env,service,upload};
}
test('stream upload is probed at its real extension, registered, hashed and selectable',async t=>{
  let seen;const f=fixture(t,{probe:async file=>{seen=file;assert.equal(path.extname(file),'.pt');assert.equal(fs.readFileSync(file,'utf8'),'WEIGHTS');return valid}});
  const result=await f.upload('WEIGHTS');assert.equal(result.model.selectable,true);assert.equal(result.model.id,'local/weights.pt');assert.equal(result.model.sha256.length,64);
  assert.equal(f.service.list().models[0].id,result.model.id);assert.equal(fs.existsSync(seen),false);assert.equal(fs.readFileSync(path.join(f.env.SPLAT_STUDIO_MODELS_LOCAL,'weights.pt'),'utf8'),'WEIGHTS');
});
test('duplicate upload deduplicates; same-name different bytes never overwrite',async t=>{
  const f=fixture(t),first=await f.upload('FIRST'),duplicate=await f.upload('FIRST'),second=await f.upload('SECOND');
  assert.equal(duplicate.duplicate,true);assert.equal(duplicate.model.id,first.model.id);assert.notEqual(second.model.id,first.model.id);
  assert.equal(fs.readFileSync(path.join(f.env.SPLAT_STUDIO_MODELS_LOCAL,'weights.pt'),'utf8'),'FIRST');assert.equal(f.service.list().models.length,2);
});
test('invalid checkpoint removes staging and does not enter registry',async t=>{
  const f=fixture(t,{probe:async()=>({ok:false,supported:false,reason:'not a checkpoint'})});
  await assert.rejects(f.upload('BAD'),/not a checkpoint/);assert.equal(f.service.list().models.length,0);assert.deepEqual(fs.readdirSync(path.join(f.env.SPLAT_STUDIO_MODELS_LOCAL,'.incoming')),[]);
});
test('valid unsupported model stays visible and unselectable with actual reason',async t=>{
  const f=fixture(t,{probe:async()=>({ok:true,supported:false,framework:'onnx',reason:'ONNX runner unavailable'})});
  const r=await f.upload('GRAPH','weights.onnx');assert.equal(r.model.selectable,false);assert.match(r.model.probe.reason,/ONNX/);assert.equal(f.service.list().models.length,1);
});
test('Glass SegFormer support persists without enabling it in the legacy YOLO-only app',async t=>{
 const f=fixture(t,{probe:async()=>({...valid,framework:'transformers',runtimeVersion:'segformer-v1'})});const result=await f.upload('weights','segformer.pt');
 assert.equal(result.model.selectable,true);assert.equal(f.service.resolve(result.model.id).selectable,true);
 assert.equal(registry.listModels({siteDir:path.join(f.root,'site'),env:f.env})[0].probe.supported,false);
 const restarted=createSegmentationModels({siteDir:path.join(f.root,'site'),env:f.env});assert.equal(restarted.resolve(result.model.id).selectable,true);
});
test('empty, oversized, interrupted, incomplete and path-shaped uploads refuse',async t=>{
  const f=fixture(t,{maxBytes:4});
  for(const name of ['../a.pt','a/b.pt','a\\b.pt','.hidden.pt','x.py',''])assert.throws(()=>uploadModelName(name));
  await assert.rejects(f.upload(''),/non-empty/);await assert.rejects(f.upload('TOO LARGE'),/at most/);
  await assert.rejects(f.service.upload(Readable.from(['12345']),{name:'a.pt'}),/size limit/);
  await assert.rejects(f.service.upload(Readable.from(['12']),{name:'a.pt',contentLength:4}),/incomplete/);
  const source=Readable.from((async function*(){yield '12';throw Error('disconnected')})());await assert.rejects(f.service.upload(source,{name:'a.pt'}),/disconnected/);
  assert.equal(f.service.list().models.length,0);
});
test('concurrent probes/uploads refuse and lock releases after failure',async t=>{
  let release,started;const ready=new Promise(r=>{started=r});
  const f=fixture(t,{probe:()=>{started();return new Promise(r=>{release=r})}}),pending=f.upload('FIRST');await ready;
  await assert.rejects(f.upload('OTHER'),/being uploaded/);await assert.rejects(f.service.probe('local/weights.pt'),/being uploaded/);
  release(valid);await pending;assert.equal(f.service.list().models.length,1);
});
test('model-node file resolution admits stored ONNX without claiming segmentation support',async t=>{
 const f=fixture(t,{probe:async()=>({ok:true,supported:false,framework:'onnx',reason:'Task must be configured'})});
 const {model}=await f.upload('ONNX-GRAPH','custom.onnx');
 assert.equal(f.service.resolveFile(model.id).id,model.id);
 assert.throws(()=>f.service.resolve(model.id),/configured/);
 assert.throws(()=>f.service.resolveFile('../custom.onnx'),/registry/);
});

test('pth SegFormer upload retains container, registry identity, safe probe and original bytes',async t=>{
 const f=fixture(t,{probe:async(file,{env})=>{assert.equal(path.extname(file),'.pth');assert.match(env.SPLAT_STUDIO_MODEL_PROBE_TOOL,/model_node_runtime.py$/);return {...valid,framework:'transformers',runtimeVersion:'segformer-v1',probePolicy:'glass-safe-checkpoint-v1'}}});
 const result=await f.upload('PTH-SAFE-STATE','segformer.pth');assert.equal(result.model.id,'local/segformer.pth');assert.equal(result.model.selectable,true);
 assert.equal(fs.readFileSync(f.service.resolveFile(result.model.id).path,'utf8'),'PTH-SAFE-STATE');assert.ok(f.service.list().acceptedExtensions.includes('.pth'));
 assert.equal(registry.MODEL_EXT.includes('.pth'),false); // external registry is unchanged
 const restarted=createSegmentationModels({siteDir:path.join(f.root,'site'),env:f.env});assert.equal(restarted.resolve(result.model.id).selectable,true);
});
test('recognized YOLO pth gets byte-identical pt registry copy only after safe probe; duplicates preserve originals',async t=>{
 const f=fixture(t,{probe:async()=>({...valid,probePolicy:'glass-safe-checkpoint-v1'})});const first=await f.upload('YOLO-BYTES','yolo.pth');
 assert.equal(first.normalizedFrom,'yolo.pth');assert.equal(first.model.id,'local/yolo.pt');assert.equal(first.model.selectable,true);
 assert.equal(fs.readFileSync(f.service.resolveFile(first.model.id).path,'utf8'),'YOLO-BYTES');
 assert.equal((await f.upload('YOLO-BYTES','yolo.pth')).duplicate,true);const second=await f.upload('OTHER-YOLO','yolo.pth');assert.notEqual(first.model.id,second.model.id);
 const provenance=JSON.parse(fs.readFileSync(f.service.resolveFile(first.model.id).path+'.model.json'));assert.equal(provenance.sourceId,'browser-upload:yolo.pth');
});
test('pth unsupported tensor shape remains a refusal, no arbitrary architecture or installed file',async t=>{
 const f=fixture(t,{probe:async()=>({ok:false,supported:false,reason:'Unknown tensor layout: explicit architecture adapter required'})});await assert.rejects(f.upload('TENSORS','unknown.pth'),/tensor layout/);assert.equal(f.service.list().models.length,0);
});
test('pth bridge enumerates only model roots, ignores symlinks and rechecks legacy probes',async t=>{
 const f=fixture(t);fs.mkdirSync(f.env.SPLAT_STUDIO_MODELS_LOCAL,{recursive:true});fs.writeFileSync(path.join(f.env.SPLAT_STUDIO_MODELS_LOCAL,'old.pth'),'weights');fs.symlinkSync(path.join(f.env.SPLAT_STUDIO_MODELS_LOCAL,'old.pth'),path.join(f.env.SPLAT_STUDIO_MODELS_LOCAL,'link.pth'));
 const rows=f.service.list().models;assert.equal(rows.length,1);assert.equal(rows[0].name,'old.pth');assert.equal(rows[0].selectable,false);
 assert.equal(modelCard({...rows[0],probe:valid}).probe,null);
});
test('RF-DETR containers are re-probed by the RF-DETR interpreter, stay out of the YOLO/SegFormer picker, and never promise the legacy app',async t=>{
 const handoff={ok:false,supported:false,framework:'rfdetr',task:'segment',architecture:'RFDETRSeg2XLarge',version:'1.10.1',classes:['bolt'],requiresInterpreter:'rfdetr',reason:'the rfdetr package is not installed in this interpreter',probePolicy:'glass-safe-checkpoint-v1'};
 const full={...handoff,ok:true,supported:true,requiresInterpreter:undefined,reason:null,imgsz:512};
 const python=path.join(os.tmpdir(),'rfdetr-python-fixture-'+process.pid);fs.writeFileSync(python,'#!/bin/sh\n');t.after(()=>fs.rmSync(python,{force:true}));
 const calls=[];
 const f=fixture(t,{extraEnv:{SPLAT_STUDIO_RFDETR_PYTHON:python},probe:async(file,options)=>{calls.push(options.python||null);assert.equal(path.extname(file),'.pth');return options.python?full:handoff}});
 const r=await f.upload('RFDETR-PTL','checkpoint_best_total.pth');
 assert.deepEqual(calls,[null,python]);assert.equal(r.model.id,'local/checkpoint_best_total.pth');assert.equal(r.model.selectable,false);
 assert.equal(r.model.probe.framework,'rfdetr');assert.equal(r.model.probe.supported,true);assert.equal(r.model.probe.task,'segment');assert.equal(r.model.probe.version,'1.10.1');assert.match(r.model.probe.reason,/model nodes/);
 assert.equal(f.service.resolveFile(r.model.id).probe.framework,'rfdetr');assert.throws(()=>f.service.resolve(r.model.id),/model nodes/);
 const entry=f.service.resolveFile(r.model.id),cached=registry.cachedProbe(registry.readRegistry(f.env),{path:entry.path,bytes:entry.bytes,mtime:entry.mtime});
 assert.equal(cached.supported,false);assert.match(cached.reason,/Studio Glass/);
 assert.deepEqual(await f.service.probe(r.model.id).then(m=>[m.probe.supported,calls.length]),[true,4]);
 const g=fixture(t,{extraEnv:{SPLAT_STUDIO_RFDETR_PYTHON:path.join(os.tmpdir(),'missing-rfdetr-python-'+process.pid)},probe:async()=>handoff});
 await assert.rejects(g.upload('RFDETR-PTL','other.pth'),/SPLAT_STUDIO_RFDETR_PYTHON/);assert.equal(g.service.list().models.length,0);
});
test('an RF-DETR 1.11 checkpoint is re-probed by the rfdetr 1.11 interpreter, never the 1.10 one',async t=>{
 const handoff={ok:false,supported:false,framework:'rfdetr',task:'segment',architecture:'RFDETRSegMedium',version:'1.11.2',classes:['rust'],requiresInterpreter:'rfdetr',reason:'the rfdetr package is not installed in this interpreter',probePolicy:'glass-safe-checkpoint-v1'};
 const full={...handoff,ok:true,supported:true,requiresInterpreter:undefined,reason:null,imgsz:432};
 const base=path.join(os.tmpdir(),'rfdetr-base-fixture-'+process.pid),eleven=path.join(os.tmpdir(),'rfdetr-111-fixture-'+process.pid);
 for(const f of [base,eleven])fs.writeFileSync(f,'#!/bin/sh\n');t.after(()=>{for(const f of [base,eleven])fs.rmSync(f,{force:true})});
 const calls=[];
 const f=fixture(t,{extraEnv:{SPLAT_STUDIO_RFDETR_PYTHON:base,SPLAT_STUDIO_RFDETR_PYTHON_1_11:eleven},probe:async(file,options)=>{calls.push(options.python||null);return options.python?full:handoff}});
 const r=await f.upload('RFDETR-1.11','RF-DETR-Mixed-7K-October5-Rust.pth');
 assert.deepEqual(calls,[null,eleven]);assert.equal(r.model.probe.version,'1.11.2');assert.equal(r.model.probe.imgsz,432);assert.equal(r.model.probe.supported,true);
 const g=fixture(t,{extraEnv:{SPLAT_STUDIO_RFDETR_PYTHON:base,SPLAT_STUDIO_RFDETR_PYTHON_1_11:eleven+'-missing'},probe:async()=>handoff});
 await assert.rejects(g.upload('RFDETR-1.11','rust.pth'),/rfdetr 1\.11\.2 not found at .*-missing; set SPLAT_STUDIO_RFDETR_PYTHON_1_11/);assert.equal(g.service.list().models.length,0);
});
