import test from 'node:test';
import assert from 'node:assert/strict';
import {createFrameRunner,frameRunKey,inferenceSpec} from './segmentation-frame-ui.js';
const frame={color:true,captureId:'take',topic:'/rgb',frameIndex:2,timestampNs:'1700000000000000001'},model={id:'local/m.pt',selectable:true,mtime:'one'};
const spec=inferenceSpec(frame,model,.25,512),reply=body=>({ok:true,json:async()=>body});
test('results are distinct per capture, topic, frame, exact time, model revision and settings',()=>{
 const key=frameRunKey(spec);for(const patch of [{captureId:'other'},{topic:'/thermal'},{frameIndex:3},{timestampNs:'1700000000000000002'},{modelId:'local/other.pt'},{modelMtime:'two'},{confidence:.5},{imgsz:768}])assert.notEqual(frameRunKey({...spec,...patch}),key);
 assert.equal(inferenceSpec({...frame,color:false},model,.25),null);assert.equal(inferenceSpec(frame,{...model,selectable:false},.25),null);
});
test('changing frame during inference cannot reuse its output; original result stays available',async()=>{
 const controller=createFrameRunner({storage:null,delay:async()=>{},fetchImpl:async url=>reply(url.startsWith('/api/segmentation/run?')?{id:'one',state:'processing'}:{id:'one',state:'done',request:spec})});
 await controller.run(spec,new Blob(['PNG']));assert.equal(controller.result({...spec,frameIndex:3}),null);assert.equal(controller.result(spec).id,'one');assert.equal(controller.getState().busy,false);
});
test('failed server result never appears as an overlay',async()=>{
 const controller=createFrameRunner({storage:null,delay:async()=>{},fetchImpl:async url=>reply(url.startsWith('/api/segmentation/run?')?{id:'one',state:'processing'}:{id:'one',state:'failed',error:'checkpoint mismatch'})});
 await controller.run(spec,new Blob(['PNG']));assert.equal(controller.result(spec),null);assert.match(controller.getState().error,/checkpoint/);
});
test('cancel requested during submit is sent after server assigns the job id',async()=>{
 let finishSubmit;const calls=[];const controller=createFrameRunner({storage:null,delay:async()=>{},fetchImpl:async(url)=>{calls.push(url);if(url.startsWith('/api/segmentation/run?'))return new Promise(r=>{finishSubmit=()=>r(reply({id:'one',state:'processing'}))});return reply({id:'one',state:'cancelled',request:spec})}});
 const pending=controller.run(spec,new Blob(['PNG']));controller.cancel();finishSubmit();await pending;assert(calls.includes('/api/segmentation/runs/one/cancel'));assert.equal(controller.result(spec),null);assert.equal(controller.getState().busy,false);
});
