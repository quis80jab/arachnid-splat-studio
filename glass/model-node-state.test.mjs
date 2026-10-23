import test from 'node:test';
import assert from 'node:assert/strict';
import {modelNodeDefaults,modelNodeRequest,modelNodeProblem,modelPreviewFrame,modelPreviewTarget,restoreNodeConfigs} from './model-node-state.js';
const id='00000000-0000-0000-0000-000000000001';
const config=()=>({...modelNodeDefaults('recording','/d455/color',id),modelId:'local/segformer.pt'});
test('new model output has a distinct topic; replacement explicitly uses the source name',()=>{
 const c=config();assert.notEqual(c.outputTopic,c.topic);assert.equal(modelNodeProblem(c),'');assert.equal(modelNodeRequest({...c,route:'replace'}).outputTopic,c.topic);assert.equal(c.route,'add');
});
test('preview has one frame while a whole-topic run retains full coverage settings',()=>{
 const c=config(),preview=modelNodeRequest(c,{preview:true,startSec:1.25,frameIndex:7});assert.equal(preview.maxFrames,1);assert.equal(preview.frameIndex,7);assert.equal(preview.startSec,1.25);assert.equal(modelNodeRequest(c).maxFrames,0);assert.equal(c.startSec,0);
});
test('Depth Anything always uses float relative depth and the pinned model',()=>{
 const c={...config(),adapter:'depth-anything',modelId:''};const r=modelNodeRequest(c);assert.equal(r.modelId,'da3-small');assert.equal(r.output,'depth');assert.equal(modelNodeProblem(c),'');
 assert.equal(modelNodeRequest({...c,modelId:'da3-base'}).modelId,'da3-base');
 assert.equal(modelNodeRequest({...c,modelId:'yolo.pt'}).modelId,'da3-small');
});
test('custom models retain the explicit ONNX preprocessing contract',()=>{
 const c={...config(),adapter:'onnx',modelId:'local/custom.onnx'};c.onnx.mean=[.4,.5,.6];const r=modelNodeRequest(c);assert.deepEqual(r.onnx.mean,[.4,.5,.6]);assert.equal(modelNodeProblem(c),'');assert.match(modelNodeProblem({...c,onnx:{...c.onnx,std:[0,1,1]}}),/positive/);
});
test('bad routes and sampling refuse before submitting',()=>{
 for(const outputTopic of ['color','/x y','/x?y','/d455/color'])assert.ok(modelNodeProblem({...config(),outputTopic}));
 for(const change of [{startSec:-1},{stride:0},{maxFrames:-2},{confidence:NaN},{imgsz:1},{modelId:''}])assert.ok(modelNodeProblem({...config(),...change}));
});
test('PRE/POST requires capture, topic, ordinal and capture clock together',()=>{
 const frame={sourceOrdinal:3,timestampNs:'1700000000000000003',preview:'/preview'};
 const job={state:'done',request:{captureId:'c',topic:'/rgb'},result:{frames:[frame]}};
 const current={captureId:'c',topic:'/rgb',frameIndex:3,timestampNs:'1700000000000000000'};
 assert.equal(modelPreviewFrame(job,current),frame);
 for(const patch of [{captureId:'d'},{topic:'/thermal'},{frameIndex:4},{timestampNs:'1700000000001000000'}])assert.equal(modelPreviewFrame(job,{...current,...patch}),null);
 assert.equal(modelPreviewFrame({...job,state:'failed'},current),null);
});
test('opening a model result seeks the closest processed ordinal with verified source clock',()=>{
 const timeline=Array.from({length:13},(_,i)=>({t:BigInt(i)*1000000000n}));
 const a={sourceOrdinal:0,timestampNs:'0'},b={sourceOrdinal:8,timestampNs:'8000000000'};
 const job={state:'done',request:{captureId:'c',topic:'/rgb'},result:{frames:[a,b]}};
 const current={captureId:'c',topic:'/rgb',frameIndex:12};
 assert.equal(modelPreviewTarget(job,current,timeline),b);
 assert.equal(modelPreviewTarget(job,{...current,frameIndex:0},timeline),a);
 assert.equal(modelPreviewTarget(job,{...current,captureId:'other'},timeline),null);
 assert.equal(modelPreviewTarget({...job,state:'failed'},current,timeline),null);
 assert.equal(modelPreviewTarget({...job,result:{frames:[{...b,timestampNs:'1'}]}},current,timeline),null);
 assert.equal(modelPreviewTarget({...job,result:{frames:[{...b,sourceOrdinal:99}]}},current,timeline),null);
});
test('result seeking keeps duplicate-timestamp source ordinals distinct',()=>{
 const timeline=[{t:123n},{t:123n}],a={sourceOrdinal:0,timestampNs:'123'},b={sourceOrdinal:1,timestampNs:'123'};
 const job={state:'done',request:{captureId:'c',topic:'/rgb'},result:{frames:[a,b]}};
 assert.equal(modelPreviewTarget(job,{captureId:'c',topic:'/rgb',frameIndex:1},timeline),b);
});
test('restored model nodes are scoped to actual recording topics',()=>{
 const c=config();assert.equal(restoreNodeConfigs(JSON.stringify([c]),'recording',['/d455/color']).length,1);
 assert.equal(restoreNodeConfigs(JSON.stringify([c]),'other',['/d455/color']).length,0);
 assert.equal(restoreNodeConfigs(JSON.stringify([c]),'recording',['/depth']).length,0);
 assert.deepEqual(restoreNodeConfigs('{','recording',[]),[]);
});

test('iPad BGRA images keep pixels exact while excluding row padding',async()=>{
 const {packedImage}=await import('./depth-pipeline.mjs');
 const bytes=Buffer.from([10,20,30,255,40,50,60,255,99,99,99,99,70,80,90,255,100,110,120,255]);
 const out=packedImage({width:2,height:2,step:12,encoding:'bgra8',data:bytes});
 assert.deepEqual([...out.data],[10,20,30,255,40,50,60,255,70,80,90,255,100,110,120,255]);
 assert.equal(out.args[out.args.indexOf('-pixel_format')+1],'bgra');
});
test('model output choices respect the declared task',async()=>{
 const {availableModelOutputs}=await import('./model-node-state.js');
 assert.deepEqual(availableModelOutputs('auto',{task:'detect'}).map(x=>x[0]),['overlay','json']);
 assert.deepEqual(availableModelOutputs('onnx',{onnxTask:'tensor'}).map(x=>x[0]),['json']);
 assert.deepEqual(availableModelOutputs('onnx',{onnxTask:'depth'}).map(x=>x[0]),['overlay','depth','json']);
});
test('RF-DETR adapter offers instance outputs for segmentation and boxes only for detection',async()=>{
 const {availableModelOutputs}=await import('./model-node-state.js');
 assert.deepEqual(availableModelOutputs('rfdetr',{task:'segment'}).map(x=>x[0]),['overlay','labels','confidence','json']);
 assert.deepEqual(availableModelOutputs('rfdetr',{task:'detect'}).map(x=>x[0]),['overlay','json']);
 const c={...config(),adapter:'rfdetr',modelId:'local/checkpoint_best_total.pth'};assert.equal(modelNodeProblem(c),'');assert.equal(modelNodeRequest(c).adapter,'rfdetr');
 assert.equal(modelNodeProblem({...c,modelId:''}),'Upload or select model weights.');
});

test('Depth Anything input size snaps to a multiple of 14 within 140..1008',()=>{
 const base={...config(),adapter:'depth-anything',modelId:'da3-small'};
 assert.equal(modelNodeRequest({...base,imgsz:1024}).imgsz,1008);
 assert.equal(modelNodeRequest({...base,imgsz:512}).imgsz,504);
 assert.equal(modelNodeRequest({...base,imgsz:140}).imgsz,140);
});
