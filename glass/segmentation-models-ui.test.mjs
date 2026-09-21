import test from 'node:test';
import assert from 'node:assert/strict';
import {createModelPicker,modelFileError,uploadModelFile} from './segmentation-models-ui.js';
import {savedPair} from './review-data.js';
const model={id:'local/crack.pt',name:'crack.pt',selectable:true,probe:{ok:true,supported:true,task:'segment'}};
const file={name:'crack.pt',size:10};
const response=data=>({ok:true,json:async()=>data});
function setup(options={}){const values=new Map(),selections=[];return {values,selections,picker:createModelPicker({storage:{getItem:k=>values.get(k),setItem:(k,v)=>values.set(k,v),removeItem:k=>values.delete(k)},onSelect:m=>selections.push(m),fetchImpl:async()=>response({models:[model]}),uploadImpl:async()=>({model}),...options})}}
test('successful upload selects returned registry identity and persists across picker loads',async()=>{
  const f=setup();await f.picker.upload(file);assert.equal(f.picker.getState().selectedId,model.id);assert.equal(f.selections.at(-1).id,model.id);assert.equal(f.values.size,1);
  await f.picker.refresh();assert.equal(f.picker.getState().selectedId,model.id);
});
test('unsupported upload shows reason and keeps previous working model',async()=>{
  const f=setup({uploadImpl:async()=>({model:{id:'local/a.onnx',name:'a.onnx',selectable:false,probe:{reason:'ONNX not supported'}}})});
  await f.picker.refresh();await f.picker.choose(model.id);await f.picker.upload({name:'a.onnx',size:20});
  assert.equal(f.picker.getState().selectedId,model.id);assert.match(f.picker.getState().error,/ONNX/);assert.equal(f.picker.getState().models.length,2);
});
test('invalid files and failed requests do not replace selection',async()=>{
  const f=setup({uploadImpl:async()=>{throw Error('connection lost')}});await f.picker.refresh();await f.picker.choose(model.id);
  await f.picker.upload({name:'evil.js',size:10});assert.match(f.picker.getState().error,/\.pt/);assert.equal(f.picker.getState().selectedId,model.id);
  await f.picker.upload(file);assert.match(f.picker.getState().error,/connection lost/);assert.equal(f.picker.getState().busy,false);
  assert.match(modelFileError({name:'a.pt',size:0}),/empty/);assert.match(modelFileError({name:'a.pt',size:11},10),/limit/);
});
test('late list response cannot remove a newly uploaded model',async()=>{
  let release;const f=setup({fetchImpl:()=>new Promise(r=>{release=r})});const loading=f.picker.refresh();await f.picker.upload(file);release(response({models:[]}));await loading;
  assert.equal(f.picker.getState().selectedId,model.id);assert.equal(f.picker.getState().models[0].id,model.id);
});
test('unprobed existing model is checked before selection',async()=>{
  let posts=0;const f=setup({fetchImpl:async(_url,options)=>options?.method==='POST'?(posts++,response({model})):response({models:[{...model,probe:null,selectable:false}]})});
  await f.picker.refresh();await f.picker.choose(model.id);assert.equal(posts,1);assert.equal(f.picker.getState().selectedId,model.id);
});
test('uploaded checkpoint identity does not reuse a saved overlay with the same filename',async()=>{
  const summary={model:{name:'crack.pt'},params:{conf:.25},frames:[{image:'pre.jpg',overlay:'post.jpg'}]},f=setup();
  f.picker.setSavedModel('crack.pt');await f.picker.choose('saved:crack.pt');assert.equal(f.selections.at(-1).saved,true);
  await f.picker.upload(file);assert.equal(savedPair(summary,0,f.picker.getState().selectedId,.25).post,null);
});
test('upload transport reports upload vs validation progress and surfaces server error',async()=>{
  const progress=[];let xhr;
  const pending=uploadModelFile(file,{onProgress:p=>progress.push(p),xhrFactory:()=>xhr={upload:{},open(method,url){assert.equal(method,'POST');assert.match(url,/name=crack.pt/)},send(body){assert.equal(body,file)}}});
  xhr.upload.onprogress({lengthComputable:true,loaded:5,total:10});xhr.upload.onload();xhr.status=201;xhr.responseText=JSON.stringify({model});xhr.onload();assert.equal((await pending).model.id,model.id);assert.deepEqual(progress,[.5,1]);
  const bad=uploadModelFile(file,{xhrFactory:()=>xhr={upload:{},open(){},send(){}}});xhr.status=422;xhr.responseText='{"error":"invalid checkpoint"}';xhr.onload();await assert.rejects(bad,/invalid checkpoint/);
});

test('pth is an accepted container, not a promise of architecture support',async()=>{
 assert.equal(modelFileError({name:'weights.PTH',size:10}),'');
 const f=setup({uploadImpl:async()=>({model:{id:'local/unknown.pth',name:'unknown.pth',selectable:false,probe:{reason:'Unsupported SegFormer tensor shape'}}})});await f.picker.upload({name:'unknown.pth',size:10});assert.match(f.picker.getState().error,/tensor shape/);assert.equal(f.picker.getState().selectedId,'');
});
test('YOLO suffix normalization notice states bytes are preserved',async()=>{
 const f=setup({uploadImpl:async()=>({model,normalizedFrom:'crack.pth'})});await f.picker.upload({name:'crack.pth',size:10});assert.match(f.picker.getState().notice,/Stored as .pt.*bytes preserved/);
});
