import test from 'node:test';
import assert from 'node:assert/strict';
import {mountModelNodes} from './model-node-ui.js';

// Same lightweight mounted-control approach as reconstruction-prepare-ui.test.mjs.
// Parse the real markup and dispatch its real handlers; only DOM, storage, HTTP,
// and transport callbacks are faked. No source rewriting or inference is needed.
function testDocument() {
  class Element {
    constructor(tag) {
      this.tagName=tag;this.children=[];this.parentElement=null;this.attributes={};
      this.dataset={};this.style={};this.listeners={};this.className='';this._text='';
      this.value='';this.disabled=false;this.hidden=false;this.open=false;
      this.offsetLeft=0;this.offsetTop=0;this.offsetWidth=310;this.offsetHeight=200;
    }
    get textContent(){return this._text+this.children.map(child=>child.textContent).join('')}
    set textContent(value){this.replaceChildren();this._text=String(value??'')}
    get classList(){
      const names=()=>new Set(this.className.split(/\s+/).filter(Boolean));
      const toggle=(name,force)=>{const set=names(),on=force??!set.has(name);on?set.add(name):set.delete(name);this.className=[...set].join(' ');return on};
      return {toggle,contains:name=>names().has(name),add:(...xs)=>xs.forEach(x=>toggle(x,true)),remove:(...xs)=>xs.forEach(x=>toggle(x,false))};
    }
    get elements(){return {namedItem:name=>this.querySelector(`[name="${name}"]`)}}
    append(...nodes){for(const node of nodes){node.remove();node.parentElement=this;this.children.push(node)}}
    replaceChildren(...nodes){for(const child of this.children)child.parentElement=null;this.children=[];this._text='';this.append(...nodes)}
    remove(){if(this.parentElement){this.parentElement.children=this.parentElement.children.filter(child=>child!==this);this.parentElement=null}}
    setAttribute(name,value){
      this.attributes[name]=String(value);
      if(name==='class')this.className=String(value);
      if(['id','name','value'].includes(name))this[name]=String(value);
      if(['disabled','hidden'].includes(name))this[name]=true;
    }
    hasAttribute(name){return Object.hasOwn(this.attributes,name)}
    addEventListener(name,fn){(this.listeners[name]||=[]).push(fn)}
    dispatchEvent(event){for(const fn of this.listeners[event.type]||[])fn(event);return this['on'+event.type]?.(event)}
    click(){if(!this.disabled)return this.dispatchEvent({type:'click',target:this,preventDefault(){},stopPropagation(){}})}
    scrollIntoView(options){this.lastScroll=options}
    showModal(){this.open=true}
    close(){this.open=false}
    matches(selector){
      const tag=/^[a-z][a-z0-9-]*/.exec(selector)?.[0];if(tag&&tag!==this.tagName)return false;
      for(const match of selector.matchAll(/\.([\w-]+)/g))if(!this.classList.contains(match[1]))return false;
      for(const match of selector.matchAll(/#([\w-]+)/g))if(this.id!==match[1])return false;
      for(const match of selector.matchAll(/\[([^=\]]+)(?:=(?:"([^"]*)"|([^\]]+)))?\]/g)){
        if(!this.hasAttribute(match[1]))return false;
        const expected=match[2]??match[3];if(expected!==undefined&&this.attributes[match[1]]!==expected)return false;
      }
      return true;
    }
    querySelectorAll(selector){
      const parts=selector.trim().split(/\s+/);
      const match=element=>{
        if(!element.matches(parts.at(-1)))return false;
        let ancestor=element.parentElement;
        for(let i=parts.length-2;i>=0;i--){while(ancestor&&!ancestor.matches(parts[i]))ancestor=ancestor.parentElement;if(!ancestor)return false;ancestor=ancestor.parentElement}
        return true;
      };
      const descend=element=>element.children.flatMap(child=>[...(match(child)?[child]:[]),...descend(child)]);
      return descend(this);
    }
    querySelector(selector){return this.querySelectorAll(selector)[0]||null}
    set innerHTML(html){
      this.replaceChildren();const stack=[this],voidTags=new Set(['input','br','hr','img','meta','link']);
      for(const match of html.matchAll(/<\/(\w+)>|<(\w+)([^>]*)>|([^<]+)/g)){
        if(match[1]){assert.equal(stack.pop().tagName,match[1],'balanced fixture markup');continue}
        if(match[2]){
          const child=new Element(match[2]);
          for(const attr of match[3].matchAll(/([\w-]+)(?:="([^"]*)")?/g))child.setAttribute(attr[1],attr[2]??'');
          stack.at(-1).append(child);if(!voidTags.has(child.tagName))stack.push(child);
        }else stack.at(-1)._text+=match[4];
      }
    }
  }
  const document=new Element('document');document.createElement=tag=>new Element(tag);
  document.body=new Element('body');document.append(document.body);return document;
}

const captureId='scan-mobile',topic='/device_0/sensor_1/Color_0/image/data';
const nodeId='00000000-0000-0000-0000-000000000001';
const viewedFrame=()=>({captureId,topic,frameIndex:12,relativeSec:22.742,timestampNs:'22742000000',color:true});
const doneJob=request=>({id:'finished-preview',state:'done',request,output:{url:'/fixture.mcap',name:'fixture.mcap'},
  result:{frameCount:1,model:{device:'mps'},frames:[{sourceOrdinal:request.frameIndex??0,timestampNs:'22742000000',preview:'/fixture-preview.png'}]}});

function mounted(t,{current=viewedFrame(),config={},job,canEdit=()=>true,onCreate=()=>{}}={}) {
  const document=testDocument(),storage=new Map(),trace=[],requests=[],edges=[];
  let viewed=current;
  const globals={document,window:{toast:message=>assert.fail(`Unexpected toast: ${message}`)},
    localStorage:{setItem:(k,v)=>storage.set(k,v),getItem:k=>storage.get(k)??null,removeItem:k=>storage.delete(k)},
    fetch:async(url,options)=>{
      assert.equal(url,'/api/model-nodes/runs');assert.equal(options.method,'POST');
      assert.equal(options.headers['Content-Type'],'application/json');
      const request=JSON.parse(options.body);requests.push(request);trace.push({kind:'post',viewed});
      return {ok:true,json:async()=>doneJob(request)};
    }};
  const previous=new Map(Object.keys(globals).map(key=>[key,Object.getOwnPropertyDescriptor(globalThis,key)]));
  for(const [key,value]of Object.entries(globals))Object.defineProperty(globalThis,key,{value,writable:true,configurable:true});
  t.after(()=>{for(const [key,descriptor]of previous)descriptor?Object.defineProperty(globalThis,key,descriptor):delete globalThis[key]});
  const collector=document.createElement('aside');document.body.append(collector);
  const record={item:{id:captureId,name:'scan-mobile.bag'},x:0,nodes:new Set(),topics:new Map([[topic,document.createElement('aside')]])};
  const controller=mountModelNodes({
    card(_title,_body,x,y){const node=document.createElement('aside');node.offsetLeft=x;node.offsetTop=y;node.innerHTML='<header class="head"><b></b><button>Close</button></header><section class="body"></section>';document.body.append(node);return node},
    connect:(from,to,kind,options={})=>{const edge={from,to,kind,...options,style:{},disconnect(){this.disconnected=true}};edges.push(edge);return edge},redraw(){},ensureCollector:()=>collector,canEdit,onCreate,
    weave:{disconnectModel:()=>assert.fail('Unconnected fixture must not disconnect WEAVE')},
    getViewedFrame(){trace.push({kind:'get-frame'});return viewed&&{...viewed}},
    viewTopic(record,selectedTopic){trace.push({kind:'topic',record,topic:selectedTopic});viewed=null},
    viewResult(result,options){trace.push({kind:result?'result':'clear',job:result,options});viewed=null},
  });
  const node=controller.add(record,topic,{open:false,job,config:{nodeId,adapter:'depth-anything',modelId:'da3-small',output:'depth',...config}});
  const click=label=>{
    const button=node.node.querySelectorAll('button').find(button=>button.textContent===label);
    assert.ok(button,`Mounted ${label} control exists`);assert.equal(button.disabled,false);return button.click();
  };
  return {controller,node,record,requests,trace,click,edges};
}

test('mounted Preview frame snapshots ordinal 12 and 22.742 seconds before clearing the viewed frame',async t=>{
  const h=mounted(t);
  await h.click('Preview frame');
  assert.equal(h.requests.length,1);
  const request=h.requests[0];
  assert.equal(request.captureId,captureId);assert.equal(request.topic,topic);
  assert.equal(request.frameIndex,12);assert.equal(request.startSec,22.742);
  assert.equal(request.maxFrames,1);assert.equal(request.stride,1);
  assert.equal(request.modelId,'da3-small');assert.equal(request.output,'depth');
  assert.equal(h.trace.find(event=>event.kind==='post').viewed,null,'transport was cleared before HTTP submission');
  assert.deepEqual(h.trace.map(event=>event.kind),['get-frame','clear','post','topic','result']);
  assert.equal(h.node.config.startSec,0,'preview does not rewrite saved topic range');
  assert.equal(h.node.config.maxFrames,0);
  assert.deepEqual(h.trace.at(-1).options,{seekProcessed:true});
});

test('mounted Run topic preserves its configured range instead of using the viewed frame',async t=>{
  const h=mounted(t,{config:{startSec:5,durationSec:60,stride:3,maxFrames:40}});
  await h.click('Run topic');
  assert.equal(h.requests.length,1);
  const request=h.requests[0];
  assert.equal(request.startSec,5);assert.equal(request.durationSec,60);
  assert.equal(request.stride,3);assert.equal(request.maxFrames,40);
  assert.equal(Object.hasOwn(request,'frameIndex'),false);
});

for(const mismatch of [{captureId:'other-recording'},{topic:'/other/color'}]){
  test(`mounted Preview frame scopes ordinal to topic and time to recording: different ${Object.keys(mismatch)[0]}`,async t=>{
    const h=mounted(t,{current:{...viewedFrame(),...mismatch},config:{startSec:4.5,stride:3,maxFrames:40}});
    await h.click('Preview frame');
    assert.equal(h.requests.length,1);
    const request=h.requests[0];
    assert.equal(request.captureId,captureId);assert.equal(request.topic,topic);
    assert.equal(Object.hasOwn(request,'frameIndex'),false);assert.equal(request.startSec,mismatch.captureId?4.5:22.742);
    assert.equal(request.maxFrames,1);assert.equal(request.stride,1);
  });
}

test('depth-selected enhancement preview uses shared recording time without copying the depth ordinal to RGB',async t=>{
 const depth='/device_0/sensor_0/Depth_0/image/data',rgb='/device_0/sensor_1/Color_0/image/data';
 const h=mounted(t,{current:{captureId,topic:depth,relativeSec:31.625,frameIndex:947,color:false}});
 cameraTopics(h,[[depth,false],[rgb,true]]);const n=h.controller.addDepthEnhancement(h.record,depth);n.config.startSec=4.5;
 await n.node.querySelector('[data-nn-preview]').click();assert.equal(h.requests.length,1);
 const request=h.requests[0];assert.equal(request.captureId,captureId);assert.equal(request.topic,rgb);assert.equal(request.startSec,31.625);assert.equal(Object.hasOwn(request,'frameIndex'),false);assert.equal(request.maxFrames,1);assert.equal(request.stride,1);
 assert.equal(n.config.startSec,4.5,'preview preserves configured range');assert.equal(n.config.depthSourceTopic,depth);assert.equal(h.trace.find(e=>e.kind==='post').viewed,null,'time was captured before clearing the transport frame');
});

test('mounted View PRE / POST focuses the source topic before asking transport to seek a processed frame',async t=>{
  const job=doneJob({captureId,topic,nodeId,modelId:'da3-small',output:'depth',frameIndex:12});
  const h=mounted(t,{job});
  await h.click('View PRE / POST');
  assert.equal(h.requests.length,0);
  assert.deepEqual(h.trace.map(event=>event.kind),['topic','result']);
  assert.equal(h.trace[0].record,h.record);assert.equal(h.trace[0].topic,topic);
  assert.equal(h.trace[1].job,job);assert.deepEqual(h.trace[1].options,{seekProcessed:true});
  assert.equal(h.node.node.classList.contains('selected'),true);
});

test('duplicate NN copies source references but owns config, output name and job independently',async t=>{
 const h=mounted(t,{job:doneJob({captureId,topic})}),before=structuredClone(h.node.config);
 const copy=await h.click('Duplicate node');
 assert.notEqual(copy.config.nodeId,h.node.config.nodeId);assert.notEqual(copy.config.outputTopic,h.node.config.outputTopic);assert.equal(copy.config.topic,topic);assert.equal(copy.config.captureId,captureId);assert.equal(copy.job,undefined);assert.equal(copy.connected,false);
 copy.config.onnx.mean[0]=42;assert.equal(h.node.config.onnx.mean[0],0);assert.deepEqual(h.node.config,before);
 assert.equal(h.controller.capture().length,2);assert.equal(h.controller.capture()[1].lastJobId,null);
});
test('two nodes on one topic issue separate job requests without mutating source or each other',async t=>{
 const h=mounted(t,{config:{startSec:5,stride:3}}),copy=await h.click('Duplicate node');copy.config.startSec=9;copy.config.stride=2;
 await h.click('Run topic');await copy.node.querySelector('[data-nn-run]').click();
 assert.equal(h.requests.length,2);assert.notEqual(h.requests[0].nodeId,h.requests[1].nodeId);assert.notEqual(h.requests[0].outputTopic,h.requests[1].outputTopic);assert.deepEqual(h.requests.map(r=>[r.captureId,r.topic,r.startSec,r.stride]),[[captureId,topic,5,3],[captureId,topic,9,2]]);assert.equal(h.record.item.id,captureId);
 assert.equal(Object.hasOwn(h.requests[0],'inputConnected'),false,'UI graph metadata is not sent to inference');
});
test('depth action creates explicit linked node, blocks raw depth, then uses only explicitly attached RGB',async t=>{
 const h=mounted(t),depth='/camera/depth',depthCard=document.createElement('aside');depthCard.dataset.rgbInput='false';depthCard.dataset.depthInput='true';h.record.topics.set(depth,depthCard);
 const n=h.controller.addDepthEnhancement(h.record,depth);assert.equal(n.config.topic,depth);assert.equal(n.config.requiresAlignedColor,true);assert.equal(n.inputEdge,undefined);assert.equal(n.referenceEdge.kind,'model-depth-reference-edge');assert.equal(n.node.querySelector('[data-nn-input]').textContent,'RGB input disconnected');assert.match(n.node.querySelector('[data-nn-depth-reference]').textContent,/Depth reference: \/camera\/depth/);assert.equal(n.node.querySelector('[data-nn-run]').disabled,true);assert.equal(n.node.querySelector('[data-nn-preview]').disabled,true);assert.equal(h.requests.length,0);
 assert.throws(()=>h.controller.attachInput(n.config.nodeId,h.record,depth),/RGB/);h.record.topics.get(topic).dataset.rgbInput='true';h.controller.attachInput(n.config.nodeId,h.record,topic);
 assert.equal(n.config.depthSourceTopic,depth);assert.equal(n.config.requiresAlignedColor,false);assert.equal(n.node.querySelector('[data-nn-run]').disabled,false);assert.equal(n.config.topic,topic);
 await n.node.querySelector('[data-nn-run]').click();assert.equal(h.requests[0].topic,topic);assert.equal(h.requests[0].adapter,'depth-anything');assert.equal(Object.hasOwn(h.requests[0],'depthSourceTopic'),false);assert.equal(h.record.topics.has(depth),true);
});
test('restored disconnected input stays disconnected and cannot submit a model job',t=>{
 const h=mounted(t,{config:{inputConnected:false}});assert.equal(h.node.inputEdge,undefined);assert.equal(h.node.node.querySelector('[data-nn-run]').disabled,true);assert.equal(h.controller.capture()[0].inputConnected,false);assert.equal(h.requests.length,0);
});

function cameraTopics(h,topics){
 h.record.source={channels:new Map(),chanTimeline:new Map()};
 for(const [i,[name,rgb,count=1]]of topics.entries()){
  const card=document.createElement('aside');card.dataset.rgbInput=String(rgb);card.dataset.depthInput=String(!rgb&&/depth/i.test(name));
  h.record.topics.set(name,card);h.record.source.channels.set(i,{topic:name});h.record.source.chanTimeline.set(i,Array(count).fill({t:0}));
 }
}
test('unique same-camera indexed RGB connects separately from depth reference and inference receives RGB only',async t=>{
 const h=mounted(t);cameraTopics(h,[['/d455/depth',false],['/d455/color',true],['/other/color',true],['/d455/rgb/empty',true,0]]);
 const n=h.controller.addDepthEnhancement(h.record,'/d455/depth');
 assert.equal(n.config.topic,'/d455/color');assert.equal(n.config.inputConnected,true);assert.equal(n.config.requiresAlignedColor,false);
 assert.equal(n.inputEdge.kind,'model-input-edge');assert.equal(n.inputEdge.from,h.record.topics.get('/d455/color'));
 assert.equal(n.referenceEdge.kind,'model-depth-reference-edge');assert.equal(n.referenceEdge.from,h.record.topics.get('/d455/depth'));
 assert.match(n.node.querySelector('[data-nn-output]').textContent,/reference only; no depth fusion/);
 await n.node.querySelector('[data-nn-run]').click();assert.equal(h.requests[0].topic,'/d455/color');assert.equal('depthReferenceConnected' in h.requests[0],false);
 const reference=n.referenceEdge;reference.onDisconnect();assert.equal(n.config.depthReferenceConnected,false);assert.equal(n.node.querySelector('[data-nn-run]').disabled,true);assert.ok(n.inputEdge);
 const config=h.controller.capture().find(v=>v.nodeId===n.config.nodeId);config.lastJobId=null;h.controller.clear();await h.controller.restore(h.record,[config]);
 assert.equal(h.controller.capture()[0].depthReferenceConnected,false,'restore never recreates a removed reference');
 assert.throws(()=>h.controller.attachDepthReference(config.nodeId,h.record,'/d455/color'),/sensor depth/);
 h.controller.attachDepthReference(config.nodeId,h.record,'/d455/depth');assert.equal(h.controller.capture()[0].depthReferenceConnected,true);
});
for(const [label,extra]of [
 ['ambiguous',[['/d455/color',true],['/d455/rgb',true]]],
 ['other camera',[['/d456/color',true]]],
 ['empty',[['/d455/color',true,0]]],
 ['not an RGB image',[['/d455/color',false]]],
])test('depth action keeps RGB visibly disconnected for '+label,t=>{
 const h=mounted(t);cameraTopics(h,[['/d455/depth',false],...extra]);const n=h.controller.addDepthEnhancement(h.record,'/d455/depth');
 assert.equal(n.inputEdge,undefined);assert.ok(n.referenceEdge);assert.equal(n.config.requiresAlignedColor,true);assert.equal(n.node.querySelector('[data-nn-run]').disabled,true);assert.match(n.node.querySelector('[data-nn-status]').textContent,/Requires aligned RGB/);assert.equal(h.requests.length,0);
});
for(const device of ['device_0','device_7'])test('native librealsense '+device+' connects unique indexed Color image across sensor IDs',async t=>{
 const h=mounted(t),depth=`/${device}/sensor_0/Depth_0/image/data`,rgb=`/${device}/sensor_1/Color_0/image/data`;
 cameraTopics(h,[[depth,false],[rgb,true],['/device_99/sensor_1/Color_0/image/data',true],[`/${device}/sensor_2/Color_0/image/data`,true,0],[`/${device}/sensor_1/Color_0/image/metadata`,false]]);
 const n=h.controller.addDepthEnhancement(h.record,depth);assert.equal(n.config.topic,rgb);assert.equal(n.config.requiresAlignedColor,false);assert.equal(n.config.depthSourceTopic,depth);
 assert.equal(n.inputEdge.from,h.record.topics.get(rgb));assert.equal(n.referenceEdge.from,h.record.topics.get(depth));assert.equal(n.referenceEdge.kind,'model-depth-reference-edge');assert.match(n.node.querySelector('[data-nn-output]').textContent,/reference only; no depth fusion/);
 await n.node.querySelector('[data-nn-run]').click();assert.equal(h.requests.length,1);assert.equal(h.requests[0].topic,rgb);assert.equal('depthSourceTopic' in h.requests[0],false);
});
for(const [label,extra]of [
 ['foreign device',[['/device_1/sensor_1/Color_0/image/data',true]]],
 ['ambiguous sensors',[['/device_0/sensor_1/Color_0/image/data',true],['/device_0/sensor_2/Color_0/image/data',true]]],
 ['ambiguous color streams',[['/device_0/sensor_1/Color_0/image/data',true],['/device_0/sensor_1/Color_1/image/data',true]]],
 ['empty color',[['/device_0/sensor_1/Color_0/image/data',true,0]]],
 ['metadata suffix',[['/device_0/sensor_1/Color_0/image/data/metadata',true]]],
 ['foreign namespace',[['/other/device_0/sensor_1/Color_0/image/data',true]]],
 ['similar device name',[['/device_00/sensor_1/Color_0/image/data',true]]],
 ['wrong stream spelling',[['/device_0/sensor_1/color_0/image/data',true]]],
 ['non-image data',[['/device_0/sensor_1/Color_0/image/data',false]]],
])test('native depth leaves RGB disconnected for '+label,t=>{
 const h=mounted(t),depth='/device_0/sensor_0/Depth_0/image/data';cameraTopics(h,[[depth,false],...extra]);
 const n=h.controller.addDepthEnhancement(h.record,depth);assert.equal(n.inputEdge,undefined);assert.ok(n.referenceEdge);assert.equal(n.config.requiresAlignedColor,true);assert.equal(n.node.querySelector('[data-nn-run]').disabled,true);assert.equal(h.requests.length,0);
});
test('native family auto-connection requires both topics in the current indexed recording',t=>{
 const h=mounted(t),depth='/device_0/sensor_0/Depth_0/image/data',rgb='/device_0/sensor_1/Color_0/image/data';cameraTopics(h,[[depth,false],[rgb,true]]);
 h.record.source.channels.delete(1);let n=h.controller.addDepthEnhancement(h.record,depth);assert.equal(n.inputEdge,undefined);
 h.record.source.channels.set(1,{topic:rgb});h.record.source.channels.delete(0);n=h.controller.addDepthEnhancement(h.record,depth);assert.equal(n.inputEdge,undefined);assert.equal(h.requests.length,0);
});
test('restoration rejects user creation explicitly and invokes placement only for new nodes',async t=>{
 let editable=true;const created=[],h=mounted(t,{canEdit:()=>editable,onCreate:n=>created.push(n.config.nodeId)}),messages=[];
 window.toast=message=>messages.push(message);editable=false;
 assert.equal(h.controller.addDepthEnhancement(h.record,'/d455/depth'),undefined);assert.equal(h.controller.add(h.record,topic),undefined);await h.click('Duplicate node');await h.click('Run topic');
 assert.equal(h.controller.capture().length,1);assert.equal(h.requests.length,0);assert.equal(messages.length,4);assert.ok(messages.every(v=>v.includes('Workspace is opening')));
 const saved={...h.node.config,nodeId:'00000000-0000-0000-0000-000000000088',x:880,y:1022};await h.controller.restore(h.record,[saved]);assert.equal(created.length,1,'saved cards bypass new-node placement');assert.equal(h.controller.capture()[1].y,1022);
 editable=true;await h.click('Duplicate node');assert.equal(created.length,2);
});


test('restore requires workspace configs; legacy per-capture cache never supplies missing configs',async t=>{
 const h=mounted(t);const legacyId='00000000-0000-0000-0000-000000000009';
 localStorage.setItem('glass-model-nodes:v1:'+captureId,JSON.stringify([{...h.node.config,nodeId:legacyId,y:1022,lastJobId:'00000000-0000-0000-0000-000000000008',connected:true}]));
 await h.controller.restore(h.record);assert.equal(h.controller.capture().length,1);assert.equal(h.requests.length,0);
 await h.controller.restore(h.record,[{...h.node.config,nodeId:legacyId,x:800,y:1022,inputConnected:false,lastJobId:null,connected:false}]);
 const restored=h.controller.capture().find(n=>n.nodeId===legacyId);assert.ok(restored);assert.equal(restored.y,1022,'explicit workspace position is preserved');assert.equal(restored.inputConnected,false);assert.equal(h.requests.length,0);
});

test('the node dialog offers RF-DETR as an explicit checkpoint runtime beside the automatic one',t=>{
 mounted(t);
 const dialog=document.querySelector('#nn-dialog'),adapter=dialog.querySelector('select[name="adapter"]');
 assert.deepEqual(adapter.children.map(option=>option.value),['auto','rfdetr','depth-anything','onnx']);
 assert.match(adapter.children[1].textContent,/RF-DETR/);assert.match(adapter.children[0].textContent,/RF-DETR/);
 assert.equal(dialog.querySelector('input[type="file"]').attributes.accept,'.pt,.pth,.onnx');
});
