import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {registerHooks,createRequire} from 'node:module';
import {APP,weaveTopics,openRecording,describeRecording} from './weave.mjs';
import {mountModelNodes} from './model-node-ui.js';
import os from 'node:os';
import path from 'node:path';
import {mountGraphInteractions,selectionForClick,moveGroup,intersecting,visibleCanvasPoint,fitCanvasBounds,freeNodePosition,connectedTopics,remapGraph} from './graph-interactions.js';
import {mountWeave} from './weave-ui.js';
import {normalizeWorkspaceState} from './workspace-state.js';
import {createWorkspaceStore} from './workspace-store.mjs';
// Minimal DOM doubles: real production event handlers and renderers execute;
// network/backend responses are explicit fixtures and never run media jobs.
const {McapWriter}=createRequire(path.join(APP,'package.json'))('@mcap/core');
async function writeAuditCapture(file,topics){
 const parts=[];let position=0n;const writer=new McapWriter({writable:{position:()=>position,write:async data=>{parts.push(Buffer.from(data));position+=BigInt(data.length)}},useChunks:true,useChunkIndex:true,useMessageIndex:true,useStatistics:true,useSummaryOffsets:true});
 await writer.start({profile:'arachnid',library:'graph-audit-test'});
 for(const [i,topic]of topics.entries()){const schemaId=await writer.registerSchema({name:'vendor.opaque',encoding:'opaque',data:Buffer.from([255,0,i])});const channelId=await writer.registerChannel({topic,schemaId,messageEncoding:'opaque',metadata:new Map([['device','untouched']])});if(!topic.endsWith('/empty'))await writer.addMessage({channelId,sequence:42+i,logTime:1700000000000000123n+BigInt(i),publishTime:1700000000000000116n+BigInt(i),data:Buffer.from([0,255,21,i,0])})}
 await writer.end();fs.writeFileSync(file,Buffer.concat(parts));
}
async function readAuditCapture(file){const source=await openRecording(file);try{const channels=[...source.reader.channelsById.values()].map(c=>({...c,schema:source.reader.schemasById.get(c.schemaId)})),messages=[];for await(const m of source.reader.readMessages())messages.push({...m,topic:source.reader.channelsById.get(m.channelId).topic,data:Buffer.from(m.data)});return {channels,messages}}finally{await source.close()}}
function testDocument() {
  class Element {
    constructor(tag) {
      this.tagName=tag;this.children=[];this.parentElement=null;this.attributes={};
      this.dataset={};this.style={};this.listeners={};this.className='';this._text='';
      this.value='';this.disabled=false;this.hidden=false;this.open=false;
      this.offsetWidth=100;this.offsetHeight=50;this.scrollLeft=0;this.scrollTop=0;this.scrollWidth=2800;this.scrollHeight=1400;
    }
    get ownerDocument(){let n=this;while(n.parentElement)n=n.parentElement;return n}
    get firstChild(){return this.children[0]||null}
    prepend(node){node.remove();node.parentElement=this;this.children.unshift(node)}
    insertBefore(node,before){node.remove();const index=this.children.indexOf(before);node.parentElement=this;this.children.splice(index<0?this.children.length:index,0,node)}
    get offsetLeft(){return parseFloat(this.style.left)||0}
    get offsetTop(){return parseFloat(this.style.top)||0}
    get isConnected(){return this.tagName==='document'||!!this.parentElement?.isConnected}
    get options(){return this.children}
    add(node){this.append(node)}
    get selectedIndex(){return this.children.findIndex(c=>c.value===this.value)}
    set selectedIndex(i){this.value=this.children[i]?.value||''}
    setPointerCapture(id){this.captured=id}
    hasPointerCapture(id){return this.captured===id}
    releasePointerCapture(){this.captured=null}
    getBoundingClientRect(){return {left:this.offsetLeft,top:this.offsetTop,width:this.offsetWidth,height:this.offsetHeight,right:this.offsetLeft+this.offsetWidth,bottom:this.offsetTop+this.offsetHeight}}
    closest(selector){return this.matches(selector)?this:this.parentElement?.closest(selector)||null}
    removeEventListener(name,fn){this.listeners[name]=(this.listeners[name]||[]).filter(f=>f!==fn)}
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
      this.attributes[name]=String(value);if(name.startsWith('data-'))this.dataset[name.slice(5).replace(/-([a-z])/g,(_,c)=>c.toUpperCase())]=String(value);
      if(name==='class')this.className=String(value);
      if(['id','name','value'].includes(name))this[name]=String(value);
      if(['disabled','hidden'].includes(name))this[name]=true;
    }
    removeAttribute(name){delete this.attributes[name]}
    hasAttribute(name){return Object.hasOwn(this.attributes,name)}
    addEventListener(name,fn){(this.listeners[name]||=[]).push(fn)}
    dispatchEvent(event){for(const fn of this.listeners[event.type]||[])fn(event);return this['on'+event.type]?.(event)}
    click(){if(!this.disabled)return this.dispatchEvent({type:'click',target:this,preventDefault(){},stopPropagation(){}})}
    scrollIntoView(options){this.lastScroll=options}
    showModal(){this.open=true}
    close(){this.open=false}
    matches(selector){
      if(selector.includes(','))return selector.split(',').some(s=>this.matches(s.trim()));
      const tag=/^[a-z][a-z0-9-]*/.exec(selector)?.[0];if(tag&&tag!==this.tagName)return false;
      for(const match of selector.matchAll(/\.([\w-]+)/g))if(!this.classList.contains(match[1]))return false;
      for(const match of selector.matchAll(/#([\w-]+)/g))if(this.id!==match[1])return false;
      for(const match of selector.matchAll(/\[([^=\]]+)(?:=(?:"([^"]*)"|([^\]]+)))?\]/g)){
        const key=match[1].startsWith('data-')?match[1].slice(5).replace(/-([a-z])/g,(_,c)=>c.toUpperCase()):null;const value=key?this.dataset[key]:this.attributes[match[1]];if(value===undefined)return false;
        const expected=match[2]??match[3];if(expected!==undefined&&value!==expected)return false;
      }
      return true;
    }
    querySelectorAll(selector){
      const parts=selector.trim().match(/(?:\[[^\]]*\]|[^\s])+/g);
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
  document.createElementNS=(ns,tag)=>{const e=new Element(tag);e.namespaceURI=ns;return e};document.elementFromPoint=()=>document.hit||null;document.body=new Element('body');document.append(document.body);return document;
}
function gestureFixture(t,{zoom=1}={}){
 const doc=testDocument(),space=doc.createElement('main'),plane=doc.createElement('section');doc.body.append(space);space.append(plane);const connected=[],changes=[];
 const controller=mountGraphInteractions({space,plane,document:doc,getZoom:()=>zoom,onConnect:(a,b)=>connected.push([a.endpoint,b.endpoint]),onChange:()=>changes.push(true)});t.after(()=>controller.destroy());
 function card(x,y){const c=doc.createElement('section');c.className='card';c.style.left=x+'px';c.style.top=y+'px';const h=doc.createElement('header');h.className='head';c.append(h);plane.append(c);return {c,h}}
 function emit(type,target,x=0,y=0,extra={}){const e={type,target,clientX:x,clientY:y,button:0,pointerId:1,preventDefault(){this.prevented=true},stopPropagation(){},stopImmediatePropagation(){this.stopped=true},...extra};space.dispatchEvent(e);return e}
 return {doc,space,plane,controller,card,emit,connected,changes};
}
test('selection combines Shift and Meta; unmodified group drag retains membership',()=>{
 const first=new Set(['a']);assert.deepEqual([...selectionForClick(first,'b',{shiftKey:true})],['a','b']);assert.deepEqual([...first],['a']);
 assert.deepEqual([...selectionForClick(new Set(['a','b']),'a')],['a','b']);assert.deepEqual([...selectionForClick(new Set(['a','b']),'a',{metaKey:true})],['b']);assert.deepEqual([...selectionForClick(first,'b')],['b']);
});
test('group clamping preserves node spacing and marquee works in all directions',()=>{
 const boxes=[{id:'a',x:10,y:20,width:80,height:40},{id:'b',x:120,y:30,width:50,height:20}];
 assert.deepEqual(moveGroup(boxes,-100,-90).map(b=>[b.x,b.y]),[[0,0],[110,10]]);assert.deepEqual(intersecting(boxes,{x:180,y:80},{x:0,y:0}).map(b=>b.id),['a','b']);
});
test('import origin centers on visible scrolled/zoomed viewport instead of lane zero',()=>{
 assert.deepEqual(visibleCanvasPoint({scrollLeft:1000,scrollTop:600,width:800,height:400,zoom:.5}),{x:2670,y:1520});
 assert.deepEqual(visibleCanvasPoint({width:50,height:40,zoom:1}),{x:0,y:0});
});
test('real pointer handlers group-drag at zoom .5 and prevent click/focus after movement',t=>{
 const h=gestureFixture(t,{zoom:.5}),a=h.card(10,20),b=h.card(150,25);h.controller.select(a.c);h.controller.select(b.c,{shiftKey:true});
 h.emit('pointerdown',a.h,20,20);assert.equal(h.space.captured,undefined,'plain click is not retargeted to canvas');h.emit('pointermove',a.h,45,35);assert.equal(h.space.captured,1);h.emit('pointerup',a.h,45,35);
 assert.equal(a.c.offsetLeft,60);assert.equal(b.c.offsetLeft,200);assert.equal(a.c.offsetTop,50);assert.equal(h.changes.length,1);assert.equal(h.emit('click',a.h).stopped,true);
});
test('header modifiers select without focus; buttons never begin movement',t=>{
 const h=gestureFixture(t),a=h.card(0,0),b=h.card(200,0);h.controller.select(a.c);h.emit('pointerdown',b.h,220,10,{shiftKey:true});h.emit('pointerup',b.h,220,10);assert.equal(h.controller.selected().length,2);assert.equal(h.emit('click',b.h).stopped,true);
 const button=h.doc.createElement('button');a.h.append(button);h.emit('pointerdown',button,0,0);h.emit('pointermove',button,90,90);h.emit('pointerup',button,90,90);assert.equal(a.c.offsetLeft,0);assert.equal(h.changes.length,0);
});
test('marquee additive selection excludes hidden nodes; cancel restores moved positions',t=>{
 const h=gestureFixture(t),a=h.card(20,20),b=h.card(200,20),hidden=h.card(210,20);hidden.c.hidden=true;h.controller.select(a.c);h.emit('pointerdown',h.plane,190,10,{shiftKey:true});h.emit('pointermove',h.plane,320,90);h.emit('pointerup',h.plane,320,90);assert.deepEqual(h.controller.selected(),[a.c,b.c]);
 h.emit('pointerdown',a.h,30,30);h.emit('pointermove',a.h,70,80);h.emit('pointercancel',a.h,70,80);assert.equal(a.c.offsetLeft,20);assert.equal(b.c.offsetTop,20);
});
test('ports support pointer preview/drop and click-to-connect, cancellation and disabled outputs',async t=>{
 const h=gestureFixture(t),a=h.card(20,20),b=h.card(250,40);const out=h.doc.createElement('button'),input=h.doc.createElement('button');a.c.append(out);b.c.append(input);
 h.controller.registerPort(out,{direction:'out',endpoint:{kind:'topic',captureId:'r',topic:'/rgb'},label:'RGB output'});h.controller.registerPort(input,{direction:'in',endpoint:{kind:'weave'},label:'Weave input'});
 h.emit('pointerdown',out,120,45);h.emit('pointermove',out,250,65);assert.equal(h.plane.querySelector('.graph-drag-preview').style.display,'block');h.doc.hit=input;h.emit('pointerup',out,250,65);await Promise.resolve();assert.equal(h.connected.length,1);h.emit('click',out);
 h.doc.hit=out;h.emit('pointerdown',out,120,45);h.emit('pointerup',out,120,45);h.emit('click',out);h.emit('pointerdown',input,250,65);h.emit('pointerup',input,250,65);h.emit('click',input);await Promise.resolve();assert.equal(h.connected.length,2);
 h.emit('pointerdown',out,120,45);h.emit('pointercancel',out);assert.equal(out.classList.contains('port-pending'),false);
 out.disabled=true;h.emit('pointerdown',out);h.emit('click',out);h.emit('click',input);await Promise.resolve();assert.equal(h.connected.length,2);
});
test('port preview becomes visible after clear, cancel and a new output selection',t=>{
 const h=gestureFixture(t),a=h.card(20,20),out=h.doc.createElement('button');a.c.append(out);
 h.controller.registerPort(out,{direction:'out',endpoint:{kind:'topic',captureId:'r',topic:'/rgb'},label:'RGB output'});
 const svg=h.plane.querySelector('.graph-drag-preview');
 const visible=()=>{assert.equal(svg.hidden,false);assert.equal(svg.style.display,'block');assert.match(svg.querySelector('path').attributes.d,/^M/)};
 const hidden=()=>{assert.equal(svg.hidden,true);assert.equal(svg.style.display,'none')};
 h.controller.clear();
 h.emit('pointerdown',out,120,45);h.emit('pointermove',out,240,65);visible();
 h.emit('pointercancel',out);hidden();
 h.emit('pointerdown',out,120,45);h.emit('pointermove',out,260,80);visible();
 h.emit('pointercancel',out);h.controller.clear();hidden();
 h.emit('click',out);h.emit('pointermove',h.plane,280,90);visible();
 h.controller.clear();hidden();
});
test('persist/reopen uses explicit graph edges and preserves deletion, disconnected inputs, positions and independent models',t=>{
 const root=fs.mkdtempSync(path.join(os.tmpdir(),'graph-save-'));t.after(()=>fs.rmSync(root,{recursive:true,force:true}));const id='00000000-0000-0000-0000-000000000001',other='00000000-0000-0000-0000-000000000002';
 const from={kind:'topic',captureId:'recording',topic:'/rgb'};
 const state=normalizeWorkspaceState({captures:[{captureId:'recording',ref:{id:'recording'},identity:{kind:'mcap',name:'a.mcap'},removedTopics:['/depth'],topics:[{topic:'/rgb',box:{x:480,y:230}}]}],models:[{nodeId:id,captureId:'recording',topic:'/rgb',outputTopic:'/nn/one',inputConnected:true},{nodeId:other,captureId:'recording',topic:'/rgb',outputTopic:'/nn/two',inputConnected:false}],canvas:{zoom:.001,origin:{x:309000,y:109000},scrollLeft:120000,scrollTop:190000},graph:{edges:[{from,to:{kind:'weave'}},{from,to:{kind:'model',nodeId:id}}],slam:[]}});
 assert.deepEqual(state.canvas,{zoom:.001,origin:{x:309000,y:109000},scrollLeft:120000,scrollTop:190000},'server camera normalization must not clip a valid fitted viewport');
 const saved=createWorkspaceStore({dir:root,normalizeState:normalizeWorkspaceState}).save({name:'Edges',state});const read=normalizeWorkspaceState(createWorkspaceStore({dir:root,normalizeState:normalizeWorkspaceState}).get(saved.id).state);assert.deepEqual(read,state);assert.equal(read.models[1].inputConnected,false);assert.deepEqual(connectedTopics(read.graph.edges),[{captureId:'recording',topics:['/rgb']}]);
 read.graph.edges=[];const updated=createWorkspaceStore({dir:root,normalizeState:normalizeWorkspaceState}).save({id:saved.id,name:'Edges',state:read,baseRevision:saved.revision});assert.deepEqual(normalizeWorkspaceState(createWorkspaceStore({dir:root,normalizeState:normalizeWorkspaceState}).get(updated.id).state).graph.edges,[]);
 const remapped=remapGraph(state.graph,new Map([['recording','replacement']]));assert.equal(remapped.edges[0].from.captureId,'replacement');assert.equal(state.graph.edges[0].from.captureId,'recording');
});
function install(t,globals){const prior=new Map(Object.keys(globals).map(k=>[k,Object.getOwnPropertyDescriptor(globalThis,k)]));for(const [k,v]of Object.entries(globals))Object.defineProperty(globalThis,k,{value:v,writable:true,configurable:true});t.after(()=>{for(const [k,v]of prior)v?Object.defineProperty(globalThis,k,v):delete globalThis[k]})}
function weaveFixture(t){const document=testDocument(),mode=document.createElement('div');mode.className='workspace-mode';document.body.append(mode);const requests=[],disconnected=[];
 install(t,{document,Option:function(text,value){const e=document.createElement('option');e.textContent=text;e.value=value;return e},fetch:async(url,options)=>{assert.equal(url,'/api/weave');requests.push(JSON.parse(options.body));return {ok:true,json:async()=>({state:'done',output:{bytes:1,url:'/woven',name:'woven.mcap'},result:{messages:2,verified:{topics:[{topic:'/rgb',count:2}]}}})}}});
 const weave=mountWeave({onOpen(){},onChoose(){},onDisconnectTopic:(...args)=>{disconnected.push(args);weave.setTopicConnections([])}});return {document,weave,requests,disconnected};
}
test('mounted Weave has no topic checkboxes and posts only connected topics to unchanged backend',async t=>{
 const h=weaveFixture(t),item={id:'r',kind:'mcap',name:'r.mcap',bytes:50};await h.weave.add(item,[],{quiet:true,description:{topics:[{topic:'/rgb',count:2},{topic:'/imu',count:2}]}});
 assert.equal(h.document.querySelector('#weave-run').disabled,true);h.weave.setTopicConnections([{captureId:'r',topics:['/rgb']}]);assert.equal(h.document.querySelector('input[type="checkbox"]'),null);
 await h.document.querySelector('#weave-run').click();assert.deepEqual(h.requests[0].sources,[{id:'r',topics:['/rgb'],prefix:''}]);assert.equal(h.requests[0].kind,'topics');
 await h.document.querySelector('[aria-label="Disconnect /rgb"]').click();assert.deepEqual(h.disconnected,[['r','/rgb']]);assert.equal(h.document.querySelector('#weave-run').disabled,true);
});
test('model replacement disconnect does not reconnect original topic absent a graph edge',async t=>{
 const h=weaveFixture(t),item={id:'r',kind:'mcap',name:'r.mcap',bytes:50};await h.weave.add(item,[],{quiet:true,description:{topics:[{topic:'/rgb',count:2}]}});
 await h.weave.addModel({id:'run',state:'done',output:{id:'model-run'},request:{topic:'/rgb',outputTopic:'/rgb',modelId:'model'}},{mode:'replace',source:item});assert.deepEqual(h.weave.capture().sources[0].topics,['/rgb']);
 h.weave.disconnectModel('run');assert.deepEqual(h.weave.capture().sources[0].topics,[]);
});
test('video and SRT assembler still receives independent video controls',async t=>{
 const h=weaveFixture(t);await h.weave.add({id:'vid',kind:'video',name:'a.mp4',bytes:5});await h.weave.add({id:'pose',kind:'srt',name:'a.srt',bytes:5});h.document.querySelector('#weave-srt').value='pose';await h.document.querySelector('#weave-run').click();assert.deepEqual(h.requests[0].videos,[{id:'vid',role:'color'}]);assert.equal(h.requests[0].kind,'videos');assert.equal(h.requests[0].srt,'pose');assert.equal(h.requests[0].fps,2);
});

test('Weave retains the previous result and count while disconnected inputs or options are stale',async t=>{
 const h=weaveFixture(t),d=h.document,status=()=>d.querySelector('#weave-progress').textContent;
 await h.weave.add({id:'r',kind:'mcap',name:'r.mcap'},[],{quiet:true,description:{topics:[{topic:'/rgb',count:2},{topic:'/depth',count:2}]}});
 const initial=[{captureId:'r',topics:['/rgb','/depth']}];h.weave.setTopicConnections(initial);await d.querySelector('#weave-run').click();
 const report=d.querySelector('.weave-report'),download=report.querySelector('a');assert.equal(status(),'Verified · 2 messages');
 h.weave.setTopicConnections([{captureId:'r',topics:['/rgb']}]);assert.equal(d.querySelector('#weave-total').textContent,'1 topics selected');assert.equal(d.querySelector('#weave-result').dataset.stale,'true');assert.match(status(),/Previous output · 2 messages · inputs changed/);assert.equal(d.querySelector('.weave-report'),report);assert.equal(report.querySelector('a'),download);assert.equal(download.href,'/woven');
 h.weave.setTopicConnections(initial);assert.equal(status(),'Verified · 2 messages');
 for(const id of ['weave-start','weave-duration']){const input=d.querySelector('#'+id);input.value='3';input.dispatchEvent({type:'input',target:input});assert.match(status(),/Previous output/);input.value='0';input.dispatchEvent({type:'change',target:input});assert.equal(status(),'Verified · 2 messages')}
 const prefix=d.querySelector('.prefix-label input');prefix.value='/new';prefix.dispatchEvent({type:'input',target:prefix});assert.match(status(),/Previous output/);
 await d.querySelector('#weave-run').click();assert.equal(status(),'Verified · 2 messages');assert.equal(h.requests.at(-1).sources[0].prefix,'/new');assert.notEqual(d.querySelector('.weave-report'),report);
 h.weave.clear();assert.equal(status(),'');assert.equal(d.querySelector('.weave-report'),null);
});
test('Weave video role, pose, frame count, rate and mode changes mark the previous output stale',async t=>{
 const h=weaveFixture(t),d=h.document,status=()=>d.querySelector('#weave-progress').textContent;
 await h.weave.add({id:'v',kind:'video',name:'color.mp4'});await h.weave.add({id:'p',kind:'srt',name:'pose.srt'});d.querySelector('#weave-srt').value='p';await d.querySelector('#weave-run').click();
 for(const [id,next,old]of [['weave-fps','4','2'],['weave-max','12','0'],['weave-srt','','p']]){const input=d.querySelector('#'+id);input.value=next;input.dispatchEvent({type:'change',target:input});assert.match(status(),/Previous output/);input.value=old;input.dispatchEvent({type:'change',target:input});assert.equal(status(),'Verified · 2 messages')}
 const role=d.querySelector('.prefix-label select');role.value='thermal';role.dispatchEvent({type:'change',target:role});assert.match(status(),/Previous output/);await d.querySelector('#weave-run').click();assert.equal(status(),'Verified · 2 messages');
 await d.querySelector('[data-weave-kind="topics"]').click();assert.match(status(),/Previous output/);
});
test('changing graph connections during a weave labels its completed result as previous output',async t=>{
 const h=weaveFixture(t),d=h.document;await h.weave.add({id:'r',kind:'mcap',name:'r.mcap'},[],{quiet:true,description:{topics:[{topic:'/rgb',count:2}]}});h.weave.setTopicConnections([{captureId:'r',topics:['/rgb']}]);
 const pending=d.querySelector('#weave-run').click();h.weave.setTopicConnections([]);await pending;
 assert.equal(d.querySelector('#weave-total').textContent,'No feeds selected');assert.match(d.querySelector('#weave-progress').textContent,/Previous output · 2 messages/);assert.ok(d.querySelector('.weave-report'));
});

test('bounded free-placement scan keeps a 24px gutter and preserves every existing box',()=>{
 const boxes=[{x:362,y:20,width:260,height:260},{x:672,y:20,width:350,height:38},{x:672,y:70,width:350,height:78},{x:1070,y:20,width:265,height:220}],before=structuredClone(boxes);
 for(let i=0;i<60;i++){const width=310,height=220+i%3*30,p=freeNodePosition(boxes,{x:1087,y:20,width,height});assert.ok(p);assert.ok(p.x>=0&&p.y>=0);for(const b of boxes)assert.ok(p.x+width+24<=b.x||p.x>=b.x+b.width+24||p.y+height+24<=b.y||p.y>=b.y+b.height+24);boxes.push({...p,width,height})}
 assert.deepEqual(boxes.slice(0,before.length),before);assert.deepEqual(freeNodePosition([],{x:10,y:20,width:300,height:200}),{x:10,y:20});
});

test('actual graph entry imports centered, focuses shared source, saves/restores explicit edges and never reconnects deleted topics',async t=>{
 const document=testDocument();document.head=document.createElement('head');document.append(document.head);
 document.body.innerHTML='<header><button id="layout"></button><button id="add"></button><button id="reset"></button></header><main id="space"><div id="graph-plane"></div><section id="empty"><h1></h1><p></p></section></main><dialog id="modal"><button id="import"></button><button id="close"></button><button data-panel="Notes"></button></dialog><button id="files"></button><input id="input"><button id="plus"></button><button id="minus"></button><button id="fit-graph"></button><span id="zoom"></span><div id="toast"></div><div class="workspace-mode"></div><select id="recording-choice"></select><span id="workspace-status-detail"></span>';
 const space=document.querySelector('#space');space.clientWidth=640;space.clientHeight=500;space.scrollLeft=320;space.scrollTop=150;
 const source={channels:new Map([[1,{topic:'/rgb',schemaId:1,messageEncoding:'json'}],[2,{topic:'/depth',schemaId:1,messageEncoding:'json'}],[3,{topic:'/normals',schemaId:2,messageEncoding:'json'}],[4,{topic:'/vendor/opaque',schemaId:2,messageEncoding:'opaque'}],[5,{topic:'/vendor/empty',schemaId:2,messageEncoding:'opaque'}]]),schemas:new Map([[1,{name:'sensor_msgs/msg/Image'}],[2,{name:'arachnid.Tensor'}]]),chanTimeline:new Map([[1,[{t:0}]],[2,[{t:0}]],[3,[{t:0}]],[4,[{t:0}]],[5,[]]]),chunkCount:1};
 const item={id:'capture-one',name:'one.mcap',kind:'mcap',bytes:123,url:'/fixture-one.mcap'},state={source,opens:0,current:null,workspace:null,catalog:[item]},storage=new Map(),events=[];
 const auditRoot=fs.mkdtempSync(path.join(os.tmpdir(),'graph-export-audit-'));t.after(()=>fs.rmSync(auditRoot,{recursive:true,force:true}));const inputFile=path.join(auditRoot,'input.mcap');await writeAuditCapture(inputFile,[...source.channels.values()].map(c=>c.topic));state.exports=[];
 const staleKey='glass-model-nodes:v1:'+item.id,staleModels=JSON.stringify([{nodeId:'00000000-0000-0000-0000-000000000009',captureId:item.id,topic:'/rgb',adapter:'depth-anything',y:1022,connected:true,lastJobId:'00000000-0000-0000-0000-000000000008'}]);storage.set(staleKey,staleModels);
 install(t,{document,window:{},__graphTest:state,ResizeObserver:class{observe(){}},requestAnimationFrame:fn=>fn(),Option:function(text,value){const e=document.createElement('option');e.textContent=text;e.value=value;return e},localStorage:{getItem:k=>storage.get(k)||null,setItem:(k,v)=>storage.set(k,v),removeItem:k=>storage.delete(k)},fetch:async(url,options)=>{if(url==='/api/weave'){const request=JSON.parse(options.body),out=path.join(auditRoot,'woven-'+state.exports.length+'.mcap');const result=await weaveTopics({...request,sources:request.sources.map(s=>({...s,path:inputFile,name:'fixture.mcap'})),out});state.exports.push({request,recording:await readAuditCapture(out)});return {ok:true,json:async()=>({state:'done',result,output:{bytes:result.bytes,url:'/test-only/woven.mcap'}})}}if(url==='/api/source-import'){assert.equal(JSON.parse(options.body).async,true);return {ok:true,json:()=>new Promise(resolve=>{state.startCloud=resolve})}}if(url.endsWith('/cancel')){state.cancelRequested=true;return {ok:true,json:()=>new Promise(resolve=>{state.acknowledgeCancel=resolve})}}const data=url==='/api/library'?{}:url==='/api/catalog'?{items:state.catalog}:url==='/api/topics/capture-one'?{topics:[{topic:'/rgb',count:1},{topic:'/depth',count:1},{topic:'/normals',count:1}]}:null;assert.ok(data,`No real network request: ${url}`);return {ok:true,json:async()=>data}}});
 const stubs={
  './transport.js':`export function bindRecording(source,item,{topicId}={}){globalThis.__graphTest.current={captureId:item.id,topic:source.channels.get(topicId)?.topic||'/rgb'}} export function clearRecording(){globalThis.__graphTest.current=null} export function getViewedFrame(){return globalThis.__graphTest.current} export function captureWorkspaceView(){return {captureId:globalThis.__graphTest.current?.captureId,mode:'flow'}} export function captureWorkspaceReviews(){return []} export function showRecoveredTrack(){} export function setModelNodePreview(){} export function restoreWorkspaceReviews(){} export function restoreMapMode(){}`,
  './workspace-ui.js':`export function mountWorkspaceUI(options){globalThis.__graphTest.workspace=options;return {boot:async()=>{}}}`,
  './pane-controls.js':`export function mountPaneControls(){return {capture:()=>({}),restore(){},reset(){},openMenu(){}}}`,
  './reader/scan-viewer.js':`export class IndexedMcapSource{static async open(){globalThis.__graphTest.opens++;return globalThis.__graphTest.source}}`,
  './reconstruction-ui.js':`export function showReconstruction(){}`,
  './reconstruction-run-ui.js':`export function mountReconstructionWorkerIndicator(){}`,
  './source-access-ui.js':`export function renderSourceProblem(){}`,
 };
 const hooks=registerHooks({resolve(spec,context,next){if(context.parentURL?.includes('/graph-main.js')&&stubs[spec])return {url:'data:text/javascript,'+encodeURIComponent(stubs[spec]),shortCircuit:true};return next(spec,context)}});t.after(()=>hooks.deregister());
 await import('./studio-shell.js?graph-integration');window.toast=()=>{};
 await import('./graph-main.js?graph-integration');
 document.addEventListener('studio-recording-selected',e=>events.push(e.detail));
 await document.querySelector('.source-open').click();assert.equal(state.opens,1);assert.equal(events.at(-1).capture.id,item.id);assert.equal(events.at(-1).source,source);assert.equal(window.getStudioRecordingSelection().source,source);
 const snapshot=state.workspace.capture();assert.deepEqual(snapshot.models,[],'fresh import ignores per-capture cached models, jobs and offscreen positions');assert.equal(storage.get(staleKey),staleModels,'fresh import does not overwrite legacy cache');assert.equal(snapshot.captures[0].sourceBox.x,510);assert.equal(snapshot.graph.edges.length,0,'import does not connect all topics to Weave');
 const nodes=()=>document.querySelectorAll('.card'),rgb=nodes().find(n=>n.dataset.topic==='/rgb'),collector=nodes().find(n=>n.dataset.kind==='collector');assert.ok(rgb);assert.ok(collector);const initialCluster=nodes().filter(n=>['source','topic','data-feeds'].includes(n.dataset.kind)&&!n.hidden);assert.equal(collector.offsetLeft,Math.max(...initialCluster.map(n=>n.offsetLeft+n.offsetWidth))+48,'new collector is beyond all imported visible nodes');assert.equal(collector.offsetTop,nodes().find(n=>n.dataset.kind==='source').offsetTop);const initialFit=fitCanvasBounds([...initialCluster,collector].map(n=>({x:n.offsetLeft,y:n.offsetTop,width:n.offsetWidth,height:n.offsetHeight})),{width:space.clientWidth,height:space.clientHeight});assert.equal(window.getGraphZoom(),initialFit.zoom,'import fits its new collector as well as the recording cluster');
 function portClick(port){space.dispatchEvent({type:'click',target:port,preventDefault(){},stopPropagation(){},stopImmediatePropagation(){}})}
 portClick(rgb.querySelector('[data-graph-port="out"]'));portClick(collector.querySelector('[data-graph-port="in"]'));await new Promise(resolve=>setImmediate(resolve));
 let saved=state.workspace.capture();assert.equal(saved.graph.edges.length,1);assert.deepEqual(saved.weave.sources[0].topics,['/rgb']);
 await document.querySelector('#weave-run').click();assert.deepEqual(state.exports.at(-1).recording.channels.map(c=>c.topic),['/rgb']);
 const group=nodes().find(n=>n.dataset.kind==='data-feeds');await group.querySelector('[data-toggle-feeds]').click();
 const metadata=nodes().filter(n=>['/normals','/vendor/opaque','/vendor/empty'].includes(n.dataset.topic));for(const n of metadata){assert.equal(n.hidden,false);portClick(n.querySelector('[data-graph-port="out"]'));portClick(collector.querySelector('[data-graph-port="in"]'));await new Promise(r=>setImmediate(r))}
 await document.querySelector('#weave-run').click();let exported=state.exports.at(-1).recording;assert.deepEqual(exported.channels.map(c=>c.topic),['/rgb','/normals','/vendor/opaque','/vendor/empty']);assert.equal(exported.messages.some(m=>m.topic==='/vendor/empty'),false);
 const before=await readAuditCapture(inputFile),opaqueBefore=before.messages.find(m=>m.topic==='/vendor/opaque'),opaqueAfter=exported.messages.find(m=>m.topic==='/vendor/opaque');for(const key of ['data','logTime','publishTime','sequence'])assert.deepEqual(opaqueAfter[key],opaqueBefore[key]);assert.deepEqual(exported.channels.find(c=>c.topic==='/vendor/opaque').metadata,new Map([['device','untouched']]));assert.deepEqual(Buffer.from(exported.channels.find(c=>c.topic==='/vendor/opaque').schema.data),Buffer.from(before.channels.find(c=>c.topic==='/vendor/opaque').schema.data));
 for(const topic of ['/normals','/vendor/opaque','/vendor/empty'])await document.querySelector(`[aria-label="Disconnect ${topic}"]`).click();assert.match(collector.querySelector('.collector-note').textContent,/Previous output .* inputs changed/);assert.match(document.querySelector('#weave-result').textContent,/\/vendor\/opaque/,'previous report stays visible');await document.querySelector('#weave-run').click();assert.match(collector.querySelector('.collector-note').textContent,/Verified output/);assert.deepEqual(state.exports.at(-1).recording.channels.map(c=>c.topic),['/rgb']);assert.equal(state.workspace.capture().graph.edges.length,1);

 await state.workspace.apply(JSON.parse(JSON.stringify(saved)),new Map([[item.id,item]]));assert.equal(state.workspace.capture().graph.edges.length,1);assert.equal(state.opens,2,'restoration reopens indexed source once, never per edge');
 const reopened=nodes().find(n=>n.dataset.topic==='/rgb');await reopened.querySelector('.head button').click();saved=state.workspace.capture();assert.equal(saved.graph.edges.length,0);assert.deepEqual(saved.captures[0].removedTopics,['/rgb']);
 await state.workspace.apply(saved,new Map([[item.id,item]]));assert.equal(nodes().some(n=>n.dataset.topic==='/rgb'),false);assert.deepEqual(state.workspace.capture().graph.edges,[]);
 const depth=nodes().find(n=>n.dataset.topic==='/depth');await depth.querySelector('.body button').click();const model=nodes().find(n=>n.dataset.kind==='model');assert.ok(model.querySelector('[data-nn-run]').disabled);assert.equal(state.workspace.capture().graph.edges[0].to.port,'depth-reference');const collectorBefore=nodes().filter(n=>n.dataset.kind==='collector').map(n=>[n.offsetLeft,n.offsetTop]);const assertClear=n=>{for(const other of nodes().filter(x=>x!==n&&!x.hidden))assert.ok(n.offsetLeft+n.offsetWidth+24<=other.offsetLeft||n.offsetLeft>=other.offsetLeft+other.offsetWidth+24||n.offsetTop+n.offsetHeight+24<=other.offsetTop||n.offsetTop>=other.offsetTop+other.offsetHeight+24,'new model avoids '+other.dataset.kind)};assertClear(model);const duplicate=await model.querySelector('[data-nn-duplicate]').click();assertClear(duplicate.node);assert.deepEqual(nodes().filter(n=>n.dataset.kind==='collector').map(n=>[n.offsetLeft,n.offsetTop]),collectorBefore,'collector stays put');await duplicate.node.querySelector('.head button').click();
 const withModel=state.workspace.capture();await state.workspace.apply(withModel,new Map([[item.id,item]]));const restoredModel=state.workspace.capture();assert.equal(restoredModel.models.length,1,'explicit workspace restores its NN');assert.equal(restoredModel.models[0].nodeId,withModel.models[0].nodeId);assert.deepEqual(restoredModel.graph.edges,withModel.graph.edges);
 const previews=[];document.addEventListener('studio-slam-preview',e=>previews.push(e.detail));const record=nodes().find(n=>n.dataset.kind==='source');await record.querySelectorAll('button').find(n=>n.textContent==='SLAM preview').click();assert.equal(previews.at(-1).source,source);assert.equal(previews.at(-1).capture.id,item.id);const slam=nodes().find(n=>n.dataset.kind==='slam-preview');assert.ok(slam);assertClear(slam);
 const existingBoxes=nodes().map(n=>[n,n.offsetLeft,n.offsetTop]),depthAfterRestore=nodes().find(n=>n.dataset.topic==='/depth');await depthAfterRestore.querySelectorAll('button').find(n=>n.textContent==='SLAM').click();const secondSlam=nodes().filter(n=>n.dataset.kind==='slam-preview').at(-1);assert.notEqual(secondSlam,slam);assertClear(secondSlam);for(const [n,x,y]of existingBoxes){assert.equal(n.offsetLeft,x);assert.equal(n.offsetTop,y)}
 const slamFit=fitCanvasBounds([...nodes().filter(n=>['source','topic','data-feeds','model','collector'].includes(n.dataset.kind)&&!n.hidden),secondSlam].map(n=>({x:n.offsetLeft,y:n.offsetTop,width:n.offsetWidth,height:n.offsetHeight})),{width:space.clientWidth,height:space.clientHeight});assert.equal(window.getGraphZoom(),slamFit.zoom,'new preview joins its recording fit');
 // Explicit saved positions, even overlapping ones, are restored unchanged.
 slam.style.left=depthAfterRestore.offsetLeft+'px';slam.style.top=depthAfterRestore.offsetTop+'px';const slamSaved=state.workspace.capture();await state.workspace.apply(slamSaved,new Map([[item.id,item]]));assert.deepEqual(state.workspace.capture().graph,slamSaved.graph);assert.deepEqual(state.workspace.capture().collector,slamSaved.collector);const opensBeforeCancel=state.opens;
 await document.querySelector('[data-panel="Notes"]').click();const note=nodes().find(n=>n.dataset.kind==='notes');assert.equal(note.offsetLeft,(space.scrollLeft+space.clientWidth/2)/window.getGraphZoom()-window.getGraphOrigin().x-note.offsetWidth/2);assert.equal(note.offsetTop,(space.scrollTop+space.clientHeight/2)/window.getGraphZoom()-window.getGraphOrigin().y-note.offsetHeight/2);
 const positions=nodes().map(n=>[n,n.offsetLeft,n.offsetTop]);space.clientWidth=618;space.clientHeight=218;
 const remoteNote=window.panel('Notes');remoteNote.style.left='80px';remoteNote.style.top='1022px';remoteNote.offsetHeight=200;
 await document.querySelector('#fit-graph').click();assert.ok(window.getGraphZoom()<.35,'toolbar permits fit below former 35% floor');
 const fitBoxes=nodes().filter(n=>!n.hidden).map(n=>({x:n.offsetLeft,y:n.offsetTop,width:n.offsetWidth,height:n.offsetHeight}));const expectedFit=fitCanvasBounds(fitBoxes,{width:618,height:218});assert.equal(window.getGraphZoom(),expectedFit.zoom);assert.equal(space.scrollTop,expectedFit.scrollTop);assert.deepEqual(window.getGraphOrigin(),expectedFit.origin);for(const [n,x,y]of positions){assert.equal(n.offsetLeft,x);assert.equal(n.offsetTop,y)}
 const imported=nodes().filter(n=>['source','topic','data-feeds'].includes(n.dataset.kind)&&!n.hidden);window.fitGraphNodes(imported);assert.ok(window.getGraphZoom()>expectedFit.zoom,'import cluster ignores unrelated distant note');
 const fitSaved=state.workspace.capture();assert.equal(fitSaved.canvas.zoom,window.getGraphZoom());assert.deepEqual(fitSaved.canvas.origin,window.getGraphOrigin());
 // Use the real cloud controller and real progress panel with deferred HTTP
 // fixtures: cancellation status must survive both creation and server ack.
 state.catalog=[{...item,id:'remote',provider:'s3',name:'remote.mcap'}];await document.querySelector('#source-refresh').click();const pending=document.querySelector('.source-open').click();await new Promise(r=>setImmediate(r));
 const panel=document.querySelector('.capture-import-progress');assert.equal(panel.dataset.phase,'preparing');await panel.querySelector('button').click();assert.equal(panel.dataset.phase,'cancelling');assert.equal(document.querySelector('#source-import-progress').textContent.includes('Dismiss import status'),false);
 const importId='00000000-0000-0000-0000-000000000001';state.startCloud({id:importId,state:'processing',phase:'downloading',receivedBytes:0,totalBytes:null,fraction:null,etaSeconds:null});await new Promise(r=>setImmediate(r));assert.equal(state.cancelRequested,true);assert.equal(panel.isConnected,true);assert.equal(document.querySelector('#source-import-progress').textContent.includes('Dismiss import status'),false);
 state.acknowledgeCancel({id:importId,state:'cancelled',phase:'cancelled',terminal:true,receivedBytes:0,totalBytes:null,fraction:null,etaSeconds:null});await pending;assert.equal(panel.dataset.phase,'cancelled');assert.equal(document.querySelector('#source-import-progress').textContent.includes('Dismiss import status'),true);assert.equal(state.opens,opensBeforeCancel,'cancelled cloud import never decodes an indexed source');
 const existingCollector=nodes().find(n=>n.dataset.kind==='collector');existingCollector.style.left='1777px';existingCollector.style.top='888px';state.catalog=[{...item,id:'capture-two',name:'two.mcap'}];await document.querySelector('#source-refresh').click();await document.querySelector('.source-open').click();assert.equal(existingCollector.offsetLeft,1777);assert.equal(existingCollector.offsetTop,888,'second import preserves manually positioned collector');assert.equal(nodes().filter(n=>n.dataset.kind==='collector').length,1);
});


test('fit uses actual 618x218 viewport, translates origin and centers without rewriting node boxes',()=>{
 for(const boxes of [
  [{x:0,y:1022,width:310,height:120}],
  [{x:20,y:20,width:260,height:160},{x:330,y:1022,width:350,height:200}],
  [{x:0,y:0,width:100,height:50}],
  [{x:50000,y:60000,width:310,height:150}],
 ]){
  const before=structuredClone(boxes),fit=fitCanvasBounds(boxes,{width:618,height:218});
  const left=Math.min(...boxes.map(b=>b.x)),right=Math.max(...boxes.map(b=>b.x+b.width)),top=Math.min(...boxes.map(b=>b.y)),bottom=Math.max(...boxes.map(b=>b.y+b.height));
  const screen=(x,y)=>[(x+fit.origin.x)*fit.zoom-fit.scrollLeft,(y+fit.origin.y)*fit.zoom-fit.scrollTop];
  assert.ok(Math.abs(screen((left+right)/2,(top+bottom)/2)[0]-309)<1e-8);assert.ok(Math.abs(screen((left+right)/2,(top+bottom)/2)[1]-109)<1e-8);
  assert.ok(screen(left,top)[0]>=16-1e-8&&screen(left,top)[1]>=16-1e-8);assert.ok(screen(right,bottom)[0]<=602+1e-8&&screen(right,bottom)[1]<=202+1e-8);assert.deepEqual(boxes,before);
 }
 assert.equal(fitCanvasBounds([{x:0,y:1022,width:310,height:120}],{width:618,height:218}).zoom,1,'absolute y does not shrink a compact cluster');
 assert.equal(fitCanvasBounds([],{width:618,height:218}),null);assert.equal(fitCanvasBounds([{x:0,y:0,width:100,height:50}],{width:0,height:218}),null);
});
test('camera padding is accounted for in new node placement and group movement',t=>{
 assert.deepEqual(visibleCanvasPoint({scrollLeft:0,scrollTop:0,width:618,height:218,zoom:.2,originX:100,originY:20}),{x:1315,y:445});
 const h=gestureFixture(t,{zoom:.2}),a=h.card(20,20);h.plane.getBoundingClientRect=()=>({left:100,top:80});h.controller.select(a.c);h.emit('pointerdown',a.h,105,85);h.emit('pointermove',a.h,125,95);h.emit('pointerup',a.h,125,95);assert.equal(a.c.offsetLeft,120);assert.equal(a.c.offsetTop,70);
});

test('independent NN controls drive real Weaver exports; disconnect preserves independent derived-topic edges',async t=>{
 const root=fs.mkdtempSync(path.join(os.tmpdir(),'graph-nn-weave-audit-'));t.after(()=>fs.rmSync(root,{recursive:true,force:true}));
 const document=testDocument(),mode=document.createElement('div');mode.className='workspace-mode';document.body.append(mode);
 const raw={id:'raw',kind:'mcap',name:'raw.mcap',path:path.join(root,'raw.mcap'),bytes:100};await writeAuditCapture(raw.path,['/rgb','/vendor/opaque']);
 const catalog=new Map([[raw.id,raw]]),requests=[],exports=[],storage=new Map();
 install(t,{document,window:{toast(){}},Option:function(text,value){const e=document.createElement('option');e.textContent=text;e.value=value;return e},localStorage:{setItem:(k,v)=>storage.set(k,v),getItem:k=>storage.get(k)||null},fetch:async(url,options)=>{
  if(url.startsWith('/api/topics/'))return {ok:true,json:async()=>describeRecording(catalog.get(url.slice('/api/topics/'.length)).path)};
  if(url==='/api/model-nodes/runs'){
   // Authored completed-job fixture only; inference is not executed. The real
   // node request/connection controls and real MCAP Weaver are exercised.
   const request=JSON.parse(options.body),id=crypto.randomUUID(),output={id:'model-'+id,kind:'mcap',name:'model.mcap',path:path.join(root,id+'.mcap'),bytes:100};requests.push(request);await writeAuditCapture(output.path,[request.outputTopic]);catalog.set(output.id,output);
   return {ok:true,json:async()=>({id,state:'done',request,output,result:{frameCount:1,frames:[],model:{device:'fixture'}}})};
  }
  assert.equal(url,'/api/weave');const request=JSON.parse(options.body);assert.deepEqual(request.replacements,[]);const out=path.join(root,'export-'+exports.length+'.mcap');const result=await weaveTopics({...request,sources:request.sources.map(s=>({...catalog.get(s.id),...s})),out});exports.push(await readAuditCapture(out));return {ok:true,json:async()=>({state:'done',result,output:{url:'/test-only/export.mcap',bytes:result.bytes}})};
 }});
 const weave=mountWeave({onOpen(){},onChoose(){}});await weave.add(raw,[],{quiet:true});weave.setTopicConnections([{captureId:'raw',topics:['/vendor/opaque']}]);
 const collector=document.createElement('aside');document.body.append(collector);const topic=document.createElement('section');topic.dataset.rgbInput='true';const record={item:raw,x:0,nodes:new Set(),topics:new Map([['/rgb',topic]])};
 const model=mountModelNodes({card(_title,_text,x,y){const n=document.createElement('section');n.style.left=x+'px';n.style.top=y+'px';n.innerHTML='<header class="head"><b></b><button>Close</button></header><section class="body"></section>';document.body.append(n);return n},connect:()=>({style:{},disconnect(){this.disconnected=true}}),redraw(){},ensureCollector:()=>collector,weave,viewTopic(){},viewResult(){},getViewedFrame:()=>null});
 const a=model.add(record,'/rgb',{open:false,config:{adapter:'depth-anything',output:'depth',imgsz:512}}),b=await a.node.querySelector('[data-nn-duplicate]').click();b.config.imgsz=640;b.config.startSec=3;b.config.onnx.mean[0]=.25;
 await a.node.querySelector('[data-nn-run]').click();await b.node.querySelector('[data-nn-run]').click();
 assert.equal(requests.length,2);assert.notEqual(requests[0].nodeId,requests[1].nodeId);assert.notEqual(requests[0].outputTopic,requests[1].outputTopic);assert.deepEqual(requests.map(r=>[r.captureId,r.topic,r.imgsz,r.startSec]),[['raw','/rgb',512,0],['raw','/rgb',640,3]]);assert.equal(a.config.onnx.mean[0],0);assert.notEqual(a.job.id,b.job.id);
 await a.node.querySelector('.nn-output-port').click();await model.connectOutput(b.config.nodeId);assert.equal(a.connected,true);assert.equal(b.connected,true);await document.querySelector('#weave-run').click();
 const names=()=>exports.at(-1).channels.map(c=>c.topic).sort();assert.deepEqual(names(),['/vendor/opaque',a.config.outputTopic,b.config.outputTopic].sort());assert.equal(exports.at(-1).messages.length,3);
 weave.setTopicConnections([{captureId:'raw',topics:['/vendor/opaque']},{captureId:a.job.output.id,topics:[a.config.outputTopic]}]);await a.node.querySelector('[data-nn-connect]').click();assert.equal(a.connected,false);assert.equal(b.connected,true);await document.querySelector('#weave-run').click();assert.deepEqual(names(),['/vendor/opaque',a.config.outputTopic,b.config.outputTopic].sort(),'independent topic edge keeps the first artifact included');
 weave.setTopicConnections([{captureId:'raw',topics:['/vendor/opaque']}]);await document.querySelector('#weave-run').click();assert.deepEqual(names(),['/vendor/opaque',b.config.outputTopic].sort(),'disconnecting the last edge removes only its topic from actual MCAP');
 await b.node.querySelector('[data-nn-connect]').click();await document.querySelector('#weave-run').click();assert.deepEqual(names(),['/vendor/opaque']);assert.equal(record.topics.has('/rgb'),true);assert.equal((await readAuditCapture(raw.path)).messages.length,2,'input recording stays unchanged');
});
