import test from 'node:test';
import assert from 'node:assert/strict';
import {createLocalPreview} from './local-lichtfeld-ui.js';
const description={capabilities:{available:true,training:false},cameras:[{name:'0001.png'},{name:'0002.png'}],defaultImageName:'0002.png'};
const json=value=>({ok:true,json:async()=>value});
const png=()=>({ok:true,headers:new Headers({'content-type':'image/png'}),blob:async()=>new Blob(['actual-test-bytes'])});
const deferred=()=>{let resolve;const promise=new Promise(r=>resolve=r);return {promise,resolve}};
function harness(fetchImpl){const revoked=[],created=[],changes=[];const controller=createLocalPreview({runId:'tank-run',fetchImpl,onChange:s=>changes.push(s),createURL:blob=>{created.push(blob);return 'blob:'+created.length},revokeURL:u=>revoked.push(u)});return {controller,revoked,created,changes}}

test('availability check does not start GPU work and selects the recorded default',async()=>{
 const calls=[],{controller}=harness(async(u,o)=>{calls.push([u,o]);return json(description)});
 await controller.load();assert.equal(controller.getState().selected,'0002.png');assert.equal(controller.getState().phase,'idle');
 assert.equal(calls.length,1);assert.equal(calls[0][1].method,undefined);
});
test('render sends only camera identity and displays a PNG belonging to that run',async()=>{
 const calls=[],{controller}=harness(async(u,o)=>{calls.push([u,o]);return o.method?png():json(description)});
 await controller.load();await controller.render();assert.equal(controller.getState().phase,'rendered');assert.equal(controller.getState().imageUrl,'blob:1');
 assert.equal(calls[1][0],'/api/lichtfeld/runs/tank-run/local-preview');assert.deepEqual(JSON.parse(calls[1][1].body),{imageName:'0002.png'});
 assert.equal(calls[1][1].headers['Content-Type'],'application/json');
});
test('changing camera revokes the previous image instead of labeling it as a new view',async()=>{
 const {controller,revoked}=harness(async(u,o)=>o.method?png():json(description));await controller.load();await controller.render();
 controller.select('0001.png');assert.equal(controller.getState().imageUrl,null);assert.equal(controller.getState().phase,'idle');assert.deepEqual(revoked,['blob:1']);
 controller.select('../not-a-camera');assert.equal(controller.getState().selected,'0001.png');
});
test('a late render after camera change cannot replace the current view',async()=>{
 const pending=deferred(),{controller,created}=harness(async(u,o)=>o.method?pending.promise:json(description));
 await controller.load();const rendering=controller.render();controller.select('0001.png');pending.resolve(png());await rendering;
 assert.equal(controller.getState().imageUrl,null);assert.equal(controller.getState().selected,'0001.png');assert.equal(created.length,0);
});
test('dispose aborts pending work and rejects stale replies without creating a blob',async()=>{
 const pending=deferred();let signal;const {controller,created}=harness(async(u,o)=>{if(o.method){signal=o.signal;return pending.promise}return json(description)});
 await controller.load();const rendering=controller.render();controller.dispose();assert.equal(signal.aborted,true);pending.resolve(png());await rendering;assert.equal(created.length,0);
});
test('renderer refusal is visible and clears a previous render before retry',async()=>{
 let requests=0;const {controller,revoked}=harness(async(u,o)=>!o.method?json(description):++requests===1?png():{ok:false,status:409,json:async()=>({error:'Renderer is busy'})});
 await controller.load();await controller.render();await controller.render();assert.equal(controller.getState().phase,'error');assert.match(controller.getState().message,/busy/);assert.equal(controller.getState().imageUrl,null);assert.deepEqual(revoked,['blob:1']);
});
test('JSON or an empty output cannot appear as a successful local image',async()=>{
 for(const response of [json({status:'success'}),{...png(),blob:async()=>new Blob([])}]){
  response.headers ||= new Headers({'content-type':'application/json'});
  const {controller}=harness(async(u,o)=>o.method?response:json(description));await controller.load();await controller.render();assert.equal(controller.getState().phase,'error');assert.equal(controller.getState().imageUrl,null);
 }
});
test('unavailable build disables work and reports the server explanation',async()=>{
 let calls=0;const {controller}=harness(async()=>{calls++;return json({...description,capabilities:{available:false,reason:'Install the Mac preview'}})});
 await controller.load();await controller.render();await controller.open();assert.equal(calls,1);assert.equal(controller.getState().phase,'unavailable');assert.match(controller.getState().message,/Install/);
});
test('native opening requires confirmation from server and does not manufacture a render',async()=>{
 for(const status of ['opened','failed']){
  const {controller}=harness(async(u,o)=>o.method?json({status}):json(description));await controller.load();await controller.open();
  assert.equal(controller.getState().phase,status==='opened'?'opened':'error');assert.equal(controller.getState().imageUrl,null);
 }
});
test('duplicate click during render issues only one POST',async()=>{
 const pending=deferred();let posts=0;const {controller}=harness(async(u,o)=>{if(o.method){posts++;return pending.promise}return json(description)});
 await controller.load();const running=controller.render();await controller.render();await controller.open();assert.equal(posts,1);pending.resolve(png());await running;
});
