import test from 'node:test';
import assert from 'node:assert/strict';
import {revisionGate,samePreviewSelection,latestFrameQueue} from './viewer-rail-state.js';

const deferred=()=>{let resolve,reject;const promise=new Promise((a,b)=>{resolve=a;reject=b});return {promise,resolve,reject}};
test('cancel then restart does not let the old overview render or stop its replacement',async()=>{
  const gate=revisionGate(),a=deferred(),b=deferred(),drawn=[];let running;
  const run=async(id,wait)=>{const owns=gate.begin();running=id;try{await wait;if(owns())drawn.push(id)}finally{if(owns())running=null}};
  const old=run('old',a.promise);gate.cancel();const next=run('new',b.promise);
  a.resolve();await old;assert.deepEqual(drawn,[]);assert.equal(running,'new');
  b.resolve();await next;assert.deepEqual(drawn,['new']);assert.equal(running,null);
});
test('result discovery ignores slower old refreshes and capture invalidation',async()=>{
  const gate=revisionGate(),a=deferred(),b=deferred();let choices=[];
  const refresh=async(wait)=>{const owns=gate.begin();const result=await wait;if(owns())choices=result};
  const old=refresh(a.promise),next=refresh(b.promise);b.resolve(['new']);await next;a.resolve(['old']);await old;assert.deepEqual(choices,['new']);
  const pending=deferred(),task=refresh(pending.promise);gate.cancel();pending.resolve(['other capture']);await task;assert.deepEqual(choices,['new']);
});
test('same capture with a different depth camera or reader is a new preview selection',()=>{
  const source={},a={captureId:'rig',topic:'/cameraA/depth',source};
  assert.equal(samePreviewSelection(a,{...a}),true);
  assert.equal(samePreviewSelection(a,{...a,topic:'/cameraB/depth'}),false);
  assert.equal(samePreviewSelection(a,{...a,source:{}}),false);
  assert.equal(samePreviewSelection(null,a),false);
});
test('scrubbing bounds expensive loads to active plus latest, resolving dropped work honestly',async()=>{
  const first=deferred(),calls=[],queue=latestFrameQueue(async value=>{calls.push(value);if(value===1)await first.promise});
  const one=queue(1),two=queue(2),three=queue(3);
  assert.equal(await two,false);assert.deepEqual(calls,[1]);first.resolve();assert.equal(await one,true);assert.equal(await three,true);assert.deepEqual(calls,[1,3]);
});
test('a failed frame does not wedge the queue',async()=>{
  const queue=latestFrameQueue(async value=>{if(value===1)throw Error('bad depth')});
  await assert.rejects(queue(1),/bad depth/);assert.equal(await queue(2),true);
});
