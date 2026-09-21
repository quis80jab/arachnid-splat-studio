import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import {APP} from './weave.mjs';
import {openRecoverySource,recoveryImage} from './recovery-inputs.mjs';
import {sampleIndices,recoveryGate} from './recover-pose.mjs';
import {encodePng} from './tools/rig_bag_sample.mjs';
const {buildBag}=await import(pathToFileURL(path.join(APP,'test/fixtures/make-bag.mjs')));
const {bufferSource}=await import(pathToFileURL(path.join(APP,'lib/rosbag.mjs')));
test('RGBA/BGRA support preserves source hash and removes padded rows exactly',()=>{
  const data=Buffer.from([1,2,3,4,99,5,6,7,8,99]);
  for(const encoding of ['bgra8','rgba8']){
    const image=recoveryImage({width:1,height:2,encoding,step:5,data});
    assert.deepEqual([...image.input],[1,2,3,4,5,6,7,8]);assert.ok(image.args.includes(encoding.slice(0,-1)));
    assert.equal(image.sourceColorPayloadSha256,createHash('sha256').update(data).digest('hex'));
  }
});
test('compressed source dimensions come from actual pixels; malformed and depth inputs refuse',()=>{
  const png=encodePng({width:2,height:2,data:Buffer.alloc(12,12)});
  const r=recoveryImage({encoding:'png',data:png});assert.equal(r.width,2);assert.equal(r.height,2);assert.deepEqual(r.input,png);
  assert.throws(()=>recoveryImage({encoding:'png',width:3,height:2,data:png}),/disagree/);
  assert.throws(()=>recoveryImage({encoding:'16UC1',width:1,height:1,data:Buffer.alloc(2)}),/color/);
  assert.throws(()=>recoveryImage({encoding:'rgb8',width:2,height:2,step:5,data:Buffer.alloc(12)}),/stride/);
});
test('actual ROS bag decoder supplies native frames and exact record timestamps',async()=>{
  const source=await openRecoverySource({file:bufferSource(buildBag()),kind:'bag',topic:'/device_0/sensor_1/Color_0/image/data'});
  assert.equal(source.count,2);assert.equal(source.camera,null);
  const selected=[];for await(const row of source.selected(new Set([1,0])))selected.push(row);
  assert.deepEqual(selected.map(r=>r.sourceOrdinal),[1,0]);assert.deepEqual(selected.map(r=>r.logTime),['1700000002000000000','1700000000000000000']);
  assert.equal(selected[0].publishTime,selected[0].logTime);assert.equal(recoveryImage(selected[0].decoded).input.length,24);await source.close();
});
test('cancelled bag reads and non-image topics refuse',async()=>{
  const controller=new AbortController();controller.abort();
  await assert.rejects(openRecoverySource({kind:'bag',signal:controller.signal}));
  await assert.rejects(openRecoverySource({file:bufferSource(buildBag()),kind:'bag',topic:'/device_0/sensor_0/Depth_0/image/metadata'}),/color image/);
});
test('sampling includes first and last frames and gates retain recovery thresholds',()=>{
  const selected=[...sampleIndices(966,32)];assert.equal(selected.length,32);assert.equal(selected[0],0);assert.equal(selected.at(-1),965);
  assert.throws(()=>sampleIndices(7,8),/eight/);
  assert.equal(recoveryGate({extracted:32,registered:28,points:100,meanReprojPx:.5}).pass,false);
  assert.equal(recoveryGate({extracted:32,registered:32,points:100,meanReprojPx:.5}).pass,true);
});
