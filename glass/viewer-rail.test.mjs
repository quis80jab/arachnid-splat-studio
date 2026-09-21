import test from 'node:test';
import assert from 'node:assert/strict';
import {railLayout,splatChoices,splatViewerURL} from './viewer-rail-state.js';
import {normalizeDepth,previewPose,previewChannels,createSlamSource,pointBounds} from './slam-preview-data.js';

test('rail stays within its usable bounds and persists collapsed state',()=>{
  assert.deepEqual(railLayout({width:900,split:1,hidden:true},1280),{width:720,split:.75,hidden:true});
  assert.equal(railLayout({width:-5},1280).width,260);
});
test('only verified completed Apple artifacts are offered in SuperSplat',()=>{
  const runs=[{id:'tank',status:'success',artifacts:[{path:'train/scene.ply'}]}];
  const job={id:'apple-123',runId:'tank',status:'experimental-complete',artifactVerified:true,iterations:100,artifacts:{trainedPLY:{bytes:200,verified:true,sha256:'a'.repeat(64),url:'/api/lichtfeld/apple/jobs/apple-123?artifact=trainedPLY'}}};
  assert.equal(splatChoices(runs,[job]).length,2);
  assert.equal(splatChoices(runs,[{...job,status:'failed'}]).length,1);
  assert.equal(splatChoices(runs,[{...job,artifacts:{trainedPLY:{...job.artifacts.trainedPLY,url:'https://example.com/bad.ply'}}}]).length,1);
  assert.throws(()=>splatViewerURL('https://example.com/a.ply','tank'),/Studio artifact/);
});
test('Z16 normalization removes padding and converts big endian before deprojection',()=>{
  const d=normalizeDepth({width:2,height:2,encoding:'16UC1',step:6,is_bigendian:true,data:Uint8Array.from([0,1,0,2,99,99,0,3,0,4]),depth_scale_m:.002});
  assert.deepEqual([...d.data],[1,0,2,0,3,0,4,0]);assert.equal(d.depthScaleM,.002);
  assert.throws(()=>normalizeDepth({...d,data:new Uint8Array(2)}),/Incomplete/);
  assert.throws(()=>normalizeDepth({...d,encoding:'32FC1'}),/validated metric/);
});
test('invalid poses never become world-frame geometry',()=>{
  assert.equal(previewPose({translation:{x:0,y:0,z:0},rotation:{x:0,y:0,z:0,w:0}},10),null);
  assert.equal(previewPose({tx:1,ty:2,tz:3,qx:0,qy:0,qz:0,qw:1},10).tx,1);
});
function source(){
  const defs=[['/d455/depth','arachnid.sensor.DepthImage'],['/d455/depth/camera_info','arachnid.sensor.CameraInfo'],['/d455/color','arachnid.sensor.ColorImage'],['/arkit/pose','arachnid.geometry.PoseStamped']];
  const s={channels:new Map(),schemas:new Map(),chanTimeline:new Map(),calls:[]};
  defs.forEach(([topic,name],id)=>{s.channels.set(id,{topic,schemaId:id,messageEncoding:'json'});s.schemas.set(id,{name});s.chanTimeline.set(id,[{t:1000000000n},{t:2000000000n}]);});
  s.indexedMessage=async(id,index)=>{s.calls.push([id,index]);return {timeMs:(index+1)*1000,decoded:[
    {width:2,height:2,encoding:'16UC1',data:Uint8Array.from([232,3,232,3,232,3,232,3])},
    {width:2,height:2,fx:2,fy:2,cx:.5,cy:.5},
    {width:2,height:2,encoding:'rgb8',data:new Uint8Array(12).fill(100)},
    {translation:{x:index,y:0,z:0},rotation:{x:0,y:0,z:0,w:1}},
  ][id]};};return s;
}
test('indexed SLAM loads matching frames only and uses native pose and RGB',async()=>{
  const s=source(),v=await createSlamSource({id:'real'},{source:s});
  assert.deepEqual(s.calls,[[1,0]]);assert.equal(v.atTime(1800),1);
  const f=await v.frame(1);assert.equal(f.pose.tx,1);assert.equal(f.hasColor,true);
  const points=f.viewer.pointsForRenderer(0,{world:true,colorSource:'rgb',near:.1,far:2,maxPoints:10});
  assert.equal(points.length,4);assert.deepEqual(points[0].slice(3),[100,100,100]);
  assert.ok(points[0][0]>.5);const n=s.calls.length;await v.frame(1);assert.equal(s.calls.length,n);
});
test('channel routing does not mistake static sensor transforms for poses',()=>{
  const s=source();s.channels.get(3).topic='/d455/tf/1';s.schemas.get(3).name='geometry_msgs/Transform';
  assert.equal(previewChannels(s).pose,undefined);
  s.channels.delete(1);assert.throws(()=>previewChannels(s),/CameraInfo/);
});
test('stale color and poses are excluded from the measured frame',async()=>{
  const s=source();s.chanTimeline.set(2,[{t:10000000000n}]);s.chanTimeline.set(3,[{t:10000000000n}]);
  const v=await createSlamSource({id:'real'},{source:s}),f=await v.frame(0);
  assert.equal(f.hasColor,false);assert.equal(f.pose,null);
});
test('point bounds can fit translated geometry without changing it',()=>{
  const p=[[100,3,50],[102,5,54]],b=pointBounds(p);assert.deepEqual(b.center,[101,4,52]);assert.equal(pointBounds([]),null);
});

import {accumulationSummary,accumulationOptions,ACCUM_BUDGETS} from './viewer-rail-state.js';
test('accumulation options fall back to the defaults for unknown values',()=>{
  assert.deepEqual(accumulationOptions({budget:'800000',voxel:'0.05'}),{budget:800000,voxel:.05});
  assert.deepEqual(accumulationOptions({budget:123,voxel:'x'}),{budget:400000,voxel:.02});
  assert.deepEqual(accumulationOptions(),{budget:400000,voxel:.02});assert.ok(ACCUM_BUDGETS.includes(400000));
});
test('accumulation summary states frames, points, skips and drops honestly',()=>{
  assert.equal(accumulationSummary(null,{mode:'unavailable',reason:'No pose stream'}),'Accumulation unavailable · No pose stream');
  assert.equal(accumulationSummary(null,{mode:'native-ordinal'}),'Not accumulating');
  const base={running:false,paused:false,done:false,cancelled:false,error:null,frames:0,posed:0,skipped:0,points:0,duplicates:0,dropped:0,budget:400000,total:105};
  assert.equal(accumulationSummary(base),'Ready to accumulate · 0/105 frames · 0 pts');
  assert.equal(accumulationSummary({...base,running:true,frames:12,posed:11,skipped:1,points:34567,duplicates:20}),'Accumulating · 12/105 frames · 34,567 pts · 1 skipped · no pose · 20 voxel dups');
  assert.equal(accumulationSummary({...base,running:true,paused:true,frames:3,posed:3,points:9}),'Paused · 3/105 frames · 9 pts');
  assert.equal(accumulationSummary({...base,done:true,frames:105,posed:105,points:400000,dropped:56747}),'Accumulated · 105/105 frames · 400,000 pts · 56,747 dropped · budget 400,000');
  assert.equal(accumulationSummary({...base,cancelled:true,frames:40,posed:40,points:5}),'Stopped · 40/105 frames · 5 pts');
  assert.equal(accumulationSummary({...base,done:true,frames:105,skipped:105}),'No frame had a usable pose · 105/105 frames · 0 pts · 105 skipped · no pose');
  assert.equal(accumulationSummary({...base,error:'boom',frames:2}),'Accumulation failed · boom · 2/105 frames · 0 pts');
});
