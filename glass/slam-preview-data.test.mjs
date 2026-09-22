import test from 'node:test';
import assert from 'node:assert/strict';
import {createSlamSource,previewChannels} from './slam-preview-data.js';
import {BagSource} from './bag-source.js';
import {decodeMcapCameraInfo} from './reader/scan-viewer.js';

// Tiny authored frames / transport fixtures, not real recordings. No HTTP,
// bitmap decoder, DOM or renderer initialization is used by these tests.
const intrinsics={width:2,height:1,fx:2,fy:2,cx:0,cy:0};
const depth=()=>({width:2,height:1,encoding:'16UC1',data:Uint8Array.of(232,3,232,3)});
const pose=x=>({translation:{x,y:0,z:0},rotation:{x:0,y:0,z:0,w:1}});
const ns=ms=>BigInt(Math.round(ms*1e6));
const gate=()=>{let release;const promise=new Promise(r=>release=r);return {promise,release}};
const flush=async()=>{for(let i=0;i<6;i++)await Promise.resolve()};
function fixture({count=2,info=intrinsics,colors=false,poseTimes=null}={}){
  const rows=[['/cam/depth/image_raw','arachnid.sensor.DepthImage'],['/cam/depth/camera_info','arachnid.sensor.CameraInfo']];
  if(colors)rows.push(['/cam/color','arachnid.sensor.ColorImage']);
  if(poseTimes)rows.push(['/cam/pose','arachnid.geometry.PoseStamped']);
  const s={channels:new Map(),schemas:new Map(),chanTimeline:new Map(),calls:[]};
  rows.forEach(([topic,name],id)=>{
    s.channels.set(id,{topic,schemaId:id,messageEncoding:'json'});s.schemas.set(id,{name});
    s.chanTimeline.set(id,(topic.endsWith('/pose')?poseTimes:Array.from({length:count},(_,i)=>(i+1)*1000)).map(t=>({t:ns(t)})));
  });
  s.indexedMessage=async(id,index)=>{
    s.calls.push([id,index]);const topic=s.channels.get(id).topic;
    return {timeMs:Number(s.chanTimeline.get(id)[index].t)/1e6,decoded:id===0?depth():id===1?info:
      topic.endsWith('/pose')?pose(10*(index+1)):{width:2,height:1,encoding:'rgb8',data:Uint8Array.of(1,2,3,4,5,6)}};
  };
  return s;
}
function addInfo(s,id,topic){s.channels.set(id,{topic,schemaId:1,messageEncoding:'json'})}

function addColor(s,id,topic){s.channels.set(id,{topic,schemaId:2,messageEncoding:'json'});s.chanTimeline.set(id,s.chanTimeline.get(0))}
async function expectHeatmap(s){
  assert.equal(previewChannels(s).color,undefined);
  const v=await createSlamSource({id:'color-association'},{source:s}),f=await v.frame(0);
  assert.equal(f.hasColor,false);assert.equal(f.colorGap,null);assert.equal(s.calls.some(([id])=>id>=2),false);
  const rgbFallback=f.viewer.pointsForRenderer(0,{colorSource:'rgb',maxPoints:10});
  assert.equal(rgbFallback.length,2);assert.deepEqual(rgbFallback,f.viewer.pointsForRenderer(0,{colorSource:'heatmap',maxPoints:10}));
}
test('one foreign RGB camera uses heatmap without reading foreign payload',async()=>{
  const s=fixture({colors:true});s.channels.get(0).topic='/cameraB/depth/image_raw';s.channels.get(1).topic='/cameraB/depth/camera_info';s.channels.get(2).topic='/cameraA/color/image_raw';
  await expectHeatmap(s);
});
test('two ambiguous same-camera RGB streams use heatmap, not first color/rgb',async()=>{
  const s=fixture({colors:true});addColor(s,3,'/cam/rgb/image_rect');await expectHeatmap(s);
});
test('duplicate RGB channels in one family are ambiguous even with identical topic names',async()=>{
  const s=fixture({colors:true});addColor(s,3,'/cam/color');await expectHeatmap(s);
});
test('one same-camera RGB wins over an earlier foreign RGB without reading the foreign stream',async()=>{
  const s=fixture({colors:true});s.channels.get(2).topic='/foreign/color';addColor(s,3,'/cam/color/image_raw');
  assert.equal(previewChannels(s).color.id,3);const v=await createSlamSource({id:'own-camera'},{source:s}),f=await v.frame(0);
  assert.equal(f.hasColor,true);assert.deepEqual(s.calls,[[1,0],[0,0],[3,0]]);
  assert.deepEqual(f.viewer.pointsForRenderer(0,{colorSource:'rgb',maxPoints:10}).map(p=>p.slice(3)),[[1,2,3],[4,5,6]]);
});
for(const topic of ['/camera/color','/cam2/color','/cam/unknown/image_raw','/color']){
  test('unknown or prefix-only RGB association uses heatmap: '+topic,async()=>{
    const s=fixture({colors:true});s.channels.get(2).topic=topic;await expectHeatmap(s);
  });
}
test('single D455 tank topic profile preserves RGB bytes',async()=>{
  const s=fixture({colors:true});s.channels.get(0).topic='/d455/depth';s.channels.get(1).topic='/d455/depth/camera_info';s.channels.get(2).topic='/d455/color';
  const v=await createSlamSource({id:'tank-profile-fixture'},{source:s}),f=await v.frame(0);assert.equal(f.hasColor,true);
  assert.deepEqual(f.viewer.pointsForRenderer(0,{colorSource:'rgb',maxPoints:10}).map(p=>p.slice(3)),[[1,2,3],[4,5,6]]);
});
test('recorded native iPad topic profile pairs RGB across sensor indices within device_0 only',async()=>{
  // Names match parent evidence workspace/ui-verification/real-bag-slam.json;
  // payloads here remain small authored fixtures, not a new real-bag run.
  const s=fixture({colors:true});s.channels.get(0).topic='/device_0/sensor_0/Depth_0/image/data';s.channels.get(1).topic='/device_0/sensor_0/Depth_0/info/camera_info';s.channels.get(2).topic='/device_0/sensor_1/Color_0/image/data';
  const v=await createSlamSource({id:'ipad-profile-fixture'},{source:s});assert.equal((await v.frame(0)).hasColor,true);
  s.calls.length=0;s.channels.get(2).topic='/device_1/sensor_1/Color_0/image/data';await expectHeatmap(s);
});
test('two native color sensors on the same device are ambiguous and use heatmap',async()=>{
  const s=fixture({colors:true});s.channels.get(0).topic='/device_0/sensor_0/Depth_0/image/data';s.channels.get(1).topic='/device_0/sensor_0/Depth_0/info/camera_info';s.channels.get(2).topic='/device_0/sensor_1/Color_0/image/data';
  addColor(s,3,'/device_0/sensor_3/Color_1/image/data');await expectHeatmap(s);
});

for(const suffix of ['image/data','image_rect_raw','image_rect','image_raw','image','data']){
  test(`calibration association accepts exact stream namespace for ${suffix}`,()=>{
    const s=fixture();s.channels.get(0).topic='/device/depth2/'+suffix;s.channels.get(1).topic='/device/depth1/camera_info';
    addInfo(s,3,'/device/depth2/camera_info');
    assert.equal(previewChannels(s,s.channels.get(0).topic).info.id,3);
  });
}
test('direct MCAP depth topic and native info/camera_info association remain supported',()=>{
  const s=fixture();s.channels.get(0).topic='/cam/depth';assert.equal(previewChannels(s).info.id,1);
  s.channels.get(0).topic='/device_0/sensor_0/Depth_0/image/data';s.channels.get(1).topic='/device_0/sensor_0/Depth_0/info/camera_info';
  assert.equal(previewChannels(s).info.id,1);
});
for(const topic of ['/other/depth/camera_info','/cam/depth/other/camera_info','/cam/depth2/camera_info','/cam/camera_info']){
  test(`unrelated sole CameraInfo refuses: ${topic}`,()=>{
    const s=fixture();s.channels.get(1).topic=topic;assert.throws(()=>previewChannels(s),/No matching depth CameraInfo/);
  });
}
test('duplicate or competing stream-local CameraInfo associations refuse',()=>{
  for(const topic of ['/cam/depth/camera_info','/cam/depth/info/camera_info']){
    const s=fixture();addInfo(s,3,topic);assert.throws(()=>previewChannels(s),/Ambiguous depth CameraInfo/);
  }
});
test('preferred depth camera uses its calibration even if foreign camera has the same dimensions',async()=>{
  const s=fixture();s.channels.get(0).topic='/left/depth/image_rect';s.channels.get(1).topic='/left/depth/camera_info';
  s.channels.set(3,{topic:'/right/depth/image_rect',schemaId:0,messageEncoding:'json'});addInfo(s,4,'/right/depth/camera_info');
  s.chanTimeline.set(3,[{t:ns(1000)}]);s.chanTimeline.set(4,[{t:ns(1000)}]);const original=s.indexedMessage;
  s.indexedMessage=(id,i)=>id===3?Promise.resolve({timeMs:1000,decoded:depth()}):id===4?Promise.resolve({timeMs:1000,decoded:{...intrinsics,fx:4}}):original(id,i);
  const v=await createSlamSource({id:'two-cameras'},{source:s,topic:'/right/depth/image_rect'}),f=await v.frame(0);
  assert.equal(v.intrinsics.fx,4);assert.equal(f.viewer.frame(0,{maxPoints:10})[3],.25);
});
test('actual JSON MCAP K-only message yields established calibration and independent geometry',async()=>{
  const info={width:2,height:1,K:[4,0,1,0,8,.5,0,0,1]},s=fixture({info});const original=s.indexedMessage;
  s.indexedMessage=async(id,i)=>id===1?{timeMs:1000,data:new TextEncoder().encode(JSON.stringify(info))}:original(id,i);
  const v=await createSlamSource({id:'matrix'},{source:s});
  assert.deepEqual(v.intrinsics,decodeMcapCameraInfo(new TextEncoder().encode(JSON.stringify(info)),{messageEncoding:'json'}));
  assert.deepEqual([...(await v.frame(0)).viewer.frame(0,{maxPoints:10})],[-.25,.0625,-1,0,.0625,-1]);
  assert.deepEqual(info.K,[4,0,1,0,8,.5,0,0,1]);
});
test('scalar calibration wins over K and partial established scalar fallback is preserved',async()=>{
  for(const info of [{...intrinsics,K:[9,0,9,0,9,9,0,0,1]},
    {width:2,height:1,fx:2,cx:0,K:[9,0,9,0,2,0,0,0,1]}]){
    const v=await createSlamSource({id:'matrix'},{source:fixture({info})});assert.deepEqual(v.intrinsics,intrinsics);
  }
});
for(const info of [{width:2,height:1,K:[1,0,0]},
  {width:2,height:1,fx:null,K:[2,0,0,0,2,0,0,0,1]},
  {width:2,height:1,fx:'2',K:[2,0,0,0,2,0,0,0,1]},
  {...intrinsics,fx:NaN,K:[2,0,0,0,2,0,0,0,1]},
  {...intrinsics,fy:Infinity}, {...intrinsics,fx:0},
  {width:2,height:1,K:[2,0,0,0,-1,0,0,0,1]}]){
  test('invalid/missing intrinsics are refused, not replaced by calibration guesses '+JSON.stringify(info),async()=>{
    await assert.rejects(createSlamSource({id:'bad'},{source:fixture({info})}),/CameraInfo is invalid/);
  });
}

// BagSource's real protocol sorts timelines by time; physical chunk/off and
// per-chunk channel ordinal are retained. Message data below is independently
// tied to physical offsets, not inferred from the index requested by the code.
async function nativeFixture({mutate=()=>{},depthTimes=[2000,1000],poseTimes=[536.870912,536.870912]}={}){
  const index={chunkCount:2,channels:[
    {id:0,topic:'/device_0/sensor_0/Depth_0/image/data',schemaId:0,messageEncoding:'ros1'},
    {id:1,topic:'/device_0/sensor_0/Depth_0/info/camera_info',schemaId:1,messageEncoding:'ros1'},
    {id:2,topic:'/device_0/sensor_2/Pose_0/pose/transform/data',schemaId:2,messageEncoding:'ros1'},
  ],schemas:[{id:0,name:'sensor_msgs/Image'},{id:1,name:'sensor_msgs/CameraInfo'},{id:2,name:'geometry_msgs/Transform'}],
  timelines:[[0,depthTimes.map((t,i)=>({t:String(ns(t)),chunk:i,off:100,ordinal:0}))],
    [1,[{t:String(ns(1000)),chunk:0,off:10,ordinal:0}]],
    [2,poseTimes.map((t,i)=>({t:String(ns(t)),chunk:i,off:200,ordinal:0}))]]};
  mutate(index);
  for(const [,entries]of index.timelines)entries.sort((a,b)=>BigInt(a.t)<BigInt(b.t)?-1:BigInt(a.t)>BigInt(b.t)?1:a.chunk-b.chunk||a.off-b.off);
  const calls=[];const s=await BagSource.open({id:'native',kind:'bag'},{fetchImpl:async(url)=>{
    const u=new URL(url,'http://fixture.invalid');if(u.pathname==='/api/bag/index')return {ok:true,json:async()=>index};
    const channel=Number(u.searchParams.get('channel')),i=Number(u.searchParams.get('index'));calls.push([channel,i]);
    const e=new Map(index.timelines).get(channel)[i];
    return {ok:true,json:async()=>({timeMs:Number(BigInt(e.t))/1e6,decoded:channel===0?depth():channel===1?intrinsics:{tx:(e.chunk+1)*10,ty:0,tz:0,qx:0,qy:0,qz:0,qw:1}})};
  }});s.calls=calls;return s;
}
test('verified native profile recovers physical ordinal pairing across sorted depth/sentinel pose clocks',async()=>{
  const s=await nativeFixture(),v=await createSlamSource({id:'native',kind:'bag'},{source:s});assert.equal(v.posePairing.mode,'native-ordinal');
  const a=await v.frame(0),b=await v.frame(1);assert.equal(a.timeMs,1000);assert.equal(a.pose.tx,20);assert.equal(b.pose.tx,10);
  assert.equal(a.viewer.worldFrame(0,{maxPoints:10})[0],20);
  assert.deepEqual(s.calls.filter(([id])=>id===2),[[2,1],[2,0]]);
});
test('verified native pose physical order wins over nonmonotonic pose timestamps',async()=>{
  const s=await nativeFixture({depthTimes:[1000,2000],poseTimes:[700,536.870912]}),v=await createSlamSource({id:'native'},{source:s});
  assert.equal((await v.frame(0)).pose.tx,10);assert.equal((await v.frame(1)).pose.tx,20);
});
test('ROS msg namespace spelling uses the same native byte profile',async()=>{
  const s=await nativeFixture({mutate:index=>index.schemas.forEach(s=>s.name=s.name.replace('/','/msg/'))});
  assert.equal((await createSlamSource({id:'native'},{source:s})).posePairing.mode,'native-ordinal');
});
for(const [name,mutate]of [
  ['decimated depth',index=>index.timelines[0][1].pop()],
  ['missing offsets',index=>delete index.timelines[2][1][0].off],
  ['missing ordinal',index=>delete index.timelines[0][1][0].ordinal],
  ['incomplete ordinal',index=>index.timelines[2][1][0].ordinal=1],
  ['out of range chunk',index=>index.timelines[2][1][1].chunk=9],
  ['duplicate physical record',index=>index.timelines[2][1][0].off=100],
  ['grouped instead of interleaved streams',index=>{index.timelines[0][1].forEach((e,i)=>Object.assign(e,{chunk:0,off:100+i*10,ordinal:i}));index.timelines[2][1].forEach((e,i)=>Object.assign(e,{chunk:0,off:200+i*10,ordinal:i}))}],
  ['multiple native pose streams',index=>index.channels.push({...index.channels[2],id:3,topic:'/device_0/sensor_1/Pose_0/pose/transform/data'})],
  ['unverified message encoding',index=>index.channels[2].messageEncoding='json'],
]){
  test(`native ordinal mode refuses ${name} without proportional/timestamp guesses`,async()=>{
    const s=await nativeFixture({mutate}),v=await createSlamSource({id:'native'},{source:s});
    assert.equal(v.posePairing.mode,'unavailable');assert.match(v.posePairing.reason,/unverified/);
    assert.equal((await v.frame(0)).pose,null);assert.equal(s.calls.some(([id])=>id===2),false);
  });
}
test('mode flag/native topic names alone do not enable ordinal pairing on an arbitrary source',async()=>{
  const bag=await nativeFixture(),s={...bag,indexedMessage:bag.indexedMessage.bind(bag)};
  const v=await createSlamSource({id:'not-native',kind:'bag'},{source:s});assert.equal(v.posePairing.mode,'timestamp');assert.equal((await v.frame(0)).pose,null);
});
test('ordinary timestamped poses retain nearest matching and stale-pose gate',async()=>{
  const s=fixture({poseTimes:[990,2010]}),v=await createSlamSource({id:'timestamped'},{source:s});
  assert.equal(v.posePairing.mode,'timestamp');assert.equal((await v.frame(1)).pose.tx,20);
  const stale=await createSlamSource({id:'stale'},{source:fixture({poseTimes:[500,600]})});assert.equal((await stale.frame(1)).pose,null);
});

test('concurrent same-frame callers share one pending promise, reads and ScanViewer',async()=>{
  const s=fixture({colors:true,poseTimes:[1000,2000]}),original=s.indexedMessage,hold=gate();
  s.indexedMessage=async(id,i)=>{const message=await original(id,i);if(id===0)await hold.promise;return message};
  const v=await createSlamSource({id:'cache'},{source:s}),requests=Array.from({length:20},()=>v.frame(0));
  assert.ok(requests.every(p=>p===requests[0]));await flush();assert.deepEqual(s.calls,[[1,0],[0,0]]);
  hold.release();const values=await Promise.all(requests);assert.ok(values.every(f=>f===values[0]));
  assert.deepEqual(s.calls,[[1,0],[0,0],[2,0],[3,0]]);assert.equal(await v.frame(0),values[0]);assert.equal(s.calls.length,4);
});
test('a shared failed load evicts its pending entry and can be retried',async()=>{
  const s=fixture(),original=s.indexedMessage;let failures=1;
  s.indexedMessage=async(id,i)=>{if(id===0&&failures-->0)throw Error('temporary read failure');return original(id,i)};
  const v=await createSlamSource({id:'retry'},{source:s}),a=v.frame(0),b=v.frame(0);assert.equal(a,b);
  await Promise.all([assert.rejects(a,/temporary/),assert.rejects(b,/temporary/)]);
  assert.equal((await v.frame(0)).index,0);
});
test('dispose before a pending task starts prevents reads and later cache reuse',async()=>{
  const s=fixture(),v=await createSlamSource({id:'dispose'},{source:s}),p=v.frame(0);v.dispose();
  await assert.rejects(p,{name:'AbortError'});await assert.rejects(v.frame(0),{name:'AbortError'});assert.deepEqual(s.calls,[[1,0]]);
});
test('dispose during a depth read prevents color/pose work and late publication',async()=>{
  const s=fixture({colors:true,poseTimes:[1000,2000]}),original=s.indexedMessage,hold=gate();
  s.indexedMessage=async(id,i)=>{const message=await original(id,i);if(id===0)await hold.promise;return message};
  const v=await createSlamSource({id:'dispose'},{source:s}),p=v.frame(0);await flush();v.dispose();hold.release();
  await assert.rejects(p,{name:'AbortError'});await assert.rejects(v.frame(0),{name:'AbortError'});assert.deepEqual(s.calls,[[1,0],[0,0]]);
});
test('disposed sources never return already completed frames',async()=>{
  const s=fixture(),v=await createSlamSource({id:'dispose'},{source:s});await v.frame(0);const reads=s.calls.length;v.dispose();v.dispose();
  await assert.rejects(v.frame(0),{name:'AbortError'});assert.equal(s.calls.length,reads);
});
test('distinct pending frame loads are bounded; same-frame coalescing works at capacity and slots recover',async()=>{
  const s=fixture({count:10}),original=s.indexedMessage,hold=gate();
  s.indexedMessage=async(id,i)=>{const message=await original(id,i);if(id===0)await hold.promise;return message};
  const v=await createSlamSource({id:'bounded'},{source:s}),requests=Array.from({length:8},(_,i)=>v.frame(i));
  assert.equal(v.frame(0),requests[0]);await assert.rejects(v.frame(8),/busy/);await flush();assert.equal(s.calls.filter(([id])=>id===0).length,8);
  hold.release();await Promise.all(requests);assert.equal((await v.frame(8)).index,8);
});
test('completed cache is bounded LRU and invalid frame indexes start no reads',async()=>{
  const s=fixture({count:10}),v=await createSlamSource({id:'lru'},{source:s});
  for(let i=0;i<8;i++)await v.frame(i);const first=await v.frame(0);await v.frame(8);
  assert.equal(await v.frame(0),first);const reads=s.calls.length;await v.frame(1);assert.equal(s.calls.length,reads+1);
  for(const i of [NaN,Infinity,.5,undefined])await assert.rejects(v.frame(i),/Invalid depth frame index/);
  assert.equal(s.calls.length,reads+1);
});

// ── Native clock pairing for decimated depth (iPad scan-mobile.bag profile) ──
// Records are authored with explicit chunk/offset identity; pose payloads
// encode their own physical record (chunk*100+off) so a wrong pairing is
// visible as a wrong translation, never as an accidental match.
import {createAccumulator,createAccumulation,frameSequence} from './slam-preview-data.js';
async function clockFixture({depth:depthRecords,poses:poseRecords,schemas}={}){
  const entries=list=>list.map(([t,chunk,off])=>({t:String(ns(t)),chunk,off}));
  const ordinal=list=>{const byChunk=new Map();for(const e of [...list].sort((a,b)=>a.chunk-b.chunk||a.off-b.off)){e.ordinal=byChunk.get(e.chunk)||0;byChunk.set(e.chunk,e.ordinal+1)}return list};
  const chunkCount=Math.max(...[...depthRecords,...poseRecords].map(r=>r[1]))+1;
  const index={chunkCount,channels:[
    {id:0,topic:'/device_0/sensor_0/Depth_0/image/data',schemaId:0,messageEncoding:'ros1'},
    {id:1,topic:'/device_0/sensor_0/Depth_0/info/camera_info',schemaId:1,messageEncoding:'ros1'},
    {id:2,topic:'/device_0/sensor_2/Pose_0/pose/transform/data',schemaId:2,messageEncoding:'ros1'},
  ],schemas:schemas||[{id:0,name:'sensor_msgs/Image'},{id:1,name:'sensor_msgs/CameraInfo'},{id:2,name:'geometry_msgs/Transform'}],
  timelines:[[0,ordinal(entries(depthRecords))],[1,[{t:String(ns(1)),chunk:0,off:10,ordinal:0}]],[2,ordinal(entries(poseRecords))]]};
  for(const [,list]of index.timelines)list.sort((a,b)=>BigInt(a.t)<BigInt(b.t)?-1:BigInt(a.t)>BigInt(b.t)?1:a.chunk-b.chunk||a.off-b.off);
  const calls=[];const s=await BagSource.open({id:'clock',kind:'bag'},{fetchImpl:async url=>{
    const u=new URL(url,'http://fixture.invalid');if(u.pathname==='/api/bag/index')return {ok:true,json:async()=>index};
    const channel=Number(u.searchParams.get('channel')),i=Number(u.searchParams.get('index'));calls.push([channel,i]);
    const e=new Map(index.timelines).get(channel)[i];
    return {ok:true,json:async()=>({timeMs:Number(BigInt(e.t))/1e6,decoded:channel===0?depth():channel===1?intrinsics:{tx:e.chunk*100+e.off,ty:0,tz:0,qx:0,qy:0,qz:0,qw:1}})};
  }});s.calls=calls;return s;
}
test('decimated depth pairs with the clock-nearest pose only when it is the physically adjacent record',async()=>{
  // Each depth record is followed by three poses (the real bag: one depth, 21 poses).
  const s=await clockFixture({depth:[[1000,0,100],[2000,1,100]],poses:[[1001,0,200],[1300,0,300],[1600,0,400],[2001,1,200],[2300,1,300],[2600,1,400]]});
  const v=await createSlamSource({id:'clock',kind:'bag'},{source:s});
  assert.deepEqual(v.posePairing,{mode:'native-timestamp',paired:2,unpaired:0,windowMs:150});
  assert.equal((await v.frame(0)).pose.tx,200);assert.equal((await v.frame(1)).pose.tx,300);
  assert.deepEqual(s.calls.filter(([id])=>id===2),[[2,0],[2,3]]);
});
test('the pairing window follows the recorded pose interval, and frames outside it stay unpaired and unread',async()=>{
  const s=await clockFixture({depth:[[1000,0,100],[5000,1,100]],poses:[[1001,0,200],[1300,0,300],[1600,0,400],[1900,0,500]]});
  const v=await createSlamSource({id:'clock',kind:'bag'},{source:s});
  assert.deepEqual(v.posePairing,{mode:'native-timestamp',paired:1,unpaired:1,windowMs:150});
  assert.equal((await v.frame(0)).pose.tx,200);assert.equal((await v.frame(1)).pose,null);
  assert.deepEqual(s.calls.filter(([id])=>id===2),[[2,0]]);
});
for(const [name,layout,reason]of [
  ['sentinel pose clocks',{depth:[[1000,0,100],[2000,1,100]],poses:[[536.870912,0,200],[536.870912,0,300],[536.870912,1,200]]},/not strictly increasing/],
  ['pose clocks out of physical order',{depth:[[1000,0,100],[2000,1,100]],poses:[[1001,0,200],[2001,0,300],[1300,1,200]]},/not strictly increasing/],
  ['depth clocks out of physical order',{depth:[[2000,0,100],[1000,1,100]],poses:[[1001,0,200],[1300,0,300],[2001,1,200]]},/depth clocks disagree/],
  ['clock-nearest pose that is not the adjacent record',{depth:[[1000,0,300]],poses:[[1001,0,100],[1300,0,200]]},/not the physically adjacent/],
  ['a single pose',{depth:[[1000,0,100],[2000,1,100]],poses:[[1001,0,200]]},/single pose/],
  ['no pose inside the window',{depth:[[1000,0,100]],poses:[[3000,0,200],[3300,0,300]]},/no pose within/],
]){
  test(`unequal depth/pose counts refuse ${name} without proportional guesses`,async()=>{
    const s=await clockFixture(layout),v=await createSlamSource({id:'clock',kind:'bag'},{source:s});
    assert.equal(v.posePairing.mode,'unavailable');assert.match(v.posePairing.reason,/unverified/);assert.match(v.posePairing.reason,reason);
    assert.equal((await v.frame(0)).pose,null);assert.equal(s.calls.some(([id])=>id===2),false);
  });
}
test('lockstep pairing reports its counts and the physical frame sequence',async()=>{
  const s=await nativeFixture(),v=await createSlamSource({id:'native',kind:'bag'},{source:s});
  assert.deepEqual(v.posePairing,{mode:'native-ordinal',paired:2,unpaired:0});
  // Timeline index 1 (t=1000) was written in chunk 1; index 0 (t=2000) in chunk 0.
  assert.deepEqual([...v.sequence],[0,1].map(i=>s.chanTimeline.get(0).findIndex(e=>e.chunk===i)));
  assert.deepEqual(frameSequence([{t:1n},{t:2n}]),[0,1]);
  assert.deepEqual([...(await createSlamSource({id:'json'},{source:fixture()})).sequence],[0,1]);
});

// ── Accumulation ──
test('accumulator keeps one point per voxel inside its budget and counts every refusal',()=>{
  const a=createAccumulator({budget:2,voxel:.1});
  assert.deepEqual(a.add([[0,0,0,1,2,3],[.05,.05,.05,9,9,9],[NaN,0,0,0,0,0]]),[[0,0,0,1,2,3]]);
  assert.deepEqual(a.add([[1,0,0,4,5,6],[2,0,0,7,8,9]]),[[1,0,0,4,5,6]]);
  assert.deepEqual([a.count,a.duplicates,a.dropped,a.full],[2,1,1,true]);
  assert.deepEqual([...a.positions.slice(0,6)],[0,0,0,1,0,0]);assert.deepEqual([...a.colors.slice(0,6)],[1,2,3,4,5,6]);
  assert.deepEqual(a.bounds().center,[.5,0,0]);
  a.clear();assert.deepEqual([a.count,a.duplicates,a.dropped,a.bounds()],[0,0,0,null]);
  assert.throws(()=>createAccumulator({budget:0}),/budget/);assert.throws(()=>createAccumulator({voxel:-1}),/voxel/);
});
const rotatedY90=x=>({translation:{x,y:0,z:0},rotation:{x:0,y:Math.SQRT1_2,z:0,w:Math.SQRT1_2}});
test('accumulated points are each frame\'s deprojection rotated and translated by its own recorded pose',async()=>{
  const s=fixture({poseTimes:[1000,2000]}),original=s.indexedMessage;
  s.indexedMessage=async(id,i)=>id===2?{timeMs:(i+1)*1000,decoded:rotatedY90(10*(i+1))}:original(id,i);
  const v=await createSlamSource({id:'pose'},{source:s}),pushed=[];
  const a=createAccumulation(v,{voxel:.01,onFrame:(added,f)=>pushed.push({index:f.index,added}),yieldFrame:()=>Promise.resolve()});
  await a.start();
  // Camera points (0,0,-1) and (.5,0,-1); a +90° yaw about Y maps (x,y,z)→(z,y,-x).
  const near=(p,q)=>p.every((v,i)=>Math.abs(v-q[i])<1e-6);
  assert.equal(pushed.length,2);assert.deepEqual(pushed.map(p=>p.index),[0,1]);
  assert.ok(near(pushed[0].added[0].slice(0,3),[9,0,0]));assert.ok(near(pushed[0].added[1].slice(0,3),[9,0,-.5]));
  assert.ok(near(pushed[1].added[0].slice(0,3),[19,0,0]));assert.ok(near(pushed[1].added[1].slice(0,3),[19,0,-.5]));
  assert.deepEqual({...a.state},{running:false,paused:false,done:true,cancelled:false,error:null,frames:2,posed:2,skipped:0,points:4,duplicates:0,dropped:0,budget:400000,voxel:.01,total:2,position:1});
  assert.ok(near(a.bounds().min,[9,0,-.5]));assert.ok(near(a.bounds().max,[19,0,0]));
});
test('frames without a usable pose are skipped and counted, never placed at the origin',async()=>{
  const s=fixture({poseTimes:[1000,9000]}),v=await createSlamSource({id:'skip'},{source:s}),pushed=[];
  const a=createAccumulation(v,{onFrame:added=>pushed.push(...added),yieldFrame:()=>Promise.resolve()});
  await a.start();
  assert.equal(a.state.posed,1);assert.equal(a.state.skipped,1);assert.equal(a.state.points,2);
  assert.ok(pushed.every(p=>p[0]>=9.5),'only frame 0, translated by its pose, was accumulated');
  assert.equal(a.addFrame(await v.frame(1)).length,0);assert.equal(a.state.frames,2,'revisited frames are not counted twice');
});
test('accumulation is refused up front when the recording has no usable pose pairing',async()=>{
  const v=await createSlamSource({id:'none'},{source:fixture()});
  assert.throws(()=>createAccumulation(v),/Accumulation refused: No pose stream/);
  const s=await nativeFixture({mutate:index=>index.timelines[0][1].pop()}),u=await createSlamSource({id:'native'},{source:s});
  assert.throws(()=>createAccumulation(u),/Accumulation refused: Native bag pose pairing unverified/);
});
test('the budget bounds the renderer feed; dropped points are reported instead of silently lost',async()=>{
  const s=fixture({count:3,poseTimes:[1000,2000,3000]}),v=await createSlamSource({id:'budget'},{source:s});let fed=0;
  const a=createAccumulation(v,{budget:3,voxel:.01,onFrame:added=>fed+=added.length,yieldFrame:()=>Promise.resolve()});
  await a.start();
  assert.equal(fed,3);assert.equal(a.state.points,3);assert.equal(a.state.dropped,3);assert.equal(a.state.posed,3);
});
test('cancellation stops between frames, resumes from its position, and never double counts',async()=>{
  const s=fixture({count:4,poseTimes:[1000,2000,3000,4000]}),v=await createSlamSource({id:'cancel'},{source:s});
  const progress=[];let a;
  // Cancel is requested from a UI-like caller between frames; the loop's own
  // yield must not await the loop it belongs to.
  a=createAccumulation(v,{onProgress:st=>progress.push(st.frames),yieldFrame:async()=>{if(a.state.frames===2)void a.cancel()}});
  await a.start();
  assert.equal(a.state.frames,2);assert.equal(a.state.cancelled,true);assert.equal(a.state.done,false);assert.equal(a.state.running,false);
  const reads=s.calls.length;await a.start(a.state.position);
  assert.equal(a.state.frames,4);assert.equal(a.state.done,true);assert.equal(a.state.posed,4);
  assert.equal(s.calls.length-reads,2*2,'only the two unvisited frames were read (depth + pose each)');
  assert.equal(progress.at(-1),4);
});
test('pause holds the loop between frames and resume continues it',async()=>{
  const s=fixture({count:3,poseTimes:[1000,2000,3000]}),v=await createSlamSource({id:'pause'},{source:s});
  const a=createAccumulation(v,{yieldFrame:()=>Promise.resolve()});
  const run=a.start();a.pause();await flush();
  assert.equal(a.state.paused,true);assert.ok(a.state.frames<=1);a.resume();await run;
  assert.equal(a.state.done,true);assert.equal(a.state.frames,3);
});
test('disposing the source aborts a running accumulation without recording an error',async()=>{
  const s=fixture({count:3,poseTimes:[1000,2000,3000]}),v=await createSlamSource({id:'dispose'},{source:s});
  const a=createAccumulation(v,{yieldFrame:async()=>{if(a.state.frames===1)v.dispose()}});
  await a.start();
  assert.deepEqual([a.state.frames,a.state.cancelled,a.state.error,a.state.running],[1,true,null,false]);
});
test('clear resets counts and lets the same frames accumulate again',async()=>{
  const s=fixture({poseTimes:[1000,2000]}),v=await createSlamSource({id:'clear'},{source:s});
  const a=createAccumulation(v,{yieldFrame:()=>Promise.resolve()});
  await a.start();assert.equal(a.state.points,4);await a.clear();
  assert.deepEqual([a.state.frames,a.state.points,a.state.done,a.bounds()],[0,0,false,null]);
  await a.start();assert.equal(a.state.points,4);
});
test('accumulation steps frames in the bag\'s physical order',async()=>{
  const s=await nativeFixture(),v=await createSlamSource({id:'native',kind:'bag'},{source:s}),order=[];
  const a=createAccumulation(v,{onFrame:(added,f)=>order.push(f.timeMs),yieldFrame:()=>Promise.resolve()});
  await a.start();assert.deepEqual(order,[2000,1000]);assert.equal(a.state.posed,2);
});
