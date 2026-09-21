import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {APP} from '../weave.mjs';
import {cameraInfo,encodePng} from './rig_bag_sample.mjs';
import {createAppleMetricDepthExporter,exportAppleMetricDepth,inspectAppleMetricDepth,sensorDepthToFloat32} from './apple_metric_depth.mjs';

// Entire bag, MCAP, PNG, COLMAP and report fixtures are generated here. No tank
// input, external executable, training process, GPU or network is required.
const {McapWriter}=createRequire(path.join(APP,'package.json'))('@mcap/core');
const sha=b=>createHash('sha256').update(b).digest('hex');
const hashFile=f=>sha(fs.readFileSync(f));
const u32=n=>{const b=Buffer.alloc(4);b.writeUInt32LE(n);return b;};
const u64=n=>{const b=Buffer.alloc(8);b.writeBigUInt64LE(BigInt(n));return b;};
const f64=n=>{const b=Buffer.alloc(8);b.writeDoubleLE(n);return b;};
const f32=n=>{const b=Buffer.alloc(4);b.writeFloatLE(n);return b;};
const str=s=>Buffer.concat([u32(Buffer.byteLength(s)),Buffer.from(s)]);
const field=(key,value)=>{const bytes=Buffer.concat([Buffer.from(key+'='),Buffer.isBuffer(value)?value:Buffer.from(value)]);return Buffer.concat([u32(bytes.length),bytes]);};
const rec=(fields,data=Buffer.alloc(0))=>{const header=Buffer.concat(fields);return Buffer.concat([u32(header.length),header,u32(data.length),data]);};
const time=n=>Buffer.concat([u32(Number(BigInt(n)/1000000000n)),u32(Number(BigInt(n)%1000000000n))]);
const json=value=>Buffer.from(JSON.stringify(value));
const jsonExact=(value,t)=>Buffer.from(JSON.stringify({...value,timestamp_ns:'EPOCH_TOKEN'}).replace('"EPOCH_TOKEN"',String(t)));
const T=1700000000000000123n,UNIT=Math.fround(.001),W=3,H=2;
const TOP={color:'/device_0/sensor_1/Color_0/image/data',depth:'/device_0/sensor_0/Depth_0/image/data',pose:'/device_0/sensor_2/Pose_0/pose/transform/data',colorInfo:'/device_0/sensor_1/Color_0/info/camera_info',depthInfo:'/device_0/sensor_0/Depth_0/info/camera_info',depthTf:'/device_0/sensor_0/Depth_0/tf/1',colorTf:'/device_0/sensor_1/Color_0/tf/2'};
function rosImage({t,encoding,data,channels,depth=false}) {
  return Buffer.concat([u32(1),time(t),str(''),u32(H),u32(W),str(encoding),Buffer.from([0]),u32(W*channels),u32(data.length),data,...(depth?[f32(UNIT)]:[])]);
}
const info=()=>Buffer.concat([u32(1),time(T),str(''),u32(H),u32(W),str('None'),u32(5),Buffer.alloc(40),...[3,0,1,0,3,.5,0,0,1].map(f64)]);
const transform=()=>Buffer.concat([0,0,0,0,0,0,1].map(f64));
function makeBag(file,messages) {
  const topics=Object.values(TOP),connections=topics.map((topic,id)=>({id,topic}));
  const conn=c=>rec([field('op',Buffer.from([7])),field('conn',u32(c.id)),field('topic',c.topic)],Buffer.concat([field('topic',c.topic),field('type',c.topic.includes('camera_info')?'sensor_msgs/CameraInfo':c.topic.includes('image/data')?'sensor_msgs/Image':'geometry_msgs/Transform'),field('md5sum','0'.repeat(32)),field('message_definition','')]));
  const inner=Buffer.concat([...connections.map(conn),...messages.map(m=>rec([field('op',Buffer.from([2])),field('conn',u32(topics.indexOf(m.topic))),field('time',time(m.log))],m.data))]);
  const chunk=rec([field('op',Buffer.from([5])),field('compression','none'),field('size',u32(inner.length))],inner);
  const head=index=>rec([field('op',Buffer.from([3])),field('index_pos',u64(index)),field('conn_count',u32(topics.length)),field('chunk_count',u32(1))]);
  const magic=Buffer.from('#ROSBAG V2.0\n'),pos=magic.length+head(0).length;
  const ci=rec([field('op',Buffer.from([6])),field('ver',u32(1)),field('chunk_pos',u64(pos)),field('start_time',time(1)),field('end_time',time(2000000)),field('count',u32(topics.length))],Buffer.concat(connections.map(c=>Buffer.concat([u32(c.id),u32(messages.filter(m=>m.topic===c.topic).length)]))));
  fs.writeFileSync(file,Buffer.concat([magic,head(pos+chunk.length),chunk,...connections.map(conn),ci]));
}
function packed(t,kind,data,scale=UNIT) {
  const frame=Buffer.from('arkit_color_optical'),prefix=Buffer.alloc(10);prefix.writeBigUInt64LE(t);prefix.writeUInt16LE(frame.length,8);
  return Buffer.concat([prefix,frame,u32(W),u32(H),kind==='depth'?f64(scale):Buffer.from([2]),u32(data.length),data]);
}
async function mcap(file,frames,{badScale=false,badTime=false,omitPose=false,duplicateDepth=false,learned=false}={}) {
  const parts=[];let position=0n;
  const writer=new McapWriter({writable:{position:()=>position,write:async b=>{parts.push(Buffer.from(b));position+=BigInt(b.length);}},useChunks:true,useChunkIndex:true,useMessageIndex:true,useStatistics:true,useSummaryOffsets:true});
  await writer.start({profile:'arachnid',library:'generated-metric-depth-fixture'});
  const channels={};
  for(const [topic,name,encoding] of [['/d455/color','arachnid.sensor.ColorImage','cdr'],['/d455/depth',learned?'arachnid.model.Image':'arachnid.sensor.DepthImage','cdr'],['/arkit/pose','arachnid.geometry.PoseStamped','json'],['/d455/color/camera_info','arachnid.sensor.CameraInfo','json'],['/d455/depth/camera_info','arachnid.sensor.CameraInfo','json'],['/arachnid/meta/relay_info','arachnid.meta.RelayInfo','json']]) {
    const schemaId=await writer.registerSchema({name,encoding:'jsonschema',data:json({type:'object'})});channels[topic]=await writer.registerChannel({topic,schemaId,messageEncoding:encoding,metadata:new Map()});
  }
  const add=(topic,t,data)=>writer.addMessage({channelId:channels[topic],sequence:0,logTime:t,publishTime:t,data});
  await add('/arachnid/meta/relay_info',T,json({sourceId:'generated-scenedepth-fixture',recorder_version:'splat-studio/tank-capture-prepare-v1'}));
  for(const kind of ['color','depth'])await add('/d455/'+kind+'/camera_info',T,json({...cameraInfo(info()),frame_id:'arkit_color_optical'}));
  for(const f of frames) {
    await add('/d455/color',f.t,packed(f.t,'color',f.color));
    const data=packed(badTime?f.t+1n:f.t,'depth',f.depth,badScale?.002:UNIT);
    await add('/d455/depth',f.t,data);if(duplicateDepth)await add('/d455/depth',f.t,data);
    if(!omitPose)await add('/arkit/pose',f.t,jsonExact({frame_id:'arkit_world',source_recorder_time_ns:f.poseLog,translation:{x:0,y:0,z:0},rotation:{x:0,y:0,z:0,w:1}},f.t));
  }
  await writer.end();fs.writeFileSync(file,Buffer.concat(parts));
}
async function fixture(t,options={}) {
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'apple-metric-depth-'));t.after(()=>fs.rmSync(root,{recursive:true,force:true}));
  const prepared=path.join(root,'prepared'),dataset=path.join(prepared,'dataset'),outDir=path.join(root,'export');
  fs.mkdirSync(path.join(dataset,'images'),{recursive:true});fs.mkdirSync(path.join(dataset,'sparse/0'),{recursive:true});
  const original=path.join(root,'original.bag'),canonical=path.join(prepared,'tank-real.mcap'),reportPath=path.join(prepared,'report.json');
  const frames=[];
  for(let i=0;i<2;i++) {
    const color=Buffer.from(Array.from({length:W*H},(_,p)=>[20+i,80+p,170-p,255]).flat()),depth=Buffer.alloc(W*H*2);
    [0,1000,2000,3,65535,6000+i].forEach((v,j)=>depth.writeUInt16LE(v,j*2));
    const name=`000${i+1}.png`,rgb=Buffer.from(Array.from({length:W*H},(_,p)=>[color[4*p+2],color[4*p+1],color[4*p]]).flat());
    fs.writeFileSync(path.join(dataset,'images',name),encodePng({width:W,height:H,data:rgb}));
    frames.push({name,t:T+BigInt(i)*1000000n,color,depth,depthLog:String(1000+i*1000000),colorLog:String(1001+i*1000000),poseLog:String(1002+i*1000000)});
  }
  const messages=[{topic:TOP.colorInfo,log:1,data:info()},{topic:TOP.depthInfo,log:1,data:info()},{topic:TOP.depthTf,log:1,data:transform()},{topic:TOP.colorTf,log:1,data:transform()}];
  for(const f of frames)messages.push({topic:TOP.depth,log:f.depthLog,data:rosImage({t:f.t,encoding:'mono16',data:f.depth,channels:2,depth:true})},{topic:TOP.color,log:f.colorLog,data:rosImage({t:f.t,encoding:'bgra8',data:f.color,channels:4})},{topic:TOP.pose,log:f.poseLog,data:transform()});
  if(options.badOriginalPose)messages.find(m=>m.topic===TOP.pose).data=Buffer.concat([1,0,0,0,0,0,1].map(f64));
  makeBag(original,messages);await mcap(canonical,frames,options);
  const cameraFile=path.join(dataset,'sparse/0/cameras.bin'),imageFile=path.join(dataset,'sparse/0/images.bin');
  fs.writeFileSync(cameraFile,Buffer.concat([u64(1),u32(1),u32(1),u64(W),u64(H),...[options.badCamera?4:3,3,1,.5].map(f64)]));
  fs.writeFileSync(imageFile,Buffer.concat([u64(2),...frames.map((f,i)=>Buffer.concat([u32(i+1),...[0,1,0,0,0,0,0].map(f64),u32(1),Buffer.from(f.name+'\0'),u64(0)]))]));
  const R=[1,0,0,0,-1,0,0,0,-1],report={schema:'arachnid.tank-capture-preparation/v1',source:{sourceId:'generated-scenedepth-fixture',file:original,bytes:fs.statSync(original).size,sha256:hashFile(original)},derivedSource:{path:canonical,sha256:hashFile(canonical),bytes:fs.statSync(canonical).size},sampleMcap:{path:'tank-real.mcap',sha256:hashFile(canonical),bytes:fs.statSync(canonical).size},dataset:{path:'dataset',frames:2},evaluation:{imagesBinSha256:hashFile(imageFile),binaryImageOrder:frames.map(f=>f.name)},calibration:{color:cameraInfo(info()),depth:cameraInfo(info())},depthUnitM:UNIT,
    frames:frames.map((f,i)=>({name:f.name,timestamp:String(f.t),timestamp_ns:String(f.t),sourceOrdinal:i,pose_source:'arkit',colorLogTimeNs:f.colorLog,depthLogTimeNs:f.depthLog,poseLogTimeNs:f.poseLog,sourceImageSha256:hashFile(path.join(dataset,'images',f.name)),sourceColorPayloadSha256:sha(f.color),sourceDepthPayloadSha256:sha(f.depth),sourcePosePayloadSha256:sha(transform()),sourceDepthUnitsM:UNIT,validDepthPixels:4,saturatedDepthPixels:1,split:i?'train':'heldout',model:{R,t:[0,0,0],qvec:[0,1,0,0],opticalC2W:R,cameraCenter:[0,0,0]}}))};
  options.changeReport?.(report);fs.writeFileSync(reportPath,JSON.stringify(report));
  const sourceCode=path.join(root,'fixture-recorder.txt');fs.writeFileSync(sourceCode,'Generated explicit same-camera axial Z fixture. No physical-data claim.');
  const audit={id:'generated-fixture-audit',sourceId:report.source.sourceId,reportSha256:hashFile(reportPath),originalSha256:report.source.sha256,mcapSha256:report.sampleMcap.sha256,imagesSha256:hashFile(imageFile),camerasSha256:hashFile(cameraFile),depthUnitM:UNIT,sourceCode:[{path:sourceCode,sha256:hashFile(sourceCode),role:'test fixture semantics'}]};
  const api=createAppleMetricDepthExporter({audits:[audit]});
  return {...api,root,dataset,outDir,report,reportPath,original,canonical,frames,audit};
}

test('full generated bag/MCAP/PNG/COLMAP export binds source hashes, exact clocks, zeros, saturation and float32 metres',async t=>{
  const f=await fixture(t),before=hashFile(f.original),progress=[];
  assert.equal((await f.inspectAppleMetricDepth({dataset:f.dataset})).available,true);
  const result=await f.exportAppleMetricDepth({dataset:f.dataset,outDir:f.outDir,onProgress:e=>progress.push(e)});
  const m=JSON.parse(fs.readFileSync(result.manifest));
  assert.equal(result.frames,2);assert.equal(result.validPixels,8);assert.equal(m.schema_version,1);assert.equal(m.registrationVerified,true);assert.equal(m.kind,'lichtfeld-apple-metric-depth');assert.equal(m.units,'m');assert.equal(m.representation,'camera-z');assert.equal(m.registeredTo,'color');assert.equal(m.dataset,fs.realpathSync(f.dataset));
  assert.deepEqual(m.modelSha256,{'cameras.bin':f.audit.camerasSha256,'images.bin':f.audit.imagesSha256});
  assert.equal(m.source.originalBag.sha256,before);assert.equal(hashFile(f.original),before);assert.equal(m.source.registration.originalMapping.sampledRecords,6);assert.equal(m.source.registration.independentlyValidated,false);
  for(const [i,frame] of m.frames.entries()) {
    assert.equal(frame.sourceTimestampNs,String(f.frames[i].t));assert.equal(frame.colorSha256,f.report.frames[i].sourceImageSha256);assert.equal(frame.validPixels,4);assert.equal(path.basename(frame.depth),frame.depth);
    const depth=fs.readFileSync(path.join(f.outDir,frame.depth)),mask=fs.readFileSync(path.join(f.outDir,frame.mask));
    assert.equal(sha(depth),frame.sha256);assert.equal(sha(mask),frame.maskSha256);assert.deepEqual([...mask],[0,1,1,1,0,1]);
    assert.deepEqual(Array.from({length:6},(_,j)=>depth.readFloatLE(j*4)),[0,Math.fround(1000*UNIT),Math.fround(2000*UNIT),Math.fround(3*UNIT),0,Math.fround((6000+i)*UNIT)]);
  }
  assert.deepEqual(fs.readdirSync(f.dataset).sort(),['images','sparse']);assert.equal(progress[0].stage,'source-hashes');
});
test('default capability refuses an unaudited report despite identical grids and plausible metric metadata',async t=>{
  const f=await fixture(t);assert.equal((await inspectAppleMetricDepth({dataset:f.dataset})).available,false);
  await assert.rejects(exportAppleMetricDepth({dataset:f.dataset,outDir:f.outDir}),/no pinned/);assert.equal(fs.existsSync(f.outDir),false);
});
test('exact dataset path and complete image-name set are required',async t=>{
  const f=await fixture(t);fs.writeFileSync(path.join(f.dataset,'images','extra.png'),'extra');assert.equal((await f.inspectAppleMetricDepth({dataset:f.dataset})).available,false);
  await assert.rejects(f.exportAppleMetricDepth({dataset:f.dataset,outDir:f.outDir}),/image-name set/);
  const g=await fixture(t,{changeReport:r=>r.dataset.path='dataset/images'});assert.equal((await g.inspectAppleMetricDepth({dataset:g.dataset})).available,false);
});
test('cheap inspection does not hash payloads; export rejects changed original and leaves no output',async t=>{
  const f=await fixture(t);fs.appendFileSync(f.original,'tampered');assert.equal((await f.inspectAppleMetricDepth({dataset:f.dataset})).available,true);
  await assert.rejects(f.exportAppleMetricDepth({dataset:f.dataset,outDir:f.outDir}),/sha256 mismatch/);assert.equal(fs.existsSync(f.outDir),false);
});
test('existing outputs, saved-dataset overlap and abort never modify saved data',async t=>{
  const f=await fixture(t),before=hashFile(f.reportPath);fs.mkdirSync(f.outDir);fs.writeFileSync(path.join(f.outDir,'keep'),'keep');
  await assert.rejects(f.exportAppleMetricDepth({dataset:f.dataset,outDir:f.outDir}),/already exists/);
  await assert.rejects(f.exportAppleMetricDepth({dataset:f.dataset,outDir:path.join(f.dataset,'depth')}),/overlaps/);
  const signal=AbortSignal.abort();await assert.rejects(f.exportAppleMetricDepth({dataset:f.dataset,outDir:path.join(f.root,'aborted'),signal}),/abort/i);
  assert.equal(hashFile(f.reportPath),before);assert.equal(fs.readFileSync(path.join(f.outDir,'keep'),'utf8'),'keep');
});
for(const [option,error] of [['badScale',/scale\/payload/],['badTime',/timestamp/],['omitPose',/incomplete/],['duplicateDepth',/duplicate canonical/],['learned',/payload did not decode|sensor CDR/],['badOriginalPose',/original pose payload/],['badCamera',/intrinsics differ/]]) {
  test(`repinned generated ${option} fixture is still refused by structural source verification`,async t=>{
    const f=await fixture(t,{[option]:true});await assert.rejects(f.exportAppleMetricDepth({dataset:f.dataset,outDir:f.outDir}),error);
    assert.equal(fs.existsSync(f.outDir),false);assert.ok(!fs.readdirSync(f.root).some(n=>n.includes('.part-')));
  });
}
test('dataset PNG and model tampering are rejected even when capability metadata matches',async t=>{
  const f=await fixture(t);fs.appendFileSync(path.join(f.dataset,'images','0001.png'),'x');
  await assert.rejects(f.exportAppleMetricDepth({dataset:f.dataset,outDir:f.outDir}),/PNG hash mismatch/);
  const g=await fixture(t);fs.appendFileSync(path.join(g.dataset,'sparse/0/images.bin'),'x');
  await assert.rejects(g.exportAppleMetricDepth({dataset:g.dataset,outDir:g.outDir}),/sha256 mismatch/);
});
test('unit conversion refuses malformed stride/scale/overflow or underflow and respects row padding',()=>{
  const data=Buffer.from([0xe8,3,99,99,0xd0,7,99,99]),input={data,width:1,height:2,step:4};
  const valid=sensorDepthToFloat32(input,UNIT);assert.equal(valid.depth.readFloatLE(),Math.fround(1000*UNIT));assert.equal(valid.depth.readFloatLE(4),Math.fround(2000*UNIT));
  for(const unit of [0,-1,NaN,Infinity,Number.MIN_VALUE])assert.throws(()=>sensorDepthToFloat32(input,unit),/depthUnitM|float32/);
  assert.throws(()=>sensorDepthToFloat32({...input,step:1},UNIT),/stride/);assert.throws(()=>sensorDepthToFloat32({...input,data:data.subarray(0,7)},UNIT),/stride/);
});
