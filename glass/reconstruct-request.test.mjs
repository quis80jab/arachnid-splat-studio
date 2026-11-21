import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {spawnSync} from 'node:child_process';
import {pathToFileURL,fileURLToPath} from 'node:url';
import {PROFILES,inspectPreparedDataset,snapshotReconstructionRequest} from './reconstruct-request.mjs';
import {fileSignature,matchesCapture} from './server-history.mjs';
import {APP} from './weave.mjs';
import {encodePng} from './tools/rig_bag_sample.mjs';
import {readBagIndex,readBagMessage} from './bag-review.mjs';
import {decodePreviewPixels} from './preview-pixels.js';
const FRONTEND=process.env.SPLAT_STUDIO_FRONTEND||'/Users/ben/work/splatstudio-build/orin-drone/splatstudio';
const {encodeCamerasBin,encodeImagesBin,encodePoints3DBin}=await import(pathToFileURL(path.join(FRONTEND,'test/colmap-fixture.mjs')));
const cdr=await import(pathToFileURL(path.join(FRONTEND,'main/enhanced/cdr-encode.mjs')));
const {McapWriter}=createRequire(path.join(APP,'package.json'))('@mcap/core');
const {field,record,connectionRecord,imageMessage,u8,u32le,u64le,rosTime}=await import(pathToFileURL(path.join(APP,'test/fixtures/make-bag.mjs')));
const PROFILE='lichtfeld-v0.5.3-windows-cuda',sha=b=>createHash('sha256').update(b).digest('hex');
const json=(file,value)=>fs.writeFileSync(file,JSON.stringify(value,null,2)+'\n');
const read=file=>JSON.parse(fs.readFileSync(file));
const ns=i=>String(1781310295957772289n+BigInt(i)*100000000n);
async function makeCapture(file,rows,tank){
  const chunks=[];let position=0n;
  const writer=new McapWriter({writable:{position:()=>position,write:async b=>{chunks.push(Buffer.from(b));position+=BigInt(b.length)}},useStatistics:true,useChunks:true,useChunkIndex:true,useMessageIndex:true,useSummaryOffsets:true});
  await writer.start({profile:'fixture',library:'reconstruct-v2-test'});
  const channels=new Map();
  for(const [topic,name,encoding]of tank?[
    ['/d455/color','arachnid.sensor.ColorImage','cdr'],['/d455/depth','arachnid.sensor.DepthImage','cdr'],['/arkit/pose','arachnid.geometry.TransformStamped','json'],['/d455/color/camera_info','test.CameraInfo','json']
  ]:[['/d455/color','arachnid_msgs/ColorImage','json']]){
    const schemaId=await writer.registerSchema({name,encoding:encoding==='json'?'jsonschema':'cdr',data:Buffer.from('{}')});
    channels.set(topic,await writer.registerChannel({topic,schemaId,messageEncoding:encoding,metadata:new Map()}));
  }
  for(const r of rows)await writer.addMessage({channelId:channels.get(r.topic),sequence:r.sequence||0,logTime:BigInt(r.ns),publishTime:BigInt(r.ns),data:r.data});
  await writer.end();fs.writeFileSync(file,Buffer.concat(chunks));
}
// Actual ROS v2 records with two indexed chunks. Physical order differs from
// time order; duplicate times and interleaved other-topic messages exercise
// per-topic ordinals independently of ROS Header.seq and chunk-local offsets.
function makeBagCapture(file,{encoding='bgr8',width=2,height=2,ambiguous=false}={}){
  const topic='/device_0/sensor_1/Color_0/image/data',compressed=encoding==='png',magic=Buffer.from('#ROSBAG V2.0\n');
  const time=ns=>rosTime(Number(ns/1000000000n),Number(ns%1000000000n));
  const str=s=>Buffer.concat([u32le(Buffer.byteLength(s)),Buffer.from(s)]);
  const conns=[connectionRecord(7,topic,compressed?'sensor_msgs/CompressedImage':'sensor_msgs/Image'),connectionRecord(9,ambiguous?topic:'/other/image','sensor_msgs/Image')];
  const rows=Array.from({length:16},(_,i)=>{
    const t=BigInt(ns(0))+[17n,0n,0n,1n,...Array.from({length:12},(_,j)=>BigInt(j+3))][i];
    const channels={rgb8:3,bgr8:3,rgba8:4,bgra8:4,mono8:1,'16UC1':2}[encoding];
    let data,native;
    if(compressed){
      native=encodePng({width,height,data:Buffer.alloc(width*height*3,i+10)});
      data=Buffer.concat([u32le(123),time(123000000001n),str('camera'),str('rgb8; png compressed bgr8'),u32le(native.length),native]);
    }else{
      data=imageMessage({width,height,encoding,channels,pad:3,fill:(x,y,c)=>i*10+x+y+c});
      native=data.subarray(data.length-(width*channels+3)*height);
    }
    return {t,data,native,physical:i};
  });
  const header=index=>record([field('op',u8(3)),field('index_pos',u64le(index)),field('conn_count',u32le(2)),field('chunk_count',u32le(2))]);
  let pos=magic.length+header(0).length;const records=[],infos=[];
  for(const messages of [rows.slice(0,8),rows.slice(8)]){
    const inner=[...conns],entries=new Map([[7,[]],[9,[]]]);let off=Buffer.concat(inner).length;
    for(const m of messages)for(const conn of [7,9]){
      const body=conn===7?m.data:imageMessage({width:2,height:2,encoding:'mono8',channels:1,fill:()=>222});
      const b=record([field('op',u8(2)),field('conn',u32le(conn)),field('time',time(m.t))],body);
      entries.get(conn).push({t:m.t,off});inner.push(b);off+=b.length;
    }
    const raw=Buffer.concat(inner),chunk=record([field('op',u8(5)),field('compression','none'),field('size',u32le(raw.length))],raw);
    const sorted=[...messages].sort((a,b)=>a.t<b.t?-1:a.t>b.t?1:0);
    infos.push(record([field('op',u8(6)),field('ver',u32le(1)),field('chunk_pos',u64le(pos)),field('start_time',time(sorted[0].t)),field('end_time',time(sorted.at(-1).t)),field('count',u32le(2))],
      Buffer.concat([...entries].map(([id,list])=>Buffer.concat([u32le(id),u32le(list.length)])))));
    records.push(chunk);pos+=chunk.length;
    for(const [conn,list]of entries){
      const b=record([field('op',u8(4)),field('ver',u32le(1)),field('conn',u32le(conn)),field('count',u32le(list.length))],
        Buffer.concat([...list].sort((a,b)=>a.t<b.t?-1:a.t>b.t?1:0).map(e=>Buffer.concat([time(e.t),u32le(e.off)]))));
      records.push(b);pos+=b.length;
    }
  }
  fs.writeFileSync(file,Buffer.concat([magic,header(pos),...records,...conns,...infos]));
  const selected=new Set([0,1,2,4,6,8,10,15]);
  return {topic,rows:rows.sort((a,b)=>a.t<b.t?-1:a.t>b.t?1:a.physical-b.physical).map((r,ordinal)=>({...r,ordinal})).filter(r=>selected.has(r.ordinal))};
}
async function fixture(t,{tank=false,bag=null}={}){
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'reconstruct-request-'));t.after(()=>fs.rmSync(root,{recursive:true,force:true}));
  const prep=path.join(root,'prepared'),dataset=path.join(prep,'dataset');for(const d of ['images','meta','sparse/0'])fs.mkdirSync(path.join(dataset,d),{recursive:true});
  const count=tank?64:8,camera={cameraId:1,modelId:1,width:2,height:2,params:[2,2,1,1]},images=[],frames=[],points=[],rows=[];
  const rgb=Buffer.from([30,20,10,60,50,40,90,80,70,120,110,100]),raw=Buffer.from([10,20,30,255,40,50,60,255,70,80,90,255,100,110,120,255]),depth=Buffer.alloc(8);for(let i=0;i<4;i++)depth.writeUInt16LE(1000,i*2);
  const encoded=encodePng({width:2,height:2,data:rgb});
  const file=path.join(prep,bag?'capture.bag':'capture.mcap'),bagSource=bag?makeBagCapture(file,bag):null;
  for(let i=0;i<count;i++){
    const name=String(i+1).padStart(4,'0')+'.png',heldout=i%8===0,pointId=tank?points.length+1:1;
    const image={imageId:i+1,cameraId:1,name,qvec:[1,0,0,0],tvec:[0,0,0],points2D:tank&&heldout?[]:[[0,0,pointId]]};images.push(image);
    fs.writeFileSync(path.join(dataset,'images',name),encoded);
    if(tank){
      const model={qvec:image.qvec,t:image.tvec,R:[1,0,0,0,1,0,0,0,1],opticalC2W:[1,0,0,0,1,0,0,0,1],cameraCenter:[0,0,0]};
      frames.push({name,timestamp_ns:ns(i),timestamp:ns(i),sourceOrdinal:i,pose_source:'arkit',split:heldout?'heldout':'train',seedCount:heldout?0:1,
        sourceImageSha256:sha(encoded),sourceColorPayloadSha256:sha(raw),sourceDepthPayloadSha256:sha(depth),sourcePosePayloadSha256:'a'.repeat(64),sourceDepthUnitsM:.001,
        colorLogTimeNs:String(i+1),depthLogTimeNs:String(i+2),poseLogTimeNs:String(i+3),model});
      if(!heldout)points.push({pointId,xyz:[-.5,-.5,1],rgb:[30,20,10],error:0,track:[[i+1,0]]});
      rows.push({topic:'/d455/color',ns:ns(i),sequence:i,data:cdr.encodeCdrColorImage({timestamp_ns:BigInt(ns(i)),frame_id:'color',width:2,height:2,encoding:'bgra8',data:raw})});
      rows.push({topic:'/d455/depth',ns:ns(i),data:cdr.encodeCdrDepthImage({timestamp_ns:BigInt(ns(i)),frame_id:'color',width:2,height:2,depth_scale_m:.001,data:depth})});
      rows.push({topic:'/arkit/pose',ns:ns(i),sequence:i,data:Buffer.from(JSON.stringify({translation:{x:0,y:0,z:0},rotation:{x:1,y:0,z:0,w:0}}))});
    }else{
      frames.push({name,logTime:ns(i),timestamp_ns:ns(i),publishTime:ns(i),sequence:i,sourceOrdinal:i,width:2,height:2,pose_source:'colmap-tuned'});
      if(bag){
        const r=bagSource.rows[i];Object.assign(frames.at(-1),{logTime:String(r.t),timestamp_ns:String(r.t),publishTime:String(r.t),sequence:r.ordinal,sourceOrdinal:r.ordinal,sourceColorPayloadSha256:sha(r.native)});
      }
      rows.push({topic:'/d455/color',ns:ns(i),sequence:i,data:Buffer.from(JSON.stringify({width:2,height:2,encoding:'rgb8',step:6,data:rgb.toString('base64')}))});
    }
  }
  if(tank)rows.push({topic:'/d455/color/camera_info',ns:ns(0),data:Buffer.from(JSON.stringify({width:2,height:2,fx:2,fy:2,cx:1,cy:1}))});
  else {images.reverse();points.push({pointId:1,xyz:[-.5,-.5,1],rgb:[30,20,10],error:0,track:images.map(i=>[i.imageId,0])})}
  if(!bag)await makeCapture(file,rows,tank);
  const s=fs.statSync(file),capture={id:tank?'tank':bag?'ros-bag':'orin',name:path.basename(file),path:file,bytes:s.size,mtimeMs:s.mtimeMs,sha256:sha(fs.readFileSync(file)),fileSignature:fileSignature(file),...(bag?{kind:'bag'}:{})};
  const source={...capture,topic:bagSource?.topic||'/d455/color',...(bag?{format:'bag',clockSource:'rosbag.recordTime',publishTimeSource:'derived-from-recordTime; original publish time not recorded'}:{})},frameMeta=tank?{frames}:{source,frames};
  const sync=()=>{
    fs.writeFileSync(path.join(dataset,'sparse/0/cameras.bin'),encodeCamerasBin([camera]));fs.writeFileSync(path.join(dataset,'sparse/0/images.bin'),encodeImagesBin(images));fs.writeFileSync(path.join(dataset,'sparse/0/points3D.bin'),encodePoints3DBin(points));
    json(path.join(dataset,'meta/frames.json'),frameMeta);json(path.join(dataset,'meta/geo.json'),{scale_source:tank?'arkit':'none',enu_origin_llh:null,T_enu_from_model:null,gps_sigma_m:null});
    if(tank){
      const order=images.map(i=>i.name),evaluation={testEvery:8,indexBase:0,binaryImageOrder:order,train:order.filter((_,i)=>i%8),heldout:order.filter((_,i)=>i%8===0),imagesBinSha256:sha(fs.readFileSync(path.join(dataset,'sparse/0/images.bin'))),points3DBinSha256:sha(fs.readFileSync(path.join(dataset,'sparse/0/points3D.bin')))};
      json(path.join(dataset,'meta/evaluation-split.json'),evaluation);
      json(path.join(prep,'request.json'),{schema:'arachnid.reconstruction-request/v1',state:'prepared',mode:'rgb-depth-seeded',source,evaluation,train:{testEvery:8}});
      json(path.join(prep,'report.json'),{schema:'arachnid.tank-capture-preparation/v1',derivedSource:source,frames,evaluation,calibration:{color:{width:2,height:2,fx:2,fy:2,cx:1,cy:1}},dataset:{depthSupervision:false,frames:count,points:points.length}});
    }else{
      const inventory=[];for(const dir of ['images','sparse/0'])for(const name of fs.readdirSync(path.join(dataset,dir))){const b=fs.readFileSync(path.join(dataset,dir,name));inventory.push({path:'dataset/'+dir+'/'+name,bytes:b.length,sha256:sha(b)})}
      json(path.join(prep,'request.json'),{schema:'arachnid.reconstruction-request/v1',state:'prepared',mode:'rgb-baseline',source,trainer:{argv:['--test-every','8']}});
      json(path.join(prep,'preparation.json'),{state:'prepared',contract:{conformant:true},inventory});
    }
  };sync();
  const snapshot=(options={},outDir=path.join(root,'input'))=>snapshotReconstructionRequest({capture,datasetDir:dataset,outDir,profileId:PROFILE,options});
  return {root,prep,dataset,file,capture,images,frames,points,camera,frameMeta,sync,snapshot,bagSource};
}
test('profiles are immutable, separately identify current .licht and pinned legacy PLY semantics',()=>{
  assert.equal(PROFILES[PROFILE].available,true);assert.equal(PROFILES[PROFILE].executableSha256.length,64);
  assert.equal(PROFILES['lichtfeld-current-fork-cuda'].available,false);assert.match(PROFILES['lichtfeld-current-fork-cuda'].checkpoint,/project\.licht$/);
  assert.throws(()=>{PROFILES[PROFILE].available=false},TypeError);
});
test('inspection exposes UI counts and preserves binary order rather than sorting names',async t=>{
  const f=await fixture(t),r=await inspectPreparedDataset(f.dataset);
  assert.deepEqual([r.frames,r.trainFrames,r.heldoutFrames,r.testEvery],[8,7,1,8]);assert.deepEqual(r.evaluation.heldout,['0008.png']);
  assert.equal(r.frameRecords[0].imageId,8);assert.equal(r.frameRecords[0].timestamp_ns,ns(7));assert.match(r.initialization,/full capture/);
  assert.equal(r.initializationProvenance.trainOnlySeed,false);assert.equal(r.scaleSource,'none');assert.equal(r.frameRecords[0].clock.isUtc,false);
});
test('snapshot is portable, deterministic, frozen, hash-verified and history-signature compatible',async t=>{
  const f=await fixture(t),a=await f.snapshot(),b=await f.snapshot({},path.join(f.root,'second'));
  assert.equal(a.requestHash,b.requestHash);assert.equal(a.requestHash,sha(fs.readFileSync(a.requestPath)));assert.equal(a.request.source.fileSignature,fileSignature(f.file));
  assert.equal(matchesCapture(a.request.source,f.capture),true);assert.equal(a.request.source.path,undefined);
  assert.equal(a.request.dataset.root,'dataset');assert.equal(a.request.trainer.profileId,PROFILE);assert.equal(a.request.trainer.binarySha256,PROFILES[PROFILE].executableSha256);
  assert.equal(a.request.job_kind,'reconstruct_v2');assert.equal(a.request.resources.timeoutSeconds,1200);
  for(const item of a.request.dataset.inventory){const bytes=fs.readFileSync(path.join(a.datasetDir,item.path));assert.equal(bytes.length,item.bytes);assert.equal(sha(bytes),item.sha256);assert.ok(!path.isAbsolute(item.path));}
  assert.ok(!JSON.stringify(a.request).includes(f.root));assert.throws(()=>a.request.dataset.frames.push({}),TypeError);
  assert.equal(a.request.depth.status,'unavailable');assert.equal(a.request.thermal.status,'unavailable');assert.equal(a.request.exports,undefined);
  assert.deepEqual(fs.readdirSync(path.dirname(a.requestPath)).sort(),['dataset','optimization.json','request.json']);
});
test('short iteration requests carry full pinned RAW optimization and final save/eval schedule',async t=>{
  const f=await fixture(t),{request,requestPath}=await f.snapshot({iterations:20,maxGaussians:75000});
  const config=read(path.join(path.dirname(requestPath),'optimization.json'));
  assert.equal(config.optimization,undefined);assert.equal(Object.keys(config).length,83);assert.equal(config.iterations,20);assert.equal(config.max_cap,75000);
  assert.deepEqual(config.eval_steps,[20]);assert.deepEqual(config.save_steps,[20]);assert.equal(config.use_depth_loss,false);assert.equal(config.enable_eval,true);
  assert.deepEqual(request.trainer.argv.slice(-2),['--config','optimization.json']);assert.equal(request.trainer.optimizationConfigSha256,sha(fs.readFileSync(path.join(path.dirname(requestPath),'optimization.json'))));
  assert.deepEqual(config,request.trainer.optimizationConfig);assert.equal(request.trainer.evaluationSchedule.requestedFinalEvaluation,true);
  assert.equal(request.profile.optimizationTemplate.sourceCheckpointSha256,'d5ba60bd113b5a5699af1ad865f70fb508e7671dbd29f39bd720db0a65334c34');
});
test('unknown/unavailable profiles and arbitrary strategy/depth/config/split requests refuse',async t=>{
  const f=await fixture(t);
  for(const profileId of ['missing','lichtfeld-current-fork-cuda','__proto__'])await assert.rejects(snapshotReconstructionRequest({profileId}),/profile/);
  for(const options of [{iterations:0},{iterations:7001},{iterations:1.5},{maxGaussians:49999},{maxGaussians:1500001},{strategy:'mcmc'},{depthMode:'pearson'},{testEvery:2},{config:'evil'},{iterations:'20'}])await assert.rejects(f.snapshot(options),/Options|Unsupported/);
});
test('modified calibration, nonunit/NaN poses, unknown camera models and trailing bytes refuse',async t=>{
  const f=await fixture(t);
  f.camera.params[0]=-1;f.sync();await assert.rejects(inspectPreparedDataset(f.dataset),/calibration/);f.camera.params[0]=2;
  f.images[0].qvec=[0,0,0,0];f.sync();await assert.rejects(inspectPreparedDataset(f.dataset),/pose/);f.images[0].qvec=[1,0,0,0];
  f.images[0].tvec[0]=NaN;f.sync();await assert.rejects(inspectPreparedDataset(f.dataset),/pose/);f.images[0].tvec[0]=0;f.sync();
  const p=path.join(f.dataset,'sparse/0/cameras.bin'),b=fs.readFileSync(p);b.writeInt32LE(99,12);fs.writeFileSync(p,b);await assert.rejects(inspectPreparedDataset(f.dataset),/unknown camera model/);f.sync();
  fs.appendFileSync(p,Buffer.from([1]));await assert.rejects(inspectPreparedDataset(f.dataset),/Trailing/);
});
test('missing frame identities, numeric rounded clocks and incomplete source image sets refuse',async t=>{
  const f=await fixture(t),first=f.frames[0];first.timestamp_ns=Number(ns(0));f.sync();await assert.rejects(inspectPreparedDataset(f.dataset),/exact unsigned/);
  first.timestamp_ns=ns(0);first.sourceOrdinal=-1;f.sync();await assert.rejects(inspectPreparedDataset(f.dataset),/ordinal/);first.sourceOrdinal=0;f.sync();
  fs.unlinkSync(path.join(f.dataset,'images',first.name));await assert.rejects(inspectPreparedDataset(f.dataset),/complete frame/);
});
test('prepared dataset hashes detect modified image bytes even at unchanged dimensions',async t=>{
  const f=await fixture(t),image=path.join(f.dataset,'images',f.images[0].name);
  fs.writeFileSync(image,encodePng({width:2,height:2,data:Buffer.alloc(12,9)}));await assert.rejects(f.snapshot(),/modified since preparation/);
});
test('source hashes, full signature and legacy signature inputs detect mutation',async t=>{
  const f=await fixture(t);f.capture.sha256='0'.repeat(64);await assert.rejects(f.snapshot(),/Source hash/);f.capture.sha256=sha(fs.readFileSync(f.file));
  f.capture.fileSignature='1:2:3:4:5:6';await assert.rejects(f.snapshot(),/signature/);
  f.capture.fileSignature=`${f.capture.bytes}:${f.capture.mtimeMs}`;const r=await f.snapshot();assert.equal(r.request.source.fileSignature,fileSignature(f.file));
});
test('source timestamp mismatch is rejected even when preparation metadata agrees internally',async t=>{
  const f=await fixture(t);f.frames[0].timestamp_ns=ns(99);f.frames[0].logTime=ns(99);f.sync();
  await assert.rejects(f.snapshot(),/timestamp differs/);assert.equal(fs.existsSync(path.join(f.root,'input')),false);
});
test('ROS bag source verification accepts native raw and compressed color with truthful derived clocks',async t=>{
  for(const encoding of ['rgb8','bgr8','rgba8','bgra8','mono8','png'])await t.test(encoding,async t=>{
    const f=await fixture(t,{bag:{encoding}}),inspection=await inspectPreparedDataset(f.dataset);
    assert.deepEqual([inspection.frames,inspection.trainFrames,inspection.heldoutFrames],[8,7,1]);
    for(const frame of inspection.frameRecords){
      assert.equal(frame.clock.source,'rosbag.recordTime');assert.equal(frame.clock.isUtc,false);
      assert.equal(frame.clock.publishTimeSource,'derived-from-recordTime; original publish time not recorded');
      assert.equal(frame.publishTime_ns,frame.timestamp_ns);
    }
    const index=await readBagIndex(f.file),timeline=new Map(index.timelines).get(7);
    assert.equal(index.chunkCount,2);assert.equal(timeline.length,16);
    assert.equal(timeline[0].t,timeline[1].t);assert.notEqual(timeline.at(-1).ordinal,15);
    const decoded=await readBagMessage(f.file,7,15);
    assert.equal(decoded.timeNs,f.bagSource.rows.at(-1).t.toString());
    assert.deepEqual(Buffer.from(decoded.decoded.data,'base64'),f.bagSource.rows.at(-1).native);
    const {request,requestHash,requestPath}=await f.snapshot({iterations:1});
    assert.equal(requestHash,sha(fs.readFileSync(requestPath)));assert.equal(matchesCapture(request.source,f.capture),true);
    assert.equal(request.source.format,'bag');assert.equal(request.source.topic,f.bagSource.topic);
    assert.equal(request.source.clockSource,'rosbag.recordTime');
    assert.equal(request.source.publishTimeSource,'derived-from-recordTime; original publish time not recorded');
    assert.equal(request.source.clockVerification.verified,true);assert.equal(request.source.clockVerification.frames,8);
    assert.match(request.source.clockVerification.comparison,/publish time and sequence are derived/);
    for(const frame of request.dataset.frames){
      const original=f.bagSource.rows.find(r=>r.ordinal===frame.sourceOrdinal);
      assert.equal(frame.captureOrdinal,original.ordinal);assert.equal(frame.logTime_ns,String(original.t));
      assert.equal(frame.publishTime_ns,frame.logTime_ns);assert.equal(frame.sourceColorPayloadSha256,sha(original.native));
      assert.equal(Object.hasOwn(frame,'captureSequence'),false,'ROS Header.seq is not an original bag framing sequence');
    }
  });
});
test('ROS bag exact record time, derived publish time and derived sequence are enforced',async t=>{
  for(const [label,change,error]of [
    ['one nanosecond change',frame=>{const wrong=String(BigInt(frame.logTime)+1n);assert.equal(Number(wrong),Number(frame.logTime));Object.assign(frame,{logTime:wrong,timestamp_ns:wrong,publishTime:wrong})},/timestamp differs.*ROS bag/],
    ['rounded numeric clock',frame=>{frame.timestamp_ns=Number(frame.timestamp_ns)},/exact unsigned/],
    ['independent publish time',frame=>{frame.publishTime=String(BigInt(frame.logTime)+1n)},/derived publish time/],
    ['unrelated sequence',frame=>{frame.sequence=123},/derived sequence/],
  ])await t.test(label,async t=>{
    const f=await fixture(t,{bag:{}});change(f.frames[0]);f.sync();await assert.rejects(f.snapshot(),error);
    assert.equal(fs.existsSync(path.join(f.root,'input')),false);assert.equal(fs.existsSync(path.join(f.root,'input.part')),false);
  });
});
test('ROS bag snapshot passes the Python worker read-only request validator',async t=>{
  const f=await fixture(t,{bag:{}}),r=await f.snapshot({iterations:1});
  const script="import sys\nfrom pathlib import Path\nsys.path.insert(0, sys.argv[1])\nfrom reconstruct_v2_worker import load_request\nrequest, root = load_request(Path(sys.argv[2]), sys.argv[3])\nassert request['source']['format'] == 'bag'\nassert all('captureSequence' not in f for f in request['dataset']['frames'])\n";
  const result=spawnSync('python3',['-B','-c',script,fileURLToPath(new URL('./tools',import.meta.url)),fs.realpathSync(r.requestPath),r.requestHash],{encoding:'utf8',timeout:30000});
  assert.ifError(result.error);assert.equal(result.status,0,result.stderr||result.stdout);
});
test('real cached ROS bag verifies an RGB SfM prepared model fixture against native images',async t=>{
  // This exercises source verification with real sensor bytes, not COLMAP pose
  // recovery or its quality gate. Camera poses/tracks remain explicit fixtures.
  const file=fileURLToPath(new URL('./workspace/inputs/scan-mobile.bag',import.meta.url));
  const before=fileSignature(file),stat=fs.statSync(file),index=await readBagIndex(file);
  t.after(()=>assert.equal(fileSignature(file),before,'native bag stays unchanged'));
  const channel=index.channels.find(c=>c.topic.endsWith('/Color_0/image/data'));
  assert.ok(channel,'real bag has its recorded ROS color image topic');
  const timeline=new Map(index.timelines).get(channel.id);assert.ok(timeline.length>=8);
  const f=await fixture(t,{bag:{}});
  Object.assign(f.capture,{id:'native-bag-model-fixture',name:path.basename(file),path:file,bytes:stat.size,mtimeMs:stat.mtimeMs,fileSignature:before,sha256:sha(fs.readFileSync(file))});
  Object.assign(f.frameMeta.source,f.capture,{topic:channel.topic});
  for(let i=0;i<f.frames.length;i++){
    const ordinal=Math.round(i*(timeline.length-1)/(f.frames.length-1)),message=await readBagMessage(file,channel.id,ordinal),d=message.decoded;
    const native=Buffer.from(d.data,'base64'),rgba=decodePreviewPixels(d,native),rgb=Buffer.alloc(d.width*d.height*3);
    for(let p=0;p<d.width*d.height;p++)rgb.set(rgba.subarray(p*4,p*4+3),p*3);
    const png=encodePng({width:d.width,height:d.height,data:rgb}),frame=f.frames[i];
    fs.writeFileSync(path.join(f.dataset,'images',frame.name),png);
    Object.assign(frame,{sourceOrdinal:ordinal,sequence:ordinal,logTime:message.timeNs,publishTime:message.timeNs,timestamp_ns:message.timeNs,width:d.width,height:d.height,
      sourceColorPayloadSha256:sha(native),sourceImageSha256:sha(png)});
    if(i===0)Object.assign(f.camera,{width:d.width,height:d.height,params:[d.width,d.height,d.width/2,d.height/2]});
  }
  f.sync();
  const inspected=await inspectPreparedDataset(f.dataset),r=await f.snapshot({iterations:1});
  assert.equal(inspected.initializationProvenance.kind,'rgb-sfm');assert.equal(r.request.source.clockVerification.frames,8);
  assert.equal(r.request.source.sha256,f.capture.sha256);assert.equal(r.request.source.topic,channel.topic);
  for(const frame of r.request.dataset.frames){
    assert.equal(frame.timestamp_ns,timeline[frame.sourceOrdinal].t);assert.equal(frame.clock.source,'rosbag.recordTime');
    assert.equal(Object.hasOwn(frame,'captureSequence'),false);
  }
  const original={...f.frames[0]},wrong=String(BigInt(original.logTime)+1n);
  Object.assign(f.frames[0],{timestamp_ns:wrong,logTime:wrong,publishTime:wrong});f.sync();
  await assert.rejects(f.snapshot({},path.join(f.root,'bad-clock')),/timestamp differs.*ROS bag/);
  Object.assign(f.frames[0],original,{sourceColorPayloadSha256:'0'.repeat(64)});f.sync();
  await assert.rejects(f.snapshot({},path.join(f.root,'bad-pixels')),/color pixels differ/);
  t.diagnostic(`Native bag: ${stat.size} bytes; ${timeline.length} recorded color frames; eight selected frames verified at ${f.camera.width}x${f.camera.height}. Model geometry is a fixture.`);
});
test('ROS bag hashes bind original decoded color bytes including stride padding',async t=>{
  for(const [label,change,error]of [
    ['missing hash',f=>{delete f.frames[0].sourceColorPayloadSha256},/Missing ROS bag source color/],
    ['changed pixel hash',f=>{f.frames[0].sourceColorPayloadSha256='0'.repeat(64)},/color pixels differ/],
    ['padding stripped',f=>{const b=f.bagSource.rows[0].native;f.frames[0].sourceColorPayloadSha256=sha(Buffer.concat([b.subarray(0,6),b.subarray(9,15)]))},/color pixels differ/],
    ['prepared PNG hash substituted',f=>{f.frames[0].sourceColorPayloadSha256=sha(fs.readFileSync(path.join(f.dataset,'images',f.frames[0].name)))},/color pixels differ/],
  ])await t.test(label,async t=>{
    const f=await fixture(t,{bag:{}});change(f);f.sync();await assert.rejects(f.snapshot(),error);
  });
});
test('ROS bag ordinals select exact topic messages even for duplicate record times',async t=>{
  const f=await fixture(t,{bag:{}});assert.equal(f.frames[0].logTime,f.frames[1].logTime);
  for(const i of [0,1]){f.frames[i].sourceOrdinal=1-i;f.frames[i].sequence=1-i}f.sync();
  await assert.rejects(f.snapshot(),/color pixels differ/);
  for(const i of [0,1]){f.frames[i].sourceOrdinal=i;f.frames[i].sequence=i}
  f.frames[0].sourceOrdinal=16;f.frames[0].sequence=16;f.sync();await assert.rejects(f.snapshot(),/ordinal is missing/);
});
test('ROS bag source dimensions and color encoding are verified against native messages',async t=>{
  for(const encoding of ['bgr8','png'])await t.test(encoding+' dimensions',async t=>{
    const f=await fixture(t,{bag:{encoding,width:3}});await assert.rejects(f.snapshot(),/Source frame dimensions/);
  });
  await t.test('depth is not color',async t=>{
    const f=await fixture(t,{bag:{encoding:'16UC1'}});await assert.rejects(f.snapshot(),/Unsupported ROS bag color encoding/);
  });
  await t.test('manifest dimensions required',async t=>{
    const f=await fixture(t,{bag:{}});delete f.frames[0].width;f.sync();await assert.rejects(inspectPreparedDataset(f.dataset),/ROS bag frame dimensions/);
  });
});
test('ROS bag source topic, format, clock provenance and preparation identity cannot be relabeled',async t=>{
  for(const [label,change,error]of [
    ['missing topic',f=>{delete f.frameMeta.source.topic},/Missing ROS bag source topic/],
    ['wrong topic',f=>{f.frameMeta.source.topic='/missing/image'},/prepared ROS image topic/],
    ['other image topic',f=>{f.frameMeta.source.topic='/other/image'},/color pixels differ/],
    ['unknown format',f=>{f.frameMeta.source.format='unknown'},/Unknown preparation source format/],
    ['missing bag format',f=>{delete f.frameMeta.source.format},/source format differs/],
    ['null format',f=>{f.frameMeta.source.format=null},/Unknown preparation source format/],
    ['missing catalog kind',f=>{delete f.capture.kind},/source format differs/],
    ['wrong catalog kind',f=>{f.capture.kind='mcap'},/source format differs/],
    ['wrong format',f=>{f.frameMeta.source.format='mcap'},/source format differs/],
    ['invented clock',f=>{f.frameMeta.source.clockSource='mcap.logTime'},/source clock provenance/],
    ['invented original publish clock',f=>{f.frameMeta.source.publishTimeSource='rosbag.publishTime'},/source clock provenance/],
    ['missing file signature',f=>{delete f.frameMeta.source.fileSignature},/file signature/],
    ['wrong file signature',f=>{f.frameMeta.source.fileSignature='1:2:3:4:5:6'},/file signature changed/],
    ['wrong source bytes',f=>{f.frameMeta.source.bytes++},/Source bytes changed/],
    ['wrong source mtime',f=>{f.frameMeta.source.mtimeMs+=1000},/Source mtime changed/],
    ['wrong source SHA',f=>{f.frameMeta.source.sha256='0'.repeat(64)},/Source hash changed/],
    ['wrong catalog SHA',f=>{f.capture.sha256='0'.repeat(64)},/Source hash changed/],
  ])await t.test(label,async t=>{
    const f=await fixture(t,{bag:{}});change(f);f.sync();await assert.rejects(f.snapshot(),error);
  });
  await t.test('ambiguous topic connections refuse',async t=>{
    const f=await fixture(t,{bag:{ambiguous:true}});await assert.rejects(f.snapshot(),/unambiguous prepared ROS image topic/);
  });
});
test('ROS bag source identity remains locked through snapshot installation',async t=>{
  const f=await fixture(t,{bag:{}}),copy=fs.copyFileSync;let changed=false;
  fs.copyFileSync=(from,to,...args)=>{copy(from,to,...args);if(!changed){changed=true;fs.appendFileSync(f.file,Buffer.from([0]))}};
  try{await assert.rejects(f.snapshot(),/Source modified/)}finally{fs.copyFileSync=copy}
  assert.equal(fs.existsSync(path.join(f.root,'input')),false);assert.equal(fs.existsSync(path.join(f.root,'input.part')),false);
});
test('MCAP retains independent original publish-time and sequence verification',async t=>{
  const f=await fixture(t);f.frames[0].publishTime=String(BigInt(f.frames[0].logTime)+1n);f.sync();await assert.rejects(f.snapshot(),/timestamp differs from exact MCAP clock/);
  f.frames[0].publishTime=f.frames[0].logTime;f.frames[0].sequence=999;f.sync();await assert.rejects(f.snapshot(),/source sequence differs from MCAP/);
  f.frames[0].sequence=0;f.frameMeta.source.format='unknown';f.sync();await assert.rejects(f.snapshot(),/Unknown preparation source format/);
});
test('Tank train-only RGB-D initialization is checked against real native pixels',async t=>{
  const f=await fixture(t,{tank:true}),r=await f.snapshot({iterations:1});
  assert.equal(r.request.dataset.initialization.trainOnlySeed,true);assert.equal(r.request.dataset.initialization.heldoutSeedTracks,0);
  assert.equal(r.request.dataset.scale.units,'meters');assert.equal(r.request.dataset.scale.externallyVerified,false);
  assert.deepEqual([r.request.dataset.evaluation.train.length,r.request.dataset.evaluation.heldout.length],[56,8]);
});
test('Tank heldout seeds cannot pass even with refreshed preparation hashes',async t=>{
  const f=await fixture(t,{tank:true});f.images[0].points2D=f.images[1].points2D;f.images[1].points2D=[];f.points[0].track=[[1,0]];
  f.frames[0].seedCount=1;f.frames[1].seedCount=0;f.sync();await assert.rejects(f.snapshot(),/Heldout RGB-D seed leakage/);
});
test('Tank seed coordinates and colors must match actual training RGB-D',async t=>{
  const f=await fixture(t,{tank:true});f.points[0].xyz[0]+=1;f.sync();await assert.rejects(f.snapshot(),/seed differs/);
  f.points[0].xyz[0]-=1;f.points[0].rgb[0]=0;f.sync();await assert.rejects(f.snapshot(),/color differs/);
});
test('Tank finite but incorrect extrinsics cannot hide behind matching metadata q/t',async t=>{
  const f=await fixture(t,{tank:true});f.images[1].tvec=[1,0,0];f.frames[1].model.t=[1,0,0];f.sync();
  await assert.rejects(f.snapshot(),/optical pose is inconsistent/);
});
test('Tank evaluation interval cannot be changed through request or audit metadata',async t=>{
  const f=await fixture(t,{tank:true});await assert.rejects(f.snapshot({testEvery:32}),/locked evaluation/);
  const p=path.join(f.dataset,'meta/evaluation-split.json'),r=read(p);r.testEvery=32;json(p,r);await assert.rejects(inspectPreparedDataset(f.dataset),/split changed/);
});
test('symlinks, escaped image names and unallowlisted depth inputs refuse',async t=>{
  const f=await fixture(t),image=path.join(f.dataset,'images',f.images[0].name),original=fs.readFileSync(image),outside=path.join(f.root,'outside.png');fs.writeFileSync(outside,original);fs.unlinkSync(image);fs.symlinkSync(outside,image);
  await assert.rejects(inspectPreparedDataset(f.dataset),/Symlink/);fs.unlinkSync(image);fs.writeFileSync(image,original);
  f.images[0].name='../outside.png';fs.writeFileSync(path.join(f.dataset,'sparse/0/images.bin'),encodeImagesBin(f.images));await assert.rejects(inspectPreparedDataset(f.dataset),/disagree|escaped/);f.images[0].name=f.frames.at(-1).name;f.sync();
  fs.mkdirSync(path.join(f.dataset,'depth'));await assert.rejects(inspectPreparedDataset(f.dataset),/unavailable/);
});
test('preexisting output/staging is preserved and copy corruption cannot install partial output',async t=>{
  const f=await fixture(t),out=path.join(f.root,'input');fs.mkdirSync(out+'.part');fs.writeFileSync(out+'.part/sentinel','other owner');await assert.rejects(f.snapshot(),/already exists/);assert.equal(fs.readFileSync(out+'.part/sentinel','utf8'),'other owner');fs.rmSync(out+'.part',{recursive:true});
  const copy=fs.copyFileSync;let corrupted=false;fs.copyFileSync=(from,to,...args)=>{copy(from,to,...args);if(!corrupted&&to.includes('input.part')){fs.appendFileSync(to,Buffer.from([42]));corrupted=true}};
  try{await assert.rejects(f.snapshot(),/Snapshot bytes|JPEG|PNG|Trailing/)}finally{fs.copyFileSync=copy}
  assert.equal(fs.existsSync(out),false);assert.equal(fs.existsSync(out+'.part'),false);
});
test('source modification during snapshot cannot install an immutable request',async t=>{
  const f=await fixture(t),copy=fs.copyFileSync;let changed=false;
  fs.copyFileSync=(from,to,...args)=>{copy(from,to,...args);if(!changed){changed=true;fs.appendFileSync(f.file,Buffer.from([0]))}};
  try{await assert.rejects(f.snapshot(),/Source modified/)}finally{fs.copyFileSync=copy}
  assert.equal(fs.existsSync(path.join(f.root,'input')),false);assert.equal(fs.existsSync(path.join(f.root,'input.part')),false);
});
test('same bytes and restored mtime at a replacement inode revoke source signature',async t=>{
  const f=await fixture(t),stat=fs.statSync(f.file),bytes=fs.readFileSync(f.file),replacement=f.file+'.replacement';
  fs.writeFileSync(replacement,bytes);fs.utimesSync(replacement,stat.atime,stat.mtime);fs.renameSync(replacement,f.file);
  // Match the actual float mtime so the exact inode/ctime signature is tested.
  f.capture.mtimeMs=fs.statSync(f.file).mtimeMs;f.frameMeta.source.mtimeMs=f.capture.mtimeMs;f.sync();
  await assert.rejects(f.snapshot(),/signature/);
});

const realDatasets=[
  {id:'orin-jun13',root:'workspace/reconstruction/7a1bb7d3-f9f8-4a50-b36b-3714deef0362',file:'/Users/ben/Library/Application Support/arachnid-splat-studio-app/samples/inputs/scan.mcap',count:32,every:8,held:['0027.jpg','0031.jpg','0016.jpg','0008.jpg']},
  {id:'ipad-tank-may27',root:'workspace/tank-test/ipad-may27-64-split',count:64,every:8},
  {id:'ipad-tank-may27-256',root:'workspace/tank-test/ipad-may27-256-split',count:256,every:32}
];
for(const real of realDatasets)test(`real ${real.id} preparation snapshots exact clocks, split and initialization`,{timeout:60000},async t=>{
  const root=path.join(path.dirname(fileURLToPath(import.meta.url)),real.root),file=real.file||path.join(root,'tank-real.mcap');
  if(!fs.existsSync(path.join(root,'dataset'))||!fs.existsSync(file)){t.skip('existing real capture/preparation not available');return}
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),'reconstruct-real-test-'));t.after(()=>fs.rmSync(dir,{recursive:true,force:true}));
  const capture={id:real.id,name:path.basename(file),path:file,fileSignature:fileSignature(file)};
  const r=await snapshotReconstructionRequest({capture,datasetDir:path.join(root,'dataset'),outDir:path.join(dir,'input'),profileId:PROFILE,options:{iterations:20}});
  assert.equal(r.request.source.clockVerification.frames,real.count);assert.equal(r.request.source.clockVerification.verified,true);assert.equal(matchesCapture(r.request.source,capture),true);
  assert.equal(r.request.dataset.evaluation.testEvery,real.every);assert.equal(r.request.dataset.frames.length,real.count);
  if(real.held)assert.deepEqual(r.request.dataset.evaluation.heldout,real.held);
  else {assert.equal(r.request.dataset.evaluation.heldout.length,8);assert.equal(r.request.dataset.initialization.heldoutSeedTracks,0)}
  assert.equal(r.request.dataset.initialization.trainOnlySeed,!real.held);assert.equal(r.requestHash,sha(fs.readFileSync(r.requestPath)));
  assert.deepEqual(r.request.trainer.optimizationConfig.eval_steps,[20]);assert.deepEqual(r.request.trainer.optimizationConfig.save_steps,[20]);
});
test('a capture signature stored before a reboot (legacy dev-prefixed form) still authorizes the snapshot',async t=>{
  const f=await fixture(t),s=fs.statSync(f.file,{bigint:true});
  f.capture.fileSignature=[s.dev+5n,s.ino,s.mode,s.size,s.mtimeNs,s.ctimeNs].join(':');
  const r=await f.snapshot();assert.equal(r.request.source.fileSignature,fileSignature(f.file));assert.match(r.request.source.fileSignature,/^v2:/);
  const g=await fixture(t),u=fs.statSync(g.file,{bigint:true});
  g.capture.fileSignature=[u.dev+5n,u.ino+1n,u.mode,u.size,u.mtimeNs,u.ctimeNs].join(':');await assert.rejects(g.snapshot(),/signature/);
});
