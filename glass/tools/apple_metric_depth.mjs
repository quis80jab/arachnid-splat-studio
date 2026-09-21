#!/usr/bin/env node
/** Bounded, CPU-only sensor export. No fitting, learned depth, filling or resize.
 * Public API: inspectAppleMetricDepth({dataset});
 * exportAppleMetricDepth({dataset,outDir,signal,onProgress}) -> {manifest,frames}.
 * CLI: node tools/apple_metric_depth.mjs DATASET NEW_OUTPUT_DIRECTORY
 *
 * Only reviewed, content-pinned sources are capabilities. A report's assertion
 * of equal intrinsics or a /d455 topic name is never an alignment certificate.
 * The default registry contains only the audited iPad tank preparation below.
 * createAppleMetricDepthExporter is a TRUSTED-CODE registry seam for isolated
 * generated fixtures/future reviewed adapters, never a request/CLI parameter.
 *
 * manifest.json v1: raw LE float32 camera-z metres, row-major, 0 invalid;
 * direct-child .mask.u8 files contain 0 invalid / 1 valid. Per-frame sha256 is
 * the depth-file hash; colorSha256 hashes the exact original dataset PNG.
 * source.model hashes bind the original COLMAP calibration and W2C poses.
 * This proves source mapping, not independently measured physical accuracy.
 */
import fs from 'node:fs';
import path from 'node:path';
import {createHash, randomUUID} from 'node:crypto';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {PNG} from 'pngjs';
import {APP, openRecording} from '../weave.mjs';
import {decodeArachnidPayload} from '../reader/scan-viewer.js';
import {cameraInfo, decodeTransform, rosTimeExact} from './rig_bag_sample.mjs';

const FRONTEND = process.env.SPLAT_STUDIO_FRONTEND || '/Users/ben/work/splatstudio-build/orin-drone/splatstudio';
const bag = await import(pathToFileURL(path.join(APP, 'lib/rosbag.mjs')));
const colmap = await import(pathToFileURL(path.join(FRONTEND, 'main/poses/colmap-bin.mjs')));
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SCANNER = '/Users/ben/work/splatstudio-build/orin-drone/ipad-scanner/ArachnidScanner/Sources';
const LIMITS = Object.freeze({frames:256, pixels:1048576, reportBytes:4*1024*1024, mcapBytes:256*1024*1024, bagBytes:4*1024**3, modelBytes:64*1024*1024});
const TOPICS = Object.freeze({color:'/device_0/sensor_1/Color_0/image/data', depth:'/device_0/sensor_0/Depth_0/image/data', pose:'/device_0/sensor_2/Pose_0/pose/transform/data', colorInfo:'/device_0/sensor_1/Color_0/info/camera_info', depthInfo:'/device_0/sensor_0/Depth_0/info/camera_info'});
const TANK_AUDIT = {
  id:'ipad-may27-tank256-source-audit-v1',
  sourceId:'ipad-pro-m4/arachnid-2026-05-27T19-14-33Z/scan.bag',
  reportSha256:'1528ea6992fdb91d5c8b0d91995d9c259c0ca3ad76fec183f632984f34d98858',
  originalSha256:'d0ef35a6100330b8e5979ffc38cf63cd79fedcfd764ffcdb5f2ce2a294e31a87',
  mcapSha256:'2985c79805552a69c2aaa0207569ee69325e0f0833a59bb62f91bb2d5ee6c8e9',
  camerasSha256:'2d3af6d69aa263e10b0d1e3c072941d72d7c78969c893a7c2a6b548c19866636',
  imagesSha256:'cbb3e5324caf9311199113d637fba816893be566acf595f2fcf8d728822f6cd6',
  depthUnitM:0.0010000000474974513,
  sourceCode:[
    {path:path.join(SCANNER,'RSPipeline.swift'),sha256:'c9ef17a01d6b729cb0843c0d8b21e403a24f8900e859ce895c323146e87f02b6',lines:'240-326,341-387',role:'same ARFrame camera, pose and sceneDepth; confidence filtering and uint16 mm quantization'},
    {path:path.join(SCANNER,'RSBagRecorder.swift'),sha256:'5b8e471b1456c8753af6f1d6df4cf1f07dc34522ae6437cabaeaeac16347ab4c',lines:'104-196,351-420,653-698',role:'color resampled to depth grid, scaled calibration, per-frame depth_units'},
    {path:path.join(ROOT,'tools/tank_capture_prepare.mjs'),sha256:'fad379c2ac7fa2004efb06c09ff6759aa36c95fad1d60f2b80def4549943775a',lines:'36-41,111-125,205-219',role:'original recorder-time/ordinal pose mapping and optical C2W inversion to COLMAP W2C'}
  ],
};
const sha = b => createHash('sha256').update(b).digest('hex');
const assert = (ok, message) => {if (!ok) throw Error(message);};
const stop = signal => signal?.throwIfAborted();
const hashPattern = /^[a-f0-9]{64}$/;
const decimal = v => typeof v === 'string' && /^(0|[1-9][0-9]*)$/.test(v) && BigInt(v) <= 0xffffffffffffffffn;
const directName = n => typeof n === 'string' && /^[A-Za-z0-9][A-Za-z0-9_.-]*$/.test(n) && n !== '.' && n !== '..';
const same = (a,b) => JSON.stringify(a) === JSON.stringify(b);
const within = (child,parent) => child === parent || child.startsWith(parent + path.sep);
const near = (a,b,what,tol=1e-9) => assert(Array.isArray(a)&&Array.isArray(b)&&a.length===b.length&&a.every((v,i)=>Number.isFinite(v)&&Number.isFinite(b[i])&&Math.abs(v-b[i])<=tol),what);
const transpose = r => [r[0],r[3],r[6],r[1],r[4],r[7],r[2],r[5],r[8]];
const mv = (r,p) => [0,1,2].map(i=>r[3*i]*p[0]+r[3*i+1]*p[1]+r[3*i+2]*p[2]);
function fileStat(file,cap) {const s=fs.statSync(file);assert(s.isFile()&&s.size<=cap,`file exceeds bound or is not regular: ${file}`);return s;}
function unchanged(a,b) {return ['size','mtimeMs','ctimeMs','ino','dev'].every(k=>a[k]===b[k]);}
async function pinFile(file,expected,cap,signal) {
  assert(hashPattern.test(expected),'missing audited sha256'); stop(signal);
  const before=fileStat(file,cap),h=createHash('sha256');
  for await(const chunk of fs.createReadStream(file,{highWaterMark:1024*1024})) {stop(signal);h.update(chunk);}
  assert(unchanged(before,fs.statSync(file)),`source changed while hashing: ${file}`);
  assert(h.digest('hex')===expected,`sha256 mismatch: ${file}`);
  return {path:file,sha256:expected,bytes:before.size,stat:before};
}
function publicPin({stat,...pin}) {return pin;}
function validateCalibration(c) {
  assert(c&&Number.isInteger(c.width)&&Number.isInteger(c.height)&&c.width>0&&c.height>0&&c.width*c.height<=LIMITS.pixels,'invalid/bounded calibration dimensions');
  assert(['fx','fy','cx','cy'].every(k=>Number.isFinite(c[k]))&&c.fx>0&&c.fy>0,'invalid camera intrinsics');
  assert(Array.isArray(c.D)&&c.D.length===5&&c.D.every(v=>v===0),'only audited undistorted sceneDepth grids are supported');
  near(c.K,[c.fx,0,c.cx,0,c.fy,c.cy,0,0,1],'calibration K differs');
}
function calibrationMatches(a,b) {
  validateCalibration(a);validateCalibration(b);
  assert(['width','height','fx','fy','cx','cy'].every(k=>a[k]===b[k])&&same(a.K,b.K)&&same(a.D,b.D),'camera calibration mismatch');
}
function resolveInput(dataset,audits) {
  assert(typeof dataset==='string'&&path.isAbsolute(dataset),'dataset must be an absolute path');
  dataset=fs.realpathSync(dataset);assert(fs.statSync(dataset).isDirectory(),'dataset must be a directory');
  const prepared=path.dirname(dataset),reportPath=path.join(prepared,'report.json');
  fileStat(reportPath,LIMITS.reportBytes);const bytes=fs.readFileSync(reportPath),reportSha256=sha(bytes);
  const audit=audits.find(a=>a.reportSha256===reportSha256);
  assert(audit,'no pinned source-registration audit for this preparation report; generic D455/DA3/relative depth refused');
  const r=JSON.parse(bytes);
  assert(r.schema==='arachnid.tank-capture-preparation/v1','unsupported preparation report');
  assert(typeof r.dataset?.path==='string'&&fs.realpathSync(path.resolve(prepared,r.dataset.path))===dataset,'report.dataset.path does not resolve exactly to dataset');
  assert(r.source?.sourceId===audit.sourceId&&r.source.sha256===audit.originalSha256,'original source identity is not audited');
  assert(r.sampleMcap?.sha256===audit.mcapSha256&&r.derivedSource?.sha256===audit.mcapSha256,'MCAP identity is not audited');
  assert(r.evaluation?.imagesBinSha256===audit.imagesSha256,'world-to-camera model is not audited');
  assert(r.depthUnitM===audit.depthUnitM&&Number.isFinite(r.depthUnitM)&&r.depthUnitM>0&&r.depthUnitM<1,'recorded depthUnitM is not audited');
  const frames=r.frames;
  assert(Array.isArray(frames)&&frames.length>0&&frames.length<=LIMITS.frames&&frames.length===r.dataset.frames,'invalid/bounded frame count');
  calibrationMatches(r.calibration?.color,r.calibration?.depth);
  const names=new Set(),times=new Set();
  for(const f of frames) {
    assert(directName(f.name)&&f.name.endsWith('.png')&&!names.has(f.name),'unsafe or duplicate image name'); names.add(f.name);
    assert(decimal(f.timestamp_ns)&&f.timestamp===f.timestamp_ns&&!times.has(f.timestamp_ns),'inexact or duplicate source timestamp'); times.add(f.timestamp_ns);
    assert(['sourceImageSha256','sourceColorPayloadSha256','sourceDepthPayloadSha256','sourcePosePayloadSha256'].every(k=>hashPattern.test(f[k])),'missing frame source hashes');
    assert(['colorLogTimeNs','depthLogTimeNs','poseLogTimeNs'].every(k=>decimal(f[k])&&BigInt(f[k])<=BigInt(Number.MAX_SAFE_INTEGER)),'invalid exact recorder-time mapping');
    assert(f.pose_source==='arkit'&&f.sourceDepthUnitsM===audit.depthUnitM&&Number.isInteger(f.sourceOrdinal)&&f.sourceOrdinal>=0,'frame lacks audited metric pose/depth mapping');
    assert(f.model&&['R','t','qvec','opticalC2W','cameraCenter'].every(k=>Array.isArray(f.model[k])&&f.model[k].every(Number.isFinite)),'missing pose model');
  }
  assert(same(r.evaluation.binaryImageOrder,frames.map(f=>f.name)),'report image order mismatch');
  assert(directName(r.sampleMcap.path),'MCAP must be adjacent to report');
  assert(path.isAbsolute(r.source.file),'original bag path must be absolute');
  const mcap=fs.realpathSync(path.join(prepared,r.sampleMcap.path)),original=fs.realpathSync(r.source.file);
  assert(fs.realpathSync(r.derivedSource.path)===mcap,'derivedSource path does not match canonical MCAP');
  const actual=fs.readdirSync(path.join(dataset,'images')).sort();
  assert(same(actual,[...names].sort()),'entire dataset image-name set differs from report');
  return {dataset,prepared,reportPath,reportSha256,audit,r,mcap,original};
}

/** Strict raw uint16 -> metres. 65535 is recorder saturation, not a distance.
 * No near/far filtering; confidence-zeroed source pixels remain invalid. */
export function sensorDepthToFloat32({data,width,height,step=width*2},depthUnitM) {
  assert(Number.isInteger(width)&&Number.isInteger(height)&&width>0&&height>0&&width*height<=LIMITS.pixels,'invalid depth dimensions');
  assert(Number.isFinite(depthUnitM)&&depthUnitM>0&&depthUnitM<1,'invalid depthUnitM');
  assert(Buffer.isBuffer(data)||data instanceof Uint8Array,'missing depth bytes');
  data=Buffer.from(data.buffer,data.byteOffset,data.byteLength);
  assert(Number.isInteger(step)&&step>=width*2&&data.length===height*step,'malformed depth stride/body');
  const depth=Buffer.alloc(width*height*4),mask=Buffer.alloc(width*height);let validPixels=0,saturatedPixels=0,minM=Infinity,maxM=0;
  for(let y=0;y<height;y++)for(let x=0;x<width;x++) {
    const raw=data.readUInt16LE(y*step+x*2),i=y*width+x;
    if(raw===65535) {saturatedPixels++;continue;} if(raw===0)continue;
    const z=Math.fround(raw*depthUnitM);assert(Number.isFinite(z)&&z>0,'malformed metric depth: not finite positive float32');
    depth.writeFloatLE(z,i*4);mask[i]=1;validPixels++;minM=Math.min(minM,z);maxM=Math.max(maxM,z);
  }
  return {depth,mask,validPixels,saturatedPixels,minM:validPixels?minM:null,maxM:validPixels?maxM:null};
}
function checkModel(f,p) {
  const optical=p.R.map((v,i)=>v*(i%3===0?1:-1)),R=transpose(optical),t=mv(R,p.translation).map(v=>-v);
  near(f.model.opticalC2W,optical,'source optical C2W differs');near(f.model.R,R,'source W2C differs');near(f.model.t,t,'source W2C translation differs');near(f.model.cameraCenter,p.translation,'source camera center differs');
}
function quaternionR(q) {
  assert(q?.length===4&&q.every(Number.isFinite)&&Math.abs(Math.hypot(...q)-1)<1e-8,'invalid model quaternion');
  const [w,x,y,z]=q;
  return [1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)];
}
function validateModel(input) {
  const {dataset,r}=input,cpath=path.join(dataset,'sparse/0/cameras.bin'),ipath=path.join(dataset,'sparse/0/images.bin');
  const cameras=colmap.readCamerasBin(cpath),images=colmap.readImagesBin(ipath);
  assert(cameras.bytesRead===fs.statSync(cpath).size&&images.bytesRead===fs.statSync(ipath).size,'trailing COLMAP bytes');
  assert(cameras.count===1&&images.count===r.frames.length,'COLMAP model count mismatch');
  const c=cameras.cameras[0],k=r.calibration.color;
  assert(c.model==='PINHOLE'&&c.width===k.width&&c.height===k.height,'COLMAP camera mismatch');
  near(c.params,[k.fx,k.fy,k.cx,k.cy],'COLMAP intrinsics differ');
  for(let i=0;i<images.images.length;i++) {
    const im=images.images[i],f=r.frames[i];
    assert(im.name===f.name&&im.cameraId===c.cameraId,'COLMAP names/order/camera mismatch');
    near(im.qvec,f.model.qvec,'COLMAP quaternion mismatch');near(im.tvec,f.model.t,'COLMAP translation mismatch');near(quaternionR(im.qvec),f.model.R,'COLMAP quaternion and W2C matrix disagree');
  }
}
function rawImage(bytes) {
  const image=bag.decodeRosImage(bytes),offset=image.data.byteOffset-bytes.byteOffset,end=offset+image.data.length;
  assert(offset>=9&&bytes[offset-9]===0&&image.data.length===image.height*image.step,'malformed/big-endian original image');
  return {...image,timestampNs:String(rosTimeExact(bytes,4)),depthUnitM:bytes.length-end===4?bytes.readFloatLE(end):null};
}
async function verifyOriginal(input,poses,signal,onProgress) {
  const {r,original}=input,src=bag.fileSource(original),seen=new Set(),calibration={},extrinsics={};
  const wanted=new Map();
  for(const f of r.frames)for(const kind of ['color','depth','pose']) {
    const key=TOPICS[kind]+':'+f[kind+'LogTimeNs'];assert(!wanted.has(key),'ambiguous original clock mapping');wanted.set(key,{f,kind});
  }
  try {
    const index=await bag.indexBag(src),conns=new Map(index.connections.map(c=>[c.id,c.topic]));
    assert(index.chunks.length>0&&index.chunks.length<=20000,'original chunk count exceeds bound');
    const chunks=index.chunks,needed=new Set([0]);
    for(let i=0;i<chunks.length;i++)assert(Number.isSafeInteger(chunks[i].startTimeNs)&&(i===0||chunks[i].startTimeNs>=chunks[i-1].startTimeNs),'invalid chunk recorder times');
    // Adjacent boundary chunks cover records split across equal chunk times.
    for(const {f,kind} of wanted.values()) {
      const t=Number(f[kind+'LogTimeNs']);let lo=0,hi=chunks.length;
      while(lo<hi){const mid=(lo+hi)>>1;if(chunks[mid].startTimeNs<=t)lo=mid+1;else hi=mid;}
      for(const n of [lo-2,lo-1,lo])if(n>=0&&n<chunks.length)needed.add(n);
    }
    let done=0;
    for(const n of [...needed].sort((a,b)=>a-b)) {
      stop(signal);const {messages}=await bag.readChunkMessages(src,chunks[n].pos);
      for(const m of messages) {
        const topic=conns.get(m.conn),match=wanted.get(topic+':'+String(m.timeNs));
        if(topic===TOPICS.colorInfo||topic===TOPICS.depthInfo) {
          const kind=topic===TOPICS.colorInfo?'color':'depth',c=cameraInfo(m.data);
          calibrationMatches(c,r.calibration[kind]);calibration[kind]={sha256:sha(m.data),...c};
        }
        if(topic==='/device_0/sensor_0/Depth_0/tf/1'||topic==='/device_0/sensor_1/Color_0/tf/2') {
          const p=decodeTransform(m.data);near(p.R,[1,0,0,0,1,0,0,0,1],'original stream extrinsic is not identity');near(p.translation,[0,0,0],'original stream extrinsic translation is not zero');extrinsics[topic]={sha256:sha(m.data),...p};
        }
        if(!match)continue;
        const {f,kind}=match,key=topic+':'+String(m.timeNs);assert(!seen.has(key),'duplicate original record');seen.add(key);
        if(kind==='pose') {
          assert(sha(m.data)===f.sourcePosePayloadSha256,'original pose payload hash mismatch');const p=decodeTransform(m.data);checkModel(f,p);
          near(p.translation,poses.get(f.timestamp_ns)?.translation,'canonical pose translation differs from original');near(p.quaternion,poses.get(f.timestamp_ns)?.quaternion,'canonical pose rotation differs from original');
          const gap=BigInt(f.poseLogTimeNs)-BigInt(f.depthLogTimeNs);assert(gap>=0n&&gap<=30000000n,'original pose recorder-time pairing exceeds audit bound');
        } else {
          const d=rawImage(m.data),c=r.calibration[kind];assert(d.timestampNs===f.timestamp_ns,'original image timestamp mismatch');
          assert(d.width===c.width&&d.height===c.height,'original image dimensions mismatch');
          assert(sha(d.data)===f[kind==='color'?'sourceColorPayloadSha256':'sourceDepthPayloadSha256'],'original image payload hash mismatch');
          if(kind==='depth')assert(['mono16','16UC1'].includes(d.encoding)&&d.depthUnitM===r.depthUnitM&&d.step===d.width*2,'original encoding/recorded per-frame depth_units mismatch');
          else assert(d.encoding==='bgra8'&&d.step===d.width*4,'original color must match audited packed BGRA');
        }
      }
      if(++done%32===0)onProgress({stage:'original-source',chunks:done,total:needed.size});
    }
    assert(seen.size===wanted.size,'original source frame/pose mapping incomplete');
    assert(calibration.color&&calibration.depth&&Object.keys(extrinsics).length===2,'original camera calibration/extrinsics evidence missing');
    return {sampledRecords:seen.size,sampledFrames:r.frames.length,calibration,extrinsics,method:'exact original recorder-time and payload hashes; stamped color/depth epoch; original unstamped ARKit pose mapped to paired frame',maxPoseRecorderDeltaMs:Math.max(...r.frames.map(f=>Number(BigInt(f.poseLogTimeNs)-BigInt(f.depthLogTimeNs))/1e6))};
  } finally {src.close();}
}
async function exportMcap(input,staging,signal,onProgress) {
  const {r,mcap,dataset}=input,recording=await openRecording(mcap),byTime=new Map(r.frames.map(f=>[f.timestamp_ns,f])),seen=new Set(),poses=new Map(),outputs=new Map(),calibration={};let relay=null;
  try {
    const topics=['/d455/color','/d455/depth','/arkit/pose','/d455/color/camera_info','/d455/depth/camera_info','/arachnid/meta/relay_info'];
    for(const topic of topics)assert([...recording.reader.channelsById.values()].filter(c=>c.topic===topic).length===1,`missing/ambiguous canonical topic: ${topic}`);
    for await(const m of recording.reader.readMessages({topics})) {
      stop(signal);const ch=recording.reader.channelsById.get(m.channelId),schema=recording.reader.schemasById.get(ch.schemaId)?.name,topic=ch.topic,bytes=Buffer.from(m.data);
      if(topic==='/d455/color'||topic==='/d455/depth')assert(ch.messageEncoding==='cdr'&&schema===(topic==='/d455/depth'?'arachnid.sensor.DepthImage':'arachnid.sensor.ColorImage'),'only original packed sensor CDR is supported; relative/model depth refused');
      const d=decodeArachnidPayload(schema,ch.messageEncoding,bytes);assert(d,'canonical payload did not decode');
      if(topic==='/arachnid/meta/relay_info') {assert(!relay&&d.sourceId===r.source.sourceId&&d.recorder_version==='splat-studio/tank-capture-prepare-v1','canonical provenance mismatch');relay=d;continue;}
      if(topic.endsWith('/camera_info')) {
        const kind=topic.includes('/color/')?'color':'depth';assert(!calibration[kind]&&d.frame_id==='arkit_color_optical','canonical calibration frame mismatch/duplicate');calibrationMatches(d,r.calibration[kind]);calibration[kind]={sha256:sha(bytes),...d};continue;
      }
      const timestamp=String(m.logTime),f=byTime.get(timestamp);assert(f&&m.publishTime===m.logTime,'canonical epoch is not an exact report frame');
      const key=topic+':'+timestamp;assert(!seen.has(key),'duplicate canonical frame');seen.add(key);
      if(topic==='/arkit/pose') {
        assert(ch.messageEncoding==='json'&&schema==='arachnid.geometry.PoseStamped'&&d.frame_id==='arkit_world','unsupported canonical pose');
        // JSON decoder uses Number for epochs: check the original decimal token.
        const match=bytes.toString('utf8').match(/"timestamp_ns"\s*:\s*(?:"([0-9]+)"|([0-9]+))\s*[,}]/);
        assert((match?.[1]||match?.[2])===timestamp&&d.source_recorder_time_ns===f.poseLogTimeNs,'canonical pose time mapping mismatch');
        poses.set(timestamp,{translation:[d.translation?.x,d.translation?.y,d.translation?.z],quaternion:[d.rotation?.x,d.rotation?.y,d.rotation?.z,d.rotation?.w]});continue;
      }
      assert(ch.messageEncoding==='cdr'&&schema===(topic==='/d455/depth'?'arachnid.sensor.DepthImage':'arachnid.sensor.ColorImage'),'only original packed sensor CDR is supported; relative/model depth refused');
      assert(bytes.length>=10&&String(bytes.readBigUInt64LE())===timestamp&&d.frame_id==='arkit_color_optical','canonical CDR timestamp/optical frame mismatch');
      const c=r.calibration.color;assert(d.width===c.width&&d.height===c.height,'canonical sensor grid mismatch');
      const raw=Buffer.from(d.data),prefixBytes=10+bytes.readUInt16LE(8)+(topic==='/d455/depth'?20:13);
      assert(prefixBytes+raw.length===bytes.length,'malformed canonical payload length');
      if(topic==='/d455/color') {
        assert(d.encoding==='bgra8'&&raw.length===c.width*c.height*4&&sha(raw)===f.sourceColorPayloadSha256,'canonical color hash/encoding mismatch');
        const imagePath=path.join(dataset,'images',f.name);fileStat(imagePath,LIMITS.pixels*8);
        const pngBytes=fs.readFileSync(imagePath);assert(sha(pngBytes)===f.sourceImageSha256,'dataset PNG hash mismatch');
        const im=PNG.sync.read(pngBytes);assert(im.width===c.width&&im.height===c.height,'dataset PNG size mismatch');
        for(let i=0;i<raw.length;i+=4)assert(im.data[i]===raw[i+2]&&im.data[i+1]===raw[i+1]&&im.data[i+2]===raw[i]&&im.data[i+3]===255,'dataset PNG pixels differ from recorded color');
      } else {
        assert(d.depth_scale_m===r.depthUnitM&&sha(raw)===f.sourceDepthPayloadSha256,'canonical recorded depth scale/payload mismatch');
        const result=sensorDepthToFloat32({data:raw,width:d.width,height:d.height,step:d.step},d.depth_scale_m);
        assert(result.validPixels>0&&result.validPixels===f.validDepthPixels&&result.saturatedPixels===f.saturatedDepthPixels,'depth validity count mismatch or empty frame');
        const stem=f.name.slice(0,-4),depth=stem+'.depth32',mask=stem+'.mask.u8';
        fs.writeFileSync(path.join(staging,depth),result.depth,{flag:'wx'});fs.writeFileSync(path.join(staging,mask),result.mask,{flag:'wx'});
        outputs.set(timestamp,{name:f.name,depth,sha256:sha(result.depth),width:d.width,height:d.height,validPixels:result.validPixels,sourceTimestampNs:timestamp,colorSha256:f.sourceImageSha256,mask,maskSha256:sha(result.mask),depthUnitM:d.depth_scale_m,sourceDepthPayloadSha256:f.sourceDepthPayloadSha256,sourceColorPayloadSha256:f.sourceColorPayloadSha256,sourcePosePayloadSha256:f.sourcePosePayloadSha256,sourceOrdinal:f.sourceOrdinal,sourceRecorderTimesNs:{color:f.colorLogTimeNs,depth:f.depthLogTimeNs,pose:f.poseLogTimeNs},split:f.split,minM:result.minM,maxM:result.maxM,saturatedPixels:result.saturatedPixels});
        if(outputs.size%16===0)onProgress({stage:'depth-export',frames:outputs.size,total:r.frames.length});
      }
    }
    assert(seen.size===r.frames.length*3&&outputs.size===r.frames.length&&poses.size===r.frames.length&&calibration.color&&calibration.depth&&relay,'canonical source validation incomplete');
    return {frames:r.frames.map(f=>outputs.get(f.timestamp_ns)),poses,calibration,relay};
  } finally {await recording.close();}
}

/** Trusted registry injection; UI/server MUST use the default exports below.
 * Audits must pin actual artifacts, camera/pose binaries, unit and reviewed
 * recorder code. No 'metric:true' or identity-extrinsic flag grants trust. */
export function createAppleMetricDepthExporter({audits=[TANK_AUDIT]}={}) {
  // Snapshot descriptors; a caller cannot change the registry during export.
  audits=structuredClone(audits);
  const inspectAppleMetricDepth=async({dataset}={})=>{
    try {const i=resolveInput(dataset,audits);return {available:true,reason:null,frames:i.r.frames.length,auditId:i.audit.id,requiresFullValidation:true,independentlyValidated:false};}
    catch(e) {return {available:false,reason:e.message,frames:0};}
  };
  const exportAppleMetricDepth=async({dataset,outDir,signal,onProgress=()=>{}}={})=>{
    stop(signal);assert(typeof outDir==='string'&&path.isAbsolute(outDir),'outDir must be an absolute new directory');
    assert(!fs.existsSync(outDir),'output already exists');
    const input=resolveInput(dataset,audits),{r,audit}=input;
    // Resolve the existing parent, catching symlink aliases into the saved data.
    const parent=fs.realpathSync(path.dirname(outDir));outDir=path.join(parent,path.basename(outDir));
    assert(!within(outDir,input.prepared)&&!within(input.prepared,outDir),'output overlaps saved preparation/dataset');
    assert(!fs.existsSync(outDir),'output already exists');
    assert(Array.isArray(audit.sourceCode)&&audit.sourceCode.length>0,'audit lacks pinned recorder/mapping evidence');
    const pins=[];const pin=async(file,hash,cap)=>{const p=await pinFile(file,hash,cap,signal);pins.push(p);return publicPin(p);};
    onProgress({stage:'source-hashes',frames:r.frames.length});
    const report=await pin(input.reportPath,audit.reportSha256,LIMITS.reportBytes);
    const originalBag=await pin(input.original,audit.originalSha256,LIMITS.bagBytes);
    const canonicalMcap=await pin(input.mcap,audit.mcapSha256,LIMITS.mcapBytes);
    assert(originalBag.bytes===r.source.bytes&&canonicalMcap.bytes===r.sampleMcap.bytes&&canonicalMcap.bytes===r.derivedSource.bytes,'source size mismatch');
    const cameras=await pin(path.join(input.dataset,'sparse/0/cameras.bin'),audit.camerasSha256,LIMITS.modelBytes);
    const images=await pin(path.join(input.dataset,'sparse/0/images.bin'),audit.imagesSha256,LIMITS.modelBytes);
    const sourceCode=[];for(const item of audit.sourceCode)sourceCode.push({...await pin(item.path,item.sha256,4*1024*1024),role:item.role,lines:item.lines});
    validateModel(input);
    const imageStats=r.frames.map(f=>({path:path.join(input.dataset,'images',f.name),stat:fileStat(path.join(input.dataset,'images',f.name),LIMITS.pixels*8)}));
    const staging=path.join(parent,'.'+path.basename(outDir)+'.part-'+randomUUID());let installed=false;
    try {
      fs.mkdirSync(staging);const canonical=await exportMcap(input,staging,signal,onProgress);
      const originalMapping=await verifyOriginal(input,canonical.poses,signal,onProgress);
      for(const p of [...pins,...imageStats])assert(unchanged(p.stat,fs.statSync(p.path)),`source changed during export: ${p.path}`);
      assert(same(fs.readdirSync(path.join(input.dataset,'images')).sort(),r.frames.map(f=>f.name).sort()),'dataset image names changed during export');
      const manifest={schema_version:1,kind:'lichtfeld-apple-metric-depth',units:'m',representation:'camera-z',registeredTo:'color',registrationVerified:true,modelSha256:{'cameras.bin':cameras.sha256,'images.bin':images.sha256},dataset:input.dataset,dtype:'float32-le',layout:'row-major',invalidValue:0,maskEncoding:'uint8-0-invalid-1-valid',createdAt:new Date().toISOString(),
        source:{type:'sensor',sensor:'ARKit sceneDepth via iPad software device; canonical /d455 aliases are not a D455 calibration claim',auditId:audit.id,depthUnitM:r.depthUnitM,depthUnitMSource:'original ROS sensor_msgs/Image per-frame float32 depth_units trailer, compared exactly to canonical CDR depth_scale_m',preparationReport:report,originalBag,canonicalMcap,model:{camerasSha256:cameras.sha256,imagesSha256:images.sha256,cameras,images,poseConvention:'COLMAP world-to-camera; inverse of ARKit camera-to-world * diag(1,-1,-1)'},
          registration:{status:'source-audited',auditId:audit.id,method:'arkit-scenedepth-native-grid',registeredTo:'color',representation:'camera-z',independentlyValidated:false,calibration:r.calibration,canonicalCalibration:canonical.calibration,originalMapping},sourceCode},
        evidence:{physicalRegistrationIndependentlyValidated:false,trainerAcceptance:false,cudaAcceptance:false,documentation:[{url:'https://developer.apple.com/documentation/arkit/ardepthdata',meaning:'sceneDepth pixels correspond to capturedImage regions; distance from camera plane in metres'}],limitations:[
          'Source mapping and units are audited; no independent calibration-target, metrology or physical registration accuracy test exists for this tank capture.',
          'Recorder source snapshots support the semantics but do not attest the exact binary installed on the iPad during capture.',
          'Recorded CameraInfo is static. Per-frame optical calibration changes cannot be recovered from this bag.',
          'ARKit pose messages are unstamped; exact original recorder-time/payload mapping is checked, not claimed to be independently synchronized or drift-free.',
          'Original float depth was quantized to uint16 millimetres and low-confidence samples zeroed at capture. Float32 export cannot recover lost precision/confidence.',
          'Saturated uint16 65535 and source zero are invalid; no range clipping, affine fitting, ray-distance conversion, interpolation or learned depth is applied.',
          'All dataset frames, including heldout frames, have exported depth. The trainer must preserve the existing train/evaluation split and avoid heldout supervision.',
          'Existing seed/training history and self-projection checks do not establish heldout quality, trainer correctness or CUDA acceptance.'
        ]},frames:canonical.frames};
      fs.writeFileSync(path.join(staging,'manifest.json'),JSON.stringify(manifest,null,2)+'\n',{flag:'wx'});
      stop(signal);assert(!fs.existsSync(outDir),'output appeared during export');fs.renameSync(staging,outDir);installed=true;
      return {manifest:path.join(outDir,'manifest.json'),outDir,frames:manifest.frames.length,validPixels:manifest.frames.reduce((n,f)=>n+f.validPixels,0),auditId:audit.id,independentlyValidated:false};
    } finally {if(!installed)fs.rmSync(staging,{recursive:true,force:true});}
  };
  return {inspectAppleMetricDepth,exportAppleMetricDepth};
}
export const {inspectAppleMetricDepth,exportAppleMetricDepth}=createAppleMetricDepthExporter();
if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url)) {
  const [dataset,outDir,...extra]=process.argv.slice(2),controller=new AbortController();
  process.once('SIGTERM',()=>controller.abort());process.once('SIGINT',()=>controller.abort());
  try {assert(!extra.length,'usage: apple_metric_depth.mjs ABSOLUTE_DATASET ABSOLUTE_NEW_OUTPUT');console.log(JSON.stringify(await exportAppleMetricDepth({dataset,outDir,signal:controller.signal,onProgress:e=>console.error(JSON.stringify(e))})));}
  catch(e) {console.error('apple_metric_depth:',e.message);process.exitCode=controller.signal.aborted?130:2;}
}
