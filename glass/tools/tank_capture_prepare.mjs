#!/usr/bin/env node
/** Real iPad ROS bag -> sampled canonical MCAP + metric COLMAP dataset.
 * Reuses the app ROS reader, canonical CDR encoders and @mcap/core writer.
 * No synthetic camera orbit, guessed intrinsics, GPU invocation or .done.
 */
import fs from 'node:fs';
import path from 'node:path';
import {createHash,randomUUID} from 'node:crypto';
import {createRequire} from 'node:module';
import {spawn} from 'node:child_process';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {APP,openRecording} from '../weave.mjs';
import {rosTimeExact,cameraInfo,decodeTransform,encodePng} from './rig_bag_sample.mjs';
import {decodeArachnidPayload} from '../reader/scan-viewer.js';
const FRONTEND=process.env.SPLAT_STUDIO_FRONTEND||'/Users/ben/work/splatstudio-build/orin-drone/splatstudio';
const bag=await import(pathToFileURL(path.join(APP,'lib/rosbag.mjs')));
const cdr=await import(pathToFileURL(path.join(FRONTEND,'main/enhanced/cdr-encode.mjs')));
const colmapReader=await import(pathToFileURL(path.join(FRONTEND,'main/poses/colmap-bin.mjs')));
const require=createRequire(path.join(APP,'package.json'));
const {McapWriter}=require('@mcap/core');
const TOPICS={color:'/device_0/sensor_1/Color_0/image/data',depth:'/device_0/sensor_0/Depth_0/image/data',pose:'/device_0/sensor_2/Pose_0/pose/transform/data',colorInfo:'/device_0/sensor_1/Color_0/info/camera_info',depthInfo:'/device_0/sensor_0/Depth_0/info/camera_info'};
const hash=b=>createHash('sha256').update(b).digest('hex');
const json=(file,value)=>fs.writeFileSync(file,JSON.stringify(value,null,2)+'\n');
const mv=(r,p)=>[r[0]*p[0]+r[1]*p[1]+r[2]*p[2],r[3]*p[0]+r[4]*p[1]+r[5]*p[2],r[6]*p[0]+r[7]*p[1]+r[8]*p[2]];
const transpose=r=>[r[0],r[3],r[6],r[1],r[4],r[7],r[2],r[5],r[8]];
const stop=signal=>signal?.throwIfAborted();
async function hashFile(file){const h=createHash('sha256');for await(const b of fs.createReadStream(file))h.update(b);return h.digest('hex')}

export function matrixQuaternion(R){
  let w,x,y,z;const tr=R[0]+R[4]+R[8];
  if(tr>0){const s=2*Math.sqrt(tr+1);w=s/4;x=(R[7]-R[5])/s;y=(R[2]-R[6])/s;z=(R[3]-R[1])/s;}
  else if(R[0]>R[4]&&R[0]>R[8]){const s=2*Math.sqrt(1+R[0]-R[4]-R[8]);w=(R[7]-R[5])/s;x=s/4;y=(R[1]+R[3])/s;z=(R[2]+R[6])/s;}
  else if(R[4]>R[8]){const s=2*Math.sqrt(1+R[4]-R[0]-R[8]);w=(R[2]-R[6])/s;x=(R[1]+R[3])/s;y=s/4;z=(R[5]+R[7])/s;}
  else{const s=2*Math.sqrt(1+R[8]-R[0]-R[4]);w=(R[3]-R[1])/s;x=(R[2]+R[6])/s;y=(R[5]+R[7])/s;z=s/4;}
  const n=Math.hypot(w,x,y,z);return[w/n,x/n,y/n,z/n];
}
export function arkitToColmap(pose){
  // Source pose is camera-to-world with x-right/y-up/z-backward.
  const opticalC2W=pose.R.map((v,i)=>v*(i%3===0?1:-1));
  const R=transpose(opticalC2W),t=mv(R,pose.translation).map(v=>-v);
  return{R,t,qvec:matrixQuaternion(R),opticalC2W,cameraCenter:pose.translation};
}
export function cameraToWorld(model,p){return mv(model.opticalC2W,p).map((v,i)=>v+model.cameraCenter[i])}
export function projectWorld(model,camera,p){const q=mv(model.R,p).map((v,i)=>v+model.t[i]);return[q[0]/q[2]*camera.fx+camera.cx,q[1]/q[2]*camera.fy+camera.cy,q[2]]}

/** LichtFeld v0.5.3 takes every Nth camera in binary record order, starting at zero. */
export function evaluationSplit(images,testEvery=8){
  if(!Number.isInteger(testEvery)||testEvery<2)throw Error('testEvery must be an integer >= 2');
  if(images.length<testEvery)throw Error('too few images for evaluation split');
  const order=images.map(i=>i.name);
  if(new Set(order).size!==order.length)throw Error('duplicate image names in evaluation split');
  return{testEvery,indexBase:0,ordering:'images.bin record order; never filename-sorted',binaryImageOrder:order,
    heldout:order.filter((_n,i)=>i%testEvery===0),train:order.filter((_n,i)=>i%testEvery!==0),
    rule:'zero-based camera index % testEvery == 0',requiredFlags:['--eval','--test-every',String(testEvery)],
    seedPolicy:'Only train RGB/depth contributes points3D xyz, rgb and observations; heldout images have zero observations.',
    evidence:'v0.5.3 Dataset::build_index plus prior actual Orin binary order recovered heldout 0027,0031,0016,0008 exactly'};
}
export function assertSeedSplit(images,points,split){
  const actual=evaluationSplit(images,split.testEvery);
  if(JSON.stringify(actual.binaryImageOrder)!==JSON.stringify(split.binaryImageOrder))throw Error('COLMAP binary order changed; heldout set no longer matches');
  const heldoutIds=new Set(images.filter(i=>split.heldout.includes(i.name)).map(i=>i.imageId));
  const knownIds=new Set(images.map(i=>i.imageId));
  for(const image of images)if(heldoutIds.has(image.imageId)&&image.numPoints2D!==0)throw Error('heldout image has seed observations');
  for(const point of points){
    if(!point.track?.length)throw Error('seed is missing its measured source observation');
    for(const t of point.track)if(!knownIds.has(t.imageId)||heldoutIds.has(t.imageId))throw Error('seed point references heldout or unknown image');
  }
  return{verified:true,seedPoints:points.length,heldoutSeedPoints:0,heldoutObservations:0,trainFrames:split.train.length,heldoutFrames:split.heldout.length};
}

function safeLog(n){if(!Number.isSafeInteger(n)||n<0)throw Error('shared bag reader log clock exceeds exact integer range; refusing rounded time');return String(BigInt(n))}
export function imageRecord(raw){
  const image=bag.decodeRosImage(raw),offset=image.data.byteOffset-raw.byteOffset,tail=offset+image.data.length;
  if(image.step*image.height!==image.data.length)throw Error('image row stride/body length mismatch');
  const bigEndian=raw[offset-9]===1; // is_bigendian precedes step + data length.
  if(bigEndian)throw Error('iPad software-device sample must be little endian');
  const timestampNs=String(rosTimeExact(raw,4));
  const depthUnits=raw.length-tail===4?raw.readFloatLE(tail):null;
  return{...image,timestampNs,depthUnits,sequence:raw.readUInt32LE(0)};
}
export function splitTrajectory(poses,{maxStepM=.5,maxGapSec=2}={}){
  const breaks=[],segments=[];let start=0,pathM=0,maxStep=0,maxGap=0;
  for(let i=1;i<poses.length;i++){
    const step=Math.hypot(...poses[i].translation.map((n,k)=>n-poses[i-1].translation[k]));
    const gap=Number(BigInt(poses[i].logTimeNs)-BigInt(poses[i-1].logTimeNs))/1e9;
    if(gap<0)throw Error('pose record clock goes backwards');maxStep=Math.max(maxStep,step);maxGap=Math.max(maxGap,gap);
    if(step>maxStepM||gap>maxGapSec){segments.push({start,end:i,pathM});breaks.push({index:i,stepM:step,gapSec:gap});start=i;pathM=0}else pathM+=step;
  }
  segments.push({start,end:poses.length,pathM});
  for(const s of segments)s.durationSec=Number(BigInt(poses[s.end-1].logTimeNs)-BigInt(poses[s.start].logTimeNs))/1e9;
  return{segments,breaks,maxStepM:maxStep,maxGapSec:maxGap,thresholds:{maxStepM,maxGapSec}};
}

async function scanBag(file,onProgress,signal){
  const src=bag.fileSource(file);
  try{
    const index=await bag.indexBag(src),connections=new Map(index.connections.map(c=>[c.id,c]));
    const colors=[],depths=[],poses=[],calibration={};let depthUnitM=null;
    for(let chunkIndex=0;chunkIndex<index.chunks.length;chunkIndex++){
      stop(signal);const ch=index.chunks[chunkIndex],loaded=await bag.readChunkMessages(src,ch.pos);
      for(let mi=0;mi<loaded.messages.length;mi++){
        const m=loaded.messages[mi],topic=connections.get(m.conn)?.topic,logTimeNs=safeLog(m.timeNs),ref={chunkPos:ch.pos,messageIndex:mi,logTimeNs};
        if(topic===TOPICS.color||topic===TOPICS.depth){
          const d=imageRecord(m.data),entry={...ref,timestampNs:d.timestampNs,sequence:d.sequence,width:d.width,height:d.height,encoding:d.encoding,step:d.step};
          if(topic===TOPICS.depth){if(d.encoding!=='mono16'&&d.encoding!=='16UC1')throw Error('unsupported depth encoding');if(!(d.depthUnits>0&&d.depthUnits<1))throw Error('per-frame recorded depth_units is missing/invalid');if(depthUnitM!=null&&depthUnitM!==d.depthUnits)throw Error('changing depth units');depthUnitM=d.depthUnits;
            let valid=0,saturated=0;for(let i=0;i<d.data.length;i+=2){const v=d.data.readUInt16LE(i);if(v===65535)saturated++;else if(v)valid++}entry.valid=valid;entry.saturated=saturated;depths.push(entry);
          }else{if(!['bgra8','bgr8','rgb8','rgba8'].includes(d.encoding))throw Error('unsupported raw color');colors.push(entry)}
        }else if(topic===TOPICS.pose){poses.push({...ref,...decodeTransform(m.data),payloadSha256:hash(m.data)});}
        else if(topic===TOPICS.colorInfo||topic===TOPICS.depthInfo){const key=topic===TOPICS.colorInfo?'color':'depth';const ci=cameraInfo(m.data);if(calibration[key]&&JSON.stringify(ci)!==JSON.stringify(calibration[key]))throw Error('changing camera calibration');calibration[key]=ci;}
      }
      if(chunkIndex%250===0)onProgress({stage:'scan',chunks:chunkIndex+1,total:index.chunkCount});
    }
    if(!colors.length||colors.length!==depths.length||colors.length!==poses.length)throw Error('iPad frame triple counts differ; index pairing unsafe');
    if(!calibration.color||!calibration.depth)throw Error('missing recorded color/depth calibration');
    const c=calibration.color,d=calibration.depth;
    if(['width','height','fx','fy','cx','cy'].some(k=>c[k]!==d[k])||c.D.some(v=>v!==0)||d.D.some(v=>v!==0))throw Error('iPad color/depth grids are not identically calibrated pinhole');
    let maxPoseLogDeltaMs=0;
    for(let i=0;i<colors.length;i++){
      if(colors[i].timestampNs!==depths[i].timestampNs)throw Error(`color/depth stamp mismatch at ${i}`);
      if(i&&BigInt(colors[i].timestampNs)<=BigInt(colors[i-1].timestampNs))throw Error('nonmonotone capture header stamps');
      const delta=Math.abs(Number(BigInt(poses[i].logTimeNs)-BigInt(depths[i].logTimeNs)))/1e6;maxPoseLogDeltaMs=Math.max(maxPoseLogDeltaMs,delta);
      if(delta>30)throw Error(`pose recorder clock differs by ${delta} ms at ${i}; index pairing refused`);
      if(colors[i].width!==c.width||colors[i].height!==c.height||depths[i].width!==d.width||depths[i].height!==d.height)throw Error('frame dimensions differ from calibration');
    }
    return{index,colors,depths,poses,calibration,depthUnitM,maxPoseLogDeltaMs,trajectory:splitTrajectory(poses)};
  }finally{src.close()}
}

function sampleIndices(scan,count){
  const segments=scan.trajectory.segments.filter(s=>s.end-s.start>=8).sort((a,b)=>b.durationSec-a.durationSec);
  if(!segments.length)throw Error('no usable continuous pose segment');const segment=segments[0];
  const eligible=[];for(let i=segment.start;i<segment.end;i++)if(scan.depths[i].valid>=2000)eligible.push(i);
  if(eligible.length<count)throw Error(`only ${eligible.length} usable RGB-D frames, requested ${count}`);
  const first=BigInt(scan.colors[eligible[0]].timestampNs),last=BigInt(scan.colors[eligible.at(-1)].timestampNs),picked=new Set();
  for(let k=0;k<count;k++){
    const target=first+(last-first)*BigInt(k)/BigInt(count-1);let best=null,dist=null;
    for(const i of eligible){if(picked.has(i))continue;let d=BigInt(scan.colors[i].timestampNs)-target;if(d<0n)d=-d;if(best==null||d<dist){best=i;dist=d}}
    picked.add(best);
  }
  return{segment,indices:[...picked].sort((a,b)=>a-b),eligible:eligible.length};
}
function createWriter(file){const fd=fs.openSync(file,'wx');let position=0n;return{writable:{position:()=>position,write:async bytes=>{let offset=0;while(offset<bytes.length){const n=fs.writeSync(fd,bytes,offset,bytes.length-offset,Number(position));offset+=n;position+=BigInt(n)}}},close:()=>fs.closeSync(fd)}}
const exactJSON=value=>Buffer.from(JSON.stringify(value,(_k,v)=>typeof v==='bigint'?JSON.rawJSON(String(v)):v));
async function startMcap(file){
  const handle=createWriter(file),writer=new McapWriter({writable:handle.writable,useStatistics:true,useChunks:true,useChunkIndex:true,useMessageIndex:true,useSummaryOffsets:true,chunkSize:4*1024*1024});
  await writer.start({profile:'arachnid',library:'splat-studio/tank-capture-prepare'});
  const kinds=[['/d455/color','arachnid.sensor.ColorImage','cdr'],['/d455/depth','arachnid.sensor.DepthImage','cdr'],['/d455/color/camera_info','arachnid.sensor.CameraInfo','json'],['/d455/depth/camera_info','arachnid.sensor.CameraInfo','json'],['/arkit/pose','arachnid.geometry.PoseStamped','json'],['/arachnid/meta/relay_info','arachnid.meta.RelayInfo','json']];
  const schemas=new Map(),channels=new Map();
  for(const[topic,name,encoding]of kinds){if(!schemas.has(name))schemas.set(name,await writer.registerSchema({name,encoding:'jsonschema',data:Buffer.from(JSON.stringify({title:name,type:'object',description:'Canonical ARACHNID sensor schema; packed CDR layout is encoded by production cdr-encode.mjs for image channels.'}))}));channels.set(topic,await writer.registerChannel({topic,schemaId:schemas.get(name),messageEncoding:encoding,metadata:new Map()}));}
  return{writer,channels,close:handle.close};
}

async function runColmapConverter(textDir,binaryDir,signal){
  const argv=['model_converter','--input_path',textDir,'--output_path',binaryDir,'--output_type','BIN'];
  return new Promise((resolve,reject)=>{
    const child=spawn(process.env.COLMAP_BIN||'/opt/homebrew/bin/colmap',argv,{stdio:['ignore','pipe','pipe'],env:{...process.env,OMP_NUM_THREADS:'2'},signal});let output='';
    const timer=setTimeout(()=>child.kill('SIGTERM'),60000);for(const stream of[child.stdout,child.stderr])stream.on('data',b=>output=(output+b).slice(-64000));
    child.once('error',e=>{clearTimeout(timer);reject(e)});child.once('close',code=>{clearTimeout(timer);code===0?resolve({argv,output}):reject(Error(`COLMAP model_converter exited ${code}: ${output}`))});
  });
}
export function depthPng(d){const data=Buffer.alloc(d.width*d.height*2);for(let y=0;y<d.height;y++)for(let x=0;x<d.width;x++){const q=d.data.readUInt16LE(y*d.step+2*x);data.writeUInt16BE(q===65535?0:q,2*(y*d.width+x))}return encodePng({width:d.width,height:d.height,data,bitDepth:16,colorType:0});}

export async function prepareTankCapture({file,outDir,maxFrames=64,sourceId='ipad-pro-m4/arachnid-2026-05-27T19-14-33Z/scan.bag',captureId='ipad-tank-may27',testEvery=8,seedStride=4,maxSeedDepthM=12,comparisonNote=null,onProgress=()=>{},signal}={}){
  if(!file||!outDir)throw Error('file and outDir are required');file=path.resolve(file);outDir=path.resolve(outDir);
  if(!Number.isInteger(maxFrames)||maxFrames<8||maxFrames>256)throw Error('maxFrames must be 8..256');
  if(!Number.isInteger(seedStride)||seedStride<1||seedStride>16)throw Error('invalid seed stride');
  if(!(Number.isFinite(maxSeedDepthM)&&maxSeedDepthM>.2))throw Error('invalid seed depth cap');
  if(fs.existsSync(outDir))throw Error('output already exists');
  const stat=fs.statSync(file),staging=outDir+'.part-'+randomUUID();let mcap=null,installed=false;
  try{
    const scan=await scanBag(file,onProgress,signal),selection=sampleIndices(scan,maxFrames),c=scan.calibration.color;
    onProgress({stage:'trajectory',counts:{color:scan.colors.length,depth:scan.depths.length,poses:scan.poses.length},segment:selection.segment,breaks:scan.trajectory.breaks,maxPoseLogDeltaMs:scan.maxPoseLogDeltaMs});
    fs.mkdirSync(staging,{recursive:true});for(const p of['dataset/images','dataset/sparse/0','dataset/meta','model-text','sensor-depth','source-poses'])fs.mkdirSync(path.join(staging,p),{recursive:true});
    // Discover converter order before touching any RGB/depth seed. Keep every pose for evaluation.
    const cameraText=`# Recorded PINHOLE intrinsics\n1 PINHOLE ${c.width} ${c.height} ${c.fx} ${c.fy} ${c.cx} ${c.cy}\n`;
    fs.writeFileSync(path.join(staging,'model-text/cameras.txt'),cameraText);
    fs.writeFileSync(path.join(staging,'model-text/images.txt'),selection.indices.map((ordinal,n)=>{
      const m=arkitToColmap(scan.poses[ordinal]);return `${n+1} ${m.qvec.join(' ')} ${m.t.join(' ')} 1 ${String(n+1).padStart(4,'0')}.png\n\n`;
    }).join(''));
    fs.writeFileSync(path.join(staging,'model-text/points3D.txt'),'# No seeds until split order is known\n');
    await runColmapConverter(path.join(staging,'model-text'),path.join(staging,'dataset/sparse/0'),signal);
    const split=evaluationSplit(colmapReader.readImagesBin(path.join(staging,'dataset/sparse/0/images.bin')).images,testEvery);
    const heldout=new Set(split.heldout);
    onProgress({stage:'split',heldout:split.heldout,trainFrames:split.train.length,ordering:split.ordering});
    const needed=new Map();for(const i of selection.indices)for(const f of[scan.colors[i],scan.depths[i]]){const set=needed.get(f.chunkPos)||new Set();set.add(f.messageIndex);needed.set(f.chunkPos,set)}
    const pixels=new Map(),src=bag.fileSource(file);
    try{for(const[pos,wanted]of needed){stop(signal);const{messages}=await bag.readChunkMessages(src,pos);for(const mi of wanted)pixels.set(`${pos}:${mi}`,imageRecord(messages[mi].data));}}finally{src.close()}
    mcap=await startMcap(path.join(staging,'tank-real.mcap'));
    const start=BigInt(scan.colors[selection.indices[0]].timestampNs),scanId=sourceId.split('/').at(-2),siteId=sourceId.split('/')[0];
    const add=async(topic,t,data,sequence=0)=>mcap.writer.addMessage({channelId:mcap.channels.get(topic),sequence,logTime:t,publishTime:t,data});
    await add('/arachnid/meta/relay_info',start,exactJSON({recorder_version:'splat-studio/tank-capture-prepare-v1',host:'source-ipad',site_id:siteId,scan_id:scanId,started_at_ns:start,sourceId,originalBag:file,source_clock:'stored image-header epoch; pose mapped from paired recorder time'}));
    for(const topic of['/d455/color/camera_info','/d455/depth/camera_info'])await add(topic,start,exactJSON({timestamp_ns:start,frame_id:'arkit_color_optical',width:c.width,height:c.height,fx:c.fx,fy:c.fy,cx:c.cx,cy:c.cy,K:c.K,D:c.D,distortion_model:'none',calibration_source:'recorded CameraInfo; ARKit color resampled to sceneDepth grid'}));
    const frames=[],pointLines=[],points=[],imageLines=[];let pointId=1,maxRoundtripPx=0;
    for(let n=0;n<selection.indices.length;n++){
      stop(signal);const ordinal=selection.indices[n],cr=scan.colors[ordinal],dr=scan.depths[ordinal],pose=scan.poses[ordinal];
      const color=pixels.get(`${cr.chunkPos}:${cr.messageIndex}`),depth=pixels.get(`${dr.chunkPos}:${dr.messageIndex}`),rgb=bag.rawImageToRgb(color,color.width),model=arkitToColmap(pose),stem=String(n+1).padStart(4,'0');
      if(!rgb||rgb.width!==c.width||rgb.height!==c.height)throw Error('color decode changed dimensions');
      const imageBytes=encodePng({width:c.width,height:c.height,data:rgb.rgb});fs.writeFileSync(path.join(staging,'dataset/images',stem+'.png'),imageBytes);fs.writeFileSync(path.join(staging,'sensor-depth',stem+'.png'),depthPng(depth));
      const observations=[];let index2d=0,seedCount=0;
      if(!heldout.has(stem+'.png'))for(let y=0;y<c.height;y+=seedStride)for(let x=0;x<c.width;x+=seedStride){const raw=depth.data.readUInt16LE(y*depth.step+x*2),z=raw*scan.depthUnitM;if(!raw||raw===65535||z<.2||z>maxSeedDepthM)continue;
        const pc=[(x-c.cx)*z/c.fx,(y-c.cy)*z/c.fy,z],world=cameraToWorld(model,pc),pixel=projectWorld(model,c,world),error=Math.hypot(pixel[0]-x,pixel[1]-y);maxRoundtripPx=Math.max(maxRoundtripPx,error);
        if(!world.every(Number.isFinite)||pixel[2]<=0||error>1e-6)throw Error('optical pose basis/self-projection failed');
        const colorIndex=(y*c.width+x)*3,RGB=[rgb.rgb[colorIndex],rgb.rgb[colorIndex+1],rgb.rgb[colorIndex+2]];
        pointLines.push(`${pointId} ${world.join(' ')} ${RGB.join(' ')} ${error} ${n+1} ${index2d}`);observations.push(`${x} ${y} ${pointId}`);points.push({world,RGB,frame:n,u:x,v:y,z});pointId++;index2d++;seedCount++;
      }
      if(!heldout.has(stem+'.png')&&seedCount<30)throw Error(`insufficient real depth seeds for train frame ${n+1}`);
      imageLines.push(`${n+1} ${model.qvec.join(' ')} ${model.t.join(' ')} 1 ${stem}.png`,observations.join(' '));
      const epoch=BigInt(cr.timestampNs),packedColor=Buffer.alloc(c.width*c.height*(color.encoding.includes('a8')?4:3));
      for(let y=0;y<c.height;y++)color.data.copy(packedColor,y*packedColor.length/c.height,y*color.step,y*color.step+packedColor.length/c.height);
      await add('/d455/color',epoch,cdr.encodeCdrColorImage({timestamp_ns:epoch,frame_id:'arkit_color_optical',width:c.width,height:c.height,encoding:color.encoding,data:packedColor}),cr.sequence);
      await add('/d455/depth',epoch,cdr.encodeCdrDepthImage({timestamp_ns:epoch,frame_id:'arkit_color_optical',width:c.width,height:c.height,depth_scale_m:scan.depthUnitM,data:depth.data}),dr.sequence);
      const [qx,qy,qz,qw]=pose.quaternion,[tx,ty,tz]=pose.translation;
      const posePayload={timestamp_ns:epoch,frame_id:'arkit_world',translation:{x:tx,y:ty,z:tz},rotation:{x:qx,y:qy,z:qz,w:qw},source_recorder_time_ns:pose.logTimeNs};
      await add('/arkit/pose',epoch,exactJSON(posePayload),ordinal);
      json(path.join(staging,'source-poses',stem+'.json'),{...pose,sourceOrdinal:ordinal,coordinateConvention:'ARKit camera-to-world; quaternion xyzw'});
      frames.push({name:stem+'.png',split:heldout.has(stem+'.png')?'heldout':'train',timestamp:cr.timestampNs,timestamp_ns:cr.timestampNs,sourceOrdinal:ordinal,colorLogTimeNs:cr.logTimeNs,depthLogTimeNs:dr.logTimeNs,poseLogTimeNs:pose.logTimeNs,pose_source:'arkit',sourceImageSha256:hash(imageBytes),sourceColorPayloadSha256:hash(color.data),sourceDepthPayloadSha256:hash(depth.data),sourcePosePayloadSha256:pose.payloadSha256,sourceDepthUnitsM:scan.depthUnitM,seedCount,validDepthPixels:dr.valid,saturatedDepthPixels:dr.saturated,model});
      onProgress({stage:'sample',frame:n+1,total:maxFrames,seeds:seedCount});
    }
    await mcap.writer.addMetadata({name:'arachnid.sample.provenance',metadata:new Map([['sourceId',sourceId],['sourceBag',file],['clock','MCAP epoch from exact stored image ROS header; original recorder clocks retained per frame in report; no invented poses'],['indices',JSON.stringify(selection.indices)]])});
    await mcap.writer.end();mcap.close();mcap=null;
    fs.writeFileSync(path.join(staging,'model-text/cameras.txt'),`# Recorded PINHOLE intrinsics\n1 PINHOLE ${c.width} ${c.height} ${c.fx} ${c.fy} ${c.cx} ${c.cy}\n`);
    fs.writeFileSync(path.join(staging,'model-text/images.txt'),'# Measured ARKit optical world-to-camera poses; depth seed observations\n'+imageLines.join('\n')+'\n');
    fs.writeFileSync(path.join(staging,'model-text/points3D.txt'),'# Metric sensor-depth seeds, one measured source pixel per point; not SfM triangulation\n'+pointLines.join('\n')+'\n');
    const converter=await runColmapConverter(path.join(staging,'model-text'),path.join(staging,'dataset/sparse/0'),signal);
    const binaries={images:colmapReader.readImagesBin(path.join(staging,'dataset/sparse/0/images.bin')).images,cameras:colmapReader.readCamerasBin(path.join(staging,'dataset/sparse/0/cameras.bin')).cameras,points:colmapReader.readPoints3DBin(path.join(staging,'dataset/sparse/0/points3D.bin'),{withTracks:true}).points};
    if(binaries.images.length!==frames.length||binaries.cameras.length!==1||binaries.points.length!==points.length)throw Error('COLMAP binary roundtrip counts differ');
    split.seedAudit=assertSeedSplit(binaries.images,binaries.points,split);
    const actualById=new Map(binaries.points.map(p=>[p.pointId,p]));
    for(let i=0;i<points.length;i++){
      const expected=points[i],actual=actualById.get(i+1);
      if(!actual||JSON.stringify(actual.xyz)!==JSON.stringify(expected.world)||JSON.stringify(actual.rgb)!==JSON.stringify(expected.RGB)||actual.track[0].imageId!==expected.frame+1)throw Error('binary seed differs from measured source xyz/rgb/frame');
    }
    split.imagesBinSha256=await hashFile(path.join(staging,'dataset/sparse/0/images.bin'));
    split.points3DBinSha256=await hashFile(path.join(staging,'dataset/sparse/0/points3D.bin'));
    json(path.join(staging,'dataset/meta/evaluation-split.json'),split);
    json(path.join(staging,'dataset/meta/frames.json'),{frames});
    json(path.join(staging,'dataset/meta/geo.json'),{enu_origin_llh:null,T_enu_from_model:null,scale_source:'arkit',gps_sigma_m:null,coordinateFrame:'arkit_world',metricSource:'ARKit camera transform translations and recorded per-frame software-device depth_units',geoStatus:'no GPS georeference claimed'});
    const cameraPositions=frames.map(f=>f.model.cameraCenter),bbox=[0,1,2].map(k=>[Math.min(...cameraPositions.map(p=>p[k])),Math.max(...cameraPositions.map(p=>p[k]))]);
    const crossView=[];
    for(let i=0;i<frames.length-1;i++){
      const target=frames[i+1],nextDepthRef=scan.depths[target.sourceOrdinal],depth=pixels.get(`${nextDepthRef.chunkPos}:${nextDepthRef.messageIndex}`),errors=[];let inFrame=0;
      for(const p of points){if(p.frame!==i)continue;const uv=projectWorld(target.model,c,p.world),x=Math.round(uv[0]),y=Math.round(uv[1]);if(uv[2]<=0||x<0||y<0||x>=c.width||y>=c.height)continue;inFrame++;const raw=depth.data.readUInt16LE(y*depth.step+2*x);if(!raw||raw===65535)continue;const measured=raw*scan.depthUnitM;if(measured<.2||measured>maxSeedDepthM)continue;errors.push(Math.abs(uv[2]-measured));}
      errors.sort((a,b)=>a-b);crossView.push({from:frames[i].name,to:target.name,inFrame,measured:errors.length,medianAbsDepthResidualM:errors[Math.floor(errors.length/2)]??null,p90AbsDepthResidualM:errors[Math.floor(errors.length*.9)]??null,interpretation:'includes occlusions/newly exposed surfaces; diagnostic only, not triangulation or pose refinement'});
    }
    const sourceSha256=await hashFile(file),after=fs.statSync(file);if(after.size!==stat.size||after.mtimeMs!==stat.mtimeMs)throw Error('source changed during sampling');
    const mcapPath=path.join(staging,'tank-real.mcap'),read=await openRecording(mcapPath);let messages=0,previous=-1n;const counts={},hashes=[];let depthHashMatches=0,poseMatches=0,calibrationMatches=0;
    try{for await(const m of read.reader.readMessages()){if(m.logTime<previous)throw Error('MCAP time decreases');previous=m.logTime;messages++;const ch=read.reader.channelsById.get(m.channelId),schema=read.reader.schemasById.get(ch.schemaId).name;counts[ch.topic]=(counts[ch.topic]||0)+1;
      const decoded=decodeArachnidPayload(schema,ch.messageEncoding,m.data);if(ch.topic==='/d455/color'){const f=frames[counts[ch.topic]-1];if(String(m.logTime)!==f.timestamp_ns||Buffer.from(m.data).readBigUInt64LE(0)!==m.logTime)throw Error('MCAP exact color timestamp differs');const data=typeof decoded.data==='string'?Buffer.from(decoded.data,'base64'):Buffer.from(decoded.data);if(hash(data)!==f.sourceColorPayloadSha256)throw Error('MCAP color pixels differ from source');hashes.push(hash(data));}
      if(ch.topic==='/d455/depth'){
        const f=frames[counts[ch.topic]-1],data=typeof decoded.data==='string'?Buffer.from(decoded.data,'base64'):Buffer.from(decoded.data);
        if(String(m.logTime)!==f.timestamp_ns||Buffer.from(m.data).readBigUInt64LE(0)!==m.logTime||hash(data)!==f.sourceDepthPayloadSha256||decoded.depth_scale_m!==scan.depthUnitM)throw Error('MCAP depth clock/pixels/units differ from source');depthHashMatches++;
      }
      if(ch.topic==='/arkit/pose'){
        const f=frames[counts[ch.topic]-1],p=scan.poses[f.sourceOrdinal],stored=Buffer.from(m.data).toString('utf8');
        if(String(m.logTime)!==f.timestamp_ns||!stored.includes('"timestamp_ns":'+f.timestamp_ns+',')||JSON.stringify(Object.values(decoded.translation))!==JSON.stringify(p.translation)||JSON.stringify(Object.values(decoded.rotation))!==JSON.stringify(p.quaternion))throw Error('MCAP pose clock/transform differs from source');poseMatches++;
      }
      if(ch.topic.endsWith('/camera_info')){
        if(['width','height','fx','fy','cx','cy'].some(k=>decoded[k]!==c[k])||JSON.stringify(decoded.K)!==JSON.stringify(c.K)||JSON.stringify(decoded.D)!==JSON.stringify(c.D))throw Error('MCAP recorded calibration differs');calibrationMatches++;
      }
    }}finally{await read.close()}
    if(counts['/d455/color']!==maxFrames||counts['/d455/depth']!==maxFrames||counts['/arkit/pose']!==maxFrames||counts['/d455/color/camera_info']!==1||counts['/d455/depth/camera_info']!==1)throw Error('MCAP reopened counts failed');
    const source={provider:'s3-cached-local',sourceId,file,bytes:stat.size,sha256:sourceSha256,identityEvidence:'local original matches independently checked S3 first/last 65536-byte ranges per research/KNOWN-GOOD-CAPTURES.md; entire local SHA recorded here'};
    const mcapStat=fs.statSync(mcapPath),mcapSha256=await hashFile(mcapPath);
    const derivedSource={id:captureId,name:'tank-real.mcap',provider:'derived',path:path.join(outDir,'tank-real.mcap'),bytes:mcapStat.size,mtimeMs:mcapStat.mtimeMs,sha256:mcapSha256};
    const report={schema:'arachnid.tank-capture-preparation/v1',source,derivedSource,createdAt:new Date().toISOString(),sampleMcap:{path:'tank-real.mcap',bytes:mcapStat.size,sha256:mcapSha256,counts,messages,reopened:true,sourceColorHashMatches:hashes.length,sourceDepthHashMatches:depthHashMatches,sourcePoseTransformMatches:poseMatches,sourceCalibrationMatches:calibrationMatches,exactEpochNanoseconds:true},dataset:{path:'dataset',frames:frames.length,cameras:1,points:points.length,scaleSource:'arkit',sourceType:'RGB training with RGB-D-seeded initialization from train frames only; not SfM triangulation',maxSelfProjectionResidualPx:maxRoundtripPx,depthSupervision:false},evaluation:split,calibration:scan.calibration,depthUnitM:scan.depthUnitM,frames,selection,trajectory:scan.trajectory,maxPoseLogDeltaMs:scan.maxPoseLogDeltaMs,cameraBbox:bbox,crossViewDepth:crossView,converter,limitations:['256x192 RGB limits visual detail.','One continuous trajectory segment selected; break thresholds are segmentation controls, not a drift-free pose claim.','Seed pixels every '+seedStride+' pixels, sensor Z .2..'+maxSeedDepthM+'m; raw sampled sensor depth retained separately.','Heldout RGB/depth is excluded from initialization and observations; camera poses/calibration remain available for evaluation.','Self projection confirms coordinate/binary conventions; it is not an independent multi-view pose quality score.','Cross-view depth includes occlusions and sensor error; diagnostic may read heldout depth but never feeds training initialization.','ARKit world has metric translations but no GPS/ENU anchoring.','No inference, CUDA training, thermal data, or depth-supervision success is claimed.','Preview JSON parser may round epoch uint64; binary image CDR/MCAP clocks and report decimal strings preserve exact source nanoseconds.'],sourceReferences:['orin-drone/ipad-scanner/ArachnidScanner/Sources/RSPipeline.swift:240','orin-drone/ipad-scanner/ArachnidScanner/Sources/RSBagRecorder.swift:376','orin-drone/flight-ui-static/mesh-worker/defects/grid.py:47','orin-drone/flight-ui-static/scripts/segment-align/make_ipad_sample.py:1']};
    report.preparationParameters={maxFrames,testEvery,seedStride,maxSeedDepthM};
    report.comparisonNote=comparisonNote;
    json(path.join(staging,'report.json'),report);json(path.join(staging,'request.json'),{schema:'arachnid.reconstruction-request/v1',captureId,source:derivedSource,parentSource:source,sourceDataset:'dataset',sampleMcap:'tank-real.mcap',mode:'rgb-depth-seeded',evaluation:split,preparationParameters:report.preparationParameters,comparisonNote,train:{iterations:7000,strategy:'mrnf',depthSupervision:false,eval:true,testEvery,requiredFlags:split.requiredFlags,required:'LichtFeld CUDA runtime; verify actual binary flags and loaded evaluation names against manifest'},state:'prepared'});
    stop(signal);if(fs.existsSync(outDir))throw Error('output appeared during preparation');fs.renameSync(staging,outDir);installed=true;
    return{dataset:path.join(outDir,'dataset'),mcap:path.join(outDir,'tank-real.mcap'),reportPath:path.join(outDir,'report.json'),requestPath:path.join(outDir,'request.json'),report};
  }finally{mcap?.close();if(!installed&&fs.existsSync(staging))fs.rmSync(staging,{recursive:true,force:true})}
}
if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const[file,outDir,count]=process.argv.slice(2);const controller=new AbortController();process.once('SIGTERM',()=>controller.abort());process.once('SIGINT',()=>controller.abort());
  try{const{report,...paths}=await prepareTankCapture({file,outDir,maxFrames:count?Number(count):64,signal:controller.signal,onProgress:p=>console.log(JSON.stringify(p))});console.log(JSON.stringify({...paths,datasetSummary:report.dataset,source:report.source}));}
  catch(e){console.error('tank_capture_prepare:',e.message);process.exitCode=controller.signal.aborted?130:2}
}
