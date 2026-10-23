#!/usr/bin/env node
/** Real rosbag sampling for the depth producer. No model inference or shared UI.
 * API: sampleRigBag({file,outDir,maxFrames=8,onProgress,signal,colorTopic,depthTopic})
 * -> {imagesDir,sensorDir,rawSensorDir,reportPath,registration,frames,report}.
 * sensorDir is null when calibration/clock registration cannot be established.
 * Registered .f32 files are little-endian float32 COLOR-CAMERA Z in metres;
 * their companion PNGs are uint16 millimetres (zero invalid). No hole filling.
 */
import fs from 'node:fs';
import path from 'node:path';
import {createHash,randomUUID} from 'node:crypto';
import {deflateSync} from 'node:zlib';
import {pathToFileURL,fileURLToPath} from 'node:url';
import {normalizeCoverage,coverageSelector,nearestSortedIndex} from '../depth-coverage.mjs';

const APP=process.env.SPLAT_STUDIO_APP||'/Users/ben/Library/Mobile Documents/com~apple~CloudDocs/ARACHNID/Development/arachnid-splat-studio/app';
const bag=await import(pathToFileURL(path.join(APP,'lib/rosbag.mjs')));
const NS=1000000000n;
const abort=signal=>signal?.throwIfAborted();
const hash=bytes=>createHash('sha256').update(bytes).digest('hex');
const abs=n=>n<0n?-n:n;

export function rosTimeExact(bytes,offset=0){
  if(bytes.length<offset+8)throw Error('truncated ROS time');
  const sec=bytes.readUInt32LE(offset),nsec=bytes.readUInt32LE(offset+4);
  if(nsec>=1e9)throw Error('invalid ROS nanoseconds');
  return BigInt(sec)*NS+BigInt(nsec);
}
function rosString(bytes,offset){
  if(offset+4>bytes.length)throw Error('truncated ROS string');
  const n=bytes.readUInt32LE(offset),next=offset+4+n;
  if(next>bytes.length)throw Error('truncated ROS string body');
  return {value:bytes.toString('utf8',offset+4,next),next};
}
function exactImage(bytes){
  const frame=rosString(bytes,12),image=bag.decodeRosImage(bytes);
  const enc=rosString(bytes,frame.next+8),bigEndian=bytes[enc.next]===1;
  const declared=bytes.readUInt32LE(enc.next+5);
  if(image.data.length!==declared||image.data.length<image.height*image.step)throw Error('truncated image pixels');
  // librealsense / the iPad software device append the frame's float32 depth units after the array.
  const end=enc.next+9+declared,depthUnits=bytes.length-end===4?bytes.readFloatLE(end):null;
  return {...image,timestampNs:String(rosTimeExact(bytes,4)),sequence:bytes.readUInt32LE(0),frameId:frame.value,bigEndian,depthUnits};
}
export function cameraInfo(bytes){
  const frame=rosString(bytes,12);let offset=frame.next;
  const height=bytes.readUInt32LE(offset),width=bytes.readUInt32LE(offset+4);offset+=8;
  const distortion=rosString(bytes,offset);offset=distortion.next;
  const n=bytes.readUInt32LE(offset);offset+=4;
  if(n>16||offset+(n+9)*8>bytes.length)throw Error('invalid CameraInfo coefficients');
  const D=Array.from({length:n},(_,i)=>bytes.readDoubleLE(offset+i*8));offset+=n*8;
  const K=Array.from({length:9},(_,i)=>bytes.readDoubleLE(offset+i*8));
  if(!width||!height||K.some(x=>!Number.isFinite(x))||D.some(x=>!Number.isFinite(x))||K[0]<=0||K[4]<=0)throw Error('invalid CameraInfo intrinsics');
  return {width,height,fx:K[0],fy:K[4],cx:K[2],cy:K[5],K,D,distortionModel:distortion.value,frameId:frame.value};
}
export function decodeTransform(bytes){
  if(bytes.length!==56)throw Error('expected geometry_msgs/Transform (56 bytes)');
  const a=Array.from({length:7},(_,i)=>bytes.readDoubleLE(i*8));
  if(a.some(x=>!Number.isFinite(x)))throw Error('nonfinite extrinsic');
  let[x,y,z,w]=a.slice(3),norm=Math.hypot(x,y,z,w);
  if(Math.abs(norm-1)>1e-3)throw Error('non-unit extrinsic quaternion');
  x/=norm;y/=norm;z/=norm;w/=norm;
  return {translation:a.slice(0,3),quaternion:a.slice(3),R:[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]};
}
const mv=(r,p)=>[r[0]*p[0]+r[1]*p[1]+r[2]*p[2],r[3]*p[0]+r[4]*p[1]+r[5]*p[2],r[6]*p[0]+r[7]*p[1]+r[8]*p[2]];
const transpose=r=>[r[0],r[3],r[6],r[1],r[4],r[7],r[2],r[5],r[8]];
/** Bag tf entries are PIN->STREAM, per librealsense device::get_extrinsics.
 * Therefore depth->color = (pin->color) compose inverse(pin->depth).
 */
export function depthToColor(depthTf,colorTf){
  const rt=transpose(depthTf.R),R=Array.from({length:9},(_,i)=>{const row=Math.floor(i/3),col=i%3;return colorTf.R[row*3]*rt[col]+colorTf.R[row*3+1]*rt[3+col]+colorTf.R[row*3+2]*rt[6+col]});
  const t=mv(R,depthTf.translation);
  return {R,translation:colorTf.translation.map((v,i)=>v-t[i])};
}
function supportedCamera(c,deproject=false){
  if(c.D.every(v=>v===0))return;
  if(!['Brown Conrady','Inverse Brown Conrady','Modified Brown Conrady','plumb_bob'].includes(c.distortionModel))throw Error(`unsupported distortion ${c.distortionModel}`);
  if(deproject&&c.distortionModel==='Modified Brown Conrady')throw Error('cannot deproject modified Brown Conrady');
}
export function deproject(c,u,v,z){
  supportedCamera(c,true);
  const xo=(u-c.cx)/c.fx,yo=(v-c.cy)/c.fy;let x=xo,y=yo;
  if(c.D.some(n=>n!==0)){const[k1,k2,p1,p2,k3]=c.D;for(let i=0;i<10;i++){
    const r2=x*x+y*y,inv=1/(1+((k3*r2+k2)*r2+k1)*r2);
    const xq=c.distortionModel==='Inverse Brown Conrady'?x/inv:x,yq=c.distortionModel==='Inverse Brown Conrady'?y/inv:y;
    x=(xo-(2*p1*xq*yq+p2*(r2+2*xq*xq)))*inv;
    y=(yo-(2*p2*xq*yq+p1*(r2+2*yq*yq)))*inv;
  }}return[x*z,y*z,z];
}
/** Same inverse/modified-vs-Brown projection branches as librealsense rs.cpp. */
export function project(c,p){
  supportedCamera(c);let x=p[0]/p[2],y=p[1]/p[2];
  if(c.D.some(n=>n!==0)){const[k1,k2,p1,p2,k3]=c.D,r2=x*x+y*y,f=1+k1*r2+k2*r2*r2+k3*r2*r2*r2;
    if(['Inverse Brown Conrady','Modified Brown Conrady'].includes(c.distortionModel)){x*=f;y*=f;const dx=x+2*p1*x*y+p2*(r2+2*x*x),dy=y+2*p2*x*y+p1*(r2+2*y*y);x=dx;y=dy;}
    else {const dx=x*f+2*p1*x*y+p2*(r2+2*x*x),dy=y*f+2*p2*x*y+p1*(r2+2*y*y);x=dx;y=dy;}
  }return[x*c.fx+c.cx,y*c.fy+c.cy];
}
export function registerDepth(image,depthCamera,colorCamera,transform,unitM){
  if(!Number.isFinite(unitM)||unitM<=0)throw Error('recorded depth units are missing');
  if(!['mono16','16UC1','z16'].includes(image.encoding))throw Error(`unsupported depth encoding ${image.encoding}`);
  if(image.width!==depthCamera.width||image.height!==depthCamera.height)throw Error('depth intrinsics/image size mismatch');
  if(image.step<image.width*2||image.data.length<image.step*image.height)throw Error('invalid depth row stride/body');
  supportedCamera(depthCamera,true);supportedCamera(colorCamera);
  const values=new Float32Array(colorCamera.width*colorCamera.height);let sourceValid=0,saturated=0,projected=0;
  for(let y=0;y<image.height;y++)for(let x=0;x<image.width;x++){
    const raw=image.bigEndian?image.data.readUInt16BE(y*image.step+x*2):image.data.readUInt16LE(y*image.step+x*2);
    if(raw===65535){saturated++;continue}if(!raw)continue;sourceValid++;
    const p=mv(transform.R,deproject(depthCamera,x,y,raw*unitM)).map((n,i)=>n+transform.translation[i]);
    if(!p.every(Number.isFinite)||p[2]<=0)continue;
    const uv=project(colorCamera,p),u=Math.round(uv[0]),v=Math.round(uv[1]);
    if(u<0||v<0||u>=colorCamera.width||v>=colorCamera.height)continue;projected++;
    const i=v*colorCamera.width+u;if(!values[i]||p[2]<values[i])values[i]=p[2];
  }
  return {values,width:colorCamera.width,height:colorCamera.height,sourceValid,saturated,projected,stats:depthStats(values)};
}
export function depthStats(values){const valid=[];let invalid=0;for(const x of values){if(Number.isFinite(x)&&x>0)valid.push(x);else invalid++}valid.sort((a,b)=>a-b);return{pixels:values.length,valid:valid.length,invalid,validFraction:valid.length/values.length,minM:valid[0]??null,medianM:valid[Math.floor(valid.length/2)]??null,maxM:valid.at(-1)??null};}

const crcTable=Uint32Array.from({length:256},(_,n)=>{for(let i=0;i<8;i++)n=n&1?0xedb88320^(n>>>1):n>>>1;return n>>>0});
function crc32(b){let c=0xffffffff;for(const n of b)c=crcTable[(c^n)&255]^(c>>>8);return(c^0xffffffff)>>>0}
function pngChunk(type,data){const b=Buffer.alloc(data.length+12);b.writeUInt32BE(data.length);b.write(type,4);data.copy(b,8);b.writeUInt32BE(crc32(b.subarray(4,-4)),b.length-4);return b;}
export function encodePng({width,height,data,bitDepth=8,colorType=2}){
  const channels=colorType===2?3:colorType===0?1:0;if(!channels||![8,16].includes(bitDepth)||(colorType===2&&bitDepth!==8))throw Error('unsupported PNG layout');
  const row=width*channels*bitDepth/8;if(data.length!==height*row)throw Error('PNG data length mismatch');
  const scan=Buffer.alloc(height*(row+1));for(let y=0;y<height;y++)data.copy(scan,y*(row+1)+1,y*row,(y+1)*row);
  const ihdr=Buffer.alloc(13);ihdr.writeUInt32BE(width);ihdr.writeUInt32BE(height,4);ihdr[8]=bitDepth;ihdr[9]=colorType;
  return Buffer.concat([Buffer.from('89504e470d0a1a0a','hex'),pngChunk('IHDR',ihdr),pngChunk('IDAT',deflateSync(scan)),pngChunk('IEND',Buffer.alloc(0))]);
}
function gray16(values,width,height,scale=1){const data=Buffer.alloc(values.length*2);let clipped=0;for(let i=0;i<values.length;i++){const n=Math.round(values[i]*scale);if(!Number.isFinite(n)||n<=0||n>=65535){if(n>=65535)clipped++;continue}data.writeUInt16BE(n,i*2)}return {png:encodePng({width,height,data,bitDepth:16,colorType:0}),clipped};}

/** Reuse the app's index, framing and decompression, but preserve raw ROS u32
 * seconds/nanoseconds here: its preview readChunkMessages converts to Number.
 */
export async function exactMessages(src,pos){
  const f=await bag.readRecordFrame(src,pos);if(!f||f.op!==bag.OP.CHUNK)throw Error(`invalid chunk at ${pos}`);
  const size=f.fields.size?.readUInt32LE(0);if(f.dataLength>bag.MAX_CHUNK_BYTES||size>bag.MAX_CHUNK_BYTES)throw Error('bag chunk exceeds sample limit');
  const compression=f.fields.compression?.toString('ascii')||'none',raw=await src.read(f.dataOffset,f.dataLength);
  const inner=compression==='none'?raw:compression==='lz4'?bag.lz4DecompressFrame(raw):compression==='bz2'?await bag.bz2Decompress(raw):null;
  if(!inner)throw Error(`unsupported chunk compression ${compression}`);if(size!=null&&inner.length!==size)throw Error('inflated chunk length mismatch');
  const messages=[];let p=0;
  while(p<inner.length){const start=p;if(p+4>inner.length)throw Error('truncated chunk record');const hl=inner.readUInt32LE(p);p+=4;
    if(hl>1048576||p+hl+4>inner.length)throw Error('truncated chunk header');const fields=bag.parseHeaderFields(inner.subarray(p,p+hl));p+=hl;
    const n=inner.readUInt32LE(p);p+=4;if(p+n>inner.length)throw Error('truncated chunk body');const data=inner.subarray(p,p+n);p+=n;
    if(fields.op?.[0]===bag.OP.MESSAGE_DATA&&fields.conn&&fields.time)messages.push({conn:fields.conn.readUInt32LE(0),logTimeNs:String(rosTimeExact(fields.time)),data,recordOffset:start});
  }return messages;
}
export function evenlySpacedFrames(frames,count){
  if(!frames.length)return[];if(count>=frames.length)return frames.slice();if(count===1)return[frames[Math.floor(frames.length/2)]];
  const first=BigInt(frames[0].timestampNs),span=BigInt(frames.at(-1).timestampNs)-first,selected=new Map();
  for(let k=0;k<count;k++){const t=first+span*BigInt(k)/BigInt(count-1);let best=frames[0];for(const f of frames)if(abs(BigInt(f.timestampNs)-t)<abs(BigInt(best.timestampNs)-t))best=f;selected.set(`${best.chunkPos}:${best.recordOffset}`,best);}
  return [...selected.values()];
}
// `depths` must be ascending by timestampNs (sampleRigBag sorts them): binary search, not a scan.
export function nearestDepth(color,depths,maxDeltaMs=30){
  const t=BigInt(color.timestampNs),i=nearestSortedIndex(depths,t,d=>BigInt(d.timestampNs)),best=i<0?null:depths[i];
  if(!best)return null;const delta=BigInt(best.timestampNs)-t;return abs(delta)<=BigInt(Math.round(maxDeltaMs*1e6))?{...best,deltaNs:String(delta),deltaMs:Number(delta)/1e6}:null;
}
function nearestTimeNs(sorted,t){
  if(!sorted.length)return null;let lo=0,hi=sorted.length-1;
  while(lo<hi){const mid=(lo+hi)>>1;if(sorted[mid]<t)lo=mid+1;else hi=mid;}
  let best=sorted[lo];for(const i of [lo-1,lo])if(i>=0&&i<sorted.length){const cur=sorted[i]>t?sorted[i]-t:t-sorted[i],bd=best>t?best-t:t-best;if(cur<bd)best=sorted[i]}
  return best;
}
/** Estimate a CONSTANT colour↔depth clock offset (depth ≈ colour + offset) that maximizes the count
 * of colour frames with a depth sample inside the tight residual window `maxDeltaMs`, and report it.
 * The common rig-bag failure is a constant skew (colour and depth on the same domain but not
 * co-timestamped); applying the found offset makes those bags pair. A candidate offset comes from
 * each depth frame's nearest colour (robust to depth decimation); it is only ADOPTED when it beats
 * offset 0, so it never worsens pairing. Genuine drift / unrelated clocks yield no improving offset
 * (applied:false) and must be reported honestly, never faked. */
export function estimateClockOffsetNs(colorTimes,depthTimes,maxDeltaMs=30){
  const cmp=(a,b)=>a<b?-1:a>b?1:0;
  const cSorted=[...colorTimes].sort(cmp),dSorted=[...depthTimes].sort(cmp),tolNs=BigInt(Math.round(maxDeltaMs*1e6));
  if(!cSorted.length||!dSorted.length)return {offsetNs:0n,eligible:0,eligibleAtZero:0,medianResidualNs:null,samples:0,applied:false};
  const eligibleAt=off=>{let n=0;for(const c of cSorted){const t=c+off,near=nearestTimeNs(dSorted,t);if(near!=null){const r=near>t?near-t:t-near;if(r<=tolNs)n++}}return n};
  const deltas=dSorted.map(d=>d-nearestTimeNs(cSorted,d)).sort(cmp),median=deltas[deltas.length>>1];
  const eligibleAtZero=eligibleAt(0n);let best={offsetNs:0n,eligible:eligibleAtZero};
  const e=eligibleAt(median);if(e>best.eligible)best={offsetNs:median,eligible:e};
  const resid=dSorted.map(d=>{const t=d-best.offsetNs,near=nearestTimeNs(cSorted,t);return near==null?0n:(t>near?t-near:near-t)}).sort(cmp);
  return {offsetNs:best.offsetNs,eligible:best.eligible,eligibleAtZero,medianResidualNs:resid.length?resid[resid.length>>1]:null,samples:dSorted.length,applied:best.offsetNs!==0n};
}
async function fileHash(file,signal){const h=createHash('sha256');for await(const bytes of fs.createReadStream(file)){abort(signal);h.update(bytes)}return h.digest('hex')}
function writeJson(file,value){fs.writeFileSync(file,JSON.stringify(value,null,2)+'\n')}

export async function sampleRigBag({file,outDir,maxFrames=8,coverage=null,onProgress=()=>{},signal,topic,colorTopic=topic,depthTopic,maxDeltaMs=30}={}){
  if(!file||!outDir)throw Error('file and outDir are required');
  const cover=coverage?normalizeCoverage(coverage):null;
  if(cover?.mode==='sampled')maxFrames=cover.maxFrames;
  if(cover?.mode!=='dense'&&(!Number.isInteger(maxFrames)||maxFrames<1||maxFrames>128))throw Error('maxFrames must be an integer in 1..128');
  if(!Number.isFinite(maxDeltaMs)||maxDeltaMs<0||maxDeltaMs>100)throw Error('maxDeltaMs must be in 0..100');
  file=path.resolve(file);outDir=path.resolve(outDir);if(fs.existsSync(outDir))throw Error('sample output already exists');
  const initial=fs.statSync(file);if(!initial.isFile())throw Error('bag is not a file');
  const src=bag.fileSource(file),staging=outDir+'.part-'+randomUUID();let installed=false;
  try{
    abort(signal);onProgress({stage:'index',detail:'Reading real bag topics'});const index=await bag.indexBag(src);
    const colors=index.topics.filter(t=>t.type==='sensor_msgs/Image'&&t.kind==='color'&&/color|rgb/i.test(t.topic));
    const depths=index.topics.filter(t=>t.type==='sensor_msgs/Image'&&t.kind==='depth');
    const color=colorTopic?colors.find(t=>t.topic===colorTopic):colors.length===1?colors[0]:null;
    const depth=depthTopic?depths.find(t=>t.topic===depthTopic):depths.length===1?depths[0]:null;
    if(!color)throw Error('Select one unambiguous raw color Image topic');
    const connections=new Map(index.connections.map(c=>[c.id,c])),metadata=new Map(),colorFrames=[],depthFrames=[],clockDomains=new Map();
    const streamRoot=t=>t.replace(/\/image\/data$/,'');
    const wantedInfo=new Set([streamRoot(color.topic)+'/info/camera_info',...(depth?[streamRoot(depth.topic)+'/info/camera_info']:[])]);
    for(let i=0;i<index.chunks.length;i++){
      abort(signal);const chunk=index.chunks[i];
      for(const m of await exactMessages(src,chunk.pos)){
        const conn=connections.get(m.conn);if(!conn)throw Error(`missing connection ${m.conn}`);const t=conn.topic;
        if(t===color.topic||t===depth?.topic){const d=exactImage(m.data),target=t===color.topic?colorFrames:depthFrames;target.push({topic:t,chunkPos:chunk.pos,recordOffset:m.recordOffset,logTimeNs:m.logTimeNs,timestampNs:d.timestampNs,sequence:d.sequence,width:d.width,height:d.height,encoding:d.encoding,step:d.step,bigEndian:d.bigEndian,frameId:d.frameId,pixelSha256:hash(d.data),...(t===depth?.topic&&d.depthUnits!=null?{depthUnits:d.depthUnits}:{})});}
        else if(wantedInfo.has(t)||(/\/tf\/\d+$/.test(t)&&[streamRoot(color.topic),depth&&streamRoot(depth.topic)].some(root=>root&&t.startsWith(root+'/')))||/\/option\/Depth_Units\/value$/.test(t)){
          const entry={topic:t,type:conn.type,logTimeNs:m.logTimeNs,payloadSha256:hash(m.data),data:Buffer.from(m.data)};
          if(metadata.has(t)&&metadata.get(t).payloadSha256!==entry.payloadSha256)throw Error(`changing calibration requires per-frame handling: ${t}`);metadata.set(t,entry);
        }else if(t.endsWith('/image/metadata')&&conn.type==='diagnostic_msgs/KeyValue'){
          const key=rosString(m.data,0),value=rosString(m.data,key.next);if(key.value==='timestamp_domain'){const set=clockDomains.get(t)||new Set();set.add(value.value);clockDomains.set(t,set);}
        }
      }
      if(i%25===0||i===index.chunks.length-1)onProgress({stage:'scan',chunks:i+1,totalChunks:index.chunks.length});
    }
    const order=(a,b)=>BigInt(a.timestampNs)<BigInt(b.timestampNs)?-1:BigInt(a.timestampNs)>BigInt(b.timestampNs)?1:a.recordOffset-b.recordOffset;
    colorFrames.sort(order);depthFrames.sort(order);if(!colorFrames.length)throw Error('bag contains no color frames');
    // Find + apply a constant colour↔depth clock offset so constant-skew bags pair. The stored
    // depth.timestampNs is then expressed in the colour capture clock (offset-corrected) and deltas
    // are the small post-offset residuals, so compare_depth.validate_pair passes with maxDeltaMs as
    // the residual tolerance. The raw depth clock is retained per frame as rawTimestampNs.
    const clockOffset=depth&&depthFrames.length?estimateClockOffsetNs(colorFrames.map(f=>BigInt(f.timestampNs)),depthFrames.map(f=>BigInt(f.timestampNs)),maxDeltaMs):{offsetNs:0n,eligible:0,eligibleAtZero:0,medianResidualNs:null,samples:0,applied:false};
    const alignedDepth=clockOffset.applied?depthFrames.map(d=>({...d,rawTimestampNs:d.timestampNs,timestampNs:String(BigInt(d.timestampNs)-clockOffset.offsetNs),clockOffsetNs:String(clockOffset.offsetNs)})):depthFrames;
    const eligible=depth?colorFrames.filter(f=>nearestDepth(f,alignedDepth,maxDeltaMs)):colorFrames;
    const pool=eligible.length?eligible:colorFrames,warnings=[];
    // Dense coverage (Depth Enhance): every stride-th eligible colour frame inside the window, the
    // window measured in seconds from the FIRST colour frame; capped. Otherwise evenly spaced.
    let selected;
    if(cover?.mode==='dense'){const origin=BigInt(colorFrames[0].timestampNs),select=coverageSelector(cover);selected=pool.filter((f,i)=>select(i,Number(BigInt(f.timestampNs)-origin)/1e9));if(!selected.length)throw Error('No colour frame falls inside the requested coverage window')}
    else selected=evenlySpacedFrames(pool,maxFrames);
    if(depth&&clockOffset.applied)warnings.push(`Measured colour↔depth clock offset ${(Number(clockOffset.offsetNs)/1e6).toFixed(3)} ms and applied it → ${eligible.length}/${colorFrames.length} colour frames paired within ${maxDeltaMs} ms residual (was ${clockOffset.eligibleAtZero} at offset 0)`);
    if(depth&&cover?.mode!=='dense'&&eligible.length<maxFrames)warnings.push(`Only ${eligible.length} color frames have synchronized depth within ${maxDeltaMs} ms${clockOffset.applied?' residual after offset':''}`);
    let calibration=null,registration={registered:false,reason:'No depth topic'},unitM=null;
    if(depth){try{
      const cr=streamRoot(color.topic),dr=streamRoot(depth.topic),ci=metadata.get(cr+'/info/camera_info'),di=metadata.get(dr+'/info/camera_info');
      if(!ci||!di)throw Error('CameraInfo is missing');
      const ct=[...metadata.values()].filter(m=>m.topic.startsWith(cr+'/tf/')),dt=[...metadata.values()].filter(m=>m.topic.startsWith(dr+'/tf/'));
      const colorCamera=cameraInfo(ci.data),depthCamera=cameraInfo(di.data);supportedCamera(colorCamera);supportedCamera(depthCamera,true);
      // The iPad ARKit recorder resamples colour onto the sceneDepth grid: identical recorded pinhole
      // calibration and identity tfs, but in separate reference groups. That grid IS the registration.
      const sameGrid=['width','height','fx','fy','cx','cy'].every(k=>colorCamera[k]===depthCamera[k])&&colorCamera.D.every(v=>v===0)&&depthCamera.D.every(v=>v===0);
      const identityTf=m=>{const t=decodeTransform(m.data);return Math.hypot(...t.translation)<1e-6&&Math.abs(t.R[0]+t.R[4]+t.R[8]-3)<1e-9};
      if(ct.length!==1||dt.length!==1)throw Error('extrinsics do not share one reference group');
      const sharedGroup=ct[0].topic.split('/').at(-1)===dt[0].topic.split('/').at(-1);
      if(!sharedGroup&&!(sameGrid&&identityTf(ct[0])&&identityTf(dt[0])))throw Error('extrinsics do not share one reference group');
      const units=[...metadata.values()].find(m=>m.topic===dr.replace(/\/Depth_[^/]+$/,'')+'/option/Depth_Units/value');
      const frameUnits=[...new Set(depthFrames.map(f=>f.depthUnits).filter(u=>u!=null))];
      if(units&&units.data.length===4)unitM=units.data.readFloatLE(0);
      else if(frameUnits.length===1&&depthFrames.every(f=>f.depthUnits!=null))unitM=frameUnits[0];
      else throw Error(frameUnits.length>1?'per-frame depth units change during the recording':'recorded Depth_Units option is missing');
      if(!Number.isFinite(unitM)||unitM<=0)throw Error('invalid recorded depth units');
      const colorTf=decodeTransform(ct[0].data),depthTf=decodeTransform(dt[0].data),transform=sharedGroup?depthToColor(depthTf,colorTf):{R:[1,0,0,0,1,0,0,0,1],translation:[0,0,0]};
      calibration={color:colorCamera,depth:depthCamera,colorTf,depthTf,depthToColor:transform,depthUnitM:unitM,unitsSource:units?'Depth_Units option':'per-frame depth_units after each depth image',sharedGrid:!sharedGroup,evidence:[ci,di,ct[0],dt[0],...(units?[units]:[])].map(({data,...rest})=>rest)};
      const cd=[...(clockDomains.get(cr+'/image/metadata')||[])],dd=[...(clockDomains.get(dr+'/image/metadata')||[])];
      // One capture per frame on a shared grid: every synchronized colour frame has a depth frame with
      // the IDENTICAL header stamp, which proves the common clock without a Global/System domain tag.
      const sameStamps=!sharedGroup&&!clockOffset.applied&&eligible.length>0&&eligible.every(f=>nearestDepth(f,alignedDepth,maxDeltaMs)?.deltaNs==='0');
      if(!sameStamps&&(cd.length!==1||dd.length!==1||cd[0]!==dd[0]||!/global|system/i.test(cd[0])))throw Error(`unverified common capture clock: color=${cd.join(',')} depth=${dd.join(',')}`);
      if(sameStamps){cd.length=0;cd.push('Shared Capture Stamps')}   // compare_depth.py SHARED_CAPTURE: identical per-frame colour/depth header stamps
      registration={registered:true,reason:sharedGroup?'Recorded extrinsics and distortion-aware projection into color camera':'Identical recorded pinhole calibration and identity tfs: colour shares the depth grid (identity registration)',method:'depth pixel centers -> color projection -> nearest pixel with nearest-Z occlusion test; no hole fill',depthDefinition:'color camera axial Z in metres',clockDomain:cd[0],maxDeltaMs,metricSource:units?'recorded D455 depth units':'recorded per-frame depth_units',
        clockOffsetMs:Number(clockOffset.offsetNs)/1e6,clockOffsetNs:String(clockOffset.offsetNs),clockOffsetApplied:clockOffset.applied,residualMedianMs:clockOffset.medianResidualNs!=null?Number(clockOffset.medianResidualNs)/1e6:null,
        clockNote:clockOffset.applied?'depth.timestampNs is expressed in the colour capture clock (constant offset applied); deltas are post-offset residuals within maxDeltaMs; raw depth clock retained as rawTimestampNs':'colour and depth are co-timestamped on a common clock; no offset applied',
        accuracyClaim:'Calibration establishes correspondence; sensor noise and temporal motion remain. This is not ground truth.'};
    }catch(error){registration={registered:false,reason:error.message};warnings.push('Sensor comparison refused: '+error.message)}}
    fs.mkdirSync(staging,{recursive:true});for(const d of ['images','sensor-raw','sensor-depth'])fs.mkdirSync(path.join(staging,d));
    const pairs=selected.map(color=>({color,depth:nearestDepth(color,alignedDepth,maxDeltaMs)}));
    // Decode pixels lazily with a small chunk cache instead of holding every selected colour + depth
    // image in memory (dense coverage selects hundreds of frames). Pairs are in time order, so the
    // chunks they need are local.
    const chunkCache=new Map();
    const pixelOf=async f=>{let msgs=chunkCache.get(f.chunkPos);if(!msgs){abort(signal);msgs=new Map((await exactMessages(src,f.chunkPos)).map(m=>[m.recordOffset,m]));chunkCache.set(f.chunkPos,msgs);while(chunkCache.size>4)chunkCache.delete(chunkCache.keys().next().value)}
      const m=msgs.get(f.recordOffset);if(!m)throw Error(`missing image record ${f.chunkPos}:${f.recordOffset}`);return exactImage(m.data)};
    const frames=[];
    for(let i=0;i<pairs.length;i++){
      abort(signal);const pair=pairs[i],stem=String(i+1).padStart(4,'0'),c=await pixelOf(pair.color),rgb=bag.rawImageToRgb(c,c.width);
      if(!['rgb8','bgr8','rgba8','bgra8','8UC3','8UC4'].includes(c.encoding)||!rgb||c.step<c.width*(/rgba|bgra|8UC4/.test(c.encoding)?4:3))throw Error(`unsupported/malformed color ${c.encoding}`);
      const colorPng=encodePng({width:rgb.width,height:rgb.height,data:rgb.rgb});
      fs.writeFileSync(path.join(staging,'images',stem+'.png'),colorPng);
      const frame={name:stem+'.png',image:'images/'+stem+'.png',sourceSha256:hash(colorPng),timestamp_ns:pair.color.timestampNs,color:pair.color,depth:pair.depth,depthRegistered:false};
      if(pair.depth){const d=await pixelOf(pair.depth);if(!['mono16','16UC1','z16'].includes(d.encoding))throw Error('unsupported sensor depth encoding');
        const raw=new Uint16Array(d.width*d.height);for(let y=0;y<d.height;y++)for(let x=0;x<d.width;x++)raw[y*d.width+x]=d.bigEndian?d.data.readUInt16BE(y*d.step+x*2):d.data.readUInt16LE(y*d.step+x*2);
        frame.rawDepth='sensor-raw/'+stem+'.png';fs.writeFileSync(path.join(staging,frame.rawDepth),gray16(raw,d.width,d.height).png);
        if(registration.registered){if(c.width!==calibration.color.width||c.height!==calibration.color.height)throw Error('color CameraInfo/image dimensions mismatch');const aligned=registerDepth(d,calibration.depth,calibration.color,calibration.depthToColor,unitM);
          const binary=Buffer.alloc(aligned.values.length*4);for(let p=0;p<aligned.values.length;p++)binary.writeFloatLE(aligned.values[p],p*4);
          frame.sensorDepth='sensor-depth/'+stem+'.f32';frame.sensorDepthPng='sensor-depth/'+stem+'.png';frame.depthRegistered=true;frame.sensorStats=aligned.stats;frame.rawValid=aligned.sourceValid;frame.rawSaturated=aligned.saturated;frame.sensorShape=[aligned.height,aligned.width];
          fs.writeFileSync(path.join(staging,frame.sensorDepth),binary);const quant=gray16(aligned.values,aligned.width,aligned.height,1000);frame.pngClipped=quant.clipped;fs.writeFileSync(path.join(staging,frame.sensorDepthPng),quant.png);
        }
      }else warnings.push(`${stem}: no sensor frame within ${maxDeltaMs} ms`);
      frames.push(frame);onProgress({stage:'samples',frame:i+1,totalFrames:pairs.length});
    }
    const sourceSha256=await fileHash(file,signal),after=fs.statSync(file);if(initial.size!==after.size||initial.mtimeMs!==after.mtimeMs)throw Error('source changed while sampling');
    let provenance=null;try{const p=JSON.parse(fs.readFileSync(file+'.source.json'));provenance={provider:p.provider,sourceId:p.sourceId,bytes:p.bytes,importedAt:p.importedAt};}catch{}
    const report={schema:'arachnid.rig-depth-sample/v1',createdAt:new Date().toISOString(),source:{file,bytes:initial.size,sha256:sourceSha256,provenance},topics:index.topics,indexVia:index.via,counts:{color:colorFrames.length,depth:depthFrames.length,synchronizedColor:eligible.length,sampled:frames.length,registered:frames.filter(f=>f.depthRegistered).length},clockOffset:{offsetMs:Number(clockOffset.offsetNs)/1e6,offsetNs:String(clockOffset.offsetNs),applied:clockOffset.applied,eligible:clockOffset.eligible,eligibleAtZero:clockOffset.eligibleAtZero,medianResidualMs:clockOffset.medianResidualNs!=null?Number(clockOffset.medianResidualNs)/1e6:null,samples:clockOffset.samples},coverage:cover,sampling:cover?.mode==='dense'?`every ${cover.stride} eligible colour frame(s) in the window, capped at ${cover.cap}; nearest sensor depth within the configured tolerance`:'nearest frame to evenly spaced capture-header times across color frames having sensor depth within the configured tolerance; if none, RGB-only extraction',clocks:{export:'exact ROS u32 sec/u32 nsec combined via BigInt and stored as decimal strings',bagLog:'relative recorder elapsed time; never relabeled UTC',captureHeader:'original device timestamp, domains recorded below',previewIndex:'shared index uses Number; its approximate times are not used for sampling or exported frame clocks',domains:Object.fromEntries([...clockDomains].map(([k,v])=>[k,[...v]]))},camera:calibration?.color??null,calibration,registration,frames,warnings,quality:{scope:'sampled sensor projection only; no Depth Anything inference or reconstruction accuracy claim',registeredValues:'float32 little endian color-camera axial Z metres; zero invalid',pngValues:'uint16 millimetres; zero invalid; values >=65.535m excluded from PNG only',rawValues:'uint16 recorded depth units; zero and 65535 excluded',holeFilling:false},references:['https://github.com/IntelRealSense/librealsense/blob/master/src/device.cpp#L204-L216','https://github.com/IntelRealSense/librealsense/blob/master/src/media/ros/ros_writer.cpp#L116-L129','https://github.com/IntelRealSense/librealsense/blob/master/src/rs.cpp#L3938-L4043']};
    writeJson(path.join(staging,'report.json'),report);writeJson(path.join(staging,'calibration.json'),calibration);
    abort(signal);if(fs.existsSync(outDir))throw Error('sample output appeared during execution');fs.renameSync(staging,outDir);installed=true;
    return {imagesDir:path.join(outDir,'images'),sensorDir:registration.registered?path.join(outDir,'sensor-depth'):null,rawSensorDir:path.join(outDir,'sensor-raw'),reportPath:path.join(outDir,'report.json'),registration,frames,report};
  }finally{src.close();if(!installed&&fs.existsSync(staging))fs.rmSync(staging,{recursive:true,force:true})}
}

if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const [file,outDir,count]=process.argv.slice(2);
  try{const result=await sampleRigBag({file,outDir,maxFrames:count==null?8:Number(count),onProgress:p=>process.stderr.write(JSON.stringify(p)+'\n')});const{report,frames,...brief}=result;console.log(JSON.stringify({...brief,counts:report.counts,source:report.source},null,2));}
  catch(error){console.error('rig_bag_sample:',error.message);process.exitCode=2;}
}
