// A predicted-depth study is an artifact, not proof of metric reconstruction.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import {spawn} from 'node:child_process';
import {inflateSync} from 'node:zlib';
import {APP,openRecording} from './weave.mjs';
import {decodeArachnidPayload} from './reader/scan-viewer.js';
import {decodeCaptureImage} from './capture-image-decode.mjs';
import {topicRole} from './reconstruction.mjs';
import {normalizeCoverage,coverageSelector,nearestSortedIndex} from './depth-coverage.mjs';

const ROOT=path.dirname(fileURLToPath(import.meta.url));
const {indexBag}=await import(pathToFileURL(path.join(APP,'lib/rosbag.mjs')));
const {unfilter}=await import(pathToFileURL(path.join(APP,'lib/png-gray.mjs')));
export const DEPTH_MODELS=[{id:'da3-small',name:'Depth Anything 3 · Small',representation:'relative-depth',metric:false},
  {id:'da3-base',name:'Depth Anything 3 · Base',representation:'relative-depth',metric:false}];
// Reviewed producer/checkpoint identity, not an arbitrary name supplied by a tool.
export const DEPTH_MODEL_PROFILES=Object.freeze({'da3-small':Object.freeze({
  producer:'depth-anything-3',modelRepository:'depth-anything/DA3-SMALL',
  modelRevision:'e08cab65ca0ec38e7826075418411ab90cab4da3',
  codeRepository:'https://github.com/ByteDance-Seed/Depth-Anything-3',
  codeRevision:'3d835ec1a5802d64a8b8b15f817a1ab54809bfe4',
  checkpointSha256:'364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf'
}),'da3-base':Object.freeze({
  producer:'depth-anything-3',modelRepository:'depth-anything/DA3-BASE',
  modelRevision:'f4a6c9b3c95e41c82048423d3493a81ec3fa810e',
  codeRepository:'https://github.com/ByteDance-Seed/Depth-Anything-3',
  codeRevision:'3d835ec1a5802d64a8b8b15f817a1ab54809bfe4',
  // Hub LFS sha256 of model.safetensors at this revision (the same lookup reproduces da3-small's pinned hash).
  checkpointSha256:'e01067dc1659613083d9145a9a2547ccdbe6ccbbf83c4fe7b3e8a4e2bdae78b5'
})});
const readJSON=file=>JSON.parse(fs.readFileSync(file,'utf8'));
const writeJSON=(file,value)=>fs.writeFileSync(file,JSON.stringify(value,null,2));

export function boundedFrameCount(value=8){
  const n=Number(value);
  if(!Number.isInteger(n)||n<1||n>32)throw Error('Choose 1–32 frames for a depth study');
  return n;
}
export function evenlySpacedFrames(count,limit){
  if(!Number.isInteger(count)||count<1)throw Error('No image messages in this topic');
  const n=Math.min(count,boundedFrameCount(limit));
  return new Set(Array.from({length:n},(_,i)=>n===1?0:Math.round(i*(count-1)/(n-1))));
}
export function mcapFrameClock(message){
  const exact=value=>{if(typeof value!=='bigint'||value<0n||value>0xffffffffffffffffn)throw Error('MCAP clock must be an exact unsigned u64');return String(value)};
  const logTime=exact(message.logTime),publishTime=exact(message.publishTime);
  return {timestamp_ns:logTime,log_time_ns:logTime,publish_time_ns:publishTime,
    timestampSource:'mcap.logTime',clockDomain:'unknown-recorder',isUtc:false};
}
export function packedImage(d){
  if(!Number.isInteger(d?.width)||!Number.isInteger(d?.height)||d.width<1||d.height<1||d.width*d.height>32e6)throw Error('Invalid image dimensions');
  const data=typeof d.data==='string'?Buffer.from(d.data,'base64'):Buffer.from(d.data||[]);
  if(/^(jpeg|jpg|png)$/i.test(d.encoding||'')){if(!data.length)throw Error('Empty compressed image');return {data,args:['-f','image2pipe','-i','pipe:0']}}
  const format={bgr8:['bgr24',3],rgb8:['rgb24',3],bgra8:['bgra',4],rgba8:['rgba',4],mono8:['gray',1]}[d.encoding];
  if(!format)throw Error('Unsupported color encoding: '+d.encoding);
  const row=d.width*format[1],step=d.step??row;
  if(!Number.isInteger(step)||step<row||data.length<step*(d.height-1)+row)throw Error('Truncated image or invalid row stride');
  const packed=step===row?data.subarray(0,row*d.height):Buffer.concat(Array.from({length:d.height},(_,y)=>data.subarray(y*step,y*step+row)));
  return {data:packed,args:['-f','rawvideo','-pixel_format',format[0],'-video_size',`${d.width}x${d.height}`,'-i','pipe:0']};
}
export async function runDepthCommand(bin,args,{cwd,signal,onProgress=()=>{},input,timeoutMs=30*60*1000}={}){
  signal?.throwIfAborted();
  return new Promise((resolve,reject)=>{
    const child=spawn(bin,args,{cwd,stdio:['pipe','pipe','pipe'],detached:process.platform!=='win32',env:{...process.env,PYTHONUNBUFFERED:'1',OMP_NUM_THREADS:'2',OPENBLAS_NUM_THREADS:'2'}});
    let tail='',pending='',expired=false,stopping=false,settled=false,closed=false,code,toolError;
    let groupCleaned=false,cleanupError,escalation,groupPoll,cleanupDeadline;
    const hasPid=()=>Number.isInteger(child.pid)&&child.pid>0;
    const groupAlive=()=>{
      if(!hasPid())return false;
      if(process.platform==='win32')return child.exitCode===null&&child.signalCode===null;
      try{process.kill(-child.pid,0);return true}catch(e){return e.code!=='ESRCH'}
    };
    const kill=signal=>{
      if(!hasPid())return;
      if(process.platform==='win32'){child.kill(signal);return}
      // The group remains addressable after its leader exits. Never replace a
      // group kill with a leader-only kill just because its stdio has closed.
      try{process.kill(-child.pid,signal)}catch(e){if(e.code!=='ESRCH')cleanupError=e}
    };
    const cleanup=()=>{clearTimeout(timer);clearTimeout(escalation);clearInterval(groupPoll);clearTimeout(cleanupDeadline);signal?.removeEventListener('abort',stop)};
    const finish=()=>{
      if(settled||(stopping?!groupCleaned:!closed))return;
      settled=true;cleanup();
      if(stopping){child.stdin.destroy();child.stdout.destroy();child.stderr.destroy()}
      const reason=signal?.aborted?'Depth study cancelled':expired?'Depth study timed out':null;
      if(cleanupError)return reject(Error(`${reason||'Depth tool stopped'}; process-group cleanup failed: ${cleanupError.message}`));
      if(reason)return reject(Error(reason));
      if(toolError)return reject(toolError);
      if(code!==0)return reject(Error(`Depth tool exited ${code}: ${tail.slice(-2000)}`));
      resolve({code,tail});
    };
    const checkGroup=()=>{
      if(!stopping||settled||groupAlive())return;
      groupCleaned=true;cleanupError=null;finish();
    };
    const stop=()=>{
      if(stopping||settled)return;
      stopping=true;clearTimeout(timer);kill('SIGTERM');
      // Keep these timers referenced: close can precede descendant exit, and
      // shutdown awaits this promise. SIGKILL of this Node process itself is
      // untrappable; only its cooperative abort/shutdown path can enforce this.
      escalation=setTimeout(()=>{
        kill('SIGKILL');checkGroup();
        if(settled)return;
        // Allow bounded time for the OS to reap killed group members. An
        // unconfirmed cleanup is an error, never a successful shutdown claim.
        cleanupDeadline=setTimeout(()=>{
          checkGroup();if(settled)return;
          cleanupError||=Error('process group still present 1s after SIGKILL');groupCleaned=true;finish();
        },1000);
      },2000);
      groupPoll=setInterval(checkGroup,25);checkGroup();
    };
    const timer=setTimeout(()=>{expired=true;stop()},timeoutMs);
    signal?.addEventListener('abort',stop,{once:true});
    const parse=line=>{try{const p=JSON.parse(line);if(p&&typeof p==='object')onProgress(p)}catch{}};
    child.stdout.on('data',b=>{tail=(tail+b).slice(-12000);pending+=b;const lines=pending.split('\n');pending=lines.pop();for(const line of lines)parse(line);if(pending.length>65536)pending=pending.slice(-65536)});
    child.stderr.on('data',b=>{tail=(tail+b).slice(-12000)});
    child.on('error',e=>{toolError=e;if(hasPid())stop();else{closed=true;finish()}});
    child.on('close',exitCode=>{closed=true;code=exitCode;if(pending)parse(pending);if(stopping)checkGroup();else finish()});
    child.stdin.on('error',()=>{});child.stdin.end(input);
  });
}

export async function inspectBagCapture(file){
  const index=await indexBag(file);
  return {schema:'arachnid.reconstruction-audit/v1',format:'rosbag1',bytes:index.fileSize,
    topics:index.topics.map(t=>({topic:t.topic,schema:t.type,count:t.count,role:t.kind==='camera'||(t.count===1&&/\/tf\/\d+$/.test(t.topic))?'calibration':['color','thermal','depth','pose'].includes(t.kind)?t.kind:'other'})),recoveries:[],
    depth:{status:'needs-registration-audit',reason:'Raw RealSense depth must be projected into the color camera using this bag’s calibration before comparison.'},
    thermal:{status:'needs-calibration',reason:'A thermal sidecar and the rig’s boresight calibration are needed for thermal appearance.'}};
}

const toBuffer=data=>typeof data==='string'?Buffer.from(data,'base64'):Buffer.isBuffer(data)?data:ArrayBuffer.isView(data)?Buffer.from(data.buffer,data.byteOffset,data.byteLength):Buffer.from(data||[]);
// A shared MCAP capture clock the depth comparator will accept. MCAP logTime is exact
// unsigned u64 ns; an epoch-scale value is a wall-clock (Global Time) domain, a hardware
// counter is not verifiable as a common Global/System clock, so identity depth is refused.
function mcapCaptureClock(logNs){
  if(typeof logNs!=='bigint')return null;
  const sec=Number(logNs/1000000000n);
  return sec>=946684800&&sec<=4102444800?'Global Time':null;
}

// Extended: also read the recording's registered sensor DEPTH topic and emit per-frame
// registered sensor depth. For the canonical iPad mcap `/d455/color` and `/d455/depth` are
// the SAME grid (colour resampled onto the depth grid at record time — identity registration),
// so sensorDepth = rawDepthMono16 * depth_scale_m directly, with NO reprojection. Depth is
// paired to each sampled colour frame by exact MCAP logTime. The report converges on
// `arachnid.rig-depth-sample/v1` and the per-frame shape sampleRigBag emits, so
// compare_depth.validate_pair / depth_ground are satisfied unchanged.
export async function sampleMcapColor({file,topic,depthTopic,outDir,maxFrames=8,coverage=null,maxDeltaMs=30,signal,onProgress=()=>{}}){
  const cover=normalizeCoverage(coverage,{legacyMaxFrames:maxFrames});
  if(!Number.isFinite(maxDeltaMs)||maxDeltaMs<0||maxDeltaMs>1000)throw Error('maxDeltaMs must be in 0..1000');
  const source=await openRecording(file),frames=[],warnings=[];let camera=null;
  const imagesDir=path.join(outDir,'images'),sensorOutDir=path.join(outDir,'sensor-depth');fs.mkdirSync(imagesDir,{recursive:true});
  try{
    const channels=[...source.reader.channelsById.values()];
    const schemaName=c=>source.reader.schemasById.get(c?.schemaId)?.name;
    const ch=channels.find(c=>c.topic===topic);
    if(!ch||topicRole({topic:ch.topic,schema:schemaName(ch)})!=='color')throw Error('Select a color image topic');
    // Resolve the paired sensor-depth channel: explicit depthTopic, the sole depth topic, or the
    // colour topic's sibling (…/color → …/depth). Absent depth ⇒ honest RGB-only (no registration).
    const depthChannels=channels.filter(c=>c!==ch&&topicRole({topic:c.topic,schema:schemaName(c)})==='depth');
    let depthChannel=null;
    if(depthTopic){depthChannel=depthChannels.find(c=>c.topic===depthTopic);if(!depthChannel)throw Error('Depth topic not found or not a depth image: '+depthTopic);}
    else if(depthChannels.length===1)depthChannel=depthChannels[0];
    else if(depthChannels.length>1){const sib=topic.replace(/color|rgb/i,m=>/rgb/i.test(m)?'depth':'depth');depthChannel=depthChannels.find(c=>c.topic===sib)||null;}
    const count=Number(source.reader.statistics?.channelMessageCounts.get(ch.id)||0n);if(!count)throw Error('No image messages in this topic');const select=coverageSelector(cover,{count});
    // camera_info sibling: `…/image`→`…/camera_info`, otherwise `<topic>/camera_info`. Never fall
    // back to the colour topic itself (that would decode a colour frame in place of intrinsics).
    const infoTopic=/\/image$/.test(topic)?topic.replace(/\/image$/,'/camera_info'):topic+'/camera_info';
    const info=channels.find(c=>c.topic===infoTopic&&topicRole({topic:c.topic,schema:schemaName(c)})==='calibration');
    if(info)for await(const m of source.reader.readMessages({topics:[info.topic]})){camera=decodeArachnidPayload(schemaName(info),info.messageEncoding,m.data);break}
    // Pass 1: record every colour clock (for whole-stream sync counting) and decode the sampled
    // colour frames → PNG + exact clock + source hash.
    let ordinal=0,firstLog=null;const allColorLogs=[];
    for await(const m of source.reader.readMessages({topics:[topic]})){
      signal?.throwIfAborted();allColorLogs.push(m.logTime);firstLog??=m.logTime;
      if(!select(ordinal++,Number(m.logTime-firstLog)/1e9))continue;
      const decoded=decodeCaptureImage(source.reader.schemasById.get(ch.schemaId),ch.messageEncoding,m.data),packed=packedImage(decoded),clock=mcapFrameClock(m);
      const name=String(frames.length+1).padStart(4,'0')+'.png';
      onProgress({stage:`Decoding color ${frames.length+1}${select.expected?'/'+select.expected:''}`,completed:frames.length,total:select.expected??undefined});
      await runDepthCommand(process.env.FFMPEG_BIN||'/opt/homebrew/bin/ffmpeg',['-v','error',...packed.args,'-frames:v','1','-threads','2',path.join(imagesDir,name)],{cwd:outDir,signal,input:packed.data,timeoutMs:60000});
      const hash=createHash('sha256').update(fs.readFileSync(path.join(imagesDir,name))).digest('hex');
      frames.push({name,image:'images/'+name,sourceOrdinal:ordinal-1,...clock,sequence:m.sequence,width:decoded.width,height:decoded.height,sha256:hash,sourceSha256:hash,
        color:{topic,timestampNs:clock.timestamp_ns,sequence:m.sequence,width:decoded.width,height:decoded.height,frameId:decoded.frame_id??null},depth:null,depthRegistered:false});
    }
    if(select.expected!=null&&frames.length!==select.expected)throw Error('Indexed frame count differs from decoded images');
    if(!frames.length)throw Error('No colour frame falls inside the requested coverage window');
    // Depth registration (identity): pair each sampled colour frame with the nearest sensor-depth
    // frame within the tolerance, decode only those, and write float32 metres onto the colour grid.
    let registration={registered:false,clockDomain:null,maxDeltaMs,reason:depthChannel?'Depth pairing produced no registered frames':'No sensor-depth topic is paired with this colour stream'};
    let depthCount=0,synchronizedColor=0;
    if(depthChannel){
      const depthTimes=[];
      for await(const m of source.reader.readMessages({topics:[depthChannel.topic]})){signal?.throwIfAborted();depthTimes.push({logTime:m.logTime,seq:m.sequence})}
      depthCount=depthTimes.length;depthTimes.sort((a,b)=>a.logTime<b.logTime?-1:a.logTime>b.logTime?1:0);
      const tolNs=BigInt(Math.round(maxDeltaMs*1e6));
      // Binary search over the sorted depth clocks (was O(colour × depth)).
      const pairOf=colorLog=>{const i=nearestSortedIndex(depthTimes,colorLog,d=>d.logTime);if(i<0)return null;const d=depthTimes[i],delta=d.logTime-colorLog,ad=delta<0n?-delta:delta;return ad<=tolNs?{d,delta,ad}:null};
      const pairs=frames.map(f=>({f,match:pairOf(BigInt(f.color.timestampNs))}));
      // synchronizedColor counts the WHOLE colour stream with a sensor pair within tolerance
      // (matches sampleRigBag's "K/M frames paired" semantics), not just the sampled frames.
      synchronizedColor=allColorLogs.reduce((n,ct)=>n+(pairOf(ct)?1:0),0);
      const clockDomain=mcapCaptureClock(frames.length?BigInt(frames[0].color.timestampNs):undefined);
      if(!clockDomain){registration={registered:false,clockDomain:null,maxDeltaMs,reason:'MCAP logTime is not an epoch wall-clock; a Global/System common capture clock cannot be verified'};}
      else{
        // Stream each paired sensor-depth frame to disk as soon as it is decoded: only one decoded
        // frame (~3.7 MB at 1280x720 float32) is alive at a time, so dense runs of 600+ frames fit.
        const wanted=new Map();for(const p of pairs)if(p.match){const key=String(p.match.d.logTime),list=wanted.get(key)||[];list.push(p);wanted.set(key,list)}
        if(wanted.size){fs.mkdirSync(sensorOutDir,{recursive:true});
          const done=new Set();
          for await(const m of source.reader.readMessages({topics:[depthChannel.topic]})){
            signal?.throwIfAborted();const key=String(m.logTime);if(!wanted.has(key)||done.has(key))continue;done.add(key);
            const decoded=decodeSensorDepth(decodeCaptureImage(source.reader.schemasById.get(depthChannel.schemaId),depthChannel.messageEncoding,m.data));
            for(const p of wanted.get(key))writeSensorDepthFrame(p,decoded,{outDir,depthTopic:depthChannel.topic,warnings});
            if(done.size%25===0)onProgress({stage:`Writing sensor depth ${done.size}/${wanted.size}`});
          }
        }
        let registered=0;
        for(const p of pairs){
          if(!p.match){warnings.push(`${p.f.name}: no sensor depth within ${maxDeltaMs} ms`);continue}
          if(!p.f.depth)p.f.depth={topic:depthChannel.topic,timestampNs:String(p.match.d.logTime),deltaNs:String(p.match.delta),deltaMs:Number(p.match.delta)/1e6,width:null,height:null,sequence:p.match.d.seq};
          if(p.f.depthRegistered)registered++;
        }
        registration=registered?{registered:true,clockDomain,maxDeltaMs,
          method:'identity: sensor depth shares the colour grid and MCAP capture clock (colour resampled onto the depth grid at record time); sensorDepth = raw mono16 * depth_scale_m; no reprojection',
          depthDefinition:'color camera axial Z in metres',metricSource:'recorded sensor depth_scale_m (D455/LiDAR)',
          accuracyClaim:'Identity registration on a shared grid establishes correspondence; sensor noise remains. This is not ground truth.'}
          :{registered:false,clockDomain,maxDeltaMs,reason:synchronizedColor?'Paired sensor frames failed identity checks (grid/scale/encoding)':`No colour frame has sensor depth within ${maxDeltaMs} ms`};
      }
    }
    const report={schema:'arachnid.rig-depth-sample/v1',createdAt:new Date().toISOString(),source:{file,bytes:fs.statSync(file).size},
      topic,depthTopic:depthChannel?.topic??null,camera,
      counts:{color:count,depth:depthCount,synchronizedColor,sampled:frames.length,registered:frames.filter(f=>f.depthRegistered).length},
      coverage:cover,sampling:(cover.mode==='dense'?`every ${cover.stride} colour frame(s)${cover.startSec!=null||cover.endSec!=null?` in ${cover.startSec??0}–${cover.endSec??'end'} s`:''}, capped at ${cover.cap}`:'evenly spaced across colour frames')+'; each sampled colour frame is paired to the nearest sensor-depth frame by exact MCAP logTime within the configured tolerance (identity grid), else RGB-only',
      clocks:{timestampSource:'mcap.logTime',domain:registration.clockDomain,isUtc:registration.clockDomain==='Global Time',
        reason:'Exact MCAP logTime/publishTime are retained as decimal strings; colour and sensor depth are paired on this shared capture clock.'},
      registration,frames,warnings,
      quality:{scope:'identity sensor depth projection onto the shared colour grid; no Depth Anything inference or reconstruction accuracy claim',
        registeredValues:'float32 little endian colour-camera axial Z metres; zero invalid',holeFilling:false}};
    writeJSON(path.join(outDir,'inputs.json'),report);
    return {imagesDir,sensorDir:registration.registered?sensorOutDir:null,reportPath:path.join(outDir,'inputs.json'),registration,frames,report};
  }finally{await source.close()}
}
// Write one paired, decoded sensor-depth frame (float32 metres on the colour grid) and fill in the
// frame's registration fields. Called while streaming, so the decoded frame is released right after.
export function writeSensorDepthFrame({f,match},decoded,{outDir,depthTopic,warnings}){
  f.depth={topic:depthTopic,timestampNs:String(match.d.logTime),deltaNs:String(match.delta),deltaMs:Number(match.delta)/1e6,width:decoded?.width??null,height:decoded?.height??null,sequence:match.d.seq};
  if(!decoded||decoded.error){warnings.push(`${f.name}: ${decoded?.error||'sensor depth decode failed'}`);return false}
  if(decoded.width!==f.width||decoded.height!==f.height){warnings.push(`${f.name}: depth grid ${decoded.width}x${decoded.height} != colour ${f.width}x${f.height}; identity registration needs a shared grid`);return false}
  const stem=path.basename(f.name,'.png'),rel='sensor-depth/'+stem+'.f32',values=decoded.values;
  let binary;if(os.endianness()==='LE')binary=Buffer.from(values.buffer,values.byteOffset,values.byteLength);else{binary=Buffer.alloc(values.length*4);for(let p=0;p<values.length;p++)binary.writeFloatLE(values[p],p*4)}
  fs.writeFileSync(path.join(outDir,rel),binary);
  f.sensorDepth=rel;f.sensorShape=[decoded.height,decoded.width];f.depthRegistered=true;f.rawValid=decoded.valid;f.rawSaturated=decoded.saturated;
  f.sensorStats={pixels:values.length,valid:decoded.valid,invalid:values.length-decoded.valid,validFraction:decoded.valid/values.length,minM:decoded.valid?decoded.min:null,maxM:decoded.valid?decoded.max:null,metresPerUnit:decoded.scale};
  return true;
}
// Decode an arachnid sensor-depth payload (mono16, metres-per-unit) into float32 colour-camera Z
// metres on its own grid. Zero stays invalid; 65535 is the reserved saturation code. No hole fill.
function decodeSensorDepth(d){
  try{
    const w=d?.width,h=d?.height,scale=d?.depth_scale_m,step=Number.isInteger(d?.step)&&d.step>=w*2?d.step:w*2;
    if(!Number.isInteger(w)||!Number.isInteger(h)||w<=0||h<=0||w*h>32e6)return {error:'invalid sensor depth dimensions'};
    if(!['mono16','16UC1'].includes(d.encoding))return {width:w,height:h,error:`unsupported sensor depth encoding ${d.encoding}`};
    if(!(Number.isFinite(scale)&&scale>0))return {width:w,height:h,error:'sensor depth_scale_m is missing or non-positive'};
    const bytes=toBuffer(d.data),be=!!(d.is_bigendian||d.isBigEndian);
    if(bytes.length<step*(h-1)+w*2)return {width:w,height:h,error:'truncated sensor depth image'};
    const values=new Float32Array(w*h);let valid=0,saturated=0,min=Infinity,max=0;
    for(let y=0;y<h;y++)for(let x=0;x<w;x++){
      const q=be?bytes.readUInt16BE(y*step+x*2):bytes.readUInt16LE(y*step+x*2);
      if(!q)continue;if(q===65535){saturated++;continue}
      const z=q*scale;values[y*w+x]=z;valid++;if(z<min)min=z;if(z>max)max=z;
    }
    return {width:w,height:h,scale,values,valid,saturated,min,max};
  }catch(error){return {error:error.message}}
}

export function safeStudyArtifact(root,relative){
  if(typeof relative!=='string'||path.isAbsolute(relative)||relative.includes('\\'))throw Error('Invalid artifact path');
  const file=path.resolve(root,relative),realRoot=fs.realpathSync(root);
  if(!file.startsWith(path.resolve(root)+path.sep)||!fs.realpathSync(file).startsWith(realRoot+path.sep)||!fs.statSync(file).isFile())throw Error('Artifact escapes the study');
  return file;
}

const PNG_MAGIC=Buffer.from('89504e470d0a1a0a','hex'),MAX_IMAGE_PIXELS=32e6;
const crcTable=Uint32Array.from({length:256},(_,n)=>{for(let i=0;i<8;i++)n=n&1?0xedb88320^(n>>>1):n>>>1;return n>>>0});
function crc32(bytes){let c=0xffffffff;for(const n of bytes)c=crcTable[(c^n)&255]^(c>>>8);return(c^0xffffffff)>>>0}
function imageDimensions(width,height){
  if(!Number.isInteger(width)||!Number.isInteger(height)||width<1||height<1||width*height>MAX_IMAGE_PIXELS)throw Error('Image dimensions exceed the supported 32M-pixel decode limit');
  return {width,height};
}

// Validate PNG framing/CRC, bounded inflate, and every scanline before its pixels
// enter a completion decision. The old grayscale helper did not check CRC/IEND.
export function readValidatedPng(bytes){
  if(bytes.length<8||!bytes.subarray(0,8).equals(PNG_MAGIC))throw Error('Invalid PNG signature');
  let off=8,header=null,ended=false,idatEnded=false;const idat=[];
  while(off<bytes.length){
    if(off+12>bytes.length)throw Error('Truncated PNG chunk');
    const length=bytes.readUInt32BE(off),type=bytes.toString('ascii',off+4,off+8),start=off+8,end=start+length;
    if(end+4>bytes.length)throw Error('Truncated PNG chunk data');
    if(crc32(bytes.subarray(off+4,end))!==bytes.readUInt32BE(end))throw Error('PNG CRC mismatch');
    if(!header&&type!=='IHDR')throw Error('PNG must start with IHDR');
    if(type==='IHDR'){
      if(header||length!==13)throw Error('Invalid or repeated PNG IHDR');
      const bitDepth=bytes[start+8],colorType=bytes[start+9],channels={0:1,2:3,3:1,4:2,6:4}[colorType];
      if(!channels||!({0:[1,2,4,8,16],2:[8,16],3:[1,2,4,8],4:[8,16],6:[8,16]}[colorType].includes(bitDepth)))throw Error('Unsupported PNG color/bit depth');
      if(bytes[start+10]!==0||bytes[start+11]!==0||bytes[start+12]!==0)throw Error('Unsupported PNG compression/filter/interlace');
      header={...imageDimensions(bytes.readUInt32BE(start),bytes.readUInt32BE(start+4)),bitDepth,colorType,channels};
    }else if(type==='IDAT'){
      if(idatEnded)throw Error('Noncontiguous PNG image data');idat.push(bytes.subarray(start,end));
    }else{
      if(idat.length)idatEnded=true;
      if(type==='IEND'){if(length||!idat.length||end+4!==bytes.length)throw Error('Invalid PNG end/data');ended=true;break}
      if(type==='PLTE'&&(length<3||length%3||length>768))throw Error('Invalid PNG palette');
    }
    off=end+4;
  }
  if(!ended||!header||!idat.length)throw Error('PNG is missing complete image data or IEND');
  const stride=Math.ceil(header.width*header.channels*header.bitDepth/8),expected=header.height*(1+stride);
  const data=inflateSync(Buffer.concat(idat),{maxOutputLength:expected});
  if(data.length!==expected)throw Error('PNG scanline length mismatch');
  for(let y=0;y<header.height;y++)if(data[y*(stride+1)]>4)throw Error('Invalid PNG scanline filter');
  return {...header,data};
}

export function readImageDimensions(bytes){
  if(bytes.subarray(0,8).equals(PNG_MAGIC)){const p=readValidatedPng(bytes);return {width:p.width,height:p.height,format:'png'}}
  if(bytes.length<4||bytes[0]!==0xff||bytes[1]!==0xd8||bytes.at(-2)!==0xff||bytes.at(-1)!==0xd9)throw Error('Invalid/truncated JPEG or PNG image');
  let off=2,dimensions=null;
  const sof=new Set([0xc0,0xc1,0xc2,0xc3,0xc5,0xc6,0xc7,0xc9,0xca,0xcb,0xcd,0xce,0xcf]);
  while(off<bytes.length-2){
    if(bytes[off++]!==0xff)throw Error('Invalid JPEG marker');while(bytes[off]===0xff)off++;
    const marker=bytes[off++];if(marker===0xd9)break;
    if(marker===0x01||(marker>=0xd0&&marker<=0xd7))continue;
    if(off+2>bytes.length)throw Error('Truncated JPEG marker length');
    const length=bytes.readUInt16BE(off);if(length<2||off+length>bytes.length)throw Error('Truncated JPEG segment');
    if(sof.has(marker)){
      if(length<8||dimensions)throw Error('Invalid JPEG frame header');
      dimensions=imageDimensions(bytes.readUInt16BE(off+5),bytes.readUInt16BE(off+3));
    }
    if(marker===0xda){if(!dimensions||off+length>=bytes.length-2)throw Error('JPEG has no frame or scan data');return {...dimensions,format:'jpeg'}}
    off+=length;
  }
  throw Error('JPEG has no complete frame and scan');
}

export function readDepthNpy(bytes){
  if(bytes.length<10||!bytes.subarray(0,6).equals(Buffer.from('934e554d5059','hex')))throw Error('Invalid NPY signature');
  const version=bytes[6],minor=bytes[7],offset=version===1?10:12;
  if(![1,2,3].includes(version)||minor!==0||bytes.length<offset)throw Error('Unsupported NPY version');
  const length=version===1?bytes.readUInt16LE(8):bytes.readUInt32LE(8),body=offset+length;
  if(!length||length>65536||body>bytes.length)throw Error('Truncated or excessive NPY header');
  const header=bytes.toString(version===3?'utf8':'latin1',offset,body);
  // NumPy's canonical three-field header. No eval/pickle/object arrays allowed.
  const parsed=/^\{\s*['"]descr['"]\s*:\s*['"]([<>=]f[48])['"]\s*,\s*['"]fortran_order['"]\s*:\s*(False|True)\s*,\s*['"]shape['"]\s*:\s*\(\s*(\d+)\s*,\s*(\d+)\s*,?\s*\)\s*,?\s*\}\s*\n$/.exec(header);
  if(!parsed||parsed[2]!=='False')throw Error('NPY must be a C-order HxW float32/float64 array');
  const dtype=parsed[1],height=Number(parsed[3]),width=Number(parsed[4]);imageDimensions(width,height);
  const size=Number(dtype.at(-1)),little=dtype[0]==='<'||(dtype[0]==='='&&os.endianness()==='LE');
  if(body+width*height*size!==bytes.length)throw Error('NPY data length/shape mismatch');
  const values=new Float64Array(width*height);
  for(let i=0;i<values.length;i++)values[i]=size===4?(little?bytes.readFloatLE(body+i*4):bytes.readFloatBE(body+i*4)):(little?bytes.readDoubleLE(body+i*8):bytes.readDoubleBE(body+i*8));
  return {width,height,values,epsilon:size===4?2**-23:Number.EPSILON};
}

export function validateDepthPrediction(predictionDir,imagesDir,report=readJSON(safeStudyArtifact(predictionDir,'report.json')),{expectedModel}={}){
  if(report.representation!=='depth'||report.units!=='relative'||report.isMetric!==false||report.lichtfeldDepthMode!=='ssi-depth')throw Error('Unexpected depth representation or metric claim');
  const profile=Object.hasOwn(DEPTH_MODEL_PROFILES,report.model??'')?DEPTH_MODEL_PROFILES[report.model]:null;
  if(report.schema!=='arachnid.depth-producer/v1'||!profile||(expectedModel&&report.model!==expectedModel)||Object.entries(profile).some(([k,v])=>report[k]!==v))throw Error('Unknown or mismatched pinned depth model/code/checkpoint provenance');
  if(!Array.isArray(report.frames)||!report.frames.length)throw Error('Depth model produced no per-frame report');
  const expected=fs.readdirSync(imagesDir).filter(n=>/\.(jpg|jpeg|png)$/i.test(n)).sort(),names=report.frames.map(f=>f.name).sort();
  if(JSON.stringify(names)!==JSON.stringify(expected))throw Error('Depth outputs do not match the sampled color frames');
  for(const frame of report.frames){
    if(!(Number.isInteger(frame.width)&&frame.width>0&&Number.isInteger(frame.height)&&frame.height>0&&Number.isFinite(frame.validFraction)&&frame.validFraction>0&&frame.validFraction<=1))throw Error('Depth frame has invalid dimensions or no valid predictions');
    const source=safeStudyArtifact(imagesDir,frame.name),sourceBytes=fs.readFileSync(source),hash=createHash('sha256').update(sourceBytes).digest('hex');
    if(hash!==frame.sourceSha256)throw Error('Depth report belongs to different input bytes');
    const sourceSize=readImageDimensions(sourceBytes),preview=readImageDimensions(fs.readFileSync(safeStudyArtifact(predictionDir,frame.previewPath)));
    const png=readValidatedPng(fs.readFileSync(safeStudyArtifact(predictionDir,frame.depthPath))),raw=readDepthNpy(fs.readFileSync(safeStudyArtifact(predictionDir,frame.rawDepthPath)));
    if(png.bitDepth!==16||png.colorType!==0)throw Error('Depth PNG must be uint16 grayscale');
    if([sourceSize,preview,png,raw].some(p=>p.width!==frame.width||p.height!==frame.height))throw Error('Source, preview, depth PNG, NPY and report dimensions must match');
    const e=frame.encoding;
    if(!e||e.type!=='uint16-affine-relative-depth'||e.units!=='relative'||e.invalid!==0||e.reserved!==65535||e.validCodeMin!==1||e.validCodeMax!==65534||!Number.isFinite(e.scale)||e.scale<=0||!Number.isFinite(e.offset)||!(e.scale+e.offset>0)||!Number.isFinite(65534*e.scale+e.offset))throw Error('Depth encoding must be a positive invertible relative affine with zero invalid');
    const pixels=unfilter(png);let valid=0,min=Infinity,max=-Infinity,minCode=65535,maxCode=0;
    for(let i=0;i<raw.values.length;i++){
      const value=raw.values[i],q=pixels.readUInt16BE(i*2);
      if(!Number.isFinite(value)||value<0)throw Error('Raw NPY contains nonfinite or negative depth');
      if(q===65535)throw Error('Depth PNG uses the reserved saturation code');
      if((q===0)!==(value===0))throw Error('Depth PNG and NPY invalid masks differ');
      if(!q)continue;
      const decoded=q*e.scale+e.offset,tolerance=e.scale/2+4*raw.epsilon*Math.max(Math.abs(value),Math.abs(decoded));
      if(!(decoded>0)||Math.abs(value-decoded)>tolerance)throw Error('Depth PNG decoding affine disagrees with raw NPY');
      valid++;min=Math.min(min,value);max=Math.max(max,value);minCode=Math.min(minCode,q);maxCode=Math.max(maxCode,q);
    }
    if(!valid||!(max>min)||!(maxCode>minCode))throw Error('Depth prior is empty or constant');
    if(Math.abs(valid/(frame.width*frame.height)-frame.validFraction)>1e-6)throw Error('Depth pixels do not match the reported validity');
  }
  return report;
}

// History callers must re-read the current report/artifacts, not trust old flags.
// Returns the independently checked report; no reconstruction quality is inferred.
export function validateDepthStudyArtifacts(studyDir,result){
  const report=validateDepthPrediction(path.join(studyDir,'prediction'),path.join(studyDir,'inputs','images'),undefined,{expectedModel:result?.model});
  if(result?.report&&JSON.stringify(result.report)!==JSON.stringify(report))throw Error('Saved depth result differs from its current prediction report');
  return report;
}

// `coverage` (depth-coverage.mjs) is only accepted from the grounding producer (Depth Enhance);
// the plain depth-study API keeps its 1–32 sampled-frame bound (maxFrames).
export async function runDepthStudy({capture,topic,depthTopic,outDir,model='da3-small',maxFrames=8,coverage=null,maxDeltaMs=30,signal,onProgress=()=>{}}){
  if(!DEPTH_MODELS.some(m=>m.id===model))throw Error('Unsupported depth model');
  const cover=normalizeCoverage(coverage,{legacyMaxFrames:maxFrames});if(cover.mode==='sampled')maxFrames=boundedFrameCount(cover.maxFrames);
  if(!Number.isFinite(maxDeltaMs)||maxDeltaMs<0||maxDeltaMs>1000)throw Error('maxDeltaMs must be in 0..1000');
  if(fs.existsSync(outDir))throw Error('Depth study output already exists');fs.mkdirSync(outDir,{recursive:true});
  const stat=fs.statSync(capture.path),provenance={captureId:capture.id,name:capture.name,bytes:stat.size,mtimeMs:stat.mtimeMs,topic,depthTopic:depthTopic??null,model,maxFrames,maxDeltaMs,coverage:cover};
  writeJSON(path.join(outDir,'request.json'),provenance);
  writeJSON(path.join(outDir,'result.json'),{state:'processing',started:new Date().toISOString(),provenance});
  try{
    let samples;
    if(capture.kind==='bag'){
      const {sampleRigBag}=await import('./tools/rig_bag_sample.mjs');
      samples=await sampleRigBag({file:capture.path,outDir:path.join(outDir,'inputs'),maxFrames,coverage:cover,topic,depthTopic,maxDeltaMs,signal,onProgress});
    }else if(capture.kind==='mcap')samples=await sampleMcapColor({file:capture.path,topic,depthTopic,outDir:path.join(outDir,'inputs'),maxFrames,coverage:cover,maxDeltaMs,signal,onProgress});
    else throw Error('Depth studies need an MCAP or rosbag recording');
    const inputReport=readJSON(samples.reportPath);writeJSON(path.join(outDir,'inputs','inputs.json'),inputReport);
    signal?.throwIfAborted();onProgress({stage:'Depth Anything 3 · inference'});
    const predictionDir=path.join(outDir,'prediction');
    const command=await runDepthCommand(process.env.SPLAT_STUDIO_DEPTH_ANYTHING_PYTHON||path.join(os.homedir(),'.venvs','depth-anything','bin','python'),[path.join(ROOT,'tools','depth_anything_export.py'),'--images',samples.imagesDir,'--out',predictionDir,'--model',model,'--max-frames',String(cover.mode==='dense'?0:maxFrames)],{cwd:ROOT,signal,onProgress});
    fs.writeFileSync(path.join(outDir,'inference.log'),command.tail);
    const report=validateDepthPrediction(predictionDir,samples.imagesDir,undefined,{expectedModel:model});
    let comparison={state:'not-run',reason:'No registered sensor samples are available for this study.'};
    // Dense Depth Enhance coverage skips the diagnostic comparison (it is a per-frame holdout study, minutes at 600 frames).
    if(cover.mode==='dense')comparison={state:'not-run',reason:'Dense Depth Enhance coverage: the diagnostic holdout comparison runs only for sampled studies.'};
    else if(inputReport.registration?.registered&&inputReport.frames?.some(f=>f.depthRegistered)){
      onProgress({stage:'Comparing with registered sensor depth'});
      try{
        await runDepthCommand(process.env.SPLAT_STUDIO_DEPTH_ANYTHING_PYTHON||path.join(os.homedir(),'.venvs','depth-anything','bin','python'),[path.join(ROOT,'tools','compare_depth.py'),'--sample-report',path.join(outDir,'inputs','inputs.json'),'--prediction',predictionDir,'--out',path.join(outDir,'comparison')],{cwd:ROOT,signal,onProgress,timeoutMs:120000});
        comparison={state:'measured',...readJSON(path.join(outDir,'comparison','report.json'))};
      }catch(error){signal?.throwIfAborted();comparison={state:'refused',reason:error.message}}
    }
    signal?.throwIfAborted();
    // Surface real colour↔depth synchronization so a 0-pair outcome reports the true reason
    // (e.g. "colour↔depth clock skew > N ms; K/M frames paired") instead of a silent RGB-only.
    const counts=inputReport.counts||null,registration=inputReport.registration||null;
    let depthSync=null;
    if(counts&&Number.isFinite(counts.synchronizedColor)){
      depthSync={registered:!!registration?.registered,synchronizedColor:counts.synchronizedColor,color:counts.color,depth:counts.depth,registeredFrames:counts.registered,maxDeltaMs};
      const off=inputReport.clockOffset;
      if(off?.applied)depthSync.clockOffset={offsetMs:off.offsetMs,appliedToPairing:true,pairedAtZero:off.eligibleAtZero,residualMedianMs:off.medianResidualMs,note:`colour↔depth clock offset ${off.offsetMs.toFixed?off.offsetMs.toFixed(3):off.offsetMs} ms applied → ${counts.synchronizedColor}/${counts.color} frames paired (was ${off.eligibleAtZero})`};
      if(!registration?.registered)depthSync.reason=registration?.reason||(counts.depth?`colour↔depth clock skew > ${maxDeltaMs} ms and no constant offset aligns them; ${counts.synchronizedColor}/${counts.color} frames paired`:'no sensor-depth topic paired with this colour stream');
    }
    const result={state:'done',stage:'Depth prediction ready',model,provenance,report,inputs:inputReport,comparison,counts,registration,depthSync,
      training:{enabled:false,reason:'Relative depth preview. A matching depth-supervised CUDA run and geometry comparison are still required.'},finished:new Date().toISOString()};
    writeJSON(path.join(outDir,'result.json'),result);return result;
  }catch(error){writeJSON(path.join(outDir,'result.json'),{state:signal?.aborted?'cancelled':'failed',error:error.message,provenance,finished:new Date().toISOString()});throw error}
}
