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
import {topicRole} from './reconstruction.mjs';

const ROOT=path.dirname(fileURLToPath(import.meta.url));
const {indexBag}=await import(pathToFileURL(path.join(APP,'lib/rosbag.mjs')));
const {unfilter}=await import(pathToFileURL(path.join(APP,'lib/png-gray.mjs')));
export const DEPTH_MODELS=[{id:'da3-small',name:'Depth Anything 3 · Small',representation:'relative-depth',metric:false}];
// Reviewed producer/checkpoint identity, not an arbitrary name supplied by a tool.
export const DEPTH_MODEL_PROFILES=Object.freeze({'da3-small':Object.freeze({
  producer:'depth-anything-3',modelRepository:'depth-anything/DA3-SMALL',
  modelRevision:'e08cab65ca0ec38e7826075418411ab90cab4da3',
  codeRepository:'https://github.com/ByteDance-Seed/Depth-Anything-3',
  codeRevision:'3d835ec1a5802d64a8b8b15f817a1ab54809bfe4',
  checkpointSha256:'364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf'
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

export async function sampleMcapColor({file,topic,outDir,maxFrames=8,signal,onProgress=()=>{}}){
  const source=await openRecording(file),frames=[];let camera=null;
  const imagesDir=path.join(outDir,'images');fs.mkdirSync(imagesDir,{recursive:true});
  try{
    const channels=[...source.reader.channelsById.values()];
    const ch=channels.find(c=>c.topic===topic);
    if(!ch||topicRole({topic:ch.topic,schema:source.reader.schemasById.get(ch.schemaId)?.name})!=='color')throw Error('Select a color image topic');
    const count=Number(source.reader.statistics?.channelMessageCounts.get(ch.id)||0n),selected=evenlySpacedFrames(count,maxFrames);
    const info=channels.find(c=>c.topic===topic+'/camera_info'||c.topic===topic.replace(/\/image$/,'/camera_info'));
    if(info)for await(const m of source.reader.readMessages({topics:[info.topic]})){camera=decodeArachnidPayload(source.reader.schemasById.get(info.schemaId)?.name,info.messageEncoding,m.data);break}
    let ordinal=0;
    for await(const m of source.reader.readMessages({topics:[topic]})){
      signal?.throwIfAborted();if(!selected.has(ordinal++))continue;
      const decoded=decodeArachnidPayload(source.reader.schemasById.get(ch.schemaId)?.name,ch.messageEncoding,m.data),packed=packedImage(decoded);
      const name=String(frames.length+1).padStart(4,'0')+'.png';
      onProgress({stage:`Decoding color ${frames.length+1}/${selected.size}`});
      await runDepthCommand(process.env.FFMPEG_BIN||'/opt/homebrew/bin/ffmpeg',['-v','error',...packed.args,'-frames:v','1','-threads','2',path.join(imagesDir,name)],{cwd:outDir,signal,input:packed.data,timeoutMs:60000});
      const hash=createHash('sha256').update(fs.readFileSync(path.join(imagesDir,name))).digest('hex');
      frames.push({name,sourceOrdinal:ordinal-1,...mcapFrameClock(m),sequence:m.sequence,width:decoded.width,height:decoded.height,sha256:hash,sourceSha256:hash});
    }
    if(frames.length!==selected.size)throw Error('Indexed frame count differs from decoded images');
    const report={schema:'arachnid.depth-inputs/v1',source:file,topic,frames,camera,
      clocks:{timestampSource:'mcap.logTime',clockDomain:'unknown-recorder',isUtc:false,
        reason:'Exact MCAP logTime/publishTime are retained; no UTC or capture-header clock mapping has been verified.'},
      registration:{verified:false,clockDomain:'unknown-recorder',reason:'This export contains RGB. Sensor depth registration is a separate gate.'}};
    writeJSON(path.join(outDir,'inputs.json'),report);return {imagesDir,reportPath:path.join(outDir,'inputs.json'),frames};
  }finally{await source.close()}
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

export async function runDepthStudy({capture,topic,outDir,model='da3-small',maxFrames=8,signal,onProgress=()=>{}}){
  if(!DEPTH_MODELS.some(m=>m.id===model))throw Error('Unsupported depth model');boundedFrameCount(maxFrames);
  if(fs.existsSync(outDir))throw Error('Depth study output already exists');fs.mkdirSync(outDir,{recursive:true});
  const stat=fs.statSync(capture.path),provenance={captureId:capture.id,name:capture.name,bytes:stat.size,mtimeMs:stat.mtimeMs,topic,model,maxFrames};
  writeJSON(path.join(outDir,'request.json'),provenance);
  writeJSON(path.join(outDir,'result.json'),{state:'processing',started:new Date().toISOString(),provenance});
  try{
    let samples;
    if(capture.kind==='bag'){
      const {sampleRigBag}=await import('./tools/rig_bag_sample.mjs');
      samples=await sampleRigBag({file:capture.path,outDir:path.join(outDir,'inputs'),maxFrames,topic,signal,onProgress});
    }else if(capture.kind==='mcap')samples=await sampleMcapColor({file:capture.path,topic,outDir:path.join(outDir,'inputs'),maxFrames,signal,onProgress});
    else throw Error('Depth studies need an MCAP or rosbag recording');
    const inputReport=readJSON(samples.reportPath);writeJSON(path.join(outDir,'inputs','inputs.json'),inputReport);
    signal?.throwIfAborted();onProgress({stage:'Depth Anything 3 · inference'});
    const predictionDir=path.join(outDir,'prediction');
    const command=await runDepthCommand(process.env.SPLAT_STUDIO_DEPTH_ANYTHING_PYTHON||path.join(os.homedir(),'.venvs','depth-anything','bin','python'),[path.join(ROOT,'tools','depth_anything_export.py'),'--images',samples.imagesDir,'--out',predictionDir,'--model',model,'--max-frames',String(maxFrames)],{cwd:ROOT,signal,onProgress});
    fs.writeFileSync(path.join(outDir,'inference.log'),command.tail);
    const report=validateDepthPrediction(predictionDir,samples.imagesDir,undefined,{expectedModel:model});
    let comparison={state:'not-run',reason:'No registered sensor samples are available for this study.'};
    if(inputReport.registration?.registered&&inputReport.frames?.some(f=>f.depthRegistered)){
      onProgress({stage:'Comparing with registered sensor depth'});
      try{
        await runDepthCommand(process.env.SPLAT_STUDIO_DEPTH_ANYTHING_PYTHON||path.join(os.homedir(),'.venvs','depth-anything','bin','python'),[path.join(ROOT,'tools','compare_depth.py'),'--sample-report',path.join(outDir,'inputs','inputs.json'),'--prediction',predictionDir,'--out',path.join(outDir,'comparison')],{cwd:ROOT,signal,onProgress,timeoutMs:120000});
        comparison={state:'measured',...readJSON(path.join(outDir,'comparison','report.json'))};
      }catch(error){signal?.throwIfAborted();comparison={state:'refused',reason:error.message}}
    }
    signal?.throwIfAborted();
    const result={state:'done',stage:'Depth prediction ready',model,provenance,report,inputs:inputReport,comparison,
      training:{enabled:false,reason:'Relative depth preview. A matching depth-supervised CUDA run and geometry comparison are still required.'},finished:new Date().toISOString()};
    writeJSON(path.join(outDir,'result.json'),result);return result;
  }catch(error){writeJSON(path.join(outDir,'result.json'),{state:signal?.aborted?'cancelled':'failed',error:error.message,provenance,finished:new Date().toISOString()});throw error}
}
