// ATH1 thermal sidecar (`thermal.bin`) support for rosbag recordings.
// Format evidence and limits: THERMAL-SIDECAR.md. Nothing here invents pixels,
// temperatures or clocks: frames are the recorded hardware JPEGs and every
// timestamp is the sidecar's own host-epoch clock converted exactly to ns.
import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {APP} from './weave.mjs';
import {fileSignature,sameFileSignature} from './server-history.mjs';
import {readBagIndex} from './bag-review.mjs';
import {readImageDimensions} from './depth-pipeline.mjs';

const require=createRequire(path.join(APP,'package.json'));
const {McapWriter}=require('@mcap/core');
const ros=await import(pathToFileURL(path.join(APP,'lib/rosbag.mjs')));
const {verifyMcap}=await import(pathToFileURL(path.join(APP,'lib/assembler.mjs')));

export const ATH1_MAGIC='ATH1';
export const THERMAL_TOPIC='/thermal/image';
export const THERMAL_SCHEMA='arachnid.sensor.ThermalImage';
export const THERMAL_MESSAGE_ENCODING='ath1';
export const THERMAL_SIDECAR_NAMES=['thermal.bin'];
export const THERMAL_LIMITS=Object.freeze({fileBytes:512*1024**2,frameBytes:4*1024**2,frames:2_000_000,epochMinMs:1e12,epochMaxMs:1e13});
// Canonical drone-MCAP schema (orin-drone/relay-server/orin_recorder.py _SCHEMA_THERMAL).
export const THERMAL_JSON_SCHEMA=Object.freeze({title:THERMAL_SCHEMA,type:'object',required:['timestamp_ns','frame_id','encoding','data'],
  properties:{timestamp_ns:{type:'integer'},frame_id:{type:'string',default:'thermal'},width:{type:'integer'},height:{type:'integer'},encoding:{type:'string',enum:['jpeg']},data:{type:'string',contentEncoding:'base64'}}});
export const THERMAL_PIXEL_FACTS=Object.freeze({radiometric:false,sensor:'AMPBANK M256 LWIR 256×192 via Jetson v4l2 → nvjpegenc',
  pixels:'8-bit AGC intensity (white-hot), hardware JPEG; 3 components with zero chroma',temperature:'unavailable · the sidecar carries no radiometric data',clock:'host epoch milliseconds (f64), same host clock as the bag'});

export const thermalError=(message,code='THERMAL_INVALID',status=422)=>Object.assign(Error(message),{code,status,statusCode:status});
const sha256=bytes=>createHash('sha256').update(bytes).digest('hex');

/** Exact ns for an ATH1 f64 epoch-ms stamp. Integer and fractional ms are
 * converted separately so the product never leaves the f64 safe range. */
export function ath1ClockNs(tMs){
  if(typeof tMs!=='number'||!Number.isFinite(tMs)||tMs<THERMAL_LIMITS.epochMinMs||tMs>=THERMAL_LIMITS.epochMaxMs)throw thermalError('ATH1 timestamp is not a plausible epoch millisecond clock');
  const whole=Math.floor(tMs);let ns=BigInt(whole)*1_000_000n+BigInt(Math.round((tMs-whole)*1e6));
  return ns;
}

/** Parse and validate a whole ATH1 buffer. Refuses anything that is not the
 * documented framing; only a truncated final record (writer killed mid-write)
 * is tolerated, and it is reported, never silently absorbed. */
export function parseAth1(bytes){
  if(!Buffer.isBuffer(bytes))bytes=Buffer.from(bytes);
  if(bytes.length<4||bytes.toString('latin1',0,4)!==ATH1_MAGIC)throw thermalError('Not an ATH1 thermal sidecar (missing "ATH1" magic)','THERMAL_MAGIC');
  if(bytes.length>THERMAL_LIMITS.fileBytes)throw thermalError('Thermal sidecar exceeds the bounded size','THERMAL_LIMIT',413);
  const frames=[];let offset=4,truncatedTail=null,previous=null,width=0,height=0;
  while(offset<bytes.length){
    if(offset+12>bytes.length){truncatedTail={offset,declared:null,available:bytes.length-offset};break}
    const tMs=bytes.readDoubleLE(offset),length=bytes.readUInt32LE(offset+8),start=offset+12;
    if(start+length>bytes.length){truncatedTail={offset,declared:length,available:bytes.length-start};break}
    if(length<4||length>THERMAL_LIMITS.frameBytes)throw thermalError(`ATH1 record ${frames.length} has an implausible JPEG length ${length}`);
    const jpeg=bytes.subarray(start,start+length);
    if(!(jpeg[0]===0xff&&jpeg[1]===0xd8&&jpeg[2]===0xff&&jpeg[length-2]===0xff&&jpeg[length-1]===0xd9))throw thermalError(`ATH1 record ${frames.length} is not an SOI/EOI framed JPEG`);
    let dims;try{dims=readImageDimensions(jpeg)}catch(error){throw thermalError(`ATH1 record ${frames.length}: ${error.message}`)}
    if(!width){width=dims.width;height=dims.height}else if(dims.width!==width||dims.height!==height)throw thermalError('ATH1 frames change geometry mid-file');
    const ns=ath1ClockNs(tMs);
    if(previous!==null&&ns<previous)throw thermalError(`ATH1 timestamps go backwards at record ${frames.length}`);
    previous=ns;
    frames.push({index:frames.length,tMs,ns:String(ns),offset:start,length,width:dims.width,height:dims.height});
    if(frames.length>THERMAL_LIMITS.frames)throw thermalError('Thermal sidecar has too many frames','THERMAL_LIMIT',413);
    offset=start+length;
  }
  if(!frames.length)throw thermalError('ATH1 sidecar contains no complete frames');
  return {frames,width,height,truncatedTail,bytes:bytes.length,consumed:offset};
}

/** The sidecar beside a cached bag: `<dir>/thermal.bin`, then `<stem>.thermal.bin`. */
export function findThermalSidecar(capturePath){
  if(typeof capturePath!=='string'||!capturePath)return null;
  const dir=path.dirname(capturePath),stem=capturePath.replace(/\.bag$/i,'');
  for(const candidate of [...THERMAL_SIDECAR_NAMES.map(n=>path.join(dir,n)),stem+'.thermal.bin']){
    try{if(fs.statSync(candidate).isFile())return candidate}catch{}
  }
  return null;
}
export function thermalProvenancePath(sidecar){return sidecar+'.source.json'}

const described=new Map();
/** Validated description of a sidecar file, cached by exact file signature. */
export function describeThermalSidecar(sidecar){
  const signature=fileSignature(sidecar),cached=described.get(sidecar);
  if(cached&&sameFileSignature(cached.fileSignature,signature))return cached;
  const stat=fs.statSync(sidecar);if(stat.size>THERMAL_LIMITS.fileBytes)throw thermalError('Thermal sidecar exceeds the bounded size','THERMAL_LIMIT',413);
  const bytes=fs.readFileSync(sidecar),parsed=parseAth1(bytes);
  if(!sameFileSignature(fileSignature(sidecar),signature))throw thermalError('Thermal sidecar changed while it was read');
  let provenance=null;try{provenance=JSON.parse(fs.readFileSync(thermalProvenancePath(sidecar),'utf8'))}catch{}
  const value={path:sidecar,fileSignature:signature,bytes:bytes.length,sha256:sha256(bytes),frames:parsed.frames,width:parsed.width,height:parsed.height,
    firstNs:parsed.frames[0].ns,lastNs:parsed.frames.at(-1).ns,truncatedTail:parsed.truncatedTail,provenance,
    format:{container:'ATH1',record:'[f64 t_ms epoch LE][u32 len LE][JPEG]',...THERMAL_PIXEL_FACTS}};
  described.delete(sidecar);described.set(sidecar,value);while(described.size>8)described.delete(described.keys().next().value);
  return value;
}

export function thermalChannelId(channels=[]){let id=1_000_000;const used=new Set(channels.map(c=>c.id));while(used.has(id))id++;return id}
function bagBounds(index){let start=null,end=null;for(const [,entries] of index.timelines)for(const e of entries){const t=BigInt(e.t);if(start===null||t<start)start=t;if(end===null||t>end)end=t}return {start,end}}
/** Honest clock relation between the sidecar and the bag. Both are absolute
 * host clocks, so nothing is re-stamped; the report says whether they overlap.
 * librealsense bags record relative times but their std_msgs/Header stamps are
 * host epoch; `headerStamps` (from readHeaderStamps) turns that into an
 * evidence-based overlap report without touching any timeline. */
export function thermalAlignment(index,description,headerStamps=null){
  const {start,end}=bagBounds(index),first=BigInt(description.firstNs),last=BigInt(description.lastNs);
  if(start===null)return {mode:'epoch',note:'Bag has no indexed messages to compare against; thermal keeps its recorded epoch clock',thermalStartNs:description.firstNs,thermalEndNs:description.lastNs};
  const epochBag=start>=BigInt(THERMAL_LIMITS.epochMinMs)*1_000_000n;
  const overlap=(a0,a1,b0,b1)=>(a1<b1?a1:b1)-(a0>b0?a0:b0);
  const overlapNs=overlap(first,last,start,end);
  const base={bagStartNs:String(start),bagEndNs:String(end),thermalStartNs:description.firstNs,thermalEndNs:description.lastNs,offsetStartSec:Number(first-start)/1e9,overlapSec:Math.max(0,Number(overlapNs)/1e9)};
  if(epochBag)return {...base,mode:'epoch',overlaps:overlapNs>0n,note:overlapNs>0n?'Both clocks are the rig host epoch; timestamps are used as recorded':'Both clocks are the rig host epoch but the ranges do not overlap; timestamps are still used as recorded'};
  if(headerStamps&&BigInt(headerStamps.firstNs)>=BigInt(THERMAL_LIMITS.epochMinMs)*1_000_000n){
    const h0=BigInt(headerStamps.firstNs),h1=BigInt(headerStamps.lastNs),shared=overlap(first,last,h0,h1);
    return {...base,mode:'epoch-via-header-stamps',overlaps:shared>0n,headerStamps:{...headerStamps,recordToEpochOffsetNs:String(h0-BigInt(headerStamps.firstRecordNs))},
      thermalStartVsFirstFrameSec:Number(first-h0)/1e9,overlapSec:Math.max(0,Number(shared)/1e9),
      note:`Bag record times are relative, but its ${headerStamps.topic} std_msgs/Header stamps are host epoch like the sidecar; thermal ${shared>0n?'overlaps':'does not overlap'} that range. Timelines keep their recorded clocks; nothing is re-stamped`};
  }
  return {...base,mode:'disjoint-clocks',overlaps:false,note:'Bag record times are not an epoch clock; the thermal sidecar keeps its own host-epoch stamps and is not re-stamped'};
}
const headerStampCache=new Map();
/** First/last std_msgs/Header stamp of the bag's first image channel, read
 * from two chunks only (bounded), cached per exact bag signature. */
export async function readHeaderStamps(capture,index){
  const signature=fileSignature(capture.path),cached=headerStampCache.get(capture.path);
  if(cached&&sameFileSignature(cached.signature,signature))return cached.value;
  const types=new Map(index.schemas.map(s=>[s.id,s.name])),timelines=new Map(index.timelines);
  const channel=index.channels.find(c=>!c.thermal&&/^sensor_msgs\/(msg\/)?(Image|CompressedImage)$/.test(types.get(c.schemaId)||'')&&timelines.get(c.id)?.length);
  let value=null;
  if(channel){
    const entries=timelines.get(channel.id),summary=await ros.indexBag(capture.path),chunks=[...summary.chunks].sort((a,b)=>a.pos-b.pos),src=ros.fileSource(capture.path);
    try{
      const stampOf=async entry=>{const descriptor=chunks[entry.chunk];if(!descriptor)return null;const result=await ros.readChunkMessages(src,descriptor.pos);const message=result.messages.filter(m=>m.conn===channel.id)[entry.ordinal];if(!message)return null;const clock=rosHeaderClock(types.get(channel.schemaId),message.data,null);return clock.publishTime};
      const firstNs=await stampOf(entries[0]),lastNs=await stampOf(entries.at(-1));
      if(firstNs!=null&&lastNs!=null)value={topic:channel.topic,firstNs:String(firstNs),lastNs:String(lastNs),firstRecordNs:entries[0].t,lastRecordNs:entries.at(-1).t,frames:entries.length};
    }finally{src.close()}
  }
  headerStampCache.delete(capture.path);headerStampCache.set(capture.path,{signature,value});while(headerStampCache.size>8)headerStampCache.delete(headerStampCache.keys().next().value);
  return value;
}

/** `/api/bag/index` extension: a synthetic image channel for the sidecar. */
export function withThermalChannel(capture,index){
  const sidecar=findThermalSidecar(capture?.path);
  const candidate=thermalCandidateSource(capture);
  if(!sidecar)return {index,thermal:{state:'absent',topic:THERMAL_TOPIC,candidate}};
  const description=describeThermalSidecar(sidecar);
  const channelId=thermalChannelId(index.channels),schemaId=Math.max(0,...index.schemas.map(s=>s.id))+1;
  const timeline=description.frames.map(f=>({t:f.ns,chunk:-1,off:f.offset,ordinal:f.index}));
  const extended={...index,schemas:[...index.schemas,{id:schemaId,name:THERMAL_SCHEMA}],
    channels:[...index.channels,{id:channelId,topic:THERMAL_TOPIC,schemaId,messageEncoding:THERMAL_MESSAGE_ENCODING,thermal:true}],
    timelines:[...index.timelines,[channelId,timeline]]};
  const thermal={state:'attached',topic:THERMAL_TOPIC,channelId,schema:THERMAL_SCHEMA,frames:description.frames.length,width:description.width,height:description.height,
    firstNs:description.firstNs,lastNs:description.lastNs,spanSec:Number(BigInt(description.lastNs)-BigInt(description.firstNs))/1e9,
    alignment:thermalAlignment(index,description),format:description.format,truncatedTail:description.truncatedTail,
    sidecar:{name:path.basename(sidecar),bytes:description.bytes,sha256:description.sha256,provenance:description.provenance},candidate};
  extended.thermal=thermal;
  return {index:extended,thermal};
}

/** withThermalChannel plus the bounded header-stamp evidence when the bag's
 * record clock is relative (two chunk reads, cached per bag signature). */
export async function withThermalChannelAligned(capture,index){
  const result=withThermalChannel(capture,index);
  if(result.thermal.state!=='attached'||result.thermal.alignment.mode!=='disjoint-clocks')return result;
  const description=describeThermalSidecar(findThermalSidecar(capture.path));
  let headerStamps=null;try{headerStamps=await readHeaderStamps(capture,index)}catch{}
  const alignment=thermalAlignment(index,description,headerStamps);
  result.thermal.alignment=alignment;result.index.thermal.alignment=alignment;
  return result;
}
function readFrame(description,frame){
  const fd=fs.openSync(description.path,'r');
  try{const bytes=Buffer.alloc(frame.length);const n=fs.readSync(fd,bytes,0,frame.length,frame.offset);if(n!==frame.length)throw thermalError('Thermal sidecar frame is truncated on disk');return bytes}
  finally{fs.closeSync(fd)}
}
function frameFacts(description,frame){
  return {radiometric:false,source:'ATH1 thermal sidecar',sensor:THERMAL_PIXEL_FACTS.sensor,pixels:THERMAL_PIXEL_FACTS.pixels,temperature:THERMAL_PIXEL_FACTS.temperature,
    clock:THERMAL_PIXEL_FACTS.clock,tMs:frame.tMs,frame:frame.index,frames:description.frames.length,sidecarSha256:description.sha256};
}
/** `/api/bag/message` for the synthetic channel. */
export function readThermalMessage(capture,index){
  const sidecar=findThermalSidecar(capture?.path);if(!sidecar)throw thermalError('This recording has no attached thermal sidecar','THERMAL_ABSENT',404);
  const description=describeThermalSidecar(sidecar),frame=description.frames[index];
  if(!Number.isSafeInteger(index)||index<0||!frame)throw thermalError('No thermal frame at this index','BAG_MESSAGE_MISSING',404);
  const bytes=readFrame(description,frame);
  if(!sameFileSignature(fileSignature(sidecar),description.fileSignature))throw thermalError('Thermal sidecar changed while it was read');
  const ns=BigInt(frame.ns);
  return {timeMs:Number(ns/1_000_000n)+Number(ns%1_000_000n)/1e6,timeNs:frame.ns,
    decoded:{type:THERMAL_SCHEMA,encoding:'jpeg',format:'jpeg',compressed:true,width:frame.width,height:frame.height,data:bytes.toString('base64'),thermal:frameFacts(description,frame)}};
}
export function isThermalChannel(index,channel){return index?.channels?.some(c=>c.id===channel&&c.thermal===true)||false}

/** Model-node recording extension (openModelRecording): the thermal topic as
 * source frames with exact clocks and per-frame payload hashes. */
export function thermalRecordingExtension(capture,index){
  const sidecar=findThermalSidecar(capture?.path);if(!sidecar)return null;
  const description=describeThermalSidecar(sidecar),channelId=thermalChannelId(index?.channels||[]);
  return {topic:THERMAL_TOPIC,count:description.frames.length,firstNs:description.firstNs,description,
    async *messages({decode=true,signal}={}){
      for(const frame of description.frames){
        signal?.throwIfAborted();
        const bytes=readFrame(description,frame);
        const identity={sourceOrdinal:frame.index,channelId,timestampNs:frame.ns,logTime:frame.ns,publishTime:frame.ns,sequence:frame.index,sourcePayloadSha256:sha256(bytes)};
        const shouldDecode=typeof decode==='function'?decode(identity):decode;
        yield {...identity,...(shouldDecode?{decoded:{encoding:'jpeg',data:bytes,width:frame.width,height:frame.height,thermal:frameFacts(description,frame)}}:{})};
      }
      if(!sameFileSignature(fileSignature(sidecar),description.fileSignature))throw thermalError('Thermal sidecar changed during the run');
    }};
}
/** Mapping record for a model-node job whose inputs came from the sidecar. */
export function thermalJobReport(inputs=[]){
  const thermal=inputs.filter(i=>i?.thermal);if(!thermal.length)return null;
  return {frames:thermal.length,source:'ATH1 thermal sidecar (thermal.bin)',sensor:THERMAL_PIXEL_FACTS.sensor,encoding:THERMAL_PIXEL_FACTS.pixels,
    decode:'JPEG → 8-bit RGB PNG via ffmpeg (grayscale content, no rescale, no colormap)',range:{lo:0,hi:255,units:'8-bit AGC intensity as encoded'},colormap:'none',
    radiometric:false,temperature:THERMAL_PIXEL_FACTS.temperature,clock:THERMAL_PIXEL_FACTS.clock,sidecarSha256:[...new Set(thermal.map(i=>i.thermal.sidecarSha256))]};
}

/** Where a cached S3 bag's sidecar would live on S3, from its import provenance. */
export function thermalCandidateSource(capture){
  if(!capture)return null;
  let siteId=capture.siteId,scanId=capture.scanId;
  if(!siteId||!scanId){try{const p=JSON.parse(fs.readFileSync(capture.path+'.source.json','utf8'));if(p.provider==='s3'){const parts=String(p.sourceId||'').split('/');if(parts.length>=3){siteId=parts[0];scanId=parts[1]}}}catch{}}
  return siteId&&scanId?{provider:'s3',id:`${siteId}/${scanId}/thermal.bin`}:null;
}
/** Download and validate the sidecar next to a cached bag. An invalid file is
 * removed again; the bag import is never affected by a sidecar failure. */
export async function attachThermalSidecar({registry,capture,dir,source,signal,onProgress=()=>{},sizeLimit=THERMAL_LIMITS.fileBytes}){
  source=source||thermalCandidateSource(capture);
  if(!source)throw thermalError('This recording has no S3 scan provenance to fetch thermal.bin from','THERMAL_NO_SOURCE',409);
  dir=dir||path.dirname(capture.path);const destination=path.join(dir,'thermal.bin'),temporary=destination+'.part';
  if(fs.existsSync(destination))throw thermalError('thermal.bin is already attached to this recording','THERMAL_EXISTS',409);
  onProgress({stage:'fetching thermal.bin'});
  const content=await registry.content(source.provider,source.id);signal?.throwIfAborted();
  let bytes;
  if(content.kind==='file')bytes=fs.readFileSync(content.path);
  else{const response=content.response;if(!response?.ok)throw thermalError(`thermal.bin download failed (HTTP ${response?.status||'unavailable'})`,'THERMAL_DOWNLOAD',502);
    const length=Number(response.headers.get('content-length'));if(Number.isFinite(length)&&length>sizeLimit)throw thermalError('thermal.bin exceeds the bounded size','THERMAL_LIMIT',413);
    bytes=Buffer.from(await response.arrayBuffer());}
  signal?.throwIfAborted();
  if(bytes.length>sizeLimit)throw thermalError('thermal.bin exceeds the bounded size','THERMAL_LIMIT',413);
  const parsed=parseAth1(bytes);
  fs.writeFileSync(temporary,bytes,{flag:'wx',mode:0o600});fs.renameSync(temporary,destination);
  const provenance={version:1,kind:'thermal-sidecar',provider:source.provider,sourceId:source.id,importedAt:new Date().toISOString(),bytes:bytes.length,sha256:sha256(bytes),
    frames:parsed.frames.length,width:parsed.width,height:parsed.height,firstNs:parsed.frames[0].ns,lastNs:parsed.frames.at(-1).ns,truncatedTail:parsed.truncatedTail,
    forCapture:capture?{id:capture.id,name:capture.name}:null,format:'ATH1 · [f64 t_ms epoch LE][u32 len LE][JPEG] · see THERMAL-SIDECAR.md'};
  fs.writeFileSync(thermalProvenancePath(destination),JSON.stringify(provenance,null,2),{mode:0o600});
  return {path:destination,provenance,catalog:{relativePath:path.basename(destination),bytes:bytes.length,sha256:provenance.sha256,frames:parsed.frames.length}};
}

// ── Weave staging: selected bag topics (+ the thermal sidecar) → indexed MCAP ──
async function connectionDefinitions(src){
  const definitions=new Map();
  const header=await ros.readRecordFrame(src,ros.ROSBAG_MAGIC.length);
  if(!header||header.op!==ros.OP.BAG_HEADER||header.fields.index_pos?.length!==8)return definitions;
  let offset=Number(header.fields.index_pos.readBigUInt64LE(0));
  while(offset<src.size){
    const frame=await ros.readRecordFrame(src,offset);if(!frame)break;
    if(frame.op===ros.OP.CONNECTION&&frame.dataLength<=4*1024*1024){
      const meta=ros.parseHeaderFields(await src.read(frame.dataOffset,frame.dataLength)),id=frame.fields.conn?.readUInt32LE(0);
      if(id!=null&&!definitions.has(id))definitions.set(id,{type:(meta.type||Buffer.alloc(0)).toString('utf8'),md5sum:(meta.md5sum||Buffer.alloc(0)).toString('utf8'),definition:(meta.message_definition||Buffer.alloc(0)).toString('utf8')});
    }
    offset=frame.next;
  }
  return definitions;
}
const HEADERED=/^(sensor_msgs|std_msgs|geometry_msgs|nav_msgs|realsense_msgs|diagnostic_msgs)\//;
function rosHeaderClock(type,bytes,fallback){
  if(!HEADERED.test(type.replace('/msg/','/'))||bytes.length<12)return {sequence:null,publishTime:fallback};
  const nsec=bytes.readUInt32LE(8);if(nsec>=1e9)return {sequence:null,publishTime:fallback};
  return {sequence:bytes.readUInt32LE(0),publishTime:BigInt(bytes.readUInt32LE(4))*1_000_000_000n+BigInt(nsec)};
}
function mcapWritable(file){
  const fd=fs.openSync(file,'wx',0o600);let position=0n;
  return {position:()=>position,write:async data=>{let offset=0;while(offset<data.length){const n=fs.writeSync(fd,data,offset,data.length-offset,Number(position));if(!n)throw thermalError('MCAP write made no progress');offset+=n;position+=BigInt(n)}},close:()=>fs.closeSync(fd)};
}
/** Write the selected rosbag topics into an indexed MCAP the weaver can read.
 * ROS payload bytes and record clocks are copied unchanged (ros1/ros1msg); the
 * thermal sidecar becomes the canonical `/thermal/image` JSON channel. */
export async function stageBagForWeave({capture,topics,dir,onProgress=()=>{},signal}){
  if(!capture||capture.kind!=='bag')throw thermalError('Weave staging expects a rosbag recording',undefined,400);
  if(!Array.isArray(topics)||!topics.length)throw thermalError('Choose at least one bag topic',undefined,400);
  const index=await readBagIndex(capture.path),thermal=topics.includes(THERMAL_TOPIC)?thermalRecordingExtension(capture,index):null;
  if(topics.includes(THERMAL_TOPIC)&&!thermal)throw thermalError('This recording has no attached thermal sidecar','THERMAL_ABSENT',409);
  const alignment=thermal?(await withThermalChannelAligned(capture,index)).thermal.alignment:null;
  const channels=index.channels.filter(c=>topics.includes(c.topic)&&!c.thermal);
  for(const topic of topics)if(topic!==THERMAL_TOPIC&&!channels.some(c=>c.topic===topic))throw thermalError(`Topic absent: ${topic}`);
  fs.mkdirSync(dir,{recursive:true});
  const out=path.join(dir,`staged-${String(capture.id).replace(/[^A-Za-z0-9_-]/g,'_')}.mcap`),temporary=out+'.part';
  const summary=await ros.indexBag(capture.path),chunks=[...summary.chunks].sort((a,b)=>a.pos-b.pos),src=ros.fileSource(capture.path);
  let writable;
  try{
    const definitions=await connectionDefinitions(src),schemas=new Map(),types=new Map(index.schemas.map(s=>[s.id,s.name]));
    writable=mcapWritable(temporary);
    const writer=new McapWriter({writable,useStatistics:true,useChunks:true,useChunkIndex:true,useMessageIndex:true,useSummaryOffsets:true,chunkSize:4*1024*1024});
    await writer.start({profile:'ros1',library:'splat-studio/bag-stage'});
    const outputs=new Map(),counts=new Map();
    for(const ch of channels){
      const type=types.get(ch.schemaId)||'?',def=definitions.get(ch.id);
      if(!schemas.has(type))schemas.set(type,await writer.registerSchema({name:type,encoding:'ros1msg',data:Buffer.from(def?.definition||'')}));
      const id=await writer.registerChannel({topic:ch.topic,schemaId:schemas.get(type),messageEncoding:'ros1',metadata:new Map([['md5sum',def?.md5sum||''],['source',`rosbag ${capture.name}`],['sourceConnection',String(ch.id)],['messageDefinition',def?.definition?'from bag CONNECTION record':'absent in bag']])});
      outputs.set(ch.id,{id,type,topic:ch.topic});counts.set(ch.topic,0);
    }
    let thermalChannel=null;
    if(thermal){
      const schemaId=await writer.registerSchema({name:THERMAL_SCHEMA,encoding:'jsonschema',data:Buffer.from(JSON.stringify(THERMAL_JSON_SCHEMA))});
      thermalChannel=await writer.registerChannel({topic:THERMAL_TOPIC,schemaId,messageEncoding:'json',metadata:new Map([['source','ATH1 thermal sidecar thermal.bin'],['sidecarSha256',thermal.description.sha256],['radiometric','false'],['pixels',THERMAL_PIXEL_FACTS.pixels],['clock','ATH1 t_ms host epoch → ns, unchanged'],['alignment',JSON.stringify(alignment)]])});
      counts.set(THERMAL_TOPIC,0);
    }
    // Merge bag entries and thermal frames by exact clock; ties keep bag order.
    const timelines=new Map(index.timelines),entries=[];
    for(const ch of channels)for(const e of timelines.get(ch.id)||[])entries.push({kind:'bag',ch,t:BigInt(e.t),chunk:e.chunk,ordinal:e.ordinal,order:entries.length});
    if(thermal)for(const f of thermal.description.frames)entries.push({kind:'thermal',t:BigInt(f.ns),frame:f,order:entries.length});
    entries.sort((a,b)=>a.t<b.t?-1:a.t>b.t?1:a.order-b.order);
    let cachedChunk=-1,cached=null,messages=0;
    for(const entry of entries){
      signal?.throwIfAborted();
      if(entry.kind==='thermal'){
        // Canonical payload (orin_recorder.write_thermal): timestamp_ns is a JSON
        // integer with the exact digits; the MCAP logTime carries the same clock.
        const bytes=readFrame(thermal.description,entry.frame),payload=Buffer.from(`{"timestamp_ns":${String(entry.t)},"frame_id":"thermal","width":${entry.frame.width},"height":${entry.frame.height},"encoding":"jpeg","data":"${bytes.toString('base64')}"}`);
        await writer.addMessage({channelId:thermalChannel,sequence:entry.frame.index,logTime:entry.t,publishTime:entry.t,data:payload});counts.set(THERMAL_TOPIC,counts.get(THERMAL_TOPIC)+1);
      }else{
        if(cachedChunk!==entry.chunk){const descriptor=chunks[entry.chunk];if(!descriptor)throw thermalError('Bag chunk is missing from its index');
          const result=await ros.readChunkMessages(src,descriptor.pos);const byChannel=new Map();for(const m of result.messages){if(!byChannel.has(m.conn))byChannel.set(m.conn,[]);byChannel.get(m.conn).push(m)}cached=byChannel;cachedChunk=entry.chunk}
        const message=cached.get(entry.ch.id)?.[entry.ordinal];
        const rounded=Number(entry.t/1_000_000_000n)*1e9+Number(entry.t%1_000_000_000n);
        if(!message||message.timeNs!==rounded)throw thermalError('Bag message disagrees with its per-message index');
        const output=outputs.get(entry.ch.id),{sequence,publishTime}=rosHeaderClock(output.type,message.data,entry.t);
        await writer.addMessage({channelId:output.id,sequence:sequence??counts.get(output.topic),logTime:entry.t,publishTime,data:message.data});counts.set(output.topic,counts.get(output.topic)+1);
      }
      if(++messages%50===0)onProgress({stage:'staging rosbag topics',messages});
    }
    if(!messages)throw thermalError('Selected bag topics contain no messages');
    await writer.addMetadata({name:'arachnid.bag-stage.provenance',metadata:new Map([['capture',JSON.stringify({id:capture.id,name:capture.name,fileSignature:fileSignature(capture.path)})],['topics',JSON.stringify(topics)],['clock','rosbag record time → logTime; std_msgs/Header stamp → publishTime; payload bytes unchanged'],['thermal',thermal?JSON.stringify({sidecarSha256:thermal.description.sha256,frames:thermal.count}):'none']])});
    await writer.end();writable.close();writable=null;
    const expect=[...counts].map(([topic,count])=>({topic,count}));
    const verified=await verifyMcap(temporary,{expect});if(!verified.ok)throw thermalError('Staged MCAP failed verification: '+verified.issues.join('; '));
    fs.renameSync(temporary,out);
    const report={path:out,messages,topics:expect,verified,clock:'rosbag record time and sidecar epoch stamps preserved',thermal:thermal?{frames:thermal.count,sidecarSha256:thermal.description.sha256,alignment}:null};
    fs.writeFileSync(out+'.report.json',JSON.stringify(report,null,2));
    return report;
  }finally{writable?.close();src.close();if(fs.existsSync(temporary))fs.unlinkSync(temporary)}
}
