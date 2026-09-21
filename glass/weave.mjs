import fs from 'node:fs';
import path from 'node:path';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {decompress} from './reader/vendor/fzstd.js';
import {lz4DecompressFrame} from './reader/scan-viewer.js';

export const APP=process.env.SPLAT_STUDIO_APP || '/Users/ben/Library/Mobile Documents/com~apple~CloudDocs/ARACHNID/Development/arachnid-splat-studio/app';
const require=createRequire(path.join(APP,'package.json'));
const {McapIndexedReader,McapWriter}=require('@mcap/core');
const {verifyMcap}=await import(pathToFileURL(path.join(APP,'lib/assembler.mjs')));

export async function openRecording(file) {
  const handle=await fs.promises.open(file,'r');
  try {
    const size=(await handle.stat()).size;
    const reader=await McapIndexedReader.Initialize({readable:{size:async()=>BigInt(size),read:async(offset,length)=>{
      const bytes=Buffer.alloc(Number(length));const {bytesRead}=await handle.read(bytes,0,bytes.length,Number(offset));
      if(bytesRead!==bytes.length)throw Error('Recording ended before the requested bytes');return bytes;
    }},decompressHandlers:{zstd:data=>decompress(data),lz4:data=>lz4DecompressFrame(data)}});
    return {reader,size,close:()=>handle.close()};
  } catch(error){await handle.close();throw error}
}

export async function describeRecording(file) {
  const source=await openRecording(file);
  try {return {bytes:source.size,topics:[...source.reader.channelsById.values()].map(c=>({channelId:c.id,topic:c.topic,schema:source.reader.schemasById.get(c.schemaId)?.name||'',encoding:c.messageEncoding,count:Number(source.reader.statistics?.channelMessageCounts.get(c.id)||0n)})),startNs:String(source.reader.statistics?.messageStartTime||0n),endNs:String(source.reader.statistics?.messageEndTime||0n)}}finally{await source.close()}
}

/** Stream selected native channels into a new indexed MCAP. Payload bytes and
 * exact u64 capture/publish clocks are retained; no timestamp retiming occurs. */
export async function weaveTopics({sources,out,startSec=0,durationSec=0,onProgress=()=>{}}) {
  if(!Array.isArray(sources)||!sources.length)throw Error('Choose at least one recording and topic');
  if(!Number.isFinite(startSec)||startSec<0||!Number.isFinite(durationSec)||durationSec<0)throw Error('Invalid time window');
  const opened=[],names=new Set();let writable;
  fs.mkdirSync(path.dirname(out),{recursive:true});
  const temporary=out+'.part';
  try {
    for(const s of sources){
      if(!s.topics?.length)throw Error('Each recording needs a selected topic');
      const source=await openRecording(s.path);opened.push({...source,input:s});
      for(const name of s.topics){if(![...source.reader.channelsById.values()].some(c=>c.topic===name))throw Error(`Topic absent: ${name}`);const target=(s.prefix||'')+name;if(names.has(target))throw Error(`Duplicate output topic ${target}; set a prefix on one recording`);names.add(target)}
    }
    const fd=fs.openSync(temporary,'wx');let position=0n;
    writable={position:()=>position,write:async data=>{let offset=0;while(offset<data.length){const n=fs.writeSync(fd,data,offset,data.length-offset,Number(position));offset+=n;position+=BigInt(n)}},close:()=>fs.closeSync(fd)};
    const writer=new McapWriter({writable,useStatistics:true,useChunks:true,useChunkIndex:true,useMessageIndex:true,useSummaryOffsets:true,chunkSize:4*1024*1024});
    await writer.start({profile:'arachnid',library:'splat-studio/feed-weave'});
    const streams=[],counts=new Map();
    // A collector has one capture-time window. In particular, derived poses
    // must not get a later window merely because their first frame starts later.
    const origin=opened.reduce((t,s)=>s.reader.statistics.messageStartTime<t?s.reader.statistics.messageStartTime:t,opened[0].reader.statistics.messageStartTime);
    const start=origin+BigInt(Math.round(startSec*1e9));
    for(const source of opened){
      const schemas=new Map(),channels=new Map();
      for(const ch of source.reader.channelsById.values())if(source.input.topics.includes(ch.topic)){
        let schemaId=0;
        if(ch.schemaId){if(!schemas.has(ch.schemaId)){const s=source.reader.schemasById.get(ch.schemaId);if(!s)throw Error(`Schema missing for ${ch.topic}`);schemas.set(ch.schemaId,await writer.registerSchema({name:s.name,encoding:s.encoding,data:s.data}))}schemaId=schemas.get(ch.schemaId)}
        const topic=(source.input.prefix||'')+ch.topic;
        const id=await writer.registerChannel({topic,schemaId,messageEncoding:ch.messageEncoding,metadata:ch.metadata});channels.set(ch.id,{id,topic});counts.set(topic,0);
      }
      const args={topics:source.input.topics,startTime:start};if(durationSec)args.endTime=start+BigInt(Math.round(durationSec*1e9))-1n;
      const iterator=source.reader.readMessages(args);streams.push({iterator,channels,next:await iterator.next()});
    }
    let messages=0;
    for(;;){let stream=null;for(const s of streams)if(!s.next.done&&(!stream||s.next.value.logTime<stream.next.value.logTime))stream=s;if(!stream)break;
      const m=stream.next.value,ch=stream.channels.get(m.channelId);
      await writer.addMessage({channelId:ch.id,sequence:m.sequence,logTime:m.logTime,publishTime:m.publishTime,data:m.data});counts.set(ch.topic,counts.get(ch.topic)+1);messages++;
      if(messages%20===0)onProgress({stage:'writing',messages});stream.next=await stream.iterator.next();
    }
    if(!messages)throw Error('No messages in this time window');
    await writer.addMetadata({name:'arachnid.weave.provenance',metadata:new Map([['sources',JSON.stringify(sources.map(s=>({id:s.id,name:s.name,topics:s.topics,prefix:s.prefix||''})))],['clock','original logTime and publishTime; payload bytes unchanged'],['startSec',String(startSec)],['durationSec',String(durationSec)]])});
    await writer.end();writable.close();writable=null;
    onProgress({stage:'verifying',messages});
    const topics=[...counts].map(([topic,count])=>({topic,count}));
    const verified=await verifyMcap(temporary,{expect:topics});if(!verified.ok)throw Error(verified.issues.join('; '));
    fs.renameSync(temporary,out);
    const report={messages,bytes:fs.statSync(out).size,topics,verified,clock:'Original capture timestamps preserved',windowOriginNs:String(origin),startSec,durationSec,sources:sources.map(s=>({id:s.id,name:s.name,topics:s.topics,prefix:s.prefix||''}))};
    fs.writeFileSync(out+'.report.json',JSON.stringify(report,null,2));return report;
  }finally{writable?.close();await Promise.all(opened.map(s=>s.close()));if(fs.existsSync(temporary))fs.unlinkSync(temporary)}
}
