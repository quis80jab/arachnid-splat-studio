import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createRequire} from 'node:module';
import {APP,openRecording,weaveTopics} from './weave.mjs';
import {sampleIndices,recoveryGate} from './recover-pose.mjs';
import {nearestFrame,nearestTimelineIndex,timelineBounds,savedPair} from './review-data.js';
import {sourceKey,normalizeLibrary,toggleFavorite,createFolder,moveItems,itemsInCollection,selectionAfterClick} from './library-state.js';
const {McapWriter}=createRequire(path.join(APP,'package.json'))('@mcap/core');
const t0=1700000000000000123n;
async function fixture(file,topic,times){
 const chunks=[];let position=0n;const writer=new McapWriter({writable:{position:()=>position,write:async b=>{chunks.push(Buffer.from(b));position+=BigInt(b.length)}},useStatistics:true,useChunks:true,useChunkIndex:true,useMessageIndex:true,useSummaryOffsets:true});
 await writer.start({profile:'test',library:'test'});const schemaId=await writer.registerSchema({name:'test.Payload',encoding:'jsonschema',data:Buffer.from('{}')});const channelId=await writer.registerChannel({topic,schemaId,messageEncoding:'json',metadata:new Map()});
 for(let i=0;i<times.length;i++)await writer.addMessage({channelId,logTime:times[i],publishTime:times[i]-1n,sequence:0,data:Buffer.from(JSON.stringify({pixel:i,source:topic}))});
 await writer.end();fs.writeFileSync(file,Buffer.concat(chunks));
}
async function messages(file){const s=await openRecording(file);try{const rows=[];for await(const m of s.reader.readMessages())rows.push({topic:s.reader.channelsById.get(m.channelId).topic,t:m.logTime,p:m.publishTime,seq:m.sequence,body:Buffer.from(m.data).toString()});return rows}finally{await s.close()}}
test('native weaving preserves duplicate nanosecond timestamps and distinct payloads',async t=>{
 const dir=fs.mkdtempSync(path.join(os.tmpdir(),'studio-test-'));t.after(()=>fs.rmSync(dir,{recursive:true,force:true}));
 const file=path.join(dir,'in.mcap'),out=path.join(dir,'out.mcap');await fixture(file,'/color',[t0,t0,t0+17n]);
 const r=await weaveTopics({sources:[{path:file,topics:['/color']}],out});assert.equal(r.verified.ok,true);assert.deepEqual(await messages(out),await messages(file));
});
test('camera and recovered pose channels share an absolute clipping window',async t=>{
 const dir=fs.mkdtempSync(path.join(os.tmpdir(),'studio-test-'));t.after(()=>fs.rmSync(dir,{recursive:true,force:true}));
 const a=path.join(dir,'camera.mcap'),b=path.join(dir,'pose.mcap'),out=path.join(dir,'out.mcap');await fixture(a,'/color',[t0,t0+500000000n,t0+1500000000n]);await fixture(b,'/pose',[t0+500000000n,t0+1250000000n]);
 const r=await weaveTopics({sources:[{path:a,topics:['/color']},{path:b,topics:['/pose']}],out,durationSec:1});assert.equal(r.messages,3);assert.deepEqual((await messages(out)).map(m=>m.t),[t0,t0+500000000n,t0+500000000n]);
});
test('duplicate collector topic names refuse before installing output',async t=>{
 const dir=fs.mkdtempSync(path.join(os.tmpdir(),'studio-test-'));t.after(()=>fs.rmSync(dir,{recursive:true,force:true}));const a=path.join(dir,'a.mcap'),out=path.join(dir,'out.mcap');await fixture(a,'/color',[t0]);await assert.rejects(weaveTopics({sources:[{path:a,topics:['/color']},{path:a,topics:['/color']}],out}),/Duplicate output topic/);assert.equal(fs.existsSync(out),false);
});
test('empty clipping window leaves no output or partial artifact',async t=>{
 const dir=fs.mkdtempSync(path.join(os.tmpdir(),'studio-test-'));t.after(()=>fs.rmSync(dir,{recursive:true,force:true}));const a=path.join(dir,'a.mcap'),out=path.join(dir,'out.mcap');await fixture(a,'/color',[t0]);await assert.rejects(weaveTopics({sources:[{path:a,topics:['/color']}],out,startSec:5,durationSec:1}),/No messages/);assert.equal(fs.existsSync(out),false);assert.equal(fs.existsSync(out+'.part'),false);
});
test('reconstruction sampling includes both ends without repeating frames',()=>{const a=[...sampleIndices(167,32)];assert.equal(a.length,32);assert.equal(a[0],0);assert.equal(a.at(-1),166);assert.throws(()=>sampleIndices(7,32),/eight/)});
test('partial or high-error COLMAP models cannot become pose outputs',()=>{assert.equal(recoveryGate({extracted:32,registered:32,meanReprojPx:.52,points:15000}).pass,true);assert.equal(recoveryGate({extracted:32,registered:12,meanReprojPx:.2,points:15000}).pass,false);assert.equal(recoveryGate({extracted:32,registered:32,meanReprojPx:2,points:15000}).pass,false)});
test('no pose marker is fabricated for null or out-of-range frame times',()=>{const f=[{t:5}];assert.equal(nearestFrame(f,null),null);assert.equal(nearestFrame(f,9,1),null);assert.equal(nearestFrame(f,5.1,1).frame,f[0])});
test('POST belongs only to the model and settings which produced it',()=>{const s={model:{name:'crack.pt'},params:{conf:.15},frames:[{image:'a.jpg',overlay:'post.jpg'}]};assert.equal(savedPair(s,0,'crack.pt',.15).post,'post.jpg');assert.equal(savedPair(s,0,'new.pt',.15).post,null);assert.equal(savedPair(s,0,'crack.pt',.5).post,null)});

test('one recording clock spans topics with different rates',()=>{
 const color=[{t:10_000_000_000},{t:10_033_000_000},{t:10_066_000_000}],thermal=[{t:10_010_000_000},{t:10_060_000_000}];
 const bounds=timelineBounds([color,thermal]);assert.equal(bounds.start,10);assert.equal(bounds.end,10.066);assert.ok(Math.abs(bounds.duration-.066)<1e-9);
 const c=nearestTimelineIndex(color,10.059),t=nearestTimelineIndex(thermal,10.059);assert.equal(c.index,2);assert.ok(Math.abs(c.gap-.007)<1e-9);assert.equal(t.index,1);assert.ok(Math.abs(t.gap-.001)<1e-9);
});

test('nearest topic frame is stable at equal gaps and duplicate timestamps',()=>{
 const timeline=[{t:1_000_000_000},{t:1_000_000_000},{t:3_000_000_000}];
 assert.equal(nearestTimelineIndex(timeline,1).index,0);
 assert.equal(nearestTimelineIndex(timeline,2).index,1);
 assert.equal(nearestTimelineIndex([],2),null);
});

test('favorites and virtual folders retain capture and topic references',()=>{
 const capture={provider:'catalog',id:'scan-1',name:'scan.mcap',kind:'mcap',source:'Orin'};
 const topic={provider:'topic',id:'scan-1#/thermal/image',name:'/thermal/image',kind:'topic',captureId:'scan-1',topic:'/thermal/image'};
 let state=createFolder(normalizeLibrary(),'Inspection','folder-inspection');
 state=toggleFavorite(state,topic);state=moveItems(state,[capture,topic],'folder-inspection');
 assert.deepEqual(itemsInCollection(state,'favorites').map(item=>item.name),['/thermal/image']);
 assert.deepEqual(itemsInCollection(state,'folder-inspection').map(item=>item.name),['/thermal/image','scan.mcap']);
 assert.equal(state.placements[sourceKey(topic)],'folder-inspection');
});

test('multi-selection supports command toggles and shift ranges',()=>{
 let result=selectionAfterClick(new Set(),'a',{orderedKeys:['a','b','c']});
 result=selectionAfterClick(result.selected,'c',{range:true,orderedKeys:['a','b','c'],anchor:result.anchor});
 assert.deepEqual([...result.selected],['a','b','c']);
 result=selectionAfterClick(result.selected,'b',{toggle:true,orderedKeys:['a','b','c'],anchor:result.anchor});
 assert.deepEqual([...result.selected],['a','c']);
});
