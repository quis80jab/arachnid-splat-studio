// Opt-in real-data verification. Uses cached captures and registered weights;
// no fake predictions and no remote CUDA training. Run from the prototype root.
import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {openRecording} from '../weave.mjs';

const root=path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const base='http://127.0.0.1:8798',captureId=process.env.MODEL_NODE_TEST_CAPTURE||'ipad-tank-may27';
const outDir=path.join(root,'workspace','model-node-smoke',new Date().toISOString().replace(/[:.]/g,'-'));
fs.mkdirSync(outDir,{recursive:true});
async function api(route,body){const r=await fetch(base+route,{...(body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{}),signal:AbortSignal.timeout(45000)});const data=await r.json();if(!r.ok)throw Error(data.error||String(r.status));return data}
async function done(job,route){let stage='';const deadline=Date.now()+20*60*1000;
 while(['processing','cancelling'].includes(job.state)){if(Date.now()>deadline)throw Error('Real-data verification timed out');if(job.stage!==stage){stage=job.stage;console.log(job.id,stage)}await new Promise(r=>setTimeout(r,700));job=await api(route+job.id)}
 if(job.state!=='done')throw Error(job.error||job.state);return job;
}
const specs=[
 {adapter:'auto',modelId:'local/segformer_best_weights.pt',output:'overlay',outputTopic:'/d455/color',maxFrames:0},
 {adapter:'auto',modelId:'local/CrackSeg-YoloV8n-best.pt',output:'labels',outputTopic:'/nn/smoke/yolo_labels',maxFrames:1},
 {adapter:'depth-anything',modelId:'da3-small',output:'depth',outputTopic:'/nn/smoke/relative_depth',maxFrames:1},
];
const jobs=[];
for(const spec of specs){
 const previous=(await api('/api/model-nodes/runs?captureId='+encodeURIComponent(captureId))).jobs.find(j=>j.state==='done'&&j.request.topic==='/d455/color'&&Object.entries(spec).every(([k,v])=>j.request[k]===v)&&j.request.stride===1&&j.request.startSec===0&&j.request.durationSec===0);
 const job=previous||await done(await api('/api/model-nodes/runs',{captureId,topic:'/d455/color',confidence:.25,imgsz:512,stride:1,startSec:0,durationSec:0,...spec}),'/api/model-nodes/runs/');
 if(!job.result.verified?.payloadHashes)throw Error('Model output has no reopened payload proof');
 jobs.push(job);fs.writeFileSync(path.join(outDir,job.request.adapter+'-'+job.request.output+'.json'),JSON.stringify(job,null,2));
 console.log(JSON.stringify({adapter:job.request.adapter,model:job.request.modelId,frames:job.result.frameCount,coverage:job.result.coverage,device:job.report.model.device,output:job.output.id}));
}
const source=await api('/api/topics/'+captureId),replacement=jobs[0];
const woven=await done(await api('/api/weave',{kind:'topics',sources:[{id:captureId,topics:source.topics.map(t=>t.topic)},...jobs.slice(1).map(j=>({id:j.output.id,topics:[j.request.outputTopic]}))],replacements:[{runId:replacement.id,sourceId:captureId,sourceTopic:'/d455/color'}],startSec:0,durationSec:0}),'/api/jobs/');
const catalog=new Map(JSON.parse(fs.readFileSync(path.join(root,'workspace/catalog.json'),'utf8')));
const identity=m=>[String(m.logTime),String(m.publishTime),m.sequence,createHash('sha256').update(m.data).digest('hex')].join(':');
async function payloads(id,topics){const recording=await openRecording(catalog.get(id).path),rows=new Map();try{for await(const m of recording.reader.readMessages({topics})){const topic=recording.reader.channelsById.get(m.channelId).topic;if(!rows.has(topic))rows.set(topic,[]);rows.get(topic).push(identity(m))}}finally{await recording.close()}return rows}
const untouched=source.topics.map(t=>t.topic).filter(t=>t!=='/d455/color');
const before=await payloads(captureId,untouched),after=await payloads(woven.output.id);
let preserved=0;for(const [topic,messages]of before){if(JSON.stringify(messages)!==JSON.stringify(after.get(topic)))throw Error('Untouched topic differs: '+topic);preserved+=messages.length}
for(const job of jobs){const expected=(await payloads(job.output.id)).get(job.request.outputTopic);if(JSON.stringify(expected)!==JSON.stringify(after.get(job.request.outputTopic)))throw Error('Model topic differs after weave: '+job.request.outputTopic)}
const report={captureId,runs:jobs.map(j=>({id:j.id,adapter:j.request.adapter,modelId:j.request.modelId,frames:j.result.frameCount,outputTopic:j.request.outputTopic,coverage:j.result.coverage})),woven,preservedOriginalMessages:preserved,allOtherPayloadsAndClocksUnchanged:true,allModelOutputsAndClocksUnchanged:true};
fs.writeFileSync(path.join(outDir,'verification.json'),JSON.stringify(report,null,2));
console.log(JSON.stringify({verified:true,report:path.join(outDir,'verification.json'),woven:woven.output,originalMessagesPreserved:preserved}));
