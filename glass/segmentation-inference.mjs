import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash,randomUUID} from 'node:crypto';
import {spawn} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {fileSignature,sameFileSignature} from './server-history.mjs';
import {openRecording} from './weave.mjs';
import {readBagIndex} from './bag-review.mjs';
import {PNG} from 'pngjs';
const TOOL=fileURLToPath(new URL('./tools/segmentation_runtime.py',import.meta.url));
export const FRAME_BYTES_LIMIT=32*1024**2;
const fail=(message,status=400)=>Object.assign(Error(message),{status});
const sha=data=>createHash('sha256').update(data).digest('hex');
async function fileHash(file){const h=createHash('sha256');for await(const data of fs.createReadStream(file))h.update(data);return h.digest('hex')}
export function imageDimensions(bytes){
  if(!Buffer.isBuffer(bytes)||bytes.length<33||bytes.length>FRAME_BYTES_LIMIT||!bytes.subarray(0,8).equals(Buffer.from([137,80,78,71,13,10,26,10])))throw fail('Send a non-empty PNG frame (up to 32 MB)');
  const width=bytes.readUInt32BE(16),height=bytes.readUInt32BE(20);
  if(width<1||height<1||width*height>16_777_216)throw fail('Frame exceeds the 16 megapixel limit');
  const png=PNG.sync.read(bytes,{checkCRC:true});return {width:png.width,height:png.height};
}
export function frameSpec(spec){
  if(!spec||typeof spec.modelId!=='string'||!spec.modelId||typeof spec.captureId!=='string'||!spec.captureId)throw fail('Choose a registered model and recording');
  if(typeof spec.topic!=='string'||!spec.topic.startsWith('/')||spec.topic.length>1000)throw fail('Choose an image topic');
  if(!Number.isSafeInteger(spec.frameIndex)||spec.frameIndex<0||!/^\d{1,22}$/.test(spec.timestampNs||''))throw fail('A precise frame index and capture timestamp are required');
  const confidence=Number(spec.confidence),imgsz=Number(spec.imgsz||512);
  if(!Number.isFinite(confidence)||confidence<0.05||confidence>0.95)throw fail('Confidence must be between 0.05 and 0.95');
  if(![256,384,512,640,768,1024].includes(imgsz))throw fail('Choose a supported inference size');
  return {captureId:spec.captureId,topic:spec.topic,frameIndex:spec.frameIndex,timestampNs:spec.timestampNs,modelId:spec.modelId,modelMtime:spec.modelMtime||null,confidence,imgsz};
}
export function spawnFrameTool(args,{signal,env=process.env,onProgress=()=>{}}={}){
  return new Promise((resolve,reject)=>{
    signal?.throwIfAborted();
    const python=env.SPLAT_STUDIO_SEGMENT_PYTHON||path.join(os.homedir(),'.venvs/crackseg/bin/python');
    const child=spawn(python,[TOOL,...args],{env:{...process.env,...env,PYTHONUNBUFFERED:'1',OMP_NUM_THREADS:'2',MKL_NUM_THREADS:'2'},detached:process.platform!=='win32',stdio:['ignore','pipe','pipe']});
    let tail='',pending='',killTimer,timedOut=false;
    const kill=sig=>{try{process.platform==='win32'?child.kill(sig):process.kill(-child.pid,sig)}catch{try{child.kill(sig)}catch{}}};
    const stop=()=>{kill('SIGTERM');killTimer??=setTimeout(()=>kill('SIGKILL'),2000)};
    const deadline=setTimeout(()=>{timedOut=true;stop()},180000);
    signal?.addEventListener('abort',stop,{once:true});
    child.stdout.on('data',b=>{pending+=b;const lines=pending.split(/\r?\n/);pending=lines.pop().slice(-65536);for(const line of lines){try{onProgress(JSON.parse(line))}catch{}}});
    child.stderr.on('data',b=>{tail=(tail+b).slice(-8192)});
    const cleanup=()=>{clearTimeout(deadline);clearTimeout(killTimer);signal?.removeEventListener('abort',stop)};
    child.on('error',error=>{cleanup();reject(error)});
    child.on('close',code=>{cleanup();if(signal?.aborted)return reject(signal.reason||Error('Cancelled'));if(timedOut)return reject(Error('Frame inference exceeded three minutes'));if(code!==0)return reject(Error(tail.trim()||`Segmentation exited ${code}`));resolve()});
  });
}
export async function frameSourceIdentity(capture,spec){
  // The MCAP browser reader uses Number nanoseconds. Resolve its rounded clock
  // against the indexed recording; preserve the original u64 in the result.
  const displayed=BigInt(spec.timestampNs),tolerance=4096n;
  if(capture.kind==='bag'){
    const bag=await readBagIndex(capture.path),channel=bag.channels.find(c=>c.topic===spec.topic),entry=bag.timelines.find(([id])=>id===channel?.id)?.[1]?.[spec.frameIndex];
    if(!entry)throw Error('Source frame is absent from the bag index');
    const delta=BigInt(entry.t)-displayed;if(delta>tolerance||delta< -tolerance)throw Error('Displayed frame clock does not match the bag index');
    return {timestampNs:String(entry.t),timestampSource:'ROS bag index'};
  }
  const source=await openRecording(capture.path);let best=null,gap=tolerance+1n,ambiguous=false;
  try{for await(const m of source.reader.readMessages({topics:[spec.topic],startTime:displayed>tolerance?displayed-tolerance:0n,endTime:displayed+tolerance})){
    const d=m.logTime>displayed?m.logTime-displayed:displayed-m.logTime;
    if(d<gap){best=m;gap=d;ambiguous=false}else if(d===gap&&best?.logTime!==m.logTime)ambiguous=true;
  }}finally{await source.close()}
  if(!best||ambiguous)throw Error('Displayed frame clock cannot be resolved against the MCAP index');
  return {timestampNs:String(best.logTime),timestampSource:'MCAP logTime'};
}
export function createFrameInference({workRoot,models,getCapture,env=process.env,run=spawnFrameTool,resolveFrame=frameSourceIdentity}){
  const root=path.join(workRoot,'segmentation-runs'),jobs=new Map(),tasks=new Map(),controllers=new Map();let accepting=true;
  fs.mkdirSync(root,{recursive:true});
  const persist=job=>{const target=path.join(root,job.id,'job.json');fs.writeFileSync(target+'.tmp',JSON.stringify(job,null,2));fs.renameSync(target+'.tmp',target)};
  function get(id){
    if(!/^[a-f0-9-]{36}$/.test(id||''))throw fail('Unknown segmentation run',404);
    if(jobs.has(id))return jobs.get(id);
    const file=path.join(root,id,'job.json');if(!fs.existsSync(file))throw fail('Unknown segmentation run',404);
    const job=JSON.parse(fs.readFileSync(file));
    if(job.state==='processing'){job.state='failed';job.error='Studio restarted before this inference completed';job.finished=new Date().toISOString();persist(job)}
    jobs.set(id,job);return job;
  }
  function submit(raw,bytes){
    if(!accepting)throw fail('Studio is shutting down',503);
    if(tasks.size)throw fail('A frame is already processing. Wait or cancel it first.',409);
    const spec=frameSpec(raw),dimensions=imageDimensions(bytes),capture=getCapture(spec.captureId),entry=models.resolve(spec.modelId);
    if(!['bag','mcap'].includes(capture.kind))throw fail('Choose a frame from an MCAP or rosbag recording');
    if(spec.modelMtime&&spec.modelMtime!==entry.mtime)throw fail('Model changed on disk. Refresh the model picker.',409);
    const before=fs.statSync(entry.path),captureSignature=fileSignature(capture.path),id=randomUUID(),dir=path.join(root,id),controller=new AbortController();
    fs.mkdirSync(dir);fs.writeFileSync(path.join(dir,'input.png'),bytes);
    const job={id,state:'processing',stage:'Loading model',started:new Date().toISOString(),request:spec,
      input:{...dimensions,sha256:sha(bytes),captureSignature,source:'Browser-decoded native frame PNG'},model:{id:entry.id,name:entry.name,mtime:entry.mtime,bytes:entry.bytes}};
    jobs.set(id,job);controllers.set(id,controller);persist(job);
    const task=Promise.resolve().then(async()=>{
      try{
        Object.assign(job.input,await resolveFrame(capture,spec));controller.signal.throwIfAborted();
        job.model.sha256=await fileHash(entry.path);controller.signal.throwIfAborted();
        await run(['infer','--weights',entry.path,'--image',path.join(dir,'input.png'),'--out',dir,'--conf',String(spec.confidence),'--imgsz',String(spec.imgsz)],{signal:controller.signal,env,onProgress:p=>{job.stage=p.stage||p.event||job.stage}});
        controller.signal.throwIfAborted();const after=fs.statSync(entry.path);
        if(before.size!==after.size||before.mtimeMs!==after.mtimeMs||await fileHash(entry.path)!==job.model.sha256)throw Error('Model changed while this frame was processing');
        if(!sameFileSignature(fileSignature(capture.path),captureSignature))throw Error('Capture changed while this frame was processing');
        const report=JSON.parse(fs.readFileSync(path.join(dir,'result.json')));
        if(report.width!==dimensions.width||report.height!==dimensions.height)throw Error('Segmentation report has mismatched image dimensions');
        for(const name of ['overlay.png','mask.png','labels.png']){const shape=imageDimensions(fs.readFileSync(path.join(dir,name)));if(shape.width!==dimensions.width||shape.height!==dimensions.height)throw Error(`Segmentation ${name} does not match its source frame`)}
        controller.signal.throwIfAborted();
        Object.assign(job,{state:'done',stage:'Rendered',report,artifacts:Object.fromEntries(['input.png','overlay.png','mask.png','labels.png'].map(name=>[name,`/api/segmentation/runs/${id}/${name}`]))});
      }catch(error){Object.assign(job,{state:controller.signal.aborted?'cancelled':'failed',error:error.message,stage:controller.signal.aborted?'Cancelled':'Failed'})}
      finally{job.finished=new Date().toISOString();try{persist(job)}finally{tasks.delete(id);controllers.delete(id)}}
    });
    tasks.set(id,task);return job;
  }
  function cancel(id){const job=get(id);controllers.get(id)?.abort(Error('Frame inference cancelled'));return job}
  function artifact(id,name){const job=get(id);if(job.state!=='done')throw fail('This frame has no completed result',409);if(!['input.png','overlay.png','mask.png','labels.png','result.json'].includes(name))throw fail('Unknown artifact',404);return path.join(root,id,name)}
  return {submit,get,cancel,artifact,stopAccepting:()=>{accepting=false},managedGroup:{label:'Segmentation',tasks,controllers,timeoutMs:6000}};
}
