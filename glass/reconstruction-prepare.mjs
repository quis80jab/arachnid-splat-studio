import fs from 'node:fs';
import path from 'node:path';
import {randomUUID} from 'node:crypto';
import {recoverPose} from './recover-pose.mjs';
import {recoverWithExistingPoses} from './recorded-pose-recovery.mjs';
import {prepareRecoveredDataset} from './reconstruction.mjs';
import {inspectPreparedDataset} from './reconstruct-request.mjs';
import {fileSignature,sameFileSignature} from './server-history.mjs';

const active=new Set(['queued','preparing']);
const failure=(message,status=400)=>Object.assign(Error(message),{status});
const write=(file,value)=>{fs.mkdirSync(path.dirname(file),{recursive:true});fs.writeFileSync(file+'.tmp',JSON.stringify(value,null,2)+'\n');fs.renameSync(file+'.tmp',file)};

export function createPreparationService({workRoot,getCapture,getRecovery=()=>null,
  recover=recoverPose,recoverExisting=recoverWithExistingPoses,prepare=prepareRecoveredDataset,inspect=inspectPreparedDataset,
  onRecovery=()=>{},isBusy=()=>false,now=()=>new Date().toISOString()}={}){
  const root=path.join(workRoot,'preparation-jobs'),jobs=new Map(),controllers=new Map(),tasks=new Map();
  let stopping=false;
  fs.mkdirSync(root,{recursive:true});
  const persist=job=>write(path.join(root,job.id+'.json'),job);
  for(const name of fs.readdirSync(root)){
    if(!/^[a-f0-9-]{36}\.json$/.test(name))continue;
    try{
      const job=JSON.parse(fs.readFileSync(path.join(root,name)));
      if(job.id+'.json'!==name)continue;
      if(active.has(job.state)){Object.assign(job,{state:'interrupted',stage:'Preparation interrupted by restart',error:'Run Prepare dataset again to start a fresh attempt.',finished:now()});persist(job)}
      jobs.set(job.id,job);
    }catch{}
  }
  const copy=job=>JSON.parse(JSON.stringify(job));
  const get=id=>{const job=jobs.get(id);if(!job)throw failure('Unknown dataset preparation job',404);return copy(job)};
  const list=captureId=>[...jobs.values()].filter(j=>j.captureId===captureId).sort((a,b)=>b.started.localeCompare(a.started)).slice(0,30).map(copy);
  const progress=(job,p)=>{
    if(p.stage)job.stage=String(p.stage);
    const line=p.message||p.stage;if(line)job.logTail=(job.logTail+line+'\n').slice(-12000);
    persist(job);
  };
  function submit(spec){
    if(stopping)throw failure('Server is shutting down',503);
    if([...jobs.values()].some(j=>active.has(j.state))||isBusy())throw failure('Wait for the current preparation or processing job to finish',409);
    if(!spec||typeof spec!=='object'||Array.isArray(spec)||Object.keys(spec).some(k=>!['id','topic','maxFrames','poseSource'].includes(k)))throw failure('Expected a capture, color topic, frame limit and optional pose source');
    if(typeof spec.topic!=='string'||!spec.topic||spec.topic.length>1024)throw failure('Choose a color topic');
    const maxFrames=spec.maxFrames??32;
    if(!Number.isInteger(maxFrames)||maxFrames<8||maxFrames>400)throw failure('Choose 8–400 frames for dataset preparation');
    const capture={...getCapture(spec.id)};
    if(!['mcap','bag'].includes(capture.kind))throw failure('Choose an MCAP or rosbag recording');
    let poseSource=null,poseCapture=null,poseSignature=null;
    if(spec.poseSource!=null){
      const ps=spec.poseSource;
      if(typeof ps!=='object'||Array.isArray(ps)||typeof ps.captureId!=='string'||!ps.captureId||typeof ps.topic!=='string'||!ps.topic.startsWith('/')||Object.keys(ps).some(k=>!['captureId','topic'].includes(k)))throw failure('Pose source needs a captureId and an absolute pose topic');
      if(typeof recoverExisting!=='function')throw failure('Existing-pose preparation is not available',500);
      poseCapture={...getCapture(ps.captureId)};
      if(!['mcap','bag'].includes(poseCapture.kind))throw failure('Choose an MCAP or rosbag pose recording');
      poseSignature=fileSignature(poseCapture.path);poseSource={captureId:poseCapture.id,topic:ps.topic};
    }
    const signature=fileSignature(capture.path),stat=fs.statSync(capture.path),id=randomUUID(),controller=new AbortController();
    const job={id,captureId:capture.id,topic:spec.topic,maxFrames,poseSource,sourceSignature:signature,
      state:'queued',stage:'Dataset preparation queued',logTail:'',started:now()};
    jobs.set(id,job);controllers.set(id,controller);persist(job);
    const signal=controller.signal,check=()=>{signal.throwIfAborted();if(!sameFileSignature(fileSignature(capture.path),signature))throw Error('Capture changed during preparation; import it again and retry');if(poseCapture&&!sameFileSignature(fileSignature(poseCapture.path),poseSignature))throw Error('Pose source changed during preparation; import it again and retry')};
    const task=Promise.resolve().then(async()=>{
      const outDir=path.join(workRoot,'reconstruction',id);
      try{
        check();job.state='preparing';progress(job,{stage:'Checking color frames and existing poses'});
        let recovery,provenance;
        if(poseSource){
          const dir=path.join(workRoot,'recovery',id);
          progress(job,{stage:'Building dataset from existing recorded poses'});
          const result=await recoverExisting({file:capture.path,kind:capture.kind,topic:spec.topic,dir,maxFrames,
            poseSource:{file:poseCapture.path,kind:poseCapture.kind,topic:poseSource.topic},signal,onProgress:p=>progress(job,p)});
          check();
          if(!result?.gate?.pass)throw Error('Existing-pose preparation did not pass its gate');
          recovery={id,state:'done',stage:'verified',sourceId:capture.id,sourceTopic:spec.topic,maxFrames,result,finished:now(),
            poseSource,pose_source:result.pose_source,scale_source:result.scale_source};
          write(path.join(dir,'result.json'),recovery);
          provenance={pose_source:result.pose_source,scale_source:'none'};
        }else{
          recovery=getRecovery(capture.id,spec.topic);
          if(recovery&&recovery.maxFrames!==maxFrames)recovery=null;
          if(!recovery){
            const dir=path.join(workRoot,'recovery',id);
            const result=await recover({file:capture.path,kind:capture.kind,topic:spec.topic,dir,maxFrames,signal,onProgress:p=>progress(job,p)});
            check();
            if(!result?.gate?.pass)throw Error('Pose recovery did not pass its gate');
            recovery={id,state:'done',stage:'verified',sourceId:capture.id,sourceTopic:spec.topic,maxFrames,
              sourceSignature:`${stat.size}:${stat.mtimeMs}`,fileSignature:signature,result,finished:now()};
            write(path.join(dir,'result.json'),recovery);onRecovery(recovery,capture);
          }
          provenance={pose_source:'colmap-tuned',scale_source:'none'};
        }
        check();progress(job,{stage:'Building LichtFeld dataset from verified poses'});
        const source={id:capture.id,name:capture.name,format:capture.kind,topic:spec.topic,bytes:stat.size,mtimeMs:stat.mtimeMs,fileSignature:signature,recoveryId:recovery.id,
          clockSource:capture.kind==='bag'?'rosbag.recordTime':'mcap.logTime',
          publishTimeSource:capture.kind==='bag'?'derived-from-recordTime; original publish time not recorded':'mcap.publishTime'};
        const prepared=await prepare({recoveryDir:path.dirname(recovery.result.out),outDir,source,mode:'rgb-baseline',provenance});
        check();progress(job,{stage:'Checking dataset images, calibration and training split'});
        const dataset=await inspect(prepared.dataset);check();
        job.result={datasetId:'prepared:'+id,dataset:{frames:dataset.frames,trainFrames:dataset.trainFrames,heldoutFrames:dataset.heldoutFrames,points:dataset.summary?.points3D??dataset.points,scaleSource:dataset.scaleSource},recoveryId:recovery.id,gate:recovery.result.gate};
        job.state='completed';progress(job,{stage:'Dataset ready · choose Run LichtFeld to train'});
      }catch(error){
        // Only this attempt's fresh dataset is removed. Existing good datasets
        // and the original recording are never modified on failure or cancel.
        fs.rmSync(outDir,{recursive:true,force:true});fs.rmSync(outDir+'.part',{recursive:true,force:true});
        job.state=signal.aborted?'cancelled':'failed';job.error=signal.aborted?'Dataset preparation cancelled':error.message;
        progress(job,{stage:job.error});
      }finally{
        job.finished=now();persist(job);controllers.delete(id);tasks.delete(id);
      }
    });
    tasks.set(id,task);task.catch(error=>console.error('Could not persist preparation job:',error.message));return copy(job);
  }
  function cancel(id){const job=jobs.get(id);if(!job)throw failure('Unknown dataset preparation job',404);const controller=controllers.get(id);if(!controller)throw failure('Dataset preparation is not running',409);controller.abort(Error('Dataset preparation cancelled'));progress(job,{stage:'Cancelling dataset preparation'});return copy(job)}
  return {submit,get,list,cancel,controllers,tasks,stopAccepting:()=>{stopping=true},get busy(){return [...jobs.values()].some(j=>active.has(j.state))},
    managedGroup:{label:'Dataset preparation',controllers,tasks,timeoutMs:8000}};
}
