import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {randomUUID,createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {setTimeout as delay} from 'node:timers/promises';
import {PROFILES,inspectPreparedDataset,snapshotReconstructionRequest} from './reconstruct-request.mjs';
import {FRONTEND} from './reconstruction.mjs';
import {createDatasetRegistry} from './reconstruction-datasets.mjs';
import {createArtifactVerifier,fileSignature,sameFileSignature} from './server-history.mjs';
import {runWorkerProcess} from './reconstruction-process.mjs';
import {inside,validateWorkerOutput} from './reconstruction-output.mjs';
import {readDatasetLicense} from './depth-model-registry.mjs';

const {runGatedStage}=await import(pathToFileURL(path.join(FRONTEND,'main/poses/gate.mjs')));
const ROOT=path.dirname(fileURLToPath(import.meta.url));
const TERMINAL=new Set(['completed','failed','cancelled','interrupted']);
const LIVE_STAGES=new Set(['preparing','preflight','uploading','training','collecting','verifying']);
const now=()=>new Date().toISOString();
const read=file=>JSON.parse(fs.readFileSync(file,'utf8'));
const digest=file=>createHash('sha256').update(fs.readFileSync(file)).digest('hex');
function atomicJSON(file,value){fs.mkdirSync(path.dirname(file),{recursive:true});fs.writeFileSync(file+'.tmp',JSON.stringify(value,null,2)+'\n');fs.renameSync(file+'.tmp',file)}
const fail=(message,status=400)=>{const e=Error(message);e.status=status;throw e};

function parseObject(result){
  try{return JSON.parse(result.stdout)}catch{}
  for(const line of result.stdout.trim().split(/\r?\n/).reverse()){try{const data=JSON.parse(line);if(data&&typeof data==='object')return data}catch{}}
  throw Error(result.tail?.slice(-1200)||'Worker did not return a JSON response');
}

export function workerFailure(result,staging){
  try{const receipt=read(path.join(staging,'result.json'));if(typeof receipt.error==='string'&&receipt.error.trim())return receipt.error.slice(-3000)}catch{}
  for(const line of (result.tail||'').trim().split(/\r?\n/).reverse()){
    try{const event=JSON.parse(line);if(typeof event.message==='string'&&['failed','interrupted','cancelled'].includes(event.stage))return event.message.slice(-3000)}catch{}
  }
  return result.tail?.trim().slice(-1500)||'CUDA worker failed';
}

export function createReconstructionService({workRoot=path.join(ROOT,'workspace'),getCapture,
  runCommand=runWorkerProcess,snapshot=snapshotReconstructionRequest,inspectDataset=inspectPreparedDataset,
  validator=validateWorkerOutput,gateRunner=runGatedStage,python=process.env.SPLAT_STUDIO_V2_PYTHON||'python3',
  driver=path.join(ROOT,'tools/reconstruct_v2_worker.py'),onChange=()=>{}}){
  const jobRoot=path.join(workRoot,'reconstruction-jobs'),trainedRoot=path.join(workRoot,'lichtfeld-test');
  const registry=createDatasetRegistry({workRoot,inspectDataset});
  const jobs=new Map(),controllers=new Map(),tasks=new Map(),verify=createArtifactVerifier({limit:512}),verifyInput=createArtifactVerifier({limit:8192});
  let stopping=false,probeCache=null,probePending=null;
  fs.mkdirSync(jobRoot,{recursive:true});fs.mkdirSync(trainedRoot,{recursive:true});
  const paths=id=>({jobDir:path.join(jobRoot,id),siteDir:path.join(trainedRoot,id),input:path.join(jobRoot,id,'input'),worker:path.join(trainedRoot,id,'.staging/train')});
  const save=job=>{atomicJSON(path.join(paths(job.id).jobDir,'job.json'),job);onChange(publicJob(job))};
  const publicJob=job=>{const {sourceSignature,workerPid,expected,requestPath,datasetDir,...value}=job;return value};
  function update(job,patch){Object.assign(job,patch,{updated:now()});save(job)}
  function line(job,text){const value=String(text).slice(-32768);job.logTail=(job.logTail+value+'\n').slice(-65536);fs.appendFileSync(path.join(paths(job.id).jobDir,'job.log'),value+'\n')}
  function current(id){const job=jobs.get(id);if(!job)fail('Unknown reconstruction job',404);return job}
  function blocked(){return [...jobs.values()].find(job=>!TERMINAL.has(job.state)||job.cleanupPending)}
  for(const dir of fs.readdirSync(jobRoot,{withFileTypes:true})){
    if(!dir.isDirectory()||!/^v2-[a-f0-9-]{36}$/.test(dir.name))continue;
    try{const job=read(path.join(jobRoot,dir.name,'job.json'));if(job.id!==dir.name)continue;
      if(!TERMINAL.has(job.state)){Object.assign(job,{state:'interrupted',stage:'Server stopped before completion',cleanupPending:!!job.workerPid||fs.existsSync(paths(job.id).worker),error:'Previous worker ownership must be reconciled before another run',finished:now()});save(job)}
      jobs.set(job.id,job);
    }catch{}
  }

  async function capabilities({fresh=false}={}){
    if(!fresh&&probeCache&&Date.now()-probeCache.at<30_000)return probeCache.value;
    if(probePending)return probePending;
    probePending=(async()=>{
      let target;
      try{
        const result=await runCommand(python,[driver,'capabilities','--target','scanstation2'],{timeoutMs:40_000,graceMs:2000});
        const data=parseObject(result);
        if(result.code!==0&&data.available!==false)throw Error(data.reason||result.tail||'Worker capability probe failed');
        target={...data,id:'scanstation2',label:data.label||'RTX 2080 · scanstation2'};
        if(target.available&&(!target.jobKinds?.includes('reconstruct_v2')||target.profileId!=='lichtfeld-v0.5.3-windows-cuda'))throw Error('Worker does not advertise the pinned reconstruct_v2 profile');
      }catch(error){target={id:'scanstation2',label:'RTX 2080 · scanstation2',available:false,reason:error.message,jobKinds:[],profileId:'lichtfeld-v0.5.3-windows-cuda'}}
      const value={targets:[target,{id:'l4',label:'L4 · planned worker',available:false,reason:'reconstruct_v2 is not deployed on the L4 target',jobKinds:[]}],profiles:Object.values(PROFILES)};
      probeCache={at:Date.now(),value};return value;
    })();
    try{return await probePending}finally{probePending=null}
  }
  function requestExpected(job,prepared){
    const r=prepared.request;
    return {requestHash:prepared.requestHash,profileId:r.profileId,binarySha256:r.trainer.binarySha256,
      ...r.options,optimizationConfig:r.trainer.optimizationConfig,trainFrames:r.dataset.evaluation.train.length,heldoutFrames:r.dataset.evaluation.heldout.length,datasetDir:prepared.datasetDir};
  }
  function verifyInputs(job){
    if(digest(job.requestPath)!==job.requestHash)throw Error('Immutable request changed during execution');
    const request=read(job.requestPath),capture=getCapture(job.captureId);
    if(!sameFileSignature(fileSignature(capture.path),job.sourceSignature))throw Error('Capture changed during execution');
    for(const item of request.dataset.inventory)verifyInput(inside(job.datasetDir,item.path),item);
    const config=inside(path.dirname(job.requestPath),request.trainer.optimizationConfigPath);
    if(digest(config)!==request.trainer.optimizationConfigSha256)throw Error('Pinned optimization configuration changed');
    return request;
  }
  function validateInstalled(job){
    if(!fs.existsSync(path.join(paths(job.id).siteDir,'.train.done')))throw Error('Training completion sentinel is missing');
    verifyInputs(job);
    return validator({root:paths(job.id).siteDir,expected:job.expected,verify});
  }
  function get(id){const job=current(id);if(job.state==='completed'){try{validateInstalled(job)}catch(error){update(job,{state:'failed',stage:'Saved output validation failed',error:error.message})}}return publicJob(job)}
  function list(captureId){return [...jobs.values()].filter(j=>j.captureId===captureId).sort((a,b)=>b.started.localeCompare(a.started)).map(j=>get(j.id))}

  async function execute(job,preparedDataset,controller){
    const signal=controller.signal,p=paths(job.id);let remoteStarted=false;
    try{
      update(job,{state:'preflight',stage:'Checking the pinned CUDA worker'});
      const target=(await capabilities({fresh:true})).targets.find(t=>t.id===job.targetId);signal.throwIfAborted();
      if(!target?.available)throw Error(target?.reason||'CUDA worker is unavailable');
      update(job,{state:'preparing',stage:'Hashing capture and snapshotting training inputs'});
      const prepared=await snapshot({capture:getCapture(job.captureId),datasetDir:preparedDataset.datasetDir,outDir:p.input,profileId:job.profileId,options:job.options});
      signal.throwIfAborted();
      job.requestHash=prepared.requestHash;job.requestPath=prepared.requestPath;job.datasetDir=prepared.datasetDir;job.expected=requestExpected(job,prepared);job.options=prepared.request.options;
      save(job);await verifyInputs(job);signal.throwIfAborted();
      const installed=await gateRunner({siteDir:p.siteDir,stage:'train',signal,
        compute:async({staging})=>{
          update(job,{state:'uploading',stage:'Sending the verified request to the CUDA worker'});remoteStarted=true;
          const result=await runCommand(python,[driver,'execute','--request',job.requestPath,'--request-sha256',job.requestHash,'--target',job.targetId,'--out',staging],{
            signal,timeoutMs:1_320_000,graceMs:45_000,onSpawn:pid=>{job.workerPid=pid;save(job)},
            onLine:text=>line(job,text),onEvent:event=>{
              if(signal.aborted)return;
              const state=LIVE_STAGES.has(event.stage)?event.stage:job.state;
              const patch={state,stage:String(event.message||event.stage||job.stage).slice(0,2000)};
              if(Number.isFinite(event.progress))patch.progress=Math.max(0,Math.min(.9,event.progress));
              for(const key of ['iteration','total'])if(Number.isFinite(event[key]))patch[key]=event[key];
              update(job,patch);
            }});
          job.workerPid=null;save(job);
          if(result.aborting||signal.aborted)throw Error('CUDA job cancellation requested');
          if(result.localCleanupConfirmed===false)throw Error('Local worker subprocess cleanup was not confirmed');
          if(result.code!==0)throw Error(workerFailure(result,staging));
          return {staging};
        },
        gate:async({staging})=>{update(job,{state:'verifying',stage:'Verifying final checkpoint, evaluation, and artifact bytes',progress:.92});await verifyInputs(job);return validator({root:staging,expected:job.expected,verify})},
        install:async({staging})=>{
          signal.throwIfAborted();const gate=validator({root:staging,expected:job.expected,verify});
          const request=read(job.requestPath),report={...gate.report,sourceDataset:job.datasetDir,runId:job.id,
            initializationLabel:request.dataset.initialization?.label,
            scaleStatus:request.dataset.scale?.units==='meters'&&request.dataset.scale?.source!=='none'?'metric':'relative',
            orchestrationSources:job.orchestrationSources,
            qualityStatus:gate.report.qualityStatus||'review-required',executionGate:{pass:true,reason:gate.reason,metrics:gate.metrics}};
          fs.renameSync(path.join(staging,'artifacts'),path.join(p.siteDir,'artifacts'));
          for(const name of ['result.json','REPORT.md','worker-state.json','control.json','remote-completion.json','remote-ownership.json','artifact-inventory.json']){const from=path.join(staging,name);if(fs.existsSync(from)&&fs.lstatSync(from).isFile())fs.renameSync(from,path.join(p.siteDir,name))}
          // Verify from the final paths before publishing report.json or sentinel.
          validator({root:p.siteDir,expected:job.expected,report,verify});signal.throwIfAborted();
          atomicJSON(path.join(p.siteDir,'report.json'),report);return ['artifacts','report.json'];
        }});
      validateInstalled(job);
      update(job,{state:'completed',stage:'Verified output ready · scene quality requires review',progress:1,cleanupPending:false,finished:now(),result:{runId:job.id,gate:installed.gate.metrics,qualityStatus:read(path.join(p.siteDir,'report.json')).qualityStatus}});
    }catch(error){
      let cleanup=!remoteStarted;
      const resultFile=[path.join(p.worker,'result.json'),path.join(p.siteDir,'result.json')].find(file=>fs.existsSync(file));
      if(resultFile){try{cleanup=read(resultFile).remoteCleanup?.confirmed===true}catch{}}
      const state=signal.aborted?(cleanup?'cancelled':'interrupted'):'failed';
      fs.rmSync(path.join(p.siteDir,'.train.done'),{force:true});
      update(job,{state,stage:signal.aborted?'Cancellation stopped output installation':'Reconstruction failed',error:error.message,cleanupPending:!cleanup,finished:now()});
    }finally{controllers.delete(job.id);tasks.delete(job.id);probeCache=null}
    return publicJob(job);
  }

  async function submit(spec){
    if(stopping)fail('Server is shutting down',503);
    if(!spec||Object.keys(spec).some(k=>!['id','datasetId','targetId','profileId','options'].includes(k)))fail('Unknown reconstruction request field');
    if(spec.targetId!=='scanstation2'||spec.profileId!=='lichtfeld-v0.5.3-windows-cuda')fail('Choose the verified CUDA target/profile');
    const options={iterations:7000,maxGaussians:500000,...spec.options};
    if(!spec.options||typeof spec.options!=='object'||Array.isArray(spec.options)||Object.keys(spec.options).some(k=>!['iterations','maxGaussians'].includes(k))||!Number.isInteger(options.iterations)||options.iterations<1||options.iterations>7000||!Number.isInteger(options.maxGaussians)||options.maxGaussians<50000||options.maxGaussians>1500000)fail('Invalid bounded RGB training options');
    if(blocked())fail('Another reconstruction is active or still needs remote cleanup',409);
    const capture=getCapture(spec.id),dataset=await registry.resolve(capture,spec.datasetId);
    if(stopping)fail('Server is shutting down',503);
    if(blocked())fail('Another reconstruction started while the dataset was being checked',409);
    // A prepared dataset built from research-only depth keeps that licence on the run (depth-license.json beside dataset/).
    const datasetLicense=typeof dataset?.datasetDir==='string'?readDatasetLicense(path.dirname(dataset.datasetDir)):null;
    const id='v2-'+randomUUID(),job={id,captureId:capture.id,captureName:capture.name,datasetId:spec.datasetId,targetId:spec.targetId,profileId:spec.profileId,options,...(datasetLicense||{}),
      orchestrationSources:['reconstruction-service.mjs','reconstruction-output.mjs','reconstruction-process.mjs','reconstruct-request.mjs','tools/reconstruct_v2_worker.py','tools/reconstruct_v2_remote.ps1','tools/reconstruct_v2_job.cs'].map(name=>({path:name,sha256:digest(path.join(ROOT,name))})),
      state:'queued',stage:'Request queued',progress:null,logTail:'',cleanupPending:false,sourceSignature:fileSignature(capture.path),started:now()};
    for(const source of job.orchestrationSources){
      const bytes=fs.readFileSync(path.join(ROOT,source.path));
      if(createHash('sha256').update(bytes).digest('hex')!==source.sha256)fail('Worker implementation changed while submitting; retry');
      const destination=path.join(paths(id).jobDir,'runtime-sources',source.path);
      fs.mkdirSync(path.dirname(destination),{recursive:true});fs.writeFileSync(destination,bytes,{flag:'wx',mode:0o444});
    }
    jobs.set(id,job);save(job);const controller=new AbortController();controllers.set(id,controller);
    const task=Promise.resolve().then(()=>execute(job,dataset,controller));tasks.set(id,task);task.catch(error=>{update(job,{state:'failed',error:error.message,cleanupPending:true,finished:now()});controllers.delete(id);tasks.delete(id)});
    return publicJob(job);
  }

  async function stopOrphan(job){
    if(!job.workerPid||process.platform==='win32')return;
    const owned=()=>{try{const command=execFileSync('ps',['-p',String(job.workerPid),'-o','command='],{encoding:'utf8',stdio:['ignore','pipe','ignore']});return command.includes(driver)&&command.includes(paths(job.id).worker)}catch{return false}};
    if(!owned())return;
    process.kill(job.workerPid,'SIGTERM');
    const deadline=Date.now()+45_000;while(Date.now()<deadline&&owned())await delay(250);
    if(owned())try{process.kill(-job.workerPid,'SIGKILL')}catch{}
    job.workerPid=null;save(job);
  }
  async function reconcile(job){
    const controller=new AbortController();controllers.set(job.id,controller);update(job,{state:'cancelling',stage:'Confirming that the owned remote process has stopped'});
    try{
      await stopOrphan(job);
      const result=await runCommand(python,[driver,'cancel','--out',paths(job.id).worker],{signal:controller.signal,timeoutMs:60_000,graceMs:5000,onLine:text=>line(job,text)});
      const data=parseObject(result),confirmed=data.remoteCleanup?.confirmed===true||data.confirmed===true;
      if(result.code!==0||!confirmed)throw Error(data.reason||data.error||'Remote cleanup is still unconfirmed');
      update(job,{state:'cancelled',stage:'Owned worker stopped; no output installed',cleanupPending:false,finished:now()});
    }catch(error){update(job,{state:'interrupted',stage:'Remote cleanup needs retry',cleanupPending:true,error:error.message,finished:now()})}
    finally{controllers.delete(job.id);tasks.delete(job.id);probeCache=null}
    return publicJob(job);
  }
  function cancel(id){
    const job=current(id),controller=controllers.get(id);
    if(controller){update(job,{state:'cancelling',stage:'Stopping this job’s CUDA process',cleanupPending:true});controller.abort(Error('Cancelled by user'));return publicJob(job)}
    if(job.cleanupPending){const task=Promise.resolve().then(()=>reconcile(job));tasks.set(id,task);return {...publicJob(job),state:'cancelling'}}
    fail('This reconstruction is not running',409);
  }
  function reconcileInterrupted(){for(const job of jobs.values())if(job.cleanupPending&&!tasks.has(job.id)){const task=Promise.resolve().then(()=>reconcile(job));tasks.set(job.id,task)} }
  return {capabilities,listDatasets:capture=>registry.list(capture),submit,get,list,cancel,reconcileInterrupted,controllers,tasks,
    validateOutput:id=>{const job=current(id);if(job.state!=='completed')throw Error('V2 reconstruction has not completed');return validateInstalled(job)},
    managedGroup:{label:'CUDA reconstruction',controllers,tasks,timeoutMs:120_000},
    stopAccepting:()=>{stopping=true},get busy(){return !!blocked()}};
}
