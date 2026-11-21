// Job lifecycle around the CUDA reference trainer (cuda-trainer.mjs): persist,
// progress, cancel — mirroring createPreparationService. It is the "run path"
// for the scanstation2 reference backend and is additive: the strict Python
// reconstruct_v2 service is untouched. Dataset resolution is injected so the
// server can map a prepared preparation job to its on-disk COLMAP dataset.
import fs from 'node:fs';
import path from 'node:path';
import {randomUUID} from 'node:crypto';
import {createCudaTrainer,cudaTrainerConfigFromEnv} from './cuda-trainer.mjs';

const ACTIVE=new Set(['queued','preflight','preparing','uploading','training','collecting','verifying']);
const failure=(message,status=400)=>Object.assign(Error(message),{status});

export function createCudaReconstructionService({workRoot,
  trainer=createCudaTrainer(cudaTrainerConfigFromEnv()),resolveDataset,
  now=()=>new Date().toISOString(),onChange=()=>{}}={}){
  if(typeof workRoot!=='string'||!path.isAbsolute(workRoot))throw failure('An absolute workRoot is required',500);
  if(typeof resolveDataset!=='function')throw failure('resolveDataset must be a function',500);
  const root=path.join(workRoot,'cuda-reconstruction-jobs'),outRoot=path.join(workRoot,'cuda-reconstruction');
  fs.mkdirSync(root,{recursive:true});fs.mkdirSync(outRoot,{recursive:true});
  const jobs=new Map(),controllers=new Map(),tasks=new Map();let stopping=false;
  const copy=job=>JSON.parse(JSON.stringify(job));
  const persist=job=>{const f=path.join(root,job.id+'.json');fs.writeFileSync(f+'.tmp',JSON.stringify(job,null,2)+'\n');fs.renameSync(f+'.tmp',f);try{onChange(copy(job))}catch{}};
  for(const name of fs.readdirSync(root)){
    if(!/^cuda-[a-f0-9-]{36}\.json$/.test(name))continue;
    try{const job=JSON.parse(fs.readFileSync(path.join(root,name)));if(job.id+'.json'!==name)continue;
      if(ACTIVE.has(job.state)){Object.assign(job,{state:'interrupted',stage:'Server stopped during CUDA training; the remote run may still be finishing on scanstation2',error:'Check the host run directory before retrying',finished:now()});persist(job)}
      jobs.set(job.id,job);}catch{}
  }
  const get=id=>{const j=jobs.get(id);if(!j)throw failure('Unknown CUDA reconstruction job',404);return copy(j)};
  const list=captureId=>[...jobs.values()].filter(j=>!captureId||j.captureId===captureId).sort((a,b)=>b.started.localeCompare(a.started)).slice(0,50).map(copy);
  const blocked=()=>[...jobs.values()].some(j=>ACTIVE.has(j.state));
  async function capabilities(opts){const cap=await trainer.probe(opts);return {backend:'scanstation2-ref',targets:[cap]}}

  function submit(spec){
    if(stopping)throw failure('Server is shutting down',503);
    if(blocked())throw failure('A CUDA reconstruction is already running; wait for it to finish',409);
    if(!spec||typeof spec!=='object'||Array.isArray(spec))throw failure('Expected a CUDA reconstruction spec');
    const strategy=spec.strategy??'mrnf',iterations=spec.iterations??7000;
    if(!['mcmc','mrnf','igs+'].includes(strategy))throw failure('strategy must be mcmc, mrnf or igs+');
    if(!Number.isInteger(iterations)||iterations<1||iterations>200000)throw failure('iterations must be an integer in 1..200000');
    const resolved=resolveDataset(spec);
    if(!resolved||typeof resolved.datasetDir!=='string'||!path.isAbsolute(resolved.datasetDir))throw failure('Could not resolve a prepared dataset directory',404);
    const id='cuda-'+randomUUID(),outDir=path.join(outRoot,id),controller=new AbortController();
    const job={id,captureId:resolved.captureId??null,datasetId:resolved.datasetId??null,strategy,iterations,seed:spec.seed??null,
      // Datasets built from research-only depth (Depth Pro 2) keep that licence on the splat run.
      ...(resolved.license?{license:resolved.license,researchOnly:!!resolved.researchOnly,licenseNotice:resolved.licenseNotice??null,licenseSources:resolved.licenseSources??[]}:{}),
      state:'queued',stage:'CUDA reconstruction queued',progress:null,logTail:'',started:now()};
    jobs.set(id,job);controllers.set(id,controller);persist(job);
    const task=Promise.resolve().then(async()=>{
      try{
        const res=await trainer.train({runId:id,datasetDir:resolved.datasetDir,outDir,strategy,iterations,seed:job.seed,signal:controller.signal,
          onProgress:p=>{
            if(p.state)job.state=p.state;if(p.stage)job.stage=String(p.stage);
            if(Number.isFinite(p.progress))job.progress=p.progress;
            for(const k of ['iteration','total','loss','splats','remotePid'])if(p[k]!==undefined)job[k]=p[k];
            if(p.stage)job.logTail=(job.logTail+p.stage+'\n').slice(-16000);
            persist(job);
          }});
        job.state='completed';job.stage='Verified CUDA reconstruction ready · scene quality requires review';job.progress=1;
        job.result={runId:id,...(job.license?{license:job.license,researchOnly:job.researchOnly}:{}),splat:res.ply,projectLicht:res.projectLicht,metricsCsv:res.metricsCsv,metrics:res.metrics,
          finalSplats:res.finalSplats,version:res.version,sourceCommit:res.sourceCommit,gpu:res.gpu,host:res.host,
          strategy,iterations,seed:job.seed,trainingSeconds:res.trainingSeconds,outDir:res.outDir};
        job.finished=now();persist(job);
      }catch(error){
        job.state=controller.signal.aborted?'cancelled':'failed';
        job.error=error.message;job.code=error.code;
        job.stage=job.state==='cancelled'?'CUDA reconstruction cancelled':'CUDA reconstruction failed';
        job.finished=now();persist(job);
      }finally{controllers.delete(id);tasks.delete(id)}
    });
    tasks.set(id,task);task.catch(error=>console.error('Could not persist CUDA reconstruction job:',error.message));
    return copy(job);
  }
  function cancel(id){
    const job=jobs.get(id);if(!job)throw failure('Unknown CUDA reconstruction job',404);
    const controller=controllers.get(id);if(!controller)throw failure('This CUDA reconstruction is not running',409);
    controller.abort(Error('Cancelled by user'));job.stage='Cancelling CUDA reconstruction';persist(job);return copy(job);
  }
  return {capabilities,submit,get,list,cancel,controllers,tasks,stopAccepting:()=>{stopping=true},get busy(){return blocked()},
    managedGroup:{label:'CUDA reconstruction (reference)',controllers,tasks,timeoutMs:120_000}};
}
