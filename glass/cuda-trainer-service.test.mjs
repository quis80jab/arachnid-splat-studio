import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createCudaReconstructionService} from './cuda-trainer-service.mjs';

const tmp=()=>fs.mkdtempSync(path.join(os.tmpdir(),'cuda-svc-'));
function datasetDir(){const d=tmp();fs.mkdirSync(path.join(d,'images'));fs.mkdirSync(path.join(d,'sparse'));return d}

// A fake trainer that emits progress and produces a result, with no SSH.
function fakeTrainer({fail=false,onTrain}={}){
  return {
    async probe(){return {id:'scanstation2-ref',available:true,version:'v0.5.3-269-g02f40876',sourceCommit:'02f40876',gpu:{name:'RTX 2080',utilizationPct:0},label:'RTX 2080 · scanstation2'}},
    async train(spec){
      onTrain?.(spec);
      spec.onProgress?.({state:'uploading',stage:'Uploading dataset'});
      spec.onProgress?.({state:'training',stage:'Training iter 3000/7000',progress:0.43,iteration:3000,total:7000});
      if(spec.signal?.aborted){const e=Object.assign(new Error('Reconstruction cancelled'),{code:'CUDA_ABORTED'});throw e}
      if(fail){const e=Object.assign(new Error('CUDA training exited with code 1'),{code:'CUDA_TRAIN_FAILED'});throw e}
      const ply=path.join(spec.outDir,'out','splat_7000.ply');fs.mkdirSync(path.dirname(ply),{recursive:true});fs.writeFileSync(ply,'body');
      return {ok:true,runId:spec.runId,ply,plyBytes:4,metricsCsv:null,projectLicht:null,metrics:{row:{num_gaussians:240113}},
        finalSplats:240113,version:'v0.5.3-269-g02f40876',sourceCommit:'02f40876',gpu:{name:'RTX 2080'},host:'scanstation2',
        strategy:spec.strategy,iterations:spec.iterations,seed:spec.seed,trainingSeconds:12.3,outDir:path.dirname(ply)};
    },
  };
}

test('capabilities returns the probed reference target',async()=>{
  const svc=createCudaReconstructionService({workRoot:tmp(),trainer:fakeTrainer(),resolveDataset:()=>({datasetDir:datasetDir()})});
  const caps=await svc.capabilities();
  assert.equal(caps.backend,'scanstation2-ref');
  assert.equal(caps.targets[0].available,true);
  assert.equal(caps.targets[0].version,'v0.5.3-269-g02f40876');
});

test('submit runs the trainer and completes with a splat result',async()=>{
  const ds=datasetDir();let seen;
  const svc=createCudaReconstructionService({workRoot:tmp(),trainer:fakeTrainer({onTrain:s=>{seen=s}}),
    resolveDataset:spec=>({datasetDir:ds,datasetId:spec.datasetId,captureId:'cap1'})});
  const job=svc.submit({datasetId:'prepared:1',strategy:'mrnf',iterations:7000});
  assert.equal(job.state,'queued');
  await svc.tasks.get(job.id);
  const done=svc.get(job.id);
  assert.equal(done.state,'completed');
  assert.equal(done.captureId,'cap1');
  assert.ok(done.result.splat.endsWith('splat_7000.ply'));
  assert.equal(done.result.finalSplats,240113);
  assert.equal(done.result.version,'v0.5.3-269-g02f40876');
  assert.equal(seen.datasetDir,ds);
  assert.equal(seen.iterations,7000);
});

test('submit rejects concurrent runs',async()=>{
  const svc=createCudaReconstructionService({workRoot:tmp(),trainer:fakeTrainer(),resolveDataset:()=>({datasetDir:datasetDir()})});
  const first=svc.submit({datasetId:'a'});
  assert.throws(()=>svc.submit({datasetId:'b'}),/already running/);
  await svc.tasks.get(first.id);
});

test('submit validates strategy, iterations and dataset resolution',()=>{
  const svc=createCudaReconstructionService({workRoot:tmp(),trainer:fakeTrainer(),resolveDataset:()=>null});
  assert.throws(()=>svc.submit({strategy:'nope'}),/strategy must be/);
  assert.throws(()=>svc.submit({iterations:0}),/iterations must be/);
  assert.throws(()=>svc.submit({datasetId:'x'}),/Could not resolve a prepared dataset/);
});

test('a failing training surfaces an honest job error',async()=>{
  const svc=createCudaReconstructionService({workRoot:tmp(),trainer:fakeTrainer({fail:true}),resolveDataset:()=>({datasetDir:datasetDir()})});
  const job=svc.submit({datasetId:'x'});
  await svc.tasks.get(job.id);
  const done=svc.get(job.id);
  assert.equal(done.state,'failed');
  assert.match(done.error,/exited with code 1/);
  assert.equal(done.code,'CUDA_TRAIN_FAILED');
});

test('cancel aborts an active run',async()=>{
  let release;const gate=new Promise(r=>{release=r});
  const trainer={async probe(){return {available:true}},async train(spec){await gate;if(spec.signal.aborted){const e=Object.assign(new Error('Reconstruction cancelled'),{code:'CUDA_ABORTED'});throw e}return {ply:'x'}}};
  const svc=createCudaReconstructionService({workRoot:tmp(),trainer,resolveDataset:()=>({datasetDir:datasetDir()})});
  const job=svc.submit({datasetId:'x'});
  const c=svc.cancel(job.id);
  assert.equal(c.stage,'Cancelling CUDA reconstruction');
  release();
  await svc.tasks.get(job.id);
  assert.equal(svc.get(job.id).state,'cancelled');
});

test('interrupted active jobs are recovered on restart',async()=>{
  const work=tmp();const jobsDir=path.join(work,'cuda-reconstruction-jobs');fs.mkdirSync(jobsDir,{recursive:true});
  const id='cuda-'+'0'.repeat(8)+'-0000-4000-8000-'+'0'.repeat(12);
  fs.writeFileSync(path.join(jobsDir,id+'.json'),JSON.stringify({id,state:'training',stage:'mid',started:'2026-01-01T00:00:00Z'}));
  const svc=createCudaReconstructionService({workRoot:work,trainer:fakeTrainer(),resolveDataset:()=>({datasetDir:datasetDir()})});
  assert.equal(svc.get(id).state,'interrupted');
});
