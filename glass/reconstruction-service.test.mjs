import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createDatasetRegistry} from './reconstruction-datasets.mjs';
import {runWorkerProcess} from './reconstruction-process.mjs';
import {createServerLifecycle} from './server-lifecycle.mjs';
import {createReconstructionService,workerFailure} from './reconstruction-service.mjs';
import {createHash} from 'node:crypto';
import {setTimeout as delay} from 'node:timers/promises';

const digest=b=>createHash('sha256').update(b).digest('hex');
const json=(file,data)=>{fs.mkdirSync(path.dirname(file),{recursive:true});fs.writeFileSync(file,JSON.stringify(data))};
function serviceFixture(t,{mode='success',cleanup=true}={}){
  const workRoot=fixture(t),capture={id:'capture',name:'test.mcap',path:path.join(workRoot,'capture.mcap')};fs.writeFileSync(capture.path,'capture bytes');
  const parent=path.join(workRoot,'reconstruction/prepared');fs.mkdirSync(path.join(parent,'dataset'),{recursive:true});
  json(path.join(parent,'request.json'),{source:{id:capture.id,bytes:fs.statSync(capture.path).size,mtimeMs:fs.statSync(capture.path).mtimeMs}});
  const previous=path.join(workRoot,'lichtfeld-test/previous/artifacts/train/scene.ply');fs.mkdirSync(path.dirname(previous),{recursive:true});fs.writeFileSync(previous,'PREVIOUS GOOD OUTPUT');
  let started,release;const training=new Promise(r=>started=r),wait=new Promise(r=>release=r);let invocations=0;
  const options={workRoot,getCapture:id=>{assert.equal(id,capture.id);return capture},inspectDataset:()=>({frames:8,trainFrames:7,heldoutFrames:1}),
    snapshot:async({outDir,options})=>{const datasetDir=path.join(outDir,'dataset'),requestPath=path.join(outDir,'request.json');fs.mkdirSync(datasetDir,{recursive:true});fs.writeFileSync(path.join(datasetDir,'image'),'one image');fs.writeFileSync(path.join(outDir,'optimization.json'),'{}');
      const request={profileId:'lichtfeld-v0.5.3-windows-cuda',options:{...options,testEvery:8},trainer:{binarySha256:'a'.repeat(64),optimizationConfig:{},optimizationConfigPath:'optimization.json',optimizationConfigSha256:digest('{}')},dataset:{inventory:[{path:'image',bytes:9,sha256:digest('one image')}],evaluation:{train:Array(7).fill('train'),heldout:['heldout']}}};json(requestPath,request);return {request,requestPath,datasetDir,requestHash:digest(fs.readFileSync(requestPath))}},
    validator:({root,expected,report})=>{report ||= JSON.parse(fs.readFileSync(path.join(root,'report.json')));if(mode==='gate-fail')throw Error('real gate refused bad checkpoint');assert.equal(fs.readFileSync(path.join(root,'artifacts/train/scene.ply'),'utf8'),'STAGED OUTPUT');assert.equal(report.requestSha256,expected.requestHash);return {pass:true,reason:'test execution only',metrics:{gaussians:2},report}},
    runCommand:async(_exe,args,callbacks={})=>{
      if(args[1]==='capabilities')return {code:0,stdout:JSON.stringify({available:true,profileId:'lichtfeld-v0.5.3-windows-cuda',jobKinds:['reconstruct_v2']}),tail:''};
      if(args[1]==='cancel')return {code:cleanup?0:2,stdout:JSON.stringify({confirmed:cleanup}),tail:''};
      invocations++;const out=args[args.indexOf('--out')+1],hash=args[args.indexOf('--request-sha256')+1];callbacks.onEvent?.({stage:'training',message:'training on fake boundary',iteration:1,total:50});started();
      if(mode==='wait')await Promise.race([wait,new Promise(r=>callbacks.signal.addEventListener('abort',r,{once:true}))]);
      if(callbacks.signal.aborted){json(path.join(out,'result.json'),{remoteCleanup:{confirmed:cleanup}});return {code:2,aborting:true,tail:'cancelled'}}
      fs.mkdirSync(path.join(out,'artifacts/train'),{recursive:true});fs.writeFileSync(path.join(out,'artifacts/train/scene.ply'),'STAGED OUTPUT');json(path.join(out,'report.json'),{requestSha256:hash,qualityStatus:'review-required'});json(path.join(out,'result.json'),{remoteCleanup:{confirmed:cleanup}});
      return {code:0,tail:'',localCleanupConfirmed:true};
    }};
  const service=createReconstructionService(options),spec={id:capture.id,datasetId:'prepared:prepared',targetId:'scanstation2',profileId:'lichtfeld-v0.5.3-windows-cuda',options:{iterations:50,maxGaussians:50000}};
  const drain=async()=>{while(service.tasks.size)await Promise.allSettled([...service.tasks.values()])};
  t.after(async()=>{release();for(const c of service.controllers.values())c.abort();await drain()});
  return {workRoot,capture,previous,service,spec,options,training,release,drain,get invocations(){return invocations}};
}

function fixture(t){const root=fs.mkdtempSync(path.join(os.tmpdir(),'v2-service-'));t.after(()=>fs.rmSync(root,{recursive:true,force:true}));return root}
test('dataset selection is scoped to capture identity and cannot address arbitrary paths',async t=>{
  const root=fixture(t),file=path.join(root,'real.mcap');fs.writeFileSync(file,'actual source');const stat=fs.statSync(file),capture={id:'real',path:file};
  const source={id:'real',bytes:stat.size,mtimeMs:stat.mtimeMs};
  function prepared(name,s){const base=path.join(root,'reconstruction',name);fs.mkdirSync(path.join(base,'dataset'),{recursive:true});fs.writeFileSync(path.join(base,'request.json'),JSON.stringify({source:s}))}
  prepared('good',source);prepared('different',{...source,id:'other'});prepared('changed',{...source,bytes:99});prepared('unfinished.part',source);
  const registry=createDatasetRegistry({workRoot:root,inspectDataset:()=>({frames:32,trainFrames:28,heldoutFrames:4,initialization:'SfM'})});
  const items=await registry.list(capture);assert.deepEqual(items.map(x=>x.id),['prepared:good']);assert.equal('datasetDir' in items[0],false);
  await assert.rejects(registry.resolve(capture,'../../elsewhere'),/current capture/);
  assert.equal((await registry.resolve(capture,'prepared:good')).datasetDir,path.join(root,'reconstruction/good/dataset'));
  fs.appendFileSync(file,'changed');assert.deepEqual(await registry.list(capture),[]);
});
test('an invalid prepared tree remains visible with a refusal reason',async t=>{
  const root=fixture(t),file=path.join(root,'capture');fs.writeFileSync(file,'x');const stat=fs.statSync(file);
  fs.mkdirSync(path.join(root,'tank-test/broken/dataset'),{recursive:true});fs.writeFileSync(path.join(root,'tank-test/broken/request.json'),JSON.stringify({source:{id:'x',bytes:1,mtimeMs:stat.mtimeMs}}));
  const registry=createDatasetRegistry({workRoot:root,inspectDataset:()=>{throw Error('held-out seed leakage')}}),capture={id:'x',path:file};
  assert.equal((await registry.list(capture))[0].reason,'held-out seed leakage');await assert.rejects(registry.resolve(capture,'tank:broken'),/leakage/);
});
test('worker process parses split progress and final unterminated JSON without trusting completion text',async()=>{
  const events=[];
  const result=await runWorkerProcess(process.execPath,['-e',`process.stdout.write('{"stage":');setTimeout(()=>{process.stdout.write('"training","iteration":5}\\n{"stage":"completed"}');process.exitCode=2},5)`],{onEvent:p=>events.push(p)});
  assert.equal(result.code,2);assert.equal(events[0].iteration,5);assert.equal(events[1].stage,'completed');
});
test('cancellation allows the worker to report verified remote cleanup before local exit',async()=>{
  const controller=new AbortController(),events=[];
  const script=`process.on('SIGTERM',()=>{setTimeout(()=>{console.log(JSON.stringify({state:'cancelled',remoteCleanup:{confirmed:true}}));process.exit(0)},40)});console.log(JSON.stringify({stage:'ready'}));setInterval(()=>{},1000)`;
  const result=await runWorkerProcess(process.execPath,['-e',script],{signal:controller.signal,graceMs:500,onEvent:p=>{events.push(p);if(p.stage==='ready')controller.abort()}});
  assert.equal(result.aborting,true);assert.equal(result.forced,false);assert.equal(events.at(-1).remoteCleanup.confirmed,true);
});
test('a worker ignoring TERM is forcibly stopped without reporting remote cleanup',async()=>{
  const controller=new AbortController();
  const result=await runWorkerProcess(process.execPath,['-e',`process.on('SIGTERM',()=>{});console.log('{"stage":"ready"}');setInterval(()=>{},1000)`],{signal:controller.signal,graceMs:50,onEvent:p=>{if(p.stage==='ready')controller.abort()}});
  assert.equal(result.forced,true);assert.notEqual(result.code,0);assert.equal(result.tail.includes('confirmed'),false);
});
test('an exited worker cannot leave a pipe-closing local subprocess behind',{skip:process.platform==='win32'},async()=>{
  let orphan;
  const child=`process.on('SIGTERM',()=>{});process.send(process.pid);setInterval(()=>{},1000)`;
  const parent=`const {spawn}=require('node:child_process');const c=spawn(process.execPath,['-e',${JSON.stringify(child)}],{stdio:['ignore','ignore','ignore','ipc']});c.on('message',pid=>{console.log(JSON.stringify({orphan:pid}));process.exit(0)})`;
  const result=await runWorkerProcess(process.execPath,['-e',parent],{onEvent:p=>orphan=p.orphan});
  assert.equal(result.code,0);assert.equal(result.localCleanupConfirmed,true);assert.equal(result.forced,true);
  // macOS may remove the dead process group one scheduler turn before launchd
  // reaps its reparented child PID. Wait for that separate OS bookkeeping.
  for(let i=0;i<40;i++){try{process.kill(orphan,0)}catch{break}await delay(25)}
  assert.throws(()=>process.kill(orphan,0),/ESRCH/);
});
test('server shutdown cancels registered worker jobs and waits for their cleanup',async()=>{
  let finish;const task=new Promise(resolve=>finish=resolve),controller=new AbortController(),exits=[];
  const lifecycle=createServerLifecycle({server:{close:cb=>cb()},depthControllers:new Map(),depthTasks:new Map(),managedJobs:[{label:'CUDA',controllers:new Map([['one',controller]]),tasks:new Map([['one',task]]),timeoutMs:300}],exit:code=>exits.push(code)});
  const stopping=lifecycle.shutdown();assert.equal(controller.signal.aborted,true);assert.deepEqual(exits,[]);finish();await stopping;assert.deepEqual(exits,[0]);
});

test('service installs only through the canonical gate and persists the completed request',async t=>{
  const f=serviceFixture(t),job=await f.service.submit(f.spec);await f.drain();
  assert.equal(f.service.get(job.id).state,'completed');assert.equal(f.invocations,1);
  for(const source of job.orchestrationSources)assert.equal(digest(fs.readFileSync(path.join(f.workRoot,'reconstruction-jobs',job.id,'runtime-sources',source.path))),source.sha256);
  const site=path.join(f.workRoot,'lichtfeld-test',job.id);assert.equal(fs.existsSync(path.join(site,'.train.done')),true);
  assert.equal(fs.readFileSync(f.previous,'utf8'),'PREVIOUS GOOD OUTPUT');
  const reloaded=createReconstructionService(f.options);assert.equal(reloaded.get(job.id).result.runId,job.id);
  fs.writeFileSync(path.join(f.workRoot,'reconstruction-jobs',job.id,'input/optimization.json'),'[]');
  assert.equal(reloaded.get(job.id).state,'failed');assert.match(reloaded.get(job.id).error,/configuration changed/);
});
test('failed gate retains diagnosis without a completed report or sentinel',async t=>{
  const f=serviceFixture(t,{mode:'gate-fail'}),job=await f.service.submit(f.spec);await f.drain();const result=f.service.get(job.id);
  assert.equal(result.state,'failed');assert.equal(result.cleanupPending,false);assert.match(result.error,/bad checkpoint/);
  const site=path.join(f.workRoot,'lichtfeld-test',job.id);assert.equal(fs.existsSync(path.join(site,'report.json')),false);assert.equal(fs.existsSync(path.join(site,'.train.done')),false);assert.equal(fs.existsSync(path.join(site,'.staging/train/report.json')),true);assert.equal(fs.readFileSync(f.previous,'utf8'),'PREVIOUS GOOD OUTPUT');
});
test('active jobs serialize submissions and confirmed cancel never installs staged artifacts',async t=>{
  const f=serviceFixture(t,{mode:'wait'}),job=await f.service.submit(f.spec);await f.training;
  await assert.rejects(f.service.submit(f.spec),e=>e.status===409);f.service.cancel(job.id);await f.drain();
  assert.equal(f.service.get(job.id).state,'cancelled');assert.equal(f.service.busy,false);assert.equal(fs.existsSync(path.join(f.workRoot,'lichtfeld-test',job.id,'.train.done')),false);
});
test('unknown cancellation cleanup stays blocking through server restart',async t=>{
  const f=serviceFixture(t,{mode:'wait',cleanup:false}),job=await f.service.submit(f.spec);await f.training;f.service.cancel(job.id);await f.drain();
  assert.equal(f.service.get(job.id).state,'interrupted');assert.equal(f.service.get(job.id).cleanupPending,true);
  const reloaded=createReconstructionService(f.options);assert.equal(reloaded.busy,true);await assert.rejects(reloaded.submit(f.spec),e=>e.status===409);
  reloaded.reconcileInterrupted();while(reloaded.tasks.size)await Promise.allSettled([...reloaded.tasks.values()]);assert.equal(reloaded.get(job.id).cleanupPending,true);
});
test('source changes during execution prevent completion despite an exit-zero worker',async t=>{
  const f=serviceFixture(t,{mode:'wait'}),job=await f.service.submit(f.spec);await f.training;fs.appendFileSync(f.capture.path,'changed');f.release();await f.drain();
  assert.equal(f.service.get(job.id).state,'failed');assert.match(f.service.get(job.id).error,/Capture changed/);assert.equal(fs.existsSync(path.join(f.workRoot,'lichtfeld-test',job.id,'.train.done')),false);
});
test('failed jobs present the actual error while retaining progress in the separate log',t=>{
  const root=fixture(t),result={tail:'{"stage":"uploading","message":"Uploading"}\n{"stage":"failed","message":"Process identity mismatch"}'};
  assert.equal(workerFailure(result,root),'Process identity mismatch');json(path.join(root,'result.json'),{error:'Verified worker failure'});assert.equal(workerFailure(result,root),'Verified worker failure');
});
test('completed jobs recorded before a reboot (legacy dev-prefixed source signature) keep serving',async t=>{
  const f=serviceFixture(t),job=await f.service.submit(f.spec);await f.drain();assert.equal(f.service.get(job.id).state,'completed');
  const file=path.join(f.workRoot,'reconstruction-jobs',job.id,'job.json'),stored=JSON.parse(fs.readFileSync(file,'utf8'));
  assert.match(stored.sourceSignature,/^v2:/);stored.sourceSignature='16777231'+stored.sourceSignature.slice(2);fs.writeFileSync(file,JSON.stringify(stored));
  const reloaded=createReconstructionService(f.options);assert.equal(reloaded.get(job.id).state,'completed');assert.ok(reloaded.validateOutput(job.id));
  fs.appendFileSync(f.capture.path,'changed');assert.throws(()=>createReconstructionService(f.options).validateOutput(job.id),/Capture changed/);
});
