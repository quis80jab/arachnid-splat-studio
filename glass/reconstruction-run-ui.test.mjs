import test from 'node:test';
import assert from 'node:assert/strict';
import {ACTIVE_RUN_STATES,TERMINAL_RUN_STATES,initializationLabel,runLimits,runRefusal,buildRunPayload,chooseRunJob,runJobPresentation,createReconstructionRunController,workerCapabilityPresentation} from './reconstruction-run-ui.js';

const captureId='capture / orin';
const profileId='lichtfeld-v0.5.3-windows-cuda';
const currentProfile={id:'lichtfeld-current-cuda',label:'Current LichtFeld fork',available:false,reason:'Current profile is not deployed; ssi-depth is unverified.'};
function fixtures(){
  const profile={id:profileId,label:'LichtFeld v0.5.3',available:true};
  const target={id:'scanstation2',label:'ScanStation 2',available:true,profileId,jobKinds:['reconstruct_v2'],limits:{minIterations:1,maxIterations:7000,minGaussians:50000,maxGaussians:1500000},gpu:{name:'RTX 2080'}};
  const dataset={id:'orin32',label:'Orin · 32 frames',available:true,frames:32,trainFrames:28,heldoutFrames:4,scaleSource:'none',initialization:'Orin SfM',testEvery:8,profileId};
  return {captureId,target,profile,dataset,options:{iterations:7000,maxGaussians:500000},jobs:[],historyReady:true};
}
const makeJob=(state='training',patch={})=>({id:'job-1',captureId,state,stage:state,iteration:1200,total:7000,progress:.2,started:'2026-09-08T23:00:00Z',logTail:['GPU ready','Iteration 1200'],...patch});
test('available desktop-only RTX capability displays its GPU and permits a verified run',()=>{
  const input=fixtures();
  input.target.gpu={name:'NVIDIA GeForce RTX 2080',memoryMiB:8192,usedMemoryMiB:178,utilizationPercent:0};
  input.target.probe={idle:true,reportedIdle:false,desktopProcesses:[{pid:1268,name:'C:\\Windows\\System32\\LogonUI.exe'}]};
  const view=workerCapabilityPresentation({targets:[input.target],profiles:[input.profile]});
  assert.equal(view.text,'GPU connected · NVIDIA GeForce RTX 2080');assert.equal(view.tone,'completed');
  assert.equal(runRefusal(input),'');
});

test('SSH failure with NeedsLogin has an actionable label and retains the raw error',()=>{
  const input=fixtures(),raw='ssh exited 255: connect to host 100.104.95.47 port 22: Operation timed out\n';
  input.target={...input.target,available:false,gpu:null,reason:raw,diagnostics:{tailscale:{backendState:'NeedsLogin'}},
    hint:'Tailscale sign-in required. Open Tailscale on this Mac, sign in, then check GPU again.'};
  const view=workerCapabilityPresentation({targets:[input.target],profiles:[input.profile]});
  assert.equal(view.text,'GPU · Tailscale sign-in required');assert.equal(view.tone,'error');
  assert.ok(view.detail.includes(raw));assert.match(view.detail,/Open Tailscale.*check GPU again/);
  assert.ok(runRefusal(input).includes(raw));assert.match(runRefusal(input),/Tailscale sign-in required/);
  assert.equal(input.target.reason,raw);assert.throws(()=>buildRunPayload(input),/Tailscale sign-in required/);
});

test('running or unverifiable Tailscale never hides an SSH error or invents login advice',()=>{
  const input=fixtures(),raw='ssh exited 255: Permission denied (publickey)';
  for(const tailscale of [{backendState:'Running'},{error:'Tailscale status timed out after 2 seconds'},{}]){
    input.target={...input.target,available:false,reason:raw,diagnostics:{tailscale}};
    const view=workerCapabilityPresentation({targets:[input.target],profiles:[input.profile]});
    assert.equal(view.text,'GPU · unavailable');assert.equal(view.tone,'error');assert.ok(view.detail.includes(raw));
    assert.doesNotMatch(view.text+' '+view.detail,/sign-in required/);assert.equal(runRefusal(input),raw);
  }
});

test('busy compute telemetry and binary refusals remain errors with their original reasons',()=>{
  const input=fixtures();
  for(const reason of ['CUDA GPU is occupied: compute or unknown GPU processes: python.exe (PID 42)','CUDA GPU is occupied: 11% utilization (idle limit 10%)','Pinned executable changed']){
    input.target={...input.target,available:false,reason};
    const view=workerCapabilityPresentation({targets:[input.target],profiles:[input.profile]});
    assert.equal(view.tone,'error');assert.ok(view.detail.includes(reason));assert.equal(runRefusal(input),reason);
  }
  input.target={...input.target,available:true,reason:null};input.profile={...input.profile,available:false,reason:'Pinned executable changed'};
  const view=workerCapabilityPresentation({targets:[input.target],profiles:[input.profile]});
  assert.equal(view.text,'GPU reachable · LichtFeld unavailable');assert.equal(view.tone,'error');assert.match(runRefusal(input),/Pinned executable changed/);
});

test('a fresh successful worker refresh clears stale Tailscale failure presentation',async()=>{
  const h=harness();
  h.fixture.target={...h.fixture.target,available:false,gpu:null,reason:'ssh exited 255: Connection timed out',
    diagnostics:{tailscale:{backendState:'NeedsLogin'}},hint:'Tailscale sign-in required. Open Tailscale, sign in, then check GPU again.'};
  await h.control.load();assert.equal(workerCapabilityPresentation(h.control.getState()).text,'GPU · Tailscale sign-in required');
  await h.control.start();assert.equal(h.requests.filter(r=>r.method==='POST').length,0);
  h.fixture.target=fixtures().target;await h.control.refresh({fresh:true});
  assert.equal(workerCapabilityPresentation(h.control.getState()).text,'GPU connected · RTX 2080');
  assert.doesNotMatch(workerCapabilityPresentation(h.control.getState()).detail,/Tailscale|timed out/);
  assert.equal(runRefusal(h.control.getSelection()),'');assert.ok(h.requests.some(r=>r.url==='/api/reconstruction/worker?fresh=1'));
  assert.equal(h.requests.filter(r=>r.method==='POST').length,0);h.control.dispose();
});

test('completed progress uses its verified checkpoint, not the last streamed beat',()=>{
  const view=runJobPresentation(makeJob('completed',{iteration:6900,result:{runId:'verified-run',gate:{iterations:7000}}}));
  assert.match(view.text,/7,000 \/ 7,000 iterations/);assert.doesNotMatch(view.text,/6,900/);
  assert.doesNotMatch(runJobPresentation(makeJob()).text,/Training · training/);
});
const deferred=()=>{let resolve,reject;const promise=new Promise((yes,no)=>{resolve=yes;reject=no});return {promise,resolve,reject}};
const flush=()=>new Promise(resolve=>setImmediate(resolve));
const response=(data,status=200)=>({ok:status>=200&&status<300,status,json:async()=>data});

function harness({registry=new Map(),onCompleted=async()=>{},overrides={}}={}){
  const fixture=fixtures(),requests=[],updates=[],timers=new Map();let nextTimer=0;
  const routes={
    worker:()=>response({targets:[fixture.target],profiles:[fixture.profile,currentProfile]}),
    datasets:()=>response({datasets:[fixture.dataset]}),
    history:()=>response({jobs:fixture.jobs}),
    run:()=>response(makeJob('queued'),202),
    detail:()=>response(makeJob()),
    cancel:()=>response(makeJob('cancelling')),
    ...overrides
  };
  const fetchImpl=(url,options)=>{
    requests.push({url,...options});
    const route=url.startsWith('/api/reconstruction/worker')?'worker':url.startsWith('/api/reconstruction/datasets?')?'datasets':url.startsWith('/api/reconstruction/jobs?')?'history':url==='/api/reconstruction/run'?'run':url.endsWith('/cancel')?'cancel':'detail';
    return routes[route](options,url);
  };
  function controller(){return createReconstructionRunController({captureId,fetchImpl,submissionRegistry:registry,
    setTimer:(callback,delay)=>{assert.equal(delay,2000);timers.set(++nextTimer,callback);return nextTimer},clearTimer:id=>timers.delete(id),
    onChange:state=>updates.push(structuredClone(state)),onCompleted});}
  const control=controller();
  return {fixture,routes,requests,updates,timers,control,controller,registry,
    async tick(){assert.equal(timers.size,1,'exactly one status poll is scheduled');const [id,callback]=timers.entries().next().value;timers.delete(id);callback();await flush()}};
}

test('RGB payload matches the API and strips all unapproved depth/path options',()=>{
  const input=fixtures();input.options={...input.options,useDepthLoss:true,mode:'ssi-depth',datasetPath:'/private/data',training:{depth:true}};
  assert.deepEqual(buildRunPayload(input),{id:captureId,datasetId:'orin32',targetId:'scanstation2',profileId,options:{iterations:7000,maxGaussians:500000}});
  assert.deepEqual(buildRunPayload({...input,options:{iterations:'2000',maxGaussians:'100000'}}).options,{iterations:2000,maxGaussians:100000});
});

test('RGBD seeds remain initialization metadata, never a depth training mode',()=>{
  const input=fixtures();input.dataset={...input.dataset,id:'tank256',initialization:{kind:'rgbd-train-only',label:'Tank training-only RGBD seeds'},scaleSource:'arkit'};
  assert.equal(initializationLabel(input.dataset.initialization),'Tank training-only RGBD seeds');
  assert.equal(initializationLabel('Orin SfM'),'Orin SfM');
  assert.equal(initializationLabel(null),'Initialization not reported');
  const payload=buildRunPayload(input);assert.equal(payload.datasetId,'tank256');assert.equal(JSON.stringify(payload).includes('depth'),false);
});

test('resource bounds use the tighter advertised target/profile limit and V2.1 cap',()=>{
  const input=fixtures();input.target.limits={maxIterations:6000,maxGaussians:900000};input.profile.limits={maxIterations:5000,maxGaussians:250000};
  assert.deepEqual(runLimits(input.target,input.profile),{minIterations:1,maxIterations:5000,minGaussians:50000,maxGaussians:250000});
  assert.throws(()=>buildRunPayload(input),/Iterations/);
  for(const value of [0,-1,1.2,'',NaN,Infinity,7001])assert.throws(()=>buildRunPayload({...fixtures(),options:{iterations:value,maxGaussians:500000}}),/Iterations/);
  for(const value of [0,1.5,49999,1500001])assert.throws(()=>buildRunPayload({...fixtures(),options:{iterations:7000,maxGaussians:value}}),/Gaussians/);
});

test('Gaussian hard bounds accept 50k and 1.5m independently of the 500k default',()=>{
  const input=fixtures();
  for(const maxGaussians of [50000,500000,500001,1500000])assert.equal(buildRunPayload({...input,options:{iterations:1,maxGaussians}}).options.maxGaussians,maxGaussians);
  assert.equal(buildRunPayload(input).options.maxGaussians,500000);
  assert.match(runRefusal({...input,options:{iterations:7000,maxGaussians:49999}}),/50,000 to 1,500,000/);
  assert.match(runRefusal({...input,options:{iterations:7000,maxGaussians:1500001}}),/50,000 to 1,500,000/);
  assert.deepEqual(runLimits(),{minIterations:1,maxIterations:7000,minGaussians:50000,maxGaussians:1500000});
});

test('advertised narrower minimums and maximums bound payloads at both endpoints',()=>{
  const input=fixtures();input.target.limits={minIterations:10,maxIterations:6000,minGaussians:60000,maxGaussians:900000};
  input.profile.limits={minIterations:20,maxIterations:5000,minGaussians:80000,maxGaussians:250000};
  assert.deepEqual(runLimits(input.target,input.profile),{minIterations:20,maxIterations:5000,minGaussians:80000,maxGaussians:250000});
  for(const options of [{iterations:20,maxGaussians:80000},{iterations:5000,maxGaussians:250000}])assert.deepEqual(buildRunPayload({...input,options}).options,options);
  for(const maxGaussians of [79999,250001])assert.throws(()=>buildRunPayload({...input,options:{iterations:5000,maxGaussians}}),/80,000 to 250,000/);
  for(const iterations of [19,5001])assert.throws(()=>buildRunPayload({...input,options:{iterations,maxGaussians:250000}}),/20 to 5,000/);
  input.target.limits={maxGaussians:200000};assert.equal(runLimits(input.target,input.profile).maxGaussians,200000);
});

test('advertised wider ranges cannot weaken hard bounds and disjoint ranges refuse',()=>{
  const input=fixtures();input.target.limits={minIterations:0,maxIterations:10000,minGaussians:1,maxGaussians:2000000};
  assert.deepEqual(runLimits(input.target,input.profile),{minIterations:1,maxIterations:7000,minGaussians:50000,maxGaussians:1500000});
  input.profile.limits={minGaussians:100000,maxGaussians:90000};assert.match(runRefusal(input),/no allowed range/);
});

test('catalog refresh retains the 500k default and permits a selected 1.5m cap',async()=>{
  const h=harness();await h.control.load();assert.equal(h.control.getState().options.maxGaussians,500000);
  h.control.select({options:{maxGaussians:1500000}});await h.control.refreshDatasets();
  assert.equal(h.control.getState().options.maxGaussians,1500000);assert.equal(buildRunPayload(h.control.getSelection()).options.maxGaussians,1500000);
  h.fixture.target.limits.maxGaussians=900000;await h.control.refresh();assert.equal(h.control.getState().options.maxGaussians,900000);
  h.fixture.target.limits.minGaussians=800000;h.control.select({options:{maxGaussians:500000}});await h.control.refresh();
  assert.equal(h.control.getState().options.maxGaussians,800000);assert.equal(runRefusal(h.control.getSelection()),'');h.control.dispose();
});

test('unavailable worker, dataset and current profile preserve their refusal reasons',()=>{
  const input=fixtures();
  assert.match(runRefusal({...input,target:{...input.target,available:false,reason:'SSH unreachable'}}),/SSH unreachable/);
  assert.match(runRefusal({...input,dataset:{...input.dataset,available:false,reason:'Prepared image hash mismatch'}}),/image hash mismatch/);
  assert.match(runRefusal({...input,profile:currentProfile}),/not deployed/);
  assert.match(runRefusal({...input,target:{...input.target,jobKinds:['train']}}),/reconstruct_v2/);
  assert.match(runRefusal({...input,profile:{...input.profile,available:undefined}}),/unavailable/);
  assert.match(runRefusal({...input,profile:{...input.profile,id:'other'}}),/verified profile/);
  assert.match(runRefusal({...input,dataset:{...input.dataset,profileId:'other'}}),/different/);
  assert.match(runRefusal({...input,dataset:null}),/Prepare/);
});

test('all active states and unknown states prevent duplicates; terminal states permit another run',()=>{
  for(const state of ACTIVE_RUN_STATES)assert.equal(runRefusal({...fixtures(),jobs:[makeJob(state)]}),state==='cancelling'?'Cancellation is in progress. Wait for the worker to confirm it stopped.':'This capture is already running. Cancel or wait for completion.');
  assert.match(runRefusal({...fixtures(),jobs:[makeJob('future-state')]}),/unknown state.*Refresh job history/);
  for(const state of TERMINAL_RUN_STATES)assert.equal(runRefusal({...fixtures(),jobs:[makeJob(state)]}),'');
  assert.match(runRefusal({...fixtures(),historyReady:false}),/history/);
  assert.match(runRefusal({...fixtures(),pending:true}),/already/);
});

test('job selection resumes an active run even when a newer terminal record is first',()=>{
  const active=makeJob('training'),old=makeJob('failed',{id:'old',started:'2026-09-08T22:00:00Z'}),completed=makeJob('completed',{id:'new',started:'2026-09-09T00:00:00Z'});
  const jobs=[completed,old,active];assert.equal(chooseRunJob(jobs),active);assert.equal(jobs[0],completed);
  assert.equal(chooseRunJob([old,completed]),completed);assert.equal(chooseRunJob([]),null);
});

test('completion requires a result ID and never represents an inspection quality pass',()=>{
  const verified=runJobPresentation(makeJob('completed',{result:{runId:'verified-run'}}));
  assert.equal(verified.completedRunId,'verified-run');assert.equal(verified.progress,1);assert.match(verified.text,/artifact verified; quality gate not implied/);assert.equal(verified.canCancel,false);
  const missing=runJobPresentation(makeJob('completed'));assert.equal(missing.completedRunId,null);assert.match(missing.text,/missing/);
  assert.equal(runJobPresentation(makeJob('verifying',{result:{runId:'staged'}})).completedRunId,null);
  assert.equal(runJobPresentation(makeJob('failed',{result:{runId:'staged'},error:'PLY hash mismatch'})).completedRunId,null);
});

test('active jobs use the processing tone; only verified completion uses the completed tone',()=>{
  for(const state of ACTIVE_RUN_STATES)assert.equal(runJobPresentation(makeJob(state,{progress:1,result:{runId:'not-yet-verified'}})).tone,'processing');
  assert.equal(runJobPresentation(makeJob('completed',{result:{runId:'verified'}})).tone,'completed');
  assert.equal(runJobPresentation(makeJob('completed')).tone,'error');
  assert.equal(runJobPresentation(makeJob('cancelled')).tone,'neutral');
  assert.equal(runJobPresentation(null).tone,'neutral');
});

test('failure, interruption, unknown states and unconfirmed cleanup retain an error tone',()=>{
  for(const state of ['failed','interrupted','unknown'])assert.equal(runJobPresentation(makeJob(state)).tone,'error');
  for(const state of [...ACTIVE_RUN_STATES,...TERMINAL_RUN_STATES].filter(s=>s!=='cancelling'))assert.equal(runJobPresentation(makeJob(state,{cleanupPending:true,result:{runId:'unconfirmed'}})).tone,'error');
  const cancelling=runJobPresentation(makeJob('cancelling',{cleanupPending:true}));assert.equal(cancelling.tone,'processing');assert.equal(cancelling.canCancel,false);assert.match(cancelling.text,/waiting for confirmed/);
});

test('state, progress, bounded log tail and cancellation display reflect backend facts',()=>{
  for(const state of ACTIVE_RUN_STATES){const view=runJobPresentation(makeJob(state));assert.equal(view.active,true);assert.equal(view.canCancel,state!=='cancelling');assert.match(view.text,/1,200 \/ 7,000/)}
  assert.equal(runJobPresentation(makeJob('training',{progress:null,iteration:3500})).progress,.5);
  assert.equal(runJobPresentation(makeJob('uploading',{progress:null})).progress,null);
  assert.equal(runJobPresentation(makeJob('training',{progress:NaN,iteration:null})).progress,null);
  assert.equal(runJobPresentation(makeJob('training',{progress:-1})).progress,0);
  assert.match(runJobPresentation(makeJob('failed',{error:{message:'GPU memory exhausted'}})).text,/GPU memory exhausted/);
  assert.match(runJobPresentation(makeJob('new-server-state')).text,/Unknown/);
  assert.equal(runJobPresentation(makeJob('training',{logTail:'x'.repeat(17000)})).log.length,16000);
  assert.equal(runJobPresentation(makeJob()).log,'GPU ready\nIteration 1200');
});

test('load reads capture-scoped catalogs and history; idle UI does not poll',async()=>{
  const h=harness();await h.control.load();
  const state=h.control.getState();assert.equal(state.loading,false);assert.equal(state.historyReady,true);assert.equal(state.datasetId,'orin32');assert.equal(state.targetId,'scanstation2');assert.equal(state.profileId,profileId);
  assert.equal(state.profiles.find(p=>p.id===currentProfile.id).available,false);assert.equal(h.timers.size,0);
  assert.ok(h.requests.some(r=>r.url==='/api/reconstruction/datasets?id=capture%20%2F%20orin'));
  assert.ok(h.requests.some(r=>r.url==='/api/reconstruction/jobs?id=capture%20%2F%20orin'));
  h.control.dispose();
});

test('start is blocked until history is known and submits the exact bounded payload once',async()=>{
  const submit=deferred(),h=harness({overrides:{run:()=>submit.promise}});
  await h.control.start();assert.equal(h.requests.filter(r=>r.method==='POST').length,0);
  await h.control.load();const started=h.control.start();await h.control.start();
  const posts=h.requests.filter(r=>r.method==='POST');assert.equal(posts.length,1);
  assert.deepEqual(JSON.parse(posts[0].body),buildRunPayload(fixtures()));assert.equal(posts[0].signal,undefined);
  submit.resolve(response(makeJob('queued'),202));await started;assert.equal(h.control.getState().job.state,'queued');assert.equal(h.timers.size,1);h.control.dispose();
});

test('active jobs poll every two seconds, publish a verified result once, then stop',async()=>{
  const completed=[],h=harness({onCompleted:async id=>completed.push(id)});h.fixture.jobs=[makeJob('uploading')];await h.control.load();
  await h.tick();assert.equal(h.control.getState().job.state,'training');
  h.routes.detail=()=>response(makeJob('completed',{result:{runId:'new-lf-result'}}));await h.tick();
  assert.deepEqual(completed,['new-lf-result']);assert.equal(h.timers.size,0);
  await h.control.retryResult();assert.deepEqual(completed,['new-lf-result']);h.control.dispose();
});

test('dispose stops scheduled polls; reopening reloads the still-running backend job',async()=>{
  const h=harness();h.fixture.jobs=[makeJob()];await h.control.load();const count=h.requests.length;
  h.control.dispose();assert.equal(h.timers.size,0);await h.control.start();assert.equal(h.requests.length,count);
  const reopened=h.controller();await reopened.load();assert.equal(reopened.getState().job.state,'training');assert.equal(h.timers.size,1);
  assert.equal(h.requests.filter(r=>r.method==='POST').length,0);reopened.dispose();
});

test('a pending submission survives close/reopen and cannot be submitted twice',async()=>{
  const submit=deferred(),h=harness({overrides:{run:()=>submit.promise}});await h.control.load();
  const started=h.control.start();h.control.dispose();const updateCount=h.updates.length;
  const reopened=h.controller(),loading=reopened.load();await flush();assert.equal(reopened.getState().submitting,true);
  await reopened.start();assert.equal(h.requests.filter(r=>r.method==='POST').length,1);
  submit.resolve(response(makeJob('queued'),202));await Promise.all([started,loading]);
  assert.equal(reopened.getState().job.state,'queued');assert.equal(reopened.getState().submitting,false);assert.equal(h.registry.size,0);
  assert.ok(h.updates.length>updateCount);assert.equal(h.control.getState().job,null);reopened.dispose();
});

test('late GET responses after close are aborted and cannot update state or show results',async()=>{
  const detail=deferred(),completed=[],h=harness({onCompleted:async id=>completed.push(id),overrides:{detail:()=>detail.promise}});
  h.fixture.jobs=[makeJob()];await h.control.load();await h.tick();
  const request=h.requests.at(-1);h.control.dispose();const updateCount=h.updates.length;
  assert.equal(request.signal.aborted,true);
  detail.resolve(response(makeJob('completed',{result:{runId:'late'}})));await flush();
  assert.equal(h.updates.length,updateCount);assert.deepEqual(completed,[]);assert.equal(h.timers.size,0);
});

test('a stale training poll cannot overwrite a cancellation acknowledgement',async()=>{
  const detail=deferred(),h=harness({overrides:{detail:()=>detail.promise}});h.fixture.jobs=[makeJob()];await h.control.load();await h.tick();
  await h.control.cancel();assert.equal(h.control.getState().job.state,'cancelling');
  detail.resolve(response(makeJob('training')));await flush();assert.equal(h.control.getState().job.state,'cancelling');
  h.routes.detail=()=>response(makeJob('cancelled'));await h.tick();assert.equal(h.control.getState().job.state,'cancelled');assert.equal(h.timers.size,0);
  assert.equal(h.requests.filter(r=>r.url.endsWith('/cancel')).length,1);h.control.dispose();
});

test('cancel is not repeated while pending or while server reports cancelling',async()=>{
  const cancellation=deferred(),h=harness({overrides:{cancel:()=>cancellation.promise}});h.fixture.jobs=[makeJob()];await h.control.load();
  const cancelling=h.control.cancel();await h.control.cancel();assert.equal(h.requests.filter(r=>r.method==='POST').length,1);
  cancellation.resolve(response(makeJob('cancelling')));await cancelling;await h.control.cancel();assert.equal(h.requests.filter(r=>r.method==='POST').length,1);h.control.dispose();
});

test('failed cancellation stays visible and continues status polling',async()=>{
  const h=harness({overrides:{cancel:()=>response({error:'Worker could not be contacted'},503)}});h.fixture.jobs=[makeJob()];await h.control.load();await h.control.cancel();
  assert.match(h.control.getState().actionError,/Cancellation was not confirmed.*could not be contacted/);assert.equal(h.control.getState().job.state,'training');assert.equal(h.timers.size,1);h.control.dispose();
});

test('transient polling errors retain the active job and retry without duplicate submission',async()=>{
  const h=harness({overrides:{detail:()=>{throw Error('Network offline')}}});h.fixture.jobs=[makeJob()];await h.control.load();await h.tick();
  assert.match(h.control.getState().jobError,/Network offline.*Retrying/);assert.equal(h.control.getState().job.state,'training');
  await h.control.start();assert.equal(h.requests.filter(r=>r.method==='POST').length,0);
  h.routes.detail=()=>response(makeJob('interrupted',{error:'Worker restarted'}));await h.tick();assert.equal(h.control.getState().job.state,'interrupted');assert.equal(h.timers.size,0);h.control.dispose();
});

test('history errors refuse starts and retry while the dialog is open',async()=>{
  const h=harness({overrides:{history:()=>response({error:'History temporarily unavailable'},503)}});await h.control.load();
  assert.equal(h.control.getState().historyReady,false);await h.control.start();assert.equal(h.requests.filter(r=>r.method==='POST').length,0);
  h.routes.history=()=>response({jobs:[makeJob('collecting')]});await h.tick();assert.equal(h.control.getState().historyReady,true);assert.equal(h.control.getState().job.state,'collecting');h.control.dispose();
});

test('run refusal and uncertain POST outcomes are visible and reconcile job history',async()=>{
  const h=harness({overrides:{run:()=>response({error:'GPU already has an active reconstruction'},409)}});await h.control.load();
  h.fixture.jobs=[makeJob('queued')];await h.control.start();assert.match(h.control.getState().actionError,/already has an active/);assert.equal(h.control.getState().job.state,'queued');
  await h.control.start();assert.equal(h.requests.filter(r=>r.url==='/api/reconstruction/run').length,1);h.control.dispose();
});

test('malformed or cross-capture jobs never overwrite the capture under review',async()=>{
  const h=harness({overrides:{detail:()=>response(makeJob('completed',{captureId:'other',result:{runId:'unrelated'}}))}});h.fixture.jobs=[makeJob()];await h.control.load();await h.tick();
  assert.match(h.control.getState().jobError,/does not match/);assert.equal(h.control.getState().job.state,'training');h.control.dispose();
  const wrong=harness({overrides:{history:()=>response({jobs:[makeJob('training',{captureId:'other'})]})}});await wrong.control.load();assert.equal(wrong.control.getState().historyReady,false);assert.equal(wrong.control.getState().job,null);wrong.control.dispose();
});

test('catalog failures fail closed while existing active history remains reviewable',async()=>{
  const h=harness({overrides:{worker:()=>response({error:'Worker registry unavailable'},503),datasets:()=>response({datasets:[]})}});h.fixture.jobs=[makeJob()];await h.control.load();
  assert.match(h.control.getState().workerError,/registry unavailable/);assert.equal(h.control.getState().job.state,'training');assert.equal(h.timers.size,1);h.control.dispose();
});

test('refresh after Prepare discovers datasets and preserves an existing dataset selection',async()=>{
  const h=harness({overrides:{datasets:()=>response({datasets:[]})}});await h.control.load();assert.equal(h.control.getState().datasetId,'');
  h.routes.datasets=()=>response({datasets:[h.fixture.dataset]});await h.control.refreshDatasets();assert.equal(h.control.getState().datasetId,'orin32');
  h.routes.datasets=()=>response({datasets:[{...h.fixture.dataset,id:'new'},h.fixture.dataset]});await h.control.refreshDatasets();assert.equal(h.control.getState().datasetId,'orin32');h.control.dispose();
});

test('stale catalog refreshes cannot restore unavailable data over a newer refresh',async()=>{
  const older=deferred(),h=harness();await h.control.load();h.routes.datasets=()=>older.promise;const first=h.control.refreshDatasets();
  h.routes.datasets=()=>response({datasets:[{...h.fixture.dataset,id:'fresh'}]});await h.control.refreshDatasets();
  older.resolve(response({datasets:[{...h.fixture.dataset,id:'stale'}]}));await first;assert.equal(h.control.getState().datasetId,'fresh');h.control.dispose();
});

test('a stale history refresh cannot overwrite a newer submitted job',async()=>{
  const older=deferred(),h=harness();await h.control.load();h.routes.history=()=>older.promise;const refreshing=h.control.refresh();
  await h.control.start();assert.equal(h.control.getState().job.state,'queued');older.resolve(response({jobs:[]}));await refreshing;
  assert.equal(h.control.getState().job.state,'queued');h.control.dispose();
});

test('verified result refresh errors remain visible and can be retried',async()=>{
  let attempts=0;const h=harness({onCompleted:async()=>{if(++attempts===1)throw Error('Result index not ready')}});h.fixture.jobs=[makeJob('completed',{result:{runId:'verified'}})];
  await h.control.load();await flush();assert.match(h.control.getState().resultError,/Result index not ready/);assert.equal(h.timers.size,0);
  await h.control.retryResult();assert.equal(attempts,2);assert.equal(h.control.getState().resultError,'');h.control.dispose();
});

test('interrupted with cleanupPending remains blocking, pollable and cancellable for reconciliation',async()=>{
  const pending=makeJob('interrupted',{cleanupPending:true,error:'Remote closure could not be verified'}),h=harness();
  assert.match(runRefusal({...fixtures(),jobs:[pending]}),/Remote cleanup is not confirmed/);
  assert.equal(runJobPresentation(pending).active,true);assert.equal(runJobPresentation(pending).canCancel,true);
  assert.match(runJobPresentation(pending).text,/cancel to reconcile/);
  assert.equal(chooseRunJob([makeJob('completed',{id:'newer',started:'2026-09-09T00:00:00Z'}),pending]),pending);
  h.fixture.jobs=[pending];h.routes.detail=()=>response(pending);await h.control.load();await h.tick();await h.control.start();
  assert.equal(h.requests.filter(r=>r.url==='/api/reconstruction/run').length,0);
  h.routes.cancel=()=>response(makeJob('cancelled',{cleanupPending:false}));await h.control.cancel();
  assert.equal(h.control.getState().job.state,'cancelled');assert.equal(h.timers.size,0);assert.equal(runRefusal(h.control.getSelection()),'');h.control.dispose();
});

test('any cleanupPending record blocks new work even if a terminal state or result is present',()=>{
  for(const state of TERMINAL_RUN_STATES){const job=makeJob(state,{cleanupPending:true,result:{runId:'not-published'}});
    assert.match(runRefusal({...fixtures(),jobs:[job]}),/Remote cleanup/);assert.equal(runJobPresentation(job).completedRunId,null);assert.equal(runJobPresentation(job).canCancel,true);}
});

test('slow GPU probes expose waiting while dataset and job review load independently',async()=>{
  const worker=deferred(),h=harness({overrides:{worker:()=>worker.promise}});h.fixture.jobs=[makeJob()];const loading=h.control.load();await flush();
  assert.equal(h.control.getState().workerLoading,true);assert.equal(h.control.getState().datasetLoading,false);assert.equal(h.control.getState().datasets.length,1);
  assert.equal(h.control.getState().job.state,'training');await h.tick();assert.equal(h.control.getState().job.state,'training');
  worker.resolve(response({targets:[h.fixture.target],profiles:[h.fixture.profile,currentProfile]}));await loading;
  assert.equal(h.control.getState().workerLoading,false);assert.equal(h.control.getState().loading,false);h.control.dispose();
});

test('Check GPU forces a fresh probe; refreshing prepared datasets does not probe the worker',async()=>{
  const h=harness();await h.control.load();await h.control.refreshDatasets();assert.equal(h.requests.filter(r=>r.url.startsWith('/api/reconstruction/worker')).length,1);
  await h.control.refresh({fresh:true});assert.equal(h.requests.filter(r=>r.url==='/api/reconstruction/worker?fresh=1').length,1);h.control.dispose();
});

test('Prepare auto-selects a new opaque prepared ID or the explicit returned dataset ID',async()=>{
  const h=harness();h.fixture.dataset.id='tank:ipad-may27-256-split';await h.control.load();
  const prepared={...h.fixture.dataset,id:'prepared:7c1dddec-49ca-4f46-bd24-f057ff800d7e'};
  h.routes.datasets=()=>response({datasets:[h.fixture.dataset,prepared]});await h.control.refreshDatasets({preferNew:true});
  assert.equal(h.control.getState().datasetId,prepared.id);assert.equal(buildRunPayload(h.control.getSelection()).datasetId,prepared.id);
  await h.control.refreshDatasets({preferNew:true,preferredId:h.fixture.dataset.id});assert.equal(h.control.getState().datasetId,h.fixture.dataset.id);h.control.dispose();
});

test('preparing another dataset does not switch the locked selection while a run is active',async()=>{
  const h=harness();h.fixture.jobs=[makeJob()];await h.control.load();
  h.routes.datasets=()=>response({datasets:[h.fixture.dataset,{...h.fixture.dataset,id:'prepared:new'}]});
  await h.control.refreshDatasets({preferNew:true});assert.equal(h.control.getState().datasetId,h.fixture.dataset.id);h.control.dispose();
});
