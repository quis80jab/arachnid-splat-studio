// V2.1 dispatch UI. RGB loss only; dataset initialization is reported separately.
export const ACTIVE_RUN_STATES = new Set(['queued','preparing','preflight','uploading','training','collecting','verifying','cancelling']);
export const TERMINAL_RUN_STATES = new Set(['completed','failed','cancelled','interrupted']);
const DEFAULTS = {iterations:7000,maxGaussians:500000};
const HARD_LIMITS = {minIterations:1,maxIterations:7000,minGaussians:50000,maxGaussians:1500000};
// Keep in-flight submissions visible across dialog close/reopen without cancelling work.
const submissions = new Map();
const display = value => typeof value === 'string' ? value : value?.message || value?.reason || '';
const workerReason = target => [display(target?.hint),display(target?.reason)].filter(Boolean).join(' · ');
export const blocksNewRun = job => job.cleanupPending===true||!TERMINAL_RUN_STATES.has(job.state);

export function initializationLabel(initialization){
  if(typeof initialization === 'string')return initialization;
  return initialization?.label || initialization?.kind || 'Initialization not reported';
}

export function runLimits(target,profile){
  return Object.fromEntries(Object.entries(HARD_LIMITS).map(([key,bound])=>{
    const advertised = [target?.limits?.[key],profile?.limits?.[key]].filter(Number.isSafeInteger);
    return [key,key.startsWith('min')?Math.max(bound,...advertised):Math.min(bound,...advertised)];
  }));
}
const optionBounds=limits=>[['iterations',limits.minIterations,limits.maxIterations],['maxGaussians',limits.minGaussians,limits.maxGaussians]];

export function runRefusal({captureId,target,profile,dataset,options=DEFAULTS,jobs=[],historyReady=true,pending=false}){
  if(!captureId)return 'No capture selected.';
  if(pending)return 'A run request is already being submitted for this capture.';
  if(!historyReady)return 'Check job history before starting another run.';
  if(jobs.some(job=>job.state==='cancelling'))return 'Cancellation is in progress. Wait for the worker to confirm it stopped.';
  if(jobs.some(job=>job.cleanupPending===true))return 'Remote cleanup is not confirmed. Cancel / reconcile the pending job before starting another run.';
  if(jobs.some(job=>!ACTIVE_RUN_STATES.has(job.state)&&!TERMINAL_RUN_STATES.has(job.state)))return 'A run has an unknown state for this capture. Refresh job history before starting another run.';
  if(jobs.some(job=>ACTIVE_RUN_STATES.has(job.state)))return 'This capture is already running. Cancel or wait for completion.';
  if(!dataset)return 'Prepare and select a dataset first.';
  if(dataset.available!==true)return display(dataset.reason)||'This prepared dataset is unavailable.';
  if(!target)return 'No CUDA target is advertised.';
  if(target.available!==true)return workerReason(target)||'This CUDA target is unavailable.';
  if(!target.jobKinds?.includes('reconstruct_v2'))return 'This target does not advertise reconstruct_v2.';
  if(!profile)return 'The target profile is not advertised.';
  if(profile.available!==true)return display(profile.reason)||'This binary profile is unavailable.';
  if(target.profileId!==profile.id)return 'This profile is not the verified profile advertised by the target.';
  if(dataset.profileId!==profile.id)return 'This dataset was prepared for a different or unspecified profile.';
  const limits=runLimits(target,profile);
  for(const [key,min,max] of optionBounds(limits)){
    const label=key==='iterations'?'Iterations':'Maximum Gaussians';
    if(min>max)return `${label} have no allowed range for the advertised target/profile limits.`;
    if(!Number.isSafeInteger(Number(options[key]))||Number(options[key])<min||Number(options[key])>max){
      return `${label} must be a whole number from ${min.toLocaleString()} to ${max.toLocaleString()}.`;
    }
  }
  return '';
}

export function buildRunPayload(input){
  const reason=runRefusal(input);if(reason)throw Error(reason);
  // Deliberately whitelist the bounded RGB controls. Depth flags and paths never cross this seam.
  return {id:input.captureId,datasetId:input.dataset.id,targetId:input.target.id,profileId:input.profile.id,
    options:{iterations:Number(input.options?.iterations??DEFAULTS.iterations),maxGaussians:Number(input.options?.maxGaussians??DEFAULTS.maxGaussians)}};
}

export function chooseRunJob(jobs){
  const stamp=job=>typeof job.started==='number'?job.started:Date.parse(job.started)||0;
  return [...jobs].sort((a,b)=>Number(blocksNewRun(b))-Number(blocksNewRun(a))||stamp(b)-stamp(a))[0]||null;
}

export function runJobPresentation(job){
  if(!job)return {text:'No reconstruction job for this capture yet.',progress:null,active:false,canCancel:false,completedRunId:null,log:'',tone:'neutral'};
  const known=ACTIVE_RUN_STATES.has(job.state)||TERMINAL_RUN_STATES.has(job.state);
  const active=ACTIVE_RUN_STATES.has(job.state)||job.cleanupPending===true,completedRunId=job.state==='completed'&&!job.cleanupPending&&typeof job.result?.runId==='string'&&job.result.runId?job.result.runId:null;
  const verifiedStep=completedRunId&&Number.isFinite(job.result?.gate?.iterations)?job.result.gate.iterations:null;
  const iteration=verifiedStep??job.iteration,total=verifiedStep??job.total;
  const counts=Number.isFinite(iteration)&&Number.isFinite(total)&&total>0?`${iteration.toLocaleString()} / ${total.toLocaleString()} iterations`:'';
  let progress=typeof job.progress==='number'&&Number.isFinite(job.progress)?Math.max(0,Math.min(1,job.progress)):null;
  if(progress===null&&counts&&job.state==='training')progress=Math.max(0,Math.min(1,job.iteration/job.total));
  if(completedRunId)progress=1;
  const unresolved=job.cleanupPending&&job.state!=='cancelling';
  const title=job.state==='cancelling'?'Cancelling · waiting for confirmed worker closure':unresolved?`${job.state} · remote cleanup unconfirmed; cancel to reconcile`:completedRunId?'Completed · artifact verified; quality gate not implied':job.state==='completed'?'Completed reported, but verified result ID is missing':known?job.state[0].toUpperCase()+job.state.slice(1):`Unknown job state: ${job.state||'missing'}`;
  const text=[title,job.stage?.toLowerCase()===job.state?.toLowerCase()?'':job.stage,counts,display(job.error)].filter(Boolean).join(' · ');
  const log=(Array.isArray(job.logTail)?job.logTail.map(line=>typeof line==='string'?line:display(line)).join('\n'):display(job.logTail)).slice(-16000);
  const tone=unresolved||!known||['failed','interrupted'].includes(job.state)||(job.state==='completed'&&!completedRunId)?'error':completedRunId?'completed':active?'processing':'neutral';
  return {text,progress,active,canCancel:active&&job.state!=='cancelling',completedRunId,log,tone};
}

// No DOM dependencies: lifecycle, races and payloads can be exercised without a server or GPU.
export function createReconstructionRunController({captureId,fetchImpl=globalThis.fetch,setTimer=setTimeout,clearTimer=clearTimeout,onChange=()=>{},onCompleted=async()=>{},submissionRegistry=submissions}){
  let disposed=false,timer=null,jobRevision=0,workerRevision=0,datasetRevision=0,historyRevision=0;
  const gets=new Set(),notified=new Set();
  let state={captureId,targets:[],profiles:[],datasets:[],jobs:[],job:null,targetId:'',profileId:'',datasetId:'',options:{...DEFAULTS},
    loading:true,workerLoading:false,datasetLoading:false,historyReady:false,submitting:false,cancelling:false,workerError:'',datasetError:'',jobError:'',actionError:'',resultError:''};
  function emit(patch={}){if(disposed)return;state={...state,...patch};onChange(state)}
  function selected(){return {captureId,target:state.targets.find(t=>t.id===state.targetId),profile:state.profiles.find(p=>p.id===state.profileId),dataset:state.datasets.find(d=>d.id===state.datasetId),options:state.options,jobs:state.jobs,historyReady:state.historyReady,pending:state.submitting||submissionRegistry.has(captureId)}}
  function stopTimer(){if(timer!==null)clearTimer(timer);timer=null}
  function schedule(){
    stopTimer();
    if(!disposed&&(runJobPresentation(state.job).active||!state.historyReady))timer=setTimer(()=>{timer=null;void poll()},2000);
  }
  async function json(url,{method='GET',body}={}){
    const abort=method==='GET'?new AbortController():null;if(abort)gets.add(abort);
    try{
      const response=await fetchImpl(url,{method,...(abort?{signal:abort.signal}:{}),...(body?{headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{})});
      let data;try{data=await response.json()}catch{throw Error(`Reconstruction API returned an unreadable response (HTTP ${response.status}).`)}
      if(!response.ok){const error=Error(display(data?.error)||display(data?.reason)||`Reconstruction request failed (HTTP ${response.status}).`);error.data=data;error.status=response.status;throw error}
      return data;
    }finally{if(abort)gets.delete(abort)}
  }
  function checkedJob(data,expectedId){
    const job=data?.job||data;
    if(!job?.id||typeof job.state!=='string'||job.captureId!==captureId||(expectedId&&job.id!==expectedId))throw Error('Job response does not match this capture and request. Refresh job history.');
    return job;
  }
  async function notifyCompleted(job){
    const runId=runJobPresentation(job).completedRunId;if(!runId||notified.has(runId)||disposed)return;
    notified.add(runId);
    try{await onCompleted(runId);if(!disposed)emit({resultError:''})}
    catch(error){notified.delete(runId);if(!disposed)emit({resultError:`Artifact verified, but the result review could not refresh: ${error.message}`})}
  }
  function acceptJob(job){
    const jobs=[job,...state.jobs.filter(j=>j.id!==job.id)];
    emit({jobs,job:chooseRunJob(jobs),jobError:'',historyReady:true});
    void notifyCompleted(job);schedule();
  }
  async function refreshJobs(){
    if(disposed)return;const revision=++historyRevision,jobVersion=jobRevision;
    try{
      const data=await json('/api/reconstruction/jobs?id='+encodeURIComponent(captureId));
      if(disposed||revision!==historyRevision||jobVersion!==jobRevision)return;
      if(!Array.isArray(data.jobs))throw Error('Job history is unavailable: invalid jobs response.');
      const jobs=data.jobs.map(job=>checkedJob(job)),job=chooseRunJob(jobs);
      emit({jobs,job,historyReady:true,jobError:''});
      if(job)void notifyCompleted(job);
    }catch(error){if(!disposed&&revision===historyRevision&&jobVersion===jobRevision)emit({historyReady:false,jobError:error.message})}
    finally{if(!disposed&&revision===historyRevision)schedule()}
  }
  async function poll(){
    if(disposed)return;
    if(!state.historyReady||!state.job)return refreshJobs();
    const id=state.job.id,revision=++jobRevision;
    try{
      const data=await json('/api/reconstruction/jobs/'+encodeURIComponent(id));
      if(disposed||revision!==jobRevision)return;
      acceptJob(checkedJob(data,id));
    }catch(error){if(!disposed&&revision===jobRevision){emit({jobError:`Status unavailable: ${error.message}. Retrying; backend work may still be running.`});schedule()}}
  }
  function chooseCatalogs(){
    const target=state.targets.find(t=>t.id===state.targetId)||state.targets.find(t=>t.id==='scanstation2')||state.targets.find(t=>t.available)||state.targets[0];
    const profileId=state.profileId||target?.profileId||state.profiles[0]?.id||'';
    const dataset=state.datasets.find(d=>d.id===state.datasetId)||state.datasets.find(d=>d.available&&d.profileId===profileId)||state.datasets[0];
    const limits=runLimits(target,state.profiles.find(p=>p.id===profileId));
    const options=Object.fromEntries(optionBounds(limits).map(([key,min,max])=>[key,min>max?state.options[key]:Math.max(min,Math.min(Number(state.options[key])||DEFAULTS[key],max))]));
    emit({targetId:target?.id||'',profileId,datasetId:dataset?.id||'',options});
  }
  async function refreshWorker({fresh=false}={}){
    if(disposed)return;const revision=++workerRevision;emit({workerLoading:true});
    try{
      const worker=await json('/api/reconstruction/worker'+(fresh?'?fresh=1':''));
      if(disposed||revision!==workerRevision)return;
      if(!Array.isArray(worker.targets)||!Array.isArray(worker.profiles))throw Error('Worker capability response is invalid.');
      emit({targets:worker.targets,profiles:worker.profiles,workerError:''});chooseCatalogs();
    }catch(error){if(!disposed&&revision===workerRevision)emit({targets:[],profiles:[],workerError:error.message})}
    finally{if(!disposed&&revision===workerRevision)emit({workerLoading:false})}
  }
  async function refreshDatasets({preferNew=false,preferredId}={}){
    if(disposed)return;const revision=++datasetRevision,previousIds=new Set(state.datasets.map(d=>d.id));emit({datasetLoading:true});
    try{
      const data=await json('/api/reconstruction/datasets?id='+encodeURIComponent(captureId));
      if(disposed||revision!==datasetRevision)return;
      if(!Array.isArray(data.datasets))throw Error('Prepared dataset response is invalid.');
      const prepared=data.datasets.find(d=>d.id===preferredId)||(preferNew?data.datasets.find(d=>d.available&&!previousIds.has(d.id)):null);
      const canSelectPrepared=prepared&&!state.submitting&&!state.jobs.some(blocksNewRun);
      emit({datasets:data.datasets,datasetError:'',...(canSelectPrepared?{datasetId:prepared.id}:{})});chooseCatalogs();
    }catch(error){if(!disposed&&revision===datasetRevision)emit({datasets:[],datasetError:error.message})}
    finally{if(!disposed&&revision===datasetRevision)emit({datasetLoading:false})}
  }
  async function settleSubmission(entry){
    emit({submitting:true});
    const result=await entry.promise;
    if(disposed)return;
    ++jobRevision;++historyRevision;
    emit({submitting:false});
    if(result.job){acceptJob(result.job);return}
    emit({actionError:result.error,historyReady:false});
    // A rejected POST may still have reached the worker. Reconcile, never automatically resubmit.
    await refreshJobs();
  }
  async function start(){
    if(disposed)return;
    let payload;
    try{payload=buildRunPayload(selected())}catch(error){emit({actionError:error.message});return}
    ++jobRevision;++historyRevision;stopTimer();emit({submitting:true,actionError:''});
    const entry={promise:null};submissionRegistry.set(captureId,entry);
    entry.promise=(async()=>{
      try{return {job:checkedJob(await json('/api/reconstruction/run',{method:'POST',body:payload}))}}
      catch(error){return {error:error.message}}
      finally{if(submissionRegistry.get(captureId)===entry)submissionRegistry.delete(captureId)}
    })();
    await settleSubmission(entry);
  }
  async function cancel(){
    if(disposed||state.cancelling||!runJobPresentation(state.job).canCancel)return;
    const id=state.job.id;++jobRevision;++historyRevision;stopTimer();emit({cancelling:true,actionError:''});
    try{
      const data=await json('/api/reconstruction/jobs/'+encodeURIComponent(id)+'/cancel',{method:'POST'});
      if(!disposed)acceptJob(checkedJob(data,id));
    }catch(error){if(!disposed)emit({actionError:`Cancellation was not confirmed: ${error.message}`})}
    finally{if(!disposed){emit({cancelling:false});schedule()}}
  }
  async function refresh({fresh=false}={}){
    if(disposed)return;
    await Promise.allSettled([refreshWorker({fresh}),refreshDatasets(),refreshJobs()]);
    if(!disposed)emit({loading:false});
  }
  async function load(){
    const pending=submissionRegistry.get(captureId);
    await Promise.allSettled([refresh(),pending?settleSubmission(pending):Promise.resolve()]);
  }
  function select(patch){
    if(disposed||state.submitting||state.cancelling||state.jobs.some(blocksNewRun))return;
    const next={...patch,actionError:''};
    if('targetId' in patch)next.profileId=state.targets.find(t=>t.id===patch.targetId)?.profileId||'';
    if(patch.options)next.options={...state.options,...patch.options};
    emit(next);
  }
  function dispose(){disposed=true;++jobRevision;++workerRevision;++datasetRevision;++historyRevision;stopTimer();for(const abort of gets)abort.abort();gets.clear()}
  return {load,refresh,refreshDatasets,start,cancel,select,dispose,getState:()=>state,getSelection:selected,retryResult:()=>notifyCompleted(state.job)};
}

const el=(tag,text,className)=>{const node=document.createElement(tag);if(text)node.textContent=text;if(className)node.className=className;return node};
export function workerCapabilityPresentation({targets=[],profiles=[],targetId,profileId,workerLoading=false,workerError=''}={}){
  if(workerLoading)return {text:'GPU · checking connection…',detail:'Checking the worker’s GPU and LichtFeld binary.',tone:'processing'};
  if(workerError)return {text:'GPU · connection unavailable',detail:workerError,tone:'error'};
  const target=targets.find(item=>item.id===targetId)||targets.find(item=>item.available)||targets[0];
  const profile=profiles.find(item=>item.id===(profileId||target?.profileId));
  const gpu=typeof target?.gpu==='string'?target.gpu:target?.gpu?.name||target?.gpu?.label;
  const ready=target?.available===true&&profile?.available===true&&target.profileId===profile.id&&target.jobKinds?.includes('reconstruct_v2');
  const needsLogin=target?.available===false&&target.diagnostics?.tailscale?.backendState==='NeedsLogin';
  return {text:ready?`GPU connected · ${gpu||target.label||target.id}`:needsLogin?'GPU · Tailscale sign-in required':target?.available===true?'GPU reachable · LichtFeld unavailable':'GPU · unavailable',
    detail:[target?.label||target?.id,gpu,profile?.label||profile?.id,workerReason(target),display(profile?.reason),!target?'No CUDA target is advertised.':''].filter(Boolean).join(' · '),
    tone:ready?'completed':'error'};
}

// The workspace badge probes capability without a recording, audit, dataset, or open dialog.
export function mountReconstructionWorkerIndicator(parent,{fetchImpl=globalThis.fetch}={}){
  const button=el('button','GPU · checking connection…','btn reconstruction-worker-indicator');button.type='button';button.setAttribute('aria-label','Check GPU connection');parent.append(button);
  let disposed=false,revision=0,abort=null;
  const render=state=>{if(disposed)return;const view=workerCapabilityPresentation(state);button.textContent=view.text;button.title=view.detail+' Click to check again.';button.dataset.tone=view.tone;button.setAttribute('aria-label',view.text+'. Check GPU connection');button.disabled=!!state.workerLoading};
  async function refresh(){
    if(disposed)return;const version=++revision;abort?.abort();abort=new AbortController();render({workerLoading:true});
    try{
      const response=await fetchImpl('/api/reconstruction/worker?fresh=1',{signal:abort.signal}),data=await response.json();
      if(!response.ok)throw Error(display(data?.error)||`Worker request failed (HTTP ${response.status}).`);
      if(!Array.isArray(data.targets)||!Array.isArray(data.profiles))throw Error('Worker capability response is invalid.');
      if(!disposed&&version===revision)render(data);
    }catch(error){if(!disposed&&version===revision)render({workerError:error.message})}
  }
  button.onclick=refresh;void refresh();return {refresh,dispose(){disposed=true;++revision;abort?.abort();button.remove()}};
}

function fillSelect(node,items,value,emptyLabel){
  const signature=JSON.stringify(items.map(item=>[item.id,item.label,item.available]));
  if(node.dataset.items!==signature){
    node.replaceChildren();
    for(const item of items){const option=el('option',`${item.label||item.id}${item.available===false?' · unavailable':''}`);option.value=item.id;node.append(option)}
    if(!items.length){const option=el('option',emptyLabel);option.value='';node.append(option)}
    node.dataset.items=signature;
  }
  node.value=value;
}

export function mountReconstructionRun(parent,capture,{onCompleted,...dependencies}={}){
  const section=el('section',null,'reconstruction-run');section.setAttribute('aria-label','Run LichtFeld on CUDA');
  section.append(el('h3','Run LichtFeld'));
  const readiness=el('div',null,'reconstruction-readiness'),gpuStatus=el('span','GPU · checking connection…','reconstruction-badge'),datasetStatus=el('span','Dataset · checking…','reconstruction-badge');
  readiness.setAttribute('role','status');readiness.setAttribute('aria-live','polite');readiness.append(gpuStatus,datasetStatus);
  const fields=el('div',null,'reconstruction-run-fields');
  function field(title,tag){const label=el('label',title),input=el(tag);input.setAttribute('aria-label',title);label.append(input);fields.append(label);return input}
  const dataset=field('Prepared dataset','select'),target=field('CUDA target','select'),profile=field('Binary profile','select');
  const iterations=field('Iterations','input'),gaussians=field('Maximum Gaussians','input');
  for(const input of [iterations,gaussians]){input.type='number';input.step='1'}
  const metadata=el('p',null,'muted'),capability=el('p',null,'muted'),refusal=el('p',null,'reconstruction-warning');
  const actions=el('div',null,'reconstruction-run-actions'),run=el('button','Run LichtFeld','btn primary'),cancel=el('button','Cancel run','btn'),refresh=el('button','Check GPU / retry','btn');
  for(const button of [run,cancel,refresh])button.type='button';actions.append(run,cancel,refresh);
  const status=el('p',null,'reconstruction-run-status');status.setAttribute('role','status');status.setAttribute('aria-live','polite');
  const progress=el('progress');progress.max=1;progress.setAttribute('aria-label','CUDA run progress');
  const logDetails=el('details'),log=el('pre');log.setAttribute('aria-label','Worker log tail');logDetails.append(el('summary','Worker log tail'),log);
  const advanced=el('details',null,'reconstruction-run-options'),advancedFields=el('div',null,'reconstruction-run-fields');
  for(const input of [profile,iterations,gaussians])advancedFields.append(input.parentElement);
  advanced.append(el('summary','Training options · RGB only, depth loss off'),advancedFields,metadata,capability);
  section.append(readiness,fields,actions,refusal,advanced,status,progress,logDetails,el('p','Closing this dialog stops status polling. Backend work continues; reopen to resume.','muted'));parent.append(section);
  const controller=createReconstructionRunController({captureId:capture.id,...dependencies,onCompleted,onChange:state=>{
    if(!section.isConnected)return;
    fillSelect(dataset,state.datasets,state.datasetId,'No prepared datasets');fillSelect(target,state.targets,state.targetId,'No advertised CUDA targets');
    fillSelect(profile,state.profiles,state.profileId,'No advertised binary profiles');
    const selected=controller.getSelection(),limits=runLimits(selected.target,selected.profile),view=runJobPresentation(state.job);
    if(document.activeElement!==iterations)iterations.value=state.options.iterations;if(document.activeElement!==gaussians)gaussians.value=state.options.maxGaussians;
    iterations.min=limits.minIterations;iterations.max=limits.maxIterations;gaussians.min=limits.minGaussians;gaussians.max=limits.maxGaussians;
    const busy=state.loading||state.submitting||state.cancelling||state.jobs.some(blocksNewRun);
    for(const input of [dataset,target,profile,iterations,gaussians])input.disabled=busy;
    const d=selected.dataset;
    metadata.textContent=d?`${d.frames??'—'} frames · ${d.trainFrames??'—'} train / ${d.heldoutFrames??'—'} held out · scale: ${d.scaleSource||'not reported'} · initialization: ${initializationLabel(d.initialization)} · test every: ${d.testEvery??'not reported'}`:'Use Prepare dataset below to sample this recording and recover camera poses.';
    const gpuView=workerCapabilityPresentation(state);gpuStatus.textContent=gpuView.text;gpuStatus.title=gpuView.detail;gpuStatus.dataset.tone=gpuView.tone;
    datasetStatus.textContent=state.datasetLoading?'Dataset · checking…':d?.available===true?`Dataset prepared · ${d.frames??'—'} frames`:d?'Dataset · unavailable':'Dataset · preparation needed';
    datasetStatus.dataset.tone=state.datasetLoading?'processing':d?.available===true?'completed':'warning';
    const gpu=typeof selected.target?.gpu==='string'?selected.target.gpu:selected.target?.gpu?.name||selected.target?.gpu?.label;
    capability.textContent=[state.workerLoading?'Checking GPU availability; this can take about 20 seconds…':'',selected.target?`${selected.target.label||selected.target.id} · ${gpu||'GPU not reported'}`:'',selected.profile?`${selected.profile.label||selected.profile.id} · ${selected.profile.id}`:'',
      selected.target?.available===true&&selected.profile?.available===true&&selected.target.profileId===selected.profile.id?'Verified target/profile advertised by worker':'',
      workerReason(selected.target),display(selected.profile?.reason),d?.available===false?display(d.reason):''].filter(Boolean).join(' · ');
    const reason=state.loading?'Checking prepared datasets, worker and saved jobs…':runRefusal(selected);
    const errors=[state.workerError,state.datasetError,state.jobError,state.actionError,state.resultError,reason].filter(Boolean);
    refusal.textContent=[...new Set(errors)].join(' ');refusal.hidden=!errors.length;
    run.disabled=!!reason||busy||state.workerLoading||state.datasetLoading;cancel.hidden=!view.active;cancel.disabled=!view.canCancel||state.cancelling;
    cancel.textContent=state.cancelling||state.job?.state==='cancelling'?'Cancelling…':state.job?.cleanupPending?'Cancel / reconcile':'Cancel run';
    refresh.disabled=state.loading||state.workerLoading||state.datasetLoading||state.submitting||state.cancelling;refresh.textContent=state.workerLoading?'Checking GPU…':'Check GPU / retry';
    status.textContent=state.submitting?'Submitting bounded RGB reconstruction…':view.text;
    section.dataset.state=state.job?.state||'idle';
    section.dataset.tone=state.submitting?'processing':view.tone;
    progress.hidden=!state.job&&!state.submitting;if(state.submitting||view.progress===null)progress.removeAttribute('value');else progress.value=view.progress;
    logDetails.hidden=!view.log;log.textContent=view.log;
  }});
  dataset.onchange=()=>controller.select({datasetId:dataset.value});target.onchange=()=>controller.select({targetId:target.value});profile.onchange=()=>controller.select({profileId:profile.value});
  iterations.oninput=()=>controller.select({options:{iterations:iterations.value}});gaussians.oninput=()=>controller.select({options:{maxGaussians:gaussians.value}});
  run.onclick=()=>controller.start();cancel.onclick=()=>controller.cancel();refresh.onclick=async()=>{await controller.refresh({fresh:true});await controller.retryResult()};
  void controller.load();return controller;
}
