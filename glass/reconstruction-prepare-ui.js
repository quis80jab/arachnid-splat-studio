// Dataset preparation is local sampling + COLMAP. It never dispatches GPU training.
export const ACTIVE_PREPARE_STATES = new Set(['queued','preparing']);
export const TERMINAL_PREPARE_STATES = new Set(['completed','failed','cancelled','interrupted']);
const submissions = new Map();
const display = value => typeof value === 'string' ? value : value?.message || value?.reason || '';
const blocksPreparation = job => !TERMINAL_PREPARE_STATES.has(job.state);
const stamp = job => typeof job.started === 'number' ? job.started : Date.parse(job.started) || 0;
export function colorTopics(audit){
  return (audit?.topics || []).filter(topic => topic.role === 'color' && typeof topic.topic === 'string' && topic.topic && topic.count > 0);
}
export function poseTopics(audit){
  return (audit?.topics || []).filter(topic => topic.role === 'pose' && typeof topic.topic === 'string' && topic.topic && topic.count > 0);
}
export function parsePoseSourceKey(key){
  if(typeof key!=='string'||!key)return null;
  const tab=key.indexOf('\t');if(tab<1)return null;
  const captureId=key.slice(0,tab),topic=key.slice(tab+1);
  if(!captureId||typeof topic!=='string'||!topic.startsWith('/'))return null;
  return {captureId,topic};
}
export function posePickerOptions(state){
  const options=[{value:'',label:'Recover with COLMAP (default)'}];
  for(const t of state.poseTopics||[])options.push({value:`${state.captureId}\t${t.topic}`,label:`${t.topic} · this recording`});
  for(const c of state.poseCandidates||[])for(const topic of c.topics||[])options.push({value:`${c.id}\t${topic}`,label:`${topic} · ${c.name}`});
  return options;
}
export function choosePrepareJob(jobs){
  return [...jobs].sort((a,b) => Number(blocksPreparation(b))-Number(blocksPreparation(a)) || stamp(b)-stamp(a))[0] || null;
}
export function prepareJobPresentation(job){
  if(!job)return {text:'Choose a color channel to build a dataset.',active:false,canCancel:false,datasetId:null,log:'',tone:'neutral'};
  const active=ACTIVE_PREPARE_STATES.has(job.state),known=active||TERMINAL_PREPARE_STATES.has(job.state);
  const cancelling=active&&/^cancell?ing\b/i.test(display(job.stage));
  const datasetId=job.state==='completed'&&typeof job.result?.datasetId==='string'&&job.result.datasetId ? job.result.datasetId : null;
  const title=cancelling?'Cancelling preparation':datasetId?'Dataset prepared · ready to select for LichtFeld':job.state==='completed'?'Preparation completed, but the dataset ID is missing':known?job.state[0].toUpperCase()+job.state.slice(1):`Unknown preparation state: ${job.state||'missing'}`;
  const log=(Array.isArray(job.logTail)?job.logTail.map(display).join('\n'):display(job.logTail)).slice(-16000);
  return {text:[...new Set([title,job.stage===job.state?'':display(job.stage),display(job.error)].filter(Boolean))].join(' · '),active,cancelling,canCancel:active&&!cancelling,datasetId,log,
    tone:!known||['failed','interrupted'].includes(job.state)||(job.state==='completed'&&!datasetId)?'error':datasetId?'completed':active?'processing':'neutral'};
}
export function prepareRefusal(state){
  if(!state.captureId)return 'No recording selected.';
  if(state.submitting)return 'A preparation request is already being submitted.';
  if(state.cancelling)return 'Waiting for preparation cancellation.';
  if(!state.historyReady)return 'Checking saved preparation jobs before starting another.';
  if(state.jobs.some(blocksPreparation))return 'Preparation is already active or its status is unknown. Wait, cancel, or refresh its status.';
  if(state.auditLoading)return 'Reading the recording’s color channels…';
  if(state.auditError)return `Color channels unavailable: ${state.auditError}. Retry recording audit.`;
  if(!state.topics.length)return 'This recording has no recorded color channel with frames to prepare.';
  if(!state.topics.some(topic=>topic.topic===state.topic))return 'Select a recorded color channel.';
  const count=Number(state.maxFrames);
  if(!Number.isSafeInteger(count)||count<8||count>400)return 'Sample frames must be a whole number from 8 to 400.';
  if(state.poseSourceKey&&!parsePoseSourceKey(state.poseSourceKey))return 'Choose a valid pose source, or Recover with COLMAP.';
  return '';
}
export function buildPreparePayload(state){
  const reason=prepareRefusal(state);if(reason)throw Error(reason);
  const payload={id:state.captureId,topic:state.topic,maxFrames:Number(state.maxFrames)};
  const pose=parsePoseSourceKey(state.poseSourceKey);
  if(pose)payload.poseSource=pose;
  return payload;
}

// All I/O and timers are injected so races can be tested without a server or GPU.
export function createReconstructionPrepareController({captureId,fetchImpl=globalThis.fetch,setTimer=setTimeout,clearTimer=clearTimeout,
  onChange=()=>{},onCompleted=async()=>{},submissionRegistry=submissions}){
  let disposed=false,timer=null,revision=0,auditRevision=0;
  const gets=new Set(),notified=new Set();
  let state={captureId,topics:[],topic:'',maxFrames:32,auditLoading:true,auditError:'',historyReady:false,historyLoading:false,
    jobs:[],job:null,submitting:false,cancelling:false,jobError:'',actionError:'',resultError:'',poseTopics:[],poseSourceKey:'',poseCandidates:[]};
  function emit(patch={}){if(disposed)return;state={...state,...patch};onChange(state)}
  function stopTimer(){if(timer!==null)clearTimer(timer);timer=null}
  function schedule(){
    stopTimer();
    if(!disposed&&!state.submitting&&!state.cancelling&&(!state.historyReady||state.jobs.some(blocksPreparation)))
      timer=setTimer(()=>{timer=null;void poll()},2000);
  }
  async function json(url,{method='GET',body}={}){
    const abort=method==='GET'?new AbortController():null;if(abort)gets.add(abort);
    try{
      const response=await fetchImpl(url,{method,...(abort?{signal:abort.signal}:{}),...(body?{headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{})});
      let data;try{data=await response.json()}catch{throw Error(`Preparation API returned an unreadable response (HTTP ${response.status}).`)}
      if(!response.ok)throw Error(display(data?.error)||`Preparation request failed (HTTP ${response.status}).`);
      return data;
    }finally{if(abort)gets.delete(abort)}
  }
  function checkedJob(data,id){
    const job=data?.job||data;
    if(!job?.id||typeof job.state!=='string'||job.captureId!==captureId||(id&&job.id!==id))
      throw Error('Preparation job does not match this recording and request.');
    const previous=state.jobs.find(item=>item.id===job.id);
    if(previous?.sourceSignature&&job.sourceSignature!==previous.sourceSignature)
      throw Error('Preparation job source signature changed. Refresh the recording before using this result.');
    return job;
  }
  async function notifyCompleted(job){
    const id=prepareJobPresentation(job).datasetId;if(!id||disposed||notified.has(id))return;
    notified.add(id);
    try{await onCompleted(id,job.result);if(!disposed)emit({resultError:''})}
    catch(error){notified.delete(id);if(!disposed)emit({resultError:`Dataset prepared, but the dataset list could not refresh: ${error.message}`})}
  }
  function acceptJob(job){
    const jobs=[job,...state.jobs.filter(item=>item.id!==job.id)];
    emit({jobs,job:choosePrepareJob(jobs),historyReady:true,jobError:''});void notifyCompleted(job);schedule();
  }
  async function refreshJobs(){
    if(disposed||state.submitting||state.cancelling)return;
    const version=++revision;stopTimer();emit({historyLoading:true});
    try{
      const data=await json('/api/reconstruction/prepare-jobs?id='+encodeURIComponent(captureId));
      if(disposed||version!==revision)return;
      if(!Array.isArray(data.jobs))throw Error('Invalid preparation job history.');
      const jobs=data.jobs.map(job=>checkedJob(job)),job=choosePrepareJob(jobs);
      emit({jobs,job,historyReady:true,jobError:''});
      // An active/failed newer job must not hide an already completed dataset on reopen.
      const completed=jobs.filter(item=>prepareJobPresentation(item).datasetId).sort((a,b)=>stamp(b)-stamp(a))[0];
      if(completed)void notifyCompleted(completed);
    }catch(error){if(!disposed&&version===revision)emit({historyReady:false,jobError:error.message})}
    finally{if(!disposed&&version===revision){emit({historyLoading:false});schedule()}}
  }
  async function poll(){
    if(disposed||state.submitting||state.cancelling)return;
    if(!state.historyReady||!state.job)return refreshJobs();
    const id=state.job.id,version=++revision;stopTimer();
    try{
      const data=await json('/api/reconstruction/prepare-jobs/'+encodeURIComponent(id));
      if(disposed||version!==revision)return;acceptJob(checkedJob(data,id));
    }catch(error){if(!disposed&&version===revision){emit({jobError:`Preparation status unavailable: ${error.message}. Retrying; work may still be running.`});schedule()}}
  }
  function setAudit(audit,{loading=false,error=''}={}){
    if(disposed)return;++auditRevision;
    const topics=colorTopics(audit),poses=poseTopics(audit);
    const keepPose=state.poseSourceKey&&posePickerOptions({...state,poseTopics:poses}).some(o=>o.value===state.poseSourceKey);
    emit({topics,poseTopics:poses,poseSourceKey:keepPose?state.poseSourceKey:'',topic:topics.some(item=>item.topic===state.topic)?state.topic:topics[0]?.topic||'',auditLoading:loading,auditError:error});
  }
  async function loadAudit(){
    if(disposed)return;const version=++auditRevision;emit({auditLoading:true,auditError:''});
    try{
      const audit=await json('/api/reconstruction?id='+encodeURIComponent(captureId));
      if(disposed||version!==auditRevision)return;
      if(!Array.isArray(audit?.topics))throw Error('Invalid recording audit.');
      setAudit(audit);
    }catch(error){if(!disposed&&version===auditRevision)setAudit(null,{error:error.message})}
  }
  async function settleSubmission(entry){
    emit({submitting:true});const result=await entry.promise;if(disposed)return;
    ++revision;emit({submitting:false,historyLoading:false});
    if(result.job){acceptJob(result.job);return}
    emit({actionError:result.error,historyReady:false});
    // A failed POST response may still have started work. Reconcile without resubmission.
    await refreshJobs();
  }
  async function start(){
    if(disposed)return;
    let payload;
    try{payload=buildPreparePayload({...state,submitting:state.submitting||submissionRegistry.has(captureId)})}
    catch(error){emit({actionError:error.message});return}
    ++revision;stopTimer();emit({submitting:true,historyLoading:false,actionError:'',resultError:''});
    const entry={promise:null};submissionRegistry.set(captureId,entry);
    entry.promise=(async()=>{
      try{return {job:checkedJob(await json('/api/reconstruction/prepare-jobs',{method:'POST',body:payload}))}}
      catch(error){return {error:error.message}}
      finally{if(submissionRegistry.get(captureId)===entry)submissionRegistry.delete(captureId)}
    })();
    await settleSubmission(entry);
  }
  async function cancel(){
    if(disposed||state.submitting||state.cancelling||!prepareJobPresentation(state.job).canCancel)return;
    const id=state.job.id;++revision;stopTimer();emit({cancelling:true,historyLoading:false,actionError:''});
    try{const data=await json('/api/reconstruction/prepare-jobs/'+encodeURIComponent(id)+'/cancel',{method:'POST'});if(!disposed)acceptJob(checkedJob(data,id))}
    catch(error){if(!disposed)emit({actionError:`Cancellation was not confirmed: ${error.message}`})}
    finally{if(!disposed){emit({cancelling:false});schedule()}}
  }
  async function loadPoseCandidates(){
    try{
      const catalog=await json('/api/catalog');if(disposed)return;
      const items=(catalog?.items||[]).filter(i=>i.id!==captureId&&['mcap','bag'].includes(i.kind)&&/pose|colmap|slam|odom/i.test(`${i.name} ${i.source||''}`));
      const candidates=[];
      for(const item of items.slice(0,12)){
        try{const t=await json('/api/topics/'+encodeURIComponent(item.id));const poses=(t?.topics||[]).filter(x=>/PoseStamped|Odometry/.test(x.schema||'')&&x.count>0).map(x=>x.topic);if(poses.length)candidates.push({id:item.id,name:item.name,topics:poses})}catch{}
      }
      if(!disposed)emit({poseCandidates:candidates});
    }catch{}
  }
  async function load(){
    const pending=submissionRegistry.get(captureId);
    // Subscribe to a pending POST first so an older history snapshot cannot overwrite it.
    await (pending?settleSubmission(pending):refreshJobs());
  }
  function select(patch){
    if(disposed||state.submitting||state.cancelling||state.jobs.some(blocksPreparation))return;
    emit({...('topic' in patch?{topic:patch.topic}:{}),...('maxFrames' in patch?{maxFrames:patch.maxFrames}:{}),...('poseSourceKey' in patch?{poseSourceKey:patch.poseSourceKey}:{}),actionError:''});
  }
  function dispose(){disposed=true;++revision;++auditRevision;stopTimer();for(const abort of gets)abort.abort();gets.clear()}
  return {load,refreshJobs,loadAudit,setAudit,poll,start,cancel,select,loadPoseCandidates,dispose,getState:()=>state,
    retryResult:()=>notifyCompleted([...state.jobs].filter(job=>prepareJobPresentation(job).datasetId).sort((a,b)=>stamp(b)-stamp(a))[0])};
}

const el=(tag,text,className)=>{const node=document.createElement(tag);if(text)node.textContent=text;if(className)node.className=className;return node};
export function mountReconstructionPrepare(parent,capture,{onCompleted,onRetryAudit,...dependencies}={}){
  const section=el('section',null,'reconstruction-prepare');section.setAttribute('aria-label','Prepare dataset');section.tabIndex=-1;
  section.append(el('h3','Prepare dataset'),el('p','Sample color frames → recover camera poses with COLMAP → prepare a LichtFeld dataset. Choose Run LichtFeld separately when ready.','muted'));
  const fields=el('div',null,'reconstruction-prepare-fields');
  const topicLabel=el('label','Recorded color channel'),topic=el('select');topic.setAttribute('aria-label','Preparation color channel');topicLabel.append(topic);
  const countLabel=el('label','Sample frames'),count=el('input');count.type='number';count.min='8';count.max='400';count.step='1';count.value='32';count.setAttribute('aria-label','Preparation sample frames');const countHint=el('small','More frames = slower COLMAP, better geometry (8–400; 32 is a fast default).');countHint.className='prepare-hint';countLabel.append(count,countHint);const poseLabel=el('label','Pose source'),pose=el('select');pose.setAttribute('aria-label','Preparation pose source');const poseHint=el('small','Use recorded poses (SLAM/ARKit/recovered) to skip COLMAP pose estimation.');poseHint.className='prepare-hint';poseLabel.append(pose,poseHint);fields.append(topicLabel,countLabel,poseLabel);
  const actions=el('div',null,'reconstruction-run-actions'),prepare=el('button','Prepare dataset','btn primary'),cancel=el('button','Cancel preparation','btn'),refresh=el('button','Refresh preparation','btn'),retryAudit=el('button','Retry recording audit','btn');
  for(const button of [prepare,cancel,refresh,retryAudit])button.type='button';actions.append(prepare,cancel,refresh,retryAudit);
  const status=el('p',null,'reconstruction-prepare-status'),warning=el('p',null,'reconstruction-warning');status.setAttribute('role','status');status.setAttribute('aria-live','polite');
  const progress=el('progress');progress.setAttribute('aria-label','Dataset preparation progress');
  const details=el('details'),log=el('pre');details.append(el('summary','Preparation log'),log);
  section.append(fields,actions,status,progress,warning,details);parent.append(section);
  const controller=createReconstructionPrepareController({captureId:capture.id,...dependencies,onCompleted,onChange:state=>{
    if(!section.isConnected)return;
    const signature=JSON.stringify(state.topics.map(item=>[item.topic,item.count]));
    if(topic.dataset.items!==signature){
      topic.replaceChildren();
      for(const item of state.topics){const option=el('option',`${item.topic} · ${Number(item.count).toLocaleString()} frames`);option.value=item.topic;topic.append(option)}
      if(!state.topics.length){const option=el('option',state.auditLoading?'Reading color channels…':'No recorded color channels');option.value='';topic.append(option)}
      topic.dataset.items=signature;
    }
    topic.value=state.topic;if(document.activeElement!==count)count.value=state.maxFrames;
    const poseSig=JSON.stringify(posePickerOptions(state).map(o=>[o.value,o.label]));
    if(pose.dataset.items!==poseSig){pose.replaceChildren();for(const o of posePickerOptions(state)){const option=el('option',o.label);option.value=o.value;pose.append(option)}pose.dataset.items=poseSig;}
    pose.value=state.poseSourceKey;
    const view=prepareJobPresentation(state.job),reason=prepareRefusal(state),busy=state.submitting||state.cancelling||state.jobs.some(blocksPreparation);
    prepare.disabled=!!reason;prepare.textContent=state.submitting?'Starting preparation…':view.active?'Preparing dataset…':'Prepare dataset';
    topic.disabled=busy||state.auditLoading||!state.topics.length;count.disabled=busy;pose.disabled=busy||state.auditLoading;
    cancel.hidden=!view.active;cancel.disabled=state.cancelling||!view.canCancel;cancel.textContent=state.cancelling||view.cancelling?'Cancelling…':'Cancel preparation';
    refresh.disabled=state.historyLoading||state.submitting||state.cancelling;retryAudit.hidden=!state.auditError;retryAudit.disabled=state.auditLoading;
    status.textContent=state.submitting?'Starting color sampling and pose recovery…':state.cancelling?'Cancelling preparation…':view.text;
    section.dataset.state=state.job?.state||'idle';section.dataset.tone=state.submitting||state.cancelling?'processing':view.tone;
    progress.hidden=!view.active&&!state.submitting&&!state.cancelling;
    warning.textContent=[...new Set([state.jobError,state.actionError,state.resultError,reason].filter(Boolean))].join(' ');warning.hidden=!warning.textContent;
    log.textContent=view.log;details.hidden=!view.log;
  }});
  topic.onchange=()=>controller.select({topic:topic.value});count.oninput=()=>controller.select({maxFrames:count.value});pose.onchange=()=>controller.select({poseSourceKey:pose.value});
  prepare.onclick=()=>controller.start();cancel.onclick=()=>controller.cancel();
  refresh.onclick=async()=>{await controller.refreshJobs();await controller.retryResult()};retryAudit.onclick=()=>onRetryAudit?onRetryAudit():controller.loadAudit();
  // Construction does not emit; load starts only after all callbacks have their bindings.
  void controller.load();void controller.loadPoseCandidates();return {...controller,focus:()=>section.focus({preventScroll:false})};
}
