// Shared browser/server progress policy. Byte ETA applies only to the current transfer.
const TRANSFERS=new Set(['uploading','downloading']);
const TERMINAL=new Set(['done','failed','cancelled']);
export function createImportProgress({now=()=>performance.now(),onChange=()=>{},windowMs=5000,stallMs=8000}={}){
 let phase='preparing',receivedBytes=0,totalBytes=null,error='',samples=[],lastAdvance=null;
 function snapshot(){
  const time=now(),transfer=TRANSFERS.has(phase);let rateBytesPerSecond=null;
  const recent=samples.filter(s=>time-s.time<=windowMs);
  if(transfer&&lastAdvance!=null&&time-lastAdvance<stallMs&&recent.length>1){
   const first=recent[0],last=recent.at(-1),seconds=(time-first.time)/1000;
   if(seconds>0&&last.bytes>first.bytes)rateBytesPerSecond=(last.bytes-first.bytes)/seconds;
  }
  const fraction=transfer&&totalBytes!=null?Math.min(1,receivedBytes/totalBytes):null;
  const etaSeconds=transfer&&totalBytes!=null&&receivedBytes<totalBytes&&rateBytesPerSecond>0?(totalBytes-receivedBytes)/rateBytesPerSecond:null;
  return {phase,receivedBytes,totalBytes,rateBytesPerSecond,etaSeconds,fraction,error,terminal:TERMINAL.has(phase)};
 }
 const emit=()=>{const state=snapshot();onChange(state);return state};
 return {
  phase(next){if(TERMINAL.has(phase)||phase==='cancelling')return snapshot();if(next!==phase){phase=next;samples=[];lastAdvance=null;if(TRANSFERS.has(next)){receivedBytes=0;totalBytes=null;samples=[{time:now(),bytes:0}]}}return emit()},
  transfer(received,total=null){
   if(!TRANSFERS.has(phase)||!Number.isSafeInteger(received)||received<receivedBytes)return snapshot();
   const time=now();if(received>receivedBytes)lastAdvance=time;receivedBytes=received;
   totalBytes=Number.isSafeInteger(total)&&total>0&&total>=received?total:null;
   samples=samples.filter(s=>time-s.time<=windowMs);
   if(!samples.length||samples.at(-1).time!==time)samples.push({time,bytes:received});else samples.at(-1).bytes=received;
   return emit();
  },
  finish(next='done',message=''){if(!TERMINAL.has(next))throw Error('Expected a terminal import state');if(!TERMINAL.has(phase)){phase=next;error=message}return emit()},
  snapshot,
 };
}
export function formatImportProgress(p){
 const bytes=n=>n>=1024**3?`${(n/1024**3).toFixed(2)} GB`:n>=1024**2?`${(n/1024**2).toFixed(1)} MB`:n>=1024?`${(n/1024).toFixed(1)} KB`:`${n} B`;
 const labels={preparing:'Preparing import',uploading:'Uploading',downloading:'Downloading',indexing:'Indexing recording',cancelling:'Cancelling import',done:'Import complete',failed:'Import failed',cancelled:'Import cancelled'};
 let text=labels[p.phase]||'Preparing import';
 if(TRANSFERS.has(p.phase)){
  text+=` · ${bytes(p.receivedBytes)}${p.totalBytes!=null?' / '+bytes(p.totalBytes):' received'}`;
  if(p.rateBytesPerSecond>0)text+=` · ${bytes(Math.round(p.rateBytesPerSecond))}/s`;
  text+=p.etaSeconds!=null?` · about ${Math.ceil(p.etaSeconds)<60?Math.ceil(p.etaSeconds)+'s':Math.ceil(p.etaSeconds/60)+'m'} remaining`:' · ETA unavailable';
 }else if(!p.terminal)text+=' · ETA unavailable';
 return p.error?`${text} · ${p.error}`:text;
}
export function mountImportProgress(host,{onCancel=()=>{},document=host.ownerDocument}={}){
 const panel=document.createElement('section');panel.className='capture-import-progress';panel.setAttribute('aria-label','Recording import');
 const bar=document.createElement('progress');bar.max=1;bar.setAttribute('aria-label','Recording transfer progress');
 const status=document.createElement('p');status.setAttribute('role','status');status.setAttribute('aria-live','polite');
 const cancel=document.createElement('button');cancel.type='button';cancel.textContent='Cancel import';cancel.addEventListener('click',onCancel);
 panel.append(bar,status,cancel);host.append(panel);
 return {update(p){status.textContent=formatImportProgress(p);bar.hidden=p.terminal;bar.removeAttribute('value');if(p.fraction!=null)bar.value=p.fraction;cancel.hidden=p.terminal;cancel.disabled=p.phase==='cancelling';panel.dataset.phase=p.phase},destroy(){panel.remove()}};
}
// Dependency-injected job state. It owns no filesystem paths or user records.
export function createImportJobStore({idFactory,now=()=>performance.now(),maxJobs=128,maxActive=2}={}){
 const jobs=new Map();
 const publicJob=j=>({id:j.id,name:j.name,state:j.state,...j.progress.snapshot(),item:j.item||null});
 function get(id){const job=jobs.get(id);if(!job)throw Object.assign(Error('Import status is unavailable; the server may have restarted. Refresh recordings before retrying.'),{status:404});return publicJob(job)}
 return {
  start(name,run){
   const active=[...jobs.values()].filter(j=>!TERMINAL.has(j.state));if(active.length>=maxActive)throw Object.assign(Error('Wait for a current import to finish or cancel it.'),{status:409});
   if(jobs.size>=maxJobs){for(const [id,j] of jobs)if(TERMINAL.has(j.state)){jobs.delete(id);break}}
   const id=idFactory(),controller=new AbortController(),progress=createImportProgress({now});
   const job={id,name,state:'processing',controller,progress};jobs.set(id,job);
   job.task=Promise.resolve().then(()=>run({id,signal:controller.signal,progress})).then(item=>{
    // Publication is the run callback's commit point. Late cancellation cannot undo it.
    job.item=item;job.state='done';progress.finish('done');
   },error=>{job.state=controller.signal.aborted?'cancelled':'failed';progress.finish(job.state,error?.message||'Import could not finish')});
   return {job:publicJob(job),task:job.task};
  },get,list:()=>[...jobs.values()].map(publicJob),
  cancel(id){const job=jobs.get(id);get(id);if(!TERMINAL.has(job.state)){job.state='cancelling';job.progress.phase('cancelling');job.controller.abort(new DOMException('Import cancelled','AbortError'))}return publicJob(job)},
  cancelAll(){for(const [id,j] of jobs)if(!TERMINAL.has(j.state))this.cancel(id)},
 };
}
export async function importCloudCapture(spec,{signal,onProgress=()=>{},fetchImpl=globalThis.fetch,pollMs=300,wait=ms=>new Promise(r=>setTimeout(r,ms))}={}){
 signal?.throwIfAborted();let id=null,cancelSent=false,confirmedTerminal=false,lastStatus={phase:'preparing',terminal:false,receivedBytes:0,totalBytes:null,fraction:null,etaSeconds:null};
 // A transport deadline is independent of Cancel: losing an HTTP response does
 // not demonstrate that the server's import has stopped.
 async function request(url,options){const res=await fetchImpl(url,{...options,signal:AbortSignal.timeout(30000)}),data=await res.json();if(!res.ok)throw Error(data.error||`Import request failed (HTTP ${res.status})`);return data}
 try{
  onProgress(lastStatus);
  // Do not abort creation mid-response: retain the server id so cancellation can be acknowledged.
  const start=await request('/api/source-import',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({...spec,async:true})});
  if(typeof start.id!=='string'||!/^[a-f0-9-]{36}$/.test(start.id))throw Error('Import did not return a valid job identity. Refresh recordings before retrying.');
  id=start.id;let status=start;
  for(;;){
   lastStatus=status;onProgress(status);
   if(status.state==='done'){if(!status.item)throw Error('Import completed without a recording');return status.item}
   if(status.state==='failed'){confirmedTerminal=true;throw Error(status.error||'Import failed')}
   if(status.state==='cancelled'){confirmedTerminal=true;throw signal?.reason||new DOMException('Import cancelled','AbortError')}
   if(signal?.aborted&&!cancelSent){status=await request(`/api/source-import/${id}/cancel`,{method:'POST'});cancelSent=true;continue}
   await wait(pollMs);status=await request(`/api/source-import/${id}`);
  }
 }catch(error){
  // A transport failure does not prove cancellation or that the server stopped.
  if(!confirmedTerminal){const message=id?`${error.message}. Import status may still be active; refresh recordings before retrying.`:`${error.message}. Check recordings before starting another import.`;onProgress({...lastStatus,phase:'failed',terminal:true,error:message,fraction:null,etaSeconds:null,rateBytesPerSecond:null});throw Object.assign(Error(message,{cause:error}),{jobId:id})}
  throw error;
 }
}
