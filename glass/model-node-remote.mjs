// NN "Run on max" = run the node's request on scanstation2's RTX 2080 against the FULL-RES scan.
//
// The Studio keeps the light proxy for the map / interactive work; the full-res source
// never passes through the Mac. scanstation2 fetches it straight from S3 with a presigned
// URL (or receives the local capture by scp when it has no S3 scan folder), extracts the
// selected topic frames, runs tools/model_node_runtime.py (same adapters, same tiling)
// on CUDA inside an isolated venv under Q:\lfs-ref\nn\, and only results come back.
//
// Transport follows cuda-trainer.mjs (ssh/scp, detached wmic launch, host-side
// status file, honest exit sentinel). Console safety: a read-only admission check
// refuses while Ben's session is using the GPU, and the two scanstation2 locks
// (Mac mkdir lock + box mkdir lock) serialize every remote GPU job. We never kill
// a process we did not start. Every transport call is injectable (tests need no SSH).
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {setTimeout as delay} from 'node:timers/promises';
import {defaultRun,winJoin,toForwardSlash,parseWmic,buildKillCommand} from './cuda-trainer.mjs';
import {rfdetrRemoteVenv,rfdetrInterpreterLine} from './rfdetr-interpreters.mjs';
import {createResumableTransfer,fileSha256,mb} from './remote-staging.mjs';
import {buildFrameBundle} from './remote-frame-bundle.mjs';
import {da3SourceTarball,localDa3Checkpoint} from './da3-remote-assets.mjs';
import {DEPTH_MODEL_PROFILES} from './depth-pipeline.mjs';

const ROOT=path.dirname(fileURLToPath(import.meta.url));
// depth_models.py + depth_model_profiles.json + depth_node_adapters.py: pinned DA3 profiles (Mono/Metric Large) and the metric adapter.
export const RUNTIME_FILES=['model_node_runtime.py','segmentation_runtime.py','nn_tiling.py','nn_remote_job.py','nn_chunks.py','depth_anything_export.py','depth_models.py','depth_model_profiles.json','depth_node_adapters.py'].map(name=>path.join(ROOT,'tools',name));
export const TARGET={id:'rtx2080',label:'RTX 2080 · scanstation2'};
export const REMOTE_DEFAULTS={
  host:'scanstation2',
  root:'Q:\\lfs-ref\\nn',
  boxLock:'Q:\\lfs-ref\\scanstation2.lock',
  macLock:'/Users/ben/work/.scanstation2.lock',
  sshBin:'ssh',scpBin:'scp',
  sshOptions:['-o','BatchMode=yes','-o','ConnectTimeout=10','-o','ServerAliveInterval=5','-o','ServerAliveCountMax=3'],
  allowedGpuImages:['logonui.exe','dwm.exe'],
  sshTimeoutMs:60_000,uploadTimeoutMs:1_800_000,downloadTimeoutMs:1_800_000,
  pollIntervalMs:2_000,jobTimeoutMs:6*3600*1000,
  // The Tailscale link drops often: a run survives this many consecutive unreachable polls
  // (with the poll interval between them) before it gives up on the job.
  maxPollMisses:15,
  // Chunked transfer tuning (remote-staging.mjs STAGING_DEFAULTS): chunkBytes, chunkTimeoutMs, maxAttempts, maxRetries, backoffMs…
  staging:{},
};
export const remoteFail=(message,code='NN_REMOTE',statusCode=500)=>Object.assign(new Error(message),{code,statusCode,status:statusCode});
const RUN_ID=/^[A-Za-z0-9_-]{1,120}$/;
// `venv` = the default runtime; `venv-rfdetr-<line>` = an isolated rfdetr line (rfdetr-interpreters.mjs).
const VENV=/^venv(-rfdetr-\d+\.\d+|-da3)?$/;
// Depth Anything 3 runs in its own venv (tools/scanstation2/setup-venv-da3.cmd), installed on demand.
export const DA3_VENV='venv-da3';
export const DA3_SETUP=path.join(ROOT,'tools','scanstation2','setup-venv-da3.cmd');
/** The scanstation2 venv a request runs in: RF-DETR checkpoints follow their recorded rfdetr_version. */
export function remoteVenvFor(request,weights){
  if(request?.adapter==='depth-anything')return DA3_VENV;
  const rfdetr=request?.adapter==='rfdetr'||weights?.probe?.framework==='rfdetr';
  return rfdetr?rfdetrRemoteVenv(weights?.probe?.version):'venv';
}

// ---------------------------------------------------------------- pure helpers (unit-tested)
export function remoteConfigFromEnv(env=process.env){
  const cfg={...REMOTE_DEFAULTS};
  for(const [key,field] of Object.entries({STUDIO_NN_REMOTE_HOST:'host',STUDIO_NN_REMOTE_ROOT:'root',STUDIO_NN_REMOTE_BOX_LOCK:'boxLock',STUDIO_NN_REMOTE_MAC_LOCK:'macLock'}))if(env[key])cfg[field]=env[key];
  if(env.STUDIO_NN_REMOTE_POLL_MS&&Number.isFinite(Number(env.STUDIO_NN_REMOTE_POLL_MS)))cfg.pollIntervalMs=Number(env.STUDIO_NN_REMOTE_POLL_MS);
  return cfg;
}
export function remotePaths(cfg,runId,venv='venv'){
  if(typeof runId!=='string'||!RUN_ID.test(runId))throw remoteFail('Invalid remote run id','NN_REMOTE_RUNID',400);
  if(typeof venv!=='string'||!VENV.test(venv))throw remoteFail('Invalid remote venv','NN_REMOTE_VENV',400);
  const dir=winJoin(cfg.root,'runs',runId);
  return {dir,dirFwd:toForwardSlash(dir),job:winJoin(dir,'job.json'),status:winJoin(dir,'status.json'),plan:winJoin(dir,'plan.json'),
    log:winJoin(dir,'job.log'),exit:winJoin(dir,'exit.code'),wrapper:winJoin(dir,'run.cmd'),tar:winJoin(dir,'out.tar'),tarFwd:toForwardSlash(winJoin(dir,'out.tar')),
    venv,python:winJoin(cfg.root,venv,'Scripts','python.exe')};
}
/** nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader */
export function parseComputeApps(text){
  const apps=[];
  for(const line of String(text||'').split(/\r?\n/)){const m=line.match(/^\s*(\d+)\s*,\s*(.+?)\s*$/);if(m)apps.push({pid:Number(m[1]),path:m[2],image:m[2].split(/[\\/]/).at(-1).toLowerCase()})}
  return apps;
}
/** `query session` table → [{session,user,id,state}] */
export function parseSessions(text){
  const rows=[];
  for(const raw of String(text||'').split(/\r?\n/)){
    const line=raw.replace(/^>/,' ');if(!line.trim()||/SESSIONNAME\s+USERNAME/i.test(line))continue;
    const m=line.match(/^\s*(\S+)?\s+(\S+)?\s+(\d+)\s+(Active|Conn|Disc|Listen|Idle|Down|Init|ConnQ|Shadow)\b/i);
    if(!m){const n=line.match(/^\s*(\S+)\s+(\d+)\s+(Active|Conn|Disc|Listen|Idle|Down|Init)\b/i);if(n)rows.push({session:n[1],user:'',id:Number(n[2]),state:n[3]});continue}
    rows.push({session:m[1]||'',user:m[2]||'',id:Number(m[3]),state:m[4]});
  }
  return rows.map(r=>/^\d+$/.test(r.user)?r:r).map(r=>({...r,user:/^(services|console|rdp-tcp.*)$/i.test(r.user)?'':r.user}));
}
export function buildAdmissionCommand(){
  return 'nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits & echo __APPS__ & nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader & echo __SESSIONS__ & query session';
}
export function parseAdmission(text){
  const s=String(text||''),[gpuPart,rest='']=s.split('__APPS__'),[appsPart,sessionsPart='']=rest.split('__SESSIONS__');
  const g=gpuPart.split(/\r?\n/).map(l=>l.trim()).find(l=>/,/.test(l));let gpu=null;
  if(g){const [name,driver,util,used,total]=g.split(',').map(x=>x.trim());gpu={name,driver,utilizationPct:Number(util),memoryUsedMiB:Number(used),memoryTotalMiB:Number(total)}}
  return {gpu,apps:parseComputeApps(appsPart),sessions:parseSessions(sessionsPart)};
}
/** Refuse when a user session is Active and the GPU is in use by anything beyond the
 * Windows UI (LogonUI/dwm), or when any non-UI process holds a GPU context at all. */
export function admissionDecision({gpu,apps,sessions},cfg=REMOTE_DEFAULTS){
  if(!gpu||!gpu.name)return {allowed:false,code:'NN_REMOTE_UNAVAILABLE',reason:'nvidia-smi did not report the GPU on scanstation2'};
  const foreign=apps.filter(a=>!cfg.allowedGpuImages.includes(a.image));
  const active=sessions.filter(r=>/^active$/i.test(r.state));
  if(active.length&&(foreign.length||gpu.utilizationPct>10))return {allowed:false,code:'NN_REMOTE_BUSY',reason:`RTX 2080 busy — Ben's session is using the GPU (${active.map(r=>r.user||r.session).join(', ')} active; ${foreign.map(a=>a.image).join(', ')||gpu.utilizationPct+'% utilization'})`,gpu,active,foreign};
  if(foreign.length)return {allowed:false,code:'NN_REMOTE_BUSY',reason:`RTX 2080 busy — ${foreign.map(a=>a.image).join(', ')} already holds a GPU context`,gpu,active,foreign};
  return {allowed:true,gpu,active,foreign};
}
export function buildPollCommand(cfg,runId){
  const r=remotePaths(cfg,runId);
  return `echo __STATUS__& (if exist "${r.status}" type "${r.status}")& echo __EXIT__& (if exist "${r.exit}" type "${r.exit}")`;
}
export function buildWrapper(cfg,runId,venv='venv'){
  const r=remotePaths(cfg,runId,venv),tmp=winJoin(cfg.root,'tmp');
  return ['@echo off',`if not exist "${tmp}" mkdir "${tmp}"`,`set "TEMP=${tmp}"`,`set "TMP=${tmp}"`,'set "PYTHONUNBUFFERED=1"','set "HF_HUB_OFFLINE=1"','set "TRANSFORMERS_OFFLINE=1"',
    'set "YOLO_OFFLINE=true"','set "OMP_NUM_THREADS=4"',`set "YOLO_CONFIG_DIR=${winJoin(cfg.root,'yolo-config')}"`,
    `"${r.python}" -B "${winJoin(r.dir,'runtime','nn_remote_job.py')}" --job "${r.job}" > "${r.log}" 2>&1`,
    `echo %ERRORLEVEL% > "${r.exit}"`,''].join('\r\n');
}
/** The job.json scanstation2 executes. Request fields are the node's own settings,
 * including `tiling`; frames/outDir are filled on the host after extraction. */
export function buildRemoteJob({runId,source,topic,selection,request,returnInputs,remoteWeights}){
  if(!source||!['url','file','bundle'].includes(source.kind))throw remoteFail('Remote source must be a presigned URL, a staged file or a frame bundle','NN_REMOTE_SOURCE',400);
  if(typeof topic!=='string'||!topic.startsWith('/'))throw remoteFail('Remote job needs an absolute topic','NN_REMOTE_TOPIC',400);
  const {frames,outDir,weights,...rest}=request;
  return {schema:'arachnid.nn-remote-job/v1',runId,topic,source,selection,returnInputs:!!returnInputs,
    request:{...rest,...(remoteWeights?{weights:remoteWeights}:{}),device:'cuda'}};
}
/** Proxy clocks → full-res selection: one frame nearest the proxy frame's clock, or the
 * same absolute window. Proxy and full scan share the capture clock (record time). */
export function selectionFor(spec,{frameLogTime,window}){
  if(spec.frameIndex!=null){if(frameLogTime==null)throw remoteFail('Proxy frame clock is unknown','NN_REMOTE_SELECTION',400);return {targetNs:String(frameLogTime)}}
  return {startNs:String(window.startNs),endNs:window.endNs==null?null:String(window.endNs),stride:spec.stride,maxFrames:spec.maxFrames};
}
export function scanCacheName(key,bytes){
  const safe=String(key).replace(/[^A-Za-z0-9._-]+/g,'_').slice(-120);
  return `${createHash('sha256').update(`${key}:${bytes}`).digest('hex').slice(0,12)}-${safe}`;
}
/** Map full-res result frames onto the proxy topic timeline by capture clock (nearest). */
export function alignToProxy(frames,proxyTimeline){
  const times=proxyTimeline.map(e=>BigInt(e.logTime));
  return frames.map(frame=>{
    const t=BigInt(frame.logTime);let lo=0,hi=times.length-1;
    if(!times.length)return {...frame,alignedOrdinal:null,alignedGapNs:null};
    while(lo<hi){const mid=(lo+hi)>>1;if(times[mid]<t)lo=mid+1;else hi=mid}
    let best=lo;if(lo>0&&(t-times[lo-1]<=(times[lo]>t?times[lo]-t:t-times[lo])))best=lo-1;
    const gap=t-times[best];
    return {...frame,alignedOrdinal:proxyTimeline[best].sourceOrdinal,alignedGapNs:String(gap)};
  });
}
/** cmd: DA3 runtime state on the box. The installer is found by its command line; the WQL pattern
 * uses [-] so the query (and the cmd wrapping it) never matches itself. */
export function buildDa3StatusCommand(cfg){
  const venv=winJoin(cfg.root,DA3_VENV),log=winJoin(cfg.root,'setup-venv-da3.log');
  return `(if exist "${winJoin(venv,'DA3-READY')}" (echo __READY__& type "${winJoin(venv,'DA3-READY')}"))& echo __PROC__& (wmic process where "CommandLine like '%setup[-]venv[-]da3.cmd%'" get ProcessId 2>nul)& echo __EXIT__& (if exist "${log}" (findstr /b /c:"SETUP_EXIT" "${log}"))& echo __LOGBYTES__& (if exist "${log}" (for %F in ("${log}") do @echo %~zF))`;
}
/** → {state:'ready'|'installing'|'failed'|'missing', ready, detail, pid} */
export function parseDa3Status(text){
  const s=String(text||''),cut=(a,b)=>{const i=s.indexOf(a);if(i<0)return '';const j=b?s.indexOf(b,i+a.length):-1;return s.slice(i+a.length,j<0?undefined:j)};
  const ready=cut('__READY__','__PROC__').trim(),proc=cut('__PROC__','__EXIT__'),exit=cut('__EXIT__','__LOGBYTES__'),logBytes=Number(cut('__LOGBYTES__').trim().split(/\s+/)[0]||0);
  const pid=Number((proc.match(/^\s*(\d+)\s*$/m)||[])[1])||null;
  if(s.includes('__READY__')&&/TORCH/.test(ready))return {state:'ready',ready:true,detail:ready.split(/\r?\n/)[0].trim()};
  if(pid)return {state:'installing',ready:false,pid,logBytes};
  const code=(exit.match(/SETUP_EXIT\s+(\d+)/)||[])[1];
  if(code!=null&&code!=='0')return {state:'failed',ready:false,exitCode:Number(code),logBytes};
  return {state:'missing',ready:false,logBytes};
}
export function da3RuntimeReason(status,cfg=REMOTE_DEFAULTS){
  const venv=winJoin(cfg.root,DA3_VENV);
  const reasons={ready:null,
    installing:`DA3 runtime is being installed on ${cfg.host} (${venv}${status.logBytes?`, setup log ${Math.round(status.logBytes/1024)} kB`:''}); retry Run on max in a few minutes`,
    failed:`DA3 runtime install on ${cfg.host} failed (setup exit ${status.exitCode}); see ${winJoin(cfg.root,'setup-venv-da3.log')}`,
    missing:`DA3 runtime is not installed on ${cfg.host} (${venv})`};
  return Object.hasOwn(reasons,status.state)?reasons[status.state]:`DA3 runtime state on ${cfg.host} is unknown`;
}
export function toolsDigest(files=RUNTIME_FILES){
  const h=createHash('sha256');for(const f of files){h.update(path.basename(f));h.update(fs.readFileSync(f))}return h.digest('hex').slice(0,16);
}

// ---------------------------------------------------------------- Mac-side lock
export function acquireMacLock(file,owner){
  try{fs.mkdirSync(file)}catch(error){
    if(error.code!=='EEXIST')throw error;
    let holder='';try{holder=fs.readFileSync(path.join(file,'owner'),'utf8').trim()}catch{}
    throw remoteFail(`scanstation2 is locked by another GPU job (${file}${holder?': '+holder:''}); retry when it finishes`,'NN_REMOTE_LOCKED',409);
  }
  fs.writeFileSync(path.join(file,'owner'),owner+'\n');
  return ()=>{try{if(fs.readFileSync(path.join(file,'owner'),'utf8').trim()!==owner)return;fs.rmSync(path.join(file,'owner'),{force:true});fs.rmdirSync(file)}catch{}};
}

// ---------------------------------------------------------------- executor
export function createRemoteNnExecutor(config={}){
  const cfg=Object.freeze({...REMOTE_DEFAULTS,...config,sshOptions:[...(config.sshOptions||REMOTE_DEFAULTS.sshOptions)]});
  const run=config.run||defaultRun,sleep=config.sleep||(ms=>delay(ms)),files=config.runtimeFiles||RUNTIME_FILES;
  const ssh=(command,{timeoutMs=cfg.sshTimeoutMs,signal}={})=>run(cfg.sshBin,[...cfg.sshOptions,cfg.host,command],{timeoutMs,signal});
  const scp=(src,dest,{timeoutMs=cfg.sshTimeoutMs,signal,recursive=false}={})=>run(cfg.scpBin,[...cfg.sshOptions,...(recursive?['-r']:[]),src,dest],{timeoutMs,signal});
  const unreachable=r=>r.timedOut||r.code===255;
  const text=r=>`${r.stdout||''}\n${r.stderr||''}`;
  const transfer=createResumableTransfer({ssh,scp,host:cfg.host,sleep,...(cfg.staging||{})});
  /** Idempotent remote command: retried (bounded, with backoff) while the link is down. */
  async function sshRetry(command,{signal,timeoutMs,attempts=4}={}){
    let r;
    for(let k=1;k<=attempts;k++){
      r=await ssh(command,{signal,timeoutMs});
      if(!unreachable(r)||signal?.aborted||k===attempts)return r;
      await sleep(Math.min(15_000,2_000*2**(k-1)));
    }
    return r;
  }

  async function admission({signal}={}){
    const r=await sshRetry(buildAdmissionCommand(),{signal,attempts:3});
    if(unreachable(r))return {allowed:false,code:'NN_REMOTE_UNAVAILABLE',reason:`${cfg.host} is unreachable over SSH (${r.timedOut?'timed out':'ssh exit 255'})`};
    return admissionDecision(parseAdmission(text(r)),cfg);
  }
  async function probe({signal}={}){
    const decision=await admission({signal});
    const r=remotePaths(cfg,'probe');
    let runtime=false,depthAnything=null;
    if(decision.code!=='NN_REMOTE_UNAVAILABLE'){
      const v=await ssh(`if exist "${r.python}" (echo __VENV__)`,{signal});runtime=/__VENV__/.test(text(v));
      depthAnything=await da3Runtime({signal}).catch(error=>({state:'unknown',ready:false,reason:error.message}));
    }
    return {...TARGET,host:cfg.host,available:decision.code!=='NN_REMOTE_UNAVAILABLE'&&runtime,admitted:decision.allowed,reason:decision.allowed?(runtime?null:`No NN runtime at ${r.python}`):decision.reason,gpu:decision.gpu||null,depthAnything};
  }
  async function acquireBoxLock(owner,signal){
    // mkdir is the atomic acquire. The owner line is written by a SEPARATE command: cmd fails a
    // whole line whose redirect targets a directory that the same line creates. `(echo X)> f`
    // writes the owner without the trailing space `echo X> f & ...` would add.
    const r=await ssh(`mkdir "${cfg.boxLock}" 2>nul && echo __LOCKED__ || echo __HELD__`,{signal});
    if(/__LOCKED__/.test(text(r))){
      const w=await ssh(`(echo ${owner})> "${cfg.boxLock}\\owner"`,{signal});
      if(w.code!==0){await ssh(`rmdir /s /q "${cfg.boxLock}"`).catch(()=>{});throw remoteFail('Could not record the scanstation2 box lock owner','NN_REMOTE_LOCKED',503)}
      return true;
    }
    const holder=(await ssh(`type "${cfg.boxLock}\\owner" 2>nul`,{signal}).catch(()=>({stdout:''}))).stdout?.trim()||'unknown owner';
    throw remoteFail(`scanstation2 box lock ${cfg.boxLock} is held (${holder}); another GPU job is running`,'NN_REMOTE_LOCKED',409);
  }
  async function releaseBoxLock(owner){
    // Retried: a lock left behind by a link drop would block every later GPU job.
    await sshRetry(`findstr /b /c:"${owner}" "${cfg.boxLock}\\owner" >nul 2>&1 && rmdir /s /q "${cfg.boxLock}"`,{attempts:5}).catch(()=>{});
  }
  /** DA3 runtime state (read-only). */
  async function da3Runtime({signal}={}){
    const r=await sshRetry(buildDa3StatusCommand(cfg),{signal,attempts:3});
    if(unreachable(r))return {state:'unknown',ready:false,reason:`${cfg.host} is unreachable over SSH`};
    const status=parseDa3Status(text(r));
    return {...status,venv:winJoin(cfg.root,DA3_VENV),reason:da3RuntimeReason(status,cfg)};
  }
  /** DA3 runtime ready, or start its installer (detached, no GPU, no system changes) and say so. */
  async function ensureDa3Runtime({signal,onProgress}={}){
    let status=await da3Runtime({signal});
    if(status.state!=='missing'&&status.state!=='failed')return status;
    if(status.state==='failed')return status; // never loop a broken install; the reason names the log
    onProgress?.({phase:'staging',stage:`Installing the DA3 runtime on ${cfg.host} (${winJoin(cfg.root,DA3_VENV)})`});
    await transfer.sendSmall({local:DA3_SETUP,remote:winJoin(cfg.root,'setup-venv-da3.cmd'),label:'DA3 setup script',signal});
    const log=winJoin(cfg.root,'setup-venv-da3.log');
    const launch=await ssh(`wmic process call create "cmd /c ${winJoin(cfg.root,'setup-venv-da3.cmd')} > ${log} 2>&1"`,{signal});
    const w=parseWmic(text(launch));
    if(launch.code!==0||w.returnValue!==0||!w.pid)throw remoteFail(`Could not start the DA3 runtime installer on ${cfg.host} (wmic returnValue=${w.returnValue})`,'NN_REMOTE_DA3_INSTALL',503);
    status={state:'installing',ready:false,pid:w.pid,venv:winJoin(cfg.root,DA3_VENV),started:true};
    return {...status,reason:`DA3 runtime is being installed on ${cfg.host} (just started, pid ${w.pid}); retry Run on max in a few minutes`};
  }
  async function stageRuntime(signal,onProgress){
    const digest=toolsDigest(files),dir=winJoin(cfg.root,'runtime',digest);
    const probe=await sshRetry(`if exist "${winJoin(dir,'READY')}" (echo __READY__)`,{signal});
    if(/__READY__/.test(text(probe)))return dir;
    const mk=await sshRetry(`if not exist "${dir}" mkdir "${dir}"`,{signal});if(mk.code!==0)throw remoteFail('Could not create the remote runtime directory','NN_REMOTE_STAGE');
    for(const f of files)await transfer.sendSmall({local:f,remote:winJoin(dir,path.basename(f)),label:`runtime ${path.basename(f)}`,signal,onProgress});
    const ready=await sshRetry(`(echo ${digest})>"${winJoin(dir,'READY')}"`,{signal});
    if(ready.code!==0)throw remoteFail('Could not mark the remote runtime ready','NN_REMOTE_STAGE');
    return dir;
  }
  /** Weights go once per sha256 to models\<sha>\ in verified, resumable chunks (remote-staging.mjs). */
  async function stageWeights({path:local,sha256,name},signal,onProgress){
    const staged=await transfer.upload({local,sha256,remoteDir:winJoin(cfg.root,'models',sha256),name,label:'model',signal,onProgress});
    return {path:staged.path,cached:staged.cached,bytesSent:staged.bytesSent,bytesResumed:staged.bytesResumed,retries:staged.retries};
  }
  /** A local capture (no S3 folder) goes once per sha256 to inputs\<sha>\, also chunked + resumable. */
  async function stageInput(local,signal,onProgress){
    onProgress?.({phase:'staging',stage:`Hashing the local capture ${path.basename(local)}`});
    const sha256=await fileSha256(local);
    const staged=await transfer.upload({local,sha256,remoteDir:winJoin(cfg.root,'inputs',sha256),name:'source'+path.extname(local).toLowerCase(),label:'local capture',signal,onProgress});
    return {...staged,sha256};
  }
  async function readJsonRemote(file,signal){
    const r=await sshRetry(`if exist "${file}" type "${file}"`,{signal});
    const body=(r.stdout||'').trim();if(!body)return null;
    try{return JSON.parse(body)}catch{return null}
  }

  /** Run one job. `job` is buildRemoteJob output minus weights; returns {provenance, plan, localOut}. */
  async function execute({runId,job,weights,venv='venv',sourceFile=null,bundle=null,depthAnything=null,localOut,signal,onProgress=()=>{}}){
    const r=remotePaths(cfg,runId,venv),owner=`studio-nn ${runId} pid${process.pid} ${os.hostname()}`;
    const emit=p=>{try{onProgress(p)}catch{}};
    const throwIfAborted=()=>{if(signal?.aborted)throw remoteFail('Run on max cancelled','NN_REMOTE_CANCELLED',499)};
    let releaseMac=null,boxLocked=false,launched=false,remotePid=null,dirMade=false;
    try{
      emit({phase:'queued',stage:'Checking the RTX 2080 (admission + locks)'});
      releaseMac=acquireMacLock(cfg.macLock,owner);
      const decision=await admission({signal});
      if(!decision.allowed)throw remoteFail(decision.reason,decision.code,decision.code==='NN_REMOTE_BUSY'?409:503);
      throwIfAborted();
      boxLocked=await acquireBoxLock(owner,signal);
      emit({phase:'staging',stage:'Staging the runtime on scanstation2',gpu:decision.gpu});
      const venvCheck=await sshRetry(`if exist "${r.python}" (echo __VENV__)`,{signal});
      if(!/__VENV__/.test(text(venvCheck)))throw remoteFail(r.venv==='venv'?`scanstation2 has no NN runtime at ${r.python}; run Q:\\lfs-ref\\nn\\setup.cmd`:`scanstation2 has no ${r.venv} runtime at ${r.python} (this checkpoint needs its own rfdetr line); run Q:\\lfs-ref\\nn\\setup-${r.venv}.cmd`,'NN_REMOTE_UNAVAILABLE',503);
      const runtimeDir=await stageRuntime(signal,emit);throwIfAborted();
      const staged=weights?await stageWeights(weights,signal,emit):null;throwIfAborted();
      // Depth Anything 3: the pinned source tarball (once per sha256) and the pinned checkpoint (models\<sha>\model.safetensors).
      let da3=null;
      if(depthAnything){
        const src=await transfer.upload({local:depthAnything.source.path,sha256:depthAnything.source.sha256,remoteDir:winJoin(cfg.root,'da3','src',depthAnything.source.sha256),name:'da3-src.tar',label:'DA3 source',signal,onProgress:emit});throwIfAborted();
        const ckpt=await stageWeights({path:depthAnything.checkpoint.path,sha256:depthAnything.checkpoint.sha256,name:'model.safetensors'},signal,p=>emit({...p,stage:String(p.stage||'').replace(/\bmodel\b/,`${depthAnything.modelId} checkpoint`)}));throwIfAborted();
        da3={job:{sourceTar:src.path,sourceSha256:depthAnything.source.sha256,checkpoint:ckpt.path,checkpointSha256:depthAnything.checkpoint.sha256},
          staging:{source:{remotePath:src.path,cached:src.cached,bytesSent:src.bytesSent},checkpoint:{remotePath:ckpt.path,cached:ckpt.cached,bytesSent:ckpt.bytesSent,bytesResumed:ckpt.bytesResumed,transferRetries:ckpt.retries}}};
      }
      const mk=await sshRetry(`(if not exist "${r.dir}" mkdir "${r.dir}") && xcopy /q /y /i "${runtimeDir}" "${winJoin(r.dir,'runtime')}" >nul`,{signal});
      if(mk.code!==0)throw remoteFail(`Could not create the remote run directory: ${text(mk).trim().slice(-300)}`,'NN_REMOTE_STAGE');
      dirMade=true;
      const fullJob={...job,request:{...job.request,...(staged?{weights:staged.path}:{})},...(da3?{depthAnything:da3.job}:{})};
      let bundleStaged=null;
      if(bundle){
        bundleStaged=await transfer.upload({local:bundle.path,sha256:bundle.sha256,remoteDir:winJoin(cfg.root,'inputs',bundle.sha256),name:'frames.arfb',label:`frame bundle (${bundle.frames} frames)`,signal,onProgress:emit});throwIfAborted();
        fullJob.source={...fullJob.source,kind:'bundle',path:bundleStaged.path,sha256:bundle.sha256,bytes:bundle.bytes};
      }else if(sourceFile){
        emit({phase:'staging',stage:'Sending the local capture (no S3 folder) to scanstation2'});
        const input=await stageInput(sourceFile,signal,emit);throwIfAborted();
        fullJob.source={...fullJob.source,kind:'file',path:input.path};
      }
      const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'nn-remote-'));
      try{
        fs.writeFileSync(path.join(tmp,'job.json'),JSON.stringify(fullJob,null,1));
        fs.writeFileSync(path.join(tmp,'run.cmd'),buildWrapper(cfg,runId,r.venv));
        for(const name of ['job.json','run.cmd'])await transfer.sendSmall({local:path.join(tmp,name),remote:winJoin(r.dir,name),label:name,signal,onProgress:emit});
      }finally{fs.rmSync(tmp,{recursive:true,force:true})}
      throwIfAborted();
      emit({phase:'launching',stage:'Launching on the RTX 2080'});
      const launch=await ssh(`wmic process call create "cmd /c ${r.wrapper}"`,{signal});
      const w=parseWmic(text(launch));
      if(launch.code!==0||w.returnValue!==0||!w.pid)throw remoteFail(`Remote job did not launch (wmic returnValue=${w.returnValue})`,'NN_REMOTE_LAUNCH');
      launched=true;remotePid=w.pid;emit({phase:'running',stage:'Remote job started',remotePid});
      const deadline=Date.now()+cfg.jobTimeoutMs;let exitCode=null,plan=null,last=null,misses=0;
      while(exitCode===null){
        throwIfAborted();
        if(Date.now()>deadline)throw remoteFail('Remote NN job exceeded its time limit','NN_REMOTE_TIMEOUT',504);
        await sleep(cfg.pollIntervalMs);throwIfAborted();
        // Each `if` is parenthesized: in cmd an unparenthesized `if … & next` makes `next` conditional too.
        const poll=await ssh(buildPollCommand(cfg,runId),{signal});
        if(unreachable(poll)){
          // The job runs detached on the box; a dropped link only pauses our view of it.
          if(++misses>cfg.maxPollMisses)throw remoteFail(`Lost SSH contact with ${cfg.host} (${misses-1} polls in a row failed; the link kept dropping)`,'NN_REMOTE_SSH_LOST',503);
          emit({phase:last?.stage||'running',stage:`Link to ${cfg.host} dropped · reconnecting (${misses}/${cfg.maxPollMisses})`,linkDrop:true});
          continue;
        }
        misses=0;
        const out=poll.stdout||'',[statusPart='',exitPart='']=out.split('__EXIT__'),statusText=statusPart.replace('__STATUS__','').trim();
        if(statusText){try{last=JSON.parse(statusText)}catch{}}
        if(last){
          if(!plan&&['extracting','running','packaging','done'].includes(last.stage))plan=await readJsonRemote(r.plan,signal);
          emit({phase:last.stage,stage:last.detail||last.stage,completed:last.completed,total:last.total,bytesDone:last.bytesDone,bytesTotal:last.bytesTotal,plan,remote:last});
        }
        const exit=exitPart.match(/^\s*(-?\d+)\s*$/);if(exit)exitCode=Number(exit[1]);
      }
      if(exitCode!==0){const final=await readJsonRemote(r.status,signal)||last;const tail=(await ssh(`if exist "${r.log}" type "${r.log}"`).catch(()=>({stdout:''}))).stdout||'';throw remoteFail(`Remote NN job failed (exit ${exitCode}): ${final?.error||'no status'}${final?.trace?` · ${String(final.trace).trim().split(/\r?\n/).slice(-3).join(' | ')}`:''}${!final?.error&&tail?` · ${tail.trim().slice(-800)}`:''}`,'NN_REMOTE_FAILED')}
      throwIfAborted();
      emit({phase:'returning',stage:'Returning results from scanstation2'});
      const pack=await sshRetry(`tar -cf "${r.tar}" -C "${r.dir}" out`,{signal,timeoutMs:cfg.downloadTimeoutMs});
      if(pack.code!==0)throw remoteFail(`Could not pack remote results: ${text(pack).trim().slice(-300)}`,'NN_REMOTE_COLLECT');
      fs.mkdirSync(localOut,{recursive:true});
      const localTar=path.join(localOut,'out.tar');
      await transfer.download({remoteFile:r.tar,local:localTar,python:r.python,helper:winJoin(r.dir,'runtime','nn_chunks.py'),label:'results',signal,onProgress:emit});
      const un=await run('tar',['-xf',localTar,'-C',localOut],{timeoutMs:cfg.downloadTimeoutMs,signal});
      if(un.code!==0)throw remoteFail('Could not unpack remote results','NN_REMOTE_COLLECT');
      fs.rmSync(localTar,{force:true});
      const outDir=path.join(localOut,'out');
      const provenance=JSON.parse(fs.readFileSync(path.join(outDir,'provenance.json'),'utf8'));
      provenance.weights=staged?{remotePath:staged.path,cached:staged.cached,bytesSent:staged.bytesSent,bytesResumed:staged.bytesResumed,transferRetries:staged.retries}:da3?da3.staging.checkpoint:null;
      if(da3)provenance.depthAnythingStaging=da3.staging;
      if(bundleStaged)provenance.bundle={remotePath:bundleStaged.path,cached:bundleStaged.cached,bytes:bundle.bytes,frames:bundle.frames,sha256:bundle.sha256};provenance.remotePid=remotePid;provenance.host=cfg.host;provenance.venv=r.venv;
      emit({phase:'returned',stage:'Results returned',completed:last?.total,total:last?.total,plan});
      return {outDir,provenance,plan:plan||JSON.parse(fs.readFileSync(path.join(outDir,'plan.json'),'utf8'))};
    }catch(error){
      if(launched&&remotePid)await sshRetry(buildKillCommand(remotePid),{attempts:3}).catch(()=>{});
      throw error;
    }finally{
      if(dirMade)await sshRetry(`rmdir /s /q "${r.dir}"`,{attempts:3}).catch(()=>{});
      if(boxLocked)await releaseBoxLock(owner);
      releaseMac?.();
    }
  }
  return {config:cfg,admission,probe,execute,da3Runtime,ensureDa3Runtime,_internal:{ssh,scp}};
}

// ---------------------------------------------------------------- service adapter
/** Resolve the full-res source for a proxy capture: the largest recording in its S3 scan
 * folder (the capture itself when it already is the full scan), else the local capture file. */
export function createFullScanResolver({discover,listS3,pickMax,presign}){
  return async function resolveSource(capture){
    if(capture.siteId&&capture.scanId){
      let items=null,detail='';
      try{items=await listS3(`${capture.siteId}/${capture.scanId}`)}catch(error){detail=error.message}
      const max=items?pickMax(items,0):null;
      if(max){
        const signed=await presign(max.id);
        if(!signed?.url)throw remoteFail('The presign broker returned no URL for the full scan','NN_REMOTE_SOURCE',502);
        const found=await discover?.(capture.id).catch(()=>null);
        return {kind:'url',url:signed.url,key:max.id,name:max.name,bytes:max.bytes,
          note:found?.target?`full-res ${max.name} (proxy is ${capture.name})`:`${max.name} is already the largest recording in its scan folder`};
      }
      return {kind:'file',localPath:capture.path,name:capture.name,bytes:fs.statSync(capture.path).size,key:null,
        note:`S3 scan folder unavailable${detail?` (${detail})`:''}; running on the local capture ${capture.name}`};
    }
    return {kind:'file',localPath:capture.path,name:capture.name,bytes:fs.statSync(capture.path).size,key:null,
      note:`No S3 scan folder for ${capture.name}; running on the local capture itself`};
  };
}
/** The `remote` dependency of createModelNodeService. */
export function createRemoteModelRunner({executor,resolveSource,frameBundle=buildFrameBundle,da3Source=da3SourceTarball,da3Checkpoint=localDa3Checkpoint}){
  if(!executor||typeof resolveSource!=='function')throw remoteFail('Remote runner needs an executor and resolveSource',500);
  return {target:TARGET,depthAnything:true,probe:options=>executor.probe(options),
    async run({runId,spec,capture,weights,selection,returnInputs,request,localOut,signal,onProgress=()=>{}}){
      const isDepth=request.adapter==='depth-anything';
      let depthAnything=null;
      if(isDepth){
        // Admission for DA3: the runtime must be ready on the box, and the pinned weights complete here.
        onProgress({phase:'queued',stage:'Checking the DA3 runtime on scanstation2'});
        const status=await executor.ensureDa3Runtime({signal,onProgress});
        if(!status.ready)throw remoteFail(status.reason,status.state==='installing'?'NN_REMOTE_DA3_INSTALLING':'NN_REMOTE_DA3_UNAVAILABLE',503);
        onProgress({phase:'queued',stage:`Verifying the pinned ${spec.modelId} checkpoint on this computer`});
        const checkpoint=await da3Checkpoint(spec.modelId);
        const profile=DEPTH_MODEL_PROFILES[spec.modelId];
        if(checkpoint.sha256!==profile?.checkpointSha256||checkpoint.sha256!==weights.sha256)throw remoteFail('Local DA3 checkpoint differs from the pinned profile','NN_REMOTE_DA3_WEIGHTS',409);
        depthAnything={modelId:spec.modelId,checkpoint,source:da3Source({profile}),runtime:status.detail};
      }
      onProgress({phase:'finding',stage:'Finding the full-res scan'});
      const found=await resolveSource(capture,signal);
      let bundle=null;
      if(found.kind==='file'){
        // A local capture: send only the selected frames (same selection as a local run), not the scan.
        fs.mkdirSync(localOut,{recursive:true});
        try{bundle=await frameBundle({capture,spec,out:path.join(localOut,'frames.arfb'),signal,onProgress})}
        catch(error){if(error.code!=='NN_BUNDLE_UNSUPPORTED')throw error;onProgress({phase:'finding',stage:`Frame bundle unavailable (${error.message}); sending the whole capture`})}
      }
      const source=found.kind==='url'
        ?{kind:'url',url:found.url,key:found.key,name:found.name,bytes:found.bytes,cache:winJoin(executor.config.root,'scans',scanCacheName(found.key,found.bytes))}
        :{kind:'file',key:null,name:found.name,bytes:found.bytes};
      const publicSource=bundle
        ?{kind:'bundle',key:null,name:found.name,bytes:bundle.bytes,captureBytes:found.bytes,frames:bundle.frames,sha256:bundle.sha256,
          note:`local capture ${found.name} (${mb(found.bytes)} MB) · sending only the ${bundle.frames} selected frame${bundle.frames===1?'':'s'} (${mb(bundle.bytes)} MB)`}
        :{kind:found.kind,key:found.key,name:found.name,bytes:found.bytes,note:found.kind==='file'?`${found.note} · sending the whole capture (${mb(found.bytes)} MB)`:found.note};
      onProgress({phase:'finding',stage:`${bundle?'Source':'Full-res source'} · ${publicSource.note}`,source:publicSource});
      const job=buildRemoteJob({runId,source,topic:spec.topic,selection,request,returnInputs});
      const venv=remoteVenvFor(request,weights);
      if(venv.startsWith('venv-rfdetr'))onProgress({phase:'finding',stage:`RF-DETR ${weights.probe?.version} checkpoint · runs in ${venv} (rfdetr ${rfdetrInterpreterLine(weights.probe?.version)})`});
      const result=await executor.execute({runId,job,venv,weights:!isDepth&&weights.path?{path:weights.path,sha256:weights.sha256,name:path.basename(weights.path)}:null,
        sourceFile:found.kind==='file'&&!bundle?found.localPath:null,bundle,depthAnything,localOut,signal,onProgress});
      return {...result,source:publicSource};
    }};
}
