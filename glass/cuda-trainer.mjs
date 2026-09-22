// Direct-SSH bridge that trains a reconstruction on scanstation2's freshly built
// CUDA LichtFeld reference binary (Q:\lfs-ref\build\LichtFeld-Studio.exe,
// v0.5.3-269-g02f40876). It uploads a prepared COLMAP dataset, launches the
// trainer DETACHED on the host (survives the SSH channel), polls a host-side log
// for progress, then copies the trained PLY + metrics.csv + project.licht back.
//
// This is deliberately separate from the strict request.json/tar worker
// (tools/reconstruct_v2_worker.py, pinned to the older C:\Splat build). It never
// infers success from the presence of files: the gate is a real exit-code 0 plus
// non-empty verified artifacts. Every transport call is injectable so tests need
// no SSH, no GPU and no trainer. See glass/CUDA-TRAINER.md.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {spawn} from 'node:child_process';
import {randomUUID} from 'node:crypto';
import {setTimeout as delay} from 'node:timers/promises';

export const STRATEGIES=['mcmc','mrnf','igs+'];
const STRATEGY_SET=new Set(STRATEGIES);
const RUN_ID=/^[A-Za-z0-9_-]{1,120}$/;

export const DEFAULTS={
  host:'scanstation2',
  binary:'Q:\\lfs-ref\\build\\LichtFeld-Studio.exe',
  runsDir:'Q:\\lfs-ref\\studio-runs',
  pathPrefix:'%CUDA_PATH%\\bin;Q:\\lfs-ref\\build\\vcpkg_installed\\x64-windows\\bin;C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.8\\bin;%PATH%',
  imagesSubdir:'images',
  sshBin:'ssh',
  scpBin:'scp',
  sshOptions:['-o','BatchMode=yes','-o','ConnectTimeout=10','-o','ServerAliveInterval=5','-o','ServerAliveCountMax=2'],
  gpuBusyPercent:50,
  probeTimeoutMs:40_000,
  sshTimeoutMs:60_000,
  uploadTimeoutMs:1_200_000,
  downloadTimeoutMs:1_200_000,
  launchTimeoutMs:60_000,
  pollIntervalMs:5_000,
  trainTimeoutMs:6*3600*1000,
  requireMetrics:true,
  requireProject:true,
  keepRemoteOnError:true,
  keepRemoteOnSuccess:false,
};

export const fail=(message,code='CUDA_TRAINER',statusCode=500)=>Object.assign(new Error(message),{code,statusCode});

// ---- pure helpers (unit-tested) -------------------------------------------
export const winJoin=(...parts)=>parts.join('\\').replace(/\\+/g,'\\');
export const toForwardSlash=p=>p.replace(/\\/g,'/');
export function assertRunId(runId){if(typeof runId!=='string'||!RUN_ID.test(runId))throw fail('Invalid run id; use 1-120 chars of [A-Za-z0-9_-]','CUDA_BAD_RUNID',400);return runId}

export function remotePaths(cfg,runId){
  assertRunId(runId);
  const dir=winJoin(cfg.runsDir,runId);
  const datasetDir=winJoin(dir,'dataset'),outDir=winJoin(dir,'out');
  return {dir,datasetDir,outDir,
    log:winJoin(dir,'train.log'),exit:winJoin(dir,'exit.code'),wrapper:winJoin(dir,'run.cmd'),
    dirFwd:toForwardSlash(dir),datasetFwd:toForwardSlash(datasetDir),outFwd:toForwardSlash(outDir)};
}

export function sshInvocation(cfg,remoteCommand){
  if(typeof remoteCommand!=='string'||!remoteCommand)throw fail('Empty remote command');
  return {cmd:cfg.sshBin,args:[...cfg.sshOptions,cfg.host,remoteCommand]};
}
export function scpInvocation(cfg,{recursive=false,src,dest}){
  return {cmd:cfg.scpBin,args:[...cfg.sshOptions,...(recursive?['-r']:[]),src,dest]};
}

export function buildProbeCommand(cfg){
  return `set "PATH=${cfg.pathPrefix}" & "${cfg.binary}" --version & nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits`;
}
export function buildMkdirCommand(cfg,runId){
  const r=remotePaths(cfg,runId);
  return `if not exist "${r.dir}" mkdir "${r.dir}"`;
}
export function buildWrapperScript(cfg,{runId,iterations,strategy,eval:evalOn=true,extraArgs=[]}){
  const r=remotePaths(cfg,runId);
  if(!Number.isInteger(iterations)||iterations<1||iterations>200000)throw fail('iterations must be an integer in 1..200000','CUDA_BAD_ITERS',400);
  if(!STRATEGY_SET.has(strategy))throw fail(`strategy must be one of ${STRATEGIES.join(', ')}`,'CUDA_BAD_STRATEGY',400);
  for(const a of extraArgs)if(typeof a!=='string'||!/^[A-Za-z0-9_.:=\-\\/]+$/.test(a))throw fail('Unsafe extra trainer argument','CUDA_BAD_ARG',400);
  const parts=[`"${cfg.binary}"`,'-d',`"${r.datasetDir}"`,'--images',cfg.imagesSubdir,'--headless'];
  if(evalOn)parts.push('--eval');
  parts.push('-i',String(iterations),'--strategy',strategy,'-o',`"${r.outDir}"`,...extraArgs);
  const line=parts.join(' ');
  // CRLF; %ERRORLEVEL% written with a leading space so a bare "0>" is never read
  // as a stdin redirection.
  return ['@echo off',
    `set "PATH=${cfg.pathPrefix}"`,
    `${line} > "${r.log}" 2>&1`,
    `echo %ERRORLEVEL% > "${r.exit}"`,''].join('\r\n');
}
export function buildLaunchCommand(cfg,runId){
  const r=remotePaths(cfg,runId);
  return `wmic process call create "cmd /c ${r.wrapper}"`;
}
export function buildPollCommand(cfg,runId){
  const r=remotePaths(cfg,runId);
  return `if exist "${r.exit}" (type "${r.exit}") else (echo __RUNNING__)`;
}
export function buildLogCommand(cfg,runId){
  const r=remotePaths(cfg,runId);
  return `if exist "${r.log}" type "${r.log}"`;
}
export function buildCleanupCommand(cfg,runId){
  const r=remotePaths(cfg,runId);
  return `rmdir /s /q "${r.dir}"`;
}
export function buildKillCommand(pid){
  if(!Number.isInteger(pid)||pid<=0)throw fail('Invalid remote pid to stop','CUDA_BAD_PID',400);
  return `taskkill /PID ${pid} /T /F`;
}

export function parseVersion(text){
  const m=String(text||'').match(/LichtFeld Studio (v[^\s]+)\s*\(([0-9a-f]+)\)/);
  return m?{version:m[1],sourceCommit:m[2]}:null;
}
export function parseGpu(text){
  for(const line of String(text||'').split(/\r?\n/)){
    const m=line.match(/^(.+?),\s*(\d+),\s*(\d+),\s*(\d+)\s*$/);
    if(m)return {name:m[1].trim(),utilizationPct:Number(m[2]),memoryUsedMiB:Number(m[3]),memoryTotalMiB:Number(m[4])};
  }
  return null;
}
export function parseWmic(text){
  const pid=String(text||'').match(/ProcessId\s*=\s*(\d+)/i),ret=String(text||'').match(/ReturnValue\s*=\s*(\d+)/i);
  return {pid:pid?Number(pid[1]):null,returnValue:ret?Number(ret[1]):null};
}
// Progress lines look like: "Training [====>    ] 43% | iter 3010/7000 | Loss 0.0421 | Splats 240113"
// We parse leniently: percent is the reliable field; iter/loss/splats are best-effort.
export function parseProgressLine(line){
  const s=String(line||'');
  const pct=s.match(/(\d+(?:\.\d+)?)\s*%/);
  if(!/Training/i.test(s)&&!pct)return null;
  const iter=s.match(/iter(?:ation)?\s*[:=]?\s*(\d+)\s*\/\s*(\d+)/i)||s.match(/\b(\d+)\s*\/\s*(\d+)\b/);
  const loss=s.match(/loss\s*[:=]?\s*([0-9]*\.?[0-9]+(?:e[-+]?\d+)?)/i);
  const splats=s.match(/splats?\s*[:=]?\s*(\d+)/i);
  const out={};
  if(pct)out.percent=Number(pct[1]);
  if(iter){out.iteration=Number(iter[1]);out.total=Number(iter[2])}
  if(loss)out.loss=Number(loss[1]);
  if(splats)out.splats=Number(splats[1]);
  return Object.keys(out).length?out:null;
}
export function scanProgress(logText){
  let latest=null;
  const done=/Training completed successfully/i.test(logText);
  const finalSplats=[...String(logText).matchAll(/Final splats:\s*(\d+)/gi)].at(-1);
  for(const line of String(logText).split(/\r?\n/)){const p=parseProgressLine(line);if(p)latest=p}
  return {latest,done,finalSplats:finalSplats?Number(finalSplats[1]):null};
}
export function parseFinalMetrics(csvText){
  const lines=String(csvText||'').trim().split(/\r?\n/).filter(Boolean);
  if(lines.length<2)return null;
  const header=lines[0].split(',').map(s=>s.trim());
  const last=lines.at(-1).split(',').map(s=>s.trim());
  const row={};header.forEach((h,i)=>{const n=Number(last[i]);row[h]=Number.isFinite(n)&&last[i]!==''?n:last[i]});
  return {header,row};
}

// Verify copied-back artifacts really exist and are non-empty. PLY is required.
export function verifyOutputs(localOutDir,{requireMetrics=true,requireProject=true}={}){
  if(!fs.existsSync(localOutDir)||!fs.statSync(localOutDir).isDirectory())throw fail('Trainer output directory was not copied back','CUDA_NO_OUTPUT',500);
  const walk=dir=>fs.readdirSync(dir,{withFileTypes:true}).flatMap(e=>{const f=path.join(dir,e.name);return e.isDirectory()?walk(f):[f]});
  const files=walk(localOutDir);
  const nonEmpty=f=>{try{return fs.statSync(f).size>0}catch{return false}};
  const plys=files.filter(f=>f.toLowerCase().endsWith('.ply')&&nonEmpty(f));
  if(!plys.length)throw fail('No non-empty trained .ply splat was produced','CUDA_NO_PLY',500);
  const ply=plys.sort((a,b)=>fs.statSync(b).size-fs.statSync(a).size)[0];
  const metricsCsv=files.find(f=>path.basename(f).toLowerCase()==='metrics.csv'&&nonEmpty(f))||null;
  const projectLicht=files.find(f=>path.basename(f).toLowerCase()==='project.licht'&&nonEmpty(f))||null;
  if(requireMetrics&&!metricsCsv)throw fail('metrics.csv is missing or empty in the trainer output','CUDA_NO_METRICS',500);
  if(requireProject&&!projectLicht)throw fail('project.licht is missing or empty in the trainer output','CUDA_NO_PROJECT',500);
  return {ply,plyBytes:fs.statSync(ply).size,metricsCsv,projectLicht,files};
}

// Default transport: run a process, buffer bounded output, enforce a timeout,
// honour an AbortSignal. Replaceable in tests.
export function defaultRun(cmd,args,{timeoutMs=60_000,signal}={}){
  return new Promise((resolve,reject)=>{
    if(signal?.aborted)return reject(fail('Aborted before spawn','CUDA_ABORTED',499));
    let child;try{child=spawn(cmd,args,{stdio:['ignore','pipe','pipe']})}catch(error){return reject(fail(`Could not spawn ${cmd}: ${error.message}`,'CUDA_SPAWN',500))}
    let stdout='',stderr='',done=false,timedOut=false;
    const cap=s=>s.length>1_000_000?s.slice(-1_000_000):s;
    const timer=setTimeout(()=>{timedOut=true;try{child.kill('SIGKILL')}catch{}},timeoutMs);
    const onAbort=()=>{try{child.kill('SIGKILL')}catch{}};
    signal?.addEventListener('abort',onAbort,{once:true});
    const finish=fn=>{if(done)return;done=true;clearTimeout(timer);signal?.removeEventListener('abort',onAbort);fn()};
    child.stdout.on('data',c=>{stdout=cap(stdout+c)});
    child.stderr.on('data',c=>{stderr=cap(stderr+c)});
    child.on('error',error=>finish(()=>reject(fail(`${cmd} failed to run: ${error.message}`,'CUDA_SPAWN',500))));
    child.on('close',code=>finish(()=>resolve({code,stdout,stderr,timedOut})));
  });
}

export function cudaTrainerConfigFromEnv(env=process.env){
  const cfg={...DEFAULTS};
  const map={STUDIO_CUDA_HOST:'host',STUDIO_CUDA_BINARY:'binary',STUDIO_CUDA_RUNS_DIR:'runsDir',STUDIO_CUDA_PATH_PREFIX:'pathPrefix',STUDIO_CUDA_IMAGES_SUBDIR:'imagesSubdir'};
  for(const [key,field] of Object.entries(map))if(env[key])cfg[field]=env[key];
  if(env.STUDIO_CUDA_SSH_OPTIONS)cfg.sshOptions=env.STUDIO_CUDA_SSH_OPTIONS.split(/\s+/).filter(Boolean);
  for(const [key,field] of Object.entries({STUDIO_CUDA_GPU_BUSY_PCT:'gpuBusyPercent',STUDIO_CUDA_POLL_MS:'pollIntervalMs',STUDIO_CUDA_TRAIN_TIMEOUT_MS:'trainTimeoutMs'})){
    if(env[key]!==undefined){const n=Number(env[key]);if(Number.isFinite(n))cfg[field]=n}
  }
  return cfg;
}

export function createCudaTrainer(config={}){
  const cfg=Object.freeze({...DEFAULTS,...config,
    sshOptions:[...(config.sshOptions||DEFAULTS.sshOptions)]});
  const run=config.run||defaultRun;
  const sleep=config.sleep||(ms=>delay(ms));
  const now=config.now||(()=>new Date().toISOString());
  if(typeof run!=='function'||typeof sleep!=='function')throw fail('run and sleep must be functions');

  const ssh=(remoteCommand,{timeoutMs=cfg.sshTimeoutMs,signal}={})=>{const {cmd,args}=sshInvocation(cfg,remoteCommand);return run(cmd,args,{timeoutMs,signal})};
  const scp=(spec,{timeoutMs=cfg.sshTimeoutMs,signal}={})=>{const {cmd,args}=scpInvocation(cfg,spec);return run(cmd,args,{timeoutMs,signal})};
  const unreachable=r=>r.timedOut||r.code===255;

  async function probe({signal}={}){
    let r;
    try{r=await ssh(buildProbeCommand(cfg),{timeoutMs:cfg.probeTimeoutMs,signal})}
    catch(error){return {id:'scanstation2-ref',host:cfg.host,available:false,reason:`SSH transport error: ${error.message}`}}
    const text=`${r.stdout}\n${r.stderr}`;
    if(unreachable(r))return {id:'scanstation2-ref',host:cfg.host,available:false,reason:`${cfg.host} is unreachable over SSH (${r.timedOut?'timed out':'ssh exit 255'})`,raw:text.slice(-800)};
    const version=parseVersion(text);
    if(!version)return {id:'scanstation2-ref',host:cfg.host,available:false,reason:'Reference binary did not report a LichtFeld Studio version',raw:text.slice(-800)};
    const gpu=parseGpu(text);
    return {id:'scanstation2-ref',host:cfg.host,available:true,reason:null,binary:cfg.binary,
      version:version.version,sourceCommit:version.sourceCommit,gpu,
      label:`${gpu?.name||'CUDA GPU'} · ${cfg.host}`};
  }

  async function train(spec={}){
    const {datasetDir,outDir,strategy='mrnf',iterations,seed=null,eval:evalOn=true,
      extraArgs=[],onProgress=()=>{},signal,skipGpuGate=false}=spec;
    const runId=spec.runId||('cuda-'+randomUUID());
    assertRunId(runId);
    if(typeof datasetDir!=='string'||!path.isAbsolute(datasetDir)||!fs.existsSync(datasetDir))throw fail('datasetDir must be an existing absolute path','CUDA_BAD_DATASET',400);
    if(!fs.existsSync(path.join(datasetDir,'images'))||!fs.existsSync(path.join(datasetDir,'sparse')))throw fail('datasetDir must contain images/ and sparse/ (a prepared COLMAP dataset)','CUDA_BAD_DATASET',400);
    if(typeof outDir!=='string'||!path.isAbsolute(outDir))throw fail('outDir must be an absolute path','CUDA_BAD_OUTDIR',400);
    if(!STRATEGY_SET.has(strategy))throw fail(`strategy must be one of ${STRATEGIES.join(', ')}`,'CUDA_BAD_STRATEGY',400);
    if(!Number.isInteger(iterations)||iterations<1||iterations>200000)throw fail('iterations must be an integer in 1..200000','CUDA_BAD_ITERS',400);
    fs.mkdirSync(outDir,{recursive:true});
    const r=remotePaths(cfg,runId);
    const started=Date.now();
    const emit=(state,stage,extra={})=>{try{onProgress({state,stage,runId,updated:now(),...extra})}catch{}};
    const throwIfAborted=()=>{if(signal?.aborted)throw fail('Reconstruction cancelled','CUDA_ABORTED',499)};
    let launched=false,remotePid=null;
    try{
      // 1. Preflight: real capability + GPU-idle gate so we never disrupt the console.
      emit('preflight','Checking the CUDA reference binary and GPU');throwIfAborted();
      const cap=await probe({signal});
      if(!cap.available)throw fail(cap.reason||'CUDA worker is unavailable','CUDA_UNAVAILABLE',503);
      if(!skipGpuGate&&cap.gpu&&Number.isFinite(cap.gpu.utilizationPct)&&cap.gpu.utilizationPct>=cfg.gpuBusyPercent)
        throw fail(`GPU is busy (${cap.gpu.utilizationPct}% >= ${cfg.gpuBusyPercent}%); refusing to disrupt the console session`,'CUDA_GPU_BUSY',409);
      // 2. Remote run dir.
      throwIfAborted();emit('preparing','Creating the remote run directory');
      const mk=await ssh(buildMkdirCommand(cfg,runId),{signal});
      if(mk.code!==0)throw fail(`Could not create remote run dir: ${(mk.stderr||mk.stdout).trim().slice(-400)}`,'CUDA_MKDIR',500);
      // 3. Upload dataset.
      throwIfAborted();emit('uploading','Uploading the prepared dataset to the CUDA host');
      const up=await scp({recursive:true,src:datasetDir,dest:`${cfg.host}:${r.datasetFwd}`},{timeoutMs:cfg.uploadTimeoutMs,signal});
      if(up.code!==0)throw fail(`Dataset upload failed: ${(up.stderr||up.stdout).trim().slice(-400)}`,'CUDA_UPLOAD',500);
      // 4. Upload the wrapper script.
      throwIfAborted();
      const wrapperText=buildWrapperScript(cfg,{runId,iterations,strategy,eval:evalOn,extraArgs});
      const localWrapper=path.join(fs.mkdtempSync(path.join(os.tmpdir(),'cuda-wrap-')),'run.cmd');
      fs.writeFileSync(localWrapper,wrapperText);
      const upw=await scp({src:localWrapper,dest:`${cfg.host}:${r.dirFwd}/run.cmd`},{signal});
      fs.rmSync(path.dirname(localWrapper),{recursive:true,force:true});
      if(upw.code!==0)throw fail(`Wrapper upload failed: ${(upw.stderr||upw.stdout).trim().slice(-400)}`,'CUDA_UPLOAD',500);
      // 5. Detached launch (survives this SSH channel).
      throwIfAborted();emit('training','Launching the CUDA trainer',{progress:0});
      const launch=await ssh(buildLaunchCommand(cfg,runId),{timeoutMs:cfg.launchTimeoutMs,signal});
      const w=parseWmic(`${launch.stdout}\n${launch.stderr}`);
      if(launch.code!==0||w.returnValue!==0||!w.pid)throw fail(`Trainer did not launch (wmic returnValue=${w.returnValue}): ${(launch.stderr||launch.stdout).trim().slice(-400)}`,'CUDA_LAUNCH',500);
      launched=true;remotePid=w.pid;
      // 6. Poll the host-side log until the exit sentinel appears.
      const deadline=started+cfg.trainTimeoutMs;let exitCode=null,lastLog='';
      while(exitCode===null){
        if(signal?.aborted)throw fail('Reconstruction cancelled','CUDA_ABORTED',499);
        if(Date.now()>deadline)throw fail(`Training exceeded ${Math.round(cfg.trainTimeoutMs/60000)} min without finishing`,'CUDA_TIMEOUT',504);
        await sleep(cfg.pollIntervalMs);
        const poll=await ssh(buildPollCommand(cfg,runId),{signal});
        const val=(poll.stdout||'').replace(/\r/g,'').trim();
        const logR=await ssh(buildLogCommand(cfg,runId),{signal});
        lastLog=logR.stdout||lastLog;
        const prog=scanProgress(lastLog);
        if(prog.latest){const p=prog.latest;const progress=Number.isFinite(p.percent)?Math.max(0,Math.min(0.95,p.percent/100)):undefined;
          emit('training',`Training iter ${p.iteration??'?'}/${p.total??'?'}`,{progress,iteration:p.iteration,total:p.total,loss:p.loss,splats:p.splats,remotePid});}
        if(poll.code===0&&/^-?\d+$/.test(val))exitCode=Number(val);
        else if(poll.code!==0&&unreachable(poll))throw fail(`Lost SSH contact with ${cfg.host} while training`,'CUDA_SSH_LOST',503);
      }
      // 7. Honest exit gate.
      if(exitCode!==0){
        const tail=lastLog.replace(/\r/g,'').trim().slice(-1500);
        throw fail(`CUDA training exited with code ${exitCode}. Log tail:\n${tail}`,'CUDA_TRAIN_FAILED',500);
      }
      // 8. Copy back the output directory.
      throwIfAborted();emit('collecting','Copying the trained splat and metrics back');
      const dl=await scp({recursive:true,src:`${cfg.host}:${r.outFwd}`,dest:outDir},{timeoutMs:cfg.downloadTimeoutMs,signal});
      if(dl.code!==0)throw fail(`Output download failed: ${(dl.stderr||dl.stdout).trim().slice(-400)}`,'CUDA_DOWNLOAD',500);
      // 9. Verify copied artifacts really exist and are non-empty.
      emit('verifying','Verifying the trained splat, metrics and project',{progress:0.98});
      const localOut=fs.existsSync(path.join(outDir,'out'))?path.join(outDir,'out'):outDir;
      const artifacts=verifyOutputs(localOut,{requireMetrics:cfg.requireMetrics,requireProject:cfg.requireProject});
      const metrics=artifacts.metricsCsv?parseFinalMetrics(fs.readFileSync(artifacts.metricsCsv,'utf8')):null;
      const completion=scanProgress(lastLog);
      const result={runId,ok:true,outDir:localOut,ply:artifacts.ply,plyBytes:artifacts.plyBytes,
        metricsCsv:artifacts.metricsCsv,projectLicht:artifacts.projectLicht,metrics,
        finalSplats:completion.finalSplats,strategy,iterations,seed,evalEnabled:!!evalOn,
        version:cap.version,sourceCommit:cap.sourceCommit,gpu:cap.gpu,host:cfg.host,remotePid,
        trainingSeconds:(Date.now()-started)/1000,logTail:lastLog.replace(/\r/g,'').slice(-4000)};
      emit('completed','Verified CUDA reconstruction ready',{progress:1,result});
      if(!cfg.keepRemoteOnSuccess)await ssh(buildCleanupCommand(cfg,runId),{signal}).catch(()=>{});
      return result;
    }catch(error){
      const cancelled=signal?.aborted||error.code==='CUDA_ABORTED';
      if(launched){
        if(remotePid)await ssh(buildKillCommand(remotePid),{}).catch(()=>{});
      }
      if(launched&&(cancelled||!cfg.keepRemoteOnError))await ssh(buildCleanupCommand(cfg,runId),{}).catch(()=>{});
      emit(cancelled?'cancelled':'failed',cancelled?'Reconstruction cancelled':`Reconstruction failed: ${error.message}`,{error:error.message,code:error.code});
      throw error;
    }
  }

  return {config:cfg,probe,train,
    _internal:{ssh,scp,remotePaths:id=>remotePaths(cfg,id)}};
}
