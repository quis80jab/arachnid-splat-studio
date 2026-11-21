// Chunked, resumable, verified file transfer to/from scanstation2 over a flaky ssh link.
//
// Why: the Tailscale link to scanstation2 (~230 ms RTT) drops mid-transfer often enough that a
// single-shot scp of a 142 MB checkpoint failed twice. Every transfer here is split into chunks
// (8 MB by default); each chunk is sent with its own hard timeout, retried with exponential
// backoff, and verified by sha256 on the far side. Chunks already present with a matching sha256
// are skipped, so a dropped link RESUMES instead of restarting — even across Studio runs, because
// uploads land under a sha256-addressed directory (Q:\lfs-ref\nn\models\<sha>\). The box side is
// plain cmd.exe + certutil (PowerShell is broken on scanstation2); reassembly is `copy /b`; the
// whole file's sha256 is verified before it is moved into place and used.
//
// Downloads (result fetch-back) mirror this: the box splits the file into parts with
// tools/nn_chunks.py and reports per-part sha256; each part is fetched with retries, verified
// locally, and the reassembled file is verified against the whole-file sha256.
//
// Every transport call is injected (`ssh(command,{timeoutMs,signal})`, `scp(src,dest,{timeoutMs,signal})`)
// so the tests need no SSH.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';

export const STAGING_DEFAULTS=Object.freeze({
  chunkBytes:8*1024*1024,
  chunkTimeoutMs:120_000,     // hard limit for ONE chunk's scp (8 MB needs ~70 kB/s to make it)
  commandTimeoutMs:60_000,    // listing / per-chunk verify / mkdir
  verifyTimeoutMs:300_000,    // whole-file sha256 + reassembly on the box
  maxAttempts:6,              // per operation (one chunk, one listing, one assembly)
  maxRetries:60,              // across the whole transfer: a link that never settles fails clearly
  backoffMs:2_000,maxBackoffMs:30_000,
  assembleBatch:150,          // parts per `copy /b` command (cmd line limit is 8191 chars)
});
export const stagingFail=(message,code='NN_REMOTE_STAGE',statusCode=503)=>Object.assign(new Error(message),{code,statusCode,status:statusCode});
const SHA=/^[a-f0-9]{64}$/;
const winJoin=(...parts)=>parts.map((p,i)=>i===0?String(p).replace(/[\\/]+$/,''):String(p).replace(/^[\\/]+|[\\/]+$/g,'')).filter(Boolean).join('\\');
const fwd=p=>String(p).replace(/\\/g,'/');
export const mb=n=>(n/1048576).toFixed(n>=10*1048576?0:1);

// ---------------------------------------------------------------- pure helpers (unit-tested)
export function planChunks(size,chunkBytes=STAGING_DEFAULTS.chunkBytes){
  if(!Number.isSafeInteger(size)||size<0)throw stagingFail(`Invalid file size ${size}`,'NN_REMOTE_STAGE',400);
  if(!Number.isSafeInteger(chunkBytes)||chunkBytes<=0)throw stagingFail(`Invalid chunk size ${chunkBytes}`,'NN_REMOTE_STAGE',400);
  const chunks=[];
  for(let offset=0,index=0;offset<size;offset+=chunkBytes,index++)chunks.push({index,name:partName(index),offset,length:Math.min(chunkBytes,size-offset)});
  return chunks;
}
export const partName=i=>`p${String(i).padStart(5,'0')}`;
/** Exponential backoff with a cap: attempt 1 → backoffMs, 2 → 2×, … */
export function backoffDelay(attempt,cfg=STAGING_DEFAULTS){return Math.min(cfg.maxBackoffMs,cfg.backoffMs*2**Math.max(0,attempt-1))}
/** cmd: hash one file when it exists. */
export function buildHashCommand(file){return `(if exist "${file}" certutil -hashfile "${file}" SHA256)`}
/** certutil -hashfile output → lowercase hex (older Windows prints the digest with spaces). */
export function parseCertutil(text){
  for(const line of String(text||'').split(/\r?\n/)){const hex=line.replace(/\s+/g,'').toLowerCase();if(SHA.test(hex))return hex}
  return null;
}
/** cmd: every part in a directory with its size and sha256, one `__PART__ name size` block each. */
export function buildPartListingCommand(partsDir){
  return `(if not exist "${partsDir}" mkdir "${partsDir}") & for %F in ("${partsDir}\\p*") do @(echo __PART__ %~nxF %~zF& certutil -hashfile "%F" SHA256)`;
}
export function parsePartListing(text){
  const parts=new Map();
  for(const block of String(text||'').split('__PART__').slice(1)){
    const [head,...rest]=block.split(/\r?\n/),m=head.trim().match(/^(p\d{5})\s+(\d+)$/);
    if(!m)continue;
    parts.set(m[1],{size:Number(m[2]),sha256:parseCertutil(rest.join('\n'))});
  }
  return parts;
}
/** cmd: reassemble parts into `partial` in batches (each batch appends with `copy /b a+b a`). */
export function buildAssembleCommands(partsDir,names,partial,batch=STAGING_DEFAULTS.assembleBatch){
  if(!names.length)return [`type nul > "${partial}"`];
  const commands=[];
  for(let i=0;i<names.length;i+=batch){
    const group=names.slice(i,i+batch).join('+');
    commands.push(i===0
      ?`cd /d "${partsDir}" && copy /b /y ${group} "${partial}" >nul`
      :`cd /d "${partsDir}" && copy /b /y "${partial}"+${group} "${partial}" >nul`);
  }
  return commands;
}
export function parseManifest(text){
  const m=String(text||'').match(/__MANIFEST__(\{.*\})/);if(!m)return null;
  try{const v=JSON.parse(m[1]);return v&&SHA.test(v.sha256)&&Array.isArray(v.chunks)?v:null}catch{return null}
}

/** " · 2.4 MB/s · ~38 s left" from bytes actually sent (resumed chunks excluded) over elapsed ms. */
export function rateText(sentBytes,elapsedMs,remainingBytes){
  if(!(sentBytes>0)||!(elapsedMs>0))return '';
  const rate=sentBytes/(elapsedMs/1000),left=remainingBytes/rate;
  const eta=!(remainingBytes>0)?'':left<90?` · ~${Math.max(1,Math.round(left))} s left`:left<5400?` · ~${Math.round(left/60)} min left`:` · ~${(left/3600).toFixed(1)} h left`;
  return ` · ${rate>=1048576?(rate/1048576).toFixed(1)+' MB/s':Math.round(rate/1024)+' kB/s'}${eta}`;
}

// ---------------------------------------------------------------- local hashing
export function readChunk(file,{offset,length}){
  const fd=fs.openSync(file,'r');
  try{const buf=Buffer.alloc(length);let got=0;while(got<length){const n=fs.readSync(fd,buf,got,length-got,offset+got);if(!n)break;got+=n}return got===length?buf:buf.subarray(0,got)}
  finally{fs.closeSync(fd)}
}
export const sha256=buf=>createHash('sha256').update(buf).digest('hex');
export async function fileSha256(file){
  const h=createHash('sha256');
  for await(const chunk of fs.createReadStream(file,{highWaterMark:1<<20}))h.update(chunk);
  return h.digest('hex');
}

// ---------------------------------------------------------------- transfer engine
/**
 * `ssh(command,{timeoutMs,signal})` and `scp(src,dest,{timeoutMs,signal})` resolve {code,stdout,stderr,timedOut}.
 * `host` is the scp host prefix. `sleep(ms)` is injectable for tests.
 */
export function createResumableTransfer({ssh,scp,host,sleep=ms=>new Promise(r=>setTimeout(r,ms)),tmpRoot=os.tmpdir(),...options}){
  const cfg=Object.freeze({...STAGING_DEFAULTS,...options});
  const text=r=>`${r?.stdout||''}\n${r?.stderr||''}`;
  const brief=r=>r?.timedOut?'timed out':r?.code==null?'connection killed':`exit ${r?.code}${text(r).trim()?': '+text(r).trim().split(/\r?\n/).slice(-2).join(' | ').slice(-240):''}`;

  /** One transfer's retry budget: per-operation attempts + a total retry cap. */
  function budget({label,onProgress,signal}){
    let retries=0;
    const emit=p=>{try{onProgress?.(p)}catch{}};
    const aborted=()=>signal?.aborted;
    const throwIfAborted=()=>{if(aborted())throw stagingFail(`Sending ${label} cancelled`,'NN_REMOTE_CANCELLED',499)};
    /** Run `op(attempt)` until it returns a non-undefined value. `op` returns {retry:reason} to retry. */
    async function attempt(what,op,progress={}){
      let last='';
      for(let k=1;k<=cfg.maxAttempts;k++){
        throwIfAborted();
        let out;
        try{out=await op(k)}catch(error){if(aborted()||error.code==='NN_REMOTE_CANCELLED')throwIfAborted();if(error.fatal)throw error;out={retry:error.message}}
        if(!out||out.retry===undefined)return out;
        last=out.retry;retries++;
        if(retries>cfg.maxRetries)throw stagingFail(`${what} failed: the link to scanstation2 kept dropping (${retries-1} retries, limit ${cfg.maxRetries}); last error: ${last}`,'NN_REMOTE_LINK');
        if(k===cfg.maxAttempts)break;
        const wait=backoffDelay(k,cfg);
        emit({phase:'staging',...progress,stage:`${progress.stage||what} · resuming after link drop (retry ${k}/${cfg.maxAttempts-1} in ${Math.round(wait/1000)} s: ${last})`,retry:k,retries,linkDrop:true});
        await sleep(wait);
      }
      throw stagingFail(`${what} failed after ${cfg.maxAttempts} attempts; last error: ${last}`,'NN_REMOTE_LINK');
    }
    return {attempt,emit,throwIfAborted,get retries(){return retries}};
  }
  const ok=r=>r&&!r.timedOut&&r.code===0;

  /**
   * Upload `local` (sha256 `sha`) to `remoteDir\name`, chunked + resumable. `remoteDir` should be
   * sha256-addressed so a partial upload resumes across runs and a complete one is sent once.
   * Returns {path, cached, bytesSent, bytesResumed, chunks, retries}.
   */
  async function upload({local,sha256:sha,remoteDir,name,label='file',onProgress,signal}){
    if(!SHA.test(String(sha)))throw stagingFail(`Upload of ${label} needs its sha256`,'NN_REMOTE_STAGE',400);
    const b=budget({label,onProgress,signal}),target=winJoin(remoteDir,name),partial=`${target}.partial`,partsDir=winJoin(remoteDir,'parts');
    const size=fs.statSync(local).size,plan=planChunks(size,cfg.chunkBytes),total=size;
    const staging=extra=>({phase:'staging',bytesDone:extra.bytesDone,bytesTotal:total,chunksDone:extra.chunksDone,chunksTotal:plan.length,...extra});

    const cached=await b.attempt(`Checking scanstation2's cache for ${label}`,async()=>{
      const r=await ssh(buildHashCommand(target),{timeoutMs:cfg.verifyTimeoutMs,signal});
      if(!ok(r))return {retry:brief(r)};
      return {hit:parseCertutil(text(r))===sha};
    });
    if(cached.hit){b.emit(staging({stage:`${label} already on scanstation2 (sha256 verified)`,bytesDone:total,chunksDone:plan.length}));return {path:target,cached:true,bytesSent:0,bytesResumed:0,chunks:plan.length,retries:b.retries}}

    const present=await b.attempt(`Listing staged ${label} chunks on scanstation2`,async()=>{
      const r=await ssh(buildPartListingCommand(partsDir),{timeoutMs:cfg.verifyTimeoutMs,signal});
      // The `for` returns non-zero when no part matches yet; trust the output over the exit code.
      if(r?.timedOut||r?.code===255)return {retry:brief(r)};
      return {parts:parsePartListing(text(r))};
    });
    const tmp=fs.mkdtempSync(path.join(tmpRoot,'nn-stage-'));
    let bytesDone=0,bytesSent=0,bytesResumed=0,chunksDone=0;
    const sendStarted=Date.now();
    try{
      for(const chunk of plan){
        b.throwIfAborted();
        const buf=readChunk(local,chunk),want=sha256(buf),have=present.parts.get(chunk.name);
        if(buf.length!==chunk.length)throw Object.assign(stagingFail(`${label} changed while it was being sent (short read at ${chunk.offset})`,'NN_REMOTE_STAGE',409),{fatal:true});
        if(have&&have.size===chunk.length&&have.sha256===want){
          bytesDone+=chunk.length;bytesResumed+=chunk.length;chunksDone++;
          b.emit(staging({stage:`Sending ${label} ${mb(bytesDone)}/${mb(total)} MB · resumed ${chunksDone}/${plan.length} chunks already on scanstation2`,bytesDone,chunksDone,resumedBytes:bytesResumed}));
          continue;
        }
        const file=path.join(tmp,chunk.name);fs.writeFileSync(file,buf);
        const remotePart=winJoin(partsDir,chunk.name),progress={stage:`Sending ${label} ${mb(bytesDone)}/${mb(total)} MB (chunk ${chunk.index+1}/${plan.length})`};
        await b.attempt(`Sending ${label} chunk ${chunk.index+1}/${plan.length}`,async()=>{
          const up=await scp(file,`${host}:${fwd(remotePart)}`,{timeoutMs:cfg.chunkTimeoutMs,signal});
          if(!ok(up))return {retry:`scp ${brief(up)}`};
          bytesSent+=chunk.length;
          const v=await ssh(buildHashCommand(remotePart),{timeoutMs:cfg.commandTimeoutMs,signal});
          if(!ok(v))return {retry:`verify ${brief(v)}`};
          const got=parseCertutil(text(v));
          if(got!==want)return {retry:`chunk ${chunk.index+1} sha256 mismatch (${got?got.slice(0,12):'unreadable'} ≠ ${want.slice(0,12)}), re-sending`};
          return {sent:true};
        },staging({...progress,bytesDone,chunksDone}));
        fs.rmSync(file,{force:true});
        bytesDone+=chunk.length;chunksDone++;
        b.emit(staging({stage:`Sending ${label} ${mb(bytesDone)}/${mb(total)} MB${rateText(bytesSent,Date.now()-sendStarted,total-bytesDone)}`,bytesDone,chunksDone,resumedBytes:bytesResumed,rateBytesPerSec:bytesSent/Math.max(0.001,(Date.now()-sendStarted)/1000)}));
      }
    }finally{fs.rmSync(tmp,{recursive:true,force:true})}

    // Reassemble from scratch on every attempt (an append interrupted by a drop is not idempotent).
    await b.attempt(`Reassembling ${label} on scanstation2`,async()=>{
      b.emit(staging({stage:`Reassembling ${label} on scanstation2 and verifying sha256`,bytesDone:total,chunksDone:plan.length}));
      for(const command of buildAssembleCommands(partsDir,plan.map(c=>c.name),partial,cfg.assembleBatch)){
        const r=await ssh(command,{timeoutMs:cfg.verifyTimeoutMs,signal});
        if(!ok(r))return {retry:`reassembly ${brief(r)}`};
      }
      const v=await ssh(buildHashCommand(partial),{timeoutMs:cfg.verifyTimeoutMs,signal});
      if(!ok(v))return {retry:`verify ${brief(v)}`};
      const got=parseCertutil(text(v));
      if(got!==sha)return {retry:`reassembled ${label} sha256 ${got?got.slice(0,12):'unreadable'} ≠ ${sha.slice(0,12)}`};
      const mv=await ssh(`move /y "${partial}" "${target}" >nul && rmdir /s /q "${partsDir}"`,{timeoutMs:cfg.commandTimeoutMs,signal});
      if(!ok(mv)){
        // The move may have happened before the link dropped: accept a verified target.
        const again=await ssh(buildHashCommand(target),{timeoutMs:cfg.verifyTimeoutMs,signal});
        if(ok(again)&&parseCertutil(text(again))===sha)return {done:true};
        return {retry:`move ${brief(mv)}`};
      }
      return {done:true};
    });
    b.emit(staging({stage:`${label} staged on scanstation2 (${mb(total)} MB, sha256 verified${bytesResumed?`, resumed ${mb(bytesResumed)} MB`:''})`,bytesDone:total,chunksDone:plan.length}));
    return {path:target,cached:false,bytesSent,bytesResumed,chunks:plan.length,retries:b.retries};
  }

  /** Small file, no chunking: scp with timeout + retries (runtime scripts, job.json). */
  async function sendSmall({local,remote,label='file',onProgress,signal}){
    const b=budget({label,onProgress,signal});
    await b.attempt(`Sending ${label}`,async()=>{const up=await scp(local,`${host}:${fwd(remote)}`,{timeoutMs:cfg.chunkTimeoutMs,signal});return ok(up)?{sent:true}:{retry:`scp ${brief(up)}`}});
  }

  /**
   * Download `remoteFile` to `local`, chunked + verified. The box splits it with
   * `"<python>" -B "<helper>" split "<file>" "<partsDir>" <chunkBytes>` (tools/nn_chunks.py),
   * which prints `__MANIFEST__{size,sha256,chunks:[{index,name,offset,length,sha256}]}`.
   */
  async function download({remoteFile,local,python,helper,label='results',onProgress,signal}){
    const b=budget({label,onProgress,signal}),partsDir=`${remoteFile}.parts`;
    const manifest=await b.attempt(`Preparing ${label} on scanstation2`,async()=>{
      const r=await ssh(`"${python}" -B "${helper}" split "${remoteFile}" "${partsDir}" ${cfg.chunkBytes}`,{timeoutMs:cfg.verifyTimeoutMs,signal});
      if(r?.timedOut||r?.code===255)return {retry:brief(r)};
      const m=parseManifest(text(r));
      if(!m)throw Object.assign(stagingFail(`Could not split ${label} on scanstation2: ${brief(r)}`,'NN_REMOTE_COLLECT',502),{fatal:true});
      return m;
    });
    const localParts=`${local}.parts`;fs.mkdirSync(localParts,{recursive:true});
    const total=manifest.size;let bytesDone=0,bytesFetched=0;const fetchStarted=Date.now();
    const progress=extra=>({phase:'returning',bytesDone,bytesTotal:total,chunksTotal:manifest.chunks.length,...extra});
    for(const chunk of manifest.chunks){
      b.throwIfAborted();
      const dest=path.join(localParts,chunk.name),valid=()=>fs.existsSync(dest)&&sha256(fs.readFileSync(dest))===chunk.sha256;
      if(!valid()){
        await b.attempt(`Fetching ${label} chunk ${chunk.index+1}/${manifest.chunks.length}`,async()=>{
          const tmp=dest+'.tmp';fs.rmSync(tmp,{force:true});
          const dl=await scp(`${host}:${fwd(winJoin(partsDir,chunk.name))}`,tmp,{timeoutMs:cfg.chunkTimeoutMs,signal});
          if(!ok(dl))return {retry:`scp ${brief(dl)}`};
          const got=fs.existsSync(tmp)?sha256(fs.readFileSync(tmp)):null;
          if(got!==chunk.sha256)return {retry:`chunk ${chunk.index+1} sha256 mismatch, re-fetching`};
          fs.renameSync(tmp,dest);bytesFetched+=chunk.length;return {done:true};
        },progress({stage:`Returning ${label} ${mb(bytesDone)}/${mb(total)} MB`}));
      }
      bytesDone+=chunk.length;
      b.emit(progress({stage:`Returning ${label} ${mb(bytesDone)}/${mb(total)} MB${rateText(bytesFetched,Date.now()-fetchStarted,total-bytesDone)}`}));
    }
    const out=fs.openSync(local,'w');
    try{for(const chunk of manifest.chunks)fs.writeSync(out,fs.readFileSync(path.join(localParts,chunk.name)))}finally{fs.closeSync(out)}
    const got=await fileSha256(local);
    if(got!==manifest.sha256){fs.rmSync(localParts,{recursive:true,force:true});throw stagingFail(`Returned ${label} sha256 ${got.slice(0,12)} ≠ ${manifest.sha256.slice(0,12)}`,'NN_REMOTE_COLLECT',502)}
    fs.rmSync(localParts,{recursive:true,force:true});
    await ssh(`rmdir /s /q "${partsDir}"`,{timeoutMs:cfg.commandTimeoutMs}).catch(()=>{});
    return {path:local,sha256:got,bytes:total,chunks:manifest.chunks.length,retries:b.retries};
  }
  return {config:cfg,upload,download,sendSmall};
}
