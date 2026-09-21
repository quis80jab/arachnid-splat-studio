/** Trusted, CPU-only inspection boundary. Never construct this from HTTP input.
 * Inputs are read-only; the only writes are one private temporary request.
 * Parent owns authorization, historical provenance, locks and resume execution. */
import fs from 'node:fs/promises';
import {constants} from 'node:fs';
import path from 'node:path';
import {spawn} from 'node:child_process';
import {createHash,randomUUID} from 'node:crypto';
import {isDeepStrictEqual as equal} from 'node:util';
import {createAppleResumeIO} from './apple-training-resume-io.mjs';
import {APPLE_RESUME_PIN,APPLE_RESUME_LIMITS,appleResumeRecipeArguments,parseResumeJSON} from './apple-training-resume.mjs';

export const APPLE_RESUME_INSPECTOR_LIMITS=Object.freeze({requestBytes:1024**2,stdoutBytes:1024**2,
  stderrBytes:65536,binaryBytes:512*1024**2,recipeBytes:65536,timeoutMs:60000,
  graceMs:1000,reapMs:3000});
const L=APPLE_RESUME_INSPECTOR_LIMITS;
const object=x=>x!==null&&typeof x==='object'&&!Array.isArray(x);
const hashOK=x=>typeof x==='string'&&/^[a-f0-9]{64}$/.test(x);
const positive=(x,max)=>Number.isSafeInteger(x)&&x>0&&x<=max;
const child=x=>typeof x==='string'&&/^[A-Za-z0-9][A-Za-z0-9_.-]*$/.test(x);
const sha=b=>createHash('sha256').update(b).digest('hex');
const wire=({path,bytes,sha256})=>({path,bytes,sha256});
const sameInode=(a,b)=>a.dev===b.dev&&a.ino===b.ino;
function freeze(value){if(value&&typeof value==='object'){for(const v of Object.values(value))freeze(v);Object.freeze(value);}return value;}
export class AppleResumeInspectorError extends Error {
  constructor(code,message,details={}){super(message);this.name='AppleResumeInspectorError';this.code=code;this.statusCode=422;Object.assign(this,details);}
}
const fail=(code,message,details)=>{throw new AppleResumeInspectorError(code,message,details);};
const need=(ok,code,message)=>{if(!ok)fail(code,message);};
function options(o,allowed){need(object(o)&&Object.keys(o).every(k=>allowed.includes(k)),'INVALID_OPTIONS','Unknown or malformed trusted inspection options');}
function descriptor(value,max){
  options(value,['relative','expected']);options(value.expected,['bytes','sha256']);
  need(positive(value.expected.bytes,max)&&hashOK(value.expected.sha256),'INVALID_ATTESTATION','A trusted original size and SHA-256 are required');
  return {relative:value.relative,maxBytes:max,expected:{...value.expected}};
}
function overlap(a,b){return a===b||a.startsWith(b+'/')||b.startsWith(a+'/');}
function wrap(error){return error?.code?error:new AppleResumeInspectorError('INSPECTION_IO_FAILED','Inspection filesystem operation failed',{cause:error});}

// A live child owns its process group. Do not use shell execution, child.kill()
// alone, inherited environments, or successful JSON before close as completion.
function runProcess({file,requestFile,directory,signal,abortError,spawnImpl,killGroup,limits}){
  return new Promise((resolve,reject)=>{
    let proc,closed=false,settled=false,problem,termTimer,reapTimer;
    let stdoutBytes=0,stderrBytes=0;const stdout=[],stderr=[];
    const diagnostic=()=>Buffer.concat(stderr).toString('utf8');
    const finish=(error,result)=>{
      if(settled)return;settled=true;clearTimeout(termTimer);clearTimeout(reapTimer);signal.removeEventListener('abort',onAbort);
      if(error){error.stderr=diagnostic();error.childClosed=closed;reject(error);}else resolve(result);
    };
    const send=sig=>{
      if(!positive(proc?.pid,2147483647)||proc.pid<=1)return;
      try{killGroup(proc.pid,sig);}catch(e){if(e?.code!=='ESRCH'&&problem)problem.signalError=String(e?.code??'unknown');}
    };
    const stop=error=>{
      if(settled||problem)return;problem=error;
      send('SIGTERM');
      if(settled)return;
      termTimer=setTimeout(()=>{
        send('SIGKILL');
        if(settled)return;
        reapTimer=setTimeout(()=>{
          proc?.stdout?.destroy();proc?.stderr?.destroy();
          finish(new AppleResumeInspectorError('PROCESS_NOT_REAPED','Inspection process did not close after termination; scratch is retained for recovery',{cause:problem,cleanupRequired:true,processGroupId:proc?.pid}));
        },limits.reapMs);
      },limits.graceMs);
    };
    function onAbort(){stop(abortError());}
    if(signal.aborted){finish(abortError());return;}
    try{
      proc=spawnImpl(file,['--inspect-resume-json',requestFile],{
        cwd:directory,shell:false,detached:true,stdio:['ignore','pipe','pipe'],
        env:{PATH:'/usr/bin:/bin:/usr/sbin:/sbin',LANG:'C',LC_ALL:'C',
          VK_DRIVER_FILES:`${directory}/no-vulkan-drivers.json`,VK_ICD_FILENAMES:`${directory}/no-vulkan-drivers.json`}
      });
    }catch(e){finish(new AppleResumeInspectorError('SPAWN_FAILED','Could not start the attested inspection executable',{cause:e}));return;}
    if(!proc||typeof proc.on!=='function'){
      finish(new AppleResumeInspectorError('INVALID_PROCESS_BOUNDARY','Process adapter did not return a child process'));return;
    }
    proc.on('error',e=>{
      const error=new AppleResumeInspectorError('SPAWN_FAILED','Inspection child reported an execution error',{cause:e});
      stop(error); // Even failed exec emits close after its pipes have closed.
    });
    proc.once('close',(code,exitSignal)=>{
      closed=true;if(settled)return;
      if(problem){finish(problem);return;}
      if(code!==0||exitSignal){finish(new AppleResumeInspectorError('NATIVE_REFUSED',`Native CPU inspection refused (exit ${String(code)}, signal ${String(exitSignal)})`,{exitCode:code,exitSignal}));return;}
      finish(null,{stdout:Buffer.concat(stdout),stderr:diagnostic()});
    });
    const collect=(which,chunk)=>{
      if(settled)return;
      if(!Buffer.isBuffer(chunk)){
        if(typeof chunk!=='string'){stop(new AppleResumeInspectorError('INVALID_PROCESS_BOUNDARY','Native output was not bytes'));return;}
        chunk=Buffer.from(chunk);
      }
      const count=which==='stdout'?stdoutBytes:stderrBytes,cap=which==='stdout'?limits.stdoutBytes:limits.stderrBytes;
      if(count<cap)(which==='stdout'?stdout:stderr).push(Buffer.from(chunk.subarray(0,cap-count)));
      const next=Math.min(cap+1,count+chunk.length);
      if(which==='stdout')stdoutBytes=next;else stderrBytes=next;
      if(next>cap)stop(new AppleResumeInspectorError('OUTPUT_LIMIT',`Native ${which} exceeded its bounded byte limit`));
    };
    if(!proc.stdout||!proc.stderr||typeof proc.stdout.on!=='function'||typeof proc.stderr.on!=='function'){
      stop(new AppleResumeInspectorError('INVALID_PROCESS_BOUNDARY','Inspection requires piped stdout and stderr'));
    }else{
      proc.stdout.on('data',b=>collect('stdout',b));proc.stderr.on('data',b=>collect('stderr',b));
      for(const stream of [proc.stdout,proc.stderr])stream.on('error',e=>stop(new AppleResumeInspectorError('PROCESS_IO_FAILED','Native output pipe failed',{cause:e})));
    }
    signal.addEventListener('abort',onAbort,{once:true});if(signal.aborted)onAbort();
  });
}

/** Configuration is an attested server snapshot. inspect() takes only signal.
 * spawnImpl/killGroup are explicit deterministic test seams, never request input. */
export async function createAppleResumeInspector(configuration){
  options(configuration,['binary','inputs','capabilities','scratchRoot','limits','spawnImpl','killGroup']);
  const {binary,inputs,scratchRoot,spawnImpl=spawn,killGroup=(pid,sig)=>process.kill(-pid,sig)}=configuration;
  options(binary,['root','file']);options(inputs,['root','checkpoint','dataset']);
  const binaryRoot=binary.root,inputRoot=inputs.root;
  const caps=structuredClone(configuration.capabilities);
  need(caps?.schemaVersion===1&&caps.backend==='apple-vulkan-experimental'&&caps.pinnedRevision===APPLE_RESUME_PIN&&hashOK(caps.buildIdentity)&&caps.checkpointInspection==='apple-resume-inspection-v1'&&caps.experimentalTraining===true&&caps.productionTraining===false&&caps.fullTrainingParity===false&&caps.cudaRuntimeRequired===false,'INCOMPATIBLE_CAPABILITY','An attested experimental CPU inspection capability/build is required');
  need(typeof spawnImpl==='function'&&typeof killGroup==='function','INVALID_OPTIONS','Invalid trusted process adapters');
  const requested=configuration.limits??{};options(requested,['requestBytes','stdoutBytes','stderrBytes','timeoutMs','graceMs','reapMs']);
  const limits={...L,...requested};
  for(const [key,max] of Object.entries({requestBytes:L.requestBytes,stdoutBytes:L.stdoutBytes,stderrBytes:L.stderrBytes,timeoutMs:300000,graceMs:5000,reapMs:10000}))need(positive(limits[key],max),'INVALID_OPTIONS',`Invalid inspection ${key} limit`);
  const binarySpec=descriptor(binary.file,L.binaryBytes),checkpointSpec=descriptor(inputs.checkpoint,APPLE_RESUME_LIMITS.checkpointBytes),datasetSpec=descriptor(inputs.dataset,APPLE_RESUME_LIMITS.jsonBytes);
  const binaryIO=await createAppleResumeIO({root:binaryRoot,files:{binary:binarySpec}});
  const inputIO=await createAppleResumeIO({root:inputRoot,files:{checkpoint:checkpointSpec,dataset:datasetSpec}});
  // A dedicated existing scratch root is required. Never create a parent root
  // or select a root from a checkpoint/manifest/client path.
  const scratchIO=await createAppleResumeIO({root:scratchRoot,files:{unused:{relative:'never-read'}},directories:{probe:`probe-${randomUUID()}`}});
  need(!overlap(scratchRoot,binaryIO.root)&&!overlap(scratchRoot,inputIO.root),'UNSAFE_SCRATCH','Scratch root may not overlap executable or input scopes');
  const scratchBefore=await fs.lstat(scratchRoot,{bigint:true});
  const uid=BigInt(process.getuid());
  need(scratchBefore.isDirectory()&&!scratchBefore.isSymbolicLink()&&scratchBefore.uid===uid&&(scratchBefore.mode&0o7777n)===0o700n,'UNSAFE_SCRATCH','Scratch root must be an existing, current-user-owned mode-0700 directory');
  const scratchIdentity={dev:scratchBefore.dev,ino:scratchBefore.ino};
  let busy=false,quarantined=false;
  async function scratchStable(){
    // Re-enters the pinned IO root, validating every ancestor without enumerating
    // unrelated scratch sessions; then verify ownership/permissions/identity.
    await scratchIO.checkAbsent('probe');
    const now=await fs.lstat(scratchRoot,{bigint:true});
    need(now.isDirectory()&&!now.isSymbolicLink()&&sameInode(now,scratchIdentity)&&now.uid===uid&&(now.mode&0o7777n)===0o700n,'SCRATCH_CHANGED','Approved private scratch root changed');
  }
  return Object.freeze({
    async inspect(opts={}){
      options(opts,['signal']);need(opts.signal===undefined||opts.signal instanceof AbortSignal,'INVALID_OPTIONS','Expected an AbortSignal only');
      need(!quarantined,'INSPECTOR_QUARANTINED','An earlier cleanup/process failure requires parent recovery');
      need(!busy,'BUSY','This inspector already has an active inspection');busy=true;
      const controller=new AbortController();let timedOut=false;
      const deadline=performance.now()+limits.timeoutMs;
      const cancel=()=>controller.abort();opts.signal?.addEventListener('abort',cancel,{once:true});if(opts.signal?.aborted)cancel();
      const timer=setTimeout(()=>{timedOut=true;controller.abort();},limits.timeoutMs);
      const abortError=()=>new AppleResumeInspectorError(timedOut?'TIMEOUT':'CANCELLED',timedOut?'CPU inspection exceeded its deadline':'CPU inspection was cancelled');
      const live=()=>{if(performance.now()>=deadline){timedOut=true;controller.abort();}if(controller.signal.aborted)throw abortError();};
      const ioOpts={signal:controller.signal};
      let directory,allocated=false,dirHandle,dirStat,requestPath,requestStat,requestIO,requestProof;
      let childNotReaped=false,result,problem;
      async function privateDirStable(){
        await scratchStable();const named=await fs.lstat(directory,{bigint:true}),opened=await dirHandle.stat({bigint:true});
        need(named.isDirectory()&&!named.isSymbolicLink()&&sameInode(named,dirStat)&&sameInode(opened,dirStat)&&named.uid===uid&&(named.mode&0o7777n)===0o700n,'SCRATCH_CHANGED','Private request directory was replaced or exposed');
      }
      try{
        live();await scratchStable();
        const binaryProof=await binaryIO.hashFile('binary',ioOpts),checkpoint=await inputIO.readCheckpoint('checkpoint',ioOpts),manifest=await inputIO.readJSON('dataset',ioOpts);
        const m=checkpoint.envelope.metadata,r=m.schedule_state.recipe;
        const recipeArguments=appleResumeRecipeArguments(m);
        need(r.build_identity===caps.buildIdentity,'INCOMPATIBLE_BUILD','Checkpoint recipe differs from the attested executable build');
        need(m.schedule_state.dataset_id===manifest.sha256,'DATASET_MISMATCH','Prepared manifest differs from the checkpoint dataset identity');
        need(typeof m.random_state.mt19937_64==='string'&&m.random_state.mt19937_64.length>0&&m.random_state.mt19937_64.length<=16384,'INVALID_STATE','Missing or oversized saved RNG text');
        const d=manifest.value;
        need(d.schema_version===1&&d.kind==='lichtfeld-apple-experimental-rgb'&&Array.isArray(d.frames)&&d.frames.length>0&&d.frames.length<=256,'INVALID_DATASET','Unsupported bounded prepared manifest');
        const preparedRoot=path.posix.dirname(manifest.path),payloadSpecs={},keys=[],names=new Set([path.posix.basename(manifest.path)]);let total=manifest.bytes;
        const add=(name,digest,bytes)=>{
          need(child(name)&&!names.has(name)&&hashOK(digest)&&positive(bytes,4096*4096*12),'INVALID_DATASET','Prepared payload must have a unique direct-child name, bounded dimensions and SHA');
          total+=bytes;need(total<=8*1024**3,'SIZE_LIMIT','Prepared data exceeds 8 GiB');names.add(name);
          const key=`payload-${keys.length}`;keys.push(key);payloadSpecs[key]={relative:name,maxBytes:bytes,expected:{bytes,sha256:digest}};
        };
        for(const frame of d.frames){
          const c=frame?.camera;need(positive(c?.width,4096)&&positive(c?.height,4096),'INVALID_DATASET','Invalid prepared image dimensions');
          const pixels=c.width*c.height;add(frame.rgb,frame.sha256,pixels*12);
          if(Object.hasOwn(frame,'rgb8'))add(frame.rgb8,frame.rgb8_sha256,pixels*3);
          else need(!Object.hasOwn(frame,'rgb8_sha256'),'INVALID_DATASET','Orphan RGB8 hash');
          if(Object.hasOwn(d,'depth')||r.depth_weight>0)add(frame.depth,frame.depth_sha256,pixels*4);
          else need(!Object.keys(frame).some(k=>k.startsWith('depth')),'INVALID_DATASET','Depth payload lacks manifest registration');
        }
        const payloadIO=await createAppleResumeIO({root:preparedRoot,files:payloadSpecs,inventoryBytes:8*1024**3-manifest.bytes});
        const payloads=(await payloadIO.inventory(keys,ioOpts)).files;
        const preparedFiles=[manifest,...payloads].map(wire),expectedRecipeJSON=JSON.stringify(r);
        need(Buffer.byteLength(expectedRecipeJSON)<=L.recipeBytes,'SIZE_LIMIT','Expected recipe exceeds native request limit');
        const request={schema:'apple-resume-inspection-request-v1',binary:wire(binaryProof),checkpoint:wire(checkpoint.file),dataset:wire(manifest),preparedFiles,recipeArguments,expectedRecipeJSON};
        const requestBytes=Buffer.from(JSON.stringify(request));need(requestBytes.length<=limits.requestBytes,'SIZE_LIMIT','Native request exceeds bounded transport size');
        const expected={schema:'apple-resume-inspection-v1',complete:true,gpuInitialized:false,pinnedRevision:APPLE_RESUME_PIN,buildIdentity:caps.buildIdentity,binarySha256:binaryProof.sha256,
          checkpoint:{...wire(checkpoint.file),headerSha256:checkpoint.envelope.headerSha256,metadataSha256:checkpoint.envelope.metadataSha256},datasetId:manifest.sha256,recipeSha256:sha(Buffer.from(expectedRecipeJSON)),rngStateSha256:sha(Buffer.from(m.random_state.mt19937_64)),recipeArguments,preparedFiles,
          checks:{crc32:true,finitePayload:true,allAdamMoments:true,strategyState:true,rngRoundTrip:true,recipeMatch:true,datasetPayloads:true,cameraOrder:true}};
        live();await scratchStable();directory=`${scratchRoot}/inspection-${randomUUID()}`;
        // mkdir is exclusive (no recursive:true); the request uses O_EXCL too.
        await fs.mkdir(directory,{mode:0o700});allocated=true;
        dirHandle=await fs.open(directory,constants.O_RDONLY|constants.O_DIRECTORY|constants.O_NOFOLLOW);dirStat=await dirHandle.stat({bigint:true});
        await privateDirStable();requestPath=`${directory}/request.json`;
        const handle=await fs.open(requestPath,constants.O_WRONLY|constants.O_CREAT|constants.O_EXCL|constants.O_NOFOLLOW,0o600);
        try{requestStat=await handle.stat({bigint:true});need(requestStat.isFile()&&requestStat.nlink===1n&&requestStat.uid===uid&&(requestStat.mode&0o7777n)===0o600n,'UNSAFE_SCRATCH','Request file must be private and exclusive');await handle.writeFile(requestBytes);await handle.sync();}
        finally{await handle.close();}
        requestIO=await createAppleResumeIO({root:directory,files:{request:{relative:'request.json',maxBytes:limits.requestBytes,expected:{bytes:requestBytes.length,sha256:sha(requestBytes)}}}});
        requestProof=await requestIO.hashFile('request',ioOpts);
        await binaryIO.revalidate('binary',binaryProof,ioOpts);await fs.access(binaryProof.path,constants.X_OK);
        const executableStat=await fs.lstat(binaryProof.path,{bigint:true});
        need((executableStat.mode&0o6000n)===0n,'UNSAFE_BINARY','Inspection must not execute a setuid/setgid binary');
        await privateDirStable();live();
        let output,processError;
        try{output=await runProcess({file:binaryProof.path,requestFile:requestPath,directory,signal:controller.signal,abortError,spawnImpl,killGroup,limits});}
        catch(e){processError=e;childNotReaped=e.code==='PROCESS_NOT_REAPED';}
        if(!childNotReaped&&!controller.signal.aborted){
          // A zero exit / self-reported SHA is not enough: fresh local IO proofs
          // must still match the pre-execution identities, including the request.
          await privateDirStable();await requestIO.revalidate('request',requestProof,ioOpts);
          await binaryIO.revalidate('binary',binaryProof,ioOpts);await inputIO.revalidate('checkpoint',checkpoint.file,ioOpts);await inputIO.revalidate('dataset',manifest,ioOpts);
          for(let i=0;i<keys.length;i++)await payloadIO.revalidate(keys[i],payloads[i],ioOpts);
        }
        if(processError)throw processError;live();
        const response=parseResumeJSON(output.stdout,limits.stdoutBytes);
        need(equal(response,expected),'INVALID_NATIVE_RESPONSE','Native response differs from the exact executable, checkpoint, dataset, recipe, RNG, inventory or validation checks');
        live();
        result=Object.freeze({nativeInspection:freeze(response),binary:binaryProof,checkpoint,prepared:Object.freeze({manifest,files:payloads}),requestSha256:sha(requestBytes),stderr:output.stderr,inspectionOnly:true,resumeAuthorized:false});
      }catch(e){
        problem=wrap(e);
        if(controller.signal.aborted&&!childNotReaped&&problem.code!==abortError().code)problem=new AppleResumeInspectorError(abortError().code,abortError().message,{cause:problem});
      }
      finally{
        try{
          if(childNotReaped)fail('CLEANUP_REQUIRED','Unreaped process still owns its bounded scratch request');
          if(allocated){
            // No recursive deletion: remove only our own inode and empty directory.
            if(!dirHandle||!dirStat)fail('CLEANUP_REQUIRED','Private request directory creation did not reach a verifiable identity');
            await privateDirStable();
            if(requestPath){
              let current;try{current=await fs.lstat(requestPath,{bigint:true});}catch(e){if(e.code!=='ENOENT')throw e;}
              if(current){need(requestStat&&current.isFile()&&!current.isSymbolicLink()&&current.nlink===1n&&sameInode(current,requestStat),'CLEANUP_REQUIRED','Request path no longer names the created inode');await fs.unlink(requestPath);}
            }
            await privateDirStable();await fs.rmdir(directory);
          }
        }catch(cleanup){quarantined=true;problem=new AppleResumeInspectorError('CLEANUP_REQUIRED','Temporary inspection state could not be safely removed; parent recovery is required',{cause:problem??cleanup,cleanupCause:cleanup,cleanupRequired:true,scratchDirectory:directory});}
        finally{
          try{await dirHandle?.close();}catch(e){problem??=wrap(e);}
          clearTimeout(timer);opts.signal?.removeEventListener('abort',cancel);busy=false;
        }
      }
      if(problem)throw problem;
      // Cleanup still must finish; a slow cleanup cannot publish a stale success.
      live();return result;
    }
  });
}
