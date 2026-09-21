/** Exclusive copy staging only. All configuration/lease callbacks are server
 * authority, never request data. No process execution or original-file writes. */
import fs from 'node:fs/promises';
import {constants as C} from 'node:fs';
import path from 'node:path';
import {createHash,randomUUID} from 'node:crypto';
import {isDeepStrictEqual as equal} from 'node:util';
import {createAppleResumeIO} from './apple-training-resume-io.mjs';
import {validateAppleResumeStaging} from './apple-training-resume.mjs';

export const APPLE_RESUME_STAGING_LIMITS=Object.freeze({fileBytes:8*1024**3,
  copyBytes:24*1024**3+16*1024**2,originalBytes:32*1024**3,originalFiles:2304,
  copies:772,scopes:16,chunkBytes:256*1024,timeoutMs:60000,cleanupTimeoutMs:30000});
const L=APPLE_RESUME_STAGING_LIMITS,attempted=new WeakSet();
const obj=x=>x!==null&&typeof x==='object'&&!Array.isArray(x);
const positive=(n,max)=>Number.isSafeInteger(n)&&n>0&&n<=max;
const hash=()=>createHash('sha256');
const sameInode=(a,b)=>a.dev===b.dev&&a.ino===b.ino;
const id=s=>[s.dev,s.ino,s.mode,s.uid,s.gid].map(String).join(':');
function stamp(s){
  need(['dev','ino','mode','uid','gid','nlink','size','mtimeNs','ctimeNs'].every(k=>typeof s[k]==='bigint'),'UNSUPPORTED_FILESYSTEM','Nanosecond bigint stat fields required');
  return 'posix-stat-v1:'+ [s.dev,s.ino,s.mode,s.uid,s.gid,s.nlink,s.size,s.mtimeNs,s.ctimeNs].map(String).join(':');
}
export class AppleResumeStagingError extends Error {
  constructor(code,message,details={}){super(message);this.name='AppleResumeStagingError';this.code=code;this.statusCode=422;Object.assign(this,details);}
}
const fail=(code,message,details)=>{throw new AppleResumeStagingError(code,message,details);};
function need(ok,code,message){if(!ok)fail(code,message);}
function options(o,allowed){need(obj(o)&&Object.keys(o).every(k=>allowed.includes(k)),'INVALID_OPTIONS','Unknown or malformed trusted staging options');}
function relative(s){return typeof s==='string'&&s.length>0&&s.length<=4096&&!/[\\\x00-\x1f\x7f]/.test(s)&&s.split('/').every(p=>p&&p!=='.'&&p!=='..'&&Buffer.byteLength(p)<=255);}
function issued(plan){
  // The existing API has no separate brand query. Its undefined-stage refusal
  // checks WeakMap membership first and never consumes a plan or asserts a lock.
  try{validateAppleResumeStaging(plan,undefined);}catch(e){if(e?.code==='UNSAFE_DESTINATION')return;throw e;}
  fail('POLICY_CONTRACT_CHANGED','Policy no longer provides the expected non-consuming membership refusal');
}
function proofMatches(stat,proof){return stat.isFile()&&stat.nlink===1n&&String(stat.dev)===proof.device&&String(stat.ino)===proof.inode&&Number(stat.size)===proof.bytes&&stamp(stat)===proof.stamp;}
async function closeRows(rows){let error;for(const r of [...rows].reverse())if(r.handle){try{await r.handle.close();r.handle=null;}catch(e){error??=e;}}if(error)throw error;}

/** Bind ONE original policy plan and exact server allowlists. stage() only
 * accepts an AbortSignal. assertLaunchLease(context) must synchronously return
 * true while the parent holds this plan's launch lease; promises are refused. */
export async function createAppleResumeStager(config){
  options(config,['plan','jobsRoot','originalScopes','assertLaunchLease','limits','hooks']);
  const {plan,jobsRoot,assertLaunchLease,hooks}=config;issued(plan);
  need(!attempted.has(plan),'STAGING_ALREADY_ATTEMPTED','Obtain a fresh authenticated plan after any staging attempt');
  need(typeof assertLaunchLease==='function'&&(hooks===undefined||typeof hooks==='function'),'INVALID_OPTIONS','A synchronous parent launch-lease assertion is required');
  const override=config.limits??{};options(override,Object.keys(L));const limits={...L,...override};
  for(const [k,v]of Object.entries(limits))need(positive(v,k==='chunkBytes'?1024**2:['timeoutMs','cleanupTimeoutMs'].includes(k)?300000:L[k]),'INVALID_OPTIONS',`Invalid ${k} bound`);
  need(typeof jobsRoot==='string'&&path.posix.dirname(plan.directory)===jobsRoot&&plan.directory===`${jobsRoot}/${plan.id}`&&/^apple-[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/.test(plan.id)&&plan.output===`${plan.directory}/output`,'UNSAFE_DESTINATION','Use the plan UUID under its exact approved jobs root');
  need(Array.isArray(config.originalScopes)&&config.originalScopes.length>0&&config.originalScopes.length<=limits.scopes,'INVALID_SCOPE','Explicit bounded original scopes are required');
  const scopes=config.originalScopes.map(s=>{options(s,['root','files']);need(typeof s.root==='string'&&Array.isArray(s.files)&&s.files.length>0&&s.files.length<=1024&&s.files.every(relative),'INVALID_SCOPE','Expected registered relative file names');return{root:s.root,files:[...s.files]};});
  const originals=plan.originalFiles,copies=plan.copies;
  need(originals.length<=limits.originalFiles&&copies.length<=limits.copies&&originals.every(p=>positive(p.bytes,limits.fileBytes))&&originals.reduce((n,p)=>n+p.bytes,0)<=limits.originalBytes&&copies.reduce((n,c)=>n+c.source.bytes,0)<=limits.copyBytes,'SIZE_LIMIT','Plan exceeds bounded original or copied inventory');
  const originalsByPath=new Map(originals.map(p=>[p.path,p])),registered=new Map(),directories=new Set();
  for(const c of copies){
    need(relative(c.relative)&&c.destination===`${plan.directory}/${c.relative}`&&equal(originalsByPath.get(c.source.path),c.source),'UNSAFE_DESTINATION','Copy source/destination differs from the original plan');
    let d=path.posix.dirname(c.relative);while(d!=='.'){directories.add(d);d=path.posix.dirname(d);}
  }
  const expectedDirs=[...directories].sort((a,b)=>a.split('/').length-b.split('/').length||a.localeCompare(b));
  need(expectedDirs.length<=32&&!directories.has('output'),'UNSAFE_DESTINATION','Unexpected destination directory structure');
  function lease(phase){
    let held;try{held=assertLaunchLease(Object.freeze({plan,jobsRoot,phase}));}catch(cause){fail('LEASE_LOST','Parent launch lease assertion failed',{cause});}
    // Prevent an accidental rejected Promise from escaping as an unhandled error.
    if(held&&typeof held.then==='function')Promise.resolve(held).catch(()=>{});
    need(held===true,'LEASE_LOST','Parent must synchronously attest the held launch lease');
    return held;
  }
  lease('configure');
  for(const s of scopes){
    need(s.root!==plan.directory&&!s.root.startsWith(plan.directory+'/'),'INVALID_SCOPE','Original scope cannot be inside the new job');
    const specs={};
    for(const [i,rel]of s.files.entries()){
      const file=`${s.root}/${rel}`,p=originalsByPath.get(file);
      need(p&&!registered.has(file),'INVALID_SCOPE','Original registrations must match plan originals exactly, without overlap');
      const key=`original-${i}`;specs[key]={relative:rel,maxBytes:p.bytes,expected:{bytes:p.bytes,sha256:p.sha256}};registered.set(file,{scope:s,key});
    }
    s.io=await createAppleResumeIO({root:s.root,files:specs,timeoutMs:limits.timeoutMs});
    s.stat=await fs.lstat(s.root,{bigint:true});
  }
  need(registered.size===originals.length,'INVALID_SCOPE','Every original requires one explicit trusted scope registration');
  const rootIO=await createAppleResumeIO({root:jobsRoot,files:{unused:{relative:'never-read'}},directories:{probe:`staging-probe-${randomUUID()}`,destination:plan.id},timeoutMs:limits.timeoutMs});
  const rootStat=await fs.lstat(jobsRoot,{bigint:true}),uid=BigInt(process.getuid());
  need(rootStat.isDirectory()&&rootStat.uid===uid&&(rootStat.mode&0o022n)===0n,'UNSAFE_DESTINATION','Jobs root must be owned by this user and not group/other writable');
  lease('configured');
  let used=false;
  return Object.freeze({async stage(opts={}){
    options(opts,['signal']);need(opts.signal===undefined||opts.signal instanceof AbortSignal,'INVALID_OPTIONS','Expected only an AbortSignal');
    issued(plan);need(!used&&!attempted.has(plan),'STAGING_ALREADY_ATTEMPTED','Staging is one attempt per plan');used=true;attempted.add(plan);
    const start=performance.now(),ownedDirs=[],ownedFiles=[];let reserved=false,cleanup=false,cleanupStart,problem;
    const controller=new AbortController(),cancel=()=>controller.abort();let timedOut=false;
    opts.signal?.addEventListener('abort',cancel,{once:true});if(opts.signal?.aborted)cancel();
    const timer=setTimeout(()=>{timedOut=true;controller.abort();},limits.timeoutMs);
    const live=()=>{
      need(performance.now()-(cleanup?cleanupStart:start)<(cleanup?limits.cleanupTimeoutMs:limits.timeoutMs),'TIME_LIMIT',cleanup?'Cleanup deadline exceeded':'Staging deadline exceeded');
      need(cleanup||!controller.signal.aborted,timedOut?'TIME_LIMIT':'ABORTED',timedOut?'Staging deadline exceeded':'Staging cancelled');
    };
    const check=phase=>{live();return lease(phase);};
    const event=async(phase,details={})=>{check(phase);if(hooks)await hooks(Object.freeze({phase,...details}));check(phase);};
    const ioOpts=()=>cleanup?{}:{signal:controller.signal};
    async function rootStable(){live();await rootIO.checkAbsent('probe',ioOpts());const s=await fs.lstat(jobsRoot,{bigint:true});need(id(s)===id(rootStat),'ROOT_CHANGED','Approved jobs root changed');}
    // Hold and compare every directory component across actual source reads and
    // destination writes. Ancestor timestamps can change for unrelated siblings.
    async function guard(directory){
      const rows=[];let name='';
      try{
        for(const component of ['/',...directory.slice(1).split('/')]){
          live();name=component==='/'?'/':path.posix.join(name,component);
          const before=await fs.lstat(name,{bigint:true});need(before.isDirectory()&&!before.isSymbolicLink(),'UNSAFE_PATH','Every path component must be a real directory');stamp(before);
          const row={path:name,before,handle:await fs.open(name,C.O_RDONLY|C.O_DIRECTORY|C.O_NOFOLLOW|C.O_NONBLOCK)};rows.push(row);
          need(id(await row.handle.stat({bigint:true}))===id(before),'UNSTABLE_PATH','Directory changed while opening');
        }
        await validateGuard(rows);return rows;
      }catch(e){await closeRows(rows);throw e;}
    }
    async function validateGuard(rows){
      for(const row of rows){
        live();const s=await fs.lstat(row.path,{bigint:true}),fd=await row.handle.stat({bigint:true});
        need(s.isDirectory()&&!s.isSymbolicLink()&&id(s)===id(row.before)&&id(fd)===id(row.before),'UNSTABLE_PATH','Held directory path or identity changed');
        const anchor=scopes.find(scope=>scope.root===row.path),owned=ownedDirs.find(d=>d.path===row.path);
        if(anchor)need(id(s)===id(anchor.stat),'ROOT_CHANGED','Registered original scope was replaced');
        if(owned)need(owned.stat&&id(s)===id(owned.stat),'UNSTABLE_PATH','Owned parent directory was replaced');
      }
      need(await fs.realpath(rows.at(-1).path)===rows.at(-1).path,'UNSAFE_PATH','Noncanonical path');
    }
    async function ownedStable(){
      await rootStable();for(const row of ownedDirs){live();need(row.stat,'CLEANUP_REQUIRED','Created directory identity was not established');const p=await fs.lstat(row.path,{bigint:true});need(p.isDirectory()&&!p.isSymbolicLink()&&id(p)===id(row.stat),'UNSTABLE_PATH','Owned directory replaced or permissions changed');if(row.handle)need(id(await row.handle.stat({bigint:true}))===id(row.stat),'UNSTABLE_PATH','Owned directory descriptor changed');}
    }
    async function mkdirOwned(file){
      check('beforeMkdir');await ownedStable();const parents=await guard(path.posix.dirname(file));let row;
      try{
        check('reserveDirectory');
        await fs.mkdir(file,{mode:0o700});if(file===plan.directory)reserved=true;
        // Record success before any later failure. If stat/open cannot prove
        // identity, cleanup retains the directory instead of guessing ownership.
        row={path:file,stat:null,handle:null};ownedDirs.push(row);
        row.stat=await fs.lstat(file,{bigint:true});
        need(row.stat.isDirectory()&&!row.stat.isSymbolicLink()&&row.stat.uid===uid&&(row.stat.mode&0o7777n)===0o700n,'UNSAFE_DESTINATION','Exclusive directory must have mode 0700 and server ownership');
        row.handle=await fs.open(file,C.O_RDONLY|C.O_DIRECTORY|C.O_NOFOLLOW|C.O_NONBLOCK);
        await validateGuard(parents);await ownedStable();await event('directoryCreated',{path:file});
      }finally{await closeRows(parents);}
    }
    async function sourceCheck(handle,file,p){
      live();const a=await handle.stat({bigint:true}),b=await fs.lstat(file,{bigint:true});need(proofMatches(a,p)&&proofMatches(b,p)&&!b.isSymbolicLink(),'SOURCE_CHANGED','Original descriptor/path no longer matches its exact proof');
    }
    async function destCheck(row){
      live();const p=await fs.lstat(row.path,{bigint:true});need(row.stat&&p.isFile()&&!p.isSymbolicLink()&&p.nlink===1n&&stamp(p)===stamp(row.stat),'DESTINATION_CHANGED','Created file changed or was replaced');
      if(row.handle)need(stamp(await row.handle.stat({bigint:true}))===stamp(row.stat),'DESTINATION_CHANGED','Created descriptor changed');
    }
    async function copy(c){
      await event('beforeCopy',{source:c.source.path,destination:c.destination});await ownedStable();
      const sg=await guard(path.posix.dirname(c.source.path));let dg=[],src,row;
      try{
        dg=await guard(path.posix.dirname(c.destination));
        const before=await fs.lstat(c.source.path,{bigint:true});need(proofMatches(before,c.source),'SOURCE_CHANGED','Source changed before copy');
        src=await fs.open(c.source.path,C.O_RDONLY|C.O_NOFOLLOW|C.O_NONBLOCK);await sourceCheck(src,c.source.path,c.source);await validateGuard(sg);
        await event('beforeDestinationOpen',{source:c.source.path,destination:c.destination});await ownedStable();await validateGuard(dg);
        check('createCopy');
        const handle=await fs.open(c.destination,C.O_WRONLY|C.O_CREAT|C.O_EXCL|C.O_NOFOLLOW|C.O_NONBLOCK,0o600);
        row={path:c.destination,handle,stat:null,bytes:0,sha256:hash().digest('hex'),uncertain:false};ownedFiles.push(row);
        row.stat=await handle.stat({bigint:true});need(row.stat.isFile()&&row.stat.nlink===1n&&row.stat.uid===uid&&(row.stat.mode&0o7777n)===0o600n&&row.stat.size===0n,'UNSAFE_DESTINATION','Copy must start as a private exclusive empty regular file');
        await destCheck(row);await event('destinationOpened',{path:row.path});
        const buffer=Buffer.alloc(Math.min(limits.chunkBytes,c.source.bytes)),digest=hash();
        while(row.bytes<c.source.bytes){
          await event('beforeRead',{source:c.source.path,destination:row.path,position:row.bytes});await sourceCheck(src,c.source.path,c.source);
          const {bytesRead}=await src.read(buffer,0,Math.min(buffer.length,c.source.bytes-row.bytes),row.bytes);
          need(bytesRead>0,'SOURCE_CHANGED','Source truncated while copying');await sourceCheck(src,c.source.path,c.source);
          await event('afterRead',{source:c.source.path,destination:row.path,position:row.bytes,bytesRead});
          let offset=0;while(offset<bytesRead){
            check('beforeWrite');await ownedStable();await validateGuard(dg);await destCheck(row);
            check('writeChunk');
            row.uncertain=true;const {bytesWritten}=await handle.write(buffer,offset,bytesRead-offset,row.bytes);
            need(positive(bytesWritten,bytesRead-offset),'COPY_FAILED','Destination write made no progress');
            digest.update(buffer.subarray(offset,offset+bytesWritten));row.bytes+=bytesWritten;offset+=bytesWritten;
            const s=await handle.stat({bigint:true});need(s.isFile()&&sameInode(s,row.stat)&&s.nlink===1n&&s.size===BigInt(row.bytes)&&s.uid===uid&&(s.mode&0o7777n)===0o600n,'DESTINATION_CHANGED','Destination changed while writing');
            row.stat=s;row.sha256=digest.copy().digest('hex');row.uncertain=false;await destCheck(row);
            await event('afterWrite',{source:c.source.path,destination:row.path,bytesWritten,position:row.bytes});
          }
        }
        need((await src.read(buffer,0,1,row.bytes)).bytesRead===0,'SOURCE_CHANGED','Source grew beyond declared extent');
        await sourceCheck(src,c.source.path,c.source);await validateGuard(sg);need(row.sha256===c.source.sha256,'SOURCE_CHANGED','Copied source hash differs from original');
        await handle.sync();await destCheck(row);await validateGuard(dg);await event('copyComplete',{path:row.path});
      }finally{
        let error;for(const handle of [src,row?.handle])if(handle)try{await handle.close();if(handle===row?.handle)row.handle=null;}catch(e){if(row)row.uncertain=true;error??=e;}
        try{await closeRows(dg);}catch(e){error??=e;}try{await closeRows(sg);}catch(e){error??=e;}if(error)throw error;
      }
    }
    async function revalidateOriginals(){const proofs=[];for(const p of originals){check('revalidateOriginal');const {scope,key}=registered.get(p.path);proofs.push(await scope.io.revalidate(key,p,ioOpts()));}return proofs;}
    async function ownedTree(){
      await ownedStable();for(const row of ownedDirs){
        live();need(row.stat,'CLEANUP_REQUIRED','No verified identity for created directory');
        const expected=new Set([...ownedDirs,...ownedFiles].filter(r=>path.posix.dirname(r.path)===row.path).map(r=>path.posix.basename(r.path)));
        const directory=await fs.opendir(row.path,{bufferSize:16});let count=0;
        try{for(;;){live();const e=await directory.read();if(!e)break;need(++count<=limits.copies+32&&expected.delete(e.name),'UNOWNED_CONTENT','Unexpected content in private staging tree');}}finally{await directory.close();}
        need(expected.size===0,'DESTINATION_CHANGED','An owned staging entry disappeared');
      }
    }
    async function verifyOwnedFile(row){
      check('cleanupFile');need(!row.uncertain&&row.stat,'CLEANUP_REQUIRED','A failed write has no reliable final ownership/content snapshot');await destCheck(row);
      const g=await guard(path.posix.dirname(row.path));let h;
      try{
        h=await fs.open(row.path,C.O_RDONLY|C.O_NOFOLLOW|C.O_NONBLOCK);need(stamp(await h.stat({bigint:true}))===stamp(row.stat),'DESTINATION_CHANGED','Cleanup file changed at open');
        const b=Buffer.alloc(Math.min(limits.chunkBytes,Math.max(row.bytes,1))),d=hash();let n=0;
        while(n<row.bytes){check('cleanupRead');const r=await h.read(b,0,Math.min(b.length,row.bytes-n),n);need(r.bytesRead>0,'DESTINATION_CHANGED','Cleanup file truncated');n+=r.bytesRead;d.update(b.subarray(0,r.bytesRead));}
        need((await h.read(b,0,1,n)).bytesRead===0&&d.digest('hex')===row.sha256&&stamp(await h.stat({bigint:true}))===stamp(row.stat),'DESTINATION_CHANGED','Cleanup content no longer belongs to this operation');
        await destCheck(row);await validateGuard(g);
      }finally{try{await h?.close();}finally{await closeRows(g);}}
    }
    async function removeOwned(){
      clearTimeout(timer);cleanup=true;cleanupStart=performance.now();check('cleanup');await ownedTree();
      for(const row of ownedFiles)await verifyOwnedFile(row);
      for(const row of [...ownedFiles].reverse()){
        await ownedStable();const parents=await guard(path.posix.dirname(row.path));
        try{await destCheck(row);check('cleanupUnlink');await fs.unlink(row.path);await validateGuard(parents);}finally{await closeRows(parents);}
      }
      for(const row of [...ownedDirs].reverse()){
        await rootStable();const parents=await guard(path.posix.dirname(row.path));
        try{const s=await fs.lstat(row.path,{bigint:true});need(s.isDirectory()&&!s.isSymbolicLink()&&id(s)===id(row.stat),'DESTINATION_CHANGED','Cleanup directory was replaced');check('cleanupRmdir');await fs.rmdir(row.path);await validateGuard(parents);}finally{await closeRows(parents);}
      }
    }
    try{
      check('start');await event('beforePreflight');await rootStable();await rootIO.checkAbsent('destination',ioOpts());await revalidateOriginals();
      await event('beforeReservation');await mkdirOwned(plan.directory);for(const d of expectedDirs)await mkdirOwned(`${plan.directory}/${d}`);
      for(const c of copies)await copy(c);
      await event('beforeFinalValidation');await ownedTree();
      const stageIO=await createAppleResumeIO({root:plan.directory,files:Object.fromEntries(copies.map((c,i)=>[`copy-${i}`,{relative:c.relative,maxBytes:c.source.bytes,expected:{bytes:c.source.bytes,sha256:c.source.sha256}}])),directories:{tree:'',output:'output'},directoryEntries:limits.copies+32,directoryDepth:8,timeoutMs:limits.timeoutMs});
      const files=[];for(const [i,c]of copies.entries()){
        check('validateCopy');const p=await stageIO.hashFile(`copy-${i}`,ioOpts()),row=ownedFiles[i];
        need(proofMatches(row.stat,p)&&p.bytes===c.source.bytes&&p.sha256===c.source.sha256,'DESTINATION_CHANGED','Final copied file differs from created inode/content');files.push(p);
      }
      const freshOriginals=await revalidateOriginals();
      await event('afterOriginalRevalidation');
      const listing=await stageIO.listDirectory('tree',ioOpts());
      need(equal([...listing.files].sort(),copies.map(c=>c.relative).sort())&&equal([...listing.directories].sort(),[...expectedDirs].sort()),'UNEXPECTED_TREE','Staged tree contains missing/extra files or directories');
      const output=await stageIO.checkAbsent('output',ioOpts());await ownedStable();
      // Compare final path stamps for every file after the full hash passes;
      // later-file reads cannot hide a replacement of an earlier staged file.
      for(const row of ownedFiles)await destCheck(row);
      for(const p of freshOriginals){
        check('finalOriginalIdentity');const parents=await guard(path.posix.dirname(p.path));
        try{const now=await fs.lstat(p.path,{bigint:true});need(proofMatches(now,p),'SOURCE_CHANGED','Original changed after final hashing');await validateGuard(parents);}finally{await closeRows(parents);}
      }
      await closeRows(ownedDirs);
      const launchLockHeld=check('commit'); // No await/callback after this assertion.
      return validateAppleResumeStaging(plan,{directory:plan.directory,canonicalDirectory:listing.canonicalPath,exclusivelyReserved:reserved,mode:listing.mode,outputAbsent:output.absent,launchLockHeld,entries:listing.files,originals:freshOriginals,files});
    }catch(e){
      problem=timedOut&&e?.code==='ABORTED'?new AppleResumeStagingError('TIME_LIMIT','Staging deadline exceeded',{cause:e}):e;
      if(reserved)try{await removeOwned();}catch(cause){
        const ownershipReceipts=[...ownedDirs.map(r=>({path:r.path,kind:'directory',device:r.stat&&String(r.stat.dev),inode:r.stat&&String(r.stat.ino),mode:r.stat&&Number(r.stat.mode&0o7777n)})),...ownedFiles.map(r=>({path:r.path,kind:'file',device:r.stat&&String(r.stat.dev),inode:r.stat&&String(r.stat.ino),stamp:r.stat&&stamp(r.stat),bytes:r.bytes,sha256:r.sha256,uncertain:r.uncertain}))];
        problem=new AppleResumeStagingError('CLEANUP_REQUIRED','Staging is quarantined; parent must recover the owned directory without following replacements',{cause:problem,cleanupCause:cause,cleanupRequired:true,directory:plan.directory,ownershipReceipts});
      }
      try{await closeRows(ownedDirs);}catch(cause){problem=new AppleResumeStagingError('CLEANUP_REQUIRED','Staging descriptor cleanup requires parent recovery',{cause:problem,cleanupCause:cause,cleanupRequired:true,directory:plan.directory});}
      throw problem;
    }finally{clearTimeout(timer);opts.signal?.removeEventListener('abort',cancel);}
  }});
}
