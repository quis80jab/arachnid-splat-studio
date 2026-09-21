/** Read-only POSIX IO for trusted server-selected resume inputs. Constructor
 * roots/allowlists and expected identities MUST NOT come from HTTP requests.
 * These are stable observations, not authorization or historical provenance.
 * See APPLE-RESUME-IO-HANDOFF.md for the path-race/locking boundary. */
import fs from 'node:fs/promises';
import {constants} from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {performance} from 'node:perf_hooks';
import {APPLE_RESUME_LIMITS, appleResumeInventoryIdentity, inspectAppleCheckpointMetadata,
  parseResumeJSON} from './apple-training-resume.mjs';

export const APPLE_RESUME_IO_LIMITS = Object.freeze({fileBytes:APPLE_RESUME_LIMITS.checkpointBytes,
  jsonBytes:APPLE_RESUME_LIMITS.jsonBytes, metadataBytes:APPLE_RESUME_LIMITS.metadataBytes,
  inventoryBytes:8*1024**3, files:1024, directoryEntries:2048, depth:32,
  chunkBytes:256*1024, maximumChunkBytes:1024*1024, timeoutMs:30000});
const L=APPLE_RESUME_IO_LIMITS;
const isObject=x=>x!==null&&typeof x==='object'&&!Array.isArray(x);
const hashOK=x=>typeof x==='string'&&/^[a-f0-9]{64}$/.test(x);
const integer=(x,max)=>Number.isSafeInteger(x)&&x>0&&x<=max;
const keyOK=x=>typeof x==='string'&&/^[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}$/.test(x);
const sha=b=>createHash('sha256').update(b).digest('hex');
export class AppleResumeIOError extends Error {
  constructor(code,message,cause) { super(message,cause?{cause}:undefined); this.name='AppleResumeIOError'; this.code=code; this.statusCode=422; }
}
const fail=(code,message)=>{throw new AppleResumeIOError(code,message);};
const need=(ok,code,message)=>{if(!ok)fail(code,message);};
function options(o,names) { need(isObject(o)&&Object.keys(o).every(k=>names.includes(k)),'INVALID_OPTIONS','Unknown or invalid trusted IO options'); }
function relative(s,allowRoot=false) {
  return typeof s==='string' && (allowRoot&&s==='' || s.length>0&&s.length<=4096&&!path.posix.isAbsolute(s)&&!/[\\\x00-\x1f\x7f]/.test(s)&&s.split('/').every(c=>c&&c!=='.'&&c!=='..'&&Buffer.byteLength(c)<=255));
}
function absolute(s) {
  return typeof s==='string'&&s!=='/'&&s.startsWith('/')&&relative(s.slice(1))&&path.posix.normalize(s)===s;
}
function identity(s) { return [s.dev,s.ino,s.mode,s.uid,s.gid].map(String).join(':'); }
function stamp(s) {
  need(['mtimeNs','ctimeNs','size','dev','ino','mode','uid','gid','nlink'].every(k=>typeof s[k]==='bigint'),'UNSUPPORTED_FILESYSTEM','Nanosecond bigint stat identities are required');
  return 'posix-stat-v1:'+ [s.dev,s.ino,s.mode,s.uid,s.gid,s.nlink,s.size,s.mtimeNs,s.ctimeNs].map(String).join(':');
}
function same(a,b) { return stamp(a)===stamp(b); }
function regular(s,maximum) {
  need(s.isFile()&&!s.isSymbolicLink()&&s.nlink===1n,'UNSAFE_FILE','Expected a regular file with exactly one hard link');
  need(s.size>0n&&s.size<=BigInt(maximum),'SIZE_LIMIT','File is empty or exceeds the allowed byte limit');
  stamp(s);
}
function fileProof(file,s,digest) {
  return Object.freeze({path:file,canonicalPath:file,kind:'file',links:1,stable:true,
    device:String(s.dev),inode:String(s.ino),stamp:stamp(s),bytes:Number(s.size),sha256:digest});
}
function translate(e) {
  if(e instanceof AppleResumeIOError || e?.name==='AppleResumeError') return e;
  const codes={ENOENT:'MISSING_FILE',ENOTDIR:'UNSAFE_PATH',ELOOP:'UNSAFE_PATH',EACCES:'ACCESS_DENIED',EPERM:'ACCESS_DENIED',ESTALE:'UNSTABLE_FILE'};
  return new AppleResumeIOError(codes[e?.code]??'IO_FAILURE',`Read-only filesystem operation failed (${typeof e?.code==='string'?e.code:'unknown error'})`,e);
}

/** Constructor configuration is an allowlist of trusted keys, not a route for
 * client paths. It pins the root/ancestor identities; it never canonicalizes a
 * symlink into acceptance. Hooks are test-only and cannot supply stat/read data. */
export async function createAppleResumeIO(configuration) {
  options(configuration,['root','files','directories','chunkBytes','inventoryBytes','directoryEntries','directoryDepth','timeoutMs','hooks']);
  const {root,files,directories={},chunkBytes=L.chunkBytes,inventoryBytes=L.inventoryBytes,directoryEntries=L.directoryEntries,directoryDepth=L.depth,timeoutMs=L.timeoutMs,hooks} = configuration;
  need(['darwin','linux'].includes(process.platform)&&['O_NOFOLLOW','O_DIRECTORY','O_NONBLOCK'].every(k=>Number.isInteger(constants[k])&&constants[k]!==0),'UNSUPPORTED_PLATFORM','This adapter requires POSIX no-follow directory/file opens');
  need(absolute(root),'UNSAFE_PATH','Trusted root must be an absolute normalized non-root path');
  need(isObject(files)&&Object.keys(files).length>0&&Object.keys(files).length<=L.files&&isObject(directories)&&Object.keys(directories).length<=64,'INVALID_ALLOWLIST','Expected bounded trusted file/directory allowlists');
  need(integer(chunkBytes,L.maximumChunkBytes)&&integer(inventoryBytes,L.inventoryBytes)&&integer(timeoutMs,300000)&&integer(directoryEntries,L.directoryEntries)&&integer(directoryDepth,L.depth),'INVALID_OPTIONS','Invalid read chunk, aggregate/directory or timeout limit');
  need(hooks===undefined||typeof hooks==='function','INVALID_OPTIONS','Hooks must be a trusted test function');
  const allowed=new Map(), dirKeys=new Map(), paths=new Set();
  for(const [key,spec] of Object.entries(files)) {
    need(keyOK(key),'INVALID_ALLOWLIST','Invalid file key'); options(spec,['relative','maxBytes','expected']);
    need(relative(spec.relative)&&!paths.has(spec.relative),'INVALID_ALLOWLIST','File paths must be unique contained relative names');
    const maxBytes=spec.maxBytes??L.fileBytes;
    need(integer(maxBytes,L.fileBytes),'INVALID_ALLOWLIST','Invalid file byte limit');
    let expected;
    if(spec.expected!==undefined) {
      options(spec.expected,['bytes','sha256']);
      need(integer(spec.expected.bytes,maxBytes)&&hashOK(spec.expected.sha256),'INVALID_ALLOWLIST','Expected identity requires bounded bytes and SHA-256');
      expected=Object.freeze({...spec.expected});
    }
    paths.add(spec.relative); allowed.set(key,Object.freeze({relative:spec.relative,file:`${root}/${spec.relative}`,maxBytes,expected}));
  }
  for(const [key,name] of Object.entries(directories)) {
    need(keyOK(key)&&relative(name,true),'INVALID_ALLOWLIST','Directory scopes must be explicit contained relative names');
    dirKeys.set(key,name===''?root:`${root}/${name}`);
  }
  const chainNames=directory=>{
    const result=['/']; let prefix='';
    for(const component of directory.slice(1).split('/').filter(Boolean)) { prefix+='/'+component; result.push(prefix); }
    need(result.length<=128,'SIZE_LIMIT','Too many absolute path components'); return result;
  };
  let anchor;
  function context(opts={}) {
    options(opts,['signal']);
    need(opts.signal===undefined||opts.signal instanceof AbortSignal,'INVALID_OPTIONS','Expected an AbortSignal');
    const start=performance.now();
    return {check(){need(!opts.signal?.aborted,'ABORTED','Read-only proof was cancelled');need(performance.now()-start<=timeoutMs,'TIME_LIMIT','Read-only proof exceeded its deadline');}};
  }
  async function hook(phase,ctx,details={}) { ctx.check(); if(hooks)await hooks(Object.freeze({phase,...details}));ctx.check(); }
  async function closeAll(rows) {
    let error;
    for(const row of [...rows].reverse())try{await row.handle.close();}catch(e){error??=e;}
    if(error)throw error;
  }
  function inScope(p) { return p===root||p.startsWith(root+'/'); }
  async function validateGuard(rows,ctx) {
    for(const row of rows) {
      ctx.check(); const onPath=await fs.lstat(row.path,{bigint:true}), onFD=await row.handle.stat({bigint:true});
      need(onPath.isDirectory()&&!onPath.isSymbolicLink()&&onFD.isDirectory(),'UNSAFE_PATH','A path component ceased to be a real directory');
      const compare=inScope(row.path)?stamp:identity;
      need(compare(onPath)===compare(row.before)&&compare(onFD)===compare(row.before),'UNSTABLE_PATH','Directory identity or contents changed during read');
      need(!anchor?.has(row.path)||anchor.get(row.path)===identity(onPath),'ROOT_CHANGED','Approved root or ancestor was replaced');
    }
    need(await fs.realpath(rows.at(-1).path)===rows.at(-1).path,'UNSAFE_PATH','Noncanonical directory path'); ctx.check();
  }
  async function openGuard(directory,ctx) {
    const rows=[];
    try {
      for(const name of chainNames(directory)) {
        ctx.check(); const before=await fs.lstat(name,{bigint:true});
        need(before.isDirectory()&&!before.isSymbolicLink(),'UNSAFE_PATH','Symlink or non-directory in approved path'); stamp(before);
        need(!anchor?.has(name)||anchor.get(name)===identity(before),'ROOT_CHANGED','Approved root or ancestor was replaced');
        const handle=await fs.open(name,constants.O_RDONLY|constants.O_DIRECTORY|constants.O_NOFOLLOW|constants.O_NONBLOCK);
        const row={path:name,before,handle}; rows.push(row);
        const onFD=await handle.stat({bigint:true});
        need(onFD.isDirectory()&&(inScope(name)?same(onFD,before):identity(onFD)===identity(before)),'UNSTABLE_PATH','Directory changed while opening');
      }
      await validateGuard(rows,ctx); return rows;
    } catch(e) { await closeAll(rows); throw e; }
  }
  async function withGuard(directory,ctx,fn) {
    const rows=await openGuard(directory,ctx);
    try { const result=await fn(rows); await validateGuard(rows,ctx); return result; }
    finally {await closeAll(rows);}
  }
  try {
    const ctx=context();
    await withGuard(root,ctx,async rows=>{anchor=new Map(rows.map(r=>[r.path,identity(r.before)]));});
  } catch(e) {throw translate(e);}

  function specFor(key) { need(typeof key==='string'&&allowed.has(key),'NOT_ALLOWLISTED','Only a server-registered file key may be read');return allowed.get(key); }
  async function withFile(key,ctx,maximum,fn) {
    const spec=specFor(key), maximumBytes=Math.min(spec.maxBytes,maximum);
    return withGuard(path.posix.dirname(spec.file),ctx,async guard=>{
      const before=await fs.lstat(spec.file,{bigint:true}); regular(before,maximumBytes);
      if(spec.expected) need(before.size===BigInt(spec.expected.bytes),'IDENTITY_MISMATCH','File size differs from the trusted expected identity');
      await hook('beforeOpen',ctx,{key,path:spec.file});
      // NONBLOCK prevents a replacement FIFO from hanging between lstat/open.
      const handle=await fs.open(spec.file,constants.O_RDONLY|constants.O_NOFOLLOW|constants.O_NONBLOCK);
      try {
        await hook('afterOpen',ctx,{key,path:spec.file});
        const opened=await handle.stat({bigint:true}); regular(opened,maximumBytes);
        need(same(before,opened),'UNSTABLE_FILE','File changed between path stat and open');
        await validateGuard(guard,ctx);
        const check=async()=>{
          ctx.check();const fd=await handle.stat({bigint:true}), p=await fs.lstat(spec.file,{bigint:true});
          regular(fd,maximumBytes);regular(p,maximumBytes);
          need(same(before,fd)&&same(before,p),'UNSTABLE_FILE','Descriptor/path content identity changed during read');
          need(await fs.realpath(spec.file)===spec.file,'UNSAFE_PATH','File no longer has its approved canonical path');ctx.check();
        };
        await check();
        const read=async(buffer,offset,length,position)=>{
          await hook('beforeRead',ctx,{key,path:spec.file,position,length});
          const {bytesRead}=await handle.read(buffer,offset,length,position);
          await hook('afterRead',ctx,{key,path:spec.file,position,bytesRead});
          const now=await handle.stat({bigint:true});regular(now,maximumBytes);
          need(same(before,now),'UNSTABLE_FILE','Open file changed during streaming');ctx.check(); return bytesRead;
        };
        const result=await fn({spec,before,read,check});
        await hook('beforeValidate',ctx,{key,path:spec.file});await check();await validateGuard(guard,ctx);
        return result;
      } finally {
        await handle.close();
        if(hooks)await hooks(Object.freeze({phase:'fileClosed',key,path:spec.file}));
      }
    });
  }
  async function perform(fn,opts) { try{return await fn(context(opts));}catch(e){throw translate(e);} }
  async function exact(read,size,position) {
    const data=Buffer.alloc(size); let offset=0;
    while(offset<size) { const n=await read(data,offset,Math.min(chunkBytes,size-offset),position+offset);need(n>0,'TRUNCATED_FILE','Unexpected EOF during bounded read');offset+=n; }
    return data;
  }
  async function eof(read,position) {need(await read(Buffer.alloc(1),0,1,position)===0,'UNSTABLE_FILE','File grew beyond its declared extent');}
  async function hashRemainder(read,start,end,hash) {
    const buffer=Buffer.alloc(Math.min(chunkBytes,Math.max(1,end-start)));
    for(let position=start;position<end;) {const n=await read(buffer,0,Math.min(buffer.length,end-position),position);need(n>0,'TRUNCATED_FILE','Unexpected EOF while hashing');hash.update(buffer.subarray(0,n));position+=n;}
    await eof(read,end); return hash.digest('hex');
  }
  function verified(spec,before,digest) {
    if(spec.expected)need(digest===spec.expected.sha256,'IDENTITY_MISMATCH','Whole-file SHA-256 differs from trusted expected identity');
    return fileProof(spec.file,before,digest);
  }
  async function hashOne(key,ctx) {
    return withFile(key,ctx,L.fileBytes,async({spec,before,read})=>verified(spec,before,await hashRemainder(read,0,Number(before.size),createHash('sha256'))));
  }
  async function checkpointOne(key,ctx,prefixOnly) {
    return withFile(key,ctx,L.fileBytes,async({spec,before,read})=>{
      need(before.size>=36n,'CORRUPT_CHECKPOINT','Checkpoint is shorter than its envelope');
      const header=await exact(read,32,0);
      need(header.subarray(0,8).equals(Buffer.from('LFVKCP01')),'FOREIGN_CHECKPOINT','Expected Apple LFVKCP01, not CUDA .resume');
      need([1,2].includes(header.readUInt32LE(8))&&header.readUInt32LE(12)===32,'UNSUPPORTED_CHECKPOINT','Unknown checkpoint version/header size');
      const meta=header.readBigUInt64LE(16), payload=header.readBigUInt64LE(24);
      need(meta>0n&&meta<=BigInt(L.metadataBytes)&&payload<=BigInt(L.fileBytes),'SIZE_LIMIT','Checkpoint declared lengths exceed inspection bounds');
      need(32n+meta+payload+4n===before.size,'CORRUPT_CHECKPOINT','Checkpoint lengths disagree with the actual file extent');
      const metadataBytes=await exact(read,Number(meta),32);
      const envelope=inspectAppleCheckpointMetadata({header,metadataBytes,fileBytes:Number(before.size)});
      if(prefixOnly) return Object.freeze({kind:'checkpoint-prefix-only',path:spec.file,device:String(before.dev),inode:String(before.ino),stamp:stamp(before),fileBytes:Number(before.size),bytesRead:32+Number(meta),header,metadataBytes,envelope,fullValidation:false,expectedHashChecked:false});
      const hash=createHash('sha256').update(header).update(metadataBytes);
      const file=verified(spec,before,await hashRemainder(read,32+Number(meta),Number(before.size),hash));
      return Object.freeze({file,header,metadataBytes,envelope,fullValidation:false});
    });
  }
  async function checkProof(key,p,ctx) {
    await withFile(key,ctx,L.fileBytes,async({spec,before})=>{
      need(p?.path===spec.file&&p.canonicalPath===spec.file&&p.kind==='file'&&p.links===1&&p.stable===true&&hashOK(p.sha256)&&p.device===String(before.dev)&&p.inode===String(before.ino)&&p.bytes===Number(before.size)&&p.stamp===stamp(before),'UNSTABLE_FILE','Previously read proof no longer matches the filesystem');
    });
  }
  return Object.freeze({root,
    hashFile(key,opts={}) {return perform(ctx=>hashOne(key,ctx),opts);},
    readJSON(key,opts={}) {return perform(ctx=>withFile(key,ctx,L.jsonBytes,async({spec,before,read})=>{
      const data=await exact(read,Number(before.size),0);await eof(read,data.length);
      const proof=verified(spec,before,sha(data)), value=parseResumeJSON(data,L.jsonBytes);
      need(isObject(value),'CORRUPT_JSON','Resume JSON artifacts must contain an object');
      return Object.freeze({...proof,data,value});
    }),opts);},
    readCheckpoint(key,opts={}) {return perform(ctx=>checkpointOne(key,ctx,false),opts);},
    readCheckpointPrefix(key,opts={}) {return perform(ctx=>checkpointOne(key,ctx,true),opts);},
    inventory(keys,opts={}) {return perform(ctx=>withGuard(root,ctx,async()=>{
      need(Array.isArray(keys)&&keys.length>0&&keys.length<=L.files&&new Set(keys).size===keys.length,'INVALID_INVENTORY','Expected unique bounded allowlisted keys');
      const selected=keys.map(key=>({key,spec:specFor(key)})); let total=0;const initial=[];
      // Preflight ALL extents before hashing any payload, including total cap.
      for(const {key} of selected) await withFile(key,ctx,L.fileBytes,async({before})=>{
        total+=Number(before.size);need(total<=inventoryBytes,'SIZE_LIMIT','Inventory exceeds aggregate byte limit');initial.push(stamp(before));
      });
      const proofs=[], seenInodes=new Set();
      for(let i=0;i<selected.length;i++) {
        const p=await hashOne(selected[i].key,ctx), id=`${p.device}:${p.inode}`;
        need(p.stamp===initial[i],'UNSTABLE_FILE','Inventory changed since preflight');
        need(!seenInodes.has(id),'INVALID_INVENTORY','Multiple inventory paths alias the same file inode');
        seenInodes.add(id);proofs.push(p);
      }
      await hook('beforeInventoryValidate',ctx);
      for(let i=0;i<proofs.length;i++)await checkProof(selected[i].key,proofs[i],ctx);
      return Object.freeze({root,files:Object.freeze(proofs),bytes:total,identity:appleResumeInventoryIdentity(root,proofs),completeTree:false});
    }),opts);},
    revalidate(key,proof,opts={}) {return perform(async ctx=>{
      const current=await hashOne(key,ctx);
      need(proof?.stamp===current.stamp&&proof.path===current.path&&proof.canonicalPath===current.canonicalPath&&proof.device===current.device&&proof.inode===current.inode&&proof.bytes===current.bytes&&proof.sha256===current.sha256&&proof.kind==='file'&&proof.links===1&&proof.stable===true,'UNSTABLE_FILE','Original file no longer matches its earlier complete proof');return current;
    },opts);},
    checkAbsent(key,opts={}) {return perform(async ctx=>{
      need(typeof key==='string'&&dirKeys.has(key),'NOT_ALLOWLISTED','Absence checks require an explicit server directory key');
      const file=dirKeys.get(key);need(file!==root,'UNSAFE_PATH','Cannot assert absence of the approved root');
      return withGuard(path.posix.dirname(file),ctx,async rows=>{
        await hook('beforeAbsenceCheck',ctx,{path:file});
        try {await fs.lstat(file,{bigint:true});fail('PATH_EXISTS','Expected path is already occupied (including dangling symlinks)');}
        catch(e) {if(e.code!=='ENOENT')throw e;}
        await hook('afterAbsenceCheck',ctx,{path:file});
        const p=rows.at(-1);
        return Object.freeze({path:file,absent:true,parent:p.path,parentStamp:stamp(p.before),reserved:false});
      });
    },opts);},
    listDirectory(key,opts={}) {return perform(async ctx=>{
      need(typeof key==='string'&&dirKeys.has(key),'NOT_ALLOWLISTED','Directory discovery requires an explicit server scope');
      const base=dirKeys.get(key), entries=[], snapshots=[];
      return withGuard(base,ctx,async rootRows=>{
        async function visit(directory,depth) {
          need(depth<=directoryDepth,'SIZE_LIMIT','Directory discovery depth exceeded');
          await withGuard(directory,ctx,async rows=>{
            const before=rows.at(-1).before; snapshots.push({path:directory,before});
            const dir=await fs.opendir(directory,{bufferSize:16});
            try {
              await hook('afterDirectoryOpen',ctx,{path:directory});await validateGuard(rows,ctx);
              for(;;) {
                ctx.check();const entry=await dir.read();if(!entry)break;
                need(relative(entry.name)&&!entry.name.includes('/'),'UNSAFE_PATH','Unsupported directory entry name');
                const p=`${directory}/${entry.name}`, stat=await fs.lstat(p,{bigint:true});
                need(!stat.isSymbolicLink()&&(stat.isFile()||stat.isDirectory()),'UNSAFE_PATH','Directory inventory contains a symlink or special file');
                if(stat.isFile())regular(stat,L.fileBytes);
                entries.push({relative:p.slice(base.length+1),kind:stat.isDirectory()?'directory':'file',bytes:stat.isFile()?Number(stat.size):undefined});
                need(entries.length<=directoryEntries,'SIZE_LIMIT','Directory entry limit exceeded');
                if(stat.isFile())snapshots.push({path:p,before:stat});
              }
            } finally {await dir.close();}
            await hook('afterDirectoryRead',ctx,{path:directory});await validateGuard(rows,ctx);
          });
          // Only recurse into names already observed, never inferred roots.
          const children=entries.filter(e=>e.kind==='directory'&&path.posix.dirname(`${base}/${e.relative}`)===directory);
          for(const e of children)await visit(`${base}/${e.relative}`,depth+1);
        }
        await visit(base,0);await hook('beforeDirectoryValidate',ctx,{path:base});
        for(const snap of snapshots) {ctx.check();const now=await fs.lstat(snap.path,{bigint:true});need(same(now,snap.before),'UNSTABLE_PATH','Directory inventory changed during discovery');}
        entries.sort((a,b)=>a.relative<b.relative?-1:a.relative>b.relative?1:0);
        const s=rootRows.at(-1).before;
        return Object.freeze({path:base,canonicalPath:base,device:String(s.dev),inode:String(s.ino),stamp:stamp(s),mode:Number(s.mode&0o7777n),entries:Object.freeze(entries.map(Object.freeze)),files:Object.freeze(entries.filter(e=>e.kind==='file').map(e=>e.relative)),directories:Object.freeze(entries.filter(e=>e.kind==='directory').map(e=>e.relative)),completeTree:true,hashed:false});
      });
    },opts);}
  });
}
