/** Cooperative POSIX launch ownership for this trusted Studio job root.
 * An exclusive file is not a GPU-wide mutex, OS flock, runtime attestation or
 * protection from unrelated writers. Stale reservations are never stolen. */
import fs from 'node:fs';
import path from 'node:path';
import {randomUUID} from 'node:crypto';

const C=fs.constants,LOCK='.apple-training-lease.json';
const same=(a,b)=>['dev','ino','mode','uid','gid'].every(k=>a[k]===b[k]);
const stamp=s=>['dev','ino','mode','uid','gid','nlink','size','mtimeNs','ctimeNs'].map(k=>String(s[k])).join(':');
const need=(ok,code,message)=>{if(!ok)throw Object.assign(Error(message),{name:'AppleTrainingLeaseError',code,statusCode:code==='APPLE_LEASE_BUSY'?409:422});};
function close(handles){for(const fd of handles.reverse())try{fs.closeSync(fd)}catch{}}

/** Server configuration only. No request may supply jobsRoot or a lease token.
 * isHeldFor is synchronous for createAppleResumeStager's assertion callback. */
export function acquireAppleTrainingLease(config){
  need(config&&typeof config==='object'&&!Array.isArray(config)&&Object.keys(config).every(k=>['jobsRoot','id','purpose'].includes(k)),
    'APPLE_LEASE_CONFIG','Invalid trusted launch lease options');
  const {jobsRoot,id,purpose='training'}=config;
  need(['darwin','linux'].includes(process.platform)&&typeof process.getuid==='function'&&C.O_NOFOLLOW&&C.O_DIRECTORY&&C.O_NONBLOCK,
    'APPLE_LEASE_PLATFORM','Launch leases require POSIX no-follow files and directories');
  need(typeof jobsRoot==='string'&&jobsRoot!=='/'&&path.isAbsolute(jobsRoot)&&path.normalize(jobsRoot)===jobsRoot&&
    !/[\\\x00-\x1f\x7f]/.test(jobsRoot)&&jobsRoot.length<=4096&&
    typeof id==='string'&&/^apple-[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/.test(id)&&['training','resume','restore'].includes(purpose),
    'APPLE_LEASE_CONFIG','Lease requires a canonical server job root, fresh job id and known purpose');
  const directories=[],handles=[];let fd,created=false,original,released=false,lost=false;
  const file=path.join(jobsRoot,LOCK);
  const payload=Buffer.from(JSON.stringify({schema:'apple-training-launch-lease-v1',id,purpose,pid:process.pid,nonce:randomUUID()}));
  function checkDirectories(){
    for(const d of directories){
      const p=fs.lstatSync(d.path,{bigint:true}),s=fs.fstatSync(d.fd,{bigint:true});
      need(p.isDirectory()&&!p.isSymbolicLink()&&same(p,d.stat)&&same(s,d.stat),'APPLE_LEASE_LOST','Launch lease directory changed');
    }
    need(fs.realpathSync(jobsRoot)===jobsRoot,'APPLE_LEASE_LOST','Launch lease root is no longer canonical');
  }
  function checkFile(){
    checkDirectories();
    const p=fs.lstatSync(file,{bigint:true}),s=fs.fstatSync(fd,{bigint:true});
    need(p.isFile()&&!p.isSymbolicLink()&&p.nlink===1n&&stamp(p)===stamp(original)&&stamp(s)===stamp(original),
      'APPLE_LEASE_LOST','Launch lease reservation changed');
    const bytes=Buffer.alloc(payload.length+1);let n=0;
    while(n<bytes.length){const got=fs.readSync(fd,bytes,n,bytes.length-n,n);if(!got)break;n+=got;}
    need(n===payload.length&&bytes.subarray(0,n).equals(payload),'APPLE_LEASE_LOST','Launch lease ownership bytes changed');
    need(stamp(fs.fstatSync(fd,{bigint:true}))===stamp(original)&&stamp(fs.lstatSync(file,{bigint:true}))===stamp(original),
      'APPLE_LEASE_LOST','Launch lease changed during ownership check');
  }
  try{
    const names=['/'];let current='';
    for(const component of jobsRoot.slice(1).split('/')){current+='/'+component;names.push(current);}
    need(names.length<=128,'APPLE_LEASE_CONFIG','Launch root has too many path components');
    for(const name of names){
      const before=fs.lstatSync(name,{bigint:true});
      need(before.isDirectory()&&!before.isSymbolicLink(),'APPLE_LEASE_CONFIG','Launch root components must be real directories');
      const handle=fs.openSync(name,C.O_RDONLY|C.O_DIRECTORY|C.O_NOFOLLOW|C.O_NONBLOCK);handles.push(handle);
      need(same(before,fs.fstatSync(handle,{bigint:true})),'APPLE_LEASE_LOST','Directory changed during lease acquisition');
      directories.push({path:name,fd:handle,stat:before});
    }
    const root=directories.at(-1).stat;
    need(root.uid===BigInt(process.getuid())&&(root.mode&0o022n)===0n,'APPLE_LEASE_CONFIG','Launch root must be server-owned and not group/other writable');
    checkDirectories();
    try{fd=fs.openSync(file,C.O_RDWR|C.O_CREAT|C.O_EXCL|C.O_NOFOLLOW|C.O_NONBLOCK,0o600)}
    catch(error){if(error.code==='EEXIST')need(false,'APPLE_LEASE_BUSY','Another Apple launch or an unresolved reservation owns this job root');throw error;}
    created=true;handles.push(fd);
    const initial=fs.fstatSync(fd,{bigint:true});
    need(initial.isFile()&&initial.nlink===1n&&initial.uid===BigInt(process.getuid())&&(initial.mode&0o7777n)===0o600n&&initial.size===0n,
      'APPLE_LEASE_INCOMPLETE','New launch reservation is not a private empty file');
    let position=0;
    while(position<payload.length){const n=fs.writeSync(fd,payload,position,payload.length-position,position);need(n>0,'APPLE_LEASE_INCOMPLETE','Could not write launch ownership');position+=n;}
    fs.fsyncSync(fd);original=fs.fstatSync(fd,{bigint:true});
    need(same(initial,original)&&original.nlink===1n&&original.size===BigInt(payload.length),'APPLE_LEASE_INCOMPLETE','Reservation changed while writing');
    checkFile();
  }catch(error){
    close(handles);
    // Failed exclusive creation may have left a partial reservation. It stays
    // blocked for explicit recovery; never delete a file whose identity is uncertain.
    if(created){error.cleanupRequired=true;error.reservation=file;}
    throw error;
  }
  const held=expected=>{
    if(released||lost||expected!==id)return false;
    try{checkFile();return true}catch{lost=true;return false;}
  };
  return Object.freeze({id,jobsRoot,purpose,scope:'cooperating-studio-processes',
    isHeldFor:held,
    assertHeld(){need(held(id),'APPLE_LEASE_LOST','The original Apple launch lease is no longer held');},
    release(){
      if(released)return false;
      try{
        need(!lost,'APPLE_LEASE_LOST','Lost launch reservation requires explicit recovery');checkFile();
        fs.unlinkSync(file);return true;
      }finally{released=true;close(handles);}
    }
  });
}
