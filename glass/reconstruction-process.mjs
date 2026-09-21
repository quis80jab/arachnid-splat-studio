import {spawn} from 'node:child_process';
import {setTimeout as delay} from 'node:timers/promises';

// Python owns the remote process tree. Give its TERM handler time to prove
// remote closure; a forced local kill never means the remote job was cancelled.
export function runWorkerProcess(executable,args,{signal,onEvent=()=>{},onLine=()=>{},onSpawn=()=>{},timeoutMs=1_320_000,graceMs=45_000,spawnImpl=spawn}={}){
  return new Promise((resolve,reject)=>{
    signal?.throwIfAborted();
    const child=spawnImpl(executable,args,{stdio:['ignore','pipe','pipe'],detached:process.platform!=='win32'});
    let pending='',tail='',out='',timer,killTimer,closed=false,aborting=false,forced=false,callbackError=null;
    const callback=(fn,arg)=>{try{fn(arg)}catch(error){callbackError ||= error;stop()}};
    const append=line=>{if(line.length>32768)line=line.slice(-32768);tail=(tail+line+'\n').slice(-65536);callback(onLine,line);let p;try{p=JSON.parse(line)}catch{}if(p&&typeof p==='object')callback(onEvent,p)};
    const stop=()=>{
      if(closed||aborting)return;aborting=true;
      try{child.kill('SIGTERM')}catch{}
      killTimer=setTimeout(()=>{forced=true;try{if(process.platform!=='win32')process.kill(-child.pid,'SIGKILL');else child.kill('SIGKILL')}catch{}},graceMs);
    };
    signal?.addEventListener('abort',stop,{once:true});
    timer=setTimeout(stop,timeoutMs);
    child.stdout.on('data',chunk=>{const s=chunk.toString();out=(out+s).slice(-131072);pending+=s;let at;while((at=pending.indexOf('\n'))>=0){append(pending.slice(0,at));pending=pending.slice(at+1)}if(pending.length>65536){append(pending.slice(0,32768));pending=pending.slice(32768)}});
    child.stderr.on('data',chunk=>append(chunk.toString()));
    const cleanup=()=>{closed=true;clearTimeout(timer);clearTimeout(killTimer);signal?.removeEventListener('abort',stop)};
    child.on('error',error=>{cleanup();reject(error)});
    child.on('close',async(code,exitSignal)=>{
      cleanup();if(pending)append(pending);
      // An exited Python leader does not prove that its SSH/SCP children exited.
      // They can close inherited pipes and keep running in the same owned group.
      const groupAlive=()=>{if(process.platform==='win32'||!child.pid)return false;try{process.kill(-child.pid,0);return true}catch(error){return error.code!=='ESRCH'}};
      if(groupAlive()){
        forced=true;try{process.kill(-child.pid,'SIGKILL')}catch{}
        const deadline=Date.now()+2000;while(groupAlive()&&Date.now()<deadline)await delay(25);
      }
      if(callbackError){reject(callbackError);return}
      resolve({code,signal:exitSignal,stdout:out,tail,aborting,forced,localCleanupConfirmed:!groupAlive()});
    });
    callback(onSpawn,child.pid);
    if(signal?.aborted)stop();
  });
}
