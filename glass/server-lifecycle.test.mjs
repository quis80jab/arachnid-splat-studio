import test from 'node:test';
import assert from 'node:assert/strict';
import {EventEmitter} from 'node:events';
import {spawn} from 'node:child_process';
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {createServerLifecycle} from './server-lifecycle.mjs';

const deferred=()=>{let resolve,reject;const promise=new Promise((yes,no)=>{resolve=yes;reject=no});return {promise,resolve,reject}};
function harness(options={}) {
  const depth=deferred(),controller=new AbortController(),exits=[],logs=[];
  const server={close:callback=>callback(),closeIdleConnections:()=>{}};
  const lifecycle=createServerLifecycle({server,depthControllers:new Map([['depth',controller]]),depthTasks:new Map([['depth',depth.promise]]),exit:code=>exits.push(code),log:line=>logs.push(line),...options});
  return {lifecycle,depth,controller,exits,logs};
}
test('SIGTERM aborts depth and waits for cleanup, imports and collector tasks without cancelling them',async()=>{
  const h=harness(),signals=new EventEmitter(),uninstall=h.lifecycle.install(signals);
  const importTask=deferred(),collector=deferred(),importController=new AbortController(),collectorController=new AbortController();
  h.lifecycle.track(importTask.promise);h.lifecycle.track(collector.promise);
  signals.emit('SIGTERM');assert.equal(h.lifecycle.stopping,true);assert.equal(h.controller.signal.aborted,true);
  assert.match(h.controller.signal.reason.message,/SIGTERM/);assert.deepEqual(h.exits,[]);
  h.depth.resolve();await delay(5);assert.deepEqual(h.exits,[]);
  importTask.resolve();await delay(5);assert.deepEqual(h.exits,[]);
  collector.resolve();await h.lifecycle.shutdown();assert.deepEqual(h.exits,[0]);
  assert.equal(importController.signal.aborted,false);assert.equal(collectorController.signal.aborted,false);
  assert.ok(h.logs.some(line=>/imports\/collectors/.test(line)));
  uninstall();assert.equal(signals.listenerCount('SIGTERM'),0);assert.equal(signals.listenerCount('SIGINT'),0);
});
test('repeated shutdown signals share a single bounded cleanup and exit',async()=>{
  const h=harness();let aborts=0;h.controller.signal.addEventListener('abort',()=>aborts++);
  const first=h.lifecycle.shutdown('SIGINT'),second=h.lifecycle.shutdown('SIGTERM');assert.equal(first,second);
  h.depth.resolve();await first;assert.equal(aborts,1);assert.deepEqual(h.exits,[0]);
});
test('hung depth cleanup has a deadline and an unsuccessful exit status',async()=>{
  const h=harness({timeoutMs:25}),start=performance.now();await h.lifecycle.shutdown();
  assert.equal(h.controller.signal.aborted,true);assert.deepEqual(h.exits,[1]);assert.ok(performance.now()-start<1000);
  assert.ok(h.logs.some(line=>/deadline/.test(line)));
});
test('HTTP import already in flight drains its response after depth abort',async t=>{
  const h=harness(),entered=deferred(),finishImport=deferred();let lifecycle;
  const server=http.createServer((req,res)=>{lifecycle.track((async()=>{entered.resolve();await finishImport.promise;res.end('import saved')})())});
  t.after(()=>server.close());await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
  const exits=[];lifecycle=createServerLifecycle({server,depthControllers:new Map([['d',h.controller]]),depthTasks:new Map([['d',h.depth.promise]]),exit:code=>exits.push(code),log:()=>{}});
  const response=fetch(`http://127.0.0.1:${server.address().port}/import`,{headers:{Connection:'close'}}).then(r=>r.text());
  await entered.promise;const closing=lifecycle.shutdown();h.depth.resolve();await delay(5);assert.deepEqual(exits,[]);
  finishImport.resolve();assert.equal(await response,'import saved');await closing;assert.deepEqual(exits,[0]);
});

const alive=pid=>{try{process.kill(pid,0);return true}catch{return false}};
async function until(check,timeout=5000) {
  const deadline=Date.now()+timeout;
  while(Date.now()<deadline){if(check())return;await delay(20)}
  assert.ok(check(),'condition not reached before deadline');
}
async function deadline(promise,ms,message) {
  let timer;
  try{return await Promise.race([promise,new Promise((_,reject)=>{timer=setTimeout(()=>reject(Error(message())),ms)})])}
  finally{clearTimeout(timer)}
}
async function realShutdown(t,{orphanClosesPipes=false}={}) {
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'studio-lifecycle-')),pidFile=path.join(root,'pids.json');
  let pids=null;
  // The fake depth tool has an obstinate grandchild. Only the child we created
  // is ever signalled; no app server, real model or capture is used here.
  const grandchild=`process.on('SIGTERM',()=>{});process.send({ready:true});setInterval(()=>{},1000)`;
  const parent=`const {spawn}=require('node:child_process');const fs=require('node:fs');
    ${orphanClosesPipes?'':"process.on('SIGTERM',()=>{});"}
    const child=spawn(process.execPath,['-e',${JSON.stringify(grandchild)}],{stdio:['ignore',${orphanClosesPipes?"'ignore','ignore'":"'inherit','inherit'"},'ipc']});
    child.on('message',()=>{fs.writeFileSync(${JSON.stringify(pidFile)},JSON.stringify({parent:process.pid,grandchild:child.pid}));console.log(JSON.stringify({stage:'ready'}))});setInterval(()=>{},1000);`;
  const lifecycleUrl=new URL('./server-lifecycle.mjs',import.meta.url).href,depthUrl=new URL('./depth-pipeline.mjs',import.meta.url).href;
  const script=`import http from 'node:http';
    import {createServerLifecycle} from ${JSON.stringify(lifecycleUrl)};
    import {runDepthCommand} from ${JSON.stringify(depthUrl)};
    const controller=new AbortController(),depthTasks=new Map();
    const server=http.createServer((req,res)=>res.end('test'));
    await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
    const lifecycle=createServerLifecycle({server,depthControllers:new Map([['depth',controller]]),depthTasks,timeoutMs:5000});lifecycle.install();
    const task=runDepthCommand(process.execPath,['-e',${JSON.stringify(parent)}],{signal:controller.signal,onProgress:()=>process.send({ready:true})});
    depthTasks.set('depth',task);task.catch(()=>{});`;
  const child=spawn(process.execPath,['--input-type=module','-e',script],{stdio:['ignore','pipe','pipe','ipc']});
  let stderr='';child.stderr.on('data',b=>stderr+=b);child.stdout.resume();
  const exited=new Promise(resolve=>child.once('exit',(code,signal)=>resolve({code,signal})));
  t.after(async()=>{
    if(!pids&&fs.existsSync(pidFile))pids=JSON.parse(fs.readFileSync(pidFile));
    if(pids){try{process.kill(-pids.parent,'SIGKILL')}catch{}}
    if(child.exitCode===null&&child.signalCode===null)child.kill('SIGKILL');
    await exited;fs.rmSync(root,{recursive:true,force:true});
  });
  await deadline(Promise.race([new Promise(resolve=>child.once('message',resolve)),exited.then(r=>{throw Error('Harness exited early: '+JSON.stringify(r)+' '+stderr)})]),7000,()=>'Harness ready timeout: '+stderr);
  pids=JSON.parse(fs.readFileSync(pidFile));assert.ok(alive(pids.parent));assert.ok(alive(pids.grandchild));
  const started=performance.now();child.kill('SIGTERM');
  const result=await deadline(exited,7000,()=>'Harness shutdown timeout: '+stderr);
  assert.deepEqual(result,{code:0,signal:null},stderr);
  await until(()=>!alive(pids.parent)&&!alive(pids.grandchild),2000);
  assert.ok(performance.now()-started<6500);
}
test('actual SIGTERM waits for stubborn depth process-group termination',{skip:process.platform==='win32',timeout:15000},async t=>{
  await realShutdown(t);
});
test('depth grandchild cannot escape cleanup by closing inherited output pipes',{skip:process.platform==='win32',timeout:15000},async t=>{
  await realShutdown(t,{orphanClosesPipes:true});
});
