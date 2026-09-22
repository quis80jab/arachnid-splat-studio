import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {ACTIVE_PREPARE_STATES,TERMINAL_PREPARE_STATES,colorTopics,poseTopics,posePickerOptions,parsePoseSourceKey,choosePrepareJob,prepareJobPresentation,prepareRefusal,buildPreparePayload,createReconstructionPrepareController,mountReconstructionPrepare} from './reconstruction-prepare-ui.js';
import {createReconstructionRunController,workerCapabilityPresentation,mountReconstructionWorkerIndicator,mountReconstructionRun} from './reconstruction-run-ui.js';

const captureId='capture / immutable-id';
const color='/camera/front/image_raw';
const audit={topics:[{topic:'/sensor/depth',role:'depth',count:900},{topic:'/thermal/image',role:'thermal',count:900},
  {topic:color,role:'color',count:966},{topic:'/empty/rgb',role:'color',count:0},{topic:'/rear/color',role:'color',count:320}],recoveries:[]};
const profile={id:'verified-profile',label:'LichtFeld v0.5.3',available:true};
const target={id:'actual-worker',label:'Actual worker',available:true,profileId:profile.id,jobKinds:['reconstruct_v2'],gpu:{name:'RTX 2080'}};
const dataset={id:'prepared:UUID',available:true,frames:32,trainFrames:28,heldoutFrames:4,profileId:profile.id};
const job=(state='preparing',patch={})=>({id:'prepare / 1',captureId,state,stage:state,started:'2026-09-09T01:00:00Z',...patch});
const completed=(patch={})=>job('completed',{result:{datasetId:dataset.id,dataset:{frames:32,trainFrames:28,heldoutFrames:4},recoveryId:'recovery-1',gate:{pass:true}},...patch});
const response=(data,status=200)=>({ok:status>=200&&status<300,status,json:async()=>data});
const deferred=()=>{let resolve,reject;const promise=new Promise((yes,no)=>{resolve=yes;reject=no});return {promise,resolve,reject}};
const flush=()=>new Promise(resolve=>setImmediate(resolve));
function harness({registry=new Map(),onCompleted=async()=>{},overrides={}}={}){
  const requests=[],updates=[],timers=new Map();let serial=0;
  const routes={history:()=>response({jobs:[]}),audit:()=>response(audit),start:()=>response(job('queued'),202),detail:()=>response(job()),cancel:()=>response(job('cancelled')),...overrides};
  const fetchImpl=(url,options)=>{
    requests.push({url,...options});
    const route=url.startsWith('/api/reconstruction?id=')?'audit':url.endsWith('/cancel')?'cancel':url.includes('prepare-jobs?id=')?'history':url==='/api/reconstruction/prepare-jobs'?'start':'detail';
    return routes[route](options,url);
  };
  const controller=()=>createReconstructionPrepareController({captureId,fetchImpl,submissionRegistry:registry,onCompleted,onChange:state=>updates.push(structuredClone(state)),
    setTimer:(fn,delay)=>{assert.equal(delay,2000);timers.set(++serial,fn);return serial},clearTimer:id=>timers.delete(id)});
  const control=controller();
  return {control,controller,requests,updates,timers,routes,registry,
    async load(){control.setAudit(audit);await control.load()},
    async tick(){assert.equal(timers.size,1);const [id,fn]=timers.entries().next().value;timers.delete(id);fn();await flush()}};
}

test('MCAP and bag preparation uses only actual audited color channels and bounded sample counts, without a recovery',async()=>{
  assert.deepEqual(colorTopics(audit).map(item=>item.topic),[color,'/rear/color']);
  for(const extension of ['bag','mcap']){
    const h=harness();await h.load();
    assert.equal(h.control.getState().maxFrames,32);assert.equal(h.control.getState().topic,color);
    const state={...h.control.getState(),name:'scan.'+extension};
    assert.deepEqual(buildPreparePayload(state),{id:captureId,topic:color,maxFrames:32});
    for(const maxFrames of [8,32,120,400,'64'])assert.equal(buildPreparePayload({...state,maxFrames}).maxFrames,Number(maxFrames));
    for(const maxFrames of [7,401,8.5,Infinity,NaN,''])assert.throws(()=>buildPreparePayload({...state,maxFrames}),/8 to 400/);
    assert.throws(()=>buildPreparePayload({...state,topic:'/sensor/depth'}),/recorded color/);
    assert.throws(()=>buildPreparePayload({...state,topics:[]}),/no recorded color/);h.control.dispose();
  }
});
test('job presentation uses backend stages, errors and bounded logs; only completion has a dataset',()=>{
  for(const state of ACTIVE_PREPARE_STATES){const view=prepareJobPresentation(job(state,{stage:'COLMAP matching',logTail:['sampled 32 images','matching pairs']}));
    assert.equal(view.active,true);assert.equal(view.canCancel,true);assert.equal(view.tone,'processing');assert.match(view.text,/COLMAP matching/);assert.equal(view.log,'sampled 32 images\nmatching pairs');assert.equal(view.datasetId,null)}
  assert.equal(prepareJobPresentation(completed()).datasetId,dataset.id);assert.equal(prepareJobPresentation(completed()).tone,'completed');
  assert.equal(prepareJobPresentation(job('completed')).tone,'error');assert.match(prepareJobPresentation(job('completed')).text,/missing/);
  assert.equal(prepareJobPresentation(job('preparing',{result:{datasetId:dataset.id}})).datasetId,null);
  assert.match(prepareJobPresentation(job('failed',{error:{message:'Insufficient registered frames'}})).text,/Insufficient registered frames/);
  for(const state of ['failed','interrupted','future'])assert.equal(prepareJobPresentation(job(state)).tone,'error');
  assert.equal(prepareJobPresentation(job('cancelled')).tone,'neutral');
  assert.equal(prepareJobPresentation(job('preparing',{logTail:'x'.repeat(17000)})).log.length,16000);
});
test('an active or unknown job blocks starts and outranks newer terminal history',async()=>{
  const h=harness();await h.load();const state=h.control.getState();
  for(const name of [...ACTIVE_PREPARE_STATES,'future'])assert.match(prepareRefusal({...state,jobs:[job(name)]}),/already active or its status is unknown/);
  for(const name of TERMINAL_PREPARE_STATES)assert.equal(prepareRefusal({...state,jobs:[job(name)]}),'');
  assert.equal(choosePrepareJob([completed({id:'newer',started:'2026-09-09T02:00:00Z'}),job()]).id,'prepare / 1');
  assert.equal(choosePrepareJob([]),null);h.control.dispose();
});
test('loads capture-scoped saved jobs independently of audit, with no automatic preparation or training',async()=>{
  const h=harness();await h.control.load();
  assert.equal(h.control.getState().historyReady,true);assert.equal(h.control.getState().auditLoading,true);
  assert.equal(h.requests[0].url,'/api/reconstruction/prepare-jobs?id=capture%20%2F%20immutable-id');assert.equal(h.requests.length,1);
  await h.control.start();assert.equal(h.requests.length,1);assert.equal(h.timers.size,0);h.control.dispose();
});
test('preparation submits exact payload once and publishes completion after all backend stages',async()=>{
  const submit=deferred(),finished=[],h=harness({onCompleted:async(id,result)=>finished.push([id,result.dataset.frames]),overrides:{start:()=>submit.promise}});await h.load();
  h.control.select({topic:'/rear/color',maxFrames:64});const started=h.control.start();await h.control.start();
  const post=h.requests.filter(r=>r.method==='POST');assert.equal(post.length,1);assert.deepEqual(JSON.parse(post[0].body),{id:captureId,topic:'/rear/color',maxFrames:64});assert.equal(post[0].signal,undefined);
  submit.resolve(response(job('queued'),202));await started;
  for(const stage of ['sampling-color','colmap-features','colmap-matching','colmap-mapping','preparing-dataset']){
    h.routes.detail=()=>response({job:job('preparing',{stage})});await h.tick();assert.equal(h.control.getState().job.stage,stage);assert.equal(h.control.getState().job.state,'preparing');
  }
  h.routes.detail=()=>response(completed());await h.tick();assert.deepEqual(finished,[[dataset.id,32]]);assert.equal(h.timers.size,0);
  await h.control.retryResult();assert.equal(finished.length,1);assert.ok(h.requests.every(r=>!r.url.includes('/run')));h.control.dispose();
});
test('completion refreshes the run controller dataset catalog and prefers result.datasetId',async()=>{
  let prepared=false;const requests=[];
  const run=createReconstructionRunController({captureId,fetchImpl:async url=>{
    requests.push(url);return response(url.includes('/worker')?{targets:[target],profiles:[profile]}:url.includes('/datasets')?{datasets:prepared?[{...dataset,id:'prepared:other'},dataset]:[]}:{jobs:[]});
  }});await run.load();assert.equal(run.getState().datasetId,'');
  const h=harness({onCompleted:async id=>{prepared=true;await run.refreshDatasets({preferNew:true,preferredId:id})},overrides:{history:()=>response({jobs:[completed()]})}});
  await h.control.load();await flush();assert.equal(run.getState().datasetId,dataset.id);assert.equal(run.getSelection().dataset.frames,32);
  assert.ok(!requests.some(url=>url.endsWith('/run')));h.control.dispose();run.dispose();
});
test('a failed newer prep job does not hide a completed dataset when reopening',async()=>{
  const ids=[],h=harness({onCompleted:async id=>ids.push(id),overrides:{history:()=>response({jobs:[completed(),job('failed',{id:'later-failure',started:'2026-09-09T02:00:00Z'})]})}});
  await h.load();assert.equal(h.control.getState().job.id,'later-failure');assert.deepEqual(ids,[dataset.id]);h.control.dispose();
});
test('a pending POST survives close/reopen without duplicate submission',async()=>{
  const submit=deferred(),h=harness({overrides:{start:()=>submit.promise}});await h.load();const started=h.control.start();h.control.dispose();
  const reopened=h.controller();reopened.setAudit(audit);const loading=reopened.load();assert.equal(reopened.getState().submitting,true);await reopened.start();
  assert.equal(h.requests.filter(r=>r.method==='POST').length,1);
  submit.resolve(response(job('queued')));await Promise.all([started,loading]);assert.equal(reopened.getState().job.state,'queued');assert.equal(h.control.getState().job,null);assert.equal(h.registry.size,0);reopened.dispose();
});
test('close stops polls and aborts GETs; late completion cannot refresh a closed dialog',async()=>{
  const detail=deferred(),ids=[],h=harness({onCompleted:async id=>ids.push(id),overrides:{history:()=>response({jobs:[job()]}),detail:()=>detail.promise}});
  await h.load();await h.tick();const get=h.requests.at(-1);h.control.dispose();const count=h.updates.length;assert.equal(get.signal.aborted,true);assert.equal(h.timers.size,0);
  detail.resolve(response(completed()));await flush();assert.equal(h.updates.length,count);assert.deepEqual(ids,[]);
  const reopened=h.controller();await reopened.load();assert.equal(reopened.getState().job.state,'preparing');assert.equal(h.timers.size,1);reopened.dispose();
});
test('stale status and history requests cannot overwrite a confirmed cancellation',async()=>{
  for(const kind of ['detail','history']){
    const stale=deferred(),h=harness({overrides:{history:()=>response({jobs:[job()]})}});await h.load();h.routes[kind]=()=>stale.promise;
    const pending=kind==='detail'?h.control.poll():h.control.refreshJobs();await h.control.cancel();
    assert.equal(h.control.getState().job.state,'cancelled');assert.equal(h.timers.size,0);
    stale.resolve(response(kind==='detail'?job():{jobs:[job()]}));await pending;assert.equal(h.control.getState().job.state,'cancelled');assert.equal(h.control.getState().historyLoading,false);h.control.dispose();
  }
});
test('a stale history request cannot overwrite a newly submitted preparation',async()=>{
  const old=deferred(),h=harness();await h.load();h.routes.history=()=>old.promise;const refresh=h.control.refreshJobs();await h.control.start();
  old.resolve(response({jobs:[]}));await refresh;assert.equal(h.control.getState().job.state,'queued');assert.equal(h.control.getState().historyLoading,false);h.control.dispose();
});
test('cancel is single flight, shows failure, and resumes backend status polling',async()=>{
  const pending=deferred(),h=harness({overrides:{history:()=>response({jobs:[job()]}),cancel:()=>pending.promise}});await h.load();
  const cancelling=h.control.cancel();await h.control.cancel();assert.equal(h.requests.filter(r=>r.url.endsWith('/cancel')).length,1);
  pending.resolve(response({error:'COLMAP has not stopped'},503));await cancelling;
  assert.match(h.control.getState().actionError,/Cancellation was not confirmed.*COLMAP/);assert.equal(h.timers.size,1);
  h.routes.detail=()=>response(job('cancelled'));await h.tick();assert.equal(h.control.getState().job.state,'cancelled');h.control.dispose();
});
test('a preparing job with the service cancellation stage stays orange and cannot be cancelled twice',async()=>{
  const cancelling=job('preparing',{stage:'Cancelling dataset preparation'});
  const h=harness({overrides:{history:()=>response({jobs:[job()]}),cancel:()=>response(cancelling)}});await h.load();
  await h.control.cancel();await h.control.cancel();assert.equal(h.requests.filter(r=>r.url.endsWith('/cancel')).length,1);
  const view=prepareJobPresentation(h.control.getState().job);assert.equal(view.canCancel,false);assert.equal(view.active,true);assert.equal(view.tone,'processing');assert.match(view.text,/Cancelling/);
  h.routes.detail=()=>response(job('cancelled'));await h.tick();assert.equal(h.timers.size,0);h.control.dispose();
});
test('the real 7/32 bag gate failure is displayed once, with its points and reprojection error',()=>{
  const error='Pose recovery gate failed: 7/32 frames registered · 0.321 px reprojection · 14 points';
  const view=prepareJobPresentation(job('failed',{stage:error,error}));assert.equal(view.text,'Failed · '+error);assert.equal(view.tone,'error');assert.equal(view.datasetId,null);
});
test('polling pins the preparation source signature and rejects a result for changed bytes',async()=>{
  const h=harness({overrides:{history:()=>response({jobs:[job('preparing',{sourceSignature:'original-byte-signature'})]}),detail:()=>response(completed({sourceSignature:'changed-byte-signature'}))}});
  await h.load();await h.tick();assert.equal(h.control.getState().job.state,'preparing');assert.match(h.control.getState().jobError,/source signature changed/);h.control.dispose();
});
test('status failures preserve stage and retry; interruption and failure stop polling',async()=>{
  for(const end of ['failed','interrupted']){
    const h=harness({overrides:{history:()=>response({jobs:[job('preparing',{stage:'COLMAP mapping'})]}),detail:()=>{throw Error('offline')}}});await h.load();await h.tick();
    assert.equal(h.control.getState().job.stage,'COLMAP mapping');assert.match(h.control.getState().jobError,/offline.*Retrying/);
    await h.control.start();assert.equal(h.requests.filter(r=>r.method==='POST').length,0);
    h.routes.detail=()=>response(job(end,{error:'Recovery did not pass'}));await h.tick();assert.equal(h.timers.size,0);assert.equal(h.control.getState().job.state,end);h.control.dispose();
  }
});
test('unavailable history blocks starts, retries and resumes saved work',async()=>{
  const h=harness({overrides:{history:()=>response({error:'Service not ready'},503)}});await h.load();await h.control.start();assert.equal(h.requests.filter(r=>r.method==='POST').length,0);
  assert.equal(h.control.getState().historyReady,false);assert.match(h.control.getState().jobError,/Service not ready/);
  h.routes.history=()=>response({jobs:[job()]});await h.tick();assert.equal(h.control.getState().job.state,'preparing');h.control.dispose();
});
test('uncertain POST outcomes reconcile history without automatically resubmitting',async()=>{
  const h=harness({overrides:{start:()=>{throw Error('Connection dropped')}}});await h.load();h.routes.history=()=>response({jobs:[job('queued')]});await h.control.start();
  assert.match(h.control.getState().actionError,/Connection dropped/);assert.equal(h.control.getState().job.state,'queued');await h.control.start();assert.equal(h.requests.filter(r=>r.method==='POST').length,1);h.control.dispose();
});
test('malformed and cross-capture status responses are rejected without losing active work',async()=>{
  for(const bad of [{},{...completed(),captureId:'different'},{...completed(),id:'different'}]){
    const h=harness({overrides:{history:()=>response({jobs:[job()]}),detail:()=>response(bad)}});await h.load();await h.tick();
    assert.equal(h.control.getState().job.state,'preparing');assert.match(h.control.getState().jobError,/does not match/);h.control.dispose();
  }
});
test('audit errors and stale audit replies cannot replace a newer selected recording audit',async()=>{
  const old=deferred(),h=harness({overrides:{audit:()=>old.promise}});await h.control.load();const loading=h.control.loadAudit();
  h.control.setAudit({...audit,topics:[{topic:'/new/color',role:'color',count:100}]});old.resolve(response(audit));await loading;assert.equal(h.control.getState().topic,'/new/color');
  h.routes.audit=()=>response({error:'Capture changed; reimport'},409);await h.control.loadAudit();assert.match(prepareRefusal(h.control.getState()),/Capture changed; reimport/);assert.equal(h.control.getState().topics.length,0);
  h.routes.audit=()=>response(audit);await h.control.loadAudit();assert.equal(h.control.getState().auditError,'');assert.equal(h.control.getState().topic,color);h.control.dispose();
});
test('dataset list refresh failures are visible and retry without another preparation',async()=>{
  let count=0;const h=harness({onCompleted:async()=>{if(++count===1)throw Error('dataset catalog offline')},overrides:{history:()=>response({jobs:[completed()]})}});
  await h.load();await flush();assert.match(h.control.getState().resultError,/catalog offline/);await h.control.retryResult();assert.equal(h.control.getState().resultError,'');assert.equal(count,2);assert.equal(h.requests.filter(r=>r.method==='POST').length,0);h.control.dispose();
});
test('GPU indicator describes live capability independently of a dataset or audit',()=>{
  const view=workerCapabilityPresentation({targets:[target],profiles:[profile]});assert.equal(view.tone,'completed');assert.match(view.text,/GPU connected.*RTX 2080/);assert.match(view.detail,/LichtFeld v0.5.3/);
  for(const args of [{},{targets:[{...target,available:false,reason:'SSH unreachable'}],profiles:[profile]}, {targets:[target],profiles:[{...profile,available:false}]}, {targets:[{...target,jobKinds:[]}],profiles:[profile]}, {workerError:'offline'}])assert.equal(workerCapabilityPresentation(args).tone,'error');
  assert.equal(workerCapabilityPresentation({targets:[target],profiles:[profile],workerLoading:true}).tone,'processing');
});

// A small DOM harness exercises the actual mounted controls and dialog lifecycle.
// No browser, GPU, network, external DOM package, or preparation process is used.
function testDocument(){
  let document;
  class Element {
    constructor(tag){this.tagName=tag;this.children=[];this.parentElement=null;this.dataset={};this.attributes={};this.listeners={};this.className='';this._text='';this.value='';this.hidden=false;this.disabled=false;this.open=false}
    get isConnected(){return this===document.body||!!this.parentElement?.isConnected}
    get textContent(){return this._text+this.children.map(child=>child.textContent).join('')}
    set textContent(value){this.replaceChildren();this._text=String(value??'')}
    get options(){return this.children.filter(child=>child.tagName==='option')}
    append(...nodes){for(const node of nodes){node.remove();node.parentElement=this;this.children.push(node)}}
    replaceChildren(...nodes){for(const child of this.children)child.parentElement=null;this.children=[];this._text='';this.append(...nodes)}
    remove(){if(this.parentElement){this.parentElement.children=this.parentElement.children.filter(child=>child!==this);this.parentElement=null}}
    setAttribute(name,value){this.attributes[name]=String(value);if(name==='class')this.className=String(value);if(name==='id')this.id=String(value)}
    removeAttribute(name){delete this.attributes[name]}
    addEventListener(name,fn){(this.listeners[name]||=[]).push(fn)}
    dispatchEvent(event){for(const fn of this.listeners[event.type]||[])fn(event);this['on'+event.type]?.(event)}
    focus(){document.activeElement=this}
    showModal(){this.open=true}
    close(){this.open=false;queueMicrotask(()=>this.dispatchEvent({type:'close'}))}
    matches(selector){
      const tag=/^[a-z][a-z0-9-]*/.exec(selector)?.[0];if(tag&&tag!==this.tagName)return false;
      for(const match of selector.matchAll(/\.([\w-]+)/g))if(!this.className.split(' ').includes(match[1]))return false;
      for(const match of selector.matchAll(/#([\w-]+)/g))if(this.id!==match[1])return false;
      for(const match of selector.matchAll(/\[([^=\]]+)(?:="([^"]*)")?\]/g)){
        if(!(match[1] in this.attributes))return false;if(match[2]!==undefined&&this.attributes[match[1]]!==match[2])return false;
      }
      return true;
    }
    querySelectorAll(selector){return this.children.flatMap(child=>[...(child.matches(selector)?[child]:[]),...child.querySelectorAll(selector)])}
    querySelector(selector){return this.querySelectorAll(selector)[0]||null}
    set innerHTML(html){
      this.replaceChildren();const stack=[this];
      for(const match of html.matchAll(/<\/(\w+)>|<(\w+)([^>]*)>|([^<]+)/g)){
        if(match[1]){stack.pop();continue}
        if(match[2]){const child=new Element(match[2]);for(const attr of match[3].matchAll(/([\w-]+)(?:="([^"]*)")?/g))child.setAttribute(attr[1],attr[2]??'');stack.at(-1).append(child);stack.push(child)}
        else stack.at(-1)._text+=match[4];
      }
    }
  }
  document={createElement:tag=>new Element(tag),activeElement:null};document.body=new Element('body');
  document.querySelector=selector=>document.body.querySelector(selector);return document;
}
const buttonNamed=(root,label)=>root.querySelectorAll('button').find(button=>button.textContent===label);

test('actual worker badge fetches without an audit, shows probe failures, and retries fresh capability',async()=>{
  const previous=globalThis.document;globalThis.document=testDocument();let controller;
  try{
    const calls=[];let fail=true;
    controller=mountReconstructionWorkerIndicator(document.body,{fetchImpl:async(url,options)=>{calls.push({url,...options});if(fail)throw Error('unreachable');return response({targets:[target],profiles:[profile]})}});
    await flush();assert.equal(document.body.querySelector('button').dataset.tone,'error');
    fail=false;await controller.refresh();assert.match(document.body.textContent,/GPU connected.*RTX 2080/);
    assert.equal(document.body.querySelector('button').dataset.tone,'completed');assert.deepEqual(calls.map(call=>call.url),['/api/reconstruction/worker?fresh=1','/api/reconstruction/worker?fresh=1']);
  }finally{controller?.dispose();globalThis.document=previous}
});

test('mounted run and preparation controls initialize safely and expose real, disabled-until-ready actions',async()=>{
  const previous=globalThis.document;globalThis.document=testDocument();let run,prepare;
  try{
    const calls=[],fetchImpl=async(url,options)=>{calls.push({url,...options});return response(url.includes('/worker')?{targets:[target],profiles:[profile]}:url.includes('/datasets')?{datasets:[]}:{jobs:[]})};
    run=mountReconstructionRun(document.body,{id:captureId},{fetchImpl});prepare=mountReconstructionPrepare(document.body,{id:captureId},{fetchImpl});
    await flush();assert.match(document.body.textContent,/GPU connected.*RTX 2080/);
    assert.equal(buttonNamed(document.body,'Run LichtFeld').disabled,true);assert.equal(buttonNamed(document.body,'Prepare dataset').disabled,true);
    prepare.setAudit(audit);assert.equal(buttonNamed(document.body,'Prepare dataset').disabled,false);
    const select=document.body.querySelector('select[aria-label="Preparation color channel"]');assert.deepEqual(select.options.map(option=>option.value),[color,'/rear/color']);
    assert.equal(select.value,color);assert.equal(document.body.querySelector('input[aria-label="Preparation sample frames"]').value,32);
    assert.ok(calls.every(call=>call.method!=='POST'));
  }finally{run?.dispose();prepare?.dispose();globalThis.document=previous}
});

test('dialog mounts worker/run controls before a slow or failing audit, retries topics, and ignores closed capture replies',async()=>{
  const previousDocument=globalThis.document,previousFetch=globalThis.fetch;globalThis.document=testDocument();
  const pending=deferred(),oldCapture=deferred(),calls=[];let auditCalls=0,dialog;
  globalThis.fetch=async(url,options={})=>{
    calls.push({url,...options});
    if(url.startsWith('/api/reconstruction?id=')){
      if(++auditCalls===1)return pending.promise;
      if(auditCalls===3)return oldCapture.promise;
      return response(audit);
    }
    if(url.includes('/worker'))return response({targets:[target],profiles:[profile]});
    if(url.includes('/datasets'))return response({datasets:[dataset]});
    if(url.includes('/jobs')||url.includes('/prepare-jobs'))return response({jobs:[]});
    throw Error('Unexpected request: '+url);
  };
  try{
    let source=await readFile(new URL('./reconstruction-ui.js',import.meta.url),'utf8');
    // Stub only unrelated depth/result review. Run, preparation and dialog code are real.
    source=source.replace("import {mountDepthReview} from './depth-review-ui.js';",'const mountDepthReview=async()=>{};')
      .replace("import {mountLichtfeldReview} from './lichtfeld-review-ui.js';",'const mountLichtfeldReview=async()=>{};')
      .replace("'./reconstruction-run-ui.js'",JSON.stringify(new URL('./reconstruction-run-ui.js',import.meta.url).href))
      .replace("'./reconstruction-prepare-ui.js'",JSON.stringify(new URL('./reconstruction-prepare-ui.js',import.meta.url).href));
    const {showReconstruction}=await import('data:text/javascript;base64,'+Buffer.from(source).toString('base64'));
    const opening=showReconstruction({id:captureId,name:'scan.bag'});await flush();dialog=document.querySelector('#reconstruction-dialog');
    assert.ok(calls.some(call=>call.url.includes('/worker')));assert.ok(calls.some(call=>call.url.includes('/datasets')));
    assert.ok(buttonNamed(dialog,'Run LichtFeld'));assert.equal(buttonNamed(dialog,'Run LichtFeld').disabled,false);assert.match(dialog.textContent,/GPU connected/);
    pending.resolve(response({error:'Audit offline'},503));await opening;
    assert.ok(dialog.querySelector('.reconstruction-run'));assert.ok(dialog.querySelector('.reconstruction-prepare'));
    assert.equal(buttonNamed(dialog,'Run LichtFeld').disabled,false);assert.match(dialog.textContent,/Audit offline/);
    await buttonNamed(dialog,'Retry recording audit').onclick();assert.equal(buttonNamed(dialog,'Prepare dataset').disabled,false);
    const obsolete=showReconstruction({id:'old-id',name:'old.bag'});await flush();const oldRequest=calls.find(call=>call.url==='/api/reconstruction?id=old-id');
    dialog.querySelector('[data-close]').onclick();await flush();assert.equal(oldRequest.signal.aborted,true);
    await showReconstruction({id:'new-id',name:'new.mcap'},{focusPrepare:true});assert.equal(document.activeElement,dialog.querySelector('.reconstruction-prepare'));
    oldCapture.resolve(response({...audit,topics:[{topic:'/wrong/color',count:20,role:'color'}]}));await obsolete;
    assert.doesNotMatch(dialog.textContent,/wrong\/color|old.bag/);assert.match(dialog.textContent,/new.mcap/);
    const callsBeforeReview=calls.length;
    await showReconstruction({id:captureId,name:'scan.bag'},{focusResults:true});
    assert.equal(dialog.querySelector('h2').textContent,'View trained splats');
    assert.equal(dialog.querySelector('.reconstruction-run'),null);
    assert.equal(dialog.querySelector('.reconstruction-prepare'),null);
    assert.equal(calls.length,callsBeforeReview,'saved result review must not probe a worker or audit the capture');
    assert.ok(!calls.some(call=>call.method==='POST'));
  }finally{dialog?.querySelector('[data-close]').onclick();await flush();globalThis.document=previousDocument;globalThis.fetch=previousFetch}
});

const captureId2='capture / immutable-id';
const baseState=()=>({captureId:captureId2,topics:[{topic:'/color',count:100}],topic:'/color',maxFrames:32,submitting:false,cancelling:false,
  historyReady:true,jobs:[],auditLoading:false,auditError:'',poseTopics:[],poseSourceKey:'',poseCandidates:[]});

test('poseTopics filters pose-role topics with frames',()=>{
  const audit={topics:[{topic:'/color',role:'color',count:100},{topic:'/arachnid/pose_refined',role:'pose',count:50},{topic:'/empty',role:'pose',count:0}]};
  assert.deepEqual(poseTopics(audit).map(t=>t.topic),['/arachnid/pose_refined']);
});

test('posePickerOptions lists COLMAP default, same-recording pose topics, and separate pose recordings',()=>{
  const state={...baseState(),poseTopics:[{topic:'/arachnid/pose_refined',count:50}],
    poseCandidates:[{id:'slam-1',name:'recovered-poses.mcap',topics:['/slam/pose']}]};
  const options=posePickerOptions(state);
  assert.equal(options[0].value,'');
  assert.match(options[0].label,/COLMAP/);
  assert.ok(options.some(o=>o.value===`${captureId2}\t/arachnid/pose_refined`&&/this recording/.test(o.label)));
  assert.ok(options.some(o=>o.value===`slam-1\t/slam/pose`&&/recovered-poses\.mcap/.test(o.label)));
});

test('parsePoseSourceKey parses captureId+topic and rejects malformed keys',()=>{
  assert.deepEqual(parsePoseSourceKey('cap-1\t/pose'),{captureId:'cap-1',topic:'/pose'});
  assert.equal(parsePoseSourceKey(''),null);
  assert.equal(parsePoseSourceKey('cap-1\tpose'),null);   // topic not absolute
  assert.equal(parsePoseSourceKey('\t/pose'),null);       // no captureId
  assert.equal(parsePoseSourceKey('no-tab'),null);
});

test('buildPreparePayload includes poseSource only when a pose source is selected',()=>{
  assert.equal(buildPreparePayload(baseState()).poseSource,undefined);
  const withPose={...baseState(),poseSourceKey:'poses-cap\t/arachnid/pose_refined'};
  assert.deepEqual(buildPreparePayload(withPose).poseSource,{captureId:'poses-cap',topic:'/arachnid/pose_refined'});
});

test('prepareRefusal rejects an invalid pose-source key',()=>{
  assert.equal(prepareRefusal(baseState()),'');
  assert.match(prepareRefusal({...baseState(),poseSourceKey:'bad-no-tab'}),/valid pose source/);
});
