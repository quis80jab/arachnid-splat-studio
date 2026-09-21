import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {EventEmitter} from 'node:events';
import {PassThrough} from 'node:stream';
import {createAppleTraining} from './apple-training.mjs';
import {formatAppleTrainingQuality} from './apple-training-ui.js';

// Service orchestration only: every exporter, inspector and child is injected.
// No actual sensor exporter, Python interpreter, trainer, GPU or server runs.
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
const hashFile=file=>sha(fs.readFileSync(file));
const RUN='approved-depth-run',WEIGHT=.125;
const CAP={schemaVersion:1,backend:'apple-vulkan-experimental',pinnedRevision:'02f40876803a2cfb78c9602be2dc05a4e433280f',buildIdentity:'a'.repeat(64),experimentalTraining:true,productionTraining:false,fullTrainingParity:false,cudaRuntimeRequired:false,strategies:['fixed-count'],losses:['l1','l2','l1-ssim'],metricDepthLoss:'expected-camera-z-l1-experimental'};
const AVAILABILITY={available:true,reason:null,frames:1,auditId:'FAKE-reviewed-sensor',requiresFullValidation:true,independentlyValidated:false};
const OPTIONS={iterations:2,experimental:true,depthWeight:WEIGHT};
const names=['x','y','z','f_dc_0','f_dc_1','f_dc_2','opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3'];
function seedPly() {
  const header=Buffer.from('ply\nformat binary_little_endian 1.0\ncomment FAKE depth-service fixture, not GPU output\nelement vertex 1\n'+names.map(n=>`property float ${n}\n`).join('')+'end_header\n');
  const data=Buffer.alloc(names.length*4);data.writeFloatLE(1,names.indexOf('rot_0')*4);return Buffer.concat([header,data]);
}
function deferred() {let resolve;const promise=new Promise(r=>{resolve=r;});return {promise,resolve};}
async function waitFor(predicate) {
  const deadline=Date.now()+3000;
  while(!predicate()) {if(Date.now()>deadline)throw Error('FAKE depth service wait timed out');await new Promise(r=>setTimeout(r,2));}
}
async function finish(f,id) {await waitFor(()=>['failed','cancelled','experimental-complete'].includes(f.service.get(id).status));return f.service.get(id);}
function assertFailed(result,message) {
  assert.equal(result.status,'failed',message);assert.equal(result.artifactVerified,false);assert.equal(result.artifacts,undefined);assert.equal(result.qualitySummary,null);
}
function assertNoTrain(f) {assert.equal(f.calls.some(c=>c.kind==='train'),false,'unverified inputs must not launch native training');}
function assertNoPrep(f) {assert.equal(f.calls.some(c=>c.kind==='prep'),false,'unverified export must not launch preparation');assertNoTrain(f);}

function fixture(t,config={}) {
  const base=fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(),'apple-training-depth-FAKE-'))),work=path.join(base,'work'),root=path.join(base,'approved-run'),dataset=path.join(base,'site');
  for(const dir of [work,path.join(root,'artifacts'),path.join(dataset,'sparse/0'),path.join(dataset,'images')])fs.mkdirSync(dir,{recursive:true});
  const binaryPath=path.join(base,'FAKE-native'),pythonPath=path.join(base,'FAKE-python'),prepareScriptPath=path.join(base,'FAKE-prep.py');
  for(const file of [binaryPath,pythonPath,prepareScriptPath])fs.writeFileSync(file,'FAKE, never executed',{mode:0o700});
  for(const name of ['cameras.bin','images.bin'])fs.writeFileSync(path.join(dataset,'sparse/0',name),'FAKE-COLMAP-'+name);
  fs.writeFileSync(path.join(dataset,'images','0001.png'),'FAKE-color-only-used-for-hash');
  const seed=path.join(root,'artifacts/seed.ply');fs.writeFileSync(seed,seedPly());
  const splat={path:'seed.ply',bytes:fs.statSync(seed).size,sha256:hashFile(seed)};
  const approval={status:'success',exitCode:0,sourceDataset:dataset,finalGaussians:1,artifacts:[splat]};
  const f={base,work,root,dataset,seed,splat,approval,calls:[],events:[],exportCalls:[],inspectCalls:[],validations:[],kills:[],childErrors:[],cap:{...CAP},exportGate:deferred(),...config};
  const validatedTraining=async id=>{f.validations.push(id);f.events.push('approve');assert.equal(id,RUN);if(f.validationError)throw Error(f.validationError);return {root,report:f.approval,splat:f.splat};};
  const depthInspector=async args=>{f.inspectCalls.push(args);f.events.push('inspect');if(f.inspectorError)throw Error(f.inspectorError);return f.availability??AVAILABILITY;};
  const depthExporter=async args=>{
    f.exportCalls.push(args);f.events.push('export:start');
    args.signal.addEventListener('abort',()=>{f.exportAborted=true;},{once:true});
    args.onProgress({stage:'FAKE checking original source hashes'});
    if(f.holdExporter)await f.exportGate.promise;
    if(!f.ignoreAbort)args.signal.throwIfAborted();
    if(f.exportError)throw Error(f.exportError);
    fs.mkdirSync(args.outDir);
    const data=Buffer.alloc(16);[0,1,2,3].forEach((v,i)=>data.writeFloatLE(v,i*4));
    fs.writeFileSync(path.join(args.outDir,'0001.depth32'),data);
    const source={type:'sensor',auditId:'FAKE-reviewed-sensor',depthUnitM:.001,registration:{status:'source-audited',independentlyValidated:false}};
    const manifest={schema_version:1,kind:'lichtfeld-apple-metric-depth',units:'m',representation:'camera-z',registeredTo:'color',registrationVerified:true,dataset,modelSha256:Object.fromEntries(['cameras.bin','images.bin'].map(n=>[n,hashFile(path.join(dataset,'sparse/0',n))])),source,frames:[{name:'0001.png',depth:'0001.depth32',sha256:sha(data),width:2,height:2,validPixels:3,sourceTimestampNs:'1779909273577651739',colorSha256:hashFile(path.join(dataset,'images','0001.png'))}]};
    f.mutateExport?.(manifest,args);
    let file=path.join(args.outDir,'manifest.json');fs.writeFileSync(file,JSON.stringify(manifest));
    const outside=path.join(base,'outside-manifest.json');
    if(['outside','symlink','hardlink'].includes(f.exportPath))fs.copyFileSync(file,outside);
    if(f.exportPath==='outside')file=outside;
    if(f.exportPath==='symlink') {fs.unlinkSync(file);fs.symlinkSync(outside,file);}
    if(f.exportPath==='hardlink') {fs.unlinkSync(file);fs.linkSync(outside,file);}
    if(f.exportPath==='empty')fs.truncateSync(file,0);
    if(f.exportPath==='missing')fs.unlinkSync(file);
    f.exportManifest=file;f.afterExport?.(args,manifest);f.events.push('export:end');return {manifest:file,frames:1};
  };
  function spawnImpl(binary,args,options) {
    const kind=args.includes('--capabilities')?'capabilities':args.includes('--experimental')?'train':'prep';
    const child=new EventEmitter();child.pid=980000+f.calls.length;child.stdout=new PassThrough();child.stderr=new PassThrough();
    const call={kind,binary,args,options,child,arg:name=>args.includes(name)?args[args.indexOf(name)+1]:undefined};
    f.calls.push(call);f.events.push('spawn:'+kind);
    call.exit=(code=0,signal=null)=>{if(call.closed)return;call.closed=true;child.stdout.end();child.stderr.end();child.emit('exit',code,signal);child.emit('close',code,signal);};
    queueMicrotask(()=>{
      try {
        child.emit('spawn');
        if(kind==='capabilities') {child.stdout.write(JSON.stringify(f.cap));call.exit();return;}
        if(kind==='prep') {
          if(f.prepExit) {child.stderr.write(f.prepError??'FAKE preparer rejected sensor provenance');call.exit(f.prepExit);return;}
          const output=args[2];fs.mkdirSync(output);
          const frame={name:'0001.png',split:'train',camera:{width:2,height:2,fx:2,fy:2,cx:1,cy:1,world_to_camera:[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]}};
          const prepared={schema_version:1,kind:'lichtfeld-apple-experimental-rgb',source:dataset,frames:[frame],fake:true};
          const file=call.arg('--depth-manifest');
          if(file) {
            const source=JSON.parse(fs.readFileSync(file)),original=source.frames[0];
            const raw=fs.readFileSync(path.join(path.dirname(file),original.depth));fs.writeFileSync(path.join(output,'0000.depth32'),raw);
            Object.assign(frame,{depth:'0000.depth32',depth_sha256:sha(raw),depth_valid_pixels:3,depth_source_timestamp_ns:original.sourceTimestampNs});
            prepared.depth={units:'m',representation:'camera-z',registeredTo:'color',registrationVerified:true,manifestSha256:hashFile(file),provenance:source.source,qualification:'experimental; not CUDA geometry parity'};
          }
          f.mutatePrepared?.(prepared,call);fs.writeFileSync(path.join(output,'dataset.json'),JSON.stringify(prepared));
          f.afterPrep?.(call,prepared);call.exit();return;
        }
        f.duringTrain?.(call);
        const output=call.arg('--output');fs.mkdirSync(output);fs.copyFileSync(call.arg('--seed-ply'),path.join(output,'trained.ply'));
        const weight=Number(call.arg('--depth-weight')??0),report={status:'experimental-complete',artifactVerified:true,fullParity:false,iteration:Number(call.arg('--iterations')),gaussians:1,initialGaussians:1,strategy:'fixed-count',loss:call.arg('--loss'),buildIdentity:f.cap.buildIdentity,datasetId:hashFile(call.arg('--dataset')),depthWeight:weight,depthMetrics:weight>0?{units:'m',representation:'expected-camera-z',weight,cudaParityQualified:false}:null,fake:true};
        f.mutateReport?.(report,call);fs.writeFileSync(path.join(output,'report.json'),JSON.stringify(report));
        fs.writeFileSync(path.join(output,'state.lfapple'),'LFVKCP01FAKE-checkpoint');call.exit();
      } catch(e) {f.childErrors.push(e);child.stderr.write('FAKE child exception: '+e.message);call.exit(2);}
    });return child;
  }
  const killImpl=(pid,signal)=>{f.kills.push({pid,signal});const call=f.calls.find(c=>c.child.pid===-pid);if(call&&!call.closed)queueMicrotask(()=>call.exit(null,signal));};
  const serviceOptions={workRoot:work,validatedTraining,binaryPath,pythonPath,prepareScriptPath,platform:'darwin',spawnImpl,killImpl,depthExporter,depthInspector,cancelGraceMs:10};
  f.createService=()=>createAppleTraining(serviceOptions);f.service=f.createService();
  t.after(async()=>{f.exportGate.resolve();await f.service.dispose();await new Promise(r=>setImmediate(r));fs.rmSync(base,{recursive:true,force:true});});return f;
}

test('FAKE depth availability uses only approved dataset and injected inspector; metadata checks never export or spawn',async t=>{
  const f=fixture(t);assert.deepEqual(await f.service.depthCapabilities(RUN),AVAILABILITY);
  assert.deepEqual(f.inspectCalls,[{dataset:f.dataset}]);assert.deepEqual(f.validations,[RUN]);assert.equal(f.exportCalls.length,0);assert.equal(f.calls.length,0);
  await assert.rejects(f.service.depthCapabilities('../unapproved'),/Invalid history run id/);assert.equal(f.inspectCalls.length,1);
});
test('FAKE unavailable/throwing inspector and failed history approval fail depth capability closed',async t=>{
  for(const config of [{availability:{available:false,reason:'no pinned sensor audit'}},{inspectorError:'source report unreadable'},{validationError:'history was revoked'}])await t.test(Object.values(config)[0]?.reason??Object.values(config)[0],async t=>{
    const f=fixture(t,config),result=await f.service.depthCapabilities(RUN);assert.equal(result.available,false);assert.match(result.reason,/audit|unreadable|revoked/);
    assert.equal(f.inspectCalls.length,config.validationError?0:1);assert.equal(f.calls.length,0);assert.equal(f.exportCalls.length,0);
  });
});
test('FAKE depth export is awaited before prep and passes exact owned manifest/weight argv with hashed provenance',async t=>{
  const f=fixture(t,{holdExporter:true}),original=fs.readFileSync(f.seed),job=f.service.start(RUN,OPTIONS);
  await waitFor(()=>f.exportCalls.length===1);const args=f.exportCalls[0];assertNoPrep(f);
  const jobRoot=path.join(f.work,'apple-training',job.id);
  assert.equal(args.dataset,f.dataset);assert.equal(args.outDir,path.join(jobRoot,'sensor-depth'));assert.equal(args.signal.aborted,false);assert.equal(typeof args.onProgress,'function');
  assert.equal(f.service.get(job.id).stage,'FAKE checking original source hashes');assert.equal(f.service.get(job.id).status,'preparing');
  f.exportGate.resolve();const result=await finish(f,job.id);assert.equal(result.status,'experimental-complete',result.error);assert.deepEqual(f.childErrors,[]);
  assert.ok(f.events.indexOf('export:end')<f.events.indexOf('spawn:prep'));assert.ok(f.events.indexOf('spawn:prep')<f.events.indexOf('spawn:train'));
  const prep=f.calls.find(c=>c.kind==='prep'),train=f.calls.find(c=>c.kind==='train');
  assert.deepEqual(prep.args.slice(1),[f.dataset,path.join(jobRoot,'prepared'),'--max-width','512','--max-frames','0','--depth-manifest',f.exportManifest]);
  assert.equal(train.arg('--depth-weight'),String(WEIGHT));assert.equal(train.args.filter(a=>a==='--depth-weight').length,1);assert.equal(train.arg('--depth-manifest'),undefined);
  assert.equal(prep.options.shell,false);assert.equal(train.options.shell,false);assert.deepEqual(fs.readFileSync(f.seed),original);
  assert.equal(result.config.depthWeight,WEIGHT);assert.equal(result.depthSource.path,f.exportManifest);assert.equal(result.depthSource.sha256,hashFile(f.exportManifest));assert.equal(result.depthSource.bytes,fs.statSync(f.exportManifest).size);
  assert.equal(result.artifactVerified,true);assert.equal(result.productionTraining,false);assert.equal(result.fullTrainingParity,false);
});
test('FAKE RGB-only and explicit zero-weight jobs never inspect/export depth or add depth flags',async t=>{
  for(const request of [{iterations:2,experimental:true},{iterations:2,experimental:true,depthWeight:0}])await t.test(Object.hasOwn(request,'depthWeight')?'zero':'omitted',async t=>{
    const f=fixture(t,{cap:{...CAP,metricDepthLoss:undefined},exportError:'must never run'}),job=f.service.start(RUN,request),result=await finish(f,job.id);
    assert.equal(result.status,'experimental-complete',result.error);assert.equal(f.exportCalls.length,0);assert.equal(f.inspectCalls.length,0);assert.equal(result.depthSource,undefined);
    assert.equal(f.calls.find(c=>c.kind==='prep').arg('--depth-manifest'),undefined);assert.equal(f.calls.find(c=>c.kind==='train').arg('--depth-weight'),undefined);
  });
});
test('FAKE unsupported native depth capability refuses before exporter, prep and trainer',async t=>{
  for(const metricDepthLoss of [undefined,null,'relative-depth','camera-z','expected-camera-z-l1'])await t.test(String(metricDepthLoss),async t=>{
    const f=fixture(t,{cap:{...CAP,metricDepthLoss}}),job=f.service.start(RUN,OPTIONS),result=await finish(f,job.id);
    assertFailed(result);assert.match(result.error,/does not advertise metric depth/);assert.equal(f.exportCalls.length,0);assertNoPrep(f);
  });
});
test('FAKE invalid depth weights and client-supplied source paths are rejected before any work',t=>{
  const f=fixture(t);
  for(const depthWeight of [-1,10.01,Infinity,NaN,'0.1',null,undefined])assert.throws(()=>f.service.start(RUN,{...OPTIONS,depthWeight}),/Depth weight/);
  for(const extra of [{depthManifest:'/arbitrary.json'},{depthExporter:'override'},{depthInspector:'override'},{dataset:'/arbitrary'},{outDir:'/arbitrary'}])assert.throws(()=>f.service.start(RUN,{...OPTIONS,...extra}),/Unsupported training configuration/);
  assert.equal(f.calls.length,0);assert.equal(f.exportCalls.length,0);
});
test('FAKE source validation refusal is preserved and cannot reach preparation',async t=>{
  const f=fixture(t,{exportError:'Original source calibration/pose hash mismatch; relative depth refused'}),job=f.service.start(RUN,OPTIONS),result=await finish(f,job.id);
  assertFailed(result);assert.match(result.error,/calibration\/pose hash mismatch/);assertNoPrep(f);assert.equal(result.depthSource,undefined);
});
test('FAKE escaped, linked, empty and missing exported manifests are refused before prep',async t=>{
  for(const exportPath of ['outside','symlink','hardlink','empty','missing'])await t.test(exportPath,async t=>{
    const f=fixture(t,{exportPath}),job=f.service.start(RUN,OPTIONS),result=await finish(f,job.id);assertFailed(result);assertNoPrep(f);assert.equal(result.depthSource,undefined);
  });
});
test('FAKE approved camera mutation during export and preparer provenance refusal prevent native work',async t=>{
  for(const variant of ['mutated-model','preparer-refused'])await t.test(variant,async t=>{
    const f=fixture(t,variant==='mutated-model'?{afterExport:()=>{}}:{prepExit:2,prepError:'Depth calibration/pose model hash mismatch'});
    if(variant==='mutated-model')f.afterExport=()=>fs.appendFileSync(path.join(f.dataset,'sparse/0/cameras.bin'),'changed');
    const job=f.service.start(RUN,OPTIONS),result=await finish(f,job.id);assertFailed(result);assertNoTrain(f);
    assert.match(result.error,variant==='mutated-model'?/changed during preparation/:/preparation failed/);
  });
});
test('FAKE cancellation aborts in-flight export, retains the active slot until settlement, and never spawns prep',async t=>{
  for(const ignoreAbort of [false,true])await t.test(ignoreAbort?'late successful exporter':'cooperative exporter',async t=>{
    const f=fixture(t,{holdExporter:true,ignoreAbort}),job=f.service.start(RUN,OPTIONS);await waitFor(()=>f.exportCalls.length===1);
    assert.equal(f.service.cancel(job.id).status,'cancelling');assert.equal(f.exportCalls[0].signal.aborted,true);assert.equal(f.exportAborted,true);
    assert.throws(()=>f.service.start(RUN,OPTIONS),e=>e.statusCode===409);assertNoPrep(f);assert.deepEqual(f.kills,[]);
    f.exportGate.resolve();const result=await finish(f,job.id);assert.equal(result.status,'cancelled');assert.equal(result.artifactVerified,false);assert.equal(result.artifacts,undefined);assertNoPrep(f);
    assert.equal(result.depthSource,undefined,'a cancelled late exporter must not publish provenance');
  });
});
test('FAKE dispose during export aborts and waits for exporter settlement without native work',async t=>{
  const f=fixture(t,{holdExporter:true}),job=f.service.start(RUN,OPTIONS);await waitFor(()=>f.exportCalls.length===1);
  let settled=false;const disposal=f.service.dispose().then(()=>{settled=true;});await new Promise(r=>setImmediate(r));
  assert.equal(settled,false);assert.equal(f.exportAborted,true);f.exportGate.resolve();await disposal;
  assert.equal(f.service.get(job.id).status,'cancelled');assertNoPrep(f);await f.service.dispose();
});

// Strict regression expectations: successful fake child exit is insufficient.
// Keep these assertions when they expose missing production verification.
test('FAKE prepared sensor provenance must match requested metric registration and the exported manifest hash',async t=>{
  const cases={
    'missing depth declaration':p=>{delete p.depth;},
    'registration not verified':p=>{p.depth.registrationVerified=false;},
    'non-metric units':p=>{p.depth.units='relative';},
    'ray-distance representation':p=>{p.depth.representation='ray-distance';},
    'wrong registration target':p=>{p.depth.registeredTo='depth';},
    'wrong source manifest hash':p=>{p.depth.manifestSha256='b'.repeat(64);},
    'missing source manifest hash':p=>{delete p.depth.manifestSha256;},
  };
  for(const [name,mutatePrepared] of Object.entries(cases))await t.test(name,async t=>{
    const f=fixture(t,{mutatePrepared}),job=f.service.start(RUN,OPTIONS),result=await finish(f,job.id);
    assertFailed(result,`prepared ${name} must be refused even if the fake native child would claim success`);assertNoTrain(f);
  });
});
test('FAKE exported provenance cannot change after preparation and still launch training',async t=>{
  const f=fixture(t,{afterPrep:()=>{}});f.afterPrep=()=>fs.appendFileSync(f.exportManifest,' ');
  const job=f.service.start(RUN,OPTIONS),result=await finish(f,job.id);
  assertFailed(result,'exported manifest changed after its proof was captured');assertNoTrain(f);
});
test('FAKE native depth reports must preserve requested weight, metric representation and experimental qualification',async t=>{
  const cases={
    'missing depthWeight':r=>{delete r.depthWeight;},
    'wrong depthWeight':r=>{r.depthWeight=.5;},
    'non-numeric depthWeight':r=>{r.depthWeight='0.125';},
    'missing depthMetrics':r=>{delete r.depthMetrics;},
    'relative units':r=>{r.depthMetrics.units='relative';},
    'wrong depth representation':r=>{r.depthMetrics.representation='ray-distance';},
    'unqualified CUDA claim':r=>{r.depthMetrics.cudaParityQualified=true;},
    'missing CUDA qualification':r=>{delete r.depthMetrics.cudaParityQualified;},
    'wrong depthMetrics weight':r=>{r.depthMetrics.weight=.5;},
    'missing depthMetrics weight':r=>{delete r.depthMetrics.weight;},
    'non-numeric depthMetrics weight':r=>{r.depthMetrics.weight='0.125';},
    'wrong prepared dataset identity':r=>{r.datasetId='b'.repeat(64);},
  };
  for(const [name,mutateReport] of Object.entries(cases))await t.test(name,async t=>{
    const f=fixture(t,{mutateReport}),job=f.service.start(RUN,OPTIONS),result=await finish(f,job.id);
    assertFailed(result,`native ${name} must not produce verified artifacts`);assert.equal(f.calls.filter(c=>c.kind==='train').length,1);
  });
});
test('FAKE unsolicited depth in an RGB-only report is refused',async t=>{
  const f=fixture(t,{mutateReport:r=>{r.depthWeight=WEIGHT;r.depthMetrics={units:'m',representation:'expected-camera-z',weight:WEIGHT,cudaParityQualified:false};}}),job=f.service.start(RUN,{iterations:2,experimental:true}),result=await finish(f,job.id);
  assertFailed(result);assert.match(result.error,/unexpectedly enabled depth/);assert.equal(f.exportCalls.length,0);
});

// Heldout values are synthetic report fixtures, not measured GPU results.
function heldoutDepth() {
  const row=(frame,psnr_db,ssim,depth_rmse_m,matched)=>({frame,psnr_db,ssim,depth_rmse_m,depth_matched_pixels:matched,depth_target_valid_pixels:100,depth_coverage:matched/100});
  return {heldoutBefore:[row('heldout-a',20,.5,.25,50),row('heldout-b',22,.75,.75,75)],
    heldoutAfter:[row('heldout-b',23,.875,.375,100),row('heldout-a',21,.625,.125,75)]};
}
const EXPECTED_QUALITY={sameCameras:true,cameraCount:2,psnrDb:{before:21,after:22,delta:1},ssim:{before:.625,after:.75,delta:.125},depthRmseM:{before:.5,after:.25,delta:-.25},depthCoverage:{before:.625,after:.875,delta:.25}};
async function qualityFixture(t,mutate=()=>{}) {
  const f=fixture(t,{mutateReport:r=>{Object.assign(r,heldoutDepth());mutate(r);}}),job=f.service.start(RUN,OPTIONS),result=await finish(f,job.id);
  assert.equal(result.status,'experimental-complete',result.error);assert.equal(result.artifactVerified,true);return {f,job,result};
}
test('FAKE recorded-depth quality averages the same heldout cameras despite reordered rows; UI reports metres, coverage and no CUDA qualification',async t=>{
  const {f,job,result}=await qualityFixture(t),q=result.qualitySummary;
  assert.deepEqual(q,EXPECTED_QUALITY);
  const text=formatAppleTrainingQuality(q);assert.match(text,/same 2 cameras/i);assert.match(text,/recorded-depth RMSE/i);
  assert.match(text,/0\.5000.*0\.2500.*m/);assert.match(text,/-0\.2500/);assert.match(text,/62\.5%.*87\.5%/);assert.match(text,/not CUDA parity qualification/i);
  assert.equal(result.productionTraining,false);assert.equal(result.fullTrainingParity,false);
  const record=JSON.parse(fs.readFileSync(path.join(f.work,'apple-training',job.id,'job.json')));assert.deepEqual(record.job.qualitySummary,q);
});
test('FAKE null/zero-overlap or partial depth measurements stay unavailable rather than becoming zero RMSE',async t=>{
  const cases={
    'nullable zero overlap':row=>{row.depth_rmse_m=null;row.depth_matched_pixels=0;row.depth_coverage=0;},
    'misleading zero RMSE without overlap':row=>{row.depth_rmse_m=0;row.depth_matched_pixels=0;row.depth_coverage=0;},
    'one camera lacks RMSE':row=>{delete row.depth_rmse_m;},
    'one camera lacks coverage':row=>{delete row.depth_coverage;},
    'one camera has null coverage':row=>{row.depth_coverage=null;},
    'negative RMSE':row=>{row.depth_rmse_m=-.1;},
    'string RMSE':row=>{row.depth_rmse_m='0.2';},
    'nonfinite RMSE serialized null':row=>{row.depth_rmse_m=Infinity;},
    'coverage exceeds one':row=>{row.depth_coverage=1.1;},
    'coverage is a string':row=>{row.depth_coverage='0.5';},
    'negative coverage':row=>{row.depth_coverage=-.1;},
    'no matched pixels':row=>{row.depth_matched_pixels=0;},
    'no valid target pixels':row=>{row.depth_target_valid_pixels=0;},
    'matched exceeds valid target':row=>{row.depth_matched_pixels=101;},
    'fractional matched count':row=>{row.depth_matched_pixels=50.5;row.depth_coverage=.505;},
    'coverage disagrees with counts':row=>{row.depth_coverage=.25;},
  };
  for(const [name,mutate] of Object.entries(cases))await t.test(name,async t=>{
    const {result}=await qualityFixture(t,r=>mutate(r.heldoutBefore[0])),q=result.qualitySummary;
    assert.ok(q,'valid comparable RGB metrics remain available');assert.deepEqual(q.psnrDb,EXPECTED_QUALITY.psnrDb);
    assert.ok(q.depthRmseM==null,`${name} must not yield recorded-depth RMSE`);assert.ok(q.depthCoverage==null,`${name} must not yield comparable recorded-depth coverage`);
    const text=formatAppleTrainingQuality(q);assert.match(text,/Mean PSNR/);assert.doesNotMatch(text,/Recorded-depth RMSE|valid-surface coverage/i);
  });
  const {result}=await qualityFixture(t,r=>{r.heldoutAfter[0].depth_rmse_m=null;r.heldoutAfter[0].depth_matched_pixels=0;r.heldoutAfter[0].depth_coverage=0;});
  assert.ok(result.qualitySummary.depthRmseM==null,'after-only zero overlap must also stay unavailable');
});
test('FAKE depth quality requires the complete same unique heldout camera set; it never compares a convenient intersection',async t=>{
  const cases={
    'different frame with same row count':r=>{r.heldoutAfter[0].frame='different-camera';},
    'missing after camera':r=>{r.heldoutAfter.pop();},
    'duplicate before camera':r=>{r.heldoutBefore[1].frame=r.heldoutBefore[0].frame;},
    'duplicate after camera':r=>{r.heldoutAfter[1].frame=r.heldoutAfter[0].frame;},
    'empty heldout sets':r=>{r.heldoutBefore=[];r.heldoutAfter=[];},
    'missing after measurements':r=>{delete r.heldoutAfter;},
  };
  for(const [name,mutate] of Object.entries(cases))await t.test(name,async t=>{
    const {result}=await qualityFixture(t,mutate);assert.equal(result.qualitySummary,null);
    const text=formatAppleTrainingQuality(result.qualitySummary);assert.match(text,/unavailable/i);assert.doesNotMatch(text,/Recorded-depth RMSE|valid-surface coverage/i);
  });
});
test('FAKE zero RMSE is valid only with measured overlap; missing depth rows leave legacy RGB summary intact',async t=>{
  const perfect=await qualityFixture(t,r=>{for(const row of [...r.heldoutBefore,...r.heldoutAfter])row.depth_rmse_m=0;});
  assert.deepEqual(perfect.result.qualitySummary.depthRmseM,{before:0,after:0,delta:0});assert.match(formatAppleTrainingQuality(perfect.result.qualitySummary),/Recorded-depth RMSE: 0\.0000.*0\.0000/);
  const legacy=await qualityFixture(t,r=>{for(const row of [...r.heldoutBefore,...r.heldoutAfter])for(const key of Object.keys(row))if(key.startsWith('depth_'))delete row[key];});
  const {depthRmseM,depthCoverage,...rgb}=EXPECTED_QUALITY;assert.deepEqual(legacy.result.qualitySummary,rgb);assert.doesNotMatch(formatAppleTrainingQuality(legacy.result.qualitySummary),/Recorded-depth RMSE/i);
});
test('UI formatter refuses malformed or noncomparable recorded-depth summaries without inventing overlap',()=>{
  for(const change of [q=>{q.depthRmseM=null;},q=>{q.depthCoverage=null;},q=>{q.depthCoverage={before:0,after:0,delta:0};},q=>{q.depthCoverage={before:.5,after:1.5,delta:1};},q=>{q.depthRmseM={before:-1,after:0,delta:1};},q=>{q.depthRmseM.delta=99;},q=>{q.depthCoverage.delta=99;},q=>{q.depthRmseM.before=NaN;}]) {
    const q=structuredClone(EXPECTED_QUALITY);change(q);const text=formatAppleTrainingQuality(q);assert.match(text,/Mean PSNR/);assert.doesNotMatch(text,/Recorded-depth RMSE|valid-surface coverage/i);
  }
  const q=structuredClone(EXPECTED_QUALITY);q.sameCameras=false;const text=formatAppleTrainingQuality(q);assert.match(text,/unavailable/i);assert.doesNotMatch(text,/Recorded-depth RMSE/i);
});

test('FAKE manifest authentication rejects invalid sensor claims and mismatched model/image/depth bytes before prep',async t=>{
  const rewriteDepth=(m,args,value)=>{const file=path.join(args.outDir,m.frames[0].depth),bytes=fs.readFileSync(file);bytes.writeFloatLE(value,4);fs.writeFileSync(file,bytes);m.frames[0].sha256=sha(bytes);};
  const cases={
    'wrong kind':m=>{m.kind='relative-model-depth';},
    'relative units':m=>{m.units='relative';},
    'ray depth':m=>{m.representation='ray-distance';},
    'unverified registration':m=>{m.registrationVerified=false;},
    'wrong registration target':m=>{m.registeredTo='depth';},
    'missing source proof':m=>{delete m.source;},
    'learned source':m=>{m.source.type='model';},
    'unaudited registration':m=>{m.source.registration.status='assumed';},
    'wrong model hash':m=>{m.modelSha256['images.bin']='b'.repeat(64);},
    'wrong image hash':m=>{m.frames[0].colorSha256='b'.repeat(64);},
    'wrong depth hash':m=>{m.frames[0].sha256='b'.repeat(64);},
    'nonfinite depth with matching hash':(m,args)=>rewriteDepth(m,args,Infinity),
    'negative depth with matching hash':(m,args)=>rewriteDepth(m,args,-1),
    'false validity count':m=>{m.frames[0].validPixels=4;},
    'rounded numeric timestamp':m=>{m.frames[0].sourceTimestampNs=1779909273577651739;},
    'duplicate frame':m=>{m.frames.push({...m.frames[0]});},
    'depth path traversal':m=>{m.frames[0].depth='../seed.ply';},
  };
  for(const [name,mutateExport] of Object.entries(cases))await t.test(name,async t=>{
    const f=fixture(t,{mutateExport}),job=f.service.start(RUN,OPTIONS),result=await finish(f,job.id);assertFailed(result);assertNoPrep(f);assert.equal(result.depthSource,undefined);
  });
});
test('FAKE preparation cannot replace provenance, timestamps, per-frame hashes or omit depth records',async t=>{
  const cases={
    'changed provenance':p=>{p.depth.provenance.auditId='unrelated-audit';},
    'changed timestamp':p=>{p.frames[0].depth_source_timestamp_ns='1779909273577651740';},
    'missing payload hash':p=>{delete p.frames[0].depth_sha256;},
    'wrong valid pixel count':p=>{p.frames[0].depth_valid_pixels=4;},
    'escaped payload':p=>{p.frames[0].depth='../seed.ply';},
    'missing depth frame':p=>{p.frames=[];},
  };
  for(const [name,mutatePrepared] of Object.entries(cases))await t.test(name,async t=>{
    const f=fixture(t,{mutatePrepared}),job=f.service.start(RUN,OPTIONS),result=await finish(f,job.id);assertFailed(result);assertNoTrain(f);
  });
});
test('FAKE mutation of authenticated sources or prepared inputs during training revokes completion, even with restored mtime',async t=>{
  for(const target of ['manifest','source-depth','source-color','source-model','prepared-manifest','prepared-depth'])await t.test(target,async t=>{
    const f=fixture(t);f.duringTrain=call=>{
      const files={manifest:f.exportManifest,'source-depth':path.join(path.dirname(f.exportManifest),'0001.depth32'),'source-color':path.join(f.dataset,'images/0001.png'),'source-model':path.join(f.dataset,'sparse/0/cameras.bin'),'prepared-manifest':call.arg('--dataset'),'prepared-depth':path.join(path.dirname(call.arg('--dataset')),'0000.depth32')};
      const file=files[target],stat=fs.statSync(file),bytes=fs.readFileSync(file);
      if(target.endsWith('manifest'))fs.appendFileSync(file,' ');else {bytes[0]^=1;fs.writeFileSync(file,bytes);}
      fs.utimesSync(file,stat.atime,stat.mtime);
    };
    const job=f.service.start(RUN,OPTIONS),result=await finish(f,job.id);assertFailed(result);assert.match(result.error,/changed during preparation or training/);assert.equal(f.calls.filter(c=>c.kind==='train').length,1);
  });
});
test('FAKE depth completion restores authenticated provenance and rejects source tampering without invoking any child',async t=>{
  const {f,job,result}=await qualityFixture(t);await f.service.dispose();const count=f.calls.length;f.service=f.createService();
  const restored=f.service.get(job.id);assert.equal(restored.status,'experimental-complete',restored.error);assert.deepEqual(restored.depthSource,result.depthSource);assert.deepEqual(restored.qualitySummary,result.qualitySummary);assert.equal(f.calls.length,count);
  fs.appendFileSync(f.exportManifest,' ');assertFailed(f.service.get(job.id),'polling must revoke changed provenance');
  // Fresh completion, then change a persisted depth payload before restoration.
  const g=fixture(t),next=g.service.start(RUN,OPTIONS);await finish(g,next.id);await g.service.dispose();const spawned=g.calls.length;
  const raw=path.join(path.dirname(g.exportManifest),'0001.depth32');fs.appendFileSync(raw,'x');g.service=g.createService();
  assertFailed(g.service.get(next.id));assert.match(g.service.get(next.id).error,/Restoration failed/);assert.equal(g.calls.length,spawned);
});
test('FAKE fp32 depth weights stay accepted while zero cannot masquerade as a tiny requested weight',async t=>{
  const f=fixture(t,{mutateReport:r=>{r.depthWeight=Math.fround(.1);r.depthMetrics.weight=Math.fround(.1);}}),job=f.service.start(RUN,{...OPTIONS,depthWeight:.1});assert.equal((await finish(f,job.id)).status,'experimental-complete');
  const g=fixture(t,{mutateReport:r=>{r.depthWeight=0;r.depthMetrics.weight=0;}}),next=g.service.start(RUN,{...OPTIONS,depthWeight:1e-8});assertFailed(await finish(g,next.id));
});
test('FAKE restoration independently revalidates depth source proof, prepared linkage and both report weights',async t=>{
  for(const scenario of ['missing-source-proof','wrong-source-proof','wrong-prepared-link','unverified-prepared-registration','wrong-report-weight','wrong-metric-weight'])await t.test(scenario,async t=>{
    const f=fixture(t),job=f.service.start(RUN,OPTIONS);assert.equal((await finish(f,job.id)).status,'experimental-complete');await f.service.dispose();
    const dir=path.join(f.work,'apple-training',job.id),savedFile=path.join(dir,'job.json'),saved=JSON.parse(fs.readFileSync(savedFile));
    const reportFile=path.join(dir,'output/report.json'),report=JSON.parse(fs.readFileSync(reportFile)),preparedFile=path.join(dir,'prepared/dataset.json');
    if(scenario==='missing-source-proof')delete saved.job.depthSource;
    if(scenario==='wrong-source-proof')saved.job.depthSource.sha256='b'.repeat(64);
    if(scenario==='wrong-prepared-link'||scenario==='unverified-prepared-registration'){
      const prepared=JSON.parse(fs.readFileSync(preparedFile));
      if(scenario==='wrong-prepared-link')prepared.depth.manifestSha256='b'.repeat(64);else prepared.depth.registrationVerified=false;
      fs.writeFileSync(preparedFile,JSON.stringify(prepared));report.datasetId=hashFile(preparedFile);
    }
    if(scenario==='wrong-report-weight')report.depthWeight=.5;
    if(scenario==='wrong-metric-weight')report.depthMetrics.weight=.5;
    // Re-pin outer report metadata: refusal must come from the semantic linkage,
    // not merely a changed report-file hash detected before the depth checks.
    fs.writeFileSync(reportFile,JSON.stringify(report));saved.job.artifacts.report.bytes=fs.statSync(reportFile).size;saved.job.artifacts.report.sha256=hashFile(reportFile);
    fs.writeFileSync(savedFile,JSON.stringify(saved));const count=f.calls.length;f.service=f.createService();
    const result=f.service.get(job.id);assertFailed(result);assert.match(result.error,/Restoration failed/);assert.equal(f.calls.length,count);
  });
});
