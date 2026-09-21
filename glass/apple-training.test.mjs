import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {EventEmitter} from 'node:events';
import {PassThrough} from 'node:stream';
import {execFileSync} from 'node:child_process';
import {createAppleTraining} from './apple-training.mjs';
import {createAppleTrainingController,mountAppleTraining,formatAppleTrainingQuality} from './apple-training-ui.js';

// FAKE-child tests copy a synthetic PLY. They test orchestration, NEVER GPU training.
const digest=b=>createHash('sha256').update(b).digest('hex');
const cap={schemaVersion:1,backend:'apple-vulkan-experimental',pinnedRevision:'02f40876803a2cfb78c9602be2dc05a4e433280f',buildIdentity:'a'.repeat(64),experimentalTraining:true,productionTraining:false,fullTrainingParity:false,cudaRuntimeRequired:false,strategies:['fixed-count'],losses:['l1','l2','l1-ssim']};
const refineCap={...cap,strategies:['fixed-count','gradient-refine'],checkpointFormat:'apple-fp32-v1',refinementCheckpointFormat:'apple-fp32-v2',maxRefinementGaussians:2000000};
const names=['x','y','z','f_dc_0','f_dc_1','f_dc_2','opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3'];
function gaussian(count=1){const header=Buffer.from(`ply\nformat binary_little_endian 1.0\ncomment FAKE test fixture; not GPU output\nelement vertex ${count}\n`+names.map(n=>`property float ${n}\n`).join('')+'end_header\n');const body=Buffer.alloc(count*names.length*4);for(let i=0;i<count;i++)body.writeFloatLE(1,(i*names.length+names.indexOf('rot_0'))*4);return Buffer.concat([header,body])}
const wait=async predicate=>{const deadline=Date.now()+3000;while(!predicate()){if(Date.now()>deadline)throw Error('Test wait timed out');await new Promise(r=>setTimeout(r,2))}};
const finish=async(f,id)=>{await wait(()=>['failed','cancelled','experimental-complete'].includes(f.service.get(id).status));return f.service.get(id)};
function fixture(t,config={}) {
  const base=fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(),'apple-training-FAKE-'))),work=path.join(base,'work'),root=path.join(base,'run'),dataset=path.join(base,'site');
  for(const dir of [work,path.join(root,'artifacts'),path.join(dataset,'sparse/0'),path.join(dataset,'images')])fs.mkdirSync(dir,{recursive:true});
  const bin=path.join(base,'fake-native'),python=path.join(base,'fake-python'),script=path.join(base,'trusted-prep.py');
  for(const p of [bin,python,script])fs.writeFileSync(p,'FAKE fixture only',{mode:0o700});
  if(config.venvPython){const target=path.join(base,'base-python');fs.renameSync(python,target);fs.symlinkSync(target,python);fs.writeFileSync(path.join(base,'pyvenv.cfg'),'include-system-site-packages = false\n')}
  for(const n of ['cameras.bin','images.bin'])fs.writeFileSync(path.join(dataset,'sparse/0',n),'FAKE-COLMAP');
  fs.writeFileSync(path.join(dataset,'images/0001.png'),'FAKE image bytes; source identity test only');
  const seedCount=config.seedCount??1,seed=path.join(root,'artifacts/seed.ply');fs.writeFileSync(seed,gaussian(seedCount));
  const splat={path:'seed.ply',bytes:fs.statSync(seed).size,sha256:digest(fs.readFileSync(seed))};
  const report={status:'success',exitCode:0,sourceDataset:dataset,finalGaussians:seedCount,artifacts:[splat]};
  const f={base,work,root,dataset,seed,splat,report,calls:[],kills:[],validations:0,cap:{...cap},...config};
  if(config.runtimeInventory||config.startupLibraries){
    const renderer=path.join(base,'renderer'),training=path.join(base,'training');fs.mkdirSync(renderer);fs.mkdirSync(training);
    for(const dir of [renderer,training])fs.writeFileSync(path.join(dir,'synthetic.spv'),Buffer.alloc(20,4));
    f.runtimeShader=path.join(training,'synthetic.spv');f.cap={...f.cap,runtimeFileInventory:'apple-runtime-files-v1'};
    f.runtimeDescriptor={schema:'apple-runtime-files-v1',pinnedRevision:cap.pinnedRevision,buildIdentity:f.cap.buildIdentity,
      scope:'executable-and-declared-shaders',gpuInitialized:false,runtimeAttested:false,resumeAuthorized:false,
      roots:{executable:base,renderer,training},files:[{kind:'executable',root:'executable',relative:'fake-native',bytes:fs.statSync(bin).size},
        ...['renderer','training'].map(root=>({kind:'shader',root,relative:'synthetic.spv',bytes:20}))],
      unobserved:['dynamic-libraries','Vulkan-driver-and-OS','exclusive-writer-lease']};
    if(config.startupLibraries){
      const lib=path.join(base,'lib');fs.mkdirSync(lib);f.runtimeLibrary=path.join(lib,'synthetic.dylib');
      fs.writeFileSync(f.runtimeLibrary,Buffer.alloc(64,9));
      f.runtimeLibraryAlias=path.join(base,'current.dylib');fs.symlinkSync(f.runtimeLibrary,f.runtimeLibraryAlias);
      f.runtimeDescriptor.startupLibraries={schema:'apple-startup-libraries-v1',phase:'pre-gpu',loadedImageBytesHashed:false,
        images:[{kind:'system-image',loadedPath:'/usr/lib/libSystem.B.dylib',uuid:'1'.repeat(32)},
          {kind:'file',loadedPath:f.runtimeLibraryAlias,uuid:'2'.repeat(32),file:{root:lib,relative:'synthetic.dylib',bytes:64}}],
        unobserved:['system-shared-cache-bytes','late-loaded-libraries','loaded-image-versus-file-equality']};
    }
  }
  f.validate=async id=>{f.validations++;assert.equal(id,'approved-run');if(f.validationWait)await f.validationWait;if(f.validationError)throw Error(f.validationError);return {root,report:f.report,splat:f.splat}};
  function spawnImpl(binary,args,options) {
    const kind=args.includes('--capabilities')?'capabilities':args.includes('--runtime-files-json')?'inventory':args.includes('--experimental')?'train':'prep';
    if(f.throwSpawn===kind)throw Object.assign(Error('fake failure'),{code:'EACCES'});
    const child=new EventEmitter();child.pid=900000+f.calls.length;child.stdout=new PassThrough();child.stderr=new PassThrough();
    const arg=n=>args.includes(n)?args[args.indexOf(n)+1]:undefined,call={kind,binary,args,options,child,arg};f.calls.push(call);
    call.exit=(code=0,signal=null)=>{if(call.closed)return;call.closed=true;child.stdout.end();child.stderr.end();child.emit('exit',code,signal);child.emit('close',code,signal)};
    call.cancelled=()=>{const output=arg('--output');fs.mkdirSync(output,{recursive:true});fs.writeFileSync(path.join(output,'report.json'),JSON.stringify({status:'cancelled',checkpoint:'state.lfapple',iteration:1,...f.cancelReportPatch}));fs.writeFileSync(path.join(output,'state.lfapple'),'LFVKCP01FAKE-checkpoint');call.exit(130)};
    call.complete=()=>{
      const output=arg('--output');fs.mkdirSync(output);const out=path.join(output,'trained.ply');
      // Synthetic/copy-only FAKE: artifact acceptance checks, no native/GPU claim.
      if(f.finalCount!==undefined)fs.writeFileSync(out,gaussian(f.finalCount));else fs.copyFileSync(arg('--seed-ply'),out);
      const strategy=arg('--strategy')??'fixed-count',final=f.finalCount??seedCount,changed=final!==seedCount;
      const refinement=strategy==='gradient-refine'?{maxGaussians:Number(arg('--max-gaussians')),refineEvery:Number(arg('--refine-every')),growFraction:Math.fround(Number(arg('--grow-fraction'))),gradientThreshold:Math.fround(Number(arg('--gradient-threshold'))),pruneOpacity:Math.fround(Number(arg('--prune-opacity'))),selection:'max-normalized-screen-gradient-topk-stable-ties',split:'pinned-long-axis'}:null;
      const value={status:'experimental-complete',artifactVerified:true,fullParity:false,strategy,loss:arg('--loss')??'l1',iteration:Number(arg('--iterations')),initialGaussians:seedCount,gaussians:final,refinement,refinementWindows:refinement?Math.floor(Number(arg('--iterations'))/refinement.refineEvery):0,totalSplit:Math.max(0,final-seedCount),totalPruned:Math.max(0,seedCount-final),topologyChanges:changed?1:0,topologyEvents:changed?[{stage:'refine',iteration:refinement?.refineEvery,before:seedCount,after:final,split:Math.max(0,final-seedCount),pruned:Math.max(0,seedCount-final)}]:[],topologyEventsTruncated:false,buildIdentity:f.cap.buildIdentity,datasetId:digest(fs.readFileSync(arg('--dataset'))),fake:true,...f.reportPatch};
      fs.writeFileSync(path.join(output,'report.json'),JSON.stringify(value));
      fs.writeFileSync(path.join(output,'state.lfapple'),'LFVKCP01FAKE-checkpoint');
      f.beforeClose?.(call,out);call.exit(f.trainExit??0);
    };
    queueMicrotask(()=>{
      child.emit('spawn');
      if(f.errorSpawn===kind){child.pid=undefined;child.emit('error',Object.assign(Error('fake spawn'),{code:'ENOENT'}));return}
      if(kind==='capabilities'){child.stdout.write(f.badCapabilities??JSON.stringify(f.cap));call.exit(f.capExit??0)}
      else if(kind==='inventory'){child.stdout.write(f.badInventory??JSON.stringify(f.runtimeDescriptor));call.exit(f.inventoryExit??0)}
      else if(kind==='prep'){
        if(f.holdPrep)return;
        if(f.prepExit){call.exit(f.prepExit);return}
        fs.mkdirSync(args[2]);fs.writeFileSync(path.join(args[2],'dataset.json'),JSON.stringify({schema_version:1,kind:'lichtfeld-apple-experimental-rgb',source:dataset,frames:[{split:'train'}],fake:true}));
        f.afterPrep?.(call);call.exit();
      }else {
        child.stdout.write('{"stage":"train","iteration":1,');child.stdout.write('"total":20,"loss":0.25,"gaussians":1}\n');
        if(!f.holdTrain)call.complete();
      }
    });return child;
  }
  const killImpl=(pid,signal)=>{f.kills.push({pid,signal});const call=f.calls.find(c=>c.child.pid===-pid);if(!call||call.closed)return;
    if(signal==='SIGINT'&&f.ignoreINT)return;
    queueMicrotask(()=>call.kind==='train'&&signal==='SIGINT'?call.cancelled():call.exit(null,signal));};
  f.createService=()=>createAppleTraining({workRoot:work,validatedTraining:f.validate,binaryPath:bin,pythonPath:python,prepareScriptPath:script,platform:'darwin',spawnImpl,killImpl,cancelGraceMs:15,...f.options});f.service=f.createService();
  t.after(async()=>{await f.service.dispose();await new Promise(r=>setImmediate(r));fs.rmSync(base,{recursive:true,force:true})});return f;
}

test('FAKE capabilities are read from JSON; incompatible/non-JSON/non-Mac fail closed',async t=>{
  const f=fixture(t);assert.deepEqual(await f.service.capabilities(),{...cap,budgetMiB:24576,bufferBudgetBytes:24576*1024*1024,maxGaussiansLimit:2000000,available:true,reason:null});assert.equal(f.calls.length,1);
  for(const config of [{badCapabilities:'not JSON'},{cap:{...cap,fullTrainingParity:true}},{capExit:2},{options:{platform:'linux'}}])await t.test(JSON.stringify(config),async t=>{const f=fixture(t,config);assert.equal((await f.service.capabilities()).available,false);assert.equal(f.calls.filter(c=>c.kind==='train').length,0)});
});
test('FAKE venv-like executable symlink is validated without replacing its invocation path',async t=>{
  const f=fixture(t,{venvPython:true}),job=f.service.start('approved-run',{iterations:1,experimental:true});
  assert.equal((await finish(f,job.id)).status,'experimental-complete');
  const prep=f.calls.find(c=>c.kind==='prep');assert.equal(prep.binary,path.join(f.base,'fake-python'));assert.notEqual(prep.binary,fs.realpathSync(prep.binary));
});
test('FAKE effective capability budget matches the native argument, including a lower trusted override',async t=>{
  for(const options of [{},{budgetMiB:undefined},{budgetMiB:512}])await t.test(String(options.budgetMiB??'default'),async t=>{
    const f=fixture(t,{options,cap:{...cap,bufferBudgetBytes:24576*1024*1024}}),expected=options.budgetMiB??24576;
    const capabilities=await f.service.capabilities();assert.equal(capabilities.budgetMiB,expected);assert.equal(capabilities.bufferBudgetBytes,expected*1024*1024);
    const job=f.service.start('approved-run',{iterations:1,experimental:true});assert.equal((await finish(f,job.id)).status,'experimental-complete');
    assert.equal(f.calls.find(c=>c.kind==='train').arg('--budget-mib'),String(expected));
  });
  const unavailable=fixture(t,{badCapabilities:'invalid',options:{budgetMiB:1024}});assert.equal((await unavailable.service.capabilities()).budgetMiB,1024);
});
const prepPython=path.join(os.homedir(),'.venvs/vggt312a/bin/python');
test('LIVE venv interpreter imports Pillow with the sidecar environment; training remains FAKE',{skip:!fs.existsSync(prepPython)},async t=>{
  const f=fixture(t,{options:{pythonPath:prepPython}}),job=f.service.start('approved-run',{iterations:1,experimental:true});
  assert.equal((await finish(f,job.id)).status,'experimental-complete');const prep=f.calls.find(c=>c.kind==='prep');
  const result=JSON.parse(execFileSync(prep.binary,['-c','import json,sys,PIL; print(json.dumps({"prefix":sys.prefix,"pillow":PIL.__version__}))'],{env:prep.options.env,timeout:5000,encoding:'utf8'}));
  assert.equal(fs.realpathSync(result.prefix),fs.realpathSync(path.dirname(path.dirname(prepPython))));assert.ok(result.pillow);t.diagnostic(`Actual configured venv imported Pillow ${result.pillow}; no native training executed`);
});
test('FAKE successful job uses only approved inputs, new outputs, local pinned arguments and clean environment',async t=>{
  const f=fixture(t),before=fs.readFileSync(f.seed),job=f.service.start('approved-run',{iterations:20,experimental:true});
  assert.throws(()=>f.service.start('approved-run',{iterations:1,experimental:true}),e=>e.statusCode===409);
  const result=await finish(f,job.id);assert.equal(result.status,'experimental-complete');assert.equal(result.artifactVerified,true);assert.equal(result.fullTrainingParity,false);assert.equal(result.productionTraining,false);assert.equal(f.validations,3);
  const prep=f.calls.find(c=>c.kind==='prep'),train=f.calls.find(c=>c.kind==='train');
  assert.equal(prep.args[1],f.dataset);assert.deepEqual(prep.args.slice(3),['--max-width','512','--max-frames','0']);
  assert.deepEqual(train.args.filter(s=>s.startsWith('--')),['--experimental','--dataset','--seed-ply','--output','--iterations','--budget-mib','--loss']);assert.equal(train.arg('--loss'),'l1');
  assert.notEqual(train.arg('--seed-ply'),f.seed);assert.deepEqual(fs.readFileSync(f.seed),before);assert.equal(train.options.detached,true);assert.equal(train.options.shell,false);
  assert.deepEqual(Object.keys(train.options.env).sort(),['LANG','PATH','PYTHONDONTWRITEBYTECODE','PYTHONNOUSERSITE']);
  assert.equal(result.artifacts.trainedPLY.sha256,digest(before));assert.equal(result.artifacts.trainedPLY.verified,true);assert.equal(result.progress.iteration,20);assert.ok(result.artifacts.report.url.endsWith('?artifact=report'));
  // Rewrites after publication revoke artifacts on get(), including same-size edits.
  fs.writeFileSync(result.artifacts.trainedPLY.path,Buffer.alloc(before.length));assert.equal(f.service.get(job.id).status,'failed');assert.equal(f.service.get(job.id).artifacts,undefined);
});
test('FAKE request validation rejects paths, extra switches, missing opt-in and out-of-range iterations before spawn',t=>{
  const f=fixture(t);
  for(const options of [{iterations:0,experimental:true},{iterations:1001,experimental:true},{iterations:1.5,experimental:true},{iterations:'20',experimental:true},{iterations:20},{iterations:20,experimental:true,dataset:'/tmp/arbitrary'},{iterations:20,experimental:true,binaryPath:'/tmp/bin'},null])assert.throws(()=>f.service.start('approved-run',options));
  assert.throws(()=>f.service.start('../run',{iterations:1,experimental:true}));assert.throws(()=>f.service.get('../../file'));assert.equal(f.calls.length,0);
});
test('FAKE history approval, seed hash and containment must validate before preparation',async t=>{
  for(const scenario of ['reject','hash','outside','report','dataset'])await t.test(scenario,async t=>{
    const f=fixture(t);if(scenario==='reject')f.validationError='Capture changed';if(scenario==='hash')fs.appendFileSync(f.seed,'x');if(scenario==='outside')f.splat.path='../../outside.ply';if(scenario==='report')f.report.status='failed';if(scenario==='dataset')f.report.sourceDataset='relative';
    const job=f.service.start('approved-run',{iterations:1,experimental:true});assert.equal((await finish(f,job.id)).status,'failed');assert.equal(f.calls.some(c=>c.kind==='prep'),false);
  });
});
test('FAKE zero exit is insufficient: report, PLY/header, count, identity and symlinks are verified',async t=>{
  const cases=[{reportPatch:{artifactVerified:false}},{reportPatch:{status:'success'}},{reportPatch:{fullParity:true}},{reportPatch:{iteration:4}},{reportPatch:{gaussians:2}},{reportPatch:{buildIdentity:'b'.repeat(64)}},{reportPatch:{datasetId:'b'.repeat(64)}},{beforeClose:(_,out)=>fs.truncateSync(out,0)},{beforeClose:(_,out)=>fs.writeFileSync(out,'not ply')},{beforeClose:(c,out)=>{fs.unlinkSync(out);fs.symlinkSync(c.arg('--seed-ply'),out)}},{beforeClose:(_,out)=>fs.unlinkSync(path.join(path.dirname(out),'report.json'))},{trainExit:7}];
  for(const [i,config] of cases.entries())await t.test(String(i),async t=>{const f=fixture(t,config),job=f.service.start('approved-run',{iterations:2,experimental:true}),result=await finish(f,job.id);assert.equal(result.status,'failed');assert.equal(result.artifactVerified,false);assert.equal(result.artifacts,undefined)});
});
test('FAKE prep failure or approved camera mutation never launches training',async t=>{
  for(const config of [{prepExit:2},{afterPrep:()=>{}},{throwSpawn:'prep'},{errorSpawn:'prep'}])await t.test(JSON.stringify(config),async t=>{const f=fixture(t,config);if(config.afterPrep)f.afterPrep=()=>fs.appendFileSync(path.join(f.dataset,'sparse/0/cameras.bin'),'changed');const job=f.service.start('approved-run',{iterations:1,experimental:true});assert.equal((await finish(f,job.id)).status,'failed');assert.equal(f.calls.some(c=>c.kind==='train'),false)});
});
test('FAKE source image changes during preparation or training refuse completion',async t=>{
  for(const phase of ['prep','train'])await t.test(phase,async t=>{
    const f=fixture(t), mutate=()=>fs.writeFileSync(path.join(f.dataset,'images/0001.png'),'changed pixels');
    if(phase==='prep')f.afterPrep=mutate;else f.beforeClose=mutate;
    const job=f.service.start('approved-run',{iterations:1,experimental:true});
    const result=await finish(f,job.id);
    assert.equal(result.status,'failed');assert.equal(result.artifactVerified,false);
    assert.equal(result.artifacts,undefined);
    if(phase==='prep')assert.equal(f.calls.some(c=>c.kind==='train'),false);
    const original=JSON.parse(fs.readFileSync(path.join(f.work,'apple-training',job.id,'source-provenance.json')));
    assert.equal(original.resumeAuthorized,false);assert.equal(original.runtimeAttested,false);
    assert.equal(original.files.find(p=>p.path.endsWith('/0001.png')).sha256,digest('FAKE image bytes; source identity test only'));
  });
});
test('FAKE original source observation survives restart and changed provenance refuses',async t=>{
  const f=fixture(t),job=f.service.start('approved-run',{iterations:1,experimental:true}),result=await finish(f,job.id);
  assert.equal(result.status,'experimental-complete');const descriptor=result.sourceProvenance;
  assert.equal(descriptor.resumeAuthorized,false);assert.equal(descriptor.runtimeAttested,false);
  await reopen(f);assert.deepEqual(f.service.get(job.id).sourceProvenance,descriptor);
  await f.service.dispose();fs.appendFileSync(descriptor.path,' ');await reopen(f);
  assert.equal(f.service.get(job.id).status,'failed');assert.match(f.service.get(job.id).error,/provenance record changed/);
});
test('FAKE original runtime observation is persisted and restored without granting resume',async t=>{
  const f=fixture(t,{runtimeInventory:true}),job=f.service.start('approved-run',{iterations:1,experimental:true}),result=await finish(f,job.id);
  assert.equal(result.status,'experimental-complete');const descriptor=result.runtimeProvenance;
  assert.equal(descriptor.resumeAuthorized,false);assert.equal(descriptor.runtimeAttested,false);
  const record=JSON.parse(fs.readFileSync(descriptor.path));assert.equal(record.inventories.length,3);
  assert.equal(record.inventories.find(x=>x.key==='training').files[0].sha256,digest(Buffer.alloc(20,4)));
  await reopen(f);assert.deepEqual(f.service.get(job.id).runtimeProvenance,descriptor);
  await f.service.dispose();fs.appendFileSync(descriptor.path,' ');await reopen(f);
  assert.equal(f.service.get(job.id).status,'failed');assert.match(f.service.get(job.id).error,/runtime provenance record changed/);
});
test('FAKE shader mutation during preparation or training rejects artifacts',async t=>{
  for(const phase of ['prep','train'])await t.test(phase,async t=>{
    const f=fixture(t,{runtimeInventory:true}),mutate=()=>fs.writeFileSync(f.runtimeShader,Buffer.alloc(20,9));
    if(phase==='prep')f.afterPrep=mutate;else f.beforeClose=mutate;
    const job=f.service.start('approved-run',{iterations:1,experimental:true}),result=await finish(f,job.id);
    assert.equal(result.status,'failed');assert.equal(result.artifacts,undefined);
    if(phase==='prep')assert.equal(f.calls.some(c=>c.kind==='train'),false);
  });
});
test('FAKE cancelled checkpoint is withheld if its runtime changed',async t=>{
  const f=fixture(t,{runtimeInventory:true,holdTrain:true}),job=f.service.start('approved-run',{iterations:1000,experimental:true});
  await wait(()=>f.calls.some(c=>c.kind==='train'));fs.writeFileSync(f.runtimeShader,Buffer.alloc(20,9));f.service.cancel(job.id);
  const result=await finish(f,job.id);assert.equal(result.status,'cancelled');assert.equal(result.artifacts,undefined);assert.ok(result.error);
});
test('FAKE startup library observations persist as historical evidence through service restart',async t=>{
  const f=fixture(t,{startupLibraries:true}),job=f.service.start('approved-run',{iterations:1,experimental:true});
  const result=await finish(f,job.id);assert.equal(result.status,'experimental-complete');
  const descriptor=result.runtimeProvenance,record=JSON.parse(fs.readFileSync(descriptor.path));
  assert.equal(record.inventories.length,4);
  assert.equal(record.inventories.find(x=>x.key==='library1').files[0].sha256,digest(Buffer.alloc(64,9)));
  assert.equal(record.declaration.startupLibraries.loadedImageBytesHashed,false);
  assert.equal(descriptor.runtimeAttested,false);assert.equal(descriptor.resumeAuthorized,false);
  // Restart authenticates the original observation; it does not authorize this changed runtime.
  fs.writeFileSync(f.runtimeLibrary,Buffer.alloc(64,8));await reopen(f);
  assert.equal(f.service.get(job.id).status,'experimental-complete');
  assert.deepEqual(f.service.get(job.id).runtimeProvenance,descriptor);
  assert.equal(f.calls.filter(c=>c.kind==='train').length,1);
});
test('FAKE startup library changes during preparation or training withhold completion',async t=>{
  for(const phase of ['prep','train'])for(const mode of ['rewrite','retarget'])await t.test(phase+' '+mode,async t=>{
    const f=fixture(t,{startupLibraries:true}),mutate=()=>{
      if(mode==='rewrite')fs.writeFileSync(f.runtimeLibrary,Buffer.alloc(64,9));
      else{fs.copyFileSync(f.runtimeLibrary,f.runtimeLibrary+'.new');fs.unlinkSync(f.runtimeLibraryAlias);fs.symlinkSync(f.runtimeLibrary+'.new',f.runtimeLibraryAlias);}
    };
    if(phase==='prep')f.afterPrep=mutate;else f.beforeClose=mutate;
    const job=f.service.start('approved-run',{iterations:1,experimental:true}),result=await finish(f,job.id);
    assert.equal(result.status,'failed');assert.equal(result.artifactVerified,false);assert.equal(result.artifacts,undefined);
    assert.ok(result.error);if(phase==='prep')assert.equal(f.calls.some(c=>c.kind==='train'),false);
  });
});
test('FAKE cancelled checkpoint is withheld when a startup dependency changed',async t=>{
  const f=fixture(t,{startupLibraries:true,holdTrain:true}),job=f.service.start('approved-run',{iterations:1000,experimental:true});
  await wait(()=>f.calls.some(c=>c.kind==='train'));fs.writeFileSync(f.runtimeLibrary,Buffer.alloc(64,8));f.service.cancel(job.id);
  const result=await finish(f,job.id);assert.equal(result.status,'cancelled');assert.equal(result.artifacts,undefined);assert.ok(result.error);
});
test('FAKE advertised inventory failures refuse before preparation; legacy binaries retain no runtime proof',async t=>{
  for(const config of [{badInventory:'not json'},{inventoryExit:2},{badInventory:'{}'}])await t.test(JSON.stringify(config),async t=>{
    const f=fixture(t,{runtimeInventory:true,...config}),job=f.service.start('approved-run',{iterations:1,experimental:true});
    assert.equal((await finish(f,job.id)).status,'failed');assert.equal(f.calls.some(c=>c.kind==='prep'),false);
  });
  const legacy=fixture(t),job=legacy.service.start('approved-run',{iterations:1,experimental:true});
  assert.equal((await finish(legacy,job.id)).runtimeProvenance,undefined);
});
test('FAKE cancellation signals the process group and preserves checkpoint only on native exit 130',async t=>{
  const f=fixture(t,{holdTrain:true}),job=f.service.start('approved-run',{iterations:1000,experimental:true});await wait(()=>f.calls.some(c=>c.kind==='train'));
  f.service.cancel(job.id);assert.throws(()=>f.service.start('approved-run',{iterations:1,experimental:true}),e=>e.statusCode===409);
  const result=await finish(f,job.id);assert.equal(result.status,'cancelled');assert.equal(result.exitCode,130);assert.equal(result.artifactVerified,false);assert.equal(result.artifacts.checkpoint.verified,true);assert.equal(result.artifacts.trainedPLY,undefined);
  const child=f.calls.find(c=>c.kind==='train').child;assert.ok(f.kills.some(k=>k.pid===-child.pid&&k.signal==='SIGINT'));
});
test('FAKE two Studio services share real launch ownership through cancellation and child close',async t=>{
  const f=fixture(t,{holdTrain:true,ignoreINT:true}),other=f.createService();t.after(()=>other.dispose());
  const job=f.service.start('approved-run',{iterations:10,experimental:true});await wait(()=>f.calls.some(c=>c.kind==='train'));
  const root=path.join(f.work,'apple-training'),lock=path.join(root,'.apple-training-lease.json'),names=fs.readdirSync(root),calls=f.calls.length;
  assert.equal(JSON.parse(fs.readFileSync(lock)).id,job.id);
  assert.throws(()=>other.start('approved-run',{iterations:1,experimental:true}),e=>e.code==='APPLE_LEASE_BUSY'&&e.statusCode===409);
  assert.deepEqual(fs.readdirSync(root),names);assert.equal(f.calls.length,calls);
  f.service.cancel(job.id);
  assert.throws(()=>other.start('approved-run',{iterations:1,experimental:true}),e=>e.code==='APPLE_LEASE_BUSY');
  assert.equal((await finish(f,job.id)).status,'cancelled');assert.equal(fs.existsSync(lock),false);
  assert.equal(f.calls.find(c=>c.kind==='train').closed,true);
  f.holdTrain=false;const next=other.start('approved-run',{iterations:1,experimental:true});
  await wait(()=>other.get(next.id).status==='experimental-complete');assert.equal(fs.existsSync(lock),false);
});
test('FAKE restoration refuses another live owner without rewriting its history',async t=>{
  const f=fixture(t,{holdTrain:true}),job=f.service.start('approved-run',{iterations:10,experimental:true});await wait(()=>f.calls.some(c=>c.kind==='train'));
  await f.service.persistAll();const file=path.join(f.work,'apple-training',job.id,'job.json'),before=fs.readFileSync(file),calls=f.calls.length;
  const other=f.createService();t.after(()=>other.dispose());
  assert.throws(()=>other.list('approved-run'),e=>e.code==='APPLE_LEASE_BUSY');
  const caps=await other.capabilities();assert.equal(caps.available,false);assert.match(caps.reason,/reservation/);
  assert.deepEqual(fs.readFileSync(file),before);assert.equal(f.calls.length,calls);assert.equal(f.service.get(job.id).status,'training');
  f.service.cancel(job.id);await finish(f,job.id);assert.equal(other.list('approved-run')[0].status,'cancelled');
  await reopen(f);assert.equal(f.service.get(job.id).status,'cancelled');
});
test('FAKE loss of original reservation prevents launch or publication and never deletes the replacement',async t=>{
  for(const phase of ['after-prep','during-train'])await t.test(phase,async t=>{
    const f=fixture(t,{holdTrain:phase==='during-train'}),lock=path.join(f.work,'apple-training','.apple-training-lease.json');
    const replace=()=>{fs.renameSync(lock,lock+'.original');fs.writeFileSync(lock,'FOREIGN reservation',{mode:0o600})};
    if(phase==='after-prep')f.afterPrep=replace;
    const job=f.service.start('approved-run',{iterations:10,experimental:true});
    if(phase==='during-train'){await wait(()=>f.calls.some(c=>c.kind==='train'));replace();}
    const result=await finish(f,job.id);assert.equal(result.status,'failed');assert.equal(result.artifactVerified,false);
    assert.equal(result.artifacts,undefined);assert.equal(result.leaseRecoveryRequired,true);assert.match(result.error,/reservation|lease/i);
    assert.equal(fs.readFileSync(lock,'utf8'),'FOREIGN reservation');
    if(phase==='after-prep')assert.equal(f.calls.some(c=>c.kind==='train'),false);
    else{assert.equal(f.calls.find(c=>c.kind==='train').closed,true);assert.ok(f.kills.some(k=>k.signal==='SIGINT'))}
    assert.throws(()=>f.service.start('approved-run',{iterations:1,experimental:true}),e=>e.code==='APPLE_LEASE_BUSY');
    const other=f.createService();t.after(()=>other.dispose());
    assert.throws(()=>other.start('approved-run',{iterations:1,experimental:true}),e=>e.code==='APPLE_LEASE_BUSY');
    assert.equal((await other.capabilities()).available,false);
  });
});
test('FAKE failed native admission releases ownership; unsafe job-root permissions refuse before child launch',async t=>{
  const f=fixture(t,{badCapabilities:'invalid'}),job=f.service.start('approved-run',{iterations:1,experimental:true});
  assert.equal((await finish(f,job.id)).status,'failed');const root=path.join(f.work,'apple-training');
  assert.equal(fs.existsSync(path.join(root,'.apple-training-lease.json')),false);
  const names=fs.readdirSync(root),calls=f.calls.length;fs.chmodSync(root,0o777);
  assert.throws(()=>f.service.start('approved-run',{iterations:1,experimental:true}),e=>e.code==='APPLE_LEASE_CONFIG');
  assert.deepEqual(fs.readdirSync(root),names);assert.equal(f.calls.length,calls);fs.chmodSync(root,0o700);
});
test('FAKE stuck cancellation escalates to process-group SIGKILL, keeps one slot, and invents no checkpoint',async t=>{
  const f=fixture(t,{holdTrain:true,ignoreINT:true}),job=f.service.start('approved-run',{iterations:20,experimental:true});await wait(()=>f.calls.some(c=>c.kind==='train'));f.service.cancel(job.id);const result=await finish(f,job.id);assert.equal(result.status,'cancelled');assert.equal(result.artifacts,undefined);assert.ok(f.kills.some(k=>k.signal==='SIGKILL'&&k.pid<0));
});
test('FAKE cancel/dispose during preparation prevents native work and disposal is idempotent',async t=>{
  const f=fixture(t,{holdPrep:true}),job=f.service.start('approved-run',{iterations:20,experimental:true});await wait(()=>f.calls.some(c=>c.kind==='prep'));await f.service.dispose();await f.service.dispose();assert.equal((await finish(f,job.id)).status,'cancelled');assert.equal(f.calls.some(c=>c.kind==='train'),false);assert.throws(()=>f.service.start('approved-run',{iterations:1,experimental:true}));
});
test('FAKE tails are bounded and timeout fails without artifacts',async t=>{
  const f=fixture(t,{holdTrain:true,options:{trainTimeoutMs:15}}),job=f.service.start('approved-run',{iterations:20,experimental:true});await wait(()=>f.calls.some(c=>c.kind==='train'));f.calls.at(-1).child.stderr.write('x'.repeat(100000));const result=await finish(f,job.id);assert.equal(result.status,'failed');assert.match(result.error,/timed out/);assert.ok(result.tail.length<=32768);assert.equal(result.artifacts,undefined);
});

const reply=value=>({ok:true,json:async()=>value});
const jobId='apple-00000000-0000-4000-8000-000000000001';
const uiJob={id:jobId,runId:'approved-run',status:'training',iterations:20,progress:{iteration:1},productionTraining:false,fullTrainingParity:false,artifactVerified:false};
const listURL='/api/lichtfeld/apple/jobs?runId=approved-run';
const uiReply=(url,job=uiJob)=>reply(url==='/api/lichtfeld/apple'?{...cap,available:true}:url===listURL?[]:job);
function controller(fetchImpl){return createAppleTrainingController({runId:'approved-run',fetchImpl,schedule:()=>0,unschedule:()=>{}})}
test('UI uses exact parent hooks, opt-in body and cancellation action; it never auto-trains',async()=>{
  const calls=[],c=controller(async(url,options)=>{calls.push({url,options});return uiReply(url)});
  await c.check();assert.equal(calls.length,2);assert.equal(calls[1].url,listURL);assert.ok(calls.every(c=>!c.options.method));
  await c.experimentalTrain(20);assert.deepEqual(JSON.parse(calls[2].options.body),{iterations:20,experimental:true});assert.equal(calls[2].url,'/api/lichtfeld/runs/approved-run/apple-train');
  await c.experimentalTrain(20);assert.equal(calls.length,3);await c.cancel();assert.equal(calls[3].url,`/api/lichtfeld/apple/jobs/${jobId}/cancel`);assert.deepEqual(JSON.parse(calls[3].options.body),{});assert.equal(calls[3].options.headers['Content-Type'],'application/json');c.dispose();
});
test('UI exposes only verified experimental report/PLY URLs and rejects stale replies',async()=>{
  let current={...uiJob,status:'experimental-complete',artifactVerified:false,artifacts:{trainedPLY:{url:'file:///arbitrary'}}};
  const c=controller(async url=>uiReply(url,current));await c.check();await c.experimentalTrain(20);assert.deepEqual(c.getState().artifacts,[]);
  current={...current,artifactVerified:true,artifacts:Object.fromEntries(['report','trainedPLY'].map(name=>[name,{url:`/api/lichtfeld/apple/jobs/${jobId}?artifact=${name}`,verified:true,bytes:10,sha256:'a'.repeat(64)}]))};await c.poll();assert.equal(c.getState().artifacts.length,2);
  current={...current,status:'success'};await c.poll();assert.deepEqual(c.getState().artifacts,[]);c.dispose();
  let resolve;const pending=new Promise(r=>resolve=r),late=controller(()=>pending);const checking=late.check();late.dispose();resolve(reply({...cap,available:true}));await checking;assert.equal(late.getState().available,false);
});
const uiArtifact=(name,patch={})=>({url:`/api/lichtfeld/apple/jobs/${jobId}?artifact=${name}`,verified:true,bytes:10,sha256:'a'.repeat(64),...patch});
test('UI verified PLY viewer reuses source run settings; verified exit-130 cancellation exposes only checkpoint',async()=>{
  let current={...uiJob,status:'experimental-complete',artifactVerified:true,artifacts:{report:uiArtifact('report'),trainedPLY:uiArtifact('trainedPLY')}};
  const c=controller(async url=>uiReply(url,current));await c.check();await c.experimentalTrain(20);
  const ply=c.getState().artifacts.find(a=>a.name==='trainedPLY'),viewer=new URL(ply.viewerUrl,'http://127.0.0.1');
  assert.equal(viewer.pathname,'/splat-viewer/viewer_template.html');assert.equal(viewer.searchParams.get('content'),ply.url);
  assert.equal(viewer.searchParams.get('settings'),'/api/lichtfeld/runs/approved-run/viewer-settings');assert.ok(viewer.searchParams.has('noanim'));
  current={...current,status:'cancelled',exitCode:130,artifactVerified:false,artifacts:{...current.artifacts,checkpoint:uiArtifact('checkpoint')}};await c.poll();
  assert.deepEqual(c.getState().artifacts,[{name:'checkpoint',url:uiArtifact('checkpoint').url}]);assert.equal(c.getState().status,'cancelled');
  current.exitCode=0;await c.poll();assert.deepEqual(c.getState().artifacts,[]);c.dispose();
});
test('UI refuses unverified, foreign, malformed, or cross-job artifact URLs and fabricated completion',async t=>{
  const base={...uiJob,status:'experimental-complete',artifactVerified:true};
  const patches=[{verified:false},{bytes:0},{sha256:'bad'},...['https://elsewhere/scene.ply','//elsewhere/scene.ply','file:///tmp/model.ply','../model.ply',`/api/lichtfeld/apple/jobs/apple-00000000-0000-4000-8000-000000000002?artifact=trainedPLY`,uiArtifact('trainedPLY').url+'&path=other'].map(url=>({url}))];
  const cases=patches.map(patch=>({...base,artifacts:{trainedPLY:uiArtifact('trainedPLY',patch)}}));
  cases.push(...[{status:'success'},{status:'done'},{artifactVerified:false},{fullTrainingParity:true},{productionTraining:true},{id:'apple-'+'-'.repeat(36)},{runId:'other-run'},{status:'cancelled',exitCode:130}].map(patch=>({...base,...patch,artifacts:{trainedPLY:uiArtifact('trainedPLY')}})));
  cases.push({...base,status:'cancelled',exitCode:130,artifactVerified:false,artifacts:{checkpoint:uiArtifact('checkpoint',{verified:false})}});
  for(const [i,current] of cases.entries())await t.test(String(i),async()=>{
    const c=controller(async url=>uiReply(url,current));await c.check();await c.experimentalTrain(20);assert.deepEqual(c.getState().artifacts,[]);c.dispose();
  });
});
test('UI transient poll/cancel failures retain a scheduled status refresh until a verified terminal response',async t=>{
  for(const action of ['poll','cancel'])await t.test(action,async()=>{
    const pending=new Map();let id=0,failRequest=false,complete=false;
    const c=createAppleTrainingController({runId:'approved-run',schedule:fn=>{pending.set(++id,fn);return id},unschedule:id=>pending.delete(id),fetchImpl:async url=>{
      if(failRequest)throw Error('Temporary connection failure');return uiReply(url,complete?{...uiJob,status:'cancelled',exitCode:130,artifacts:{checkpoint:uiArtifact('checkpoint')}}:uiJob);
    }});
    await c.check();await c.experimentalTrain(20);failRequest=true;await c[action]();assert.equal(pending.size,1);assert.match(c.getState().message,/Temporary/);
    failRequest=false;complete=true;await c.poll();assert.equal(pending.size,0);assert.equal(c.getState().status,'cancelled');assert.equal(c.getState().artifacts[0].name,'checkpoint');c.dispose();
  });
});

test('FAKE list isolates runs, returns newest verified snapshots and revokes changed artifacts',async t=>{
  const f=fixture(t);assert.deepEqual(f.service.list('approved-run'),[]);assert.equal(f.calls.length,0);
  for(const id of [undefined,null,'','../run','a'.repeat(121)])assert.throws(()=>f.service.list(id),/Invalid history run id/);
  const first=f.service.start('approved-run',{iterations:1,experimental:true});await finish(f,first.id);
  const foreign=f.service.start('unrelated-run',{iterations:1,experimental:true});await finish(f,foreign.id);
  const last=f.service.start('approved-run',{iterations:2,experimental:true});await finish(f,last.id);
  const snapshots=f.service.list('approved-run');assert.deepEqual(snapshots.map(j=>j.id),[last.id,first.id]);assert.ok(snapshots.every(j=>j.artifacts.trainedPLY.verified));
  assert.deepEqual(f.service.list('unrelated-run').map(j=>j.id),[foreign.id]);assert.deepEqual(f.service.list('unknown-run'),[]);
  snapshots[0].progress.iteration=999;assert.notEqual(f.service.get(last.id).progress.iteration,999);
  fs.appendFileSync(snapshots[0].artifacts.trainedPLY.path,'changed');const revoked=f.service.list('approved-run')[0];assert.equal(revoked.status,'failed');assert.equal(revoked.artifacts,undefined);assert.equal(revoked.artifactVerified,false);
});
test('FAKE service/UI remount rediscovers active/completed/cancelled jobs without auto-start and can cancel',async t=>{
  const f=fixture(t,{holdTrain:true}),requests=[];
  const mount=(runId='approved-run')=>{
    const c=createAppleTrainingController({runId,schedule:()=>0,unschedule:()=>{},fetchImpl:async(url,options)=>{
      requests.push({url,options});const u=new URL(url,'http://test.invalid');
      if(u.pathname==='/api/lichtfeld/apple')return reply(await f.service.capabilities());
      if(u.pathname==='/api/lichtfeld/apple/jobs')return reply(f.service.list(u.searchParams.get('runId')));
      if(u.pathname.endsWith('/apple-train'))return reply(f.service.start(runId,JSON.parse(options.body)));
      if(u.pathname.endsWith('/cancel'))return reply(f.service.cancel(u.pathname.split('/')[5]));
      return reply(f.service.get(u.pathname.split('/')[5]));
    }});t.after(()=>c.dispose());return c;
  };
  const first=mount();await first.check();assert.equal(first.getState().job,null);await first.experimentalTrain(20);
  const id=first.getState().job.id;await wait(()=>f.calls.some(c=>c.kind==='train'));first.dispose();
  const other=mount('unrelated-run');await other.check();assert.equal(other.getState().job,null);await other.cancel();other.dispose();
  const restored=mount();await restored.check();assert.equal(restored.getState().job.id,id);assert.equal(restored.getState().status,'training');await restored.cancel();await finish(f,id);await restored.poll();assert.equal(restored.getState().status,'cancelled');restored.dispose();
  const cancelled=mount();await cancelled.check();assert.equal(cancelled.getState().job.id,id);assert.equal(cancelled.getState().artifacts[0].name,'checkpoint');cancelled.dispose();
  f.holdTrain=false;const done=f.service.start('approved-run',{iterations:1,experimental:true});await finish(f,done.id);
  const completed=mount();await completed.check();assert.equal(completed.getState().job.id,done.id);assert.equal(completed.getState().status,'experimental-complete');assert.ok(completed.getState().artifacts.find(a=>a.viewerUrl));
  assert.equal(requests.filter(r=>r.url.endsWith('/apple-train')).length,1);assert.equal(requests.filter(r=>r.url.endsWith('/cancel')).length,1);
});
test('UI rediscovery filters foreign runs, prioritizes active work, fails closed on bad lists and ignores disposed replies',async()=>{
  const foreign={...uiJob,runId:'other-run'},completed={...uiJob,status:'experimental-complete',artifactVerified:true,artifacts:{trainedPLY:uiArtifact('trainedPLY')}};
  let jobs=[foreign,completed,uiJob];const c=controller(async url=>reply(url===listURL?jobs:{...cap,available:true}));
  await c.check();assert.equal(c.getState().status,'training');assert.equal(c.getState().job.runId,'approved-run');c.dispose();
  for(const list of [[foreign],{jobs:[uiJob]}]){const other=controller(async url=>reply(url===listURL?list:{...cap,available:true}));await other.check();assert.equal(other.getState().job,null);assert.deepEqual(other.getState().artifacts,[]);other.dispose()}
  let resolve;const pending=new Promise(r=>resolve=r);const late=controller(async url=>url===listURL?pending:reply({...cap,available:true}));const checking=late.check();await new Promise(r=>setImmediate(r));late.dispose();resolve(reply([uiJob]));await checking;assert.equal(late.getState().job,null);
});

test('LIVE read-only capability probe of actual local native binary (no prep or training)',{skip:process.platform!=='darwin'||!fs.existsSync(path.join(os.homedir(),'work/lichtfeld-local-build/training/lichtfeld_mac_train'))},async t=>{
  const work=fs.mkdtempSync(path.join(os.tmpdir(),'apple-capability-only-')),service=createAppleTraining({workRoot:work,validatedTraining:()=>assert.fail('must not validate/train')});
  t.after(async()=>{await service.dispose();fs.rmSync(work,{recursive:true,force:true})});const result=await service.capabilities();assert.equal(result.available,true);assert.equal(result.pinnedRevision,cap.pinnedRevision);assert.equal(result.fullTrainingParity,false);assert.equal(result.productionTraining,false);assert.ok(result.strategies.includes('fixed-count'));t.diagnostic(`Actual capability buildIdentity=${result.buildIdentity}; no training executed`);
});

test('FAKE get rechecks path identity on artifact serving and revokes a replaced symlink',async t=>{
  const f=fixture(t),job=f.service.start('approved-run',{iterations:2,experimental:true}),result=await finish(f,job.id);
  assert.equal(result.artifacts.report.verified,true);assert.equal(result.artifacts.trainedPLY.verified,true);
  const output=result.artifacts.trainedPLY.path;fs.unlinkSync(output);fs.symlinkSync(f.seed,output);
  const revoked=f.service.get(job.id);assert.equal(revoked.status,'failed');assert.equal(revoked.artifactVerified,false);assert.equal(revoked.artifacts,undefined);
});

const recordPath=(f,id)=>path.join(f.work,'apple-training',id,'job.json');

test('FAKE completed checkpoint is downloadable but does not authorize resume; later edits revoke artifacts',async t=>{
  const f=fixture(t),j=f.service.start('approved-run',{iterations:1,experimental:true}),result=await finish(f,j.id),a=result.artifacts.checkpoint;
  assert.equal(a.validation,'header-and-sha256');assert.equal(a.nativeStateValidated,false);assert.equal(a.resumeAuthorized,false);
  assert.equal(a.url,`/api/lichtfeld/apple/jobs/${j.id}?artifact=checkpoint`);
  await reopen(f);assert.equal(f.service.get(j.id).artifacts.checkpoint.sha256,a.sha256);
  fs.appendFileSync(a.path,'changed');assert.equal(f.service.get(j.id).status,'failed');assert.equal(f.service.get(j.id).artifacts,undefined);
});
test('FAKE completed job refuses absent or invalid checkpoint before publication',async t=>{
  for(const mode of ['missing','wrong-header'])await t.test(mode,async t=>{
    const f=fixture(t,{beforeClose(call){const p=path.join(call.arg('--output'),'state.lfapple');if(mode==='missing')fs.unlinkSync(p);else fs.writeFileSync(p,'wrong checkpoint bytes');}});
    const j=f.service.start('approved-run',{iterations:1,experimental:true}),result=await finish(f,j.id);
    assert.equal(result.status,'failed');assert.equal(result.artifacts,undefined);
  });
});
test('FAKE legacy completed metadata never adopts an unrecorded checkpoint from disk',async t=>{
  const f=fixture(t),j=f.service.start('approved-run',{iterations:1,experimental:true});await finish(f,j.id);
  const record=readRecord(f,j.id);delete record.job.artifacts.checkpoint;writeRecord(f,j.id,record);
  await reopen(f);assert.equal(f.service.get(j.id).status,'experimental-complete');assert.equal(f.service.get(j.id).artifacts.checkpoint,undefined);
});
const readRecord=(f,id)=>JSON.parse(fs.readFileSync(recordPath(f,id),'utf8'));
const writeRecord=(f,id,value)=>fs.writeFileSync(recordPath(f,id),JSON.stringify(value));
async function reopen(f){await f.service.dispose();const count=f.calls.length;f.service=f.createService();assert.equal(f.calls.length,count,'restoration must never launch a child');return f.service}
// Synthetic held-out measurements exercise summary arithmetic, not GPU quality.
const heldout={heldoutBefore:[{frame:'a',psnr_db:17.081,ssim:0.51934},{frame:'b',psnr_db:19.081,ssim:0.71934}],heldoutAfter:[{frame:'b',psnr_db:18.7695,ssim:0.71002},{frame:'a',psnr_db:16.7695,ssim:0.51002}]};
const negativeQuality={sameCameras:true,cameraCount:2,psnrDb:{before:18.081,after:17.7695,delta:17.7695-18.081},ssim:{before:0.61934,after:0.61002,delta:0.61002-0.61934}};
test('FAKE verified quality averages the same camera set, persists, and is rederived instead of trusting metadata',async t=>{
  const f=fixture(t,{reportPatch:heldout}),job=f.service.start('approved-run',{iterations:2,experimental:true});assert.equal(job.qualitySummary,null);
  const result=await finish(f,job.id),q=result.qualitySummary;assert.equal(result.status,'experimental-complete');assert.equal(q.sameCameras,true);assert.equal(q.cameraCount,2);
  for(const metric of ['psnrDb','ssim'])for(const key of ['before','after','delta'])assert.ok(Math.abs(q[metric][key]-negativeQuality[metric][key])<1e-12);
  assert.deepEqual(readRecord(f,job.id).job.qualitySummary,q);await f.service.dispose();const record=readRecord(f,job.id);
  const bytes=Object.fromEntries(Object.entries(result.artifacts).map(([name,a])=>[name,fs.readFileSync(a.path)]));
  record.job.qualitySummary={sameCameras:true,cameraCount:999,psnrDb:{before:1,after:99,delta:98},ssim:{before:0,after:1,delta:1},pass:true};writeRecord(f,job.id,record);
  await reopen(f);const restored=f.service.get(job.id);assert.equal(restored.status,'experimental-complete');assert.deepEqual(restored.qualitySummary,q);assert.deepEqual(readRecord(f,job.id).job.qualitySummary,q);
  for(const [name,a] of Object.entries(restored.artifacts)){assert.deepEqual(fs.readFileSync(a.path),bytes[name]);assert.equal(a.sha256,result.artifacts[name].sha256);assert.equal(a.url,result.artifacts[name].url)}
  fs.appendFileSync(restored.artifacts.report.path,' ');const revoked=f.service.get(job.id);assert.equal(revoked.status,'failed');assert.equal(revoked.qualitySummary,null);assert.equal(readRecord(f,job.id).job.qualitySummary,null);
});
test('FAKE missing or noncomparable held-out metrics remain null without rejecting good artifacts, including restore',async t=>{
  const row=heldout.heldoutBefore[0],cases={legacy:{},empty:{heldoutBefore:[],heldoutAfter:[]},missingAfter:{heldoutBefore:[row]},wrongType:{heldoutBefore:{},heldoutAfter:[]},differentCount:{heldoutBefore:[row],heldoutAfter:heldout.heldoutAfter},differentCameras:{heldoutBefore:[row],heldoutAfter:[{...row,frame:'other'}]},duplicates:{heldoutBefore:[row,row],heldoutAfter:[row,row]},duplicateAfter:{...heldout,heldoutAfter:[row,row]},nullRow:{heldoutBefore:[null],heldoutAfter:[row]},emptyFrame:{heldoutBefore:[{...row,frame:' '}],heldoutAfter:[{...row,frame:' '}]},nullPSNR:{heldoutBefore:[{...row,psnr_db:null}],heldoutAfter:[row]},stringPSNR:{heldoutBefore:[{...row,psnr_db:'17'}],heldoutAfter:[row]},missingSSIM:{heldoutBefore:[row],heldoutAfter:[{frame:'a',psnr_db:18}]} };
  for(const [name,reportPatch] of Object.entries(cases))await t.test(name,async t=>{
    const f=fixture(t,{reportPatch}),job=f.service.start('approved-run',{iterations:1,experimental:true}),result=await finish(f,job.id);assert.equal(result.status,'experimental-complete');assert.equal(result.artifactVerified,true);assert.equal(result.qualitySummary,null);
    await f.service.dispose();const record=readRecord(f,job.id);record.job.qualitySummary=negativeQuality;writeRecord(f,job.id,record);await reopen(f);
    assert.equal(f.service.get(job.id).qualitySummary,null);assert.equal(f.service.get(job.id).status,'experimental-complete');assert.equal(readRecord(f,job.id).job.qualitySummary,null);
  });
});
test('FAKE unverified completion and cancellation cannot publish quality, including forged restored metadata',async t=>{
  for(const config of [{reportPatch:{...heldout,artifactVerified:false}},{holdTrain:true,cancelReportPatch:heldout}])await t.test(config.holdTrain?'cancelled':'failed',async t=>{
    const f=fixture(t,config),job=f.service.start('approved-run',{iterations:2,experimental:true});if(config.holdTrain){await wait(()=>f.calls.some(c=>c.kind==='train'));f.service.cancel(job.id)}
    const result=await finish(f,job.id);assert.equal(result.status,config.holdTrain?'cancelled':'failed');assert.equal(result.qualitySummary,null);
    await f.service.dispose();const record=readRecord(f,job.id);record.job.qualitySummary=negativeQuality;writeRecord(f,job.id,record);await reopen(f);assert.equal(f.service.get(job.id).qualitySummary,null);
  });
});
test('UI held-out summary shows signed negative deltas without a quality verdict and explains missing data',async()=>{
  const text=formatAppleTrainingQuality(negativeQuality);assert.match(text,/same 2 cameras before and after/);assert.match(text,/Mean PSNR: 18\.0810 → 17\.7695 dB \(Δ -0\.3115\)/);assert.match(text,/mean SSIM: 0\.61934 → 0\.61002 \(Δ -0\.00932\)/);assert.doesNotMatch(text,/pass|better|improv/i);
  for(const q of [undefined,null,{...negativeQuality,sameCameras:false},{...negativeQuality,cameraCount:0},{...negativeQuality,psnrDb:{before:1,after:2,delta:999}}])assert.match(formatAppleTrainingQuality(q),/unavailable/);
  const complete={...uiJob,status:'experimental-complete',artifactVerified:true,qualitySummary:negativeQuality,artifacts:{report:uiArtifact('report'),trainedPLY:uiArtifact('trainedPLY')}};let current=complete,offline=false;
  const c=controller(async url=>{if(offline)throw Error('offline');return url===listURL?reply([current]):uiReply(url,current)});await c.check();assert.equal(c.getState().qualityText,text);
  current={...complete,qualitySummary:null};await c.poll();assert.match(c.getState().qualityText,/unavailable/);assert.equal(c.getState().artifacts.length,2);
  for(const patch of [{status:'failed'},{status:'cancelled',exitCode:130},{artifactVerified:false},{productionTraining:true},{artifacts:{report:uiArtifact('report',{verified:false})}},{artifacts:{report:uiArtifact('report',{url:'/untrusted'})}}]){current={...complete,...patch};await c.poll();assert.equal(c.getState().qualityText,'')}
  current=complete;await c.poll();offline=true;await c.poll();assert.equal(c.getState().qualityText,'');c.dispose();
});
test('FAKE cancellation progress uses the validated report instead of the last ten-step event',async t=>{
  for(const iteration of [0,63,100])await t.test(String(iteration),async t=>{
    const f=fixture(t,{holdTrain:true,cancelReportPatch:{iteration}}),job=f.service.start('approved-run',{iterations:100,experimental:true});await wait(()=>f.calls.some(c=>c.kind==='train'));
    f.calls.at(-1).child.stdout.write('{"stage":"train","iteration":60,"loss":0.5}\n');f.service.cancel(job.id);const result=await finish(f,job.id);
    assert.equal(result.status,'cancelled');assert.equal(result.progress.iteration,iteration);assert.equal(result.progress.total,100);assert.equal(result.artifacts.checkpoint.verified,true);
    assert.equal(readRecord(f,job.id).job.progress.iteration,iteration);await reopen(f);assert.equal(f.service.get(job.id).progress.iteration,iteration);
  });
  for(const iteration of [-1,101,1.5,'63',null])await t.test(`invalid ${iteration}`,async t=>{
    const f=fixture(t,{holdTrain:true,cancelReportPatch:{iteration}}),job=f.service.start('approved-run',{iterations:100,experimental:true});await wait(()=>f.calls.some(c=>c.kind==='train'));
    f.service.cancel(job.id);const result=await finish(f,job.id);assert.match(result.error,/report is invalid/);assert.equal(result.artifacts,undefined);assert.ok(result.progress.iteration<=100);
  });
});
test('FAKE persisted completion restores verified links, strips unknown fields, and needs no current binary probe',async t=>{
  const f=fixture(t),job=f.service.start('approved-run',{iterations:2,experimental:true});
  const initial=readRecord(f,job.id);assert.equal(initial.schemaVersion,1);assert.equal(initial.job.status,'validating');assert.equal(initial.job.artifacts,undefined);
  const result=await finish(f,job.id);await f.service.persistAll();await f.service.dispose();
  const record=readRecord(f,job.id);record.job.injected={command:'never execute'};record.job.artifacts.trainedPLY.url='https://untrusted.invalid';writeRecord(f,job.id,record);
  f.cap={...cap,buildIdentity:'b'.repeat(64)};await reopen(f);
  const restored=f.service.get(job.id);assert.equal(restored.status,'experimental-complete');assert.equal(restored.artifactVerified,true);assert.equal(restored.injected,undefined);
  assert.equal(restored.artifacts.trainedPLY.url,result.artifacts.trainedPLY.url);assert.equal(restored.artifacts.trainedPLY.sha256,result.artifacts.trainedPLY.sha256);assert.equal(restored.buildIdentity,cap.buildIdentity);
  assert.deepEqual(f.service.list('approved-run').map(j=>j.id),[job.id]);assert.deepEqual(f.service.list('other-run'),[]);
  assert.equal(fs.readdirSync(path.dirname(recordPath(f,job.id))).some(n=>n.endsWith('.tmp')),false);
  fs.appendFileSync(restored.artifacts.trainedPLY.path,'x');assert.equal(f.service.get(job.id).artifacts,undefined);assert.equal(readRecord(f,job.id).job.status,'failed');
});
test('FAKE legacy API snapshots migrate in the documented wrapper and correct cancelled progress from disk',async t=>{
  const f=fixture(t,{holdTrain:true,cancelReportPatch:{iteration:63}}),job=f.service.start('approved-run',{iterations:100,experimental:true});await wait(()=>f.calls.some(c=>c.kind==='train'));f.service.cancel(job.id);
  const saved=await finish(f,job.id);await f.service.dispose();saved.progress.iteration=60;
  writeRecord(f,job.id,{schemaVersion:1,job:saved});await reopen(f);const restored=f.service.get(job.id);
  assert.equal(restored.status,'cancelled');assert.equal(restored.progress.iteration,63);assert.equal(restored.artifactVerified,false);assert.equal(restored.artifacts.checkpoint.verified,true);
});
test('FAKE stale running metadata restores as interrupted cancellation without artifacts or automatic resumption',async t=>{
  const f=fixture(t,{holdTrain:true}),job=f.service.start('approved-run',{iterations:100,experimental:true});await wait(()=>f.calls.some(c=>c.kind==='train'));await f.service.persistAll();const stale=readRecord(f,job.id);
  assert.equal(stale.job.status,'training');await f.service.dispose();assert.equal(readRecord(f,job.id).job.status,'cancelled');writeRecord(f,job.id,stale);
  await reopen(f);const restored=f.service.get(job.id);assert.equal(restored.status,'cancelled');assert.equal(restored.interrupted,true);assert.equal(restored.artifactVerified,false);assert.equal(restored.artifacts,undefined);assert.equal(restored.exitCode,undefined);assert.match(restored.error,/not resumed/);
  assert.equal(readRecord(f,job.id).job.interrupted,true);await reopen(f);assert.equal(f.service.get(job.id).interrupted,true);
  f.holdTrain=false;const next=f.service.start('approved-run',{iterations:1,experimental:true});assert.equal((await finish(f,next.id)).status,'experimental-complete');
});
test('FAKE restoration rejects corrupt hashes, headers, reports, and escaped artifact paths',async t=>{
  const cases={
    hash:(f,r)=>{r.job.artifacts.trainedPLY.sha256='0'.repeat(64)},
    changed:(f,r)=>fs.appendFileSync(r.job.artifacts.trainedPLY.path,'x'),
    header:(f,r)=>{const a=r.job.artifacts.trainedPLY;fs.writeFileSync(a.path,'not a ply');a.bytes=9;a.sha256=digest(fs.readFileSync(a.path))},
    escape:(f,r)=>{r.job.artifacts.trainedPLY.path=f.seed},
    relative:(f,r)=>{r.job.artifacts.trainedPLY.path='../seed.ply'},
    symlink:(f,r)=>{const a=r.job.artifacts.trainedPLY;fs.unlinkSync(a.path);fs.symlinkSync(f.seed,a.path)},
    report:(f,r)=>{const a=r.job.artifacts.report,v=JSON.parse(fs.readFileSync(a.path));v.iteration=999;fs.writeFileSync(a.path,JSON.stringify(v));a.bytes=fs.statSync(a.path).size;a.sha256=digest(fs.readFileSync(a.path))},
    dataset:(f,r)=>fs.appendFileSync(path.join(path.dirname(recordPath(f,r.job.id)),'prepared/dataset.json'),' '),
    seed:(f,r)=>fs.writeFileSync(path.join(path.dirname(recordPath(f,r.job.id)),'seed.ply'),'invalid'),
    exit:(f,r)=>{r.job.exitCode=7},
    production:(f,r)=>{r.job.productionTraining=true}
  };
  for(const [name,mutate] of Object.entries(cases))await t.test(name,async t=>{
    const f=fixture(t),job=f.service.start('approved-run',{iterations:2,experimental:true});await finish(f,job.id);await f.service.dispose();const record=readRecord(f,job.id);mutate(f,record);writeRecord(f,job.id,record);await reopen(f);
    const result=f.service.get(job.id);assert.equal(result.status,'failed');assert.equal(result.artifactVerified,false);assert.equal(result.artifacts,undefined);assert.match(result.error,/Restoration failed/);
  });
});
test('FAKE invalid metadata cannot import an ID, path, process, or job for another directory',async t=>{
  for(const kind of ['json','version','id','run','iterations','record-symlink','directory-symlink'])await t.test(kind,async t=>{
    const f=fixture(t),job=f.service.start('approved-run',{iterations:1,experimental:true});await finish(f,job.id);await f.service.dispose();const file=recordPath(f,job.id),record=readRecord(f,job.id);
    if(kind==='json')fs.writeFileSync(file,'{broken');
    else if(kind==='record-symlink'){const outside=path.join(f.base,'outside.json');fs.renameSync(file,outside);fs.symlinkSync(outside,file)}
    else if(kind==='directory-symlink'){const dir=path.dirname(file),outside=path.join(f.base,'outside-dir');fs.renameSync(dir,outside);fs.symlinkSync(outside,dir)}
    else {if(kind==='version')record.schemaVersion=2;if(kind==='id')record.job.id='apple-00000000-0000-4000-8000-000000000099';if(kind==='run')record.job.runId='../other';if(kind==='iterations')record.job.iterations=1001;writeRecord(f,job.id,record)}
    await reopen(f);assert.deepEqual(f.service.list('approved-run'),[]);assert.throws(()=>f.service.get(job.id),e=>e.statusCode===404);
  });
});

const growth={strategy:'gradient-refine',loss:'l1-ssim',maxGaussians:5,refineEvery:2,growFraction:0.02,gradientThreshold:0.0002,pruneOpacity:0.0039215686};
test('FAKE refinement can prune, retain, or grow within the cap and restores the exact configuration',async t=>{
  for(const finalCount of [2,3,5])await t.test(String(finalCount),async t=>{
    const f=fixture(t,{cap:refineCap,seedCount:3,finalCount}),job=f.service.start('approved-run',{iterations:4,experimental:true,...growth});const result=await finish(f,job.id);
    assert.equal(result.status,'experimental-complete');assert.equal(result.initialGaussians,3);assert.equal(result.gaussians,finalCount);assert.deepEqual(result.config,growth);
    const train=f.calls.find(c=>c.kind==='train');for(const [key,flag] of Object.entries({strategy:'--strategy',loss:'--loss',maxGaussians:'--max-gaussians',refineEvery:'--refine-every',growFraction:'--grow-fraction',gradientThreshold:'--gradient-threshold',pruneOpacity:'--prune-opacity'}))assert.equal(train.arg(flag),String(growth[key]));
    assert.deepEqual(readRecord(f,job.id).job.config,growth);f.cap=cap;await reopen(f);const restored=f.service.get(job.id);assert.equal(restored.status,'experimental-complete');assert.deepEqual(restored.config,growth);assert.equal(restored.artifacts.trainedPLY.gaussians,finalCount);
  });
});
test('FAKE fixed defaults and objectives work on both CLI generations without unsupported topology flags',async t=>{
  for(const capabilities of [cap,refineCap])for(const loss of ['l1','l2','l1-ssim'])await t.test(`${capabilities.strategies.length}:${loss}`,async t=>{
    const f=fixture(t,{cap:capabilities}),job=f.service.start('approved-run',{iterations:1,experimental:true,loss});assert.equal((await finish(f,job.id)).status,'experimental-complete');
    const train=f.calls.find(c=>c.kind==='train');assert.equal(train.arg('--loss'),loss);assert.equal(train.arg('--strategy'),capabilities===cap?undefined:'fixed-count');for(const flag of ['--max-gaussians','--refine-every','--grow-fraction','--gradient-threshold','--prune-opacity'])assert.equal(train.arg(flag),undefined);
    assert.deepEqual(job.config,{strategy:'fixed-count',loss});
  });
});
const badTrainingOptions=[{strategy:'mrnf'},{strategy:null},{strategy:4},{loss:'ssim'},{loss:null},{maxGaussians:0},{maxGaussians:2000001},{maxGaussians:1.5},{maxGaussians:'5'},{refineEvery:0},{refineEvery:1000001},{refineEvery:2.5},{growFraction:-0.1},{growFraction:1.1},{growFraction:NaN},{gradientThreshold:-1},{gradientThreshold:Infinity},{gradientThreshold:Number.MAX_VALUE},{pruneOpacity:1},{pruneOpacity:'0.1'},{pruneOpacity:-1},{resume:'/tmp/checkpoint'},{budgetMiB:32768},{args:['--help']}];
test('FAKE refinement options and trusted Gaussian ceilings reject invalid input before creating work',t=>{
  const f=fixture(t,{cap:refineCap});for(const options of badTrainingOptions)assert.throws(()=>f.service.start('approved-run',{iterations:4,experimental:true,strategy:'gradient-refine',...options}));assert.equal(f.calls.length,0);assert.deepEqual(f.service.list('approved-run'),[]);
  const lower=fixture(t,{options:{maxGaussiansLimit:100}});assert.throws(()=>lower.service.start('approved-run',{iterations:1,experimental:true,maxGaussians:101}));
  for(const limit of [0,2000001,1.5])assert.throws(()=>createAppleTraining({workRoot:f.work,validatedTraining:f.validate,maxGaussiansLimit:limit}));
});
test('FAKE strategy/loss capability gates and seed caps prevent prep on an unsupported native build',async t=>{
  const cases=[{cap,request:growth},{cap:{...refineCap,losses:['l1']},request:growth},{cap:{...refineCap,schemaVersion:2},request:growth},{cap:{...refineCap,losses:undefined},request:growth},{cap:{...refineCap,strategies:['fixed-count','mrnf']},request:growth},{cap:refineCap,seedCount:6,request:growth},{cap:refineCap,seedCount:3,request:{strategy:'gradient-refine',maxGaussians:2}},{cap:{...refineCap,refinementCheckpointFormat:'apple-fp32-v1'},request:growth},{cap:{...refineCap,maxRefinementGaussians:4},request:growth}];
  for(const [i,config] of cases.entries())await t.test(String(i),async t=>{const f=fixture(t,config),job=f.service.start('approved-run',{iterations:4,experimental:true,...config.request});assert.equal((await finish(f,job.id)).status,'failed');assert.equal(f.calls.some(c=>c.kind==='prep'||c.kind==='train'),false)});
  const f=fixture(t,{cap:refineCap,options:{maxGaussiansLimit:100}});assert.equal((await f.service.capabilities()).maxGaussiansLimit,100);assert.equal(f.service.start('approved-run',{iterations:1,experimental:true,strategy:'gradient-refine'}).config.maxGaussians,100);
});
test('FAKE report verification rejects strategy/loss/count mismatches even when native exits zero',async t=>{
  const cases=[{reportPatch:{strategy:'fixed-count'}},{reportPatch:{loss:'l1'}},{reportPatch:{initialGaussians:undefined}},{reportPatch:{initialGaussians:2}},{reportPatch:{gaussians:4}},{finalCount:6},{finalCount:0},{request:{strategy:'fixed-count'},finalCount:2}];
  for(const [i,config] of cases.entries())await t.test(String(i),async t=>{
    const f=fixture(t,{cap:refineCap,seedCount:3,finalCount:5,...config}),job=f.service.start('approved-run',{iterations:4,experimental:true,...(config.request??growth)}),result=await finish(f,job.id);
    assert.equal(result.status,'failed');assert.equal(result.artifactVerified,false);assert.equal(result.artifacts,undefined);
  });
});
test('FAKE restoration refuses changed refinement configuration and preserves legacy fixed-count snapshots',async t=>{
  for(const patch of [{loss:'l1'},{strategy:'fixed-count'},{maxGaussians:4},{pruneOpacity:2},{unknownFlag:true}])await t.test(JSON.stringify(patch),async t=>{
    const f=fixture(t,{cap:refineCap,seedCount:3,finalCount:5}),job=f.service.start('approved-run',{iterations:4,experimental:true,...growth});await finish(f,job.id);await f.service.dispose();const record=readRecord(f,job.id);Object.assign(record.job.config,patch);writeRecord(f,job.id,record);await reopen(f);assert.equal(f.service.get(job.id).status,'failed');assert.equal(f.service.get(job.id).artifacts,undefined);
  });
  const f=fixture(t),job=f.service.start('approved-run',{iterations:1,experimental:true});await finish(f,job.id);await f.service.dispose();const record=readRecord(f,job.id),artifact=record.job.artifacts.report;
  delete record.job.config;const report=JSON.parse(fs.readFileSync(artifact.path));delete report.initialGaussians;delete report.loss;delete report.topologyEvents;fs.writeFileSync(artifact.path,JSON.stringify(report));artifact.bytes=fs.statSync(artifact.path).size;artifact.sha256=digest(fs.readFileSync(artifact.path));writeRecord(f,job.id,record);
  for(let i=0;i<2;i++){await reopen(f);assert.equal(f.service.get(job.id).status,'experimental-complete');assert.equal(f.service.get(job.id).config,undefined)}
});
test('UI posts only bounded advertised strategy/objective options and retains config during rediscovery',async()=>{
  let capabilities={...refineCap,available:true,maxGaussiansLimit:5},jobs=[],posts=[];
  const c=controller(async(url,options)=>{if(url==='/api/lichtfeld/apple')return reply(capabilities);if(url===listURL)return reply(jobs);posts.push(JSON.parse(options.body));return reply({...uiJob,status:'failed'})});await c.check();
  for(const options of [...badTrainingOptions,{maxGaussians:6}])await c.experimentalTrain(4,{strategy:'gradient-refine',...options});assert.equal(posts.length,0);
  await c.experimentalTrain(4,growth);assert.deepEqual(posts,[{iterations:4,experimental:true,...growth}]);
  capabilities={...cap,available:true};await c.check();await c.experimentalTrain(4,growth);assert.equal(posts.length,1);assert.match(c.getState().message,/does not advertise/);
  jobs=[{...uiJob,status:'cancelled',exitCode:130,config:growth,artifacts:{checkpoint:uiArtifact('checkpoint')}}];await c.check();assert.deepEqual(c.getState().job.config,growth);assert.equal(c.getState().artifacts[0].name,'checkpoint');c.dispose();
});

test('UI DOM adapter exposes gated strategy/objective controls, growth-only bounds, and restored config',async t=>{
  // Minimal FAKE DOM: exercises mount handlers and controls, not browser rendering.
  class Node {
    constructor(tag){this.tag=tag;this.children=[];this.textContent='';this.isConnected=true;this.dataset={}}
    append(...nodes){this.children.push(...nodes)}
    setAttribute(name,value){this[name]=value}
    replaceChildren(...nodes){this.children=nodes}
    remove(){this.isConnected=false}
    get options(){return this.children.filter(n=>n.tag==='option')}
    get value(){return this._value??(this.tag==='select'?this.options[0]?.value??'':'')}
    set value(value){this._value=value}
  }
  const original={document:globalThis.document,MutationObserver:globalThis.MutationObserver,fetch:globalThis.fetch};
  globalThis.document={body:new Node('body'),createElement:tag=>new Node(tag),createTextNode:text=>Object.assign(new Node('#text'),{textContent:text})};
  globalThis.MutationObserver=class{observe(){}disconnect(){}};t.after(()=>Object.assign(globalThis,original));
  let capabilities={...cap,available:true,maxGaussiansLimit:5},jobs=[];const posts=[];
  globalThis.fetch=async(url,options)=>{if(url==='/api/lichtfeld/apple')return reply(capabilities);if(url===listURL)return reply(jobs);const body=JSON.parse(options.body);posts.push(body);return reply({...uiJob,status:'failed',iterations:body.iterations,config:body})};
  const parent=new Node('main'),view=mountAppleTraining(parent,'approved-run');t.after(()=>view.dispose());await wait(()=>view.getState().status==='ready');
  const section=parent.children[0],label=text=>section.children.find(n=>n.tag==='label'&&n.textContent===text),strategy=label('Strategy ').children[0],loss=label('Objective ').children[0],max=label('Maximum Gaussians '),interval=label('Refine every (iterations) ');
  assert.equal(strategy.value,'fixed-count');assert.equal(strategy.options[1].disabled,true);assert.equal(max.hidden,true);assert.equal(interval.hidden,true);assert.equal(max.children[0].value,'5');assert.equal(section.className,'apple-training');
  capabilities={...refineCap,available:true,maxGaussiansLimit:5};await view.check();assert.equal(strategy.options[1].disabled,false);
  strategy.value='gradient-refine';strategy.onchange();assert.equal(max.hidden,false);assert.equal(interval.hidden,false);loss.value='l1-ssim';interval.children[0].value='2';label('Iterations ').children[0].value='4';
  const opt=label('Enable experimental training ').children[0];opt.checked=true;opt.onchange();section.children.find(n=>n.tag==='button'&&n.textContent==='Experimental train').onclick();await wait(()=>posts.length===1);
  assert.deepEqual(posts[0],{iterations:4,experimental:true,strategy:'gradient-refine',loss:'l1-ssim',maxGaussians:5,refineEvery:2});view.dispose();
  jobs=[{...uiJob,status:'cancelled',exitCode:130,config:growth}];const remount=new Node('main'),restored=mountAppleTraining(remount,'approved-run');t.after(()=>restored.dispose());await wait(()=>restored.getState().status==='cancelled');assert.deepEqual(restored.getState().job.config,growth);
  const restoredSection=remount.children[0],statusIndex=restoredSection.children.findIndex(n=>n.role==='status'),quality=restoredSection.children[statusIndex+1];assert.equal(quality.className,'apple-training-quality');assert.equal(quality.hidden,true);
  jobs=[{...uiJob,status:'experimental-complete',artifactVerified:true,qualitySummary:negativeQuality,artifacts:{report:uiArtifact('report'),trainedPLY:uiArtifact('trainedPLY')}}];await restored.check();
  assert.match(restoredSection.children[statusIndex].textContent,/experimental-complete/);assert.equal(quality.hidden,false);assert.equal(quality.textContent,formatAppleTrainingQuality(negativeQuality));
  delete jobs[0].qualitySummary;await restored.check();assert.equal(quality.hidden,false);assert.match(quality.textContent,/unavailable/);assert.equal(restored.getState().artifacts.length,2);
});

test('FAKE landed contract defaults to 1M and accepts the full interval/threshold range',async t=>{
  for(const extra of [{},{refineEvery:1000000,gradientThreshold:1000001,growFraction:0,pruneOpacity:0}])await t.test(JSON.stringify(extra),async t=>{
    const f=fixture(t,{cap:refineCap}),job=f.service.start('approved-run',{iterations:1,experimental:true,strategy:'gradient-refine',...extra});assert.equal((await finish(f,job.id)).status,'experimental-complete');
    assert.equal(job.config.maxGaussians,1000000);assert.equal(job.config.refineEvery,extra.refineEvery??100);assert.equal(job.config.pruneOpacity,extra.pruneOpacity??1/255);
    const train=f.calls.find(c=>c.kind==='train');assert.equal(train.arg('--max-gaussians'),'1000000');await reopen(f);assert.equal(f.service.get(job.id).status,'experimental-complete');
  });
});
test('FAKE fixed-count refuses even valid refinement knobs, while older stored configurations remain readable',async t=>{
  const f=fixture(t,{cap:refineCap});for(const [key,value] of Object.entries(growth).filter(([k])=>!['strategy','loss'].includes(k)))assert.throws(()=>f.service.start('approved-run',{iterations:1,experimental:true,[key]:value}),/require gradient-refine/);
  assert.equal(f.calls.length,0);const job=f.service.start('approved-run',{iterations:1,experimental:true});await finish(f,job.id);await f.service.dispose();const record=readRecord(f,job.id);record.job.config={...growth,strategy:'fixed-count',loss:'l1',maxGaussians:2000000};writeRecord(f,job.id,record);await reopen(f);assert.equal(f.service.get(job.id).status,'experimental-complete');
  const posts=[],c=controller(async(url,options)=>{if(options.method)posts.push(url);return uiReply(url)});await c.check();await c.experimentalTrain(1,{maxGaussians:100});assert.equal(posts.length,0);assert.match(c.getState().message,/require gradient-refine/);c.dispose();
});
test('FAKE native report refuses wrong knobs or topology accounting; fp32 rounding remains accepted',async t=>{
  const refinement={maxGaussians:5,refineEvery:2,growFraction:Math.fround(growth.growFraction),gradientThreshold:Math.fround(growth.gradientThreshold),pruneOpacity:Math.fround(growth.pruneOpacity),selection:'max-normalized-screen-gradient-topk-stable-ties',split:'pinned-long-axis'};
  const cases=[{refinement:null},...Object.entries({maxGaussians:6,refineEvery:3,growFraction:0.03,gradientThreshold:0.0003,pruneOpacity:0.005,selection:'random',split:'other'}).map(([k,v])=>({refinement:{...refinement,[k]:v}})),{refinementWindows:1},{totalSplit:99},{totalPruned:-1},{topologyChanges:3},{topologyEvents:[]},{topologyEventsTruncated:true}];
  for(const [i,patch] of cases.entries())await t.test(String(i),async t=>{
    const f=fixture(t,{cap:refineCap,seedCount:3,finalCount:5,reportPatch:patch}),job=f.service.start('approved-run',{iterations:4,experimental:true,...growth}),result=await finish(f,job.id);assert.equal(result.status,'failed');assert.equal(result.artifacts,undefined);
  });
  const f=fixture(t,{cap:refineCap,seedCount:3,finalCount:5,reportPatch:{refinement}}),job=f.service.start('approved-run',{iterations:4,experimental:true,...growth});assert.equal((await finish(f,job.id)).status,'experimental-complete');
});
test('FAKE truncated last-100 topology history is accepted and revalidated on restoration',async t=>{
  const topologyEvents=Array.from({length:100},(_,i)=>({stage:'refine',iteration:i+2,before:3,after:3,split:1,pruned:1}));
  const f=fixture(t,{cap:refineCap,seedCount:3,reportPatch:{refinementWindows:1000,totalSplit:101,totalPruned:101,topologyChanges:101,topologyEvents,topologyEventsTruncated:true}}),job=f.service.start('approved-run',{iterations:1000,experimental:true,...growth,refineEvery:1});assert.equal((await finish(f,job.id)).status,'experimental-complete');await reopen(f);assert.equal(f.service.get(job.id).status,'experimental-complete');
});
