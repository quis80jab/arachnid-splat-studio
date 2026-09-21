import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {EventEmitter} from 'node:events';
import {PassThrough} from 'node:stream';
import {createAppleTraining} from './apple-training.mjs';
import {APPLE_RESUME_ADMISSION_SCHEMA, runtimeSingleRoot} from './apple-training-resume-admission.mjs';

// FAKE children only. The synthetic checkpoint writer is independent of the
// policy helpers; the native inspector is a mock that echoes the request. No
// GPU training, staging or launch happens anywhere in this file.
const PIN='02f40876803a2cfb78c9602be2dc05a4e433280f';
const digest=b=>createHash('sha256').update(b).digest('hex');
const cap={schemaVersion:1,backend:'apple-vulkan-experimental',pinnedRevision:PIN,buildIdentity:'b'.repeat(64),experimentalTraining:true,productionTraining:false,fullTrainingParity:false,cudaRuntimeRequired:false,cudaCheckpointTransfer:false,checkpointFormat:'apple-fp32-v1',checkpointInspection:'apple-resume-inspection-v1',runtimeFileInventory:'apple-runtime-files-v1',strategies:['fixed-count'],losses:['l1','l2','l1-ssim']};
const names=['x','y','z','f_dc_0','f_dc_1','f_dc_2','opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3'];
function gaussian(count=1){const header=Buffer.from(`ply\nformat binary_little_endian 1.0\ncomment FAKE test fixture; not GPU output\nelement vertex ${count}\n`+names.map(n=>`property float ${n}\n`).join('')+'end_header\n');const body=Buffer.alloc(count*names.length*4);for(let i=0;i<count;i++)body.writeFloatLE(1,(i*names.length+names.indexOf('rot_0'))*4);return Buffer.concat([header,body])}
function crc32(data){let crc=0xffffffff;for(const byte of data){crc^=byte;for(let bit=0;bit<8;bit++)crc=(crc>>>1)^((crc&1)?0xedb88320:0)}return (crc^0xffffffff)>>>0}
function checkpointBytes(metadata){
  const meta=Buffer.from(JSON.stringify(metadata)),payload=Buffer.alloc(metadata.arrays.reduce((n,a)=>n+a.count*4,0));
  for(let i=0;i<payload.length;i+=4)payload.writeFloatLE((i/4+1)/1024,i);
  const header=Buffer.alloc(32);header.write('LFVKCP01',0,'ascii');header.writeUInt32LE(1,8);header.writeUInt32LE(32,12);header.writeBigUInt64LE(BigInt(meta.length),16);header.writeBigUInt64LE(BigInt(payload.length),24);
  const body=Buffer.concat([header,meta,payload]),trailer=Buffer.alloc(4);trailer.writeUInt32LE(crc32(body));return Buffer.concat([body,trailer]);
}
const recipeFor=build=>({version:2,backend:'apple-vulkan-experimental',build_identity:build,sampling:'mt19937_64-modulo-training-count',rates:[.000016,.0025,.0025/20,.005,.001,.025],adam_beta1:.9,adam_beta2:.999,adam_epsilon:1e-15,loss:'l1',ssim_weight:0,depth_weight:0,regularization:{scaleWeight:0,opacityWeight:0,parameterization:'activated-mean-raw-gradient'},rasterizer:'vulkan-pinhole',optimizer:'dense-fp32',precision:'fp32-precise',strategy:'fixed-count',refinement:null});
function metadataFor({iteration,datasetId,build}){
  const recipe=recipeFor(build),schedule={dataset_id:datasetId,loss:'l1',lr_scale:1,ssim_weight:0,recipe,initial_gaussians:1,refinement_windows:0,total_split:0,total_pruned:0,topology_changes:0,topology_events:[]};
  const arrays=[];for(const [g,n] of [['xyz',3],['sh0',3],['shN',4],['scaling',3],['rotation',4],['opacity',1]])for(const p of ['scene.','m.','v.'])arrays.push({name:p+g,count:n});
  return {format:'lichtfeld.mac.fp32.experimental',pinned_ref:PIN,iteration,random_state:{mt19937_64:'SYNTHETIC-TEST-ONLY RNG text; native validation is mocked'},schedule_state:schedule,scene:{count:1,sh_degree:0,sh_slots:0,center:[0,0,0],radius:1},encoding:'float32-le',arrays};
}
const wait=async predicate=>{const deadline=Date.now()+5000;while(!predicate()){if(Date.now()>deadline)throw Error('Test wait timed out');await new Promise(r=>setTimeout(r,2))}};
const finish=async(f,id)=>{await wait(()=>['failed','cancelled','experimental-complete'].includes(f.service.get(id).status));return f.service.get(id)};

function fixture(t,config={}){
  const base=fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(),'apple-resume-admission-FAKE-'))),tool=fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(),'apple-resume-admission-TOOL-')));
  const work=path.join(base,'work'),root=path.join(base,'run'),dataset=path.join(base,'site');
  for(const dir of [work,path.join(root,'artifacts'),path.join(dataset,'sparse/0'),path.join(dataset,'images'),path.join(tool,'renderer'),path.join(tool,'training')])fs.mkdirSync(dir,{recursive:true});
  const bin=path.join(tool,'fake-native'),python=path.join(tool,'fake-python'),script=path.join(tool,'trusted-prep.py');
  for(const p of [bin,python,script])fs.writeFileSync(p,'FAKE fixture only',{mode:0o700});
  for(const n of ['cameras.bin','images.bin'])fs.writeFileSync(path.join(dataset,'sparse/0',n),'FAKE-COLMAP');
  fs.writeFileSync(path.join(dataset,'images/0001.png'),'FAKE image bytes; source identity test only');
  for(const dir of ['renderer','training'])fs.writeFileSync(path.join(tool,dir,'synthetic.spv'),Buffer.alloc(20,4));
  const seed=path.join(root,'artifacts/seed.ply');fs.writeFileSync(seed,gaussian(1));
  const splat={path:'seed.ply',bytes:fs.statSync(seed).size,sha256:digest(fs.readFileSync(seed))};
  const f={base,tool,work,root,dataset,seed,splat,calls:[],kills:[],cap:{...cap},...config};
  f.report={status:'success',exitCode:0,sourceDataset:dataset,finalGaussians:1,artifacts:[splat]};
  f.runtimeDescriptor={schema:'apple-runtime-files-v1',pinnedRevision:PIN,buildIdentity:f.cap.buildIdentity,scope:'executable-and-declared-shaders',gpuInitialized:false,runtimeAttested:false,resumeAuthorized:false,
    roots:{executable:tool,renderer:path.join(tool,'renderer'),training:path.join(tool,'training')},
    files:[{kind:'executable',root:'executable',relative:'fake-native',bytes:fs.statSync(bin).size},...['renderer','training'].map(r=>({kind:'shader',root:r,relative:'synthetic.spv',bytes:20}))],
    unobserved:['dynamic-libraries','Vulkan-driver-and-OS','exclusive-writer-lease']};
  f.validate=async id=>{assert.equal(id,'approved-run');return {root,report:f.report,splat:f.splat}};
  const rgb=Buffer.alloc(12);rgb.writeFloatLE(1,0);rgb.writeFloatLE(Math.fround(128/255),4);
  function writeCheckpoint(output,iteration,datasetFile){fs.writeFileSync(path.join(output,'state.lfapple'),checkpointBytes(metadataFor({iteration,datasetId:digest(fs.readFileSync(datasetFile)),build:f.cap.buildIdentity})))}
  function spawnImpl(binary,args,options){
    const kind=args.includes('--capabilities')?'capabilities':args.includes('--runtime-files-json')?'inventory':args.includes('--inspect-resume-json')?'inspect':args.includes('--experimental')?'train':'prep';
    const child=new EventEmitter();child.pid=900000+f.calls.length;child.stdout=new PassThrough();child.stderr=new PassThrough();
    const arg=n=>args.includes(n)?args[args.indexOf(n)+1]:undefined,call={kind,binary,args,options,child,arg};f.calls.push(call);
    call.exit=(code=0,signal=null)=>{if(call.closed)return;call.closed=true;child.stdout.end();child.stderr.end();child.emit('exit',code,signal);child.emit('close',code,signal)};
    call.cancelled=()=>{const output=arg('--output');fs.mkdirSync(output,{recursive:true});fs.writeFileSync(path.join(output,'report.json'),JSON.stringify({status:'cancelled',checkpoint:'state.lfapple',iteration:1}));writeCheckpoint(output,1,arg('--dataset'));call.exit(130)};
    call.complete=()=>{
      const output=arg('--output'),iterations=Number(arg('--iterations'));fs.mkdirSync(output);fs.copyFileSync(arg('--seed-ply'),path.join(output,'trained.ply'));
      const recipe=recipeFor(f.cap.buildIdentity);
      fs.writeFileSync(path.join(output,'report.json'),JSON.stringify({status:'experimental-complete',artifactVerified:true,fullParity:false,strategy:'fixed-count',loss:'l1',optimizer:'dense-fp32',ssimWeight:0,depthWeight:0,regularization:recipe.regularization,refinement:null,iteration:iterations,initialGaussians:1,gaussians:1,refinementWindows:0,totalSplit:0,totalPruned:0,topologyChanges:0,topologyEvents:[],topologyEventsTruncated:false,buildIdentity:f.cap.buildIdentity,datasetId:digest(fs.readFileSync(arg('--dataset'))),fake:true}));
      writeCheckpoint(output,iterations,arg('--dataset'));call.exit(0);
    };
    queueMicrotask(()=>{
      child.emit('spawn');
      if(kind==='capabilities'){child.stdout.write(JSON.stringify(f.cap));call.exit(0)}
      else if(kind==='inventory'){child.stdout.write(JSON.stringify(f.runtimeDescriptor));call.exit(0)}
      else if(kind==='prep'){
        const prepared=args[2];fs.mkdirSync(prepared);fs.writeFileSync(path.join(prepared,'0.rgb32'),rgb);
        fs.writeFileSync(path.join(prepared,'dataset.json'),JSON.stringify({schema_version:1,kind:'lichtfeld-apple-experimental-rgb',source:dataset,rgb_encoding:'uint8-div-255-no-gamma-transform',frames:[{name:'0001.png',rgb:'0.rgb32',sha256:digest(rgb),split:'train',camera:{width:1,height:1,fx:1,fy:1,cx:0,cy:0,world_to_camera:[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]}}]}));
        call.exit();
      }else if(kind==='inspect'){
        assert.equal(options.shell,false);assert.equal(options.detached,true);assert.ok(options.env.VK_DRIVER_FILES);
        if(f.inspectExit){child.stderr.write('{"status":"failed","message":"mock native refusal"}\n');call.exit(f.inspectExit);return}
        const req=JSON.parse(fs.readFileSync(args[1]));const raw=fs.readFileSync(req.checkpoint.path);const meta=Number(raw.readBigUInt64LE(16));
        const header=raw.subarray(0,32),mb=raw.subarray(32,32+meta),m=JSON.parse(mb);
        child.stdout.write(JSON.stringify({schema:'apple-resume-inspection-v1',complete:true,gpuInitialized:false,pinnedRevision:PIN,buildIdentity:f.cap.buildIdentity,binarySha256:req.binary.sha256,checkpoint:{path:req.checkpoint.path,bytes:req.checkpoint.bytes,sha256:req.checkpoint.sha256,headerSha256:digest(header),metadataSha256:digest(mb)},datasetId:req.dataset.sha256,recipeSha256:digest(req.expectedRecipeJSON),rngStateSha256:digest(m.random_state.mt19937_64),recipeArguments:req.recipeArguments,preparedFiles:req.preparedFiles,checks:{crc32:true,finitePayload:true,allAdamMoments:true,strategyState:true,rngRoundTrip:true,recipeMatch:true,datasetPayloads:true,cameraOrder:true}}));
        call.exit(0);
      }else{child.stdout.write('{"stage":"train","iteration":1,"total":3,"loss":0.25,"gaussians":1}\n');if(!f.holdTrain)call.complete()}
    });return child;
  }
  const killImpl=(pid,signal)=>{f.kills.push({pid,signal});const call=f.calls.find(c=>c.child.pid===-pid);if(!call||call.closed)return;queueMicrotask(()=>call.kind==='train'&&signal==='SIGINT'?call.cancelled():call.exit(null,signal))};
  f.createService=()=>createAppleTraining({workRoot:work,validatedTraining:f.validate,binaryPath:bin,pythonPath:python,prepareScriptPath:script,platform:'darwin',spawnImpl,killImpl,cancelGraceMs:15,...f.options});f.service=f.createService();
  t.after(async()=>{await f.service.dispose();await new Promise(r=>setImmediate(r));fs.rmSync(base,{recursive:true,force:true});fs.rmSync(tool,{recursive:true,force:true})});return f;
}
const jobDirs=f=>fs.readdirSync(path.join(f.work,'apple-training')).filter(n=>n.startsWith('apple-'));

test('FAKE completed job: read-only dry run reports eligible without staging, launch, lease or flag changes',async t=>{
  const f=fixture(t),job=f.service.start('approved-run',{iterations:3,experimental:true});
  const done=await finish(f,job.id);assert.equal(done.status,'experimental-complete');assert.equal(done.budgetMiB,24576);
  const before={dirs:jobDirs(f),calls:f.calls.length};
  const result=await f.service.describeResume(job.id,{totalIterations:5});
  assert.equal(result.schema,APPLE_RESUME_ADMISSION_SCHEMA);assert.equal(result.eligible,true,result.reason);assert.equal(result.code,null);
  assert.equal(result.completedIterations,3);assert.equal(result.remainingIterations,2);assert.equal(result.totalIterations,5);
  assert.deepEqual(result.recipe,{loss:'l1',strategy:'fixed-count',depthWeight:0,ssimWeight:0});
  assert.equal(result.identities.buildIdentity,cap.buildIdentity);assert.equal(result.identities.checkpointSha256,done.artifacts.checkpoint.sha256);
  for(const flag of ['resumeAuthorized','readyToLaunch','staged','launched','cudaCheckpointTransfer','productionTraining','fullTrainingParity'])assert.equal(result[flag],false,flag);
  assert.equal(result.nativeInspection.gpuInitialized,false);assert.equal(result.nativeInspection.complete,true);
  // Nothing was created, launched or re-labelled.
  assert.deepEqual(jobDirs(f),before.dirs);assert.equal(fs.existsSync(path.join(f.work,'apple-training/.apple-training-lease.json')),false);
  assert.deepEqual(fs.readdirSync(path.join(f.work,'apple-training/.resume-inspection')),[]);
  assert.deepEqual(f.calls.slice(before.calls).map(c=>c.kind),['capabilities','inventory','inspect']);
  const after=f.service.get(job.id);assert.equal(after.artifacts.checkpoint.resumeAuthorized,false);assert.equal(after.artifacts.checkpoint.nativeStateValidated,false);assert.equal(after.status,'experimental-complete');
  // A second description is independent (fresh inspection, new candidate id).
  const again=await f.service.describeResume(job.id,{totalIterations:6});assert.equal(again.eligible,true);assert.equal(again.remainingIterations,3);
});
test('FAKE cancelled job with a published checkpoint is describable toward a larger total',async t=>{
  const f=fixture(t,{holdTrain:true}),job=f.service.start('approved-run',{iterations:3,experimental:true});
  await wait(()=>f.service.get(job.id).status==='training');f.service.cancel(job.id);
  const done=await finish(f,job.id);assert.equal(done.status,'cancelled');assert.equal(done.exitCode,130);assert.ok(done.artifacts.checkpoint);
  const result=await f.service.describeResume(job.id,{totalIterations:3});
  assert.equal(result.eligible,true,result.reason);assert.equal(result.completedIterations,1);assert.equal(result.remainingIterations,2);
  const conflict=await f.service.describeResume(job.id,{totalIterations:1});assert.equal(conflict.eligible,false);assert.equal(conflict.code,'ITERATION_CONFLICT');
});
test('FAKE totals that do not extend the checkpoint refuse with the policy code',async t=>{
  const f=fixture(t),job=f.service.start('approved-run',{iterations:3,experimental:true});await finish(f,job.id);
  const result=await f.service.describeResume(job.id,{totalIterations:3});assert.equal(result.eligible,false);assert.equal(result.code,'ITERATION_CONFLICT');
});
test('FAKE legacy job without an original runtime observation refuses INCOMPATIBLE_BUILD',async t=>{
  const legacy={...cap};delete legacy.runtimeFileInventory;
  const f=fixture(t,{cap:legacy}),job=f.service.start('approved-run',{iterations:2,experimental:true});const done=await finish(f,job.id);
  assert.equal(done.status,'experimental-complete');assert.equal(done.runtimeProvenance,undefined);
  const result=await f.service.describeResume(job.id,{totalIterations:4});assert.equal(result.eligible,false);assert.equal(result.code,'INCOMPATIBLE_BUILD');
});
test('FAKE record without the original budget refuses instead of assuming the configured one',async t=>{
  const f=fixture(t),job=f.service.start('approved-run',{iterations:2,experimental:true});await finish(f,job.id);
  await f.service.dispose();
  const file=path.join(f.work,'apple-training',job.id,'job.json'),record=JSON.parse(fs.readFileSync(file));delete record.job.budgetMiB;fs.writeFileSync(file,JSON.stringify(record));
  f.service=f.createService();const restored=f.service.get(job.id);assert.equal(restored.status,'experimental-complete');assert.equal(restored.budgetMiB,undefined);
  const result=await f.service.describeResume(job.id,{totalIterations:4});assert.equal(result.eligible,false);assert.equal(result.code,'INCOMPATIBLE_BUILD');assert.match(result.reason,/budget/);
});
test('FAKE native inspection refusal is reported, never bypassed',async t=>{
  const f=fixture(t),job=f.service.start('approved-run',{iterations:2,experimental:true});await finish(f,job.id);
  f.inspectExit=2;const result=await f.service.describeResume(job.id,{totalIterations:4});
  assert.equal(result.eligible,false);assert.equal(result.code,'NATIVE_REFUSED');assert.deepEqual(fs.readdirSync(path.join(f.work,'apple-training/.resume-inspection')),[]);
});
test('FAKE changed original source refuses FOREIGN_SOURCE',async t=>{
  const f=fixture(t),job=f.service.start('approved-run',{iterations:2,experimental:true});await finish(f,job.id);
  fs.appendFileSync(path.join(f.dataset,'images/0001.png'),'edited after training');
  const result=await f.service.describeResume(job.id,{totalIterations:4});assert.equal(result.eligible,false);assert.equal(result.code,'FOREIGN_SOURCE');
});
test('FAKE request shape, unknown job, and active job are refused at the service boundary',async t=>{
  const f=fixture(t,{holdTrain:true}),job=f.service.start('approved-run',{iterations:2,experimental:true});
  await assert.rejects(()=>f.service.describeResume(job.id,{totalIterations:4}),e=>e.statusCode===409);
  await assert.rejects(()=>f.service.describeResume('apple-00000000-0000-4000-8000-000000000000',{totalIterations:4}),e=>e.statusCode===404);
  f.service.cancel(job.id);await finish(f,job.id);
  for(const bad of [{totalIterations:0},{totalIterations:1001},{totalIterations:2,resume:'/tmp/x'},{iterations:2},null,[]])await assert.rejects(()=>f.service.describeResume(job.id,bad),e=>e.statusCode===422);
});
test('runtimeSingleRoot: common root of the renderer/training shader inventories; executable and libraries excluded',()=>{
  const p=(file,i)=>({path:file,canonicalPath:file,kind:'file',links:1,stable:true,device:'1',inode:String(i),stamp:'s',bytes:1,sha256:'a'.repeat(64)});
  const record={schema:'apple-training-runtime-v1',inventories:[
    {key:'executable',root:'/build/training',files:[p('/build/training/lichtfeld_mac_train',1)]},
    {key:'renderer',root:'/build/training/src/rendering/shader',files:[p('/build/training/src/rendering/shader/a.spv',2)]},
    {key:'training',root:'/build/training/training-shaders',files:[p('/build/training/training-shaders/b.spv',3)]},
    {key:'library1',root:'/opt/homebrew/lib',files:[p('/opt/homebrew/lib/libvulkan.dylib',4)]}]};
  const r=runtimeSingleRoot(record);assert.equal(r.root,'/build/training');assert.equal(r.files.length,2);assert.ok(r.files.every(f=>f.path.endsWith('.spv')));assert.match(r.identity,/^[a-f0-9]{64}$/);
  assert.throws(()=>runtimeSingleRoot({...record,inventories:[{key:'renderer',root:'/b',files:[p('/b/y',2)]},{key:'training',root:'/c',files:[p('/c/z',3)]}]}),e=>e.code==='INCOMPATIBLE_BUILD');
});
