import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import {createHash} from 'node:crypto';
import {EventEmitter} from 'node:events';
import {PassThrough} from 'node:stream';
import {createAppleTraining} from './apple-training.mjs';
import {APPLE_RESUME_ADMISSION_SCHEMA} from './apple-training-resume-admission.mjs';
import {APPLE_RESUME_RECORD_SCHEMA, appleResumeScopes, appleResumeRecord, validateAppleResumeRecord, verifyResumedReport, continuationState, handleAppleResumeRoute} from './apple-training-resume-launch.mjs';

// FAKE children only (fixture extended from apple-training-resume-admission.test.mjs).
// The fake trainer honours --resume: it reads the staged checkpoint's metadata,
// continues its iteration/initial-count accounting and writes a checkpoint at
// the new total. The native inspector is a mock that echoes the request. No
// GPU training happens anywhere in this file; real evidence lives in
// APPLE-RESUME-LAUNCH-HANDOFF.md.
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
function metadataFor({iteration,datasetId,build,initial=1,count=1}){
  const recipe=recipeFor(build),schedule={dataset_id:datasetId,loss:'l1',lr_scale:1,ssim_weight:0,recipe,initial_gaussians:initial,refinement_windows:0,total_split:0,total_pruned:0,topology_changes:0,topology_events:[]};
  const arrays=[];for(const [g,n] of [['xyz',3],['sh0',3],['shN',4],['scaling',3],['rotation',4],['opacity',1]])for(const p of ['scene.','m.','v.'])arrays.push({name:p+g,count:n*count});
  return {format:'lichtfeld.mac.fp32.experimental',pinned_ref:PIN,iteration,random_state:{mt19937_64:'SYNTHETIC-TEST-ONLY RNG text; native validation is mocked'},schedule_state:schedule,scene:{count,sh_degree:0,sh_slots:0,center:[0,0,0],radius:1},encoding:'float32-le',arrays};
}
const readMetadata=file=>{const raw=fs.readFileSync(file);return JSON.parse(raw.subarray(32,32+Number(raw.readBigUInt64LE(16))))};
const wait=async predicate=>{const deadline=Date.now()+5000;while(!predicate()){if(Date.now()>deadline)throw Error('Test wait timed out');await new Promise(r=>setTimeout(r,2))}};
const finish=async(f,id)=>{await wait(()=>['failed','cancelled','experimental-complete'].includes(f.service.get(id).status));return f.service.get(id)};
const jobDirs=f=>fs.readdirSync(path.join(f.work,'apple-training')).filter(n=>n.startsWith('apple-'));
const leaseFile=f=>path.join(f.work,'apple-training/.apple-training-lease.json');

function fixture(t,config={}){
  const base=fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(),'apple-resume-launch-FAKE-'))),tool=fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(),'apple-resume-launch-TOOL-')));
  const work=path.join(base,'work'),root=path.join(base,'run'),dataset=path.join(base,'site');
  for(const dir of [work,path.join(root,'artifacts'),path.join(dataset,'sparse/0'),path.join(dataset,'images'),path.join(tool,'renderer'),path.join(tool,'training')])fs.mkdirSync(dir,{recursive:true});
  const bin=path.join(tool,'fake-native'),python=path.join(tool,'fake-python'),script=path.join(tool,'trusted-prep.py');
  for(const p of [bin,python,script])fs.writeFileSync(p,'FAKE fixture only',{mode:0o700});
  for(const n of ['cameras.bin','images.bin'])fs.writeFileSync(path.join(dataset,'sparse/0',n),'FAKE-COLMAP');
  fs.writeFileSync(path.join(dataset,'images/0001.png'),'FAKE image bytes; source identity test only');
  for(const dir of ['renderer','training'])fs.writeFileSync(path.join(tool,dir,'synthetic.spv'),Buffer.alloc(20,4));
  const seedCount=config.seedCount??1,seed=path.join(root,'artifacts/seed.ply');fs.writeFileSync(seed,gaussian(seedCount));
  const splat={path:'seed.ply',bytes:fs.statSync(seed).size,sha256:digest(fs.readFileSync(seed))};
  const f={base,tool,work,root,dataset,seed,splat,calls:[],kills:[],cap:{...cap},...config};
  f.report={status:'success',exitCode:0,sourceDataset:dataset,finalGaussians:seedCount,artifacts:[splat]};
  f.runtimeDescriptor={schema:'apple-runtime-files-v1',pinnedRevision:PIN,buildIdentity:f.cap.buildIdentity,scope:'executable-and-declared-shaders',gpuInitialized:false,runtimeAttested:false,resumeAuthorized:false,
    roots:{executable:tool,renderer:path.join(tool,'renderer'),training:path.join(tool,'training')},
    files:[{kind:'executable',root:'executable',relative:'fake-native',bytes:fs.statSync(bin).size},...['renderer','training'].map(r=>({kind:'shader',root:r,relative:'synthetic.spv',bytes:20}))],
    unobserved:['dynamic-libraries','Vulkan-driver-and-OS','exclusive-writer-lease']};
  f.validate=async id=>{assert.equal(id,'approved-run');return {root,report:f.report,splat:f.splat}};
  const rgb=Buffer.alloc(12);rgb.writeFloatLE(1,0);rgb.writeFloatLE(Math.fround(128/255),4);
  function writeCheckpoint(output,iteration,datasetFile,counts){fs.writeFileSync(path.join(output,'state.lfapple'),checkpointBytes(metadataFor({iteration,datasetId:digest(fs.readFileSync(datasetFile)),build:f.cap.buildIdentity,...counts})))}
  function spawnImpl(binary,args,options){
    const kind=args.includes('--capabilities')?'capabilities':args.includes('--runtime-files-json')?'inventory':args.includes('--inspect-resume-json')?'inspect':args.includes('--experimental')?'train':'prep';
    const child=new EventEmitter();child.pid=900000+f.calls.length;child.stdout=new PassThrough();child.stderr=new PassThrough();
    const arg=n=>args.includes(n)?args[args.indexOf(n)+1]:undefined,call={kind,binary,args,options,child,arg,resumed:args.includes('--resume')};f.calls.push(call);
    call.exit=(code=0,signal=null)=>{if(call.closed)return;call.closed=true;child.stdout.end();child.stderr.end();child.emit('exit',code,signal);child.emit('close',code,signal)};
    // Continuation accounting: a resumed fake starts from the staged checkpoint.
    const start=()=>{if(!call.resumed)return {iteration:0,initial:seedCount,count:seedCount};const m=readMetadata(arg('--resume'));return {iteration:m.iteration,initial:m.schedule_state.initial_gaussians,count:m.scene.count}};
    call.cancelled=()=>{const output=arg('--output'),s=start(),total=Number(arg('--iterations')),at=Math.min(total,s.iteration+1);fs.mkdirSync(output,{recursive:true});fs.writeFileSync(path.join(output,'report.json'),JSON.stringify({status:'cancelled',checkpoint:'state.lfapple',iteration:at}));writeCheckpoint(output,at,arg('--dataset'),{initial:s.initial,count:s.count});call.exit(130)};
    call.complete=()=>{
      const output=arg('--output'),iterations=Number(arg('--iterations')),s=start();fs.mkdirSync(output);
      if(call.resumed)fs.writeFileSync(path.join(output,'trained.ply'),gaussian(s.count));else fs.copyFileSync(arg('--seed-ply'),path.join(output,'trained.ply'));
      const recipe=recipeFor(f.cap.buildIdentity);
      fs.writeFileSync(path.join(output,'report.json'),JSON.stringify({status:'experimental-complete',artifactVerified:true,fullParity:false,strategy:'fixed-count',loss:'l1',optimizer:'dense-fp32',ssimWeight:0,depthWeight:0,regularization:recipe.regularization,refinement:null,iteration:iterations,initialGaussians:f.reportInitial??s.initial,gaussians:s.count,refinementWindows:0,totalSplit:0,totalPruned:0,topologyChanges:0,topologyEvents:[],topologyEventsTruncated:false,buildIdentity:f.cap.buildIdentity,datasetId:digest(fs.readFileSync(arg('--dataset'))),fake:true,resumedFake:call.resumed}));
      writeCheckpoint(output,iterations,arg('--dataset'),{initial:s.initial,count:s.count});call.exit(0);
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
        f.duringInspect?.();
        const req=JSON.parse(fs.readFileSync(args[1]));const raw=fs.readFileSync(req.checkpoint.path);const meta=Number(raw.readBigUInt64LE(16));
        const header=raw.subarray(0,32),mb=raw.subarray(32,32+meta),m=JSON.parse(mb);
        child.stdout.write(JSON.stringify({schema:'apple-resume-inspection-v1',complete:true,gpuInitialized:false,pinnedRevision:PIN,buildIdentity:f.cap.buildIdentity,binarySha256:req.binary.sha256,checkpoint:{path:req.checkpoint.path,bytes:req.checkpoint.bytes,sha256:req.checkpoint.sha256,headerSha256:digest(header),metadataSha256:digest(mb)},datasetId:req.dataset.sha256,recipeSha256:digest(req.expectedRecipeJSON),rngStateSha256:digest(m.random_state.mt19937_64),recipeArguments:req.recipeArguments,preparedFiles:req.preparedFiles,checks:{crc32:true,finitePayload:true,allAdamMoments:true,strategyState:true,rngRoundTrip:true,recipeMatch:true,datasetPayloads:true,cameraOrder:true}}));
        call.exit(0);
      }else{
        if(call.resumed){assert.equal(options.shell,false);assert.ok(!args.includes('--seed-ply'));assert.ok(!args.includes('--seed'));assert.equal(path.dirname(path.dirname(arg('--resume'))),options.cwd);assert.equal(path.dirname(path.dirname(arg('--dataset'))),options.cwd);assert.equal(path.dirname(arg('--output')),options.cwd)}
        child.stdout.write(JSON.stringify({stage:'train',iteration:start().iteration+1,total:Number(arg('--iterations')),loss:0.25,gaussians:start().count})+'\n');
        if(!f.holdTrain)call.complete();
      }
    });return child;
  }
  const killImpl=(pid,signal)=>{f.kills.push({pid,signal});const call=f.calls.find(c=>c.child.pid===-pid);if(!call||call.closed)return;queueMicrotask(()=>call.kind==='train'&&signal==='SIGINT'?call.cancelled():call.exit(null,signal))};
  f.createService=()=>createAppleTraining({workRoot:work,validatedTraining:f.validate,binaryPath:bin,pythonPath:python,prepareScriptPath:script,platform:'darwin',spawnImpl,killImpl,cancelGraceMs:15,...f.options});f.service=f.createService();
  t.after(async()=>{await f.service.dispose();await new Promise(r=>setImmediate(r));fs.rmSync(base,{recursive:true,force:true});fs.rmSync(tool,{recursive:true,force:true})});return f;
}
async function cancelledParent(f,iterations=3){
  f.holdTrain=true;const job=f.service.start('approved-run',{iterations,experimental:true});
  await wait(()=>f.service.get(job.id).status==='training');f.service.cancel(job.id);
  const done=await finish(f,job.id);assert.equal(done.status,'cancelled');assert.equal(done.exitCode,130);assert.ok(done.artifacts.checkpoint);f.holdTrain=false;return done;
}
function assertResumedShape(child,parent,from,total){
  assert.equal(child.parentId,parent.id);assert.equal(child.runId,parent.runId);assert.equal(child.resumedFromIteration,from);assert.equal(child.iterations,total);
  assert.equal(child.resume.schema,APPLE_RESUME_RECORD_SCHEMA);assert.equal(child.resume.parentId,parent.id);assert.equal(child.resume.identities.checkpointSha256,parent.artifacts.checkpoint.sha256);
  assert.match(child.resume.inspectionRequestSha256,/^[a-f0-9]{64}$/);assert.equal(child.resume.invocation.shell,false);assert.ok(child.resume.invocation.args.includes('--resume'));
  for(const flag of ['resumeAuthorized','nativeStateValidated','cudaCheckpointTransfer','productionTraining','fullTrainingParity'])assert.equal(child.resume[flag],false,flag);
  assert.deepEqual(child.config,parent.config);assert.equal(child.budgetMiB,parent.budgetMiB);
}

test('FAKE cancelled job resumes to an absolute total as a new linked job: staged copies, provenance, exact --resume invocation, lease released',async t=>{
  const f=fixture(t),parent=await cancelledParent(f,3);
  const before={dirs:jobDirs(f),calls:f.calls.length};
  const child=await f.service.resume(parent.id,{totalIterations:3});
  assert.notEqual(child.id,parent.id);assertResumedShape(child,parent,1,3);
  assert.ok(['validating','training'].includes(child.status));assert.deepEqual(child.progress,{iteration:1,total:3});
  const done=await finish(f,child.id);assert.equal(done.status,'experimental-complete',done.error);assert.equal(done.artifactVerified,true);assert.equal(done.exitCode,0);
  assert.equal(done.completedIterations,3);assert.equal(done.progress.iteration,3);assert.equal(done.progress.total,3);
  for(const name of ['report','trainedPLY','checkpoint']){assert.equal(done.artifacts[name].verified,true);assert.equal(done.artifacts[name].url,`/api/lichtfeld/apple/jobs/${child.id}?artifact=${name}`)}
  assert.equal(done.artifacts.checkpoint.resumeAuthorized,false);assert.equal(done.artifacts.checkpoint.nativeStateValidated,false);
  // The new checkpoint continued from the parent's: same initial count, new iteration.
  const meta=readMetadata(done.artifacts.checkpoint.path);assert.equal(meta.iteration,3);assert.equal(meta.schedule_state.initial_gaussians,1);
  assert.notEqual(done.artifacts.checkpoint.sha256,parent.artifacts.checkpoint.sha256);
  // Exactly the plan invocation was spawned: capabilities, inventory, inspect, then one train child with --resume.
  assert.deepEqual(f.calls.slice(before.calls).map(c=>c.kind),['capabilities','inventory','inspect','train']);
  const train=f.calls.at(-1);assert.equal(train.resumed,true);assert.deepEqual(train.args,done.resume.invocation.args);assert.equal(train.options.cwd,path.join(f.work,'apple-training',child.id));
  assert.equal(train.arg('--iterations'),'3');assert.equal(train.arg('--budget-mib'),String(parent.budgetMiB));assert.equal(train.arg('--resume'),path.join(train.options.cwd,'resume-input/state.lfapple'));
  // Staged tree: exclusive copies (new inodes) of the checkpoint, prepared data and seed provenance; plus provenance records.
  const dir=train.options.cwd,staged=done.resume.stagedFiles.map(p=>path.relative(dir,p.path)).sort();
  assert.deepEqual(staged,['prepared/0.rgb32','prepared/dataset.json','resume-input/state.lfapple','seed.ply']);
  for(const p of done.resume.stagedFiles){const s=fs.statSync(p.path);assert.equal(s.size,p.bytes);assert.equal(digest(fs.readFileSync(p.path)),p.sha256);assert.equal(s.nlink,1);assert.equal(s.mode&0o777,0o600)}
  assert.equal(fs.statSync(path.join(dir,'resume-input/state.lfapple')).ino!==fs.statSync(parent.artifacts.checkpoint.path).ino,true);
  assert.equal(fs.readFileSync(path.join(dir,'prepared/dataset.json')).equals(fs.readFileSync(path.join(f.work,'apple-training',parent.id,'prepared/dataset.json'))),true);
  assert.equal(fs.statSync(dir).mode&0o777,0o700);assert.ok(done.sourceProvenance?.identity);assert.ok(done.runtimeProvenance?.identity);
  assert.equal(done.sourceProvenance.identity,parent.sourceProvenance.identity);assert.equal(done.runtimeProvenance.identity,parent.runtimeProvenance.identity);
  assert.deepEqual(jobDirs(f).sort(),[...before.dirs,child.id].sort());assert.equal(fs.existsSync(leaseFile(f)),false);
  // The parent is untouched and still terminal; the new job is itself describable.
  const again=f.service.get(parent.id);assert.equal(again.status,'cancelled');assert.equal(again.artifacts.checkpoint.sha256,parent.artifacts.checkpoint.sha256);
  const chain=await f.service.describeResume(child.id,{totalIterations:5});assert.equal(chain.schema,APPLE_RESUME_ADMISSION_SCHEMA);assert.equal(chain.eligible,true,chain.reason);assert.equal(chain.completedIterations,3);assert.equal(chain.parentId,child.id);
  assert.deepEqual(f.service.list('approved-run').map(j=>j.id),[child.id,parent.id]);
});
test('FAKE completed job extends to a larger total; the grandchild resumes the resumed job',async t=>{
  const f=fixture(t),job=f.service.start('approved-run',{iterations:2,experimental:true});const parent=await finish(f,job.id);assert.equal(parent.status,'experimental-complete');
  const child=await f.service.resume(parent.id,{totalIterations:4});assertResumedShape(child,parent,2,4);
  const done=await finish(f,child.id);assert.equal(done.status,'experimental-complete',done.error);assert.equal(done.completedIterations,4);assert.equal(readMetadata(done.artifacts.checkpoint.path).iteration,4);
  const grandchild=await f.service.resume(child.id,{totalIterations:5});assertResumedShape(grandchild,done,4,5);
  const final=await finish(f,grandchild.id);assert.equal(final.status,'experimental-complete',final.error);assert.equal(final.resume.identities.checkpointSha256,done.artifacts.checkpoint.sha256);
  assert.equal(fs.existsSync(leaseFile(f)),false);assert.equal(jobDirs(f).length,3);
});
test('FAKE ineligible request refuses with the policy code before any lease, directory or child',async t=>{
  const f=fixture(t),job=f.service.start('approved-run',{iterations:2,experimental:true});const parent=await finish(f,job.id);
  const before={dirs:jobDirs(f),calls:f.calls.length};
  await assert.rejects(()=>f.service.resume(parent.id,{totalIterations:2}),e=>e.statusCode===422&&e.code==='ITERATION_CONFLICT'&&/Resume refused/.test(e.message)&&e.admission?.eligible===false);
  assert.deepEqual(jobDirs(f),before.dirs);assert.equal(fs.existsSync(leaseFile(f)),false);
  assert.deepEqual(f.calls.slice(before.calls).map(c=>c.kind),['capabilities','inventory','inspect']);
  assert.equal(f.service.get(parent.id).status,'experimental-complete');
  // Boundary refusals mirror the dry run.
  for(const bad of [{totalIterations:0},{totalIterations:2,resume:'/tmp/x'},{iterations:2},null])await assert.rejects(()=>f.service.resume(parent.id,bad),e=>e.statusCode===422);
  await assert.rejects(()=>f.service.resume('apple-00000000-0000-4000-8000-000000000000',{totalIterations:4}),e=>e.statusCode===404);
});
test('FAKE busy launch lease (another cooperating process) refuses 409 and stages nothing',async t=>{
  const f=fixture(t),parent=await cancelledParent(f,3);
  fs.writeFileSync(leaseFile(f),'{"schema":"apple-training-launch-lease-v1","id":"apple-11111111-1111-4111-8111-111111111111","purpose":"training","pid":1}',{mode:0o600});
  const before=jobDirs(f);
  await assert.rejects(()=>f.service.resume(parent.id,{totalIterations:3}),e=>e.code==='APPLE_LEASE_BUSY'&&e.statusCode===409);
  assert.deepEqual(jobDirs(f),before);assert.equal(fs.existsSync(leaseFile(f)),true);
  fs.unlinkSync(leaseFile(f));
  const child=await f.service.resume(parent.id,{totalIterations:3});const done=await finish(f,child.id);assert.equal(done.status,'experimental-complete',done.error);
});
test('FAKE original changed between admission and staging refuses; the new directory is cleaned and the lease released',async t=>{
  const f=fixture(t),parent=await cancelledParent(f,3);
  const report=path.join(f.work,'apple-training',parent.id,'output/report.json');
  f.duringInspect=()=>{fs.appendFileSync(report,' ');f.duringInspect=null};
  const before=jobDirs(f);
  await assert.rejects(()=>f.service.resume(parent.id,{totalIterations:3}),e=>['IDENTITY_MISMATCH','SIZE_LIMIT','SOURCE_CHANGED','STALE_STAGING'].includes(e.code)&&e.statusCode===422);
  assert.deepEqual(jobDirs(f),before);assert.equal(fs.existsSync(leaseFile(f)),false);
  assert.equal(f.calls.filter(c=>c.resumed).length,0);
});
test('FAKE native inspection refusal is reported as a launch refusal, never bypassed',async t=>{
  const f=fixture(t),parent=await cancelledParent(f,3);f.inspectExit=2;const before=jobDirs(f);
  await assert.rejects(()=>f.service.resume(parent.id,{totalIterations:3}),e=>e.code==='NATIVE_REFUSED'&&e.statusCode===422);
  assert.deepEqual(jobDirs(f),before);assert.equal(fs.existsSync(leaseFile(f)),false);assert.deepEqual(fs.readdirSync(path.join(f.work,'apple-training/.resume-inspection')),[]);
});
test('FAKE resumed run that is cancelled publishes a continued checkpoint and remains resumable',async t=>{
  const f=fixture(t),parent=await cancelledParent(f,4);
  f.holdTrain=true;const child=await f.service.resume(parent.id,{totalIterations:4});
  await wait(()=>f.service.get(child.id).status==='training');
  await assert.rejects(()=>f.service.resume(parent.id,{totalIterations:4}),e=>e.statusCode===409);
  await assert.rejects(()=>f.service.describeResume(parent.id,{totalIterations:4}),e=>e.statusCode===409);
  assert.throws(()=>f.service.start('approved-run',{iterations:2,experimental:true}),e=>e.statusCode===409);
  f.service.cancel(child.id);const done=await finish(f,child.id);f.holdTrain=false;
  assert.equal(done.status,'cancelled');assert.equal(done.exitCode,130);assert.equal(done.completedIterations,2);assert.deepEqual(done.progress,{iteration:2,total:4});
  assert.equal(readMetadata(done.artifacts.checkpoint.path).iteration,2);assert.equal(done.artifacts.trainedPLY,undefined);assert.equal(done.parentId,parent.id);
  assert.equal(fs.existsSync(leaseFile(f)),false);
  const again=await f.service.resume(child.id,{totalIterations:4});const final=await finish(f,again.id);assert.equal(final.status,'experimental-complete',final.error);assert.equal(final.resumedFromIteration,2);
});
test('FAKE resumed records restore with their linkage; tampered linkage fails closed',async t=>{
  const f=fixture(t),parent=await cancelledParent(f,3);
  const child=await f.service.resume(parent.id,{totalIterations:3});const done=await finish(f,child.id);assert.equal(done.status,'experimental-complete',done.error);
  await f.service.dispose();f.service=f.createService();
  const restored=f.service.get(child.id);assert.equal(restored.status,'experimental-complete',restored.error);assert.equal(restored.artifactVerified,true);
  assertResumedShape(restored,f.service.get(parent.id),1,3);assert.equal(restored.completedIterations,3);assert.deepEqual(restored.resume,done.resume);
  const chain=await f.service.describeResume(child.id,{totalIterations:5});assert.equal(chain.eligible,true,chain.reason);
  await f.service.dispose();
  const file=path.join(f.work,'apple-training',child.id,'job.json'),record=JSON.parse(fs.readFileSync(file));record.job.resume.resumedFromIteration=0;fs.writeFileSync(file,JSON.stringify(record));
  f.service=f.createService();const bad=f.service.get(child.id);assert.equal(bad.status,'failed');assert.match(bad.error,/linkage/);assert.equal(bad.artifacts,undefined);
  assert.equal(f.service.get(parent.id).status,'cancelled');
});
test('FAKE a resumed job interrupted by a restart is normalized like any other and keeps its linkage',async t=>{
  const f=fixture(t),parent=await cancelledParent(f,3);
  f.holdTrain=true;const child=await f.service.resume(parent.id,{totalIterations:3});await wait(()=>f.service.get(child.id).status==='training');
  const file=path.join(f.work,'apple-training',child.id,'job.json'),saved=JSON.parse(fs.readFileSync(file));assert.equal(saved.job.status,'training');assert.equal(saved.job.parentId,parent.id);
  f.service.cancel(child.id);await finish(f,child.id);f.holdTrain=false;
  fs.writeFileSync(file,JSON.stringify(saved));await f.service.dispose();f.service=f.createService();
  const restored=f.service.get(child.id);assert.equal(restored.status,'cancelled');assert.equal(restored.interrupted,true);assert.equal(restored.parentId,parent.id);assert.equal(restored.artifacts,undefined);
  const refused=await f.service.describeResume(child.id,{totalIterations:5});assert.equal(refused.eligible,false);
});

// Pure helpers.
const proofAt=(file,i)=>({path:file,canonicalPath:file,kind:'file',links:1,stable:true,device:'1',inode:String(i),stamp:'s',bytes:1,sha256:'a'.repeat(64)});
test('appleResumeScopes registers every original under its longest matching root exactly once',()=>{
  const plan={directory:'/jobs/apple-22222222-2222-4222-8222-222222222222',parentId:'apple-11111111-1111-4111-8111-111111111111',originalFiles:[
    proofAt('/jobs/apple-11111111-1111-4111-8111-111111111111/job.json',1),proofAt('/jobs/apple-11111111-1111-4111-8111-111111111111/output/state.lfapple',2),
    proofAt('/site/images/a.png',3),proofAt('/build/lichtfeld_mac_train',4),proofAt('/build/shaders/x.spv',5)]};
  const scopes=appleResumeScopes(plan,{jobDir:'/jobs/apple-11111111-1111-4111-8111-111111111111',sourceRoot:'/site',buildRoot:'/build',runtimeRoot:'/build/shaders'});
  assert.deepEqual(scopes.map(s=>[s.root,[...s.files]]),[['/jobs/apple-11111111-1111-4111-8111-111111111111',['job.json','output/state.lfapple']],['/build/shaders',['x.spv']],['/build',['lichtfeld_mac_train']],['/site',['images/a.png']]]);
  assert.throws(()=>appleResumeScopes(plan,{jobDir:'/jobs/apple-11111111-1111-4111-8111-111111111111',sourceRoot:'/elsewhere',buildRoot:'/build',runtimeRoot:'/build'}),e=>e.code==='INVALID_SCOPE');
  assert.throws(()=>appleResumeScopes(plan,{jobDir:'/jobs/other',sourceRoot:'/site',buildRoot:'/build',runtimeRoot:'/build'}),e=>e.code==='INVALID_SCOPE');
});
test('verifyResumedReport: fixed-count keeps the count; gradient-refine continues totals; restarts refuse',()=>{
  const ids={buildIdentity:'b'.repeat(64),datasetId:'d'.repeat(64)};
  const fixed={totalIterations:6,completedIterations:2,identities:ids},state={iteration:2,sceneCount:10,initialGaussians:10,refinementWindows:0,totalSplit:0,totalPruned:0,topologyChanges:0,strategy:'fixed-count'};
  const ok={status:'experimental-complete',artifactVerified:true,fullParity:false,iteration:6,buildIdentity:ids.buildIdentity,datasetId:ids.datasetId,initialGaussians:10,strategy:'fixed-count',gaussians:10};
  assert.deepEqual(verifyResumedReport(fixed,ok,state,10),{resumedFromIteration:2,completedIterations:6,gaussiansAtCheckpoint:10,finalGaussians:10});
  for(const [patch,final] of [[{iteration:5},10],[{initialGaussians:1},10],[{gaussians:11},11],[{buildIdentity:'c'.repeat(64)},10],[{status:'cancelled'},10]])assert.throws(()=>verifyResumedReport(fixed,{...ok,...patch},state,final),e=>e.code==='INVALID_REPORT');
  const refine={...state,strategy:'gradient-refine',sceneCount:12,initialGaussians:10,refinementWindows:2,totalSplit:3,totalPruned:1,topologyChanges:2},plan={...fixed,totalIterations:400,completedIterations:2};
  const grown={...ok,iteration:400,strategy:'gradient-refine',refinementWindows:4,totalSplit:5,totalPruned:2,topologyChanges:3,gaussians:13};
  assert.equal(verifyResumedReport(plan,grown,refine,13).finalGaussians,13);
  for(const patch of [{totalSplit:2},{refinementWindows:1},{topologyChanges:5},{gaussians:14},{initialGaussians:12}])assert.throws(()=>verifyResumedReport(plan,{...grown,...patch},refine,patch.gaussians??13),e=>e.code==='INVALID_REPORT');
});
test('continuationState requires consistent counters; appleResumeRecord/validateAppleResumeRecord round-trip and refuse tampering',()=>{
  const m=metadataFor({iteration:3,datasetId:'d'.repeat(64),build:'b'.repeat(64),initial:4,count:4});
  assert.deepEqual(continuationState(m),{iteration:3,sceneCount:4,initialGaussians:4,refinementWindows:0,totalSplit:0,totalPruned:0,topologyChanges:0,strategy:'fixed-count'});
  assert.throws(()=>continuationState({...m,scene:{...m.scene,count:5}}),e=>e.code==='CORRUPT_STATE');
  const parentId='apple-11111111-1111-4111-8111-111111111111',id='apple-22222222-2222-4222-8222-222222222222',dir=`/jobs/${id}`;
  const identities=Object.fromEntries(['parentRecordSha256','checkpointSha256','datasetId','sourceIdentity','seedSha256','buildIdentity','binarySha256','runtimeIdentity','recipeSha256','rngStateSha256'].map(k=>[k,'e'.repeat(64)]));
  const plan={schema:'apple-resume-plan-v1',parentId,id,completedIterations:3,totalIterations:6,identities,copies:[{}],invocation:{file:'/build/lichtfeld_mac_train',args:['--experimental','--dataset',`${dir}/prepared/dataset.json`,'--resume',`${dir}/resume-input/state.lfapple`,'--output',`${dir}/output`,'--iterations','6'],cwd:dir,shell:false}};
  const staged=[{path:`${dir}/resume-input/state.lfapple`,bytes:5,sha256:'f'.repeat(64),extra:'dropped'}];
  const record=appleResumeRecord(plan,{inspectionRequestSha256:'1'.repeat(64),stagedFiles:staged});
  assert.equal(record.schema,APPLE_RESUME_RECORD_SCHEMA);assert.equal(record.stagedFiles[0].extra,undefined);assert.equal(record.resumeAuthorized,false);assert.equal(record.nativeStateValidated,false);
  const context={id,iterations:6,parentId,resumedFromIteration:3,jobsRoot:'/jobs'};
  assert.deepEqual(validateAppleResumeRecord(JSON.parse(JSON.stringify(record)),context),JSON.parse(JSON.stringify(record)));
  assert.throws(()=>appleResumeRecord(plan,{inspectionRequestSha256:'nope',stagedFiles:staged}),e=>e.code==='INVALID_PLAN');
  for(const tamper of [r=>{r.resumeAuthorized=true},r=>{r.invocation.args.push('--seed-ply','/x')},r=>{r.invocation.cwd='/jobs/other'},r=>{delete r.identities.rngStateSha256},r=>{r.stagedFiles[0].path='/elsewhere/x'},r=>{r.parentId=id}]){
    const r=JSON.parse(JSON.stringify(record));tamper(r);assert.throws(()=>validateAppleResumeRecord(r,context),e=>e.code==='INVALID_RECORD');
  }
  assert.throws(()=>validateAppleResumeRecord(record,{...context,resumedFromIteration:6,iterations:6}),e=>e.code==='INVALID_RECORD');
});

// Route adapter, exercised through a real loopback HTTP server with the same
// body/json helper semantics as server.mjs and a fake job service.
test('handleAppleResumeRoute: GET dry run, POST launch with a 4 KB cap, same-window guard and error mapping',async t=>{
  const seen=[];const service={
    async describeResume(id,request){seen.push(['describe',id,request]);if(id==='apple-00000000-0000-4000-8000-000000000000')throw Object.assign(Error('Unknown Apple training job'),{statusCode:404});return {schema:APPLE_RESUME_ADMISSION_SCHEMA,dryRun:true,parentId:id,eligible:request.totalIterations===6,code:request.totalIterations===6?null:'ITERATION_CONFLICT',totalIterations:request.totalIterations,resumeAuthorized:false}},
    async resume(id,request){seen.push(['resume',id,request]);if(!Number.isInteger(request.totalIterations))throw Object.assign(Error('Resume launch accepts only {totalIterations:1..1000}'),{statusCode:422});return {id:'apple-22222222-2222-4222-8222-222222222222',parentId:id,status:'validating',resumedFromIteration:2,iterations:request.totalIterations}}};
  const json=(res,status,value)=>{res.writeHead(status,{'Content-Type':'application/json'});res.end(JSON.stringify(value))};
  async function body(req,max){const chunks=[];let bytes=0;for await(const chunk of req){bytes+=chunk.length;if(bytes>max)throw Object.assign(Error('Request too large'),{status:413});chunks.push(chunk)}return JSON.parse(Buffer.concat(chunks).toString('utf8')||'{}')}
  const server=http.createServer(async(req,res)=>{try{const url=new URL(req.url,'http://127.0.0.1');if(await handleAppleResumeRoute({req,res,url,body,json,appleTraining:service}))return;json(res,404,{error:'No such API'})}catch(error){const status=error.status??error.statusCode;json(res,Number.isInteger(status)&&status>=400&&status<600?status:400,{error:error.message})}});
  t.after(()=>server.close());await new Promise(r=>server.listen(0,'127.0.0.1',r));const base=`http://127.0.0.1:${server.address().port}`,id='apple-11111111-1111-4111-8111-111111111111';
  const call=async(pathname,init)=>{const r=await fetch(base+pathname,init);return {status:r.status,data:await r.json()}};
  let r=await call(`/api/lichtfeld/apple/jobs/${id}/resume-admission?totalIterations=6`);assert.equal(r.status,200);assert.equal(r.data.eligible,true);assert.equal(r.data.resumeAuthorized,false);
  r=await call(`/api/lichtfeld/apple/jobs/${id}/resume-admission?totalIterations=2`);assert.equal(r.status,200);assert.equal(r.data.code,'ITERATION_CONFLICT');
  r=await call(`/api/lichtfeld/apple/jobs/${id}/resume-admission?totalIterations=abc`);assert.equal(r.status,200);assert.deepEqual(seen.at(-1),['describe',id,{totalIterations:'abc'}]);
  r=await call(`/api/lichtfeld/apple/jobs/apple-00000000-0000-4000-8000-000000000000/resume-admission?totalIterations=6`);assert.equal(r.status,404);
  r=await call(`/api/lichtfeld/apple/jobs/${id}/resume`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({totalIterations:6})});assert.equal(r.status,202);assert.equal(r.data.parentId,id);assert.deepEqual(seen.at(-1),['resume',id,{totalIterations:6}]);
  r=await call(`/api/lichtfeld/apple/jobs/${id}/resume`,{method:'POST',headers:{'Content-Type':'text/plain'},body:'{}'});assert.equal(r.status,403);
  r=await call(`/api/lichtfeld/apple/jobs/${id}/resume`,{method:'POST',headers:{'Content-Type':'application/json','Sec-Fetch-Site':'cross-site'},body:'{}'});assert.equal(r.status,403);
  r=await call(`/api/lichtfeld/apple/jobs/${id}/resume`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({totalIterations:6,pad:'x'.repeat(5000)})});assert.equal(r.status,413);
  r=await call(`/api/lichtfeld/apple/jobs/${id}/resume`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({totalIterations:'6'})});assert.equal(r.status,422);
  r=await call(`/api/lichtfeld/apple/jobs/${id}/resume`);assert.equal(r.status,404);
  r=await call(`/api/lichtfeld/apple/jobs/${id}/resume-admission`,{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});assert.equal(r.status,404);
});

// UI controller: the affordance is a dry run whose result gates one confirmed
// launch of exactly the admitted total; fake fetch only.
test('UI controller: Resume… shows the dry run, Confirm launches only the admitted total, busy/foreign jobs are ignored',async()=>{
  const {createAppleTrainingController}=await import('./apple-training-ui.js');
  const parent='apple-11111111-1111-4111-8111-111111111111',child='apple-22222222-2222-4222-8222-222222222222',runId='approved-run';
  const checkpoint={verified:true,bytes:5,sha256:'c'.repeat(64),url:`/api/lichtfeld/apple/jobs/${parent}?artifact=checkpoint`};
  const job={id:parent,runId,status:'cancelled',exitCode:130,iterations:3,productionTraining:false,fullTrainingParity:false,artifacts:{checkpoint},progress:{iteration:1,total:3}};
  const calls=[];let states=[];
  const reply=value=>({ok:true,json:async()=>value});
  const c=createAppleTrainingController({runId,schedule:()=>0,unschedule:()=>{},onChange:s=>states.push(s),fetchImpl:async(url,options)=>{calls.push([url,options?.body]);
    if(url==='/api/lichtfeld/apple')return reply({...cap,available:true});if(url.startsWith('/api/lichtfeld/apple/jobs?'))return reply([job]);
    if(url.endsWith('/resume-admission?totalIterations=3'))return reply({schema:APPLE_RESUME_ADMISSION_SCHEMA,dryRun:true,parentId:parent,eligible:true,code:null,completedIterations:1,remainingIterations:2,totalIterations:3,resumeAuthorized:false,readyToLaunch:false,staged:false,launched:false});
    if(url.endsWith('/resume-admission?totalIterations=1'))return reply({schema:APPLE_RESUME_ADMISSION_SCHEMA,dryRun:true,parentId:parent,eligible:false,code:'ITERATION_CONFLICT',reason:'no',totalIterations:1,resumeAuthorized:false});
    if(url===`/api/lichtfeld/apple/jobs/${parent}/resume`)return reply({...job,id:child,status:'training',parentId:parent,resumedFromIteration:1,artifacts:{},progress:{iteration:1,total:3}});
    if(url===`/api/lichtfeld/apple/jobs/${child}`)return reply({...job,id:child,status:'experimental-complete',artifactVerified:true,parentId:parent,resumedFromIteration:1,artifacts:{},progress:{iteration:3,total:3}});
    throw Error('unexpected '+url)}});
  await c.check();assert.equal(c.getState().status,'cancelled');assert.equal(c.getState().job.id,parent);
  await c.resume(3);assert.equal(calls.some(([u])=>u.endsWith('/resume')),false,'confirm without a dry run does nothing');
  await c.describeResume(1);assert.equal(c.getState().resumeAdmission.eligible,false);assert.match(c.getState().message,/ITERATION_CONFLICT/);
  await c.resume(1);assert.equal(calls.some(([u])=>u.endsWith('/resume')),false,'refused admission never launches');
  await c.describeResume(3);assert.equal(c.getState().resumeAdmission.eligible,true);assert.match(c.getState().message,/1 → 3 iterations/);
  await c.resume(4);assert.equal(calls.some(([u])=>u.endsWith('/resume')),false,'a different total than the admitted one never launches');
  await c.resume(3);const launch=calls.find(([u])=>u.endsWith('/resume'));assert.deepEqual(JSON.parse(launch[1]),{totalIterations:3});
  assert.equal(c.getState().job.id,child);assert.equal(c.getState().status,'training');assert.match(c.getState().message,/resumed from iteration 1 of apple-1111/);assert.equal(c.getState().resumeAdmission,null);
  await c.poll();assert.equal(c.getState().status,'experimental-complete');
  await c.describeResume(3);assert.equal(c.getState().resumeAdmission,null,'a job without a verified checkpoint is not resumable');
  c.dispose();
});
