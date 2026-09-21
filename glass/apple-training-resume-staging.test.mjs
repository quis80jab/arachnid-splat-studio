import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import {createHash} from 'node:crypto';
import {createAppleResumeIO} from './apple-training-resume-io.mjs';
import {prepareAppleResumePlan,validateAppleResumeStaging} from './apple-training-resume.mjs';
import {createAppleResumeStager} from './apple-training-resume-staging.mjs';
import {acquireAppleTrainingLease} from './apple-training-launch-lease.mjs';

const ID='apple-11111111-1111-4111-8111-111111111111',NEW='apple-22222222-2222-4222-8222-222222222222';
const PIN='02f40876803a2cfb78c9602be2dc05a4e433280f',BUILD='a'.repeat(64);
const sha=b=>createHash('sha256').update(b).digest('hex'),json=o=>Buffer.from(JSON.stringify(o));
const inventory=(root,files)=>sha(json(files.map(f=>[f.path.slice(root.length+1),f.bytes,f.sha256]).sort((a,b)=>a[0]<b[0]?-1:a[0]>b[0]?1:0)));
const artifact=p=>({path:p.path,bytes:p.bytes,sha256:p.sha256,verified:true});
const wire=({path,bytes,sha256})=>({path,bytes,sha256});
async function rejects(codes,fn){await assert.rejects(fn,e=>[codes].flat().includes(e.code),String(codes));}
async function absent(file){await assert.rejects(fs.lstat(file),{code:'ENOENT'});}
function crc(b){let c=0xffffffff;for(const n of b){c^=n;for(let i=0;i<8;i++)c=(c>>>1)^((c&1)?0xedb88320:0);}return(c^0xffffffff)>>>0;}

// Independent SYNTHETIC bytes. Native inspection is explicitly mocked, but the
// plan is truly issued by the unmodified policy from actual filesystem proofs.
// No fake IO stats, spawned process, native/GPU fixture or completed resume.
async function fixture(t,{depth=false,refine=false,completed=false}={}){
  const outer=await fs.mkdtemp(path.join(await fs.realpath(os.tmpdir()),'apple-staging-'));
  t.after(()=>fs.rm(outer,{recursive:true,force:true})); // test fixture owner only
  const jobs=`${outer}/jobs`,job=`${jobs}/${ID}`,source=`${outer}/source`,build=`${outer}/build`;
  for(const p of [jobs,job,source,build])await fs.mkdir(p,{mode:0o700});
  const saved=new Map();
  async function put(file,b){b=Buffer.isBuffer(b)?b:json(b);await fs.mkdir(path.dirname(file),{recursive:true,mode:0o700});await fs.writeFile(file,b,{mode:0o600});saved.set(file,Buffer.from(b));return file;}
  async function proof(file,asJSON=false){const io=await createAppleResumeIO({root:path.dirname(file),files:{f:{relative:path.basename(file)}}});return asJSON?io.readJSON('f'):io.hashFile('f');}
  const binary=await proof(await put(`${build}/native`,Buffer.from('synthetic never-executed binary')));
  const runtime=[await proof(await put(`${build}/shaders/a.spv`,Buffer.from('synthetic shader')))];
  const sourceFiles=[];for(const name of ['sparse/0/cameras.bin','sparse/0/images.bin','images/z.png','images/a.png'])sourceFiles.push(await proof(await put(`${source}/${name}`,Buffer.from(`SYNTHETIC ${name}`))));
  const seedBytes=Buffer.alloc(128*1024+7);for(let i=0;i<seedBytes.length;i++)seedBytes[i]=i%251;
  const seed=await proof(await put(`${job}/seed.ply`,seedBytes));
  const provenance={type:'sensor',auditId:'synthetic-staging-test'};
  const depthManifest=depth?await proof(await put(`${job}/sensor-depth/manifest.json`,{schema_version:1,kind:'lichtfeld-apple-metric-depth',dataset:source,source:provenance}),true):undefined;
  const payloads=[],frames=[];
  for(const [i,name]of ['z.png','a.png'].entries()){
    const rgb=Buffer.alloc(12),rgb8=Buffer.from([255,128,0]);rgb.writeFloatLE(1);rgb.writeFloatLE(Math.fround(128/255),4);
    const stem=i?'a':'z',p=await proof(await put(`${job}/prepared/${stem}.rgb32`,rgb)),p8=await proof(await put(`${job}/prepared/${stem}.rgb8`,rgb8));payloads.push(p,p8);
    const f={name,rgb:`${stem}.rgb32`,sha256:p.sha256,rgb8:`${stem}.rgb8`,rgb8_sha256:p8.sha256,split:i?'holdout':'train',camera:{width:1,height:1,fx:1,fy:1,cx:0,cy:0,world_to_camera:[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]}};
    if(depth){const z=Buffer.alloc(4);z.writeFloatLE(2);const dp=await proof(await put(`${job}/prepared/${stem}.depth32`,z));payloads.push(dp);Object.assign(f,{depth:`${stem}.depth32`,depth_sha256:dp.sha256,depth_valid_pixels:1,depth_source_timestamp_ns:String(i+1)});}
    frames.push(f);
  }
  const dataset={schema_version:1,kind:'lichtfeld-apple-experimental-rgb',source,rgb_encoding:'uint8-div-255-no-gamma-transform',frames};
  if(depth)dataset.depth={units:'m',representation:'camera-z',registeredTo:'color',registrationVerified:true,manifestSha256:depthManifest.sha256,provenance};
  const manifest=await proof(await put(`${job}/prepared/dataset.json`,dataset),true);
  const recipe={version:2,backend:'apple-vulkan-experimental',build_identity:BUILD,sampling:'mt19937_64-modulo-training-count',rates:[.000032,.005,.00025,.01,.002,.05],adam_beta1:.9,adam_beta2:.999,adam_epsilon:1e-15,loss:'l1-ssim',ssim_weight:Math.fround(.2),depth_weight:depth?Math.fround(.1):0,regularization:{scaleWeight:Math.fround(.03),opacityWeight:Math.fround(.02),parameterization:'activated-mean-raw-gradient'},rasterizer:'vulkan-pinhole',optimizer:'dense-fp32',precision:'fp32-precise',strategy:refine?'gradient-refine':'fixed-count',refinement:refine?{maxGaussians:100,refineEvery:2,growFraction:Math.fround(.1),gradientThreshold:Math.fround(.0002),pruneOpacity:Math.fround(1/255),selection:'max-normalized-screen-gradient-topk-stable-ties',split:'pinned-long-axis'}:null};
  const arrays=[];for(const [g,n]of [['xyz',3],['sh0',3],['shN',4],['scaling',3],['rotation',4],['opacity',1]])for(const p of ['scene.','m.','v.'])arrays.push({name:p+g,count:n});if(refine)arrays.push({name:'strategy.refinement_scores',count:1});
  const schedule={dataset_id:manifest.sha256,loss:'l1-ssim',lr_scale:2,ssim_weight:recipe.ssim_weight,recipe,initial_gaussians:1,refinement_windows:refine?2:0,total_split:0,total_pruned:0,topology_changes:0,topology_events:[]};
  const metadata={format:'lichtfeld.mac.fp32.experimental',pinned_ref:PIN,iteration:4,random_state:{mt19937_64:'SYNTHETIC invalid RNG; native validation is mocked'},schedule_state:schedule,scene:{count:1,sh_degree:0,sh_slots:0,center:[0,0,0],radius:1},encoding:'float32-le',arrays};
  const mb=json(metadata),header=Buffer.from('4c46564b43503031010000002000000000000000000000000000000000000000','hex');header.writeUInt32LE(refine?2:1,8);header.writeBigUInt64LE(BigInt(mb.length),16);header.writeBigUInt64LE(BigInt(refine?220:216),24);
  const payload=Buffer.alloc(refine?220:216);for(let i=0;i<payload.length;i+=4)payload.writeFloatLE((i+1)/1024,i);const body=Buffer.concat([header,mb,payload]),tail=Buffer.alloc(4);tail.writeUInt32LE(crc(body));
  const cp=await proof(await put(`${job}/output/state.lfapple`,Buffer.concat([body,tail])));
  const status=completed?'experimental-complete':'cancelled',total=completed?4:5;
  const reportValue=completed?{status,iteration:4,fullParity:false,artifactVerified:true,buildIdentity:BUILD,datasetId:manifest.sha256,gaussians:1,strategy:recipe.strategy,optimizer:recipe.optimizer,loss:recipe.loss,ssimWeight:recipe.ssim_weight,depthWeight:recipe.depth_weight,regularization:recipe.regularization,refinement:recipe.refinement,initialGaussians:1,refinementWindows:schedule.refinement_windows,totalSplit:0,totalPruned:0,topologyChanges:0,topologyEvents:[],topologyEventsTruncated:false}:{status,iteration:4,checkpoint:'state.lfapple'};
  const report=await proof(await put(`${job}/output/report.json`,reportValue),true),ply=await proof(await put(`${job}/output/trained.ply`,Buffer.from('synthetic published PLY')));
  const config={strategy:recipe.strategy,loss:recipe.loss,depthWeight:depth?.1:0,lrScale:2,ssimWeight:recipe.ssim_weight,scaleReg:.03,opacityReg:.02};if(refine)Object.assign(config,{maxGaussians:100,refineEvery:2,growFraction:.1,gradientThreshold:.0002,pruneOpacity:1/255});
  const j={id:ID,runId:'fixture-run',iterations:total,status,finishedAt:'2026-09-20T01:00:00Z',experimental:true,productionTraining:false,fullTrainingParity:false,exitCode:completed?0:130,buildIdentity:BUILD,config,artifactVerified:completed,progress:{iteration:4,total},artifacts:{checkpoint:artifact(cp)}};
  if(completed)Object.assign(j.artifacts,{report:artifact(report),trainedPLY:artifact(ply)});if(depth)j.depthSource=wire(depthManifest);
  const record=await proof(await put(`${job}/job.json`,{schemaVersion:1,job:j}),true);
  const recipeArgs=['--loss','l1-ssim','--lr-scale','2','--depth-weight',String(recipe.depth_weight),'--scale-reg','0.029999999329447746','--opacity-reg','0.019999999552965164','--ssim-weight','0.20000000298023224','--strategy',recipe.strategy];
  if(refine)recipeArgs.push('--max-gaussians','100','--refine-every','2','--grow-fraction','0.10000000149011612','--gradient-threshold','0.00019999999494757503','--prune-opacity','0.003921568859368563');
  const native={schema:'apple-resume-inspection-v1',complete:true,gpuInitialized:false,pinnedRevision:PIN,buildIdentity:BUILD,binarySha256:binary.sha256,checkpoint:{...wire(cp),headerSha256:sha(header),metadataSha256:sha(mb)},datasetId:manifest.sha256,recipeSha256:sha(json(recipe)),rngStateSha256:sha(Buffer.from(metadata.random_state.mt19937_64)),recipeArguments:recipeArgs,preparedFiles:[manifest,...payloads].map(wire),checks:{crc32:true,finitePayload:true,allAdamMoments:true,strategyState:true,rngRoundTrip:true,recipeMatch:true,datasetPayloads:true,cameraOrder:true}};
  const trusted={parent:{id:ID,jobsRoot:jobs,authorized:true,quiescent:true,recordSha256:record.sha256,record,report,trainedPLY:ply,seed,depthManifest,binarySha256:binary.sha256,budgetMiB:512,sourceIdentity:inventory(source,sourceFiles),runtimeIdentity:inventory(`${build}/shaders`,runtime)},checkpoint:{header,metadataBytes:mb,file:cp},prepared:{manifest,files:payloads},source:{authorized:true,runId:'fixture-run',root:source,identity:inventory(source,sourceFiles),files:sourceFiles,seed:{...artifact(seed),gaussians:1}},build:{file:binary,runtimeRoot:`${build}/shaders`,runtimeFiles:runtime,capabilities:{schemaVersion:1,cudaRuntimeRequired:false,pinnedRevision:PIN,buildIdentity:BUILD,backend:'apple-vulkan-experimental',experimentalTraining:true,productionTraining:false,fullTrainingParity:false,cudaCheckpointTransfer:false,strategies:['fixed-count','gradient-refine'],losses:['l1','l2','l1-ssim'],checkpointFormat:'apple-fp32-v1',refinementCheckpointFormat:'apple-fp32-v2'}},destination:{jobsRoot:jobs,rootCanonical:jobs,id:NEW,absent:true},nativeInspection:native};
  const plan=prepareAppleResumePlan(trusted,{parentId:ID,totalIterations:6});
  const scopes=[job,source,`${build}/shaders`,build].map(root=>({root,files:plan.originalFiles.filter(p=>path.dirname(p.path)===root||p.path.startsWith(root+'/')&&!(root===build&&p.path.startsWith(`${build}/shaders/`))).map(p=>p.path.slice(root.length+1))}));
  const lease={held:true,phases:[]};const stagingConfig={plan,jobsRoot:jobs,originalScopes:scopes,assertLaunchLease:({plan:p,jobsRoot:r,phase})=>{assert.equal(p,plan);assert.equal(r,jobs);lease.phases.push(phase);return lease.held;},limits:{chunkBytes:4096,timeoutMs:10000,cleanupTimeoutMs:10000}};
  return{outer,jobs,job,source,build,plan,stagingConfig,saved,lease,recipeArgs,trusted};
}
async function originalsUnchanged(f){for(const [file,b]of f.saved)assert.deepEqual(await fs.readFile(file),b,`unchanged original ${file}`);}
async function stager(f,extra={}){return createAppleResumeStager({...f.stagingConfig,...extra});}

test('real cooperative launch lease protects synthetic resume staging and remains held for the future launcher',async t=>{
  const f=await fixture(t),lease=acquireAppleTrainingLease({jobsRoot:f.jobs,id:f.plan.id,purpose:'resume'});
  t.after(()=>lease.release());
  const s=await stager(f,{assertLaunchLease:({plan,jobsRoot})=>jobsRoot===lease.jobsRoot&&lease.isHeldFor(plan.id)});
  const launch=await s.stage();assert.equal(launch.readyToLaunch,true);assert.equal(lease.isHeldFor(f.plan.id),true);
  assert.throws(()=>acquireAppleTrainingLease({jobsRoot:f.jobs,id:ID}),e=>e.code==='APPLE_LEASE_BUSY');
  await absent(f.plan.output);await originalsUnchanged(f);lease.release();
});
test('real reservation replacement during synthetic resume copy quarantines files and withholds launch',async t=>{
  const f=await fixture(t),lease=acquireAppleTrainingLease({jobsRoot:f.jobs,id:f.plan.id,purpose:'resume'});
  t.after(()=>{try{lease.release()}catch{}});const reservation=path.join(f.jobs,'.apple-training-lease.json');let replaced=false;
  const s=await stager(f,{assertLaunchLease:({plan,jobsRoot})=>jobsRoot===lease.jobsRoot&&lease.isHeldFor(plan.id),hooks:async e=>{
    if(e.phase==='afterWrite'&&!replaced){replaced=true;await fs.rename(reservation,reservation+'.original');await fs.writeFile(reservation,'FOREIGN reservation',{mode:0o600})}
  }});
  await assert.rejects(()=>s.stage(),e=>e.code==='CLEANUP_REQUIRED'&&e.cause.code==='LEASE_LOST');
  assert.equal(replaced,true);assert.equal(await fs.readFile(reservation,'utf8'),'FOREIGN reservation');
  assert.ok(await fs.stat(f.plan.directory));await absent(f.plan.output);await originalsUnchanged(f);
});

for(const mode of [{},{refine:true},{depth:true},{completed:true,refine:true,depth:true}])test(`real exclusive staging from SYNTHETIC in-process plan ${JSON.stringify(mode)}`,async t=>{
  const f=await fixture(t,mode),chunks=[];
  const s=await stager(f,{hooks:e=>{if(e.phase==='afterWrite')chunks.push(e.bytesWritten);}}),launch=await s.stage();
  assert.equal(launch.schema,'apple-resume-launch-v1');assert.equal(launch.readyToLaunch,true);assert.equal(launch.plan,f.plan);assert.equal(launch.invocation,f.plan.invocation);assert.ok(Object.isFrozen(launch));
  assert.equal(launch.invocation.shell,false);assert.deepEqual(launch.invocation.args.slice(11),f.recipeArgs);assert.equal(launch.invocation.args.includes('--seed'),false);
  assert.equal((await fs.stat(f.plan.directory)).mode&0o7777,0o700);await absent(f.plan.output);
  assert.ok(chunks.length>32);assert.ok(chunks.every(n=>n>0&&n<=4096));
  const oldInodes=new Set(f.plan.originalFiles.map(p=>`${p.device}:${p.inode}`)),newInodes=new Set();
  for(const c of f.plan.copies){const b=await fs.readFile(c.destination),stat=await fs.stat(c.destination,{bigint:true});assert.deepEqual(b,f.saved.get(c.source.path));assert.equal(sha(b),c.source.sha256);assert.equal(stat.nlink,1n);assert.equal(stat.mode&0o7777n,0o600n);assert.ok(!oldInodes.has(`${stat.dev}:${stat.ino}`));newInodes.add(`${stat.dev}:${stat.ino}`);}
  assert.equal(newInodes.size,f.plan.copies.length);assert.equal(f.lease.phases.at(-1),'commit');await originalsUnchanged(f);
  assert.throws(()=>validateAppleResumeStaging(f.plan,{}),e=>e.code==='UNTRUSTED_PLAN');await rejects('UNTRUSTED_PLAN',()=>s.stage());
});
test('serialized, cloned or fabricated plans refuse before any reservation',async t=>{
  const f=await fixture(t);for(const plan of [JSON.parse(JSON.stringify(f.plan)),structuredClone(f.plan),{},undefined])await rejects('UNTRUSTED_PLAN',()=>stager(f,{plan}));await absent(f.plan.directory);await originalsUnchanged(f);
});
test('only explicit parent lease truth is accepted; async claims and unknown options refuse',async t=>{
  const f=await fixture(t);for(const assertLaunchLease of [()=>false,()=>undefined,()=>({held:true}),async()=>true,()=>{throw new Error('lease lost');}])await rejects('LEASE_LOST',()=>stager(f,{assertLaunchLease}));
  await rejects('INVALID_OPTIONS',()=>stager(f,{assertLaunchLease:undefined}));await rejects('INVALID_OPTIONS',()=>stager(f,{clientPath:f.job}));
  const s=await stager(f);for(const o of [{output:'/elsewhere'},{plan:f.plan},{signal:'bad'},{launchLockHeld:true}])await rejects('INVALID_OPTIONS',()=>s.stage(o));await absent(f.plan.directory);
});
for(const [label,change]of [
  ['missing registration',ss=>ss[0].files.pop()],['duplicate registration',ss=>ss[0].files.push(ss[0].files[0])],
  ['extra registration',ss=>ss[0].files.push('unknown')],['traversal',ss=>ss[0].files[0]='../outside'],['absolute path',ss=>ss[0].files[0]='/outside']
])test(`scope refuses ${label} before writing`,async t=>{
  const f=await fixture(t),scopes=structuredClone(f.stagingConfig.originalScopes);change(scopes);await rejects('INVALID_SCOPE',()=>stager(f,{originalScopes:scopes}));await absent(f.plan.directory);
});
test('mutable caller configuration cannot redirect registered copies',async t=>{
  const f=await fixture(t),creating=stager(f);f.stagingConfig.originalScopes[0].root='/foreign';f.stagingConfig.originalScopes[0].files.length=0;f.stagingConfig.limits.copyBytes=1;
  assert.equal((await(await creating).stage()).readyToLaunch,true);await originalsUnchanged(f);
});
for(const key of ['fileBytes','copyBytes','originalBytes','originalFiles','copies','scopes'])test(`${key} preflight bound refuses without reservation`,async t=>{
  const f=await fixture(t);await rejects(['SIZE_LIMIT','INVALID_SCOPE'],()=>stager(f,{limits:{[key]:1}}));await absent(f.plan.directory);
});
test('invalid limits, wrong jobs root and writable jobs root refuse',async t=>{
  const f=await fixture(t);for(const limits of [{chunkBytes:0},{chunkBytes:1024**2+1},{timeoutMs:300001},{future:1}])await rejects('INVALID_OPTIONS',()=>stager(f,{limits}));
  await rejects('UNSAFE_DESTINATION',()=>stager(f,{jobsRoot:f.outer}));await fs.chmod(f.jobs,0o777);await rejects('UNSAFE_DESTINATION',()=>stager(f));await absent(f.plan.directory);
});
for(const kind of ['directory','file','symlink'])test(`existing destination ${kind} is untouched`,async t=>{
  const f=await fixture(t);if(kind==='directory')await fs.mkdir(f.plan.directory);else if(kind==='file')await fs.writeFile(f.plan.directory,'unowned');else await fs.symlink(f.job,f.plan.directory);
  const s=await stager(f);await rejects('PATH_EXISTS',()=>s.stage());assert.ok(await fs.lstat(f.plan.directory));if(kind==='file')assert.equal(await fs.readFile(f.plan.directory,'utf8'),'unowned');await originalsUnchanged(f);
});
test('exclusive mkdir loses a deterministic reservation race without adopting or deleting the winner',async t=>{
  const f=await fixture(t),s=await stager(f,{hooks:async e=>{if(e.phase==='beforeReservation'){await fs.mkdir(f.plan.directory);await fs.writeFile(`${f.plan.directory}/winner`,'unowned');}}});
  await rejects('EEXIST',()=>s.stage());assert.equal(await fs.readFile(`${f.plan.directory}/winner`,'utf8'),'unowned');await originalsUnchanged(f);
});
test('pre-aborted and lost-before-reservation operations perform no writes',async t=>{
  const f=await fixture(t),s=await stager(f),controller=new AbortController();controller.abort();await rejects('ABORTED',()=>s.stage({signal:controller.signal}));await absent(f.plan.directory);
  const g=await fixture(t),x=await stager(g);g.lease.held=false;await rejects('LEASE_LOST',()=>x.stage());await absent(g.plan.directory);
});
for(const phase of ['destinationOpened','afterWrite','copyComplete'])test(`fault at ${phase} removes only proved owned empty/partial/full copies`,async t=>{
  const f=await fixture(t);let faulted=false;const s=await stager(f,{hooks:e=>{if(e.phase===phase&&!faulted){faulted=true;throw Object.assign(new Error('deterministic failure'),{code:'INJECTED_FAULT'});}}});
  await rejects('INJECTED_FAULT',()=>s.stage());assert.equal(faulted,true);await absent(f.plan.directory);await originalsUnchanged(f);await rejects('STAGING_ALREADY_ATTEMPTED',()=>s.stage());await rejects('STAGING_ALREADY_ATTEMPTED',()=>stager(f));
});
test('cancellation mid-stream cleans owned partial data and preserves original bytes',async t=>{
  const f=await fixture(t),controller=new AbortController(),s=await stager(f,{hooks:e=>{if(e.phase==='afterWrite'&&e.destination.endsWith('/seed.ply'))controller.abort();}});
  await rejects('ABORTED',()=>s.stage({signal:controller.signal}));await absent(f.plan.directory);await originalsUnchanged(f);
});
test('deadline observed after a deterministic slow hook cleans its partial tree',async t=>{
  const f=await fixture(t),s=await stager(f,{limits:{timeoutMs:500,cleanupTimeoutMs:10000},hooks:async e=>{if(e.phase==='destinationOpened')await new Promise(r=>setTimeout(r,510));}});
  await rejects('TIME_LIMIT',()=>s.stage());await absent(f.plan.directory);await originalsUnchanged(f);
});
for(const phase of ['afterWrite','beforeFinalValidation'])test(`lease loss at ${phase} quarantines staging and returns no launch`,async t=>{
  const f=await fixture(t),s=await stager(f,{hooks:e=>{if(e.phase===phase)f.lease.held=false;}});
  await assert.rejects(()=>s.stage(),e=>e.code==='CLEANUP_REQUIRED'&&e.cause.code==='LEASE_LOST'&&e.cleanupCause.code==='LEASE_LOST'&&e.directory===f.plan.directory);assert.ok(await fs.stat(f.plan.directory));await originalsUnchanged(f);
});
test('lease loss in the final synchronous assertion refuses policy consumption and launch',async t=>{
  const f=await fixture(t),s=await stager(f,{assertLaunchLease:({phase})=>phase!=='commit'});await rejects('LEASE_LOST',()=>s.stage());await absent(f.plan.directory);
  assert.throws(()=>validateAppleResumeStaging(f.plan,undefined),e=>e.code==='UNSAFE_DESTINATION');await originalsUnchanged(f);
});
for(const kind of ['bytes','symlink','hardlink','inode'])test(`original ${kind} mutation after planning refuses before reservation`,async t=>{
  const f=await fixture(t),file=`${f.job}/seed.ply`;if(kind==='bytes')await fs.writeFile(file,Buffer.alloc(f.saved.get(file).length));else if(kind==='hardlink')await fs.link(file,`${f.job}/link`);else{await fs.rename(file,file+'.old');if(kind==='symlink')await fs.symlink(file+'.old',file);else await fs.writeFile(file,f.saved.get(file));}
  const s=await stager(f);await rejects(['IDENTITY_MISMATCH','UNSAFE_FILE','UNSTABLE_FILE'],()=>s.stage());await absent(f.plan.directory);
});
test('original same-size change during streaming is detected and destination alone is cleaned',async t=>{
  const f=await fixture(t),file=`${f.job}/seed.ply`,changed=Buffer.alloc(f.saved.get(file).length,0x55);let once=false;
  const s=await stager(f,{hooks:async e=>{if(e.phase==='afterRead'&&e.source===file&&!once){once=true;await fs.writeFile(file,changed);}}});
  await rejects('SOURCE_CHANGED',()=>s.stage());assert.equal(once,true);await absent(f.plan.directory);assert.deepEqual(await fs.readFile(file),changed);
});
for(const target of ['runtime','record','source','publishedPLY'])test(`final revalidation includes uncopied ${target}`,async t=>{
  const f=await fixture(t,{completed:true}),file={runtime:`${f.build}/shaders/a.spv`,record:`${f.job}/job.json`,source:`${f.source}/images/z.png`,publishedPLY:`${f.job}/output/trained.ply`}[target];
  const s=await stager(f,{hooks:async e=>{if(e.phase==='beforeFinalValidation'){const b=await fs.readFile(file);b[0]^=1;await fs.writeFile(file,b);}}});
  await rejects(['IDENTITY_MISMATCH','UNSTABLE_FILE'],()=>s.stage());await absent(f.plan.directory);
});
for(const kind of ['file','empty-directory','output','request-hardlink','replacement-file','replacement-directory'])test(`unowned or replaced ${kind} is quarantined without risky deletion`,async t=>{
  const f=await fixture(t),s=await stager(f,{hooks:async e=>{if(e.phase!=='beforeFinalValidation')return;const destination=f.plan.copies[0].destination;
    if(kind==='file')await fs.writeFile(`${f.plan.directory}/foreign`,'retain');
    if(kind==='empty-directory')await fs.mkdir(`${f.plan.directory}/empty`);
    if(kind==='output')await fs.mkdir(f.plan.output);
    if(kind==='request-hardlink')await fs.link(destination,`${f.outer}/extra-link`);
    if(kind==='replacement-file'){await fs.rename(destination,destination+'.owned');await fs.writeFile(destination,'foreign');}
    if(kind==='replacement-directory'){await fs.rename(`${f.plan.directory}/prepared`,`${f.plan.directory}/prepared.old`);await fs.mkdir(`${f.plan.directory}/prepared`);}
  }});
  await assert.rejects(()=>s.stage(),e=>e.code==='CLEANUP_REQUIRED'&&e.cleanupRequired===true);assert.ok(await fs.lstat(f.plan.directory));
  if(kind==='file')assert.equal(await fs.readFile(`${f.plan.directory}/foreign`,'utf8'),'retain');if(kind==='replacement-file')assert.equal(await fs.readFile(f.plan.copies[0].destination,'utf8'),'foreign');await originalsUnchanged(f);
});
test('same-inode staged content mutation cannot be cleaned as owned unchanged bytes',async t=>{
  const f=await fixture(t);let once=false;const s=await stager(f,{hooks:async e=>{if(e.phase==='afterWrite'&&!once){once=true;const b=await fs.readFile(e.destination);b[0]^=1;await fs.writeFile(e.destination,b);throw new Error('stop');}}});
  await rejects('CLEANUP_REQUIRED',()=>s.stage());assert.ok(await fs.stat(f.plan.copies[0].destination));await originalsUnchanged(f);
});
test('foreign file appearing at exclusive destination open is never overwritten or removed',async t=>{
  const f=await fixture(t);let once=false;const s=await stager(f,{hooks:async e=>{if(e.phase==='beforeDestinationOpen'&&!once){once=true;await fs.writeFile(e.destination,'foreign');}}});
  await assert.rejects(()=>s.stage(),e=>e.code==='CLEANUP_REQUIRED'&&e.cause.code==='EEXIST');assert.equal(await fs.readFile(f.plan.copies[0].destination,'utf8'),'foreign');await originalsUnchanged(f);
});
test('two stagers cannot stage or consume the same in-process plan twice',async t=>{
  const f=await fixture(t),a=await stager(f),b=await stager(f);const running=a.stage();await rejects('STAGING_ALREADY_ATTEMPTED',()=>b.stage());assert.equal((await running).readyToLaunch,true);await originalsUnchanged(f);
});
test('an earlier original changed after all hashes is caught by final identity checks',async t=>{
  const f=await fixture(t),file=f.plan.originalFiles[0].path,s=await stager(f,{hooks:async e=>{if(e.phase==='afterOriginalRevalidation'){const b=await fs.readFile(file);b[0]^=1;await fs.writeFile(file,b);}}});
  await rejects('SOURCE_CHANGED',()=>s.stage());await absent(f.plan.directory);
});
test('an earlier staged copy changed after all hashes cannot reach the policy',async t=>{
  const f=await fixture(t),file=f.plan.copies[0].destination,s=await stager(f,{hooks:async e=>{if(e.phase==='afterOriginalRevalidation'){const b=await fs.readFile(file);b[0]^=1;await fs.writeFile(file,b);}}});
  await assert.rejects(()=>s.stage(),e=>e.code==='CLEANUP_REQUIRED'&&e.ownershipReceipts.some(r=>r.path===file&&r.kind==='file'&&r.stamp&&r.sha256));await originalsUnchanged(f);
});
test('jobs-root replacement after configuration refuses without following the replacement',async t=>{
  const f=await fixture(t),s=await stager(f);await fs.rename(f.jobs,f.jobs+'.old');await fs.mkdir(f.jobs,{mode:0o700});
  await rejects('ROOT_CHANGED',()=>s.stage());assert.deepEqual(await fs.readdir(f.jobs),[]);await absent(`${f.jobs}.old/${NEW}`);
});
test('source ancestor redirected during copying cannot expose or copy a foreign file',async t=>{
  const f=await fixture(t),foreign=`${f.outer}/foreign`;await fs.mkdir(foreign);await fs.writeFile(`${foreign}/state.lfapple`,'foreign');let once=false;
  const s=await stager(f,{hooks:async e=>{if(e.phase==='beforeCopy'&&!once){once=true;await fs.rename(`${f.job}/output`,`${f.job}/saved-output`);await fs.symlink(foreign,`${f.job}/output`);}}});
  await rejects('UNSAFE_PATH',()=>s.stage());await absent(f.plan.directory);assert.equal(await fs.readFile(`${foreign}/state.lfapple`,'utf8'),'foreign');
});
test('private job replaced with a symlink is quarantined without touching its target',async t=>{
  const f=await fixture(t),foreign=`${f.outer}/foreign`;await fs.mkdir(foreign);await fs.writeFile(`${foreign}/sentinel`,'retain');let once=false;
  const s=await stager(f,{hooks:async e=>{if(e.phase==='afterWrite'&&!once){once=true;await fs.rename(f.plan.directory,f.plan.directory+'.owned');await fs.symlink(foreign,f.plan.directory);}}});
  await rejects('CLEANUP_REQUIRED',()=>s.stage());assert.equal(await fs.readFile(`${foreign}/sentinel`,'utf8'),'retain');assert.ok(await fs.stat(f.plan.directory+'.owned'));await originalsUnchanged(f);
});
