import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {createHash} from 'node:crypto';
import {APPLE_RESUME_PIN, AppleResumeError, parseResumeJSON, inspectAppleCheckpointMetadata,
  appleResumeRecipeArguments, appleResumeInventoryIdentity, prepareAppleResumePlan,
  validateAppleResumeStaging} from './apple-training-resume.mjs';

const PIN = '02f40876803a2cfb78c9602be2dc05a4e433280f';
const ID = 'apple-11111111-1111-4111-8111-111111111111';
const NEW = 'apple-22222222-2222-4222-8222-222222222222';
const ROOT = '/owned/work/apple-training', DIR = `${ROOT}/${ID}`, BUILD = 'a'.repeat(64);
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const bytes = value => Buffer.from(JSON.stringify(value));
const clone = value => structuredClone(value);
let inode = 1;
function proof(file, data) {
  return {path:file,canonicalPath:file,kind:'file',links:1,stable:true,device:'1',inode:String(inode++),stamp:'unchanged',bytes:data.length,sha256:hash(data),data};
}
function json(file, value) { return proof(file,bytes(value)); }
function artifact(p) { return {path:p.path,bytes:p.bytes,sha256:p.sha256,verified:true}; }
function inventory(root, files) {
  return hash(bytes(files.map(p => [p.path.slice(root.length+1),p.bytes,p.sha256]).sort((a,b) => a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0)));
}
function code(expected, fn) { assert.throws(fn, e => e instanceof AppleResumeError && e.code === expected, expected); }

// Independent synthetic writer derived from checkpoint.cpp, NOT the policy's
// dimensions/envelope helpers. These bytes are not CUDA or Mac trainer outputs.
// CRC is deliberately bitwise (no shared table/serializer implementation).
function crc32(data) {
  let crc = 0xffffffff;
  for (const byte of data) {
    crc ^= byte;
    for (let bit=0;bit<8;bit++) crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
  }
  return (crc ^ 0xffffffff) >>> 0;
}
function checkpoint(metadata, version=1) {
  const meta = bytes(metadata), payload = Buffer.alloc(metadata.arrays.reduce((n,a) => n+a.count*4,0));
  // Distinct nonzero moment values; no test silently substitutes zero moments.
  for (let i=0;i<payload.length;i+=4) payload.writeFloatLE((i/4+1)/1024,i);
  const header = Buffer.from('4c46564b43503031010000002000000000000000000000000000000000000000','hex');
  header.writeUInt32LE(version,8); header.writeBigUInt64LE(BigInt(meta.length),16); header.writeBigUInt64LE(BigInt(payload.length),24);
  const body = Buffer.concat([header,meta,payload]), trailer = Buffer.alloc(4); trailer.writeUInt32LE(crc32(body));
  return {header,metadataBytes:meta,raw:Buffer.concat([body,trailer])};
}

function fixture({refine=false,depth=false,completed=false,loss='l1-ssim'}={}) {
  const runtime = [proof('/build/shaders/train.spv',Buffer.from('synthetic shader bytes'))];
  const binary = proof('/build/lichtfeld_mac_train',Buffer.from('synthetic executable identity; never executed'));
  const sourceRoot = '/approved/source';
  const sourceFiles = ['sparse/0/cameras.bin','sparse/0/images.bin','images/a.png','images/b.png'].map(p => proof(`${sourceRoot}/${p}`,Buffer.from(`synthetic source ${p}`)));
  const seed = proof(`${DIR}/seed.ply`,Buffer.from('synthetic seed identity, no PLY load'));
  const rgb = Buffer.alloc(12); rgb.writeFloatLE(1,0); rgb.writeFloatLE(Math.fround(128/255),4);
  const rgb8 = Buffer.from([255,128,0]), z = Buffer.alloc(4); z.writeFloatLE(2);
  const provenance = {type:'sensor',auditId:'synthetic-audit',registration:{status:'source-audited'},depthUnitM:1};
  const depthManifest = json(`${DIR}/sensor-depth/manifest.json`,{schema_version:1,kind:'lichtfeld-apple-metric-depth',dataset:sourceRoot,source:provenance});
  const payloads = [], frames = ['a.png','b.png'].map((name,i) => {
    const f = {name,rgb:`${i}.rgb32`,sha256:hash(rgb),rgb8:`${i}.rgb8`,rgb8_sha256:hash(rgb8),split:i ? 'holdout' : 'train',camera:{width:1,height:1,fx:1,fy:1,cx:0,cy:0,world_to_camera:[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]}};
    payloads.push(proof(`${DIR}/prepared/${i}.rgb32`,rgb),proof(`${DIR}/prepared/${i}.rgb8`,rgb8));
    if (depth) { Object.assign(f,{depth:`${i}.depth32`,depth_sha256:hash(z),depth_valid_pixels:1,depth_source_timestamp_ns:String(i+1)}); payloads.push(proof(`${DIR}/prepared/${i}.depth32`,z)); }
    return f;
  });
  const dataset = {schema_version:1,kind:'lichtfeld-apple-experimental-rgb',source:sourceRoot,rgb_encoding:'uint8-div-255-no-gamma-transform',evaluationSplitProof:'generated-every-8',frames};
  if (depth) dataset.depth = {units:'m',representation:'camera-z',registeredTo:'color',registrationVerified:true,manifestSha256:depthManifest.sha256,provenance};
  const manifest = json(`${DIR}/prepared/dataset.json`,dataset);
  const recipe = {version:2,backend:'apple-vulkan-experimental',build_identity:BUILD,sampling:'mt19937_64-modulo-training-count',rates:[.000032,.005,.00025,.01,.002,.05],adam_beta1:.9,adam_beta2:.999,adam_epsilon:1e-15,loss,ssim_weight:loss === 'l1-ssim' ? Math.fround(.2) : 0,depth_weight:depth ? Math.fround(.1) : 0,regularization:{scaleWeight:Math.fround(.03),opacityWeight:Math.fround(.02),parameterization:'activated-mean-raw-gradient'},rasterizer:'vulkan-pinhole',optimizer:'dense-fp32',precision:'fp32-precise',strategy:refine?'gradient-refine':'fixed-count',refinement:refine ? {maxGaussians:100,refineEvery:2,growFraction:Math.fround(.1),gradientThreshold:Math.fround(.0002),pruneOpacity:Math.fround(1/255),selection:'max-normalized-screen-gradient-topk-stable-ties',split:'pinned-long-axis'} : null};
  const schedule = {dataset_id:manifest.sha256,loss,lr_scale:2,ssim_weight:recipe.ssim_weight,recipe,initial_gaussians:2,refinement_windows:refine?2:0,total_split:0,total_pruned:0,topology_changes:0,topology_events:[]};
  // Explicit independent dimensions for N=2, degree=0 (four dummy SH floats).
  const arrays = [];
  for (const [group,n] of [['xyz',6],['sh0',6],['shN',4],['scaling',6],['rotation',8],['opacity',2]]) for (const prefix of ['scene.','m.','v.']) arrays.push({name:prefix+group,count:n});
  if (refine) arrays.push({name:'strategy.refinement_scores',count:2});
  const metadata = {format:'lichtfeld.mac.fp32.experimental',pinned_ref:PIN,iteration:4,random_state:{mt19937_64:'SYNTHETIC-TEST-ONLY: native RNG validation is mocked'},schedule_state:schedule,scene:{count:2,sh_degree:0,sh_slots:0,center:[0,0,0],radius:1},encoding:'float32-le',arrays};
  const cp = checkpoint(metadata,refine?2:1), cpFile = proof(`${DIR}/output/state.lfapple`,cp.raw);
  const status = completed ? 'experimental-complete' : 'cancelled', total = completed ? 4 : 5;
  const report = completed ? {status,iteration:4,fullParity:false,artifactVerified:true,buildIdentity:BUILD,datasetId:manifest.sha256,gaussians:2,strategy:recipe.strategy,optimizer:'dense-fp32',loss,ssimWeight:recipe.ssim_weight,depthWeight:recipe.depth_weight,regularization:recipe.regularization,refinement:recipe.refinement,initialGaussians:2,refinementWindows:schedule.refinement_windows,totalSplit:0,totalPruned:0,topologyChanges:0,topologyEvents:[],topologyEventsTruncated:false} : {status,iteration:4,checkpoint:'state.lfapple'};
  const reportFile = json(`${DIR}/output/report.json`,report), ply = proof(`${DIR}/output/trained.ply`,Buffer.from('synthetic published PLY proof'));
  const config = {strategy:recipe.strategy,loss,depthWeight:depth?.1:0,lrScale:2,ssimWeight:recipe.ssim_weight,scaleReg:.03,opacityReg:.02};
  if (refine) Object.assign(config,{maxGaussians:100,refineEvery:2,growFraction:.1,gradientThreshold:.0002,pruneOpacity:1/255});
  const job = {id:ID,runId:'approved-run',iterations:total,status,finishedAt:'2026-09-20T01:00:00Z',experimental:true,productionTraining:false,fullTrainingParity:false,exitCode:completed?0:130,buildIdentity:BUILD,config,artifactVerified:completed,progress:{iteration:4,total},artifacts:{checkpoint:artifact(cpFile)}};
  if (completed) Object.assign(job.artifacts,{report:artifact(reportFile),trainedPLY:artifact(ply)});
  if (depth) job.depthSource = {path:depthManifest.path,bytes:depthManifest.bytes,sha256:depthManifest.sha256};
  const record = json(`${DIR}/job.json`,{schemaVersion:1,job});
  // The native adapter is deliberately mocked. Nothing in this suite asserts
  // these synthetic RNG/seed/native-attestation bytes were native-produced.
  const expectedRecipeArgs = ['--loss',loss,'--lr-scale','2','--depth-weight',String(recipe.depth_weight),'--scale-reg','0.029999999329447746','--opacity-reg','0.019999999552965164'];
  if (loss === 'l1-ssim') expectedRecipeArgs.push('--ssim-weight','0.20000000298023224');
  expectedRecipeArgs.push('--strategy',recipe.strategy);
  if (refine) expectedRecipeArgs.push('--max-gaussians','100','--refine-every','2','--grow-fraction','0.10000000149011612','--gradient-threshold','0.00019999999494757503','--prune-opacity','0.003921568859368563');
  const native = {schema:'apple-resume-inspection-v1',complete:true,gpuInitialized:false,pinnedRevision:PIN,buildIdentity:BUILD,binarySha256:binary.sha256,checkpoint:{path:cpFile.path,bytes:cpFile.bytes,sha256:cpFile.sha256,headerSha256:hash(cp.header),metadataSha256:hash(cp.metadataBytes)},datasetId:manifest.sha256,recipeSha256:hash(bytes(recipe)),rngStateSha256:hash(Buffer.from(metadata.random_state.mt19937_64)),recipeArguments:expectedRecipeArgs,preparedFiles:[manifest,...payloads].map(p => ({path:p.path,bytes:p.bytes,sha256:p.sha256})),checks:{crc32:true,finitePayload:true,allAdamMoments:true,strategyState:true,rngRoundTrip:true,recipeMatch:true,datasetPayloads:true,cameraOrder:true}};
  const trusted = {parent:{id:ID,jobsRoot:ROOT,authorized:true,quiescent:true,recordSha256:record.sha256,record,report:reportFile,trainedPLY:ply,seed,depthManifest,binarySha256:binary.sha256,budgetMiB:512,sourceIdentity:inventory(sourceRoot,sourceFiles),runtimeIdentity:inventory('/build/shaders',runtime)},checkpoint:{...cp,file:cpFile},prepared:{manifest,files:payloads},source:{authorized:true,runId:job.runId,root:sourceRoot,identity:inventory(sourceRoot,sourceFiles),files:sourceFiles,seed:{...artifact(seed),gaussians:2}},build:{file:binary,runtimeRoot:'/build/shaders',runtimeFiles:runtime,capabilities:{schemaVersion:1,cudaRuntimeRequired:false,pinnedRevision:PIN,buildIdentity:BUILD,backend:'apple-vulkan-experimental',experimentalTraining:true,productionTraining:false,fullTrainingParity:false,cudaCheckpointTransfer:false,strategies:['fixed-count','gradient-refine'],losses:['l1','l2','l1-ssim'],checkpointFormat:'apple-fp32-v1',refinementCheckpointFormat:'apple-fp32-v2'}},destination:{jobsRoot:ROOT,rootCanonical:ROOT,id:NEW,absent:true},nativeInspection:native};
  return {trusted,request:{parentId:ID,totalIterations:6},metadata,dataset,job,report,expectedRecipeArgs};
}
function updateJob(f, mutation) {
  mutation(f.job); f.trusted.parent.record = json(`${DIR}/job.json`,{schemaVersion:1,job:f.job}); f.trusted.parent.recordSha256 = f.trusted.parent.record.sha256;
}
function updateMetadata(f, mutation) {
  mutation(f.metadata);
  const cp = checkpoint(f.metadata,f.metadata.schedule_state.recipe.strategy === 'gradient-refine'?2:1);
  f.trusted.checkpoint = {...cp,file:proof(`${DIR}/output/state.lfapple`,cp.raw)};
  updateJob(f,j => j.artifacts.checkpoint = artifact(f.trusted.checkpoint.file));
}
function stage(plan) {
  return {directory:plan.directory,canonicalDirectory:plan.directory,exclusivelyReserved:true,mode:0o700,outputAbsent:true,launchLockHeld:true,entries:plan.copies.map(c=>c.relative),originals:clone(plan.originalFiles),files:plan.copies.map(c=>({...clone(c.source),path:c.destination,canonicalPath:c.destination,inode:String(inode++),stamp:'new-copy'}))};
}

test('independent checkpoint framing: literal LE magic/version/header, payload and CRC', () => {
  assert.equal(APPLE_RESUME_PIN,PIN);
  const f=fixture(), c=f.trusted.checkpoint;
  assert.equal(c.header.subarray(0,16).toString('hex'),'4c46564b435030310100000020000000');
  assert.equal(c.header.readBigUInt64LE(24),384n);
  assert.equal(c.raw.readUInt32LE(c.raw.length-4),crc32(c.raw.subarray(0,-4)));
  const e=inspectAppleCheckpointMetadata({...c,fileBytes:c.raw.length});
  assert.equal(e.fullValidation,false); assert.equal(e.metadata.arrays.length,18); assert.equal(e.payloadBytes,384);
  assert.equal(e.metadata.arrays[1].name,'m.xyz'); assert.equal(e.metadata.arrays[2].name,'v.xyz');
});
test('v2 independently adds one score per Gaussian; no legacy fixed layout reuse', () => {
  const c=fixture({refine:true}).trusted.checkpoint;
  const e=inspectAppleCheckpointMetadata({...c,fileBytes:c.raw.length});
  assert.equal(e.version,2); assert.equal(e.payloadBytes,392); assert.equal(e.metadata.arrays.length,19);
});
test('SH block padding across N=32 is validated from physical slots', () => {
  const m=fixture().metadata; m.scene={count:33,sh_degree:1,sh_slots:3,center:[0,0,0],radius:1};
  for(let group=0;group<6;group++) for(let k=0;k<3;k++) m.arrays[group*3+k].count=[99,99,768,99,132,33][group];
  const c=checkpoint(m); assert.equal(inspectAppleCheckpointMetadata({...c,fileBytes:c.raw.length}).payloadBytes,14760);
  m.arrays[6].count=33*3; const bad=checkpoint(m);
  code('CORRUPT_CHECKPOINT',()=>inspectAppleCheckpointMetadata({...bad,fileBytes:bad.raw.length}));
});
for (const [label,change,expected] of [
  ['CUDA magic',h=>h.write('LFKP'), 'FOREIGN_CHECKPOINT'],
  ['high-bit alias of ASCII magic',h=>h[0]|=128,'FOREIGN_CHECKPOINT'],
  ['unknown version',h=>h.writeUInt32LE(3,8),'UNSUPPORTED_CHECKPOINT'],
  ['bad header size',h=>h.writeUInt32LE(24,12),'UNSUPPORTED_CHECKPOINT'],
  ['uint64 metadata overflow',h=>h.writeBigUInt64LE(0xffffffffffffffffn,16),'SIZE_LIMIT'],
  ['uint64 payload overflow',h=>h.writeBigUInt64LE(0xffffffffffffffffn,24),'SIZE_LIMIT'],
  ['zero metadata',h=>h.writeBigUInt64LE(0n,16),'SIZE_LIMIT']
]) test(`refuses ${label}`,()=>{const c=fixture().trusted.checkpoint;change(c.header);code(expected,()=>inspectAppleCheckpointMetadata({...c,fileBytes:c.raw.length}));});
test('every short header and file length truncation/trailing bytes refuse',()=>{
  const c=fixture().trusted.checkpoint;
  for(let n=0;n<32;n++) code('CORRUPT_CHECKPOINT',()=>inspectAppleCheckpointMetadata({...c,header:c.header.subarray(0,n),fileBytes:c.raw.length}));
  for(const size of [0,31,32,c.raw.length-4,c.raw.length-1,c.raw.length+1]) code('CORRUPT_CHECKPOINT',()=>inspectAppleCheckpointMetadata({...c,fileBytes:size}));
  code('CORRUPT_CHECKPOINT',()=>inspectAppleCheckpointMetadata({...c,metadataBytes:c.metadataBytes.subarray(0,-1),fileBytes:c.raw.length}));
});
for(const raw of ['{"a":1,"a":2}','{"a":1,"\\u0061":2}','{"a":9007199254740993}','{"a":1e999}','{"a":01}','{"a":true}false','{"a": [1,]}','{"a": "bad\nstring"}','['.repeat(66)+'0'+']'.repeat(66)]) test(`strict JSON refusal: ${raw.slice(0,40)}`,()=>code('CORRUPT_JSON',()=>parseResumeJSON(Buffer.from(raw))));
test('JSON UTF-8/byte bounds and legal escaped keys/strings',()=>{
  code('CORRUPT_JSON',()=>parseResumeJSON(Buffer.from([0xff])));
  code('SIZE_LIMIT',()=>parseResumeJSON(Buffer.from('{}'),1));
  assert.deepEqual(parseResumeJSON(Buffer.from('{"x":"a\\\"b","a\\b":[true,null,0.1]}')),{'x':'a"b','a\b':[true,null,.1]});
});

for(const options of [{},{refine:true},{depth:true},{depth:true,refine:true},{completed:true},{completed:true,depth:true,refine:true},{loss:'l1'},{loss:'l2'}]) test(`synthetic trusted native contract: ${JSON.stringify(options)}`,()=>{
  const f=fixture(options), before=JSON.stringify(f.trusted), p=prepareAppleResumePlan(f.trusted,f.request);
  assert.equal(p.readyToLaunch,false); assert.equal(p.completedIterations,4); assert.equal(p.remainingIterations,2);
  assert.equal(p.totalIterations,6); assert.equal(p.cudaCheckpointTransfer,false);
  assert.deepEqual(p.invocation.args,['--experimental','--dataset',`${ROOT}/${NEW}/prepared/dataset.json`,'--resume',`${ROOT}/${NEW}/resume-input/state.lfapple`,'--output',`${ROOT}/${NEW}/output`,'--iterations','6','--budget-mib','512',...f.expectedRecipeArgs]);
  assert.ok(!p.invocation.args.includes('--seed')); assert.ok(!p.invocation.args.includes('--seed-ply'));
  assert.ok(p.copies.every(c=>c.destination.startsWith(`${ROOT}/${NEW}/`)));
  assert.equal(p.copies.find(c=>c.relative==='seed.ply').source.sha256,f.trusted.parent.seed.sha256,'keep lineage for the next resume without reseeding');
  if(options.depth) assert.equal(p.copies.find(c=>c.relative==='sensor-depth/manifest.json').source.sha256,f.trusted.parent.depthManifest.sha256);
  assert.equal(p.copies.find(c=>c.relative==='prepared/dataset.json').source.sha256,hash(f.trusted.prepared.manifest.data));
  assert.equal(JSON.stringify(f.trusted),before,'planning has no mutation side effects');
  assert.ok(Object.isFrozen(p.invocation.args)); assert.ok(Object.isFrozen(p.recipe.regularization));
  const launch=validateAppleResumeStaging(p,stage(p)); assert.equal(launch.readyToLaunch,true);
  code('UNTRUSTED_PLAN',()=>validateAppleResumeStaging(p,stage(p)));
});
test('inventory digest is relative, deterministic, content-bound and duplicate-safe',()=>{
  const f=fixture(), s=f.trusted.source;
  assert.equal(appleResumeInventoryIdentity(s.root,s.files.toReversed()),s.identity);
  code('INVALID_INVENTORY',()=>appleResumeInventoryIdentity(s.root,[s.files[0],s.files[0]]));
  const mutated=clone(s.files); mutated[0].sha256='e'.repeat(64); assert.notEqual(appleResumeInventoryIdentity(s.root,mutated),s.identity);
});
for(const [label,mutate,expected] of [
  ['extra request flags',(f)=>f.request.depthWeight=0,'INVALID_REQUEST'],
  ['fractional total',(f)=>f.request.totalIterations=6.5,'INVALID_REQUEST'],
  ['oversized total',(f)=>f.request.totalIterations=1001,'INVALID_REQUEST'],
  ['shrinking original goal',(f)=>f.request.totalIterations=4,'ITERATION_CONFLICT'],
  ['foreign parent',(f)=>f.trusted.parent.authorized=false,'FOREIGN_JOB'],
  ['running process',(f)=>f.trusted.parent.quiescent=false,'FOREIGN_JOB'],
  ['running status',(f)=>updateJob(f,j=>j.status='training'),'NONTERMINAL_JOB'],
  ['failed status',(f)=>updateJob(f,j=>j.status='failed'),'NONTERMINAL_JOB'],
  ['restart interruption',(f)=>updateJob(f,j=>j.interrupted=true),'INCOMPATIBLE_JOB'],
  ['bad exit status',(f)=>updateJob(f,j=>j.exitCode=0),'INCOMPATIBLE_JOB'],
  ['legacy missing checkpoint seal',(f)=>updateJob(f,j=>delete j.artifacts.checkpoint),'CHECKPOINT_PROOF_MISSING'],
  ['checkpoint SHA mutation',(f)=>f.trusted.checkpoint.file.sha256='e'.repeat(64),'STALE_ARTIFACT'],
  ['checkpoint size mutation',(f)=>f.trusted.checkpoint.file.bytes--,'STALE_ARTIFACT'],
  ['record no longer authorized',(f)=>f.trusted.parent.recordSha256='e'.repeat(64),'FOREIGN_JOB'],
  ['record bytes mutation',(f)=>f.trusted.parent.record.data[0]=32,'STALE_ARTIFACT'],
  ['progress drift',(f)=>updateJob(f,j=>j.progress.iteration=3),'STALE_JOB'],
  ['config reset',(f)=>updateJob(f,j=>j.config.loss='l2'),'INCOMPATIBLE_CONFIG'],
  ['depth reset',(f)=>updateJob(f,j=>j.config.depthWeight=1),'INCOMPATIBLE_CONFIG'],
  ['regularization reset',(f)=>updateJob(f,j=>j.config.scaleReg=0),'INCOMPATIBLE_CONFIG'],
  ['new build',(f)=>f.trusted.build.capabilities.buildIdentity='e'.repeat(64),'INCOMPATIBLE_BUILD'],
  ['binary bytes changed',(f)=>f.trusted.build.file.sha256='e'.repeat(64),'INCOMPATIBLE_BUILD'],
  ['shader bytes changed',(f)=>f.trusted.build.runtimeFiles[0].sha256='e'.repeat(64),'INCOMPATIBLE_BUILD'],
  ['missing original binary seal',(f)=>delete f.trusted.parent.binarySha256,'INCOMPATIBLE_BUILD'],
  ['missing original source seal',(f)=>delete f.trusted.parent.sourceIdentity,'FOREIGN_SOURCE'],
  ['source changed',(f)=>f.trusted.source.files[0].sha256='e'.repeat(64),'FOREIGN_SOURCE'],
  ['foreign source run',(f)=>f.trusted.source.runId='other-run','FOREIGN_SOURCE'],
  ['seed changed',(f)=>f.trusted.parent.seed.sha256='e'.repeat(64),'FOREIGN_SOURCE'],
  ['RGB changed',(f)=>f.trusted.prepared.files[0].sha256='e'.repeat(64),'STALE_DATASET'],
  ['RGB truncated',(f)=>f.trusted.prepared.files[0].bytes--,'STALE_DATASET'],
  ['native introspection absent',(f)=>delete f.trusted.nativeInspection,'NATIVE_INSPECTION_REQUIRED'],
  ['GPU used during inspection',(f)=>f.trusted.nativeInspection.gpuInitialized=true,'NATIVE_INSPECTION_FAILED'],
  ['partial native inspection',(f)=>f.trusted.nativeInspection.complete=false,'NATIVE_INSPECTION_FAILED'],
  ['foreign native checkpoint',(f)=>f.trusted.nativeInspection.checkpoint.path='/other/state.lfapple','NATIVE_INSPECTION_FAILED'],
  ['old native metadata',(f)=>f.trusted.nativeInspection.checkpoint.metadataSha256='e'.repeat(64),'NATIVE_INSPECTION_FAILED'],
  ['native forgot recipe flag',(f)=>f.trusted.nativeInspection.recipeArguments.splice(6,2),'NATIVE_INSPECTION_FAILED'],
  ['old job reused',(f)=>f.trusted.destination.id=ID,'UNSAFE_DESTINATION'],
  ['existing new directory',(f)=>f.trusted.destination.absent=false,'UNSAFE_DESTINATION'],
  ['foreign new root',(f)=>f.trusted.destination.jobsRoot='/elsewhere','UNSAFE_DESTINATION'],
]) test(`policy refuses ${label}`,()=>{const f=fixture();mutate(f);code(expected,()=>prepareAppleResumePlan(f.trusted,f.request));});
for(const check of ['crc32','finitePayload','allAdamMoments','strategyState','rngRoundTrip','recipeMatch','datasetPayloads','cameraOrder']) test(`missing native check: ${check}`,()=>{const f=fixture();f.trusted.nativeInspection.checks[check]=false;code('NATIVE_INSPECTION_FAILED',()=>prepareAppleResumePlan(f.trusted,f.request));});
for(const [label,mutate] of [
  ['symlink',(p)=>p.canonicalPath='/elsewhere/file'],['hardlink',(p)=>p.links=2],
  ['nonregular',(p)=>p.kind='fifo'],['changed during read',(p)=>p.stable=false],
  ['path traversal',(p)=>p.path=`${DIR}/output/../output/state.lfapple`]
]) test(`unsafe checkpoint path: ${label}`,()=>{const f=fixture();mutate(f.trusted.checkpoint.file);code('UNSAFE_PATH',()=>prepareAppleResumePlan(f.trusted,f.request));});
for(const [label,mutate,expected] of [
  ['legacy v1 recipe',m=>m.schedule_state.recipe.version=1,'UNSUPPORTED_RECIPE'],
  ['missing depth weight',m=>delete m.schedule_state.recipe.depth_weight,'UNSUPPORTED_METADATA'],
  ['missing regularization',m=>delete m.schedule_state.recipe.regularization,'UNSUPPORTED_METADATA'],
  ['unknown recipe extension',m=>m.schedule_state.recipe.future=true,'UNSUPPORTED_METADATA'],
  ['unsupported learning rate',m=>m.schedule_state.lr_scale=1,'UNSUPPORTED_RECIPE'],
  ['non-FP32 weight',m=>m.schedule_state.recipe.depth_weight=.1,'UNSUPPORTED_RECIPE'],
  ['subnormal std::stof argument',m=>m.schedule_state.recipe.depth_weight=2**-149,'UNSUPPORTED_RECIPE'],
  ['unknown optimizer',m=>m.schedule_state.recipe.optimizer='new-adam','UNSUPPORTED_RECIPE'],
  ['missing RNG',m=>m.random_state={},'UNSUPPORTED_METADATA'],
  ['empty RNG',m=>m.random_state.mt19937_64='','CORRUPT_STATE'],
  ['missing counters',m=>delete m.schedule_state.initial_gaussians,'UNSUPPORTED_METADATA'],
  ['impossible topology',m=>m.schedule_state.total_split=1,'CORRUPT_STATE'],
  ['optimizer dimensions',m=>m.arrays[1].count++,'CORRUPT_CHECKPOINT'],
]) test(`metadata refuses ${label}`,()=>{const f=fixture();updateMetadata(f,mutate);code(expected,()=>prepareAppleResumePlan(f.trusted,f.request));});
test('refinement config/counter resets and missing scores refuse',()=>{
  let f=fixture({refine:true}); updateJob(f,j=>j.config.refineEvery=4);code('INCOMPATIBLE_CONFIG',()=>prepareAppleResumePlan(f.trusted,f.request));
  f=fixture({refine:true});updateMetadata(f,m=>m.schedule_state.refinement_windows=0);code('CORRUPT_STATE',()=>prepareAppleResumePlan(f.trusted,f.request));
  f=fixture({refine:true});updateMetadata(f,m=>m.arrays.pop());code('CORRUPT_CHECKPOINT',()=>prepareAppleResumePlan(f.trusted,f.request));
});
test('topology history is validated, including changes with no net count change',()=>{
  const f=fixture({refine:true});
  updateMetadata(f,m=>Object.assign(m.schedule_state,{total_split:1,total_pruned:1,topology_changes:1,topology_events:[{stage:'refine',iteration:2,before:2,after:2,split:1,pruned:1}]}));
  const cp=f.trusted.checkpoint;
  Object.assign(f.trusted.nativeInspection.checkpoint,{bytes:cp.file.bytes,sha256:cp.file.sha256,headerSha256:hash(cp.header),metadataSha256:hash(cp.metadataBytes)});
  assert.equal(prepareAppleResumePlan(f.trusted,f.request).readyToLaunch,false);
  updateMetadata(f,m=>m.schedule_state.topology_events[0].iteration=3);
  code('CORRUPT_STATE',()=>prepareAppleResumePlan(f.trusted,f.request));
});
test('zero topology changes cannot hide balanced split/prune totals',()=>{
  const f=fixture({refine:true});updateMetadata(f,m=>Object.assign(m.schedule_state,{total_split:1,total_pruned:1}));
  code('CORRUPT_STATE',()=>prepareAppleResumePlan(f.trusted,f.request));
});
test('payload/CRC corruption cannot be upgraded by metadata-only inspection',()=>{
  const f=fixture(),c=f.trusted.checkpoint;
  c.raw[c.raw.length-8]^=1;
  assert.notEqual(c.raw.readUInt32LE(c.raw.length-4),crc32(c.raw.subarray(0,-4)));
  assert.equal(inspectAppleCheckpointMetadata({...c,fileBytes:c.raw.length}).fullValidation,false);
  // Trusted IO rehash exposes the changed payload even though metadata did not change.
  c.file.sha256=hash(c.raw);code('STALE_ARTIFACT',()=>prepareAppleResumePlan(f.trusted,f.request));
});
test('native NaN/RNG refusal is required even when the published byte hash matches',()=>{
  const f=fixture(),c=f.trusted.checkpoint;
  c.raw.writeUInt32LE(0x7fc00000,32+c.metadataBytes.length);
  c.raw.writeUInt32LE(crc32(c.raw.subarray(0,-4)),c.raw.length-4);
  c.file.sha256=hash(c.raw);updateJob(f,j=>j.artifacts.checkpoint=artifact(c.file));
  f.trusted.nativeInspection.checkpoint.sha256=c.file.sha256;
  f.trusted.nativeInspection.checks.finitePayload=false;
  code('NATIVE_INSPECTION_FAILED',()=>prepareAppleResumePlan(f.trusted,f.request));
});
test('camera order/subsampling/config may not be rewritten even with a fresh file proof',()=>{
  for(const mutation of [d=>d.frames.reverse(),d=>d.frames.pop(),d=>d.frames[0].camera.fx=2,d=>d.frames[0].split='holdout',d=>d.source='/new/source']) {
    const f=fixture();mutation(f.dataset);f.trusted.prepared.manifest=json(`${DIR}/prepared/dataset.json`,f.dataset);
    code('STALE_DATASET',()=>prepareAppleResumePlan(f.trusted,f.request));
  }
});
test('full authenticated report required for completed parent; published PLY stays an input proof',()=>{
  const f=fixture({completed:true});f.report.regularization.scaleWeight=0;
  f.trusted.parent.report=json(`${DIR}/output/report.json`,f.report);
  updateJob(f,j=>j.artifacts.report=artifact(f.trusted.parent.report));
  code('STALE_JOB',()=>prepareAppleResumePlan(f.trusted,f.request));
});
for(const [label,mutate,expected] of [
  ['existing output',s=>s.outputAbsent=false,'UNSAFE_DESTINATION'],
  ['unlocked launch',s=>s.launchLockHeld=false,'UNSAFE_DESTINATION'],
  ['public job directory',s=>s.mode=0o755,'UNSAFE_DESTINATION'],
  ['changed old checkpoint',s=>s.originals.find(p=>p.path.endsWith('state.lfapple')).sha256='e'.repeat(64),'STALE_STAGING'],
  ['changed original inode',s=>s.originals[0].inode='999999','STALE_STAGING'],
  ['old mutable inode reused',s=>{s.files[0].inode=s.originals[1].inode;},'STALE_STAGING'],
  ['staged copy changed',s=>s.files[0].sha256='e'.repeat(64),'STALE_STAGING'],
  ['symlink stage',s=>s.files[0].canonicalPath='/other/file','UNSAFE_PATH'],
  ['hardlinked stage',s=>s.files[0].links=2,'UNSAFE_PATH'],
  ['extra output file',s=>s.entries.push('output/trained.ply'),'STALE_STAGING'],
  ['missing copied dataset',s=>s.files.pop(),'STALE_STAGING'],
]) test(`staging refuses ${label}`,()=>{const f=fixture(),p=prepareAppleResumePlan(f.trusted,f.request),s=stage(p);mutate(s);code(expected,()=>validateAppleResumeStaging(p,s));});
test('serialized/mutated plan is never launch authority',()=>{
  const f=fixture(),p=prepareAppleResumePlan(f.trusted,f.request);
  code('UNTRUSTED_PLAN',()=>validateAppleResumeStaging(clone(p),stage(p)));
  assert.throws(()=>p.invocation.args.push('--seed','1'),TypeError);
});
test('malformed trusted adapter JSON/inventories fail with explicit policy reasons',()=>{
  let f=fixture(); f.trusted.parent.record=json(`${DIR}/job.json`,null);
  code('CORRUPT_JSON',()=>prepareAppleResumePlan(f.trusted,f.request));
  f=fixture();f.trusted.prepared.files[0]=null;
  code('INCOMPATIBLE_DATASET',()=>prepareAppleResumePlan(f.trusted,f.request));
  f=fixture();f.trusted.source.files[0]=null;
  code('FOREIGN_SOURCE',()=>prepareAppleResumePlan(f.trusted,f.request));
  f=fixture({loss:'l1'});f.trusted.build.capabilities.losses='l1-ssim';
  code('INCOMPATIBLE_BUILD',()=>prepareAppleResumePlan(f.trusted,f.request));
});

// Bounded read-only real evidence: exactly this previously identified local job.
// Reads 32 + metadata bytes only; NEVER hashes/loads its ~372 MB payload, writes,
// launches a trainer, probes a GPU, or certifies its full state. Other machines
// skip this explicit fixture, with no directory scan or synthetic substitution.
const realFile=path.join(path.dirname(fileURLToPath(import.meta.url)),'workspace/apple-training/apple-03254992-dfde-406e-8459-3c0d2add8c48/output/state.lfapple');
test('real saved Mac checkpoint prefix: legacy recipe remains ineligible', {skip:!fs.existsSync(realFile)},()=>{
  const before=fs.lstatSync(realFile,{bigint:true});assert.ok(before.isFile());assert.equal(before.nlink,1n);
  const fd=fs.openSync(realFile,fs.constants.O_RDONLY|fs.constants.O_NOFOLLOW);
  try {
    const h=Buffer.alloc(32);assert.equal(fs.readSync(fd,h,0,32,0),32);
    const n=h.readBigUInt64LE(16);assert.ok(n>0n&&n<=1048576n);
    const raw=Buffer.alloc(Number(n));assert.equal(fs.readSync(fd,raw,0,raw.length,32),raw.length);
    const e=inspectAppleCheckpointMetadata({header:h,metadataBytes:raw,fileBytes:Number(before.size)});
    assert.equal(e.version,1);assert.equal(e.metadata.iteration,63);assert.equal(e.metadata.scene.count,500000);
    assert.equal(e.metadata.schedule_state.recipe.build_identity,'b82aad8f6e727def45d1c81a2e6805085e3c7a913da1857ec5bf4c3571e3f01e');
    assert.equal(e.fullValidation,false);code('UNSUPPORTED_RECIPE',()=>appleResumeRecipeArguments(e.metadata));
    const after=fs.fstatSync(fd,{bigint:true});assert.equal(after.ino,before.ino);assert.equal(after.size,before.size);assert.equal(after.mtimeNs,before.mtimeNs);
  } finally {fs.closeSync(fd);}
});
