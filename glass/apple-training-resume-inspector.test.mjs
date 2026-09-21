import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import {existsSync} from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import {EventEmitter} from 'node:events';
import {PassThrough} from 'node:stream';
import {createHash} from 'node:crypto';
import {createAppleResumeInspector,AppleResumeInspectorError} from './apple-training-resume-inspector.mjs';
import {createAppleResumeIO} from './apple-training-resume-io.mjs';

const PIN='02f40876803a2cfb78c9602be2dc05a4e433280f',BUILD='a'.repeat(64);
const sha=b=>createHash('sha256').update(b).digest('hex');
const json=v=>Buffer.from(JSON.stringify(v));
const expected=b=>({bytes:b.length,sha256:sha(b)});
const caps={schemaVersion:1,backend:'apple-vulkan-experimental',pinnedRevision:PIN,buildIdentity:BUILD,
  checkpointInspection:'apple-resume-inspection-v1',experimentalTraining:true,productionTraining:false,fullTrainingParity:false,cudaRuntimeRequired:false};
async function rejects(code,fn){await assert.rejects(fn,e=>e.code===code,code);}
async function empty(root){assert.deepEqual(await fs.readdir(root),[],'request directory must be fully removed');}

// Independent SYNTHETIC checkpoint writer: explicit N=1 physical dimensions and
// bitwise CRC, not the policy/IO serializers. This is not native/GPU output.
function crc(data){let c=0xffffffff;for(const b of data){c^=b;for(let i=0;i<8;i++)c=(c>>>1)^((c&1)?0xedb88320:0);}return(c^0xffffffff)>>>0;}
function checkpoint(metadata,growth){
  const meta=json(metadata),header=Buffer.from('4c46564b43503031010000002000000000000000000000000000000000000000','hex');
  header.writeUInt32LE(growth?2:1,8);header.writeBigUInt64LE(BigInt(meta.length),16);header.writeBigUInt64LE(BigInt(growth?220:216),24);
  const payload=Buffer.alloc(growth?220:216);for(let i=0;i<payload.length;i+=4)payload.writeFloatLE((i+1)/1024,i);
  const body=Buffer.concat([header,meta,payload]),tail=Buffer.alloc(4);tail.writeUInt32LE(crc(body));return Buffer.concat([body,tail]);
}
async function fixture(t,{growth=false,depth=false}={}){
  const outer=await fs.mkdtemp(path.join(await fs.realpath(os.tmpdir()),'apple-resume-inspector-'));
  t.after(()=>fs.rm(outer,{recursive:true,force:true}));
  const bin=path.join(outer,'bin'),job=path.join(outer,'job'),scratch=path.join(outer,'scratch');
  for(const p of [bin,job,scratch,`${job}/prepared`,`${job}/output`])await fs.mkdir(p,{mode:0o700});
  const binary=Buffer.from('SYNTHETIC process-boundary executable identity; never executed');await fs.writeFile(`${bin}/native`,binary,{mode:0o700});
  const payloadFiles=[];
  const frames=[];
  for(let i=0;i<2;i++){
    const rgb=Buffer.alloc(12),rgb8=Buffer.from([255,128,0]);rgb.writeFloatLE(1,0);rgb.writeFloatLE(Math.fround(128/255),4);
    const rgbName=i?'a.rgb32':'z.rgb32',byteName=i?'a.rgb8':'z.rgb8';
    await fs.writeFile(`${job}/prepared/${rgbName}`,rgb);await fs.writeFile(`${job}/prepared/${byteName}`,rgb8);
    payloadFiles.push(`${job}/prepared/${rgbName}`,`${job}/prepared/${byteName}`);
    const frame={name:`${i}.png`,rgb:rgbName,sha256:sha(rgb),rgb8:byteName,rgb8_sha256:sha(rgb8),split:i?'holdout':'train',camera:{width:1,height:1,fx:1,fy:1,cx:0,cy:0,world_to_camera:[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]}};
    if(depth){const z=Buffer.alloc(4);z.writeFloatLE(2);const name=`${i}.depth32`;await fs.writeFile(`${job}/prepared/${name}`,z);payloadFiles.push(`${job}/prepared/${name}`);Object.assign(frame,{depth:name,depth_sha256:sha(z),depth_valid_pixels:1,depth_source_timestamp_ns:String(i+1)});}
    frames.push(frame);
  }
  const dataset={schema_version:1,kind:'lichtfeld-apple-experimental-rgb',source:'/not-followed/source',rgb_encoding:'uint8-div-255-no-gamma-transform',frames};
  if(depth)dataset.depth={units:'m',representation:'camera-z',registeredTo:'color',registrationVerified:true,manifestSha256:'b'.repeat(64),provenance:{type:'sensor'}};
  const manifest=json(dataset);await fs.writeFile(`${job}/prepared/dataset.json`,manifest);
  const recipe={version:2,backend:'apple-vulkan-experimental',build_identity:BUILD,sampling:'mt19937_64-modulo-training-count',rates:[.000032,.005,.00025,.01,.002,.05],adam_beta1:.9,adam_beta2:.999,adam_epsilon:1e-15,loss:'l1-ssim',ssim_weight:Math.fround(.2),depth_weight:depth?Math.fround(.1):0,regularization:{scaleWeight:Math.fround(.03),opacityWeight:Math.fround(.02),parameterization:'activated-mean-raw-gradient'},rasterizer:'vulkan-pinhole',optimizer:'dense-fp32',precision:'fp32-precise',strategy:growth?'gradient-refine':'fixed-count',refinement:growth?{maxGaussians:100,refineEvery:2,growFraction:Math.fround(.1),gradientThreshold:Math.fround(.0002),pruneOpacity:Math.fround(1/255),selection:'max-normalized-screen-gradient-topk-stable-ties',split:'pinned-long-axis'}:null};
  const arrays=[];for(const[g,n]of[['xyz',3],['sh0',3],['shN',4],['scaling',3],['rotation',4],['opacity',1]])for(const p of ['scene.','m.','v.'])arrays.push({name:p+g,count:n});
  if(growth)arrays.push({name:'strategy.refinement_scores',count:1});
  const metadata={format:'lichtfeld.mac.fp32.experimental',pinned_ref:PIN,iteration:4,random_state:{mt19937_64:'SYNTHETIC invalid RNG: native success responses in unit tests are mocked'},schedule_state:{dataset_id:sha(manifest),loss:'l1-ssim',lr_scale:2,ssim_weight:recipe.ssim_weight,recipe,initial_gaussians:1,refinement_windows:growth?2:0,total_split:0,total_pruned:0,topology_changes:0,topology_events:[]},scene:{count:1,sh_degree:0,sh_slots:0,center:[0,0,0],radius:1},encoding:'float32-le',arrays};
  const cp=checkpoint(metadata,growth);await fs.writeFile(`${job}/output/state.lfapple`,cp);
  const config={binary:{root:bin,file:{relative:'native',expected:expected(binary)}},inputs:{root:job,checkpoint:{relative:'output/state.lfapple',expected:expected(cp)},dataset:{relative:'prepared/dataset.json',expected:expected(manifest)}},capabilities:structuredClone(caps),scratchRoot:scratch,limits:{timeoutMs:3000,graceMs:10,reapMs:30}};
  return{outer,bin,job,scratch,metadata,dataset,cp,manifest,config,payloadFiles,growth};
}
async function rewrite(f){
  f.manifest=json(f.dataset);f.metadata.schedule_state.dataset_id=sha(f.manifest);f.cp=checkpoint(f.metadata,f.growth);
  await fs.writeFile(`${f.job}/prepared/dataset.json`,f.manifest);await fs.writeFile(`${f.job}/output/state.lfapple`,f.cp);
  f.config.inputs.dataset.expected=expected(f.manifest);f.config.inputs.checkpoint.expected=expected(f.cp);
}

// Fake PROCESS boundary only. Every file proof, private request, input rehash,
// containment check and cleanup still uses the real filesystem/production IO.
// These replies are explicitly synthetic attestations, never native evidence.
async function reply(request){
  const raw=await fs.readFile(request.checkpoint.path),header=raw.subarray(0,32),meta=raw.subarray(32,32+Number(header.readBigUInt64LE(16))),m=JSON.parse(meta);
  return{schema:'apple-resume-inspection-v1',complete:true,gpuInitialized:false,pinnedRevision:PIN,buildIdentity:BUILD,binarySha256:request.binary.sha256,
    checkpoint:{...request.checkpoint,headerSha256:sha(header),metadataSha256:sha(meta)},datasetId:request.dataset.sha256,recipeSha256:sha(Buffer.from(request.expectedRecipeJSON)),rngStateSha256:sha(Buffer.from(m.random_state.mt19937_64)),recipeArguments:request.recipeArguments,preparedFiles:request.preparedFiles,
    checks:{crc32:true,finitePayload:true,allAdamMoments:true,strategyState:true,rngRoundTrip:true,recipeMatch:true,datasetPayloads:true,cameraOrder:true}};
}
function boundary({behavior,killBehavior}={}){
  const state={calls:[],kills:[],errors:[]};let ready;state.ready=new Promise(r=>ready=r);
  const finish=(child,{out='',err='',code=0,signal=null}={})=>{if(child.finished)return;child.finished=true;child.stdout.end(out);child.stderr.end(err);child.emit('exit',code,signal);child.emit('close',code,signal);};
  const spawnImpl=(file,args,options)=>{
    const child=new EventEmitter();child.pid=123456789;child.stdout=new PassThrough();child.stderr=new PassThrough();state.child=child;
    state.calls.push({file,args,options});
    setImmediate(async()=>{
      try{
        const request=JSON.parse(await fs.readFile(args[1],'utf8'));state.request=request;ready({child,request,requestFile:args[1],options});
        if(behavior)await behavior({child,request,requestFile:args[1],options,finish:opts=>finish(child,opts),state});
        else finish(child,{out:JSON.stringify(await reply(request))+'\n'});
      }catch(e){state.errors.push(e);finish(child,{err:String(e),code:90});}
    });return child;
  };
  const killGroup=(pid,signal)=>{state.kills.push({pid,signal});if(killBehavior)killBehavior({pid,signal,state,finish:opts=>finish(state.child,opts)});else finish(state.child,{code:null,signal});};
  return{spawnImpl,killGroup,state};
}

for(const mode of [{},{growth:true},{depth:true},{growth:true,depth:true}])test(`SYNTHETIC native response with real IO and exact private request ${JSON.stringify(mode)}`,async t=>{
  const f=await fixture(t,mode),seen=[],b=boundary({behavior:async({request,requestFile,options,finish})=>{
    const dirStat=await fs.stat(path.dirname(requestFile)),fileStat=await fs.stat(requestFile);
    assert.equal(dirStat.mode&0o7777,0o700);assert.equal(fileStat.mode&0o7777,0o600);assert.equal(fileStat.nlink,1);
    assert.deepEqual(await fs.readdir(path.dirname(requestFile)),['request.json']);
    assert.equal(options.shell,false);assert.equal(options.detached,true);assert.deepEqual(options.stdio,['ignore','pipe','pipe']);
    assert.equal(options.cwd,path.dirname(requestFile));assert.equal(options.env.LC_ALL,'C');assert.equal(options.env.DYLD_INSERT_LIBRARIES,undefined);assert.equal(options.env.NODE_OPTIONS,undefined);
    assert.equal(existsSync(options.env.VK_DRIVER_FILES),false);
    assert.deepEqual(request.preparedFiles.map(p=>p.path),[`${f.job}/prepared/dataset.json`,...f.payloadFiles]);
    assert.equal(request.expectedRecipeJSON,JSON.stringify(f.metadata.schedule_state.recipe));
    assert.deepEqual(request.recipeArguments.slice(0,12),['--loss','l1-ssim','--lr-scale','2','--depth-weight',String(f.metadata.schedule_state.recipe.depth_weight),'--scale-reg','0.029999999329447746','--opacity-reg','0.019999999552965164','--ssim-weight','0.20000000298023224']);
    assert.equal(request.recipeArguments.includes('--seed'),false);assert.equal(request.recipeArguments.includes('--resume'),false);
    const strategy=request.recipeArguments.indexOf('--strategy');assert.ok(strategy>=0);assert.equal(request.recipeArguments[strategy+1],mode.growth?'gradient-refine':'fixed-count');
    if(mode.growth)assert.deepEqual(request.recipeArguments.slice(-10),['--max-gaussians','100','--refine-every','2','--grow-fraction','0.10000000149011612','--gradient-threshold','0.00019999999494757503','--prune-opacity','0.003921568859368563']);
    seen.push(requestFile);finish({out:JSON.stringify(await reply(request)),err:'bounded native diagnostic\n'});
  }});
  const inspector=await createAppleResumeInspector({...f.config,spawnImpl:b.spawnImpl,killGroup:b.killGroup}),result=await inspector.inspect();
  assert.equal(result.resumeAuthorized,false);assert.equal(result.inspectionOnly,true);assert.equal(result.nativeInspection.complete,true);
  assert.equal(result.checkpoint.file.sha256,sha(f.cp));assert.equal(result.prepared.manifest.sha256,sha(f.manifest));
  assert.ok(Object.isFrozen(result.nativeInspection.checks));assert.match(result.requestSha256,/^[0-9a-f]{64}$/);
  assert.equal(b.state.calls[0].file,`${f.bin}/native`);assert.deepEqual(b.state.calls[0].args,['--inspect-resume-json',seen[0]]);
  assert.equal(b.state.errors.length,0);assert.equal(b.state.kills.length,0);await empty(f.scratch);
  const again=await inspector.inspect();assert.equal(again.nativeInspection.complete,true);assert.notEqual(seen[0],seen[1]);await empty(f.scratch);
});
test('constructor and invocation accept no client paths/proofs/options',async t=>{
  const f=await fixture(t),b=boundary();await rejects('INVALID_OPTIONS',()=>createAppleResumeInspector({...f.config,checkpointPath:'/etc/passwd'}));
  const inspector=await createAppleResumeInspector({...f.config,spawnImpl:b.spawnImpl,killGroup:b.killGroup});
  for(const opts of [{path:'/etc/passwd'},{nativeInspection:{}},{expected:{}},{args:[]},{signal:'no'}])await rejects('INVALID_OPTIONS',()=>inspector.inspect(opts));
  assert.equal(b.state.calls.length,0);await empty(f.scratch);
});
test('missing capability/hash, wrong attested binary and stale build refuse before spawning or writing',async t=>{
  const f=await fixture(t),b=boundary();
  const base={...f.config,spawnImpl:b.spawnImpl,killGroup:b.killGroup};
  await rejects('INCOMPATIBLE_CAPABILITY',()=>createAppleResumeInspector({...base,capabilities:{...caps,checkpointInspection:undefined}}));
  await rejects('INVALID_ATTESTATION',()=>createAppleResumeInspector({...base,binary:{root:f.bin,file:{relative:'native',expected:{bytes:10,sha256:'bad'}}}}));
  let x=await createAppleResumeInspector({...base,binary:{root:f.bin,file:{relative:'native',expected:{...f.config.binary.file.expected,sha256:'0'.repeat(64)}}}});
  await rejects('IDENTITY_MISMATCH',()=>x.inspect());
  x=await createAppleResumeInspector({...base,capabilities:{...caps,buildIdentity:'b'.repeat(64)}});await rejects('INCOMPATIBLE_BUILD',()=>x.inspect());
  assert.equal(b.state.calls.length,0);await empty(f.scratch);
});
test('scratch root must be private, real, existing and disjoint from input scopes',async t=>{
  const f=await fixture(t);await fs.chmod(f.scratch,0o755);await rejects('UNSAFE_SCRATCH',()=>createAppleResumeInspector(f.config));await fs.chmod(f.scratch,0o700);
  await fs.symlink(f.scratch,`${f.outer}/alias`);await rejects('UNSAFE_PATH',()=>createAppleResumeInspector({...f.config,scratchRoot:`${f.outer}/alias`}));
  await rejects('MISSING_FILE',()=>createAppleResumeInspector({...f.config,scratchRoot:`${f.outer}/missing`}));
  await rejects('UNSAFE_SCRATCH',()=>createAppleResumeInspector({...f.config,scratchRoot:f.job}));
});
for(const [label,mutate,code]of[
  ['legacy recipe',f=>f.metadata.schedule_state.recipe.version=1,'UNSUPPORTED_RECIPE'],
  ['payload traversal',f=>f.dataset.frames[0].rgb='../native','INVALID_DATASET'],
  ['duplicate payload',f=>f.dataset.frames[1].rgb=f.dataset.frames[0].rgb,'INVALID_DATASET'],
  ['zero image dimension',f=>f.dataset.frames[0].camera.width=0,'INVALID_DATASET'],
  ['unknown metadata recipe flag',f=>f.metadata.schedule_state.recipe.future=true,'UNSUPPORTED_METADATA']
])test(`preflight refuses ${label}`,async t=>{
  const f=await fixture(t);mutate(f);await rewrite(f);const b=boundary(),x=await createAppleResumeInspector({...f.config,spawnImpl:b.spawnImpl,killGroup:b.killGroup});
  await rejects(code,()=>x.inspect());assert.equal(b.state.calls.length,0);await empty(f.scratch);
});
test('request serialization size is bounded before any private directory allocation',async t=>{
  const f=await fixture(t),b=boundary(),x=await createAppleResumeInspector({...f.config,limits:{...f.config.limits,requestBytes:64},spawnImpl:b.spawnImpl,killGroup:b.killGroup});
  await rejects('SIZE_LIMIT',()=>x.inspect());await empty(f.scratch);assert.equal(b.state.calls.length,0);
});
for(const [label,mutate]of[
  ['complete',r=>r.complete=false],['GPU initialization',r=>r.gpuInitialized=true],['pin',r=>r.pinnedRevision='x'],
  ['build',r=>r.buildIdentity='b'.repeat(64)],['binary hash',r=>r.binarySha256='b'.repeat(64)],
  ['checkpoint path',r=>r.checkpoint.path='/other/checkpoint'],['checkpoint size',r=>r.checkpoint.bytes++],
  ['checkpoint hash',r=>r.checkpoint.sha256='b'.repeat(64)],['header hash',r=>r.checkpoint.headerSha256='b'.repeat(64)],
  ['metadata hash',r=>r.checkpoint.metadataSha256='b'.repeat(64)],['dataset hash',r=>r.datasetId='b'.repeat(64)],
  ['recipe hash',r=>r.recipeSha256='b'.repeat(64)],['RNG hash',r=>r.rngStateSha256='b'.repeat(64)],
  ['prepared order',r=>r.preparedFiles.reverse()],['missing prepared file',r=>r.preparedFiles.pop()],
  ['prepared path',r=>r.preparedFiles[1].path='/foreign/rgb'],['prepared size',r=>r.preparedFiles[1].bytes++],['prepared hash',r=>r.preparedFiles[1].sha256='b'.repeat(64)],
  ['recipe flag reset',r=>r.recipeArguments.pop()],['unknown success field',r=>r.extra='future'],
  ...['crc32','finitePayload','allAdamMoments','strategyState','rngRoundTrip','recipeMatch','datasetPayloads','cameraOrder'].map(k=>[k,r=>r.checks[k]=false])
])test(`SYNTHETIC response refuses ${label}`,async t=>{
  const f=await fixture(t),b=boundary({behavior:async({request,finish})=>{const r=await reply(request);mutate(r);finish({out:JSON.stringify(r)});}}),x=await createAppleResumeInspector({...f.config,spawnImpl:b.spawnImpl,killGroup:b.killGroup});
  await rejects('INVALID_NATIVE_RESPONSE',()=>x.inspect());await empty(f.scratch);
});
for(const [label,out]of[['empty',''],['malformed','not-json'],['duplicate','{"complete":true,"complete":false}'],['trailing','{}garbage'],['UTF8',Buffer.from([0xff])]])test(`bounded native JSON refuses ${label}`,async t=>{
  const f=await fixture(t),b=boundary({behavior:({finish})=>finish({out})}),x=await createAppleResumeInspector({...f.config,spawnImpl:b.spawnImpl,killGroup:b.killGroup});
  await assert.rejects(()=>x.inspect(),e=>['CORRUPT_JSON','SIZE_LIMIT'].includes(e.code));await empty(f.scratch);
});
test('nonzero or signalled exit cannot publish valid-looking success JSON',async t=>{
  for(const exit of [{code:1,signal:null},{code:null,signal:'SIGSEGV'}]){
    const f=await fixture(t),b=boundary({behavior:async({request,finish})=>finish({out:JSON.stringify(await reply(request)),err:'native refusal',...exit})}),x=await createAppleResumeInspector({...f.config,spawnImpl:b.spawnImpl,killGroup:b.killGroup});
    await assert.rejects(()=>x.inspect(),e=>e.code==='NATIVE_REFUSED'&&e.stderr==='native refusal');await empty(f.scratch);
  }
});
for(const stream of ['stdout','stderr'])test(`${stream} limit terminates the process group, bounds capture and removes the request`,async t=>{
  const f=await fixture(t),b=boundary({behavior:({child})=>child[stream].write(Buffer.alloc(256,0x61))}),x=await createAppleResumeInspector({...f.config,limits:{...f.config.limits,[`${stream}Bytes`]:128},spawnImpl:b.spawnImpl,killGroup:b.killGroup});
  await assert.rejects(()=>x.inspect(),e=>e.code==='OUTPUT_LIMIT'&&Buffer.byteLength(e.stderr)<=128);
  assert.deepEqual(b.state.kills.map(k=>k.signal),['SIGTERM']);await empty(f.scratch);
});
test('valid output is not accepted before process close; concurrent inspect is refused',async t=>{
  const f=await fixture(t);let release;
  const gate=new Promise(r=>release=r),b=boundary({behavior:async({child,request,finish})=>{child.stdout.write(JSON.stringify(await reply(request)));await gate;finish();}}),x=await createAppleResumeInspector({...f.config,spawnImpl:b.spawnImpl,killGroup:b.killGroup});
  let done=false;const pending=x.inspect().finally(()=>done=true);await b.state.ready;await rejects('BUSY',()=>x.inspect());await new Promise(r=>setImmediate(r));assert.equal(done,false);release();assert.equal((await pending).nativeInspection.complete,true);await empty(f.scratch);
});
test('cancellation before spawn and during child execution fails closed with cleanup',async t=>{
  const f=await fixture(t),c=new AbortController(),b=boundary({behavior:()=>{}}),x=await createAppleResumeInspector({...f.config,spawnImpl:b.spawnImpl,killGroup:b.killGroup});
  c.abort();await rejects('CANCELLED',()=>x.inspect({signal:c.signal}));assert.equal(b.state.calls.length,0);
  const active=new AbortController(),p=x.inspect({signal:active.signal});await b.state.ready;active.abort();await rejects('CANCELLED',()=>p);assert.equal(b.state.kills[0].signal,'SIGTERM');await empty(f.scratch);
});
test('timeout escalates from TERM to KILL and waits for close before cleanup',async t=>{
  const f=await fixture(t),b=boundary({behavior:()=>{},killBehavior:({signal,finish})=>{if(signal==='SIGKILL')finish({code:null,signal});}}),x=await createAppleResumeInspector({...f.config,limits:{timeoutMs:200,graceMs:10,reapMs:30},spawnImpl:b.spawnImpl,killGroup:b.killGroup});
  await rejects('TIMEOUT',()=>x.inspect());assert.deepEqual(b.state.kills.map(k=>k.signal),['SIGTERM','SIGKILL']);await empty(f.scratch);
});
test('unreaped process retains only bounded private scratch, reports recovery, and quarantines reuse',async t=>{
  const f=await fixture(t),b=boundary({behavior:()=>{},killBehavior:()=>{}}),x=await createAppleResumeInspector({...f.config,limits:{timeoutMs:200,graceMs:5,reapMs:10},spawnImpl:b.spawnImpl,killGroup:b.killGroup});
  await assert.rejects(()=>x.inspect(),e=>e.code==='CLEANUP_REQUIRED'&&e.cleanupRequired===true&&e.cause.code==='PROCESS_NOT_REAPED'&&e.cause.processGroupId===123456789);
  assert.equal((await fs.readdir(f.scratch)).length,1);await rejects('INSPECTOR_QUARANTINED',()=>x.inspect());
});
test('synchronous and emitted spawn failures clean requests and never authorize inspection',async t=>{
  const f=await fixture(t);
  const throwing=await createAppleResumeInspector({...f.config,spawnImpl:()=>{throw Object.assign(new Error('injected'),{code:'ENOENT'});}});
  await rejects('SPAWN_FAILED',()=>throwing.inspect());await empty(f.scratch);
  const emitted=await createAppleResumeInspector({...f.config,spawnImpl:()=>{const c=new EventEmitter();c.stdout=new PassThrough();c.stderr=new PassThrough();setImmediate(()=>{c.emit('error',new Error('exec denied'));c.stdout.end();c.stderr.end();c.emit('close',-1,null);});return c;}});
  await rejects('SPAWN_FAILED',()=>emitted.inspect());await empty(f.scratch);
});
for(const target of ['binary','checkpoint','dataset','payload','request'])test(`post-exit ${target} mutation is detected despite a valid-looking native response`,async t=>{
  const f=await fixture(t),b=boundary({behavior:async({request,requestFile,finish})=>{
    const out=JSON.stringify(await reply(request));const file={binary:request.binary.path,checkpoint:request.checkpoint.path,dataset:request.dataset.path,payload:request.preparedFiles[1].path,request:requestFile}[target];
    const raw=await fs.readFile(file);raw[raw.length-1]^=1;await fs.writeFile(file,raw);finish({out});
  }}),x=await createAppleResumeInspector({...f.config,spawnImpl:b.spawnImpl,killGroup:b.killGroup});
  await assert.rejects(()=>x.inspect(),e=>['IDENTITY_MISMATCH','UNSTABLE_FILE'].includes(e.code));await empty(f.scratch);
});
test('same-content executable inode replacement is caught by post-run identity checks',async t=>{
  const f=await fixture(t),b=boundary({behavior:async({request,finish})=>{
    const out=JSON.stringify(await reply(request)),data=await fs.readFile(request.binary.path);await fs.rename(request.binary.path,`${f.bin}/old`);await fs.writeFile(request.binary.path,data,{mode:0o700});finish({out});
  }}),x=await createAppleResumeInspector({...f.config,spawnImpl:b.spawnImpl,killGroup:b.killGroup});
  await rejects('UNSTABLE_FILE',()=>x.inspect());await empty(f.scratch);
});
test('foreign files and replaced request inodes are never recursively removed',async t=>{
  for(const kind of ['extra','replace']){
    const f=await fixture(t),b=boundary({behavior:async({request,requestFile,finish})=>{
      const out=JSON.stringify(await reply(request));if(kind==='extra')await fs.writeFile(path.join(path.dirname(requestFile),'foreign.txt'),'retain');
      else{await fs.rename(requestFile,requestFile+'.old');await fs.writeFile(requestFile,'foreign');}finish({out});
    }}),x=await createAppleResumeInspector({...f.config,spawnImpl:b.spawnImpl,killGroup:b.killGroup});
    await assert.rejects(()=>x.inspect(),e=>e.code==='CLEANUP_REQUIRED'&&e.cleanupRequired===true);await rejects('INSPECTOR_QUARANTINED',()=>x.inspect());
    const dir=path.join(f.scratch,(await fs.readdir(f.scratch))[0]);assert.equal(await fs.readFile(path.join(dir,kind==='extra'?'foreign.txt':'request.json'),'utf8'),kind==='extra'?'retain':'foreign');
  }
});

test('trusted constructor configuration is snapshotted before async IO',async t=>{
  const f=await fixture(t),b=boundary(),creating=createAppleResumeInspector({...f.config,spawnImpl:b.spawnImpl,killGroup:b.killGroup});
  f.config.binary.root='/foreign';f.config.inputs.root='/foreign';f.config.inputs.checkpoint.relative='other';
  f.config.inputs.dataset.expected.sha256='b'.repeat(64);f.config.capabilities.buildIdentity='b'.repeat(64);f.config.limits.requestBytes=1;
  const x=await creating;assert.equal((await x.inspect()).nativeInspection.complete,true);assert.equal(b.state.calls[0].file,`${f.bin}/native`);await empty(f.scratch);
});
for(const target of ['binary','checkpoint','payload'])for(const kind of ['symlink','hardlink'])test(`scoped ${target} ${kind} refuses before native execution`,async t=>{
  const f=await fixture(t),file={binary:`${f.bin}/native`,checkpoint:`${f.job}/output/state.lfapple`,payload:f.payloadFiles[0]}[target];
  if(kind==='symlink'){await fs.rename(file,file+'.original');await fs.symlink(file+'.original',file);}else await fs.link(file,file+'.extra');
  const b=boundary(),x=await createAppleResumeInspector({...f.config,spawnImpl:b.spawnImpl,killGroup:b.killGroup});
  await rejects('UNSAFE_FILE',()=>x.inspect());assert.equal(b.state.calls.length,0);await empty(f.scratch);
});
test('approved scratch root replacement is refused before allocation or spawn',async t=>{
  const f=await fixture(t),b=boundary(),x=await createAppleResumeInspector({...f.config,spawnImpl:b.spawnImpl,killGroup:b.killGroup});
  await fs.rename(f.scratch,f.scratch+'.original');await fs.mkdir(f.scratch,{mode:0o700});
  await rejects('ROOT_CHANGED',()=>x.inspect());assert.equal(b.state.calls.length,0);await empty(f.scratch);await empty(f.scratch+'.original');
});
test('renamed private directory and replacement symlink are retained without touching a foreign directory',async t=>{
  const f=await fixture(t),foreign=`${f.outer}/foreign`;await fs.mkdir(foreign);await fs.writeFile(`${foreign}/sentinel`,'keep');
  const b=boundary({behavior:async({request,requestFile,finish})=>{
    const out=JSON.stringify(await reply(request)),dir=path.dirname(requestFile);await fs.rename(dir,dir+'.original');await fs.symlink(foreign,dir);finish({out});
  }}),x=await createAppleResumeInspector({...f.config,spawnImpl:b.spawnImpl,killGroup:b.killGroup});
  await rejects('CLEANUP_REQUIRED',()=>x.inspect());assert.equal(await fs.readFile(`${foreign}/sentinel`,'utf8'),'keep');assert.equal((await fs.readdir(f.scratch)).length,2);
});
test('a request hardlink created during native execution blocks cleanup',async t=>{
  const f=await fixture(t),b=boundary({behavior:async({request,requestFile,finish})=>{
    const out=JSON.stringify(await reply(request));await fs.link(requestFile,`${f.scratch}/foreign-link`);finish({out});
  }}),x=await createAppleResumeInspector({...f.config,spawnImpl:b.spawnImpl,killGroup:b.killGroup});
  await rejects('CLEANUP_REQUIRED',()=>x.inspect());assert.equal((await fs.stat(`${f.scratch}/foreign-link`)).nlink,2);
});
test('output pipe errors terminate and reap the child before removing its request',async t=>{
  const f=await fixture(t),b=boundary({behavior:({child})=>child.stdout.emit('error',new Error('deterministic pipe failure'))}),x=await createAppleResumeInspector({...f.config,spawnImpl:b.spawnImpl,killGroup:b.killGroup});
  await rejects('PROCESS_IO_FAILED',()=>x.inspect());assert.deepEqual(b.state.kills.map(k=>k.signal),['SIGTERM']);assert.equal(b.state.child.finished,true);await empty(f.scratch);
});
test('cancellation immediately after close refuses a valid-looking response',async t=>{
  const f=await fixture(t),controller=new AbortController(),b=boundary({behavior:async({request,finish})=>{finish({out:JSON.stringify(await reply(request))});controller.abort();}}),x=await createAppleResumeInspector({...f.config,spawnImpl:b.spawnImpl,killGroup:b.killGroup});
  await rejects('CANCELLED',()=>x.inspect({signal:controller.signal}));await empty(f.scratch);
});
test('a native refusal does not bypass subsequent input identity validation',async t=>{
  const f=await fixture(t),b=boundary({behavior:async({request,finish})=>{await fs.writeFile(request.preparedFiles[1].path,Buffer.alloc(12));finish({err:'native refusal',code:2});}}),x=await createAppleResumeInspector({...f.config,spawnImpl:b.spawnImpl,killGroup:b.killGroup});
  await assert.rejects(()=>x.inspect(),e=>['IDENTITY_MISMATCH','UNSTABLE_FILE'].includes(e.code));await empty(f.scratch);
});

const native='/Users/ben/work/lichtfeld-local-build/training/lichtfeld_mac_train';
test('REAL CPU process refuses a synthetic CRC-corrupt checkpoint with drivers unavailable; no GPU fixture creation', {skip:process.platform!=='darwin'||!existsSync(native)},async t=>{
  const f=await fixture(t);f.cp[f.cp.length-1]^=1;await fs.writeFile(`${f.job}/output/state.lfapple`,f.cp);f.config.inputs.checkpoint.expected=expected(f.cp);
  // This is a current byte observation of the explicitly known executable,
  // not historical job/build provenance or a native-produced success fixture.
  const io=await createAppleResumeIO({root:path.dirname(native),files:{binary:{relative:path.basename(native),maxBytes:512*1024**2}}});
  const binary=await io.hashFile('binary');f.config.binary={root:path.dirname(native),file:{relative:path.basename(native),expected:{bytes:binary.bytes,sha256:binary.sha256}}};
  const inspector=await createAppleResumeInspector(f.config);
  await assert.rejects(()=>inspector.inspect(),e=>{assert.ok(e instanceof AppleResumeInspectorError);assert.equal(e.code,'NATIVE_REFUSED');assert.equal(e.exitCode,2);assert.match(e.stderr,/CRC32 checksum mismatch/);return true;});
  await empty(f.scratch);assert.deepEqual((await fs.readdir(`${f.job}/output`)).sort(),['state.lfapple']);
});
