import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {spawn} from 'node:child_process';
import {createHash, randomUUID} from 'node:crypto';
import {isDeepStrictEqual} from 'node:util';
import {fileSignature,sameFileSignature} from './server-history.mjs';
import {captureAppleTrainingSource} from './apple-training-source-provenance.mjs';
import {captureAppleTrainingRuntime} from './apple-training-runtime-provenance.mjs';
import {acquireAppleTrainingLease} from './apple-training-launch-lease.mjs';
import {admitAppleResume} from './apple-training-resume-admission.mjs';
import {createAppleResumeStager} from './apple-training-resume-staging.mjs';
import {createAppleResumeIO} from './apple-training-resume-io.mjs';
import {appleResumeScopes,appleResumeRecord,validateAppleResumeRecord,verifyResumedReport} from './apple-training-resume-launch.mjs';

const PIN='02f40876803a2cfb78c9602be2dc05a4e433280f', LIMIT=32768;
const fail=(message,statusCode=422)=>Object.assign(Error(message),{statusCode,code:'APPLE_TRAINING'});
const inside=(root,file)=>file.startsWith(root+path.sep);
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
// Keep the observed identity private; publication must not re-baseline a file
// that changed after its hash was checked while other artifacts were read.
const proofSignatures=new WeakMap();
const terminal=status=>['failed','cancelled','experimental-complete'].includes(status);
const jobID=id=>typeof id==='string'&&/^apple-[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/.test(id);
const runID=id=>typeof id==='string'&&/^[A-Za-z0-9_-]{1,120}$/.test(id);
const defaults={strategy:'fixed-count',loss:'l1',maxGaussians:1000000,refineEvery:100,growFraction:0.02,gradientThreshold:0.0002,pruneOpacity:1/255};
const strategies=['fixed-count','gradient-refine'],losses=['l1','l2','l1-ssim'];
function trainingConfig(options={},limit=2000000,stored=false) {
  if(!options||typeof options!=='object'||Array.isArray(options)||Object.keys(options).some(k=>!Object.hasOwn(defaults,k)&&k!=='depthWeight'))throw fail('Unsupported training configuration');
  if(Object.hasOwn(options,'depthWeight')&&(!Number.isFinite(options.depthWeight)||options.depthWeight<0||options.depthWeight>10))throw fail('Depth weight must be finite in [0,10]');
  const c={...defaults,maxGaussians:Math.min(defaults.maxGaussians,limit),...options};
  if(!strategies.includes(c.strategy)||!losses.includes(c.loss)||!Number.isInteger(c.maxGaussians)||c.maxGaussians<1||c.maxGaussians>limit||!Number.isInteger(c.refineEvery)||c.refineEvery<1||c.refineEvery>1000000||!Number.isFinite(c.growFraction)||c.growFraction<0||c.growFraction>1||!Number.isFinite(c.gradientThreshold)||!Number.isFinite(Math.fround(c.gradientThreshold))||c.gradientThreshold<0||!Number.isFinite(c.pruneOpacity)||c.pruneOpacity<0||Math.fround(c.pruneOpacity)>=1)throw fail('Invalid experimental strategy, loss, or refinement bounds');
  if(c.strategy==='fixed-count'&&!stored&&Object.keys(options).some(k=>!['strategy','loss','depthWeight'].includes(k)))throw fail('Refinement options require gradient-refine');
  return c.strategy==='fixed-count'?{...(stored?options:{}),strategy:c.strategy,loss:c.loss,...(Object.hasOwn(options,'depthWeight')?{depthWeight:options.depthWeight}:{})}:c;
}
function verifyCounts(job,v,initial,final) {
  const c=job.state.config,strategy=c?.strategy??'fixed-count';
  const weightMatches=n=>Number.isFinite(n)&&n>0&&Math.abs(n-c.depthWeight)<=1e-6*Math.max(c.depthWeight,1e-12);
  if((c?.depthWeight??0)>0&&(!weightMatches(v.depthWeight)||!weightMatches(v.depthMetrics?.weight)||v.depthMetrics?.units!=='m'||v.depthMetrics?.representation!=='expected-camera-z'||v.depthMetrics?.cudaParityQualified!==false))throw fail('Native depth supervision differs from the requested experiment');
  if(!(c?.depthWeight>0)&&v.depthWeight>0)throw fail('Native report unexpectedly enabled depth supervision');
  if(v.strategy!==strategy||!Number.isSafeInteger(v.gaussians)||v.gaussians<1||v.gaussians!==final||v.gaussians>(c?.maxGaussians??Infinity)||c&&v.loss!==c.loss||!c&&v.loss!==undefined&&!losses.includes(v.loss)||v.initialGaussians!==undefined&&v.initialGaussians!==initial||strategy==='fixed-count'&&final!==initial||strategy==='gradient-refine'&&v.initialGaussians!==initial)throw fail('Native strategy/loss/count differs from the requested experiment');
  if(strategy==='gradient-refine'){
    const r=v.refinement,near=(a,b)=>Number.isFinite(a)&&Math.abs(a-b)<=1e-6*Math.max(Math.abs(a),Math.abs(b),1e-12);
    if(!r||r.maxGaussians!==c.maxGaussians||r.refineEvery!==c.refineEvery||['growFraction','gradientThreshold','pruneOpacity'].some(k=>!near(r[k],c[k]))||r.selection!=='max-normalized-screen-gradient-topk-stable-ties'||r.split!=='pinned-long-axis')throw fail('Native refinement settings differ from the requested experiment');
    if(['refinementWindows','totalSplit','totalPruned','topologyChanges'].some(k=>!Number.isSafeInteger(v[k])||v[k]<0)||v.refinementWindows!==Math.floor(job.iterations/c.refineEvery)||v.topologyChanges>v.refinementWindows||initial+v.totalSplit-v.totalPruned!==final||!Array.isArray(v.topologyEvents)||v.topologyEvents.length!==Math.min(v.topologyChanges,100)||v.topologyEventsTruncated!==(v.topologyChanges>100))throw fail('Native topology accounting is inconsistent');
  }else if(v.refinement!==undefined&&v.refinement!==null)throw fail('Fixed-count report contains refinement settings');
  job.state.initialGaussians=initial;job.state.gaussians=final;
}
function qualitySummary(report) {
  const before=report.heldoutBefore,after=report.heldoutAfter;
  if(!Array.isArray(before)||!Array.isArray(after)||!before.length||before.length!==after.length)return null;
  const valid=rows=>rows.every(r=>r&&typeof r.frame==='string'&&r.frame.trim()&&Number.isFinite(r.psnr_db)&&Number.isFinite(r.ssim));
  if(!valid(before)||!valid(after))return null;
  const frames=new Set(before.map(r=>r.frame));
  if(frames.size!==before.length||new Set(after.map(r=>r.frame)).size!==after.length||after.some(r=>!frames.has(r.frame)))return null;
  const mean=key=>{const b=before.reduce((sum,r)=>sum+r[key]/before.length,0),a=after.reduce((sum,r)=>sum+r[key]/after.length,0);return {before:b,after:a,delta:a-b}};
  const psnrDb=mean('psnr_db'),ssim=mean('ssim');
  if(![...Object.values(psnrDb),...Object.values(ssim)].every(Number.isFinite))return null;
  const result={sameCameras:true,cameraCount:before.length,psnrDb,ssim};
  const depthRows=[...before,...after];
  if(report.depthMetrics?.units==='m'&&report.depthMetrics?.representation==='expected-camera-z'&&depthRows.every(r=>Number.isFinite(r.depth_rmse_m)&&r.depth_rmse_m>=0&&Number.isFinite(r.depth_coverage)&&r.depth_coverage>0&&r.depth_coverage<=1&&Number.isSafeInteger(r.depth_matched_pixels)&&r.depth_matched_pixels>0&&Number.isSafeInteger(r.depth_target_valid_pixels)&&r.depth_target_valid_pixels>=r.depth_matched_pixels&&Math.abs(r.depth_coverage-r.depth_matched_pixels/r.depth_target_valid_pixels)<=1e-9)){
    const depthRmseM=mean('depth_rmse_m'),depthCoverage=mean('depth_coverage');
    if([...Object.values(depthRmseM),...Object.values(depthCoverage)].every(Number.isFinite))Object.assign(result,{depthRmseM,depthCoverage});
  }
  return result;
}
function owned(root,relative) {
  if(typeof relative!=='string'||!relative||path.isAbsolute(relative)||/[\\\x00-\x1f]/.test(relative)||relative.split('/').some(v=>!v||v==='.'||v==='..'))throw fail('Invalid artifact name');
  const base=fs.realpathSync(root),file=path.resolve(base,relative),real=fs.realpathSync(file);
  if(!inside(base,real)||real!==file||!fs.statSync(real).isFile())throw fail('Artifact escapes its approved root');
  return real;
}
function jsonFile(root,name) {
  const file=owned(root,name),before=fileSignature(file);
  if(fs.statSync(file).size>16*1024*1024)throw fail('Oversized JSON artifact');
  const bytes=fs.readFileSync(file),value=JSON.parse(bytes);
  if(!sameFileSignature(fileSignature(file),before))throw fail('JSON artifact changed during read');
  return {file,bytes,value};
}
function inspect(file,{ply=false,checkpoint=false}={}) {
  const stat=fs.lstatSync(file),before=fileSignature(file);
  if(!stat.isFile()||stat.isSymbolicLink()||stat.nlink!==1||stat.size<=0)throw fail('Expected a nonempty regular artifact');
  const fd=fs.openSync(file,'r'),head=Buffer.alloc(Math.min(65536,stat.size));
  try {fs.readSync(fd,head,0,head.length,0)} finally {fs.closeSync(fd)}
  let gaussians;
  if(ply) {
    const text=head.toString('ascii'),end=/end_header\r?\n/.exec(text),lines=text.slice(0,end?.index).split(/\r?\n/);
    const elements=lines.filter(s=>s.startsWith('element ')),props=lines.filter(s=>s.startsWith('property '));
    gaussians=Number(/^element vertex ([1-9]\d*)$/.exec(elements[0]||'')?.[1]);
    const names=props.map(s=>s.split(' ')[2]),required=['x','y','z','f_dc_0','f_dc_1','f_dc_2','opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3'];
    if(!/^ply\r?\n/.test(text)||!end||!lines.includes('format binary_little_endian 1.0')||elements.length!==1||!Number.isSafeInteger(gaussians)||gaussians<1||props.some(s=>!/^property float \w+$/.test(s))||new Set(names).size!==names.length||required.some(n=>!names.includes(n))||end.index+end[0].length+gaussians*props.length*4!==stat.size)throw fail('Invalid Gaussian PLY header/body length');
  }
  if(checkpoint&&head.subarray(0,8).toString()!=='LFVKCP01')throw fail('Invalid Apple checkpoint header');
  return {before,artifact:{path:file,bytes:stat.size,...(ply?{gaussians}:{}),
    ...(checkpoint?{validation:'header-and-sha256',nativeStateValidated:false,resumeAuthorized:false}:{})}};
}
async function proof(file,options) {
  const {before,artifact}=inspect(file,options);
  const hash=createHash('sha256');for await(const chunk of fs.createReadStream(file))hash.update(chunk);
  if(!sameFileSignature(before,fileSignature(file)))throw fail('Artifact changed during verification');
  const result={...artifact,sha256:hash.digest('hex')};proofSignatures.set(result,before);return result;
}
function proofSync(file,options) {
  const {before,artifact}=inspect(file,options),hash=createHash('sha256'),buffer=Buffer.alloc(256*1024),fd=fs.openSync(file,'r');
  try {let n;while((n=fs.readSync(fd,buffer,0,buffer.length,null)))hash.update(buffer.subarray(0,n))} finally {fs.closeSync(fd)}
  if(!sameFileSignature(before,fileSignature(file)))throw fail('Artifact changed during verification');
  const result={...artifact,sha256:hash.digest('hex')};proofSignatures.set(result,before);return result;
}

const hashOK=value=>typeof value==='string'&&/^[a-f0-9]{64}$/.test(value);
const childName=value=>typeof value==='string'&&/^[A-Za-z0-9][A-Za-z0-9_.-]*$/.test(value);
const metricRegistration=value=>value?.units==='m'&&value.representation==='camera-z'&&value.registeredTo==='color'&&value.registrationVerified===true;
const depthPixels=(width,height)=>{
  if(!Number.isSafeInteger(width)||!Number.isSafeInteger(height)||width<1||height<1||width*height>1048576)throw fail('Invalid bounded depth dimensions');
  return width*height;
};
// The trusted exporter owns the source audit. Before handing its result to
// Python, independently bind its declaration and every consumed file to that
// audit. Keep only fingerprints in memory; raw depth is read one frame at a time.
function rememberDepthFile(auth,root,relative,expected,{bytes,maximum=64*1024*1024,depthPixels:count,validPixels,mask}={}) {
  const file=owned(root,relative),before=fileSignature(file),stat=fs.statSync(file);
  if(!hashOK(expected)||stat.size>maximum||bytes!==undefined&&stat.size!==bytes)throw fail('Depth source size/hash declaration is invalid');
  const actual=proofSync(file);
  if(actual.sha256!==expected)throw fail('Depth source/model/image hash mismatch; approved input changed during preparation');
  if(count!==undefined){
    const raw=fs.readFileSync(file);let valid=0;
    for(let i=0;i<count;i++){
      const z=raw.readFloatLE(i*4);if(!Number.isFinite(z)||z<0)throw fail('Depth contains nonfinite or negative metres');
      valid+=z>0;
    }
    if(valid!==validPixels||valid===0)throw fail('Depth valid-pixel count mismatch');
  }
  if(mask){
    const raw=fs.readFileSync(file),depth=fs.readFileSync(mask);
    for(let i=0;i<raw.length;i++)if(raw[i]!==0&&raw[i]!==1||Boolean(raw[i])!==(depth.readFloatLE(i*4)>0))throw fail('Depth validity mask mismatch');
  }
  if(!sameFileSignature(fileSignature(file),before))throw fail('Depth source changed during authentication');
  auth.files.set(file,{root:fs.realpathSync(root),relative,signature:before});return actual;
}
function authenticateDepthManifest(jobDir,manifest,dataset) {
  const root=path.join(jobDir,'sensor-depth');
  if(typeof manifest!=='string'||!path.isAbsolute(manifest)||path.dirname(manifest)!==root||!childName(path.basename(manifest)))throw fail('Depth manifest must be owned by the new sensor-depth directory');
  const doc=jsonFile(root,path.basename(manifest)),m=doc.value;
  if(!m||m.schema_version!==1||m.kind!=='lichtfeld-apple-metric-depth'||!metricRegistration(m)||!path.isAbsolute(m.dataset||'')||fs.realpathSync(m.dataset)!==dataset)throw fail('Depth manifest does not authenticate registered camera-z metres for this dataset');
  if(m.source?.type!=='sensor'||typeof m.source.auditId!=='string'||!m.source.auditId.trim()||m.source.registration?.status!=='source-audited'||!Number.isFinite(m.source.depthUnitM)||m.source.depthUnitM<=0)throw fail('Depth manifest lacks audited sensor registration provenance');
  if(!Array.isArray(m.frames)||m.frames.length<1||m.frames.length>256)throw fail('Depth frame count exceeds the bounded sensor contract');
  const auth={files:new Map(),manifest:doc,frames:new Map(),dataset},timestamps=new Set(),depthNames=new Set();
  auth.proof=rememberDepthFile(auth,root,path.basename(manifest),sha(doc.bytes),{bytes:doc.bytes.length,maximum:16*1024*1024});
  for(const name of ['cameras.bin','images.bin'])rememberDepthFile(auth,dataset,'sparse/0/'+name,m.modelSha256?.[name]);
  for(const frame of m.frames){
    if(!frame||!childName(frame.name)||auth.frames.has(frame.name)||!childName(frame.depth)||depthNames.has(frame.depth))throw fail('Invalid or duplicate depth frame identity');
    if(typeof frame.sourceTimestampNs!=='string'||!/^[1-9][0-9]{0,19}$/.test(frame.sourceTimestampNs)||BigInt(frame.sourceTimestampNs)>0xffffffffffffffffn||timestamps.has(frame.sourceTimestampNs))throw fail('Depth source timestamp is not an exact unique uint64');
    const pixels=depthPixels(frame.width,frame.height);
    if(!Number.isSafeInteger(frame.validPixels)||frame.validPixels<1||frame.validPixels>pixels)throw fail('Invalid source depth validity');
    rememberDepthFile(auth,dataset,'images/'+frame.name,frame.colorSha256,{maximum:8*1024*1024});
    const depth=rememberDepthFile(auth,root,frame.depth,frame.sha256,{bytes:pixels*4,depthPixels:pixels,validPixels:frame.validPixels});
    if(frame.mask!==undefined||frame.maskSha256!==undefined){
      if(!childName(frame.mask))throw fail('Invalid depth mask name');
      rememberDepthFile(auth,root,frame.mask,frame.maskSha256,{bytes:pixels,mask:depth.path});
    }
    auth.frames.set(frame.name,frame);timestamps.add(frame.sourceTimestampNs);depthNames.add(frame.depth);
  }
  auth.imageNames=[...auth.frames.keys()].sort();assertDepthUnchanged(auth);return auth;
}
function assertDepthUnchanged(auth) {
  if(!auth)return;
  for(const [file,entry] of auth.files){
    if(owned(entry.root,entry.relative)!==file||!sameFileSignature(fileSignature(file),entry.signature))throw fail('Authenticated depth source changed during preparation or training');
  }
  if(!isDeepStrictEqual(fs.readdirSync(path.join(auth.dataset,'images')).sort(),auth.imageNames))throw fail('Depth source image-name set changed or does not match the entire dataset');
}
function authenticatePreparedDepth(auth,dataset,maxFrames=0) {
  const d=dataset.value.depth;
  if(!metricRegistration(d)||d.manifestSha256!==auth.proof.sha256||!isDeepStrictEqual(d.provenance,auth.manifest.value.source))throw fail('Prepared depth registration/provenance does not match the authenticated sensor manifest');
  const expected=auth.manifest.value.frames.slice(0,maxFrames||undefined),frames=dataset.value.frames;
  if(!Array.isArray(frames)||frames.length!==expected.length)throw fail('Prepared depth frame count differs from the requested source frames');
  const names=new Set(),files=new Set(),root=path.dirname(dataset.file);
  rememberDepthFile(auth,root,path.basename(dataset.file),sha(dataset.bytes),{bytes:dataset.bytes.length,maximum:16*1024*1024});
  for(let i=0;i<frames.length;i++){
    const frame=frames[i],source=auth.frames.get(frame?.name);
    if(!source||frame.name!==expected[i].name||names.has(frame.name)||!childName(frame.depth)||files.has(frame.depth)||frame.depth_source_timestamp_ns!==source.sourceTimestampNs)throw fail('Prepared depth name/timestamp mapping differs from source');
    const pixels=depthPixels(frame.camera?.width,frame.camera?.height);
    if(frame.camera.width>source.width||frame.camera.height>source.height||!Number.isSafeInteger(frame.depth_valid_pixels)||frame.depth_valid_pixels<1||frame.depth_valid_pixels>pixels)throw fail('Invalid prepared depth dimensions/validity');
    if(frame.camera.width===source.width&&frame.camera.height===source.height&&(frame.depth_sha256!==source.sha256||frame.depth_valid_pixels!==source.validPixels))throw fail('Unresized prepared depth differs from authenticated source');
    rememberDepthFile(auth,root,frame.depth,frame.depth_sha256,{bytes:pixels*4,depthPixels:pixels,validPixels:frame.depth_valid_pixels});
    names.add(frame.name);files.add(frame.depth);
  }
  assertDepthUnchanged(auth);
}

/** Trusted constructor configuration only; never spread an HTTP body here.
 * start accepts iterations, experimental:true and the bounded trainingConfig keys.
 * All child tests use explicit
 * injected fake runners; production always executes the configured local binary.
 * get returns server-owned artifact paths/URLs only after verification. HTTP
 * adapters may serve get(id).artifacts[allowlistedName].path; never a request path.
 */
export function createAppleTraining({workRoot,validatedTraining,
  binaryPath=path.join(os.homedir(),'work/lichtfeld-local-build/training/lichtfeld_mac_train'),
  prepareScriptPath=path.join(os.homedir(),'dev/arachnid-lichtfeld/tools/mac_training/prepare_dataset.py'),
  pythonPath=path.join(os.homedir(),'.venvs/vggt312a/bin/python'),budgetMiB=24576,maxWidth=512,maxFrames=0,maxGaussiansLimit=2000000,
  spawnImpl=spawn,killImpl=(pid,signal)=>process.kill(pid,signal),platform=process.platform,
  depthExporter=async options=>(await import('./tools/apple_metric_depth.mjs')).exportAppleMetricDepth(options),
  depthInspector=async options=>(await import('./tools/apple_metric_depth.mjs')).inspectAppleMetricDepth(options),
  probeTimeoutMs=5000,prepTimeoutMs=120000,trainTimeoutMs=1800000,cancelGraceMs=5000}={}) {
  if(!path.isAbsolute(workRoot||'')||typeof validatedTraining!=='function'||[binaryPath,prepareScriptPath,pythonPath].some(p=>typeof p!=='string'||!path.isAbsolute(p)))throw fail('Absolute trusted configuration and validatedTraining are required');
  if(!Number.isInteger(budgetMiB)||budgetMiB<64||budgetMiB>24576||!Number.isInteger(maxWidth)||maxWidth<16||maxWidth>4096||!Number.isInteger(maxFrames)||maxFrames<0||!Number.isInteger(maxGaussiansLimit)||maxGaussiansLimit<1||maxGaussiansLimit>2000000)throw fail('Invalid trusted preparation/budget bounds');
  const work=fs.realpathSync(workRoot),jobs=new Map(),children=new Set();let active=null,disposed=false,disposePromise,rootIdentity,restorationPending=true;
  const env={PATH:`${path.dirname(pythonPath)}:/usr/bin:/bin:/usr/sbin:/sbin`,LANG:'C',PYTHONNOUSERSITE:'1',PYTHONDONTWRITEBYTECODE:'1'};
  function live(job) {job?.lease?.assertHeld();if(disposed||job?.cancelRequested)throw fail('Apple training cancelled',499)}
  // Validate the target, but invoke the configured path: Python uses it to find pyvenv.cfg.
  function executable(file) {const real=fs.realpathSync(file);if(!fs.statSync(real).isFile())throw fail('Configured executable is not a file');fs.accessSync(real,fs.constants.X_OK);return file}
  function directory(job) {
    const root=path.join(work,'apple-training');
    if(!fs.existsSync(root))fs.mkdirSync(root,{mode:0o700});
    const s=fs.lstatSync(root),identity=`${s.dev}:${s.ino}`;
    if(s.isSymbolicLink()||!s.isDirectory()||fs.realpathSync(root)!==root||(rootIdentity&&identity!==rootIdentity))throw fail('Apple job root changed');
    rootIdentity=identity;
    if(job&&(fs.realpathSync(job.dir)!==job.dir||!inside(root,job.dir)))throw fail('Apple job directory changed');
    return root;
  }
  // Migration format: {schemaVersion:1, job:<saved get(id) API snapshot>} in job.json.
  // Paths/URLs and completion claims in records are never trusted on restoration.
  function persist(job) {
    if(active===job)job.lease?.assertHeld();
    directory(job);const temp=path.join(job.dir,`.job-${randomUUID()}.tmp`);
    const record={schemaVersion:1,job:{...job.state,tail:job.tail,progress:job.progress}};
    try {const fd=fs.openSync(temp,'wx',0o600);try{fs.writeFileSync(fd,JSON.stringify(record));fs.fsyncSync(fd)}finally{fs.closeSync(fd)}
      directory(job);fs.renameSync(temp,path.join(job.dir,'job.json'));
    } finally {if(fs.existsSync(temp))fs.unlinkSync(temp)}
  }
  function cancelledProgress(job,v) {
    if(v.status!=='cancelled'||v.checkpoint!=='state.lfapple'||!Number.isInteger(v.iteration)||v.iteration<0||v.iteration>job.iterations)throw fail('Cancellation checkpoint report is invalid');
    job.progress={iteration:v.iteration,total:job.iterations};
  }
  function restore() {
    if(!fs.existsSync(path.join(work,'apple-training')))return;
    const root=directory(),records=[];
    for(const entry of fs.readdirSync(root,{withFileTypes:true})){
      if(!entry.isDirectory()||!jobID(entry.name))continue;
      const dir=path.join(root,entry.name);let saved;
      try {const record=jsonFile(dir,'job.json').value;saved=record.job;
        if(record.schemaVersion!==1||!saved||saved.id!==entry.name||!runID(saved.runId)||!Number.isInteger(saved.iterations)||saved.iterations<1||saved.iterations>1000||!['validating','preparing','training','cancelling','failed','cancelled','experimental-complete'].includes(saved.status)||typeof saved.createdAt!=='string'||!Number.isFinite(Date.parse(saved.createdAt)))continue;
      } catch {continue}
      records.push({dir,saved});
    }
    records.sort((a,b)=>Date.parse(a.saved.createdAt)-Date.parse(b.saved.createdAt)||a.saved.id.localeCompare(b.saved.id));
    for(const {dir,saved:s} of records){
      const state={id:s.id,runId:s.runId,iterations:s.iterations,status:s.status,createdAt:new Date(s.createdAt).toISOString(),experimental:true,productionTraining:false,fullTrainingParity:false,artifactVerified:false,qualitySummary:null};
      for(const key of ['finishedAt','buildIdentity','error'])if(typeof s[key]==='string')state[key]=s[key].slice(0,key==='error'?1024:80);
      if(Number.isInteger(s.exitCode)||s.exitCode===null)state.exitCode=s.exitCode;
      if(Number.isInteger(s.budgetMiB)&&s.budgetMiB>=64&&s.budgetMiB<=24576)state.budgetMiB=s.budgetMiB;
      if(s.interrupted===true)state.interrupted=true;
      const iteration=Number.isInteger(s.progress?.iteration)&&s.progress.iteration>=0&&s.progress.iteration<=s.iterations?s.progress.iteration:0;
      const job={dir,iterations:s.iterations,tail:typeof s.tail==='string'?s.tail.slice(-LIMIT):'',progress:{iteration,total:s.iterations},state};
      jobs.set(s.id,job);
      try {
        directory(job);
        // Resumed jobs keep their parent linkage and resume provenance; the
        // record is restoration evidence only, never authority to relaunch.
        if(s.parentId!==undefined||s.resumedFromIteration!==undefined||s.resume!==undefined){
          state.resume=validateAppleResumeRecord(s.resume,{id:s.id,iterations:s.iterations,parentId:s.parentId,resumedFromIteration:s.resumedFromIteration,jobsRoot:root});
          state.parentId=s.parentId;state.resumedFromIteration=s.resumedFromIteration;
          if(s.completedIterations!==undefined){if(!Number.isInteger(s.completedIterations)||s.completedIterations<s.resumedFromIteration||s.completedIterations>s.iterations)throw fail('Invalid resumed completion count');state.completedIterations=s.completedIterations}
        }
        if(s.sourceProvenance!==undefined){
          const original=jsonFile(dir,'source-provenance.json'),p=s.sourceProvenance;
          if(p?.path!==original.file||p.bytes!==original.bytes.length||p.sha256!==sha(original.bytes)||
             p.runtimeAttested!==false||p.resumeAuthorized!==false||
             original.value.schema!=='apple-training-source-v1'||original.value.runId!==s.runId||
             original.value.identity!==p.identity||!hashOK(p.identity))throw fail('Original source provenance record changed');
          // Retain historical observation only, not current source validation
          // or authority to resume a legacy job.
          state.sourceProvenance={path:original.file,bytes:p.bytes,sha256:p.sha256,identity:p.identity,runtimeAttested:false,resumeAuthorized:false};
        }
        if(s.runtimeProvenance!==undefined){
          const original=jsonFile(dir,'runtime-provenance.json'),p=s.runtimeProvenance;
          if(p?.path!==original.file||p.bytes!==original.bytes.length||p.sha256!==sha(original.bytes)||
             p.runtimeAttested!==false||p.resumeAuthorized!==false||
             original.value.schema!=='apple-training-runtime-v1'||original.value.runId!==s.runId||
             original.value.runtimeAttested!==false||original.value.resumeAuthorized!==false||
             original.value.identity!==p.identity||!hashOK(p.identity))throw fail('Original runtime provenance record changed');
          state.runtimeProvenance={path:original.file,bytes:p.bytes,sha256:p.sha256,identity:p.identity,runtimeAttested:false,resumeAuthorized:false};
        }
        if(s.config!==undefined)state.config=trainingConfig(s.config,2000000,true);
        if(!terminal(state.status)){state.status='cancelled';state.interrupted=true;state.error='Server restarted before terminal verification; process was not resumed';delete state.exitCode;state.finishedAt=new Date().toISOString()}
        else if(state.status==='experimental-complete'||state.status==='cancelled'&&s.artifacts?.checkpoint){
          if(s.productionTraining!==false||s.fullTrainingParity!==false)throw fail('Invalid experimental job record');
          const verify=(name,relative,options)=>{const file=owned(dir,relative),expected=s.artifacts?.[name];
            if(!expected||expected.path!==file||expected.verified!==true||!Number.isSafeInteger(expected.bytes)||expected.bytes<=0||!/^[a-f0-9]{64}$/.test(expected.sha256||''))throw fail('Invalid persisted artifact descriptor');
            const actual=proofSync(file,options);if(actual.bytes!==expected.bytes||actual.sha256!==expected.sha256)throw fail('Persisted artifact hash changed');return actual;
          };
          const report=jsonFile(dir,'output/report.json'),v=report.value;
          if(state.status==='cancelled'){
            if(state.exitCode!==130)throw fail('Cancelled checkpoint requires native exit 130');cancelledProgress(job,v);
            if(state.resume&&v.iteration<state.resumedFromIteration)throw fail('Resumed cancellation checkpoint precedes its parent checkpoint');
            publish(job,{checkpoint:verify('checkpoint','output/state.lfapple',{checkpoint:true})});
          }else{
            const reportProof=verify('report','output/report.json'),trainedPLY=verify('trainedPLY','output/trained.ply',{ply:true});
            const dataset=jsonFile(dir,'prepared/dataset.json'),seed=proofSync(owned(dir,'seed.ply'),{ply:true});
            if(state.exitCode!==0||s.artifactVerified!==true||v.status!=='experimental-complete'||v.artifactVerified!==true||v.fullParity!==false||v.iteration!==job.iterations||!/^[a-f0-9]{64}$/.test(state.buildIdentity||'')||v.buildIdentity!==state.buildIdentity||v.datasetId!==sha(dataset.bytes)||reportProof.sha256!==sha(report.bytes))throw fail('Persisted completion report did not verify this experiment');
            if(state.config?.depthWeight>0){
              if(!path.isAbsolute(dataset.value.source||'')||!s.depthSource||!hashOK(s.depthSource.sha256))throw fail('Persisted depth provenance is missing');
              job.depthAuth=authenticateDepthManifest(dir,s.depthSource.path,fs.realpathSync(dataset.value.source));
              if(job.depthAuth.proof.sha256!==s.depthSource.sha256||job.depthAuth.proof.bytes!==s.depthSource.bytes)throw fail('Persisted depth source hash changed');
              authenticatePreparedDepth(job.depthAuth,dataset,dataset.value.frames?.length);
              state.depthSource=job.depthAuth.proof;
            }
            verifyCounts(job,v,seed.gaussians,trainedPLY.gaussians);
            // Old jobs did not publish a checkpoint. Do not adopt whatever
            // happens to exist on their disk now as original continuation state.
            const checkpoint=s.artifacts?.checkpoint?verify('checkpoint','output/state.lfapple',{checkpoint:true}):null;
            job.progress={iteration:v.iteration,total:job.iterations};state.artifactVerified=true;publish(job,{report:reportProof,trainedPLY,...(checkpoint?{checkpoint}:{})});state.qualitySummary=qualitySummary(v);
          }
        }
      }catch(e){state.status='failed';state.error=`Restoration failed: ${e.message}`;state.artifactVerified=false;state.qualitySummary=null;delete state.artifacts}
      // Normalize interrupted and invalid records, retaining only allowlisted fields.
      try{persist(job)}catch(e){state.persistenceError=e.message}
    }
  }
  function execute(binary,args,{job,timeout,cwd=work,collect=false}={}) {
    live(job);
    return new Promise((resolve,reject)=>{
      let child,done=false,deadline,escalation,failure,output='',line='';
      const handle={stopping:false,stop(reason){if(done)return;handle.stopping=true;if(reason)failure=reason;
        if(child?.pid){try{killImpl(-child.pid,'SIGINT')}catch(e){if(e.code!=='ESRCH')failure=fail('Could not signal child process group',502)}
          escalation??=setTimeout(()=>{try{killImpl(-child.pid,'SIGKILL')}catch{}},cancelGraceMs)}},closed:null};
      handle.closed=new Promise(r=>handle.resolveClosed=r);children.add(handle);if(job)job.child=handle;
      const finish=(code,signal)=>{if(done)return;done=true;clearTimeout(deadline);clearTimeout(escalation);
        if(escalation&&child?.pid){try{killImpl(-child.pid,'SIGKILL')}catch{}}
        children.delete(handle);if(job?.child===handle)job.child=null;handle.resolveClosed();
        failure?reject(failure):resolve({code,signal,stdout:output});};
      const log=(chunk,stdout)=>{
        if(done)return;const text=chunk.toString();
        if(job)job.tail=(job.tail+text).slice(-LIMIT);
        if(collect&&stdout){output=(output+text).slice(0,1024*1024+1);if(output.length>1024*1024)handle.stop(fail('Capability output exceeds limit',502))}
        if(stdout&&job){line+=text;const parts=line.split('\n');line=parts.pop().slice(-LIMIT);
          for(const part of parts){try{const p=JSON.parse(part);if(p.stage==='train'&&Number.isInteger(p.iteration)&&p.iteration>=0&&p.iteration<=job.iterations)job.progress={iteration:p.iteration,total:job.iterations,loss:p.loss,gaussians:p.gaussians}}catch{}}}
      };
      try {
        child=spawnImpl(binary,args,{cwd,env,shell:false,detached:true,stdio:['ignore','pipe','pipe']});
        child.stdout?.on('data',b=>log(b,true));child.stderr?.on('data',b=>log(b,false));
        for(const stream of [child.stdout,child.stderr])stream?.on('error',()=>handle.stop(fail('Child stream failed',502)));
        child.once('error',e=>{failure=fail(`Local child launch failed (${e.code||'error'})`,502);if(!child.pid)finish(null,null);else handle.stop(failure)});
        child.once('spawn',()=>{if(handle.stopping)handle.stop()});child.once('close',finish);
        deadline=setTimeout(()=>handle.stop(fail('Local child timed out',504)),timeout);
      }catch(e){failure=fail(`Local child launch failed (${e.code||'error'})`,502);finish(null,null)}
    });
  }
  async function capabilityContext(job) {
    live(job);if(platform!=='darwin')throw fail('Apple GPU training requires macOS',503);
    const binary=executable(binaryPath),signature=fileSignature(binary);
    const r=await execute(binary,['--capabilities'],{job,timeout:probeTimeoutMs,collect:true});live(job);
    if(r.code!==0||!sameFileSignature(signature,fileSignature(binary)))throw fail('Native capability probe failed or binary changed',503);
    let caps;try{caps=JSON.parse(r.stdout)}catch{throw fail('Native capabilities are not JSON',503)}
    if(caps.schemaVersion!==1||caps.backend!=='apple-vulkan-experimental'||caps.pinnedRevision!==PIN||!/^[a-f0-9]{64}$/.test(caps.buildIdentity||'')||caps.experimentalTraining!==true||caps.productionTraining!==false||caps.fullTrainingParity!==false||caps.cudaRuntimeRequired!==false||!Array.isArray(caps.strategies)||!caps.strategies.includes('fixed-count')||caps.strategies.some(s=>!strategies.includes(s))||!Array.isArray(caps.losses)||!caps.losses.includes('l1')||caps.losses.some(s=>!losses.includes(s)))throw fail('Native capabilities do not match the pinned experimental CLI',503);
    if(caps.strategies.includes('gradient-refine')&&(caps.refinementCheckpointFormat!=='apple-fp32-v2'||caps.checkpointFormat!=='apple-fp32-v1'||!Number.isInteger(caps.maxRefinementGaussians)||caps.maxRefinementGaussians<1||caps.maxRefinementGaussians>2000000))throw fail('Native refinement capability contract is incompatible',503);
    return {binary,signature,caps};
  }
  async function capabilities() {
    const budget={budgetMiB,bufferBudgetBytes:budgetMiB*1024*1024,maxGaussiansLimit};
    try {ensureRestored();const {caps}=await capabilityContext();return {...caps,...budget,maxGaussiansLimit:Math.min(maxGaussiansLimit,caps.maxRefinementGaussians??maxGaussiansLimit),available:true,reason:null}}
    catch(e){return {...budget,available:false,reason:e.message,experimentalTraining:false,productionTraining:false,fullTrainingParity:false}}
  }
  async function resolveTraining(runId) {
    const value=await validatedTraining(runId);live();
    const {root,report,splat}=value||{};
    if(!path.isAbsolute(root||'')||report?.status!=='success'||report.exitCode!==0||!path.isAbsolute(report.sourceDataset||'')||!splat||!report.artifacts?.some(a=>a.path===splat.path&&a.sha256===splat.sha256&&a.bytes===splat.bytes)||!String(splat.path).toLowerCase().endsWith('.ply'))throw fail('History did not approve this seed/dataset');
    const seed=owned(root,'artifacts/'+splat.path),verified=await proof(seed,{ply:true});
    if(verified.bytes!==splat.bytes||verified.sha256!==String(splat.sha256).toLowerCase()||verified.gaussians!==report.finalGaussians)throw fail('Approved seed proof changed');
    const dataset=fs.realpathSync(report.sourceDataset),model=['cameras.bin','images.bin'].map(n=>owned(dataset,'sparse/0/'+n));
    const images=fs.realpathSync(path.join(dataset,'images'));if(!inside(dataset,images)||!fs.statSync(images).isDirectory())throw fail('Dataset image directory escapes its approved root');
    return {seed,dataset,verified,key:sha(JSON.stringify([root,dataset,splat,model.map(fileSignature)]))};
  }
  async function depthCapabilities(runId) {
    if(!runID(runId))throw fail('Invalid history run id');
    try {const source=await resolveTraining(runId);return await depthInspector({dataset:source.dataset})}
    catch(error){return {available:false,reason:error.message}}
  }
  function view(job) {
    directory(job);const result=structuredClone(job.state);
    // Recheck published artifact identities at serving/poll time, not just exit.
    try{if(result.artifactVerified)assertDepthUnchanged(job.depthAuth);for(const a of Object.values(result.artifacts||{})){if(owned(job.dir,path.relative(job.dir,a.path))!==a.path||!sameFileSignature(job.signatures[a.path],fileSignature(a.path)))throw fail('Published Apple artifact changed')}}
    catch(e){job.state.status='failed';job.state.error=e.message;job.state.artifactVerified=false;job.state.qualitySummary=null;delete job.state.artifacts;persist(job);return structuredClone(job.state)}
    return result;
  }
  function get(id) {ensureRestored();const job=jobs.get(id);if(!job)throw fail('Unknown Apple training job',404);job.state.tail=job.tail;job.state.progress=job.progress;return view(job)}
  // Newest first; get() revalidates every published artifact before rediscovery.
  function list(runId) {
    ensureRestored();
    if(!runID(runId))throw fail('Invalid history run id');
    return [...jobs.values()].reverse().filter(job=>job.state.runId===runId).map(job=>get(job.state.id));
  }
  async function run(job) {
    try {
      const context=await capabilityContext(job),c=job.state.config;
      if(c.depthWeight>0&&context.caps.metricDepthLoss!=='expected-camera-z-l1-experimental')throw fail('This native build does not advertise metric depth supervision',503);
      if(!context.caps.strategies.includes(c.strategy)||!context.caps.losses.includes(c.loss))throw fail('Requested strategy/loss requires a native build that advertises support',503);
      if(c.strategy==='gradient-refine'&&c.maxGaussians>context.caps.maxRefinementGaussians)throw fail('Requested Gaussian cap exceeds native refinement support');
      if(context.caps.runtimeFileInventory!==undefined){
        if(context.caps.runtimeFileInventory!=='apple-runtime-files-v1')throw fail('Native runtime inventory version is unsupported',503);
        const inventory=await execute(context.binary,['--runtime-files-json'],{job,timeout:probeTimeoutMs,collect:true});live(job);
        if(inventory.code!==0||!sameFileSignature(fileSignature(context.binary),context.signature))throw fail('Native runtime inventory failed or executable changed',503);
        let descriptor;try{descriptor=JSON.parse(inventory.stdout)}catch{throw fail('Native runtime inventory is not JSON',503)}
        job.runtimeProof=await captureAppleTrainingRuntime({descriptor,binary:fs.realpathSync(context.binary),buildIdentity:context.caps.buildIdentity,runId:job.state.runId,signal:job.controller.signal});live(job);
        directory(job);const runtimeFile=path.join(job.dir,'runtime-provenance.json');
        const handle=await fs.promises.open(runtimeFile,'wx',0o600);
        try{await handle.writeFile(JSON.stringify(job.runtimeProof.record));await handle.sync();}finally{await handle.close();}
        job.state.runtimeProvenance={...(await proof(runtimeFile)),identity:job.runtimeProof.record.identity,runtimeAttested:false,resumeAuthorized:false};
        persist(job);
      }
      const source=await resolveTraining(job.state.runId);live(job);directory(job);
      if(source.verified.gaussians>(c.maxGaussians??maxGaussiansLimit))throw fail('Approved seed exceeds the requested Gaussian cap');
      job.sourceProof=await captureAppleTrainingSource({root:source.dataset,runId:job.state.runId,signal:job.controller.signal});live(job);
      const sourceFile=path.join(job.dir,'source-provenance.json');
      const sourceHandle=await fs.promises.open(sourceFile,'wx',0o600);
      try{await sourceHandle.writeFile(JSON.stringify(job.sourceProof.record));await sourceHandle.sync();}finally{await sourceHandle.close();}
      job.state.sourceProvenance={...(await proof(sourceFile)),identity:job.sourceProof.record.identity,runtimeAttested:false,resumeAuthorized:false};
      persist(job);
      const script=owned(path.dirname(prepareScriptPath),path.basename(prepareScriptPath)),python=executable(pythonPath);
      const seed=path.join(job.dir,'seed.ply');await fs.promises.copyFile(source.seed,seed,fs.constants.COPYFILE_EXCL);
      if((await proof(seed,{ply:true})).sha256!==source.verified.sha256)throw fail('Seed changed during copy');live(job);
      const seedSignature=fileSignature(seed);job.state.status='preparing';const prepared=path.join(job.dir,'prepared');
      const depthArgs=[];
      if(c.depthWeight>0){
        job.state.stage='Validating recorded metric depth';
        const exported=await depthExporter({dataset:source.dataset,outDir:path.join(job.dir,'sensor-depth'),signal:job.controller.signal,onProgress:p=>{job.state.stage=p.stage||'Preparing metric sensor depth';persist(job)}});live(job);
        job.depthAuth=authenticateDepthManifest(job.dir,exported?.manifest,source.dataset);
        job.state.depthSource=job.depthAuth.proof;depthArgs.push('--depth-manifest',job.depthAuth.proof.path);live(job);
      }
      const prep=await execute(python,[script,source.dataset,prepared,'--max-width',String(maxWidth),'--max-frames',String(maxFrames),...depthArgs],{job,cwd:job.dir,timeout:prepTimeoutMs});live(job);
      if(prep.code!==0)throw fail('Dataset preparation failed; see job tail',502);
      assertDepthUnchanged(job.depthAuth);
      directory(job);const dataset=jsonFile(job.dir,'prepared/dataset.json');
      if(dataset.value.kind!=='lichtfeld-apple-experimental-rgb'||dataset.value.schema_version!==1||fs.realpathSync(dataset.value.source)!==source.dataset)throw fail('Prepared dataset does not match approved source');
      if(job.depthAuth)authenticatePreparedDepth(job.depthAuth,dataset,maxFrames);
      if((await resolveTraining(job.state.runId)).key!==source.key||!sameFileSignature(fileSignature(context.binary),context.signature)||!sameFileSignature(fileSignature(seed),seedSignature))throw fail('Approved input or trainer changed during preparation');live(job);
      await job.sourceProof.revalidate({signal:job.controller.signal});live(job);
      await job.runtimeProof?.revalidate({signal:job.controller.signal});live(job);
      assertDepthUnchanged(job.depthAuth);
      const output=path.join(job.dir,'output');if(fs.existsSync(output))throw fail('Training output must be new');
      job.state.status='training';job.state.buildIdentity=context.caps.buildIdentity;
      // Older fixed-count binaries have --loss but no topology flags.
      const topology=context.caps.strategies.includes('gradient-refine')?['--strategy',c.strategy]:[];
      if(c.strategy==='gradient-refine')topology.push('--max-gaussians',String(c.maxGaussians),'--refine-every',String(c.refineEvery),'--grow-fraction',String(c.growFraction),'--gradient-threshold',String(c.gradientThreshold),'--prune-opacity',String(c.pruneOpacity));
      if(c.depthWeight>0)topology.push('--depth-weight',String(c.depthWeight));
      const r=await execute(context.binary,['--experimental','--dataset',dataset.file,'--seed-ply',seed,'--output',output,'--iterations',String(job.iterations),'--budget-mib',String(budgetMiB),'--loss',c.loss,...topology],{job,cwd:job.dir,timeout:trainTimeoutMs});
      directory(job);job.state.exitCode=r.code;
      // Even a clean native exit cannot validate a run whose original source
      // changed. Cancellation also verifies sources before publishing state.
      await job.sourceProof.revalidate();
      await job.runtimeProof?.revalidate();
      assertDepthUnchanged(job.depthAuth);
      if(r.code===130){
        const report=jsonFile(job.dir,'output/report.json');
        cancelledProgress(job,report.value);
        const checkpoint=await proof(owned(job.dir,'output/state.lfapple'),{checkpoint:true});
        job.state.status='cancelled';publish(job,{checkpoint});return;
      }
      live(job);if(r.code!==0)throw fail(`Native training exited ${r.code??r.signal}`,502);
      const report=jsonFile(job.dir,'output/report.json'),v=report.value;
      if(v.status!=='experimental-complete'||v.artifactVerified!==true||v.fullParity!==false||v.iteration!==job.iterations||v.buildIdentity!==context.caps.buildIdentity||v.datasetId!==sha(dataset.bytes))throw fail('Native completion report did not verify this experiment');
      const trainedPLY=await proof(owned(job.dir,'output/trained.ply'),{ply:true});
      const checkpoint=await proof(owned(job.dir,'output/state.lfapple'),{checkpoint:true});
      verifyCounts(job,v,source.verified.gaussians,trainedPLY.gaussians);
      if((await resolveTraining(job.state.runId)).key!==source.key)throw fail('Approved history changed during training');live(job);
      const reportProof=await proof(report.file);if(reportProof.sha256!==sha(report.bytes)||!sameFileSignature(fileSignature(seed),seedSignature)||!sameFileSignature(fileSignature(context.binary),context.signature))throw fail('Trainer/input/report changed during verification');
      assertDepthUnchanged(job.depthAuth);
      live(job);job.progress={...job.progress,iteration:v.iteration,total:job.iterations};job.state.status='experimental-complete';job.state.artifactVerified=true;publish(job,{report:reportProof,trainedPLY,checkpoint});job.state.qualitySummary=qualitySummary(v);
    }catch(e){conclude(job,e)}
    finally{settle(job)}
  }
  function conclude(job,e){job.state.status=job.leaseFailure?'failed':job.cancelRequested||disposed?'cancelled':'failed';job.state.error=(job.leaseFailure||e).message;job.state.artifactVerified=false;job.state.qualitySummary=null;delete job.state.artifacts}
  function settle(job){
    clearInterval(job.leaseWatch);job.state.finishedAt=new Date().toISOString();
    try{job.lease.assertHeld();persist(job)}catch(e){
      job.state.persistenceError=e.message;
      // A lost reservation can never publish completed output or a checkpoint.
      if(e.code==='APPLE_LEASE_LOST'){job.state.status='failed';job.state.error=e.message;job.state.artifactVerified=false;job.state.qualitySummary=null;delete job.state.artifacts}
    }
    try{job.lease.release()}catch(e){
      job.state.status='failed';job.state.error=e.message;job.state.leaseRecoveryRequired=true;
      job.state.artifactVerified=false;job.state.qualitySummary=null;delete job.state.artifacts;
    }
    if(active===job)active=null;
  }
  function watchLease(job){
    job.leaseWatch=setInterval(()=>{
      try{job.lease.assertHeld()}catch(e){job.leaseFailure=e;job.controller.abort(e);job.child?.stop(e)}
    },250);job.leaseWatch.unref();
  }
  function publish(job,artifacts) {
    job.lease?.assertHeld();
    for(const a of Object.values(artifacts)){
      const signature=proofSignatures.get(a);
      if(!signature||!sameFileSignature(signature,fileSignature(a.path)))throw fail('Artifact changed after verification');
    }
    job.state.artifacts={};job.signatures={};
    for(const [name,a] of Object.entries(artifacts)){job.signatures[a.path]=proofSignatures.get(a);job.state.artifacts[name]={...a,verified:true,url:`/api/lichtfeld/apple/jobs/${job.state.id}?artifact=${name}`}}
  }
  function start(runId,options) {
    live();ensureRestored();if(!runID(runId))throw fail('Invalid history run id');
    if(!options||typeof options!=='object'||Array.isArray(options)||options.experimental!==true||!Number.isInteger(options.iterations)||options.iterations<1||options.iterations>1000)throw fail('Use iterations 1..1000 and experimental:true');
    const {iterations,experimental,...requested}=options,config=trainingConfig(requested,maxGaussiansLimit);
    if(active)throw fail('One Apple training job may run at a time',409);
    const id='apple-'+randomUUID(),root=directory(),dir=path.join(root,id);
    const lease=acquireAppleTrainingLease({jobsRoot:root,id});let job;
    try{
      lease.assertHeld();fs.mkdirSync(dir,{mode:0o700});
      job={dir,lease,iterations,controller:new AbortController(),tail:'',progress:{iteration:0,total:iterations},state:{id,runId,status:'validating',experimental:true,productionTraining:false,fullTrainingParity:false,artifactVerified:false,qualitySummary:null,iterations,config,budgetMiB,createdAt:new Date().toISOString()}};
      persist(job);lease.assertHeld();
    }catch(e){try{lease.release()}catch{e.leaseRecoveryRequired=true}throw e}
    jobs.set(id,job);active=job;watchLease(job);
    job.done=run(job);return get(id);
  }
  // Resume admission: fresh capability/runtime/source observations plus one
  // CPU-only native inspection through the unchanged policy. describeResume is
  // the read-only DRY RUN (never stages, spawns, records a job or takes the
  // launch lease). resume() reuses the same assembly and then launches under
  // the new job's lease. Both refuse while any job or admission is active.
  let describing=false;
  function resumeRequest(id,request,label){
    live();ensureRestored();if(!jobID(id))throw fail('Invalid Apple training job id');
    const job=jobs.get(id);if(!job)throw fail('Unknown Apple training job',404);
    if(!request||typeof request!=='object'||Array.isArray(request)||!isDeepStrictEqual(Object.keys(request),['totalIterations'])||!Number.isInteger(request.totalIterations)||request.totalIterations<1||request.totalIterations>1000)throw fail(`Resume ${label} accepts only {totalIterations:1..1000}`);
    if(active||describing||job.child)throw fail('Apple training or another resume admission is active',409);
    return job;
  }
  async function admit(job,id,request){
    const state=get(id);
    if(!terminal(state.status))throw fail('Only terminal jobs can be described for resume',409);
    const root=directory(job),context=await capabilityContext();
    const real=fs.realpathSync(context.binary),binaryIdentity=proofSync(real);
    let runtime=null,runtimeCapture=null;
    if(context.caps.runtimeFileInventory==='apple-runtime-files-v1'){
      const inventory=await execute(context.binary,['--runtime-files-json'],{timeout:probeTimeoutMs,collect:true});live();
      if(inventory.code!==0||!sameFileSignature(fileSignature(context.binary),context.signature))throw fail('Native runtime inventory failed or executable changed',503);
      let descriptor;try{descriptor=JSON.parse(inventory.stdout)}catch{throw fail('Native runtime inventory is not JSON',503)}
      runtimeCapture=await captureAppleTrainingRuntime({descriptor,binary:real,buildIdentity:context.caps.buildIdentity,runId:state.runId});runtime=runtimeCapture.record;live();
    }
    const source=await resolveTraining(state.runId);live();
    const manifest=jsonFile(job.dir,'prepared/dataset.json');
    const scratch=path.join(root,'.resume-inspection');
    if(!fs.existsSync(scratch))fs.mkdirSync(scratch,{mode:0o700});
    if(fs.lstatSync(scratch).isSymbolicLink()||fs.realpathSync(scratch)!==scratch)throw fail('Resume inspection scratch root changed');
    // The fresh source observation is retained (with its revalidator) for a launch.
    let sourceCapture=null;
    const captureSource=async options=>{sourceCapture=await captureAppleTrainingSource(options);return sourceCapture};
    const admission=await admitAppleResume({jobsRoot:root,job:{id,dir:job.dir,state,progress:job.progress},budgetMiB:state.budgetMiB,binary:real,
      binaryIdentity:{bytes:binaryIdentity.bytes,sha256:binaryIdentity.sha256},manifestIdentity:{bytes:manifest.bytes.length,sha256:sha(manifest.bytes)},
      capabilities:context.caps,runtime,approvedSource:{root:source.dataset,seed:source.verified},captureSource,
      scratchRoot:scratch,spawnImpl,killGroup:(pid,signal)=>killImpl(-pid,signal)},{parentId:id,totalIterations:request.totalIterations});
    return {...admission,root,context,binary:real,parentState:state,source,sourceCapture,runtimeCapture};
  }
  async function describeResume(id,request){
    const job=resumeRequest(id,request,'description');
    describing=true;
    try{return (await admit(job,id,request)).description}
    finally{describing=false}
  }
  /** Launch a continuation of a terminal job as a NEW job. Sequence: admission
   * (plan retained in process) → launch lease for the new id (purpose
   * 'resume') → exclusive copy staging by createAppleResumeStager (it creates
   * the new 0700 directory) → validateAppleResumeStaging under the held lease
   * → provenance records + job.json persisted → spawn exactly plan.invocation
   * with run()'s child handling. Any failure before spawn cleans only the new
   * staging area (the stager removes what it created) and releases the lease. */
  async function resume(id,request){
    const parent=resumeRequest(id,request,'launch');
    describing=true;let lease,job;
    try{
      const a=await admit(parent,id,request),d=a.description;
      if(!d.eligible)throw Object.assign(fail(`Resume refused (${d.code}): ${d.reason}`,422),{code:d.code,admission:d});
      const plan=a.plan;
      if(plan.recipe.depth_weight>0)throw Object.assign(fail('Resume refused (UNSUPPORTED_RECIPE): metric-depth continuations are not launched yet; the staged copy set has no sensor-depth frames, so a resumed depth job could not be restored honestly',422),{code:'UNSUPPORTED_RECIPE'});
      if(active)throw fail('One Apple training job may run at a time',409);
      const cfg=a.parentState.config;if(!cfg||typeof cfg!=='object')throw fail('Parent job has no stored training configuration');
      lease=acquireAppleTrainingLease({jobsRoot:a.root,id:plan.id,purpose:'resume'});lease.assertHeld();
      job={dir:plan.directory,lease,iterations:plan.totalIterations,controller:new AbortController(),tail:'',progress:{iteration:plan.completedIterations,total:plan.totalIterations},
        plan,checkpointState:a.checkpointState,context:a.context,sourceProof:a.sourceCapture,runtimeProof:a.runtimeCapture,sourceRoot:a.source.dataset,
        state:{id:plan.id,runId:plan.runId,status:'validating',experimental:true,productionTraining:false,fullTrainingParity:false,artifactVerified:false,qualitySummary:null,iterations:plan.totalIterations,
          config:structuredClone(cfg),budgetMiB:a.parentState.budgetMiB,createdAt:new Date().toISOString(),parentId:id,resumedFromIteration:plan.completedIterations}};
      active=job;
      const scopes=appleResumeScopes(plan,{jobDir:parent.dir,sourceRoot:a.source.dataset,buildRoot:path.dirname(a.binary),runtimeRoot:a.runtimeRoot});
      const stager=await createAppleResumeStager({plan,jobsRoot:a.root,originalScopes:scopes,assertLaunchLease:({plan:p,jobsRoot:r})=>r===lease.jobsRoot&&lease.isHeldFor(p.id)});
      const launch=await stager.stage({signal:job.controller.signal});
      lease.assertHeld();directory(job);
      if(!sameFileSignature(fileSignature(a.context.binary),a.context.signature))throw fail('Trainer changed after admission',503);
      // Provenance for the new job: the fresh observations admission proved
      // identical to the parent's originals, so the resumed job is itself
      // describable/resumable. Written after staging validated the exact tree.
      for(const [name,capture,key] of [['source-provenance.json',job.sourceProof,'sourceProvenance'],['runtime-provenance.json',job.runtimeProof,'runtimeProvenance']]){
        if(!capture)continue;const file=path.join(job.dir,name);
        const handle=await fs.promises.open(file,'wx',0o600);
        try{await handle.writeFile(JSON.stringify(capture.record));await handle.sync()}finally{await handle.close()}
        job.state[key]={...(await proof(file)),identity:capture.record.identity,runtimeAttested:false,resumeAuthorized:false};
      }
      job.state.resume=appleResumeRecord(plan,{inspectionRequestSha256:a.inspectionRequestSha256,stagedFiles:launch.stagedFiles});
      job.launch=launch;lease.assertHeld();persist(job);jobs.set(plan.id,job);watchLease(job);
      job.done=runResumed(job);
      return get(plan.id);
    }catch(e){
      if(job&&active===job)active=null;
      if(lease){try{lease.release()}catch{e.leaseRecoveryRequired=true}}
      throw e;
    }finally{describing=false}
  }
  async function runResumed(job){
    const {plan,launch,checkpointState}=job,{invocation}=launch;
    try{
      live(job);directory(job);
      const output=path.join(job.dir,'output');if(fs.existsSync(output))throw fail('Training output must be new');
      job.state.status='training';job.state.buildIdentity=plan.identities.buildIdentity;persist(job);
      const r=await execute(invocation.file,[...invocation.args],{job,cwd:invocation.cwd,timeout:trainTimeoutMs});
      directory(job);job.state.exitCode=r.code;
      await job.sourceProof.revalidate();
      await job.runtimeProof?.revalidate();
      // Staged inputs (checkpoint, manifest, payloads, provenance copies) must
      // still be the exact validated bytes after the child exits.
      const stagedIO=await createAppleResumeIO({root:job.dir,files:Object.fromEntries(launch.stagedFiles.map((p,i)=>[`staged-${i}`,{relative:path.relative(job.dir,p.path),maxBytes:p.bytes,expected:{bytes:p.bytes,sha256:p.sha256}}]))});
      for(const [i,p] of launch.stagedFiles.entries())await stagedIO.revalidate(`staged-${i}`,p);
      if(r.code===130){
        const report=jsonFile(job.dir,'output/report.json');
        cancelledProgress(job,report.value);
        if(report.value.iteration<plan.completedIterations)throw fail('Resumed cancellation checkpoint precedes the parent checkpoint');
        const checkpoint=await proof(owned(job.dir,'output/state.lfapple'),{checkpoint:true});
        job.state.completedIterations=report.value.iteration;job.state.status='cancelled';publish(job,{checkpoint});return;
      }
      live(job);if(r.code!==0)throw fail(`Native training exited ${r.code??r.signal}`,502);
      const report=jsonFile(job.dir,'output/report.json'),v=report.value,dataset=jsonFile(job.dir,'prepared/dataset.json');
      if(v.datasetId!==sha(dataset.bytes))throw fail('Native completion report did not train on the staged dataset');
      const trainedPLY=await proof(owned(job.dir,'output/trained.ply'),{ply:true});
      const checkpoint=await proof(owned(job.dir,'output/state.lfapple'),{checkpoint:true});
      verifyResumedReport(plan,v,checkpointState,trainedPLY.gaussians);
      verifyCounts(job,v,checkpointState.initialGaussians,trainedPLY.gaussians);
      const current=await resolveTraining(job.state.runId);
      if(current.dataset!==job.sourceRoot||current.verified.sha256!==plan.identities.seedSha256)throw fail('Approved history changed during training');live(job);
      const reportProof=await proof(report.file);if(reportProof.sha256!==sha(report.bytes)||!sameFileSignature(fileSignature(invocation.file),job.context.signature))throw fail('Trainer/report changed during verification');
      live(job);job.progress={...job.progress,iteration:v.iteration,total:job.iterations};job.state.completedIterations=v.iteration;job.state.status='experimental-complete';job.state.artifactVerified=true;publish(job,{report:reportProof,trainedPLY,checkpoint});job.state.qualitySummary=qualitySummary(v);
    }catch(e){conclude(job,e)}
    finally{settle(job)}
  }
  function cancel(id) {ensureRestored();const job=jobs.get(id);if(!job)throw fail('Unknown Apple training job',404);if(!terminal(job.state.status)){job.cancelRequested=true;job.state.status='cancelling';job.controller?.abort(Error('Apple training cancelled'));job.child?.stop()}return get(id)}
  async function persistAll() {for(const job of jobs.values()){get(job.state.id);persist(job)}}
  function dispose() {if(disposePromise)return disposePromise;disposed=true;const pending=active?.done;if(active)cancel(active.state.id);for(const h of children)h.stop();disposePromise=Promise.all([pending,...[...children].map(h=>h.closed)]).then(()=>{});return disposePromise}
  // Restoration can rewrite interrupted records. It must never mark another
  // cooperating Studio process's live training as cancelled.
  function ensureRestored(){
    if(!restorationPending)return;
    if(!fs.existsSync(path.join(work,'apple-training'))){restorationPending=false;return;}
    const lease=acquireAppleTrainingLease({jobsRoot:directory(),id:'apple-'+randomUUID(),purpose:'restore'});
    try{restore();lease.assertHeld()}finally{lease.release()}
    restorationPending=false;
  }
  // A live or stale reservation disables Apple admission/history only. Keep
  // Studio's recording, graph and viewers usable; retry restoration when the
  // cooperating owner has released its reservation, never steal it on startup.
  try{ensureRestored()}catch(e){if(e.code!=='APPLE_LEASE_BUSY')throw e}
  return {capabilities,depthCapabilities,start,get,list,cancel,describeResume,resume,persistAll,dispose};
}
