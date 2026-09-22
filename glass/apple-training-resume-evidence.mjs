#!/usr/bin/env node
/** Bounded REAL same-build stop/resume evidence for Studio Apple resume.
 *
 * Runs the real job service (createAppleTraining) against the real native
 * trainer, the real prepare_dataset.py and a tiny real COLMAP dataset copied
 * into a private evidence directory, in an EMPTY private workspace:
 *   A: fixed-count job of N iterations, cancelled at ~K  (native exit 130, checkpoint at k)
 *   describeResume(A, N)  → read-only admission (CPU inspection of A's checkpoint)
 *   B: resume(A, N)       → new linked job continuing from A's checkpoint to N
 *   C: uninterrupted N-iteration job of the same configuration (control)
 *   describeResume(B, N+2)→ the resumed job is itself describable
 * Then compares B and C reports and checkpoints numerically. They are NOT
 * expected to be bitwise identical (raster backward accumulation is unordered
 * at ~1e-9 relative); differences are reported, never asserted away.
 *
 * Every run is tiny (frames/width/iterations bounded, --budget-mib 256) so the
 * shared local GPU is held for seconds. Refuses to start while another
 * lichtfeld_mac_train process is running. Never touches the live app.
 *
 * Usage (from glass/):
 *   node apple-training-resume-evidence.mjs --dataset <colmap root with images/ and sparse/0>
 *        [--iterations 6] [--cancel-at 2] [--cancel-after-ms 50] [--frames 8] [--width 256] [--seed-points 400]
 *        [--out workspace/resume-evidence/<stamp>]
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {createAppleTraining} from './apple-training.mjs';

const args=Object.fromEntries(process.argv.slice(2).map((a,i,all)=>a.startsWith('--')?[a.slice(2),all[i+1]]:null).filter(Boolean));
const need=(ok,message)=>{if(!ok){console.error('refused:',message);process.exit(2)}};
const iterations=Number(args.iterations??6),cancelAt=Number(args['cancel-at']??2),cancelAfterMs=Number(args['cancel-after-ms']??50),frames=Number(args.frames??8),width=Number(args.width??256),seedPoints=Number(args['seed-points']??400);
need(Number.isInteger(iterations)&&iterations>=2&&iterations<=8,'--iterations must be 2..8 (bounded GPU use)');
need(Number.isInteger(cancelAt)&&cancelAt>=1&&cancelAt<iterations&&Number.isFinite(cancelAfterMs)&&cancelAfterMs>=0,'--cancel-at must be 1..iterations-1; --cancel-after-ms >= 0');
need(Number.isInteger(frames)&&frames>=2&&frames<=16&&Number.isInteger(width)&&width>=64&&width<=512,'--frames 2..16, --width 64..512');
need(typeof args.dataset==='string'&&fs.existsSync(path.join(args.dataset,'sparse/0/cameras.bin'))&&fs.existsSync(path.join(args.dataset,'sparse/0/images.bin'))&&fs.existsSync(path.join(args.dataset,'images')),'--dataset must be a COLMAP root with images/ and sparse/0/{cameras,images}.bin');
// Only an actual trainer BINARY process counts as GPU-busy (argv[0] is the
// executable); shells that merely mention the name (e.g. a coordinator poller
// waiting for an idle GPU) do not.
const trainerProcesses=()=>{try{return execFileSync('ps',['-axo','pid=,command='],{encoding:'utf8'}).split('\n').map(l=>l.trim()).filter(l=>/^\d+\s+\S*lichtfeld_mac_train(\s|$)/.test(l)).map(l=>Number(l.split(/\s+/)[0])).filter(p=>p!==process.pid)}catch{return []}};
need(trainerProcesses().length===0,`another native trainer process is running (pids ${trainerProcesses().join(',')}); the local GPU is shared`);
const gpuIdle=async label=>{for(let i=0;i<60;i++){const pids=trainerProcesses();if(!pids.length)return;if(i===0)say(`${label}: waiting for the shared GPU (trainer pids ${pids.join(',')})`);await new Promise(r=>setTimeout(r,2000))}throw Error(`${label}: shared GPU stayed busy for 120 s`)};

const glass=path.dirname(fileURLToPath(import.meta.url));
const stamp=new Date().toISOString().replace(/[:.]/g,'-');
const out=path.resolve(args.out??path.join(glass,'workspace/resume-evidence',stamp));
need(!fs.existsSync(out),'--out must not exist');
fs.mkdirSync(out,{recursive:true,mode:0o700});
const sha=file=>{const h=createHash('sha256'),fd=fs.openSync(file,'r'),b=Buffer.alloc(1<<20);try{let n;while((n=fs.readSync(fd,b,0,b.length,null)))h.update(b.subarray(0,n))}finally{fs.closeSync(fd)}return h.digest('hex')};
const log=[];const say=(...m)=>{const line=`${new Date().toISOString()} ${m.join(' ')}`;log.push(line);console.log(line)};

// 1. Private copies of the tiny dataset (read-only source; never modified).
const dataset=path.join(out,'dataset');fs.mkdirSync(path.join(dataset,'sparse/0'),{recursive:true});fs.mkdirSync(path.join(dataset,'images'));
for(const n of ['cameras.bin','images.bin','points3D.bin']){const src=path.join(args.dataset,'sparse/0',n);if(fs.existsSync(src))fs.copyFileSync(src,path.join(dataset,'sparse/0',n),fs.constants.COPYFILE_EXCL)}
const imageNames=fs.readdirSync(path.join(args.dataset,'images')).filter(n=>/\.(jpe?g|png)$/i.test(n)).sort();
for(const n of imageNames)fs.copyFileSync(path.join(args.dataset,'images',n),path.join(dataset,'images',n),fs.constants.COPYFILE_EXCL);
// Optional evaluation-split metadata travels with the dataset (the policy binds its hash when the preparer records it).
if(fs.existsSync(path.join(args.dataset,'meta'))){fs.mkdirSync(path.join(dataset,'meta'));for(const n of fs.readdirSync(path.join(args.dataset,'meta')))if(fs.statSync(path.join(args.dataset,'meta',n)).isFile())fs.copyFileSync(path.join(args.dataset,'meta',n),path.join(dataset,'meta',n),fs.constants.COPYFILE_EXCL)}
say(`dataset copied: ${imageNames.length} images from ${args.dataset}`);

// 2. A real seed PLY from the dataset's own COLMAP points (SH degree 0), capped.
function readPoints3D(file){
  const raw=fs.readFileSync(file);let o=0;const count=Number(raw.readBigUInt64LE(o));o+=8;const points=[];
  for(let i=0;i<count;i++){o+=8;const x=raw.readDoubleLE(o),y=raw.readDoubleLE(o+8),z=raw.readDoubleLE(o+16);o+=24;const r=raw[o],g=raw[o+1],b=raw[o+2];o+=3;o+=8;const track=Number(raw.readBigUInt64LE(o));o+=8;o+=track*8;points.push([x,y,z,r,g,b])}
  return points;
}
const names=['x','y','z','f_dc_0','f_dc_1','f_dc_2','opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3'];
function seedPLY(points){
  const header=Buffer.from(`ply\nformat binary_little_endian 1.0\ncomment resume-evidence seed from COLMAP points3D (SH degree 0)\nelement vertex ${points.length}\n`+names.map(n=>`property float ${n}\n`).join('')+'end_header\n');
  const body=Buffer.alloc(points.length*names.length*4);const C0=0.28209479177387814;
  points.forEach(([x,y,z,r,g,b],i)=>{const v=[x,y,z,(r/255-0.5)/C0,(g/255-0.5)/C0,(b/255-0.5)/C0,Math.log(0.1/0.9),Math.log(0.02),Math.log(0.02),Math.log(0.02),1,0,0,0];v.forEach((f,j)=>body.writeFloatLE(f,(i*names.length+j)*4))});
  return Buffer.concat([header,body]);
}
const p3=path.join(dataset,'sparse/0/points3D.bin');
const points=(fs.existsSync(p3)?readPoints3D(p3):[]).filter(p=>p.slice(0,3).every(Number.isFinite)).slice(0,seedPoints);
need(points.length>=1,'dataset has no usable points3D for a seed');
const run=path.join(out,'run');fs.mkdirSync(path.join(run,'artifacts'),{recursive:true});
const seedFile=path.join(run,'artifacts/seed.ply'),seedBytes=seedPLY(points);fs.writeFileSync(seedFile,seedBytes);
const splat={path:'seed.ply',bytes:seedBytes.length,sha256:sha(seedFile)};
say(`seed: ${points.length} Gaussians from points3D`);

// 3. The real job service in an empty private workspace with the real binary,
//    the real preparer and python (service defaults), a 256 MiB budget.
const work=path.join(out,'work');fs.mkdirSync(work,{mode:0o700});
const validatedTraining=async id=>{if(id!=='resume-evidence')throw Error('unknown run');return {root:run,report:{status:'success',exitCode:0,sourceDataset:dataset,finalGaussians:points.length,artifacts:[splat]},splat}};
const service=createAppleTraining({workRoot:work,validatedTraining,budgetMiB:256,maxWidth:width,maxFrames:frames});
const capabilities=await service.capabilities();need(capabilities.available===true,`native trainer unavailable: ${capabilities.reason}`);
say(`binary ${capabilities.buildIdentity} checkpointInspection=${capabilities.checkpointInspection} cudaCheckpointTransfer=${capabilities.cudaCheckpointTransfer}`);
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
const terminal=s=>['failed','cancelled','experimental-complete'].includes(s);
// Native progress lines reach the service through a pipe the trainer does not
// flush per iteration, so on a tiny run the reported iteration can jump from 1
// to N in one chunk. Cancellation therefore fires on whichever comes first:
// the reported iteration reaching cancelAt, or cancelAfterMs elapsing after the
// first reported iteration. The checkpoint iteration actually reached (k) is
// read back from the native cancellation report, never assumed.
async function follow(id,{cancelAtIteration,cancelAfterMs}={}){
  const t0=performance.now();let cancelled=null,last='',firstProgress=null;
  for(;;){const j=service.get(id);const line=`${j.status} ${j.progress?.iteration??0}/${j.iterations}`;if(line!==last){say(`  [${id.slice(0,14)}] ${line}`);last=line}
    const it=j.progress?.iteration??0;if(j.status==='training'&&it>=1&&firstProgress===null)firstProgress=performance.now();
    if(cancelAtIteration!==undefined&&cancelled===null&&j.status==='training'&&(it>=cancelAtIteration||firstProgress!==null&&performance.now()-firstProgress>=cancelAfterMs)){service.cancel(id);cancelled={reportedIteration:it,trigger:it>=cancelAtIteration?'iteration':'elapsed',msAfterFirstProgress:firstProgress===null?null:performance.now()-firstProgress,ms:performance.now()-t0};say(`  cancel requested at reported iteration ${it} (${cancelled.trigger})`)}
    if(terminal(j.status))return {job:j,ms:performance.now()-t0,cancelled};
    await sleep(1)}
}
const snapshot=(label,job)=>{const dir=path.join(work,'apple-training',job.id);const record=JSON.parse(fs.readFileSync(path.join(dir,'job.json')));const files={};for(const rel of ['output/report.json','output/state.lfapple','output/trained.ply','resume-input/state.lfapple','prepared/dataset.json','seed.ply'])if(fs.existsSync(path.join(dir,rel)))files[rel]={bytes:fs.statSync(path.join(dir,rel)).size,sha256:sha(path.join(dir,rel))};
  const report=fs.existsSync(path.join(dir,'output/report.json'))?JSON.parse(fs.readFileSync(path.join(dir,'output/report.json'))):null;
  return {label,id:job.id,dir,status:job.status,exitCode:job.exitCode,error:job.error??null,iterations:job.iterations,progress:job.progress,parentId:job.parentId??null,resumedFromIteration:job.resumedFromIteration??null,completedIterations:job.completedIterations??null,artifacts:job.artifacts??null,resume:job.resume??null,buildIdentity:job.buildIdentity??null,qualitySummary:job.qualitySummary??null,files,report,record:record.job,tail:job.tail}};
const readMetadata=file=>{const raw=fs.readFileSync(file);const meta=Number(raw.readBigUInt64LE(16));return {metadata:JSON.parse(raw.subarray(32,32+meta)),payloadOffset:32+meta,raw}};
function compareCheckpoints(a,b){
  const A=readMetadata(a),B=readMetadata(b);const rows=[];let equalArrays=0;
  for(const [i,arr] of A.metadata.arrays.entries()){const other=B.metadata.arrays[i];if(!other||other.name!==arr.name||other.count!==arr.count){rows.push({name:arr.name,comparable:false});continue}
    const offA=A.payloadOffset+A.metadata.arrays.slice(0,i).reduce((n,x)=>n+x.count*4,0),offB=B.payloadOffset+B.metadata.arrays.slice(0,i).reduce((n,x)=>n+x.count*4,0);
    let maxAbs=0,sumAbs=0,same=0,maxAt=-1;for(let k=0;k<arr.count;k++){const x=A.raw.readFloatLE(offA+k*4),y=B.raw.readFloatLE(offB+k*4);const d=Math.abs(x-y);if(d===0)same++;if(d>maxAbs){maxAbs=d;maxAt=k}sumAbs+=d}
    if(same===arr.count)equalArrays++;rows.push({name:arr.name,count:arr.count,identicalValues:same,maxAbsDiff:maxAbs,meanAbsDiff:sumAbs/arr.count,maxAt})}
  return {iterationA:A.metadata.iteration,iterationB:B.metadata.iteration,sceneCountA:A.metadata.scene.count,sceneCountB:B.metadata.scene.count,rngIdenticalText:A.metadata.random_state.mt19937_64===B.metadata.random_state.mt19937_64,arrays:rows,identicalArrays:equalArrays,totalArrays:rows.length};
}
const compareReports=(b,c)=>{const per=key=>(b.report?.[key]??[]).map((row,i)=>{const o=(c.report?.[key]??[])[i];return o&&o.frame===row.frame?{frame:row.frame,psnrDbB:row.psnr_db,psnrDbC:o.psnr_db,psnrDbDiff:row.psnr_db-o.psnr_db,ssimB:row.ssim,ssimC:o.ssim,ssimDiff:row.ssim-o.ssim}:{frame:row.frame,comparable:false}});
  return {gaussians:{B:b.report?.gaussians,C:c.report?.gaussians},iteration:{B:b.report?.iteration,C:c.report?.iteration},initialGaussians:{B:b.report?.initialGaussians,C:c.report?.initialGaussians},seconds:{B:b.report?.seconds,C:c.report?.seconds},peakBufferBytes:{B:b.report?.peakBufferBytes,C:c.report?.peakBufferBytes},
    heldoutAfter:per('heldoutAfter'),heldoutBeforeNote:'B heldoutBefore is evaluated at the resumed checkpoint state (iteration k); C heldoutBefore at the seed. Only heldoutAfter is comparable.',
    trainedPLYIdentical:b.files['output/trained.ply']?.sha256===c.files['output/trained.ply']?.sha256,checkpointIdentical:b.files['output/state.lfapple']?.sha256===c.files['output/state.lfapple']?.sha256}};

const evidence={schema:'apple-resume-launch-evidence-v1',stamp,host:{platform:process.platform,release:os.release(),arch:process.arch,node:process.version,cpu:os.cpus()[0]?.model},
  binary:{path:path.join(os.homedir(),'work/lichtfeld-local-build/training/lichtfeld_mac_train'),sha256:sha(path.join(os.homedir(),'work/lichtfeld-local-build/training/lichtfeld_mac_train')),buildIdentity:capabilities.buildIdentity,checkpointInspection:capabilities.checkpointInspection,cudaCheckpointTransfer:capabilities.cudaCheckpointTransfer,productionTraining:capabilities.productionTraining,fullTrainingParity:capabilities.fullTrainingParity},
  preparer:{path:path.join(os.homedir(),'dev/arachnid-lichtfeld/tools/mac_training/prepare_dataset.py'),sha256:sha(path.join(os.homedir(),'dev/arachnid-lichtfeld/tools/mac_training/prepare_dataset.py'))},
  dataset:{source:args.dataset,copiedTo:dataset,images:imageNames.length,framesUsed:frames,maxWidth:width,seedGaussians:points.length,seedSha256:splat.sha256},
  parameters:{iterations,cancelAt,cancelAfterMs,budgetMiB:256,strategy:'fixed-count',loss:'l1'},jobs:{},admissions:{},timings:{},comparison:null,notes:[]};
try{
  // A: start, cancel near cancelAt.
  say(`A: start ${iterations} iterations, cancel at >= ${cancelAt}`);await gpuIdle('A');
  const a0=service.start('resume-evidence',{iterations,experimental:true});
  const A=await follow(a0.id,{cancelAtIteration:cancelAt,cancelAfterMs});evidence.timings.A=A;
  evidence.jobs.A=snapshot('A: cancelled parent',A.job);
  need(A.job.status==='cancelled'&&A.job.exitCode===130&&A.job.artifacts?.checkpoint?.verified===true,`A did not end as a cancelled job with a checkpoint: ${A.job.status} ${A.job.error??''}`);
  say(`A: cancelled at iteration ${A.job.progress.iteration}, checkpoint ${A.job.artifacts.checkpoint.sha256.slice(0,16)}… (${A.job.artifacts.checkpoint.bytes} bytes)`);
  // Admission dry run.
  const t1=performance.now();const admissionA=await service.describeResume(A.job.id,{totalIterations:iterations});evidence.timings.describeA_ms=performance.now()-t1;evidence.admissions.A=admissionA;
  say(`describeResume(A): eligible=${admissionA.eligible} code=${admissionA.code} ${admissionA.reason??''} completed=${admissionA.completedIterations} remaining=${admissionA.remainingIterations} (${evidence.timings.describeA_ms.toFixed(0)} ms)`);
  need(admissionA.eligible===true,`admission refused: ${admissionA.code} ${admissionA.reason}`);
  // B: resume.
  await gpuIdle('B');const t2=performance.now();const b0=await service.resume(A.job.id,{totalIterations:iterations});evidence.timings.resumeCall_ms=performance.now()-t2;
  say(`B: resumed job ${b0.id} from iteration ${b0.resumedFromIteration} (launch call ${evidence.timings.resumeCall_ms.toFixed(0)} ms incl. admission+staging)`);
  const B=await follow(b0.id);evidence.timings.B=B;evidence.jobs.B=snapshot('B: resumed from A',B.job);
  say(`B: ${B.job.status} exit ${B.job.exitCode} ${B.job.error??''}`);
  // C: uninterrupted control.
  say(`C: uninterrupted ${iterations} iterations`);await gpuIdle('C');
  const c0=service.start('resume-evidence',{iterations,experimental:true});const C=await follow(c0.id);evidence.timings.C=C;evidence.jobs.C=snapshot('C: uninterrupted control',C.job);
  say(`C: ${C.job.status} exit ${C.job.exitCode} ${C.job.error??''}`);
  // B is itself describable.
  if(B.job.status==='experimental-complete'){const t3=performance.now();evidence.admissions.B=await service.describeResume(B.job.id,{totalIterations:Math.min(1000,iterations+2)});evidence.timings.describeB_ms=performance.now()-t3;say(`describeResume(B): eligible=${evidence.admissions.B.eligible} code=${evidence.admissions.B.code} ${evidence.admissions.B.reason??''}`)}
  if(B.job.status==='experimental-complete'&&C.job.status==='experimental-complete'){
    evidence.comparison={reports:compareReports(evidence.jobs.B,evidence.jobs.C),checkpoints:compareCheckpoints(path.join(evidence.jobs.B.dir,'output/state.lfapple'),path.join(evidence.jobs.C.dir,'output/state.lfapple')),
      resumeInputIsParentCheckpoint:evidence.jobs.B.files['resume-input/state.lfapple']?.sha256===evidence.jobs.A.files['output/state.lfapple']?.sha256};
    const cp=evidence.comparison.checkpoints;say(`compare B vs C: trained.ply identical=${evidence.comparison.reports.trainedPLYIdentical} checkpoint identical=${evidence.comparison.reports.checkpointIdentical} identical arrays ${cp.identicalArrays}/${cp.totalArrays} max|Δ| ${Math.max(...cp.arrays.map(r=>r.maxAbsDiff??0))}`);
  }
}catch(e){evidence.notes.push(`FAILED: ${e.message}`);say('FAILED',e.stack||e.message)}
finally{await service.dispose()}
evidence.log=log;
for(const k of ['A','B','C'])if(evidence.timings[k])evidence.timings[k]={wallMs:evidence.timings[k].ms,cancelled:evidence.timings[k].cancelled??null};
const summary=path.join(out,'summary.json');fs.writeFileSync(summary,JSON.stringify(evidence,null,1));
say(`evidence written: ${summary}`);
process.exit(evidence.notes.some(n=>n.startsWith('FAILED'))?1:0);
