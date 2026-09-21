import fs from 'node:fs';
import path from 'node:path';
import {createArtifactVerifier} from './server-history.mjs';
import {readValidatedPng} from './depth-pipeline.mjs';

export function inside(root,relative){
  if(typeof relative!=='string'||!relative||relative.includes('\\')||path.isAbsolute(relative)||relative.split('/').some(x=>x==='..'||x==='.'||!x))throw Error('Invalid artifact-relative path');
  const realRoot=fs.realpathSync(root),full=path.resolve(root,relative);
  if(!full.startsWith(path.resolve(root)+path.sep)||!fs.realpathSync(full).startsWith(realRoot+path.sep)||!fs.statSync(full).isFile())throw Error('Artifact escapes its owned directory');
  return full;
}

export function readLegacyCheckpoint(file){
  const fd=fs.openSync(file,'r');
  try{
    const h=Buffer.alloc(40);if(fs.readSync(fd,h,0,40,0)!==40||h.readUInt32LE(0)!==0x4c464b50||h.readUInt32LE(4)!==1)throw Error('Unsupported LichtFeld checkpoint header');
    const offset=Number(h.readBigUInt64LE(24)),size=Number(h.readBigUInt64LE(32));
    if(!Number.isSafeInteger(offset)||!Number.isSafeInteger(size)||offset<40||size<2||size>1024*1024||offset+size!==fs.fstatSync(fd).size)throw Error('Invalid checkpoint parameters range');
    const bytes=Buffer.alloc(size);if(fs.readSync(fd,bytes,0,size,offset)!==size)throw Error('Truncated checkpoint parameters');
    return {iteration:h.readInt32LE(8),gaussians:h.readUInt32LE(12),params:JSON.parse(bytes.toString())};
  }finally{fs.closeSync(fd)}
}

export function finalEvaluation(csv,iteration){
  const [header,...lines]=csv.trim().split(/\r?\n/);
  if(header!=='iteration,psnr,ssim,time_per_image,num_gaussians')throw Error('Unsupported evaluation CSV schema');
  const rows=lines.map(line=>line.split(',').map(Number)).filter(row=>row[0]===iteration);
  if(rows.length!==1||rows[0].length!==5||!rows[0].every(Number.isFinite))throw Error('Exactly one finite final-iteration evaluation is required');
  const [step,psnr,ssim,secondsPerImage,gaussians]=rows[0];
  if(ssim < -1||ssim>1||secondsPerImage<0||!Number.isSafeInteger(gaussians)||gaussians<=0)throw Error('Invalid final evaluation values');
  return {iteration:step,psnr,ssim,secondsPerImage,gaussians};
}

// This gate establishes completed execution and artifact identity. It deliberately
// does not turn image metrics or Gaussian count into a geometry-quality verdict.
export function validateWorkerOutput({root,expected,report,verify=createArtifactVerifier()}){
  report ||= JSON.parse(fs.readFileSync(inside(root,'report.json'),'utf8'));
  if(report.status!=='success'||report.exitCode!==0||report.requestSha256!==expected.requestHash)throw Error('Worker result does not prove successful execution of this request');
  if(report.profileId!==expected.profileId||(report.binarySha256||report.executableSha256)!==expected.binarySha256)throw Error('Worker binary/profile differs from the immutable request');
  if(report.requestedIterations!==expected.iterations||report.depthLossEnabled!==false)throw Error('Worker ran different training options');
  if(report.sourceDataset!==expected.datasetDir||report.remoteCleanup?.confirmed!==true)throw Error('Worker input identity or remote process cleanup is unconfirmed');
  if(!Number.isSafeInteger(report.finalGaussians)||report.finalGaussians<1||report.finalGaussians>expected.maxGaussians)throw Error('Invalid final Gaussian count');
  if(!Number.isFinite(report.trainingSeconds)||report.trainingSeconds<0)throw Error('Training duration was not measured');
  const artifacts=report.artifacts;
  if(!Array.isArray(artifacts)||!artifacts.length||new Set(artifacts.map(a=>a.path)).size!==artifacts.length)throw Error('Artifact inventory is empty or ambiguous');
  const byName=new Map(artifacts.map(a=>[a.path,a]));
  const required=['train/scene.ply','train/checkpoints/checkpoint.resume','train/metrics.csv','train.log','exitcode.txt'];
  for(const name of required)if(!byName.has(name))throw Error('Missing required output: '+name);
  for(const a of artifacts){
    const proof=verify(inside(root,'artifacts/'+a.path),a);
    if(a.path.endsWith('.ply')&&proof.gaussians!==report.finalGaussians)throw Error('PLY body count differs from trainer count');
  }
  const exit=fs.readFileSync(inside(root,'artifacts/exitcode.txt'),'utf8').replace(/^\uFEFF/,'').trim();
  if(exit!=='0')throw Error('Actual worker exit record is not zero');
  const checkpoint=readLegacyCheckpoint(inside(root,'artifacts/train/checkpoints/checkpoint.resume'));
  const opt=checkpoint.params.optimization,data=checkpoint.params.dataset;
  if(checkpoint.iteration!==expected.iterations||checkpoint.gaussians!==report.finalGaussians||opt?.iterations!==expected.iterations||opt?.max_cap!==expected.maxGaussians||opt?.strategy!=='mrnf'||opt?.use_depth_loss!==false||data?.test_every!==expected.testEvery||data?.resize_factor!==1)throw Error('Checkpoint does not match the requested training budget, split, or mode');
  if(!opt.eval_steps?.includes(expected.iterations)||!opt.save_steps?.includes(expected.iterations))throw Error('Checkpoint lacks the requested final evaluation/save schedule');
  const configEqual=(a,b)=>typeof b==='number'?typeof a==='number'&&Number.isFinite(a)&&Math.abs(a-b)<=Math.max(1e-10,2e-6*Math.abs(b)):Array.isArray(b)?Array.isArray(a)&&a.length===b.length&&a.every((v,i)=>configEqual(v,b[i])):a===b;
  if(!expected.optimizationConfig||Object.entries(expected.optimizationConfig).some(([key,value])=>!configEqual(opt[key],value)))throw Error('Checkpoint optimization differs from the pinned configuration');
  const metric=finalEvaluation(fs.readFileSync(inside(root,'artifacts/train/metrics.csv'),'utf8'),expected.iterations);
  if(metric.gaussians!==report.finalGaussians)throw Error('Evaluation count differs from checkpoint/PLY');
  const declared=report.evaluations?.filter(e=>e.iteration===expected.iterations);
  if(declared?.length!==1||['psnr','ssim','gaussians'].some(key=>Math.abs(declared[0][key]-metric[key])>1e-6||!Number.isFinite(declared[0][key])))throw Error('Saved evaluation differs from the actual metrics CSV');
  const log=fs.readFileSync(inside(root,'artifacts/train.log'),'utf8').replace(/\x1b\[[0-9;]*[A-Za-z]/g,'');
  const splits=[...log.matchAll(/(\d+) train \+ (\d+) val cameras/g)].at(-1);
  if(!splits||Number(splits[1])!==expected.trainFrames||Number(splits[2])!==expected.heldoutFrames)throw Error('Trainer used a different train/held-out camera count');
  const final=[...log.matchAll(/Final splats:\s*(\d+)/g)].at(-1);
  if(!final||Number(final[1])!==report.finalGaussians||!log.includes('Training completed in'))throw Error('Final training completion is absent from its log');
  const evalImages=artifacts.filter(a=>a.path.startsWith(`train/eval_step_${expected.iterations}/`)&&a.path.endsWith('.png'));
  if(evalImages.length!==expected.heldoutFrames)throw Error('Final held-out comparison images are incomplete');
  for(const a of evalImages){const png=readValidatedPng(fs.readFileSync(inside(root,'artifacts/'+a.path)));if(png.width<2||![2,6].includes(png.colorType))throw Error('Expected a complete color held-out comparison PNG')}
  return {pass:true,reason:'Request, binary, exit, final checkpoint, evaluation and full Gaussian bytes verified; scene quality requires review',metrics:{gaussians:report.finalGaussians,iterations:expected.iterations,psnr:metric.psnr,ssim:metric.ssim},report,metric};
}
