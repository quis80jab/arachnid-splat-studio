import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {isDeepStrictEqual} from 'node:util';

// ctime catches an in-place rewrite even when a caller restores size and mtime;
// the inode catches replacement. Nanosecond fields avoid rounded cache keys.
// st_dev is deliberately NOT part of the signature: macOS renumbers APFS
// device ids across reboots, which made every untouched file look "changed".
// Format v2 is explicit: `v2:<ino>:<mode>:<size>:<mtimeNs>:<ctimeNs>`.
// Signatures stored before v2 are `<dev>:<ino>:<mode>:<size>:<mtimeNs>:<ctimeNs>`;
// compare through sameFileSignature(), never with ===, so both forms match.
export const FILE_SIGNATURE_VERSION='v2';
export const statSignature=s=>[FILE_SIGNATURE_VERSION,s.ino,s.mode,s.size,s.mtimeNs,s.ctimeNs].join(':');
export function fileSignature(file) {
  const s=fs.statSync(file,{bigint:true});
  if(!s.isFile())throw Error('Expected a regular artifact file');
  return statSignature(s);
}
// The pre-v2 (dev-prefixed) form for the current boot's device id. Only used to
// find caches that were keyed by a legacy signature hash before this change.
export function legacyFileSignature(file) {
  const s=fs.statSync(file,{bigint:true});
  if(!s.isFile())throw Error('Expected a regular artifact file');
  return [s.dev,s.ino,s.mode,s.size,s.mtimeNs,s.ctimeNs].join(':');
}
const V2_SIGNATURE=/^v2:\d+:\d+:\d+:\d+:\d+$/,LEGACY_SIGNATURE=/^\d+:(\d+:\d+:\d+:\d+:\d+)$/;
// Canonical (v2) form of a stored or fresh signature. Legacy 6-field values
// drop their device field; anything else (non-stat identity strings such as a
// pinned model revision, null, undefined) is returned unchanged so it still
// only equals itself.
export function normalizeFileSignature(signature) {
  if(typeof signature!=='string'||V2_SIGNATURE.test(signature))return signature;
  const legacy=LEGACY_SIGNATURE.exec(signature);
  return legacy?`${FILE_SIGNATURE_VERSION}:${legacy[1]}`:signature;
}
export function sameFileSignature(stored,current) {
  return normalizeFileSignature(stored)===normalizeFileSignature(current);
}
const readJSON=file=>JSON.parse(fs.readFileSync(file,'utf8'));
const fingerprint=statSignature;
function boundedSet(cache,key,value,limit) {
  cache.delete(key);cache.set(key,value);
  while(cache.size>limit)cache.delete(cache.keys().next().value);
}
export function matchesCapture(source,capture,idKey='id') {
  if(!source||!capture||source[idKey]!==capture.id)return false;
  const s=fs.statSync(capture.path);
  return s.isFile()&&source.bytes===s.size&&source.mtimeMs===s.mtimeMs&&
    (!source.fileSignature||sameFileSignature(source.fileSignature,fileSignature(capture.path)));
}

// This small cache stores proof, never the 40+ MB body. Expected digest/length
// are part of the key so changing the report cannot reuse an earlier verdict.
export function createArtifactVerifier({limit=64,onHash=()=>{}}={}) {
  const cache=new Map();
  return function verify(file,expected) {
    if(!Number.isSafeInteger(expected?.bytes)||expected.bytes<=0||!/^[a-f0-9]{64}$/i.test(expected.sha256||''))throw Error('Artifact report lacks a valid byte length and SHA256');
    const before=fileSignature(file),key=path.resolve(file),expect=`${expected.bytes}:${expected.sha256.toLowerCase()}`;
    const cached=cache.get(key);
    if(sameFileSignature(cached?.signature,before)&&cached.expect===expect)return cached.proof;
    cache.delete(key);
    let fd;
    try {
      fd=fs.openSync(file,'r');
      const opened=fs.fstatSync(fd,{bigint:true});
      if(!sameFileSignature(fingerprint(opened),before)||opened.size!==BigInt(expected.bytes))throw Error('Artifact byte length changed or differs from its report');
      const bytes=fs.readFileSync(fd);
      onHash(file);
      const sha256=createHash('sha256').update(bytes).digest('hex');
      if(bytes.length!==expected.bytes||sha256!==expected.sha256.toLowerCase())throw Error('Artifact SHA256 or byte length differs from its report');
      const proof={bytes:bytes.length,sha256};
      if(path.extname(file).toLowerCase()==='.ply')Object.assign(proof,validateGaussianPly(bytes));
      if(!sameFileSignature(fingerprint(fs.fstatSync(fd,{bigint:true})),before)||!sameFileSignature(fileSignature(file),before))throw Error('Artifact changed during validation');
      boundedSet(cache,key,{signature:before,expect,proof},limit);
      return proof;
    } finally {if(fd!==undefined)fs.closeSync(fd)}
  };
}

function validateGaussianPly(bytes) {
  const header=bytes.subarray(0,Math.min(bytes.length,65536)).toString('ascii');
  const end=/end_header\r?\n/.exec(header);
  if(!header.startsWith('ply\n')&&!header.startsWith('ply\r\n'))throw Error('Artifact is not a PLY');
  if(!end)throw Error('Missing or oversized PLY header');
  const lines=header.slice(0,end.index).split(/\r?\n/);
  if(!lines.includes('format binary_little_endian 1.0'))throw Error('Unsupported Gaussian PLY encoding');
  const elements=lines.filter(x=>x.startsWith('element '));
  if(elements.length!==1||!/^element vertex [1-9]\d*$/.test(elements[0]))throw Error('Expected a nonempty Gaussian vertex element');
  const count=Number(elements[0].split(' ')[2]);
  const props=lines.filter(x=>x.startsWith('property '));
  if(!Number.isSafeInteger(count)||props.some(x=>!/^property float \w+$/.test(x)))throw Error('Unsupported Gaussian PLY properties');
  const names=props.map(x=>x.split(' ')[2]),required=['x','y','z','opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3','f_dc_0','f_dc_1','f_dc_2'];
  if(new Set(names).size!==names.length||required.some(x=>!names.includes(x)))throw Error('Missing or duplicate Gaussian PLY properties');
  const start=end.index+end[0].length,stride=names.length*4;
  if(!Number.isSafeInteger(count*stride)||start+count*stride!==bytes.length)throw Error('Gaussian PLY body length differs from its header');
  const rotations=[0,1,2,3].map(i=>names.indexOf(`rot_${i}`)*4);
  for(let row=start;row<bytes.length;row+=stride) {
    for(let col=0;col<stride;col+=4)if(!Number.isFinite(bytes.readFloatLE(row+col)))throw Error('Gaussian PLY contains nonfinite values');
    if(!rotations.some(col=>bytes.readFloatLE(row+col)!==0))throw Error('Gaussian PLY contains a zero quaternion');
  }
  return {gaussians:count};
}

export function createHistoryReader({depthRoot,trainedRoot,jobs=new Map(),getCapture,validateDepthStudyArtifacts,safeArtifact,verifyArtifact=createArtifactVerifier(),validateTrainingRun}) {
  const depthCache=new Map();
  function depthDir(id) {if(!/^[a-f0-9-]{36}$/.test(id))throw Error('Invalid study id');return path.join(depthRoot,id)}
  function trainedDir(id) {if(!/^[A-Za-z0-9_-]{1,120}$/.test(id))throw Error('Invalid training run id');return path.join(trainedRoot,id)}
  function readDepthStudy(id,capture) {
    const root=depthDir(id),record=readJSON(safeArtifact(root,'result.json'));
    if(!matchesCapture(record.provenance,capture,'captureId'))return null;
    const active=jobs.get(id);
    if(record.state==='processing')return active?.state==='processing'?{...record,...active,id}:{...record,id,state:'interrupted',error:'The server stopped before this depth study finished. Run it again.'};
    if(record.state!=='done')return {...record,id};
    try {
      const predictionDir=path.join(root,'prediction'),imagesDir=path.join(root,'inputs','images');
      const reportPath=safeArtifact(predictionDir,'report.json'),reportSignature=fileSignature(reportPath),report=readJSON(reportPath);
      if(!sameFileSignature(fileSignature(reportPath),reportSignature))throw Error('Depth report changed while it was read');
      if(record.report&&!isDeepStrictEqual(record.report,report))throw Error('Saved depth result differs from its current prediction report');
      const expectedModel=record.model||record.provenance?.model;
      const files=[reportPath,...fs.readdirSync(imagesDir).filter(n=>/\.(jpg|jpeg|png)$/i.test(n)).sort().map(n=>safeArtifact(imagesDir,n))];
      for(const f of report.frames||[])for(const k of ['depthPath','previewPath','rawDepthPath'])files.push(safeArtifact(predictionDir,f[k]));
      const signatures=()=>files.map(f=>`${f}:${fileSignature(f)}`).join('|');
      const signature=signatures(),cacheKey=JSON.stringify([signature,expectedModel]);
      if(depthCache.get(id)!==cacheKey) {
        validateDepthStudyArtifacts(root,record);
        if(signatures()!==signature)throw Error('Depth artifacts changed during validation');
        boundedSet(depthCache,id,cacheKey,32);
      }
      return {...record,id,report};
    } catch(error) {
      depthCache.delete(id);
      return {...record,id,state:'failed',stage:'Saved depth validation failed',error:`Saved depth artifacts failed validation: ${error.message}`,report:undefined,comparison:undefined};
    }
  }
  function previousDepthStudies(capture) {
    if(!fs.existsSync(depthRoot))return [];
    return fs.readdirSync(depthRoot).flatMap(id=>{try{return readDepthStudy(id,capture)||[]}catch{return []}})
      .sort((a,b)=>(b.finished||b.started||'').localeCompare(a.finished||a.started||''));
  }
  function validatedTraining(id,capture) {
    const root=trainedDir(id),report=readJSON(safeArtifact(root,'report.json'));
    if(id.startsWith('v2-')){
      if(!validateTrainingRun)throw Error('V2 training history requires its request and completion gate');
      validateTrainingRun(id);
    }
    if(report.status!=='success'||report.exitCode!==0)throw Error('Training did not complete successfully');
    const request=readJSON(path.join(report.sourceDataset,'..','request.json'));
    capture ||= getCapture(request.source?.id);
    if(!matchesCapture(request.source,capture))throw Error('Training belongs to a changed or missing capture');
    const splats=report.artifacts?.filter(a=>typeof a.path==='string'&&a.path.toLowerCase().endsWith('.ply'));
    if(!splats?.length)throw Error('No trained Gaussian PLY in artifact report');
    for(const artifact of splats) {
      const proof=verifyArtifact(safeArtifact(root,'artifacts/'+artifact.path),artifact);
      if(proof.gaussians!==report.finalGaussians)throw Error('Gaussian count differs from trainer report');
    }
    return {root,report,splat:splats[0]};
  }
  function trainedRuns(capture) {
    if(!fs.existsSync(trainedRoot))return [];
    return fs.readdirSync(trainedRoot).flatMap(id=>{try {
      const {report,splat}=validatedTraining(id,capture);
      return [{...report,id,artifactUrl:`/api/lichtfeld/runs/${id}/artifact?path=${encodeURIComponent('artifacts/'+splat.path)}`}];
    } catch{return []}}).reverse();
  }
  return {previousDepthStudies,readDepthStudy,trainedRuns,validatedTraining,depthDir,trainedDir};
}
