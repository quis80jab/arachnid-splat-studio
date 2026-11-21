// V2.1 RGB CUDA requests. This module prepares evidence; it never starts a
// trainer, enables depth loss, or writes a pipeline completion sentinel.
import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {pathToFileURL,fileURLToPath} from 'node:url';
import {openRecording} from './weave.mjs';
import {readBagIndex,readBagMessage} from './bag-review.mjs';
import {decodeArachnidPayload} from './reader/scan-viewer.js';
import {readImageDimensions} from './depth-pipeline.mjs';
import {fileSignature,sameFileSignature} from './server-history.mjs';

const FRONTEND=process.env.SPLAT_STUDIO_FRONTEND||'/Users/ben/work/splatstudio-build/orin-drone/splatstudio';
const {readCamerasBin,readImagesBin,readPoints3DBin,cameraCenter}=await import(pathToFileURL(path.join(FRONTEND,'main/poses/colmap-bin.mjs')));
const freeze=x=>{if(x&&typeof x==='object'){Object.values(x).forEach(freeze);Object.freeze(x)}return x};
const canonical=x=>JSON.stringify(sortKeys(x))+'\n';
function sortKeys(x){return Array.isArray(x)?x.map(sortKeys):x&&typeof x==='object'?Object.fromEntries(Object.keys(x).sort().map(k=>[k,sortKeys(x[k])])):x}
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
const equal=(a,b)=>canonical(a)===canonical(b);
const fail=message=>{throw Error(message)};
const HEX=/^[a-f0-9]{64}$/;
const BAG_CLOCK='rosbag.recordTime';
const BAG_PUBLISH_CLOCK='derived-from-recordTime; original publish time not recorded';
function sourceFormat(source){
  // Legacy prepared MCAP requests did not record a format. An explicit
  // unknown format must never inherit that compatibility default.
  const format=source?.format===undefined?'mcap':source.format;
  if(!['mcap','bag'].includes(format))fail('Unknown preparation source format');
  if(format!=='bag'&&(source?.kind==='bag'||source?.clockSource===BAG_CLOCK||source?.publishTimeSource===BAG_PUBLISH_CLOCK))fail('Preparation source format differs from ROS bag provenance');
  return format;
}
const TERMINAL='legacy-v0.5.3-text';
const EXPORT='native-final-ply-and-resume';
const ROOT=path.dirname(fileURLToPath(import.meta.url));
export const PROFILES=freeze({
  'lichtfeld-v0.5.3-windows-cuda':{id:'lichtfeld-v0.5.3-windows-cuda',label:'LichtFeld 0.5.3 · Windows CUDA · RGB',available:true,runtime:'windows-cuda',version:'0.5.3',build:'d8c50c6a',
    executableSha256:'8825d3ae6149089b5bea307f74ec06848ee9572944046786f9a84dfee75e770e',terminalFormat:TERMINAL,exportSemantics:EXPORT,
    optimizationTemplate:{path:'profiles/lichtfeld-v0.5.3.json',sha256:'91777e4b3236f0de069feea6c2ad1e9536442aa918bfce4ec3dfc83ae8f1fdd5',
      sourceCheckpointSha256:'d5ba60bd113b5a5699af1ad865f70fb508e7671dbd29f39bd720db0a65334c34',sourceCheckpointBytes:69202645,
      sourceCheckpointMetadataSha256:'5afea368afb899d3d96e438c795ed62e7faf8dd4c096faea89ef2c14e820fbd2',sourceCheckpointMetadataOffset:69199851,sourceCheckpointMetadataBytes:2794}},
  'lichtfeld-current-fork-cuda':{id:'lichtfeld-current-fork-cuda',label:'LichtFeld current fork · unavailable',available:false,runtime:'cuda',executableSha256:null,
    terminalFormat:'unverified-current-fork',exportSemantics:'project.licht-then-convert',checkpoint:'artifacts/train/project.licht',
    reason:'Current fork executable, CLI, terminal format and conversion capability are not pinned and verified for V2.1.'}
});
const MODEL_FILES=['cameras.bin','images.bin','points3D.bin','rigs.bin','frames.bin'];
const META_FILES=['frames.json','geo.json','evaluation-split.json'];
function component(name){
  if(typeof name!=='string'||!name||name==='.'||name==='..'||/[\\/:\x00-\x1f<>"|?*]/.test(name)||/[. ]$/.test(name)||/^(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)/i.test(name))fail('Nonportable or escaped dataset path');
  return name;
}
function regular(file,directory=false){const s=fs.lstatSync(file);if(s.isSymbolicLink()||!(directory?s.isDirectory():s.isFile()))fail('Symlink or nonregular dataset/source path: '+file);return s}
function contained(root,relative,directory=false){
  if(typeof relative!=='string'||path.isAbsolute(relative))fail('Escaped dataset path');
  const parts=relative.split('/');parts.forEach(component);let file=root;
  for(let i=0;i<parts.length;i++){file=path.join(file,parts[i]);regular(file,i<parts.length-1||directory)}
  return file;
}
// In-process TOCTOU marker only (both sides taken during one snapshot, never stored), so st_dev is safe here.
const signature=s=>`${s.dev}:${s.ino}:${s.size}:${s.mtimeNs}:${s.ctimeNs}`;
function stableStat(file){regular(file);return signature(fs.statSync(file,{bigint:true}))}
async function hashFile(file){
  const before=stableStat(file),h=createHash('sha256');let bytes=0;
  for await(const b of fs.createReadStream(file,{flags:fs.constants.O_RDONLY|fs.constants.O_NOFOLLOW})){h.update(b);bytes+=b.length}
  if(stableStat(file)!==before)fail('Source/dataset modified while hashing: '+file);
  return {bytes,sha256:h.digest('hex')};
}
function json(file){regular(file);return JSON.parse(fs.readFileSync(file,'utf8'))}
function exactNs(value){if(typeof value!=='string'||! /^(0|[1-9]\d*)$/.test(value)||BigInt(value)>0xffffffffffffffffn)fail('Frame clock must be an exact unsigned nanosecond string');return value}
function datasetPaths(root){
  regular(root,true);
  for(const n of fs.readdirSync(root))if(!['images','sparse','meta'].includes(n))fail('Unsupported dataset entry (depth/thermal are unavailable in this RGB profile): '+n);
  const result=[],folded=new Set();
  for(const dir of ['images','sparse','sparse/0','meta'])contained(root,dir,true);
  if(!equal(fs.readdirSync(path.join(root,'sparse')),['0']))fail('Only sparse/0 is permitted');
  for(const dir of ['images','sparse/0','meta'])for(const name of fs.readdirSync(path.join(root,dir)).sort()){
    component(name);
    if(name.includes('..')||(dir==='images'?!/^[A-Za-z0-9_-][A-Za-z0-9_.-]*\.(jpg|jpeg|png)$/.test(name):!(dir==='meta'?META_FILES:MODEL_FILES).includes(name)))fail('File not allowlisted: '+dir+'/'+name);
    const key=(dir+'/'+name).toLowerCase();if(folded.has(key))fail('Windows case-colliding dataset paths');folded.add(key);
    contained(root,dir+'/'+name);result.push(dir+'/'+name);
  }
  for(const required of ['sparse/0/cameras.bin','sparse/0/images.bin','sparse/0/points3D.bin','meta/frames.json','meta/geo.json'])if(!result.includes(required))fail('Missing dataset file: '+required);
  return result.sort();
}
async function inventory(root){const files=[];for(const relative of datasetPaths(root))files.push({path:relative,...await hashFile(contained(root,relative))});return files}
const byPath=files=>new Map(files.map(f=>[f.path,f]));
function rotation(q){const n=Math.hypot(...q),[w,x,y,z]=q.map(v=>v/n);return [1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]}
function markers(paths){return paths.map(p=>[p,signature(fs.lstatSync(p,{bigint:true}))])}
function checkMarkers(entries){for(const [p,before]of entries)if(signature(fs.lstatSync(p,{bigint:true}))!==before)fail('Source/dataset modified before snapshot installation: '+p)}
function observations(file,images,points){
  // The canonical reader provides records/counts; retain its skipped 2D
  // payload here solely to verify finite observations and reciprocal tracks.
  const bytes=fs.readFileSync(file),byPoint=new Map(points.map(p=>[p.pointId,p]));let offset=8;
  const result=new Map();
  for(const image of images){
    offset+=64+Buffer.byteLength(image.name)+1+8;const rows=[];
    for(let i=0;i<image.numPoints2D;i++,offset+=24){
      const x=bytes.readDoubleLE(offset),y=bytes.readDoubleLE(offset+8),id=bytes.readBigInt64LE(offset+16);
      if(!Number.isFinite(x)||!Number.isFinite(y)||id< -1n||id>BigInt(Number.MAX_SAFE_INTEGER))fail('Invalid COLMAP observation');
      const pointId=Number(id);if(id!==-1n&&!byPoint.has(pointId))fail('Observation references missing point');rows.push({x,y,pointId});
    }
    result.set(image.imageId,rows);
  }
  if(offset!==bytes.length)fail('COLMAP observation payload has trailing bytes');
  const links=new Set();
  for(const point of points){
    if(!point.track.length)fail('Initialization point lacks observations');
    for(const track of point.track){
      const row=result.get(track.imageId)?.[track.point2DIdx],key=track.imageId+':'+track.point2DIdx;
      if(!row||row.pointId!==point.pointId||links.has(key))fail('Invalid or nonreciprocal point track');links.add(key);
    }
  }
  for(const [id,rows]of result)rows.forEach((r,i)=>{if(r.pointId!==-1&&!links.has(id+':'+i))fail('Observation missing reciprocal point track')});
  return result;
}
async function coreDataset(datasetDir){
  const root=path.resolve(datasetDir),files=await inventory(root),lookup=byPath(files);
  const read=(name,fn,options)=>{const r=fn(contained(root,'sparse/0/'+name),options);if(r.bytesRead!==lookup.get('sparse/0/'+name).bytes)fail('Trailing COLMAP binary bytes: '+name);return r};
  const cameras=read('cameras.bin',readCamerasBin).cameras,images=read('images.bin',readImagesBin).images,points=read('points3D.bin',readPoints3DBin,{withTracks:true}).points;
  if(!cameras.length||images.length<8||!points.length)fail('Prepared dataset needs cameras, at least eight frames and initialization points');
  if(new Set(cameras.map(c=>c.cameraId)).size!==cameras.length||new Set(images.map(i=>i.imageId)).size!==images.length||new Set(points.map(p=>p.pointId)).size!==points.length)fail('Duplicate COLMAP IDs');
  for(const c of cameras){
    const twoFocal=[1,4,5,6,7,10].includes(c.modelId),[fx,fy,cx,cy]=twoFocal?c.params:[c.params[0],c.params[0],c.params[1],c.params[2]];
    if(c.cameraId<1||!Number.isSafeInteger(c.width)||!Number.isSafeInteger(c.height)||c.width<1||c.height<1||!c.params.every(Number.isFinite)||!(fx>0&&fy>0&&cx>=0&&cy>=0&&cx<=c.width&&cy<=c.height))fail('Invalid camera calibration');
  }
  if(points.some(p=>p.pointId<1||!p.xyz.every(Number.isFinite)||!Number.isFinite(p.error)||p.error<0))fail('Invalid initialization geometry');
  const cameraMap=new Map(cameras.map(c=>[c.cameraId,c])),geo=json(contained(root,'meta/geo.json')),frameMeta=json(contained(root,'meta/frames.json'));
  if(!Array.isArray(frameMeta.frames))fail('Missing frame metadata');
  const metaMap=new Map(frameMeta.frames.map(f=>[f.name,f]));
  if(metaMap.size!==frameMeta.frames.length||!equal([...metaMap.keys()].sort(),images.map(i=>i.name).sort())||!equal(files.filter(f=>f.path.startsWith('images/')).map(f=>f.path.slice(7)).sort(),images.map(i=>i.name).sort()))fail('Images, poses and complete frame metadata disagree');
  const kind=geo.scale_source==='arkit'?'rgb-depth-seeded':(geo.scale_source==='vio'||geo.scale_source==='grounded-depth')?'slam-metric':geo.scale_source==='none'?'rgb-sfm':fail('Unsupported scale provenance');
  const bag=kind==='rgb-sfm'&&sourceFormat(frameMeta.source)==='bag';
  if(bag&&(frameMeta.source.clockSource!==BAG_CLOCK||frameMeta.source.publishTimeSource!==BAG_PUBLISH_CLOCK))fail('Invalid ROS bag source clock provenance');
  const testEvery=kind==='rgb-depth-seeded'?({64:8,256:32}[images.length]||fail('Unknown Tank preparation profile')):8;
  const binaryImageOrder=images.map(i=>i.name),heldout=images.filter((_,i)=>i%testEvery===0),train=images.filter((_,i)=>i%testEvery!==0);
  if(!train.length||!heldout.length)fail('Empty evaluation split');
  const split={testEvery,indexBase:0,ordering:'images.bin record order; never filename-sorted',binaryImageOrder,
    train:train.map(i=>i.name),heldout:heldout.map(i=>i.name),trainImageIds:train.map(i=>i.imageId),heldoutImageIds:heldout.map(i=>i.imageId)};
  let splitAudit=null;
  if(lookup.has('meta/evaluation-split.json')){
    splitAudit=json(contained(root,'meta/evaluation-split.json'));
    for(const k of ['testEvery','indexBase','binaryImageOrder','train','heldout'])if(!equal(splitAudit[k],split[k]))fail('Prepared evaluation split changed: '+k);
    if(splitAudit.imagesBinSha256!==lookup.get('sparse/0/images.bin').sha256||splitAudit.points3DBinSha256!==lookup.get('sparse/0/points3D.bin').sha256)fail('Prepared split binary hashes changed');
  }else if(kind==='rgb-depth-seeded')fail('Tank preparation requires its locked evaluation audit');
  const heldIds=new Set(split.heldoutImageIds);
  // SLAM-metric seeds are track-less metric-position 3DGS init points (no SfM observations), so the
  // reciprocal observation invariant does not apply; every other kind must still pass it.
  const obs=kind==='slam-metric'?null:observations(contained(root,'sparse/0/images.bin'),images,points);
  if(kind==='slam-metric'){
    if(images.some(i=>i.numPoints2D!==0)||points.some(p=>p.track.length!==0))fail('SLAM-metric model must carry poses without 2D observations and track-less metric seeds');
  }
  if(kind==='rgb-depth-seeded'){
    if(heldout.some(i=>i.numPoints2D!==0)||points.some(p=>p.track.length!==1||p.track.some(t=>heldIds.has(t.imageId))))fail('Heldout RGB-D seed leakage or unsupported seed tracks');
  }
  const frames=images.map(image=>{
    component(image.name);const f=metaMap.get(image.name),c=cameraMap.get(image.cameraId);
    if(!c||image.imageId<1||![...image.qvec,...image.tvec].every(Number.isFinite)||Math.abs(Math.hypot(...image.qvec)-1)>1e-3)fail('Invalid pose or missing camera');
    if(!Number.isSafeInteger(f.sourceOrdinal)||f.sourceOrdinal<0)fail('Missing genuine source frame ordinal');
    const timestamp_ns=exactNs(f.timestamp_ns),clock=kind==='rgb-sfm'?{domain:'unknown-recorder',source:bag?BAG_CLOCK:'mcap.logTime',isUtc:false,...(bag?{publishTimeSource:BAG_PUBLISH_CLOCK}:{})}:kind==='slam-metric'?{domain:'metric-vio',source:'exact recorded clock; poses from the VIO/ARKit metric track',isUtc:false}:{domain:'stored-image-header',source:'exact recorded image header mapped into derived MCAP',isUtc:false};
    if(kind==='rgb-sfm'&&(exactNs(f.logTime)!==timestamp_ns||!['colmap-tuned','colmap','slam','arkit','odometry','existing'].includes(f.pose_source)))fail('Frame clock/pose provenance mismatch');
    if(kind==='slam-metric'&&!['vio','ipad','arkit','slam','odometry','colmap-tuned','fused','existing'].includes(f.pose_source))fail('Unsupported SLAM-metric pose provenance');
    if(kind==='rgb-sfm')exactNs(f.publishTime);
    if(bag){
      if(f.publishTime!==f.logTime)fail('ROS bag derived publish time must equal record time');
      if(f.sequence!==f.sourceOrdinal)fail('ROS bag derived sequence must equal the source ordinal');
      if(!HEX.test(f.sourceColorPayloadSha256||''))fail('Missing ROS bag source color payload hash');
      if(f.width!==c.width||f.height!==c.height)fail('ROS bag frame dimensions differ from calibration');
    }
    const item=lookup.get('images/'+image.name),size=readImageDimensions(fs.readFileSync(contained(root,item.path)));
    if(size.width!==c.width||size.height!==c.height||(f.width!=null&&f.width!==c.width)||(f.height!=null&&f.height!==c.height))fail('Image dimensions differ from calibration');
    if(f.sourceImageSha256!=null&&f.sourceImageSha256!==item.sha256)fail('Prepared source image changed');
    if(kind==='rgb-depth-seeded'){
      for(const key of ['sourceImageSha256','sourceColorPayloadSha256','sourceDepthPayloadSha256','sourcePosePayloadSha256'])if(!HEX.test(f[key]||''))fail('Missing RGB-D source provenance');
      for(const key of ['colorLogTimeNs','depthLogTimeNs','poseLogTimeNs'])exactNs(f[key]);
      if(f.pose_source!=='arkit'||f.split!==(heldIds.has(image.imageId)?'heldout':'train')||f.seedCount!==image.numPoints2D||!f.model||!equal(f.model.qvec,image.qvec)||!equal(f.model.t,image.tvec))fail('Prepared pose/seed metadata differs from binary model');
      const R=rotation(image.qvec),C=cameraCenter(image),transpose=[0,3,6,1,4,7,2,5,8];
      if(!Array.isArray(f.model.opticalC2W)||f.model.opticalC2W.length!==9||!Array.isArray(f.model.cameraCenter)||f.model.cameraCenter.length!==3||
        transpose.some((j,i)=>!Number.isFinite(f.model.opticalC2W[i])||Math.abs(f.model.opticalC2W[i]-R[j])>1e-6)||C.some((v,i)=>!Number.isFinite(f.model.cameraCenter[i])||Math.abs(v-f.model.cameraCenter[i])>1e-6))fail('Recorded optical pose is inconsistent with COLMAP extrinsics');
      if(!(f.sourceDepthUnitsM>0&&Number.isFinite(f.sourceDepthUnitsM)))fail('Invalid recorded depth scale');
    }
    return {imageId:image.imageId,cameraId:image.cameraId,name:image.name,width:c.width,height:c.height,sourceOrdinal:f.sourceOrdinal,timestamp_ns,clock,
      split:heldIds.has(image.imageId)?'heldout':'train',imageSha256:item.sha256,poseSource:f.pose_source,
      ...(kind==='rgb-sfm'?{publishTime_ns:f.publishTime,...(bag?{sourceColorPayloadSha256:f.sourceColorPayloadSha256}:{})}:kind==='slam-metric'?{metric:true,seedCount:image.numPoints2D===0?f.seedCount??null:image.numPoints2D}:{sourceColorPayloadSha256:f.sourceColorPayloadSha256,sourceDepthPayloadSha256:f.sourceDepthPayloadSha256,sourcePosePayloadSha256:f.sourcePosePayloadSha256})};
  });
  if(new Set(frames.map(f=>f.sourceOrdinal)).size!==frames.length)fail('Duplicate source frame ordinals');
  const dataset={root:'dataset',inventory:files,summary:{images:images.length,cameras:cameras.length,points3D:points.length},cameras,frames,evaluation:split,
    calibrationSha256:lookup.get('sparse/0/cameras.bin').sha256,posesSha256:lookup.get('sparse/0/images.bin').sha256,
    scale:{source:geo.scale_source,units:['rgb-depth-seeded','slam-metric'].includes(kind)?'meters':'relative',externallyVerified:false},
    initialization:{kind,points3D:points.length,pointsSha256:lookup.get('sparse/0/points3D.bin').sha256,trainOnlySeed:kind==='rgb-depth-seeded',structuralPosesUseAllFrames:true,
      heldoutSeedTracks:kind==='rgb-depth-seeded'?0:points.reduce((n,p)=>n+p.track.filter(t=>heldIds.has(t.imageId)).length,0),
      label:kind==='rgb-depth-seeded'?'RGB training with train-only RGB-D-seeded points; shared recorded ARKit poses include heldout cameras.':kind==='slam-metric'?'Metric SLAM-viewer initialization: VIO/ARKit metric poses with grounded-metric-depth-seeded points (track-less 3DGS init); poses and depth are metres-consistent.':'RGB SfM initialization; COLMAP structural poses and triangulated geometry used the full capture, including heldout frames.',
      independentReconstructionEvaluation:false},
    metadata:{geo,framesSha256:lookup.get('meta/frames.json').sha256,evaluationSha256:lookup.get('meta/evaluation-split.json')?.sha256??null}};
  return {root,dataset,frameMeta,metaMap,images,points,obs,splitAudit};
}
async function auditPrepared(datasetDir){
  const core=await coreDataset(datasetDir),parent=path.dirname(core.root),requestPath=contained(parent,'request.json'),prior=json(requestPath),evidence=[];
  if(prior.state!=='prepared'||prior.schema!=='arachnid.reconstruction-request/v1')fail('Dataset lacks an existing prepared request audit');
  evidence.push({name:'request.json',...await hashFile(requestPath)});
  const lookup=byPath(core.dataset.inventory);let source;
  if(core.dataset.initialization.kind==='rgb-sfm'){
    const p=contained(parent,'preparation.json'),prep=json(p);evidence.push({name:'preparation.json',...await hashFile(p)});
    if(prior.mode!=='rgb-baseline'||prep.state!=='prepared'||!prep.contract?.conformant||!Array.isArray(prep.inventory)||!equal(prior.source,core.frameMeta.source))fail('Invalid RGB SfM preparation audit');
    const expected=core.dataset.inventory.filter(f=>!f.path.startsWith('meta/'));
    if(!equal(prep.inventory.map(f=>f.path).sort(),expected.map(f=>'dataset/'+f.path).sort()))fail('Incomplete preparation inventory');
    for(const f of prep.inventory){const actual=lookup.get(f.path?.replace(/^dataset\//,''));if(!actual||actual.bytes!==f.bytes||actual.sha256!==f.sha256)fail('Dataset modified since preparation')}
    const argv=prior.trainer?.argv||[],at=argv.indexOf('--test-every');if(at!==-1&&argv[at+1]!=='8')fail('Orin prepared evaluation interval differs from audited profile');
    source=prior.source;
  }else if(core.dataset.initialization.kind==='slam-metric'){
    // SLAM-viewer metric dataset: its own provenance block (VIO/ARKit metric poses + grounded-depth
    // seeds). NOT the tank locked-evaluation audit; no report.json/evaluation-split.json required.
    const p=contained(parent,'preparation.json'),prep=json(p);evidence.push({name:'preparation.json',...await hashFile(p)});
    if(prior.mode!=='slam-metric'||prep.state!=='prepared'||prep.mode!=='slam-metric'||!['vio','grounded-depth'].includes(prep.scale_source)||prep.scale_source!==core.dataset.scale.source||!prep.contract?.conformant||!Array.isArray(prep.inventory)||!equal(prior.source,core.frameMeta.source))fail('Invalid SLAM-metric preparation audit');
    const expected=core.dataset.inventory.filter(f=>!f.path.startsWith('meta/'));
    if(!equal(prep.inventory.map(f=>f.path).sort(),expected.map(f=>'dataset/'+f.path).sort()))fail('Incomplete SLAM-metric preparation inventory');
    for(const f of prep.inventory){const actual=lookup.get(f.path?.replace(/^dataset\//,''));if(!actual||actual.bytes!==f.bytes||actual.sha256!==f.sha256)fail('Dataset modified since preparation')}
    source=prior.source;
  }else{
    const p=contained(parent,'report.json'),report=json(p);evidence.push({name:'report.json',...await hashFile(p)});
    if(prior.mode!=='rgb-depth-seeded'||report.schema!=='arachnid.tank-capture-preparation/v1'||report.dataset?.depthSupervision!==false||!equal(report.frames,core.frameMeta.frames)||!equal(prior.evaluation,core.splitAudit)||!equal(report.evaluation,core.splitAudit)||!equal(prior.source,report.derivedSource))fail('Tank preparation report/request/frames differ');
    const c=core.dataset.cameras[0],k=report.calibration?.color;
    if(core.dataset.cameras.length!==1||c.model!=='PINHOLE'||!k||c.width!==k.width||c.height!==k.height||!equal(c.params,[k.fx,k.fy,k.cx,k.cy]))fail('Recorded calibration differs from prepared model');
    if(report.dataset.points!==core.points.length||report.dataset.frames!==core.images.length||prior.train?.testEvery!==core.dataset.evaluation.testEvery)fail('Tank prepared counts or evaluation changed');
    source=prior.source;
  }
  if(!source||!Number.isSafeInteger(source.bytes)||source.bytes<=0||!Number.isFinite(source.mtimeMs))fail('Missing preparation source identity');
  if(sourceFormat(source)==='bag'){
    if(core.dataset.initialization.kind!=='rgb-sfm')fail('ROS bag source requires RGB SfM preparation');
    if(typeof source.topic!=='string'||!source.topic.startsWith('/')||typeof source.fileSignature!=='string'||!source.fileSignature)fail('Missing ROS bag source topic or file signature');
  }
  core.dataset.metadata.preparationEvidence=evidence;
  return {...core,expectedSource:source,evidence,parent};
}
/** Read-only discovery for an existing prepared dataset.
 * Reopens its complete image/model/meta inventory and parent preparation audit;
 * does not read/hash the original capture. Throws on unsupported/inconsistent
 * preparation. The frozen result has numeric frames/trainFrames/heldoutFrames,
 * testEvery, scaleSource and an initialization label. Detailed identities are
 * frameRecords[]; initializationProvenance preserves structural dependence.
 * This is input conformance, not a scene-quality or training-completion gate.
 */
export async function inspectPreparedDataset(datasetDir){
  const {dataset}=await auditPrepared(datasetDir);
  return freeze({...dataset,frameRecords:dataset.frames,frames:dataset.summary.images,trainFrames:dataset.evaluation.train.length,heldoutFrames:dataset.evaluation.heldout.length,
    testEvery:dataset.evaluation.testEvery,scaleSource:dataset.scale.source,initialization:dataset.initialization.label,initializationProvenance:dataset.initialization});
}

async function verifyCapture(capture,core){
  if(!capture||typeof capture.id!=='string'||!capture.id||typeof capture.name!=='string'||!capture.name||typeof capture.path!=='string')fail('Capture catalog id, name and path are required');
  const file=path.resolve(capture.path),stat=regular(file),before=stableStat(file),identity=await hashFile(file),expected=core.expectedSource;
  const format=sourceFormat(expected);
  if((format==='bag'&&capture.kind!=='bag')||(capture.kind!=null&&capture.kind!==format)||(capture.format!=null&&capture.format!==format))fail('Capture source format differs from preparation');
  for(const source of [expected,capture]){
    if(source.bytes!=null&&source.bytes!==identity.bytes)fail('Source bytes changed since preparation');
    if(source.sha256!=null&&(!HEX.test(source.sha256)||source.sha256!==identity.sha256))fail('Source hash changed since preparation');
    if(source.mtimeMs!=null&&Math.abs(source.mtimeMs-stat.mtimeMs)>.01)fail('Source mtime changed since preparation');
    if(source.fileSignature!=null){
      const legacy=typeof source.fileSignature==='string'&&/^\d+:\d+(?:\.\d+)?$/.test(source.fileSignature);
      if(legacy?source.fileSignature!==`${stat.size}:${stat.mtimeMs}`:!sameFileSignature(source.fileSignature,fileSignature(file)))fail('Source file signature changed');
    }
  }
  const matched=format==='bag'?await verifyBagFrames(file,core):await verifyMcapFrames(file,core);
  if(stableStat(file)!==before)fail('Source changed during capture verification');
  return {source:{id:capture.id,name:capture.name,...identity,mtimeMs:stat.mtimeMs,fileSignature:fileSignature(file),
    ...(format==='bag'?{format,topic:expected.topic,clockSource:BAG_CLOCK,publishTimeSource:BAG_PUBLISH_CLOCK}:{}),
    clockVerification:{verified:true,frames:matched,comparison:format==='bag'
      ?'exact ROS bag record time nanoseconds, selected per-topic ordinals, native color payload SHA256 and dimensions; output publish time and sequence are derived, not original source fields'
      :'exact MCAP uint64 clocks and selected source ordinals; no Number conversion',isUtc:false}},file,signature:before};
}
async function verifyBagFrames(file,core){
  const index=await readBagIndex(file),channels=index.channels.filter(c=>c.topic===core.expectedSource.topic);
  if(channels.length!==1)fail('Capture has no unambiguous prepared ROS image topic');
  const channel=channels[0],schema=index.schemas.find(s=>s.id===channel.schemaId)?.name?.replace('/msg/','/');
  if(!['sensor_msgs/Image','sensor_msgs/CompressedImage'].includes(schema))fail('Prepared ROS topic is not an image source');
  const timeline=new Map(index.timelines).get(channel.id)||[];
  for(const f of core.dataset.frames){
    // The public timeline is sorted by exact record time (physical position
    // breaks ties). Its array index is the recovery per-topic ordinal;
    // entry.ordinal is only a chunk-local decoder offset.
    const entry=timeline[f.sourceOrdinal];
    if(!entry)fail('ROS bag source frame ordinal is missing');
    if(exactNs(entry.t)!==f.timestamp_ns)fail('Prepared frame timestamp differs from exact ROS bag record time');
    const message=await readBagMessage(file,channel.id,f.sourceOrdinal),d=message.decoded;
    if(exactNs(message.timeNs)!==f.timestamp_ns)fail('Prepared frame timestamp differs from exact ROS bag record time');
    if(!d||d.supported===false||typeof d.data!=='string')fail('Unsupported ROS bag color image');
    const bytes=Buffer.from(d.data,'base64');
    if(sha(bytes)!==f.sourceColorPayloadSha256)fail('Source ROS bag color pixels differ from preparation');
    let size;
    if(d.compressed){
      size=readImageDimensions(bytes);
    }else{
      const components={rgb8:3,bgr8:3,rgba8:4,bgra8:4,mono8:1}[d.encoding];
      if(!Number.isInteger(components))fail('Unsupported ROS bag color encoding');
      if(!Number.isSafeInteger(d.width)||!Number.isSafeInteger(d.height)||d.width<1||d.height<1||!Number.isSafeInteger(d.step)||d.step<d.width*components||bytes.length<d.step*d.height)fail('Incomplete ROS bag color image rows');
      size=d;
    }
    if(size.width!==f.width||size.height!==f.height)fail('Source frame dimensions differ from prepared calibration');
    // ROS bag record framing has neither MCAP publishTime nor sequence.
    // Keep the existing output clock field, with its derivation explicit;
    // never invent a captureSequence from the ROS Image header or ordinal.
    f.captureOrdinal=f.sourceOrdinal;f.logTime_ns=message.timeNs;f.publishTime_ns=message.timeNs;
  }
  return core.dataset.frames.length;
}
async function verifyMcapFrames(file,core){
  const native=await openRecording(file),kind=core.dataset.initialization.kind,frames=core.dataset.frames,expected=core.expectedSource;
  let matched=0,colors=0;const colorMatches=new Map(),depthMatches=new Map(),poseMatches=new Map();
  try{
    // slam-metric datasets name their colour topic in meta/frames.json (a derived recording need not use /d455/color).
    const channels=[...native.reader.channelsById.values()],topic=kind==='rgb-sfm'?(expected.topic||'/d455/color'):kind==='slam-metric'?(core.frameMeta?.colorTopic||'/d455/color'):'/d455/color';
    const color=channels.find(c=>c.topic===topic);if(!color)fail('Capture has no prepared color topic');
    const wanted=kind==='rgb-sfm'?new Map(frames.map(f=>[f.sourceOrdinal,f])):new Map(frames.map(f=>[f.timestamp_ns,f]));
    if(wanted.size!==frames.length)fail('Ambiguous source clocks');
    const topics=kind==='rgb-sfm'?[topic]:[topic,'/d455/depth','/arkit/pose','/d455/color/camera_info'];
    let calibrationSeen=false;
    for await(const m of native.reader.readMessages({topics})){
      const channel=native.reader.channelsById.get(m.channelId),schema=native.reader.schemasById.get(channel.schemaId),timestamp=String(m.logTime);
      if(channel.id===color.id){
        const ordinal=colors++,f=wanted.get(kind==='rgb-sfm'?ordinal:timestamp);if(!f)continue;
        if(timestamp!==f.timestamp_ns||(kind==='rgb-sfm'&&String(m.publishTime)!==f.publishTime_ns))fail('Prepared frame timestamp differs from exact MCAP clock');
        const d=decodeArachnidPayload(schema?.name,channel.messageEncoding,m.data);
        if(d?.width!==f.width||d.height!==f.height)fail('Source frame dimensions differ from prepared calibration');
        if(kind==='rgb-depth-seeded'){
          if(channel.messageEncoding!=='cdr'||Buffer.from(m.data).readBigUInt64LE(0)!==m.logTime||sha(d.data)!==f.sourceColorPayloadSha256)fail('Source RGB pixels/header differ from preparation');
          colorMatches.set(f.imageId,d);
        }
        const original=core.metaMap.get(f.name);
        if(original.sequence!=null&&original.sequence!==m.sequence)fail('Prepared source sequence differs from MCAP');
        f.captureOrdinal=ordinal;f.captureSequence=m.sequence;f.logTime_ns=String(m.logTime);f.publishTime_ns=String(m.publishTime);matched++;
      }else if(kind==='rgb-depth-seeded'){
        const f=wanted.get(timestamp),d=decodeArachnidPayload(schema?.name,channel.messageEncoding,m.data);
        if(channel.topic==='/d455/color/camera_info'){
          const c=core.dataset.cameras[0];if(d.width!==c.width||d.height!==c.height||!equal([d.fx,d.fy,d.cx,d.cy],c.params))fail('Source calibration differs from dataset');calibrationSeen=true;
        }else if(f&&channel.topic==='/d455/depth'){
          const meta=core.metaMap.get(f.name);if(channel.messageEncoding!=='cdr'||Buffer.from(m.data).readBigUInt64LE(0)!==m.logTime||sha(d.data)!==f.sourceDepthPayloadSha256||d.depth_scale_m!==meta.sourceDepthUnitsM||d.width!==f.width||d.height!==f.height)fail('Source depth pixels/header/units differ from initialization provenance');depthMatches.set(f.imageId,d);
        }else if(f&&channel.topic==='/arkit/pose'){
          const model=core.metaMap.get(f.name).model,center=model.cameraCenter,r=d.rotation;
          if(!d.translation||!r||!equal([d.translation.x,d.translation.y,d.translation.z],center)||m.sequence!==f.sourceOrdinal)fail('Source pose differs from prepared trajectory');
          const {x,y,z,w}=r,R=[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)];
          if(![x,y,z,w].every(Number.isFinite)||Math.abs(Math.hypot(x,y,z,w)-1)>1e-3||R.some((v,i)=>Math.abs(v*(i%3===0?1:-1)-model.opticalC2W[i])>1e-6))fail('Source pose rotation differs from prepared optical pose');
          poseMatches.set(f.imageId,true);
        }
      }
    }
    if(matched!==frames.length||(kind==='rgb-depth-seeded'&&(colors!==frames.length||!calibrationSeen||colorMatches.size!==frames.length||depthMatches.size!==frames.length||poseMatches.size!==frames.length)))fail('Source frames/clocks/calibration are incomplete');
    if(kind==='rgb-depth-seeded')verifySeeds(core,colorMatches,depthMatches);
  }finally{await native.close()}
  return matched;
}
function verifySeeds(core,colors,depths){
  const cameras=new Map(core.dataset.cameras.map(c=>[c.cameraId,c])),frames=new Map(core.dataset.frames.map(f=>[f.imageId,f]));
  for(const p of core.points){
    const track=p.track[0],f=frames.get(track.imageId),meta=core.metaMap.get(f.name),m=meta.model,obs=core.obs.get(track.imageId)[track.point2DIdx],d=depths.get(track.imageId),color=colors.get(track.imageId),c=cameras.get(f.cameraId),[fx,fy,cx,cy]=c.params;
    if(f.split!=='train'||!Number.isInteger(obs.x)||!Number.isInteger(obs.y)||obs.x<0||obs.y<0||obs.x>=f.width||obs.y>=f.height)fail('Invalid train-only RGB-D seed observation');
    const raw=Buffer.from(d.data.buffer,d.data.byteOffset,d.data.byteLength).readUInt16LE((obs.y*f.width+obs.x)*2),z=raw*d.depth_scale_m;
    if(!raw||raw===65535||!(z>0))fail('Seed refers to invalid sensor depth');
    const local=[(obs.x-cx)*z/fx,(obs.y-cy)*z/fy,z],R=m.opticalC2W,C=m.cameraCenter;
    if(!Array.isArray(R)||R.length!==9||!Array.isArray(C)||C.length!==3||![...R,...C].every(Number.isFinite))fail('Invalid recorded optical pose');
    const xyz=[0,1,2].map(i=>C[i]+local.reduce((s,v,k)=>s+R[i*3+k]*v,0));
    if(xyz.some((v,i)=>Math.abs(v-p.xyz[i])>1e-6))fail('Initialization seed differs from recorded training depth');
    const channels={bgra8:4,rgba8:4,bgr8:3,rgb8:3}[color.encoding];if(!channels)fail('Unsupported native seed color encoding');
    const base=obs.y*(color.step||f.width*channels)+obs.x*channels,offsets=color.encoding.startsWith('bgr')?[2,1,0]:[0,1,2];
    if(offsets.some((off,i)=>color.data[base+off]!==p.rgb[i]))fail('Initialization color differs from recorded training RGB');
  }
}
function validatedOptions(options,split){
  if(!options||typeof options!=='object'||Array.isArray(options))fail('Invalid reconstruction options');
  for(const key of Object.keys(options))if(!['iterations','maxGaussians','strategy','depthMode','testEvery'].includes(key))fail('Unsupported reconstruction option: '+key);
  const result={iterations:7000,maxGaussians:500000,strategy:'mrnf',depthMode:'off',testEvery:split.testEvery,...options};
  if(!Number.isInteger(result.iterations)||result.iterations<1||result.iterations>7000||!Number.isInteger(result.maxGaussians)||result.maxGaussians<50000||result.maxGaussians>1500000||result.strategy!=='mrnf'||result.depthMode!=='off'||result.testEvery!==split.testEvery)fail('Options exceed the RGB profile or change its locked evaluation split');
  return result;
}
/** Create immutable inputs for reconstruct_v2; never execute the worker.
 * capture is the catalog record {id,name,path,...}; outDir and outDir+'.part'
 * must be absent and their parent must exist. Rejects changed source identity,
 * clocks, datasets and holdout seeds; owns/removes only its fresh staging dir.
 *
 * Returns {request,requestHash,requestPath,datasetDir}. requestHash is SHA256
 * of exact request.json UTF-8 bytes: recursively sorted object keys, original
 * array order, compact JSON and one trailing newline; no self-hash field.
 * dataset.inventory[].path is relative INSIDE the snapshot's dataset/.
 * request.dataset.frames[] stays in images.bin record order (unlike the
 * numeric inspector .frames). Source host path is not a worker dependency.
 *
 * optimization.json is a full RAW optimization dictionary, separately hashed
 * and embedded in trainer.optimizationConfig. The pinned checkpoint-derived
 * template receives explicit final save/evaluation steps for every 1..7000
 * budget. The literal argv excludes the executable and runs at snapshot root;
 * the worker resolves/probes the executable against profile identity. Legacy
 * PLY/.resume exports and current-fork .licht conversion are separate profiles.
 *
 * Installation is staging -> disk verification -> atomic rename; request,
 * config and input files are read-only. Consumers must still rehash before
 * use/history: permissions are not a substitute for byte identity. No .done,
 * training success, thermal/depth-supervision or metric accuracy is implied.
 */
export async function snapshotReconstructionRequest({capture,datasetDir,outDir,profileId,options={}}={}){
  if(!Object.hasOwn(PROFILES,profileId||'')||!PROFILES[profileId].available)fail('Unknown or unavailable reconstruction profile');
  if(typeof outDir!=='string'||!outDir)fail('A fresh output directory is required');
  outDir=path.resolve(outDir);const staging=outDir+'.part';let owned=false;
  if(fs.existsSync(outDir)||fs.existsSync(staging))fail('Snapshot output or staging already exists');
  const core=await auditPrepared(datasetDir),chosen=validatedOptions(options,core.dataset.evaluation),verified=await verifyCapture(capture,core);
  const template=PROFILES[profileId].optimizationTemplate,templateBytes=fs.readFileSync(contained(ROOT,template.path));
  if(sha(templateBytes)!==template.sha256)fail('Pinned optimization template changed');
  const optimizationConfig={...JSON.parse(templateBytes),iterations:chosen.iterations,max_cap:chosen.maxGaussians,eval_steps:[chosen.iterations],save_steps:[chosen.iterations],
    use_depth_loss:false,enable_eval:true,enable_save_eval_images:true,headless:true,strategy:'mrnf',undistort:true};
  const configBytes=canonical(optimizationConfig),optimizationConfigSha256=sha(configBytes);
  const inputs=[core.root,verified.file];if(inputs.some(p=>outDir===p||outDir.startsWith(p+path.sep)))fail('Snapshot output must not be inside its inputs');
  const beforeInventory=core.dataset.inventory,evidence=core.evidence;
  const originalMarkers=markers([core.root,...['images','meta','sparse','sparse/0'].map(d=>contained(core.root,d,true)),
    ...beforeInventory.map(f=>contained(core.root,f.path)),...evidence.map(e=>contained(core.parent,e.name)),verified.file,contained(ROOT,template.path)]);
  try{
    fs.mkdirSync(staging);owned=true;
    const destination=path.join(staging,'dataset');fs.mkdirSync(destination);
    for(const file of beforeInventory){const to=path.join(destination,...file.path.split('/'));fs.mkdirSync(path.dirname(to),{recursive:true});fs.copyFileSync(contained(core.root,file.path),to,fs.constants.COPYFILE_EXCL)}
    const disk=await coreDataset(destination);
    if(!equal(disk.dataset.inventory,beforeInventory))fail('Snapshot bytes differ from inspected dataset');
    const argv=['--headless','--undistort','--eval','--data-path','dataset','--output-path','artifacts/train','--output-name','scene','--iter',String(chosen.iterations),'--strategy','mrnf','--max-cap',String(chosen.maxGaussians),'--test-every',String(chosen.testEvery),'--resize_factor','1','--config','optimization.json'];
    const request={schema:'arachnid.reconstruction-request/v2',job_kind:'reconstruct_v2',state:'prepared',profileId,profile:PROFILES[profileId],source:verified.source,dataset:core.dataset,options:chosen,resources:{timeoutSeconds:1200},
      trainer:{profileId,binarySha256:PROFILES[profileId].executableSha256,argv,cwd:'.',executableFromPinnedProfile:true,terminalFormat:TERMINAL,finalSplatsPattern:'Final splats:\\s*(\\d+)',completionPattern:'Training completed in ([\\d.]+)s \\(avg ([\\d.]+) iter/s\\)',
        optimizationConfigPath:'optimization.json',optimizationConfigSha256,optimizationConfig,
        evaluationSchedule:{defaultSteps:[7000,30000],explicitFinalSteps:[chosen.iterations],requestedFinalEvaluation:true,missingEvaluation:'validation failure; never inferred'}},
      outputs:{splat:'artifacts/train/scene.ply',checkpoint:'artifacts/train/checkpoints/checkpoint.resume',metrics:'artifacts/train/metrics.csv',log:'artifacts/train.log',exportSemantics:EXPORT,mesh:null},
      depth:{enabled:false,status:'unavailable',reason:'Depth supervision is unavailable in this RGB V2.1 contract; audited legacy Pearson experiments are a separate profile.'},
      thermal:{enabled:false,status:'unavailable',reason:'Thermal registration/appearance has not been implemented or validated for this request.'}};
    const serialized=canonical(request),requestHash=sha(serialized),stagedRequest=path.join(staging,'request.json');
    fs.writeFileSync(path.join(staging,'optimization.json'),configBytes,{flag:'wx'});
    if(sha(fs.readFileSync(path.join(staging,'optimization.json')))!==optimizationConfigSha256)fail('Optimization config verification from disk failed');
    fs.writeFileSync(stagedRequest,serialized,{flag:'wx'});
    if(sha(fs.readFileSync(stagedRequest))!==requestHash||!equal(json(stagedRequest),request))fail('Request verification from disk failed');
    const snapshotMarkers=markers([staging,destination,...['images','meta','sparse','sparse/0'].map(d=>contained(destination,d,true)),
      ...beforeInventory.map(f=>contained(destination,f.path)),stagedRequest,path.join(staging,'optimization.json')]);
    if(!equal(await inventory(core.root),beforeInventory))fail('Dataset modified during snapshot');
    for(const e of evidence)if(!equal(await hashFile(contained(core.parent,e.name)),{bytes:e.bytes,sha256:e.sha256}))fail('Preparation audit changed during snapshot');
    if(stableStat(verified.file)!==verified.signature||!equal(await hashFile(verified.file),{bytes:verified.source.bytes,sha256:verified.source.sha256}))fail('Source modified during snapshot');
    checkMarkers(originalMarkers);checkMarkers(snapshotMarkers);
    // Read-only input files; the job root stays writable for worker artifacts.
    for(const f of beforeInventory)fs.chmodSync(path.join(destination,f.path),0o444);fs.chmodSync(stagedRequest,0o444);fs.chmodSync(path.join(staging,'optimization.json'),0o444);
    if(fs.existsSync(outDir))fail('Output appeared during snapshot');fs.renameSync(staging,outDir);owned=false;
    return {request:freeze(request),requestHash,requestPath:path.join(outDir,'request.json'),datasetDir:path.join(outDir,'dataset')};
  }catch(error){if(owned)fs.rmSync(staging,{recursive:true,force:true});throw error}
}
