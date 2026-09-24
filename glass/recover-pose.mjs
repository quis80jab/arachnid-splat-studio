import fs from 'node:fs';
import {spawn} from 'node:child_process';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {createRequire} from 'node:module';
import {APP} from './weave.mjs';
import {openRecoverySource,recoveryImage} from './recovery-inputs.mjs';
import {runDepthCommand} from './depth-pipeline.mjs';
const {readImagesBin,cameraCenter,cameraQuaternion}=await import(pathToFileURL(path.join(APP,'lib/colmap-bin.mjs')));
const {verifyMcap}=await import(pathToFileURL(path.join(APP,'lib/assembler.mjs')));
const {McapWriter}=createRequire(path.join(APP,'package.json'))('@mcap/core');

export const MAX_RECOVERY_FRAMES=400;
// Adaptive uniform sampling across the whole capture. The ceiling is raised
// from 120 so denser reconstructions are possible; more frames = slower COLMAP
// but better geometry. Default stays 32 when no limit is given.
export function sampleIndices(count,limit,max=MAX_RECOVERY_FRAMES){
  if(!Number.isInteger(count)||count<8)throw Error('At least eight color frames are needed for pose recovery');
  const n=Math.min(count,Math.max(8,Math.min(max,Math.round(limit)||32)));
  return new Set(Array.from({length:n},(_,i)=>Math.round(i*(count-1)/(n-1))));
}
export function recoveryGate({extracted,registered,meanReprojPx,points}){
  const pass=registered>=8&&registered/extracted>=.9&&Number.isFinite(meanReprojPx)&&meanReprojPx<=1.5&&points>=30;
  return {pass,registered,extracted,registeredFrac:registered/extracted,meanReprojPx,points,
    reason:`${registered}/${extracted} frames registered · ${meanReprojPx?.toFixed(3)??'unknown'} px reprojection · ${points} points`,
    thresholds:{minRegisteredFrac:.9,maxMeanReprojPx:1.5,minPoints:30},scale_source:'none'};
}
async function command(bin,args,{dir,stage,onProgress,input,signal}){
  signal?.throwIfAborted();onProgress({stage});
  try{
    const result=await runDepthCommand(bin,args,{cwd:dir,signal,input,timeoutMs:12*60*1000});
    fs.appendFileSync(path.join(dir,stage+'.log'),result.tail+'\n');return result.tail;
  }catch(error){
    fs.appendFileSync(path.join(dir,stage+'.log'),error.message+'\n');
    if(signal?.aborted)throw Error('Dataset preparation cancelled');
    throw Error(`${stage}: ${error.message}`);
  }
}
function pointsMetric(file){
  const b=fs.readFileSync(file);let off=8,sum=0;const n=Number(b.readBigUInt64LE(0));if(!n||n>5000000)throw Error('No usable sparse geometry');
  for(let i=0;i<n;i++){if(off+51>b.length)throw Error('Truncated sparse points');const error=b.readDoubleLE(off+35),track=Number(b.readBigUInt64LE(off+43));if(!Number.isFinite(error))throw Error('Invalid reprojection error');sum+=error;off+=51+track*8;if(off>b.length)throw Error('Truncated point tracks')}
  return {points:n,meanReprojPx:sum/n};
}
// Frame choice: the capture is split into one window per requested frame and
// the sharpest of up to eight evenly spaced candidates in each window is used.
// Handheld captures blur during fast turns; a fixed stride lands on those
// frames and breaks the chain of overlapping views COLMAP needs.
export const MAX_CANDIDATES_PER_FRAME=8;
// A window whose best frame has no contrast (e.g. the white frames while
// auto-exposure settles) has no scene content and cannot carry a pose.
export const BLANK_CONTRAST=6;
export function sampleWindows(count,limit,max=MAX_RECOVERY_FRAMES,perWindow=MAX_CANDIDATES_PER_FRAME){
  const n=sampleIndices(count,limit,max).size;
  return Array.from({length:n},(_,i)=>{
    const start=Math.floor(i*count/n),end=Math.floor((i+1)*count/n),k=Math.min(perWindow,end-start);
    return {start,end,candidates:[...new Set(Array.from({length:k},(_,j)=>start+Math.floor(j*(end-start)/k)))]};
  });
}
// Contrast (grey standard deviation) and sharpness (variance of the 4-neighbour
// Laplacian) of an 8-bit grey thumbnail.
export function frameQuality(gray,width,height){
  let sum=0,sq=0;for(let i=0;i<gray.length;i++){sum+=gray[i];sq+=gray[i]*gray[i]}
  const mean=sum/gray.length,contrast=Math.sqrt(Math.max(0,sq/gray.length-mean*mean));
  let ls=0,lq=0,n=0;
  for(let y=1;y<height-1;y++)for(let x=1;x<width-1;x++){const i=y*width+x,l=gray[i-1]+gray[i+1]+gray[i-width]+gray[i+width]-4*gray[i];ls+=l;lq+=l*l;n++}
  const lm=n?ls/n:0;return {contrast,sharpness:n?lq/n-lm*lm:0};
}
const THUMB=320;
function rawThumbnail(packed){
  const {width,height,channels,input}=packed,f=Math.max(1,Math.ceil(width/THUMB)),w=Math.floor(width/f),h=Math.floor(height/f),out=new Float64Array(w*h);
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){let v=0;
    for(let dy=0;dy<f;dy++){let o=((y*f+dy)*width+x*f)*channels;for(let dx=0;dx<f;dx++,o+=channels)v+=channels>=3?(input[o]+2*input[o+1]+input[o+2])/4:input[o]}
    out[y*w+x]=v/(f*f)}
  return {gray:out,width:w,height:h};
}
function compressedThumbnail(packed,ffmpeg,signal){
  const w=Math.min(THUMB,packed.width),h=Math.max(2,Math.round(packed.height*w/packed.width/2)*2);
  return new Promise((resolve,reject)=>{
    const child=spawn(ffmpeg,['-v','error',...packed.args,'-frames:v','1','-vf',`scale=${w}:${h}:flags=area,format=gray`,'-f','rawvideo','pipe:1'],{stdio:['pipe','pipe','pipe'],signal,timeout:60_000});
    const chunks=[];let err='';child.stdout.on('data',c=>chunks.push(c));child.stderr.on('data',c=>{err=(err+c).slice(-2000)});
    child.on('error',reject);child.stdin.on('error',()=>{});
    child.on('close',code=>{const b=Buffer.concat(chunks);if(code!==0||b.length<w*h)return reject(Error('Could not score frame sharpness: '+(err.trim()||'ffmpeg exit '+code)));resolve({gray:b.subarray(0,w*h),width:w,height:h})});
    child.stdin.end(packed.input);
  });
}
async function scoreFrame(packed,ffmpeg,signal){
  const t=packed.channels?rawThumbnail(packed):await compressedThumbnail(packed,ffmpeg,signal);
  return frameQuality(t.gray,t.width,t.height);
}
// Recorded calibration. Known pinhole intrinsics stay fixed. When the camera
// also records lens distortion (RealSense colour: "Inverse Brown Conrady",
// which is not an OpenCV model), fx/fy/cx/cy stay fixed and COLMAP fits the
// OpenCV distortion from zero instead of guessing a focal length.
export function cameraSetup(camera,width,height){
  const known=camera&&[camera.fx,camera.fy,camera.cx,camera.cy].every(Number.isFinite)&&camera.fx>0&&camera.fy>0&&camera.width===width&&camera.height===height;
  if(!known)return {model:'SIMPLE_RADIAL',source:'estimated',args:['--ImageReader.camera_model','SIMPLE_RADIAL'],refine:{focal:1,principal:0,extra:1}};
  const k=[camera.fx,camera.fy,camera.cx,camera.cy],pinhole=camera.distortion_model==='none'||(Array.isArray(camera.D)&&camera.D.length>0&&camera.D.every(v=>v===0));
  if(pinhole)return {model:'PINHOLE',source:'recorded',args:['--ImageReader.camera_model','PINHOLE','--ImageReader.camera_params',k.join(',')],refine:{focal:0,principal:0,extra:0}};
  return {model:'OPENCV',source:'recorded intrinsics · fitted distortion',args:['--ImageReader.camera_model','OPENCV','--ImageReader.camera_params',[...k,0,0,0,0].join(',')],refine:{focal:0,principal:0,extra:1}};
}
function listModels(root){
  if(!fs.existsSync(root))return [];
  return fs.readdirSync(root).filter(n=>fs.existsSync(path.join(root,n,'images.bin'))).map(n=>{
    const dir=path.join(root,n);try{return {dir,registered:readImagesBin(path.join(dir,'images.bin')).count,...pointsMetric(path.join(dir,'points3D.bin'))}}catch(error){return null}
  }).filter(Boolean).sort((a,b)=>b.registered-a.registered||b.points-a.points);
}
// What the person can do next when coverage fails. Only options this
// recording actually supports are offered.
export function recoveryAdvice({gate,count,requested,fragments=[],poseTopics=[]}){
  const notes=[];
  if(fragments.length>1)notes.push(`COLMAP split the capture into ${fragments.length} unconnected pieces (${fragments.map(f=>f.registered).join(' + ')} frames); only the largest is checked`);
  if(gate.registered/gate.extracted<.9){
    const next=Math.min(MAX_RECOVERY_FRAMES,count,Math.max(requested*2,requested+32));
    if(next>requested)notes.push(`Retry with ${next} frames: denser sampling keeps fast camera turns overlapping`);
    else notes.push('Every usable frame was already sampled; recapture with slower turns and more overlap');
  }
  notes.push(poseTopics.length?`This recording also has recorded poses (${poseTopics.slice(0,3).join(', ')}): prepare from those poses instead`:'This recording has no recorded pose topic, so there is no recorded-pose fallback');
  return notes.join('. ')+'.';
}
export async function recoverPose({file,kind=path.extname(file).toLowerCase()==='.bag'?'bag':'mcap',topic,dir,maxFrames=32,onProgress=()=>{},signal}){
  signal?.throwIfAborted();
  fs.mkdirSync(path.join(dir,'images'),{recursive:true});fs.mkdirSync(path.join(dir,'sparse'),{recursive:true});
  const source=await openRecoverySource({file,kind,topic,signal}),manifest=[];const camera=source.camera,poseTopics=source.poseTopics||[];
  const ffmpeg=process.env.FFMPEG_BIN||'/opt/homebrew/bin/ffmpeg',colmap=process.env.COLMAP_BIN||'/opt/homebrew/bin/colmap';
  let windows,sampling;
  try{
    windows=sampleWindows(source.count,maxFrames);
    const owner=new Map();windows.forEach((w,i)=>w.candidates.forEach(o=>owner.set(o,i)));
    const ordinals=new Set([...owner.keys()].sort((a,b)=>a-b)),skippedBlank=[];let scored=0,current=-1,best=null;
    const emit=async()=>{
      if(!best)return;const {packed,identity,quality}=best;best=null;
      if(quality.contrast<BLANK_CONTRAST){skippedBlank.push(identity.sourceOrdinal);return}
      const name=String(manifest.length+1).padStart(4,'0')+'.jpg',out=path.join(dir,'images',name);
      if(manifest.length&&(packed.width!==manifest[0].width||packed.height!==manifest[0].height))throw Error('Color dimensions change within this topic; prepare one fixed camera stream');
      await command(ffmpeg,['-y','-v','error',...packed.args,'-frames:v','1','-threads','2','-q:v','3',out],{dir,stage:'extract',signal,onProgress:()=>{},input:packed.input});
      manifest.push({name,...identity,width:packed.width,height:packed.height,sourceColorPayloadSha256:packed.sourceColorPayloadSha256});
    };
    for await(const {decoded,...identity} of source.selected(ordinals)){
      signal?.throwIfAborted();
      const w=owner.get(identity.sourceOrdinal);if(w!==current){await emit();current=w}
      const packed=recoveryImage(decoded),quality=await scoreFrame(packed,ffmpeg,signal);scored++;
      if(!best||quality.sharpness>best.quality.sharpness)best={packed,identity,quality};
      if(scored%8===0)onProgress({stage:`Choosing the sharpest color frames ${Math.min(w+1,windows.length)}/${windows.length}`});
    }
    await emit();
    sampling={method:'sharpest-of-window',requested:windows.length,candidatesScored:scored,maxCandidatesPerFrame:MAX_CANDIDATES_PER_FRAME,skippedBlank,extracted:manifest.length};
  }finally{await source.close()}
  if(manifest.length<8)throw Error(`Not enough usable color frames (${manifest.length} of ${windows.length}; ${sampling?.skippedBlank.length??0} blank)`);
  fs.writeFileSync(path.join(dir,'frames.json'),JSON.stringify({source:file,topic,sampling,frames:manifest},null,2));
  const db=path.join(dir,'database.db'),images=path.join(dir,'images'),sparse=path.join(dir,'sparse');
  const cam=cameraSetup(camera,manifest[0].width,manifest[0].height);
  await command(colmap,['feature_extractor','--database_path',db,'--image_path',images,'--ImageReader.single_camera','1',...cam.args,'--FeatureExtraction.use_gpu','0','--FeatureExtraction.num_threads','2','--FeatureExtraction.max_image_size','1280','--SiftExtraction.max_num_features','8192','--SiftExtraction.peak_threshold','0.004'],{dir,stage:'features',onProgress,signal});
  await command(colmap,['sequential_matcher','--database_path',db,'--FeatureMatching.use_gpu','0','--FeatureMatching.num_threads','2','--SequentialMatching.num_threads','2','--SequentialMatching.overlap','10'],{dir,stage:'matching',onProgress,signal});
  // Global SfM first: it solves all rotations, then positions, from the whole
  // view graph at once, so one weak link (a whip pan) does not end the model
  // the way it ends incremental registration. Incremental mapping (the
  // previous behaviour, now keeping every piece) is the fallback.
  const attempts=[];
  const evaluate=(mapper,root)=>{const models=listModels(root),top=models[0];const gate=top?recoveryGate({extracted:manifest.length,registered:top.registered,meanReprojPx:top.meanReprojPx,points:top.points}):null;const a={mapper,models,top,gate};attempts.push(a);return a};
  let chosen=null;
  try{
    const root=path.join(dir,'sparse-global');fs.mkdirSync(root,{recursive:true});
    await command(colmap,['global_mapper','--database_path',db,'--image_path',images,'--output_path',root,'--GlobalMapper.num_threads','2','--GlobalMapper.gp_use_gpu','0','--GlobalMapper.ba_refine_focal_length',String(cam.refine.focal),'--GlobalMapper.ba_refine_principal_point',String(cam.refine.principal),'--GlobalMapper.ba_refine_extra_params',String(cam.refine.extra)],{dir,stage:'reconstruction',onProgress:()=>onProgress({stage:'reconstruction · global SfM'}),signal});
    const a=evaluate('global',root);if(a.gate?.pass)chosen=a;
  }catch(error){if(signal?.aborted)throw error;attempts.push({mapper:'global',error:error.message,models:[]})}
  signal?.throwIfAborted();
  if(!chosen){
    const root=path.join(dir,'sparse-incremental');fs.mkdirSync(root,{recursive:true});
    // Reuse the proven low-parallax initialization from slam_aerial.sh. No GPS is invented.
    await command(colmap,['mapper','--database_path',db,'--image_path',images,'--output_path',root,'--Mapper.num_threads','2','--Mapper.multiple_models','1','--Mapper.init_min_tri_angle','2','--Mapper.init_min_num_inliers','30','--Mapper.abs_pose_min_num_inliers','12','--Mapper.filter_min_tri_angle','0.5','--Mapper.min_model_size','8','--Mapper.max_runtime_seconds',String(Math.min(3600,Math.max(600,Math.round(manifest.length*12)))),'--Mapper.ba_refine_focal_length',String(cam.refine.focal),'--Mapper.ba_refine_principal_point',String(cam.refine.principal),'--Mapper.ba_refine_extra_params',String(cam.refine.extra)],{dir,stage:'reconstruction',onProgress:()=>onProgress({stage:'reconstruction · incremental SfM'}),signal});
    const a=evaluate('incremental',root);if(a.gate?.pass)chosen=a;
  }
  signal?.throwIfAborted();
  const withModel=attempts.filter(a=>a.top),report=chosen||withModel.sort((a,b)=>b.top.registered-a.top.registered)[0];
  const summary=attempts.map(a=>({mapper:a.mapper,error:a.error,models:a.models.map(m=>({registered:m.registered,points:m.points,meanReprojPx:m.meanReprojPx}))}));
  if(!report)throw Error('COLMAP could not recover a connected model. '+recoveryAdvice({gate:{registered:0,extracted:manifest.length},count:source.count,requested:windows.length,poseTopics}));
  // The checked model is installed as sparse/0, which is what dataset preparation reads.
  if(chosen)fs.renameSync(chosen.top.dir,path.join(sparse,'0'));
  const gate={...report.gate,mapper:report.mapper,fragments:report.models.length,camera:{model:cam.model,source:cam.source,calibrationTopic:camera?.topic??null},sampling,attempts:summary};
  fs.writeFileSync(path.join(dir,'gate.json'),JSON.stringify(gate,null,2));
  if(!gate.pass)throw Error('Pose recovery gate failed: '+gate.reason+'. '+recoveryAdvice({gate,count:source.count,requested:windows.length,fragments:report.models,poseTopics}));
  const model=path.join(sparse,'0'),parsed=readImagesBin(path.join(model,'images.bin'));
  const byName=new Map(manifest.map(f=>[f.name,f]));const poses=parsed.images.map(im=>{const f=byName.get(im.name);if(!f)throw Error('COLMAP image has no capture timestamp');return {...f,translation:cameraCenter(im),rotation:cameraQuaternion(im)}}).sort((a,b)=>BigInt(a.logTime)<BigInt(b.logTime)?-1:BigInt(a.logTime)>BigInt(b.logTime)?1:0);
  onProgress({stage:'Writing recovered pose topic'});
  const out=path.join(dir,'recovered-poses.mcap'),temporary=out+'.part',fd=fs.openSync(temporary,'wx');let position=0n;
  try{
    const writer=new McapWriter({writable:{position:()=>position,write:async data=>{let offset=0;while(offset<data.length){const n=fs.writeSync(fd,data,offset,data.length-offset,Number(position));offset+=n;position+=BigInt(n)}}},useStatistics:true,useChunks:true,useChunkIndex:true,useMessageIndex:true,useSummaryOffsets:true});
    await writer.start({profile:'arachnid',library:'splat-studio/colmap-recovery'});
    const schemaId=await writer.registerSchema({name:'arachnid.geometry.PoseStamped',encoding:'jsonschema',data:Buffer.from(JSON.stringify({type:'object',properties:{translation:{type:'object'},rotation:{type:'object'},frame_id:{type:'string'},scale_source:{type:'string'}}}))});
    const channelId=await writer.registerChannel({topic:'/arachnid/pose_refined',schemaId,messageEncoding:'json',metadata:new Map([['pose_source','colmap'],['scale_source','none'],['source_topic',topic]])});
    for(const p of poses){signal?.throwIfAborted();const [x,y,z]=p.translation,[qx,qy,qz,qw]=p.rotation;await writer.addMessage({channelId,logTime:BigInt(p.logTime),publishTime:BigInt(p.publishTime),sequence:p.sequence,data:Buffer.from(JSON.stringify({frame_id:'colmap_model',pose_source:'colmap',scale_source:'none',timestamp_ns:p.logTime,source_frame:p.name,translation:{x,y,z},rotation:{x:qx,y:qy,z:qz,w:qw}}))})}
    await writer.addMetadata({name:'arachnid.pose_recovery',metadata:new Map([['source_topic',topic],['scale_source','none'],['gate',JSON.stringify(gate)]])});await writer.end();
  }finally{fs.closeSync(fd)}
  const verified=await verifyMcap(temporary,{expect:[{topic:'/arachnid/pose_refined',count:poses.length}]});if(!verified.ok)throw Error(verified.issues.join('; '));signal?.throwIfAborted();fs.renameSync(temporary,out);
  return {out,gate,verified,messages:poses.length,scale_source:'none',track:{local:true,units:'model units',origin:null,source:'COLMAP · recovered camera poses',altitudeModel:'Relative reconstruction · scale and GPS are unanchored',frames:poses.map(p=>({name:p.name,t:Number(BigInt(p.logTime))/1e9,enu:p.translation,q:p.rotation}))}};
}
