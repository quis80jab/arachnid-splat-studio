import fs from 'node:fs';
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
export async function recoverPose({file,kind=path.extname(file).toLowerCase()==='.bag'?'bag':'mcap',topic,dir,maxFrames=32,onProgress=()=>{},signal}){
  signal?.throwIfAborted();
  fs.mkdirSync(path.join(dir,'images'),{recursive:true});fs.mkdirSync(path.join(dir,'sparse'),{recursive:true});
  const source=await openRecoverySource({file,kind,topic,signal}),manifest=[];const camera=source.camera;
  const ffmpeg=process.env.FFMPEG_BIN||'/opt/homebrew/bin/ffmpeg',colmap=process.env.COLMAP_BIN||'/opt/homebrew/bin/colmap';
  try{
    const selected=sampleIndices(source.count,maxFrames);
    for await(const {decoded,...identity} of source.selected(selected)){
      signal?.throwIfAborted();
      const packed=recoveryImage(decoded),name=String(manifest.length+1).padStart(4,'0')+'.jpg',out=path.join(dir,'images',name);
      if(manifest.length&&(packed.width!==manifest[0].width||packed.height!==manifest[0].height))throw Error('Color dimensions change within this topic; prepare one fixed camera stream');
      await command(ffmpeg,['-y','-v','error',...packed.args,'-frames:v','1','-threads','2','-q:v','3',out],{dir,stage:'extract',signal,onProgress:()=>onProgress({stage:`Extracting color frames ${manifest.length+1}/${selected.size}`}),input:packed.input});
      manifest.push({name,...identity,width:packed.width,height:packed.height,sourceColorPayloadSha256:packed.sourceColorPayloadSha256});
    }
  }finally{await source.close()}
  if(manifest.length<8)throw Error('Not enough decoded color frames');
  fs.writeFileSync(path.join(dir,'frames.json'),JSON.stringify({source:file,topic,frames:manifest},null,2));
  const db=path.join(dir,'database.db'),images=path.join(dir,'images'),sparse=path.join(dir,'sparse');
  const known=camera&&[camera.fx,camera.fy,camera.cx,camera.cy].every(Number.isFinite)&&camera.width===manifest[0].width&&camera.height===manifest[0].height&&camera.distortion_model==='none';
  const cameraArgs=known?['--ImageReader.camera_model','PINHOLE','--ImageReader.camera_params',[camera.fx,camera.fy,camera.cx,camera.cy].join(',')]:['--ImageReader.camera_model','SIMPLE_RADIAL'];
  await command(colmap,['feature_extractor','--database_path',db,'--image_path',images,'--ImageReader.single_camera','1',...cameraArgs,'--FeatureExtraction.use_gpu','0','--FeatureExtraction.num_threads','2','--FeatureExtraction.max_image_size','1280','--SiftExtraction.max_num_features','8192','--SiftExtraction.peak_threshold','0.004'],{dir,stage:'features',onProgress,signal});
  await command(colmap,['sequential_matcher','--database_path',db,'--FeatureMatching.use_gpu','0','--FeatureMatching.num_threads','2','--SequentialMatching.num_threads','2','--SequentialMatching.overlap','10'],{dir,stage:'matching',onProgress,signal});
  // Reuse the proven low-parallax initialization from slam_aerial.sh. No GPS is invented.
  await command(colmap,['mapper','--database_path',db,'--image_path',images,'--output_path',sparse,'--Mapper.num_threads','2','--Mapper.multiple_models','0','--Mapper.init_min_tri_angle','2','--Mapper.init_min_num_inliers','30','--Mapper.abs_pose_min_num_inliers','12','--Mapper.filter_min_tri_angle','0.5','--Mapper.min_model_size','8','--Mapper.max_runtime_seconds',String(Math.min(3600,Math.max(600,Math.round(manifest.length*12)))),...(known?['--Mapper.ba_refine_focal_length','0','--Mapper.ba_refine_extra_params','0']:[])],{dir,stage:'reconstruction',onProgress,signal});
  signal?.throwIfAborted();
  const models=fs.readdirSync(sparse).filter(n=>fs.existsSync(path.join(sparse,n,'images.bin')));
  if(models.length!==1)throw Error('COLMAP could not recover one connected model. More camera movement or overlapping frames are needed.');
  const model=path.join(sparse,models[0]),parsed=readImagesBin(path.join(model,'images.bin')),metric=pointsMetric(path.join(model,'points3D.bin'));
  const gate=recoveryGate({extracted:manifest.length,registered:parsed.count,...metric});fs.writeFileSync(path.join(dir,'gate.json'),JSON.stringify(gate,null,2));
  if(!gate.pass)throw Error('Pose recovery gate failed: '+gate.reason);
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
