// Capture -> LichtFeld boundary. Reuse the integrated front-end's COLMAP reader
// and contract checker; no second parser and no GPU success inferred from files.
import fs from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import {openRecording} from './weave.mjs';
import {decodeArachnidPayload} from './reader/scan-viewer.js';

export const FRONTEND = process.env.SPLAT_STUDIO_FRONTEND || '/Users/ben/work/splatstudio-build/orin-drone/splatstudio';
const {readImagesBin,readCamerasBin,readPoints3DBin} = await import(pathToFileURL(path.join(FRONTEND,'main/poses/colmap-bin.mjs')));
const {checkPosesContract} = await import(pathToFileURL(path.join(FRONTEND,'main/poses/contract.mjs')));
const readJSON = file => JSON.parse(fs.readFileSync(file,'utf8'));

export function topicRole({topic='',schema=''}) {
  if (/CameraInfo/i.test(schema) || /camera_info$/.test(topic)) return 'calibration';
  if (/PoseStamped|Odometry/.test(schema)) return 'pose';
  if (/DepthImage/.test(schema) || /depth/i.test(topic) && /Image/.test(schema)) return 'depth';
  if (/ThermalImage/.test(schema) || /thermal/i.test(topic) && /Image/.test(schema)) return 'thermal';
  if (/ColorImage/.test(schema) || /Image/.test(schema) && /color|rgb|image/i.test(topic)) return 'color';
  return 'other';
}

export function depthSample(d) {
  const {width:w,height:h,step=w*2,depth_scale_m:scale} = d || {};
  if (!Number.isInteger(w)||!Number.isInteger(h)||w<=0||h<=0||w*h>32e6||!Number.isInteger(step)||step<w*2) throw Error('Invalid depth dimensions or row stride');
  if (!['mono16','16UC1'].includes(d.encoding)||!(Number.isFinite(scale)&&scale>0)) throw Error('Depth encoding or metres-per-unit is unknown');
  const bytes=typeof d.data==='string'?Buffer.from(d.data,'base64'):Buffer.from(d.data||[]);
  if (bytes.length<step*(h-1)+w*2) throw Error('Truncated depth image');
  let valid=0,saturated=0,min=Infinity,max=0;
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    const q=d.is_bigendian?bytes.readUInt16BE(y*step+x*2):bytes.readUInt16LE(y*step+x*2);
    if(!q)continue;if(q===65535){saturated++;continue}valid++;min=Math.min(min,q*scale);max=Math.max(max,q*scale);
  }
  return {sampledFrames:1,pixels:w*h,validFraction:valid/(w*h),saturatedFraction:saturated/(w*h),minM:valid?min:null,maxM:valid?max:null,metresPerUnit:scale};
}

export function poseMotion(positions) {
  const good=positions.filter(p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite));
  if(!good.length)return {sampled:0,translationSpan:null,moving:false};
  const min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity];
  for(const p of good)p.forEach((v,i)=>{min[i]=Math.min(min[i],v);max[i]=Math.max(max[i],v)});
  const translationSpan=Math.hypot(...max.map((v,i)=>v-min[i]));
  return {sampled:good.length,translationSpan,moving:translationSpan>1e-6,units:'source units; scale not inferred'};
}

function sampleMetadata(d) {
  const keys=['frame_id','width','height','step','encoding','depth_scale_m','fx','fy','cx','cy','distortion_model','D','K'];
  return Object.fromEntries(keys.filter(k=>d?.[k]!==undefined).map(k=>[k,d[k]]));
}

export async function inspectCapture(file) {
  const source=await openRecording(file),topics=[];
  try {
    for(const c of source.reader.channelsById.values()){
      const schema=source.reader.schemasById.get(c.schemaId)?.name||'';
      const row={topic:c.topic,schema,count:Number(source.reader.statistics?.channelMessageCounts.get(c.id)||0n)};
      row.role=topicRole(row);
      if(row.count&&row.role!=='other'){
        const positions=[];
        try{
          let n=0;
          for await(const m of source.reader.readMessages({topics:[c.topic]})){
            const d=decodeArachnidPayload(schema,c.messageEncoding,m.data);
            if(!n){row.firstLogTimeNs=String(m.logTime);row.sample=sampleMetadata(d);if(row.role==='depth')row.depth=depthSample(d)}
            if(row.role!=='pose')break;
            const p=d?.translation||d?.pose?.position||d?.pose?.pose?.position;
            positions.push(p?[p.x,p.y,p.z]:[]);if(++n>=10000)break;
          }
          if(row.role==='pose'){row.motion=poseMotion(positions);row.motion.totalMessages=row.count;row.motion.complete=positions.length===row.count}
        }catch(error){row.issue=error.message}
      }
      topics.push(row);
    }
    return {schema:'arachnid.reconstruction-audit/v1',bytes:source.size,topics,
      depth:{status:'needs-registration-audit',reason:'Match sensor depth to the RGB camera and the undistorted pixels; one sampled depth frame is not a quality gate.'},
      thermal:{status:'needs-calibration',reason:'Require this capture rig’s intrinsics, RGB-to-thermal extrinsics, time offset and occlusion check. JPEG appearance is not radiometric temperature.'},
      trainer:{name:'LichtFeld-Studio',runtime:'CUDA',status:'not-dispatched'},
      stages:['decode + synchronize','poses + metric anchor','depth audit','LichtFeld train','thermal appearance','mesh + quality gates','viewer package']};
  }finally{await source.close()}
}

function contained(root,relative) {
  if(typeof relative!=='string'||!relative||path.isAbsolute(relative)||relative.includes('\\'))throw Error('Invalid dataset-relative path');
  const full=path.resolve(root,relative);
  if(!full.startsWith(path.resolve(root)+path.sep))throw Error('Dataset path escapes its root');
  const real=fs.realpathSync(full);
  if(!real.startsWith(fs.realpathSync(root)+path.sep))throw Error('Dataset symlink escapes its root');
  return full;
}

export function recoveredModel(recoveryDir) {
  const gate=readJSON(path.join(recoveryDir,'gate.json'));
  if(!gate.pass)throw Error('Pose recovery did not pass its gate');
  const model=path.join(recoveryDir,'sparse','0');
  const images=readImagesBin(path.join(model,'images.bin')).images;
  const cameras=readCamerasBin(path.join(model,'cameras.bin')).cameras;
  const points=readPoints3DBin(path.join(model,'points3D.bin')).points;
  const frames=readJSON(path.join(recoveryDir,'frames.json')).frames;
  if(!Array.isArray(frames)||new Set(frames.map(f=>f.name)).size!==frames.length)throw Error('Ambiguous recovery frame identities');
  const byName=new Map(frames.map(f=>[f.name,f])),ids=new Set(cameras.map(c=>c.cameraId));
  const meanReprojPx=points.reduce((sum,p)=>sum+p.error,0)/points.length;
  if(points.some(p=>p.error<0||!p.xyz.every(Number.isFinite)))throw Error('Invalid sparse geometry');
  if(images.length<8||images.length/frames.length<.9||points.length<30||!Number.isFinite(meanReprojPx)||meanReprojPx>1.5)throw Error('Recovered model no longer passes registration/reprojection gate');
  if(new Set(images.map(im=>im.name)).size!==images.length)throw Error('Duplicate COLMAP image names');
  for(const im of images){
    const f=byName.get(im.name);
    if(!f||!/^\d+$/.test(String(f.logTime))||!ids.has(im.cameraId)||![...im.qvec,...im.tvec].every(Number.isFinite)||Math.abs(Math.hypot(...im.qvec)-1)>1e-3)throw Error('COLMAP image has invalid pose, calibration or capture identity');
    if(!fs.statSync(contained(path.join(recoveryDir,'images'),im.name)).size)throw Error('Empty training image');
  }
  for(const c of cameras)if(!(c.width>0&&c.height>0&&c.params[0]>0&&c.params.every(Number.isFinite)))throw Error('Invalid camera intrinsics');
  return {images,cameras,frames:images.map(im=>byName.get(im.name)),points:points.length,meanReprojPx};
}

// This prepares a portable RGB baseline, not the depth/thermal production run.
// The request is intentionally not accepted by the legacy mesh queue.
export function baselineRequest(name,source,model,provenance) {
  const prov={pose_source:'colmap-tuned',scale_source:'none',...(provenance||{})};
  if(!/^[a-zA-Z0-9_-]+$/.test(name))throw Error('Invalid output name');
  return {schema:'arachnid.reconstruction-request/v1',job_kind:'reconstruct_v2',mode:'rgb-baseline',state:'prepared',
    source,trainer:{name:'LichtFeld-Studio',requiredRuntime:'CUDA',capabilityProbeRequired:true,
      sourceCommit:'02f40876803a2cfb78c9602be2dc05a4e433280f',
      argv:['--headless','--data-path','dataset','--output-path','artifacts/train','--iter','30000','--strategy','mrnf','--undistort','--eval'],
      checkpoint:'artifacts/train/project.licht'},
    exports:['ply','sog','spz','html'].map(format=>({format,argv:['convert','artifacts/train/project.licht',`artifacts/${name}.${format}`]})),
    poses:{registered:model.images.length,points:model.points,meanReprojPx:model.meanReprojPx,pose_source:prov.pose_source,scale_source:prov.scale_source},
    depth:{enabled:false,reason:'Sensor-to-RGB registration, matching undistortion and all-frame depth quality gates are pending.'},
    thermal:{enabled:false,reason:'Rig calibration and visibility-tested appearance projection are pending.'},
    output:{splat:'artifacts/'+name+'.ply',viewer:'artifacts/'+name+'.html',viewerFormats:['PLY','SOG','SPZ'],mesh:null},
    acceptance:['Pinned trainer build and supported flags','Exit zero and parsed finite Gaussian artifact','Final held-out RGB quality and same-run checkpoint evidence','Depth geometry gate for depth-supervised production mode','Metric scale before measured mesh export','Thermal coverage and reprojection report before THERMAL is enabled'],
    dispatch:{enabled:false,reason:'Prepare only. A CUDA worker must advertise reconstruct_v2 and pass its capability probe.'}};
}

export function prepareRecoveredDataset({recoveryDir,outDir,source,mode,provenance}) {
  const prov={pose_source:'colmap-tuned',scale_source:'none',...(provenance||{})};
  if(mode!=='rgb-baseline')throw Error('Only the explicit RGB baseline is implemented; depth + thermal needs calibration first');
  const model=recoveredModel(recoveryDir);
  if(fs.existsSync(outDir)||fs.existsSync(outDir+'.part'))throw Error('Output already exists; choose a fresh run directory');
  const staging=outDir+'.part',dataset=path.join(staging,'dataset'),inventory=[];
  try{
    fs.mkdirSync(path.join(dataset,'sparse','0'),{recursive:true});fs.mkdirSync(path.join(dataset,'images'));fs.mkdirSync(path.join(dataset,'meta'));
    function copy(from,rel){const to=path.join(dataset,rel);fs.mkdirSync(path.dirname(to),{recursive:true});fs.copyFileSync(from,to,fs.constants.COPYFILE_EXCL);const bytes=fs.readFileSync(to);inventory.push({path:'dataset/'+rel,bytes:bytes.length,sha256:createHash('sha256').update(bytes).digest('hex')})}
    for(const name of ['cameras.bin','images.bin','points3D.bin'])copy(contained(path.join(recoveryDir,'sparse','0'),name),'sparse/0/'+name);
    for(const im of model.images)copy(contained(path.join(recoveryDir,'images'),im.name),'images/'+im.name);
    fs.writeFileSync(path.join(dataset,'meta','geo.json'),JSON.stringify({enu_origin_llh:null,T_enu_from_model:null,scale_source:prov.scale_source,gps_sigma_m:null},null,2));
    fs.writeFileSync(path.join(dataset,'meta','frames.json'),JSON.stringify({source,frames:model.frames.map(f=>({...f,timestamp_ns:f.logTime,timestamp:Number(BigInt(f.logTime))/1e9,pose_source:prov.pose_source,a:null,b:null}))},null,2));
    const checked=checkPosesContract(dataset);
    if(!checked.conformant)throw Error(checked.problems.join('; '));
    const request=baselineRequest('scene',source,model,prov);
    fs.writeFileSync(path.join(staging,'request.json'),JSON.stringify(request,null,2));
    fs.writeFileSync(path.join(staging,'preparation.json'),JSON.stringify({state:'prepared',contract:checked,inventory,notes:['No training ran and no .train.done was written.','Relative COLMAP scale: no metric mesh or georeference claim.']},null,2));
    fs.renameSync(staging,outDir);
    return {state:'prepared',outDir,dataset:path.join(outDir,'dataset'),requestPath:path.join(outDir,'request.json'),request,contract:checked,files:inventory.length};
  }catch(error){fs.rmSync(staging,{recursive:true,force:true});throw error}
}
