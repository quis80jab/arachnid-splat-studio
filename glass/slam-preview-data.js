import {pointCloudDepthOptions} from './depth-colormap.js';
import {ScanViewer, IndexedMcapSource, decodeJpegToRGB, decodeTransform} from './reader/scan-viewer.js';
import {BagSource} from './bag-source.js';
import {indexedMessage, decodeMessage, nearestTimelineIndex} from './review-data.js';
import {decodePreviewPixels} from './preview-pixels.js';
import {sanitizePoseTrack,poseAt} from './pose-sanitize.js';
import {estimateScaleFromDepth} from './pose-scale.js';
import {rotateIntrinsics,rotateRaster,getSourceRotation,normalizeRotation,cameraUnrollQuat} from './source-rotation.js';

// Per-source rotation (Studio source details / auto-detect): rotate depth + colour rasters and the
// intrinsics together so back-projection stays unskewed (source-rotation.js).
function rotateDepthFrame(depth,deg){if(!deg)return depth;const r=rotateRaster(depth.data,depth.width,depth.height,2,deg);return {...depth,data:r.data,width:r.width,height:r.height,step:r.width*2}}
function rotateColorFrame(color,deg){if(!deg||!color?.rgb)return color;const r=rotateRaster(color.rgb,color.width,color.height,3,deg);return {...color,rgb:r.data,width:r.width,height:r.height}}
// Rotated rasters roll the camera; compose the pose so world points (and the map) do not move.
function unrollPose(p,deg){if(!deg||!p)return p;const q=quatMul([p.qx,p.qy,p.qz,p.qw],cameraUnrollQuat(deg));return {...p,qx:q[0],qy:q[1],qz:q[2],qw:q[3]}}
function rotationFor(captureId,explicit){if(explicit!=null)return normalizeRotation(explicit);try{return getSourceRotation(captureId)??0}catch{return 0}}

const bytes = data => typeof data === 'string' ? Uint8Array.from(atob(data), c=>c.charCodeAt(0))
  : data instanceof Uint8Array ? data : new Uint8Array(data || []);

function imageFamily(topic,kind) {
  // Native librealsense depth/color use different sensor indices within one
  // device. Otherwise require explicit sibling depth and color/rgb streams in
  // the exact same namespace. An arbitrary common ancestor is not a pairing.
  const native=/^(\/device_\d+)\/sensor_\d+\/(Depth|Color)_\d+\/image\/data$/.exec(topic);
  if(native)return native[2]===(kind==='depth'?'Depth':'Color')?'native:'+native[1]:null;
  const stem=topic.replace(/\/(?:image\/data|image_rect_raw|image_rect|image_raw|image|data)$/,'');
  const sibling=/^(\/.*)\/(depth|color|rgb)$/.exec(stem);
  return sibling&&sibling[1]!=='/'&&(kind==='depth'?sibling[2]==='depth':sibling[2]!=='depth')?'camera:'+sibling[1]:null;
}

export function previewChannels(source, preferredTopic) {
  const channels = [...source.channels].map(([id, c])=>({id,...c,schema:source.schemas.get(c.schemaId)?.name || ''}));
  const image = c=>/Image$/.test(c.schema) && !/camera_info|metadata|confidence/i.test(c.topic);
  const depths = channels.filter(c=>image(c) && /depth/i.test(c.topic+c.schema));
  const depth = depths.find(c=>c.topic===preferredTopic) || depths[0];
  if(!depth) throw Error('No measured depth topic. Connect a depth topic or recover geometry before SLAM preview.');
  const infos=channels.filter(c=>/CameraInfo$/.test(c.schema));
  const stem=depth.topic.replace(/\/(?:image\/data|image_rect_raw|image_rect|image_raw|image|data)$/,'');
  // Supported stream-local contracts: ROS camera_info and librealsense
  // info/camera_info. A sibling/descendant camera or equal dimensions are not
  // evidence of calibration identity. Duplicate associations are ambiguous.
  const matches=infos.filter(c=>c.topic===stem+'/camera_info'||c.topic===stem+'/info/camera_info');
  if(matches.length!==1)throw Error(matches.length?'Ambiguous depth CameraInfo for this stream':'No matching depth CameraInfo; calibration cannot be invented.');
  const info=matches[0];
  const colors=channels.filter(c=>image(c) && !/depth|thermal|infrared|\/ir\b/i.test(c.topic+c.schema));
  const family=imageFamily(depth.topic,'depth');
  const sameFamily=family?colors.filter(c=>imageFamily(c.topic,'color')===family):[];
  // Never color camera B's geometry with camera A's image, or choose between
  // multiple RGB streams by registration order. Unknown/ambiguous => heatmap.
  const color=sameFamily.length===1?sameFamily[0]:undefined;
  const poses=channels.filter(c=>/PoseStamped$|geometry_msgs\/(?:msg\/)?Transform$/.test(c.schema) && /pose/i.test(c.topic));
  return {depth,info,color,pose:poses.find(c=>/refined/.test(c.topic))||poses[0]};
}

// ScanViewer deprojection consumes tightly packed LE Z16. Preserve the source
// stride/endian/scale here instead of letting padding become phantom geometry.
export function normalizeDepth(d) {
  const {width:w,height:h}=d, encoding=d.encoding||'mono16';
  if(!Number.isSafeInteger(w)||!Number.isSafeInteger(h)||w<1||h<1||w*h>32_000_000)throw Error('Invalid depth dimensions');
  if(!['mono16','16UC1','z16','Z16'].includes(encoding))throw Error(`SLAM requires measured Z16 depth; ${encoding} is not a validated metric depth source.`);
  const raw=bytes(d.data), step=d.step||w*2;
  if(!Number.isSafeInteger(step)||step<w*2||raw.length<(h-1)*step+w*2)throw Error('Incomplete depth rows');
  const out=new Uint8Array(w*h*2), be=Boolean(d.is_bigendian||d.isBigEndian);
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){const a=y*step+x*2,b=(y*w+x)*2;out[b]=raw[a+(be?1:0)];out[b+1]=raw[a+(be?0:1)];}
  const scale=d.depth_scale_m??d.depthScaleM??0.001;
  if(!Number.isFinite(scale)||scale<=0)throw Error('Invalid recorded depth scale');
  return {...d,data:out,step:w*2,depthScaleM:scale};
}

export function previewPose(d,timeMs) {
  if(!d||typeof d!=='object')return null;
  // Accept every recorded pose shape: arachnid PoseStamped (translation/rotation), geometry_msgs
  // Transform decoded flat (tx..qw), ROS Pose/PoseStamped/Odometry (position/orientation, nested
  // under pose / pose.pose / transform). Mirrors recorded-pose-recovery.decodeJsonPose.
  const t=d.translation??d.position??d.transform?.translation??d.pose?.position??d.pose?.pose?.position;
  const q=d.rotation??d.orientation??d.transform?.rotation??d.pose?.orientation??d.pose?.pose?.orientation;
  const p=t&&q?{tx:t.x,ty:t.y,tz:t.z,qx:q.x,qy:q.y,qz:q.z,qw:q.w,timeMs}:{...d,timeMs};
  if(!['tx','ty','tz','qx','qy','qz','qw','timeMs'].every(k=>Number.isFinite(p[k])))return null;
  const norm=Math.hypot(p.qx,p.qy,p.qz,p.qw);
  if(Math.abs(norm-1)>.02)return null;
  return p;
}

export function pointBounds(points) {
  const min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity];
  for(const p of points)for(let k=0;k<3;k++){min[k]=Math.min(min[k],p[k]);max[k]=Math.max(max[k],p[k]);}
  if(!min.every(Number.isFinite))return null;
  const center=min.map((v,i)=>(v+max[i])/2);
  return {min,max,center,radius:Math.max(.05,Math.hypot(...max.map((v,i)=>(v-min[i])/2)))};
}

function cameraIntrinsics(d) {
  if(!d||typeof d!=='object')throw Error('Depth CameraInfo is invalid');
  let {fx,fy,cx,cy}=d;
  if([fx,fy,cx,cy].some(v=>v!==undefined&&!Number.isFinite(v)))throw Error('Depth CameraInfo is invalid');
  // Same K-only fallback and scalar precedence as decodeMcapCameraInfo in
  // reader/scan-viewer.js. Work on values directly: JSON roundtripping would
  // erase NaN/Infinity and could accidentally replace an invalid calibration.
  if((fx===undefined||fy===undefined)&&Array.isArray(d.K)&&d.K.length===9){
    fx=fx??d.K[0];fy=fy??d.K[4];cx=cx??d.K[2];cy=cy??d.K[5];
  }
  if(![fx,fy,cx,cy].every(Number.isFinite)||fx<=0||fy<=0)throw Error('Depth CameraInfo is invalid');
  return {width:d.width,height:d.height,fx,fy,cx,cy};
}

const rosType=c=>c.schema.replace('/msg/','/');
const nativePoseTopic=/^\/device_0\/sensor_\d+\/Pose_0\/pose\/transform\/data$/;
function posePairing(source,channels,depthTimeline) {
  const pose=channels.pose;
  if(!pose)return {mode:'unavailable',reason:'No pose stream'};
  // The native contract is the exact ROS1 profile used by
  // assembleFromRosbag1()/ScanViewer.poseFor() in reader/scan-viewer.js.
  // Require the actual BagSource transport, stream schemas and physical index
  // evidence, not a filename, mode flag, or equal message counts alone.
  if(!(source instanceof BagSource)||channels.depth.topic!=='/device_0/sensor_0/Depth_0/image/data'||
     channels.info.topic!=='/device_0/sensor_0/Depth_0/info/camera_info'||
     rosType(channels.depth)!=='sensor_msgs/Image'||rosType(channels.info)!=='sensor_msgs/CameraInfo'||
     rosType(pose)!=='geometry_msgs/Transform'||!nativePoseTopic.test(pose.topic))return {mode:'timestamp'};
  const unavailable=reason=>({mode:'unavailable',reason:'Native bag pose pairing unverified: '+reason});
  if([channels.depth,channels.info,pose].some(c=>c.messageEncoding!=='ros1'))return unavailable('not ROS1 messages');
  const nativePoses=[...source.channels.values()].filter(c=>nativePoseTopic.test(c.topic)&&
    source.schemas.get(c.schemaId)?.name.replace('/msg/','/')==='geometry_msgs/Transform');
  if(nativePoses.length!==1)return unavailable('multiple native pose streams');
  const poses=source.chanTimeline.get(pose.id)||[];
  if(!poses.length)return unavailable('empty native pose stream');
  const physical=(timeline,kind)=>timeline.map((entry,index)=>({...entry,index,kind})).sort((a,b)=>a.chunk-b.chunk||a.off-b.off);
  const depths=physical(depthTimeline,0),orderedPoses=physical(poses,1);
  for(const entries of [depths,orderedPoses]){
    let chunk=-1,ordinal=0;
    for(const e of entries){
      if(!Number.isSafeInteger(e.chunk)||e.chunk<0||e.chunk>=source.chunkCount||
         !Number.isSafeInteger(e.off)||e.off<0||!Number.isSafeInteger(e.ordinal)||e.ordinal<0)return unavailable('missing physical record identity');
      if(e.chunk!==chunk){chunk=e.chunk;ordinal=0}
      if(e.ordinal!==ordinal++)return unavailable('incomplete physical stream order');
    }
  }
  // BagSource timelines are timestamp-sorted; Transform clocks may be sentinel
  // or nonmonotonic. Recover physical order using the verified chunk/offsets.
  const all=[...depths,...orderedPoses].sort((a,b)=>a.chunk-b.chunk||a.off-b.off),indices=[];
  for(let i=0;i<all.length;i++)if(i&&all[i].chunk===all[i-1].chunk&&all[i].off===all[i-1].off)return unavailable('duplicate physical record identity');
  if(poses.length===depthTimeline.length){
    // Only complete, consistently interleaved pairs justify native ordinal use.
    // Grouped streams of equal length remain camera-frame previews.
    for(let i=0;i<all.length;i+=2){
      const a=all[i],b=all[i+1];
      if(a.kind!==all[0].kind||a.kind===b.kind)return unavailable('records do not establish lockstep pairs');
      const d=a.kind===0?a:b,p=a.kind===1?a:b;indices[d.index]=p.index;
    }
    return {mode:'native-ordinal',indices,paired:depthTimeline.length,unpaired:0};
  }
  // Unequal counts (e.g. iPad scan-mobile.bag keeps every ARKit pose but
  // decimates depth ~21:1). Pairing is NOT inferred proportionally. It is
  // accepted only when the recorded clocks are real and the clock-nearest
  // pose is also the physically adjacent pose record, verified per frame:
  //  - pose clocks strictly increase in physical order (sentinel 2^29 ns or
  //    chunk-write clocks fail this),
  //  - depth clocks do not decrease in physical order,
  //  - the nearest pose lies within half the median pose interval, and
  //  - that pose is the record immediately before or after the depth record.
  // Frames whose nearest pose is outside the window stay unpaired (skipped
  // by accumulation), never placed at the origin or on a guessed pose.
  const clock=e=>Number(e.t)/1e9,poseClocks=orderedPoses.map(clock);
  if(poses.length<2)return unavailable('a single pose cannot establish a clock domain');
  for(let i=1;i<poseClocks.length;i++)if(!(poseClocks[i]>poseClocks[i-1]))return unavailable('pose clocks are not strictly increasing in physical order');
  for(let i=1;i<depths.length;i++)if(clock(depths[i])<clock(depths[i-1]))return unavailable('depth clocks disagree with physical order');
  const intervals=poseClocks.slice(1).map((t,i)=>t-poseClocks[i]).sort((a,b)=>a-b),median=intervals[intervals.length>>1];
  const window=Math.min(.15,median/2);
  if(!(window>0))return unavailable('pose clock interval is not measurable');
  let paired=0,unpaired=0;
  for(let i=0;i<all.length;i++){
    const e=all[i];if(e.kind!==0)continue;
    const near=nearestTimelineIndex(poses,clock(e));
    if(!near||near.gap>window){unpaired++;continue}
    let prev=null,next=null;
    for(let j=i-1;j>=0;j--)if(all[j].kind===1){prev=all[j].index;break}
    for(let j=i+1;j<all.length;j++)if(all[j].kind===1){next=all[j].index;break}
    if(near.index!==prev&&near.index!==next)return unavailable('clock-nearest pose is not the physically adjacent record');
    indices[e.index]=near.index;paired++;
  }
  if(!paired)return unavailable('no pose within the verified clock window');
  return {mode:'native-timestamp',indices,paired,unpaired,windowMs:Math.round(window*1e4)/10};
}

// Depth frames in the order they were physically written. BagSource exposes
// chunk/offset identity; other sources step in timeline order.
export function frameSequence(timeline){
  if(!timeline.every(e=>Number.isSafeInteger(e.chunk)&&Number.isSafeInteger(e.off)))return timeline.map((_,i)=>i);
  return timeline.map((e,index)=>({...e,index})).sort((a,b)=>a.chunk-b.chunk||a.off-b.off).map(e=>e.index);
}

export const ACCUMULATION_DEFAULTS=Object.freeze({budget:400_000,voxel:.02,framePoints:6000});
// Bounded world cloud. Points arrive already posed (renderer tuples). One
// point per voxel keeps overlapping frames from spending the budget on
// duplicates; refused points are counted, never silently lost.
export function createAccumulator({budget=ACCUMULATION_DEFAULTS.budget,voxel=ACCUMULATION_DEFAULTS.voxel}={}){
  if(!Number.isSafeInteger(budget)||budget<1)throw Error('Accumulation budget must be a positive integer');
  if(!Number.isFinite(voxel)||voxel<=0)throw Error('Accumulation voxel size must be positive');
  const positions=new Float32Array(budget*3),colors=new Uint8Array(budget*3),cells=new Set();
  const min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity];
  let count=0,duplicates=0,dropped=0;
  return {
    get count(){return count},get duplicates(){return duplicates},get dropped(){return dropped},get budget(){return budget},get voxel(){return voxel},
    get full(){return count>=budget},positions,colors,
    add(points){
      const added=[];
      for(const p of points){
        if(![p[0],p[1],p[2]].every(Number.isFinite))continue;
        const key=`${Math.floor(p[0]/voxel)},${Math.floor(p[1]/voxel)},${Math.floor(p[2]/voxel)}`;
        if(cells.has(key)){duplicates++;continue}
        if(count>=budget){dropped++;continue}
        cells.add(key);const o=count*3;
        positions[o]=p[0];positions[o+1]=p[1];positions[o+2]=p[2];colors[o]=p[3];colors[o+1]=p[4];colors[o+2]=p[5];
        for(let k=0;k<3;k++){if(p[k]<min[k])min[k]=p[k];if(p[k]>max[k])max[k]=p[k]}
        count++;added.push(p);
      }
      return added;
    },
    bounds(){
      if(!count)return null;const center=min.map((v,i)=>(v+max[i])/2);
      return {min:[...min],max:[...max],center,radius:Math.max(.05,Math.hypot(...max.map((v,i)=>(v-min[i])/2)))};
    },
    clear(){count=duplicates=dropped=0;cells.clear();min.fill(Infinity);max.fill(-Infinity)},
  };
}

// Sequential posed accumulation over a SLAM source. Frames are stepped in
// physical order, transformed by their own recorded pose (ScanViewer world
// frame), voxel-bounded, and handed to `onFrame` incrementally. The loop
// yields between frames so scrubbing and cancellation stay responsive.
export function createAccumulation(slam,{budget,voxel,framePoints=ACCUMULATION_DEFAULTS.framePoints,onFrame=()=>{},onProgress=()=>{},yieldFrame=()=>new Promise(r=>setTimeout(r,0))}={}){
  const pairing=slam.posePairing;
  if(!pairing||pairing.mode==='unavailable')throw Error('Accumulation refused: '+(pairing?.reason||'no recorded poses'));
  const acc=createAccumulator({budget,voxel}),sequence=slam.sequence||Array.from({length:slam.count},(_,i)=>i),visited=new Set();
  const state={running:false,paused:false,done:false,cancelled:false,error:null,frames:0,posed:0,skipped:0,points:0,duplicates:0,dropped:0,budget:acc.budget,voxel:acc.voxel,total:sequence.length,position:0};
  let stop=false,task=null,resume=null;
  const sync=()=>{state.points=acc.count;state.duplicates=acc.duplicates;state.dropped=acc.dropped;onProgress({...state})};
  function ingest(f){
    if(visited.has(f.index))return [];visited.add(f.index);state.frames++;
    if(!f.pose){state.skipped++;sync();return []}
    const added=acc.add(f.viewer.pointsForRenderer(0,{world:true,colorSource:f.hasColor?'rgb':'heatmap',maxPoints:framePoints,...pointCloudDepthOptions()}));
    state.posed++;sync();if(added.length)onFrame(added,f);return added;
  }
  async function run(from){
    state.running=true;state.done=false;state.cancelled=false;state.error=null;sync();
    try{
      for(let k=from;k<sequence.length;k++){
        state.position=k;
        if(stop)break;
        while(state.paused&&!stop)await new Promise(r=>resume=r);
        if(stop)break;
        const f=await slam.frame(sequence[k]);if(stop)break;
        ingest(f);
        await yieldFrame();
      }
      state.done=!stop;
    }catch(e){if(e?.name==='AbortError')stop=true;else state.error=e.message}
    finally{state.running=false;state.paused=false;state.cancelled=stop;stop=false;task=null;sync()}
  }
  return {
    state,accumulator:acc,sequence,
    start(from=0){if(task)return task;if(!Number.isSafeInteger(from)||from<0)from=0;return task=run(Math.min(from,sequence.length))},
    pause(){if(task&&!state.paused){state.paused=true;sync()}},
    resume(){if(state.paused){state.paused=false;const r=resume;resume=null;r?.();sync()}},
    addFrame:f=>ingest(f),
    async cancel(){if(!task)return;stop=true;const r=resume;resume=null;r?.();await task},
    async clear(){await this.cancel();acc.clear();visited.clear();Object.assign(state,{frames:0,posed:0,skipped:0,done:false,cancelled:false,error:null,position:0});sync()},
    bounds:()=>acc.bounds(),
  };
}

export async function createSlamSource(capture,{source,topic,rotation:explicitRotation}={}) {
  source ||= capture.kind==='bag' ? await BagSource.open(capture) : await IndexedMcapSource.open(capture.url);
  if(!source)throw Error('This recording has no usable range index. Reimport or repair it before preview.');
  const channels=previewChannels(source,topic),tl=source.chanTimeline.get(channels.depth.id)||[];
  if(!tl.length)throw Error('The depth topic is empty');
  let disposed=false;const cache=new Map(),pending=new Map(),maxFrames=8;
  const live=()=>{if(disposed)throw new DOMException('SLAM source disposed','AbortError')};
  const decoded=async(c,i)=>{live();const m=await indexedMessage(source,c.id,i);live();return {m,d:decodeMessage(source,c.id,m)};};
  const rotation=rotationFor(capture?.id,explicitRotation);
  const intr=rotateIntrinsics(cameraIntrinsics((await decoded(channels.info,0)).d),rotation),pairing=posePairing(source,channels,tl);
  // Whole-track health (null / rotation-only tracks) is reported asynchronously for the status line;
  // frame pairing below stays per-frame so a bad pose never places a frame at the origin.
  let healthTask=null;const poseHealth=()=>healthTask||=(pairing.mode==='timestamp'&&channels.pose?poseTrackHealth(source,channels.pose.topic).catch(()=>null):Promise.resolve(null));// → {health,track}
  const pairingInfo=Object.freeze({mode:pairing.mode,...(pairing.reason?{reason:pairing.reason}:{}),
    ...(pairing.paired!=null?{paired:pairing.paired,unpaired:pairing.unpaired}:{}),...(pairing.windowMs!=null?{windowMs:pairing.windowMs}:{})});
  const sequence=Object.freeze(frameSequence(tl));
  async function loadFrame(index) {
    const {m,d}=await decoded(channels.depth,index),depth=rotateDepthFrame(normalizeDepth(d),rotation);
    let color=null, pose=null, colorGap=null;
    const nearest=async(c,gap)=>{if(!c)return null;const near=nearestTimelineIndex(source.chanTimeline.get(c.id),m.timeMs/1000);return near&&near.gap<=gap?{...await decoded(c,near.index),gap:near.gap}:null;};
    const cm=await nearest(channels.color,.15);
    if(cm?.d.data){const c=cm.d,raw=bytes(c.data);colorGap=cm.gap;
      if(/jpeg|jpg|png/i.test(c.encoding||'')){color=await decodeJpegToRGB(raw);live()}
      else {const rgba=decodePreviewPixels(c,raw),rgb=new Uint8Array(c.width*c.height*3);for(let i=0,j=0;i<rgba.length;i+=4){rgb[j++]=rgba[i];rgb[j++]=rgba[i+1];rgb[j++]=rgba[i+2];}color={width:c.width,height:c.height,rgb};}
    }
    const pm=pairing.indices?(pairing.indices[index]==null?null:await decoded(channels.pose,pairing.indices[index])):pairing.mode==='timestamp'?await nearest(channels.pose,.15):null;
    // A JSON pose sample with an exact (0,0,0) translation is a null / rotation-only sample, not the origin.
    if(pm){pose=previewPose(pm.d,pm.m.timeMs);if(pose&&!pairing.indices&&pose.tx===0&&pose.ty===0&&pose.tz===0)pose=null;pose=unrollPose(pose,rotation)}
    live();color=rotateColorFrame(color,rotation);
    const viewer=new ScanViewer({intrinsics:intr,depthFrames:[depth],depthMessages:[{timeMs:m.timeMs}],poseFrames:pose?[pose]:[],colorFrames:color?[color]:[]});
    const result={viewer,pose,index,timeMs:m.timeMs,colorGap,hasColor:!!color};
    return result;
  }
  function frame(index) {
    try{live();if(!Number.isSafeInteger(index))throw Error('Invalid depth frame index')}catch(error){return Promise.reject(error)}
    index=Math.max(0,Math.min(tl.length-1,index));
    if(cache.has(index)){const result=cache.get(index);cache.delete(index);cache.set(index,result);return Promise.resolve(result)}
    if(pending.has(index))return pending.get(index);
    if(pending.size>=maxFrames)return Promise.reject(Error('SLAM preview is busy; retry this frame shortly'));
    // Install the promise before any read begins, coalescing all callers for
    // the same index. Failure releases the slot; only live results enter LRU.
    const task=Promise.resolve().then(()=>loadFrame(index)).then(result=>{
      live();cache.set(index,result);while(cache.size>maxFrames)cache.delete(cache.keys().next().value);return result;
    }).finally(()=>pending.delete(index));
    pending.set(index,task);return task;
  }
  return {capture,channels,intrinsics:intr,count:tl.length,frame,posePairing:pairingInfo,sequence,rotation,poseTrack:[],poseHealth,
    atTime:timeMs=>nearestTimelineIndex(tl,timeMs/1000)?.index??0,
    dispose(){disposed=true;cache.clear();pending.clear();}};
}

// ============================ ADVANCED SLAM VIEWER ============================
// The advanced viewer has three independently-sourced typed inputs:
//   depth  — the recording's own depth topic, a metric-grounded /arachnid/depth_grounded stream,
//            or a per-feed NN output that REPLACES the depth feed.
//   pose   — COLMAP-recovered poses (/arachnid/pose_refined) as the metric anchor, the iPad/native
//            ARKit track Umeyama-aligned into COLMAP's frame to fill gaps, or either alone.
//   colour — the RGB (default) or thermal image topic used to colour the posed points.
// Its returned object matches createSlamSource()'s shape, so viewer-rail.js and the accumulation
// engine consume it unchanged. External poses are injected via ScanViewer.setExternalPoses().

// ---- external pose tracks: client-side analogue of recorded-pose-recovery.readPoseTrack ----
// Reads a JSON PoseStamped stream (COLMAP /arachnid/pose_refined, or an ARKit pose MCAP) into the
// [{tx,ty,tz,qx,qy,qz,qw,timeMs}] shape ScanViewer.setExternalPoses() consumes.
export async function readExternalPoseTrack(source, topic, {maxPoses = 20000} = {}) {
  const entry = [...source.channels].find(([, c]) => c.topic === topic);
  if (!entry) throw Error(`Pose topic is absent: ${topic}`);
  const [id, ch] = entry, timeline = source.chanTimeline.get(id) || [];
  if (!timeline.length) throw Error(`Pose topic ${topic} has no messages`);
  const schema = (source.schemas.get(ch.schemaId)?.name || '').replace('/msg/', '/');
  // Native T265/D435i VIO track is geometry_msgs/Transform — a raw 56-byte struct with no Header;
  // decodeMessage/decodeRos1Preview does not decode it, so decode it directly (flat tx..qw).
  const isTransform = /(?:^|\/)Transform$/.test(schema);
  const n = Math.min(timeline.length, maxPoses), raw = [];
  for (let i = 0; i < n; i++) {
    const m = await indexedMessage(source, id, i);
    const decoded = isTransform ? decodeTransform(bytes(m.data)) : decodeMessage(source, id, m);
    raw.push(previewPose(decoded, m.timeMs));
  }
  // Null / NaN / zero-quaternion samples are dropped, isolated (0,0,0) translations are null samples,
  // and a track with NO position at all (rotation-only, e.g. a relayed ARKit orientation) is refused
  // with its reason instead of stacking every frame at the origin.
  const health = sanitizePoseTrack(raw);
  if (!health.valid) throw Object.assign(Error(`${topic}: ${health.reason}`), {poseHealth: health});
  const poses = health.track;
  Object.defineProperty(poses, 'health', {value: health, enumerable: false});
  return poses;
}
/** Read + sanitize a pose topic without throwing: {health, track}. */
export async function poseTrackHealth(source, topic) {
  try { const track = await readExternalPoseTrack(source, topic); return {health: track.health, track}; }
  catch (e) { return {health: e.poseHealth || {valid: false, reason: e.message, total: 0, kept: 0, dropped: {}, spanM: 0}, track: []}; }
}

const NEAR_SORTED = (times, t) => {
  if (!times.length) return -1;
  let lo = 0, hi = times.length - 1;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (times[mid] < t) lo = mid + 1; else hi = mid; }
  const cands = [lo - 1, lo].filter(i => i >= 0 && i < times.length);
  let best = cands[0];
  for (const i of cands) if (Math.abs(times[i] - t) < Math.abs(times[best] - t)) best = i;
  return best;
};
export function nearestPose(track, timeMs, windowMs = 150) {
  if (!Array.isArray(track) || !track.length) return null;
  const i = NEAR_SORTED(track.map(p => p.timeMs), timeMs);
  return i >= 0 && Math.abs(track[i].timeMs - timeMs) <= windowMs ? track[i] : null;
}

// ---- Sim3 (Horn/Umeyama) alignment of two pose tracks ----
function quatNormalize(q) { const n = Math.hypot(q[0], q[1], q[2], q[3]) || 1; return [q[0] / n, q[1] / n, q[2] / n, q[3] / n]; }
function quatMul(a, b) { // [x,y,z,w] ⊗ [x,y,z,w]
  return [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
}
/** Camera→world pose whose camera axes are OpenCV-optical → the same pose with Three.js camera axes. */
export function opticalToThreeCamera(p) {
  const q = quatMul([p.qx, p.qy, p.qz, p.qw], [1, 0, 0, 0]);
  return {...p, qx: q[0], qy: q[1], qz: q[2], qw: q[3]};
}
export function rotateByQuat(q, v) { // q [x,y,z,w] rotates vector v
  const [x, y, z, w] = q, [vx, vy, vz] = v;
  const tx = 2 * (y * vz - z * vy), ty = 2 * (z * vx - x * vz), tz = 2 * (x * vy - y * vx);
  return [vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx)];
}
// Symmetric-matrix Jacobi eigensolver; returns the unit eigenvector of the largest eigenvalue.
function eigenMaxSym(A) {
  const n = A.length, a = A.map(r => r.slice()), V = A.map((_, i) => A.map((__, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0; for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] * a[p][q];
    if (off < 1e-22) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (Math.abs(a[p][q]) < 1e-20) continue;
      const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const sgn = theta >= 0 ? 1 : -1, t = sgn / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) { const akp = a[k][p], akq = a[k][q]; a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq; }
      for (let k = 0; k < n; k++) { const apk = a[p][k], aqk = a[q][k]; a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk; }
      for (let k = 0; k < n; k++) { const vkp = V[k][p], vkq = V[k][q]; V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq; }
    }
  }
  let best = 0; for (let i = 1; i < n; i++) if (a[i][i] > a[best][best]) best = i;
  return V.map(row => row[best]);
}
// Least-squares similarity (scale s, rotation quat, translation t) with dst ≈ s·R·src + t (Horn).
export function similarityFromPairs(src, dst) {
  const n = src.length; if (n < 3 || dst.length !== n) throw Error('similarity fit needs ≥3 correspondences');
  const mean = pts => pts.reduce((m, p) => [m[0] + p[0] / n, m[1] + p[1] / n, m[2] + p[2] / n], [0, 0, 0]);
  const mx = mean(src), my = mean(dst);
  const S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]; let varX = 0;
  for (let k = 0; k < n; k++) {
    const a = [src[k][0] - mx[0], src[k][1] - mx[1], src[k][2] - mx[2]];
    const b = [dst[k][0] - my[0], dst[k][1] - my[1], dst[k][2] - my[2]];
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) S[i][j] += a[i] * b[j];
    varX += a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
  }
  const [Sxx, Sxy, Sxz] = S[0], [Syx, Syy, Syz] = S[1], [Szx, Szy, Szz] = S[2];
  const N = [
    [Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx],
    [Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz],
    [Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy],
    [Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz]];
  const e = eigenMaxSym(N);                 // [w,x,y,z] (Horn convention)
  const q = quatNormalize([e[1], e[2], e[3], e[0]]);   // -> [x,y,z,w]
  // Scale from the least-squares projection of dst onto R·src; translation closes the centroids.
  let num = 0; for (let k = 0; k < n; k++) {
    const a = rotateByQuat(q, [src[k][0] - mx[0], src[k][1] - mx[1], src[k][2] - mx[2]]);
    const b = [dst[k][0] - my[0], dst[k][1] - my[1], dst[k][2] - my[2]];
    num += a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }
  const s = varX > 1e-12 ? num / varX : 1;
  const rm = rotateByQuat(q, mx).map(v => v * s);
  return {q, s, t: [my[0] - rm[0], my[1] - rm[1], my[2] - rm[2]]};
}

// Fuse COLMAP (scale-ambiguous anchor) with the recording's metric secondary tracks — a native VIO
// track (T265/ARKit, preferred because it is metric) and/or an iPad/native fill track. Each
// secondary is aligned into COLMAP's frame over its time-overlap (Sim3, reusing similarityFromPairs),
// COLMAP is kept where present, and uncovered times are filled with the aligned secondaries (VIO
// first). With no COLMAP the metric VIO track (else iPad) is returned directly. Degenerate/short
// overlaps fall back to COLMAP alone with a stated reason.
export function fusePoseTracks(colmap, ipad, vio = [], {windowMs = 60, minPairs = 3} = {}) {
  // Back-compat: fusePoseTracks(colmap, ipad, {windowMs, minPairs}).
  let opts = {windowMs, minPairs};
  if (vio && !Array.isArray(vio)) { opts = {windowMs: vio.windowMs ?? windowMs, minPairs: vio.minPairs ?? minPairs}; vio = []; }
  const win = opts.windowMs, minP = opts.minPairs;
  const asSorted = a => Array.isArray(a) ? [...a].sort((x, y) => x.timeMs - y.timeMs) : [];
  const c = asSorted(colmap), i = asSorted(ipad), v = asSorted(vio);
  if (!c.length) {
    if (v.length) return {track: v, mode: 'vio', fused: false, reason: 'no COLMAP poses; using VIO (metric) alone'};
    if (i.length) return {track: i, mode: 'ipad', fused: false, reason: 'no COLMAP poses'};
    return {track: [], mode: 'none', fused: false, reason: 'no poses'};
  }
  const alignInto = track => {
    const tTimes = track.map(p => p.timeMs), src = [], dst = [];
    for (const cp of c) { const j = NEAR_SORTED(tTimes, cp.timeMs); if (j >= 0 && Math.abs(track[j].timeMs - cp.timeMs) <= win) { src.push([track[j].tx, track[j].ty, track[j].tz]); dst.push([cp.tx, cp.ty, cp.tz]); } }
    if (src.length < minP) return {ok: false, reason: `only ${src.length} time-overlapping pose pairs (<${minP})`};
    let fit; try { fit = similarityFromPairs(src, dst); } catch (e) { return {ok: false, reason: 'Sim3 alignment failed: ' + e.message}; }
    const {q, s, t} = fit;
    if (!(s > 0) || ![...q, ...t].every(Number.isFinite)) return {ok: false, reason: 'Sim3 alignment degenerate'};
    let se = 0; for (let k = 0; k < src.length; k++) { const a = rotateByQuat(q, src[k]); const e = [a[0] * s + t[0] - dst[k][0], a[1] * s + t[1] - dst[k][1], a[2] * s + t[2] - dst[k][2]]; se += e[0] ** 2 + e[1] ** 2 + e[2] ** 2; }
    const aligned = track.map(p => { const a = rotateByQuat(q, [p.tx, p.ty, p.tz]); const qr = quatNormalize(quatMul(q, [p.qx, p.qy, p.qz, p.qw]));
      return {tx: a[0] * s + t[0], ty: a[1] * s + t[1], tz: a[2] * s + t[2], qx: qr[0], qy: qr[1], qz: qr[2], qw: qr[3], timeMs: p.timeMs}; });
    return {ok: true, aligned, scale: s, rmse: Math.sqrt(se / src.length), matched: src.length};
  };
  const secondaries = [{name: 'vio', track: v}, {name: 'ipad', track: i}].filter(x => x.track.length);
  if (!secondaries.length) return {track: c, mode: 'colmap', fused: false, reason: 'no iPad/native or VIO poses'};
  const contributions = {}; let track = [...c];
  for (const {name, track: sec} of secondaries) {
    const r = alignInto(sec);
    if (!r.ok) { contributions[name] = {fused: false, reason: r.reason}; continue; }
    const cov = track.map(p => p.timeMs).sort((a, b) => a - b);
    const filled = r.aligned.filter(p => { const j = NEAR_SORTED(cov, p.timeMs); return !(j >= 0 && Math.abs(cov[j] - p.timeMs) <= win); });
    track = [...track, ...filled];
    contributions[name] = {fused: true, scale: r.scale, rmse: r.rmse, matched: r.matched, filled: filled.length};
  }
  const firstFused = secondaries.map(s => s.name).find(n => contributions[n]?.fused);
  if (!firstFused) return {track: c, mode: 'colmap', fused: false, reason: secondaries.map(s => `${s.name}: ${contributions[s.name].reason}`).join('; ') + '; using COLMAP alone'};
  track.sort((a, b) => a.timeMs - b.timeMs);
  const cc = contributions[firstFused];
  return {track, mode: 'fused', fused: true, colmap: c.length, ipad: i.length, vio: v.length, contributions,
    scale: cc.scale, rmseModelUnits: cc.rmse, matched: cc.matched, filled: Object.values(contributions).reduce((n, x) => n + (x.filled || 0), 0)};
}

// Resolve the depth image channel + its intrinsics for a depth feed. A grounded/topic depth stream
// carries its own CameraInfo; a bare NN depth output does not, so borrow the base capture's depth
// CameraInfo only when its resolution matches (calibration is never invented for mismatched dims).
async function advancedDepthChannels(depthSource, depthTopic, baseSource, decode) {
  try { const dch = previewChannels(depthSource, depthTopic); return {depthCh: dch.depth, infoD: (await decode(depthSource, dch.info.id, 0)).d}; }
  catch (ownError) {
    const chs = [...depthSource.channels].map(([id, c]) => ({id, ...c, schema: depthSource.schemas.get(c.schemaId)?.name || ''}));
    const image = c => /Image$/.test(c.schema) && !/camera_info|metadata|confidence/i.test(c.topic);
    const depthCh = chs.find(c => c.topic === depthTopic && image(c)) || chs.find(c => image(c) && /depth/i.test(c.topic + c.schema));
    if (!depthCh) throw ownError;
    if (!baseSource) throw Error('This depth feed carries no CameraInfo; connect a grounded depth stream or the original recording so calibration is available.');
    const base = previewChannels(baseSource, undefined);
    const infoD = (await decode(baseSource, base.info.id, 0)).d;
    const probe = normalizeDepth((await decode(depthSource, depthCh.id, 0)).d);
    if (infoD.width !== probe.width || infoD.height !== probe.height) throw Error('NN depth output resolution differs from the recording calibration; a matching CameraInfo is required.');
    return {depthCh, infoD};
  }
}

// A VIO/ARKit track is device visual-inertial odometry recovered from the VISUAL stream: it works
// with NO separate IMU topic (inertial fusion is internal to the device / COLMAP is pure visual).
// We never hard-require a raw arachnid.sensor.Imu channel; if one is present we note it as an
// optional refinement source. Keeps the pose source honest about what it actually is.
export function describeVisualTracking(source, label) {
  let imuTopic = null;
  try { for (const [, c] of (source?.channels || [])) { const s = source.schemas?.get(c.schemaId)?.name || ''; if (/(?:^|[./])Imu$|sensor_msgs\/(?:msg\/)?Imu/.test(s) || /(?:^|\/)imu(?:$|\/)/i.test(c.topic)) { imuTopic = c.topic; break; } } } catch {}
  return {tracking: `${label}: visual-inertial, metric; recovered from the visual track — no separate IMU stream required (inertial fusion is internal to the device).`,
    inertial: imuTopic ? {available: true, topic: imuTopic, use: 'optional refinement'} : {available: false, note: 'none recorded; the visual track is sufficient'}};
}

/** Build an advanced SLAM source from a resolved detail. `detail`:
 *   { capture, depth:{mode, ref, topic}, color:{ref, topic}|null,
 *     pose:{ mode:'colmap'|'ipad'|'fused'|'none', colmap:{ref,topic}|null, ipad:{ref,topic}|null } }
 * where each `ref` is `{url, kind, id?, name?}`. `open(ref)` returns a source (deduped by url). */
export async function createAdvancedSlamSource(detail, {open, poseWindowMs = 200} = {}) {
  if (!detail?.depth?.ref || !detail.depth.topic) throw Error('The advanced SLAM viewer needs a depth feed');
  const opener = open || (async ref => ref.kind === 'bag' ? BagSource.open(ref) : IndexedMcapSource.open(ref.url));
  const cacheByUrl = new Map(), owned = [];
  const source = async ref => {
    if (!ref) return null;
    if (cacheByUrl.has(ref.url)) return cacheByUrl.get(ref.url);
    const s = await opener(ref); cacheByUrl.set(ref.url, s); owned.push(s); return s;
  };
  let disposed = false; const live = () => { if (disposed) throw new DOMException('SLAM source disposed', 'AbortError'); };
  const decoded = async (src, id, i) => { live(); const m = await indexedMessage(src, id, i); live(); return {m, d: decodeMessage(src, id, m)}; };

  const depthSource = await source(detail.depth.ref);
  const baseSource = detail.capture?.ref ? await source(detail.capture.ref) : null;
  const {depthCh, infoD} = await advancedDepthChannels(depthSource, detail.depth.topic, baseSource, decoded);
  const rotation = rotationFor(detail.capture?.id, detail.rotation);
  const intr = rotateIntrinsics(cameraIntrinsics(infoD), rotation);
  const tl = depthSource.chanTimeline.get(depthCh.id) || [];
  if (!tl.length) throw Error('The depth feed is empty');

  // Colour channel (RGB default / thermal sidecar). Optional — missing colour renders the heatmap.
  let colorSource = null, colorCh = null;
  if (detail.color?.ref && detail.color.topic) {
    colorSource = await source(detail.color.ref);
    const entry = [...colorSource.channels].find(([, c]) => c.topic === detail.color.topic);
    if (entry) colorCh = {id: entry[0], ...entry[1]};
  }

  // Pose track — COLMAP (scale-ambiguous), the metric VIO/ARKit track, an iPad fill track, or the
  // Sim3 fusion of COLMAP with those. Injected via setExternalPoses(). poseMetric flags a track in
  // true metric scale (VIO/ARKit) — Part C anchors the LichtFeld dataset on it.
  let track = [], poseMode = 'none', poseInfo = {}, poseMetric = false;
  const loadTrack = async ref => ref && ref.topic ? readExternalPoseTrack(await source(ref.ref || ref), ref.topic) : [];
  // COLMAP's /arachnid/pose_refined rotations are camera→world in the OpenCV optical convention
  // (x right, y DOWN, z FORWARD; colmap-bin.cameraQuaternion applies no flip), while ScanViewer
  // back-projects into the Three.js / ARKit camera convention (y up, z back). Compose the 180° X flip
  // so COLMAP-posed frames land where the camera actually looked.
  const loadColmap = async ref => (await loadTrack(ref)).map(opticalToThreeCamera);
  const poseSpec = detail.pose || {mode: 'none'};
  try {
    if (poseSpec.mode === 'fused') {
      const [cTrack, iTrack, vTrack] = await Promise.all([loadColmap(poseSpec.colmap), loadTrack(poseSpec.ipad), loadTrack(poseSpec.vio)]);
      const fused = fusePoseTracks(cTrack, iTrack, vTrack); track = fused.track; poseMode = fused.mode;
      poseInfo = {fused: fused.fused, ...(fused.reason ? {reason: fused.reason} : {}), ...(fused.scale != null ? {scale: fused.scale, rmse: fused.rmseModelUnits, matched: fused.matched, filled: fused.filled} : {}), ...(fused.contributions ? {contributions: fused.contributions} : {})};
      poseMetric = poseMode === 'vio';   // a fused COLMAP anchor stays in COLMAP's scale; only a pure-VIO fallback is metric
    } else if (poseSpec.mode === 'vio') { const ref = poseSpec.vio; track = await loadTrack(ref); poseMode = track.length ? 'vio' : 'none'; poseMetric = track.length > 0; if (track.length) poseInfo = {...poseInfo, ...describeVisualTracking(cacheByUrl.get((ref?.ref || ref)?.url), 'device VIO track (T265 / ARKit)')}; }
    else if (poseSpec.mode === 'ipad') { const ref = poseSpec.ipad; track = await loadTrack(ref); poseMode = track.length ? 'ipad' : 'none'; poseMetric = track.length > 0; if (track.length) poseInfo = {...poseInfo, ...describeVisualTracking(cacheByUrl.get((ref?.ref || ref)?.url), 'iPad ARKit track')}; }
    else if (poseSpec.mode === 'colmap') { track = await loadColmap(poseSpec.colmap); poseMode = track.length ? 'colmap' : 'none'; }
  } catch (e) { poseMode = 'none'; poseInfo = {reason: e.message}; }
  // COLMAP translations are unscaled. With metric depth (sensor / grounded), recover the metric scale
  // from how frame pairs' back-projected clouds overlap (pose-scale.js) so the map is not smeared.
  const metricDepth = detail.depth.mode === 'grounded' || detail.depth.mode === 'topic';
  // Refined (ICP) / Optimised (loop closure) tracks share COLMAP's camera convention but are already metric.
  if (poseMode === 'colmap' && track.length && detail.pose?.metric) { poseMetric = true; poseInfo = {...poseInfo, scaleSource: `metric track (${detail.pose.metricSource || 'refined'})`, metricTrack: detail.pose.metricSource || true}; }
  if (poseMode === 'colmap' && track.length > 1 && metricDepth && detail.pose?.metricFromDepth !== false) {
    try {
      const est = await estimateColmapScale(track);
      if (est.scale) { track = track.map(p => ({...p, tx: p.tx * est.scale, ty: p.ty * est.scale, tz: p.tz * est.scale})); poseMetric = true;
        poseInfo = {...poseInfo, metricScale: est.scale, scaleScore: est.score, scaleSource: 'depth overlap (pose-scale.js)'}; }
      else poseInfo = {...poseInfo, scaleNote: est.reason};
    } catch (e) { poseInfo = {...poseInfo, scaleNote: 'scale estimate failed · ' + e.message}; }
  }
  const posePairing = Object.freeze(track.length
    ? {mode: poseMode, metric: poseMetric, paired: track.length, unpaired: 0, windowMs: poseWindowMs, ...poseInfo}
    : {mode: 'unavailable', reason: poseInfo.reason || 'No external pose track for the advanced viewer'});

  async function estimateColmapScale(poses) {
    // Up to 6 frame pairs spread over the recording, ~1/8 of the depth stream apart, both posed.
    const posedIdx = [];
    for (let i = 0; i < tl.length; i++) { const t = Number(tl[i].t) / 1e6; if (poseAt(poses, t, {windowMs: poseWindowMs})) posedIdx.push(i); }
    if (posedIdx.length < 2) return {scale: null, reason: 'fewer than two depth frames have a COLMAP pose'};
    const gap = Math.max(1, Math.round(posedIdx.length / 8)), pairs = [];
    for (let k = 0; k + gap < posedIdx.length && pairs.length < 6; k += Math.max(gap, Math.floor(posedIdx.length / 6))) pairs.push([posedIdx[k], posedIdx[k + gap]]);
    const camFrame = async index => {
      const {m, d} = await decoded(depthSource, depthCh.id, index), depth = rotateDepthFrame(normalizeDepth(d), rotation);
      const v = new ScanViewer({intrinsics: intr, depthFrames: [depth], depthMessages: [{timeMs: m.timeMs}], poseFrames: [], colorFrames: []});
      const flat = v.frame(0, {maxPoints: 2500}), pose = unrollPose(poseAt(poses, m.timeMs, {windowMs: poseWindowMs}), rotation), points = [];
      for (let i = 0; i + 2 < (flat?.length || 0); i += 3) points.push([flat[i], flat[i + 1], flat[i + 2]]);
      return {q: [pose.qx, pose.qy, pose.qz, pose.qw], t: [pose.tx, pose.ty, pose.tz], points};
    };
    const frames = [];
    for (const [a, b] of pairs) frames.push([await camFrame(a), await camFrame(b)]);
    return estimateScaleFromDepth(frames);
  }
  const cache = new Map(), pending = new Map(), maxFrames = 8;
  async function loadFrame(index) {
    const {m, d} = await decoded(depthSource, depthCh.id, index), depth = rotateDepthFrame(normalizeDepth(d), rotation);
    let color = null, colorGap = null;
    if (colorCh) {
      const near = nearestTimelineIndex(colorSource.chanTimeline.get(colorCh.id), m.timeMs / 1000);
      if (near && near.gap <= 0.15) {
        const c = (await decoded(colorSource, colorCh.id, near.index)).d, raw = bytes(c.data); colorGap = near.gap;
        if (c.data) {
          if (/jpeg|jpg|png/i.test(c.encoding || '')) { color = await decodeJpegToRGB(raw); live(); }
          else { const rgba = decodePreviewPixels(c, raw), rgb = new Uint8Array(c.width * c.height * 3); for (let i = 0, j = 0; i < rgba.length; i += 4) { rgb[j++] = rgba[i]; rgb[j++] = rgba[i + 1]; rgb[j++] = rgba[i + 2]; } color = {width: c.width, height: c.height, rgb}; }
        }
      }
    }
    const pose = unrollPose(poseAt(track, m.timeMs, {windowMs: poseWindowMs}), rotation);
    live();color = rotateColorFrame(color, rotation);
    const viewer = new ScanViewer({intrinsics: intr, depthFrames: [depth], depthMessages: [{timeMs: m.timeMs}], poseFrames: [], colorFrames: color ? [color] : []});
    if (pose) viewer.setExternalPoses([pose]);
    return {viewer, pose, index, timeMs: m.timeMs, colorGap, hasColor: !!color};
  }
  function frame(index) {
    try { live(); if (!Number.isSafeInteger(index)) throw Error('Invalid depth frame index'); } catch (error) { return Promise.reject(error); }
    index = Math.max(0, Math.min(tl.length - 1, index));
    if (cache.has(index)) { const r = cache.get(index); cache.delete(index); cache.set(index, r); return Promise.resolve(r); }
    if (pending.has(index)) return pending.get(index);
    if (pending.size >= maxFrames) return Promise.reject(Error('SLAM preview is busy; retry this frame shortly'));
    const task = Promise.resolve().then(() => loadFrame(index)).then(result => { live(); cache.set(index, result); while (cache.size > maxFrames) cache.delete(cache.keys().next().value); return result; }).finally(() => pending.delete(index));
    pending.set(index, task); return task;
  }
  return {capture: detail.capture, channels: {depth: depthCh, info: {}, color: colorCh, pose: null}, intrinsics: intr,
    count: tl.length, frame, posePairing, sequence: Object.freeze(frameSequence(tl)), advanced: true,
    poseTrack: track, depthMode: detail.depth.mode, poseMode, poseMetric, rotation, depthMetric: detail.depth.mode === 'grounded' || detail.depth.mode === 'topic',
    atTime: timeMs => nearestTimelineIndex(tl, timeMs / 1000)?.index ?? 0,
    dispose() { disposed = true; cache.clear(); pending.clear(); for (const s of owned) try { s.dispose?.(); } catch {} }};
}
