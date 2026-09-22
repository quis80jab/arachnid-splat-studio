import {ScanViewer, IndexedMcapSource, decodeJpegToRGB} from './reader/scan-viewer.js';
import {BagSource} from './bag-source.js';
import {indexedMessage, decodeMessage, nearestTimelineIndex} from './review-data.js';
import {decodePreviewPixels} from './preview-pixels.js';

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
  const t=d.translation, q=d.rotation;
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
    const added=acc.add(f.viewer.pointsForRenderer(0,{world:true,colorSource:f.hasColor?'rgb':'heatmap',maxPoints:framePoints}));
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

export async function createSlamSource(capture,{source,topic}={}) {
  source ||= capture.kind==='bag' ? await BagSource.open(capture) : await IndexedMcapSource.open(capture.url);
  if(!source)throw Error('This recording has no usable range index. Reimport or repair it before preview.');
  const channels=previewChannels(source,topic),tl=source.chanTimeline.get(channels.depth.id)||[];
  if(!tl.length)throw Error('The depth topic is empty');
  let disposed=false;const cache=new Map(),pending=new Map(),maxFrames=8;
  const live=()=>{if(disposed)throw new DOMException('SLAM source disposed','AbortError')};
  const decoded=async(c,i)=>{live();const m=await indexedMessage(source,c.id,i);live();return {m,d:decodeMessage(source,c.id,m)};};
  const intr=cameraIntrinsics((await decoded(channels.info,0)).d),pairing=posePairing(source,channels,tl);
  const pairingInfo=Object.freeze({mode:pairing.mode,...(pairing.reason?{reason:pairing.reason}:{}),
    ...(pairing.paired!=null?{paired:pairing.paired,unpaired:pairing.unpaired}:{}),...(pairing.windowMs!=null?{windowMs:pairing.windowMs}:{})});
  const sequence=Object.freeze(frameSequence(tl));
  async function loadFrame(index) {
    const {m,d}=await decoded(channels.depth,index),depth=normalizeDepth(d);
    let color=null, pose=null, colorGap=null;
    const nearest=async(c,gap)=>{if(!c)return null;const near=nearestTimelineIndex(source.chanTimeline.get(c.id),m.timeMs/1000);return near&&near.gap<=gap?{...await decoded(c,near.index),gap:near.gap}:null;};
    const cm=await nearest(channels.color,.15);
    if(cm?.d.data){const c=cm.d,raw=bytes(c.data);colorGap=cm.gap;
      if(/jpeg|jpg|png/i.test(c.encoding||'')){color=await decodeJpegToRGB(raw);live()}
      else {const rgba=decodePreviewPixels(c,raw),rgb=new Uint8Array(c.width*c.height*3);for(let i=0,j=0;i<rgba.length;i+=4){rgb[j++]=rgba[i];rgb[j++]=rgba[i+1];rgb[j++]=rgba[i+2];}color={width:c.width,height:c.height,rgb};}
    }
    const pm=pairing.indices?(pairing.indices[index]==null?null:await decoded(channels.pose,pairing.indices[index])):pairing.mode==='timestamp'?await nearest(channels.pose,.15):null;
    if(pm)pose=previewPose(pm.d,pm.m.timeMs);
    live();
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
  return {capture,channels,intrinsics:intr,count:tl.length,frame,posePairing:pairingInfo,sequence,
    atTime:timeMs=>nearestTimelineIndex(tl,timeMs/1000)?.index??0,
    dispose(){disposed=true;cache.clear();pending.clear();}};
}
