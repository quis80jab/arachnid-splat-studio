export const MODEL_OUTPUTS = {
  auto: [['overlay','Annotated image'],['labels','Class labels'],['confidence','Confidence mask'],['json','Predictions · JSON']],
  'depth-anything': [['depth','Depth · float32 (relative, or metres for metric models)']],
  rfdetr: [['overlay','Annotated image'],['labels','Class labels'],['confidence','Confidence mask'],['json','Predictions · JSON']],
  onnx: [['overlay','Image / segmentation overlay'],['labels','Class labels'],['confidence','Confidence mask'],['depth','Relative depth · float32'],['json','Tensor / predictions · JSON']],
};
export function availableModelOutputs(adapter,{task,onnxTask}={}){
  const all=MODEL_OUTPUTS[adapter]||[];
  const allowed=adapter==='onnx'?{segmentation:['overlay','labels','confidence','json'],depth:['depth','overlay','json'],image:['overlay','json'],tensor:['json']}[onnxTask]
    :['auto','rfdetr'].includes(adapter)&&['detect','classify','pose','obb'].includes(task)?['overlay','json']:null;
  return allowed?all.filter(([id])=>allowed.includes(id)):all;
}
// Tiled inference (tools/nn_tiling.py). Same field for the local runtime, Run on max (RTX 2080)
// and the in-browser runner (web/sw/model-runs.js normalizeTiling/tileRects):
// {grid:[cols,rows]|null (1..16), overlap:[0,0.5), merge:'nms'|'concat'|'mean'|'max'|'stitch',
//  nmsIou:(0,1], perClassConf?:{className:conf}}. null / absent / 1x1 = untiled (unchanged).
// Absent fields take the shim's defaults; the settings dialog starts from TILING_DEFAULTS.
export const TILING_PRESETS=[['off','Off'],['2x2','2 × 2'],['3x3','3 × 3'],['custom','Custom']];
export const TILING_MERGES=['nms','concat','mean','max','stitch'];
export const TILING_REQUEST_DEFAULTS={overlap:0,merge:'nms',nmsIou:0.5};
export const TILING_DEFAULTS={overlap:0.2,merge:'stitch',nmsIou:0.5};
export function normalizeTiling(raw){
  if(raw==null)return {tiling:null,error:''};
  const bad=error=>({tiling:null,error});
  if(typeof raw!=='object'||Array.isArray(raw))return bad('Tiling must be an object or null.');
  const extra=Object.keys(raw).filter(k=>!['grid','overlap','merge','nmsIou','perClassConf'].includes(k));
  if(extra.length)return bad(`Unknown tiling field ${extra[0]}.`);
  if(raw.grid==null)return {tiling:null,error:''};
  const g=raw.grid;
  if(!Array.isArray(g)||g.length!==2||!g.every(v=>Number.isSafeInteger(v)&&v>=1&&v<=16))return bad('Tiling grid must be columns × rows, each 1–16.');
  if(g[0]===1&&g[1]===1)return {tiling:null,error:''};
  const overlap=raw.overlap??TILING_REQUEST_DEFAULTS.overlap,merge=raw.merge??TILING_REQUEST_DEFAULTS.merge,nmsIou=raw.nmsIou??TILING_REQUEST_DEFAULTS.nmsIou,per=raw.perClassConf??{};
  if(typeof overlap!=='number'||!Number.isFinite(overlap)||overlap<0||overlap>=0.5)return bad('Tile overlap must be from 0 up to (not including) 0.5.');
  if(!TILING_MERGES.includes(merge))return bad(`Tile merge must be one of ${TILING_MERGES.join(', ')}.`);
  if(typeof nmsIou!=='number'||!Number.isFinite(nmsIou)||nmsIou<=0||nmsIou>1)return bad('Tile merge IoU must be above 0 and at most 1.');
  if(!per||typeof per!=='object'||Array.isArray(per)||Object.keys(per).length>256)return bad('Per-class confidence must map class names to values.');
  const perClassConf={};
  for(const [name,value] of Object.entries(per)){
    if(!name||name.length>128)return bad('Per-class confidence needs class names.');
    if(typeof value!=='number'||!Number.isFinite(value)||value<0||value>1)return bad(`Per-class confidence for ${name} must be 0–1.`);
    perClassConf[name]=value;
  }
  return {tiling:{grid:[g[0],g[1]],overlap,merge,nmsIou,perClassConf},error:''};
}
/** "screws=0.2, water=0.6" <-> {screws:0.2, water:0.6} */
export function parsePerClassConf(text){
  const out={};for(const part of String(text||'').split(/[,;\n]/)){const m=part.trim().match(/^(.+?)\s*[=:]\s*([0-9]*\.?[0-9]+)$/);if(!part.trim())continue;if(!m)throw Error(`Per-class confidence "${part.trim()}" must look like name=0.35`);out[m[1].trim()]=Number(m[2])}
  return out;
}
export function formatPerClassConf(map){return Object.entries(map||{}).map(([k,v])=>`${k}=${v}`).join(', ')}
export function tilingPreset(tiling){if(!tiling?.grid)return 'off';const [c,r]=tiling.grid;return c===r&&(c===2||c===3)?`${c}x${r}`:'custom'}
/** Tiles per frame and model passes for a run (frames = planned frame count, or null when unknown). */
export function tilingCost(tiling,frames=null){
  const tiles=tiling?.grid?tiling.grid[0]*tiling.grid[1]:1;
  return {tiles,passes:Number.isFinite(frames)?tiles*frames:null,label:tiles===1?'Untiled · 1 pass per frame':`${tiling.grid[0]} × ${tiling.grid[1]} tiles · ${tiles}× model passes per frame${Number.isFinite(frames)?` · ${tiles*frames} passes for ${frames} frame${frames===1?'':'s'}`:''} · ≈${tiles}× slower`};
}
export function tilingLabel(tiling){return tiling?.grid?`${tiling.grid[0]}×${tiling.grid[1]} tiles`:''}
// The runtime reports NDJSON stage names (validate/model/inference/progress/complete); show them as steps.
const RUNTIME_STAGES={validate:'Validating request',model:'Loading model',inference:'Running model',progress:'Running model',complete:'Model finished'};
export function runStageLabel(stage){return RUNTIME_STAGES[stage]||stage||''}
/** Progress of a local run: extraction 0–30 %, model 30–95 %, sealing 95–99 %. */
export function localRunPercent(job){
  if(!job)return 0;if(job.state==='done')return 100;
  const frac=Number.isFinite(job.completed)&&job.total?Math.min(1,job.completed/job.total):0,stage=runStageLabel(job.stage);
  if(/Extracting/i.test(stage))return 30*frac;
  if(stage==='Loading model'||stage==='Validating request')return 30;
  if(stage==='Running model'||stage==='Model finished')return 30+65*frac;
  if(/Validating predictions|MCAP/i.test(stage))return 97;
  return 2;
}

export function modelNodeDefaults(captureId, topic, id) {
  return {nodeId:id,captureId,topic,adapter:'auto',modelId:'',output:'overlay',route:'add',
    outputTopic:`/nn/${topic.split('/').filter(Boolean).join('_')}/${id.slice(0,8)}`,
    confidence:0.25,imgsz:512,device:'auto',startSec:0,durationSec:0,stride:1,maxFrames:0,tiling:null,
    onnx:{task:'segmentation',layout:'NCHW',outputLayout:'NCHW',scale:1/255,mean:[0,0,0],std:[1,1,1],inputName:'',outputName:''}};
}
// Built-in depth profiles (tools/depth_model_profiles.json); depthpro2-* are research-only (server-gated).
export const RESEARCH_ONLY_NOTICE='Research use only · non-commercial (Apple ML Research Model license)';
export const DEPTH_NODE_MODELS=Object.freeze([
  {id:'da3-small',name:'Depth Anything 3 · Small',metric:false,researchOnly:false},
  {id:'da3-base',name:'Depth Anything 3 · Base',metric:false,researchOnly:false},
  {id:'da3mono-large',name:'Depth Anything 3 · Mono Large',metric:false,researchOnly:false},
  {id:'da3metric-large',name:'Depth Anything 3 · Metric Large',metric:true,researchOnly:false},
  {id:'depthpro2-s',name:'Depth Pro 2 · S',metric:true,researchOnly:true},
  {id:'depthpro2-b',name:'Depth Pro 2 · B',metric:true,researchOnly:true},
  {id:'depthpro2-l',name:'Depth Pro 2 · L',metric:true,researchOnly:true}].map(Object.freeze));
export const DEPTH_NODE_MODEL_IDS=Object.freeze(DEPTH_NODE_MODELS.map(m=>m.id));
export const depthNodeModel=id=>DEPTH_NODE_MODELS.find(m=>m.id===id)||DEPTH_NODE_MODELS[0];
export function modelNodeRequest(config, {preview=false, startSec, frameIndex}={}) {
  const request={...config,onnx:{...config.onnx},outputTopic:config.route==='replace'?config.topic:config.outputTopic};
  delete request.route;delete request.lastJobId;delete request.connected;delete request.x;delete request.y;
  // Known pinned depth profiles keep their id; anything else falls back to the (Apache-2.0) default, never to research-only weights.
  if(config.adapter==='depth-anything'){request.modelId=DEPTH_NODE_MODEL_IDS.includes(config.modelId)?config.modelId:'da3-small';request.output='depth';request.imgsz=Math.min(1008,Math.max(140,Math.floor((Number(config.imgsz)||504)/14)*14))}
  request.tiling=normalizeTiling(config.tiling??null).tiling;
  if(preview){request.maxFrames=1;request.stride=1;if(Number.isSafeInteger(frameIndex)&&frameIndex>=0)request.frameIndex=frameIndex;if(Number.isFinite(startSec))request.startSec=Math.max(0,startSec)}
  return request;
}
export function modelNodeProblem(config) {
  if(!config.captureId||!config.topic)return 'Select an image topic first.';
  if(!MODEL_OUTPUTS[config.adapter])return 'Choose a model adapter.';
  if(config.adapter!=='depth-anything'&&!config.modelId)return 'Upload or select model weights.';
  if(config.route==='add'&&!/^\/[A-Za-z0-9_/-]+$/.test(config.outputTopic||''))return 'Output topic must start with / and use letters, digits, underscores or dashes.';
  if(config.route==='add'&&config.outputTopic===config.topic)return 'Choose a new output topic, or select Replace source topic.';
  if(!Number.isFinite(config.confidence)||config.confidence<0||config.confidence>1)return 'Confidence must be from 0 to 1.';
  if(!Number.isInteger(config.imgsz)||config.imgsz<140||config.imgsz>1024)return 'Input size must be 140–1024 pixels.';
  for(const key of ['startSec','durationSec'])if(!Number.isFinite(config[key])||config[key]<0)return 'Time window must be non-negative.';
  for(const key of ['maxFrames','stride'])if(!Number.isSafeInteger(config[key])||config[key]<(key==='stride'?1:0))return 'Frame limit and stride must be whole numbers.';
  const tiled=normalizeTiling(config.tiling??null);if(tiled.error)return tiled.error;
  if(tiled.tiling&&config.adapter==='depth-anything')return 'Tiling applies to detection and segmentation models, not Depth Anything.';
  if(config.adapter==='onnx'){
    const x=config.onnx;if(!x||!Number.isFinite(x.scale))return 'ONNX input scale must be finite.';
    for(const key of ['mean','std'])if(!Array.isArray(x[key])||x[key].length!==3||x[key].some(v=>!Number.isFinite(v)||(key==='std'&&v<=0)))return 'ONNX mean and standard deviation need three finite values; standard deviation must be positive.';
  }
  return '';
}
/** Full-res (Run on max) results are aligned to the proxy by capture clock: each result frame
 * carries alignedOrdinal/alignedGapNs on the node's own topic. A proxy frame shows the result
 * aligned to it, else the nearest full-res result within `nearestResultTolerance`. */
export function alignedResult(job){return !!job?.result?.alignment}
export function nearestResultTolerance(job){
  const t=(job?.result?.frames||[]).map(f=>BigInt(f.timestampNs)).sort((a,b)=>a<b?-1:a>b?1:0),gaps=[];
  for(let i=1;i<t.length;i++)gaps.push(Number(t[i]-t[i-1]));
  gaps.sort((a,b)=>a-b);const median=gaps.length?gaps[gaps.length>>1]:0;
  return BigInt(Math.max(50e6,Math.round(1.5*median)));
}
function alignedFrame(job,current){
  const frames=job.result?.frames||[];if(!frames.length||!/^\d+$/.test(String(current.timestampNs)))return null;
  const now=BigInt(current.timestampNs),abs=v=>v<0n?-v:v;
  const exact=frames.filter(f=>f.alignedOrdinal===current.frameIndex);
  const pool=exact.length?exact:frames;
  let best=null,gap=null;
  for(const f of pool){const g=abs(BigInt(f.timestampNs)-now);if(gap===null||g<gap){best=f;gap=g}}
  if(!exact.length&&gap>nearestResultTolerance(job))return null;
  return {...best,nearest:!exact.length,displayGapNs:String(BigInt(best.timestampNs)-now)};
}
export function modelPreviewFrame(job, current) {
  if(job?.state!=='done'||!current||job.request.captureId!==current.captureId||job.request.topic!==current.topic)return null;
  if(alignedResult(job))return alignedFrame(job,current);
  const frame=job.result?.frames?.find(f=>f.sourceOrdinal===current.frameIndex);
  if(!frame||!/^\d+$/.test(String(frame.timestampNs))||!/^\d+$/.test(String(current.timestampNs)))return null;
  // Browser MCAP clocks are Number-based. Exact clocks remain in the artifact;
  // the ordinal also has to match, so duplicate timestamps never swap frames.
  const gap=BigInt(frame.timestampNs)-BigInt(current.timestampNs);
  return gap>=-4096n&&gap<=4096n?frame:null;
}
// Pick an actual processed source frame when opening a result. Never pair the
// nearest output image with an unrelated PRE frame or a duplicate timestamp.
export function modelPreviewTarget(job, {captureId,topic,frameIndex}, timeline) {
  if(job?.state!=='done'||job.request.captureId!==captureId||job.request.topic!==topic)return null;
  if(alignedResult(job)){
    const rows=(job.result?.frames||[]).filter(f=>Number.isSafeInteger(f.alignedOrdinal)&&timeline?.[f.alignedOrdinal]);
    const best=rows.reduce((b,f)=>!b||Math.abs(f.alignedOrdinal-(frameIndex??0))<Math.abs(b.alignedOrdinal-(frameIndex??0))?f:b,null);
    return best?{...best,sourceOrdinal:best.alignedOrdinal,fullResOrdinal:best.sourceOrdinal}:null;
  }
  const rows=(job.result?.frames||[]).filter(frame=>{
    const entry=timeline?.[frame.sourceOrdinal];
    return Number.isSafeInteger(frame.sourceOrdinal)&&frame.sourceOrdinal>=0&&entry&&
      modelPreviewFrame(job,{captureId,topic,frameIndex:frame.sourceOrdinal,timestampNs:String(entry.recordT??entry.t)})===frame;
  });
  return rows.reduce((best,frame)=>!best||Math.abs(frame.sourceOrdinal-(frameIndex??0))<Math.abs(best.sourceOrdinal-(frameIndex??0))?frame:best,null);
}
export function modelNodeStorageKey(captureId){return `glass-model-nodes:v1:${captureId}`}
export function restoreNodeConfigs(raw,captureId,topics) {
  let rows;try{rows=JSON.parse(raw||'[]')}catch{return []}
  if(!Array.isArray(rows))return [];
  return rows.filter(c=>typeof c?.nodeId==='string'&&/^[a-f0-9-]{36}$/.test(c.nodeId)&&c.captureId===captureId&&topics.includes(c.topic))
    .map(c=>({...modelNodeDefaults(captureId,c.topic,c.nodeId),...c,onnx:{...modelNodeDefaults(captureId,c.topic,c.nodeId).onnx,...c.onnx}}));
}
