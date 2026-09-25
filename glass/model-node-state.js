export const MODEL_OUTPUTS = {
  auto: [['overlay','Annotated image'],['labels','Class labels'],['confidence','Confidence mask'],['json','Predictions · JSON']],
  'depth-anything': [['depth','Relative depth · float32']],
  rfdetr: [['overlay','Annotated image'],['labels','Class labels'],['confidence','Confidence mask'],['json','Predictions · JSON']],
  onnx: [['overlay','Image / segmentation overlay'],['labels','Class labels'],['confidence','Confidence mask'],['depth','Relative depth · float32'],['json','Tensor / predictions · JSON']],
};
export function availableModelOutputs(adapter,{task,onnxTask}={}){
  const all=MODEL_OUTPUTS[adapter]||[];
  const allowed=adapter==='onnx'?{segmentation:['overlay','labels','confidence','json'],depth:['depth','overlay','json'],image:['overlay','json'],tensor:['json']}[onnxTask]
    :['auto','rfdetr'].includes(adapter)&&['detect','classify','pose','obb'].includes(task)?['overlay','json']:null;
  return allowed?all.filter(([id])=>allowed.includes(id)):all;
}
export function modelNodeDefaults(captureId, topic, id) {
  return {nodeId:id,captureId,topic,adapter:'auto',modelId:'',output:'overlay',route:'add',
    outputTopic:`/nn/${topic.split('/').filter(Boolean).join('_')}/${id.slice(0,8)}`,
    confidence:0.25,imgsz:512,device:'auto',startSec:0,durationSec:0,stride:1,maxFrames:0,
    onnx:{task:'segmentation',layout:'NCHW',outputLayout:'NCHW',scale:1/255,mean:[0,0,0],std:[1,1,1],inputName:'',outputName:''}};
}
export function modelNodeRequest(config, {preview=false, startSec, frameIndex}={}) {
  const request={...config,onnx:{...config.onnx},outputTopic:config.route==='replace'?config.topic:config.outputTopic};
  delete request.route;delete request.lastJobId;delete request.connected;delete request.x;delete request.y;
  if(config.adapter==='depth-anything'){request.modelId='da3-small';request.output='depth'}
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
  if(config.adapter==='onnx'){
    const x=config.onnx;if(!x||!Number.isFinite(x.scale))return 'ONNX input scale must be finite.';
    for(const key of ['mean','std'])if(!Array.isArray(x[key])||x[key].length!==3||x[key].some(v=>!Number.isFinite(v)||(key==='std'&&v<=0)))return 'ONNX mean and standard deviation need three finite values; standard deviation must be positive.';
  }
  return '';
}
export function modelPreviewFrame(job, current) {
  if(job?.state!=='done'||!current||job.request.captureId!==current.captureId||job.request.topic!==current.topic)return null;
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
