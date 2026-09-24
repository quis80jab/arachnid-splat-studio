// Pure, DOM-free state for the Annotation node (browser + node:test).
export const ANNOTATION_MODES=[['colored','Colored · overlay + count legend'],['masked','Masked · class-index PNG'],['json','JSON · COCO + YOLO-seg'],['all','All three']];
export function outputsForMode(mode){return mode==='all'?['colored','masked','json']:['colored','masked','json'].includes(mode)?[mode]:['colored']}
export function modeForOutputs(outputs=[]){const s=new Set(outputs);return s.size===3?'all':s.has('masked')?'masked':s.has('json')?'json':'colored'}
export function annotationDefaults(){return {mode:'colored',confidence:0.25,minArea:0,classes:null,binaryMasks:false}}
/** Sanitize a persisted/edited node config. `classes` null = every class. */
export function normalizeAnnotationConfig(raw={}){
  const d=annotationDefaults(),num=(v,lo,hi,fallback)=>typeof v==='number'&&Number.isFinite(v)&&v>=lo&&v<=hi?v:fallback;
  return {mode:ANNOTATION_MODES.some(([m])=>m===raw.mode)?raw.mode:d.mode,confidence:num(raw.confidence,0,1,d.confidence),
    minArea:Number.isSafeInteger(raw.minArea)&&raw.minArea>=0&&raw.minArea<=1e8?raw.minArea:d.minArea,
    classes:Array.isArray(raw.classes)?[...new Set(raw.classes.filter(c=>Number.isSafeInteger(c)&&c>=0&&c<4096))].sort((a,b)=>a-b):null,
    binaryMasks:raw.binaryMasks===true,...(typeof raw.lastExportId==='string'&&/^[a-f0-9-]{36}$/.test(raw.lastExportId)?{lastExportId:raw.lastExportId}:{})};
}
/** Settings sent to the server (export body). */
export function exportSettings(config){const c=normalizeAnnotationConfig(config);return {confidence:c.confidence,minArea:c.minArea,classes:c.classes,outputs:outputsForMode(c.mode),binaryMasks:c.binaryMasks}}
/** Query string for the summary / frame-preview endpoints. */
export function settingsQuery(config){const c=normalizeAnnotationConfig(config),q=new URLSearchParams({confidence:String(c.confidence),minArea:String(c.minArea)});if(c.classes)q.set('classes',c.classes.join(','));return q.toString()}
/** "crack 3 · corrosion 1" for one frame's counts (every selected class, zeros included). */
export function countsLabel(counts,selected){if(!selected?.length)return 'No classes selected';return selected.map(c=>`${c.name} ${counts?.[c.modelClassId]??0}`).join(' · ')}
/** Nearest summary frame to an absolute capture time (ns, BigInt-safe strings). */
export function nearestFrameIndex(frames,timeNs){
  if(!frames?.length||timeNs==null)return -1;const t=BigInt(timeNs);let best=-1,bestGap=null;
  frames.forEach((f,i)=>{const d=BigInt(f.timestampNs)-t,g=d<0n?-d:d;if(bestGap==null||g<bestGap){best=i;bestGap=g}});return best;
}
export function frameIndexForOrdinal(frames,ordinal){return frames?.findIndex(f=>f.sourceOrdinal===ordinal)??-1}
/** Next/previous frame with at least one counted instance; -1 when none. */
export function nextDetection(frames,from,direction=1){
  for(let i=from+direction;i>=0&&i<(frames?.length||0);i+=direction)if(frames[i].total>0)return i;return -1;
}
/** A done-job-shaped object the review dock's PRE/POST pane can render (preview = colored overlay). */
export function reviewJob(summary,{runId,output,modelName,config}){
  const q=settingsQuery(config);
  return {id:runId,state:'done',request:{captureId:summary.source.captureId,topic:summary.source.topic,output:'annotations',modelId:summary.source.model?.id||''},
    model:{name:`Annotations · ${modelName||summary.source.model?.name||'model'}`},output:output||{url:'#',name:'model output'},
    result:{frames:summary.frames.map(f=>({sourceOrdinal:f.sourceOrdinal,timestampNs:f.timestampNs,width:f.width,height:f.height,preview:`/api/annotations/source/${runId}/frames/${f.index}.png?${q}`}))}};
}
/** Stacked per-class bar heights for the counts timeline (0..1 of the busiest frame). */
export function timelineBars(frames,selected){
  const max=Math.max(1,...(frames||[]).map(f=>f.total));
  return (frames||[]).map(f=>{let y=0;return selected.map(c=>{const n=f.counts?.[c.modelClassId]||0,bar={modelClassId:c.modelClassId,from:y/max,to:(y+n)/max};y+=n;return bar}).filter(b=>b.to>b.from)});
}
