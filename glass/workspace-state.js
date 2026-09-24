import {normalizePaneLayout} from './pane-layout.js';
import {edgeKey,remapGraph} from './graph-interactions.js';
import {modelNodeDefaults} from './model-node-state.js';
import {normalizeAnnotationConfig} from './annotation-state.js';

export const WORKSPACE_VERSION=1;
const bad=m=>{throw Object.assign(Error(m),{status:400,statusCode:400})};
const text=(v,n=240)=>typeof v==='string'?v.slice(0,n):'';
const num=(v,d=0,min=0,max=100000)=>Number.isFinite(v)?Math.max(min,Math.min(max,v)):d;
const list=(v,n=2000)=>{if(!Array.isArray(v))return [];if(v.length>n)bad('Workspace contains too many items');return v};
const identifier=v=>typeof v==='string'&&/^[A-Za-z0-9_.:-]{1,200}$/.test(v)?v:bad('Invalid workspace reference');
const uuid=v=>/^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/.test(v||'')?v:bad('Invalid model node id');
const topic=v=>typeof v==='string'&&v.startsWith('/')&&v.length<=512?v:bad('Invalid workspace topic');
const filename=v=>text(v,500).split(/[\\/]/).at(-1)||'Unnamed recording';
const plain=v=>v&&typeof v==='object'&&!Array.isArray(v)?v:{};
function safeJson(v,depth=0){
 if(depth>12)bad('Workspace nesting exceeds limit');
 if(v===null||typeof v==='boolean'||typeof v==='string')return typeof v==='string'?v.slice(0,2048):v;
 if(typeof v==='number')return Number.isFinite(v)?v:null;
 if(Array.isArray(v))return list(v,3000).map(x=>safeJson(x,depth+1));
 const out={};for(const [k,x]of Object.entries(plain(v))){if(['__proto__','constructor','prototype'].includes(k))bad('Invalid workspace key');out[k]=safeJson(x,depth+1)}return out;
}
export function normalizeNodeBox(v={}){v=plain(v);return {x:num(v.x),y:num(v.y),width:num(v.width,260,120,4000),height:num(v.height,0,0,4000)}}
function modelConfig(v,ids){
 const nodeId=uuid(v.nodeId),captureId=identifier(v.captureId);if(!ids.has(captureId))bad('Model refers to an absent recording');
 const t=topic(v.topic),base=modelNodeDefaults(captureId,t,nodeId),adapter=['auto','onnx','depth-anything'].includes(v.adapter)?v.adapter:'auto';
 const x=plain(v.onnx),norm=(a,d)=>Array.isArray(a)&&a.length===3&&a.every(Number.isFinite)?[...a]:[...d];
 const modelId=text(v.modelId,512);if(modelId&&(modelId.startsWith('/')||modelId.includes('://')||/^[A-Za-z]:/.test(modelId)))bad('Models must use registry ids, not paths or URLs');
 // Custom node instances are model nodes bound to a saved custom node TYPE (custom-nodes.mjs).
 const customNodeId=typeof v.customNodeId==='string'&&/^[a-z0-9][a-z0-9-]{1,63}$/.test(v.customNodeId)?v.customNodeId:null;
 return {...base,adapter,modelId,requiredModel:filename(v.requiredModel||modelId||'').replace(/^Unnamed recording$/,''),...(customNodeId?{customNodeId}:{}),
  output:['overlay','labels','confidence','depth','json'].includes(v.output)?v.output:base.output,
  route:v.route==='replace'?'replace':'add',outputTopic:topic(v.outputTopic||base.outputTopic),
  confidence:num(v.confidence,.25,0,1),imgsz:Math.round(num(v.imgsz,512,140,1024)),device:['auto','mps','cpu'].includes(v.device)?v.device:'auto',
  startSec:num(v.startSec,0,0,1e9),durationSec:num(v.durationSec,0,0,1e9),stride:Math.round(num(v.stride,1,1,10000)),maxFrames:Math.round(num(v.maxFrames,0,0,1e7)),
  x:num(v.x),y:num(v.y),width:num(v.width,310,220,2000),height:num(v.height,0,0,2000),
  inputConnected:v.inputConnected!==false,depthEnhancement:!!v.depthEnhancement,depthSourceTopic:v.depthSourceTopic?topic(v.depthSourceTopic):null,requiresAlignedColor:!!v.requiresAlignedColor,depthReferenceConnected:v.depthReferenceConnected!==false,
  lastJobId:typeof v.lastJobId==='string'?uuid(v.lastJobId):null,connected:!!v.connected,
  onnx:{task:['segmentation','depth','image','tensor'].includes(x.task)?x.task:'segmentation',layout:x.layout==='NHWC'?'NHWC':'NCHW',outputLayout:x.outputLayout==='NHWC'?'NHWC':'NCHW',scale:num(x.scale,1/255,-1e6,1e6),mean:norm(x.mean,[0,0,0]),std:norm(x.std,[1,1,1]),inputName:text(x.inputName),outputName:text(x.outputName)}};
}
export function normalizeWorkspaceState(raw={}){
 const state=plain(raw);if(state.version!=null&&state.version!==1)bad('Unsupported workspace state version');
 const ids=new Set();const captures=list(state.captures,100).map(v=>{
  const captureId=identifier(v.captureId);if(ids.has(captureId))bad('Duplicate recording reference');ids.add(captureId);
  const identity=plain(v.identity);return {captureId,ref:v.ref?.id?{provider:'catalog',id:identifier(v.ref.id)}:null,
   identity:{name:filename(identity.name),kind:['mcap','bag','video','srt'].includes(identity.kind)?identity.kind:'mcap',bytes:Number.isSafeInteger(identity.bytes)&&identity.bytes>=0?identity.bytes:null},
   inFlow:v.inFlow!==false,sourceBox:normalizeNodeBox(v.sourceBox),dataBox:normalizeNodeBox(v.dataBox),dataExpanded:!!v.dataExpanded,
   removedTopics:[...new Set(list(v.removedTopics).map(topic))],
   topics:list(v.topics).map(row=>({topic:topic(row.topic),box:normalizeNodeBox(row.box),expanded:!!row.expanded}))};
 });
 const bound=captures.filter(c=>c.ref).map(c=>c.ref.id);if(new Set(bound).size!==bound.length)bad('Different recording references must be linked to different media');
 const models=list(state.models,500).map(m=>modelConfig(m,ids));if(new Set(models.map(m=>m.nodeId)).size!==models.length)bad('Duplicate model node id');
 const w=plain(state.weave),sources=list(w.sources,100).filter(s=>ids.has(s.captureId)).map(s=>({captureId:s.captureId,topics:[...new Set(list(s.topics).map(topic))],prefix:text(s.prefix,240),role:s.role==='thermal'?'thermal':'color'}));
 const replacements=list(w.replacements,500).filter(r=>ids.has(r.sourceId)).map(r=>({runId:uuid(r.runId),sourceId:r.sourceId,sourceTopic:topic(r.sourceTopic)}));
 const reviews=list(state.reviews,100).filter(r=>ids.has(r.captureId)).map(r=>({captureId:r.captureId,topic:r.topic?topic(r.topic):null,frameIndex:Math.round(num(r.frameIndex,0,0,1e9)),relativeSec:num(r.relativeSec,0,0,1e9),
  markers:list(r.markers).map(m=>({topic:topic(m.topic),frame:Math.round(num(m.frame,0,0,1e9)),relativeSec:num(m.relativeSec,0,0,1e9),name:text(m.name,80)}))}));
 const graph=normalizeGraph(state.graph,{captures,models,sources});
 for(const m of models){m.inputConnected=graph.edges.some(e=>e.to.kind==='model'&&e.to.nodeId===m.nodeId&&!e.to.port);m.depthReferenceConnected=graph.edges.some(e=>e.to.kind==='model'&&e.to.nodeId===m.nodeId&&e.to.port==='depth-reference');m.connected=graph.edges.some(e=>e.from.kind==='model'&&e.from.nodeId===m.nodeId)}
 return {version:1,captures,models,graph,weave:{kind:w.kind==='videos'?'videos':'topics',sources,replacements,startSec:num(w.startSec,0,0,1e9),durationSec:num(w.durationSec,0,0,1e9),fps:num(w.fps,2,.1,30),maxFrames:Math.round(num(w.maxFrames,0,0,1e7)),srt:ids.has(w.srt)?w.srt:''},
  reviews,view:{captureId:ids.has(state.view?.captureId)?state.view.captureId:null,mode:['flow','map','weave'].includes(state.view?.mode)?state.view.mode:'flow',mapMode:state.view?.mapMode==='3d'?'3d':'2d',modelNodeId:models.some(m=>m.nodeId===state.view?.modelNodeId)?state.view.modelNodeId:null},
  canvas:{zoom:num(state.canvas?.zoom,1,.001,1.5),origin:{x:num(state.canvas?.origin?.x,0,0,1e9),y:num(state.canvas?.origin?.y,0,0,1e9)},scrollLeft:num(state.canvas?.scrollLeft,0,0,1e9),scrollTop:num(state.canvas?.scrollTop,0,0,1e9)},collector:state.collector?normalizeNodeBox(state.collector):null,
  notes:list(state.notes,100).map(n=>({id:identifier(n.id),text:text(n.text,10000),box:normalizeNodeBox(n.box)})),panes:normalizePaneLayout(safeJson(state.panes||{}))};
}
// Explicit edges are authoritative. Older documents migrate their prior selections once.
export function normalizeGraph(raw,{captures,models,sources=[]}){
 if(raw?.version!=null&&raw.version!==1)bad('Unsupported graph version');
 const ids=new Set(captures.map(c=>c.captureId)),modelIds=new Set(models.map(m=>m.nodeId));
 const slam=list(raw?.slam,100).map(n=>({id:identifier(n.id),captureId:identifier(n.captureId),topic:n.topic?topic(n.topic):null,box:normalizeNodeBox(n.box)}));
 if(slam.some(n=>!ids.has(n.captureId)))bad('SLAM node refers to absent recording');
 if(new Set(slam.map(n=>n.id)).size!==slam.length)bad('Duplicate SLAM node');
 // Advanced SLAM viewer: a 3-port node (depth/pose/colour). Feed connectivity is carried by the
 // edges; the node persists only its non-edge config (pose fusion mode, the iPad fill track, and
 // which feeds toggle their NN output in).
 const slamViewers=list(raw?.slamViewers,100).map(n=>({id:identifier(n.id),captureId:identifier(n.captureId),box:normalizeNodeBox(n.box),
  poseMode:['colmap','ipad','fused'].includes(n.poseMode)?n.poseMode:'colmap',
  poseFill:n.poseFill&&typeof n.poseFill==='object'&&!Array.isArray(n.poseFill)?{captureId:identifier(n.poseFill.captureId),topic:topic(n.poseFill.topic)}:null,
  nn:{depth:!!(n.nn&&n.nn.depth),color:!!(n.nn&&n.nn.color)}}));
 if(slamViewers.some(n=>!ids.has(n.captureId)))bad('SLAM viewer refers to absent recording');
 if(slamViewers.some(n=>n.poseFill&&!ids.has(n.poseFill.captureId)))bad('SLAM viewer fill track refers to absent recording');
 if(new Set(slamViewers.map(n=>n.id)).size!==slamViewers.length)bad('Duplicate SLAM viewer');
 const slamViewerIds=new Set(slamViewers.map(n=>n.id));
 // Annotation nodes: input is a model node's output edge; config is the node's settings.
 const annotations=list(raw?.annotations,100).map(n=>({id:identifier(n.id),captureId:identifier(n.captureId),box:normalizeNodeBox(n.box),config:normalizeAnnotationConfig(n.config&&typeof n.config==='object'?n.config:{})}));
 if(annotations.some(n=>!ids.has(n.captureId)))bad('Annotation node refers to absent recording');
 if(new Set(annotations.map(n=>n.id)).size!==annotations.length)bad('Duplicate annotation node');
 const annotationIds=new Set(annotations.map(n=>n.id));
 const endpoint=e=>{
  if(e?.kind==='weave')return {kind:'weave'};
  if(e?.kind==='model'&&modelIds.has(e.nodeId)){if(e.port!=null&&e.port!=='depth-reference')bad('Unknown model input port');return {kind:'model',nodeId:e.nodeId,...(e.port?{port:e.port}:{})}}
  if(e?.kind==='slam'&&slam.some(n=>n.id===e.nodeId))return {kind:'slam',nodeId:e.nodeId};
  if(e?.kind==='annotation'&&annotationIds.has(e.nodeId))return {kind:'annotation',nodeId:e.nodeId};
  if(e?.kind==='slam-viewer'&&slamViewerIds.has(e.nodeId)){if(!['depth','pose','color'].includes(e.port))bad('Unknown SLAM viewer input port');return {kind:'slam-viewer',nodeId:e.nodeId,port:e.port}}
  if(['topic','capture'].includes(e?.kind)&&ids.has(e.captureId)){
   if(e.kind==='topic'&&captures.find(c=>c.captureId===e.captureId).removedTopics.includes(e.topic))bad('Edge refers to removed topic');
   return {kind:e.kind,captureId:e.captureId,...(e.kind==='topic'?{topic:topic(e.topic)}:{})};
  }
  bad('Dangling graph endpoint');
 };
 let rows=raw?.edges;
 if(raw==null){rows=[];for(const s of sources)for(const t of s.topics)if(!captures.find(c=>c.captureId===s.captureId)?.removedTopics.includes(t))rows.push({from:{kind:'topic',captureId:s.captureId,topic:t},to:{kind:'weave'}});
  for(const m of models){if(m.depthEnhancement&&m.depthReferenceConnected&&m.depthSourceTopic)rows.push({from:{kind:'topic',captureId:m.captureId,topic:m.depthSourceTopic},to:{kind:'model',nodeId:m.nodeId,port:'depth-reference'}});if(m.inputConnected&&!(m.depthEnhancement&&m.requiresAlignedColor))rows.push({from:{kind:'topic',captureId:m.captureId,topic:m.topic},to:{kind:'model',nodeId:m.nodeId}});if(m.connected)rows.push({from:{kind:'model',nodeId:m.nodeId},to:{kind:'weave'}})}
 }
 const edges=list(rows,4000).map(e=>{const from=endpoint(e.from),to=endpoint(e.to),m=to.kind==='model'?models.find(m=>m.nodeId===to.nodeId):null;if(!to.port&&m?.depthEnhancement&&m.requiresAlignedColor&&from.topic===m.depthSourceTopic)to.port='depth-reference';return {from,to}}),keys=new Set(),inputs=new Set();
 for(const e of edges){if(!((e.from.kind==='topic'&&['model','weave','slam','slam-viewer'].includes(e.to.kind))||(e.from.kind==='model'&&['weave','slam-viewer','annotation'].includes(e.to.kind))||(e.from.kind==='capture'&&['slam','slam-viewer'].includes(e.to.kind))))bad('Incompatible graph ports');
  if(e.from.port)bad('Depth reference is an input, not an output');const k=edgeKey(e);if(keys.has(k))bad('Duplicate graph edge');keys.add(k);
  if(['model','slam','slam-viewer','annotation'].includes(e.to.kind)){const input=e.to.kind+e.to.nodeId+(e.to.port||'input');if(inputs.has(input))bad('Input already connected');inputs.add(input);
   // The advanced viewer's three feeds may come from different recordings (grounded depth, a
   // COLMAP pose MCAP, a thermal sidecar), so it is exempt from the single-capture input check.
   if(!['slam-viewer','annotation'].includes(e.to.kind)){const n=e.to.kind==='model'?models.find(m=>m.nodeId===e.to.nodeId):slam.find(n=>n.id===e.to.nodeId);
    if(n.captureId!==e.from.captureId||(e.to.kind==='model'&&(e.to.port==='depth-reference'?(!n.depthEnhancement||n.depthSourceTopic!==e.from.topic):n.topic!==e.from.topic)))bad('Graph input disagrees with node source');}
  }
 }
 return {version:1,edges,slam,slamViewers,annotations};
}
export function shareWorkspaceDocument(name,state){
 const normalized=normalizeWorkspaceState(state), mapping=new Map(normalized.captures.map((c,i)=>[c.captureId,`media-${i+1}`]));
 const shared={...normalized,graph:remapGraph({...normalized.graph,edges:normalized.graph.edges.filter(e=>e.from.kind!=='model')},mapping),captures:normalized.captures.map(c=>({...c,captureId:mapping.get(c.captureId),ref:null})),
  models:normalized.models.map(m=>({...m,captureId:mapping.get(m.captureId),requiredModel:m.requiredModel||m.modelId?filename(m.requiredModel||m.modelId):'',modelId:'',lastJobId:null,connected:false})),
  reviews:normalized.reviews.map(r=>({...r,captureId:mapping.get(r.captureId)})),
  view:{...normalized.view,captureId:mapping.get(normalized.view.captureId)||null,modelNodeId:null},
  weave:{...normalized.weave,sources:normalized.weave.sources.map(s=>({...s,captureId:mapping.get(s.captureId)})),replacements:[],srt:mapping.get(normalized.weave.srt)||''}};
 return {schema:'arachnid.workspace.share',version:1,name:text(name,120)||'Shared workspace',sharedAt:new Date().toISOString(),mediaIncluded:false,modelsIncluded:false,state:normalizeWorkspaceState(shared)};
}
export function readSharedWorkspace(raw){
 if(raw?.schema!=='arachnid.workspace.share'||raw.version!==1)bad('Choose a supported .arachnid-workspace.json file');
 // Shared input is always treated as a recipe: it cannot restore private local
 // bindings, trusted job ids, or connections even if someone adds them by hand.
 return shareWorkspaceDocument(text(raw.name,120),normalizeWorkspaceState(raw.state));
}
export function relinkWorkspaceCapture(state,captureId,item){
 const next=normalizeWorkspaceState(state),record=next.captures.find(c=>c.captureId===captureId);if(!record)bad('Recording reference is missing');
 if(!item?.id||item.kind!==record.identity.kind)bad('Choose a recording of the same file type');
 record.ref={provider:'catalog',id:identifier(item.id)};
 return next;
}
export function topicIsVisual(channel,schema=''){
 if(schema&&/(?:normal|tensor|pointcloud|vector|imu|pose|camerainfo)/i.test(schema))return false;
 return /(?:^|[\/.:])(?:CompressedImage|Image|ColorFrame|DepthImage)$/.test(schema)||(/^\/(?:.*\/)?(?:color|rgb|depth|thermal)(?:\/image)?$/i.test(channel.topic)&&!/metadata|camera_info/.test(channel.topic));
}
