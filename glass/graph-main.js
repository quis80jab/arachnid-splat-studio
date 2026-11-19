import {mountGraphInteractions,visibleCanvasPoint,fitCanvasBounds,freeNodePosition,connectedTopics,remapGraph,edgeKey} from './graph-interactions.js';
import {bindRecording,clearRecording,showRecoveredTrack,setModelNodePreview,getViewedFrame,captureWorkspaceReviews,restoreWorkspaceReviews,captureWorkspaceView,restoreMapMode} from './transport.js';
import {normalizeWorkspaceState,topicIsVisual} from './workspace-state.js';
import {mountWorkspaceUI} from './workspace-ui.js';
import {mountPaneControls} from './pane-controls.js';
import {mountModelNodes} from './model-node-ui.js';
import {mountCustomNodes} from './custom-node-ui.js';
import {mountAnnotationNodes} from './annotation-node-ui.js';
import {createWorkspaceImports,topicEntriesForView} from './workspace-imports.js';
import {IndexedMcapSource} from './reader/scan-viewer.js';
import {mountWeave} from './weave-ui.js';
import {showReconstruction} from './reconstruction-ui.js';
import {mountReconstructionWorkerIndicator} from './reconstruction-run-ui.js';
import {renderSourceProblem} from './source-access-ui.js';
import {uploadCaptureFile} from './capture-upload.js';
import {importCloudCapture,mountImportProgress} from './import-progress.js';
import {sourceKey,normalizeLibrary,rememberItems,toggleFavorite,createFolder,moveItems,itemsInCollection,selectionAfterClick} from './library-state.js';
import {renderSourceThumbnail} from './source-thumbnail.js';
import {recordingHasDepth,noDepthReason} from './ros2-odometry.js';
const space=document.querySelector('#space'),plane=document.querySelector('#graph-plane');
mountReconstructionWorkerIndicator(document.querySelector('header'));
const edges=document.createElementNS('http://www.w3.org/2000/svg','svg');edges.id='edges';plane.prepend(edges);
let links=[],collector=null,activeRecord=null,nextLane=0,loadingWorkspace=false;
const slamNodes=new Map();
const slamViewerNodes=new Map();
const css=document.createElement('link');css.rel='stylesheet';css.href='./graph-interactions.css';document.head.append(css);
const graph=mountGraphInteractions({space,plane,getZoom:()=>window.getGraphZoom(),onConnect:connectPorts,onChange:()=>document.dispatchEvent(new Event('workspace-change'))});
window.fitGraphNodes=nodes=>{const boxes=nodes.filter(n=>n.isConnected&&!n.hidden).map(n=>({x:n.offsetLeft,y:n.offsetTop,width:n.offsetWidth,height:n.offsetHeight}));const fit=fitCanvasBounds(boxes,{width:space.clientWidth,height:space.clientHeight});if(!fit)return;plane.style.minWidth=fit.planeWidth+'px';plane.style.minHeight=fit.planeHeight+'px';window.setGraphOrigin(fit.origin);window.setGraphZoom(fit.zoom);space.scrollLeft=fit.scrollLeft;space.scrollTop=fit.scrollTop;document.dispatchEvent(new Event('graph-layout'));document.dispatchEvent(new Event('workspace-change'))};
let recordingSelection=null;window.getStudioRecordingSelection=()=>recordingSelection;
function announceRecording(record,topic=null,event='studio-recording-selected'){const detail={capture:record.item,source:record.source,topic:topic||''};recordingSelection=detail;window.studioRecordingSelection=detail;document.dispatchEvent(new CustomEvent(event,{detail,bubbles:true}))}
function registerPort(node,direction,endpoint,label,element){const p=element||document.createElement('button');p.type='button';p.textContent=direction==='out'?'›':'‹';if(!element)node.append(p);p.dataset.graphInput=endpoint.port||'input';graph.registerPort(p,{direction,endpoint,label,node});return p}
function semantic(node){if(node.dataset.kind==='collector')return {kind:'weave'};if(node.dataset.kind==='model')return {kind:'model',nodeId:node.dataset.modelNodeId};if(node.dataset.kind==='annotation')return {kind:'annotation',nodeId:node.dataset.annotationNodeId};if(node.dataset.kind==='slam-preview')return {kind:'slam',nodeId:node.dataset.slamId};if(node.dataset.kind==='slam-viewer')return {kind:'slam-viewer',nodeId:node.dataset.slamViewerId};if(node.dataset.topic)return {kind:'topic',captureId:node.dataset.captureId,topic:node.dataset.topic};if(node.dataset.captureId)return {kind:'capture',captureId:node.dataset.captureId};return null}
function editableEdges(){return links.filter(l=>l.edge&&l.a.isConnected&&l.b.isConnected).map(l=>l.edge)}
function syncWeave(){weave.setTopicConnections(connectedTopics(editableEdges()));document.dispatchEvent(new Event('workspace-change'))}
function removeLink(link,{notify=true}={}){if(!links.includes(link))return;links=links.filter(l=>l!==link);link.path.remove();link.remove?.remove();if(notify)link.onDisconnect?.();redraw();syncWeave()}
function disconnectNode(node){for(const link of [...links])if(link.a===node||link.b===node)removeLink(link)}
function disconnectTopic(captureId,topic){for(const link of [...links])if(link.edge?.from.kind==='topic'&&link.edge.from.captureId===captureId&&link.edge.from.topic===topic&&link.edge.to.kind==='weave')removeLink(link)}
async function connectTopic(record,topic){if(!['mcap','bag'].includes(record.item.kind))throw Error('Only MCAP and rosbag topics can be woven');const node=record.topics.get(topic);if(!node)throw Error('Topic is absent from this graph');await weave.add(record.item,[],{quiet:true,description:{topics:[...record.source.channels].map(([id,c])=>({topic:c.topic,count:record.source.chanTimeline.get(id)?.length||0}))}});connect(node,ensureCollector(),'topic-weave-edge');syncWeave()}
async function connectPorts(output,input){if(loadingWorkspace)throw Error('Workspace is opening. Connect after restoration finishes.');const a=output.endpoint,b=input.endpoint;if(a.kind==='topic'){const record=[...imports.records.values()].find(r=>r.item.id===a.captureId);if(!record)throw Error('Recording is unavailable');if(b.kind==='weave')return connectTopic(record,a.topic);if(b.kind==='model')return b.port==='depth-reference'?modelNodes.attachDepthReference(b.nodeId,record,a.topic):customNodes.has(b.nodeId)?customNodes.attachInput(b.nodeId,record,a.topic):modelNodes.attachInput(b.nodeId,record,a.topic);if(b.kind==='slam')return attachSlam(slamNodes.get(b.nodeId),record,a.topic);if(b.kind==='slam-viewer')return attachSlamFeed(slamViewerNodes.get(b.nodeId),record,a.topic,b.port)}if(a.kind==='model'&&b.kind==='annotation')return annotationNodes.attachModel(b.nodeId,a.nodeId);if(a.kind==='model'&&b.kind==='weave')return customNodes.has(a.nodeId)?customNodes.connectOutput(a.nodeId):modelNodes.connectOutput(a.nodeId);if(a.kind==='model'&&b.kind==='slam-viewer')return attachSlamModelFeed(slamViewerNodes.get(b.nodeId),a.nodeId,b.port);if(a.kind==='capture'){const record=[...imports.records.values()].find(r=>r.item.id===a.captureId);if(b.kind==='slam')return attachSlam(slamNodes.get(b.nodeId),record,null);if(b.kind==='slam-viewer')return attachSlamFeed(slamViewerNodes.get(b.nodeId),record,null,b.port)}throw Error('These ports cannot be connected')}
function removeTopic(record,topic){const n=record.topics.get(topic);if(!n)return;disconnectNode(n);record.removedTopics.add(topic);record.topics.delete(topic);record.nodes.delete(n);record.dataTopics=record.dataTopics.filter(v=>v!==n);n.remove();redraw();document.dispatchEvent(new Event('workspace-change'))}
function attachSlam(entry,record,topic,{announce=true}={}){if(!entry||!record)throw Error('SLAM source unavailable');for(const l of [...links])if(l.b===entry.node&&l.edge)removeLink(l);entry.record=record;entry.topic=topic;connect(topic?record.topics.get(topic):record.node,entry.node,'slam-input-edge',{onDisconnect:()=>{entry.connected=false}});entry.connected=true;if(announce)announceRecording(record,topic,'studio-slam-preview')}
function addSlam(record,topic=null,saved=null){const id=saved?.id||crypto.randomUUID(),source=(topic?record.topics.get(topic):null)||record.node;const node=card('SLAM preview','Inspect available poses and supported image feeds. This preview does not run reconstruction.',source.offsetLeft+390,source.offsetTop+100,'slam-preview');node.dataset.slamId=id;node.classList.add('slam-preview');const entry={id,node,record,topic,connected:false};slamNodes.set(id,entry);registerPort(node,'in',{kind:'slam',nodeId:id},'SLAM recording / topic input');const open=document.createElement('button');open.className='btn';open.textContent='Open SLAM preview';open.onclick=()=>entry.connected?announceRecording(entry.record,entry.topic,'studio-slam-preview'):window.toast('Connect a recording or topic to this preview');node.querySelector('.body').append(open);node.querySelector('.head button').onclick=()=>{disconnectNode(node);node.remove();slamNodes.delete(id);document.dispatchEvent(new Event('workspace-change'))};if(saved)place(node,saved.box);else{attachSlam(entry,record,topic);placeCreatedNode(entry)}return entry}

// ===================== ADVANCED SLAM VIEWER (3 typed inputs) =====================
// depth ⊕ pose ⊕ colour → an accumulated posed point cloud. Each feed is a topic, a metric-
// grounded /arachnid/depth_grounded stream, or an NN output that replaces the feed (toggleable).
const GROUNDED_DEPTH_TOPIC='/arachnid/depth_grounded';
const recordItem=id=>[...imports.records.values()].find(r=>r.item.id===id)?.item||null;
function detachSlamFeedEdge(entry,port){for(const l of [...links])if(l.b===entry.node&&l.edge?.to.kind==='slam-viewer'&&l.edge.to.port===port)removeLink(l,{notify:false});entry.edges[port]=null}
function attachSlamFeed(entry,record,topic,port){
 if(!entry)throw Error('Advanced SLAM viewer unavailable');
 if(!['depth','pose','color'].includes(port))throw Error('Unknown SLAM viewer feed port');
 if(!record)throw Error('Recording is unavailable');
 let t=topic;
 if(!t){const pick=re=>[...record.topics.keys()].find(k=>re.test(k));t=port==='depth'?pick(/depth/i):port==='color'?pick(/color|rgb|thermal|image/i):pick(/pose/i);if(!t)throw Error(`No ${port} topic in ${record.item.name}; connect a specific topic`)}
 const source=record.topics.get(t);if(!source)throw Error('Topic is absent from this graph');
 detachSlamFeedEdge(entry,port);
 entry.feeds[port]={type:'topic',captureId:record.item.id,topic:t,grounded:t===GROUNDED_DEPTH_TOPIC};
 entry.edges[port]=connect(source,entry.node,`slam-${port}-edge`,{onDisconnect:()=>{entry.feeds[port]=null;entry.edges[port]=null;updateSlamViewer(entry);document.dispatchEvent(new Event('workspace-change'))}});
 updateSlamViewer(entry);document.dispatchEvent(new Event('workspace-change'));
}
function attachSlamModelFeed(entry,modelNodeId,port){
 if(!entry)throw Error('Advanced SLAM viewer unavailable');
 if(!['depth','color'].includes(port))throw Error(port==='pose'?'The pose feed takes a pose source, not a model output':'Unknown SLAM viewer feed port');
 if(!modelNodes.describe(modelNodeId))throw Error('Only NN / Transformer model nodes can replace a SLAM feed');
 const modelNode=plane.querySelector(`[data-model-node-id="${modelNodeId}"]`);if(!modelNode)throw Error('Model node is not in the graph');
 detachSlamFeedEdge(entry,port);
 entry.feeds[port]={type:'model',modelNodeId,nnEnabled:true};
 entry.edges[port]=connect(modelNode,entry.node,`slam-${port}-edge`,{onDisconnect:()=>{entry.feeds[port]=null;entry.edges[port]=null;updateSlamViewer(entry);document.dispatchEvent(new Event('workspace-change'))}});
 updateSlamViewer(entry);document.dispatchEvent(new Event('workspace-change'));
}
function resolveSlamFeed(feed,port){
 if(!feed)return null;
 if(feed.type==='topic'){const it=recordItem(feed.captureId);if(!it)throw Error(`The ${port} recording is no longer imported`);return {ref:{url:it.url,kind:it.kind,id:it.id,name:it.name},topic:feed.topic,mode:feed.grounded||feed.topic===GROUNDED_DEPTH_TOPIC?'grounded':'topic'}}
 if(feed.type==='model'){const info=modelNodes.describe(feed.modelNodeId);if(!info)throw Error(`The ${port} model node is unavailable`);
  if(feed.nnEnabled){if(!info.done||!info.output)throw Error(`Run the ${port} NN (or its “Run on max”) before using its output`);return {ref:{url:info.output.url,kind:info.output.kind,id:info.output.id,name:info.output.name},topic:info.outputTopic,mode:'model'}}
  const it=recordItem(info.captureId);if(!it)throw Error(`The ${port} model's source recording is no longer imported`);return {ref:{url:it.url,kind:it.kind,id:it.id,name:it.name},topic:info.topic,mode:info.topic===GROUNDED_DEPTH_TOPIC?'grounded':'topic'}}
 return null;
}
// The recording's own metric visual-inertial pose track: iPad ARKit (arachnid PoseStamped) or a
// native T265/D435i geometry_msgs/Transform pose stream. Excludes COLMAP-refined/recovered poses
// (those are scale-ambiguous, handled by the COLMAP anchor). Returns a {ref,topic,metric} spec.
function detectVioPose(record){
 if(!record?.source)return null;
 const cands=[];
 for(const [,c] of record.source.channels){
  const schema=(record.source.schemas.get(c.schemaId)?.name||'').replace('/msg/','/');
  const isPose=/PoseStamped$/.test(schema)||(/(?:^|\/)Transform$/.test(schema)&&/pose/i.test(c.topic));
  if(isPose&&!/refined|recovered/i.test(c.topic))cands.push({topic:c.topic,pref:/arkit|vio|t265|odom|transform/i.test(c.topic)?0:1});
 }
 if(!cands.length)return null;
 cands.sort((a,b)=>a.pref-b.pref);
 const it=record.item;
 return {ref:{url:it.url,kind:it.kind,id:it.id,name:it.name},topic:cands[0].topic,metric:true};
}
function resolveSlamViewerDetail(entry){
 const base=entry.record?.item;if(!base)throw Error('This viewer has no base recording');
 const depth=resolveSlamFeed(entry.feeds.depth,'depth');if(!depth){const src=entry.record?.source;if(src&&!recordingHasDepth([...src.channels.values()].map(c=>({topic:c.topic,schema:src.schemas?.get(c.schemaId)?.name||''}))))throw Error(noDepthReason(base.name));throw Error('Connect a depth feed (sensor topic, grounded stream, or NN output)')}
 const color=resolveSlamFeed(entry.feeds.color,'color');
 const anchor=resolveSlamFeed(entry.feeds.pose,'pose');
 const fill=entry.poseFill?(()=>{const it=recordItem(entry.poseFill.captureId);return it?{ref:{url:it.url,kind:it.kind,id:it.id,name:it.name},topic:entry.poseFill.topic}:null})():null;
 const vio=detectVioPose(entry.record);
 let pose;
 if(entry.poseMode==='ipad')pose={mode:'ipad',ipad:fill||anchor,metric:true};
 else if(entry.poseMode==='vio')pose={mode:'vio',vio:fill||anchor||vio,metric:true};
 else if(entry.poseMode==='fused')pose={mode:'fused',colmap:anchor,ipad:fill,vio};
 // A metric COLMAP-convention track (Refined ICP / Optimised loop closure) skips the depth-overlap rescale.
 else pose=anchor?{mode:'colmap',colmap:anchor,...(entry.poseMetric?{metric:true,metricFromDepth:false,metricSource:entry.poseMetric}:{})}:{mode:'none'};
 if(!['fused','vio'].includes(entry.poseMode)&&!anchor&&!fill)pose={mode:'none'};
 if(entry.poseMode==='vio'&&!pose.vio)pose={mode:'none'};
 return {capture:{id:base.id,name:base.name,source:base.source,ref:{url:base.url,kind:base.kind,id:base.id,name:base.name}},
  depth:{mode:depth.mode,ref:depth.ref,topic:depth.topic},color:color?{ref:color.ref,topic:color.topic}:null,pose};
}
// A status / progress / error message can grow the viewer node by several lines. Its three input
// ports are anchored at fixed percentages of the node height, so any height change moves them;
// repaint the connectors (and their disconnect ✕ controls) synchronously here instead of waiting on
// the async ResizeObserver, which otherwise leaves the edges misaligned and briefly un-grabbable.
function setSlamStatus(entry,text){const el=entry.node.querySelector('[data-slam-status]');if(el)el.textContent=text;redraw()}
function openSlamViewer(entry){try{const detail=resolveSlamViewerDetail(entry);entry.connected=true;document.dispatchEvent(new CustomEvent('studio-slam-preview',{detail,bubbles:true}))}catch(e){window.toast(e.message);setSlamStatus(entry,e.message)}}
// Grounding core, shared by the Advanced SLAM graph node and the recording workspace Depth section.
const groundedBy=new Map();// source captureId -> [{captureId,topic,name,item}]
async function pollJob(job,{onStage,alive=()=>true,label='Job'}={}){
 while(job.state==='processing'){await new Promise(x=>setTimeout(x,1200));const jr=await fetch('/api/jobs/'+job.id);let next=null;try{next=await jr.json()}catch{}if(!jr.ok)throw Error(next?.error||`GET /api/jobs/${job.id} → HTTP ${jr.status}`);job=next;if(!alive())return null;if(job.stage)onStage?.(job.stage)}
 if(job.state!=='done')throw Error(job.error||`${label} failed`);return job;
}
async function postJson(url,body){const r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});let data=null;try{data=await r.json()}catch{}if(!r.ok)throw Error(data?.error||`POST ${url} → HTTP ${r.status}${r.status===403?' · forbidden by the gateway/auth proxy':''}`);return data}
// /api/depth/ground/run takes the COLOUR topic as `topic` (Depth Anything input) and the recorded
// metric depth as `depthTopic`. (The node previously sent the depth topic as `topic`, which the
// server refuses with "Select a color image topic".)
function groundingColorTopic(captureId,depthTopic,preferred){
 const record=[...imports.records.values()].find(r=>r.item.id===captureId);if(!record)throw Error('Recording is unavailable');
 if(preferred&&record.topics.get(preferred)?.dataset.rgbInput==='true')return preferred;
 const rgb=[...record.topics].filter(([,n])=>n.dataset.rgbInput==='true').map(([t])=>t);
 const camera=/^(.*)\/depth(?:\/|$)/i.exec(depthTopic||'')?.[1];
 const same=camera?rgb.find(t=>t.startsWith(camera+'/')):null;
 const pick=same||rgb.find(t=>/color|rgb/i.test(t))||rgb[0];if(!pick)throw Error('Grounding needs an RGB colour topic in the same recording');return pick;
}
async function runGrounding({captureId,topic,depthTopic,model='da3-small',maxFrames=8,coverage=null,aggression=null,onStage,alive,onJob}){
 const colorTopic=groundingColorTopic(captureId,depthTopic,topic);
 const started=await postJson('/api/depth/ground/run',{id:captureId,topic:colorTopic,...(depthTopic?{depthTopic}:{}),model,maxFrames,...(coverage?{coverage}:{}),...(aggression==null?{}:{aggression})});onJob?.(started);
 const job=await pollJob(started,{onStage,alive,label:aggression==null?'Grounding':'Depth Enhance'});if(!job)return null;
 const grounded=job.output;if(!grounded)throw Error('Grounding produced no catalog output');
 const record=await openCapture(grounded),gtopic=job.depthTopic||GROUNDED_DEPTH_TOPIC;
 const list=groundedBy.get(captureId)||[];if(!list.some(g=>g.captureId===grounded.id))list.unshift({captureId:grounded.id,topic:gtopic,name:grounded.name,item:grounded});groundedBy.set(captureId,list);
 return {job,grounded,record,topic:gtopic,frames:job.frames};
}
async function groundDepth(entry){
 const feed=entry.feeds.depth;
 if(!feed||feed.type!=='topic'||feed.grounded)return window.toast('Connect a sensor depth topic to ground first');
 const btn=entry.node.querySelector('[data-ground]');btn.disabled=true;setSlamStatus(entry,'Grounding depth · Depth Anything + recorded metric depth…');
 try{
  const colorFeed=entry.feeds.color?.type==='topic'&&entry.feeds.color.captureId===feed.captureId?entry.feeds.color.topic:null;
  // Dense metric depth for SLAM (every 3rd frame, capped server-side) instead of an 8-frame sample.
  const g=await runGrounding({captureId:feed.captureId,topic:colorFeed,depthTopic:feed.topic,model:'da3-small',coverage:{mode:'dense',stride:3},onStage:s=>setSlamStatus(entry,'Grounding · '+s),alive:()=>entry.node.isConnected});if(!g)return;
  const source=g.record.topics.get(g.topic);
  detachSlamFeedEdge(entry,'depth');
  entry.feeds.depth={type:'topic',captureId:g.grounded.id,topic:g.topic,grounded:true};
  if(source)entry.edges.depth=connect(source,entry.node,'slam-depth-edge',{onDisconnect:()=>{entry.feeds.depth=null;entry.edges.depth=null;updateSlamViewer(entry);document.dispatchEvent(new Event('workspace-change'))}});
  setSlamStatus(entry,`Grounded metric depth ready · ${g.frames||''} frames`);updateSlamViewer(entry);document.dispatchEvent(new Event('workspace-change'));
 }catch(e){setSlamStatus(entry,'Grounding failed · '+e.message);window.toast(e.message)}finally{btn.disabled=false}
}
// Turn the viewer's resolved inputs into a trainable metric COLMAP dataset (VIO/ARKit metric poses
// + grounded-depth seeds). Requires the grounded depth feed, a colour feed and a metric pose mode.
async function runMakeDataset(entry,{onStage,alive,...opts}={}){
 const detail=resolveSlamViewerDetail(entry);
 if(detail.depth.mode!=='grounded')throw Error('Ground the depth first — the metric dataset seeds from the grounded depth feed');
 if(!detail.color)throw Error('Connect a colour feed to colour the dataset');
 // Metric anchors: a VIO / iPad ARKit track (ARKit camera axes), or a metric COLMAP-convention track
 // (Refined ICP / Optimised loop closure, optical axes). Unscaled COLMAP stays refused.
 const optical=detail.pose?.mode==='colmap'&&detail.pose.metric&&detail.pose.metricFromDepth===false;
 const poseRef=detail.pose?.vio||detail.pose?.ipad||(optical?detail.pose.colmap:null);
 if(!detail.pose?.metric||!poseRef?.ref?.id||!poseRef?.topic)throw Error('Use a metric pose track (VIO / iPad ARKit, or Refined / Optimised) — unscaled COLMAP alone is scale-ambiguous');
 const spec={color:{id:detail.color.ref.id,topic:detail.color.topic},depth:{id:detail.depth.ref.id,topic:detail.depth.topic},
  pose:{id:poseRef.ref.id,topic:poseRef.topic,mode:detail.pose.mode,metric:true,convention:optical?'optical':'arkit'},maxFrames:Math.max(8,Math.min(512,Number(opts.maxFrames)||256))};
 const job=await pollJob(await postJson('/api/slam-viewer/dataset',spec),{onStage,alive,label:'Dataset preparation'});
 document.dispatchEvent(new Event('workspace-change'));return job;
}
async function makeDataset(entry){
 const btn=entry.node.querySelector('[data-make-dataset]');
 try{resolveSlamViewerDetail(entry)}catch(e){return window.toast(e.message)}
 btn.disabled=true;setSlamStatus(entry,'Preparing metric LichtFeld dataset…');
 try{
  const job=await runMakeDataset(entry,{onStage:s=>setSlamStatus(entry,'Dataset · '+s),alive:()=>entry.node.isConnected});if(!job)return;
  setSlamStatus(entry,`Metric LichtFeld dataset ready · ${job.datasetId} · ${job.dataset?.frames||''} frames · ${job.dataset?.points3D||''} seeds (${job.dataset?.scaleSource||'vio'})`);
 }catch(e){setSlamStatus(entry,'Dataset failed · '+e.message);window.toast(e.message)}finally{btn.disabled=false}
}
function updateSlamViewer(entry){
 const q=s=>entry.node.querySelector(s);
 const label=port=>{const f=entry.feeds[port];if(!f)return 'not connected';if(f.type==='topic')return `${f.grounded?'grounded · ':''}${f.topic}`;const info=modelNodes.describe(f.modelNodeId);return `NN ${f.nnEnabled?'on':'off'} · ${f.nnEnabled?(info?.done?info.outputTopic:'run pending'):(info?.topic||'source')}`};
 q('[data-feed="depth"]').textContent='Depth: '+label('depth');
 q('[data-feed="pose"]').textContent='Pose: '+(entry.feeds.pose?(entry.feeds.pose.topic||'connected'):'not connected')+` · ${entry.poseMode}`;
 q('[data-feed="color"]').textContent='Colour: '+label('color');
 q('[data-ground]').hidden=!(entry.feeds.depth?.type==='topic'&&!entry.feeds.depth.grounded);
 q('[data-make-dataset]').hidden=!(entry.feeds.depth?.type==='topic'&&entry.feeds.depth.grounded);
 for(const port of ['depth','color']){const b=q(`[data-nn="${port}"]`),isModel=entry.feeds[port]?.type==='model';b.hidden=!isModel;if(isModel)b.textContent=`NN ${entry.feeds[port].nnEnabled?'on':'off'}`}
 const fillSel=q('[data-pose-fill]'),prev=entry.poseFill?`${entry.poseFill.captureId}::${entry.poseFill.topic}`:'';
 fillSel.replaceChildren(new Option('iPad fill…',''));
 for(const r of imports.records.values()){if(!r.source)continue;for(const [,c] of r.source.channels){const schema=r.source.schemas.get(c.schemaId)?.name||'';if(/PoseStamped$/.test(schema)||/pose_refined|(?:^|\/)pose(?:$|\/)/i.test(c.topic))fillSel.append(new Option(`${r.item.name} · ${c.topic}`,`${r.item.id}::${c.topic}`))}}
 fillSel.value=[...fillSel.options].some(o=>o.value===prev)?prev:'';fillSel.hidden=entry.poseMode==='colmap';
 // ROS 2 recordings: each nav_msgs/Odometry track (cuVSLAM run) is a metric pose source, converted once
 // on the server to Studio axes (ros2-recording.mjs) and attached as the VIO pose feed.
 const odomSel=q('[data-ros2-odom]'),odomPrev=entry.ros2Odom?`${entry.ros2Odom.captureId}::${entry.ros2Odom.topic}`:'';odomSel.replaceChildren(new Option('ROS 2 odometry…',''));
 for(const r of imports.records.values()){if(!r.source)continue;for(const [,c] of r.source.channels)if(/^nav_msgs\/(msg\/)?Odometry$/.test(r.source.schemas.get(c.schemaId)?.name||''))odomSel.append(new Option(`${r.item.name} · ${c.topic}`,`${r.item.id}::${c.topic}`))}
 odomSel.hidden=odomSel.options.length<2;odomSel.value=[...odomSel.options].some(o=>o.value===odomPrev)?odomPrev:'';
 q('[data-pose-mode]').value=entry.poseMode;q('[data-open]').disabled=!entry.feeds.depth;
 // Showing/hiding the iPad-fill selector, the Ground / Make-dataset buttons and the feed labels
 // changes the node height, which moves the %-anchored input ports. Repaint the connectors now so
 // they track their ports immediately rather than lagging until the async ResizeObserver fires.
 redraw();
}
function addSlamViewer(record,saved=null){
 const id=saved?.id||crypto.randomUUID(),anchor=record.node;
 const node=card('Advanced SLAM viewer','Depth ⊕ pose ⊕ colour · accumulated posed point cloud.',anchor.offsetLeft+430,anchor.offsetTop+170,'slam-viewer');
 node.dataset.slamViewerId=id;node.classList.add('slam-viewer','slam-preview');node.style.width='300px';node.style.minHeight='170px';
 node.querySelector('.body').innerHTML=`<span class="slam-viewer-badge">ADVANCED SLAM</span>
  <div class="slam-feed"><small data-feed="depth">Depth: not connected</small><span class="slam-feed-actions"><button class="btn" data-ground hidden>Ground depth</button><button class="btn" data-make-dataset hidden>Make LichtFeld dataset</button><button class="btn" data-nn="depth" hidden>NN off</button></span></div>
  <div class="slam-feed"><small data-feed="pose">Pose: not connected</small><span class="slam-feed-actions"><select data-pose-mode aria-label="Pose source mode"><option value="colmap">COLMAP</option><option value="ipad">iPad / native</option><option value="vio">VIO (metric)</option><option value="fused">Fused</option></select><select data-pose-fill aria-label="iPad fill track"><option value="">iPad fill…</option></select><select data-ros2-odom aria-label="ROS 2 odometry pose source" hidden><option value="">ROS 2 odometry…</option></select></span></div>
  <div class="slam-feed"><small data-feed="color">Colour: not connected</small><span class="slam-feed-actions"><button class="btn" data-nn="color" hidden>NN off</button></span></div>
  <p data-slam-status class="node-note">Connect depth, pose and colour feeds, then open the viewer.</p>
  <div class="slam-viewer-actions"><button class="btn primary" data-open disabled>Open advanced SLAM</button></div>`;
 const entry={id,node,record,feeds:{depth:null,pose:null,color:null},edges:{depth:null,pose:null,color:null},poseMode:saved?.poseMode||'colmap',poseFill:saved?.poseFill||null,connected:false};
 slamViewerNodes.set(id,entry);
 registerPort(node,'in',{kind:'slam-viewer',nodeId:id,port:'depth'},'Depth feed · metric-grounded or sensor depth topic').style.top='30%';
 registerPort(node,'in',{kind:'slam-viewer',nodeId:id,port:'pose'},'Pose feed · COLMAP / iPad / VIO (visual, metric) / fused').style.top='52%';
 registerPort(node,'in',{kind:'slam-viewer',nodeId:id,port:'color'},'Colour feed · RGB or thermal').style.top='74%';
 node.querySelector('[data-open]').onclick=()=>openSlamViewer(entry);
 node.querySelector('[data-ground]').onclick=()=>groundDepth(entry);
 node.querySelector('[data-make-dataset]').onclick=()=>makeDataset(entry);
 node.querySelector('[data-pose-mode]').onchange=e=>{entry.poseMode=e.target.value;updateSlamViewer(entry);document.dispatchEvent(new Event('workspace-change'))};
 node.querySelector('[data-ros2-odom]').onchange=async e=>{const v=e.target.value;if(!v)return;const captureId=v.split('::')[0],topic=v.split('::').slice(1).join('::');
  setSlamStatus(entry,`Converting ${topic} to a metric pose source…`);
  try{const r=await fetch('/api/ros2/odometry-pose',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:captureId,topic})});const d=await r.json().catch(()=>null);if(!r.ok)throw Error(d?.error||`HTTP ${r.status}`);
   const rec=[...imports.records.values()].find(x=>x.item.id===d.output.id&&x.state==='ready')||await openCapture(d.output);
   if(!rec||rec.state==='error')throw rec?.error||Error('The converted pose capture did not open');
   entry.ros2Odom={captureId,topic};entry.poseMode='vio';attachSlamFeed(entry,rec,d.topic,'pose');
   setSlamStatus(entry,`Pose: ${topic} · metric · ${d.convention.toUpperCase()} child axes → Studio ARKit axes · ${d.stats?.poses||''} poses${entry.feeds.depth?'':' · '+(entry.record?.item.id===captureId?'no depth topic in this recording — connect depth to open the map':'connect depth')}`);
  }catch(err){setSlamStatus(entry,'ROS 2 odometry failed · '+err.message);window.toast(err.message)}};
 node.querySelector('[data-pose-fill]').onchange=e=>{const v=e.target.value;entry.poseFill=v?{captureId:v.split('::')[0],topic:v.split('::').slice(1).join('::')}:null;document.dispatchEvent(new Event('workspace-change'))};
 for(const port of ['depth','color'])node.querySelector(`[data-nn="${port}"]`).onclick=()=>{const f=entry.feeds[port];if(f?.type==='model'){f.nnEnabled=!f.nnEnabled;updateSlamViewer(entry);document.dispatchEvent(new Event('workspace-change'))}};
 node.querySelector('.head button').onclick=()=>{disconnectNode(node);node.remove();slamViewerNodes.delete(id);document.dispatchEvent(new Event('workspace-change'))};
 node.querySelector('[data-pose-mode]').value=entry.poseMode;
 if(saved)place(node,saved.box);else placeCreatedNode({node,record});
 updateSlamViewer(entry);redraw();
 return entry;
}

export function curve(x1,y1,x2,y2){let p=[];for(let i=0;i<=80;i++){const t=i/80,s=35*t**4-84*t**5+70*t**6-20*t**7;p.push(`${i?'L':'M'}${x1+(x2-x1)*t},${y1+(y2-y1)*s}`)}return p.join(' ')}
function redraw(){if(space.hidden)return;const r=plane.getBoundingClientRect(),z=window.getGraphZoom();edges.setAttribute('width',plane.scrollWidth);edges.setAttribute('height',plane.scrollHeight);links=links.filter(l=>{if(l.a.isConnected&&l.b.isConnected)return true;l.path.remove();l.remove?.remove();return false});for(const l of links){const visible=!l.a.hidden&&!l.b.hidden;l.path.style.visibility=visible?'visible':'hidden';if(l.remove)l.remove.hidden=!visible;const a=(l.a.querySelector('[data-graph-port="out"]')||l.a).getBoundingClientRect(),b=(l.b.querySelector(l.edge?.to.port?`[data-graph-input="${l.edge.to.port}"]`:'[data-graph-port="in"]')||l.b).getBoundingClientRect();const x1=(a.right-r.left)/z,y1=(a.top-r.top+a.height/2)/z,x2=(b.left-r.left)/z,y2=(b.top-r.top+b.height/2)/z;l.path.setAttribute('d',curve(x1,y1,x2,y2));if(l.remove)Object.assign(l.remove.style,{left:((x1+x2)/2-10)+'px',top:((y1+y2)/2-10)+'px'})}}
function connect(a,b,kind='',{onDisconnect}={}){if(!a||!b)return null;const portForKind={'model-depth-reference-edge':'depth-reference','slam-depth-edge':'depth','slam-pose-edge':'pose','slam-color-edge':'color'}[kind];const from=semantic(a),to=portForKind?{...semantic(b),port:portForKind}:semantic(b),edge=from&&to&&['topic-weave-edge','model-input-edge','model-depth-reference-edge','model-output-edge','slam-input-edge','slam-depth-edge','slam-pose-edge','slam-color-edge','annotation-input-edge'].includes(kind)?{from,to}:null;const previous=edge&&links.find(l=>l.edge&&edgeKey(l.edge)===edgeKey(edge));if(previous)return previous.path;const path=document.createElementNS(edges.namespaceURI,'path');if(kind)path.classList.add(kind);edges.append(path);const l={a,b,path,edge,onDisconnect};links.push(l);if(edge){path.classList.add('graph-edge');path.setAttribute('tabindex','0');path.setAttribute('role','button');path.setAttribute('aria-label','Disconnect '+kind.replaceAll('-',' '));path.addEventListener('keydown',e=>{if(['Delete','Backspace','Enter'].includes(e.key)){e.preventDefault();removeLink(l)}});const remove=document.createElement('button');remove.className='graph-edge-remove';remove.dataset.edgeRemove='';remove.textContent='×';remove.title='Disconnect '+kind.replaceAll('-',' ');remove.setAttribute('aria-label',remove.title);remove.onclick=()=>removeLink(l);plane.append(remove);l.remove=remove;path.disconnect=()=>removeLink(l,{notify:false})}redraw();return path}
const observer=new ResizeObserver(redraw);observer.observe(space);space.addEventListener('pointermove',redraw);space.addEventListener('pointerup',redraw);space.addEventListener('scroll',redraw);document.querySelectorAll('#plus,#minus,#tidy').forEach(b=>b.addEventListener('click',()=>requestAnimationFrame(redraw)));
document.addEventListener('graph-layout',redraw);
function card(title,sub,x,y,kind){const c=window.panel(title);c.classList.add('mcap-node');Object.assign(c.style,{left:x+'px',top:y+'px',width:'265px',minHeight:'120px'});c.dataset.kind=kind;c.querySelector('.body').textContent=sub;observer.observe(c);return c}
const library=document.createElement('dialog');library.id='recording-library';library.innerHTML='<div class="transport-row"><h2>Recordings & feeds</h2><button class="btn" id="library-close">Close</button></div><p class="muted">Import a recording as connected topic nodes, or add inputs to the MCAP builder.</p><div id="recording-list"></div><div class="transport-row"><button class="btn" id="library-local">＋ Local files</button><button class="btn" id="library-s3">Browse S3</button></div><small id="library-status"></small>';document.body.append(library);
let chooseAction='open';
const weave=mountWeave({onOpen:openCapture,onChoose:()=>showLibrary('weave'),onSourceDrop:items=>dropSources(items,'weave'),onDisconnectTopic:disconnectTopic,onDisconnectSource:id=>{for(const l of [...links])if(l.edge?.from.captureId===id&&l.edge.to.kind==='weave')removeLink(l)}});
function placeCreatedNode({node,record}){
 const boxes=[...plane.querySelectorAll('.card')].filter(n=>n!==node&&!n.hidden&&n.isConnected).map(n=>({x:n.offsetLeft,y:n.offsetTop,width:n.offsetWidth,height:n.offsetHeight}));
 const position=freeNodePosition(boxes,{x:node.offsetLeft,y:node.offsetTop,width:node.offsetWidth,height:node.offsetHeight});
 node.style.left=position.x+'px';node.style.top=position.y+'px';
 window.fitGraphNodes([...record.nodes,node,collector].filter(Boolean));redraw();
}
const modelNodes=mountModelNodes({card,connect,redraw,ensureCollector,weave,registerPort,canEdit:()=>!loadingWorkspace,onCreate:placeCreatedNode,viewTopic:focusRecord,viewResult:setModelNodePreview,getViewedFrame});
// Custom node types/instances (CUSTOM-NODES.md) share the model-node port semantics and run service.
// Annotation nodes: NN JSON run → overlay + per-frame counts + colored/masked/JSON export.
const annotationNodes=mountAnnotationNodes({card,connect,redraw,registerPort,modelNodes,viewResult:setModelNodePreview,getViewedFrame,canEdit:()=>!loadingWorkspace,onCreate:placeCreatedNode,
 openWorkspace:(record,id)=>{openRecordingWorkspace(record,'annotations');document.dispatchEvent(new CustomEvent('annotation-select',{detail:id}))}});
document.addEventListener('model-node-open-output',e=>{const job=e.detail?.job;if(!job?.output?.id){window.toast('This run has no registered output');return}openCapture(job.output,job.request?.outputTopic||null).catch(error=>window.toast(error.message))});
document.addEventListener('model-node-annotate',e=>{const info=modelNodes.describe(e.detail),record=info&&[...imports.records.values()].find(r=>r.item.id===info.captureId);if(!record){window.toast('The NN node’s recording is unavailable');return}const n=annotationNodes.add(record,{modelNodeId:e.detail});if(n&&info.outputKind!=='json')window.toast('Annotation node added · set the NN node output to JSON and rerun it to count instances')});
const customNodes=mountCustomNodes({card,connect,redraw,ensureCollector,weave,registerPort,canEdit:()=>!loadingWorkspace,onCreate:placeCreatedNode,viewTopic:focusRecord,viewResult:setModelNodePreview,getViewedFrame,getRecords:()=>[...imports.records.values()],getActiveRecord:()=>activeRecord});
const sourcesPanel=document.createElement('aside');sourcesPanel.id='source-browser';sourcesPanel.className='glass';sourcesPanel.innerHTML=`<div class="source-head"><b>Sources</b><button class="small-btn" id="source-new-folder" aria-label="New source folder">＋ folder</button><button class="small-btn" id="source-refresh" aria-label="Refresh sources">↻</button></div>
 <input id="source-search" aria-label="Search recordings and capture files" placeholder="Search captures, MCAPs, SRTs">
 <div class="source-tabs" role="tablist"><button data-source="catalog" aria-pressed="true">Local</button><button data-source="gdrive" aria-pressed="false">Drive</button><button data-source="s3" aria-pressed="false">S3</button></div>
 <div id="source-collections" aria-label="Favorites and folders"></div>
 <div id="source-bulk" hidden><b><span id="source-selected-count">0</span> selected</b><select id="source-move" aria-label="Move selected items to folder"></select><button class="small-btn" id="source-move-button">Move</button><button class="small-btn" id="source-clear-selection" aria-label="Clear selection">×</button></div>
 <div id="source-path"></div><div id="source-results" aria-live="polite"></div><div class="source-drop-hint">Drag files to Flow · connect topic ports to Weave</div><div id="source-status"></div>`;
document.body.append(sourcesPanel);
const importProgressHost=document.createElement('section');importProgressHost.id='source-import-progress';importProgressHost.setAttribute('aria-label','Active and recent imports');sourcesPanel.append(importProgressHost);const activeTransfers=new Set();
async function withImportProgress(item,signal,run){const controller=new AbortController(),host=document.createElement('article'),label=document.createElement('b');label.textContent=item.name||'Recording import';host.append(label);importProgressHost.append(host);let last={phase:'preparing',terminal:false,receivedBytes:0,totalBytes:null,fraction:null,etaSeconds:null};const cancel=()=>{if(controller.signal.aborted)return;controller.abort(signal?.reason||new DOMException('Import cancelled','AbortError'));panel.update({...last,phase:'cancelling',terminal:false,fraction:null,etaSeconds:null})};const panel=mountImportProgress(host,{onCancel:cancel});const operation={cancel};activeTransfers.add(operation);const update=p=>{last=p;panel.update(controller.signal.aborted&&!p.terminal&&!['done','failed','cancelled'].includes(p.phase)?{...p,phase:'cancelling',fraction:null,etaSeconds:null}:p)};update(last);signal?.addEventListener('abort',cancel,{once:true});if(signal?.aborted)cancel();try{return await run(controller.signal,update)}finally{signal?.removeEventListener('abort',cancel);activeTransfers.delete(operation);const dismiss=document.createElement('button');dismiss.className='small-btn';dismiss.textContent='Dismiss import status';dismiss.onclick=()=>{panel.destroy();host.remove()};host.append(dismiss)}}

const folderDialog=document.createElement('dialog');folderDialog.id='folder-dialog';folderDialog.innerHTML='<div class="transport-row"><h2>New folder</h2><button class="small-btn" id="folder-close">×</button></div><form id="folder-form"><input id="folder-name" aria-label="Folder name" placeholder="Inspection set" maxlength="120" required><button class="btn primary">Create folder</button></form>';document.body.append(folderDialog);
const SOURCE_MIME='application/x-arachnid-sources';
let sourceProvider='catalog',sourcePrefix='',sourceTimer=null,sourceCollection='all',sourceItems=[],libraryState=normalizeLibrary(),selectedSourceKeys=new Set(),selectionAnchor=null;
let sourceRequest=0;
document.addEventListener('weave-selection',e=>{if(!collector?.isConnected)return;collector.querySelector('.collector-count').textContent=`${e.detail.reduce((n,s)=>n+s.topics.length,0)} topics → one MCAP`;for(const l of links)if(l.b===collector&&l.a.dataset.topic)l.path.style.opacity=e.detail.some(s=>s.id===l.a.dataset.captureId&&s.topics.includes(l.a.dataset.topic))?'1':'.15'});
document.addEventListener('weave-output-state',e=>{if(!collector?.isConnected)return;collector.querySelector('.collector-note').textContent=e.detail.stale?`Previous output · ${e.detail.messages} messages · inputs changed`:`Verified output · ${e.detail.messages} messages`});
document.addEventListener('weave-complete',e=>{if(!collector?.isConnected)return;collector.classList.add('complete');collector.querySelector('.collector-note').textContent=`Verified output · ${e.detail.result.messages??'all'} messages`;window.toast('Woven MCAP verified and ready')});
async function catalog(){const r=await fetch('/api/catalog');if(!r.ok)throw Error('Capture service unavailable');return r.json()}
function sourceStatus(text,tone=''){const node=document.querySelector('#source-status');node.textContent=text;node.dataset.tone=tone}
function canOpen(item){return ['mcap','bag','video'].includes(item.kind)||['mcap','bag','video'].includes(item.sourceType)||/\.(mcap|bag|mp4|mov|m4v|webm|mkv|avi|mpg|mpeg)$/i.test(item.name||'')}
function dragPayload(event){try{return JSON.parse(event.dataTransfer.getData(SOURCE_MIME)||'[]')}catch{return []}}
function beginDrag(event,items){event.dataTransfer.effectAllowed='copyMove';event.dataTransfer.setData(SOURCE_MIME,JSON.stringify(items));event.dataTransfer.setData('text/plain',items.map(item=>item.name).join('\n'))}
async function placeInCollection(items,collection){if(collection==='favorites')await updateLibrary(items,{star:true});else if(collection!=='all')await updateLibrary(items,{folder:collection});else await updateLibrary(items,{folder:null});sourceStatus(`${items.length} item${items.length===1?'':'s'} moved to ${collection==='favorites'?'Favorites':collection==='all'?'All':libraryState.folders.find(folder=>folder.id===collection)?.name||'folder'}`,'ready')}
function pointerDropTarget(x,y,kind){const hit=document.elementFromPoint(x,y);const collection=hit?.closest('.source-collection');if(collection)return {type:'collection',id:collection.dataset.collection,node:collection};const collect=hit?.closest('.mcap-node.collector');if(collect)return {type:'collector',node:collect};const weaveView=hit?.closest('#weave-view');if(weaveView)return {type:'weave',node:weaveView};const flow=kind==='source'?hit?.closest('#space'):null;return flow?{type:'flow',node:flow}:null}
function enablePointerDrag(element,getItems,{kind='source',ignore='button,input,select,textarea'}={}){let start=null,ghost=null,hover=null,moved=false,suppress=false;element.addEventListener('click',e=>{if(!suppress)return;suppress=false;e.preventDefault();e.stopImmediatePropagation()},true);element.addEventListener('pointerdown',e=>{if(e.button!==0||e.target.closest(ignore))return;start={x:e.clientX,y:e.clientY,id:e.pointerId};moved=false;element.setPointerCapture(e.pointerId)});element.addEventListener('pointermove',e=>{if(!start||e.pointerId!==start.id)return;if(!moved&&Math.hypot(e.clientX-start.x,e.clientY-start.y)<6)return;if(!moved){moved=true;suppress=true;const items=getItems();ghost=document.createElement('div');ghost.className='source-drag-ghost glass';ghost.textContent=items.length===1?items[0].name:`${items.length} selected topics`;document.body.append(ghost)}ghost.style.left=`${e.clientX+12}px`;ghost.style.top=`${e.clientY+12}px`;hover?.node?.classList.remove('drop-ready');hover=pointerDropTarget(e.clientX,e.clientY,kind);hover?.node?.classList.add('drop-ready')});element.addEventListener('pointerup',e=>{if(!start||e.pointerId!==start.id)return;const items=moved?getItems():[];hover?.node?.classList.remove('drop-ready');ghost?.remove();const target=hover;start=null;ghost=null;hover=null;if(!moved)return;moved=false;e.preventDefault();(async()=>{if(!target)return;if(target.type==='collection')await placeInCollection(items,target.id);else await dropSources(items,target.type)})().catch(error=>sourceStatus(error.message,'error'))});element.addEventListener('pointercancel',()=>{hover?.node?.classList.remove('drop-ready');ghost?.remove();start=null;ghost=null;hover=null;moved=false})}
async function saveLibrary(){const r=await fetch('/api/library',{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify(libraryState)});const data=await r.json();if(!r.ok)throw Error(data.error);libraryState=normalizeLibrary(data);renderCollections()}
async function loadLibrary(){const r=await fetch('/api/library');const data=await r.json();if(!r.ok)throw Error(data.error);libraryState=normalizeLibrary(data);renderCollections()}
function storedTopic(capture,topic){return {provider:'topic',id:`${capture.id}#${topic}`,name:topic,kind:'topic',source:`Topic · ${capture.name}`,captureId:capture.id,captureName:capture.name,topic}}
async function updateLibrary(items,{folder,star=false}={}){libraryState=rememberItems(libraryState,items);if(folder!==undefined)libraryState=moveItems(libraryState,items,folder);if(star)for(const item of items)if(!libraryState.favorites.includes(sourceKey(item)))libraryState=toggleFavorite(libraryState,item);await saveLibrary();await loadSources()}
function renderCollections(){const box=document.querySelector('#source-collections');if(!box)return;box.replaceChildren();const entries=[{id:'all',name:'All'},{id:'favorites',name:'★ Favorites'},...libraryState.folders];for(const entry of entries){const button=document.createElement('button');button.className='source-collection';button.dataset.collection=entry.id;button.textContent=entry.name;button.setAttribute('aria-pressed',String(sourceCollection===entry.id));button.onclick=()=>{sourceCollection=entry.id;sourcePrefix='';selectedSourceKeys.clear();selectionAnchor=null;loadSources()};button.ondragover=e=>{if(dragPayload(e).length){e.preventDefault();button.classList.add('drop-ready')}};button.ondragleave=()=>button.classList.remove('drop-ready');button.ondrop=async e=>{e.preventDefault();e.stopPropagation();button.classList.remove('drop-ready');const items=dragPayload(e);if(!items.length)return;try{await placeInCollection(items,entry.id)}catch(error){sourceStatus(error.message,'error')}};box.append(button)}renderBulk()}
function renderBulk(){const bar=document.querySelector('#source-bulk');if(!bar)return;bar.hidden=!selectedSourceKeys.size;document.querySelector('#source-selected-count').textContent=selectedSourceKeys.size;const select=document.querySelector('#source-move'),old=select.value;select.replaceChildren(new Option('Unfiled',''));for(const folder of libraryState.folders)select.append(new Option(folder.name,folder.id));if([...select.options].some(option=>option.value===old))select.value=old}
function selectSource(item,event){const key=sourceKey(item),ordered=sourceItems.filter(candidate=>candidate.kind!=='folder').map(sourceKey);const result=selectionAfterClick(selectedSourceKeys,key,{toggle:event.metaKey||event.ctrlKey,range:event.shiftKey,orderedKeys:ordered,anchor:selectionAnchor});selectedSourceKeys=result.selected;selectionAnchor=result.anchor;renderSourceSelection()}
function renderSourceSelection(){document.querySelectorAll('.source-row[data-key]').forEach(row=>row.classList.toggle('selected',selectedSourceKeys.has(row.dataset.key)));renderBulk()}
async function resolvedItem(item,signal){
 if(item.file)return withImportProgress(item,signal,(signal,onProgress)=>uploadCaptureFile(item.file,{signal,onProgress}));
 if(item.kind==='topic'){const capture=(await catalog()).items.find(candidate=>candidate.id===item.captureId);if(!capture)throw Error(`Recording for ${item.name} is no longer cached`);return {...item,capture}}
 if((item.provider||'catalog')==='catalog')return item;
 return withImportProgress(item,signal,(signal,onProgress)=>importCloudCapture({provider:item.provider,id:item.id,name:item.name,camera:item.camera,role:item.camera},{signal,onProgress}));
}
async function dropSources(items,action='flow'){
 for(const item of items){
  if(action==='flow'&&canOpen(item)){const record=await openCapture(item);if(record.state==='error')throw record.error;continue}
  const resolved=await resolvedItem(item);
  if(item.kind==='topic'){
   if(action==='flow')await openCapture(resolved.capture,item.topic);
   else {const record=await openCapture(resolved.capture,item.topic);await connectTopic(record,item.topic);if(action==='weave')weave.show()}
  }else if(canOpen(resolved)){const record=await openCapture(resolved);if(record.state!=='ready')throw record.error;for(const topic of record.topics.keys())await connectTopic(record,topic);if(action==='weave')weave.show()}else await weave.add(resolved,undefined,{quiet:action!=='weave'});
 }
 sourceStatus(`${items.length} item${items.length===1?'':'s'} added to ${action==='flow'?'Flow':'Weave'}`,'ready');
}
function sourceRow(item){
 item={provider:item.provider||sourceProvider,...item};const key=sourceKey(item);const row=document.createElement('article');row.className='source-row';row.dataset.kind=item.kind||item.sourceType||'file';row.dataset.key=key;row.draggable=item.kind!=='folder';
 const select=document.createElement('span');select.className='source-check';select.setAttribute('aria-hidden','true');select.textContent='✓';
 const main=document.createElement('button');main.className='source-main';main.type='button';
 const name=document.createElement('b');name.textContent=item.name||item.id;name.title=name.textContent;
 const kind=document.createElement('span');kind.className='source-file-kind';kind.textContent=String(item.kind||item.sourceType||'file').toUpperCase();
 const detail=document.createElement('small');const size=Number.isFinite(item.bytes)?` · ${(item.bytes/1048576).toFixed(1)} MB`:'';detail.textContent=`${item.source||item.detail||item.provider||'capture'}${size}`;
 detail.title=detail.textContent;main.title=`${name.textContent}\n${detail.textContent}`;const thumb=renderSourceThumbnail(item);if(thumb)main.append(thumb);main.append(kind,name,detail);row.append(select,main);
 const actions=document.createElement('div');actions.className='source-actions';
 if(item.kind!=='folder'){const open=document.createElement('button');open.className='source-open';open.textContent='＋';open.title=canOpen(item)||item.kind==='topic'?'Import into workspace':'Add to Weave';open.setAttribute('aria-label',`${canOpen(item)||item.kind==='topic'?'Import':'Add to Weave:'} ${item.name||item.id}`);open.onclick=async e=>{e.stopPropagation();open.disabled=true;try{await dropSources([item],'flow')}catch(error){sourceStatus(error.message,'error')}finally{open.disabled=false}};actions.append(open)}
 const star=document.createElement('button');star.className='source-star';star.textContent=libraryState.favorites.includes(key)?'★':'☆';star.setAttribute('aria-label',`${libraryState.favorites.includes(key)?'Remove from':'Add to'} favorites`);star.onclick=async e=>{e.stopPropagation();try{libraryState=toggleFavorite(libraryState,item);await saveLibrary();await loadSources()}catch(error){sourceStatus(error.message,'error')}};if(item.kind!=='folder')actions.append(star);row.append(actions);
 const draggedItems=()=>selectedSourceKeys.has(key)?sourceItems.filter(candidate=>selectedSourceKeys.has(sourceKey(candidate))):[item];main.onclick=async e=>{if(item.kind==='folder'){sourcePrefix=item.id;loadSources()}else if(e.metaKey||e.ctrlKey||e.shiftKey)selectSource(item,e);else try{await dropSources([item],'flow')}catch(error){sourceStatus(error.message,'error')}};main.onkeydown=async e=>{if(e.key==='Enter'&&item.kind!=='folder'){e.preventDefault();try{await dropSources([item],'flow')}catch(error){sourceStatus(error.message,'error')}}};row.ondragstart=e=>{if(!selectedSourceKeys.has(key)){selectedSourceKeys=new Set([key]);selectionAnchor=key;renderSourceSelection()}beginDrag(e,draggedItems())};if(item.kind!=='folder')enablePointerDrag(main,draggedItems,{kind:'source',ignore:'.source-star'});
 row.classList.toggle('selected',selectedSourceKeys.has(key));
 return row;
}
async function loadSources(){
 const request=++sourceRequest;
 const box=document.querySelector('#source-results'),q=document.querySelector('#source-search').value.trim();box.textContent='Loading…';sourceStatus('');sourceItems=[];renderCollections();
 document.querySelectorAll('[data-source]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.source===sourceProvider)));
 document.querySelector('#source-path').textContent=sourceCollection==='favorites'?'Starred items':sourceCollection!=='all'?libraryState.folders.find(folder=>folder.id===sourceCollection)?.name||'Folder':sourceProvider==='catalog'?'Cached and imported recordings':sourcePrefix||'/';
 try{
  let items=[];
  if(sourceCollection!=='all')items=itemsInCollection(libraryState,sourceCollection,q);
  else if(sourceProvider==='catalog')items=(await catalog()).items.map(item=>({provider:'catalog',...item})).filter(item=>!q||`${item.name} ${item.source}`.toLowerCase().includes(q.toLowerCase()));
  else{
   const params=new URLSearchParams({q,prefix:sourcePrefix});
   const r=await fetch(`/api/source-list/${sourceProvider}?${params}`);const d=await r.json();if(!r.ok)throw Object.assign(Error(d.error),{diagnostic:d.diagnostic});items=d.items;
  }
  if(request!==sourceRequest)return;
  sourceItems=items.slice(0,80).map(item=>({provider:item.provider||sourceProvider,...item}));box.replaceChildren();renderCollections();
  if(sourceCollection==='all'&&sourceProvider!=='catalog'&&sourcePrefix){const up=document.createElement('button');up.className='source-up';up.textContent='← Up';up.onclick=()=>{const i=sourcePrefix.lastIndexOf('/');sourcePrefix=i>0?sourcePrefix.slice(0,i):'';loadSources()};box.append(up)}
  for(const item of sourceItems)box.append(sourceRow(item));
  if(!items.length)box.textContent='No captures found';
  sourceStatus(`${items.length} result${items.length===1?'':'s'} · drag to add`);
 }catch(e){if(request!==sourceRequest)return;renderSourceProblem(box,e,{retry:loadSources,chooseFiles:()=>{chooseAction='open';document.querySelector('#input').click()}});sourceStatus(e.diagnostic?.title||e.message,'error')}
}
document.querySelectorAll('[data-source]').forEach(b=>b.onclick=()=>{sourceProvider=b.dataset.source;sourcePrefix='';sourceCollection='all';selectedSourceKeys.clear();selectionAnchor=null;loadSources()});
document.querySelector('#source-refresh').onclick=loadSources;
document.querySelector('#source-search').oninput=()=>{clearTimeout(sourceTimer);sourceTimer=setTimeout(loadSources,180)};
document.querySelector('#source-search').onkeydown=e=>{if(e.key==='Enter'){clearTimeout(sourceTimer);loadSources()}};
document.querySelector('#source-new-folder').onclick=()=>{folderDialog.showModal();document.querySelector('#folder-name').focus()};document.querySelector('#folder-close').onclick=()=>folderDialog.close();document.querySelector('#folder-form').onsubmit=async e=>{e.preventDefault();try{libraryState=createFolder(libraryState,document.querySelector('#folder-name').value);await saveLibrary();document.querySelector('#folder-name').value='';folderDialog.close();renderCollections()}catch(error){sourceStatus(error.message,'error')}};
document.querySelector('#source-clear-selection').onclick=()=>{selectedSourceKeys.clear();selectionAnchor=null;renderSourceSelection()};document.querySelector('#source-move-button').onclick=async()=>{const items=sourceItems.filter(item=>selectedSourceKeys.has(sourceKey(item)));try{await updateLibrary(items,{folder:document.querySelector('#source-move').value||null});selectedSourceKeys.clear();selectionAnchor=null;renderSourceSelection();sourceStatus(`${items.length} item${items.length===1?'':'s'} moved`,'ready')}catch(error){sourceStatus(error.message,'error')}};
async function showLibrary(action='open'){chooseAction=action;library.showModal();const list=document.querySelector('#recording-list');list.textContent='Loading…';try{const c=await catalog();list.replaceChildren();for(const item of c.items){const row=document.createElement('button');row.className='recording-row';const name=document.createElement('b');name.textContent=item.name;const info=document.createElement('small');info.textContent=`${item.source} · ${(item.bytes/1048576).toFixed(1)} MB`;row.append(name,info);row.onclick=()=>{library.close();dropSources([item],action==='weave'?'weave':'flow').catch(e=>window.toast(e.message))};list.append(row)}}catch(e){list.textContent=e.message}}
document.querySelector('#library-close').onclick=()=>library.close();
document.querySelector('#library-local').onclick=()=>{library.close();document.querySelector('#input').click()};
document.querySelector('#library-s3').onclick=async()=>{const status=document.querySelector('#library-status');status.textContent='Checking S3…';try{const r=await fetch('/api/s3');const d=await r.json();if(!r.ok)throw Error(d.error);status.textContent=d.items.length+' S3 sites available';}catch(e){status.textContent=e.message}};
function focusRecord(record,topic=null){
 if(!record.source)return;
 activeRecord=record;
 const topicId=[...record.source.channels].find(([,channel])=>channel.topic===topic)?.[0];
 bindRecording(record.source,{...record.item,size:record.item.bytes},{topicId});
 if(record.track)showRecoveredTrack(record.track);
 document.querySelector('#recording-choice').value=record.key;
 document.dispatchEvent(new CustomEvent('studio-view',{detail:'flow'}));
 const focusedTopic=topic||[...record.source.channels.values()].find(c=>topicIsVisual(c,record.source.schemas?.get(c.schemaId)?.name||''))?.topic||'';announceRecording(record,focusedTopic);
 if(!loadingWorkspace){if(record.pendingImportFit){record.pendingImportFit=false;window.fitGraphNodes([...record.nodes].filter(n=>['source','topic','data-feeds'].includes(n.dataset.kind)).concat(record.fitCollector?.isConnected?[record.fitCollector]:[]))}else (record.topics.get(topic)||record.node).scrollIntoView({block:'center',inline:'center'})}
}
function refreshRecordingChoices(){
 const select=document.querySelector('#recording-choice');select.replaceChildren();
 for(const record of imports.records.values())if(record.source){const option=new Option(record.item.name,record.key);select.append(option)}
 select.disabled=!select.options.length;if(activeRecord)select.value=activeRecord.key;
 if(!select.options.length)select.append(new Option('No recording selected',''));
}
function ensureCollector(position=null){
 if(collector?.isConnected)return collector;
 const at=position||visibleCanvasPoint({scrollLeft:space.scrollLeft,scrollTop:space.scrollTop,width:space.clientWidth,height:space.clientHeight,zoom:window.getGraphZoom(),originX:window.getGraphOrigin().x,originY:window.getGraphOrigin().y},{width:190,height:160});
 collector=card('Weave MCAP','',at.x,at.y,'collector');collector.style.width='190px';collector.classList.add('collector');
 collector.querySelector('.body').innerHTML='<b class="collector-count">0 topics → one MCAP</b><small class="node-note collector-note">Drop topics from any imported MCAP here. Original capture clocks stay intact.</small>';
 const configure=document.createElement('button');configure.className='btn inspect';configure.textContent='Configure collector';configure.onclick=()=>weave.show();collector.querySelector('.body').append(configure);registerPort(collector,'in',{kind:'weave'},'Weave input · connect topic or completed model output');collector.querySelector('.head button').onclick=()=>{disconnectNode(collector);collector.remove();collector=null;document.dispatchEvent(new Event('workspace-change'))};
 collector.ondragover=e=>{if(dragPayload(e).length){e.preventDefault();e.stopPropagation();collector.classList.add('drop-ready')}};
 collector.ondragleave=()=>collector.classList.remove('drop-ready');
 collector.ondrop=async e=>{e.preventDefault();e.stopPropagation();collector.classList.remove('drop-ready');try{await dropSources(dragPayload(e),'collector')}catch(error){sourceStatus(error.message,'error')}};
 return collector;
}
function actionButton(record,label,callback){const button=document.createElement('button');button.className='btn inspect';button.type='button';button.textContent=label;button.onclick=callback;let actions=record.node.querySelector('.source-actions');if(!actions){actions=document.createElement('div');actions.className='source-actions';record.node.querySelector('.body').append(actions)}actions.append(button);return button}
function layoutDataFeeds(record){
 const group=record.dataNode;if(!group)return;
 group.querySelector('[data-toggle-feeds]').textContent=`${record.dataExpanded?'Collapse':'Expand'} data feeds (${record.dataTopics.length})`;
 group.querySelector('[data-toggle-feeds]').setAttribute('aria-expanded',String(record.dataExpanded));
 let y=group.offsetTop+group.offsetHeight+12;
 for(const node of record.dataTopics){node.hidden=!record.dataExpanded;if(record.dataExpanded){if(!node.dataset.dataPlaced){node.style.left=group.offsetLeft+'px';node.style.top=y+'px';node.dataset.dataPlaced='true'}y=Math.max(y,node.offsetTop+node.offsetHeight+6)}}
 redraw();document.dispatchEvent(new Event('workspace-change'));
}
// COLMAP pose recovery from the MCAP colour topic (Poses section of the recording workspace).
const recoveryStates=new Map();// captureId -> {state,stage,error,gate}
async function runPoseRecovery(record,topic,{maxFrames=32,onStage}={}){
 if(!record?.item)throw Error('Recording is unavailable');if(!topic)throw Error('Choose a colour topic');
 const state={state:'processing',stage:'Submitting'};recoveryStates.set(record.item.id,state);
 try{
  const job=await pollJob(await postJson('/api/recover-pose',{id:record.item.id,topic,maxFrames}),{onStage:s=>{state.stage=s;onStage?.(s)},alive:()=>record.node.isConnected,label:'Pose recovery'});
  if(!job)throw Error('Recording was removed');
  record.track=job.result.track;if(activeRecord===record)showRecoveredTrack(record.track);
  Object.assign(state,{state:'done',gate:job.result?.gate?.reason||''});
  const recovered=await openCapture(job.output);if(recovered?.node)connect(record.node,recovered.node);await weave.add(job.output,undefined,{quiet:true});
  redraw();document.dispatchEvent(new Event('workspace-change'));return job;
 }catch(error){Object.assign(state,{state:'failed',error:error.message});throw error}
}
function openRecordingWorkspace(record,section='viewers'){
 if(record?.source)focusRecord(record);
 document.dispatchEvent(new CustomEvent('studio-workspace-open',{detail:{section}}));
}
const imports=createWorkspaceImports({
 keyOf:item=>[...imports.records.values()].find(record=>record.item.id===item.id&&(record.item.provider||'catalog')===(item.provider||'catalog'))?.key||sourceKey(item),
 create(record){
  const origin=visibleCanvasPoint({scrollLeft:space.scrollLeft,scrollTop:space.scrollTop,width:space.clientWidth,height:space.clientHeight,zoom:window.getGraphZoom(),originX:window.getGraphOrigin().x,originY:window.getGraphOrigin().y});record.x=origin.x;record.y=origin.y;nextLane++;record.nodes=new Set();record.topics=new Map();record.removedTopics=new Set();
  record.node=card(record.item.name,'Importing recording…',record.x,record.y,'source');record.node.style.width='260px';record.node.classList.add('busy');record.nodes.add(record.node);
  record.node.querySelector('.head button').onclick=async()=>{if(record.state==='loading'){record.controller.abort(new DOMException('Import cancelled','AbortError'));await record.promise}imports.discard(record)};
  record.node.dataset.importKey=record.key;
  document.dispatchEvent(new CustomEvent('studio-view',{detail:'flow'}));record.node.scrollIntoView({block:'center',inline:'center'});
 },
 resolve:resolvedItem,
 async decode(item,signal){
  if(item.kind==='bag'){const {BagSource}=await import('./bag-source.js');return BagSource.open(item,{fetchImpl:(url,options={})=>fetch(url,{...options,signal})})}
  if(item.kind!=='mcap')throw Error('Choose an MCAP or rosbag recording');
  const source=await IndexedMcapSource.open(item.url,{fetchImpl:(url,options={})=>fetch(url,{...options,signal})});
  if(!source)throw Error('This recording has no usable MCAP chunk index');
  // ROS 2 (ros2 bag) recordings: the GPS / dead-reckoned track comes from the server's cached sparse
  // summary instead of reading every chunk of a camera recording through the browser.
  if([...source.channels.values()].some(c=>c.messageEncoding==='cdr'&&/^[\w]+\/msg\/[\w]+$/.test(source.schemas.get(c.schemaId)?.name||''))){source.ros2=true;source.recordingTrack=async()=>{const r=await fetch('/api/ros2/summary?id='+encodeURIComponent(item.id));let s=null;try{s=await r.json()}catch{}if(!r.ok)throw Error(s?.error||`ROS 2 summary → HTTP ${r.status}`);return s.track||{frames:[],source:'No GPS track'}}}
  return source;
 },
 async ready(record){
  const {source:src,item}=record;const node=record.node;node.classList.remove('busy');node.classList.add('complete');node.dataset.captureId=item.id;node.title=item.source||item.name;
  node.querySelector('.head b').textContent=item.name;node.querySelector('.body').textContent=`${(item.bytes/1048576).toFixed(1)} MB · ${item.kind.toUpperCase()}\n${src.channels.size} topics · ${src.chunkCount} chunks`;
  // One recording workspace (right rail) replaces the scattered per-feature pages: viewers +
  // advanced SLAM, depth, poses/COLMAP and reconstruction/LichtFeld are toggle sections there.
  actionButton(record,'Open workspace',()=>openRecordingWorkspace(record)).classList.add('primary');
  actionButton(record,'View topics',()=>focusRecord(record));
  actionButton(record,'SLAM preview',()=>addSlam(record));registerPort(node,'out',{kind:'capture',captureId:item.id},'Recording output · connect to SLAM preview');
  let topicY=record.y,color=null;const ordered=topicEntriesForView(src),nonvisual=ordered.filter(([,c])=>!topicIsVisual(c,src.schemas?.get(c.schemaId)?.name||''));record.dataTopics=[];record.dataExpanded=false;
  if(nonvisual.length){const group=card('Data feeds',`${nonvisual.length} non-visual topics`,record.x+310,record.y+14+(ordered.length-nonvisual.length)*35,'data-feeds');group.classList.add('data-feeds');group.style.width='350px';group.querySelector('.head button').hidden=true;group.querySelector('.body').innerHTML='<span class="data-summary">Poses, calibration, IMU and metadata. Kept in the recording and available to WEAVE.</span><button class="btn" data-toggle-feeds aria-expanded="false"></button>';group.querySelector('[data-toggle-feeds]').onclick=()=>{record.dataExpanded=!record.dataExpanded;layoutDataFeeds(record)};record.dataNode=group;record.nodes.add(group);connect(node,group)}
  for(const [id,channel]of ordered){
   const count=src.chanTimeline.get(id)?.length||0,topic=channel.topic;
   const schema=src.schemas?.get(channel.schemaId)?.name||'',visual=topicIsVisual(channel,schema);
   const c=card(topic,`${count.toLocaleString()} messages · ${channel.messageEncoding}`,record.x+310,topicY,'topic');c.style.width='350px';c.style.minHeight='28px';c.classList.add('compact-topic');c.dataset.captureId=item.id;c.dataset.topic=topic;c.title=`${item.name} · ${topic} · ${count} messages`;
   record.nodes.add(c);record.topics.set(topic,c);c.dataset.depthInput=String(visual&&/depth/i.test(topic));c.dataset.rgbInput=String(visual&&!/depth|normal|tensor/i.test(topic)&&!/DepthImage/i.test(schema));const heading=c.querySelector('.head');heading.setAttribute('role','button');heading.tabIndex=0;heading.setAttribute('aria-label',`View ${topic}, ${count} messages`);heading.draggable=false;
   const view=()=>focusRecord(record,topic);
   heading.onkeydown=e=>{if((e.key==='Enter'||e.key===' ')&&!e.target.closest('button,input,select,textarea')){view();e.preventDefault()}};
   const grip=document.createElement('span');grip.className='topic-grip';grip.textContent='⠿';grip.title='Drag topic';
   const check=document.createElement('button');check.className='topic-check';check.textContent='○';check.setAttribute('aria-label',`Select ${topic}`);check.setAttribute('aria-pressed','false');check.onclick=e=>{e.stopPropagation();graph.select(c,{metaKey:true})};
   const star=document.createElement('button');star.className='topic-star';const ref=storedTopic(item,topic),key=sourceKey(ref);star.textContent=libraryState.favorites.includes(key)?'★':'☆';star.setAttribute('aria-label',`Favorite ${topic}`);star.onclick=async e=>{e.stopPropagation();try{libraryState=toggleFavorite(libraryState,ref);await saveLibrary();star.textContent=libraryState.favorites.includes(key)?'★':'☆'}catch(error){sourceStatus(error.message,'error')}};
   heading.insertBefore(grip,heading.firstChild);heading.append(check,star);
   if(!visual){c.hidden=true;record.dataTopics.push(c);const expand=document.createElement('button');expand.className='topic-data-toggle';expand.textContent='▸';expand.setAttribute('aria-label',`Expand details for ${topic}`);expand.setAttribute('aria-expanded','false');expand.onclick=e=>{e.stopPropagation();const open=c.classList.toggle('data-expanded');expand.textContent=open?'▾':'▸';expand.setAttribute('aria-expanded',String(open));expand.setAttribute('aria-label',`${open?'Collapse':'Expand'} details for ${topic}`);layoutDataFeeds(record)};heading.insertBefore(expand,grip);const body=c.querySelector('.body');body.replaceChildren();const info=document.createElement('pre');info.className='topic-message-summary';info.textContent=`${schema||'Schema not declared'}\n${channel.messageEncoding} · ${count.toLocaleString()} messages`;const inspect=document.createElement('button');inspect.className='btn';inspect.textContent='Inspect at playhead';inspect.onclick=view;body.append(info,inspect)}
   if(visual&&count&&!/camera_info|metadata|imu|pose/i.test(topic)&&(/color|rgb|thermal|image/i.test(topic)||/Image|ColorFrame/.test(schema))&&!/depth/i.test(topic)){
    const nn=document.createElement('button');nn.className='topic-model';nn.textContent='NN＋';nn.title='Process this topic with a neural network';nn.setAttribute('aria-label',`Add model node for ${topic}`);nn.onclick=e=>{e.stopPropagation();if(loadingWorkspace){window.toast('Workspace is opening. Add the node after restoration finishes.');return}modelNodes.add(record,topic)};heading.append(nn);customNodes.decorateTopic(heading,record,topic);
   }
   heading.addEventListener('click',e=>{if(!e.target.closest('button,.topic-grip'))view()});
   connect(visual?node:record.dataNode,c);registerPort(c,'out',{kind:'topic',captureId:item.id,topic},'Topic output · click then an input, or drag to connect');c.querySelector('.head button').onclick=()=>removeTopic(record,topic);
   const slam=document.createElement('button');slam.className='topic-model';slam.textContent='SLAM';slam.title='Create SLAM preview';slam.onclick=()=>addSlam(record,topic);heading.append(slam);
   if(visual&&/depth/i.test(topic)){c.classList.add('depth-topic');c.querySelector('.body').replaceChildren();const enhance=document.createElement('button');enhance.className='btn';enhance.textContent='Enhance with Depth Anything';enhance.onclick=()=>modelNodes.addDepthEnhancement(record,topic);c.querySelector('.body').append(enhance)}
   if(visual)topicY+=Math.max(c.offsetHeight,c.classList.contains('depth-topic')?76:35)+6;
   if(!color&&/color|rgb|camera.*image/i.test(topic)&&!/camera_info|depth|metadata/i.test(topic)&&count)color={node:c,topic};
  }
  if(record.dataNode)record.dataNode.style.top=(topicY+12)+'px';
  const newCollector=!collector?.isConnected,clusterRight=Math.max(...[...record.nodes].filter(n=>!n.hidden).map(n=>n.offsetLeft+n.offsetWidth));
  ensureCollector({x:clusterRight+48,y:record.node.offsetTop});record.fitCollector=newCollector?collector:null;
  // Registration with Weave must never turn an import into a navigation action.
  if(['mcap','bag'].includes(item.kind))try{await weave.add(item,[],{quiet:true,description:{topics:[...src.channels].map(([id,c])=>({topic:c.topic,count:src.chanTimeline.get(id)?.length||0}))}})}catch(error){sourceStatus(`Topics ready · collector: ${error.message}`,'error')}
  // THERMAL SIDECAR: cached S3 bags without thermal.bin get an explicit attach action.
  if(item.kind==='bag')import('./thermal-ui.js').then(({mountThermalAttach})=>mountThermalAttach(record,{actionButton,reopen:()=>{imports.discard(record);openCapture(item)}})).catch(error=>sourceStatus(error.message,'error'));
  layoutDataFeeds(record);refreshRecordingChoices();redraw();record.pendingImportFit=!loadingWorkspace;window.toast(`${item.name} · ${src.channels.size} topics added`);document.dispatchEvent(new Event('workspace-change'));
 },
 failed(record,error){record.node.classList.remove('busy');record.node.classList.add('error');record.node.querySelector('.body').textContent=`Import failed · ${error.message}`;actionButton(record,'Retry import',()=>{const item=record.item;imports.discard(record);openCapture(item)})},
 focus:focusRecord,
 remove(record){annotationNodes.removeRecord(record);modelNodes.removeRecord(record);customNodes.removeRecord(record);for(const entry of [...slamNodes.values()])if(entry.record===record){disconnectNode(entry.node);entry.node.remove();slamNodes.delete(entry.id)}for(const entry of [...slamViewerNodes.values()])if(entry.record===record){disconnectNode(entry.node);entry.node.remove();slamViewerNodes.delete(entry.id)}for(const node of record.nodes){disconnectNode(node);node.remove()}if(activeRecord===record){activeRecord=null;recordingSelection=null;window.studioRecordingSelection=null;clearRecording()}weave.remove(record.item.id);refreshRecordingChoices();document.querySelector('#empty').hidden=!!space.querySelector('.card');redraw()}
});
async function openCapture(item,focusTopic=null){
 library.close();document.querySelector('#modal').close();
 return imports.add(item,{topic:focusTopic});
}
async function upload(files,action='flow'){
 for(const file of files){const extension=file.name.split('.').pop().toLowerCase(),item={provider:'upload',id:crypto.randomUUID(),name:file.name,bytes:file.size,file,kind:['mcap','bag'].includes(extension)?extension:extension==='srt'?'srt':'video'};
  if(action==='flow'&&canOpen(item)){const record=await openCapture(item);if(record.state==='error')throw record.error}
  else if(canOpen(item))await dropSources([item],action);else await weave.add(await resolvedItem(item),undefined,{quiet:action!=='weave'});
 }
 await loadSources();
}
const input=document.querySelector('#input');input.accept='.mcap,.bag,.mp4,.mov,.m4v,.webm,.mkv,.srt';input.onchange=async e=>{const action=chooseAction;chooseAction='open';try{await upload([...e.target.files],action==='weave'?'weave':'flow')}catch(error){window.toast(error.message)}e.target.value=''};
space.ondrop=async e=>{e.preventDefault();space.classList.remove('over');try{const dragged=dragPayload(e);if(dragged.length)await dropSources(dragged,'flow');else await upload([...e.dataTransfer.files],'flow')}catch(error){window.toast(error.message)}};
document.querySelector('#import').onclick=()=>{chooseAction='open';document.querySelector('#modal').close();input.click()};
document.querySelector('#files').onclick=()=>{chooseAction='open';input.click()};
function clearWorkspace(){for(const transfer of activeTransfers)transfer.cancel();annotationNodes.clear();modelNodes.clear();customNodes.clear();imports.clear();for(const note of space.querySelectorAll('[data-kind="notes"]'))note.remove();collector?.remove();activeRecord=null;recordingSelection=null;window.studioRecordingSelection=null;nextLane=0;collector=null;graph.clear();for(const entry of slamNodes.values())entry.node.remove();slamNodes.clear();for(const entry of slamViewerNodes.values())entry.node.remove();slamViewerNodes.clear();weave.clear();links=[];plane.querySelectorAll('.graph-edge-remove').forEach(n=>n.remove());edges.replaceChildren();document.querySelector('#empty').hidden=false;clearRecording();restoreWorkspaceReviews([]);document.dispatchEvent(new CustomEvent('studio-view',{detail:'flow'}))}
document.querySelector('#recording-choice').onchange=e=>{const record=imports.records.get(e.target.value);if(record)focusRecord(record)};
const button=document.createElement('button');button.className='btn';button.textContent='Recordings';button.onclick=()=>showLibrary();document.querySelector('header').insertBefore(button,document.querySelector('#layout'));
document.querySelector('#empty h1').textContent='Start with a recording.';document.querySelector('#empty p').textContent='Drop an MCAP or bag here, or select one from Sources. Each import becomes connected topic nodes.';
const emptyImport=document.createElement('button');emptyImport.className='btn primary';emptyImport.textContent='Import recording';emptyImport.onclick=()=>{chooseAction='open';input.click()};document.querySelector('#empty').append(emptyImport);
try{await loadLibrary()}catch(e){sourceStatus(`Folders unavailable · ${e.message}`,'error')}
// Catalog is a source browser, never an implicit workspace selection.
refreshRecordingChoices();clearRecording();await loadSources();

const addNN=document.createElement('button');addNN.className='btn';addNN.id='add-model-node';addNN.textContent='＋ NN / Transformer node';document.querySelector('#modal').append(addNN);
addNN.onclick=()=>{
 if(loadingWorkspace){window.toast('Workspace is opening. Add the node after restoration finishes.');return}
 const viewed=getViewedFrame(),record=[...imports.records.values()].find(r=>r.item.id===viewed?.captureId)||activeRecord;
 const topic=record&&([...record.topics].find(([t,n])=>t===viewed?.topic&&n.dataset.rgbInput==='true')||[...record.topics].find(([,n])=>n.dataset.rgbInput==='true'))?.[0];
 if(!topic){window.toast('Import a recording and select an image topic first');return}
 document.querySelector('#modal').close();modelNodes.add(record,topic);
};

// Recording workspace API (recording-workspace.js). Read-mostly views of graph state + the shared
// job cores; the workspace never manipulates graph DOM directly.
window.studioWorkspaceApi={
 record:id=>[...imports.records.values()].find(r=>r.item.id===id&&r.state==='ready')||null,
 records:()=>[...imports.records.values()].filter(r=>r.state==='ready'&&r.source),
 focusTopic:(record,topic)=>focusRecord(record,topic),
 openCapture,
 modelNodes:captureId=>[...modelNodes.list(captureId),...(customNodes.list?.(captureId)||[])],
 runNode:id=>modelNodes.runNode(id),runOnMax:(id,options)=>modelNodes.runOnMaxNode(id,options),viewNode:id=>modelNodes.viewNode(id),configureNode:id=>modelNodes.configureNode(id),
 addDepthEnhancement:(record,topic)=>modelNodes.addDepthEnhancement(record,topic),
 detectVio:captureId=>{const r=[...imports.records.values()].find(x=>x.item.id===captureId);return r?detectVioPose(r):null},
 groundedFor:captureId=>{const out=[...(groundedBy.get(captureId)||[])],base=[...imports.records.values()].find(r=>r.item.id===captureId)?.item.name.replace(/\.[^.]+$/,'');for(const r of imports.records.values())if(r.state==='ready'&&(r.item.sourceCaptureId===captureId||(/^grounded-/.test(r.item.id)&&base&&r.item.name===`${base}-grounded.mcap`))&&r.topics?.has(GROUNDED_DEPTH_TOPIC)&&!out.some(g=>g.captureId===r.item.id))out.push({captureId:r.item.id,topic:GROUNDED_DEPTH_TOPIC,name:r.item.name,item:r.item});return out},
 groundDepth:({captureId,topic,depthTopic,model,maxFrames,coverage,aggression,onStage,alive,onJob})=>runGrounding({captureId,topic,depthTopic,model,maxFrames,coverage,aggression,onStage,alive,onJob}),
 // Studio sketch page (studio-sketch.js): drive NN / Depth Anything / custom nodes without their Flow cards.
 nn:{add:(record,topic,config={})=>modelNodes.add(record,topic,{open:false,config}),update:(id,patch)=>modelNodes.update(id,patch),config:id=>modelNodes.config(id),describe:id=>modelNodes.describe(id),
  preview:id=>modelNodes.previewNode(id),run:id=>modelNodes.runNode(id),runOnMax:(id,options)=>modelNodes.runOnMaxNode(id,options),cancel:id=>modelNodes.cancelNode(id),remove:id=>modelNodes.removeNode(id),
  view:id=>modelNodes.viewNode(id),settings:id=>modelNodes.configureNode(id),attachInput:(id,record,topic)=>modelNodes.attachInput(id,record,topic),attachDepthReference:(id,record,topic)=>modelNodes.attachDepthReference(id,record,topic),
  connectOutput:id=>modelNodes.connectOutput(id),status:id=>{const c=modelNodes.config(id);return c?modelNodes.list(c.captureId).find(n=>n.id===id)||null:null}},
 custom:{types:()=>customNodes.types(),add:(record,topic,typeId)=>customNodes.add(record,topic,typeId),run:(id,options)=>customNodes.runNode(id,options),describe:id=>customNodes.describe(id),view:id=>customNodes.viewNode(id),
  remove:id=>customNodes.removeNode(id),attachInput:(id,record,topic)=>customNodes.attachInput(id,record,topic),openWizard:()=>customNodes.openWizard(),openManager:()=>customNodes.openManager()},
 slamPreview:detail=>document.dispatchEvent(new CustomEvent('studio-slam-preview',{detail,bubbles:true})),
 resolveAdvanced:entry=>resolveSlamViewerDetail(entry),
 makeDataset:(entry,{onStage}={})=>runMakeDataset(entry,{onStage}),
 recoverPoses:(record,topic,options)=>runPoseRecovery(record,topic,options),
 recoveryState:captureId=>recoveryStates.get(captureId)||null,
 showReconstruction:(item,options)=>showReconstruction(item,options),
 annotations:{list:captureId=>annotationNodes.list(captureId),get:id=>annotationNodes.get(id),update:(id,patch)=>annotationNodes.update(id,patch),setFrame:(id,index,o)=>annotationNodes.setFrame(id,index,o),setFollow:(id,on)=>annotationNodes.setFollow(id,on),
  showOverlay:id=>annotationNodes.showOverlay(id),exportDataset:id=>annotationNodes.exportDataset(id),cancelExport:id=>annotationNodes.cancelExport(id),refresh:id=>annotationNodes.refresh(id),
  add:(record,modelNodeId)=>annotationNodes.add(record,{modelNodeId}),openOutput:item=>openCapture(item)},
};
document.dispatchEvent(new Event('studio-workspace-api'));
const panes=mountPaneControls({onChange:()=>document.dispatchEvent(new Event('workspace-change'))});
document.addEventListener('studio-window-menu',()=>panes.openMenu());
document.addEventListener('studio-map-focus',e=>{const state=panes.capture();panes.restore({...state,maximized:e.detail?'map':null,...(e.detail?{visible:{...state.visible,review:true,map:true}}:{})});document.dispatchEvent(new Event('workspace-change'))});
const boxOf=node=>node?{x:node.offsetLeft,y:node.offsetTop,width:node.offsetWidth,height:node.offsetHeight}:null;
function place(node,box){if(!node||!box)return;node.style.left=box.x+'px';node.style.top=box.y+'px';if(box.width)node.style.width=box.width+'px';if(box.height)node.style.height=box.height+'px'}
function captureWorkspace(){
 if([...imports.records.values()].some(r=>r.state==='loading'))throw Error('Wait for recording imports to finish before saving');
 const w=weave.capture(),captures=new Map();
 for(const record of imports.records.values())if(record.state==='ready')captures.set(record.item.id,{captureId:record.item.id,ref:{id:record.item.id},identity:{name:record.item.name,kind:record.item.kind,bytes:record.item.bytes},inFlow:true,sourceBox:boxOf(record.node),dataBox:boxOf(record.dataNode),dataExpanded:!!record.dataExpanded,removedTopics:[...record.removedTopics],topics:[...record.topics].map(([topic,node])=>({topic,box:boxOf(node),expanded:node.classList.contains('data-expanded')}))});
 for(const s of w.sources)if(!captures.has(s.item.id))captures.set(s.item.id,{captureId:s.item.id,ref:{id:s.item.id},identity:s.item,inFlow:false});
 return normalizeWorkspaceState({captures:[...captures.values()],models:[...modelNodes.capture(),...customNodes.capture()],graph:{version:1,edges:editableEdges(),slam:[...slamNodes.values()].map(n=>({id:n.id,captureId:n.record.item.id,topic:n.topic,box:boxOf(n.node)})),annotations:annotationNodes.capture(),slamViewers:[...slamViewerNodes.values()].map(n=>({id:n.id,captureId:n.record.item.id,box:boxOf(n.node),poseMode:n.poseMode,poseFill:n.poseFill,nn:{depth:n.feeds.depth?.type==='model'?!!n.feeds.depth.nnEnabled:false,color:n.feeds.color?.type==='model'?!!n.feeds.color.nnEnabled:false}}))},weave:w,reviews:captureWorkspaceReviews(),view:captureWorkspaceView(),panes:panes.capture(),canvas:{zoom:window.getGraphZoom(),origin:window.getGraphOrigin(),scrollLeft:space.scrollLeft,scrollTop:space.scrollTop},collector:boxOf(collector),notes:[...space.querySelectorAll('[data-kind="notes"]')].map(n=>({id:n.dataset.noteId,text:n.querySelector('.body').textContent,box:boxOf(n)}))});
}
async function applyWorkspace(raw,catalogItems){
 const state=normalizeWorkspaceState(raw),mapping=new Map(state.captures.map(c=>[c.captureId,c.ref?.id])),actual=new Map();
 for(const c of state.captures){const item=catalogItems.get(c.ref?.id);if(!item||item.kind!==c.identity.kind)throw Error(`Relink ${c.identity.name} before opening the workspace`);actual.set(item.id,item)}
 const savedGraph=remapGraph(state.graph,mapping);
 loadingWorkspace=true;
 try{
  clearWorkspace();panes.restore(state.panes);restoreWorkspaceReviews(state.reviews.map(r=>({...r,captureId:mapping.get(r.captureId)})));
  for(const c of state.captures.filter(c=>c.inFlow||state.graph.edges.some(e=>e.from.captureId===c.captureId))){
   const record=await openCapture(actual.get(mapping.get(c.captureId)));if(record.state!=='ready')throw Error(record.error?.message||'Recording could not be opened');const required=new Set([...c.topics.map(t=>t.topic),...state.models.filter(m=>m.captureId===c.captureId).map(m=>m.topic)]);for(const topic of required)if(!record.topics.has(topic))throw Error(`${record.item.name} is missing ${topic}; relink the correct recording`);place(record.node,c.sourceBox);record.x=record.node.offsetLeft;place(record.dataNode,c.dataBox);record.dataExpanded=c.dataExpanded;
   for(const saved of c.topics){const node=record.topics.get(saved.topic);if(!node)continue;node.classList.toggle('data-expanded',saved.expanded);const toggle=node.querySelector('.topic-data-toggle');if(toggle){toggle.textContent=saved.expanded?'▾':'▸';toggle.setAttribute('aria-expanded',String(saved.expanded));toggle.setAttribute('aria-label',`${saved.expanded?'Collapse':'Expand'} details for ${saved.topic}`)}place(node,saved.box);node.dataset.dataPlaced='true'}
   layoutDataFeeds(record);for(const t of c.removedTopics)removeTopic(record,t);
  }
  const w={...state.weave,sources:state.weave.sources.map(s=>({...s,captureId:mapping.get(s.captureId)})),replacements:state.weave.replacements.filter(r=>mapping.get(r.sourceId)===r.sourceId).map(r=>({...r,sourceId:mapping.get(r.sourceId)})),srt:mapping.get(state.weave.srt)||''};await weave.restore(w,actual);
  for(const record of imports.records.values()){const configs=state.models.filter(m=>mapping.get(m.captureId)===record.item.id).map(m=>({...m,captureId:record.item.id,inputConnected:savedGraph.edges.some(e=>e.to.kind==='model'&&e.to.nodeId===m.nodeId&&!e.to.port),depthReferenceConnected:savedGraph.edges.some(e=>e.to.kind==='model'&&e.to.nodeId===m.nodeId&&e.to.port==='depth-reference'),connected:m.captureId===record.item.id&&savedGraph.edges.some(e=>e.from.kind==='model'&&e.from.nodeId===m.nodeId),...(m.captureId!==record.item.id?{lastJobId:null}:{})}));await modelNodes.restore(record,configs.filter(m=>!m.customNodeId));await customNodes.restore(record,configs.filter(m=>m.customNodeId))}
  for(const saved of savedGraph.annotations||[]){const record=[...imports.records.values()].find(r=>r.item.id===saved.captureId);if(!record)continue;annotationNodes.add(record,{saved,restoring:true});const edge=savedGraph.edges.find(e=>e.to.kind==='annotation'&&e.to.nodeId===saved.id);if(edge)try{annotationNodes.attachModel(saved.id,edge.from.nodeId)}catch{}}
  for(const edge of savedGraph.edges)if(edge.from.kind==='topic'&&edge.to.kind==='weave'){const record=[...imports.records.values()].find(r=>r.item.id===edge.from.captureId);if(record)await connectTopic(record,edge.from.topic)}
  for(const saved of savedGraph.slam){const record=[...imports.records.values()].find(r=>r.item.id===saved.captureId);if(!record)continue;const entry=addSlam(record,saved.topic,saved),edge=savedGraph.edges.find(e=>e.to.kind==='slam'&&e.to.nodeId===saved.id);if(edge)attachSlam(entry,record,edge.from.topic||null,{announce:false})}
  for(const saved of savedGraph.slamViewers||[]){const record=[...imports.records.values()].find(r=>r.item.id===saved.captureId);if(!record)continue;const entry=addSlamViewer(record,saved);
   for(const port of ['depth','pose','color']){const edge=savedGraph.edges.find(e=>e.to.kind==='slam-viewer'&&e.to.nodeId===saved.id&&e.to.port===port);if(!edge)continue;
    try{if(edge.from.kind==='model')attachSlamModelFeed(entry,edge.from.nodeId,port);else{const r=[...imports.records.values()].find(x=>x.item.id===edge.from.captureId);if(r)attachSlamFeed(entry,r,edge.from.topic||null,port)}}catch{}}
   if(saved.nn){if(entry.feeds.depth?.type==='model')entry.feeds.depth.nnEnabled=!!saved.nn.depth;if(entry.feeds.color?.type==='model')entry.feeds.color.nnEnabled=!!saved.nn.color}
   updateSlamViewer(entry)}
  syncWeave();
  for(const note of state.notes){const n=window.panel('Notes');n.dataset.noteId=note.id;n.querySelector('.body').textContent=note.text;place(n,note.box)}
  if(state.collector)place(ensureCollector(),state.collector);
  const focused=[...imports.records.values()].find(r=>r.item.id===mapping.get(state.view.captureId));if(focused){const review=state.reviews.find(r=>r.captureId===state.view.captureId);focusRecord(focused,review?.topic)}
  if(state.view.modelNodeId){modelNodes.viewNode(state.view.modelNodeId);customNodes.viewNode(state.view.modelNodeId)}restoreMapMode(state.view.mapMode);document.dispatchEvent(new CustomEvent('studio-view',{detail:state.view.mode}));panes.restore(state.panes);window.setGraphOrigin(state.canvas.origin);window.setGraphZoom(state.canvas.zoom);space.scrollLeft=state.canvas.scrollLeft;space.scrollTop=state.canvas.scrollTop;redraw();
 }finally{loadingWorkspace=false}
}
const workspaceUI=mountWorkspaceUI({capture:captureWorkspace,apply:applyWorkspace,clear:()=>{clearWorkspace();panes.reset();window.setGraphOrigin();window.setGraphZoom(1)},onStatus:text=>document.querySelector('#workspace-status-detail').textContent=text});
await workspaceUI.boot();
