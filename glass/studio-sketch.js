// STUDIO page (Ben's 2026-10-08 sketch): one screen = Sources (left) · node canvas (centre top) ·
// main playback (centre bottom) · node palette + details/control (right).
//
// It is a second VIEW over the same workspace, next to Flow / Map / Weave: every node here is a
// thin proxy over the existing machinery, never a re-implementation —
//   Source        → an imported recording (graph-main imports, IndexedMcapSource / BagSource)
//   NN            → a model node (model-node-ui.js, JSON output) + an Annotation node
//                   (annotation-node-ui.js: per-frame counts, colored / masked / JSON export),
//                   tiling + Run on max (model-node-remote.mjs) and the run bar under the scrubber
//   Depth Anything→ a Depth Anything model node (modelNodes.addDepthEnhancement / depth reference)
//   Depth Enhance → the grounding producer (/api/depth/ground/run, depth-ground.mjs +
//                   tools/depth_ground.py) with the new `aggression` sensor⊕model blend
//   SLAM          → the Advanced SLAM viewer (resolveSlamViewerDetail → studio-slam-preview), its
//                   accumulation controls (viewer-rail.js) and the reconstruction / LichtFeld UIs
//   Custom        → custom node instances (custom-node-ui.js)
// The main playback is the existing transport (PRE / POST wells, scrubber, NN run bar, map); the
// selected node decides which output it shows. Wiring uses graph-interactions.js and graph-main's
// connector curve, repainting connectors synchronously whenever a node's content changes size.
import {mountGraphInteractions} from './graph-interactions.js';
import {curve} from './graph-main.js';
import {getViewedFrame,seekPlayhead} from './transport.js';
import {renderSourceThumbnail} from './source-thumbnail.js';
import {lockDepthRange,sharedDepthRange} from './depth-colormap.js';
import {poseTrackHealth} from './slam-preview-data.js';
import {poseHealthLabel} from './pose-sanitize.js';
import {DRIFT_POSE_MODES,driftPoseFeed,mountDriftSection} from './studio-slam-drift.js';
import {getSourceRotation,setSourceRotation,getRotationInfo,setDetectedRotation,detectRotation} from './source-rotation.js';
import {indexedMessage,decodeMessage} from './review-data.js';
import {NODE_TYPES,PALETTE,DTYPES,connectionProblem,outputSpec,classifySourceTopics,sourcePortsFor,mergeSourceResults,isRecording,providerLabel,
  OVERLAY_MODES,hexToRgb,maskOverlayPixels,frameCountRows,summaryFrameFor,clampAggression,aggressionLabel,DA_SIZES,RESEARCH_ONLY_NOTICE,daSize,SLAM_POSE_MODES,viewerPoseMode,
  serializeGraph,normalizeSavedGraph,placeNewNode,revealScroll,feedsInto} from './studio-sketch-state.js';
import {RGBD_POSE_MODE,resolveRgbdPose,runRgbdOdometry,mountRgbdControls,shouldAutoRunRgbd} from './studio-rgbd-pose.js';
import {ROS2_POSE_MODE,resolveRos2Pose,convertRos2Pose,mountRos2Controls,odometryTopics} from './studio-ros2-pose.js';
import {recordingHasDepth,noDepthReason} from './ros2-odometry.js';

const api=window.studioWorkspaceApi;
const STORE='studio-sketch-graph-v1',GROUNDED='/arachnid/depth_grounded';
const css=document.createElement('link');css.rel='stylesheet';css.href='./studio-sketch.css';document.head.append(css);
const $=s=>document.querySelector(s);
const el=(tag,cls,text)=>{const n=document.createElement(tag);if(cls)n.className=cls;if(text!=null)n.textContent=text;return n};
const btn=(text,title,cls='btn')=>{const b=el('button',cls,text);b.type='button';if(title)b.title=title;return b};
const toast=t=>window.toast?.(t);
async function getJson(url,options){const r=await fetch(url,options);let d=null;try{d=await r.json()}catch{}if(!r.ok)throw Error(d?.error||`${(options?.method||'GET')} ${url.split('?')[0]} → HTTP ${r.status}`);return d}

// ============================== shell ==============================
const tab=el('button',null,'Studio');tab.id='sketch-tab';tab.setAttribute('aria-pressed','false');tab.title='Studio · sources, node canvas, playback, palette and details on one screen';
$('.workspace-mode').append(tab);
const root=el('div');root.id='sketch-root';root.hidden=true;
root.innerHTML=`
<aside id="sketch-sources" class="glass" aria-label="Sources">
 <div class="sk-head"><b>SOURCES</b><small>GDrive · S3 · Local</small><button class="small-btn" data-src-refresh aria-label="Refresh sources">↻</button></div>
 <input data-src-search type="search" placeholder="Search Drive, S3 and local recordings" aria-label="Search sources across Drive, S3 and local">
 <div class="sk-chips" role="group" aria-label="Source filter"><button data-src-filter="all" aria-pressed="true">All</button><button data-src-filter="catalog" aria-pressed="false">Local</button><button data-src-filter="gdrive" aria-pressed="false">Drive</button><button data-src-filter="s3" aria-pressed="false">S3</button></div>
 <div class="sk-src-path" data-src-path></div>
 <div class="sk-tiles" data-src-tiles aria-live="polite"></div>
 <small class="sk-src-status" data-src-status role="status"></small>
</aside>
<section id="sketch-canvas" class="glass" aria-label="Node canvas">
 <div class="sk-canvas-eyebrow"><b>NODES</b><span>click an output port, then an input · drag to wire · select a node to view its output</span><span class="sk-zoom"><button class="small-btn" data-zoom="-" aria-label="Zoom out">−</button><output data-zoom-out>100%</output><button class="small-btn" data-zoom="+" aria-label="Zoom in">+</button><button class="small-btn" data-zoom="fit" aria-label="Fit all nodes">Fit</button></span></div>
 <div class="sk-canvas-scroll" data-canvas><div id="sketch-plane"><svg id="sketch-edges"></svg><div class="sk-canvas-empty" data-canvas-empty>Pick a recording on the left. It appears here as a SOURCE node with one port per topic it has.</div></div></div>
</section>
<div id="sketch-slam-host" hidden><div class="sk-slam-label" data-slam-label>SLAM · LIVE MAP</div></div>
<nav id="sketch-palette" class="glass" aria-label="Node palette"></nav>
<aside id="sketch-details" class="glass" aria-label="Node details and controls"><div class="sk-head"><b>DETAILS</b><small data-det-sub>Select a node</small></div><div class="sk-det-body" data-det-body><p class="sk-muted">Select a node on the canvas. Its controls appear here and the main playback switches to its output.</p></div></aside>`;
document.body.append(root);
const viewLabel=el('span','sk-view-label','MAIN VIEW');viewLabel.id='sketch-view-label';$('#transport .dock-heading')?.prepend(viewLabel);
const q=s=>root.querySelector(s);
let active=false;

function setTabs(){for(const id of ['flow-tab','map-tab','weave-tab'])$('#'+id)?.setAttribute('aria-pressed',active?'false':$('#'+id).getAttribute('aria-pressed'));tab.setAttribute('aria-pressed',String(active))}
function enter(){
  if(active)return;
  document.dispatchEvent(new CustomEvent('studio-view',{detail:'flow'}));// restore Flow panes (map un-maximised, transport shown)
  active=true;document.body.classList.add('sketch-mode');root.hidden=false;setTabs();
  try{if(location.hash!=='#studio')history.replaceState(null,'','#studio')}catch{}
  layoutRail();settlePanes();if(!tilesLoaded)void loadTiles();restoreGraph();refreshAll();
  if(!document.body.dataset.sketchView)setView('pre','select a node');if(selected)showView(selected);redraw();
}
function exit(){
  if(!active)return;active=false;returnSlamPane();returnAccum();document.body.classList.remove('sketch-mode');delete document.body.dataset.sketchView;root.hidden=true;hideOverlay();tab.setAttribute('aria-pressed','false');
  try{if(location.hash==='#studio')history.replaceState(null,'',location.pathname+location.search)}catch{}
}
tab.onclick=enter;
for(const id of ['flow-tab','map-tab','weave-tab'])document.addEventListener('click',e=>{if(e.target.closest?.('#'+id))exit()},true);
document.addEventListener('studio-view',e=>{if(!active)return;if(e.detail==='weave'||e.detail==='map')exit();else setTimeout(setTabs,0)});
document.addEventListener('keydown',e=>{if(e.altKey&&e.key.toLowerCase()==='s'&&!e.target.closest('input,textarea,select,[contenteditable]')){e.preventDefault();active?exit():enter()}});
// The playback rail grows with the NN run bar; the main view keeps the space above it.
const railObserver=new ResizeObserver(()=>layoutRail());railObserver.observe($('#playback-rail'));
function layoutRail(){const r=$('#playback-rail');if(!r)return;document.body.style.setProperty('--sk-rail-h',Math.ceil(r.getBoundingClientRect().height||96)+'px')}

// ============================== sources ==============================
let srcFilter='all',srcPrefix={gdrive:'',s3:''},srcRequest=0,tilesLoaded=false,pendingImport=null;
const search=q('[data-src-search]'),tiles=q('[data-src-tiles]'),srcStatus=q('[data-src-status]'),srcPath=q('[data-src-path]');
let searchTimer=null;search.oninput=()=>{clearTimeout(searchTimer);searchTimer=setTimeout(loadTiles,220)};search.onkeydown=e=>{if(e.key==='Enter'){clearTimeout(searchTimer);void loadTiles()}};
q('[data-src-refresh]').onclick=()=>loadTiles();
root.querySelectorAll('[data-src-filter]').forEach(b=>b.onclick=()=>{srcFilter=b.dataset.srcFilter;void loadTiles()});
async function listProvider(provider,qText){
  if(provider==='catalog')return getJson('/api/catalog');
  return getJson(`/api/source-list/${provider}?${new URLSearchParams({q:qText,prefix:srcPrefix[provider]||''})}`);
}
async function loadTiles(){
  tilesLoaded=true;const request=++srcRequest,qText=search.value.trim();
  root.querySelectorAll('[data-src-filter]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.srcFilter===srcFilter)));
  const providers=srcFilter==='all'?['catalog','gdrive','s3']:[srcFilter];
  srcStatus.textContent='Searching '+providers.map(providerLabel).join(' · ')+'…';tiles.setAttribute('aria-busy','true');
  const settled=await Promise.allSettled(providers.map(p=>listProvider(p,qText)));if(request!==srcRequest)return;
  const byProvider={},problems=[];settled.forEach((r,i)=>{if(r.status==='fulfilled')byProvider[providers[i]]=r.value;else problems.push(`${providerLabel(providers[i])} unavailable · ${r.reason?.message||r.reason}`)});
  const items=mergeSourceResults(byProvider,{q:qText,limit:srcFilter==='all'?90:150});
  const prefix=srcFilter!=='all'&&srcFilter!=='catalog'?srcPrefix[srcFilter]:'';srcPath.replaceChildren();
  if(prefix){const up=btn('← Up',`Back from ${prefix}`,'small-btn');up.onclick=()=>{const i=prefix.lastIndexOf('/');srcPrefix[srcFilter]=i>0?prefix.slice(0,i):'';void loadTiles()};srcPath.append(up,el('span','',`${providerLabel(srcFilter)} / ${prefix}`))}
  tiles.replaceChildren(addTile(),...items.map(tile));tiles.removeAttribute('aria-busy');
  srcStatus.textContent=`${items.length} result${items.length===1?'':'s'}${problems.length?' · '+problems.join(' · '):''}`;srcStatus.dataset.tone=problems.length?'warn':'';
}
function addTile(){const b=btn('','Import recordings or videos from this computer','sk-tile sk-tile-add');b.append(el('span','sk-plus','+'),el('small','','Import'));b.onclick=()=>{pendingImport={since:Date.now(),known:new Set(api.records().map(r=>r.item.id))};$('#input').click()};return b}
function tile(item){
  const b=btn('',`${item.name}\n${providerLabel(item.provider)} · ${item.source||item.detail||item.kind||''}`,'sk-tile');b.dataset.provider=item.provider;b.dataset.kind=item.kind||item.sourceType||'file';
  const thumb=renderSourceThumbnail(item);const face=el('span','sk-tile-face');b.dataset.itemId=item.id;
  if(item.provider==='catalog'){const deg=getSourceRotation(item.id);if(deg)face.dataset.rotate=deg}
  if(thumb)face.append(thumb);else face.append(el('span','sk-glyph',item.kind==='folder'?'▤':item.kind==='bag'?'BAG':item.kind==='mcap'?'MCAP':(item.kind||'FILE').toUpperCase().slice(0,4)));
  const size=Number.isFinite(item.bytes)&&item.bytes?` · ${(item.bytes/1048576).toFixed(item.bytes>1e9?0:1)} MB`:'';
  b.append(face,el('b','',item.name||item.id),el('small','',`${providerLabel(item.provider)}${item.kind==='folder'?' · folder':size}`));
  if(!isRecording(item)&&item.kind!=='folder')b.classList.add('sk-tile-dim');
  b.onclick=async()=>{
    if(item.kind==='folder'){srcFilter=item.provider;srcPrefix[item.provider]=item.id;void loadTiles();return}
    if(!isRecording(item)){toast('Only MCAP, rosbag and video recordings open as a source');return}
    b.classList.add('sk-loading');srcStatus.textContent=`Loading ${item.name}…`;
    try{const record=await api.openCapture(item);if(record?.state!=='ready')throw record?.error||Error('Recording could not be opened');addSourceNode(record);srcStatus.textContent=`${item.name} loaded`}
    catch(e){srcStatus.textContent=e.message;srcStatus.dataset.tone='error';toast(e.message)}finally{b.classList.remove('sk-loading')}
  };
  return b;
}
document.addEventListener('workspace-change',()=>{
  if(!pendingImport||!active)return;
  const fresh=api.records().find(r=>!pendingImport.known.has(r.item.id));if(fresh){pendingImport=null;addSourceNode(fresh)}
  else if(Date.now()-pendingImport.since>10*60e3)pendingImport=null;
});

// ============================== canvas / graph ==============================
const scroll=q('[data-canvas]'),plane=q('#sketch-plane'),edgesSvg=q('#sketch-edges');
const nodes=new Map();let edges=[],selected=null,restoring=false,zoom=1;
const graph=mountGraphInteractions({space:scroll,plane,getZoom:()=>zoom,onConnect:(o,i)=>connect(o.endpoint,i.endpoint),onChange:()=>{save();redraw()},
  onSelect:list=>{const n=list.length===1?nodes.get(list[0].dataset.sketchId):null;if(n&&n!==selected)select(n)}});
const cardObserver=new ResizeObserver(()=>redraw());
function setZoom(z){zoom=Math.max(.3,Math.min(1.25,Math.round(z*100)/100));plane.style.zoom=zoom;q('[data-zoom-out]').textContent=Math.round(zoom*100)+'%';redraw()}
function fitCanvas(){
  const list=[...nodes.values()].map(n=>n.el).filter(Boolean);if(!list.length)return setZoom(1);
  const l=Math.min(...list.map(n=>n.offsetLeft)),t=Math.min(...list.map(n=>n.offsetTop)),r=Math.max(...list.map(n=>n.offsetLeft+n.offsetWidth)),b=Math.max(...list.map(n=>n.offsetTop+n.offsetHeight));
  setZoom(Math.min(1,(scroll.clientWidth-36)/(r-l+24),(scroll.clientHeight-30)/(b-t+24)));scroll.scrollLeft=Math.max(0,(l-12)*zoom);scroll.scrollTop=Math.max(0,(t-12)*zoom);redraw();
}
// A new node must be visible without Fit: pan (never re-zoom) until its card is inside the viewport.
function revealNode(n){if(!n?.el)return;const to=revealScroll({x:n.el.offsetLeft,y:n.el.offsetTop,w:n.el.offsetWidth,h:n.el.offsetHeight},{scrollLeft:scroll.scrollLeft,scrollTop:scroll.scrollTop,width:scroll.clientWidth,height:scroll.clientHeight,zoom});
  if(to){scroll.scrollLeft=to.left;scroll.scrollTop=to.top;redraw()}}
root.querySelectorAll('[data-zoom]').forEach(b=>b.onclick=()=>b.dataset.zoom==='fit'?fitCanvas():setZoom(zoom+(b.dataset.zoom==='+'?.1:-.1)));
scroll.addEventListener('wheel',e=>{if(!(e.ctrlKey||e.metaKey))return;e.preventDefault();setZoom(zoom*(e.deltaY<0?1.08:1/1.08))},{passive:false});
function redraw(){
  const r=plane.getBoundingClientRect(),z=zoom;edgesSvg.setAttribute('width',plane.scrollWidth);edgesSvg.setAttribute('height',plane.scrollHeight);
  for(const e of edges){
    const a=e.fromEl.getBoundingClientRect(),b=e.toEl.getBoundingClientRect();if(!e.fromEl.isConnected||!e.toEl.isConnected)continue;
    const x1=(a.right-r.left)/z,y1=(a.top-r.top+a.height/2)/z,x2=(b.left-r.left)/z,y2=(b.top-r.top+b.height/2)/z;
    e.path.setAttribute('d',curve(x1,y1,x2,y2));Object.assign(e.remove.style,{left:((x1+x2)/2-9)+'px',top:((y1+y2)/2-9)+'px'});
  }
  q('[data-canvas-empty]').hidden=nodes.size>0;
}
document.addEventListener('graph-layout',()=>{if(active)redraw()});scroll.addEventListener('scroll',redraw);
let lastAdded=null;
const boxOf=n=>({x:n.el.offsetLeft,y:n.el.offsetTop,w:n.el.offsetWidth,h:n.el.offsetHeight});
/** A free spot in the VISIBLE canvas, next to the selected (else last added) node when possible. */
function freePosition(w=230,h=150,type=''){
  const boxes=[...nodes.values()].filter(n=>n.el).map(boxOf);
  const view={x:scroll.scrollLeft/zoom,y:scroll.scrollTop/zoom,w:(scroll.clientWidth||900)/zoom,h:(scroll.clientHeight||600)/zoom};
  const anchorNode=[selected,lastAdded].find(n=>n?.el&&nodes.has(n.id));
  return placeNewNode({boxes,size:{w,h},view,anchor:anchorNode?boxOf(anchorNode):null,source:type==='source'});
}
function makeCard(n,title,badge){
  const c=el('section','card glass sketch-node');c.dataset.sketchId=n.id;c.dataset.sketchType=n.type;c.style.left=n.x+'px';c.style.top=n.y+'px';
  const head=el('div','head');head.append(el('i'),el('b','',title));const close=btn('×','Remove node','');close.setAttribute('aria-label','Remove node');head.append(close);
  const body=el('div','body');if(badge)body.append(el('span','sk-badge',badge));const ports=el('div','sk-ports');const status=el('p','sk-node-status');status.setAttribute('role','status');body.append(ports,status);
  c.append(head,body);plane.append(c);cardObserver.observe(c);
  close.onclick=e=>{e.stopPropagation();removeNode(n)};
  c.addEventListener('pointerup',()=>{n.x=c.offsetLeft;n.y=c.offsetTop;save()});
  n.el=c;n.portsEl=ports;n.statusEl=status;return c;
}
function portRow(n,direction,spec){
  const row=el('div',`sk-port-row sk-${direction}`),p=el('button',`sk-port sk-port-${direction}`);p.type='button';
  p.dataset.dtype=direction==='out'?spec.dtype:spec.accepts.join(' ');
  const label=el('span','sk-port-label',spec.label);
  graph.registerPort(p,{direction,endpoint:{kind:'sketch',node:n.id,port:spec.port,dtype:spec.dtype},label:direction==='out'?`${spec.label} · ${DTYPES[spec.dtype]} · click then an input`:`${spec.label} · accepts ${spec.accepts.map(d=>DTYPES[d]).join(' / ')}`,node:n.el});
  if(direction==='out'){row.append(label,p);label.onclick=e=>{e.stopPropagation();select(n,spec.port)}}else row.append(p,label);
  (direction==='out'?n.outs:n.ins).set(spec.port,p);n.portsEl.append(row);return row;
}
function newNode(type,props={}){
  const pos=props.x!=null?{x:props.x,y:props.y}:freePosition(type==='source'?250:220,type==='slam'?190:170,type);
  const n={id:props.id||crypto.randomUUID(),type,x:pos.x,y:pos.y,ins:new Map(),outs:new Map(),captureId:props.captureId||null,backing:props.backing||{},settings:props.settings||{},view:null};
  nodes.set(n.id,n);if(props.x==null)lastAdded=n;return n;
}
function addSourceNode(record,saved=null){
  const existing=[...nodes.values()].find(n=>n.type==='source'&&n.captureId===record.item.id);if(existing&&!saved){select(existing);return existing}
  const channels=[...record.source.channels].map(([id,c])=>({topic:c.topic,schema:record.source.schemas?.get(c.schemaId)?.name||'',count:record.source.chanTimeline.get(id)?.length||0}));
  const classified=classifySourceTopics(channels),ports=sourcePortsFor(classified);
  const n=newNode('source',saved||{captureId:record.item.id});n.captureId=record.item.id;n.record=record;n.classified=classified;
  n.settings={topics:{...Object.fromEntries(ports.map(p=>[p.port,classified[p.port]])),...(n.settings.topics||{})},view:n.settings.view||ports[0]?.port||null};
  makeCard(n,record.item.name,'SOURCE');n.el.classList.add('sk-source');
  n.portsEl.append(el('small','sk-meta',`${providerLabel(record.item.provider)} · ${record.item.kind?.toUpperCase()} · ${record.source.channels.size} topics`));
  for(const p of ports)portRow(n,'out',p);
  if(!ports.length)n.statusEl.textContent='No colour, depth, thermal or pose topic in this recording';
  paintSource(n);redraw();void detectSourceRotation(record);if(!saved){select(n);save();revealNode(n)}return n;
}
function paintSource(n){for(const [port,p] of n.outs){p.title=`${port} · ${n.settings.topics[port]} · click then an input`;p.parentElement.querySelector('.sk-port-label').textContent=port}n.statusEl.textContent=n.statusEl.textContent||''}
function addNode(type,at=null){
  if(type==='source')return;const spec=NODE_TYPES[type];
  const defaults={nn:{display:'outline',opacity:.6,view:'raw',exportMode:'all'},'depth-anything':{enabled:true,size:'mini'},'depth-enhance':{enabled:true,aggression:0,coverage:'dense',stride:3,range:'all',windowSec:10},slam:{pose:'recorded',colour:'rgb'},custom:{typeId:''}}[type];
  const n=newNode(type,at?{...at,settings:{...defaults,...(at.settings||{})}}:{settings:{...defaults}});
  makeCard(n,spec.title,spec.title.toUpperCase());
  for(const p of spec.inputs)portRow(n,'in',p);for(const p of spec.outputs)portRow(n,'out',p);
  paintNode(n);redraw();if(!at){select(n);save();revealNode(n)}return n;
}
function removeNode(n){
  try{
    if(n.backing.modelNodeId)api.nn.remove(n.backing.modelNodeId);
    if(n.backing.annotationId)document.querySelector(`[data-annotation-node-id="${n.backing.annotationId}"] .head button`)?.click();
    if(n.backing.customNodeId)api.custom.remove(n.backing.customNodeId);
  }catch(e){toast(e.message);return}
  const fed=selected&&selected!==n&&feedsInto(edges,selected.id,n.id);
  const downstream=edges.filter(e=>e.from.node===n.id).map(e=>nodes.get(e.to.node)).filter(Boolean);
  for(const e of edges.filter(e=>e.from.node===n.id||e.to.node===n.id))removeEdge(e,{unbind:false});
  for(const x of downstream)paintNode(x);
  if(lastAdded===n)lastAdded=null;
  if(selected===n){selected=null;renderDetails();hideOverlay();document.body.dataset.sketchView='pre'}
  cardObserver.unobserve(n.el);n.el.remove();nodes.delete(n.id);redraw();save();
  if(fed)afterWiring(selected.id,{wasUpstream:true});
}

// ---------------- wiring ----------------
function edgeOf(fromNode,fromPort,toNode,toPort){return edges.find(e=>e.from.node===fromNode&&e.from.port===fromPort&&e.to.node===toNode&&e.to.port===toPort)}
async function connect(from,to){
  const a=nodes.get(from.node),b=nodes.get(to.node);if(!a||!b)throw Error('Node unavailable');if(a===b)throw Error('A node cannot feed itself');
  const problem=connectionProblem(from.dtype,b.type,to.port);if(problem)throw Error(problem);
  if(edgeOf(a.id,from.port,b.id,to.port))return;
  // One feed per input: replace the previous edge on this input.
  for(const e of edges.filter(e=>e.to.node===b.id&&e.to.port===to.port))removeEdge(e,{unbind:false});
  const e=addEdge(a,from.port,b,to.port);
  if(!restoring)try{await bind(a,from.port,b,to.port)}catch(err){removeEdge(e,{unbind:false});throw err}
  paintNode(b);save();afterWiring(b.id);
}
/** An edge into `changedId` was added / removed: when that node is the selected one or feeds it, the
 *  details and the main view (SLAM map, Depth Enhance input, NN input…) depend on it — refresh both. */
function afterWiring(changedId,{wasUpstream=false}={}){
  if(!active||!selected||restoring)return;
  if(!wasUpstream&&!feedsInto(edges,selected.id,changedId))return;
  if(!detailsBusy())renderDetails();showView(selected);
}
function addEdge(a,fromPort,b,toPort){
  const path=document.createElementNS('http://www.w3.org/2000/svg','path');path.classList.add('sk-edge');path.dataset.dtype=outputSpec(a.type,fromPort)?.dtype||'';edgesSvg.append(path);
  const remove=btn('×','Disconnect','sk-edge-remove');plane.append(remove);
  const e={from:{node:a.id,port:fromPort},to:{node:b.id,port:toPort},fromEl:a.outs.get(fromPort),toEl:b.ins.get(toPort),path,remove};
  remove.onclick=ev=>{ev.stopPropagation();removeEdge(e)};edges.push(e);redraw();return e;
}
function removeEdge(e,{unbind=true}={}){edges=edges.filter(x=>x!==e);e.path.remove();e.remove.remove();const b=nodes.get(e.to.node);if(unbind&&b){b.unbound=e.to.port;paintNode(b);afterWiring(b.id)}redraw();save()}
const inputEdge=(n,port)=>edges.find(e=>e.to.node===n.id&&e.to.port===port);
function upstream(n,port){const e=inputEdge(n,port);return e?{node:nodes.get(e.from.node),port:e.from.port}:null}
/** The recording + topic an input is fed from (following a Source port). */
function sourceTopic(n,port){const u=upstream(n,port);if(!u||u.node?.type!=='source')return null;return {record:liveRecord(u.node),topic:u.node.settings.topics[u.port],captureId:u.node.captureId,port:u.port}}
async function bind(a,fromPort,b,toPort){
  const src=a.type==='source'?{record:liveRecord(a),topic:a.settings.topics[fromPort]}:null;
  if(b.type==='nn'&&toPort==='image'){
    if(!src)throw Error('Wire a source colour or thermal port into the NN');
    if(b.backing.modelNodeId&&api.nn.config(b.backing.modelNodeId))api.nn.attachInput(b.backing.modelNodeId,src.record,src.topic);
    else{const m=api.nn.add(src.record,src.topic,{output:'json'});if(!m)throw Error('Model node could not be created');b.backing.modelNodeId=m.config.nodeId}
    b.captureId=src.record.item.id;
    if(!b.backing.annotationId||!api.annotations.get(b.backing.annotationId)){const an=api.annotations.add(src.record,b.backing.modelNodeId);b.backing.annotationId=an?.id||null}
    if(b.backing.annotationId)api.annotations.update(b.backing.annotationId,{mode:b.settings.exportMode||'all'});
  }
  if(b.type==='depth-anything'){
    const modelId=daModelId(b);
    if(!src)throw Error('Depth Anything takes a source colour and depth topic');
    const id=b.backing.modelNodeId&&api.nn.config(b.backing.modelNodeId)?b.backing.modelNodeId:null;
    if(toPort==='color'){if(id)api.nn.attachInput(id,src.record,src.topic);else{const m=api.nn.add(src.record,src.topic,{adapter:'depth-anything',modelId,output:'depth'});b.backing.modelNodeId=m.config.nodeId}}
    else{ // sensor depth → the DA node's depth reference port (same camera colour picked automatically)
      if(id){const cfg=api.nn.config(id);if(!cfg.depthEnhancement)api.nn.update(id,{depthEnhancement:true,depthSourceTopic:src.topic,depthReferenceConnected:false});api.nn.attachDepthReference(id,src.record,src.topic)}
      else{const m=api.addDepthEnhancement(src.record,src.topic);if(!m)throw Error('Depth Anything node could not be created');b.backing.modelNodeId=m.config.nodeId;if(modelId!=='da3-small')api.nn.update(m.config.nodeId,{modelId})}
    }
    b.captureId=src.record.item.id;
  }
  if(b.type==='custom'&&toPort==='image'){
    if(!src)throw Error('Wire a source topic into the custom node');
    if(b.backing.customNodeId&&api.custom.describe(b.backing.customNodeId))api.custom.attachInput(b.backing.customNodeId,src.record,src.topic);
    else if(b.settings.typeId){const m=api.custom.add(src.record,src.topic,b.settings.typeId);b.backing.customNodeId=m?.config?.nodeId||null}
    b.captureId=src.record.item.id;
  }
  if(b.type==='depth-enhance'&&toPort==='da'&&a.type!=='depth-anything')throw Error('DA depth comes from a Depth Anything node');
  if(b.type==='depth-enhance'||b.type==='slam'){b.captureId=b.captureId||src?.record.item.id||a.captureId}
  b.unbound=null;
}

// ============================== palette ==============================
const palette=q('#sketch-palette');
for(const type of PALETTE){const spec=NODE_TYPES[type],b=btn('',`${spec.title} · ${spec.hint} · click or drag onto the canvas`,'sk-pal');b.dataset.type=type;b.draggable=true;
  b.append(el('i','sk-pal-icon',{nn:'NN','depth-anything':'DA','depth-enhance':'DE',slam:'SL',custom:'C'}[type]),el('span','',spec.palette));
  b.onclick=()=>addNode(type);b.ondragstart=e=>{e.dataTransfer.setData('application/x-sketch-node',type);e.dataTransfer.effectAllowed='copy'};palette.append(b)}
scroll.addEventListener('dragover',e=>{if(e.dataTransfer.types.includes('application/x-sketch-node')){e.preventDefault();scroll.classList.add('drop-ready')}});
scroll.addEventListener('dragleave',()=>scroll.classList.remove('drop-ready'));
scroll.addEventListener('drop',e=>{const type=e.dataTransfer.getData('application/x-sketch-node');scroll.classList.remove('drop-ready');if(!type)return;e.preventDefault();const r=plane.getBoundingClientRect();
  const n=addNode(type,{x:Math.max(0,(e.clientX-r.left)/zoom-100),y:Math.max(0,(e.clientY-r.top)/zoom-20)});select(n);save()});

// ============================== node status ==============================
function daModelId(n){return daSize(n.settings?.size).modelId}
const daInfo=n=>daSize(n.settings?.size);
// ---- research-only weights (Depth Pro 2): one explicit acknowledgement per workspace, kept server-side ----
let researchAck=null;
async function researchAcknowledged(){if(researchAck)return true;try{const r=await getJson('/api/depth/research-ack');researchAck=r.acknowledgement||null}catch{researchAck=null}return !!researchAck}
function researchAckDialog(name){return new Promise(resolve=>{
  const d=el('dialog','sk-research-dialog');d.setAttribute('aria-labelledby','sk-research-title');
  const h=el('h3','','Research use only');h.id='sk-research-title';
  const ok=btn('I acknowledge · research use only','Remembered for this workspace','btn primary'),no=btn('Cancel');
  const row=el('div','sk-row');row.append(no,ok);
  d.append(h,el('p','sk-research',RESEARCH_ONLY_NOTICE),
    el('p','',`${name} weights are released by Apple under the Apple Machine Learning Research Model license: for non-commercial scientific research and academic development only. They may not be used for product development or in a commercial product or service.`),
    el('p','sk-muted','Everything this model produces (depth topics, Depth Enhance outputs, datasets and splat runs built from them) is tagged license: apple-amlr-research-only. This acknowledgement is stored with this workspace.'),row);
  const done=v=>{d.close();d.remove();resolve(v)};ok.onclick=()=>done(true);no.onclick=()=>done(false);d.addEventListener('cancel',e=>{e.preventDefault();done(false)});
  document.body.append(d);d.showModal();no.focus()})}
/** True when the model may run: Apache-2.0 models always; research-only only after the explicit acknowledgement. */
async function ensureResearchAck(modelId,name){
  const z=DA_SIZES.find(x=>x.modelId===modelId);if(!z?.researchOnly)return true;
  if(await researchAcknowledged())return true;
  if(!await researchAckDialog(name||z.label))return false;
  const r=await getJson('/api/depth/research-ack',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({license:'apple-amlr-research-only',notice:RESEARCH_ONLY_NOTICE})});
  researchAck=r.acknowledgement||null;return !!researchAck}
function nnInfo(n){const id=n.backing.modelNodeId;return id?{cfg:api.nn.config(id),info:api.nn.describe(id),status:api.nn.status(id)}:null}
function deState(n){return n.backing.job||null}
function paintNode(n){
  if(!n.el)return;const set=(text,tone='')=>{n.statusEl.textContent=text;n.statusEl.dataset.tone=tone};
  const busy=s=>n.el.classList.toggle('busy',!!s),done=s=>n.el.classList.toggle('complete',!!s),err=s=>n.el.classList.toggle('error',!!s);
  busy(false);done(false);err(false);
  if(n.type==='nn'||n.type==='depth-anything'){
    const x=nnInfo(n);if(!x?.cfg){set(n.type==='nn'?'Wire a colour / thermal topic into image':`Wire colour (and sensor depth) into this node · ${daInfo(n).label}${daInfo(n).researchOnly?' · Research use only':''}`,'warn');return}
    const st=x.status;busy(st?.busy);done(st?.done);err(st?.state==='failed');
    if(n.type==='depth-anything'&&n.settings.enabled===false){set('Off · downstream nodes use sensor depth');return}
    let text=st?.status||'';
    if(n.type==='depth-anything'){const z=daInfo(n);text=`${z.label} · ${z.metric?'metric':'relative'}${text?' · '+text:''}${z.researchOnly?' · Research use only':''}`}
    if(n.type==='nn'&&n.backing.annotationId){const a=api.annotations.get(n.backing.annotationId);if(a?.summary)text=`${a.summary.total} detections in ${a.summary.framesWithDetections}/${a.summary.frames.length} frames · ${x.info?.name||''}`}
    set(text,st?.state==='failed'?'error':'');return;
  }
  if(n.type==='depth-enhance'){
    const job=deState(n),miss=['sensor','da'].filter(p=>!inputEdge(n,p));
    if(n.settings.enabled===false){set('Off · SLAM uses the sensor depth wired here');return}
    if(job?.state==='processing'){busy(true);set(job.stage||'Running…');return}
    if(job?.state==='failed'){err(true);set('Failed · '+job.error,'error');return}
    if(n.backing.groundedCaptureId&&job?.state==='done'){done(deReady(n));set(`Metric depth · ${job.frames||''} frames${job.coverage?.mode==='dense'?` · every ${job.coverage.stride}`:' · quick check'} · aggression ${job.aggression??n.settings.aggression}${deReady(n)?'':' · settings changed'}`);return}
    set(miss.length?`Wire ${miss.map(p=>p==='da'?'Depth Anything':'sensor depth').join(' + ')}`:`Ready · ${n.settings.coverage==='quick'?'quick check':`every ${n.settings.stride||3} frames`} · aggression ${clampAggression(n.settings.aggression).toFixed(2)}`,miss.length?'warn':'');return;
  }
  if(n.type==='slam'){const has=['color','depth','thermal','pose'].filter(p=>inputEdge(n,p));set(has.length?`Feeds: ${has.join(' · ')} · ${({colmap:'COLMAP',icp:'Refined (ICP)',optimized:'Optimised',rgbd:'RGB-D odometry',ros2odom:'ROS 2 odometry'})[n.settings.pose]||'recorded'} poses`:'Wire depth (+ colour, pose)',has.includes('depth')?'':'warn');return}
  if(n.type==='custom'){const d=n.backing.customNodeId?api.custom.describe(n.backing.customNodeId):null;busy(d?.busy);done(d?.done);err(d?.state==='failed');set(d?`${d.name} · ${d.state}${d.error?' · '+d.error:''}`:n.settings.typeId?'Wire an image topic':'Choose a custom node type in Details','warn');return}
}
function refreshAll(){for(const n of nodes.values())paintNode(n);redraw()}
document.addEventListener('workspace-change',()=>{if(!active)return;if(!restoredOnce&&!nodes.size)restoreGraph();refreshAll();if(selected&&!detailsBusy())renderDetails()});
document.addEventListener('model-node-job',e=>{if(!active)return;const n=[...nodes.values()].find(n=>n.backing.modelNodeId===e.detail?.nodeId);if(n){paintNode(n);redraw();if(n===selected){updateLiveDetails();if(e.detail.job?.state==='done')showView(n)}}});
document.addEventListener('annotation-node-change',e=>{if(!active)return;const n=[...nodes.values()].find(n=>n.backing.annotationId===e.detail);if(n){paintNode(n);redraw();if(n===selected){updateLiveDetails();
  // The run finished before its counts were ready (main view fell back to POST): switch to the overlay view once.
  if(document.body.dataset.sketchView==='post'&&api.annotations.get(n.backing.annotationId)?.summary)showView(n);else void drawOverlay()}}});

// ============================== selection → main playback ==============================
function select(n,port=null){
  if(n!==selected)restorePanes();   // an expanded 3D overlay belongs to the node it was opened on
  selected=n;for(const x of nodes.values())x.el.classList.toggle('selected',x===n);
  if(port)n.view=port;renderDetails();showView(n);
}
function setView(kind,label){const changed=document.body.dataset.sketchView!==kind;document.body.dataset.sketchView=kind;viewLabel.textContent='MAIN VIEW · '+label;viewLabel.title=label;if(kind!=='slam')returnSlamPane();if(kind!=='pre'||selected?.type!=='nn')hideOverlay();if(changed)requestAnimationFrame(()=>window.dispatchEvent(new Event('resize')))}
// The main view follows the selected node. Anything else that refocuses the transport (a workspace
// finishing its restore, an import, the Flow recording picker) is followed by re-applying that view.
let ownFocus=0,reassert=null;
function own(fn){ownFocus++;try{return fn()}finally{ownFocus--}}
function focus(record,topic){return own(()=>api.focusTopic(record,topic))}
document.addEventListener('studio-view',e=>{if(!active||ownFocus||e.detail!=='flow'||!selected||document.body.dataset.sketchView==='slam')return;clearTimeout(reassert);reassert=setTimeout(()=>{if(active&&selected)showView(selected)},120)});
function showView(n){
  if(!active||!n)return;
  if(n.type==='source'){
    const port=n.view||n.settings.view;n.settings.view=port;const topic=n.settings.topics[port];liveRecord(n);
    if(port==='pose'){focus(n.record,n.settings.topics.color||n.settings.topics.depth||topic);setView('map',`${n.record.item.name} · pose track`)}
    else{focus(n.record,topic);setView('pre',`${n.record.item.name} · ${port} · ${topic}`)}
    return;
  }
  if(n.type==='nn'){
    const x=nnInfo(n);if(!x?.cfg){setView('pre','NN · wire an image input');return}
    const view=n.view||n.settings.view||'raw';n.settings.view=view;
    const ann=n.backing.annotationId&&api.annotations.get(n.backing.annotationId);
    if(ann?.summary){focus(recordOf(x.cfg.captureId),x.cfg.topic);setView('pre',`NN · ${x.info?.name||''} · ${view.toUpperCase()}${view==='raw'?` · ${n.settings.display} ${Math.round(n.settings.opacity*100)}%`:''}`);void drawOverlay();return}
    if(x.status?.done){own(()=>api.nn.view(n.backing.modelNodeId));setView('post',`NN · ${x.info?.name||''} · model output`);return}
    focus(recordOf(x.cfg.captureId),x.cfg.topic);setView('pre',`NN input · ${x.cfg.topic} · run the NN to see its output`);void drawOverlay();return;
  }
  if(n.type==='depth-anything'){
    const x=nnInfo(n);if(!x?.cfg){setView('pre','Depth Anything · wire colour + depth');return}
    if(x.status?.done&&n.settings.enabled!==false){const z=daInfo(n);own(()=>api.nn.view(n.backing.modelNodeId));setView('post',`Depth Anything · ${z.label} · ${z.metric?'metric depth (m)':'relative depth'} · shared depth colormap${z.researchOnly?' · '+RESEARCH_ONLY_NOTICE:''}`);return}
    focus(recordOf(x.cfg.captureId),x.cfg.depthSourceTopic||x.cfg.topic);setView('pre',`Depth Anything input · ${x.cfg.depthSourceTopic||x.cfg.topic}${n.settings.enabled===false?' · node off':' · run it to see relative depth'}`);return;
  }
  if(n.type==='depth-enhance'){
    const gid=n.backing.groundedCaptureId,grounded=gid&&api.record(gid),sensor=sourceTopic(n,'sensor');
    // Keep the capture time when flipping between the sensor input and the enhanced output.
    const at=getViewedFrame()?.timestampNs,keep=()=>{if(at!=null)seekPlayhead(Number(BigInt(at)/1000n)/1e6)};
    // A reopened workspace may not have imported the enhanced MCAP yet: import it (catalog item) and come back.
    if(gid&&!grounded&&n.backing.job?.output&&!n.importing){n.importing=true;api.openCapture(n.backing.job.output).then(()=>{n.importing=false;if(selected===n)showView(n)}).catch(e=>{n.importing=false;toast(e.message)})}
    if(grounded&&n.settings.enabled!==false&&n.view!=='sensor'){focus(grounded,GROUNDED);keep();setView('pre',`Depth Enhance · METRIC depth (m, Z16 mm) · aggression ${grounded.item.aggression??n.backing.job?.aggression??''} · ${n.backing.job?.frames||''} enhanced frames · metre legend · shared depth colormap`);return}
    if(sensor){focus(sensor.record,sensor.topic);keep();setView('pre',`Depth Enhance · sensor depth input · ${sensor.topic} · shared depth colormap`);return}
    setView('pre','Depth Enhance · wire sensor depth, Depth Anything and colour');return;
  }
  if(n.type==='slam'){openSlam(n,{quiet:true});return}
  if(n.type==='custom'){const d=n.backing.customNodeId&&api.custom.describe(n.backing.customNodeId);if(d?.done){own(()=>api.custom.view(n.backing.customNodeId));setView('post',`Custom · ${d.name}`)}else{const s=sourceTopic(n,'image');if(s)focus(s.record,s.topic);setView('pre','Custom node · input')}return}
}
const recordOf=id=>api.record(id);
// Workspace open/recover replaces record objects; always resolve the live one by capture id.
function liveRecord(n){const r=n.captureId&&api.record(n.captureId);if(r)n.record=r;return n.record}

// ---------------- NN overlay on the PRE frame (outline / fill / invisible + per-frame counts) ----------------
const preSurface=$('#pre-canvas').parentElement,overlay=el('canvas','sk-overlay');overlay.hidden=true;overlay.setAttribute('aria-hidden','true');preSurface.append(overlay);
const counts=el('div','sk-counts');counts.hidden=true;counts.setAttribute('role','status');counts.setAttribute('aria-label','Annotation counts for this frame');preSurface.append(counts);
const maskCache=new Map();let overlayToken=0;
function hideOverlay(){overlay.hidden=true;counts.hidden=true;preSurface.classList.remove('sk-labels')}
async function maskFor(url){
  if(maskCache.has(url))return maskCache.get(url);
  const task=(async()=>{const r=await fetch(url);if(!r.ok)throw Error(`mask HTTP ${r.status}`);const bmp=await createImageBitmap(await r.blob(),{colorSpaceConversion:'none',premultiplyAlpha:'none'});
    const width=bmp.width,height=bmp.height,c=new OffscreenCanvas(width,height),ctx=c.getContext('2d',{willReadFrequently:true});ctx.drawImage(bmp,0,0);const rgba=ctx.getImageData(0,0,width,height).data;bmp.close();
    const mask=new Uint8Array(width*height);for(let i=0;i<mask.length;i++)mask[i]=rgba[i*4];return {mask,width,height}})();
  maskCache.set(url,task);task.catch(()=>maskCache.delete(url));while(maskCache.size>48)maskCache.delete(maskCache.keys().next().value);return task;
}
async function drawOverlay(){
  const own=++overlayToken,n=selected;
  if(!active||!n||n.type!=='nn'||document.body.dataset.sketchView!=='pre'){hideOverlay();return}
  const ann=n.backing.annotationId&&api.annotations.get(n.backing.annotationId),summary=ann?.summary,viewed=getViewedFrame();
  if(!summary||!viewed||viewed.topic!==summary.source.topic||viewed.captureId!==summary.source.captureId){hideOverlay();return}
  const i=summaryFrameFor(summary.frames,viewed),frame=summary.frames[i];counts.hidden=false;
  const rows=frameCountRows(frame,summary.selected);
  counts.replaceChildren(el('b','',frame?`FRAME ${frame.sourceOrdinal+1} · ${frame.total} detection${frame.total===1?'':'s'}`:`FRAME ${viewed.frameIndex+1} · not processed`),
    ...(frame?rows.map(r=>{const s=el('span');const dot=el('i');dot.style.background=r.color;s.append(dot,`${r.name} ${r.count}`);return s}):[el('small','',`${summary.frames.length} processed frames · scrub to one or run the topic`)]));
  if(n.settings.display==='invisible'&&n.settings.view!=='labels'||!frame||n.settings.view==='json'&&n.settings.display==='invisible'){overlay.hidden=true;preSurface.classList.remove('sk-labels');return}
  try{
    const {mask,width,height}=await maskFor(ann.frameUrl(frame.index,'mask'));if(own!==overlayToken)return;
    const labels=n.settings.view==='labels',colors=summary.selected.map(c=>hexToRgb(c.color));
    const px=maskOverlayPixels(mask,width,height,colors,{mode:labels?'fill':n.settings.display,opacity:labels?1:n.settings.opacity,thickness:Math.max(1,Math.round(width/480))});
    overlay.width=width;overlay.height=height;const ctx=overlay.getContext('2d');ctx.clearRect(0,0,width,height);if(px)ctx.putImageData(new ImageData(px,width,height),0,0);
    overlay.hidden=$('#pre-canvas').hidden;preSurface.classList.toggle('sk-labels',labels);
  }catch(e){if(own===overlayToken){overlay.hidden=true;counts.append(el('small','',`Overlay unavailable · ${e.message}`))}}
}
document.addEventListener('studio-playhead',()=>{if(!active)return;if(selected?.type==='nn'){void drawOverlay();updateLiveDetails()}});
new MutationObserver(()=>{if(active&&!overlay.hidden&&$('#pre-canvas').hidden)overlay.hidden=true}).observe($('#pre-canvas'),{attributes:true,attributeFilter:['hidden']});

// ---------------- SLAM main view: the Advanced SLAM viewer's 3D pane, moved in while selected ----------------
const slamHost=q('#sketch-slam-host'),slamLabel=q('[data-slam-label]');let slamPaneHome=null,accumHome=null;
function borrow(node,host,homeRef){if(!node)return null;const home=homeRef||{parent:node.parentElement,next:node.nextSibling};host.append(node);return home}
// viewer-rail.js publishes its 3D pane and accumulation bar (they may not be mounted in the rail yet).
const railParts=()=>window.studioViewerRail||{bagPane:$('#bag-viewer-pane'),accumulation:$('#slam-accumulation')};
function giveBack(node,home){if(!node||!home)return;if(home.parent)home.parent.insertBefore(node,home.next&&home.next.parentElement===home.parent?home.next:null);else node.remove()}
function returnSlamPane(){if(slamPaneHome){restorePanes();giveBack(railParts().bagPane,slamPaneHome)}slamPaneHome=null;slamHost.hidden=true}
function returnAccum(){if(accumHome)giveBack(railParts().accumulation,accumHome);accumHome=null}
// ---- Depth Enhance coverage + "output for the current settings" ----
function deCoverage(n){
  if(n.settings.coverage==='quick')return {mode:'sampled',maxFrames:8};
  const c={mode:'dense',stride:Number(n.settings.stride)||3};
  if(n.settings.range==='window'){const src=sourceTopic(n,'color')||sourceTopic(n,'sensor'),rel=playheadRelSec(src),half=Number(n.settings.windowSec)||10;
    if(rel!=null){c.startSec=Math.max(0,Math.round((rel-half)*100)/100);c.endSec=Math.round((rel+half)*100)/100}}
  return c;
}
// Seconds of the playhead relative to the colour topic's FIRST frame (the server's coverage origin).
function playheadRelSec(src){
  const v=getViewedFrame();if(!src?.record?.source||!v?.timestampNs)return null;
  const id=[...src.record.source.channels].find(([,c])=>c.topic===src.topic)?.[0],first=src.record.source.chanTimeline.get(id)?.[0]?.t;
  return first==null?null:Number(BigInt(v.timestampNs)-BigInt(first))/1e9;
}
function deSettingsKey(n){
  const sensor=sourceTopic(n,'sensor'),color=sourceTopic(n,'color'),da=upstream(n,'da')?.node,c=deCoverage(n);
  return JSON.stringify([sensor?.captureId,sensor?.topic,color?.topic||null,da?daModelId(da):null,clampAggression(n.settings.aggression),c.mode,c.stride||c.maxFrames,n.settings.range||'all',n.settings.range==='window'?Number(n.settings.windowSec)||10:null]);
}
const deReady=n=>!!(n.backing.groundedCaptureId&&n.backing.job?.state==='done'&&n.backing.outputKey===deSettingsKey(n));
// Server depth / pose jobs are exclusive (409 while another runs): queue the Studio's own runs.
let jobQueue=Promise.resolve();
const queued=fn=>{const run=jobQueue.then(fn,fn);jobQueue=run.catch(()=>{});return run};
async function runEnhance(n){
  if(n.running)return n.running;
  const sensor=sourceTopic(n,'sensor'),color=sourceTopic(n,'color'),da=upstream(n,'da');
  if(!sensor)throw Error('Wire a source DEPTH port into “sensor depth”');if(!da)throw Error('Wire a Depth Anything node into “DA depth”');
  const key=deSettingsKey(n),coverage=deCoverage(n),aggression=clampAggression(n.settings.aggression);
  const model=daModelId(da.node);if(!await ensureResearchAck(model,daInfo(da.node).label))throw Error('Research-only use was not acknowledged; choose another Depth Anything model');
  n.backing.job={state:'processing',stage:'Queued',aggression,coverage};paintNode(n);redraw();updateLiveDetails();
  n.running=queued(async()=>{
    try{const g=await api.groundDepth({captureId:sensor.captureId,topic:color?.topic,depthTopic:sensor.topic,model,coverage,aggression,
        onJob:job=>{n.backing.job={...n.backing.job,id:job.id,stage:'Submitted'}},onStage:stage=>{n.backing.job={...n.backing.job,stage};paintNode(n);redraw();updateLiveDetails();document.dispatchEvent(new CustomEvent('studio-enhance-progress',{detail:n.id}))}});
      if(!g)return null;
      n.backing.groundedCaptureId=g.grounded.id;n.backing.outputKey=key;
      n.backing.job={state:'done',id:g.job.id,frames:g.frames,aggression:g.job.aggression??aggression,coverage,output:g.grounded,model,
        license:g.grounded.license??null,researchOnly:!!g.grounded.researchOnly,metricCorrection:g.grounded.metricCorrection??null};
      n.view=null;save();toast(`Depth Enhance ready · ${g.frames} metric frames`);return g;
    }catch(e){n.backing.job={...n.backing.job,state:'failed',error:e.message};throw e}
    finally{n.running=null;paintNode(n);redraw();save();updateLiveDetails();document.dispatchEvent(new CustomEvent('studio-enhance-done',{detail:n.id}))}
  });
  return n.running;
}

// ---- SLAM inputs: depth (enhanced metric when ready, else sensor while it runs), colour, pose ----
function depthFeedFor(n){
  const u=upstream(n,'depth');if(!u?.node){const b=sourceNodeOf(n),r=b&&liveRecord(b);if(r?.source&&!recordingHasDepth([...r.source.channels.values()].map(c=>({topic:c.topic,schema:r.source.schemas?.get(c.schemaId)?.name||''}))))throw Error(noDepthReason(r.item.name));throw Error('Wire a depth feed into SLAM (sensor depth, Depth Anything or Depth Enhance)')}const s=u.node;
  if(s.type==='source')return {feed:{type:'topic',captureId:s.captureId,topic:s.settings.topics[u.port]},label:'sensor depth (metric)'};
  if(s.type==='depth-anything'){if(!s.backing.modelNodeId)throw Error('The Depth Anything node has no input yet');if(s.settings.enabled===false){const ref=api.nn.config(s.backing.modelNodeId);return {feed:ref?.depthSourceTopic?{type:'topic',captureId:ref.captureId,topic:ref.depthSourceTopic}:null,label:'sensor depth (Depth Anything off)'}}return {feed:{type:'model',modelNodeId:s.backing.modelNodeId,nnEnabled:true},label:'Depth Anything (relative, not metric)'}}
  if(s.type==='depth-enhance'){
    const sen=sourceTopic(s,'sensor');
    if(s.settings.enabled===false){if(!sen)throw Error('Depth Enhance is off and has no sensor depth wired');return {feed:{type:'topic',captureId:sen.captureId,topic:sen.topic},label:'sensor depth (Depth Enhance off)'}}
    if(deReady(s)&&api.record(s.backing.groundedCaptureId))return {feed:{type:'topic',captureId:s.backing.groundedCaptureId,topic:GROUNDED,grounded:true},label:`metric enhanced depth (${s.backing.job.frames} frames, every ${s.backing.job.coverage?.stride||'—'})`,de:s};
    if(!sen)throw Error('Wire sensor depth into Depth Enhance');
    return {feed:{type:'topic',captureId:sen.captureId,topic:sen.topic},label:'sensor depth while Depth Enhance runs',de:s,pending:true};
  }
  throw Error('Unsupported depth feed');
}
function sourceNodeOf(n){for(const p of ['depth','color','pose','thermal']){let u=upstream(n,p);while(u?.node&&u.node.type!=='source'){const next=['sensor','color','depth','image'].map(q=>upstream(u.node,q)).find(Boolean);u=next}if(u?.node?.type==='source')return u.node}return null}
const poseHealthCache=new Map();
async function poseHealthFor(record,topic){const key=record.item.id+'|'+topic;if(!poseHealthCache.has(key))poseHealthCache.set(key,poseTrackHealth(record.source,topic).then(r=>r.health));return poseHealthCache.get(key)}
function imuStatus(record){
  const ch=[...record.source.channels].find(([,c])=>/imu/i.test(c.topic)||/Imu$/.test(record.source.schemas?.get(c.schemaId)?.name||''));
  if(!ch)return {available:false,note:'no IMU topic'};
  const count=record.source.chanTimeline.get(ch[0])?.length||0;
  return count?{available:false,topic:ch[1].topic,note:`${ch[1].topic} has ${count} samples, but IMU-only odometry is not implemented here (VIO comes from the device track)`}:{available:false,topic:ch[1].topic,note:`${ch[1].topic} has no messages`};
}
/** Pose feed for SLAM: the wired (or the source's own) recorded pose topic when it is usable, else an
 *  automatic fallback — IMU VIO (not available here, said so) → COLMAP recovery (queued, then reopen). */
async function resolvePose(n,base){
  if(n.settings.pose==='rgbd')return resolveRgbdPose(n,rgbdCtx);
  if(n.settings.pose==='ros2odom'){const p=resolveRos2Pose(n,ros2Ctx);if(p.convert)convertRos2Pose(n,ros2Ctx).then(()=>{if(active&&selected===n)openSlam(n,{quiet:true})}).catch(()=>{});return p}
  const drift=await driftPoseFeed(n,api);if(drift)return drift;   // Refined (ICP) / Optimised (loop closure) tracks
  if(n.settings.pose==='colmap'){
    if(n.backing.colmap&&api.record(n.backing.colmap.captureId))return {feed:{type:'topic',captureId:n.backing.colmap.captureId,topic:n.backing.colmap.topic},mode:'colmap',label:'COLMAP (unscaled)'};
    return {feed:null,mode:'none',label:'COLMAP poses not recovered yet',recover:true};
  }
  const up=upstream(n,'pose');let topic=up?.node?.type==='source'?up.node.settings.topics[up.port]:null,record=up?.node?.type==='source'?liveRecord(up.node):null,auto=false;
  if(!topic&&base?.settings.topics.pose){topic=base.settings.topics.pose;record=liveRecord(base);auto=true}   // pose shown by default: pick the source's own pose topic
  // A ROS 2 nav_msgs/Odometry topic is ROS body axes (FLU), not Studio's ARKit axes: route it through the
  // ROS 2 odometry conversion instead of reading it raw as a recorded track.
  if(topic&&record&&/^nav_msgs\/(msg\/)?Odometry$/.test(record.source.schemas?.get([...record.source.channels.values()].find(c=>c.topic===topic)?.schemaId)?.name||'')){
    if(n.settings.ros2Topic!==topic){n.settings.ros2Topic=topic;n.ros2Failed=null}
    const p=resolveRos2Pose(n,ros2Ctx);if(p.convert)convertRos2Pose(n,ros2Ctx).then(()=>{if(active&&selected===n)openSlam(n,{quiet:true})}).catch(()=>{});return {...p,label:p.label+(auto?' (auto)':'')};
  }
  if(topic&&record){
    const h=await poseHealthFor(record,topic);
    if(h.valid)return {feed:{type:'topic',captureId:record.item.id,topic},mode:'vio',label:`${topic}${auto?' (auto)':''} · ${h.kept}/${h.total} valid`,health:h};
    const imu=imuStatus(record),colmap=n.backing.colmap&&api.record(n.backing.colmap.captureId);
    const why=`${topic}: ${h.reason}`;
    if(colmap)return {feed:{type:'topic',captureId:n.backing.colmap.captureId,topic:n.backing.colmap.topic},mode:'colmap',label:`COLMAP fallback (unscaled) — ${why}; IMU: ${imu.note}`,health:h,fallback:true};
    return {feed:null,mode:'none',label:`no usable poses — ${why}; IMU: ${imu.note}; recovering COLMAP poses…`,health:h,recover:true};
  }
  const colmap=n.backing.colmap&&api.record(n.backing.colmap.captureId);
  if(colmap)return {feed:{type:'topic',captureId:n.backing.colmap.captureId,topic:n.backing.colmap.topic},mode:'colmap',label:'COLMAP (no recorded pose topic)',fallback:true};
  return {feed:null,mode:'none',label:'no pose topic in this recording',recover:false};
}
async function recoverColmap(n){
  if(n.recovering)return n.recovering;
  const col=sourceTopic(n,'color')||(()=>{const b=sourceNodeOf(n);return b?.settings.topics.color?{record:liveRecord(b),topic:b.settings.topics.color}:null})();
  if(!col)throw Error('COLMAP recovery needs a colour topic');
  n.recovering=queued(async()=>{try{n.recoverStage='COLMAP pose recovery · queued';const job=await api.recoverPoses(col.record,col.topic,{maxFrames:48,onStage:x=>{n.recoverStage='COLMAP · '+x;document.dispatchEvent(new CustomEvent('studio-enhance-progress',{detail:n.id}))}});
    n.backing.colmap={captureId:job.output.id,topic:'/arachnid/pose_refined'};save();return job}finally{n.recovering=null;n.recoverStage=''}});
  return n.recovering;
}
// ROS 2 odometry (cuVSLAM) pose source: studio-ros2-pose.js converts + imports the track.
const ros2Ctx={get api(){return api},sourceNodeOf,liveRecord,save:()=>save(),onStage:n=>{paintNode(n);if(selected===n)updateLiveDetails()}};
// RGB-D odometry (metric) pose source: studio-rgbd-pose.js owns the job + controls; it borrows these helpers.
const rgbdCtx={api,upstream,sourceTopic,sourceNodeOf,liveRecord,depthFeedFor,queued,save:()=>save(),
  onStage:n=>{document.dispatchEvent(new CustomEvent('studio-enhance-progress',{detail:n.id}));paintNode(n);if(selected===n)updateLiveDetails()}};
/** RGB-D odometry chosen with no output for the current inputs: start it (once — a running or failed
 *  job is never restarted automatically; Re-run is explicit). Independent of the map opening, so a
 *  SLAM node whose viewer cannot open yet still gets its poses. */
function autoRunRgbd(n){
  try{if(!shouldAutoRunRgbd(n,rgbdCtx))return false}catch{return false}
  const reopen=()=>{paintNode(n);updateLiveDetails();if(active&&selected===n)openSlam(n,{quiet:true})};
  runRgbdOdometry(n,rgbdCtx,{onStage:()=>rgbdCtx.onStage(n)}).then(reopen).catch(e=>{toast('RGB-D odometry failed · '+e.message);reopen()});
  return true;
}
async function slamEntry(n){
  const depth=depthFeedFor(n),colorUp=n.settings.colour==='thermal'?upstream(n,'thermal')||upstream(n,'color'):upstream(n,'color')||upstream(n,'thermal');
  const base=sourceNodeOf(n),record=(base&&liveRecord(base))||api.record(depth.feed?.captureId);if(!record)throw Error('The SLAM base recording is not imported');
  const color=colorUp?.node?.type==='source'?{type:'topic',captureId:colorUp.node.captureId,topic:colorUp.node.settings.topics[colorUp.port]}:null;
  const pose=await resolvePose(n,base);
  return {record,depth,pose,entry:{record,feeds:{depth:depth.feed,color,pose:pose.feed},poseMode:pose.feed?(pose.mode==='colmap'?'colmap':'vio'):'colmap',poseMetric:pose.metric||null,poseFill:null}};
}
let slamToken=0;
async function openSlam(n,{quiet=false}={}){
  const own=++slamToken;
  const de=upstream(n,'depth')?.node;
  if(de?.type==='depth-enhance'&&de.backing.job?.output&&!api.record(de.backing.groundedCaptureId)&&!de.importing){
    de.importing=true;api.openCapture(de.backing.job.output).then(()=>{de.importing=false;if(selected===n)openSlam(n,{quiet})}).catch(e=>{de.importing=false;toast(e.message)});
    setView('slam','SLAM · importing the enhanced depth…');slamHost.hidden=false;slamHost.dataset.empty='Importing the Depth Enhance output…';return null;
  }
  let info;
  try{info=await slamEntry(n)}catch(e){autoRunRgbd(n);if(own!==slamToken)return null;setView('slam','SLAM · '+e.message);slamHost.hidden=false;slamHost.dataset.empty=e.message;if(!quiet)toast(e.message);n.statusEl.textContent=e.message;n.statusEl.dataset.tone='warn';redraw();return null}
  if(own!==slamToken||selected!==n)return null;
  // Auto-run: Depth Enhance enabled + wired into SLAM with no output for its current settings.
  if(info.depth.pending&&info.depth.de&&!info.depth.de.running&&info.depth.de.backing.job?.state!=='failed'){
    runEnhance(info.depth.de).then(()=>{if(active&&selected===n)openSlam(n,{quiet:true})}).catch(e=>toast('Depth Enhance failed · '+e.message));
  }
  if(info.pose.recover&&!n.recovering&&!n.recoverFailed){
    recoverColmap(n).then(()=>{if(active&&selected===n)openSlam(n,{quiet:true})}).catch(e=>{n.recoverFailed=e.message;toast('COLMAP recovery failed · '+e.message);if(active&&selected===n)openSlam(n,{quiet:true})});
  }
  if(info.pose.run)autoRunRgbd(n);
  if(info.pose.importOutput&&!n.rgbdImporting){n.rgbdImporting=true;api.openCapture(info.pose.importOutput).then(()=>{n.rgbdImporting=false;if(active&&selected===n)openSlam(n,{quiet:true})}).catch(e=>{n.rgbdImporting=false;toast(e.message)})}
  let detail;try{detail=api.resolveAdvanced(info.entry)}catch(e){setView('slam','SLAM · '+e.message);slamHost.hidden=false;slamHost.dataset.empty=e.message;return null}
  delete slamHost.dataset.empty;
  // The viewer-rail owns the 3D renderer, accumulation and splat panes; we only borrow its pane.
  // Focus first: a transport focus re-selects the viewer rail's recording, which would replace the
  // SLAM detail if it came after slamPreview.
  syncSlamTopic(info.entry.feeds);api.slamPreview(detail);
  slamPaneHome=borrow(railParts().bagPane,slamHost,slamPaneHome);slamHost.hidden=false;
  n.slamInfo={depth:info.depth.label,pose:info.pose.label,pending:!!info.depth.pending,poseFallback:!!info.pose.fallback||!!info.pose.recover};
  paintSlamLabel(n);paintNode(n);redraw();
  setTimeout(()=>window.dispatchEvent(new Event('resize')),50);return detail;
}
// The main-view topic picker follows the transport's focused recording. Importing a pose output
// (RGB-D odometry, Refine, Optimise — even one the gate rejected) focuses THAT capture, so after the
// map opens point the transport at the pose feed SLAM actually uses (else colour), keeping the time.
function syncSlamTopic(feeds){
  const f=[feeds.pose,feeds.color,feeds.depth].find(x=>x?.type==='topic'&&x.captureId&&x.topic);if(!f)return;
  const r=api.record(f.captureId),v=getViewedFrame();if(!r||(v?.captureId===f.captureId&&v?.topic===f.topic))return;
  const at=v?.timestampNs;focus(r,f.topic);if(at!=null)try{seekPlayhead(Number(BigInt(at)/1000n)/1e6)}catch{}
}
function paintSlamLabel(n){
  if(selected!==n||!n.slamInfo)return;
  const de=upstream(n,'depth')?.node,progress=de?.type==='depth-enhance'&&de.backing.job?.state==='processing'?` · Depth Enhance: ${de.backing.job.stage||'running'}`:'',rec=n.recoverStage?` · ${n.recoverStage}`:n.rgbdStage?` · ${n.rgbdStage}`:'';
  setView('slam',`SLAM · live map · depth: ${n.slamInfo.depth}${progress} · pose: ${n.rgbdRunning&&n.settings.pose==='rgbd'?'RGB-D odometry':n.slamInfo.pose}${rec}`);
  slamLabel.textContent=`SLAM · LIVE MAP · ${n.slamInfo.pending?'sensor depth (metric) — enhancing…':/metric enhanced/.test(n.slamInfo.depth)?'METRIC enhanced depth (m)':n.slamInfo.depth}`;
}
document.addEventListener('studio-enhance-progress',()=>{if(active&&selected?.type==='slam')paintSlamLabel(selected)});

// ============================== details / control panel ==============================
const det=q('[data-det-body]'),detSub=q('[data-det-sub]');let liveUpdate=null;
function detailsBusy(){return det.contains(document.activeElement)&&document.activeElement.matches('input,select,textarea')}
function updateLiveDetails(){try{liveUpdate?.()}catch{}}
function section(title){const s=el('section','sk-sec');if(title)s.append(el('h4','',title));det.append(s);return s}
function field(label,control,hint){const l=el('label','sk-field');l.append(el('span','',label),control);if(hint)l.append(el('small','',hint));return l}
function select_(options,value,onchange,aria){const s=el('select');for(const [v,t,dis] of options){const o=new Option(t,v);if(dis)o.disabled=true;s.append(o)}s.value=value;s.onchange=()=>onchange(s.value);if(aria)s.setAttribute('aria-label',aria);return s}
function range(min,max,step,value,oninput,aria){const r=el('input');r.type='range';r.min=min;r.max=max;r.step=step;r.value=value;r.oninput=()=>oninput(Number(r.value));if(aria)r.setAttribute('aria-label',aria);return r}
function segmented(options,value,onpick,aria){const g=el('div','sk-seg');g.setAttribute('role','group');if(aria)g.setAttribute('aria-label',aria);for(const [v,t] of options){const b=btn(t,null,'');b.setAttribute('aria-pressed',String(v===value));b.onclick=()=>{g.querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));onpick(v)};g.append(b)}return g}
function toggle(label,on,onchange){const l=el('label','sk-toggle');const c=el('input');c.type='checkbox';c.checked=on;c.onchange=()=>onchange(c.checked);l.append(c,el('span','',label));return l}
function renderDetails(){
  liveUpdate=null;returnAccum();det.replaceChildren();const n=selected;
  if(!n){detSub.textContent='Select a node';det.append(el('p','sk-muted','Select a node on the canvas. Its controls appear here and the main playback switches to its output.'));return}
  detSub.textContent=n.type==='source'?n.record?.item.name||'Source':NODE_TYPES[n.type].title;
  ({source:detSource,nn:detNN,'depth-anything':detDA,'depth-enhance':detDE,slam:detSLAM,custom:detCustom})[n.type]?.(n);
}
function detSource(n){
  const s=section('Output ports → main view');
  for(const [port,list] of Object.entries(n.classified.candidates)){if(!list.length)continue;
    const row=el('div','sk-row');const b=btn(port.toUpperCase(),`Show ${port} in the main playback`,'btn'+(n.settings.view===port?' primary':''));b.onclick=()=>select(n,port);
    row.append(b,select_(list.map(t=>[t,t]),n.settings.topics[port],v=>{n.settings.topics[port]=v;paintSource(n);save();if(n.settings.view===port)showView(n)},`${port} topic`));s.append(row)}
  // Rotation (0/90/180/270 CW): auto-detected from orientation metadata or a transposed camera_info,
  // overridable here. Applies to the main playback, the source tile and the SLAM back-projection.
  const rot=section('Rotation');const info=getRotationInfo(n.captureId);
  rot.append(field('Rotate',segmented([['auto','Auto'],['0','0°'],['90','90°'],['180','180°'],['270','270°']],info.override==null?'auto':String(info.override),v=>{setSourceRotation(n.captureId,v==='auto'?null:Number(v));renderDetails()},'Source rotation'),
    `Effective ${info.effective}° clockwise · auto: ${info.detected?`${info.detected.deg}° (${info.detected.reason})`:'detecting…'}`));
  liveRecord(n);const m=section('Recording');m.append(el('p','sk-muted',`${n.record.item.name} · ${n.record.item.source||''}`));
  const ws=btn('Open recording workspace','Viewers · depth · poses · reconstruction for this recording (Flow page rail)');ws.onclick=()=>{exit();api.focusTopic(n.record,n.settings.topics.color||undefined);document.dispatchEvent(new CustomEvent('studio-workspace-open',{detail:{section:'viewers'}}))};m.append(ws);
}
function runButtons(n,{custom=false}={}){
  const s=section('Run');const row=el('div','sk-row sk-wrap');
  const id=custom?n.backing.customNodeId:n.backing.modelNodeId,st=custom?null:api.nn.status(id);
  const prev=btn('Preview frame','Run the frame in view'),run=btn('Run topic','Run every frame of the input topic','btn primary'),max=btn(st?.maxLabel||'Run on max',st?.maxTitle||"Run the entire topic on scanstation2's RTX 2080 against the full-res scan"),fmax=btn('Frame on max','Run the frame in view on the RTX 2080'),cancel=btn('Cancel');
  const go=f=>async()=>{try{await f()}catch(e){toast(e.message)}finally{refreshAll();updateLiveDetails()}};
  if(custom){prev.onclick=go(()=>api.custom.run(id,{preview:true}));run.onclick=go(()=>api.custom.run(id));row.append(prev,run)}
  // Research-only depth weights never run before the workspace acknowledged them (the server enforces it too).
  const gated=f=>async()=>{if(n.type==='depth-anything'&&!await ensureResearchAck(daModelId(n),daInfo(n).label))throw Error('Research-only use was not acknowledged; choose another model');return f()};
  if(!custom&&n.type==='depth-anything'){prev.onclick=go(gated(()=>api.nn.preview(id)));run.onclick=go(gated(()=>api.nn.run(id)));max.onclick=go(()=>api.runOnMax(id));fmax.onclick=go(()=>api.runOnMax(id,{frame:true}));cancel.onclick=go(()=>api.nn.cancel(id));row.append(prev,run,max,fmax,cancel)}
  else if(!custom){prev.onclick=go(()=>api.nn.preview(id));run.onclick=go(()=>api.nn.run(id));max.onclick=go(()=>api.runOnMax(id));fmax.onclick=go(()=>api.runOnMax(id,{frame:true}));cancel.onclick=go(()=>api.nn.cancel(id));row.append(prev,run,max,fmax,cancel)}
  const status=el('p','sk-status');status.setAttribute('role','status');s.append(row,status);
  const paint=()=>{const now=custom?api.custom.describe(id):api.nn.status(id);const busy=!!now?.busy;for(const b of [prev,run,max,fmax])b.disabled=!id||busy;cancel.hidden=!busy;
    status.textContent=!id?'Wire an input first':custom?`${now?.state||'idle'}${now?.error?' · '+now.error:''}`:now?.maxError||now?.status||'';if(!custom&&now){max.textContent=now.maxLabel||max.textContent;max.title=now.maxTitle||max.title}};
  paint();return paint;
}
function detNN(n){
  const x=nnInfo(n);
  if(!x?.cfg){section('Input').append(el('p','sk-muted','Wire a source COLOR (or THERMAL) port into this node’s image input. A model node with JSON output and an Annotation node are created behind it.'));return}
  const id=n.backing.modelNodeId,cfg=x.cfg;
  const m=section('Model');const modelSel=select_([['',cfg.modelId?cfg.modelId.split('/').at(-1):'Loading models…']],cfg.modelId||'',()=>{},'NN model');
  const res=select_([256,384,512,640,768,1024].map(v=>[String(v),`${v} px`]),String(cfg.imgsz),v=>patch({imgsz:Number(v)}),'Model resolution');
  m.append(field('Model',modelSel),field('Resolution',res,'Model input size; tiles run at this size too'));
  const more=btn('Upload / all settings…','The full NN settings dialog (weights upload, frame range, ONNX contract)');more.onclick=()=>api.nn.settings(id);m.append(more);
  getJson('/api/segmentation/models').then(({models})=>{const opts=[['','Choose weights…'],...models.filter(mm=>/\.(pt|pth|onnx)$/i.test(mm.name)).map(mm=>[mm.id,`${mm.name}${mm.probe?.task?' · '+mm.probe.task:''}`])];
    modelSel.replaceChildren(...opts.map(([v,t])=>new Option(t,v)));modelSel.value=cfg.modelId||'';
    modelSel.onchange=()=>{const mm=models.find(z=>z.id===modelSel.value);if(!mm)return;const adapter=/\.onnx$/i.test(mm.name)?'onnx':mm.probe?.framework==='rfdetr'||/checkpoint_best|rf-?detr/i.test(mm.name)?'rfdetr':'auto';
      patch({modelId:mm.id,adapter,output:'json',...(adapter==='rfdetr'&&cfg.imgsz===512?{imgsz:768}:{})})}}).catch(e=>modelSel.replaceChildren(new Option('Models unavailable · '+e.message,'')));
  function patch(p){try{api.nn.update(id,p);refreshAll();renderDetails()}catch(e){toast(e.message)}}
  const t=section('Tiling');const preset=cfg.tiling?.grid?`${cfg.tiling.grid[0]}x${cfg.tiling.grid[1]}`:'off';
  t.append(field('Tiles',select_([['off','Off'],['2x2','2 × 2'],['3x3','3 × 3'],...(['off','2x2','3x3'].includes(preset)?[]:[[preset,preset.replace('x',' × ')]])],preset,v=>patch({tiling:v==='off'?null:{grid:v.split('x').map(Number),overlap:.2,merge:'stitch',nmsIou:.5}}),'Tiling'),'Small defects: each frame is split into overlapping tiles (same as Flow / Run on max)'));
  const paintRun=runButtons(n);
  const d=section('Display');const ann=n.backing.annotationId&&api.annotations.get(n.backing.annotationId);
  const conf=range(.05,.95,.05,ann?.config.confidence??.25,v=>{confOut.textContent=v.toFixed(2);if(n.backing.annotationId)api.annotations.update(n.backing.annotationId,{confidence:v})},'Confidence');const confOut=el('output','',(ann?.config.confidence??.25).toFixed(2));
  const confRow=el('div','sk-row');confRow.append(conf,confOut);d.append(field('Confidence',confRow,`Counting / overlay threshold. Detections below the run floor (${cfg.confidence}) need a rerun.`));
  const floor=btn(`Use for next run`,'Set this confidence on the NN node (clears its current result)','small-btn');floor.onclick=()=>patch({confidence:Number(conf.value)});d.append(floor);
  const op=range(0,1,.05,n.settings.opacity,v=>{n.settings.opacity=v;opOut.textContent=Math.round(v*100)+'%';save();void drawOverlay()},'Overlay opacity');const opOut=el('output','',Math.round(n.settings.opacity*100)+'%');
  const opRow=el('div','sk-row');opRow.append(op,opOut);d.append(field('Opacity',opRow));
  d.append(field('Overlay',segmented(OVERLAY_MODES,n.settings.display,v=>{n.settings.display=v;save();showView(n)},'Overlay display mode'),'Invisible hides the overlay; the per-frame counts keep running'));
  d.append(field('Output in main view',segmented([['raw','RAW'],['labels','LABELS'],['json','JSON']],n.settings.view||'raw',v=>{n.view=v;n.settings.view=v;save();showView(n);renderDetails()},'NN output shown')));
  const c=section('Counts · frame in view');const countBox=el('div','sk-counts-table');const json=el('pre','sk-json');c.append(countBox);if((n.settings.view||'raw')==='json')c.append(json);
  const e=section('Extra output · training export');
  e.append(field('Export',select_([['colored','Colored · overlay + legend'],['masked','Masked · class-index PNG'],['json','JSON · COCO + YOLO-seg'],['all','All three']],n.settings.exportMode||'all',v=>{n.settings.exportMode=v;save();if(n.backing.annotationId)api.annotations.update(n.backing.annotationId,{mode:v})},'Extra output')));
  const ex=btn('Export for training','Colored / masked / JSON dataset of every processed frame (Annotation node service)','btn primary'),dl=el('a','btn');dl.hidden=true;dl.download='';const exStatus=el('p','sk-status');
  ex.onclick=async()=>{try{await api.annotations.exportDataset(n.backing.annotationId)}catch(err){toast(err.message)}finally{updateLiveDetails()}};e.append(el('div','sk-row'),exStatus);e.lastChild.previousSibling.append(ex,dl);
  liveUpdate=()=>{paintRun();const a=n.backing.annotationId&&api.annotations.get(n.backing.annotationId);const s=a?.summary,viewed=getViewedFrame();
    countBox.replaceChildren();if(!s){countBox.append(el('p','sk-muted',a?.problem||a?.error||'Run the NN (JSON output) to count detections per frame'));}
    else{const i=summaryFrameFor(s.frames,viewed),f=s.frames[i];countBox.append(el('p','sk-muted',f?`Frame ${f.sourceOrdinal+1} · ${f.total} detections`:'Frame in view was not processed'));
      for(const r of frameCountRows(f,s.selected)){const row=el('div','sk-count-row');const dot=el('i');dot.style.background=r.color;row.append(dot,el('span','',r.name),el('b','',String(r.count)));countBox.append(row)}
      countBox.append(el('small','',`Run: ${s.total} in ${s.framesWithDetections}/${s.frames.length} frames · threshold ≥ ${s.effectiveConfidence.toFixed(2)}`));
      if(json.isConnected)json.textContent=JSON.stringify(f?{frame:f.sourceOrdinal,timestampNs:f.timestampNs,counts:Object.fromEntries(frameCountRows(f,s.selected).map(r=>[r.name,r.count])),instances:f.instances.map(z=>({class:s.source.classes[z.classId]?.name,score:z.score,area:z.area,bbox:z.bbox,geometry:z.geometry}))}:{frame:null},null,1)}
    const job=a?.exportJob;ex.disabled=!s||['processing','cancelling'].includes(job?.state);exStatus.textContent=job?.state==='done'?`Exported · ${job.result.frameCount} frames · ${job.result.instances} instances · ${job.result.outputs.join(' + ')}`:job?.state==='failed'?'Export failed · '+job.error:job?.state==='processing'?`${job.stage||'Exporting'}${job.total?` · ${job.completed||0}/${job.total}`:''}`:'';
    dl.hidden=job?.state!=='done';if(!dl.hidden){dl.href=job.artifacts.dataset;dl.textContent='Download dataset.tar'}};
  updateLiveDetails();
}
function depthColormapSection(){
  const s=section('Depth colours');s.append(el('p','sk-muted','Sensor, Depth Anything and enhanced depth all paint through the ONE shared Turbo depth colormap (depth-colormap.js) with a metre legend.'));
  const r=sharedDepthRange();s.append(toggle(`Lock the metric range${r?` (${r.near.toFixed(2)}–${r.far.toFixed(2)} m)`:''} so every depth view uses identical colours`,!!r?.locked,on=>{try{lockDepthRange(on)}catch(e){toast(e.message)}renderDetails()}));
}
function detDA(n){
  const x=nnInfo(n),on=n.settings.enabled!==false;
  const s=section('Node');s.append(toggle('On (off = downstream nodes use the sensor depth)',on,v=>{n.settings.enabled=v;save();paintNode(n);showView(n);renderDetails()}));
  // Model picker: DA3 Mini/Med/Large (relative), Metric Large (metres), Depth Pro 2 S/B/L (metres, research use only).
  const cur=daInfo(n);
  const pick=select_(DA_SIZES.map(z=>[z.id,`${z.label} · ${z.metric?'metric':'relative'}${z.researchOnly?' · research use only':''}`,!z.available]),cur.id,async v=>{
    const z=DA_SIZES.find(d=>d.id===v);if(!z?.available){toast(z?.note||'Unavailable');renderDetails();return}
    if(z.researchOnly&&!await ensureResearchAck(z.modelId,z.label)){toast('Not changed · research-only use was not acknowledged');renderDetails();return}
    const id=n.backing.modelNodeId;if(id&&api.nn.config(id)){try{api.nn.update(id,{modelId:z.modelId})}catch(e){toast(e.message);renderDetails();return}}
    n.settings.size=v;save();paintNode(n);renderDetails()},'Depth Anything model');
  s.append(field('Model',pick,cur.note));
  if(cur.researchOnly)s.append(el('p','sk-research',RESEARCH_ONLY_NOTICE+' · outputs are tagged license: apple-amlr-research-only'));
  else if(cur.metric)s.append(el('p','sk-muted','Metric model: output is depth in metres from the recorded CameraInfo focal. Depth Enhance then only applies a light, bounded scale correction against the sensor.'));
  if(!x?.cfg){section('Input').append(el('p','sk-muted','Wire a source COLOR port (and the sensor DEPTH port as the reference) into this node.'));depthColormapSection();return}
  s.append(el('p','sk-muted',`Colour: ${x.cfg.inputConnected===false?'not connected':x.cfg.topic} · Depth reference: ${x.cfg.depthEnhancement?x.cfg.depthSourceTopic:'not connected'}`));
  const paintRun=runButtons(n);
  const e=section('Extra output');const st=api.nn.status(n.backing.modelNodeId),info=x.info;
  if(info?.done&&info.output){const a=el('a','btn','Output MCAP');a.href=info.output.url;a.download=info.output.name||'';const w=btn('Add to WEAVE','Weave the relative-depth topic into an MCAP');w.onclick=async()=>{try{await api.nn.connectOutput(n.backing.modelNodeId);toast('Depth Anything output added to WEAVE')}catch(err){toast(err.message)}};const row=el('div','sk-row');row.append(a,w);e.append(row)}
  else e.append(el('p','sk-muted','Run the node to export its relative-depth MCAP.'));
  depthColormapSection();liveUpdate=()=>paintRun();void st;
}
function detDE(n){
  const s=section('Node');s.append(toggle('On (off = pass the sensor depth through)',n.settings.enabled!==false,v=>{n.settings.enabled=v;save();paintNode(n);showView(n);renderDetails()}));
  const out=el('output','',aggressionLabel(n.settings.aggression));
  s.append(field('Aggression',range(0,1,.05,clampAggression(n.settings.aggression),v=>{n.settings.aggression=clampAggression(v);out.textContent=aggressionLabel(v);save();paintNode(n)},'Depth Enhance aggression'),'0 = keep sensor wherever valid and only fill holes · 1 = trust Depth Anything fully'),out);
  const sensor=sourceTopic(n,'sensor'),color=sourceTopic(n,'color'),da=upstream(n,'da');
  const daz=da?daInfo(da.node):null;
  s.append(el('p','sk-muted',`Sensor: ${sensor?.topic||'not wired'} · Colour guide: ${color?.topic||'auto (same camera)'} · Depth Anything: ${daz?`${daz.label} (${daz.metric?'metric → light bounded scale correction':'relative → full affine fit'})`:'not wired'} · output: metric depth, Z16 mm`));
  if(daz?.researchOnly)s.append(el('p','sk-research',RESEARCH_ONLY_NOTICE+' · the enhanced MCAP, datasets and splat runs built from it carry license: apple-amlr-research-only'));
  // Coverage: dense metric depth for SLAM (every Nth frame, whole recording or a window around the
  // playhead, capped server-side at 800 frames), or the 8-frame quick check.
  const cov=section('Coverage');
  cov.append(field('Mode',segmented([['dense','Dense (for SLAM)'],['quick','Quick check · 8 frames']],n.settings.coverage==='quick'?'quick':'dense',v=>{n.settings.coverage=v;save();paintNode(n);renderDetails()},'Depth Enhance coverage')));
  if(n.settings.coverage!=='quick'){
    cov.append(field('Every',segmented([1,2,3,5,10].map(v=>[String(v),String(v)]),String(n.settings.stride||3),v=>{n.settings.stride=Number(v);save();paintNode(n);updateLiveDetails()},'Frame stride'),'Enhance every Nth colour frame (default 3)'));
    cov.append(field('Range',segmented([['all','Whole recording'],['window','Around playhead']],n.settings.range==='window'?'window':'all',v=>{n.settings.range=v;save();paintNode(n);renderDetails()},'Coverage range')));
    if(n.settings.range==='window')cov.append(field('Window ± seconds',select_([5,10,20,30,60].map(v=>[String(v),`± ${v} s`]),String(n.settings.windowSec||10),v=>{n.settings.windowSec=Number(v);save();paintNode(n)},'Window half-width'),'Centred on the playhead when the run starts'));
  }
  const estimate=el('small','sk-muted');cov.append(estimate);
  const paintEstimate=()=>{const c=deCoverage(n),src=color||sensor;let frames=null;
    if(src?.record?.source){const id=[...src.record.source.channels].find(([,ch])=>ch.topic===src.topic)?.[0],tl=src.record.source.chanTimeline.get(id)||[];
      if(c.mode==='sampled')frames=Math.min(8,tl.length);else{const first=tl[0]?.t;let k=0,firstIn=null;tl.forEach((e,i)=>{const rel=Number(BigInt(e.t)-BigInt(first))/1e9;if((c.startSec!=null&&rel<c.startSec)||(c.endSec!=null&&rel>c.endSec))return;firstIn??=i;if((i-firstIn)%c.stride===0)k++});frames=Math.min(800,k)}}
    estimate.textContent=frames==null?'':`≈ ${frames} metric frames · Depth Anything ≈ ${Math.round(frames*.6)}–${Math.round(frames*1.2)} s on this Mac${deReady(n)?' · output is current':n.backing.groundedCaptureId?' · settings changed since the last run':''}`};
  const r=section('Run');const run=btn('Run Depth Enhance','Per frame: robust affine fit of Depth Anything to the sensor metric depth, then fuse by aggression; output = dense metric depth (Z16 mm) at colour resolution','btn primary'),cancel=btn('Cancel'),status=el('p','sk-status');
  const row=el('div','sk-row');row.append(run,cancel);r.append(row,status,el('small','sk-muted','Wired into SLAM, an enabled Depth Enhance with no output for these settings runs automatically when the SLAM map opens.'));
  const cmp=section('Compare');const seg=segmented([['out','Enhanced'],['sensor','Sensor input']],n.view==='sensor'?'sensor':'out',v=>{n.view=v==='sensor'?'sensor':null;showView(n)},'Main view');cmp.append(seg);
  run.onclick=async()=>{try{await runEnhance(n);if(selected===n)showView(n)}catch(e){toast(e.message)}};
  cancel.onclick=async()=>{const id=n.backing.job?.id;if(!id)return;try{await getJson(`/api/depth/ground/studies/${id}/cancel`,{method:'POST'})}catch(e){toast(e.message)}};
  function paintStatus(){const j=n.backing.job;run.disabled=j?.state==='processing';cancel.hidden=j?.state!=='processing';const mc=j?.metricCorrection;status.textContent=j?(j.state==='processing'?j.stage||'Running…':j.state==='done'?`Done · ${j.frames} metric frames${j.coverage?.mode==='dense'?` (every ${j.coverage.stride})`:''} · aggression ${j.aggression}${mc?` · metric model needed ${mc.rawCorrectionPct.median.toFixed(1)}% median scale correction (p90 ${mc.rawCorrectionPct.p90.toFixed(1)}%, ${mc.verdict})`:''}${j.researchOnly?' · Research use only':''}`:`Failed · ${j.error}`):'';paintEstimate()}
  paintStatus();
  const e=section('Extra output');const g=n.backing.groundedCaptureId&&api.record(n.backing.groundedCaptureId);
  if(g){const a=el('a','btn','Enhanced depth MCAP');a.href=g.item.url;a.download=g.item.name;e.append(a,el('p','sk-muted',`${GROUNDED} · Z16 mm · metric · ${g.item.name}`))}else e.append(el('p','sk-muted','Run the node to export its enhanced metric-depth MCAP (/arachnid/depth_grounded + camera_info).'));
  depthColormapSection();liveUpdate=paintStatus;
}
function detSLAM(n){
  const s=section('Feeds');const lbl=p=>{const u=upstream(n,p);return u?`${u.node.type==='source'?u.node.settings.topics[u.port]:NODE_TYPES[u.node.type].title}`:'—'};
  for(const p of ['color','depth','thermal','pose'])s.append(el('div','sk-kv',`${p}: ${lbl(p)}`));
  if(upstream(n,'color')&&upstream(n,'thermal'))s.append(field('Colour points from',segmented([['rgb','RGB'],['thermal','Thermal']],n.settings.colour||'rgb',v=>{n.settings.colour=v;save()},'Point colour source')));
  const p=section('Poses');p.append(field('Pose source',segmented([...SLAM_POSE_MODES,RGBD_POSE_MODE,...(odometryTopics((()=>{const b=sourceNodeOf(n);return b&&liveRecord(b)})()).length||n.settings.pose==='ros2odom'?[ROS2_POSE_MODE]:[]),...DRIFT_POSE_MODES],n.settings.pose||'recorded',v=>{n.settings.pose=v;save();paintNode(n);autoRunRgbd(n);renderDetails();if(selected===n)openSlam(n,{quiet:true})},'Pose source'),'Recorded = the wired pose topic, or the source’s own pose topic automatically. Unusable tracks (null / rotation-only) fall back to COLMAP. RGB-D odometry is metric from sensor depth; Refined / Optimised correct drift.'));
  const health=el('p','sk-status');p.append(health);
  const c=n.backing.colmap,rec=btn(c?'Re-run COLMAP pose recovery':'Recover COLMAP poses','COLMAP pose recovery from the colour topic (global SfM, recorded intrinsics)'),st=el('p','sk-status',c?`COLMAP poses · ${c.topic} (unscaled)`:'');
  rec.onclick=async()=>{rec.disabled=true;n.recoverFailed=null;n.backing.colmap=null;st.textContent='Recovering poses…';try{await recoverColmap(n);st.textContent='COLMAP poses ready';paintNode(n);if(selected===n)openSlam(n,{quiet:true})}catch(e){st.textContent='Failed · '+e.message}finally{rec.disabled=false}};
  p.append(rec,st);
  if(n.settings.pose==='rgbd')liveUpdate=mountRgbdControls(p,n,rgbdCtx,{el,btn,field,segmented,onDone:()=>{paintNode(n);if(selected===n)openSlam(n,{quiet:true})}});
  if(n.settings.pose==='ros2odom')liveUpdate=mountRos2Controls(p,n,ros2Ctx,{el,field,onChange:()=>{paintNode(n);updateLiveDetails();if(selected===n)openSlam(n,{quiet:true})}});
  mountDriftSection(n,{section,el,btn,api,queued,toast,save,slamEntry,reopen:()=>{if(selected===n){renderDetails();openSlam(n,{quiet:true})}}});
  (async()=>{const base=sourceNodeOf(n),up=upstream(n,'pose'),topic=up?.node?.type==='source'?up.node.settings.topics[up.port]:base?.settings.topics.pose;const rec2=up?.node?.type==='source'?liveRecord(up.node):base&&liveRecord(base);
    if(!topic||!rec2){health.textContent='No recorded pose topic · '+(n.backing.colmap?'using COLMAP':'COLMAP recovery available');return}
    const h=await poseHealthFor(rec2,topic);health.textContent=poseHealthLabel(h,topic)+(h.valid?'':` · fallback: ${n.backing.colmap?'COLMAP (unscaled)':'COLMAP recovery (automatic when the map opens)'} · IMU: ${imuStatus(rec2).note}`);health.dataset.tone=h.valid?'':'warn'})();
  const r=section('Run');const run=btn('Run','Open the live map and accumulate posed depth frames','btn primary'),stop=btn('Stop','Pause the accumulation');const row=el('div','sk-row');row.append(run,stop);r.append(row);
  run.onclick=async()=>{if(!await openSlam(n))return;await new Promise(x=>setTimeout(x,400));const a=railParts().accumulation?.querySelector('button');if(a&&/Accumulate|Resume/.test(a.textContent))a.click()};
  stop.onclick=()=>{const a=railParts().accumulation?.querySelector('button');if(a&&a.textContent==='Pause')a.click()};
  // The viewer rail's own density (point budget) / voxel / accumulate / clear controls, borrowed.
  const acc=el('div','sk-borrowed');r.append(field('Density · voxel',acc,'100k–800k points · 1 / 2 / 5 cm voxels (the Advanced SLAM accumulation controls)'));accumHome=borrow(railParts().accumulation,acc,accumHome);
  const t=section('Train splat · LichtFeld');
  const ds=btn('Make metric dataset','Advanced SLAM: recorded metric poses + grounded-depth seeds → a LichtFeld COLMAP dataset'),dsSt=el('p','sk-status');
  ds.onclick=async()=>{let entry;try{entry=(await slamEntry(n)).entry}catch(e){return toast(e.message)}ds.disabled=true;dsSt.textContent='Preparing…';try{const job=await api.makeDataset(entry,{onStage:x=>dsSt.textContent='Dataset · '+x});dsSt.textContent=`Dataset ${job.datasetId} · ${job.dataset?.frames||''} frames`}catch(e){dsSt.textContent=e.message}finally{ds.disabled=false}};
  const host=el('div','sk-train-host');const load=btn('RTX 2080 · scanstation2…','Load the reconstruction run controls (worker status, datasets, CUDA target)'),local=btn('Local Metal · results…','LichtFeld results for this recording, with the local Apple GPU (Metal) training controls');
  const base=()=>{const b=sourceNodeOf(n);return b?liveRecord(b):null};
  load.onclick=async()=>{const rec=base();if(!rec)return toast('Wire the SLAM inputs first');host.replaceChildren(el('p','sk-muted','Loading training controls…'));try{const {mountReconstructionRun}=await import('./reconstruction-run-ui.js');n.trainRun?.dispose?.();host.replaceChildren();n.trainRun=mountReconstructionRun(host,{...rec.item,size:rec.item.bytes},{onCompleted:async()=>{}})}catch(e){host.replaceChildren(el('p','sk-status',e.message))}};
  local.onclick=()=>{const rec=base();if(!rec)return toast('Wire the SLAM inputs first');api.showReconstruction({...rec.item,size:rec.item.bytes},{focusResults:true})};
  const tr=el('div','sk-row sk-wrap');tr.append(ds,load,local);t.append(tr,dsSt,host);
}
function detCustom(n){
  const s=section('Type');const types=api.custom.types()||[];
  s.append(field('Custom node type',select_([['','Choose a type…'],...types.map(t=>[t.id,`${t.icon||''} ${t.name||t.id}`])],n.settings.typeId||'',v=>{n.settings.typeId=v;save();const src=sourceTopic(n,'image');if(src&&!n.backing.customNodeId)bind(nodes.get(upstream(n,'image').node.id),upstream(n,'image').port,n,'image').then(()=>{paintNode(n);renderDetails()}).catch(e=>toast(e.message))},'Custom node type')));
  const row=el('div','sk-row');const w=btn('New type…','Custom node wizard');w.onclick=()=>api.custom.openWizard();const m=btn('Manage types');m.onclick=()=>api.custom.openManager();row.append(w,m);s.append(row);
  if(!types.length)s.append(el('p','sk-muted','No custom node types yet. Create one with the wizard.'));
  if(n.backing.customNodeId){const paint=runButtons(n,{custom:true});liveUpdate=paint}
}

// ============================== source rotation ==============================
async function detectSourceRotation(record){
  try{
    const src=record.source,chs=[...src.channels],schema=c=>src.schemas?.get(c.schemaId)?.name||'';
    const color=chs.find(([,c])=>/Image$/.test(schema(c))&&/color|rgb|image/i.test(c.topic)&&!/depth|thermal|camera_info/i.test(c.topic));
    if(!color){setDetectedRotation(record.item.id,{deg:0,source:'none',reason:'no colour topic'});return}
    const stem=color[1].topic.replace(/\/(?:image\/data|image_raw|image)$/,''),info=chs.find(([,c])=>/CameraInfo$/.test(schema(c))&&(c.topic===stem+'/camera_info'||c.topic===stem+'/info/camera_info'||c.topic===color[1].topic+'/camera_info'));
    const first=async([id])=>{const m=await indexedMessage(src,id,0);return decodeMessage(src,id,m)};
    const img=await first(color),cam=info?await first(info):null,meta=color[1].metadata instanceof Map?Object.fromEntries(color[1].metadata):(color[1].metadata||{});
    setDetectedRotation(record.item.id,detectRotation({imageWidth:img?.width,imageHeight:img?.height,info:cam,metadata:{...meta,...(img?.orientation!=null?{orientation:img.orientation}:{}),...(img?.rotation!=null&&typeof img.rotation!=='object'?{rotation:img.rotation}:{})}}));
  }catch(e){setDetectedRotation(record.item.id,{deg:0,source:'none',reason:'detection failed · '+e.message})}
}
// Main playback (PRE / POST wells, Flow and Studio alike): rotate the frame canvases with CSS so the
// overlay canvas, legends and transport drawing stay untouched.
const rotSurfaces=['pre','post'].map(side=>$(`#${side}-canvas`)?.parentElement).filter(Boolean);
function rotationOfCapture(id){if(!id)return 0;const own=getSourceRotation(id);if(own!=null)return own;const src=api.record(id)?.item?.sourceCaptureId;return (src&&getSourceRotation(src))||0}
function applyDisplayRotation(){
  const deg=rotationOfCapture(getViewedFrame()?.captureId);
  for(const s of rotSurfaces){if(deg){s.dataset.rotate=deg;s.style.setProperty('--sk-fw',s.clientWidth+'px');s.style.setProperty('--sk-fh',s.clientHeight+'px')}else delete s.dataset.rotate}
}
const rotObserver=new ResizeObserver(()=>applyDisplayRotation());rotSurfaces.forEach(s=>rotObserver.observe(s));
document.addEventListener('studio-playhead',applyDisplayRotation);document.addEventListener('studio-recording-selected',()=>setTimeout(applyDisplayRotation,0));
document.addEventListener('studio-source-rotation',e=>{
  applyDisplayRotation();
  for(const t of tiles.querySelectorAll('.sk-tile[data-provider="catalog"]')){if(t.dataset.itemId!==e.detail?.captureId)continue;const face=t.querySelector('.sk-tile-face'),deg=getSourceRotation(t.dataset.itemId);if(deg)face.dataset.rotate=deg;else delete face.dataset.rotate}
  if(active&&selected?.type==='source'&&selected.captureId===e.detail?.captureId)renderDetails();
  if(active&&selected?.type==='slam'&&sourceNodeOf(selected)?.captureId===e.detail?.captureId)openSlam(selected,{quiet:true});
});

// ============================== persistence ==============================
function save(){if(restoring)return;try{localStorage.setItem(STORE,JSON.stringify(serializeGraph({nodes:[...nodes.values()].map(n=>({...n,x:n.el?.offsetLeft??n.x,y:n.el?.offsetTop??n.y,backing:{...n.backing,job:n.backing.job?.state==='done'?n.backing.job:null}})),edges})))}catch{}}
let restoredOnce=false;
function restoreGraph(){
  if(restoredOnce||nodes.size)return;let saved;try{saved=normalizeSavedGraph(JSON.parse(localStorage.getItem(STORE)||'null'))}catch{restoredOnce=true;return}
  if(!saved.nodes.length){restoredOnce=true;return}
  // Wait until the workspace (draft recovery / open) has re-imported at least one saved source recording.
  if(!saved.nodes.some(s=>s.type==='source'&&api.record(s.captureId)))return;
  restoredOnce=true;restoring=true;let skipped=0;
  try{
    for(const s of saved.nodes){
      if(s.type==='source'){const record=api.record(s.captureId);if(!record){skipped++;continue}addSourceNode(record,s)}
      // Backing ids (model / annotation / custom nodes, grounded capture) resolve lazily: the workspace
      // restores model nodes after its recordings, so they may appear a moment later.
      else{const n=addNode(s.type,s);n.captureId=s.captureId;n.backing={...(s.backing||{})}}
    }
    for(const e of saved.edges){const a=nodes.get(e.from.node),b=nodes.get(e.to.node);if(a&&b&&a.outs.has(e.from.port)&&b.ins.has(e.to.port))addEdge(a,e.from.port,b,e.to.port)}
  }finally{restoring=false}
  if(skipped)toast(`Studio: ${skipped} source node${skipped===1?'':'s'} skipped · import the recording to restore it`);refreshAll();
  const first=[...nodes.values()].find(n=>n.type==='source');if(first&&!selected)select(first);
}

// ============================== stale page notice ==============================
// A page opened before the browser modules on disk changed keeps running the old code. On focus /
// visibility, compare the server's front-end build id with the one this page loaded with.
let loadedBuild=null,buildCheck=0;const staleNote=el('div','sk-stale');staleNote.hidden=true;staleNote.setAttribute('role','status');
const reloadBtn=btn('Reload','Reload the page to run the updated Studio','small-btn');reloadBtn.onclick=()=>location.reload();
const dismissBtn=btn('×','Dismiss until the next update','small-btn');dismissBtn.setAttribute('aria-label','Dismiss');
staleNote.append(el('span','','Studio was updated on this machine — reload to use the new version.'),reloadBtn,dismissBtn);document.body.append(staleNote);
let dismissedBuild=null;dismissBtn.onclick=()=>{dismissedBuild=staleNote.dataset.build;staleNote.hidden=true};
async function checkBuild(){
  if(Date.now()-buildCheck<3000)return;buildCheck=Date.now();
  let id;try{const r=await fetch('/api/build-id',{cache:'no-store'});if(!r.ok)return;id=(await r.json()).buildId}catch{return}
  if(!id)return;if(loadedBuild==null){loadedBuild=id;return}
  if(id!==loadedBuild&&id!==dismissedBuild){staleNote.dataset.build=id;staleNote.hidden=false}
}
void checkBuild();window.addEventListener('focus',()=>void checkBuild());document.addEventListener('visibilitychange',()=>{if(!document.hidden)void checkBuild()});

// The borrowed 3D pane's expand (⤢) / fold (−) state is owned by viewer-rail.js (paneViewState);
// studio-sketch.css styles the expanded overlay inside the Studio host. The Studio only asks the rail
// to restore it whenever the pane leaves the main view or the selection changes.
function restorePanes(){try{window.studioViewerRail?.restorePanes?.()}catch{}}
function settlePanes(){try{window.studioViewerRail?.settlePanes?.()}catch{}}

if(location.hash==='#studio')enter();
// Debug / verification handle (read-only views + entry points used by the browser checks).
window.studioSketch={enter,exit,addNode:t=>addNode(t),nodes:()=>[...nodes.values()].map(n=>({id:n.id,type:n.type,captureId:n.captureId,backing:{...n.backing},settings:{...n.settings},outs:[...n.outs.keys()],ins:[...n.ins.keys()]})),
  edges:()=>edges.map(e=>({from:{...e.from},to:{...e.to}})),connect:(a,ap,b,bp)=>connect({node:a,port:ap,dtype:outputSpec(nodes.get(a).type,ap,SOURCE_PORTS_OF(nodes.get(a)))?.dtype},{node:b,port:bp}),
  select:(id,port)=>select(nodes.get(id),port),view:()=>document.body.dataset.sketchView,label:()=>viewLabel.textContent};
function SOURCE_PORTS_OF(n){return n?.type==='source'?[...n.outs.keys()].map(port=>({port,dtype:{color:'image',depth:'depth',thermal:'thermal',pose:'pose'}[port]})):undefined}
