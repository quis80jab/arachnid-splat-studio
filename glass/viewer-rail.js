import {mountPointCloudRenderer} from './reused/pc-renderer.js';
import {createSlamSource,createAdvancedSlamSource,createAccumulation,pointBounds,previewChannels} from './slam-preview-data.js';
import {createWorkspaceSections,mountRecordingWorkspace} from './recording-workspace.js';
import {pointCloudDepthOptions} from './depth-colormap.js';
import {railLayout,splatChoices,revisionGate,samePreviewSelection,latestFrameQueue,accumulationSummary,accumulationOptions,ACCUM_BUDGETS,ACCUM_VOXELS,paneViewState} from './viewer-rail-state.js';

const STORAGE='studio-viewer-rail-v1',ACCUM_STORAGE='studio-viewer-accum-v1';
const node=(tag,cls,text)=>{const n=document.createElement(tag);if(cls)n.className=cls;if(text)n.textContent=text;return n;};
const button=(text,title)=>{const n=node('button','small-btn',text);n.type='button';n.title=title||text;return n;};
const request=async url=>{const r=await fetch(url);const d=await r.json();if(!r.ok)throw Error(d.error||`HTTP ${r.status}`);return d;};
let preferences,accumPrefs;try{preferences=JSON.parse(localStorage.getItem(STORAGE)||'{}');}catch{preferences={};}
try{accumPrefs=accumulationOptions(JSON.parse(localStorage.getItem(ACCUM_STORAGE)||'{}'));}catch{accumPrefs=accumulationOptions();}
let state=railLayout(preferences,innerWidth),capture=null,source=null,generation=0,frameRevision=0,renderer=null,renderPromise=null,slam=null,currentPoints=[],latestTime=null,selectedSplat='',choices=[],overviewRunning=false;
let selection=null,renderedSplat=false,accum=null,currentIndex=-1,overviewShown=false;
const overviewGate=revisionGate(),refreshGate=revisionGate();
// The right rail is the ONE recording workspace: collapsible toggle sections (collapsed by default)
// that load their data and network calls only when opened. The 3D SLAM viewer lives in Viewers,
// accumulation budget/voxel + LichtFeld results in Reconstruction & LichtFeld.
const rail=node('aside','viewer-rail recording-workspace');rail.id='viewer-rail';rail.setAttribute('aria-label','Recording workspace');
const railHead=node('header','viewer-rail-head');railHead.append(node('strong','','WORKSPACE'));
const name=node('span','viewer-capture-name','No recording selected'),hide=button('Hide','Hide the recording workspace');railHead.append(name,hide);rail.append(railHead);
const open=button('Workspace','Show or hide the recording workspace');open.id='viewer-rail-toggle';document.querySelector('#layout').before(open);
const sectionsHost=node('div','rw-sections');rail.append(sectionsHost);
const sections=createWorkspaceSections(sectionsHost);
sections.section('viewers','Viewers','RGB · depth · thermal · 3D SLAM');
sections.section('depth','Depth','model · run · ground · legend');
sections.section('poses','Poses','recorded · VIO · COLMAP');
sections.section('reconstruction','Reconstruction & LichtFeld','budget · voxel · dataset · train · results');
sections.section('annotations','Annotations','overlay · counts per frame · colored / masked / JSON export');
function pane(title,id){
  const p=node('section','viewer-rail-pane');p.id=id;p.dataset.title=title;
  const h=node('header','viewer-pane-head'),titleNode=node('strong','',title),dot=node('span','viewer-state-dot');dot.dataset.state='idle';
  const actions=node('div','viewer-pane-actions'),expand=button('⤢',`Expand ${title}`),collapse=button('−',`Collapse ${title}`);
  expand.setAttribute('aria-label',expand.title);collapse.setAttribute('aria-label',collapse.title);
  h.append(dot,titleNode,actions,expand,collapse);p.append(h);
  expand.onclick=e=>{e.stopPropagation();paneAction({type:'expand',id,visible:paneRendered(p)});};
  collapse.onclick=e=>{e.stopPropagation();paneAction({type:'fold',id});};
  const body=node('div','viewer-pane-body'),status=node('div','viewer-pane-status','Select a recording in the workspace');status.setAttribute('role','status');p.append(body,status);
  const v={p,body,status,actions,dot,expand,collapse};panes.set(id,v);return v;
}
// ---- expand (overlay) / fold state: one reducer (viewer-rail-state paneViewState) for the buttons,
// Esc, and the Studio page moving the 3D pane between hosts. The DOM classes are only ever WRITTEN
// from that state, so an expanded+folded (empty) overlay or a stale expanded class can't happen.
const panes=new Map();let paneState={};
// Rendered = connected, not display:none anywhere up the tree (the rail is hidden on the Studio page).
function paneRendered(p){return p.isConnected&&p.getClientRects().length>0}
function applyPaneState(){
  for(const [id,v] of panes){const s=paneState[id]||{};
    v.p.classList.toggle('viewer-expanded',!!s.expanded);v.p.classList.toggle('viewer-collapsed',!!s.folded);
    v.expand.textContent=s.expanded?'↙':'⤢';v.expand.title=`${s.expanded?'Restore':'Expand'} ${v.p.dataset.title}`;v.expand.setAttribute('aria-label',v.expand.title);v.expand.setAttribute('aria-expanded',String(!!s.expanded));
    v.collapse.textContent=s.folded?'+':'−';v.collapse.setAttribute('aria-expanded',String(!s.folded));}
  document.body.classList.toggle('viewer-pane-expanded',Object.values(paneState).some(s=>s.expanded));
  // The renderer's ResizeObserver follows the canvas; a window resize also re-lays out hosts that size from it.
  requestAnimationFrame(()=>window.dispatchEvent(new Event('resize')));
}
function paneAction(action){paneState=paneViewState(paneState,action);applyPaneState();}
/** Un-expand any pane that is no longer rendered (moved into the hidden rail, host hidden). */
function settlePanes(){let changed=false;for(const [id,v] of panes)if(paneState[id]?.expanded&&!paneRendered(v.p)){paneState=paneViewState(paneState,{type:'hidden',id});changed=true}if(changed)applyPaneState();}
const bag=pane('3D SLAM PREVIEW','bag-viewer-pane');
const canvas=node('canvas');canvas.id='slam-preview-canvas';canvas.setAttribute('aria-label','ARACHNID bag point cloud. Drag to orbit, scroll to zoom.');canvas.hidden=true;
const empty=node('div','viewer-empty','Import a recording or connect its depth topic to a SLAM preview node.');bag.body.append(canvas,empty);
const fit=button('Fit'),overview=button('Overview','Sample up to 24 recorded posed frames'),cancel=button('Stop');cancel.hidden=true;bag.actions.append(fit,overview,cancel);
// Pose overlay (camera path + current-pose frustum) is ON by default; the toggle is remembered.
const POSE_STORAGE='studio-viewer-pose-v1';let poseOn=true;try{poseOn=localStorage.getItem(POSE_STORAGE)!=='off'}catch{}
const poseToggle=button('Pose','Show or hide the camera path and current pose');poseToggle.setAttribute('aria-pressed',String(poseOn));poseToggle.dataset.poseToggle='';bag.actions.prepend(poseToggle);
poseToggle.onclick=()=>{poseOn=!poseOn;poseToggle.setAttribute('aria-pressed',String(poseOn));try{localStorage.setItem(POSE_STORAGE,poseOn?'on':'off')}catch{};renderer?.setPoseVisible(poseOn)};
let poseNote='';
async function applyPoseOverlay(s){
  const r=await getRenderer();if(s!==slam)return;r.setPoseVisible(poseOn);
  let track=s.poseTrack||[],health=null;
  if(!track.length&&s.poseHealth){try{const h=await s.poseHealth();track=h?.track||[];health=h?.health||null}catch{}}
  if(s!==slam)return;const n=r.setTrajectory(track.map(p=>[p.tx,p.ty,p.tz]));
  const unavailable=s.posePairing?.mode==='unavailable'?s.posePairing.reason:health&&!health.valid?health.reason:'';
  const pp=s.posePairing||{},scale=pp.metricScale?` · COLMAP metric scale ×${pp.metricScale.toFixed(3)} from depth overlap`:pp.scaleNote?` · COLMAP unscaled (${pp.scaleNote})`:'';
  poseNote=n>1?`pose path · ${n} poses${scale}`:unavailable?`no usable poses — ${unavailable}`:'';
  bag.p.dataset.poseNote=poseNote;bag.status.title=[bag.status.title,poseNote].filter(Boolean).join(' · ');
}
// Accumulation controls: explicit Start/Pause/Resume + Clear, budget and voxel
// choices, and one honest progress line. Reuses the existing option-row look.
const accumBar=node('div','viewer-splat-options');accumBar.id='slam-accumulation';accumBar.style.flexWrap='wrap';accumBar.setAttribute('aria-label','Point cloud accumulation');
const accStart=button('Accumulate','Accumulate posed depth frames into a persistent world cloud'),accClear=button('Clear','Clear the accumulated cloud');
const budgetSelect=node('select'),voxelSelect=node('select');budgetSelect.setAttribute('aria-label','Accumulation point budget');voxelSelect.setAttribute('aria-label','Accumulation voxel size');
for(const b of ACCUM_BUDGETS)budgetSelect.append(new Option(`${b/1000}k pts`,String(b)));for(const v of ACCUM_VOXELS)voxelSelect.append(new Option(`${v*100} cm`,String(v)));
budgetSelect.value=String(accumPrefs.budget);voxelSelect.value=String(accumPrefs.voxel);
const accLabel=node('span','viewer-accum-label','Not accumulating');accLabel.style.cssText='flex-basis:100%;font-size:10px;line-height:1.5;color:#aebdce';accLabel.setAttribute('role','status');
accumBar.append(budgetSelect,voxelSelect,accStart,accClear,accLabel);
const splat=pane('LICHTFELD · SUPERSPLAT','splat-viewer-pane');
const select=node('select');select.setAttribute('aria-label','LichtFeld result');const refresh=button('↻','Refresh training results'),load=button('View'),unload=button('Unload');unload.hidden=true;splat.actions.append(refresh);
const options=node('div','viewer-splat-options');options.append(select,load,unload);splat.body.append(options);
const splatEmpty=node('div','viewer-empty','Verified LichtFeld results appear here for the selected recording.'),host=node('div','viewer-splat-host');splat.body.append(splatEmpty,host);
const resize=node('div','viewer-rail-resize');resize.tabIndex=0;resize.setAttribute('role','separator');resize.setAttribute('aria-label','Resize viewer rail');resize.setAttribute('aria-orientation','vertical');rail.append(resize);document.body.append(rail);

function layout(save=false){
  state=railLayout(state,innerWidth);rail.hidden=state.hidden;
  const reserve=state.hidden?0:state.width+8;
  document.body.style.setProperty('--studio-viewer-width',`${state.width}px`);
  document.body.style.setProperty('--studio-viewer-reserved',`${reserve}px`);
  open.setAttribute('aria-pressed',String(!state.hidden));
  resize.setAttribute('aria-valuenow',String(Math.round(state.width)));resize.setAttribute('aria-valuemin','260');resize.setAttribute('aria-valuemax','720');
  if(save)try{localStorage.setItem(STORAGE,JSON.stringify(state));}catch{}
  document.dispatchEvent(new CustomEvent('studio-viewer-layout'));
}
hide.onclick=()=>{state.hidden=true;layout(true)};open.onclick=()=>{state.hidden=!state.hidden;layout(true)};
function drag(handle,axis,apply){let start=null;
  handle.onpointerdown=e=>{if(e.button!==0)return;e.preventDefault();start={x:e.clientX,y:e.clientY,width:state.width,split:state.split};handle.setPointerCapture(e.pointerId);document.body.classList.add('viewer-resizing')};
  handle.onpointermove=e=>{if(!start)return;apply(start,e);layout()};
  const done=()=>{if(!start)return;start=null;document.body.classList.remove('viewer-resizing');layout(true)};
  handle.onpointerup=done;handle.onpointercancel=done;handle.onlostpointercapture=done;
  handle.onkeydown=e=>{const d=['ArrowLeft','ArrowUp'].includes(e.key)?-1:['ArrowRight','ArrowDown'].includes(e.key)?1:0;if(!d)return;e.preventDefault();if(axis==='width')state.width-=d*20;else state.split+=d*.03;layout(true)};
  handle.ondblclick=()=>{state[axis]=axis==='width'?360:.52;layout(true)};
}
drag(resize,'width',(s,e)=>state.width=s.width+s.x-e.clientX);
window.addEventListener('resize',()=>layout());
const status=(pane,text,state='idle')=>{pane.status.textContent=text;pane.dot.dataset.state=state;};
// The accum buffer is sized to the largest selectable budget so addToAccum
// never truncates silently; the accumulator enforces the chosen budget.
async function getRenderer(){return renderer||(renderPromise||=mountPointCloudRenderer(canvas,{mode:'world',livePoints:16000,maxPoints:Math.max(...ACCUM_BUDGETS),idleSpin:false,inspectStyle:false}).then(r=>{r.setAccumBlending('normal');r.setLivePointSize(.012);r.setAccumPointSize(.008);return renderer=r;}));}
function stopOverview(){overviewGate.cancel();overviewRunning=false;cancel.hidden=true;overview.disabled=false;}
function accumLabel(){
  const s=accum?.state;accLabel.textContent=accumulationSummary(s,slam?.posePairing);
  accStart.textContent=s?.running?(s.paused?'Resume':'Pause'):'Accumulate';
  accStart.disabled=slam?.posePairing?.mode==='unavailable';accStart.title=slam?.posePairing?.mode==='unavailable'?'Accumulation refused: '+slam.posePairing.reason:slam?'Accumulate posed depth frames into a persistent world cloud':'Opens Viewers → 3D SLAM preview to load the recording, then accumulates';
  accClear.disabled=!s||(!s.frames&&!s.running);budgetSelect.disabled=voxelSelect.disabled=!!s?.running;
}
function dropAccumulation(){const a=accum;accum=null;overviewShown=false;if(a)void a.cancel();renderer?.resetAccum();accumLabel();}
function clearBag(){frameRevision++;stopOverview();dropAccumulation();slam?.dispose();slam=null;currentPoints=[];currentIndex=-1;renderer?.setPoints([]);renderer?.setTrajectory([]);poseNote='';canvas.hidden=true;empty.hidden=false;accumLabel();}
async function ensureAccumulation(){
  if(accum)return accum;const s=slam,r=await getRenderer();if(s!==slam)throw Error('Recording changed');
  if(overviewShown){r.resetAccum();overviewShown=false;}
  const a=createAccumulation(s,{...accumPrefs,onProgress:()=>{if(accum===a)accumLabel()},onFrame:(added,f)=>{
    if(accum!==a)return;canvas.hidden=false;empty.hidden=true;r.setMode('world');r.addToAccum(added);
    r.setCameraMarker({position:[f.pose.tx,f.pose.ty,f.pose.tz],quaternion:[f.pose.qw,f.pose.qx,f.pose.qy,f.pose.qz]});
    if(a.state.posed===1)r.frameView(a.bounds());
  }});
  return accum=a;
}
accStart.onclick=async()=>{
  if(!slam){if(!latest){accLabel.textContent='Select a recording first';return}accLabel.textContent='Loading the 3D SLAM source in Viewers…';sections.open('viewers');await loading;if(!slam){accumLabel();return}}
  if(accum?.state.running){accum.state.paused?accum.resume():accum.pause();accumLabel();return}
  let a;try{a=await ensureAccumulation()}catch(e){status(bag,e.message,'error');accumLabel();return}
  stopOverview();const from=a.state.frames?a.state.position:Math.max(0,a.sequence.indexOf(currentIndex));
  const s=slam;status(bag,'Accumulating recorded-pose frames…','processing');accumLabel();
  await a.start(from);if(accum!==a||s!==slam)return;
  const st=a.state,mode=s.posePairing.mode;
  if(st.error)status(bag,'Accumulation failed · '+st.error,'error');
  else if(st.done&&!st.posed)status(bag,'No frame had a usable recorded pose; nothing was accumulated','error');
  else status(bag,`${st.cancelled?'Accumulation stopped':'Accumulated'} · ${st.posed} posed frames · ${st.points.toLocaleString()} points · ${mode==='native-ordinal'?'lockstep poses':mode==='native-timestamp'?`clock-paired poses ±${s.posePairing.windowMs} ms`:mode==='colmap'?(s.posePairing.metricTrack?`${s.posePairing.metricTrack==='optimized'?'optimised (loop closure)':'refined (ICP)'} metric poses`:'COLMAP poses'):mode==='vio'||mode==='ipad'?'recorded poses':'timestamp poses'}${s.depthMode==='grounded'?' · metric enhanced depth':''}${poseNote?' · '+poseNote:''}`,st.posed?'ready':'idle');
  bag.status.title=`${st.skipped} frames skipped without a pose · ${st.dropped} points dropped at the ${st.budget.toLocaleString()} budget · ${st.duplicates} voxel duplicates`;
  accumLabel();
};
accClear.onclick=async()=>{const a=accum;if(!a)return;await a.clear();if(accum!==a)return;renderer?.resetAccum();if(!currentPoints.length){canvas.hidden=true;empty.hidden=false}accumLabel();status(bag,'Accumulated cloud cleared',currentPoints.length?'ready':'idle');};
for(const select of [budgetSelect,voxelSelect])select.onchange=()=>{accumPrefs=accumulationOptions({budget:budgetSelect.value,voxel:voxelSelect.value});try{localStorage.setItem(ACCUM_STORAGE,JSON.stringify(accumPrefs))}catch{}
  if(accum){dropAccumulation();status(bag,'Accumulation options changed · cloud cleared',currentPoints.length?'ready':'idle')}};
const drawQueued=latestFrameQueue(async({timeMs,fitView,own,s})=>{
  if(!s||s!==slam||own!==frameRevision)return;
  try{
    const index=Number.isFinite(timeMs)?s.atTime(timeMs):0;
    const f=await s.frame(index);if(own!==frameRevision||s!==slam)return;
    const points=f.viewer.pointsForRenderer(0,{world:!!f.pose,colorSource:f.hasColor?'rgb':'heatmap',maxPoints:12000,...pointCloudDepthOptions()});
    if(!points.length)throw Error('The selected frame contains no valid measured depth');
    canvas.hidden=false;empty.hidden=true;const r=await getRenderer();if(own!==frameRevision)return;
    r.setMode('world');r.setPoints(points);
    if(f.pose)r.setCameraMarker({position:[f.pose.tx,f.pose.ty,f.pose.tz],quaternion:[f.pose.qw,f.pose.qx,f.pose.qy,f.pose.qz]});
    currentPoints=points;currentIndex=f.index;if(fitView)r.frameView(pointBounds(points));
    // An armed accumulation (started once, not cleared) follows the playhead.
    if(accum&&!accum.state.running&&s===slam)accum.addFrame(f);
    status(bag,`${f.pose?(f.pose.interpolated?'Pose (interpolated)':s.poseMode==='colmap'?'COLMAP pose':'Recorded poses'):'Camera frame · no usable pose'} · ${index+1}/${s.count} · ${points.length.toLocaleString()} points · ${f.hasColor?'RGB':'depth colors'}${s.depthMode==='grounded'?' · metric enhanced depth':''}${!f.pose&&poseNote?' · '+poseNote:''}`,'ready');
    bag.status.title=f.pose?'Recorded pose used for this frame':s.posePairing?.reason||'No pose within the matching timestamp window';
  }catch(e){if(own!==frameRevision)return;renderer?.setPoints([]);currentPoints=[];currentIndex=-1;
    // A single bad frame must not discard an accumulated world cloud.
    if(!accum?.state.points){renderer?.resetAccum();canvas.hidden=true;empty.hidden=false;empty.textContent=e.message;}
    status(bag,'Preview unavailable · '+e.message,'error');}
});
function drawFrame(timeMs,{fitView=false}={}){stopOverview();const own=++frameRevision;return drawQueued({timeMs,fitView,own,s:slam});}
// Fit frames the bulk of the map (2nd–98th percentile per axis) so a few far depth outliers do not
// shrink the cloud to a dot; falls back to the full bounds for tiny clouds.
function robustAccumBounds(){const a=accum?.accumulator;if(!a?.count)return null;const n=a.count,step=Math.max(1,Math.floor(n/20000)),ax=[[],[],[]];
  for(let i=0;i<n;i+=step)for(let k=0;k<3;k++)ax[k].push(a.positions[i*3+k]);if(ax[0].length<50)return accum.bounds();
  const q=(v,f)=>v[Math.min(v.length-1,Math.max(0,Math.round(f*(v.length-1))))],min=[],max=[];for(let k=0;k<3;k++){ax[k].sort((x,y)=>x-y);min.push(q(ax[k],.02));max.push(q(ax[k],.98))}
  const center=min.map((v,i)=>(v+max[i])/2);return {min,max,center,radius:Math.max(.05,Math.hypot(...max.map((v,i)=>(v-min[i])/2)))}}
fit.onclick=()=>renderer?.frameView(robustAccumBounds()||accum?.bounds()||pointBounds(currentPoints));
cancel.onclick=()=>{stopOverview();status(bag,'Overview stopped; current sampled geometry retained',currentPoints.length?'ready':'idle')};
overview.onclick=async()=>{
  if(!slam||overviewRunning)return;const s=slam,owns=overviewGate.begin();frameRevision++;overviewRunning=true;cancel.hidden=false;overview.disabled=true;const points=[];
  // The overview replaces the accumulation layer; drop any world cloud first
  // so the renderer never shows a mix the counters do not describe.
  dropAccumulation();overviewShown=true;
  try{for(let i=0;i<Math.min(24,s.count);i++){
    if(!owns())break;
    const f=await s.frame(Math.round(i*(s.count-1)/Math.max(1,Math.min(24,s.count)-1)));if(!owns())break;
    if(!f.pose)throw Error('No valid recorded poses for an overview. Use the camera-frame preview or recover poses first.');
    points.push(...f.viewer.pointsForRenderer(0,{world:true,colorSource:f.hasColor?'rgb':'heatmap',maxPoints:5500,...pointCloudDepthOptions()}));
    const r=await getRenderer();if(!owns())break;canvas.hidden=false;empty.hidden=true;r.setWorldFrame([],points,null);currentPoints=points;r.frameView(pointBounds(points));
    status(bag,`Building overview · ${i+1}/${Math.min(24,s.count)} frames`,'processing');
  }if(owns())status(bag,`Sampled recorded-pose overview · ${points.length.toLocaleString()} points`,'ready');
  }catch(e){if(owns())status(bag,e.message,'error')}
  finally{if(owns()){overviewRunning=false;cancel.hidden=true;overview.disabled=false}}
};
function unloadSplat(){selectedSplat='';renderedSplat=false;host.replaceChildren();unload.hidden=true;splatEmpty.hidden=false;}
function clearSplat(){refreshGate.cancel();unloadSplat();choices=[];select.replaceChildren(new Option('No result loaded',''));select.disabled=load.disabled=true;}
function viewSplat(){const c=choices.find(c=>c.id===select.value);if(!c)return;selectedSplat=c.id;renderedSplat=false;host.replaceChildren();
  const iframe=node('iframe');iframe.title='SuperSplat · LichtFeld Gaussian result';iframe.src=c.url;iframe.allow='fullscreen';iframe.setAttribute('allowfullscreen','');host.append(iframe);splatEmpty.hidden=true;unload.hidden=false;
  status(splat,c.experimental?'Apple GPU experimental artifact · drag to orbit':'CUDA training artifact · drag to orbit','processing');
  iframe.onload=()=>{if(iframe.isConnected&&splat.dot.dataset.state==='processing')status(splat,'SuperSplat loaded · preparing Gaussian render…','processing')};
}
window.addEventListener('message',e=>{
  const frame=host.querySelector('iframe');if(!frame||e.origin!==location.origin||e.source!==frame.contentWindow||e.data?.type!=='studio-splat-state')return;
  const c=choices.find(c=>c.id===selectedSplat);if(!c)return;
  if(e.data.state==='rendered'){renderedSplat=true;status(splat,c.experimental?'SuperSplat · Apple GPU experimental preview':'SuperSplat · CUDA result','ready')}
  else if(e.data.state==='error'){renderedSplat=false;status(splat,'Splat unavailable · '+(e.data.message||'Renderer failed'),'error')}
});
load.onclick=viewSplat;select.onchange=viewSplat;unload.onclick=()=>{unloadSplat();status(splat,'Viewer unloaded; choose a result to reopen')};
let splatFor=null;
async function refreshSplat(){const c=latest?.capture,owns=refreshGate.begin();if(!c)return;splatFor=c.id;status(splat,'Finding this recording’s results…','processing');
  try{const {runs}=await request('/api/lichtfeld?id='+encodeURIComponent(c.id));
    if(!owns())return;
    const results=await Promise.all((runs||[]).map(r=>request('/api/lichtfeld/apple/jobs?runId='+encodeURIComponent(r.id))));
    if(!owns())return;
    const next=splatChoices(runs,results.flatMap(r=>Array.isArray(r)?r:[]));
    const removed=!!selectedSplat&&!next.some(c=>c.id===selectedSplat&&c.url===choices.find(v=>v.id===selectedSplat)?.url);
    if(removed)unloadSplat();
    choices=next;
    select.replaceChildren(...choices.map(c=>new Option(c.label,c.id)));select.disabled=load.disabled=!choices.length;
    if(!choices.length){select.append(new Option('No trained result for this recording',''));status(splat,removed?'Previously loaded artifact is no longer verified':'Run LichtFeld from this recording’s reconstruction node',removed?'error':'idle');return;}
    if(selectedSplat&&choices.some(c=>c.id===selectedSplat))select.value=selectedSplat;
    status(splat,removed?'Previous artifact is no longer verified · choose another result':selectedSplat?'Results refreshed · displayed artifact retained':`${choices.length} verified result${choices.length===1?'':'s'} · select View to load`,removed?'error':selectedSplat?(renderedSplat?'ready':'processing'):'idle');
  }catch(e){if(owns())status(splat,'Result refresh failed · '+e.message,'error')}
}
refresh.onclick=refreshSplat;
async function selectCapture(detail,{force=false}={}){
  const c=detail?.capture;if(!c?.id)return;
  // Advanced SLAM viewer: three resolved feeds (grounded/topic depth, COLMAP/iPad/fused pose,
  // rgb/thermal colour). The advanced source matches createSlamSource()'s shape, so the renderer,
  // accumulation, splat panel and playhead paths below are unchanged.
  if(detail.depth||detail.pose||detail.color){
    const key=JSON.stringify({d:detail.depth,p:detail.pose,co:detail.color});
    if(!force&&selection?.advancedKey===key)return;
    const captureChanged=c.id!==capture?.id;selection={captureId:c.id,advanced:true,advancedKey:key};
    capture=c;source=null;generation++;const g=generation;clearBag();name.textContent=c.name;name.title=c.source||c.name;
    empty.textContent='Opening depth, pose and colour feeds…';status(bag,'Resolving advanced SLAM inputs…','processing');
    try{const next=await createAdvancedSlamSource(detail);if(g!==generation){next.dispose();return;}slam=next;accumLabel();void applyPoseOverlay(next);
      status(bag,`Advanced SLAM · depth ${next.depthMode||'topic'} · pose ${next.poseMode||'none'}`,'processing');
      await drawFrame(latestTime?.captureId===c.id?latestTime.timeMs:null,{fitView:true});}
    catch(e){if(g!==generation)return;empty.textContent=e.message;status(bag,'No advanced SLAM geometry · '+e.message,'error');accumLabel();}
    return;
  }
  const nextSource=detail.source||(c.id===capture?.id?source:null);
  let topic=detail.topic||'';try{if(nextSource)topic=previewChannels(nextSource,topic).depth.topic}catch{}
  const nextSelection={captureId:c.id,topic,source:nextSource};
  if(samePreviewSelection(selection,nextSelection)&&!force)return;
  const captureChanged=c.id!==capture?.id;selection=nextSelection;
  capture=c;source=nextSource;generation++;const g=generation;clearBag();name.textContent=c.name;name.title=c.source||c.name;
  empty.textContent='Opening indexed depth and calibration…';status(bag,'Reading recording index…','processing');
  try{const next=await createSlamSource(c,{source,topic:detail.topic});if(g!==generation){next.dispose();return;}slam=next;accumLabel();void applyPoseOverlay(next);await drawFrame(latestTime?.captureId===c.id?latestTime.timeMs:null,{fitView:true});}
  catch(e){if(g!==generation)return;empty.textContent=e.message;status(bag,'No SLAM geometry available','error');accumLabel();}
}
// Toggleable loads: the 3D SLAM source (index + frame decoding) loads only while Viewers is open,
// and LichtFeld results (GET /api/lichtfeld…) only while Reconstruction & LichtFeld is open.
let latest=null,forced=null,loading=Promise.resolve();
const viewersOpen=()=>sections.isOpen('viewers'),reconOpen=()=>sections.isOpen('reconstruction');
function loadViewer(detail,options){loading=selectCapture(detail,options).catch(()=>{});return loading}
document.addEventListener('studio-recording-selected',e=>{
  const d=e.detail;if(!d?.capture?.id)return;const changed=d.capture.id!==latest?.capture?.id;latest=d;name.textContent=d.capture.name;name.title=d.capture.source||d.capture.name;
  if(changed){clearSplat();splatFor=null;status(splat,reconOpen()?'Finding this recording’s results…':'Open to load this recording’s LichtFeld results');if(reconOpen())void refreshSplat()}
  if(viewersOpen())void loadViewer(d);
  else if(changed){generation++;capture=null;selection=null;source=null;clearBag();empty.textContent='Import a recording or connect its depth topic to a SLAM preview node.';status(bag,'Open Viewers to load the 3D SLAM preview')}
});
document.addEventListener('studio-slam-preview',e=>{state.hidden=false;layout(true);if(paneState['bag-viewer-pane']?.folded)paneAction({type:'fold',id:'bag-viewer-pane'});forced=e.detail;sections.open('viewers');forced=null;void loadViewer(e.detail,{force:true})});
document.addEventListener('studio-workspace-open',e=>{state.hidden=false;layout(true);sections.open(e.detail?.section||'viewers')});
document.addEventListener('studio-playhead',e=>{latestTime=e.detail;if(viewersOpen()&&capture?.id===e.detail?.captureId)void drawFrame(e.detail.timeMs)});
document.addEventListener('studio-recording-cleared',()=>{generation++;latest=null;capture=null;selection=null;source=null;clearBag();clearSplat();splatFor=null;name.textContent='No recording selected';empty.textContent='Import a recording or connect its depth topic to a SLAM preview node.';status(bag,'Select a recording in the workspace');status(splat,'Select a recording in the workspace')});
mountRecordingWorkspace(sections,{
  viewers:{mount:host=>host.append(bag.p),onOpen:()=>{if(!forced&&latest)void loadViewer(latest)},onClose:()=>{stopOverview()}},
  reconstruction:{mountAccumulation:host=>host.append(accumBar),mountResults:host=>host.append(splat.p),refreshResults:()=>refreshSplat(),onOpen:()=>{if(latest&&splatFor!==latest.capture.id)void refreshSplat()}},
});
// Capture phase on window: Esc restores even when a control inside the pane has focus.
window.addEventListener('keydown',e=>{if(e.key==='Escape'&&Object.values(paneState).some(s=>s.expanded))paneAction({type:'escape'})},true);
layout();clearSplat();
if(window.studioRecordingSelection){latest=window.studioRecordingSelection;name.textContent=latest.capture?.name||name.textContent}
// Studio sketch page (studio-sketch.js) borrows the 3D pane + accumulation bar while its SLAM node is selected.
window.studioViewerRail={bagPane:bag.p,accumulation:accumBar,get posePairing(){return slam?.posePairing||null},
  // The Studio page calls these when it moves the pane or switches node / page.
  restorePanes:()=>{if(Object.values(paneState).some(s=>s.expanded))paneAction({type:'reset'})},settlePanes};
