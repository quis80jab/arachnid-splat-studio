import {mountPointCloudRenderer} from './reused/pc-renderer.js';
import {createSlamSource,pointBounds,previewChannels} from './slam-preview-data.js';
import {railLayout,splatChoices,revisionGate,samePreviewSelection,latestFrameQueue} from './viewer-rail-state.js';

const STORAGE='studio-viewer-rail-v1';
const node=(tag,cls,text)=>{const n=document.createElement(tag);if(cls)n.className=cls;if(text)n.textContent=text;return n;};
const button=(text,title)=>{const n=node('button','small-btn',text);n.type='button';n.title=title||text;return n;};
const request=async url=>{const r=await fetch(url);const d=await r.json();if(!r.ok)throw Error(d.error||`HTTP ${r.status}`);return d;};
let preferences;try{preferences=JSON.parse(localStorage.getItem(STORAGE)||'{}');}catch{preferences={};}
let state=railLayout(preferences,innerWidth),capture=null,source=null,generation=0,frameRevision=0,renderer=null,renderPromise=null,slam=null,currentPoints=[],latestTime=null,selectedSplat='',choices=[],overviewRunning=false;
let selection=null,renderedSplat=false;
const overviewGate=revisionGate(),refreshGate=revisionGate();
const rail=node('aside','viewer-rail');rail.id='viewer-rail';rail.setAttribute('aria-label','Recording and splat viewers');
const railHead=node('header','viewer-rail-head');railHead.append(node('strong','','VIEWERS'));
const name=node('span','viewer-capture-name','No recording selected'),hide=button('Hide','Hide viewer rail');railHead.append(name,hide);rail.append(railHead);
const open=button('Viewers','Show or hide the right viewer rail');open.id='viewer-rail-toggle';document.querySelector('#layout').before(open);
function pane(title,id){
  const p=node('section','viewer-rail-pane');p.id=id;
  const h=node('header','viewer-pane-head'),titleNode=node('strong','',title),dot=node('span','viewer-state-dot');dot.dataset.state='idle';
  const actions=node('div','viewer-pane-actions'),expand=button('⤢',`Expand ${title}`),collapse=button('−',`Collapse ${title}`);
  expand.setAttribute('aria-label',expand.title);collapse.setAttribute('aria-label',collapse.title);
  h.append(dot,titleNode,actions,expand,collapse);p.append(h);
  expand.onclick=()=>{p.classList.toggle('viewer-expanded');expand.textContent=p.classList.contains('viewer-expanded')?'↙':'⤢';expand.setAttribute('aria-expanded',String(p.classList.contains('viewer-expanded')));};
  collapse.onclick=()=>{p.classList.toggle('viewer-collapsed');collapse.textContent=p.classList.contains('viewer-collapsed')?'+':'−';collapse.setAttribute('aria-expanded',String(!p.classList.contains('viewer-collapsed')));};
  const body=node('div','viewer-pane-body'),status=node('div','viewer-pane-status','Select a recording in the workspace');status.setAttribute('role','status');p.append(body,status);rail.append(p);
  return {p,body,status,actions,dot,expand};
}
const bag=pane('BAG · SLAM','bag-viewer-pane');
const canvas=node('canvas');canvas.id='slam-preview-canvas';canvas.setAttribute('aria-label','ARACHNID bag point cloud. Drag to orbit, scroll to zoom.');canvas.hidden=true;
const empty=node('div','viewer-empty','Import a recording or connect its depth topic to a SLAM preview node.');bag.body.append(canvas,empty);
const fit=button('Fit'),overview=button('Overview','Sample up to 24 recorded posed frames'),cancel=button('Stop');cancel.hidden=true;bag.actions.append(fit,overview,cancel);
const split=node('div','viewer-rail-split');split.tabIndex=0;split.setAttribute('role','separator');split.setAttribute('aria-label','Resize bag and splat viewers');split.setAttribute('aria-orientation','horizontal');rail.append(split);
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
  rail.style.setProperty('--viewer-split',`${state.split*100}%`);
  open.setAttribute('aria-pressed',String(!state.hidden));
  resize.setAttribute('aria-valuenow',String(Math.round(state.width)));resize.setAttribute('aria-valuemin','260');resize.setAttribute('aria-valuemax','720');
  split.setAttribute('aria-valuenow',String(Math.round(state.split*100)));split.setAttribute('aria-valuemin','25');split.setAttribute('aria-valuemax','75');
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
drag(resize,'width',(s,e)=>state.width=s.width+s.x-e.clientX);drag(split,'split',(s,e)=>state.split=s.split+(e.clientY-s.y)/Math.max(200,rail.clientHeight-40));
window.addEventListener('resize',()=>layout());
const status=(pane,text,state='idle')=>{pane.status.textContent=text;pane.dot.dataset.state=state;};
async function getRenderer(){return renderer||(renderPromise||=mountPointCloudRenderer(canvas,{mode:'world',livePoints:16000,maxPoints:180000,idleSpin:false,inspectStyle:false}).then(r=>{r.setAccumBlending('normal');r.setLivePointSize(.012);r.setAccumPointSize(.008);return renderer=r;}));}
function stopOverview(){overviewGate.cancel();overviewRunning=false;cancel.hidden=true;overview.disabled=false;}
function clearBag(){frameRevision++;stopOverview();slam?.dispose();slam=null;currentPoints=[];renderer?.setPoints([]);renderer?.resetAccum();canvas.hidden=true;empty.hidden=false;}
const drawQueued=latestFrameQueue(async({timeMs,fitView,own,s})=>{
  if(!s||s!==slam||own!==frameRevision)return;
  try{
    const index=Number.isFinite(timeMs)?s.atTime(timeMs):0;
    const f=await s.frame(index);if(own!==frameRevision||s!==slam)return;
    const points=f.viewer.pointsForRenderer(0,{world:!!f.pose,colorSource:f.hasColor?'rgb':'heatmap',maxPoints:12000});
    if(!points.length)throw Error('The selected frame contains no valid measured depth');
    canvas.hidden=false;empty.hidden=true;const r=await getRenderer();if(own!==frameRevision)return;
    r.setMode('world');r.setPoints(points);
    if(f.pose)r.setCameraMarker({position:[f.pose.tx,f.pose.ty,f.pose.tz],quaternion:[f.pose.qw,f.pose.qx,f.pose.qy,f.pose.qz]});
    currentPoints=points;if(fitView)r.frameView(pointBounds(points));
    status(bag,`${f.pose?'Recorded poses':'Camera frame · no usable pose'} · ${index+1}/${s.count} · ${points.length.toLocaleString()} points · ${f.hasColor?'RGB':'depth colors'}`,'ready');
    bag.status.title=f.pose?'Recorded pose used for this frame':s.posePairing?.reason||'No pose within the matching timestamp window';
  }catch(e){if(own!==frameRevision)return;renderer?.setPoints([]);renderer?.resetAccum();canvas.hidden=true;empty.hidden=false;empty.textContent=e.message;status(bag,'Preview unavailable','error');}
});
function drawFrame(timeMs,{fitView=false}={}){stopOverview();const own=++frameRevision;return drawQueued({timeMs,fitView,own,s:slam});}
fit.onclick=()=>renderer?.frameView(pointBounds(currentPoints));
cancel.onclick=()=>{stopOverview();status(bag,'Overview stopped; current sampled geometry retained',currentPoints.length?'ready':'idle')};
overview.onclick=async()=>{
  if(!slam||overviewRunning)return;const s=slam,owns=overviewGate.begin();frameRevision++;overviewRunning=true;cancel.hidden=false;overview.disabled=true;const points=[];
  try{for(let i=0;i<Math.min(24,s.count);i++){
    if(!owns())break;
    const f=await s.frame(Math.round(i*(s.count-1)/Math.max(1,Math.min(24,s.count)-1)));if(!owns())break;
    if(!f.pose)throw Error('No valid recorded poses for an overview. Use the camera-frame preview or recover poses first.');
    points.push(...f.viewer.pointsForRenderer(0,{world:true,colorSource:f.hasColor?'rgb':'heatmap',maxPoints:5500}));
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
async function refreshSplat(){const c=capture,owns=refreshGate.begin();if(!c)return;status(splat,'Finding this recording’s results…','processing');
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
  const nextSource=detail.source||(c.id===capture?.id?source:null);
  let topic=detail.topic||'';try{if(nextSource)topic=previewChannels(nextSource,topic).depth.topic}catch{}
  const nextSelection={captureId:c.id,topic,source:nextSource};
  if(samePreviewSelection(selection,nextSelection)&&!force)return;
  const captureChanged=c.id!==capture?.id;selection=nextSelection;
  capture=c;source=nextSource;generation++;const g=generation;clearBag();if(captureChanged)clearSplat();name.textContent=c.name;name.title=c.source||c.name;
  empty.textContent='Opening indexed depth and calibration…';status(bag,'Reading recording index…','processing');if(captureChanged)void refreshSplat();
  try{const next=await createSlamSource(c,{source,topic:detail.topic});if(g!==generation){next.dispose();return;}slam=next;await drawFrame(latestTime?.captureId===c.id?latestTime.timeMs:null,{fitView:true});}
  catch(e){if(g!==generation)return;empty.textContent=e.message;status(bag,'No SLAM geometry available','error');}
}
document.addEventListener('studio-recording-selected',e=>void selectCapture(e.detail));
document.addEventListener('studio-slam-preview',e=>{state.hidden=false;bag.p.classList.remove('viewer-collapsed');layout(true);void selectCapture(e.detail,{force:true})});
document.addEventListener('studio-playhead',e=>{latestTime=e.detail;if(capture?.id===e.detail?.captureId)void drawFrame(e.detail.timeMs)});
document.addEventListener('studio-recording-cleared',()=>{generation++;capture=null;selection=null;source=null;clearBag();clearSplat();name.textContent='No recording selected';empty.textContent='Import a recording or connect its depth topic to a SLAM preview node.';status(bag,'Select a recording in the workspace');status(splat,'Select a recording in the workspace')});
document.addEventListener('keydown',e=>{if(e.key==='Escape')for(const pane of [bag,splat]){pane.p.classList.remove('viewer-expanded');pane.expand.textContent='⤢';pane.expand.setAttribute('aria-expanded','false')}});
layout();clearSplat();
if(window.studioRecordingSelection)void selectCapture(window.studioRecordingSelection);
