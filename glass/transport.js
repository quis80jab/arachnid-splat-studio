import {modelPreviewFrame,modelPreviewTarget,runStageLabel,localRunPercent} from './model-node-state.js';
import {indexedMessage,decodeMessage,recordingTrack,nearestTimelineIndex,timelineBounds,savedPair,playbackStep} from './review-data.js';
import {frameReadout,summaryModelLine,summaryFramePaths} from './reused/segment-summary.js';
import {mountPoseMap} from './pose-map.js';
import {mountModelUpload} from './segmentation-models-ui.js';
import {createFrameRunner,inferenceSpec,resultCaption} from './segmentation-frame-ui.js';
import {decodePreviewPixels} from './preview-pixels.js';
import {renderThermalPreview,thermalCaption} from './thermal-preview.js';
import {topicEntriesForView} from './workspace-imports.js';
import {paintDepth,renderDepthLegend,depthValuesFromMessage,float32Depth,onDepthRangeChange,clearDepthRange} from './depth-colormap.js';

const bar=document.createElement('section');bar.id='transport';bar.className='glass';
bar.innerHTML=`<div id="dock-resize" role="separator" aria-label="Resize review dock" aria-orientation="horizontal" tabindex="0"></div>
 <div class="transport-row dock-heading"><span class="status-dot" id="review-dot"></span>
 <select aria-label="Recording in view" id="recording-choice"><option>No recording selected</option></select>
 <select aria-label="Review source" id="review-source"><option value="mcap">Recording frames</option><option value="saved">Saved segmentation run</option></select>
 <select aria-label="Topic in view" id="topic-choice"></select><span class="grow"></span>
 <button id="model-choice" class="btn">Segmentation · None ⌄</button><button id="run-frame" class="btn primary" disabled>Run frame</button><button id="cancel-frame" class="btn" hidden>Cancel frame</button><button id="dock-collapse" class="btn" aria-expanded="true">Collapse</button></div>
 <div class="review-grid">
  <section class="frame-well" aria-label="Pre-operation frame"><div class="well-heading"><b>PRE <span>Original frame</span></b><button class="small-btn" data-expand="pre" aria-label="Expand pre-operation frame">↗</button></div><div class="frame-surface"><canvas id="pre-canvas" hidden></canvas><p id="pre-empty">Select a topic</p><pre id="pre-data" hidden></pre></div><div id="pre-caption" class="frame-caption">—</div></section>
  <section class="frame-well" aria-label="Post-operation frame"><div class="well-heading"><b>POST <span>Model result</span></b><button class="small-btn" data-expand="post" aria-label="Expand post-operation frame">↗</button></div><div class="frame-surface"><canvas id="post-canvas" hidden></canvas><p id="post-empty">No operation has run on this frame</p></div><div id="post-caption" class="frame-caption">Awaiting a result</div></section>
  <section class="timeline-panel" aria-label="Frame transport and markers"><div class="transport-row"><b id="frame-label">No frame</b><span id="decode-state" role="status"></span></div>
  <div class="time-labels"><span id="frame-time">00:00.000</span><small id="timeline-context">Recording timeline</small></div>
  <input id="scrub" aria-label="Frame scrubber" type="range" min="0" value="0" disabled>
  <div id="nn-run-bar" hidden role="group" aria-label="NN run progress"><div class="nn-run-row"><b id="nn-run-title">NN</b><span id="nn-run-stage" role="status"></span><span id="nn-run-pct"></span><button class="small-btn" id="nn-run-open" hidden title="Open the full-res output MCAP as its own recording and play it">Open full-res result</button><button class="small-btn" id="nn-run-cancel">Cancel</button><button class="small-btn" id="nn-run-dismiss" aria-label="Hide NN run progress">×</button></div><div class="nn-run-track"><div id="nn-run-fill"></div></div><canvas id="nn-run-coverage" height="12" aria-label="Frames processed on the recording timeline"></canvas><small id="nn-run-note"></small></div>
  <div class="transport-row playback"><button id="previous" class="btn" aria-label="Previous frame">‹</button><button id="play" class="btn">Play</button><button id="next" class="btn" aria-label="Next frame">›</button><button id="mark" class="btn">＋ Marker</button><button id="locate-frame" class="small-btn">Locate on map ↗</button></div>
  <form id="marker-form" hidden><input id="marker-name" aria-label="Marker name" placeholder="What needs a closer look?" maxlength="80"><button class="btn">Save</button><button type="button" class="small-btn" id="marker-cancel">×</button></form>
  <div id="markers" aria-label="Saved frame markers"></div><small id="review-note">Scrub to review · M to mark a frame</small></section>
 </div>`;
document.body.append(bar);
// Playback spans the workspace; the bottom dock is reserved for visual review.
const rail=bar.querySelector('.timeline-panel');rail.id='playback-rail';rail.classList.add('glass');document.body.append(rail);
const mapDock=document.createElement('section');mapDock.className='map-well';mapDock.innerHTML='<div class="well-heading"><b>POSE <span>Synchronized map</span></b><button id="map-expand" class="small-btn" aria-label="Expand pose map">↗</button></div>';
bar.querySelector('.review-grid').append(mapDock);
const mapHost=document.createElement('section');mapHost.id='pose-map';mapHost.className='glass docked';mapHost.setAttribute('aria-label','2D and 3D pose map');mapDock.append(mapHost);
const viewToggle=document.createElement('div');viewToggle.className='segmented workspace-mode';viewToggle.innerHTML='<button id="flow-tab" aria-pressed="true">Flow</button><button id="map-tab" aria-pressed="false">Map</button>';
document.querySelector('header').insertBefore(viewToggle,document.querySelector('header .grow'));
const dialog=document.createElement('dialog');dialog.id='model-dialog';dialog.innerHTML=`<div class="transport-row"><h2>Segmentation model</h2><button class="btn" id="model-close">Close</button></div><label>Model<select id="models"><option value="">None</option></select></label><label>Confidence <input id="confidence" type="range" min="0.05" max="0.95" step="0.05" value="0.25"><output id="confidence-value">0.25</output></label><div class="model-result"><b>Result provenance</b><p id="model-provenance">No saved operation for this MCAP frame.</p></div><label>Input size<select id="segment-size" aria-label="Segmentation input size"><option value="256">256 px</option><option value="384">384 px</option><option value="512" selected>512 px</option><option value="640">640 px</option><option value="768">768 px</option><option value="1024">1024 px</option></select></label><p class="runner-note">Run the color frame in view. Semantic classes use different colors; the result stays bound to this frame and these model settings.</p><div class="transport-row"><button id="model-run-frame" class="btn primary" disabled>Run this frame</button><button id="model-cancel-frame" class="btn" hidden>Cancel</button></div><p id="segment-run-status" role="status" aria-live="polite"></p><button class="btn" id="model-locate">Show this frame on the map ↗</button>`;document.body.append(dialog);
const large=document.createElement('dialog');large.id='image-dialog';large.innerHTML='<div class="transport-row"><h2 id="large-title">Frame</h2><button class="btn" id="large-close">Close</button></div><canvas></canvas>';document.body.append(large);
const $=s=>document.querySelector(s);
// One shared depth colormap + metre legend for PRE (sensor/grounded depth) and POST (Depth Anything).
const preDepthLegend=document.createElement('div');preDepthLegend.id='pre-depth-legend';preDepthLegend.hidden=true;$('#pre-caption').after(preDepthLegend);
const postDepthLegend=document.createElement('div');postDepthLegend.id='post-depth-legend';postDepthLegend.hidden=true;$('#post-caption').after(postDepthLegend);
const depthViews={pre:null,post:null};
function paintDepthSide(side,view){const res=paintDepth($(`#${side}-canvas`),{...view,viewId:'dock-'+side});$(`#${side}-canvas`).hidden=false;$(`#${side}-empty`).hidden=true;const legend=side==='pre'?preDepthLegend:postDepthLegend;legend.hidden=false;renderDepthLegend(legend,{range:res.range,metric:view.metric,label:view.label});return res}
function dropDepthSide(side){depthViews[side]=null;clearDepthRange('dock-'+side);(side==='pre'?preDepthLegend:postDepthLegend).hidden=true}
let depthRepaintQueued=false;onDepthRangeChange(()=>{if(depthRepaintQueued)return;depthRepaintQueued=true;setTimeout(()=>{depthRepaintQueued=false;for(const side of ['pre','post'])if(depthViews[side]&&!$(`#${side}-canvas`).hidden)paintDepthSide(side,depthViews[side])},0)});
const resultLegend=document.createElement('div');resultLegend.className='segment-legend';resultLegend.setAttribute('aria-label','Segmentation class coverage');resultLegend.hidden=true;$('#post-caption').after(resultLegend);
let src,file,id,index=0,mode='mcap',token=0,recordingGeneration=0,playing=false,timer=null,marks=[],model='',modelLabel='',confidence=.25,summary=null,savedTrack=null,currentTrack=null,currentTime=null,playheadTime=null,recordingClock=null,syncGap=0;
let workspaceReviews=new Map();
function snapshotReview(){if(!src||!file?.id||mode!=='mcap')return null;return {captureId:file.id,topic:src.channels.get(id)?.topic||null,frameIndex:index,relativeSec:Math.max(0,(playheadTime??currentTime??recordingClock?.start??0)-(recordingClock?.start??0)),markers:marks.map(m=>({topic:src.channels.get(m.topic)?.topic,frame:m.frame,relativeSec:Math.max(0,(m.time??recordingClock?.start??0)-(recordingClock?.start??0)),name:m.name})).filter(m=>m.topic)}}
export function captureWorkspaceReviews(){const current=snapshotReview();if(current)workspaceReviews.set(current.captureId,current);return [...workspaceReviews.values()]}
export function restoreWorkspaceReviews(rows=[]){stop();clocks=new WeakMap();workspaceReviews=new Map(rows.map(r=>[r.captureId,r]));modelNodePreview=null}
export function captureWorkspaceView(){return {captureId:file?.id||null,mode:$('#weave-tab')?.getAttribute('aria-pressed')==='true'?'weave':$('#map-tab').getAttribute('aria-pressed')==='true'?'map':'flow',mapMode:mapHost.querySelector('[data-map-mode="3d"]').getAttribute('aria-pressed')==='true'?'3d':'2d',modelNodeId:modelNodePreview?.request?.nodeId||null}}
export function restoreMapMode(mode){map.setMode(mode==='3d'?'3d':'2d')}
const exitNodeReview=document.createElement('button');exitNodeReview.id='exit-node-review';exitNodeReview.className='small-btn';exitNodeReview.textContent='×';exitNodeReview.setAttribute('aria-label','Exit model node preview');exitNodeReview.hidden=true;$('#model-choice').after(exitNodeReview);exitNodeReview.onclick=()=>setModelNodePreview(null);
let modelNodePreview=null;
let clocks=new WeakMap(),selectedModel=null,currentFrame=null,segmentSize=512,frameRunner;
function currentInference(){return inferenceSpec(currentFrame,selectedModel,confidence,segmentSize)}
const map=mountPoseMap(mapHost,{onSeek:t=>{stop();const match=nearestTimelineIndex(src?.chanTimeline.get(id),t);if(match){playheadTime=t;index=match.index;syncGap=match.gap;render({keepPlayhead:true})}}});
export function showRecoveredTrack(track){recordingGeneration++;currentTrack=track;if(mode==='mcap'){map.setTrack(track);map.setTime(playheadTime??currentTime,{tolerance:1.5})}}
function workspace(showMap){bar.hidden=false;rail.hidden=false;const weave=$('#weave-view');if(weave)weave.hidden=true;$('#weave-tab')?.setAttribute('aria-pressed','false');mapHost.hidden=false;mapHost.classList.add('docked');mapDock.classList.remove('expanded');$('#space').hidden=false;$('#flow-tab').setAttribute('aria-pressed',String(!showMap));$('#map-tab').setAttribute('aria-pressed',String(showMap));document.dispatchEvent(new CustomEvent('studio-map-focus',{detail:showMap}));map.resize()}
document.addEventListener('studio-view',e=>{if(e.detail==='weave'){bar.hidden=true;rail.hidden=true;mapHost.hidden=true;$('#space').hidden=true;$('#weave-view').hidden=false;$('#weave-tab').setAttribute('aria-pressed','true');$('#flow-tab').setAttribute('aria-pressed','false');$('#map-tab').setAttribute('aria-pressed','false')}else workspace(e.detail==='map')});
$('#map-expand').onclick=()=>workspace(mapHost.classList.contains('docked'));
$('#flow-tab').onclick=()=>workspace(false);$('#map-tab').onclick=()=>workspace(true);$('#locate-frame').onclick=()=>workspace(true);$('#model-locate').onclick=()=>{dialog.close();workspace(true)};
function stop(){playing=false;clearTimeout(timer);$('#play').textContent='Play'}
function timeline(){return mode==='saved'?(summary?.frames||[]).map(f=>({t:f.timeSec})):(src?.chanTimeline.get(id)||[]).map(e=>({t:Number(e.t)/1e9}))}
function count(){return mode==='saved'?summary?.frames?.length||0:src?.chanTimeline.get(id)?.length||0}
function storageKey(){return mode==='saved'?'glass-review-markers:saved:dji0014':'glass-markers:'+file?.name+':'+file?.size}
function loadMarkers(){const saved=mode==='mcap'&&workspaceReviews.get(file?.id);if(saved){marks=saved.markers.map(m=>({...m,topic:[...src.channels].find(([,c])=>c.topic===m.topic)?.[0],time:(recordingClock?.start||0)+m.relativeSec})).filter(m=>m.topic!=null);return}try{let a=JSON.parse(localStorage.getItem(storageKey())||'[]');marks=Array.isArray(a)?a.filter(m=>Number.isInteger(m.frame)&&m.frame>=0&&typeof m.name==='string'&&(m.time==null||Number.isFinite(m.time))):[]}catch{marks=[]}}
function saveMarkers(){localStorage.setItem(storageKey(),JSON.stringify(marks));const current=snapshotReview();if(current)workspaceReviews.set(current.captureId,current);document.dispatchEvent(new Event('workspace-change'))}
function markerList(){const box=$('#markers');box.replaceChildren();for(const mark of marks.filter(m=>m.topic===id)){let wrap=document.createElement('span');wrap.className='marker-group';let b=document.createElement('button');b.className='marker';b.textContent=`◆ ${mark.name} · ${mark.frame+1}`;b.onclick=()=>{stop();if(mode==='mcap'&&Number.isFinite(mark.time)){const match=nearestTimelineIndex(src?.chanTimeline.get(id),mark.time);if(match){playheadTime=mark.time;index=match.index;syncGap=match.gap;render({keepPlayhead:true})}}else{index=mark.frame;render()}};let del=document.createElement('button');del.className='marker-delete';del.textContent='×';del.setAttribute('aria-label',`Delete marker ${mark.name}`);del.onclick=()=>{marks=marks.filter(m=>m!==mark);saveMarkers();markerList()};wrap.append(b,del);box.append(wrap)}}
function labelTime(seconds){if(!Number.isFinite(seconds))return 'Time unavailable';let s=Math.max(0,seconds);return `${String(Math.floor(s/60)).padStart(2,'0')}:${(s%60).toFixed(3).padStart(6,'0')}`}
function status(text,state='ready'){$('#decode-state').textContent=text;$('#review-dot').className='status-dot '+state}
function clearCanvases(){resultLegend.hidden=true;dropDepthSide('pre');dropDepthSide('post');$('#pre-data').hidden=true;for(const side of ['pre','post']){$(`#${side}-canvas`).hidden=true;$(`#${side}-empty`).hidden=false}}
function activeModelNode(){return modelNodePreview?.request?.nodeId&&modelNodePreview.request.captureId===file?.id&&modelNodePreview.request.topic===src?.channels?.get(id)?.topic?modelNodePreview:null}
function modelControls(){updateInferenceControls();$('#confidence').value=confidence;$('#confidence-value').value=confidence.toFixed(2);$('#model-choice').textContent='Segmentation · '+(model?(modelLabel||model).replace(/\.(pt|onnx)$/i,''):'None')+' ⌄';const active=activeModelNode();if(active)$('#model-choice').textContent='NN · '+active.request.modelId.split('/').at(-1)+' ⌄';$('#exit-node-review').hidden=!active;$('#model-provenance').textContent=mode==='saved'&&summary?summaryModelLine(summary):'No saved operation for this MCAP frame.'}
async function drawBitmap(side,blob,own){const bitmap=await createImageBitmap(blob);if(own!==token){bitmap.close();return false}const canvas=$(`#${side}-canvas`);canvas.width=bitmap.width;canvas.height=bitmap.height;canvas.getContext('2d').drawImage(bitmap,0,0);bitmap.close();canvas.hidden=false;$(`#${side}-empty`).hidden=true;return true}
async function drawUrl(side,url,own){const response=await fetch(url);if(!response.ok)throw Error(`Saved ${side} frame unavailable`);return drawBitmap(side,await response.blob(),own)}
async function drawPayload(d,own){
 if(!d)throw Error('This message could not be decoded');
 if(!d.data||(!d.width&&!/jpeg|jpg|png/i.test(d.encoding||''))){
  const data=$('#pre-data');data.textContent=JSON.stringify(d,(_key,value)=>ArrayBuffer.isView(value)?`[${value.byteLength} bytes]`:value,2);data.hidden=false;$('#pre-empty').hidden=true;$('#pre-caption').textContent=d.supported===false?'Message metadata · this ROS schema has no preview decoder':'Decoded topic data';return;
 }
 const bytes=typeof d.data==='string'?Uint8Array.from(atob(d.data),c=>c.charCodeAt(0)):new Uint8Array(d.data);
 // THERMAL SIDECAR: ATH1 frames are 8-bit AGC JPEGs; PRE shows a false-colour stretch and the honest intensity range.
 if(d.thermal){const stats=await renderThermalPreview($('#pre-canvas'),new Blob([bytes]),{stale:()=>own!==token});if(!stats)return;$('#pre-empty').hidden=true;$('#pre-caption').textContent=thermalCaption(d,stats);return}
 if(/jpeg|jpg|png/i.test(d.encoding||'')){await drawBitmap('pre',new Blob([bytes]),own);return}
 if(!d.width||!d.height)throw Error('Image dimensions are missing');
 if(d.encoding==='32FC1'||/^(mono16|16UC1)$/.test(d.encoding||'')){
  const depth=depthValuesFromMessage(d,bytes),view={...depth,label:depth.metric?'sensor / grounded':'depth'};depthViews.pre=view;
  const res=paintDepthSide('pre',view);
  $('#pre-caption').textContent=`${d.width} × ${d.height} · ${d.encoding} depth · ${depth.note} · ${(100*res.validFraction).toFixed(1)}% valid · zero is invalid`;return;
 }
 const pixels=decodePreviewPixels(d,bytes);
 const canvas=$('#pre-canvas'),ctx=canvas.getContext('2d');canvas.width=d.width;canvas.height=d.height;
 const im=ctx.createImageData(d.width,d.height);im.data.set(pixels);ctx.putImageData(im,0,0);canvas.hidden=false;$('#pre-empty').hidden=true;
}
async function render({keepPlayhead=false}={}){const own=++token,n=count();currentFrame=null;index=Math.max(0,Math.min(index,n-1));clearCanvases();markerList();$('#scrub').disabled=!n;if(mode==='mcap'&&recordingClock){$('#scrub').min=0;$('#scrub').max=Math.max(.001,recordingClock.duration);$('#scrub').step=.001;$('#scrub').value=Math.max(0,Math.min(recordingClock.duration,(playheadTime??recordingClock.start)-recordingClock.start))}else{$('#scrub').min=0;$('#scrub').max=Math.max(0,n-1);$('#scrub').step=1;$('#scrub').value=index}$('#frame-label').textContent=n?`Frame ${index+1} / ${n}`:'No frames';$('#pre-empty').textContent='Loading frame…';$('#post-empty').textContent='No operation has run on this frame';$('#pre-caption').textContent='—';$('#post-caption').textContent='Awaiting a result';modelControls();
 if(!n){currentTime=null;if(!keepPlayhead)playheadTime=null;map.setTime(null);$('#frame-time').textContent='00:00.000';$('#timeline-context').textContent='Recording timeline';$('#pre-empty').textContent=src?'This topic contains no recorded messages':'Import a recording to view its topics';status('No frame','idle');return}
 status('Decoding…','processing');
 try{
  if(mode==='saved'){
   const pair=savedPair(summary,index,model,confidence);currentTime=pair.frame.timeSec;playheadTime=currentTime;$('#frame-time').textContent=labelTime(currentTime);$('#pre-caption').textContent=pair.pre;$('#timeline-context').textContent='11 processed frames · stride 24';
   await drawUrl('pre','./saved-run/'+pair.pre,own);if(own!==token)return;
   if(pair.post){await drawUrl('post','./saved-run/'+pair.post,own);if(own!==token)return;$('#post-caption').textContent=frameReadout(pair.frame);status('Saved result','ready')}
   else{$('#post-empty').textContent=pair.reason;$('#post-caption').textContent='Run this configuration to produce an output';status('Source ready','ready')}
   $('#review-note').textContent='Saved run · aerial detections are unvalidated';
  }else{
   const m=await indexedMessage(src,id,index);if(own!==token)return;const d=decodeMessage(src,id,m);if(!d)throw Error('This message could not be decoded');if(!d.thermal&&/ThermalImage$/.test(src.schemas?.get(src.channels.get(id)?.schemaId)?.name||'')&&/jpe?g/i.test(d.encoding||''))d.thermal={radiometric:false,source:'arachnid.sensor.ThermalImage channel'};currentTime=m.timeMs/1000;if(!keepPlayhead||!Number.isFinite(playheadTime))playheadTime=currentTime;syncGap=Math.abs(currentTime-playheadTime);const start=recordingClock?.start??timeline()[0]?.t;$('#scrub').value=Math.max(0,(playheadTime??currentTime)-start);$('#frame-time').textContent=labelTime((playheadTime??currentTime)-start);$('#pre-caption').textContent=d.width?`${d.width} × ${d.height} · ${d.encoding||'image'}`:src.channels.get(id).topic;$('#timeline-context').textContent=syncGap<.0005?'Global clock · exact':`Global clock · nearest ${(syncGap*1000).toFixed(1)} ms`;await drawPayload(d,own);if(own!==token)return;const color=!/depth|camera_info|metadata/i.test(src.channels.get(id).topic)&&!/^(mono16|16UC1|32FC1)$/.test(d.encoding||'')&&!$('#pre-canvas').hidden;currentFrame={color,captureId:file?.id,topic:src.channels.get(id).topic,frameIndex:index,timestampNs:String(src.chanTimeline.get(id)?.[index]?.recordT??src.chanTimeline.get(id)?.[index]?.t??Math.round(currentTime*1e9))};status(d.supported===false?'Metadata only':'Decoded',d.supported===false?'idle':'ready');$('#review-note').textContent='One playhead · every topic stays on the same capture time';
  }
  map.setTime(playheadTime??currentTime,{tolerance:mode==='saved'?1:1.5});if(mode==='mcap'&&file?.id)document.dispatchEvent(new CustomEvent('studio-playhead',{detail:{captureId:file.id,timeMs:(playheadTime??currentTime)*1000}}));updateInferenceControls();await showInferenceResult();
 }catch(e){if(own!==token)return;clearCanvases();$('#pre-empty').textContent=e.message;$('#post-empty').textContent='No matched result';status('Preview unavailable','error')}
}
function populateTopics(){const select=$('#topic-choice');select.replaceChildren();for(const [k,ch]of src?topicEntriesForView(src):[]){let o=document.createElement('option');o.value=k;o.textContent=ch.topic;select.append(o)}select.disabled=false}
export function bindRecording(source,f,{topicId}={}){
 if(source===src&&mode==='mcap'){if(topicId!=null)selectTopic(topicId);return}
 if(src&&mode==='mcap'){clocks.set(src,{playheadTime,topicId:id});const current=snapshotReview();if(current)workspaceReviews.set(current.captureId,current)}
 stop();token++;recordingGeneration++;const gen=recordingGeneration;
 document.dispatchEvent(new CustomEvent('studio-recording-selected',{detail:{capture:f,source,topic:source.channels.get(topicId)?.topic}}));
 src=source;file=f;mode='mcap';currentTime=null;const previous=clocks.get(source);playheadTime=previous?.playheadTime??null;syncGap=0;
 recordingClock=timelineBounds([...src.chanTimeline.values()]);$('#review-source').value=mode;populateTopics();loadMarkers();currentTrack=null;
 const savedReview=workspaceReviews.get(f.id);if(!previous&&savedReview){playheadTime=(recordingClock?.start||0)+savedReview.relativeSec;topicId??=[...src.channels].find(([,c])=>c.topic===savedReview.topic)?.[0]}
 map.setTrack({frames:[],source:'Reading recorded poses…'});
 const firstImage=topicEntriesForView(src).find(([key,c])=>/color|rgb|thermal/i.test(c.topic)&&!/camera_info|metadata|depth/i.test(c.topic)&&src.chanTimeline.get(key)?.length)?.[0];
 selectTopic(topicId??previous?.topicId??firstImage??topicEntriesForView(src)[0]?.[0]);
 (source.recordingTrack?source.recordingTrack():recordingTrack(source)).then(track=>{if(gen!==recordingGeneration)return;currentTrack=track;if(mode==='mcap'){map.setTrack(track);map.setTime(playheadTime??currentTime)}}).catch(e=>{if(gen===recordingGeneration&&mode==='mcap')map.setTrack({frames:[],source:e.message})});
}
export function selectTopic(k){if(!src)return;stop();if(mode!=='mcap'){mode='mcap';$('#review-source').value=mode;populateTopics();loadMarkers();map.setTrack(currentTrack);playheadTime=null}id=k;const match=nearestTimelineIndex(src.chanTimeline.get(k),playheadTime??currentTime);index=match?.index??0;syncGap=match?.gap??0;$('#topic-choice').value=k;render({keepPlayhead:!!match});document.querySelectorAll('[data-kind=topic]').forEach(c=>c.classList.toggle('in-view',c.dataset.captureId===file.id&&c.dataset.topic===src.channels.get(k)?.topic))}
export function clearRecording(){document.dispatchEvent(new CustomEvent('studio-recording-cleared'));stop();token++;recordingGeneration++;src=null;file=null;id=null;marks=[];mode='mcap';currentTrack=null;currentTime=null;playheadTime=null;recordingClock=null;$('#review-source').value=mode;populateTopics();map.setTrack({frames:[],source:'Import a recording to map its poses'});document.querySelectorAll('.in-view').forEach(c=>c.classList.remove('in-view'));render()}
$('#review-source').onchange=async e=>{stop();token++;mode=e.target.value;const own=mode;if(mode==='saved'){
 status('Loading saved run…','processing');try{if(!summary){const [s,t]=await Promise.all([fetch('./saved-run/summary.json').then(r=>r.json()),fetch('./saved-run/track.json').then(r=>r.json())]);summary=s;savedTrack=t;const paths=summaryFramePaths(summary);if(paths.pre.length!==summary.frames.length)throw Error('Saved run has unmatched frame pairs')}
 if(mode!==own)return;id='saved';index=0;recordingClock=null;playheadTime=null;$('#topic-choice').replaceChildren(new Option('XT2 · DJI_0014',id));$('#topic-choice').disabled=true;model=summary.model.name;modelLabel=model;modelPicker.setSavedModel(model);confidence=summary.params.conf;map.setTrack(savedTrack);loadMarkers();await render();
 }catch(e){status(e.message,'error')}
 }else{if(!src){clearRecording();return}populateTopics();loadMarkers();map.setTrack(currentTrack);playheadTime=null;selectTopic([...src.channels].find(([,c])=>/color/.test(c.topic))?.[0]??[...src.channels.keys()][0])}};
$('#topic-choice').onchange=e=>selectTopic(Number(e.target.value));$('#scrub').oninput=e=>{stop();if(mode==='mcap'&&recordingClock){playheadTime=recordingClock.start+Number(e.target.value);const match=nearestTimelineIndex(src?.chanTimeline.get(id),playheadTime);if(match){index=match.index;syncGap=match.gap;render({keepPlayhead:true})}}else{index=Number(e.target.value);render()}};$('#previous').onclick=()=>{stop();index--;render()};$('#next').onclick=()=>{stop();index++;render()};
$('#play').onclick=()=>{if(playing)return stop();if(!count())return;playing=true;$('#play').textContent='Pause';
 if(mode!=='mcap'){const tick=async()=>{if(!playing)return;if(index>=count()-1)return stop();index++;await render();if(playing)timer=setTimeout(tick,500)};timer=setTimeout(tick,500);return}
 // Recordings play on their own clock in real time: the shown frame is the one recorded at the playhead, so
 // a 15 fps raw-RGB topic that takes ~0.5 s to fetch/decode per frame skips frames instead of crawling at 1/15 speed.
 if(index>=count()-1)return stop();const frameSec=Number(src.chanTimeline.get(id)[index].t)/1e9,anchor=Number.isFinite(playheadTime)&&playheadTime>=frameSec?playheadTime:frameSec,wall=performance.now();
 const tick=async()=>{if(!playing)return;const step=playbackStep(src?.chanTimeline.get(id),index,anchor,(performance.now()-wall)/1000);if(!step)return stop();
  if(step.index!==index){index=step.index;playheadTime=step.playheadSec;await render({keepPlayhead:true});if(!playing)return}
  if(step.done)return stop();timer=setTimeout(tick,Math.min(250,Math.max(16,step.waitMs)))};
 timer=setTimeout(tick,0)};
$('#mark').onclick=()=>{if(!count())return;stop();$('#marker-form').hidden=false;$('#marker-name').focus()};$('#marker-form').onsubmit=e=>{e.preventDefault();const name=$('#marker-name').value.trim();if(!name)return;marks.push({topic:id,frame:index,time:playheadTime,name});saveMarkers();markerList();$('#marker-name').value='';$('#marker-form').hidden=true};$('#marker-cancel').onclick=()=>$('#marker-form').hidden=true;
frameRunner=createFrameRunner({onChange:()=>{updateInferenceControls();void showInferenceResult()}});
const modelPicker=mountModelUpload(dialog,{onSelect:chosen=>{modelNodePreview=null;selectedModel=chosen?.saved?null:chosen;model=chosen?.saved?chosen.name:chosen?.id||'';modelLabel=chosen?.name||'';render({keepPlayhead:true})}});
$('#run-frame').onclick=$('#model-run-frame').onclick=()=>{const active=activeModelNode();if(active)document.dispatchEvent(new CustomEvent('model-node-preview',{detail:active.request.nodeId}));else runViewedFrame()};
$('#cancel-frame').onclick=$('#model-cancel-frame').onclick=()=>frameRunner.cancel();
$('#segment-size').onchange=e=>{segmentSize=Number(e.target.value);render({keepPlayhead:true})};
void frameRunner.restore();
$('#model-choice').onclick=()=>{const active=activeModelNode();if(active){document.dispatchEvent(new CustomEvent('model-node-settings',{detail:active.request.nodeId}));return}modelControls();dialog.showModal();void modelPicker.refresh()};$('#model-close').onclick=()=>dialog.close();$('#confidence').oninput=e=>{confidence=Number(e.target.value);render()};
// Pane controls own dock sizing, visibility and maximize/restore. Playback stays
// independent so hiding a viewer never changes the selected capture time.
$('#large-close').onclick=()=>large.close();
document.addEventListener('keydown',e=>{if(e.defaultPrevented||e.target.closest('input,select,textarea,dialog,[contenteditable],[data-studio-pane-control]'))return;if(e.key==='m'||e.key==='M')$('#mark').click();if(e.key==='ArrowRight'){$('#next').click();e.preventDefault()}if(e.key==='ArrowLeft'){$('#previous').click();e.preventDefault()}if(e.code==='Space'){$('#play').click();e.preventDefault()}});

function updateInferenceControls(){
 const state=frameRunner?.getState()||{},spec=currentInference();
 for(const selector of ['#run-frame','#model-run-frame']){const b=$(selector);if(!b)continue;b.disabled=!!state.busy||(!spec&&!activeModelNode());b.textContent=state.busy?'Processing…':selector==='#run-frame'?'Run frame':'Run this frame';b.title=spec?'Run the displayed color frame':!selectedModel?.selectable?'Choose and validate a segmentation model':'Select a decoded color frame'}
 for(const selector of ['#cancel-frame','#model-cancel-frame']){const b=$(selector);if(b){b.hidden=!state.busy;b.disabled=!!state.cancelling}}
 const note=$('#segment-run-status');if(note){note.textContent=state.error|| (state.cancelling?'Cancelling…':state.busy?(state.job?.stage||'Sending frame…'):state.job?.state==='cancelled'?'Frame inference cancelled':!spec?'Choose a validated model and a color frame.':'Ready to run the frame in view.');note.dataset.tone=state.error?'error':state.busy?'processing':'idle'}
 if(state.busy)status(`Processing frame ${(state.job?.request?.frameIndex??index)+1}…`,'processing');
 else if(state.error)status('Segmentation failed','error');
 else if(state.job?.state==='cancelled')status('Inference cancelled','idle');
}
async function runViewedFrame(){
 const spec=currentInference(),canvas=$('#pre-canvas'),own=token;
 if(!spec||canvas.hidden||frameRunner.getState().busy)return;
 stop();const png=await new Promise(resolve=>canvas.toBlob(resolve,'image/png'));
 if(own!==token)return;
 await frameRunner.run(spec,png);
}
async function showInferenceResult(){
 if(await showModelNodeResult())return;
 if(!frameRunner||!currentFrame)return;
 const spec=currentInference(),job=frameRunner.result(spec),state=frameRunner.getState(),own=token;
 if(!job){if(state.error)$('#segment-run-status').textContent=state.error;return}
 try{
  await drawUrl('post',job.artifacts['overlay.png'],own);if(own!==token)return;
  $('#post-caption').textContent=resultCaption(job);
  $('#model-provenance').textContent=`Frame ${job.request.frameIndex+1} · ${job.request.topic} · ${job.model.name} · confidence ${job.request.confidence} · model SHA-256 ${job.model.sha256.slice(0,12)} · ${job.input.width} × ${job.input.height}`;
  $('#review-note').textContent=job.report.framework==='transformers'?'Semantic class coverage · numeric labels have no assigned meaning · default preprocessing':'Measured instance segmentation for this frame.';
  resultLegend.replaceChildren();resultLegend.hidden=false;
  for(const item of Object.values(job.report.byClass||{})){const chip=document.createElement('span'),dot=document.createElement('i');dot.style.background=`rgb(${item.color.join(',')})`;chip.append(dot,`${item.name}: ${(item.fraction*100).toFixed(1)}%`);resultLegend.append(chip)}
  for(const [label,name]of [['Mask','mask.png'],['Classes','labels.png'],['Report','result.json']]){const a=document.createElement('a');a.textContent=label;a.href=`/api/segmentation/runs/${job.id}/${name}`;a.target='_blank';a.rel='noopener';resultLegend.append(a)}
  $('#segment-run-status').textContent='Frame rendered · '+resultCaption(job);
  if(!state.busy)status('Segmentation rendered','ready');
 }catch(error){if(own===token){$('#post-empty').textContent=error.message;status('Result unavailable','error')}}
}

export function getViewedFrame(){return currentFrame?{...currentFrame,relativeSec:Number.isFinite(currentTime)&&recordingClock?Math.max(0,currentTime-recordingClock.start):0}:null}
export function setModelNodePreview(job,{seekProcessed=false}={}){
 modelNodePreview=job?.state==='done'?job:null;
 if(seekProcessed&&modelNodePreview){
  const target=modelPreviewTarget(job,{captureId:file?.id,topic:src?.channels.get(id)?.topic,frameIndex:index},src?.chanTimeline.get(id));
  if(target){stop();index=target.sourceOrdinal;playheadTime=Number(src.chanTimeline.get(id)[index].t)/1e9;syncGap=0}
  if(job?.result?.alignment&&src)$('#timeline-context').textContent='Full-res results aligned to this proxy by capture clock';
 }
 void render({keepPlayhead:true});
}
async function showModelNodeResult(){
 const job=modelNodePreview;if(!job||job.request.captureId!==currentFrame?.captureId||job.request.topic!==currentFrame?.topic)return false;
 const frame=modelPreviewFrame(job,currentFrame);if(!frame){$('#post-empty').textContent='This frame was not processed by the selected model node';$('#post-caption').textContent='Scrub to a processed frame, or run the entire topic';return true}
 const own=token;
 try{
  let drewDepth=false;
  if(job.request.output==='depth'&&frame.preview){
   // Draw the float32 prediction with the shared depth colormap, not the runtime's own preview PNG.
   const url=String(frame.preview).replace(/-preview\.png$/,'.bin');
   if(url!==frame.preview)try{const r=await fetch(url);if(!r.ok)throw Error(`HTTP ${r.status}`);const buf=await r.arrayBuffer();if(own!==token)return true;
    const metric=job.output?.metric===true||job.request?.metric===true||job.report?.output?.metric===true;depthViews.post={width:frame.width,height:frame.height,values:float32Depth(buf,frame.width,frame.height),metric,label:metric?'Depth Anything':'Depth Anything'};paintDepthSide('post',depthViews.post);drewDepth=true}
   catch(e){$('#post-caption').dataset.depthNote=`float32 depth unavailable (${e.message}); showing the runtime preview, whose colours are NOT the shared depth colormap`}
  }
  if(!drewDepth&&frame.preview){await drawUrl('post',frame.preview,own);if(own!==token)return true}
  else{$('#post-empty').textContent='Structured model output · open the report below'}
  const bundled=job.result?.remote?.source?.kind==='bundle';
  const fullRes=job.result?.alignment&&bundled?` · frame ${frame.sourceOrdinal+1} · ${job.result.remote?.runtime?.gpu||'RTX 2080'}`:job.result?.alignment?` · full-res frame ${frame.sourceOrdinal+1} (${job.result.remote?.source?.name||'full scan'})${frame.nearest?' · nearest':''} · Δ${(Number(frame.displayGapNs||0)/1e6).toFixed(1)} ms`:'';
  $('#post-caption').textContent=`${job.model?.name||job.request.modelId} · ${job.request.output}${job.result?.alignment?'':` · frame ${frame.sourceOrdinal+1}`}${fullRes}${job.request.tiling?.grid?` · ${job.request.tiling.grid.join('×')} tiles`:''}${drewDepth?(depthViews.post.metric?' · metres':' · RELATIVE depth, not metres'):''}${!drewDepth&&$('#post-caption').dataset.depthNote?' · '+$('#post-caption').dataset.depthNote:''}`;delete $('#post-caption').dataset.depthNote;
  $('#review-note').textContent=job.request.output==='depth'?(job.report?.output?.metric===true?`Metric depth model prediction · metres, same colormap as sensor depth${job.report?.model?.researchOnly?' · Research use only · non-commercial (Apple ML Research Model license)':''}`:'Depth Anything / model prediction · relative units, same colormap as sensor depth; ground it (Workspace → Depth) to compare in metres'):'NN / Transformer output · matched source topic, frame and capture time';
  resultLegend.replaceChildren();resultLegend.hidden=false;
  const report=document.createElement('a');report.href=`/api/model-nodes/runs/${job.id}/artifact?path=prediction/result.json`;report.target='_blank';report.rel='noopener';report.textContent='Model report';
  const mcap=document.createElement('a');mcap.href=job.output.url;mcap.download=job.output.name;mcap.textContent='Output MCAP';resultLegend.append(report,mcap);
  if(job.result?.alignment){const open=document.createElement('button');open.className='small-btn';open.textContent=bundled?'Open RTX 2080 result':'Open full-res result';open.title=bundled?'Play the RTX 2080 output MCAP as its own recording':'Play the full-res overlay itself as its own recording';open.onclick=()=>document.dispatchEvent(new CustomEvent('model-node-open-output',{detail:{job}}));resultLegend.append(open)}
  status('Model node rendered','ready');return true;
 }catch(error){if(own===token){$('#post-empty').textContent=error.message;status('Model output unavailable','error')}return true}
}

// ---- NN run progress under the scrub bar (local runs and Run on max on the RTX 2080) ----
// model-node-ui dispatches `model-node-job` {nodeId,name,job} on every poll. Stage, percent and a
// coverage strip aligned with this recording's timeline (processed frames filled as they finish).
const REMOTE_PHASES={queued:[0,2],finding:[2,4],staging:[4,6],launching:[6,7],running:[7,8],starting:[7,8],downloading:[8,35],indexing:[35,37],extracting:[37,47],
 packaging:[94,96],returning:[96,98],returned:[98,99],done:[100,100]};
const PHASE_LABEL={queued:'Queued',finding:'Finding full scan',staging:'Staging on scanstation2',launching:'Launching',starting:'Starting',downloading:'Downloading on 2080',
 indexing:'Indexing full scan',extracting:'Extracting frames',running:'Running',packaging:'Packaging',returning:'Returning results',returned:'Validating',done:'Done',busy:'RTX 2080 busy',error:'Error',cancelled:'Cancelled'};
let nnRun=null,nnPlan=null,nnPlanAt=0,nnDismissed=null;
export function nnRunPercent(job){
 if(!job)return 0;if(job.state==='done')return 100;
 const frac=Number.isFinite(job.completed)&&job.total?Math.min(1,job.completed/job.total):0;
 if(job.remote){const phase=job.remote.phase||'queued',remoteStage=job.remote.phase;
  if(phase==='downloading'&&job.remote.bytesTotal)return 8+27*Math.min(1,(job.remote.bytesDone||0)/job.remote.bytesTotal);
  // Chunked staging / fetch-back report bytes: move within their span ("Sending model 40/142 MB").
  if((phase==='staging'||phase==='returning')&&job.remote.bytesTotal){const [a,b]=REMOTE_PHASES[phase];return a+(b-a)*Math.min(1,(job.remote.bytesDone||0)/job.remote.bytesTotal)}
  if(phase==='extracting')return 37+10*frac;
  if(phase==='running'&&/model|RTX|Running|inference|loading/i.test(job.stage||'')&&job.total)return 47+47*frac;
  const span=REMOTE_PHASES[remoteStage]||[0,0];return span[0];
 }
 return localRunPercent(job);
}
function nnPhaseLabel(job){
 if(job.state==='done')return job.remote?`Done · ${job.result?.frameCount??job.total} ${job.remote?.source?.kind==='bundle'?'':'full-res '}frame${(job.result?.frameCount??job.total)===1?'':'s'} · ${job.result?.remote?.runtime?.gpu||'RTX 2080'}`:`Done · ${job.result?.frameCount??job.total} frame${(job.result?.frameCount??job.total)===1?'':'s'}`;
 if(job.state==='failed')return (job.remote?.phase==='busy'?'RTX 2080 busy · ':'Error · ')+(job.error||'failed');
 if(job.state==='cancelled')return 'Cancelled';
 const phase=job.remote?PHASE_LABEL[job.remote.phase]||job.remote.phase:'';
 const count=Number.isFinite(job.completed)&&job.total?` ${job.completed}/${job.total}`:'';
 const bytes=job.remote?.phase==='downloading'&&job.remote.bytesTotal?` ${(job.remote.bytesDone/1073741824).toFixed(2)} / ${(job.remote.bytesTotal/1073741824).toFixed(2)} GB`:'';
 return `${phase?phase+' · ':''}${runStageLabel(job.stage)}${count}${bytes}`;
}
async function refreshNnPlan(force=false){
 if(!nnRun?.job?.id)return;if(!force&&Date.now()-nnPlanAt<2500)return;nnPlanAt=Date.now();
 try{const r=await fetch(`/api/model-nodes/runs/${nnRun.job.id}/plan`);if(r.ok){nnPlan=await r.json();drawNnCoverage()}}catch{}
}
function drawNnCoverage(){
 const canvas=$('#nn-run-coverage'),job=nnRun?.job;if(!canvas||!job)return;
 const width=Math.max(10,Math.round(canvas.clientWidth||canvas.parentElement.clientWidth||300));canvas.width=width*devicePixelRatio;canvas.height=12*devicePixelRatio;
 const ctx=canvas.getContext('2d');ctx.setTransform(devicePixelRatio,0,0,devicePixelRatio,0,0);ctx.clearRect(0,0,width,12);ctx.fillStyle='#262c36';ctx.fillRect(0,4,width,4);
 const sameRecording=job.request?.captureId===file?.id&&recordingClock;
 // Plan clocks are recorded times; a thermal sidecar shown on the bag clock is shifted like its timeline (bag-source.js).
 let shift=0n;if(sameRecording&&src?.clockShifts)for(const [cid,c] of src.channels)if(c.topic===job.request.topic&&src.clockShifts.has(cid))shift=src.clockShifts.get(cid);
 const times=(nnPlan?.logTimes||[]).map(t=>Number((BigInt(t)-shift)/1000n)/1e6);
 if(!times.length){$('#nn-run-note').textContent=job.state==='done'?'':'Frames appear on the timeline once they are selected.';return}
 const start=sameRecording?recordingClock.start:times[0],span=sameRecording?Math.max(recordingClock.duration,1e-3):Math.max(times.at(-1)-times[0],1e-3);
 const done=job.state==='done'?times.length:Math.min(times.length,(job.remote?(['running','packaging','returning','returned'].includes(job.remote.phase)?job.completed||0:0):(['Running model','Model finished'].includes(runStageLabel(job.stage))?job.completed||0:0)));
 times.forEach((t,i)=>{const x=Math.max(0,Math.min(width-1,(t-start)/span*width));ctx.fillStyle=i<done?'#69c395':'#5a6679';ctx.fillRect(Math.floor(x),i<done?1:3,Math.max(1,Math.ceil(width/Math.max(times.length*1.5,width))),i<done?10:6)});
 const outside=sameRecording?times.filter(t=>t<recordingClock.start||t>recordingClock.start+recordingClock.duration).length:0;
 $('#nn-run-note').textContent=`${done}/${times.length} frames processed${nnPlan?.source==='full-res'?' · full-res clocks on this timeline':''}${outside?` · ${outside} outside this recording's span`:''}${sameRecording?'':' · shown on the run’s own span (another recording is in view)'}`;
}
function paintNnRun(){
 const bar=$('#nn-run-bar'),job=nnRun?.job;
 if(!job||nnDismissed===job.id){bar.hidden=true;return}
 bar.hidden=false;const active=['processing','cancelling'].includes(job.state);
 $('#nn-run-title').textContent=`${String(nnRun.name||'NN').replace(/\.(pt|pth|onnx)$/i,'')} · ${job.remote?'RTX 2080':'this computer'}${job.request?.tiling?.grid?` · ${job.request.tiling.grid.join('×')}`:''}`;$('#nn-run-title').title=`NN ${nnRun.name||''} · ${job.remote?`RTX 2080 · scanstation2${job.remote.source?.kind==='bundle'?' · selected frames of this capture':' · full-res'}`:'this computer'}${job.request?.tiling?.grid?` · ${job.request.tiling.grid.join('×')} tiles`:''}`;
 $('#nn-run-stage').textContent=nnPhaseLabel(job);bar.dataset.state=job.state;
 const pct=nnRunPercent(job);$('#nn-run-pct').textContent=`${Math.round(pct)}%`;$('#nn-run-fill').style.width=pct+'%';
 $('#nn-run-cancel').hidden=!active;$('#nn-run-open').hidden=!(job.state==='done'&&job.remote&&job.output);$('#nn-run-open').textContent=job.remote?.source?.kind==='bundle'?'Open RTX 2080 result':'Open full-res result';
 drawNnCoverage();void refreshNnPlan(!active);
}
document.addEventListener('model-node-job',e=>{const d=e.detail;if(!d?.job)return;if(nnRun?.job?.id!==d.job.id){nnPlan=null;nnPlanAt=0}nnRun=d;paintNnRun()});
$('#nn-run-cancel').onclick=async()=>{const id=nnRun?.job?.id;if(!id)return;try{const r=await fetch(`/api/model-nodes/runs/${id}/cancel`,{method:'POST'});if(r.ok){nnRun={...nnRun,job:await r.json()};paintNnRun()}}catch(e){window.toast?.(e.message)}};
$('#nn-run-dismiss').onclick=()=>{nnDismissed=nnRun?.job?.id||null;paintNnRun()};
$('#nn-run-open').onclick=()=>{const job=nnRun?.job;if(job?.output)document.dispatchEvent(new CustomEvent('model-node-open-output',{detail:{job}}))};
window.addEventListener('resize',()=>drawNnCoverage());
// Studio sketch page: keep one capture time when the main view switches between recordings (e.g. sensor
// depth ⇄ Depth Enhance output). Seeks the topic in view to the frame nearest `timeSec` (capture clock, s).
export function seekPlayhead(timeSec){if(!src||mode!=='mcap'||!Number.isFinite(timeSec))return false;const match=nearestTimelineIndex(src.chanTimeline.get(id),timeSec);if(!match)return false;stop();playheadTime=timeSec;index=match.index;syncGap=match.gap;void render({keepPlayhead:true});return true}
