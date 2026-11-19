// ONE recording workspace. Every settings group of the selected recording is a collapsible toggle
// section, collapsed by default, that loads its data and makes its network calls only when it is
// opened ("toggleable loads"). Sections: Viewers (RGB/depth/thermal feeds, 3D SLAM preview and the
// advanced SLAM feeds), Depth (model, run, ground/enhance, shared-colormap comparison), Poses
// (recorded, VIO, COLMAP recovery from the MCAP) and Reconstruction & LichtFeld (point budget,
// voxel, dataset export, local/CUDA training, run on max, trained results).
//
// The graph (graph-main.js) still owns records, model nodes and jobs; it publishes a small API on
// window.studioWorkspaceApi. This module never reaches into graph internals directly.
import {paintDepth,renderDepthLegend,onDepthRangeChange,sharedDepthRange,lockDepthRange,clearDepthRange,depthValuesFromMessage,float32Depth} from './depth-colormap.js';
import {indexedMessage,decodeMessage,nearestTimelineIndex} from './review-data.js';

const el=(tag,cls,text)=>{const n=document.createElement(tag);if(cls)n.className=cls;if(text!=null)n.textContent=text;return n};
const btn=(text,title,cls='small-btn')=>{const b=el('button',cls,text);b.type='button';b.title=title||text;return b};
const api=()=>window.studioWorkspaceApi||null;
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
// Every call surfaces a clear error, including a gateway that answers 403 with HTML.
export async function requestJson(url,options){
  const r=await fetch(url,options);let data=null,text='';
  try{text=await r.text();data=text?JSON.parse(text):{}}catch{data=null}
  if(!r.ok){const method=(options?.method||'GET').toUpperCase(),path=url.split('?')[0];
    const reason=data?.error||(r.status===403?'forbidden by the gateway/auth proxy':r.statusText||'request failed');
    throw Object.assign(Error(`${method} ${path} → HTTP ${r.status} · ${reason}`),{status:r.status,endpoint:`${method} ${path}`})}
  if(data===null)throw Error(`${url.split('?')[0]} returned a non-JSON response`);
  return data;
}

// ---------------- Section framework ----------------
export function createWorkspaceSections(container){
  const sections=new Map();
  function section(id,title,hint){
    const s=el('section','rw-section');s.dataset.section=id;
    const head=el('button','rw-section-head');head.type='button';head.setAttribute('aria-expanded','false');head.id=`rw-head-${id}`;
    const chevron=el('span','rw-chevron','▸'),name=el('b','',title),sub=el('small','rw-hint',hint||''),badge=el('span','rw-badge');badge.hidden=true;
    head.append(chevron,name,sub,badge);
    const body=el('div','rw-section-body');body.id=`rw-body-${id}`;body.hidden=true;body.setAttribute('role','region');body.setAttribute('aria-labelledby',head.id);head.setAttribute('aria-controls',body.id);
    s.append(head,body);container.append(s);
    const entry={id,el:s,head,body,open:false,loaded:false,openHandlers:[],closeHandlers:[],
      setBadge(text,tone=''){badge.hidden=!text;badge.textContent=text||'';badge.dataset.tone=tone},
      onOpen(fn){entry.openHandlers.push(fn);return entry},onClose(fn){entry.closeHandlers.push(fn);return entry}};
    head.onclick=()=>toggle(entry,!entry.open);
    sections.set(id,entry);return entry;
  }
  function toggle(entry,open){
    if(!entry||entry.open===open)return;
    entry.open=open;entry.body.hidden=!open;entry.head.setAttribute('aria-expanded',String(open));entry.el.classList.toggle('open',open);entry.head.querySelector('.rw-chevron').textContent=open?'▾':'▸';
    const first=open&&!entry.loaded;if(open)entry.loaded=true;
    for(const fn of open?entry.openHandlers:entry.closeHandlers)try{fn({first})}catch(e){console.warn(e)}
    document.dispatchEvent(new CustomEvent('studio-workspace-section',{detail:{id:entry.id,open}}));
  }
  return {section,get:id=>sections.get(id),open:id=>toggle(sections.get(id),true),close:id=>toggle(sections.get(id),false),isOpen:id=>!!sections.get(id)?.open,all:()=>[...sections.values()]};
}

// ---------------- Recording helpers (no network) ----------------
function channelsOf(source){
  if(!source?.channels)return [];
  return [...source.channels].map(([id,c])=>({id,topic:c.topic,schema:source.schemas?.get(c.schemaId)?.name||'',count:source.chanTimeline?.get(id)?.length||0}));
}
export function classifyTopics(source){
  const rows=channelsOf(source),image=r=>/(?:^|[\/.:])(?:CompressedImage|Image|ColorFrame|DepthImage|ThermalImage)$/.test(r.schema)||/(?:color|rgb|depth|thermal)(?:\/image(?:_raw)?)?(?:\/data)?$/i.test(r.topic);
  const meta=r=>/camera_info|metadata/i.test(r.topic);
  return {
    depth:rows.filter(r=>image(r)&&!meta(r)&&/depth/i.test(r.topic)&&r.count),
    rgb:rows.filter(r=>image(r)&&!meta(r)&&!/depth|thermal|normal|tensor/i.test(r.topic)&&!/DepthImage|ThermalImage/.test(r.schema)&&r.count),
    thermal:rows.filter(r=>!meta(r)&&(/thermal/i.test(r.topic)||/ThermalImage/.test(r.schema))&&r.count),
    pose:rows.filter(r=>(/PoseStamped$|Odometry$/.test(r.schema.replace('/msg/','/'))||(/(?:^|\/)Transform$/.test(r.schema.replace('/msg/','/'))&&/pose/i.test(r.topic))||/(?:^|\/)pose(?:_refined|_recovered)?(?:$|\/)/i.test(r.topic))&&r.count),
  };
}
function fillSelect(select,rows,{empty='None available',value}={}){
  const prev=value??select.value;select.replaceChildren();
  if(!rows.length){select.append(new Option(empty,''));select.disabled=true;return}
  select.disabled=false;for(const r of rows)select.append(new Option(r.label||`${r.topic}${r.count!=null?` · ${r.count}`:''}`,r.value??r.topic));
  if([...select.options].some(o=>o.value===prev))select.value=prev;
}
const labelled=(text,control)=>{const l=el('label','rw-field');l.append(el('span','',text),control);return l};
const row=(...kids)=>{const r=el('div','rw-row');r.append(...kids);return r};
const statusLine=()=>{const p=el('p','rw-status');p.setAttribute('role','status');return p};
function setStatus(node,text,tone=''){node.textContent=text||'';node.dataset.tone=tone}

// ---------------- The workspace ----------------
export function mountRecordingWorkspace(sections,{viewers,reconstruction}={}){
  let current=null;// {capture, source}
  const recordNow=()=>current?.capture?api()?.record(current.capture.id):null;
  document.addEventListener('studio-recording-selected',e=>{
    const d=e.detail;if(!d?.capture?.id)return;const changed=d.capture.id!==current?.capture?.id;
    current={capture:d.capture,source:d.source||(changed?null:current?.source),topic:d.topic};
    if(changed)for(const s of sections.all())s.dirty=true;
    for(const s of sections.all())if(s.open&&s.refresh)s.refresh({changed});
    for(const s of sections.all())s.setBadge('');
  });
  document.addEventListener('studio-recording-cleared',()=>{current=null;for(const s of sections.all()){s.dirty=true;if(s.open&&s.refresh)s.refresh({changed:true})}});
  const noRecording=body=>{const p=el('p','rw-empty','Select a recording in the workspace (click its node or a topic).');body.replaceChildren(p)};

  // ======== VIEWERS ========
  const V=sections.get('viewers');
  {
    const feeds=el('div','rw-group');const rgb=el('select'),depth=el('select'),thermal=el('select');
    rgb.setAttribute('aria-label','RGB feed');depth.setAttribute('aria-label','Depth feed');thermal.setAttribute('aria-label','Thermal feed');
    const view=(sel)=>()=>{const r=recordNow();if(!r||!sel.value)return;api()?.focusTopic(r,sel.value)};
    const vr=btn('View','Show this RGB feed in the review dock'),vd=btn('View','Show this depth feed in the review dock (shared depth colormap + legend)'),vt=btn('View','Show this thermal feed in the review dock');
    vr.onclick=view(rgb);vd.onclick=view(depth);vt.onclick=view(thermal);
    feeds.append(el('h4','','Feeds · review dock'),row(labelled('RGB',rgb),vr),row(labelled('Depth',depth),vd),row(labelled('Thermal',thermal),vt));
    // Advanced SLAM lives here, next to the SLAM viewer (no separate page/node needed).
    const adv=el('div','rw-group rw-advanced');
    const dSel=el('select'),cSel=el('select'),pMode=el('select'),pAnchor=el('select'),pFill=el('select');
    dSel.setAttribute('aria-label','Advanced SLAM depth feed');cSel.setAttribute('aria-label','Advanced SLAM colour feed');pMode.setAttribute('aria-label','Advanced SLAM pose mode');pAnchor.setAttribute('aria-label','Advanced SLAM pose anchor');pFill.setAttribute('aria-label','Advanced SLAM iPad / VIO fill track');
    for(const [v,t] of [['colmap','COLMAP (scale-ambiguous)'],['ipad','iPad / native (metric)'],['vio','VIO (metric)'],['fused','Fused']])pMode.append(new Option(t,v));
    const openAdv=btn('Open advanced SLAM','Render depth ⊕ pose ⊕ colour as an accumulated posed cloud in the 3D SLAM viewer','btn primary'),openPlain=btn('Recording SLAM','Back to the recording’s own recorded-pose SLAM preview','btn');
    const advStatus=statusLine();
    adv.append(el('h4','','Advanced SLAM · depth ⊕ pose ⊕ colour'),labelled('Depth',dSel),labelled('Colour',cSel),row(labelled('Pose mode',pMode)),labelled('Pose anchor',pAnchor),labelled('Fill track',pFill),row(openAdv,openPlain),advStatus);
    V.slam={depth:dSel,color:cSel,mode:pMode,anchor:pAnchor,fill:pFill,status:advStatus};
    const slamHost=el('div','rw-slam-host');
    V.body.append(feeds,slamHost,adv);
    viewers?.mount?.(slamHost);
    function refreshFeeds(){
      const src=current?.source||recordNow()?.source,t=classifyTopics(src);
      fillSelect(rgb,t.rgb);fillSelect(depth,t.depth);fillSelect(thermal,t.thermal,{empty:'No thermal feed'});
      refreshAdvancedOptions();
    }
    function refreshAdvancedOptions(){
      const a=api(),r=recordNow();if(!a||!r?.source){for(const s of [dSel,cSel,pAnchor,pFill])fillSelect(s,[]);return}
      const t=classifyTopics(r.source),rows=[];
      for(const d of t.depth)rows.push({label:`Sensor · ${d.topic}`,value:JSON.stringify({type:'topic',captureId:r.item.id,topic:d.topic})});
      for(const g of a.groundedFor(r.item.id))rows.push({label:`Grounded metric · ${g.name}`,value:JSON.stringify({type:'topic',captureId:g.captureId,topic:g.topic,grounded:true})});
      for(const n of a.modelNodes(r.item.id).filter(n=>n.output==='depth'))rows.push({label:`NN · ${n.name} ${n.done?'(done)':'(run pending)'}`,value:JSON.stringify({type:'model',modelNodeId:n.id,nnEnabled:true})});
      fillSelect(dSel,rows,{empty:'No depth feed · import a depth topic'});
      const crow=[...t.rgb,...t.thermal].map(c=>({label:`${/thermal/i.test(c.topic)?'Thermal':'RGB'} · ${c.topic}`,value:JSON.stringify({type:'topic',captureId:r.item.id,topic:c.topic})}));
      for(const n of a.modelNodes(r.item.id).filter(n=>n.output!=='depth'))crow.push({label:`NN · ${n.name}`,value:JSON.stringify({type:'model',modelNodeId:n.id,nnEnabled:true})});
      const hadColor=cSel.options.length>0;fillSelect(cSel,[{label:'None · depth colours',value:''},...crow]);if(!hadColor&&crow.length)cSel.value=crow[0].value;
      // ROS 2 nav_msgs/Odometry tracks (cuVSLAM runs) are ROS body axes: offered as converted metric
      // pose sources (server: ros2-recording.mjs → /arachnid/pose_ros2odom in Studio ARKit axes).
      const isOdom=(rec,topic)=>{const c=[...rec.source.channels.values()].find(x=>x.topic===topic);return /^nav_msgs\/(msg\/)?Odometry$/.test(rec.source.schemas?.get(c?.schemaId)?.name||'')};
      const poses=[];for(const rec of a.records())for(const p of classifyTopics(rec.source).pose)poses.push(isOdom(rec,p.topic)?{label:`${rec.item.name} · ${p.topic} · ROS 2 odometry (metric, converted)`,value:JSON.stringify({captureId:rec.item.id,topic:p.topic,ros2odom:true})}:{label:`${rec.item.name} · ${p.topic}`,value:JSON.stringify({captureId:rec.item.id,topic:p.topic})});
      fillSelect(pAnchor,[{label:'None',value:''},...poses]);fillSelect(pFill,[{label:'Auto (recording VIO)',value:''},...poses]);
      const vio=a.detectVio(r.item.id);setStatus(advStatus,vio?`Recording VIO track: ${vio.topic}`:'No metric VIO/ARKit pose topic in this recording.');
    }
    V.refresh=({changed}={})=>{refreshFeeds();if(changed)viewers?.onRecording?.()};
    V.onOpen(()=>{refreshFeeds();viewers?.onOpen?.()}).onClose(()=>viewers?.onClose?.());
    document.addEventListener('workspace-change',()=>{if(V.open)refreshAdvancedOptions()});
    const parse=v=>{try{return v?JSON.parse(v):null}catch{return null}};
    V.advancedEntry=()=>{const r=recordNow();if(!r)throw Error('Select a recording first');const anchor=parse(pAnchor.value),fill=parse(pFill.value);
      return {record:r,feeds:{depth:parse(dSel.value),color:parse(cSel.value),pose:anchor?{type:'topic',...anchor}:null},poseMode:pMode.value,poseFill:fill}};
    async function ros2Anchor(entry){
      const a=parse(pAnchor.value);if(!a?.ros2odom)return entry;
      setStatus(advStatus,`Converting ${a.topic} to a metric pose source…`,'processing');
      const r=await fetch('/api/ros2/odometry-pose',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:a.captureId,topic:a.topic})});const d=await r.json().catch(()=>null);if(!r.ok)throw Error(d?.error||`HTTP ${r.status}`);
      if(!api().record(d.output.id))await api().openCapture(d.output);
      pMode.value='vio';setStatus(advStatus,`Pose: ${a.topic} · metric · ${d.convention.toUpperCase()} child axes → Studio ARKit axes · ${d.stats?.poses||''} poses`);
      return {...entry,feeds:{...entry.feeds,pose:{type:'topic',captureId:d.output.id,topic:d.topic}},poseMode:'vio'};
    }
    openAdv.onclick=async()=>{let entry;try{entry=await ros2Anchor(V.advancedEntry())}catch(e){return setStatus(advStatus,e.message,'error')}
      try{const detail=api().resolveAdvanced(entry);setStatus(advStatus,`Opening advanced SLAM · depth ${detail.depth.mode} · pose ${detail.pose.mode}`);document.dispatchEvent(new CustomEvent('studio-slam-preview',{detail,bubbles:true}))}catch(e){setStatus(advStatus,(advStatus.textContent&&/^Pose: /.test(advStatus.textContent)?advStatus.textContent+' — ':'')+e.message,'error')}};
    openPlain.onclick=()=>{if(!current)return;document.dispatchEvent(new CustomEvent('studio-slam-preview',{detail:{capture:current.capture,source:current.source,topic:depth.value||current.topic||''},bubbles:true}))};
    V.advancedEntryResolved=async()=>ros2Anchor(V.advancedEntry());
    V.selectDepthFeed=value=>{refreshAdvancedOptions();if([...dSel.options].some(o=>o.value===value))dSel.value=value};
  }

  // ======== DEPTH ========
  const D=sections.get('depth');
  {
    const model=el('select'),rgbSel=el('select'),sensorSel=el('select'),frames=el('input');
    model.setAttribute('aria-label','Depth model');rgbSel.setAttribute('aria-label','Depth input RGB topic');sensorSel.setAttribute('aria-label','Sensor depth topic');
    frames.type='number';frames.min='1';frames.max='32';frames.value='8';frames.setAttribute('aria-label','Depth sample frames');
    const runStudy=btn('Run depth study','Sample frames → Depth Anything → compare with sensor depth (per-frame affine to metres)','btn primary');
    const ground=btn('Ground / enhance depth','Fit Depth Anything to recorded metric depth per frame → /arachnid/depth_grounded (metres)','btn');
    const addNode=btn('＋ Depth Anything node','Add a Depth Anything NN node on the graph (run, run on max, PRE/POST, WEAVE)','btn');
    const status=statusLine();
    const cmp=el('div','rw-group rw-depth-compare');
    const lock=el('input');lock.type='checkbox';lock.setAttribute('aria-label','Lock depth range');const near=el('input'),far=el('input');
    for(const [i,v,l] of [[near,'0.3','Near (m)'],[far,'6','Far (m)']]){i.type='number';i.step='0.1';i.min='0';i.value=v;i.setAttribute('aria-label',l);i.className='rw-num'}
    const rangeRow=row(el('span','rw-range-label','Shared range'),labelled('Lock',lock),near,el('span','','–'),far,el('span','','m'));
    const panes=el('div','rw-depth-panes'),mk=(title)=>{const f=el('figure','rw-depth-pane'),cap=el('figcaption','',title),c=el('canvas'),legend=el('div'),note=el('small','rw-depth-note');c.hidden=true;f.append(cap,c,legend,note);panes.append(f);return {f,cap,c,legend,note}};
    const sensorPane=mk('SENSOR DEPTH'),daPane=mk('DEPTH ANYTHING');
    const cmpStatus=statusLine(),reload=btn('Compare at playhead','Draw sensor depth and Depth Anything for the current playhead frame, same colormap and range');
    cmp.append(el('h4','','Enhance-depth comparison · one colormap'),rangeRow,panes,row(reload),cmpStatus);
    const study=el('div','rw-group rw-depth-study');
    D.body.append(row(labelled('Model',model),labelled('Frames',frames)),labelled('RGB input',rgbSel),labelled('Sensor depth',sensorSel),row(runStudy,ground,addNode),status,cmp,study);
    let modelsLoaded=false,studyMounted=null,latestPlayhead=null;const groundedCache=new Map();
    async function loadModels(){
      if(modelsLoaded)return;
      try{const m=await requestJson('/api/depth/models');model.replaceChildren(...(m.models||[]).map(x=>new Option(x.name,x.id)));if(!model.options.length)model.append(new Option('Depth Anything 3 · Small','da3-small'));modelsLoaded=true;setStatus(status,m.runtimeReady?'Depth runtime available.':'Depth runtime not installed; a run reports the missing dependency.')}
      catch(e){model.replaceChildren(new Option('Depth Anything 3 · Small','da3-small'));setStatus(status,'Depth models unavailable · '+e.message,'error')}
    }
    function refreshTopics(){const t=classifyTopics(current?.source||recordNow()?.source);fillSelect(rgbSel,t.rgb);fillSelect(sensorSel,t.depth,{empty:'No sensor depth topic'});ground.disabled=!t.depth.length;addNode.disabled=!t.depth.length&&!t.rgb.length}
    async function mountStudy(){
      const c=current?.capture;if(!c){study.replaceChildren();return}
      if(studyMounted===c.id)return;studyMounted=c.id;study.replaceChildren(el('p','rw-empty','Reading the recording audit for the depth study…'));
      try{const audit=await requestJson('/api/reconstruction?id='+encodeURIComponent(c.id));if(current?.capture?.id!==c.id)return;study.replaceChildren();
        const {mountDepthReview}=await import('./depth-review-ui.js');D.review=await mountDepthReview(study,c,audit,{hideControls:true});
        D.review?.setModel?.(model.value);D.review?.setTopic?.(rgbSel.value);
      }catch(e){studyMounted=null;study.replaceChildren(el('p','rw-error','Depth study unavailable · '+e.message))}
    }
    model.onchange=()=>D.review?.setModel?.(model.value);rgbSel.onchange=()=>D.review?.setTopic?.(rgbSel.value);
    runStudy.onclick=async()=>{if(!D.review){await mountStudy()}if(!D.review)return;D.review.setModel(model.value);D.review.setTopic(rgbSel.value);D.review.setCount(Number(frames.value)||8);D.review.run()};
    addNode.onclick=()=>{const r=recordNow();if(!r)return;try{const n=api().addDepthEnhancement(r,sensorSel.value||rgbSel.value);setStatus(status,n?'Depth Anything node added to the graph · run it there or below (Run on max included)':'Could not add the node');refreshNodes()}catch(e){setStatus(status,e.message,'error')}};
    ground.onclick=async()=>{
      const r=recordNow();if(!r||!sensorSel.value)return setStatus(status,'Choose a sensor depth topic to ground against','error');
      ground.disabled=true;setStatus(status,'Grounding · Depth Anything + recorded metric depth…','processing');
      try{const rgbTopic=rgbSel.value,depthTopic=sensorSel.value;
      const g=await api().groundDepth({captureId:r.item.id,topic:rgbTopic,depthTopic,model:model.value||'da3-small',maxFrames:Math.max(1,Math.min(32,Number(frames.value)||8)),onStage:s=>setStatus(status,'Grounding · '+s,'processing')});
        // Importing the grounded MCAP focuses it; bring the source recording back into the workspace.
        if(r.source)api().focusTopic(r,rgbTopic||undefined);refreshTopics();if([...sensorSel.options].some(o=>o.value===depthTopic))sensorSel.value=depthTopic;if([...rgbSel.options].some(o=>o.value===rgbTopic))rgbSel.value=rgbTopic;
        setStatus(status,`Grounded metric depth ready · ${g.frames||''} frames · ${g.topic}. The advanced SLAM depth feed now uses it.`,'ready');
        sections.get('viewers').selectDepthFeed?.(JSON.stringify({type:'topic',captureId:g.captureId,topic:g.topic,grounded:true}));
        void compare();
      }catch(e){setStatus(status,'Grounding failed · '+e.message,'error')}finally{ground.disabled=false}
    };
    // NN depth nodes of this recording: status, run, RUN ON MAX (always visible), view.
    const nodesBox=el('div','rw-group rw-nodes');D.body.insertBefore(nodesBox,cmp);
    function refreshNodes(){renderNodeList(nodesBox,recordNow(),n=>n.output==='depth','Depth Anything / depth NN nodes','No depth NN node yet · use “＋ Depth Anything node”.')}
    D.refreshNodes=refreshNodes;
    // ---- comparison ----
    function syncRangeInputs(){const r=sharedDepthRange();if(r&&!lock.checked){near.value=r.near.toFixed(2);far.value=r.far.toFixed(2)}near.disabled=far.disabled=!lock.checked}
    lock.onchange=()=>{try{lockDepthRange(lock.checked,{near:Number(near.value),far:Number(far.value)})}catch(e){lock.checked=false;setStatus(cmpStatus,e.message,'error')}syncRangeInputs()};
    for(const i of [near,far])i.onchange=()=>{if(!lock.checked)return;try{lockDepthRange(true,{near:Number(near.value),far:Number(far.value)})}catch(e){setStatus(cmpStatus,e.message,'error')}};
    let lastDraw=null;
    function draw(p,view,label){
      if(!view){p.c.hidden=true;clearDepthRange('rw-'+label);return}
      const res=paintDepth(p.c,{...view,viewId:'rw-'+label});p.c.hidden=false;
      renderDepthLegend(p.legend,{range:res.range,metric:view.metric,label});
      p.note.textContent=`${view.width}×${view.height} · ${(res.validFraction*100).toFixed(1)}% valid · ${view.note||''}`;
    }
    function redrawCompare(){if(!lastDraw)return;draw(sensorPane,lastDraw.sensor,'sensor');draw(daPane,lastDraw.da,'depth-anything')}
    let rangeQueued=false;onDepthRangeChange(()=>{if(!D.open)return;syncRangeInputs();if(!lastDraw||rangeQueued)return;rangeQueued=true;setTimeout(()=>{rangeQueued=false;redrawCompare()},0)});
    async function readTopicFrame(source,topic,timeSec){
      const entry=[...source.channels].find(([,c])=>c.topic===topic);if(!entry)throw Error(`${topic} is not in the recording`);
      const [id]=entry,timeline=source.chanTimeline.get(id);const match=timeSec!=null?nearestTimelineIndex(timeline,timeSec):{index:0,gap:0};
      const m=await indexedMessage(source,id,match?.index??0),d=decodeMessage(source,id,m);if(!d?.data)throw Error(`${topic}: frame could not be decoded`);
      const bytes=typeof d.data==='string'?Uint8Array.from(atob(d.data),c=>c.charCodeAt(0)):new Uint8Array(d.data);
      return {...depthValuesFromMessage(d,bytes),timeSec:m.timeMs/1000,gapMs:match?Math.round((match.gap||0)*1000):0};
    }
    async function compare(){
      const r=recordNow();if(!r?.source){setStatus(cmpStatus,'Select a recording first','error');return}
      const t=latestPlayhead?.captureId===r.item.id?latestPlayhead.timeMs/1000:null;
      setStatus(cmpStatus,'Decoding sensor depth and Depth Anything at the playhead…','processing');
      const out={sensor:null,da:null},notes=[];
      // Depth Anything first (grounding / NN runs cover sampled frames), then the sensor frame at the
      // SAME capture time, so both panes show the same moment.
      try{out.da=await depthAnythingFrame(r,t);if(!out.da)notes.push('Depth Anything: run the depth study, grounding or a Depth Anything node first')}catch(e){notes.push('Depth Anything: '+e.message)}
      try{if(sensorSel.value){const at=out.da?.timeSec??t;out.sensor=await readTopicFrame(r.source,sensorSel.value,at);const dt=out.da?.timeSec!=null?Math.abs(out.sensor.timeSec-out.da.timeSec)*1000:null;out.sensor.note=`${sensorSel.value} · ${out.sensor.note}${dt!=null?` · Δ${dt.toFixed(0)} ms to Depth Anything`:''}`}else notes.push('no sensor depth topic')}catch(e){notes.push('sensor: '+e.message)}
      lastDraw=out;redrawCompare();syncRangeInputs();
      const both=out.sensor&&out.da;setStatus(cmpStatus,both?(out.da.metric?'Same colormap, same metre range: equal colours = equal distance.':'Depth Anything is RELATIVE here (no grounded affine yet) · same colormap, labelled relative; ground it to compare in metres.'):notes.join(' · '),both?'ready':'error');
    }
    // Metric DA when a grounded affine exists (grounded stream of this recording), else the latest
    // Depth Anything node output (relative float32).
    async function depthAnythingFrame(r,t){
      const a=api();let g=a.groundedFor(r.item.id)[0],gsource=null;
      if(!g){// A grounded MCAP from an earlier session: find it in the catalog and read it WITHOUT
        // importing it into the graph (the catalog does not expose sourceCaptureId, so match the
        // server's "<name>-grounded.mcap" naming for this recording).
        const base=r.item.name.replace(/\.[^.]+$/,''),cat=await requestJson('/api/catalog');
        const item=(cat.items||[]).filter(i=>/^grounded-/.test(i.id)&&i.name===`${base}-grounded.mcap`).at(-1);
        if(item){g={captureId:item.id,topic:'/arachnid/depth_grounded',name:item.name,item};gsource=groundedCache.get(item.id)||await (async()=>{const {IndexedMcapSource}=await import('./reader/scan-viewer.js');const src=await IndexedMcapSource.open(item.url);groundedCache.set(item.id,src);return src})()}
      }
      if(g){const gr=gsource?{source:gsource}:a.record(g.captureId)||await a.openCapture(g.item);if(gr?.source){const f=await readTopicFrame(gr.source,g.topic,t);return {...f,metric:true,units:'m',note:`grounded metric · ${g.topic}${f.gapMs?` · Δ${f.gapMs} ms`:''}`}}}
      const n=a.modelNodes(r.item.id).find(n=>n.output==='depth'&&n.done&&n.job?.result?.frames?.length);
      if(n){const frames=n.job.result.frames,ts=t!=null?BigInt(Math.round(t*1e9)):null;
        const f=ts==null?frames[0]:frames.reduce((b,x)=>{const d=BigInt(x.timestampNs)-ts,ad=d<0n?-d:d;return !b||ad<b.ad?{x,ad}:b},null).x;
        const url=String(f.preview).replace(/-preview\.png$/,'.bin');if(url===f.preview)throw Error('Depth node output has no float32 data');
        const res=await fetch(url);if(!res.ok)throw Error(`GET ${url.split('?')[0]} → HTTP ${res.status}`);
        return {width:f.width,height:f.height,values:float32Depth(await res.arrayBuffer(),f.width,f.height),metric:false,units:'relative',timeSec:Number(f.timestampNs)/1e9,note:`${n.name} · frame ${f.sourceOrdinal+1} · relative`};
      }
      return null;
    }
    reload.onclick=compare;
    document.addEventListener('studio-playhead',e=>{latestPlayhead=e.detail;if(D.open&&lastDraw&&e.detail?.captureId===recordNow()?.item?.id){clearTimeout(D.t);D.t=setTimeout(compare,250)}});
    D.refresh=({changed}={})=>{if(!current){noRecording(study);return}refreshTopics();refreshNodes();if(changed){studyMounted=null;lastDraw=null;D.review=null;void mountStudy()}};
    D.onOpen(({first})=>{if(first)void loadModels();refreshTopics();refreshNodes();void mountStudy();syncRangeInputs()}).onClose(()=>{clearDepthRange('rw-sensor');clearDepthRange('rw-depth-anything')});
    document.addEventListener('workspace-change',()=>{if(D.open)refreshNodes()});
  }

  // ======== POSES ========
  const P=sections.get('poses');
  {
    const list=el('div','rw-group');const colorSel=el('select');colorSel.setAttribute('aria-label','COLMAP colour topic');
    const frames=el('input');frames.type='number';frames.min='8';frames.max='400';frames.value='32';frames.setAttribute('aria-label','COLMAP frames');
    const recover=btn('Recover poses · COLMAP','Reconstruct camera poses from this MCAP colour topic (relative scale until anchored)','btn primary'),status=statusLine(),result=el('div','rw-group');
    const colmap=el('div','rw-group');colmap.append(el('h4','','COLMAP recovery from the recording'),row(labelled('Colour topic',colorSel),labelled('Frames',frames)),row(recover),status,result);
    P.body.append(list,colmap);
    function refresh(){
      const r=recordNow(),a=api();if(!r||!a){noRecording(list);return}
      const t=classifyTopics(r.source),vio=a.detectVio(r.item.id);list.replaceChildren(el('h4','','Pose sources'));
      const add=(k,v,tone='')=>{const p=el('p','rw-kv');p.append(el('b','',k),el('span','',v));if(tone)p.dataset.tone=tone;list.append(p)};
      add('Recorded',t.pose.length?t.pose.map(p=>`${p.topic} (${p.count})`).join(', '):'none in this recording',t.pose.length?'':'warn');
      add('VIO (metric)',vio?vio.topic:'no ARKit/VIO/T265 pose stream',vio?'':'warn');
      const rec=a.recoveryState(r.item.id);add('COLMAP',rec?.state==='done'?`recovered · ${rec.gate||''}`:rec?.state==='processing'?`running · ${rec.stage||''}`:rec?.state==='failed'?`failed · ${rec.error}`:'not run',rec?.state==='failed'?'error':'');
      fillSelect(colorSel,t.rgb.concat(t.thermal),{empty:'No colour topic'});const recording=r.item.kind==='mcap'||r.item.kind==='bag';recover.disabled=!t.rgb.length&&!t.thermal.length||!recording;
      if(!recording)setStatus(status,'COLMAP recovery runs on MCAP or rosbag recordings.','warn');
    }
    recover.onclick=async()=>{
      const r=recordNow();if(!r)return;recover.disabled=true;setStatus(status,'Submitting COLMAP pose recovery…','processing');
      const topic=colorSel.value;
      try{const job=await api().recoverPoses(r,topic,{maxFrames:Math.max(8,Math.min(400,Number(frames.value)||32)),onStage:s=>setStatus(status,'COLMAP · '+s,'processing')});
        // Importing the recovered MCAP focuses it; keep the source recording in the workspace.
        if(r.source)api().focusTopic(r,topic);
        setStatus(status,`Poses recovered · ${job.result?.gate?.reason||'done'}`,'ready');result.replaceChildren(el('p','rw-kv',`Recovered track added as ${job.output?.name||'a new recording'} · shown on the pose map and available as a pose anchor.`));
      }catch(e){setStatus(status,'COLMAP pose recovery failed · '+e.message,'error')}finally{recover.disabled=false;refresh()}
    };
    P.refresh=refresh;P.onOpen(refresh);
  }

  // ======== RECONSTRUCTION & LICHTFELD ========
  const R=sections.get('reconstruction');
  {
    const accHost=el('div','rw-group'),nnBox=el('div','rw-group rw-nodes'),dataset=el('div','rw-group'),train=el('div','rw-group rw-train'),resultsHost=el('div','rw-group');
    accHost.append(el('h4','','Point cloud · budget & voxel'));reconstruction?.mountAccumulation?.(accHost);
    const makeDs=btn('Make metric LichtFeld dataset','From the advanced SLAM feeds: grounded depth + colour + VIO/iPad metric poses','btn'),dsStatus=statusLine();
    const openFull=btn('Dataset & training…','Prepare datasets (COLMAP/SLAM poses) and train on the local Apple GPU or the CUDA worker','btn primary');
    dataset.append(el('h4','','Dataset export'),row(makeDs,openFull),dsStatus);
    const trainBtn=btn('Load training controls','Worker status, datasets, local Apple GPU + CUDA runs (network calls start here)','btn');train.append(el('h4','','Train · local or CUDA'),trainBtn);
    resultsHost.append(el('h4','','Trained results'));reconstruction?.mountResults?.(resultsHost);
    R.body.append(accHost,dataset,nnBox,train,resultsHost);
    makeDs.onclick=async()=>{try{const v=sections.get('viewers'),entry=v.advancedEntryResolved?await v.advancedEntryResolved():v.advancedEntry();makeDs.disabled=true;setStatus(dsStatus,'Preparing metric LichtFeld dataset…','processing');
      const job=await api().makeDataset(entry,{onStage:s=>setStatus(dsStatus,'Dataset · '+s,'processing')});
      setStatus(dsStatus,`Metric LichtFeld dataset ready · ${job.datasetId} · ${job.dataset?.frames||''} frames · ${job.dataset?.points3D||''} seeds (${job.dataset?.scaleSource||'vio'})`,'ready')}
      catch(e){setStatus(dsStatus,e.message,'error')}finally{makeDs.disabled=false}};
    openFull.onclick=()=>{if(current)api()?.showReconstruction(current.capture,{focusPrepare:true})};
    let trainMounted=null;
    trainBtn.onclick=async()=>{const c=current?.capture;if(!c)return;trainMounted=c.id;train.replaceChildren(el('h4','','Train · local or CUDA'));const host=el('div');train.append(host);
      try{const {mountReconstructionRun}=await import('./reconstruction-run-ui.js');R.run?.dispose?.();R.run=mountReconstructionRun(host,c,{onCompleted:async()=>reconstruction?.refreshResults?.()})}catch(e){host.append(el('p','rw-error',e.message))}};
    function refresh({changed}={}){
      if(!current){noRecording(nnBox);return}
      renderNodeList(nnBox,recordNow(),()=>true,'NN nodes · run on max','No NN node on this recording yet. Add one from an image topic (NN＋) or the Depth section.');
      if(changed&&trainMounted&&trainMounted!==current.capture.id){R.run?.dispose?.();R.run=null;trainMounted=null;train.replaceChildren(el('h4','','Train · local or CUDA'),trainBtn)}
      reconstruction?.onRecording?.();
    }
    R.refresh=refresh;R.onOpen(()=>{refresh({});reconstruction?.onOpen?.()}).onClose(()=>reconstruction?.onClose?.());
    document.addEventListener('workspace-change',()=>{if(R.open)renderNodeList(nnBox,recordNow(),()=>true,'NN nodes · run on max','No NN node on this recording yet. Add one from an image topic (NN＋) or the Depth section.')});
  }

  // ======== ANNOTATIONS ======== (annotation-workspace.js is imported on first open)
  const A=sections.get('annotations');
  if(A){
    let mounted=null,pending=null;
    document.addEventListener('annotation-select',e=>{pending=e.detail;mounted?.select(e.detail)});
    A.refresh=()=>mounted?.refresh();
    A.onOpen(async()=>{
      if(!mounted){A.body.replaceChildren(el('p','rw-empty','Loading annotations…'));
        try{const {mountAnnotationSection}=await import('./annotation-workspace.js');mounted=mountAnnotationSection(A,{recordNow,current:()=>current});if(pending)mounted.select(pending)}
        catch(e){A.body.replaceChildren(el('p','rw-error','Annotations unavailable · '+e.message));return}}
      mounted.refresh();
    });
  }

  // A list of model nodes with an always-visible "Run on max" that explains itself when refused.
  function renderNodeList(box,record,filter,title,empty){
    box.replaceChildren(el('h4','',title));const a=api();if(!a||!record){box.append(el('p','rw-empty','Select a recording first.'));return}
    const nodes=a.modelNodes(record.item.id).filter(filter);if(!nodes.length){box.append(el('p','rw-empty',empty));return}
    for(const n of nodes){
      const item=el('article','rw-node');const head=el('div','rw-node-head');head.append(el('b','',n.name),el('small','',`${n.topic} → ${n.output}`));
      const st=el('p','rw-status',n.status);st.dataset.tone=n.state==='failed'?'error':n.busy?'processing':n.done?'ready':'';
      if(n.tiling?.grid)head.append(el('small','rw-tiling',`${n.tiling.grid[0]}×${n.tiling.grid[1]} tiles · overlap ${n.tiling.overlap} · ${n.tiling.merge}`));
      const run=btn('Run topic','Run this NN on the imported topic on this computer','btn'),max=btn(n.maxLabel||'Run on max',n.maxTitle||'Run the entire topic on the RTX 2080 (scanstation2) against the full-res scan','btn'),frameMax=btn('Frame on max','Run the frame in view on the RTX 2080 against the full-res scan','btn'),view=btn('View PRE / POST','Show the result in the review dock','btn'),cfg=btn('Settings','Open this node’s settings (model, tiling, frame range)','btn');
      max.dataset.runMax='';run.disabled=max.disabled=frameMax.disabled=n.busy;view.disabled=!n.done;
      run.onclick=()=>a.runNode(n.id);max.onclick=()=>a.runOnMax(n.id);frameMax.onclick=()=>a.runOnMax(n.id,{frame:true});view.onclick=()=>a.viewNode(n.id);cfg.onclick=()=>a.configureNode(n.id);
      item.append(head,st,row(run,max,frameMax,view,cfg));if(n.maxError&&n.maxError!==n.status){const e=el('p','rw-status',n.maxError);e.dataset.tone='error';item.append(e)}
      box.append(item);
    }
  }
  return {sections,current:()=>current};
}
