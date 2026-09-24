// Annotation node (graph card). Input: a completed NN / Transformer node run with
// JSON output. The node draws the model's annotations per frame (server-rendered overlay with a count
// legend), counts them per class at its confidence threshold / class filter / minimum area, and exports
// a training dataset in the chosen output mode (colored, masked, JSON or all three).
// The recording workspace "Annotations" section drives the same node state through `controller`.
import {ANNOTATION_MODES,annotationDefaults,normalizeAnnotationConfig,exportSettings,settingsQuery,countsLabel,nearestFrameIndex,frameIndexForOrdinal,reviewJob} from './annotation-state.js';

async function requestJson(url,options){
  const r=await fetch(url,options);let data=null;try{data=await r.json()}catch{}
  if(!r.ok){const method=(options?.method||'GET').toUpperCase();throw Object.assign(Error(data?.error||`${method} ${url.split('?')[0]} → HTTP ${r.status}${r.status===403?' · forbidden by the gateway/auth proxy':''}`),{status:r.status})}
  if(data===null)throw Error(`${url.split('?')[0]} returned a non-JSON response`);return data;
}
const emit=(id)=>document.dispatchEvent(new CustomEvent('annotation-node-change',{detail:id}));

export function mountAnnotationNodes({card,connect,redraw,registerPort,modelNodes,viewResult,getViewedFrame,canEdit=()=>true,onCreate=()=>{},openWorkspace=()=>{}}){
  const nodes=new Map();
  function status(n,text,tone=''){const p=n.node.querySelector('[data-an-status]');p.textContent=text||'';p.dataset.tone=tone}
  function modelInfo(n){return n.modelNodeId?modelNodes.describe(n.modelNodeId):null}
  function runIdOf(n){const info=modelInfo(n);return info?.done&&info.outputKind==='json'?info.runId:null}
  function sourceProblem(n){
    const info=modelInfo(n);if(!n.modelNodeId||!info)return 'Connect a completed NN / Transformer node (JSON output) to the input port';
    if(info.outputKind!=='json')return 'Set the NN node output to “JSON” (instances) and run it; overlay/labels outputs carry no per-instance data';
    if(!info.done)return 'Run the connected NN node, then its annotations appear here';return '';
  }
  function currentFrame(n){return n.summary?.frames?.[n.frameIndex]||null}
  function paint(n){
    if(n.removed)return;const s=n.summary,problem=sourceProblem(n),frame=currentFrame(n);
    n.node.querySelector('[data-an-source]').textContent=n.modelNodeId&&modelInfo(n)?`${modelInfo(n).name||'NN node'} · ${modelInfo(n).topic}`:'No NN input';
    const mode=n.node.querySelector('[data-an-mode]');if(mode.value!==n.config.mode)mode.value=n.config.mode;
    const conf=n.node.querySelector('[data-an-conf]');if(document.activeElement!==conf)conf.value=n.config.confidence;
    const area=n.node.querySelector('[data-an-area]');if(document.activeElement!==area)area.value=n.config.minArea;
    const chips=n.node.querySelector('[data-an-classes]');chips.replaceChildren();
    for(const c of s?.source?.classes||[]){const l=document.createElement('label');l.className='annot-chip';l.style.setProperty('--chip',c.color);const box=document.createElement('input');box.type='checkbox';box.checked=!n.config.classes||n.config.classes.includes(c.id);box.setAttribute('aria-label',`Count class ${c.name}`);box.onchange=()=>toggleClass(n,c.id,box.checked);l.append(box,document.createTextNode(c.name));chips.append(l)}
    const counts=n.node.querySelector('[data-an-counts]');
    counts.textContent=s?`${frame?`Frame ${frame.sourceOrdinal+1}: ${countsLabel(frame.counts,s.selected)}`:''}${frame?' · ':''}Run: ${s.total} in ${s.framesWithDetections}/${s.frames.length} frames`:'';
    const busy=n.exportJob&&['processing','cancelling'].includes(n.exportJob.state);
    n.node.classList.toggle('busy',!!busy||!!n.loading);n.node.classList.toggle('complete',n.exportJob?.state==='done');n.node.classList.toggle('error',!!n.error||n.exportJob?.state==='failed');
    if(problem)status(n,problem,'warn');else if(n.error)status(n,n.error,'error');else if(n.loading)status(n,'Counting annotations…','processing');
    else if(busy)status(n,`${n.exportJob.stage||'Exporting'}${n.exportJob.total?` · ${n.exportJob.completed||0}/${n.exportJob.total}`:''}`,'processing');
    else if(n.exportJob?.state==='done')status(n,`Exported · ${n.exportJob.result.frameCount} frames · ${n.exportJob.result.instances} instances · ${n.exportJob.result.outputs.join(' + ')}`,'ready');
    else if(n.exportJob?.state==='failed')status(n,'Export failed · '+n.exportJob.error,'error');
    else status(n,s?`Threshold ≥ ${s.effectiveConfidence.toFixed(2)}${s.effectiveConfidence>n.config.confidence?' (model run floor)':''}`:'');
    for(const sel of ['[data-an-view]','[data-an-export]'])n.node.querySelector(sel).disabled=!!problem||!s||!!busy;
    n.node.querySelector('[data-an-cancel]').hidden=!busy;
    const dl=n.node.querySelector('[data-an-download]');dl.hidden=n.exportJob?.state!=='done';if(!dl.hidden){dl.href=n.exportJob.artifacts.dataset;dl.textContent='Download dataset.tar'}
    redraw();
  }
  let refreshTimer=new Map();
  function scheduleRefresh(n,delay=180){clearTimeout(refreshTimer.get(n.id));refreshTimer.set(n.id,setTimeout(()=>void refresh(n),delay))}
  async function refresh(n){
    if(n.removed)return;const runId=runIdOf(n);n.attemptedRunId=runId;
    if(!runId){n.summary=null;n.runId=null;n.error='';paint(n);emit(n.id);return}
    const query=settingsQuery(n.config),token=Symbol();n.token=token;n.loading=true;paint(n);
    try{const s=await requestJson(`/api/annotations/source/${runId}?${query}`);if(n.token!==token||n.removed)return;
      const keepOrdinal=currentFrame(n)?.sourceOrdinal;n.summary=s;n.runId=runId;n.error='';
      if(keepOrdinal!=null){const i=frameIndexForOrdinal(s.frames,keepOrdinal);n.frameIndex=i>=0?i:0}else{const first=s.frames.findIndex(f=>f.total>0);n.frameIndex=Math.max(0,first)}
      if(n.showing)showOverlay(n,{seek:false});
    }catch(e){if(n.token!==token)return;n.summary=null;n.error=e.message}
    finally{if(n.token===token){n.loading=false;paint(n);emit(n.id)}}
  }
  function toggleClass(n,id,on){const all=(n.summary?.source?.classes||[]).map(c=>c.id),set=new Set(n.config.classes||all);on?set.add(id):set.delete(id);const list=[...set].sort((a,b)=>a-b);n.config={...n.config,classes:list.length===all.length?null:list};scheduleRefresh(n,0)}
  function update(id,patch){const n=nodes.get(id);if(!n)throw Error('Annotation node unavailable');n.config=normalizeAnnotationConfig({...n.config,...patch});paint(n);scheduleRefresh(n);return n.config}
  function setFrame(id,index,{review=true}={}){const n=nodes.get(id);if(!n?.summary)return;n.frameIndex=Math.max(0,Math.min(n.summary.frames.length-1,index));paint(n);emit(n.id);if(review&&n.showing)showOverlay(n,{seek:false})}
  function showOverlay(n,{seek=true}={}){
    if(!n.summary)return;const info=modelInfo(n);n.showing=true;
    const job=reviewJob(n.summary,{runId:n.runId,output:info?.output,modelName:info?.name,config:n.config}),frame=job.result.frames[n.frameIndex];
    // Seek the review dock to THIS node's frame (the dock seeks to the processed frame nearest its own
    // playhead), then hand it every frame so scrubbing the dock keeps drawing the overlay.
    if(seek&&frame)viewResult?.({...job,result:{frames:[frame]}},{seekProcessed:true});
    viewResult?.(job,{seekProcessed:false});
  }
  async function exportDataset(n){
    if(!canEdit()){window.toast('Workspace is opening. Export after restoration finishes.');return}
    const runId=runIdOf(n);if(!runId){window.toast(sourceProblem(n));return}
    n.exportJob={state:'processing',stage:'Submitting'};paint(n);emit(n.id);
    try{n.exportJob=await requestJson('/api/annotations/exports',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({runId,nodeId:n.id,settings:exportSettings(n.config)})});paint(n);emit(n.id);await poll(n)}
    catch(e){n.exportJob={state:'failed',error:e.message};paint(n);emit(n.id)}
  }
  async function poll(n){
    while(!n.removed&&['processing','cancelling'].includes(n.exportJob?.state)){await new Promise(r=>setTimeout(r,900));if(n.removed)return;n.exportJob=await requestJson('/api/annotations/exports/'+n.exportJob.id);paint(n);emit(n.id)}
    if(n.exportJob?.state==='done'){n.config.lastExportId=n.exportJob.id;window.toast(`Annotation dataset ready · ${n.exportJob.result.frameCount} frames`);document.dispatchEvent(new Event('workspace-change'))}
  }
  function attachModel(id,modelNodeId){
    const n=nodes.get(id);if(!n)throw Error('Annotation node unavailable');const info=modelNodes.describe(modelNodeId);if(!info)throw Error('Connect an NN / Transformer node output');
    if(n.exportJob&&['processing','cancelling'].includes(n.exportJob.state))throw Error('Wait for or cancel the export before changing the input');
    n.inputEdge?.disconnect?.();n.modelNodeId=modelNodeId;const modelNode=document.querySelector(`[data-model-node-id="${modelNodeId}"]`);
    n.inputEdge=modelNode?connect(modelNode,n.node,'annotation-input-edge',{onDisconnect:()=>detach(n)}):null;n.summary=null;n.exportJob=null;paint(n);void refresh(n);document.dispatchEvent(new Event('workspace-change'));
  }
  function detach(n){n.inputEdge=null;n.modelNodeId=null;n.summary=null;n.runId=null;paint(n);emit(n.id);document.dispatchEvent(new Event('workspace-change'))}
  function add(record,{modelNodeId=null,saved=null,restoring=false}={}){
    if(!restoring&&!canEdit()){window.toast('Workspace is opening. Add the node after restoration finishes.');return null}
    const id=saved?.id||crypto.randomUUID();if(nodes.has(id))return nodes.get(id);
    const anchor=modelNodeId?document.querySelector(`[data-model-node-id="${modelNodeId}"]`):record.node;
    const node=card('Annotations','',(anchor?.offsetLeft||record.x||0)+360,(anchor?.offsetTop||record.y||0)+20,'annotation');
    node.dataset.annotationNodeId=id;node.classList.add('annotation-node');node.style.width='300px';
    node.querySelector('.body').innerHTML=`<span class="annot-badge">ANNOTATIONS · COUNT · EXPORT</span><small data-an-source></small>
      <div class="annot-fields"><label>Output<select data-an-mode aria-label="Annotation output mode">${ANNOTATION_MODES.map(([v,t])=>`<option value="${v}">${t}</option>`).join('')}</select></label>
      <label>Conf ≥<input data-an-conf type="number" min="0" max="1" step="0.05" aria-label="Annotation confidence threshold"></label><label>Min px<input data-an-area type="number" min="0" step="1" aria-label="Minimum instance area in pixels"></label></div>
      <div class="annot-chips" data-an-classes aria-label="Class filter"></div><p class="annot-counts" data-an-counts role="status"></p><p class="annot-status" data-an-status></p>
      <div class="nn-node-actions"><button class="btn" data-an-workspace>Open in workspace</button><button class="btn" data-an-view>Show overlay</button><button class="btn primary" data-an-export>Export dataset</button><button class="btn" data-an-cancel hidden>Cancel</button><a class="btn" data-an-download hidden download></a></div>`;
    const n={id,node,record,modelNodeId:null,config:normalizeAnnotationConfig(saved?.config||annotationDefaults()),summary:null,frameIndex:0,exportJob:null,attemptedRunId:null};
    nodes.set(id,n);record.nodes.add(node);
    registerPort(node,'in',{kind:'annotation',nodeId:id},'Annotation input · a completed NN node with JSON output');
    const q=s=>node.querySelector(s);
    q('[data-an-mode]').onchange=e=>{update(id,{mode:e.target.value});document.dispatchEvent(new Event('workspace-change'))};
    q('[data-an-conf]').onchange=e=>update(id,{confidence:Math.max(0,Math.min(1,Number(e.target.value)||0))});
    q('[data-an-area]').onchange=e=>update(id,{minArea:Math.max(0,Math.round(Number(e.target.value)||0))});
    q('[data-an-view]').onclick=()=>showOverlay(n);q('[data-an-export]').onclick=()=>exportDataset(n);
    q('[data-an-workspace]').onclick=()=>openWorkspace(n.record,id);
    q('[data-an-cancel]').onclick=async()=>{try{n.exportJob=await requestJson(`/api/annotations/exports/${n.exportJob.id}/cancel`,{method:'POST'});paint(n)}catch(e){window.toast(e.message)}};
    q('.head button').onclick=()=>{if(n.exportJob&&['processing','cancelling'].includes(n.exportJob.state)){window.toast('Cancel the export before removing this node');return}discard(n);document.dispatchEvent(new Event('workspace-change'))};
    if(saved?.box){Object.assign(node.style,{left:saved.box.x+'px',top:saved.box.y+'px'});if(saved.box.width)node.style.width=saved.box.width+'px'}
    paint(n);
    if(modelNodeId)attachModel(id,modelNodeId);
    if(!restoring)onCreate({node,record});
    if(saved?.config?.lastExportId)requestJson('/api/annotations/exports/'+saved.config.lastExportId).then(job=>{if(n.removed)return;n.exportJob=job;paint(n);emit(n.id);if(['processing','cancelling'].includes(job.state))void poll(n)}).catch(()=>{});
    document.dispatchEvent(new Event('workspace-change'));return n;
  }
  function discard(n){n.inputEdge?.disconnect?.();n.removed=true;nodes.delete(n.id);n.node.remove();emit(n.id);redraw()}
  // A connected NN node finishing (or being reconfigured) changes the annotation source.
  document.addEventListener('workspace-change',()=>{for(const n of nodes.values()){const runId=runIdOf(n);if(runId!==(n.attemptedRunId??null)&&!n.loading)scheduleRefresh(n,0);else paint(n)}});
  // Follow the review playhead: counts on the card track the frame being viewed.
  document.addEventListener('studio-playhead',e=>{const d=e.detail;if(!d)return;for(const n of nodes.values()){if(!n.summary||n.summary.source.captureId!==d.captureId||n.follow===false)continue;const viewed=getViewedFrame?.();let i=viewed?.captureId===d.captureId&&viewed.topic===n.summary.source.topic?frameIndexForOrdinal(n.summary.frames,viewed.frameIndex):-1;if(i<0)i=nearestFrameIndex(n.summary.frames,String(BigInt(Math.round(d.timeMs*1e3))*1000n));if(i>=0&&i!==n.frameIndex){n.frameIndex=i;paint(n);emit(n.id)}}});
  const view=n=>n&&{id:n.id,captureId:n.record.item.id,modelNodeId:n.modelNodeId,runId:n.runId,config:structuredClone(n.config),summary:n.summary,frameIndex:n.frameIndex,exportJob:n.exportJob?structuredClone(n.exportJob):null,
    loading:!!n.loading,error:n.error||'',problem:sourceProblem(n),follow:n.follow!==false,frameUrl:(index,product='colored')=>n.runId?`/api/annotations/source/${n.runId}/frames/${index}.png?${settingsQuery(n.config)}${product==='colored'?'':'&product='+product}`:null};
  return {
    add,attachModel,has:id=>nodes.has(id),
    list:captureId=>[...nodes.values()].filter(n=>!n.removed&&(captureId==null||n.record.item.id===captureId)).map(view),
    get:id=>view(nodes.get(id)),update,setFrame,setFollow(id,on){const n=nodes.get(id);if(n){n.follow=!!on;emit(id)}},
    showOverlay:id=>{const n=nodes.get(id);if(n)showOverlay(n)},exportDataset:id=>{const n=nodes.get(id);if(n)return exportDataset(n)},
    cancelExport:id=>nodes.get(id)?.node.querySelector('[data-an-cancel]').click(),refresh:id=>{const n=nodes.get(id);if(n)return refresh(n)},
    capture:()=>[...nodes.values()].map(n=>({id:n.id,captureId:n.record.item.id,box:{x:n.node.offsetLeft,y:n.node.offsetTop,width:n.node.offsetWidth},config:{...n.config,lastExportId:n.exportJob?.state==='done'?n.exportJob.id:n.config.lastExportId||null}})),
    removeRecord(record){for(const n of [...nodes.values()])if(n.record===record)discard(n)},
    clear(){for(const n of [...nodes.values()])discard(n)},
  };
}
