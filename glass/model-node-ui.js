import {modelFileError,uploadModelFile} from './segmentation-models-ui.js';
import {availableModelOutputs,modelNodeDefaults,modelNodeProblem,modelNodeRequest,modelNodeStorageKey,restoreNodeConfigs,normalizeTiling,parsePerClassConf,formatPerClassConf,tilingPreset,tilingCost,tilingLabel,runStageLabel,TILING_DEFAULTS,depthNodeModel,RESEARCH_ONLY_NOTICE} from './model-node-state.js';

export function mountModelNodes({card,connect,redraw,ensureCollector,weave,viewTopic,viewResult,getViewedFrame,registerPort,canEdit=()=>true,onCreate=()=>{}}) {
  const nodes=new Map();let editing=null,models=[];
  const OUTPUT_MIME='application/x-arachnid-model-output',wiredCollectors=new WeakSet();
  function wireCollector(collector){
    if(wiredCollectors.has(collector))return;wiredCollectors.add(collector);
    collector.addEventListener('dragover',e=>{if(!e.dataTransfer.types.includes(OUTPUT_MIME))return;e.preventDefault();e.stopImmediatePropagation();collector.classList.add('drop-ready')},true);
    collector.addEventListener('drop',e=>{if(!e.dataTransfer.types.includes(OUTPUT_MIME))return;e.preventDefault();e.stopImmediatePropagation();collector.classList.remove('drop-ready');const n=nodes.get(e.dataTransfer.getData(OUTPUT_MIME));if(n?.job?.state==='done'&&!n.connected)void link(n)},true);
  }
  const dialog=document.createElement('dialog');dialog.id='nn-dialog';
  dialog.innerHTML=`<form id="nn-form"><div class="nn-heading"><div><small>TOPIC OPERATION</small><h2>NN / Transformer</h2></div><button class="btn" type="button" data-close>Close</button></div>
    <p data-input class="nn-input-label"></p>
    <div class="nn-fields"><label>Runtime<select name="adapter"><option value="auto">YOLO / SegFormer / RF-DETR · checkpoint</option><option value="rfdetr">RF-DETR · checkpoint</option><option value="depth-anything">Depth Anything 3 · Small</option><option value="onnx">Custom NN / Transformer · ONNX</option></select></label>
    <label data-weights>Model weights<select name="modelId" aria-label="Node model"><option value="">Choose weights…</option></select></label></div>
    <div class="nn-upload" data-weights><button type="button" class="btn" data-upload>Upload model…</button><button type="button" class="btn" data-rescan>Refresh models</button><input type="file" accept=".pt,.pth,.onnx" aria-label="Upload node model file" hidden><small data-upload-status role="status">Drop a .pt, .pth or .onnx here.</small></div>
    <p data-model-note class="nn-help"></p><div class="nn-fields"><label>Output<select name="output"></select></label><label>WEAVE routing<select name="route"><option value="add">Add output topic</option><option value="replace">Replace source topic</option></select></label></div>
    <label>Output topic<input name="outputTopic" spellcheck="false" aria-label="Model output topic"></label>
    <div class="nn-fields"><label>Input size<input name="imgsz" type="number" min="140" max="1024" step="1"></label><label>Confidence<input name="confidence" type="number" min="0" max="1" step="0.05"></label><label>Device · this computer<select name="device"><option value="auto">Automatic</option><option value="mps">Apple GPU · MPS</option><option value="cpu">CPU</option></select></label></div>
    <details><summary>Frame range & sampling</summary><div class="nn-fields"><label>Start · seconds<input name="startSec" type="number" min="0" step="0.01"></label><label>Duration · 0 = all<input name="durationSec" type="number" min="0" step="0.01"></label><label>Stride<input name="stride" type="number" min="1" step="1"></label><label>Max frames · 0 = all<input name="maxFrames" type="number" min="0" step="1"></label></div><p class="nn-help">Preview processes one frame. Replacing a feed requires every source frame in the collector’s time window. Samples can be added as a separate topic.</p></details>
    <details data-tiling><summary>Tiled inference · small defects</summary><div class="nn-fields"><label>Tiling<select name="tilingPreset" aria-label="Tiling"><option value="off">Off</option><option value="2x2">2 × 2</option><option value="3x3">3 × 3</option><option value="custom">Custom</option></select></label><label data-tiling-custom>Columns<input name="tilingCols" type="number" min="1" max="16" step="1" aria-label="Tile columns"></label><label data-tiling-custom>Rows<input name="tilingRows" type="number" min="1" max="16" step="1" aria-label="Tile rows"></label><label data-tiling-on>Overlap <output data-tiling-overlap-value>0.20</output><input name="tilingOverlap" type="range" min="0" max="0.45" step="0.05" aria-label="Tile overlap"></label><label data-tiling-on>Merge<select name="tilingMerge" aria-label="Tile merge"><option value="stitch">Stitch · seam-aware instances / feathered masks</option><option value="nms">NMS · class-aware boxes (browser parity)</option><option value="concat">Concat · keep every tile detection</option><option value="mean">Mean · average tile probabilities (semantic)</option><option value="max">Max · per-pixel max (semantic)</option></select></label><label data-tiling-on>Merge IoU<input name="tilingIou" type="number" min="0.05" max="1" step="0.05" aria-label="Tile merge IoU"></label></div><label data-tiling-on>Per-class confidence · optional<input name="tilingPerClass" placeholder="screws=0.2, water=0.6" spellcheck="false" aria-label="Per-class confidence"></label><p class="nn-help" data-tiling-cost></p><p class="nn-help">Each frame is split into overlapping tiles (the same placement as the browser runner), each run at the model input size, mapped back to full-frame pixels and merged. Stitch drops seam-cut partials the neighbouring tile saw whole and joins objects across seams; NMS is plain class-aware box NMS. Merges that do not fit the model type fall back to its default (instances NMS, semantic stitch). Applies to Preview frame, Run topic and Run on max.</p></details>
    <details data-onnx><summary>ONNX input & output contract</summary><div class="nn-fields"><label>Task<select name="onnxTask"><option value="segmentation">Segmentation</option><option value="depth">Relative depth</option><option value="image">Image to image</option><option value="tensor">Tensor / JSON</option></select></label><label>Input layout<select name="onnxLayout"><option>NCHW</option><option>NHWC</option></select></label><label>Output layout<select name="onnxOutputLayout"><option>NCHW</option><option>NHWC</option></select></label><label>Pixel scale<input name="onnxScale" type="number" step="any"></label><label>Mean · RGB<input name="onnxMean" placeholder="0, 0, 0"></label><label>Standard deviation · RGB<input name="onnxStd" placeholder="1, 1, 1"></label><label>Input name · optional<input name="onnxInputName"></label><label>Output name · optional<input name="onnxOutputName"></label></div><p class="nn-help">Use the model’s actual preprocessing. ONNX accepts compatible image networks; unsupported shapes and extra required inputs are reported.</p></details>
    <p data-error role="alert" hidden></p><div class="nn-dialog-actions"><button class="btn primary" type="submit">Save node</button><span class="nn-help">Weights stay in the local model registry.</span></div></form>`;
  document.body.append(dialog);const $=s=>dialog.querySelector(s),form=$('form'),field=n=>form.elements.namedItem(n);
  for(const select of dialog.querySelectorAll('select'))if(!select.hasAttribute('aria-label'))select.setAttribute('aria-label',select.labels?.[0]?.firstChild?.textContent||select.name);
  document.addEventListener('model-node-settings',e=>{const n=nodes.get(e.detail);if(n)configure(n)});
  document.addEventListener('model-node-preview',e=>{const n=nodes.get(e.detail);if(n&&!['processing','cancelling'].includes(n.job?.state))void run(n,true)});
  document.addEventListener('weave-model-disconnected',e=>{for(const n of nodes.values())if(n.job?.id===e.detail)disconnectOutput(n)});
  async function json(url,options){const r=await fetch(url,options);let data=null;try{data=await r.json()}catch{}
    if(!r.ok){const method=(options?.method||'GET').toUpperCase(),path=url.split('?')[0];throw Object.assign(Error(data?.error||`${method} ${path} → HTTP ${r.status}${r.status===403?' · forbidden by the gateway/auth proxy':''}`),{status:r.status,endpoint:`${method} ${path}`})}
    if(data===null)throw Error(`${url.split('?')[0]} returned a non-JSON response`);return data}
  const issue=text=>{$('[data-error]').textContent=text;$('[data-error]').hidden=!text};
  function save(record){
    const configs=[...nodes.values()].filter(n=>n.record===record&&!n.removed).map(n=>({...n.config,x:n.node.offsetLeft,y:n.node.offsetTop,lastJobId:n.job?.id||n.config.lastJobId||null,connected:!!n.connected}));
    try{localStorage.setItem(modelNodeStorageKey(record.item.id),JSON.stringify(configs))}catch{window.toast('Model nodes could not be saved in this browser')}
    document.dispatchEvent(new Event('workspace-change'));
  }
  function inputProblem(n){if(n.config.depthEnhancement&&n.config.depthReferenceConnected===false)return 'Depth reference disconnected · connect the sensor depth topic';if(n.config.requiresAlignedColor)return 'Requires aligned RGB input · connect its topic to this node. Raw depth is not an RGB model input.';if(n.config.inputConnected===false)return 'Input disconnected · connect an RGB image topic';return ''}
  function disconnectOutput(n){if(n.connected&&n.job?.id)weave.disconnectModel(n.job.id);n.connected=false;n.outputEdge?.disconnect?.();n.outputEdge=null;paint(n);save(n.record)}
  function disconnectInput(n){disconnectOutput(n);n.inputEdge?.disconnect?.();n.inputEdge=null;n.config.inputConnected=false;paint(n);save(n.record)}
  function disconnectDepthReference(n){disconnectOutput(n);n.referenceEdge?.disconnect?.();n.referenceEdge=null;n.config.depthReferenceConnected=false;paint(n);save(n.record)}
  function attachDepthReference(id,record,topic){const n=nodes.get(id);if(!n?.config.depthEnhancement)throw Error('This node has no depth reference input');if(n.record!==record)throw Error('Use depth and RGB from the same recording');if(n.submitting||['processing','cancelling'].includes(n.job?.state))throw Error('Wait for or cancel this job before changing its reference');const source=record.topics.get(topic);if(source?.dataset.depthInput!=='true')throw Error('Connect a sensor depth image to the depth reference port');disconnectDepthReference(n);n.config.depthSourceTopic=topic;n.config.depthReferenceConnected=true;n.referenceEdge=connect(source,n.node,'model-depth-reference-edge',{onDisconnect:()=>disconnectDepthReference(n)});paint(n);save(record)}
  function sameCameraRgb(record,depthTopic){
    if(!record.source?.channels)return null;
    // Native librealsense bags index depth/color under distinct sensor IDs.
    // Match only the exact device family and image-data topic shape; this is
    // stream association, not evidence of pixel alignment or depth fusion.
    const device=/^\/(device_\d+)\/sensor_\d+\/Depth_\d+\/image\/data$/.exec(depthTopic)?.[1];
    const camera=/^(.*)\/depth(?:\/|$)/i.exec(depthTopic)?.[1];
    const channels=[...record.source.channels];
    if((!device&&!camera)||!channels.some(([,c])=>c.topic===depthTopic))return null;
    const sameFamily=topic=>device
      ? /^\/(device_\d+)\/sensor_\d+\/Color_\d+\/image\/data$/.exec(topic)?.[1]===device
      : /^(.*)\/(?:color|rgb)(?:\/|$)/i.exec(topic)?.[1]===camera;
    const candidates=[...record.topics].filter(([topic,node])=>node.dataset.rgbInput==='true'&&sameFamily(topic)&&channels.some(([id,c])=>c.topic===topic&&record.source.chanTimeline?.get(id)?.length));
    return candidates.length===1?candidates[0][0]:null;
  }
  function attachInput(id,record,topic){const n=nodes.get(id);if(!n)throw Error('Model node is unavailable');if(n.config.depthEnhancement&&n.record!==record)throw Error('Use aligned RGB from the same recording as the depth reference');if(n.submitting||['processing','cancelling'].includes(n.job?.state))throw Error('Wait for or cancel this job before changing its input');const source=record.topics.get(topic);if(source?.dataset.rgbInput!=='true')throw Error('Connect an RGB image topic. Depth, normals and tensors are not RGB input.');disconnectInput(n);const old=n.record;old.nodes.delete(n.node);record.nodes.add(n.node);n.record=record;n.config={...n.config,captureId:record.item.id,topic,inputConnected:true,requiresAlignedColor:false,lastJobId:null};n.job=null;n.inputEdge=connect(source,n.node,'model-input-edge',{onDisconnect:()=>disconnectInput(n)});paint(n);save(old);save(record)}
  function modelName(n){if(n.config.adapter==='depth-anything'){const m=depthNodeModel(n.config.modelId);return m.name+(m.researchOnly?' · '+RESEARCH_ONLY_NOTICE:'')}return models.find(m=>m.id===n.config.modelId)?.name||n.job?.model?.name||n.config.modelId.split('/').at(-1)||(n.config.requiredModel?'Relink · '+n.config.requiredModel:'Choose a model')}
  function paint(n){
    if(n.removed)return;const busy=n.submitting||['processing','cancelling'].includes(n.job?.state),done=n.job?.state==='done';
    n.node.classList.toggle('busy',busy);n.node.classList.toggle('complete',done);n.node.classList.toggle('error',n.job?.state==='failed');
    n.node.querySelector('.head b').textContent=modelName(n);n.node.querySelector('[data-nn-input]').textContent=n.config.inputConnected===false?'RGB input disconnected':n.config.topic;const ref=n.node.querySelector('[data-nn-depth-reference]');ref.hidden=!n.config.depthEnhancement;ref.textContent=n.config.depthEnhancement?`Depth reference${n.config.depthReferenceConnected===false?' (disconnected)':''}: ${n.config.depthSourceTopic}`:'';
    n.node.querySelector('[data-nn-output]').textContent=(n.config.depthEnhancement?'Relative depth from RGB · sensor depth reference only; no depth fusion. ':'')+`${n.config.output} → ${n.config.route==='replace'?'replace '+n.config.topic:n.config.outputTopic}${n.config.tiling?.grid?` · ${tilingLabel(n.config.tiling)}`:''}`;
    const frameCount=n.job?.result?.frames?.length??n.job?.result?.frameCount??0;
    const remote=n.job?.remote,remoteStage=remote&&busy?`RTX 2080 · ${runStageLabel(n.job.stage)||remote.phase}${Number.isFinite(n.job.completed)&&n.job.total?` · ${n.job.completed}/${n.job.total}`:''}`:'';
    n.node.querySelector('[data-nn-status]').textContent=inputProblem(n)||n.maxNotice||(n.job?.error?(remote?.phase==='busy'?n.job.error:(remote?'Run on max failed · ':'')+n.job.error):'')|| (busy?remoteStage||(n.job?.stage?`${runStageLabel(n.job.stage)}${Number.isFinite(n.job.completed)&&n.job.total?` · ${n.job.completed}/${n.job.total}`:''}`:'Submitting…'):done?`${frameCount} frame${frameCount===1?'':'s'} · ${remote?`${n.job.result?.remote?.source?.kind==='bundle'?'':'full-res · '}${n.job.result?.remote?.runtime?.gpu||'RTX 2080'}`:n.job.report?.model?.device||n.job.result?.model?.device||'verified'}${n.job.request?.tiling?.grid?' · '+tilingLabel(n.job.request.tiling):''}${n.connected?' · connected to WEAVE':''}`:modelNodeProblem(n.config)?(n.config.requiredModel?'Select local weights · '+n.config.requiredModel:'Choose model settings'):'Ready to run');
    if(n.job?.id&&(busy||n.job.state==='done'||n.job.state==='failed'||n.job.state==='cancelled')&&n.lastEvent!==JSON.stringify([n.job.id,n.job.state,n.job.stage,n.job.completed,n.job.total,remote?.phase,remote?.bytesDone])){n.lastEvent=JSON.stringify([n.job.id,n.job.state,n.job.stage,n.job.completed,n.job.total,remote?.phase,remote?.bytesDone]);document.dispatchEvent(new CustomEvent('model-node-job',{detail:{nodeId:n.config.nodeId,name:modelName(n),job:n.job}}))}
    for(const selector of ['[data-nn-run]','[data-nn-preview]','[data-nn-config]','[data-nn-run-max]','[data-nn-frame-max]'])n.node.querySelector(selector)&&(n.node.querySelector(selector).disabled=busy||(selector!=='[data-nn-config]'&&!!inputProblem(n)));
    n.node.querySelector('[data-nn-cancel]').hidden=!busy||!!n.submitting;n.node.querySelector('[data-nn-view]').disabled=!done;
    const use=n.node.querySelector('[data-nn-connect]');use.disabled=n.linking||!done||!!modelNodeProblem(n.config)||!!inputProblem(n);use.textContent=n.connected?'Disconnect WEAVE':n.config.route==='replace'?'Replace in WEAVE':'Add to WEAVE';
    n.node.querySelector('.nn-output-port').disabled=use.disabled;
    if(n.outputEdge)n.outputEdge.style.opacity=n.connected?'1':'.15';redraw();
  }
  async function link(n){
    if(n.linking)return;
    if(n.connected){disconnectOutput(n);return}
    if(inputProblem(n)){window.toast(inputProblem(n));return}
    const job=n.job;n.linking=true;paint(n);
    try{await weave.addModel(job,{mode:n.config.route,source:n.record.item});if(n.removed||n.job!==job||inputProblem(n)){weave.disconnectModel(job.id);return}n.connected=true;
      const collector=ensureCollector();
      if(!n.outputEdge)n.outputEdge=connect(n.node,collector,'model-output-edge',{onDisconnect:()=>disconnectOutput(n)});paint(n);save(n.record);
      window.toast(n.config.route==='replace'?'Model output replaces the source topic in WEAVE':'Model output added to WEAVE');
    }catch(e){n.node.querySelector('[data-nn-status]').textContent=e.message}finally{n.linking=false;paint(n)}
  }
  async function poll(n){
    while(!n.removed&&['processing','cancelling'].includes(n.job?.state)){
      await new Promise(r=>setTimeout(r,800));if(n.removed)return;
      n.job=await json('/api/model-nodes/runs/'+n.job.id);paint(n);
    }
    if(n.removed)return;save(n.record);if(n.job?.state==='done')view(n);
  }
  async function run(n,preview,{max=false}={}){
    if(!canEdit()){window.toast('Workspace is opening. Run the node after restoration finishes.');return}
    if(n.submitting||['processing','cancelling'].includes(n.job?.state))return;
    if(inputProblem(n)){window.toast(inputProblem(n));return}
    const problem=modelNodeProblem(n.config);if(problem){await configure(n);issue(problem);return}
    if(max&&!await confirmMax(n,preview))return;
    const current=getViewedFrame?.(),sameRecording=current?.captureId===n.config.captureId,sameTopic=sameRecording&&current?.topic===n.config.topic;
    // Clearing the result starts a new asynchronous decode and clears the
    // transport's currentFrame. Capture its identity before doing that.
    const request=modelNodeRequest(n.config,{preview,startSec:preview&&sameRecording?current.relativeSec:undefined,frameIndex:preview&&sameTopic?current.frameIndex:undefined});
    for(const key of ['inputConnected','depthEnhancement','depthSourceTopic','depthReferenceConnected','requiresAlignedColor','requiredModel','width','height'])delete request[key];
    if(n.connected)disconnectOutput(n);viewResult(null);n.submitting=true;n.maxNotice='';paint(n);
    try{n.job=await json(max?'/api/model-nodes/run-on-max':'/api/model-nodes/runs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(request)});n.submitting=false;if(n.removed)return;paint(n);save(n.record);await poll(n)}
    catch(e){n.submitting=false;if(n.removed)return;n.job={...n.job,state:'failed',error:max?`Run on max failed · ${e.message}`:e.message};paint(n);save(n.record)}
  }
  // "Run on max" = run this node's request (frame selection + tiling) on scanstation2's RTX 2080
  // against the FULL-RES scan: the host fetches the largest recording of the S3 scan folder itself
  // (the capture when it already is the full scan, or the local file when there is no S3 folder)
  // and only results come back, aligned to this proxy's timeline. ALWAYS visible; discovery and the
  // RTX 2080 status only label it. Endpoints: GET /api/model-nodes/max-source, GET
  // /api/model-nodes/remote, POST /api/model-nodes/run-on-max, then the normal run polling + cancel.
  const GB=b=>(b/1073741824).toFixed(1);let remoteStatus=null,remoteStatusAt=0;
  async function rtxStatus(fresh=false){if(!fresh&&remoteStatus&&Date.now()-remoteStatusAt<20000)return remoteStatus;try{remoteStatus=await json('/api/model-nodes/remote'+(fresh?'?fresh=1':''))}catch(e){remoteStatus={available:false,reason:`RTX 2080 status unavailable · ${e.message}`}}remoteStatusAt=Date.now();return remoteStatus}
  async function refreshMaxSource(n){
    const btn=n.node.querySelector('[data-nn-run-max]');if(!btn||!n.config?.captureId)return null;
    btn.hidden=false;
    try{const info=await json('/api/model-nodes/max-source?captureId='+encodeURIComponent(n.config.captureId));
      n.maxError='';n.maxTarget=info?.target||null;
      n.maxReason=info?.target?'':({'already-max':'this recording is already the full-res scan','no-scan-folder':'no S3 scan folder · runs on the local capture','s3-unavailable':`S3 unavailable${info?.detail?': '+info.detail:''} · runs on the local capture`})[info?.reason]||info?.reason||'';
      btn.textContent=`Run on max · RTX 2080${n.maxTarget?` · ${n.maxTarget.name} ${GB(n.maxTarget.bytes)} GB`:''}`;
      btn.title=`Run this NN on scanstation2's RTX 2080 against the full-res ${n.maxTarget?`${n.maxTarget.name} (${GB(n.maxTarget.bytes)} GB), fetched on the host`:'source'}${n.maxReason?` · ${n.maxReason}`:''}`}
    catch(e){n.maxTarget=null;n.maxError=`Full-res lookup unavailable · ${e.message}`;btn.textContent='Run on max · RTX 2080';btn.title=n.maxError}
    document.dispatchEvent(new Event('workspace-change'));
    return n.maxTarget;
  }
  async function confirmMax(n,preview){
    const refuse=text=>{n.maxNotice=text;paint(n);window.toast(text);return false};
    const status=await rtxStatus(true);
    if(!status.available)return refuse(`Run on max unavailable · ${status.reason||'RTX 2080 host is unreachable'}`);
    if(status.admitted===false)return refuse(status.reason||'RTX 2080 busy — Ben’s session is using the GPU');
    // Depth Anything needs the DA3 runtime on the box: installing / failed refuse with that reason; a
    // missing runtime is installed by the run itself (which then refuses with "being installed").
    const da3=n.config.adapter==='depth-anything'?status.depthAnything:null;
    if(da3&&!da3.ready&&['installing','failed','unknown'].includes(da3.state))return refuse(`Run on max unavailable · ${da3.reason||'DA3 runtime is not ready on scanstation2'}`);
    const t=n.maxTarget||await refreshMaxSource(n),frames=topicFrames(n),cost=tilingCost(normalizeTiling(n.config.tiling??null).tiling,preview?1:frames);
    const source=t?`full-res ${t.name} (${GB(t.bytes)} GB), downloaded on scanstation2 (cached after the first run)`:`${n.record.item.name}${n.maxReason?` · ${n.maxReason}`:''} · only the selected frames are sent`;
    const c=n.config,ranged=!preview&&(c.durationSec>0||c.startSec>0||c.maxFrames>0||c.stride>1);
    const what=preview?'the frame in view':ranged?`${c.maxFrames?`up to ${c.maxFrames} frames`:'the frames'}${c.durationSec>0?` from ${c.startSec||0} s for ${c.durationSec} s`:c.startSec>0?` from ${c.startSec} s`:''}${c.stride>1?` (every ${c.stride})`:''}`:'the entire topic';
    if(!window.confirm(`Run ${what} on the RTX 2080 (scanstation2)?\nSource: ${source}\nTopic: ${n.config.topic}\n${cost.label}\nResults come back aligned to this recording's timeline.`))return false;
    n.maxNotice='';return true;
  }
  const runOnMax=(n,preview=false)=>run(n,preview,{max:true});
  function view(n){viewTopic(n.record,n.config.topic);viewResult(n.job,{seekProcessed:true});n.node.classList.add('selected');n.node.scrollIntoView({block:'center',inline:'center'})}
  function add(record,topic,{config,job,open=true,restoring=false}={}){
    if(!restoring&&!canEdit()){window.toast('Workspace is opening. Add the node after restoration finishes.');return}
    const id=config?.nodeId||crypto.randomUUID();if(nodes.has(id)){if(open)configure(nodes.get(id));return nodes.get(id)}
    const count=[...nodes.values()].filter(n=>n.record===record).length;
    config={...modelNodeDefaults(record.item.id,topic,id),inputConnected:true,...structuredClone(config||{})};
    const node=card('NN / Transformer','',Number.isFinite(config.x)?config.x:record.x+725,Number.isFinite(config.y)?config.y:(record.y||20)+count*250,'model');node.style.width=(config.width||310)+'px';if(config.height)node.style.height=config.height+'px';node.classList.add('model-node');node.dataset.modelNodeId=id;
    node.querySelector('.body').innerHTML='<span class="nn-badge">NN / TRANSFORMER</span><small data-nn-input></small><small data-nn-depth-reference hidden></small><small data-nn-output></small><p data-nn-status role="status"></p><div class="nn-node-actions"><button class="btn" data-nn-config>Settings</button><button class="btn" data-nn-duplicate>Duplicate node</button><button class="btn" data-nn-preview>Preview frame</button><button class="btn primary" data-nn-run>Run topic</button><button class="btn" data-nn-run-max>Run on max</button><button class="btn" data-nn-frame-max title="Run the frame in view on the RTX 2080 against the full-res scan">Frame on max</button><button class="btn" data-nn-cancel hidden>Cancel</button><button class="btn" data-nn-view disabled>View PRE / POST</button><button class="btn" data-nn-connect disabled>Add to WEAVE</button><button class="btn" data-nn-annotate title="Add an Annotation node: overlay + per-frame counts + colored / masked / JSON training export (needs JSON output)">＋ Annotations</button></div>';
    const collector=ensureCollector();
    wireCollector(collector);
    const n={record,node,config,job,connected:false};nodes.set(id,n);record.nodes.add(node);if(config.inputConnected&&record.topics.has(topic))n.inputEdge=connect(record.topics.get(topic),node,'model-input-edge',{onDisconnect:()=>disconnectInput(n)});else config.inputConnected=false;
    if(registerPort)registerPort(node,'in',{kind:'model',nodeId:id},'Model RGB input · connect an image topic');
    if(config.depthEnhancement){if(config.depthReferenceConnected!==false&&record.topics.has(config.depthSourceTopic)){config.depthReferenceConnected=true;n.referenceEdge=connect(record.topics.get(config.depthSourceTopic),node,'model-depth-reference-edge',{onDisconnect:()=>disconnectDepthReference(n)})}else config.depthReferenceConnected=false;if(registerPort){const ref=registerPort(node,'in',{kind:'model',nodeId:id,port:'depth-reference'},'Depth reference · sensor depth, not RGB input');ref.style.top='78%'}}
    const port=document.createElement('button');port.className='nn-output-port';port.textContent='●';port.title='Click or drag this output to the Weave collector';port.setAttribute('aria-label','Connect model output to Weave');port.draggable=!registerPort;if(!registerPort)port.onclick=()=>link(n);port.ondragstart=e=>{if(n.job?.state!=='done'){e.preventDefault();return}e.stopPropagation();e.dataTransfer.effectAllowed='link';e.dataTransfer.setData(OUTPUT_MIME,id)};node.append(port);if(registerPort)registerPort(node,'out',{kind:'model',nodeId:id},'Model output · connect to Weave after a completed run',port);
    node.querySelector('[data-nn-duplicate]').onclick=()=>duplicate(n);node.querySelector('[data-nn-config]').onclick=()=>configure(n);node.querySelector('[data-nn-run]').onclick=()=>run(n,false);node.querySelector('[data-nn-run-max]').onclick=()=>runOnMax(n);node.querySelector('[data-nn-frame-max]').onclick=()=>runOnMax(n,true);node.querySelector('[data-nn-preview]').onclick=()=>run(n,true);node.querySelector('[data-nn-view]').onclick=()=>view(n);node.querySelector('[data-nn-connect]').onclick=()=>link(n);node.querySelector('[data-nn-annotate]').onclick=()=>document.dispatchEvent(new CustomEvent('model-node-annotate',{detail:id}));
    node.querySelector('[data-nn-cancel]').onclick=async()=>{try{n.job=await json(`/api/model-nodes/runs/${n.job.id}/cancel`,{method:'POST'});paint(n)}catch(e){window.toast(e.message)}};
    node.querySelector('.head').addEventListener('dblclick',()=>n.job?.state==='done'?view(n):configure(n));
    node.oncontextmenu=e=>{e.preventDefault();e.stopPropagation();configure(n)};
    node.querySelector('.head button').onclick=()=>{if(n.submitting||['processing','cancelling'].includes(n.job?.state)){window.toast('Cancel this model job before removing its node');return}discard(n);save(record)};
    node.addEventListener('pointerup',()=>save(record));paint(n);if(!restoring)onCreate(n);save(record);if(open)configure(n);void refreshMaxSource(n);return n;
  }
  function duplicate(n){if(!canEdit()){window.toast('Workspace is opening. Duplicate after restoration finishes.');return}const id=crypto.randomUUID(),defaults=modelNodeDefaults(n.record.item.id,n.config.topic,id);return add(n.record,n.config.topic,{open:false,config:{...structuredClone(n.config),nodeId:id,route:'add',outputTopic:defaults.outputTopic,x:n.node.offsetLeft+40,y:n.node.offsetTop+60,lastJobId:null,connected:false}})}
  function discard(n){disconnectOutput(n);n.inputEdge?.disconnect?.();n.referenceEdge?.disconnect?.();n.removed=true;nodes.delete(n.config.nodeId);n.node.remove();if(editing===n)dialog.close();redraw()}
  function formConfig(){
    const c={...editing.config};for(const key of ['adapter','modelId','output','route','outputTopic','device'])c[key]=field(key).value;
    for(const key of ['imgsz','confidence','startSec','durationSec','stride','maxFrames'])c[key]=Number(field(key).value);
    c.onnx={task:field('onnxTask').value,layout:field('onnxLayout').value,outputLayout:field('onnxOutputLayout').value,scale:Number(field('onnxScale').value),mean:field('onnxMean').value.split(',').map(Number),std:field('onnxStd').value.split(',').map(Number),inputName:field('onnxInputName').value.trim(),outputName:field('onnxOutputName').value.trim()};
    c.tiling=formTiling();return c;
  }
  // Tiling controls ⇄ the request field {grid,overlap,merge,nmsIou,perClassConf}.
  function formTiling(){
    const preset=field('tilingPreset').value;if(preset==='off')return null;
    const grid=preset==='custom'?[Number(field('tilingCols').value),Number(field('tilingRows').value)]:preset.split('x').map(Number);
    let perClassConf={};try{perClassConf=parsePerClassConf(field('tilingPerClass').value)}catch(e){return {grid,overlap:Number(field('tilingOverlap').value),merge:field('tilingMerge').value,nmsIou:Number(field('tilingIou').value),perClassConf:{'':NaN},_error:e.message}}
    return {grid,overlap:Number(field('tilingOverlap').value),merge:field('tilingMerge').value,nmsIou:Number(field('tilingIou').value),perClassConf};
  }
  function topicFrames(n){const src=n?.record?.source;if(!src?.channels)return null;let count=0;for(const [id,c]of src.channels)if(c.topic===n.config.topic)count+=src.chanTimeline?.get(id)?.length||0;return count||null}
  function tilingControls(){
    const preset=field('tilingPreset').value;dialog.querySelectorAll('[data-tiling-custom]').forEach(el=>el.hidden=preset!=='custom');dialog.querySelectorAll('[data-tiling-on]').forEach(el=>el.hidden=preset==='off');
    $('[data-tiling-overlap-value]').value=Number(field('tilingOverlap').value).toFixed(2);
    const t=formTiling(),checked=t?._error?{error:t._error}:normalizeTiling(t),frames=editing?topicFrames(editing):null;
    const stride=Math.max(1,Number(field('stride').value)||1),cap=Number(field('maxFrames').value)||0,whole=frames?Math.min(cap||Infinity,Math.ceil(frames/stride)):null;
    $('[data-tiling-cost]').textContent=checked.error||`${tilingCost(checked.tiling,1).label.replace(/ · ≈.*$/,'')} · whole topic: ${whole?tilingCost(checked.tiling,whole).passes+' model passes for '+whole+' frames':'frame count unknown'}${checked.tiling?` · ≈${checked.tiling.grid[0]*checked.tiling.grid[1]}× slower than untiled`:''}`;
  }
  for(const name of ['tilingPreset','tilingCols','tilingRows','tilingOverlap','tilingMerge','tilingIou','tilingPerClass','stride','maxFrames'])field(name).addEventListener('input',tilingControls);
  function options(){
    const adapter=field('adapter').value,current=field('modelId').value||editing.config.modelId;
    field('modelId').replaceChildren(new Option('Choose weights…',''));
    for(const m of models.filter(m=>adapter==='onnx'?/\.onnx$/i.test(m.name):/\.(?:pt|pth)$/i.test(m.name)))field('modelId').add(new Option(`${m.name}${m.probe?.task?' · '+m.probe.task:''}`,m.id));field('modelId').value=current;
    const outputs=availableModelOutputs(adapter,{task:models.find(m=>m.id===field('modelId').value)?.probe?.task,onnxTask:field('onnxTask').value});
    const output=field('output').value||editing.config.output;field('output').replaceChildren(...outputs.map(([v,t])=>new Option(t,v)));field('output').value=outputs.some(([v])=>v===output)?output:outputs[0][0];
    const device=field('device').value;field('device').replaceChildren(new Option('Automatic','auto'),...(adapter==='onnx'?[]:[new Option('Apple GPU · MPS','mps')]),new Option('CPU','cpu'));field('device').value=adapter==='onnx'&&device==='mps'?'auto':device;
    dialog.querySelectorAll('[data-weights]').forEach(el=>el.hidden=adapter==='depth-anything');$('[data-onnx]').hidden=adapter!=='onnx';
    field('outputTopic').disabled=field('route').value==='replace';if(field('route').value==='replace')field('outputTopic').value=editing.config.topic;
    $('[data-model-note]').textContent=adapter==='depth-anything'?(m=>`Pinned ${m.name} · ${m.metric?'metric float depth in metres (recorded CameraInfo focal)':'relative float depth, not meters'}${m.researchOnly?' · '+RESEARCH_ONLY_NOTICE:''}. Original color feed is preserved when adding a topic.`)(depthNodeModel(editing.config.modelId)):adapter==='rfdetr'?'RF-DETR training checkpoints (.pth/.pt from the rfdetr package): detection and instance segmentation. Runs in the RF-DETR interpreter; the checkpoint declares its own variant and classes.':adapter==='onnx'?'Use an exported ONNX network and its documented preprocessing. Task and tensor dimensions are checked during inference.':'YOLO detection, segmentation, pose and classification; supported SegFormer checkpoints; RF-DETR training checkpoints are recognized automatically. Other checkpoint architectures need an ONNX export or a runtime adapter.';
  }
  async function refreshModels(){models=(await json('/api/segmentation/models')).models;options()}
  // RF-DETR Seg 2XL trains at 768 (multi-scale 648–888); the generic 512 default loses detections.
  function rfdetrInputSize(){const m=models.find(m=>m.id===field('modelId').value);if((field('adapter').value==='rfdetr'||m?.probe?.framework==='rfdetr'||/checkpoint_best|rf-?detr/i.test(m?.name||''))&&Number(field('imgsz').value)===512)field('imgsz').value=768}
  async function configure(n){
    editing=n;issue('');for(const key of ['adapter','modelId','route','outputTopic','imgsz','confidence','device','startSec','durationSec','stride','maxFrames'])field(key).value=n.config[key];
    field('output').replaceChildren(new Option(n.config.output,n.config.output));const x=n.config.onnx;
    for(const [f,k]of [['onnxTask','task'],['onnxLayout','layout'],['onnxOutputLayout','outputLayout'],['onnxScale','scale'],['onnxMean','mean'],['onnxStd','std'],['onnxInputName','inputName'],['onnxOutputName','outputName']])field(f).value=Array.isArray(x[k])?x[k].join(', '):x[k];
    const t=n.config.tiling;field('tilingPreset').value=tilingPreset(t);field('tilingCols').value=t?.grid?.[0]??3;field('tilingRows').value=t?.grid?.[1]??3;field('tilingOverlap').value=t?.overlap??TILING_DEFAULTS.overlap;field('tilingMerge').value=t?.merge??TILING_DEFAULTS.merge;field('tilingIou').value=t?.nmsIou??TILING_DEFAULTS.nmsIou;field('tilingPerClass').value=formatPerClassConf(t?.perClassConf);if(t)$('[data-tiling]').open=true;
    $('[data-input]').textContent=`${n.record.item.name} → ${n.config.topic}`;$('[data-upload-status]').textContent='Drop a .pt, .pth or .onnx here.';options();tilingControls();if(!dialog.open)dialog.showModal();try{await refreshModels()}catch(e){issue(e.message)}
  }
  form.onsubmit=e=>{e.preventDefault();const c=formConfig();if(c.tiling?._error){issue(c.tiling._error);return}const problem=modelNodeProblem(c);if(!problem)c.tiling=normalizeTiling(c.tiling).tiling;if(problem){issue(problem);return}const n=editing;
    if(JSON.stringify(modelNodeRequest(c))!==JSON.stringify(modelNodeRequest(n.config))){if(n.connected)disconnectOutput(n);n.job=null;c.lastJobId=null;viewResult(null)}
    n.config=c;paint(n);save(n.record);dialog.close();n.node.scrollIntoView({block:'nearest',inline:'center'});
  };
  $('[data-close]').onclick=()=>dialog.close();field('adapter').onchange=()=>{field('modelId').value='';options();rfdetrInputSize()};field('route').onchange=()=>{if(field('route').value==='add')field('outputTopic').value=modelNodeDefaults(editing.config.captureId,editing.config.topic,editing.config.nodeId).outputTopic;options()};$('[data-rescan]').onclick=()=>refreshModels().catch(e=>issue(e.message));
  field('modelId').onchange=()=>{options();rfdetrInputSize()};field('onnxTask').onchange=options;
  const uploadInput=dialog.querySelector('input[type=file]');$('[data-upload]').onclick=()=>uploadInput.click();
  async function upload(file){const error=modelFileError(file);if(error){issue(error);return}const owner=editing;issue('');$('[data-upload]').disabled=true;
    try{const result=await uploadModelFile(file,{onProgress:p=>{$('[data-upload-status]').textContent=p===1?'Validating model…':`Uploading · ${Math.round((p||0)*100)}%`}});if(editing!==owner)return;await refreshModels();field('adapter').value=/\.onnx$/i.test(result.model.name)?'onnx':result.model.probe?.framework==='rfdetr'?'rfdetr':'auto';options();field('modelId').value=result.model.id;options();$('[data-upload-status]').textContent='Uploaded · select the output and save this node.'}
    catch(e){issue(e.message)}finally{$('[data-upload]').disabled=false;uploadInput.value=''}
  }
  uploadInput.onchange=()=>upload(uploadInput.files[0]);const drop=$('.nn-upload');drop.ondragover=e=>{e.preventDefault();e.stopPropagation()};drop.ondrop=e=>{e.preventDefault();e.stopPropagation();if(e.dataTransfer.files.length===1)upload(e.dataTransfer.files[0]);else issue('Drop one model at a time.')};
  async function restore(record,configs=[]){
    // Models belong to the saved workspace, not to the imported recording.
    // Per-capture legacy storage must never populate a fresh graph.
    if(!Array.isArray(configs))throw Error('Workspace model configurations must be an array');
    const raw=JSON.stringify(configs);
    for(const config of restoreNodeConfigs(raw,record.item.id,[...new Set([...record.topics.keys(),...[...(record.source?.channels?.values()||[])].map(c=>c.topic)])])){
      const n=add(record,config.topic,{config,open:false,restoring:true});if(!config.lastJobId)continue;
      try{n.job=await json('/api/model-nodes/runs/'+config.lastJobId);if(n.removed)continue;paint(n);if(['processing','cancelling'].includes(n.job.state))void poll(n).catch(e=>{n.job.state='failed';n.job.error=e.message;paint(n)});else if(config.connected&&n.job.state==='done')await link(n)}catch(e){n.job={state:'failed',error:'Previous run unavailable: '+e.message};paint(n)}
    }
  }
  return {add,restore,attachInput,attachDepthReference,connectOutput(id){const n=nodes.get(id);if(!n)throw Error('Model node unavailable');if(n.job?.state!=='done')throw Error('Run this model before connecting its output');if(!n.connected)return link(n)},
    // SLAM-viewer per-feed NN: resolve a model node's raw input vs verified output so a feed can
    // toggle the NN in/out. `output` is the registered model-<id> catalog item (has url) when done.
    describe(id){const n=nodes.get(id);if(!n)return null;return {captureId:n.config.captureId,topic:n.config.topic,outputTopic:n.config.outputTopic,route:n.config.route,done:n.job?.state==='done',output:n.job?.output?structuredClone(n.job.output):null,
      // Annotation nodes read the verified run itself (JSON instances), not the woven output.
      runId:n.job?.state==='done'?n.job.id:null,outputKind:n.job?.state==='done'?n.job.request?.output||n.config.output:n.config.output,name:modelName(n)}},
    has(id){return nodes.has(id)},
    // Recording-workspace view of this recording's nodes (status + run / run on max / view).
    list(captureId){return [...nodes.values()].filter(n=>!n.removed&&n.config.captureId===captureId).map(n=>{const busy=!!n.submitting||['processing','cancelling'].includes(n.job?.state),done=n.job?.state==='done';
      return {id:n.config.nodeId,name:modelName(n),adapter:n.config.adapter,output:n.config.output,topic:n.config.topic,busy,done,state:n.job?.state||'idle',job:n.job||null,
        tiling:n.config.tiling||null,remote:n.job?.remote||null,status:n.node.querySelector('[data-nn-status]')?.textContent||'',maxLabel:n.node.querySelector('[data-nn-run-max]')?.textContent||'Run on max',maxTitle:n.node.querySelector('[data-nn-run-max]')?.title||'',maxError:n.maxNotice||n.maxError||''}})},
    runNode(id){const n=nodes.get(id);if(n)return run(n,false)},
    // Studio sketch page: drive a node without its card (settings patch, preview, cancel, remove).
    update(id,patch={}){const n=nodes.get(id);if(!n)throw Error('Model node unavailable');if(n.submitting||['processing','cancelling'].includes(n.job?.state))throw Error('Wait for or cancel this job before changing its settings');
      const next={...n.config,...structuredClone(patch)};if('tiling' in patch)next.tiling=normalizeTiling(patch.tiling).tiling;
      if(JSON.stringify(modelNodeRequest(next))!==JSON.stringify(modelNodeRequest(n.config))){if(n.connected)disconnectOutput(n);n.job=null;next.lastJobId=null}
      n.config=next;paint(n);save(n.record);return structuredClone(n.config)},
    config(id){const n=nodes.get(id);return n?structuredClone(n.config):null},
    previewNode(id){const n=nodes.get(id);if(n)return run(n,true)},
    cancelNode(id){const n=nodes.get(id);if(n?.job?.id&&['processing','cancelling'].includes(n.job.state))return json(`/api/model-nodes/runs/${n.job.id}/cancel`,{method:'POST'}).then(job=>{n.job=job;paint(n);return job})},
    removeNode(id){const n=nodes.get(id);if(!n)return;if(n.submitting||['processing','cancelling'].includes(n.job?.state))throw Error('Cancel this model job before removing its node');discard(n);save(n.record)},runOnMaxNode(id,{frame=false}={}){const n=nodes.get(id);if(n)return runOnMax(n,frame)},configureNode(id){const n=nodes.get(id);if(n)return configure(n)},addDepthEnhancement(record,topic){if(!canEdit()){window.toast('Workspace is opening. Add the node after restoration finishes.');return}const rgb=sameCameraRgb(record,topic);return add(record,rgb||topic,{open:false,config:{adapter:'depth-anything',modelId:'da3-small',output:'depth',depthEnhancement:true,depthSourceTopic:topic,depthReferenceConnected:true,inputConnected:!!rgb,requiresAlignedColor:!rgb}})},capture(){return [...nodes.values()].map(n=>({...n.config,x:n.node.offsetLeft,y:n.node.offsetTop,width:n.node.offsetWidth,height:n.node.offsetHeight,lastJobId:n.job?.id||n.config.lastJobId||null,connected:!!n.connected}))},viewNode(id){const n=nodes.get(id);if(n?.job?.state==='done')view(n)},removeRecord(record){for(const n of [...nodes.values()])if(n.record===record)discard(n)},clear({forget=false}={}){for(const n of [...nodes.values()]){discard(n);if(forget)try{localStorage.removeItem(modelNodeStorageKey(n.record.item.id))}catch{}}}};
}
