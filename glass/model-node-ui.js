import {modelFileError,uploadModelFile} from './segmentation-models-ui.js';
import {availableModelOutputs,modelNodeDefaults,modelNodeProblem,modelNodeRequest,modelNodeStorageKey,restoreNodeConfigs} from './model-node-state.js';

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
    <div class="nn-fields"><label>Input size<input name="imgsz" type="number" min="140" max="1024" step="1"></label><label>Confidence<input name="confidence" type="number" min="0" max="1" step="0.05"></label><label>Device · this computer<select name="device"><option value="auto">Automatic</option><option value="mps">Apple GPU · MPS</option><option value="cpu">CPU</option></select></label><label>Tiling<select name="tiling"><option value="">Off · whole frame</option><option value="2x2">2 × 2 · 20% overlap · NMS</option><option value="3x3">3 × 3 · 20% overlap · NMS</option></select></label></div>
    <details><summary>Frame range & sampling</summary><div class="nn-fields"><label>Start · seconds<input name="startSec" type="number" min="0" step="0.01"></label><label>Duration · 0 = all<input name="durationSec" type="number" min="0" step="0.01"></label><label>Stride<input name="stride" type="number" min="1" step="1"></label><label>Max frames · 0 = all<input name="maxFrames" type="number" min="0" step="1"></label></div><p class="nn-help">Preview processes one frame. Replacing a feed requires every source frame in the collector’s time window. Samples can be added as a separate topic.</p></details>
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
  function modelName(n){return n.config.adapter==='depth-anything'?'Depth Anything 3 · Small':(m=>m?.label||m?.name)(models.find(m=>m.id===n.config.modelId))||n.job?.model?.name||n.config.modelId.split('/').at(-1)||(n.config.requiredModel?'Relink · '+n.config.requiredModel:'Choose a model')}
  function paint(n){
    if(n.removed)return;const busy=n.submitting||['processing','cancelling'].includes(n.job?.state),done=n.job?.state==='done';
    n.node.classList.toggle('busy',busy);n.node.classList.toggle('complete',done);n.node.classList.toggle('error',n.job?.state==='failed');
    n.node.querySelector('.head b').textContent=modelName(n);n.node.querySelector('[data-nn-input]').textContent=n.config.inputConnected===false?'RGB input disconnected':n.config.topic;const ref=n.node.querySelector('[data-nn-depth-reference]');ref.hidden=!n.config.depthEnhancement;ref.textContent=n.config.depthEnhancement?`Depth reference${n.config.depthReferenceConnected===false?' (disconnected)':''}: ${n.config.depthSourceTopic}`:'';
    n.node.querySelector('[data-nn-output]').textContent=(n.config.depthEnhancement?'Relative depth from RGB · sensor depth reference only; no depth fusion. ':'')+`${n.config.output} → ${n.config.route==='replace'?'replace '+n.config.topic:n.config.outputTopic}`;
    const frameCount=n.job?.result?.frames?.length??n.job?.result?.frameCount??0;
    n.node.querySelector('[data-nn-status]').textContent=inputProblem(n)||n.maxNotice||n.job?.error|| (busy?n.job?.stage||'Submitting…':done?`${frameCount} frame${frameCount===1?'':'s'} · ${n.job.report?.model?.device||n.job.result?.model?.device||'verified'}${n.connected?' · connected to WEAVE':''}`:modelNodeProblem(n.config)?(n.config.requiredModel?'Select local weights · '+n.config.requiredModel:'Choose model settings'):'Ready to run');
    for(const selector of ['[data-nn-run]','[data-nn-preview]','[data-nn-config]','[data-nn-run-max]'])n.node.querySelector(selector)&&(n.node.querySelector(selector).disabled=busy||(selector!=='[data-nn-config]'&&!!inputProblem(n)));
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
  async function run(n,preview){
    if(!canEdit()){window.toast('Workspace is opening. Run the node after restoration finishes.');return}
    if(n.submitting||['processing','cancelling'].includes(n.job?.state))return;
    if(inputProblem(n)){window.toast(inputProblem(n));return}
    const problem=modelNodeProblem(n.config);if(problem){await configure(n);issue(problem);return}
    const current=getViewedFrame?.(),sameRecording=current?.captureId===n.config.captureId,sameTopic=sameRecording&&current?.topic===n.config.topic;
    // Clearing the result starts a new asynchronous decode and clears the
    // transport's currentFrame. Capture its identity before doing that.
    const request=modelNodeRequest(n.config,{preview,startSec:preview&&sameRecording?current.relativeSec:undefined,frameIndex:preview&&sameTopic?current.frameIndex:undefined});
    for(const key of ['inputConnected','depthEnhancement','depthSourceTopic','depthReferenceConnected','requiresAlignedColor','requiredModel','width','height'])delete request[key];
    if(n.connected)disconnectOutput(n);viewResult(null);n.submitting=true;n.maxNotice='';paint(n);
    try{n.job=await json('/api/model-nodes/runs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(request)});n.submitting=false;if(n.removed)return;paint(n);save(n.record);await poll(n)}
    catch(e){n.submitting=false;if(n.removed)return;n.job={...n.job,state:'failed',error:e.message};paint(n);save(n.record)}
  }
  // "Run on max" is ALWAYS visible. Discovery only labels it; when discovery or the run is refused
  // (e.g. a gateway 403, no S3 scan folder, already the full scan) the node shows why instead of the
  // button disappearing. Endpoints: GET /api/model-nodes/max-source, POST /api/model-nodes/run-on-max,
  // then the normal GET /api/model-nodes/runs/:id polling (+ POST …/cancel).
  const GB=b=>(b/1073741824).toFixed(1);
  async function refreshMaxSource(n){
    const btn=n.node.querySelector('[data-nn-run-max]');if(!btn||!n.config?.captureId)return null;
    btn.hidden=false;
    try{const info=await json('/api/model-nodes/max-source?captureId='+encodeURIComponent(n.config.captureId));
      n.maxError='';
      if(info&&info.target){n.maxTarget=info.target;btn.textContent=`Run on max · ${info.target.name} ${GB(info.target.bytes)} GB`;btn.title=`Import ${info.target.name} (${GB(info.target.bytes)} GB) and run this NN on the full scan`}
      else{n.maxTarget=null;n.maxReason=({'already-max':'this source is already the largest scan in its folder','no-scan-folder':'this recording has no S3 scan folder to find a larger source in','s3-unavailable':`S3 is unavailable, so the full scan cannot be located${info?.detail?': '+info.detail:''}`})[info?.reason]||info?.reason||'no larger scan is available';btn.textContent='Run on max';btn.title=`No larger scan: ${n.maxReason}`}}
    catch(e){n.maxTarget=null;n.maxError=`Run on max unavailable · ${e.message}`;btn.textContent='Run on max';btn.title=n.maxError}
    document.dispatchEvent(new Event('workspace-change'));
    return n.maxTarget;
  }
  async function runOnMax(n){
    if(!canEdit()){window.toast('Workspace is opening. Run the node after restoration finishes.');return}
    if(n.submitting||['processing','cancelling'].includes(n.job?.state))return;
    if(inputProblem(n)){window.toast(inputProblem(n));return}
    const problem=modelNodeProblem(n.config);if(problem){await configure(n);issue(problem);return}
    const t=n.maxTarget||await refreshMaxSource(n);
    const refuse=text=>{n.maxNotice=text;paint(n);window.toast(text)};
    if(!t)return refuse(n.maxError||`Run on max refused · ${n.maxReason||'no larger scan is available for this recording'}`);
    if(!window.confirm(`Run this NN on the full scan ${t.name} (${GB(t.bytes)} GB)?\nThis imports the full scan and can take a while.`))return;
    const request=modelNodeRequest(n.config,{});
    for(const key of ['inputConnected','depthEnhancement','depthSourceTopic','depthReferenceConnected','requiresAlignedColor','requiredModel','width','height'])delete request[key];
    if(n.connected)disconnectOutput(n);viewResult(null);n.submitting=true;n.maxNotice='';paint(n);
    try{n.job=await json('/api/model-nodes/run-on-max',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(request)});n.submitting=false;if(n.removed)return;paint(n);save(n.record);await poll(n)}
    catch(e){n.submitting=false;if(n.removed)return;n.job={...n.job,state:'failed',error:`Run on max failed · ${e.message}`};paint(n);save(n.record)}
  }
  function view(n){viewTopic(n.record,n.config.topic);viewResult(n.job,{seekProcessed:true});n.node.classList.add('selected');n.node.scrollIntoView({block:'center',inline:'center'})}
  function add(record,topic,{config,job,open=true,restoring=false}={}){
    if(!restoring&&!canEdit()){window.toast('Workspace is opening. Add the node after restoration finishes.');return}
    const id=config?.nodeId||crypto.randomUUID();if(nodes.has(id)){if(open)configure(nodes.get(id));return nodes.get(id)}
    const count=[...nodes.values()].filter(n=>n.record===record).length;
    config={...modelNodeDefaults(record.item.id,topic,id),inputConnected:true,...structuredClone(config||{})};
    const node=card('NN / Transformer','',Number.isFinite(config.x)?config.x:record.x+725,Number.isFinite(config.y)?config.y:(record.y||20)+count*250,'model');node.style.width=(config.width||310)+'px';if(config.height)node.style.height=config.height+'px';node.classList.add('model-node');node.dataset.modelNodeId=id;
    node.querySelector('.body').innerHTML='<span class="nn-badge">NN / TRANSFORMER</span><small data-nn-input></small><small data-nn-depth-reference hidden></small><small data-nn-output></small><p data-nn-status role="status"></p><div class="nn-node-actions"><button class="btn" data-nn-config>Settings</button><button class="btn" data-nn-duplicate>Duplicate node</button><button class="btn" data-nn-preview>Preview frame</button><button class="btn primary" data-nn-run>Run topic</button><button class="btn" data-nn-run-max>Run on max</button><button class="btn" data-nn-cancel hidden>Cancel</button><button class="btn" data-nn-view disabled>View PRE / POST</button><button class="btn" data-nn-connect disabled>Add to WEAVE</button><button class="btn" data-nn-annotate title="Add an Annotation node: overlay + per-frame counts + colored / masked / JSON training export (needs JSON output)">＋ Annotations</button></div>';
    const collector=ensureCollector();
    wireCollector(collector);
    const n={record,node,config,job,connected:false};nodes.set(id,n);record.nodes.add(node);if(config.inputConnected&&record.topics.has(topic))n.inputEdge=connect(record.topics.get(topic),node,'model-input-edge',{onDisconnect:()=>disconnectInput(n)});else config.inputConnected=false;
    if(registerPort)registerPort(node,'in',{kind:'model',nodeId:id},'Model RGB input · connect an image topic');
    if(config.depthEnhancement){if(config.depthReferenceConnected!==false&&record.topics.has(config.depthSourceTopic)){config.depthReferenceConnected=true;n.referenceEdge=connect(record.topics.get(config.depthSourceTopic),node,'model-depth-reference-edge',{onDisconnect:()=>disconnectDepthReference(n)})}else config.depthReferenceConnected=false;if(registerPort){const ref=registerPort(node,'in',{kind:'model',nodeId:id,port:'depth-reference'},'Depth reference · sensor depth, not RGB input');ref.style.top='78%'}}
    const port=document.createElement('button');port.className='nn-output-port';port.textContent='●';port.title='Click or drag this output to the Weave collector';port.setAttribute('aria-label','Connect model output to Weave');port.draggable=!registerPort;if(!registerPort)port.onclick=()=>link(n);port.ondragstart=e=>{if(n.job?.state!=='done'){e.preventDefault();return}e.stopPropagation();e.dataTransfer.effectAllowed='link';e.dataTransfer.setData(OUTPUT_MIME,id)};node.append(port);if(registerPort)registerPort(node,'out',{kind:'model',nodeId:id},'Model output · connect to Weave after a completed run',port);
    node.querySelector('[data-nn-duplicate]').onclick=()=>duplicate(n);node.querySelector('[data-nn-config]').onclick=()=>configure(n);node.querySelector('[data-nn-run]').onclick=()=>run(n,false);node.querySelector('[data-nn-run-max]').onclick=()=>runOnMax(n);node.querySelector('[data-nn-preview]').onclick=()=>run(n,true);node.querySelector('[data-nn-view]').onclick=()=>view(n);node.querySelector('[data-nn-connect]').onclick=()=>link(n);node.querySelector('[data-nn-annotate]').onclick=()=>document.dispatchEvent(new CustomEvent('model-node-annotate',{detail:id}));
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
    // Tiling is sent only when chosen (runtimes without tiling support keep receiving the same request).
    const tile=/^(\d)x(\d)$/.exec(field('tiling').value);if(tile)c.tiling={grid:[Number(tile[1]),Number(tile[2])],overlap:.2,merge:'nms',nmsIou:.5};else delete c.tiling;
    c.onnx={task:field('onnxTask').value,layout:field('onnxLayout').value,outputLayout:field('onnxOutputLayout').value,scale:Number(field('onnxScale').value),mean:field('onnxMean').value.split(',').map(Number),std:field('onnxStd').value.split(',').map(Number),inputName:field('onnxInputName').value.trim(),outputName:field('onnxOutputName').value.trim()};return c;
  }
  function options(){
    const adapter=field('adapter').value,current=field('modelId').value||editing.config.modelId;
    field('modelId').replaceChildren(new Option('Choose weights…',''));
    // In-browser (WebGPU) weights are listed for every checkpoint runtime; RF-DETR only lists RF-DETR.
    const listed=m=>m.webgpu?adapter!=='depth-anything'&&(adapter!=='rfdetr'||m.probe?.kind==='rfdetr-seg'):adapter==='onnx'?/\.onnx$/i.test(m.name):/\.(?:pt|pth)$/i.test(m.name);
    for(const m of models.filter(listed))field('modelId').add(new Option(m.webgpu?`${m.label||m.name} · WebGPU${m.primary?' · primary':''}`:`${m.name}${m.probe?.task?' · '+m.probe.task:''}`,m.id));field('modelId').value=current;
    const outputs=availableModelOutputs(adapter,{task:models.find(m=>m.id===field('modelId').value)?.probe?.task,onnxTask:field('onnxTask').value});
    const output=field('output').value||editing.config.output;field('output').replaceChildren(...outputs.map(([v,t])=>new Option(t,v)));field('output').value=outputs.some(([v])=>v===output)?output:outputs[0][0];
    const device=field('device').value;field('device').replaceChildren(new Option('Automatic','auto'),...(adapter==='onnx'?[]:[new Option('Apple GPU · MPS','mps')]),new Option('CPU','cpu'));field('device').value=adapter==='onnx'&&device==='mps'?'auto':device;
    dialog.querySelectorAll('[data-weights]').forEach(el=>el.hidden=adapter==='depth-anything');$('[data-onnx]').hidden=adapter!=='onnx';
    field('outputTopic').disabled=field('route').value==='replace';if(field('route').value==='replace')field('outputTopic').value=editing.config.topic;
    $('[data-model-note]').textContent=adapter==='depth-anything'?'Pinned Depth Anything 3 Small · relative float depth, not meters. Original color feed is preserved when adding a topic.':adapter==='rfdetr'?'RF-DETR training checkpoints (.pth/.pt from the rfdetr package): detection and instance segmentation. Runs in the RF-DETR interpreter; the checkpoint declares its own variant and classes.':adapter==='onnx'?'Use an exported ONNX network and its documented preprocessing. Task and tensor dimensions are checked during inference.':'YOLO detection, segmentation, pose and classification; supported SegFormer checkpoints; RF-DETR training checkpoints are recognized automatically. Other checkpoint architectures need an ONNX export or a runtime adapter.';
  }
  async function refreshModels(){models=(await json('/api/segmentation/models')).models;options()}
  async function configure(n){
    editing=n;issue('');for(const key of ['adapter','modelId','route','outputTopic','imgsz','confidence','device','startSec','durationSec','stride','maxFrames'])field(key).value=n.config[key];
    field('tiling').value=n.config.tiling?.grid?`${n.config.tiling.grid[0]}x${n.config.tiling.grid[1]}`:'';
    field('output').replaceChildren(new Option(n.config.output,n.config.output));const x=n.config.onnx;
    for(const [f,k]of [['onnxTask','task'],['onnxLayout','layout'],['onnxOutputLayout','outputLayout'],['onnxScale','scale'],['onnxMean','mean'],['onnxStd','std'],['onnxInputName','inputName'],['onnxOutputName','outputName']])field(f).value=Array.isArray(x[k])?x[k].join(', '):x[k];
    $('[data-input]').textContent=`${n.record.item.name} → ${n.config.topic}`;$('[data-upload-status]').textContent='Drop a .pt, .pth or .onnx here.';options();if(!dialog.open)dialog.showModal();try{await refreshModels()}catch(e){issue(e.message)}
  }
  form.onsubmit=e=>{e.preventDefault();const c=formConfig(),problem=modelNodeProblem(c);if(problem){issue(problem);return}const n=editing;
    if(JSON.stringify(modelNodeRequest(c))!==JSON.stringify(modelNodeRequest(n.config))){if(n.connected)disconnectOutput(n);n.job=null;c.lastJobId=null;viewResult(null)}
    n.config=c;paint(n);save(n.record);dialog.close();n.node.scrollIntoView({block:'nearest',inline:'center'});
  };
  $('[data-close]').onclick=()=>dialog.close();field('adapter').onchange=()=>{field('modelId').value='';options()};field('route').onchange=()=>{if(field('route').value==='add')field('outputTopic').value=modelNodeDefaults(editing.config.captureId,editing.config.topic,editing.config.nodeId).outputTopic;options()};$('[data-rescan]').onclick=()=>refreshModels().catch(e=>issue(e.message));
  field('modelId').onchange=options;field('onnxTask').onchange=options;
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
        status:n.node.querySelector('[data-nn-status]')?.textContent||'',maxLabel:n.node.querySelector('[data-nn-run-max]')?.textContent||'Run on max',maxTitle:n.node.querySelector('[data-nn-run-max]')?.title||'',maxError:n.maxNotice||n.maxError||''}})},
    runNode(id){const n=nodes.get(id);if(n)return run(n,false)},runOnMaxNode(id){const n=nodes.get(id);if(n)return runOnMax(n)},configureNode(id){const n=nodes.get(id);if(n)return configure(n)},addDepthEnhancement(record,topic){if(!canEdit()){window.toast('Workspace is opening. Add the node after restoration finishes.');return}const rgb=sameCameraRgb(record,topic);return add(record,rgb||topic,{open:false,config:{adapter:'depth-anything',modelId:'da3-small',output:'depth',depthEnhancement:true,depthSourceTopic:topic,depthReferenceConnected:true,inputConnected:!!rgb,requiresAlignedColor:!rgb}})},capture(){return [...nodes.values()].map(n=>({...n.config,x:n.node.offsetLeft,y:n.node.offsetTop,width:n.node.offsetWidth,height:n.node.offsetHeight,lastJobId:n.job?.id||n.config.lastJobId||null,connected:!!n.connected}))},viewNode(id){const n=nodes.get(id);if(n?.job?.state==='done')view(n)},removeRecord(record){for(const n of [...nodes.values()])if(n.record===record)discard(n)},clear({forget=false}={}){for(const n of [...nodes.values()]){discard(n);if(forget)try{localStorage.removeItem(modelNodeStorageKey(n.record.item.id))}catch{}}}};
}
