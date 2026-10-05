export const MODEL_LIMIT=1024**3;
export function modelFileError(file,limit=MODEL_LIMIT){
  if(!file)return 'Choose one model file.';
  if(!/\.(pt|pth|onnx)$/i.test(file.name||''))return 'Choose a .pt, .pth or .onnx model file.';
  if(!Number.isSafeInteger(file.size)||file.size<=0)return 'The model file is empty.';
  if(file.size>limit)return `Model exceeds the ${Math.round(limit/1024**2)} MB upload limit.`;
  return '';
}
export function modelDescription(model){
  const p=model?.probe;if(!p)return 'This model has not been checked yet. Select it to validate.';
  const detail=[p.framework,p.task,Array.isArray(p.classes)?p.classes.join(', '):'',p.imgsz?`${p.imgsz}px input`:''].filter(Boolean).join(' · ');
  const caveat=p.framework==='transformers'&&p.assumptions?.length?' · Uses default preprocessing'+(p.classes?.every(c=>/^class \d+$/.test(c))?'; class names unavailable.':'.'):'';
  return model.selectable?`Ready · ${detail}${caveat}`:p.reason||`Unavailable · ${detail||'unsupported model'}`;
}
// The web build (no Node backend) installs globalThis.studioWebModelUpload: Blob client upload + ONNX validation or
// .pth conversion in a Vercel Sandbox (web/model-upload.js). onStage(text) reports its longer stages.
export function uploadModelFile(file,{onProgress=()=>{},onStage=()=>{},xhrFactory=()=>new XMLHttpRequest(),webUpload=globalThis.studioWebModelUpload}={}){
  if(typeof webUpload==='function')return webUpload(file,{onProgress,onStage});
  return new Promise((resolve,reject)=>{
    const xhr=xhrFactory();xhr.open('POST','/api/segmentation/models/upload?name='+encodeURIComponent(file.name));xhr.timeout=6*60*1000;
    xhr.upload.onprogress=e=>onProgress(e.lengthComputable?Math.min(1,e.loaded/e.total):null);
    xhr.upload.onload=()=>onProgress(1);
    xhr.onload=()=>{let body;try{body=JSON.parse(xhr.responseText)}catch{return reject(Error('The model upload returned an unreadable response.'))}
      if(xhr.status<200||xhr.status>=300)return reject(Error(body.error||`Upload failed (HTTP ${xhr.status}).`));resolve(body)};
    xhr.onerror=()=>reject(Error('Model upload lost its connection. Retry when Studio is available.'));
    xhr.ontimeout=()=>reject(Error('Model validation timed out. Refresh the model list before retrying.'));
    xhr.onabort=()=>reject(Error('Model upload cancelled.'));xhr.send(file);
  });
}
export function createModelPicker({fetchImpl=globalThis.fetch,uploadImpl=uploadModelFile,onChange=()=>{},onSelect=()=>{},storage=globalThis.localStorage}={}){
  const key='glass-segmentation-model';let revision=0;
  let state={models:[],selectedId:'',lastModel:null,loading:false,busy:false,phase:'idle',progress:null,error:'',notice:'',maxUploadBytes:MODEL_LIMIT,savedModel:null};
  const emit=patch=>{state={...state,...patch};onChange(state)};
  async function json(url,options){const response=await fetchImpl(url,options),body=await response.json();if(!response.ok)throw Error(body.error||`Models unavailable (HTTP ${response.status}).`);return body}
  function upsert(model){const models=state.models.filter(m=>m.id!==model.id);models.push(model);return models.sort((a,b)=>a.name.localeCompare(b.name))}
  function accept(model){
    if(model&&!model.selectable)throw Error(modelDescription(model));
    emit({selectedId:model?.id||'',lastModel:model||null});
    try{model?storage?.setItem(key,JSON.stringify({id:model.id})):storage?.removeItem(key)}catch{}
    onSelect(model);
  }
  async function refresh(){
    const own=++revision;emit({loading:true,error:''});
    try{
      const body=await json('/api/segmentation/models');if(own!==revision)return;
      if(!Array.isArray(body.models))throw Error('Model registry returned no model list.');
      emit({models:body.models,maxUploadBytes:body.maxUploadBytes||MODEL_LIMIT});
      let selected=state.selectedId;
      if(!selected)try{selected=JSON.parse(storage?.getItem(key)||'null')?.id}catch{}
      const found=body.models.find(m=>m.id===selected);
      if(found?.selectable&&!state.busy)accept(found);
      else if(selected&&!selected.startsWith('saved:')&&!state.busy){accept(null);emit({notice:'The previously selected model is missing or needs validation.'})}
    }catch(error){if(own===revision)emit({error:error.message})}
    finally{if(own===revision)emit({loading:false})}
  }
  async function choose(id){
    if(state.busy)return;
    if(id===state.savedModel?.id){emit({selectedId:id,lastModel:null,error:''});onSelect({...state.savedModel,saved:true});return}
    if(!id){accept(null);return}
    const model=state.models.find(m=>m.id===id);if(!model){emit({error:'Choose a model from the registry.'});return}
    emit({busy:true,phase:'validating',error:'',notice:'',lastModel:model});++revision;
    try{
      const checked=model.probe?model:(await json('/api/segmentation/models/probe',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id})})).model;
      if(!checked?.id||checked.id!==id)throw Error('Model validation returned a different model.');
      emit({models:upsert(checked),lastModel:checked});accept(checked);
    }catch(error){emit({error:error.message})}
    finally{emit({busy:false,phase:'idle',loading:false})}
  }
  async function upload(file){
    if(state.busy)return;
    const problem=modelFileError(file,state.maxUploadBytes);if(problem){emit({error:problem});return}
    ++revision;emit({busy:true,loading:false,phase:'uploading',progress:0,error:'',notice:''});
    try{
      const result=await uploadImpl(file,{onProgress:progress=>emit({progress,phase:progress===1?'validating':'uploading'})});
      const model=result.model;if(!model?.id||!model.name)throw Error('Uploaded model was not returned by the registry.');
      emit({models:upsert(model),lastModel:model});
      if(model.selectable){accept(model);emit({notice:(result.duplicate?'Already uploaded · validated and selected.':'Model uploaded, validated and selected.')+(result.normalizedFrom?' Stored as .pt for the YOLO runner; original checkpoint bytes preserved.':'')})}
      else emit({error:modelDescription(model),notice:'File saved in the model registry; it cannot be selected by this runner.'});
    }catch(error){emit({error:error.message})}
    finally{emit({busy:false,phase:'idle',progress:null})}
  }
  function setSavedModel(name){const model={id:'saved:'+name,name};emit({savedModel:model,selectedId:model.id,lastModel:null})}
  return {refresh,choose,upload,setSavedModel,getState:()=>state};
}

export function mountModelUpload(dialog,{onSelect}={}){
  const select=dialog.querySelector('#models'),anchor=select.closest('label'),panel=document.createElement('section');panel.className='model-upload';panel.setAttribute('aria-label','Upload segmentation model');
  panel.innerHTML='<div class="model-upload-actions"><button type="button" class="btn primary" data-upload>Upload model…</button><button type="button" class="btn" data-refresh>Refresh models</button></div><input type="file" accept=".pt,.pth,.onnx" aria-label="Upload segmentation model file" hidden><button type="button" class="model-drop">Drop a model here, or click to choose</button><p class="model-upload-help">Known YOLO checkpoints or SegFormer state dictionaries (.pt / .pth) · architecture and tensor shapes are checked · ONNX requires model-node configuration · up to 1 GB</p><progress aria-label="Model upload progress" max="1" hidden></progress><p data-status role="status" aria-live="polite"></p><p data-error role="alert" hidden></p><p data-card class="model-card-detail"></p>';
  anchor.after(panel);const query=s=>panel.querySelector(s),input=query('input'),upload=query('[data-upload]'),refresh=query('[data-refresh]'),drop=query('.model-drop'),progress=query('progress');
  select.setAttribute('aria-label','Segmentation model');
  const controller=createModelPicker({onSelect,onChange:state=>{
    select.replaceChildren(new Option('None',''));
    if(state.savedModel)select.add(new Option(state.savedModel.name+' · saved result',state.savedModel.id));
    for(const m of state.models){const option=new Option(`${m.name} · ${m.sourceLabel||m.source}${m.probe&&!m.selectable?' · unsupported':!m.probe?' · check required':''}`,m.id);option.disabled=!!m.probe&&!m.selectable;select.add(option)}
    select.value=state.selectedId;select.disabled=state.busy||state.loading;
    for(const button of [upload,refresh,drop])button.disabled=state.busy;refresh.disabled||=state.loading;
    upload.textContent=state.busy?(state.phase==='validating'?'Validating model…':'Uploading model…'):'Upload model…';
    progress.hidden=!state.busy;if(state.phase==='uploading'&&state.progress!=null)progress.value=state.progress;else progress.removeAttribute('value');
    query('[data-status]').textContent=state.busy?(state.phase==='validating'?'Checking model architecture, segmentation task and classes…':`Uploading${state.progress!=null?' · '+Math.round(state.progress*100)+'%':'…'}`):state.loading?'Reading model registry…':state.notice;
    query('[data-error]').textContent=state.error;query('[data-error]').hidden=!state.error;query('[data-card]').textContent=state.lastModel?`${state.lastModel.name} · ${modelDescription(state.lastModel)}`:'';
    panel.dataset.tone=state.busy?'processing':state.error?'error':state.notice?'completed':'idle';
  }});
  const pick=()=>input.click();upload.onclick=drop.onclick=pick;refresh.onclick=()=>controller.refresh();
  input.onchange=()=>{if(input.files?.length===1)void controller.upload(input.files[0]);input.value=''};
  drop.ondragover=e=>{e.preventDefault();if(!drop.disabled)drop.classList.add('drag-over')};drop.ondragleave=()=>drop.classList.remove('drag-over');
  drop.ondrop=e=>{e.preventDefault();e.stopPropagation();drop.classList.remove('drag-over');if(drop.disabled)return;if(e.dataTransfer.files.length!==1){query('[data-error]').hidden=false;query('[data-error]').textContent='Drop one model file at a time.';return}void controller.upload(e.dataTransfer.files[0])};
  select.onchange=()=>controller.choose(select.value);void controller.refresh();return controller;
}
