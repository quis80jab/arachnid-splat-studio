export function frameRunKey(spec){
  if(!spec)return null;
  return JSON.stringify([spec.captureId,spec.topic,spec.frameIndex,spec.timestampNs,spec.modelId,spec.modelMtime||null,spec.confidence,spec.imgsz]);
}
export function inferenceSpec(frame,model,confidence,imgsz=512){
  if(!frame?.color||!frame.captureId||!model?.selectable)return null;
  return {...frame,modelId:model.id,modelMtime:model.mtime||null,confidence,imgsz,color:undefined};
}
export function createFrameRunner({fetchImpl=globalThis.fetch,onChange=()=>{},delay=ms=>new Promise(r=>setTimeout(r,ms)),storage=globalThis.localStorage}={}){
  const results=new Map();let state={busy:false,job:null,error:'',cancelling:false},cancelRequested=false;
  const emit=patch=>{state={...state,...patch};onChange(state)};
  async function json(url,options={}){const r=await fetchImpl(url,{...options,signal:AbortSignal.timeout(15000)});const body=await r.json();if(!r.ok)throw Error(body.error||`Frame request failed (${r.status})`);return body}
  const remember=id=>{try{id?storage?.setItem('glass-active-segmentation-run',id):storage?.removeItem('glass-active-segmentation-run')}catch{}};
  async function follow(job){
    let misses=0;
    while(job.state==='processing'){
      emit({job});
      if(cancelRequested){await json(`/api/segmentation/runs/${job.id}/cancel`,{method:'POST'});cancelRequested=false}
      await delay(650);
      try{job=await json(`/api/segmentation/runs/${job.id}`);misses=0}catch(error){if(++misses>=5)throw Error('Lost contact with frame inference. Reopen Studio to reconnect.');emit({error:error.message})}
    }
    if(job.state==='done'){
      results.set(frameRunKey(job.request),job);if(results.size>50)results.delete(results.keys().next().value);
    }
    remember(null);emit({job,error:job.state==='failed'?job.error||'Inference failed':'',busy:false,cancelling:false});return job;
  }
  async function run(spec,png){
    if(state.busy)return null;
    if(!spec||!png){emit({error:'Choose a validated model and a color frame first.'});return null}
    cancelRequested=false;emit({busy:true,job:null,error:'',cancelling:false});
    try{const job=await json('/api/segmentation/run?spec='+encodeURIComponent(JSON.stringify(spec)),{method:'POST',headers:{'Content-Type':'image/png'},body:png});remember(job.id);return await follow(job)}
    catch(error){emit({busy:false,error:error.message,cancelling:false});return null}
  }
  async function restore(){let id;try{id=storage?.getItem('glass-active-segmentation-run')}catch{}if(!id||state.busy)return;emit({busy:true,error:''});try{await follow(await json(`/api/segmentation/runs/${encodeURIComponent(id)}`))}catch(error){emit({busy:false,error:error.message})}}
  function cancel(){if(!state.busy)return;cancelRequested=true;emit({cancelling:true})}
  return {run,cancel,restore,result:spec=>results.get(frameRunKey(spec))||null,getState:()=>state};
}
export function resultCaption(job){
  const r=job.report||{},seconds=r.seconds!=null?`${Number(r.seconds).toFixed(2)}s`:null;
  return [job.model.name,r.framework,r.device,seconds].filter(Boolean).join(' · ');
}
