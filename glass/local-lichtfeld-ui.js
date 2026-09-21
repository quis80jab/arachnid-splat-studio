import {mountAppleTraining} from './apple-training-ui.js';
const el=(tag,text,className)=>{const n=document.createElement(tag);if(text)n.textContent=text;if(className)n.className=className;return n};

// A rendered frame belongs to exactly one run and recorded camera. Switching
// either invalidates pending responses and releases the previous image URL.
export function createLocalPreview({runId,fetchImpl=globalThis.fetch,onChange=()=>{},
  createURL=blob=>URL.createObjectURL(blob),revokeURL=url=>URL.revokeObjectURL(url)}={}){
  let state={phase:'checking',cameras:[],selected:'',available:false,imageUrl:null,message:'Checking local renderer…'},revision=0,abort=null,disposed=false;
  const emit=patch=>{state={...state,...patch};if(!disposed)onChange(state)};
  const clearImage=()=>{if(state.imageUrl)revokeURL(state.imageUrl);state={...state,imageUrl:null}};
  const invalidate=()=>{revision++;abort?.abort();abort=null};
  const endpoint=action=>`/api/lichtfeld/runs/${encodeURIComponent(runId)}/${action}`;
  async function errorFor(response){let data;try{data=await response.json()}catch{}return Error(data?.error||`Local renderer request failed (${response.status})`)}
  async function load(){
    invalidate();const ticket=revision;abort=new AbortController();clearImage();emit({phase:'checking',available:false,message:'Checking local renderer…'});
    try{
      const response=await fetchImpl(endpoint('local-preview'),{signal:abort.signal});
      if(!response.ok)throw await errorFor(response);
      const data=await response.json();if(disposed||ticket!==revision)return;
      const cameras=(data.cameras||[]).filter(c=>typeof c.name==='string'&&c.name);
      const selected=cameras.some(c=>c.name===state.selected)?state.selected:
        cameras.some(c=>c.name===data.defaultImageName)?data.defaultImageName:cameras[0]?.name||'';
      const available=data.capabilities?.available===true&&!!selected;
      emit({phase:available?'idle':'unavailable',available,cameras,selected,
        message:available?'Ready · local Mac renderer. Choose a recorded camera, then render.':data.capabilities?.reason||'No supported recorded camera is available.'});
    }catch(error){if(!disposed&&ticket===revision)emit({phase:'error',available:false,message:error.message})}
  }
  function select(name){
    if(disposed||!state.cameras.some(c=>c.name===name))return;
    invalidate();clearImage();emit({selected:name,phase:state.available?'idle':'unavailable',message:'Camera changed · render to update this view.'});
  }
  async function perform(action){
    if(disposed||!state.available||!state.selected||['rendering','opening','checking'].includes(state.phase))return;
    invalidate();const ticket=revision;abort=new AbortController();
    if(action==='local-preview')clearImage();
    emit({phase:action==='local-preview'?'rendering':'opening',message:action==='local-preview'?'Rendering on this Mac…':'Opening native LichtFeld…'});
    try{
      const response=await fetchImpl(endpoint(action),{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({imageName:state.selected}),signal:abort.signal});
      if(!response.ok)throw await errorFor(response);
      if(action==='local-preview'){
        if(!/^image\/png(?:;|$)/i.test(response.headers.get('content-type')||''))throw Error('Local renderer did not return a PNG frame.');
        const blob=await response.blob();if(!blob.size)throw Error('Local renderer returned an empty frame.');
        if(disposed||ticket!==revision)return;
        clearImage();emit({phase:'rendered',imageUrl:createURL(blob),message:`Rendered locally · ${state.selected} · recorded camera orientation`});
      }else{
        const result=await response.json();if(disposed||ticket!==revision)return;
        if(result.status!=='opened')throw Error('Native viewer did not confirm launch.');
        emit({phase:'opened',message:'Native viewer opened · drag or arrows to orbit, scroll to zoom, R restores this camera.'});
      }
    }catch(error){if(!disposed&&ticket===revision)emit({phase:'error',message:error.message})}
  }
  return {load,select,render:()=>perform('local-preview'),open:()=>perform('local-open'),getState:()=>state,
    dispose(){disposed=true;invalidate();clearImage()}};
}

export function mountLocalLichtfeld(parent,runId){
  const section=el('section',null,'local-lichtfeld');section.setAttribute('aria-label','Local LichtFeld renderer');parent.append(section);
  const header=el('div',null,'local-lichtfeld-heading'),dot=el('i',null,'status-dot'),title=el('h4','LichtFeld · This Mac');header.append(dot,title);
  const note=el('p','Render the trained splat locally using its recorded camera. Experimental Apple GPU fine-tuning is available below.','muted');
  const controls=el('div',null,'local-lichtfeld-controls'),label=el('label','Camera'),choose=el('select');choose.setAttribute('aria-label','Local render camera');label.append(choose);
  const render=el('button','Render in Studio','btn primary'),open=el('button','Open native viewer','btn'),retry=el('button','Check local renderer','btn');
  for(const button of [render,open,retry])button.type='button';controls.append(label,render,open,retry);
  const status=el('p',null,'local-lichtfeld-status');status.setAttribute('role','status');status.setAttribute('aria-live','polite');
  const image=el('img');image.className='local-lichtfeld-frame';image.hidden=true;
  section.append(header,note,controls,status,image);
  const disposeTraining=mountAppleTraining(section,runId);
  const controller=createLocalPreview({runId,onChange:state=>{
    const busy=['rendering','opening','checking'].includes(state.phase);
    section.dataset.phase=state.phase;section.setAttribute('aria-busy',String(busy));
    if(choose.options.length!==state.cameras.length||Array.from(choose.options).some((o,i)=>o.value!==state.cameras[i].name)){
      choose.replaceChildren();for(const camera of state.cameras)choose.append(new Option(camera.name,camera.name));
    }
    choose.value=state.selected;choose.disabled=busy||!state.cameras.length;
    render.disabled=open.disabled=busy||!state.available;retry.disabled=busy;
    dot.className='status-dot '+(busy?'processing':['rendered','opened'].includes(state.phase)?'ready':state.phase==='error'?'error':'');
    status.textContent=state.message;
    image.hidden=!state.imageUrl;
    if(state.imageUrl){image.src=state.imageUrl;image.alt=`Local LichtFeld render of ${runId}, camera ${state.selected}`}else image.removeAttribute('src');
  }});
  choose.onchange=()=>controller.select(choose.value);render.onclick=()=>void controller.render();open.onclick=()=>void controller.open();retry.onclick=()=>void controller.load();
  void controller.load();
  const observer=new MutationObserver(()=>{if(!section.isConnected){controller.dispose();disposeTraining.dispose();observer.disconnect()}});observer.observe(document.body,{childList:true,subtree:true});
  return ()=>{controller.dispose();disposeTraining.dispose();observer.disconnect();section.remove()};
}
