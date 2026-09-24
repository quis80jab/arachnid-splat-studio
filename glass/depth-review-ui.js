import {paintDepth,renderDepthLegend,parseNpy,float32Depth,onDepthRangeChange,clearDepthRange} from './depth-colormap.js';
const el=(tag,text,className)=>{const n=document.createElement(tag);if(text)n.textContent=text;if(className)n.className=className;return n};
const artifact=(id,file)=>`/api/depth/studies/${id}/artifact?path=${encodeURIComponent(file)}`;
async function json(url,options){const response=await fetch(url,options),data=await response.json();if(!response.ok)throw Error(data.error||response.statusText);return data}
export function formatCaptureClock(timestamp,clock){
  if(timestamp==null)return '';
  const raw=String(timestamp);
  if(!/^-?\d+$/.test(raw))return 'invalid recorded timestamp';
  if(!['Global Time','UTC','unix-epoch'].includes(clock))return `${clock||'unknown recorder clock'} · ${raw} ns`;
  const date=new Date(Number(BigInt(raw))/1e6);
  return Number.isFinite(date.getTime())?date.toISOString():'invalid UTC timestamp';
}

export async function mountDepthReview(parent,capture,audit,{hideControls=false}={}){
  const section=el('section',null,'depth-study');section.append(el('h3','Depth Anything'));
  const controls=el('div',null,'depth-controls'),topic=el('select'),model=el('select'),count=el('input');
  topic.setAttribute('aria-label','Depth input color topic');model.setAttribute('aria-label','Depth model');
  count.type='number';count.min='1';count.max='32';count.value='8';count.setAttribute('aria-label','Depth sample frames');
  for(const t of audit.topics.filter(t=>t.role==='color'&&t.count>0))topic.append(new Option(t.topic,t.topic));
  const run=el('button','Run depth study','btn'),cancel=el('button','Cancel','btn');cancel.hidden=true;
  controls.append(topic,model,count,run,cancel);controls.hidden=hideControls;section.append(controls,el('p','Sample real frames → predict relative depth → compare with recorded sensor depth. Saved predictions do not replace the sensor or establish metric scale.','muted'));
  const status=el('p','Checking depth runtime…','depth-state'),review=el('div');status.setAttribute('role','status');section.append(status,review);parent.append(section);
  let currentId=null,busy=false,terminalState='idle';
  function setBusy(value){busy=value;run.disabled=value||!topic.value;topic.disabled=value;model.disabled=value;count.disabled=value;cancel.hidden=!value;section.classList.toggle('processing',value);document.dispatchEvent(new CustomEvent('depth-study-status',{detail:{captureId:capture.id,state:value?'processing':terminalState}}))}
  function show(study){
    if(!section.isConnected)return;currentId=study.id;
    terminalState=study.state;
    if(study.state!=='done'){section.classList.remove('ready');status.textContent=study.error||[study.stage,study.detail,study.completed!=null?`${study.completed}/${study.total??'…'}`:null].filter(Boolean).join(' · ');return}
    const report=study.report,frames=report.frames||[];review.replaceChildren();
    status.textContent=`${frames.length} predicted frames · ${report.model||study.model} · ${report.runtime?.device||report.device||'recorded runtime'} · relative depth`;
    section.classList.add('ready');
    // PRE colour | sensor depth (metres) | Depth Anything, all drawn client-side with the ONE shared
    // depth colormap. DA is shown in metres when the study measured a per-frame affine against the
    // sensor (diagnostic-affine); otherwise it is the raw relative prediction, labelled relative.
    const images=el('div',null,'depth-comparison depth-comparison-3');
    const figure=(caption)=>{const f=el('figure'),c=el('canvas'),legend=el('div'),cap=el('figcaption',caption);c.hidden=true;f.append(cap,c,legend);images.append(f);return {f,c,legend,cap}};
    const pre=el('figure'),rgb=el('img');rgb.alt='Recorded color frame';pre.append(el('figcaption','PRE · COLOR'),rgb);images.append(pre);
    const sensorFig=figure('SENSOR · METRES'),daFig=figure('DEPTH ANYTHING');
    const scrub=el('input');scrub.type='range';scrub.min='0';scrub.max=String(Math.max(0,frames.length-1));scrub.value='0';scrub.step='1';scrub.setAttribute('aria-label','Depth preview frame');
    const detail=el('p',null,'muted');review.append(images,scrub,detail);
    const cmpFrames=new Map((study.comparison?.state==='measured'?study.comparison.frames||[]:[]).map(f=>[f.name,f]));
    const cmpDir=study.comparison?.directory||'comparison';
    const cache=new Map(),fetchBuf=async url=>{if(!cache.has(url))cache.set(url,fetch(url).then(r=>{if(!r.ok)throw Error(`HTTP ${r.status}`);return r.arrayBuffer()}));return cache.get(url)};
    let revision=0,last=null;
    const paint=(fig,view,label)=>{if(!view){fig.c.hidden=true;fig.legend.replaceChildren();clearDepthRange('study-'+label);return}const res=paintDepth(fig.c,{...view,viewId:'study-'+label});fig.c.hidden=false;renderDepthLegend(fig.legend,{range:res.range,metric:view.metric,label:view.metric?label:label+' · relative'})};
    const repaint=()=>{if(!last||!section.isConnected)return;paint(sensorFig,last.sensor,'sensor');paint(daFig,last.da,'depth-anything')};
    let queued=false;const unsubscribe=onDepthRangeChange(()=>{if(!section.isConnected){unsubscribe();return}if(queued)return;queued=true;setTimeout(()=>{queued=false;repaint()},0)});
    const update=async()=>{const frame=frames[Number(scrub.value)];if(!frame)return;const own=++revision;const source=study.inputs?.frames?.find(f=>f.name===frame.name);
      rgb.src=artifact(study.id,'inputs/images/'+frame.name);
      const timestamp=source?.timestamp_ns??source?.logTimeNs,clock=source?.clockDomain??study.inputs?.registration?.clockDomain??study.inputs?.clockDomain;
      const stamp=formatCaptureClock(timestamp,clock),notes=[];
      const view={sensor:null,da:null};
      try{if(source?.sensorDepth&&source.sensorShape){const [h,w]=source.sensorShape;view.sensor={width:w,height:h,values:float32Depth(await fetchBuf(artifact(study.id,'inputs/'+source.sensorDepth)),w,h),metric:true}}else notes.push('no registered sensor depth for this frame')}catch(e){notes.push('sensor depth unavailable · '+e.message)}
      const aligned=cmpFrames.get(frame.name)?.diagnosticAffinePath;
      try{if(aligned){const npy=parseNpy(await fetchBuf(artifact(study.id,cmpDir+'/'+aligned)));view.da={...npy,metric:true};daFig.cap.textContent='DEPTH ANYTHING · METRES (per-frame affine)'}
        else if(frame.rawDepthPath){const npy=parseNpy(await fetchBuf(artifact(study.id,'prediction/'+frame.rawDepthPath)));view.da={...npy,metric:false};daFig.cap.textContent='DEPTH ANYTHING · RELATIVE'}
        else notes.push('no raw prediction array')}catch(e){notes.push('prediction unavailable · '+e.message)}
      if(own!==revision)return;last=view;repaint();
      detail.textContent=`${Number(scrub.value)+1}/${frames.length} · ${frame.name} · ${(frame.validFraction*100).toFixed(1)}% valid${stamp?' · '+stamp:''}. One colormap (near red → far blue) for sensor and Depth Anything${view.da&&!view.da.metric?'; Depth Anything is relative until a sensor comparison is measured':''}.${notes.length?' '+notes.join(' · '):''}`;
    };scrub.oninput=()=>void update();void update();
    const reportLink=el('a','Open depth report ↗');reportLink.href=artifact(study.id,'prediction/report.json');reportLink.target='_blank';
    const inputsLink=el('a','Capture + calibration report ↗');inputsLink.href=artifact(study.id,'inputs/inputs.json');inputsLink.target='_blank';
    const links=el('div',null,'depth-links');links.append(reportLink,inputsLink);review.append(links,el('p',study.training?.reason||'Reconstruction improvement has not been measured yet.','reconstruction-warning'));
    const comparison=study.comparison;
    if(comparison?.state==='measured'){
      const a=comparison.aggregate;review.append(el('p',`Sensor agreement · ${a.frames} aligned frames · held-out RMSE ${a.rmseM.toFixed(3)} m · AbsRel ${(a.absRel*100).toFixed(1)}%. A separate per-frame affine was fitted; this does not establish metric reconstruction.`,'muted'));
      if(a.bySensorZ?.length){const bands=el('ul');for(const band of a.bySensorZ)bands.append(el('li',`${band.band}: ${band.rmseM?.toFixed(3)??'unmeasured'} m RMSE · ${band.pixels.toLocaleString()} held-out pixels`));review.append(bands,el('p','Missing sensor regions were not evaluated. Far-range sensor outliers are retained in these numbers; no accuracy gate is claimed.','reconstruction-warning'))}
      const compareLink=el('a','Sensor comparison + error images ↗');compareLink.href=artifact(study.id,(comparison.directory||'comparison')+'/'+comparison.contactSheet);compareLink.target='_blank';review.append(compareLink);
    }else if(comparison)review.append(el('p',`Sensor comparison ${comparison.state}: ${comparison.reason}`,'reconstruction-warning'));
    document.dispatchEvent(new CustomEvent('depth-study-status',{detail:{captureId:capture.id,state:'done',id:study.id,frames:frames.length}}));
  }
  async function follow(job){
    setBusy(true);currentId=job.id;
    try{while(job.state==='processing'){show(job);await new Promise(r=>setTimeout(r,1000));if(!section.isConnected)return;job=await json('/api/jobs/'+job.id)}show(job)}catch(error){status.textContent=error.message}finally{setBusy(false)}
  }
  run.onclick=async()=>{review.replaceChildren();section.classList.remove('ready');setBusy(true);status.textContent='Starting real depth inference…';try{await follow(await json('/api/depth/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:capture.id,topic:topic.value,model:model.value,maxFrames:Number(count.value)})}))}catch(error){status.textContent=error.message;setBusy(false)}};
  cancel.onclick=async()=>{try{await json(`/api/depth/studies/${currentId}/cancel`,{method:'POST'});status.textContent='Stopping depth inference…'}catch(error){status.textContent=error.message}};
  try{
    const [available,history]=await Promise.all([json('/api/depth/models'),json('/api/depth?id='+encodeURIComponent(capture.id))]);
    if(!section.isConnected)return;for(const m of available.models)model.append(new Option(m.name,m.id));setBusy(false);
    status.textContent=available.runtimeReady?'Depth runtime available. Choose a color topic and sample count.':'Depth runtime is not installed; a run will report the missing dependency.';
    const latest=history.studies[0];if(latest){if(latest.state==='processing')follow(latest);else show(latest)}
  }catch(error){status.textContent=error.message;run.disabled=true}
  const pick=(select,value)=>{if(value&&[...select.options].some(o=>o.value===value))select.value=value};
  return {setModel:v=>pick(model,v),setTopic:v=>pick(topic,v),setCount:v=>{count.value=String(Math.max(1,Math.min(32,v||8)))},run:()=>{if(!busy&&!run.disabled)run.click();else if(busy)status.textContent='A depth study is already running.';else status.textContent=status.textContent||'Depth study cannot run for this recording.'},isBusy:()=>busy};
}
