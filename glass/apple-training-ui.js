const busy=s=>['validating','preparing','training','cancelling'].includes(s);
const idOK=id=>typeof id==='string'&&/^apple-[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/.test(id);
export function formatAppleTrainingQuality(q) {
  const valid=m=>m&&[m.before,m.after,m.delta].every(Number.isFinite)&&Math.abs(m.after-m.before-m.delta)<=1e-9*Math.max(1,Math.abs(m.delta));
  if(!q||q.sameCameras!==true||!Number.isSafeInteger(q.cameraCount)||q.cameraCount<1||!valid(q.psnrDb)||!valid(q.ssim))return 'Comparable held-out PSNR/SSIM summary unavailable.';
  const metric=(m,digits,unit='')=>`${m.before.toFixed(digits)} → ${m.after.toFixed(digits)}${unit} (Δ ${m.delta>=0?'+':''}${m.delta.toFixed(digits)})`;
  const depth=valid(q.depthRmseM)&&valid(q.depthCoverage)&&q.depthRmseM.before>=0&&q.depthRmseM.after>=0&&q.depthCoverage.before>0&&q.depthCoverage.after>0&&q.depthCoverage.before<=1&&q.depthCoverage.after<=1
    ?` Recorded-depth RMSE: ${metric(q.depthRmseM,4,' m')}; valid-surface coverage: ${(q.depthCoverage.before*100).toFixed(1)}% → ${(q.depthCoverage.after*100).toFixed(1)}%. Depth is evaluated on rendered valid pixels; this is not CUDA parity qualification.`:'';
  return `Held-out quality · same ${q.cameraCount} ${q.cameraCount===1?'camera':'cameras'} before and after. Mean PSNR: ${metric(q.psnrDb,4,' dB')}; mean SSIM: ${metric(q.ssim,5)}.${depth}`;
}
export function createAppleTrainingController({runId,fetchImpl=globalThis.fetch,onChange=()=>{},schedule=setTimeout,unschedule=clearTimeout}={}) {
  let state={status:'idle',available:false,job:null,artifacts:[],qualityText:'',message:'Check this Mac before training.'},disposed=false,revision=0,timer,abort;
  const emit=patch=>{state={...state,...patch};if(!disposed)onChange(structuredClone(state))};
  const invalidate=()=>{revision++;abort?.abort();unschedule(timer);abort=new AbortController();return revision};
  async function request(url,body){const response=await fetchImpl(url,{...(body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{}),signal:abort.signal});const data=await response.json();if(!response.ok)throw Error(data.error||`Apple training request failed (${response.status})`);return data}
  function accept(job) {
    if(!idOK(job.id)||job.runId!==runId)throw Error('Apple job identity does not match this run');
    const experimental=job.productionTraining===false&&job.fullTrainingParity===false;
    const verified=experimental&&job.status==='experimental-complete'&&job.artifactVerified===true;
    const names=verified?['report','trainedPLY','checkpoint']:experimental&&job.status==='cancelled'&&job.exitCode===130?['checkpoint']:[];
    const artifacts=names.flatMap(name=>{
      const a=job.artifacts?.[name],url=`/api/lichtfeld/apple/jobs/${job.id}?artifact=${name}`;
      const viewerUrl=name==='trainedPLY'?`/splat-viewer/viewer_template.html?content=${encodeURIComponent(url)}&settings=${encodeURIComponent(`/api/lichtfeld/runs/${encodeURIComponent(runId)}/viewer-settings`)}&noanim`:undefined;
      return a?.verified===true&&a.bytes>0&&/^[a-f0-9]{64}$/.test(a.sha256||'')&&a.url===url?[{name,url,...(viewerUrl?{viewerUrl}:{})}]:[];
    });
    const qualityText=verified&&artifacts.some(a=>a.name==='report')?formatAppleTrainingQuality(job.qualitySummary):'';
    const resumed=idOK(job.parentId)&&Number.isInteger(job.resumedFromIteration)?` · resumed from iteration ${job.resumedFromIteration} of ${job.parentId}`:'';
    emit({job,status:job.status,artifacts,qualityText,resumeAdmission:state.resumeAdmission?.parentId===job.id?state.resumeAdmission:null,message:job.error||(job.status==='preparing'&&job.stage?`${job.stage} · preparing training data`:`${job.status} · ${job.progress?.iteration||0}/${job.iterations} iterations${resumed}`)});
    if(busy(job.status))timer=schedule(()=>void poll(),750);
  }
  async function poll(){const ticket=invalidate(),id=state.job?.id;if(!id)return;
    try{const job=await request(`/api/lichtfeld/apple/jobs/${id}`);if(!disposed&&ticket===revision)accept(job)}
    catch(e){if(!disposed&&ticket===revision){emit({message:e.message,artifacts:[],qualityText:''});if(busy(state.status))timer=schedule(()=>void poll(),1500)}}
  }
  async function check(){if(disposed||busy(state.status))return;const ticket=invalidate();emit({status:'checking',available:false,job:null,artifacts:[],qualityText:'',message:'Checking native Apple GPU capabilities…'});
    try{const c=await request('/api/lichtfeld/apple');if(disposed||ticket!==revision)return;
      const jobs=await request(`/api/lichtfeld/apple/jobs?runId=${encodeURIComponent(runId)}`);if(disposed||ticket!==revision)return;
      const depth=c.metricDepthLoss==='expected-camera-z-l1-experimental'?await request(`/api/lichtfeld/runs/${encodeURIComponent(runId)}/apple-depth`):{available:false,reason:'This build has no metric depth supervision.'};if(disposed||ticket!==revision)return;
      emit({depth});
      if(!Array.isArray(jobs))throw Error('Invalid Apple job list');
      const own=jobs.filter(j=>j&&j.runId===runId&&idOK(j.id)&&(busy(j.status)||['experimental-complete','cancelled','failed'].includes(j.status)));
      const available=c.available===true&&c.experimentalTraining===true&&c.productionTraining===false&&c.fullTrainingParity===false;emit({available,capabilities:c,status:available?'ready':'unavailable',message:available?'Experimental Apple GPU training. No CUDA or MRNF parity.':c.reason||'Experimental trainer unavailable.'});
      const job=own.find(j=>busy(j.status))||own[0];if(job)accept(job);
    }
    catch(e){if(!disposed&&ticket===revision)emit({status:'error',message:e.message})}
  }
  async function experimentalTrain(iterations,options={}){if(disposed||!state.available||busy(state.status)||state.status==='checking')return;
    if(!Number.isInteger(iterations)||iterations<1||iterations>1000){emit({message:'Choose an integer from 1 to 1000.'});return}
    if(!options||typeof options!=='object'||Array.isArray(options)||Object.keys(options).some(k=>!['strategy','loss','maxGaussians','refineEvery','growFraction','gradientThreshold','pruneOpacity','depthWeight'].includes(k))){emit({message:'Unsupported training options.'});return}
    if(Object.hasOwn(options,'depthWeight')&&(!Number.isFinite(options.depthWeight)||options.depthWeight<0||options.depthWeight>10||options.depthWeight>0&&!state.depth?.available)){emit({message:'Metric depth is unavailable or its weight is outside [0,10].'});return}
    const strategy=Object.hasOwn(options,'strategy')?options.strategy:'fixed-count',loss=Object.hasOwn(options,'loss')?options.loss:'l1',limit=state.capabilities?.maxGaussiansLimit??2000000;
    if(!['fixed-count','gradient-refine'].includes(strategy)||!state.capabilities?.strategies?.includes(strategy)||!['l1','l2','l1-ssim'].includes(loss)||!state.capabilities?.losses?.includes(loss)){emit({message:'This native build does not advertise the requested strategy/objective.'});return}
    const bounds={maxGaussians:[1,limit,true],refineEvery:[1,1000000,true],growFraction:[0,1],gradientThreshold:[0,Infinity],pruneOpacity:[0,1]};
    if(strategy==='fixed-count'&&Object.keys(bounds).some(k=>Object.hasOwn(options,k))){emit({message:'Refinement options require gradient-refine.'});return}
    if(Object.entries(bounds).some(([key,[min,max,integer]])=>Object.hasOwn(options,key)&&(!Number.isFinite(options[key])||!Number.isFinite(Math.fround(options[key]))||integer&&!Number.isInteger(options[key])||options[key]<min||options[key]>max||key==='pruneOpacity'&&Math.fround(options[key])>=1))){emit({message:'Training options exceed the supported bounds.'});return}
    const ticket=invalidate();emit({status:'validating',job:null,artifacts:[],qualityText:'',message:'Validating approved seed and dataset…'});
    try{const job=await request(`/api/lichtfeld/runs/${encodeURIComponent(runId)}/apple-train`,{iterations,experimental:true,...options});if(!disposed&&ticket===revision)accept(job)}
    catch(e){if(!disposed&&ticket===revision)emit({status:'error',message:e.message})}
  }
  async function cancel(){if(disposed||!state.job||!busy(state.status))return;const ticket=invalidate();emit({status:'cancelling',artifacts:[],qualityText:'',message:'Cancelling; waiting for the native checkpoint…'});
    try{const job=await request(`/api/lichtfeld/apple/jobs/${state.job.id}/cancel`,{});if(!disposed&&ticket===revision)accept(job)}
    catch(e){if(!disposed&&ticket===revision){emit({message:e.message});timer=schedule(()=>void poll(),1500)}}
  }
  // Resume is two explicit steps: a read-only admission dry run (native CPU
  // inspection, nothing staged) whose result is shown, then a confirmed launch
  // of exactly that admitted {parentId,totalIterations}. Both are refused by
  // the server unless the job is terminal with a verified checkpoint.
  const resumable=()=>!disposed&&state.job&&!busy(state.status)&&state.status!=='checking'&&['cancelled','experimental-complete'].includes(state.job.status)&&state.job.artifacts?.checkpoint?.verified===true;
  async function describeResume(totalIterations){
    if(!resumable())return;
    if(!Number.isInteger(totalIterations)||totalIterations<1||totalIterations>1000){emit({resumeAdmission:null,message:'Choose an absolute resume total from 1 to 1000.'});return}
    const ticket=invalidate(),id=state.job.id;emit({resumeAdmission:null,message:'Checking resume admission (read-only native inspection; nothing is staged or launched)…'});
    try{const a=await request(`/api/lichtfeld/apple/jobs/${id}/resume-admission?totalIterations=${totalIterations}`);if(disposed||ticket!==revision)return;
      if(a.parentId!==id||a.dryRun!==true||a.resumeAuthorized!==false)throw Error('Resume admission did not describe this job');
      emit({resumeAdmission:a,message:a.eligible===true?`Resume admissible: ${a.completedIterations} → ${a.totalIterations} iterations (${a.remainingIterations} remaining). Nothing was staged or launched; confirm to launch a new linked job.`:`Resume refused (${a.code}): ${a.reason}`})}
    catch(e){if(!disposed&&ticket===revision)emit({resumeAdmission:null,message:e.message})}
  }
  async function resume(totalIterations){
    const a=state.resumeAdmission;if(!resumable()||!a||a.eligible!==true||a.parentId!==state.job.id||a.totalIterations!==totalIterations)return;
    const ticket=invalidate();emit({status:'validating',artifacts:[],qualityText:'',resumeAdmission:null,message:'Staging exclusive copies under the launch lease and starting the continuation…'});
    try{const job=await request(`/api/lichtfeld/apple/jobs/${a.parentId}/resume`,{totalIterations});if(!disposed&&ticket===revision)accept(job)}
    catch(e){if(!disposed&&ticket===revision)emit({status:'error',message:e.message})}
  }
  return {check,experimentalTrain,cancel,describeResume,resume,poll,getState:()=>structuredClone(state),dispose(){disposed=true;invalidate()}};
}

export function mountAppleTraining(parent,runId) {
  const el=(tag,text)=>{const n=document.createElement(tag);if(text)n.textContent=text;return n};
  const section=el('section'),title=el('h4','This Mac · Apple GPU (experimental)'),note=el('p','Train from this validated run. Gradient refine can split and prune Gaussians; it is experimental, without MRNF or CUDA parity.');section.className='apple-training';
  const count=el('input');count.type='number';count.min='1';count.max='1000';count.step='1';count.value='10';count.setAttribute('aria-label','Experimental training iterations');
  const iterations=el('label','Iterations ');iterations.append(count);
  const strategy=el('select'),loss=el('select'),strategyLabel=el('label','Strategy '),lossLabel=el('label','Objective ');
  for(const [value,label] of [['fixed-count','Fixed count'],['gradient-refine','Gradient refine (experimental)']]){const option=el('option',label);option.value=value;strategy.append(option)}
  for(const [value,label] of [['l1','L1'],['l1-ssim','L1 + SSIM'],['l2','L2']]){const option=el('option',label);option.value=value;loss.append(option)}strategyLabel.append(strategy);lossLabel.append(loss);
  const maximum=el('input'),interval=el('input'),maxLabel=el('label','Maximum Gaussians '),refineLabel=el('label','Refine every (iterations) ');
  for(const input of [maximum,interval]){input.type='number';input.min='1';input.step='1'}maximum.max='2000000';maximum.value='1000000';interval.max='1000000';interval.value='100';maxLabel.append(maximum);refineLabel.append(interval);
  const opt=el('input');opt.type='checkbox';const consent=el('label','Enable experimental training ');consent.append(opt);
  const useDepth=el('input'),depthWeight=el('input'),depthLabel=el('label','Use recorded metric depth '),depthWeightLabel=el('label','Depth loss weight '),depthNote=el('p');
  useDepth.type='checkbox';useDepth.setAttribute('aria-label','Use recorded metric depth');depthLabel.append(useDepth);
  depthWeight.type='number';depthWeight.min='0';depthWeight.max='10';depthWeight.step='0.01';depthWeight.value='0.1';depthWeight.setAttribute('aria-label','Depth loss weight');depthWeightLabel.append(depthWeight);
  const check=el('button','Check this Mac'),train=el('button','Experimental train'),cancel=el('button','Cancel');for(const b of [check,train,cancel]){b.type='button';b.className='btn'}train.className='btn primary';
  const status=el('p'),quality=el('p'),tail=el('pre'),artifacts=el('div');quality.className='apple-training-quality';tail.className='apple-training-log';status.setAttribute('role','status');status.setAttribute('aria-live','polite');
  const resumeTotal=el('input');resumeTotal.type='number';resumeTotal.min='1';resumeTotal.max='1000';resumeTotal.step='1';resumeTotal.setAttribute('aria-label','Resume to total iterations');
  const resumeLabel=el('label','Resume to total iterations ');resumeLabel.append(resumeTotal);
  const describe=el('button','Resume…'),confirm=el('button','Confirm resume');for(const b of [describe,confirm]){b.type='button';b.className='btn'}
  const resumeBox=el('div');resumeBox.className='apple-training-resume';resumeBox.append(resumeLabel,describe,confirm);
  let latest,shownJob;const update=s=>{latest=s;const running=busy(s.status),checking=s.status==='checking',caps=s.capabilities;
    if(s.job&&shownJob!==s.job.id){shownJob=s.job.id;const c=s.job.config||{};resumeTotal.value=String(Math.min(1000,s.job.iterations+(s.job.status==='experimental-complete'?1:0)));strategy.value=c.strategy||'fixed-count';loss.value=c.loss||'l1';maximum.value=String(c.maxGaussians??Math.min(1000000,caps?.maxGaussiansLimit??2000000));interval.value=String(c.refineEvery??100);count.value=String(s.job.iterations);useDepth.checked=c.depthWeight>0;depthWeight.value=String(c.depthWeight||0.1)}
    useDepth.disabled=running||checking||!s.depth?.available;depthWeight.disabled=running||checking||!useDepth.checked;depthWeightLabel.hidden=!useDepth.checked;
    depthNote.textContent=s.depth?.available?'Recorded sensor metres with verified source mapping. Experimental depth supervision; physical accuracy and CUDA depth parity remain unqualified.':s.depth?.reason||'Checking recorded depth…';
    for(const option of strategy.options)option.disabled=!caps?.strategies?.includes(option.value);for(const option of loss.options)option.disabled=!caps?.losses?.includes(option.value);
    maximum.max=String(caps?.maxGaussiansLimit??2000000);if(!s.job&&Number(maximum.value)>Number(maximum.max))maximum.value=maximum.max;maxLabel.hidden=refineLabel.hidden=strategy.value!=='gradient-refine';
    check.disabled=running||checking;train.disabled=running||checking||!s.available||!opt.checked||!caps?.strategies?.includes(strategy.value)||!caps?.losses?.includes(loss.value);cancel.disabled=!running||!s.job;count.disabled=opt.disabled=strategy.disabled=loss.disabled=maximum.disabled=interval.disabled=running||checking;
    section.dataset.status=s.status;status.textContent=s.message;tail.textContent=s.job?.tail||'';artifacts.replaceChildren();
    quality.hidden=!s.qualityText;quality.textContent=s.qualityText||'';
    const resumable=!!s.job&&!running&&!checking&&['cancelled','experimental-complete'].includes(s.job.status)&&s.job.artifacts?.checkpoint?.verified===true,a=s.resumeAdmission;
    resumeBox.hidden=!resumable;describe.disabled=resumeTotal.disabled=!resumable;confirm.disabled=!(resumable&&a?.eligible===true&&a.parentId===s.job.id&&String(a.totalIterations)===resumeTotal.value);
    for(const a of s.artifacts){const link=el('a',a.name==='report'?'Verified report':a.name==='checkpoint'?'Download checkpoint':'Verified trained PLY');link.href=a.url;link.download='';artifacts.append(link,document.createTextNode(' '));
      if(a.viewerUrl){const view=el('a','View Apple-trained splat');view.href=a.viewerUrl;view.target='_blank';view.rel='noopener';artifacts.append(view,document.createTextNode(' '))}}
  };
  const controller=createAppleTrainingController({runId,onChange:update});
  section.append(title,note,iterations,strategyLabel,lossLabel,maxLabel,refineLabel,depthLabel,depthWeightLabel,depthNote,consent,check,train,cancel,status,quality,artifacts,tail,resumeBox);parent.append(section);
  opt.onchange=strategy.onchange=loss.onchange=useDepth.onchange=()=>update(latest||controller.getState());check.onclick=()=>void controller.check();train.onclick=()=>{if(opt.checked)void controller.experimentalTrain(Number(count.value),{strategy:strategy.value,loss:loss.value,...(useDepth.checked?{depthWeight:Number(depthWeight.value)}:{}),...(strategy.value==='gradient-refine'?{maxGaussians:Number(maximum.value),refineEvery:Number(interval.value)}:{})})};cancel.onclick=()=>void controller.cancel();
  resumeTotal.oninput=()=>update(latest||controller.getState());describe.onclick=()=>void controller.describeResume(Number(resumeTotal.value));confirm.onclick=()=>void controller.resume(Number(resumeTotal.value));
  const observer=new MutationObserver(()=>{if(!section.isConnected){controller.dispose();observer.disconnect()}});observer.observe(document.body,{childList:true,subtree:true});
  update(controller.getState());void controller.check();
  return {...controller,dispose(){controller.dispose();observer.disconnect();section.remove()}};
}
