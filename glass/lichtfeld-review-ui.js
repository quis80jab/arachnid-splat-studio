import {mountLocalLichtfeld} from './local-lichtfeld-ui.js';
const el=(tag,text,className)=>{const n=document.createElement(tag);if(text)n.textContent=text;if(className)n.className=className;return n};
const artifact=(id,file)=>`/api/lichtfeld/runs/${id}/artifact?path=${encodeURIComponent(file)}`;
export function orderTrainingRuns(runs){return [...runs].sort((a,b)=>{
  const evaluated=r=>r.evaluations?.some(e=>e.iteration===r.requestedIterations)?1:0;
  return evaluated(b)-evaluated(a)||b.requestedIterations-a.requestedIterations||b.id.localeCompare(a.id);
})}

export async function mountLichtfeldReview(parent,capture){
  const section=el('section',null,'lichtfeld-results');parent.append(section);
  try{
    const response=await fetch('/api/lichtfeld?id='+encodeURIComponent(capture.id)),data=await response.json();if(!response.ok)throw Error(data.error);if(!section.isConnected)return;
    if(!data.runs.length){section.append(el('p','No verified CUDA training result for these capture bytes yet.','muted'));return}
    section.append(el('h3','LichtFeld results'));
    const choose=el('select');choose.setAttribute('aria-label','LichtFeld result');
    data.runs=orderTrainingRuns(data.runs);
    for(const run of data.runs)choose.append(new Option(`${run.depthLossEnabled?'Depth + RGB':'RGB training'} · ${run.requestedIterations.toLocaleString()} steps · ${run.id}`,run.id));section.append(choose);
    const summary=el('p'),quality=el('p',null,'reconstruction-warning'),actions=el('div',null,'depth-links'),viewer=el('div',null,'lichtfeld-canvas'),note=el('p',null,'muted'),evaluation=el('img');
    evaluation.className='lichtfeld-evaluation';evaluation.alt='Held-out camera: source on the left, LichtFeld render on the right';section.append(summary,quality,actions,viewer,note,evaluation);
    const local=el('div');section.insertBefore(local,viewer);
    let dispose=null,disposeLocal=null;
    function show(){
      const run=data.runs.find(r=>r.id===choose.value);dispose?.();disposeLocal?.();dispose=null;viewer.replaceChildren();evaluation.removeAttribute('src');actions.replaceChildren();
      disposeLocal=mountLocalLichtfeld(local,run.id);
      const metric=run.evaluations?.find(e=>e.iteration===run.requestedIterations);
      summary.textContent=`${run.finalGaussians.toLocaleString()} Gaussians · ${run.host} · ${run.trainingSeconds.toFixed(1)} s${metric?` · final PSNR ${metric.psnr.toFixed(2)} / SSIM ${metric.ssim.toFixed(3)}`:''}`;
      if(run.initialization?.rgbWarmupIterations)summary.textContent+=` · after ${run.initialization.rgbWarmupIterations.toLocaleString()} RGB warm-up steps; optimizer restarted`;
      if(run.initializationLabel)summary.textContent+=' · '+run.initializationLabel;
      quality.hidden=!run.qualityStatus;
      quality.textContent=run.qualityStatus?`Quality review: ${run.qualityStatus}. ${run.visualReview?.findings?.[0]||run.visualReview?.recommendation||'Read the run report before using this reconstruction.'}`:'';
      const download=el('a','Download trained PLY');download.href=run.artifactUrl;download.download='scene.ply';
      const report=el('a','Run report ↗');report.href=artifact(run.id,'report.json');report.target='_blank';
      const open=el('button','View trained geometry','btn');actions.append(open,download,report);
      const comparison=run.artifacts.find(a=>/eval_step_\d+\/0\.png$/.test(a.path));if(comparison)evaluation.src=artifact(run.id,'artifacts/'+comparison.path);
      const scale=run.scaleStatus==='metric'?'Metric units from recorded calibration and poses; external accuracy is unverified.':'Scale remains relative.';
      note.textContent='Held-out comparison: source left, rendered view right. '+scale;
      if(!metric)note.textContent='Diagnostic run: no final held-out evaluation was recorded. '+scale;
      if(run.depthLossEnabled)note.textContent+=' Depth mode: '+(run.depthModeLabel||run.depthLossMode||'see run report')+'.';
      const viewerURL='/splat-viewer/viewer_template.html?content='+encodeURIComponent('/api/lichtfeld/runs/'+run.id+'/scene.ply')+'&settings='+encodeURIComponent('/api/lichtfeld/runs/'+run.id+'/viewer-settings')+'&noanim';
      const standalone=el('a','Open full splat viewer ↗');standalone.href=viewerURL;standalone.target='_blank';actions.append(standalone);
      open.textContent='View Gaussian splat';
      open.onclick=()=>{open.disabled=true;const frame=el('iframe');frame.title='LichtFeld Gaussian splat viewer';frame.src=viewerURL;frame.allow='fullscreen';frame.setAttribute('allowfullscreen','');frame.style.cssText='width:100%;height:420px;border:0;display:block';viewer.replaceChildren(frame);note.textContent='LichtFeld’s bundled SuperSplat viewer · actual Gaussian rendering · drag to orbit, scroll to zoom. '+scale;dispose=()=>frame.remove()};
    }
    choose.onchange=show;show();
    const observer=new MutationObserver(()=>{if(!section.isConnected){dispose?.();disposeLocal?.();observer.disconnect()}});observer.observe(document.body,{childList:true,subtree:true});
  }catch(error){section.append(el('p',error.message,'reconstruction-warning'))}
}
