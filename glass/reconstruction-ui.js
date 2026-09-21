import {mountDepthReview} from './depth-review-ui.js';
import {mountLichtfeldReview} from './lichtfeld-review-ui.js';
import {mountReconstructionRun} from './reconstruction-run-ui.js';
import {mountReconstructionPrepare} from './reconstruction-prepare-ui.js';
// A compact, explicit preparation boundary; preparation never lights a TRAINED dot.
const dialog=document.createElement('dialog');dialog.id='reconstruction-dialog';
dialog.innerHTML='<div class="transport-row"><h2>Reconstruct with LichtFeld</h2><button class="btn" data-close>Close</button></div><p class="muted">V2.1 · Color + poses → RGB splat · depth and thermal have separate review gates</p><div data-content></div><p data-result role="status"></p>';
let generation=0,runControls=null,prepareControls=null,auditAbort=null;
const stopRunReview=()=>{runControls?.dispose();runControls=null;prepareControls?.dispose();prepareControls=null;auditAbort?.abort();auditAbort=null};
document.body.append(dialog);dialog.querySelector('[data-close]').onclick=()=>{generation++;stopRunReview();dialog.close()};
dialog.addEventListener('cancel',()=>{generation++;stopRunReview()});
dialog.addEventListener('close',()=>{if(dialog.open)return;generation++;stopRunReview();dialog.querySelector('[data-content]').replaceChildren();dialog.querySelector('[data-result]').replaceChildren()});
const el=(tag,text,className)=>{const node=document.createElement(tag);node.textContent=text;if(className)node.className=className;return node};

export async function showReconstruction(capture,{focusPrepare=false,focusResults=false}={}){
  capture={...capture};
  stopRunReview();
  const gen=++generation,content=dialog.querySelector('[data-content]'),result=dialog.querySelector('[data-result]');
  content.replaceChildren(el('h3',capture.name));result.textContent='';if(!dialog.open)dialog.showModal();
  dialog.querySelector('h2').textContent=focusResults?'View trained splats':'Reconstruct with LichtFeld';
  dialog.scrollTop=0;
  const results=el('div'),auditContent=el('div');let resultGeneration=0,auditRevision=0;
  const current=()=>gen===generation&&dialog.open;
  async function refreshLichtfeld(runId){
    if(!current())return;
    const revision=++resultGeneration,slot=el('div');slot.hidden=true;results.append(slot);
    await mountLichtfeldReview(slot,capture);
    if(!current()||revision!==resultGeneration){slot.remove();return}
    const choose=slot.querySelector('select[aria-label="LichtFeld result"]');
    if(runId&&!Array.from(choose?.options||[]).some(option=>option.value===runId)){
      if(choose&&!Array.from(results.children).some(child=>!child.hidden)){
        slot.hidden=false;results.replaceChildren(slot);
      }else slot.remove();
      throw Error('The verified run is not in LichtFeld results yet. Check GPU / retry to refresh.');
    }
    const selectedId=runId||results.querySelector('select[aria-label="LichtFeld result"]')?.value;
    if(choose&&Array.from(choose.options).some(option=>option.value===selectedId)){
      choose.value=selectedId;choose.dispatchEvent(new Event('change'));
    }
    slot.hidden=false;results.replaceChildren(slot);
  }
  // Reviewing a finished artifact never needs a remote-worker probe or a new
  // dataset audit. Keep the viewer directly reachable from its recording node.
  if(focusResults){content.append(results);await refreshLichtfeld();return}
  // Mount real worker/run/preparation controls before making any audit request.
  const controls=mountReconstructionRun(content,capture,{onCompleted:refreshLichtfeld});runControls=controls;
  const preparation=mountReconstructionPrepare(content,capture,{onRetryAudit:loadAudit,onCompleted:async datasetId=>{
    if(!current())return;
    await controls.refreshDatasets({preferNew:true,preferredId:datasetId});
    if(!current())return;
    const state=controls.getState();
    if(state.datasetError)throw Error(state.datasetError);
    if(!state.datasets.some(dataset=>dataset.id===datasetId))throw Error('The prepared dataset is not in the dataset list yet. Refresh preparation to retry.');
  }});prepareControls=preparation;
  content.append(results,auditContent);void refreshLichtfeld();
  if(focusPrepare)preparation.focus();
  async function loadAudit(){
    if(!current())return;
    const revision=++auditRevision; auditAbort?.abort();const abort=new AbortController();auditAbort=abort;
    preparation.setAudit(null,{loading:true});
    auditContent.replaceChildren(el('p','Reading recorded calibration, depth and camera motion…','muted'));
    try{
      const response=await fetch('/api/reconstruction?id='+encodeURIComponent(capture.id),{signal:abort.signal}),audit=await response.json();
      if(!current()||revision!==auditRevision)return;
      if(!response.ok)throw Error(audit.error||`Recording audit failed (HTTP ${response.status}).`);
      if(!Array.isArray(audit.topics))throw Error('Recording audit did not return topics.');
      preparation.setAudit(audit);auditContent.replaceChildren();
      const details=el('details');details.append(el('summary','Recorded topics, depth and thermal review'));auditContent.append(details);
      for(const topic of audit.topics.filter(t=>t.role!=='other')){
        const row=el('article','', 'reconstruction-topic');
        row.append(el('b',String(topic.role||'topic').toUpperCase()),el('span',topic.topic),el('small',`${Number(topic.count||0).toLocaleString()} messages`));
        if(topic.motion)row.append(el('p',topic.motion.moving?`Translation varies across ${topic.motion.sampled} decoded poses; tracking quality and scale still need validation.`:`${topic.motion.sampled} decoded poses have no usable translation. Prepare dataset recovers poses with COLMAP.`,topic.motion.moving?'muted':'reconstruction-warning'));
        if(topic.depth)row.append(el('p',`First depth frame: ${(topic.depth.validFraction*100).toFixed(1)}% valid · ${topic.depth.minM?.toFixed(2)??'—'}–${topic.depth.maxM?.toFixed(2)??'—'} m · ${(topic.depth.saturatedFraction*100).toFixed(2)}% saturated. Whole-recording quality is not yet audited.`,'muted'));
        if(topic.issue)row.append(el('p',topic.issue,'reconstruction-warning'));details.append(row);
      }
      void mountDepthReview(details,capture,audit);
      details.append(el('h3','Before depth + thermal production'));
      if(audit.depth?.reason)details.append(el('p',audit.depth.reason,'reconstruction-warning'));
      if(audit.thermal?.reason)details.append(el('p',audit.thermal.reason,'reconstruction-warning'));
      details.append(el('p','Run LichtFeld uses an advertised CUDA worker and its verified binary profile. Completed means the artifact was verified, not that reconstruction quality passed. Metric mesh export and THERMAL appearance require their own geometry and calibration gates.','muted'));
      const link=el('a','Read the worker integration design ↗');link.href='/WORKER-V2-INTEGRATION.md';link.target='_blank';details.append(link);
    }catch(error){
      if(!current()||revision!==auditRevision)return;
      preparation.setAudit(null,{error:error.message});
      auditContent.replaceChildren(el('p',`Recording audit unavailable: ${error.message}. GPU status, saved datasets and LichtFeld runs remain available above.`,'reconstruction-warning'));
    }
  }
  await loadAudit();
}
