export const RAIL_DEFAULTS=Object.freeze({width:360,split:.52,hidden:false});
// Tokens belong to one operation. An older async completion cannot revive a
// cancelled operation or update controls now owned by its replacement.
export function revisionGate(){
  let revision=0;
  return {begin(){const own=++revision;return ()=>own===revision},cancel(){revision++}};
}
export function samePreviewSelection(a,b){
  return !!a&&!!b&&a.captureId===b.captureId&&a.topic===b.topic&&a.source===b.source;
}
// Bound expensive frame decoding to one active + the newest requested frame.
export function latestFrameQueue(run){
  let active=false,pending=null;
  async function drain(){
    if(active)return;active=true;
    try{while(pending){const item=pending;pending=null;try{await run(item.value);item.resolve(true)}catch(e){item.reject(e)}}}
    finally{active=false}
  }
  return value=>new Promise((resolve,reject)=>{pending?.resolve(false);pending={value,resolve,reject};void drain()});
}
export const ACCUM_BUDGETS=Object.freeze([100_000,200_000,400_000,800_000]);
export const ACCUM_VOXELS=Object.freeze([.01,.02,.05]);
export function accumulationOptions(value={}){
  return {budget:ACCUM_BUDGETS.includes(Number(value.budget))?Number(value.budget):400_000,voxel:ACCUM_VOXELS.includes(Number(value.voxel))?Number(value.voxel):.02};
}
// Honest one-line progress text: frames stepped, frames placed by their own
// recorded pose, frames skipped for lack of one, and every refused point.
export function accumulationSummary(state,pairing){
  if(!state)return pairing?.mode==='unavailable'?`Accumulation unavailable · ${pairing.reason}`:'Not accumulating';
  const n=v=>Number(v||0).toLocaleString('en-US');
  const parts=[`${n(state.frames)}/${n(state.total)} frames`,`${n(state.points)} pts`];
  if(state.skipped)parts.push(`${n(state.skipped)} skipped · no pose`);
  if(state.dropped)parts.push(`${n(state.dropped)} dropped · budget ${n(state.budget)}`);
  if(state.duplicates)parts.push(`${n(state.duplicates)} voxel dups`);
  const head=state.error?`Accumulation failed · ${state.error}`:state.running?(state.paused?'Paused':'Accumulating'):state.cancelled?'Stopped':state.done?(state.posed?'Accumulated':'No frame had a usable pose'):state.frames?'Accumulated':'Ready to accumulate';
  return `${head} · ${parts.join(' · ')}`;
}
export function railLayout(value={},viewportWidth=1440) {
  const max=Math.max(260,Math.min(720,viewportWidth-420));
  return {width:Math.max(260,Math.min(max,Number(value.width)||360)),split:Math.max(.25,Math.min(.75,Number(value.split)||.52)),hidden:value.hidden===true};
}
export function splatViewerURL(content,runId) {
  if(typeof content!=='string'||!content.startsWith('/api/lichtfeld/'))throw Error('Splat preview must reference a Studio artifact');
  return '/splat-viewer/viewer_template.html?'+new URLSearchParams({content,settings:`/api/lichtfeld/runs/${encodeURIComponent(runId)}/viewer-settings`,noanim:''});
}
export function splatChoices(runs,appleJobs=[]) {
  const out=[];
  for(const r of runs||[]) {
    if(!r?.id||!Array.isArray(r.artifacts))continue;
    for(const j of appleJobs.filter(j=>j.runId===r.id)) {
      const a=j.artifacts?.trainedPLY;
      if(j.status!=='experimental-complete'||j.artifactVerified!==true||a?.verified!==true||!(a.bytes>0)||!/^[a-f0-9]{64}$/.test(a.sha256||''))continue;
      const content=`/api/lichtfeld/apple/jobs/${encodeURIComponent(j.id)}?artifact=trainedPLY`;
      if(a.url!==content)continue;
      out.push({id:j.id,label:`Apple GPU · ${j.iterations} iterations · ${j.finishedAt?.slice(0,10)||'preview'}`,url:splatViewerURL(content,r.id),time:j.finishedAt||'',experimental:true});
    }
    if(r.status==='success'&&r.artifacts.some(a=>/\.ply$/i.test(a.path)))out.push({id:r.id,label:`CUDA · ${r.id}`,url:splatViewerURL(`/api/lichtfeld/runs/${encodeURIComponent(r.id)}/scene.ply`,r.id),time:r.finishedAt||r.id,experimental:false});
  }
  return out.sort((a,b)=>String(b.time).localeCompare(String(a.time)));
}

/**
 * Expand (⤢ overlay) / fold (−) state of the viewer panes, one reducer for every path that can
 * change it (button, fold, Esc, the Studio re-parenting the pane, the pane becoming invisible).
 * panes: {[id]: {expanded, folded}}. Rules: at most one pane is expanded; expanding unfolds it (an
 * expanded pane with a folded body is an empty overlay); folding un-expands; a pane that is not
 * rendered (hidden rail, moved between hosts) can't be expanded; Esc / 'reset' un-expand all.
 * action: {type:'expand'|'fold'|'escape'|'reset'|'hidden', id?, visible?}
 */
export function paneViewState(panes = {}, action = {}) {
  const next = Object.fromEntries(Object.entries(panes).map(([k, v]) => [k, {expanded: !!v?.expanded, folded: !!v?.folded}]));
  const unexpandAll = () => { for (const v of Object.values(next)) v.expanded = false; };
  const p = action.id != null ? (next[action.id] ||= {expanded: false, folded: false}) : null;
  switch (action.type) {
    case 'expand':
      if (p.expanded || action.visible === false) { p.expanded = false; break; }
      unexpandAll(); p.expanded = true; p.folded = false; break;
    case 'fold':
      p.folded = !p.folded; if (p.folded) p.expanded = false; break;
    case 'hidden':
      if (p) p.expanded = false; break;
    case 'escape': case 'reset':
      unexpandAll(); break;
  }
  return next;
}
