// Recording-node controls for the ATH1 thermal sidecar (THERMAL-SIDECAR.md).
// Attaching is an explicit action: opening a cached bag never downloads from S3.
export function thermalSidecarNote(thermal){
  if(!thermal)return '';
  if(thermal.state!=='attached')return thermal.candidate?`thermal.bin · not attached · available from ${thermal.candidate.provider.toUpperCase()}`:'thermal.bin · not attached';
  const a=thermal.alignment||{},clock=a.mode==='epoch-via-header-stamps'?`epoch via ${a.headerStamps?.topic?.split('/').filter(Boolean).slice(-4,-2).join('/')||'image'} header stamps · starts ${a.thermalStartVsFirstFrameSec>=0?'+':''}${Number(a.thermalStartVsFirstFrameSec).toFixed(2)} s from first frame · ${Number(a.overlapSec).toFixed(1)} s overlap`:a.mode==='epoch'?(a.overlaps?`epoch clock · starts ${a.offsetStartSec>=0?'+':''}${Number(a.offsetStartSec).toFixed(2)} s from bag start · ${Number(a.overlapSec).toFixed(1)} s overlap`:'epoch clock · no overlap with bag'):a.mode==='disjoint-clocks'?'bag clock is not epoch · thermal keeps its own stamps':'epoch clock';
  return `thermal.bin · ${thermal.frames} frames · ${thermal.width}×${thermal.height} JPEG · ${clock} · not radiometric${thermal.truncatedTail?' · truncated tail record dropped':''}`;
}
export async function mountThermalAttach(record,{actionButton,reopen,fetchImpl=globalThis.fetch,toast=message=>globalThis.window?.toast?.(message)}){
  const item=record.item;if(item?.kind!=='bag'||!record.node?.isConnected)return null;
  const response=await fetchImpl(`/api/bag/thermal?id=${encodeURIComponent(item.id)}`);const thermal=await response.json();if(!response.ok)throw Error(thermal.error||'Thermal status unavailable');
  const note=document.createElement('small');note.className='node-note';note.dataset.thermalNote='';note.textContent=thermalSidecarNote(thermal);record.node.querySelector('.body').append(note);
  if(thermal.state==='attached'||!thermal.candidate)return thermal;
  const button=actionButton(record,'Attach thermal.bin',async()=>{button.disabled=true;note.textContent='Fetching thermal.bin…';
    try{const r=await fetchImpl('/api/bag/thermal/attach',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:item.id})});const result=await r.json();if(!r.ok)throw Error(result.error||'Attach failed');
      note.textContent=thermalSidecarNote(result.thermal);toast(`${result.thermal.frames} thermal frames attached · reopening ${item.name}`);await reopen()}
    catch(error){button.disabled=false;note.textContent=`thermal.bin · ${error.message}`;toast(error.message)}});
  button.dataset.thermalAttach='';
  return thermal;
}
