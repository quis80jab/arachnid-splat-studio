// Recording workspace "Annotations" section (lazy: imported and mounted on first open). It drives the
// Annotation nodes (annotation-node-ui.js) of the selected recording through
// window.studioWorkspaceApi.annotations: overlay preview with per-class counts for the current frame, a
// per-frame counts timeline + table to scrub to detections, threshold / class filter / min area, output
// mode, and export for training.
import {ANNOTATION_MODES,countsLabel,nextDetection,timelineBars} from './annotation-state.js';

const el=(tag,cls,text)=>{const n=document.createElement(tag);if(cls)n.className=cls;if(text!=null)n.textContent=text;return n};
const btn=(text,title,cls='btn')=>{const b=el('button',cls,text);b.type='button';b.title=title||text;return b};
const labelled=(text,control)=>{const l=el('label','rw-field');l.append(el('span','',text),control);return l};
const row=(...kids)=>{const r=el('div','rw-row');r.append(...kids);return r};
function setStatus(node,text,tone=''){node.textContent=text||'';node.dataset.tone=tone}

export function mountAnnotationSection(section,{recordNow,current}){
  const api=()=>window.studioWorkspaceApi?.annotations||null;
  let selectedId=null,lastRendered='';
  const nodeSel=el('select');nodeSel.setAttribute('aria-label','Annotation node');
  const modelSel=el('select');modelSel.setAttribute('aria-label','NN node to annotate');
  const addBtn=btn('＋ Annotation node','Add an Annotation node fed by the chosen NN node (JSON output)');
  const pick=el('div','rw-group');pick.append(el('h4','','Annotation node'),row(labelled('Node',nodeSel)),row(labelled('From NN node',modelSel),addBtn));
  const mode=el('select');mode.setAttribute('aria-label','Annotation output mode');for(const [v,t] of ANNOTATION_MODES)mode.append(new Option(t,v));
  const conf=el('input');Object.assign(conf,{type:'range',min:'0',max:'1',step:'0.01'});conf.setAttribute('aria-label','Confidence threshold');
  const confOut=el('output','annot-conf-value');
  const area=el('input');Object.assign(area,{type:'number',min:'0',step:'1'});area.className='rw-num';area.setAttribute('aria-label','Minimum instance area (px)');
  const binary=el('input');binary.type='checkbox';binary.setAttribute('aria-label','Also write binary per-class masks');
  const classes=el('div','annot-chips annot-chips-wide');classes.setAttribute('aria-label','Class filter');
  const controls=el('div','rw-group');controls.append(el('h4','','Threshold · classes · output'),row(labelled('Confidence ≥',conf),confOut,labelled('Min area px',area)),classes,row(labelled('Output',mode),labelled('Binary masks',binary)));
  const img=el('img','annot-preview');img.alt='Annotated frame';img.hidden=true;
  const counts=el('p','annot-frame-counts');counts.setAttribute('role','status');counts.setAttribute('aria-live','polite');
  const timeline=el('canvas','annot-timeline');timeline.height=46;timeline.setAttribute('aria-label','Per-frame counts timeline · click to scrub');timeline.tabIndex=0;
  const slider=el('input');Object.assign(slider,{type:'range',min:'0',max:'0',step:'1',value:'0'});slider.className='annot-slider';slider.setAttribute('aria-label','Annotated frame');
  const prevDet=btn('◀ detection','Previous frame with a counted instance','small-btn'),nextDet=btn('detection ▶','Next frame with a counted instance','small-btn');
  const follow=el('input');follow.type='checkbox';follow.checked=true;follow.setAttribute('aria-label','Follow the review playhead');
  const review=btn('Show in review dock','Show the colored overlay in the PRE / POST review dock (seeks the playhead)','small-btn');
  const frameLabel=el('small','annot-frame-label');
  const viewer=el('div','rw-group annot-viewer');viewer.append(el('h4','','Overlay · counts per frame'),img,counts,timeline,row(slider),row(prevDet,nextDet,labelled('Follow playhead',follow),review),frameLabel);
  const tableBox=el('details','annot-table-box');const tableSum=el('summary','','Per-frame counts table');const onlyDet=el('input');onlyDet.type='checkbox';onlyDet.checked=true;onlyDet.setAttribute('aria-label','Only frames with detections');
  const table=el('table','annot-table');tableBox.append(tableSum,row(labelled('Only frames with detections',onlyDet)),table);
  const exportBtn=btn('Export dataset','Write images/, masks/, labels/, annotations.json, classes.json, counts.csv (per output mode) and register the annotation MCAP','btn primary');
  const cancelBtn=btn('Cancel','Cancel the running export');cancelBtn.hidden=true;
  const exportStatus=el('p','rw-status');exportStatus.setAttribute('role','status');const links=el('div','annot-links');
  const exporter=el('div','rw-group');exporter.append(el('h4','','Export for training'),row(exportBtn,cancelBtn),exportStatus,links);
  const status=el('p','rw-status');status.setAttribute('role','status');
  section.body.replaceChildren(pick,status,controls,viewer,tableBox,exporter);

  const node=()=>selectedId?api()?.get(selectedId):null;
  function refreshPickers(){
    const r=recordNow(),a=api(),ws=window.studioWorkspaceApi;
    if(!r||!a){nodeSel.replaceChildren(new Option('Select a recording first',''));nodeSel.disabled=true;modelSel.replaceChildren();addBtn.disabled=true;selectedId=null;return}
    const list=a.list(r.item.id);nodeSel.replaceChildren(...list.map((n,i)=>new Option(`Annotations ${i+1}${n.summary?` · ${n.summary.source.model?.name||''}`:''}`,n.id)));
    if(!list.length)nodeSel.append(new Option('No annotation node yet',''));nodeSel.disabled=!list.length;
    if(!list.some(n=>n.id===selectedId))selectedId=list[0]?.id||null;nodeSel.value=selectedId||'';
    const models=(ws.modelNodes(r.item.id)||[]).filter(m=>m.output!=='depth');
    modelSel.replaceChildren(...models.map(m=>new Option(`${m.name} · ${m.output}${m.done?'':' (not run)'}`,m.id)));if(!models.length)modelSel.append(new Option('No NN node · add one from an image topic (NN＋)',''));
    modelSel.value=models.find(m=>m.output==='json'&&m.done)?.id||models[0]?.id||'';addBtn.disabled=!models.length;
  }
  function drawTimeline(n){
    const ctx=timeline.getContext('2d'),w=timeline.width=Math.max(120,timeline.clientWidth||300),h=timeline.height;ctx.clearRect(0,0,w,h);
    const s=n?.summary;if(!s)return;const frames=s.frames,bars=timelineBars(frames,s.selected),bw=w/frames.length,color=new Map(s.source.classes.map(c=>[c.id,c.color]));
    ctx.fillStyle='#11151a';ctx.fillRect(0,0,w,h);
    bars.forEach((stack,i)=>{for(const b of stack){ctx.fillStyle=color.get(b.modelClassId)||'#00ff88';ctx.fillRect(i*bw,h-2-b.to*(h-6),Math.max(1,bw-.5),(b.to-b.from)*(h-6))}});
    ctx.fillStyle='#ffffff';ctx.fillRect(Math.min(w-2,n.frameIndex*bw+bw/2-1),0,2,h);
  }
  function renderTable(n){
    const s=n?.summary;table.replaceChildren();if(!s||!tableBox.open)return;
    const head=el('tr');for(const t of ['#','ordinal','t (s)',...s.selected.map(c=>c.name),'total'])head.append(el('th','',t));table.append(head);
    const t0=BigInt(s.frames[0].timestampNs);
    for(const f of s.frames){if(onlyDet.checked&&!f.total)continue;const tr=el('tr');tr.dataset.index=f.index;if(f.index===n.frameIndex)tr.className='current';
      for(const v of [f.index+1,f.sourceOrdinal,(Number(BigInt(f.timestampNs)-t0)/1e9).toFixed(2),...s.selected.map(c=>f.counts[c.modelClassId]??0),f.total])tr.append(el('td','',String(v)));
      tr.onclick=()=>api().setFrame(n.id,f.index);table.append(tr)}
  }
  function render(){
    const n=node(),s=n?.summary;
    for(const c of [mode,conf,area,binary,slider,prevDet,nextDet,review,exportBtn,follow])c.disabled=!n;
    if(!n){setStatus(status,recordNow()?'Add an Annotation node: pick a NN node with JSON output (or press “＋ Annotations” on its graph card).':'Select a recording first.');img.hidden=true;counts.textContent='';classes.replaceChildren();drawTimeline(null);table.replaceChildren();links.replaceChildren();setStatus(exportStatus,'');return}
    setStatus(status,n.problem||n.error||(n.loading?'Counting annotations…':s?`${s.source.model?.name||'model'} · ${s.source.topic} · ${s.source.kind==='semantic'?'semantic components':'instances'} · threshold ≥ ${s.effectiveConfidence.toFixed(2)}${s.effectiveConfidence>n.config.confidence?' (model run floor '+s.source.runConfidence+')':''}`:''),n.problem?'warn':n.error?'error':n.loading?'processing':'');
    mode.value=n.config.mode;if(document.activeElement!==conf)conf.value=n.config.confidence;confOut.textContent=Number(n.config.confidence).toFixed(2);if(document.activeElement!==area)area.value=n.config.minArea;binary.checked=n.config.binaryMasks;binary.disabled=!['masked','all'].includes(n.config.mode);
    classes.replaceChildren();
    for(const c of s?.source?.classes||[]){const l=el('label','annot-chip');l.style.setProperty('--chip',c.color);const box=el('input');box.type='checkbox';box.checked=!n.config.classes||n.config.classes.includes(c.id);box.setAttribute('aria-label',`Count class ${c.name}`);
      box.onchange=()=>{const all=s.source.classes.map(x=>x.id),set=new Set(n.config.classes||all);box.checked?set.add(c.id):set.delete(c.id);const list=[...set].sort((a,b)=>a-b);api().update(n.id,{classes:list.length===all.length?null:list})};
      const total=s.totals?.[c.id];l.append(box,document.createTextNode(`${c.name}${total!=null?` · ${total}`:''}`));classes.append(l)}
    follow.checked=n.follow;
    if(s){slider.max=String(s.frames.length-1);slider.value=String(n.frameIndex);const f=s.frames[n.frameIndex];
      const url=n.frameUrl(n.frameIndex);if(url!==lastRendered){lastRendered=url;img.src=url}img.hidden=false;
      counts.replaceChildren();for(const c of s.selected){const chip=el('span','annot-count');chip.style.setProperty('--chip',c.color);chip.append(el('i'),document.createTextNode(`${c.name} ${f.counts[c.modelClassId]??0}`));counts.append(chip)}
      counts.append(el('b','',`total ${f.total}`));counts.setAttribute('aria-label',`Frame ${f.sourceOrdinal+1}: ${countsLabel(f.counts,s.selected)}`);
      frameLabel.textContent=`Frame ${n.frameIndex+1}/${s.frames.length} · source ordinal ${f.sourceOrdinal} · run total ${s.total} in ${s.framesWithDetections} frames`;
      prevDet.disabled=nextDetection(s.frames,n.frameIndex,-1)<0;nextDet.disabled=nextDetection(s.frames,n.frameIndex,1)<0;
    }else{img.hidden=true;counts.textContent='';frameLabel.textContent=''}
    for(const c of [prevDet,nextDet,review,exportBtn,slider])if(!s)c.disabled=true;
    drawTimeline(n);renderTable(n);
    const job=n.exportJob,busy=job&&['processing','cancelling'].includes(job.state);exportBtn.disabled=!s||!!busy||!!n.problem;cancelBtn.hidden=!busy;links.replaceChildren();
    if(busy)setStatus(exportStatus,`${job.stage||'Exporting'}${job.total?` · ${job.completed||0}/${job.total}`:''}`,'processing');
    else if(job?.state==='done'){const r=job.result;setStatus(exportStatus,`Verified · ${r.frameCount} frames · ${r.instances} instances in ${r.framesWithDetections} frames · ${r.outputs.join(' + ')} · ${(r.bytes/1048576).toFixed(1)} MB`,'ready');
      const add=(href,text)=>{const a=el('a','small-btn',text);a.href=href;a.download='';links.append(a)};
      add(job.artifacts.dataset,'dataset.tar');if(job.artifacts.coco)add(job.artifacts.coco,'annotations.json');add(job.artifacts.counts,'counts.csv');add(job.artifacts.classes,'classes.json');if(job.artifacts.mcap)add(job.artifacts.mcap,'annotations.mcap');
      // The web build registers no catalog MCAP (job.output is null): download links only.
      if(job.output){const open=btn('Open annotations MCAP','Import the registered annotation MCAP into the graph','small-btn');open.onclick=()=>window.studioWorkspaceApi.annotations.openOutput(job.output);links.append(open)}
      const dir=el('code','annot-path',job.datasetDir);dir.title='Dataset folder for a local trainer';links.append(dir)}
    else if(job?.state==='failed'||job?.state==='cancelled')setStatus(exportStatus,`Export ${job.state} · ${job.error||''}`,'error');
    else setStatus(exportStatus,`Writes ${{colored:'images/ + colored/',masked:'images/ + masks/'+(n.config.binaryMasks?' + masks/binary/':''),json:'images/ + labels/ + annotations.json + data.yaml',all:'images/ + colored/ + masks/ + labels/ + annotations.json + data.yaml'}[n.config.mode]} + classes.json + counts.csv + manifest.json`);
  }
  nodeSel.onchange=()=>{selectedId=nodeSel.value||null;lastRendered='';render()};
  addBtn.onclick=()=>{const r=recordNow();if(!r||!modelSel.value)return;const n=api().add(r,modelSel.value);if(n){selectedId=n.id;refreshPickers();render()}};
  mode.onchange=()=>api().update(selectedId,{mode:mode.value});
  let confTimer;conf.oninput=()=>{confOut.textContent=Number(conf.value).toFixed(2);clearTimeout(confTimer);confTimer=setTimeout(()=>api().update(selectedId,{confidence:Number(conf.value)}),150)};
  area.onchange=()=>api().update(selectedId,{minArea:Math.max(0,Math.round(Number(area.value)||0))});
  binary.onchange=()=>api().update(selectedId,{binaryMasks:binary.checked});
  slider.oninput=()=>api().setFrame(selectedId,Number(slider.value));
  prevDet.onclick=()=>{const n=node(),i=nextDetection(n.summary.frames,n.frameIndex,-1);if(i>=0)api().setFrame(n.id,i)};
  nextDet.onclick=()=>{const n=node(),i=nextDetection(n.summary.frames,n.frameIndex,1);if(i>=0)api().setFrame(n.id,i)};
  follow.onchange=()=>api().setFollow(selectedId,follow.checked);review.onclick=()=>api().showOverlay(selectedId);
  const seekTimeline=e=>{const n=node();if(!n?.summary)return;const r=timeline.getBoundingClientRect();api().setFrame(n.id,Math.floor((e.clientX-r.left)/r.width*n.summary.frames.length))};
  timeline.onclick=seekTimeline;timeline.onpointermove=e=>{if(e.buttons===1)seekTimeline(e)};
  timeline.onkeydown=e=>{const n=node();if(!n?.summary)return;if(e.key==='ArrowRight')api().setFrame(n.id,n.frameIndex+1);else if(e.key==='ArrowLeft')api().setFrame(n.id,n.frameIndex-1);else return;e.preventDefault()};
  onlyDet.onchange=()=>renderTable(node());tableBox.ontoggle=()=>renderTable(node());
  exportBtn.onclick=()=>api().exportDataset(selectedId);cancelBtn.onclick=()=>api().cancelExport(selectedId);
  document.addEventListener('annotation-node-change',e=>{if(!section.open)return;if(e.detail!==selectedId){refreshPickers()}render()});
  document.addEventListener('workspace-change',()=>{if(section.open){refreshPickers();render()}});
  return {refresh(){refreshPickers();render()},select(id){selectedId=id;lastRendered='';refreshPickers();render()}};
}
