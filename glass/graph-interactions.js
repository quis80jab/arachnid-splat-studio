// Canvas gestures and immutable semantic edge helpers. No inference or media I/O.
export const endpointKey = e => JSON.stringify([e.kind,e.captureId||'',e.topic||'',e.nodeId||'',e.port||'']);
export const edgeKey = e => `${endpointKey(e.from)}>${endpointKey(e.to)}`;
// Test candidate boundaries near the requested location. The rightmost/bottom
// candidates guarantee free space without moving any existing card.
export function freeNodePosition(boxes,{x,y,width,height},gutter=24){
 const valid=boxes.filter(b=>[b.x,b.y,b.width,b.height].every(Number.isFinite)&&b.width>0&&b.height>0);
 const preferred={x:Math.max(0,x),y:Math.max(0,y)},candidates=[preferred];
 for(const b of valid){const right=b.x+b.width+gutter,bottom=b.y+b.height+gutter;
  candidates.push({x:right,y:preferred.y},{x:preferred.x,y:bottom},{x:right,y:Math.max(0,b.y)},{x:Math.max(0,b.x),y:bottom});
 }
 candidates.sort((a,b)=>(a.x-preferred.x)**2+(a.y-preferred.y)**2-((b.x-preferred.x)**2+(b.y-preferred.y)**2));
 return candidates.find(p=>valid.every(b=>p.x+width+gutter<=b.x||p.x>=b.x+b.width+gutter||p.y+height+gutter<=b.y||p.y>=b.y+b.height+gutter));
}
export function selectionForClick(selected,id,{shiftKey=false,metaKey=false,ctrlKey=false}={}) {
 const next=new Set(selected);
 if(metaKey||ctrlKey){next.has(id)?next.delete(id):next.add(id);return next}
 if(shiftKey){next.add(id);return next}
 return next.has(id)?next:new Set([id]);
}
export function moveGroup(boxes,dx,dy){
 if(!boxes.length)return [];
 dx=Math.max(dx,-Math.min(...boxes.map(b=>b.x)));dy=Math.max(dy,-Math.min(...boxes.map(b=>b.y)));
 return boxes.map(b=>({...b,x:b.x+dx,y:b.y+dy}));
}
export function intersecting(boxes,a,b){const l=Math.min(a.x,b.x),r=Math.max(a.x,b.x),t=Math.min(a.y,b.y),d=Math.max(a.y,b.y);return boxes.filter(v=>v.x<=r&&v.x+v.width>=l&&v.y<=d&&v.y+v.height>=t)}
export function visibleCanvasPoint({scrollLeft=0,scrollTop=0,width,height,zoom=1,originX=0,originY=0},box={width:260,height:160}){
 return {x:Math.max(0,(scrollLeft+width/2)/zoom-originX-box.width/2),y:Math.max(0,(scrollTop+height/2)/zoom-originY-box.height/2)};
}
// Camera-only fit: node positions are never rewritten. Positive origin padding
// allows exact centering even when the desired scroll would otherwise be negative.
export function fitCanvasBounds(boxes,{width,height,padding=16,maxZoom=1}={}){
 const valid=boxes.filter(b=>[b.x,b.y,b.width,b.height].every(Number.isFinite)&&b.width>0&&b.height>0);
 if(!valid.length||!(width>0&&height>0))return null;
 const left=Math.min(...valid.map(b=>b.x)),top=Math.min(...valid.map(b=>b.y)),right=Math.max(...valid.map(b=>b.x+b.width)),bottom=Math.max(...valid.map(b=>b.y+b.height));
 const pad=Math.min(padding,width/4,height/4),zoom=Math.max(.001,Math.min(maxZoom,(width-2*pad)/(right-left),(height-2*pad)/(bottom-top)));
 const cx=(left+right)/2,cy=(top+bottom)/2;
 return {zoom,origin:{x:Math.max(0,width/(2*zoom)-cx),y:Math.max(0,height/(2*zoom)-cy)},scrollLeft:Math.max(0,cx*zoom-width/2),scrollTop:Math.max(0,cy*zoom-height/2),planeWidth:Math.max(2800,right+width/zoom),planeHeight:Math.max(1400,bottom+height/zoom)};
}
export function connectedTopics(edges){const sources=new Map();for(const e of edges)if(e.from.kind==='topic'&&e.to.kind==='weave'){const s=sources.get(e.from.captureId)||new Set();s.add(e.from.topic);sources.set(e.from.captureId,s)}return [...sources].map(([captureId,topics])=>({captureId,topics:[...topics]}))}
export function remapGraph(graph,mapping){const map=e=>e.captureId?{...e,captureId:mapping.get(e.captureId)||e.captureId}:{...e};return {...graph,edges:graph.edges.map(e=>({from:map(e.from),to:map(e.to)})),slam:graph.slam.map(n=>({...n,captureId:mapping.get(n.captureId)||n.captureId})),annotations:(graph.annotations||[]).map(n=>({...n,captureId:mapping.get(n.captureId)||n.captureId})),slamViewers:(graph.slamViewers||[]).map(n=>({...n,captureId:mapping.get(n.captureId)||n.captureId,poseFill:n.poseFill?{...n.poseFill,captureId:mapping.get(n.poseFill.captureId)||n.poseFill.captureId}:null}))}}
export function mountGraphInteractions({space,plane,getZoom=()=>1,onConnect=()=>{},onChange=()=>{},onSelect=()=>{},document:doc=space.ownerDocument}){
 let selected=new Set(),gesture=null,pending=null,suppressClick=false,z=20;
 const ports=new WeakMap(),listeners=[];
 const listen=(el,type,fn,opts)=>{el.addEventListener(type,fn,opts);listeners.push(()=>el.removeEventListener(type,fn,opts))};
 const cards=()=>[...plane.querySelectorAll('.card')].filter(n=>!n.hidden&&n.isConnected);
 const box=n=>({id:n,x:n.offsetLeft,y:n.offsetTop,width:n.offsetWidth,height:n.offsetHeight});
 const point=e=>{const r=plane.getBoundingClientRect(),zoom=getZoom();return {x:(e.clientX-r.left)/zoom,y:(e.clientY-r.top)/zoom}};
 const paint=()=>{selected=new Set([...selected].filter(n=>n.isConnected));for(const n of cards()){n.classList.toggle('selected',selected.has(n));const check=n.querySelector('.topic-check');if(check){check.textContent=selected.has(n)?'✓':'○';check.setAttribute('aria-pressed',String(selected.has(n)))}}onSelect([...selected])};
 const overlay=doc.createElement('div');overlay.className='graph-marquee';overlay.hidden=true;plane.append(overlay);
 const svg=doc.createElementNS('http://www.w3.org/2000/svg','svg');svg.classList.add('graph-drag-preview');const path=doc.createElementNS(svg.namespaceURI,'path');svg.append(path);plane.append(svg);svg.hidden=true;svg.style.display='none';
 const preview=(start,end)=>{svg.hidden=false;svg.style.display='block';svg.setAttribute('width',plane.scrollWidth);svg.setAttribute('height',plane.scrollHeight);const d=Math.max(40,Math.abs(end.x-start.x)*.5);path.setAttribute('d',`M${start.x},${start.y} C${start.x+d},${start.y} ${end.x-d},${end.y} ${end.x},${end.y}`)};
 const portPoint=el=>{const r=el.getBoundingClientRect();return point({clientX:r.left+r.width/2,clientY:r.top+r.height/2})};
 const clearPending=()=>{pending?.element.classList.remove('port-pending');pending=null;svg.hidden=true;svg.style.display='none'};
 function finishConnection(output,input){clearPending();Promise.resolve().then(()=>onConnect(output,input)).catch(e=>globalThis.window?.toast?.(e.message))}
 listen(space,'pointerdown',e=>{
  if(e.button!==0)return;suppressClick=false;
  const port=e.target.closest('[data-graph-port]'),info=port&&ports.get(port);
  if(info){if(port.disabled)return;e.preventDefault();e.stopPropagation();if(info.direction==='out'){clearPending();pending={...info,element:port};port.classList.add('port-pending');gesture={kind:'port',id:e.pointerId,start:point(e),element:port};space.setPointerCapture?.(e.pointerId)}return}
  const card=e.target.closest('.card');
  if(e.target.closest('button,input,select,textarea,a,[contenteditable="true"],[data-edge-remove],.graph-edge'))return;
  if(card){const modified=e.shiftKey||e.metaKey||e.ctrlKey;selected=selectionForClick(selected,card,e);card.style.zIndex=++z;paint();if(modified)suppressClick=true;
   if(!e.target.closest('.head')||!selected.has(card))return;
   gesture={kind:'move',id:e.pointerId,start:point(e),boxes:[...selected].map(box),moved:false};
  }else{clearPending();gesture={kind:'marquee',id:e.pointerId,start:point(e),initial:new Set(e.shiftKey||e.metaKey||e.ctrlKey?selected:[]),moved:false};selected=gesture.initial;paint()}
  e.preventDefault();
 },true);
 listen(space,'pointermove',e=>{
  if(!gesture){if(pending)preview(portPoint(pending.element),point(e));return}
  if(gesture.id!==e.pointerId)return;const p=point(e),dx=p.x-gesture.start.x,dy=p.y-gesture.start.y;
  if(Math.hypot(dx,dy)*getZoom()>4)gesture.moved=true;
  if(gesture.kind==='port'){preview(portPoint(gesture.element),p);return}
  if(!gesture.moved)return;space.setPointerCapture?.(e.pointerId);
  if(gesture.kind==='move'){for(const b of moveGroup(gesture.boxes,dx,dy))Object.assign(b.id.style,{left:b.x+'px',top:b.y+'px'});doc.dispatchEvent(new Event('graph-layout'))}
  else{overlay.hidden=false;Object.assign(overlay.style,{left:Math.min(p.x,gesture.start.x)+'px',top:Math.min(p.y,gesture.start.y)+'px',width:Math.abs(dx)+'px',height:Math.abs(dy)+'px'});selected=new Set([...gesture.initial,...intersecting(cards().map(box),gesture.start,p).map(b=>b.id)]);paint()}
 });
 function finish(e,cancel=false){if(!gesture||gesture.id!==e.pointerId)return;const g=gesture;gesture=null;if(space.hasPointerCapture?.(e.pointerId))space.releasePointerCapture(e.pointerId);overlay.hidden=true;
  if(cancel){if(g.kind==='move')for(const b of g.boxes)Object.assign(b.id.style,{left:b.x+'px',top:b.y+'px'});clearPending();doc.dispatchEvent(new Event('graph-layout'));return}
  if(g.kind==='port'){const target=doc.elementFromPoint(e.clientX,e.clientY)?.closest('[data-graph-port]'),input=target&&ports.get(target);if(input?.direction==='in'&&!target.disabled){finishConnection(pending,input);suppressClick=true}else if(g.moved){clearPending();suppressClick=true}return}
  if(g.moved){suppressClick=true;onChange()}
 }
 listen(space,'pointerup',e=>finish(e));listen(space,'pointercancel',e=>finish(e,true));
 listen(space,'click',e=>{if(suppressClick){suppressClick=false;e.preventDefault();e.stopImmediatePropagation();return}const port=e.target.closest('[data-graph-port]'),info=port&&ports.get(port);if(!info||port.disabled)return;e.preventDefault();e.stopPropagation();if(info.direction==='in'&&pending)finishConnection(pending,info);else if(info.direction==='out'&&!pending){pending={...info,element:port};port.classList.add('port-pending')}},true);
 listen(doc,'keydown',e=>{if(e.key==='Escape'){if(gesture)finish({pointerId:gesture.id},true);clearPending()}});
 return {registerPort(element,info){element.dataset.graphPort=info.direction;element.classList.add('graph-port',`graph-port-${info.direction}`);element.setAttribute('aria-label',info.label);element.title=info.label;ports.set(element,info)},select(node,modifiers={}){selected=selectionForClick(selected,node,modifiers);paint()},clear(){selected.clear();clearPending();paint()},selected:()=>[...selected],destroy(){listeners.forEach(f=>f());overlay.remove();svg.remove()}};
}
