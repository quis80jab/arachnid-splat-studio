const $=s=>document.querySelector(s),space=$('#space'),plane=$('#graph-plane');
let serial=0,z=2,zoom=1,graphOrigin={x:0,y:0};
window.toast=t=>{$('#toast').textContent=t;$('#toast').hidden=false;clearTimeout(window.tt);window.tt=setTimeout(()=>$('#toast').hidden=true,3500)};
window.panel=(name)=>{
 $('#modal').close();$('#empty').hidden=true;
 const c=document.createElement('section');c.className='card glass';c.style.left=(24+(serial%3)*310)+'px';c.style.top=(24+Math.floor(serial++/3)*60)+'px';
 const h=document.createElement('div');h.className='head';h.innerHTML='<i></i><b></b><button aria-label="Close panel">×</button>';h.querySelector('b').textContent=name;
 const b=document.createElement('div');b.className='body';
 if(name==='Notes'){c.style.left=Math.max(0,(space.scrollLeft+space.clientWidth/2)/zoom-graphOrigin.x-130)+'px';c.style.top=Math.max(0,(space.scrollTop+space.clientHeight/2)/zoom-graphOrigin.y-100)+'px';c.dataset.kind='notes';c.dataset.noteId=crypto.randomUUID();b.contentEditable=true;b.setAttribute('role','textbox');b.setAttribute('aria-label','Workspace notes');b.dataset.placeholder='Add review notes…'}
 c.append(h,b);plane.append(c);
 if(name==='Notes'){c.style.left=Math.max(0,(space.scrollLeft+space.clientWidth/2)/zoom-graphOrigin.x-c.offsetWidth/2)+'px';c.style.top=Math.max(0,(space.scrollTop+space.clientHeight/2)/zoom-graphOrigin.y-c.offsetHeight/2)+'px'}
 h.querySelector('button').onclick=()=>{c.remove();$('#empty').hidden=!!space.querySelector('.card');document.dispatchEvent(new Event('workspace-change'))};
 // Selection and header movement are owned by graph-interactions.js.
 c.oncontextmenu=e=>{e.preventDefault();document.dispatchEvent(new CustomEvent('studio-window-menu'))};
 document.dispatchEvent(new Event('workspace-change'));return c;
};
window.getGraphZoom=()=>zoom;
window.getGraphOrigin=()=>({...graphOrigin});
window.setGraphOrigin=({x=0,y=0}={})=>{graphOrigin={x:Math.max(0,Number(x)||0),y:Math.max(0,Number(y)||0)};plane.style.left=graphOrigin.x+'px';plane.style.top=graphOrigin.y+'px';document.dispatchEvent(new Event('graph-layout'))};
window.setGraphZoom=value=>{zoom=Math.max(.001,Math.min(1.5,Number(value)||1));plane.style.zoom=zoom;const nodes=[...plane.querySelectorAll('.card')].filter(n=>!n.hidden);plane.style.minWidth=Math.max(2800,...nodes.map(n=>n.offsetLeft+n.offsetWidth+space.clientWidth/zoom))+'px';plane.style.minHeight=Math.max(1400,...nodes.map(n=>n.offsetTop+n.offsetHeight+space.clientHeight/zoom))+'px';$('#zoom').textContent=(zoom<.01?(zoom*100).toFixed(1):Math.round(zoom*100))+'%';document.dispatchEvent(new Event('graph-layout'));document.dispatchEvent(new Event('workspace-change'))};
$('#plus').onclick=()=>window.setGraphZoom(zoom+.1);$('#minus').onclick=()=>window.setGraphZoom(zoom-.1);
$('#fit-graph').onclick=()=>window.fitGraphNodes?.([...space.querySelectorAll('.card')]);
$('#add').onclick=()=>$('#modal').showModal();$('#close').onclick=()=>$('#modal').close();
$('#import').onclick=$('#files').onclick=()=>{$('#modal').close();$('#input').click()};
document.querySelector('[data-panel="Notes"]').onclick=()=>window.panel('Notes');
$('#layout').onclick=()=>document.dispatchEvent(new Event('studio-window-menu'));
$('#reset').onclick=()=>document.dispatchEvent(new Event('studio-new-workspace'));
document.addEventListener('keydown',e=>{if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==='k'){e.preventDefault();$('#modal').showModal()}});
