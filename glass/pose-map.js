// Adapted from app/public/geo-view.js: one scene, perspective + north-up
// orthographic cameras. Reuses the project's ENU math and OSM tile projection.
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {wgs84ToEnu} from './reused/geo-frame.js';
import {fitOsmView,tilesForView} from './reused/osm-map.js';
import {nearestFrame} from './review-data.js';

export function mountPoseMap(host, {onSeek}={}) {
  host.innerHTML=`<div id="map-controls"><div class="map-title">POSE MAP <span id="map-count"></span></div><div class="segmented"><button data-map-mode="2d" aria-pressed="true">2D</button><button data-map-mode="3d" aria-pressed="false">3D</button></div><button class="btn" id="map-fit">Fit track</button></div><div id="map-canvas"></div><div id="map-empty">Reading the recording's GPS track…</div><div id="map-info" class="glass"><b id="map-source"></b><span id="map-active">Select a frame</span><small id="map-altitude"></small></div><div id="map-attribution"><a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">© OpenStreetMap contributors</a> · <span id="map-surface">2D basemap</span></div>`;
  const view=host.querySelector('#map-canvas');
  const renderer=new THREE.WebGLRenderer({antialias:true,alpha:true});
  renderer.setPixelRatio(Math.min(devicePixelRatio||1,2));
  view.append(renderer.domElement);
  renderer.domElement.setAttribute('aria-label','Pose map: drag to pan, scroll to zoom; in 3D drag to orbit');
  const scene=new THREE.Scene();scene.background=new THREE.Color('#d8e5e3');
  const ortho=new THREE.OrthographicCamera(-300,300,300,-300,0.1,10000);
  ortho.up.set(0,0,-1);
  const perspective=new THREE.PerspectiveCamera(48,1,.1,10000);
  const flat=new OrbitControls(ortho,renderer.domElement);flat.enableRotate=false;flat.screenSpacePanning=true;
  const orbit=new OrbitControls(perspective,renderer.domElement);orbit.enableDamping=false;orbit.maxPolarAngle=Math.PI*.485;orbit.minDistance=20;orbit.maxDistance=5000;orbit.enabled=false;
  let mode='2d',track=null,generation=0,active=null,maxGap=1.5,span=240,centre=new THREE.Vector3(),pickables=[];
  const world=new THREE.Group();scene.add(world);
  const marker=new THREE.Mesh(new THREE.SphereGeometry(3.8,20,16),new THREE.MeshBasicMaterial({color:0x258565,depthTest:false}));marker.renderOrder=30;marker.visible=false;scene.add(marker);
  const stem=new THREE.Line(new THREE.BufferGeometry(),new THREE.LineBasicMaterial({color:0x258565,transparent:true,opacity:.7}));scene.add(stem);
  const frustum=new THREE.LineSegments(new THREE.BufferGeometry(),new THREE.LineBasicMaterial({color:0x247e67,depthTest:false}));frustum.renderOrder=25;scene.add(frustum);
  const point = enu=>new THREE.Vector3(enu[0],enu[2],-enu[1]);
  const camera=()=>mode==='2d'?ortho:perspective;
  function render(){if(!host.hidden)renderer.render(scene,camera())}
  flat.addEventListener('change',render);orbit.addEventListener('change',render);
  function resize(){const w=view.clientWidth||700,h=view.clientHeight||400;renderer.setSize(w,h);perspective.aspect=w/h;perspective.updateProjectionMatrix();ortho.left=-span*w/h;ortho.right=span*w/h;ortho.top=span;ortho.bottom=-span;ortho.updateProjectionMatrix();render()}
  const observer=new ResizeObserver(resize);observer.observe(view);
  function fit(){flat.target.copy(centre);orbit.target.copy(centre);ortho.position.copy(centre).add(new THREE.Vector3(0,2000,0));ortho.zoom=1;ortho.lookAt(centre);perspective.position.copy(centre).add(new THREE.Vector3(span*.65,span*1.2,span*1.45));perspective.lookAt(centre);flat.update();orbit.update();resize()}
  host.querySelector('#map-fit').onclick=fit;
  function setMode(next){mode=next;flat.enabled=mode==='2d';orbit.enabled=mode==='3d';host.querySelectorAll('[data-map-mode]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.mapMode===mode)));host.querySelector('#map-surface').textContent=mode==='3d'?'3D trajectory · flat basemap':'2D basemap';resize();render()}
  host.querySelectorAll('[data-map-mode]').forEach(b=>b.onclick=()=>setMode(b.dataset.mapMode));
  function disposeWorld(){world.traverse(o=>{o.geometry?.dispose();if(o.material){o.material.map?.dispose();o.material.dispose()}});world.clear();pickables=[]}
  async function mapTiles(gen) {
    const cues=track.frames.map(f=>({latitude:f.lat,longitude:f.lon}));
    const v=fitOsmView(cues,900,650,{pad:180,minZ:5,maxZ:18});if(!v)return;
    const o=[track.origin.lat,track.origin.lon,track.origin.alt];
    const llh=(x,y,z)=>{const n=2**z;return [Math.atan(Math.sinh(Math.PI*(1-2*y/n)))*180/Math.PI,x/n*360-180]};
    let loaded=0,failed=0;
    await Promise.all(tilesForView(v,900,650).map(async tile=>{
      try{
        const texture=await new THREE.TextureLoader().loadAsync(`https://tile.openstreetmap.org/${tile.z}/${tile.x}/${tile.y}.png`);
        if(gen!==generation){texture.dispose();return}
        texture.colorSpace=THREE.SRGBColorSpace;
        const corners=[[tile.x,tile.y],[tile.x+1,tile.y],[tile.x,tile.y+1],[tile.x+1,tile.y+1]].map(([x,y])=>{const [lat,lon]=llh(x,y,tile.z);const p=point(wgs84ToEnu(lat,lon,o[2],o));p.y=-1;return p});
        const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.Float32BufferAttribute(corners.flatMap(p=>p.toArray()),3));geometry.setAttribute('uv',new THREE.Float32BufferAttribute([0,1,1,1,0,0,1,0],2));geometry.setIndex([0,2,1,2,3,1]);
        world.add(new THREE.Mesh(geometry,new THREE.MeshBasicMaterial({map:texture,side:THREE.DoubleSide})));loaded++;render();
      }catch{failed++}
    }));
    if(gen!==generation)return;
    if(failed)host.querySelector('#map-surface').textContent=loaded?'Some basemap tiles unavailable':'Basemap unavailable · georeferenced trajectory remains';
  }
  function setTrack(value){track=value;const gen=++generation;disposeWorld();active=null;marker.visible=false;stem.visible=false;frustum.visible=false;
    const frames=track?.frames?.filter(f=>f.enu&&(track.local||(Number.isFinite(f.lat)&&Number.isFinite(f.lon))))||[];
    host.querySelector('#map-attribution').hidden=!!track?.local;
    host.querySelector('#map-empty').hidden=!!frames.length;host.querySelector('#map-empty').textContent=value?.source||'No georeferenced pose track';
    host.querySelector('#map-count').textContent=frames.length?`${frames.length} poses`:'';host.querySelector('#map-source').textContent=track?.source||'';
    host.querySelector('#map-altitude').textContent=track?.altitudeModel||'Height relative to the site origin';
    host.querySelector('#map-active').textContent='Select a frame';
    if(!frames.length){render();return}
    const coords=frames.map(f=>point(f.enu));const box=new THREE.Box3().setFromPoints(coords);box.getCenter(centre);centre.y=Math.max(0,centre.y);const size=box.getSize(new THREE.Vector3());span=Math.max(track.local?2:75,Math.max(size.x,size.y,size.z)*.7);
    marker.scale.setScalar(track.local?span/150:1);orbit.minDistance=track.local ? .25 : 20;
    if(track.local){const grid=new THREE.GridHelper(span*5,20,0x9cb5ad,0xc4d4cf);grid.position.set(centre.x,Math.min(...coords.map(p=>p.y))-.02,centre.z);world.add(grid);}
    const geometry=new THREE.BufferGeometry().setFromPoints(coords);
    const colors=coords.flatMap((_,i)=>new THREE.Color().setHSL(.48,.35,.3+i/coords.length*.25).toArray());geometry.setAttribute('color',new THREE.Float32BufferAttribute(colors,3));
    const line=new THREE.Line(geometry,new THREE.LineBasicMaterial({vertexColors:true,depthTest:false}));line.renderOrder=10;world.add(line);
    const dots=new THREE.Points(geometry.clone(),new THREE.PointsMaterial({color:0x356f65,size:4,sizeAttenuation:false,depthTest:false}));dots.renderOrder=11;world.add(dots);pickables=[dots];
    fit();if(!track.local)mapTiles(gen);
  }
  function setTime(t,{tolerance=1.5}={}) {
    maxGap=tolerance;const hit=nearestFrame(track?.frames||[],t,maxGap);active=hit?.frame||null;marker.visible=!!active;stem.visible=!!active;frustum.visible=false;
    if(!active){host.querySelector('#map-active').textContent='No pose within range of this frame';render();return}
    marker.position.copy(point(active.enu));stem.geometry.dispose();stem.geometry=new THREE.BufferGeometry().setFromPoints([marker.position.clone(),new THREE.Vector3(marker.position.x,-.8,marker.position.z)]);
    if(active.arkitOrientation?.length===4){const q=new THREE.Quaternion(...active.arkitOrientation).normalize(),s=span*.25;const corners=[[-s,-s*.6,-s*1.4],[s,-s*.6,-s*1.4],[s,s*.6,-s*1.4],[-s,s*.6,-s*1.4]];const lines=[];for(let i=0;i<4;i++){lines.push(new THREE.Vector3(),new THREE.Vector3(...corners[i]),new THREE.Vector3(...corners[i]),new THREE.Vector3(...corners[(i+1)%4]))}frustum.geometry.dispose();frustum.geometry=new THREE.BufferGeometry().setFromPoints(lines.map(v=>v.applyQuaternion(q).add(marker.position)));frustum.visible=true;
    }else if(active.q?.length===4){const q=new THREE.Quaternion(...active.q);const base=[[0,0,0],[-5,-3.5,8],[0,0,0],[5,-3.5,8],[0,0,0],[5,3.5,8],[0,0,0],[-5,3.5,8],[-5,-3.5,8],[5,-3.5,8],[5,-3.5,8],[5,3.5,8],[5,3.5,8],[-5,3.5,8],[-5,3.5,8],[-5,-3.5,8]];
      const vertices=base.map(p=>{let v=new THREE.Vector3(...p).multiplyScalar(track.local?span*.035:1).applyQuaternion(q);return point([v.x,v.y,v.z]).add(marker.position)});frustum.geometry.dispose();frustum.geometry=new THREE.BufferGeometry().setFromPoints(vertices);frustum.visible=true;
    }
    host.querySelector('#map-active').textContent=track.local?`X ${active.enu[0].toFixed(2)} · Y ${active.enu[2].toFixed(2)} · Z ${(-active.enu[1]).toFixed(2)} ${track.units||'m'} · Δ ${(hit.gap*1000).toFixed(0)} ms`:`${active.lat.toFixed(5)}, ${active.lon.toFixed(5)} · Δ ${(hit.gap*1000).toFixed(0)} ms`;
    render();
  }
  let start;
  renderer.domElement.addEventListener('pointerdown',e=>start=[e.clientX,e.clientY]);
  renderer.domElement.addEventListener('pointerup',e=>{if(!start||Math.hypot(e.clientX-start[0],e.clientY-start[1])>5)return;const r=renderer.domElement.getBoundingClientRect(),ray=new THREE.Raycaster();ray.params.Points.threshold=span*.025;ray.setFromCamera(new THREE.Vector2((e.clientX-r.left)/r.width*2-1,-(e.clientY-r.top)/r.height*2+1),camera());let hit=ray.intersectObjects(pickables)[0];if(hit&&track.frames[hit.index])onSeek?.(track.frames[hit.index].t)});
  return {setTrack,setTime,setMode,resize,fit,dispose(){generation++;observer.disconnect();disposeWorld();flat.dispose();orbit.dispose();renderer.dispose()}};
}
