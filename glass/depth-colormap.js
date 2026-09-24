// ONE depth colormap for every depth view in Studio (sensor depth, grounded depth, Depth Anything,
// SLAM point-cloud depth colours). Metric depth maps metres -> colour through ONE shared near/far
// range, so the same distance has the same colour in every view that is being compared. Relative
// (unscaled) depth uses the same colormap on its own robust range and is always labelled
// "relative" so nobody reads it as metres.
//
// Colormap: Turbo (Mikhailov 2019, Apache-2.0 polynomial approximation). Near = red, far = blue.
export const DEPTH_COLORMAP='turbo';
const INVALID=[18,20,24];
function turboAt(t){
  const c=v=>Math.max(0,Math.min(255,Math.round(v*255)));
  return [
    c(0.13572138+t*(4.61539260+t*(-42.66032258+t*(132.13108234+t*(-152.94239396+t*59.28637943))))),
    c(0.09140261+t*(2.19418839+t*(4.84296658+t*(-14.18503333+t*(4.27729857+t*2.82956604))))),
    c(0.10667330+t*(12.64194608+t*(-60.58204836+t*(110.36276771+t*(-89.90310912+t*27.34824973)))))];
}
// 256-entry LUT indexed by "nearness": 0 = far (blue), 255 = near (red).
// Trimmed to Turbo 0.07..0.96 so the far end stays a readable blue, distinct from invalid pixels.
export const DEPTH_LUT=(()=>{const lut=new Uint8Array(256*3);for(let i=0;i<256;i++){const [r,g,b]=turboAt(.07+.89*i/255);lut[i*3]=r;lut[i*3+1]=g;lut[i*3+2]=b}return lut})();
// t in [0,1] from near (0) to far (1). Returns [r,g,b] 0-255.
export function depthRamp(t){
  const x=Number.isFinite(t)?Math.max(0,Math.min(1,t)):0,i=Math.round((1-x)*255)*3;
  return [DEPTH_LUT[i],DEPTH_LUT[i+1],DEPTH_LUT[i+2]];
}
// Colour one depth value against a range. Non-finite / non-positive values are invalid.
export function depthColor(value,{near,far}){
  if(!(Number.isFinite(value)&&value>0))return INVALID;
  return depthRamp((value-near)/Math.max(1e-9,far-near));
}
export function invalidDepthColor(){return INVALID}

// Robust range of the valid values: 2nd..98th percentile on a bounded sample.
export function robustDepthRange(values,{lo=.02,hi=.98,maxSamples=40000}={}){
  const n=values?.length||0;if(!n)return null;
  const step=Math.max(1,Math.floor(n/maxSamples)),sample=[];
  for(let i=0;i<n;i+=step){const v=values[i];if(Number.isFinite(v)&&v>0)sample.push(v)}
  if(sample.length<8)return null;
  sample.sort((a,b)=>a-b);
  const at=q=>sample[Math.min(sample.length-1,Math.max(0,Math.round(q*(sample.length-1))))];
  const near=at(lo),far=at(hi);
  return far>near?{near,far,valid:sample.length*step}:{near:Math.max(0,near-.05),far:near+.05,valid:sample.length*step};
}

// ---- Shared metric range: auto across the views being compared, or a manual lock. ----
// Views register the metric range they currently display; auto = union of all live views. A view
// that is removed/cleared unregisters, so a stale view never stretches the scale.
const shared={locked:false,lockedNear:.3,lockedFar:6,views:new Map(),last:null};
const EVENT='studio-depth-range';
function emitIfChanged(){
  const r=sharedDepthRange();
  const key=r?`${r.near.toFixed(3)}:${r.far.toFixed(3)}:${r.locked}`:'none';
  if(key===shared.last)return;shared.last=key;
  globalThis.document?.dispatchEvent(new CustomEvent(EVENT,{detail:r}));
}
export function reportDepthRange(viewId,range){
  if(range&&Number.isFinite(range.near)&&Number.isFinite(range.far)&&range.far>range.near)shared.views.set(viewId,{near:range.near,far:range.far});
  else shared.views.delete(viewId);
  emitIfChanged();
}
export function clearDepthRange(viewId){shared.views.delete(viewId);emitIfChanged()}
export function sharedDepthRange(){
  if(shared.locked)return {near:shared.lockedNear,far:shared.lockedFar,locked:true,views:shared.views.size};
  if(!shared.views.size)return null;
  let near=Infinity,far=-Infinity;for(const v of shared.views.values()){near=Math.min(near,v.near);far=Math.max(far,v.far)}
  return {near,far,locked:false,views:shared.views.size};
}
export function lockDepthRange(locked,{near,far}={}){
  if(locked){const cur=sharedDepthRange();const n=Number.isFinite(near)?near:cur?.near??shared.lockedNear,f=Number.isFinite(far)?far:cur?.far??shared.lockedFar;
    if(!(f>n&&n>=0))throw Error('Depth range needs 0 ≤ near < far (metres)');shared.lockedNear=n;shared.lockedFar=f}
  shared.locked=!!locked;emitIfChanged();
}
export function onDepthRangeChange(fn){const h=e=>fn(e.detail);globalThis.document?.addEventListener(EVENT,h);return ()=>globalThis.document?.removeEventListener(EVENT,h)}
// For tests only.
export function resetDepthRangeForTests(){shared.locked=false;shared.views.clear();shared.last=null;shared.lockedNear=.3;shared.lockedFar=6}

// ---- Decode helpers: every depth payload becomes Float32 values + an honest unit. ----
// REP-118: 16UC1 depth is millimetres, 32FC1 depth is metres. An explicit depth_scale_m wins.
// Returns {width,height,values:Float32Array,metric:boolean,units,note}.
export function depthValuesFromMessage(d,bytes){
  const w=d.width,h=d.height,be=!!(d.is_bigendian||d.isBigEndian);
  if(!Number.isInteger(w)||!Number.isInteger(h)||w<1||h<1)throw Error('Image dimensions are missing');
  const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength),values=new Float32Array(w*h);
  if(d.encoding==='32FC1'){
    const step=d.step||w*4;if(step<w*4||bytes.length<step*(h-1)+w*4)throw Error('Incomplete float depth pixels');
    for(let y=0;y<h;y++)for(let x=0;x<w;x++){const v=view.getFloat32(y*step+x*4,!be);values[y*w+x]=Number.isFinite(v)&&v>0?v:0}
    const relative=d.metric===false||/relative|unitless|model/i.test(d.units||'');
    return {width:w,height:h,values,metric:!relative,units:relative?'relative':'m',note:relative?'relative units · not metres':d.units&&d.units!=='m'?d.units:'metres'};
  }
  if(/^(mono16|16UC1)$/.test(d.encoding||'')){
    const step=d.step||w*2;if(bytes.length<step*(h-1)+w*2)throw Error('Incomplete depth pixels');
    const explicit=Number.isFinite(d.depth_scale_m)&&d.depth_scale_m>0,scale=explicit?d.depth_scale_m:.001;
    for(let y=0;y<h;y++)for(let x=0;x<w;x++){const q=view.getUint16(y*step+x*2,!be);values[y*w+x]=q&&q!==65535?q*scale:0}
    return {width:w,height:h,values,metric:true,units:'m',note:explicit?`${+scale.toPrecision(3)} m/unit`:'16-bit millimetres (REP-118)'};
  }
  throw Error('Unsupported depth encoding: '+d.encoding);
}
export function float32Depth(buffer,width,height){
  const a=new Float32Array(buffer.byteLength===width*height*4?buffer:buffer.slice(0,width*height*4));
  const values=new Float32Array(width*height);for(let i=0;i<values.length;i++){const v=a[i];values[i]=Number.isFinite(v)&&v>0?v:0}
  return values;
}
// Minimal .npy reader for C-order float32/float64 HxW arrays (depth study artifacts).
export function parseNpy(buffer){
  const u8=new Uint8Array(buffer);if(u8[0]!==0x93||String.fromCharCode(...u8.slice(1,6))!=='NUMPY')throw Error('Not an NPY file');
  const major=u8[6],headerLen=major>=2?new DataView(buffer).getUint32(8,true):new DataView(buffer).getUint16(8,true),start=major>=2?12:10;
  const header=new TextDecoder().decode(u8.slice(start,start+headerLen));
  const descr=/'descr':\s*'([^']+)'/.exec(header)?.[1],fortran=/'fortran_order':\s*(True|False)/.exec(header)?.[1],shape=/'shape':\s*\(([^)]*)\)/.exec(header)?.[1]?.split(',').map(s=>s.trim()).filter(Boolean).map(Number);
  if(fortran!=='False'||!shape||shape.length!==2)throw Error('NPY must be a C-order HxW array');
  const [height,width]=shape,off=start+headerLen,n=width*height,values=new Float32Array(n),dv=new DataView(buffer,off);
  if(descr==='<f4')for(let i=0;i<n;i++)values[i]=dv.getFloat32(i*4,true);
  else if(descr==='<f8')for(let i=0;i<n;i++)values[i]=dv.getFloat64(i*8,true);
  else throw Error('Unsupported NPY dtype '+descr);
  for(let i=0;i<n;i++)if(!(Number.isFinite(values[i])&&values[i]>0))values[i]=0;
  return {width,height,values};
}

// Paint depth values into a canvas. metric=true uses the shared range (auto or locked) and reports
// this view's own robust range into the shared pool under viewId; metric=false uses the view's own
// robust range and is labelled relative. Returns {range,metric,validFraction}.
export function paintDepth(canvas,{width,height,values,metric,viewId}){
  const own=robustDepthRange(values);
  let range;
  if(metric){if(viewId)reportDepthRange(viewId,own);range=sharedDepthRange()||own}
  else{if(viewId)clearDepthRange(viewId);range=own}
  canvas.width=width;canvas.height=height;const ctx=canvas.getContext('2d'),im=ctx.createImageData(width,height);let valid=0;
  const near=range?.near??0,span=Math.max(1e-9,(range?.far??1)-near);
  for(let i=0;i<width*height;i++){
    const v=values[i],o=i*4;
    if(!(v>0)){im.data[o]=INVALID[0];im.data[o+1]=INVALID[1];im.data[o+2]=INVALID[2];im.data[o+3]=255;continue}
    valid++;let t=(v-near)/span;t=t<0?0:t>1?1:t;const k=Math.round((1-t)*255)*3;
    im.data[o]=DEPTH_LUT[k];im.data[o+1]=DEPTH_LUT[k+1];im.data[o+2]=DEPTH_LUT[k+2];im.data[o+3]=255;
  }
  ctx.putImageData(im,0,0);
  return {range,metric,validFraction:valid/(width*height)};
}

// A small scale bar: gradient near->far plus ticks. Metric ticks are metres; relative ticks say
// "near"/"far" and the label says relative so it is never read as metres.
export function niceTicks(near,far,count=4){
  const span=far-near;if(!(span>0))return [near];
  const raw=span/(count+1),mag=10**Math.floor(Math.log10(raw)),step=[1,2,2.5,5,10].map(m=>m*mag).find(s=>s>=raw)||raw;
  const out=[];for(let v=Math.ceil(near/step)*step;v<=far+1e-9;v+=step)out.push(+v.toFixed(6));
  return out.length?out:[near,far];
}
export function renderDepthLegend(host,{range,metric,label=''}={}){
  host.classList.add('depth-legend');host.replaceChildren();
  const bar=document.createElement('div');bar.className='depth-legend-bar';
  const stops=[];for(let i=0;i<=10;i++){const [r,g,b]=depthRamp(i/10);stops.push(`rgb(${r},${g},${b}) ${i*10}%`)}
  bar.style.background=`linear-gradient(90deg,${stops.join(',')})`;
  const ticks=document.createElement('div');ticks.className='depth-legend-ticks';
  const caption=document.createElement('small');caption.className='depth-legend-caption';
  if(!range){caption.textContent=`${label?label+' · ':''}no valid depth`;host.append(bar,caption);return}
  if(metric){
    for(const v of niceTicks(range.near,range.far)){const t=document.createElement('span');t.style.left=`${100*(v-range.near)/Math.max(1e-9,range.far-range.near)}%`;t.textContent=`${Number.isInteger(v)?v:v<1?v.toFixed(2):v.toFixed(1)} m`;ticks.append(t)}
    caption.textContent=`${label?label+' · ':''}metres · ${range.locked?'locked':'shared auto'} range ${range.near.toFixed(2)}–${range.far.toFixed(2)} m · near red → far blue`;
  }else{
    for(const [p,text] of [[0,'near'],[100,'far']]){const t=document.createElement('span');t.style.left=p+'%';t.textContent=text;ticks.append(t)}
    caption.textContent=`${label?label+' · ':''}RELATIVE depth · not metres · own 2–98% range · same colormap`;
    host.dataset.relative='true';
  }
  if(metric)delete host.dataset.relative;
  host.append(bar,ticks,caption);
}

// Point-cloud depth colouring (ScanViewer.pointsForRenderer): same ramp, and the shared metre range
// when one is active so 3D depth colours match the 2D depth views.
export function pointCloudDepthOptions(){
  const r=sharedDepthRange();
  return r?{depthRamp,near:r.near,far:r.far,colorKey:`turbo:${r.near.toFixed(3)}:${r.far.toFixed(3)}`}:{depthRamp,colorKey:'turbo'};
}
