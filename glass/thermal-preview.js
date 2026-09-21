// PRE preview for ATH1 thermal frames (THERMAL-SIDECAR.md). The recorded
// pixels are 8-bit AGC intensities in a hardware JPEG, not temperatures, so the
// preview is a documented false-colour stretch of luma and the caption states
// the measured intensity range and that nothing here is radiometric.
// Pure functions have no DOM dependency so Node tests cover the mapping.

// matplotlib "inferno" anchors at 0, .1, …, 1 (linearly interpolated).
export const INFERNO=[[0,0,4],[22,11,57],[66,10,104],[106,23,110],[147,38,103],[188,55,84],[221,81,58],[243,120,25],[252,165,10],[246,215,70],[252,255,164]];
export const THERMAL_PALETTES={inferno:INFERNO,gray:[[0,0,0],[255,255,255]]};

export function paletteColour(palette,t){
  const stops=THERMAL_PALETTES[palette]||THERMAL_PALETTES.inferno,x=Math.min(1,Math.max(0,t))*(stops.length-1),i=Math.min(stops.length-2,Math.floor(x)),f=x-i;
  return [0,1,2].map(k=>Math.round(stops[i][k]+(stops[i+1][k]-stops[i][k])*f));
}
/** Rec.601 luma of RGBA pixels. Thermal JPEGs decode with zero chroma, so
 * this is the recorded intensity, not a colour reduction. */
export function lumaOf(rgba,width,height){
  if(!(rgba instanceof Uint8ClampedArray||rgba instanceof Uint8Array)||rgba.length<width*height*4)throw Error('Incomplete thermal pixels');
  const luma=new Uint8Array(width*height);
  for(let i=0;i<luma.length;i++){const p=i*4;luma[i]=Math.round(.299*rgba[p]+.587*rgba[p+1]+.114*rgba[p+2])}
  return luma;
}
export function thermalStats(luma){
  if(!luma?.length)throw Error('Thermal frame has no pixels');
  let min=255,max=0,sum=0;const histogram=new Uint32Array(256);
  for(const v of luma){if(v<min)min=v;if(v>max)max=v;sum+=v;histogram[v]++}
  return {min,max,mean:sum/luma.length,pixels:luma.length,histogram};
}
/** Map luma to RGBA. `range` is 'auto' (this frame's min…max), 'full' (0…255)
 * or [lo,hi]. A flat frame maps to the palette's lowest colour. */
export function falseColour(luma,{range='auto',palette='inferno',stats=thermalStats(luma)}={}){
  const [lo,hi]=Array.isArray(range)?range:range==='full'?[0,255]:[stats.min,stats.max];
  if(!Number.isFinite(lo)||!Number.isFinite(hi)||lo>hi)throw Error('Invalid thermal display range');
  const table=Array.from({length:256},(_,v)=>paletteColour(palette,hi>lo?(v-lo)/(hi-lo):0));
  const rgba=new Uint8ClampedArray(luma.length*4);
  for(let i=0;i<luma.length;i++){const c=table[luma[i]],p=i*4;rgba[p]=c[0];rgba[p+1]=c[1];rgba[p+2]=c[2];rgba[p+3]=255}
  return {rgba,lo,hi,palette};
}
export function thermalCaption(d,stats){
  const range=stats?.lo!=null?`display ${stats.lo}–${stats.hi}`:'';
  return `${d.width} × ${d.height} · thermal · ${d.thermal?.radiometric?'radiometric':'not radiometric'} · JPEG AGC 8-bit · intensity ${stats.min}–${stats.max} (mean ${stats.mean.toFixed(1)}) · false colour ${stats.palette||'inferno'} ${range}`.replace(/\s+$/,'');
}
/** Browser renderer: decode the JPEG, false-colour its luma onto `canvas`.
 * Returns the stats used for the caption, or null when `stale()` reports a
 * newer frame request. */
export async function renderThermalPreview(canvas,blob,{range='auto',palette='inferno',stale=()=>false}={}){
  const bitmap=await createImageBitmap(blob);
  try{
    if(stale())return null;
    const {width,height}=bitmap,scratch=typeof OffscreenCanvas==='function'?new OffscreenCanvas(width,height):Object.assign(document.createElement('canvas'),{width,height});
    const sctx=scratch.getContext('2d',{willReadFrequently:true});sctx.drawImage(bitmap,0,0);
    const luma=lumaOf(sctx.getImageData(0,0,width,height).data,width,height),stats=thermalStats(luma),mapped=falseColour(luma,{range,palette,stats});
    canvas.width=width;canvas.height=height;const ctx=canvas.getContext('2d');const image=ctx.createImageData(width,height);image.data.set(mapped.rgba);ctx.putImageData(image,0,0);canvas.hidden=false;
    return {min:stats.min,max:stats.max,mean:stats.mean,pixels:stats.pixels,lo:mapped.lo,hi:mapped.hi,palette};
  }finally{bitmap.close()}
}
