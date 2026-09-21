// Raw camera pixels only. Preserve source bytes, row order and native alpha;
// compressed frames and depth visualization stay on their existing paths.
export function decodePreviewPixels({width,height,encoding,step},bytes){
  if(!['rgb8','bgr8','rgba8','bgra8','mono8'].includes(encoding))throw Error('Unsupported image encoding: '+encoding);
  if(!Number.isSafeInteger(width)||!Number.isSafeInteger(height)||width<1||height<1||!Number.isSafeInteger(width*height*4))throw Error('Invalid image dimensions');
  const mono=encoding==='mono8',alpha=encoding==='rgba8'||encoding==='bgra8',bgr=encoding==='bgr8'||encoding==='bgra8';
  const channels=mono?1:alpha?4:3,row=width*channels,stride=step??row;
  if(!Number.isSafeInteger(stride)||stride<row)throw Error('Invalid image row stride');
  const required=(height-1)*stride+row;
  if(!(bytes instanceof Uint8Array)||!Number.isSafeInteger(required)||bytes.byteLength<required)throw Error('Incomplete image pixels');
  // Padding after the last row is optional; padding between rows is required.
  const rgba=new Uint8ClampedArray(width*height*4);
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    const a=y*stride+x*channels,b=(y*width+x)*4;
    rgba[b]=bytes[a+(bgr?2:0)];
    rgba[b+1]=bytes[a+(mono?0:1)];
    rgba[b+2]=bytes[a+(mono||bgr?0:2)];
    rgba[b+3]=alpha?bytes[a+3]:255;
  }
  return rgba;
}
