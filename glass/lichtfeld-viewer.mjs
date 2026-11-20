import path from 'node:path';
import fs from 'node:fs';
import {pathToFileURL} from 'node:url';
import {FRONTEND} from './reconstruction.mjs';
const {readImagesBin,readCamerasBin,readPoints3DBin,cameraCenter}=await import(pathToFileURL(path.join(FRONTEND,'main/poses/colmap-bin.mjs')));

// Default LichtFeld display convention is Z180. Explicit ARKit world metadata
// describes a Y-up world, which already matches the viewer's orbit controls.
export function colmapViewerCamera(image,camera,points=[],{coordinateFrame}={}){
  const c=cameraCenter(image),[w,x,y,z]=image.qvec;
  const forward=[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)];
  const depths=points.map(p=>forward.reduce((v,r,i)=>v+r*p.xyz[i],image.tvec[2])).filter(v=>Number.isFinite(v)&&v>0).sort((a,b)=>a-b);
  const distance=depths.length?depths[Math.floor(depths.length/2)]:1;
  const flip=p=>coordinateFrame==='arkit_world'?[...p]:[-p[0],-p[1],p[2]];
  const fy=['PINHOLE','OPENCV','FULL_OPENCV','OPENCV_FISHEYE'].includes(camera.model)?camera.params[1]:camera.params[0];
  return {position:flip(c),target:flip(c.map((v,i)=>v+forward[i]*distance)),fov:2*Math.atan(camera.height/(2*fy))*180/Math.PI,startAnim:'none'};
}
// Which world axis is "up", read from the cameras: the mean of each camera's up (-Y optical) in
// world. A Y-up world (ARKit / VIO / metric SLAM datasets, whatever their label says) must not get
// the COLMAP-style Z180 flip, or the splat shows upside down. '+y' / '-y' / null (ambiguous).
export function worldUpFromCameras(images){
  let sum=[0,0,0];
  for(const im of images){const [w,x,y,z]=im.qvec;
    // camera->world rotation is R_w2c^T; its column for -Y (camera up) = -(row 1 of R_w2c).
    const r1=[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)];sum=sum.map((v,i)=>v-r1[i])}
  const n=Math.hypot(...sum)||1,up=sum.map(v=>v/n);
  return up[1]>0.7?'+y':up[1]<-0.7?'-y':null;
}
export function pickViewerImage(images,imageName){
  const image=imageName?images.find(i=>i.name===imageName):images.find(i=>i.name==='0027.jpg')||images[0];
  if(!image)throw Error('Requested viewer camera is not in the trained model');return image;
}
export function viewerSettings(dataset,{imageName}={}){
  const sparse=path.join(dataset,'sparse','0'),images=readImagesBin(path.join(sparse,'images.bin')).images,cameras=readCamerasBin(path.join(sparse,'cameras.bin')).cameras,points=readPoints3DBin(path.join(sparse,'points3D.bin')).points;
  const image=pickViewerImage(images,imageName),camera=cameras.find(c=>c.cameraId===image.cameraId);
  if(!camera)throw Error('Viewer camera calibration missing');
  const geoPath=path.join(dataset,'meta','geo.json');
  const declared=fs.existsSync(geoPath)?JSON.parse(fs.readFileSync(geoPath,'utf8')).coordinateFrame:null;
  const coordinateFrame=declared==='arkit_world'?declared:(worldUpFromCameras(images)==='+y'?'arkit_world':declared);
  return {camera:colmapViewerCamera(image,camera,points,{coordinateFrame}),background:{color:[0.025,0.035,0.045]},animTracks:[],arachnid:{coordinateFrame:coordinateFrame==='arkit_world'?'arkit_world':'lichtfeld-default',imageName:image.name}};
}

// Keep the actual renderer and PLY bytes unchanged. Register before main(): the
// synchronous childinsert event precedes loadGsplat resolution and scene bounds.
export function adaptViewerTemplate(html){
  const anchor='const viewer = await main(appElement.app, cameraElement.entity, settingsJson, config);';
  if(html.split(anchor).length!==2)throw Error('LichtFeld viewer template changed; orientation adapter needs review');
  // Report settings/module failures too: they can happen before main() exists.
  html=html.replace('<head>',`<head><script>
    if(window.parent!==window){
      window.__arachnidViewerReport=(state,message)=>window.parent.postMessage({type:'studio-splat-state',state,message,content:new URL(location.href).searchParams.get('content')},location.origin);
      window.addEventListener('unhandledrejection',event=>window.__arachnidViewerReport('error',String(event.reason?.message||event.reason).slice(0,300)));
      window.addEventListener('error',event=>{if(event.message)window.__arachnidViewerReport('error',String(event.message).slice(0,300))});
    }
  </script>`);
  return html.replace(anchor,`if (typeof window !== 'undefined' && window.parent !== window) {
                    const previousFirstFrame = window.firstFrame;
                    const tell = window.__arachnidViewerReport || ((state, message) => window.parent.postMessage({type:'studio-splat-state', state, message, content:config.contentUrl}, location.origin));
                    window.firstFrame = () => { previousFirstFrame?.(); tell('rendered'); };
                    if(!window.__arachnidViewerReport)window.addEventListener('unhandledrejection', event => tell('error', String(event.reason?.message || event.reason).slice(0,300)));
                }
                if (settingsJson.arachnid?.coordinateFrame === 'arkit_world') {
                    appElement.app.root.on('childinsert', entity => {
                        if (entity.name === 'gsplat') entity.setLocalEulerAngles(0, 0, 0);
                    });
                }
                ${anchor}`);
}
