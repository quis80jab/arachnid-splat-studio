import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {spawn} from 'node:child_process';
import {createHash} from 'node:crypto';
import {pathToFileURL} from 'node:url';
import {PNG} from 'pngjs';
import {FRONTEND} from './reconstruction.mjs';
import {fileSignature,sameFileSignature} from './server-history.mjs';

const {readImagesBin,readCamerasBin}=await import(pathToFileURL(path.join(FRONTEND,'main/poses/colmap-bin.mjs')));
const RENDER_TIMEOUT_MS=45_000,JOB_LIMIT=8,LOG_LIMIT=1024*1024,READY_LINE='LFS_PREVIEW_READY';
const fail=(message,code='LOCAL_LICHTFELD_INVALID',statusCode=422)=>Object.assign(new Error(message),{code,statusCode});
const inside=(root,file)=>file.startsWith(root+path.sep);
const hash=value=>createHash('sha256').update(JSON.stringify(value)).digest('hex');

function relativeName(value,label) {
  if(typeof value!=='string'||!value||value.length>4096||path.isAbsolute(value)||/[\\\x00-\x1f\x7f]/.test(value)||value.split('/').some(p=>!p||p==='.'||p==='..'))throw fail(`Invalid ${label}`);
  return value;
}
// Both lexical and real ownership matter: an artifacts directory symlink must
// not turn a report-owned relative path into an arbitrary local file.
function safeArtifact(root,relative) {
  relativeName(relative,'artifact path');
  const base=fs.realpathSync(root),file=path.resolve(root,relative),real=fs.realpathSync(file);
  if(!inside(path.resolve(root),file)||!inside(base,real)||!fs.statSync(real).isFile())throw fail('Artifact escapes its owned root');
  return real;
}
function cameraJSON(image,camera) {
  if(!camera)throw fail('COLMAP camera calibration is missing');
  if(!['PINHOLE','SIMPLE_PINHOLE'].includes(camera.model))throw fail(`Unsupported COLMAP camera model ${camera.model}; distortion must be removed before local preview`);
  const {width,height,params}=camera;
  const [fx,fy,cx,cy]=camera.model==='PINHOLE'?params:[params[0],params[0],params[1],params[2]];
  if(!Number.isSafeInteger(width)||!Number.isSafeInteger(height)||width<1||height<1||width>1e6||height>1e6||
    ![fx,fy,cx,cy].every(Number.isFinite)||fx/width<1e-4||fy/height<1e-4||fx/width>1e4||fy/height>1e4||cx<0||cx>width||cy<0||cy>height)throw fail('Invalid or meaningless COLMAP camera intrinsics');
  if(!image.qvec.every(Number.isFinite)||!image.tvec.every(v=>Number.isFinite(v)&&Number.isFinite(Math.fround(v))))throw fail('COLMAP camera pose must be finite');
  const norm=Math.hypot(...image.qvec);
  if(Math.abs(norm-1)>1e-6)throw fail('COLMAP camera quaternion must be normalized');
  const [w,x,y,z]=image.qvec.map(v=>v/norm),[tx,ty,tz]=image.tvec;
  // Hamilton wxyz is already world->camera. Pack R and t by columns, with no
  // camera-centre inversion, browser Z180 rotation, or display-axis flips.
  return {width,height,fx,fy,cx,cy,world_to_camera:[
    1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y),0,
    2*(x*y-w*z),1-2*(x*x+z*z),2*(y*z+w*x),0,
    2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y),0,
    tx,ty,tz,1,
  ]};
}
function dimensions(camera,maxWidth,maxHeight,upscale=false) {
  const scale=Math.min(upscale?Infinity:1,maxWidth/camera.width,maxHeight/camera.height);
  const width=Math.round(camera.width*scale),height=Math.round(camera.height*scale);
  if(width<1||height<1)throw fail('Camera aspect ratio cannot fit the local preview bounds');
  return {width,height};
}
function readModel(dataset) {
  if(typeof dataset!=='string'||!path.isAbsolute(dataset))throw fail('Validated training report lacks an absolute sourceDataset');
  const files=['cameras.bin','images.bin'].map(n=>safeArtifact(dataset,'sparse/0/'+n));
  const signatures=files.map(fileSignature);
  if(fs.statSync(files[0]).size>1024*1024||fs.statSync(files[1]).size>128*1024*1024)throw fail('COLMAP camera model exceeds the local preview read limit');
  const cameraData=readCamerasBin(files[0]),imageData=readImagesBin(files[1]);
  if(cameraData.bytesRead!==fs.statSync(files[0]).size||imageData.bytesRead!==fs.statSync(files[1]).size)throw fail('Trailing COLMAP binary bytes');
  if(files.some((f,i)=>!sameFileSignature(fileSignature(f),signatures[i])))throw fail('COLMAP camera model changed while reading');
  const {cameras}=cameraData,{images}=imageData;
  if(!cameras.length||!images.length||images.length>100_000)throw fail('COLMAP model needs a bounded nonempty camera/image list');
  if(new Set(cameras.map(c=>c.cameraId)).size!==cameras.length||new Set(images.map(i=>i.imageId)).size!==images.length||new Set(images.map(i=>i.name)).size!==images.length)throw fail('Duplicate COLMAP camera/image identity');
  if(cameras.some(c=>c.cameraId<1)||images.some(i=>i.imageId<1))throw fail('Invalid COLMAP camera/image ID');
  const byId=new Map(cameras.map(c=>[c.cameraId,c]));
  const frames=images.map(image=>{
    relativeName(image.name,'COLMAP image name');
    const calibration=byId.get(image.cameraId),camera=cameraJSON(image,calibration);
    return {image,camera,model:calibration.model};
  });
  return {frames,files,signatures};
}

function ppmToPNG(file,width,height) {
  // Never follow a child-created symlink, FIFO, or hard link when reading back.
  const s=fs.lstatSync(file),expected=width*height*3;
  if(!s.isFile()||s.isSymbolicLink()||s.nlink!==1||s.size>expected+4096||s.size<expected+11)throw fail('Invalid native PPM artifact');
  const bytes=fs.readFileSync(file);let offset=0;
  const whitespace=n=>[9,10,11,12,13,32].includes(n);
  const token=()=>{
    for(;;) {
      while(offset<bytes.length&&whitespace(bytes[offset]))offset++;
      if(bytes[offset]!==35)break;
      const end=bytes.indexOf(10,offset);if(end<0||end>4096)throw fail('Invalid PPM comment');offset=end+1;
    }
    const start=offset;
    while(offset<bytes.length&&!whitespace(bytes[offset])&&bytes[offset]!==35)offset++;
    if(offset>4096||offset===start)throw fail('Invalid PPM header');
    return bytes.toString('ascii',start,offset);
  };
  const [magic,w,h,max]=[token(),token(),token(),token()];
  if(magic!=='P6'||!/^\d+$/.test(w)||!/^\d+$/.test(h)||Number(w)!==width||Number(h)!==height||max!=='255'||!whitespace(bytes[offset]))throw fail('Native output must be an 8-bit P6 PPM with the requested dimensions');
  // Consume exactly the raster delimiter. Pixel bytes may themselves be spaces,
  // newlines, or '#'; skipping whitespace here corrupts actual GPU readback.
  if(bytes[offset]===13&&bytes[offset+1]===10)offset+=2;else offset++;
  if(bytes.length-offset!==expected)throw fail('Native PPM raster length differs from its dimensions');
  const png=new PNG({width,height});
  for(let p=0,i=offset;p<png.data.length;p+=4,i+=3){png.data[p]=bytes[i];png.data[p+1]=bytes[i+1];png.data[p+2]=bytes[i+2];png.data[p+3]=255}
  return PNG.sync.write(png);
}

/** Local render-only bridge. binaryPath is trusted server configuration; never
 * read the environment override here or accept filesystem paths in requests.
 * capabilities() is synchronous; describe/render/open/dispose return promises.
 */
export function createLocalLichtfeld({workRoot,validatedTraining,binaryPath=path.join(os.homedir(),'Applications','LichtFeld Mac Preview.app','Contents','MacOS','LichtFeld-Mac-Preview'),spawnImpl=spawn,platform=process.platform}) {
  if(typeof workRoot!=='string'||!path.isAbsolute(workRoot)||typeof validatedTraining!=='function'||typeof spawnImpl!=='function')throw fail('Local LichtFeld requires an absolute workRoot and validation/spawn functions');
  let disposed=false,disposePromise,renderBusy=false,openBusy=false,outputRoot,outputIdentity;
  const cache=new Map(),jobs=new Set(),processes=new Set();
  function assertLive() {if(disposed)throw fail('Local LichtFeld service is disposed','LOCAL_LICHTFELD_DISPOSED',503)}
  function binary() {
    if(platform!=='darwin')throw fail('Local LichtFeld preview requires macOS','LOCAL_LICHTFELD_UNAVAILABLE',503);
    if(typeof binaryPath!=='string'||!path.isAbsolute(binaryPath))throw fail('Local LichtFeld binaryPath must be an absolute server-configured path','LOCAL_LICHTFELD_UNAVAILABLE',503);
    try {
      const real=fs.realpathSync(binaryPath);fs.accessSync(real,fs.constants.X_OK);
      return {path:real,signature:fileSignature(real)};
    } catch {throw fail('Local LichtFeld executable is missing or is not executable','LOCAL_LICHTFELD_UNAVAILABLE',503)}
  }
  function capabilities() {
    try {assertLive();binary();return {available:true,reason:null,renderOnly:true,training:false}}
    catch(error){return {available:false,reason:error.message,renderOnly:true,training:false}}
  }
  async function validated(runId) {
    assertLive();
    if(typeof runId!=='string'||!/^[A-Za-z0-9_-]{1,120}$/.test(runId))throw fail('Invalid training run id');
    const result=await validatedTraining(runId);assertLive();
    if(!result||typeof result.root!=='string'||!path.isAbsolute(result.root)||!result.report||!result.splat)throw fail('Training validation did not return a proven artifact');
    relativeName(result.splat.path,'trained PLY path');
    if(path.extname(result.splat.path).toLowerCase()!=='.ply')throw fail('Validated training artifact must be a PLY');
    const ply=safeArtifact(result.root,'artifacts/'+result.splat.path);
    if(!Number.isSafeInteger(result.splat.bytes)||result.splat.bytes<=0||fs.statSync(ply).size!==result.splat.bytes||!/^[a-f0-9]{64}$/i.test(result.splat.sha256||''))throw fail('Validated PLY lacks its byte length/SHA256 proof');
    return {...result,ply,plySignature:fileSignature(ply),...readModel(result.report.sourceDataset)};
  }
  async function describe(runId) {
    try {
      const data=await validated(runId);
      return {capabilities:capabilities(),runId,defaultImageName:data.frames[0].image.name,cameras:data.frames.map(({image,camera,model})=>({name:image.name,imageId:image.imageId,cameraId:image.cameraId,model,width:camera.width,height:camera.height}))};
    } catch(error) {
      return {capabilities:{...capabilities(),available:false,reason:error.message},runId,defaultImageName:null,cameras:[]};
    }
  }
  async function context(runId,options,maxWidth,maxHeight,upscale=false) {
    if(!options||typeof options!=='object'||Array.isArray(options)||Object.keys(options).some(k=>k!=='imageName'))throw fail('Only an exact imageName may be supplied to local LichtFeld');
    if(options.imageName!==undefined)relativeName(options.imageName,'imageName');
    const data=await validated(runId),exe=binary();
    const frame=options.imageName===undefined?data.frames[0]:data.frames.find(f=>f.image.name===options.imageName);
    if(!frame)throw fail('Requested imageName is not in the trained COLMAP model');
    const size=dimensions(frame.camera,maxWidth,maxHeight,upscale);
    return {...data,...frame,...size,exe,key:hash([runId,data.ply,data.plySignature,data.splat.bytes,data.splat.sha256,data.files,data.signatures,frame.image.name,frame.camera,exe,...Object.values(size)])};
  }
  function removeJob(dir) {
    for(const [key,value] of cache)if(value.dir===dir)cache.delete(key);
    jobs.delete(dir);fs.rmSync(dir,{recursive:true,force:true});
  }
  function trimJobs(protect) {
    for(const dir of jobs) {
      if(jobs.size<=JOB_LIMIT)break;
      if(dir!==protect&&![...processes].some(p=>p.dir===dir))removeJob(dir);
    }
  }
  function touch(dir) {jobs.delete(dir);jobs.add(dir)}
  function newJob(camera) {
    assertLive();
    const realWork=fs.realpathSync(workRoot),root=path.join(realWork,'local-lichtfeld');
    if(!fs.existsSync(root))fs.mkdirSync(root,{mode:0o700});
    const stat=fs.lstatSync(root),identity=`${stat.dev}:${stat.ino}`;
    if(!stat.isDirectory()||stat.isSymbolicLink()||fs.realpathSync(root)!==root||(outputRoot&&(outputRoot!==root||outputIdentity!==identity)))throw fail('Local LichtFeld output directory is not owned by this workspace');
    outputRoot=root;outputIdentity=identity;
    const dir=fs.mkdtempSync(path.join(root,'job-'));jobs.add(dir);
    try {fs.writeFileSync(path.join(dir,'camera.json'),JSON.stringify(camera),{flag:'wx',mode:0o600});trimJobs(dir);return dir}
    catch(error){removeJob(dir);throw error}
  }
  function launch(kind,dir,args) {
    let child,finished=false,settled=false,spawned=false,exited=false,killed=false,logBytes=0,logFd,deadline,resolveDone,rejectDone,resolveReady,rejectReady,resolveClosed;
    let readyTail='',overlongLine=false,readySeen=false;
    const done=new Promise((resolve,reject)=>{resolveDone=resolve;rejectDone=reject});
    const ready=new Promise((resolve,reject)=>{resolveReady=resolve;rejectReady=reject});
    const closed=new Promise(resolve=>{resolveClosed=resolve});
    // Both may reject, while callers await only the relevant lifecycle phase.
    done.catch(()=>{});ready.catch(()=>{});
    const handle={kind,dir,stop,closed,isAlive:()=>!finished&&!exited&&!settled};processes.add(handle);
    function settle(error) {
      clearTimeout(deadline);
      if(settled)return;settled=true;
      if(error){rejectDone(error);rejectReady(error)}else resolveDone();
    }
    function finish(error) {
      if(finished)return;finished=true;
      processes.delete(handle);
      if(logFd!==undefined){fs.closeSync(logFd);logFd=undefined}
      if(kind==='open')rejectReady(error||fail('Native LichtFeld exited before the startup check','LOCAL_LICHTFELD_EXIT',502));
      settle(error);
      if(disposed)removeJob(dir);else trimJobs();
      resolveClosed();
    }
    function stop(error=fail('Local LichtFeld operation cancelled','LOCAL_LICHTFELD_CANCELLED',503)) {
      settle(error);
      if(child&&!finished&&!exited&&!killed) {
        try {killed=child.kill('SIGKILL')!==false}catch {/* Keep the occupied slot until exit/close. */}
      } else if(!child)finish(error);
    }
    function log(chunk) {
      if(logFd===undefined||logBytes>=LOG_LIMIT)return;
      const bytes=Buffer.isBuffer(chunk)?chunk:Buffer.from(chunk),n=Math.min(bytes.length,LOG_LIMIT-logBytes);
      try{fs.writeSync(logFd,bytes,0,n);logBytes+=n}catch {stop(fail('Could not write the native process log','LOCAL_LICHTFELD_LOG',500))}
    }
    function stdout(chunk) {
      log(chunk);
      if(kind!=='open'||readySeen||finished||settled||exited)return;
      const bytes=Buffer.isBuffer(chunk)?chunk:Buffer.from(chunk);
      for(let start=0;start<bytes.length;) {
        const end=bytes.indexOf(10,start),limit=end<0?bytes.length:end;
        // Discard oversized lines without retaining the process's output. Only
        // an exact, newline-terminated stdout marker earns GPU/window readiness.
        if(limit-start+readyTail.length>128)overlongLine=true;
        if(!overlongLine)readyTail+=bytes.toString('utf8',start,limit);
        if(end<0)break;
        if(!overlongLine&&readyTail.replace(/\r$/,'')===READY_LINE&&spawned) {
          readySeen=true;clearTimeout(deadline);resolveReady();return;
        }
        readyTail='';overlongLine=false;start=end+1;
      }
    }
    try {
      logFd=fs.openSync(path.join(dir,'native.log'),'wx',0o600);
      child=spawnImpl(args.binary,args.argv,{cwd:dir,shell:false,stdio:['ignore','pipe','pipe']});
      child.stdout?.on('data',stdout);child.stderr?.on('data',log);
      child.stdout?.on('error',error=>stop(fail(`Native stdout failed: ${error.code||'stream error'}`,'LOCAL_LICHTFELD_PROCESS',502)));
      child.stderr?.on('error',error=>stop(fail(`Native stderr failed: ${error.code||'stream error'}`,'LOCAL_LICHTFELD_PROCESS',502)));
      child.once('error',error=>{
        const failure=fail(`Could not launch local LichtFeld (${error.code||'process error'}); see native.log`,'LOCAL_LICHTFELD_PROCESS',502);
        stop(failure);if(!child.pid)finish(failure);
      });
      child.once('spawn',()=>{spawned=true});
      child.once('exit',()=>{
        exited=true;
        if(kind==='open')settle(fail('Native LichtFeld exited during startup or closed; see native.log','LOCAL_LICHTFELD_EXIT',502));
      });
      child.once('close',(code,signal)=>finish(code===0&&kind==='render'?null:fail(`Native LichtFeld exited ${signal?`with signal ${signal}`:`with code ${code}`}; see native.log`,'LOCAL_LICHTFELD_EXIT',502)));
      // Some injected runners are already exited when returned; real spawn()
      // emits asynchronously. Check both to avoid a false successful open.
      if(child.exitCode!=null||child.signalCode!=null)finish(fail('Native LichtFeld exited immediately','LOCAL_LICHTFELD_EXIT',502));
      if(!finished)deadline=setTimeout(()=>stop(fail(`Local LichtFeld ${kind==='render'?'render':'startup'} timed out after 45 seconds${spawned?'':' (process did not start)'}`,'LOCAL_LICHTFELD_TIMEOUT',504)),RENDER_TIMEOUT_MS);
    } catch(error) {stop(fail(`Could not start local LichtFeld (${error.code||error.message})`,'LOCAL_LICHTFELD_PROCESS',502))}
    return {...handle,done,ready};
  }
  function argumentsFor(data,dir,render) {
    return {binary:data.exe.path,argv:[data.ply,'--camera',path.join(dir,'camera.json'),...(render?['--render',path.join(dir,'new.ppm')]:[]),'--width',String(data.width),'--height',String(data.height)]};
  }
  async function render(runId,options={}) {
    assertLive();
    if(!options||typeof options!=='object'||Array.isArray(options)||Object.keys(options).some(k=>!['imageName','signal'].includes(k)))throw fail('Only imageName and a cancellation signal may be supplied to render');
    const {signal}=options,selection={imageName:options.imageName};
    if(signal!==undefined&&!(signal instanceof AbortSignal))throw fail('Invalid render cancellation signal');
    if(renderBusy||[...processes].some(p=>p.kind==='render'))throw fail('A local LichtFeld render is already active','LOCAL_LICHTFELD_BUSY',409);
    renderBusy=true;let job,cancelled;
    const abort=()=>{cancelled=fail('Local LichtFeld render cancelled','LOCAL_LICHTFELD_CANCELLED',499);job?.stop(cancelled)};
    const checkAbort=()=>{if(cancelled)throw cancelled};
    signal?.addEventListener('abort',abort,{once:true});if(signal?.aborted)abort();
    try {
      checkAbort();const data=await context(runId,selection,960,720);checkAbort();
      const cached=cache.get(data.key);
      if(cached) {
        try {
          const file=safeArtifact(cached.dir,'frame.png');
          if(file!==cached.result.pngPath||fs.lstatSync(file).nlink!==1||!sameFileSignature(fileSignature(file),cached.signature))throw Error('Cache output changed');
          touch(cached.dir);return {...cached.result,cached:true};
        } catch {removeJob(cached.dir)}
      }
      const dir=newJob(data.camera);job=launch('render',dir,argumentsFor(data,dir,true));
      checkAbort();await job.done;assertLive();checkAbort();
      const png=ppmToPNG(path.join(dir,'new.ppm'),data.width,data.height);
      // Revalidate capture/artifact proof and all signatures after GPU readback;
      // neither an in-flight rewrite nor a stale cached result earns success.
      const current=await context(runId,selection,960,720);checkAbort();
      if(data.key!==current.key)throw fail('Training artifact, camera, or native binary changed during rendering');
      const pngPath=path.join(dir,'frame.png');fs.writeFileSync(pngPath,png,{flag:'wx',mode:0o600});
      fs.unlinkSync(path.join(dir,'new.ppm'));
      const result={pngPath,width:data.width,height:data.height,runId,imageName:data.image.name,cached:false};
      cache.set(data.key,{dir,result,signature:fileSignature(pngPath)});touch(dir);trimJobs(dir);return result;
    } catch(error){job?.stop(error);throw error}
    finally{signal?.removeEventListener('abort',abort);renderBusy=false;trimJobs()}
  }
  async function open(runId,options={}) {
    assertLive();
    if(openBusy||[...processes].some(p=>p.kind==='open'))throw fail('A native LichtFeld window is already open; close it before opening another','LOCAL_LICHTFELD_WINDOW_BUSY',409);
    openBusy=true;let job;
    try {
      const data=await context(runId,options,1024,768,true),dir=newJob(data.camera);
      job=launch('open',dir,argumentsFor(data,dir,false));await job.ready;assertLive();
      if(data.key!==(await context(runId,options,1024,768,true)).key)throw fail('Training artifact, camera, or native binary changed during startup');
      if(!job.isAlive())throw fail('Native LichtFeld exited during startup','LOCAL_LICHTFELD_EXIT',502);
      return {status:'opened',runId,imageName:data.image.name,renderOnly:true};
    } catch(error){job?.stop(error);throw error}
    finally{openBusy=false;trimJobs()}
  }
  async function dispose() {
    if(disposePromise)return disposePromise;disposed=true;
    disposePromise=(async()=>{
      const active=[...processes];for(const process of active)process.stop();
      cache.clear();
      for(const dir of [...jobs])if(![...processes].some(p=>p.dir===dir))removeJob(dir);
      if(!active.length)return;
      let timeout;
      try {
        await Promise.race([Promise.all(active.map(p=>p.closed)),new Promise((_,reject)=>{
          timeout=setTimeout(()=>reject(fail('Native LichtFeld processes did not close after SIGKILL','LOCAL_LICHTFELD_STOP',503)),5000);
        })]);
      } finally {clearTimeout(timeout)}
    })();
    return disposePromise;
  }
  return {capabilities,describe,render,open,dispose};
}
