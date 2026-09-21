import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {EventEmitter} from 'node:events';
import {PassThrough} from 'node:stream';
import {pathToFileURL} from 'node:url';
import {PNG} from 'pngjs';
import {FRONTEND} from './reconstruction.mjs';
import {createArtifactVerifier} from './server-history.mjs';
import {createLocalLichtfeld} from './local-lichtfeld.mjs';

const {encodeImagesBin,encodeCamerasBin}=await import(pathToFileURL(path.join(FRONTEND,'test/colmap-fixture.mjs')));
const turn=()=>new Promise(resolve=>setImmediate(resolve));
const digest=b=>createHash('sha256').update(b).digest('hex');
function gaussian() {
  const names=['x','y','z','opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3','f_dc_0','f_dc_1','f_dc_2'];
  const header=Buffer.from('ply\nformat binary_little_endian 1.0\nelement vertex 1\n'+names.map(n=>'property float '+n+'\n').join('')+'end_header\n');
  const body=Buffer.alloc(names.length*4);body.writeFloatLE(1,names.indexOf('rot_0')*4);
  return Buffer.concat([header,body]);
}
function fixture(t,{behavior='success',platform='darwin'}={}) {
  const base=fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(),'local-lichtfeld-test-'))),work=path.join(base,'workspace'),root=path.join(base,'run'),dataset=path.join(base,'dataset'),bin=path.join(base,'Native Preview');
  for(const dir of [work,path.join(root,'artifacts'),path.join(dataset,'sparse','0')])fs.mkdirSync(dir,{recursive:true});
  fs.writeFileSync(bin,'fake executable\n',{mode:0o700});
  const ply=path.join(root,'artifacts','scene.ply');fs.writeFileSync(ply,gaussian());
  const splat={path:'scene.ply',bytes:fs.statSync(ply).size,sha256:digest(fs.readFileSync(ply))};
  const report={sourceDataset:dataset,finalGaussians:1,artifacts:[splat]};
  const f={base,work,root,dataset,bin,ply,splat,report,calls:[],validations:0,behavior,
    cameras:[{cameraId:3,modelId:1,width:4,height:3,params:[3,2.5,1.5,1]}],
    images:[{imageId:9,cameraId:3,name:'0001.png',qvec:[.5,.5,.5,.5],tvec:[3,-4,5]},
      {imageId:1,cameraId:3,name:'0002.png',qvec:[-1,0,0,0],tvec:[-1,2,-3]}],
  };
  f.sync=()=>{
    fs.writeFileSync(path.join(dataset,'sparse/0/cameras.bin'),encodeCamerasBin(f.cameras));
    fs.writeFileSync(path.join(dataset,'sparse/0/images.bin'),encodeImagesBin(f.images));
  };f.sync();
  const verify=createArtifactVerifier();
  f.validate=async id=>{
    f.validations++;assert.equal(id,'run-1');
    if(f.validationError)throw f.validationError;
    if(f.validationWait)await f.validationWait;
    verify(path.resolve(root,'artifacts',splat.path),splat);
    return {root,report,splat};
  };
  f.spawn=(binary,argv,options)=>{
    if(f.behavior==='throw')throw Object.assign(Error('spawn failed'),{code:'EACCES'});
    const child=new EventEmitter();child.pid=1000+f.calls.length;child.exitCode=null;child.signalCode=null;
    child.stdout=new PassThrough();child.stderr=new PassThrough();
    const arg=name=>argv[argv.indexOf(name)+1],width=Number(arg('--width')),height=Number(arg('--height'));
    const call={child,binary,argv,options,width,height,kills:[],camera:JSON.parse(fs.readFileSync(arg('--camera'),'utf8')),output:argv.includes('--render')?arg('--render'):undefined};
    call.exit=(code=0,signal=null)=>{
      if(child.exitCode!==null||child.signalCode!==null)return;
      child.exitCode=code;child.signalCode=signal;child.emit('exit',code,signal);
      child.stdout.end();child.stderr.end();child.emit('close',code,signal);
    };
    child.kill=signal=>{call.kills.push(signal);queueMicrotask(()=>call.exit(null,signal));return true};
    call.writePPM=(header=`P6\n${width} ${height}\n255\n`,pixels)=>{
      pixels ||= Buffer.from(Array.from({length:width*height*3},(_,i)=>[10,32,35,255,0,127][i%6]));
      fs.writeFileSync(call.output,Buffer.concat([Buffer.from(header),pixels]));
    };
    call.success=()=>{call.writePPM();call.exit()};
    f.calls.push(call);
    queueMicrotask(()=>{
      if(f.behavior==='error'){child.pid=undefined;child.emit('error',Object.assign(Error('missing'),{code:'ENOENT'}));return}
      child.emit('spawn');
      if(f.behavior==='success'&&call.output)call.success();
      else if(f.behavior==='exit')call.exit(7);
      else if(f.behavior==='no-output')call.exit();
      else if(typeof f.behavior==='function')f.behavior(call);
    });
    return child;
  };
  f.service=createLocalLichtfeld({workRoot:work,validatedTraining:f.validate,binaryPath:bin,platform,spawnImpl:f.spawn});
  t.after(async()=>{await f.service.dispose();await turn();fs.rmSync(base,{recursive:true,force:true})});
  return f;
}

test('capabilities, server-only binary selection, and describe camera names/IDs are path-free',async t=>{
  const f=fixture(t);
  assert.deepEqual(f.service.capabilities(),{available:true,reason:null,renderOnly:true,training:false});
  const d=await f.service.describe('run-1');
  assert.deepEqual(d,{capabilities:f.service.capabilities(),runId:'run-1',defaultImageName:'0001.png',cameras:[
    {name:'0001.png',imageId:9,cameraId:3,model:'PINHOLE',width:4,height:3},
    {name:'0002.png',imageId:1,cameraId:3,model:'PINHOLE',width:4,height:3},
  ]});
  assert.equal(f.calls.length,0);
  const env=process.env.SPLAT_STUDIO_LOCAL_LICHTFELD_BIN;process.env.SPLAT_STUDIO_LOCAL_LICHTFELD_BIN=f.bin;
  try {
    const service=createLocalLichtfeld({workRoot:f.work,validatedTraining:f.validate,platform:'linux',spawnImpl:()=>assert.fail('must not spawn')});
    assert.match(service.capabilities().reason,/macOS/);await service.dispose();
  } finally {if(env===undefined)delete process.env.SPLAT_STUDIO_LOCAL_LICHTFELD_BIN;else process.env.SPLAT_STUDIO_LOCAL_LICHTFELD_BIN=env}
});

test('unavailable platforms and missing/non-executable binaries still describe known cameras',async t=>{
  for(const state of ['linux','missing','mode','directory'])await t.test(state,async t=>{
    const f=fixture(t,{platform:state==='linux'?'linux':'darwin'});
    if(state==='missing')fs.unlinkSync(f.bin);
    if(state==='mode')fs.chmodSync(f.bin,0o600);
    if(state==='directory'){fs.unlinkSync(f.bin);fs.mkdirSync(f.bin)}
    const d=await f.service.describe('run-1');assert.equal(d.capabilities.available,false);assert.ok(d.capabilities.reason);assert.equal(d.cameras.length,2);
    await assert.rejects(f.service.render('run-1'),{code:'LOCAL_LICHTFELD_UNAVAILABLE'});
    await assert.rejects(f.service.open('run-1'),{code:'LOCAL_LICHTFELD_UNAVAILABLE'});
    assert.equal(f.calls.length,0);
  });
});

test('raw COLMAP wxyz/tvec produces column-major proper world-to-camera, bounded output, and exact GPU bytes',async t=>{
  const f=fixture(t);f.cameras[0]={cameraId:3,modelId:1,width:1600,height:900,params:[1200,1000,700,420]};f.sync();
  const before=fs.readFileSync(f.ply),out=await f.service.render('run-1'),call=f.calls[0];
  assert.deepEqual(call.camera,{width:1600,height:900,fx:1200,fy:1000,cx:700,cy:420,world_to_camera:[0,1,0,0,0,0,1,0,1,0,0,0,3,-4,5,1]});
  assert.deepEqual([out.width,out.height,out.imageName,out.cached],[960,540,'0001.png',false]);
  assert.equal(call.binary,f.bin);assert.equal(call.argv[0],f.ply);assert.equal(call.options.shell,false);
  assert.deepEqual(call.options.stdio,['ignore','pipe','pipe']);assert.ok(call.options.cwd.startsWith(path.join(f.work,'local-lichtfeld','job-')));
  assert.equal(fs.existsSync(call.output),false);
  const png=PNG.sync.read(fs.readFileSync(out.pngPath));assert.deepEqual([png.width,png.height],[960,540]);
  assert.deepEqual([...png.data.subarray(0,8)],[10,32,35,255,255,0,127,255]);
  assert.deepEqual(fs.readFileSync(f.ply),before);assert.deepEqual(fs.readdirSync(path.join(f.root,'artifacts')),['scene.ply']);
  const second=await f.service.render('run-1',{imageName:'0002.png'});
  assert.equal(second.imageName,'0002.png');assert.deepEqual(f.calls[1].camera.world_to_camera.map(v=>v||0),[1,0,0,0,0,1,0,0,0,0,1,0,-1,2,-3,1]);
});

test('SIMPLE_PINHOLE and portrait aspect ratios preserve native calibration and bounded dimensions',async t=>{
  const f=fixture(t);f.cameras[0]={cameraId:3,modelId:0,width:900,height:1600,params:[1100,420,760]};f.sync();
  const out=await f.service.render('run-1');assert.deepEqual([out.width,out.height],[405,720]);
  assert.deepEqual([f.calls[0].camera.fx,f.calls[0].camera.fy,f.calls[0].camera.cx,f.calls[0].camera.cy],[1100,1100,420,760]);
});

test('refuses distortion, broken calibration, non-unit/nonfinite poses, and ambiguous identities',async t=>{
  const mutations=[
    ['distortion',f=>Object.assign(f.cameras[0],{modelId:2,params:[3,2,1,0]}),/distortion/],
    ['zero focal',f=>f.cameras[0].params[0]=0,/intrinsics/],
    ['negative focal',f=>f.cameras[0].params[1]=-1,/intrinsics/],
    ['nan focal',f=>f.cameras[0].params[0]=NaN,/intrinsics/],
    ['absurd focal',f=>f.cameras[0].params[0]=1e30,/intrinsics/],
    ['bad center',f=>f.cameras[0].params[2]=20,/intrinsics/],
    ['zero dimensions',f=>f.cameras[0].width=0,/intrinsics/],
    ['zero quaternion',f=>f.images[0].qvec=[0,0,0,0],/normalized/],
    ['nonunit quaternion',f=>f.images[0].qvec=[2,0,0,0],/normalized/],
    ['nan quaternion',f=>f.images[0].qvec=[NaN,0,0,0],/finite/],
    ['inf translation',f=>f.images[0].tvec=[0,Infinity,0],/finite/],
    ['missing calibration',f=>f.images[0].cameraId=100,/missing/],
    ['duplicate name',f=>f.images[1].name=f.images[0].name,/Duplicate/],
    ['duplicate image id',f=>f.images[1].imageId=f.images[0].imageId,/Duplicate/],
    ['duplicate camera id',f=>f.cameras.push({...f.cameras[0]}),/Duplicate/],
    ['path image',f=>f.images[0].name='../source.png',/image name/],
    ['empty model',f=>f.images=[],/nonempty/],
  ];
  for(const [name,mutate,expected]of mutations)await t.test(name,async t=>{
    const f=fixture(t);mutate(f);f.sync();
    await assert.rejects(f.service.render('run-1'),expected);await assert.rejects(f.service.open('run-1'),expected);
    const d=await f.service.describe('run-1');assert.equal(d.capabilities.available,false);assert.match(d.capabilities.reason,expected);assert.equal(f.calls.length,0);
  });
});

test('malformed/trailing COLMAP binaries refuse instead of using prior metadata',async t=>{
  const f=fixture(t);fs.appendFileSync(path.join(f.dataset,'sparse/0/images.bin'),Buffer.from([0]));
  await assert.rejects(f.service.render('run-1'),/Trailing/);
  f.sync();fs.truncateSync(path.join(f.dataset,'sparse/0/cameras.bin'),10);
  await assert.rejects(f.service.render('run-1'),/truncated/);assert.equal(f.calls.length,0);
});

test('exact image selection and client options reject filesystem paths, unknown names, and command overrides',async t=>{
  const f=fixture(t);
  for(const imageName of ['',null,1,'0002.PNG','absent.png','../scene.ply','/tmp/a','x\\y','a/../0002.png'])await assert.rejects(f.service.render('run-1',{imageName}),/imageName/);
  for(const option of [{binaryPath:f.bin},{camera:'/tmp/camera.json'},{output:'/tmp/frame.png'},{width:4096},{signal:{}},null])await assert.rejects(f.service.render('run-1',option));
  await assert.rejects(f.service.render('../run-1'),/run id/);assert.equal(f.calls.length,0);
});

test('realpath ownership rejects traversal, absolute PLY, escaped artifacts symlinks, and sparse symlinks',async t=>{
  for(const state of ['traversal','absolute','ply-symlink','artifacts-symlink','sparse-symlink','output-symlink'])await t.test(state,async t=>{
    const f=fixture(t),outside=path.join(f.base,'outside');fs.mkdirSync(outside);fs.copyFileSync(f.ply,path.join(outside,'scene.ply'));
    if(state==='traversal'){fs.copyFileSync(f.ply,path.join(f.root,'scene.ply'));f.splat.path='../scene.ply'}
    if(state==='absolute')f.splat.path=path.join(outside,'scene.ply');
    if(state==='ply-symlink'){fs.unlinkSync(f.ply);fs.symlinkSync(path.join(outside,'scene.ply'),f.ply)}
    if(state==='artifacts-symlink'){fs.rmSync(path.join(f.root,'artifacts'),{recursive:true});fs.symlinkSync(outside,path.join(f.root,'artifacts'))}
    if(state==='sparse-symlink'){
      const file=path.join(f.dataset,'sparse/0/images.bin');fs.copyFileSync(file,path.join(outside,'images.bin'));fs.unlinkSync(file);fs.symlinkSync(path.join(outside,'images.bin'),file);
    }
    if(state==='output-symlink')fs.symlinkSync(outside,path.join(f.work,'local-lichtfeld'));
    await assert.rejects(f.service.render('run-1'),/path|escapes|owned/);assert.equal(f.calls.length,0);
    assert.deepEqual(fs.readFileSync(path.join(outside,'scene.ply')),gaussian());
  });
});

test('cache revalidates capture/PLY proof; signatures invalidate camera, binary, and output rewrites',async t=>{
  const f=fixture(t),first=await f.service.render('run-1');assert.equal(f.validations,2);
  const cached=await f.service.render('run-1');assert.equal(cached.cached,true);assert.equal(cached.pngPath,first.pngPath);assert.equal(f.validations,3);assert.equal(f.calls.length,1);
  f.images[0].tvec[0]++;f.sync();assert.equal((await f.service.render('run-1')).cached,false);assert.equal(f.calls.length,2);
  const st=fs.statSync(f.bin);fs.writeFileSync(f.bin,'fake Executable\n');fs.utimesSync(f.bin,st.atime,st.mtime);
  assert.equal((await f.service.render('run-1')).cached,false);assert.equal(f.calls.length,3);
  const third=await f.service.render('run-1');fs.writeFileSync(third.pngPath,Buffer.from('bad'));
  assert.equal((await f.service.render('run-1')).cached,false);assert.equal(f.calls.length,4);
  f.validationError=Error('Capture bytes changed');await assert.rejects(f.service.render('run-1'),/Capture bytes changed/);
  await assert.rejects(f.service.open('run-1'),/Capture bytes changed/);assert.equal(f.calls.length,4);
  f.validationError=null;const bytes=fs.readFileSync(f.ply);bytes[bytes.length-1]=1;fs.writeFileSync(f.ply,bytes);
  await assert.rejects(f.service.render('run-1'),/SHA256/);assert.equal(f.calls.length,4);
  f.splat.sha256=digest(bytes);assert.equal((await f.service.render('run-1')).cached,false);assert.equal(f.calls.length,5);
});

test('changes during native readback never publish or cache a PNG',async t=>{
  for(const what of ['camera','binary','validation'])await t.test(what,async t=>{
    const f=fixture(t,{behavior:'pending'}),pending=f.service.render('run-1');await turn();
    if(what==='camera'){f.images[0].tvec[0]++;f.sync()}
    if(what==='binary')fs.appendFileSync(f.bin,'changed');
    if(what==='validation')f.validationError=Error('Capture changed during render');
    f.calls[0].success();await assert.rejects(pending,/changed/i);
    assert.equal(fs.existsSync(path.join(f.calls[0].options.cwd,'frame.png')),false);
  });
});

test('output PPM must exist, be regular and owned, have exact requested dimensions and exact P6 raster',async t=>{
  const cases=[
    ['absent',()=>{},/ENOENT/],
    ['wrong magic',c=>c.writePPM(`P3\n${c.width} ${c.height}\n255\n`),/P6/],
    ['wrong dimensions',c=>c.writePPM('P6\n2 2\n255\n'),/dimensions/],
    ['16 bit',c=>c.writePPM(`P6\n${c.width} ${c.height}\n65535\n`),/8-bit/],
    ['short raster',c=>c.writePPM(undefined,Buffer.alloc(c.width*c.height*3-1)),/raster|artifact/],
    ['long raster',c=>c.writePPM(undefined,Buffer.alloc(c.width*c.height*3+1)),/raster/],
    ['oversized',c=>c.writePPM(undefined,Buffer.alloc(8192)),/artifact/],
    ['symlink',(c,f)=>fs.symlinkSync(f.ply,c.output),/artifact/],
    ['hardlink',(c,f)=>fs.linkSync(f.ply,c.output),/artifact/],
    ['directory',c=>fs.mkdirSync(c.output),/artifact/],
  ];
  for(const [name,write,expected]of cases)await t.test(name,async t=>{
    const f=fixture(t,{behavior:'pending'}),pending=f.service.render('run-1');await turn();
    write(f.calls[0],f);f.calls[0].exit();await assert.rejects(pending,expected);
    assert.equal(fs.existsSync(path.join(f.calls[0].options.cwd,'frame.png')),false);
    f.behavior='success';assert.equal((await f.service.render('run-1')).cached,false);
  });
});

test('P6 comments and CRLF are accepted without eating whitespace-valued first pixels',async t=>{
  const f=fixture(t,{behavior:c=>{c.writePPM(`P6\r\n# Native GPU readback\r\n${c.width} ${c.height}\r\n255\r\n`);c.exit()}});
  const png=PNG.sync.read(fs.readFileSync((await f.service.render('run-1')).pngPath));assert.deepEqual([...png.data.subarray(0,4)],[10,32,35,255]);
});

test('spawn errors and nonzero exits are meaningful and release the render reservation',async t=>{
  for(const behavior of ['throw','error','exit'])await t.test(behavior,async t=>{
    const f=fixture(t,{behavior});await assert.rejects(f.service.render('run-1'),/EACCES|ENOENT|code 7/);
    f.behavior='success';assert.equal((await f.service.render('run-1')).cached,false);
  });
});

test('render concurrency is one, timeout kills the subprocess, and logs are byte bounded',async t=>{
  t.mock.timers.enable({apis:['setTimeout']});
  const f=fixture(t,{behavior:'pending'}),pending=f.service.render('run-1');await turn();
  await assert.rejects(f.service.render('run-1'),{code:'LOCAL_LICHTFELD_BUSY',statusCode:409});assert.equal(f.calls.length,1);
  f.calls[0].child.stdout.write(Buffer.alloc(2*1024*1024,65));assert.equal(fs.statSync(path.join(f.calls[0].options.cwd,'native.log')).size,1024*1024);
  const rejected=assert.rejects(pending,{code:'LOCAL_LICHTFELD_TIMEOUT',statusCode:504});
  t.mock.timers.tick(45_000);await rejected;await turn();assert.deepEqual(f.calls[0].kills,['SIGKILL']);
  f.behavior='success';assert.equal((await f.service.render('run-1')).cached,false);
});

test('AbortSignal cancels before validation, during validation, and during rendering; no PNG is published',async t=>{
  for(const when of ['before','validation','render'])await t.test(when,async t=>{
    const f=fixture(t,{behavior:'pending'}),controller=new AbortController();let release;
    if(when==='before')controller.abort();
    if(when==='validation')f.validationWait=new Promise(resolve=>{release=resolve});
    const pending=f.service.render('run-1',{signal:controller.signal}),rejected=assert.rejects(pending,{code:'LOCAL_LICHTFELD_CANCELLED',statusCode:499});
    await turn();controller.abort();release?.();await rejected;await turn();
    assert.equal(f.calls.length,when==='render'?1:0);
    if(f.calls.length){assert.deepEqual(f.calls[0].kills,['SIGKILL']);assert.equal(fs.existsSync(path.join(f.calls[0].options.cwd,'frame.png')),false)}
  });
});

test('open uses the recorded camera, bounds windows to one, and disposes only its own child',async t=>{
  t.mock.timers.enable({apis:['setTimeout']});
  const f=fixture(t,{behavior:'pending'}),pending=f.service.open('run-1',{imageName:'0002.png'});await turn();
  assert.equal(f.calls[0].argv.includes('--render'),false);assert.deepEqual([f.calls[0].width,f.calls[0].height],[1024,768]);
  assert.deepEqual(f.calls[0].camera.world_to_camera.slice(12),[-1,2,-3,1]);
  await assert.rejects(f.service.open('run-1'),{code:'LOCAL_LICHTFELD_WINDOW_BUSY'});
  f.calls[0].child.stdout.write('LFS_PREVIEW_READY\n');assert.deepEqual(await pending,{status:'opened',runId:'run-1',imageName:'0002.png',renderOnly:true});
  await assert.rejects(f.service.open('run-1'),{code:'LOCAL_LICHTFELD_WINDOW_BUSY'});assert.equal(f.validations,2);
  await f.service.dispose();await turn();assert.deepEqual(f.calls[0].kills,['SIGKILL']);assert.equal(f.service.capabilities().available,false);
  assert.deepEqual(fs.readdirSync(path.join(f.work,'local-lichtfeld')),[]);
  await assert.rejects(f.service.render('run-1'),{code:'LOCAL_LICHTFELD_DISPOSED'});await f.service.dispose();
});

test('open detects immediate clean/error exits and allows replacement only after the prior window exits',async t=>{
  t.mock.timers.enable({apis:['setTimeout']});
  const f=fixture(t,{behavior:'no-output'});await assert.rejects(f.service.open('run-1'),{code:'LOCAL_LICHTFELD_EXIT'});
  f.behavior='exit';await assert.rejects(f.service.open('run-1'),{code:'LOCAL_LICHTFELD_EXIT'});
  f.behavior='error';await assert.rejects(f.service.open('run-1'),{code:'LOCAL_LICHTFELD_PROCESS'});
  f.behavior='pending';const first=f.service.open('run-1');await turn();f.calls.at(-1).child.stdout.write('LFS_PREVIEW_READY\n');await first;
  f.calls.at(-1).exit();const second=f.service.open('run-1');await turn();f.calls.at(-1).child.stdout.write('LFS_PREVIEW_READY\n');await second;
});

test('open requires the exact stdout GPU readiness line, handles split lines, and bounds retained log bytes',async t=>{
  t.mock.timers.enable({apis:['setTimeout']});
  const f=fixture(t,{behavior:'pending'});let opened=false;
  const pending=f.service.open('run-1');pending.then(()=>{opened=true});await turn();
  const {child}=f.calls[0];
  child.stderr.write('LFS_PREVIEW_READY\n');
  child.stdout.write('prefix LFS_PREVIEW_READY\nLFS_PREVIEW_READY suffix\n');
  child.stdout.write(Buffer.alloc(2*1024*1024,120));child.stdout.write('LFS_PREVIEW_READY\n');
  t.mock.timers.tick(44_000);await turn();assert.equal(opened,false);assert.deepEqual(f.calls[0].kills,[]);
  child.stdout.write('LFS_PRE');await turn();assert.equal(opened,false);
  child.stdout.write('VIEW_READY\r');await turn();assert.equal(opened,false);
  child.stdout.write('\n');assert.equal((await pending).status,'opened');
  assert.equal(fs.statSync(path.join(f.calls[0].options.cwd,'native.log')).size,1024*1024);
  t.mock.timers.tick(45_000);assert.deepEqual(f.calls[0].kills,[]);
});

test('a live process or failed-load dialog without GPU readiness times out and is killed',async t=>{
  t.mock.timers.enable({apis:['setTimeout']});
  const f=fixture(t,{behavior:'pending'}),pending=f.service.open('run-1');await turn();
  f.calls[0].child.stdout.write('Showing load error dialog\nLFS_PREVIEW_READY');
  const rejected=assert.rejects(pending,{code:'LOCAL_LICHTFELD_TIMEOUT',statusCode:504});
  t.mock.timers.tick(45_000);await rejected;await turn();assert.deepEqual(f.calls[0].kills,['SIGKILL']);
});

test('exit immediately after the readiness line cannot succeed even before stdio closes',async t=>{
  const f=fixture(t,{behavior:'pending'}),pending=f.service.open('run-1');await turn();
  const call=f.calls[0];call.child.stdout.write('LFS_PREVIEW_READY\n');
  call.child.exitCode=7;call.child.emit('exit',7,null);
  await assert.rejects(pending,{code:'LOCAL_LICHTFELD_EXIT'});
  call.child.stdout.end();call.child.stderr.end();call.child.emit('close',7,null);
});

test('dispose waits for its child close before resolving',async t=>{
  const f=fixture(t,{behavior:'pending'}),opening=f.service.open('run-1');await turn();
  const call=f.calls[0];call.child.stdout.write('LFS_PREVIEW_READY\n');await opening;
  call.child.kill=signal=>{call.kills.push(signal);return true};let stopped=false;
  const disposing=f.service.dispose().then(()=>{stopped=true});await turn();
  assert.equal(stopped,false);assert.deepEqual(call.kills,['SIGKILL']);
  call.exit(null,'SIGKILL');await disposing;assert.equal(stopped,true);
  assert.deepEqual(fs.readdirSync(path.join(f.work,'local-lichtfeld')),[]);
});

test('dispose during rendering kills the active child and denies all later operations',async t=>{
  const f=fixture(t,{behavior:'pending'}),pending=f.service.render('run-1');await turn();
  const rejected=assert.rejects(pending,{code:'LOCAL_LICHTFELD_CANCELLED'});await f.service.dispose();await rejected;await turn();
  assert.deepEqual(f.calls[0].kills,['SIGKILL']);assert.deepEqual(fs.readdirSync(path.join(f.work,'local-lichtfeld')),[]);
  const d=await f.service.describe('run-1');assert.equal(d.capabilities.available,false);assert.match(d.capabilities.reason,/disposed/);
});

test('output cache and retained diagnostics are bounded to eight job directories and cleared on disposal',async t=>{
  const f=fixture(t);let oldest;
  for(let i=0;i<11;i++){
    f.images[0].tvec[0]=i;f.sync();const out=await f.service.render('run-1');oldest ||= out.pngPath;
    assert.ok(fs.readdirSync(path.join(f.work,'local-lichtfeld')).length<=8);
  }
  assert.equal(fs.existsSync(oldest),false);assert.equal((await f.service.render('run-1')).cached,true);
  await f.service.dispose();assert.deepEqual(fs.readdirSync(path.join(f.work,'local-lichtfeld')),[]);
});
