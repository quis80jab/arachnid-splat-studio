import test from 'node:test';
import assert from 'node:assert/strict';
import {colmapViewerCamera,pickViewerImage,adaptViewerTemplate} from './lichtfeld-viewer.mjs';
import {formatCaptureClock} from './depth-review-ui.js';
import {orderTrainingRuns} from './lichtfeld-review-ui.js';

test('viewer applies the same 180-degree Z transform to a real camera and gaze',()=>{
  const view=colmapViewerCamera({qvec:[1,0,0,0],tvec:[-2,-3,-4]},
    {model:'PINHOLE',width:640,height:480,params:[400,240,320,240]},[{xyz:[2,3,10]}]);
  assert.deepEqual(view.position,[-2,-3,4]);assert.deepEqual(view.target,[-2,-3,10]);
  assert.equal(view.fov,90);
});
test('rotated COLMAP camera looks along world forward, excluding points behind it',()=>{
  const s=Math.sqrt(.5),view=colmapViewerCamera({qvec:[s,0,s,0],tvec:[0,0,0]},
    {model:'SIMPLE_RADIAL',width:640,height:480,params:[400,320,240,0]},
    [{xyz:[-5,0,0]},{xyz:[100,0,0]}]);
  assert.ok(Math.abs(view.target[0]-5)<1e-9);assert.ok(Math.abs(view.target[2])<1e-9);
});
test('unknown and device clocks never become a fabricated UTC calendar date',()=>{
  assert.equal(formatCaptureClock('123456789',undefined),'unknown recorder clock · 123456789 ns');
  assert.equal(formatCaptureClock('0','Hardware Clock'),'Hardware Clock · 0 ns');
  assert.equal(formatCaptureClock('1700000000000000123','UTC'),'2023-11-14T22:13:20.000Z');
  assert.equal(formatCaptureClock('bad','UTC'),'invalid recorded timestamp');
  assert.equal(formatCaptureClock(null,'UTC'),'');
});
test('a short unevaluated diagnostic does not replace the evaluated splat by default',()=>{
  const evaluated={id:'baseline',requestedIterations:7000,evaluations:[{iteration:7000}]};
  const smoke={id:'new-smoke',requestedIterations:1000,evaluations:[]};
  assert.deepEqual(orderTrainingRuns([smoke,evaluated]),[evaluated,smoke]);
});
test('a diagnostic camera must be an exact member of the trained COLMAP model',()=>{
  const images=[{name:'0001.png'},{name:'0002.png'}];
  assert.equal(pickViewerImage(images,'0002.png'),images[1]);
  assert.equal(pickViewerImage(images),images[0]);
  assert.throws(()=>pickViewerImage(images,'../other.png'),/not in the trained model/);
});
test('explicit ARKit world keeps camera and gaze Y-up without altering the source pose',()=>{
  const image={qvec:[1,0,0,0],tvec:[-2,-3,-4]};
  const view=colmapViewerCamera(image,{model:'PINHOLE',width:640,height:480,params:[400,240,320,240]},[{xyz:[2,3,10]}],{coordinateFrame:'arkit_world'});
  assert.deepEqual(view.position,[2,3,4]);assert.deepEqual(view.target,[2,3,10]);
  assert.deepEqual(image.tvec,[-2,-3,-4]);
});
test('ARKit adapter changes display rotation before viewer computes bounds; default remains unchanged',async()=>{
  const anchor='const viewer = await main(appElement.app, cameraElement.entity, settingsJson, config);';
  const script=adaptViewerTemplate(anchor);
  const execute=new (Object.getPrototypeOf(async function(){}).constructor)('appElement','cameraElement','settingsJson','config','main',script);
  for(const coordinateFrame of ['arkit_world','lichtfeld-default']){
    let onInsert=()=>{},rotation=[0,0,180],rotationAtBounds;
    const appElement={app:{root:{on:(name,fn)=>{assert.equal(name,'childinsert');onInsert=fn}}}};
    await execute(appElement,{entity:{}},{arachnid:{coordinateFrame}},{},()=>{
      onInsert({name:'light',setLocalEulerAngles:()=>assert.fail('unrelated entity changed')});
      onInsert({name:'gsplat',setLocalEulerAngles:(...angles)=>rotation=angles});
      rotationAtBounds=[...rotation];
    });
    assert.deepEqual(rotationAtBounds,coordinateFrame==='arkit_world'?[0,0,0]:[0,0,180]);
  }
  assert.throws(()=>adaptViewerTemplate('changed upstream template'),/needs review/);
  assert.throws(()=>adaptViewerTemplate(anchor+anchor),/needs review/);
});
test('embedded viewer publishes readiness only from the renderer first-frame hook',async()=>{
  const anchor='const viewer = await main(appElement.app, cameraElement.entity, settingsJson, config);';
  const execute=new (Object.getPrototypeOf(async function(){}).constructor)('appElement','cameraElement','settingsJson','config','main','window','location',adaptViewerTemplate(anchor));
  const messages=[],listeners={},window={parent:{postMessage:(data,origin)=>messages.push({data,origin})},addEventListener:(type,fn)=>listeners[type]=fn};
  await execute({app:{}},{entity:{}},{},{contentUrl:'/api/lichtfeld/runs/tank/scene.ply'},()=>({}),window,{origin:'http://127.0.0.1:8798'});
  assert.equal(messages.length,0);window.firstFrame();assert.equal(messages[0].data.state,'rendered');assert.equal(messages[0].origin,'http://127.0.0.1:8798');
  listeners.unhandledrejection({reason:Error('bad PLY')});assert.equal(messages[1].data.state,'error');assert.equal(messages[1].data.message,'bad PLY');
});
test('settings failure before renderer initialization reaches the containing rail',()=>{
  const html=adaptViewerTemplate('<head></head>const viewer = await main(appElement.app, cameraElement.entity, settingsJson, config);');
  const bootstrap=html.match(/<script>([\s\S]*?)<\/script>/)[1],messages=[],listeners={};
  const window={parent:{postMessage:(data,origin)=>messages.push({data,origin})},addEventListener:(event,fn)=>listeners[event]=fn};
  new Function('window','location',bootstrap)(window,{href:'http://127.0.0.1:8798/splat-viewer/?content=local.ply',origin:'http://127.0.0.1:8798'});
  listeners.unhandledrejection({reason:Error('settings JSON failed')});
  assert.equal(messages[0].data.state,'error');assert.equal(messages[0].data.message,'settings JSON failed');
  assert.equal(messages[0].origin,'http://127.0.0.1:8798');
});
