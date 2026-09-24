import test from 'node:test';
import assert from 'node:assert/strict';
import {depthRamp,depthColor,robustDepthRange,reportDepthRange,clearDepthRange,sharedDepthRange,lockDepthRange,resetDepthRangeForTests,depthValuesFromMessage,parseNpy,niceTicks,pointCloudDepthOptions,DEPTH_COLORMAP} from './depth-colormap.js';

test('one colormap: near is red, far is blue, invalid is not a depth colour',()=>{
  assert.equal(DEPTH_COLORMAP,'turbo');
  const [nr,,nb]=depthRamp(0),[fr,,fb]=depthRamp(1);assert.ok(nr>nb,'near is warm');assert.ok(fb>fr,'far is cool');
  assert.deepEqual(depthColor(0,{near:1,far:2}),depthColor(Number.NaN,{near:1,far:2}));
});

test('the same distance gets the same colour in the sensor and Depth Anything views (shared metre range)',()=>{
  resetDepthRangeForTests();
  reportDepthRange('sensor',{near:.5,far:4});reportDepthRange('depth-anything',{near:.8,far:6});
  const r=sharedDepthRange();assert.deepEqual([r.near,r.far],[.5,6],'auto range is the union of the compared views');
  assert.deepEqual(depthColor(2.5,r),depthColor(2.5,sharedDepthRange()));
  assert.notDeepEqual(depthColor(2.5,{near:.5,far:4}),depthColor(2.5,{near:.8,far:6}),'independent ranges would disagree — which is the bug being fixed');
  clearDepthRange('depth-anything');assert.deepEqual([sharedDepthRange().near,sharedDepthRange().far],[.5,4],'a cleared view no longer stretches the range');
});

test('manual lock overrides the auto range and validates metres',()=>{
  resetDepthRangeForTests();reportDepthRange('a',{near:1,far:2});
  lockDepthRange(true,{near:.3,far:8});assert.deepEqual(sharedDepthRange(),{near:.3,far:8,locked:true,views:1});
  assert.throws(()=>lockDepthRange(true,{near:5,far:1}),/near < far/);
  lockDepthRange(false);assert.equal(sharedDepthRange().locked,false);
  const pc=pointCloudDepthOptions();assert.equal(typeof pc.depthRamp,'function');assert.equal(pc.near,1);assert.match(pc.colorKey,/^turbo:/);
  resetDepthRangeForTests();
});

test('robust range ignores invalid pixels and outliers',()=>{
  const v=new Float32Array(1000);for(let i=0;i<1000;i++)v[i]=i%10===0?0:1+i/1000;v[5]=500;
  const r=robustDepthRange(v);assert.ok(r.near>=1&&r.near<1.1);assert.ok(r.far<2.1);
  assert.equal(robustDepthRange(new Float32Array(4)),null);
});

test('decode: 16UC1 is millimetres (REP-118), explicit depth_scale_m wins, 65535 is invalid; 32FC1 relative is labelled',()=>{
  const u16=new Uint8Array(new Uint16Array([1000,0,65535,2500]).buffer);
  const mm=depthValuesFromMessage({width:2,height:2,encoding:'16UC1'},u16);assert.equal(mm.metric,true);assert.deepEqual([...mm.values],[1,0,0,2.5]);
  const scaled=depthValuesFromMessage({width:2,height:2,encoding:'mono16',depth_scale_m:.0002},u16);assert.ok(Math.abs(scaled.values[0]-.2)<1e-6);
  const f=new Uint8Array(new Float32Array([1.5,Number.NaN,-1,3]).buffer);
  const metres=depthValuesFromMessage({width:2,height:2,encoding:'32FC1'},f);assert.equal(metres.metric,true);assert.deepEqual([...metres.values],[1.5,0,0,3]);
  const rel=depthValuesFromMessage({width:2,height:2,encoding:'32FC1',units:'relative'},f);assert.equal(rel.metric,false);assert.match(rel.note,/not metres/);
});

test('npy reader handles float32 C-order depth arrays',()=>{
  const header="{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }";const pad=64-((10+header.length+1)%64);
  const h=header+' '.repeat(pad)+'\n',buf=new Uint8Array(10+h.length+24);buf.set([0x93,...Buffer.from('NUMPY'),1,0]);new DataView(buf.buffer).setUint16(8,h.length,true);buf.set(Buffer.from(h),10);
  new Float32Array(buf.buffer,10+h.length,6).set([1,2,3,0,-1,6]);
  const n=parseNpy(buf.buffer);assert.equal(n.width,3);assert.equal(n.height,2);assert.deepEqual([...n.values],[1,2,3,0,0,6]);
});

test('legend ticks are round metre values inside the range',()=>{
  assert.deepEqual(niceTicks(.31,5.8),[2,4]);assert.deepEqual(niceTicks(.31,5.8,5),[1,2,3,4,5]);for(const t of niceTicks(.2,1.4))assert.ok(t>=.2&&t<=1.4);
});
