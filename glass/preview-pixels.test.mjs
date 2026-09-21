import test from 'node:test';
import assert from 'node:assert/strict';
import {decodePreviewPixels} from './preview-pixels.js';

test('BGRA swaps red/blue, preserves alpha and never mutates source bytes',()=>{
  const source=Uint8Array.from([30,20,10,255,90,80,70,0]),original=source.slice();
  assert.deepEqual([...decodePreviewPixels({width:2,height:1,encoding:'bgra8'},source)],[10,20,30,255,70,80,90,0]);
  assert.deepEqual(source,original);
});
test('RGBA preserves native channel order and partial alpha',()=>{
  const source=Uint8Array.from([1,2,3,17,4,5,6,128]);
  assert.deepEqual([...decodePreviewPixels({width:2,height:1,encoding:'rgba8'},source)],[1,2,3,17,4,5,6,128]);
});
for(const encoding of ['bgra8','rgba8'])test(`${encoding} honors padded rows and a nonzero input buffer offset`,()=>{
  const buffer=Uint8Array.from([222,222,3,2,1,255,6,5,4,127,199,198,197,9,8,7,64,12,11,10,0,223]);
  const bytes=buffer.subarray(2,-1),original=buffer.slice();
  const expected=encoding==='bgra8'?[1,2,3,255,4,5,6,127,7,8,9,64,10,11,12,0]:[3,2,1,255,6,5,4,127,9,8,7,64,12,11,10,0];
  assert.deepEqual([...decodePreviewPixels({width:2,height:2,encoding,step:11},bytes)],expected);
  assert.deepEqual(buffer,original);
  assert.throws(()=>decodePreviewPixels({width:2,height:2,encoding,step:11},bytes.subarray(0,-1)),/Incomplete image pixels/);
});
test('RGB, BGR and mono preserve their existing color and opaque-alpha behavior',()=>{
  for(const encoding of ['rgb8','bgr8']){
    const output=decodePreviewPixels({width:1,height:2,encoding,step:4},Uint8Array.from([1,2,3,200,4,5,6]));
    assert.deepEqual([...output],encoding==='rgb8'?[1,2,3,255,4,5,6,255]:[3,2,1,255,6,5,4,255]);
  }
  assert.deepEqual([...decodePreviewPixels({width:1,height:2,encoding:'mono8',step:2},Uint8Array.from([9,200,19]))],[9,9,9,255,19,19,19,255]);
});
test('short packed or padded frames refuse before producing black fabricated pixels',()=>{
  for(const encoding of ['rgb8','bgr8','rgba8','bgra8','mono8']){
    const channels=encoding==='mono8'?1:encoding.includes('a')?4:3,row=2*channels;
    for(const step of [row,row+3]){
      const required=step+row;
      assert.throws(()=>decodePreviewPixels({width:2,height:2,encoding,step},new Uint8Array(required-1)),/Incomplete image pixels/);
      assert.equal(decodePreviewPixels({width:2,height:2,encoding,step},new Uint8Array(required)).length,16);
    }
  }
});
test('invalid dimensions and row strides are refused explicitly',()=>{
  const frame={width:2,height:2,encoding:'bgra8'},bytes=new Uint8Array(64);
  for(const step of [0,-1,7,8.5,NaN,Infinity,'8'])assert.throws(()=>decodePreviewPixels({...frame,step},bytes),/row stride/);
  for(const value of [0,-1,1.5,NaN,Infinity,'2',Number.MAX_SAFE_INTEGER]){
    assert.throws(()=>decodePreviewPixels({...frame,width:value},bytes),/dimensions/);
    assert.throws(()=>decodePreviewPixels({...frame,height:value},bytes),/dimensions/);
  }
  assert.throws(()=>decodePreviewPixels({...frame,step:Number.MAX_SAFE_INTEGER},bytes),/Incomplete/);
});
test('unknown encodings and non-byte input cannot silently appear decoded',()=>{
  assert.throws(()=>decodePreviewPixels({width:1,height:1,encoding:'8UC4'},new Uint8Array(4)),/Unsupported image encoding/);
  assert.throws(()=>decodePreviewPixels({width:1,height:1,encoding:'rgba8'},[1,2,3,255]),/Incomplete image pixels/);
});
