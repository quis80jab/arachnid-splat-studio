import test from 'node:test';
import assert from 'node:assert/strict';
import {APPEARANCE_KEY,APPEARANCE_DEFAULTS,normalizeAppearance,readAppearance,writeAppearance} from './appearance.js';

test('untrusted saved preferences cannot shrink text out of range or add unrelated state',()=>{
  assert.deepEqual(normalizeAppearance({textSize:1,browserSize:Infinity,density:'bad',wrapNames:'false',source:'private'}),
    {...APPEARANCE_DEFAULTS,textSize:12});
  assert.equal(normalizeAppearance({textSize:99,browserSize:100}).textSize,18);
  assert.equal(normalizeAppearance({browserSize:100}).browserSize,20);
  assert.equal(normalizeAppearance({textSize:14.7}).textSize,15);
});
test('malformed or unavailable browser storage leaves usable defaults',()=>{
  for(const storage of [null,{getItem(){throw Error('blocked')}},{getItem(){return '{bad'}}]) {
    assert.deepEqual(readAppearance(storage),APPEARANCE_DEFAULTS);
  }
  assert.equal(writeAppearance(null,{}),false);
});
test('interface and browser choices persist independently, including compact and no wrap',()=>{
  const values=new Map(),storage={getItem:key=>values.get(key),setItem:(key,value)=>values.set(key,value)};
  const preference={textSize:16,browserSize:20,density:'compact',wrapNames:false};
  assert.equal(writeAppearance(storage,preference),true);
  assert.deepEqual(readAppearance(storage),preference);
  assert.deepEqual([...values.keys()],[APPEARANCE_KEY]);
  writeAppearance(storage,APPEARANCE_DEFAULTS);
  assert.deepEqual(readAppearance(storage),APPEARANCE_DEFAULTS);
});
