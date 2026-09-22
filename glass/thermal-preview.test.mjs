import test from 'node:test';
import assert from 'node:assert/strict';
import {INFERNO, paletteColour, lumaOf, thermalStats, falseColour, thermalCaption} from './thermal-preview.js';
import {thermalSidecarNote} from './thermal-ui.js';

const rgbaFromLuma = values => Uint8ClampedArray.from(values.flatMap(v => [v, v, v, 255]));

test('luma of zero-chroma pixels is the recorded intensity; stats report the honest range', () => {
  const luma = lumaOf(rgbaFromLuma([1, 50, 98, 98]), 2, 2);
  assert.deepEqual([...luma], [1, 50, 98, 98]);
  const stats = thermalStats(luma);
  assert.equal(stats.min, 1); assert.equal(stats.max, 98); assert.equal(stats.pixels, 4); assert.ok(Math.abs(stats.mean - 61.75) < 1e-9);
  assert.equal(stats.histogram[98], 2);
  assert.throws(() => lumaOf(new Uint8ClampedArray(3), 2, 2), /Incomplete/);
  assert.throws(() => thermalStats(new Uint8Array(0)), /no pixels/);
});

test('false colour stretches the frame range through inferno by default and honours fixed ranges', () => {
  const luma = Uint8Array.from([1, 50, 98, 98]);
  const auto = falseColour(luma);
  assert.deepEqual([auto.lo, auto.hi, auto.palette], [1, 98, 'inferno']);
  assert.deepEqual([...auto.rgba.subarray(0, 4)], [...INFERNO[0], 255], 'frame minimum maps to the palette floor');
  assert.deepEqual([...auto.rgba.subarray(8, 12)], [...INFERNO.at(-1), 255], 'frame maximum maps to the palette ceiling');
  assert.deepEqual([...auto.rgba.subarray(8, 12)], [...auto.rgba.subarray(12, 16)]);
  const full = falseColour(luma, {range: 'full'});
  assert.deepEqual([full.lo, full.hi], [0, 255]);
  assert.deepEqual([...full.rgba.subarray(8, 11)], paletteColour('inferno', 98 / 255));
  const fixed = falseColour(luma, {range: [50, 98], palette: 'gray'});
  assert.deepEqual([...fixed.rgba.subarray(0, 3)], [0, 0, 0], 'below the fixed floor clamps');
  assert.deepEqual([...fixed.rgba.subarray(4, 7)], [0, 0, 0]);
  assert.deepEqual([...fixed.rgba.subarray(8, 11)], [255, 255, 255]);
  const flat = falseColour(Uint8Array.from([7, 7]));
  assert.deepEqual([...flat.rgba.subarray(0, 3)], INFERNO[0], 'a flat frame is not inflated into contrast');
  assert.throws(() => falseColour(luma, {range: [9, 3]}), /Invalid thermal display range/);
  assert.deepEqual(paletteColour('inferno', -1), INFERNO[0]); assert.deepEqual(paletteColour('inferno', 2), INFERNO.at(-1));
});

test('caption and node note state the intensity range and that nothing is radiometric', () => {
  const caption = thermalCaption({width: 256, height: 192, thermal: {radiometric: false}}, {min: 1, max: 98, mean: 61.75, lo: 1, hi: 98, palette: 'inferno'});
  assert.match(caption, /^256 × 192 · thermal · not radiometric · JPEG AGC 8-bit · intensity 1–98 \(mean 61\.8\) · false colour inferno display 1–98$/);
  assert.match(thermalSidecarNote({state: 'attached', frames: 54, width: 256, height: 192, alignment: {mode: 'epoch', overlaps: true, offsetStartSec: 2.1, overlapSec: 13.3}}), /54 frames · 256×192 JPEG · epoch clock · starts \+2\.10 s from bag start · 13\.3 s overlap · not radiometric$/);
  assert.match(thermalSidecarNote({state: 'attached', frames: 3, width: 8, height: 6, truncatedTail: {declared: 999}, alignment: {mode: 'disjoint-clocks'}}), /not epoch.*truncated tail record dropped/);
  assert.equal(thermalSidecarNote({state: 'absent', candidate: {provider: 's3'}}), 'thermal.bin · not attached · available from S3');
  assert.equal(thermalSidecarNote({state: 'absent'}), 'thermal.bin · not attached');
});
