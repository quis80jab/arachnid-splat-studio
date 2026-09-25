import test from 'node:test';
import assert from 'node:assert/strict';
import zlib from 'node:zlib';
import {encodePng, decodePng, toRgba, rgbaToRgb, sha256Hex} from './png.js';

test('grey and RGB PNGs round-trip and carry valid CRCs', async () => {
  const grey = Uint8Array.from({length: 7 * 5}, (_, i) => i % 4), rgb = Uint8Array.from({length: 6 * 3 * 3}, (_, i) => (i * 37) & 255);
  for (const [w, h, c, px] of [[7, 5, 1, grey], [6, 3, 3, rgb]]) {
    const png = await encodePng(w, h, c, px), back = await decodePng(png);
    assert.deepEqual([back.width, back.height, back.channels], [w, h, c]);
    assert.deepEqual(back.data, px);
    for (let o = 8; o < png.length;) { // every chunk CRC matches zlib's
      const len = new DataView(png.buffer).getUint32(o), crc = new DataView(png.buffer).getUint32(o + 8 + len);
      assert.equal(crc, zlib.crc32(png.subarray(o + 4, o + 8 + len))); o += 12 + len;
    }
  }
  assert.equal(png8Type(await encodePng(7, 5, 1, grey)), 0);
});
const png8Type = png => png[25];
test('rgba helpers and sha256', async () => {
  const rgba = toRgba({width: 1, height: 2, channels: 1, data: Uint8Array.from([5, 9])});
  assert.deepEqual([...rgba], [5, 5, 5, 255, 9, 9, 9, 255]);
  assert.deepEqual([...rgbaToRgb(rgba)], [5, 5, 5, 9, 9, 9]);
  assert.equal(await sha256Hex(new Uint8Array(0)), 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855');
});
