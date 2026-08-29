import assert from "node:assert/strict";
import { test } from "node:test";
import { isThermalBinName, parseAth1Prefix } from "../public/ath1.js";

test("ATH1 prefix parses one JPEG frame", () => {
  const jpeg = Buffer.from([0xff, 0xd8, 0xff, 0xd9]);
  const buf = Buffer.alloc(16 + jpeg.length);
  buf.write("ATH1", 0);
  buf.writeDoubleLE(12.5, 4);
  buf.writeUInt32LE(jpeg.length, 12);
  jpeg.copy(buf, 16);
  const parsed = parseAth1Prefix(buf);
  assert.equal(parsed.truncated, false);
  assert.equal(parsed.frames.length, 1);
  assert.equal(parsed.frames[0].tMs, 12.5);
  assert.deepEqual([...parsed.frames[0].jpeg], [...jpeg]);
});

test("thermal.bin names are ATH1 sidecars, not arbitrary bins", () => {
  assert.equal(isThermalBinName("thermal.bin"), true);
  assert.equal(isThermalBinName("scan.thermal.bin"), true);
  assert.equal(isThermalBinName("weights.bin"), false);
});
