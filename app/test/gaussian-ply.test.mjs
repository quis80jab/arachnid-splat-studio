// The 3DGS gaussian-splat PLY reader — tested against handcrafted bytes,
// no real .ply fixtures needed. Mirrors the fixture style of the read-only
// prior art (splatstudio-build/test/m7.test.mjs) but adds big-endian
// coverage, since this reader (unlike that prototype) supports it.

import assert from "node:assert/strict";
import { test } from "node:test";
import {
  SH_C0,
  parsePlyHeader,
  vertexLayout,
  isGaussianSplatLayout,
  detectGaussianSplat,
  parseGaussianSplatBuffer,
} from "../public/gaussian-ply.js";

/** Build a tiny 3DGS PLY (binary, either endianness) by hand. */
function buildSplatPly(vertices, { withRest = false, bigEndian = false, dropRed = true } = {}) {
  const props = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"];
  if (withRest) for (let i = 0; i < 3; i++) props.push(`f_rest_${i}`);
  props.push("opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3");
  if (!dropRed) props.push("red", "green", "blue");
  const format = bigEndian ? "binary_big_endian" : "binary_little_endian";
  const header =
    "ply\n" +
    `format ${format} 1.0\n` +
    `element vertex ${vertices.length}\n` +
    props.map((p) => `property ${p.startsWith("red") || p.startsWith("green") || p.startsWith("blue") ? "uchar" : "float"} ${p}\n`).join("") +
    "end_header\n";
  const stride = props.reduce((n, p) => n + (["red", "green", "blue"].includes(p) ? 1 : 4), 0);
  const body = Buffer.alloc(vertices.length * stride);
  vertices.forEach((v, row) => {
    let off = row * stride;
    for (const name of props) {
      if (["red", "green", "blue"].includes(name)) {
        body.writeUInt8(Number(v[name] ?? 0), off);
        off += 1;
      } else if (bigEndian) {
        body.writeFloatBE(Number(v[name] ?? 0), off);
        off += 4;
      } else {
        body.writeFloatLE(Number(v[name] ?? 0), off);
        off += 4;
      }
    }
  });
  const bytes = Buffer.concat([Buffer.from(header, "ascii"), body]);
  return new Uint8Array(bytes).buffer;
}

/** Build a plain (non-splat) PLY with float xyz + uchar rgb — the standard path. */
function buildStandardPly(vertices) {
  const header =
    "ply\n" +
    "format binary_little_endian 1.0\n" +
    `element vertex ${vertices.length}\n` +
    "property float x\nproperty float y\nproperty float z\n" +
    "property uchar red\nproperty uchar green\nproperty uchar blue\n" +
    "end_header\n";
  const stride = 3 * 4 + 3;
  const body = Buffer.alloc(vertices.length * stride);
  vertices.forEach((v, i) => {
    const o = i * stride;
    body.writeFloatLE(v.x, o);
    body.writeFloatLE(v.y, o + 4);
    body.writeFloatLE(v.z, o + 8);
    body.writeUInt8(v.r, o + 12);
    body.writeUInt8(v.g, o + 13);
    body.writeUInt8(v.b, o + 14);
  });
  const bytes = Buffer.concat([Buffer.from(header, "ascii"), body]);
  return new Uint8Array(bytes).buffer;
}

/* ---------------- header + detection ---------------- */

test("3DGS PLY header parses property offsets from the header, not a fixed layout", () => {
  const buf = buildSplatPly([{ x: 1, y: 2, z: 3 }]);
  const header = parsePlyHeader(new Uint8Array(buf));
  assert.equal(header.format, "binary_little_endian");
  assert.equal(header.littleEndian, true);
  const layout = vertexLayout(header);
  assert.equal(layout.count, 1);
  // 17 float properties: xyz, nxnynz, f_dc_0..2, opacity, scale_0..2, rot_0..3 — no f_rest_*
  assert.equal(layout.stride, 17 * 4);
  assert.equal(layout.props.get("x").offset, 0);
  assert.equal(layout.props.get("f_dc_0").offset, 6 * 4);
  assert.equal(layout.props.get("opacity").offset, 9 * 4);
});

test("isGaussianSplatLayout: f_dc_0..2 with no red/green/blue is a splat; a standard PLY is not", () => {
  const splatHeader = parsePlyHeader(new Uint8Array(buildSplatPly([{ x: 0, y: 0, z: 0 }])));
  assert.equal(isGaussianSplatLayout(vertexLayout(splatHeader)), true);

  const standardHeader = parsePlyHeader(new Uint8Array(buildStandardPly([{ x: 0, y: 0, z: 0, r: 1, g: 2, b: 3 }])));
  assert.equal(isGaussianSplatLayout(vertexLayout(standardHeader)), false, "standard-PLY path must stay unaffected");

  // f_dc_* AND red/green/blue together (unusual, but should still prefer the
  // real color channel rather than the splat-only path).
  const both = parsePlyHeader(new Uint8Array(buildSplatPly([{ x: 0, y: 0, z: 0 }], { dropRed: false })));
  assert.equal(isGaussianSplatLayout(vertexLayout(both)), false);
});

test("detectGaussianSplat returns null for a non-PLY or a standard PLY, and works off a partial header-only prefix", () => {
  assert.equal(detectGaussianSplat(new TextEncoder().encode("not a ply at all")), null);
  const standard = new Uint8Array(buildStandardPly([{ x: 0, y: 0, z: 0, r: 1, g: 1, b: 1 }]));
  assert.equal(detectGaussianSplat(standard), null);

  const splat = new Uint8Array(buildSplatPly([{ x: 0, y: 0, z: 0 }]));
  const headerOnlyPrefix = splat.subarray(0, splat.length - 4); // body not fully present
  const detected = detectGaussianSplat(headerOnlyPrefix);
  assert.ok(detected, "detection only needs the header, not the full body");
  assert.equal(detected.layout.count, 1);
});

/* ---------------- DC color conversion + stride-walk parse ---------------- */

test("3DGS PLY loads splat centres with SH band-0 colour and tolerates missing f_rest_* (little-endian)", async () => {
  const buf = buildSplatPly([
    { x: 0, y: 0, z: 0, f_dc_0: 1.7724539, f_dc_1: 0, f_dc_2: -1.7724539, opacity: 4, scale_0: -3 },
    { x: 1, y: 2, z: 3, f_dc_0: 0, f_dc_1: 0, f_dc_2: 0, opacity: -4 },
  ]);
  const out = await parseGaussianSplatBuffer(buf);
  assert.ok(out, "must be detected as a gaussian splat");
  assert.equal(out.gaussian, true);
  assert.equal(out.total, 2);
  assert.equal(out.count, 2);
  assert.equal(out.hasShRest, false, "degree-0 export has no f_rest_* and must still load");
  assert.equal(out.hasScales, true);
  assert.equal(out.littleEndian, true);
  // 0.5 + C0*1.7724539 = 1.0 → clamp 1 ; 0.5 + 0 = 0.5 ; 0.5 - 0.5 = 0.0
  assert.ok(Math.abs(out.colors[0] - 1) < 1e-6);
  assert.ok(Math.abs(out.colors[1] - 0.5) < 1e-6);
  assert.ok(Math.abs(out.colors[2] - 0) < 1e-6);
  assert.deepEqual([...out.positions.slice(0, 3)], [0, 0, 0]);
  assert.deepEqual([...out.positions.slice(3, 6)], [1, 2, 3]);
  assert.ok(Math.abs(SH_C0 * 1.7724539 - 0.5) < 1e-6);
});

test("3DGS PLY WITH f_rest_* loads identically — offsets shift, colour does not", async () => {
  const verts = [{ x: 9, y: 8, z: 7, f_dc_0: 0, f_dc_1: 0, f_dc_2: 0, f_rest_0: 5, f_rest_1: 5, f_rest_2: 5 }];
  const buf = buildSplatPly(verts, { withRest: true });
  const header = parsePlyHeader(new Uint8Array(buf));
  const layout = vertexLayout(header);
  assert.equal(layout.props.get("opacity").offset, 12 * 4, "opacity moved past the three f_rest_*");
  const out = await parseGaussianSplatBuffer(buf);
  assert.equal(out.hasShRest, true);
  assert.deepEqual([...out.positions.slice(0, 3)], [9, 8, 7]);
  assert.ok(out.colors.every((v) => Math.abs(v - 0.5) < 1e-6));
});

test("big-endian 3DGS PLY parses identically to little-endian", async () => {
  const verts = [{ x: 5, y: -2, z: 0.25, f_dc_0: 1.7724539, f_dc_1: 0, f_dc_2: -1.7724539, opacity: 10 }];
  const beBuf = buildSplatPly(verts, { bigEndian: true });
  const header = parsePlyHeader(new Uint8Array(beBuf));
  assert.equal(header.format, "binary_big_endian");
  assert.equal(header.littleEndian, false);
  const out = await parseGaussianSplatBuffer(beBuf);
  assert.ok(out, "big-endian header must still be detected as a splat");
  assert.equal(out.littleEndian, false);
  assert.deepEqual([...out.positions.slice(0, 3)], [5, -2, 0.25]);
  assert.ok(Math.abs(out.colors[0] - 1) < 1e-6);
  assert.ok(Math.abs(out.colors[2] - 0) < 1e-6);
  assert.ok(out.opacities[0] > 0.999, "large positive opacity logit sigmoids near 1");
});

test("subsampling: N > maxPoints samples uniformly and reports it honestly, never silently", async () => {
  const verts = Array.from({ length: 10 }, (_, i) => ({ x: i, y: 0, z: 0, f_dc_0: 0, f_dc_1: 0, f_dc_2: 0 }));
  const buf = buildSplatPly(verts);
  const out = await parseGaussianSplatBuffer(buf, { maxPoints: 4 });
  assert.equal(out.subsampled, true);
  assert.equal(out.stride, 3);
  assert.equal(out.total, 10);
  assert.equal(out.count, 4);
  const xs = [];
  for (let i = 0; i < out.count; i++) xs.push(out.positions[i * 3]);
  assert.deepEqual(xs, [0, 3, 6, 9]);

  const notSubsampled = await parseGaussianSplatBuffer(buf, { maxPoints: 2_000_000 });
  assert.equal(notSubsampled.subsampled, false);
  assert.equal(notSubsampled.stride, 1);
  assert.equal(notSubsampled.count, 10);
});

test("parseGaussianSplatBuffer refuses a truncated body rather than reading past it", async () => {
  const verts = Array.from({ length: 10 }, (_, i) => ({ x: i, y: 0, z: 0, f_dc_0: 0, f_dc_1: 0, f_dc_2: 0 }));
  const buf = buildSplatPly(verts);
  const truncated = buf.slice(0, buf.byteLength - 40);
  await assert.rejects(parseGaussianSplatBuffer(truncated), /truncated artifact/);
});

test("progress callback fires and reports monotonically increasing counts up to the final total", async () => {
  const verts = Array.from({ length: 50_000 }, (_, i) => ({ x: i, y: 0, z: 0, f_dc_0: 0, f_dc_1: 0, f_dc_2: 0 }));
  const buf = buildSplatPly(verts);
  const seen = [];
  const out = await parseGaussianSplatBuffer(buf, { rowsPerYield: 10_000, onProgress: (done) => seen.push(done) });
  assert.ok(seen.length >= 2, "at least one mid-parse progress tick plus the final one");
  for (let i = 1; i < seen.length; i++) assert.ok(seen[i] >= seen[i - 1]);
  assert.equal(seen.at(-1), out.count);
});

test("standard (non-splat) PLY is left alone: parseGaussianSplatBuffer returns null", async () => {
  const buf = buildStandardPly([{ x: 0, y: 0, z: 0, r: 10, g: 20, b: 30 }]);
  const out = await parseGaussianSplatBuffer(buf);
  assert.equal(out, null);
});

test("opacity is sigmoid-activated and can filter near-transparent gaussians via minOpacity", async () => {
  const verts = [
    { x: 0, y: 0, z: 0, f_dc_0: 0, f_dc_1: 0, f_dc_2: 0, opacity: 10 }, // sigmoid(10) ~ 1
    { x: 1, y: 0, z: 0, f_dc_0: 0, f_dc_1: 0, f_dc_2: 0, opacity: -10 }, // sigmoid(-10) ~ 0
  ];
  const buf = buildSplatPly(verts);
  const kept = await parseGaussianSplatBuffer(buf, { minOpacity: 0.5 });
  assert.equal(kept.count, 1, "the near-transparent gaussian is dropped");
  assert.equal(kept.total, 2, "total still reports the true source count");
  assert.deepEqual([...kept.positions.slice(0, 3)], [0, 0, 0]);
});
