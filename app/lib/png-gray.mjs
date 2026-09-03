/**
 * A grayscale PNG reader, only as much of the format as the depth stage writes:
 * non-interlaced colour type 0 at 8 or 16 bits. depth_export.py emits 16-bit-mm
 * `depth/` and 8-bit `conf/` exactly that way.
 *
 * This exists so the OUTPUT surface can report a *measured* validity fraction
 * instead of a frame count that says nothing about whether the pixels are real.
 * Anything else in the format — palette, RGB, alpha, interlace — is refused by
 * name rather than guessed at.
 */
import fs from "node:fs";
import zlib from "node:zlib";

const MAGIC = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

/** Read IHDR + the concatenated IDAT stream. Throws with a reason on anything else. */
export function readGrayPng(fileOrBuffer) {
  const buf = Buffer.isBuffer(fileOrBuffer) ? fileOrBuffer : fs.readFileSync(fileOrBuffer);
  if (buf.length < 8 || !buf.subarray(0, 8).equals(MAGIC)) throw new Error("not a PNG");
  let off = 8;
  let header = null;
  const idat = [];
  while (off + 8 <= buf.length) {
    const length = buf.readUInt32BE(off);
    const type = buf.toString("latin1", off + 4, off + 8);
    const start = off + 8;
    if (start + length > buf.length) throw new Error(`truncated ${type} chunk`);
    if (type === "IHDR") {
      header = {
        width: buf.readUInt32BE(start),
        height: buf.readUInt32BE(start + 4),
        bitDepth: buf[start + 8],
        colorType: buf[start + 9],
        interlace: buf[start + 12],
      };
    } else if (type === "IDAT") {
      idat.push(buf.subarray(start, start + length));
    } else if (type === "IEND") {
      break;
    }
    off = start + length + 4;
  }
  if (!header) throw new Error("PNG has no IHDR");
  if (header.colorType !== 0) throw new Error(`PNG colour type ${header.colorType} is not grayscale`);
  if (header.interlace !== 0) throw new Error("interlaced PNG is not read here");
  if (header.bitDepth !== 8 && header.bitDepth !== 16) {
    throw new Error(`PNG bit depth ${header.bitDepth} is not read here`);
  }
  if (!idat.length) throw new Error("PNG has no IDAT");
  return { ...header, data: zlib.inflateSync(Buffer.concat(idat)) };
}

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

/** Undo the per-scanline filters; returns raw big-endian samples. */
export function unfilter({ width, height, bitDepth, data }) {
  const bpp = bitDepth === 16 ? 2 : 1;
  const stride = width * bpp;
  const out = Buffer.alloc(stride * height);
  let src = 0;
  for (let y = 0; y < height; y += 1) {
    if (src >= data.length) throw new Error("PNG scanlines are short");
    const filter = data[src];
    src += 1;
    const row = out.subarray(y * stride, (y + 1) * stride);
    const prev = y ? out.subarray((y - 1) * stride, y * stride) : null;
    for (let x = 0; x < stride; x += 1) {
      const raw = data[src + x] ?? 0;
      const a = x >= bpp ? row[x - bpp] : 0;
      const b = prev ? prev[x] : 0;
      const c = prev && x >= bpp ? prev[x - bpp] : 0;
      let value = raw;
      if (filter === 1) value = raw + a;
      else if (filter === 2) value = raw + b;
      else if (filter === 3) value = raw + ((a + b) >> 1);
      else if (filter === 4) value = raw + paeth(a, b, c);
      else if (filter !== 0) throw new Error(`unknown PNG filter ${filter}`);
      row[x] = value & 0xff;
    }
    src += stride;
  }
  return out;
}

/**
 * Per-pixel statistics over a grayscale PNG.
 *
 * `nonZero` is the honest definition of a valid depth pixel: depth_export.py
 * writes 0 where the model produced nothing. `atLeast` counts samples at or
 * above a threshold, which is how a confidence gate reads.
 */
export function grayStats(fileOrBuffer, { atLeast = null, stride = 1 } = {}) {
  const png = readGrayPng(fileOrBuffer);
  const rows = unfilter(png);
  const bpp = png.bitDepth === 16 ? 2 : 1;
  const step = Math.max(1, Math.floor(stride));
  let counted = 0;
  let nonZero = 0;
  let above = 0;
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  for (let i = 0; i < png.width * png.height; i += step) {
    const at = i * bpp;
    const value = bpp === 2 ? rows.readUInt16BE(at) : rows[at];
    counted += 1;
    sum += value;
    if (value > 0) nonZero += 1;
    if (atLeast != null && value >= atLeast) above += 1;
    if (value < min) min = value;
    if (value > max) max = value;
  }
  return {
    width: png.width,
    height: png.height,
    bitDepth: png.bitDepth,
    counted,
    nonZero,
    nonZeroFraction: counted ? nonZero / counted : 0,
    atLeast: atLeast == null ? null : atLeast,
    atLeastCount: atLeast == null ? null : above,
    atLeastFraction: atLeast == null ? null : counted ? above / counted : 0,
    min: counted ? min : null,
    max: counted ? max : null,
    mean: counted ? sum / counted : null,
  };
}
