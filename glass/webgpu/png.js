// Minimal, deterministic PNG codec for the web build (page + service worker, no canvas):
//   encodePng(width, height, channels, pixels)  -> Uint8Array   channels 1 (8-bit grey, mode "L") or 3 (RGB)
//   decodePng(bytes)                            -> {width, height, channels, data}
// The encoder writes filter type 0 rows in one zlib stream (CompressionStream 'deflate'). The decoder
// reads any 8-bit grey / RGB / RGBA non-interlaced PNG with filters 0-4 (enough for our own files and
// ordinary exports), so a colored overlay can be drawn over the exact input bytes in a service worker.
const SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10];
let crcTable = null;
function crc32(bytes, crc = 0xffffffff) {
  if (!crcTable) { crcTable = new Uint32Array(256); for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; crcTable[n] = c >>> 0; } }
  for (let i = 0; i < bytes.length; i++) crc = crcTable[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
  return crc;
}
async function pipe(bytes, stream) { return new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(stream)).arrayBuffer()); }
function chunk(type, data) {
  const out = new Uint8Array(12 + data.length), view = new DataView(out.buffer);
  view.setUint32(0, data.length); for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i); out.set(data, 8);
  view.setUint32(8 + data.length, (crc32(out.subarray(4, 8 + data.length)) ^ 0xffffffff) >>> 0);
  return out;
}

export async function encodePng(width, height, channels, pixels) {
  if (![1, 3].includes(channels)) throw Error('encodePng writes 1 (grey) or 3 (RGB) channels');
  if (pixels.length !== width * height * channels) throw Error('PNG raster size mismatch');
  const row = width * channels, scan = new Uint8Array(height * (row + 1));
  for (let y = 0; y < height; y++) scan.set(pixels.subarray(y * row, (y + 1) * row), y * (row + 1) + 1);
  const header = new Uint8Array(13), hv = new DataView(header.buffer);
  hv.setUint32(0, width); hv.setUint32(4, height); header[8] = 8; header[9] = channels === 1 ? 0 : 2;
  const idat = await pipe(scan, new CompressionStream('deflate'));
  const parts = [Uint8Array.from(SIGNATURE), chunk('IHDR', header), chunk('IDAT', idat), chunk('IEND', new Uint8Array(0))];
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0)); let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

/** RGBA (canvas ImageData) -> packed RGB. */
export function rgbaToRgb(rgba) { const n = rgba.length / 4, out = new Uint8Array(n * 3); for (let i = 0; i < n; i++) { out[i * 3] = rgba[i * 4]; out[i * 3 + 1] = rgba[i * 4 + 1]; out[i * 3 + 2] = rgba[i * 4 + 2]; } return out; }

export async function decodePng(bytes) {
  bytes = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (!SIGNATURE.every((b, i) => bytes[i] === b)) throw Error('Not a PNG');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength), idat = [];
  let o = 8, width = 0, height = 0, channels = 0;
  while (o < bytes.length) {
    const length = view.getUint32(o), type = String.fromCharCode(...bytes.subarray(o + 4, o + 8)), data = bytes.subarray(o + 8, o + 8 + length);
    if (type === 'IHDR') {
      width = view.getUint32(o + 8); height = view.getUint32(o + 12);
      const depth = data[8], color = data[9];
      if (depth !== 8 || data[12] !== 0) throw Error('Only 8-bit non-interlaced PNGs are supported');
      channels = {0: 1, 2: 3, 6: 4}[color]; if (!channels) throw Error('Unsupported PNG colour type ' + color);
    } else if (type === 'IDAT') idat.push(data);
    else if (type === 'IEND') break;
    o += 12 + length;
  }
  const joined = new Uint8Array(idat.reduce((n, p) => n + p.length, 0)); let j = 0; for (const p of idat) { joined.set(p, j); j += p.length; }
  const raw = await pipe(joined, new DecompressionStream('deflate')), row = width * channels, out = new Uint8Array(height * row), bpp = channels;
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (row + 1)], src = raw.subarray(y * (row + 1) + 1, (y + 1) * (row + 1)), dst = out.subarray(y * row, (y + 1) * row), up = y ? out.subarray((y - 1) * row, y * row) : null;
    for (let x = 0; x < row; x++) {
      const a = x >= bpp ? dst[x - bpp] : 0, b = up ? up[x] : 0, c = up && x >= bpp ? up[x - bpp] : 0;
      let v = src[x];
      if (filter === 1) v += a; else if (filter === 2) v += b; else if (filter === 3) v += (a + b) >> 1;
      else if (filter === 4) { const p = a + b - c, pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c); v += pa <= pb && pa <= pc ? a : pb <= pc ? b : c; }
      else if (filter !== 0) throw Error('Bad PNG filter ' + filter);
      dst[x] = v;
    }
  }
  return {width, height, channels, data: out};
}

/** Any decoded PNG -> RGBA. */
export function toRgba({width, height, channels, data}) {
  if (channels === 4) return new Uint8Array(data);
  const out = new Uint8Array(width * height * 4);
  for (let i = 0, n = width * height; i < n; i++) {
    out[i * 4] = data[i * channels]; out[i * 4 + 1] = data[i * channels + (channels === 1 ? 0 : 1)]; out[i * 4 + 2] = data[i * channels + (channels === 1 ? 0 : 2)]; out[i * 4 + 3] = 255;
  }
  return out;
}

export async function sha256Hex(bytes) { return [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))].map(b => b.toString(16).padStart(2, '0')).join(''); }
