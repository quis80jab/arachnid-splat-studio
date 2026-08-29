/** ATH1 thermal sidecar — same layout as capture-node/tools/ath1.py */

export const ATH1_MAGIC = "ATH1";

export function isThermalBinName(name) {
  const base = String(name || "").split(/[/\\]/).pop();
  return /^thermal\.bin$/i.test(base) || /\.thermal\.bin$/i.test(base);
}

export function parseAth1Prefix(bytes) {
  const buf = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes || []);
  if (buf.length < 16) return { frames: [], truncated: true };
  const magic = String.fromCharCode(buf[0], buf[1], buf[2], buf[3]);
  if (magic !== ATH1_MAGIC) throw new Error("not an ATH1 thermal sidecar");
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const frames = [];
  let offset = 4;
  while (offset + 12 <= buf.length) {
    const tMs = view.getFloat64(offset, true);
    const length = view.getUint32(offset + 8, true);
    offset += 12;
    if (offset + length > buf.length) return { frames, truncated: true };
    frames.push({ tMs, jpeg: buf.subarray(offset, offset + length) });
    offset += length;
  }
  return { frames, truncated: false };
}

export async function firstAth1Frame(url, { maxBytes = 64 * 1024 } = {}) {
  const response = await fetch(url, { headers: { Range: `bytes=0-${maxBytes - 1}` } });
  if (!response.ok && response.status !== 206) throw new Error(`thermal.bin read failed: HTTP ${response.status}`);
  const parsed = parseAth1Prefix(new Uint8Array(await response.arrayBuffer()));
  return parsed.frames[0] || null;
}
