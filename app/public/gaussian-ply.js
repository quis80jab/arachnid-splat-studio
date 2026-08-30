// Header-driven 3D-Gaussian-Splat PLY reader for the Splat Studio viewer.
//
// three.js's stock PLYLoader treats every property in the `vertex` element as
// something to keep, building one JS object per vertex out of every field it
// finds. A trained 3DGS PLY carries ~60 float properties per vertex (xyz,
// normal, f_dc_0..2, up to 45 f_rest_* SH bands, opacity, scale_0..2,
// rot_0..3) and NO red/green/blue — so PLYLoader parses it (slowly, and at
// prohibitive per-vertex object-allocation cost for a million-plus rows) but
// never finds a color property, so the viewer had nothing to show.
//
// This module is ported from the M7 prototype's renderer/splat/ply.js
// (splatstudio-build, read-only prior art) and trimmed to what the Studio
// viewer needs: parse the header, compute every property's BYTE OFFSET from
// it (never a hardcoded record layout — writers disagree about which
// properties they emit), then walk the vertex block reading ONLY position +
// f_dc_0..2 + opacity per row. The other ~50 floats/vertex are skipped by
// offset arithmetic and never materialized into JS values, objects, or
// arrays — the same discipline the M7 reader used for streaming byte ranges,
// applied here to an in-memory ArrayBuffer.
//
// Unlike the M7 prototype (which refused binary_big_endian because no
// ARACHNID producer wrote it), this reader supports both endiannesses:
// DataView takes a `littleEndian` flag natively, so there is no reason not
// to honor whatever the header declares.

/** SH band-0 → RGB normalization constant (the 3DGS convention). */
export const SH_C0 = 0.28209479177387814;

const TYPE_SIZES = {
  char: 1, int8: 1,
  uchar: 1, uint8: 1,
  short: 2, int16: 2,
  ushort: 2, uint16: 2,
  int: 4, int32: 4,
  uint: 4, uint32: 4,
  float: 4, float32: 4,
  double: 8, float64: 8,
};

const HEADER_SCAN_BYTES = 1 << 18; // 256 KiB — a 3DGS header is a couple KB
const END_HEADER = "end_header";
const ASCII_MAX_BYTES = 64 << 20;

function normalizeType(token) {
  const t = String(token || "").toLowerCase();
  if (!(t in TYPE_SIZES)) throw new Error(`PLY: unsupported property type "${token}"`);
  return t;
}

function readScalar(view, offset, type, littleEndian) {
  switch (type) {
    case "char": case "int8": return view.getInt8(offset);
    case "uchar": case "uint8": return view.getUint8(offset);
    case "short": case "int16": return view.getInt16(offset, littleEndian);
    case "ushort": case "uint16": return view.getUint16(offset, littleEndian);
    case "int": case "int32": return view.getInt32(offset, littleEndian);
    case "uint": case "uint32": return view.getUint32(offset, littleEndian);
    case "float": case "float32": return view.getFloat32(offset, littleEndian);
    case "double": case "float64": return view.getFloat64(offset, littleEndian);
    default: throw new Error(`PLY: unsupported property type "${type}"`);
  }
}

const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
const sigmoid = (v) => 1 / (1 + Math.exp(-v));

// A background/hidden tab throttles or fully suspends requestAnimationFrame
// (browsers do this deliberately to save power), which would stall a splat
// load indefinitely if the viewer isn't in the foreground. setTimeout keeps
// making progress either way, at the cost of not being paint-synced — fine
// here, since the payoff is periodic status-line updates, not animation.
function yieldToEventLoop() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

/**
 * Parse a PLY header out of the leading bytes of a file.
 * @param {Uint8Array} bytes leading bytes (must contain `end_header`)
 */
export function parsePlyHeader(bytes) {
  const text = new TextDecoder("utf-8", { fatal: false }).decode(bytes);
  if (!text.startsWith("ply")) {
    throw new Error('PLY: file does not start with "ply" (not a PLY, or not the file start)');
  }
  const end = text.indexOf(END_HEADER);
  if (end < 0) {
    throw new Error(
      `PLY: no end_header within the first ${bytes.length} bytes — refusing to guess the body offset`
    );
  }
  const afterKeyword = end + END_HEADER.length;
  let cursor = afterKeyword;
  while (cursor < text.length && text[cursor] !== "\n") cursor++;
  const headerLength = cursor + 1; // include the \n
  const lines = text.slice(0, end).split(/\r?\n/);

  let format = null;
  let version = "1.0";
  const elements = [];
  const comments = [];
  for (const raw of lines) {
    const line = raw.trim();
    if (!line || line === "ply") continue;
    const parts = line.split(/\s+/);
    if (parts[0] === "comment" || parts[0] === "obj_info") {
      comments.push(parts.slice(1).join(" "));
      continue;
    }
    if (parts[0] === "format") {
      format = String(parts[1] || "").toLowerCase();
      version = parts[2] || "1.0";
      continue;
    }
    if (parts[0] === "element") {
      elements.push({ name: parts[1], count: Number(parts[2]), properties: [] });
      continue;
    }
    if (parts[0] === "property") {
      if (!elements.length) throw new Error("PLY: property declared before any element");
      const el = elements[elements.length - 1];
      if (parts[1] === "list") {
        el.properties.push({
          name: parts[4],
          isList: true,
          countType: normalizeType(parts[2]),
          valueType: normalizeType(parts[3]),
        });
      } else {
        el.properties.push({ name: parts[2], isList: false, type: normalizeType(parts[1]) });
      }
    }
  }
  if (!format) throw new Error("PLY: header has no format line");
  if (format !== "binary_little_endian" && format !== "binary_big_endian" && format !== "ascii") {
    throw new Error(`PLY: unknown format "${format}"`);
  }
  return {
    format,
    version,
    littleEndian: format !== "binary_big_endian",
    headerLength,
    elements,
    comments,
  };
}

/**
 * Byte layout of the `vertex` element inside a binary PLY body.
 * Throws if an element BEFORE vertex carries a list property — its size is
 * data-dependent, so the vertex offset cannot be computed without scanning.
 */
export function vertexLayout(header) {
  let bodyOffset = header.headerLength;
  for (const el of header.elements) {
    if (el.name !== "vertex") {
      if (el.properties.some((p) => p.isList)) {
        throw new Error(
          `PLY: element "${el.name}" precedes vertex and has a list property — cannot seek to the vertex block`
        );
      }
      bodyOffset += el.count * el.properties.reduce((n, p) => n + TYPE_SIZES[p.type], 0);
      continue;
    }
    const props = new Map();
    let stride = 0;
    for (const p of el.properties) {
      if (p.isList) throw new Error('PLY: list property inside "vertex" is not supported');
      props.set(p.name, { offset: stride, type: p.type });
      stride += TYPE_SIZES[p.type];
    }
    if (!stride) throw new Error("PLY: vertex element declares no properties");
    return { offset: bodyOffset, stride, count: el.count, props, propertyOrder: el.properties.map((p) => p.name) };
  }
  throw new Error("PLY: header declares no vertex element");
}

/**
 * A vertex layout is a 3DGS gaussian splat when it carries the SH band-0
 * (`f_dc_0..2`) color coefficients and NO plain red/green/blue — the
 * signature this app's trained splats (and every other 3DGS exporter) use
 * instead of vertex color.
 */
export function isGaussianSplatLayout(layout) {
  const hasDc = layout.props.has("f_dc_0") && layout.props.has("f_dc_1") && layout.props.has("f_dc_2");
  const hasRgb = layout.props.has("red") && layout.props.has("green") && layout.props.has("blue");
  return hasDc && !hasRgb;
}

/**
 * Sniff a (possibly partial) PLY buffer for a 3DGS gaussian-splat layout.
 * Returns `{ header, layout }` when it is one, `null` for anything else
 * (mesh/point PLYs fall through to the standard PLYLoader path unchanged).
 * Safe to call with just the leading bytes of a huge file.
 */
export function detectGaussianSplat(bytes) {
  const arr = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  let header;
  try {
    header = parsePlyHeader(arr);
  } catch {
    return null;
  }
  let layout;
  try {
    layout = vertexLayout(header);
  } catch {
    return null;
  }
  if (!isGaussianSplatLayout(layout)) return null;
  return { header, layout };
}

/**
 * Stream-walk a 3DGS PLY's vertex block and build flat typed arrays ready
 * for a THREE.BufferGeometry: position (Float32, 3/vertex) and color
 * (Float32 0..1, 3/vertex, converted from the SH band-0 coefficients — the
 * same `0.5 + SH_C0 * f_dc` formula every 3DGS viewer uses). Opacity is
 * read and sigmoid-activated but NOT materialized per extra property — the
 * other ~50 floats/vertex (normals, f_rest_*, scale, rotation) are skipped
 * by offset arithmetic and never touch a JS value.
 *
 * Returns `null` if the buffer is not a 3DGS-layout PLY (caller should fall
 * back to the standard PLYLoader path).
 *
 * @param {ArrayBuffer} arrayBuffer full file contents
 * @param {object} [opts]
 * @param {number} [opts.maxPoints] display budget; above this the reader
 *   subsamples uniformly by stride (never silently — `subsampled` says so)
 * @param {number} [opts.minOpacity] drop gaussians below this alpha (0 = keep all)
 * @param {(done:number, total:number)=>void} [opts.onProgress] chunk progress
 * @param {number} [opts.rowsPerYield] rows parsed between event-loop yields
 */
export async function parseGaussianSplatBuffer(arrayBuffer, opts = {}) {
  const { maxPoints = 2_000_000, minOpacity = 0, onProgress = null, rowsPerYield = 50_000 } = opts;
  const bytes = new Uint8Array(arrayBuffer);
  const scanLen = Math.min(bytes.length, HEADER_SCAN_BYTES);
  const detected = detectGaussianSplat(bytes.subarray(0, scanLen));
  if (!detected) return null;
  const { header, layout } = detected;
  const total = layout.count;

  if (header.format === "ascii") {
    return parseGaussianSplatAscii(bytes, header, layout, { maxPoints, minOpacity, onProgress, rowsPerYield });
  }

  const bodyStart = layout.offset;
  const bodyEnd = bodyStart + total * layout.stride;
  if (bodyEnd > bytes.length) {
    throw new Error(
      `3DGS PLY: header declares ${total} vertices (${bodyEnd} bytes) but the file is ${bytes.length} bytes — truncated artifact`
    );
  }

  const stride = total > maxPoints && maxPoints > 0 ? Math.ceil(total / maxPoints) : 1;
  const sampledCount = total > 0 ? Math.floor((total - 1) / stride) + 1 : 0;

  const positions = new Float32Array(sampledCount * 3);
  const colors = new Float32Array(sampledCount * 3);
  const opacities = new Float32Array(sampledCount);

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const little = header.littleEndian;
  const px = layout.props.get("x");
  const py = layout.props.get("y");
  const pz = layout.props.get("z");
  const dc0 = layout.props.get("f_dc_0");
  const dc1 = layout.props.get("f_dc_1");
  const dc2 = layout.props.get("f_dc_2");
  const op = layout.props.get("opacity") || null;
  if (!px || !py || !pz) throw new Error("3DGS PLY: vertex element has no x/y/z — nothing to display");

  let outIdx = 0;
  let sinceYield = 0;
  for (let i = 0; i < total; i += stride) {
    const base = bodyStart + i * layout.stride;
    let alpha = 1;
    if (op) {
      alpha = sigmoid(readScalar(view, base + op.offset, op.type, little));
      if (alpha < minOpacity) continue;
    }
    const x = readScalar(view, base + px.offset, px.type, little);
    const y = readScalar(view, base + py.offset, py.type, little);
    const z = readScalar(view, base + pz.offset, pz.type, little);
    const r = clamp01(0.5 + SH_C0 * readScalar(view, base + dc0.offset, dc0.type, little));
    const g = clamp01(0.5 + SH_C0 * readScalar(view, base + dc1.offset, dc1.type, little));
    const b = clamp01(0.5 + SH_C0 * readScalar(view, base + dc2.offset, dc2.type, little));
    const o3 = outIdx * 3;
    positions[o3] = x; positions[o3 + 1] = y; positions[o3 + 2] = z;
    colors[o3] = r; colors[o3 + 1] = g; colors[o3 + 2] = b;
    opacities[outIdx] = alpha;
    outIdx++;
    if (++sinceYield >= rowsPerYield) {
      onProgress?.(outIdx, sampledCount);
      await yieldToEventLoop();
      sinceYield = 0;
    }
  }
  onProgress?.(outIdx, sampledCount);

  return {
    gaussian: true,
    positions: positions.subarray(0, outIdx * 3),
    colors: colors.subarray(0, outIdx * 3),
    opacities: opacities.subarray(0, outIdx),
    count: outIdx,
    total,
    stride,
    subsampled: stride > 1,
    hasShRest: layout.props.has("f_rest_0"),
    hasScales: layout.props.has("scale_0") && layout.props.has("rot_0"),
    littleEndian: little,
  };
}

async function parseGaussianSplatAscii(bytes, header, layout, { maxPoints, minOpacity, onProgress, rowsPerYield }) {
  if (bytes.length > ASCII_MAX_BYTES) {
    throw new Error(
      `3DGS PLY: ascii body is ${bytes.length} bytes (> ${ASCII_MAX_BYTES}); re-export as binary_little_endian rather than parsing it as text`
    );
  }
  const text = new TextDecoder().decode(bytes).slice(header.headerLength);
  const names = layout.propertyOrder;
  const idx = (n) => names.indexOf(n);
  const ix = idx("x");
  const iy = idx("y");
  const iz = idx("z");
  const idc0 = idx("f_dc_0");
  const idc1 = idx("f_dc_1");
  const idc2 = idx("f_dc_2");
  const iop = idx("opacity");

  const total = layout.count;
  const stride = total > maxPoints && maxPoints > 0 ? Math.ceil(total / maxPoints) : 1;
  const sampledCount = total > 0 ? Math.floor((total - 1) / stride) + 1 : 0;
  const positions = new Float32Array(sampledCount * 3);
  const colors = new Float32Array(sampledCount * 3);
  const opacities = new Float32Array(sampledCount);

  const rows = text.split("\n");
  let seen = 0;
  let outIdx = 0;
  let sinceYield = 0;
  for (const row of rows) {
    if (seen >= total) break;
    const line = row.trim();
    if (!line) continue;
    const i = seen++;
    if (i % stride !== 0) continue;
    const f = line.split(/\s+/).map(Number);
    let alpha = 1;
    if (iop >= 0) {
      alpha = sigmoid(f[iop]);
      if (alpha < minOpacity) continue;
    }
    const o3 = outIdx * 3;
    positions[o3] = f[ix]; positions[o3 + 1] = f[iy]; positions[o3 + 2] = f[iz];
    colors[o3] = clamp01(0.5 + SH_C0 * f[idc0]);
    colors[o3 + 1] = clamp01(0.5 + SH_C0 * f[idc1]);
    colors[o3 + 2] = clamp01(0.5 + SH_C0 * f[idc2]);
    opacities[outIdx] = alpha;
    outIdx++;
    if (++sinceYield >= rowsPerYield) {
      onProgress?.(outIdx, sampledCount);
      await yieldToEventLoop();
      sinceYield = 0;
    }
  }
  onProgress?.(outIdx, sampledCount);
  return {
    gaussian: true,
    positions: positions.subarray(0, outIdx * 3),
    colors: colors.subarray(0, outIdx * 3),
    opacities: opacities.subarray(0, outIdx),
    count: outIdx,
    total,
    stride,
    subsampled: stride > 1,
    hasShRest: layout.props.has("f_rest_0"),
    hasScales: layout.props.has("scale_0") && layout.props.has("rot_0"),
    littleEndian: header.littleEndian,
  };
}
