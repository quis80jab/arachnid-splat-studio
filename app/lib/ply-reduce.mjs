import fs from "node:fs";
import path from "node:path";

function headerEnd(buf) {
  const text = buf.subarray(0, Math.min(buf.length, 8192)).toString("ascii");
  const mark = "end_header\n";
  const idx = text.indexOf(mark);
  if (idx < 0) {
    const alt = text.indexOf("end_header\r\n");
    if (alt < 0) return null;
    return { offset: alt + "end_header\r\n".length, header: text.slice(0, alt + "end_header\r\n".length) };
  }
  return { offset: idx + mark.length, header: text.slice(0, idx + mark.length) };
}

function headerField(header, key) {
  const match = new RegExp(`^${key}\\s+(\\S+)`, "m").exec(header);
  return match ? match[1] : null;
}

function vertexStride(header) {
  let stride = 0;
  let inVertex = false;
  for (const line of header.split(/\r?\n/)) {
    if (line.startsWith("element vertex")) inVertex = true;
    else if (line.startsWith("element ")) inVertex = false;
    if (!inVertex || !line.startsWith("property ")) continue;
    const type = line.split(/\s+/)[1];
    stride += { char: 1, uchar: 1, int8: 1, uint8: 1, short: 2, ushort: 2, int16: 2, uint16: 2, int: 4, uint: 4, int32: 4, uint32: 4, float: 4, float32: 4, double: 8, float64: 8 }[type] || 4;
  }
  return stride;
}

function colorOffset(header) {
  let offset = 0;
  let inVertex = false;
  let red = -1;
  for (const line of header.split(/\r?\n/)) {
    if (line.startsWith("element vertex")) inVertex = true;
    else if (line.startsWith("element ")) inVertex = false;
    if (!inVertex || !line.startsWith("property ")) continue;
    const parts = line.split(/\s+/);
    const type = parts[1];
    const name = parts[2];
    const size = { char: 1, uchar: 1, int8: 1, uint8: 1, short: 2, ushort: 2, int16: 2, uint16: 2, int: 4, uint: 4, int32: 4, uint32: 4, float: 4, float32: 4, double: 8, float64: 8 }[type] || 4;
    if (name === "x") /* xyz start */ null;
    if (name === "red" || name === "r") red = offset;
    offset += size;
  }
  return red;
}

export function reducePlyFile(src, dest, { stride = 8, maxPoints = 80_000 } = {}) {
  const buf = fs.readFileSync(src);
  const parsed = headerEnd(buf);
  if (!parsed) throw new Error(`not a PLY: ${path.basename(src)}`);
  const format = headerField(parsed.header, "format") || "";
  const count = Number(headerField(parsed.header, "element vertex") || 0);
  if (!count) throw new Error("PLY has no vertices");
  const step = Math.max(stride, Math.ceil(count / maxPoints));
  const kept = [];
  const y = [];
  if (format.startsWith("ascii")) {
    const body = buf.subarray(parsed.offset).toString("utf8").trim().split(/\r?\n/);
    for (let i = 0; i < Math.min(count, body.length); i += step) {
      const cols = body[i].trim().split(/\s+/);
      const x = Number(cols[0]);
      const yy = Number(cols[1]);
      const z = Number(cols[2]);
      if (![x, yy, z].every(Number.isFinite)) continue;
      kept.push([x, yy, z, Number(cols[3]) || 180, Number(cols[4]) || 180, Number(cols[5]) || 180]);
      y.push(yy);
    }
  } else {
    const little = format.includes("little");
    const strideBytes = vertexStride(parsed.header);
    const red = colorOffset(parsed.header);
    if (!strideBytes) throw new Error("cannot parse PLY vertex properties");
    for (let i = 0; i < count; i += step) {
      const off = parsed.offset + i * strideBytes;
      if (off + 12 > buf.length) break;
      const x = little ? buf.readFloatLE(off) : buf.readFloatBE(off);
      const yy = little ? buf.readFloatLE(off + 4) : buf.readFloatBE(off + 4);
      const z = little ? buf.readFloatLE(off + 8) : buf.readFloatBE(off + 8);
      let r = 180, g = 180, b = 180;
      if (red >= 0 && off + red + 2 < buf.length) {
        r = buf[off + red];
        g = buf[off + red + 1];
        b = buf[off + red + 2];
      }
      kept.push([x, yy, z, r, g, b]);
      y.push(yy);
    }
  }
  if (!kept.length) throw new Error("PLY reduce kept 0 points");
  const lines = [
    "ply",
    "format ascii 1.0",
    `element vertex ${kept.length}`,
    "property float x",
    "property float y",
    "property float z",
    "property uchar red",
    "property uchar green",
    "property uchar blue",
    "end_header",
    ...kept.map((row) => row.map((v, i) => (i < 3 ? Number(v).toFixed(5) : Math.max(0, Math.min(255, Math.round(v))))).join(" ")),
    "",
  ];
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  fs.writeFileSync(dest, lines.join("\n"));
  return { count: kept.length, sourceCount: count, stride: step };
}

export function findSplatPly(siteDir) {
  const hits = [];
  const walk = (dir) => {
    if (!fs.existsSync(dir)) return;
    for (const name of fs.readdirSync(dir)) {
      if (name.startsWith(".")) continue;
      const full = path.join(dir, name);
      const st = fs.statSync(full);
      if (st.isDirectory()) {
        if (name === "mesh") continue;
        walk(full);
      } else if (/\.ply$/i.test(name)) hits.push(full);
    }
  };
  walk(siteDir);
  hits.sort((a, b) => fs.statSync(b).mtimeMs - fs.statSync(a).mtimeMs);
  return hits.find((file) => /train|splat/i.test(file)) || hits[0] || null;
}
