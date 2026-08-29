/**
 * Second-pass splat cleanup: after the shell (floor + opaque walls) exists,
 * interior / below-floor Gaussians that match neighborhood color are snapped
 * to the shell with averaged appearance; true color outliers are dropped.
 */
import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";

export const SH_C0 = 0.28209479177387814;

const TYPE_SIZE = {
  char: 1, uchar: 1, int8: 1, uint8: 1,
  short: 2, ushort: 2, int16: 2, uint16: 2,
  int: 4, uint: 4, int32: 4, uint32: 4,
  float: 4, float32: 4, double: 8, float64: 8,
};

export function sigmoid(x) {
  return 1 / (1 + Math.exp(-Math.max(-40, Math.min(40, x))));
}

export function dcToRgb(dc0, dc1, dc2) {
  return [
    Math.min(1, Math.max(0, 0.5 + SH_C0 * dc0)),
    Math.min(1, Math.max(0, 0.5 + SH_C0 * dc1)),
    Math.min(1, Math.max(0, 0.5 + SH_C0 * dc2)),
  ];
}

export function rgbToDc(r, g, b) {
  return [(r - 0.5) / SH_C0, (g - 0.5) / SH_C0, (b - 0.5) / SH_C0];
}

function headerEnd(buf) {
  const text = buf.subarray(0, Math.min(buf.length, 16384)).toString("ascii");
  const unix = text.indexOf("end_header\n");
  if (unix >= 0) return { offset: unix + "end_header\n".length, header: text.slice(0, unix + "end_header\n".length) };
  const win = text.indexOf("end_header\r\n");
  if (win >= 0) return { offset: win + "end_header\r\n".length, header: text.slice(0, win + "end_header\r\n".length) };
  return null;
}

function parseProps(header) {
  const props = [];
  let inVertex = false;
  for (const line of header.split(/\r?\n/)) {
    if (line.startsWith("element vertex")) inVertex = true;
    else if (line.startsWith("element ")) inVertex = false;
    if (!inVertex || !line.startsWith("property ")) continue;
    const parts = line.trim().split(/\s+/);
    if (parts[1] === "list") continue;
    props.push({ type: parts[1], name: parts[2], size: TYPE_SIZE[parts[1]] || 4 });
  }
  return props;
}

function propIndex(props, names) {
  for (const name of names) {
    const i = props.findIndex((p) => p.name === name);
    if (i >= 0) return i;
  }
  return -1;
}

function byteOffset(props, index) {
  let off = 0;
  for (let i = 0; i < index; i++) off += props[i].size;
  return off;
}

export function loadSplatPly(src) {
  const buf = fs.readFileSync(src);
  const parsed = headerEnd(buf);
  if (!parsed) throw new Error(`not a PLY: ${path.basename(src)}`);
  const format = /^format\s+(\S+)/m.exec(parsed.header)?.[1] || "";
  const count = Number(/^element vertex\s+(\S+)/m.exec(parsed.header)?.[1] || 0);
  const props = parseProps(parsed.header);
  if (!count || !props.length) throw new Error("PLY has no vertices");
  const little = !format.startsWith("ascii") && !format.includes("big");
  const ascii = format.startsWith("ascii");
  const stride = props.reduce((s, p) => s + p.size, 0);
  const ix = propIndex(props, ["x"]);
  const iy = propIndex(props, ["y"]);
  const iz = propIndex(props, ["z"]);
  const ir = propIndex(props, ["red", "r"]);
  const ig = propIndex(props, ["green", "g"]);
  const ib = propIndex(props, ["blue", "b"]);
  const idc0 = propIndex(props, ["f_dc_0"]);
  const iop = propIndex(props, ["opacity"]);
  const rest = [];
  props.forEach((p, i) => {
    if (/^f_rest_/.test(p.name)) rest.push(i);
  });

  const readNum = (off, type, asciiCols, col) => {
    if (ascii) return Number(asciiCols[col]);
    if (type.startsWith("float") || type === "float") return little ? buf.readFloatLE(off) : buf.readFloatBE(off);
    if (type === "double" || type === "float64") return little ? buf.readDoubleLE(off) : buf.readDoubleBE(off);
    if (type === "uchar" || type === "uint8") return buf[off];
    if (type === "char" || type === "int8") return buf.readInt8(off);
    return little ? buf.readFloatLE(off) : buf.readFloatBE(off);
  };

  const rows = [];
  if (ascii) {
    const lines = buf.subarray(parsed.offset).toString("utf8").trim().split(/\r?\n/);
    for (let i = 0; i < Math.min(count, lines.length); i++) {
      const cols = lines[i].trim().split(/\s+/);
      if (cols.length < props.length) continue;
      const values = props.map((_, pi) => readNum(0, props[pi].type, cols, pi));
      rows.push(values);
    }
  } else {
    for (let i = 0; i < count; i++) {
      const base = parsed.offset + i * stride;
      if (base + stride > buf.length) break;
      let off = base;
      const values = [];
      for (const prop of props) {
        values.push(readNum(off, prop.type, null, 0));
        off += prop.size;
      }
      rows.push(values);
    }
  }

  return { header: parsed.header, format, ascii, little, props, rows, rest, ix, iy, iz, ir, ig, ib, idc0, iop };
}

function colorOf(ply, values) {
  if (ply.idc0 >= 0) return dcToRgb(values[ply.idc0], values[ply.idc0 + 1], values[ply.idc0 + 2]);
  if (ply.ir >= 0) return [values[ply.ir] / 255, values[ply.ig] / 255, values[ply.ib] / 255];
  return [0.7, 0.7, 0.7];
}

function setColor(ply, values, rgb) {
  if (ply.idc0 >= 0) {
    const dc = rgbToDc(rgb[0], rgb[1], rgb[2]);
    values[ply.idc0] = dc[0];
    values[ply.idc0 + 1] = dc[1];
    values[ply.idc0 + 2] = dc[2];
    for (const ri of ply.rest) values[ri] = 0;
  }
  if (ply.ir >= 0) {
    values[ply.ir] = Math.round(rgb[0] * 255);
    values[ply.ig] = Math.round(rgb[1] * 255);
    values[ply.ib] = Math.round(rgb[2] * 255);
  }
}

function opacityOf(ply, values) {
  if (ply.iop < 0) return 1;
  const raw = values[ply.iop];
  if (raw >= 0 && raw <= 1) return raw;
  return sigmoid(raw);
}

export function fitFloor(points, { lowerFrac = 0.2 } = {}) {
  const n = points.length;
  if (n < 12) return { axis: 1, origin: [0, 0, 0], normal: [0, 1, 0], offset: 0, thresh: 0.05 };
  const scores = [0, 1, 2].map((axis) => {
    const vals = points.map((p) => p[axis]).sort((a, b) => a - b);
    const min = vals[Math.floor(vals.length * 0.05)];
    const span = vals[vals.length - 1] - min || 1;
    const band = min + Math.max(0.04 * span, 1e-4);
    return { axis, count: vals.filter((v) => v <= band).length, min, span };
  });
  const prefer = { 1: 3, 2: 2, 0: 1 };
  scores.sort((a, b) => b.count - a.count || prefer[b.axis] - prefer[a.axis]);
  const axis = scores[0].axis;
  const vals = points.map((p) => p[axis]).sort((a, b) => a - b);
  const ground = vals[Math.min(vals.length - 1, Math.floor(vals.length * lowerFrac))];
  const origin = [0, 0, 0];
  origin[axis] = ground;
  const normal = [0, 0, 0];
  normal[axis] = 1;
  return {
    axis,
    origin,
    normal,
    offset: -ground,
    thresh: Math.max(0.02 * scores[0].span, 1e-3),
    inliers: scores[0].count,
  };
}

function signedFloor(floor, p) {
  return floor.normal[0] * p[0] + floor.normal[1] * p[1] + floor.normal[2] * p[2] + (floor.offset || 0);
}

function voxelKey(ix, iy, iz) {
  return `${ix}|${iy}|${iz}`;
}

function parseKey(key) {
  const [x, y, z] = key.split("|").map(Number);
  return [x, y, z];
}

function medianSpacing(points) {
  const n = points.length;
  if (n < 4) return 1;
  const probes = Math.min(80, n);
  const step = Math.max(1, Math.floor(n / 900));
  const ds = [];
  for (let p = 0; p < probes; p++) {
    const i = Math.min(n - 1, Math.floor((p + 0.5) * n / probes));
    const a = points[i];
    let best = Infinity;
    for (let j = 0; j < n; j += step) {
      if (j === i) continue;
      const b = points[j];
      const d2 = (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2;
      if (d2 > 1e-12 && d2 < best) best = d2;
    }
    if (best < Infinity) ds.push(Math.sqrt(best));
  }
  ds.sort((a, b) => a - b);
  return ds[Math.floor(ds.length / 2)] || 1;
}

function labelShell(points, opacities, { maxDim = 72 } = {}) {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (const p of points) {
    if (p[0] < minX) minX = p[0]; if (p[0] > maxX) maxX = p[0];
    if (p[1] < minY) minY = p[1]; if (p[1] > maxY) maxY = p[1];
    if (p[2] < minZ) minZ = p[2]; if (p[2] > maxZ) maxZ = p[2];
  }
  const diag = Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) || 1;
  const spacing = medianSpacing(points);
  const cell = Math.min(Math.max(spacing * 1.15, diag / 96), diag / 28);
  const nx = Math.max(4, Math.ceil((maxX - minX) / cell) + 2);
  const ny = Math.max(4, Math.ceil((maxY - minY) / cell) + 2);
  const nz = Math.max(4, Math.ceil((maxZ - minZ) / cell) + 2);
  const nbs = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
  const occupied = new Set();
  const owners = new Map();
  const at = (p) => [
    1 + Math.floor((p[0] - minX) / cell),
    1 + Math.floor((p[1] - minY) / cell),
    1 + Math.floor((p[2] - minZ) / cell),
  ];
  for (let i = 0; i < points.length; i++) {
    if (opacities[i] < 0.08) continue;
    const [x, y, z] = at(points[i]);
    const key = voxelKey(x, y, z);
    occupied.add(key);
    const list = owners.get(key);
    if (list) list.push(i);
    else owners.set(key, [i]);
  }
  const dilated = new Set(occupied);
  for (const key of occupied) {
    const [x, y, z] = parseKey(key);
    for (const [dx, dy, dz] of nbs) dilated.add(voxelKey(x + dx, y + dy, z + dz));
  }
  const exterior = new Set();
  const queue = [];
  const tryEmpty = (x, y, z) => {
    if (x < 0 || y < 0 || z < 0 || x >= nx || y >= ny || z >= nz) return;
    const key = voxelKey(x, y, z);
    if (dilated.has(key) || exterior.has(key)) return;
    exterior.add(key);
    queue.push([x, y, z]);
  };
  for (let x = 0; x < nx; x++) for (let y = 0; y < ny; y++) {
    tryEmpty(x, y, 0); tryEmpty(x, y, nz - 1);
  }
  for (let x = 0; x < nx; x++) for (let z = 0; z < nz; z++) {
    tryEmpty(x, 0, z); tryEmpty(x, ny - 1, z);
  }
  for (let y = 0; y < ny; y++) for (let z = 0; z < nz; z++) {
    tryEmpty(0, y, z); tryEmpty(nx - 1, y, z);
  }
  while (queue.length) {
    const [x, y, z] = queue.pop();
    for (const [dx, dy, dz] of nbs) tryEmpty(x + dx, y + dy, z + dz);
  }
  const surfaceVoxels = new Set();
  for (const key of occupied) {
    const [x, y, z] = parseKey(key);
    for (const [dx, dy, dz] of nbs) {
      if (exterior.has(voxelKey(x + dx, y + dy, z + dz))) {
        surfaceVoxels.add(key);
        break;
      }
    }
  }
  const labels = new Array(points.length).fill("surface");
  const sealed = surfaceVoxels.size === 0;
  for (let i = 0; i < points.length; i++) {
    if (opacities[i] < 0.08) {
      labels[i] = "faint";
      continue;
    }
    if (sealed) continue;
    const [x, y, z] = at(points[i]);
    const key = voxelKey(x, y, z);
    labels[i] = surfaceVoxels.has(key) ? "surface" : "interior";
  }
  return { labels, cell, owners, surfaceVoxels, at, diag, sealed };
}

function nearestSurface(i, points, labels, colors, shell, k = 8) {
  const p = points[i];
  const [cx, cy, cz] = shell.at(p);
  const found = [];
  for (let r = 0; r <= 4 && found.length < k; r++) {
    for (let dx = -r; dx <= r; dx++) {
      for (let dy = -r; dy <= r; dy++) {
        for (let dz = -r; dz <= r; dz++) {
          if (Math.max(Math.abs(dx), Math.abs(dy), Math.abs(dz)) !== r && r !== 0) continue;
          const list = shell.owners.get(voxelKey(cx + dx, cy + dy, cz + dz));
          if (!list) continue;
          for (const j of list) {
            if (labels[j] !== "surface" || j === i) continue;
            const q = points[j];
            const d2 = (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2;
            found.push({ j, d2 });
          }
        }
      }
    }
  }
  found.sort((a, b) => a.d2 - b.d2);
  const top = found.slice(0, k);
  if (!top.length) return null;
  const avg = [0, 0, 0];
  for (const hit of top) {
    avg[0] += colors[hit.j][0];
    avg[1] += colors[hit.j][1];
    avg[2] += colors[hit.j][2];
  }
  avg[0] /= top.length; avg[1] /= top.length; avg[2] /= top.length;
  return { nearest: top[0], avg, count: top.length };
}

export function resplatRows(ply, opts = {}) {
  const colorTau = opts.colorTau ?? 0.14;
  const floorMarginCells = opts.floorMarginCells ?? 1.25;
  const points = ply.rows.map((row) => [row[ply.ix], row[ply.iy], row[ply.iz]]);
  const colors = ply.rows.map((row) => colorOf(ply, row));
  const opacities = ply.rows.map((row) => opacityOf(ply, row));
  const floor = fitFloor(points);
  const shell = labelShell(points, opacities);
  const floorMargin = shell.cell * floorMarginCells;
  const keep = [];
  const audit = { snapped: 0, dropped: 0, floor: 0, interior: 0, surface: 0, faint: 0 };

  const iScale = ply.props.findIndex((p) => p.name === "scale_0");

  for (let i = 0; i < ply.rows.length; i++) {
    const below = signedFloor(floor, points[i]) < -floorMargin;
    let kind = shell.labels[i];
    if (below) kind = "floor";
    if (kind === "surface") audit.surface += 1;
    else if (kind === "faint") audit.faint += 1;
    else if (kind === "floor") audit.floor += 1;
    else audit.interior += 1;

    if (kind === "surface" || kind === "faint") {
      keep.push(ply.rows[i]);
      continue;
    }

    const nb = nearestSurface(i, points, shell.labels, colors, shell);
    if (!nb || nb.count < 2) {
      audit.dropped += 1;
      continue;
    }
    const c = colors[i];
    const dist = Math.hypot(c[0] - nb.avg[0], c[1] - nb.avg[1], c[2] - nb.avg[2]);
    if (dist > colorTau) {
      audit.dropped += 1;
      continue;
    }
    const row = ply.rows[i].slice();
    const q = points[nb.nearest.j];
    row[ply.ix] = q[0];
    row[ply.iy] = q[1];
    row[ply.iz] = q[2];
    setColor(ply, row, nb.avg);
    if (iScale >= 0) {
      row[iScale] -= 0.35;
      row[iScale + 1] -= 0.35;
      row[iScale + 2] -= 0.35;
    }
    keep.push(row);
    audit.snapped += 1;
  }

  return { rows: keep, floor, shell: { cell: shell.cell, diag: shell.diag }, audit };
}

function writePly(ply, rows, dest) {
  const header = ply.header.replace(/element vertex \d+/, `element vertex ${rows.length}`);
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  if (ply.ascii) {
    const body = rows.map((row) => row.map((v, i) => {
      const type = ply.props[i].type;
      if (type === "uchar" || type === "uint8") return String(Math.max(0, Math.min(255, Math.round(v))));
      return Number(v).toFixed(6);
    }).join(" ")).join("\n");
    fs.writeFileSync(dest, `${header}${body}\n`);
    return;
  }
  const stride = ply.props.reduce((s, p) => s + p.size, 0);
  const out = Buffer.alloc(Buffer.byteLength(header) + rows.length * stride);
  out.write(header, 0, "ascii");
  let cursor = Buffer.byteLength(header);
  for (const row of rows) {
    for (let i = 0; i < ply.props.length; i++) {
      const type = ply.props[i].type;
      const v = row[i];
      if (type === "uchar" || type === "uint8") out[cursor] = Math.max(0, Math.min(255, Math.round(v)));
      else if (type === "float" || type === "float32") {
        if (ply.little) out.writeFloatLE(v, cursor); else out.writeFloatBE(v, cursor);
      } else if (type === "double" || type === "float64") {
        if (ply.little) out.writeDoubleLE(v, cursor); else out.writeDoubleBE(v, cursor);
      } else if (ply.little) out.writeFloatLE(v, cursor);
      else out.writeFloatBE(v, cursor);
      cursor += ply.props[i].size;
    }
  }
  fs.writeFileSync(dest, out);
}

function orthoPpm(points, colors, axis, size = 320) {
  const a = axis === "x" ? 1 : 0;
  const b = axis === "z" ? 1 : 2;
  const depthAxis = axis === "x" ? 0 : axis === "y" ? 1 : 2;
  let minA = Infinity, minB = Infinity, maxA = -Infinity, maxB = -Infinity;
  for (const p of points) {
    if (p[a] < minA) minA = p[a]; if (p[a] > maxA) maxA = p[a];
    if (p[b] < minB) minB = p[b]; if (p[b] > maxB) maxB = p[b];
  }
  const padA = (maxA - minA) * 0.04 || 1;
  const padB = (maxB - minB) * 0.04 || 1;
  minA -= padA; maxA += padA; minB -= padB; maxB += padB;
  const zbuf = new Float32Array(size * size);
  zbuf.fill(-Infinity);
  const rgb = Buffer.alloc(size * size * 3, 12);
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    const u = Math.floor(((p[a] - minA) / (maxA - minA || 1)) * (size - 1));
    const v = Math.floor((1 - (p[b] - minB) / (maxB - minB || 1)) * (size - 1));
    if (u < 0 || v < 0 || u >= size || v >= size) continue;
    const depth = p[depthAxis];
    const idx = v * size + u;
    if (depth < zbuf[idx]) continue;
    zbuf[idx] = depth;
    const c = colors[i];
    rgb[idx * 3] = Math.round(c[0] * 255);
    rgb[idx * 3 + 1] = Math.round(c[1] * 255);
    rgb[idx * 3 + 2] = Math.round(c[2] * 255);
  }
  return Buffer.concat([Buffer.from(`P6\n${size} ${size}\n255\n`), rgb]);
}

export function writeOrthoThumbs(plyLike, destDir, prefix) {
  fs.mkdirSync(destDir, { recursive: true });
  const points = plyLike.rows.map((row) => [row[plyLike.ix], row[plyLike.iy], row[plyLike.iz]]);
  const colors = plyLike.rows.map((row) => colorOf(plyLike, row));
  const written = [];
  for (const axis of ["y", "z", "x"]) {
    const ppm = path.join(destDir, `${prefix}-${axis}.ppm`);
    const png = path.join(destDir, `${prefix}-${axis}.png`);
    fs.writeFileSync(ppm, orthoPpm(points, colors, axis));
    const convert = spawnSync("sips", ["-s", "format", "png", ppm, "--out", png], { encoding: "utf8" });
    written.push(convert.status === 0 ? png : ppm);
  }
  return written;
}

export function runResplatPass(src, dest, opts = {}) {
  const ply = loadSplatPly(src);
  const before = { ...ply };
  const result = resplatRows(ply, opts);
  const outPly = { ...ply, rows: result.rows };
  writePly(outPly, result.rows, dest);
  const auditPath = opts.auditPath || dest.replace(/\.ply$/i, ".audit.json");
  const audit = {
    version: 1,
    pass: "resplat-shell",
    createdAt: new Date().toISOString(),
    source: src,
    output: dest,
    inputCount: ply.rows.length,
    outputCount: result.rows.length,
    floor: { axis: result.floor.axis, normal: result.floor.normal, inliers: result.floor.inliers || 0 },
    cell: result.shell.cell,
    ...result.audit,
    note: "Interior/below-floor Gaussians matching neighborhood color snap to the shell; color outliers drop.",
  };
  fs.writeFileSync(auditPath, JSON.stringify(audit, null, 2) + "\n");
  let thumbs = [];
  if (opts.thumbsDir) {
    thumbs = [
      ...writeOrthoThumbs(before, opts.thumbsDir, "before"),
      ...writeOrthoThumbs(outPly, opts.thumbsDir, "after"),
    ];
  }
  return { ...audit, thumbs, auditPath };
}

export function writeAsciiSplatPly(dest, gaussians) {
  const lines = [
    "ply",
    "format ascii 1.0",
    `element vertex ${gaussians.length}`,
    "property float x",
    "property float y",
    "property float z",
    "property float f_dc_0",
    "property float f_dc_1",
    "property float f_dc_2",
    "property float opacity",
    "property float scale_0",
    "property float scale_1",
    "property float scale_2",
    "property float rot_0",
    "property float rot_1",
    "property float rot_2",
    "property float rot_3",
    "end_header",
  ];
  for (const g of gaussians) {
    const dc = rgbToDc(g.r, g.g, g.b);
    lines.push([g.x, g.y, g.z, dc[0], dc[1], dc[2], g.opacity ?? 6, -4, -4, -4, 1, 0, 0, 0].map((v) => Number(v).toFixed(5)).join(" "));
  }
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  fs.writeFileSync(dest, lines.join("\n") + "\n");
}
