// Minimal COLMAP sparse-model binary reader.
//
// Ported (not imported — it lives in another repo) from the poses/ contract's
// reader at orin-drone/splatstudio/main/poses/colmap-bin.mjs. Trimmed to what
// the GEO track needs: image identities, poses, and camera centres, without
// colmap or pycolmap installed.
//
// Little-endian throughout, matching COLMAP's reconstruction.cc writers:
//
//   images.bin   u64 count
//                per image: u32 image_id, f64 qw qx qy qz, f64 tx ty tz,
//                           u32 camera_id, char* name (NUL-terminated),
//                           u64 num_points2D,
//                           per point2D: f64 x, f64 y, i64 point3D_id

import fs from "node:fs";

// A corrupt or foreign file otherwise makes us loop on a garbage count.
const MAX_RECORDS = 5_000_000;

class Cursor {
  constructor(buf, label) {
    this.buf = buf;
    this.off = 0;
    this.label = label;
  }
  need(n) {
    if (this.off + n > this.buf.length) {
      throw new Error(`${this.label}: truncated — wanted ${n} bytes at offset ${this.off} of ${this.buf.length}`);
    }
  }
  u32() {
    this.need(4);
    const v = this.buf.readUInt32LE(this.off);
    this.off += 4;
    return v;
  }
  u64() {
    this.need(8);
    const v = this.buf.readBigUInt64LE(this.off);
    this.off += 8;
    if (v > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error(`${this.label}: implausible u64 ${v} at ${this.off - 8}`);
    return Number(v);
  }
  f64() {
    this.need(8);
    const v = this.buf.readDoubleLE(this.off);
    this.off += 8;
    return v;
  }
  cstring() {
    const end = this.buf.indexOf(0, this.off);
    if (end < 0) throw new Error(`${this.label}: unterminated name string at offset ${this.off}`);
    const s = this.buf.toString("utf8", this.off, end);
    this.off = end + 1;
    return s;
  }
  count() {
    const n = this.u64();
    if (n > MAX_RECORDS) throw new Error(`${this.label}: implausible record count ${n}`);
    return n;
  }
}

/**
 * Parse images.bin, seeking past each image's 2D observation block (24 bytes
 * per point) — a real model's 2D payload is most of the file and the track
 * only needs identities and poses.
 *
 * Returns { count, images: [{ imageId, qvec, tvec, cameraId, name }] }.
 */
export function readImagesBin(file) {
  const c = new Cursor(fs.readFileSync(file), `images.bin (${file})`);
  const count = c.count();
  const images = [];
  for (let i = 0; i < count; i += 1) {
    const imageId = c.u32();
    const qvec = [c.f64(), c.f64(), c.f64(), c.f64()]; // w x y z
    const tvec = [c.f64(), c.f64(), c.f64()];
    const cameraId = c.u32();
    const name = c.cstring();
    const numPoints2D = c.u64();
    c.need(numPoints2D * 24);
    c.off += numPoints2D * 24;
    images.push({ imageId, qvec, tvec, cameraId, name });
  }
  return { count, images };
}

/** World→camera rotation matrix from COLMAP's Hamilton quaternion (w x y z). */
export function rotationFromQvec(qvec) {
  const [w, x, y, z] = qvec;
  const n = Math.hypot(w, x, y, z) || 1;
  const [qw, qx, qy, qz] = [w / n, x / n, y / n, z / n];
  return [
    [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
    [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
    [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
  ];
}

/** Camera centre in world coordinates: C = -R(q)ᵀ · t. */
export function cameraCenter({ qvec, tvec }) {
  const R = rotationFromQvec(qvec);
  return [
    -(R[0][0] * tvec[0] + R[1][0] * tvec[1] + R[2][0] * tvec[2]),
    -(R[0][1] * tvec[0] + R[1][1] * tvec[1] + R[2][1] * tvec[2]),
    -(R[0][2] * tvec[0] + R[1][2] * tvec[1] + R[2][2] * tvec[2]),
  ];
}

/**
 * Camera→world rotation as a THREE-order quaternion [x, y, z, w].
 *
 * COLMAP's camera looks down +Z with +Y down; the viewer's frustum helper is
 * drawn in that same camera convention, so this is the raw Rᵀ with no axis
 * flip applied here.
 */
export function cameraQuaternion({ qvec }) {
  const R = rotationFromQvec(qvec);
  // Transpose of world→camera is camera→world.
  const m = [
    [R[0][0], R[1][0], R[2][0]],
    [R[0][1], R[1][1], R[2][1]],
    [R[0][2], R[1][2], R[2][2]],
  ];
  const trace = m[0][0] + m[1][1] + m[2][2];
  let x;
  let y;
  let z;
  let w;
  if (trace > 0) {
    const s = 0.5 / Math.sqrt(trace + 1);
    w = 0.25 / s;
    x = (m[2][1] - m[1][2]) * s;
    y = (m[0][2] - m[2][0]) * s;
    z = (m[1][0] - m[0][1]) * s;
  } else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) {
    const s = 2 * Math.sqrt(1 + m[0][0] - m[1][1] - m[2][2]);
    w = (m[2][1] - m[1][2]) / s;
    x = 0.25 * s;
    y = (m[0][1] + m[1][0]) / s;
    z = (m[0][2] + m[2][0]) / s;
  } else if (m[1][1] > m[2][2]) {
    const s = 2 * Math.sqrt(1 + m[1][1] - m[0][0] - m[2][2]);
    w = (m[0][2] - m[2][0]) / s;
    x = (m[0][1] + m[1][0]) / s;
    y = 0.25 * s;
    z = (m[1][2] + m[2][1]) / s;
  } else {
    const s = 2 * Math.sqrt(1 + m[2][2] - m[0][0] - m[1][1]);
    w = (m[1][0] - m[0][1]) / s;
    x = (m[0][2] + m[2][0]) / s;
    y = (m[1][2] + m[2][1]) / s;
    z = 0.25 * s;
  }
  return [x, y, z, w];
}
