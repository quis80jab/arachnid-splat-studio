// Geodetic frame math shared by the GEO panel (browser) and /api/geo/* (node).
//
// Pure functions on plain arrays — no three, no node. `lib/geo-track.mjs`
// imports this file so the server and the viewer cannot drift apart on what
// "ENU" means for a site.
//
// Convention: ECEF is WGS84 earth-centred/earth-fixed metres; ENU is the local
// tangent frame at a site origin, [east, north, up] metres.

export const WGS84_A = 6378137.0;
export const WGS84_F = 1 / 298.257223563;
export const WGS84_E2 = WGS84_F * (2 - WGS84_F);
const D2R = Math.PI / 180;
const R2D = 180 / Math.PI;

/** Geodetic lat/lon degrees + ellipsoidal height metres → ECEF [x, y, z]. */
export function wgs84ToEcef(lat, lon, alt = 0) {
  const la = Number(lat) * D2R;
  const lo = Number(lon) * D2R;
  const h = Number(alt) || 0;
  const sl = Math.sin(la);
  const cl = Math.cos(la);
  const n = WGS84_A / Math.sqrt(1 - WGS84_E2 * sl * sl);
  return [(n + h) * cl * Math.cos(lo), (n + h) * cl * Math.sin(lo), (n * (1 - WGS84_E2) + h) * sl];
}

/**
 * ECEF [x, y, z] → { lat, lon, alt }. Bowring's closed form; a couple of
 * Newton passes take the latitude below micrometre residual for any altitude
 * a drone reaches.
 */
export function ecefToWgs84(x, y, z) {
  const lon = Math.atan2(y, x);
  const p = Math.hypot(x, y);
  if (p < 1e-9) {
    const sign = z >= 0 ? 1 : -1;
    return { lat: sign * 90, lon: lon * R2D, alt: Math.abs(z) - WGS84_A * (1 - WGS84_F) };
  }
  const b = WGS84_A * (1 - WGS84_F);
  const ep2 = (WGS84_A * WGS84_A - b * b) / (b * b);
  const th = Math.atan2(WGS84_A * z, b * p);
  let lat = Math.atan2(
    z + ep2 * b * Math.sin(th) ** 3,
    p - WGS84_E2 * WGS84_A * Math.cos(th) ** 3
  );
  for (let i = 0; i < 3; i += 1) {
    const sl = Math.sin(lat);
    const n = WGS84_A / Math.sqrt(1 - WGS84_E2 * sl * sl);
    const alt = p / Math.cos(lat) - n;
    lat = Math.atan2(z, p * (1 - (WGS84_E2 * n) / (n + alt)));
  }
  const sl = Math.sin(lat);
  const n = WGS84_A / Math.sqrt(1 - WGS84_E2 * sl * sl);
  return { lat: lat * R2D, lon: lon * R2D, alt: p / Math.cos(lat) - n };
}

/** ENU basis vectors in ECEF at a geodetic origin. */
export function enuBasis(lat, lon) {
  const la = Number(lat) * D2R;
  const lo = Number(lon) * D2R;
  const sl = Math.sin(la);
  const cl = Math.cos(la);
  const so = Math.sin(lo);
  const co = Math.cos(lo);
  return {
    east: [-so, co, 0],
    north: [-sl * co, -sl * so, cl],
    up: [cl * co, cl * so, sl],
  };
}

/** ECEF point → ENU metres about `origin` = [lat, lon, alt]. */
export function ecefToEnu(ecef, origin) {
  const o = wgs84ToEcef(origin[0], origin[1], origin[2]);
  const d = [ecef[0] - o[0], ecef[1] - o[1], ecef[2] - o[2]];
  const b = enuBasis(origin[0], origin[1]);
  const dot = (v) => v[0] * d[0] + v[1] * d[1] + v[2] * d[2];
  return [dot(b.east), dot(b.north), dot(b.up)];
}

/** ENU metres about `origin` = [lat, lon, alt] → ECEF point. */
export function enuToEcef(enu, origin) {
  const o = wgs84ToEcef(origin[0], origin[1], origin[2]);
  const b = enuBasis(origin[0], origin[1]);
  return [
    o[0] + b.east[0] * enu[0] + b.north[0] * enu[1] + b.up[0] * enu[2],
    o[1] + b.east[1] * enu[0] + b.north[1] * enu[1] + b.up[1] * enu[2],
    o[2] + b.east[2] * enu[0] + b.north[2] * enu[1] + b.up[2] * enu[2],
  ];
}

/** Geodetic → ENU about `origin` = [lat, lon, alt]. */
export function wgs84ToEnu(lat, lon, alt, origin) {
  return ecefToEnu(wgs84ToEcef(lat, lon, alt), origin);
}

/** ENU about `origin` → { lat, lon, alt }. */
export function enuToWgs84(enu, origin) {
  const e = enuToEcef(enu, origin);
  return ecefToWgs84(e[0], e[1], e[2]);
}

/**
 * 3D Tiles / glTF container sniffing.
 *
 * Google's Photorealistic 3D Tiles hand back content URIs with no file
 * extension, so the container has to be read off the first four bytes rather
 * than the path. Returns "glb" | "b3dm" | "i3dm" | "pnts" | "cmpt" | "subt" |
 * "json" | null.
 */
export function sniffTileFormat(bytes) {
  if (!bytes) return null;
  const view =
    bytes instanceof Uint8Array
      ? bytes
      : ArrayBuffer.isView(bytes)
        ? new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength)
        : new Uint8Array(bytes);
  if (view.length < 4) return null;
  let magic = "";
  for (let i = 0; i < 4; i += 1) magic += String.fromCharCode(view[i]);
  if (magic === "glTF") return "glb";
  if (magic === "b3dm" || magic === "i3dm" || magic === "pnts" || magic === "cmpt" || magic === "subt") {
    return magic;
  }
  // JSON tilesets may lead with whitespace or a BOM.
  for (let i = 0; i < Math.min(view.length, 8); i += 1) {
    const c = view[i];
    if (c === 0x20 || c === 0x09 || c === 0x0a || c === 0x0d || c === 0xef || c === 0xbb || c === 0xbf) continue;
    return c === 0x7b ? "json" : null;
  }
  return null;
}

/**
 * Track colour ramp: dim white at t=0 → armed red at t=1, matching the studio
 * palette (`--dim` → `--armed`). Returns [r, g, b] in 0..1.
 */
export function trackColor(fraction) {
  const t = Math.min(1, Math.max(0, Number(fraction) || 0));
  const from = [0.42, 0.42, 0.42];
  const to = [1.0, 0.133, 0.0];
  return [
    from[0] + (to[0] - from[0]) * t,
    from[1] + (to[1] - from[1]) * t,
    from[2] + (to[2] - from[2]) * t,
  ];
}

/** Axis-aligned ENU bounds of a track, plus its centre and radius. */
export function trackBounds(frames) {
  const pts = (frames || []).map((f) => f?.enu).filter((p) => Array.isArray(p) && p.every(Number.isFinite));
  if (!pts.length) return null;
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (const p of pts) {
    for (let i = 0; i < 3; i += 1) {
      if (p[i] < min[i]) min[i] = p[i];
      if (p[i] > max[i]) max[i] = p[i];
    }
  }
  const center = [(min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2];
  const radius = Math.max(
    1,
    0.5 * Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2])
  );
  return { min, max, center, radius };
}
