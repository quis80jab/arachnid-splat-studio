// GEO track + tiles-key resolution for /api/geo/*.
//
// Merges a site's meta/geo.json (ENU origin, scale provenance) with its
// meta/frames.json (per-frame SRT lat/lon/baro) into one geo-referenced pose
// track, and prefers sparse_geo/ camera centres when that model parses.
//
// Honesty rules:
//  - Altitude defaults to origin_alt + (baro - baro[0]). The SRT barometer is
//    relative, so this is a height above the site origin, not an AMSL fix.
//  - sparse_geo camera centres are ENU-*oriented* but carry the model's own
//    origin, which is not required to be geo.json's enu_origin_llh. They are
//    anchored to the site origin by the median offset against the SRT track
//    and the fit residual is reported; a bad fit falls back to "srt" rather
//    than shipping a silently displaced track.

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { cameraCenter, cameraQuaternion, readImagesBin } from "./colmap-bin.mjs";
import { enuToWgs84, wgs84ToEnu } from "../public/geo-frame.js";

/** Fit residual above which the sparse anchor is not trustworthy (metres). */
export const SPARSE_ANCHOR_MAX_RMS_M = 30;
/** Minimum name-matched frames before the sparse anchor is attempted. */
export const SPARSE_ANCHOR_MIN_FRAMES = 8;

const DEFAULT_SECRETS_FILE = path.join(
  os.homedir(),
  "Library",
  "Mobile Documents",
  "com~apple~CloudDocs",
  "ARACHNID",
  "secrets",
  "arachnid-secrets.env"
);

/** Env var names checked, in order, for the Google 3D Tiles key. */
export const TILES_KEY_ENV = ["SPLAT_STUDIO_GOOGLE_TILES_KEY", "GOOGLE_MAPS_KEY"];

/** Parse `KEY=VALUE` lines. Blank lines, `#` comments, and `export ` prefixes are skipped. */
export function parseEnvFile(text) {
  const out = {};
  for (const raw of String(text || "").split(/\r?\n/)) {
    const line = raw.trim().replace(/^export\s+/, "");
    if (!line || line.startsWith("#")) continue;
    const eq = line.indexOf("=");
    if (eq <= 0) continue;
    const key = line.slice(0, eq).trim();
    if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(key)) continue;
    let value = line.slice(eq + 1).trim();
    if (
      value.length >= 2 &&
      ((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("'") && value.endsWith("'")))
    ) {
      value = value.slice(1, -1);
    }
    if (value) out[key] = value;
  }
  return out;
}

/**
 * Resolve the Google Photorealistic 3D Tiles key: process env first, then the
 * iCloud secrets file. Returns { key, source } — `key` is null when nothing is
 * configured, which is a supported state, not an error.
 */
export function resolveTilesKey({ env = process.env, secretsFile = DEFAULT_SECRETS_FILE } = {}) {
  for (const name of TILES_KEY_ENV) {
    const value = env?.[name];
    if (value) return { key: String(value), source: `env:${name}` };
  }
  const file = env?.SPLAT_STUDIO_SECRETS_FILE || secretsFile;
  try {
    if (file && fs.existsSync(file)) {
      const parsed = parseEnvFile(fs.readFileSync(file, "utf8"));
      for (const name of TILES_KEY_ENV) {
        if (parsed[name]) return { key: parsed[name], source: `file:${path.basename(file)}` };
      }
    }
  } catch {
    /* an unreadable secrets file is the same as no key */
  }
  return { key: null, source: null };
}

function readJsonIfPresent(file) {
  if (!fs.existsSync(file)) return null;
  return JSON.parse(fs.readFileSync(file, "utf8"));
}

/** Read meta/geo.json into { origin: [lat, lon, alt], scaleSource, alignment }. */
export function readGeoMeta(siteDir) {
  const geo = readJsonIfPresent(path.join(siteDir, "meta", "geo.json"));
  if (!geo) return null;
  const llh = geo.enu_origin_llh;
  if (!Array.isArray(llh) || llh.length < 3 || !llh.slice(0, 3).every(Number.isFinite)) return null;
  return {
    origin: [Number(llh[0]), Number(llh[1]), Number(llh[2])],
    scaleSource: geo.scale_source || null,
    gpsSigmaM: Number.isFinite(geo.gps_sigma_m) ? geo.gps_sigma_m : null,
    baroSigmaM: Number.isFinite(geo.baro_sigma_m) ? geo.baro_sigma_m : null,
    alignment: geo.enu_alignment || null,
  };
}

/** Read meta/frames.json (either `{frames: []}` or a bare array). */
export function readFramesMeta(siteDir) {
  const meta = readJsonIfPresent(path.join(siteDir, "meta", "frames.json"));
  if (!meta) return [];
  const frames = Array.isArray(meta) ? meta : meta.frames;
  return Array.isArray(frames) ? frames : [];
}

const sparseCache = new Map();

/**
 * Camera centres (and camera→world quaternions) from a COLMAP model dir,
 * keyed by image name. Cached on path + mtime + size — images.bin runs to tens
 * of megabytes and /api/geo/track is polled by the panel.
 */
export function readSparseCenters(modelDir) {
  const file = path.join(modelDir, "images.bin");
  if (!fs.existsSync(file)) return null;
  const st = fs.statSync(file);
  const stamp = `${file}\0${st.mtimeMs}\0${st.size}`;
  const hit = sparseCache.get(file);
  if (hit && hit.stamp === stamp) return hit.centers;
  const { images } = readImagesBin(file);
  const centers = new Map();
  for (const image of images) {
    centers.set(image.name, { center: cameraCenter(image), quaternion: cameraQuaternion(image) });
  }
  sparseCache.set(file, { stamp, centers });
  return centers;
}

function median(values) {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/**
 * Translation-only anchor of a model-frame track onto the GPS track. Both
 * arrays are parallel ENU triples. Returns { offset, rmsM, count } or null.
 */
export function anchorSparseToGps(modelPoints, gpsPoints) {
  const n = Math.min(modelPoints.length, gpsPoints.length);
  if (n < SPARSE_ANCHOR_MIN_FRAMES) return null;
  const offset = [0, 1, 2].map((axis) =>
    median(Array.from({ length: n }, (_, i) => gpsPoints[i][axis] - modelPoints[i][axis]))
  );
  let sum = 0;
  for (let i = 0; i < n; i += 1) {
    for (let axis = 0; axis < 3; axis += 1) {
      const residual = modelPoints[i][axis] + offset[axis] - gpsPoints[i][axis];
      sum += residual * residual;
    }
  }
  return { offset, rmsM: Math.sqrt(sum / n), count: n };
}

/**
 * Build the geo-referenced pose track for a site.
 *
 * Returns { ok, site, origin, source, scaleSource, count, frames, anchor,
 * note }. `ok:false` with a `note` when the site has no geo metadata — the
 * panel shows that rather than an empty canvas.
 */
export function buildGeoTrack(siteDir) {
  const site = path.resolve(siteDir);
  const geo = readGeoMeta(site);
  if (!geo) {
    return {
      ok: false,
      site,
      origin: null,
      source: null,
      count: 0,
      frames: [],
      note: "no meta/geo.json — run the georef stage to place this site on the earth",
    };
  }

  const raw = readFramesMeta(site);
  const usable = raw.filter((f) => Number.isFinite(f?.lat) && Number.isFinite(f?.lon));
  if (!usable.length) {
    return {
      ok: false,
      site,
      origin: { lat: geo.origin[0], lon: geo.origin[1], alt: geo.origin[2] },
      source: null,
      scaleSource: geo.scaleSource,
      count: 0,
      frames: [],
      note: "meta/frames.json has no lat/lon — no pose track to draw",
    };
  }

  const baro0 = Number.isFinite(usable[0].baro) ? usable[0].baro : 0;
  const gps = usable.map((f, index) => {
    const alt = geo.origin[2] + (Number.isFinite(f.baro) ? f.baro - baro0 : 0);
    return {
      name: String(f.name ?? `frame-${index}`),
      t: Number.isFinite(f.t) ? f.t : Number.isFinite(f.timestamp) ? f.timestamp : index,
      lat: Number(f.lat),
      lon: Number(f.lon),
      alt,
      enu: wgs84ToEnu(Number(f.lat), Number(f.lon), alt, geo.origin),
    };
  });

  let source = "srt";
  let anchor = null;
  let frames = gps;

  let centers = null;
  try {
    centers = readSparseCenters(path.join(site, "sparse_geo"));
  } catch (error) {
    anchor = { error: String(error?.message || error) };
  }

  if (centers) {
    const matched = [];
    for (const frame of gps) {
      const hit = centers.get(frame.name);
      if (hit) matched.push({ frame, hit });
    }
    const fit = anchorSparseToGps(
      matched.map((m) => m.hit.center),
      matched.map((m) => m.frame.enu)
    );
    if (fit && fit.rmsM <= SPARSE_ANCHOR_MAX_RMS_M) {
      source = "sparse_geo";
      anchor = {
        offsetEnuM: fit.offset.map((v) => Number(v.toFixed(4))),
        residualRmsM: Number(fit.rmsM.toFixed(3)),
        matchedFrames: fit.count,
        note: "sparse_geo camera centres anchored to enu_origin_llh by the median GPS offset",
      };
      frames = matched.map(({ frame, hit }) => {
        const enu = [
          hit.center[0] + fit.offset[0],
          hit.center[1] + fit.offset[1],
          hit.center[2] + fit.offset[2],
        ];
        const llh = enuToWgs84(enu, geo.origin);
        return {
          name: frame.name,
          t: frame.t,
          lat: llh.lat,
          lon: llh.lon,
          alt: llh.alt,
          enu,
          q: hit.quaternion,
        };
      });
    } else if (fit) {
      anchor = {
        rejected: true,
        residualRmsM: Number(fit.rmsM.toFixed(3)),
        matchedFrames: fit.count,
        note: `sparse_geo anchor residual ${fit.rmsM.toFixed(1)} m exceeds ${SPARSE_ANCHOR_MAX_RMS_M} m — using SRT GPS`,
      };
    }
  }

  frames.sort((a, b) => a.t - b.t || a.name.localeCompare(b.name));

  return {
    ok: true,
    site,
    origin: { lat: geo.origin[0], lon: geo.origin[1], alt: geo.origin[2] },
    source,
    scaleSource: geo.scaleSource,
    gpsSigmaM: geo.gpsSigmaM,
    baroSigmaM: geo.baroSigmaM,
    alignment: geo.alignment,
    altitudeModel: "enu_origin_alt + (baro - baro[0])",
    anchor,
    count: frames.length,
    frames,
  };
}
