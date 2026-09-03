// Multi-input MCAP assembler — the real body behind the `mcap-merge` node.
//
// A take is not one file. An XT2 flight is an RGB clip, a thermal clip from
// the second imager, sometimes a Z30 clip, and a `.srt` telemetry sidecar; the
// refined geometry only exists later, in a COLMAP `sparse_geo/` tree. This
// turns that pile into ONE indexed MCAP on the fleet's channel conventions,
// so every viewer that already plays a scan plays the assembly too.
//
// Channels (HANDOFF §5):
//   /xt2/color, /z30/color   arachnid.sensor.ColorImage    cdr, jpeg enum
//   /color/<n>               arachnid.sensor.ColorImage    a 3rd+ colour camera
//   /thermal/image           arachnid.sensor.ThermalImage  json, jpeg payload
//   /aircraft/telemetry      arachnid.meta.Telemetry       json
//   /aircraft/pose           arachnid.geometry.PoseStamped json  (SRT GPS)
//   /arachnid/pose_refined   arachnid.geometry.PoseStamped json  (sparse_geo)
//   /arachnid/meta/relay_info arachnid.meta.RelayInfo      json  (provenance)
//
// Honesty rules, in the same spirit as the depth/mesh runners:
//  - A pose source that was asked for and is not there is a REFUSAL, never a
//    quiet downgrade to the other one.
//  - SRT poses carry an identity rotation and say `orientation_source:"none"`.
//    The barometer is relative, so `alt` is a height above the first fix.
//  - Streams are aligned on wall clock when the containers carry one and on a
//    declared zero offset when they do not; which of the two happened is
//    written into the provenance message, not guessed at by the reader.

import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";
import { McapWriter } from "@mcap/core";
import { parseSrtMetadata } from "../public/srt-metadata.js";
import { cameraCenter, cameraQuaternion, readImagesBin } from "./colmap-bin.mjs";
import { validGps } from "./take-groups.mjs";

export const TOPIC_COLOR = { xt2: "/xt2/color", z30: "/z30/color" };
export const TOPIC_THERMAL = "/thermal/image";
export const TOPIC_TELEMETRY = "/aircraft/telemetry";
export const TOPIC_POSE = "/aircraft/pose";
export const TOPIC_POSE_REFINED = "/arachnid/pose_refined";
export const TOPIC_RELAY = "/arachnid/meta/relay_info";

export const SCHEMA_COLOR = "arachnid.sensor.ColorImage";
export const SCHEMA_THERMAL = "arachnid.sensor.ThermalImage";
export const SCHEMA_TELEMETRY = "arachnid.meta.Telemetry";
export const SCHEMA_POSE = "arachnid.geometry.PoseStamped";
export const SCHEMA_RELAY = "arachnid.meta.RelayInfo";

export const POSE_SOURCES = ["srt", "reconstruction", "both"];
export const DEFAULT_COLOR_FPS = 4;
/** The M256/XT2 thermal imagers run ~8–9 Hz; this subsamples unless raised. */
export const DEFAULT_THERMAL_FPS = 4;
/**
 * Each colour stream is a full ffmpeg extraction into its own staging dir, so
 * the bound is a real resource decision, not a schema one. It is not 2: a
 * take with three aircraft cameras is ordinary, and the list schema
 * (lib/videos.mjs) carries as many as the operator adds up to this.
 */
export const MAX_COLOR_STREAMS = 8;
export const STAGING_DIR = ".assemble-staging";

const VIDEO_EXT = /\.(mov|mp4|m4v|webm|mkv)$/i;

// ---------------------------------------------------------------------------
// CDR / JSON message bodies
// ---------------------------------------------------------------------------

/** ColorImage encoding enum, §1.3. The index IS the wire value. */
export const COLOR_ENCODINGS = ["bgr8", "rgb8", "bgra8", "jpeg"];

/** `u64 timestamp_ns | u16 frame_id_len | frame_id` — the shared CDR prefix. */
export function encodeCdrHeader(timestampNs, frameId) {
  const id = Buffer.from(String(frameId || ""), "utf8");
  const out = Buffer.alloc(10 + id.length);
  out.writeBigUInt64LE(BigInt(Math.round(timestampNs)), 0);
  out.writeUInt16LE(id.length, 8);
  id.copy(out, 10);
  return out;
}

/** `arachnid.sensor.ColorImage` CDR: header | u32 w | u32 h | u8 enc | blob32. */
export function encodeColorImage({ timestampNs, frameId, width, height, encoding = "jpeg", data }) {
  const enc = COLOR_ENCODINGS.indexOf(encoding);
  if (enc < 0) throw new Error(`ColorImage: unknown encoding "${encoding}"`);
  const head = encodeCdrHeader(timestampNs, frameId);
  const body = Buffer.alloc(13);
  body.writeUInt32LE(width >>> 0, 0);
  body.writeUInt32LE(height >>> 0, 4);
  body.writeUInt8(enc, 8);
  body.writeUInt32LE(data.length >>> 0, 9);
  return Buffer.concat([head, body, data]);
}

/** ThermalImage stays a JSON payload even on a cdr-stamped file (§1.2). */
export function encodeThermalImage({ timestampNs, frameId, width, height, data, encoding = "jpeg" }) {
  return Buffer.from(
    JSON.stringify({
      timestamp_ns: Math.round(timestampNs),
      frame_id: frameId,
      width,
      height,
      encoding,
      data: data.toString("base64"),
    })
  );
}

function jsonMessage(object) {
  return Buffer.from(JSON.stringify(object));
}

const SCHEMA_DOCS = {
  [SCHEMA_COLOR]: {
    type: "object",
    properties: {
      timestamp_ns: { type: "integer" },
      frame_id: { type: "string" },
      width: { type: "integer" },
      height: { type: "integer" },
      encoding: { type: "string", enum: COLOR_ENCODINGS },
      data: { type: "string", contentEncoding: "base64" },
    },
  },
  [SCHEMA_THERMAL]: {
    type: "object",
    properties: {
      timestamp_ns: { type: "integer" },
      frame_id: { type: "string" },
      width: { type: "integer" },
      height: { type: "integer" },
      encoding: { type: "string" },
      data: { type: "string", contentEncoding: "base64" },
    },
  },
  [SCHEMA_POSE]: {
    type: "object",
    properties: {
      timestamp_ns: { type: "integer" },
      frame_id: { type: "string" },
      translation: { type: "object", properties: { x: { type: "number" }, y: { type: "number" }, z: { type: "number" } } },
      rotation: {
        type: "object",
        properties: { x: { type: "number" }, y: { type: "number" }, z: { type: "number" }, w: { type: "number" } },
      },
      orientation_source: { type: "string" },
    },
  },
  [SCHEMA_TELEMETRY]: {
    type: "object",
    properties: {
      timestamp_ns: { type: "integer" },
      t: { type: "number" },
      lat: { type: ["number", "null"] },
      lon: { type: ["number", "null"] },
      alt: { type: ["number", "null"] },
      baro: { type: ["number", "null"] },
      recorded_at: { type: ["string", "null"] },
      fields: { type: "object" },
    },
  },
  [SCHEMA_RELAY]: {
    type: "object",
    properties: {
      timestamp_ns: { type: "integer" },
      scan_id: { type: "string" },
      host: { type: "string" },
      recorder_version: { type: "string" },
      inputs: { type: "array" },
      alignment: { type: "object" },
    },
  },
  "arachnid.calibration.CameraSet": {
    type: "object",
    properties: {
      timestamp_ns: { type: "integer" },
      frame_id: { type: "string" },
      cameras: { type: "array" },
      alignment: { type: "array" },
    },
  },
};

export const TOPIC_CALIBRATION = "/arachnid/calibration";
export const SCHEMA_CALIBRATION = "arachnid.calibration.CameraSet";

/**
 * Per-rig camera facts. Only VERIFIED values live here — an unknown is an
 * explicit null with a note, never an invented number. Spatial alignment
 * pairs are keyed "<from>:<to>"; an `align-*.json` in the site overrides.
 */
export const CALIBRATION_REGISTRY = {
  cameras: {
    m256: { hfov_deg: 54.2, basis: "fitted 2026-08 thermal↔RGB band calibration (Orin rig)" },
    "xt2-thermal": { hfov_deg: null, basis: "lens-dependent (9/13/19 mm variants) — supply align-*.json" },
    "xt2-wide": { hfov_deg: null, basis: "unverified — supply align-*.json or CameraInfo" },
    z30: { hfov_deg: null, basis: "zoom lens — focal varies per take" },
  },
  alignment: {
    "m256:d455-color": {
      type: "mount-angles",
      yaw_deg: 2.2,
      pitch_deg: -2.4,
      basis: "fitted 2026-08 thermal↔RGB band calibration (Orin rig)",
    },
  },
};

/** Guarded read of every align-*.json in the site — per-take overrides. */
export function readAlignOverrides(siteDir) {
  let names = [];
  try {
    names = fs.readdirSync(siteDir).filter((name) => /^align-.*\.json$/i.test(name));
  } catch {
    return [];
  }
  const out = [];
  for (const name of names.sort()) {
    try {
      out.push({ type: "align-file", file: name, values: JSON.parse(fs.readFileSync(path.join(siteDir, name), "utf8")) });
    } catch {
      /* a corrupt align file must not fail the assembly */
    }
  }
  return out;
}

/**
 * The take's calibration message: per-camera intrinsics where a verified
 * HFOV exists (fx = (w/2)/tan(hfov/2)), registry alignment for the camera
 * pairs this take actually carries, and any align-*.json overrides.
 */
export function resolveCalibration(streams, siteDir) {
  const cameras = streams.map((stream) => {
    const key = stream.kind === "thermal" ? "xt2-thermal" : stream.camera === "xt2" ? "xt2-wide" : stream.camera;
    const registry = CALIBRATION_REGISTRY.cameras[key] || null;
    const width = stream.probe?.width ?? null;
    const height = stream.probe?.height ?? null;
    let intrinsics = null;
    let basis = registry?.basis || "unknown";
    if (registry?.hfov_deg != null && width && height) {
      const fx = width / 2 / Math.tan((registry.hfov_deg * Math.PI) / 360);
      intrinsics = { fx, fy: fx, cx: width / 2, cy: height / 2 };
      basis = `hfov ${registry.hfov_deg}° · ${registry.basis}`;
    }
    return { camera: stream.camera, topic: stream.topic, width, height, intrinsics, intrinsics_basis: basis };
  });

  const present = new Set(cameras.map((camera) => camera.camera));
  const alignment = Object.entries(CALIBRATION_REGISTRY.alignment)
    .filter(([pair]) => pair.split(":").every((camera) => present.has(camera)))
    .map(([pair, values]) => ({ pair, ...values }));
  alignment.push(...readAlignOverrides(siteDir));
  return { cameras, alignment };
}

// ---------------------------------------------------------------------------
// ffmpeg / ffprobe
// ---------------------------------------------------------------------------

function run(command, args, { maxBytes = 4 << 20 } = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(command, args, { stdio: ["ignore", "pipe", "pipe"] });
    const out = [];
    const err = [];
    let outBytes = 0;
    child.stdout.on("data", (d) => {
      if (outBytes < maxBytes) out.push(d);
      outBytes += d.length;
    });
    child.stderr.on("data", (d) => err.push(d));
    child.on("error", (error) =>
      reject(
        new Error(
          error.code === "ENOENT"
            ? `${command} is not on PATH — the assembler shells out to ffmpeg`
            : `${command}: ${error.message}`
        )
      )
    );
    child.on("close", (code) =>
      code === 0
        ? resolve({ stdout: Buffer.concat(out).toString("utf8"), stderr: Buffer.concat(err).toString("utf8") })
        : reject(
            Object.assign(new Error(`${command} exited ${code}: ${Buffer.concat(err).toString("utf8").trim().split("\n").pop()}`), {
              code,
            })
          )
    );
  });
}

/**
 * Container facts we are willing to act on: duration, frame size, and the
 * creation wall clock when the muxer wrote one. A file ffprobe cannot open is
 * a refusal here, before a single frame is extracted.
 */
export async function probeVideo(file, { runner = run } = {}) {
  if (!fs.existsSync(file)) throw new Error(`assemble refused: video not found — ${file}`);
  let parsed;
  try {
    const { stdout } = await runner("ffprobe", [
      "-v",
      "error",
      "-select_streams",
      "v:0",
      "-show_entries",
      "stream=width,height,avg_frame_rate,codec_name:format=duration:format_tags=creation_time",
      "-of",
      "json",
      file,
    ]);
    parsed = JSON.parse(stdout);
  } catch (error) {
    throw new Error(`assemble refused: ffprobe cannot read ${path.basename(file)} — ${error.message}`);
  }
  const stream = parsed?.streams?.[0];
  if (!stream?.width || !stream?.height) {
    throw new Error(`assemble refused: ${path.basename(file)} has no readable video stream`);
  }
  const created = parsed?.format?.tags?.creation_time || null;
  const createdMs = created ? Date.parse(created) : NaN;
  const [num, den] = String(stream.avg_frame_rate || "0/1").split("/").map(Number);
  return {
    path: file,
    width: stream.width,
    height: stream.height,
    codec: stream.codec_name || null,
    durationSec: Number(parsed?.format?.duration) || null,
    nativeFps: den ? Number((num / den).toFixed(3)) : null,
    creationTime: created,
    creationMs: Number.isFinite(createdMs) ? createdMs : null,
  };
}

/**
 * Extract JPEGs at `fps` into `destDir`; returns the sorted file names.
 *
 * `threads` is not a micro-optimisation: pulling 2 Hz out of a 4K clip still
 * decodes every frame, and this app runs on the same Mac as a training job.
 * `SPLAT_STUDIO_FFMPEG_THREADS` caps the decode so an assembly stays a
 * background cost.
 */
export async function extractJpegs(
  file,
  destDir,
  { fps, maxFrames = 0, maxWidth = 1280, threads = null, runner = run, log } = {}
) {
  fs.rmSync(destDir, { recursive: true, force: true });
  fs.mkdirSync(destDir, { recursive: true });
  const limit = Number(threads ?? process.env.SPLAT_STUDIO_FFMPEG_THREADS ?? 0);
  const args = ["-nostdin", "-hide_banner", "-loglevel", "error", "-y"];
  if (limit > 0) args.push("-threads", String(limit));
  args.push("-i", file, "-vf", `fps=${fps},scale='min(${maxWidth},iw)':-2`);
  if (maxFrames > 0) args.push("-frames:v", String(maxFrames));
  args.push("-q:v", "4", path.join(destDir, "%05d.jpg"));
  log?.(
    `ffmpeg ${path.basename(file)} → ${fps} fps, max ${maxWidth}px` +
      `${maxFrames ? `, cap ${maxFrames}` : ""}${limit > 0 ? `, ${limit} threads` : ""}`
  );
  await runner("ffmpeg", args);
  const names = fs.readdirSync(destDir).filter((n) => /\.jpe?g$/i.test(n)).sort();
  if (!names.length) throw new Error(`assemble refused: ffmpeg produced no frames from ${path.basename(file)}`);
  return names;
}

/** JPEG SOF dimensions — the extracted size, not the container's. */
export function jpegSize(bytes) {
  let i = 2;
  while (i + 9 < bytes.length) {
    if (bytes[i] !== 0xff) {
      i += 1;
      continue;
    }
    const marker = bytes[i + 1];
    if (marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc) {
      return { height: bytes.readUInt16BE(i + 5), width: bytes.readUInt16BE(i + 7) };
    }
    if (marker === 0xd8 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) {
      i += 2;
      continue;
    }
    i += 2 + bytes.readUInt16BE(i + 2);
  }
  return null;
}

// ---------------------------------------------------------------------------
// Pose sources
// ---------------------------------------------------------------------------

/**
 * SRT cues → the take's wall-clock start and per-cue ENU fixes.
 *
 * DJI writes local wall clock with no zone, so `2026-08-29 21:30:12` is
 * parsed as local time — the drone's clock and this Mac's are the same clock.
 */
export function readSrtTrack(srtPath) {
  if (!fs.existsSync(srtPath)) throw new Error(`assemble refused: SRT not found — ${srtPath}`);
  const cues = parseSrtMetadata(fs.readFileSync(srtPath, "utf8"));
  if (!cues.length) throw new Error(`assemble refused: ${path.basename(srtPath)} has no parseable cues`);
  const fixes = cues.filter((cue) => cue.latitude != null && cue.longitude != null);
  const recorded = cues.find((cue) => cue.recordedAt)?.recordedAt || null;
  const startMs = recorded ? Date.parse(recorded) : NaN;
  return {
    path: srtPath,
    cues,
    fixCount: fixes.length,
    recordedAt: recorded,
    startMs: Number.isFinite(startMs) ? startMs : null,
  };
}

/**
 * sparse_geo camera centres + orientations, timestamped from the tree's own
 * meta/frames.json. Only frames that appear in BOTH win — an image the model
 * dropped has no refined pose and gets none invented for it.
 */
export function readReconstructionTrack(treeDir) {
  const imagesBin = path.join(treeDir, "sparse_geo", "images.bin");
  const framesJson = path.join(treeDir, "meta", "frames.json");
  if (!fs.existsSync(imagesBin)) {
    throw new Error(`assemble refused: no sparse_geo/images.bin under ${treeDir} — run poses + georef first`);
  }
  if (!fs.existsSync(framesJson)) {
    throw new Error(`assemble refused: no meta/frames.json under ${treeDir} — refined poses would have no timestamps`);
  }
  const doc = JSON.parse(fs.readFileSync(framesJson, "utf8"));
  const frames = Array.isArray(doc) ? doc : doc.frames;
  if (!Array.isArray(frames) || !frames.length) {
    throw new Error(`assemble refused: ${framesJson} carries no frames`);
  }
  const times = new Map();
  for (const [index, frame] of frames.entries()) {
    const name = String(frame?.name ?? "");
    if (!name) continue;
    const t = Number.isFinite(frame?.t) ? frame.t : Number.isFinite(frame?.timestamp) ? frame.timestamp : index;
    times.set(name, t);
  }
  const { images } = readImagesBin(imagesBin);
  const poses = [];
  for (const image of images) {
    const t = times.get(image.name);
    if (t == null) continue;
    poses.push({ name: image.name, t, center: cameraCenter(image), quaternion: cameraQuaternion(image) });
  }
  if (!poses.length) {
    throw new Error(
      `assemble refused: none of ${images.length} sparse_geo images match a name in meta/frames.json — wrong tree for this take`
    );
  }
  poses.sort((a, b) => a.t - b.t);
  return { dir: treeDir, poses, modelImages: images.length, manifestFrames: frames.length };
}

// ---------------------------------------------------------------------------
// Time alignment
// ---------------------------------------------------------------------------

/**
 * The take's t0, in epoch ms, and where it came from.
 *
 * The SRT's own recorded wall clock wins: it is the only stamp written by the
 * aircraft rather than by a muxer. The container's `creation_time` is second.
 * Falling back to the assembly clock is allowed but is stamped as such, so a
 * consumer can tell a real take time from "whenever this was assembled".
 */
export function takeStartMs(srtTrack, primaryProbe, now = Date.now()) {
  if (srtTrack?.startMs != null) return { t0Ms: srtTrack.startMs, t0Source: "srt-recorded-at" };
  if (primaryProbe?.creationMs != null) return { t0Ms: primaryProbe.creationMs, t0Source: "container-creation-time" };
  return { t0Ms: now, t0Source: "assembly-clock" };
}

/**
 * Seconds to add to a secondary stream's PTS so it lands on the take's clock.
 *
 * Two containers from the same flight are aligned by their own creation
 * stamps when both carry one. When either does not, the offset is zero AND
 * says `assumed-same-start` — the thermal twin of an XT2 clip starts within a
 * frame of it, but that is an assumption and it is written down as one.
 */
export function alignmentOffsetSec(primaryProbe, probe) {
  if (!probe) return { sec: 0, basis: "none" };
  if (probe === primaryProbe) return { sec: 0, basis: "primary" };
  if (probe.creationMs != null && primaryProbe?.creationMs != null) {
    return { sec: (probe.creationMs - primaryProbe.creationMs) / 1000, basis: "container-creation-time" };
  }
  return { sec: 0, basis: "assumed-same-start" };
}

// ---------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------

/** IWritable over a file descriptor — @mcap/nodejs is not a dependency here. */
function fileWritable(filePath) {
  const fd = fs.openSync(filePath, "w");
  let position = 0n;
  return {
    position: () => position,
    async write(data) {
      fs.writeSync(fd, data, 0, data.length, Number(position));
      position += BigInt(data.length);
    },
    close: () => fs.closeSync(fd),
  };
}

/**
 * The channel a colour camera writes on. The two named cameras keep the
 * channels every existing viewer already reads; a third camera is numbered
 * by its place in the take, which is the only stable name it has.
 */
export function colorTopicFor(camera) {
  if (TOPIC_COLOR[camera]) return TOPIC_COLOR[camera];
  const numbered = /^color(\d+)$/.exec(String(camera || ""));
  return numbered ? `/color/${numbered[1]}` : `/${camera}/color`;
}

/** Camera name for a stream the caller did not name, by list position. */
export function defaultColorCamera(index) {
  if (index === 0) return "xt2";
  if (index === 1) return "z30";
  return `color${index + 1}`;
}

function normaliseColorInputs(colors) {
  const list = (Array.isArray(colors) ? colors : colors ? [colors] : [])
    .map((entry) => (typeof entry === "string" ? { path: entry } : { ...entry }))
    .filter((entry) => entry.path);
  if (list.length > MAX_COLOR_STREAMS) {
    throw new Error(`assemble refused: ${list.length} colour videos — the contract carries at most ${MAX_COLOR_STREAMS}`);
  }
  const seenPaths = new Set();
  const seenTopics = new Map();
  return list.map((entry, index) => {
    const camera = entry.camera || defaultColorCamera(index);
    if (!VIDEO_EXT.test(entry.path)) {
      throw new Error(`assemble refused: ${path.basename(entry.path)} is not a video container`);
    }
    // The same file twice would double every frame on two channels; that is
    // a mis-built list, not something to quietly de-duplicate.
    if (seenPaths.has(entry.path)) {
      throw new Error(`assemble refused: ${path.basename(entry.path)} is listed twice as a colour video`);
    }
    seenPaths.add(entry.path);
    const topic = entry.topic || colorTopicFor(camera);
    if (seenTopics.has(topic)) {
      throw new Error(
        `assemble refused: ${path.basename(entry.path)} and ${path.basename(seenTopics.get(topic))} both claim ${topic}`
      );
    }
    seenTopics.set(topic, entry.path);
    return { ...entry, camera, topic };
  });
}

/**
 * Assemble one MCAP out of N colour videos, one thermal video, and a pose
 * source. Returns the write report; throws — visibly — on every input the
 * caller asked for and the disk cannot supply.
 */
export async function assembleMcap(options = {}) {
  const {
    siteDir,
    out,
    thermal = null,
    poseSource = "srt",
    srt = null,
    reconstruction = null,
    fps = DEFAULT_COLOR_FPS,
    thermalFps = null,
    maxFrames = 0,
    maxWidth = 1280,
    ffmpegThreads = null,
    scanId = null,
    keepStaging = false,
    log = () => {},
  } = options;

  if (!siteDir) throw new Error("assemble refused: no site directory");
  if (!POSE_SOURCES.includes(poseSource)) {
    throw new Error(`assemble refused: poseSource must be one of ${POSE_SOURCES.join(" | ")}`);
  }
  const colors = normaliseColorInputs(options.colors ?? options.color);
  const thermalInput = thermal ? (typeof thermal === "string" ? { path: thermal } : { ...thermal }) : null;
  if (!colors.length && !thermalInput) {
    throw new Error("assemble refused: no colour or thermal video — there is nothing to assemble");
  }

  const wantSrt = poseSource === "srt" || poseSource === "both";
  const wantRecon = poseSource === "reconstruction" || poseSource === "both";
  if (wantSrt && !srt) throw new Error('assemble refused: poseSource "srt" needs an .srt file and none was given');
  if (wantRecon && !reconstruction) {
    throw new Error('assemble refused: poseSource "reconstruction" needs a poses tree and none was given');
  }

  const srtTrack = wantSrt ? readSrtTrack(srt) : null;
  if (wantSrt && !srtTrack.fixCount) {
    throw new Error(`assemble refused: ${path.basename(srt)} has ${srtTrack.cues.length} cues but no GPS fixes`);
  }
  const reconTrack = wantRecon ? readReconstructionTrack(reconstruction) : null;

  const probes = [];
  for (const stream of colors) probes.push([stream, await probeVideo(stream.path)]);
  const thermalProbe = thermalInput ? await probeVideo(thermalInput.path) : null;

  // --- time base -----------------------------------------------------------
  const primary = probes[0]?.[1] || thermalProbe;
  const { t0Ms, t0Source } = takeStartMs(srtTrack, primary);
  const t0Ns = Math.round(t0Ms) * 1e6;
  const offsetFor = (probe) => alignmentOffsetSec(primary, probe);

  const outPath = path.isAbsolute(out || "")
    ? out
    : path.resolve(siteDir, out || path.join("inputs", "assembled.mcap"));
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  const staging = path.join(siteDir, STAGING_DIR);
  fs.rmSync(staging, { recursive: true, force: true });

  // --- frame extraction ----------------------------------------------------
  const streams = [];
  try {
    for (const [stream, probe] of probes) {
      const dir = path.join(staging, stream.camera);
      const streamFps = Number(stream.fps ?? fps) || DEFAULT_COLOR_FPS;
      const names = await extractJpegs(stream.path, dir, { fps: streamFps, maxFrames, maxWidth, threads: ffmpegThreads, log });
      const offset = offsetFor(probe);
      streams.push({
        kind: "color",
        camera: stream.camera,
        topic: stream.topic,
        frameId: `${stream.camera}_color_optical`,
        dir,
        names,
        fps: streamFps,
        offset,
        probe,
      });
      log(`${stream.camera} · ${names.length} frames @ ${streamFps} Hz · offset ${offset.sec.toFixed(3)}s (${offset.basis})`);
    }
    if (thermalInput) {
      const dir = path.join(staging, "thermal");
      const streamFps = Number(thermalInput.fps ?? thermalFps ?? fps) || DEFAULT_THERMAL_FPS;
      const names = await extractJpegs(thermalInput.path, dir, { fps: streamFps, maxFrames, maxWidth, threads: ffmpegThreads, log });
      const offset = offsetFor(thermalProbe);
      streams.push({
        kind: "thermal",
        camera: "thermal",
        topic: thermalInput.topic || TOPIC_THERMAL,
        frameId: "thermal_optical",
        dir,
        names,
        fps: streamFps,
        offset,
        probe: thermalProbe,
      });
      log(`thermal · ${names.length} frames @ ${streamFps} Hz · offset ${offset.sec.toFixed(3)}s (${offset.basis})`);
    }

    // --- event list (descriptors only; JPEG bytes are read at write time) ---
    const events = [];
    for (const stream of streams) {
      stream.names.forEach((name, index) => {
        const t = stream.offset.sec + index / stream.fps;
        events.push({ t, stream, file: path.join(stream.dir, name) });
      });
    }
    if (srtTrack) {
      for (const cue of srtTrack.cues) {
        events.push({ t: cue.start, kind: "telemetry", cue });
        if (cue.latitude != null && cue.longitude != null) events.push({ t: cue.start, kind: "pose", cue });
      }
    }
    if (reconTrack) {
      for (const pose of reconTrack.poses) events.push({ t: pose.t, kind: "pose_refined", pose });
    }
    if (!events.length) throw new Error("assemble refused: nothing to write — zero frames and zero poses");
    events.sort((a, b) => a.t - b.t);

    // --- write ---------------------------------------------------------------
    const writable = fileWritable(outPath);
    const writer = new McapWriter({
      writable,
      useStatistics: true,
      useChunks: true,
      useChunkIndex: true,
      useMessageIndex: true,
      useSummaryOffsets: true,
      chunkSize: 4 * 1024 * 1024,
    });
    await writer.start({ profile: "arachnid", library: "splat-studio/assembler" });

    const schemaIds = new Map();
    const registerSchema = async (name) => {
      if (schemaIds.has(name)) return schemaIds.get(name);
      const id = await writer.registerSchema({
        name,
        encoding: "jsonschema",
        data: Buffer.from(JSON.stringify(SCHEMA_DOCS[name] || { type: "object" })),
      });
      schemaIds.set(name, id);
      return id;
    };
    const channel = async (topic, schema, messageEncoding) =>
      writer.registerChannel({
        topic,
        schemaId: await registerSchema(schema),
        messageEncoding,
        metadata: new Map(),
      });

    const relayChannel = await channel(TOPIC_RELAY, SCHEMA_RELAY, "json");
    const calibrationChannel = await channel(TOPIC_CALIBRATION, SCHEMA_CALIBRATION, "json");
    for (const stream of streams) {
      stream.channelId =
        stream.kind === "thermal"
          ? await channel(stream.topic, SCHEMA_THERMAL, "json")
          : await channel(stream.topic, SCHEMA_COLOR, "cdr");
    }
    const telemetryChannel = srtTrack ? await channel(TOPIC_TELEMETRY, SCHEMA_TELEMETRY, "json") : null;
    const poseChannel = srtTrack ? await channel(TOPIC_POSE, SCHEMA_POSE, "json") : null;
    const refinedChannel = reconTrack ? await channel(TOPIC_POSE_REFINED, SCHEMA_POSE, "json") : null;

    // The aircraft stamps LOCAL time (SRT unzoned, container with a bogus Z).
    // Message times stay on that one consistent clock; the first GPS fix is
    // recorded so a consumer with a timezone database can resolve true UTC —
    // an estimate is never silently substituted for it.
    const firstFix = srtTrack?.cues?.find((cue) => validGps({ lat: cue.latitude, lon: cue.longitude })) || null;
    const t0Clock = t0Source === "assembly-clock" ? "utc" : "aircraft-local-unzoned";

    const provenance = {
      timestamp_ns: t0Ns,
      scan_id: scanId || path.basename(outPath, ".mcap"),
      host: "splat-studio",
      recorder_version: "splat-studio/assembler/1.0.0",
      t0_ns: t0Ns,
      t0_source: t0Source,
      t0_clock: t0Clock,
      t0_gps: firstFix ? { lat: firstFix.latitude, lon: firstFix.longitude } : null,
      t0_iso: new Date(t0Ms).toISOString(),
      pose_source: poseSource,
      pose_frame: "enu",
      pose_convention: "translation x=east y=north z=up, metres from the first SRT fix",
      altitude_model: "relative to the first fix — the SRT barometer is not an AMSL height",
      inputs: [
        ...streams.map((stream) => ({
          role: stream.kind === "thermal" ? "thermal" : stream.camera,
          // Which physical camera this channel is; for a numbered colour
          // stream the topic alone does not say it.
          camera: stream.camera,
          topic: stream.topic,
          file: path.basename(stream.probe?.path || ""),
          frames: stream.names.length,
          fps: stream.fps,
          offset_sec: Number(stream.offset.sec.toFixed(3)),
          offset_basis: stream.offset.basis,
          source_size: stream.probe ? `${stream.probe.width}x${stream.probe.height}` : null,
          source_fps: stream.probe?.nativeFps ?? null,
          duration_sec: stream.probe?.durationSec ?? null,
        })),
        ...(srtTrack
          ? [{ role: "srt", file: path.basename(srtTrack.path), cues: srtTrack.cues.length, fixes: srtTrack.fixCount }]
          : []),
        ...(reconTrack
          ? [
              {
                role: "reconstruction",
                dir: reconTrack.dir,
                poses: reconTrack.poses.length,
                model_images: reconTrack.modelImages,
                manifest_frames: reconTrack.manifestFrames,
              },
            ]
          : []),
      ],
    };
    await writer.addMessage({
      channelId: relayChannel,
      sequence: 0,
      logTime: BigInt(t0Ns),
      publishTime: BigInt(t0Ns),
      data: jsonMessage(provenance),
    });

    // Camera intrinsics + cross-camera spatial alignment, once at t0 — the
    // spatial half of the alignment story (offsets above are the temporal
    // half). Values come from the per-rig registry; align-*.json overrides.
    const calibration = resolveCalibration(streams, siteDir);
    await writer.addMessage({
      channelId: calibrationChannel,
      sequence: 0,
      logTime: BigInt(t0Ns),
      publishTime: BigInt(t0Ns),
      data: jsonMessage({ timestamp_ns: t0Ns, frame_id: "calibration", ...calibration }),
    });

    const counts = new Map();
    const bump = (topic) => counts.set(topic, (counts.get(topic) || 0) + 1);
    let sequence = 1;
    let lastNs = t0Ns;

    for (const event of events) {
      // A negative stream offset would otherwise push a frame before the file's
      // own start time; clamping keeps log times monotonic for the index.
      const ns = Math.max(lastNs, Math.round(t0Ns + event.t * 1e9));
      lastNs = ns;
      const logTime = BigInt(ns);
      if (event.stream) {
        const bytes = fs.readFileSync(event.file);
        const size = jpegSize(bytes) || { width: event.stream.probe?.width || 0, height: event.stream.probe?.height || 0 };
        const data =
          event.stream.kind === "thermal"
            ? encodeThermalImage({ timestampNs: ns, frameId: event.stream.frameId, ...size, data: bytes })
            : encodeColorImage({ timestampNs: ns, frameId: event.stream.frameId, ...size, encoding: "jpeg", data: bytes });
        await writer.addMessage({ channelId: event.stream.channelId, sequence: sequence++, logTime, publishTime: logTime, data });
        bump(event.stream.topic);
      } else if (event.kind === "telemetry") {
        await writer.addMessage({
          channelId: telemetryChannel,
          sequence: sequence++,
          logTime,
          publishTime: logTime,
          data: jsonMessage({
            timestamp_ns: ns,
            t: event.cue.start,
            lat: event.cue.latitude,
            lon: event.cue.longitude,
            alt: event.cue.altitude,
            baro: event.cue.barometer,
            recorded_at: event.cue.recordedAt,
            fields: event.cue.fields,
          }),
        });
        bump(TOPIC_TELEMETRY);
      } else if (event.kind === "pose") {
        const pose = event.cue.pose || { east: 0, north: 0, up: 0 };
        await writer.addMessage({
          channelId: poseChannel,
          sequence: sequence++,
          logTime,
          publishTime: logTime,
          data: jsonMessage({
            timestamp_ns: ns,
            frame_id: "enu",
            translation: { x: pose.east, y: pose.north, z: pose.up },
            rotation: { x: 0, y: 0, z: 0, w: 1 },
            orientation_source: "none",
          }),
        });
        bump(TOPIC_POSE);
      } else if (event.kind === "pose_refined") {
        const [qx, qy, qz, qw] = event.pose.quaternion;
        await writer.addMessage({
          channelId: refinedChannel,
          sequence: sequence++,
          logTime,
          publishTime: logTime,
          data: jsonMessage({
            timestamp_ns: ns,
            frame_id: "sparse_geo",
            name: event.pose.name,
            translation: { x: event.pose.center[0], y: event.pose.center[1], z: event.pose.center[2] },
            rotation: { x: qx, y: qy, z: qz, w: qw },
            orientation_source: "sparse_geo",
          }),
        });
        bump(TOPIC_POSE_REFINED);
      }
    }

    await writer.end();
    writable.close();

    const bytes = fs.statSync(outPath).size;
    const report = {
      ok: true,
      out: outPath,
      relativePath: path.relative(siteDir, outPath).split(path.sep).join("/"),
      bytes,
      messages: sequence,
      startNs: t0Ns,
      endNs: lastNs,
      durationSec: Number(((lastNs - t0Ns) / 1e9).toFixed(3)),
      poseSource,
      t0Source,
      t0Clock,
      calibration,
      // Parity gap vs the rigs' writers, kept visible: they chunk with zstd,
      // this writer has no JS zstd encoder vendored yet.
      compression: "none",
      topics: [
        { topic: TOPIC_RELAY, count: 1 },
        { topic: TOPIC_CALIBRATION, count: 1 },
        ...[...counts.entries()].map(([topic, count]) => ({ topic, count })),
      ],
      provenance,
    };
    log(
      `assembled ${report.relativePath} · ${bytes} bytes · ${report.messages} messages · ` +
        report.topics.map((entry) => `${entry.topic}×${entry.count}`).join(" ")
    );
    return report;
  } finally {
    if (!keepStaging) fs.rmSync(staging, { recursive: true, force: true });
  }
}

// ---------------------------------------------------------------------------
// Verification
// ---------------------------------------------------------------------------

/**
 * A `fetch` that serves byte ranges out of a local file, so the app's OWN
 * vendored indexed reader can be pointed at a freshly written file. Range is
 * the only thing that reader needs from a transport.
 */
export function fileRangeFetch(filePath) {
  const size = fs.statSync(filePath).size;
  return async (_url, init = {}) => {
    const spec = init.headers?.Range || init.headers?.range || "";
    const match = /^bytes=(\d*)-(\d*)$/.exec(spec);
    if (!match) throw new Error(`fileRangeFetch: unsupported Range "${spec}"`);
    const start = match[1] ? Number(match[1]) : Math.max(0, size - Number(match[2] || 0));
    const end = match[1] ? (match[2] ? Math.min(size - 1, Number(match[2])) : size - 1) : size - 1;
    const fd = fs.openSync(filePath, "r");
    const buffer = Buffer.alloc(end - start + 1);
    fs.readSync(fd, buffer, 0, buffer.length, start);
    fs.closeSync(fd);
    return {
      status: 206,
      ok: true,
      headers: { get: (name) => (name.toLowerCase() === "content-range" ? `bytes ${start}-${end}/${size}` : null) },
      async arrayBuffer() {
        return buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength);
      },
    };
  };
}

/**
 * Reopen an assembled MCAP through `public/mcap/scan-viewer.js` — the same
 * indexed reader the feeds UI runs — and report what it can actually see.
 * Gates: an index at all, a channel per topic, the message counts we wrote,
 * and monotonic log times. Returns { ok, topics, issues }.
 */
export async function verifyMcap(filePath, { expect = null } = {}) {
  const { IndexedMcapSource } = await import("../public/mcap/scan-viewer.js");
  const source = await IndexedMcapSource.open(filePath, { fetchImpl: fileRangeFetch(filePath), requestLog: [] });
  if (!source) throw new Error("verify failed: the app's indexed reader could not open the file");

  const topics = [];
  let monotonic = true;
  for (const [channelId, connection] of source.connections) {
    const timeline = source.chanTimeline.get(channelId) || [];
    let previous = -Infinity;
    for (const entry of timeline) {
      if (entry.t < previous) monotonic = false;
      previous = entry.t;
    }
    topics.push({
      topic: connection.topic,
      schema: connection.schemaName,
      messageEncoding: connection.messageEncoding,
      count: timeline.length,
      firstNs: timeline[0]?.t ?? null,
      lastNs: timeline.at(-1)?.t ?? null,
    });
  }
  topics.sort((a, b) => a.topic.localeCompare(b.topic));

  const issues = [];
  if (!monotonic) issues.push("log times are not monotonic within a channel");
  if (!source.chunks.length) issues.push("no chunk index");
  for (const wanted of expect || []) {
    const found = topics.find((entry) => entry.topic === wanted.topic);
    if (!found) issues.push(`missing topic ${wanted.topic}`);
    else if (wanted.count != null && found.count !== wanted.count) {
      issues.push(`${wanted.topic}: reader sees ${found.count} messages, writer wrote ${wanted.count}`);
    }
  }
  return {
    ok: issues.length === 0,
    fileSize: source.fileSize,
    chunkCount: source.chunkCount,
    topics,
    issues,
  };
}
