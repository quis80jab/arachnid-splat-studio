import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { after, test } from "node:test";
import {
  COLOR_ENCODINGS,
  DEFAULT_COLOR_FPS,
  MAX_COLOR_STREAMS,
  alignmentOffsetSec,
  colorTopicFor,
  defaultColorCamera,
  assembleMcap,
  encodeColorImage,
  encodeThermalImage,
  jpegSize,
  readReconstructionTrack,
  readSrtTrack,
  takeStartMs,
  verifyMcap,
} from "../lib/assembler.mjs";
import { decodeMcapColorImage } from "../public/mcap/scan-viewer.js";

const roots = [];
function tempSite(name) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), `splat-assemble-${name}-`));
  roots.push(dir);
  return dir;
}
after(() => {
  for (const dir of roots) fs.rmSync(dir, { recursive: true, force: true });
});

const hasFfmpeg = spawnSync("ffmpeg", ["-version"], { stdio: "ignore" }).status === 0;

const SRT = [
  "1",
  "00:00:00,000 --> 00:00:01,000",
  "2026-08-29 21:30:12,000,000 GPS(25.800000,-80.190000,20.0M) BAROMETER:1.5M",
  "",
  "2",
  "00:00:01,000 --> 00:00:02,000",
  "2026-08-29 21:30:13,000,000 GPS(25.800100,-80.190100,20.0M) BAROMETER:3.5M",
  "",
].join("\n");

function writeSrt(dir, name = "clip.srt") {
  const file = path.join(dir, name);
  fs.writeFileSync(file, SRT);
  return file;
}

function makeVideo(dir, name, { size = "160x120", rate = 10, duration = 2, pattern = "testsrc", created = null } = {}) {
  const file = path.join(dir, name);
  const args = ["-y", "-loglevel", "error", "-f", "lavfi", "-i", `${pattern}=size=${size}:rate=${rate}:duration=${duration}`];
  if (created) args.push("-metadata", `creation_time=${created}`);
  args.push("-pix_fmt", "yuv420p", file);
  const result = spawnSync("ffmpeg", args, { stdio: "ignore" });
  assert.equal(result.status, 0, "ffmpeg fixture render failed");
  return file;
}

// ---------------------------------------------------------------------------
// Message encoding — the wire contract, checked against the app's own decoder.
// ---------------------------------------------------------------------------

test("ColorImage CDR round-trips through the app's reader", () => {
  const jpeg = Buffer.from([0xff, 0xd8, 1, 2, 3, 0xff, 0xd9]);
  const encoded = encodeColorImage({
    timestampNs: 1_700_000_000_123_000_000,
    frameId: "xt2_color_optical",
    width: 640,
    height: 512,
    encoding: "jpeg",
    data: jpeg,
  });
  const decoded = decodeMcapColorImage(encoded, { messageEncoding: "cdr" });
  assert.equal(decoded.width, 640);
  assert.equal(decoded.height, 512);
  assert.equal(decoded.encoding, "jpeg");
  assert.deepEqual([...decoded.data], [...jpeg]);
  // The enum is positional; drifting this list silently rewrites every frame.
  assert.deepEqual(COLOR_ENCODINGS, ["bgr8", "rgb8", "bgra8", "jpeg"]);
  assert.throws(() => encodeColorImage({ timestampNs: 0, width: 1, height: 1, encoding: "yuv422", data: jpeg }), /unknown encoding/);
});

test("ThermalImage stays a JSON payload the same reader can take", () => {
  const jpeg = Buffer.from([0xff, 0xd8, 9, 0xff, 0xd9]);
  const encoded = encodeThermalImage({ timestampNs: 5, frameId: "thermal_optical", width: 640, height: 512, data: jpeg });
  const decoded = decodeMcapColorImage(encoded, { messageEncoding: "json" });
  assert.equal(decoded.width, 640);
  assert.equal(decoded.encoding, "jpeg");
  assert.deepEqual([...decoded.data], [...jpeg]);
});

test("jpegSize reads the SOF0 dimensions, not the container's", () => {
  const jpeg = Buffer.concat([
    Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x04, 0x00, 0x00]), // APP0 to skip
    Buffer.from([0xff, 0xc0, 0x00, 0x11, 0x08]),
    (() => {
      const b = Buffer.alloc(4);
      b.writeUInt16BE(512, 0);
      b.writeUInt16BE(640, 2);
      return b;
    })(),
    Buffer.alloc(8),
  ]);
  assert.deepEqual(jpegSize(jpeg), { width: 640, height: 512 });
  assert.equal(jpegSize(Buffer.from([0xff, 0xd8, 0xff, 0xd9])), null);
});

// ---------------------------------------------------------------------------
// Time alignment
// ---------------------------------------------------------------------------

test("takeStartMs prefers the SRT's own wall clock over the muxer's", () => {
  const srt = { startMs: 1000 };
  const probe = { creationMs: 2000 };
  assert.deepEqual(takeStartMs(srt, probe), { t0Ms: 1000, t0Source: "srt-recorded-at" });
  assert.deepEqual(takeStartMs(null, probe), { t0Ms: 2000, t0Source: "container-creation-time" });
  assert.deepEqual(takeStartMs(null, null, 4242), { t0Ms: 4242, t0Source: "assembly-clock" });
});

test("alignmentOffsetSec uses creation stamps and says when it assumed instead", () => {
  const primary = { creationMs: 10_000 };
  assert.deepEqual(alignmentOffsetSec(primary, primary), { sec: 0, basis: "primary" });
  assert.deepEqual(alignmentOffsetSec(primary, { creationMs: 12_500 }), { sec: 2.5, basis: "container-creation-time" });
  assert.deepEqual(alignmentOffsetSec(primary, { creationMs: 7_000 }), { sec: -3, basis: "container-creation-time" });
  // A container with no creation_time gets a zero offset that is LABELLED an
  // assumption, so the provenance never claims a measurement it never made.
  assert.deepEqual(alignmentOffsetSec(primary, { creationMs: null }), { sec: 0, basis: "assumed-same-start" });
  assert.deepEqual(alignmentOffsetSec({ creationMs: null }, { creationMs: 1 }), { sec: 0, basis: "assumed-same-start" });
});

test("readSrtTrack reads the take's wall clock and its GPS fixes", () => {
  const dir = tempSite("srt");
  const track = readSrtTrack(writeSrt(dir));
  assert.equal(track.cues.length, 2);
  assert.equal(track.fixCount, 2);
  assert.equal(track.recordedAt, "2026-08-29T21:30:12");
  assert.equal(track.startMs, Date.parse("2026-08-29T21:30:12"));
  assert.equal(track.cues[0].pose.east, 0);
  assert.ok(track.cues[1].pose.north > 10, "second fix should be ~11 m north");
});

// ---------------------------------------------------------------------------
// Refusals
// ---------------------------------------------------------------------------

test("poseSource srt without an .srt refuses", async () => {
  const site = tempSite("refuse-srt");
  await assert.rejects(
    () => assembleMcap({ siteDir: site, colors: [{ path: path.join(site, "a.mp4") }], poseSource: "srt" }),
    /needs an \.srt file/
  );
});

test("poseSource reconstruction without a tree refuses", async () => {
  const site = tempSite("refuse-recon");
  await assert.rejects(
    () => assembleMcap({ siteDir: site, colors: [{ path: path.join(site, "a.mp4") }], poseSource: "reconstruction" }),
    /needs a poses tree/
  );
});

test("a reconstruction tree with no sparse_geo refuses by name", () => {
  const site = tempSite("refuse-sparse");
  assert.throws(() => readReconstructionTrack(site), /no sparse_geo\/images\.bin/);
  fs.mkdirSync(path.join(site, "sparse_geo"), { recursive: true });
  fs.writeFileSync(path.join(site, "sparse_geo", "images.bin"), Buffer.alloc(8));
  assert.throws(() => readReconstructionTrack(site), /no meta\/frames\.json/);
});

test("an unreadable video refuses before any frame is extracted", async () => {
  const site = tempSite("refuse-video");
  const bogus = path.join(site, "broken.mp4");
  fs.writeFileSync(bogus, "this is not a container");
  await assert.rejects(
    () => assembleMcap({ siteDir: site, colors: [{ path: bogus }], poseSource: "reconstruction", reconstruction: site }),
    /assemble refused/
  );
});

test("no colour and no thermal refuses", async () => {
  const site = tempSite("refuse-empty");
  await assert.rejects(() => assembleMcap({ siteDir: site, colors: [], poseSource: "srt", srt: writeSrt(site) }), /nothing to assemble/);
});

test("past the colour-stream ceiling refuses", async () => {
  const site = tempSite("refuse-many");
  const colors = Array.from({ length: MAX_COLOR_STREAMS + 1 }, (_, i) => ({ path: `${site}/c${i}.mp4` }));
  await assert.rejects(
    () => assembleMcap({ siteDir: site, colors, poseSource: "srt", srt: writeSrt(site) }),
    new RegExp(`at most ${MAX_COLOR_STREAMS}`)
  );
});

test("the same file twice, or two cameras on one channel, refuses", async () => {
  const site = tempSite("refuse-dupe");
  await assert.rejects(
    () =>
      assembleMcap({
        siteDir: site,
        colors: [{ path: `${site}/a.mp4` }, { path: `${site}/a.mp4` }],
        poseSource: "srt",
        srt: writeSrt(site),
      }),
    /listed twice/
  );
  await assert.rejects(
    () =>
      assembleMcap({
        siteDir: site,
        colors: [{ path: `${site}/a.mp4`, camera: "xt2" }, { path: `${site}/b.mp4`, camera: "xt2" }],
        poseSource: "srt",
        srt: writeSrt(site),
      }),
    /both claim \/xt2\/color/
  );
});

test("channel naming: the two named cameras keep their topics, extras are numbered", () => {
  assert.equal(colorTopicFor("xt2"), "/xt2/color");
  assert.equal(colorTopicFor("z30"), "/z30/color");
  assert.equal(colorTopicFor("color3"), "/color/3");
  assert.deepEqual([0, 1, 2, 3].map(defaultColorCamera), ["xt2", "z30", "color3", "color4"]);
});

test("a non-video colour input refuses", async () => {
  const site = tempSite("refuse-ext");
  await assert.rejects(
    () => assembleMcap({ siteDir: site, colors: [{ path: `${site}/notes.txt` }], poseSource: "srt", srt: writeSrt(site) }),
    /not a video container/
  );
});

test("an unknown poseSource refuses", async () => {
  const site = tempSite("refuse-mode");
  await assert.rejects(() => assembleMcap({ siteDir: site, poseSource: "vibes" }), /poseSource must be one of/);
});

// ---------------------------------------------------------------------------
// End to end — needs ffmpeg, which is how the frames are extracted anyway.
// ---------------------------------------------------------------------------

test("assembles two colour streams + thermal + SRT and reopens through the app's reader", { skip: !hasFfmpeg }, async () => {
  const site = tempSite("e2e");
  // The thermal twin's container starts 2 s after the RGB clip's; the
  // assembler must read that from the muxer, not assume a shared start.
  const xt2 = makeVideo(site, "DJI_9001.mp4", { created: "2026-08-30T01:30:12.000000Z" });
  const z30 = makeVideo(site, "z30.mp4", { pattern: "testsrc2", created: "2026-08-30T01:30:12.000000Z" });
  const thermal = makeVideo(site, "thermal.mov", { size: "80x64", pattern: "smptebars", created: "2026-08-30T01:30:14.000000Z" });
  const srt = writeSrt(site, "DJI_9001.srt");

  const report = await assembleMcap({
    siteDir: site,
    colors: [
      { path: xt2, camera: "xt2" },
      { path: z30, camera: "z30" },
    ],
    thermal: { path: thermal, fps: 4 },
    poseSource: "srt",
    srt,
    fps: 2,
  });

  assert.equal(report.ok, true);
  assert.equal(report.poseSource, "srt");
  assert.equal(report.t0Source, "srt-recorded-at");
  assert.equal(report.startNs, Date.parse("2026-08-29T21:30:12") * 1e6);
  const counts = Object.fromEntries(report.topics.map((entry) => [entry.topic, entry.count]));
  assert.equal(counts["/xt2/color"], 4); // 2 s at 2 Hz
  assert.equal(counts["/z30/color"], 4);
  assert.equal(counts["/thermal/image"], 8); // 2 s at 4 Hz
  assert.equal(counts["/aircraft/telemetry"], 2);
  assert.equal(counts["/aircraft/pose"], 2);
  assert.equal(counts["/arachnid/meta/relay_info"], 1);
  assert.equal(counts["/arachnid/calibration"], 1);

  // The aircraft clock is local-unzoned; the first GPS fix rides along so a
  // consumer with a tz database can resolve true UTC. Nothing is invented:
  // per-camera intrinsics without a verified HFOV stay null with a basis.
  assert.equal(report.t0Clock, "aircraft-local-unzoned");
  assert.equal(report.provenance.t0_gps.lat, 25.8);
  assert.equal(report.compression, "none");
  const cams = Object.fromEntries(report.calibration.cameras.map((cam) => [cam.camera, cam]));
  assert.equal(cams.xt2.intrinsics, null);
  assert.match(cams.xt2.intrinsics_basis, /supply align-/);
  assert.equal(cams.thermal.width, 80);

  const verified = await verifyMcap(report.out, { expect: report.topics });
  assert.deepEqual(verified.issues, []);
  assert.ok(verified.chunkCount >= 1, "the output must carry a chunk index");
  const colour = verified.topics.find((entry) => entry.topic === "/xt2/color");
  assert.equal(colour.schema, "arachnid.sensor.ColorImage");
  assert.equal(colour.messageEncoding, "cdr");
  assert.equal(verified.topics.find((entry) => entry.topic === "/thermal/image").schema, "arachnid.sensor.ThermalImage");

  // The provenance message is the only place the assumptions are written down.
  assert.equal(report.provenance.pose_frame, "enu");
  const thermalInput = report.provenance.inputs.find((entry) => entry.role === "thermal");
  assert.equal(thermalInput.offset_basis, "container-creation-time");
  assert.equal(thermalInput.offset_sec, 2);
  assert.equal(thermalInput.frames, 8);
  // Thermal starts 2 s late, so the assembly runs 2 s past the colour clip.
  assert.equal(report.durationSec, 2 + 1.75);

  // Staging must not survive a successful run.
  assert.equal(fs.existsSync(path.join(site, ".assemble-staging")), false);
});

test("three colour cameras + thermal write four distinct image channels", { skip: !hasFfmpeg }, async () => {
  const site = tempSite("e2e-three");
  const created = "2026-08-30T01:30:12.000000Z";
  const a = makeVideo(site, "DJI_9101.mp4", { created });
  const b = makeVideo(site, "DJI_9102.mp4", { pattern: "testsrc2", created });
  const c = makeVideo(site, "DJI_9103.mp4", { pattern: "smptebars", created });
  const thermal = makeVideo(site, "thermal.mov", { size: "80x64", pattern: "smptebars", created });
  const srt = writeSrt(site, "DJI_9101.srt");

  // Exactly what resolveAssembleInputs hands over for a four-video list:
  // the first rgb keeps /xt2/color, the z30 keeps its own, the third colour
  // camera is numbered by its place in the list.
  const report = await assembleMcap({
    siteDir: site,
    out: "inputs/three.mcap",
    colors: [
      { path: a, camera: "xt2", topic: "/xt2/color" },
      { path: b, camera: "color2", topic: "/color/2" },
      { path: c, camera: "z30", topic: "/z30/color" },
    ],
    thermal: { path: thermal, fps: 2 },
    poseSource: "srt",
    srt,
    fps: 2,
  });

  const counts = Object.fromEntries(report.topics.map((entry) => [entry.topic, entry.count]));
  assert.equal(counts["/xt2/color"], 4);
  assert.equal(counts["/color/2"], 4);
  assert.equal(counts["/z30/color"], 4);
  assert.equal(counts["/thermal/image"], 4);

  // The reader sees the same four channels the writer claims.
  const verified = await verifyMcap(report.out, { expect: report.topics });
  assert.equal(verified.ok, true, verified.issues.join("; "));
  assert.equal(verified.topics.filter((entry) => /color/.test(entry.topic)).length, 3);

  // Provenance names the camera behind every channel — a numbered topic on
  // its own does not say which camera it was.
  const inputs = Object.fromEntries(report.provenance.inputs.filter((entry) => entry.topic).map((entry) => [entry.topic, entry]));
  assert.equal(inputs["/color/2"].camera, "color2");
  assert.equal(inputs["/color/2"].role, "color2");
  assert.equal(inputs["/xt2/color"].camera, "xt2");
  assert.equal(inputs["/thermal/image"].camera, "thermal");
  // A camera with no verified HFOV stays null with a basis, numbered or not.
  const cams = Object.fromEntries(report.calibration.cameras.map((cam) => [cam.camera, cam]));
  assert.equal(cams.color2.intrinsics, null);
  assert.match(cams.color2.intrinsics_basis, /unknown/);
});

test("a thermal-only take assembles with no colour stream", { skip: !hasFfmpeg }, async () => {
  const site = tempSite("thermal-only");
  const thermal = makeVideo(site, "thermal.mov", { size: "80x64", duration: 1 });
  const report = await assembleMcap({
    siteDir: site,
    out: "inputs/thermal-only.mcap",
    thermal: { path: thermal, fps: 2 },
    poseSource: "srt",
    srt: writeSrt(site),
    fps: DEFAULT_COLOR_FPS,
  });
  assert.equal(report.topics.find((entry) => entry.topic === "/thermal/image").count, 2);
  assert.equal(report.topics.some((entry) => entry.topic === "/xt2/color"), false);
  assert.deepEqual((await verifyMcap(report.out, { expect: report.topics })).issues, []);
});
