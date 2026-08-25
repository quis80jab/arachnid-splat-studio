import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import {
  buildFramesManifest,
  resolveIngestInputs,
  runFfmpegIngest,
} from "../lib/runners.mjs";

const fixtures = path.join(import.meta.dirname, "fixtures");

function tempSite() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "splat-ingest-"));
  fs.mkdirSync(path.join(dir, "inputs"));
  return dir;
}

test("resolveIngestInputs refuses to guess when several videos exist", () => {
  const site = tempSite();
  fs.writeFileSync(path.join(site, "inputs", "a.mp4"), "x");
  fs.writeFileSync(path.join(site, "inputs", "b.mp4"), "x");
  assert.throws(() => resolveIngestInputs(site, {}), /params\.input/);
  const picked = resolveIngestInputs(site, { input: "inputs/b.mp4" });
  assert.equal(path.basename(picked.video), "b.mp4");
  fs.writeFileSync(path.join(site, "inputs", "thermal.mov"), "t");
  fs.writeFileSync(path.join(site, "inputs", "z30.mp4"), "z");
  const take = resolveIngestInputs(site, {
    input: "inputs/b.mp4",
    thermal: "inputs/thermal.mov",
    z30: "inputs/z30.mp4",
  });
  assert.equal(path.basename(take.thermal), "thermal.mov");
  assert.equal(path.basename(take.z30), "z30.mp4");
  assert.match(picked.video, /b\.mp4$/);
  fs.rmSync(site, { recursive: true, force: true });
});

test("buildFramesManifest stamps SRT GPS onto sampled frames", () => {
  const site = tempSite();
  const video = path.join(site, "inputs", "capture.mp4");
  const srt = path.join(site, "inputs", "capture.srt");
  fs.copyFileSync(path.join(fixtures, "capture.mp4"), video);
  fs.copyFileSync(path.join(fixtures, "capture.srt"), srt);
  const manifest = buildFramesManifest({
    siteDir: site,
    video,
    srt,
    files: ["00001.jpg", "00002.jpg", "00003.jpg", "00004.jpg"],
    params: { fps: 2, stride: 1, startSec: 0 },
  });
  assert.equal(manifest.pose_source, "srt-gps");
  assert.equal(manifest.frames[0].lat, 37);
  assert.equal(manifest.frames[0].pose_source, "srt-gps");
  assert.equal(manifest.frames[0].t, 0);
  assert.equal(manifest.frames[2].t, 1);
  assert.ok(manifest.frames[2].pose.north > 10);
  fs.rmSync(site, { recursive: true, force: true });
});

test("runFfmpegIngest writes JPEGs and a contract frames.json", async () => {
  const site = tempSite();
  fs.copyFileSync(path.join(fixtures, "capture.mp4"), path.join(site, "inputs", "capture.mp4"));
  fs.copyFileSync(path.join(fixtures, "capture.srt"), path.join(site, "inputs", "capture.srt"));
  const result = await runFfmpegIngest(
    site,
    { input: "inputs/capture.mp4", metadata: "inputs/capture.srt", fps: 2, stride: 1, maxWidth: 320 },
    () => {}
  );
  assert.ok(result.frames >= 3);
  assert.equal(result.pose_source, "srt-gps");
  const jpgs = fs.readdirSync(path.join(site, "images")).filter((name) => name.endsWith(".jpg"));
  assert.equal(jpgs.length, result.frames);
  const manifest = JSON.parse(fs.readFileSync(path.join(site, "meta", "frames.json"), "utf8"));
  assert.equal(manifest.source_video, "inputs/capture.mp4");
  assert.equal(manifest.frames[0].name, jpgs.sort()[0]);
  assert.equal(manifest.frames[0].pose_source, "srt-gps");
  assert.ok(fs.existsSync(path.join(site, ".ingest.done")));
  fs.rmSync(site, { recursive: true, force: true });
});
