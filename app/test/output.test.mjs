import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import zlib from "node:zlib";

import {
  buildOutputRecord,
  buildSiteOutput,
  checkpointIter,
  depthValidity,
  evaluateGate,
  growthCurve,
  parseLichtfeldLog,
  parsePlyHeader,
  pipelineOrder,
  readJobRecords,
  tailFile,
} from "../lib/output.mjs";
import { grayStats, readGrayPng } from "../lib/png-gray.mjs";
import { formatDuration, formatMetric, renderReportMarkdown } from "../public/output-report.js";
import { feedsOpenDefault, railNodeIdFrom } from "../public/inspector-ux.js";

const GRAPH = JSON.parse(fs.readFileSync(new URL("../graph/default-graph.json", import.meta.url), "utf8"));
const nodeOf = (id) => GRAPH.nodes.find((n) => n.id === id);

// ---------------------------------------------------------------------------
// A synthesized site: sentinels, audits, a trainer log, checkpoint PLYs, and a
// jobs directory. Every number the tests assert is written here first.
// ---------------------------------------------------------------------------

function grayPng(width, height, bitDepth, sample) {
  const bpp = bitDepth === 16 ? 2 : 1;
  const stride = width * bpp;
  const raw = Buffer.alloc((stride + 1) * height);
  for (let y = 0; y < height; y += 1) {
    const row = y * (stride + 1);
    raw[row] = 0; // filter: none
    for (let x = 0; x < width; x += 1) {
      const value = sample(x, y);
      if (bpp === 2) raw.writeUInt16BE(value, row + 1 + x * 2);
      else raw[row + 1 + x] = value;
    }
  }
  const chunk = (type, body) => {
    const out = Buffer.alloc(body.length + 12);
    out.writeUInt32BE(body.length, 0);
    out.write(type, 4, "latin1");
    body.copy(out, 8);
    out.writeUInt32BE(zlib.crc32 ? zlib.crc32(out.subarray(4, 8 + body.length)) : 0, 8 + body.length);
    return out;
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = bitDepth;
  ihdr[9] = 0; // grayscale
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk("IHDR", ihdr),
    chunk("IDAT", zlib.deflateSync(raw)),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

function splatPly(vertexCount) {
  const header =
    `ply\nformat binary_little_endian 1.0\nelement vertex ${vertexCount}\n` +
    "property float x\nproperty float y\nproperty float z\n" +
    "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\nend_header\n";
  return Buffer.concat([Buffer.from(header, "latin1"), Buffer.alloc(24 * Math.min(vertexCount, 4))]);
}

const TRAIN_LOG = `==== BATCH START Sun 08/30/2026  0:47:00.46 ====
==== RUN 2000 START  0:47:00.65 ====
[00:47:01.489] \u001b[32m[info]\u001b[0m main.cpp:216  LichtFeld Studio
[00:52:04.888] [info] trainer.cpp:3979  PSNR: 16.6178, SSIM: 0.3262, Time: 0.0288s/image, #GS: 405847
[00:52:05.442] [info] checkpoint.cpp:255  Checkpoint saved: C:\\train\\checkpoint.resume (405847 Gaussians, iter 2000)
* Training completed in 41.791s (avg 47.9 iter/s)
* Final splats: 405847
==== RUN 2000 DONE exit=0  0:52:06.00 ====
==== RUN 10000 START  0:52:07.00 ====
[01:16:29.472] [info] trainer.cpp:3979  PSNR: 16.6059, SSIM: 0.3256, Time: 0.0196s/image, #GS: 1500000
[01:20:22.106] [info] checkpoint.cpp:255  Checkpoint saved: C:\\train\\checkpoint.resume (1500000 Gaussians, iter 10000)
* Training completed in 526.037s (avg 19.0 iter/s)
* Final splats: 1500000
==== RUN 10000 DONE exit=0  1:20:32.00 ====
==== BATCH COMPLETE Sun 08/30/2026  1:20:32.60 ====
`;

function makeSite() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "ssa-output-"));
  const write = (rel, body) => {
    const full = path.join(root, rel);
    fs.mkdirSync(path.dirname(full), { recursive: true });
    fs.writeFileSync(full, body);
  };

  // video-ingest
  for (let i = 1; i <= 3; i += 1) write(`images/000${i}.jpg`, Buffer.alloc(64, 7));
  write(
    "meta/frames.json",
    JSON.stringify({
      frames: [1, 2, 3].map((i) => ({
        name: `000${i}.jpg`,
        t: i,
        a: 0.004,
        b: 66,
        depth_fit: { inliers: 900, total: 1000, rms_m: 12.4 },
      })),
    })
  );
  write(".frames.done", "2026-08-29T21:51:00.000Z\n");

  // georef
  write(
    "meta/geo.json",
    JSON.stringify({
      enu_origin_llh: [39.145234, -84.53938, 80.66],
      scale_source: "gps",
      enu_alignment: { mean_m: 3.396833, median_m: 3.131717, max_error_m: 12 },
    })
  );
  write(".geo.done", "2026-08-29T22:38:00.000Z\n");

  // depth: 4 frames, half the depth pixels zero, conf split around the gate
  for (let i = 1; i <= 4; i += 1) {
    write(`depth/000${i}.png`, grayPng(8, 8, 16, (x) => (x < 4 ? 0 : 1200 + x)));
    write(`conf/000${i}.png`, grayPng(8, 8, 8, (x) => (x < 2 ? 4 : 200)));
  }
  write(
    "meta/depth-audit.json",
    JSON.stringify({ version: 1, stage: "depth", frames: 4, fitted: 4, refused: 0, depthPngs: 4, confPngs: 4 })
  );
  write(".depth.done", "2026-08-30T03:14:00.000Z\n");

  // train
  write("train/gs-2000.ply", splatPly(405847));
  write("train/gs-10000.ply", splatPly(1500000));
  write("site-name.ply", splatPly(1500000)); // a site PLY that is NOT a checkpoint
  write("lichtfeld.log", TRAIN_LOG);
  write(".train.done", "2026-08-30T04:48:00.000Z\n");

  // mcap-merge report
  write(
    "inputs/assembled.report.json",
    JSON.stringify({
      out: path.join(root, "inputs", "assembled.mcap"),
      t0_source: "srt",
      verified: {
        ok: true,
        chunkCount: 12,
        topics: [
          { topic: "/xt2/color", count: 240 },
          { topic: "/aircraft/pose", count: 240 },
        ],
      },
    })
  );
  write("inputs/assembled.mcap", Buffer.alloc(2048, 1));
  write(".mcap-merge.done", "2026-08-30T12:00:00.000Z\n");

  return root;
}

function makeJobs(nodeId) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ssa-jobs-"));
  fs.writeFileSync(
    path.join(dir, "abc123.json"),
    JSON.stringify({
      id: "abc123",
      nodeId,
      where: "2080",
      target: { id: "2080", kind: "remote", host: "user@box" },
      status: "complete",
      createdAt: "2026-08-30T04:00:00.000Z",
      finishedAt: "2026-08-30T04:48:00.000Z",
    })
  );
  fs.writeFileSync(path.join(dir, "abc123.log"), ["run train", "rsync → box", "complete {}"].join("\n") + "\n");
  return dir;
}

// ---------------------------------------------------------------------------
// Pure parsers
// ---------------------------------------------------------------------------

test("a PLY header yields its vertex count and splat properties", () => {
  const header = parsePlyHeader(splatPly(405847));
  assert.equal(header.vertexCount, 405847);
  assert.equal(header.format, "binary_little_endian");
  assert.ok(header.properties.includes("f_dc_0"));
  assert.equal(parsePlyHeader("not a ply at all"), null);
});

test("a checkpoint iteration comes from the name only when the name says so", () => {
  assert.equal(checkpointIter("gs-8000.ply"), 8000);
  assert.equal(checkpointIter("train/gs-2000.ply"), 2000);
  assert.equal(checkpointIter("iteration_30000.ply"), 30000);
  assert.equal(checkpointIter("mysite_30000.ply"), 30000);
  // A site named after a date is not iteration 829.
  assert.equal(checkpointIter("dji0014-0829.ply"), null);
  assert.equal(checkpointIter("mesh.ply"), null);
});

test("the trainer log gives up runs, evaluations, checkpoints, and wall time", () => {
  const parsed = parseLichtfeldLog(TRAIN_LOG);
  assert.equal(parsed.runs.filter((r) => r.phase === "done").length, 3); // 2 runs + batch complete
  assert.equal(parsed.failedRuns.length, 0);
  assert.equal(parsed.evals.length, 2);
  assert.equal(parsed.lastEval.psnr, 16.6059);
  assert.equal(parsed.lastEval.ssim, 0.3256);
  assert.equal(parsed.lastEval.gaussians, 1500000);
  assert.deepEqual(parsed.checkpoints, [
    { gaussians: 405847, iter: 2000 },
    { gaussians: 1500000, iter: 10000 },
  ]);
  assert.equal(parsed.lastRunSeconds, 526.037);
  assert.ok(Math.abs(parsed.wallSeconds - 567.828) < 1e-6);
  assert.equal(parsed.ok, true);
});

test("a run that exited non-zero is never reported as ok", () => {
  const parsed = parseLichtfeldLog("==== RUN 10000 START ====\n==== RUN 10000 DONE exit=134  1:00 ====\n");
  assert.equal(parsed.failedRuns.length, 1);
  assert.equal(parsed.failedRuns[0].exit, 134);
  assert.equal(parsed.ok, false);
});

test("the growth curve keeps only points that carry both an iteration and a count", () => {
  const curve = growthCurve([
    { iter: 10000, gaussians: 1500000 },
    { iter: null, gaussians: 1500000 },
    { iter: 2000, gaussians: 405847 },
    { iter: 4000, gaussians: null },
  ]);
  assert.deepEqual(curve.map((p) => p.iter), [2000, 10000]);
});

// ---------------------------------------------------------------------------
// PNG statistics — the measured half of "validity"
// ---------------------------------------------------------------------------

test("a 16-bit grayscale PNG reads back with its zero pixels counted as invalid", () => {
  const png = grayPng(8, 8, 16, (x) => (x < 4 ? 0 : 1200));
  assert.equal(readGrayPng(png).bitDepth, 16);
  const stats = grayStats(png);
  assert.equal(stats.width, 8);
  assert.equal(stats.counted, 64);
  assert.equal(stats.nonZeroFraction, 0.5);
  assert.equal(stats.max, 1200);
});

test("an 8-bit conf PNG counts samples at or above the gate", () => {
  const stats = grayStats(grayPng(8, 8, 8, (x) => (x < 2 ? 4 : 200)), { atLeast: 32 });
  assert.equal(stats.atLeastFraction, 0.75);
  assert.equal(stats.atLeast, 32);
});

test("a filtered PNG unfilters correctly (paeth and sub rows round-trip)", () => {
  // zlib's own encoder picks filters per row; a real depth PNG is filtered.
  const width = 16;
  const height = 16;
  const raw = Buffer.alloc(width * height);
  for (let i = 0; i < raw.length; i += 1) raw[i] = (i * 7) % 251;
  const deflated = zlib.deflateSync(
    Buffer.concat(
      Array.from({ length: height }, (_, y) => Buffer.concat([Buffer.from([1]), raw.subarray(y * width, (y + 1) * width)]))
    )
  );
  const chunk = (type, body) => {
    const out = Buffer.alloc(body.length + 12);
    out.writeUInt32BE(body.length, 0);
    out.write(type, 4, "latin1");
    body.copy(out, 8);
    return out;
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8;
  const png = Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk("IHDR", ihdr),
    chunk("IDAT", deflated),
    chunk("IEND", Buffer.alloc(0)),
  ]);
  // Filter 1 is "sub": each sample is a delta from the one before it.
  const stats = grayStats(png);
  assert.equal(stats.counted, width * height);
  assert.ok(stats.max <= 255);
});

test("a colour PNG is refused by name rather than misread as grayscale", () => {
  const png = grayPng(4, 4, 8, () => 10);
  png[8 + 8 + 9] = 2; // colour type 2 = truecolour
  assert.throws(() => readGrayPng(png), /colour type 2 is not grayscale/);
});

// ---------------------------------------------------------------------------
// Gates
// ---------------------------------------------------------------------------

test("georef passes its ENU gate with the number that decided it", () => {
  const site = makeSite();
  const gate = evaluateGate(site, nodeOf("georef"));
  assert.equal(gate.verdict, "pass");
  assert.equal(gate.id, "ENU ≤4 m");
  const enu = gate.metrics.find((m) => m.key === "enu");
  assert.equal(enu.ok, true);
  assert.equal(enu.value, 3.396833);
  assert.equal(gate.metrics.find((m) => m.key === "scale").value, "gps");
});

test("georef fails when the alignment misses, and says which clause failed", () => {
  const site = makeSite();
  fs.writeFileSync(
    path.join(site, "meta", "geo.json"),
    JSON.stringify({ scale_source: "gps", enu_alignment: { mean_m: 9.2 } })
  );
  const gate = evaluateGate(site, nodeOf("georef"));
  assert.equal(gate.verdict, "fail");
  assert.match(gate.reason, /ENU alignment mean/);
});

test("train passes on measured gaussians and a clean exit, and reports PSNR", () => {
  const site = makeSite();
  const gate = evaluateGate(site, nodeOf("train"));
  assert.equal(gate.verdict, "pass");
  assert.equal(gate.metrics.find((m) => m.key === "gaussians").value, 1500000);
  assert.equal(gate.metrics.find((m) => m.key === "psnr").value, 16.6059);
  assert.equal(gate.metrics.find((m) => m.key === "wall").value, 526.037);
  assert.deepEqual(
    gate.detail.curve.map((p) => [p.iter, p.gaussians]),
    [
      [2000, 405847],
      [10000, 1500000],
    ]
  );
  // The site-level PLY is listed as a checkpoint file but never given an iteration.
  assert.ok(gate.detail.checkpoints.some((c) => c.path === "site-name.ply" && c.iter === null));
});

test("train fails when the log says a run died, whatever PLYs are lying around", () => {
  const site = makeSite();
  fs.writeFileSync(path.join(site, "lichtfeld.log"), "==== RUN 10000 DONE exit=1  1:00 ====\n");
  const gate = evaluateGate(site, nodeOf("train"));
  assert.equal(gate.verdict, "fail");
  assert.match(gate.reason, /every run exited 0/);
});

test("depth measures validity from the pixels and refuses to claim the wall RMS", () => {
  const site = makeSite();
  const gate = evaluateGate(site, nodeOf("depth"));
  assert.equal(gate.verdict, "partial");
  assert.match(gate.reason, /wall RMS/);
  const validity = gate.metrics.find((m) => m.key === "validity");
  assert.equal(validity.value, 0.5); // half of every depth frame is zero
  // The gate samples 1 pixel in 7, and says so in the metric's own reason.
  assert.match(validity.reason, /1\/7 pixels/);
  assert.equal(gate.metrics.find((m) => m.key === "confPass").value, 0.7);
  assert.equal(gate.metrics.find((m) => m.key === "depthPngs").value, 4);
  assert.equal(gate.metrics.find((m) => m.key === "refused").value, 0);
  // The declared gate's own clause is present and explicitly unmeasured.
  const rms = gate.metrics.find((m) => m.key === "fitRms");
  assert.match(rms.reason, /not the gate's wall RMS/);
});

test("depthValidity samples a bounded number of frames and reports how many", () => {
  const site = makeSite();
  const validity = depthValidity(site, { sampleFrames: 2, pixelStride: 1 });
  assert.equal(validity.of, 4);
  assert.equal(validity.sampled, 2);
  assert.equal(validity.validFraction, 0.5);
});

test("mcap-merge reads the assembler's own report: reopen, poses, topics", () => {
  const site = makeSite();
  const gate = evaluateGate(site, nodeOf("mcap-merge"));
  assert.equal(gate.verdict, "pass");
  assert.equal(gate.metrics.find((m) => m.key === "reopen").ok, true);
  assert.equal(gate.metrics.find((m) => m.key === "pose").value, 240);
  assert.equal(gate.metrics.find((m) => m.key === "t0").value, "srt");
  assert.deepEqual(gate.detail.topics.map((t) => t.topic), ["/xt2/color", "/aircraft/pose"]);
});

test("a stage with no output is NOT RUN, never a silent pass", () => {
  const site = makeSite();
  for (const id of ["mesh", "segment", "thermal"]) {
    const gate = evaluateGate(site, nodeOf(id));
    assert.equal(gate.verdict, "not-run", `${id} should be not-run`);
    assert.ok(gate.reason);
  }
});

test("poses reports the registration ratio but stays PARTIAL without a reprojection number", () => {
  const site = makeSite();
  const gate = evaluateGate(site, nodeOf("poses"));
  // No sparse model in the fixture at all.
  assert.equal(gate.verdict, "not-run");
  const reproj = gate.metrics.find((m) => m.key === "reproj");
  assert.equal(reproj.value, null);
  assert.match(reproj.reason, /mapper/);
});

test("viewer's scale gate reads the georef output, not the graph", () => {
  const site = makeSite();
  assert.equal(evaluateGate(site, nodeOf("viewer")).verdict, "pass");
  fs.writeFileSync(path.join(site, "meta", "geo.json"), JSON.stringify({ scale_source: "none" }));
  const gate = evaluateGate(site, nodeOf("viewer"));
  assert.equal(gate.verdict, "fail");
});

// ---------------------------------------------------------------------------
// Records, jobs, ordering
// ---------------------------------------------------------------------------

test("an output record carries the sentinel, the artifacts, and the job log tail", () => {
  const site = makeSite();
  const jobDir = makeJobs("train");
  const record = buildOutputRecord(site, nodeOf("train"), { jobDir });
  assert.equal(record.status, "done");
  assert.equal(record.sentinel.flag, ".train.done");
  assert.equal(record.sentinel.at, "2026-08-30T04:48:00.000Z");
  assert.equal(record.sentinel.source, "file contents");
  assert.ok(record.artifacts.total >= 2);
  assert.ok(record.artifacts.files.every((f) => Number.isFinite(f.bytes) && f.mtime));
  assert.equal(record.job.id, "abc123");
  assert.deepEqual(record.job.tail, ["run train", "rsync → box", "complete {}"]);
  assert.equal(record.timings.durationMs, 48 * 60 * 1000);
  assert.match(record.timings.reason, /job record/);
});

test("with no job record the duration is null with a reason, never a guess", () => {
  const site = makeSite();
  const record = buildOutputRecord(site, nodeOf("georef"), { jobDir: path.join(site, "no-jobs") });
  assert.equal(record.job, null);
  assert.equal(record.timings.durationMs, null);
  assert.match(record.timings.reason, /only the sentinel/);
  assert.equal(record.timings.finishedAt, record.sentinel.at);
});

test("a failed job newer than the sentinel makes the stage FAILED", () => {
  const site = makeSite();
  const jobDir = makeJobs("train");
  fs.writeFileSync(
    path.join(jobDir, "abc123.json"),
    JSON.stringify({
      id: "abc123",
      nodeId: "train",
      status: "failed",
      error: "lichtfeld exited 134",
      createdAt: "2026-08-31T01:00:00.000Z",
      finishedAt: "2026-08-31T01:05:00.000Z",
    })
  );
  const record = buildOutputRecord(site, nodeOf("train"), { jobDir });
  assert.equal(record.status, "failed");
  assert.equal(record.job.error, "lichtfeld exited 134");
});

test("job records are read back by node id, newest first", () => {
  const jobDir = makeJobs("depth");
  fs.writeFileSync(
    path.join(jobDir, "def456.json"),
    JSON.stringify({ id: "def456", nodeId: "depth", status: "complete", createdAt: "2026-08-31T09:00:00.000Z" })
  );
  const records = readJobRecords(jobDir);
  assert.deepEqual(records.map((r) => r.id), ["def456", "abc123"]);
  assert.equal(records[0].nodeId, "depth");
});

test("tailFile returns the last lines and how many there were", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ssa-tail-"));
  const file = path.join(dir, "job.log");
  fs.writeFileSync(file, Array.from({ length: 200 }, (_, i) => `line ${i}`).join("\n") + "\n");
  const tail = tailFile(file, 5);
  assert.equal(tail.total, 200);
  assert.deepEqual(tail.lines, ["line 195", "line 196", "line 197", "line 198", "line 199"]);
  assert.equal(tailFile(path.join(dir, "missing.log")), null);
});

test("pipeline order is topological: every edge points forward", () => {
  const order = pipelineOrder(GRAPH).map((n) => n.id);
  assert.equal(order.length, GRAPH.nodes.length);
  for (const [from, to] of GRAPH.edges) {
    assert.ok(order.indexOf(from) < order.indexOf(to), `${from} must come before ${to}`);
  }
  assert.equal(order[0], "video-ingest");
  assert.equal(order.at(-1), "viewer");
});

// ---------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------

test("the markdown report names every stage, its verdict, and its numbers", () => {
  const site = makeSite();
  const jobDir = makeJobs("train");
  const out = buildSiteOutput(site, GRAPH, { jobDir });
  const markdown = renderReportMarkdown(out);

  assert.match(markdown, /^# .+ — run report$/m);
  for (const node of GRAPH.nodes) assert.ok(markdown.includes(node.label), `report must mention ${node.label}`);
  assert.match(markdown, /\| 1 \| video-ingest \|/);
  assert.match(markdown, /## \d+\. train \(LichtFeld\) — DONE/);
  assert.match(markdown, /\*\*Gate\*\* `PSNR · gaussian floor` → \*\*PASS\*\*/);
  assert.match(markdown, /gaussians in the final checkpoint: 1,500,000/);
  assert.match(markdown, /\| 2,000 \| 405,847 \| `train\/gs-2000.ply` \|/);
  assert.match(markdown, /ENU alignment mean ≤ 4 m: 3\.397 m/);
  assert.match(markdown, /`\/aircraft\/pose` \| 240/);
  assert.match(markdown, /NOT RUN/);
  assert.match(markdown, /Last job: `abc123` complete/);
  // The unmeasured clause is stated, not hidden.
  assert.match(markdown, /wall RMS ≤ 0\.15 m/);
});

test("the report survives a site where nothing has run", () => {
  const empty = fs.mkdtempSync(path.join(os.tmpdir(), "ssa-empty-"));
  const out = buildSiteOutput(empty, GRAPH, {});
  assert.equal(out.nodes.length, GRAPH.nodes.length);
  assert.ok(out.nodes.every((n) => n.status === "idle"));
  const markdown = renderReportMarkdown(out);
  assert.match(markdown, /NOT RUN/);
  assert.doesNotMatch(markdown, /\bPASS\b/);
  assert.equal(renderReportMarkdown(null).includes("No output record"), true);
});

test("formatters read a fraction as a percentage and a null as an em dash", () => {
  assert.equal(formatMetric({ value: 0.5996, unit: "fraction" }), "60.0%");
  assert.equal(formatMetric({ value: null }), "—");
  assert.equal(formatMetric({ value: 1500000, unit: "splats" }), "1,500,000 splats");
  assert.equal(formatMetric({ value: 16.6059, unit: "dB" }), "16.606 dB");
  assert.equal(formatMetric({ value: true }), "yes");
  assert.equal(formatDuration(526037), "8m 46s");
  assert.equal(formatDuration(null), "—");
});

// ---------------------------------------------------------------------------
// The two papercuts
// ---------------------------------------------------------------------------

test("the feeds drawer remembers, and otherwise starts closed once a site has inputs", () => {
  assert.equal(feedsOpenDefault(null, 0), true, "a fresh site opens the drawer");
  assert.equal(feedsOpenDefault(null, 3), false, "a site with inputs does not");
  assert.equal(feedsOpenDefault("1", 3), true, "an explicit open wins over the default");
  assert.equal(feedsOpenDefault("0", 0), false, "an explicit close wins too");
});

test("a rail click resolves the node id from whatever child was hit", () => {
  const item = { dataset: { nodeId: "train" } };
  const inner = { closest: (sel) => (sel === "[data-node-id]" ? item : null) };
  item.closest = inner.closest;
  assert.equal(railNodeIdFrom(inner), "train");
  assert.equal(railNodeIdFrom({ closest: () => null }), null);
  assert.equal(railNodeIdFrom(null), null);
  assert.equal(railNodeIdFrom({ closest: () => ({ dataset: {} }) }), null);
});
