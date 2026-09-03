/**
 * The real `segment` stage.
 *
 * `segment_run.py` needs torch + ultralytics, so what is tested here is the
 * contract this app owns: the argv it hands the tool, the progress it parses
 * back, the artifacts it insists on, and — the point of replacing the stub —
 * that a refusal stays a refusal instead of becoming a `.segment.done`.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import {
  buildSegmentArgs,
  formatSegmentProgress,
  segmentRefusal,
  validateSegmentArtifacts,
} from "../lib/segment.mjs";
import { storeProbe } from "../lib/models.mjs";
import { resolveBindings, runNodeJob } from "../lib/runners.mjs";

const MAC = { id: "mac", kind: "local", host: null };
const PNG_SIG = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];

const SEGMENT_FAKE = `#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";
const argv = process.argv.slice(2);
if (process.env.FAKE_ARGV_OUT) fs.writeFileSync(process.env.FAKE_ARGV_OUT, JSON.stringify(argv));
const mode = process.env.FAKE_MODE || "ok";
if (mode === "refuse") {
  process.stderr.write("Traceback (most recent call last):\\n");
  process.stderr.write("segment_run.py: no ultralytics in /usr/bin/python3 — set SPLAT_STUDIO_SEGMENT_PYTHON\\n");
  process.exit(2);
}
const at = (flag) => argv[argv.indexOf(flag) + 1];
const site = at("--site");
const out = at("--out");
fs.mkdirSync(path.join(out, "masks"), { recursive: true });
fs.mkdirSync(path.join(out, "overlay"), { recursive: true });
const rel = (p) => path.relative(site, p).split(path.sep).join("/");
const count = mode === "short-masks" ? 1 : 2;
const frames = [];
for (let i = 0; i < 2; i++) {
  const mask = path.join(out, "masks", String(i).padStart(4, "0") + ".png");
  const overlay = path.join(out, "overlay", String(i).padStart(4, "0") + ".jpg");
  if (i < count) fs.writeFileSync(mask, Buffer.from([${PNG_SIG.join(",")}, 1, 2, 3]));
  fs.writeFileSync(overlay, Buffer.from([0xff, 0xd8, 0xff, 0xe0]));
  frames.push({
    index: i,
    image: "images/000" + (i + 1) + ".jpg",
    mask: rel(mask),
    overlay: rel(overlay),
    instances: i,
    pixel_fraction: 0.01 * i,
    max_conf: i ? 0.42 : null,
    by_class: i ? { crack: 1 } : {},
    ms: 33,
  });
  process.stdout.write(JSON.stringify({ stage: "segment", event: "frame", name: frames[i].image, index: i, instances: i, pixel_fraction: frames[i].pixel_fraction, max_conf: frames[i].max_conf, ms: 33 }) + "\\n");
}
if (mode === "bad-summary") {
  fs.writeFileSync(path.join(out, "summary.json"), "{oops");
} else {
  fs.writeFileSync(path.join(out, "summary.json"), JSON.stringify({
    version: 1, stage: "segment", device: "cpu",
    model: { name: path.basename(at("--weights")), task: "segment", classes: ["crack"] },
    params: { conf: Number(at("--conf")), stride: Number(at("--stride")) },
    totals: { frames: 2, instances: 1, frames_with_detections: 1, pixel_fraction_mean: 0.005, max_conf: 0.42, by_class: { crack: 1 }, seconds: 1, ms_per_frame: 33 },
    frames,
  }, null, 2));
}
process.stdout.write(JSON.stringify({ stage: "segment", event: "done", frames: 2, instances: 1, frames_with_detections: 1, pixel_fraction_mean: 0.005, ms_per_frame: 33 }) + "\\n");
`;

const SUPPORTED = {
  ok: true,
  supported: true,
  framework: "ultralytics",
  task: "segment",
  classes: ["crack"],
  imgsz: 640,
  reason: null,
};

/** A site with frames, a model root with a probed model, and a fake tool. */
function scaffold(label, { probe = SUPPORTED, frames = 2 } = {}) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), `splat-seg-${label}-`));
  const site = path.join(root, "site");
  const models = path.join(root, "models");
  fs.mkdirSync(path.join(site, "images"), { recursive: true });
  fs.mkdirSync(models, { recursive: true });
  for (let i = 1; i <= frames; i++) {
    fs.writeFileSync(path.join(site, "images", `${String(i).padStart(4, "0")}.jpg`), "jpeg");
  }
  const weights = path.join(models, "CrackSeg.pt");
  fs.writeFileSync(weights, "weights");
  const tool = path.join(root, "fake_segment.mjs");
  fs.writeFileSync(tool, SEGMENT_FAKE);

  const env = {
    SPLAT_STUDIO_MODELS_LOCAL: models,
    SPLAT_STUDIO_MODELS_ROOT: path.join(root, "no-drive"),
    SPLAT_STUDIO_SEGMENT_PYTHON: process.execPath,
    SPLAT_STUDIO_SEGMENT_TOOL: tool,
  };
  if (probe) {
    const stat = fs.statSync(weights);
    storeProbe({ path: weights, bytes: stat.size, mtime: stat.mtime.toISOString() }, probe, env);
  }
  return { root, site, models, weights, tool, env };
}

/** Apply an env patch for one call and put process.env back afterwards. */
async function withEnv(patch, work) {
  const saved = {};
  for (const [key, value] of Object.entries(patch)) {
    saved[key] = process.env[key];
    process.env[key] = value;
  }
  try {
    return await work();
  } finally {
    for (const [key, value] of Object.entries(saved)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  }
}

const runSegmentNode = (site, params) =>
  runNodeJob({
    nodeId: "segment",
    run: "segment",
    where: "mac",
    target: MAC,
    siteDir: site,
    params,
    onLog: () => {},
  });

test("segment argv carries the site, the weights, and every set knob", () => {
  const args = buildSegmentArgs({
    tool: "/t/segment_run.py",
    siteDir: "/site",
    weights: "/m/CrackSeg.pt",
    outDir: "/site/seg",
    params: { conf: 0.15, stride: 24, tile: 512, imgsz: 640, maxFrames: 10, device: "mps" },
  });
  assert.deepEqual(args, [
    "/t/segment_run.py",
    "--site", "/site",
    "--weights", "/m/CrackSeg.pt",
    "--out", "/site/seg",
    "--conf", "0.15",
    "--stride", "24",
    "--max-frames", "10",
    "--imgsz", "640",
    "--tile", "512",
    "--device", "mps",
  ]);
});

test("unset knobs are left off the argv rather than sent as zero", () => {
  const args = buildSegmentArgs({
    tool: "/t/segment_run.py",
    siteDir: "/site",
    weights: "/m/w.pt",
    outDir: "/site/seg",
    params: { tile: 0, imgsz: 0, maxFrames: 0 },
  });
  assert.equal(args.includes("--tile"), false);
  assert.equal(args.includes("--imgsz"), false);
  assert.equal(args.includes("--max-frames"), false);
  assert.deepEqual(args.slice(-4), ["--conf", "0.25", "--stride", "1"]);
});

test("progress records become readable lines, and nothing else does", () => {
  assert.equal(
    formatSegmentProgress({ event: "select", total: 242, processed: 11, skipped: 231, stride: 24 }),
    "segment · 242 frames · 11 at stride 24 · 231 skipped"
  );
  assert.equal(
    formatSegmentProgress({ event: "model-loaded", weights: "CrackSeg.pt", device: "mps", task: "segment", classes: ["crack"] }),
    "segment · CrackSeg.pt on mps · task=segment · classes crack"
  );
  assert.equal(
    formatSegmentProgress({ event: "frame", name: "0001.jpg", instances: 2, pixel_fraction: 0.0031, max_conf: 0.42, ms: 33 }),
    "segment · 0001.jpg · 2 inst · 0.31% px · max conf 0.42 · 33 ms"
  );
  assert.match(formatSegmentProgress({ event: "done", frames: 11, instances: 7, frames_with_detections: 4, pixel_fraction_mean: 0.0018, ms_per_frame: 41.2 }), /11 frames · 7 instances in 4/);
  assert.equal(formatSegmentProgress({ event: "chatter" }), null);
  assert.equal(formatSegmentProgress(null), null);
});

test("the tool's own refusal line is what surfaces", () => {
  assert.equal(
    segmentRefusal("Traceback\nsegment_run.py: no frames in /site/images — run video-ingest first\n"),
    "segment_run.py: no frames in /site/images — run video-ingest first"
  );
  assert.equal(segmentRefusal("plain failure\n"), "plain failure");
  assert.equal(segmentRefusal(""), null);
});

test("a real run writes masks, overlays, a summary, an audit, and the done marker", async () => {
  const { site, env } = scaffold("ok");
  const result = await withEnv(env, () => runSegmentNode(site, { model: "local/CrackSeg.pt", conf: 0.15, stride: 1 }));

  assert.equal(result.ok, true);
  assert.equal(result.model, "local/CrackSeg.pt");
  assert.equal(result.frames, 2);
  assert.equal(result.masks, 2);
  assert.equal(result.overlays, 2);
  assert.equal(result.totals.instances, 1);
  assert.equal(fs.existsSync(path.join(site, ".segment.done")), true);

  const audit = JSON.parse(fs.readFileSync(path.join(site, "seg", "audit.json"), "utf8"));
  assert.equal(audit.model.id, "local/CrackSeg.pt");
  assert.equal(audit.model.probe.task, "segment");
  assert.equal(audit.frames, 2);
  assert.equal(typeof audit.python, "string");

  // The overlays sort ahead of the masks so the post strip lines up with pre.
  const bindings = resolveBindings(site, "segment");
  assert.equal(bindings.post[0], "seg/overlay/0000.jpg");
  assert.equal(bindings.post[1], "seg/overlay/0001.jpg");
  assert.ok(bindings.post.includes("seg/masks/0000.png"));
  assert.ok(bindings.post.includes("seg/summary.json"));
});

test("the argv the runner actually spawns points at the resolved weights", async () => {
  const { site, env, weights, root } = scaffold("argv");
  const argvOut = path.join(root, "argv.json");
  await withEnv({ ...env, FAKE_ARGV_OUT: argvOut }, () =>
    runSegmentNode(site, { model: "local/CrackSeg.pt", conf: 0.2, stride: 3, tile: 512 })
  );
  const argv = JSON.parse(fs.readFileSync(argvOut, "utf8"));
  assert.equal(argv[argv.indexOf("--weights") + 1], weights);
  assert.equal(argv[argv.indexOf("--site") + 1], site);
  assert.equal(argv[argv.indexOf("--out") + 1], path.join(site, "seg"));
  assert.equal(argv[argv.indexOf("--stride") + 1], "3");
  assert.equal(argv[argv.indexOf("--tile") + 1], "512");
});

test("no model bound is a refusal, not a run", async () => {
  const { site, env } = scaffold("nomodel");
  await assert.rejects(
    withEnv(env, () => runSegmentNode(site, { model: "" })),
    /no model selected/
  );
  assert.equal(fs.existsSync(path.join(site, ".segment.done")), false);
});

test("a model the probe refuses never reaches the interpreter", async () => {
  const { site, env } = scaffold("unsupported", {
    probe: {
      ok: true,
      supported: false,
      framework: "transformers",
      reason: "unsupported: SegFormer semantic-segmentation weights — needs a transformers runner, not ultralytics",
    },
  });
  await assert.rejects(
    withEnv(env, () => runSegmentNode(site, { model: "local/CrackSeg.pt" })),
    /segment refused: local\/CrackSeg.pt is not a model this stage can drive — unsupported: SegFormer/
  );
  assert.equal(fs.existsSync(path.join(site, "seg")), false);
  assert.equal(fs.existsSync(path.join(site, ".segment.done")), false);
});

test("no ingested frames is a refusal before anything is spawned", async () => {
  const { site, env } = scaffold("noframes", { frames: 0 });
  await assert.rejects(
    withEnv(env, () => runSegmentNode(site, { model: "local/CrackSeg.pt" })),
    /no images\/ frames — run video-ingest first/
  );
  assert.equal(fs.existsSync(path.join(site, ".segment.done")), false);
});

test("the tool's refusal (no ultralytics) surfaces verbatim and earns no marker", async () => {
  const { site, env } = scaffold("refuse");
  await assert.rejects(
    withEnv({ ...env, FAKE_MODE: "refuse" }, () => runSegmentNode(site, { model: "local/CrackSeg.pt" })),
    /segment refused \(exit 2\): segment_run.py: no ultralytics/
  );
  assert.equal(fs.existsSync(path.join(site, ".segment.done")), false);
});

test("a missing interpreter names the env var to set", async () => {
  const { site, env } = scaffold("nopython");
  await assert.rejects(
    withEnv({ ...env, SPLAT_STUDIO_SEGMENT_PYTHON: path.join(env.SPLAT_STUDIO_MODELS_LOCAL, "no-such-python") }, () =>
      runSegmentNode(site, { model: "local/CrackSeg.pt" })
    ),
    /interpreter not found .* set SPLAT_STUDIO_SEGMENT_PYTHON/
  );
});

test("a mask short of the frames the tool claims is a refusal", async () => {
  const { site, env } = scaffold("short");
  await assert.rejects(
    withEnv({ ...env, FAKE_MODE: "short-masks" }, () => runSegmentNode(site, { model: "local/CrackSeg.pt" })),
    /segment refused: 1 masks for 2 processed frames/
  );
  assert.equal(fs.existsSync(path.join(site, ".segment.done")), false);
});

test("an unparseable summary is a refusal", async () => {
  const { site, env } = scaffold("badsummary");
  await assert.rejects(
    withEnv({ ...env, FAKE_MODE: "bad-summary" }, () => runSegmentNode(site, { model: "local/CrackSeg.pt" })),
    /seg\/summary.json did not parse/
  );
  assert.equal(fs.existsSync(path.join(site, ".segment.done")), false);
});

test("a stale seg/ from an earlier run cannot pad the artifact count", async () => {
  const { site, env } = scaffold("stale");
  fs.mkdirSync(path.join(site, "seg", "masks"), { recursive: true });
  fs.mkdirSync(path.join(site, "seg", "overlay"), { recursive: true });
  for (const index of ["0007", "0008", "0009"]) {
    fs.writeFileSync(path.join(site, "seg", "masks", `${index}.png`), "old");
    fs.writeFileSync(path.join(site, "seg", "overlay", `${index}.jpg`), "old");
  }
  const result = await withEnv(env, () => runSegmentNode(site, { model: "local/CrackSeg.pt" }));
  assert.equal(result.masks, 2, "the previous run's masks are cleared, not counted");
  assert.deepEqual(fs.readdirSync(path.join(site, "seg", "masks")).sort(), ["0000.png", "0001.png"]);
});

test("validation refuses artifacts the summary points at but disk does not hold", () => {
  const site = fs.mkdtempSync(path.join(os.tmpdir(), "splat-seg-validate-"));
  const out = path.join(site, "seg");
  fs.mkdirSync(path.join(out, "masks"), { recursive: true });
  fs.mkdirSync(path.join(out, "overlay"), { recursive: true });
  assert.throws(() => validateSegmentArtifacts(site, out), /no seg\/summary.json/);

  fs.writeFileSync(path.join(out, "summary.json"), JSON.stringify({ frames: [] }));
  assert.throws(() => validateSegmentArtifacts(site, out), /carries no frames/);

  fs.writeFileSync(path.join(out, "masks", "0000.png"), Buffer.from([...PNG_SIG, 1]));
  fs.writeFileSync(path.join(out, "overlay", "0000.jpg"), "jpeg");
  fs.writeFileSync(
    path.join(out, "summary.json"),
    JSON.stringify({ frames: [{ index: 0, mask: "seg/masks/0000.png", overlay: "seg/overlay/gone.jpg" }] })
  );
  assert.throws(() => validateSegmentArtifacts(site, out), /overlay seg\/overlay\/gone.jpg is missing/);

  fs.writeFileSync(path.join(out, "masks", "0000.png"), "not a png at all");
  fs.writeFileSync(
    path.join(out, "summary.json"),
    JSON.stringify({ frames: [{ index: 0, mask: "seg/masks/0000.png", overlay: "seg/overlay/0000.jpg" }] })
  );
  assert.throws(() => validateSegmentArtifacts(site, out), /is not a PNG/);
});
