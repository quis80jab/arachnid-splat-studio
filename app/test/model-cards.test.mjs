/**
 * Model card rendering — the pure half of the MODELS panel.
 *
 * The whole point of the panel is that it never shows a card the probe did
 * not back, so the states under test are: drivable, refused-with-a-reason,
 * unreadable, and never-probed.
 */
import assert from "node:assert/strict";
import { test } from "node:test";
import {
  classSummary,
  formatModelBytes,
  modelCardFields,
  probeState,
  runtimeLine,
  sortModels,
} from "../public/model-cards.js";

const CRACKSEG = {
  id: "gdrive/CrackSeg-YoloV8n-best.pt",
  rel: "CrackSeg-YoloV8n-best.pt",
  source: "gdrive",
  sourceLabel: "GDRIVE",
  bytes: 6_792_547,
  probe: {
    ok: true,
    supported: true,
    framework: "ultralytics",
    task: "segment",
    classes: ["crack"],
    imgsz: 640,
    reason: null,
  },
};

test("a probed segment model reads as drivable", () => {
  const state = probeState(CRACKSEG.probe);
  assert.equal(state.tone, "ok");
  assert.equal(state.label, "SEGMENT · ultralytics");
  assert.equal(state.detail, "crack");
});

test("an unprobed model says so — it is never shown as unsupported", () => {
  const state = probeState(null);
  assert.equal(state.tone, "unprobed");
  assert.equal(state.label, "UNPROBED");
});

test("a model the probe read but cannot drive carries the probe's own reason", () => {
  const state = probeState({
    ok: true,
    supported: false,
    framework: "transformers",
    reason: "unsupported: SegFormer semantic-segmentation weights — needs a transformers runner, not ultralytics",
  });
  assert.equal(state.tone, "unsupported");
  assert.equal(state.label, "UNSUPPORTED");
  assert.match(state.detail, /SegFormer/);
});

test("a probe that could not run at all is a failure, not an unsupported model", () => {
  const state = probeState({ ok: false, supported: false, reason: "probe interpreter has no torch" });
  assert.equal(state.tone, "failed");
  assert.equal(state.label, "PROBE FAILED");
  assert.equal(state.detail, "probe interpreter has no torch");
});

test("long class lists are truncated with a count, never silently cut", () => {
  assert.equal(
    classSummary({ classes: ["rivet", "liquid", "screws", "oil", "spill", "water"] }),
    "rivet, liquid, screws, oil +2"
  );
  assert.equal(classSummary({ classes: [], nclasses: 11 }), "11 classes");
  assert.equal(classSummary({}), "no class list");
});

test("the card carries only fields the probe or the file system actually supplied", () => {
  const fields = new Map(modelCardFields(CRACKSEG));
  assert.equal(fields.get("TASK"), "segment");
  assert.equal(fields.get("CLASSES"), "1 · crack");
  assert.equal(fields.get("IMGSZ"), "640");
  assert.equal(fields.has("REFUSED"), false);

  const unprobed = new Map(modelCardFields({ ...CRACKSEG, probe: null }));
  assert.equal(unprobed.has("TASK"), false);
  assert.match(unprobed.get("PROBE"), /not taken/);

  assert.deepEqual(modelCardFields(null), [["MODEL", "none selected"]]);
});

test("an imported model's card shows where its bytes came from", () => {
  const fields = new Map(
    modelCardFields({
      ...CRACKSEG,
      id: "local/CrackSeg-YoloV8n-best.pt",
      provenance: { sha256: "a".repeat(64), sourcePath: "/Volumes/Drive/Models/CrackSeg-YoloV8n-best.pt" },
    })
  );
  assert.equal(fields.get("SHA256"), "a".repeat(16));
  assert.equal(fields.get("IMPORTED FROM"), "/Volumes/Drive/Models/CrackSeg-YoloV8n-best.pt");
});

test("sizes are readable and the runtime line names a missing interpreter", () => {
  assert.equal(formatModelBytes(6_792_547), "6.5 MB");
  assert.equal(formatModelBytes(328_671_531), "313.4 MB");
  assert.equal(formatModelBytes(2_000_000_000), "1.86 GB");
  assert.equal(formatModelBytes("nope"), "?");

  assert.match(runtimeLine({ python: "/nope/python", pythonExists: false, tool: "/t.py", toolExists: true }), /NO PYTHON AT \/nope\/python/);
  assert.match(runtimeLine({ python: "/p", pythonExists: true, tool: "/t.py", toolExists: true }), /segment_run.py READY/);
  assert.equal(runtimeLine(null), "RUNNER UNKNOWN");
});

test("models list local first, then drive, then the site's own", () => {
  const sorted = sortModels([
    { source: "site", rel: "b.pt" },
    { source: "gdrive", rel: "z.pt" },
    { source: "local", rel: "m.pt" },
    { source: "gdrive", rel: "a.pt" },
  ]);
  assert.deepEqual(sorted.map((model) => `${model.source}/${model.rel}`), [
    "local/m.pt",
    "gdrive/a.pt",
    "gdrive/z.pt",
    "site/b.pt",
  ]);
});
