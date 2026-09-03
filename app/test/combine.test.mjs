// The COMBINE tray: the surface where a user welds feeds from different
// takes into one assembly on purpose. These cover the pure half — slot
// binding, role auto-fill, the clock verdict, clear semantics, and the
// user-forced provenance — plus the end-to-end proof that what the tray
// writes is what resolveAssembleInputs actually consumes.
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import {
  COMBINE_SLOTS,
  autoFillSlots,
  combineGroupId,
  combineInputs,
  combineProvenance,
  combineReadiness,
  createCombineModel,
  inputsAfterClear,
  mergeInputs,
  modelGroupId,
  overlapVerdict,
  restoreModel,
  slotDetailLine,
  slotEntries,
  slotForRole,
  slotParams,
  slotsFromVideos,
  videosFromSlots,
  srtWindow,
} from "../public/combine.js";
import { CAMERA_ROLES, CAPTURE_ROLES } from "../lib/take-groups.mjs";
import { resolveAssembleInputs } from "../lib/runners.mjs";

const T0 = Date.parse("2026-08-29T12:01:56Z");

function fill(model, slotId, over = {}) {
  model.slots[slotId] = {
    name: over.name || `${slotId}.mp4`,
    provider: over.provider || "local",
    sourceId: over.sourceId || `src/${slotId}.mp4`,
    relativePath: over.relativePath || `inputs/${slotId}.mp4`,
    bytes: over.bytes ?? 1024,
    role: over.role || "xt2",
    roleSource: over.roleSource || "filename",
    groupId: "groupId" in over ? over.groupId : null,
    startMs: "startMs" in over ? over.startMs : T0,
    endMs: "endMs" in over ? over.endMs : T0 + 60_000,
    weakTime: over.weakTime ?? false,
    timeSource: over.timeSource || "srt-recorded-at",
    detail: over.detail || null,
  };
  return model;
}

// ---------------------------------------------------------------------------
// Roles → slots
// ---------------------------------------------------------------------------

test("every camera and capture role the take engine emits lands in a slot", () => {
  for (const role of CAMERA_ROLES) {
    assert.ok(slotForRole(role), `camera role ${role} has no slot`);
  }
  for (const role of CAPTURE_ROLES) {
    assert.equal(slotForRole(role), "capture", `capture role ${role} should be the CAPTURE slot`);
  }
  assert.equal(slotForRole("xt2"), "color1");
  assert.equal(slotForRole("color"), "color1");
  assert.equal(slotForRole("video"), "color1");
  assert.equal(slotForRole("z30"), "color2");
  assert.equal(slotForRole("thermal"), "thermal");
  assert.equal(slotForRole("srt"), "pose");
  // `pose` as a ROLE is scan.pose.jsonl — a capture sidecar, not the POSE slot.
  assert.equal(slotForRole("pose"), "capture");
  assert.equal(slotForRole("nonsense"), null);
});

test("role auto-fill spreads a synthesized take group across the slots", () => {
  const members = [
    { name: "DJI_0014.mp4", role: "xt2" },
    { name: "DJI_0015.mov", role: "thermal" },
    { name: "DJI_0016.mp4", role: "z30" },
    { name: "DJI_0014.srt", role: "srt" },
    { name: "scan.bag", role: "bag" },
  ];
  const { fills, conflicts, skipped } = autoFillSlots(members);
  assert.deepEqual(Object.keys(fills).sort(), ["capture", "color1", "color2", "pose", "thermal"]);
  assert.equal(fills.color1.name, "DJI_0014.mp4");
  assert.equal(fills.thermal.name, "DJI_0015.mov");
  assert.equal(fills.color2.name, "DJI_0016.mp4");
  assert.equal(fills.pose.name, "DJI_0014.srt");
  assert.equal(conflicts.length, 0);
  assert.equal(skipped.length, 0);
});

test("a second claimant for one slot is a visible conflict, never an overwrite", () => {
  const { fills, conflicts, skipped } = autoFillSlots([
    { name: "DJI_0014.mp4", role: "xt2" },
    { name: "DJI_0018.mp4", role: "xt2" },
    { name: "notes.txt", role: "other" },
  ]);
  assert.equal(fills.color1.name, "DJI_0014.mp4");
  assert.equal(conflicts.length, 1);
  assert.equal(conflicts[0].member.name, "DJI_0018.mp4");
  assert.equal(conflicts[0].slotId, "color1");
  assert.equal(skipped.length, 1);
  assert.match(skipped[0].reason, /no slot for role other/);
});

test("auto-fill leaves an already-filled slot alone unless asked to replace", () => {
  const model = fill(createCombineModel(), "color1", { name: "held.mp4" });
  const kept = autoFillSlots([{ name: "new.mp4", role: "xt2" }], model);
  assert.equal(kept.fills.color1, undefined);
  assert.equal(kept.conflicts[0].held, "held.mp4");
  const replaced = autoFillSlots([{ name: "new.mp4", role: "xt2" }], model, { replace: true });
  assert.equal(replaced.fills.color1.name, "new.mp4");
});

// ---------------------------------------------------------------------------
// Verdict
// ---------------------------------------------------------------------------

test("a shared take id is the strongest verdict there is", () => {
  const model = createCombineModel();
  fill(model, "color1", { groupId: "tk_aaaaaaaaaaaa" });
  fill(model, "thermal", { groupId: "tk_aaaaaaaaaaaa", startMs: T0 + 4_000 });
  const verdict = overlapVerdict(slotEntries(model));
  assert.equal(verdict.verdict, "same-take");
  assert.deepEqual(verdict.evidence, ["take:tk_aaaaaaaaaaaa"]);
});

test("clocks inside one slop window are time-confirmed even across sources", () => {
  const model = createCombineModel();
  fill(model, "color1", { provider: "local", groupId: "tk_aaaaaaaaaaaa" });
  fill(model, "thermal", { provider: "gdrive", groupId: "tk_bbbbbbbbbbbb", startMs: T0 + 1_200 });
  const verdict = overlapVerdict(slotEntries(model));
  assert.equal(verdict.verdict, "same-take");
  assert.deepEqual(verdict.evidence, ["Δt=1200ms"]);
});

test("intervals that intersect but start far apart are only overlapping", () => {
  const model = createCombineModel();
  fill(model, "color1", { startMs: T0, endMs: T0 + 600_000 });
  fill(model, "thermal", { startMs: T0 + 120_000, endMs: T0 + 300_000 });
  const verdict = overlapVerdict(slotEntries(model));
  assert.equal(verdict.verdict, "overlapping");
  assert.match(verdict.detail, /starts differ by 120 s/);
});

test("disjoint intervals are NO OVERLAP, named and measured", () => {
  const model = createCombineModel();
  fill(model, "color1", { name: "DJI_0014.mp4", startMs: T0, endMs: T0 + 60_000 });
  fill(model, "thermal", { name: "DJI_0099.mov", startMs: T0 + 3_600_000, endMs: T0 + 3_660_000 });
  const verdict = overlapVerdict(slotEntries(model));
  assert.equal(verdict.verdict, "no-overlap");
  assert.equal(verdict.gapMs, 3_540_000);
  assert.match(verdict.detail, /color1 and thermal are 3540 s apart/);
});

test("mtime-only slots never manufacture a verdict", () => {
  const model = createCombineModel();
  fill(model, "color1", { weakTime: true, timeSource: "file-mtime" });
  fill(model, "thermal", { weakTime: true, timeSource: "file-mtime", startMs: T0 + 500_000 });
  const verdict = overlapVerdict(slotEntries(model));
  assert.equal(verdict.verdict, "unverified");
  assert.deepEqual(verdict.unclocked, ["color1", "thermal"]);
});

test("one slot is 'single' and no slots is 'empty' — neither is a match claim", () => {
  assert.equal(overlapVerdict([]).verdict, "empty");
  assert.equal(overlapVerdict(slotEntries(fill(createCombineModel(), "color1"))).verdict, "single");
});

// ---------------------------------------------------------------------------
// Binding → params + graph.inputs
// ---------------------------------------------------------------------------

test("filled slots map onto the mcap-merge params by their existing keys", () => {
  const model = createCombineModel();
  fill(model, "color1", { relativePath: "inputs/DJI_0014.mp4", role: "xt2" });
  fill(model, "color2", { relativePath: "inputs/DJI_0016.mp4", role: "z30" });
  fill(model, "thermal", { relativePath: "inputs/DJI_0015.mov", role: "thermal" });
  fill(model, "pose", { relativePath: "inputs/DJI_0014.srt", role: "srt" });
  model.poseMode = "both";
  model.reconstruction = "/sites/dji0014-0829";

  const params = slotParams(model);
  // The tray writes the same ordered `videos` list the node's own ADD VIDEO
  // surface writes — one schema, two ways in.
  assert.deepEqual(
    params.videos.map((row) => [row.role, row.path]),
    [
      ["rgb", "inputs/DJI_0014.mp4"],
      ["z30", "inputs/DJI_0016.mp4"],
      ["thermal", "inputs/DJI_0015.mov"],
    ]
  );
  assert.equal(params.metadata, "inputs/DJI_0014.srt");
  assert.equal(params.poseSource, "both");
  assert.equal(params.reconstruction, "/sites/dji0014-0829");
  assert.match(params.group, /^cb_[0-9a-f]{16}$/);
  // Every param key the tray writes is a key the node already declares.
  const declared = new Set(["videos", "metadata", "poseSource", "reconstruction", "group"]);
  for (const key of Object.keys(params)) assert.ok(declared.has(key), `unexpected param ${key}`);
});

test("the tray and the videos list are the same model, in both directions", () => {
  const model = createCombineModel();
  fill(model, "color1", { relativePath: "inputs/a.mp4", role: "xt2" });
  fill(model, "thermal", { relativePath: "inputs/t.mov", role: "thermal" });
  const videos = videosFromSlots(model);
  const { model: restored, overflow } = slotsFromVideos(videos);
  assert.deepEqual(overflow, []);
  assert.equal(restored.slots.color1.relativePath, "inputs/a.mp4");
  assert.equal(restored.slots.thermal.relativePath, "inputs/t.mov");
  assert.equal(restored.slots.color2, null);
  assert.deepEqual(videosFromSlots(restored), videos);
});

test("a list wider than the tray's slots reports the overflow instead of dropping it", () => {
  const videos = [
    { path: "inputs/a.mp4", role: "rgb" },
    { path: "inputs/b.mp4", role: "rgb" },
    { path: "inputs/c.mp4", role: "rgb" },
    { path: "inputs/t.mov", role: "thermal" },
  ];
  const { model, overflow } = slotsFromVideos(videos);
  assert.equal(model.slots.color1.relativePath, "inputs/a.mp4");
  assert.equal(model.slots.color2.relativePath, "inputs/b.mp4");
  assert.equal(model.slots.thermal.relativePath, "inputs/t.mov");
  assert.deepEqual(overflow.map((row) => row.path), ["inputs/c.mp4"]);
});

test("the assembly id is stable under slot order and changes with membership", () => {
  const a = combineGroupId(["inputs/b.mp4", "inputs/a.mov"]);
  const b = combineGroupId(["inputs/a.mov", "inputs/b.mp4"]);
  assert.equal(a, b);
  assert.notEqual(a, combineGroupId(["inputs/a.mov"]));
  assert.equal(combineGroupId([]), null);
});

test("graph.inputs rows keep the ORIGIN take and carry the assembly id", () => {
  const model = createCombineModel();
  fill(model, "color1", { relativePath: "inputs/DJI_0014.mp4", role: "xt2", groupId: "tk_aaaaaaaaaaaa" });
  fill(model, "thermal", { relativePath: "inputs/DJI_0015.mov", role: "thermal", groupId: "tk_bbbbbbbbbbbb", provider: "gdrive" });
  const groupId = modelGroupId(model);
  const bound = combineInputs(model, groupId);

  assert.equal(bound.length, 2);
  for (const entry of bound) {
    assert.equal(entry.groupId, groupId);
    assert.equal(entry.groupKind, "combine");
    assert.equal(entry.boundNode, "mcap-merge");
  }
  assert.equal(bound[0].originGroupId, "tk_aaaaaaaaaaaa");
  assert.equal(bound[1].originGroupId, "tk_bbbbbbbbbbbb");
  assert.deepEqual(bound.map((entry) => entry.combineSlot), ["color1", "thermal"]);
});

test("binding replaces a row for the same path instead of duplicating it", () => {
  const existing = [
    { relativePath: "inputs/DJI_0014.mp4", groupId: "tk_aaaaaaaaaaaa", boundNode: "video-ingest" },
    { relativePath: "inputs/other.mcap", groupId: "tk_cccccccccccc", boundNode: "mcap-merge" },
  ];
  const model = fill(createCombineModel(), "color1", { relativePath: "inputs/DJI_0014.mp4" });
  const merged = mergeInputs(existing, combineInputs(model));
  assert.equal(merged.length, 2);
  assert.equal(merged.filter((entry) => entry.relativePath === "inputs/DJI_0014.mp4").length, 1);
  assert.equal(merged.at(-1).groupKind, "combine");
  assert.equal(merged[0].relativePath, "inputs/other.mcap");
});

// ---------------------------------------------------------------------------
// Clearing
// ---------------------------------------------------------------------------

test("clearing a slot drops its graph.inputs row so the runner cannot rediscover it", () => {
  const inputs = [
    { relativePath: "inputs/DJI_0014.mp4", combineSlot: "color1", groupKind: "combine" },
    { relativePath: "inputs/DJI_0015.mov", combineSlot: "thermal", groupKind: "combine" },
  ];
  const after = inputsAfterClear(inputs, "inputs/DJI_0014.mp4");
  assert.deepEqual(after.map((entry) => entry.relativePath), ["inputs/DJI_0015.mov"]);
});

test("clearing never removes a row another slot still holds, or a USE TAKE row", () => {
  const inputs = [
    { relativePath: "inputs/DJI_0014.mp4", combineSlot: "color1", groupKind: "combine" },
    { relativePath: "inputs/DJI_0014.srt", groupId: "tk_aaaaaaaaaaaa", boundNode: "video-ingest" },
  ];
  const held = inputsAfterClear(inputs, "inputs/DJI_0014.mp4", { keepPaths: ["inputs/DJI_0014.mp4"] });
  assert.equal(held.length, 2);
  // A row USE TAKE wrote carries no combineSlot, so the tray leaves it alone.
  const takeRow = inputsAfterClear(inputs, "inputs/DJI_0014.srt");
  assert.equal(takeRow.length, 2);
});

test("a cleared slot leaves the list, it does not leave a stale path behind", () => {
  const model = fill(fill(createCombineModel(), "color1"), "thermal", { role: "thermal" });
  model.slots.thermal = null;
  const params = slotParams(model);
  assert.deepEqual(params.videos.map((row) => row.path), ["inputs/color1.mp4"]);
  assert.equal(params.videos.some((row) => row.role === "thermal"), false);
  assert.equal(slotEntries(model).length, 1);
});

// ---------------------------------------------------------------------------
// Readiness + provenance
// ---------------------------------------------------------------------------

test("readiness refuses an empty assembly and a pose source that is not there", () => {
  const empty = combineReadiness(createCombineModel());
  assert.equal(empty.ok, false);
  assert.match(empty.blocking.join(" "), /no video in COLOR 1, COLOR 2, or THERMAL/);

  const model = fill(createCombineModel(), "color1");
  const srtMissing = combineReadiness(model);
  assert.equal(srtMissing.ok, false);
  assert.match(srtMissing.blocking.join(" "), /POSE asks for SRT but the POSE slot is empty/);

  fill(model, "pose", { relativePath: "inputs/DJI_0014.srt", role: "srt" });
  assert.equal(combineReadiness(model).ok, true);
});

test("a no-overlap assembly is allowed, warned about, and stamped user-forced", () => {
  const model = createCombineModel();
  fill(model, "color1", { name: "DJI_0014.mp4", startMs: T0, endMs: T0 + 60_000 });
  fill(model, "pose", { name: "DJI_0014.srt", role: "srt", relativePath: "inputs/DJI_0014.srt" });
  fill(model, "thermal", { name: "OTHER.mov", role: "thermal", startMs: T0 + 7_200_000, endMs: T0 + 7_260_000 });
  const verdict = overlapVerdict(slotEntries(model));
  assert.equal(verdict.verdict, "no-overlap");

  const readiness = combineReadiness(model, verdict);
  assert.equal(readiness.ok, true, "a forced assembly is still allowed");
  assert.match(readiness.warnings.join(" "), /NO OVERLAP .* recorded as user-forced/);

  const provenance = combineProvenance(model, verdict);
  assert.equal(provenance.forced, true);
  assert.ok(provenance.forcedAt);
  assert.equal(provenance.verdict, "no-overlap");
  assert.deepEqual(provenance.slots.map((slot) => slot.slot), ["color1", "thermal", "pose"]);
  assert.equal(provenance.slots[0].name, "DJI_0014.mp4");
});

test("a same-take assembly is not marked forced", () => {
  const model = createCombineModel();
  fill(model, "color1", { groupId: "tk_aaaaaaaaaaaa" });
  fill(model, "thermal", { groupId: "tk_aaaaaaaaaaaa", role: "thermal" });
  const provenance = combineProvenance(model, overlapVerdict(slotEntries(model)));
  assert.equal(provenance.forced, false);
  assert.equal(provenance.forcedAt, null);
});

test("the saved provenance restores the tray model", () => {
  const model = createCombineModel();
  fill(model, "color1", { name: "DJI_0014.mp4", relativePath: "inputs/DJI_0014.mp4", groupId: "tk_aaaaaaaaaaaa" });
  fill(model, "pose", { name: "DJI_0014.srt", relativePath: "inputs/DJI_0014.srt", role: "srt" });
  model.poseMode = "both";
  model.reconstruction = "/sites/dji0014-0829";
  const restored = restoreModel(combineProvenance(model, overlapVerdict(slotEntries(model))));
  assert.equal(restored.poseMode, "both");
  assert.equal(restored.reconstruction, "/sites/dji0014-0829");
  assert.equal(restored.slots.color1.relativePath, "inputs/DJI_0014.mp4");
  assert.equal(restored.slots.color1.groupId, "tk_aaaaaaaaaaaa");
  assert.equal(restored.slots.thermal, null);
  assert.deepEqual(slotParams(restored).metadata, "inputs/DJI_0014.srt");
});

// ---------------------------------------------------------------------------
// Probes
// ---------------------------------------------------------------------------

test("the SRT window reads DJI's recorded wall clock as the take's start", () => {
  const srt = [
    "1",
    "00:00:00,000 --> 00:00:00,033",
    "<font size=\"28\">2026-08-29 08:01:56.123 [latitude: 25.79] [longitude: -80.19] GPS(-80.19,25.79,20.0M) BAROMETER:1.2M</font>",
    "",
    "2",
    "00:00:12,000 --> 00:00:12,033",
    "<font size=\"28\">2026-08-29 08:02:08.123 [latitude: 25.79] [longitude: -80.19] GPS(-80.19,25.79,21.0M) BAROMETER:2.2M</font>",
    "",
  ].join("\n");
  const window = srtWindow(srt);
  assert.equal(window.cues, 2);
  assert.equal(window.recordedAt, "2026-08-29T08:01:56");
  assert.equal(window.startMs, Date.parse("2026-08-29T08:01:56"));  // local, as the assembler reads it
  assert.equal(window.durationS, 12.033);
  assert.equal(window.endMs, window.startMs + 12_033);
  assert.equal(srtWindow(""), null);
});

test("the slot detail line reports only what was probed", () => {
  const entry = { detail: { width: 3840, height: 2160, durationS: 62.4, cues: 604 }, bytes: 2048 };
  assert.equal(slotDetailLine(entry, () => "2 KB"), "3840×2160 · 62.4s · 604 cues · 2 KB");
  assert.equal(slotDetailLine({ detail: {} }), "");
});

test("the slot table is the five the tray promises, in order", () => {
  assert.deepEqual(COMBINE_SLOTS.map((slot) => slot.id), ["color1", "color2", "thermal", "pose", "capture"]);
  assert.equal(COMBINE_SLOTS.find((slot) => slot.id === "capture").optional, true);
  assert.equal(COMBINE_SLOTS.find((slot) => slot.id === "capture").param, null);
});

// ---------------------------------------------------------------------------
// End to end: what the tray writes is what the runner reads
// ---------------------------------------------------------------------------

test("a two-take assembly the tray bound resolves through resolveAssembleInputs", () => {
  const site = fs.mkdtempSync(path.join(os.tmpdir(), "splat-combine-"));
  fs.mkdirSync(path.join(site, "inputs"), { recursive: true });
  for (const name of ["DJI_0014.mp4", "DJI_0015.mov", "DJI_0014.srt"]) {
    fs.writeFileSync(path.join(site, "inputs", name), "stub");
  }

  const model = createCombineModel();
  fill(model, "color1", { relativePath: "inputs/DJI_0014.mp4", role: "xt2", groupId: "tk_aaaaaaaaaaaa" });
  fill(model, "thermal", { relativePath: "inputs/DJI_0015.mov", role: "thermal", groupId: "tk_bbbbbbbbbbbb" });
  fill(model, "pose", { relativePath: "inputs/DJI_0014.srt", role: "srt", groupId: "tk_aaaaaaaaaaaa" });

  const groupId = modelGroupId(model);
  const params = slotParams(model);
  // Two takes in one graph — plus an unrelated USE TAKE row, which the
  // assembly id must scope away instead of tripping the span-two-takes refusal.
  fs.writeFileSync(
    path.join(site, "studio-graph.json"),
    JSON.stringify({
      version: 1,
      nodes: [],
      edges: [],
      inputs: mergeInputs(
        [{ relativePath: "inputs/unrelated.mcap", groupId: "tk_cccccccccccc", boundNode: "mcap-merge" }],
        combineInputs(model, groupId)
      ),
    }, null, 2)
  );

  const resolved = resolveAssembleInputs(site, params);
  assert.deepEqual(resolved.colors.map((c) => [c.camera, path.basename(c.path)]), [["xt2", "DJI_0014.mp4"]]);
  assert.equal(path.basename(resolved.thermal.path), "DJI_0015.mov");
  assert.equal(path.basename(resolved.srt), "DJI_0014.srt");

  // The explicit list IS the scope, so an unrelated take in the same graph no
  // longer has to be fenced off by params.group to be ignored.
  const noGroup = resolveAssembleInputs(site, { ...params, group: "" });
  assert.deepEqual(noGroup.colors.map((c) => path.basename(c.path)), ["DJI_0014.mp4"]);
  // Strip the list and the group scoping is load-bearing again.
  assert.throws(
    () => resolveAssembleInputs(site, { ...params, videos: [], group: "" }),
    /span \d+ takes/
  );
  fs.rmSync(site, { recursive: true, force: true });
});
