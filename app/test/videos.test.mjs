import test, { after } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  MAX_VIDEOS,
  addVideos,
  colourStreams,
  legacyFromVideos,
  migrateVideoParams,
  moveVideo,
  normalizeVideos,
  removeVideo,
  roleFromTakeRole,
  thermalStream,
  videoListProblems,
  videosFromLegacy,
} from "../public/videos.js";
import { migrateParams } from "../lib/param-migrations.mjs";
import { resolveAssembleInputs } from "../lib/runners.mjs";
import { rowFromCandidate, rowTopics, rowVerdicts } from "../public/video-list.js";

const roots = [];
function tempSite(name) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), `splat-videos-${name}-`));
  roots.push(dir);
  return dir;
}
after(() => {
  for (const dir of roots) fs.rmSync(dir, { recursive: true, force: true });
});

function siteWith(name, files) {
  const site = tempSite(name);
  fs.mkdirSync(path.join(site, "inputs"), { recursive: true });
  for (const file of files) fs.writeFileSync(path.join(site, file), "stub");
  return site;
}

// ---------------------------------------------------------------------------
// The list model
// ---------------------------------------------------------------------------

test("normalizeVideos coerces, drops nonsense, refuses duplicates and bounds the list", () => {
  const rows = normalizeVideos([
    "inputs/a.mp4",
    { path: "/inputs/b.mp4", role: "Z30", label: "B" },
    { path: "inputs/a.mp4", role: "rgb" },
    { path: "", role: "rgb" },
    { path: "../escape.mp4" },
    { path: "inputs/c.mov", role: "banana" },
  ]);
  assert.deepEqual(
    rows.map((row) => [row.path, row.role, row.label]),
    [
      ["inputs/a.mp4", "unknown", "a.mp4"],
      ["inputs/b.mp4", "z30", "B"],
      ["inputs/c.mov", "unknown", "c.mov"],
    ]
  );
  const many = Array.from({ length: MAX_VIDEOS + 4 }, (_, i) => ({ path: `inputs/${i}.mp4`, role: "rgb" }));
  assert.equal(normalizeVideos(many).length, MAX_VIDEOS);
  assert.deepEqual(normalizeVideos(null), []);
  assert.deepEqual(normalizeVideos("inputs/a.mp4"), []);
});

test("clock and take evidence survives a save so the verdict does not have to be re-probed", () => {
  const [row] = normalizeVideos([
    { path: "inputs/a.mp4", role: "rgb", groupId: "tk_abc", startMs: 1000, endMs: 5000, weakTime: false, timeSource: "srt-recorded-at", durationS: 4 },
  ]);
  assert.equal(row.groupId, "tk_abc");
  assert.equal(row.startMs, 1000);
  assert.equal(row.weakTime, false);
  assert.equal(row.timeSource, "srt-recorded-at");
});

test("take-engine roles narrow to the three the assembler can act on", () => {
  assert.equal(roleFromTakeRole("xt2"), "rgb");
  assert.equal(roleFromTakeRole("color"), "rgb");
  assert.equal(roleFromTakeRole("video"), "rgb");
  assert.equal(roleFromTakeRole("z30"), "z30");
  assert.equal(roleFromTakeRole("thermal"), "thermal");
  assert.equal(roleFromTakeRole("bag"), "unknown");
  assert.equal(roleFromTakeRole(null), "unknown");
});

test("reorder, add and remove keep the list a list", () => {
  const start = normalizeVideos([
    { path: "inputs/a.mp4", role: "rgb" },
    { path: "inputs/b.mp4", role: "rgb" },
    { path: "inputs/t.mov", role: "thermal" },
  ]);
  assert.deepEqual(moveVideo(start, 2, 0).map((r) => r.path), ["inputs/t.mov", "inputs/a.mp4", "inputs/b.mp4"]);
  assert.deepEqual(moveVideo(start, 0, 9).map((r) => r.path), start.map((r) => r.path));
  assert.deepEqual(removeVideo(start, "inputs/b.mp4").map((r) => r.path), ["inputs/a.mp4", "inputs/t.mov"]);

  const { videos, added, refused } = addVideos(start, [
    { path: "inputs/a.mp4", role: "rgb" },
    { path: "inputs/c.mp4", role: "rgb" },
  ]);
  assert.deepEqual(added.map((r) => r.path), ["inputs/c.mp4"]);
  assert.deepEqual(refused, [{ path: "inputs/a.mp4", reason: "already in the list" }]);
  assert.equal(videos.length, 4);

  const full = addVideos(Array.from({ length: MAX_VIDEOS }, (_, i) => ({ path: `inputs/${i}.mp4`, role: "rgb" })), [
    { path: "inputs/extra.mp4", role: "rgb" },
  ]);
  assert.match(full.refused[0].reason, new RegExp(`at most ${MAX_VIDEOS}`));
});

// ---------------------------------------------------------------------------
// Channel naming
// ---------------------------------------------------------------------------

test("the first rgb and the first z30 keep the named channels; extras are numbered by list position", () => {
  const streams = colourStreams([
    { path: "inputs/a.mp4", role: "rgb" },
    { path: "inputs/b.mp4", role: "z30" },
    { path: "inputs/c.mp4", role: "rgb" },
    { path: "inputs/t.mov", role: "thermal" },
    { path: "inputs/d.mp4", role: "rgb" },
  ]);
  assert.deepEqual(
    streams.map((s) => [s.path, s.camera, s.topic]),
    [
      ["inputs/a.mp4", "xt2", "/xt2/color"],
      ["inputs/b.mp4", "z30", "/z30/color"],
      ["inputs/c.mp4", "color3", "/color/3"],
      ["inputs/d.mp4", "color5", "/color/5"],
    ]
  );
  assert.equal(thermalStream(streams.concat({ path: "inputs/t.mov", role: "thermal" })).path, "inputs/t.mov");
});

test("three rgb videos and no z30 still produce three distinct channels", () => {
  const streams = colourStreams([
    { path: "inputs/a.mp4", role: "rgb" },
    { path: "inputs/b.mp4", role: "rgb" },
    { path: "inputs/c.mp4", role: "rgb" },
  ]);
  assert.deepEqual(streams.map((s) => s.topic), ["/xt2/color", "/color/2", "/color/3"]);
  assert.equal(new Set(streams.map((s) => s.topic)).size, 3);
});

test("adding a fourth camera never renames the first three", () => {
  const three = [
    { path: "inputs/a.mp4", role: "rgb" },
    { path: "inputs/b.mp4", role: "z30" },
    { path: "inputs/c.mp4", role: "rgb" },
  ];
  const before = colourStreams(three).map((s) => s.topic);
  const after = colourStreams([...three, { path: "inputs/d.mp4", role: "rgb" }]).map((s) => s.topic);
  assert.deepEqual(after.slice(0, 3), before);
});

// ---------------------------------------------------------------------------
// Refusals
// ---------------------------------------------------------------------------

test("the list refuses an untyped row, a non-video, and a list with nothing in it to assemble", () => {
  assert.match(
    videoListProblems([{ path: "inputs/a.mp4", role: "unknown" }]).join(" "),
    /a\.mp4 has no role — pick RGB, Z30 or THERMAL/
  );
  assert.match(videoListProblems([{ path: "inputs/notes.txt", role: "rgb" }]).join(" "), /not a video container/);
  assert.deepEqual(videoListProblems([]), []);
  assert.match(
    videoListProblems([{ path: "inputs/a.mp4", role: "rgb" }], { exists: () => false }).join(" "),
    /not on disk/
  );
  assert.deepEqual(videoListProblems([{ path: "inputs/a.mp4", role: "rgb" }], { exists: () => true }), []);
});

// ---------------------------------------------------------------------------
// Migration from the legacy trio
// ---------------------------------------------------------------------------

test("a legacy graph's color/z30/thermal become one ordered list, and the old keys go", () => {
  const out = migrateVideoParams({
    color: "inputs/DJI_0014.mp4",
    z30: "inputs/DJI_0019.mp4",
    thermal: "inputs/DJI_0016.mov",
    metadata: "inputs/DJI_0014.srt",
    fps: 4,
  });
  assert.deepEqual(
    out.videos.map((row) => [row.role, row.path]),
    [
      ["rgb", "inputs/DJI_0014.mp4"],
      ["z30", "inputs/DJI_0019.mp4"],
      ["thermal", "inputs/DJI_0016.mov"],
    ]
  );
  assert.equal("color" in out, false);
  assert.equal("z30" in out, false);
  assert.equal("thermal" in out, false);
  assert.equal(out.metadata, "inputs/DJI_0014.srt");
  assert.equal(out.fps, 4);
});

test("a partly-filled legacy graph migrates only what it had", () => {
  assert.deepEqual(videosFromLegacy({ color: "inputs/a.mp4", z30: "", thermal: "" }).map((r) => r.role), ["rgb"]);
  assert.deepEqual(videosFromLegacy({ thermal: "inputs/t.mov" }).map((r) => r.role), ["thermal"]);
  assert.deepEqual(videosFromLegacy({}), []);
});

test("an explicit list beats the legacy keys and the legacy keys still go", () => {
  const out = migrateVideoParams({
    videos: [{ path: "inputs/new.mp4", role: "rgb" }],
    color: "inputs/old.mp4",
  });
  assert.deepEqual(out.videos.map((r) => r.path), ["inputs/new.mp4"]);
  assert.equal("color" in out, false);
});

test("the migration runs through migrateParams, which is what graph load and save call", () => {
  const out = migrateParams("mcap-merge", { color: "inputs/a.mp4", thermal: "inputs/t.mov", fps: 4 });
  assert.deepEqual(out.videos.map((r) => [r.role, r.path]), [["rgb", "inputs/a.mp4"], ["thermal", "inputs/t.mov"]]);
  assert.equal("color" in out, false);
  // Migrating twice is the same as migrating once.
  assert.deepEqual(migrateParams("mcap-merge", out), out);
});

test("legacyFromVideos is the way back for a reader that still wants three keys", () => {
  const videos = [
    { path: "inputs/a.mp4", role: "rgb" },
    { path: "inputs/b.mp4", role: "z30" },
    { path: "inputs/t.mov", role: "thermal" },
  ];
  assert.deepEqual(legacyFromVideos(videos), {
    color: "inputs/a.mp4",
    z30: "inputs/b.mp4",
    thermal: "inputs/t.mov",
  });
  assert.deepEqual(legacyFromVideos([{ path: "inputs/a.mp4", role: "rgb" }]), {
    color: "inputs/a.mp4",
    z30: "",
    thermal: "",
  });
});

// ---------------------------------------------------------------------------
// resolveAssembleInputs with a list
// ---------------------------------------------------------------------------

test("N videos resolve to N colour streams plus the thermal, on the right channels", () => {
  const site = siteWith("resolve-n", [
    "inputs/DJI_0014.mp4",
    "inputs/DJI_0019.mp4",
    "inputs/DJI_0015.mp4",
    "inputs/DJI_0016.mov",
    "inputs/DJI_0014.srt",
  ]);
  const resolved = resolveAssembleInputs(site, {
    videos: [
      { path: "inputs/DJI_0014.mp4", role: "rgb" },
      { path: "inputs/DJI_0019.mp4", role: "rgb" },
      { path: "inputs/DJI_0015.mp4", role: "z30" },
      { path: "inputs/DJI_0016.mov", role: "thermal" },
    ],
    metadata: "inputs/DJI_0014.srt",
  });
  assert.deepEqual(
    resolved.colors.map((c) => [path.basename(c.path), c.camera, c.topic]),
    [
      ["DJI_0014.mp4", "xt2", "/xt2/color"],
      ["DJI_0019.mp4", "color2", "/color/2"],
      ["DJI_0015.mp4", "z30", "/z30/color"],
    ]
  );
  assert.equal(path.basename(resolved.thermal.path), "DJI_0016.mov");
  assert.equal(path.basename(resolved.srt), "DJI_0014.srt");
  assert.equal(resolved.colors.every((c) => path.isAbsolute(c.path)), true);
});

test("a listed video that is not on disk refuses by name, and never silently drops out", () => {
  const site = siteWith("resolve-missing", ["inputs/a.mp4"]);
  assert.throws(
    () => resolveAssembleInputs(site, { videos: [{ path: "inputs/a.mp4", role: "rgb" }, { path: "inputs/gone.mp4", role: "rgb" }] }),
    /gone\.mp4 is not on disk/
  );
});

test("an untyped row refuses rather than landing on a guessed channel", () => {
  const site = siteWith("resolve-untyped", ["inputs/a.mp4"]);
  assert.throws(
    () => resolveAssembleInputs(site, { videos: [{ path: "inputs/a.mp4" }] }),
    /has no role — pick RGB, Z30 or THERMAL/
  );
});

test("the same file twice in the list is deduplicated before it can double a channel", () => {
  const site = siteWith("resolve-dupe", ["inputs/a.mp4"]);
  const resolved = resolveAssembleInputs(site, {
    videos: [{ path: "inputs/a.mp4", role: "rgb" }, { path: "inputs/a.mp4", role: "z30" }],
  });
  assert.equal(resolved.colors.length, 1);
  assert.equal(resolved.colors[0].topic, "/xt2/color");
});

test("a thermal-only list still assembles; an empty list falls through to discovery", () => {
  const site = siteWith("resolve-thermal", ["inputs/t.mov", "inputs/x.mp4"]);
  const thermalOnly = resolveAssembleInputs(site, { videos: [{ path: "inputs/t.mov", role: "thermal" }] });
  assert.deepEqual(thermalOnly.colors, []);
  assert.equal(path.basename(thermalOnly.thermal.path), "t.mov");
  // No list at all: the legacy basename scan is still the fallback.
  const discovered = resolveAssembleInputs(site, { videos: [] });
  assert.equal(discovered.colors.length, 1);
});

test("the list's own SRT wins, and otherwise the take's SRT is found by stem", () => {
  const site = siteWith("resolve-srt", [
    "inputs/DJI_0014.mp4",
    "inputs/DJI_0014.srt",
    "inputs/DJI_0019.srt",
  ]);
  fs.writeFileSync(
    path.join(site, "studio-graph.json"),
    JSON.stringify({
      nodes: [],
      edges: [],
      inputs: [
        { relativePath: "inputs/DJI_0014.srt", role: "srt" },
        { relativePath: "inputs/DJI_0019.srt", role: "srt" },
      ],
    })
  );
  const byStem = resolveAssembleInputs(site, { videos: [{ path: "inputs/DJI_0014.mp4", role: "rgb" }] });
  assert.equal(path.basename(byStem.srt), "DJI_0014.srt");
  const explicit = resolveAssembleInputs(site, {
    videos: [{ path: "inputs/DJI_0014.mp4", role: "rgb" }],
    metadata: "inputs/DJI_0019.srt",
  });
  assert.equal(path.basename(explicit.srt), "DJI_0019.srt");
});

// ---------------------------------------------------------------------------
// The list UI's pure half
// ---------------------------------------------------------------------------

test("row 0 carries the whole list's verdict; later rows are judged against it", () => {
  const videos = [
    { path: "inputs/a.mp4", role: "rgb", startMs: 1_000_000, durationS: 60, groupId: "tk_aaa" },
    { path: "inputs/b.mp4", role: "rgb", startMs: 1_002_000, durationS: 60, groupId: "tk_aaa" },
    { path: "inputs/c.mp4", role: "rgb", startMs: 9_000_000, durationS: 60, groupId: "tk_zzz" },
  ];
  const verdicts = rowVerdicts(videos);
  assert.equal(verdicts.length, 3);
  assert.equal(verdicts[1].verdict, "same-take", "a and b share a take id");
  assert.equal(verdicts[2].verdict, "no-overlap", "c is two hours away and says so");
  assert.equal(rowVerdicts([videos[0]])[0].verdict, "single");
  assert.deepEqual(rowVerdicts([]), []);
});

test("each row shows the channel it will actually land on", () => {
  assert.deepEqual(
    rowTopics([
      { path: "inputs/a.mp4", role: "rgb" },
      { path: "inputs/b.mp4", role: "rgb" },
      { path: "inputs/t.mov", role: "thermal" },
    ]),
    ["/xt2/color", "/color/2", "/thermal/image"]
  );
});

test("a picker candidate becomes a typed row, and an unclassified one stays unknown", () => {
  assert.deepEqual(
    rowFromCandidate({ relativePath: "inputs/a.mp4", name: "a.mp4", role: "xt2", provider: "gdrive", sourceId: "d/a.mp4", groupId: "tk_a", bytes: 10 }),
    { path: "inputs/a.mp4", role: "rgb", label: "a.mp4", provider: "gdrive", sourceId: "d/a.mp4", groupId: "tk_a", bytes: 10 }
  );
  assert.equal(rowFromCandidate({ relativePath: "inputs/x.mp4", name: "x.mp4" }).role, "unknown");
});
