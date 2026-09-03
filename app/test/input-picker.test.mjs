import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { after } from "node:test";
import {
  acceptsCandidate,
  candidateGroups,
  candidateKey,
  filterGroups,
  inputSlotsFor,
  isPickerParam,
  paramSpec,
  pushRecent,
  recentStorageKey,
} from "../public/input-picker.js";
import { isPosesSite, posesSiteCandidates } from "../lib/poses-sites.mjs";

const roots = [];
function tempDir(name) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), `splat-picker-${name}-`));
  roots.push(dir);
  return dir;
}
after(() => {
  for (const dir of roots) fs.rmSync(dir, { recursive: true, force: true });
});

// ---------------------------------------------------------------------------
// Which params the picker owns
// ---------------------------------------------------------------------------

test("only file-shaped params get a picker — `output` and `fps` stay typed", () => {
  assert.equal(isPickerParam("mcap-merge", "videos"), true);
  assert.equal(isPickerParam("mcap-merge", "metadata"), true);
  assert.equal(isPickerParam("mcap-merge", "reconstruction"), true);
  assert.equal(isPickerParam("mcap-merge", "output"), false);
  assert.equal(isPickerParam("mcap-merge", "fps"), false);
  assert.equal(isPickerParam("train", "configFile"), false);
  assert.equal(isPickerParam("segment", "model"), true);
  assert.equal(isPickerParam("segment", "conf"), false);
});

test("inputSlotsFor lists a node's file slots and nothing for a downstream-only stage", () => {
  const merge = {
    id: "mcap-merge",
    params: { videos: [], metadata: "", poseSource: "srt", reconstruction: "", fps: 4, output: "inputs/assembled.mcap" },
  };
  assert.deepEqual(
    inputSlotsFor(merge).map((slot) => slot.key),
    ["videos", "metadata", "reconstruction"]
  );
  assert.deepEqual(inputSlotsFor({ id: "poses", params: { engine: "colmap-tuned" } }), []);
  assert.deepEqual(inputSlotsFor({ id: "viewer", params: {} }), []);
});

test("a legacy graph still gets pickers on the params it actually carries", () => {
  const legacy = { id: "mcap-merge", params: { color: "inputs/a.mp4", z30: "", thermal: "", fps: 4 } };
  assert.deepEqual(
    inputSlotsFor(legacy).map((slot) => slot.key),
    ["color", "z30", "thermal"]
  );
  assert.equal(paramSpec("mcap-merge", "color").legacy, true);
});

// ---------------------------------------------------------------------------
// Acceptance
// ---------------------------------------------------------------------------

test("a video slot takes containers and camera roles, an srt slot takes neither", () => {
  const video = paramSpec("mcap-merge", "videos");
  const srt = paramSpec("mcap-merge", "metadata");
  assert.equal(acceptsCandidate(video, { name: "DJI_0014.mp4" }), true);
  assert.equal(acceptsCandidate(video, { name: "clip.MOV" }), true);
  assert.equal(acceptsCandidate(video, { name: "scan.bag", role: "bag" }), false);
  assert.equal(acceptsCandidate(video, { name: "DJI_0014.srt", role: "srt" }), false);
  // A role the take engine confirmed carries a camera even when the name does not.
  assert.equal(acceptsCandidate(video, { name: "0001", role: "thermal" }), true);
  assert.equal(acceptsCandidate(srt, { name: "DJI_0014.srt" }), true);
  assert.equal(acceptsCandidate(srt, { name: "DJI_0014.mp4" }), false);
});

// ---------------------------------------------------------------------------
// Candidate resolution
// ---------------------------------------------------------------------------

const SOURCES = {
  inputs: [
    { relativePath: "inputs/DJI_0014.mp4", provider: "gdrive", sourceId: "d/DJI_0014.mp4", role: "xt2", bytes: 10, groupId: "tk_abc123", boundNode: "video-ingest" },
    { relativePath: "inputs/DJI_0014.srt", provider: "gdrive", sourceId: "d/DJI_0014.srt", role: "srt", bytes: 2 },
    { relativePath: "inputs/scan.bag", provider: "local", sourceId: "inputs/scan.bag", role: "bag", bytes: 99 },
  ],
  takeItems: [
    { id: "d/DJI_0019.mp4", name: "DJI_0019.mp4", provider: "gdrive", bytes: 20, kind: "file" },
    { id: "d/DJI_0014.mp4", name: "DJI_0014.mp4", provider: "gdrive", bytes: 10, kind: "file", cached: { relativePath: "inputs/DJI_0014.mp4" } },
    { id: "d/notes", name: "notes", provider: "gdrive", kind: "folder" },
    { id: "d/huge.iso", name: "huge.iso", provider: "gdrive", kind: "file", unsupported: "not a capture" },
  ],
  takeGroup: { groupId: "tk_abc123", members: [{ id: "d/DJI_0019.mp4", role: "z30", roleSource: "resolution" }] },
  recent: [{ name: "old.mp4", relativePath: "inputs/old.mp4", provider: "project", sourceId: "inputs/old.mp4", imported: true }],
  models: [],
  posesSites: [],
};

test("video candidates come from the site, then the browsed take, then recent — deduped by path", () => {
  const groups = candidateGroups(paramSpec("mcap-merge", "videos"), SOURCES);
  assert.deepEqual(groups.map((group) => group.id), ["site", "take", "recent"]);
  // The bag is not a video and never reaches a video slot.
  assert.deepEqual(groups[0].items.map((item) => item.name), ["DJI_0014.mp4"]);
  // DJI_0014 is already bound in the site, so the take copy is not offered twice;
  // the folder and the unsupported row never become candidates.
  assert.deepEqual(groups[1].items.map((item) => item.name), ["DJI_0019.mp4"]);
  assert.equal(groups[1].items[0].role, "z30", "the take engine's role rides along");
  assert.deepEqual(groups[2].items.map((item) => item.name), ["old.mp4"]);
});

test("an srt slot offers the SRT and no video at all", () => {
  const groups = candidateGroups(paramSpec("mcap-merge", "metadata"), SOURCES);
  assert.deepEqual(
    groups.flatMap((group) => group.items.map((item) => item.name)),
    ["DJI_0014.srt"]
  );
});

test("the model slot reads the registry by id and never a file path", () => {
  const groups = candidateGroups(paramSpec("segment", "model"), {
    ...SOURCES,
    models: [
      { id: "gdrive/CrackSeg.pt", rel: "CrackSeg.pt", sourceLabel: "DRIVE", bytes: 6, probe: { supported: true, task: "segment", classes: 6 } },
      { id: "local/other.pt", rel: "other.pt", sourceLabel: "LOCAL", bytes: 7, probe: { supported: false, reason: "not ultralytics" } },
    ],
  });
  assert.deepEqual(groups.map((group) => group.id), ["models"]);
  assert.deepEqual(groups[0].items.map((item) => item.modelId), ["gdrive/CrackSeg.pt", "local/other.pt"]);
  assert.equal(groups[0].items[0].supported, true);
  assert.equal(groups[0].items[1].supported, false);
  assert.equal(groups[0].items.every((item) => item.relativePath == null), true);
});

test("the reconstruction slot offers poses trees only, the site itself as a blank path", () => {
  const groups = candidateGroups(paramSpec("mcap-merge", "reconstruction"), {
    ...SOURCES,
    posesSites: [
      { relative: "", path: "/sites/a", name: "a", self: true, images: 240 },
      { relative: "../b", path: "/sites/b", name: "b", self: false, images: 130 },
    ],
  });
  assert.deepEqual(groups.map((group) => group.id), ["poses"]);
  assert.deepEqual(groups[0].items.map((item) => item.value), ["", "../b"]);
});

test("filterGroups searches name, path and role, and drops emptied groups", () => {
  const groups = candidateGroups(paramSpec("mcap-merge", "videos"), SOURCES);
  assert.deepEqual(
    filterGroups(groups, "0019").flatMap((group) => group.items.map((item) => item.name)),
    ["DJI_0019.mp4"]
  );
  assert.deepEqual(filterGroups(groups, "z30").map((group) => group.id), ["take"]);
  assert.equal(filterGroups(groups, "nothing-matches").length, 0);
  assert.equal(filterGroups(groups, "  ").length, groups.length);
});

test("candidateKey separates a model id, a site path and a provider object", () => {
  assert.equal(candidateKey({ modelId: "local/a.pt" }), "model:local/a.pt");
  assert.equal(candidateKey({ relativePath: "inputs/a.mp4" }), "path:inputs/a.mp4");
  assert.equal(candidateKey({ provider: "s3", sourceId: "bucket/a.mp4" }), "src:s3:bucket/a.mp4");
  assert.equal(candidateKey(null), "");
});

test("recent choices are newest-first, deduped and bounded", () => {
  let list = [];
  list = pushRecent(list, { relativePath: "inputs/a.mp4", name: "a.mp4" });
  list = pushRecent(list, { relativePath: "inputs/b.mp4", name: "b.mp4" });
  list = pushRecent(list, { relativePath: "inputs/a.mp4", name: "a.mp4" });
  assert.deepEqual(list.map((entry) => entry.name), ["a.mp4", "b.mp4"]);
  const many = Array.from({ length: 12 }, (_, i) => ({ relativePath: `inputs/${i}.mp4` }));
  assert.equal(many.reduce((acc, entry) => pushRecent(acc, entry), []).length, 8);
  assert.equal(recentStorageKey("/sites/a", "video"), "arachnid.splat-studio.picker-recent./sites/a.video");
});

// ---------------------------------------------------------------------------
// Poses-site candidates
// ---------------------------------------------------------------------------

test("a poses site is one that actually carries sparse_geo/images.bin", () => {
  const parent = tempDir("sites");
  const site = path.join(parent, "current");
  const sibling = path.join(parent, "flight-b");
  const bare = path.join(parent, "no-poses");
  for (const dir of [site, sibling, bare]) fs.mkdirSync(dir, { recursive: true });
  for (const dir of [site, sibling]) {
    fs.mkdirSync(path.join(dir, "sparse_geo"), { recursive: true });
    fs.writeFileSync(path.join(dir, "sparse_geo", "images.bin"), "x");
  }
  assert.equal(isPosesSite(site), true);
  assert.equal(isPosesSite(bare), false);

  const candidates = posesSiteCandidates(site);
  assert.deepEqual(candidates.map((entry) => entry.relative), ["", "../flight-b"]);
  assert.equal(candidates[0].self, true);
  assert.equal(candidates.some((entry) => entry.name === "no-poses"), false);
});

test("a site with no reconstruction of its own still offers its siblings", () => {
  const parent = tempDir("sites2");
  const site = path.join(parent, "fresh");
  const sibling = path.join(parent, "done");
  fs.mkdirSync(site, { recursive: true });
  fs.mkdirSync(path.join(sibling, "sparse_geo"), { recursive: true });
  fs.writeFileSync(path.join(sibling, "sparse_geo", "images.bin"), "x");
  assert.deepEqual(posesSiteCandidates(site).map((entry) => entry.relative), ["../done"]);
  assert.deepEqual(posesSiteCandidates(""), []);
});
