import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import {
  classifyCamera,
  clipTitle,
  djiFamily,
  groupClips,
  groupTitle,
  materializeGroup,
  relatedListingItems,
  renameTakeFolder,
} from "../lib/ingest-groups.mjs";

function clip(partial) {
  return {
    video: `/cap/color/xt2/${partial.stem}.mp4`,
    srt: null,
    rel: `color/xt2/${partial.stem}.mp4`,
    camera: "xt2",
    family: djiFamily(partial.stem),
    duration: 60,
    creationTime: null,
    startMs: null,
    endMs: null,
    recordedAt: null,
    ...partial,
  };
}

test("keeps thermal and z30 with the color take that shares a start time", () => {
  const t1213 = Date.parse("2026-08-14T12:13:03");
  const t1215 = Date.parse("2026-08-14T12:15:39");
  const t1220 = Date.parse("2026-08-14T12:20:19");
  const t0833 = Date.parse("2026-08-18T08:33:06");
  const t0834 = Date.parse("2026-08-18T08:34:45");
  const groups = groupClips([
    clip({ stem: "DJI_0002", camera: "xt2", rel: "color/xt2/DJI_0002.mp4", startMs: t1213, duration: 399 }),
    clip({ stem: "DJI_0001_1", camera: "thermal", rel: "thermal/DJI_0001_1.mov", startMs: t1213, duration: 2.2 }),
    clip({ stem: "DJI_0003", camera: "xt2", rel: "color/xt2/DJI_0003.mp4", startMs: t1215, duration: 60, recordedAt: "2026-08-14T12:15:39" }),
    clip({ stem: "DJI_0004_1", camera: "xt2", rel: "color/xt2/DJI_0004_1.mov", startMs: t1215, duration: 200 }),
    clip({ stem: "DJI_0006", camera: "xt2", rel: "color/xt2/DJI_0006.mp4", startMs: t1220, duration: 89 }),
    clip({ stem: "DJI_0005", camera: "thermal", rel: "thermal/DJI_0005.mov", startMs: t1220, duration: 89 }),
    clip({ stem: "DJI_0017", camera: "z30", rel: "color/z30/DJI_0017.mp4", startMs: t0833, duration: 9 }),
    clip({ stem: "DJI_0020", camera: "z30", rel: "color/z30/DJI_0020.mp4", startMs: t0834, duration: 89 }),
  ]);
  const stems = groups.map((group) => group.members.map((member) => member.stem).sort());
  assert.deepEqual(stems[0], ["DJI_0001_1", "DJI_0002"]);
  // DJI_0003 and DJI_0004_1 are BOTH xt2 at the same start: two clips with
  // the same camera role are two takes, never one — the engine refuses the
  // time-only merge the old rule set made here.
  assert.deepEqual(stems[1], ["DJI_0003"]);
  assert.deepEqual(stems[2], ["DJI_0004_1"]);
  assert.deepEqual(stems[3], ["DJI_0005", "DJI_0006"]);
  assert.ok(!stems[0].includes("DJI_0003"));
  assert.equal(groups.length, 6);
  assert.equal(groupTitle(groups[1], "2026-08-14_garage"), "2026-08-14_1215_garage");
  assert.equal(groupTitle(groups[1], "tank farm"), "2026-08-14_1215_tank_farm");
});

test("pairs DJI_0014 + DJI_0014_1 even if clocks drift", () => {
  const groups = groupClips([
    clip({ stem: "DJI_0014", camera: "xt2", rel: "color/xt2/DJI_0014.mp4", startMs: Date.parse("2026-08-18T08:02:11") }),
    clip({
      stem: "DJI_0014_1",
      camera: "z30",
      rel: "color/z30/DJI_0014_1.mp4",
      family: "DJI_0014",
      startMs: Date.parse("2026-08-18T08:02:40"),
    }),
  ]);
  assert.equal(groups.length, 1);
  assert.deepEqual(groups[0].members.map((member) => member.camera).sort(), ["xt2", "z30"]);
});

test("adjacent DJI names without timestamps pair only when durations agree", () => {
  // A missing timestamp is never itself a match: with no clock at all,
  // adjacency needs positive duration agreement.
  const agree = groupClips([
    clip({ stem: "DJI_0006", camera: "xt2", duration: 98.5, startMs: null }),
    clip({ stem: "DJI_0005", camera: "thermal", rel: "thermal/DJI_0005.mov", duration: 99, startMs: null }),
  ]);
  assert.equal(agree.length, 1);
  assert.deepEqual(agree[0].members.map((member) => member.stem).sort(), ["DJI_0005", "DJI_0006"]);

  const disagree = groupClips([
    clip({ stem: "DJI_0006", camera: "xt2", duration: 10, startMs: null }),
    clip({ stem: "DJI_0005", camera: "thermal", rel: "thermal/DJI_0005.mov", duration: 99, startMs: null }),
  ]);
  assert.equal(disagree.length, 2);
});

test("pairs unknown clips by duration across cameras, not by dumping all color together", () => {
  const groups = groupClips([
    clip({ stem: "DJI_0018", camera: "xt2", duration: 62.6, startMs: null }),
    clip({ stem: "DJI_0019", camera: "xt2", duration: 121.2, startMs: null }),
    clip({ stem: "DJI_0017", camera: "thermal", rel: "thermal/DJI_0017.mov", duration: 61.9, startMs: null }),
    clip({ stem: "DJI_0020", camera: "thermal", rel: "thermal/DJI_0020.mov", duration: 121.3, startMs: null }),
  ]);
  const pairs = groups.map((group) => group.members.map((member) => member.stem).sort());
  assert.ok(pairs.some((pair) => pair[0] === "DJI_0017" && pair[1] === "DJI_0018"));
  assert.ok(pairs.some((pair) => pair[0] === "DJI_0019" && pair[1] === "DJI_0020"));
});

test("materialize writes date-titled links and a catalog entry", async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "splat-groups-"));
  const day = path.join(root, "2026-08-14_garage");
  const xt2 = path.join(day, "color", "xt2");
  const thermal = path.join(day, "thermal");
  fs.mkdirSync(xt2, { recursive: true });
  fs.mkdirSync(thermal, { recursive: true });
  const colorFile = path.join(xt2, "DJI_0006.mp4");
  const thermalFile = path.join(thermal, "DJI_0005.mov");
  fs.writeFileSync(colorFile, "color");
  fs.writeFileSync(thermalFile, "thermal");
  const group = {
    startMs: Date.parse("2026-08-14T12:20:19"),
    members: [
      clip({ video: colorFile, rel: "color/xt2/DJI_0006.mp4", stem: "DJI_0006", camera: "xt2", startMs: Date.parse("2026-08-14T12:20:19"), recordedAt: "2026-08-14T12:20:19" }),
      clip({ video: thermalFile, rel: "thermal/DJI_0005.mov", stem: "DJI_0005", camera: "thermal", startMs: Date.parse("2026-08-14T12:20:19"), recordedAt: "2026-08-14T12:20:19" }),
    ],
  };
  const catalog = path.join(root, "outputs");
  const placed = await materializeGroup(day, group, { catalogRoot: catalog, log() {} });
  assert.equal(placed.title, "2026-08-14_1220_garage");
  assert.equal(path.basename(placed.groupDir), "2026-08-14_1220_garage");
  assert.ok(fs.existsSync(path.join(placed.groupDir, clipTitle(group, group.members[0]))));
  assert.ok(fs.existsSync(path.join(placed.groupDir, clipTitle(group, group.members[1]))));
  assert.ok(fs.existsSync(path.join(catalog, placed.title, "group.webloc")));
  assert.equal(fs.readlinkSync(path.join(catalog, placed.title, "group")), placed.groupDir);
  const renamed = renameTakeFolder(placed.groupDir, "tank farm", { catalogRoot: catalog });
  assert.equal(renamed.title, "2026-08-14_1220_tank_farm");
  assert.equal(JSON.parse(fs.readFileSync(path.join(renamed.groupDir, "group.json"), "utf8")).area, "tank farm");
  assert.ok(fs.existsSync(path.join(catalog, renamed.title, "group.webloc")));
  assert.equal(fs.existsSync(path.join(catalog, "2026-08-14_1220_garage")), false);
  fs.rmSync(root, { recursive: true, force: true });
});

test("classifyCamera reads the capture tree, not the DJI number", () => {
  assert.equal(classifyCamera("thermal/DJI_0005.mov"), "thermal");
  assert.equal(classifyCamera("color/z30/DJI_0011.mp4"), "z30");
  assert.equal(classifyCamera("color/xt2/DJI_0003.mp4"), "xt2");
  assert.equal(classifyCamera("xt2_DJI_0006.mp4"), "xt2");
  assert.equal(classifyCamera("srt/DJI_0006.srt"), "srt");
});

test("relatedListingItems pulls timestamped thermal and matching srt", () => {
  const t = "2026-08-14T12:20:19.000Z";
  const items = [
    { id: "color/xt2/DJI_0006.mp4", name: "DJI_0006.mp4", sourceType: "video", camera: "xt2", modifiedAt: t },
    { id: "thermal/DJI_0005.mov", name: "DJI_0005.mov", sourceType: "video", camera: "thermal", modifiedAt: t },
    { id: "color/z30/DJI_0017.mp4", name: "DJI_0017.mp4", sourceType: "video", camera: "z30", modifiedAt: "2026-08-18T08:33:06.000Z" },
    { id: "srt/DJI_0006.srt", name: "DJI_0006.srt", sourceType: "metadata", modifiedAt: t },
  ];
  const related = relatedListingItems(items, items[0]);
  assert.deepEqual(related.map((item) => item.camera).sort(), ["srt", "thermal"]);
});
