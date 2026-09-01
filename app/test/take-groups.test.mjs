import assert from "node:assert/strict";
import { test } from "node:test";
import {
  bindingForGroup,
  detectRole,
  groupDisplayName,
  groupEntries,
  groupForSelection,
  groupIdOf,
  isNoise,
  normalizeStem,
  refineCameraRole,
  roleFromMagic,
  roleFromResolution,
  s3PartRole,
  sniffEntries,
} from "../lib/take-groups.mjs";

const T0 = Date.parse("2026-08-29T08:01:56Z");

function entry(partial) {
  return { kind: "file", startMs: null, durationS: null, ...partial, id: partial.id, name: partial.name ?? partial.id.split("/").pop() };
}

// ── names + noise ──────────────────────────────────────────────────────

test("normalizeStem strips compound suffixes and duplicate-download markers", () => {
  assert.equal(normalizeStem("orin-2026-08-14T10-02-11Z.thermal.bin"), "orin-2026-08-14t10-02-11z");
  assert.equal(normalizeStem("orin-2026-08-14T10-02-11Z.imu.jsonl"), "orin-2026-08-14t10-02-11z");
  assert.equal(normalizeStem("DJI_0001 (1).mov"), "dji_0001");
  assert.equal(normalizeStem("DJI_0001.srt"), "dji_0001");
  assert.equal(normalizeStem("scan.mcap"), "scan");
});

test("isNoise rejects partials, logs, sentinels, and derived artifacts", () => {
  for (const name of [
    "DJI_0017.mp4.part", "x.tmp", "scan.bag.log", "scan.bag.uploaded",
    ".recorder.json", ".DS_Store", "upload.status", "mesh.glb", "defects.json",
    "clip.mp4.source.json", "a/Rendered/b.mp4",
  ]) assert.ok(isNoise(name), `${name} should be noise`);
  for (const name of ["DJI_0014.mp4", "scan.bag", "thermal.bin", "meta.json", "metadata.yaml", "raw.atr1"]) {
    assert.ok(!isNoise(name), `${name} should NOT be noise`);
  }
});

// ── roles ──────────────────────────────────────────────────────────────

test("role ladder: explicit beats sniff beats filename", () => {
  assert.equal(detectRole(entry({ id: "a/x.mov", explicitRole: "thermal", sniffedRole: "bag" })).role, "thermal");
  assert.equal(detectRole(entry({ id: "a/x.mov", sniffedRole: "bag" })).role, "bag");
  assert.equal(detectRole(entry({ id: "thermal/x.mov" })).role, "thermal");
  assert.equal(detectRole(entry({ id: "a/x.bag" })).role, "bag");
  assert.equal(detectRole(entry({ id: "a/scan.pose.jsonl" })).role, "pose");
});

test("resolution signatures type cameras; generic 1080p stays generic without a DJI name", () => {
  assert.equal(roleFromResolution(640, 512).role, "thermal");
  assert.equal(roleFromResolution(256, 192).role, "thermal");
  assert.equal(roleFromResolution(1920, 1080).role, "z30");
  assert.equal(roleFromResolution(3840, 2160).role, "xt2");
  assert.equal(roleFromResolution(1280, 720), null);
  // thermal signature always wins; DJI name makes resolution authoritative
  assert.equal(refineCameraRole("color", 640, 512, "clip.mov").role, "thermal");
  assert.equal(refineCameraRole("video", 1920, 1080, "DJI_0021.mp4").role, "z30");
  assert.equal(refineCameraRole("thermal", 3840, 2160, "DJI_0022.mp4").role, "xt2");
  // a GoPro 1080p file keeps its filename role
  assert.equal(refineCameraRole("video", 1920, 1080, "gopro.mp4").role, "video");
});

test("magic bytes beat extensions", async () => {
  assert.equal(roleFromMagic(Buffer.from("#ROSBAG V2.0\n")), "bag");
  assert.equal(roleFromMagic(Buffer.from([0x89, 0x4d, 0x43, 0x41, 0x50, 0x30, 0x0d, 0x0a])), "mcap");
  assert.equal(roleFromMagic(Buffer.from("ATH1....")), "thermal-bin");
  assert.equal(roleFromMagic(Buffer.from("ATR1....")), "thermal-bin");
  const entries = [entry({ id: "cap/renamed.mcap" })];
  await sniffEntries(entries, async () => Buffer.from("#ROSBAG V2.0\n"));
  assert.equal(entries[0].sniffedRole, "bag");
  assert.equal(detectRole(entries[0]).roleSource, "sniff");
});

test("s3PartRole maps the part vocabulary", () => {
  assert.equal(s3PartRole("scan.bag"), "bag");
  assert.equal(s3PartRole("scan-mobile.mcap"), "mcap");
  assert.equal(s3PartRole("thermal.bin"), "thermal-bin");
  assert.equal(s3PartRole("raw.atr1"), "thermal-bin");
  assert.equal(s3PartRole("scan.pose.jsonl"), "pose");
  assert.equal(s3PartRole("imu.jsonl"), "imu");
  assert.equal(s3PartRole("manifest.json"), "meta");
  assert.equal(s3PartRole("DJI_0014.mp4"), null);
});

// ── shape B: Orin flat dump ────────────────────────────────────────────

test("Orin flat dump: same-stem sidecars are one take, noise excluded", () => {
  const scan = "orin-2026-08-14T10-02-11Z";
  const groups = groupEntries([
    entry({ id: `cap/${scan}.bag` }),
    entry({ id: `cap/${scan}.mcap` }),
    entry({ id: `cap/${scan}.imu.jsonl` }),
    entry({ id: `cap/${scan}.thermal.bin` }),
    entry({ id: `cap/${scan}.arkit.jsonl` }),
    entry({ id: `cap/${scan}.pose.jsonl` }),
    entry({ id: `cap/${scan}.bag.log` }),
    entry({ id: `cap/${scan}.bag.uploaded` }),
    entry({ id: "cap/.recorder.json" }),
    entry({ id: "cap/other-2026-08-15T09-00-00Z.bag" }),
  ]);
  assert.equal(groups.length, 2);
  const take = groups.find((g) => g.members.length > 1);
  assert.equal(take.kind, "stem-family");
  assert.equal(take.members.length, 6);
  assert.deepEqual(
    take.members.map((m) => m.role).sort(),
    ["arkit", "bag", "imu", "mcap", "pose", "thermal-bin"]
  );
  assert.equal(bindingForGroup(take).boundNode, "mcap-merge");
});

// ── shape C: container dirs ────────────────────────────────────────────

test("scan-dir, thermal-dir, and rosbag2-dir are container groups", () => {
  const groups = groupEntries([
    entry({ id: "scans/arachnid-2026-05-08T11-43-02/scan.mcap" }),
    entry({ id: "scans/arachnid-2026-05-08T11-43-02/thermal.bin" }),
    entry({ id: "scans/arachnid-2026-05-08T11-43-02/meta.json" }),
    entry({ id: "rec/thermal-2026-07-27T14-00-00Z-1/raw.atr1" }),
    entry({ id: "rec/thermal-2026-07-27T14-00-00Z-1/meta.json" }),
    entry({ id: "bags/arachnid-2026-06-01T10-00-00Z/take_0.mcap" }),
    entry({ id: "bags/arachnid-2026-06-01T10-00-00Z/metadata.yaml" }),
  ]);
  assert.equal(groups.length, 3);
  const kinds = groups.map((g) => g.kind).sort();
  assert.deepEqual(kinds, ["rosbag2-dir", "scan-dir", "thermal-dir"]);
  // "scan"/"raw" canonical stems never leak across directories
  const scanDir = groups.find((g) => g.kind === "scan-dir");
  assert.equal(scanDir.members.length, 3);
});

test("two scan dirs with the same canonical file names stay two groups", () => {
  const groups = groupEntries([
    entry({ id: "scans/a/scan.mcap" }),
    entry({ id: "scans/a/thermal.bin" }),
    entry({ id: "scans/b/scan.mcap" }),
    entry({ id: "scans/b/thermal.bin" }),
  ]);
  assert.equal(groups.length, 2);
  assert.ok(groups.every((g) => g.members.length === 2));
});

// ── shape D: S3 scan folder ────────────────────────────────────────────

test("an S3 scan listing is one container group with explicit part roles", () => {
  const parts = ["scan.mcap", "scan.bag", "thermal.bin", "imu.jsonl", "scan.pose.jsonl", "manifest.json"];
  const groups = groupEntries(
    parts.map((part) => entry({
      id: `ipad-pro-m4/arachnid-2026-05-27T19-14-33Z/${part}`,
      explicitRole: s3PartRole(part),
    })),
    { container: { kind: "s3-scan", site: "ipad-pro-m4" } }
  );
  assert.equal(groups.length, 1);
  assert.equal(groups[0].kind, "s3-scan");
  assert.equal(groups[0].identity.site, "ipad-pro-m4");
  assert.equal(groups[0].members.length, parts.length);
  assert.ok(groups[0].members.every((m) => m.roleSource === "explicit"));
});

// ── shape A: DJI + SRT anchor + time/place rules ───────────────────────

test("SRT anchors a take: videos join by same-clock start inside the window", () => {
  const groups = groupEntries([
    entry({ id: "day/srt/DJI_0014.srt", presetRole: "srt", startMs: T0, endMs: T0 + 60_000, gps: { lat: 39.145, lon: -84.5377 } }),
    entry({ id: "day/DJI_0014.mp4", startMs: T0 + 1000 }),                    // container clock, ±1 s
    entry({ id: "day/thermal/DJI_0015.mov", presetRole: "thermal", startMs: T0 + 3000 }),
    entry({ id: "day/DJI_0019.mp4", startMs: T0 + 21 * 60_000 }),             // different flight
  ]);
  const anchor = groups.find((g) => g.members.some((m) => m.role === "srt"));
  assert.deepEqual(anchor.members.map((m) => m.name).sort(), ["DJI_0014.mp4", "DJI_0014.srt", "DJI_0015.mov"]);
  assert.equal(groups.length, 2);
  assert.equal(anchor.identity.gps.lat, 39.145);
});

test("location disagreement splits a time-coincident merge", () => {
  const cincinnati = { lat: 39.145, lon: -84.5377 };
  const miami = { lat: 25.79, lon: -80.19 };
  const groups = groupEntries([
    entry({ id: "a/DJI_0031.mp4", presetRole: "xt2", startMs: T0, gps: cincinnati }),
    entry({ id: "b/DJI_0044.mov", presetRole: "thermal", startMs: T0 + 1000, gps: miami }),
  ]);
  assert.equal(groups.length, 2);
});

test("a missing timestamp never counts as a time match", () => {
  const groups = groupEntries([
    entry({ id: "a/cam1.mp4", presetRole: "xt2", startMs: T0 }),
    entry({ id: "b/cam2.mov", presetRole: "thermal", startMs: null }),
  ]);
  assert.equal(groups.length, 2);
});

test("duplicate-download '(1)' files and same-stem srt attach to the take", () => {
  const groups = groupEntries([
    entry({ id: "100MEDIA/DJI_0001.mov" }),
    entry({ id: "100MEDIA/DJI_0001 (1).mov" }),
    entry({ id: "100MEDIA/DJI_0001.srt", presetRole: "srt" }),
  ]);
  assert.equal(groups.length, 1);
  assert.equal(groups[0].members.length, 3);
});

// ── identity + stability ───────────────────────────────────────────────

test("groupId is stable under listing order", () => {
  const make = (order) => groupEntries(order.map((id) => entry({ id, startMs: T0 })))
    .map((g) => g.groupId).sort();
  const a = make(["d/DJI_0006.mp4", "d/thermal/DJI_0005.mov"]);
  const b = make(["d/thermal/DJI_0005.mov", "d/DJI_0006.mp4"]);
  assert.deepEqual(a, b);
  assert.match(a[0], /^tk_[0-9a-f]{12}$/);
  assert.equal(groupIdOf([{ id: "x" }, { id: "y" }]), groupIdOf([{ id: "y" }, { id: "x" }]));
});

test("groupDisplayName is time+place, or an honest _unknown", () => {
  const named = groupDisplayName({
    identity: { startMs: Date.parse("2026-08-18T08:33:06Z"), gps: { lat: 39.1, lon: -84.53 }, site: null },
    members: [],
  });
  assert.equal(named, "2026-08-18_0833_39.10_-84.53");
  const timeless = groupDisplayName({ identity: { startMs: null, gps: null, site: null }, members: [{ stem: "dji_0005" }] });
  assert.equal(timeless, "undated_dji_0005");
  const placeless = groupDisplayName({ identity: { startMs: Date.parse("2026-08-18T08:33:06Z"), gps: null, site: null }, members: [] });
  assert.equal(placeless, "2026-08-18_0833_unknown");
});

test("groupForSelection always returns the selection's group", () => {
  const entries = [
    entry({ id: "d/DJI_0006.mp4", startMs: T0 }),
    entry({ id: "d/thermal/DJI_0005.mov", presetRole: "thermal", startMs: T0 + 1000 }),
    entry({ id: "d/loner.mp4", startMs: null }),
  ];
  const group = groupForSelection(entries, "d/DJI_0006.mp4");
  assert.equal(group.members.length, 2);
  const single = groupForSelection(entries, "d/loner.mp4");
  assert.equal(single.members.length, 1);
  assert.equal(single.members[0].id, "d/loner.mp4");
});

test("bindingForGroup: mixed groups bind per member", () => {
  const group = groupEntries([
    entry({ id: "d/DJI_0006.mp4", startMs: T0 }),
    entry({ id: "d/DJI_0006.srt", presetRole: "srt", startMs: T0 }),
    entry({ id: "d/orin.bag", startMs: T0 + 1000 }),
  ])[0] ?? null;
  // videos and captures may not merge into one group here; test binding directly
  const binding = bindingForGroup({
    members: [
      { id: "v", role: "xt2" },
      { id: "s", role: "srt" },
      { id: "b", role: "bag" },
    ],
  });
  assert.equal(binding.boundNode, "video-ingest");
  assert.equal(binding.perMember.get("v"), "video-ingest");
  assert.equal(binding.perMember.get("s"), "video-ingest");
  assert.equal(binding.perMember.get("b"), "mcap-merge");
  assert.ok(binding.mixed);
  const captureOnly = bindingForGroup({ members: [{ id: "b", role: "bag" }, { id: "t", role: "thermal-bin" }] });
  assert.equal(captureOnly.boundNode, "mcap-merge");
});

// ── recycled names: filenames are hints, never identity ────────────────

const R0 = Date.parse("2026-08-18T12:02:00Z");
const RDAY = 24 * 3600 * 1000;

function vid(id, startMs, extra = {}) {
  return {
    id, name: id.split("/").pop(), kind: "file",
    startMs, durationS: 60, presetRole: "xt2", ...extra,
  };
}

test("a recycled DJI name from another day never merges (family is time-gated)", () => {
  const groups = groupEntries([
    vid("cardA/DJI_0014.mp4", R0),
    vid("cardB/DJI_0014.mp4", R0 + 11 * RDAY, { presetRole: "thermal" }),
  ]);
  assert.equal(groups.length, 2, "same name, different day = different takes");
});

test("a same-day continuation part still joins its family across dirs", () => {
  const groups = groupEntries([
    vid("color/xt2/DJI_0014.mp4", R0, { durationS: 300 }),
    vid("color/z30/DJI_0014_1.mp4", R0 + 290_000, { presetRole: "z30" }),
  ]);
  assert.equal(groups.length, 1, "continuation starts inside the first part's span");
});

test("same family with one side unclocked does not merge across dirs", () => {
  const groups = groupEntries([
    vid("cardA/DJI_0014.mp4", R0),
    vid("elsewhere/DJI_0014.mov", null, { presetRole: "thermal" }),
  ]);
  assert.equal(groups.length, 2, "no clock, no confirmation, no merge");
});

test("same family unclocked on both sides merges only inside one directory", () => {
  const sameDir = groupEntries([
    vid("dump/DJI_0020.mp4", null),
    vid("dump/DJI_0020.mov", null, { presetRole: "thermal" }),
  ]);
  assert.equal(sameDir.length, 1);
  const crossDir = groupEntries([
    vid("dumpA/DJI_0020.mp4", null),
    vid("dumpB/DJI_0020.mov", null, { presetRole: "thermal" }),
  ]);
  assert.equal(crossDir.length, 2);
});

test("same stem across directories is not identity (stem pass is same-dir only)", () => {
  const groups = groupEntries([
    vid("cardA/DJI_0007.mp4", null),
    { id: "cardB/DJI_0007.srt", name: "DJI_0007.srt", kind: "file", startMs: null, presetRole: "srt" },
  ]);
  assert.equal(groups.length, 2, "cross-dir stem match needs a clock to confirm");
});
