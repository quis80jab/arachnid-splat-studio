import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { after, before, test } from "node:test";
import { createSourceRegistry } from "../lib/sources.mjs";

const fixture = path.join(import.meta.dirname, "fixtures", "camera-feeds.mcap");
const tempRoot = fs.mkdtempSync(path.join(os.tmpdir(), "splat-sources-"));
const siteDir = path.join(tempRoot, "site");
const localRoot = path.join(tempRoot, "local");
const driveRoot = path.join(tempRoot, "drive");
const gcsRoot = path.join(tempRoot, "gcs");
let registry;
let presignCalls = 0;
let s3DownloadSignals = 0;

before(() => {
  for (const root of [siteDir, localRoot, driveRoot, gcsRoot]) fs.mkdirSync(root, { recursive: true });
  fs.mkdirSync(path.join(driveRoot, "captures"), { recursive: true });
  fs.copyFileSync(fixture, path.join(localRoot, "local-capture.mcap"));
  fs.writeFileSync(path.join(localRoot, "scan.bag"), Buffer.from("#ROSBAG V2.0\n"));
  const jpeg = Buffer.from([0xff, 0xd8, 0xff, 0xd9]);
  const ath1 = Buffer.alloc(16 + jpeg.length);
  ath1.write("ATH1", 0);
  ath1.writeDoubleLE(12.5, 4);
  ath1.writeUInt32LE(jpeg.length, 12);
  jpeg.copy(ath1, 16);
  fs.writeFileSync(path.join(localRoot, "thermal.bin"), ath1);
  fs.writeFileSync(path.join(localRoot, "weights.bin"), Buffer.from("not-ath1"));
  fs.writeFileSync(path.join(localRoot, "flight.mp4"), Buffer.from("fixture-video"));
  fs.writeFileSync(path.join(localRoot, "flight.srt"), "1\n00:00:00,000 --> 00:00:01,000\nGPS(37,-122,10M) BAROMETER:5M\n");
  fs.copyFileSync(fixture, path.join(driveRoot, "captures", "drive-capture.mcap"));
  fs.copyFileSync(fixture, path.join(gcsRoot, "cloud-capture.mcap"));

  const fixtureBytes = fs.readFileSync(fixture);
  const fetchImpl = async (url, options = {}) => {
    const value = String(url);
    if (value.includes("/api/aws/site/list")) {
      return Response.json({ ok: true, sites: [{ siteId: "tank", scanCount: 1 }] });
    }
    if (value.includes("/api/aws/bag/list")) {
      return Response.json({
        ok: true,
        scans: [{
          scanId: "ipad-pro-m4-001",
          bag_format: "mcap",
          bag_part: "scan.mcap",
          ts: "2026-08-24T12:00:00Z",
          parts: [
            { part: "scan.mcap", size: fixtureBytes.length },
            { part: "scan.bag", size: 2048 },
            { part: "thermal.bin", size: 4096 },
            { part: "DJI_0006.mp4", size: 1234 },
            { part: "DJI_0005.mov", size: 2345 },
            { part: "DJI_0006.srt", size: 456 },
            { part: "report.pdf", size: 789 },
          ],
        }],
      });
    }
    if (value.includes("/api/aws/bag/get-url")) {
      presignCalls += 1;
      return Response.json({ ok: true, url: "https://signed.test/scan.mcap" });
    }
    if (value === "https://signed.test/scan.mcap") {
      if (options.signal) s3DownloadSignals += 1;
      const range = options.headers?.Range;
      const match = /^bytes=(\d+)-(\d+)$/.exec(range || "");
      const start = match ? Number(match[1]) : 0;
      const end = match ? Math.min(Number(match[2]), fixtureBytes.length - 1) : fixtureBytes.length - 1;
      return new Response(fixtureBytes.subarray(start, end + 1), {
        status: range ? 206 : 200,
        headers: {
          "content-length": String(end - start + 1),
          "content-range": `bytes ${start}-${end}/${fixtureBytes.length}`,
          "accept-ranges": "bytes",
        },
      });
    }
    throw new Error(`unexpected fetch: ${value}`);
  };

  const spawnCapture = async (command, args) => {
    assert.equal(command, "gcloud");
    if (args[0] === "auth") return { stdout: "token", stderr: "" };
    if (args[1] === "ls") {
      return {
        stdout: JSON.stringify([{ url: "gs://fixture-bucket/cloud-capture.mcap", size: fs.statSync(fixture).size }]),
        stderr: "",
      };
    }
    if (args[1] === "cp") {
      fs.copyFileSync(path.join(gcsRoot, "cloud-capture.mcap"), args[3]);
      return { stdout: "", stderr: "" };
    }
    throw new Error(`unexpected gcloud args: ${args.join(" ")}`);
  };

  registry = createSourceRegistry({
    siteDir,
    env: {
      SPLAT_STUDIO_LOCAL_ROOT: localRoot,
      SPLAT_STUDIO_GDRIVE_ROOT: driveRoot,
      SPLAT_STUDIO_FLIGHT_BASE: "https://broker.test",
    },
    fetchImpl,
    spawnCapture,
  });
});

after(() => fs.rmSync(tempRoot, { recursive: true, force: true }));

test("normalizes provider health and local/Drive browsing", async () => {
  const statuses = await registry.statuses();
  assert.deepEqual(statuses.map((status) => status.id), ["local", "gdrive", "s3", "gcs"]);
  assert.equal(statuses.every((status) => status.ready), true);

  const local = await registry.list("local");
  assert.deepEqual(local.map((item) => item.sourceType).sort(), ["bag", "mcap", "metadata", "thermal", "video"]);
  assert.equal(local.every((item) => item.previewable), true);
  assert.equal(local.find((item) => item.sourceType === "bag").camera, "bag");
  assert.equal(local.find((item) => item.sourceType === "thermal").camera, "thermal");
  assert.equal(local.some((item) => item.name === "weights.bin"), false);

  const driveFolders = await registry.list("gdrive");
  assert.equal(driveFolders[0].id, "captures");
  const driveMatches = await registry.list("gdrive", { query: "drive-capture" });
  assert.equal(driveMatches[0].id, "captures/drive-capture.mcap");
});

test("rejects traversal and proxies S3 range reads", async () => {
  await assert.rejects(() => registry.list("local", { prefix: "../../etc" }), /escapes source root/);
  const sites = await registry.list("s3");
  assert.equal(sites[0].id, "tank");
  const scans = await registry.list("s3", { prefix: "tank" });
  assert.equal(scans[0].id, "tank/ipad-pro-m4-001");
  const parts = await registry.list("s3", { prefix: scans[0].id });
  assert.deepEqual(parts.map((item) => item.sourceType).sort(), ["bag", "mcap", "metadata", "thermal", "video", "video"]);
  assert.equal(parts.some((item) => item.name === "report.pdf"), false);
  assert.equal(parts.find((item) => item.name === "DJI_0005.mov").camera, "thermal");
  assert.equal(parts.find((item) => item.name === "scan.bag").previewable, true);
  assert.equal(parts.find((item) => item.name === "scan.bag").unsupported, undefined);
  assert.equal(parts.find((item) => item.name === "thermal.bin").sourceType, "thermal");
  const related = await registry.related("s3", parts.find((item) => item.name === "DJI_0006.mp4").id);
  assert.deepEqual(related.map((item) => item.name).sort(), ["DJI_0005.mov", "DJI_0006.mp4", "DJI_0006.srt", "scan.bag", "scan.mcap", "thermal.bin"]);
  const relatedBag = await registry.related("s3", parts.find((item) => item.name === "scan.bag").id);
  assert.ok(relatedBag.some((item) => item.name === "thermal.bin" && item.sourceType === "thermal"));
  const localBag = await registry.related("local", "scan.bag");
  assert.ok(localBag.some((item) => item.name === "thermal.bin" && item.sourceType === "thermal"));
  const mcap = parts.find((item) => item.sourceType === "mcap");
  const content = await registry.content("s3", mcap.id, "bytes=0-7");
  assert.equal(content.response.status, 206);
  assert.equal((await content.response.arrayBuffer()).byteLength, 8);
  await registry.content("s3", mcap.id, "bytes=8-15");
  assert.equal(presignCalls, 1);
});

test("gives an S3 import its own long-lived download signal", async () => {
  const imported = await registry.importSource({
    provider: "s3",
    id: "tank/ipad-pro-m4-001/scan.mcap",
    name: "s3-copy.mcap",
  });
  assert.equal(imported.provider, "s3");
  assert.equal(imported.bytes, fs.statSync(fixture).size);
  assert.equal(s3DownloadSignals > 0, true);
  assert.equal(fs.existsSync(path.join(siteDir, imported.relativePath)), true);
});

test("relatedGroup exposes the engine group with roles, identity, and evidence", async () => {
  const { group } = await registry.relatedGroup("s3", "tank/ipad-pro-m4-001/scan.mcap");
  assert.match(group.groupId, /^tk_[0-9a-f]{12}$/);
  assert.equal(group.kind, "s3-scan");
  assert.equal(group.identity.site, "tank");
  const roles = Object.fromEntries(group.members.map((member) => [member.name, member.role]));
  assert.equal(roles["scan.bag"], "bag");
  assert.equal(roles["scan.mcap"], "mcap");
  assert.equal(roles["thermal.bin"], "thermal-bin");
  assert.ok(group.members.some((member) => member.roleSource === "explicit"));

  // a local folder holding canonical scan files is one container group
  const local = await registry.relatedGroup("local", "scan.bag");
  assert.equal(local.group.kind, "scan-dir");
  assert.ok(local.group.members.some((member) => member.name === "thermal.bin"));
});

test("caches Local and GCS sources with provenance", async () => {
  const local = await registry.importSource({
    provider: "local",
    id: "local-capture.mcap",
    name: "local-copy.mcap",
  });
  assert.equal(local.relativePath, "inputs/local-copy.mcap");
  assert.equal(fs.existsSync(path.join(siteDir, `${local.relativePath}.source.json`)), true);

  const bag = await registry.importSource({ provider: "local", id: "scan.bag", name: "scan.bag" });
  assert.equal(bag.relativePath, "inputs/scan.bag");
  assert.equal(bag.camera, "bag");

  const thermal = await registry.importSource({ provider: "local", id: "thermal.bin", name: "thermal.bin" });
  assert.equal(thermal.relativePath, "inputs/thermal.bin");
  assert.equal(thermal.camera, "thermal");

  const video = await registry.importSource({ provider: "local", id: "flight.mp4", name: "flight.mp4" });
  const metadata = await registry.importSource({ provider: "local", id: "flight.srt", name: "flight.srt" });
  assert.equal(video.relativePath, "inputs/flight.mp4");
  assert.equal(metadata.relativePath, "inputs/flight.srt");

  const authorization = registry.authorizeLocalPath(path.join(localRoot, "local-capture.mcap"));
  const picked = await registry.importSource({ localToken: authorization.token, name: "picked-copy.mcap" });
  assert.equal(picked.provider, "local");
  await assert.rejects(
    () => registry.importSource({ localToken: authorization.token, name: "reused-token.mcap" }),
    /authorization expired/
  );

  const gcs = await registry.importSource({
    provider: "gcs",
    id: "gs://fixture-bucket/cloud-capture.mcap",
    name: "gcs-copy.mcap",
  });
  assert.equal(gcs.provider, "gcs");
  assert.equal(fs.readFileSync(path.join(siteDir, gcs.relativePath)).equals(fs.readFileSync(fixture)), true);

  // v2 provenance: role + group identity survive the import
  const grouped = await registry.importSource({
    provider: "local",
    id: "flight.mp4",
    name: "flight-grouped.mp4",
    role: "xt2",
    roleSource: "sniff",
    groupId: "tk_abcdef123456",
    groupKind: "dji-take",
  });
  assert.equal(grouped.version, 2);
  assert.equal(grouped.role, "xt2");
  assert.equal(grouped.camera, "xt2");   // version-1 readers keep working
  assert.equal(grouped.roleSource, "sniff");
  assert.equal(grouped.groupId, "tk_abcdef123456");
  const sidecar = JSON.parse(fs.readFileSync(path.join(siteDir, `${grouped.relativePath}.source.json`), "utf8"));
  assert.equal(sidecar.groupId, "tk_abcdef123456");
});
