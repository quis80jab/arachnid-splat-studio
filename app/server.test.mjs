import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { after, test } from "node:test";

const tempRoot = fs.mkdtempSync(path.join(os.tmpdir(), "splat-studio-test-"));
process.env.SPLAT_STUDIO_PORT = "0";
process.env.SPLAT_STUDIO_SITE = path.join(tempRoot, "site");
process.env.SPLAT_STUDIO_JOB_DIR = path.join(tempRoot, "jobs");
fs.mkdirSync(process.env.SPLAT_STUDIO_SITE, { recursive: true });
const fixturePath = path.join(import.meta.dirname, "test", "fixtures", "camera-feeds.mcap");
fs.copyFileSync(fixturePath, path.join(process.env.SPLAT_STUDIO_SITE, "camera-feeds.mcap"));
fs.writeFileSync(path.join(process.env.SPLAT_STUDIO_SITE, "capture.mp4"), Buffer.from("video-fixture"));
fs.writeFileSync(path.join(process.env.SPLAT_STUDIO_SITE, "capture.srt"), "1\n00:00:00,000 --> 00:00:01,000\nGPS(37,-122,10M) BAROMETER:5M\n");

const { ready, server } = await import("./server.mjs");
const studio = await ready;

after(async () => {
  await new Promise((resolve) => server.close(resolve));
  fs.rmSync(tempRoot, { recursive: true, force: true });
});

test("serves health, graph, and disk-derived state", async () => {
  const health = await fetch(`${studio.url}/api/health`).then((response) => response.json());
  assert.equal(health.ok, true);
  assert.equal(health.port, studio.port);
  assert.equal(health.site, process.env.SPLAT_STUDIO_SITE);

  const graph = await fetch(`${studio.url}/api/graph`).then((response) => response.json());
  assert.ok(graph.nodes.some((node) => node.id === "train"));

  const state = await fetch(`${studio.url}/api/state`).then((response) => response.json());
  assert.equal(state.site, process.env.SPLAT_STUDIO_SITE);
  assert.ok(Array.isArray(state.nodes));

  const targets = await fetch(`${studio.url}/api/targets`).then((response) => response.json());
  assert.equal(targets.targets.hostinger.kind, "remote");
  assert.ok(graph.nodes.find((node) => node.id === "train").whereOptions.includes("hostinger"));
  assert.ok(graph.nodes.find((node) => node.id === "mesh").whereOptions.includes("mac"));
  assert.ok(graph.edges.some(([from, to]) => from === "train" && to === "mesh"));
  assert.ok(graph.edges.some(([from, to]) => from === "mcap-merge" && to === "segment"));
  assert.equal(graph.edges.some(([from, to]) => from === "mesh" && to === "segment"), false);
});

test("serves Three.js locally without a CDN", async () => {
  const response = await fetch(`${studio.url}/vendor/three/build/three.module.js`);
  assert.equal(response.status, 200);
  assert.match(response.headers.get("content-type"), /javascript/);
  assert.match(await response.text(), /WebGLRenderer/);
  for (const addon of ["controls/OrbitControls.js", "loaders/PLYLoader.js"]) {
    const addonResponse = await fetch(`${studio.url}/three-addons/${addon}`);
    assert.equal(addonResponse.status, 200);
    assert.match(addonResponse.headers.get("content-type"), /javascript/);
  }
});

test("persists editable graph state without accepting execution contract changes", async () => {
  const graph = await fetch(`${studio.url}/api/graph`).then((response) => response.json());
  const viewer = graph.nodes.find((node) => node.id === "viewer");
  viewer.position = { x: 123, y: 456 };
  viewer.run = "arbitrary-command";
  graph.edges.push(["viewer", "not-a-real-node"]);
  const ingest = graph.nodes.find((node) => node.id === "video-ingest");
  ingest.params.input = "inputs/capture.mp4";
  ingest.params.metadata = "inputs/capture.srt";
  graph.inputs = [{
    relativePath: "inputs/camera-feeds.mcap",
    provider: "local",
    sourceId: "camera-feeds.mcap",
    importedAt: "2026-08-24T00:00:00.000Z",
    bytes: 4041,
    boundNode: "mcap-merge",
    camera: "mcap",
  }];

  const response = await fetch(`${studio.url}/api/graph`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(graph),
  });
  assert.equal(response.status, 200);
  const saved = await response.json();
  const savedViewer = saved.nodes.find((node) => node.id === "viewer");
  const savedIngest = saved.nodes.find((node) => node.id === "video-ingest");
  assert.deepEqual(savedViewer.position, { x: 123, y: 456 });
  assert.equal(savedViewer.run, null);
  assert.equal(saved.edges.some((edge) => edge[1] === "not-a-real-node"), false);
  assert.equal(saved.inputs[0].boundNode, "mcap-merge");
  assert.equal(saved.inputs[0].camera, "mcap");
  assert.equal(savedIngest.params.input, "inputs/capture.mp4");
  assert.equal(savedIngest.params.metadata, "inputs/capture.srt");
  assert.equal(fs.existsSync(path.join(process.env.SPLAT_STUDIO_SITE, "studio-graph.json")), true);
});

test("browses local MCAP files, forwards ranges, and rejects traversal", async () => {
  const listed = await fetch(`${studio.url}/api/sources/local/items`).then((response) => response.json());
  assert.ok(listed.items.some((item) => item.id === "camera-feeds.mcap"));
  assert.ok(listed.items.some((item) => item.id === "capture.mp4" && item.sourceType === "video"));
  assert.ok(listed.items.some((item) => item.id === "capture.srt" && item.sourceType === "metadata"));

  const ranged = await fetch(
    `${studio.url}/api/sources/local/content?id=${encodeURIComponent("camera-feeds.mcap")}`,
    { headers: { Range: "bytes=0-7" } }
  );
  assert.equal(ranged.status, 206);
  assert.equal(ranged.headers.get("content-range"), `bytes 0-7/${fs.statSync(fixturePath).size}`);
  assert.equal((await ranged.arrayBuffer()).byteLength, 8);

  const video = await fetch(`${studio.url}/api/sources/local/content?id=capture.mp4`, {
    headers: { Range: "bytes=0-4" },
  });
  assert.equal(video.status, 206);
  assert.equal(video.headers.get("content-type"), "video/mp4");

  const escaped = await fetch(
    `${studio.url}/api/sources/local/content?id=${encodeURIComponent("../../etc/passwd")}`
  );
  assert.equal(escaped.status, 400);
});

test("accepts browser fallback uploads with provenance", async () => {
  const fixture = fs.readFileSync(fixturePath);
  const response = await fetch(`${studio.url}/api/sources/upload?name=browser-fixture.mcap`, {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream" },
    body: fixture,
  });
  assert.equal(response.status, 201);
  const imported = await response.json();
  assert.equal(imported.relativePath, "inputs/browser-fixture.mcap");
  assert.equal(fs.existsSync(path.join(process.env.SPLAT_STUDIO_SITE, `${imported.relativePath}.source.json`)), true);
});
