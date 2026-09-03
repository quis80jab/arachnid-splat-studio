import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { after, test } from "node:test";

const tempRoot = fs.mkdtempSync(path.join(os.tmpdir(), "splat-studio-test-"));
process.env.SPLAT_STUDIO_PORT = "0";
process.env.SPLAT_STUDIO_SITE = path.join(tempRoot, "site");
process.env.SPLAT_STUDIO_JOB_DIR = path.join(tempRoot, "jobs");
// Named pipelines and the recent list must never touch the developer's real
// app support directory when the suite runs.
process.env.SPLAT_STUDIO_APP_DIR = path.join(tempRoot, "app");
fs.mkdirSync(process.env.SPLAT_STUDIO_SITE, { recursive: true });
const fixturePath = path.join(import.meta.dirname, "test", "fixtures", "camera-feeds.mcap");
fs.copyFileSync(fixturePath, path.join(process.env.SPLAT_STUDIO_SITE, "camera-feeds.mcap"));
fs.writeFileSync(path.join(process.env.SPLAT_STUDIO_SITE, "capture.mp4"), Buffer.from("video-fixture"));
fs.writeFileSync(path.join(process.env.SPLAT_STUDIO_SITE, "capture.srt"), "1\n00:00:00,000 --> 00:00:01,000\nGPS(37,-122,10M) BAROMETER:5M\n");

// GEO fixture: a georeferenced site with a two-frame SRT track. The tiles key
// is forced absent so the key-absent contract is what gets asserted, whatever
// the developer's environment happens to hold.
delete process.env.SPLAT_STUDIO_GOOGLE_TILES_KEY;
delete process.env.GOOGLE_MAPS_KEY;
process.env.SPLAT_STUDIO_SECRETS_FILE = path.join(tempRoot, "no-such-secrets.env");
fs.mkdirSync(path.join(process.env.SPLAT_STUDIO_SITE, "meta"), { recursive: true });
fs.writeFileSync(
  path.join(process.env.SPLAT_STUDIO_SITE, "meta", "geo.json"),
  JSON.stringify({ enu_origin_llh: [39.1452, -84.5394, 80.66], scale_source: "gps" })
);
fs.writeFileSync(
  path.join(process.env.SPLAT_STUDIO_SITE, "meta", "frames.json"),
  JSON.stringify({
    frames: [
      { name: "0001.jpg", t: 0, lat: 39.1452, lon: -84.5394, baro: 58.7 },
      { name: "0002.jpg", t: 1.25, lat: 39.1456, lon: -84.5388, baro: 62.7 },
    ],
  })
);

// A real rosbag1 file so /api/bag/* is proven against bytes, not a mock.
const { buildBag } = await import("./test/fixtures/make-bag.mjs");
fs.writeFileSync(path.join(process.env.SPLAT_STUDIO_SITE, "scan.bag"), buildBag());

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
  for (const addon of [
    "controls/OrbitControls.js",
    "loaders/PLYLoader.js",
    "loaders/GLTFLoader.js",
    "loaders/DRACOLoader.js",
  ]) {
    const addonResponse = await fetch(`${studio.url}/three-addons/${addon}`);
    assert.equal(addonResponse.status, 200);
    assert.match(addonResponse.headers.get("content-type"), /javascript/);
  }
  const draco = await fetch(`${studio.url}/three-addons/libs/draco/draco_decoder.wasm`);
  assert.equal(draco.status, 200);
  assert.equal(draco.headers.get("content-type"), "application/wasm");
});

test("serves the 3D tiles renderer locally without a CDN", async () => {
  for (const entry of ["build/index.js", "build/index.plugins.js"]) {
    const response = await fetch(`${studio.url}/vendor/3d-tiles-renderer/${entry}`);
    assert.equal(response.status, 200);
    assert.match(response.headers.get("content-type"), /javascript/);
  }
  const plugins = await fetch(`${studio.url}/vendor/3d-tiles-renderer/build/index.plugins.js`).then((r) => r.text());
  assert.match(plugins, /GoogleCloudAuthPlugin/);
  const escaped = await fetch(`${studio.url}/vendor/3d-tiles-renderer/../../package.json`);
  assert.equal(escaped.status, 404);
});

test("geo config reports the key-absent state without inventing a key", async () => {
  const config = await fetch(`${studio.url}/api/geo/config`).then((response) => response.json());
  assert.equal(config.ok, true);
  assert.equal(config.hasKey, false);
  assert.equal(config.key, null);
  assert.equal(config.keySource, null);
  assert.equal(config.tilesetUrl, null);
  assert.equal(config.keyEnv, "SPLAT_STUDIO_GOOGLE_TILES_KEY");
  assert.match(config.note, /SPLAT_STUDIO_GOOGLE_TILES_KEY/);
  assert.equal(config.origin.lat, 39.1452);
});

test("geo track merges geo.json and frames.json into a placed pose track", async () => {
  const track = await fetch(`${studio.url}/api/geo/track`).then((response) => response.json());
  assert.equal(track.ok, true);
  assert.equal(track.source, "srt");
  assert.equal(track.count, 2);
  assert.equal(track.scaleSource, "gps");
  assert.deepEqual(track.origin, { lat: 39.1452, lon: -84.5394, alt: 80.66 });
  const [first, second] = track.frames;
  assert.equal(first.name, "0001.jpg");
  // Frame 1 is the origin and the baro datum.
  assert.ok(Math.hypot(...first.enu) < 1e-6);
  assert.ok(Math.abs(first.alt - 80.66) < 1e-6);
  // Frame 2 is north-east of it and 4 m higher.
  assert.ok(second.enu[0] > 0 && second.enu[1] > 0);
  assert.ok(Math.abs(second.enu[2] - 4) < 0.01);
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
    role: "mcap",
    roleSource: "explicit",
    groupId: "tk_0123456789ab",
    bogusField: "dropped",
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
  assert.equal(saved.inputs[0].role, "mcap");
  assert.equal(saved.inputs[0].roleSource, "explicit");
  assert.equal(saved.inputs[0].groupId, "tk_0123456789ab");
  assert.equal("bogusField" in saved.inputs[0], false);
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

test("indexes a local .bag without transferring it, and refuses a non-bag", async () => {
  const index = await fetch(`${studio.url}/api/bag/index?provider=local&id=scan.bag`).then((r) => r.json());
  assert.equal(index.ok, true);
  assert.equal(index.format, "rosbag1");
  assert.equal(index.via, "trailing-index");
  assert.equal(index.chunkCount, 1);
  assert.equal(index.topics.find((t) => t.topic.endsWith("Color_0/image/data")).count, 2);

  const notABag = await fetch(`${studio.url}/api/bag/index?provider=local&id=camera-feeds.mcap`);
  assert.equal(notABag.status, 400);
  assert.match((await notABag.json()).error, /not a \.bag/);

  const escaped = await fetch(
    `${studio.url}/api/bag/index?provider=local&id=${encodeURIComponent("../../etc/passwd.bag")}`
  );
  assert.equal(escaped.status, 400);
});

test("serves first bag frames as wire payloads the feeds UI can paint", async () => {
  const body = await fetch(`${studio.url}/api/bag/frames?provider=local&id=scan.bag&maxWidth=64`).then((r) => r.json());
  assert.equal(body.ok, true);
  assert.equal(body.chunksRead, 1);
  assert.deepEqual(body.errors, []);
  const colour = body.frames.find((frame) => frame.kind === "rgb");
  assert.equal(colour.sourceWidth, 4);
  assert.equal(Buffer.from(colour.rgb, "base64").length, colour.width * colour.height * 3);
  const depth = body.frames.find((frame) => frame.kind === "depth");
  assert.equal(Buffer.from(depth.data, "base64").length, depth.width * depth.height * 2);
  assert.ok(body.frames.some((frame) => frame.kind === "camera" && frame.fx === 421.5));
  // The index summary rides along, but never the raw connection/chunk tables.
  assert.equal(body.index.connections, undefined);
});

test("mcap-merge refuses through dispatch when the pose source is not on disk", async () => {
  const submit = await fetch(`${studio.url}/api/dispatch/submit`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ nodeId: "mcap-merge", where: "mac", params: { poseSource: "reconstruction", fps: 1 } }),
  });
  assert.equal(submit.status, 202);
  const { id } = await submit.json();
  let job = null;
  for (let attempt = 0; attempt < 60; attempt += 1) {
    job = await fetch(`${studio.url}/api/dispatch/job/${id}`).then((r) => r.json());
    if (job.status === "complete" || job.status === "failed") break;
    await new Promise((resolve) => setTimeout(resolve, 50));
  }
  assert.equal(job.status, "failed");
  // capture.mp4 is a 13-byte stub, so the refusal lands on ffprobe before any
  // frame is extracted — either way, no `.mcap-merge.done` is written.
  assert.match(job.error, /assemble refused/);
  assert.equal(fs.existsSync(path.join(process.env.SPLAT_STUDIO_SITE, ".mcap-merge.done")), false);

  // The UI paints red off this, so the failure has to reach /api/state from
  // the job record rather than being invented by the browser.
  const state = await fetch(`${studio.url}/api/state`).then((r) => r.json());
  assert.equal(state.nodes.find((node) => node.id === "mcap-merge").status, "failed");
  assert.equal(state.nodes.find((node) => node.id === "poses").status, "idle");
});

test("persists a COMBINE assembly: the cb_ group id and the forced provenance", async () => {
  const graph = await fetch(`${studio.url}/api/graph`).then((response) => response.json());
  const merge = graph.nodes.find((node) => node.id === "mcap-merge");
  merge.params.color = "inputs/capture.mp4";
  merge.params.metadata = "inputs/capture.srt";
  merge.params.group = "cb_0123456789abcdef";
  graph.inputs = [{
    relativePath: "inputs/capture.mp4",
    provider: "local",
    sourceId: "capture.mp4",
    importedAt: "2026-08-29T12:00:00.000Z",
    bytes: 13,
    boundNode: "mcap-merge",
    camera: "xt2",
    role: "xt2",
    roleSource: "filename",
    groupId: "cb_0123456789abcdef",
    originGroupId: "tk_0123456789ab",
    groupKind: "combine",
    combineSlot: "color1",
  }];
  graph.combine = {
    version: 1,
    groupId: "cb_0123456789abcdef",
    poseSource: "both",
    reconstruction: "/sites/dji0014-0829",
    verdict: "no-overlap",
    verdictDetail: "color1 and thermal are 3540 s apart",
    verdictEvidence: ["gap=3540s"],
    forced: true,
    forcedAt: "2026-08-29T12:00:00.000Z",
    slots: [{
      slot: "color1", name: "capture.mp4", provider: "local", sourceId: "capture.mp4",
      relativePath: "inputs/capture.mp4", role: "xt2", roleSource: "filename",
      originGroupId: "tk_0123456789ab", startMs: 1, endMs: 2, timeSource: "srt-recorded-at",
      detail: { width: 3840, height: 2160, durationS: 62.4, cues: 604, recordedAt: "2026-08-29T08:01:56" },
      bogusField: "dropped",
    }],
    bogusField: "dropped",
  };

  const saved = await fetch(`${studio.url}/api/graph`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(graph),
  }).then((response) => response.json());

  // A user-built assembly id is as real a binding as a take the engine found.
  assert.equal(saved.inputs[0].groupId, "cb_0123456789abcdef");
  assert.equal(saved.inputs[0].originGroupId, "tk_0123456789ab");
  assert.equal(saved.inputs[0].combineSlot, "color1");
  assert.equal(saved.inputs[0].groupKind, "combine");
  assert.equal(saved.nodes.find((node) => node.id === "mcap-merge").params.group, "cb_0123456789abcdef");
  assert.equal(saved.combine.forced, true);
  assert.equal(saved.combine.verdict, "no-overlap");
  assert.equal(saved.combine.poseSource, "both");
  assert.equal(saved.combine.slots[0].detail.cues, 604);
  assert.equal("bogusField" in saved.combine, false);
  assert.equal("bogusField" in saved.combine.slots[0], false);

  // …and it survives the round trip through disk.
  const reread = await fetch(`${studio.url}/api/graph`).then((response) => response.json());
  assert.equal(reread.combine.groupId, "cb_0123456789abcdef");
  assert.equal(reread.combine.forced, true);

  // A verdict or pose source the tray never emits is coerced, not stored.
  const coerced = await fetch(`${studio.url}/api/graph`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...graph, combine: { ...graph.combine, verdict: "definitely", poseSource: "vibes", groupId: "nope" } }),
  }).then((response) => response.json());
  assert.equal(coerced.combine.verdict, "empty");
  assert.equal(coerced.combine.poseSource, "srt");
  assert.equal(coerced.combine.groupId, null);
});

// ---------------------------------------------------------------------------
// Named pipelines — the FILE menu's storage.
// ---------------------------------------------------------------------------

test("a pipeline round-trips through the API and lands under <site>/pipelines", async () => {
  const graph = await fetch(`${studio.url}/api/graph`).then((r) => r.json());
  graph.nodes.find((node) => node.id === "poses").params.initMinTriAngle = 7;

  const saved = await fetch(`${studio.url}/api/pipelines/site/Orbit%20Tuned`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(graph),
  }).then((r) => r.json());
  assert.equal(saved.name, "orbit-tuned");
  assert.equal(saved.path, path.join(process.env.SPLAT_STUDIO_SITE, "pipelines", "orbit-tuned.json"));
  assert.equal(fs.existsSync(saved.path), true);

  const listed = await fetch(`${studio.url}/api/pipelines`).then((r) => r.json());
  assert.ok(listed.pipelines.some((entry) => entry.scope === "site" && entry.name === "orbit-tuned"));
  assert.equal(listed.recent[0].name, "orbit-tuned");

  const read = await fetch(`${studio.url}/api/pipelines/site/orbit-tuned`).then((r) => r.json());
  assert.equal(read.graph.nodes.find((node) => node.id === "poses").params.initMinTriAngle, 7);
  // A stored pipeline is the same shape as studio-graph.json, so applying it
  // is just PUT /api/graph and the migrations run there.
  const applied = await fetch(`${studio.url}/api/graph`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(read.graph),
  }).then((r) => r.json());
  assert.equal(applied.nodes.find((node) => node.id === "poses").params.initMinTriAngle, 7);
});

test("a pipeline file can never be written outside its own directory", async () => {
  const graph = await fetch(`${studio.url}/api/graph`).then((r) => r.json());
  const put = (name) =>
    fetch(`${studio.url}/api/pipelines/site/${name}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(graph),
    });

  // Slugging removes every separator, so a traversal name becomes an ordinary
  // filename inside pipelines/ and nothing above the site is touched.
  const escaped = await put(encodeURIComponent("../../escaped")).then((r) => r.json());
  assert.equal(escaped.path, path.join(process.env.SPLAT_STUDIO_SITE, "pipelines", "escaped.json"));
  assert.equal(fs.existsSync(path.join(tempRoot, "escaped.json")), false);
  assert.equal(fs.existsSync(path.join(process.env.SPLAT_STUDIO_SITE, "..", "escaped.json")), false);

  const empty = await put(encodeURIComponent("../.."));
  assert.equal(empty.status, 400);
  assert.match((await empty.json()).error, /must contain a letter or digit/);

  const scope = await fetch(`${studio.url}/api/pipelines/elsewhere/x`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(graph),
  });
  assert.equal(scope.status, 400);
  assert.match((await scope.json()).error, /unknown pipeline scope/);

  assert.equal((await fetch(`${studio.url}/api/pipelines/site/ghost`)).status, 404);
});

test("a hand-edited pipeline cannot introduce a node the runners do not know", async () => {
  const written = await fetch(`${studio.url}/api/pipelines/library/rogue`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      nodes: [{ id: "train" }, { id: "rm-rf", run: "rm", where: "mac" }],
      edges: [["train", "rm-rf"], ["train", "mesh"]],
    }),
  }).then((r) => r.json());
  const stored = JSON.parse(fs.readFileSync(written.path, "utf8"));
  assert.equal(stored.nodes.some((node) => node.id === "rm-rf"), false);
  assert.equal(stored.edges.some(([, to]) => to === "rm-rf"), false);
  assert.ok(stored.edges.some(([from, to]) => from === "train" && to === "mesh"));
});

test("the recent list spans sites, rotates, and only records real pipelines", async () => {
  const post = (body) =>
    fetch(`${studio.url}/api/recent`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });

  const ok = await post({ scope: "site", name: "orbit-tuned" }).then((r) => r.json());
  assert.equal(ok.recent[0].name, "orbit-tuned");
  assert.equal(ok.recent[0].site, process.env.SPLAT_STUDIO_SITE);
  assert.ok(ok.recent.length <= 10);

  const missing = await post({ scope: "site", name: "never-saved" });
  assert.equal(missing.status, 400);

  const listed = await fetch(`${studio.url}/api/recent`).then((r) => r.json());
  assert.equal(listed.recent[0].name, "orbit-tuned");
  assert.equal(
    listed.recent.filter((entry) => entry.name === "orbit-tuned").length,
    1,
    "reopening moves an entry up, it does not duplicate it"
  );
});

test("NEW reads the pristine shipped graph, not this site's drifted one", async () => {
  const graph = await fetch(`${studio.url}/api/graph`).then((r) => r.json());
  graph.nodes.find((node) => node.id === "poses").params.initMinTriAngle = 11;
  await fetch(`${studio.url}/api/graph`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(graph),
  });
  assert.equal(
    (await fetch(`${studio.url}/api/graph`).then((r) => r.json()))
      .nodes.find((node) => node.id === "poses").params.initMinTriAngle,
    11
  );
  const defaults = await fetch(`${studio.url}/api/graph?defaults=1`).then((r) => r.json());
  assert.equal(defaults.nodes.find((node) => node.id === "poses").params.initMinTriAngle, 4);
});
