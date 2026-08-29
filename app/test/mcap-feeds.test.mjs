import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { after, before, test } from "node:test";
import {
  canonicalTopicFamily,
  decodeFeedFrame,
  feedKind,
  openMcapFeed,
  summarizeIndexedSource,
  thumbnailForFeed,
} from "../public/mcap-feeds.js";

const fixturePath = path.join(import.meta.dirname, "fixtures", "camera-feeds.mcap");
const fixture = fs.readFileSync(fixturePath);
let server;
let url;

before(async () => {
  server = http.createServer((request, response) => {
    const range = request.headers.range;
    if (!range) {
      response.writeHead(200, {
        "Content-Length": fixture.length,
        "Accept-Ranges": "bytes",
      });
      return response.end(fixture);
    }
    const suffix = /^bytes=-(\d+)$/.exec(range);
    const explicit = /^bytes=(\d+)-(\d+)$/.exec(range);
    let start;
    let end;
    if (suffix) {
      start = Math.max(0, fixture.length - Number(suffix[1]));
      end = fixture.length - 1;
    } else if (explicit) {
      start = Number(explicit[1]);
      end = Math.min(fixture.length - 1, Number(explicit[2]));
    } else {
      response.writeHead(416);
      return response.end();
    }
    response.writeHead(206, {
      "Content-Length": end - start + 1,
      "Content-Range": `bytes ${start}-${end}/${fixture.length}`,
      "Accept-Ranges": "bytes",
    });
    response.end(fixture.subarray(start, end + 1));
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  url = `http://127.0.0.1:${server.address().port}/camera-feeds.mcap`;
});

after(async () => {
  await new Promise((resolve) => server.close(resolve));
});

test("recognizes only canonical capture topic families", () => {
  assert.equal(canonicalTopicFamily("/z30/color"), "z30");
  assert.equal(canonicalTopicFamily("/xt2/rgb"), "xt2");
  assert.equal(canonicalTopicFamily("/xt2/thermal"), "xt2-thermal");
  assert.equal(canonicalTopicFamily("/d455/depth"), "d455");
  assert.equal(canonicalTopicFamily("/ipad/lidar/depth"), "ipad-lidar");
  assert.equal(canonicalTopicFamily("/arkit/pose"), "arkit");
  assert.equal(canonicalTopicFamily("/thermal/image"), "thermal");
  assert.equal(canonicalTopicFamily("/device_0/sensor_0/Depth_0/image/data"), "realsense");
  assert.equal(canonicalTopicFamily("/device_0/sensor_1/Color_0/image/data"), "realsense");
  assert.equal(canonicalTopicFamily("/device_0/sensor_0/Infrared_1/image/data"), "realsense");
  assert.equal(canonicalTopicFamily("/unused/camera"), null);
});

test("classifies topics by schema name first, like the L4 mesh worker", () => {
  assert.equal(feedKind("/d455/depth", "arachnid.sensor.DepthImage"), "depth");
  assert.equal(feedKind("/d455/color", "arachnid.sensor.ColorImage"), "color");
  assert.equal(feedKind("/xt2/thermal", "arachnid.sensor.ColorImage"), "thermal");
  assert.equal(feedKind("/d455/camera_info", "arachnid.sensor.CameraInfo"), "camera");
  assert.equal(feedKind("/arkit/pose", "arachnid.geometry.PoseStamped"), "pose");
  assert.equal(feedKind("/device_0/sensor_0/Depth_0/image/data", "sensor_msgs/Image"), "depth");
  assert.equal(feedKind("/device_0/sensor_1/Color_0/image/data", "sensor_msgs/Image"), "color");
  assert.equal(feedKind("/device_0/sensor_0/Infrared_1/image/data", "sensor_msgs/Image"), "color");
});

test("summarizes topic counts without decoding frame payloads", () => {
  const fake = {
    connections: new Map([
      [1, { topic: "/d455/depth", schemaName: "arachnid.sensor.DepthImage" }],
      [2, { topic: "/unused/camera", schemaName: "std_msgs.String" }],
    ]),
    chanTimeline: new Map([[1, [{}, {}, {}]], [2, [{}]]]),
  };
  assert.deepEqual(summarizeIndexedSource(fake), [{
    channelId: 1,
    topic: "/d455/depth",
    schema: "arachnid.sensor.DepthImage",
    family: "d455",
    kind: "depth",
    frameCount: 3,
    encoding: "",
  }]);
});

test("range-indexes the fixture and decodes its first depth frame", async () => {
  const session = await openMcapFeed(url);
  assert.equal(session.frameCount, 3);
  assert.ok(session.chunkCount >= 1);
  assert.equal(session.viewer, null);
  assert.ok(session.source);
  assert.ok(session.feeds.some((feed) => feed.topic === "/d455/depth" && feed.frameCount === 3));
  assert.ok(session.feeds.some((feed) => feed.topic === "/d455/color" && feed.frameCount === 3));
  assert.ok(session.requestLog.every((entry) => entry.spec?.startsWith("bytes=")));

  const frame = await decodeFeedFrame(session, 0);
  assert.equal(frame.depth.width, 16);
  assert.equal(frame.depth.height, 12);
  assert.equal(frame.depth.data[0] | (frame.depth.data[1] << 8), 1000);

  const depthFeed = session.feeds.find((feed) => feed.topic === "/d455/depth");
  const colorFeed = session.feeds.find((feed) => feed.topic === "/d455/color");
  const depthThumb = await thumbnailForFeed(session, depthFeed);
  const colorThumb = await thumbnailForFeed(session, colorFeed);
  assert.equal(depthThumb.depth.width, 16);
  assert.equal(depthThumb.depth.data[0] | (depthThumb.depth.data[1] << 8), 1000);
  assert.notEqual(depthFeed.channelId, colorFeed.channelId);
  assert.equal(Boolean(colorThumb?.depth), false);
});

test("openMcapFeed never full-loads; bag URLs do not fetch", async () => {
  const src = fs.readFileSync(path.join(import.meta.dirname, "../public/mcap-feeds.js"), "utf8");
  assert.doesNotMatch(src, /\bloadIndexedMcap\b/);
  assert.doesNotMatch(src, /[^a-zA-Z]load\s*\(/);

  let gets = 0;
  const bagServer = http.createServer((_request, response) => {
    gets += 1;
    response.writeHead(500);
    response.end("no");
  });
  await new Promise((resolve) => bagServer.listen(0, "127.0.0.1", resolve));
  const bagUrl = `http://127.0.0.1:${bagServer.address().port}/scan.bag`;
  try {
    const session = await openMcapFeed(bagUrl);
    assert.equal(session.deferred, "bag");
    assert.equal(session.viewer, null);
    assert.equal(session.feeds.length, 0);
    assert.equal(gets, 0);
  } finally {
    await new Promise((resolve) => bagServer.close(resolve));
  }
});
