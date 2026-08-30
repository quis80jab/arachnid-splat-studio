import assert from "node:assert/strict";
import { test } from "node:test";
import {
  ROSBAG_MAGIC,
  bufferSource,
  classifyBagTopic,
  decodeRosCameraInfo,
  encodeFrameForWire,
  firstFrames,
  indexBag,
  parseHeaderFields,
  previewFromMessage,
  rawDepthToU16,
  rawImageToRgb,
} from "../lib/rosbag.mjs";

import { buildBag, cameraInfoMessage, field, rosTime, u32le, u8 } from "./fixtures/make-bag.mjs";

// ---------------------------------------------------------------------------

test("parseHeaderFields reads key=value blocks and stops on a truncated tail", () => {
  const good = Buffer.concat([field("op", u8(7)), field("topic", "/a")]);
  const fields = parseHeaderFields(good);
  assert.equal(fields.op[0], 7);
  assert.equal(fields.topic.toString(), "/a");
  assert.deepEqual(Object.keys(parseHeaderFields(good.subarray(0, good.length - 1))), ["op"]);
});

test("indexBag lists topics, counts and rates from the trailing index", async () => {
  const index = await indexBag(bufferSource(buildBag()));
  assert.equal(index.via, "trailing-index");
  assert.equal(index.chunkCount, 1);
  assert.equal(index.connectionCount, 4);
  assert.equal(index.durationSec, 2);
  const color = index.topics.find((t) => t.topic.endsWith("Color_0/image/data"));
  assert.equal(color.count, 2);
  assert.equal(color.kind, "color");
  assert.equal(color.hz, 1);
  assert.equal(index.topics.find((t) => t.topic.endsWith("Depth_0/image/data")).kind, "depth");
  assert.equal(index.topics.find((t) => t.topic.endsWith("info/camera_info")).kind, "camera");
});

test("a bag with no index_pos still lists its topics from a header-only walk", async () => {
  const index = await indexBag(bufferSource(buildBag({ withIndex: false })));
  assert.equal(index.via, "sequential-walk");
  assert.equal(index.connectionCount, 4);
  // IndexData headers carry the per-connection counts, so the walk never has
  // to inflate a chunk to know how many messages a topic holds.
  assert.equal(index.topics.find((t) => t.topic.endsWith("Color_0/image/data")).count, 2);
});

test("a file that is not a rosbag refuses by magic", async () => {
  await assert.rejects(() => indexBag(bufferSource(Buffer.from("PKnot a bag at all"))), /not a rosbag/);
});

test("firstFrames decodes one real frame per camera topic", async () => {
  const { frames, chunksRead } = await firstFrames(bufferSource(buildBag()));
  assert.equal(chunksRead, 1, "one chunk covers every topic — it must not be inflated twice");
  const color = frames.find((f) => f.kind === "rgb");
  assert.equal(color.sourceWidth, 4);
  assert.equal(color.sourceHeight, 2);
  // bgr8 with a 5-byte row pad: pixel (0,0) was written B=10 G=100 R=200.
  assert.deepEqual([...color.rgb.subarray(0, 3)], [200, 100, 10]);
  // Row 1 is only correct if `step` was honoured rather than width*3.
  assert.deepEqual([...color.rgb.subarray(4 * 3, 4 * 3 + 3)], [201, 101, 11]);

  const depth = frames.find((f) => f.kind === "depth");
  assert.equal(depth.width, 4);
  assert.equal(depth.data.readUInt16LE(2 * 2), 14);

  const camera = frames.find((f) => f.kind === "camera");
  assert.equal(camera.width, 848);
  assert.equal(camera.fx, 421.5);
});

test("a KeyValue stream under a Depth_0 path is data, not depth", () => {
  // The real librealsense bag carries /device_0/sensor_0/Depth_0/image/metadata
  // as diagnostic_msgs/KeyValue. Classifying on the topic name would put it in
  // the depth lane and then fail to decode it as an image.
  assert.equal(classifyBagTopic("/device_0/sensor_0/Depth_0/image/metadata", "diagnostic_msgs/KeyValue"), "data");
  assert.equal(classifyBagTopic("/device_0/sensor_0/Depth_0/image/data", "sensor_msgs/Image"), "depth");
  assert.equal(classifyBagTopic("/xt2/thermal/image", "sensor_msgs/Image"), "thermal");
  assert.equal(classifyBagTopic("/some/pose", ""), "pose");
});

test("rawImageToRgb decimates to maxWidth and refuses an encoding it cannot read", () => {
  const image = { width: 100, height: 50, encoding: "rgb8", step: 300, data: Buffer.alloc(300 * 50, 7) };
  const small = rawImageToRgb(image, 10);
  assert.equal(small.width, 10);
  assert.equal(small.height, 5);
  assert.equal(small.rgb.length, 10 * 5 * 3);
  assert.equal(rawImageToRgb({ ...image, encoding: "bayer_rggb8" }, 10), null);
});

test("rawDepthToU16 keeps 16-bit samples little-endian", () => {
  const data = Buffer.alloc(8);
  data.writeUInt16LE(1234, 0);
  data.writeUInt16LE(5678, 2);
  const out = rawDepthToU16({ width: 4, height: 1, step: 8, data }, 4);
  assert.equal(out.data.readUInt16LE(0), 1234);
  assert.equal(out.data.readUInt16LE(2), 5678);
});

test("previewFromMessage passes a CompressedImage through as JPEG bytes", () => {
  const jpeg = Buffer.from([0xff, 0xd8, 0xff, 0xd9]);
  const body = Buffer.concat([
    u32le(1),
    rosTime(5, 0),
    u32le(0),
    u32le(4),
    Buffer.from("jpeg", "utf8"),
    u32le(jpeg.length),
    jpeg,
  ]);
  const preview = previewFromMessage("sensor_msgs/CompressedImage", body);
  assert.equal(preview.kind, "jpeg");
  assert.deepEqual([...preview.jpeg], [...jpeg]);
  const wire = encodeFrameForWire({ topic: "/c", ...preview });
  assert.equal(wire.jpeg, jpeg.toString("base64"));
});

test("decodeRosCameraInfo walks past D to reach K", () => {
  const info = decodeRosCameraInfo(cameraInfoMessage(640, 480, 1, 2, 3, 4));
  assert.deepEqual(info, { width: 640, height: 480, fx: 1, fy: 2, cx: 3, cy: 4 });
});

test("encodeFrameForWire base64s pixels and surfaces a per-topic error", () => {
  const rgb = encodeFrameForWire({ topic: "/c", kind: "rgb", width: 1, height: 1, rgb: Buffer.from([1, 2, 3]) });
  assert.equal(rgb.rgb, Buffer.from([1, 2, 3]).toString("base64"));
  assert.equal(encodeFrameForWire({ topic: "/c", kind: "rgb", error: "boom" }).error, "boom");
});
