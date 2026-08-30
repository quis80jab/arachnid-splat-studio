// A real rosbag1 v2.0 file, assembled byte by byte. Small enough to reason
// about, structured exactly like the librealsense captures the reader has to
// survive: connections inside the chunk AND repeated in the trailing index.
//
// Shared by test/rosbag.test.mjs and server.test.mjs — the backend needs a
// real bag on disk to prove /api/bag/*.

import assert from "node:assert/strict";
import { test } from "node:test";
import { ROSBAG_MAGIC } from "../../lib/rosbag.mjs";

export function field(key, value) {
  const bytes = Buffer.concat([Buffer.from(`${key}=`, "utf8"), Buffer.isBuffer(value) ? value : Buffer.from(String(value), "utf8")]);
  const len = Buffer.alloc(4);
  len.writeUInt32LE(bytes.length, 0);
  return Buffer.concat([len, bytes]);
}

export const u8 = (v) => Buffer.from([v]);
export const u32le = (v) => {
  const b = Buffer.alloc(4);
  b.writeUInt32LE(v, 0);
  return b;
};
export const u64le = (v) => {
  const b = Buffer.alloc(8);
  b.writeBigUInt64LE(BigInt(v), 0);
  return b;
};
export const rosTime = (sec, nsec) => Buffer.concat([u32le(sec), u32le(nsec)]);

export function record(fields, data = Buffer.alloc(0)) {
  const header = Buffer.concat(fields);
  return Buffer.concat([u32le(header.length), header, u32le(data.length), data]);
}

export function connectionRecord(id, topic, type) {
  return record(
    [field("op", u8(0x07)), field("conn", u32le(id)), field("topic", topic)],
    Buffer.concat([field("topic", topic), field("type", type), field("md5sum", "0".repeat(32)), field("message_definition", "")])
  );
}

/** `sensor_msgs/Image` body. `pad` exercises a step wider than width*channels. */
export function imageMessage({ width, height, encoding, channels, pad = 0, fill }) {
  const step = width * channels + pad;
  const data = Buffer.alloc(step * height);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      for (let c = 0; c < channels; c += 1) data[y * step + x * channels + c] = fill(x, y, c);
    }
    for (let p = 0; p < pad; p += 1) data[y * step + width * channels + p] = 0xee;
  }
  return Buffer.concat([
    u32le(1), // header.seq
    rosTime(1_700_000_000, 0),
    u32le(0), // frame_id ""
    u32le(height),
    u32le(width),
    u32le(encoding.length),
    Buffer.from(encoding, "utf8"),
    u8(0), // is_bigendian
    u32le(step),
    u32le(data.length),
    data,
  ]);
}

export function cameraInfoMessage(width, height, fx, fy, cx, cy) {
  const K = Buffer.alloc(72);
  for (const [i, value] of [fx, 0, cx, 0, fy, cy, 0, 0, 1].entries()) K.writeDoubleLE(value, i * 8);
  return Buffer.concat([
    u32le(1),
    rosTime(1_700_000_000, 0),
    u32le(0),
    u32le(height),
    u32le(width),
    u32le(9),
    Buffer.from("plumb_bob", "utf8"),
    u32le(5),
    Buffer.alloc(40), // D
    K,
  ]);
}

export const CONNS = [
  { id: 0, topic: "/device_0/sensor_1/Color_0/image/data", type: "sensor_msgs/Image" },
  { id: 1, topic: "/device_0/sensor_0/Depth_0/image/data", type: "sensor_msgs/Image" },
  { id: 2, topic: "/device_0/sensor_0/Depth_0/info/camera_info", type: "sensor_msgs/CameraInfo" },
  { id: 3, topic: "/device_0/sensor_0/Depth_0/image/metadata", type: "diagnostic_msgs/KeyValue" },
];

const COLOR = imageMessage({
  width: 4,
  height: 2,
  encoding: "bgr8",
  channels: 3,
  pad: 5, // padded rows: reading width*3 per row would shear the image
  fill: (x, y, c) => [10 + x, 100 + x, 200 + x][c] + y,
});
const DEPTH = imageMessage({
  width: 4,
  height: 2,
  encoding: "16UC1",
  channels: 2,
  fill: (x, y, c) => (c === 0 ? (x + y * 4) * 7 : 0),
});
const INFO = cameraInfoMessage(848, 480, 421.5, 421.5, 424, 240);

export function messageRecord(conn, sec, data) {
  return record([field("op", u8(0x02)), field("conn", u32le(conn)), field("time", rosTime(sec, 0))], data);
}

export function buildBag({ withIndex = true } = {}) {
  const chunkInner = Buffer.concat([
    ...CONNS.map((c) => connectionRecord(c.id, c.topic, c.type)),
    messageRecord(0, 1_700_000_000, COLOR),
    messageRecord(1, 1_700_000_000, DEPTH),
    messageRecord(2, 1_700_000_000, INFO),
    messageRecord(3, 1_700_000_000, Buffer.from("key\0value")),
    messageRecord(0, 1_700_000_002, COLOR),
    messageRecord(1, 1_700_000_002, DEPTH),
  ]);
  const chunk = record(
    [field("op", u8(0x05)), field("compression", "none"), field("size", u32le(chunkInner.length))],
    chunkInner
  );
  const indexData = Buffer.concat(
    CONNS.map((c) =>
      record(
        [field("op", u8(0x04)), field("ver", u32le(1)), field("conn", u32le(c.id)), field("count", u32le(c.id < 2 ? 2 : 1))],
        Buffer.alloc(0)
      )
    )
  );

  // The bag header is written first and must name index_pos, so it is built
  // at a fixed size and its offset arithmetic done up front.
  const headerFields = [
    field("op", u8(0x03)),
    field("index_pos", u64le(0)),
    field("conn_count", u32le(CONNS.length)),
    field("chunk_count", u32le(1)),
  ];
  const headerLength = headerFields.reduce((n, f) => n + f.length, 0);
  const headerRecordLength = 4 + headerLength + 4;
  const chunkPos = ROSBAG_MAGIC.length + headerRecordLength;
  const indexPos = chunkPos + chunk.length + indexData.length;

  const chunkInfo = record(
    [
      field("op", u8(0x06)),
      field("ver", u32le(1)),
      field("chunk_pos", u64le(chunkPos)),
      field("start_time", rosTime(1_700_000_000, 0)),
      field("end_time", rosTime(1_700_000_002, 0)),
      field("count", u32le(CONNS.length)),
    ],
    Buffer.concat(CONNS.map((c) => Buffer.concat([u32le(c.id), u32le(c.id < 2 ? 2 : 1)])))
  );

  const header = record(
    [
      field("op", u8(0x03)),
      field("index_pos", u64le(withIndex ? indexPos : 0)),
      field("conn_count", u32le(CONNS.length)),
      field("chunk_count", u32le(1)),
    ],
    Buffer.alloc(0)
  );
  assert.equal(header.length, headerRecordLength, "bag header record length must be stable");

  return Buffer.concat([
    Buffer.from(ROSBAG_MAGIC, "ascii"),
    header,
    chunk,
    indexData,
    ...CONNS.map((c) => connectionRecord(c.id, c.topic, c.type)),
    chunkInfo,
  ]);
}


test("the bag fixture builder produces a file that starts with the rosbag magic", () => {
  const bag = buildBag();
  assert.equal(bag.subarray(0, ROSBAG_MAGIC.length).toString("ascii"), ROSBAG_MAGIC);
  assert.ok(bag.length > 200);
  assert.notDeepEqual(buildBag({ withIndex: false }), bag);
});
