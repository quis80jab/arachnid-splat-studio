import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createRequire} from 'node:module';
import {execFileSync} from 'node:child_process';
import {pathToFileURL} from 'node:url';
import {APP, openRecording, weaveTopics} from './weave.mjs';
import {openModelRecording} from './model-node-weave.mjs';
import {ingestVideoToMcap, encodeCompressedImage, jpegDimensions, isVideoName,
  VIDEO_TOPIC, VIDEO_SCHEMA, VIDEO_EPOCH_NS} from './video-ingest.mjs';

const {McapWriter} = createRequire(path.join(APP, 'package.json'))('@mcap/core');
const FFMPEG = process.env.FFMPEG_BIN || '/opt/homebrew/bin/ffmpeg';
const HAVE_FFMPEG = fs.existsSync(FFMPEG) && fs.existsSync(process.env.FFPROBE_BIN || '/opt/homebrew/bin/ffprobe');
const tmp = t => { const d = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'video-ingest-'))); t.after(() => fs.rmSync(d, {recursive: true, force: true})); return d; };

// Generate a tiny synthetic video with ffmpeg testsrc.
function makeVideo(dir, {seconds = 1, rate = 5, size = '160x120', name = 'clip.mp4'} = {}) {
  const out = path.join(dir, name);
  execFileSync(FFMPEG, ['-nostdin', '-v', 'error', '-f', 'lavfi', '-i', `testsrc=duration=${seconds}:size=${size}:rate=${rate}`, '-pix_fmt', 'yuv420p', out]);
  return out;
}

test('unit: encodeCompressedImage matches the ros1 layout the consumer decodes', async () => {
  const ros = await import(pathToFileURL(path.join(APP, 'lib/rosbag.mjs')));
  const jpeg = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 1, 2, 3, 0xff, 0xd9]);
  const ts = VIDEO_EPOCH_NS + 500_000_000n;
  const bytes = encodeCompressedImage({seq: 7, timestampNs: ts, data: jpeg});
  const decoded = ros.decodeRosCompressedImage(bytes);
  assert.equal(decoded.format, 'jpeg');
  assert.deepEqual(Buffer.from(decoded.data), jpeg);
  // seq at offset 0, then sec, nsec.
  assert.equal(bytes.readUInt32LE(0), 7);
  assert.equal(bytes.readUInt32LE(4), Number(ts / 1_000_000_000n));
  assert.equal(bytes.readUInt32LE(8), Number(ts % 1_000_000_000n));
  // No trailing bytes (model-node decodeRos requires an exact end).
  const dataLenOffset = bytes.length - jpeg.length - 4;
  assert.equal(bytes.readUInt32LE(dataLenOffset), jpeg.length);
});

test('unit: jpegDimensions reads SOF; isVideoName matches common containers', () => {
  assert.equal(isVideoName('a.MP4'), true);
  assert.equal(isVideoName('a.mov'), true);
  assert.equal(isVideoName('a.mcap'), false);
  // Minimal baseline JPEG with an SOF0 declaring 16x8.
  const sof = Buffer.from([0xff, 0xd8, 0xff, 0xc0, 0x00, 0x11, 0x08, 0x00, 0x08, 0x00, 0x10, 0x03, 0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xff, 0xd9]);
  assert.deepEqual(jpegDimensions(sof), {width: 16, height: 8});
});

test('FFMPEG ingest: video -> indexed MCAP with /video/image ros1 CompressedImage frames', {skip: !HAVE_FFMPEG}, async t => {
  const dir = tmp(t);
  const video = makeVideo(dir, {seconds: 1, rate: 5, size: '160x120'});
  const result = await ingestVideoToMcap({videoPath: video, outPath: path.join(dir, 'clip.video.mcap'), name: 'clip.mp4', targetFps: 5, maxWidth: 1280});

  assert.equal(result.topic, VIDEO_TOPIC);
  assert.equal(result.verified.ok, true, JSON.stringify(result.verified.issues));
  assert.ok(result.frames >= 4 && result.frames <= 6, `unexpected frame count ${result.frames}`);
  assert.ok(fs.existsSync(result.path));
  assert.ok(result.thumbnail && fs.existsSync(result.thumbnail), 'first-frame thumbnail exists');

  // describeRecording-level: exactly one visual topic with the ros1 schema.
  const recording = await openRecording(result.path);
  try {
    const channels = [...recording.reader.channelsById.values()];
    assert.equal(channels.length, 1);
    assert.equal(channels[0].topic, VIDEO_TOPIC);
    assert.equal(channels[0].messageEncoding, 'ros1');
    assert.equal(recording.reader.schemasById.get(channels[0].schemaId).name, VIDEO_SCHEMA);
    const count = Number(recording.reader.statistics.channelMessageCounts.get(channels[0].id));
    assert.equal(count, result.frames);
  } finally { await recording.close(); }

  // Consumer path: the model-node reader decodes each frame back to a JPEG,
  // and timestamps are the synthetic monotonic clock at the ingested fps.
  const capture = {id: 'vid', name: 'clip.video.mcap', path: result.path, kind: 'mcap'};
  const source = await openModelRecording(capture);
  try {
    assert.equal(source.count(VIDEO_TOPIC), result.frames);
    let i = 0;
    for await (const frame of source.messages(VIDEO_TOPIC, {decode: true})) {
      assert.equal(frame.decoded.encoding, 'jpeg');
      assert.equal(frame.decoded.data[0], 0xff);
      assert.equal(frame.decoded.data[1], 0xd8, 'decoded frame is a JPEG (SOI marker)');
      const expected = VIDEO_EPOCH_NS + BigInt(Math.round((i / result.fps) * 1e9));
      assert.equal(frame.logTime, String(expected));
      i++;
    }
    assert.equal(i, result.frames);
  } finally { await source.close(); }
  t.diagnostic(`Ingested ${result.frames} frames @ ${result.fps} fps, ${result.width}x${result.height}`);
});

test('FFMPEG combine: the ingested video topic weaves together with pose from another recording', {skip: !HAVE_FFMPEG}, async t => {
  const dir = tmp(t);
  const video = makeVideo(dir, {seconds: 1, rate: 4, size: '128x96'});
  const ingest = await ingestVideoToMcap({videoPath: video, outPath: path.join(dir, 'clip.video.mcap'), name: 'clip.mp4', targetFps: 4});

  // A separate pose-bearing MCAP (stands in for a recovered-poses.mcap / bag).
  const poseMcap = path.join(dir, 'poses.mcap'), fd = fs.openSync(poseMcap, 'wx');
  let position = 0n;
  const writer = new McapWriter({writable: {position: () => position, write: async data => { let o = 0; while (o < data.length) { const n = fs.writeSync(fd, data, o, data.length - o, Number(position)); o += n; position += BigInt(n); } }}, useStatistics: true, useChunks: true, useChunkIndex: true, useMessageIndex: true, useSummaryOffsets: true});
  await writer.start({profile: 'arachnid', library: 'test/pose'});
  const schemaId = await writer.registerSchema({name: 'arachnid.geometry.PoseStamped', encoding: 'jsonschema', data: Buffer.from('{}')});
  const channelId = await writer.registerChannel({topic: '/arachnid/pose_refined', schemaId, messageEncoding: 'json', metadata: new Map()});
  for (let i = 0; i < 4; i++) { const ts = VIDEO_EPOCH_NS + BigInt(Math.round((i / 4) * 1e9)); await writer.addMessage({channelId, sequence: i, logTime: ts, publishTime: ts, data: Buffer.from(JSON.stringify({translation: {x: i, y: 0, z: 0}, rotation: {x: 0, y: 0, z: 0, w: 1}}))}); }
  await writer.end(); fs.closeSync(fd);

  const out = path.join(dir, 'combined.mcap');
  const report = await weaveTopics({out, sources: [
    {id: 'vid', name: 'clip.video.mcap', path: ingest.path, topics: [VIDEO_TOPIC], prefix: ''},
    {id: 'pose', name: 'poses.mcap', path: poseMcap, topics: ['/arachnid/pose_refined'], prefix: ''}
  ]});
  assert.equal(report.verified.ok, true, JSON.stringify(report.verified.issues));
  const topics = report.topics.map(t => t.topic).sort();
  assert.deepEqual(topics, ['/arachnid/pose_refined', VIDEO_TOPIC].sort());
  const videoTopic = report.topics.find(x => x.topic === VIDEO_TOPIC);
  assert.equal(videoTopic.count, ingest.frames);
  t.diagnostic(`Combined video (${ingest.frames} frames) + pose (4) into ${report.messages} messages across ${topics.length} topics`);
});
