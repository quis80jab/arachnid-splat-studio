import assert from "node:assert/strict";
import { test } from "node:test";
import { parseSrtMetadata, srtTime } from "../public/srt-metadata.js";

test("parses SRT timing and DJI GPS/barometer poses", () => {
  const text = [
    "1",
    "00:00:00,000 --> 00:00:01,000",
    "GPS(37.000000,-122.000000,10M) BAROMETER:5M [iso: 100]",
    "",
    "2",
    "00:00:01,000 --> 00:00:02,000",
    "GPS(37.000100,-121.999900,11M) BAROMETER:7M [iso: 200]",
  ].join("\n");
  const cues = parseSrtMetadata(text);
  assert.equal(srtTime("01:02:03,500"), 3723.5);
  assert.equal(cues.length, 2);
  assert.deepEqual(cues[0].pose, { east: 0, north: 0, up: 0 });
  assert.ok(cues[1].pose.east > 8);
  assert.ok(cues[1].pose.north > 11);
  assert.equal(cues[1].pose.up, 2);
  assert.equal(cues[1].fields.iso, "200");
});

test("reads DJI recorded-at timestamps from the cue body", () => {
  const cues = parseSrtMetadata(
    "1\n00:00:00,000 --> 00:00:01,000\n2026.08.14 12:15:39\nGPS(25.7980,-80.1895,0.0M) BAROMETER:23.2M\n"
  );
  assert.equal(cues[0].recordedAt, "2026-08-14T12:15:39");
});

test("parses bracketed subtitle telemetry", () => {
  const cues = parseSrtMetadata(
    "1\n00:00:00.000 --> 00:00:00.500\n[latitude: 48.1] [longitude: 11.5] [rel_alt: 3.5] [shutter: 1/120]\n"
  );
  assert.equal(cues[0].latitude, 48.1);
  assert.equal(cues[0].barometer, 3.5);
  assert.equal(cues[0].fields.shutter, "1/120");
});
