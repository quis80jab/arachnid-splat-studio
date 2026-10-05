import test from 'node:test';
import assert from 'node:assert/strict';
import {BagSource, thermalClockShifts} from './bag-source.js';
import {nearestTimelineIndex, timelineBounds, playbackStep} from './review-data.js';

// Numbers from the real take rig-orin-01/orin-2026-09-24T18-24-59Z (scan.bag,
// 5.79 GB) with its thermal.bin attached, as served by /api/bag/index.
const COLOR = 97, DEPTH = 94, THERMAL = 1_000_000;
const OFFSET = 1790274302124587208n; // alignment.headerStamps.recordToEpochOffsetNs
const spread = (first, last, n) => Array.from({length: n}, (_, i) => first + (last - first) * BigInt(i) / BigInt(n - 1));
const colorNs = spread(502317920n, 108233359552n, 1617);
const depthNs = spread(3904n, 108181919008n, 1615);
const thermalNs = spread(1790274301131117188n, 1790274410134541504n, 435);
const entries = times => times.map((t, i) => ({t: String(t), chunk: 0, off: i, ordinal: i}));

function realIndex({thermal = true, mode = 'epoch-via-header-stamps', offset = String(OFFSET)} = {}) {
  const index = {
    chunkCount: 3233,
    schemas: [{id: 1, name: 'sensor_msgs/Image'}],
    channels: [{id: DEPTH, topic: '/device_0/sensor_0/Depth_0/image/data', schemaId: 1}, {id: COLOR, topic: '/device_0/sensor_1/Color_0/image/data', schemaId: 1}],
    timelines: [[DEPTH, entries(depthNs)], [COLOR, entries(colorNs)]],
  };
  if (!thermal) return index;
  index.schemas.push({id: 2, name: 'arachnid.sensor.ThermalImage'});
  index.channels.push({id: THERMAL, topic: '/thermal/image', schemaId: 2, messageEncoding: 'ath1', thermal: true});
  index.timelines.push([THERMAL, entries(thermalNs)]);
  index.thermal = {state: 'attached', topic: '/thermal/image', channelId: THERMAL, frames: 435,
    alignment: {mode, bagStartNs: '1', bagEndNs: '108233359552', thermalStartNs: String(thermalNs[0]), thermalEndNs: String(thermalNs.at(-1)),
      ...(mode === 'epoch-via-header-stamps' ? {headerStamps: {topic: '/device_0/sensor_0/Depth_0/image/data', firstNs: '1790274302124591112', firstRecordNs: '3904', recordToEpochOffsetNs: offset}} : {})}};
  return index;
}
const nsToMs = ns => Number(ns / 1_000_000n) + Number(ns % 1_000_000n) / 1e6;
function open(index) {
  const requests = [];
  const fetchImpl = async url => {
    const u = new URL(url, 'http://local.test'); requests.push(u);
    if (u.pathname === '/api/bag/index') return Response.json(index);
    const channel = Number(u.searchParams.get('channel')), i = Number(u.searchParams.get('index'));
    const t = BigInt(new Map(index.timelines).get(channel)[i].t);
    return Response.json({timeMs: nsToMs(t), timeNs: String(t), decoded: {type: 'x', width: 1, height: 1}});
  };
  return BagSource.open({id: 'take'}, {fetchImpl}).then(source => ({source, requests}));
}

test('thermalClockShifts maps only a header-stamp-proven sidecar onto the bag record clock', () => {
  assert.deepEqual([...thermalClockShifts(realIndex())], [[THERMAL, OFFSET]]);
  for (const mode of ['epoch', 'disjoint-clocks']) assert.equal(thermalClockShifts(realIndex({mode})).size, 0, mode);
  assert.equal(thermalClockShifts(realIndex({thermal: false})).size, 0);
  assert.equal(thermalClockShifts(realIndex({offset: 'NaN'})).size, 0);
  assert.equal(thermalClockShifts({...realIndex(), thermal: {...realIndex().thermal, state: 'absent'}}).size, 0);
  assert.equal(thermalClockShifts(null).size, 0);
});

test('relative bag time + recordToEpochOffsetNs puts colour, depth and thermal on one playhead', async () => {
  const {source, requests} = await open(realIndex());
  const color = source.chanTimeline.get(COLOR), depth = source.chanTimeline.get(DEPTH), thermal = source.chanTimeline.get(THERMAL);
  // Colour/depth are untouched; thermal is moved by exactly the proven offset and keeps its recorded stamp.
  assert.equal(color[0].t, 502317920n); assert.equal(color[0].recordT, undefined);
  assert.equal(depth.at(-1).t, 108181919008n);
  assert.equal(thermal[0].t, 1790274301131117188n - OFFSET); assert.equal(thermal[0].t, -993470020n);
  assert.equal(thermal[0].recordT, 1790274301131117188n);
  assert.equal(thermal.at(-1).t + OFFSET, thermalNs.at(-1));
  // The global clock covers the take (~109 s), not 1970 → 2026.
  const clock = timelineBounds([...source.chanTimeline.values()]);
  assert.ok(clock.duration > 108 && clock.duration < 110, `duration ${clock.duration}`);
  // Every thermal frame inside the colour span pairs with a colour frame within one colour frame period in EPOCH time.
  const period = Number(colorNs.at(-1) - colorNs[0]) / (colorNs.length - 1) / 1e9;
  let paired = 0;
  for (const entry of thermal) {
    const sec = Number(entry.t) / 1e9;
    if (sec < Number(colorNs[0]) / 1e9 || sec > Number(colorNs.at(-1)) / 1e9) continue;
    const match = nearestTimelineIndex(color, sec);
    const gapSec = Number((color[match.index].t + OFFSET) - entry.recordT) / 1e9;
    assert.ok(Math.abs(gapSec) <= period, `thermal ${entry.ordinal} vs colour ${match.index}: ${gapSec}s`);
    paired++;
  }
  assert.ok(paired > 420, `paired ${paired}`);
  // Scrubbing to 54 s lands both topics mid-take (the bug resolved colour lookups to an end frame).
  const mid = nearestTimelineIndex(color, 54), midThermal = nearestTimelineIndex(thermal, 54);
  assert.ok(mid.index > 780 && mid.index < 830, `colour ${mid.index}`);
  assert.ok(midThermal.index > 200 && midThermal.index < 230, `thermal ${midThermal.index}`);
  // Messages follow their timeline: thermal is re-expressed on the bag clock, colour is passed through.
  const tm = await source.indexedMessage(THERMAL, 0);
  assert.equal(tm.timeNs, '-993470020'); assert.equal(tm.recordTimeNs, String(thermalNs[0]));
  assert.ok(Math.abs(tm.timeMs - -993.47002) < 1e-6);
  const cm = await source.indexedMessage(COLOR, 800);
  assert.equal(cm.timeNs, String(colorNs[800])); assert.equal(cm.recordTimeNs, undefined);
  assert.equal(requests.length, 3);
});

test('bags without thermal, or with an unproven clock relation, keep every recorded time', async () => {
  for (const index of [realIndex({thermal: false}), realIndex({mode: 'epoch'}), realIndex({mode: 'disjoint-clocks'})]) {
    const {source} = await open(index);
    for (const [channel, timeline] of index.timelines) {
      assert.deepEqual(source.chanTimeline.get(channel).map(e => e.t), timeline.map(e => BigInt(e.t)));
      assert.ok(source.chanTimeline.get(channel).every(e => e.recordT === undefined));
    }
    if (index.thermal) assert.equal((await source.indexedMessage(THERMAL, 3)).timeNs, String(thermalNs[3]));
  }
});

test('playbackStep advances on the recording clock, skipping frames when decode is slow', () => {
  const color = entries(colorNs).map(e => ({...e, t: BigInt(e.t)}));
  // A raw 1280×720 bgr8 frame costs ~0.5 s to fetch+decode+paint; the old
  // index stepping (+0.5 s timer) showed ~1 frame/s = 1/15 real time, so the
  // RGB feed looked stuck on its first frame while sparse thermal moved.
  let index = 0, wall = 0, shown = 0;
  const anchor = Number(color[0].t) / 1e9;
  while (wall < 10) {
    const step = playbackStep(color, index, anchor, wall);
    if (step.index !== index) { index = step.index; shown++; wall += 0.5; }
    else wall += Math.max(0.016, step.waitMs / 1000);
    if (step.done) break;
  }
  const playedSec = Number(color[index].t - color[0].t) / 1e9;
  assert.ok(playedSec > 9.4 && playedSec <= 10, `played ${playedSec}s of recording in 10 s`);
  assert.ok(shown >= 18 && shown <= 21, `shown ${shown}`);
  // Never behind the current frame, waits for the next one, and ends on the last.
  assert.equal(playbackStep(color, 500, anchor, 0).index, 500);
  const early = playbackStep(color, 0, anchor, 0);
  assert.equal(early.index, 0); assert.ok(early.waitMs > 60 && early.waitMs < 70, `wait ${early.waitMs}`);
  const end = playbackStep(color, 1600, anchor, 1e6);
  assert.deepEqual([end.index, end.done, end.playheadSec], [1616, true, Number(colorNs.at(-1)) / 1e9]);
  // Negative (pre-roll) thermal times on the bag clock are fine.
  const thermal = entries(thermalNs).map(e => ({...e, t: BigInt(e.t) - OFFSET}));
  assert.equal(playbackStep(thermal, 0, Number(thermal[0].t) / 1e9, 1).index, 3); // 0.251 s period
  assert.equal(playbackStep([], 0, 0, 1), null);
});
