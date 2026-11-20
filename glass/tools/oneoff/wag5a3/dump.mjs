// Dump colour/IR JPEGs, odometry, markers (visible/map) and tf from wag5a3 (read-only).
import fs from 'node:fs'; import path from 'node:path';
const G = process.env.HOME + '/work/studio-wt-wagdepth/glass/';
const {openSparseMcap} = await import(G + 'mcap-sparse.mjs');
const {ros2Decoder, ros2View} = await import(G + 'ros2-cdr.js');
const FILE = '/Users/ben/Downloads/slam_playback.layout/wag5a3_playback.mcap';
const OUT = process.env.HOME + '/work/wag5a3-depth/dump';
const want = process.argv.slice(2);
const m = await openSparseMcap(FILE);
const ch = t => [...m.channels.values()].find(c => c.topic === t);
async function each(topic, fn, stride = 1) { const c = ch(topic); const s = m.schemas.get(c.schemaId); const dec = ros2Decoder(s.name, s.data); for await (const msg of m.messages([c.id], {stride})) fn(ros2View(s.name, dec(msg.data)), msg); }
if (want.includes('list')) for (const c of m.channels.values()) console.log(c.topic, m.schemas.get(c.schemaId)?.name, (await m.timeline(c.id)).length);
for (const [topic, dir] of [['/playback/color/compressed', 'color'], ['/playback/ir_left/compressed', 'ir']]) {
  if (!want.includes(dir)) continue;
  fs.mkdirSync(path.join(OUT, dir), {recursive: true}); const idx = []; let i = 0;
  await each(topic, (v, msg) => { const name = String(i).padStart(5, '0') + '.jpg'; fs.writeFileSync(path.join(OUT, dir, name), v.data); idx.push({i, name, logTimeNs: msg.logTime.toString(), stampNs: v.stampNs, frame_id: v.frame_id}); i++; });
  fs.writeFileSync(path.join(OUT, dir + '.json'), JSON.stringify(idx)); console.log(dir, idx.length, idx[0]);
}
if (want.includes('odom')) {
  const o = {};
  for (const r of ['cuvslam15_stereo', 'cuvslam17_stereo', 'cuvslam17_vio']) {
    const arr = []; await each(`/slam/${r}/odometry`, (v, msg) => arr.push({logTimeNs: msg.logTime.toString(), stampNs: v.stampNs, frame: v.frame_id, child: v.child_frame_id, p: [v.translation.x, v.translation.y, v.translation.z], q: [v.rotation.x, v.rotation.y, v.rotation.z, v.rotation.w]}));
    o[r] = arr; console.log(r, arr.length, arr[0]?.frame, arr[0]?.child);
  }
  fs.writeFileSync(path.join(OUT, 'odom.json'), JSON.stringify(o));
}
for (const kind of ['visible', 'map', 'track']) {
  if (!want.includes(kind)) continue;
  const o = {};
  for (const r of ['cuvslam15_stereo', 'cuvslam17_stereo', 'cuvslam17_vio']) {
    const topic = `/slam/${r}/${kind}`; if (!ch(topic)) continue; const arr = [];
    await each(topic, (v, msg) => arr.push({logTimeNs: msg.logTime.toString(), stampNs: v.stampNs, frame: v.frame_id, type: v.markerType, ns: v.ns, action: v.action, pose: v.pose, n: v.points?.length / 3, pts: v.points ? Array.from(v.points, x => +x.toFixed(4)) : []}));
    o[r] = arr; console.log(kind, r, arr.length, arr[0]?.frame, arr[0]?.type, 'avg pts', arr.reduce((s, a) => s + a.n, 0) / arr.length);
  }
  fs.writeFileSync(path.join(OUT, kind + '.json'), JSON.stringify(o));
}
if (want.includes('tf')) { const s = new Map(); await each('/tf', v => { for (const t of v.msg.transforms) s.set(t.header.frame_id + '→' + t.child_frame_id, (s.get(t.header.frame_id + '→' + t.child_frame_id) || 0) + 1); }); console.log([...s]); }
await m.close();
