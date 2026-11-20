import fs from 'node:fs'; import path from 'node:path';
const G = process.env.HOME + '/work/studio-wt-wagdepth/glass/';
const {writePoseDepthMcap} = await import(G + 'pose-depth-mcap.mjs');
const W = process.env.HOME + '/work/wag5a3-depth/';
const col = JSON.parse(fs.readFileSync(W + 'dump/color.json'));
const g = JSON.parse(fs.readFileSync(W + 'ground/report.json'));
const tracks = JSON.parse(fs.readFileSync(W + 'pose_tracks.json'));
const he = JSON.parse(fs.readFileSync(W + 'handeye_relx_all_cuvslam17_vio.json'));
const out = process.argv[2];
fs.mkdirSync(path.dirname(out), {recursive: true});
const meta = {
  cuvslam17_vio: {pose_source: 'ros2-odometry+handeye', source_topic: '/slam/cuvslam17_vio/odometry', note: 'best track (1.3% loop gap); converted to the colour camera with the hand-eye extrinsic, sampled at exact colour clocks (slerp, dt applied)'},
  cuvslam17_stereo: {pose_source: 'ros2-odometry+handeye', source_topic: '/slam/cuvslam17_stereo/odometry', note: 'stereo run; overstates vertical motion ~1.7x; own hand-eye'},
  cuvslam15_stereo: {pose_source: 'ros2-odometry+handeye', source_topic: '/slam/cuvslam15_stereo/odometry', note: 'stereo run; overstates vertical motion ~1.7x; own hand-eye'},
  colmap: {pose_source: 'colmap+handeye-scale', note: tracks.colmap.source + '; globally consistent (revisit depth agreement 5.2% vs 17% for vio)'}};
const poses = ['cuvslam17_vio', 'colmap', 'cuvslam17_stereo', 'cuvslam15_stereo'].map(k => ({topic: tracks[k].topic, samples: tracks[k].samples.map(s => ({...s})),
  metadata: {...meta[k], ...(tracks[k].extrinsic ? {extrinsic_ir_to_color: tracks[k].extrinsic} : {}), world: tracks[k].worldOrigin || 'vio colour-track centroid'}}));
const r = await writePoseDepthMcap(out, {
  color: {topic: '/arachnid/color/image', frameId: 'd455_color_optical_frame', frames: col.map(c => ({logTimeNs: c.logTimeNs, file: W + 'color_undist/' + c.name}))},
  camera: g.camera,
  depth: {frames: g.frames.filter(f => f.scale).map(f => ({logTimeNs: f.logTimeNs, z16File: W + 'ground/' + f.z16Path, width: f.width, height: f.height, name: f.name, fit: {scale: f.scale, window: f.window}}))},
  poses,
  provenance: {source: '/Users/ben/Downloads/slam_playback.layout/wag5a3_playback.mcap (read-only)', colorTopic: '/playback/color/compressed', intrinsics: 'COLMAP OPENCV self-calibration (242 frames, 0.58 px), undistorted to pinhole',
    sourceDistortion: g.sourceDistortion, extrinsic: {t_ir_col_m: he.t_ir_col_m, R_ir_col: he.R_ir_col, dt_s: he.dt_s, method: he.method + '; t constrained to the stereo baseline axis (y,z unobservable)'},
    depth: {model: 'DA3-SMALL, window 4', grounding: 'pose_depth_ground.py scale-only per DA3 window, per-frame correction <=3%', heldOut: g.heldOut, validation: g.validation, scaleStats: g.scaleStats},
    depthWindow: 'colour frames 56..1031 (the moving part, ~4-68 s); the rest of the recording is static'}});
console.log(JSON.stringify(r, null, 1), (fs.statSync(out).size / 1e6).toFixed(0) + ' MB');
