/** Video ingest — turn an uploaded video into a first-class MCAP recording.
 *
 * ROOT CAUSE this fixes: an uploaded video is tagged `kind:'video'`, but every
 * downstream path (open-as-node, topic list, model-node NN, recover-pose,
 * depth, weave) is gated to `mcap`/`bag`. A video therefore can never become a
 * node, run an NN, or weave.
 *
 * DESIGN: don't special-case video through each pipeline — convert it ONCE.
 * ffprobe the video, extract JPEG frames with ffmpeg, and write a single
 * indexed MCAP with one real image topic `/video/image` of ros1
 * `sensor_msgs/CompressedImage` (one JPEG message per frame, synthetic but
 * monotonic timestamps). Register that MCAP in the catalog as `kind:'mcap'` and
 * it flows through ALL existing paths unchanged.
 *
 * The MCAP writer and verifyMcap come from the sibling `app/` package, exactly
 * as recover-pose.mjs uses them. The ros1 CompressedImage byte layout matches
 * what the consumer decodes (model-node-weave.mjs decodeRos / app rosbag
 * decodeRosCompressedImage): u32 seq | u32 sec | u32 nsec | string frame_id |
 * string format | u32 len | jpeg bytes.
 */
import fs from 'node:fs';
import path from 'node:path';
import {spawn} from 'node:child_process';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {APP} from './weave.mjs';

const {McapWriter} = createRequire(path.join(APP, 'package.json'))('@mcap/core');
const {verifyMcap} = await import(pathToFileURL(path.join(APP, 'lib/assembler.mjs')));

export const VIDEO_TOPIC = '/video/image';
export const VIDEO_FRAME_ID = 'video';
export const VIDEO_SCHEMA = 'sensor_msgs/CompressedImage';
// Well-known ros1 md5 + message definition for sensor_msgs/CompressedImage.
export const VIDEO_SCHEMA_MD5 = '8f7a12909da2c9d3332d540a0977563f';
export const VIDEO_SCHEMA_DEF =
  'std_msgs/Header header\n' +
  'string format\n' +
  'uint8[] data\n' +
  '================================================================================\n' +
  'MSG: std_msgs/Header\n' +
  'uint32 seq\n' +
  'time stamp\n' +
  'string frame_id\n';
// Synthetic capture epoch for video frames (no real capture clock exists).
// 1_600_000_000 s (2020-09-13 UTC) keeps `sec` inside uint32 and nonzero.
export const VIDEO_EPOCH_NS = 1_600_000_000_000_000_000n;
export const DEFAULT_FPS_CAP = 10;
export const MAX_FRAMES = 6000;               // bound: ~10 min at 10 fps
const VIDEO_EXT = /\.(mp4|mov|m4v|webm|mkv|avi|mpg|mpeg)$/i;

export const isVideoName = name => VIDEO_EXT.test(String(name || ''));

const rosString = s => {
  const b = Buffer.from(String(s), 'utf8'), out = Buffer.alloc(4 + b.length);
  out.writeUInt32LE(b.length, 0); b.copy(out, 4); return out;
};

/** Encode one ros1 `sensor_msgs/CompressedImage` message. */
export function encodeCompressedImage({seq, timestampNs, frameId = VIDEO_FRAME_ID, format = 'jpeg', data}) {
  const sec = Number(timestampNs / 1_000_000_000n), nsec = Number(timestampNs % 1_000_000_000n);
  if (!Number.isInteger(sec) || sec < 0 || sec > 0xffffffff || nsec < 0 || nsec >= 1e9) throw Error('Video frame timestamp is not a valid ros1 time');
  const head = Buffer.alloc(12);
  head.writeUInt32LE(seq >>> 0, 0); head.writeUInt32LE(sec, 4); head.writeUInt32LE(nsec, 8);
  const len = Buffer.alloc(4); len.writeUInt32LE(data.length >>> 0, 0);
  return Buffer.concat([head, rosString(frameId), rosString(format), len, data]);
}

/** Read pixel dimensions from a JPEG's first SOF marker (informational only). */
export function jpegDimensions(bytes) {
  if (bytes.length < 4 || bytes[0] !== 0xff || bytes[1] !== 0xd8) return null;
  let i = 2;
  while (i + 9 < bytes.length) {
    if (bytes[i] !== 0xff) { i++; continue; }
    const marker = bytes[i + 1];
    if (marker >= 0xc0 && marker <= 0xcf && ![0xc4, 0xc8, 0xcc].includes(marker)) {
      return {height: bytes.readUInt16BE(i + 5), width: bytes.readUInt16BE(i + 7)};
    }
    if (marker === 0xd8 || marker === 0xd9 || (marker >= 0xd0 && marker <= 0xd7)) { i += 2; continue; }
    const length = bytes.readUInt16BE(i + 2); i += 2 + length;
  }
  return null;
}

function run(bin, args, {signal, timeoutMs = 600000, capture = false} = {}) {
  return new Promise((resolve, reject) => {
    let child, done = false, out = '', err = '';
    const finish = (error, code) => { if (done) return; done = true; clearTimeout(timer); signal?.removeEventListener?.('abort', onAbort); error ? reject(error) : resolve({code, stdout: out, stderr: err}); };
    const onAbort = () => { try { child?.kill('SIGKILL'); } catch {} finish(Object.assign(Error('Video ingest aborted'), {name: 'AbortError'})); };
    const timer = setTimeout(() => { try { child?.kill('SIGKILL'); } catch {} finish(Error(`${path.basename(bin)} timed out`)); }, timeoutMs);
    timer.unref?.();
    try {
      child = spawn(bin, args, {stdio: ['ignore', capture ? 'pipe' : 'ignore', 'pipe']});
      if (capture) child.stdout.on('data', d => { out += d; if (out.length > 8 * 1024 * 1024) { try { child.kill('SIGKILL'); } catch {} finish(Error('ffprobe output too large')); } });
      child.stderr.on('data', d => { err = (err + d).slice(-8192); });
      child.once('error', e => finish(Object.assign(Error(`${path.basename(bin)} failed to start: ${e.code || e.message}`), {cause: e})));
      child.once('close', code => finish(null, code));
      if (signal) { if (signal.aborted) onAbort(); else signal.addEventListener('abort', onAbort, {once: true}); }
    } catch (e) { finish(e); }
  });
}

function parseFrameRate(text) {
  if (typeof text !== 'string') return null;
  const m = /^(\d+)\/(\d+)$/.exec(text.trim());
  if (m) { const n = Number(m[1]), d = Number(m[2]); return d > 0 && n > 0 ? n / d : null; }
  const v = Number(text); return Number.isFinite(v) && v > 0 ? v : null;
}

async function probe(videoPath, ffprobeBin, signal) {
  const {code, stdout} = await run(ffprobeBin, ['-v', 'error', '-select_streams', 'v:0',
    '-show_entries', 'stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration', '-of', 'json', videoPath],
    {signal, capture: true, timeoutMs: 60000});
  if (code !== 0) throw Error('ffprobe could not read the video stream');
  let parsed; try { parsed = JSON.parse(stdout); } catch { throw Error('ffprobe returned invalid JSON'); }
  const s = parsed.streams?.[0];
  if (!s) throw Error('The file has no decodable video stream');
  const fps = parseFrameRate(s.avg_frame_rate) || parseFrameRate(s.r_frame_rate);
  return {width: Number(s.width) || null, height: Number(s.height) || null, nativeFps: fps,
    duration: Number(s.duration) || null, nbFrames: Number(s.nb_frames) || null};
}

/**
 * Ingest a video into an indexed MCAP with one ros1 CompressedImage topic.
 * @returns {{path, topic, frames, fps, width, height, verified, thumbnail, source}}
 */
export async function ingestVideoToMcap({videoPath, outPath, name,
  targetFps = DEFAULT_FPS_CAP, maxWidth = 1280, maxFrames = 0,
  ffmpegBin = process.env.FFMPEG_BIN || '/opt/homebrew/bin/ffmpeg',
  ffprobeBin = process.env.FFPROBE_BIN || '/opt/homebrew/bin/ffprobe',
  onProgress = () => {}, signal} = {}) {
  if (!videoPath || !fs.existsSync(videoPath)) throw Error('Video file is missing');
  const base = outPath || videoPath.replace(VIDEO_EXT, '') + '.video.mcap';
  const dir = path.dirname(base);
  const framesDir = fs.mkdtempSync(path.join(dir, '.video-frames-'));
  const thumbnail = base.replace(/\.mcap$/, '') + '.thumb.jpg';
  try {
    onProgress({phase: 'probing', stage: 'Probing video'});
    const info = await probe(videoPath, ffprobeBin, signal);
    signal?.throwIfAborted();
    const cap = Number.isFinite(targetFps) && targetFps > 0 ? targetFps : DEFAULT_FPS_CAP;
    const fps = Math.max(1, Math.min(info.nativeFps || cap, cap));

    onProgress({phase: 'extracting frames', stage: 'Extracting frames'});
    const vf = [`fps=${fps}`];
    if (Number.isFinite(maxWidth) && maxWidth > 0) vf.push(`scale='min(${Math.round(maxWidth)},iw)':-2`);
    const cappedFrames = maxFrames > 0 ? Math.min(maxFrames, MAX_FRAMES) : MAX_FRAMES;
    const ffArgs = ['-nostdin', '-v', 'error', '-i', videoPath, '-vf', vf.join(','),
      '-frames:v', String(cappedFrames), '-q:v', '3', '-f', 'image2', path.join(framesDir, '%06d.jpg')];
    const {code, stderr} = await run(ffmpegBin, ffArgs, {signal, timeoutMs: 600000});
    if (code !== 0) throw Error('ffmpeg could not extract frames from the video' + (stderr ? ': ' + stderr.trim().split('\n').pop() : ''));
    signal?.throwIfAborted();

    const files = fs.readdirSync(framesDir).filter(n => /^\d{6}\.jpg$/.test(n)).sort();
    if (!files.length) throw Error('No frames were extracted from the video');
    fs.copyFileSync(path.join(framesDir, files[0]), thumbnail);
    const firstBytes = fs.readFileSync(path.join(framesDir, files[0]));
    const dims = jpegDimensions(firstBytes) || {width: info.width, height: info.height};

    onProgress({phase: 'writing mcap', stage: 'Writing MCAP'});
    const temporary = base + '.part', fd = fs.openSync(temporary, 'wx');
    let position = 0n, frames = 0;
    try {
      const writer = new McapWriter({writable: {position: () => position, write: async data => {
        let offset = 0; while (offset < data.length) { const n = fs.writeSync(fd, data, offset, data.length - offset, Number(position)); offset += n; position += BigInt(n); }
      }}, useStatistics: true, useChunks: true, useChunkIndex: true, useMessageIndex: true, useSummaryOffsets: true, chunkSize: 4 * 1024 * 1024});
      await writer.start({profile: 'ros1', library: 'splat-studio/video-ingest'});
      const schemaId = await writer.registerSchema({name: VIDEO_SCHEMA, encoding: 'ros1msg', data: Buffer.from(VIDEO_SCHEMA_DEF)});
      const channelId = await writer.registerChannel({topic: VIDEO_TOPIC, schemaId, messageEncoding: 'ros1',
        metadata: new Map([['md5sum', VIDEO_SCHEMA_MD5], ['source_video', path.basename(name || videoPath)], ['fps', String(fps)], ['synthetic_clock', 'video-ingest: t0=' + VIDEO_EPOCH_NS.toString() + 'ns, dt=1/fps; no real capture clock']])});
      for (let i = 0; i < files.length; i++) {
        signal?.throwIfAborted();
        const data = i === 0 ? firstBytes : fs.readFileSync(path.join(framesDir, files[i]));
        const timestampNs = VIDEO_EPOCH_NS + BigInt(Math.round((i / fps) * 1e9));
        const payload = encodeCompressedImage({seq: i, timestampNs, data});
        await writer.addMessage({channelId, sequence: i, logTime: timestampNs, publishTime: timestampNs, data: payload});
        frames++;
        if (frames % 25 === 0) onProgress({phase: 'writing mcap', stage: `Writing MCAP ${frames}/${files.length}`});
      }
      await writer.addMetadata({name: 'arachnid.video_ingest', metadata: new Map([
        ['source_video', String(name || path.basename(videoPath))], ['topic', VIDEO_TOPIC], ['frames', String(frames)],
        ['fps', String(fps)], ['native_fps', String(info.nativeFps || '')], ['epoch_ns', VIDEO_EPOCH_NS.toString()],
        ['clock', 'synthetic monotonic; frames carry no real capture time; pose comes from a combined source']])});
      await writer.end();
    } finally { fs.closeSync(fd); }

    onProgress({phase: 'verifying', stage: 'Verifying MCAP'});
    const verified = await verifyMcap(temporary, {expect: [{topic: VIDEO_TOPIC, count: frames}]});
    if (!verified.ok) throw Error('Ingested video MCAP failed verification: ' + verified.issues.join('; '));
    signal?.throwIfAborted();
    fs.renameSync(temporary, base);
    if (fs.existsSync(base + '.part')) fs.unlinkSync(base + '.part');
    return {path: base, topic: VIDEO_TOPIC, frames, fps, width: dims.width, height: dims.height,
      verified, thumbnail: fs.existsSync(thumbnail) ? thumbnail : null, source: videoPath};
  } finally {
    fs.rmSync(framesDir, {recursive: true, force: true});
    if (fs.existsSync(base + '.part')) { try { fs.unlinkSync(base + '.part'); } catch {} }
  }
}
