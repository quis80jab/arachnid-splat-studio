// Which camera axes a metric pose track uses, for the metric SLAM dataset.
//
// The dataset builder converts ARKit camera axes (x right, y up, z back) to COLMAP optical axes
// (x right, y down, z forward). Getting this wrong rotates every camera 180 deg about x while the
// camera centres stay put, and the seed self-projection check still passes (seeds are deprojected
// through the same wrong pose); training then silently produces a smeared splat. So the convention
// is never assumed: the caller states it, or the pose channel declares it, and the two must agree.
import {openRecording} from './weave.mjs';

const CONVENTIONS = new Set(['arkit', 'optical']);
const fail = message => Object.assign(Error(message), {status: 400, statusCode: 400});

/** 'arkit' | 'optical' | null from a channel's `camera_convention` metadata text. */
export function declaredPoseConvention(text) {
  const t = String(text ?? '').trim().toLowerCase();
  if (/^arkit\b/.test(t)) return 'arkit';
  if (/^(optical|opencv|colmap)\b/.test(t)) return 'optical';
  return null;
}

/** Validate the requested convention before any work starts. undefined = let the recording decide. */
export function requestedPoseConvention(value) {
  if (value === undefined || value === null || value === '') return undefined;
  if (!CONVENTIONS.has(value)) throw fail(`pose.convention must be 'arkit' or 'optical' (got ${JSON.stringify(value)})`);
  return value;
}

/** The pose channel's declared convention, or null when it declares none (or isn't an MCAP). */
export async function recordedPoseConvention(capture, topic, open = openRecording) {
  if (capture?.kind !== 'mcap') return null;
  const recording = await open(capture.path);
  try {
    const found = new Set();
    for (const ch of recording.reader.channelsById.values()) {
      if (ch.topic !== topic) continue;
      const declared = declaredPoseConvention(ch.metadata?.get?.('camera_convention'));
      if (declared) found.add(declared);
    }
    if (found.size > 1) throw fail(`Pose topic ${topic} declares conflicting camera conventions`);
    return found.size ? [...found][0] : null;
  } finally { await recording.close(); }
}

/** Final convention: requested and recorded must agree; one of them must exist. */
export function resolvePoseConvention(requested, recorded, topic) {
  if (requested && recorded && requested !== recorded) {
    throw fail(`Pose topic ${topic} records ${recorded.toUpperCase()} camera axes but the request says ${requested}; building with the wrong axes rotates every camera 180 degrees`);
  }
  const convention = requested || recorded;
  if (!convention) throw fail(`Pose topic ${topic} does not declare its camera axes; set pose.convention to 'arkit' (VIO / iPad / colour-camera tracks) or 'optical' (Refined / Optimised COLMAP-convention tracks)`);
  return convention;
}
