// Recorded CameraInfo for a model-node colour topic (metric depth profiles need the focal length).
// Calibration is never invented: no sibling camera_info topic -> null.
import {openModelRecording} from './model-node-weave.mjs';

export function cameraInfoCandidates(topic) {
  const stem = topic.replace(/\/(?:image\/compressed|image\/data|image_raw\/compressed|image_raw|image_rect_color|image_rect|image|compressed)$/, '');
  return [...new Set([topic.replace(/\/image$/, '/camera_info'), topic + '/camera_info', stem + '/camera_info', stem + '/info/camera_info'])];
}

export function normalizeCameraInfo(decoded) {
  if (!decoded || typeof decoded !== 'object') return null;
  const K = [decoded.K, decoded.k].find(k => (Array.isArray(k) || ArrayBuffer.isView(k)) && k.length === 9);
  const k = K ? Array.from(K, Number) : null;
  const fx = Number(decoded.fx ?? k?.[0]), fy = Number(decoded.fy ?? k?.[4]), cx = Number(decoded.cx ?? k?.[2]), cy = Number(decoded.cy ?? k?.[5]);
  const width = Number(decoded.width), height = Number(decoded.height);
  if (![fx, fy].every(v => Number.isFinite(v) && v > 0)) return null;
  return {fx, fy, ...(Number.isFinite(cx) ? {cx} : {}), ...(Number.isFinite(cy) ? {cy} : {}),
    ...(width > 0 && height > 0 ? {width, height} : {}), K: k ?? [fx, 0, cx, 0, fy, cy, 0, 0, 1],
    distortion_model: decoded.distortion_model ?? decoded.distortionModel ?? null, frame_id: decoded.frame_id ?? decoded.header?.frame_id ?? null};
}

export async function readTopicCameraInfo(capture, topic, signal, open = openModelRecording) {
  const recording = await open(capture);
  try {
    for (const candidate of cameraInfoCandidates(topic)) {
      if (candidate === topic || !recording.topics.includes(candidate) || !recording.count(candidate)) continue;
      // 'payload' = the family's message decoder (CameraInfo), not the image decoder.
      // An undecodable calibration topic is skipped, never fatal: no calibration -> null.
      try {
        for await (const message of recording.messages(candidate, {signal, decode: 'payload'})) {
          const camera = normalizeCameraInfo(message.decoded);
          if (camera) return {...camera, topic: candidate};
          break;
        }
      } catch (error) { if (signal?.aborted) throw error; }
    }
    return null;
  } finally { await recording.close(); }
}
