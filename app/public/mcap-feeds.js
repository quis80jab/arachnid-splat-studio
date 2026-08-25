import { IndexedMcapSource, loadIndexedMcap } from "./mcap/scan-viewer.js";

export function canonicalTopicFamily(topic) {
  const value = String(topic || "");
  if (value.startsWith("/z30/")) return "z30";
  if (value.startsWith("/xt2/thermal")) return "xt2-thermal";
  if (value.startsWith("/xt2/")) return "xt2";
  if (value.startsWith("/d455/")) return "d455";
  if (value.startsWith("/ipad/lidar/")) return "ipad-lidar";
  if (value.startsWith("/arkit/")) return "arkit";
  if (value.startsWith("/thermal/")) return "thermal";
  return null;
}

function feedKind(topic, schemaName) {
  const value = `${topic} ${schemaName}`.toLowerCase();
  const schema = String(schemaName || "").toLowerCase();
  if (value.includes("thermal")) return "thermal";
  if (value.includes("depth")) return "depth";
  if (value.includes("color") || value.includes("rgb") || value.includes("image")) return "color";
  if (schema.includes("camerainfo") || schema.includes("camera_info")) return "camera";
  return "data";
}

export function summarizeIndexedSource(source) {
  const feeds = [];
  for (const [channelId, connection] of source.connections || []) {
    const count = source.chanTimeline?.get(channelId)?.length || 0;
    if (!count) continue;
    const family = canonicalTopicFamily(connection.topic);
    const kind = feedKind(connection.topic, connection.schemaName || connection.msgType);
    if (!family && !["depth", "color", "thermal", "camera"].includes(kind)) continue;
    feeds.push({
      channelId,
      topic: connection.topic,
      schema: connection.schemaName || connection.msgType || "unknown",
      family: family || "camera",
      kind,
      frameCount: count,
    });
  }
  return feeds.sort((a, b) => a.topic.localeCompare(b.topic));
}

export async function openMcapFeed(url, { onProgress } = {}) {
  onProgress?.("READING MCAP INDEX");
  const requestLog = [];
  const source = await IndexedMcapSource.open(url, { requestLog });
  if (!source) throw new Error("MCAP has no readable indexed summary or the source does not support byte ranges");
  const feeds = summarizeIndexedSource(source);
  onProgress?.(`INDEXED ${feeds.length} FEEDS · ${source.chunkCount} CHUNKS`);

  let viewer = null;
  try {
    viewer = await loadIndexedMcap(url, {
      source,
      requestLog,
      onProgress: (progress) => {
        const pct = Number.isFinite(progress?.pct) ? ` ${Math.round(progress.pct * 100)}%` : "";
        onProgress?.(`${String(progress?.stage || "DECODING").toUpperCase()}${pct}`);
      },
    });
  } catch (error) {
    onProgress?.(`TOPICS READY · FRAME DECODER: ${error.message}`);
  }

  return {
    source: viewer?._src || source,
    viewer,
    feeds,
    requestLog,
    fileSize: source.fileSize,
    chunkCount: source.chunkCount,
    frameCount: viewer?.frameCount || Math.max(0, ...feeds.map((feed) => feed.frameCount)),
  };
}

export async function decodeFeedFrame(session, index) {
  const viewer = session?.viewer;
  if (!viewer || viewer.frameCount < 1) return { index: 0, color: null, depth: null };
  const clamped = Math.max(0, Math.min(viewer.frameCount - 1, Number(index) || 0));
  await viewer.ensureFrame?.(clamped, { prefetch: false });
  return {
    index: clamped,
    color: viewer.colorImageFor?.(clamped) || null,
    depth: viewer._frames?.[clamped] || null,
    timestampMs: viewer.timestamp?.(clamped) || null,
  };
}

export function paintRgb(canvas, image) {
  if (!canvas || !image?.rgb || !image.width || !image.height) return false;
  canvas.width = image.width;
  canvas.height = image.height;
  const rgba = new Uint8ClampedArray(image.width * image.height * 4);
  for (let src = 0, dst = 0; src < image.rgb.length; src += 3, dst += 4) {
    rgba[dst] = image.rgb[src];
    rgba[dst + 1] = image.rgb[src + 1];
    rgba[dst + 2] = image.rgb[src + 2];
    rgba[dst + 3] = 255;
  }
  canvas.getContext("2d").putImageData(new ImageData(rgba, image.width, image.height), 0, 0);
  return true;
}

export function paintDepth(canvas, frame) {
  if (!canvas || !frame?.data || !frame.width || !frame.height) return false;
  canvas.width = frame.width;
  canvas.height = frame.height;
  const rgba = new Uint8ClampedArray(frame.width * frame.height * 4);
  const samples = [];
  for (let offset = 0; offset + 1 < frame.data.length; offset += Math.max(2, Math.floor(frame.data.length / 4000) & ~1)) {
    const value = frame.data[offset] | (frame.data[offset + 1] << 8);
    if (value > 0 && value < 65535) samples.push(value);
  }
  samples.sort((a, b) => a - b);
  const near = samples[Math.floor(samples.length * 0.05)] || 1;
  const far = Math.max(near + 1, samples[Math.floor(samples.length * 0.95)] || 65535);
  for (let px = 0, dst = 0; px * 2 + 1 < frame.data.length; px += 1, dst += 4) {
    const value = frame.data[px * 2] | (frame.data[px * 2 + 1] << 8);
    const level = value ? Math.round(255 * (1 - Math.max(0, Math.min(1, (value - near) / (far - near))))) : 0;
    rgba[dst] = level;
    rgba[dst + 1] = level;
    rgba[dst + 2] = level;
    rgba[dst + 3] = 255;
  }
  canvas.getContext("2d").putImageData(new ImageData(rgba, frame.width, frame.height), 0, 0);
  return true;
}
