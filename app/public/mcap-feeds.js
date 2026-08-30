import {
  IndexedMcapSource,
  colorImageToRGB,
  decodeImage,
  decodeJpegToRGB,
  decodeMcapColorImage,
  decodeMcapDepthImage,
} from "./mcap/scan-viewer.js";

export const MAX_FEED_THUMBS = 8;
export const MAX_JPEG_THUMB_BYTES = 400_000;

export function canonicalTopicFamily(topic) {
  const value = String(topic || "");
  if (value.startsWith("/z30/")) return "z30";
  if (value.startsWith("/xt2/thermal")) return "xt2-thermal";
  if (value.startsWith("/xt2/")) return "xt2";
  if (value.startsWith("/d455/")) return "d455";
  if (value.startsWith("/ipad/lidar/")) return "ipad-lidar";
  if (value.startsWith("/arkit/")) return "arkit";
  if (value.startsWith("/thermal/")) return "thermal";
  if (value.startsWith("/device_") || /\/(Color|Depth|Infrared)_/.test(value)) return "realsense";
  return null;
}

function captureNameFromUrl(url) {
  try {
    const parsed = new URL(url, "http://splat.local");
    return parsed.searchParams.get("id") || parsed.pathname;
  } catch {
    return String(url || "");
  }
}

export function isBagUrl(url) {
  return /\.bag$/i.test(captureNameFromUrl(url));
}

export function isThermalBinUrl(url) {
  const name = captureNameFromUrl(url).replace(/\\/g, "/").split("/").pop();
  return /^thermal\.bin$/i.test(name) || /\.thermal\.bin$/i.test(name);
}

// Schema name first, topic second — same ladder as mesh-worker `_classify_mcap_channel`.
export function feedKind(topic, schemaName) {
  const schema = String(schemaName || "");
  const t = String(topic || "").toLowerCase();
  if (t.includes("thermal") || /Thermal(Image|Colorized|Radiometric|Mask)/i.test(schema)) return "thermal";
  if (/DepthImage/i.test(schema)) return "depth";
  if (/ColorImage|IrPair/i.test(schema)) return "color";
  if (/sensor_msgs\/(msg\/)?Image/.test(schema)) {
    if (t.includes("depth")) return "depth";
    return "color";
  }
  if (/CameraInfo/i.test(schema) || t.includes("camera_info")) return "camera";
  if (/PoseStamped|geometry_msgs\/.*Transform/i.test(schema) || t.includes("pose")) return "pose";
  if (/Imu/i.test(schema)) return "imu";
  if (t.includes("depth")) return "depth";
  if (t.includes("color") || t.includes("rgb") || t.includes("infrared")) return "color";
  return "data";
}

function pushFeed(feeds, feed) {
  if (!feed.topic) return;
  const family = canonicalTopicFamily(feed.topic);
  const kind = feedKind(feed.topic, feed.schema);
  if (!family && !["depth", "color", "thermal", "camera"].includes(kind)) return;
  feeds.push({ ...feed, family: family || "camera", kind });
}

export function summarizeIndexedSource(source) {
  const feeds = [];
  for (const [channelId, connection] of source.connections || []) {
    const count = source.chanTimeline?.get(channelId)?.length || 0;
    if (!count) continue;
    pushFeed(feeds, {
      channelId,
      topic: connection.topic,
      schema: connection.schemaName || connection.msgType || "unknown",
      frameCount: count,
      encoding: connection.messageEncoding || "",
    });
  }
  return feeds.sort((a, b) => a.topic.localeCompare(b.topic));
}

// ---------------------------------------------------------------------------
// rosbag1
//
// A `.bag` is decoded in the main process (`lib/rosbag.mjs`) and reaches the
// UI as a topic index plus one first frame per camera topic. The bytes never
// come into the renderer: a 712 MB librealsense capture costs a few kilobytes
// of index reads and one inflated chunk.
// ---------------------------------------------------------------------------

function base64ToBytes(value) {
  const binary = atob(value);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) out[i] = binary.charCodeAt(i);
  return out;
}

/** Bag topic rows in the same shape `renderFeedCards` reads for MCAP. */
export function bagFeeds(index) {
  return (index?.topics || [])
    .filter((entry) => ["color", "depth", "thermal", "camera"].includes(entry.kind) || entry.count > 0)
    .map((entry) => ({
      channelId: entry.topic,
      topic: entry.topic,
      schema: entry.type,
      frameCount: entry.count,
      encoding: "ros1",
      hz: entry.hz,
      family: canonicalTopicFamily(entry.topic) || "realsense",
      kind: entry.kind,
    }))
    .sort((a, b) => {
      const rank = (feed) => (["color", "thermal", "depth"].includes(feed.kind) ? 0 : feed.kind === "camera" ? 1 : 2);
      return rank(a) - rank(b) || b.frameCount - a.frameCount || a.topic.localeCompare(b.topic);
    });
}

/** Open a bag through the backend: index + first frames, no file transfer. */
export async function openBagFeed(provider, id, { onProgress, maxWidth = 320, fetchImpl = fetch } = {}) {
  onProgress?.("READING BAG INDEX");
  const query = `provider=${encodeURIComponent(provider)}&id=${encodeURIComponent(id)}&maxWidth=${maxWidth}`;
  const response = await fetchImpl(`/api/bag/frames?${query}`);
  const body = await response.json();
  if (!response.ok || body.error) throw new Error(body.error || `bag index failed: HTTP ${response.status}`);
  const feeds = bagFeeds(body.index);
  const frames = new Map((body.frames || []).map((frame) => [frame.topic, frame]));
  onProgress?.(
    `BAG · ${body.index.topics.length} TOPICS · ${body.index.chunkCount} CHUNKS · ` +
      `${body.chunksRead} READ · ${body.index.durationSec ?? "?"}s`
  );
  return {
    source: null,
    viewer: null,
    format: "rosbag1",
    feeds,
    frames,
    index: body.index,
    errors: body.errors || [],
    requestLog: [],
    fileSize: body.index.fileSize || 0,
    chunkCount: body.index.chunkCount || 0,
    frameCount: Math.max(0, ...feeds.map((feed) => feed.frameCount), 0),
  };
}

/** Paint one wire frame (`rgb`, `depth`, or `jpeg`) onto a canvas. */
export async function paintWireFrame(canvas, frame) {
  if (!canvas || !frame || frame.error) return false;
  if (frame.kind === "jpeg" && frame.jpeg) {
    const bitmap = await createImageBitmap(new Blob([base64ToBytes(frame.jpeg)], { type: "image/jpeg" }));
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    canvas.getContext("2d").drawImage(bitmap, 0, 0);
    bitmap.close?.();
    return true;
  }
  if (frame.kind === "rgb" && frame.rgb) {
    return paintRgb(canvas, { width: frame.width, height: frame.height, rgb: base64ToBytes(frame.rgb) });
  }
  if (frame.kind === "depth" && frame.data) {
    return paintDepth(canvas, { width: frame.width, height: frame.height, data: base64ToBytes(frame.data) });
  }
  return false;
}

function deferredSession(format, requestLog, reason) {
  return {
    source: null,
    viewer: null,
    feeds: [],
    requestLog: requestLog || [],
    format,
    fileSize: 0,
    chunkCount: 0,
    frameCount: 0,
    deferred: reason,
  };
}

export async function openMcapFeed(url, { onProgress, signal } = {}) {
  const requestLog = [];
  if (isBagUrl(url) || isThermalBinUrl(url)) {
    onProgress?.("BAG/THERMAL · IMPORT TO PROJECT · DECODED OUT OF PROCESS");
    return deferredSession(isBagUrl(url) ? "rosbag1" : "ath1", requestLog, isBagUrl(url) ? "bag" : "thermal");
  }

  onProgress?.("READING INDEX");
  let indexed = null;
  try {
    indexed = await IndexedMcapSource.open(url, { requestLog });
  } catch (error) {
    onProgress?.(`INDEX FAILED · ${error.message}`);
    return deferredSession("mcap", requestLog, "index-failed");
  }
  if (signal?.aborted) return deferredSession("mcap", requestLog, "aborted");
  if (!indexed) {
    onProgress?.("NO RANGE INDEX · WILL NOT DOWNLOAD THE FILE INTO THE UI");
    return deferredSession("mcap", requestLog, "no-index");
  }

  const feeds = summarizeIndexedSource(indexed);
  const frameCount = Math.max(0, ...feeds.map((feed) => feed.frameCount), 0);
  onProgress?.(`INDEXED ${feeds.length} FEEDS · ${indexed.chunkCount} CHUNKS · ${frameCount} FRAMES`);
  return {
    source: indexed,
    viewer: null,
    feeds,
    requestLog,
    format: "mcap",
    fileSize: indexed.fileSize,
    chunkCount: indexed.chunkCount,
    frameCount,
  };
}

async function messageAt(source, channelId, index) {
  const timeline = source.chanTimeline?.get(channelId) || [];
  if (!timeline.length) return null;
  const clamped = Math.max(0, Math.min(timeline.length - 1, Number(index) || 0));
  const entry = timeline[clamped];
  const messages = await source.chunkMessages(entry.chunk);
  return messages.find((item) => item.conn === channelId) || null;
}

export async function decodeFeedFrame(session, index) {
  const source = session?.source;
  const feeds = session?.feeds || [];
  if (!source?.chunkMessages) {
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

  const depthFeed = feeds.find((feed) => feed.kind === "depth");
  const colorFeed = feeds.find((feed) =>
    (feed.kind === "color" || feed.kind === "thermal") && ["d455", "realsense", "ipad-lidar"].includes(feed.family)
  ) || feeds.find((feed) => feed.kind === "color");
  const count = depthFeed?.frameCount || colorFeed?.frameCount || session.frameCount || 0;
  const clamped = Math.max(0, Math.min(Math.max(0, count - 1), Number(index) || 0));
  let color = null;
  let depth = null;
  let timestampMs = null;
  if (depthFeed) {
    const message = await messageAt(source, depthFeed.channelId, clamped);
    if (message) {
      const decoded = await decodeTopicBytes(depthFeed, message.data, source.connections.get(depthFeed.channelId));
      depth = decoded?.depth || null;
      timestampMs = message.timeMs || null;
    }
  }
  if (colorFeed) {
    const message = await messageAt(source, colorFeed.channelId, clamped);
    if (message) {
      const decoded = await decodeTopicBytes(colorFeed, message.data, source.connections.get(colorFeed.channelId));
      color = decoded?.color || null;
      timestampMs = timestampMs || message.timeMs || null;
    }
  }
  return { index: clamped, color, depth, timestampMs };
}

async function hydrateRgb(image) {
  if (!image) return null;
  if (image.rgb && image.width) return image;
  if (image.jpeg) {
    if (image.jpeg.byteLength > MAX_JPEG_THUMB_BYTES) return null;
    const decoded = await decodeJpegToRGB(image.jpeg);
    if (decoded?.rgb) return decoded;
  }
  return image.rgb ? image : null;
}

async function decodeTopicBytes(feed, bytes, connection) {
  const schema = String(connection?.schemaName || connection?.msgType || feed.schema || "");
  const encoding = connection?.messageEncoding || feed.encoding;
  const isDepth = feed.kind === "depth" || /depth/i.test(schema);
  const isColor = feed.kind === "color" || feed.kind === "thermal" || /color|image/i.test(schema);
  if (feed.kind !== "depth" && bytes?.byteLength > MAX_JPEG_THUMB_BYTES) return null;
  try {
    if (schema.includes("DepthImage") || (isDepth && schema.includes("arachnid"))) {
      return { depth: decodeMcapDepthImage(bytes, { messageEncoding: encoding }) };
    }
    if (schema.includes("ColorImage")) {
      const decoded = decodeMcapColorImage(bytes, { messageEncoding: encoding });
      return { color: await hydrateRgb(colorImageToRGB(decoded) || decoded) };
    }
    if (schema.includes("sensor_msgs/Image") || schema.includes("sensor_msgs/msg/Image")) {
      const decoded = decodeImage(bytes);
      if (isDepth || decoded.encoding === "mono16" || decoded.encoding === "16UC1") {
        return { depth: decoded };
      }
      return { color: await hydrateRgb(colorImageToRGB(decoded) || decoded) };
    }
    if (isColor) {
      const decoded = decodeMcapColorImage(bytes, { messageEncoding: encoding });
      return { color: await hydrateRgb(colorImageToRGB(decoded) || decoded) };
    }
  } catch {
    return null;
  }
  return null;
}

export async function thumbnailForFeed(session, feed) {
  const source = session?.source;
  if (source?.chunkMessages && feed?.channelId != null && source.chanTimeline?.has(feed.channelId)) {
    const timeline = source.chanTimeline.get(feed.channelId) || [];
    if (!timeline.length) return null;
    const first = timeline[0];
    const messages = await source.chunkMessages(first.chunk);
    const message = messages.find((entry) => entry.conn === feed.channelId);
    if (!message) return null;
    return decodeTopicBytes(feed, message.data, source.connections.get(feed.channelId));
  }
  if (session?.viewer) {
    if (feed.kind === "depth") {
      await session.viewer.ensureFrame?.(0, { prefetch: false });
      const depth = session.viewer._frames?.[0] || null;
      return depth ? { depth } : null;
    }
    if (feed.kind === "color" || feed.kind === "thermal") {
      await session.viewer.ensureFrame?.(0, { prefetch: false });
      const color = await hydrateRgb(session.viewer.colorImageFor?.(0));
      return color ? { color } : null;
    }
  }
  return null;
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

export function paintModelOverlay(canvas, image) {
  if (!paintRgb(canvas, image)) return false;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "rgba(255, 48, 0, 0.28)";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = "rgba(255, 255, 255, 0.7)";
  ctx.lineWidth = 2;
  const inset = Math.max(4, Math.round(Math.min(canvas.width, canvas.height) * 0.08));
  ctx.strokeRect(inset, inset, canvas.width - inset * 2, canvas.height - inset * 2);
  return true;
}
