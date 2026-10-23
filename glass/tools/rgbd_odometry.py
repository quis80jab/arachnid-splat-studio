#!/usr/bin/env python3
"""Metric RGB-D odometry: a pose track straight from metric depth + colour, no COLMAP.

COLMAP recovers rotations well but translation only up to one global scale, which pose-scale.js
then has to guess after the fact. Here the depth is already metric (the recorded D455/LiDAR depth
topic, or Depth Enhance's /arachnid/depth_grounded), so photometric + geometric alignment of
consecutive RGB-D frames gives translations in metres directly.

Method (Open3D colored RGB-D odometry, hybrid Jacobian = photometric + depth terms, coarse-to-fine):
  * every selected frame is aligned to the current KEYFRAME (frame-to-keyframe, not frame-to-frame,
    so small per-frame errors do not integrate while the camera dwells), seeded with a
    constant-velocity prediction (then a zero-motion seed, then the previous frame);
  * both the hybrid and the colour-term Jacobian are solved and the candidates compete on an own
    residual (truncated depth + intensity disagreement + non-overlap) — the hybrid solve alone
    falls into a yaw/sideways-translation local minimum on some frame pairs;
  * a keyframe is promoted once the camera has moved/rotated past a threshold;
  * a solution that jumps further than --max-step-m from the previous pose is rejected (a lost
    frame is reported and the keyframe restarts there; nothing is interpolated or invented).

Inputs are arachnid JSON MCAPs (the recorder / Studio format): colour messages with
encoding bgr8 | rgb8 | bgra8 | rgba8 | mono8 | jpeg | png (base64 `data`), depth messages
mono16/16UC1/z16 (+ depth_scale_m) or 32FC1 metres, and a CameraInfo (fx, fy, cx, cy | K).
Depth must be registered to the colour camera (same resolution or same frame_id); otherwise the
run is refused — there is no extrinsic here to invent.

CLI:
  rgbd_odometry.py --color-mcap F --color-topic /d455/color [--color-info-topic T]
                   --depth-mcap F --depth-topic /d455/depth [--depth-info-topic T]
                   --out NEW_DIR [--stride N] [--max-frames N] [--start-sec S --end-sec E]
                   [--max-delta-ms 30] [--max-width 640] [--depth-max-m 6]
Writes <out>/report.json with camera-to-world poses in the camera optical frame (x right, y down,
z forward; translation = camera centre in metres; rotation quaternion x,y,z,w), first pose =
identity. Progress goes to stdout as JSON lines ({"stage"} / {"completed","total"}), the
runDepthCommand contract. The Node service (rgbd-odometry.mjs) wraps
the poses into a verified /arachnid/pose_rgbd MCAP.
"""
import argparse
import base64
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

DEFAULTS = dict(stride=1, max_frames=600, max_delta_ms=30.0, max_width=640, depth_min_m=0.15, depth_max_m=6.0,
                depth_diff_max_m=0.07, kf_trans_m=0.12, kf_rot_deg=8.0, kf_max_gap=12, max_step_m=0.6,
                max_step_deg=35.0, iterations=(40, 20, 10), min_depth_fraction=0.05, min_overlap=0.3,
                kf_min_overlap=0.6, accept_score=0.6, prefer_keyframe_margin=0.08)


class Refusal(Exception):
    pass


# ----------------------------------------------------------------------------- geometry helpers

def quat_from_matrix(R):
    """Rotation matrix -> quaternion [x, y, z, w] (w >= 0)."""
    R = np.asarray(R, dtype=np.float64)
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    q /= np.linalg.norm(q)
    return (q if q[3] >= 0 else -q).tolist()


def matrix_from_quat(q):
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rotation_deg(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R[:3, :3]) - 1) / 2))))


def pose_record(T):
    return {"translation": [float(v) for v in T[:3, 3]], "rotation": quat_from_matrix(T[:3, :3])}


# ----------------------------------------------------------------------------- MCAP decoding

_CDR_COLOR_ENCODINGS = ("bgr8", "rgb8", "bgra8", "jpeg")


def decode_cdr(schema_name, data):
    """arachnid packed-LE "cdr" payloads (iPad / rig recordings), the same layout the viewer decodes
    (reader/scan-viewer.js decodeCdrDepthImage / decodeCdrColorImage): u64 timestamp_ns, u16-prefixed
    frame_id, u32 width, u32 height, then f64 depth_scale_m (DepthImage) or u8 encoding enum
    (ColorImage), then a u32-prefixed data blob. JSON-payload schemas on cdr channels parse as JSON."""
    import struct
    if schema_name not in ("arachnid.sensor.DepthImage", "arachnid.sensor.ColorImage"):
        return json.loads(data)
    buf = memoryview(data)
    def take(fmt, off):
        n = struct.calcsize(fmt)
        if off + n > len(buf):
            raise Refusal(f"{schema_name} cdr payload is truncated")
        return struct.unpack_from(fmt, buf, off), off + n
    (ts,), o = take("<Q", 0)
    (flen,), o = take("<H", o)
    frame_id = bytes(buf[o:o + flen]).decode("utf-8", "replace"); o += flen
    (w, h), o = take("<II", o)
    if schema_name == "arachnid.sensor.DepthImage":
        (scale,), o = take("<d", o)
        extra = {"encoding": "mono16", "depth_scale_m": scale, "step": w * 2}
    else:
        (enum,), o = take("<B", o)
        if enum >= len(_CDR_COLOR_ENCODINGS):
            raise Refusal(f"ColorImage cdr: unknown encoding enum {enum}")
        enc = _CDR_COLOR_ENCODINGS[enum]
        extra = {"encoding": enc, "step": {"bgra8": 4, "jpeg": 0}.get(enc, 3) * w}
    (n,), o = take("<I", o)
    if o + n > len(buf):
        raise Refusal(f"{schema_name} cdr payload is truncated")
    return {"timestamp_ns": ts, "frame_id": frame_id, "width": w, "height": h, **extra, "data": bytes(buf[o:o + n])}


def _messages(path, topic):
    from mcap.reader import make_reader
    with open(path, "rb") as f:
        reader = make_reader(f)
        for schema, channel, message in reader.iter_messages(topics=[topic]):
            if channel.message_encoding == "json":
                yield int(message.log_time), json.loads(message.data)
            elif channel.message_encoding == "cdr":
                yield int(message.log_time), decode_cdr(schema.name if schema else "", message.data)
            else:
                raise Refusal(f"{topic} is {channel.message_encoding}-encoded; RGB-D odometry reads arachnid JSON / cdr MCAPs")


def camera_info(path, topic):
    for _t, msg in _messages(path, topic):
        fx, fy, cx, cy = (msg.get(k) for k in ("fx", "fy", "cx", "cy"))
        K = msg.get("K") or msg.get("k")
        if None in (fx, fy, cx, cy) and isinstance(K, list) and len(K) == 9:
            fx, fy, cx, cy = K[0], K[4], K[2], K[5]
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (fx, fy, cx, cy)) or fx <= 0 or fy <= 0:
            raise Refusal(f"{topic} has no usable pinhole intrinsics; calibration cannot be invented")
        return {"width": int(msg.get("width") or 0), "height": int(msg.get("height") or 0), "fx": float(fx), "fy": float(fy),
                "cx": float(cx), "cy": float(cy), "frame_id": msg.get("frame_id")}
    raise Refusal(f"No camera_info message on {topic}")


def decode_color(msg):
    enc = str(msg.get("encoding") or msg.get("format") or "").lower()
    raw = base64.b64decode(msg["data"]) if isinstance(msg.get("data"), str) else bytes(msg.get("data") or b"")
    if enc in ("jpeg", "jpg", "png") or "jpeg" in enc or "png" in enc:
        import cv2
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise Refusal("Colour frame could not be decoded")
        return np.ascontiguousarray(img[:, :, ::-1])
    w, h = int(msg["width"]), int(msg["height"])
    ch = {"bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4, "mono8": 1}.get(enc)
    if ch is None:
        raise Refusal(f"Unsupported colour encoding {enc!r}")
    step = int(msg.get("step") or w * ch)
    a = np.frombuffer(raw, np.uint8)
    if a.size < step * h:
        raise Refusal("Colour frame is shorter than width*height*channels")
    a = a[: step * h].reshape(h, step)[:, : w * ch].reshape(h, w, ch)
    if enc == "mono8":
        a = np.repeat(a, 3, axis=2)
    elif enc in ("bgr8", "bgra8"):
        a = a[:, :, 2::-1]
    else:
        a = a[:, :, :3]
    return np.ascontiguousarray(a)


def decode_depth(msg):
    enc = str(msg.get("encoding") or "").lower()
    raw = base64.b64decode(msg["data"]) if isinstance(msg.get("data"), str) else bytes(msg.get("data") or b"")
    w, h = int(msg["width"]), int(msg["height"])
    if enc in ("mono16", "16uc1", "z16"):
        scale = msg.get("depth_scale_m", msg.get("depthScaleM"))
        if not isinstance(scale, (int, float)) or not scale > 0:
            raise Refusal("16-bit depth has no depth_scale_m; metric scale cannot be invented")
        big = bool(msg.get("is_bigendian") or msg.get("isBigEndian"))
        step = int(msg.get("step") or w * 2)
        a = np.frombuffer(raw, ">u2" if big else "<u2", count=(step // 2) * h).reshape(h, step // 2)[:, :w]
        d = a.astype(np.float32) * float(scale)
        d[a == 0] = 0
        d[a == 65535] = 0
        return d
    if enc in ("32fc1", "float32"):
        step = int(msg.get("step") or w * 4)
        a = np.frombuffer(raw, "<f4", count=(step // 4) * h).reshape(h, step // 4)[:, :w].astype(np.float32)
        a[~np.isfinite(a)] = 0
        return a
    raise Refusal(f"Unsupported depth encoding {enc!r}")


def select_frames(color_mcap, color_topic, depth_mcap, depth_topic, *, stride=1, max_frames=600, max_delta_ms=30.0,
                  start_sec=None, end_sec=None, on_progress=None):
    """Pair each depth frame with the nearest colour frame (|dt| <= max_delta_ms) and apply the
    stride/window/cap. Returns [{'logTimeNs', 'colorTimeNs', 'depthTimeNs', 'deltaMs'}] in time order."""
    color_times = np.array(sorted(t for t, _ in _iter_times(color_mcap, color_topic)), dtype=np.int64)
    depth_times = np.array(sorted(t for t, _ in _iter_times(depth_mcap, depth_topic)), dtype=np.int64)
    if not len(color_times):
        raise Refusal(f"No colour frames on {color_topic}")
    if not len(depth_times):
        raise Refusal(f"No depth frames on {depth_topic}")
    t0 = int(min(color_times[0], depth_times[0]))
    pairs, nearest_ms = [], None
    for t in depth_times:
        i = int(np.searchsorted(color_times, t))
        best = min((c for c in (i - 1, i) if 0 <= c < len(color_times)), key=lambda c: abs(int(color_times[c]) - int(t)))
        dt = abs(int(color_times[best]) - int(t)) / 1e6
        nearest_ms = dt if nearest_ms is None else min(nearest_ms, dt)
        if dt > max_delta_ms:
            continue
        rel = (int(t) - t0) / 1e9
        if start_sec is not None and rel < start_sec:
            continue
        if end_sec is not None and rel > end_sec:
            continue
        pairs.append({"logTimeNs": int(color_times[best]), "colorTimeNs": int(color_times[best]), "depthTimeNs": int(t), "deltaMs": dt})
    seen, unique = set(), []
    for p in pairs:
        if p["colorTimeNs"] not in seen:
            seen.add(p["colorTimeNs"])
            unique.append(p)
    unique = unique[:: max(1, int(stride))][: max(2, int(max_frames))]
    if len(unique) < 2:
        closest = f"; the closest colour/depth frames are {nearest_ms:.1f} ms apart (not captured together)" if nearest_ms is not None and nearest_ms > max_delta_ms else ""
        raise Refusal(f"Fewer than two colour+depth pairs within {max_delta_ms} ms{closest}")
    return unique


def _iter_times(path, topic):
    from mcap.reader import make_reader
    with open(path, "rb") as f:
        reader = make_reader(f)
        for _schema, _channel, message in reader.iter_messages(topics=[topic], log_time_order=True):
            yield int(message.log_time), None


def load_pairs(color_mcap, color_topic, depth_mcap, depth_topic, pairs):
    want_c = {p["colorTimeNs"] for p in pairs}
    want_d = {p["depthTimeNs"] for p in pairs}
    colors, depths = {}, {}
    for t, msg in _messages(color_mcap, color_topic):
        if t in want_c and t not in colors:
            colors[t] = decode_color(msg)
    for t, msg in _messages(depth_mcap, depth_topic):
        if t in want_d and t not in depths:
            depths[t] = decode_depth(msg)
    return [(colors[p["colorTimeNs"]], depths[p["depthTimeNs"]]) for p in pairs]


# ----------------------------------------------------------------------------- odometry core

def _resize(color, depth, intr, max_width):
    import cv2
    h, w = color.shape[:2]
    if depth.shape != (h, w):
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
    s = min(1.0, float(max_width) / w) if max_width else 1.0
    if s < 1.0:
        nw, nh = int(round(w * s)), int(round(h * s))
        color = cv2.resize(color, (nw, nh), interpolation=cv2.INTER_AREA)
        depth = cv2.resize(depth, (nw, nh), interpolation=cv2.INTER_NEAREST)
        intr = {**intr, "fx": intr["fx"] * nw / w, "fy": intr["fy"] * nh / h, "cx": (intr["cx"] + .5) * nw / w - .5, "cy": (intr["cy"] + .5) * nh / h - .5}
    return color, depth, {**intr, "width": color.shape[1], "height": color.shape[0]}


def stage(text):
    print(json.dumps({"stage": text}), flush=True)


def run_odometry(frames, intr, *, params=None, on_progress=None, should_stop=None):
    """frames: [(rgb uint8 HxWx3, depth float32 metres HxW)] registered + same intrinsics `intr`
    (fx, fy, cx, cy at the frames' native resolution). Returns (poses [4x4 camera->world, first =
    identity], diagnostics [dict per frame], extra)."""
    import open3d as o3d
    p = {**DEFAULTS, **(params or {})}
    odo = o3d.pipelines.odometry
    option = odo.OdometryOption(o3d.utility.IntVector(list(p["iterations"])), float(p["depth_diff_max_m"]), float(p["depth_min_m"]), float(p["depth_max_m"]))
    jacobians = (("hybrid", odo.RGBDOdometryJacobianFromHybridTerm()), ("color", odo.RGBDOdometryJacobianFromColorTerm()))

    rgbds, grays, depths, intrinsic, it = [], [], [], None, None
    for color, depth in frames:
        c, d, it = _resize(color, depth, intr, p["max_width"])
        if intrinsic is None:
            intrinsic = o3d.camera.PinholeCameraIntrinsic(it["width"], it["height"], it["fx"], it["fy"], it["cx"], it["cy"])
        d = d.astype(np.float32).copy()
        d[(d < p["depth_min_m"]) | (d > p["depth_max_m"]) | ~np.isfinite(d)] = 0
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(c)), o3d.geometry.Image(d), depth_scale=1.0,
            depth_trunc=float(p["depth_max_m"]), convert_rgb_to_intensity=True)
        rgbds.append(rgbd)
        grays.append(np.asarray(rgbd.color, dtype=np.float32))
        depths.append(d)
    K = (it["fx"], it["fy"], it["cx"], it["cy"])
    h, w = depths[0].shape
    vv, uu = np.mgrid[0:h:4, 0:w:4]

    def score(src, ref, T):
        """Own residual of a candidate (lower is better): source pixels (stride 4) moved into the
        reference camera by T; truncated depth + intensity disagreement, plus the share that falls
        outside the reference view / its depth. Lets the photometric and hybrid solutions and the
        seeds compete instead of trusting whichever converged first."""
        z = depths[src][::4, ::4]
        ok = z > 0
        fx, fy, cx, cy = K
        P = np.stack([(uu[ok] - cx) * z[ok] / fx, (vv[ok] - cy) * z[ok] / fy, z[ok]], 0)
        Q = T[:3, :3] @ P + T[:3, 3:4]
        front = Q[2] > 1e-3
        u = np.full(Q.shape[1], -1, dtype=np.int64)
        v = np.full(Q.shape[1], -1, dtype=np.int64)
        u[front] = np.round(Q[0, front] * fx / Q[2, front] + cx).astype(np.int64)
        v[front] = np.round(Q[1, front] * fy / Q[2, front] + cy).astype(np.int64)
        inside = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        dr = np.zeros(Q.shape[1], np.float32)
        dr[inside] = depths[ref][v[inside], u[inside]]
        valid = inside & (dr > 0)
        if valid.sum() < 50:
            return 3.0, 0.0
        dz = np.minimum(np.abs(Q[2, valid] - dr[valid]), p["depth_diff_max_m"]) / p["depth_diff_max_m"]
        di = np.minimum(np.abs(grays[src][::4, ::4][ok][valid] - grays[ref][v[valid], u[valid]]), 0.1) / 0.1
        overlap = float(valid.mean())
        return float(dz.mean() + di.mean() + (1 - overlap)), overlap

    def depth_fraction(i):
        return float((depths[i] > 0).mean())

    n = len(rgbds)
    poses, diag = [np.eye(4)], [{"ok": True, "keyframe": True, "ref": None, "seed": None}]
    kf, lost = 0, 0
    for i in range(1, n):
        if should_stop and should_stop():
            raise KeyboardInterrupt
        prev = poses[-1]
        vel = np.linalg.inv(poses[-2]) @ prev if len(poses) >= 2 and diag[-1]["ok"] and diag[-2]["ok"] else np.eye(4)
        kf_inv = np.linalg.inv(poses[kf])
        seeds = [("keyframe", kf, kf_inv @ prev @ vel, "constant-velocity")]
        if not np.allclose(vel, np.eye(4)):
            seeds.append(("keyframe", kf, kf_inv @ prev, "zero-motion"))
        if kf != i - 1:
            seeds.append(("previous", i - 1, np.eye(4), "zero-motion"))
        candidates = []
        if depth_fraction(i) >= p["min_depth_fraction"] and depth_fraction(kf) >= p["min_depth_fraction"]:
            for ref_kind, ref, init, seed in seeds:
                for jname, jac in jacobians:
                    ok, T, _info = odo.compute_rgbd_odometry(rgbds[i], rgbds[ref], intrinsic, init, jac, option)
                    if not ok:  # T maps frame-i camera coords into the ref camera frame
                        continue
                    T = np.asarray(T)
                    cand = poses[ref] @ T
                    step = np.linalg.inv(prev) @ cand
                    if np.linalg.norm(step[:3, 3]) > p["max_step_m"] or rotation_deg(step) > p["max_step_deg"]:
                        continue
                    sc, overlap = score(i, ref, T)
                    if overlap < p["min_overlap"]:
                        continue
                    candidates.append((sc, overlap, ref_kind, ref, cand, seed, jname))
                if candidates and ref_kind == "keyframe" and min(c[0] for c in candidates) < p["accept_score"]:
                    break  # a good keyframe solution: skip the remaining seeds
        # Prefer the keyframe (less drift); fall back to the previous frame only when it is clearly better.
        kf_c = [c for c in candidates if c[2] == "keyframe"]
        prev_c = [c for c in candidates if c[2] == "previous"]
        if kf_c and prev_c and min(c[0] for c in prev_c) > min(c[0] for c in kf_c) - p["prefer_keyframe_margin"]:
            candidates = kf_c
        if not candidates:
            lost += 1
            poses.append(prev.copy())
            diag.append({"ok": False, "keyframe": True, "ref": None, "seed": None,
                         "reason": "no odometry solution with enough depth/overlap within the step limits; pose held, keyframe restarted"})
            kf = i
        else:
            sc, overlap, ref_kind, ref, cand, seed, jname = min(candidates, key=lambda c: c[0])
            poses.append(cand)
            rel = np.linalg.inv(poses[kf]) @ cand
            promote = (np.linalg.norm(rel[:3, 3]) > p["kf_trans_m"] or rotation_deg(rel) > p["kf_rot_deg"] or (i - kf) >= p["kf_max_gap"]
                       or ref_kind == "previous" or overlap < p["kf_min_overlap"])
            diag.append({"ok": True, "keyframe": bool(promote), "ref": ref, "refKind": ref_kind, "seed": seed, "jacobian": jname,
                         "score": round(sc, 4), "overlap": round(overlap, 3)})
            if promote:
                kf = i
        if on_progress:
            on_progress(i, n - 1)
    return poses, diag, {"lost": lost, "intrinsicsUsed": {"width": intrinsic.width, "height": intrinsic.height,
                                                          "fx": intrinsic.get_focal_length()[0], "fy": intrinsic.get_focal_length()[1],
                                                          "cx": intrinsic.get_principal_point()[0], "cy": intrinsic.get_principal_point()[1]}}


def trajectory_length(poses):
    c = np.array([np.asarray(T)[:3, 3] for T in poses])
    return float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum()) if len(c) > 1 else 0.0


# ----------------------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--color-mcap", required=True)
    ap.add_argument("--color-topic", required=True)
    ap.add_argument("--color-info-topic")
    ap.add_argument("--depth-mcap", required=True)
    ap.add_argument("--depth-topic", required=True)
    ap.add_argument("--depth-info-topic")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=DEFAULTS["stride"])
    ap.add_argument("--max-frames", type=int, default=DEFAULTS["max_frames"])
    ap.add_argument("--start-sec", type=float)
    ap.add_argument("--end-sec", type=float)
    ap.add_argument("--max-delta-ms", type=float, default=DEFAULTS["max_delta_ms"])
    ap.add_argument("--max-width", type=int, default=DEFAULTS["max_width"])
    ap.add_argument("--depth-min-m", type=float, default=DEFAULTS["depth_min_m"])
    ap.add_argument("--depth-max-m", type=float, default=DEFAULTS["depth_max_m"])
    args = ap.parse_args(argv)
    out = Path(args.out)
    try:
        if out.exists():
            raise Refusal("Output directory already exists")
        started = time.time()
        cam = camera_info(args.color_mcap, args.color_info_topic or args.color_topic.rstrip("/") + "/camera_info")
        dinfo = None
        dtopic = args.depth_info_topic or args.depth_topic.rstrip("/") + "/camera_info"
        try:
            dinfo = camera_info(args.depth_mcap, dtopic)
        except Refusal:
            dinfo = None
        stage("Pairing colour and metric depth frames")
        pairs = select_frames(args.color_mcap, args.color_topic, args.depth_mcap, args.depth_topic, stride=args.stride,
                              max_frames=args.max_frames, max_delta_ms=args.max_delta_ms, start_sec=args.start_sec, end_sec=args.end_sec)
        stage(f"Decoding {len(pairs)} RGB-D frames")
        frames = load_pairs(args.color_mcap, args.color_topic, args.depth_mcap, args.depth_topic, pairs)
        ch, cw = frames[0][0].shape[:2]
        dh, dw = frames[0][1].shape[:2]
        registered = (dh, dw) == (ch, cw) or (dinfo is not None and dinfo.get("frame_id") and dinfo.get("frame_id") == cam.get("frame_id"))
        if not registered:
            raise Refusal(f"Depth ({dw}x{dh}) is not registered to colour ({cw}x{ch}); no extrinsic to invent")
        if cam["width"] and cam["width"] != cw:  # calibration recorded at another resolution: scale it
            sx, sy = cw / cam["width"], ch / cam["height"]
            cam = {**cam, "fx": cam["fx"] * sx, "fy": cam["fy"] * sy, "cx": cam["cx"] * sx, "cy": cam["cy"] * sy, "width": cw, "height": ch}
        stage("Colored RGB-D odometry · hybrid photometric + depth, frame-to-keyframe")
        poses, diag, extra = run_odometry(frames, cam, params={"max_width": args.max_width, "depth_min_m": args.depth_min_m, "depth_max_m": args.depth_max_m},
                                          on_progress=lambda i, n: print(json.dumps({"completed": i, "total": n}), flush=True))
        out.mkdir(parents=True)
        records = []
        for k, (p, T, d) in enumerate(zip(pairs, poses, diag)):
            records.append({"index": k, **p, **pose_record(T), **{key: d.get(key) for key in ("ok", "keyframe", "refKind", "seed", "jacobian", "score", "overlap", "reason") if d.get(key) is not None}})
        report = {"method": "open3d-colored-rgbd-odometry", "open3dJacobian": "hybrid", "frameToKeyframe": True,
                  "frame": "camera optical (x right, y down, z forward); camera->world; first frame = identity",
                  "metric": True, "scale_source": "metric depth", "pose_source": "rgbd-odometry",
                  "camera": cam, "inputs": {"colorTopic": args.color_topic, "depthTopic": args.depth_topic, "stride": args.stride,
                                            "maxFrames": args.max_frames, "maxDeltaMs": args.max_delta_ms},
                  "params": {**{k: (list(v) if isinstance(v, tuple) else v) for k, v in DEFAULTS.items()}, "max_width": args.max_width,
                             "depth_min_m": args.depth_min_m, "depth_max_m": args.depth_max_m},
                  "stats": {"frames": len(records), "lost": extra["lost"], "keyframes": sum(1 for d in diag if d.get("keyframe")),
                            "trajectoryLengthM": trajectory_length(poses), "runtimeSec": round(time.time() - started, 2),
                            "intrinsicsUsed": extra["intrinsicsUsed"]},
                  "poses": records}
        if extra["lost"] >= len(records) - 1:
            raise Refusal("RGB-D odometry lost track on every frame")
        tmp = out / "report.json.tmp"
        tmp.write_text(json.dumps(report, indent=1))
        tmp.rename(out / "report.json")
        print(json.dumps({"stage": f"{len(records)} poses · {extra['lost']} lost · {report['stats']['trajectoryLengthM']:.2f} m"}), flush=True)
        return 0
    except KeyboardInterrupt:
        print("Cancelled", file=sys.stderr)
        return 130
    except Refusal as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
