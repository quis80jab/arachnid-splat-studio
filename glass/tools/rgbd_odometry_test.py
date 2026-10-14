#!/usr/bin/env python3
"""Synthetic RGB-D tests for rgbd_odometry.py / pose_track_compare.py.

A textured box room with a box obstacle is ray-cast from a known camera trajectory (metric depth +
colour). The odometry must recover the trajectory in metres (no scale fitting) within tolerance,
and the CLI must read/write the arachnid JSON MCAP contract end to end.

Run: ~/.venvs/slam-refine/bin/python -m unittest tools/rgbd_odometry_test.py
"""
import base64
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pose_track_compare as cmp  # noqa: E402
import rgbd_odometry as ro  # noqa: E402

W, H = 320, 240
INTR = {"fx": 260.0, "fy": 260.0, "cx": 159.5, "cy": 119.5, "width": W, "height": H}
ROOM_LO, ROOM_HI = np.array([-1.6, -1.2, -0.5]), np.array([1.6, 1.2, 3.0])
OBST_LO, OBST_HI = np.array([-0.5, 0.2, 1.2]), np.array([0.3, 1.2, 1.8])


def rot_y(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def rot_x(deg):
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def texture(p):
    """Smooth, non-repeating albedo with strong gradients (photometric term needs texture)."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    v = (0.5 + 0.18 * np.sin(7.1 * x + 2.3 * y) + 0.14 * np.sin(5.3 * y - 3.7 * z + 1.0) + 0.12 * np.sin(6.7 * z + 4.1 * x)
         + 0.08 * np.sign(np.sin(3.0 * x) * np.sin(3.0 * y) * np.sin(3.0 * z)))
    return np.clip(v, 0, 1)


def render(T_c2w):
    """Camera-to-world optical pose -> (rgb uint8 HxWx3, depth float32 metres HxW)."""
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    d_cam = np.stack([(u - INTR["cx"]) / INTR["fx"], (v - INTR["cy"]) / INTR["fy"], np.ones_like(u)], -1)
    R, c = T_c2w[:3, :3], T_c2w[:3, 3]
    d = d_cam @ R.T
    with np.errstate(divide="ignore", invalid="ignore"):
        # inside the room: exit distance along each axis
        tb = np.where(d > 0, (ROOM_HI - c) / d, (ROOM_LO - c) / d)
        t_room = np.min(np.where(np.isfinite(tb) & (tb > 0), tb, np.inf), axis=-1)
        # obstacle: slab test from outside
        t1, t2 = (OBST_LO - c) / d, (OBST_HI - c) / d
        tn, tf = np.max(np.minimum(t1, t2), -1), np.min(np.maximum(t1, t2), -1)
        hit_obs = (tn <= tf) & (tn > 0)
    t = np.where(hit_obs & (tn < t_room), tn, t_room)
    p = c + d * t[..., None]
    g = texture(p)
    rgb = np.stack([g, 0.6 * g + 0.4 * texture(p * 1.7 + 0.3), 1 - 0.7 * g], -1)
    depth = t.astype(np.float32)  # d_cam has z = 1, so the ray parameter IS the optical depth
    return (rgb * 255).astype(np.uint8), depth


def trajectory(n=24):
    poses = []
    for i in range(n):
        T = np.eye(4)
        T[:3, :3] = rot_y(25 + 1.2 * i) @ rot_x(0.4 * math.sin(i / 3))  # looking into a corner + the box
        T[:3, 3] = [0.035 * i - 0.4, -0.01 * math.sin(i / 4), 0.02 * i]
        poses.append(T)
    return poses


class OdometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.truth = trajectory()
        cls.frames = [render(T) for T in cls.truth]

    def test_recovers_metric_trajectory(self):
        poses, diag, extra = ro.run_odometry(self.frames, INTR, params={"max_width": W})
        self.assertEqual(extra["lost"], 0)
        inv0 = np.linalg.inv(self.truth[0])
        errs, rots = [], []
        for T, G in zip(poses, self.truth):
            G = inv0 @ G
            errs.append(np.linalg.norm(T[:3, 3] - G[:3, 3]))
            rots.append(ro.rotation_deg(np.linalg.inv(G[:3, :3]) @ T[:3, :3]))
        length_true, length_est = ro.trajectory_length(self.truth), ro.trajectory_length(poses)
        self.assertLess(max(errs), 0.015, f"max position error {max(errs):.4f} m")
        self.assertLess(max(rots), 0.5, f"max rotation error {max(rots):.3f} deg")
        self.assertAlmostEqual(length_est / length_true, 1.0, delta=0.02)  # metric: no scale fitted
        self.assertTrue(any(d.get("keyframe") for d in diag[1:]))

    def test_holds_pose_and_flags_lost_frame(self):
        frames = list(self.frames[:6])
        frames[3] = (frames[3][0], np.zeros_like(frames[3][1]))  # a frame with no depth at all
        poses, diag, extra = ro.run_odometry(frames, INTR, params={"max_width": W})
        self.assertGreaterEqual(extra["lost"], 1)
        self.assertFalse(diag[3]["ok"])
        np.testing.assert_allclose(poses[3], poses[2])  # held, never invented

    def test_quaternion_round_trip(self):
        for T in self.truth[::5]:
            q = ro.quat_from_matrix(T[:3, :3])
            np.testing.assert_allclose(ro.matrix_from_quat(q), T[:3, :3], atol=1e-9)

    def test_decoders(self):
        rgb, depth = self.frames[0]
        bgr = {"encoding": "bgr8", "width": W, "height": H, "step": W * 3, "data": base64.b64encode(rgb[:, :, ::-1].tobytes()).decode()}
        np.testing.assert_array_equal(ro.decode_color(bgr), rgb)
        z16 = np.round(depth * 1000).astype("<u2")
        msg = {"encoding": "mono16", "width": W, "height": H, "step": W * 2, "depth_scale_m": 0.001, "data": base64.b64encode(z16.tobytes()).decode()}
        np.testing.assert_allclose(ro.decode_depth(msg), depth, atol=6e-4)
        with self.assertRaises(ro.Refusal):
            ro.decode_depth({**msg, "depth_scale_m": None})

    def test_cdr_payloads(self):
        # arachnid packed-LE cdr (iPad / rig recordings), the layout reader/scan-viewer.js decodes.
        import struct
        fid = b"cam"
        px = np.full((2, 3), 1500, "<u2").tobytes()
        depth = struct.pack("<QH", 7, len(fid)) + fid + struct.pack("<IId", 3, 2, 0.001) + struct.pack("<I", len(px)) + px
        d = ro.decode_cdr("arachnid.sensor.DepthImage", depth)
        self.assertEqual((d["width"], d["height"], d["encoding"], d["depth_scale_m"]), (3, 2, "mono16", 0.001))
        np.testing.assert_allclose(ro.decode_depth(d), 1.5)
        rgb = bytes(range(18))
        color = struct.pack("<QH", 7, len(fid)) + fid + struct.pack("<IIB", 3, 2, 1) + struct.pack("<I", len(rgb)) + rgb
        c = ro.decode_cdr("arachnid.sensor.ColorImage", color)
        self.assertEqual(c["encoding"], "rgb8")
        self.assertEqual(ro.decode_color(c).shape, (2, 3, 3))
        self.assertEqual(ro.decode_cdr("arachnid.sensor.CameraInfo", b'{"fx": 1}'), {"fx": 1})
        with self.assertRaises(ro.Refusal):
            ro.decode_cdr("arachnid.sensor.DepthImage", depth[:-4])

    def test_cli_mcap_round_trip_and_compare(self):
        from mcap.writer import Writer
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.mcap"
            with open(path, "wb") as f:
                w = Writer(f)
                w.start("arachnid", "rgbd-odometry-test")
                schema = w.register_schema("arachnid.sensor.Any", "jsonschema", b"{}")
                ch = {t: w.register_channel(t, "json", schema) for t in ("/cam/color", "/cam/depth", "/cam/color/camera_info", "/truth/pose")}
                t0 = 1_700_000_000_000_000_000
                info = {"width": W, "height": H, "fx": INTR["fx"], "fy": INTR["fy"], "cx": INTR["cx"], "cy": INTR["cy"], "frame_id": "cam"}
                w.add_message(ch["/cam/color/camera_info"], t0, json.dumps(info).encode(), t0)
                for i, ((rgb, depth), T) in enumerate(zip(self.frames, self.truth)):
                    t = t0 + i * 100_000_000
                    c = {"encoding": "rgb8", "width": W, "height": H, "step": W * 3, "data": base64.b64encode(rgb.tobytes()).decode()}
                    d = {"encoding": "mono16", "width": W, "height": H, "step": W * 2, "depth_scale_m": 0.001,
                         "data": base64.b64encode(np.round(depth * 1000).astype("<u2").tobytes()).decode()}
                    G = np.linalg.inv(self.truth[0]) @ T
                    q = ro.quat_from_matrix(G[:3, :3])
                    pose = {"translation": dict(zip("xyz", G[:3, 3].tolist())), "rotation": dict(zip("xyzw", q)), "timestamp_ns": t}
                    w.add_message(ch["/cam/color"], t, json.dumps(c).encode(), t)
                    w.add_message(ch["/cam/depth"], t + 2_000_000, json.dumps(d).encode(), t + 2_000_000)  # 2 ms skew
                    w.add_message(ch["/truth/pose"], t, json.dumps(pose).encode(), t)
                w.finish()
            out = Path(tmp) / "run"
            code = ro.main(["--color-mcap", str(path), "--color-topic", "/cam/color", "--depth-mcap", str(path), "--depth-topic", "/cam/depth",
                            "--depth-info-topic", "/cam/color/camera_info", "--out", str(out), "--max-width", str(W)])
            self.assertEqual(code, 0)
            report = json.loads((out / "report.json").read_text())
            self.assertEqual(report["stats"]["frames"], len(self.frames))
            self.assertTrue(report["metric"])
            self.assertEqual(report["poses"][0]["translation"], [0.0, 0.0, 0.0])
            # Compare against ground truth with the comparison tool (truth scaled x0.5 to check the ratio).
            a = cmp.read_track(str(out / "report.json"), "poses")
            b = cmp.read_track(str(path), "/truth/pose")
            for r in b:
                r[2][:3, 3] *= 0.5
            res = cmp.compare(str(path), "/cam/depth", INTR, a, b, b_scale="none", max_dt_ms=5)
            self.assertAlmostEqual(res["sim3ScaleBtoA"], 2.0, delta=0.06)
            self.assertAlmostEqual(res["scaleRatioLengthAoverB"], 2.0, delta=0.08)
            res = cmp.compare(str(path), "/cam/depth", INTR, a, b, b_scale="2.0", max_dt_ms=5)
            self.assertLess(res["consecutivePointToPlane"]["a"]["medianOfMediansM"], 0.004)
            self.assertLess(res["consecutivePointToPlane"]["b"]["medianOfMediansM"], 0.004)
            self.assertFalse(res["loop"]["a"]["returnsNearStart"])
            # Refuses to overwrite an existing output.
            self.assertEqual(ro.main(["--color-mcap", str(path), "--color-topic", "/cam/color", "--depth-mcap", str(path),
                                      "--depth-topic", "/cam/depth", "--out", str(out)]), 2)

    def test_loop_gap(self):
        Ts = []
        for i in range(40):
            T = np.eye(4)
            a = 2 * math.pi * i / 39
            T[:3, 3] = [math.cos(a) - 1, 0, math.sin(a)]
            Ts.append(T)
        Ts[-1][:3, 3] += [0.05, 0, 0]
        loop = cmp.loop_gap(Ts)
        self.assertTrue(loop["returnsNearStart"])
        self.assertAlmostEqual(loop["loopGapM"], 0.05, delta=0.01)


if __name__ == "__main__":
    unittest.main()
