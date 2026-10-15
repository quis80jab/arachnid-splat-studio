"""Synthetic tests for the SLAM drift metric, frame-to-map ICP refinement and loop closure.

  ~/.venvs/tsdf311/bin/python -m unittest tools/test_slam_refine.py   (any env with open3d + numpy)

A ray-cast room (walls, floor, ceiling and a few boxes for geometric constraint) is rendered to
metric depth along a known closed trajectory; known transforms, injected drift and a synthetic loop
check the math against ground truth.
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slam_refine_core as core  # noqa: E402
from slam_drift_metric import drift_report  # noqa: E402
from slam_refine import optimize_track, refine_track, gate, _calibrate  # noqa: E402

o3d = core.o3d
K = {"fx": 120.0, "fy": 120.0, "cx": 80.0, "cy": 60.0, "width": 160, "height": 120}
QUIET = lambda *a, **k: None  # noqa: E731


def scene(clutter=True):
    meshes = []

    def box(size, center, rot=0.0):
        m = o3d.geometry.TriangleMesh.create_box(*size)
        m.translate(-np.array(size) / 2)
        m.rotate(core.exp_so3([0, rot, 0]), center=(0, 0, 0))
        m.translate(center)
        return m
    # Room 8 x 3 x 8 m as six thin slabs (y down, like the optical camera frame: floor at y=+1.5).
    if not clutter:  # a floor and one long wall: sliding along the wall is unobservable
        meshes += [box((40, 0.05, 40), (0, 1.5, 0)), box((40, 3, 0.05), (0, 0, 4))]
        rs = o3d.t.geometry.RaycastingScene()
        for m in meshes:
            rs.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
        return rs
    meshes += [box((8, 0.05, 8), (0, 1.5, 0)), box((8, 0.05, 8), (0, -1.5, 0)),
               box((0.05, 3, 8), (4, 0, 0)), box((0.05, 3, 8), (-4, 0, 0)),
               box((8, 3, 0.05), (0, 0, 4)), box((8, 3, 0.05), (0, 0, -4))]
    rng = np.random.default_rng(3)
    for _ in range(45):  # clutter so no view is a single plane (ICP would slide along it)
        a, r = rng.uniform(0, 2 * math.pi), rng.uniform(2.2, 3.6)
        c = np.array([r * math.cos(a), rng.uniform(-1.2, 1.2), r * math.sin(a)])
        meshes.append(box(tuple(rng.uniform(0.2, 0.7, 3)), c, rng.uniform(0, 3)))
    rs = o3d.t.geometry.RaycastingScene()
    for m in meshes:
        rs.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
    return rs


SCENE = None


def render(T, rs=None):
    """Metric depth (HxW float32) seen by a camera->world pose T (optical axes)."""
    global SCENE
    SCENE = SCENE or scene()
    rs = rs or SCENE
    v, u = np.mgrid[0:K["height"], 0:K["width"]]
    d = np.stack([(u - K["cx"]) / K["fx"], (v - K["cy"]) / K["fy"], np.ones_like(u, dtype=float)], -1).reshape(-1, 3)
    dirs = (T[:3, :3] @ d.T).T
    rays = np.concatenate([np.repeat(T[:3, 3][None], len(dirs), 0), dirs], 1).astype(np.float32)
    t = rs.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    depth = t.astype(np.float32)  # dirs have z=1 in the camera frame -> t is the z depth
    depth[~np.isfinite(depth)] = 0
    return depth.reshape(K["height"], K["width"])


def circle_track(n=36, radius=1.2, turns=1.0):
    """Closed loop: camera walks a circle around the room centre, looking outward-ish."""
    out = []
    for k in range(n):
        a = 2 * math.pi * turns * k / n
        T = core.make_T([0, -a + 0.4, 0], [radius * math.cos(a), 0.1 * math.sin(3 * a), radius * math.sin(a)])
        out.append(T)
    return out


def frames_for(track, priors):
    return [core.Frame(i, int(i * 2e8), render(T), P) for i, (T, P) in enumerate(zip(track, priors))]


PARAMS = core.Params(pixel_stride=1, voxel=0.04, max_depth=8.0, robust_k=0.08, min_fitness=0.3, max_rmse=0.08, map_frames=6)


def drifted(track, yaw_per_frame_deg=0.6, t_per_frame=(0.012, 0.0, 0.006)):
    """Accumulating drift: the error transform grows linearly with the frame index."""
    out = []
    for k, T in enumerate(track):
        E = core.make_T([0, math.radians(yaw_per_frame_deg) * k, 0], np.array(t_per_frame) * k)
        out.append(E @ T)
    return out


def ate(est, gt):
    """Absolute trajectory error after anchoring both tracks at their first pose."""
    A = gt[0] @ core.inv(est[0])
    errs = [np.linalg.norm((A @ e)[:3, 3] - g[:3, 3]) for e, g in zip(est, gt) if e is not None]
    return float(np.mean(errs))


class Se3(unittest.TestCase):
    def test_quat_roundtrip(self):
        rng = np.random.default_rng(1)
        for _ in range(50):
            T = core.make_T(rng.normal(size=3), rng.normal(size=3))
            back = core.pose_to_T(core.T_to_pose(T))
            np.testing.assert_allclose(back, T, atol=1e-9)
            np.testing.assert_allclose(core.inv(T) @ T, np.eye(4), atol=1e-9)

    def test_delta_magnitude(self):
        dt, dr = core.delta_magnitude(core.make_T([0, math.radians(7), 0], [0.3, 0.4, 0]))
        self.assertAlmostEqual(dt, 0.5, places=9)
        self.assertAlmostEqual(dr, 7.0, places=6)


class Icp(unittest.TestCase):
    def test_pair_recovers_known_transform(self):
        T0 = core.make_T([0, 0.3, 0], [0.2, 0, -0.1])
        T1 = core.make_T([0.02, 0.38, -0.01], [0.35, 0.02, 0.05])
        frames = frames_for([T0, T1], [T0, T1])
        cache = core.CloudCache(frames, K, PARAMS)
        # Perfect poses: the ICP correction is ~0.
        r = core.pair_check(cache, 0, 1, T0, T1, PARAMS)
        self.assertTrue(r["verified"])
        self.assertLess(r["correctionM"], 0.01)
        self.assertLess(r["correctionDeg"], 0.5)
        # Perturb frame 1's pose by a known error: the correction recovers its magnitude.
        E = core.make_T([0, math.radians(3), 0], [0.08, 0, -0.05])
        r = core.pair_check(cache, 0, 1, T0, T1 @ E, PARAMS)
        self.assertTrue(r["verified"])
        self.assertAlmostEqual(r["correctionDeg"], 3.0, delta=0.4)
        self.assertGreater(r["residualBeforeM"], r["residualAfterM"])
        np.testing.assert_allclose(r["T"], core.inv(T0) @ T1, atol=0.02)


class DriftMetric(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gt = circle_track()
        cls.frames = frames_for(cls.gt, cls.gt)

    def test_true_track_is_consistent_and_drift_is_detected(self):
        good = drift_report(self.frames, self.gt, K, PARAMS, progress=QUIET)
        bad = drift_report(self.frames, drifted(self.gt, 0.2, (0.006, 0, 0.003)), K, PARAMS, progress=QUIET)
        self.assertTrue(good["loop"]["returnsToStart"])
        self.assertGreater(good["summary"]["revisitVerified"], 0)
        self.assertLess(good["summary"]["revisitCorrectionM"]["median"], 0.02)
        self.assertLess(good["loop"]["gapM"], 0.02)
        # 36 frames * 0.2 deg = 7 deg of accumulated yaw: the loop gap and revisits see it.
        self.assertTrue(bad["loop"]["verified"])
        self.assertGreater(bad["loop"]["gapDeg"], 4)
        self.assertGreater(bad["summary"]["revisitCorrectionDeg"]["median"], 5 * max(0.05, good["summary"]["revisitCorrectionDeg"]["median"]))
        # Local (consecutive) consistency is barely affected by slow drift.
        self.assertLess(bad["summary"]["localCorrectionDeg"]["median"], 1.0)
        json.dumps(good)  # report is JSON-serialisable


class Refine(unittest.TestCase):
    def test_refine_removes_per_frame_jitter(self):
        gt = circle_track(n=24, turns=0.6)
        rng = np.random.default_rng(7)
        noisy = [gt[0]] + [T @ core.make_T(rng.normal(0, math.radians(1.5), 3), rng.normal(0, 0.04, 3)) for T in gt[1:]]
        frames = frames_for(gt, noisy)
        out, status = refine_track(frames, noisy, K, PARAMS, progress=QUIET)
        self.assertLess(ate(out, gt), 0.5 * ate(noisy, gt))
        self.assertGreaterEqual(sum(s["status"] == "refined" for s in status), 20)

    def test_gate_rejects_bad_frame_and_keeps_prior(self):
        gt = circle_track(n=10, turns=0.3)
        frames = frames_for(gt, gt)
        frames[5].depth[:] = 0  # sensor dropout: nothing to register
        frames[5].depth[:4, :4] = 1.0
        out, status = refine_track(frames, list(gt), K, PARAMS, progress=QUIET)
        self.assertEqual(status[5]["status"], "rejected-kept-prior")
        # The kept pose is the prior with the running correction carried forward (frame 4's
        # refinement composed onto the prior relative motion), so it equals the prior to ICP noise.
        np.testing.assert_allclose(out[5], out[4] @ core.inv(gt[4]) @ gt[5], atol=1e-9)
        np.testing.assert_allclose(out[5], gt[5], atol=0.01)
        self.assertIn("fitness", status[5]["reason"])

    def test_degenerate_geometry_is_rejected(self):
        plain = scene(clutter=False)
        gt = [core.make_T([0, 0, 0], [0.1 * k, 0, 0]) for k in range(6)]  # walking along the wall
        frames = [core.Frame(k, int(k * 2e8), render(T, plain), T) for k, T in enumerate(gt)]
        priors = [T @ core.make_T([0, 0, 0], [0.05, 0, 0]) if k == 3 else T for k, T in enumerate(gt)]
        out, status = refine_track(frames, priors, K, PARAMS, progress=QUIET)
        self.assertLess(status[3]["conditioning"], PARAMS.min_conditioning)
        self.assertEqual(status[3]["status"], "rejected-kept-prior")
        self.assertIn("degenerate", status[3]["reason"])

    def test_tracks_frames_without_prior(self):
        gt = circle_track(n=24, turns=0.6)
        priors = [T if k % 4 == 0 else None for k, T in enumerate(gt)]
        frames = frames_for(gt, priors)
        out, status = refine_track(frames, priors, K, PARAMS, progress=QUIET)
        tracked = [k for k, s in enumerate(status) if s.get("prior") == "tracked" and s["status"] == "refined"]
        self.assertGreater(len(tracked), 10)
        for k in tracked:
            self.assertLess(np.linalg.norm(out[k][:3, 3] - gt[k][:3, 3]), 0.05)


class LoopClosure(unittest.TestCase):
    def test_pose_graph_closes_synthetic_loop(self):
        gt = circle_track(n=36)
        bad = drifted(gt, yaw_per_frame_deg=0.2, t_per_frame=(0.006, 0, 0.003))
        frames = frames_for(gt, bad)
        before = drift_report(frames, bad, K, PARAMS, progress=QUIET)
        out, summary = optimize_track(frames, bad, K, PARAMS, progress=QUIET)
        after = drift_report(frames, out, K, PARAMS, progress=QUIET, revisit_pairs=[(r["i"], r["j"]) for r in before["revisit"]])
        self.assertEqual([(r["i"], r["j"]) for r in after["revisit"]], [(r["i"], r["j"]) for r in before["revisit"]])
        self.assertGreater(summary["loopVerified"], 0)
        self.assertLess(after["loop"]["gapM"], 0.5 * before["loop"]["gapM"])
        self.assertLess(after["loop"]["gapDeg"], 0.5 * before["loop"]["gapDeg"])
        self.assertLess(ate(out, gt), 0.5 * ate(bad, gt))
        g = gate(before, after)
        self.assertTrue(g["passed"], g)
        # Held-out revisit pairs (never in the graph) improve too.
        self.assertLess(after["summary"]["revisitHoldoutCorrectionM"]["median"], before["summary"]["revisitHoldoutCorrectionM"]["median"])

    def test_gate_reports_regression(self):
        b = {"summary": {"revisitCorrectionM": {"n": 5, "median": 0.05}, "revisitVerified": 5}, "loop": {}}
        a = {"summary": {"revisitCorrectionM": {"n": 5, "median": 0.09}, "revisitVerified": 5}, "loop": {}}
        g = gate(b, a)
        self.assertFalse(g["passed"])
        self.assertIn("revisit", g["worse"][0])


class RobustLoopClosure(unittest.TestCase):
    """The pose graph must not let one wrong revisit edge (repetitive / symmetric structure) or frames
    ICP could not register fold the chain."""

    @classmethod
    def setUpClass(cls):
        cls.gt = circle_track(n=48, turns=1.5)  # second lap revisits the first: many loop candidates
        cls.bad = drifted(cls.gt, yaw_per_frame_deg=0.15, t_per_frame=(0.004, 0.0, 0.002))
        cls.frames = frames_for(cls.gt, cls.bad)

    @staticmethod
    def inject(false_edges):
        """pair_check that returns a wrong (but ICP-verified, high-fitness) transform for the given
        (i, j) pairs, and the consistent inverse for (j, i): a false match ICP was confident about."""
        real = core.pair_check

        def fake(cache, i, j, T_i, T_j, params, sample=1500):
            r = real(cache, i, j, T_i, T_j, params, sample)
            if (i, j) in false_edges:
                r["T"] = r["T"] @ false_edges[(i, j)]
            elif (j, i) in false_edges:  # the backward check sees the same false match, inverted
                r["T"] = core.inv(real(cache, j, i, T_j, T_i, params, sample)["T"] @ false_edges[(j, i)])
            else:
                return r
            r.update(fitness=0.9, rmse=0.01, verified=True)
            r["correctionM"], r["correctionDeg"] = core.delta_magnitude(core.inv(core.inv(T_i) @ T_j) @ r["T"])
            return r
        return mock.patch.object(core, "pair_check", fake)

    def bend_at(self, out, pairs):
        dev = {(d["i"], d["j"]): d for d in core.relative_deviation(self.bad, out)}
        return max(dev[p]["deg"] for p in pairs), max(dev[p]["m"] for p in pairs)

    def test_false_loop_closures_are_rejected(self):
        clean, _ = optimize_track(self.frames, self.bad, K, PARAMS, progress=QUIET)
        gross = core.make_T([0, math.radians(25), 0], [0.6, 0, 0.3])   # 180°-symmetry-style mismatch
        subtle = core.make_T([0, math.radians(6), 0], [0.25, 0, 0])    # inside the drift budget
        with self.inject({(7, 40): gross, (8, 41): subtle}):
            out, summary = optimize_track(self.frames, self.bad, K, PARAMS, progress=QUIET)
        status = {(r["i"], r["j"]): r["status"] for r in summary["loops"]}
        self.assertEqual(status[(7, 40)], "rejected-budget")
        self.assertTrue(status[(8, 41)].startswith(("rejected", "dropped")), status[(8, 41)])
        self.assertGreater(summary["loopKept"], 5)
        # The loop still closes, as well as without the false edges, and nothing is folded.
        self.assertLess(ate(out, self.gt), 0.5 * ate(self.bad, self.gt))
        self.assertLess(ate(out, self.gt), ate(clean, self.gt) + 0.02)
        self.assertLess(summary["bendDeg"]["max"], PARAMS.odo_max_r)

    def test_isolated_false_loop_cannot_fold_the_chain_at_unregistered_frames(self):
        """The tank failure: one wrong revisit edge, nothing else contradicting it, and a stretch of
        frames ICP could not register. The old graph gave those pairs a 10·I 'weak' edge and the
        false loop folded the track there (7.8° kink, ATE 0.13 → 0.23 m on this case)."""
        frames = frames_for(self.gt, self.bad)
        for k in range(30, 34):
            frames[k].depth[:] = 0
            frames[k].depth[:4, :4] = 1.0
        only = {"max_pairs": 3}  # a single (non-held-out) loop candidate: (11, 44)
        cands = [(i, j) for i, j in core.revisit_candidates(frames, self.bad, **only) if not core.is_holdout(i, j)]
        self.assertEqual(cands, [(11, 44)])
        with self.inject({(11, 44): core.make_T([0, math.radians(25), 0], [0.6, 0, 0.3])}):
            out, summary = optimize_track(frames, self.bad, K, PARAMS, progress=QUIET, revisit_opts=only)
        self.assertEqual(summary["loops"][0]["status"], "rejected-budget")
        self.assertLessEqual(ate(out, self.gt), ate(self.bad, self.gt) + 1e-6)
        self.assertLess(summary["bendDeg"]["max"], 1.0)

    def test_false_icp_odometry_edge_is_not_trusted(self):
        """A consecutive pair ICP 'verifies' with a 20° turn the device never made (the tank's 174→175
        edge: 85°, fitness 0.38) must not become a hard odometry edge."""
        with self.inject({(24, 25): core.make_T([0, math.radians(20), 0], [0.3, 0, 0])}):
            out, summary = optimize_track(self.frames, self.bad, K, PARAMS, progress=QUIET)
        self.assertGreaterEqual(summary["odometry"]["priorIcpDisagrees"], 1)
        deg, m = self.bend_at(out, [(24, 25)])
        self.assertLess(deg, 1.0)
        self.assertLess(ate(out, self.gt), 0.5 * ate(self.bad, self.gt))

    def test_icp_rejected_frames_stay_rigid(self):
        frames = frames_for(self.gt, self.bad)
        for k in range(20, 24):  # sensor dropout: four frames ICP cannot register
            frames[k].depth[:] = 0
            frames[k].depth[:4, :4] = 1.0
        out, summary = optimize_track(frames, self.bad, K, PARAMS, progress=QUIET)
        self.assertGreaterEqual(summary["odometry"]["priorIcpFailed"], 5)  # 19-20 ... 23-24
        self.assertGreater(summary["loopKept"], 0)
        # Each unregistered pair keeps the input track's relative motion: the loop correction is spread
        # over the chain, not dumped into the pairs ICP could not check.
        deg, m = self.bend_at(out, [(k, k + 1) for k in range(19, 24)])
        self.assertLess(deg, 1.0)
        self.assertLess(m, 0.03)
        self.assertLess(ate(out, self.gt), 0.5 * ate(self.bad, self.gt))


class OdometryNoise(unittest.TestCase):
    def test_vio_track_beats_noisy_icp(self):
        """The tank numbers: ARKit drifts ~0.2°/pair (loops: 2° over ~85 pairs), raw-LiDAR ICP is off by
        ~0.9°/pair. ICP is the noisier source, so the graph must chain by the input track."""
        ids = list(range(256))
        loops = [{"i": i, "j": i + 85, "row": {"correctionM": 0.20, "correctionDeg": 1.9}} for i in (120, 150, 155)]
        odo = [{"source": "icp", "correctionM": 0.043, "correctionDeg": 0.92} for _ in range(200)]
        n = _calibrate(odo, loops, [None] * 256, ids, PARAMS)
        self.assertAlmostEqual(n["priorDeg"], 1.9 / math.sqrt(85), places=6)
        self.assertGreater(n["icpRad"], n["priorRad"])
        # A drifting input (COLMAP / RGB-D odometry): ICP corrections are smaller than its per-pair drift.
        loops = [{"i": i, "j": i + 12, "row": {"correctionM": 0.10, "correctionDeg": 1.2}} for i in (10, 20, 30)]
        odo = [{"source": "icp", "correctionM": 0.011, "correctionDeg": 0.25} for _ in range(50)]
        n = _calibrate(odo, loops, [None] * 56, list(range(56)), PARAMS)
        self.assertLessEqual(n["icpRad"], n["priorRad"])
        self.assertIsNone(_calibrate(odo, loops[:1], [None] * 56, list(range(56)), PARAMS))


class Gate(unittest.TestCase):
    def test_unverified_loop_gap_is_not_compared_and_folds_fail(self):
        b = {"summary": {}, "loop": {"i": 2, "j": 99, "gapM": 0.5, "verified": False, "fitness": 0.27}}
        a = {"summary": {}, "loop": {"i": 2, "j": 99, "gapM": 2.3, "verified": False, "fitness": 0.10}}
        g = gate(b, a)
        self.assertTrue(g["passed"], g)
        self.assertIn("not compared", g["notes"][0])
        b["loop"].update(verified=True, fitness=0.4)
        self.assertIn("no longer registers", gate(b, a)["worse"][0])
        fold = {"m": {"n": 5, "max": 0.69}, "deg": {"n": 5, "max": 82.0}}
        self.assertIn("folded", gate(b, b, fold=fold)["worse"][0])
        ok = {"m": {"n": 5, "max": 0.02}, "deg": {"n": 5, "max": 0.5}}
        self.assertTrue(gate(b, b, fold=ok)["passed"])


class ImuPrior(unittest.TestCase):
    def test_imu_gap_ignores_hand_eye_and_gates_icp(self):
        gt = circle_track(n=12, turns=0.4)
        X = core.make_T([0.05, -0.08, 0.06])[:3, :3]  # ~6° fixed IMU<->camera offset, like the Orin rig
        frames = frames_for(gt, gt)
        for f, T in zip(frames, gt):
            f.imu_R = T[:3, :3] @ X
        rep = drift_report(frames, gt, K, PARAMS, progress=QUIET)
        self.assertLess(rep["summary"]["imuLocalRotDeg"]["max"], 1e-6)
        # An IMU that says frame 6 also pitched 30°: the refinement refuses that frame.
        frames[6].imu_R = frames[6].imu_R @ core.make_T([math.radians(30), 0, 0])[:3, :3]
        out, status = refine_track(frames, list(gt), K, PARAMS, progress=QUIET)
        self.assertEqual(status[6]["status"], "rejected-kept-prior")
        self.assertIn("IMU", status[6]["reason"])
        self.assertEqual(status[5]["status"], "refined")


class DepthTerm(unittest.TestCase):
    def test_split_attributes_inconsistent_depth_to_the_depth_term(self):
        from slam_drift_metric import split_terms, depth_agreement
        gt = circle_track(n=24, turns=1.0)
        frames = frames_for(gt, gt)
        rng = np.random.default_rng(5)
        for f in frames:
            f.extra["sensor"] = f.depth.copy()
            # "Enhanced" depth: a per-frame scale wobble of a few % (like a per-frame affine fit).
            f.depth = f.depth * float(rng.uniform(0.94, 1.06))
        rep = drift_report(frames, gt, K, PARAMS, progress=QUIET)
        split = split_terms(frames, gt, K, PARAMS, rep, progress=QUIET)
        t = split["terms"]
        self.assertLess(t["localResidualM"]["sensor"], 0.005)   # perfect poses: the pose term is ~0
        self.assertGreater(t["localResidualM"]["depthTerm"], 0.005)
        ag = depth_agreement(frames, PARAMS)
        self.assertGreater(ag["ratioSpread"], 0.05)
        self.assertEqual(ag["frames"], 24)


class Cli(unittest.TestCase):
    def test_manifest_cli_round_trip(self):
        gt = circle_track(n=12, turns=0.5)
        with tempfile.TemporaryDirectory() as d:
            frames = []
            for k, T in enumerate(gt):
                dep = render(T)
                f = os.path.join(d, f"{k:05d}.z16")
                np.round(dep / 0.001).clip(0, 65535).astype("<u2").tofile(f)
                # Unscaled prior (COLMAP-like): the CLI applies the manifest scale.
                P = T.copy()
                P[:3, 3] /= 0.275
                frames.append({"index": k * 3, "timeNs": str(k * 200_000_000), "depthFile": os.path.basename(f), "width": K["width"], "height": K["height"],
                               "depthScaleM": 0.001, "pose": core.T_to_pose(P), "poseSource": "colmap"})
            man = os.path.join(d, "frames.json")
            with open(man, "w") as fh:
                json.dump({"intrinsics": K, "frames": frames, "scale": 0.275, "track": "synthetic"}, fh)
            here = os.path.dirname(os.path.abspath(__file__))
            p = json.dumps({"pixel_stride": 1, "voxel": 0.04, "max_depth": 8.0})
            r = subprocess.run([sys.executable, os.path.join(here, "slam_drift_metric.py"), "--manifest", man, "--out", os.path.join(d, "drift.json"), "--params", p],
                               capture_output=True, text=True, check=True)
            self.assertIn('"done": true', r.stdout)
            rep = json.load(open(os.path.join(d, "drift.json")))
            self.assertAlmostEqual(rep["scale"], 0.275)
            self.assertLess(rep["summary"]["localCorrectionM"]["median"], 0.02)
            r = subprocess.run([sys.executable, os.path.join(here, "slam_refine.py"), "refine", "--manifest", man, "--out", os.path.join(d, "refined.json"), "--params", p],
                               capture_output=True, text=True, check=True)
            res = json.load(open(os.path.join(d, "refined.json")))
            self.assertEqual(len(res["frames"]), 12)
            np.testing.assert_allclose(res["frames"][5]["pose"]["t"], gt[5][:3, 3], atol=0.03)
            self.assertIn("gate", res)


if __name__ == "__main__":
    unittest.main()
