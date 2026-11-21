"""Larger / metric / research-only depth profiles: pinning, gating, metric conversion, grounding.

No model download, torch or network required. Run with any venv that has numpy + Pillow:
  ~/.venvs/depth-anything/bin/python -m unittest tests/depth_models_test.py
"""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import depth_models as dm  # noqa: E402
import depth_anything_export as da  # noqa: E402
import depth_pro2_export as dp2  # noqa: E402
import depth_ground as dg  # noqa: E402


class ProfilePinning(unittest.TestCase):
    def test_every_profile_pins_a_full_revision_sha_and_licence(self):
        for model_id, entry in dm.PROFILES.items():
            pin = dm.profile(model_id)["provenance"]
            self.assertEqual(len(pin["modelRevision"]), 40, model_id)
            self.assertEqual(len(pin["checkpointSha256"]), 64, model_id)
            self.assertIn(pin["license"], ("apache-2.0", dm.LICENSE_RESEARCH), model_id)
            self.assertEqual(entry["researchOnly"], pin["license"] == dm.LICENSE_RESEARCH, model_id)
        self.assertEqual(set(da.MODELS), {"da3-small", "da3-base", "da3mono-large", "da3metric-large"})
        self.assertEqual(set(dp2.MODELS), {"depthpro2-s", "depthpro2-b", "depthpro2-l"})
        # The non-commercial DA3 Large/Giant checkpoints are deliberately absent.
        self.assertFalse(any(p["provenance"]["modelRepository"] in ("depth-anything/DA3-LARGE", "depth-anything/DA3-GIANT")
                             for p in dm.PROFILES.values()))

    def test_unpinned_profile_is_refused(self):
        broken = json.loads(json.dumps(dm.PROFILES["da3-small"]))
        broken["provenance"]["checkpointSha256"] = ""
        with patch.dict(dm.PROFILES, {"da3-unpinned": broken}):
            with self.assertRaisesRegex(dm.ProfileRefusal, "not pinned"):
                dm.profile("da3-unpinned")
        short = json.loads(json.dumps(dm.PROFILES["da3-small"]))
        short["provenance"]["modelRevision"] = "main"
        with patch.dict(dm.PROFILES, {"da3-branch": short}):
            with self.assertRaisesRegex(dm.ProfileRefusal, "full commit"):
                dm.profile("da3-branch")
        with self.assertRaisesRegex(dm.ProfileRefusal, "unknown depth model"):
            dm.profile("da3-large")

    def test_checkpoint_bytes_must_match_the_pinned_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            path.write_bytes(b"pinned bytes")
            good = {"modelRepository": "x/y", "modelRevision": "a" * 40,
                    "checkpointSha256": hashlib.sha256(b"pinned bytes").hexdigest()}
            self.assertEqual(dm.verify_checkpoint(path, good), good["checkpointSha256"])
            path.write_bytes(b"substituted bytes")
            with self.assertRaisesRegex(dm.ProfileRefusal, "sha256 mismatch"):
                dm.verify_checkpoint(path, good)
            with self.assertRaisesRegex(dm.ProfileRefusal, "unpinned"):
                dm.verify_checkpoint(path, {"checkpointSha256": None})

    def test_da3_cache_with_substituted_weights_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model.safetensors").write_bytes(b"not the pinned DA3-Metric checkpoint")
            download = Mock(return_value=str(root))
            with self.assertRaisesRegex(da.Refusal, "sha256 mismatch"):
                da.resolve_checkpoint("da3metric-large", True, download=download)
            self.assertEqual(download.call_args.args, ("depth-anything/DA3METRIC-LARGE",))
            self.assertEqual(download.call_args.kwargs["revision"], "4010e39f3634a45bc60553321fb49fb760bd594e")

    def test_depth_pro2_snapshot_with_substituted_weights_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model.safetensors").write_bytes(b"not apple weights")
            args = SimpleNamespace(model="depthpro2-s", acknowledge_research_only=True, device="cpu", precision="fp32",
                                   threads=1, offline=True)
            fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False),
                                         backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
                                         bfloat16="bf16", float16="fp16", float32="fp32", set_num_threads=lambda n: None)
            modules = {"torch": fake_torch, "safetensors": SimpleNamespace(), "safetensors.torch": SimpleNamespace(load_file=None),
                       "depth_pro_2": SimpleNamespace(DepthPro2=None), "depth_pro_2.model": SimpleNamespace(to_normalized_tensor=None),
                       "depth_pro_2.network": SimpleNamespace(), "depth_pro_2.network.fov": SimpleNamespace(FOVEstimator=None)}
            with patch.dict(sys.modules, modules), patch.object(dp2, "snapshot_for", return_value=root):
                with self.assertRaisesRegex(dp2.Refusal, "sha256 mismatch"):
                    dp2.load_model(args)


class ResearchOnlyGating(unittest.TestCase):
    def test_research_profiles_need_an_explicit_acknowledgement(self):
        for model_id in ("depthpro2-s", "depthpro2-b", "depthpro2-l", "depthpro2-focal"):
            with self.assertRaisesRegex(dm.ProfileRefusal, "Research use only"):
                dm.require_research_ack(model_id, False)
            dm.require_research_ack(model_id, True)
        for model_id in ("da3-small", "da3-base", "da3mono-large", "da3metric-large"):
            dm.require_research_ack(model_id, False)  # Apache-2.0: no acknowledgement needed

    def test_depth_pro2_cli_has_no_default_model_and_refuses_without_ack(self):
        parser = dp2.parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["--images", "x", "--out", "y"])  # --model is required: never chosen silently
        args = parser.parse_args(["--images", "x", "--out", "y", "--model", "depthpro2-b"])
        self.assertFalse(args.acknowledge_research_only)
        loader = Mock(side_effect=AssertionError("weights must not load"))
        with self.assertRaisesRegex(dp2.Refusal, "acknowledgement"):
            dp2.run(args, model_loader=loader)
        with self.assertRaisesRegex(dp2.Refusal, "acknowledgement"):
            dp2.load_model(args)
        loader.assert_not_called()

    def test_node_adapter_refuses_without_ack(self):
        import depth_node_adapters as nodes

        def require(ok, message):
            if not ok:
                raise ValueError(message)
        request = SimpleNamespace(model_id="depthpro2-l", depth={"camera": {"fx": 600, "fy": 600}}, device="auto", imgsz=1008)
        with patch.object(dp2, "load_model", side_effect=AssertionError("weights must not load")):
            with self.assertRaisesRegex(ValueError, "Research use only"):
                nodes.adapter_for(request, None, None, require, None)

    def test_default_and_notice(self):
        self.assertFalse(dm.PROFILES["da3-small"]["researchOnly"])
        self.assertEqual(dm.RESEARCH_NOTICE, "Research use only · non-commercial (Apple ML Research Model license)")


class MetricConversion(unittest.TestCase):
    camera = {"width": 1280, "height": 720, "fx": 645.0, "fy": 644.0, "cx": 640, "cy": 360}

    def test_focal_times_net_over_300(self):
        net = np.array([[1.0, 2.0], [3.0, 0.5]], dtype=np.float32)
        np.testing.assert_allclose(dm.da3_metric_depth(net, 600.0), net * 2.0)
        np.testing.assert_allclose(dm.da3_metric_depth(net, 300.0), net)
        with self.assertRaises(dm.ProfileRefusal):
            dm.da3_metric_depth(net, 0)

    def test_focal_is_scaled_to_the_network_grid(self):
        net = np.full((284, 504), 3.0, dtype=np.float32)
        depth, info = da.metric_from_network("da3metric-large", net, self.camera)
        focal = (645.0 * 504 / 1280 + 644.0 * 284 / 720) / 2
        self.assertAlmostEqual(info["focalPx"], focal, places=4)
        self.assertEqual(info["focalSource"], "camera_info")
        np.testing.assert_allclose(depth, 3.0 * focal / 300.0, rtol=1e-6)
        # Relative profiles pass through unchanged, with no conversion record.
        same, none = da.metric_from_network("da3mono-large", net, self.camera)
        self.assertIs(same, net)
        self.assertIsNone(none)

    def test_metric_model_refuses_without_camera_info(self):
        with self.assertRaisesRegex(da.Refusal, "CameraInfo"):
            da.metric_from_network("da3metric-large", np.ones((4, 4), np.float32), None)
        with self.assertRaisesRegex(da.Refusal, "fx/fy"):
            da.metric_from_network("da3metric-large", np.ones((4, 4), np.float32), {"width": 4, "height": 4})

    def test_camera_focal_reads_K_or_ros2_k(self):
        self.assertEqual(dm.camera_focal({"K": [500, 0, 1, 0, 400, 1, 0, 0, 1]}, 10, 10), (500.0, 400.0))
        self.assertEqual(dm.camera_focal({"k": [500, 0, 1, 0, 400, 1, 0, 0, 1], "width": 20, "height": 20}, 10, 10), (250.0, 200.0))

    def test_metric_quantization_is_labelled_metres(self):
        depth = np.linspace(0.5, 4.0, 64, dtype=np.float32).reshape(8, 8)
        codes, enc, _ = da.quantize_depth(depth, "metres")
        self.assertEqual(enc["type"], "uint16-affine-metric-depth")
        self.assertEqual(enc["units"], "metres")
        decoded = codes.astype(np.float64) * enc["scale"] + enc["offset"]
        np.testing.assert_allclose(decoded, depth, atol=enc["scale"])


class MetricGrounding(unittest.TestCase):
    def test_bounded_smoothed_scale(self):
        smoothed, applied = dg.smooth_bound_scales([0.0, 0.02, 0.5, 0.01, 0.0], half_window=1, bound=0.15)
        self.assertAlmostEqual(smoothed[2], 0.02)  # a one-frame outlier is smoothed away
        _, applied = dg.smooth_bound_scales([0.4, 0.4, 0.4], half_window=1, bound=0.15)
        self.assertTrue(np.allclose(applied, 0.15))  # a large disagreement is clipped to the bound

    def test_robust_log_scale_recovers_a_light_correction(self):
        rng = np.random.default_rng(0)
        pred = rng.uniform(0.5, 6, size=(120, 160))
        sensor = pred * 1.04 * np.exp(rng.normal(0, 0.01, pred.shape))
        sensor[:10] = 50.0  # outliers
        scale, n, spread = dg.robust_log_scale(pred, sensor)
        self.assertAlmostEqual(scale, 1.04, delta=0.005)
        self.assertGreater(n, 10000)

    def test_metric_correct_keeps_aggression_semantics(self):
        pred = np.full((4, 4), 2.0)
        sensor = np.full((4, 4), 2.2)
        sensor[0, 0] = 0  # hole
        fit, mm, metric = dg.metric_correct_frame(pred, sensor, math.log(1.05), aggression=0)
        self.assertEqual(int(mm[1, 1]), 2200)   # aggression 0: sensor kept wherever valid
        self.assertEqual(int(mm[0, 0]), 2100)   # hole filled by the corrected model (2.0 * 1.05)
        _, mm1, _ = dg.metric_correct_frame(pred, sensor, math.log(1.05), aggression=1)
        self.assertEqual(int(mm1[1, 1]), 2100)  # aggression 1: corrected model everywhere


if __name__ == "__main__":
    unittest.main()
