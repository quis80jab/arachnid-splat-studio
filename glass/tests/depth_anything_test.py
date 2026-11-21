"""Depth producer invariants; no model download, torch or network required."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

FILE = Path(__file__).resolve().parents[1] / "tools/depth_anything_export.py"
SPEC = importlib.util.spec_from_file_location("da3_export", FILE)
da = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(da)


class RuntimeAvailability(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        # Cache/network behaviour only: the fixture bytes are not the pinned checkpoint, so the
        # sha256 gate (tested in depth_models_test.py) is stubbed here.
        self.verify = patch.object(da.depth_models, "verify_checkpoint", return_value="fixture")
        self.verify.start()

    def tearDown(self):
        self.verify.stop()
        self.temp.cleanup()

    def test_complete_pinned_cache_never_contacts_network(self):
        (self.root / "model.safetensors").write_bytes(b"checkpoint fixture")
        download = Mock(return_value=str(self.root))
        for offline in (False, True):
            self.assertEqual(da.resolve_checkpoint("da3-small", offline, download=download), self.root)
        self.assertEqual(download.call_count, 2)
        for call in download.call_args_list:
            self.assertEqual(call.args, (da.MODEL_REPOSITORY,))
            self.assertEqual(call.kwargs["revision"], da.MODEL_REVISION)
            self.assertTrue(call.kwargs["local_files_only"])

    def test_partial_snapshot_is_not_ready_and_offline_never_downloads(self):
        (self.root / "README.md").write_text("Only metadata cached")
        download = Mock(return_value=str(self.root))
        with self.assertRaisesRegex(da.Refusal, "model.safetensors is not cached"):
            da.resolve_checkpoint("da3-small", True, download=download)
        download.assert_called_once()
        self.assertTrue(download.call_args.kwargs["local_files_only"])

    def test_cache_miss_downloads_only_when_online(self):
        from huggingface_hub.errors import LocalEntryNotFoundError

        def download(repo, **options):
            if options["local_files_only"]:
                raise LocalEntryNotFoundError("fixture cache miss")
            (self.root / "model.safetensors").write_bytes(b"checkpoint fixture")
            return str(self.root)

        fetch = Mock(side_effect=download)
        with self.assertRaisesRegex(da.Refusal, "not cached"):
            da.resolve_checkpoint("da3-small", True, download=fetch)
        fetch.assert_called_once()
        fetch.reset_mock()
        self.assertEqual(da.resolve_checkpoint("da3-small", False, download=fetch), self.root)
        self.assertEqual([c.kwargs["local_files_only"] for c in fetch.call_args_list], [True, False])
        self.assertTrue(all(c.kwargs["revision"] == da.MODEL_REVISION for c in fetch.call_args_list))

    def test_cache_permission_error_does_not_trigger_network_fallback(self):
        download = Mock(side_effect=PermissionError("cache denied"))
        with self.assertRaisesRegex(PermissionError, "cache denied"):
            da.resolve_checkpoint("da3-small", False, download=download)
        download.assert_called_once()

    def test_probe_loads_offline_on_cpu_and_does_not_claim_inference(self):
        args = da.parser().parse_args(["--probe"])
        model = SimpleNamespace(inference=Mock(side_effect=AssertionError("no inference during probe")))
        loader = Mock(return_value=(model, {"device": "cpu", "checkpointSha256": "fixture"}))
        result = da.probe(args, model_loader=loader)
        loaded_args = loader.call_args.args[0]
        self.assertEqual(loaded_args.device, "cpu")
        self.assertTrue(loaded_args.offline)
        self.assertEqual(args.device, "auto")
        self.assertFalse(args.offline)
        self.assertTrue(result["ready"])
        self.assertFalse(result["isMetric"])
        self.assertFalse(result["inferenceVerified"])
        model.inference.assert_not_called()

    def test_missing_dependency_reports_exact_module_and_interpreter(self):
        missing = ModuleNotFoundError("No module named 'omegaconf'", name="omegaconf")
        with patch.object(da, "_load_model", side_effect=missing):
            with self.assertRaises(da.Refusal) as result:
                da.load_model(SimpleNamespace())
        self.assertIn("'omegaconf'", str(result.exception))
        self.assertIn(sys.executable, str(result.exception))
        self.assertIn("SPLAT_STUDIO_DEPTH_ANYTHING_PYTHON=", str(result.exception))
        self.assertIs(result.exception.__cause__, missing)

    def test_probe_failure_is_json_not_false_ready(self):
        # Does not import torch: a missing source checkout must fail the real loader.
        result = subprocess.run([sys.executable, str(FILE), "--probe", "--repo", str(self.root / "absent")],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 2, result.stderr)
        message = json.loads(result.stdout)
        self.assertEqual(message["stage"], "runtime")
        self.assertEqual(message["status"], "failed")
        self.assertFalse(message["ready"])
        self.assertFalse(list(self.root.iterdir()))

    def test_export_still_requires_images_and_output(self):
        result = subprocess.run([sys.executable, str(FILE)], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 2)
        self.assertIn("--images and --out are required", result.stderr)


class DepthEncoding(unittest.TestCase):
    def test_invalid_and_wide_relative_range_do_not_saturate(self):
        values = np.array([[np.nan, np.inf, -1, 0], [1, 100, 999, 123456]], np.float32)
        codes, enc, stats = da.quantize_depth(values)
        self.assertTrue(np.all(codes[0] == 0))
        self.assertEqual(codes[1, 0], 1)
        self.assertEqual(codes[1, -1], 65534)
        self.assertEqual(enc["reservedCodePixels"], 0)
        self.assertEqual(stats["validFraction"], .5)
        decoded = codes[1] * enc["scale"] + enc["offset"]
        np.testing.assert_allclose(decoded, values[1], atol=enc["maxQuantizationError"] + 1e-8, rtol=0)
        self.assertEqual(enc["units"], "relative")

    def test_constant_and_empty_are_refused(self):
        for a in [np.zeros((3, 3)), np.ones((2, 2)), np.full((2, 2), np.nan)]:
            with self.assertRaises(da.Refusal):
                da.quantize_depth(a)

    def test_non_spatial_refused(self):
        with self.assertRaises(da.Refusal):
            da.quantize_depth(np.ones((2, 2, 2)))

    def test_masked_resize_does_not_invent_depth_in_holes(self):
        result = da.resize_prediction(np.array([[1, np.nan], [2, 0]], np.float32), 4, 4)
        self.assertTrue(np.all(result[:, 2:] == 0))
        self.assertGreater(result[0, 0], 0)
        self.assertTrue(np.isfinite(result).all())

    def test_confidence_retains_score_order_and_no_probability_claim(self):
        rank, enc = da.confidence_rank(np.array([[1, 4], [4, 100]], np.float32), np.ones((2, 2), bool))
        self.assertLess(rank[0, 0], rank[0, 1])
        self.assertEqual(rank[0, 1], rank[1, 0])
        self.assertEqual(rank[1, 1], 255)
        self.assertFalse(enc["isProbability"])
        self.assertEqual(enc["rawMax"], 100)


class ProducerLifecycle(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.images = self.root / "images"
        self.images.mkdir()
        for name in ["0001.jpg", "0002.jpg", "0003.jpg"]:
            Image.new("RGB", (8, 6), (20, 40, 60)).save(self.images / name)
        self.out = self.root / "prediction"

    def tearDown(self):
        self.temp.cleanup()

    def args(self, *extra):
        return da.parser().parse_args(["--images", str(self.images), "--out", str(self.out),
                                      "--max-frames", "0", *extra])

    def loader(self, args):
        class FakeModel:
            def inference(self, files, **kwargs):
                a = np.linspace(1, 5, 12, dtype=np.float32).reshape(3, 4)
                return SimpleNamespace(depth=np.stack([a for _ in files]),
                                       conf=None, is_metric=False)
        return FakeModel(), {"checkpointSha256": "fixture-checkpoint"}

    def execute(self, args=None, loader=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return da.run(args or self.args(), loader or self.loader)

    def test_zero_limit_means_every_image_and_roundtrips_provenance(self):
        report = self.execute()
        self.assertEqual(len(report["frames"]), 3)
        self.assertEqual(report["selection"], "all-sorted")
        self.assertEqual(report["lichtfeldDepthMode"], "ssi-depth")
        self.assertFalse(report["isMetric"])
        self.assertEqual(report["modelRevision"], da.MODEL_REVISION)
        self.assertEqual(report["codeRevision"], da.CODE_REVISION)
        self.assertFalse(list(self.out.glob(".*.done")))
        for row in report["frames"]:
            self.assertEqual(row["sourceSha256"], da.sha256_file(self.images / row["name"]))
            self.assertEqual((row["width"], row["height"]), (8, 6))
            for key in ["depthPath", "previewPath", "rawDepthPath"]:
                self.assertFalse(Path(row[key]).is_absolute())
                self.assertGreater((self.out / row[key]).stat().st_size, 0)
            self.assertNotIn("confidencePath", row)
        self.assertFalse(list(self.root.glob(".prediction.part-*")))
        self.assertEqual(json.loads((self.out / "report.json").read_text())["frames"], report["frames"])

    def test_frame_limit_and_windowing(self):
        report = self.execute(self.args("--max-frames", "2", "--window-size", "1"))
        self.assertEqual([x["name"] for x in report["frames"]], ["0001.jpg", "0002.jpg"])
        self.assertEqual(len(report["windows"]), 2)
        self.assertEqual([f["windowIndex"] for f in report["frames"]], [0, 1])

    def test_existing_output_never_overwritten(self):
        self.out.mkdir()
        (self.out / "sentinel").write_text("prior good")
        with self.assertRaisesRegex(da.Refusal, "already exists"):
            self.execute()
        self.assertEqual((self.out / "sentinel").read_text(), "prior good")

    def test_failed_model_removes_only_owned_staging(self):
        def fail(_):
            raise RuntimeError("inference failure")
        with self.assertRaises(RuntimeError):
            self.execute(loader=fail)
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.root.glob(".prediction.part-*")))
        self.assertEqual(len(list(self.images.glob("*.jpg"))), 3)

    def test_cancelled_model_never_installs(self):
        def cancel(_):
            raise da.Cancelled(signal.SIGTERM)
        with self.assertRaises(da.Cancelled):
            self.execute(loader=cancel)
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.root.glob(".prediction.part-*")))

    def test_real_process_sigterm_cleans_staging_and_exits_143(self):
        command = [sys.executable, str(FILE), "--images", str(self.images), "--out", str(self.out)]
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            first = json.loads(process.stdout.readline())
            self.assertEqual(first["stage"], "depth")
            process.send_signal(signal.SIGTERM)
            stdout, stderr = process.communicate(timeout=30)
            self.assertEqual(process.returncode, 143, stderr)
            self.assertIn('"status": "cancelled"', stdout)
            self.assertFalse(self.out.exists())
            self.assertFalse(list(self.root.glob(".prediction.part-*")))
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()

    def test_true_confidence_saved_with_score_metadata(self):
        root = self.root / "frame"
        root.mkdir()
        depth = np.arange(1, 49, dtype=np.float32).reshape(6, 8)
        scores = np.linspace(1, 8, 48, dtype=np.float32).reshape(6, 8)
        frame = da.write_frame(root, self.images / "0001.jpg", depth, scores)
        np.testing.assert_array_equal(np.load(root / frame["rawConfidencePath"]), scores)
        self.assertFalse(frame["confidenceEncoding"]["isProbability"])
        self.assertEqual(frame["confidenceEncoding"]["rawMax"], 8)

    def test_insufficient_depth_refused(self):
        def loader(_):
            class Model:
                def inference(self, files, **kwargs):
                    a = np.zeros((6, 8), np.float32)
                    a[0, :2] = [1, 2]
                    return SimpleNamespace(depth=np.stack([a for p in files]), conf=None, is_metric=False)
            return Model(), {}
        with self.assertRaisesRegex(da.Refusal, "insufficient valid"):
            self.execute(loader=loader)
        self.assertFalse(self.out.exists())

    def test_wrong_framecount_refused(self):
        def loader(_):
            class Model:
                def inference(self, files, **kwargs):
                    return SimpleNamespace(depth=[], conf=None, is_metric=False)
            return Model(), {}
        with self.assertRaisesRegex(da.Refusal, "different number"):
            self.execute(loader=loader)
        self.assertFalse(self.out.exists())

    def test_mixed_image_dimensions_refused(self):
        Image.new("RGB", (4, 4)).save(self.images / "different.png")
        with self.assertRaisesRegex(da.Refusal, "mixed image dimensions"):
            self.execute()

    def test_duplicate_stems_refused(self):
        Image.new("RGB", (8, 6)).save(self.images / "0001.png")
        with self.assertRaisesRegex(da.Refusal, "duplicate image stem"):
            da.choose_images(self.images)

    def test_empty_directory_refused(self):
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaisesRegex(da.Refusal, "no JPG"):
            da.choose_images(empty)

    def test_negative_limit_refused(self):
        with self.assertRaisesRegex(da.Refusal, "nonnegative"):
            da.choose_images(self.images, -1)

    def test_source_changed_during_inference_refused(self):
        def loader(_):
            outer = self
            class Model:
                def inference(self, files, **kwargs):
                    Image.new("RGB", (8, 6), "red").save(outer.images / "0001.jpg")
                    a = np.arange(1, 49, dtype=np.float32).reshape(6, 8)
                    return SimpleNamespace(depth=np.stack([a for p in files]), conf=None, is_metric=False)
            return Model(), {}
        with self.assertRaisesRegex(da.Refusal, "changed during inference"):
            self.execute(loader=loader)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
