#!/usr/bin/env python3
"""Pure-part tests for segment_run.py and model_probe.py.

Neither torch nor ultralytics is imported: everything under test here is the
argv contract, the frame selection, the tiling geometry, the totals maths, and
the checkpoint classification — the parts that decide what a run *means*.

    python3 tools/test_segment_run.py
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import model_probe  # noqa: E402
import segment_run  # noqa: E402


class ArgvContract(unittest.TestCase):
    def test_paths_are_absolute_and_images_defaults_under_the_site(self):
        args = segment_run.parse_args(["--site", "site", "--weights", "w.pt", "--out", "site/seg"])
        self.assertTrue(os.path.isabs(args.site))
        self.assertEqual(args.images, os.path.join(args.site, "images"))
        self.assertEqual(args.conf, 0.25)
        self.assertEqual(args.stride, 1)

    def test_an_explicit_images_dir_wins(self):
        args = segment_run.parse_args(
            ["--site", "/s", "--weights", "/w.pt", "--out", "/s/seg", "--images", "/other/frames"]
        )
        self.assertEqual(args.images, "/other/frames")

    def test_out_of_range_knobs_are_refused_rather_than_clamped(self):
        for bad in (["--conf", "0"], ["--conf", "1.5"], ["--stride", "0"], ["--tile", "-1"], ["--tile-overlap", "1"]):
            with self.subTest(bad=bad):
                with self.assertRaises(SystemExit):
                    segment_run.parse_args(["--site", "/s", "--weights", "/w.pt", "--out", "/o"] + bad)


class FrameSelection(unittest.TestCase):
    def test_listing_takes_images_only_and_is_not_recursive(self):
        here = os.path.dirname(os.path.abspath(__file__))
        # The tools directory holds no images, so this is the honest empty case.
        self.assertEqual(segment_run.list_frames(here), [])
        self.assertEqual(segment_run.list_frames("/definitely/not/here"), [])

    def test_stride_picks_every_nth_frame_and_numbers_the_outputs_from_zero(self):
        names = [f"{index:04d}.jpg" for index in range(1, 11)]
        picked = segment_run.select_frames(names, stride=3)
        self.assertEqual(picked, [(0, "0001.jpg"), (1, "0004.jpg"), (2, "0007.jpg"), (3, "0010.jpg")])

    def test_max_frames_caps_after_the_stride_not_before(self):
        names = [f"{index:04d}.jpg" for index in range(1, 101)]
        picked = segment_run.select_frames(names, stride=24, max_frames=3)
        self.assertEqual([name for _, name in picked], ["0001.jpg", "0025.jpg", "0049.jpg"])

    def test_stride_zero_is_treated_as_one_rather_than_dividing_by_zero(self):
        self.assertEqual(len(segment_run.select_frames(["a.jpg", "b.jpg"], stride=0)), 2)


class Tiling(unittest.TestCase):
    def test_no_tile_is_one_window_over_the_whole_frame(self):
        self.assertEqual(segment_run.tile_windows(1280, 720, 0), [(0, 0, 1280, 720)])

    def test_a_tile_larger_than_the_frame_is_still_one_window(self):
        self.assertEqual(segment_run.tile_windows(640, 480, 1024), [(0, 0, 640, 480)])

    def test_windows_cover_the_frame_including_the_right_and_bottom_edges(self):
        windows = segment_run.tile_windows(1000, 600, 512, overlap=0.2)
        self.assertTrue(all(x1 <= 1000 and y1 <= 600 for _, _, x1, y1 in windows))
        self.assertEqual(max(x1 for _, _, x1, _ in windows), 1000)
        self.assertEqual(max(y1 for _, _, _, y1 in windows), 600)

    def test_overlap_shortens_the_step(self):
        tight = segment_run.tile_windows(2000, 512, 512, overlap=0.5)
        loose = segment_run.tile_windows(2000, 512, 512, overlap=0.0)
        self.assertGreater(len(tight), len(loose))


class Totals(unittest.TestCase):
    RECORDS = [
        {"instances": 0, "pixel_fraction": 0.0, "max_conf": None, "by_class": {}},
        {"instances": 2, "pixel_fraction": 0.004, "max_conf": 0.42, "by_class": {"crack": 2}},
        {"instances": 1, "pixel_fraction": 0.002, "max_conf": 0.61, "by_class": {"crack": 1}},
    ]

    def test_totals_count_frames_instances_and_the_frames_that_had_any(self):
        totals = segment_run.summarize(self.RECORDS, seconds=1.5)
        self.assertEqual(totals["frames"], 3)
        self.assertEqual(totals["instances"], 3)
        self.assertEqual(totals["frames_with_detections"], 2)
        self.assertEqual(totals["by_class"], {"crack": 3})
        self.assertEqual(totals["max_conf"], 0.61)
        self.assertEqual(totals["pixel_fraction_max"], 0.004)
        self.assertEqual(totals["ms_per_frame"], 500.0)

    def test_a_run_that_found_nothing_reports_zeros_not_nulls(self):
        totals = segment_run.summarize(
            [{"instances": 0, "pixel_fraction": 0.0, "max_conf": None, "by_class": {}}], seconds=1.0
        )
        self.assertEqual(totals["instances"], 0)
        self.assertEqual(totals["pixel_fraction_mean"], 0.0)
        self.assertIsNone(totals["max_conf"])

    def test_no_frames_at_all_does_not_divide_by_zero(self):
        totals = segment_run.summarize([], seconds=0.0)
        self.assertEqual(totals["frames"], 0)
        self.assertIsNone(totals["ms_per_frame"])

    def test_summary_paths_are_relative_to_the_site(self):
        self.assertEqual(segment_run.relative_to("/site", "/site/seg/masks/0000.png"), "seg/masks/0000.png")


class ProbeClassification(unittest.TestCase):
    def test_non_pt_formats_are_named_and_refused_rather_than_guessed(self):
        self.assertIsNone(model_probe.unsupported_extension_reason(".pt"))
        self.assertIn("ONNX", model_probe.unsupported_extension_reason(".onnx"))
        self.assertIn("Core ML", model_probe.unsupported_extension_reason(".mlpackage"))
        self.assertIn("unknown weights format", model_probe.unsupported_extension_reason(".bin"))

    def test_extension_reading_handles_bundle_directories_and_trailing_slashes(self):
        self.assertEqual(model_probe.extension_of("/m/Bundle.mlpackage/"), ".mlpackage")
        self.assertEqual(model_probe.extension_of("/m/best.PT"), ".pt")

    def test_segformer_weights_are_identified_by_their_own_keys(self):
        framework, reason = model_probe.classify_state_dict(
            ["segformer.stages.0.patch_embeddings.proj.weight", "decode_head.classifier.bias"]
        )
        self.assertEqual(framework, "transformers")
        self.assertIn("SegFormer", reason)

    def test_an_unrecognised_state_dict_still_gets_a_reason(self):
        framework, reason = model_probe.classify_state_dict(["layer1.weight", "layer1.bias"])
        self.assertEqual(framework, "torch")
        self.assertIn("no ultralytics metadata", reason)

    def test_checkpoint_metadata_is_read_from_the_file_not_invented(self):
        meta = model_probe.checkpoint_metadata(
            {
                "id2label": {0: "background", 1: "rust"},
                "num_classes": 2,
                "config": {"model_name": "nvidia/mit-b2", "image_size": 512},
            }
        )
        self.assertEqual(meta["classes"], ["background", "rust"])
        self.assertEqual(meta["nclasses"], 2)
        self.assertEqual(meta["imgsz"], 512)
        self.assertEqual(meta["architecture"], "nvidia/mit-b2")
        self.assertEqual(model_probe.checkpoint_metadata({}), {})

    def test_the_state_dict_is_found_whatever_the_author_called_it(self):
        self.assertEqual(model_probe.state_dict_of({"model_state_dict": {"a": 1}}), {"a": 1})
        self.assertEqual(model_probe.state_dict_of({"state_dict": {"b": 2}}), {"b": 2})
        self.assertEqual(model_probe.state_dict_of({"c": 3}), {"c": 3})

    def test_class_maps_are_ordered_by_index(self):
        self.assertEqual(model_probe.normalize_names({1: "b", 0: "a", 2: "c"}), ["a", "b", "c"])
        self.assertEqual(model_probe.normalize_names(["x", "y"]), ["x", "y"])
        self.assertIsNone(model_probe.normalize_names(None))

    def test_first_int_ignores_zeros_bools_and_takes_a_pair_s_first_entry(self):
        self.assertEqual(model_probe.first_int(0, None, True, 640), 640)
        self.assertEqual(model_probe.first_int([768, 768]), 768)
        self.assertIsNone(model_probe.first_int(0, None, False))

    def test_a_file_that_is_not_there_is_reported_not_crashed_on(self):
        card = model_probe.probe("/definitely/not/here.pt")
        self.assertFalse(card["ok"])
        self.assertFalse(card["supported"])
        self.assertIn("not on disk", card["reason"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
