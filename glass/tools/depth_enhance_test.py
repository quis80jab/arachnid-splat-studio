#!/usr/bin/env python3
"""Focused tests for the Depth Enhance blend in depth_ground.py (enhance_blend + ground_frame).

Depth Enhance fuses SENSOR metric depth with the grounded Depth-Anything depth:
  * sensor-valid pixels: lerp(sensor, grounded, aggression)
      aggression 0 -> sensor kept exactly (model only fills holes)
      aggression 1 -> grounded model everywhere
  * sensor holes: grounded model depth (hole fill)
  * output is at the prediction / colour resolution (same shape as the registered sensor frame).

Run with a numpy python:
  ~/.venvs/depth-anything/bin/python tools/depth_enhance_test.py
  python3 -m pytest tools/depth_enhance_test.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_depth import Refusal  # noqa: E402
from depth_ground import DEPTH_SCALE_M, check_aggression, enhance_blend, ground_frame  # noqa: E402


def synthetic(h=96, w=128, seed=7):
    rng = np.random.default_rng(seed)
    a0, b0 = 1.8, 0.4
    rel = rng.uniform(0.3, 4.0, (h, w))
    truth = a0 * rel + b0
    sensor = truth + rng.normal(0, 0.01, (h, w))   # mm-level sensor noise
    sensor[: h // 4, :] = 0.0                       # a band of sensor holes
    sensor[:, -5:] = np.nan                         # non-finite holes too
    return rel, sensor, truth


def test_aggression_zero_keeps_sensor_and_fills_holes():
    rel, sensor, truth = synthetic()
    fit, mm, metric = ground_frame(rel, sensor, aggression=0.0)
    valid = np.isfinite(sensor) & (sensor > 0)
    # Sensor-valid pixels are the sensor value (float32 output precision).
    assert np.allclose(metric[valid], sensor[valid], atol=1e-5), "aggression 0 must keep sensor depth"
    holes = ~valid
    assert np.all(metric[holes] > 0), "every sensor hole must be filled by the grounded model"
    # Hole fill is the grounded model, i.e. close to the true metric surface.
    assert np.allclose(metric[holes], truth[holes], atol=0.05), "hole fill must be grounded metric depth"
    assert fit["enhance"]["aggression"] == 0.0
    assert fit["enhance"]["holeFilledPixels"] == int(np.count_nonzero(holes))
    assert mm.shape == rel.shape and mm.dtype == np.uint16, "output is Z16 at prediction/colour resolution"


def test_aggression_one_trusts_model_everywhere():
    rel, sensor, _truth = synthetic()
    _fit, _mm, plain = ground_frame(rel, sensor)                  # original grounding
    _fit, _mm, full = ground_frame(rel, sensor, aggression=1.0)
    assert np.allclose(full, plain, atol=1e-6), "aggression 1 equals plain grounding where the model is valid"


def test_aggression_half_is_linear_between_sensor_and_model():
    rel, sensor, _truth = synthetic()
    _f, _m, plain = ground_frame(rel, sensor)
    _f, _m, half = ground_frame(rel, sensor, aggression=0.5)
    valid = np.isfinite(sensor) & (sensor > 0)
    expected = sensor[valid] + (plain[valid] - sensor[valid]) * 0.5
    assert np.allclose(half[valid], expected, atol=1e-5)


def test_blend_keeps_sensor_where_model_invalid_and_zeroes_double_holes():
    grounded = np.array([[2.0, 0.0, np.nan], [3.0, 0.0, 4.0]])
    sensor = np.array([[1.0, 1.5, 0.0], [0.0, 0.0, 5.0]])
    out, stats = enhance_blend(grounded, sensor, 0.25)
    assert out[0, 0] == 1.0 + (2.0 - 1.0) * 0.25          # both valid -> lerp
    assert out[0, 1] == 1.5                               # model invalid -> sensor kept
    assert out[0, 2] == 0.0                               # both invalid -> 0 (no invention)
    assert out[1, 0] == 3.0                               # sensor hole -> model fill
    assert out[1, 1] == 0.0
    assert out[1, 2] == 5.0 + (4.0 - 5.0) * 0.25
    assert stats["holeFilledPixels"] == 1


def test_z16_round_trip_and_refusals():
    rel, sensor, _truth = synthetic()
    _fit, mm, metric = ground_frame(rel, sensor, aggression=0.3)
    keep = metric > 0
    assert np.all(np.abs(mm[keep] * DEPTH_SCALE_M - metric[keep]) <= 0.0006)
    assert np.all(mm[~keep] == 0)
    for bad in (-0.1, 1.5, float("nan"), "x"):
        try:
            check_aggression(bad)
        except Refusal:
            continue
        raise AssertionError(f"aggression {bad!r} must be refused")
    assert check_aggression(None) is None


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
    print(f"depth_enhance_test: PASS  {len(tests)} tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
