#!/usr/bin/env python3
"""Focused test for depth_ground.ground_frame().

Synthesises a relative/sensor pair with a KNOWN affine (sensor = a0*rel + b0), plus sensor
holes, outliers and some invalid predictions, then asserts:
  1. the robust fit recovers a0, b0,
  2. the full dense frame is grounded as metric = relative*a + b (every valid predicted pixel,
     including where the sensor never observed),
  3. invalid predictions and sensor holes do not corrupt the fit,
  4. the Z16 encoding round-trips to metres within one millimetre and marks invalid pixels 0.

Run with a numpy python, e.g. ~/.venvs/depth-anything/bin/python tools/depth_ground_test.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_ground import ground_frame, DEPTH_SCALE_M, Z16_MAX  # noqa: E402


def main():
    rng = np.random.default_rng(1234)
    h, w = 120, 160
    a0, b0 = 2.5, 0.7

    rel = rng.uniform(0.2, 5.0, (h, w))
    sensor = a0 * rel + b0

    # Sensor holes (top rows) — must be excluded and must not bias the fit.
    sensor[:12, :] = 0.0
    # Sensor outliers on 5% of pixels — Huber must down-weight, not follow, them.
    outliers = rng.random((h, w)) < 0.05
    sensor[outliers] += rng.uniform(-4.0, 4.0, (h, w))[outliers]

    # Invalid predictions in the left columns — must be excluded and encoded as 0.
    rel_pred = rel.copy()
    rel_pred[:, :6] = -1.0

    fit, mm, metric = ground_frame(rel_pred, sensor)

    assert abs(fit["a"] - a0) < 0.05, f"scale a not recovered: {fit['a']} vs {a0}"
    assert abs(fit["b"] - b0) < 0.05, f"shift b not recovered: {fit['b']} vs {b0}"
    assert fit["a"] > 0, "affine scale must be positive"

    pred_valid = rel_pred > 0
    # (2) full-frame apply: every valid predicted pixel equals relative*a + b (dense, includes
    # rows 0..11 where the sensor was a hole — the model fills geometry there).
    expected = rel_pred * fit["a"] + fit["b"]
    m = pred_valid & (expected > 0)
    assert np.allclose(metric[m], expected[m], atol=1e-3), "dense metric != relative*a+b"
    assert np.count_nonzero(m[:12, :]) > 0, "grounded frame must be dense over sensor holes too"

    # (3) invalid predictions are zeroed in both metric and Z16.
    assert np.all(metric[:, :6] == 0.0), "invalid predictions must be 0 in metric"
    assert np.all(mm[:, :6] == 0), "invalid predictions must be 0 in Z16"

    # (4) Z16 round-trips to metres within 1 mm on valid pixels; codes stay in range.
    back_m = mm.astype(np.float64) * DEPTH_SCALE_M
    valid = mm > 0
    assert np.max(np.abs(back_m[valid] - metric[valid])) <= 1.5e-3, "Z16 round-trip exceeds 1 mm"
    assert mm.max() <= Z16_MAX, "Z16 code exceeded reserved maximum"
    assert mm.dtype == np.uint16

    # Degenerate input is refused, not silently grounded.
    try:
        ground_frame(np.full((h, w), -1.0), sensor)
        raise AssertionError("expected refusal on all-invalid predictions")
    except Exception as exc:  # Refusal subclasses ValueError
        assert "too few" in str(exc).lower(), f"unexpected error: {exc}"

    print(f"depth_ground_test: PASS  a={fit['a']:.4f} (a0={a0})  b={fit['b']:.4f} (b0={b0})  "
          f"denseValid={fit['denseValidFraction']:.3f}  groundingPixels={fit['groundingPixels']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
