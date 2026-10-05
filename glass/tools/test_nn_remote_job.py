"""Run-on-max host job helpers that need no rosbags, GPU or network.

PYTHONDONTWRITEBYTECODE=1 ~/.venvs/crackseg/bin/python -B -m pytest -q -p no:cacheprovider tools/test_nn_remote_job.py
"""
import io
import struct
import sys

sys.dont_write_bytecode = True

import numpy as np
from PIL import Image
import pytest

import nn_remote_job as job


def ros1_string(text):
    b = text.encode()
    return struct.pack("<I", len(b)) + b


def ros1_image(width, height, encoding, pixels, step, pad=b""):
    header = struct.pack("<III", 7, 1700000000, 123) + ros1_string("camera")
    return header + struct.pack("<II", height, width) + ros1_string(encoding) + b"\x00" + struct.pack("<I", step) + struct.pack("<I", len(pixels)) + pixels + pad


def test_ros1_image_parse_ignores_writer_padding_and_decodes_like_the_studio():
    # 2x2 BGRA with a 2-byte row pad, plus trailing record padding (iPad writer).
    pixels = bytes([10, 20, 30, 255, 40, 50, 60, 255, 99, 99, 70, 80, 90, 255, 100, 110, 120, 255, 99, 99])
    raw = ros1_image(2, 2, "bgra8", pixels, 10, pad=b"\x00\x00\x00\x00")
    image = job.parse_ros1_image(raw, "sensor_msgs/msg/Image")
    assert (image["width"], image["height"], image["encoding"], image["step"]) == (2, 2, "bgra8", 10)
    pil = job.to_pil(image)
    assert pil.mode == "RGBA" and np.asarray(pil).reshape(-1).tolist() == [30, 20, 10, 255, 60, 50, 40, 255, 90, 80, 70, 255, 120, 110, 100, 255]
    rgb = job.to_pil(job.parse_ros1_image(ros1_image(1, 1, "rgb8", bytes([1, 2, 3]), 3), "sensor_msgs/Image"))
    assert rgb.mode == "RGB" and np.asarray(rgb).reshape(-1).tolist() == [1, 2, 3]
    buf = io.BytesIO(); Image.new("RGB", (3, 2), (5, 6, 7)).save(buf, format="PNG")
    header = struct.pack("<III", 1, 2, 3) + ros1_string("")
    compressed = job.parse_ros1_image(header + ros1_string("png; compressed") + struct.pack("<I", len(buf.getvalue())) + buf.getvalue(), "sensor_msgs/msg/CompressedImage")
    assert compressed["encoding"] == "png" and job.to_pil(compressed).size == (3, 2)
    with pytest.raises(job.JobError, match="truncated"):
        job.parse_ros1_image(ros1_image(2, 2, "bgra8", pixels, 10)[:-5], "sensor_msgs/Image")
    with pytest.raises(job.JobError, match="unsupported image encoding"):
        job.to_pil(dict(width=1, height=1, encoding="16UC1", step=2, data=b"\x00\x00"))


def test_selection_nearest_frame_and_clock_window():
    times = [100, 200, 300, 400, 500, 600]
    assert job.select(times, {"targetNs": "290"}) == ([2], dict(mode="nearest", targetNs="290", gapNs="10"))
    assert job.select(times, {"targetNs": "250"})[0] == [1], "ties keep the earlier frame"
    picked, info = job.select(times, {"startNs": "200", "endNs": "600", "stride": 2, "maxFrames": 0})
    assert picked == [1, 3] and info["windowFrames"] == 4
    assert job.select(times, {"startNs": "0", "endNs": None, "stride": 1, "maxFrames": 2})[0] == [0, 1]
    with pytest.raises(job.JobError, match="no full-res frames"):
        job.select(times, {"startNs": "700", "endNs": None})


def test_status_replace_survives_a_reader_holding_the_file(tmp_path, monkeypatch):
    calls = {"n": 0}
    real = job.os.replace
    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError(5, "Access is denied")  # the Studio's `type` poller has it open
        return real(src, dst)
    monkeypatch.setattr(job.os, "replace", flaky)
    status = job.Status(tmp_path)
    status.update(force=True, stage="running", completed=3, total=9)
    assert '"completed": 3' in (tmp_path / "status.json").read_text()
    calls["n"] = 0
    status._last = 0
    status.update(completed=4)  # an unforced update gives up quietly and never fails the job
    assert not list(tmp_path.glob("*.tmp"))
