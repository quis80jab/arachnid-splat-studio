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


# ----------------------------------------------------------------------------- frame bundles + DA3 source

def bundle_bytes(frames, payloads, topic="/cam", total=10):
    """Same layout as glass/remote-frame-bundle.mjs packFrameBundle."""
    import hashlib
    import json
    rows, offset = [], 0
    for frame, data in zip(frames, payloads):
        rows.append(dict(frame, offset=offset, length=len(data), sha256=hashlib.sha256(data).hexdigest()))
        offset += len(data)
    header = json.dumps(dict(schema="arachnid.nn-frame-bundle/v1", topic=topic, totalFrames=total,
                             selection=dict(mode="window", stride=2, windowFrames=4), frames=rows)).encode()
    return b"ARFB1\n" + struct.pack("<I", len(header)) + header + b"".join(payloads)


def jpeg(colour):
    out = io.BytesIO()
    Image.new("RGB", (4, 2), colour).save(out, format="JPEG", quality=95)
    return out.getvalue()


def identity(ordinal):
    return dict(sourceOrdinal=ordinal, channelId=5, timestampNs=str(100 + ordinal), logTime=str(100 + ordinal),
                publishTime=str(99 + ordinal), sequence=ordinal, sourcePayloadSha256="e" * 64)


def test_bundle_source_yields_original_identities_and_decodes_jpeg_and_raw(tmp_path):
    raw = bytes([1, 2, 3, 4, 5, 6, 0, 0])  # 2x1 rgb8 with a 2-byte row pad
    path = tmp_path / "frames.arfb"
    path.write_bytes(bundle_bytes([dict(identity(4), encoding="jpeg"), dict(identity(6), encoding="rgb8", width=2, height=1, step=8)],
                                  [jpeg((200, 10, 10)), raw]))
    source = job.open_source(path, "/cam", "bundle")
    assert source.timeline() == [104, 106]
    rows = list(source.read([0, 1]))
    assert [r[1]["sourceOrdinal"] for r in rows] == [4, 6]
    assert rows[0][1]["publishTime"] == "103"
    assert job.to_pil(rows[0][2]).size == (4, 2)
    assert np.asarray(job.to_pil(rows[1][2])).tolist() == [[[1, 2, 3], [4, 5, 6]]]
    with pytest.raises(job.JobError, match="not /other"):
        job.BundleSource(path, "/other")


def test_bundle_source_refuses_a_tampered_payload(tmp_path):
    data = bytearray(bundle_bytes([dict(identity(1), encoding="jpeg")], [jpeg((1, 2, 3))]))
    data[-3] ^= 0xFF
    path = tmp_path / "bad.arfb"
    path.write_bytes(bytes(data))
    with pytest.raises(job.JobError, match="sha256"):
        list(job.BundleSource(path, "/cam").read([0]))
    (tmp_path / "magic.arfb").write_bytes(b"NOPE!!" + bytes(data[6:]))
    with pytest.raises(job.JobError, match="magic"):
        job.BundleSource(tmp_path / "magic.arfb", "/cam")


def test_staged_source_is_hash_checked(tmp_path):
    import hashlib
    path = tmp_path / "frames.arfb"
    path.write_bytes(b"abc")
    status = job.Status(tmp_path)
    got, info = job.fetch_source(dict(kind="bundle", path=str(path), sha256=hashlib.sha256(b"abc").hexdigest()), status)
    assert got == path and info["bytes"] == 3
    with pytest.raises(job.JobError, match="fails its sha256"):
        job.fetch_source(dict(kind="bundle", path=str(path), sha256="0" * 64), status)


def test_prepare_depth_anything_unpacks_once_verifies_the_manifest_and_points_the_loader(tmp_path, monkeypatch):
    import hashlib
    import json
    import tarfile
    import depth_anything_export as da3
    files = {"src/depth_anything_3/__init__.py": b"", "src/depth_anything_3/api.py": b"X = 1\n"}
    manifest = dict(schema="arachnid.da3-source/v1", codeRevision=da3.CODE_REVISION, files={k: hashlib.sha256(v).hexdigest() for k, v in files.items()})
    cache = tmp_path / "da3" / "src" / "s"
    cache.mkdir(parents=True)
    tar_path = cache / "da3-src.tar"
    with tarfile.open(tar_path, "w") as archive:
        for name, data in [*files.items(), (da3.SOURCE_MANIFEST, json.dumps(manifest).encode())]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    digest = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    checkpoint = tmp_path / "models" / ("a" * 64) / "model.safetensors"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"w")
    for key in ("DEPTH_ANYTHING_REPO", "DEPTH_ANYTHING_SNAPSHOT"):
        monkeypatch.delenv(key, raising=False)
    spec = dict(sourceTar=str(tar_path), sourceSha256=digest, checkpoint=str(checkpoint), checkpointSha256="a" * 64)
    info = job.prepare_depth_anything(spec, tmp_path, job.Status(tmp_path))
    tree = cache / "tree"
    assert info["sourceTree"] == str(tree) and (cache / "READY").is_file()
    assert job.os.environ["DEPTH_ANYTHING_REPO"] == str(tree)
    assert job.os.environ["DEPTH_ANYTHING_SNAPSHOT"] == str(checkpoint.parent)
    assert da3.resolve_checkpoint("da3-small", True) == checkpoint.parent
    # A cached tree that no longer matches the pinned manifest is refused on the next run.
    (tree / "src/depth_anything_3/api.py").write_bytes(b"X = 2\n")
    with pytest.raises(da3.Refusal, match="differs from the pinned revision"):
        job.prepare_depth_anything(spec, tmp_path, job.Status(tmp_path))
    (tree / "src/depth_anything_3/api.py").write_bytes(b"X = 1\n")
    (tree / "src/depth_anything_3/extra.py").write_bytes(b"")
    with pytest.raises(da3.Refusal, match="unlisted module"):
        job.prepare_depth_anything(spec, tmp_path, job.Status(tmp_path))
    # A tarball that is not the staged one is refused before unpacking.
    (cache / "READY").unlink()
    with pytest.raises(job.JobError, match="tarball sha256"):
        job.prepare_depth_anything(dict(spec, sourceSha256="0" * 64), tmp_path, job.Status(tmp_path))
