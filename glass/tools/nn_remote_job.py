#!/usr/bin/env python3
"""Run-on-max remote job (scanstation2 RTX 2080): full-res scan -> selected frames -> model node runtime.

    <venv>\\Scripts\\python.exe nn_remote_job.py --job Q:\\lfs-ref\\nn\\<runId>\\job.json

The Studio (glass/model-node-remote.mjs) stages this file, the runtime modules, the
weights (cached by sha256) and job.json, launches it detached, polls status.json and
copies `out\\` back. The full-res scan never passes through the Mac: it is fetched
here from a presigned S3 URL (cached by key + size) or was scp'd when no S3 folder
exists. Only results come back: prediction\\ (result.json, per-frame data/preview,
sidecars), inputs.json (exact frame identities), plan.json, provenance.json, and,
for JSON runs (Annotation exports need the source pixels), the extracted frames.

Frame identity matches the Studio's openModelRecording: bag logTime = record time,
publishTime = header.stamp, sequence = header.seq, sourcePayloadSha256 = sha256 of
the serialized message bytes; MCAP uses its own logTime/publishTime/sequence.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

CHUNK = 4 * 1024 * 1024
IMAGE_TYPES = ("sensor_msgs/msg/Image", "sensor_msgs/Image", "sensor_msgs/msg/CompressedImage", "sensor_msgs/CompressedImage")


class JobError(RuntimeError):
    pass


class Status:
    def __init__(self, root):
        self.file = Path(root) / "status.json"
        self.value = dict(stage="starting", state="running", completed=0, total=0, started=time.time())
        self.timings = {}
        self._stage_started = time.time()
        self._last = 0.0

    def stage(self, name, **fields):
        now = time.time()
        previous = self.value.get("stage")
        if previous and previous != name:
            self.timings[previous] = round(self.timings.get(previous, 0) + now - self._stage_started, 3)
        self._stage_started = now
        self.value.update(stage=name, **fields)
        self.write(force=True)

    def update(self, force=False, **fields):
        self.value.update(fields)
        self.write(force)

    def write(self, force=False):
        now = time.time()
        if not force and now - self._last < 0.5:
            return
        self._last = now
        self.value["updated"] = now
        self.value["timings"] = dict(self.timings)
        # The Studio polls this file with `type`; a progress update that meets that reader is
        # skipped (the next one lands), a forced update retries until it is written.
        replace_json(self.file, self.value, attempts=40 if force else 3)


def replace_json(path, value, attempts=40, indent=None):
    """Atomic JSON replace that tolerates a reader holding the file open on Windows."""
    path = Path(path)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=indent))
    for attempt in range(attempts):
        try:
            os.replace(tmp, path)
            return True
        except PermissionError:
            time.sleep(0.05 * (attempt + 1))
    tmp.unlink(missing_ok=True)
    if attempts > 3:
        raise JobError(f"could not replace {path.name}: the file stayed locked")
    return False


def atomic_json(path, value):
    replace_json(path, value, attempts=40, indent=1)


# ----------------------------------------------------------------------------- source

def fetch_source(source, status):
    """Return (path, {bytes, sha256}). URL sources are cached under nn\\scans by key+size."""
    if source["kind"] in ("file", "bundle"):
        path = Path(source["path"])
        if not path.is_file():
            raise JobError(f"staged source is missing: {path}")
        if source.get("sha256"):
            digest = hashlib.sha256()
            with path.open("rb") as f:
                while block := f.read(CHUNK):
                    digest.update(block)
            if digest.hexdigest() != source["sha256"]:
                raise JobError(f"staged source {path.name} fails its sha256")
        return path, dict(bytes=path.stat().st_size, sha256=source.get("sha256"), cached=False)
    cache = Path(source["cache"])
    meta = cache.with_name(cache.name + ".json")
    expected = int(source["bytes"]) if source.get("bytes") else None
    if cache.is_file() and meta.is_file():
        info = json.loads(meta.read_text())
        if info.get("key") == source.get("key") and info.get("bytes") == cache.stat().st_size and (expected is None or expected == info["bytes"]):
            status.stage("downloading", detail="full-res scan already cached on this host", bytesDone=info["bytes"], bytesTotal=info["bytes"])
            return cache, dict(bytes=info["bytes"], sha256=info.get("sha256"), cached=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    part = cache.with_name(cache.name + ".part")
    status.stage("downloading", detail="fetching the full-res scan from S3 on this host", bytesDone=0, bytesTotal=expected or 0)
    digest, done = hashlib.sha256(), 0
    request = urllib.request.Request(source["url"], headers={"User-Agent": "arachnid-studio-nn/1"})
    with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as out:
        total = int(response.headers.get("Content-Length") or expected or 0)
        if expected and total and total != expected:
            raise JobError(f"S3 object size {total} differs from the listed size {expected}")
        while block := response.read(CHUNK):
            out.write(block)
            digest.update(block)
            done += len(block)
            status.update(bytesDone=done, bytesTotal=total)
    if expected and done != expected:
        raise JobError(f"download truncated: {done} of {expected} bytes")
    os.replace(part, cache)
    info = dict(key=source.get("key"), bytes=done, sha256=digest.hexdigest(), fetched=time.time())
    atomic_json(meta, info)
    status.update(force=True, bytesDone=done, bytesTotal=done)
    return cache, dict(bytes=done, sha256=info["sha256"], cached=False)


# ----------------------------------------------------------------------------- recordings

def _norm_type(t):
    return t.replace("/msg/", "/")


class BagSource:
    """ROS1 bag through rosbags: the topic's index gives exact record times without reading data."""

    def __init__(self, path, topic):
        from rosbags.rosbag1 import Reader
        self.reader = Reader(str(path))
        self.reader.open()
        self.connections = [c for c in self.reader.connections if c.topic == topic]
        if not self.connections:
            topics = sorted({c.topic for c in self.reader.connections if _norm_type(c.msgtype) in map(_norm_type, IMAGE_TYPES)})
            raise JobError(f"the full-res scan has no topic {topic}; image topics: {', '.join(topics[:20]) or 'none'}")
        for c in self.connections:
            if _norm_type(c.msgtype) not in map(_norm_type, IMAGE_TYPES):
                raise JobError(f"{topic} carries {c.msgtype}, not an image")
        entries = []
        for c in self.connections:
            for index in self.reader.indexes[c.id]:
                entries.append((int(index.time), int(index.chunk_pos), int(index.offset), c.id))
        entries.sort()
        self.times = [e[0] for e in entries]
        self.by_time = {}
        for ordinal, t in enumerate(self.times):
            self.by_time.setdefault(t, []).append(ordinal)

    def timeline(self):
        return self.times

    def read(self, ordinals):
        """Yield (ordinal, identity, decoded image dict) for the wanted ordinals, in order."""
        wanted = sorted(set(ordinals))
        if not wanted:
            return
        want = set(wanted)
        seen_at = {}
        start, stop = self.times[wanted[0]], self.times[wanted[-1]] + 1
        for connection, timestamp, raw in self.reader.messages(connections=self.connections, start=start, stop=stop):
            t = int(timestamp)
            # duplicate record times: the k-th message read at a time is the k-th ordinal at that time
            k = seen_at.get(t, 0)
            seen_at[t] = k + 1
            at = self.by_time.get(t, [])
            if k >= len(at) or at[k] not in want:
                continue
            ordinal = at[k]
            raw = bytes(raw)
            if len(raw) < 12:
                raise JobError("truncated ROS header")
            identity = dict(sourceOrdinal=ordinal, channelId=connection.id, timestampNs=str(int(timestamp)), logTime=str(int(timestamp)),
                            publishTime=str(int.from_bytes(raw[4:8], "little") * 1_000_000_000 + int.from_bytes(raw[8:12], "little")),
                            sequence=int.from_bytes(raw[0:4], "little"), sourcePayloadSha256=hashlib.sha256(raw).hexdigest())
            yield ordinal, identity, parse_ros1_image(raw, connection.msgtype)

    def close(self):
        self.reader.close()


class McapSource:
    def __init__(self, path, topic):
        from mcap.reader import make_reader
        self.path, self.topic = path, topic
        with open(path, "rb") as f:
            reader = make_reader(f)
            summary = reader.get_summary()
            channels = [c for c in summary.channels.values() if c.topic == topic] if summary else []
            if not channels:
                topics = sorted({c.topic for c in summary.channels.values()}) if summary else []
                raise JobError(f"the full-res scan has no topic {topic}; topics: {', '.join(topics[:20])}")
            self.times = [int(m.log_time) for _, _, m in reader.iter_messages(topics=[topic], log_time_order=True)]

    def timeline(self):
        return self.times

    def read(self, ordinals):
        from mcap.reader import make_reader
        wanted = set(ordinals)
        with open(self.path, "rb") as f:
            reader = make_reader(f)
            for ordinal, (schema, channel, m) in enumerate(reader.iter_messages(topics=[self.topic], log_time_order=True)):
                if ordinal not in wanted:
                    continue
                data = bytes(m.data)
                identity = dict(sourceOrdinal=ordinal, channelId=channel.id, timestampNs=str(m.log_time), logTime=str(m.log_time),
                                publishTime=str(m.publish_time), sequence=int(m.sequence), sourcePayloadSha256=hashlib.sha256(data).hexdigest())
                if channel.message_encoding == "ros1":
                    image = parse_ros1_image(data, schema.name)
                elif channel.message_encoding == "json":
                    payload = json.loads(data)
                    raw = payload.get("data")
                    raw = base64.b64decode(raw) if isinstance(raw, str) else bytes(raw or [])
                    image = dict(width=payload.get("width"), height=payload.get("height"), encoding=payload.get("encoding") or payload.get("format"),
                                 step=payload.get("step"), data=raw)
                else:
                    raise JobError(f"unsupported MCAP message encoding {channel.message_encoding}")
                yield ordinal, identity, image

    def close(self):
        pass


BUNDLE_MAGIC = b"ARFB1\n"


def read_bundle_header(path):
    """Frame bundle written by the Studio (glass/remote-frame-bundle.mjs): magic, u32 LE header length,
    JSON header, then the selected frames' image payloads back to back."""
    with open(path, "rb") as f:
        if f.read(len(BUNDLE_MAGIC)) != BUNDLE_MAGIC:
            raise JobError("frame bundle has the wrong magic")
        (length,) = __import__("struct").unpack("<I", f.read(4))
        if length > 64 * 1024 * 1024:
            raise JobError("frame bundle header is too large")
        header = json.loads(f.read(length))
        base = len(BUNDLE_MAGIC) + 4 + length
    if header.get("schema") != "arachnid.nn-frame-bundle/v1" or not isinstance(header.get("frames"), list) or not header["frames"]:
        raise JobError("frame bundle header is malformed or empty")
    size = Path(path).stat().st_size
    for frame in header["frames"]:
        if frame["offset"] < 0 or base + frame["offset"] + frame["length"] > size:
            raise JobError("frame bundle payload runs past the end of the file")
    return header, base


class BundleSource:
    """Only the selected frames, extracted on the Mac from the local capture with the Studio's own
    decoder (ROS 2 CDR / ROS 1 / Arachnid) and selection, so a slow link carries kilobytes, not the scan."""

    def __init__(self, path, topic):
        self.path = path
        self.header, self.base = read_bundle_header(path)
        if self.header.get("topic") != topic:
            raise JobError(f"frame bundle is for {self.header.get('topic')}, not {topic}")
        self.frames = self.header["frames"]

    def timeline(self):
        return [int(f["logTime"]) for f in self.frames]

    def read(self, ordinals):
        with open(self.path, "rb") as f:
            for index in sorted(set(ordinals)):
                frame = self.frames[index]
                f.seek(self.base + frame["offset"])
                data = f.read(frame["length"])
                if hashlib.sha256(data).hexdigest() != frame["sha256"]:
                    raise JobError(f"frame bundle payload {index} fails its sha256")
                identity = {k: frame[k] for k in ("sourceOrdinal", "channelId", "timestampNs", "logTime", "publishTime", "sequence", "sourcePayloadSha256")}
                image = dict(encoding=frame["encoding"], width=frame.get("width"), height=frame.get("height"), step=frame.get("step"), data=data)
                yield index, identity, image

    def close(self):
        pass


def parse_ros1_image(raw, msgtype):
    """sensor_msgs/Image or CompressedImage straight from ROS1 wire bytes. Trailing bytes after
    the declared fields are ignored (iPad writers pad records; the Studio decoder does the same)."""
    import struct
    pos = 12  # header.seq, header.stamp.secs, header.stamp.nsecs
    (n,) = struct.unpack_from("<I", raw, pos); pos += 4 + n  # header.frame_id
    def string():
        nonlocal pos
        (length,) = struct.unpack_from("<I", raw, pos); pos += 4
        value = raw[pos:pos + length].decode("utf-8", "replace"); pos += length
        return value
    def blob():
        nonlocal pos
        (length,) = struct.unpack_from("<I", raw, pos); pos += 4
        if pos + length > len(raw):
            raise JobError("truncated image payload")
        value = raw[pos:pos + length]; pos += length
        return value
    if _norm_type(msgtype).endswith("CompressedImage"):
        fmt = string()
        return dict(encoding=fmt.split(";")[0].strip().lower() or "jpeg", data=blob())
    height, width = struct.unpack_from("<II", raw, pos); pos += 8
    encoding = string()
    pos += 1  # is_bigendian
    (step,) = struct.unpack_from("<I", raw, pos); pos += 4
    return dict(width=int(width), height=int(height), encoding=encoding, step=int(step), data=blob())


def to_pil(image):
    """Same encodings the Studio's packedImage accepts: rgb8/bgr8/rgba8/bgra8/mono8, jpeg/png."""
    from PIL import Image
    import numpy as np
    encoding = (image.get("encoding") or "").lower()
    data = image["data"]
    if "jpeg" in encoding or "jpg" in encoding or "png" in encoding:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            return im.convert("RGB") if im.mode not in ("RGB", "L", "RGBA") else im.copy()
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(encoding)
    if channels is None:
        raise JobError(f"unsupported image encoding {encoding}")
    w, h = int(image["width"]), int(image["height"])
    row = w * channels
    step = int(image.get("step") or row)
    if step < row or len(data) < step * (h - 1) + row:
        raise JobError("truncated image or invalid row stride")
    a = np.frombuffer(data, dtype=np.uint8, count=step * (h - 1) + row)
    a = np.lib.stride_tricks.as_strided(a, shape=(h, row), strides=(step, 1)).reshape(h, w, channels) if channels > 1 else \
        np.lib.stride_tricks.as_strided(a, shape=(h, w), strides=(step, 1))
    if encoding == "bgr8":
        a = a[..., ::-1]
    elif encoding == "bgra8":
        a = a[..., [2, 1, 0, 3]]
    return Image.fromarray(np.ascontiguousarray(a), {1: "L", 3: "RGB", 4: "RGBA"}[channels])


# ----------------------------------------------------------------------------- selection

def select(times, selection):
    """Ordinals to run, mirroring the Studio: one frame nearest a target clock, or a clock window
    [startNs, endNs) sampled by stride and capped by maxFrames (0 = all)."""
    if not times:
        raise JobError("the topic has no frames in the full-res scan")
    if selection.get("targetNs") is not None:
        target = int(selection["targetNs"])
        best = min(range(len(times)), key=lambda i: (abs(times[i] - target), i))
        return [best], dict(mode="nearest", targetNs=str(target), gapNs=str(times[best] - target))
    start = int(selection.get("startNs") or 0)
    end = selection.get("endNs")
    end = int(end) if end is not None else None
    stride, cap = int(selection.get("stride") or 1), int(selection.get("maxFrames") or 0)
    window = [i for i, t in enumerate(times) if t >= start and (end is None or t < end)]
    picked = [o for k, o in enumerate(window) if k % stride == 0]
    if cap:
        picked = picked[:cap]
    if not picked:
        raise JobError("no full-res frames in the selected time window")
    return picked, dict(mode="window", startNs=str(start), endNs=None if end is None else str(end), stride=stride,
                        maxFrames=cap, windowFrames=len(window))


def open_source(path, topic, kind=None):
    if kind == "bundle":
        return BundleSource(path, topic)
    return McapSource(path, topic) if str(path).lower().endswith(".mcap") else BagSource(path, topic)


# ----------------------------------------------------------------------------- provenance

def gpu_provenance():
    info = dict(host=platform.node(), python=platform.python_version(), platform=platform.platform(), venv=sys.prefix)
    try:
        import torch
        info.update(torch=torch.__version__, cudaRuntime=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                    cudaAvailable=bool(torch.cuda.is_available()))
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info.update(gpu=torch.cuda.get_device_name(0), computeCapability=f"{p.major}.{p.minor}", gpuMemoryMiB=int(p.total_memory // 1048576))
    except Exception as error:  # the runtime itself will refuse if torch is unusable
        info["torchError"] = str(error)[:300]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
        name, driver = [s.strip() for s in out.stdout.strip().splitlines()[0].split(",")]
        info.update(nvidiaSmiGpu=name, driver=driver)
    except Exception as error:
        info["driverError"] = str(error)[:200]
    for package in ("ultralytics", "transformers", "rfdetr", "numpy", "Pillow", "rosbags", "mcap", "huggingface-hub", "safetensors", "opencv-python", "einops", "omegaconf", "e3nn"):
        try:
            import importlib.metadata as metadata
            info.setdefault("packages", {})[package] = metadata.version(package)
        except Exception:
            pass
    return info


# ----------------------------------------------------------------------------- Depth Anything 3

def prepare_depth_anything(spec, root, status):
    """Unpack the staged, manifest-attested DA3 source tree once per tarball sha256, verify it, and
    point the pinned loader at it and at the staged checkpoint (sha256-checked again by the loader)."""
    if not spec:
        return None
    import tarfile
    tar = Path(spec["sourceTar"])
    tree = tar.parent / "tree"
    ready = tar.parent / "READY"
    if not ready.is_file():
        status.update(force=True, detail="unpacking the pinned Depth Anything 3 source")
        digest = hashlib.sha256(tar.read_bytes()).hexdigest()
        if digest != spec["sourceSha256"]:
            raise JobError(f"staged DA3 source tarball sha256 {digest[:12]} differs from {spec['sourceSha256'][:12]}")
        scratch = tar.parent / f"tree.{os.getpid()}.tmp"
        shutil.rmtree(scratch, ignore_errors=True)
        with tarfile.open(tar) as archive:
            archive.extractall(scratch, filter="data")
        shutil.rmtree(tree, ignore_errors=True)
        os.replace(scratch, tree)
        import depth_anything_export as da3
        da3.verify_source(tree)
        replace_json(ready, dict(sha256=digest, codeRevision=da3.CODE_REVISION, unpacked=time.time()))
    import depth_anything_export as da3
    da3.verify_source(tree)  # every run: the cached tree still matches the pinned manifest
    checkpoint = Path(spec["checkpoint"])
    os.environ.update(DEPTH_ANYTHING_REPO=str(tree), DEPTH_ANYTHING_SNAPSHOT=str(checkpoint.parent),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return dict(sourceTree=str(tree), sourceSha256=spec["sourceSha256"], codeRevision=da3.CODE_REVISION,
                checkpoint=str(checkpoint), checkpointSha256=spec.get("checkpointSha256"))


# ----------------------------------------------------------------------------- main

def run_job(job_file):
    job = json.loads(Path(job_file).read_text())
    root = Path(job_file).resolve().parent
    status = Status(root)
    out = root / "out"
    inputs_dir = root / "inputs"
    out.mkdir(exist_ok=True)
    inputs_dir.mkdir(exist_ok=True)
    started = time.time()
    source_path, source_info = fetch_source(job["source"], status)
    bundled = job["source"]["kind"] == "bundle"
    status.stage("indexing", detail="reading the frame bundle" if bundled else "reading the topic index of the full-res scan")
    recording = open_source(source_path, job["topic"], job["source"]["kind"])
    try:
        times = recording.timeline()
        if bundled:
            # The Studio already selected these frames on the Mac (same window/stride/maxFrames rules).
            ordinals = list(range(len(times)))
            selection = dict(recording.header.get("selection") or {}, mode="bundle")
            total_frames = int(recording.header.get("totalFrames") or len(times))
            planned = [dict(sourceOrdinal=f["sourceOrdinal"], logTime=str(f["logTime"])) for f in recording.frames]
        else:
            ordinals, selection = select(times, job["selection"])
            total_frames = len(times)
            planned = [dict(sourceOrdinal=o, logTime=str(times[o])) for o in ordinals]
        plan = dict(schema="arachnid.nn-remote-plan/v1", topic=job["topic"], totalFrames=total_frames, selection=selection, frames=planned)
        atomic_json(root / "plan.json", plan)
        status.stage("extracting", completed=0, total=len(ordinals), detail=f"decoding {len(ordinals)} {'bundled' if bundled else 'full-res'} frames")
        frames, order = [], {o: k for k, o in enumerate(ordinals)}
        for ordinal, identity, image in recording.read(ordinals):
            key = f"{order[ordinal] + 1:06d}"
            picture = to_pil(image)
            path = inputs_dir / f"{key}.png"
            picture.save(path, format="PNG", compress_level=1)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            frames.append(dict(identity, key=key, input=f"inputs/{key}.png", width=picture.width, height=picture.height, sha256=digest))
            status.update(completed=len(frames))
        frames.sort(key=lambda f: f["key"])
        if len(frames) != len(ordinals):
            raise JobError(f"decoded {len(frames)} of {len(ordinals)} selected frames")
    finally:
        recording.close()
    depth = prepare_depth_anything(job.get("depthAnything"), root, status)
    import model_node_runtime as runtime
    request = dict(job["request"], frames=[dict(key=f["key"], input=str(root / f["input"])) for f in frames], outDir=str(out / "prediction"))
    status.stage("running", completed=0, total=len(frames), detail="loading the model on the RTX 2080")
    tiling = (job["request"].get("tiling") or {}).get("grid")

    def emit(stage, **fields):
        if stage in ("inference", "progress"):
            status.update(completed=int(fields.get("completed", 0)), total=int(fields.get("total", len(frames))), key=fields.get("key"),
                          detail="inference on the RTX 2080" + (f" · {tiling[0]}×{tiling[1]} tiles" if tiling else ""))
        elif stage == "model":
            status.update(force=True, detail="loading the model on the RTX 2080")
    runtime.run(request, emit=emit)
    status.stage("packaging", completed=len(frames), total=len(frames), detail="sealing results")
    if job.get("returnInputs"):
        shutil.copytree(inputs_dir, out / "inputs")
    atomic_json(out / "inputs.json", dict(schema="arachnid.nn-remote-inputs/v1", topic=job["topic"], totalFrames=total_frames, selection=selection, frames=frames,
                                          returnedInputs=bool(job.get("returnInputs"))))
    shutil.copy(root / "plan.json", out / "plan.json")
    provenance = dict(schema="arachnid.nn-remote-provenance/v1", runId=job["runId"], target="rtx2080", runtime=gpu_provenance(),
                      source=dict(key=job["source"].get("key"), name=job["source"].get("name"), kind=job["source"]["kind"], **source_info),
                      tiling=job["request"].get("tiling"), seconds=round(time.time() - started, 3),
                      **({"depthAnything": depth} if depth else {}))
    status.stage("done", state="done", completed=len(frames), total=len(frames), detail="results ready")
    provenance["timings"] = dict(status.timings)
    atomic_json(out / "provenance.json", provenance)
    shutil.copy(root / "status.json", out / "status.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    args = parser.parse_args(argv)
    root = Path(args.job).resolve().parent
    try:
        run_job(args.job)
        return 0
    except Exception as error:
        status = root / "status.json"
        try:
            value = json.loads(status.read_text()) if status.is_file() else {}
        except Exception:
            value = {}
        value.update(state="failed", error=f"{type(error).__name__}: {str(error)[:2000]}", trace=traceback.format_exc()[-3000:], updated=time.time())
        status.write_text(json.dumps(value))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
