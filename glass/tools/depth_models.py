"""Reviewed monocular depth model profiles (tools/depth_model_profiles.json) and the checks every
producer applies before loading a checkpoint.

Stdlib only: both the Depth Anything venv and the Depth Pro 2 venv import it.

- A checkpoint loads only from its pinned Hugging Face revision, and only when the file's sha256
  equals the pinned hash (no unpinned or substituted weights).
- Research-only profiles (Depth Pro 2, Apple ML Research Model license) never load without an
  explicit acknowledgement, and every output they produce carries LICENSE_RESEARCH.
- DA3-Metric output becomes metres with focal_px * net / 300 (DA3 README FAQ).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROFILES_FILE = Path(__file__).resolve().with_name("depth_model_profiles.json")
LICENSE_RESEARCH = "apple-amlr-research-only"
DA3_CANONICAL_FOCAL_PX = 300.0


class ProfileRefusal(ValueError):
    pass


def load_registry(path=PROFILES_FILE):
    data = json.loads(Path(path).read_text())
    if data.get("schema") != "arachnid.depth-model-profiles/v1":
        raise ProfileRefusal("unknown depth model profile registry schema")
    return data


REGISTRY = load_registry()
PROFILES = REGISTRY["profiles"]
FOCAL_ESTIMATORS = REGISTRY["focalEstimators"]
RESEARCH_NOTICE = REGISTRY["researchOnlyNotice"]


def profile(model_id, family=None):
    if model_id not in PROFILES:
        raise ProfileRefusal(f"unknown depth model {model_id!r}; choose one of {', '.join(PROFILES)}")
    entry = PROFILES[model_id]
    if family and entry["family"] != family:
        raise ProfileRefusal(f"{model_id} is a {entry['family']} model, not {family}")
    pin = entry["provenance"]
    for key in ("modelRepository", "modelRevision", "checkpointSha256", "license"):
        if not isinstance(pin.get(key), str) or not pin[key]:
            raise ProfileRefusal(f"{model_id} profile is not pinned: missing {key}")
    if len(pin["modelRevision"]) != 40 or len(pin["checkpointSha256"]) != 64:
        raise ProfileRefusal(f"{model_id} profile must pin a full commit and sha256")
    return entry


def models_for(family):
    return {k: (v["provenance"]["modelRepository"], v["provenance"]["modelRevision"])
            for k, v in PROFILES.items() if v["family"] == family}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_checkpoint(path, pin):
    """Refuse a checkpoint whose bytes are not the pinned file; returns its sha256."""
    path = Path(path)
    if not path.is_file():
        raise ProfileRefusal(f"pinned checkpoint missing: {path}")
    expected = pin.get("checkpointSha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ProfileRefusal("refusing an unpinned checkpoint (no sha256 in its profile)")
    actual = sha256_file(path)
    if actual != expected:
        raise ProfileRefusal(f"checkpoint sha256 mismatch for {pin.get('modelRepository')}@{pin.get('modelRevision')}: "
                             f"expected {expected}, got {actual}")
    return actual


def require_research_ack(model_id, acknowledged):
    """Research-only weights never load silently: the caller must pass the user's acknowledgement."""
    entry = PROFILES.get(model_id) or FOCAL_ESTIMATORS.get(model_id)
    if entry and entry.get("researchOnly") and not acknowledged:
        raise ProfileRefusal(f"{model_id} is {RESEARCH_NOTICE}; it needs the workspace's explicit research-use "
                             "acknowledgement (--acknowledge-research-only) before it can run")


def camera_focal(camera, width, height):
    """Pinhole focal lengths (fx, fy) in pixels of a width x height image, from a recorded
    CameraInfo-like dict ({fx,fy[,width,height]} or K). Calibration is never invented."""
    if not isinstance(camera, dict):
        raise ProfileRefusal("no recorded CameraInfo; metric depth needs the camera focal length")
    fx, fy = camera.get("fx"), camera.get("fy")
    k = camera.get("K") or camera.get("k")
    if (fx is None or fy is None) and isinstance(k, list) and len(k) == 9:
        fx = fx if fx is not None else k[0]
        fy = fy if fy is not None else k[4]
    try:
        fx, fy = float(fx), float(fy)
    except (TypeError, ValueError) as exc:
        raise ProfileRefusal("CameraInfo has no usable fx/fy") from exc
    if not (fx > 0 and fy > 0) or fx != fx or fy != fy:
        raise ProfileRefusal("CameraInfo has no usable fx/fy")
    cw, ch = camera.get("width"), camera.get("height")
    sx = width / cw if isinstance(cw, (int, float)) and cw > 0 else 1.0
    sy = height / ch if isinstance(ch, (int, float)) and ch > 0 else 1.0
    return fx * sx, fy * sy


def da3_metric_depth(net_output, focal_px):
    """DA3METRIC-LARGE: metric_depth_m = focal_px * net_output / 300, focal in pixels of the
    network output grid (the DA3 README FAQ; apply_metric_scaling in the DA3 source)."""
    focal_px = float(focal_px)
    if not focal_px > 0:
        raise ProfileRefusal("DA3 metric conversion needs a positive focal length in pixels")
    return net_output * (focal_px / DA3_CANONICAL_FOCAL_PX)


def provenance_fields(model_id):
    """The report fields that must equal the profile (checked again by depth-pipeline.mjs)."""
    entry = profile(model_id)
    return dict(entry["provenance"], model=model_id, isMetric=bool(entry["metric"]),
                units="metres" if entry["metric"] else "relative", researchOnly=bool(entry["researchOnly"]))
