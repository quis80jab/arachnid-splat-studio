"""Depth Anything node adapters for the larger / metric profiles (model_node_runtime.py dispatch).

- da3-small / da3-base / da3mono-large: model_node_runtime.DepthAnythingAdapter (relative).
- da3metric-large: MetricDA3Adapter, metres = focal_px * net / 300 with the recorded CameraInfo
  focal (request "depth": {"camera": {...}}); refuses without one.
- depthpro2-s/b/l: DepthPro2NodeAdapter (run in ~/.venvs/depthpro2), RESEARCH USE ONLY: refuses
  without request "depth": {"acknowledgeResearchOnly": true}; f_px from CameraInfo when present,
  else the pinned focal estimator; every frame report records the focal source.

Kept in its own module so the shared runtime only gains a dispatch line.
"""
from __future__ import annotations

import os
import time
from types import SimpleNamespace

import numpy as np

import depth_models


def adapter_for(request, base_adapter, depth_product, require, finite_array):
    model_id = request.model_id or "da3-small"
    entry = depth_models.PROFILES.get(model_id)
    require(entry is not None, f"unsupported pinned depth modelId {model_id!r}; choose one of {', '.join(depth_models.PROFILES)}")
    options = getattr(request, "depth", None) or {}
    if entry["family"] == "depthpro2":
        return DepthPro2NodeAdapter(request, options, depth_product, require, finite_array)
    if entry["metric"]:
        return MetricDA3Adapter(request, options, base_adapter, depth_product, require, finite_array)
    return base_adapter(request)


def _metric_product(product, conversion, info):
    """depth_product() labels its report relative; a metric adapter relabels the same arrays."""
    report = product["report"]
    report.update(units="metres", metric=True, focalSource=conversion.get("focalSource") if conversion else None,
                  metricConversion=conversion, license=info.get("license"))
    if info.get("researchOnly"):
        report.update(researchOnly=True, licenseNotice=depth_models.RESEARCH_NOTICE)
    if isinstance(report.get("previewEncoding"), dict):
        report["previewEncoding"]["units"] = "metres"
    return product


class MetricDA3Adapter:
    def __init__(self, request, options, base_adapter, depth_product, require, finite_array):
        import depth_anything_export as depth_runtime

        self.camera = options.get("camera")
        require(isinstance(self.camera, dict), f"{request.model_id} produces metric depth only with the recording's "
                "CameraInfo focal length; this colour topic has no camera_info")
        self.base = base_adapter(request)
        self.depth_runtime, self.depth_product, self.require, self.finite_array = depth_runtime, depth_product, require, finite_array
        pin = depth_models.profile(request.model_id, "da3")
        self.info = dict(self.base.info, units="metres", metric=True, license=pin["provenance"]["license"], researchOnly=False,
                         focalSource="camera_info", metricConversion=pin["metricConversion"])
        self.info["assumptions"] = [a for a in self.info["assumptions"] if "metric calibration" not in a] + [
            "Metric depth = focal_px * net / 300 (DA3 FAQ), focal = mean(fx, fy) of the recorded CameraInfo at the network grid.",
            "No confidence filtering; metric scale is the model's estimate, not measured depth."]

    def predict(self, frame, image):
        model = self.base.model
        prediction = model.inference([str(frame.input)], process_res=self.base.resolution,
                                     process_res_method="upper_bound_resize", infer_gs=False,
                                     use_ray_pose=False, ref_view_strategy="middle", export_dir=None)
        depths = self.finite_array(prediction.depth, "Depth Anything output")
        self.require(depths.ndim == 3 and depths.shape[0] == 1, "Depth Anything returned a different frame count/shape")
        metres, conversion = self.depth_runtime.metric_from_network(self.info["modelId"], depths[0], self.camera)
        confidences = prediction.conf
        if confidences is not None:
            confidences = self.finite_array(confidences, "Depth Anything confidence output")
        product = self.depth_product(metres, image, None if confidences is None else confidences[0])
        product["report"]["windowIndex"] = frame.key
        return _metric_product(product, conversion, self.info)


class DepthPro2NodeAdapter:
    def __init__(self, request, options, depth_product, require, finite_array):
        import depth_pro2_export as dp2

        try:
            depth_models.require_research_ack(request.model_id, options.get("acknowledgeResearchOnly") is True)
        except depth_models.ProfileRefusal as error:
            require(False, str(error))
        require(request.device in ("auto", "cpu", "cuda", "mps"), "Depth Pro 2 does not accept indexed devices")
        self.camera = options.get("camera") if isinstance(options.get("camera"), dict) else None
        os.environ.update(HF_HUB_OFFLINE="1")
        args = SimpleNamespace(model=request.model_id, acknowledge_research_only=True, device=request.device,
                               precision="bf16", threads=2, offline=True)
        self.model, self.transform, runtime = dp2.load_model(args, need_focal_estimator=self.camera is None)
        # imgsz bounds the long side (Depth Pro 2 runs at native resolution otherwise).
        self.max_side = int(request.imgsz) if request.imgsz and request.imgsz >= 128 else 0
        self.depth_product, self.require, self.finite_array, self.dp2 = depth_product, require, finite_array, dp2
        pin = depth_models.profile(request.model_id, "depthpro2")["provenance"]
        self.info = dict(framework="depth-pro-2", task="depth", architecture=request.model_id, classes=[],
                         device=runtime["device"], adapter="depth-pro-2", runtime=runtime, modelId=request.model_id,
                         checkpointSha256=pin["checkpointSha256"], checkpointKey=f"{pin['modelRepository']}@{pin['modelRevision']}",
                         modelRepository=pin["modelRepository"], modelRevision=pin["modelRevision"],
                         codeRevision=pin["codeRevision"], codeRepository=pin["codeRepository"], offline=True,
                         units="metres", metric=True, license=pin["license"], researchOnly=True,
                         licenseNotice=depth_models.RESEARCH_NOTICE,
                         focalSource="camera_info" if self.camera else "depthpro2-focal-estimator",
                         focalEstimator=runtime.get("focalEstimator"), maxSide=self.max_side,
                         assumptions=[depth_models.RESEARCH_NOTICE,
                                      "Pinned, sha256-verified Depth Pro 2 weights, offline cache only.",
                                      "Each node frame is inferred on its own (model.infer); f_px from CameraInfo fx when "
                                      "recorded, else the pinned focal estimator per frame.",
                                      "Infinitely far pixels (sky) are invalid (0)."])

    def predict(self, frame, image):
        import torch

        rgb = np.array(image.convert("RGB"), dtype=np.uint8)
        height, width = rgb.shape[:2]
        scale = 1.0
        if self.max_side and max(width, height) > self.max_side:
            scale = self.max_side / max(width, height)
            from PIL import Image
            rgb = np.array(image.convert("RGB").resize((round(width * scale), round(height * scale)), Image.Resampling.BICUBIC))
        f_px = None
        if self.camera:
            f_px = depth_models.camera_focal(self.camera, rgb.shape[1], rgb.shape[0])[0]
        begin = time.monotonic()
        with torch.inference_mode():
            prediction = self.model.infer(self.transform(rgb), f_px=f_px)
        depth = prediction["depth"]
        self.require(depth is not None, "Depth Pro 2 returned no metric depth (no focal length)")
        depth = depth.float().cpu().numpy()
        used = float(prediction["focallength_px"])
        depth = np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype(np.float32)
        product = self.depth_product(depth, image, None)
        product["report"].update(windowIndex=frame.key, focalPx=used, focalPxAtSource=used / scale,
                                 inferenceSeconds=time.monotonic() - begin)
        conversion = {"focalSource": self.info["focalSource"], "focalPx": used, "grid": [int(rgb.shape[1]), int(rgb.shape[0])]}
        return _metric_product(product, conversion, self.info)
