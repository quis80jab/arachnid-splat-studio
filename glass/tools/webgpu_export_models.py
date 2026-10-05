#!/usr/bin/env python3
"""Export the Studio's depth + segmentation models to ONNX for in-browser WebGPU inference
(glass/webgpu/compute-worker.js via onnxruntime-web). Outputs go to --out (NOT git); upload them to
the model bucket and list them in glass/webgpu/models.json (bytes + sha256 printed here).

Each export is checked against the source network on the same random input (max |diff| printed).

  # CrackSeg YOLOv8n-seg (Ultralytics checkpoint) — crackseg venv
  ~/.venvs/crackseg/bin/python webgpu_export_models.py yolo --weights CrackSeg-YoloV8n-best.pt --out DIR
  # SegFormer (state dict recognised by segmentation_runtime.load_segformer) — crackseg venv
  ~/.venvs/crackseg/bin/python webgpu_export_models.py segformer --weights segformer_best_weights.pt --out DIR
  # Depth Anything 3 Small (pinned DA3 checkout + cached checkpoint) — depth-anything venv (+ onnx on PYTHONPATH)
  ~/.venvs/depth-anything/bin/python webgpu_export_models.py da3 --out DIR --size 280x504 --size 378x504
  # RF-DETR Seg (rfdetr training checkpoint, strict tensors via model_node_runtime.RfdetrAdapter) — rfdetr venv
  ~/.venvs/rfdetr/bin/python webgpu_export_models.py rfdetr --weights checkpoint_best_total.pth --out DIR [--imgsz 768]
  # optional fp16 weights (fp32 I/O) for any .onnx — needs onnxconverter-common
  python webgpu_export_models.py fp16 --onnx DIR/model.onnx

Known limits: DA3's rope uses torch.cartesian_prod (no ONNX op) — replaced here by an equivalent
meshgrid at export time, DA3 source untouched. DA3 fp16 conversion currently breaks a Cast node
type (onnxconverter-common); ship DA3 fp32. Ultralytics' .pt runtime letterboxes 16:9 frames to
384x640 (rect); export that size to reproduce its detections exactly, 640x640 for square letterbox.
"""
import argparse, hashlib, json, shutil, sys, tempfile
from pathlib import Path

TOOLS = Path(__file__).resolve().parent


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def report(path, **extra):
    print(json.dumps(dict(file=str(path), bytes=Path(path).stat().st_size, sha256=sha256(path), **extra)))


def export_yolo(a):
    from ultralytics import YOLO
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for size in a.imgsz:
        h, w = (int(v) for v in size.split('x'))
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / Path(a.weights).name
            shutil.copy(a.weights, src)  # ultralytics writes next to the weights; never touch the registry copy
            produced = Path(YOLO(str(src)).export(format='onnx', imgsz=[h, w], opset=17, dynamic=False, simplify=False))
            target = out / f"{Path(a.weights).stem}-{h}x{w}.onnx"
            shutil.move(produced, target)
        report(target, model='yolo-seg', input=[h, w])


def export_segformer(a):
    import numpy as np, torch, onnxruntime as ort
    sys.path.insert(0, str(TOOLS))
    import segmentation_runtime as seg
    model, info = seg.load_segformer(*seg.read_candidate(a.weights), device='cpu', smoke_size=a.size)

    class Wrap(torch.nn.Module):
        def __init__(s, m): super().__init__(); s.m = m
        def forward(s, x): return s.m(pixel_values=x).logits
    wm = Wrap(model).eval(); x = torch.randn(1, 3, a.size, a.size)
    with torch.inference_mode(): ref = wm(x).numpy()
    target = Path(a.out) / f"segformer-{info['architecture'].split('MiT-')[-1]}-{a.size}.onnx"
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(wm, (x,), str(target), input_names=['pixel_values'], output_names=['logits'], opset_version=17, dynamo=False)
    got = ort.InferenceSession(str(target)).run(None, {'pixel_values': x.numpy()})[0]
    report(target, model='segformer', classes=info['classes'], logits=list(got.shape), maxAbsDiff=float(np.abs(got - ref).max()))


def export_da3(a):
    import numpy as np, torch
    repo = Path(a.repo).expanduser()
    sys.path.insert(0, str(repo / 'src'))

    def cartesian_prod(p, q):  # ONNX has no cartesian_prod; identical values via meshgrid
        yy, xx = torch.meshgrid(p, q, indexing='ij')
        return torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1)
    torch.cartesian_prod = cartesian_prod
    from safetensors.torch import load_model as load_st
    from depth_anything_3.cfg import create_object, load_config
    from depth_anything_3.registry import MODEL_REGISTRY
    from huggingface_hub import snapshot_download
    import onnxruntime as ort
    snap = Path(snapshot_download('depth-anything/DA3-SMALL', revision='e08cab65ca0ec38e7826075418411ab90cab4da3',
                                  local_files_only=True, allow_patterns=['config.json', 'model.safetensors']))
    net = create_object(load_config(MODEL_REGISTRY['da3-small']))
    holder = torch.nn.Module(); holder.model = net
    load_st(holder, str(snap / 'model.safetensors'), strict=True, device='cpu')
    net.eval()
    for size in a.size:
        H, W = (int(v) for v in size.split('x'))
        if H % 14 or W % 14:
            raise SystemExit(f'DA3 input {size} must be divisible by 14')

        class Wrap(torch.nn.Module):
            def __init__(s, m): super().__init__(); s.m = m
            def forward(s, x):  # (1,3,H,W) ImageNet-normalised -> relative depth + confidence, monocular
                raw = s.m(x[None], None, None, [], False, False, 'middle')
                return raw['depth'].reshape(1, H, W), raw['depth_conf'].reshape(1, H, W)
        wm = Wrap(net).eval(); x = torch.randn(1, 3, H, W)
        with torch.inference_mode(): ref = [t.numpy() for t in wm(x)]
        target = Path(a.out) / f'da3-small-{H}x{W}.onnx'; target.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(wm, (x,), str(target), input_names=['pixel_values'], output_names=['depth', 'conf'], opset_version=17, dynamo=False)
        got = ort.InferenceSession(str(target)).run(None, {'pixel_values': x.numpy()})
        report(target, model='da3-small', input=[H, W], maxAbsDiff=[float(np.abs(g - r).max()) for g, r in zip(got, ref)])


def export_rfdetr(a):
    """RF-DETR checkpoint -> ONNX (dets, labels, masks) with RFDETR.export at the training resolution unless --imgsz.
    The network is built by the Studio's own adapter (strict, exact tensors; class names from the checkpoint args)."""
    import numpy as np, torch, onnxruntime as ort
    from types import SimpleNamespace
    sys.path.insert(0, str(TOOLS))
    import model_node_runtime as rt
    blob = rt.rfdetr_container(Path(a.weights))
    if blob is None:
        raise SystemExit('Not an RF-DETR training checkpoint (expected rfdetr_version and model_name keys)')
    native = None
    if not a.imgsz:  # the variant's training resolution (RFDETRSeg2XLargeConfig.resolution = 768), not the generic 512
        import rfdetr.variants as variants
        name = blob[0]['model_name'].strip()
        cfg = getattr(getattr(variants, name, None), '_model_config_class', None)
        native = int(cfg().resolution) if cfg else 768
    imgsz = a.imgsz or native
    ad = rt.RfdetrAdapter(SimpleNamespace(adapter='rfdetr', weights=Path(a.weights), device='cpu', imgsz=imgsz, confidence=0.25, output='json'), container=blob)
    info, res = ad.info, ad.resolution
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stem = a.name or f"rfdetr-{info['architecture'].lower()}-{res}"
    with tempfile.TemporaryDirectory() as tmp:
        produced = Path(ad.wrapper.export(output_dir=tmp, opset_version=17, shape=(res, res), verbose=False))
        target = out / f'{stem}.onnx'
        shutil.move(produced, target)
    # Same random input through the PyTorch network and the export (raw outputs).
    net = ad.wrapper.model.model.eval()
    x = torch.randn(1, 3, res, res)
    with torch.inference_mode():
        ref = net(x)
    sess = ort.InferenceSession(str(target), providers=['CPUExecutionProvider'])
    got = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, {sess.get_inputs()[0].name: x.numpy()})))
    pairs = {'dets': ref['pred_boxes'], 'labels': ref['pred_logits'], 'masks': ref.get('pred_masks')}
    diff = {k: float(np.abs(got[k] - v.numpy()).max()) for k, v in pairs.items() if v is not None and k in got}
    report(target, model='rfdetr-seg' if info['task'] == 'segment' else 'rfdetr-detect', input=[res, res], classes=info['classes'],
           classNamesSource=info['classNamesSource'], architecture=info['architecture'], numSelect=info['numSelect'],
           rfdetrVersion=info['rfdetrVersion'], checkpointGlobalStep=info['checkpointGlobalStep'], maxAbsDiff=diff)
    return target, info


def export_fp16(a):
    import onnx
    from onnxconverter_common import float16
    src = Path(a.onnx); target = src.with_suffix('.fp16.onnx')
    onnx.save(float16.convert_float_to_float16(onnx.load(str(src)), keep_io_types=True), str(target))
    report(target, source=str(src), precision='fp16 weights, fp32 I/O')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    y = sub.add_parser('yolo'); y.add_argument('--weights', required=True); y.add_argument('--out', required=True)
    y.add_argument('--imgsz', action='append', default=None, help='HxW, repeatable (default 384x640 and 640x640)')
    s = sub.add_parser('segformer'); s.add_argument('--weights', required=True); s.add_argument('--out', required=True); s.add_argument('--size', type=int, default=512)
    d = sub.add_parser('da3'); d.add_argument('--out', required=True); d.add_argument('--size', action='append', default=None, help='HxW, divisible by 14')
    d.add_argument('--repo', default=str(Path.home() / 'dev/depth-anything-3'))
    r = sub.add_parser('rfdetr'); r.add_argument('--weights', required=True); r.add_argument('--out', required=True)
    r.add_argument('--imgsz', type=int, default=0, help='process resolution (default: the variant training resolution, 768 for Seg 2XL)'); r.add_argument('--name', default='')
    f = sub.add_parser('fp16'); f.add_argument('--onnx', required=True)
    a = p.parse_args()
    if a.cmd == 'yolo': a.imgsz = a.imgsz or ['384x640', '640x640']; export_yolo(a)
    elif a.cmd == 'segformer': export_segformer(a)
    elif a.cmd == 'rfdetr': export_rfdetr(a)
    elif a.cmd == 'da3': a.size = a.size or ['280x504', '378x504']; export_da3(a)
    else: export_fp16(a)


if __name__ == '__main__':
    main()
