#!/usr/bin/env python3
"""PyTorch reference predictions for the browser (WebGPU) parity check, with the SAME tiling contract
as glass/webgpu/tiling.js: tiling = {grid: [cols, rows] | null, overlap, merge: 'nms' | 'stitch', nmsIou}.

YOLO (.pt, Ultralytics predict, retina masks) per frame/tile -> instances in full-frame pixels, merged
with class-aware box NMS at nmsIou when tiled. SegFormer (segmentation_runtime.load_segformer + HF
processor) per tile -> softmax probabilities, feather-stitched, argmax. Writes for each frame:
  <out>/<model>/<mode>/<stem>.json          instances: class, confidence, box, mask RLE (row-major, full frame)
  <out>/<model>/<mode>/<stem>-labels.png    semantic labels (uint8 argmax)
  <out>/<model>/<mode>/<stem>-confidence.png uint8 round(p*255), 0 below --conf
<mode> is 'off' or e.g. '3x3-o0.2'. Also records per-frame seconds on the chosen device.

  ~/.venvs/crackseg/bin/python webgpu_parity_ref.py --images DIR --out DIR \
      --yolo CrackSeg-YoloV8n-best.pt --segformer segformer_best_weights.pt --tiling off --tiling 2x2:0.2 --tiling 3x3:0.2
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))


def js_round(v):  # Math.round semantics (half up)
    return int(math.floor(v + 0.5))


def tile_grid(W, H, grid, overlap):
    """web/sw/model-runs.js tileRects() / glass/webgpu/tiling.js tileGrid() geometry, exactly."""
    cols, rows = grid
    tw, th = W / (cols - (cols - 1) * overlap), H / (rows - (rows - 1) * overlap)
    out = []
    for r in range(rows):
        for c in range(cols):
            x, y = js_round(c * tw * (1 - overlap)), js_round(r * th * (1 - overlap))
            out.append(dict(index=len(out), col=c, row=r, x=x, y=y, w=min(W, js_round(x + tw)) - x, h=min(H, js_round(y + th)) - y))
    return out


def box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0


def nms(inst, thr):
    kept = []
    for c in sorted(inst, key=lambda i: -i['confidence']):
        if not any(k['class'] == c['class'] and box_iou(k['box'], c['box']) > thr for k in kept):
            kept.append(c)
    return kept


def rle(mask):
    flat = mask.reshape(-1).astype(np.uint8)
    change = np.flatnonzero(np.diff(np.concatenate([[0], flat, [0]])))
    return change.tolist()  # [start0, end0, start1, end1, ...] of runs of 1s


def feather(spans, i):
    s, e = spans[i]; w = np.ones(e - s, np.float32)
    if i > 0:
        ov = spans[i - 1][1] - s; p = np.arange(min(ov, len(w))); w[p] = np.minimum(w[p], (p + 0.5) / ov)
    if i < len(spans) - 1:
        ov = e - spans[i + 1][0]; p = np.arange(min(ov, len(w))); w[len(w) - 1 - p] = np.minimum(w[len(w) - 1 - p], (p + 0.5) / ov)
    return w


def parse_tiling(text):
    if text == 'off':
        return None
    g, o = text.split(':')
    c, r = (int(v) for v in g.split('x'))
    return dict(grid=[c, r], overlap=float(o))


def mode_name(t):
    return 'off' if t is None else f"{t['grid'][0]}x{t['grid'][1]}-o{t['overlap']}"


def run_yolo(model, rgb, conf, imgsz, device):
    r = model.predict(source=Image.fromarray(rgb), conf=conf, imgsz=imgsz, retina_masks=True, device=device, verbose=False)[0]
    out = []
    if r.masks is None:
        return out
    masks = r.masks.data.cpu().numpy() > 0.5
    for m, b, c, k in zip(masks, r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
        out.append(dict(**{'class': int(k)}, confidence=float(c), box=[float(v) for v in b], mask=m))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--images', required=True); p.add_argument('--out', required=True)
    p.add_argument('--yolo'); p.add_argument('--yolo-imgsz', type=int, default=640)
    p.add_argument('--segformer'); p.add_argument('--segformer-size', type=int, default=512)
    p.add_argument('--rfdetr', help='RF-DETR training checkpoint (run with the rfdetr venv)'); p.add_argument('--rfdetr-imgsz', type=int, default=768, help='process resolution; 768 = RFDETRSeg2XLarge training resolution')
    p.add_argument('--tiling', action='append', default=None, help="'off' or CxR:overlap, repeatable")
    p.add_argument('--conf', type=float, default=0.25); p.add_argument('--nms-iou', type=float, default=0.5)
    p.add_argument('--device', default='auto'); p.add_argument('--max-frames', type=int, default=0)
    a = p.parse_args()
    import torch
    import segmentation_runtime as seg
    device = seg.select_device(a.device)
    images = sorted(Path(a.images).glob('*.png'))[: a.max_frames or None]
    tilings = [parse_tiling(t) for t in (a.tiling or ['off'])]
    out = Path(a.out)
    if a.yolo:
        from ultralytics import YOLO
        model = YOLO(a.yolo)
        classes = [model.names[i] for i in range(len(model.names))]
        for t in tilings:
            d = out / 'yolo' / mode_name(t); d.mkdir(parents=True, exist_ok=True)
            for img in images:
                rgb = np.asarray(Image.open(img).convert('RGB')); H, W = rgb.shape[:2]
                tiles = tile_grid(W, H, t['grid'], t['overlap']) if t else [dict(index=0, x=0, y=0, w=W, h=H)]
                t0 = time.perf_counter(); inst = []
                for tl in tiles:
                    for i in run_yolo(model, rgb[tl['y']:tl['y'] + tl['h'], tl['x']:tl['x'] + tl['w']], a.conf, a.yolo_imgsz, device):
                        full = np.zeros((H, W), bool); full[tl['y']:tl['y'] + tl['h'], tl['x']:tl['x'] + tl['w']] = i['mask']
                        b = i['box']; inst.append(dict(i, box=[b[0] + tl['x'], b[1] + tl['y'], b[2] + tl['x'], b[3] + tl['y']], mask=full, tile=tl['index']))
                before = len(inst)
                if t:
                    inst = nms(inst, a.nms_iou)
                secs = time.perf_counter() - t0
                rows = [dict(**{'class': i['class']}, name=classes[i['class']], confidence=i['confidence'], box=i['box'], tile=i['tile'],
                             maskPixels=int(i['mask'].sum()), maskRle=rle(i['mask'])) for i in inst]
                (d / f'{img.stem}.json').write_text(json.dumps(dict(width=W, height=H, classes=classes, tiling=t, nmsIou=a.nms_iou if t else None,
                    conf=a.conf, device=device, seconds=secs, instancesBeforeMerge=before, predictions=rows)))
                print(json.dumps(dict(model='yolo', mode=mode_name(t), frame=img.stem, instances=len(rows), seconds=round(secs, 3))), flush=True)
    if a.rfdetr:  # the Studio backend's own adapter (model_node_runtime.RfdetrAdapter) = the reference
        from types import SimpleNamespace
        import model_node_runtime as rt
        ad = rt.RfdetrAdapter(SimpleNamespace(adapter='rfdetr', weights=Path(a.rfdetr), device=device, imgsz=a.rfdetr_imgsz, confidence=a.conf, output='json'))
        classes = ad.info['classes']
        for t in tilings:
            d = out / 'rfdetr' / mode_name(t); d.mkdir(parents=True, exist_ok=True)
            for img in images:
                rgb = np.asarray(Image.open(img).convert('RGB')); H, W = rgb.shape[:2]
                tiles = tile_grid(W, H, t['grid'], t['overlap']) if t else [dict(index=0, x=0, y=0, w=W, h=H)]
                t0 = time.perf_counter(); inst = []
                for tl in tiles:
                    crop = Image.fromarray(np.ascontiguousarray(rgb[tl['y']:tl['y'] + tl['h'], tl['x']:tl['x'] + tl['w']]))
                    det = ad.wrapper.predict(crop, threshold=a.conf, shape=(ad.resolution, ad.resolution), include_source_image=False)
                    data, _ = rt.rfdetr_arrays(det, 'segment', tl['w'], tl['h'], classes, a.conf)
                    for b, c, k, m in zip(data['boxes'], data['scores'], data['ids'], data['masks']):
                        full = np.zeros((H, W), bool); full[tl['y']:tl['y'] + tl['h'], tl['x']:tl['x'] + tl['w']] = np.asarray(m) > 0.5
                        inst.append({'class': int(k), 'confidence': float(c), 'box': [float(b[0]) + tl['x'], float(b[1]) + tl['y'], float(b[2]) + tl['x'], float(b[3]) + tl['y']], 'mask': full, 'tile': tl['index']})
                before = len(inst)
                if t:
                    inst = nms(inst, a.nms_iou)
                secs = time.perf_counter() - t0
                rows = [dict(**{'class': i['class']}, name=classes[i['class']], confidence=i['confidence'], box=i['box'], tile=i['tile'],
                             maskPixels=int(i['mask'].sum()), maskRle=rle(i['mask'])) for i in inst]
                (d / f'{img.stem}.json').write_text(json.dumps(dict(width=W, height=H, classes=classes, tiling=t, nmsIou=a.nms_iou if t else None,
                    conf=a.conf, device=device, seconds=secs, instancesBeforeMerge=before, processResolution=ad.resolution, predictions=rows)))
                print(json.dumps(dict(model='rfdetr', mode=mode_name(t), frame=img.stem, instances=len(rows), seconds=round(secs, 3))), flush=True)
    if a.segformer:
        from transformers import SegformerImageProcessor
        import torch.nn.functional as F
        net, info = seg.load_segformer(*seg.read_candidate(a.segformer), device=device, smoke_size=a.segformer_size)
        proc = SegformerImageProcessor(size={'height': a.segformer_size, 'width': a.segformer_size}, do_convert_rgb=True, do_reduce_labels=False)
        C = info['nclasses']

        def probs_of(rgb):
            x = proc(images=Image.fromarray(rgb), return_tensors='pt')['pixel_values'].to(device)
            with torch.inference_mode():
                lo = net(pixel_values=x).logits.float().cpu()
                return F.interpolate(lo, size=rgb.shape[:2], mode='bilinear', align_corners=False).softmax(1)[0].numpy()
        for t in tilings:
            d = out / 'segformer' / mode_name(t); d.mkdir(parents=True, exist_ok=True)
            for img in images:
                rgb = np.asarray(Image.open(img).convert('RGB')); H, W = rgb.shape[:2]
                t0 = time.perf_counter()
                if not t:
                    pr = probs_of(rgb)
                else:
                    tiles = tile_grid(W, H, t['grid'], t['overlap'])
                    xs = [(tl['x'], tl['x'] + tl['w']) for tl in tiles if tl['row'] == 0]; ys = [(tl['y'], tl['y'] + tl['h']) for tl in tiles if tl['col'] == 0]
                    acc = np.zeros((C, H, W), np.float32); ws = np.zeros((H, W), np.float32)
                    for tl in tiles:
                        w = feather(ys, tl['row'])[:, None] * feather(xs, tl['col'])[None, :]
                        sl = np.s_[tl['y']:tl['y'] + tl['h'], tl['x']:tl['x'] + tl['w']]
                        acc[(slice(None),) + sl] += w[None] * probs_of(rgb[sl]); ws[sl] += w
                    pr = acc / np.maximum(ws, 1e-12)[None]
                labels = pr.argmax(0).astype(np.uint8); p = pr.max(0)
                confidence = np.where(p >= a.conf, np.maximum(1, np.rint(p * 255)), 0).astype(np.uint8)
                secs = time.perf_counter() - t0
                Image.fromarray(labels).save(d / f'{img.stem}-labels.png'); Image.fromarray(confidence).save(d / f'{img.stem}-confidence.png')
                (d / f'{img.stem}.json').write_text(json.dumps(dict(width=W, height=H, classes=info['classes'], tiling=t, device=device, seconds=secs)))
                print(json.dumps(dict(model='segformer', mode=mode_name(t), frame=img.stem, seconds=round(secs, 3))), flush=True)


if __name__ == '__main__':
    main()
