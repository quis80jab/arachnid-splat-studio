#!/usr/bin/env python3
"""Convert an uploaded PyTorch segmentation checkpoint to ONNX for the browser (WebGPU) runners and
check PyTorch-vs-ONNX parity on sample frames before it may be published.

Used by the web build's model upload (Vercel Sandbox, web/server/convert.js) and runnable locally:

  python webgpu_convert_check.py --weights checkpoint.pth --out OUT [--family auto] [--imgsz 0] \
      [--images FRAMES_DIR] [--conf 0.25] [--progress OUT/progress.json]

Families (auto-detected unless --family):
  rfdetr-seg  rfdetr training container (rfdetr==1.10.1); webgpu_export_models.export_rfdetr
  yolo-seg    Ultralytics segmentation checkpoint;            webgpu_export_models.export_yolo
  segformer   SegFormer state dict (segmentation_runtime);    webgpu_export_models.export_segformer

Writes OUT/result.json:
  {ok, family, onnx: {file, bytes, sha256}, input: [H, W], classes, conf, numSelect?, exportCheck,
   parity: {pass, criteria, frames: [...], summary}, error?}
Parity (same preprocessed frame through the PyTorch network and onnxruntime CPU):
  rfdetr-seg  decoded detections (top-k over queries x classes, score > conf): matched by class + box IoU,
              mask IoU at mask resolution, score deltas; raw max |diff| per output
  yolo-seg    Ultralytics predict on the .pt vs on the exported .onnx (same pre/post, backend differs)
  segformer   logits max |diff| and argmax pixel agreement
Exit code 0 when parity passes, 3 when it fails (result.json still written), 2 on conversion errors.
"""
import argparse, hashlib, json, math, os, sys, time, traceback
from pathlib import Path
from types import SimpleNamespace

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

# Publish gates. A detection whose score is within BORDER of the threshold may appear on one side only.
LOW_CONF = 0.1
CRITERIA = {
    'rfdetr-seg': dict(minBoxIou=0.98, minMaskIou=0.90, maxScoreDelta=0.02, border=0.01),
    'yolo-seg': dict(minBoxIou=0.98, minMaskIou=0.90, maxScoreDelta=0.02, border=0.01),
    'segformer': dict(minPixelAgreement=0.999),
}


def progress(path, stage, **extra):
    if not path:
        return
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(dict(stage=stage, at=time.time(), **extra)))
    tmp.replace(path)
    print(json.dumps(dict(stage=stage, **extra)), flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def detect_family(weights):
    import torch
    import model_node_runtime as rt
    try:
        if rt.rfdetr_container(Path(weights)) is not None:
            return 'rfdetr-seg'
    except Exception:
        pass
    try:
        names = torch.serialization.get_unsafe_globals_in_checkpoint(str(weights))
    except Exception:
        names = []
    if any(n.startswith('ultralytics.') for n in names):
        return 'yolo-seg'
    import segmentation_runtime as seg
    if seg.read_candidate(weights) is not None:
        return 'segformer'
    raise SystemExit('Unrecognized checkpoint: not an RF-DETR container, an Ultralytics checkpoint or a SegFormer state dict')


def load_frames(images, limit=4):
    import numpy as np
    from PIL import Image
    files = sorted([p for p in Path(images).glob('*') if p.suffix.lower() in ('.png', '.jpg', '.jpeg')])[:limit] if images else []
    frames = [(p.stem, np.asarray(Image.open(p).convert('RGB'))) for p in files]
    if not frames:  # synthetic fallback: smooth gradients + texture (no detections expected; raw diffs still checked)
        rng = np.random.default_rng(0)
        y, x = np.mgrid[0:720, 0:1280]
        base = np.stack([(x / 5) % 256, (y / 3) % 256, ((x + y) / 7) % 256], -1)
        frames = [('synthetic-0', (base + rng.integers(0, 40, base.shape)).clip(0, 255).astype('uint8'))]
    return frames


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def compare_instances(ref, got, conf, crit):
    """Greedy one-to-one match by class and box IoU (highest reference score first)."""
    import numpy as np
    used, pairs, unmatched_ref = set(), [], []
    for r in sorted(ref, key=lambda d: -d['score']):
        best, bi = -1, 0.0
        for j, g in enumerate(got):
            if j in used or g['cls'] != r['cls']:
                continue
            v = box_iou(r['box'], g['box'])
            if v > bi:
                bi, best = v, j
        if best >= 0 and bi >= 0.5:
            used.add(best); g = got[best]
            mi = None
            if r.get('mask') is not None and g.get('mask') is not None:
                inter = np.logical_and(r['mask'], g['mask']).sum(); uni = np.logical_or(r['mask'], g['mask']).sum()
                mi = float(inter / uni) if uni else 1.0
            pairs.append(dict(boxIou=bi, maskIou=mi, scoreDelta=abs(r['score'] - g['score'])))
        else:
            unmatched_ref.append(r)
    unmatched_got = [g for j, g in enumerate(got) if j not in used]
    border = lambda d: abs(d['score'] - conf) <= crit['border']
    hard = [d for d in unmatched_ref + unmatched_got if not border(d)]
    mean = lambda k: (sum(p[k] for p in pairs if p[k] is not None) / max(1, sum(p[k] is not None for p in pairs))) if pairs else None
    row = dict(torch=len(ref), onnx=len(got), matched=len(pairs), unmatchedBorderline=len(unmatched_ref) + len(unmatched_got) - len(hard),
               unmatched=len(hard), meanBoxIou=mean('boxIou'), minBoxIou=min((p['boxIou'] for p in pairs), default=None),
               meanMaskIou=mean('maskIou'), minMaskIou=min((p['maskIou'] for p in pairs if p['maskIou'] is not None), default=None),
               maxScoreDelta=max((p['scoreDelta'] for p in pairs), default=None))
    row['pass'] = bool(not hard and (row['minBoxIou'] is None or row['minBoxIou'] >= crit['minBoxIou'])
                       and (row['minMaskIou'] is None or row['minMaskIou'] >= crit['minMaskIou'])
                       and (row['maxScoreDelta'] is None or row['maxScoreDelta'] <= crit['maxScoreDelta']))
    return row


# ---------------- RF-DETR ----------------
def rfdetr_preprocess(rgb, res):
    """The browser runner's preprocessing (seg-post.js bilinearChwFloat = rfdetr predict): float bilinear resize
    without antialias, /255, ImageNet mean/std."""
    import torch, torch.nn.functional as F
    t = torch.from_numpy(rgb).permute(2, 0, 1).float()[None] / 255.0
    t = F.interpolate(t, size=(res, res), mode='bilinear', align_corners=False, antialias=False)
    m, s = (torch.tensor(v).view(1, 3, 1, 1) for v in IMAGENET)
    return (t - m) / s


def rfdetr_decode(boxes, logits, masks, conf, num_select, width, height, ncls):
    """seg-post.js rfdetrInstances / rfdetr PostProcess: sigmoid, top-k over (query, class), score > conf,
    cxcywh -> xyxy in frame pixels; masks thresholded at 0 on the model's mask grid."""
    import numpy as np
    prob = 1 / (1 + np.exp(-logits[0]))  # [Q, C+1?]
    Q, C = prob.shape
    flat = prob.reshape(-1)
    k = min(num_select, flat.size)
    idx = np.argpartition(-flat, k - 1)[:k]
    idx = idx[np.argsort(-flat[idx], kind='stable')]
    out = []
    for i in idx:
        score = float(flat[i])
        if score <= conf:
            break
        q, c = divmod(int(i), C)
        if c >= ncls:
            continue
        cx, cy, w, h = boxes[0, q]
        out.append(dict(cls=c, score=score, box=[(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height],
                        mask=(masks[0, q] > 0) if masks is not None else None))
    return out


def parity_rfdetr(info, net, onnx_path, frames, conf):
    import numpy as np, torch, onnxruntime as ort
    res, ncls, crit = info['input'][0], len(info['classes']), CRITERIA['rfdetr-seg']
    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    name = sess.get_inputs()[0].name
    rows = []
    for stem, rgb in frames:
        H, W = rgb.shape[:2]
        x = rfdetr_preprocess(rgb, res)
        t0 = time.perf_counter()
        with torch.inference_mode():
            r = net(x)
        tt = time.perf_counter() - t0; t0 = time.perf_counter()
        o = dict(zip([v.name for v in sess.get_outputs()], sess.run(None, {name: x.numpy()})))
        to = time.perf_counter() - t0
        ref = {k: r[v].numpy() for k, v in (('dets', 'pred_boxes'), ('labels', 'pred_logits'), ('masks', 'pred_masks')) if r.get(v) is not None}
        raw = {k: float(np.abs(o[k] - ref[k]).max()) for k in ref if k in o}
        a = rfdetr_decode(ref['dets'], ref['labels'], ref.get('masks'), conf, info['numSelect'], W, H, ncls)
        b = rfdetr_decode(o['dets'], o['labels'], o.get('masks'), conf, info['numSelect'], W, H, ncls)
        row = dict(frame=stem, width=W, height=H, rawMaxAbsDiff=raw, torchSeconds=round(tt, 2), onnxSeconds=round(to, 2), **compare_instances(a, b, conf, crit))
        if conf > LOW_CONF:  # also gate at a low threshold so many more (weaker) instances are compared
            low = compare_instances(*(rfdetr_decode(d['dets'], d['labels'], d.get('masks'), LOW_CONF, info['numSelect'], W, H, ncls) for d in (ref, o)), LOW_CONF, crit)
            row['lowConf'] = dict(conf=LOW_CONF, **low)
            row['pass'] = row['pass'] and low['pass']
        counts = {}
        for d in b:
            counts[info['classes'][d['cls']]] = counts.get(info['classes'][d['cls']], 0) + 1
        row['onnxCounts'] = counts
        rows.append(row)
    return rows


def convert_rfdetr(a, out, log):
    import importlib.metadata as md
    import webgpu_export_models as ex
    import model_node_runtime as rt
    trained = rt.rfdetr_container(Path(a.weights))[0].get('rfdetr_version')
    installed = md.version('rfdetr')
    if trained != installed:  # exports must come from the rfdetr release the checkpoint was trained with
        raise SystemExit(f'Checkpoint was trained with rfdetr {trained}; this environment has rfdetr {installed}. Install rfdetr=={trained} and rerun.')
    target, info = ex.export_rfdetr(SimpleNamespace(weights=a.weights, out=str(out), imgsz=a.imgsz, name='model'))
    meta = dict(family='rfdetr-seg' if info['task'] == 'segment' else 'rfdetr-detect', input=[info['processResolution']] * 2, classes=info['classes'],
                numSelect=info['numSelect'], conf=a.conf, architecture=info['architecture'], rfdetrVersion=info['rfdetrVersion'],
                classNamesSource=info['classNamesSource'], checkpointGlobalStep=info['checkpointGlobalStep'])
    if meta['family'] != 'rfdetr-seg':
        raise SystemExit('This RF-DETR checkpoint is a detection model; the browser runners need an RF-DETR Seg (instance segmentation) checkpoint')
    log('parity')
    # Fresh adapter: export() deep-copies, but rebuild anyway so the reference is the untouched training network.
    ad = rt.RfdetrAdapter(SimpleNamespace(adapter='rfdetr', weights=Path(a.weights), device='cpu', imgsz=meta['input'][0], confidence=a.conf, output='json'))
    rows = parity_rfdetr(meta, ad.wrapper.model.model.eval(), target, load_frames(a.images), a.conf)
    return target, meta, rows


# ---------------- YOLO ----------------
def convert_yolo(a, out, log):
    import torch
    from ultralytics import YOLO
    import webgpu_export_models as ex
    model = YOLO(a.weights)
    if model.task != 'segment':
        raise SystemExit(f'Ultralytics checkpoint task is {model.task!r}; the browser YOLO runner needs a segmentation (-seg) model')
    size = a.imgsz or int((getattr(model, 'ckpt', {}) or {}).get('train_args', {}).get('imgsz', 640) or 640)
    size = int(math.ceil(size / 32) * 32)
    tmp = out / 'yolo'
    ex.export_yolo(SimpleNamespace(weights=a.weights, out=str(tmp), imgsz=[f'{size}x{size}']))
    target = out / 'model.onnx'
    next(tmp.glob('*.onnx')).replace(target)
    classes = [model.names[i] for i in range(len(model.names))]
    meta = dict(family='yolo-seg', input=[size, size], classes=classes, conf=a.conf)
    log('parity')
    onnx_model, crit, rows = YOLO(str(target), task='segment'), CRITERIA['yolo-seg'], []
    for stem, rgb in load_frames(a.images):
        H, W = rgb.shape[:2]
        dets = []
        for m in (model, onnx_model):
            t0 = time.perf_counter()
            r = m.predict(source=rgb[:, :, ::-1].copy(), conf=min(a.conf, LOW_CONF), imgsz=size, device='cpu', verbose=False, retina_masks=False)[0]
            masks = r.masks.data.cpu().numpy() > 0.5 if r.masks is not None else None
            dets.append(([dict(cls=int(k), score=float(c), box=[float(v) for v in b], mask=masks[i] if masks is not None else None)
                          for i, (b, c, k) in enumerate(zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()))],
                         time.perf_counter() - t0))
        at = lambda ds, c: [d for d in ds if d['score'] > c]
        row = dict(frame=stem, width=W, height=H, torchSeconds=round(dets[0][1], 2), onnxSeconds=round(dets[1][1], 2), **compare_instances(at(dets[0][0], a.conf), at(dets[1][0], a.conf), a.conf, crit))
        if a.conf > LOW_CONF:
            low = compare_instances(dets[0][0], dets[1][0], LOW_CONF, crit)
            row['lowConf'] = dict(conf=LOW_CONF, **low)
            row['pass'] = row['pass'] and low['pass']
        counts = {}
        for d in dets[1][0]:
            counts[classes[d['cls']]] = counts.get(classes[d['cls']], 0) + 1
        row['onnxCounts'] = counts
        rows.append(row)
    return target, meta, rows


# ---------------- SegFormer ----------------
def convert_segformer(a, out, log):
    import numpy as np, torch, onnxruntime as ort
    from PIL import Image
    import segmentation_runtime as seg
    import webgpu_export_models as ex
    size = a.imgsz or 512
    ex.export_segformer(SimpleNamespace(weights=a.weights, out=str(out / 'seg'), size=size))
    target = out / 'model.onnx'
    next((out / 'seg').glob('*.onnx')).replace(target)
    net, info = seg.load_segformer(*seg.read_candidate(a.weights), device='cpu', smoke_size=size)
    meta = dict(family='segformer', input=[size, size], classes=info['classes'], conf=a.conf, architecture=info.get('architecture'))
    log('parity')
    from transformers import SegformerImageProcessor
    proc = SegformerImageProcessor(size={'height': size, 'width': size}, do_convert_rgb=True, do_reduce_labels=False)
    sess, rows = ort.InferenceSession(str(target), providers=['CPUExecutionProvider']), []
    for stem, rgb in load_frames(a.images):
        x = proc(images=Image.fromarray(rgb), return_tensors='pt')['pixel_values']
        with torch.inference_mode():
            ref = net(pixel_values=x).logits.float().numpy()
        got = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
        agree = float((ref.argmax(1) == got.argmax(1)).mean())
        rows.append(dict(frame=stem, logitsMaxAbsDiff=float(np.abs(ref - got).max()), pixelAgreement=agree, **{'pass': agree >= CRITERIA['segformer']['minPixelAgreement']}))
    return target, meta, rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--weights', required=True); p.add_argument('--out', required=True)
    p.add_argument('--family', default='auto', choices=['auto', 'rfdetr-seg', 'yolo-seg', 'segformer'])
    p.add_argument('--imgsz', type=int, default=0); p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--images', default=''); p.add_argument('--progress', default='')
    a = p.parse_args()
    os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1'); os.environ.setdefault('YOLO_OFFLINE', '1')
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = lambda stage, **k: progress(a.progress, stage, **k)
    result = dict(ok=False, weights=dict(name=Path(a.weights).name, bytes=Path(a.weights).stat().st_size, sha256=sha256(a.weights)))
    started = time.time()
    try:
        import torch
        torch.set_num_threads(os.cpu_count() or 4)
        log('detecting')
        family = detect_family(a.weights) if a.family == 'auto' else a.family
        result['family'] = family
        log('converting', family=family)
        target, meta, rows = {'rfdetr-seg': convert_rfdetr, 'yolo-seg': convert_yolo, 'segformer': convert_segformer}[family](a, out, log)
        result.update(meta, onnx=dict(file=target.name, bytes=target.stat().st_size, sha256=sha256(target)))
        passed = bool(rows) and all(r['pass'] for r in rows)
        result['parity'] = dict(passed=passed, criteria=CRITERIA[family], frames=rows, synthetic=not a.images or not any(Path(a.images).glob('*')),
                                summary=summarize(family, rows))
        result['ok'] = passed
        result['seconds'] = round(time.time() - started, 1)
        if not passed:
            result['error'] = 'PyTorch-vs-ONNX parity failed: ' + result['parity']['summary']
    except SystemExit as e:
        result['error'] = str(e)
    except Exception as e:
        result['error'] = f'{type(e).__name__}: {e}'
        result['trace'] = traceback.format_exc()[-4000:]
    (out / 'result.json').write_text(json.dumps(result, default=float))
    log('done' if result['ok'] else 'failed', error=result.get('error'))
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0 if result['ok'] else (3 if 'parity' in result else 2))  # skip interpreter teardown (torch/ort atexit aborts seen on macOS)


def summarize(family, rows):
    if family == 'segformer':
        return f"{len(rows)} frame(s), min pixel agreement {min(r['pixelAgreement'] for r in rows):.5f}, max logit diff {max(r['logitsMaxAbsDiff'] for r in rows):.2e}"
    fmt = lambda v, f: 'n/a' if v is None else format(v, f)
    pairs = [r for r in rows if r['matched']]
    lows = [r['lowConf'] for r in rows if r.get('lowConf')]
    low = (f"; at conf {LOW_CONF}: {sum(r['torch'] for r in lows)} PyTorch / {sum(r['onnx'] for r in lows)} ONNX, {sum(r['matched'] for r in lows)} matched, "
           f"{sum(r['unmatched'] for r in lows)} unmatched, min box IoU {fmt(min((r['minBoxIou'] for r in lows if r['minBoxIou'] is not None), default=None), '.4f')}, "
           f"min mask IoU {fmt(min((r['minMaskIou'] for r in lows if r['minMaskIou'] is not None), default=None), '.4f')}") if lows else ''
    return (f"{len(rows)} frame(s): {sum(r['torch'] for r in rows)} PyTorch / {sum(r['onnx'] for r in rows)} ONNX detections, "
            f"{sum(r['matched'] for r in rows)} matched, {sum(r['unmatched'] for r in rows)} unmatched (+{sum(r['unmatchedBorderline'] for r in rows)} within ±0.01 of the threshold); "
            f"min box IoU {fmt(min((r['minBoxIou'] for r in pairs), default=None), '.4f')}, min mask IoU {fmt(min((r['minMaskIou'] for r in pairs if r['minMaskIou'] is not None), default=None), '.4f')}, "
            f"max score delta {fmt(max((r['maxScoreDelta'] for r in pairs), default=None), '.2e')}" + low)


if __name__ == '__main__':
    main()
