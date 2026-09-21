"""Bounded read-only auditors for this tiny fixture, from fieldwise native formats.

No generic resume reader, admission authority, CUDA state or numerical oracle.
"""
import hashlib
import json
import math
import struct
import zlib

PIN = '02f40876803a2cfb78c9602be2dc05a4e433280f'
GROUPS = ('xyz', 'sh0', 'shN', 'scaling', 'rotation', 'opacity')
SEED = {'xyz': [.11, -.06, 3.2], 'sh0': [.4, -.2, -.3], 'shN': [0.]*4,
        'scaling': [-1.2, -1.8, -2.0], 'rotation': [1., .12, -.1, .03], 'opacity': [1.2]}
MAX_ARTIFACT = 4 * 1024 * 1024
# Verified with the native compiler's libc++ headers and a CPU-only stream probe.
# libc++ rotates 312 words at the cursor; it does NOT serialize a cursor token.
# This is a bounded fixture ABI, not a portable C++ engine-state interchange ABI.
RNG_PROFILE = 'libcxx-mt19937_64-rotated-312-u64-decimal-v1'
# Independent std::mt19937_64(1), followed by exactly two draws. train_main.cpp
# consumes one draw per iteration even when training.size() == 1. See the probe
# in offline-correction-v2; this is a state identity check, not a loss tolerance.
RNG_SEED1_TWO_DRAWS_SHA256 = 'd778446bc55cd70393d7055b3410ba39bcb36507a66be0070602b691b3b9500a'

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]

def sha(data):
    return hashlib.sha256(data).hexdigest()

def strict_json(data):
    require(len(data) <= MAX_ARTIFACT, 'JSON byte limit')
    def pairs(items):
        obj = {}
        for k, v in items:
            require(k not in obj, 'duplicate JSON key')
            obj[k] = v
        return obj
    obj = json.loads(data, object_pairs_hook=pairs,
                     parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite JSON')))
    def finite(value, depth=0):
        require(depth <= 64, 'JSON depth limit')
        if isinstance(value, float): require(math.isfinite(value), 'nonfinite JSON')
        if isinstance(value, dict):
            for child in value.values(): finite(child, depth+1)
        if isinstance(value, list):
            for child in value: finite(child, depth+1)
    finite(obj)
    return obj

def integer(value, minimum, maximum, label):
    require(type(value) is int and minimum <= value <= maximum, label)
    return value

def keys(value, expected, label):
    require(type(value) is dict and set(value) == set(expected), label)

def checkpoint(data):
    # Exact 32-byte header, JSON table, interleaved scene/m/v, final CRC32.
    require(36 <= len(data) <= MAX_ARTIFACT, 'checkpoint size limit')
    magic, version, header, metadata_bytes, payload_bytes = struct.unpack_from('<8sIIQQ', data)
    require(magic == b'LFVKCP01' and version == 1 and header == 32,
            'tiny fixed-count v1 checkpoint required')
    require(0 < metadata_bytes <= 1<<20 and 36+metadata_bytes+payload_bytes == len(data), 'checkpoint section extents')
    require(struct.unpack_from('<I', data, len(data)-4)[0] == zlib.crc32(data[:-4]), 'checkpoint CRC32')
    meta = strict_json(data[32:32+metadata_bytes])
    keys(meta, ('format','pinned_ref','iteration','random_state','schedule_state','scene','encoding','arrays'), 'checkpoint metadata keys')
    require(meta['format'] == 'lichtfeld.mac.fp32.experimental' and meta['pinned_ref'] == PIN and meta['encoding'] == 'float32-le', 'checkpoint encoding/pin')
    integer(meta['iteration'], 0, 2, 'tiny iteration limit')
    scene = meta['scene']
    keys(scene, ('count','sh_degree','sh_slots','center','radius'), 'scene keys')
    require(type(scene['count']) is int and scene['count'] == 1 and
            type(scene['sh_degree']) is int and scene['sh_degree'] == 0 and
            type(scene['sh_slots']) is int and scene['sh_slots'] == 0, 'tiny degree-zero single Gaussian required')
    require(type(scene['center']) is list and len(scene['center']) == 3 and
            all(type(v) in (int,float) and math.isfinite(v) for v in scene['center']) and
            type(scene['radius']) in (int,float) and 0 < scene['radius'] < 1e6, 'scene bounds')
    counts = (3,3,4,3,4,1)  # Explicit degree-zero padding from dimensions().
    expected = [(prefix+name, count) for name,count in zip(GROUPS,counts) for prefix in ('scene.','m.','v.')]
    require(type(meta['arrays']) is list and len(meta['arrays']) == 18 and payload_bytes == 12*sum(counts), 'checkpoint array count')
    arrays, words = {}, {}
    offset = 32+metadata_bytes
    for entry, (name,count) in zip(meta['arrays'], expected):
        keys(entry, ('name','count'), 'array entry keys')
        require(entry['name'] == name and type(entry['count']) is int and entry['count'] == count, 'array order/name/extent')
        raw = data[offset:offset+count*4];offset += count*4
        values = struct.unpack('<'+'f'*count,raw)
        require(all(math.isfinite(v) for v in values), 'nonfinite checkpoint array')
        if name.startswith('v.'): require(all(v >= 0 for v in values), 'negative Adam v')
        arrays[name] = values;words[name] = raw
    require(offset == len(data)-4, 'checkpoint payload consumed exactly')
    keys(meta['random_state'], ('mt19937_64',), 'RNG keys')
    rng = meta['random_state']['mt19937_64']
    require(type(rng) is str and len(rng) <= 65536 and rng == rng.strip(), 'RNG string')
    tokens = rng.split(' ')
    require(len(tokens) == 312 and all(1 <= len(t) <= 20 and t.isascii() and t.isdecimal() for t in tokens),
            'mt19937_64 libc++ rotated-312 state shape; other library profiles unsupported')
    for t in tokens:
        integer(int(t),0,(1<<64)-1,'RNG word')
        require(t == str(int(t)), 'noncanonical RNG decimal')
    require(any(int(t) for t in tokens), 'zero RNG state')
    # Shape is distinct from the exact seeded schedule check in audit_success.
    return {'metadata':meta, 'arrays':arrays, 'words':words, 'sha256':sha(data), 'rngProfile':RNG_PROFILE}

def ply(data):
    require(0 < len(data) <= MAX_ARTIFACT, 'PLY size limit')
    end = data.find(b'end_header\n')
    require(0 < end < 8192, 'PLY header')
    lines = data[:end].decode('ascii').splitlines()
    require(lines[:2] == ['ply','format binary_little_endian 1.0'], 'PLY encoding')
    body = [x for x in lines[2:] if not x.startswith('comment ')]
    props = ['x','y','z','nx','ny','nz','f_dc_0','f_dc_1','f_dc_2','opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3']
    require(body == ['element vertex 1']+['property float '+p for p in props], 'PLY exact single degree-zero schema')
    raw = data[end+len(b'end_header\n'):]
    require(len(raw) == 4*len(props), 'PLY payload extent')
    values = struct.unpack('<17f',raw)
    require(all(math.isfinite(v) for v in values) and values[3:6] == (0.,0.,0.), 'PLY finite/normal placeholder')
    return dict(zip(props,values))

def expected_recipe(case, build):
    lam = f32(case['lambda']) if case['loss'] == 'l1-ssim' else 0.
    recipe = dict(version=2, backend='apple-vulkan-experimental', build_identity=build,
        sampling='mt19937_64-modulo-training-count', rates=[.000016,.0025,.0025/20,.005,.001,.025],
        adam_beta1=.9, adam_beta2=.999, adam_epsilon=1e-15, loss=case['loss'], ssim_weight=lam,
        depth_weight=0., regularization={'scaleWeight':0.,'opacityWeight':0.,'parameterization':'activated-mean-raw-gradient'},
        rasterizer='vulkan-pinhole',optimizer='dense-fp32',precision='fp32-precise',strategy='fixed-count',refinement=None)
    if case['mode'] is not None:
        recipe['version'] = 3
        recipe['masked_loss'] = dict(schema='apple-masked-recipe-v1',mode=case['mode'],opacity_power=2.,
            opacity_scale=f32(case['opacity_scale']),alpha_weight=f32(case['alpha_weight']),
            background=[f32(v) for v in case['background']],background_layout='color',route='coupled',
            target_layout='HWC',target_dtype='per-frame-rgb8-else-rgb32',preparation='evaluate-ready-no-transform',
            roi='per-frame-explicit',continuation_supported=False)
    return recipe

def capabilities(obj, build):
    require(obj['buildIdentity'] == build and obj['pinnedRevision'] == PIN, 'capability build/pin')
    for k in ('fullTrainingParity','cudaRuntimeRequired','productionTraining','cudaCheckpointTransfer'):
        require(obj[k] is False, 'capability false claim '+k)
    require(obj['experimentalTraining'] is True and 'masks' in obj['unsupported'], 'experimental unsupported masks retained')

def audit_success(case, build, dataset_sha, cp, exported, report, caps, progress):
    capabilities(caps,build)
    meta = cp['metadata'];schedule = meta['schedule_state']
    keys(schedule, ('dataset_id','loss','lr_scale','ssim_weight','recipe','initial_gaussians','refinement_windows',
                    'total_split','total_pruned','topology_changes','topology_events'), 'schedule keys')
    require(meta['iteration'] == 2 and schedule['initial_gaussians'] == 1, 'iteration/count consequence')
    require(sha(meta['random_state']['mt19937_64'].encode('ascii')) == RNG_SEED1_TWO_DRAWS_SHA256,
            'RNG must match seed 1 and exactly two native sampling draws')
    require(all(schedule[k] == 0 for k in ('refinement_windows','total_split','total_pruned','topology_changes')) and
            schedule['topology_events'] == [], 'fixed-count topology consequence')
    recipe = expected_recipe(case,build)
    require(schedule['recipe'] == recipe and schedule['dataset_id'] == dataset_sha and
            schedule['loss'] == case['loss'] and schedule['lr_scale'] == 1 and schedule['ssim_weight'] == recipe['ssim_weight'], 'exact saved recipe/dataset')
    require(report['status'] == 'experimental-complete' and report['fullParity'] is False and report['artifactVerified'] is True and
            report['buildIdentity'] == build and report['datasetId'] == dataset_sha and report['iteration'] == 2 and report['gaussians'] == 1 and
            report['strategy'] == 'fixed-count' and report['loss'] == case['loss'] and report['ssimWeight'] == recipe['ssim_weight'] and
            type(report['device']) is str and report['device'], 'report state/identity')
    require(report['bufferBudgetBytes'] == 256*1024*1024 and 0 < report['peakBufferBytes'] <= report['bufferBudgetBytes'], 'GPU memory budget')
    for key in ('heldoutBefore','heldoutAfter'):
        require(len(report[key]) == 1 and report[key][0]['frame'] == 'holdout-13x19', 'holdout frame association')
        metric = report[key][0]
        require(type(metric['mse']) in (int,float) and math.isfinite(metric['mse']) and metric['mse'] >= 0 and
                type(metric['ssim']) in (int,float) and math.isfinite(metric['ssim']), 'holdout finite metrics')
    require([p['iteration'] for p in progress] == [1,2] and all(p['total'] == 2 and p['frame'] == 'train-17x15' for p in progress), 'actual step/frame trace')
    for p in progress:
        require(type(p['loss']) in (int,float) and math.isfinite(p['loss']), 'finite progress loss')
        require(all(p[k] == 0 for k in ('depthLoss','scaleRegularizationLoss','opacityRegularizationLoss')), 'no additional loss terms')
        if case['mode'] is not None:
            require(p['rgbLoss'] is None and p['lossScope'] == 'coupled-photometric-plus-auxiliary-alpha' and p['maskedLoss'] == p['loss'], 'masked scalar scope')
        else: require('maskedLoss' not in p and p['rgbLoss'] == p['loss'], 'unchanged unmasked progress')
    if case['mode'] is not None:
        require(report['maskedLossRecipe'] == recipe['masked_loss'] and report['maskedCLIQualified'] is False and
                report['continuationSupported'] is False and report['heldoutEvaluationScope'] == 'unmasked-full-image-with-recipe-background', 'masked unsupported/metric claims')
    else:
        require(not {'maskedLossRecipe','maskedCLIQualified','continuationSupported'} & report.keys(), 'unmasked report unchanged')
    mapping = {'xyz':['x','y','z'],'sh0':['f_dc_0','f_dc_1','f_dc_2'],'scaling':['scale_0','scale_1','scale_2'],
               'rotation':['rot_0','rot_1','rot_2','rot_3'],'opacity':['opacity']}
    for group, props in mapping.items():
        require(struct.pack('<'+'f'*len(props),*(exported[p] for p in props)) == cp['words']['scene.'+group], 'PLY/checkpoint raw agreement '+group)
    changed = [g for g in GROUPS if cp['words']['scene.'+g] != struct.pack('<'+'f'*len(SEED[g]),*SEED[g])]
    if case['zero']:
        require(not changed and all(v == 0 for n,a in cp['arrays'].items() if n.startswith(('m.','v.')) for v in a), 'zero-weight parameters/moments must remain unchanged')
        require(all(p['loss'] == 0 for p in progress), 'zero-weight loss must be zero')
    else:
        require('sh0' in changed and any(v != 0 for v in cp['arrays']['m.sh0']) and any(v > 0 for v in cp['arrays']['v.sh0']), 'real nonzero SH parameter and Adam-moment update required')
    return {'changed_groups':changed,'checkpoint_sha256':cp['sha256'],
            'losses':[p['loss'] for p in progress], 'holdout_before':report['heldoutBefore'], 'holdout_after':report['heldoutAfter'],
            'loss_decreased_diagnostic':progress[-1]['loss'] < progress[0]['loss'], 'full_parity':False,'cuda_checkpoint_transfer':False}
