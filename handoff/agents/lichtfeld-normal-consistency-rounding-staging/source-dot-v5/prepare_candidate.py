#!/usr/bin/env python3
"""Stage one generic PTX-supported dot3 change; no host or device execution."""
import difflib
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
BASE = H.parent / 'inline-atomic-v3/candidate'
CAP = H.parent / 'cuda-contributions-v4/prepared-v4/attempt'
OLD = 'float dot3(float3 a,float3 b){return add(add(mul(a.x,b.x),mul(a.y,b.y)),mul(a.z,b.z));}'
NEW = '''// Captured pinned CUDA PTX: round Y, fuse X, then fuse Z.
// This corrects the local operation graph only. Approximate division/sqrt and
// full-scene atomic order remain unqualified; no threshold/shape branches.
float dot3(float3 a,float3 b){
    float y=mul(a.y,b.y);
    float xy=ftz(checked(fma(ftz(a.x),ftz(b.x),y)));
    return ftz(checked(fma(ftz(a.z),ftz(b.z),xy)));
}'''


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare():
    out = H / 'candidate'
    out.mkdir(exist_ok=False)
    source = (BASE / 'normal_consistency.slang').read_text()
    if source.count(OLD) != 1:
        raise ValueError('Baseline dot3 changed')
    candidate = source.replace(OLD, NEW)
    (out / 'normal_consistency.slang').write_text(candidate)
    for name in ('normal_loss_soft64.slangh', 'normal_depth_tangent.slangh'):
        (out / name).write_bytes((BASE / name).read_bytes())
    patch = ''.join(difflib.unified_diff(source.splitlines(True), candidate.splitlines(True),
        fromfile=str(BASE / 'normal_consistency.slang'), tofile=str(out / 'normal_consistency.slang')))
    (H / 'incremental.patch').write_text(patch)
    ptx = (CAP / 'compiled.ptx').read_text().splitlines()
    ranges = [(1207, 1209), (1233, 1235), (1343, 1345), (1378, 1380), (1497, 1509)]
    anchors = [{'start': a, 'end': b, 'text': '\n'.join(ptx[a - 1:b])} for a, b in ranges]
    (H / 'source-anchors.json').write_text(json.dumps(dict(pin='02f40876803a2cfb78c9602be2dc05a4e433280f',
        ptx_path=str(CAP / 'compiled.ptx'), ptx_sha256=sha(CAP / 'compiled.ptx'), spans=anchors,
        scope='Dot/norm/ray-dot FMA order only; backend CUBIN equivalence was separately proved for old/new CUDA captures. No approximation or scheduler claim.'), indent=2) + '\n')
    (H / 'source-manifest.json').write_text(json.dumps(dict(
        inputs={str(p): sha(p) for p in [Path(__file__), *sorted(BASE.iterdir()), CAP / 'compiled.ptx',
            H.parent / 'cuda-contributions-v4/analysis-v2/ptx-dot-cpu-hypotheses.json',
            H.parent / 'source-ops-v2/site-audit-v1/all_division_and_dot_fma.json']},
        files={str(p): sha(p) for p in [*sorted(out.iterdir()), H / 'incremental.patch', H / 'source-anchors.json']},
        parent_build_identity_context='8ba461b44c524b1d20c2b5029948a1e36da5d8d83b566b9d36aedd6552f54b61',
        actual_patch_base='Unintegrated inline-atomic-v3 candidate; not parent production shader',
        host_changes=False, gpu_executed=False, request_sealed=False), indent=2) + '\n')
    print('Staged exactly one generic dot3 replacement; no host/build/device execution.')


if __name__ == '__main__':
    prepare()
