#!/usr/bin/env python3
"""Extract exact production kernel definitions and make one explicit Adam port."""
import difflib,json
from probe import ROOT,LF,sha

original=ROOT/'snapshot/src/training/kernels/pruning_kernels.cu'
text=original.read_text()
names=['compute_dead_mask_kernel','compute_near_zero_rotation_mask_kernel']
kernels=[]; locations=[]
for name in names:
    start=text.index('    __global__ void '+name)
    brace=text.index('{',start); depth=1; end=brace+1
    while depth:
        depth += (text[end]=='{')-(text[end]=='}'); end+=1
    kernels.append(text[start:end])
    locations.append({'name':name,'source':str(LF/'src/training/kernels/pruning_kernels.cu'),
                      'first_line':text[:start].count('\n')+1,'last_line':text[:end].count('\n')+1,
                      'exact_definition_sha256':__import__('hashlib').sha256(text[start:end].encode()).hexdigest()})
license=text[:text.index('#include')]
(ROOT/'src/pruning_device_exact.cuh').write_text(license+
    '// EXACT production definitions, extracted by prepare.py; host wrappers are tested separately.\n'+
    '#include <cuda_runtime.h>\n#include <cstddef>\n#include <cstdint>\n'+
    'namespace lfs::training::pruning {\n'+'\n\n'.join(kernels)+'\n}\n')
(ROOT/'artifacts/extraction.json').write_text(json.dumps(locations,indent=2)+'\n')

port=ROOT/'src/adam-min-port';port.mkdir(exist_ok=True)
for f in ['adam_api.h','optimizer_config.h','adam_kernels.cuh']:
    src=ROOT/'snapshot/src/training/rasterization/fastgs/optimizer/include'/f
    content=src.read_text()
    if f=='adam_kernels.cuh':
        old='in_range ? min(n_attr, kMaxAttr) : 0'
        assert content.count(old)==1
        content=content.replace(old,'in_range ? (n_attr < kMaxAttr ? n_attr : kMaxAttr) : 0')
        patch=''.join(difflib.unified_diff(src.read_text().splitlines(True),content.splitlines(True),
            fromfile='original/adam_kernels.cuh',tofile='isolated-port/adam_kernels.cuh'))
        (ROOT/'artifacts/adam-min.patch').write_text(patch)
    (port/f).write_text(content)
(port/'adam_api.cu').write_bytes((ROOT/'snapshot/src/training/rasterization/fastgs/optimizer/src/adam_api.cu').read_bytes())
print('Extracted unchanged pruning definitions; created one-line isolated Adam min port.')
