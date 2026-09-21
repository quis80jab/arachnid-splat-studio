"""Extract verbatim pinned DepthConsistency kernels, without PriorDepth work."""
from normal_consistency_common import ROOT, PIN, excerpt, sha, verify_sources

CU = 'src/training/kernels/normal_consistency_loss.cu'
HPP = 'src/training/kernels/normal_consistency_loss.hpp'
NORMAL = 'src/training/kernels/normal_loss.hpp'
WARP = 'src/training/include/lfs/core/warp_reduce.cuh'


def prepare_source():
    inventory = verify_sources()
    raw = {s['path']: (ROOT / s['snapshot']).read_text() for s in inventory['files']}
    records = []
    def record(path, symbol, text, first, last, compiled=True):
        records.append(dict(path=path, symbol=symbol, text=text, start_line=first, end_line=last,
                            source_sha256=sha(raw[path].encode()), excerpt_sha256=sha(text.encode()), compiled=compiled))
        return text
    def take(path, symbol, start=None, semicolon=False, compiled=True):
        text, first, last = excerpt(raw[path], symbol, start, semicolon)
        return record(path, symbol, text, first, last, compiled)
    def line(path, token):
        rows = [(i, text) for i, text in enumerate(raw[path].splitlines(), 1) if token in text]
        if len(rows) != 1:
            raise ValueError('Ambiguous constant ' + token)
        i, text = rows[0]
        return record(path, token, text, i, i)
    glue = '''// Authored include/type-construction/namespace glue; not pinned math.
#include <cuda/std/cstdint>
static_assert(sizeof(float)==4 && sizeof(double)==8 && sizeof(size_t)==8);
static_assert(sizeof(float3)==12 && alignof(float3)==4);
__device__ __forceinline__ float3 make_float3(float x,float y,float z) { return float3{x,y,z}; }
'''
    parts = ['// SPDX-License-Identifier: GPL-3.0-or-later\n// Pin ' + PIN, glue,
             'namespace lfs::core::warp_ops {', take(WARP, 'warp_reduce_sum(', 'template <typename T>'),
             take(WARP, 'block_reduce_sum(', 'template <typename T>'), '}',
             'namespace lfs::training::kernels {', take(HPP, 'namespace normal_consistency_slots')]
    for name in ('kNormalConsistencyMinAlpha', 'kNormalConsistencyMaxRelDepthJump',
                 'kNormalConsistencyMinValidCount', 'kNormalConsistencyMinValidWeight'):
        parts.append(line(HPP, 'constexpr float ' + name + ' ='))
    parts += [line(NORMAL, 'constexpr float kNormalLossMinRenderNorm ='),
              'namespace { namespace slots = normal_consistency_slots;']
    for name in ('kThreadsPerBlock', 'kMaxBlocks', 'kStatCount', 'kLossStatCount',
                 'kMinExpectedDepth', 'kMinCrossNormSq'):
        parts.append(line(CU, name + ' ='))
    parts += [take(CU, 'effective_alpha(', 'template <bool Weighted>'),
              take(CU, 'struct Intrinsics', semicolon=True),
              take(CU, 'pixel_ray(', '__device__'), take(CU, 'expected_depth_at(', '__device__'),
              take(CU, 'struct DepthNormalSample', semicolon=True),
              take(CU, 'load_depth_normal_sample(', '__device__'),
              take(CU, 'struct ConsistencySample', semicolon=True), take(CU, 'load_sample(', '__device__'),
              take(CU, 'accumulate_depth_normal_backward(', 'template <typename Sample>'),
              take(CU, 'reduce_and_store(', 'template <int N>'), take(CU, 'reduce_block_partials(', 'template <int N>'),
              take(CU, 'consistency_stats_kernel(', 'template <bool Weighted>'),
              take(CU, 'consistency_finalize_stats_kernel(', '__global__'),
              take(CU, 'consistency_grad_kernel(', 'template <bool Weighted>'),
              take(CU, 'consistency_finalize_loss_kernel(', '__global__'), '}', '}']
    for name, start in [('consistency_block_count(', None), ('normal_consistency_partial_count(', None),
                        ('launch_normal_consistency_loss_impl(', 'template <bool Weighted>'),
                        ('void launch_normal_consistency_loss(', None)]:
        take(CU, name, start, compiled=False)
    symbols = {}
    for weight in ('false', 'true'):
        suffix = '_weighted' if weight == 'true' else '_unweighted'
        for name in ('stats', 'grad'):
            symbols[name + suffix] = '&lfs::training::kernels::consistency_' + name + '_kernel<' + weight + '>'
    for name in ('stats', 'loss'):
        symbols['finalize_' + name] = '&lfs::training::kernels::consistency_finalize_' + name + '_kernel'
    source = '\n\n'.join(parts) + '\n'
    return dict(pinned_ref=PIN, text=source, sha256=sha(source.encode()), excerpts=records,
                symbols=symbols, sources=inventory['files'], authored_device_glue=glue,
                authored_device_glue_sha256=sha(glue.encode()),
                authority='Four unmodified kernel bodies and all required helpers/constants. Six weighted/unweighted symbols. Authored float3 construction/include/namespace glue. Original host wrappers retained verbatim but NOT executed. No PriorDepth kernels.')
