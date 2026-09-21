#include <metal_stdlib>
using namespace metal;
// EXPERIMENTAL authored repair: full active 32-lane SIMD group only.
inline uint simd_ballot(bool p) { return uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(p))); }
inline bool simd_all(bool p) { return metal::simd_all(p); }
inline bool simd_any(bool p) { return metal::simd_any(p); }
inline uint simd_shuffle(uint v, uint lane) { return metal::simd_shuffle(v, lane); }
inline uint simd_shuffle_up(uint v, uint d) { return metal::simd_shuffle_up(v, d); }
inline uint simd_shuffle_down(uint v, uint d) { return metal::simd_shuffle_down(v, d); }
inline uint simd_shuffle_xor(uint v, uint mask) { return metal::simd_shuffle_xor(v, mask); }

// Handwritten dispatch fixture, not translated CUDA.
kernel void probe(device uint* out [[buffer(0)]],
                  constant uint& mode [[buffer(1)]],
                  uint tid [[thread_position_in_grid]],
                  uint lane [[thread_index_in_simdgroup]]) {
    bool p = mode == 0 ? false : mode == 1 ? true : ((lane + tid / 32) % 3 == 0);
    uint value = 100 + tid * 3;
    out[tid * 7 + 0] = ::simd_ballot(p);
    out[tid * 7 + 1] = ::simd_all(p);
    out[tid * 7 + 2] = ::simd_any(p);
    out[tid * 7 + 3] = ::simd_shuffle(value, 7u);
    out[tid * 7 + 4] = ::simd_shuffle_up(value, 1u);
    out[tid * 7 + 5] = ::simd_shuffle_down(value, 1u);
    out[tid * 7 + 6] = ::simd_shuffle_xor(value, 1u);
}
