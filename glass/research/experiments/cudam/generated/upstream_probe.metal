#include <metal_stdlib>
using namespace metal;
// SIMD utility stubs for warp-level operations
inline uint simd_ballot(bool predicate) {
    // Implementation placeholder
    return predicate ? 0xFFFFFFFF : 0;
}
inline bool simd_all(bool predicate) {
    // Implementation placeholder
    return predicate;
}
inline bool simd_any(bool predicate) {
    // Implementation placeholder
    return predicate;
}
inline uint simd_shuffle(uint value, uint lane) {
    // Implementation placeholder
    return value;
}
inline uint simd_shuffle_up(uint value, uint delta) {
    // Implementation placeholder
    return value;
}
inline uint simd_shuffle_down(uint value, uint delta) {
    // Implementation placeholder
    return value;
}
inline uint simd_shuffle_xor(uint value, uint mask) {
    // Implementation placeholder
    return value;
}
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
