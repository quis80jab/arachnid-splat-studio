// Authored hardware-arithmetic probe (third pass) for sm_75 under --use_fast_math. NOT pinned LichtFeld math.
// After pass 2 showed ex2.approx.ftz.f32(i + f) == 2^i * ex2(f) for every integer i >= 0 and for NO integer i < 0
// (all-or-nothing per fraction), this pass captures the negative-fraction table and tests the negative-input models.
#include <cuda/std/cstdint>
__device__ __forceinline__ float ex2_approx(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float lg2_approx(float x) { float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float rcp_approx(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ unsigned hash32(unsigned x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
__device__ __forceinline__ unsigned bits(float f) { return __float_as_uint(f); }
__device__ __forceinline__ float scale_pow2(float t, int i) {
    unsigned ut = __float_as_uint(t); if (ut == 0u) return 0.0f; int e = int((ut >> 23) & 255u) + i;
    if (e <= 0) return 0.0f;
    if (e >= 255) return __uint_as_float(0x7f800000u);
    return __uint_as_float((unsigned(e) << 23) | (ut & 0x7fffffu));
}
// Positive-fraction table (pass 1) and NEGATIVE-fraction table: ex2 of -k*2^-23 for k in [0, 2^23), i.e. g in (-1, 0].
extern "C" __global__ void ex2_table(float* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    out[i] = ex2_approx(__uint2float_rn(i) * 0x1p-23f);
}
extern "C" __global__ void ex2_table_neg(float* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    out[i] = ex2_approx(-(__uint2float_rn(i) * 0x1p-23f));
}
extern "C" __global__ void lg2_table(float* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    out[i] = lg2_approx(__uint_as_float(0x3f800000u | i));
}
extern "C" __global__ void lg2_table_em1(float* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    out[i] = lg2_approx(__uint_as_float(0x3f000000u | i));
}
// Counter layout (groups of 4 = [neg coarse, neg fine, pos coarse, pos fine] mismatch counts):
//  [0..3]   sample counts
//  [4..7]   floor model: 2^floor(x) * Tpos[trunc23(frac)]
//  [8..11]  trunc-toward-zero model: 2^trunc(x) * (g>=0 ? Tpos[trunc23(g)] : Tneg[trunc23(-g)])
//  [12..15] trunc-toward-zero model with ROUND-to-nearest of the fraction index (carry into the integer)
//  [16..19] reciprocal model: rcp.approx(ex2(-x))
//  [20..23] reciprocal model: __frcp_rn(ex2(-x))
//  [24..27] IEEE 1.0f/ex2(-x) computed with __fdiv_rn
//  [28..31] trunc-toward-zero model where fine bits are truncated at 2^-24 instead (Tneg/Tpos indexed by trunc(|g|*2^24)/2 -> parity dropped): informational
//  [32]     first mismatch x/obs/model for the trunc-toward-zero model (neg fine), [33..35]
//  [36..39] lg2 RZ(e+T0) mismatches split: e<0 coarse? no: [36] e<0, [37] e in [0,8), [38] e>=8; [39] samples e<0
//  [40..41] lg2 RZ(e+Lhat) mismatches (Lhat = 1 + lg2_em1[m] when T0[m] >= 0.5 else T0[m], in binary64): [40] e<0, [41] e>=8
extern "C" __global__ void ex2_models(const float* Tpos, const float* Tneg, unsigned* c, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    unsigned h = hash32(i * 7u + 3001u), h2 = hash32(i * 7u + 3002u);
    unsigned e = 96u + (h2 % 38u);
    float x = __uint_as_float((h & 0x007fffffu) | (e << 23) | ((h2 & 0x100u) << 23));
    float r = ex2_approx(x);
    double xd = double(x), fl = floor(xd), fd = xd - fl;
    double kd = fd * 8388608.0; bool coarse = (kd == floor(kd));
    unsigned group = (x < 0.0f ? 0u : 2u) + (coarse ? 0u : 1u);
    atomicAdd(&c[group], 1u);
    // floor model
    { unsigned k = unsigned(floor(kd)); float m = scale_pow2(Tpos[k], int(fl)); if (bits(r) != bits(m)) atomicAdd(&c[4 + group], 1u); }
    // trunc toward zero
    double tz = trunc(xd), g = xd - tz;                       // g in (-1, 1), sign of x
    { double ag = fabs(g) * 8388608.0; unsigned k = unsigned(floor(ag)); float t = g >= 0.0 ? Tpos[k] : Tneg[k];
      float m = scale_pow2(t, int(tz)); if (bits(r) != bits(m)) { atomicAdd(&c[8 + group], 1u);
        if (group == 1u && atomicAdd(&c[32], 1u) == 0u) { c[33] = bits(x); c[34] = bits(r); c[35] = bits(m); } } }
    { double ag = fabs(g) * 8388608.0; double kr = floor(ag + 0.5); int tzi = int(tz); unsigned k = unsigned(kr);
      if (k == 8388608u) { k = 0u; tzi += (g >= 0.0 ? 1 : -1); }
      float t = g >= 0.0 ? Tpos[k] : Tneg[k]; float m = scale_pow2(t, tzi); if (bits(r) != bits(m)) atomicAdd(&c[12 + group], 1u); }
    { float m = rcp_approx(ex2_approx(-x)); if (bits(r) != bits(m)) atomicAdd(&c[16 + group], 1u); }
    { float m = __frcp_rn(ex2_approx(-x)); if (bits(r) != bits(m)) atomicAdd(&c[20 + group], 1u); }
    { float m = __fdiv_rn(1.0f, ex2_approx(-x)); if (bits(r) != bits(m)) atomicAdd(&c[24 + group], 1u); }
    { double ag = fabs(g) * 16777216.0; unsigned k24 = unsigned(floor(ag)); unsigned k = k24 >> 1; float t = g >= 0.0 ? Tpos[k] : Tneg[k];
      float m = scale_pow2(t, int(tz)); if (bits(r) != bits(m)) atomicAdd(&c[28 + group], 1u); }
}
extern "C" __global__ void lg2_models(const float* T0, const float* Tm1, unsigned* c, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    unsigned h = hash32(i * 3u + 4005u), h2 = hash32(i * 3u + 4006u);
    unsigned e = 1u + (h2 % 254u), m = h & 0x007fffffu;
    float x = __uint_as_float(m | (e << 23));
    float r = lg2_approx(x);
    int ee = int(e) - 127;
    float cz = __double2float_rz(double(ee) + double(T0[m]));
    unsigned slot = ee < 0 ? 36u : ee < 8 ? 37u : 38u;
    if (bits(r) != bits(cz)) atomicAdd(&c[slot], 1u);
    if (ee < 0) atomicAdd(&c[39], 1u);
    double lhat = T0[m] >= 0.5f ? 1.0 + double(Tm1[m]) : double(T0[m]);
    float cz2 = __double2float_rz(double(ee) + lhat);
    if (bits(r) != bits(cz2)) { if (ee < 0) atomicAdd(&c[40], 1u); else if (ee >= 8) atomicAdd(&c[41], 1u); }
}
