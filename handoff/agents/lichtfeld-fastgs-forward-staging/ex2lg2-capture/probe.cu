// Authored hardware-arithmetic probe for sm_75 under --use_fast_math. NOT pinned LichtFeld math.
// Captures the MUFU.EX2 / MUFU.LG2 behaviour that the pinned FastGS forward reaches through
// expf/__expf (ex2.approx.ftz.f32 of x*log2e) and logf (lg2.approx.ftz.f32 times ln2), and
// tests candidate table decompositions on the device before any table is relied upon.
#include <cuda/std/cstdint>
__device__ __forceinline__ float ex2_approx(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float lg2_approx(float x) { float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ unsigned hash32(unsigned x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
// ex2 table: ex2.approx.ftz.f32 of every dyadic fraction k*2^-23 in [0,1) (input exact in binary32).
extern "C" __global__ void ex2_table(float* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    out[i] = ex2_approx(__uint2float_rn(i) * 0x1p-23f);
}
// lg2 table: lg2.approx.ftz.f32 of every binary32 mantissa 1.m (exponent 0).
extern "C" __global__ void lg2_table(float* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    out[i] = lg2_approx(__uint_as_float(0x3f800000u | i));
}
// Scale a table value t in [1,2) by 2^i with FTZ semantics (results below 2^-126 flush to +0).
__device__ __forceinline__ float scale_pow2(float t, int i) {
    unsigned ut = __float_as_uint(t); int e = int((ut >> 23) & 255u) + i;
    if (e <= 0) return 0.0f;
    if (e >= 255) return __uint_as_float(0x7f800000u);
    return __uint_as_float((unsigned(e) << 23) | (ut & 0x7fffffu));
}
__device__ __forceinline__ void first(unsigned* c, unsigned slot, float x, float observed, float model) {
    if (atomicAdd(&c[slot], 1u) == 0u) { c[slot + 1] = __float_as_uint(x); c[slot + 2] = __float_as_uint(observed); c[slot + 3] = __float_as_uint(model); }
}
// Random x with |x| in [2^-31, 2^8): exact integer/fraction split in binary64 (x has <= 24 significant bits).
extern "C" __global__ void ex2_checks(const float* T, unsigned* c, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    unsigned h = hash32(i * 7u + 101u), h2 = hash32(i * 7u + 102u);
    unsigned e = 96u + (h2 % 39u);                       // 2^-31 .. 2^7
    float x = __uint_as_float((h & 0x007fffffu) | (e << 23) | ((h2 & 0x100u) << 23));
    float r = ex2_approx(x);
    double xd = double(x), id = floor(xd), fd = xd - id;   // exact
    int ii = int(id);
    double kd = fd * 8388608.0;
    unsigned k_tr = unsigned(floor(kd));
    double kr = floor(kd + 0.5); unsigned k_rn = unsigned(kr); int i_rn = ii; if (k_rn == 8388608u) { k_rn = 0u; i_rn = ii + 1; }
    bool fine = (kd != floor(kd));                       // fraction has bits below 2^-23
    float m_tr = scale_pow2(T[k_tr], ii), m_rn = scale_pow2(T[k_rn], i_rn);
    float fi = floorf(x), ff = x - fi;                   // binary32 fraction (rounded)
    unsigned kA = unsigned(ff * 8388608.0f); if (kA >= 8388608u) kA = 8388607u;
    float m_A = scale_pow2(T[kA], int(fi));
    if (fine) atomicAdd(&c[12], 1u);
    if (__float_as_uint(r) != __float_as_uint(m_tr)) { first(c, 0, x, r, m_tr); if (!fine) atomicAdd(&c[13], 1u); else atomicAdd(&c[15], 1u); }
    if (__float_as_uint(r) != __float_as_uint(m_rn)) { first(c, 4, x, r, m_rn); if (fine) atomicAdd(&c[14], 1u); }
    if (__float_as_uint(r) != __float_as_uint(m_A)) first(c, 8, x, r, m_A);
}
// Source-level expf/__expf under --use_fast_math versus ex2.approx.ftz.f32(x * log2e).
extern "C" __global__ void expf_checks(unsigned* c, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    unsigned h = hash32(i * 5u + 303u);
    float x = (float(h & 0xffffffu) / 16777216.0f - 0.5f) * 200.0f;   // [-100, 100)
    float a = expf(x), b = ex2_approx(x * 1.4426950408889634f), cc = __expf(x);
    if (__float_as_uint(a) != __float_as_uint(b)) first(c, 16, x, a, b);
    if (__float_as_uint(cc) != __float_as_uint(b)) first(c, 20, x, cc, b);
    // FastGS argument shapes: expf(2*s) with s <= 20, expf(-raw) for the sigmoid, __expf(-sigma).
    float s = (float(h >> 8 & 0xffffu) / 65536.0f) * 40.0f - 20.0f;
    float a2 = expf(2.0f * s), b2 = ex2_approx((2.0f * s) * 1.4426950408889634f);
    if (__float_as_uint(a2) != __float_as_uint(b2)) first(c, 24, s, a2, b2);
}
// lg2.approx.ftz.f32 of random normals versus fadd.rn(exponent, T[mantissa]); logf versus lg2*ln2.
extern "C" __global__ void lg2_checks(const float* T, unsigned* c, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    unsigned h = hash32(i * 3u + 505u), h2 = hash32(i * 3u + 506u);
    unsigned e = 1u + (h2 % 254u);
    float x = __uint_as_float((h & 0x007fffffu) | (e << 23));
    float r = lg2_approx(x);
    float model = __fadd_rn(float(int(e) - 127), T[h & 0x007fffffu]);
    if (__float_as_uint(r) != __float_as_uint(model)) { first(c, 28, x, r, model); if (e >= 127u && e < 135u) atomicAdd(&c[32], 1u); }
    if (e >= 127u && e < 135u) atomicAdd(&c[33], 1u);
    float a = logf(x), b = lg2_approx(x) * 0.6931471805599453f, cc = __logf(x);
    if (__float_as_uint(a) != __float_as_uint(b)) first(c, 36, x, a, b);
    if (__float_as_uint(cc) != __float_as_uint(b)) first(c, 40, x, cc, b);
    // FastGS argument shape: logf(opacity * 255) with opacity in (1/255, 1].
    float op = 0.00392156862f + (float(h2 & 0xffffffu) / 16777216.0f) * (1.0f - 0.00392156862f);
    float a3 = logf(op * 255.0f), b3 = lg2_approx(op * 255.0f) * 0.6931471805599453f;
    if (__float_as_uint(a3) != __float_as_uint(b3)) first(c, 44, op, a3, b3);
    // Alternative lg2 model: single rounding of the exact e + T[m] sum in binary64 (differs from fadd.rn only if the table value carries no extra bits; recorded for the report).
    float model2 = float(double(int(e) - 127) + double(T[h & 0x007fffffu]));
    if (__float_as_uint(r) != __float_as_uint(model2)) atomicAdd(&c[48], 1u);
}
