// Authored hardware-arithmetic probe (second pass) for sm_75 under --use_fast_math. NOT pinned LichtFeld math.
// Structural tests of ex2.approx.ftz.f32 / lg2.approx.ftz.f32 after the first capture refuted the naive
// "2^floor(x) * T[frac]" and "fadd.rn(e, T[m])" decompositions.
#include <cuda/std/cstdint>
__device__ __forceinline__ float ex2_approx(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float lg2_approx(float x) { float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ unsigned hash32(unsigned x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
__device__ __forceinline__ float scale_pow2(float t, int i) {
    unsigned ut = __float_as_uint(t); if (ut == 0u) return 0.0f; int e = int((ut >> 23) & 255u) + i;
    if (e <= 0) return 0.0f;
    if (e >= 255) return __uint_as_float(0x7f800000u);
    return __uint_as_float((unsigned(e) << 23) | (ut & 0x7fffffu));
}
__device__ __forceinline__ unsigned bits(float f) { return __float_as_uint(f); }
// Words 0..: ex2 structure.
//  [0..1]  coarse samples: mismatch count of the frac/table model for even / odd floor(x)
//  [2..3]  coarse sample count even / odd
//  [4..15] mismatch count by |floor(x)| bin (0,1,2-3,4-7,8-15,16-31,32-63,64-127) even/odd interleaved? no: bins only (8 words 4..11)
//  [12..17] modulo-period model mismatches for q = 1..6 (reduce x by 2^q floor(x/2^q)), coarse samples with |x| < 120
//  [18..22] hardware - correctly rounded 2^x in ulps histogram {-2,-1,0,+1,+2} (coarse, |x|<120)
//  [23..27] same histogram for fine x in (-1,1)
//  [28]    count where hw == RZ(2^x) (double-based), [29] == RN, [30] == RU (all samples)
//  [31]    samples used for 18..30
extern "C" __global__ void ex2_structure(const float* T, unsigned* c, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    unsigned h = hash32(i * 7u + 1001u), h2 = hash32(i * 7u + 1002u);
    unsigned e = 96u + (h2 % 38u);                       // |x| in [2^-31, 2^7)
    float x = __uint_as_float((h & 0x007fffffu) | (e << 23) | ((h2 & 0x100u) << 23));
    float r = ex2_approx(x);
    double xd = double(x), id = floor(xd), fd = xd - id;
    int ii = int(id); double kd = fd * 8388608.0; bool coarse = (kd == floor(kd));
    if (coarse) {
        unsigned k = unsigned(kd); float m = scale_pow2(T[k], ii);
        unsigned odd = unsigned(ii & 1);
        atomicAdd(&c[2 + odd], 1u);
        if (bits(r) != bits(m)) {
            atomicAdd(&c[0 + odd], 1u);
            int a = ii < 0 ? -ii : ii; unsigned bin = a == 0 ? 0u : a == 1 ? 1u : a < 4 ? 2u : a < 8 ? 3u : a < 16 ? 4u : a < 32 ? 5u : a < 64 ? 6u : 7u;
            atomicAdd(&c[4 + bin], 1u);
        }
        if (fabs(xd) < 120.0) {
            for (int q = 1; q <= 6; ++q) {
                double period = double(1 << q);
                double base = period * floor(xd / period);
                float reduced = float(xd - base);           // exact: fewer bits than x
                float mq = scale_pow2(ex2_approx(reduced), int(base));
                if (bits(r) != bits(mq)) atomicAdd(&c[12 + q - 1], 1u);
            }
        }
    }
    if (fabs(xd) < 120.0) {
        double exact = exp2(xd);                              // binary64 exp2: error far below 2^-24 relative
        float rn = float(exact);                              // RN
        float rz = __double2float_rz(exact), ru = __double2float_ru(exact);
        int d = (int(bits(r)) - int(bits(rn)));
        unsigned slot = d <= -2 ? 0u : d == -1 ? 1u : d == 0 ? 2u : d == 1 ? 3u : 4u;
        if (coarse) atomicAdd(&c[18 + slot], 1u); else atomicAdd(&c[23 + slot], 1u);
        if (bits(r) == bits(rz)) atomicAdd(&c[28], 1u);
        if (bits(r) == bits(rn)) atomicAdd(&c[29], 1u);
        if (bits(r) == bits(ru)) atomicAdd(&c[30], 1u);
        atomicAdd(&c[31], 1u);
    }
}
// Per-fraction integer-part masks: 64 coarse fractions f = k*2^-23 with k a multiple of 128 (so i+f is exact for |i| < 128);
// for i in [-126,126], bit (i+126) set when ex2(i+f)*2^-i != ex2(f). Output: 64 fractions x 8 words (253 bits) + k values.
extern "C" __global__ void ex2_integer_masks(unsigned* masks, unsigned* ks, unsigned n_fracs) {
    unsigned f_idx = blockIdx.x * blockDim.x + threadIdx.x; if (f_idx >= n_fracs) return;
    unsigned k = (hash32(f_idx * 13u + 77u) % 65536u) * 128u;   // multiple of 128 in [0, 2^23)
    ks[f_idx] = k;
    float f = __uint2float_rn(k) * 0x1p-23f;
    float base = ex2_approx(f);
    for (int w = 0; w < 8; ++w) masks[f_idx * 8 + w] = 0u;
    for (int ii = -126; ii <= 126; ++ii) {
        float x = float(ii) + f;                               // exact
        float r = ex2_approx(x);
        float m = scale_pow2(base, ii);
        if (bits(r) != bits(m)) { unsigned b = unsigned(ii + 126); masks[f_idx * 8 + b / 32] |= 1u << (b % 32); }
    }
}
// lg2 rounding-direction candidates: r vs RZ/RD/RU/RN of (e + T0[m]) in binary64; plus vs correctly rounded log2.
//  [32..35] mismatches RZ/RD/RU/RN, [36] samples; [37..41] hw - RN(log2 exact) ulps histogram; [42] == RZ(exact) [43] == RN(exact) [44] == RU(exact)
//  [45..48] same four candidate mismatches restricted to exponent 0..7 (FastGS logf domain), [49] samples in that domain
extern "C" __global__ void lg2_structure(const float* T, unsigned* c, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    unsigned h = hash32(i * 3u + 2005u), h2 = hash32(i * 3u + 2006u);
    unsigned e = 1u + (h2 % 254u), m = h & 0x007fffffu;
    float x = __uint_as_float(m | (e << 23));
    float r = lg2_approx(x);
    double s = double(int(e) - 127) + double(T[m]);
    float cz = __double2float_rz(s), cd = __double2float_rd(s), cu = __double2float_ru(s), cn = float(s);
    bool dom = (e >= 127u && e < 135u);
    if (bits(r) != bits(cz)) { atomicAdd(&c[32], 1u); if (dom) atomicAdd(&c[45], 1u); }
    if (bits(r) != bits(cd)) { atomicAdd(&c[33], 1u); if (dom) atomicAdd(&c[46], 1u); }
    if (bits(r) != bits(cu)) { atomicAdd(&c[34], 1u); if (dom) atomicAdd(&c[47], 1u); }
    if (bits(r) != bits(cn)) { atomicAdd(&c[35], 1u); if (dom) atomicAdd(&c[48], 1u); }
    atomicAdd(&c[36], 1u); if (dom) atomicAdd(&c[49], 1u);
    double exact = log2(double(x));
    float rn = float(exact); int d = int(bits(r)) - int(bits(rn));
    unsigned slot = d <= -2 ? 0u : d == -1 ? 1u : d == 0 ? 2u : d == 1 ? 3u : 4u;
    atomicAdd(&c[37 + slot], 1u);
    if (bits(r) == bits(__double2float_rz(exact))) atomicAdd(&c[42], 1u);
    if (bits(r) == bits(rn)) atomicAdd(&c[43], 1u);
    if (bits(r) == bits(__double2float_ru(exact))) atomicAdd(&c[44], 1u);
}
// lg2 second table: lg2.approx of 0.5*1.m (exponent -1). Together with T0 this bounds the internal value near m -> 2.
extern "C" __global__ void lg2_table_em1(float* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    out[i] = lg2_approx(__uint_as_float(0x3f000000u | i));
}
// Tables re-captured in this run (same kernels as the first probe) so the structure checks read device memory.
extern "C" __global__ void ex2_table(float* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    out[i] = ex2_approx(__uint2float_rn(i) * 0x1p-23f);
}
extern "C" __global__ void lg2_table(float* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    out[i] = lg2_approx(__uint_as_float(0x3f800000u | i));
}
