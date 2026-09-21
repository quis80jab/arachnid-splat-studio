// Authored hardware-arithmetic probe for sm_75 under --use_fast_math. NOT pinned LichtFeld math.
#include <cuda/std/cstdint>
extern "C" __global__ void rcp_table(float* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    out[i] = 1.0f / __uint_as_float(0x3f800000u | i);   // fast-math: rcp.approx.ftz.f32 of every mantissa in [1,2)
}
__device__ __forceinline__ unsigned hash32(unsigned x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
__device__ __forceinline__ float table_rcp(const float* table, float b) {
    // reference model of rcp.approx via the captured mantissa table and exponent arithmetic (normal b only)
    unsigned ub = __float_as_uint(b), sign = ub & 0x80000000u, e = (ub >> 23) & 0xffu, m = ub & 0x7fffffu;
    unsigned r = __float_as_uint(table[m]);                  // rcp of 1.m in (0.5, 1]
    int re = int((r >> 23) & 0xffu) - (int(e) - 127);        // scale by 2^-(e-127)
    if (re <= 0 || re >= 255) return __uint_as_float(sign | 0x7f800000u); // out of model (flag separately)
    return __uint_as_float(sign | (unsigned(re) << 23) | (r & 0x7fffffu));
}
extern "C" __global__ void div_composition_check(const float* table, unsigned* counters, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    unsigned ha = hash32(i * 2u + 1u), hb = hash32(i * 2u + 2u);
    float a = __uint_as_float((ha & 0x007fffffu) | ((100u + (ha >> 24) % 56u) << 23));   // normal, exponents 100..155
    float b = __uint_as_float((hb & 0x007fffffu) | ((100u + (hb >> 24) % 56u) << 23));
    float d = a / b;                          // fast-math division as the pinned encode compiles it
    float r = 1.0f / b;                       // fast-math reciprocal
    float m = a * r;                          // hypothesis: div.approx == fmul(a, rcp.approx(b))
    if (__float_as_uint(d) != __float_as_uint(m)) { if (atomicAdd(&counters[0], 1u) == 0u) { counters[1] = __float_as_uint(a); counters[2] = __float_as_uint(b); } }
}
extern "C" __global__ void rcp_scaling_check(const float* table, unsigned* counters, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    unsigned h = hash32(i + 7777u);
    float x = __uint_as_float((h & 0x007fffffu) | ((30u + (h >> 24) % 196u) << 23));      // exponents 30..225
    float r = 1.0f / x;
    float t = table_rcp(table, x);
    if (__float_as_uint(r) != __float_as_uint(t)) { if (atomicAdd(&counters[3], 1u) == 0u) counters[4] = __float_as_uint(x); }
}
extern "C" __global__ void encode_expression_check(const float* table, unsigned* counters, unsigned n) {
    // The pinned DeviceCodec16::encode expression, verbatim, versus the table model of it.
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    unsigned h1 = hash32(i * 3u + 11u), h2 = hash32(i * 3u + 12u), h3 = hash32(i * 3u + 13u);
    float lo = __uint_as_float((h1 & 0x007fffffu) | ((110u + (h1 >> 24) % 30u) << 23));
    float hi = lo + __uint_as_float((h2 & 0x007fffffu) | ((110u + (h2 >> 24) % 30u) << 23));
    float v = lo + (hi - lo) * (float(h3 & 0xffffffu) / 16777216.0f);
    const float range = fmaxf(hi - lo, 1e-20f);
    const float qf = fminf(fmaxf(roundf(65535.0f * (v - lo) / range), 0.0f), 65535.0f);
    // model: fmul_rn(65535*(v-lo)) then fmul_rn(num, rcp_table(range)), then roundf/clamp
    float num = 65535.0f * (v - lo);
    float qm = fminf(fmaxf(roundf(num * table_rcp(table, range)), 0.0f), 65535.0f);
    if (__float_as_uint(qf) != __float_as_uint(qm)) { if (atomicAdd(&counters[5], 1u) == 0u) { counters[6] = __float_as_uint(v); counters[7] = __float_as_uint(lo); counters[8] = __float_as_uint(hi); } }
}
