/* SPDX-License-Identifier: GPL-3.0-or-later */
// Derivative-only port of kernel_utils.cuh:385-404 at 02f40876803a2cfb78c9602be2dc05a4e433280f.
// No geometry normal, mask, scalar-loss reduction, optimizer or CPU fallback.
// Slang 2026.5 integration MUST use -emit-spirv-via-glsl -fp-mode precise:
// direct SPIR-V drops NoContraction here. verify_staging.py audits all four ops.
struct Push { uint primitives; uint groups; uint elements; float weight; };
[[vk::push_constant]] ConstantBuffer<Push> pc;
[[vk::binding(0, 0)]] StructuredBuffer<uint> raw;
[[vk::binding(1, 0)]] StructuredBuffer<uint> seed;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> result;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> status;

bool finiteBits(uint v) { return (v & 0x7f800000u) != 0x7f800000u; }
bool subnormalBits(uint v) { return (v & 0x7f800000u) == 0 && (v & 0x007fffffu) != 0; }
bool positiveNormal(float v) {
    uint b = asuint(v);
    return (b & 0x80000000u) == 0 && (b & 0x7f800000u) != 0 && finiteBits(b);
}
void refuse(uint bit) { uint ignored; InterlockedOr(status[0], bit, ignored); }

[shader("compute")]
[numthreads(256, 1, 1)]
void normal_flatten_add_main(uint3 id : SV_DispatchThreadID) {
    for (uint row = id.x; row < pc.primitives; row += pc.groups * 256u) {
        uint base = row * 3u;
        uint3 sb = uint3(raw[base], raw[base + 1], raw[base + 2]);
        uint3 gb = uint3(seed[base], seed[base + 1], seed[base + 2]);
        // Copy as integer words, including unselected signed-zero/subnormal bits.
        result[base] = gb.x; result[base + 1] = gb.y; result[base + 2] = gb.z;
        if (!finiteBits(sb.x) || !finiteBits(sb.y) || !finiteBits(sb.z) ||
            !finiteBits(gb.x) || !finiteBits(gb.y) || !finiteBits(gb.z)) { refuse(1); continue; }
        // The pin's Windows Release uses --use_fast_math; other producer builds
        // need not. Do not guess raw-axis selection for subnormal values.
        if (subnormalBits(sb.x) || subnormalBits(sb.y) || subnormalBits(sb.z)) { refuse(2); continue; }
        float3 scale = asfloat(sb);
        uint axis = (scale.x <= scale.y && scale.x <= scale.z) ? 0u : (scale.y <= scale.z ? 1u : 2u);
        uint selected = axis == 0u ? gb.x : (axis == 1u ? gb.y : gb.z);
        if (subnormalBits(selected)) { refuse(2); continue; }
        precise float smin = axis == 0u ? scale.x : (axis == 1u ? scale.y : scale.z);
        // Keep source Float32 expression order; do not cancel 3/float(3*N),
        // clamp raw scale to the renderer cap, or clamp the final gradient.
        precise float factor = 3.0f * pc.weight;
        precise float activated = exp(smin);
        if (!positiveNormal(factor) || !positiveNormal(activated)) { refuse(4); continue; }
        precise float numerator = factor * activated;
        if (!positiveNormal(numerator)) { refuse(4); continue; }
        precise float delta = numerator / float(pc.elements);
        if (!positiveNormal(delta)) { refuse(4); continue; }
        precise float old = asfloat(selected);
        precise float sum = old + delta;
        uint bits = asuint(sum);
        // A backend may flush a subnormal cancellation result to zero. An exact
        // zero is valid only for exact opposite operands at this addition.
        if (!finiteBits(bits) || subnormalBits(bits) || (sum == 0 && old != -delta)) { refuse(4); continue; }
        result[base + axis] = bits;
    }
}
