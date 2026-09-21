/* SPDX-License-Identifier: GPL-3.0-or-later */
// Pin 02f40876803a2cfb78c9602be2dc05a4e433280f. See MAC-MASK-ABI.md.
// MASK_PASS=0 loader primitive, 1 weights/auxiliary loss, 2 reduce, 3 background.
#ifndef MASK_PASS
#error Define MASK_PASS from 0 through 3.
#endif
struct Push {
    uint n, groups, mode, dtype;
    uint has_mask, has_roi, has_alpha, preparation;
    uint invert, layout, background, reserved;
    float power, scale, weight, threshold;
};
[[vk::push_constant]] ConstantBuffer<Push> pc;

#if MASK_PASS == 0
[[vk::binding(0,0)]] ByteAddressBuffer source;
[[vk::binding(1,0)]] RWByteAddressBuffer output;
[[vk::binding(2,0)]] RWByteAddressBuffer invalid;
void bad() { uint ignored; invalid.InterlockedOr(0, 1u, ignored); }
float normalized(uint i) {
    float v;
    if (pc.dtype == 0) v = asfloat(source.Load(i*4));
    else {
        uint byte = (source.Load((i/4)*4) >> ((i%4)*8)) & 255u;
        v = pc.dtype == 1 ? float(byte)/255.0f : (byte != 0 ? 1.0f : 0.0f);
    }
    if (!isfinite(v)) bad();
    if (pc.invert != 0) v = 1.0f-v;
    if (pc.preparation == 0) {
        v = clamp(v, 0.0f, 1.0f);
        if (pc.threshold > 0) v = v >= pc.threshold ? 1.0f : 0.0f;
    } else {
        // Camera has no clamp. Out-of-range float->byte conversion is refused.
        if (!isfinite(v) || v < 0 || v > 1) { bad(); v = 0; }
        if (pc.mode != 3) {
            if (pc.threshold > 0 && pc.threshold < 1)
                v = v >= pc.threshold ? 1.0f : 0.0f;
            v = v >= 0.5f ? 1.0f : 0.0f;
        } else v *= 255.0f;
    }
    return v;
}
[shader("compute")][numthreads(256,1,1)]
void mask_prepare_main(uint3 id:SV_DispatchThreadID) {
    if (pc.preparation == 0) {
        for (uint i=id.x; i<pc.n; i+=pc.groups*256) output.Store(i*4, asuint(normalized(i)));
    } else {
        // One writer per word, no racing byte stores and no shaderInt8 feature.
        for (uint word=id.x; word<(pc.n+3)/4; word+=pc.groups*256) {
            uint packed = 0;
            for (uint lane=0; lane<4; ++lane) {
                uint i=word*4+lane;
                if (i<pc.n) packed |= uint(normalized(i)) << (lane*8);
            }
            output.Store(word*4, packed); // deterministic zero tail bytes
        }
    }
}
#elif MASK_PASS == 1
[[vk::binding(0,0)]] ByteAddressBuffer mask;
[[vk::binding(1,0)]] StructuredBuffer<float> roi;
[[vk::binding(2,0)]] StructuredBuffer<float> alpha;
[[vk::binding(3,0)]] RWStructuredBuffer<float> photo;
[[vk::binding(4,0)]] RWStructuredBuffer<float> gradient;
[[vk::binding(5,0)]] RWStructuredBuffer<float> partial;
[[vk::binding(6,0)]] RWByteAddressBuffer invalid;
groupshared float sums[256];
void bad() { uint ignored; invalid.InterlockedOr(0, 1u, ignored); }
float raw(uint i) {
    if (pc.dtype == 0) return asfloat(mask.Load(i*4));
    return float((mask.Load((i/4)*4) >> ((i%4)*8)) & 255u);
}
[shader("compute")][numthreads(256,1,1)]
void mask_evaluate_main(uint3 id:SV_DispatchThreadID, uint3 tid:SV_GroupThreadID, uint3 gid:SV_GroupID) {
    float local = 0;
    for (uint i=id.x; i<pc.n; i+=pc.groups*256) {
        float m = pc.has_mask != 0 ? raw(i) : 0;
        float r = pc.has_roi != 0 ? roi[i] : 1;
        float a = pc.has_alpha != 0 ? alpha[i] : 0;
        // Stricter finite contract checks all supplied pixels, even masked-out
        // ones and disabled terms; no multiplication by zero hides NaN/Inf.
        if (!isfinite(m) || !isfinite(r) || !isfinite(a)) bad();
        float mf = pc.dtype == 0 ? m : (m != 0 ? 1.0f : 0.0f);
        float w = 1;
        if (pc.has_mask != 0 && (pc.mode == 1 || pc.mode == 2 || pc.mode == 3))
            w = pc.mode == 3 ? (m > 250 ? 1.0f : 0.0f) : mf;
        photo[i] = w*r;
        float g = 0, term = 0;
        if (pc.has_mask != 0 && pc.has_alpha != 0) {
            if ((pc.mode == 1 || pc.mode == 3) && pc.scale != 0) {
                float bg = pc.mode == 3 ? ((m >= 128 && m <= 250) ? 1.0f : 0.0f) : 1.0f-mf;
                // Preserve CUDA's piecewise shortcut, including power<=0 and
                // soft masks outside [0,1]; this is NOT simply pow(1-m,p).
                float pen;
                if (bg <= 0) pen = 0;
                else if (bg >= 1 && pc.power > 0) pen = 1;
                else pen = pow(bg, pc.power);
                pen *= r;
                g = pen*(pc.scale/float(pc.n));
                term = a*pen;
                if (!isfinite(bg) || !isfinite(pen)) bad();
            } else if (pc.mode == 4) {
                float diff = a-mf;
                float sign = diff > 0 ? 1.0f : (diff < 0 ? -1.0f : 0.0f);
                g = sign*r*(pc.weight/float(pc.n));
                term = abs(diff)*r;
                if (!isfinite(diff)) bad();
            }
        }
        gradient[i] = g;
        local += term;
        if (!isfinite(photo[i]) || !isfinite(g) || !isfinite(term) || !isfinite(local)) bad();
    }
    sums[tid.x] = local;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride=128; stride>0; stride>>=1) {
        if (tid.x < stride) {
            sums[tid.x] += sums[tid.x+stride];
            if (!isfinite(sums[tid.x])) bad();
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid.x == 0) partial[gid.x] = sums[0];
}
#elif MASK_PASS == 2
[[vk::binding(0,0)]] StructuredBuffer<float> partial;
[[vk::binding(1,0)]] RWStructuredBuffer<float> loss;
[[vk::binding(2,0)]] RWByteAddressBuffer invalid;
groupshared float sums[256];
void bad() { uint ignored; invalid.InterlockedOr(0, 1u, ignored); }
[shader("compute")][numthreads(256,1,1)]
void mask_reduce_main(uint3 tid:SV_GroupThreadID) {
    float v = 0;
    for (uint i=tid.x; i<pc.groups; i+=256) { v += partial[i]; if (!isfinite(v)) bad(); }
    sums[tid.x] = v;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride=128; stride>0; stride>>=1) {
        if (tid.x < stride) {
            sums[tid.x] += sums[tid.x+stride];
            if (!isfinite(sums[tid.x])) bad();
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid.x == 0) {
        float scale = pc.mode == 4 ? pc.weight : pc.scale;
        float result = 0;
        if (pc.has_mask != 0 && pc.has_alpha != 0 && (pc.mode == 1 || pc.mode == 3 || pc.mode == 4))
            result = scale*(sums[0]/float(pc.n));
        loss[0] = result;
        if (!isfinite(result)) bad();
    }
}
#elif MASK_PASS == 3
[[vk::binding(0,0)]] StructuredBuffer<float> grad_image;
[[vk::binding(1,0)]] StructuredBuffer<float> background;
[[vk::binding(2,0)]] RWStructuredBuffer<float> grad_alpha;
[[vk::binding(3,0)]] RWByteAddressBuffer invalid;
[shader("compute")][numthreads(256,1,1)]
void mask_background_main(uint3 id:SV_DispatchThreadID) {
    for (uint i=id.x; i<pc.n; i+=pc.groups*256) {
        float sum = 0;
        bool ok = true;
        for (uint c=0; c<3; ++c) {
            float g = grad_image[pc.layout == 0 ? c*pc.n+i : 3*i+c];
            float b = background[pc.background == 0 ? c : c*pc.n+i];
            sum += g*b;
            ok = ok && isfinite(g) && isfinite(b) && isfinite(sum);
        }
        grad_alpha[i] = -sum;
        if (!ok) { uint ignored; invalid.InterlockedOr(0, 1u, ignored); }
    }
}
#else
#error Invalid MASK_PASS.
#endif
