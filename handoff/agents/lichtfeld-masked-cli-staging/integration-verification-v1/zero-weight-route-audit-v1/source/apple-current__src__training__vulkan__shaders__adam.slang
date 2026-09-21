/* SPDX-License-Identifier: GPL-3.0-or-later */
// ABI v1: dense FP32 reference milestone, NOT joint quantized optimizer parity.
struct AdamPush {
    uint element_count;
    uint element_offset;
    uint flags;
    uint reserved0;
    float learning_rate;
    float beta1;
    float beta2;
    float epsilon;
    float bias_correction1_rcp;
    float bias_correction2_sqrt_rcp;
};
[[vk::push_constant]] ConstantBuffer<AdamPush> pc;

[[vk::binding(0, 0)]] RWStructuredBuffer<float> parameters;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> first_moment;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> second_moment;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gradients;
[[vk::binding(4, 0)]] StructuredBuffer<float> learning_rates;
[[vk::binding(5, 0)]] StructuredBuffer<float> update_mask;

[shader("compute")]
[numthreads(256, 1, 1)]
void adam_main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= pc.element_count) return;
    uint i = pc.element_offset + id.x;
    bool apply_step = true;
    if ((pc.flags & 4u) != 0u) apply_step = update_mask[i] != 0.0f;
    if (apply_step) {
        float lr = pc.learning_rate;
        if ((pc.flags & 1u) != 0u) lr = learning_rates[i];
        float g = gradients[i];
        // A zero gradient still decays moments and can move a parameter.
        // A zero learning rate still updates moments. Only the explicit mask
        // freezes both moments and parameters (CUDA frozen/crop-zero behavior).
        float m = pc.beta1 * first_moment[i] + (1.0f - pc.beta1) * g;
        float v = pc.beta2 * second_moment[i] + (1.0f - pc.beta2) * g * g;
        float denom = sqrt(v) * pc.bias_correction2_sqrt_rcp + pc.epsilon;
        parameters[i] -= (lr * pc.bias_correction1_rcp) * m / denom;
        first_moment[i] = m;
        second_moment[i] = v;
    }
    // Clear only after consuming g, including explicitly frozen components.
    if ((pc.flags & 2u) != 0u) gradients[i] = 0.0f;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void zero_grad_main(uint3 id : SV_DispatchThreadID) {
    if (id.x < pc.element_count) gradients[pc.element_offset + id.x] = 0.0f;
}
