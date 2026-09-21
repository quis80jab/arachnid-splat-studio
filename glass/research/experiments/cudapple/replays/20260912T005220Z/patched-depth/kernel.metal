            #include <metal_stdlib>
            #include <metal_math>
            using namespace metal;

            kernel void depthAffine(
                device float* depth [[buffer(0)]],
                device float* output [[buffer(1)]],
                constant uint& n [[buffer(2)]],
                constant float& scale [[buffer(3)]],
                constant float& bias [[buffer(4)]],
                uint2 thread_position_in_grid [[thread_position_in_grid]]) {
                uint32_t batch_idx = thread_position_in_grid.x;
                if (batch_idx < n) {
                    output[batch_idx] = 0.0f;
                    if (depth[batch_idx] > 0.0f) {
                        output[batch_idx] = max(scale * depth[batch_idx] + bias, 0.0f);
                    }
                }
            }

