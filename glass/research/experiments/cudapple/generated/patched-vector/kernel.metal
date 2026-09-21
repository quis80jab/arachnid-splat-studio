            #include <metal_stdlib>
            #include <metal_math>
            using namespace metal;

            kernel void vectorAdd(
                device float* vec1 [[buffer(0)]],
                device float* vec2 [[buffer(1)]],
                device float* res [[buffer(2)]],
                constant uint& dim [[buffer(3)]],
                uint2 thread_position_in_grid [[thread_position_in_grid]]) {
                uint32_t batch_idx = thread_position_in_grid.x;
                if (batch_idx < dim) {
                    res[batch_idx] = vec1[batch_idx] + vec2[batch_idx];
                }
            }

