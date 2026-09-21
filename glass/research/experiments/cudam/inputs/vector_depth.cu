// Original synthetic experiment fixture. No CUDA headers or external data.
extern "C" __global__ void vector_depth(const float* a, const float* b,
                                       float* out, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] * 0.25f + b[i];
    }
}
