// Original experiment CUDA input, authored for this probe; not LichtFeld code.
// Depth <= 0 is invalid and remains exactly zero. Valid metric depth receives
// the per-frame affine correction, clamped to nonnegative output.
__global__ void depthAffine(float *depth, float *output, int n, float scale, float bias)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        output[idx] = 0.0f;
        if (depth[idx] > 0.0f)
        {
            output[idx] = fmaxf(scale * depth[idx] + bias, 0.0f);
        }
    }
}
