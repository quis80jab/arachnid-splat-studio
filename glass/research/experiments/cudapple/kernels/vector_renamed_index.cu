// Capability probe: semantics-preserving rename i -> pixel.
// Kernel for vector addition
__global__ void vectorAdd(float *vec1, float *vec2, float *res, int dim)
{
    int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel < dim)
    {
        res[pixel] = vec1[pixel] + vec2[pixel];
    }
}