#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __global__ __attribute__((global))
struct float3 {float x,y,z;};struct alignas(16) float4 {float x,y,z,w;};
struct uint3 {unsigned x,y,z;};extern __device__ const uint3 blockIdx,blockDim,threadIdx;
__device__ float expf(float);__device__ float fminf(float,float);__device__ float fmaxf(float,float);
__device__ unsigned __ballot_sync(unsigned,bool);
