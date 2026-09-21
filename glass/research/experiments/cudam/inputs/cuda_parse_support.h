// Handwritten declarations solely for a CUDA syntax-control parse on macOS.
// They do not implement CUDA execution or provide a CUDA SDK.
#define __global__ __attribute__((global))
struct uint3 { unsigned int x, y, z; };
extern __attribute__((device)) const uint3 threadIdx;
extern __attribute__((device)) const uint3 blockIdx;
extern __attribute__((device)) const uint3 blockDim;
