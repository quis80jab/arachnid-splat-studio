// SPDX-License-Identifier: GPL-3.0-or-later
// Pin 02f40876803a2cfb78c9602be2dc05a4e433280f

// Authored NVRTC device type/block glue, NOT pinned source or official headers.
#include <cuda/std/type_traits>
#include <cuda/std/cstdint>
using cuda::std::uint8_t;
namespace std { using cuda::std::is_same_v; using cuda::std::remove_cv_t; }
struct __half {
    unsigned short storage;
    __device__ __half() = default;
    __device__ explicit __half(float v) { asm("cvt.rn.f16.f32 %0, %1;" : "=h"(storage) : "f"(v)); }
    __device__ operator float() const { float v; asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(storage)); return v; }
};
namespace cg {
struct thread_block {
    __device__ uint3 group_index() const { return uint3{blockIdx.x,blockIdx.y,blockIdx.z}; }
    __device__ uint3 thread_index() const { return uint3{threadIdx.x,threadIdx.y,threadIdx.z}; }
    __device__ unsigned thread_rank() const { return (threadIdx.z*blockDim.y+threadIdx.y)*blockDim.x+threadIdx.x; }
    __device__ void sync() const { __syncthreads(); }
};
__device__ thread_block this_thread_block() { return {}; }
}
static_assert(sizeof(__half)==2 && alignof(__half)==2 && sizeof(float)==4 && sizeof(uint8_t)==1 && sizeof(size_t)==8);


namespace lfs::core::warp_ops {

template <typename T>
        __device__ inline T warp_reduce_sum(T val) {
#pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                val += __shfl_xor_sync(0xffffffff, val, offset);
            }
            return val;
        }

template <typename T>
        __device__ T block_reduce_sum(T val) {
            static __shared__ T shared[32]; // One value per warp (max 32 warps per block)

            int lane = threadIdx.x % 32;
            int warp_id = threadIdx.x / 32;

            // Reduce within warp
            val = warp_reduce_sum(val);

            // First thread in each warp writes to shared memory
            if (lane == 0) {
                shared[warp_id] = val;
            }
            __syncthreads();

            // First warp reduces across warps
            if (warp_id == 0) {
                val = (threadIdx.x < (blockDim.x + 31) / 32) ? shared[lane] : T(0);
                val = warp_reduce_sum(val);
            }

            return val;
        }

}

namespace oracle_ssim {

    __constant__ float cGauss[11] = {
        0.001028380123898387f,
        0.0075987582094967365f,
        0.036000773310661316f,
        0.10936068743467331f,
        0.21300552785396576f,
        0.26601171493530273f,
        0.21300552785396576f,
        0.10936068743467331f,
        0.036000773310661316f,
        0.0075987582094967365f,
        0.001028380123898387f};

#define BLOCK_X 16

#define BLOCK_Y 16

#define HALO    5

#define SHARED_X (BLOCK_X + 2 * HALO)

#define SHARED_Y (BLOCK_Y + 2 * HALO)

#define CONV_X BLOCK_X

#define CONV_Y SHARED_Y

    constexpr float UINT8_TO_FLOAT = 1.0f / 255.0f;

template <typename T>
    __device__ __forceinline__ float pixel_value(const T* data, const int index) {
        if constexpr (std::is_same_v<std::remove_cv_t<T>, uint8_t>) {
            return static_cast<float>(data[index]) * UINT8_TO_FLOAT;
        } else {
            return static_cast<float>(data[index]);
        }
    }

template <typename T>
    __device__ __forceinline__ float mask_value(const T* data, const int index) {
        if constexpr (std::is_same_v<std::remove_cv_t<T>, uint8_t>) {
            return data[index] != 0 ? 1.0f : 0.0f;
        } else {
            return static_cast<float>(data[index]);
        }
    }

template <typename T>
    __device__ __forceinline__ float get_pix_value(
        const T* img,
        int b, int c, int y, int x,
        int CH, int H, int W) {
        if (x < 0 || x >= W || y < 0 || y >= H) {
            return 0.0f;
        }
        return pixel_value(img, b * CH * H * W + c * H * W + y * W + x);
    }

template <typename TargetT>
    __global__ void maskedFusedL1SSIMForwardCUDA(
        int H,
        int W,
        int CH,
        float C1,
        float C2,
        const float* __restrict__ img1,
        const TargetT* __restrict__ img2,
        __half* __restrict__ dm_dmu1,
        __half* __restrict__ dm_dsigma1_sq,
        __half* __restrict__ dm_dsigma12,
        float* __restrict__ ssim_map) {

        auto block = cg::this_thread_block();
        const int bIdx = block.group_index().z;
        const int pix_y = block.group_index().y * BLOCK_Y + block.thread_index().y;
        const int pix_x = block.group_index().x * BLOCK_X + block.thread_index().x;
        const int pix_id = pix_y * W + pix_x;
        const int num_pix = H * W;

        __shared__ float sTile[SHARED_Y][SHARED_X][2];
        __shared__ float xconv[CONV_Y][CONV_X][5];

        float ssim_sum = 0.0f;
        for (int c = 0; c < CH; ++c) {
            // 1) Load tile
            {
                const int tileSize = SHARED_Y * SHARED_X;
                const int threads = BLOCK_X * BLOCK_Y;
                const int steps = (tileSize + threads - 1) / threads;
                const int tileStartY = block.group_index().y * BLOCK_Y;
                const int tileStartX = block.group_index().x * BLOCK_X;

                for (int s = 0; s < steps; ++s) {
                    int tid = s * threads + block.thread_rank();
                    if (tid < tileSize) {
                        int local_y = tid / SHARED_X;
                        int local_x = tid % SHARED_X;
                        int gy = tileStartY + local_y - HALO;
                        int gx = tileStartX + local_x - HALO;

                        float X = get_pix_value(img1, bIdx, c, gy, gx, CH, H, W);
                        float Y = get_pix_value(img2, bIdx, c, gy, gx, CH, H, W);

                        sTile[local_y][local_x][0] = X;
                        sTile[local_y][local_x][1] = Y;
                    }
                }
            }
            block.sync();

            // 2) Horizontal convolution
            {
                int ly = threadIdx.y;
                int lx = threadIdx.x + HALO;

                float sumX = 0.f, sumX2 = 0.f, sumY = 0.f, sumY2 = 0.f, sumXY = 0.f;

#pragma unroll
                for (int d = 1; d <= HALO; ++d) {
                    float w = cGauss[HALO - d];
                    float Xleft = sTile[ly][lx - d][0];
                    float Yleft = sTile[ly][lx - d][1];
                    float Xright = sTile[ly][lx + d][0];
                    float Yright = sTile[ly][lx + d][1];

                    sumX += (Xleft + Xright) * w;
                    sumX2 += ((Xleft * Xleft) + (Xright * Xright)) * w;
                    sumY += (Yleft + Yright) * w;
                    sumY2 += ((Yleft * Yleft) + (Yright * Yright)) * w;
                    sumXY += ((Xleft * Yleft) + (Xright * Yright)) * w;
                }
                {
                    float centerX = sTile[ly][lx][0];
                    float centerY = sTile[ly][lx][1];
                    float wc = cGauss[HALO];
                    sumX += centerX * wc;
                    sumX2 += (centerX * centerX) * wc;
                    sumY += centerY * wc;
                    sumY2 += (centerY * centerY) * wc;
                    sumXY += (centerX * centerY) * wc;
                }

                xconv[ly][threadIdx.x][0] = sumX;
                xconv[ly][threadIdx.x][1] = sumX2;
                xconv[ly][threadIdx.x][2] = sumY;
                xconv[ly][threadIdx.x][3] = sumY2;
                xconv[ly][threadIdx.x][4] = sumXY;

                int ly2 = ly + BLOCK_Y;
                if (ly2 < CONV_Y) {
                    sumX = 0.f;
                    sumX2 = 0.f;
                    sumY = 0.f;
                    sumY2 = 0.f;
                    sumXY = 0.f;

#pragma unroll
                    for (int d = 1; d <= HALO; ++d) {
                        float w = cGauss[HALO - d];
                        float Xleft = sTile[ly2][lx - d][0];
                        float Yleft = sTile[ly2][lx - d][1];
                        float Xright = sTile[ly2][lx + d][0];
                        float Yright = sTile[ly2][lx + d][1];

                        sumX += (Xleft + Xright) * w;
                        sumX2 += ((Xleft * Xleft) + (Xright * Xright)) * w;
                        sumY += (Yleft + Yright) * w;
                        sumY2 += ((Yleft * Yleft) + (Yright * Yright)) * w;
                        sumXY += ((Xleft * Yleft) + (Xright * Yright)) * w;
                    }
                    {
                        float cx = sTile[ly2][lx][0];
                        float cy = sTile[ly2][lx][1];
                        float wc = cGauss[HALO];
                        sumX += cx * wc;
                        sumX2 += (cx * cx) * wc;
                        sumY += cy * wc;
                        sumY2 += (cy * cy) * wc;
                        sumXY += (cx * cy) * wc;
                    }
                    xconv[ly2][threadIdx.x][0] = sumX;
                    xconv[ly2][threadIdx.x][1] = sumX2;
                    xconv[ly2][threadIdx.x][2] = sumY;
                    xconv[ly2][threadIdx.x][3] = sumY2;
                    xconv[ly2][threadIdx.x][4] = sumXY;
                }
            }
            block.sync();

            // 3) Vertical convolution + SSIM
            {
                int ly = threadIdx.y + HALO;
                int lx = threadIdx.x;

                float out0 = 0.f, out1 = 0.f, out2 = 0.f, out3 = 0.f, out4 = 0.f;

#pragma unroll
                for (int d = 1; d <= HALO; ++d) {
                    float w = cGauss[HALO - d];
                    float* top = xconv[ly - d][lx];
                    float* bot = xconv[ly + d][lx];

                    out0 += (top[0] + bot[0]) * w;
                    out1 += (top[1] + bot[1]) * w;
                    out2 += (top[2] + bot[2]) * w;
                    out3 += (top[3] + bot[3]) * w;
                    out4 += (top[4] + bot[4]) * w;
                }
                {
                    float wC = cGauss[HALO];
                    float* ctr = xconv[ly][lx];
                    out0 += ctr[0] * wC;
                    out1 += ctr[1] * wC;
                    out2 += ctr[2] * wC;
                    out3 += ctr[3] * wC;
                    out4 += ctr[4] * wC;
                }

                if (pix_x < W && pix_y < H) {
                    float mu1 = out0;
                    float mu2 = out2;
                    float mu1_sq = mu1 * mu1;
                    float mu2_sq = mu2 * mu2;

                    float sigma1_sq = out1 - mu1_sq;
                    float sigma2_sq = out3 - mu2_sq;
                    float sigma12 = out4 - mu1 * mu2;

                    float A = mu1_sq + mu2_sq + C1;
                    float B = sigma1_sq + sigma2_sq + C2;
                    float C_ = 2.f * mu1 * mu2 + C1;
                    float D_ = 2.f * sigma12 + C2;

                    float ssim_val = (C_ * D_) / (A * B);

                    int global_idx = bIdx * CH * num_pix + c * num_pix + pix_id;

                    ssim_sum += ssim_val;

                    if (dm_dmu1) {
                        float d_m_dmu1 = ((mu2 * 2.f * D_) / (A * B) - (mu2 * 2.f * C_) / (A * B) - (mu1 * 2.f * C_ * D_) / (A * A * B) + (mu1 * 2.f * C_ * D_) / (A * B * B));
                        float d_m_dsigma1_sq = (-C_ * D_) / (A * B * B);
                        float d_m_dsigma12 = (2.f * C_) / (A * B);

                        dm_dmu1[global_idx] = static_cast<__half>(d_m_dmu1);
                        dm_dsigma1_sq[global_idx] = static_cast<__half>(d_m_dsigma1_sq);
                        dm_dsigma12[global_idx] = static_cast<__half>(d_m_dsigma12);
                    }
                }
            }
        }

        if (ssim_map && pix_x < W && pix_y < H) {
            ssim_map[bIdx * num_pix + pix_id] = ssim_sum / static_cast<float>(CH);
        }
    }

template <typename TargetT, typename MaskT, bool HasSigmaPartials = true>
    __global__ void maskedFusedL1SSIMBackwardCUDA(
        float ssim_weight,
        float inv_mask_sum, // 1.0 / mask_sum for normalization
        int H,
        int W,
        int CH,
        float C1,
        float C2,
        const float* __restrict__ img1,
        const TargetT* __restrict__ img2,
        const MaskT* __restrict__ mask,
        float* __restrict__ dL_dimg1,
        const __half* __restrict__ dm_dmu1,
        const __half* __restrict__ dm_dsigma1_sq,
        const __half* __restrict__ dm_dsigma12) {

        auto block = cg::this_thread_block();
        const int pix_y = block.group_index().y * BLOCK_Y + block.thread_index().y;
        const int pix_x = block.group_index().x * BLOCK_X + block.thread_index().x;
        const int pix_id = pix_y * W + pix_x;
        const int num_pix = H * W;
        const int bIdx = block.group_index().z;

        const float l1_weight = 1.0f - ssim_weight;

        // Get mask value
        float mask_val = 0.0f;
        if (pix_x < W && pix_y < H) {
            mask_val = mask_value(mask, pix_y * W + pix_x);
        }

        __shared__ float sData[SHARED_Y][SHARED_X][3];
        __shared__ float sScratch[CONV_Y][CONV_X][3];

        for (int c = 0; c < CH; ++c) {
            float p1 = 0.f, p2 = 0.f;
            if (pix_x < W && pix_y < H) {
                p1 = get_pix_value(img1, bIdx, c, pix_y, pix_x, CH, H, W);
                p2 = get_pix_value(img2, bIdx, c, pix_y, pix_x, CH, H, W);
            }

            // 1) Load SSIM derivatives (weighted by mask and inv_mask_sum)
            {
                const int start_y = block.group_index().y * BLOCK_Y;
                const int start_x = block.group_index().x * BLOCK_X;

                int tid = threadIdx.y * blockDim.x + threadIdx.x;
                int warp_id = tid / 32;
                int lane_id = tid % 32;
                int totalThreads = BLOCK_X * BLOCK_Y;
                int num_warps = (totalThreads + 31) / 32;

                for (int row = warp_id; row < SHARED_Y; row += num_warps) {
                    int gy = start_y + row - HALO;
                    for (int col = lane_id; col < SHARED_X; col += 32) {
                        int gx = start_x + col - HALO;

                        float local_mask = (gx >= 0 && gx < W && gy >= 0 && gy < H)
                                               ? mask_value(mask, gy * W + gx)
                                               : 0.0f;
                        float chain = local_mask * inv_mask_sum;

                        float vmu = get_pix_value(dm_dmu1, bIdx, c, gy, gx, CH, H, W);
                        float vs1 = 0.f, vs12 = 0.f;
                        if constexpr (HasSigmaPartials) {
                            vs1 = get_pix_value(dm_dsigma1_sq, bIdx, c, gy, gx, CH, H, W);
                            vs12 = get_pix_value(dm_dsigma12, bIdx, c, gy, gx, CH, H, W);
                        }

                        sData[row][col][0] = -ssim_weight * vmu * chain;
                        sData[row][col][1] = -ssim_weight * vs1 * chain;
                        sData[row][col][2] = -ssim_weight * vs12 * chain;
                    }
                }
            }
            block.sync();

            // 2) Horizontal pass
            {
                int ly = threadIdx.y;
                int lx = threadIdx.x + HALO;

                for (int pass = 0; pass < 2; ++pass) {
                    int yy = ly + pass * BLOCK_Y;
                    if (yy < CONV_Y) {
                        float accum0 = 0.f, accum1 = 0.f, accum2 = 0.f;

#pragma unroll
                        for (int d = 1; d <= HALO; ++d) {
                            float w = cGauss[HALO - d];
                            accum0 += (sData[yy][lx - d][0] + sData[yy][lx + d][0]) * w;
                            accum1 += (sData[yy][lx - d][1] + sData[yy][lx + d][1]) * w;
                            accum2 += (sData[yy][lx - d][2] + sData[yy][lx + d][2]) * w;
                        }
                        {
                            float wc = cGauss[HALO];
                            accum0 += sData[yy][lx][0] * wc;
                            accum1 += sData[yy][lx][1] * wc;
                            accum2 += sData[yy][lx][2] * wc;
                        }

                        sScratch[yy][threadIdx.x][0] = accum0;
                        sScratch[yy][threadIdx.x][1] = accum1;
                        sScratch[yy][threadIdx.x][2] = accum2;
                    }
                }
            }
            block.sync();

            // 3) Vertical pass + L1 gradient
            if (pix_x < W && pix_y < H) {
                int ly = threadIdx.y + HALO;
                int lx = threadIdx.x;

                float sum0 = 0.f, sum1 = 0.f, sum2 = 0.f;

#pragma unroll
                for (int d = 1; d <= HALO; ++d) {
                    float w = cGauss[HALO - d];
                    float* top = sScratch[ly - d][lx];
                    float* bot = sScratch[ly + d][lx];

                    sum0 += (top[0] + bot[0]) * w;
                    sum1 += (top[1] + bot[1]) * w;
                    sum2 += (top[2] + bot[2]) * w;
                }
                {
                    float wc = cGauss[HALO];
                    float* ctr = sScratch[ly][lx];
                    sum0 += ctr[0] * wc;
                    sum1 += ctr[1] * wc;
                    sum2 += ctr[2] * wc;
                }

                float grad_ssim = sum0 + (2.f * p1) * sum1 + p2 * sum2;

                // L1 gradient with mask
                float sign_grad = (p1 == p2) ? 0.0f : copysignf(1.0f, p1 - p2);
                float grad_l1 = l1_weight * sign_grad * mask_val * inv_mask_sum;

                int out_idx = bIdx * CH * num_pix + c * num_pix + pix_id;
                dL_dimg1[out_idx] = grad_ssim + grad_l1;
            }
            block.sync();
        }
    }

}

namespace oracle_reduce {

        constexpr float UINT8_TO_FLOAT = 1.0f / 255.0f;

    inline constexpr float SSIM_EPSILON = 1e-8f;

template <typename T>
        __device__ __forceinline__ float target_value(const T* data, size_t idx) {
            if constexpr (std::is_same_v<std::remove_cv_t<T>, uint8_t>) {
                return static_cast<float>(data[idx]) * UINT8_TO_FLOAT;
            } else {
                return static_cast<float>(data[idx]);
            }
        }

template <typename T>
        __device__ __forceinline__ float mask_value(const T* data, size_t idx) {
            if constexpr (std::is_same_v<std::remove_cv_t<T>, uint8_t>) {
                return data[idx] != 0 ? 1.0f : 0.0f;
            } else {
                return static_cast<float>(data[idx]);
            }
        }

template <typename TargetT, typename MaskT>
        __global__ void masked_fused_l1_ssim_sum_kernel(
            const float* __restrict__ img1,
            const TargetT* __restrict__ img2,
            const float* __restrict__ ssim_map,
            const MaskT* __restrict__ mask,
            float* __restrict__ partial_sums,
            float ssim_weight,
            int N, int C, int H, int W) {

            float local_sum = 0.0f;
            const float l1_weight = 1.0f - ssim_weight;

            for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
                 idx < static_cast<size_t>(N) * C * H * W;
                 idx += blockDim.x * gridDim.x) {
                size_t rem = idx % (static_cast<size_t>(H) * W);
                const int h = static_cast<int>(rem / W);
                const int w = static_cast<int>(rem % W);
                const float mask_weight = mask_value(mask, h * W + w);
                const float l1 = fabsf(img1[idx] - target_value(img2, idx));
                const size_t batch_idx = idx / (static_cast<size_t>(C) * H * W);
                const float ssim = ssim_map[batch_idx * H * W + rem];
                const float loss = l1_weight * l1 + ssim_weight * (1.0f - ssim);
                local_sum += loss * mask_weight;
            }

            local_sum = lfs::core::warp_ops::block_reduce_sum(local_sum);
            if (threadIdx.x == 0) {
                partial_sums[blockIdx.x] = local_sum;
            }
        }

template <typename MaskT>
        __global__ void mask_sum_kernel(
            const MaskT* __restrict__ mask,
            float* __restrict__ partial_sums,
            int H, int W) {

            float local_sum = 0.0f;
            const size_t total = static_cast<size_t>(H) * W;

            for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
                 idx < total;
                 idx += blockDim.x * gridDim.x) {
                local_sum += mask_value(mask, idx);
            }

            local_sum = lfs::core::warp_ops::block_reduce_sum(local_sum);
            if (threadIdx.x == 0) {
                partial_sums[blockIdx.x] = local_sum;
            }
        }

__global__ void final_masked_mean_reduce_kernel(
            const float* __restrict__ partial_loss_sums,
            const float* __restrict__ partial_mask_sums,
            float* __restrict__ loss_result,
            float* __restrict__ mask_sum_result,
            int loss_num_blocks,
            int mask_num_blocks,
            int C) {

            float loss_sum = 0.0f;
            for (int i = threadIdx.x; i < loss_num_blocks; i += blockDim.x) {
                loss_sum += partial_loss_sums[i];
            }

            float mask_sum = 0.0f;
            for (int i = threadIdx.x; i < mask_num_blocks; i += blockDim.x) {
                mask_sum += partial_mask_sums[i];
            }

            loss_sum = lfs::core::warp_ops::block_reduce_sum(loss_sum);
            __syncthreads();
            mask_sum = lfs::core::warp_ops::block_reduce_sum(mask_sum);
            if (threadIdx.x == 0) {
                const float normalized_mask_sum = mask_sum * static_cast<float>(C) + SSIM_EPSILON;
                loss_result[0] = loss_sum / normalized_mask_sum;
                mask_sum_result[0] = normalized_mask_sum;
            }
        }

}
