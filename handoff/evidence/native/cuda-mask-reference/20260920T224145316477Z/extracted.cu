// SPDX-License-Identifier: GPL-3.0-or-later
// Authored includes/alias/namespace assembly only; every helper/kernel verbatim.
#include <cuda/std/type_traits>
#include <cuda/std/cstdint>
using cuda::std::uint8_t;
namespace std {
using cuda::std::is_same_v;
using cuda::std::remove_cv_t;
}
static_assert(sizeof(uint8_t)==1 && sizeof(float)==4 && sizeof(size_t)==8);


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

namespace lfs::training::kernels {

    enum class MaskPhotoMode : int {
        BinaryGt0 = 0,
        SegmentAndIgnore = 1,
    };

    enum class MaskOpacityMode : int {
        BinaryGt0 = 0,
        SegmentAndIgnore = 1,
    };

template <typename MaskT>
        __device__ __forceinline__ float load_mask_raw(const MaskT* mask, const int idx) {
            if constexpr (std::is_same_v<std::remove_cv_t<MaskT>, uint8_t>) {
                return static_cast<float>(mask[idx]);
            } else {
                return mask[idx];
            }
        }

template <typename MaskT>
        __device__ __forceinline__ float mask_as_float(const MaskT* mask, const int idx) {
            if constexpr (std::is_same_v<std::remove_cv_t<MaskT>, uint8_t>) {
                return mask[idx] != 0 ? 1.0f : 0.0f;
            } else {
                return mask[idx];
            }
        }

template <typename MaskT>
        __device__ __forceinline__ float photo_weight(
            const MaskT* mask,
            const int idx,
            const MaskPhotoMode mode) {
            const float v = load_mask_raw(mask, idx);
            if (mode == MaskPhotoMode::SegmentAndIgnore) {
                // After trainer remap: >250 kept as 255 → weight 1; else 0.
                return v > 250.0f ? 1.0f : 0.0f;
            }
            // BinaryGt0 matches the reference weight composition:
            //   UInt8/Bool → (v != 0) as float; Float32 → pass-through.
            if constexpr (std::is_same_v<std::remove_cv_t<MaskT>, uint8_t>) {
                return mask[idx] != 0 ? 1.0f : 0.0f;
            } else {
                return v;
            }
        }

template <typename MaskT>
        __device__ __forceinline__ float opacity_bg(
            const MaskT* mask,
            const int idx,
            const MaskOpacityMode mode) {
            if (mode == MaskOpacityMode::SegmentAndIgnore) {
                const float v = load_mask_raw(mask, idx);
                // After trainer remaps: [128,250] → BG (penalty), else FG (no penalty).
                return (v >= 128.0f && v <= 250.0f) ? 1.0f : 0.0f;
            }
            return 1.0f - mask_as_float(mask, idx);
        }

template <typename MaskT>
        __global__ void fuse_photometric_mask_weight_kernel(
            const MaskT* __restrict__ mask,
            const float* __restrict__ roi_weight,
            float* __restrict__ out,
            const int n,
            const MaskPhotoMode mode) {
            const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= n)
                return;
            float w = photo_weight(mask, idx, mode);
            if (roi_weight != nullptr) {
                w *= roi_weight[idx];
            }
            out[idx] = w;
        }

template <typename MaskT>
        __global__ void fuse_mask_opacity_penalty_kernel(
            const float* __restrict__ alpha,
            const MaskT* __restrict__ mask,
            const float* __restrict__ roi_weight,
            float* __restrict__ grad_alpha,
            float* __restrict__ partial_sums,
            const int n,
            const float power,
            const float grad_scale,
            const MaskOpacityMode mode) {
            float local_sum = 0.0f;
            for (int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < n;
                 idx += blockDim.x * gridDim.x) {
                float bg = opacity_bg(mask, idx, mode);
                // pow(0, p)=0, pow(1,p)=1; soft masks use powf.
                float pen = (bg <= 0.0f) ? 0.0f : ((bg >= 1.0f && power > 0.0f) ? 1.0f : powf(bg, power));
                if (roi_weight != nullptr) {
                    pen *= roi_weight[idx];
                }
                grad_alpha[idx] = pen * grad_scale;
                local_sum += alpha[idx] * pen;
            }
            local_sum = lfs::core::warp_ops::block_reduce_sum(local_sum);
            if (threadIdx.x == 0) {
                partial_sums[blockIdx.x] = local_sum;
            }
        }

template <typename MaskT>
        __global__ void fuse_alpha_consistent_kernel(
            const float* __restrict__ alpha,
            const MaskT* __restrict__ mask,
            const float* __restrict__ roi_weight,
            float* __restrict__ grad_alpha,
            float* __restrict__ partial_sums,
            const int n,
            const float grad_scale) {
            float local_sum = 0.0f;
            for (int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < n;
                 idx += blockDim.x * gridDim.x) {
                const float mf = mask_as_float(mask, idx);
                const float diff = alpha[idx] - mf;
                // Match Tensor::sign: +1 / -1 / 0
                const float s = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
                const float abs_d = fabsf(diff);
                float roi = 1.0f;
                if (roi_weight != nullptr) {
                    roi = roi_weight[idx];
                }
                grad_alpha[idx] = s * roi * grad_scale;
                local_sum += abs_d * roi;
            }
            local_sum = lfs::core::warp_ops::block_reduce_sum(local_sum);
            if (threadIdx.x == 0) {
                partial_sums[blockIdx.x] = local_sum;
            }
        }

__global__ void final_mean_scale_reduce_kernel(
            const float* __restrict__ partial_sums,
            float* __restrict__ loss_out,
            const int num_blocks,
            const float scale,
            const int n) {
            float sum = 0.0f;
            for (int i = static_cast<int>(threadIdx.x); i < num_blocks; i += blockDim.x) {
                sum += partial_sums[i];
            }
            sum = lfs::core::warp_ops::block_reduce_sum(sum);
            if (threadIdx.x == 0) {
                loss_out[0] = scale * (sum / static_cast<float>(n));
            }
        }

__global__ void fused_grad_alpha_chw_kernel(
        const float* __restrict__ grad_image, // [3, H, W]
        const float* __restrict__ bg_color,   // [3]
        float* __restrict__ grad_alpha,       // [H, W]
        int H, int W) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int total = H * W;

        if (idx >= total)
            return;

        int HW = H * W;
        float sum = grad_image[0 * HW + idx] * bg_color[0] +
                    grad_image[1 * HW + idx] * bg_color[1] +
                    grad_image[2 * HW + idx] * bg_color[2];

        grad_alpha[idx] = -sum;
    }

__global__ void fused_grad_alpha_hwc_kernel(
        const float* __restrict__ grad_image, // [H, W, 3]
        const float* __restrict__ bg_color,   // [3]
        float* __restrict__ grad_alpha,       // [H, W]
        int H, int W) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int total = H * W;

        if (idx >= total)
            return;

        int base = idx * 3;
        float r = grad_image[base + 0];
        float g = grad_image[base + 1];
        float b = grad_image[base + 2];

        float sum = r * bg_color[0] + g * bg_color[1] + b * bg_color[2];

        grad_alpha[idx] = -sum;
    }

__global__ void fused_grad_alpha_hwc_vectorized_kernel(
        const float* __restrict__ grad_image,    // [H, W, 3]
        const float3* __restrict__ bg_color_vec, // [1] as float3
        float* __restrict__ grad_alpha,          // [H, W]
        int H, int W) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int total = H * W;

        if (idx >= total)
            return;

        const float3* grad_vec = reinterpret_cast<const float3*>(grad_image);
        float3 grad_rgb = grad_vec[idx];
        float3 bg_rgb = bg_color_vec[0];

        float sum = grad_rgb.x * bg_rgb.x + grad_rgb.y * bg_rgb.y + grad_rgb.z * bg_rgb.z;

        grad_alpha[idx] = -sum;
    }

__global__ void fused_grad_alpha_with_image_kernel(
        const float* __restrict__ grad_image,
        const float* __restrict__ bg_image,
        float* __restrict__ grad_alpha,
        int H, int W) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int total = H * W;

        if (idx >= total)
            return;

        int HW = H * W;

        float sum = 0.0f;
        for (int c = 0; c < 3; ++c) {
            sum += grad_image[c * HW + idx] * bg_image[c * HW + idx];
        }
        grad_alpha[idx] = -sum;
    }

}

namespace lfs::io::cuda {

__global__ void mask_invert_kernel(
        float* __restrict__ data,
        const size_t total) {

        const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total)
            return;

        data[idx] = 1.0f - data[idx];
    }

__global__ void mask_threshold_kernel(
        float* __restrict__ data,
        const size_t total,
        const float threshold) {

        const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total)
            return;

        data[idx] = (data[idx] >= threshold) ? 1.0f : 0.0f;
    }

}
