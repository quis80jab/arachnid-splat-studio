// SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
// Pin 02f40876803a2cfb78c9602be2dc05a4e433280f

// Authored namespace/type glue only; not pinned source or original host wrapper execution.
#include <cuda/std/cstdint>
static_assert(sizeof(float)==4 && sizeof(double)==8 && sizeof(size_t)==8);
static_assert(alignof(double)==8);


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

    namespace depth_loss_slots {
        constexpr int kValid = 0;
        constexpr int kModel = 1; // 0 = disparity-space anchor, 1 = depth-space anchor
        constexpr int kScale = 2;
        constexpr int kShift = 3;
        constexpr int kFloor = 4;
        constexpr int kInvNorm = 5;
        constexpr int kSumAlpha = 6;
        constexpr int kCount = 7;
        constexpr int kMeanExpectedDepth = 8;
        constexpr int kSigmaP = 9;
        constexpr int kSlotCount = 10;
    }

    constexpr float kDepthLossFloorFraction = 0.05f;

    constexpr float kDepthLossMinAlpha = 1.0e-3f;

    constexpr float kDepthLossResidualScale = 2.0f;

namespace {

namespace slots = depth_loss_slots;

        constexpr int kThreadsPerBlock = 256;

        constexpr size_t kMaxBlocks = 1024;

        constexpr float kMinFloorAbs = 1.0e-8f;

        constexpr double kMinVariance = 1.0e-20;

        constexpr int kPrimaryStatCount = 3;

        constexpr int kInverseStatCount = 2;

        constexpr int kLossStatCount = 2;

__device__ __forceinline__ float sign_of(const float v) {
            return v > 0.0f ? 1.0f : (v < 0.0f ? -1.0f : 0.0f);
        }

__device__ __forceinline__ float robust_rho(const float x) {
            const float x2 = x * x;
            return 0.5f * x2 / (1.0f + x2);
        }

__device__ __forceinline__ float robust_psi(const float x) {
            const float x2 = x * x;
            const float den = 1.0f + x2;
            return x / (den * den);
        }

__device__ __forceinline__ float deadband_signed_residual(const float r, const float delta) {
            const float excess = fabsf(r) - delta;
            return excess > 0.0f ? sign_of(r) * excess : 0.0f;
        }

__device__ __forceinline__ bool pixel_active(
            const float target,
            const float depth_accum,
            const float alpha) {
            return target > 0.0f &&
                   alpha > kDepthLossMinAlpha &&
                   isfinite(target) &&
                   isfinite(depth_accum) &&
                   isfinite(alpha);
        }

template <bool Weighted>
        __device__ __forceinline__ float load_pixel_weight(
            const float* __restrict__ pixel_weight,
            const size_t idx) {
            if constexpr (Weighted) {
                const float value = pixel_weight[idx];
                return isfinite(value) && value > 0.0f ? value : 0.0f;
            }
            return 1.0f;
        }

template <int N>
        __device__ void reduce_and_store(
            double (&vals)[N],
            double* __restrict__ out,
            const int num_blocks) {
#pragma unroll
            for (int i = 0; i < N; ++i) {
                __syncthreads();
                const double reduced = lfs::core::warp_ops::block_reduce_sum(vals[i]);
                if (threadIdx.x == 0) {
                    out[i * num_blocks + blockIdx.x] = reduced;
                }
            }
        }

template <int N>
        __device__ void reduce_block_partials(
            const double* __restrict__ block_partials,
            double (&sums)[N],
            const int num_blocks) {
            for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
#pragma unroll
                for (int k = 0; k < N; ++k) {
                    sums[k] += block_partials[k * num_blocks + i];
                }
            }
#pragma unroll
            for (int k = 0; k < N; ++k) {
                __syncthreads();
                sums[k] = lfs::core::warp_ops::block_reduce_sum(sums[k]);
            }
        }

template <bool Weighted>
        __global__ void depth_loss_stats_primary_kernel(
            const float* __restrict__ rendered_depth_accum,
            const float* __restrict__ rendered_alpha_accum,
            const float* __restrict__ target_depth,
            const float* __restrict__ pixel_weight,
            double* __restrict__ block_partials,
            const size_t num_pixels,
            const int num_blocks) {

            double sums[kPrimaryStatCount] = {};
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < num_pixels;
                 idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
                const float t = target_depth[idx];
                const float d_raw = rendered_depth_accum[idx];
                const float a = rendered_alpha_accum[idx];
                if (!pixel_active(t, d_raw, a)) {
                    continue;
                }
                const float w = load_pixel_weight<Weighted>(pixel_weight, idx);
                if (w == 0.0f) {
                    continue;
                }
                const double aw = static_cast<double>(a) * w;
                const double e = fmaxf(d_raw, 0.0f) / a;
                sums[0] += aw;
                sums[1] += aw * e;
                sums[2] += 1.0;
            }
            reduce_and_store(sums, block_partials, num_blocks);
        }

__global__ void depth_loss_finalize_primary_kernel(
            const double* __restrict__ block_partials,
            float* __restrict__ finals,
            const int num_blocks) {

            double sums[kPrimaryStatCount] = {};
            reduce_block_partials(block_partials, sums, num_blocks);
            if (threadIdx.x != 0) {
                return;
            }

            const double sum_alpha = sums[0];
            const double count = sums[2];
            const bool valid = sum_alpha > 0.0;
            const double mean_e = valid ? sums[1] / sum_alpha : 0.0;

            finals[slots::kValid] = valid ? 1.0f : 0.0f;
            finals[slots::kFloor] = fmaxf(kMinFloorAbs,
                                          kDepthLossFloorFraction * static_cast<float>(mean_e));
            finals[slots::kSumAlpha] = static_cast<float>(sum_alpha);
            finals[slots::kCount] = static_cast<float>(count);
            finals[slots::kMeanExpectedDepth] = static_cast<float>(mean_e);
        }

template <bool Weighted>
        __global__ void depth_loss_stats_inverse_kernel(
            const float* __restrict__ rendered_depth_accum,
            const float* __restrict__ rendered_alpha_accum,
            const float* __restrict__ target_depth,
            const float* __restrict__ pixel_weight,
            const float* __restrict__ finals,
            double* __restrict__ block_partials,
            const size_t num_pixels,
            const int num_blocks,
            const float floor_override) {

            const float floor_f = floor_override > 0.0f ? floor_override : finals[slots::kFloor];
            const bool valid = finals[slots::kValid] > 0.5f;

            double sums[kInverseStatCount] = {};
            if (valid) {
                for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                     idx < num_pixels;
                     idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
                    const float t = target_depth[idx];
                    const float d_raw = rendered_depth_accum[idx];
                    const float a = rendered_alpha_accum[idx];
                    if (!pixel_active(t, d_raw, a)) {
                        continue;
                    }
                    const float w = load_pixel_weight<Weighted>(pixel_weight, idx);
                    if (w == 0.0f) {
                        continue;
                    }
                    const float e = fmaxf(d_raw, 0.0f) / a;
                    const double p = 1.0f / (e + floor_f);
                    const double aw = static_cast<double>(a) * w;
                    sums[0] += aw * p;
                    sums[1] += aw * p * p;
                }
            }
            reduce_and_store(sums, block_partials, num_blocks);
        }

__global__ void depth_loss_finalize_alignment_kernel(
            const double* __restrict__ block_partials,
            float* __restrict__ finals,
            const int num_blocks,
            const int anchor_model,
            const float anchor_scale,
            const float anchor_shift,
            const float anchor_floor) {

            double sums[kInverseStatCount] = {};
            reduce_block_partials(block_partials, sums, num_blocks);
            if (threadIdx.x != 0) {
                return;
            }

            bool valid = finals[slots::kValid] > 0.5f &&
                         anchor_floor > 0.0f &&
                         isfinite(anchor_scale) &&
                         isfinite(anchor_shift);
            const double sum_alpha = finals[slots::kSumAlpha];

            double mean_p = 0.0;
            double var_p = 0.0;
            double sigma_p = 0.0;
            if (valid) {
                mean_p = sums[0] / sum_alpha;
                var_p = fmax(sums[1] / sum_alpha - mean_p * mean_p, 0.0);
                sigma_p = sqrt(fmax(var_p, kMinVariance));
            }

            if (valid) {
                finals[slots::kFloor] = anchor_floor;
            }

            finals[slots::kValid] = valid ? 1.0f : 0.0f;
            finals[slots::kModel] = static_cast<float>(anchor_model);
            finals[slots::kScale] = anchor_scale;
            finals[slots::kShift] = anchor_shift;
            finals[slots::kSigmaP] = static_cast<float>(sigma_p);
            finals[slots::kInvNorm] = valid ? static_cast<float>(1.0 / sum_alpha) : 0.0f;
        }

        struct PixelSample {
            bool ok;
            float alpha;
            float weighted_alpha;
            float e;
            float p;
            float d;
            float delta;
        };

template <bool Weighted>
        __device__ __forceinline__ PixelSample load_sample(
            const size_t idx,
            const float* __restrict__ rendered_depth_accum,
            const float* __restrict__ rendered_alpha_accum,
            const float* __restrict__ target_depth,
            const float* __restrict__ pixel_weight,
            const int model,
            const float a,
            const float b,
            const float floor_f,
            const float p_max,
            const float half_step) {

            PixelSample s{};
            const float t = target_depth[idx];
            const float d_raw = rendered_depth_accum[idx];
            const float alpha = rendered_alpha_accum[idx];
            if (!pixel_active(t, d_raw, alpha)) {
                return s;
            }
            const float w = load_pixel_weight<Weighted>(pixel_weight, idx);
            if (w == 0.0f) {
                return s;
            }
            s.alpha = alpha;
            s.weighted_alpha = alpha * w;
            s.e = fmaxf(d_raw, 0.0f) / alpha;
            s.p = 1.0f / (s.e + floor_f);
            const float fit = a * t + b;
            if (model == 0) {
                if (!(fit > 0.0f)) {
                    return s;
                }
                s.d = fminf(fit, p_max);
                s.delta = half_step;
            } else {
                if (!(fit > 0.0f)) {
                    return s;
                }
                s.d = 1.0f / (fit + floor_f);
                s.delta = half_step * s.d * s.d;
            }
            s.ok = true;
            return s;
        }

template <bool Weighted>
        __global__ void depth_loss_grad_kernel(
            const float* __restrict__ rendered_depth_accum,
            const float* __restrict__ rendered_alpha_accum,
            const float* __restrict__ target_depth,
            const float* __restrict__ pixel_weight,
            float* __restrict__ grad_depth,
            float* __restrict__ grad_alpha,
            const float* __restrict__ finals,
            double* __restrict__ block_partials,
            const int width,
            const int height,
            const float weight,
            const float lambda_grad,
            const float quantization_step,
            const int num_blocks) {

            const bool valid = finals[slots::kValid] > 0.5f;
            const int model = static_cast<int>(finals[slots::kModel]);
            const float a = finals[slots::kScale];
            const float b = finals[slots::kShift];
            const float floor_f = finals[slots::kFloor];
            const float inv_norm = finals[slots::kInvNorm];
            const float sigma_p = finals[slots::kSigmaP];
            const float inv_scaled_sigma =
                valid && sigma_p > 0.0f ? 1.0f / (kDepthLossResidualScale * sigma_p) : 0.0f;
            const float p_max = 1.0f / floor_f;
            const float half_step = 0.5f * quantization_step * fabsf(a);
            const size_t num_pixels = static_cast<size_t>(width) * height;

            double sums[kLossStatCount] = {};
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < num_pixels;
                 idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
                if (!valid) {
                    grad_depth[idx] = 0.0f;
                    grad_alpha[idx] = 0.0f;
                    continue;
                }
                const int x = static_cast<int>(idx % width);
                const int y = static_cast<int>(idx / width);
                const PixelSample c = load_sample<Weighted>(
                    idx, rendered_depth_accum, rendered_alpha_accum, target_depth, pixel_weight,
                    model, a, b, floor_f, p_max, half_step);

                float gp = 0.0f;
                if (c.ok) {
                    const float x_r =
                        deadband_signed_residual(c.p - c.d, c.delta) * inv_scaled_sigma;
                    if (x_r != 0.0f) {
                        sums[0] += static_cast<double>(c.weighted_alpha) * robust_rho(x_r);
                        gp += c.weighted_alpha * robust_psi(x_r) * inv_scaled_sigma;
                    }

                    if (x + 1 < width) {
                        const PixelSample n = load_sample<Weighted>(
                            idx + 1, rendered_depth_accum, rendered_alpha_accum, target_depth, pixel_weight,
                            model, a, b, floor_f, p_max, half_step);
                        if (n.ok) {
                            const float h = (n.p - c.p) - (n.d - c.d);
                            const float x_h =
                                deadband_signed_residual(h, c.delta + n.delta) * inv_scaled_sigma;
                            if (x_h != 0.0f) {
                                const float w2 = fminf(c.weighted_alpha, n.weighted_alpha);
                                sums[1] += static_cast<double>(w2) * robust_rho(x_h);
                                gp -= lambda_grad * w2 * robust_psi(x_h) * inv_scaled_sigma;
                            }
                        }
                    }
                    if (y + 1 < height) {
                        const PixelSample n = load_sample<Weighted>(
                            idx + width, rendered_depth_accum, rendered_alpha_accum, target_depth, pixel_weight,
                            model, a, b, floor_f, p_max, half_step);
                        if (n.ok) {
                            const float v = (n.p - c.p) - (n.d - c.d);
                            const float x_v =
                                deadband_signed_residual(v, c.delta + n.delta) * inv_scaled_sigma;
                            if (x_v != 0.0f) {
                                const float w2 = fminf(c.weighted_alpha, n.weighted_alpha);
                                sums[1] += static_cast<double>(w2) * robust_rho(x_v);
                                gp -= lambda_grad * w2 * robust_psi(x_v) * inv_scaled_sigma;
                            }
                        }
                    }
                    if (x > 0) {
                        const PixelSample n = load_sample<Weighted>(
                            idx - 1, rendered_depth_accum, rendered_alpha_accum, target_depth, pixel_weight,
                            model, a, b, floor_f, p_max, half_step);
                        if (n.ok) {
                            const float h = (c.p - n.p) - (c.d - n.d);
                            const float x_h =
                                deadband_signed_residual(h, c.delta + n.delta) * inv_scaled_sigma;
                            if (x_h != 0.0f) {
                                const float w2 = fminf(n.weighted_alpha, c.weighted_alpha);
                                gp += lambda_grad * w2 * robust_psi(x_h) * inv_scaled_sigma;
                            }
                        }
                    }
                    if (y > 0) {
                        const PixelSample n = load_sample<Weighted>(
                            idx - width, rendered_depth_accum, rendered_alpha_accum, target_depth, pixel_weight,
                            model, a, b, floor_f, p_max, half_step);
                        if (n.ok) {
                            const float v = (c.p - n.p) - (c.d - n.d);
                            const float x_v =
                                deadband_signed_residual(v, c.delta + n.delta) * inv_scaled_sigma;
                            if (x_v != 0.0f) {
                                const float w2 = fminf(n.weighted_alpha, c.weighted_alpha);
                                gp += lambda_grad * w2 * robust_psi(x_v) * inv_scaled_sigma;
                            }
                        }
                    }
                }

                if (c.ok && gp != 0.0f) {
                    const float dp_de = -c.p * c.p;
                    const float g = weight * inv_norm * gp * dp_de;
                    grad_depth[idx] = g / c.alpha;
                    grad_alpha[idx] = -g * c.e / c.alpha;
                } else {
                    grad_depth[idx] = 0.0f;
                    grad_alpha[idx] = 0.0f;
                }
            }
            reduce_and_store(sums, block_partials, num_blocks);
        }

__global__ void depth_loss_finalize_loss_kernel(
            const double* __restrict__ block_partials,
            const float* __restrict__ finals,
            float* __restrict__ loss_out,
            const int num_blocks,
            const float weight,
            const float lambda_grad) {

            double sums[kLossStatCount] = {};
            reduce_block_partials(block_partials, sums, num_blocks);
            if (threadIdx.x == 0) {
                const bool valid = finals[slots::kValid] > 0.5f;
                const float inv_norm = finals[slots::kInvNorm];
                loss_out[0] = valid
                                  ? weight * inv_norm * static_cast<float>(sums[0] + lambda_grad * sums[1])
                                  : 0.0f;
            }
        }

}

}
