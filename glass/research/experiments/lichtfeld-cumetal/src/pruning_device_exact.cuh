/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

// EXACT production definitions, extracted by prepare.py; host wrappers are tested separately.
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
namespace lfs::training::pruning {
    __global__ void compute_dead_mask_kernel(
        const float* opacities, // [N]
        const float* rotations, // [N, 4]
        uint8_t* dead_mask,     // [N]
        size_t N,
        float min_opacity) {

        const size_t idx = threadIdx.x + blockIdx.x * blockDim.x;
        if (idx >= N)
            return;

        bool is_dead = opacities[idx] <= min_opacity;
        if (!is_dead) {
            const float* q = &rotations[idx * 4];
            const float mag_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
            is_dead = mag_sq < 1e-8f;
        }

        dead_mask[idx] = is_dead ? 1 : 0;
    }

    __global__ void compute_near_zero_rotation_mask_kernel(
        const float* rotations, // [N, 4]
        uint8_t* mask,          // [N]
        size_t N) {

        const size_t idx = threadIdx.x + blockIdx.x * blockDim.x;
        if (idx >= N)
            return;

        const float* q = &rotations[idx * 4];
        const float mag_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
        mask[idx] = mag_sq < 1e-8f ? 1 : 0;
    }
}
