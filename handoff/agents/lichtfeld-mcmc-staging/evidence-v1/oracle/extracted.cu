// SPDX-License-Identifier: GPL-3.0-or-later
#include <cuda/std/cstdint>
using cuda::std::int32_t;
using cuda::std::uint64_t;
static_assert(sizeof(size_t) == 8 && sizeof(bool) == 1);


// Authored seam: glm 1.0.1 vec/mat3 semantics used by the excerpts (NVRTC has no glm).
// operator*(mat3,mat3) = detail::mul3x3<T,Q,false>::call (tmp = A0*B.x; tmp += A1*B.y; tmp += A2*B.z),
// operator*(mat3,vec3) = m[0]*splatX(v) + m[1]*splatY(v) + m[2]*splatZ(v), transpose = compute_transpose<3,3>.
namespace glm {
template <int L, typename T> struct vec;
template <> struct vec<3, float> {
    float x, y, z;
    __device__ vec() : x(0), y(0), z(0) {}
    __device__ vec(float a, float b, float c) : x(a), y(b), z(c) {}
    __device__ float& operator[](int i) { return i == 0 ? x : i == 1 ? y : z; }
    __device__ const float& operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; }
    __device__ vec& operator+=(const vec& o) { x += o.x; y += o.y; z += o.z; return *this; }
};
template <> struct vec<4, float> {
    float x, y, z, w;
    __device__ vec(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {}
    __device__ const float& operator[](int i) const { return i == 0 ? x : i == 1 ? y : i == 2 ? z : w; }
};
__device__ inline vec<3, float> operator*(const vec<3, float>& v, float s) { return vec<3, float>(v.x * s, v.y * s, v.z * s); }
__device__ inline vec<3, float> operator+(const vec<3, float>& a, const vec<3, float>& b) { return vec<3, float>(a.x + b.x, a.y + b.y, a.z + b.z); }
template <int C, int R, typename T> struct mat;
template <> struct mat<3, 3, float> {
    vec<3, float> c[3];
    __device__ mat(float x0, float y0, float z0, float x1, float y1, float z1, float x2, float y2, float z2) {
        c[0] = vec<3, float>(x0, y0, z0); c[1] = vec<3, float>(x1, y1, z1); c[2] = vec<3, float>(x2, y2, z2);
    }
    __device__ mat(const vec<3, float>& a, const vec<3, float>& b, const vec<3, float>& d) { c[0] = a; c[1] = b; c[2] = d; }
    __device__ vec<3, float>& operator[](int i) { return c[i]; }
    __device__ const vec<3, float>& operator[](int i) const { return c[i]; }
};
__device__ inline mat<3, 3, float> operator*(const mat<3, 3, float>& m1, const mat<3, 3, float>& m2) {
    const vec<3, float>& SrcA0 = m1[0]; const vec<3, float>& SrcA1 = m1[1]; const vec<3, float>& SrcA2 = m1[2];
    const vec<3, float>& SrcB0 = m2[0]; const vec<3, float>& SrcB1 = m2[1]; const vec<3, float>& SrcB2 = m2[2];
    vec<3, float> tmp0 = SrcA0 * SrcB0.x; tmp0 += SrcA1 * SrcB0.y; tmp0 += SrcA2 * SrcB0.z;
    vec<3, float> tmp1 = SrcA0 * SrcB1.x; tmp1 += SrcA1 * SrcB1.y; tmp1 += SrcA2 * SrcB1.z;
    vec<3, float> tmp2 = SrcA0 * SrcB2.x; tmp2 += SrcA1 * SrcB2.y; tmp2 += SrcA2 * SrcB2.z;
    return mat<3, 3, float>(tmp0, tmp1, tmp2);
}
__device__ inline vec<3, float> operator*(const mat<3, 3, float>& m, const vec<3, float>& v) {
    return m[0] * v.x + m[1] * v.y + m[2] * v.z;
}
__device__ inline mat<3, 3, float> transpose(const mat<3, 3, float>& m) {
    return mat<3, 3, float>(m[0][0], m[1][0], m[2][0], m[0][1], m[1][1], m[2][1], m[0][2], m[1][2], m[2][2]);
}
__device__ inline vec<3, float> make_vec3(const float* p) { return vec<3, float>(p[0], p[1], p[2]); }
__device__ inline vec<4, float> make_vec4(const float* p) { return vec<4, float>(p[0], p[1], p[2], p[3]); }
} // namespace glm


namespace lfs::training::mcmc {

    using vec3 = glm::vec<3, float>;

    using vec4 = glm::vec<4, float>;

    using mat3 = glm::mat<3, 3, float>;

    constexpr int RELOCATION_N_MAX = 51;

    __constant__ float d_relocation_coefficients[RELOCATION_N_MAX * RELOCATION_N_MAX];

__global__ void relocation_kernel(
        const float* __restrict__ opacities,
        const float* __restrict__ scales,
        const int32_t* __restrict__ ratios,
        const float min_opacity,
        float* __restrict__ new_opacities,
        float* __restrict__ new_scales,
        const size_t N) {

        const size_t idx = threadIdx.x + blockIdx.x * blockDim.x;
        if (idx >= N)
            return;

        constexpr float OPACITY_MIN = 1e-6f;
        constexpr float OPACITY_MAX = 1.0f - 1e-6f;
        constexpr float DENOM_MIN = 1e-8f;
        constexpr float COEFF_MAX = 1e6f;
        constexpr float SCALE_MIN = 1e-10f;

        const int n_idx = ratios[idx];
        const float opacity = fminf(fmaxf(opacities[idx], OPACITY_MIN), OPACITY_MAX);

        // new_opacity = 1 - (1 - opacity)^(1/n_idx)
        const float new_opacity = fminf(fmaxf(
                                            1.0f - powf(1.0f - opacity, 1.0f / static_cast<float>(n_idx)),
                                            fmaxf(OPACITY_MIN, min_opacity)),
                                        OPACITY_MAX);
        new_opacities[idx] = new_opacity;

        // Compute denominator sum using pre-computed coefficients from __constant__ memory
        float denom_sum = 0.0f;
        for (int i = 1; i <= n_idx; ++i) {
            for (int k = 0; k <= (i - 1); ++k) {
                denom_sum += d_relocation_coefficients[(i - 1) * RELOCATION_N_MAX + k] *
                             powf(new_opacity, static_cast<float>(k + 1));
            }
        }

        // Safe division with sign preservation
        float safe_denom = fmaxf(fabsf(denom_sum), DENOM_MIN);
        if (denom_sum < 0.0f)
            safe_denom = -safe_denom;

        const float coeff = fminf(fmaxf(opacity / safe_denom, -COEFF_MAX), COEFF_MAX);

        for (int i = 0; i < 3; ++i) {
            new_scales[idx * 3 + i] = fmaxf(fabsf(coeff * scales[idx * 3 + i]), SCALE_MIN);
        }
    }

__device__ inline mat3 raw_quat_to_rotmat(const vec4 raw_quat) {
        float w = raw_quat[0], x = raw_quat[1], y = raw_quat[2], z = raw_quat[3];
        // normalize
        float inv_norm = fminf(rsqrt(x * x + y * y + z * z + w * w), 1e+12f); // match torch normalize
        x *= inv_norm;
        y *= inv_norm;
        z *= inv_norm;
        w *= inv_norm;
        float x2 = x * x, y2 = y * y, z2 = z * z;
        float xy = x * y, xz = x * z, yz = y * z;
        float wx = w * x, wy = w * y, wz = w * z;
        return mat3(
            (1.f - 2.f * (y2 + z2)),
            (2.f * (xy + wz)),
            (2.f * (xz - wy)), // 1st col
            (2.f * (xy - wz)),
            (1.f - 2.f * (x2 + z2)),
            (2.f * (yz + wx)), // 2nd col
            (2.f * (xz + wy)),
            (2.f * (yz - wx)),
            (1.f - 2.f * (x2 + y2)) // 3rd col
        );
    }

__device__ __forceinline__ void apply_noise_to_mean(
        const float* raw_opacities,
        const float* raw_scales,
        const float* raw_quats,
        float* means,
        size_t idx,
        float current_lr,
        float noise_x,
        float noise_y,
        float noise_z) {
        size_t idx_3d = 3 * idx;

        // Compute S^2 (diagonal matrix from exp(2 * raw_scale))
        const vec3 raw_scale = glm::make_vec3(raw_scales + idx_3d);
        mat3 S2 = mat3(__expf(2.f * raw_scale[0]), 0.f, 0.f,
                       0.f, __expf(2.f * raw_scale[1]), 0.f,
                       0.f, 0.f, __expf(2.f * raw_scale[2]));

        // Get rotation matrix R from quaternion
        vec4 raw_quat = glm::make_vec4(raw_quats + 4 * idx);
        mat3 R = raw_quat_to_rotmat(raw_quat);

        // Compute covariance = R * S^2 * R^T
        mat3 covariance = R * S2 * glm::transpose(R);

        // Transform noise: transformed_noise = covariance * noise
        vec3 transformed_noise = covariance * vec3(noise_x, noise_y, noise_z);

        // Compute opacity-based scaling factor
        float opacity = __frcp_rn(1.f + __expf(-raw_opacities[idx]));
        float op_sigmoid = __frcp_rn(1.f + __expf(100.f * opacity - 0.5f));
        float noise_factor = current_lr * op_sigmoid;

        // Add scaled noise to means
        means[idx_3d] += noise_factor * transformed_noise.x;
        means[idx_3d + 1] += noise_factor * transformed_noise.y;
        means[idx_3d + 2] += noise_factor * transformed_noise.z;
    }

__global__ void add_noise_kernel(
        const float* raw_opacities,
        const float* raw_scales,
        const float* raw_quats,
        const float* noise,
        float* means,
        const bool* frozen_mask,
        size_t frozen_mask_size,
        float current_lr,
        size_t N) {

        size_t idx = threadIdx.x + blockIdx.x * blockDim.x;
        if (idx >= N)
            return;
        if (frozen_mask != nullptr && idx < frozen_mask_size && frozen_mask[idx])
            return;

        size_t idx_3d = 3 * idx;
        apply_noise_to_mean(
            raw_opacities, raw_scales, raw_quats, means, idx, current_lr,
            noise[idx_3d], noise[idx_3d + 1], noise[idx_3d + 2]);
    }

}
