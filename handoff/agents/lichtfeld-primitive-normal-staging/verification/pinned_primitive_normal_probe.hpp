// GENERATED TEST ONLY: unchanged pinned algebra, HOST libm, NO CUDA execution.
#pragma once
#include <array>
#include <cmath>
#define __host__
#define __device__
namespace pinned_probe {
struct float3 {float x,y,z;};
struct float4 {float x,y,z,w;};
inline float3 make_float3(float x,float y,float z){return {x,y,z};}
inline float4 make_float4(float x,float y,float z,float w){return {x,y,z,w};}
inline unsigned __ballot_sync(unsigned,bool active){return active?1u:0u;}
namespace config {constexpr float max_raw_scale=20.0f;}
    struct mat3x3 {
        float m11, m12, m13;
        float m21, m22, m23;
        float m31, m32, m33;
    };

inline __host__ __device__ float3 operator-(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}
inline __host__ __device__ float4 operator*(float b, float4 a) {
    return make_float4(b * a.x, b * a.y, b * a.z, b * a.w);
}
inline __host__ __device__ float4 operator/(float4 a, float b) {
    return make_float4(a.x / b, a.y / b, a.z / b, a.w / b);
}
inline __host__ __device__ float dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
    constexpr float GRAD_CLAMP_MAX = 1e4f;

    __device__ inline float clamp_grad(const float g) {
        return fminf(fmaxf(g, -GRAD_CLAMP_MAX), GRAD_CLAMP_MAX);
    }

    __device__ inline float3 clamp_grad3(const float3 g) {
        return make_float3(clamp_grad(g.x), clamp_grad(g.y), clamp_grad(g.z));
    }

    __device__ inline float4 clamp_grad4(const float4 g) {
        return make_float4(clamp_grad(g.x), clamp_grad(g.y), clamp_grad(g.z), clamp_grad(g.w));
    }

inline std::array<float,3> forward(const std::array<float,3>& s,const std::array<float,4>& q,const std::array<float,3>& p,const std::array<float,12>& W,const std::array<float,3>& c) {

    const int primitive_idx=0;
    const float3 raw_scales[]={{s[0],s[1],s[2]}};
    const float4 raw_rotations[]={{q[0],q[1],q[2],q[3]}};
    const float3 mean3d{p[0],p[1],p[2]},cam_position[]={{c[0],c[1],c[2]}};
    const float4 w2c_r1{W[0],W[1],W[2],W[3]},w2c_r2{W[4],W[5],W[6],W[7]},w2c_r3{W[8],W[9],W[10],W[11]};
float3 output{17,17,17};float3* primitive_normals=&output;
auto body=[&](){bool active=true;
        const float3 raw_scale = active ? raw_scales[primitive_idx] : make_float3(0.0f, 0.0f, 0.0f);
        const float3 clamped_scale = make_float3(
            fminf(raw_scale.x, config::max_raw_scale),
            fminf(raw_scale.y, config::max_raw_scale),
            fminf(raw_scale.z, config::max_raw_scale));
        const float3 variance = make_float3(expf(2.0f * clamped_scale.x), expf(2.0f * clamped_scale.y), expf(2.0f * clamped_scale.z));
        const float4 raw_rotation = raw_rotations[primitive_idx];
        const float qr = raw_rotation.x;
        const float qx = raw_rotation.y;
        const float qy = raw_rotation.z;
        const float qz = raw_rotation.w;
        const float qrr_raw = qr * qr, qxx_raw = qx * qx, qyy_raw = qy * qy, qzz_raw = qz * qz;
        const float q_norm_sq = qrr_raw + qxx_raw + qyy_raw + qzz_raw;
        if (q_norm_sq < 1e-8f)
            active = false;
        if (__ballot_sync(0xffffffffu, active) == 0)
            return;
        const float q_norm_sq_safe = fmaxf(q_norm_sq, 1e-8f);
        const float qxx = 2.0f * qxx_raw / q_norm_sq_safe, qyy = 2.0f * qyy_raw / q_norm_sq_safe, qzz = 2.0f * qzz_raw / q_norm_sq_safe;
        const float qxy = 2.0f * qx * qy / q_norm_sq_safe, qxz = 2.0f * qx * qz / q_norm_sq_safe, qyz = 2.0f * qy * qz / q_norm_sq_safe;
        const float qrx = 2.0f * qr * qx / q_norm_sq_safe, qry = 2.0f * qr * qy / q_norm_sq_safe, qrz = 2.0f * qr * qz / q_norm_sq_safe;
        const mat3x3 rotation = {
            1.0f - (qyy + qzz), qxy - qrz, qry + qxz,
            qrz + qxy, 1.0f - (qxx + qzz), qyz - qrx,
            qxz - qry, qrx + qyz, 1.0f - (qxx + qyy)};
        // Camera-space unit normal: rotation column of the smallest axis, oriented toward the camera.
        if (primitive_normals != nullptr) {
            const float3 axis = (variance.x <= variance.y && variance.x <= variance.z)
                                    ? make_float3(rotation.m11, rotation.m21, rotation.m31)
                                : (variance.y <= variance.z)
                                    ? make_float3(rotation.m12, rotation.m22, rotation.m32)
                                    : make_float3(rotation.m13, rotation.m23, rotation.m33);
            const float3 view_dir = mean3d - cam_position[0];
            const float3 normal_world = dot(axis, view_dir) > 0.0f
                                            ? make_float3(-axis.x, -axis.y, -axis.z)
                                            : axis;
            primitive_normals[primitive_idx] = make_float3(
                w2c_r1.x * normal_world.x + w2c_r1.y * normal_world.y + w2c_r1.z * normal_world.z,
                w2c_r2.x * normal_world.x + w2c_r2.y * normal_world.y + w2c_r2.z * normal_world.z,
                w2c_r3.x * normal_world.x + w2c_r3.y * normal_world.y + w2c_r3.z * normal_world.z);
        }
};body();return {output.x,output.y,output.z};}
inline std::array<float,4> backward(const std::array<float,3>& s,const std::array<float,4>& q,const std::array<float,3>& p,const std::array<float,12>& W,const std::array<float,3>& c,const std::array<float,3>& g,const std::array<float,9>& M,bool clamp_output) {

    const int primitive_idx=0;
    const float3 raw_scales[]={{s[0],s[1],s[2]}};
    const float4 raw_rotations[]={{q[0],q[1],q[2],q[3]}};
    const float3 mean3d{p[0],p[1],p[2]},cam_position[]={{c[0],c[1],c[2]}};
    const float4 w2c_r1{W[0],W[1],W[2],W[3]},w2c_r2{W[4],W[5],W[6],W[7]},w2c_r3{W[8],W[9],W[10],W[11]};
            const float3 raw_scale = raw_scales[primitive_idx];
            const float3 clamped_scale = make_float3(
                fminf(raw_scale.x, config::max_raw_scale),
                fminf(raw_scale.y, config::max_raw_scale),
                fminf(raw_scale.z, config::max_raw_scale));
            const float3 variance = make_float3(expf(2.0f * clamped_scale.x), expf(2.0f * clamped_scale.y), expf(2.0f * clamped_scale.z));
            const float4 raw_rotation = raw_rotations[primitive_idx];
            const float qr = raw_rotation.x;
            const float qx = raw_rotation.y;
            const float qy = raw_rotation.z;
            const float qz = raw_rotation.w;
            const float qrr_raw = qr * qr, qxx_raw = qx * qx, qyy_raw = qy * qy, qzz_raw = qz * qz;
            const float q_norm_sq = qrr_raw + qxx_raw + qyy_raw + qzz_raw;
            const float q_norm_sq_safe = fmaxf(q_norm_sq, 1e-7f);
            const float qxx = 2.0f * qxx_raw / q_norm_sq_safe, qyy = 2.0f * qyy_raw / q_norm_sq_safe, qzz = 2.0f * qzz_raw / q_norm_sq_safe;
            const float qxy = 2.0f * qx * qy / q_norm_sq_safe, qxz = 2.0f * qx * qz / q_norm_sq_safe, qyz = 2.0f * qy * qz / q_norm_sq_safe;
            const float qrx = 2.0f * qr * qx / q_norm_sq_safe, qry = 2.0f * qr * qy / q_norm_sq_safe, qrz = 2.0f * qr * qz / q_norm_sq_safe;
            const mat3x3 rotation = {
                1.0f - (qyy + qzz), qxy - qrz, qry + qxz,
                qrz + qxy, 1.0f - (qxx + qzz), qyz - qrx,
                qxz - qry, qrx + qyz, 1.0f - (qxx + qyy)};
mat3x3 dL_drotation{M[0],M[1],M[2],M[3],M[4],M[5],M[6],M[7],M[8]};
const float3 gradient{g[0],g[1],g[2]};const float3* grad_normal=&gradient;
            if (grad_normal != nullptr) {
                const float3 g_cam = grad_normal[primitive_idx];
                const float3 g_world = make_float3(
                    w2c_r1.x * g_cam.x + w2c_r2.x * g_cam.y + w2c_r3.x * g_cam.z,
                    w2c_r1.y * g_cam.x + w2c_r2.y * g_cam.y + w2c_r3.y * g_cam.z,
                    w2c_r1.z * g_cam.x + w2c_r2.z * g_cam.y + w2c_r3.z * g_cam.z);
                const float3 view_dir = mean3d - cam_position[0];
                if (variance.x <= variance.y && variance.x <= variance.z) {
                    const float axis_dot = rotation.m11 * view_dir.x + rotation.m21 * view_dir.y + rotation.m31 * view_dir.z;
                    const float sign = axis_dot > 0.0f ? -1.0f : 1.0f;
                    dL_drotation.m11 += sign * g_world.x;
                    dL_drotation.m21 += sign * g_world.y;
                    dL_drotation.m31 += sign * g_world.z;
                } else if (variance.y <= variance.z) {
                    const float axis_dot = rotation.m12 * view_dir.x + rotation.m22 * view_dir.y + rotation.m32 * view_dir.z;
                    const float sign = axis_dot > 0.0f ? -1.0f : 1.0f;
                    dL_drotation.m12 += sign * g_world.x;
                    dL_drotation.m22 += sign * g_world.y;
                    dL_drotation.m32 += sign * g_world.z;
                } else {
                    const float axis_dot = rotation.m13 * view_dir.x + rotation.m23 * view_dir.y + rotation.m33 * view_dir.z;
                    const float sign = axis_dot > 0.0f ? -1.0f : 1.0f;
                    dL_drotation.m13 += sign * g_world.x;
                    dL_drotation.m23 += sign * g_world.y;
                    dL_drotation.m33 += sign * g_world.z;
                }
            }

            const float dL_dqxx = -dL_drotation.m22 - dL_drotation.m33;
            const float dL_dqyy = -dL_drotation.m11 - dL_drotation.m33;
            const float dL_dqzz = -dL_drotation.m11 - dL_drotation.m22;
            const float dL_dqxy = dL_drotation.m12 + dL_drotation.m21;
            const float dL_dqxz = dL_drotation.m13 + dL_drotation.m31;
            const float dL_dqyz = dL_drotation.m23 + dL_drotation.m32;
            const float dL_dqrx = dL_drotation.m32 - dL_drotation.m23;
            const float dL_dqry = dL_drotation.m13 - dL_drotation.m31;
            const float dL_dqrz = dL_drotation.m21 - dL_drotation.m12;
            const float dL_dq_norm_helper = qxx * dL_dqxx + qyy * dL_dqyy + qzz * dL_dqzz + qxy * dL_dqxy + qxz * dL_dqxz + qyz * dL_dqyz + qrx * dL_dqrx + qry * dL_dqry + qrz * dL_dqrz;
            const float4 dL_draw_rotation = 2.0f * make_float4(qx * dL_dqrx + qy * dL_dqry + qz * dL_dqrz - qr * dL_dq_norm_helper, 2.0f * qx * dL_dqxx + qy * dL_dqxy + qz * dL_dqxz + qr * dL_dqrx - qx * dL_dq_norm_helper, 2.0f * qy * dL_dqyy + qx * dL_dqxy + qz * dL_dqyz + qr * dL_dqry - qy * dL_dq_norm_helper, 2.0f * qz * dL_dqzz + qx * dL_dqxz + qy * dL_dqyz + qr * dL_dqrz - qz * dL_dq_norm_helper) / q_norm_sq_safe;
            const float4 clamped_rotation = clamp_grad4(dL_draw_rotation);
const auto out=clamp_output?clamped_rotation:dL_draw_rotation;return {out.x,out.y,out.z,out.w};}
}
#undef __host__
#undef __device__
