#!/usr/bin/env python3
"""Generate test-only host probes from unchanged pinned source fragments."""
import hashlib
import json
from pathlib import Path


def extract(root):
    evidence = root / "source-evidence"
    out = root / "verification"
    records = []
    base = "src/training/rasterization/fastgs/"
    fw = base + "rasterization/include/kernels_forward.cuh"
    bw = base + "rasterization/include/kernels_backward.cuh"
    hm = base + "utils/helper_math.h"

    def fragment(path, start, end):
        source = (evidence / path.replace("/", "__")).read_text()
        begin = source.index(start)
        stop = source.index(end, begin)
        body = source[begin:stop]
        records.append({"path": path, "first_line": source[:begin].count("\n") + 1,
                        "last_line": source[:stop].count("\n"), "sha256": hashlib.sha256(body.encode()).hexdigest()})
        return body

    matrix = fragment(base + "rasterization/include/buffer_utils.h", "    struct mat3x3 {", "    struct __align__(8) mat3x3_triu")
    arithmetic = "".join(fragment(hm, start, end) for start, end in [
        ("inline __host__ __device__ float3 operator-(float3 a, float3 b)", "inline __host__ __device__ void operator-=(float3& a, float3 b)"),
        ("inline __host__ __device__ float4 operator*(float b, float4 a)", "inline __host__ __device__ void operator*=(float4& a, float b)"),
        ("inline __host__ __device__ float4 operator/(float4 a, float b)", "inline __host__ __device__ void operator/=(float4& a, float b)"),
        ("inline __host__ __device__ float dot(float3 a, float3 b)", "inline __host__ __device__ float dot(float4 a, float4 b)"),
    ])
    clamp = fragment(bw, "    constexpr float GRAD_CLAMP_MAX", "    // minBlocks=3")
    forward_geometry = fragment(fw, "        const float3 raw_scale = active ?", "        const mat3x3 rotation_scaled")
    forward_output = fragment(fw, "        // Camera-space unit normal:", "\n    }\n\n    // based on")
    backward_geometry = fragment(bw, "            const float3 raw_scale = raw_scales", "            const mat3x3 rotation_scaled")
    backward_output = fragment(bw, "            if (grad_normal != nullptr) {", "            rotation_grads[0]")
    # These are ordinary host value containers, not assumed CUDA ABI layouts.
    # No reinterpret_cast, serialized structures or CUDA headers are used.
    header = r'''// GENERATED TEST ONLY: unchanged pinned algebra, HOST libm, NO CUDA execution.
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
'''
    assert "DEF float max_raw_scale = 20.0f;" in (evidence / (base + "rasterization/include/rasterization_config.h").replace("/", "__")).read_text()
    arguments = "const std::array<float,3>& s,const std::array<float,4>& q,const std::array<float,3>& p,const std::array<float,12>& W,const std::array<float,3>& c"
    locals_ = r'''
    const int primitive_idx=0;
    const float3 raw_scales[]={{s[0],s[1],s[2]}};
    const float4 raw_rotations[]={{q[0],q[1],q[2],q[3]}};
    const float3 mean3d{p[0],p[1],p[2]},cam_position[]={{c[0],c[1],c[2]}};
    const float4 w2c_r1{W[0],W[1],W[2],W[3]},w2c_r2{W[4],W[5],W[6],W[7]},w2c_r3{W[8],W[9],W[10],W[11]};
'''
    header += matrix + arithmetic + clamp
    header += "inline std::array<float,3> forward(" + arguments + ") {\n"
    header += locals_ + "float3 output{17,17,17};float3* primitive_normals=&output;\n"
    header += "auto body=[&](){bool active=true;\n" + forward_geometry + forward_output + "\n};body();return {output.x,output.y,output.z};}\n"
    header += "inline std::array<float,4> backward(" + arguments + ",const std::array<float,3>& g,const std::array<float,9>& M,bool clamp_output) {\n"
    header += locals_ + backward_geometry
    header += "mat3x3 dL_drotation{M[0],M[1],M[2],M[3],M[4],M[5],M[6],M[7],M[8]};\nconst float3 gradient{g[0],g[1],g[2]};const float3* grad_normal=&gradient;\n"
    header += backward_output
    header += "const auto out=clamp_output?clamped_rotation:dL_draw_rotation;return {out.x,out.y,out.z,out.w};}\n}\n#undef __host__\n#undef __device__\n"
    (out / "pinned_primitive_normal_probe.hpp").write_text(header)
    (out / "pinned-probe-fragments.json").write_text(json.dumps({
        "adaptation": "Host float3/4 value containers, constructors, single-lane active ballot shim, and explicit input/output wrappers; source fragments unchanged. Not CUDA execution or a CUDA ABI proof.",
        "fragments": records,
    }, indent=2) + "\n")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    (root / "verification").mkdir(exist_ok=True)
    extract(root)
