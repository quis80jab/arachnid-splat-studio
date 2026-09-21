/* SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "training/vulkan/runtime.hpp"
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace lfs::training::vulkan::primitive_normal {
inline constexpr char kSourceCommit[] = "02f40876803a2cfb78c9602be2dc05a4e433280f";
static_assert(sizeof(size_t) >= 8);
enum class Layout : uint32_t { PrimitiveMajor, ChannelMajor, Strided };
enum class QuaternionOrder : uint32_t { WXYZ, XYZW };
enum class ScaleSpace : uint32_t { RawLog, ActivatedScale, Variance };
enum class CameraKind : uint32_t { RowMajorWorldToCamera, CameraToWorld, ColumnMajor };
enum class VisibilityKind : uint32_t { FinalSourceTouchedTilesU64LE, BooleanMask, AssumeVisible };
enum class AdjointMode : uint32_t {
    AccumulateNormalUnclamped, // partial derivative ONLY; parent must clamp after all rotation contributions
    CombineMatrixThenClamp,   // required Nx9 other dL/dR; source J after normal addition, then +/-1e4 clamp
    ClampNormalThenAdd        // explicitly unsupported: wrong order in presence of other contributions
};
struct Description {
    size_t primitives;
    Layout layout = Layout::PrimitiveMajor;
    QuaternionOrder quaternion_order = QuaternionOrder::WXYZ;
    ScaleSpace scale_space = ScaleSpace::RawLog;
    CameraKind camera_kind = CameraKind::RowMajorWorldToCamera;
    VisibilityKind visibility = VisibilityKind::FinalSourceTouchedTilesU64LE;
};
struct Inputs {
    const Buffer<float>& raw_scales;       // N*3 Float32
    const Buffer<float>& raw_quaternions;  // N*4 Float32, w,x,y,z
    const Buffer<float>& world_positions;  // N*3 Float32
    const Buffer<float>& touched_tiles;    // N*2 uint32 WORDS: low,high of source uint64; not numeric floats
    const Buffer<float>& world_to_camera;  // 12 Float32, three ROWS of four, last column unused here
    const Buffer<float>& camera_position;  // 3 Float32 world-space camera center, explicit as in source
    Description description;
};
struct Limits { size_t max_workspace_bytes = 512u * 1024 * 1024; };
struct Sizes { size_t n3, n4, n9, tiles, forward_bytes, backward_bytes; uint32_t groups; };
inline Sizes sizes(Description d) {
    if (!d.primitives || d.primitives > size_t(std::numeric_limits<int32_t>::max()) / 9 ||
        d.layout != Layout::PrimitiveMajor || d.quaternion_order != QuaternionOrder::WXYZ ||
        d.scale_space != ScaleSpace::RawLog || d.camera_kind != CameraKind::RowMajorWorldToCamera ||
        d.visibility != VisibilityKind::FinalSourceTouchedTilesU64LE)
        throw std::invalid_argument("Primitive normal requires bounded positive N, raw WXYZ, primitive-major world data and final source uint64 touched-tile visibility");
    const size_t n = d.primitives;
    return {3*n, 4*n, 9*n, 2*n, 4*(3*n+1), 4*(4*n+2), uint32_t(std::min((n+255)/256, size_t{1024}))};
}
inline void validate_mode(AdjointMode mode, bool has_matrix) {
    if (!((mode == AdjointMode::AccumulateNormalUnclamped && !has_matrix) ||
          (mode == AdjointMode::CombineMatrixThenClamp && has_matrix)))
        throw std::invalid_argument("Choose normal-only UNCLAMPED accumulation with no matrix, or combined source clamp with an explicit Nx9 rotation-matrix adjoint");
}
inline void validate_budget(size_t bytes, Limits limits) {
    if (bytes > limits.max_workspace_bytes) throw std::length_error("Primitive normal private workspace budget exceeded");
}

// No renderer/visibility generator or optimizer. Caller supplies same-generation
// final source touched-tile counts and immutable geometry/camera for both calls.
// Visible rows must satisfy the source forward q^2 >= 1e-8 gate; contradiction
// refuses. Invisible rows preserve output bits and don't read geometric data.
// Forward uses denominator >=1e-8, backward >=1e-7 AND recomputes its facing sign.
// This source asymmetry is preserved, not repaired into a generic quaternion AD.
// Active nonfinite/subnormal inputs and out-of-range arithmetic refuse globally.
// Private GPU results publish after a single status-word read. No CPU tensor math.
class Foundation {
public:
    Foundation(Session&, const std::filesystem::path& shader_directory);
    Foundation(const Foundation&) = delete;
    Foundation& operator=(const Foundation&) = delete;
    void forward(Inputs, Buffer<float>& seeded_normals, Limits = {});
    // g_normal: N*3 camera-space primitive adjoint AFTER compositor's per-warp
    // clamp/atomic accumulation, not CHW image gradients. No additional g clamp.
    // Optional other_dR: N*9 ROW-major other rotation-matrix adjoint BEFORE raw
    // quaternion conversion. Required exactly for CombineMatrixThenClamp.
    // Result ADDS to the N*4 raw-quaternion accumulator. Use a ZERO accumulator
    // in combined mode to reproduce the source's complete rotation_grads value;
    // do not also add an already-converted covariance adjoint a second time.
    void backward(Inputs, const Buffer<float>& g_normal, AdjointMode,
                  Buffer<float>& raw_quaternion_accumulator,
                  const Buffer<float>* other_dR = nullptr, Limits = {});
private: Session& s;
};
} // namespace lfs::training::vulkan::primitive_normal
