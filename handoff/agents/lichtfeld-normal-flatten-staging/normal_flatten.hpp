/* SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "training/vulkan/runtime.hpp"
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace lfs::training::vulkan::normal_flatten {
inline constexpr char kSourceCommit[] = "02f40876803a2cfb78c9602be2dc05a4e433280f";
static_assert(sizeof(size_t) >= 8, "Flatten workspace accounting requires a 64-bit host");

enum class Layout : uint32_t { PrimitiveMajor, ChannelMajor, Strided };
enum class ScaleSpace : uint32_t { RawLog, ActivatedScale, Variance };
enum class Boundary : uint32_t { PreFusedAdam, MaskedGradient, AdamUpdate };
struct Shape { size_t primitives; uint32_t channels = 3; };
struct Input {
    const Buffer<float>& raw_scales; // Float32 contiguous [N,3], full live population
    Shape shape;
    Layout layout = Layout::PrimitiveMajor;
    ScaleSpace space = ScaleSpace::RawLog;
};
struct Options {
    float weight = 1.f; // effective weight: caller applies the schedule/gates below
    Boundary boundary = Boundary::PreFusedAdam;
    size_t max_workspace_bytes = 512u * 1024 * 1024; // logical bytes, in addition to Session budget
};
struct Sizes { size_t elements, workspace_bytes; uint32_t groups; };
inline Sizes sizes(Shape shape) {
    constexpr size_t limit = size_t(std::numeric_limits<int32_t>::max()) / 3;
    if (!shape.primitives || shape.primitives > limit || shape.channels != 3)
        throw std::invalid_argument("Flatten requires positive bounded full-population [N,3]");
    const size_t elements = 3 * shape.primitives;
    return {elements, 4 * (elements + 1), uint32_t(std::min((shape.primitives + 255) / 256, size_t{1024}))};
}
inline void validate_options(const Options& o, const Sizes& z) {
    if (o.boundary != Boundary::PreFusedAdam)
        throw std::invalid_argument("Flatten only adds pre-Adam raw-scale gradients; mask/optimizer simulation is unsupported");
    if (!std::isfinite(o.weight) || (o.weight > 0 && std::fpclassify(o.weight) == FP_SUBNORMAL))
        throw std::invalid_argument("Flatten requires finite weight; positive subnormal weight is unsupported");
    if (o.weight > 0 && z.workspace_bytes > o.max_workspace_bytes)
        throw std::length_error("Flatten private workspace budget exceeded");
}
// This is the pinned trainer's Float32 schedule, not integer division by five.
// total is resolved_total_iterations(), including any caller-side extension.
inline int32_t start_iteration(int32_t total) {
    return int32_t(.2f * float(std::max(int32_t{1}, total)));
}
struct Schedule {
    bool use_normal_loss;
    bool fastgs_path;
    bool update_gaussians; // false for PPISP controller distillation freeze
    int32_t iteration;
    int32_t resolved_total_iterations;
};
inline float effective_weight(float configured_weight, Schedule s) {
    if (s.iteration < 0 || !std::isfinite(configured_weight))
        throw std::invalid_argument("Flatten schedule requires nonnegative iteration and finite configured weight");
    return s.use_normal_loss && s.fastgs_path && s.update_gaussians &&
                   s.iteration >= start_iteration(s.resolved_total_iterations)
               ? configured_weight : 0.f;
}

// Adds once to an existing Float32 [N,3] gradient, after raster-gradient clamp
// and the separate all-axis scale regularizer, before any Adam moment update.
// ALL rows participate, including invisible, frozen and crop-damped rows.
// Frozen/crop masks affect later optimizer steps; they MUST NOT scale this delta.
// No scalar loss, normal map, moments, or parameter update is produced.
//
// Active calls refuse nonfinite raw values/seeds, subnormal raw values or the
// selected seed, and nonnormal/overflowing positive intermediates. Unselected
// finite seed bits are preserved. These are stricter bounds than unchecked CUDA.
// Finite weight <= 0 is a bit-exact no-op after metadata/alias checks, without
// reading tensor data, allocating, or checking dormant numerical contents.
// One 4-byte status readback precedes commit; no CPU tensor arithmetic.
// Refusals preserve caller bytes. Device failure during commit is not rollback.
class Foundation {
public:
    Foundation(Session&, const std::filesystem::path& shader_directory);
    Foundation(const Foundation&) = delete;
    Foundation& operator=(const Foundation&) = delete;
    void add(Input, Options, Buffer<float>& seeded_raw_gradient);
private:
    Session& s;
};
} // namespace lfs::training::vulkan::normal_flatten
