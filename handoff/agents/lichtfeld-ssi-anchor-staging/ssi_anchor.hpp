/* SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>
#ifndef SSI_ANCHOR_CPU_ONLY
#include "training/vulkan/runtime.hpp"
#endif

namespace lfs::training::vulkan::ssi_anchor {
inline constexpr char kSourceCommit[] = "02f40876803a2cfb78c9602be2dc05a4e433280f";
inline constexpr size_t kPairCapacity = 262144;
inline constexpr size_t kMinSamples = 256;
inline constexpr float kNearPlane = .01f;
struct Pair { float x, y; }; // (loaded prior, camera-space z); never inverse z
struct Candidate {
    bool valid = false;
    float scale = 0, shift = 0, corr = 0;
    int samples = 0;
};
struct Anchor {
    bool valid = false;
    int model = 0; // 0: disparity; 1: depth
    float scale = 0, shift = 0, floor = 0, corr = 0;
    int samples = 0;
    Candidate disparity, depth;
};
enum class Prior : uint32_t { Auto = 0, Disparity = 1, Depth = 2 };
enum class DType : uint32_t { Float32, UInt8, UInt16, Float16 };
struct CloudShape { size_t points; size_t components = 3; DType dtype = DType::Float32; };
struct PriorShape { size_t height, width; size_t channels = 1; DType dtype = DType::Float32; };
struct Intrinsics { float fx, fy, cx, cy; };
inline constexpr float kInfinity = std::numeric_limits<float>::infinity();
struct Bounds {
    std::array<float, 3> lo{-kInfinity, -kInfinity, -kInfinity};
    std::array<float, 3> hi{kInfinity, kInfinity, kInfinity};
};
// Explicit caller policy, in addition to Session's device/staging allocation ledger.
// host_bytes is a conservative maximum LIVE module-owned startup host allocation.
// workspace_bytes is fixed collect scratch: pairs + (counter,status), 2,097,160 bytes.
struct Limits { size_t host_bytes, workspace_bytes; };
struct Layout { size_t point_words, prior_words, stride, sampled, groups; };
inline constexpr size_t kWorkspaceBytes = 4 * (2*kPairCapacity + 2);
inline constexpr size_t kFitHostBytes = 64*kPairCapacity;
[[nodiscard]] Layout layout(CloudShape cloud, PriorShape prior);
void validate_intrinsics(Intrinsics);
void validate_bounds(const Bounds&);
// Rescale existing camera intrinsics exactly as the pinned cache does (Float32).
[[nodiscard]] Intrinsics scale_intrinsics(Intrinsics camera, size_t camera_width,
                                         size_t camera_height, PriorShape prior);
// Source-native CPU startup work only: exact robust axis quantiles, then RANSAC.
// No caller output mutation. Nonfinite cloud coordinates are independently ignored
// by the bounds estimator, exactly as pinned. Invalid direct sample pairs refuse.
[[nodiscard]] Bounds cloud_bounds(std::span<const float> xyz, Limits);
[[nodiscard]] Anchor fit_samples(std::span<const Pair> pairs, Limits);
struct Resolution {
    Prior prior = Prior::Auto;
    std::vector<Anchor> anchors; // same index as input; dropped entries invalid/zero
    size_t dropped_unusable = 0, dropped_sign = 0;
};
// Source dataset selection/sign voting over already deduplicated camera anchors.
// Caller supplies the trainer map's iteration order (rounding of correlation sums).
[[nodiscard]] Resolution resolve(std::span<const Anchor>, Prior configured, Limits);

#ifndef SSI_ANCHOR_CPU_ONLY
struct Cloud { const Buffer<float>& data; CloudShape shape; };
struct Plane { const Buffer<float>& data; PriorShape shape; };
struct Counts { uint32_t accepted, stored, returned; };
struct Collected { Counts counts{}; std::vector<Pair> pairs; };
// Startup only, synchronous, non-reentrant; Session outlives Foundation.
// No CUDA/Apple numerical parity claim. Atomic append order is unspecified.
class Foundation {
public:
    explicit Foundation(Session&, const std::filesystem::path& shader_directory);
    ~Foundation();
    Foundation(const Foundation&) = delete;
    Foundation& operator=(const Foundation&) = delete;
    // w2c: exact 16 Float32, ROW-major world->camera; shader uses first 12.
    // prior: already decoded/resized/undistorted camera Float32 HW. No raw bytes.
    // source count<256 => empty returned pairs; counts still expose raw collection.
    [[nodiscard]] Collected collect(Cloud, Plane, const Buffer<float>& w2c,
                                    Intrinsics scaled, Bounds, Limits);
    [[nodiscard]] Anchor fit_camera(Cloud, Plane, const Buffer<float>& w2c,
                                    Intrinsics scaled, Bounds, Limits);
    // Source explicitly copies initial cloud to CPU for its bounds estimator.
    [[nodiscard]] Bounds bounds(Cloud, Limits);
    // Optional GPU handoff: output is exactly 2*kPairCapacity Float32 words;
    // first stored pairs meaningful, remaining words zero (authored padding).
    // Even for <256, stored pairs remain visible here, but returned=0.
    // All VkBuffer output/input aliases refuse, including disjoint views.
    // Metadata/allocation/numeric refusal leaves caller output bytes unchanged.
    [[nodiscard]] Counts collect_device(Cloud, Plane, const Buffer<float>& w2c,
                                        Intrinsics scaled, Bounds, Limits,
                                        Buffer<float>& output_pairs);
private:
    [[nodiscard]] Counts dispatch(Cloud, Plane, const Buffer<float>&,
                                  Intrinsics, Bounds, Limits);
    Session& s;
    Buffer<float> pairs_, control_; // private transactional outputs
};
#endif
} // namespace lfs::training::vulkan::ssi_anchor
