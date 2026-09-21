/* SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "training/vulkan/runtime.hpp"
#include <array>
#include <climits>
#include <stdexcept>

namespace lfs::training::vulkan::ssi_depth {
inline constexpr char kSourceCommit[] = "02f40876803a2cfb78c9602be2dc05a4e433280f";
enum class Mode : uint32_t { SSI, SSIDisparity, SSIDepth };
enum class Model : uint32_t { Disparity, Depth };
enum class DType : uint32_t { Float32, UInt8, Float16 };
struct Shape { size_t height, width; };
struct Plane { const Buffer<float>& data; Shape shape; DType dtype = DType::Float32; };
// A camera anchor ALREADY resolved against initial geometry, across the dataset.
// SSI does not mean fit to this rendered image. No anchor defaults are invented.
struct ResolvedAnchor { bool valid; Model model; float scale, shift, floor; };
struct Parameters { Mode mode; float loss_weight, gradient_term_weight, quantization_step; };
struct Sizes { size_t pixels, groups, partial_words, workspace_words; };
inline Sizes sizes(Shape sh) {
    // Byte indexing in shaders is uint32: four bytes per float input/output.
    constexpr size_t limit = size_t(UINT32_MAX) / sizeof(float);
    if (!sh.height || !sh.width || sh.height > limit || sh.width > limit / sh.height)
        throw std::invalid_argument("SSI depth requires positive HW within 32-bit byte indexing");
    const size_t n = sh.height * sh.width, g = std::min((n + 255) / 256, size_t(1024));
    return {n, g, 6*g, 2*n + 6*g + 12};
}
// Optional diagnostic output is exactly these ten Float32 values, in CUDA order.
enum Slot : size_t { Valid, AnchorModel, Scale, Shift, Floor, InvNorm, SumAlpha,
                     Count, MeanExpectedDepth, SigmaP, SlotCount };
// One Foundation per Session; synchronous, non-reentrant, outside a command batch.
// Session must outlive it. Persistent private buffers use the existing Session
// allocation ledger. Only ONE status word is read back; all arithmetic is GPU.
class Foundation {
public:
    explicit Foundation(Session& session);
    ~Foundation();
    Foundation(const Foundation&) = delete;
    Foundation& operator=(const Foundation&) = delete;
    // Input planes: exact contiguous Float32 HW (1HW may be metadata-squeezed).
    // d_raw and alpha are rasterizer ACCUMULATIONS, not expected camera-z.
    // Optional pixel_weight is already composed ROI/weight; positive finite
    // values are used, everything else ignored. No hidden conversion/resampling.
    // Missing/valid=false anchor disables loss and adjoints, as in pinned wrapper.
    // Outputs: N, N, 1; optional diagnostics: 10. Overwrite, never accumulate.
    // All output/input and output/output VkBuffer aliases refuse, even disjoint
    // views. Metadata/budget/numerical refusal preserves caller output buffers.
    void evaluate(Plane depth_accum, Plane alpha_accum, Plane target,
                  const Plane* pixel_weight, const ResolvedAnchor* anchor,
                  Parameters parameters, Buffer<float>& grad_depth,
                  Buffer<float>& grad_alpha, Buffer<float>& loss,
                  Buffer<float>* diagnostics = nullptr);
private:
    Session& s;
    // partials, finals, staged depth/alpha gradients, staged loss, status.
    std::array<Buffer<float>, 6> workspace_;
};
} // namespace lfs::training::vulkan::ssi_depth
