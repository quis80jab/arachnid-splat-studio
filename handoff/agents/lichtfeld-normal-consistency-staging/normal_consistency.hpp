/* SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "training/vulkan/masked_photometric.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace lfs::training::vulkan::normal_consistency {
static_assert(sizeof(size_t)>=8,"Consistency workspace accounting requires a 64-bit host");
inline constexpr char kSourceCommit[]="02f40876803a2cfb78c9602be2dc05a4e433280f";
using Shape=masked_photometric::Shape;
using Image=masked_photometric::Image;
enum class Mode : uint32_t { DepthConsistency, PriorMap, PriorDepth, Flatten };
enum class DepthKind : uint32_t { AccumulatedCameraZ, ExpectedCameraZ, RayDistance };
enum class NormalSpace : uint32_t { AccumulatedCamera, World, EncodedRGB };
enum class AlphaKind : uint32_t { Alpha, RemainingTransmittance };
struct Intrinsics {float fx,fy,cx,cy;}; // already scaled to this rendered image, pixel centers at +0.5
struct Inputs {
    Image normal; // Float32 CHW accumulated camera-space normal
    mask::Plane depth; // Float32 HW accumulated camera-Z, NOT expected depth
    mask::Plane alpha; // Float32 HW alpha, NOT remaining transmittance
    const mask::Plane* roi=nullptr; // optional raw Float32 ROI weight; not a photo mask
};
struct Options {
    Intrinsics camera;
    float weight=.05f;
    Mode mode=Mode::DepthConsistency;
    DepthKind depth_kind=DepthKind::AccumulatedCameraZ;
    NormalSpace normal_space=NormalSpace::AccumulatedCamera;
    AlphaKind alpha_kind=AlphaKind::Alpha;
    size_t max_workspace_bytes=512u*1024*1024; // logical payload; Session also limits actual allocations
};
struct Outputs {
    Buffer<float>& normal; // 3P, seeded finite gradient, ADDITIVE
    Buffer<float>& depth; // P, seeded finite gradient, ADDITIVE
    Buffer<float>& alpha; // P, seeded finite gradient, ADDITIVE
    Buffer<float>& loss; // 1, overwritten
    Buffer<float>* diagnostics=nullptr; // 5, overwritten: valid,sumAlpha,count,meanCos,invNorm
};
struct Sizes {size_t pixels,normal_words,contribution_words,partial_words,workspace_bytes;uint32_t groups;};
inline Sizes sizes(Shape shape){
    constexpr size_t limit=size_t(std::numeric_limits<int32_t>::max())/8;
    if(!shape.height||!shape.width||shape.batch!=1||shape.channels!=3||
       shape.height>limit||shape.width>limit/shape.height)
        throw std::invalid_argument("Consistency requires bounded positive N=1 C=3 dimensions");
    const size_t p=shape.height*shape.width;
    const auto groups=uint32_t(std::min((p+255)/256,size_t{1024}));
    return {p,3*p,8*p,6*size_t(groups),4*(14*p+6*size_t(groups)+8),groups};
}
inline void validate_options(const Options& o,const Sizes& z){
    if(o.mode!=Mode::DepthConsistency||o.depth_kind!=DepthKind::AccumulatedCameraZ||
       o.normal_space!=NormalSpace::AccumulatedCamera||o.alpha_kind!=AlphaKind::Alpha)
        throw std::invalid_argument("Only DepthConsistency with accumulated camera normal/Z and alpha is supported");
    if(!std::isfinite(o.weight)||o.weight<0||!std::isfinite(o.camera.fx)||!std::isfinite(o.camera.fy)||
       !std::isfinite(o.camera.cx)||!std::isfinite(o.camera.cy)||o.camera.fx<=0||o.camera.fy<=0)
        throw std::invalid_argument("Consistency requires finite intrinsics, positive focal lengths and nonnegative finite weight");
    if(z.workspace_bytes>o.max_workspace_bytes)throw std::length_error("Consistency private workspace budget exceeded");
}
inline int32_t start_iteration(int32_t total){return int32_t(.2f*float(std::max(int32_t{1},total)));}
inline bool scheduled(bool enabled,int32_t iteration,int32_t total){
    if(iteration<0)throw std::invalid_argument("Negative iteration");
    return enabled&&iteration>=start_iteration(total);
}
// Standalone kernel only. Parent applies delayed renderer request and FastGS gates.
// Invalid source samples skip; finite arithmetic overflow and nonfinite gradient
// seeds refuse the entire operation. One status word is read back; no image/loss
// readback or CPU tensor arithmetic. All caller outputs commit only after checks.
// Additive depth/alpha use deterministic gather, not CUDA atomic scheduling.
class Foundation {
public:
    Foundation(Session&,const std::filesystem::path& shader_directory);
    Foundation(const Foundation&)=delete;
    Foundation& operator=(const Foundation&)=delete;
    void evaluate(Inputs,Options,Outputs);
private: Session& s;
};
}
