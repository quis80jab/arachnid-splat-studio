/* SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "training/vulkan/masked_photometric.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace lfs::training::vulkan::normal_loss {
inline constexpr char kSourceCommit[]="02f40876803a2cfb78c9602be2dc05a4e433280f";
using Shape=masked_photometric::Shape;
using Image=masked_photometric::Image;
enum class Mode : uint32_t { PriorMap, DepthConsistency, PriorDepth, Flatten };
enum class PriorSpace : uint32_t { DecodedCamera, EncodedRGB, OpenGLCamera, World, UnresolvedAuto };
struct Inputs {
    Image rendered; // Float32 accumulated camera-space normal, CHW
    mask::Plane alpha; // Float32 HW alpha, NOT remaining transmittance
    Image prior; // decoded camera-space prior, CHW; normalized by the kernel
    const mask::Plane* roi=nullptr; // pinned trainer supplies ROI, not photo mask
};
struct Options {
    float weight=.05f;
    Mode mode=Mode::PriorMap;
    PriorSpace prior_space=PriorSpace::DecodedCamera;
};
struct Outputs {
    Buffer<float>& gradient; // 3P, overwritten; derivative w.r.t. rendered normal only
    Buffer<float>& loss; // one float, overwritten
    Buffer<float>* diagnostics=nullptr; // five floats: valid,sumAlpha,count,meanCos,invNorm
};
struct Sizes {size_t pixels,normal_words,partial_words;uint32_t groups;};
inline Sizes sizes(Shape shape){
    constexpr size_t limit=size_t(std::numeric_limits<int32_t>::max())/3;
    if(!shape.height||!shape.width||shape.batch!=1||shape.channels!=3||
       shape.height>limit||shape.width>limit/shape.height)
        throw std::invalid_argument("Normal loss requires bounded positive N=1 C=3 dimensions");
    const size_t p=shape.height*shape.width;
    const auto groups=uint32_t(std::min((p+255)/256,size_t{1024}));
    return {p,3*p,6*size_t(groups),groups};
}
// Exact host schedule expression in the pin (trainer.cpp:423,5787-5791).
// Kernel evaluation itself has no schedule: parent uses this before requesting
// renderer normals; also gate on FastGS backward, positive weight and prior availability.
inline int32_t start_iteration(int32_t resolved_total_iterations){
    return int32_t(.2f*float(std::max(int32_t{1},resolved_total_iterations)));
}
inline bool scheduled(bool use_normal_loss,int32_t iteration,int32_t resolved_total_iterations){
    if(iteration<0)throw std::invalid_argument("Normal loss iteration must be nonnegative");
    return use_normal_loss&&iteration>=start_iteration(resolved_total_iterations);
}

// Standalone pinned PRIOR MAP primitive only. Other modes refuse explicitly;
// this is not the complete trainer feature, which also calls PriorDepth and
// consistency/flattening. Alpha, prior, ROI and normalizer are detached.
// All GPU work stays resident; readback is one validation word, no loss/image.
// Invalid input samples SKIP as in CUDA; finite arithmetic overflow refuses.
// Metadata, budget and numerical refusal preserve all caller outputs.
class Foundation {
public:
    // Explicit compiled shader directory allows staging outside the fork/build.
    Foundation(Session&,const std::filesystem::path& shader_directory);
    Foundation(const Foundation&)=delete;
    Foundation& operator=(const Foundation&)=delete;
    void evaluate(Inputs,Options,Outputs);
private:
    Session& s;
};
}
