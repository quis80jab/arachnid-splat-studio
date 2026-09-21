/* SPDX-License-Identifier: GPL-3.0-or-later */
// Startup CPU stages already performed on CPU in the pinned CUDA application.
#include "ssi_anchor.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#ifdef __FAST_MATH__
#error "SSI anchor pinned CPU arithmetic requires fast-math disabled"
#endif

namespace lfs::training::vulkan::ssi_anchor {
namespace {
constexpr size_t max_words = size_t(UINT32_MAX)/4;
void budget(size_t needed, size_t available) {
    if (needed > available) throw std::length_error("SSI anchor host budget exceeded");
}
bool subnormal(float v) { return std::fpclassify(v)==FP_SUBNORMAL; }
void candidate_check(const Candidate& c) {
    if (c.valid && (!std::isfinite(c.scale)||!std::isfinite(c.shift)||!std::isfinite(c.corr)||
                    c.samples<256||size_t(c.samples)>kPairCapacity))
        throw std::invalid_argument("SSI anchor nonfinite or out-of-range candidate");
}
void anchor_check(const Anchor& a) {
    candidate_check(a.disparity); candidate_check(a.depth);
    if ((a.valid || a.disparity.valid || a.depth.valid) &&
        (!std::isfinite(a.floor)||a.floor<=0||!std::isfinite(a.scale)||
         !std::isfinite(a.shift)||!std::isfinite(a.corr)||a.model<0||a.model>1))
        throw std::invalid_argument("SSI anchor nonfinite or invalid fitted anchor");
}
namespace pinned {
using float2 = Pair;
using DepthAnchor = Anchor;
using DepthAnchorCandidate = Candidate;
constexpr size_t kRansacScoreSubset = 16384;
constexpr int kRansacIterations = 256;
constexpr int kMinAnchorSamples = 256;
constexpr float kMinAnchorCorr = .35f;
constexpr float kMinAnchorInlierFraction = .3f;
constexpr double kMinVariance = 1e-20;
constexpr float kDepthLossFloorFraction = .05f;
constexpr float kDepthLossTargetVarRidge = 1.5e-5f;
constexpr float kDepthLossFlatPriorVar = 4.f*kDepthLossTargetVarRidge;
#include "ssi_anchor_pinned.inc"
}
}
Layout layout(CloudShape cloud, PriorShape prior) {
    if (cloud.components!=3 || cloud.dtype!=DType::Float32 ||
        prior.channels!=1 || prior.dtype!=DType::Float32 ||
        !prior.height || !prior.width || prior.height>max_words ||
        prior.width>max_words/prior.height || cloud.points>max_words/3)
        throw std::invalid_argument("SSI anchor requires contiguous Float32 Nx3, HW within 32-bit byte indices");
    const size_t stride=std::max(size_t{1},cloud.points/kPairCapacity);
    const size_t sampled=(cloud.points+stride-1)/stride;
    return {cloud.points*3,prior.height*prior.width,stride,sampled,
            std::min((sampled+255)/256,size_t{1024})};
}
void validate_intrinsics(Intrinsics k) {
    // Finite zero/negative focal values are mechanically reached by the pinned
    // collector; do not replace them with an invented positive-focal default.
    for (float v:{k.fx,k.fy,k.cx,k.cy})
        if (!std::isfinite(v)||subnormal(v))
            throw std::invalid_argument("SSI anchor intrinsics must be finite non-subnormal Float32");
}
void validate_bounds(const Bounds& b) {
    for(size_t i=0;i<3;++i) if(std::isnan(b.lo[i])||std::isnan(b.hi[i])||
        b.lo[i]>b.hi[i]||b.lo[i]==std::numeric_limits<float>::infinity()||
        b.hi[i]==-std::numeric_limits<float>::infinity()||subnormal(b.lo[i])||subnormal(b.hi[i]))
        throw std::invalid_argument("SSI anchor invalid bounds; only -inf lower/+inf upper are supported");
}
Intrinsics scale_intrinsics(Intrinsics k,size_t w,size_t h,PriorShape p) {
    (void)layout({0},p);validate_intrinsics(k);
    if(!w||!h||w>size_t(INT32_MAX)||h>size_t(INT32_MAX))
        throw std::invalid_argument("SSI anchor camera dimensions must be positive int32");
    const float sx=static_cast<float>(p.width)/static_cast<float>(w);
    const float sy=static_cast<float>(p.height)/static_cast<float>(h);
    Intrinsics out{k.fx*sx,k.fy*sy,k.cx*sx,k.cy*sy};validate_intrinsics(out);return out;
}
Bounds cloud_bounds(std::span<const float> xyz,Limits limits) {
    if(xyz.size()%3||xyz.size()>max_words)
        throw std::invalid_argument("SSI anchor bounds requires Nx3 Float32 within index bound");
    const size_t n=xyz.size()/3,stride=std::max(size_t{1},n/100000);
    // Include a full source-native cloud readback even for callers supplying a span.
    budget(xyz.size_bytes()+12*(n/stride+1),limits.host_bytes);
    Bounds b;
    std::array<std::vector<float>,3> axes;
    for(auto& v:axes)v.reserve(n/stride+1);
    for(size_t i=0;i<n;i+=stride)for(size_t k=0;k<3;++k)
        if(std::isfinite(xyz[i*3+k]))axes[k].push_back(xyz[i*3+k]);
    for(size_t k=0;k<3;++k){
        auto& v=axes[k];if(v.size()<100)continue;
        const size_t li=v.size()/50,hi=v.size()-1-v.size()/50;
        std::nth_element(v.begin(),v.begin()+li,v.end());const float lo=v[li];
        std::nth_element(v.begin(),v.begin()+hi,v.end());const float top=v[hi];
        const float margin=.5f*std::max(top-lo,1e-3f);
        b.lo[k]=lo-margin;b.hi[k]=top+margin;
        // Finite input overflow in the CPU AABB has no supported bounded contract.
        if(!std::isfinite(b.lo[k])||!std::isfinite(b.hi[k]))
            throw std::overflow_error("SSI anchor robust bounds overflow");
    }
    validate_bounds(b);return b;
}
Anchor fit_samples(std::span<const Pair> pairs,Limits limits) {
    if(pairs.size()>kPairCapacity)throw std::length_error("SSI anchor fit exceeds source pair capacity");
    budget(64*pairs.size(),limits.host_bytes);
    for(const Pair p:pairs)if(!std::isfinite(p.x)||p.x<=0||subnormal(p.x)||
                              !std::isfinite(p.y)||p.y<=kNearPlane)
        throw std::invalid_argument("SSI anchor fit requires source-collected finite positive prior and z>.01");
    const auto anchor=pinned::fit_depth_anchor_from_samples(std::vector<Pair>(pairs.begin(),pairs.end()));
    anchor_check(anchor);return anchor;
}
Resolution resolve(std::span<const Anchor> input,Prior configured,Limits limits) {
    if(uint32_t(configured)>2)throw std::invalid_argument("SSI anchor unknown prior mode");
    if(input.size()>limits.host_bytes/(2*sizeof(Anchor)))throw std::length_error("SSI anchor resolution budget");
    double qs=0,zs=0;size_t nq=0,nz=0;
    for(const auto& a:input){anchor_check(a);if(a.disparity.valid){qs+=std::fabs(a.disparity.corr);++nq;}
        if(a.depth.valid){zs+=std::fabs(a.depth.corr);++nz;}}
    Resolution out;out.prior=configured;out.anchors.resize(input.size());
    if(configured==Prior::Auto && (nq||nz))out.prior=qs>=zs?Prior::Disparity:Prior::Depth;
    if(out.prior==Prior::Auto)return out;
    auto candidate=[&](const Anchor& a)->const Candidate& {return out.prior==Prior::Disparity?a.disparity:a.depth;};
    size_t positive=0,negative=0;
    for(const auto& a:input){const auto& c=candidate(a);if(c.valid)(c.scale>0?positive:negative)++;}
    const bool filter=positive!=negative&&(positive+negative)>0,keep_positive=positive>negative;
    for(size_t i=0;i<input.size();++i){const auto& c=candidate(input[i]);
        if(!c.valid){++out.dropped_unusable;continue;}
        if(filter&&((c.scale>0)!=keep_positive)){++out.dropped_sign;continue;}
        auto& a=out.anchors[i];a=input[i];a.valid=c.valid;a.model=out.prior==Prior::Depth?1:0;
        a.scale=c.scale;a.shift=c.shift;a.corr=c.corr;a.samples=c.samples;
    }
    return out;
}
} // namespace lfs::training::vulkan::ssi_anchor
