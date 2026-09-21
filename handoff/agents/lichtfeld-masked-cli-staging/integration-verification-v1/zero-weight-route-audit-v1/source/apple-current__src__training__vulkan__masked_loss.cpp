/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "masked_loss.hpp"
#include <array>
#include <bit>
#include <cmath>

namespace lfs::training::vulkan {
namespace {
namespace bridge = masked_image_bridge;
namespace photo = masked_photometric;
void idle(Session& s) {
    if(s.pipeline.isCommandBatchInProgress())
        throw std::logic_error("Composed masked loss cannot nest inside a GPU batch");
}
void no_alias(const Buffer<float>& input, const Buffer<float>& output) {
    if(&input==&output || (input.deviceBuffer.buffer!=VK_NULL_HANDLE &&
                          input.deviceBuffer.buffer==output.deviceBuffer.buffer))
        throw std::invalid_argument("Masked loss input aliases its output or private workspace");
}
// Buffer<T> device ownership is external; swapping just the vector with its
// device descriptor transfers ownership without any new allocations or copies.
void exchange(Buffer<float>& a, Buffer<float>& b) noexcept {
    a.swap(b);
    const auto previous=a.deviceBuffer;
    a.deviceBuffer=b.deviceBuffer;
    b.deviceBuffer=previous;
}
} // namespace

struct MaskedLossOperation::Workspace {
    Session& s;
    bridge::Foundation images;
    mask::Foundation masks;
    photo::Foundation photometric;
    Buffer<float> prediction,alpha,target,weights,alpha_gradient,rgb_gradient;
    Buffer<float> photo_loss,auxiliary_loss,denominator,total,image_gradient,status;
    explicit Workspace(Session& session):s(session),images(s),masks(s),photometric(s) {}
    auto buffers() {
        return std::array<Buffer<float>*,12>{&prediction,&alpha,&target,&weights,&alpha_gradient,
            &rgb_gradient,&photo_loss,&auxiliary_loss,&denominator,&total,&image_gradient,&status};
    }
    ~Workspace() {
        s.pipeline.cancelCommandBatch();
        for(auto* b:buffers()) s.pipeline.destroyBuffer(b->deviceBuffer);
    }
    void resize(const MaskedLossRequest& r) {
        const auto z=bridge::sizes(r.state.shape);
        const auto target_words=r.target.dtype==mask::DType::Float32?z.rgb_words:z.packed_rgb_words;
        const std::array<size_t,12> words{z.rgb_words,z.pixels,
            r.target.layout==photo::Layout::HWC?target_words:1,z.pixels,z.pixels,z.rgb_words,
            1,1,1,1,z.state_words,1};
        const auto b=buffers();
        for(size_t i=0;i<b.size();++i) s.pipeline.resizeDeviceBuffer(*b[i],words[i],true);
    }
};

void MaskedLossOperation::validate_request(const MaskedLossRequest& r) {
    const auto sh=r.state.shape;
    bridge::sizes(sh);
    if(r.target.shape.height!=sh.height || r.target.shape.width!=sh.width ||
       r.target.shape.channels!=sh.channels || r.target.shape.batch!=sh.batch ||
       (r.target.layout!=photo::Layout::HWC && r.target.layout!=photo::Layout::CHW) ||
       (r.target.dtype!=mask::DType::Float32 && r.target.dtype!=mask::DType::UInt8))
        throw std::invalid_argument("Masked loss requires matching contiguous RGB float/uint8 targets");
    if(r.state.layout!=bridge::StateLayout::HWCAccumRGBRemainingT ||
       (r.state.extent!=bridge::StateExtent::Exact && r.state.extent!=bridge::StateExtent::RendererActivePrefix) ||
       (r.background.layout!=bridge::BackgroundLayout::Color && r.background.layout!=bridge::BackgroundLayout::CHW))
        throw std::invalid_argument("Masked loss requires raw renderer RGB/T and color or CHW background");
    if(uint32_t(r.mode)>uint32_t(mask::Mode::AlphaConsistent) ||
       r.photometric.route!=photo::Route::Coupled || !std::isfinite(r.photometric.ssim_weight) ||
       r.photometric.ssim_weight<0 || r.photometric.ssim_weight>1 ||
       !std::isfinite(r.auxiliary.opacity_power) || !std::isfinite(r.auxiliary.opacity_scale) || r.auxiliary.opacity_scale<0 ||
       !std::isfinite(r.auxiliary.alpha_weight))
        throw std::invalid_argument("Masked loss mode/parameters must select the finite coupled route");
    for(const auto* p:{r.prepared_mask,r.roi}) if(p &&
       (p->shape.height!=sh.height || p->shape.width!=sh.width || uint32_t(p->dtype)>uint32_t(mask::DType::Bool)))
        throw std::invalid_argument("Masked loss plane shape/dtype does not match renderer");
    if(r.roi && r.roi->dtype!=mask::DType::Float32)
        throw std::invalid_argument("Masked loss ROI must be Float32 HW");
    const bool masks_rgb=r.prepared_mask && (r.mode==mask::Mode::Segment ||
        r.mode==mask::Mode::Ignore || r.mode==mask::Mode::SegmentAndIgnore);
    if(!masks_rgb && !r.roi)
        throw std::invalid_argument("Pinned unmasked branch is distinct; composed masked loss requires a photometric mask or ROI");
}
MaskedLossOperation::MaskedLossOperation(Session& session):s(session) {
    idle(s);
    workspace=std::make_unique<Workspace>(s);
    s.pipeline.kernel("masked_loss_sum",std::filesystem::path(LFS_TRAINING_SHADER_ROOT)/"masked_loss_sum.spv",4);
}
MaskedLossOperation::~MaskedLossOperation()=default;

Buffer<float>& MaskedLossOperation::evaluate(const MaskedLossRequest& r) {
    idle(s);validate_request(r);
    auto& w=*workspace;
    const std::array<const Buffer<float>*,5> inputs{&r.state.data,&r.target.data,&r.background.data,
        r.prepared_mask?&r.prepared_mask->data:nullptr,r.roi?&r.roi->data:nullptr};
    for(const auto* input:inputs) if(input) {
        for(const auto* b:w.buffers()) no_alias(*input,*b);
        for(const auto* name:{"loss_scalar","image_gradient"}) {
            const auto it=s.buffers.find(name);
            if(it!=s.buffers.end()) no_alias(*input,it->second);
        }
    }
    w.resize(r); // Only private staging changes before publication.
    const auto shape=r.state.shape;
    const mask::Shape hw{shape.height,shape.width};
    const Buffer<float>* target=&r.target.data;
    if(r.target.layout==photo::Layout::HWC) {
        w.images.transpose(r.target,photo::Layout::CHW,w.target);
        target=&w.target;
    }
    w.images.compose(r.state,r.background,w.prediction,&w.alpha);
    const mask::Plane alpha{w.alpha,hw};
    w.masks.evaluate(hw,r.mode,r.prepared_mask,r.roi,&alpha,r.auxiliary,
                     w.weights,w.alpha_gradient,w.auxiliary_loss);
    w.photometric.evaluate({{w.prediction,shape},{*target,shape,r.target.dtype},{w.weights,hw}},
                           r.photometric,{w.rgb_gradient,w.photo_loss,w.denominator});
    const bridge::AuxiliaryAlphaAdjoint auxiliary{{w.alpha_gradient,hw}};
    w.images.adjoint({w.rgb_gradient,shape},r.background,&auxiliary,w.image_gradient);
    s.clear(w.status,1);
    const std::array<uint32_t,4> push{};
    {
        DeviceGuard batch(&s.pipeline);
        s.pipeline.dispatch("masked_loss_sum",{{1,1}},push.data(),sizeof(push),
            {{w.photo_loss.deviceBuffer,Access::ComputeRead},{w.auxiliary_loss.deviceBuffer,Access::ComputeRead},
             {w.total.deviceBuffer,Access::ComputeWrite},{w.status.deviceBuffer,Access::ComputeReadWrite}});
    }
    if(std::bit_cast<uint32_t>(s.read(w.status,1)[0]))
        throw std::runtime_error("Masked loss refused nonfinite total; previous loss/image gradient unchanged");

    // Map allocation (if any) precedes both non-throwing descriptor swaps.
    // Old public buffers become private reusable workspace, not leaked handles.
    auto& loss=s.buffers["loss_scalar"];
    auto& gradient=s.buffers["image_gradient"];
    exchange(loss,w.total);
    exchange(gradient,w.image_gradient);
    return loss;
}
} // namespace lfs::training::vulkan
