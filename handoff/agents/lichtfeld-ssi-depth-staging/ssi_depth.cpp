/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "ssi_depth.hpp"
#include <bit>
#include <cmath>
#include <type_traits>

namespace lfs::training::vulkan::ssi_depth {
namespace {
struct Push {
    uint32_t width, height, n, groups;
    uint32_t weighted, anchored, model, reserved;
    float weight, lambda, quantization, scale, shift, floor, pad0, pad1;
};
static_assert(sizeof(Push)==64 && alignof(Push)==4 && offsetof(Push,weight)==32);
static_assert(std::is_standard_layout_v<Push> && std::endian::native==std::endian::little);
Binding rd(const Buffer<float>& b) { return {b.deviceBuffer, Access::ComputeRead}; }
Binding wr(const Buffer<float>& b) { return {b.deviceBuffer, Access::ComputeWrite}; }
Binding rw(const Buffer<float>& b) { return {b.deviceBuffer, Access::ComputeReadWrite}; }
void idle(Session& s) {
    if (s.pipeline.isCommandBatchInProgress())
        throw std::logic_error("SSI depth cannot nest its status preflight in a command batch");
}
void extent(Session& s, const Buffer<float>& b, size_t words) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(s.context.physical, &props);
    const auto& v=b.deviceBuffer; const size_t bytes=4*words;
    if (!words || v.buffer==VK_NULL_HANDLE || v.size!=bytes || v.size>v.capacity ||
        !v.hasValidViewBounds() || !v.containsRange(0,bytes) ||
        v.offset % std::max<VkDeviceSize>(4,props.limits.minStorageBufferOffsetAlignment) ||
        bytes>props.limits.maxStorageBufferRange)
        throw std::invalid_argument("SSI depth requires exact, valid, aligned storage extents");
}
void plane(Session& s, Plane p, Shape shape, size_t n) {
    if (p.dtype!=DType::Float32 || p.shape.height!=shape.height || p.shape.width!=shape.width)
        throw std::invalid_argument("SSI depth plane shape/dtype mismatch");
    extent(s,p.data,n);
}
void no_alias(const Buffer<float>& a,const Buffer<float>& b) {
    if (&a==&b || a.deviceBuffer.buffer==b.deviceBuffer.buffer)
        throw std::invalid_argument("SSI depth output alias, including disjoint views");
}
void copy(Session& s,const Buffer<float>& from,Buffer<float>& to) {
    using lfs::rendering::vulkan::DeclaredAccess;
    const std::array<DeclaredAccess,2> uses{{{&from.deviceBuffer,Access::TransferRead},
                                          {&to.deviceBuffer,Access::TransferWrite}}};
    s.pipeline.planTransfer(uses);
    VkBufferCopy region{from.deviceBuffer.offset,to.deviceBuffer.offset,to.deviceBuffer.size};
    vkCmdCopyBuffer(s.pipeline.activeCommandBuffer(),from.deviceBuffer.buffer,to.deviceBuffer.buffer,1,&region);
}
}
Foundation::Foundation(Session& session):s(session) {
    idle(s);
    for (const auto& [name,bindings]:{std::pair{"primary",6}, {"primary_reduce",3},
        {"inverse",7}, {"alignment",3}, {"gradient",9}, {"loss_reduce",4}}) {
        const std::string key=std::string("ssi_depth_")+name;
        s.pipeline.kernel(key,std::filesystem::path(LFS_TRAINING_SHADER_ROOT)/(key+".spv"),bindings);
    }
}
Foundation::~Foundation() {
    for (auto& b:workspace_) s.pipeline.destroyBuffer(b.deviceBuffer);
}
void Foundation::evaluate(Plane depth,Plane alpha,Plane target,const Plane* pixel_weight,
                         const ResolvedAnchor* anchor,Parameters q,Buffer<float>& gd,
                         Buffer<float>& ga,Buffer<float>& loss,Buffer<float>* diagnostics) {
    idle(s);
    const auto z=sizes(depth.shape);
    if (uint32_t(q.mode)>2 || !std::isfinite(q.loss_weight) || q.loss_weight<0 ||
        !std::isfinite(q.gradient_term_weight) || q.gradient_term_weight<0 || !std::isfinite(q.quantization_step))
        throw std::invalid_argument("SSI depth requires known mode, finite nonnegative loss/gradient weights, finite quantization");
    const bool anchored=anchor && anchor->valid;
    if (anchored && (uint32_t(anchor->model)>1 ||
        (q.mode==Mode::SSIDisparity && anchor->model!=Model::Disparity) ||
        (q.mode==Mode::SSIDepth && anchor->model!=Model::Depth)))
        throw std::invalid_argument("SSI depth resolved anchor conflicts with requested mode");
    // Source disables for nonpositive floors or nonfinite scale/shift. Preserve
    // that path. Infinite positive floor, which CUDA permits mechanically, is
    // outside the finite startup-anchor contract and is explicitly refused.
    if (anchored && !std::isfinite(anchor->floor))
        throw std::invalid_argument("SSI depth anchor floor must be finite");
    for (auto p:{depth,alpha,target}) plane(s,p,depth.shape,z.pixels);
    if (pixel_weight) plane(s,*pixel_weight,depth.shape,z.pixels);
    extent(s,gd,z.pixels); extent(s,ga,z.pixels); extent(s,loss,1);
    if (diagnostics) extent(s,*diagnostics,SlotCount);
    const std::array<Buffer<float>*,4> outputs{&gd,&ga,&loss,diagnostics};
    for (size_t i=0;i<outputs.size();++i) if (outputs[i]) {
        for (size_t j=0;j<i;++j) if(outputs[j]) no_alias(*outputs[i],*outputs[j]);
        for (const auto* in:std::array<const Plane*,4>{&depth,&alpha,&target,pixel_weight}) if(in) no_alias(*outputs[i],in->data);
    }
    const Push p{uint32_t(depth.shape.width),uint32_t(depth.shape.height),uint32_t(z.pixels),uint32_t(z.groups),
        uint32_t(pixel_weight!=nullptr),uint32_t(anchored),anchored?uint32_t(anchor->model):0,0,
        q.loss_weight,q.gradient_term_weight,std::max(q.quantization_step,0.f),
        anchored?anchor->scale:0,anchored?anchor->shift:0,anchored?anchor->floor:0,0,0};
    const std::array<size_t,6> extents{z.partial_words,SlotCount,z.pixels,z.pixels,1,1};
    // Resizing owns only private buffers; allocation failure cannot touch outputs.
    for (size_t i=0;i<extents.size();++i) {
        s.pipeline.resizeDeviceBuffer(workspace_[i],extents[i],true);
        extent(s,workspace_[i],extents[i]);
    }
    auto& part=workspace_[0]; auto& finals=workspace_[1]; auto& sd=workspace_[2];
    auto& sa=workspace_[3]; auto& sl=workspace_[4]; auto& status=workspace_[5];
    s.clear(status,1);
    const auto& w=pixel_weight?pixel_weight->data:target.data; // read only, unused when absent
    try {
        {
            DeviceGuard batch(&s.pipeline);
            const auto launch=[&](const char* suffix,bool reduce,const std::vector<Binding>& args) {
                s.pipeline.dispatch(std::string("ssi_depth_")+suffix,
                    {{reduce?256:z.groups*256,256}},&p,sizeof(p),args);
            };
            launch("primary",false,{rd(depth.data),rd(alpha.data),rd(target.data),rd(w),wr(part),rw(status)});
            launch("primary_reduce",true,{rd(part),wr(finals),rw(status)});
            launch("inverse",false,{rd(depth.data),rd(alpha.data),rd(target.data),rd(w),rd(finals),wr(part),rw(status)});
            launch("alignment",true,{rd(part),rw(finals),rw(status)});
            launch("gradient",false,{rd(depth.data),rd(alpha.data),rd(target.data),rd(w),rd(finals),wr(sd),wr(sa),wr(part),rw(status)});
            launch("loss_reduce",true,{rd(part),rd(finals),wr(sl),rw(status)});
        }
        if (std::bit_cast<uint32_t>(s.read(status,1)[0]))
            throw std::runtime_error("SSI depth refused nonfinite intermediate/result or unsupported binary64 range; outputs unchanged");
        {
            DeviceGuard batch(&s.pipeline);
            copy(s,sd,gd); copy(s,sa,ga); copy(s,sl,loss);
            if (diagnostics) copy(s,finals,*diagnostics);
        }
    } catch (...) { s.pipeline.cancelCommandBatch(); throw; }
}
} // namespace lfs::training::vulkan::ssi_depth
