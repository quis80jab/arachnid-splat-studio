/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "normal_loss.hpp"
#include <array>
#include <bit>
#include <type_traits>

namespace lfs::training::vulkan::normal_loss {
namespace {
struct Push {uint32_t pixels,groups,has_roi,reserved;float weight;uint32_t pad0,pad1,pad2;};
static_assert(sizeof(Push)==32&&alignof(Push)==4&&std::is_standard_layout_v<Push>);
static_assert(offsetof(Push,pixels)==0&&offsetof(Push,groups)==4&&offsetof(Push,has_roi)==8&&
              offsetof(Push,reserved)==12&&offsetof(Push,weight)==16&&offsetof(Push,pad0)==20&&
              offsetof(Push,pad1)==24&&offsetof(Push,pad2)==28);
static_assert(std::endian::native==std::endian::little);
Binding rd(const Buffer<float>& b){return {b.deviceBuffer,Access::ComputeRead};}
Binding wr(const Buffer<float>& b){return {b.deviceBuffer,Access::ComputeWrite};}
Binding rw(const Buffer<float>& b){return {b.deviceBuffer,Access::ComputeReadWrite};}
void idle(Session& s){if(s.pipeline.isCommandBatchInProgress())throw std::logic_error("Normal loss cannot nest in a GPU batch");}
void extent(Session& s,const Buffer<float>& b,size_t words){
    VkPhysicalDeviceProperties p{};vkGetPhysicalDeviceProperties(s.context.physical,&p);
    const auto& v=b.deviceBuffer;const size_t bytes=words*4;
    if(!words||v.buffer==VK_NULL_HANDLE||v.size!=bytes||v.size>v.capacity||!v.hasValidViewBounds()||
       !v.containsRange(0,bytes)||bytes>p.limits.maxStorageBufferRange||
       v.offset%std::max<VkDeviceSize>(4,p.limits.minStorageBufferOffsetAlignment))
        throw std::invalid_argument("Normal loss requires exact aligned live buffer extents");
}
void no_alias(const Buffer<float>& a,const Buffer<float>& b){
    if(&a==&b || a.deviceBuffer.buffer==b.deviceBuffer.buffer)
        throw std::invalid_argument("Normal loss output alias (including disjoint views) is unsupported");
}
bool same(Shape a,Shape b){return a.height==b.height&&a.width==b.width&&a.channels==b.channels&&a.batch==b.batch;}
void image(Session& s,Image im,Shape sh,size_t words){
    if(!same(im.shape,sh)||im.dtype!=mask::DType::Float32||im.layout!=masked_photometric::Layout::CHW)
        throw std::invalid_argument("Normal loss requires same-shape Float32 contiguous CHW normals");
    extent(s,im.data,words);
}
void plane(Session& s,mask::Plane p,Shape sh,size_t words){
    if(p.shape.height!=sh.height||p.shape.width!=sh.width||p.dtype!=mask::DType::Float32)
        throw std::invalid_argument("Normal loss requires same-shape Float32 HW alpha/ROI");
    extent(s,p.data,words);
}
struct Temporary {
    Session& s;std::vector<std::unique_ptr<Buffer<float>>> buffers;
    explicit Temporary(Session& session):s(session){}
    ~Temporary(){s.pipeline.cancelCommandBatch();for(auto& b:buffers)s.pipeline.destroyBuffer(b->deviceBuffer);}
    Buffer<float>& add(size_t words,bool clear=false){
        buffers.push_back(std::make_unique<Buffer<float>>());auto& b=*buffers.back();
        s.pipeline.resizeDeviceBuffer(b,words,false);if(clear)s.clear(b,words);return b;
    }
};
void copy(Session& s,const Buffer<float>& a,Buffer<float>& b){
    using lfs::rendering::vulkan::DeclaredAccess;
    const std::array<DeclaredAccess,2> access{{{&a.deviceBuffer,Access::TransferRead},{&b.deviceBuffer,Access::TransferWrite}}};
    s.pipeline.planTransfer(access);const VkBufferCopy region{a.deviceBuffer.offset,b.deviceBuffer.offset,b.deviceBuffer.size};
    vkCmdCopyBuffer(s.pipeline.activeCommandBuffer(),a.deviceBuffer.buffer,b.deviceBuffer.buffer,1,&region);
}
}
Foundation::Foundation(Session& session,const std::filesystem::path& dir):s(session){
    idle(s);
    // Session explicitly enables shaderInt64; software binary64 avoids an
    // unsupported/unenabled shaderFloat64 feature on the Apple device.
    for(const auto& [name,count]:{std::pair{"normal_loss_stats",6},{"normal_loss_finalize",3},
                                {"normal_loss_gradient",8},{"normal_loss_loss",4}})
        s.pipeline.kernel(name,dir/(std::string(name)+".spv"),count);
}
void Foundation::evaluate(Inputs in,Options opt,Outputs out){
    idle(s);const auto z=normal_loss::sizes(in.rendered.shape);
    if(opt.mode!=Mode::PriorMap)throw std::invalid_argument("Only pinned PriorMap normal loss is implemented; depth/consistency/flatten modes refuse");
    if(opt.prior_space!=PriorSpace::DecodedCamera)throw std::invalid_argument("Normal prior must already be decoded/resolved to camera space");
    if(!std::isfinite(opt.weight)||opt.weight<0)throw std::invalid_argument("Normal loss weight must be finite and nonnegative");
    image(s,in.rendered,in.rendered.shape,z.normal_words);image(s,in.prior,in.rendered.shape,z.normal_words);
    plane(s,in.alpha,in.rendered.shape,z.pixels);if(in.roi)plane(s,*in.roi,in.rendered.shape,z.pixels);
    extent(s,out.gradient,z.normal_words);extent(s,out.loss,1);if(out.diagnostics)extent(s,*out.diagnostics,5);
    const std::array<const Buffer<float>*,4> inputs{&in.rendered.data,&in.alpha.data,&in.prior.data,in.roi?&in.roi->data:nullptr};
    const std::array<Buffer<float>*,3> outputs{&out.gradient,&out.loss,out.diagnostics};
    for(size_t i=0;i<outputs.size();++i)if(outputs[i]){
        for(const auto* input:inputs)if(input)no_alias(*outputs[i],*input);
        for(size_t j=0;j<i;++j)if(outputs[j])no_alias(*outputs[i],*outputs[j]);
    }
    Temporary tmp(s);auto& gradient=tmp.add(z.normal_words);auto& scalar=tmp.add(1);
    auto& finals=tmp.add(5);auto& partials=tmp.add(z.partial_words);auto& status=tmp.add(1,true);
    const auto& roi=in.roi?in.roi->data:tmp.add(1);
    const Push push{uint32_t(z.pixels),z.groups,uint32_t(in.roi!=nullptr),0,opt.weight,0,0,0};
    auto launch=[&](const char* name,uint32_t groups,std::vector<Binding> bindings){
        s.pipeline.dispatch(name,{{size_t(groups)*256,256}},&push,sizeof(push),bindings);
    };
    {
        DeviceGuard batch(&s.pipeline);
        launch("normal_loss_stats",z.groups,{rd(in.rendered.data),rd(in.alpha.data),rd(in.prior.data),rd(roi),wr(partials),rw(status)});
        launch("normal_loss_finalize",1,{rd(partials),wr(finals),rw(status)});
        launch("normal_loss_gradient",z.groups,{rd(in.rendered.data),rd(in.alpha.data),rd(in.prior.data),rd(roi),rd(finals),wr(gradient),wr(partials),rw(status)});
        launch("normal_loss_loss",1,{rd(partials),rd(finals),wr(scalar),rw(status)});
    }
    if(std::bit_cast<uint32_t>(s.read(status,1)[0]))
        throw std::runtime_error("Normal loss refused finite-input arithmetic overflow; caller outputs unchanged");
    {DeviceGuard batch(&s.pipeline);copy(s,gradient,out.gradient);copy(s,scalar,out.loss);if(out.diagnostics)copy(s,finals,*out.diagnostics);}
}
}
