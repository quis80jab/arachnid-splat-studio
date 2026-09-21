/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "normal_consistency.hpp"
#include <array>
#include <bit>
#include <type_traits>

namespace lfs::training::vulkan::normal_consistency {
namespace {
struct Push {uint32_t pixels,groups,has_roi,width,height;float weight,fx,fy,cx,cy;};
static_assert(sizeof(Push)==40&&alignof(Push)==4&&std::is_standard_layout_v<Push>);
static_assert(offsetof(Push,pixels)==0&&offsetof(Push,groups)==4&&offsetof(Push,has_roi)==8&&
 offsetof(Push,width)==12&&offsetof(Push,height)==16&&offsetof(Push,weight)==20&&
 offsetof(Push,fx)==24&&offsetof(Push,fy)==28&&offsetof(Push,cx)==32&&offsetof(Push,cy)==36);
static_assert(std::endian::native==std::endian::little);
Binding rd(const Buffer<float>& b){return {b.deviceBuffer,Access::ComputeRead};}
Binding wr(const Buffer<float>& b){return {b.deviceBuffer,Access::ComputeWrite};}
Binding rw(const Buffer<float>& b){return {b.deviceBuffer,Access::ComputeReadWrite};}
void idle(Session& s){if(s.pipeline.isCommandBatchInProgress())throw std::logic_error("Normal consistency cannot nest in a GPU batch");}
void extent(Session& s,const Buffer<float>& b,size_t words){
    VkPhysicalDeviceProperties p{};vkGetPhysicalDeviceProperties(s.context.physical,&p);
    const auto& v=b.deviceBuffer;const size_t bytes=words*4;
    if(!words||v.buffer==VK_NULL_HANDLE||v.size!=bytes||v.size>v.capacity||!v.hasValidViewBounds()||
       !v.containsRange(0,bytes)||bytes>p.limits.maxStorageBufferRange||
       v.offset%std::max<VkDeviceSize>(4,p.limits.minStorageBufferOffsetAlignment))
        throw std::invalid_argument("Normal consistency requires exact aligned live buffer extents");
}
void no_alias(const Buffer<float>& a,const Buffer<float>& b){
    if(&a==&b || a.deviceBuffer.buffer==b.deviceBuffer.buffer)
        throw std::invalid_argument("Normal consistency output alias (including disjoint views) is unsupported");
}
bool same(Shape a,Shape b){return a.height==b.height&&a.width==b.width&&a.channels==b.channels&&a.batch==b.batch;}
void image(Session& s,Image im,Shape sh,size_t words){
    if(!same(im.shape,sh)||im.dtype!=mask::DType::Float32||im.layout!=masked_photometric::Layout::CHW)
        throw std::invalid_argument("Normal consistency requires same-shape Float32 contiguous CHW normals");
    extent(s,im.data,words);
}
void plane(Session& s,mask::Plane p,Shape sh,size_t words){
    if(p.shape.height!=sh.height||p.shape.width!=sh.width||p.dtype!=mask::DType::Float32)
        throw std::invalid_argument("Normal consistency requires same-shape Float32 HW depth/alpha/ROI");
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
    for(const auto& [name,count]:{std::pair{"normal_consistency_stats",6},{"normal_consistency_finalize",3},
         {"normal_consistency_gradient",13},{"normal_consistency_loss",4},{"normal_consistency_gather",7}})
        s.pipeline.kernel(name,dir/(std::string(name)+".spv"),count);
}
void Foundation::evaluate(Inputs in,Options opt,Outputs out){
    idle(s);const auto z=normal_consistency::sizes(in.normal.shape);validate_options(opt,z);
    image(s,in.normal,in.normal.shape,z.normal_words);
    plane(s,in.depth,in.normal.shape,z.pixels);plane(s,in.alpha,in.normal.shape,z.pixels);
    if(in.roi)plane(s,*in.roi,in.normal.shape,z.pixels);
    extent(s,out.normal,z.normal_words);extent(s,out.depth,z.pixels);extent(s,out.alpha,z.pixels);
    extent(s,out.loss,1);if(out.diagnostics)extent(s,*out.diagnostics,5);
    const std::array<const Buffer<float>*,4> inputs{&in.normal.data,&in.depth.data,&in.alpha.data,in.roi?&in.roi->data:nullptr};
    const std::array<Buffer<float>*,5> outputs{&out.normal,&out.depth,&out.alpha,&out.loss,out.diagnostics};
    for(size_t i=0;i<outputs.size();++i)if(outputs[i]){
        for(const auto* input:inputs)if(input)no_alias(*outputs[i],*input);
        for(size_t j=0;j<i;++j)if(outputs[j])no_alias(*outputs[i],*outputs[j]);
    }
    VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(s.context.physical,&props);
    if(z.contribution_words*4>props.limits.maxStorageBufferRange||z.partial_words*4>props.limits.maxStorageBufferRange)
        throw std::length_error("Consistency private buffer exceeds device descriptor range");
    Temporary tmp(s);auto& normal=tmp.add(z.normal_words);auto& depth=tmp.add(z.pixels);auto& alpha=tmp.add(z.pixels);
    auto& contributions=tmp.add(z.contribution_words);auto& active=tmp.add(z.pixels);
    auto& scalar=tmp.add(1);auto& finals=tmp.add(5);auto& partials=tmp.add(z.partial_words);auto& status=tmp.add(1,true);
    const auto& roi=in.roi?in.roi->data:tmp.add(1);
    const Push push{uint32_t(z.pixels),z.groups,uint32_t(in.roi!=nullptr),uint32_t(in.normal.shape.width),
                    uint32_t(in.normal.shape.height),opt.weight,opt.camera.fx,opt.camera.fy,opt.camera.cx,opt.camera.cy};
    auto launch=[&](const char* name,uint32_t groups,std::vector<Binding> bindings){
        s.pipeline.dispatch(name,{{size_t(groups)*256,256}},&push,sizeof(push),bindings);
    };
    {
        DeviceGuard batch(&s.pipeline);
        // Source atomic adds start from caller seeds, in PRIVATE device buffers.
        // Both transfers participate in the existing barrier/allocation ledger.
        copy(s,out.depth,depth);copy(s,out.alpha,alpha);
        launch("normal_consistency_stats",z.groups,{rd(in.normal.data),rd(in.depth.data),rd(in.alpha.data),rd(roi),wr(partials),rw(status)});
        launch("normal_consistency_finalize",1,{rd(partials),wr(finals),rw(status)});
        launch("normal_consistency_gradient",z.groups,{rd(in.normal.data),rd(in.depth.data),rd(in.alpha.data),rd(roi),rd(finals),
               rd(out.normal),wr(normal),wr(contributions),wr(active),wr(partials),rw(status),rw(depth),rw(alpha)});
        launch("normal_consistency_loss",1,{rd(partials),rd(finals),wr(scalar),rw(status)});
        launch("normal_consistency_gather",z.groups,{rd(contributions),rd(active),rd(out.depth),rd(out.alpha),rw(depth),rw(alpha),rw(status)});
    }
    if(std::bit_cast<uint32_t>(s.read(status,1)[0]))
        throw std::runtime_error("Consistency refused arithmetic overflow or nonfinite gradient seed; all caller outputs unchanged");
    {DeviceGuard batch(&s.pipeline);copy(s,normal,out.normal);copy(s,depth,out.depth);copy(s,alpha,out.alpha);
        copy(s,scalar,out.loss);if(out.diagnostics)copy(s,finals,*out.diagnostics);}
}
}
