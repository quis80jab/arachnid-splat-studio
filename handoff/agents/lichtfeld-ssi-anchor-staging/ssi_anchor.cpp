/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "ssi_anchor.hpp"
#include <bit>
#include <stdexcept>
#include <type_traits>

namespace lfs::training::vulkan::ssi_anchor {
namespace {
struct Push {
    uint32_t sample_count,stride,grid_threads,width,height,reserved;
    float fx,fy,cx,cy,lo_x,lo_y,lo_z,hi_x,hi_y,hi_z;
};
static_assert(sizeof(Push)==64 && offsetof(Push,fx)==24 && offsetof(Push,hi_x)==52);
static_assert(std::is_standard_layout_v<Push> && std::endian::native==std::endian::little);
static_assert(sizeof(Pair)==8 && offsetof(Pair,y)==4);
void idle(Session& s) {
    if(s.pipeline.isCommandBatchInProgress())throw std::logic_error("SSI anchor cannot nest synchronous startup in a batch");
}
void extent(Session& s,const Buffer<float>& b,size_t n) {
    VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(s.context.physical,&props);
    const auto& v=b.deviceBuffer;const size_t bytes=n*4;
    if(!n||v.buffer==VK_NULL_HANDLE||v.size!=bytes||v.size>v.capacity||
        !v.hasValidViewBounds()||!v.containsRange(0,bytes)||
        v.offset%std::max<VkDeviceSize>(4,props.limits.minStorageBufferOffsetAlignment)||
        bytes>props.limits.maxStorageBufferRange)
        throw std::invalid_argument("SSI anchor requires exact aligned storage extents");
}
Binding rd(const Buffer<float>& b){return {b.deviceBuffer,Access::ComputeRead};}
Binding wr(const Buffer<float>& b){return {b.deviceBuffer,Access::ComputeWrite};}
void check_policy(Limits l,bool host_pairs) {
    if(l.workspace_bytes<kWorkspaceBytes || (host_pairs && l.host_bytes<16*kPairCapacity+8))
        throw std::length_error("SSI anchor explicit workspace/readback budget exceeded");
}
void copy(Session& s,const Buffer<float>& from,Buffer<float>& to) {
    using lfs::rendering::vulkan::DeclaredAccess;
    const std::array<DeclaredAccess,2> uses{{{&from.deviceBuffer,Access::TransferRead},{&to.deviceBuffer,Access::TransferWrite}}};
    s.pipeline.planTransfer(uses);
    const VkBufferCopy region{from.deviceBuffer.offset,to.deviceBuffer.offset,to.deviceBuffer.size};
    vkCmdCopyBuffer(s.pipeline.activeCommandBuffer(),from.deviceBuffer.buffer,to.deviceBuffer.buffer,1,&region);
}
}
Foundation::Foundation(Session& session,const std::filesystem::path& shaders):s(session) {
    idle(s);s.pipeline.kernel("ssi_anchor_collect",shaders/"ssi_anchor_collect.spv",5);
}
Foundation::~Foundation(){s.pipeline.destroyBuffer(pairs_.deviceBuffer);s.pipeline.destroyBuffer(control_.deviceBuffer);}
Counts Foundation::dispatch(Cloud cloud,Plane prior,const Buffer<float>& pose,Intrinsics k,Bounds bounds,Limits limits){
    idle(s);const auto z=layout(cloud.shape,prior.shape);check_policy(limits,false);
    if(limits.host_bytes<8)throw std::length_error("SSI anchor count/status readback budget exceeded");
    validate_intrinsics(k);validate_bounds(bounds);
    extent(s,prior.data,z.prior_words);extent(s,pose,16);
    if(z.point_words)extent(s,cloud.data,z.point_words);
    else if(cloud.data.deviceBuffer.size)throw std::invalid_argument("SSI anchor empty cloud must have zero logical extent");
    // Private allocation/clear only, no caller-visible modification before status.
    s.clear(pairs_,2*kPairCapacity);s.clear(control_,2);
    if(!z.sampled)return {};
    const Push p{uint32_t(z.sampled),uint32_t(z.stride),uint32_t(z.groups*256),
        uint32_t(prior.shape.width),uint32_t(prior.shape.height),0,k.fx,k.fy,k.cx,k.cy,
        bounds.lo[0],bounds.lo[1],bounds.lo[2],bounds.hi[0],bounds.hi[1],bounds.hi[2]};
    try{
        {
            DeviceGuard batch(&s.pipeline);
            s.pipeline.dispatch("ssi_anchor_collect",{{z.groups*256,256}},&p,sizeof(p),
                {rd(cloud.data),rd(pose),rd(prior.data),wr(pairs_),{control_.deviceBuffer,Access::ComputeReadWrite}});
        }
        const auto ctl=s.read(control_,2);const auto accepted=std::bit_cast<uint32_t>(ctl[0]);
        if(std::bit_cast<uint32_t>(ctl[1]))throw std::runtime_error("SSI anchor numeric domain refusal; caller outputs unchanged");
        if(accepted>z.sampled)throw std::runtime_error("SSI anchor invalid device count");
        const uint32_t stored=std::min(accepted,uint32_t(kPairCapacity));
        return {accepted,stored,stored>=kMinSamples?stored:0};
    }catch(...){s.pipeline.cancelCommandBatch();throw;}
}
Collected Foundation::collect(Cloud cloud,Plane prior,const Buffer<float>& pose,Intrinsics k,Bounds b,Limits limits){
    check_policy(limits,true);
    Collected result;result.counts=dispatch(cloud,prior,pose,k,b,limits);
    if(result.counts.returned){
        const auto raw=s.read(pairs_,2*result.counts.returned);result.pairs.resize(result.counts.returned);
        for(size_t i=0;i<result.pairs.size();++i)result.pairs[i]={raw[2*i],raw[2*i+1]}; // bytes -> pairs, no tensor math
    }
    return result;
}
Anchor Foundation::fit_camera(Cloud cloud,Plane prior,const Buffer<float>& pose,Intrinsics k,Bounds b,Limits limits){
    if(limits.host_bytes<kFitHostBytes)throw std::length_error("SSI anchor startup fit budget exceeded");
    const auto collected=collect(cloud,prior,pose,k,b,limits);
    return fit_samples(collected.pairs,limits);
}
Bounds Foundation::bounds(Cloud cloud,Limits limits){
    idle(s);const auto z=layout(cloud.shape,{1,1});
    const size_t stride=std::max(size_t{1},cloud.shape.points/100000);
    if(z.point_words*4+12*(cloud.shape.points/stride+1)>limits.host_bytes)
        throw std::length_error("SSI anchor cloud readback/quantile budget exceeded");
    if(!z.point_words){if(cloud.data.deviceBuffer.size)throw std::invalid_argument("SSI anchor empty cloud extent");return {};}
    extent(s,cloud.data,z.point_words);const auto raw=s.read(cloud.data,z.point_words);
    return cloud_bounds(raw,limits);
}
Counts Foundation::collect_device(Cloud cloud,Plane prior,const Buffer<float>& pose,Intrinsics k,Bounds b,Limits limits,Buffer<float>& out){
    idle(s);extent(s,out,2*kPairCapacity);
    for(const Buffer<float>* in:{&cloud.data,&prior.data,&pose})
        if(in==&out||in->deviceBuffer.buffer==out.deviceBuffer.buffer)
            throw std::invalid_argument("SSI anchor output/input VkBuffer alias");
    const Counts c=dispatch(cloud,prior,pose,k,b,limits);
    try{DeviceGuard batch(&s.pipeline);copy(s,pairs_,out);}catch(...){s.pipeline.cancelCommandBatch();throw;}
    return c;
}
} // namespace lfs::training::vulkan::ssi_anchor
