/* SPDX-License-Identifier: GPL-3.0-or-later */
// Bounded raw-word transport. No synthetic or actual result data embedded here.
// SHA256 provenance is verified offline; mandatory FNV64 is corruption detection.
#pragma once
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
namespace mac_normal_consistency_cuda_fixture {
inline constexpr const char* pinned_ref="02f40876803a2cfb78c9602be2dc05a4e433280f";
// route 0: authored original four-launch sequence; 1: frozen isolated center;
// route 2: authored metadata skip. No original host wrapper execution claimed.
// authority 0: untouched initialization, 1: kernel, finals 2: CUDA baseline copy.
// dtype 0 Float32, 1 UInt8, 2 Float16 (only Float32 kernels are executed).
// Float32 bits stored as uint32, binary64 partials as low/high uint32 pairs.
struct Case {
    std::string name;
    std::uint32_t height, width, weighted, fx_bits, fy_bits, cx_bits, cy_bits, weight_bits, dtype, route, applications, frozen_from_index, isolate_center, groups, kernel_executed, wrapper_skip, stats_authority, finals_authority, gradient_authority, loss_authority;
    std::vector<std::uint32_t> normal_bits, depth_bits, alpha_bits, roi_bits, seed_normal_bits, seed_depth_bits, seed_alpha_bits, stats_partial_words, finals_bits, loss_partial_words, first_grad_normal_bits, first_grad_depth_bits, first_grad_alpha_bits, grad_normal_bits, grad_depth_bits, grad_alpha_bits, loss_bits;
};
inline std::vector<Case> load(const std::filesystem::path& path,std::uint64_t expected_fnv64) {
    const auto size=std::filesystem::file_size(path);
    if(size<12 || size>32*1024*1024)throw std::runtime_error("consistency fixture file bound");
    std::ifstream stream(path,std::ios::binary);std::vector<unsigned char> data(static_cast<std::size_t>(size));
    if(!stream || !stream.read(reinterpret_cast<char*>(data.data()),data.size()) || stream.peek()!=std::char_traits<char>::eof())
        throw std::runtime_error("consistency fixture read");
    std::uint64_t hash=14695981039346656037ull;for(auto b:data)hash=(hash^b)*1099511628211ull;
    if(hash!=expected_fnv64)throw std::runtime_error("consistency fixture checksum");
    if(std::string(reinterpret_cast<const char*>(data.data()),8)!="LFNCON01")throw std::runtime_error("consistency fixture magic");
    std::size_t at=8;auto u32=[&](){if(data.size()-at<4)throw std::runtime_error("consistency fixture truncation");
        std::uint32_t w=std::uint32_t(data[at])|(std::uint32_t(data[at+1])<<8)|(std::uint32_t(data[at+2])<<16)|(std::uint32_t(data[at+3])<<24);at+=4;return w;};
    const auto count=u32();if(count==0 || count>256)throw std::runtime_error("consistency fixture count");
    std::vector<Case> result;
    for(std::uint32_t ci=0;ci<count;++ci){
        Case c{};auto len=u32();if(!len || len>128 || len>data.size()-at)throw std::runtime_error("consistency fixture name");
        c.name.assign(reinterpret_cast<const char*>(data.data()+at),len);at+=len;
        c.height=u32();
        c.width=u32();
        c.weighted=u32();
        c.fx_bits=u32();
        c.fy_bits=u32();
        c.cx_bits=u32();
        c.cy_bits=u32();
        c.weight_bits=u32();
        c.dtype=u32();
        c.route=u32();
        c.applications=u32();
        c.frozen_from_index=u32();
        c.isolate_center=u32();
        c.groups=u32();
        c.kernel_executed=u32();
        c.wrapper_skip=u32();
        c.stats_authority=u32();
        c.finals_authority=u32();
        c.gradient_authority=u32();
        c.loss_authority=u32();
        const auto n=std::uint64_t(c.height)*c.width;
        if(n>4096 || c.groups!=(n+255)/256 || c.weighted>1 || c.dtype>2 || c.route>2 || c.applications<1 || c.applications>2 ||
           c.kernel_executed>1 || c.wrapper_skip>1 || c.stats_authority>1 || c.finals_authority>2 || c.gradient_authority>1 || c.loss_authority>1)
            throw std::runtime_error("consistency fixture metadata");
        const bool execute=n>0 && c.dtype==0 && c.route<2;
        if(c.kernel_executed!=execute || c.wrapper_skip==execute || c.gradient_authority!=execute || c.loss_authority!=execute ||
           c.stats_authority!=(execute && c.route==0) || c.finals_authority!=(execute?(c.route==1?2:1):0))
            throw std::runtime_error("consistency fixture authority");
        if(c.route==1 && (c.frozen_from_index>=ci || c.isolate_center>=n || c.applications!=1))
            throw std::runtime_error("consistency frozen experiment");
        for(auto* v:{&c.normal_bits, &c.depth_bits, &c.alpha_bits, &c.roi_bits, &c.seed_normal_bits, &c.seed_depth_bits, &c.seed_alpha_bits, &c.stats_partial_words, &c.finals_bits, &c.loss_partial_words, &c.first_grad_normal_bits, &c.first_grad_depth_bits, &c.first_grad_alpha_bits, &c.grad_normal_bits, &c.grad_depth_bits, &c.grad_alpha_bits, &c.loss_bits}){
            auto len=u32();if(len>16384 || len>(data.size()-at)/4)throw std::runtime_error("consistency fixture array bound");
            v->resize(len);for(auto& w:*v)w=u32();
        }
        if(c.normal_bits.size()!=3*n ||
           c.depth_bits.size()!=n ||
           c.alpha_bits.size()!=n ||
           c.roi_bits.size()!=n ||
           c.seed_normal_bits.size()!=3*n ||
           c.seed_depth_bits.size()!=n ||
           c.seed_alpha_bits.size()!=n ||
           c.stats_partial_words.size()!=6*c.groups ||
           c.finals_bits.size()!=6 ||
           c.loss_partial_words.size()!=6*c.groups ||
           c.first_grad_normal_bits.size()!=3*n ||
           c.first_grad_depth_bits.size()!=n ||
           c.first_grad_alpha_bits.size()!=n ||
           c.grad_normal_bits.size()!=3*n ||
           c.grad_depth_bits.size()!=n ||
           c.grad_alpha_bits.size()!=n ||
           c.loss_bits.size()!=1)throw std::runtime_error("consistency fixture extents");
        result.push_back(std::move(c));
    }
    if(at!=data.size())throw std::runtime_error("consistency fixture trailing bytes");
    return result;
}
} // namespace mac_normal_consistency_cuda_fixture
