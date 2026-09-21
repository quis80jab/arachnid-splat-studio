/* SPDX-License-Identifier: GPL-3.0-or-later */
// Bounded raw-word fixture loader; no CUDA results are embedded here.
// Use the capture-generated binding/header or explicit binary + expected FNV.
// Offline provenance tests verify SHA-256; FNV here is only a corruption check.
#pragma once
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
namespace mac_ssi_depth_cuda_fixture {
inline constexpr const char* pinned_ref="02f40876803a2cfb78c9602be2dc05a4e433280f";
// model:0 disparity,1 depth; mode:0 SSI,1 forced disparity,2 forced depth.
// route:0 authored full-wrapper launch sequence,1 frozen-finals experiment,
//       2 unsupported metadata (no kernels).
// native_expectation:0 ordinary,1 metadata refusal,2 finite/config refusal,
//                    3 diagnostic boundary; predictions, NOT native test results.
// authority:0 initialized/unexecuted,1 actual kernel, finals_authority=2 means
//           exact baseline CUDA finals copied through authored host control.
// *_bits = uint32 Float32 bits. *_partial_words = low/high little-endian pairs
// of IEEE binary64, including untouched canaries/third-plane retention.
struct Case {
    std::string name;
    std::uint32_t height, width, weighted, anchor_present, anchor_valid, model, mode, scale_bits, shift_bits, floor_bits, weight_bits, lambda_bits, qstep_bits, dtype, route, native_expectation, frozen_from_index, groups, kernel_executed, wrapper_refusal, stats_authority, finals_authority, gradient_authority, loss_authority, clamped_qstep_bits;
    std::vector<std::uint32_t> depth_bits, alpha_bits, target_bits, pixel_weight_bits, primary_partial_words, primary_finals_bits, inverse_partial_words, aligned_finals_bits, loss_partial_words, grad_depth_bits, grad_alpha_bits, loss_bits;
};
inline std::vector<Case> load(const std::filesystem::path& path,std::uint64_t expected_fnv64) {
    const auto size=std::filesystem::file_size(path);
    if(size<12 || size>32*1024*1024)throw std::runtime_error("SSI fixture file bound");
    std::ifstream stream(path,std::ios::binary);std::vector<unsigned char> data(static_cast<std::size_t>(size));
    if(!stream || !stream.read(reinterpret_cast<char*>(data.data()),data.size()) || stream.peek()!=std::char_traits<char>::eof())
        throw std::runtime_error("SSI fixture read");
    std::uint64_t hash=14695981039346656037ull;for(auto b:data)hash=(hash^b)*1099511628211ull;
    if(hash!=expected_fnv64)throw std::runtime_error("SSI fixture checksum");
    if(std::string(reinterpret_cast<const char*>(data.data()),8)!="LFSSSI01")throw std::runtime_error("SSI fixture magic");
    std::size_t at=8;auto u32=[&](){if(data.size()-at<4)throw std::runtime_error("SSI fixture truncation");
        std::uint32_t word=std::uint32_t(data[at])|(std::uint32_t(data[at+1])<<8)|(std::uint32_t(data[at+2])<<16)|(std::uint32_t(data[at+3])<<24);at+=4;return word;};
    const auto count=u32();if(count==0 || count>256)throw std::runtime_error("SSI fixture count");
    std::vector<Case> result;
    for(std::uint32_t ci=0;ci<count;++ci) {
        Case c{};auto len=u32();if(!len || len>128 || len>data.size()-at)throw std::runtime_error("SSI fixture name");
        c.name.assign(reinterpret_cast<const char*>(data.data()+at),len);at+=len;
        c.height=u32();
        c.width=u32();
        c.weighted=u32();
        c.anchor_present=u32();
        c.anchor_valid=u32();
        c.model=u32();
        c.mode=u32();
        c.scale_bits=u32();
        c.shift_bits=u32();
        c.floor_bits=u32();
        c.weight_bits=u32();
        c.lambda_bits=u32();
        c.qstep_bits=u32();
        c.dtype=u32();
        c.route=u32();
        c.native_expectation=u32();
        c.frozen_from_index=u32();
        c.groups=u32();
        c.kernel_executed=u32();
        c.wrapper_refusal=u32();
        c.stats_authority=u32();
        c.finals_authority=u32();
        c.gradient_authority=u32();
        c.loss_authority=u32();
        c.clamped_qstep_bits=u32();
        const std::uint64_t n=std::uint64_t(c.height)*c.width;
        if(n>4096 || c.groups!=(n+255)/256 || c.weighted>1 || c.anchor_present>1 || c.anchor_valid>1 || c.model>1 || c.mode>2 ||
            c.dtype>2 || c.route>2 || c.native_expectation>3 || c.wrapper_refusal>1 || c.kernel_executed>1 ||
            c.stats_authority>1 || c.finals_authority>2 || c.gradient_authority>1 || c.loss_authority>1)
            throw std::runtime_error("SSI fixture metadata");
        if(c.route==1 && (c.frozen_from_index>=ci || c.finals_authority!=2 || c.stats_authority!=0))
            throw std::runtime_error("SSI frozen origin");
        for(auto* v:{&c.depth_bits, &c.alpha_bits, &c.target_bits, &c.pixel_weight_bits, &c.primary_partial_words, &c.primary_finals_bits, &c.inverse_partial_words, &c.aligned_finals_bits, &c.loss_partial_words, &c.grad_depth_bits, &c.grad_alpha_bits, &c.loss_bits}) {
            auto len=u32();if(len>8192 || len>(data.size()-at)/4)throw std::runtime_error("SSI fixture array bound");
            v->resize(len);for(auto& word:*v)word=u32();
        }
        if(c.depth_bits.size()!=n || c.alpha_bits.size()!=n || c.target_bits.size()!=n || c.pixel_weight_bits.size()!=n ||
           c.grad_depth_bits.size()!=n || c.grad_alpha_bits.size()!=n || c.loss_bits.size()!=1 ||
           c.primary_finals_bits.size()!=10 || c.aligned_finals_bits.size()!=10 ||
           c.primary_partial_words.size()!=6*c.groups || c.inverse_partial_words.size()!=6*c.groups || c.loss_partial_words.size()!=6*c.groups)
            throw std::runtime_error("SSI fixture extents");
        const bool executed=n>0 && c.dtype==0 && c.route<2;
        if(c.kernel_executed!=executed || c.wrapper_refusal==executed || c.gradient_authority!=executed || c.loss_authority!=executed ||
           c.stats_authority!=(executed && c.route==0) || c.finals_authority!=(executed?(c.route==1?2:1):0))
            throw std::runtime_error("SSI fixture authority");
        result.push_back(std::move(c));
    }
    if(at!=data.size())throw std::runtime_error("SSI fixture trailing bytes");
    return result;
}
} // namespace mac_ssi_depth_cuda_fixture
