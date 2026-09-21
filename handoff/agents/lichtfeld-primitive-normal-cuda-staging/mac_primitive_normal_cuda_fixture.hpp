/* SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include <algorithm>
#include "primitive_normal_sha256.hpp"
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
namespace mac_primitive_normal_cuda_fixture {
struct Case {
 std::string name;
 uint32_t n,mode,applications,native_forward_refusal,native_backward_refusal,groups,forward_authority,backward_authority,accumulation_authority;
 std::vector<uint32_t> scales_bits,quaternion_bits,means_bits,tiles_words,camera_bits,center_bits,grad_normal_bits,matrix_bits,seed_normal_bits,seed_quaternion_bits;
 std::vector<uint32_t> normal_bits,raw_quaternion_bits,clamped_quaternion_bits,first_accumulation_bits,accumulation_bits,forward_written,backward_written,forward_trace_words,backward_trace_words;
};
struct Capture {uint32_t repeat;bool parser_test_only;std::array<uint8_t,32> request_sha,source_sha,policy_sha;std::vector<Case> cases;};
struct Expected { Digest file,request,source,policy;uint32_t repeat;bool parser_test_only=false; };
inline Capture parse(std::span<const uint8_t> data,const Expected& expected){
 constexpr size_t max_bytes=16u*1024*1024;
 if(data.size()<116 || data.size()>max_bytes)throw std::runtime_error("Fixture byte bound");
 for(const auto* d:{&expected.file,&expected.request,&expected.source,&expected.policy})
  if(std::all_of(d->begin(),d->end(),[](auto b){return b==0;}))throw std::runtime_error("Explicit SHA256 identity required");
 if(sha256(data)!=expected.file)throw std::runtime_error("Fixture SHA256 mismatch");
 size_t at=0;
 auto byte=[&](){if(at==data.size())throw std::runtime_error("Fixture truncation");return data[at++];};
 auto u32=[&](){uint32_t word=0;for(unsigned i=0;i<4;++i)word|=uint32_t(byte())<<(i*8);return word;};
 std::string magic;for(unsigned i=0;i<8;++i)magic+=char(byte());
 Capture result{};result.parser_test_only=magic=="LFPNTS01";
 if(magic!=(expected.parser_test_only?"LFPNTS01":"LFPNCU01"))throw std::runtime_error("Actual CUDA fixture magic required");
 if(u32()!=1)throw std::runtime_error("Fixture version");const auto count=u32();result.repeat=u32();
 if(count<1 || count>192 || result.repeat<1 || result.repeat>2 || result.repeat!=expected.repeat)throw std::runtime_error("Fixture case/repeat bound");
 for(auto* digest:{&result.request_sha,&result.source_sha,&result.policy_sha}){
  for(auto& b:*digest)b=byte();
  if(!result.parser_test_only && std::all_of(digest->begin(),digest->end(),[](auto b){return b==0;}))throw std::runtime_error("Missing capture identity");
 }
 if(result.request_sha!=expected.request || result.source_sha!=expected.source || result.policy_sha!=expected.policy)throw std::runtime_error("Fixture provenance mismatch");
 std::set<std::string> names;size_t total=0,launches=0;
 for(uint32_t ci=0;ci<count;++ci){
  Case c{};auto length=u32();if(!length || length>128 || length>data.size()-at)throw std::runtime_error("Fixture name bound");
  for(uint32_t i=0;i<length;++i){char ch=char(byte());if(!((ch>='a'&&ch<='z')||(ch>='A'&&ch<='Z')||(ch>='0'&&ch<='9')||ch=='_'||ch=='-'||ch=='.'))throw std::runtime_error("Fixture name characters");c.name+=ch;}
  if(!names.insert(c.name).second)throw std::runtime_error("Duplicate fixture name");
  for(auto* v:{&c.n,&c.mode,&c.applications,&c.native_forward_refusal,&c.native_backward_refusal,&c.groups,&c.forward_authority,&c.backward_authority,&c.accumulation_authority})*v=u32();
  const uint32_t authority=result.parser_test_only?0u:1u;
  if(c.n<1 || c.n>2048 || c.mode>1 || c.applications<1 || c.applications>2 || c.native_forward_refusal>1 || c.native_backward_refusal>1 || c.groups!=(c.n+255)/256 || c.forward_authority!=authority || c.backward_authority!=authority || c.accumulation_authority!=authority)throw std::runtime_error("Fixture metadata/authority");
  total+=c.n;launches+=1+2*c.applications;if(total>8192 || launches>640)throw std::runtime_error("Fixture aggregate primitive bound");
  std::array<std::vector<uint32_t>*,19> arrays{&c.scales_bits,&c.quaternion_bits,&c.means_bits,&c.tiles_words,&c.camera_bits,&c.center_bits,&c.grad_normal_bits,&c.matrix_bits,&c.seed_normal_bits,&c.seed_quaternion_bits,&c.normal_bits,&c.raw_quaternion_bits,&c.clamped_quaternion_bits,&c.first_accumulation_bits,&c.accumulation_bits,&c.forward_written,&c.backward_written,&c.forward_trace_words,&c.backward_trace_words};
  const std::array<size_t,19> expected{3*c.n,4*c.n,3*c.n,2*c.n,12,3,3*c.n,9*c.n,3*c.n,4*c.n,3*c.n,4*c.n,4*c.n,4*c.n,4*c.n,c.n,c.n,14*c.n,14*c.n};
  for(size_t i=0;i<arrays.size();++i){auto words=u32();if(words!=expected[i] || words>32768 || words>(data.size()-at)/4)throw std::runtime_error("Fixture array extent");arrays[i]->resize(words);for(auto& v:*arrays[i])v=u32();}
  for(size_t i=0;i<c.n;++i){bool visible=(c.tiles_words[2*i]|c.tiles_words[2*i+1])!=0;
   if(c.forward_written[i]>1 || c.backward_written[i]>1 || (!visible&&(c.forward_written[i]||c.backward_written[i])))throw std::runtime_error("Fixture written flag");
   if(c.backward_written[i]!=uint32_t(visible))throw std::runtime_error("Source visible backward flag");
  }
  for(size_t i=0;i<c.n;++i){
   if(!c.forward_written[i])for(size_t j=0;j<3;++j)if(c.normal_bits[3*i+j]!=c.seed_normal_bits[3*i+j])throw std::runtime_error("Unwritten normal seed changed");
   if(!c.backward_written[i])for(size_t j=0;j<4;++j)if(c.first_accumulation_bits[4*i+j]!=c.seed_quaternion_bits[4*i+j] || c.accumulation_bits[4*i+j]!=c.seed_quaternion_bits[4*i+j] || c.raw_quaternion_bits[4*i+j]!=0 || c.clamped_quaternion_bits[4*i+j]!=0)throw std::runtime_error("Invisible quaternion outputs changed");
   for(size_t j=0;j<14;++j)if((!c.forward_written[i]&&c.forward_trace_words[14*i+j]!=0x41f80000) || (!c.backward_written[i]&&c.backward_trace_words[14*i+j]!=0x41f80000))throw std::runtime_error("Unwritten trace changed");
  }
  if(c.applications==1 && c.first_accumulation_bits!=c.accumulation_bits)throw std::runtime_error("Single application snapshots differ");
  result.cases.push_back(std::move(c));
 }
 if(at!=data.size())throw std::runtime_error("Fixture trailing bytes");return result;
}
inline Capture load(const std::filesystem::path& path,const Expected& expected){
 if(!std::filesystem::is_regular_file(path) || std::filesystem::is_symlink(path))throw std::runtime_error("Regular fixture required");
 std::ifstream stream(path,std::ios::binary|std::ios::ate);if(!stream)throw std::runtime_error("Fixture open");
 auto end=stream.tellg();if(end<116 || uint64_t(end)>16u*1024*1024)throw std::runtime_error("Fixture byte bound");
 std::vector<uint8_t> data(static_cast<size_t>(end));stream.seekg(0);stream.read(reinterpret_cast<char*>(data.data()),static_cast<std::streamsize>(data.size()));
 if(!stream || stream.peek()!=std::char_traits<char>::eof())throw std::runtime_error("Fixture changed/truncated");
 return parse(data,expected); // SHA covers the bytes actually consumed; no second path read.
}
inline void validate_pair(const Capture& a,const Capture& b){
 if(a.parser_test_only || b.parser_test_only || a.repeat!=1 || b.repeat!=2 || a.request_sha!=b.request_sha || a.source_sha!=b.source_sha || a.policy_sha!=b.policy_sha || a.cases.size()!=b.cases.size())throw std::runtime_error("Two actual matching capture identities required");
 for(size_t i=0;i<a.cases.size();++i){const auto& x=a.cases[i];const auto& y=b.cases[i];
  if(x.name!=y.name || x.n!=y.n || x.mode!=y.mode || x.applications!=y.applications || x.native_forward_refusal!=y.native_forward_refusal || x.native_backward_refusal!=y.native_backward_refusal || x.scales_bits!=y.scales_bits || x.quaternion_bits!=y.quaternion_bits || x.means_bits!=y.means_bits || x.tiles_words!=y.tiles_words || x.camera_bits!=y.camera_bits || x.center_bits!=y.center_bits || x.grad_normal_bits!=y.grad_normal_bits || x.matrix_bits!=y.matrix_bits || x.seed_normal_bits!=y.seed_normal_bits || x.seed_quaternion_bits!=y.seed_quaternion_bits)throw std::runtime_error("Repeat input mismatch");
 }
}
} // namespace
