/* SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string_view>
namespace mac_primitive_normal_cuda_fixture {
using Digest=std::array<uint8_t,32>;
inline Digest digest_hex(std::string_view text) {
 if(text.size()!=64)throw std::runtime_error("Expected 64 lowercase SHA256 digits");
 Digest d{};
 for(size_t i=0;i<64;++i){char c=text[i];if(!((c>='0'&&c<='9')||(c>='a'&&c<='f')))throw std::runtime_error("SHA256 digits");d[i/2]|=uint8_t((c<='9'?c-'0':c-'a'+10)<<(i%2?0:4));}
 bool any=false;for(auto b:d)any|=b!=0;if(!any)throw std::runtime_error("Missing SHA256 identity");return d;
}
// FIPS 180-4 SHA-256. Fixed 64-byte workspace; tested against independent hashlib
// and published empty/abc/multiblock vectors. Hashes identify bytes, not authors.
inline Digest sha256(std::span<const uint8_t> data) {
 constexpr std::array<uint32_t,64> k{
 0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
 0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
 0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
 0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
 0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
 0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
 0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
 0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
 std::array<uint32_t,8> h{0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
 if(data.size()>16u*1024*1024)throw std::runtime_error("SHA input bound");
 const size_t padded=(data.size()+9+63)/64*64;const uint64_t bits=uint64_t(data.size())*8;
 for(size_t base=0;base<padded;base+=64){
  std::array<uint32_t,64> w{};
  for(size_t j=0;j<64;++j){const size_t pos=base+j;uint8_t v=0;
   if(pos<data.size())v=data[pos];else if(pos==data.size())v=0x80;else if(pos>=padded-8)v=uint8_t(bits>>((padded-1-pos)*8));
   w[j/4]|=uint32_t(v)<<((3-j%4)*8);
  }
  for(size_t i=16;i<64;++i){auto a=w[i-15],b=w[i-2];w[i]=w[i-16]+(std::rotr(a,7)^std::rotr(a,18)^(a>>3))+w[i-7]+(std::rotr(b,17)^std::rotr(b,19)^(b>>10));}
  auto [a,b,c,d,e,f,g,z]=h;
  for(size_t i=0;i<64;++i){const auto t1=z+(std::rotr(e,6)^std::rotr(e,11)^std::rotr(e,25))+((e&f)^(~e&g))+k[i]+w[i];const auto t2=(std::rotr(a,2)^std::rotr(a,13)^std::rotr(a,22))+((a&b)^(a&c)^(b&c));z=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;}
  h[0]+=a;h[1]+=b;h[2]+=c;h[3]+=d;h[4]+=e;h[5]+=f;h[6]+=g;h[7]+=z;
 }
 Digest out{};for(size_t i=0;i<32;++i)out[i]=uint8_t(h[i/4]>>((3-i%4)*8));return out;
}
}
