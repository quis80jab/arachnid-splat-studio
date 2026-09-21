/* SPDX-License-Identifier: GPL-3.0-or-later */
// Standalone CPU-only independent implementation for isolated captured cases.
// No Vulkan runtime or training fallback. Compile with -ffp-contract=off.
#include "mac_normal_consistency_cuda_fixture.hpp"
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
namespace cf=mac_normal_consistency_cuda_fixture;
using V=std::array<float,3>;
float val(uint32_t v){return std::bit_cast<float>(v);}
uint32_t bits(float v){return std::bit_cast<uint32_t>(v);}
float ftz(float x){auto u=bits(x);return (u&0x7f800000u)?x:val(u&0x80000000u);}
float mul(float a,float b){return ftz(ftz(a)*ftz(b));}
float add(float a,float b){return ftz(ftz(a)+ftz(b));}
float divv(float a,float b){return ftz(ftz(a)/ftz(b));}
float fused(float a,float b,float c){return ftz(std::fma(ftz(a),ftz(b),ftz(c)));}
V cross(V a,V b){return {add(mul(a[1],b[2]),-mul(a[2],b[1])),add(mul(a[2],b[0]),-mul(a[0],b[2])),add(mul(a[0],b[1]),-mul(a[1],b[0]))};}
V scale(V a,float s){for(auto& v:a)v=mul(v,s);return a;}
float dot(V a,V b){return add(add(mul(a[0],b[0]),mul(a[1],b[1])),mul(a[2],b[2]));}
V ray(const cf::Case& c,int x,int y){return {divv(add(add(float(x),.5f),-val(c.cx_bits)),val(c.fx_bits)),divv(add(add(float(y),.5f),-val(c.cy_bits)),val(c.fy_bits)),1};}
V tangent(float ep,V rp,float em,V rm){V out;for(int k=0;k<3;++k)out[k]=fused(ep,rp[k],-mul(em,rm[k]));return out;}
int main(int argc,char** argv){try{
 if(argc!=3)throw std::runtime_error("fixture absolute-path fnv64 required");
 const auto cases=cf::load(argv[1],std::stoull(argv[2]));size_t checked=0;
 for(const auto& c:cases){if(c.route!=1||c.isolate_center==2)continue;
  const size_t i=c.isolate_center,n=c.width*c.height;const int x=i%c.width,y=i/c.width;
  const std::array<size_t,4> nb{i+1,i-1,i+c.width,i-c.width};std::array<float,4> e,a;
  const std::array<V,4> r{ray(c,x+1,y),ray(c,x-1,y),ray(c,x,y+1),ray(c,x,y-1)};
  for(size_t j=0;j<4;++j){a[j]=val(c.alpha_bits[nb[j]]);e[j]=divv(val(c.depth_bits[nb[j]]),a[j]);}
  V tx=tangent(e[0],r[0],e[1],r[1]),ty=tangent(e[2],r[2],e[3],r[3]),raw=cross(tx,ty);
  const float norm=std::sqrt(dot(raw,raw)),sign=dot(raw,ray(c,x,y))>0?-1.f:1.f;
  V nd=scale(raw,divv(sign,norm)),nr{val(c.normal_bits[i]),val(c.normal_bits[n+i]),val(c.normal_bits[2*n+i])};
  V nh=scale(nr,divv(1,std::sqrt(dot(nr,nr))));const float co=dot(nd,nh),gw=mul(val(c.finals_bits[4]),val(c.alpha_bits[i]));
  V gr;for(int k=0;k<3;++k)gr[k]=mul(divv(mul(-gw,sign),norm),add(nh[k],-mul(co,nd[k])));
  V gx=cross(ty,gr),gy=cross(gr,tx);
  for(size_t j=0;j<4;++j){float ge=dot(j<2?gx:gy,r[j]);if(j%2)ge=-ge;
    const float gd=mul(ge,divv(1,a[j])),ga=mul(mul(-ge,e[j]),divv(1,a[j]));
    if(bits(gd)!=c.grad_depth_bits[nb[j]]||bits(ga)!=c.grad_alpha_bits[nb[j]])throw std::runtime_error("isolated CUDA word mismatch: "+c.name);
    checked+=2;}
 }
 if(checked!=24)throw std::runtime_error("missing isolated comparisons");
 std::cout<<"PASS "<<checked<<" isolated captured CUDA words with independent CPU fused model; no GPU\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
