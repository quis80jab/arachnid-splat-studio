/* SPDX-License-Identifier: GPL-3.0-or-later */
// Authored diagnostic kernel. It uses the unchanged production sampler and
// candidate helper; it does NOT replace an actual CUDA or full API comparison.
#define NORMAL_CONSISTENCY_PASS 0
#if ROUNDING_BASELINE
#include "source-evidence/native/src/training/vulkan/shaders/normal_consistency.slang"
#else
#include "normal_consistency.slang"
#endif
void put(uint i,uint k,float v){partials[64*i+k]=uint64_t(asuint(v));}
void put3(uint i,uint k,float3 v){put(i,k,v.x);put(i,k+1,v.y);put(i,k+2,v.z);}
[shader("compute")][numthreads(256,1,1)]
void normal_consistency_rounding_probe_main(uint3 id:SV_DispatchThreadID){
    uint i=id.x;if(i>=pc.pixels)return;
    for(uint k=0;k<64;++k)partials[64*i+k]=0;
    Sample s=sample(i);
    put(i,0,s.active?1.0f:0.0f);put(i,1,s.aw);put3(i,2,s.tx);put3(i,5,s.ty);
    float3 raw=cross3(s.tx,s.ty);put3(i,8,raw);put(i,11,dot3(raw,raw));
    put(i,12,s.nraw_norm);put(i,13,s.sign);put3(i,14,s.nd);put3(i,17,s.nr);
    put(i,20,s.nr_norm);put(i,21,s.cosine);
    if(!s.active)return;
    // pc.weight is an AUTHORED frozen inv_norm supplied from the immutable CUDA
    // finals, isolating local arithmetic from normalization/reduction/scheduling.
    float gw=mul(pc.weight,s.aw),scale=divv(mul(-gw,s.sign),s.nraw_norm);
    float3 gr=scaled(difference(s.nr,scaled(s.nd,s.cosine)),scale);
    float3 gx=cross3(s.ty,gr),gy=cross3(gr,s.tx);
    put(i,22,gw);put(i,23,scale);put3(i,24,gr);put3(i,27,gx);put3(i,30,gy);
    int x=int(i%pc.width),y=int(i/pc.width);
    float ge[4]={dot3(gx,ray(x+1,y)),-dot3(gx,ray(x-1,y)),dot3(gy,ray(x,y+1)),-dot3(gy,ray(x,y-1))};
    for(uint j=0;j<4;++j){float ia=divv(1,s.a[j]);put(i,33+j,ge[j]);
        put(i,37+j,mul(ge[j],ia));put(i,41+j,mul(mul(-ge[j],s.e[j]),ia));
        put(i,45+j,s.e[j]);put(i,49+j,s.a[j]);}
}
