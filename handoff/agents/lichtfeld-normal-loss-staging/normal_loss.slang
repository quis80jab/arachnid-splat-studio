/* SPDX-License-Identifier: GPL-3.0-or-later */
// Pin 02f40876803a2cfb78c9602be2dc05a4e433280f normal_loss.cu, PriorMap only.
#include "normal_loss_soft64.slangh"
#ifndef NORMAL_LOSS_PASS
#error Define NORMAL_LOSS_PASS (0 stats, 1 finalize, 2 gradient, 3 loss, 4 test probe).
#endif
struct Push {uint pixels,groups,has_roi,reserved;float weight;uint pad0,pad1,pad2;};
[[vk::push_constant]] ConstantBuffer<Push> pc;
#if NORMAL_LOSS_PASS == 0
[[vk::binding(0,0)]] StructuredBuffer<uint> rendered;
[[vk::binding(1,0)]] StructuredBuffer<uint> alpha;
[[vk::binding(2,0)]] StructuredBuffer<uint> prior;
[[vk::binding(3,0)]] StructuredBuffer<uint> roi;
[[vk::binding(4,0)]] RWStructuredBuffer<uint64_t> partials;
[[vk::binding(5,0)]] RWByteAddressBuffer invalid;
#elif NORMAL_LOSS_PASS == 1
[[vk::binding(0,0)]] StructuredBuffer<uint64_t> partials;
[[vk::binding(1,0)]] RWStructuredBuffer<float> finals;
[[vk::binding(2,0)]] RWByteAddressBuffer invalid;
#elif NORMAL_LOSS_PASS == 2
[[vk::binding(0,0)]] StructuredBuffer<uint> rendered;
[[vk::binding(1,0)]] StructuredBuffer<uint> alpha;
[[vk::binding(2,0)]] StructuredBuffer<uint> prior;
[[vk::binding(3,0)]] StructuredBuffer<uint> roi;
[[vk::binding(4,0)]] StructuredBuffer<float> finals;
[[vk::binding(5,0)]] RWStructuredBuffer<float> gradient;
[[vk::binding(6,0)]] RWStructuredBuffer<uint64_t> partials;
[[vk::binding(7,0)]] RWByteAddressBuffer invalid;
#elif NORMAL_LOSS_PASS == 3
[[vk::binding(0,0)]] StructuredBuffer<uint64_t> partials;
[[vk::binding(1,0)]] StructuredBuffer<float> finals;
[[vk::binding(2,0)]] RWStructuredBuffer<float> loss;
[[vk::binding(3,0)]] RWByteAddressBuffer invalid;
#elif NORMAL_LOSS_PASS == 4
// Test-only arithmetic probe. No Foundation registers or dispatches this pass.
[[vk::binding(0,0)]] StructuredBuffer<uint64_t> probe_input;
[[vk::binding(1,0)]] RWStructuredBuffer<uint64_t> probe_output;
[shader("compute")][numthreads(256,1,1)]
void normal_loss_probe_main(uint3 id:SV_DispatchThreadID){
    if(id.x>=pc.pixels)return;
    uint64_t op=probe_input[3*id.x],a=probe_input[3*id.x+1],b=probe_input[3*id.x+2],v=0;
    if(op==0)v=sd_add(a,b);else if(op==1)v=sd_sub(a,b);else if(op==2)v=sd_mul(a,b);
    else if(op==3)v=sd_div(a,b);else if(op==4)v=sd_from_f32(uint(a));else if(op==5)v=sd_to_f32(a);
    probe_output[id.x]=v;
}
#else
#error Unsupported NORMAL_LOSS_PASS.
#endif
#if NORMAL_LOSS_PASS < 4
void bad(){uint old;invalid.InterlockedOr(0,1u,old);}
float checked(float x){if(!isfinite(x))bad();return x;}
float from_double(uint64_t value){return checked(asfloat(sd_to_f32(value)));}
uint64_t dbl(float value){return sd_from_f32(asuint(value));}
// Explicit CUDA Release FTZ at Float32 arithmetic boundaries. This is separate
// from binary64 reductions: their small terms must NOT be flushed or rounded to float.
float ftz(float x){uint bits=asuint(x);return (bits&0x7f800000u)==0?asfloat(bits&0x80000000u):x;}
float load_float(uint bits){return ftz(asfloat(bits));}
float product(float a,float b){return ftz(checked(ftz(a)*ftz(b)));}
float plus(float a,float b){return ftz(checked(ftz(a)+ftz(b)));}
float norm3(float3 a){return checked(sqrt(plus(plus(product(a.x,a.x),product(a.y,a.y)),product(a.z,a.z))));}
#if NORMAL_LOSS_PASS == 0 || NORMAL_LOSS_PASS == 2
struct Sample {bool active;float a,cosine,norm;float3 nh,th;};
Sample sample(uint p){
    Sample s=(Sample)0;
    float a=load_float(alpha[p]);
    float3 t=float3(load_float(prior[p]),load_float(prior[pc.pixels+p]),load_float(prior[2*pc.pixels+p]));
    float3 n=float3(load_float(rendered[p]),load_float(rendered[pc.pixels+p]),load_float(rendered[2*pc.pixels+p]));
    // Invalid pixel semantics are SKIP, not clamp and not global refusal.
    if(!isfinite(a)||!all(isfinite(t))||!all(isfinite(n))||a<=1.0e-3f)return s;
    float aw=a;
    if(pc.has_roi!=0){float w=load_float(roi[p]);if(!isfinite(w)||w<=0)return s;aw=product(a,w);}
    float tn=norm3(t);if(tn<.5f)return s;
    float nn=norm3(n);if(nn<.1f)return s;
    // Check finite intermediate overflow more strictly than CUDA's unchecked norm overflow.
    if(!isfinite(tn)||!isfinite(nn)||!isfinite(aw))return s;
    float ti=ftz(checked(1.0f/tn)),ni=ftz(checked(1.0f/nn));
    s.th=float3(product(t.x,ti),product(t.y,ti),product(t.z,ti));
    s.nh=float3(product(n.x,ni),product(n.y,ni),product(n.z,ni));
    s.cosine=plus(plus(product(s.nh.x,s.th.x),product(s.nh.y,s.th.y)),product(s.nh.z,s.th.z));
    // No clamp/abs/camera-facing sign in this primitive; decode/orientation is upstream.
    s.a=aw;s.norm=nn;s.active=true;return s;
}
#endif
groupshared uint64_t sums[256];
uint64_t reduce(uint64_t value,uint tid){
    // Emulate pinned 32-lane XOR butterfly, then 8 warp sums in a 32-lane
    // butterfly. Full workgroup barriers avoid assumptions about Metal SIMD width.
    sums[tid]=value;GroupMemoryBarrierWithGroupSync();
    for(uint step=16;step>0;step>>=1){
        uint64_t next=sd_add(sums[tid],sums[tid^step]);
        GroupMemoryBarrierWithGroupSync();sums[tid]=next;GroupMemoryBarrierWithGroupSync();
    }
    uint64_t warp=tid<8?sums[tid*32]:uint64_t(0);
    GroupMemoryBarrierWithGroupSync();sums[tid]=warp;GroupMemoryBarrierWithGroupSync();
    for(uint step=16;step>0;step>>=1){
        uint64_t next=tid<32?sd_add(sums[tid],sums[tid^step]):uint64_t(0);
        GroupMemoryBarrierWithGroupSync();sums[tid]=next;GroupMemoryBarrierWithGroupSync();
    }
    uint64_t result=sums[0];GroupMemoryBarrierWithGroupSync();return result;
}
#if NORMAL_LOSS_PASS == 0
[shader("compute")][numthreads(256,1,1)]
void normal_loss_stats_main(uint3 id:SV_DispatchThreadID,uint3 tid:SV_GroupThreadID,uint3 gid:SV_GroupID){
    uint64_t a=0,count=0,cosine=0;
    for(uint p=id.x;p<pc.pixels;p+=pc.groups*256){
        Sample s=sample(p);if(!s.active)continue;
        a=sd_add(a,dbl(s.a));count=sd_add(count,dbl(1.0f));cosine=sd_add(cosine,sd_mul(dbl(s.a),dbl(s.cosine)));
    }
    a=reduce(a,tid.x);count=reduce(count,tid.x);cosine=reduce(cosine,tid.x);
    if(tid.x==0){partials[gid.x]=a;partials[pc.groups+gid.x]=count;partials[2*pc.groups+gid.x]=cosine;}
}
#elif NORMAL_LOSS_PASS == 1
[shader("compute")][numthreads(256,1,1)]
void normal_loss_finalize_main(uint3 tid:SV_GroupThreadID){
    uint64_t a=0,count=0,cosine=0;
    for(uint g=tid.x;g<pc.groups;g+=256){a=sd_add(a,partials[g]);count=sd_add(count,partials[pc.groups+g]);cosine=sd_add(cosine,partials[2*pc.groups+g]);}
    a=reduce(a,tid.x);count=reduce(count,tid.x);cosine=reduce(cosine,tid.x);
    if(tid.x==0){
        bool valid=count>=dbl(64.0f)&&a>=dbl(16.0f); // nonnegative finite bit-order compare
        finals[0]=valid?1.0f:0.0f;finals[1]=from_double(a);finals[2]=from_double(count);
        finals[3]=a!=0?from_double(sd_div(cosine,a)):0.0f;
        finals[4]=valid?from_double(sd_div(dbl(pc.weight),a>dbl(1.0f)?a:dbl(1.0f))):0.0f;
    }
}
#elif NORMAL_LOSS_PASS == 2
[shader("compute")][numthreads(256,1,1)]
void normal_loss_gradient_main(uint3 id:SV_DispatchThreadID,uint3 tid:SV_GroupThreadID,uint3 gid:SV_GroupID){
    uint64_t sum=0;float inv=ftz(finals[4]);
    for(uint p=id.x;p<pc.pixels;p+=pc.groups*256){
        Sample s=sample(p);float3 g=float3(0);
        if(s.active&&inv!=0){
            sum=sd_add(sum,sd_mul(dbl(s.a),sd_sub(dbl(1.0f),dbl(s.cosine))));
            float scale=ftz(checked(product(-inv,s.a)/s.norm));
            g=float3(product(scale,plus(s.th.x,-product(s.cosine,s.nh.x))),
                     product(scale,plus(s.th.y,-product(s.cosine,s.nh.y))),
                     product(scale,plus(s.th.z,-product(s.cosine,s.nh.z))));
        }
        gradient[p]=g.x;gradient[pc.pixels+p]=g.y;gradient[2*pc.pixels+p]=g.z;
    }
    sum=reduce(sum,tid.x);if(tid.x==0)partials[gid.x]=sum;
}
#elif NORMAL_LOSS_PASS == 3
[shader("compute")][numthreads(256,1,1)]
void normal_loss_loss_main(uint3 tid:SV_GroupThreadID){
    uint64_t sum=0;for(uint g=tid.x;g<pc.groups;g+=256)sum=sd_add(sum,partials[g]);
    sum=reduce(sum,tid.x);if(tid.x==0)loss[0]=product(finals[4],from_double(sum));
}
#endif
#endif
