/* SPDX-License-Identifier: GPL-3.0-or-later */
// Exact pinned DepthConsistency semantics; CUDA scheduling/FMA equivalence unqualified.
#include "normal_loss_soft64.slangh"
#ifndef NORMAL_CONSISTENCY_PASS
#error Define NORMAL_CONSISTENCY_PASS (0 stats,1 finalize,2 gradient,3 loss,4 gather,5 test probe).
#endif
struct Push {uint pixels,groups,has_roi,width,height;float weight,fx,fy,cx,cy;};
[[vk::push_constant]] ConstantBuffer<Push> pc;
#if NORMAL_CONSISTENCY_PASS == 0 || NORMAL_CONSISTENCY_PASS == 2
[[vk::binding(0,0)]] StructuredBuffer<uint> rendered;
[[vk::binding(1,0)]] StructuredBuffer<uint> depth;
[[vk::binding(2,0)]] StructuredBuffer<uint> alpha;
[[vk::binding(3,0)]] StructuredBuffer<uint> roi;
#if NORMAL_CONSISTENCY_PASS == 0
[[vk::binding(4,0)]] RWStructuredBuffer<uint64_t> partials;
[[vk::binding(5,0)]] RWByteAddressBuffer invalid;
#else
[[vk::binding(4,0)]] StructuredBuffer<float> finals;
[[vk::binding(5,0)]] StructuredBuffer<uint> normal_seed;
[[vk::binding(6,0)]] RWStructuredBuffer<uint> normal_out;
[[vk::binding(7,0)]] RWStructuredBuffer<float> contributions;
[[vk::binding(8,0)]] RWStructuredBuffer<uint> active;
[[vk::binding(9,0)]] RWStructuredBuffer<uint64_t> partials;
[[vk::binding(10,0)]] RWByteAddressBuffer invalid;
[[vk::binding(11,0)]] RWStructuredBuffer<uint> depth_out;
[[vk::binding(12,0)]] RWStructuredBuffer<uint> alpha_out;
#endif
#elif NORMAL_CONSISTENCY_PASS == 1
[[vk::binding(0,0)]] StructuredBuffer<uint64_t> partials;
[[vk::binding(1,0)]] RWStructuredBuffer<float> finals;
[[vk::binding(2,0)]] RWByteAddressBuffer invalid;
#elif NORMAL_CONSISTENCY_PASS == 3
[[vk::binding(0,0)]] StructuredBuffer<uint64_t> partials;
[[vk::binding(1,0)]] StructuredBuffer<float> finals;
[[vk::binding(2,0)]] RWStructuredBuffer<float> loss;
[[vk::binding(3,0)]] RWByteAddressBuffer invalid;
#elif NORMAL_CONSISTENCY_PASS == 4
[[vk::binding(0,0)]] StructuredBuffer<float> contributions;
[[vk::binding(1,0)]] StructuredBuffer<uint> active;
[[vk::binding(2,0)]] StructuredBuffer<uint> depth_seed;
[[vk::binding(3,0)]] StructuredBuffer<uint> alpha_seed;
[[vk::binding(4,0)]] RWStructuredBuffer<uint> depth_out;
[[vk::binding(5,0)]] RWStructuredBuffer<uint> alpha_out;
[[vk::binding(6,0)]] RWByteAddressBuffer invalid;
#elif NORMAL_CONSISTENCY_PASS == 5
[[vk::binding(0,0)]] StructuredBuffer<uint64_t> probe_input;
[[vk::binding(1,0)]] RWStructuredBuffer<uint64_t> probe_output;
[shader("compute")][numthreads(256,1,1)]
void normal_consistency_probe_main(uint3 id:SV_DispatchThreadID){
    if(id.x>=pc.pixels)return;
    uint64_t op=probe_input[3*id.x],a=probe_input[3*id.x+1],b=probe_input[3*id.x+2],v=0;
    if(op==0)v=sd_add(a,b);else if(op==1)v=sd_sub(a,b);else if(op==2)v=sd_mul(a,b);
    else if(op==3)v=sd_div(a,b);else if(op==4)v=sd_from_f32(uint(a));else if(op==5)v=sd_to_f32(a);
    probe_output[id.x]=v;
}
#else
#error Unsupported NORMAL_CONSISTENCY_PASS.
#endif
#if NORMAL_CONSISTENCY_PASS < 5
void bad(){uint old;invalid.InterlockedOr(0,1u,old);}
// A nonfinite INTERMEDIATE refuses globally. Return zero internally so software64
// never sees unsupported NaN/Inf; private results will never be committed.
float checked(float x){if(!isfinite(x)){bad();return 0;}return x;}
float from_double(uint64_t v){return checked(asfloat(sd_to_f32(v)));}
uint64_t dbl(float v){return sd_from_f32(asuint(v));}
float ftz(float x){uint bits=asuint(x);return (bits&0x7f800000u)==0?asfloat(bits&0x80000000u):x;}
float load_float(uint b){return ftz(asfloat(b));}
float mul(float a,float b){return ftz(checked(ftz(a)*ftz(b)));}
float add(float a,float b){return ftz(checked(ftz(a)+ftz(b)));}
// Experimental CUDA div.approx rounding path: rounded reciprocal then product.
// Same generic operation at every source float-division site. This is NOT an
// implementation/proof of NVIDIA rcp.approx bits; actual CUDA gate still applies.
// Keep the two rounding/FTZ boundaries explicit under -fp-mode precise.
float divv(float a,float b){
    float reciprocal=ftz(checked(1.0f/ftz(b)));
    return mul(a,reciprocal);
}
float root(float x){return ftz(checked(sqrt(ftz(x))));}
float dot3(float3 a,float3 b){return add(add(mul(a.x,b.x),mul(a.y,b.y)),mul(a.z,b.z));}
float3 scaled(float3 a,float s){return float3(mul(a.x,s),mul(a.y,s),mul(a.z,s));}
float3 difference(float3 a,float3 b){return float3(add(a.x,-b.x),add(a.y,-b.y),add(a.z,-b.z));}
float3 cross3(float3 a,float3 b){return float3(add(mul(a.y,b.z),-mul(a.z,b.y)),add(mul(a.z,b.x),-mul(a.x,b.z)),add(mul(a.x,b.y),-mul(a.y,b.x)));}
#include "normal_depth_tangent.slangh"
#if NORMAL_CONSISTENCY_PASS == 0 || NORMAL_CONSISTENCY_PASS == 2
float3 ray(int x,int y){return float3(divv(add(add(float(x),.5f),-pc.cx),pc.fx),divv(add(add(float(y),.5f),-pc.cy),pc.fy),1);}
bool expected_depth(uint i,out float e,out float a){
    a=load_float(alpha[i]);float d=load_float(depth[i]);e=0;
    if(!isfinite(a)||!isfinite(d)||a<.5f)return false;
    e=divv(max(d,0.0f),a);return e>=1.0e-6f;
}
struct Sample {
    bool active;float aw,cosine,nr_norm,nraw_norm,sign;
    float3 nr,nd,tx,ty;float e[4];float a[4];
};
Sample sample(uint p){
    Sample s=(Sample)0;int x=int(p%pc.width),y=int(p/pc.width);
    if(x<=0||y<=0||x>=int(pc.width)-1||y>=int(pc.height)-1)return s;
    float ec,ac;if(!expected_depth(p,ec,ac))return s;
    uint neighbors[4]={p+1,p-1,p+pc.width,p-pc.width};
    float jump=mul(.05f,ec);
    for(uint j=0;j<4;++j){
        if(!expected_depth(neighbors[j],s.e[j],s.a[j]))return s;
        if(abs(add(s.e[j],-ec))>jump)return s;
    }
    s.tx=source_depth_tangent(s.e[0],ray(x+1,y),s.e[1],ray(x-1,y));
    s.ty=source_depth_tangent(s.e[2],ray(x,y+1),s.e[3],ray(x,y-1));
    float3 raw=cross3(s.tx,s.ty);float normsq=dot3(raw,raw);
    if(normsq<1.0e-24f)return s;
    s.sign=dot3(raw,ray(x,y))>0?-1.0f:1.0f; // detached, including exact zero
    s.nraw_norm=root(normsq);s.nd=scaled(raw,divv(s.sign,s.nraw_norm));
    float3 n=float3(load_float(rendered[p]),load_float(rendered[pc.pixels+p]),load_float(rendered[2*pc.pixels+p]));
    if(!all(isfinite(n)))return s;
    s.nr_norm=root(dot3(n,n));if(s.nr_norm<.1f)return s;
    s.nr=scaled(n,divv(1,s.nr_norm));s.cosine=dot3(s.nd,s.nr); // unclamped signed cosine
    s.aw=ac;
    if(pc.has_roi!=0){float w=load_float(roi[p]);s.aw=isfinite(w)&&w>0?mul(ac,w):0;}
    // Unlike PriorMap, underflow-to-zero effective alpha does NOT count.
    if(s.aw==0)return s;
    s.active=true;return s;
}
#endif
#if NORMAL_CONSISTENCY_PASS < 4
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
#endif
#if NORMAL_CONSISTENCY_PASS == 0
[shader("compute")][numthreads(256,1,1)]
void normal_consistency_stats_main(uint3 id:SV_DispatchThreadID,uint3 tid:SV_GroupThreadID,uint3 gid:SV_GroupID){
    uint64_t a=0,count=0,cosine=0;
    for(uint p=id.x;p<pc.pixels;p+=pc.groups*256){
        Sample s=sample(p);if(!s.active)continue;
        a=sd_add(a,dbl(s.aw));count=sd_add(count,dbl(1.0f));cosine=sd_add(cosine,sd_mul(dbl(s.aw),dbl(s.cosine)));
    }
    a=reduce(a,tid.x);count=reduce(count,tid.x);cosine=reduce(cosine,tid.x);
    if(tid.x==0){partials[gid.x]=a;partials[pc.groups+gid.x]=count;partials[2*pc.groups+gid.x]=cosine;}
}
#elif NORMAL_CONSISTENCY_PASS == 1
[shader("compute")][numthreads(256,1,1)]
void normal_consistency_finalize_main(uint3 tid:SV_GroupThreadID){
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
#elif NORMAL_CONSISTENCY_PASS == 2
// Pinned normal_consistency_loss.cu:387-414 calls neighbor atomic adds in the
// SAME source-center gradient loop, before block reduction. Separate-pass CAS
// was an experiment, not a CUDA schedule replica. Co-location restores this
// ordering without claiming NVIDIA/Apple inter-thread scheduling equivalence.
// CAS helpers below are byte-identical to the executed source-ops-v2 candidate.
void source_atomic_depth_add(uint receiver,float term){
    uint expected;InterlockedAdd(depth_out[receiver],0u,expected);
    for(;;){
        uint next=asuint(add(asfloat(expected),term));
        uint observed;InterlockedCompareExchange(depth_out[receiver],expected,next,observed);
        if(observed==expected)break;
        expected=observed;
    }
}
void source_atomic_alpha_add(uint receiver,float term){
    uint expected;InterlockedAdd(alpha_out[receiver],0u,expected);
    for(;;){
        uint next=asuint(add(asfloat(expected),term));
        uint observed;InterlockedCompareExchange(alpha_out[receiver],expected,next,observed);
        if(observed==expected)break;
        expected=observed;
    }
}
[shader("compute")][numthreads(256,1,1)]
void normal_consistency_gradient_main(uint3 id:SV_DispatchThreadID,uint3 tid:SV_GroupThreadID,uint3 gid:SV_GroupID){
    uint64_t sum=0;float inv=ftz(finals[4]);
    for(uint p=id.x;p<pc.pixels;p+=pc.groups*256){
        Sample s=sample(p);bool enabled=s.active&&inv!=0;
        active[p]=enabled?1u:0u;
        for(uint c=0;c<3;++c){uint at=c*pc.pixels+p;uint bits=normal_seed[at];checked(asfloat(bits));normal_out[at]=bits;}
        // No uninitialized slots even on inactive samples. Gather uses flags,
        // preserving raw seed bits for receivers with no contributing centers.
        for(uint j=0;j<8;++j)contributions[j*pc.pixels+p]=0;
        if(enabled){
            sum=sd_add(sum,sd_mul(dbl(s.aw),sd_sub(dbl(1.0f),dbl(s.cosine))));
            float gw=mul(inv,s.aw);
            float3 gn=scaled(difference(s.nd,scaled(s.nr,s.cosine)),divv(-gw,s.nr_norm));
            for(uint c=0;c<3;++c){uint at=c*pc.pixels+p;normal_out[at]=asuint(add(asfloat(normal_seed[at]),gn[c]));}
            float3 gr=scaled(difference(s.nr,scaled(s.nd,s.cosine)),divv(mul(-gw,s.sign),s.nraw_norm));
            float3 gx=cross3(s.ty,gr),gy=cross3(gr,s.tx);
            int x=int(p%pc.width),y=int(p/pc.width);
            float ge[4]={dot3(gx,ray(x+1,y)),-dot3(gx,ray(x-1,y)),dot3(gy,ray(x,y+1)),-dot3(gy,ray(x,y-1))};
            uint receivers[4]={p+1,p-1,p+pc.width,p-pc.width};
            for(uint j=0;j<4;++j){float ia=divv(1,s.a[j]);
                float gd=mul(ge[j],ia);
                contributions[(2*j)*pc.pixels+p]=gd;
                source_atomic_depth_add(receivers[j],gd);
                float ga=mul(mul(-ge[j],s.e[j]),ia);
                contributions[(2*j+1)*pc.pixels+p]=ga;
                source_atomic_alpha_add(receivers[j],ga);
            }
        }
    }
    sum=reduce(sum,tid.x);if(tid.x==0)partials[gid.x]=sum;
}
#elif NORMAL_CONSISTENCY_PASS == 3
[shader("compute")][numthreads(256,1,1)]
void normal_consistency_loss_main(uint3 tid:SV_GroupThreadID){
    uint64_t sum=0;for(uint g=tid.x;g<pc.groups;g+=256)sum=sd_add(sum,partials[g]);
    sum=reduce(sum,tid.x);if(tid.x==0)loss[0]=mul(finals[4],from_double(sum));
}
#elif NORMAL_CONSISTENCY_PASS == 4
// ABI entry retained as a finite-seed validation pass. Depth/alpha accumulation
// now occurs in gradient_main, alongside its source-center arithmetic.
[shader("compute")][numthreads(256,1,1)]
void normal_consistency_gather_main(uint3 id:SV_DispatchThreadID){
    for(uint p=id.x;p<pc.pixels;p+=pc.groups*256){
        checked(asfloat(depth_seed[p]));checked(asfloat(alpha_seed[p]));
    }
}
#endif
#endif
