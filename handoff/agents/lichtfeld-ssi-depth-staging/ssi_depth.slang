/* SPDX-License-Identifier: GPL-3.0-or-later */
// Pinned depth_loss.cu 02f40876803a2cfb78c9602be2dc05a4e433280f.
// Integer software binary64 preserves the source's double statistics without
// requiring shaderFloat64 (Session enables shaderInt64). Nonnegative normal
// binary64 or zero only; unsupported arithmetic fails the transaction.
// CPU_ARITHMETIC_TEST compiles ONLY these integer helpers into the test TU.
#ifndef SSI_DEPTH_CPU_ARITHMETIC_TEST
#ifndef SSI_DEPTH_PASS
#error Define SSI_DEPTH_PASS in [0,5].
#endif
struct Push {
    uint width, height, n, groups;
    uint weighted, anchored, model, reserved;
    float weight, lambda, quantization, scale, shift, floor, pad0, pad1;
};
[[vk::push_constant]] ConstantBuffer<Push> pc;
#if SSI_DEPTH_PASS == 0
[[vk::binding(0,0)]] StructuredBuffer<float> depth;
[[vk::binding(1,0)]] StructuredBuffer<float> alpha;
[[vk::binding(2,0)]] StructuredBuffer<float> target;
[[vk::binding(3,0)]] StructuredBuffer<float> pixel_weight;
[[vk::binding(4,0)]] RWStructuredBuffer<uint64_t> partials;
[[vk::binding(5,0)]] RWByteAddressBuffer status;
#elif SSI_DEPTH_PASS == 1
[[vk::binding(0,0)]] StructuredBuffer<uint64_t> partials;
[[vk::binding(1,0)]] RWStructuredBuffer<float> finals;
[[vk::binding(2,0)]] RWByteAddressBuffer status;
#elif SSI_DEPTH_PASS == 2
[[vk::binding(0,0)]] StructuredBuffer<float> depth;
[[vk::binding(1,0)]] StructuredBuffer<float> alpha;
[[vk::binding(2,0)]] StructuredBuffer<float> target;
[[vk::binding(3,0)]] StructuredBuffer<float> pixel_weight;
[[vk::binding(4,0)]] StructuredBuffer<float> finals;
[[vk::binding(5,0)]] RWStructuredBuffer<uint64_t> partials;
[[vk::binding(6,0)]] RWByteAddressBuffer status;
#elif SSI_DEPTH_PASS == 3
[[vk::binding(0,0)]] StructuredBuffer<uint64_t> partials;
[[vk::binding(1,0)]] RWStructuredBuffer<float> finals;
[[vk::binding(2,0)]] RWByteAddressBuffer status;
#elif SSI_DEPTH_PASS == 4
[[vk::binding(0,0)]] StructuredBuffer<float> depth;
[[vk::binding(1,0)]] StructuredBuffer<float> alpha;
[[vk::binding(2,0)]] StructuredBuffer<float> target;
[[vk::binding(3,0)]] StructuredBuffer<float> pixel_weight;
[[vk::binding(4,0)]] StructuredBuffer<float> finals;
[[vk::binding(5,0)]] RWStructuredBuffer<float> grad_depth;
[[vk::binding(6,0)]] RWStructuredBuffer<float> grad_alpha;
[[vk::binding(7,0)]] RWStructuredBuffer<uint64_t> partials;
[[vk::binding(8,0)]] RWByteAddressBuffer status;
#elif SSI_DEPTH_PASS == 5
[[vk::binding(0,0)]] StructuredBuffer<uint64_t> partials;
[[vk::binding(1,0)]] StructuredBuffer<float> finals;
[[vk::binding(2,0)]] RWStructuredBuffer<float> loss;
[[vk::binding(3,0)]] RWByteAddressBuffer status;
#endif
void bad() { uint ignored; status.InterlockedOr(0,1u,ignored); }
#endif

static const uint64_t SF_FRAC = 0x000fffffffffffffull;
static const uint64_t SF_ONE = 0x3ff0000000000000ull;
uint64_t sf_jam(uint64_t v,uint n) {
    if (n==0) return v;
    if (n>=64) return v!=0 ? 1ull:0ull;
    return (v>>n) | ((v&((1ull<<n)-1ull))!=0 ? 1ull:0ull);
}
uint64_t sf_round(uint64_t s,int e) {
    if (s==0) return 0;
    uint64_t q=s>>3, r=s&7ull;
    if (r>4 || (r==4 && (q&1ull)!=0)) ++q;
    if (q==(1ull<<53)) { q>>=1; ++e; }
    if (e<=0 || e>=2047) { bad(); return 0; }
    return (uint64_t(e)<<52) | (q&SF_FRAC);
}
uint64_t sf_from_float(float x) {
    uint b=asuint(x), m=b&0x7fffffu; int e=int((b>>23)&255u);
    if ((b&0x7fffffffu)==0) return 0;
    if ((b>>31)!=0 || e==255) { bad(); return 0; }
    if (e==0) {
        e=1;
        while ((m&0x800000u)==0) { m<<=1; --e; }
        m &= 0x7fffffu;
    }
    return (uint64_t(e+896)<<52) | (uint64_t(m)<<29);
}
float sf_to_float(uint64_t x) {
    if (x==0) return 0;
    int e=int(x>>52)-896;
    uint64_t m=(x&SF_FRAC)|(1ull<<52);
    uint n=uint(e>0 ? 29 : 30-e);
    if (n>=64) return 0;
    uint64_t q=m>>n, rem=m&((1ull<<n)-1ull), half=1ull<<(n-1);
    if (rem>half || (rem==half && (q&1ull)!=0)) ++q;
    if (e<=0) return asfloat(uint(q));
    if (q==(1ull<<24)) { q>>=1; ++e; }
    if (e>=255) { bad(); return asfloat(0x7f800000u); }
    return asfloat((uint(e)<<23)|(uint(q)&0x7fffffu));
}
uint64_t sf_add(uint64_t a,uint64_t b) {
    if (a==0) return b; if (b==0) return a;
    if (a<b) { uint64_t t=a; a=b; b=t; }
    int e=int(a>>52);
    uint64_t x=((a&SF_FRAC)|(1ull<<52))<<3;
    uint64_t y=sf_jam(((b&SF_FRAC)|(1ull<<52))<<3,uint(e-int(b>>52)));
    uint64_t z=x+y;
    if ((z&(1ull<<56))!=0) { z=sf_jam(z,1); ++e; }
    return sf_round(z,e);
}
uint64_t sf_sub_clamp(uint64_t a,uint64_t b) {
    if (a<=b) return 0; if (b==0) return a;
    int e=int(a>>52);
    uint64_t z=(((a&SF_FRAC)|(1ull<<52))<<3)-
        sf_jam(((b&SF_FRAC)|(1ull<<52))<<3,uint(e-int(b>>52)));
    while ((z&(1ull<<55))==0) { z<<=1; --e; }
    return sf_round(z,e);
}
struct Wide { uint64_t lo,hi; };
Wide sf_product(uint64_t a,uint64_t b) {
    uint64_t a0=a&0xffffffffull,a1=a>>32,b0=b&0xffffffffull,b1=b>>32;
    uint64_t p0=a0*b0,p1=a0*b1,p2=a1*b0,p3=a1*b1;
    Wide w; w.lo=p0; w.hi=p3+(p1>>32)+(p2>>32);
    uint64_t old=w.lo; w.lo+=p1<<32; if(w.lo<old) ++w.hi;
    old=w.lo; w.lo+=p2<<32; if(w.lo<old) ++w.hi;
    return w;
}
uint64_t sf_mul(uint64_t a,uint64_t b) {
    if(a==0 || b==0) return 0;
    Wide w=sf_product((a&SF_FRAC)|(1ull<<52),(b&SF_FRAC)|(1ull<<52));
    bool high=(w.hi&(1ull<<41))!=0;
    uint n=high ? 50u:49u;
    uint64_t q=(w.lo>>n)|(w.hi<<(64-n));
    if((w.lo&((1ull<<n)-1ull))!=0) q|=1ull;
    return sf_round(q,int(a>>52)+int(b>>52)-1023+(high?1:0));
}
uint64_t sf_div(uint64_t a,uint64_t b) {
    if(b==0) { bad(); return 0; } if(a==0) return 0;
    uint64_t ma=(a&SF_FRAC)|(1ull<<52),mb=(b&SF_FRAC)|(1ull<<52);
    int e=int(a>>52)-int(b>>52)+1023;
    if(ma<mb) { ma<<=1; --e; }
    uint64_t rem=ma-mb,q=1;
    for(uint i=0;i<55;++i) {
        rem<<=1; q<<=1;
        if(rem>=mb) { rem-=mb; q|=1ull; }
    }
    if(rem!=0) q|=1ull;
    return sf_round(q,e);
}
uint64_t sf_sqrt(uint64_t a) {
    if(a==0) return 0;
    int e=int(a>>52)-1023; uint odd=uint(e&1),n=58+odd;
    uint64_t m=(a&SF_FRAC)|(1ull<<52);
    Wide w; w.lo=m<<n; w.hi=m>>(64-n);
    uint64_t root=0,rem=0;
    for(int i=55;i>=0;--i) {
        uint shift=uint(i*2);
        uint64_t pair=shift>=64 ? (w.hi>>(shift-64))&3ull : (w.lo>>shift)&3ull;
        rem=(rem<<2)|pair;
        uint64_t trial=(root<<2)|1ull;
        root<<=1;
        if(rem>=trial) { rem-=trial; root|=1ull; }
    }
    if(rem!=0) root|=1ull;
    return sf_round(root,(e-int(odd))/2+1023);
}

#ifndef SSI_DEPTH_CPU_ARITHMETIC_TEST
struct Triple { uint64_t x,y,z; };
Triple zero3() { Triple t; t.x=0; t.y=0; t.z=0; return t; }
Triple plus3(Triple a,Triple b) {
    Triple t; t.x=sf_add(a.x,b.x); t.y=sf_add(a.y,b.y); t.z=sf_add(a.z,b.z); return t;
}
groupshared Triple scratch[256];
Triple reduce3(Triple value,uint tid) {
    scratch[tid]=value; GroupMemoryBarrierWithGroupSync();
    // Exactly CUDA's 32-lane xor order, independent of Vulkan subgroup size.
    for(uint stride=16;stride>0;stride>>=1) {
        Triple t=plus3(scratch[tid],scratch[tid^stride]);
        GroupMemoryBarrierWithGroupSync(); scratch[tid]=t; GroupMemoryBarrierWithGroupSync();
    }
    Triple v=zero3(); if(tid<8) v=scratch[tid*32];
    GroupMemoryBarrierWithGroupSync(); scratch[tid]=v; GroupMemoryBarrierWithGroupSync();
    for(uint stride=16;stride>0;stride>>=1) {
        Triple t=plus3(scratch[tid],scratch[tid^stride]);
        GroupMemoryBarrierWithGroupSync(); scratch[tid]=t; GroupMemoryBarrierWithGroupSync();
    }
    return scratch[0];
}
float checked(float v) { if(!isfinite(v)) bad(); return v; }
#if SSI_DEPTH_PASS == 0 || SSI_DEPTH_PASS == 2 || SSI_DEPTH_PASS == 4
bool active(uint i) {
    return target[i]>0 && alpha[i]>1e-3f && isfinite(target[i]) && isfinite(depth[i]) && isfinite(alpha[i]);
}
float weight_at(uint i) {
    if(pc.weighted==0) return 1;
    float w=pixel_weight[i]; return isfinite(w) && w>0 ? w:0;
}
#endif
#if SSI_DEPTH_PASS == 0 || SSI_DEPTH_PASS == 2 || SSI_DEPTH_PASS == 4
void store3(Triple s,uint tid,uint block) {
    Triple r=reduce3(s,tid);
    if(tid==0) { partials[block]=r.x; partials[pc.groups+block]=r.y; partials[2*pc.groups+block]=r.z; }
}
#else
Triple read_reduce(uint tid) {
    Triple s=zero3();
    for(uint i=tid;i<pc.groups;i+=256) {
        s.x=sf_add(s.x,partials[i]); s.y=sf_add(s.y,partials[pc.groups+i]);
#if SSI_DEPTH_PASS == 1
        s.z=sf_add(s.z,partials[2*pc.groups+i]);
#endif
    }
    return reduce3(s,tid);
}
#endif
#if SSI_DEPTH_PASS == 0
[shader("compute")][numthreads(256,1,1)]
void ssi_depth_primary_main(uint3 id:SV_DispatchThreadID,uint3 tid:SV_GroupThreadID,uint3 gid:SV_GroupID) {
    Triple sums=zero3();
    for(uint i=id.x;i<pc.n;i+=pc.groups*256) {
        if(!active(i)) continue;
        float w=weight_at(i); if(w==0) continue;
        uint64_t aw=sf_mul(sf_from_float(alpha[i]),sf_from_float(w));
        uint64_t e=sf_from_float(max(depth[i],0.f)/alpha[i]);
        sums.x=sf_add(sums.x,aw); sums.y=sf_add(sums.y,sf_mul(aw,e)); sums.z=sf_add(sums.z,SF_ONE);
    }
    store3(sums,tid.x,gid.x);
}
#elif SSI_DEPTH_PASS == 1
[shader("compute")][numthreads(256,1,1)]
void ssi_depth_primary_reduce_main(uint3 tid:SV_GroupThreadID) {
    Triple s=read_reduce(tid.x); if(tid.x!=0) return;
    for(uint i=0;i<10;++i) finals[i]=0;
    float e=s.x!=0 ? sf_to_float(sf_div(s.y,s.x)):0;
    finals[0]=s.x!=0 ? 1:0;
    finals[4]=max(1e-8f,.05f*e);
    finals[6]=sf_to_float(s.x); finals[7]=sf_to_float(s.z); finals[8]=e;
}
#elif SSI_DEPTH_PASS == 2
[shader("compute")][numthreads(256,1,1)]
void ssi_depth_inverse_main(uint3 id:SV_DispatchThreadID,uint3 tid:SV_GroupThreadID,uint3 gid:SV_GroupID) {
    Triple sums=zero3();
    float floor_f=pc.floor>0 ? pc.floor:finals[4];
    if(finals[0]>.5f) for(uint i=id.x;i<pc.n;i+=pc.groups*256) {
        if(!active(i)) continue;
        float w=weight_at(i); if(w==0) continue;
        float e=checked(max(depth[i],0.f)/alpha[i]);
        uint64_t p=sf_from_float(1.f/checked(e+floor_f));
        uint64_t aw=sf_mul(sf_from_float(alpha[i]),sf_from_float(w));
        uint64_t awp=sf_mul(aw,p);
        sums.x=sf_add(sums.x,awp); sums.y=sf_add(sums.y,sf_mul(awp,p));
    }
    store3(sums,tid.x,gid.x);
}
#elif SSI_DEPTH_PASS == 3
[shader("compute")][numthreads(256,1,1)]
void ssi_depth_alignment_main(uint3 tid:SV_GroupThreadID) {
    Triple s=read_reduce(tid.x); if(tid.x!=0) return;
    bool valid=finals[0]>.5f && pc.floor>0 && isfinite(pc.scale) && isfinite(pc.shift);
    float sigma=0,invnorm=0;
    if(valid) {
        uint64_t sum_alpha=sf_from_float(finals[6]); // source deliberately rounds to Float32 here!
        uint64_t mean=sf_div(s.x,sum_alpha);
        uint64_t variance=sf_sub_clamp(sf_div(s.y,sum_alpha),sf_mul(mean,mean));
        sigma=sf_to_float(sf_sqrt(max(variance,0x3bc79ca10c924223ull)));
        invnorm=sf_to_float(sf_div(SF_ONE,sum_alpha)); finals[4]=pc.floor;
    }
    finals[0]=valid?1:0; finals[1]=float(pc.model); finals[2]=pc.scale; finals[3]=pc.shift;
    finals[9]=sigma; finals[5]=invnorm;
}
#elif SSI_DEPTH_PASS == 4
struct Sample { bool ok; float alpha,wa,e,p,d,delta; };
Sample sample_at(uint i,float floor_f,float pmax,float half_step) {
    Sample s; s.ok=false; s.alpha=0; s.wa=0; s.e=0; s.p=0; s.d=0; s.delta=0;
    if(!active(i)) return s;
    float w=weight_at(i); if(w==0) return s;
    s.alpha=alpha[i]; s.wa=checked(s.alpha*w);
    s.e=checked(max(depth[i],0.f)/s.alpha); s.p=checked(1.f/checked(s.e+floor_f));
    float fit=checked(pc.scale*target[i]+pc.shift);
    if(!(fit>0)) return s;
    if(pc.model==0) { s.d=min(fit,pmax); s.delta=half_step; }
    else { s.d=checked(1.f/checked(fit+floor_f)); s.delta=checked(half_step*s.d*s.d); }
    s.ok=true; return s;
}
float deadband(float r,float delta) {
    float excess=abs(r)-delta;
    return excess>0 ? (r>0?1.f:(r<0?-1.f:0.f))*excess:0;
}
float rho(float x) { float x2=checked(x*x); return checked(.5f*x2/(1.f+x2)); }
float psi(float x) { float x2=checked(x*x),den=1.f+x2; return checked(x/(den*den)); } // CUDA permits +Inf denominator -> zero adjoint.
[shader("compute")][numthreads(256,1,1)]
void ssi_depth_gradient_main(uint3 id:SV_DispatchThreadID,uint3 tid:SV_GroupThreadID,uint3 gid:SV_GroupID) {
    Triple sums=zero3(); bool valid=finals[0]>.5f;
    float invscaled=valid && finals[9]>0 ? checked(1.f/(2.f*finals[9])):0;
    float pmax=valid ? checked(1.f/finals[4]):0;
    float half_step=valid ? checked(.5f*pc.quantization*abs(pc.scale)):0;
    for(uint i=id.x;i<pc.n;i+=pc.groups*256) {
        float gd=0,ga=0;
        if(valid) {
            Sample c=sample_at(i,finals[4],pmax,half_step); float gp=0;
            if(c.ok) {
                float xr=checked(deadband(c.p-c.d,c.delta)*invscaled);
                if(xr!=0) {
                    sums.x=sf_add(sums.x,sf_mul(sf_from_float(c.wa),sf_from_float(rho(xr))));
                    gp+=c.wa*psi(xr)*invscaled;
                }
                uint x=i%pc.width,y=i/pc.width;
                // Source order: right, down, left, up. Count loss edges once.
                for(uint edge=0;edge<4;++edge) {
                    bool exists=edge==0 ? x+1<pc.width : edge==1 ? y+1<pc.height : edge==2 ? x>0 : y>0;
                    if(!exists) continue;
                    uint j=edge==0 ? i+1 : edge==1 ? i+pc.width : edge==2 ? i-1 : i-pc.width;
                    Sample n=sample_at(j,finals[4],pmax,half_step); if(!n.ok) continue;
                    float h=edge<2 ? (n.p-c.p)-(n.d-c.d) : (c.p-n.p)-(c.d-n.d);
                    float xh=checked(deadband(h,c.delta+n.delta)*invscaled);
                    if(xh!=0) {
                        float w2=min(c.wa,n.wa);
                        if(edge<2) sums.y=sf_add(sums.y,sf_mul(sf_from_float(w2),sf_from_float(rho(xh))));
                        float g=pc.lambda*w2*psi(xh)*invscaled;
                        if(edge<2) gp-=g; else gp+=g;
                    }
                }
            }
            if(c.ok && gp!=0) {
                float dp_de=checked(-c.p*c.p);
                float g=checked(pc.weight*finals[5]*checked(gp)*dp_de);
                gd=checked(g/c.alpha); ga=checked(-g*c.e/c.alpha);
            }
        }
        grad_depth[i]=gd; grad_alpha[i]=ga;
    }
    store3(sums,tid.x,gid.x);
}
#elif SSI_DEPTH_PASS == 5
[shader("compute")][numthreads(256,1,1)]
void ssi_depth_loss_reduce_main(uint3 tid:SV_GroupThreadID) {
    Triple s=read_reduce(tid.x); if(tid.x!=0) return;
    loss[0]=finals[0]>.5f ? checked(pc.weight*finals[5]*sf_to_float(sf_add(s.x,sf_mul(sf_from_float(pc.lambda),s.y)))):0;
}
#endif
#endif
