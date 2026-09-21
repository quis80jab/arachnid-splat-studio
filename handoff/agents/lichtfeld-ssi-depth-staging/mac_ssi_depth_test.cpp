/* SPDX-License-Identifier: GPL-3.0-or-later */
// CPU-only: -DSSI_DEPTH_CPU_ONLY. Never creates a Session in that build.
// Both the independent objective and the binary64 oracle are TEST-ONLY.
#if __has_include("ssi_depth.hpp")
#include "ssi_depth.hpp"
#else
#include "training/vulkan/ssi_depth.hpp"
#endif
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>
namespace soft_test {
using uint=uint32_t;
bool failed=false;
void bad() { failed=true; }
uint asuint(float v) { return std::bit_cast<uint>(v); }
float asfloat(uint v) { return std::bit_cast<float>(v); }
#define SSI_DEPTH_CPU_ARITHMETIC_TEST
#if __has_include("ssi_depth.slang")
#include "ssi_depth.slang"
#else
#include "training/vulkan/shaders/ssi_depth.slang"
#endif
#undef SSI_DEPTH_CPU_ARITHMETIC_TEST
}
namespace {
using namespace lfs::training::vulkan;
using namespace lfs::training::vulkan::ssi_depth;
using Values=std::vector<float>;
size_t checks=0;
void require(bool good,const std::string& why) { ++checks; if(!good) throw std::runtime_error(why); }
void close(double got,double want,const std::string& why,double atol=2e-6,double rtol=2e-5) {
    require(std::isfinite(got) && std::isfinite(want) && std::abs(got-want)<=atol+rtol*std::abs(want),
        why+" got="+std::to_string(got)+" want="+std::to_string(want));
}
template<class F> void refused(F f,const std::string& why) {
    bool rejected=false; try { f(); } catch(const std::exception&) { rejected=true; } require(rejected,why);
}
uint64_t bits(double x) { return std::bit_cast<uint64_t>(x); }
void arithmetic_checks() {
    using namespace soft_test;
    // Deliberately independent native binary64 operations, RNE and no contraction.
    std::mt19937_64 rng(0x02f4087);
    const std::vector<float> boundary{0,-0.f,std::numeric_limits<float>::denorm_min(),
        std::nextafter(std::numeric_limits<float>::min(),0.f),std::numeric_limits<float>::min(),
        .001f,.05f,1,255,65535,std::numeric_limits<float>::max()};
    for(float x:boundary) {
        const uint64_t expected=x==0?0:bits(double(x));
        require(sf_from_float(x)==expected,"binary64 exact float promotion");
        require(asuint(sf_to_float(expected))==asuint(x==0?0.f:x),"binary64 float round trip");
    }
    // Positive normal doubles covering all ranges reached by float products,
    // inverse moments, summation, variance and loss. No double subnormal inputs.
    for(size_t i=0;i<18000;++i) {
        uint64_t a=(uint64_t(600+rng()%800)<<52)|(rng()&SF_FRAC);
        uint64_t b=(uint64_t(600+rng()%800)<<52)|(rng()&SF_FRAC);
        if(i%4==0) b=i%8==0 ? a+(rng()%32) : a-(rng()%32); // both signs of near-equality
        double x=std::bit_cast<double>(a),y=std::bit_cast<double>(b);
        require(sf_add(a,b)==bits(x+y),"binary64 add RNE");
        require(sf_sub_clamp(a,b)==bits(std::max(x-y,0.0)),"binary64 clamped subtraction RNE");
        require(sf_mul(a,b)==bits(x*y),"binary64 multiply RNE");
        require(sf_div(a,b)==bits(x/y),"binary64 divide RNE");
        require(sf_sqrt(a)==bits(std::sqrt(x)),"binary64 sqrt RNE");
        if(x<=std::numeric_limits<float>::max())
            require(asuint(sf_to_float(a))==asuint(float(x)),"binary64 float conversion RNE");
    }
    for(uint32_t b:{1u,0x007fffffu,0x00800000u,0x3f7fffffu,0x3f800000u,0x7f7ffffeu}) {
        double midpoint=(double(asfloat(b))+double(asfloat(b+1)))*.5;
        for(double x:{std::nextafter(midpoint,0.),midpoint,std::nextafter(midpoint,INFINITY)})
            require(asuint(sf_to_float(bits(x)))==asuint(float(x)),"binary64 midpoint ties-even");
    }
    require(!failed,"Software binary64 flagged valid arithmetic");
    sf_div(SF_ONE,0); require(failed,"Software binary64 division by zero refuses"); failed=false;
    sf_from_float(-1); require(failed,"Software binary64 negative conversion refuses"); failed=false;
    sf_from_float(INFINITY); require(failed,"Software binary64 infinity refuses"); failed=false;
}
struct Case {
    Shape sh; Values depth,alpha,target,weights; bool weighted;
    ResolvedAnchor anchor; Parameters params;
};
Case make_case(Shape sh,Model model) {
    const size_t n=sizes(sh).pixels;
    Case c{sh,Values(n),Values(n),Values(n),Values(n),true,
        {true,model,model==Model::Depth?.8f:.3f,.2f,.12f},
        {model==Model::Depth?Mode::SSIDepth:Mode::SSIDisparity,.7f,1.f,.01f}};
    for(size_t i=0;i<n;++i) {
        c.alpha[i]=.25f+.11f*float(i%6); c.depth[i]=c.alpha[i]*(.4f+.17f*float(i%13));
        c.target[i]=.3f+.07f*float((i*7)%17); c.weights[i]=.2f+.13f*float(i%9);
    }
    return c;
}
struct Ref {
    std::array<float,SlotCount> f{};
    Values gd,ga,wa,p,d,delta; std::vector<bool> active;
    float loss=0;
};
bool eligible(const Case& c,size_t i) {
    return c.target[i]>0 && c.alpha[i]>1e-3f && std::isfinite(c.target[i]) &&
        std::isfinite(c.depth[i]) && std::isfinite(c.alpha[i]);
}
float pixel_weight(const Case& c,size_t i) {
    if(!c.weighted) return 1;
    return std::isfinite(c.weights[i]) && c.weights[i]>0 ? c.weights[i]:0;
}
float band(float r,float delta) { return std::abs(r)>delta ? std::copysign(std::abs(r)-delta,r):0; }
float rho(float x) { float x2=x*x; return .5f*x2/(1+x2); }
float psi(float x) { float d=1+x*x; return x/(d*d); }
Ref reference(const Case& c) {
    const size_t n=c.depth.size();
    Ref r; r.gd.resize(n);r.ga.resize(n);r.wa.resize(n);r.p.resize(n);r.d.resize(n);r.delta.resize(n);r.active.resize(n);
    double sa=0,se=0,count=0;
    for(size_t i=0;i<n;++i) if(eligible(c,i)) {
        const float w=pixel_weight(c,i); if(w==0) continue;
        const double aw=double(c.alpha[i])*w;
        sa+=aw; se+=aw*(std::max(c.depth[i],0.f)/c.alpha[i]); count++;
    }
    r.f[Valid]=sa>0; r.f[SumAlpha]=float(sa);r.f[Count]=float(count);
    r.f[MeanExpectedDepth]=sa>0?float(se/sa):0;
    r.f[Floor]=std::max(1e-8f,.05f*r.f[MeanExpectedDepth]);
    const auto a=c.anchor.valid?c.anchor:ResolvedAnchor{false,Model::Disparity,0,0,0};
    double sp=0,spp=0; const float floor=a.floor>0?a.floor:r.f[Floor];
    if(sa>0) for(size_t i=0;i<n;++i) if(eligible(c,i)) {
        float w=pixel_weight(c,i); if(w==0) continue;
        const double aw=double(c.alpha[i])*w;
        const double p=1.f/(std::max(c.depth[i],0.f)/c.alpha[i]+floor);
        sp+=aw*p;spp+=aw*p*p;
    }
    bool valid=sa>0 && a.floor>0 && std::isfinite(a.scale) && std::isfinite(a.shift);
    r.f[Valid]=valid;r.f[AnchorModel]=float(uint32_t(a.model));r.f[Scale]=a.scale;r.f[Shift]=a.shift;
    if(!valid) return r;
    const double denom=double(r.f[SumAlpha]),mean=sp/denom;
    r.f[SigmaP]=float(std::sqrt(std::max(spp/denom-mean*mean,1e-20)));
    r.f[InvNorm]=float(1./denom);r.f[Floor]=a.floor;
    const float inv=1.f/(2*r.f[SigmaP]);
    const float half=.5f*std::max(c.params.quantization_step,0.f)*std::abs(a.scale);
    for(size_t i=0;i<n;++i) if(eligible(c,i) && pixel_weight(c,i)>0) {
        const float fit=a.scale*c.target[i]+a.shift;if(!(fit>0)) continue;
        r.active[i]=true;r.wa[i]=c.alpha[i]*pixel_weight(c,i);
        r.p[i]=1.f/(std::max(c.depth[i],0.f)/c.alpha[i]+floor);
        r.d[i]=a.model==Model::Disparity?std::min(fit,1.f/floor):1.f/(fit+floor);
        r.delta[i]=a.model==Model::Disparity?half:half*r.d[i]*r.d[i];
    }
    // Independent edge scatter: each horizontal/vertical edge evaluated once.
    // Production gathers four neighbors per pixel, so indexing/sign mistakes
    // do not duplicate the same implementation in this reference.
    std::vector<double> gp(n);double point=0,edge=0;
    for(size_t i=0;i<n;++i) if(r.active[i]) {
        float x=band(r.p[i]-r.d[i],r.delta[i])*inv;
        point+=double(r.wa[i])*rho(x);gp[i]+=r.wa[i]*psi(x)*inv;
        for(size_t j:{i%c.sh.width+1<c.sh.width?i+1:n,i/c.sh.width+1<c.sh.height?i+c.sh.width:n})
            if(j<n && r.active[j]) {
                float v=band((r.p[j]-r.p[i])-(r.d[j]-r.d[i]),r.delta[i]+r.delta[j])*inv;
                float w=std::min(r.wa[i],r.wa[j]);edge+=double(w)*rho(v);
                double g=c.params.gradient_term_weight*w*psi(v)*inv;gp[i]-=g;gp[j]+=g;
            }
    }
    r.loss=c.params.loss_weight*r.f[InvNorm]*float(point+c.params.gradient_term_weight*edge);
    for(size_t i=0;i<n;++i) if(r.active[i] && gp[i]!=0) {
        float g=c.params.loss_weight*r.f[InvNorm]*float(gp[i])*(-r.p[i]*r.p[i]);
        r.gd[i]=g/c.alpha[i];r.ga[i]=-g*(std::max(c.depth[i],0.f)/c.alpha[i])/c.alpha[i];
    }
    return r;
}
// Frozen source graph, independently in real-valued double arithmetic. Not a
// finite difference of a newly fitted/re-normalized objective. The native
// adjoints DETACH alpha weights, sigma, floor, invnorm, gates and target mapping.
double frozen_objective(const Case& c,const Ref& r,const std::vector<double>& depth,const std::vector<double>& alpha) {
    if(!r.f[Valid]) return 0;
    const double inv=1./(2*r.f[SigmaP]);
    std::vector<double> p(depth.size());
    for(size_t i=0;i<p.size();++i) if(r.active[i]) p[i]=1./(depth[i]/alpha[i]+r.f[Floor]);
    const auto robust=[](double residual,double delta,double inv) {
        double z=std::max(std::abs(residual)-delta,0.)*inv;return .5*z*z/(1+z*z);
    };
    double loss=0;
    for(size_t i=0;i<p.size();++i) if(r.active[i]) {
        loss+=r.wa[i]*robust(p[i]-r.d[i],r.delta[i],inv);
        for(size_t j:{i%c.sh.width+1<c.sh.width?i+1:p.size(),i/c.sh.width+1<c.sh.height?i+c.sh.width:p.size()})
            if(j<p.size() && r.active[j]) loss+=c.params.gradient_term_weight*std::min(r.wa[i],r.wa[j])*
                robust((p[j]-p[i])-(r.d[j]-r.d[i]),double(r.delta[i])+r.delta[j],inv);
    }
    return c.params.loss_weight*r.f[InvNorm]*loss;
}
void cpu_checks() {
    arithmetic_checks();
    std::cout<<"PASS software binary64 versus native IEEE operations: "<<checks<<" checks\n";
    const size_t semantic_start=checks;
    refused([]{sizes({0,1});},"Empty shape refuses");
    refused([]{sizes({1,0});},"Empty width refuses");
    refused([]{sizes({SIZE_MAX,2});},"Shape overflow refuses");
    require(sizes({1,257}).groups==2 && sizes({1,262145}).groups==1024,"CUDA block cap");
    for(auto model:{Model::Depth,Model::Disparity}) for(Shape shape:{Shape{1,1},Shape{1,7},Shape{7,1},Shape{3,5}}) {
        Case c=make_case(shape,model);Ref r=reference(c);
        if(c.depth.size()>1) {
            std::vector<double> d(c.depth.begin(),c.depth.end()),a(c.alpha.begin(),c.alpha.end());
            for(size_t i=0;i<d.size();++i) for(bool alpha:{false,true}) {
                auto& v=alpha?a:d; double saved=v[i],h=1e-6;
                v[i]=saved+h;double plus=frozen_objective(c,r,d,a);
                v[i]=saved-h;double minus=frozen_objective(c,r,d,a);v[i]=saved;
                close((plus-minus)/(2*h),alpha?r.ga[i]:r.gd[i],"Frozen source gradient finite difference",3e-6,6e-5);
            }
        }
        c.anchor.valid=false;r=reference(c);require(r.loss==0 && r.f[Valid]==0,"Absent anchor disables");
        for(float v:r.gd) require(v==0,"Disabled depth adjoint");
    }
    Case c=make_case({1,12},Model::Disparity);
    c.alpha[0]=.001f;c.alpha[1]=std::nextafter(.001f,0.f);c.alpha[2]=std::nextafter(.001f,1.f);
    c.target[3]=0;c.target[4]=-1;c.target[5]=NAN;c.depth[6]=INFINITY;c.alpha[7]=INFINITY;
    c.weights[8]=-1;c.weights[9]=0;c.weights[10]=NAN;c.weights[11]=INFINITY;
    Ref r=reference(c);require(r.f[Count]==1,"Alpha > threshold; invalid pixel/weight skip");
    c=make_case({2,3},Model::Depth);c.anchor.scale=0;c.anchor.shift=-1;r=reference(c);
    require(r.f[Valid]==1 && r.f[Count]==6 && r.loss==0,"Nonpositive fit excludes loss, NOT statistics");
    c.anchor.floor=0;r=reference(c);require(r.f[Valid]==0 && r.loss==0,"Nonpositive anchor floor disables");
    c.anchor.floor=.1f;c.anchor.scale=NAN;r=reference(c);require(r.f[Valid]==0,"Nonfinite anchor scale disables");
    c=make_case({1,3},Model::Disparity);c.depth[0]=-1;r=reference(c);
    require(r.gd[0]!=0 && r.ga[0]==0,"Pinned negative-depth clamp has nonzero raw-depth adjoint");
    c=make_case({1,1},Model::Disparity);c.alpha[0]=1;c.depth[0]=1;c.weights[0]=1;r=reference(c);
    close(r.f[SigmaP],1e-10,"Flat inverse variance floor",1e-17,0);
    require(std::isfinite(r.loss),"Degenerate finite robust loss");
    c.anchor.scale=0;c.anchor.shift=r.p[0];r=reference(c);
    require(r.loss==0 && r.gd[0]==0,"Equality chooses zero gradient");
    c=make_case({2,3},Model::Depth);c.params.quantization_step=-1;Ref negative=reference(c);
    c.params.quantization_step=0;r=reference(c);require(negative.loss==r.loss && negative.gd==r.gd,"Negative quantization clamps zero");
    c.params.quantization_step=1000;r=reference(c);require(r.loss==0,"Large deadband disables residuals");
    require(band(.5f,.5f)==0 && band(-.5f,.5f)==0,"Deadband equality selects zero");
    c=make_case({2,3},Model::Disparity);c.params.gradient_term_weight=0;
    r=reference(c);const double no_edges=r.loss;
    c.params.gradient_term_weight=1;r=reference(c);require(r.loss>=no_edges,"Positive gradient term adds only nonnegative loss");
    c.params.loss_weight=0;r=reference(c);require(r.loss==0,"Explicit zero loss scale");
    for(float x:r.gd)require(x==0,"Zero-scaled depth gradient");
    c=make_case({2,3},Model::Disparity);c.anchor.scale=-.3f;c.anchor.shift=1;r=reference(c);
    require(r.f[Valid]==1 && std::isfinite(r.loss),"Negative resolved scale supported");
    c=make_case({2,3},Model::Disparity);c.anchor.scale=0;c.anchor.shift=1000;r=reference(c);
    for(float v:r.d) close(v,1.f/c.anchor.floor,"Disparity target clips at inverse floor",0,0);
    c.weighted=false;std::fill(c.weights.begin(),c.weights.end(),NAN);r=reference(c);require(r.f[Count]==6,"Absent weights ignored");
    c.weighted=true;std::fill(c.weights.begin(),c.weights.end(),0);r=reference(c);require(r.f[Valid]==0 && r.loss==0,"Zero ROI disables");
    std::cout<<"PASS independent source objectives/finite differences/metadata: "<<checks-semantic_start<<" checks\n";
    std::cout<<"PASS CPU-only total: "<<checks<<" checks\n";
}

#ifndef SSI_DEPTH_CPU_ONLY
void gpu_checks(const std::filesystem::path& shaders) {
    Session s(shaders,512u*1024*1024);Foundation module(s);
    auto& d=s.buffers["ssi_test_d"];auto& a=s.buffers["ssi_test_a"];auto& t=s.buffers["ssi_test_t"];auto& w=s.buffers["ssi_test_w"];
    auto& gd=s.buffers["ssi_test_gd"];auto& ga=s.buffers["ssi_test_ga"];auto& loss=s.buffers["ssi_test_loss"];auto& f=s.buffers["ssi_test_f"];
    auto load=[&](const Case& c) {
        s.upload(d,c.depth);s.upload(a,c.alpha);s.upload(t,c.target);s.upload(w,c.weights);
        s.upload(gd,Values(c.depth.size(),31));s.upload(ga,Values(c.depth.size(),37));s.upload(loss,Values{41});s.upload(f,Values(10,43));
    };
    auto run=[&](const Case& c,bool absent=false,bool diagnostic=true) {
        Plane pw{w,c.sh};module.evaluate({d,c.sh},{a,c.sh},{t,c.sh},c.weighted?&pw:nullptr,absent?nullptr:&c.anchor,
            c.params,gd,ga,loss,diagnostic?&f:nullptr);
    };
    auto unchanged=[&] {
        for(float v:s.read(gd)) require(v==31,"Refusal changed depth output");
        for(float v:s.read(ga)) require(v==37,"Refusal changed alpha output");
        require(s.read(loss)[0]==41,"Refusal changed loss");
        for(float v:s.read(f)) require(v==43,"Refusal changed diagnostics");
    };
    auto compare=[&](Case c,bool absent=false) {
        load(c);run(c,absent);if(absent)c.anchor.valid=false;const Ref r=reference(c);
        close(s.read(loss)[0],r.loss,"GPU scalar",3e-6,8e-5);
        auto g=s.read(gd),h=s.read(ga),diag=s.read(f);
        for(size_t i=0;i<g.size();++i) {
            close(g[i],r.gd[i],"GPU depth adjoint",5e-6,2e-4);close(h[i],r.ga[i],"GPU alpha adjoint",5e-6,2e-4);
        }
        for(size_t i=0;i<SlotCount;++i) {
            if(std::isnan(r.f[i])) require(std::isnan(diag[i]),"Disabled diagnostic preserves NaN anchor");
            else close(diag[i],r.f[i],"GPU diagnostic",2e-6,8e-5);
        }
        const std::array<const Buffer<float>*,4> buffers{&d,&a,&t,&w};
        const std::array<const Values*,4> values{&c.depth,&c.alpha,&c.target,&c.weights};
        for(size_t b=0;b<4;++b) {
            auto actual=s.read(*buffers[b]);
            for(size_t i=0;i<actual.size();++i)
                require(std::bit_cast<uint32_t>(actual[i])==std::bit_cast<uint32_t>((*values[b])[i]),"Input bit mutation");
        }
    };
    for(auto model:{Model::Disparity,Model::Depth})
        for(Shape sh:{Shape{1,1},Shape{1,31},Shape{32,1},Shape{1,33},Shape{15,17},Shape{16,16},Shape{1,257},Shape{17,19}})
            for(bool weighted:{false,true}) {
                Case c=make_case(sh,model);c.weighted=weighted;compare(c);
                c.params.mode=Mode::SSI;compare(c); // explicit resolved model in Auto mode
            }
    Case c=make_case({2,3},Model::Depth);compare(c,true);
    c.anchor.valid=false;compare(c);c.anchor.valid=true;c.anchor.floor=0;compare(c);
    c.anchor.floor=.1f;c.anchor.scale=NAN;compare(c);
    c=make_case({2,3},Model::Disparity);c.depth[0]=-1;c.target[1]=NAN;c.alpha[2]=.001f;c.weights[3]=-1;c.weights[4]=NAN;compare(c);
    c=make_case({2,3},Model::Depth);std::fill(c.weights.begin(),c.weights.end(),0);compare(c);
    c=make_case({2,3},Model::Disparity);c.anchor.scale=0;c.anchor.shift=-1;compare(c);
    c=make_case({2,3},Model::Depth);c.anchor.scale=-.3f;c.anchor.shift=1;compare(c);
    c=make_case({2,3},Model::Disparity);c.params.gradient_term_weight=0;compare(c);
    c.params.loss_weight=0;compare(c);
    c=make_case({1,1},Model::Disparity);c.depth[0]=1;c.alpha[0]=1;c.weights[0]=1;compare(c);
    c.anchor.scale=0;c.anchor.shift=1.f/(1.f+c.anchor.floor);compare(c);
    c=make_case({2,3},Model::Depth);c.params.quantization_step=-1;compare(c);c.params.quantization_step=1000;compare(c);
    c=make_case({2,3},Model::Depth);load(c);run(c,false,false);for(float x:s.read(f))require(x==43,"Omitted diagnostic output touched");
    load(c);Parameters wrong=c.params;wrong.mode=Mode::SSIDisparity;
    refused([&]{module.evaluate({d,c.sh},{a,c.sh},{t,c.sh},nullptr,&c.anchor,wrong,gd,ga,loss,&f);},"Forced model mismatch");unchanged();
    refused([&]{module.evaluate({d,c.sh,DType::UInt8},{a,c.sh},{t,c.sh},nullptr,&c.anchor,c.params,gd,ga,loss,&f);},"Byte inputs refused");unchanged();
    refused([&]{module.evaluate({d,{0,1}},{a,c.sh},{t,c.sh},nullptr,&c.anchor,c.params,gd,ga,loss,&f);},"Empty refused");unchanged();
    refused([&]{module.evaluate({d,c.sh},{a,c.sh},{t,c.sh},nullptr,&c.anchor,c.params,gd,gd,loss,&f);},"Output alias refused");unchanged();
    refused([&]{module.evaluate({d,c.sh},{a,c.sh},{t,c.sh},nullptr,&c.anchor,c.params,d,ga,loss,&f);},"Input alias refused");unchanged();
    struct RestoreView {
        Buffer<float>& b;_VulkanBuffer saved;
        explicit RestoreView(Buffer<float>& x):b(x),saved(x.deviceBuffer){}
        ~RestoreView(){b.deviceBuffer=saved;}
    };
    {RestoreView v(d);d.deviceBuffer.size-=1;refused([&]{run(c);},"Partial-word input extent");}unchanged();
    {RestoreView v(w);w.deviceBuffer.capacity=4;refused([&]{run(c);},"Undersized capacity");}unchanged();
    {RestoreView v(t);t.deviceBuffer.offset+=4;refused([&]{run(c);},"Misaligned/out-of-bounds view");}unchanged();
    {RestoreView v(ga);ga.deviceBuffer.size-=4;refused([&]{run(c);},"Output extent");}unchanged();
    {RestoreView v(f);f.deviceBuffer.buffer=VK_NULL_HANDLE;refused([&]{run(c);},"Null storage");}unchanged();
    {DeviceGuard batch(&s.pipeline);refused([&]{run(c);},"Nested batch");}unchanged();
    c.params.loss_weight=NAN;refused([&]{run(c);},"Nonfinite weight refused");unchanged();
    c.params.loss_weight=.7f;c.params.mode=Mode(99);refused([&]{run(c);},"Unknown mode refused");unchanged();
    c.params.mode=Mode::SSIDepth;c.params.gradient_term_weight=-1;refused([&]{run(c);},"Negative gradient weight refused");unchanged();
    c.params.gradient_term_weight=1;c.params.quantization_step=INFINITY;refused([&]{run(c);},"Infinite quantization refused");unchanged();
    c.params.quantization_step=0;c.anchor.model=Model(99);refused([&]{run(c);},"Unknown model refused");unchanged();
    c.anchor.model=Model::Depth;c.anchor.floor=INFINITY;refused([&]{run(c);},"Infinite floor refused");unchanged();
    c=make_case({2,3},Model::Depth);c.depth[0]=std::numeric_limits<float>::max();c.alpha[0]=.002f;load(c);
    refused([&]{run(c);},"Finite expected-depth overflow refuses");unchanged();
    c=make_case({33,33},Model::Depth);load(c);
    s.pipeline.setAllocationLimit(s.pipeline.getCurrentAllocSize());
    refused([&]{run(c);},"Persistent workspace growth budget");
    s.pipeline.setAllocationLimit(448u*1024*1024);unchanged();
    // Aligned views surrounded by initialized canaries. Passing a view must
    // neither read halo words as pixels nor write outside the live output.
    c=make_case({1,33},Model::Disparity);load(c);
    VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(s.context.physical,&props);
    const size_t pad=std::max<size_t>(4,props.limits.minStorageBufferOffsetAlignment)/4;
    auto& input_owner=s.buffers["ssi_canary_input"];auto& output_owner=s.buffers["ssi_canary_output"];
    Values input_words(pad+c.depth.size()+pad,733),output_words(input_words.size(),739);
    std::copy(c.depth.begin(),c.depth.end(),input_words.begin()+pad);
    s.upload(input_owner,input_words);s.upload(output_owner,output_words);
    Buffer<float> input_view,output_view;
    input_view.deviceBuffer=input_owner.deviceBuffer;output_view.deviceBuffer=output_owner.deviceBuffer;
    for(auto* v:{&input_view,&output_view}) {
        v->deviceBuffer.offset=pad*4;v->deviceBuffer.capacity=c.depth.size()*4;v->deviceBuffer.size=c.depth.size()*4;
    }
    Plane pw{w,c.sh};
    module.evaluate({input_view,c.sh},{a,c.sh},{t,c.sh},&pw,&c.anchor,c.params,output_view,ga,loss,&f);
    const auto actual=s.read(output_owner);const auto rr=reference(c);
    for(size_t i=0;i<actual.size();++i) {
        if(i<pad || i>=pad+c.depth.size()) require(actual[i]==739,"Output padding canary changed");
        else close(actual[i],rr.gd[i-pad],"Aligned view depth adjoint",5e-6,2e-4);
    }
    require(s.read(input_owner)==input_words,"Input view/backing canary changed");
    // Valid disjoint views of one sufficiently large VkBuffer still refuse.
    auto& alias_owner=s.buffers["ssi_alias_owner"];
    const size_t split=((c.depth.size()+pad-1)/pad)*pad;
    s.upload(alias_owner,Values(split+c.depth.size(),751));
    Buffer<float> first,second;first.deviceBuffer=alias_owner.deviceBuffer;second.deviceBuffer=alias_owner.deviceBuffer;
    first.deviceBuffer.size=first.deviceBuffer.capacity=c.depth.size()*4;
    second.deviceBuffer.offset=split*4;second.deviceBuffer.size=second.deviceBuffer.capacity=c.depth.size()*4;
    refused([&]{module.evaluate({first,c.sh},{a,c.sh},{t,c.sh},&pw,&c.anchor,c.params,second,ga,loss,&f);},"Disjoint same-buffer alias");
    for(float v:s.read(alias_owner))require(v==751,"Disjoint alias refusal changed backing");
    // Reuse after metadata/numerical failure must be clean.
    compare(make_case({1,3},Model::Disparity));
    std::cout<<"PASS CPU plus GPU: "<<checks<<" checks on "<<s.device_name()<<"\n";
}
#endif
}
int main(int argc,char** argv) {
    try {
        cpu_checks();
#ifndef SSI_DEPTH_CPU_ONLY
        if(argc==2 && std::string(argv[1])=="--cpu-only") return 0;
        if(argc!=1) throw std::invalid_argument("Usage: mac_ssi_depth_test [--cpu-only]");
        gpu_checks(lfs::mac_preview::find_shaders({}));
#else
        (void)argc;(void)argv;
#endif
        return 0;
    } catch(const std::exception& e) { std::cerr<<"FAIL: "<<e.what()<<"\n";return 1; }
}
