/* SPDX-License-Identifier: GPL-3.0-or-later */
// CPU reference/projection is TEST ONLY. Production projection is GPU-only.
#include "ssi_anchor.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
namespace a=lfs::training::vulkan::ssi_anchor;
using Real=long double;
constexpr a::Limits limits{128u*1024*1024, a::kWorkspaceBytes};
size_t checks=0;
void require(bool ok,const std::string& why){++checks;if(!ok)throw std::runtime_error(why);}
void near(double got,double want,const std::string& why,double at=2e-6,double rt=8e-6){
    require(std::isfinite(got)&&std::isfinite(want)&&std::abs(got-want)<=at+rt*std::abs(want),why+" got="+std::to_string(got)+" want="+std::to_string(want));
}
template<class F>void refused(F f,const char* why){bool hit=false;try{f();}catch(const std::exception&){hit=true;}require(hit,why);}
struct Fit {Real slope=0,shift=0,corr=0;size_t count=0;bool usable=false;};
// Independent centered extended-precision formulation, sorted median, materialized
// hypothesis/consensus indices. No production fitter functions/helpers are used.
Fit regression(const std::vector<Real>& t,const std::vector<Real>& y,const std::vector<size_t>& ids){
    Fit f;if(ids.size()<256)return f;Real mt=0,my=0;
    for(auto i:ids){mt+=t[i];my+=y[i];}mt/=ids.size();my/=ids.size();Real vt=0,vy=0,cov=0;
    for(auto i:ids){auto dt=t[i]-mt,dy=y[i]-my;vt+=dt*dt;vy+=dy*dy;cov+=dt*dy;}
    vt/=ids.size();vy/=ids.size();cov/=ids.size();f.slope=cov/(vt+Real(1.5e-5f));f.shift=my-f.slope*mt;
    if(vt>1e-20&&vy>1e-20)f.corr=cov/std::sqrt(vt*vy);f.count=ids.size();f.usable=true;return f;
}
Fit robust(const std::vector<Real>& t,const std::vector<Real>& y,uint32_t seed){
    const size_t n=t.size();std::vector<size_t> ids(n);std::iota(ids.begin(),ids.end(),0);
    Fit best=regression(t,y,ids);if(!best.usable)return {};
    std::vector<float> residual;for(size_t i=0;i<n;++i)residual.push_back(std::abs(float(y[i]-best.slope*t[i]-best.shift)));
    std::sort(residual.begin(),residual.end());
    const Real epsilon=std::max(Real(3)*Real(1.4826)*residual[n/2],Real(1e-6)+Real(1e-4)*std::abs(best.shift));
    const size_t stride=std::max(size_t{1},n/16384);
    auto score=[&](Real slope,Real shift){size_t hits=0;for(size_t i=0;i<n;i+=stride)hits+=std::abs(y[i]-slope*t[i]-shift)<=epsilon;return hits;};
    size_t winning=score(best.slope,best.shift);uint32_t state=seed|1;
    auto random=[&](){state=state^(state<<13);state=state^(state>>17);state=state^(state<<5);return state;};
    for(unsigned trial=0;trial<256;++trial){const size_t i=random()%n,j=random()%n;const Real dt=t[j]-t[i];
        if(std::abs(dt)<1e-12)continue;Real slope=(y[j]-y[i])/dt,shift=y[i]-slope*t[i];const size_t hits=score(slope,shift);
        if(hits>winning){winning=hits;best.slope=slope;best.shift=shift;}}
    for(unsigned round=0;round<2;++round){ids.clear();for(size_t i=0;i<n;++i)if(std::abs(y[i]-best.slope*t[i]-best.shift)<=epsilon)ids.push_back(i);
        best=regression(t,y,ids);if(!best.usable)return {};}
    return best;
}
a::Anchor reference_fit(const std::vector<a::Pair>& pairs){
    a::Anchor out;const size_t n=pairs.size();if(n<256)return out;
    std::vector<float> z;std::vector<Real> t,y,q;for(auto p:pairs){t.push_back(p.x);y.push_back(p.y);z.push_back(p.y);}std::sort(z.begin(),z.end());
    const float floor=std::max(1e-8f,.05f*z[n/2]);
    for(auto p:pairs)q.push_back(1.f/(p.y+floor)); // source quantizes inverse target to Float32
    Real mean=std::accumulate(t.begin(),t.end(),Real{0})/n,var=0;for(auto x:t)var+=(x-mean)*(x-mean);var/=n;
    if(var<=Real(4.f*1.5e-5f))return out;
    const uint32_t seed=0x9e3779b9u^uint32_t(n);auto fq=robust(t,q,seed),fz=robust(t,y,seed*2654435761u);
    auto export_fit=[&](Fit f){a::Candidate c;if(f.usable&&f.count>=size_t(.3f*n)&&std::abs(f.corr)>=.35f)c={true,float(f.slope),float(f.shift),float(f.corr),int(f.count)};return c;};
    out.disparity=export_fit(fq);out.depth=export_fit(fz);
    if(out.disparity.valid||out.depth.valid){const bool inverse=out.disparity.valid&&(!out.depth.valid||std::abs(fq.corr)>=std::abs(fz.corr));const auto& c=inverse?out.disparity:out.depth;
        out.valid=true;out.model=inverse?0:1;out.scale=c.scale;out.shift=c.shift;out.floor=floor;out.corr=c.corr;out.samples=c.samples;}
    return out;
}
void compare_fit(const a::Anchor& got,const a::Anchor& want){
    require(got.valid==want.valid,"fit validity");require(got.model==want.model,"selected candidate model");
    near(got.scale,want.scale,"selected slope");near(got.shift,want.shift,"selected shift");near(got.floor,want.floor,"median floor",0,0);near(got.corr,want.corr,"selected correlation");require(got.samples==want.samples,"selected inlier count");
    for(auto [g,w]:{std::pair{got.disparity,want.disparity},std::pair{got.depth,want.depth}}){require(g.valid==w.valid,"candidate validity");
        near(g.scale,w.scale,"candidate slope");near(g.shift,w.shift,"candidate shift");near(g.corr,w.corr,"candidate correlation");require(g.samples==w.samples,"candidate inlier count");}
}
std::vector<a::Pair> samples(size_t n,int kind=0){
    std::vector<a::Pair> p(n);for(size_t i=0;i<n;++i){const float t=.02f+float((i*37)%997)/1000.f;
        float z=kind==1?1.f/(.7f*t+.4f):kind==2?3.f-2.f*t:1.f+2.f*t;
        if(kind==3&&i%19==0)z=10.f+float(i%7);if(kind==4)z=.5f+float((i*173)%991)/500.f;
        p[i]={t,z};}return p;
}
struct Fixture {std::vector<float> points,prior;std::array<float,16> pose{1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1};a::PriorShape sh{16,17};a::Intrinsics k{8,8,8.125f,7.125f};a::Bounds bounds;};
Fixture scene(size_t n){Fixture f;f.prior.resize(f.sh.height*f.sh.width);for(size_t i=0;i<f.prior.size();++i)f.prior[i]=.1f+float(i)*.003f;
    for(size_t i=0;i<n;++i){float z=1.f+float(i%31)*.03f;f.points.insert(f.points.end(),{(float(i%17)-8)*z/10,(float((i/17)%16)-7)*z/10,z});}return f;}
// Independent extended-precision projection, row-major matrix and floor nearest
// pixel. Membership comparisons use exact fixtures; general fixtures avoid edges.
std::vector<a::Pair> projection_reference(const Fixture& f){
    std::vector<a::Pair> out;const size_t n=f.points.size()/3,stride=std::max(size_t{1},n/262144);
    for(size_t i=0;i<n;i+=stride){std::array<Real,3> p{f.points[3*i],f.points[3*i+1],f.points[3*i+2]};bool ok=true;
        for(size_t j=0;j<3;++j)ok=ok&&std::isfinite(p[j])&&p[j]>=f.bounds.lo[j]&&p[j]<=f.bounds.hi[j];if(!ok)continue;
        std::array<Real,3> c{};for(size_t r=0;r<3;++r){c[r]=f.pose[r*4+3];for(size_t k=0;k<3;++k)c[r]+=Real(f.pose[r*4+k])*p[k];}
        if(!std::isfinite(c[2])||!(c[2]>.01f))continue;
        const auto u=std::floor(f.k.fx*c[0]/c[2]+f.k.cx),v=std::floor(f.k.fy*c[1]/c[2]+f.k.cy);
        if(u<0||v<0||u>=f.sh.width||v>=f.sh.height)continue;float t=f.prior[size_t(v)*f.sh.width+size_t(u)];
        if(t>0&&std::isfinite(t))out.push_back({t,float(c[2])});}
    return out;
}
void cpu_checks(){
    for(size_t n:{0u,1u,31u,32u,33u,255u,256u,257u,262143u,262144u,262145u,524287u,524288u}){
        const auto l=a::layout({n},{3,5});const size_t stride=std::max(size_t{1},n/262144);
        require(l.sampled==(n+stride-1)/stride&&l.stride==stride&&l.groups==std::min((l.sampled+255)/256,size_t{1024}),"Source floor stride/ceiling sample count/grid cap");}
    require(a::layout({524287},{1,1}).sampled==524287,"Source oversamples before atomic clipping");
    for(auto shape:{a::CloudShape{1,2},a::CloudShape{1,3,a::DType::UInt8},a::CloudShape{size_t(UINT32_MAX)/12+1}})
        refused([&]{(void)a::layout(shape,{1,1});},"cloud metadata refusal");
    for(auto shape:{a::PriorShape{0,1},a::PriorShape{1,0},a::PriorShape{1,1,3},a::PriorShape{1,1,1,a::DType::UInt16},a::PriorShape{size_t(-1),2}})
        refused([&]{(void)a::layout({0},shape);},"prior metadata refusal");
    auto k=a::scale_intrinsics({100,80,49.5f,39.5f},100,80,{40,50});near(k.fx,50,"fx scale",0,0);near(k.cy,19.75,"cy scale",0,0);
    a::validate_intrinsics({0,-1,0,0});refused([&]{(void)a::scale_intrinsics({1,1,0,0},0,1,{1,1});},"zero camera dimensions");
    for(float bad:{INFINITY,NAN,std::numeric_limits<float>::denorm_min()})refused([&]{a::validate_intrinsics({bad,1,0,0});},"intrinsic numeric domain");
    std::vector<float> xyz;for(int i=0;i<100;++i)xyz.insert(xyz.end(),{float(i),2.f,float(i*2)});auto b=a::cloud_bounds(xyz,limits);
    near(b.lo[0],-45.5,"2 percent lower quantile+margin",0,0);near(b.hi[0],144.5,"2 percent upper quantile+margin",0,0);
    near(b.lo[1],2-.0005f,"degenerate axis minimum margin",0,0);
    xyz.resize(99*3);b=a::cloud_bounds(xyz,limits);require(std::isinf(b.lo[0])&&b.lo[0]<0,"<100 finite axis keeps infinite bounds");
    xyz.insert(xyz.end(),{NAN,2,198});b=a::cloud_bounds(xyz,limits);require(std::isinf(b.lo[0])&&std::isfinite(b.lo[1]),"axis-wise finite filtering");
    refused([&]{(void)a::cloud_bounds(std::vector<float>(4),limits);},"bounds Nx3");
    refused([&]{(void)a::cloud_bounds(xyz,{1,a::kWorkspaceBytes});},"bounds budget");
    b={};b.lo[0]=1;b.hi[0]=0;refused([&]{a::validate_bounds(b);},"reversed bounds");
    for(size_t n:{0u,1u,31u,32u,33u,255u,256u,257u,1024u,16383u,16384u,32767u,32768u,262144u}){
        auto p=samples(n);const auto got=a::fit_samples(p,limits);compare_fit(got,reference_fit(p));
        require(got.valid==(n>=256),"source minimum samples");if(got.depth.valid){require(got.depth.samples==int(n),"clean linear consensus includes all samples");require(got.depth.scale<2&&got.depth.scale>1.99,"source ridge shrinks slope");}}
    for(int kind:{1,2,3,4}){auto p=samples(2048,kind);auto got=a::fit_samples(p,limits);compare_fit(got,reference_fit(p));
        if(kind==2)require(got.depth.scale<0,"negative affine candidate retained");if(kind==3)require(got.depth.samples<int(p.size()),"RANSAC actually excludes contamination");}
    for(unsigned denom:{255u,65535u}){auto p=samples(1024);for(size_t i=0;i<p.size();++i){p[i].x=float(1+(i*73)%(denom-1))/float(denom);p[i].y=1+2*p[i].x;}
        compare_fit(a::fit_samples(p,limits),reference_fit(p));}
    // Source upper median (even count), not midpoint median or arithmetic mean.
    {auto p=samples(256);std::vector<float> z;for(auto v:p)z.push_back(v.y);std::sort(z.begin(),z.end());
        require(a::fit_samples(p,limits).floor==.05f*z[128],"even-count upper median floor");}
    // Cloud stride changes at 200000, using exactly even source indices.
    {std::vector<float> cloud(600000);for(size_t i=0;i<200000;++i)for(size_t k=0;k<3;++k)cloud[3*i+k]=i%2?1000000.f:float(i/2);
        auto q=a::cloud_bounds(cloud,limits);near(q.lo[0],-45999.5,"sampled cloud lower quantile",0,0);near(q.hi[0],145998.5,"sampled cloud upper quantile",0,0);}
    for(float step:{0.f,.001f,.007f,.008f,.02f}){std::vector<a::Pair> p(512);for(size_t i=0;i<p.size();++i)p[i]={.5f+(i%2?step:-step),1.f+float(i%2)};
        compare_fit(a::fit_samples(p,limits),reference_fit(p));}
    auto p=samples(256);auto old=p;for(float bad:{0.f,-1.f,INFINITY,NAN,std::numeric_limits<float>::denorm_min()}){
        p=old;p[0].x=bad;refused([&]{(void)a::fit_samples(p,limits);},"invalid direct sample prior");}
    for(float bad:{0.f,.01f,-1.f,INFINITY,NAN}){p=old;p[0].y=bad;refused([&]{(void)a::fit_samples(p,limits);},"invalid direct sample depth");}
    refused([&]{(void)a::fit_samples(old,{1,a::kWorkspaceBytes});},"fit host budget");
    refused([&]{(void)a::fit_samples(std::vector<a::Pair>(262145,{1,1}),limits);},"fit cap");
    auto base=a::fit_samples(samples(512),limits);std::vector<a::Anchor> anchors(3,base);anchors[0].disparity.corr=.9f;anchors[1].disparity.corr=.9f;anchors[2].disparity.corr=.9f;
    for(auto& x:anchors){x.depth.corr=.8f;x.disparity.scale=1;}anchors[2].disparity.scale=-1;
    auto r=a::resolve(anchors,a::Prior::Auto,limits);require(r.prior==a::Prior::Disparity&&r.dropped_sign==1&&r.anchors[0].valid&&!r.anchors[2].valid,"aggregate sums and majority sign");
    anchors.resize(2);anchors[1].disparity.scale=-1;r=a::resolve(anchors,a::Prior::Auto,limits);require(r.dropped_sign==0&&r.anchors[1].valid,"sign tie keeps both");
    for(auto& x:anchors)x.depth.corr=.9f;r=a::resolve(anchors,a::Prior::Auto,limits);require(r.prior==a::Prior::Disparity,"correlation sum tie favors disparity");
    {auto votes=std::vector<a::Anchor>(3,base);for(auto& x:votes){x.disparity.corr=.4f;x.depth.corr=.99f;}votes[1].depth.valid=false;votes[2].depth.valid=false;
        auto sum=a::resolve(votes,a::Prior::Auto,limits);require(sum.prior==a::Prior::Disparity,"source compares sums, not mean correlation");}
    anchors[0].depth.valid=false;r=a::resolve(anchors,a::Prior::Depth,limits);require(r.dropped_unusable==1&&r.anchors[1].model==1,"explicit mode bypasses auto");
    anchors[0].disparity.scale=0;anchors[1].disparity.scale=1;r=a::resolve(anchors,a::Prior::Disparity,limits);require(r.dropped_sign==0,"zero scale belongs to nonpositive sign, equal vote");
    r=a::resolve(std::vector<a::Anchor>(2),a::Prior::Auto,limits);require(r.prior==a::Prior::Auto&&!r.anchors[0].valid,"no usable auto anchor disables supervision");
    refused([&]{(void)a::resolve(anchors,a::Prior(99),limits);},"unknown mode");
    for(size_t n:{0u,1u,31u,32u,33u,255u,256u,257u})require(projection_reference(scene(n)).size()==n,"independent projection fixture cardinality");
    std::cout<<"PASS SSI anchor independent CPU reference/fit/metadata: "<<checks<<" checks; no GPU initialized\n";
}
#ifndef SSI_ANCHOR_CPU_ONLY
using namespace lfs::training::vulkan;
struct Rig {
    Session& s;a::Foundation& module;
    Buffer<float>& points=s.buffers["anchor_points"];Buffer<float>& prior=s.buffers["anchor_prior"];
    Buffer<float>& pose=s.buffers["anchor_pose"];Buffer<float>& out=s.buffers["anchor_out"];
    void upload(const Fixture& f){if(f.points.empty())s.pipeline.destroyBuffer(points.deviceBuffer);else s.upload(points,f.points);
        s.upload(prior,f.prior);s.upload(pose,f.pose);s.upload(out,std::vector<float>(2*a::kPairCapacity,-37));}
    a::Counts device(const Fixture& f){return module.collect_device({points,{f.points.size()/3}},{prior,f.sh},pose,f.k,f.bounds,limits,out);}
};
void sorted(std::vector<a::Pair>& v){std::sort(v.begin(),v.end(),[](a::Pair l,a::Pair r){return l.x<r.x||(l.x==r.x&&l.y<r.y);});}
void gpu_compare(Rig& r,const Fixture& f){
    r.upload(f);auto expected=projection_reference(f);require(expected.size()<=a::kPairCapacity,"small GPU reference comparison only");
    auto c=r.device(f);require(c.accepted==expected.size()&&c.stored==expected.size()&&c.returned==(c.stored>=256?c.stored:0),"GPU source counts");
    const auto raw=r.s.read(r.out);std::vector<a::Pair> actual;for(size_t i=0;i<c.stored;++i)actual.push_back({raw[2*i],raw[2*i+1]});
    sorted(actual);sorted(expected);for(size_t i=0;i<actual.size();++i){near(actual[i].x,expected[i].x,"GPU sampled prior exact",0,0);near(actual[i].y,expected[i].y,"GPU camera z",2e-6,4e-6);}
    for(size_t i=2*c.stored;i<raw.size();++i)require(std::bit_cast<uint32_t>(raw[i])==0,"authored zero padding");
    const auto host=r.module.collect({r.points,{f.points.size()/3}},{r.prior,f.sh},r.pose,f.k,f.bounds,limits);
    require(host.counts.accepted==c.accepted&&host.pairs.size()==c.returned,"startup bounded readback size");
    if(!host.pairs.empty())compare_fit(a::fit_samples(host.pairs,limits),reference_fit(host.pairs));
    if(!f.points.empty())require(r.s.read(r.points)==f.points,"input cloud unchanged");
}
void gpu_cases(Rig& r){
    for(size_t n:{0u,1u,31u,32u,33u,255u,256u,257u,1024u})gpu_compare(r,scene(n));
    auto f=scene(512);f.pose={0,-1,0,.1f,1,0,0,.2f,0,0,1,.5f,0,0,0,1};gpu_compare(r,f);
    f=scene(512);f.bounds.lo={-.5f,-.5f,.9f};f.bounds.hi={.5f,.5f,1.5f};gpu_compare(r,f);
    f=scene(512);for(size_t i=0;i<f.prior.size();++i){switch(i%7){case 0:f.prior[i]=NAN;break;case 1:f.prior[i]=INFINITY;break;case 2:f.prior[i]=-1;break;case 3:f.prior[i]=0;break;default:break;}}gpu_compare(r,f);
    // Exact source gates and floor sampling at representable locations. No epsilon.
    f=scene(0);f.sh={1,3};f.prior={.25f,.5f,.75f};f.k={1,1,0,0};
    for(float x:{-.5f,-0.f,0.f,.5f,1.f,1.5f,2.f,2.5f,3.f})f.points.insert(f.points.end(),{x,0,1});
    for(float z:{-.1f,0.f,.01f,std::nextafter(.01f,1.f),INFINITY,NAN})f.points.insert(f.points.end(),{0,0,z});
    // Nonfinite point inputs are source-filtered, so comparison skips bitwise input ==.
    r.upload(f);auto expected=projection_reference(f);auto c=r.device(f);require(c.stored==expected.size(),"floor/near/nonfinite source gates");
    auto raw=r.s.read(r.out);std::vector<a::Pair> actual;for(size_t i=0;i<c.stored;++i)actual.push_back({raw[i*2],raw[i*2+1]});sorted(actual);sorted(expected);
    for(size_t i=0;i<actual.size();++i){near(actual[i].x,expected[i].x,"floor sample",0,0);near(actual[i].y,expected[i].y,"near-plane adjacent float",0,0);}
    // Capacity/stride boundaries: identical points allow arbitrary atomic subset.
    for(size_t n:{262145u,524287u,524288u}){f=scene(0);f.sh={1,1};f.prior={.5f};f.k={0,0,0,0};f.points.resize(3*n);
        for(size_t i=0;i<n;++i)f.points[3*i+2]=1;r.upload(f);c=r.device(f);const auto l=a::layout({n},f.sh);
        require(c.accepted==l.sampled&&c.stored==a::kPairCapacity,"uncapped atomic count and source capacity");raw=r.s.read(r.out);
        for(size_t i=0;i<c.stored;++i){require(raw[2*i]==.5f&&raw[2*i+1]==1,"capacity pair identity");}}
    f=scene(512);r.upload(f);const auto bounds=r.module.bounds({r.points,{512}},limits),want=a::cloud_bounds(f.points,limits);
    require(bounds.lo==want.lo&&bounds.hi==want.hi,"source CPU quantile stage after GPU cloud readback");
}
struct Restore {Buffer<float>& b;decltype(Buffer<float>{}.deviceBuffer) saved;explicit Restore(Buffer<float>& v):b(v),saved(v.deviceBuffer){}~Restore(){b.deviceBuffer=saved;}};
void gpu_refusals(Rig& r){
    auto f=scene(256);r.upload(f);const auto before=r.s.read(r.out);
    auto unchanged=[&](){require(r.s.read(r.out)==before,"refusal output preservation");};
    for(unsigned kind=0;kind<7;++kind){refused([&]{auto cloud=a::Cloud{r.points,{256}};auto prior=a::Plane{r.prior,f.sh};auto l=limits;auto k=f.k;auto b=f.bounds;
        if(kind==0)cloud.shape.components=4;if(kind==1)prior.shape.dtype=a::DType::UInt8;if(kind==2)prior.shape.width++;
        if(kind==3)l.workspace_bytes--;if(kind==4)k.cx=INFINITY;if(kind==5)b.lo[0]=NAN;if(kind==6)l.host_bytes=0;
        (void)r.module.collect_device(cloud,prior,r.pose,k,b,l,r.out);},"metadata/budget refusal");unchanged();}
    {Restore save(r.out);r.out.deviceBuffer=r.points.deviceBuffer;refused([&]{(void)r.device(f);},"output alias/extent refusal");}unchanged();
    {Restore save(r.out);r.out.deviceBuffer.size-=4;refused([&]{(void)r.device(f);},"short output");}unchanged();
    {Restore save(r.points);r.points.deviceBuffer.capacity=4;refused([&]{(void)r.device(f);},"invalid input view capacity");}unchanged();
    {DeviceGuard batch(&r.s.pipeline);refused([&]{(void)r.device(f);},"nested batch");}unchanged();
    for(unsigned kind=0;kind<4;++kind){auto bad=f;if(kind==0)bad.pose[0]=NAN;if(kind==1)bad.points[0]=std::numeric_limits<float>::denorm_min();
        if(kind==2){bad.k.fx=std::numeric_limits<float>::max();bad.points[0]=std::numeric_limits<float>::max();}
        if(kind==3)std::fill(bad.prior.begin(),bad.prior.end(),std::numeric_limits<float>::denorm_min());
        r.upload(bad);refused([&]{(void)r.device(bad);},"GPU numeric refusal");unchanged();}
    // Unused matrix row is not read by pinned projection.
    f.pose[12]=NAN;r.upload(f);auto c=r.device(f);require(c.stored==256,"unused fourth row ignored");
    // A properly sized output aliasing a large cloud must refuse before dispatch.
    f=scene(0);f.points.resize(2*a::kPairCapacity+1,1);f.points.resize(f.points.size()/3*3);r.upload(f);
    {Restore save(r.out);r.out.deviceBuffer=r.points.deviceBuffer;r.out.deviceBuffer.size=2*a::kPairCapacity*4;
        refused([&]{(void)r.device(f);},"valid-extent shared buffer refuses");}
}
void gpu_views(Rig& r){
    auto f=scene(256);r.upload(f);VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(r.s.context.physical,&props);
    const size_t prefix=std::max<size_t>(4,props.limits.minStorageBufferOffsetAlignment)/4,count=2*a::kPairCapacity;
    auto& owner=r.s.buffers["anchor_owner"];r.s.upload(owner,std::vector<float>(prefix+count+11,91));
    Buffer<float> view;view.deviceBuffer=owner.deviceBuffer;view.deviceBuffer.offset=prefix*4;view.deviceBuffer.size=view.deviceBuffer.capacity=count*4;
    const auto c=r.module.collect_device({r.points,{256}},{r.prior,f.sh},r.pose,f.k,f.bounds,limits,view);
    require(c.returned==256,"aligned output subview");auto raw=r.s.read(owner);for(size_t i=0;i<prefix;++i)require(raw[i]==91,"prefix guard");
    for(size_t i=prefix+count;i<raw.size();++i)require(raw[i]==91,"suffix guard");
}
#endif
} // namespace
int main(int argc,char** argv){try{
    bool cpu=false;std::string shader_dir;
    for(int i=1;i<argc;++i){std::string_view arg=argv[i];if(arg=="--cpu-only")cpu=true;else if(arg=="--shader-dir"&&i+1<argc)shader_dir=argv[++i];else throw std::invalid_argument("--cpu-only OR --shader-dir <SPIR-V directory>");}
    cpu_checks();if(cpu)return 0;
#ifndef SSI_ANCHOR_CPU_ONLY
    if(shader_dir.empty())throw std::invalid_argument("GPU mode requires explicit --shader-dir");
    Session session(lfs::mac_preview::find_shaders({}),256u*1024*1024);a::Foundation module(session,shader_dir);Rig rig{session,module};
    gpu_cases(rig);gpu_refusals(rig);gpu_views(rig);
    std::cout<<"PASS SSI anchor GPU mode "<<checks<<" checks on "<<session.device_name()<<'\n';return 0;
#else
    throw std::invalid_argument("CPU-only build requires --cpu-only; no GPU runtime linked");
#endif
}catch(const std::exception& e){std::cerr<<"FAIL after "<<checks<<" checks: "<<e.what()<<'\n';return 1;}}
