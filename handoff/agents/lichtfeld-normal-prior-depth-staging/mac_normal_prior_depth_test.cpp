/* SPDX-License-Identifier: GPL-3.0-or-later */
// Independent geometric objective and scatter derivative: TEST ONLY, no training fallback.
#include "normal_prior_depth.hpp"
#include <array>
#include <bit>
#include <iostream>
#include <string_view>
#include <vector>

namespace {
using namespace lfs::training::vulkan;
namespace nc=lfs::training::vulkan::normal_prior_depth;
using Values=std::vector<float>;
using Real=long double;
using Vec=std::array<Real,3>;
size_t checks=0;
void require(bool ok,const std::string& why){++checks;if(!ok)throw std::runtime_error(why);}
void near(double got,double want,const std::string& why,double atol=2e-7,double rtol=3e-5){
    require(std::isfinite(got)&&std::isfinite(want)&&std::abs(got-want)<=atol+rtol*std::abs(want),why+" got="+std::to_string(got)+" want="+std::to_string(want));
}
template<class F>void refused(F&& f,const char* why){bool failed=false;try{f();}catch(const std::exception&){failed=true;}require(failed,why);}
Vec add(Vec a,Vec b){for(size_t c=0;c<3;++c)a[c]+=b[c];return a;}
Vec scale(Vec a,Real s){for(auto& v:a)v*=s;return a;}
Real dot(Vec a,Vec b){Real s=0;for(size_t c=0;c<3;++c)s+=a[c]*b[c];return s;}
Vec cross(Vec a,Vec b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
Real length(Vec v){return std::hypot(v[0],v[1],v[2]);}
Vec unit(Vec v){return scale(v,1/length(v));}
struct Fixture {nc::Shape shape;Values t,d,a,w;bool roi=false;float weight=.05f;nc::Intrinsics camera{20,18,4.8f,5.2f};};
Fixture fixture(size_t h=11,size_t w=12,bool roi=false,bool flat=false){
    const size_t p=h*w;Fixture f{{h,w},Values(3*p),Values(p),Values(p),Values(p),roi};
    for(size_t i=0;i<p;++i){
        f.a[i]=flat?.5f:.6f+float(i%4)*.05f;
        const float e=flat?2.f:2.f+.003f*float(i%w)+.002f*float(i/w);
        f.d[i]=e*f.a[i];f.w[i]=flat?.5f:.6f+float(i%3)*.2f;
        f.t[i]=flat?1.f:.2f+float(i%7)*.012f;f.t[p+i]=flat?0.f:-.3f+float(i%5)*.011f;f.t[2*p+i]=flat?0.f:-.9f;
    }
    return f;
}
struct State {std::vector<Real> d,a;explicit State(const Fixture& f):d(f.d.begin(),f.d.end()),a(f.a.begin(),f.a.end()) {}};
std::array<size_t,4> neighbors(const Fixture& f,size_t i){return {i+1,i-1,i+f.shape.width,i-f.shape.width};}
Vec ray(const Fixture& f,size_t i){return {(Real(i%f.shape.width)+.5L-f.camera.cx)/f.camera.fx,(Real(i/f.shape.width)+.5L-f.camera.cy)/f.camera.fy,1};}
Vec prior(const Fixture& f,size_t i){return {f.t[i],f.t[f.a.size()+i],f.t[2*f.a.size()+i]};}
struct Geometry {Vec tx,ty,raw;};
Geometry geometry(const Fixture& f,const State& v,size_t i){
    const auto nb=neighbors(f,i);std::array<Vec,4> position;
    for(size_t j=0;j<4;++j)position[j]=scale(ray(f,nb[j]),v.d[nb[j]]/v.a[nb[j]]);
    auto tx=add(position[0],scale(position[1],-1)),ty=add(position[2],scale(position[3],-1));return {tx,ty,cross(tx,ty)};
}
struct Center {size_t i;Real aw,sign;Vec ph;};
struct Frozen {std::vector<Center> centers;Real inv=0;std::array<double,5> diagnostic{};};
// TEST oracle: independent geometry/hypot in long double; membership uses source
// threshold values and Float32 expected-depth jumps. Never calls production math.
Frozen freeze(const Fixture& f){
    const size_t p=f.a.size();State v(f);Frozen r;Real a=0,c=0;
    auto valid_depth=[&](size_t i){return std::isfinite(f.a[i])&&std::isfinite(f.d[i])&&f.a[i]>=.5f&&std::max(f.d[i],0.f)/f.a[i]>=1e-6f;};
    for(size_t i=0;i<p;++i){
        const size_t x=i%f.shape.width,y=i/f.shape.width;if(x==0||y==0||x+1==f.shape.width||y+1==f.shape.height||!valid_depth(i))continue;
        const float ec=f.d[i]/f.a[i];bool valid=true;
        for(size_t j:neighbors(f,i))valid=valid&&valid_depth(j)&&std::abs(f.d[j]/f.a[j]-ec)<=.05f*ec;
        if(!valid)continue;
        const auto g=geometry(f,v,i);if(dot(g.raw,g.raw)<1e-24f)continue;
        const auto t=prior(f,i);if(!std::isfinite(t[0])||!std::isfinite(t[1])||!std::isfinite(t[2])||length(t)<.5f)continue;
        float aw=f.a[i];if(f.roi){float w=f.w[i];if(!std::isfinite(w)||w<=0||std::fpclassify(w)==FP_SUBNORMAL)continue;aw*=w;}
        if(aw==0||std::fpclassify(aw)==FP_SUBNORMAL)continue;
        const Real sign=dot(g.raw,ray(f,i))>0?-1:1;auto ph=unit(t);
        a+=aw;c+=aw*dot(scale(unit(g.raw),sign),ph);r.centers.push_back({i,aw,sign,ph});
    }
    // The distinction this delivery must preserve: ONE center is enough. Also
    // keep max(A,1): tiny coverage attenuates loss rather than being normalized away.
    const bool valid=a>0;r.inv=valid?Real(f.weight)/std::max(a,Real(1)):0;
    r.diagnostic={double(valid),double(a),double(r.centers.size()),a>0?double(c/a):0,double(r.inv)};return r;
}
// Objective freezes prior, membership, aw, inv and facing sign. Only neighbor
// D/alpha remains differentiable; no CPU function is used by the Session adapter.
Real objective(const Fixture& f,const State& v,const Frozen& frozen){
    Real sum=0;for(const auto& c:frozen.centers){const auto g=geometry(f,v,c.i);
        sum+=c.aw*(1-dot(scale(unit(g.raw),c.sign),c.ph));}return frozen.inv*sum;
}
struct Reference {double loss;std::vector<double> gd,ga;std::array<double,5> diag;};
Reference reference(const Fixture& f){
    const auto frozen=freeze(f);State v(f);const size_t p=f.a.size();Reference r{double(objective(f,v,frozen)),std::vector<double>(p),std::vector<double>(p),frozen.diagnostic};
    if(frozen.inv==0)return r;
    for(const auto& c:frozen.centers){
        const auto geo=geometry(f,v,c.i);const auto nd=scale(unit(geo.raw),c.sign);const Real cosine=dot(nd,c.ph),gw=frozen.inv*c.aw;
        const auto gr=scale(add(c.ph,scale(nd,-cosine)),-gw*c.sign/length(geo.raw));
        const auto gx=cross(geo.ty,gr),gy=cross(gr,geo.tx);const auto nb=neighbors(f,c.i);
        for(size_t j=0;j<4;++j){const Real ge=(j%2?-1:1)*dot(j<2?gx:gy,ray(f,nb[j]));
            r.gd[nb[j]]+=double(ge/v.a[nb[j]]);r.ga[nb[j]]+=double(-ge*v.d[nb[j]]/(v.a[nb[j]]*v.a[nb[j]]));}
    }
    return r;
}
void cpu_checks(){
    for(auto sh:{nc::Shape{0,1},{1,0},{1,1,4,1},{1,1,3,2},{size_t(-1),1},{1,size_t(-1)}})refused([&]{nc::sizes(sh);},"Production extent refusal");
    const size_t maxp=size_t(std::numeric_limits<int32_t>::max())/8;
    require(nc::sizes({1,maxp}).contribution_words==8*maxp,"Maximum metadata bound");refused([&]{nc::sizes({1,maxp+1});},"Contribution index overflow");
    for(size_t p:{1u,64u,256u,257u,262145u}){auto z=nc::sizes({1,p});require(z.groups==std::min((p+255)/256,size_t{1024})&&z.workspace_bytes==4*(11*p+6*z.groups+8),"Reduced private workspace, no normal adjoint");}
    const auto z=nc::sizes({11,12});nc::Options o{{20,18,4.8f,5.2f}};nc::validate_options(o,z);
    for(auto m:{nc::Mode::PriorMap,nc::Mode::DepthConsistency,nc::Mode::Flatten,nc::Mode(99)}){auto bad=o;bad.mode=m;refused([&]{nc::validate_options(bad,z);},"Other modes refuse");}
    for(auto space:{nc::PriorSpace::World,nc::PriorSpace::EncodedRGB,nc::PriorSpace::OpenGLCamera,nc::PriorSpace::UnresolvedAuto,nc::PriorSpace(99)}){auto q=o;q.prior_space=space;refused([&]{nc::validate_options(q,z);},"Prior must be decoded and resolved camera space");}
    for(auto depth:{nc::DepthKind::ExpectedCameraZ,nc::DepthKind::RayDistance,nc::DepthKind(99)}){auto q=o;q.depth_kind=depth;refused([&]{nc::validate_options(q,z);},"Only accumulated Z");}
    for(auto alpha:{nc::AlphaKind::RemainingTransmittance,nc::AlphaKind(99)}){auto q=o;q.alpha_kind=alpha;refused([&]{nc::validate_options(q,z);},"Only alpha");}
    for(float bad:{0.f,-1.f,std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()})for(unsigned axis=0;axis<2;++axis){auto q=o;(axis?q.camera.fy:q.camera.fx)=bad;refused([&]{nc::validate_options(q,z);},"Focal refusal");}
    for(float bad:{std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()})for(unsigned axis=0;axis<2;++axis){auto q=o;(axis?q.camera.cy:q.camera.cx)=bad;refused([&]{nc::validate_options(q,z);},"Principal point refusal");}
    for(float bad:{-1.f,std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()}){auto q=o;q.weight=bad;refused([&]{nc::validate_options(q,z);},"Weight refusal");}
    o.max_workspace_bytes=z.workspace_bytes-1;refused([&]{nc::validate_options(o,z);},"Logical budget");o.max_workspace_bytes=z.workspace_bytes;nc::validate_options(o,z);
    require(nc::start_iteration(30000)==6000&&!nc::scheduled(true,5999,30000)&&nc::scheduled(true,6000,30000)&&!nc::scheduled(false,6000,30000),"Pinned inclusive schedule");refused([&]{nc::scheduled(true,-1,30000);},"Negative iteration");
    auto f=fixture(3,3,false,true);auto r=reference(f);
    require(r.diag[0]==1&&r.diag[1]==.5&&r.diag[2]==1,"One center valid: not count>=64 or weight>=16");near(r.loss,.5*double(f.weight),"A<1 denominator floor",1e-12,0);
    // Hand-derived plane, E=2, alpha=.5, prior=+X. Only the left/right
    // neighbors receive derivatives. This detects neighbor/sign/index mistakes.
    const double gx=double(f.weight)*f.camera.fx/4;
    for(size_t i=0;i<9;++i){const double gd=i==3?gx:i==5?-gx:0;near(r.gd[i],gd,"Known plane depth adjoint",1e-12,0);near(r.ga[i],-2*gd,"Known plane alpha adjoint",1e-12,0);}
    auto plus=f,minus=f;plus.a[4]+=.0001f;minus.a[4]-=.0001f;
    // Avoid the alpha minimum gate on the minus fixture while varying only weight:
    plus.a[4]=.6f;minus.a[4]=.59f;plus.d[4]=2*plus.a[4];minus.d[4]=2*minus.a[4];
    near((reference(plus).loss-reference(minus).loss)/(double(plus.a[4])-minus.a[4]),f.weight,"Scalar depends on detached center weight",1e-10,0);require(r.ga[4]==0,"No direct center-alpha adjoint");
    for(float w:{0.f,.125f,1.f,2.f,4.f,32.f}){auto q=f;q.roi=true;q.w.assign(9,w);auto v=reference(q);const double A=.5*double(w);require(v.diag[0]==double(A>0)&&v.diag[2]==double(w>0),"Positive ROI only gate");near(v.loss,double(f.weight)*A/std::max(A,1.),"max(A,1), no coverage amplification",1e-12,0);}
    for(float w:{std::nextafter(2.f,0.f),2.f,std::nextafter(2.f,3.f)}){auto q=f;q.roi=true;q.w.assign(9,w);auto v=reference(q);near(v.diag[4],double(f.weight)/std::max(.5*double(w),1.),"Denominator boundary",1e-12,0);}
    f=fixture(3,4,true,true);f.w.assign(12,1);f.w[6]=std::nextafter(1.f,0.f);r=reference(f);require(r.diag[1]<1&&float(r.diag[1])==1&&r.diag[0]==1,"Double A before rounded diagnostics");near(r.diag[4],f.weight,"Sub-one sum uses floor",1e-12,0);
    f=fixture(10,10,true,true);f.w[11]=std::nextafter(.5f,0.f);r=reference(f);require(r.diag[1]<16&&r.diag[0]==1,"Crossing consistency's16 gate must NOT disable PriorDepth");
    f=fixture(3,3,false,true);f.t.assign(27,0);f.t[4]=.5f;r=reference(f);require(r.diag[2]==1,"Sparse prior; threshold equality .5 accepted");
    f.t[4]=std::nextafter(.5f,0.f);require(reference(f).diag[2]==0,"Prior threshold is .5, not render threshold .1");f.t[4]=.1f;require(reference(f).loss==0,"Small decoded prior hole");
    f.t[4]=0;f.t[22]=-1;near(reference(f).loss,0,"Aligned signed camera normal",1e-12,0);f.t[22]=1;near(reference(f).loss,double(f.weight),"Antiparallel signed cosine, no abs",1e-12,0);
    f=fixture(11,12,true,true);const size_t center=65;
    for(unsigned field=0;field<4;++field)for(float bad:{std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity(),-std::numeric_limits<float>::infinity()}){
        auto q=f;(field==0?q.t:field==1?q.d:field==2?q.a:q.w)[center]=bad;require(reference(q).diag[2]==(field==1||field==2?85:89),"Invalid prior/ROI vs depth/alpha neighbor propagation");}
    for(float bad:{0.f,-1.f,std::nextafter(.5f,0.f)}){auto q=f;q.a[center]=bad;require(reference(q).diag[2]==85,"Alpha gate equality and neighbors");}
    for(float bad:{0.f,-1.f}){auto q=f;q.d[center]=bad;require(reference(q).diag[2]==85,"Nonpositive expected depth");}
    for(float bad:{0.f,-1.f,std::numeric_limits<float>::denorm_min()}){auto q=f;q.w[center]=bad;require(reference(q).diag[2]==89,"Invalid/zero/subnormal ROI skips count");}
    f=fixture(11,12,true);f.w[center]=0;r=reference(f);require(std::abs(r.gd[center])>0,"ROI excludes center but not neighbor receiver");
    f=fixture(11,12,false,true);f.d.assign(132,10);f.d[center]=10.5f;require(reference(f).diag[2]==90,"5 percent equality");f.d[center]=std::nextafter(10.5f,11.f);require(reference(f).diag[2]==86,"Above5 percent rejects four surrounding centers");
    f=fixture(11,12,false,true);f.d.assign(132,.5e-6f);require(reference(f).diag[2]==0,"Cross norm floor");f.camera={1,1,0,0};require(reference(f).diag[2]==90,"Expected-depth equality");f.d[center]=std::nextafter(.5e-6f,0.f);require(reference(f).diag[2]==85,"Depth threshold below equality");
    // Parent reported actual M1 DepthConsistency failure on this shared geometry:
    // P=132, tiny E=1e-6, +X target, fx=fy=1, seed_D=-.02. Keep this
    // exact threshold case; do not widen tolerance or raise the minimum depth.
    f=fixture(11,12,false,true);f.d.assign(132,.5e-6f);f.camera={1,1,0,0};r=reference(f);
    require(r.diag[0]==1&&r.diag[2]==90,"Shared tiny-depth conditioning case is source-valid");
    near(r.gd[14],0,"Tiny-depth interior index14 opposing derivatives cancel",1e-9,0);
    near(double(-.02f)+r.gd[14],double(-.02f),"Tiny-depth index14 seeded CPU expectation",1e-9,0);
    const double single_neighbor_magnitude=double(f.weight)/90/(2*double(f.d[14]));
    require(single_neighbor_magnitude>500,"Tiny-depth opposing contributions are large relative to .02 seed");
    for(auto hw:{std::pair{3u,3u},{4u,5u},{11u,12u}})for(bool roi:{false,true}){
        f=fixture(hw.first,hw.second,roi);r=reference(f);const auto frozen=freeze(f);State v(f);const Real h=1e-5L;
        for(unsigned kind=0;kind<2;++kind){auto& values=kind==0?v.d:v.a;const auto& grad=kind==0?r.gd:r.ga;
            for(size_t i=0;i<values.size();++i){const auto old=values[i];values[i]=old+h;auto lp=objective(f,v,frozen);values[i]=old-h;auto lm=objective(f,v,frozen);values[i]=old;near(double((lp-lm)/(2*h)),grad[i],"Independent detached objective FD "+std::to_string(kind),3e-9,3e-5);}}
        for(size_t i=0;i<f.a.size();++i)near(r.ga[i],-double(f.d[i])/f.a[i]*r.gd[i],"Neighbor alpha quotient chain",1e-12,1e-9);
        auto scaled=f;for(float& t:scaled.t)t*=2;auto sr=reference(scaled);near(sr.loss,r.loss,"Prior magnitude normalization",1e-12,0);
        for(size_t i=0;i<sr.gd.size();++i){near(sr.gd[i],r.gd[i],"Scaled prior same depth adjoint",1e-12,0);near(sr.ga[i],r.ga[i],"Scaled prior same alpha adjoint",1e-12,0);}
        scaled=f;for(float& d:scaled.d)d*=2;sr=reference(scaled);near(sr.loss,r.loss,"Depth scale invariance",1e-12,0);
        for(size_t i=0;i<sr.gd.size();++i)near(2*sr.gd[i],r.gd[i],"Depth scale gradient",1e-12,0);
        auto moved=f;for(float& t:moved.t)t=-t;
        near(double(objective(moved,v,frozen)),r.loss,"Prior detached in differentiable objective",1e-12,0);require(std::abs(reference(moved).loss-r.loss)>1e-5,"Changing prior changes fresh scalar");
        auto camera=f;camera.camera={45,9,-2,20};require(std::abs(reference(camera).loss-r.loss)>1e-5,"Camera geometry matters");
    }
    f=fixture(3,3,true,true);f.w.assign(9,std::numeric_limits<float>::min());require(reference(f).diag[2]==0,"Effective weight underflow skips count");
    f.a.assign(9,1);f.d.assign(9,2);auto tiny=reference(f);require(tiny.diag[0]==1&&tiny.diag[1]>0&&tiny.diag[1]<1,"Any positive normal Float32 weight valid");
    for(float delta:{-.0005f,.0005f}){const float a=1+delta,w=.5f/a;require(a*w==.5f,"Authored GPU alpha FD compensation exact in Float32");}
    std::cout<<"PASS PriorDepth independent CPU objective/FD/metadata: "<<checks<<" checks; no GPU initialized\n";
}

#ifndef NORMAL_PRIOR_DEPTH_CPU_ONLY
bool bits_equal(const Values& a,const Values& b){if(a.size()!=b.size())return false;for(size_t i=0;i<a.size();++i)if(std::bit_cast<uint32_t>(a[i])!=std::bit_cast<uint32_t>(b[i]))return false;return true;}
struct Rig {
    Session& s;nc::Foundation& module;
    Buffer<float>& t=s.buffers["prior_depth_prior"];Buffer<float>& d=s.buffers["prior_depth_d"];Buffer<float>& a=s.buffers["prior_depth_a"];Buffer<float>& w=s.buffers["prior_depth_w"];
    Buffer<float>& gd=s.buffers["prior_depth_gd"];Buffer<float>& ga=s.buffers["prior_depth_ga"];
    Buffer<float>& loss=s.buffers["prior_depth_loss"];Buffer<float>& diag=s.buffers["prior_depth_diag"];
    Values sd,sa;
    void upload(const Fixture& f,bool zero=false){
        s.upload(t,f.t);s.upload(d,f.d);s.upload(a,f.a);s.upload(w,f.w);
        sd=Values(f.a.size(),zero?0.f:-.02f);sa=Values(f.a.size(),zero?0.f:.03f);
        if(!zero){sd[0]=-0.f;sa[0]=-0.f;}
        s.upload(gd,sd);s.upload(ga,sa);s.upload(loss,Values{37});s.upload(diag,Values(5,41));
    }
    nc::Outputs out(){return {gd,ga,loss,&diag};}
    void run(const Fixture& f){const mask::Plane roi{w,{f.shape.height,f.shape.width}};
        module.evaluate({{t,f.shape},{d,{f.shape.height,f.shape.width}},{a,{f.shape.height,f.shape.width}},f.roi?&roi:nullptr},{f.camera,f.weight},out());}
    void unchanged(){require(bits_equal(s.read(gd),sd)&&bits_equal(s.read(ga),sa),"Refusal mutated a seed");require(s.read(loss)==Values{37}&&s.read(diag)==Values(5,41),"Refusal mutated scalar/diagnostics");}
};
void compare(Rig& r,const Fixture& f){
    r.upload(f);r.run(f);const auto want=reference(f);const auto gd=r.s.read(r.gd),ga=r.s.read(r.ga),diag=r.s.read(r.diag);
    near(r.s.read(r.loss)[0],want.loss,"GPU scalar",3e-6,1e-4);
    for(size_t i=0;i<5;++i)near(diag[i],want.diag[i],"GPU diagnostic",4e-6,1e-5);
    for(size_t i=0;i<gd.size();++i){near(gd[i],r.sd[i]+want.gd[i],"GPU additive accumulated depth index "+std::to_string(i),5e-7,1e-4);near(ga[i],r.sa[i]+want.ga[i],"GPU additive neighbor alpha index "+std::to_string(i),1e-6,1e-4);}
    require(std::bit_cast<uint32_t>(gd[0])==0x80000000u&&std::bit_cast<uint32_t>(ga[0])==0x80000000u,"Inactive corner preserves signed-zero seed bits");
    require(bits_equal(r.s.read(r.t),f.t)&&bits_equal(r.s.read(r.d),f.d)&&bits_equal(r.s.read(r.a),f.a)&&bits_equal(r.s.read(r.w),f.w),"Input/prior bytes unchanged");
    if(want.diag[0]==0||f.weight==0)require(bits_equal(gd,r.sd)&&bits_equal(ga,r.sa),"Disabled/invalid preserves every seed bit");
    r.run(f);const auto twice_d=r.s.read(r.gd),twice_a=r.s.read(r.ga);
    for(size_t i=0;i<gd.size();++i){near(twice_d[i],r.sd[i]+2*want.gd[i],"Repeated depth addition",1e-6,2e-4);near(twice_a[i],r.sa[i]+2*want.ga[i],"Repeated alpha addition",2e-6,2e-4);}
}
void gpu_cases(Rig& r){
    for(auto hw:{std::pair{1u,1u},{1u,11u},{3u,3u},{3u,4u},{9u,10u},{11u,12u},{17u,19u},{513u,513u}})for(bool roi:{false,true})compare(r,fixture(hw.first,hw.second,roi));
    auto f=fixture(3,3,false,true);compare(r,f);require(r.s.read(r.diag)[0]==1&&r.s.read(r.diag)[1]==.5f&&r.s.read(r.diag)[2]==1,"GPU single center valid at A=.5");
    for(float weight:{0.f,.125f,1.f,std::nextafter(2.f,0.f),2.f,std::nextafter(2.f,3.f),32.f}){f=fixture(3,3,true,true);f.w.assign(9,weight);compare(r,f);}
    f=fixture(3,4,true,true);f.w.assign(12,1);f.w[6]=std::nextafter(1.f,0.f);compare(r,f);require(r.s.read(r.diag)[0]==1&&r.s.read(r.diag)[1]==1,"Rounded diagnostic keeps positive-only validity");
    f=fixture(10,10,true,true);f.w[11]=std::nextafter(.5f,0.f);compare(r,f);require(r.s.read(r.diag)[0]==1,"No inherited64/16 gate");
    f=fixture(3,3,false,true);f.t.assign(27,0);f.t[4]=.5f;compare(r,f);require(r.s.read(r.diag)[2]==1,"Sparse prior and .5 equality");
    f.t[4]=std::nextafter(.5f,0.f);compare(r,f);f.t[4]=.1f;compare(r,f);f.t[4]=0;f.t[22]=-1;compare(r,f);f.t[22]=1;compare(r,f);
    f=fixture();f.weight=0;compare(r,f);f=fixture();f.camera={45,9,-2,20};compare(r,f);
    const size_t at=65;
    for(unsigned field=0;field<4;++field)for(float bad:{std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity(),-std::numeric_limits<float>::infinity()}){
        f=fixture(11,12,true,true);(field==0?f.t:field==1?f.d:field==2?f.a:f.w)[at]=bad;compare(r,f);
        require(r.s.read(r.diag)[2]==(field==1||field==2?85:89),"GPU invalid sample/neighbor count");}
    f=fixture(11,12,true);f.w[at]=0;compare(r,f);
    for(float roi:{0.f,-1.f,std::numeric_limits<float>::denorm_min()}){f=fixture(11,12,true);f.w.assign(132,roi);compare(r,f);}
    f=fixture(3,3,true,true);f.w.assign(9,std::numeric_limits<float>::min());compare(r,f);require(r.s.read(r.diag)[2]==0,"Effective-alpha underflow skips count");
    f.a.assign(9,1);f.d.assign(9,2);compare(r,f);require(r.s.read(r.diag)[0]==1&&r.s.read(r.diag)[1]==std::numeric_limits<float>::min(),"Small positive weight still valid");
    f=fixture(11,12,false,true);f.d.assign(132,10);f.d[at]=10.5f;compare(r,f);f.d[at]=std::nextafter(10.5f,11.f);compare(r,f);
    for(float d:{-1.f,0.f,std::nextafter(.5e-6f,0.f)}){f=fixture(11,12,false,true);f.d[at]=d;compare(r,f);}
    for(float a:{0.f,std::nextafter(.5f,0.f)}){f=fixture(11,12,false,true);f.a[at]=a;compare(r,f);}
    f=fixture(11,12,false,true);f.d.assign(132,.5e-6f);compare(r,f);f.camera={1,1,0,0};
    // Same fixture as parent-reported M1 DepthConsistency numeric failure.
    // This comparison intentionally retains its original tolerances and failure.
    std::cout<<"PriorDepth shared tiny-depth regression: 11x12, D=.5e-6, alpha=.5, prior=(1,0,0), K={1,1,0,0}, weight=.05, depth seed=-.02; inspect index14\n";
    compare(r,f);
    f=fixture();r.upload(f);r.module.evaluate({{r.t,f.shape},{r.d,{11,12}},{r.a,{11,12}}},{f.camera},{r.gd,r.ga,r.loss});require(r.s.read(r.diag)==Values(5,41),"Omitted diagnostics untouched");
    // Actual GPU scalar FD, with test-only ROI compensation to keep aw EXACTLY
    // fixed for alpha perturbations. No differentiation of weights/denominator.
    f=fixture(11,12,true);for(size_t i=0;i<f.a.size();++i){f.d[i]/=f.a[i];f.a[i]=1;f.w[i]=.5f;}
    r.upload(f,true);r.run(f);const auto base_d=r.s.read(r.gd),base_a=r.s.read(r.ga);
    for(unsigned kind=0;kind<2;++kind)for(size_t i:{size_t{12},size_t{65},size_t{90}}){
        auto plus=f,minus=f;auto& p=kind==0?plus.d:plus.a;auto& m=kind==0?minus.d:minus.a;p[i]+=.0005f;m[i]-=.0005f;
        if(kind==1){const float aw=f.a[i]*f.w[i];plus.w[i]=aw/plus.a[i];minus.w[i]=aw/minus.a[i];require(plus.a[i]*plus.w[i]==aw&&minus.a[i]*minus.w[i]==aw,"FD detached aw equality");}
        r.upload(plus,true);r.run(plus);const float lp=r.s.read(r.loss)[0];r.upload(minus,true);r.run(minus);const float lm=r.s.read(r.loss)[0];
        near((lp-lm)/(double(p[i])-m[i]),(kind==0?base_d:base_a)[i],"GPU scalar detached FD",8e-6,2e-2);
    }
    f=fixture(3,3,false,true);f.weight=0;r.upload(f);r.sd.assign(9,std::numeric_limits<float>::denorm_min());r.sa.assign(9,-std::numeric_limits<float>::denorm_min());r.s.upload(r.gd,r.sd);r.s.upload(r.ga,r.sa);r.run(f);
    require(bits_equal(r.s.read(r.gd),r.sd)&&bits_equal(r.s.read(r.ga),r.sa),"Disabled operation preserves finite subnormal seeds exactly");
}
struct Restore {Buffer<float>& b;decltype(Buffer<float>{}.deviceBuffer) saved;explicit Restore(Buffer<float>& v):b(v),saved(v.deviceBuffer){}~Restore(){b.deviceBuffer=saved;}};
void gpu_refusals(Rig& r){
    const auto f=fixture(11,12,true);r.upload(f);const mask::Plane roi{r.w,{11,12}};
    const nc::Inputs in{{r.t,f.shape},{r.d,{11,12}},{r.a,{11,12}},&roi};const nc::Options opt{f.camera,f.weight};auto run=[&]{r.module.evaluate(in,opt,r.out());};
    for(auto mode:{nc::Mode::PriorMap,nc::Mode::DepthConsistency,nc::Mode::Flatten,nc::Mode(99)}){auto o=opt;o.mode=mode;refused([&]{r.module.evaluate(in,o,r.out());},"Unsupported mode");r.unchanged();}
    for(auto space:{nc::PriorSpace::EncodedRGB,nc::PriorSpace::OpenGLCamera,nc::PriorSpace::World,nc::PriorSpace::UnresolvedAuto,nc::PriorSpace(99)}){auto o=opt;o.prior_space=space;refused([&]{r.module.evaluate(in,o,r.out());},"Undecoded/unresolved prior space");r.unchanged();}
    for(unsigned fault=0;fault<9;++fault){auto o=opt;
        if(fault==0)o.depth_kind=nc::DepthKind::ExpectedCameraZ;if(fault==1)o.alpha_kind=nc::AlphaKind::RemainingTransmittance;
        if(fault==2)o.camera.fx=0;if(fault==3)o.camera.fy=-1;if(fault==4)o.camera.cx=std::numeric_limits<float>::quiet_NaN();if(fault==5)o.camera.cy=std::numeric_limits<float>::infinity();
        if(fault==6)o.weight=-1;if(fault==7)o.weight=std::numeric_limits<float>::infinity();if(fault==8)o.max_workspace_bytes=nc::sizes(f.shape).workspace_bytes-1;
        refused([&]{r.module.evaluate(in,o,r.out());},"Options/budget refusal");r.unchanged();}
    for(unsigned fault=0;fault<9;++fault){auto x=in;
        if(fault==0)x.prior.layout=masked_photometric::Layout::HWC;if(fault==1)x.prior.shape.channels=4;if(fault==2)x.prior.shape.batch=2;if(fault==3)x.prior.shape.width=0;
        if(fault==4)x.prior.dtype=mask::DType::UInt8;if(fault==5)x.depth.shape={12,11};if(fault==6)x.depth.dtype=mask::DType::UInt8;if(fault==7)x.alpha.shape={12,11};if(fault==8)x.alpha.dtype=mask::DType::Bool;
        refused([&]{r.module.evaluate(x,opt,r.out());},"Layout/shape/dtype refusal");r.unchanged();}
    for(unsigned fault=0;fault<2;++fault){auto bad_roi=roi;if(fault==0)bad_roi.shape={12,11};else bad_roi.dtype=mask::DType::UInt8;auto x=in;x.roi=&bad_roi;refused([&]{r.module.evaluate(x,opt,r.out());},"ROI metadata refusal");r.unchanged();}
    for(auto* b:{&r.t,&r.d,&r.a,&r.w,&r.gd,&r.ga,&r.loss,&r.diag})for(unsigned fault=0;fault<6;++fault){
        {Restore saved(*b);auto& v=b->deviceBuffer;if(fault==0)v.size-=1;if(fault==1)v.size+=4;if(fault==2)v.capacity=1;if(fault==3)v.offset=1;if(fault==4)v.allocSize=1;if(fault==5)v.buffer=VK_NULL_HANDLE;refused(run,"Exact descriptor/backing bounds refusal");}r.unchanged();}
    for(auto* output:{&r.gd,&r.ga})for(auto* source:{&r.t,&r.d,&r.a,&r.w}){{Restore saved(*output);output->deviceBuffer=source->deviceBuffer;output->deviceBuffer.size=132*4;refused(run,"Input/output alias refusal");}r.unchanged();}
    {Restore saved(r.gd);r.gd.deviceBuffer=r.ga.deviceBuffer;refused(run,"Output/output alias refusal");}r.unchanged();
    {Restore saved(r.loss);r.loss.deviceBuffer=r.diag.deviceBuffer;r.loss.deviceBuffer.size=4;refused(run,"Scalar/diagnostics alias");}r.unchanged();
    {DeviceGuard batch(&r.s.pipeline);refused(run,"Nested batch refusal");}r.unchanged();
    for(bool partial:{false,true}){const auto before=r.s.pipeline.getCurrentAllocSize();r.s.pipeline.setAllocationLimit(before+(partial?f.a.size()*4:0));
        refused(run,"Physical budget failure/partial allocation rollback");r.s.pipeline.setAllocationLimit(448u*1024*1024);r.unchanged();require(r.s.pipeline.getCurrentAllocSize()==before,"Private allocations freed");}
    for(unsigned field=0;field<5;++field){r.upload(f);auto q=f;
        if(field==0){q.t[65]=std::numeric_limits<float>::max();r.s.upload(r.t,q.t);}
        if(field==1){q.d[65]=std::numeric_limits<float>::max();q.a[65]=.5f;r.s.upload(r.d,q.d);r.s.upload(r.a,q.a);}
        if(field==2){q.a.assign(132,2);q.d.assign(132,4);q.w.assign(132,std::numeric_limits<float>::max());r.s.upload(r.a,q.a);r.s.upload(r.d,q.d);r.s.upload(r.w,q.w);}
        if(field==3){q.a.assign(132,std::numeric_limits<float>::max());q.d=q.a;q.w.assign(132,1);r.s.upload(r.a,q.a);r.s.upload(r.d,q.d);r.s.upload(r.w,q.w);}
        if(field==4){auto o=opt;o.camera.fx=std::numeric_limits<float>::denorm_min();refused([&]{r.module.evaluate(in,o,r.out());},"Camera arithmetic overflow");r.unchanged();continue;}
        refused(run,"Finite arithmetic/diagnostic overflow refuses privately");r.unchanged();}
    for(unsigned channel=0;channel<2;++channel)for(float bad:{std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity(),-std::numeric_limits<float>::infinity()}){
        r.upload(f);auto& seed=channel==0?r.sd:r.sa;seed[0]=bad;r.s.upload(channel==0?r.gd:r.ga,seed);refused(run,"Nonfinite seed even inactive corner");r.unchanged();}
    auto q=fixture(11,12,true,true);q.t.assign(396,0);for(size_t i=0;i<132;++i)q.t[264+i]=1;q.weight=std::numeric_limits<float>::max();r.upload(q);refused([&]{r.run(q);},"Final scalar overflow");r.unchanged();
    q=fixture(3,3,false,true);q.camera={1,1,0,0};q.weight=std::numeric_limits<float>::max();
    for(unsigned channel=0;channel<2;++channel){r.upload(q);auto& seed=channel==0?r.sd:r.sa;seed[channel==0?3:5]=std::numeric_limits<float>::max();r.s.upload(channel==0?r.gd:r.ga,seed);refused([&]{r.run(q);},"Finite seed plus finite adjoint overflow");r.unchanged();}
    compare(r,f);
}
void gpu_views(Rig& r){
    const auto f=fixture();r.upload(f);const size_t count=f.a.size();VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(r.s.context.physical,&props);
    const size_t align=std::max<size_t>(4,props.limits.minStorageBufferOffsetAlignment)/4,prefix=((3*count+align-1)/align)*align;
    auto& owner=r.s.buffers["prior_depth_view_owner"];Values initial(prefix+count+7,79);for(size_t i=0;i<count;++i)initial[prefix+i]=r.sd[i];r.s.upload(owner,initial);
    Buffer<float> view;view.deviceBuffer=owner.deviceBuffer;view.deviceBuffer.offset=prefix*4;view.deviceBuffer.size=view.deviceBuffer.capacity=count*4;
    const nc::Inputs in{{r.t,f.shape},{r.d,{11,12}},{r.a,{11,12}}};r.module.evaluate(in,{f.camera},{view,r.ga,r.loss});auto got=r.s.read(owner);auto want=reference(f);
    for(size_t i=0;i<got.size();++i){if(i>=prefix&&i<prefix+count)near(got[i],initial[i]+want.gd[i-prefix],"Aligned depth output view");else require(got[i]==79,"View canaries unchanged");}
    Buffer<float> source;source.deviceBuffer=owner.deviceBuffer;source.deviceBuffer.size=source.deviceBuffer.capacity=3*count*4;
    refused([&]{r.module.evaluate({{source,f.shape},{r.d,{11,12}},{r.a,{11,12}}},{f.camera},{view,r.ga,r.loss});},"Disjoint same-VkBuffer views refuse");require(bits_equal(got,r.s.read(owner)),"Refusal preserves view owner");
}
// Probe the ACTUAL GPU-compiled software binary64, not a CPU substitute.
// Expected values use native host double, no shared shader helper implementation.
void gpu_soft64(Session& s,const std::filesystem::path& directory){
    std::vector<uint64_t> requests,expected;
    auto add=[&](uint64_t op,uint64_t a,uint64_t b,uint64_t value){requests.insert(requests.end(),{op,a,b});expected.push_back(value);};
    uint64_t rng=0x1f09235ecb08da6bull;auto random=[&]{rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;return rng;};
    for(double a:{0.,-0.,1.,-1.,std::ldexp(1.,-53),std::nextafter(16.,0.)})for(double b:{0.,-0.,1.,-1.,std::ldexp(1.,-53)}){
        const auto x=std::bit_cast<uint64_t>(a),y=std::bit_cast<uint64_t>(b);
        add(0,x,y,std::bit_cast<uint64_t>(a+b));add(1,x,y,std::bit_cast<uint64_t>(a-b));add(2,x,y,std::bit_cast<uint64_t>(a*b));if(b!=0)add(3,x,y,std::bit_cast<uint64_t>(a/b));
    }
    for(unsigned i=0;i<2048;++i){
        auto number=[&]{uint64_t v=random();int e=int(random()%601)-300;return std::bit_cast<double>((v&(uint64_t{1}<<63))|(uint64_t(e+1023)<<52)|(v&((uint64_t{1}<<52)-1)));};
        const double a=number(),b=number();const auto x=std::bit_cast<uint64_t>(a),y=std::bit_cast<uint64_t>(b);
        add(0,x,y,std::bit_cast<uint64_t>(a+b));add(1,x,y,std::bit_cast<uint64_t>(a-b));add(2,x,y,std::bit_cast<uint64_t>(a*b));add(3,x,y,std::bit_cast<uint64_t>(a/b));add(5,x,0,std::bit_cast<uint32_t>(float(a)));
        uint32_t f=uint32_t(random());if((f&0x7f800000u)==0x7f800000u)f^=0x00800000u;
        add(4,f,0,std::bit_cast<uint64_t>(double(std::bit_cast<float>(f))));
    }
    Values data;for(uint64_t w:requests){data.push_back(std::bit_cast<float>(uint32_t(w)));data.push_back(std::bit_cast<float>(uint32_t(w>>32)));}
    auto& input=s.buffers["normal_probe_input"];auto& output=s.buffers["normal_probe_output"];s.upload(input,data);s.clear(output,2*expected.size());
    s.pipeline.kernel("normal_prior_depth_probe",directory/"normal_prior_depth_probe.spv",2);
    const std::array<uint32_t,10> push{uint32_t(expected.size()),0,0,0,0,0,0,0,0,0};
    {DeviceGuard batch(&s.pipeline);s.pipeline.dispatch("normal_prior_depth_probe",{{expected.size(),256}},push.data(),sizeof(push),{{input.deviceBuffer,Access::ComputeRead},{output.deviceBuffer,Access::ComputeWrite}});}
    const auto got=s.read(output);for(size_t i=0;i<expected.size();++i){uint64_t v=std::bit_cast<uint32_t>(got[2*i])|(uint64_t(std::bit_cast<uint32_t>(got[2*i+1]))<<32);require(v==expected[i],"GPU software binary64 exact bits");}
}
#endif
}
int main(int argc,char** argv){
    try{
        bool cpu=false;std::filesystem::path shaders;
        for(int i=1;i<argc;++i){std::string_view arg=argv[i];if(arg=="--cpu-only")cpu=true;else if(arg=="--shader-dir"&&i+1<argc)shaders=argv[++i];else throw std::invalid_argument("Usage: --cpu-only OR --shader-dir <staged SPIR-V directory>");}
        cpu_checks();
#ifndef NORMAL_PRIOR_DEPTH_CPU_ONLY
        if(cpu)return 0;
        if(shaders.empty())throw std::invalid_argument("GPU mode requires explicit --shader-dir");
        Session session(lfs::mac_preview::find_shaders({}),512u*1024*1024);nc::Foundation module(session,shaders);Rig r{session,module};
        gpu_soft64(session,shaders);gpu_cases(r);gpu_refusals(r);gpu_views(r);
        std::cout<<"PASS PriorDepth GPU mode: "<<checks<<" total checks on "<<session.device_name()<<'\n';
        std::cout<<"CUDA atomic/FMA equivalence and renderer/CLI integration remain unverified.\n";
#else
        (void)cpu;(void)shaders;
#endif
        return 0;
    }catch(const std::exception& e){std::cerr<<"FAIL PriorDepth: "<<e.what()<<'\n';return 1;}
}
