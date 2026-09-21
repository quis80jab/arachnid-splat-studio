/* SPDX-License-Identifier: GPL-3.0-or-later */
// Independent geometric objective and scatter derivative: TEST ONLY, no training fallback.
#include "normal_consistency.hpp"
#include <array>
#include <bit>
#include <iostream>
#include <string_view>
#include <vector>

namespace {
using namespace lfs::training::vulkan;
namespace nc=lfs::training::vulkan::normal_consistency;
using Values=std::vector<float>;
using Real=long double;
using Vec=std::array<Real,3>;
size_t checks=0,numeric_failures=0;
bool collect_numeric_failures=false;
void require(bool ok,const std::string& why){++checks;if(!ok)throw std::runtime_error(why);}
void near(double got,double want,const std::string& why,double atol=2e-7,double rtol=3e-5){
    const bool okay=std::isfinite(got)&&std::isfinite(want)&&std::abs(got-want)<=atol+rtol*std::abs(want);
    const auto detail=why+" got="+std::to_string(got)+" want="+std::to_string(want);
    if(!collect_numeric_failures){require(okay,detail);return;}
    ++checks;
    if(!okay){if(numeric_failures<40)std::cerr<<"NUMERIC FAILURE: "<<detail<<'\n';++numeric_failures;}
}
template<class F>void refused(F&& f,const char* why){bool failed=false;try{f();}catch(const std::exception&){failed=true;}require(failed,why);}
Vec add(Vec a,Vec b){for(size_t c=0;c<3;++c)a[c]+=b[c];return a;}
Vec scale(Vec a,Real s){for(auto& v:a)v*=s;return a;}
Real dot(Vec a,Vec b){Real s=0;for(size_t c=0;c<3;++c)s+=a[c]*b[c];return s;}
Vec cross(Vec a,Vec b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
Real length(Vec v){return std::hypot(v[0],v[1],v[2]);}
Vec unit(Vec v){return scale(v,1/length(v));}
struct Fixture {nc::Shape shape;Values n,d,a,w;bool roi=false;float weight=.05f;nc::Intrinsics camera{20,18,4.8f,5.2f};};
Fixture fixture(size_t h=11,size_t w=12,bool roi=false,bool flat=false){
    const size_t p=h*w;Fixture f{{h,w},Values(3*p),Values(p),Values(p),Values(p),roi};
    for(size_t i=0;i<p;++i){
        f.a[i]=flat?.5f:.6f+float(i%4)*.05f;
        const float e=flat?2.f:2.f+.003f*float(i%w)+.002f*float(i/w);
        f.d[i]=e*f.a[i];f.w[i]=flat?.5f:.6f+float(i%3)*.2f;
        f.n[i]=flat?1.f:.2f+float(i%7)*.012f;f.n[p+i]=flat?0.f:-.3f+float(i%5)*.011f;f.n[2*p+i]=flat?0.f:-.9f;
    }
    return f;
}
struct State {std::vector<Real> n,d,a;explicit State(const Fixture& f):n(f.n.begin(),f.n.end()),d(f.d.begin(),f.d.end()),a(f.a.begin(),f.a.end()) {}};
std::array<size_t,4> neighbors(const Fixture& f,size_t i){return {i+1,i-1,i+f.shape.width,i-f.shape.width};}
Vec ray(const Fixture& f,size_t i){return {(Real(i%f.shape.width)+.5L-f.camera.cx)/f.camera.fx,(Real(i/f.shape.width)+.5L-f.camera.cy)/f.camera.fy,1};}
Vec normal(const Fixture& f,const State& v,size_t i){return {v.n[i],v.n[f.a.size()+i],v.n[2*f.a.size()+i]};}
struct Geometry {Vec tx,ty,raw;};
Geometry geometry(const Fixture& f,const State& v,size_t i){
    const auto nb=neighbors(f,i);std::array<Vec,4> position;
    for(size_t j=0;j<4;++j)position[j]=scale(ray(f,nb[j]),v.d[nb[j]]/v.a[nb[j]]);
    auto tx=add(position[0],scale(position[1],-1)),ty=add(position[2],scale(position[3],-1));return {tx,ty,cross(tx,ty)};
}
struct Center {size_t i;Real aw,sign;};
struct Frozen {std::vector<Center> centers;Real inv=0;std::array<double,5> diagnostic{};};
// Membership/weights/sign are frozen at the baseline. Objective evaluations
// below recompute geometry in extended precision without invoking this selector.
Frozen freeze(const Fixture& f){
    const size_t p=f.a.size();State v(f);Frozen r;Real a=0,c=0;
    auto valid_depth=[&](size_t i){return std::isfinite(f.a[i])&&std::isfinite(f.d[i])&&f.a[i]>=.5f&&std::max(f.d[i],0.f)/f.a[i]>=1e-6f;};
    for(size_t i=0;i<p;++i){
        const size_t x=i%f.shape.width,y=i/f.shape.width;if(x==0||y==0||x+1==f.shape.width||y+1==f.shape.height||!valid_depth(i))continue;
        const float ec=f.d[i]/f.a[i];bool valid=true;
        for(size_t j:neighbors(f,i))valid=valid&&valid_depth(j)&&std::abs(f.d[j]/f.a[j]-ec)<=.05f*ec;
        if(!valid)continue;
        const auto g=geometry(f,v,i);if(dot(g.raw,g.raw)<1e-24f)continue;
        auto n=normal(f,v,i);if(!std::isfinite(n[0])||!std::isfinite(n[1])||!std::isfinite(n[2])||length(n)<.1f)continue;
        float aw=f.a[i];if(f.roi){float w=f.w[i];if(!std::isfinite(w)||w<=0||std::fpclassify(w)==FP_SUBNORMAL)continue;aw*=w;}
        if(aw==0||std::fpclassify(aw)==FP_SUBNORMAL)continue;
        const Real sign=dot(g.raw,ray(f,i))>0?-1:1;
        a+=aw;c+=aw*dot(scale(unit(g.raw),sign),unit(n));r.centers.push_back({i,aw,sign});
    }
    const bool valid=r.centers.size()>=64&&a>=16;r.inv=valid?Real(f.weight)/std::max(a,Real(1)):0;
    r.diagnostic={double(valid),double(a),double(r.centers.size()),a>0?double(c/a):0,double(r.inv)};return r;
}
// Independent scalar formulation. This deliberately differentiates NEIGHBOR
// alpha inside d/alpha, but not center alpha weights, ROI, gates or normalizer.
Real objective(const Fixture& f,const State& v,const Frozen& frozen){
    Real sum=0;for(const auto& c:frozen.centers){const auto g=geometry(f,v,c.i);
        sum+=c.aw*(1-dot(scale(unit(g.raw),c.sign),unit(normal(f,v,c.i))));}return frozen.inv*sum;
}
struct Reference {double loss;std::vector<double> gn,gd,ga;std::array<double,5> diag;};
Reference reference(const Fixture& f){
    const auto frozen=freeze(f);State v(f);const size_t p=f.a.size();Reference r{double(objective(f,v,frozen)),std::vector<double>(3*p),std::vector<double>(p),std::vector<double>(p),frozen.diagnostic};
    if(frozen.inv==0)return r;
    for(const auto& c:frozen.centers){
        auto geo=geometry(f,v,c.i);auto raw=geo.raw,n=normal(f,v,c.i),nh=unit(n),nd=scale(unit(raw),c.sign);const Real cosine=dot(nd,nh),gw=frozen.inv*c.aw;
        auto gn=scale(add(nd,scale(nh,-cosine)),-gw/length(n));
        for(size_t k=0;k<3;++k)r.gn[k*p+c.i]+=double(gn[k]);
        auto gr=scale(add(nh,scale(nd,-cosine)),-gw*c.sign/length(raw));
        auto gx=cross(geo.ty,gr),gy=cross(gr,geo.tx);const auto nb=neighbors(f,c.i);
        for(size_t j=0;j<4;++j){const Real ge=(j%2?-1:1)*dot(j<2?gx:gy,ray(f,nb[j]));
            r.gd[nb[j]]+=double(ge/v.a[nb[j]]);r.ga[nb[j]]+=double(-ge*v.d[nb[j]]/(v.a[nb[j]]*v.a[nb[j]]));}
    }
    return r;
}
void cpu_checks(){
    for(auto sh:{nc::Shape{0,1},{1,0},{1,1,4,1},{1,1,3,2},{size_t(-1),1},{1,size_t(-1)}})refused([&]{nc::sizes(sh);},"Production extent refusal");
    const size_t maxp=size_t(std::numeric_limits<int32_t>::max())/8;
    require(nc::sizes({1,maxp}).contribution_words==8*maxp,"Maximum metadata bound");refused([&]{nc::sizes({1,maxp+1});},"Contribution index overflow");
    for(size_t p:{1u,64u,256u,257u,262145u}){auto z=nc::sizes({1,p});require(z.groups==std::min((p+255)/256,size_t{1024})&&z.workspace_bytes==4*(14*p+6*z.groups+8),"Bounded workspace accounting");}
    const auto z=nc::sizes({11,12});nc::Options o{{20,18,4.8f,5.2f}};nc::validate_options(o,z);
    for(auto m:{nc::Mode::PriorMap,nc::Mode::PriorDepth,nc::Mode::Flatten,nc::Mode(99)}){auto bad=o;bad.mode=m;refused([&]{nc::validate_options(bad,z);},"Other modes refuse");}
    for(unsigned type=0;type<3;++type){auto bad=o;if(type==0)bad.depth_kind=nc::DepthKind::ExpectedCameraZ;if(type==1)bad.normal_space=nc::NormalSpace::World;if(type==2)bad.alpha_kind=nc::AlphaKind::RemainingTransmittance;refused([&]{nc::validate_options(bad,z);},"Wrong semantic declaration");}
    for(float bad:{0.f,-1.f,std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()})for(unsigned axis=0;axis<2;++axis){auto q=o;(axis?q.camera.fy:q.camera.fx)=bad;refused([&]{nc::validate_options(q,z);},"Focal refusal");}
    for(float bad:{-1.f,std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()}){auto q=o;q.weight=bad;refused([&]{nc::validate_options(q,z);},"Weight refusal");}
    o.max_workspace_bytes=z.workspace_bytes-1;refused([&]{nc::validate_options(o,z);},"Logical budget");o.max_workspace_bytes=z.workspace_bytes;nc::validate_options(o,z);
    require(nc::start_iteration(30000)==6000&&!nc::scheduled(true,5999,30000)&&nc::scheduled(true,6000,30000)&&!nc::scheduled(false,6000,30000),"Pinned schedule");refused([&]{nc::scheduled(true,-1,30000);},"Negative iteration");
    auto f=fixture(10,10,true,true);auto r=reference(f);
    require(r.diag[0]==1&&r.diag[1]==16&&r.diag[2]==64,"Inclusive count/weight thresholds, 8x8 centers");near(r.loss,f.weight,"Known flat orthogonal objective",1e-12,0);
    for(size_t i=0;i<100;++i){const size_t x=i%10,y=i/10;const bool interior=x&&y&&x<9&&y<9;near(r.gn[200+i],interior?double(f.weight)/64:0,"Camera-facing sign known adjoint",1e-12,0);}
    require(std::abs(r.gd[10])>1e-6&&r.gn[10]==0,"Border receives depth gradient but contributes no normal loss");
    f.w[11]=std::nextafter(.5f,0.f);r=reference(f);require(r.diag[0]==0&&r.diag[1]<16&&float(r.diag[1])==16,"Double gate before Float32 rounding");
    f=fixture(9,10,false,true);require(reference(f).diag[0]==0&&reference(f).diag[2]==56,"Too few centers");
    f=fixture(10,10,false,true);f.n.assign(300,0);for(size_t i=0;i<100;++i)f.n[200+i]=-1;
    near(reference(f).loss,0,"Aligned front plane",1e-12,0);for(size_t i=0;i<100;++i)f.n[200+i]=1;near(reference(f).loss,2*f.weight,"Signed antiparallel, no abs/clamp",1e-12,0);
    f=fixture(11,12,true,true);const size_t center=5*12+5;
    for(unsigned kind=0;kind<4;++kind)for(float bad:{std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity(),-std::numeric_limits<float>::infinity()}){
        auto broken=f;(kind==0?broken.n:kind==1?broken.d:kind==2?broken.a:broken.w)[center]=bad;
        require(reference(broken).diag[2]==(kind==1||kind==2?85:89),"Source invalid center vs four-neighbor skips");}
    for(float bad:{-.1f,0.f,std::nextafter(.5f,0.f)}){auto q=f;q.a[center]=bad;require(reference(q).diag[2]==85,"Alpha floor, center and neighbors");}
    for(float bad:{-1.f,0.f}){auto q=f;q.d[center]=bad;require(reference(q).diag[2]==85,"Nonpositive expected depth");}
    for(float bad:{0.f,-1.f,std::numeric_limits<float>::denorm_min()}){auto q=f;q.w[center]=bad;require(reference(q).diag[2]==89,"Zero/negative/subnormal ROI skip count");}
    f=fixture(11,12,true);f.w[center]=0;r=reference(f);require(r.gn[center]==0&&std::abs(r.gd[center])>0,"ROI excludes a center, not neighbor geometry or receiving gradients");
    f=fixture(11,12,false,true);for(size_t i=0;i<132;++i)f.n[i]=.1f;require(reference(f).diag[2]==90,"Render norm equality");f.n[center]=std::nextafter(.1f,0.f);require(reference(f).diag[2]==89,"Render norm below threshold");
    f=fixture(11,12,false,true);f.d.assign(132,10);f.d[center]=10.5f;require(reference(f).diag[2]==90,"5 percent jump equality accepted");f.d[center]=std::nextafter(10.5f,11.f);require(reference(f).diag[2]==86,"Greater than 5 percent rejects four neighboring centers");
    f=fixture(11,12,false,true);f.d.assign(132,.5e-6f);require(reference(f).diag[2]==0,"Cross norm floor at tiny positive expected depth");
    f.camera={1,1,0,0};require(reference(f).diag[2]==90,"Expected depth equality with nondegenerate rays");f.d[center]=std::nextafter(.5e-6f,0.f);require(reference(f).diag[2]==85,"Expected depth below threshold");
    for(bool roi:{false,true}){
        f=fixture(11,12,roi);r=reference(f);const auto frozen=freeze(f);State v(f);const Real h=1e-5L;
        for(unsigned kind=0;kind<3;++kind){auto& values=kind==0?v.n:kind==1?v.d:v.a;const auto& grad=kind==0?r.gn:kind==1?r.gd:r.ga;
            for(size_t i=0;i<values.size();++i){const auto old=values[i];values[i]=old+h;const Real plus=objective(f,v,frozen);values[i]=old-h;const Real minus=objective(f,v,frozen);values[i]=old;
                near(double((plus-minus)/(2*h)),grad[i],"Independent detached objective FD, channel "+std::to_string(kind),3e-9,3e-5);}}
        for(size_t i=0;i<f.a.size();++i){near(r.ga[i],-double(f.d[i])/f.a[i]*r.gd[i],"Per-receiver alpha chain",1e-12,1e-9);
            Real tangent=0;for(size_t c=0;c<3;++c)tangent+=f.n[c*f.a.size()+i]*r.gn[c*f.a.size()+i];near(double(tangent),0,"Normal tangent projection",1e-12,0);}
        auto scaled=f;for(float& x:scaled.n)x*=2;auto sr=reference(scaled);near(sr.loss,r.loss,"Normal magnitude invariance",1e-12,0);for(size_t i=0;i<sr.gn.size();++i)near(2*sr.gn[i],r.gn[i],"Normal scale adjoint",1e-12,0);
        scaled=f;for(float& x:scaled.d)x*=2;sr=reference(scaled);near(sr.loss,r.loss,"Depth scale invariance",1e-12,0);for(size_t i=0;i<sr.gd.size();++i)near(2*sr.gd[i],r.gd[i],"Depth scale adjoint",1e-12,0);
        auto plus=f,minus=f;plus.a[center]+=.0002f;minus.a[center]-=.0002f;
        const double full=(reference(plus).loss-reference(minus).loss)/(double(plus.a[center])-minus.a[center]);
        require(std::abs(full-r.ga[center])>1e-7,"Naive alpha FD includes deliberately detached weights/normalizer");
        auto camera=f;camera.camera={45,9,-2,20};require(std::abs(reference(camera).loss-r.loss)>1e-5,"Anisotropic/offcenter intrinsics load bearing");
    }
    // Validate the authored GPU FD fixture without initializing a device. Alpha
    // 1 and ROI .5 permit exact Float32 aw compensation on both perturbations.
    for(float delta:{-.0005f,.0005f}){const float a=1+delta,w=.5f/a;require(a*w==.5f,"GPU alpha FD fixture preserves detached aw exactly");}
    f=fixture(11,12,true,true);f.w.assign(132,std::numeric_limits<float>::min());require(reference(f).diag[2]==0,"Finite normal ROI times alpha can underflow and skip count");
    std::cout<<"PASS DepthConsistency independent CPU objective/FD/metadata: "<<checks<<" checks; no GPU initialized\n";
}

#ifndef NORMAL_CONSISTENCY_CPU_ONLY
bool bits_equal(const Values& a,const Values& b){if(a.size()!=b.size())return false;for(size_t i=0;i<a.size();++i)if(std::bit_cast<uint32_t>(a[i])!=std::bit_cast<uint32_t>(b[i]))return false;return true;}
struct Rig {
    Session& s;nc::Foundation& module;
    Buffer<float>& n=s.buffers["consistency_n"];Buffer<float>& d=s.buffers["consistency_d"];Buffer<float>& a=s.buffers["consistency_a"];Buffer<float>& w=s.buffers["consistency_w"];
    Buffer<float>& gn=s.buffers["consistency_gn"];Buffer<float>& gd=s.buffers["consistency_gd"];Buffer<float>& ga=s.buffers["consistency_ga"];
    Buffer<float>& loss=s.buffers["consistency_loss"];Buffer<float>& diag=s.buffers["consistency_diag"];
    Values sn,sd,sa;
    void upload(const Fixture& f,bool zero=false){
        s.upload(n,f.n);s.upload(d,f.d);s.upload(a,f.a);s.upload(w,f.w);
        sn=Values(f.n.size(),zero?0.f:.01f);sd=Values(f.a.size(),zero?0.f:-.02f);sa=Values(f.a.size(),zero?0.f:.03f);
        if(!zero){sn[0]=-0.f;sd[0]=-0.f;sa[0]=-0.f;}
        s.upload(gn,sn);s.upload(gd,sd);s.upload(ga,sa);s.upload(loss,Values{37});s.upload(diag,Values(5,41));
    }
    nc::Outputs out(){return {gn,gd,ga,loss,&diag};}
    void run(const Fixture& f){const mask::Plane roi{w,{f.shape.height,f.shape.width}};
        module.evaluate({{n,f.shape},{d,{f.shape.height,f.shape.width}},{a,{f.shape.height,f.shape.width}},f.roi?&roi:nullptr},{f.camera,f.weight},out());}
    void unchanged(){require(bits_equal(s.read(gn),sn)&&bits_equal(s.read(gd),sd)&&bits_equal(s.read(ga),sa),"Refusal mutated a gradient seed");require(s.read(loss)==Values{37}&&s.read(diag)==Values(5,41),"Refusal mutated scalar/diagnostics");}
};
void compare(Rig& r,const Fixture& f){
    static size_t case_number=0;
    std::cout<<"DepthConsistency case "<<++case_number<<" "<<f.shape.height<<'x'<<f.shape.width
             <<" roi="<<f.roi<<" weight="<<f.weight<<" firstDepth="<<f.d.front()
             <<" intrinsics="<<f.camera.fx<<','<<f.camera.fy<<','<<f.camera.cx<<','<<f.camera.cy<<'\n';
    r.upload(f);r.run(f);const auto want=reference(f);const auto gn=r.s.read(r.gn),gd=r.s.read(r.gd),ga=r.s.read(r.ga),diag=r.s.read(r.diag);
    near(r.s.read(r.loss)[0],want.loss,"GPU scalar",3e-6,1e-4);
    for(size_t i=0;i<5;++i)near(diag[i],want.diag[i],"GPU diagnostics",4e-6,1e-5);
    for(size_t i=0;i<gn.size();++i)near(gn[i],r.sn[i]+want.gn[i],"GPU normal additive adjoint",3e-7,6e-5);
    for(size_t i=0;i<gd.size();++i){near(gd[i],r.sd[i]+want.gd[i],"GPU accumulated-depth adjoint["+std::to_string(i)+"]",5e-7,1e-4);near(ga[i],r.sa[i]+want.ga[i],"GPU neighbor-alpha adjoint["+std::to_string(i)+"]",1e-6,1e-4);}
    require(std::bit_cast<uint32_t>(gn[0])==0x80000000u&&std::bit_cast<uint32_t>(gd[0])==0x80000000u&&std::bit_cast<uint32_t>(ga[0])==0x80000000u,"Inactive corner preserves raw negative-zero seeds");
    require(bits_equal(r.s.read(r.n),f.n)&&bits_equal(r.s.read(r.d),f.d)&&bits_equal(r.s.read(r.a),f.a)&&bits_equal(r.s.read(r.w),f.w),"Inputs unchanged bitwise");
    if(want.diag[0]==0||f.weight==0)require(bits_equal(gn,r.sn)&&bits_equal(gd,r.sd)&&bits_equal(ga,r.sa),"Invalid/zero-weight preserves ALL seed bits");
    r.run(f);const auto twice_n=r.s.read(r.gn),twice_d=r.s.read(r.gd),twice_a=r.s.read(r.ga);
    for(size_t i=0;i<gn.size();++i)near(twice_n[i],r.sn[i]+2*want.gn[i],"Repeated normal addition",6e-7,1e-4);
    for(size_t i=0;i<gd.size();++i){near(twice_d[i],r.sd[i]+2*want.gd[i],"Repeated depth addition",1e-6,2e-4);near(twice_a[i],r.sa[i]+2*want.ga[i],"Repeated alpha addition",2e-6,2e-4);}
}
void gpu_cases(Rig& r){
    for(auto hw:{std::pair{1u,1u},{3u,3u},{9u,10u},{10u,10u},{11u,12u},{17u,19u},{513u,513u}})for(bool roi:{false,true})compare(r,fixture(hw.first,hw.second,roi));
    auto f=fixture(10,10,true,true);compare(r,f);require(r.s.read(r.diag)[0]==1&&r.s.read(r.diag)[1]==16,"GPU exact64/16 inclusive");
    f.w[11]=std::nextafter(.5f,0.f);compare(r,f);require(r.s.read(r.diag)[0]==0&&r.s.read(r.diag)[1]==16,"GPU double gate before rounded diagnostic");
    f=fixture();f.weight=0;compare(r,f);f=fixture();f.camera={45,9,-2,20};compare(r,f);
    f=fixture(11,12,false,true);f.n.assign(3*132,0);for(size_t i=0;i<132;++i)f.n[2*132+i]=-1;compare(r,f);for(size_t i=0;i<132;++i)f.n[2*132+i]=1;compare(r,f);
    const size_t at=65;
    for(unsigned field=0;field<4;++field)for(float bad:{std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity(),-std::numeric_limits<float>::infinity()}){
        f=fixture(11,12,true,true);(field==0?f.n:field==1?f.d:field==2?f.a:f.w)[at]=bad;compare(r,f);
        require(r.s.read(r.diag)[2]==(field==1||field==2?85:89),"GPU nonfinite invalid sample/neighbor count");}
    f=fixture(11,12,true);f.w[at]=0;compare(r,f);
    for(float roi:{0.f,-1.f,std::numeric_limits<float>::denorm_min()}){f=fixture(11,12,true);f.w.assign(132,roi);compare(r,f);}
    f=fixture(11,12,true,true);f.w.assign(132,std::numeric_limits<float>::min());compare(r,f);require(r.s.read(r.diag)[2]==0,"Effective-alpha underflow skips count");
    f=fixture(11,12,false,true);for(size_t i=0;i<132;++i)f.n[i]=.1f;compare(r,f);f.n[at]=std::nextafter(.1f,0.f);compare(r,f);
    f=fixture(11,12,false,true);f.d.assign(132,10);f.d[at]=10.5f;compare(r,f);f.d[at]=std::nextafter(10.5f,11.f);compare(r,f);
    for(float d:{-1.f,0.f,std::nextafter(.5e-6f,0.f)}){f=fixture(11,12,false,true);f.d[at]=d;compare(r,f);}
    for(float a:{0.f,std::nextafter(.5f,0.f)}){f=fixture(11,12,false,true);f.a[at]=a;compare(r,f);}
    f=fixture(11,12,false,true);f.d.assign(132,.5e-6f);compare(r,f);f.camera={1,1,0,0};compare(r,f);
    f=fixture();r.upload(f);r.module.evaluate({{r.n,f.shape},{r.d,{11,12}},{r.a,{11,12}}},{f.camera},{r.gn,r.gd,r.ga,r.loss});require(r.s.read(r.diag)==Values(5,41),"Omitted diagnostics untouched");
    // GPU scalar finite differences for all three variables. Alpha perturbations
    // adjust ONLY test ROI to keep each Float32 aw fixed, respecting stop-gradient.
    f=fixture(11,12,true);
    for(size_t i=0;i<f.a.size();++i){f.d[i]/=f.a[i];f.a[i]=1;f.w[i]=.5f;}
    r.upload(f,true);r.run(f);const auto base_n=r.s.read(r.gn),base_d=r.s.read(r.gd),base_a=r.s.read(r.ga);
    for(unsigned kind=0;kind<3;++kind)for(size_t i:{size_t{12},size_t{65},size_t{90}}){
        auto plus=f,minus=f;auto& p=kind==0?plus.n:kind==1?plus.d:plus.a;auto& m=kind==0?minus.n:kind==1?minus.d:minus.a;
        p[i]+=.0005f;m[i]-=.0005f;
        if(kind==2){const float aw=f.a[i]*f.w[i];plus.w[i]=aw/plus.a[i];minus.w[i]=aw/minus.a[i];
            require(plus.a[i]*plus.w[i]==aw&&minus.a[i]*minus.w[i]==aw,"GPU alpha FD must preserve detached Float32 weights");}
        r.upload(plus,true);r.run(plus);const float lp=r.s.read(r.loss)[0];r.upload(minus,true);r.run(minus);const float lm=r.s.read(r.loss)[0];
        const auto& g=kind==0?base_n:kind==1?base_d:base_a;
        near((lp-lm)/(double(p[i])-m[i]),g[i],"GPU scalar detached FD",8e-6,2e-2);
    }
}
struct Restore {Buffer<float>& b;decltype(Buffer<float>{}.deviceBuffer) saved;explicit Restore(Buffer<float>& v):b(v),saved(v.deviceBuffer){}~Restore(){b.deviceBuffer=saved;}};
void gpu_refusals(Rig& r){
    const auto f=fixture(11,12,true);r.upload(f);const mask::Plane roi{r.w,{11,12}};
    const nc::Inputs in{{r.n,f.shape},{r.d,{11,12}},{r.a,{11,12}},&roi};const nc::Options opt{f.camera,f.weight};
    auto run=[&]{r.module.evaluate(in,opt,r.out());};
    for(auto mode:{nc::Mode::PriorMap,nc::Mode::PriorDepth,nc::Mode::Flatten,nc::Mode(99)}){auto o=opt;o.mode=mode;refused([&]{r.module.evaluate(in,o,r.out());},"Unsupported mode");r.unchanged();}
    for(unsigned fault=0;fault<10;++fault){auto o=opt;
        if(fault==0)o.depth_kind=nc::DepthKind::ExpectedCameraZ;if(fault==1)o.normal_space=nc::NormalSpace::World;if(fault==2)o.alpha_kind=nc::AlphaKind::RemainingTransmittance;
        if(fault==3)o.camera.fx=0;if(fault==4)o.camera.fy=-1;if(fault==5)o.camera.cx=std::numeric_limits<float>::quiet_NaN();if(fault==6)o.camera.cy=std::numeric_limits<float>::infinity();
        if(fault==7)o.weight=-1;if(fault==8)o.weight=std::numeric_limits<float>::infinity();if(fault==9)o.max_workspace_bytes=nc::sizes(f.shape).workspace_bytes-1;
        refused([&]{r.module.evaluate(in,o,r.out());},"Options/budget refusal");r.unchanged();}
    for(unsigned fault=0;fault<9;++fault){auto x=in;
        if(fault==0)x.normal.layout=masked_photometric::Layout::HWC;if(fault==1)x.normal.shape.channels=4;if(fault==2)x.normal.shape.batch=2;if(fault==3)x.normal.shape.width=0;
        if(fault==4)x.normal.dtype=mask::DType::UInt8;if(fault==5)x.depth.shape={12,11};if(fault==6)x.depth.dtype=mask::DType::UInt8;if(fault==7)x.alpha.shape={12,11};if(fault==8)x.alpha.dtype=mask::DType::Bool;
        refused([&]{r.module.evaluate(x,opt,r.out());},"Layout/shape/dtype refusal");r.unchanged();}
    for(auto* b:{&r.n,&r.d,&r.a,&r.w,&r.gn,&r.gd,&r.ga,&r.loss,&r.diag})for(unsigned fault=0;fault<6;++fault){
        {Restore saved(*b);auto& v=b->deviceBuffer;if(fault==0)v.size-=1;if(fault==1)v.size+=4;if(fault==2)v.capacity=1;if(fault==3)v.offset=1;if(fault==4)v.allocSize=1;if(fault==5)v.buffer=VK_NULL_HANDLE;refused(run,"Exact descriptor/backing bounds refusal");}r.unchanged();}
    for(auto* output:{&r.gd,&r.ga})for(auto* source:{&r.d,&r.a,&r.w}){{Restore saved(*output);output->deviceBuffer=source->deviceBuffer;refused(run,"Input/output alias refusal");}r.unchanged();}
    {Restore saved(r.gn);r.gn.deviceBuffer=r.n.deviceBuffer;refused(run,"Normal alias refusal");}r.unchanged();
    {Restore saved(r.gd);r.gd.deviceBuffer=r.ga.deviceBuffer;refused(run,"Output/output alias refusal");}r.unchanged();
    {DeviceGuard batch(&r.s.pipeline);refused(run,"Nested batch refusal");}r.unchanged();
    for(bool partial:{false,true}){const auto before=r.s.pipeline.getCurrentAllocSize();r.s.pipeline.setAllocationLimit(before+(partial?f.n.size()*4:0));
        refused(run,"Physical budget failure and partial allocation rollback");r.s.pipeline.setAllocationLimit(448u*1024*1024);r.unchanged();require(r.s.pipeline.getCurrentAllocSize()==before,"Private allocations freed after budget failure");}
    for(unsigned field=0;field<4;++field){r.upload(f);auto q=f;
        if(field==0){q.n[65]=std::numeric_limits<float>::max();r.s.upload(r.n,q.n);}
        if(field==1){q.d[65]=std::numeric_limits<float>::max();q.a[65]=.5f;r.s.upload(r.d,q.d);r.s.upload(r.a,q.a);}
        if(field==2){q.a.assign(132,2);q.d.assign(132,4);q.w.assign(132,std::numeric_limits<float>::max());r.s.upload(r.a,q.a);r.s.upload(r.d,q.d);r.s.upload(r.w,q.w);}
        if(field==3){auto o=opt;o.camera.fx=std::numeric_limits<float>::denorm_min();refused([&]{r.module.evaluate(in,o,r.out());},"Camera arithmetic overflow");r.unchanged();continue;}
        refused(run,"Finite arithmetic overflow refuses privately");r.unchanged();}
    for(unsigned channel=0;channel<3;++channel)for(float bad:{std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity()}){
        r.upload(f);auto& seed=channel==0?r.sn:channel==1?r.sd:r.sa;seed[0]=bad;r.s.upload(channel==0?r.gn:channel==1?r.gd:r.ga,seed);
        refused(run,"Nonfinite seed refuses, even inactive corner");r.unchanged();}
    auto antiparallel=fixture(11,12,true,true);antiparallel.n.assign(396,0);for(size_t i=0;i<132;++i)antiparallel.n[264+i]=1;
    r.upload(antiparallel);auto overflow=opt;overflow.weight=std::numeric_limits<float>::max();refused([&]{r.module.evaluate(in,overflow,r.out());},"Final scalar arithmetic overflow");r.unchanged();
    auto orthogonal=fixture(11,12,true,true);r.upload(orthogonal);r.sn[264+65]=std::numeric_limits<float>::max();r.s.upload(r.gn,r.sn);
    refused([&]{r.module.evaluate(in,overflow,r.out());},"Finite seed plus gradient overflow");r.unchanged();
    compare(r,f);
}
void gpu_views(Rig& r){
    const auto f=fixture();r.upload(f);const size_t count=f.n.size();VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(r.s.context.physical,&props);
    const size_t align=std::max<size_t>(4,props.limits.minStorageBufferOffsetAlignment)/4,prefix=((count+align-1)/align)*align;
    auto& owner=r.s.buffers["consistency_view_owner"];Values initial(prefix+count+7,79);for(size_t i=0;i<count;++i)initial[prefix+i]=r.sn[i];r.s.upload(owner,initial);
    Buffer<float> view;view.deviceBuffer=owner.deviceBuffer;view.deviceBuffer.offset=prefix*4;view.deviceBuffer.size=view.deviceBuffer.capacity=count*4;
    const nc::Inputs in{{r.n,f.shape},{r.d,{11,12}},{r.a,{11,12}}};r.module.evaluate(in,{f.camera},{view,r.gd,r.ga,r.loss});auto got=r.s.read(owner);auto want=reference(f);
    for(size_t i=0;i<got.size();++i){if(i>=prefix&&i<prefix+count)near(got[i],initial[i]+want.gn[i-prefix],"Aligned output view");else require(got[i]==79,"View canaries unchanged");}
    Buffer<float> source;source.deviceBuffer=owner.deviceBuffer;source.deviceBuffer.size=source.deviceBuffer.capacity=count*4;
    refused([&]{r.module.evaluate({{source,f.shape},{r.d,{11,12}},{r.a,{11,12}}},{f.camera},{view,r.gd,r.ga,r.loss});},"Disjoint same-VkBuffer views refuse");require(bits_equal(got,r.s.read(owner)),"Alias refusal preserves view owner");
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
    s.pipeline.kernel("normal_consistency_probe",directory/"normal_consistency_probe.spv",2);
    const std::array<uint32_t,10> push{uint32_t(expected.size()),0,0,0,0,0,0,0,0,0};
    {DeviceGuard batch(&s.pipeline);s.pipeline.dispatch("normal_consistency_probe",{{expected.size(),256}},push.data(),sizeof(push),{{input.deviceBuffer,Access::ComputeRead},{output.deviceBuffer,Access::ComputeWrite}});}
    const auto got=s.read(output);for(size_t i=0;i<expected.size();++i){uint64_t v=std::bit_cast<uint32_t>(got[2*i])|(uint64_t(std::bit_cast<uint32_t>(got[2*i+1]))<<32);require(v==expected[i],"GPU software binary64 exact bits");}
}
#endif
}
int main(int argc,char** argv){
    try{
        bool cpu=false;std::filesystem::path shaders;
        for(int i=1;i<argc;++i){std::string_view arg=argv[i];if(arg=="--cpu-only")cpu=true;else if(arg=="--shader-dir"&&i+1<argc)shaders=argv[++i];else throw std::invalid_argument("Usage: --cpu-only OR --shader-dir <staged SPIR-V directory>");}
        cpu_checks();
#ifndef NORMAL_CONSISTENCY_CPU_ONLY
        if(cpu)return 0;
        if(shaders.empty())throw std::invalid_argument("GPU mode requires explicit --shader-dir");
        Session session(lfs::mac_preview::find_shaders({}),512u*1024*1024);nc::Foundation module(session,shaders);Rig r{session,module};
        collect_numeric_failures=true;
        gpu_soft64(session,shaders);gpu_cases(r);gpu_refusals(r);gpu_views(r);
        std::cout<<(numeric_failures?"FAIL":"PASS")<<" DepthConsistency GPU mode: "<<checks<<" total checks, "
                 <<numeric_failures<<" numerical failures on "<<session.device_name()<<'\n';
        std::cout<<"CUDA atomic/FMA equivalence and renderer/CLI integration remain unverified.\n";
        if(numeric_failures)return 1;
#else
        (void)cpu;(void)shaders;
#endif
        return 0;
    }catch(const std::exception& e){std::cerr<<"FAIL DepthConsistency: "<<e.what()<<'\n';return 1;}
}
