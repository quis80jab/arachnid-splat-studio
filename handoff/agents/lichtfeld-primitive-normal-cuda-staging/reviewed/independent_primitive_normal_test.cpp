/* SPDX-License-Identifier: GPL-3.0-or-later */
// TEST ONLY: geometric Rodrigues rotation and independent forward-mode AD.
// No production CPU fallback; GPU tests are only run by an explicit native invocation.
#include "primitive_normal.hpp"
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <string_view>
#include <vector>
#ifdef PRIMITIVE_NORMAL_PINNED_HOST
#include "pinned_primitive_normal_probe.hpp"
#endif

namespace {
using namespace lfs::training::vulkan;
namespace pn = lfs::training::vulkan::primitive_normal;
using Real = long double;
using Values = std::vector<float>;
template<class T> using V3 = std::array<T,3>;
template<class T> using V4 = std::array<T,4>;
size_t checks=0, numeric_failures=0;
void require(bool ok,const std::string& why) { ++checks; if(!ok) throw std::runtime_error(why); }
void near(Real a,Real b,const std::string& why,Real atol=3e-6L,Real rtol=3e-5L) {
    ++checks;
    if(std::isfinite(a)&&std::isfinite(b)&&std::abs(a-b)<=atol+rtol*std::abs(b)) return;
    if(++numeric_failures<=16) std::cerr<<"NUMERIC FAIL "<<why<<" got="<<double(a)<<" want="<<double(b)<<'\n';
}
template<class F> void refused(F&& f,const char* why) {
    bool failed=false; try{f();}catch(const std::exception&){failed=true;} require(failed,why);
}
struct Dual {
    Real value=0; V4<Real> derivative{};
    Dual()=default;
    Dual(Real v):value(v){}
};
Dual operator+(Dual a,Dual b) { Dual r(a.value+b.value); for(size_t i=0;i<4;++i)r.derivative[i]=a.derivative[i]+b.derivative[i];return r; }
Dual operator-(Dual a,Dual b) { Dual r(a.value-b.value); for(size_t i=0;i<4;++i)r.derivative[i]=a.derivative[i]-b.derivative[i];return r; }
Dual operator*(Dual a,Dual b) { Dual r(a.value*b.value); for(size_t i=0;i<4;++i)r.derivative[i]=a.derivative[i]*b.value+a.value*b.derivative[i];return r; }
Dual operator/(Dual a,Dual b) { Dual r(a.value/b.value); for(size_t i=0;i<4;++i)r.derivative[i]=(a.derivative[i]*b.value-a.value*b.derivative[i])/(b.value*b.value);return r; }
template<class T> V3<T> cross(V3<T> a,V3<T> b) { return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}; }
template<class T> T dot(V3<T> a,V3<T> b) { T v{};for(size_t i=0;i<3;++i)v=v+a[i]*b[i];return v; }
template<class T> T norm2(V4<T> q) { T sum{};for(auto x:q)sum=sum+x*x;return sum; }
// Rodrigues form, independent of the shader/source's nine quaternion terms.
template<class T> std::array<V3<T>,3> columns(V4<T> q,T denominator) {
    const V3<T> u{q[1],q[2],q[3]}; std::array<V3<T>,3> out;
    for(size_t j=0;j<3;++j) {
        V3<T> e{}; e[j]=T(1);const auto t=cross(u,e),a=cross(u,t);
        for(size_t c=0;c<3;++c)out[j][c]=e[c]+T(2)*(a[c]+q[0]*t[c])/denominator;
    }
    return out;
}
struct Row {
    V3<float> scales{-2,-1,0}; V4<float> q{1,.2f,-.3f,.1f};
    V3<float> mean{-2,.7f,3}, grad{.3f,-.2f,.4f};
    std::array<float,9> other{};
    uint64_t tiles=1;
};
struct Fixture {
    std::vector<Row> rows;
    std::array<float,12> camera{1,0,0,0,0,1,0,0,0,0,1,0};
    V3<float> center{};
};
Fixture fixture(size_t n=1) {
    Fixture f;
    for(size_t i=0;i<n;++i) {
        Row r;std::rotate(r.scales.begin(),r.scales.begin()+i%3,r.scales.end());
        r.q[1]+=.01f*float(i%7);r.q[2]-=.03f*float(i%5);r.mean[0]+=.012f*float(i%11);
        r.grad[1]+=.01f*float(i%13);
        for(size_t c=0;c<9;++c)r.other[c]=.01f*float(int((c+3*i)%11)-5);
        if(i%7==6)r.tiles=0;
        f.rows.push_back(r);
    }
    return f;
}
size_t selected_axis(const Row& r) {
    // Selection is on rounded ACTIVATED variances. Host exp is not a CUDA
    // expf oracle; known equal/cap/rounded-to-one fixtures separately fix ties.
    std::array<float,3> variance;
    for(size_t c=0;c<3;++c)variance[c]=std::exp(2.f*std::min(r.scales[c],20.f));
    return size_t(std::min_element(variance.begin(),variance.end())-variance.begin());
}
V3<Real> view(const Fixture& f,const Row& r) { return {Real(r.mean[0])-f.center[0],Real(r.mean[1])-f.center[1],Real(r.mean[2])-f.center[2]}; }
V4<Real> quaternion(const Row& r) {return {r.q[0],r.q[1],r.q[2],r.q[3]};}
struct Frozen { size_t axis; Real sign; Real offset; };
Frozen freeze(const Fixture& f,const Row& r,bool backward) {
    const auto q=quaternion(r);const Real n=norm2(q),D=std::max(n,Real(backward?1e-7f:1e-8f));
    const size_t k=selected_axis(r);const auto R=columns(q,D);
    return {k,dot(R[k],view(f,r))>0?-1.L:1.L,D-n};
}
template<class T> T objective(const Fixture& f,const Row& r,V4<T> q,Frozen frozen,bool combined) {
    const auto R=columns(q,norm2(q)+T(frozen.offset));T value{};
    for(size_t j=0;j<3;++j)for(size_t c=0;c<3;++c) {
        Real M=combined?r.other[3*c+j]:0;
        if(j==frozen.axis) {
            Real world=0;for(size_t a=0;a<3;++a)world+=Real(f.camera[4*a+c])*r.grad[a];
            M+=frozen.sign*world;
        }
        value=value+T(M)*R[j][c];
    }
    return value;
}
V3<Real> forward_reference(const Fixture& f,const Row& r) {
    auto q=quaternion(r);const auto frozen=freeze(f,r,false);auto axis=columns(q,norm2(q)+frozen.offset)[frozen.axis];
    V3<Real> normal{};
    for(size_t a=0;a<3;++a)for(size_t c=0;c<3;++c)normal[a]+=Real(f.camera[4*a+c])*frozen.sign*axis[c];
    return normal;
}
V4<Real> backward_reference(const Fixture& f,const Row& r,bool combined,bool clamp=true) {
    V4<Dual> q;
    for(size_t c=0;c<4;++c){q[c]=Dual(r.q[c]);q[c].derivative[c]=1;}
    auto d=objective(f,r,q,freeze(f,r,true),combined).derivative;
    if(combined&&clamp)for(auto& x:d)x=std::clamp(x,Real(-1e4),Real(1e4));
    return d;
}
float source_norm2(const Row& r) { return ((r.q[0]*r.q[0]+r.q[1]*r.q[1])+r.q[2]*r.q[2])+r.q[3]*r.q[3]; }
std::vector<std::pair<V3<float>,size_t>> tie_cases() {
    return {{{-2,-1,0},0},{{0,-2,-1},1},{{-1,0,-2},2},{{-1,-1,0},0},{{-1,0,-1},0},{{0,-1,-1},1},
        {{0,0,0},0},{{22,21,23},0},{{20,21,22},0},
        {{std::numeric_limits<float>::min(),0,std::numeric_limits<float>::min()},0},
        {{0,std::nextafter(-1.f,-2.f),-1},1},{{0,-1,std::nextafter(-1.f,-2.f)},2}};
}
void cpu_checks() {
    for(size_t n:{size_t{0},size_t(-1),size_t(std::numeric_limits<int32_t>::max())/9+1})refused([&]{pn::sizes({n});},"Metadata N overflow/zero refusal");
    const size_t bound=size_t(std::numeric_limits<int32_t>::max())/9;
    require(pn::sizes({bound}).n9==9*bound,"Bounded nine-word matrix indexing");
    for(unsigned fault=0;fault<10;++fault) {
        pn::Description d{1};
        if(fault==0)d.layout=pn::Layout::ChannelMajor;if(fault==1)d.layout=pn::Layout::Strided;
        if(fault==2)d.quaternion_order=pn::QuaternionOrder::XYZW;if(fault==3)d.scale_space=pn::ScaleSpace::ActivatedScale;
        if(fault==4)d.scale_space=pn::ScaleSpace::Variance;if(fault==5)d.camera_kind=pn::CameraKind::CameraToWorld;
        if(fault==6)d.camera_kind=pn::CameraKind::ColumnMajor;if(fault==7)d.visibility=pn::VisibilityKind::BooleanMask;
        if(fault==8)d.visibility=pn::VisibilityKind::AssumeVisible;if(fault==9)d.layout=pn::Layout(99);
        refused([&]{pn::sizes(d);},"Explicit unsupported conventions");
    }
    for(size_t n:{1u,255u,256u,257u,262145u}) {
        const auto z=pn::sizes({n});require(z.n3==3*n&&z.n4==4*n&&z.n9==9*n&&z.tiles==2*n&&
            z.forward_bytes==4*(3*n+1)&&z.backward_bytes==4*(4*n+2)&&z.groups==std::min((n+255)/256,size_t{1024}),"Exact sizes/workspace/dispatch");
        refused([&]{pn::validate_budget(z.forward_bytes,{z.forward_bytes-1});},"Forward logical budget");
        refused([&]{pn::validate_budget(z.backward_bytes,{z.backward_bytes-1});},"Backward logical budget");
    }
    pn::validate_mode(pn::AdjointMode::AccumulateNormalUnclamped,false);pn::validate_mode(pn::AdjointMode::CombineMatrixThenClamp,true);
    for(auto mode:{pn::AdjointMode::AccumulateNormalUnclamped,pn::AdjointMode::CombineMatrixThenClamp,pn::AdjointMode::ClampNormalThenAdd,pn::AdjointMode(99)})
        for(bool matrix:{false,true})if(!((mode==pn::AdjointMode::AccumulateNormalUnclamped&&!matrix)||(mode==pn::AdjointMode::CombineMatrixThenClamp&&matrix)))
            refused([&]{pn::validate_mode(mode,matrix);},"No inferred or separately-clamped covariance combination");
    auto f=fixture();auto& r=f.rows[0];r.q={1,0,0,0};r.mean={0,0,0};
    for(const auto& [scales,k]:tie_cases()) {
        r.scales=scales;require(selected_axis(r)==k,"Known capped/activated variance tie");const auto normal=forward_reference(f,r);
        for(size_t c=0;c<3;++c)near(normal[c],c==k?1:0,"Identity quaternion selected rotation column",0,0);
    }
    r.scales={0,1,2};r.mean={1,0,0};near(forward_reference(f,r)[0],-1,"Facing positive flips",0,0);
    r.mean={-1,0,0};near(forward_reference(f,r)[0],1,"Facing negative preserves",0,0);
    r.mean={0,0,0};near(forward_reference(f,r)[0],1,"Zero facing does NOT flip",0,0);
    r.mean={-0.f,0,0};near(forward_reference(f,r)[0],1,"Signed zero facing does not flip",0,0);
    r.mean={std::numeric_limits<float>::min(),0,0};near(forward_reference(f,r)[0],-1,"Small positive NORMAL facing flips",0,0);
    // Smooth FD includes covariance matrix adjoints and a rotated camera.
    for(size_t count:{1u,7u,23u}) {
        f=fixture(count);f.camera={0,-1,0,7,1,0,0,-9,0,0,1,3};f.center={.2f,-.3f,.1f};
        for(auto& row:f.rows)for(bool combined:{false,true}) {
            const auto expected=backward_reference(f,row,combined,false);auto q=quaternion(row);const auto frozen=freeze(f,row,true);
            for(size_t c=0;c<4;++c) {
                const Real old=q[c],h=1e-5L;q[c]=old+h;const Real plus=objective(f,row,q,frozen,combined);
                q[c]=old-h;const Real minus=objective(f,row,q,frozen,combined);q[c]=old;
                near((plus-minus)/(2*h),expected[c],"Smooth quaternion geometric FD",2e-9L,3e-7L);
            }
            near(dot(forward_reference(f,row),forward_reference(f,row)),1,"Rigid camera unit normal",2e-14L,0);
            Real tangent=0;for(size_t c=0;c<4;++c)tangent+=q[c]*expected[c];near(tangent,0,"Raw quaternion scale-invariant tangent adjoint",2e-15L,0);
            auto scaled=row;for(auto& v:scaled.q)v*=2;const auto twice=backward_reference(f,scaled,combined,false);
            for(size_t c=0;c<4;++c)near(2*twice[c],expected[c],"Non-unit quaternion raw normalization Jacobian",1e-14L,0);
            auto negative=row;for(auto& v:negative.q)v=-v;const auto reverse=backward_reference(f,negative,combined,false);
            const auto n=forward_reference(f,row),nn=forward_reference(f,negative);
            for(size_t c=0;c<3;++c)near(n[c],nn[c],"q and -q same forward normal",1e-14L,0);
            for(size_t c=0;c<4;++c)near(reverse[c],-expected[c],"q and -q opposite raw adjoint",1e-14L,0);
        }
    }
    // Pinned floor mismatch is preserved as a source algorithm, not fixed by AD.
    f=fixture();
    Row tiny;tiny.q={0,.0002f,0,0};tiny.scales={0,-1,1};tiny.mean={0,1,0};tiny.grad={1,0,1};
    require(source_norm2(tiny)>=1e-8f&&source_norm2(tiny)<1e-7f,"Source-reached forward/backward floor band");
    require(freeze(f,tiny,false).sign==1&&freeze(f,tiny,true).sign==-1,"Facing sign is recomputed from DIFFERENT backward rotation");
    const auto actual=backward_reference(f,tiny,false);V4<Dual> q;
    for(size_t c=0;c<4;++c){q[c]=Dual(tiny.q[c]);q[c].derivative[c]=1;}
    const auto forward_ad=objective(f,tiny,q,freeze(f,tiny,false),false).derivative;
    require(std::abs(actual[0]-forward_ad[0])>1000,"Backward is not forward FD in the floor band; no widened comparison");
    Row threshold;threshold.q={.0001f,0,0,0};require(source_norm2(threshold)<1e-8f,"Representable .0001 lies just below source gate");
    threshold.q[0]=std::nextafter(.0001f,1.f);require(source_norm2(threshold)>=1e-8f,"Next representable quaternion crosses gate");
    // Correct clamp position: combined dR -> Jacobian -> clamp, NOT clamp(normal) + covariance.
    Row saturation;saturation.q={1,0,0,0};saturation.scales={0,1,2};saturation.mean={-1,0,1};saturation.grad={0,10000,0};saturation.other[3]=-9000;
    const auto normal_only=backward_reference(f,saturation,false),combined=backward_reference(f,saturation,true);
    near(normal_only[3],20000,"Unclamped partial adjoint",0,0);near(combined[3],2000,"Matrix cancellation BEFORE clamp",0,0);
    saturation.other.fill(0);near(backward_reference(f,saturation,true)[3],10000,"Final source raw quaternion clamp",0,0);
    // Forward is a plain camera matrix transform: no extra renormalization.
    f=fixture();f.rows[0].q={1,0,0,0};f.rows[0].mean={-1,0,0};f.camera[0]=2;
    near(forward_reference(f,f.rows[0])[0],2,"Nonorthogonal matrix is not silently normalized",0,0);
    const auto n=forward_reference(f,f.rows[0]);f.camera[3]=999;f.camera[7]=-555;f.camera[11]=333;
    require(n==forward_reference(f,f.rows[0]),"Camera translation ignored in direction transform");
    // Position and raw scale affect only detached discrete choices on this direct path.
    auto moved=f.rows[0];moved.mean[0]-=1;require(n==forward_reference(f,moved),"Facing-fixed position has no direct normal derivative");
    moved.scales[0]-=.1f;require(n==forward_reference(f,moved),"Argmin-fixed raw scale has no direct normal derivative");
#ifdef PRIMITIVE_NORMAL_PINNED_HOST
    // The actual pinned scalar expressions are executed on CPU, independently
    // of the geometric AD oracle. This is NOT CUDA or renderer execution.
    for(size_t i=0;i<32;++i) {
        auto source=fixture(1+i);source.camera={0,-1,0,7,1,0,0,-9,0,0,1,3};
        for(const auto& row:source.rows) {
            if(!row.tiles)continue;
            const auto expected=forward_reference(source,row);
            const auto got=pinned_probe::forward(row.scales,row.q,row.mean,source.camera,source.center);
            for(size_t c=0;c<3;++c)near(got[c],expected[c],"Pinned HOST forward vs geometric reference");
            for(bool combined:{false,true}) {
                auto matrix=combined?row.other:std::array<float,9>{};
                auto value=pinned_probe::backward(row.scales,row.q,row.mean,source.camera,source.center,row.grad,matrix,combined);
                const auto want=backward_reference(source,row,combined);
                for(size_t c=0;c<4;++c)near(value[c],want[c],"Pinned HOST Jacobian vs independent AD");
            }
        }
    }
    for(const Row& row:{tiny,threshold,saturation}) {
        const auto got=pinned_probe::backward(row.scales,row.q,row.mean,f.camera,f.center,row.grad,row.other,true);
        const auto want=backward_reference(f,row,true);
        for(size_t c=0;c<4;++c)near(got[c],want[c],"Pinned HOST floor/threshold/clamp",.003L,3e-5L);
    }
    const auto zero=pinned_probe::forward({0,1,2},{0,0,0,0},{0,0,1},f.camera,f.center);
    require(zero==V3<float>{17,17,17},"Pinned HOST zero quaternion culls before writing a normal");
    auto ties=fixture();ties.rows[0].q={1,0,0,0};ties.rows[0].mean={0,0,0};
    for(const auto& [scales,k]:tie_cases()) {
        const auto got=pinned_probe::forward(scales,ties.rows[0].q,ties.rows[0].mean,ties.camera,ties.center);
        for(size_t c=0;c<3;++c)near(got[c],c==k?1:0,"Pinned HOST activated-variance ties",0,0);
    }
    for(float value:{std::nextafter(std::sqrt(1e-7f),0.f),std::sqrt(1e-7f),std::nextafter(std::sqrt(1e-7f),1.f)}) {
        auto boundary=tiny;boundary.q[1]=value;
        const auto got=pinned_probe::backward(boundary.scales,boundary.q,boundary.mean,ties.camera,ties.center,boundary.grad,boundary.other,false);
        const auto want=backward_reference(ties,boundary,false);
        for(size_t c=0;c<4;++c)near(got[c],want[c],"Pinned HOST backward floor neighbors",.003L,3e-5L);
    }
#endif
    std::cout<<(numeric_failures?"FAIL":"PASS")<<" primitive normal CPU geometric/FD/metadata";
#ifdef PRIMITIVE_NORMAL_PINNED_HOST
    std::cout<<" + pinned HOST source";
#endif
    std::cout<<": "<<checks<<" checks, numeric failures="<<numeric_failures<<"; no GPU initialized\n";
}

#ifndef PRIMITIVE_NORMAL_CPU_ONLY
bool bits_equal(const Values& a,const Values& b) {
    if(a.size()!=b.size())return false;
    for(size_t i=0;i<a.size();++i)if(std::bit_cast<uint32_t>(a[i])!=std::bit_cast<uint32_t>(b[i]))return false;return true;
}
struct Rig {
    Session& s;pn::Foundation& module;
    Buffer<float>& scale=s.buffers["pn_scale"];Buffer<float>& q=s.buffers["pn_q"];Buffer<float>& mean=s.buffers["pn_mean"];
    Buffer<float>& tiles=s.buffers["pn_tiles"];Buffer<float>& W=s.buffers["pn_W"];Buffer<float>& cam=s.buffers["pn_cam"];
    Buffer<float>& g=s.buffers["pn_g"];Buffer<float>& M=s.buffers["pn_M"];
    Buffer<float>& normal=s.buffers["pn_normal"];Buffer<float>& dq=s.buffers["pn_dq"];
    std::array<Values,8> inputs;Values ns,qs;size_t count=0;
    std::array<Buffer<float>*,8> buffers(){return {&scale,&q,&mean,&tiles,&W,&cam,&g,&M};}
    void upload(const Fixture& f,bool zero=false) {
        count=f.rows.size();for(auto& v:inputs)v.clear();
        for(const auto& row:f.rows) {
            inputs[0].insert(inputs[0].end(),row.scales.begin(),row.scales.end());inputs[1].insert(inputs[1].end(),row.q.begin(),row.q.end());
            inputs[2].insert(inputs[2].end(),row.mean.begin(),row.mean.end());
            inputs[3].push_back(std::bit_cast<float>(uint32_t(row.tiles)));inputs[3].push_back(std::bit_cast<float>(uint32_t(row.tiles>>32)));
            inputs[6].insert(inputs[6].end(),row.grad.begin(),row.grad.end());inputs[7].insert(inputs[7].end(),row.other.begin(),row.other.end());
        }
        inputs[4]=Values(f.camera.begin(),f.camera.end());inputs[5]=Values(f.center.begin(),f.center.end());
        const auto bs=buffers();for(size_t i=0;i<bs.size();++i)s.upload(*bs[i],inputs[i]);
        ns=Values(3*count,17);qs=Values(4*count,zero?0:.03f);if(!zero)qs[0]=-0.f;
        s.upload(normal,ns);s.upload(dq,qs);
    }
    pn::Inputs in(){return {scale,q,mean,tiles,W,cam,{count}};}
    void forward(){module.forward(in(),normal);}
    void backward(bool combined=false){module.backward(in(),g,combined?pn::AdjointMode::CombineMatrixThenClamp:pn::AdjointMode::AccumulateNormalUnclamped,dq,combined?&M:nullptr);}
    void unchanged() {
        require(bits_equal(s.read(normal),ns)&&bits_equal(s.read(dq),qs),"Refusal/skip preserves both output buffers");
        const auto bs=buffers();for(size_t i=0;i<bs.size();++i)require(bits_equal(s.read(*bs[i]),inputs[i]),"All original input bytes preserved");
    }
};
void compare(Rig& r,const Fixture& f,bool combined=false) {
    r.upload(f);const auto before=r.s.pipeline.getCurrentAllocSize();r.forward();r.backward(combined);
    const auto normal=r.s.read(r.normal),dq=r.s.read(r.dq);
    require(r.s.pipeline.getCurrentAllocSize()==before,"Success releases private allocations");
    for(size_t i=0;i<f.rows.size();++i) {
        if(!f.rows[i].tiles) {
            for(size_t c=0;c<3;++c)require(std::bit_cast<uint32_t>(normal[3*i+c])==std::bit_cast<uint32_t>(r.ns[3*i+c]),"Invisible forward untouched");
            for(size_t c=0;c<4;++c)require(std::bit_cast<uint32_t>(dq[4*i+c])==std::bit_cast<uint32_t>(r.qs[4*i+c]),"Invisible adjoint untouched");continue;
        }
        const auto n=forward_reference(f,f.rows[i]);const auto g=backward_reference(f,f.rows[i],combined);
        for(size_t c=0;c<3;++c)near(normal[3*i+c],n[c],"GPU normal vs geometric reference");
        const Real atol=3e-6L/std::sqrt(norm2(quaternion(f.rows[i])));
        for(size_t c=0;c<4;++c)near(dq[4*i+c],Real(r.qs[4*i+c])+g[c],"GPU raw quaternion adjoint",atol,4e-5L);
    }
    const auto bs=r.buffers();for(size_t i=0;i<bs.size();++i)require(bits_equal(r.s.read(*bs[i]),r.inputs[i]),"Success leaves all original parameters/inputs unchanged");
    r.backward(combined);const auto twice=r.s.read(r.dq);
    for(size_t i=0;i<f.rows.size();++i) {
        auto g=f.rows[i].tiles?backward_reference(f,f.rows[i],combined):V4<Real>{};
        const Real atol=f.rows[i].tiles?4e-6L/std::sqrt(norm2(quaternion(f.rows[i]))):0;
        for(size_t c=0;c<4;++c)near(twice[4*i+c],Real(r.qs[4*i+c])+2*g[c],"Twice additive original-parameter gradient",atol,5e-5L);
    }
}
void gpu_cases(Rig& r) {
    for(size_t n:{1u,3u,255u,256u,257u,1025u,262145u})for(bool combined:{false,true})compare(r,fixture(n),combined);
    for(const auto& [scales,k]:tie_cases()) {
        auto f=fixture();f.rows[0].scales=scales;f.rows[0].q={1,0,0,0};f.rows[0].mean={0,0,0};compare(r,f);
        const auto got=r.s.read(r.normal);for(size_t c=0;c<3;++c)require(got[c]==(c==k?1:0),"GPU exact activated-variance/tie axis");
    }
    for(V4<float> q:{V4<float>{2,0,0,0},{-2,0,0,0},{.3f,.5f,-.2f,.8f},{0,.0002f,0,0},{0,0,0,1},{1e8f,-2e8f,3e8f,1e8f}}) {
        auto f=fixture(3);for(auto& row:f.rows)row.q=q;f.camera={0,-1,0,2,1,0,0,3,0,0,1,4};f.center={.2f,.1f,-1};compare(r,f);compare(r,f,true);
    }
    auto f=fixture();f.rows[0].q={1,0,0,0};f.rows[0].scales={0,1,2};
    for(float facing:{-1.f,-0.f,0.f,1.f,std::numeric_limits<float>::min()}){f.rows[0].mean={facing,0,0};compare(r,f);}
    f.rows[0].tiles=uint64_t{1}<<32;compare(r,f); // read full uint64, not just low word
    f=fixture();f.rows[0].q={0,.0002f,0,0};f.rows[0].scales={0,-1,1};f.rows[0].mean={0,1,0};f.rows[0].grad={1,0,1};
    std::cout<<"GPU explicit source floor-band/facing mismatch case; not a forward-FD equivalence claim\n";compare(r,f);compare(r,f,true);
    f=fixture();f.rows[0].q={std::nextafter(.0001f,1.f),0,0,0};compare(r,f);
    for(float value:{std::nextafter(std::sqrt(1e-7f),0.f),std::sqrt(1e-7f),std::nextafter(std::sqrt(1e-7f),1.f)}) {
        f=fixture();f.rows[0].q={0,value,0,0};f.rows[0].scales={0,-1,1};f.rows[0].mean={0,1,0};compare(r,f);compare(r,f,true);
    }
    // Zero seed makes the tiny gradient observable instead of rounding it into .03.
    f=fixture();f.rows[0].q={0x1p40f,0,0,0};f.rows[0].scales={0,1,2};f.rows[0].mean={-1,0,0};f.rows[0].grad={0,1,0};f.rows[0].other.fill(0);
    for(bool combined:{false,true}) {r.upload(f,true);r.backward(combined);const auto got=r.s.read(r.dq);
        for(size_t c=0;c<4;++c)near(got[c],c==3?0x1p-39L:0,"Large raw quaternion tiny nonzero gradient with zero seed",0,1e-6L);}
    f=fixture();f.rows[0].q={1,0,0,0};f.rows[0].mean={-1,0,1};f.rows[0].scales={0,1,2};f.rows[0].grad={0,10000,0};f.rows[0].other.fill(0);f.rows[0].other[3]=-9000;
    compare(r,f,true);r.upload(f,true);r.backward(true);require(r.s.read(r.dq)[3]==2000,"Combined matrix cancellation before final clamp");
    f.rows[0].other.fill(0);r.upload(f,true);r.backward(true);require(r.s.read(r.dq)[3]==10000,"Final clamp exact");
    r.upload(f,true);r.backward(false);require(r.s.read(r.dq)[3]==20000,"Partial mode deliberately unclamped, no extra g_normal clamp");
    f=fixture(2);for(auto& row:f.rows){row.tiles=0;row.q={0,0,0,0};row.scales[0]=std::numeric_limits<float>::quiet_NaN();}
    r.upload(f);r.ns[0]=std::bit_cast<float>(0x7fc00321u);r.qs[0]=std::bit_cast<float>(0x80000001u);r.s.upload(r.normal,r.ns);r.s.upload(r.dq,r.qs);
    r.forward();r.backward(true);r.unchanged(); // invisible rows do not manufacture a zero normal
    f=fixture();f.rows[0].grad={0,0,0};r.upload(f);r.backward();require(bits_equal(r.s.read(r.dq),r.qs),"Zero partial adjoint preserves seed bits");
    f=fixture(7);r.upload(f,true);r.backward(false);auto grad=r.s.read(r.dq);
    for(size_t i=0;i<f.rows.size();++i)if(f.rows[i].tiles) {
        auto q=quaternion(f.rows[i]);const auto frozen=freeze(f,f.rows[i],true);
        for(size_t c=0;c<4;++c){const auto old=q[c];q[c]+=1e-4L;auto lp=objective(f,f.rows[i],q,frozen,false);q[c]=old-1e-4L;auto lm=objective(f,f.rows[i],q,frozen,false);q[c]=old;near(grad[4*i+c],(lp-lm)/2e-4L,"GPU adjoint vs independent smooth FD");}
    }
    f=fixture();f.camera={2,0,0,9,0,3,0,-4,0,0,.5f,7};compare(r,f);compare(r,f,true);
}
struct Restore {Buffer<float>& b;decltype(Buffer<float>{}.deviceBuffer) saved;explicit Restore(Buffer<float>& v):b(v),saved(v.deviceBuffer){}~Restore(){b.deviceBuffer=saved;}};
void gpu_refusals(Rig& r) {
    const auto f=fixture(17);r.upload(f);auto forward=[&]{r.forward();};auto backward=[&]{r.backward(true);};
    for(auto mode:{pn::AdjointMode::AccumulateNormalUnclamped,pn::AdjointMode::CombineMatrixThenClamp,pn::AdjointMode::ClampNormalThenAdd,pn::AdjointMode(99)})
        for(bool matrix:{false,true})if(!((mode==pn::AdjointMode::AccumulateNormalUnclamped&&!matrix)||(mode==pn::AdjointMode::CombineMatrixThenClamp&&matrix))) {
            refused([&]{r.module.backward(r.in(),r.g,mode,r.dq,matrix?&r.M:nullptr);},"Mode/matrix refusal");r.unchanged();
        }
    for(unsigned fault=0;fault<9;++fault){auto in=r.in();
        if(fault==0)in.description.primitives=0;if(fault==1)in.description.primitives=size_t(-1);if(fault==2)in.description.primitives=16;
        if(fault==3)in.description.quaternion_order=pn::QuaternionOrder::XYZW;if(fault==4)in.description.layout=pn::Layout::ChannelMajor;
        if(fault==5)in.description.scale_space=pn::ScaleSpace::Variance;if(fault==6)in.description.camera_kind=pn::CameraKind::CameraToWorld;
        if(fault==7)in.description.visibility=pn::VisibilityKind::BooleanMask;if(fault==8)in.description.visibility=pn::VisibilityKind::AssumeVisible;
        refused([&]{r.module.forward(in,r.normal);},"Forward metadata");refused([&]{r.module.backward(in,r.g,pn::AdjointMode::CombineMatrixThenClamp,r.dq,&r.M);},"Backward metadata");r.unchanged();}
    auto buffers=r.buffers();
    for(auto* b:buffers)for(unsigned fault=0;fault<6;++fault){
        {Restore saved(*b);auto& v=b->deviceBuffer;
            if(fault==0)--v.size;if(fault==1)v.size+=4;if(fault==2)v.capacity=1;if(fault==3)v.offset=1;if(fault==4)v.allocSize=1;if(fault==5)v.buffer=VK_NULL_HANDLE;
            if(b!=&r.g&&b!=&r.M)refused(forward,"Forward extent");refused(backward,"Backward extent");}r.unchanged();}
    for(auto* out:{&r.normal,&r.dq})for(unsigned fault=0;fault<4;++fault){
        {Restore saved(*out);auto& v=out->deviceBuffer;if(fault==0)--v.size;if(fault==1)v.size+=4;if(fault==2)v.offset=std::numeric_limits<VkDeviceSize>::max();if(fault==3)v.allocSize=1;
            if(out==&r.normal)refused(forward,"Forward output extent");else refused(backward,"Backward output extent");}r.unchanged();}
    for(auto* input:buffers){
        if(input!=&r.g&&input!=&r.M){Restore saved(r.normal);r.normal.deviceBuffer=input->deviceBuffer;r.normal.deviceBuffer.size=3*r.count*4;refused(forward,"Forward alias");}
        {Restore saved(r.dq);r.dq.deviceBuffer=input->deviceBuffer;r.dq.deviceBuffer.size=4*r.count*4;refused(backward,"Backward alias");}r.unchanged();}
    {DeviceGuard batch(&r.s.pipeline);refused(forward,"Nested forward");refused(backward,"Nested backward");}r.unchanged();
    const auto z=pn::sizes({r.count});refused([&]{r.module.forward(r.in(),r.normal,{z.forward_bytes-1});},"Forward budget");r.unchanged();
    refused([&]{r.module.backward(r.in(),r.g,pn::AdjointMode::CombineMatrixThenClamp,r.dq,&r.M,{z.backward_bytes-1});},"Backward budget");r.unchanged();
    for(bool back:{false,true}){
        auto& probe=r.s.buffers["pn_allocation_probe"];const auto before=r.s.pipeline.getCurrentAllocSize();r.s.pipeline.resizeDeviceBuffer(probe,back?z.n4:z.n3,false);
        const auto first=r.s.pipeline.getCurrentAllocSize()-before;r.s.pipeline.destroyBuffer(probe.deviceBuffer);
        for(bool partial:{false,true}) {r.s.pipeline.setAllocationLimit(before+(partial?first:0));
            if(back)refused(backward,"Backward physical/partial budget");else refused(forward,"Forward physical/partial budget");
            r.s.pipeline.setAllocationLimit(448u*1024*1024);r.unchanged();require(r.s.pipeline.getCurrentAllocSize()==before,"Allocation failure rollback");}
    }
    // Data failure late in dispatch must not publish earlier good rows.
    for(size_t input:{0u,1u,2u,4u,5u,6u,7u})for(float bad:{std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity(),std::numeric_limits<float>::denorm_min()}) {
        r.upload(f);r.inputs[input].back()=bad;r.s.upload(*r.buffers()[input],r.inputs[input]);
        if(input<6)refused(forward,"Late bad forward input");refused(backward,"Late bad backward input");r.unchanged();
    }
    for(float bad:{std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity(),std::numeric_limits<float>::denorm_min()}) {
        r.upload(f);r.qs.back()=bad;r.s.upload(r.dq,r.qs);refused(backward,"Invalid active accumulator seed");r.unchanged();
    }
    for(V4<float> q:{V4<float>{0,0,0,0},{.0001f,0,0,0},{1e30f,0,0,0},{1,1e-30f,0,0}}) {
        auto bad=f;bad.rows.back().q=q;r.upload(bad);refused(forward,"Visible quaternion inconsistent/overflow");refused(backward,"Backward enforces original forward validity");r.unchanged();
    }
    for(float scale:{-100.f,-std::numeric_limits<float>::max()}){auto bad=f;bad.rows.back().scales[0]=scale;r.upload(bad);refused(forward,"Variance underflow/extreme");refused(backward,"Variance underflow/extreme backward");r.unchanged();}
    auto bad=f;bad.rows.back().mean[0]=std::numeric_limits<float>::max();bad.center[0]=-std::numeric_limits<float>::max();r.upload(bad);
    refused(forward,"View subtraction overflow");refused(backward,"View subtraction overflow backward");r.unchanged();
    bad=f;bad.rows.back().grad.fill(std::numeric_limits<float>::max());bad.camera[0]=100;r.upload(bad);refused(backward,"Normal adjoint transform overflow before clamp");r.unchanged();
    bad=fixture();bad.rows[0].q={1,0,0,0};bad.rows[0].mean={-1,0,0};bad.rows[0].grad={0,1e38f,0};r.upload(bad);
    r.qs[3]=std::numeric_limits<float>::max();r.s.upload(r.dq,r.qs);refused([&]{r.backward(false);},"Finite raw delta plus finite accumulator overflow");r.unchanged();
    compare(r,f,true);
}
void gpu_views(Rig& r) {
    const auto f=fixture(3);r.upload(f);VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(r.s.context.physical,&props);
    const size_t align=std::max<size_t>(4,props.limits.minStorageBufferOffsetAlignment)/4;
    const size_t prefix=((r.qs.size()+align-1)/align)*align;
    auto& owner=r.s.buffers["pn_view_owner"];Values initial(prefix+r.qs.size()+9,71);std::copy(r.qs.begin(),r.qs.end(),initial.begin()+prefix);r.s.upload(owner,initial);
    Buffer<float> output;output.deviceBuffer=owner.deviceBuffer;output.deviceBuffer.offset=prefix*4;output.deviceBuffer.size=output.deviceBuffer.capacity=r.qs.size()*4;
    r.module.backward(r.in(),r.g,pn::AdjointMode::CombineMatrixThenClamp,output,&r.M);const auto got=r.s.read(owner);
    for(size_t i=0;i<got.size();++i)if(i>=prefix&&i<prefix+r.qs.size()) {
        const size_t at=i-prefix;const auto expected=backward_reference(f,f.rows[at/4],true);near(got[i],Real(initial[i])+expected[at%4],"Aligned adjoint output view");
    }else require(got[i]==71,"Outside-view canary unchanged");
    Buffer<float> same;same.deviceBuffer=owner.deviceBuffer;same.deviceBuffer.size=same.deviceBuffer.capacity=r.qs.size()*4;
    pn::Inputs in{r.scale,same,r.mean,r.tiles,r.W,r.cam,{r.count}};
    refused([&]{r.module.backward(in,r.g,pn::AdjointMode::CombineMatrixThenClamp,output,&r.M);},"Disjoint same VkBuffer alias");
    require(bits_equal(got,r.s.read(owner)),"Alias refusal preserves view owner");
    auto& qowner=r.s.buffers["pn_input_view_owner"];Values qinitial(prefix+r.inputs[1].size()+9,83);
    std::copy(r.inputs[1].begin(),r.inputs[1].end(),qinitial.begin()+prefix);r.s.upload(qowner,qinitial);
    Buffer<float> qview;qview.deviceBuffer=qowner.deviceBuffer;qview.deviceBuffer.offset=prefix*4;
    qview.deviceBuffer.size=qview.deviceBuffer.capacity=r.inputs[1].size()*4;
    auto& nowner=r.s.buffers["pn_normal_view_owner"];Values ninitial(prefix+r.ns.size()+9,97);
    std::copy(r.ns.begin(),r.ns.end(),ninitial.begin()+prefix);r.s.upload(nowner,ninitial);
    Buffer<float> nview;nview.deviceBuffer=nowner.deviceBuffer;nview.deviceBuffer.offset=prefix*4;
    nview.deviceBuffer.size=nview.deviceBuffer.capacity=r.ns.size()*4;
    pn::Inputs view_in{r.scale,qview,r.mean,r.tiles,r.W,r.cam,{r.count}};
    r.module.forward(view_in,nview);const auto normals=r.s.read(nowner);
    for(size_t i=0;i<normals.size();++i)if(i>=prefix&&i<prefix+r.ns.size()) {
        const size_t at=i-prefix;near(normals[i],forward_reference(f,f.rows[at/3])[at%3],"Aligned forward output and quaternion input views");
    }else require(normals[i]==97,"Forward view canary unchanged");
    require(bits_equal(qinitial,r.s.read(qowner)),"Read-only quaternion view owner preserved");
    Buffer<float> scale_alias;scale_alias.deviceBuffer=nowner.deviceBuffer;scale_alias.deviceBuffer.size=scale_alias.deviceBuffer.capacity=r.ns.size()*4;
    pn::Inputs alias_in{scale_alias,qview,r.mean,r.tiles,r.W,r.cam,{r.count}};
    refused([&]{r.module.forward(alias_in,nview);},"Forward disjoint same VkBuffer alias");
    require(bits_equal(normals,r.s.read(nowner)),"Forward alias refusal preserves complete owner");
}
#endif
} // namespace
int main(int argc,char** argv) {
    try{
        bool cpu=false;std::filesystem::path shaders;
        for(int i=1;i<argc;++i){std::string_view arg=argv[i];if(arg=="--cpu-only")cpu=true;else if(arg=="--shader-dir"&&i+1<argc)shaders=argv[++i];else throw std::invalid_argument("Usage: --cpu-only OR --shader-dir <SPIR-V directory>");}
        cpu_checks();require(numeric_failures==0,"CPU numeric failures");
#ifndef PRIMITIVE_NORMAL_CPU_ONLY
        if(cpu)return 0;if(shaders.empty())throw std::invalid_argument("GPU mode requires explicit --shader-dir");
        Session session(lfs::mac_preview::find_shaders({}),512u*1024*1024);pn::Foundation module(session,shaders);Rig r{session,module};
        gpu_cases(r);gpu_refusals(r);gpu_views(r);require(numeric_failures==0,"GPU numeric mismatches; refusal/view tests still executed");
        std::cout<<"PASS primitive normal GPU mode: "<<checks<<" checks on "<<session.device_name()<<"; CUDA/full renderer unqualified\n";
#else
        (void)cpu;(void)shaders;
#endif
        return 0;
    }catch(const std::exception& e){std::cerr<<"FAIL primitive normal: "<<e.what()<<'\n';return 1;}
}
