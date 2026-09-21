/* SPDX-License-Identifier: GPL-3.0-or-later */
// Host objective/reference is independent TEST code, never a training fallback.
#include "normal_loss.hpp"
#include <array>
#include <bit>
#include <iostream>
#include <string_view>
#include <vector>

namespace {
using namespace lfs::training::vulkan;
namespace nl=lfs::training::vulkan::normal_loss;
using Values=std::vector<float>;
size_t checks=0;
void require(bool ok,const std::string& why){++checks;if(!ok)throw std::runtime_error(why);}
void near(double got,double want,const std::string& why,double atol=2e-6,double rtol=3e-5){
    require(std::isfinite(got)&&std::isfinite(want)&&std::abs(got-want)<=atol+rtol*std::abs(want),why+" got="+std::to_string(got)+" want="+std::to_string(want));
}
template<class F>void refused(F&& f,const char* why){bool failed=false;try{f();}catch(const std::exception&){failed=true;}require(failed,why);}
struct Fixture {nl::Shape shape;Values n,t,a,w;bool roi=false;float weight=.05f;};
Fixture fixture(size_t h,size_t w,bool roi=false){
    const size_t p=h*w;Fixture f{{h,w},Values(3*p),Values(3*p),Values(p),Values(p),roi};
    for(size_t i=0;i<p;++i){
        f.n[i]=.2f+float(i%7)/19;f.n[p+i]=-.7f+float(i%5)/23;f.n[2*p+i]=.4f+float(i%3)/17;
        f.t[i]=-.3f;f.t[p+i]=.4f;f.t[2*p+i]=-.85f;f.a[i]=.5f+float(i%4)/10;f.w[i]=.6f+float(i%3)/5;
    }
    return f;
}
Fixture axes(size_t p=64){auto f=fixture(1,p);f.n.assign(3*p,0);f.t.assign(3*p,0);f.a.assign(p,.25f);for(size_t i=0;i<p;++i){f.n[i]=1;f.t[2*p+i]=1;}return f;}
struct Reference {double loss=0;std::vector<double> gradient;std::array<double,5> diagnostics{};};
// Direct long-double objective; no shader software-double helpers or reduction
// tree are used. Normals are normalized geometrically with hypot. The optional
// perturbation affects only n: alpha, target, ROI and validity are detached.
Reference reference(const Fixture& f,const std::vector<double>* perturbation=nullptr){
    const size_t p=f.a.size();Reference out;out.gradient.resize(3*p);
    struct Point{size_t index;long double aw,cos,norm;std::array<long double,3> n,t;};
    std::vector<Point> points;long double alpha=0,cos_sum=0,loss_sum=0;
    for(size_t i=0;i<p;++i){
        const float a=f.a[i],w=f.roi?f.w[i]:1;
        if(!std::isfinite(a)||a<=1e-3f||!std::isfinite(w)||w<=0)continue;
        Point v{i,float(a*w),0,0,{},{}};bool finite=true;
        for(size_t c=0;c<3;++c){v.n[c]=perturbation?(*perturbation)[c*p+i]:f.n[c*p+i];v.t[c]=f.t[c*p+i];finite=finite&&std::isfinite(v.n[c])&&std::isfinite(v.t[c]);}
        if(!finite)continue;
        const auto tn=std::hypot(v.t[0],v.t[1],v.t[2]);v.norm=std::hypot(v.n[0],v.n[1],v.n[2]);
        if(tn<.5f||v.norm<.1f)continue;
        for(size_t c=0;c<3;++c){v.n[c]/=v.norm;v.t[c]/=tn;v.cos+=v.n[c]*v.t[c];}
        alpha+=v.aw;cos_sum+=v.aw*v.cos;loss_sum+=v.aw*(1-v.cos);points.push_back(v);
    }
    const bool valid=points.size()>=64&&alpha>=16;
    const long double inv=valid?f.weight/std::max(alpha,1.L):0;
    out.diagnostics={double(valid),double(alpha),double(points.size()),alpha>0?double(cos_sum/alpha):0,double(inv)};
    if(inv!=0){out.loss=double(inv*loss_sum);for(const auto& v:points)for(size_t c=0;c<3;++c)out.gradient[c*p+v.index]=double(-inv*v.aw*(v.t[c]-v.cos*v.n[c])/v.norm);}
    return out;
}
void cpu_checks(){
    for(auto sh:{nl::Shape{0,1},{1,0},{1,1,4,1},{1,1,3,2},{size_t(-1),size_t(-1)}})refused([&]{nl::sizes(sh);},"Production shape refusal");
    const size_t bound=size_t(std::numeric_limits<int32_t>::max())/3;
    require(nl::sizes({1,bound}).normal_words==3*bound,"Maximum metadata bound without allocation");
    refused([&]{nl::sizes({1,bound+1});},"RGB signed-index overflow");
    for(size_t n:{1u,63u,64u,255u,256u,257u,262147u}){auto z=nl::sizes({1,n});require(z.pixels==n&&z.normal_words==3*n&&z.partial_words==6*z.groups&&z.groups==std::min((n+255)/256,size_t{1024}),"Production extents/groups");}
    for(int32_t total:{-1,0,1,4,5,30000,30001,1000000000,std::numeric_limits<int32_t>::max()}){
        const int start=nl::start_iteration(total);require(start==int(.2f*float(std::max(1,total))),"Pinned FP32 schedule expression");
        require(nl::scheduled(true,start,total)&&!nl::scheduled(false,start,total),"Inclusive schedule/disabled flag");
        if(start>0)require(!nl::scheduled(true,start-1,total),"One step before schedule");
    }
    require(nl::start_iteration(30000)==6000,"Known 20 percent start");refused([&]{nl::scheduled(true,-1,30000);},"Negative iteration refuses");
    auto f=axes();auto r=reference(f);near(r.loss,.05f,"Known orthogonal normal loss",1e-12,0);require(r.diagnostics[0]==1&&r.diagnostics[1]==16&&r.diagnostics[2]==64,"Both gates inclusive");
    for(size_t i=0;i<64;++i){near(r.gradient[i],0,"Orthogonal dx",0,0);near(r.gradient[64+i],0,"Orthogonal dy",0,0);near(r.gradient[128+i],-double(.05f)/64,"Orthogonal dz",1e-12,0);}
    f=axes(63);require(reference(f).loss==0,"Count below64 disables loss");
    f=axes();f.a[0]=std::nextafter(.25f,0.f);r=reference(f);require(r.diagnostics[0]==0&&r.diagnostics[1]<16&&float(r.diagnostics[1])==16,"Gate uses double sum before Float32 diagnostic rounding");
    f=axes();f.t=f.n;r=reference(f);require(r.loss==0,"Aligned zero loss");for(double g:r.gradient)require(g==0,"Aligned zero gradient");
    for(float& v:f.t)v=-v;r=reference(f);near(r.loss,2*double(f.weight),"Antiparallel uses signed cosine, not abs",1e-12,0);
    f=axes();f.roi=true;f.w.assign(64,2);r=reference(f);near(r.loss,.05f,"ROI normalizes by alpha*ROI",1e-12,0);require(r.diagnostics[1]==32,"Raw ROI factor, not binary or /255");
    f=axes();f.a.assign(64,1e-3f);require(reference(f).diagnostics[2]==0,"Alpha comparison is <=");
    f=axes();for(size_t i=0;i<64;++i){f.n[i]=.1f;f.t[128+i]=.5f;}require(reference(f).diagnostics[2]==64,"Prior/render norm equality accepted");
    f.n[0]=std::nextafter(.1f,0.f);require(reference(f).diagnostics[2]==63,"Render norm below threshold skipped");
    for(bool roi:{false,true}){
        f=fixture(9,11,roi);const auto analytical=reference(f);std::vector<double> n(f.n.begin(),f.n.end());
        for(size_t i=0;i<n.size();i+=3){const double old=n[i],h=1e-5;n[i]=old+h;const auto plus=reference(f,&n).loss;n[i]=old-h;const auto minus=reference(f,&n).loss;n[i]=old;
            near((plus-minus)/(2*h),analytical.gradient[i],"Independent geometric objective finite difference",2e-10,2e-6);}
        // Normal scaling changes only the tangent derivative magnitude, not loss.
        auto scaled=f;for(float& v:scaled.n)v*=2;const auto doubled=reference(scaled);
        near(doubled.loss,analytical.loss,"Scale invariance",1e-12,0);for(size_t i=0;i<n.size();++i)near(doubled.gradient[i]*2,analytical.gradient[i],"Normalized-normal chain",1e-12,0);
    }
    f=fixture(9,9,true);f.n[0]=std::numeric_limits<float>::quiet_NaN();f.t[1]=std::numeric_limits<float>::infinity();f.a[2]=0;f.w[3]=-1;f.w[4]=std::numeric_limits<float>::quiet_NaN();
    r=reference(f);require(r.diagnostics[0]==1&&r.diagnostics[2]==76,"Invalid samples skipped, not image refused");for(size_t c=0;c<3;++c)for(size_t i=0;i<5;++i)require(r.gradient[c*81+i]==0,"Invalid pixel gradient zero");
    f=fixture(9,9);auto plus=f,minus=f;plus.a[0]+=.002f;minus.a[0]-=.002f;
    require(std::abs(reference(plus).loss-reference(minus).loss)>1e-9,"Scalar depends on alpha, but pinned PriorMap deliberately emits no alpha derivative");
    std::cout<<"PASS independent normal-loss CPU objectives/metadata: "<<checks<<" checks; no Vulkan initialized\n";
}

#ifndef NORMAL_LOSS_CPU_ONLY
struct Rig {
    Session& s;nl::Foundation& module;
    Buffer<float>& n=s.buffers["normal_test_rendered"];Buffer<float>& t=s.buffers["normal_test_prior"];
    Buffer<float>& a=s.buffers["normal_test_alpha"];Buffer<float>& w=s.buffers["normal_test_roi"];
    Buffer<float>& g=s.buffers["normal_test_gradient"];Buffer<float>& loss=s.buffers["normal_test_loss"];Buffer<float>& diag=s.buffers["normal_test_diagnostics"];
    void upload(const Fixture& f){s.upload(n,f.n);s.upload(t,f.t);s.upload(a,f.a);s.upload(w,f.w);s.upload(g,Values(f.n.size(),31));s.upload(loss,Values{37});s.upload(diag,Values(5,41));}
    void run(const Fixture& f){const mask::Plane roi{w,{f.shape.height,f.shape.width}};module.evaluate({{n,f.shape},{a,{f.shape.height,f.shape.width}},{t,f.shape},f.roi?&roi:nullptr},{f.weight},{g,loss,&diag});}
    void unchanged(){for(float v:s.read(g))require(v==31,"Refusal changed gradient");require(s.read(loss)[0]==37,"Refusal changed loss");for(float v:s.read(diag))require(v==41,"Refusal changed diagnostics");}
};
void compare(Rig& r,const Fixture& f){
    r.upload(f);r.run(f);const auto expected=reference(f);const auto d=r.s.read(r.diag),g=r.s.read(r.g);
    near(r.s.read(r.loss)[0],expected.loss,"GPU prior scalar",4e-6,1e-4);
    for(size_t i=0;i<5;++i)near(d[i],expected.diagnostics[i],"GPU diagnostics",2e-6,1e-5);
    for(size_t i=0;i<g.size();++i)near(g[i],expected.gradient[i],"GPU normalized adjoint",2e-7,5e-4);
    r.run(f);require(r.s.read(r.g)==g,"GPU overwrite deterministic");
    require(r.s.read(r.n)==f.n&&r.s.read(r.t)==f.t&&r.s.read(r.a)==f.a&&r.s.read(r.w)==f.w,"Finite input buffers unchanged");
}
void gpu_cases(Rig& r){
    for(auto hw:{std::pair{1u,1u},{1u,63u},{8u,8u},{9u,11u},{16u,16u},{1u,257u},{1u,262147u}})for(bool roi:{false,true})compare(r,fixture(hw.first,hw.second,roi));
    compare(r,axes());auto f=axes();f.a[0]=std::nextafter(.25f,0.f);compare(r,f);require(r.s.read(r.diag)[0]==0&&r.s.read(r.diag)[1]==16,"Actual GPU binary64 gate precedes rounded diagnostic");
    f=axes();f.weight=0;compare(r,f);require(r.s.read(r.loss)[0]==0,"Zero weight writes zero scalar");
    f=axes();f.t=f.n;compare(r,f);for(float& v:f.t)v=-v;compare(r,f);
    f=axes();f.a.assign(64,1e-3f);compare(r,f);
    f=axes();for(size_t i=0;i<64;++i){f.n[i]=.1f;f.t[128+i]=.5f;}compare(r,f);
    for(bool roi:{false,true}){
        f=fixture(9,9,roi);r.upload(f);r.run(f);const auto g=r.s.read(r.g);
        for(size_t i:{size_t{0},size_t{17},size_t{81},size_t{133},size_t{242}}){
            auto plus=f,minus=f;plus.n[i]+=.002f;minus.n[i]-=.002f;r.s.upload(r.n,plus.n);r.run(plus);const auto lp=r.s.read(r.loss)[0];r.s.upload(r.n,minus.n);r.run(minus);const auto lm=r.s.read(r.loss)[0];
            near(g[i],(lp-lm)/(double(plus.n[i])-minus.n[i]),"GPU scalar finite difference",8e-6,1e-2);
        }
    }
    // Source invalid samples skip, preserving a valid remainder of the image.
    for(unsigned which=0;which<4;++which)for(float bad:{std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity(),-std::numeric_limits<float>::infinity()}){
        f=fixture(9,9,true);(which==0?f.n:which==1?f.t:which==2?f.a:f.w)[0]=bad;r.upload(f);r.run(f);
        require(r.s.read(r.diag)[0]==1&&r.s.read(r.diag)[2]==80,"GPU skips nonfinite sample");const auto g=r.s.read(r.g);for(size_t c=0;c<3;++c)require(g[c*81]==0,"Skipped sample adjoint zero");
    }
    f=axes();f.roi=true;f.w.assign(64,0);compare(r,f);f.w.assign(64,-1);compare(r,f);
    f=fixture(9,9);r.upload(f);r.module.evaluate({{r.n,f.shape},{r.a,{9,9}},{r.t,f.shape}},{},{r.g,r.loss});for(float v:r.s.read(r.diag))require(v==41,"Omitted diagnostics untouched");
}
struct Restore {Buffer<float>& b;decltype(Buffer<float>{}.deviceBuffer) saved;explicit Restore(Buffer<float>& buffer):b(buffer),saved(buffer.deviceBuffer){}~Restore(){b.deviceBuffer=saved;}};
void gpu_refusals(Rig& r){
    const auto f=fixture(9,9,true);auto reset=[&]{r.upload(f);};auto run=[&]{r.run(f);};reset();
    const mask::Plane roi{r.w,{9,9}};const nl::Inputs in{{r.n,f.shape},{r.a,{9,9}},{r.t,f.shape},&roi};const nl::Outputs out{r.g,r.loss,&r.diag};
    for(auto mode:{nl::Mode::DepthConsistency,nl::Mode::PriorDepth,nl::Mode::Flatten,nl::Mode(99)})refused([&]{r.module.evaluate(in,{.05f,mode},out);},"Unsupported normal primitive must refuse");
    for(auto space:{nl::PriorSpace::EncodedRGB,nl::PriorSpace::OpenGLCamera,nl::PriorSpace::World,nl::PriorSpace::UnresolvedAuto,nl::PriorSpace(99)})refused([&]{r.module.evaluate(in,{.05f,nl::Mode::PriorMap,space},out);},"Unresolved/wrong prior space must refuse");
    for(float weight:{-1.f,std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity()})refused([&]{r.module.evaluate(in,{weight},out);},"Invalid weight");
    for(unsigned which=0;which<8;++which){auto wrong=in;
        if(which==0)wrong.rendered.shape={0,9};if(which==1)wrong.rendered.shape.batch=2;if(which==2)wrong.rendered.shape.channels=4;
        if(which==3)wrong.prior.shape={3,27};if(which==4)wrong.rendered.layout=masked_photometric::Layout::HWC;
        if(which==5)wrong.prior.dtype=mask::DType::UInt8;if(which==6)wrong.alpha.dtype=mask::DType::Bool;if(which==7)wrong.alpha.shape={3,27};
        refused([&]{r.module.evaluate(wrong,{},out);},"Shape/dtype/layout refusal");
    }
    {Restore v(r.g);r.g.deviceBuffer=r.n.deviceBuffer;refused(run,"Gradient aliases rendered input");}
    {Restore v(r.g);r.g.deviceBuffer=r.t.deviceBuffer;refused(run,"Gradient aliases prior input");}
    {Restore v(r.loss);r.loss.deviceBuffer=r.diag.deviceBuffer;r.loss.deviceBuffer.size=4;refused(run,"Output/output alias");}
    {Restore v(r.loss);r.loss.deviceBuffer=r.a.deviceBuffer;r.loss.deviceBuffer.size=4;refused(run,"Scalar aliases alpha");}
    {Restore v(r.loss);r.loss.deviceBuffer=r.w.deviceBuffer;r.loss.deviceBuffer.size=4;refused(run,"Scalar aliases ROI");}
    for(auto* b:{&r.n,&r.t,&r.a,&r.w,&r.g,&r.loss,&r.diag})for(unsigned fault=0;fault<6;++fault){
        Restore v(*b);auto& d=b->deviceBuffer;if(fault==0)d.size-=1;if(fault==1)d.size+=4;if(fault==2)d.capacity=1;if(fault==3)d.offset=1;if(fault==4)d.allocSize=1;if(fault==5)d.buffer=VK_NULL_HANDLE;
        refused(run,"Exact descriptor/backing/alignment refusal");
    }
    {DeviceGuard batch(&r.s.pipeline);refused(run,"Nested GPU batch refusal");}r.unchanged();
    for(unsigned which=0;which<3;++which){reset();auto data=which==0?f.n:which==1?f.t:f.w;data[0]=std::numeric_limits<float>::max();
        r.s.upload(which==0?r.n:which==1?r.t:r.w,data);
        if(which==2){auto alpha=f.a;alpha[0]=2;r.s.upload(r.a,alpha);}
        refused(run,"Finite norm/effective-alpha overflow refuses");r.unchanged();
    }
    reset();r.s.upload(r.a,Values(81,std::numeric_limits<float>::max()));r.s.upload(r.w,Values(81,1));refused(run,"Final Float32 sumAlpha overflow refuses");r.unchanged();
    for(bool partial:{false,true}){
        reset();const auto allocated=r.s.pipeline.getCurrentAllocSize();r.s.pipeline.setAllocationLimit(allocated+(partial?f.n.size()*4:0));
        refused(run,"Workspace budget refusal before/after first allocation");r.s.pipeline.setAllocationLimit(448u*1024*1024);r.unchanged();require(r.s.pipeline.getCurrentAllocSize()==allocated,"Temporary allocations released");
    }
    compare(r,f);
}
void gpu_views(Rig& r){
    const auto f=fixture(9,9);r.upload(f);const size_t count=f.n.size();
    VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(r.s.context.physical,&props);
    const size_t align=std::max<size_t>(4,props.limits.minStorageBufferOffsetAlignment)/4;
    const size_t prefix=((count+align-1)/align)*align;
    auto& owner=r.s.buffers["normal_view_owner"];r.s.upload(owner,Values(prefix+count+7,79));
    Buffer<float> view;view.deviceBuffer=owner.deviceBuffer;view.deviceBuffer.offset=prefix*4;view.deviceBuffer.size=view.deviceBuffer.capacity=count*4;
    const nl::Inputs in{{r.n,f.shape},{r.a,{9,9}},{r.t,f.shape}};
    r.module.evaluate(in,{}, {view,r.loss});const auto expected=reference(f);const auto got=r.s.read(owner);
    for(size_t i=0;i<got.size();++i){if(i>=prefix&&i<prefix+count)near(got[i],expected.gradient[i-prefix],"Aligned output view");else require(got[i]==79,"View canaries untouched");}
    Buffer<float> source;source.deviceBuffer=owner.deviceBuffer;source.deviceBuffer.size=source.deviceBuffer.capacity=count*4;
    refused([&]{r.module.evaluate({{source,f.shape},{r.a,{9,9}},{r.t,f.shape}}, {},{view,r.loss});},"Disjoint same-VkBuffer alias refuses");
    require(r.s.read(owner)==got,"Disjoint alias refusal preserves owner");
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
    s.pipeline.kernel("normal_loss_probe",directory/"normal_loss_probe.spv",2);
    const std::array<uint32_t,8> push{uint32_t(expected.size()),0,0,0,0,0,0,0};
    {DeviceGuard batch(&s.pipeline);s.pipeline.dispatch("normal_loss_probe",{{expected.size(),256}},push.data(),sizeof(push),{{input.deviceBuffer,Access::ComputeRead},{output.deviceBuffer,Access::ComputeWrite}});}
    const auto got=s.read(output);for(size_t i=0;i<expected.size();++i){uint64_t v=std::bit_cast<uint32_t>(got[2*i])|(uint64_t(std::bit_cast<uint32_t>(got[2*i+1]))<<32);require(v==expected[i],"GPU software binary64 exact bits");}
}
#endif
}
int main(int argc,char** argv){
    try{
        bool cpu=false;std::filesystem::path shaders;
        for(int i=1;i<argc;++i){std::string_view arg=argv[i];if(arg=="--cpu-only")cpu=true;else if(arg=="--shader-dir"&&i+1<argc)shaders=argv[++i];else throw std::invalid_argument("Usage: --cpu-only OR --shader-dir <staged SPIR-V directory>");}
        cpu_checks();
#ifndef NORMAL_LOSS_CPU_ONLY
        if(cpu)return 0;
        if(shaders.empty())throw std::invalid_argument("GPU mode requires explicit --shader-dir");
        Session session(lfs::mac_preview::find_shaders({}),512u*1024*1024);nl::Foundation module(session,shaders);Rig r{session,module};
        gpu_soft64(session,shaders);gpu_cases(r);gpu_refusals(r);gpu_views(r);
        std::cout<<"PASS normal PriorMap GPU mode: "<<checks<<" total checks on "<<session.device_name()<<'\n';
        std::cout<<"CUDA equivalence, normal renderer integration, depth-normal modes and full trainer parity remain unverified.\n";
#else
        (void)cpu;(void)shaders;
#endif
        return 0;
    }catch(const std::exception& e){std::cerr<<"FAIL normal loss: "<<e.what()<<'\n';return 1;}
}
