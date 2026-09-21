/* SPDX-License-Identifier: GPL-3.0-or-later */
// Public API comparison to both actual CUDA repeats; no tolerance changes for
// cancellation or atomic nondeterminism. Freeze these bounds before Apple runs.
#include "training/vulkan/normal_consistency.hpp"
#include "training/vulkan/resume_inspection.hpp"
#include "mac_normal_consistency_cuda_fixture.hpp"
#include <nlohmann/json.hpp>
#include <bit>
#include <fstream>
#include <iostream>
#include <set>

namespace {
using namespace lfs::training::vulkan;
namespace nc=lfs::training::vulkan::normal_consistency;
namespace cf=mac_normal_consistency_cuda_fixture;
using nlohmann::json;
size_t checks=0,failures=0,compared=0,excluded=0,refusals=0,raw_differences=0,components=0;
json records=json::array(),differences;
std::string current;
float val(uint32_t b){return std::bit_cast<float>(b);}
uint32_t bits(float f){return std::bit_cast<uint32_t>(f);}
void check(bool pass,const std::string& message){++checks;if(!pass){if(failures<30)std::cerr<<current<<": "<<message<<'\n';++failures;}}
void upload(Session& s,Buffer<float>& b,const std::vector<uint32_t>& v){
    std::vector<float> f;for(auto w:v)f.push_back(val(w));if(f.empty())f.push_back(0);s.upload(b,f);
}
std::vector<uint32_t> read(Session& s,const Buffer<float>& b){std::vector<uint32_t> v;for(float x:s.read(b))v.push_back(bits(x));return v;}
bool config_refusal(const cf::Case& c){return !std::isfinite(val(c.weight_bits))||val(c.weight_bits)<0||
    !std::isfinite(val(c.fx_bits))||!std::isfinite(val(c.fy_bits))||!std::isfinite(val(c.cx_bits))||!std::isfinite(val(c.cy_bits))||val(c.fx_bits)<=0||val(c.fy_bits)<=0;}
void compare(const std::vector<uint32_t>& got,const std::vector<uint32_t>& want,double atol,double rtol,
             const char* field,size_t repeat,size_t application){
    check(got.size()==want.size(),std::string(field)+" extent");
    for(size_t i=0;i<std::min(got.size(),want.size());++i){
        const double a=val(got[i]),b=val(want[i]);const bool finite=std::isfinite(a)&&std::isfinite(b);
        const bool pass=finite&&std::abs(a-b)<=atol+rtol*std::abs(b);
        if(finite)++components;
        if(got[i]!=want[i]||!finite){if(got[i]!=want[i])++raw_differences;
            differences.push_back({{"field",field},{"repeat",repeat},{"application",application},{"index",i},
                {"appleBits",got[i]},{"cudaBits",want[i]},{"finite",finite},{"withinPolicy",pass}});}
        check(pass,std::string(field)+"["+std::to_string(i)+"] outside frozen bound");
    }
}
void run(Session& s,nc::Foundation& module,const cf::Case& c,const cf::Case& second){
    current=c.name;const auto before=failures;differences=json::array();
    if(c.route==1){++excluded;records.push_back({{"name",c.name},{"compared",false},
        {"reason","Frozen CUDA finals cannot be supplied to the public native API; no comparison claimed"}});return;}
    auto& n=s.buffers["nc_oracle_n"];auto& d=s.buffers["nc_oracle_d"];auto& a=s.buffers["nc_oracle_a"];auto& w=s.buffers["nc_oracle_w"];
    auto& gn=s.buffers["nc_oracle_gn"];auto& gd=s.buffers["nc_oracle_gd"];auto& ga=s.buffers["nc_oracle_ga"];
    auto& loss=s.buffers["nc_oracle_loss"];auto& diag=s.buffers["nc_oracle_diag"];
    upload(s,n,c.normal_bits);upload(s,d,c.depth_bits);upload(s,a,c.alpha_bits);upload(s,w,c.roi_bits);
    upload(s,gn,c.seed_normal_bits);upload(s,gd,c.seed_depth_bits);upload(s,ga,c.seed_alpha_bits);
    s.upload(loss,std::vector<float>{37});s.upload(diag,std::vector<float>(5,41));
    const auto initial_n=read(s,gn),initial_d=read(s,gd),initial_a=read(s,ga);
    const nc::Shape shape{c.height,c.width};const mask::Shape plane_shape{c.height,c.width};
    const mask::Plane roi{w,plane_shape};
    const auto dtype=c.dtype==0?mask::DType::Float32:c.dtype==1?mask::DType::UInt8:static_cast<mask::DType>(99);
    const auto layout=c.name=="unsupported_layout"?masked_photometric::Layout::HWC:masked_photometric::Layout::CHW;
    const nc::Inputs in{{n,shape,dtype,layout},{d,plane_shape},{a,plane_shape},c.weighted?&roi:nullptr};
    const nc::Options opt{{val(c.fx_bits),val(c.fy_bits),val(c.cx_bits),val(c.cy_bits)},val(c.weight_bits)};
    const bool metadata=c.route==2||config_refusal(c);
    const bool numerical=c.name=="finite_huge_depth"||c.name=="finite_huge_normal";
    bool refused=false;std::string reason;json outputs=json::array();
    for(size_t application=1;application<=c.applications;++application){
        bool invalid=false;
        try{module.evaluate(in,opt,{gn,gd,ga,loss,&diag});}
        catch(const std::invalid_argument& e){refused=true;invalid=true;reason=e.what();}
        catch(const std::exception& e){refused=true;reason=e.what();}
        const auto nb=read(s,gn),db=read(s,gd),ab=read(s,ga),lb=read(s,loss),fb=read(s,diag);
        outputs.push_back({{"application",application},{"normalBits",nb},{"depthBits",db},{"alphaBits",ab},{"lossBits",lb},{"diagnosticsBits",fb}});
        if(metadata||numerical){
            check(refused,"Expected explicit refusal");check(metadata?invalid:refused&&!invalid,"Refusal category");
            check(nb==initial_n&&db==initial_d&&ab==initial_a,"Refusal modified gradient seeds");
            check(lb==std::vector<uint32_t>{bits(37)}&&fb==std::vector<uint32_t>(5,bits(41)),"Refusal modified loss/diagnostics");
            if(refused)++refusals;break;
        }
        check(!refused,"Unexpected refusal: "+reason);if(refused)break;
        ++compared;
        for(size_t repeat=0;repeat<2;++repeat){const auto& oracle=repeat?second:c;
            check(oracle.gradient_authority==1&&oracle.loss_authority==1&&oracle.finals_authority==1,"CUDA output authority");
            const bool first=application==1;
            compare(nb,first?oracle.first_grad_normal_bits:oracle.grad_normal_bits,3e-7,6e-5,"normal",repeat+1,application);
            compare(db,first?oracle.first_grad_depth_bits:oracle.grad_depth_bits,5e-7,1e-4,"depth",repeat+1,application);
            compare(ab,first?oracle.first_grad_alpha_bits:oracle.grad_alpha_bits,1e-6,1e-4,"alpha",repeat+1,application);
            compare(lb,oracle.loss_bits,3e-6,1e-4,"loss",repeat+1,application);
            // Source finals[5] is unused scratch, not a public diagnostic.
            compare(fb,{oracle.finals_bits.begin(),oracle.finals_bits.begin()+5},4e-6,1e-5,"diagnostic",repeat+1,application);
        }
    }
    for(const auto& [buffer,source]:{std::pair{&n,&c.normal_bits},std::pair{&d,&c.depth_bits},std::pair{&a,&c.alpha_bits},std::pair{&w,&c.roi_bits}}){auto expected=*source;if(expected.empty())expected.push_back(0);check(read(s,*buffer)==expected,"Input mutated");}
    records.push_back({{"name",c.name},{"cudaKernelExecuted",bool(c.kernel_executed)},{"refused",refused},{"reason",reason},
        {"metadataRefusal",metadata},{"numericalRefusal",numerical},{"failures",failures-before},{"outputs",outputs},{"differences",differences}});
    std::cout<<c.name<<": "<<(failures==before?"PASS":"FAIL")<<" failures="<<failures-before<<'\n';
}
std::vector<cf::Case> load(const std::string& file,const std::string& sha,const std::string& fnv){
    if(!std::filesystem::path(file).is_absolute()||sha.size()!=64||sha.find_first_not_of("0123456789abcdef")!=std::string::npos||fnv.empty()||fnv.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("Captured absolute fixture and SHA256/FNV64 required");
    if(input_sha256(read_stable_input(file,32*1024*1024))!=sha)throw std::runtime_error("CUDA fixture SHA256 mismatch");
    const auto cases=cf::load(file,std::stoull(fnv));if(cases.size()!=119)throw std::runtime_error("Expected complete frozen 119-case capture");return cases;
}
void same_inputs(const cf::Case& a,const cf::Case& b){
    if(a.name!=b.name||a.height!=b.height||a.width!=b.width||a.weighted!=b.weighted||a.fx_bits!=b.fx_bits||a.fy_bits!=b.fy_bits||a.cx_bits!=b.cx_bits||a.cy_bits!=b.cy_bits||a.weight_bits!=b.weight_bits||a.dtype!=b.dtype||a.route!=b.route||a.applications!=b.applications||a.normal_bits!=b.normal_bits||a.depth_bits!=b.depth_bits||a.alpha_bits!=b.alpha_bits||a.roi_bits!=b.roi_bits||a.seed_normal_bits!=b.seed_normal_bits||a.seed_depth_bits!=b.seed_depth_bits||a.seed_alpha_bits!=b.seed_alpha_bits)throw std::runtime_error("CUDA repeats have different source inputs");
}
}
int main(int argc,char** argv){try{
    std::map<std::string,std::string> args;const std::set<std::string> allowed{"--fixture","--sha256","--fnv64","--fixture2","--sha2562","--fnv642","--shader-dir","--report"};
    for(int i=1;i<argc;++i){const std::string k=argv[i];if(!allowed.contains(k)||args.contains(k)||i+1>=argc)throw std::runtime_error("Unknown/duplicate/missing argument");args[k]=argv[++i];}
    if(args.size()<7)throw std::runtime_error("Both frozen CUDA repeats and shader directory required");
    const auto first=load(args.at("--fixture"),args.at("--sha256"),args.at("--fnv64"));
    const auto second=load(args.at("--fixture2"),args.at("--sha2562"),args.at("--fnv642"));
    const auto report=args.contains("--report")?args.at("--report"):std::string{};
    if(!report.empty()&&(!std::filesystem::path(report).is_absolute()||std::filesystem::exists(report)))throw std::runtime_error("Use fresh absolute report path");
    for(size_t i=0;i<first.size();++i)same_inputs(first[i],second[i]);
    Session s(lfs::mac_preview::find_shaders({}),256u*1024*1024);nc::Foundation module(s,args.at("--shader-dir"));
    for(size_t i=0;i<first.size();++i)run(s,module,first[i],second[i]);
    const json result={{"schema","apple-cuda-normal-consistency-comparison-v1"},{"pinnedRevision",cf::pinned_ref},
        {"fixtures",{args.at("--fixture"),args.at("--fixture2")}},{"fixtureSha256",{args.at("--sha256"),args.at("--sha2562")}},
        {"checks",checks},{"failures",failures},{"comparedApplications",compared},{"explicitCoverageGaps",excluded},
        {"refusals",refusals},{"finiteComponents",components},{"rawBitDifferences",raw_differences},
        {"fullTrainingParity",false},{"cudaCheckpointTransfer",false},{"completeFixtureCoverage",false},
        {"tolerances",{{"normal",{3e-7,6e-5}},{"depth",{5e-7,1e-4}},{"alpha",{1e-6,1e-4}},{"loss",{3e-6,1e-4}},{"diagnostics",{4e-6,1e-5}}}},
        {"cases",records}};
    if(!report.empty()){std::ofstream f(report);f<<result.dump(2)<<'\n';if(!f)throw std::runtime_error("Could not write comparison report");}
    std::cout<<"DepthConsistency actual-CUDA: "<<checks<<" checks; "<<failures<<" failures; "<<components<<" finite components; "<<raw_differences<<" raw differences; "<<excluded<<" API gaps\n";
    return failures?1:0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 2;}}
