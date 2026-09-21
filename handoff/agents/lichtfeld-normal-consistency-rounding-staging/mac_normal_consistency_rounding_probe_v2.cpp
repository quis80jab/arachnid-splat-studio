/* SPDX-License-Identifier: GPL-3.0-or-later */
// Diagnostic only; requires explicit --execute-gpu. Never run without GPU grant.
#include "training/vulkan/runtime.hpp"
#include "mac_normal_consistency_cuda_fixture.hpp"
#include <nlohmann/json.hpp>
#include <array>
#include <bit>
#include <chrono>
#include <iostream>
#include <map>
#include <set>
using namespace lfs::training::vulkan;
namespace cf=mac_normal_consistency_cuda_fixture;
using nlohmann::json;
namespace {
struct Push{uint32_t pixels,groups,has_roi,width,height;float inv,fx,fy,cx,cy;};
static_assert(sizeof(Push)==40);
float val(uint32_t x){return std::bit_cast<float>(x);}
void upload(Session& s,Buffer<float>& b,const std::vector<uint32_t>& bits){std::vector<float> v;for(auto x:bits)v.push_back(val(x));s.upload(b,v);}
}
int main(int argc,char** argv){try{
    std::map<std::string,std::string> args;bool execute=false;
    for(int i=1;i<argc;++i){std::string k=argv[i];if(k=="--execute-gpu"){execute=true;continue;}
        if((k!="--fixture"&&k!="--fnv64"&&k!="--shader-dir"&&k!="--renderer-shader-dir"&&k!="--report")||i+1==argc||args.contains(k))throw std::runtime_error("invalid arguments");args[k]=argv[++i];}
    if(!execute||args.size()!=5)throw std::runtime_error("GPU grant and --execute-gpu --fixture ABS --fnv64 N --shader-dir ABS --renderer-shader-dir ABS --report NEW_ABS required");
    for(const auto& key:{"--fixture","--shader-dir","--renderer-shader-dir","--report"})if(!std::filesystem::path(args.at(key)).is_absolute())throw std::runtime_error("absolute paths required");
    if(std::filesystem::exists(args.at("--report")))throw std::runtime_error("report exists; preserve evidence");
    const auto cases=cf::load(args.at("--fixture"),std::stoull(args.at("--fnv64")));
    const std::set<std::string> selected{"small_depth_exact_seeded","cross_boundary_near","ordinary_w0_11x12"};
    std::vector<const cf::Case*> todo;for(const auto& c:cases)if(selected.contains(c.name)){
        if(c.route||!c.kernel_executed||c.width*c.height>256)throw std::runtime_error("bounded full-kernel fixture required");todo.push_back(&c);}
    if(todo.size()!=selected.size())throw std::runtime_error("missing selected case");
    json results=json::array();std::string device;size_t peak=0;
    {Session s(args.at("--renderer-shader-dir"),32u*1024*1024);device=s.device_name();
    for(const std::string name:{"baseline","candidate"})s.pipeline.kernel(name,std::filesystem::path(args.at("--shader-dir"))/("rounding_probe_"+name+".spv"),6);
    auto& n=s.buffers["n"];auto& d=s.buffers["d"];auto& a=s.buffers["a"];auto& w=s.buffers["w"];auto& out=s.buffers["out"];auto& status=s.buffers["status"];
    for(const auto* c:todo){const size_t pixels=c->width*c->height;
        upload(s,n,c->normal_bits);upload(s,d,c->depth_bits);upload(s,a,c->alpha_bits);upload(s,w,c->roi_bits);
        const Push p{uint32_t(pixels),1,c->weighted,c->width,c->height,val(c->finals_bits[4]),val(c->fx_bits),val(c->fy_bits),val(c->cx_bits),val(c->cy_bits)};
        for(const std::string name:{"baseline","candidate"})for(int repeat=1;repeat<=2;++repeat){s.clear(out,128*pixels);s.clear(status,1);
            {DeviceGuard batch(&s.pipeline);s.pipeline.dispatch(name,{{256,256}},&p,sizeof(p),{{n.deviceBuffer,Access::ComputeRead},{d.deviceBuffer,Access::ComputeRead},{a.deviceBuffer,Access::ComputeRead},{w.deviceBuffer,Access::ComputeRead},{out.deviceBuffer,Access::ComputeWrite},{status.deviceBuffer,Access::ComputeReadWrite}});}
            const auto raw=s.read(out);std::vector<uint32_t> words;for(size_t i=0;i<64*pixels;++i){words.push_back(std::bit_cast<uint32_t>(raw[2*i]));if(std::bit_cast<uint32_t>(raw[2*i+1]))throw std::runtime_error("unexpected high output word");}
            results.push_back({{"name",c->name},{"shader",name},{"repeat",repeat},{"status",std::bit_cast<uint32_t>(s.read(status)[0])},{"frozenInvNormBits",c->finals_bits[4]},{"words",words}});
        }
    }
    peak=s.peak_bytes();std::cout<<"Device phase complete; Session teardown releases all owned device resources\n";
    }
    std::ofstream f(args.at("--report"));f<<json({{"schema","normal-consistency-rounding-apple-probe-v2"},{"authority","actual Apple diagnostic kernel, source sampler with authored frozen normalization and trace outputs; not CUDA"},{"device",device},{"peakSessionBytes",peak},{"records",results}}).dump()<<'\n';if(!f)throw std::runtime_error("report write");return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
