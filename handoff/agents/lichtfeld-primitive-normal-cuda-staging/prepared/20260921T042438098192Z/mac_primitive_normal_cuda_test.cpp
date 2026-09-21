/* SPDX-License-Identifier: GPL-3.0-or-later */
// CPU parser executable never creates a Session. GPU executable requires a binding
// generated only after two actual captures pass the offline audit. No golden math
// in this file: the immutable independent CPU/FD test remains a separate test.
#include "primitive_normal_compare.hpp"
#include <iostream>
#include <string_view>
namespace fixture=mac_primitive_normal_cuda_fixture;
#ifdef PRIMITIVE_NORMAL_CUDA_PARSER_ONLY
int main(int argc,char** argv){
 try{
  if(argc!=9 || std::string_view(argv[1])!="--synthetic-parser-only")throw std::invalid_argument("Usage: --synthetic-parser-only file fileSHA requestSHA sourceSHA policySHA repeat synthetic|actual-envelope-only");
  const std::string_view mode=argv[8];
  if(mode!="synthetic"&&mode!="actual-envelope-only")throw std::invalid_argument("Parser-only label");
  const std::string_view repeat=argv[7];if(repeat!="1"&&repeat!="2")throw std::invalid_argument("Repeat");
  const fixture::Expected expected{fixture::digest_hex(argv[3]),fixture::digest_hex(argv[4]),fixture::digest_hex(argv[5]),fixture::digest_hex(argv[6]),repeat=="1"?1u:2u,mode=="synthetic"};
  const auto result=fixture::load(argv[2],expected);
  std::cout<<"parser_only=true cuda_executed=false apple_executed=false full_parity=false cases="<<result.cases.size()<<" synthetic="<<result.parser_test_only<<'\n';return 0;
 }catch(const std::exception& e){std::cerr<<"REFUSED: "<<e.what()<<'\n';return 2;}
}
#else
#ifndef PRIMITIVE_NORMAL_HEADER
#define PRIMITIVE_NORMAL_HEADER "reviewed/primitive_normal.hpp"
#endif
#include PRIMITIVE_NORMAL_HEADER
#ifdef PRIMITIVE_NORMAL_CUDA_SYNTAX_ONLY
namespace primitive_normal_capture {
inline fixture::Capture load_run_1(){throw std::runtime_error("Syntax-only; no CUDA binding");}
inline fixture::Capture load_run_2(){throw std::runtime_error("Syntax-only; no CUDA binding");}
}
#else
#include "capture_binding.hpp"
#endif
namespace {
using namespace lfs::training::vulkan;
namespace pn=lfs::training::vulkan::primitive_normal;
std::vector<float> floats(const std::vector<uint32_t>& words){std::vector<float> v;v.reserve(words.size());for(auto w:words)v.push_back(std::bit_cast<float>(w));return v;}
std::vector<uint32_t> words(const std::vector<float>& v){std::vector<uint32_t> w;w.reserve(v.size());for(float f:v)w.push_back(std::bit_cast<uint32_t>(f));return w;}
struct Runner {
 Session& s;pn::Foundation& foundation;std::ostream& log;size_t checks=0,failures=0,differences=0;
 void check(bool good,const fixture::Case& c,uint32_t repeat,std::string_view what){++checks;if(!good){++failures;log<<"{\"kind\":\"failure\",\"case\":\""<<c.name<<"\",\"repeat\":"<<repeat<<",\"check\":\""<<what<<"\"}\n";}}
 void compare(const fixture::Case& c,uint32_t repeat,const std::vector<uint32_t>& actual,const std::vector<uint32_t>& expected,unsigned application,bool exact=false){
  check(actual.size()==expected.size(),c,repeat,"output_extent");if(actual.size()!=expected.size())return;
  for(size_t i=0;i<actual.size();++i){const bool ok=exact?actual[i]==expected[i]:fixture::output_match(c,i,actual[i],expected[i],application);++checks;if(!ok)++failures;
   if(actual[i]!=expected[i]||!ok){++differences;log<<"{\"kind\":\"word\",\"case\":\""<<c.name<<"\",\"repeat\":"<<repeat<<",\"application\":"<<application<<",\"index\":"<<i<<",\"native_bits\":"<<actual[i]<<",\"cuda_or_seed_bits\":"<<expected[i]<<",\"pass\":"<<(ok?"true":"false")<<",\"exact\":"<<(exact?"true":"false")<<"}\n";}
  }
 }
 template<class F> bool invoke(F&& f){try{f();return true;}catch(const std::runtime_error& e){if(std::string_view(e.what()).starts_with("Primitive normal refused input/arithmetic/visibility state"))return false;throw;}}
 void run(const fixture::Capture& capture){
  for(const auto& c:capture.cases){
   const std::array<std::string,8> names{"oracle_scale","oracle_q","oracle_mean","oracle_tiles","oracle_W","oracle_center","oracle_g","oracle_M"};
   const std::array<const std::vector<uint32_t>*,8> source{&c.scales_bits,&c.quaternion_bits,&c.means_bits,&c.tiles_words,&c.camera_bits,&c.center_bits,&c.grad_normal_bits,&c.matrix_bits};
   for(size_t i=0;i<names.size();++i)s.upload(s.buffers[names[i]],floats(*source[i]));
   auto& normal=s.buffers["oracle_normal"];auto& dq=s.buffers["oracle_dq"];
   s.upload(normal,floats(c.seed_normal_bits));s.upload(dq,floats(c.seed_quaternion_bits));
   pn::Inputs input{s.buffers[names[0]],s.buffers[names[1]],s.buffers[names[2]],s.buffers[names[3]],s.buffers[names[4]],s.buffers[names[5]],{c.n}};
   const bool forward=invoke([&]{foundation.forward(input,normal);});check(forward==!c.native_forward_refusal,c,capture.repeat,"forward_declared_outcome");
   compare(c,capture.repeat,words(s.read(normal)),forward?c.normal_bits:c.seed_normal_bits,0,!forward);
   compare(c,capture.repeat,words(s.read(dq)),c.seed_quaternion_bits,1,true);
   for(unsigned application=1;application<=c.applications;++application){
    const auto before=words(s.read(dq));const auto normal_before=words(s.read(normal));
    const bool backward=invoke([&]{foundation.backward(input,s.buffers[names[6]],static_cast<pn::AdjointMode>(c.mode),dq,c.mode?&s.buffers[names[7]]:nullptr);});
    check(backward==!c.native_backward_refusal,c,capture.repeat,"backward_declared_outcome");
    compare(c,capture.repeat,words(s.read(dq)),backward?(application==1?c.first_accumulation_bits:c.accumulation_bits):before,application,!backward);
    compare(c,capture.repeat,words(s.read(normal)),normal_before,0,true);
   }
   for(size_t i=0;i<names.size();++i)check(words(s.read(s.buffers[names[i]]))==*source[i],c,capture.repeat,"input_preserved");
   if(!log)throw std::runtime_error("Report write failed; cannot retain all differences");
  }
 }
};
}
int main(int argc,char** argv){
 try{
  if(argc!=5 || std::string_view(argv[1])!="--shader-dir" || std::string_view(argv[3])!="--report")throw std::invalid_argument("Usage: --shader-dir directory --report new-jsonl-path");
  const auto a=primitive_normal_capture::load_run_1(),b=primitive_normal_capture::load_run_2();fixture::validate_pair(a,b);
  std::ofstream log(argv[4],std::ios::out|std::ios::noreplace);if(!log)throw std::runtime_error("Exclusive report creation failed");
  Session session(lfs::mac_preview::find_shaders({}),64u*1024*1024);pn::Foundation foundation(session,argv[2]);Runner runner{session,foundation,log};
  runner.run(a);runner.run(b);
  log<<"{\"kind\":\"summary\",\"checks\":"<<runner.checks<<",\"failures\":"<<runner.failures<<",\"raw_differences\":"<<runner.differences<<",\"apple_executed\":true,\"cuda_runs_compared\":2,\"full_parity\":false}\n";log.flush();if(!log)throw std::runtime_error("Report write failed");
  std::cout<<"native comparisons="<<runner.checks<<" failures="<<runner.failures<<" raw_differences="<<runner.differences<<" full_parity=false\n";return runner.failures?1:0;
 }catch(const std::exception& e){std::cerr<<"REFUSED/FAILED: "<<e.what()<<'\n';return 2;}
}
#endif
