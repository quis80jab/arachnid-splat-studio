/* SPDX-License-Identifier: GPL-3.0-or-later */
// Independent byte assembly for PARSER TESTS, not CUDA output or normal math.
#include "primitive_normal_compare.hpp"
#include <iostream>
#include <functional>
using namespace mac_primitive_normal_cuda_fixture;
namespace {
size_t checks=0;
void require(bool ok,const char* why){++checks;if(!ok)throw std::runtime_error(why);}
void refuses(const std::function<void()>& f){bool refused=false;try{f();}catch(const std::exception&){refused=true;}require(refused,"Corruption accepted");}
void put(std::vector<uint8_t>& b,uint32_t v){for(unsigned i=0;i<4;++i)b.push_back(uint8_t(v>>(i*8)));}
void set(std::vector<uint8_t>& b,size_t at,uint32_t v){for(unsigned i=0;i<4;++i)b.at(at+i)=uint8_t(v>>(i*8));}
std::vector<uint8_t> synthetic(uint32_t n=1,uint32_t count=1,uint32_t applications=1){
 std::vector<uint8_t> b;for(char c:std::string_view("LFPNTS01"))b.push_back(uint8_t(c));put(b,1);put(b,count);put(b,1);
 for(unsigned id=1;id<=3;++id)for(unsigned i=0;i<32;++i)b.push_back(uint8_t(id));
 for(uint32_t row=0;row<count;++row){std::string name="parser_"+std::to_string(row);put(b,uint32_t(name.size()));b.insert(b.end(),name.begin(),name.end());
  for(auto v:{n,0u,applications,0u,0u,(n+255)/256,0u,0u,0u})put(b,v);
  // Explicit independent wire extents, not the writer under test.
  const std::array<uint32_t,19> sizes{3*n,4*n,3*n,2*n,12,3,3*n,9*n,3*n,4*n,3*n,4*n,4*n,4*n,4*n,n,n,14*n,14*n};
  for(size_t a=0;a<sizes.size();++a){put(b,sizes[a]);for(size_t i=0;i<sizes[a];++i){uint32_t word=0;if(a==8||a==10)word=0x41880000;if(a==9||a==13||a==14)word=0x80000000;if(a>=17)word=0x41f80000;if(a==1&&i%4==0)word=0x3f800000;put(b,word);}}
 }return b;
}
Expected expected(const std::vector<uint8_t>& b){return {sha256(b),digest_hex(std::string(64,'1')),digest_hex(std::string(64,'2')),digest_hex(std::string(64,'3')),1,true};}
Expected wire_expected(const std::vector<uint8_t>& b){auto e=expected(b);e.request.fill(1);e.source.fill(2);e.policy.fill(3);return e;}
void accept(const std::vector<uint8_t>& b){auto x=parse(b,wire_expected(b));require(x.parser_test_only,"Synthetic identity");}
void reject(std::vector<uint8_t> b){refuses([&]{(void)parse(b,wire_expected(b));});}
}
int main(){try{
 require(sha256({})==digest_hex("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),"SHA empty");
 const std::string abc="abc";require(sha256({reinterpret_cast<const uint8_t*>(abc.data()),abc.size()})==digest_hex("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),"SHA abc");
 const std::string multi="abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";require(sha256({reinterpret_cast<const uint8_t*>(multi.data()),multi.size()})==digest_hex("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"),"SHA multiblock");
 std::vector<uint8_t> million(1000000,'a');require(sha256(million)==digest_hex("cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"),"SHA million");
 for(auto s:{"", "xx", "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA", "0000000000000000000000000000000000000000000000000000000000000000"})refuses([&]{(void)digest_hex(s);});
 auto base=synthetic();accept(base);accept(synthetic(2048,4));accept(synthetic(1,192));
 for(size_t i=0;i<base.size();++i)reject(std::vector<uint8_t>(base.begin(),base.begin()+i));
 for(auto [at,v]:std::vector<std::pair<size_t,uint32_t>>{{8,0},{8,2},{12,0},{12,193},{16,0},{16,2},{116,0},{116,129},{128,0},{128,2049},{132,2},{136,0},{136,3},{140,2},{144,2},{148,0},{152,1},{156,1},{160,1},{164,0xffffffffu}}){auto b=base;set(b,at,v);reject(b);}
 for(size_t at:{size_t(0),size_t(20),size_t(52),size_t(84)}){auto b=base;b[at]^=1;reject(b);}
 {auto b=base;b.push_back(0);reject(b);}
 {auto e=wire_expected(base);e.file[0]^=1;refuses([&]{(void)parse(base,e);});e=wire_expected(base);e.parser_test_only=false;refuses([&]{(void)parse(base,e);});}
 {auto b=synthetic(1,2);const size_t stride=(b.size()-116)/2;b[116+stride+4+7]='0';reject(b);}
 reject(synthetic(2048,5));reject(synthetic(1,129,2));reject(std::vector<uint8_t>(16u*1024*1024+1));
 // Mutate every byte with a recomputed digest. Some payload changes are valid;
 // parser must remain bounded/defined for all of them under ASan and UBSan.
 for(size_t i=0;i<base.size();++i){auto b=base;b[i]^=0xff;try{(void)parse(b,wire_expected(b));}catch(const std::exception&){}++checks;}
 auto c=parse(base,wire_expected(base)).cases[0];
 require(output_match(c,0,0x80000000,0x80000000,1),"Invisible seed bits");require(!output_match(c,0,0,0x80000000,1),"Invisible signed zero exact");
 c.tiles_words[0]=1;require(output_match(c,0,0,0x80000000,0),"Visible signed zero numerical");require(!output_match(c,0,0x7fc00000,0x7fc00000,0),"Finite only even identical NaN");
 require(output_match(c,0,std::bit_cast<uint32_t>(2e-6f),0,1),"First bound");require(!output_match(c,0,std::bit_cast<uint32_t>(3.5e-6f),0,1),"No first widening");require(output_match(c,0,std::bit_cast<uint32_t>(3.5e-6f),0,2),"Second frozen bound");
 c.quaternion_bits[0]=std::bit_cast<uint32_t>(2.f);require(!output_match(c,0,std::bit_cast<uint32_t>(2e-6f),0,1),"Norm scaled bound");
 c.quaternion_bits[0]=0;require(!output_match(c,0,0,0,1),"Invalid norm refuses");
 auto a=parse(base,wire_expected(base)),b=a;refuses([&]{validate_pair(a,b);});
 std::cout<<"PASS "<<checks<<" synthetic parser/hash/policy checks; CUDA=false Apple=false full_parity=false\n";return 0;
}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<" after "<<checks<<" checks\n";return 1;}}
