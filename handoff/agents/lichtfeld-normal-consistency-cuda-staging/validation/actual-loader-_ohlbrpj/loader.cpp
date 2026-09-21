#include "capture_binding.hpp"
#include <iostream>
int main(int argc,char**argv){try{
 if(argc!=1 && argc!=3)return 9;
 auto cases=argc==1?mac_normal_consistency_cuda_fixture::load_captured():
     mac_normal_consistency_cuda_fixture::load(argv[1],std::stoull(argv[2]));
 unsigned executed=0,frozen=0,skips=0;
 for(const auto& c:cases){executed+=c.kernel_executed;frozen+=c.route==1;skips+=!c.kernel_executed;}
 if(cases.size()!=119 || executed!=114 || frozen!=4 || skips!=5 || cases[0].grad_depth_bits.at(14)!=0xbca4211du)return 3;
 std::cout<<"PASS actual fixture: 119 cases / 114 kernel / 4 frozen / 5 host skips; gradD14=0xbca4211d\n";
 return 0;}catch(const std::exception&e){std::cerr<<e.what();return 2;}}
