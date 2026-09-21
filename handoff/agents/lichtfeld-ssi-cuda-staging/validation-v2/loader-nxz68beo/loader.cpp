#include "capture_binding.hpp"
#include <iostream>
int main(int argc,char**argv) {
  try {
    if(argc!=1 && argc!=3)return 9;
    auto cases=argc==1?mac_ssi_depth_cuda_fixture::load_captured():
      mac_ssi_depth_cuda_fixture::load(argv[1],std::stoull(argv[2]));
    unsigned kernel=0,full=0,frozen=0,skips=0;
    for(const auto& c:cases){kernel+=c.kernel_executed;
      full+=c.kernel_executed && c.route==0;frozen+=c.route==1;skips+=!c.kernel_executed;}
    if(cases.size()!=128 || kernel!=123 || full!=121 || frozen!=2 || skips!=5)return 3;
    std::cout<<"PASS actual fixture: 128 cases, 123 kernel, 121 full, 2 frozen, 5 host skips\n";
    return 0;
  }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 2;}
}
