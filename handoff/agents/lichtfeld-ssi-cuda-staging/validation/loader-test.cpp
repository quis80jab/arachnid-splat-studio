#include "mac_ssi_depth_cuda_fixture.hpp"
#include <iostream>
int main(int argc,char**argv){try{auto x=mac_ssi_depth_cuda_fixture::load(argv[1],std::stoull(argv[2]));
if(argc!=3 || x.size()!=1 || x[0].kernel_executed!=0)return 3;
std::cout<<"PASS parser-only canary transport; no CUDA evidence\n";return 0;}catch(const std::exception& e){std::cerr<<e.what();return 2;}}
