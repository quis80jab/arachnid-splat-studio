#include "mac_normal_consistency_cuda_fixture.hpp"
#include <iostream>
int main(int argc,char**argv){try{if(argc!=3)return 9;auto c=mac_normal_consistency_cuda_fixture::load(argv[1],std::stoull(argv[2]));
std::cout<<c.size()<<" cases parsed; no GPU initialized\n";return 0;}catch(const std::exception& e){std::cerr<<e.what();return 2;}}
