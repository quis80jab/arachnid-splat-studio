#include "capture_binding.hpp"
#include <iostream>
int main(){try{auto a=primitive_normal_capture::load_run_1(),b=primitive_normal_capture::load_run_2();mac_primitive_normal_cuda_fixture::validate_pair(a,b);std::cout<<"PASS actual captured pair: cases="<<a.cases.size()<<"+"<<b.cases.size()<<" CPU_parser_only=true Apple_execution=false full_parity=false\n";return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
