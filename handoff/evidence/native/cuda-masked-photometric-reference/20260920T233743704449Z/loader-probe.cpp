#include "mac_masked_photometric_cuda_fixture.hpp"
#include <iostream>
int main(int argc,char** argv){
    namespace f=mac_masked_photometric_cuda_fixture;
    try{
        if(argc==2){const auto v=f::load(argv[1]);(void)v;return 0;}
        const auto cases=f::load(f::binary_path);
        if(cases.size()!=105)return 2;
        unsigned actual=0,gradients=0;
        for(const auto& c:cases){actual+=c.kernel_executed;gradients+=c.gradient_authority;}
        if(actual!=98 || gradients!=93)return 3;
        std::cout<<"PASS standalone C++ loader: "<<cases.size()<<" cases; "<<actual<<" actual forward/scalar cases; "<<gradients<<" actual adjoints\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
