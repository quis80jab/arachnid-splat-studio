/* SPDX-License-Identifier: GPL-3.0-or-later */
#define NORMAL_LOSS_SOFT64_CPP
#include "normal_loss_soft64.slangh"
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
namespace {
size_t checks=0;
uint64_t bits(double x){return std::bit_cast<uint64_t>(x);}
void equal(uint64_t got,uint64_t expected,const char* op){
    ++checks;if(got!=expected){std::cerr<<op<<" got="<<std::hex<<got<<" expected="<<expected<<std::dec<<'\n';throw std::runtime_error("software binary64 mismatch");}
}
void pair(double a,double b){
    equal(sd_add(bits(a),bits(b)),bits(a+b),"add");equal(sd_sub(bits(a),bits(b)),bits(a-b),"sub");
    equal(sd_mul(bits(a),bits(b)),bits(a*b),"mul");if(b!=0)equal(sd_div(bits(a),bits(b)),bits(a/b),"div");
}
}
int main(){
    try{
        const std::vector<double> edge{0.,-0.,1.,-1.,16.,64.,.25,std::nextafter(16.,0.),std::nextafter(16.,32.),
            std::ldexp(1.,-300),std::ldexp(1.,300),1+std::ldexp(1.,-52),1+std::ldexp(1.,-51),
            -1-std::ldexp(1.,-52),std::ldexp(1.,-53),std::ldexp(1.,-54)};
        for(double a:edge)for(double b:edge)pair(a,b);
        uint64_t rng=0x4639bd819a267c5full;
        auto random=[&]{rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;return rng;};
        for(unsigned i=0;i<100000;++i){
            auto number=[&]{uint64_t v=random();int e=int(random()%801)-400;return std::bit_cast<double>((v&SD_SIGN)|(uint64_t(e+1023)<<52)|(v&SD_FRAC));};
            double a=number(),b=number();pair(a,b);
            equal(sd_to_f32(bits(a)),std::bit_cast<uint32_t>(float(a)),"double-to-float RNE");
            uint f=uint(random());if((f&0x7f800000u)==0x7f800000u)f^=0x00800000u;
            equal(sd_from_f32(f),bits(double(std::bit_cast<float>(f))),"float-to-double exact");
        }
        for(uint f:{0u,0x80000000u,1u,0x80000001u,0x7fffffu,0x800000u,0x7f7fffffu,0xff7fffffu}){
            equal(sd_from_f32(f),bits(double(std::bit_cast<float>(f))),"float conversion edge");
            equal(sd_to_f32(sd_from_f32(f)),f,"float roundtrip edge");
        }
        // Ties, carries, subnormal conversion, and exact 16 threshold in the
        // kernel cannot be approximated by a Float32 reduction.
        for(int e:{-151,-150,-149,-127,-126,0,127,128})for(int offset:{-1,0,1}){
            double a=std::ldexp(1.,e);if(offset)a=std::nextafter(a,offset<0?0.:std::numeric_limits<double>::infinity());
            equal(sd_to_f32(bits(a)),std::bit_cast<uint32_t>(float(a)),"conversion boundary");
        }
        double below=63*.25+double(std::nextafter(.25f,0.f));
        equal(sd_add(bits(63*.25),sd_from_f32(std::bit_cast<uint32_t>(std::nextafter(.25f,0.f)))),bits(below),"exact alpha gate");
        if(!(below<16 && float(below)==16))throw std::runtime_error("invalid gate fixture");
        std::cout<<"PASS software binary64 versus native IEEE double: "<<checks<<" exact-bit checks\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
