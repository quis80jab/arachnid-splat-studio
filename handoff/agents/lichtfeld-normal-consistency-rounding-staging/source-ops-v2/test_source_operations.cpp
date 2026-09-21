// CPU-only arithmetic/CAS mechanism checks; NOT an Apple/CUDA execution oracle.
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <iostream>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

uint32_t bits(float x){return std::bit_cast<uint32_t>(x);}
float value(uint32_t x){return std::bit_cast<float>(x);}
float ftz(float x){auto b=bits(x);return (b&0x7f800000u)==0?value(b&0x80000000u):x;}
float sum(float a,float b){return ftz(ftz(a)+ftz(b));}
void atomic_sum(std::atomic<uint32_t>& output,float term){
    auto expected=output.load(std::memory_order_relaxed);
    while(!output.compare_exchange_weak(expected,bits(sum(value(expected),term)),
                                       std::memory_order_relaxed,std::memory_order_relaxed)){}
}
size_t checks=0;
void require(bool pass){++checks;if(!pass)throw std::runtime_error("CPU source-operation check failed");}
int main(){try{
    // Separate division versus reciprocal multiplication, without fast-math or
    // contraction. These are CPU witnesses, not asserted NVIDIA scalar outputs.
    for(auto words: {std::array<uint32_t,4>{974234292,747420874,1292137582,1292137581},
                    std::array<uint32_t,4>{1069547520,1065353215,1069547521,1069547522}}){
        volatile float a=value(words[0]),b=value(words[1]);
        volatile float reciprocal=ftz(1.f/ftz(b));
        require(bits(ftz(ftz(a)/ftz(b)))==words[2]);
        require(bits(ftz(ftz(a)*reciprocal))==words[3]);
    }
    // Concurrency property of float-bit CAS: a result must be a legal serial
    // execution containing each submitted add exactly once. No CUDA schedule
    // or deterministic output is expected for the cancellation example.
    for(const auto& terms:{std::vector<float>{1,2,4,8},
                           std::vector<float>{-555.5556030273438f,555.5556030273438f,-1.5789839380886406e-5f}}){
        const float seed=terms.size()==4?.125f:-.02f;
        std::vector<size_t> order;for(size_t i=0;i<terms.size();++i)order.push_back(i);
        std::set<uint32_t> allowed;
        do{float s=seed;for(auto i:order)s=sum(s,terms[i]);allowed.insert(bits(s));}
        while(std::next_permutation(order.begin(),order.end()));
        for(unsigned run=0;run<8;++run){
            std::atomic<uint32_t> output{bits(seed)};
            std::vector<std::thread> workers;
            for(float term:terms)workers.emplace_back([&output,term]{atomic_sum(output,term);});
            for(auto& worker:workers)worker.join();
            require(allowed.contains(output.load()));
        }
    }
    std::atomic<uint32_t> untouched{0x80000000u};
    require(untouched.load()==0x80000000u); // No source contributor preserves seed.
    atomic_sum(untouched,0.f);require(untouched.load()==0); // IEEE signed-zero add.
    std::cout<<"CPU-only source operations: "<<checks<<" checks; no GPU/CUDA execution\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
