#include "mac_mask_cuda_fixture.hpp"
#include <iostream>
int main(int argc,char** argv) {
 try {
  if(argc!=2)return 2;
  const auto cases=mac_mask_cuda_fixture::load(argv[1]);
  std::size_t kernels=0,words=0;
  for(const auto& c:cases) {
   kernels+=c.kernel_executed;
   for(const auto* a:{&c.mask_words,&c.roi_bits,&c.alpha_bits,&c.image_gradient_bits,&c.background_bits,&c.photo_bits,&c.gradient_bits,&c.loss_bits,&c.prepared_bits,&c.partial_bits})words+=a->size();
   if(c.photo_bits.size()!=c.n || c.gradient_bits.size()!=c.n || c.loss_bits.size()!=1)throw std::runtime_error("shape");
  }
  if(cases.size()!=139 || kernels!=115)throw std::runtime_error("count");
  std::cout<<"PASS fixture load: "<<cases.size()<<" cases, "<<kernels<<" actual kernel cases, "<<words<<" raw words\n";
 } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
