/* SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "mac_primitive_normal_cuda_fixture.hpp"
#include <cmath>
namespace mac_primitive_normal_cuda_fixture {
// Frozen delivery bounds, independent of case names and observed CUDA errors.
inline double quaternion_norm(const Case& c,size_t row){
 double squared=0;for(size_t j=0;j<4;++j){double v=std::bit_cast<float>(c.quaternion_bits[4*row+j]);squared+=v*v;}return std::sqrt(squared);
}
inline bool numerical_match(uint32_t actual,uint32_t reference,double atol,double rtol){
 const double a=std::bit_cast<float>(actual),b=std::bit_cast<float>(reference);
 return std::isfinite(a)&&std::isfinite(b)&&std::isfinite(atol)&&atol>=0&&std::abs(a-b)<=atol+rtol*std::abs(b);
}
inline bool output_match(const Case& c,size_t index,uint32_t actual,uint32_t reference,unsigned application){
 const size_t row=index/(application?4:3);
 if(!(c.tiles_words[2*row]|c.tiles_words[2*row+1]))return actual==reference;
 if(!application)return numerical_match(actual,reference,3e-6,3e-5);
 const double norm=quaternion_norm(c,row);
 if(!std::isfinite(norm)||norm<=0)return false;
 return numerical_match(actual,reference,(application==1?3e-6:4e-6)/norm,application==1?4e-5:5e-5);
}
}
