// Actual CUDA capture binding; preserve both repeats and all discrepancies.
#pragma once
#include "mac_normal_consistency_cuda_fixture.hpp"
namespace mac_normal_consistency_cuda_fixture {
inline constexpr const char* captured_binary = "/Users/ben/work/lichtfeld-normal-consistency-cuda-staging/evidence/20260921T014159930094Z/fixtures-run-1.bin";
inline constexpr const char* captured_sha256 = "a9ad8da50eef6d0eeefb461e920115daf4247cf1e071f31ced8e29114a6bb669";
inline constexpr std::uint64_t captured_fnv64 = 17612836410702631837ull;
inline auto load_captured() {return load(captured_binary,captured_fnv64);}
}
