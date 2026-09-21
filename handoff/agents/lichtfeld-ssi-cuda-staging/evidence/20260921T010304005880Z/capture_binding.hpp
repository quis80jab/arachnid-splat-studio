// Actual capture binding; raw discrepancies remain in evidence.
#pragma once
#include "mac_ssi_depth_cuda_fixture.hpp"
namespace mac_ssi_depth_cuda_fixture {
inline constexpr const char* captured_binary = "/Users/ben/work/lichtfeld-ssi-cuda-staging/evidence/20260921T010304005880Z/fixtures-run-1.bin";
inline constexpr const char* captured_sha256 = "deb9c8532af9714d10805ca307194789fae3a5d70dfd739c03330667f3257bd8";
inline constexpr std::uint64_t captured_fnv64 = 16885891445396154685ull;
inline auto load_captured() { return load(captured_binary,captured_fnv64); }
}
