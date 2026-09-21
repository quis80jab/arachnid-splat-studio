// EXPERIMENTAL authored repair: full active 32-lane SIMD group only.
inline uint simd_ballot(bool p) { return uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(p))); }
inline bool simd_all(bool p) { return metal::simd_all(p); }
inline bool simd_any(bool p) { return metal::simd_any(p); }
inline uint simd_shuffle(uint v, uint lane) { return metal::simd_shuffle(v, lane); }
inline uint simd_shuffle_up(uint v, uint d) { return metal::simd_shuffle_up(v, d); }
inline uint simd_shuffle_down(uint v, uint d) { return metal::simd_shuffle_down(v, d); }
inline uint simd_shuffle_xor(uint v, uint mask) { return metal::simd_shuffle_xor(v, mask); }
