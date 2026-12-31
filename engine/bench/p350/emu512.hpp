// bench/p350/emu512.hpp - the AVX-512 intrinsics iq_vbmi.cpp and iq_avx512.cpp use, written out lane by lane from Intel's definitions: their
// arithmetic can be compared bit for bit on a machine without AVX-512 (iqv_parity.cpp, compiled with -DSTRATA_EMU512).  Not for speed.
#pragma once
#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <cstring>

struct alignas(64) emu512i {
    union { uint8_t b[64]; int8_t sb[64]; uint16_t w[32]; int16_t sw[32]; uint32_t d[16]; int32_t sd[16]; uint64_t q[8]; int64_t sq[8]; };
};
struct alignas(64) emu512 { float f[16]; };
#define EL(n) for (int i = 0; i < (n); ++i)
#define E1 static inline emu512i
#define M(k, i) (((k) >> (i)) & 1)
E1 e_load(const void* p) { emu512i r; std::memcpy(&r, p, 64); return r; }
static inline void e_store(void* p, emu512i a) { std::memcpy(p, &a, 64); }
E1 e_zero() { emu512i r; std::memset(&r, 0, 64); return r; }
E1 e_set1_8(char v) { emu512i r; EL(64) r.sb[i] = v; return r; }
E1 e_set1_16(short v) { emu512i r; EL(32) r.sw[i] = v; return r; }
E1 e_set1_32(int v) { emu512i r; EL(16) r.sd[i] = v; return r; }
E1 e_set1_64(long long v) { emu512i r; EL(8) r.sq[i] = v; return r; }
E1 e_mask_set1_32(emu512i s, unsigned k, int v) { EL(16) if (M(k, i)) s.sd[i] = v; return s; }
E1 e_permi2b(emu512i a, emu512i x, emu512i b) { emu512i r; EL(64) { const int j = x.b[i] & 127; r.b[i] = j < 64 ? a.b[j] : b.b[j - 64]; } return r; }
E1 e_permi2w(emu512i a, emu512i x, emu512i b) { emu512i r; EL(32) { const int j = x.w[i] & 63; r.w[i] = j < 32 ? a.w[j] : b.w[j - 32]; } return r; }
E1 e_permi2q(emu512i a, emu512i x, emu512i b) { emu512i r; EL(8) { const int j = (int) (x.q[i] & 15); r.q[i] = j < 8 ? a.q[j] : b.q[j - 8]; } return r; }
E1 e_permb(emu512i x, emu512i a) { emu512i r; EL(64) r.b[i] = a.b[x.b[i] & 63]; return r; }
E1 e_permw(emu512i x, emu512i a) { emu512i r; EL(32) r.w[i] = a.w[x.w[i] & 31]; return r; }
E1 e_permq(emu512i x, emu512i a) { emu512i r; EL(8) r.q[i] = a.q[x.q[i] & 7]; return r; }
E1 e_blend8(uint64_t k, emu512i a, emu512i b) { EL(64) if (M(k, i)) a.b[i] = b.b[i]; return a; }
E1 e_blend16(uint32_t k, emu512i a, emu512i b) { EL(32) if (M(k, i)) a.w[i] = b.w[i]; return a; }
static inline uint64_t e_movemask8(emu512i a) { uint64_t k = 0; EL(64) k |= (uint64_t) (a.b[i] >> 7) << i; return k; }
static inline uint32_t e_movemask16(emu512i a) { uint32_t k = 0; EL(32) k |= (uint32_t) (a.w[i] >> 15) << i; return k; }
E1 e_or(emu512i a, emu512i b) { EL(8) a.q[i] |= b.q[i]; return a; }
E1 e_and(emu512i a, emu512i b) { EL(8) a.q[i] &= b.q[i]; return a; }
static inline uint32_t e_test16(emu512i a, emu512i b) { uint32_t k = 0; EL(32) k |= (uint32_t) ((a.w[i] & b.w[i]) != 0) << i; return k; }
E1 e_unpacklo8(emu512i a, emu512i b) { emu512i r; EL(64) { const int l = i & 48, j = i & 15; r.b[i] = (j & 1 ? b : a).b[l + j / 2]; } return r; }
E1 e_unpackhi8(emu512i a, emu512i b) { emu512i r; EL(64) { const int l = i & 48, j = i & 15; r.b[i] = (j & 1 ? b : a).b[l + 8 + j / 2]; } return r; }
E1 e_shuffle8(emu512i a, emu512i x) { emu512i r; EL(64) r.b[i] = x.b[i] & 128 ? 0 : a.b[(i & 48) + (x.b[i] & 15)]; return r; }
E1 e_shuffle32(emu512i a, int m) { emu512i r; EL(16) r.d[i] = a.d[(i & 12) + ((m >> (2 * (i & 3))) & 3)]; return r; }
E1 e_zext8_16(__m256i a) { uint8_t v[32]; std::memcpy(v, &a, 32); emu512i r; EL(32) r.w[i] = v[i]; return r; }
E1 e_zext8_32(__m128i a) { uint8_t v[16]; std::memcpy(v, &a, 16); emu512i r; EL(16) r.d[i] = v[i]; return r; }
E1 e_sll16(emu512i a, int n) { EL(32) a.w[i] = (uint16_t) (a.w[i] << n); return a; }
E1 e_srl16(emu512i a, int n) { EL(32) a.w[i] = (uint16_t) (a.w[i] >> n); return a; }
E1 e_tern(emu512i a, emu512i b, emu512i c, int t) { emu512i r; EL(8) { r.q[i] = 0; for (int j = 0; j < 64; ++j) r.q[i] |= (uint64_t) ((t >> (M(a.q[i], j) * 4 + M(b.q[i], j) * 2 + M(c.q[i], j))) & 1) << j; } return r; }
E1 e_multishift(emu512i c, emu512i a) { emu512i r; EL(64) { const uint64_t q = a.q[i / 8]; const int s = c.b[i] & 63; r.b[i] = (uint8_t) (s ? (q >> s) | (q << (64 - s)) : q); } return r; }
static inline __m256i e_multishift256(__m256i c, __m256i a) { emu512i x = e_zero(), y = e_zero(); std::memcpy(&x, &c, 32); std::memcpy(&y, &a, 32); x = e_multishift(x, y); __m256i r; std::memcpy(&r, &x, 32); return r; }
static inline __m256i e_affine256(__m256i x, __m256i m, int imm) {
    uint8_t v[32], a[32]; std::memcpy(v, &x, 32); std::memcpy(a, &m, 32);
    EL(32) { uint8_t o = 0; for (int j = 0; j < 8; ++j) o |= (uint8_t) (((__builtin_popcount(a[(i & 24) + 7 - j] & v[i]) & 1) ^ ((imm >> j) & 1)) << j); v[i] = o; }
    __m256i r; std::memcpy(&r, v, 32); return r;
}
static inline __m256i e_popcnt32_256(__m256i x) { uint32_t v[8]; std::memcpy(v, &x, 32); EL(8) v[i] = (uint32_t) __builtin_popcount(v[i]); __m256i r; std::memcpy(&r, v, 32); return r; }
static inline __m128i e_trunc32_8_256(__m256i x) { uint32_t v[8]; std::memcpy(v, &x, 32); uint8_t o[16] = {}; EL(8) o[i] = (uint8_t) v[i]; __m128i r; std::memcpy(&r, o, 16); return r; }
static inline __m256i e_trunc16_8(emu512i a) { uint8_t v[32]; EL(32) v[i] = (uint8_t) a.w[i]; __m256i r; std::memcpy(&r, v, 32); return r; }
static inline __m256i e_trunc64_32(emu512i a) { uint32_t v[8]; EL(8) v[i] = (uint32_t) a.q[i]; __m256i r; std::memcpy(&r, v, 32); return r; }
E1 e_mask_sub8(emu512i s, uint64_t k, emu512i a, emu512i b) { EL(64) if (M(k, i)) s.b[i] = (uint8_t) (a.b[i] - b.b[i]); return s; }
E1 e_mask_sub16(emu512i s, uint32_t k, emu512i a, emu512i b) { EL(32) if (M(k, i)) s.w[i] = (uint16_t) (a.w[i] - b.w[i]); return s; }
E1 e_mask_add32(emu512i s, unsigned k, emu512i a, emu512i b) { EL(16) if (M(k, i)) s.d[i] = a.d[i] + b.d[i]; return s; }
E1 e_abs8(emu512i a) { EL(64) a.b[i] = (uint8_t) (a.sb[i] < 0 ? -a.sb[i] : a.sb[i]); return a; }
E1 e_xor(emu512i a, emu512i b) { EL(8) a.q[i] ^= b.q[i]; return a; }
E1 e_maddubs(emu512i a, emu512i b) { emu512i r; EL(32) { const int s = a.b[2 * i] * b.sb[2 * i] + a.b[2 * i + 1] * b.sb[2 * i + 1]; r.sw[i] = (int16_t) (s > 32767 ? 32767 : s < -32768 ? -32768 : s); } return r; }
E1 e_dpwssd(emu512i s, emu512i a, emu512i b) { EL(16) s.d[i] += (uint32_t) (a.sw[2 * i] * b.sw[2 * i]) + (uint32_t) (a.sw[2 * i + 1] * b.sw[2 * i + 1]); return s; }
E1 e_dpbusd(emu512i s, emu512i a, emu512i b) { EL(16) for (int j = 0; j < 4; ++j) s.d[i] += (uint32_t) (a.b[4 * i + j] * b.sb[4 * i + j]); return s; }
static inline __m256i e_mask_sub8_256(__m256i s, uint32_t k, __m256i a, __m256i b) { uint8_t v[32], x[32], y[32]; std::memcpy(v, &s, 32); std::memcpy(x, &a, 32); std::memcpy(y, &b, 32); EL(32) if (M(k, i)) v[i] = (uint8_t) (x[i] - y[i]); std::memcpy(&s, v, 32); return s; }
static inline __m256i e_dpbusd256(__m256i s, __m256i a, __m256i b) { emu512i x = e_zero(), y = e_zero(), z = e_zero(); std::memcpy(&x, &s, 32); std::memcpy(&y, &a, 32); std::memcpy(&z, &b, 32); x = e_dpbusd(x, y, z); std::memcpy(&s, &x, 32); return s; }
static inline __m256i e_low256(emu512i a) { __m256i r; std::memcpy(&r, &a, 32); return r; }
E1 e_from256(__m256i a) { emu512i r = e_zero(); std::memcpy(&r, &a, 32); return r; }
static inline __m256i e_extract256(emu512i a, int h) { __m256i r; std::memcpy(&r, a.b + 32 * h, 32); return r; }
E1 e_insert256(emu512i a, __m256i b, int h) { std::memcpy(a.b + 32 * h, &b, 32); return a; }
E1 e_bcast128(__m128i a) { emu512i r; EL(4) std::memcpy(r.b + 16 * i, &a, 16); return r; }
E1 e_gather64(__m256i x, const void* p, int sc) { int32_t v[8]; std::memcpy(v, &x, 32); emu512i r; EL(8) std::memcpy(&r.q[i], (const char*) p + (int64_t) v[i] * sc, 8); return r; }
E1 e_gather32(emu512i x, const void* p, int sc) { emu512i r; EL(16) std::memcpy(&r.d[i], (const char*) p + (int64_t) x.sd[i] * sc, 4); return r; }
template <typename... A> E1 e_setr64(A... a) { emu512i r; const long long v[8] = {(long long) a...}; std::memcpy(&r, v, 64); return r; }
template <typename... A> E1 e_set64(A... a) { emu512i r; const long long v[8] = {(long long) a...}; EL(8) r.sq[i] = v[7 - i]; return r; }
template <typename... A> E1 e_set32(A... a) { emu512i r; const int v[16] = {(int) a...}; EL(16) r.sd[i] = v[15 - i]; return r; }
template <typename... A> E1 e_set16(A... a) { emu512i r; const short v[32] = {(short) a...}; EL(32) r.sw[i] = v[31 - i]; return r; }
static inline emu512 e_fzero() { emu512 r; EL(16) r.f[i] = 0.f; return r; }
static inline emu512 e_fset1(float v) { emu512 r; EL(16) r.f[i] = v; return r; }
static inline emu512 e_cvt(emu512i a) { emu512 r; EL(16) r.f[i] = (float) a.sd[i]; return r; }
static inline emu512 e_fma(emu512 a, emu512 b, emu512 c) { EL(16) a.f[i] = std::fma(a.f[i], b.f[i], c.f[i]); return a; }
static inline float e_reduce(emu512 a) {   // GCC's _mm512_reduce_add_ps: halves, then halves again, then (3 + 1) + (2 + 0)
    float h[8], q[4]; EL(8) h[i] = a.f[8 + i] + a.f[i]; EL(4) q[i] = h[4 + i] + h[i];
    return (q[2] + q[0]) + (q[3] + q[1]);
}
E1 e_add32(emu512i a, emu512i b) { EL(16) a.d[i] += b.d[i]; return a; }
E1 e_unpacklo64(emu512i a, emu512i b) { emu512i r; EL(8) r.q[i] = (i & 1 ? b : a).q[i & 6]; return r; }
E1 e_unpackhi64(emu512i a, emu512i b) { emu512i r; EL(8) r.q[i] = (i & 1 ? b : a).q[(i & 6) + 1]; return r; }
E1 e_shuffle_lanes(emu512i a, emu512i b, int m) { emu512i r; EL(8) r.q[i] = (i < 4 ? a : b).q[2 * ((m >> (2 * (i / 2))) & 3) + (i & 1)]; return r; }
static inline emu512 e_loadps(const float* p) { emu512 r; std::memcpy(&r, p, 64); return r; }
static inline emu512 e_mulps(emu512 a, emu512 b) { EL(16) a.f[i] *= b.f[i]; return a; }
#undef EL
#undef E1
#undef M
#define __m512i emu512i
#define __m512 emu512
#define _mm512_loadu_si512 e_load
#define _mm512_load_si512 e_load
#define _mm512_storeu_si512 e_store
#define _mm512_setzero_si512 e_zero
#define _mm512_setzero_ps e_fzero
#define _mm512_set1_epi8 e_set1_8
#define _mm512_set1_epi16 e_set1_16
#define _mm512_set1_epi32 e_set1_32
#define _mm512_set1_epi64 e_set1_64
#define _mm512_mask_set1_epi32 e_mask_set1_32
#define _mm512_set1_ps e_fset1
#define _mm512_permutex2var_epi8 e_permi2b
#define _mm512_permutex2var_epi16 e_permi2w
#define _mm512_permutex2var_epi64 e_permi2q
#define _mm512_permutexvar_epi8 e_permb
#define _mm512_permutexvar_epi16 e_permw
#define _mm512_permutexvar_epi64 e_permq
#define _mm512_mask_blend_epi8 e_blend8
#define _mm512_mask_blend_epi16 e_blend16
#define _mm512_movepi8_mask e_movemask8
#define _mm512_movepi16_mask e_movemask16
#define _mm512_or_si512 e_or
#define _mm512_and_si512 e_and
#define _cvtu32_mask32(x) ((uint32_t) (x))
#define _mm512_test_epi16_mask e_test16
#define _mm512_unpacklo_epi8 e_unpacklo8
#define _mm512_unpackhi_epi8 e_unpackhi8
#undef _mm512_shuffle_epi8
#define _mm512_shuffle_epi8 e_shuffle8
#undef _mm512_shuffle_epi32
#define _mm512_shuffle_epi32 e_shuffle32
#define _mm512_cvtepu8_epi16 e_zext8_16
#define _mm512_cvtepu8_epi32 e_zext8_32
#undef _mm512_slli_epi16
#define _mm512_slli_epi16 e_sll16
#undef _mm512_srli_epi16
#define _mm512_srli_epi16 e_srl16
#undef _mm512_ternarylogic_epi64
#define _mm512_ternarylogic_epi64 e_tern
#define _mm512_multishift_epi64_epi8 e_multishift
#define _mm256_multishift_epi64_epi8 e_multishift256
#undef _mm256_gf2p8affine_epi64_epi8
#define _mm256_gf2p8affine_epi64_epi8 e_affine256
#define _mm256_popcnt_epi32 e_popcnt32_256
#define _mm256_cvtepi32_epi8 e_trunc32_8_256
#define _mm512_cvtepi16_epi8 e_trunc16_8
#define _mm512_cvtepi64_epi32 e_trunc64_32
#define _mm512_mask_sub_epi8 e_mask_sub8
#define _mm512_mask_sub_epi16 e_mask_sub16
#define _mm512_mask_add_epi32 e_mask_add32
#define _mm512_abs_epi8 e_abs8
#define _mm512_xor_si512 e_xor
#define _mm512_maddubs_epi16 e_maddubs
#define _mm512_dpwssd_epi32 e_dpwssd
#define _mm256_mask_sub_epi8 e_mask_sub8_256
#undef _mm256_dpbusd_epi32
#define _mm256_dpbusd_epi32 e_dpbusd256
#define _mm512_dpbusd_epi32 e_dpbusd
#define _mm512_castsi512_si256 e_low256
#define _mm512_castsi256_si512 e_from256
#undef _mm512_extracti64x4_epi64
#define _mm512_extracti64x4_epi64 e_extract256
#undef _mm512_inserti64x4
#define _mm512_inserti64x4 e_insert256
#define _mm512_broadcast_i32x4 e_bcast128
#undef _mm512_i32gather_epi64
#define _mm512_i32gather_epi64 e_gather64
#undef _mm512_i32gather_epi32
#define _mm512_i32gather_epi32 e_gather32
#define _mm512_setr_epi64 e_setr64
#define _mm512_set_epi64 e_set64
#define _mm512_set_epi32 e_set32
#define _mm512_set_epi16 e_set16
#define _mm512_cvtepi32_ps e_cvt
#define _mm512_fmadd_ps e_fma
#define _mm512_reduce_add_ps e_reduce
#define _cvtu64_mask64(x) ((uint64_t) (x))
#define _mm512_add_epi32 e_add32
#define _mm512_unpacklo_epi64 e_unpacklo64
#define _mm512_unpackhi_epi64 e_unpackhi64
#define _mm512_shuffle_i64x2 e_shuffle_lanes
#define _mm512_load_ps e_loadps
#define _mm512_mul_ps e_mulps
