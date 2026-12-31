// src/kernels/cpu/iq_vbmi.cpp - the i-quant expert rows with VBMI grid lookups (iq_vbmi.hpp).
//
// The 64-value step of iq_avx512.cpp spends most of its time on the grid: 8 or 16 scalar loads put together in one vector.  Here a grid is kept as byte
// planes (two 4-bit codes or four 2-bit codes a byte), so vpermi2b looks up to 64 indices of a 256-value block up at once, and shifts and one small table
// turn the codes back into the same magnitudes.  Everything after the decode is iq_avx512.cpp's arithmetic, in either of its two orders.
#include "strata/kernels/cpu/iq_vbmi.hpp"
#include "strata/kernels/cpu/rows32.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>
#include <cstdlib>
#include <cstring>
#if defined(STRATA_EMU512)
#include "emu512.hpp"   // the parity test on a machine without AVX-512
#endif

namespace strata::kernels::cpu {
namespace {

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint64_t u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

const int prefetch_ahead = [] { const char* v = std::getenv("STRATA_IQ_PREFETCH"); return v ? std::atoi(v) : 2048; }();   // as iq_avx512.cpp

struct alignas(64) Tables {
    uint8_t s3[2][512];        // IQ3_S: the magnitudes themselves (1..15), two a byte: values 0-1, values 2-3
    uint8_t x3[2][256];        // IQ3_XXS: codes 0..7 of the magnitudes, two a byte
    uint8_t xx2[2][256];       // IQ2_XXS: codes 0..2, four a byte: values 0-3, values 4-7
    uint8_t xs2[2][512], s2[2][1024];   // IQ2_XS, IQ2_S: as IQ2_XXS
    uint8_t mag3[64], mag2[64];   // code -> magnitude, whatever the bits above the code
    int16_t half[256][16];     // a byte of two 4-bit scales -> 8 words of each 2 s + 1
    uint32_t pair[16];         // one 4-bit scale -> two words 2 s + 1
    uint8_t ex2xx[64], ex2w[64], sgn2xx[64];
    uint64_t qw[4][8];
    uint8_t lane[4][64];
};

const Tables& tables() {
    static const Tables t = [] {
        Tables q{};
        const auto code3 = [](uint8_t v) { static const uint8_t m[8] = {4, 12, 20, 28, 36, 44, 52, 62}; for (int i = 0; i < 8; ++i) if (m[i] == v) return i; std::abort(); };
        const auto code2 = [](uint8_t v) { return v == 8 ? 0 : v == 25 ? 1 : v == 43 ? 2 : (std::abort(), 0); };
        const auto codes = [&](uint64_t g) { uint32_t w = 0; for (int k = 0; k < 8; ++k) w |= (uint32_t) code2((uint8_t) (g >> (8 * k))) << (2 * k); return (uint16_t) w; };
        for (int i = 0; i < 512; ++i) {
            const uint32_t g = iq3s_grid[i];
            if (g & 0xF0F0F0F0u) std::abort();
            q.s3[0][i] = (uint8_t) ((g & 15) | ((g >> 8 & 15) << 4));
            q.s3[1][i] = (uint8_t) ((g >> 16 & 15) | ((g >> 24 & 15) << 4));
            const uint16_t c = codes(iq2xs_grid[i]);
            q.xs2[0][i] = (uint8_t) c;
            q.xs2[1][i] = (uint8_t) (c >> 8);
        }
        for (int i = 0; i < 256; ++i) {
            const uint32_t g = iq3xxs_grid[i];
            q.x3[0][i] = (uint8_t) (code3((uint8_t) g) | code3((uint8_t) (g >> 8)) << 4);
            q.x3[1][i] = (uint8_t) (code3((uint8_t) (g >> 16)) | code3((uint8_t) (g >> 24)) << 4);
            const uint16_t c = codes(iq2xxs_grid[i]);
            q.xx2[0][i] = (uint8_t) c;
            q.xx2[1][i] = (uint8_t) (c >> 8);
            for (int k = 0; k < 8; ++k) { q.half[i][k] = (int16_t) (2 * (i & 15) + 1); q.half[i][8 + k] = (int16_t) (2 * (i >> 4) + 1); }
        }
        for (int i = 0; i < 1024; ++i) { const uint16_t c = codes(iq2s_grid[i]); q.s2[0][i] = (uint8_t) c; q.s2[1][i] = (uint8_t) (c >> 8); }
        for (int i = 0; i < 16; ++i) q.pair[i] = (uint32_t) (2 * i + 1) * 0x10001u;
        for (int i = 0; i < 64; ++i) {
            static const uint8_t m3[8] = {4, 12, 20, 28, 36, 44, 52, 62}, m2[4] = {8, 25, 43, 0};
            q.mag3[i] = m3[i & 7];
            q.mag2[i] = m2[i & 3];
            // IQ2_XXS: a qword holds the code bytes {p0(i0..i3), p1(i0..i3)}; qword m (mod 4) of the step takes index i_m's eight codes
            const int m = (i >> 3) & 3, k = i & 7;
            q.ex2xx[i] = (uint8_t) ((k < 4 ? 8 * m + 2 * k : 32 + 8 * m + 2 * (k - 4)));
            q.ex2w[i] = (uint8_t) (2 * k);                      // eight codes in the qword's low word
            q.sgn2xx[i] = (uint8_t) (32 + 7 * (k & 3));         // the four 7-bit sign indices of the qword's high dword
        }
        for (int j = 0; j < 4; ++j) {
            for (int k = 0; k < 8; ++k) q.qw[j][k] = (uint64_t) (2 * j + (k >> 2));
            for (int k = 0; k < 64; ++k) q.lane[j][k] = (uint8_t) (16 * j + 2 * (k >> 3) + (k & 1));   // word 8 j + q in every word of qword q
        }
        return q;
    }();
    return t;
}

struct Block {   // a decoded 256-value block, 64 values a step: magnitudes, signs, scales of the maddubs words
    __m512i g[4], sc[4];
    __mmask64 m[4];
};

inline __m512i ld(const void* p) { return _mm512_loadu_si512(p); }
inline __m512i scale2(const Tables& t, unsigned a, unsigned b) {   // words 0-15: a, 16-31: b
    return _mm512_mask_set1_epi32(_mm512_set1_epi32((int) t.pair[a]), 0xFF00, (int) t.pair[b]);
}
inline __m512i scale4(const Tables& t, uint8_t s0, uint8_t s1) {   // 8 words of each of the four 4-bit scales
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_load_si256((const __m256i*) t.half[s0])), _mm256_load_si256((const __m256i*) t.half[s1]), 1);
}
// 7-bit sign indices -> sign bytes: bit 7 is the parity of the seven others (ksigns_iq2xs), bit 7 of the input is ignored
inline __m256i sign_bytes(__m256i s) { return _mm256_gf2p8affine_epi64_epi8(s, _mm256_set1_epi64x(0x010204081020407fLL), 0); }
inline void sign_masks(__m256i s, Block& o) {
    alignas(32) uint64_t v[4];
    _mm256_store_si256((__m256i*) v, sign_bytes(s));
    for (int j = 0; j < 4; ++j) o.m[j] = _cvtu64_mask64(v[j]);
}
// two bytes of two 4-bit codes an index (planes a, b of 64 indices) -> 16 indices a step, one code a byte, in order
inline void nibbles(__m512i a, __m512i b, __m512i (&g)[4]) {
    const __m512i lo = _mm512_unpacklo_epi8(a, b), hi = _mm512_unpackhi_epi8(a, b), low4 = _mm512_set1_epi8(15);
    const __m512i p = _mm512_permutex2var_epi64(lo, _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11), hi), q = _mm512_permutex2var_epi64(lo, _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15), hi);
    const __m256i h[4] = {_mm512_castsi512_si256(p), _mm512_extracti64x4_epi64(p, 1), _mm512_castsi512_si256(q), _mm512_extracti64x4_epi64(q, 1)};
    for (int j = 0; j < 4; ++j) {
        const __m512i w = _mm512_cvtepu8_epi16(h[j]);
        g[j] = _mm512_ternarylogic_epi64(w, _mm512_slli_epi16(w, 4), low4, 0xA8);   // (w | w << 4) & 15
    }
}
inline __m512i look128(const uint8_t* t, __m512i i) { return _mm512_permutex2var_epi8(ld(t), i, ld(t + 64)); }

template <int TY> struct Fmt;

template <> struct Fmt<21> {   // IQ3_S: d, qs[64], qh[8], signs[32], scales[4]
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    static inline void decode(const Tables& t, const uint8_t* b, Block& o) {
        const __m512i i = ld(b + 2);
        const __mmask64 k7 = _mm512_movepi8_mask(i), k8 = _cvtu64_mask64(u64(b + 66));
        __m512i p[2];
        for (int c = 0; c < 2; ++c)
            p[c] = _mm512_mask_blend_epi8(k8, _mm512_mask_blend_epi8(k7, look128(t.s3[c], i), look128(t.s3[c] + 128, i)),
                                          _mm512_mask_blend_epi8(k7, look128(t.s3[c] + 256, i), look128(t.s3[c] + 384, i)));
        nibbles(p[0], p[1], o.g);
        for (int j = 0; j < 4; ++j) {
            o.m[j] = _cvtu64_mask64(u64(b + 74 + 8 * j));
            o.sc[j] = scale2(t, b[106 + j] & 15, b[106 + j] >> 4);
        }
    }
};

template <> struct Fmt<18> {   // IQ3_XXS: d, qs[64], 8 x u32 (four 7-bit sign indices, a 4-bit scale)
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    static inline void decode(const Tables& t, const uint8_t* b, Block& o) {
        const __m512i i = ld(b + 2);
        const __mmask64 k7 = _mm512_movepi8_mask(i);
        nibbles(_mm512_mask_blend_epi8(k7, look128(t.x3[0], i), look128(t.x3[0] + 128, i)), _mm512_mask_blend_epi8(k7, look128(t.x3[1], i), look128(t.x3[1] + 128, i)), o.g);
        const __m512i mag = _mm512_load_si512(t.mag3);
        sign_masks(_mm256_multishift_epi64_epi8(_mm256_set1_epi64x(0x352e272015'0e0700LL), _mm256_loadu_si256((const __m256i*) (b + 66))), o);
        for (int j = 0; j < 4; ++j) {
            o.g[j] = _mm512_shuffle_epi8(mag, o.g[j]);
            o.sc[j] = scale2(t, b[66 + 8 * j + 3] >> 4, b[66 + 8 * j + 7] >> 4);
        }
    }
};

template <> struct Fmt<16> {   // IQ2_XXS: d, 8 x {four grid indices, u32 (four 7-bit sign indices, a 4-bit scale)}
    static constexpr int bytes = 66;
    static constexpr float K = 0.125f;
    static inline void decode(const Tables& t, const uint8_t* b, Block& o) {
        const __m512i q = ld(b + 2), i = _mm512_shuffle_epi32(q, (_MM_PERM_ENUM) 0xA0);   // the four indices in both dwords: plane 0 below, plane 1 above
        const __mmask64 k7 = _mm512_movepi8_mask(i), up = _cvtu64_mask64(0xF0F0F0F0F0F0F0F0ull);
        const __m512i r = _mm512_mask_blend_epi8(up, _mm512_mask_blend_epi8(k7, look128(t.xx2[0], i), look128(t.xx2[0] + 128, i)),
                                                 _mm512_mask_blend_epi8(k7, look128(t.xx2[1], i), look128(t.xx2[1] + 128, i)));
        const __m512i ex = _mm512_load_si512(t.ex2xx), mag = _mm512_load_si512(t.mag2);
        sign_masks(_mm512_cvtepi64_epi32(_mm512_multishift_epi64_epi8(_mm512_load_si512(t.sgn2xx), q)), o);
        for (int j = 0; j < 4; ++j) {
            o.g[j] = _mm512_permutexvar_epi8(_mm512_multishift_epi64_epi8(ex, _mm512_permutexvar_epi64(_mm512_load_si512(t.qw[j]), r)), mag);
            o.sc[j] = scale2(t, b[2 + 16 * j + 7] >> 4, b[2 + 16 * j + 15] >> 4);
        }
    }
};

// 32 words of eight 2-bit codes -> 8 indices a step
inline void codes8(const Tables& t, __m512i w, Block& o) {
    const __m512i ex = _mm512_load_si512(t.ex2w), mag = _mm512_load_si512(t.mag2);
    for (int j = 0; j < 4; ++j) o.g[j] = _mm512_permutexvar_epi8(_mm512_multishift_epi64_epi8(ex, _mm512_permutexvar_epi8(_mm512_load_si512(t.lane[j]), w)), mag);
}
// one plane of a 512-entry grid; i: the index's low byte in both bytes of a word, k7 / k8: bits 7 and 8 a word
inline __m512i look512(const uint8_t* t, __m512i i, __mmask32 k7, __mmask32 k8) {
    return _mm512_mask_blend_epi16(k8, _mm512_mask_blend_epi16(k7, look128(t, i), look128(t + 128, i)), _mm512_mask_blend_epi16(k7, look128(t + 256, i), look128(t + 384, i)));
}
inline __m512i twice(__m512i low) { return _mm512_or_si512(low, _mm512_slli_epi16(low, 8)); }   // words below 256 -> the byte in both halves

template <> struct Fmt<17> {   // IQ2_XS: d, 32 x u16 (a 9-bit grid index, a 7-bit sign index), scales[8]
    static constexpr int bytes = 74;
    static constexpr float K = 0.125f;
    static inline void decode(const Tables& t, const uint8_t* b, Block& o) {
        const __m512i q = ld(b + 2), i = twice(_mm512_and_si512(q, _mm512_set1_epi16(255)));
        const __mmask32 k7 = _mm512_test_epi16_mask(q, _mm512_set1_epi16(128)), k8 = _mm512_test_epi16_mask(q, _mm512_set1_epi16(256));
        codes8(t, _mm512_mask_blend_epi8(_cvtu64_mask64(0xAAAAAAAAAAAAAAAAull), look512(t.xs2[0], i, k7, k8), look512(t.xs2[1], i, k7, k8)), o);
        sign_masks(_mm512_cvtepi16_epi8(_mm512_srli_epi16(q, 9)), o);
        for (int j = 0; j < 4; ++j) o.sc[j] = scale4(t, b[66 + 2 * j], b[66 + 2 * j + 1]);
    }
};

template <> struct Fmt<22> {   // IQ2_S: d, 32 grid bytes, 32 sign bytes, qh[8] (the index's two high bits), scales[8]
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    static inline void decode(const Tables& t, const uint8_t* b, Block& o) {
        const __m512i i = twice(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*) (b + 2))));
        const uint64_t h = u64(b + 66);
        const __mmask32 k7 = _mm512_movepi16_mask(i), k8 = _cvtu32_mask32((uint32_t) _pext_u64(h, 0x5555555555555555ull)), k9 = _cvtu32_mask32((uint32_t) _pext_u64(h, 0xAAAAAAAAAAAAAAAAull));
        __m512i p[2];
        for (int c = 0; c < 2; ++c) p[c] = _mm512_mask_blend_epi16(k9, look512(t.s2[c], i, k7, k8), look512(t.s2[c] + 512, i, k7, k8));
        codes8(t, _mm512_mask_blend_epi8(_cvtu64_mask64(0xAAAAAAAAAAAAAAAAull), p[0], p[1]), o);
        for (int j = 0; j < 4; ++j) {
            o.m[j] = _cvtu64_mask64(u64(b + 34 + 8 * j));
            o.sc[j] = scale4(t, b[74 + 2 * j], b[74 + 2 * j + 1]);
        }
    }
};

inline float hsum8(__m256 x) {   // ggml's hsum_float_8
    __m128 s = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

template <int TY, int NT, bool WIDE>
void rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const Tables& tab = tables();
    const int nb = n / QK_K;
    const __m512i zero = _mm512_setzero_si512();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* b = w + (size_t) r * row_bytes;
        __m512 aw[NT];
        __m256 ag[NT];
        for (int t = 0; t < NT; ++t) { if constexpr (WIDE) aw[t] = _mm512_setzero_ps(); else ag[t] = _mm256_setzero_ps(); }
        for (int i = 0; i < nb; ++i, b += Fmt<TY>::bytes) {
            if (prefetch_ahead > 0) {
                _mm_prefetch((const char*) b + prefetch_ahead, _MM_HINT_T0);
                _mm_prefetch((const char*) b + prefetch_ahead + 64, _MM_HINT_T0);
            }
            Block d;
            Fmt<TY>::decode(tab, b, d);
            const float dx = h2f(u16(b));
            for (int t = 0; t < NT; ++t) {
                const block_q8_K& y = ((const block_q8_K*) act[t])[i];
                __m512i s = zero;
                for (int j = 0; j < 4; ++j) {
                    const __m512i v = ld(y.qs + 64 * j);
                    s = _mm512_dpwssd_epi32(s, _mm512_maddubs_epi16(d.g[j], _mm512_mask_sub_epi8(v, d.m[j], zero, v)), d.sc[j]);
                }
                if constexpr (WIDE) aw[t] = _mm512_fmadd_ps(_mm512_set1_ps(dx * Fmt<TY>::K * y.d), _mm512_cvtepi32_ps(s), aw[t]);
                else ag[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y.d), _mm256_cvtepi32_ps(_mm256_add_epi32(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64(s, 1))), ag[t]);
            }
        }
        for (int t = 0; t < NT; ++t) { if constexpr (WIDE) out[t][r] = _mm512_reduce_add_ps(aw[t]); else out[t][r] = Fmt<TY>::K * hsum8(ag[t]); }
    }
}

template <int TY, bool WIDE>
void rows_nt(int nt, const uint8_t* w, size_t rb, int n, const void* const* act, float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: rows<TY, 1, WIDE>(w, rb, n, act, out, r0, r1); break;
        case 2: rows<TY, 2, WIDE>(w, rb, n, act, out, r0, r1); break;
        case 3: rows<TY, 3, WIDE>(w, rb, n, act, out, r0, r1); break;
        case 4: rows<TY, 4, WIDE>(w, rb, n, act, out, r0, r1); break;
        case 8: rows<TY, 8, WIDE>(w, rb, n, act, out, r0, r1); break;   // the prompt's groups (STRATA_PF_LM_CPU): one decode for eight tokens
        default:
            for (int t = 0; t < nt; t += 4) rows_nt<TY, WIDE>(nt - t < 4 ? nt - t : 4, w, rb, n, act + t, out + t, r0, r1);
    }
}
template <bool WIDE>
void rows_ty(int type, const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    switch (type) {
        case 16: rows_nt<16, WIDE>(nt, w, rb, n, act, out, r0, r1); break;
        case 17: rows_nt<17, WIDE>(nt, w, rb, n, act, out, r0, r1); break;
        case 18: rows_nt<18, WIDE>(nt, w, rb, n, act, out, r0, r1); break;
        case 21: rows_nt<21, WIDE>(nt, w, rb, n, act, out, r0, r1); break;
        case 22: rows_nt<22, WIDE>(nt, w, rb, n, act, out, r0, r1); break;
        default: std::abort();
    }
}

// Act32: the four steps' sixteen sums (eight a scale) are folded to two a scale before they become floats
template <int TY, int NT>
void rows32_nt(const uint8_t* w, size_t row_bytes, int n, const Act32* const* act, float* const* out, int rows) {
    const Tables& tab = tables();
    const int nb = n / QK_K;
    const __m512i zero = _mm512_setzero_si512();
    for (int r = 0; r < rows; ++r) {
        const uint8_t* b = w + (size_t) r * row_bytes;
        __m512 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_ps();
        for (int i = 0; i < nb; ++i, b += Fmt<TY>::bytes) {
            if (prefetch_ahead > 0) {
                _mm_prefetch((const char*) b + prefetch_ahead, _MM_HINT_T0);
                _mm_prefetch((const char*) b + prefetch_ahead + 64, _MM_HINT_T0);
            }
            Block d;
            Fmt<TY>::decode(tab, b, d);
            const __m512 dx = _mm512_set1_ps(h2f(u16(b)));
#pragma GCC unroll 8
            for (int t = 0; t < NT; ++t) {
                const Act32& y = act[t][i];
                __m512i s[4];
                for (int j = 0; j < 4; ++j) {
                    const __m512i v = ld(y.q + 64 * j);
                    s[j] = _mm512_dpwssd_epi32(zero, _mm512_maddubs_epi16(d.g[j], _mm512_mask_sub_epi8(v, d.m[j], zero, v)), d.sc[j]);
                }
                const __m512i a = _mm512_add_epi32(_mm512_unpacklo_epi64(s[0], s[1]), _mm512_unpackhi_epi64(s[0], s[1]));
                const __m512i c = _mm512_add_epi32(_mm512_unpacklo_epi64(s[2], s[3]), _mm512_unpackhi_epi64(s[2], s[3]));
                const __m512i u = _mm512_add_epi32(_mm512_shuffle_i64x2(a, c, 0x88), _mm512_shuffle_i64x2(a, c, 0xDD));
                acc[t] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(u), _mm512_load_ps(y.d)), dx, acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = Fmt<TY>::K * _mm512_reduce_add_ps(acc[t]);
    }
}
template <int TY>
void rows32_ty(int nt, const uint8_t* w, size_t rb, int n, const Act32* const* act, float* const* out, int rows) {
    for (int t = 0; t < nt;) {
        const int k = nt - t >= 8 ? 8 : nt - t >= 4 ? 4 : nt - t >= 2 ? 2 : 1;
        if (k == 8) rows32_nt<TY, 8>(w, rb, n, act + t, out + t, rows);
        else if (k == 4) rows32_nt<TY, 4>(w, rb, n, act + t, out + t, rows);
        else if (k == 2) rows32_nt<TY, 2>(w, rb, n, act + t, out + t, rows);
        else rows32_nt<TY, 1>(w, rb, n, act + t, out + t, rows);
        t += k;
    }
}

}  // namespace

bool iqv_supported(int type) noexcept { return type == 16 || type == 17 || type == 18 || type == 21 || type == 22; }

void iqv_rows(int type, bool wide, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    if (wide) rows_ty<true>(type, w, row_bytes, n, act, nt, out, r0, r1);
    else rows_ty<false>(type, w, row_bytes, n, act, nt, out, r0, r1);
}

void iqv_rows32(int type, const uint8_t* w, size_t row_bytes, int n, const Act32* const* act, int nt, float* const* out, int rows) {
    switch (type) {
        case 16: rows32_ty<16>(nt, w, row_bytes, n, act, out, rows); break;
        case 17: rows32_ty<17>(nt, w, row_bytes, n, act, out, rows); break;
        case 18: rows32_ty<18>(nt, w, row_bytes, n, act, out, rows); break;
        case 21: rows32_ty<21>(nt, w, row_bytes, n, act, out, rows); break;
        case 22: rows32_ty<22>(nt, w, row_bytes, n, act, out, rows); break;
        default: std::abort();
    }
}

}  // namespace strata::kernels::cpu
