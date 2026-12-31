// src/kernels/cpu/rows32.cpp - i-quant expert rows on the card's activations (rows32.hpp)
#include "strata/kernels/cpu/rows32.hpp"

#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_vbmi.hpp"
#include "strata/kernels/cpu/pool_quant.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__GNUC__) && defined(__x86_64__)
#define STRATA_ROWS32_AVX2 __attribute__((target("avx2,fma")))
#else
#define STRATA_ROWS32_AVX2
#endif

namespace strata::kernels::cpu {
namespace {

constexpr int kPlace[8][2] = {{0, 1}, {4, 5}, {2, 3}, {6, 7}, {8, 9}, {12, 13}, {10, 11}, {14, 15}};   // where scale k sits in Act32::d

#if defined(__x86_64__) || defined(_M_X64)
STRATA_ROWS32_AVX2 void quant(const float* x, int n, Act32* a) {
    const __m256 mag = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)), one = _mm256_set1_ps(1.0f), half = _mm256_set1_ps(0.5f);
    for (int b = 0; b < n / 256; ++b)
        for (int k = 0; k < 8; ++k) {
            const float* p = x + (size_t) b * 256 + (size_t) k * 32;
            __m256 m = _mm256_setzero_ps();
            for (int i = 0; i < 32; i += 8) m = _mm256_max_ps(m, _mm256_and_ps(mag, _mm256_loadu_ps(p + i)));
            __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
            h = _mm_max_ps(h, _mm_movehl_ps(h, h));
            const float amax = _mm_cvtss_f32(_mm_max_ss(h, _mm_movehdup_ps(h))), inv = amax == 0.0f ? 0.0f : 127.0f / amax;
            a[b].d[kPlace[k][0]] = a[b].d[kPlace[k][1]] = amax == 0.0f ? 0.0f : 1.0f / inv;
            const __m256 vi = _mm256_set1_ps(inv);
            __m256i q[4];
            for (int i = 0; i < 4; ++i) {   // roundf: half away from zero, without the error of adding 0.5 first
                const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(p + 8 * i), vi), u = _mm256_and_ps(mag, v), t = _mm256_floor_ps(u);
                const __m256 r = _mm256_add_ps(t, _mm256_and_ps(one, _mm256_cmp_ps(_mm256_sub_ps(u, t), half, _CMP_GE_OQ)));
                q[i] = _mm256_cvttps_epi32(_mm256_or_ps(r, _mm256_andnot_ps(mag, v)));
            }
            const __m256i w = _mm256_packs_epi16(_mm256_packs_epi32(q[0], q[1]), _mm256_packs_epi32(q[2], q[3]));
            _mm256_storeu_si256((__m256i*) (a[b].q + 32 * k), _mm256_permutevar8x32_epi32(w, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
        }
}
STRATA_ROWS32_AVX2 void plain(int type, const uint8_t* w, size_t row_bytes, int n, const Act32* const* a, int nt, float* const* out, int rows) {
    thread_local std::vector<float> row;
    row.resize((size_t) n);
    for (int r = 0; r < rows; ++r) {
        pq::to_float(type, w + (size_t) r * row_bytes, row.data(), n);
        for (int t = 0; t < nt; ++t) {
            __m256 s = _mm256_setzero_ps();
            for (int b = 0; b < n / 256; ++b)
                for (int k = 0; k < 8; ++k) {
                    const float* p = row.data() + (size_t) b * 256 + (size_t) k * 32;
                    __m256 g = _mm256_setzero_ps();
                    for (int i = 0; i < 32; i += 8)
                        g = _mm256_fmadd_ps(_mm256_loadu_ps(p + i), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*) (a[t][b].q + 32 * k + i)))), g);
                    s = _mm256_fmadd_ps(g, _mm256_set1_ps(a[t][b].d[kPlace[k][0]]), s);
                }
            __m128 h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
            h = _mm_add_ps(h, _mm_movehl_ps(h, h));
            out[t][r] = _mm_cvtss_f32(_mm_add_ss(h, _mm_movehdup_ps(h)));
        }
    }
}
#else
void quant(const float*, int, Act32*) {}
void plain(int, const uint8_t*, size_t, int, const Act32* const*, int, float* const*, int) {}
#endif

// the VBMI rows against the plain ones on random blocks, once a type
bool vbmi_ok(int type) {
    if (type < 0 || type >= 32 || !iqv_supported(type) || !iqv_cpu_ok()) return false;
    static std::atomic<int> memo[32];   // 0: not checked, 1: yes, 2: no
    int m = memo[type].load(std::memory_order_acquire);
    if (m == 0) {
        constexpr int n = 2048, rows = 48, nt = 8;
        const size_t rb = pq::row_size_of(type, n), bb = rb / (n / 256);
        std::vector<uint8_t> w((size_t) rows * rb + 4096);
        uint32_t seed = 71993u + (uint32_t) type;
        auto rnd = [&seed] { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
        for (auto& b : w) b = (uint8_t) rnd();
        for (size_t b = 0; b + bb <= (size_t) rows * rb; b += bb) { w[b] = 0x66; w[b + 1] = 0x2e; }
        std::vector<float> x(n), u((size_t) nt * rows), v((size_t) nt * rows);
        std::vector<Act32> a((size_t) nt * (n / 256));
        const Act32* ap[nt];
        float *pu[nt], *pv[nt];
        for (int t = 0; t < nt; ++t) {
            for (auto& f : x) f = ((float) (rnd() % 2001) - 1000.f) * 0.001f;
            ap[t] = &a[(size_t) t * (n / 256)]; pu[t] = &u[(size_t) t * rows]; pv[t] = &v[(size_t) t * rows];
            quant(x.data(), n, &a[(size_t) t * (n / 256)]);
        }
        iqv_rows32(type, w.data(), rb, n, ap, nt, pu, rows);
        plain(type, w.data(), rb, n, ap, nt, pv, rows);
        double d = 0.0, s = 0.0;
        for (size_t i = 0; i < u.size(); ++i) { d += ((double) u[i] - v[i]) * ((double) u[i] - v[i]); s += (double) v[i] * v[i]; }
        m = s > 0.0 && std::sqrt(d / s) < 1e-5 ? 1 : 2;
        int none = 0;
        if (memo[type].compare_exchange_strong(none, m))
            std::fprintf(stderr, m == 1 ? "strata: the CPU's prompt rows of type %d use the VBMI kernel (checked)\n" : "strata: the CPU's VBMI prompt rows of type %d are wrong on this CPU: not used\n", type);
    }
    return m == 1;
}

}  // namespace

void act32_quant(const float* x, int n, Act32* a) { quant(x, n, a); }

bool rows32_ok(int type) {
    if (!cpu_avx2_ok() || !(iqv_supported(type) || type == 29)) return false;
    return iqv_cpu_ok() ? vbmi_ok(type) : true;
}

void rows32(int type, const uint8_t* w, size_t row_bytes, int n, const Act32* const* a, int nt, float* const* out, int rows) {
    if (vbmi_ok(type)) iqv_rows32(type, w, row_bytes, n, a, nt, out, rows);
    else plain(type, w, row_bytes, n, a, nt, out, rows);
}

}  // namespace strata::kernels::cpu
