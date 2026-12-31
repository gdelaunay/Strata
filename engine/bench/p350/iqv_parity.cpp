// bench/p350/iqv_parity.cpp - iq_vbmi.cpp against the rows the engine runs today: iq512_rows (two tokens and more) and iq256x_rows (one token: ggml-cpu's
// AVX2 dot bit for bit).  Built with -DSTRATA_EMU512 both AVX-512 files run on emu512.hpp, on any AVX2 machine; without it, on the real instructions,
// with the time of an expert held in cache.
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/iq_avx512.hpp"
#include "strata/kernels/cpu/iq_vbmi.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace c = strata::kernels::cpu;

int main() {
    struct T { int id, bytes; const char* name; };
    const T types[] = {{16, 66, "IQ2_XXS"}, {17, 74, "IQ2_XS"}, {18, 98, "IQ3_XXS"}, {21, 110, "IQ3_S"}, {22, 82, "IQ2_S"}};
    std::mt19937 rng(11);
    int bad = 0;
    for (const T& ty : types)
        for (const int n : {512, 2048}) {
            const int rows = 96, nb = n / 256, nt_max = 8;
            const size_t rb = (size_t) nb * ty.bytes;
            std::vector<uint8_t> w((size_t) rows * rb + 4096), act((size_t) nt_max * nb * 292);   // block_q8_K: float d, int8 qs[256], int16 bsums[16]
            for (auto& v : w) v = (uint8_t) rng();
            for (int b = 0; b < rows * nb; ++b) { const uint16_t d = (uint16_t) (0x1000 + rng() % 0x2000 + (rng() & 0x8000)); std::memcpy(&w[(size_t) b * ty.bytes], &d, 2); }
            const void* ap[8];
            for (int t = 0; t < nt_max; ++t) {
                ap[t] = &act[(size_t) t * nb * 292];
                for (int b = 0; b < nb; ++b) {
                    uint8_t* p = &act[((size_t) t * nb + b) * 292];
                    const float d = std::ldexp((float) (rng() % 1000 + 1), -14);
                    std::memcpy(p, &d, 4);
                    for (int i = 0; i < 256; ++i) p[4 + i] = (uint8_t) (int8_t) (t == 3 ? (rng() & 1 ? 127 : -127) : (int) (rng() % 255) - 127);   // token 3: the largest sums
                }
            }
            for (const bool wide : {false, true})
                for (const int nt : {1, 2, 3, 4, 5, 8}) {
                    std::vector<float> a((size_t) nt * rows, -1.f), b((size_t) nt * rows, -2.f);
                    float *pa[8], *pb[8];
                    for (int t = 0; t < nt; ++t) { pa[t] = &a[(size_t) t * rows]; pb[t] = &b[(size_t) t * rows]; }
                    c::iqv_rows(ty.id, wide, w.data(), rb, n, ap, nt, pa, 0, rows);
                    if (wide) for (int t = 0; t < nt; t += 4) c::iq512_rows(ty.id, w.data(), rb, n, ap + t, nt - t < 4 ? nt - t : 4, pb + t, 0, rows);
                    else c::iq256x_rows(ty.id, w.data(), rb, n, ap, nt, pb, 0, rows);
                    int diff = 0;
                    for (size_t i = 0; i < a.size(); ++i) diff += std::memcmp(&a[i], &b[i], 4) != 0;
                    if (diff) { ++bad; std::printf("DIFFERE %s n %d %s %d jeton(s) : %d valeurs sur %zu (%g / %g)\n", ty.name, n, wide ? "16 voies" : "ordre ggml", nt, diff, a.size(), a[0], b[0]); }
                }
#if !defined(STRATA_EMU512)
            for (const int nt : {1, 2, 4}) {
                double ns[3] = {1e30, 1e30, 1e30};
                std::vector<float> a((size_t) nt * rows);
                float* pa[8];
                for (int t = 0; t < nt; ++t) pa[t] = &a[(size_t) t * rows];
                for (int rep = 0; rep < 200; ++rep)
                    for (int k = 0; k < 3; ++k) {
                        const auto t0 = std::chrono::steady_clock::now();
                        if (k == 0) c::iq256x_rows(ty.id, w.data(), rb, n, ap, nt, pa, 0, rows);
                        else if (k == 1) c::iq512x_rows(ty.id, w.data(), rb, n, ap, nt, pa, 0, rows);
                        else c::iqv_rows(ty.id, false, w.data(), rb, n, ap, nt, pa, 0, rows);
                        const double d = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / (rows * nb);
                        if (d < ns[k]) ns[k] = d;
                    }
                std::printf("%-8s n %4d, %d jeton(s) : ns par bloc de 256 poids : AVX2 %6.1f, AVX-512 %6.1f, VBMI %6.1f (%.1f Go/s par coeur)\n", ty.name, n, nt, ns[0], ns[1], ns[2], ty.bytes / ns[2]);
            }
#endif
        }
    std::printf(bad ? "%d cas differents\n" : "parite : 0 ecart sur 120 cas\n", bad);
    return bad != 0;
}
