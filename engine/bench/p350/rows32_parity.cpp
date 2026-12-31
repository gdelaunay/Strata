// bench/p350/rows32_parity.cpp - the CPU's prompt rows (rows32.hpp) against the same sums in double precision, and act32_quant against the card's formula.
// Built with -DSTRATA_EMU512 the VBMI rows run on emu512.hpp, on any AVX2 machine; without it on the real instructions, with their speed.
#include "strata/kernels/cpu/iq_vbmi.hpp"
#include "strata/kernels/cpu/pool_quant.hpp"
#include "strata/kernels/cpu/rows32.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace c = strata::kernels::cpu;

int main() {
    struct T { int id, bytes; const char* name; };
    const T types[] = {{16, 66, "IQ2_XXS"}, {17, 74, "IQ2_XS"}, {18, 98, "IQ3_XXS"}, {21, 110, "IQ3_S"}, {22, 82, "IQ2_S"}, {29, 56, "IQ1_M"}};
    std::mt19937 rng(3);
    std::normal_distribution<float> gauss(0.f, 0.3f);
    int bad = 0;
    {   // the quantizer: roundf(x * (127 / amax)) and 1 / (127 / amax), exact ties and an empty group included
        std::vector<float> x(4096);
        for (auto& v : x) v = gauss(rng);
        for (int i = 0; i < 32; ++i) x[(size_t) i] = (i - 16) * 0.5f + (i == 31 ? 119.5f : 0.f);   // amax 127: ties
        for (int i = 64; i < 96; ++i) x[(size_t) i] = 0.f;
        std::vector<c::Act32> a(16);
        c::act32_quant(x.data(), 4096, a.data());
        int d = 0;
        for (int g = 0; g < 128; ++g) {
            float m = 0.f;
            for (int i = 0; i < 32; ++i) m = std::fmax(m, std::fabs(x[(size_t) (32 * g + i)]));
            const float inv = 127.0f / m, want = m == 0.f ? 0.f : 1.0f / inv;
            const int at[8] = {0, 4, 2, 6, 8, 12, 10, 14};
            d += a[(size_t) (g / 8)].d[at[g % 8]] != want || a[(size_t) (g / 8)].d[at[g % 8] + 1] != want;
            for (int i = 0; i < 32; ++i) d += a[(size_t) (g / 8)].q[32 * (g % 8) + i] != (m == 0.f ? 0 : (int8_t) std::roundf(x[(size_t) (32 * g + i)] * inv));
        }
        std::printf("quantification : %d ecarts sur 4096 codes et 128 echelles\n", d);
        bad += d != 0;
    }
    for (const T& ty : types)
        for (const int n : {512, 2048}) {
            const int rows = 64, nb = n / 256;
            const size_t rb = (size_t) nb * ty.bytes;
            std::vector<uint8_t> w((size_t) rows * rb + 4096);
            for (auto& v : w) v = (uint8_t) rng();
            for (int b = 0; b < rows * nb; ++b) { const uint16_t d = (uint16_t) (0x1000 + rng() % 0x2000 + (rng() & 0x8000)); std::memcpy(&w[(size_t) b * ty.bytes], &d, 2);
                for (int i = 0; ty.id == 29 && i < 4; ++i) std::memcpy(&w[(size_t) b * ty.bytes + 48 + 2 * (size_t) i], &d, 2); }   // IQ1_M: four scales at the end
            std::vector<float> x((size_t) n), row((size_t) n);
            std::vector<c::Act32> a((size_t) 8 * nb);
            const c::Act32* ap[8];
            for (int t = 0; t < 8; ++t) {
                for (auto& v : x) v = gauss(rng);
                ap[t] = &a[(size_t) t * nb];
                c::act32_quant(x.data(), n, &a[(size_t) t * nb]);
            }
            std::vector<double> want((size_t) 8 * rows);
            const int at[8] = {0, 4, 2, 6, 8, 12, 10, 14};
            for (int r = 0; r < rows; ++r) {
                c::pq::to_float(ty.id, w.data() + (size_t) r * rb, row.data(), n);
                for (int t = 0; t < 8; ++t)
                    for (int i = 0; i < n; ++i) { const c::Act32& y = ap[t][i / 256]; want[(size_t) t * rows + r] += (double) row[(size_t) i] * y.q[i % 256] * (double) y.d[at[i % 256 / 32]]; }
            }
            for (const bool vbmi : {false, true}) {
                if (vbmi && !c::iqv_supported(ty.id)) continue;
#if !defined(STRATA_EMU512)
                if (vbmi && !c::iqv_cpu_ok()) continue;
#endif
                for (const int nt : {1, 2, 3, 4, 7, 8}) {
                    std::vector<float> o((size_t) nt * rows, -1.f);
                    float* po[8];
                    for (int t = 0; t < nt; ++t) po[t] = &o[(size_t) t * rows];
                    if (vbmi) c::iqv_rows32(ty.id, w.data(), rb, n, ap, nt, po, rows); else c::rows32(ty.id, w.data(), rb, n, ap, nt, po, rows);
                    double d = 0, s = 0;
                    for (size_t i = 0; i < o.size(); ++i) { d += (o[i] - want[i]) * (o[i] - want[i]); s += want[i] * want[i]; }
                    const double rel = std::sqrt(d / s);
                    if (!(rel < 1e-6)) ++bad;
                    if (nt == 8 || !(rel < 1e-6)) std::printf("%-8s n %4d %-5s %d jetons : ecart relatif %.1e\n", ty.name, n, vbmi ? "VBMI" : "AVX2", nt, rel);
                }
            }
#if !defined(STRATA_EMU512)
            for (const int nt : {1, 4, 8}) {
                std::vector<float> o((size_t) nt * rows);
                float* po[8];
                for (int t = 0; t < nt; ++t) po[t] = &o[(size_t) t * rows];
                double best = 1e30;
                for (int rep = 0; rep < 200; ++rep) {
                    const auto t0 = std::chrono::steady_clock::now();
                    c::rows32(ty.id, w.data(), rb, n, ap, nt, po, rows);
                    best = std::min(best, std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / (rows * nb * nt));
                }
                std::printf("%-8s n %4d, %d jeton(s) : %.2f ns par bloc de 256 poids et par jeton\n", ty.name, n, nt, best);
            }
#endif
        }
    std::printf(bad ? "%d cas en erreur\n" : "rows32 : tous les cas a l'arrondi FP32 pres\n", bad);
    return bad != 0;
}
