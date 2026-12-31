// bench/p350/iq_cpu_bench.cpp - the CPU's side of a decode window: memory read rate, then the time of an expert (2048 x 512, weights streamed from
// memory) per format, 1..N threads, for the engine's own entry points (native_gu_rows / native_down_rows with whatever flags are set).
//   iq_cpu_bench [threads] [megabytes]
#include "strata/kernels/cpu/native_expert.hpp"

#include <immintrin.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace c = strata::kernels::cpu;
using Clock = std::chrono::steady_clock;

template <class F> double timed(int nt, F&& f) {   // seconds from the common start to the last thread's end
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<std::thread> th;
    for (int t = 1; t < nt; ++t) th.emplace_back([&, t] { ++ready; while (!go) _mm_pause(); f(t); });
    while (ready < nt - 1) _mm_pause();
    const auto a = Clock::now();
    go = true;
    f(0);
    for (auto& x : th) x.join();
    return std::chrono::duration<double>(Clock::now() - a).count();
}

int main(int argc, char** argv) {
    const int nt = argc > 1 ? std::atoi(argv[1]) : 8;
    const size_t mb = argc > 2 ? (size_t) std::atoi(argv[2]) : 512, bytes = mb << 20;
    uint8_t* w = (uint8_t*) std::aligned_alloc(4096, bytes);
    timed(nt, [&](int t) { std::mt19937_64 r((uint64_t) t); for (size_t i = bytes / nt * t / 8; i < bytes / nt * (t + 1) / 8; ++i) ((uint64_t*) w)[i] = r(); });
    for (int k = 1; k <= nt; k *= 2) {
        std::atomic<uint64_t> sink{0};
        const double s = timed(k, [&](int t) {
            __m256i a = _mm256_setzero_si256();
            for (size_t i = bytes / k * t & ~(size_t) 63; i + 64 <= bytes / k * (t + 1); i += 64) a = _mm256_xor_si256(a, _mm256_xor_si256(_mm256_load_si256((const __m256i*) (w + i)), _mm256_load_si256((const __m256i*) (w + i + 32))));
            alignas(32) uint64_t v[4]; _mm256_store_si256((__m256i*) v, a); sink += v[0];
        });
        std::printf("memoire, %d fil(s) : %.1f Go/s\n", k, bytes / s / 1e9);
    }
    const int pairs[][2] = {{21, 21}, {22, 21}, {16, 21}, {17, 21}, {18, 21}, {22, 18}, {22, 22}, {29, 16}};
    for (const auto& p : pairs) {
        c::NativeFmt f{};
        std::string err;
        if (!c::native_fmt(p[0], p[1], 2048, 512, f, err)) { std::printf("%d/%d : format refuse\n", p[0], p[1]); continue; }
        const size_t blob = f.bytes, n = bytes / blob;
        for (size_t e = 0; e < n; ++e) {   // finite scales
            const auto fix = [&](uint8_t* b, size_t rows_bytes, int type) { const int bb = type == 16 ? 66 : type == 17 ? 74 : type == 22 ? 82 : type == 18 ? 98 : type == 29 ? 56 : 110;
                for (size_t i = 0; i + bb <= rows_bytes; i += bb) if (type != 29) { b[i] = 0x66; b[i + 1] = 0x1e; } else b[i + 55] = (uint8_t) ((b[i + 55] & 15) | 0x10); };
            fix(w + e * blob, f.down_off, p[0]);
            fix(w + e * blob + f.down_off, blob - f.down_off, p[1]);
        }
        std::printf("%2d/%2d %4zu Kio :", p[0], p[1], blob >> 10);
        for (const int tok : {1, 2, 4}) {
            std::mt19937 r(5);
            std::vector<std::vector<uint8_t>> act((size_t) tok, std::vector<uint8_t>(c::kNativeActBytes)), hq = act;
            std::vector<float> x(2048);
            for (int t = 0; t < tok; ++t) {
                for (auto& v : x) v = (float) (r() % 2001) * 1e-3f - 1.f;
                c::native_quant_act(f, x.data(), act[(size_t) t].data());
                c::native_quant_h(f, x.data(), hq[(size_t) t].data());
            }
            std::vector<std::vector<float>> ff((size_t) tok, std::vector<float>(512)), out((size_t) tok, std::vector<float>(2048));
            const void *ap[4], *hp[4];
            float *fp[4], *op[4];
            for (int t = 0; t < tok; ++t) { ap[t] = act[(size_t) t].data(); hp[t] = hq[(size_t) t].data(); fp[t] = ff[(size_t) t].data(); op[t] = out[(size_t) t].data(); }
            double best = 1e9;
            for (int rep = 0; rep < 3; ++rep) {   // every thread its own rows of every expert, as the pool splits a job; no barrier between experts
                const double s = timed(nt, [&](int t) {
                    for (size_t e = 0; e < n; ++e) {
                        const uint8_t* b = w + e * blob;
                        c::native_gu_rows(f, b, ap, tok, fp, 512 * t / nt, 512 * (t + 1) / nt);
                        c::native_down_rows(f, b, hp, tok, op, 2048 * t / nt, 2048 * (t + 1) / nt);
                    }
                });
                if (s < best) best = s;
            }
            std::printf("   %d jeton(s) %6.1f us/expert (%5.1f Go/s)", tok, best / n * 1e6, blob * n / best / 1e9);
        }
        std::printf("\n");
    }
    return 0;
}
