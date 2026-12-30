// src/kernels/head_planes_bench.cpp - the output head in two passes (head_planes.hpp) against native_mmvq: every row of the full
// product, the K best rows of the two passes, and that no other row passes them; then times.
//
//     head_planes_bench [rows of the head, default 248320] [repeats of the timing, default 0] [device, default 0]
//
// The weights are random Q6_K blocks.  A column's activations are random plus a multiple of one row, so that its best scores
// stand out as a language model's do (`peak` 0: a flat column, the hard case).  Exit code 1 when a row differs.
#include "strata/kernels/head_planes.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace K = strata::kernels;

namespace {

constexpr int N = 2048, ROW = 8 * 210;

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("GPU error: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
template <class T> T* dev(size_t n) { T* p = nullptr; ck(cudaMalloc(&p, n * sizeof(T)), "malloc"); return p; }
template <class T> std::vector<T> host(const T* p, size_t n) { std::vector<T> v(n); ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "read"); return v; }

std::vector<uint8_t> blocks(int rows, std::mt19937& rng) {
    std::vector<uint8_t> w((size_t) rows * ROW);
    for (size_t i = 0; i + 4 <= w.size(); i += 4) { const uint32_t r = rng(); std::memcpy(&w[i], &r, 4); }
    for (size_t b = 0; b < w.size(); b += 210) {
        for (int j = 0; j < 16; ++j) w[b + 192 + j] = (uint8_t) (int8_t) ((rng() & 1 ? 1 : -1) * (int) (40 + rng() % 88));
        const uint16_t d = (uint16_t) (6u << 10 | (rng() & 1023));   // 2^-9 .. 2^-8
        std::memcpy(&w[b + 208], &d, 2);
    }
    return w;
}
float half_value(uint16_t h) { return std::ldexp((float) ((h & 1023) | 1024), (int) ((h >> 10) & 31) - 25); }
void add_row(const uint8_t* row, float by, float* x) {
    for (int b = 0; b < 8; ++b) {
        const uint8_t* const p = row + b * 210;
        uint16_t dh;
        std::memcpy(&dh, p + 208, 2);
        const float d = half_value(dh);
        for (int i = 0; i < 256; ++i) {
            const int h = i >> 7, k = (i >> 5) & 3, j = i & 31;
            const int q = ((p[64 * h + 32 * (k & 1) + j] >> (4 * (k >> 1))) & 15) | (((p[128 + 32 * h + j] >> (2 * k)) & 3) << 4);
            x[256 * b + i] += by * d * (float) (int8_t) p[192 + (i >> 4)] * (float) (q - 32);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int V = argc > 1 ? std::atoi(argv[1]) : 248320, repeats = argc > 2 ? std::atoi(argv[2]) : 0;
    ck(cudaSetDevice(argc > 3 ? std::atoi(argv[3]) : 0), "device");
    if (!K::head_planes_supported(14, N, V)) { std::printf("not supported here\n"); return 77; }
    cudaStream_t s;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    std::mt19937 rng(50);
    std::normal_distribution<float> normal;
    const auto w = blocks(V, rng);
    auto *gguf = dev<uint8_t>(w.size()), *packed = dev<uint8_t>(w.size());
    ck(cudaMemcpy(gguf, w.data(), w.size(), cudaMemcpyHostToDevice), "weights");
    ck(cudaMemcpy(packed, w.data(), w.size(), cudaMemcpyHostToDevice), "weights");
    if (!K::head_planes_pack(packed, N, V, s)) { std::printf("the head could not be rearranged\n"); return 1; }

    constexpr int MAX_T = 11;   // more than one launch takes
    auto* x = dev<float>((size_t) MAX_T * N);
    auto* xq = dev<uint8_t>((size_t) MAX_T * (N / 32) * 36);
    auto *ref = dev<float>((size_t) MAX_T * V), *y = dev<float>((size_t) MAX_T * V);
    auto* scratch = dev<uint8_t>(K::head_planes_scratch_bytes(V));
    int32_t* k = nullptr;
    ck(cudaMallocHost(&k, 4), "k");
    int bad = 0;
    for (const float peak : {0.0f, 0.02f, 0.2f}) {
        std::vector<float> xh((size_t) MAX_T * N);
        for (int t = 0; t < MAX_T; ++t) {
            for (int i = 0; i < N; ++i) xh[(size_t) t * N + i] = normal(rng) * (i % 701 == 3 ? 30.0f : 1.0f);   // a few large channels
            for (int j = 0; j < 40 && peak > 0; ++j) add_row(&w[(size_t) (rng() % (uint32_t) V) * ROW], peak / (1 + j), &xh[(size_t) t * N]);
        }
        ck(cudaMemcpy(x, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice), "x");
        for (const int T : {1, 2, 3, 4, 5, 8, 11}) {
            for (int t = 0; t < T; t += 4) {
                const int n = std::min(4, T - t);
                K::native_quantize_q8_1(x + (size_t) t * N, xq + (size_t) t * (N / 32) * 36, N, n, s);
            }
            K::native_mmvq(14, gguf, xq, ref, N, V, T, s);
            ck(cudaMemsetAsync(y, 0x7f, (size_t) T * V * 4, s), "clear");
            K::head_planes_full(packed, xq, y, N, V, T, s);
            ck(cudaStreamSynchronize(s), "sync");
            const auto r = host(ref, (size_t) T * V);
            const auto f = host(y, (size_t) T * V);
            size_t differ = 0;
            for (size_t i = 0; i < r.size(); ++i) differ += std::memcmp(&r[i], &f[i], 4) != 0;
            std::printf("peak %.2f T %2d | full product: %zu of %zu scores differ", peak, T, differ, r.size());
            bad += differ != 0;
            for (const int want : {1, 20, 64}) {
                *k = want;
                ck(cudaMemsetAsync(y, 0x7f, (size_t) T * V * 4, s), "clear");
                K::head_planes_top(packed, xq, y, N, V, T, k, scratch, s);
                ck(cudaStreamSynchronize(s), "sync");
                const auto a = host(y, (size_t) T * V);
                int wrong = 0;
                double exact = 0;
                for (int t = 0; t < T; ++t) {
                    const float *full = &f[(size_t) t * V], *top = &a[(size_t) t * V];
                    std::vector<int> id((size_t) V);
                    std::iota(id.begin(), id.end(), 0);
                    std::partial_sort(id.begin(), id.begin() + want, id.end(), [&](int i, int j) { return full[i] > full[j] || (full[i] == full[j] && i < j); });
                    const float last = full[id[(size_t) want - 1]];
                    std::vector<char> best((size_t) V, 0);
                    for (int i = 0; i < want; ++i) best[(size_t) id[(size_t) i]] = 1;
                    for (int i = 0; i < V; ++i) {
                        const bool same = std::memcmp(&full[i], &top[i], 4) == 0;
                        exact += same;
                        wrong += best[(size_t) i] ? !same : !(top[i] < last || (same && full[i] == last));
                    }
                }
                std::printf(" | top %d: %s, %.0f exact rows", want, wrong ? "BAD" : "ok", exact / T);
                bad += wrong != 0;
            }
            std::printf("\n");
        }
    }
    std::printf(bad ? "%d checks BAD\n" : "PASS\n", bad);
    if (repeats > 0) {
        std::printf("ms a call: native_mmvq | two passes, top 1 / 20 / 64 | every row from the planes\n");
        const auto ms = [&](auto&& f) {
            double best = 1e30;
            for (int round = 0; round < 5; ++round) {
                ck(cudaStreamSynchronize(s), "sync");
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < repeats; ++i) f();
                ck(cudaStreamSynchronize(s), "sync");
                best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / repeats);
            }
            return best;
        };
        for (const int T : {1, 2, 3, 4, 5}) {
            std::printf("T %d  %7.3f |", T, ms([&] { K::native_mmvq(14, gguf, xq, ref, N, V, T, s); }));
            for (const int want : {1, 20, 64}) { *k = want; std::printf(" %7.3f", ms([&] { K::head_planes_top(packed, xq, y, N, V, T, k, scratch, s); })); }
            std::printf(" | %7.3f\n", ms([&] { K::head_planes_full(packed, xq, y, N, V, T, s); }));
        }
    }
    return bad ? 1 : 0;
}
