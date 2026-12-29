// src/kernels/qsa_pattn_rdna2_bench.cpp - STRATA_PATTN_RDNA2's kernels against qsa_decode_attn_batch (what the prompt
// runs without the switch), bitwise and timed, on random int8 K/V (GPU, synthetic, no model).
//
//   qsa_pattn_rdna2_bench [--device N] [--t QUERIES] [--reps R]
//   exit 0: every case is bit-identical; 1: a difference; 77: no GPU or a build without the kernels
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_pattn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
constexpr int64_t kCells = 65536;
constexpr int64_t kHole = 8192;   // 256 cells from here have no page
constexpr int64_t kAttnBatch = 32;   // prefill.cpp's attn_batch

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "qsa_pattn_rdna2_bench: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc((void**) &p, n * sizeof(T) + 256), "cudaMalloc");
    return p;
}
template <typename T> void put(T* d, const std::vector<T>& h) {
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
}

struct Bench {
    k::QsaShapes s = k::qsa_real_shapes();
    k::QsaAttnPools pools;
    int64_t max_q, cap = 2112;
    float *q, *scratch, *out;
    int32_t *ids, *steps;
    uint64_t scratch_floats;
    std::mt19937 rng{20261229u};

    explicit Bench(int64_t t) : max_q(t) {
        const int64_t PS = s.page_size, pages = kCells / PS, rows = kCells * s.n_head_kv;
        std::vector<int32_t> tab((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) tab[(size_t) i] = (int32_t) i;
        std::shuffle(tab.begin(), tab.end(), rng);
        for (int64_t i = kHole / PS; i < (kHole + 256) / PS; ++i) tab[(size_t) i] = -1;
        auto* table = dalloc<int32_t>(tab.size());
        put(table, tab);
        pools.page_table = table;
        std::vector<int8_t> c((size_t) (rows * s.head_dim));
        std::vector<uint16_t> sc((size_t) (rows * s.head_dim / 64));
        const auto fill = [&](auto*& codes, auto*& scales) {
            for (auto& x : c) x = (int8_t) ((int) (rng() % 255u) - 127);
            for (auto& x : sc) x = (uint16_t) ((9u << 10) | (rng() & 0x3FFu));   // fp16 in [1/64, 1/32)
            auto* dc = dalloc<int8_t>(c.size());
            auto* ds = dalloc<uint16_t>(sc.size());
            put(dc, c);
            put(ds, sc);
            codes = dc;
            scales = ds;
        };
        fill(pools.k_q, pools.k_scale);
        fill(pools.v_q, pools.v_scale);
        q = dalloc<float>((size_t) (max_q * s.n_head * s.head_dim));
        out = dalloc<float>((size_t) (max_q * s.n_head * s.head_dim));
        ids = dalloc<int32_t>((size_t) (max_q * cap));
        steps = dalloc<int32_t>((size_t) (max_q * k::kStepCount));
        scratch_floats = (uint64_t) kAttnBatch * k::qsa_decode_attn_scratch_floats(cap, s);
        scratch = dalloc<float>((size_t) scratch_floats);
        std::vector<float> hq((size_t) (max_q * s.n_head * s.head_dim));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& x : hq) x = nd(rng);
        put(q, hq);
    }

    // near: neighbouring queries keep most of their blocks of 4 cells, as a prompt's do; otherwise any cell, any order
    void select(int64_t c, int64_t n_q, const std::vector<int32_t>& widths, bool near) {
        cap = c;
        std::vector<int32_t> h((size_t) (n_q * c)), st((size_t) (n_q * k::kStepCount), 0), blocks((size_t) (c / 4 + 1));
        for (auto& b : blocks) b = (int32_t) (rng() % (uint32_t) (kCells / 4));
        for (int64_t i = 0; i < n_q; ++i) {
            for (size_t j = 0; j < blocks.size() / 32 + 1; ++j) blocks[rng() % blocks.size()] = (int32_t) (rng() % (uint32_t) (kCells / 4));
            std::vector<int32_t> b = blocks;
            std::sort(b.begin(), b.end());
            for (int64_t j = 0; j < c; ++j)
                h[(size_t) (i * c + j)] = near ? b[(size_t) (j / 4)] * 4 + (int32_t) (j % 4)
                                               : rng() % 8 == 0 ? (int32_t) (kHole + rng() % 256) : (int32_t) (rng() % (uint32_t) kCells);
            if (!near && i % 5 == 4) for (int64_t j = 0; j < c; ++j) h[(size_t) (i * c + j)] = (int32_t) (kHole + (j + i) % 256);   // nothing present
            if (!near && i % 5 == 2) for (int64_t j = 0; j < c; ++j) h[(size_t) (i * c + j)] = (int32_t) (kHole - 100 + j);          // a whole absent run
            st[(size_t) (i * k::kStepCount + k::kStepWidth)] = widths[(size_t) i];
        }
        put(ids, h);
        put(steps, st);
    }

    bool run(bool fast, int64_t n_q) {
        if (fast) return k::qsa_pattn_rdna2_batch_any_arch(q, pools, ids, steps, cap, s, scratch, scratch_floats, out, n_q, nullptr);
        for (int64_t t0 = 0; t0 < n_q; t0 += kAttnBatch)
            k::qsa_decode_attn_batch(q + t0 * s.n_head * s.head_dim, pools, ids + t0 * cap, steps + t0 * k::kStepCount, cap, s,
                                     scratch, out + t0 * s.n_head * s.head_dim, std::min(kAttnBatch, n_q - t0), nullptr);
        return true;
    }

    // 0 identical, 1 different, -1 declined
    int compare(int64_t n_q, const char* what) {
        const size_t n = (size_t) (n_q * s.n_head * s.head_dim);
        std::vector<float> r[2] = {std::vector<float>(n), std::vector<float>(n)};
        for (int f = 0; f < 2; ++f) {
            ck(cudaMemset(scratch, 0xFF, (size_t) scratch_floats * 4), "fill");   // a block read before it is written shows up
            ck(cudaMemset(out, 0x7F, n * 4), "fill");
            if (!run(f == 1, n_q)) return -1;
            ck(cudaDeviceSynchronize(), "run");
            ck(cudaMemcpy(r[f].data(), out, n * 4, cudaMemcpyDeviceToHost), "read");
        }
        size_t diff = 0, first = n, nonzero = 0;
        double worst = 0;
        for (size_t i = 0; i < n; ++i) {
            if (r[0][i] != 0.0f) ++nonzero;
            if (std::memcmp(&r[0][i], &r[1][i], 4) == 0) continue;
            if (first == n) first = i;
            ++diff;
            worst = std::max(worst, (double) std::fabs(r[0][i] - r[1][i]));
        }
        if (diff == 0) return 0;
        std::printf("DIFFERENT %s: %zu of %zu values (%zu nonzero), largest gap %.3g, first at query %zu head %zu dim %zu: %.9g vs %.9g\n",
                    what, diff, n, nonzero, worst, first / (size_t) (s.n_head * s.head_dim),
                    first / (size_t) s.head_dim % (size_t) s.n_head, first % (size_t) s.head_dim, r[0][first], r[1][first]);
        return 1;
    }
};
}  // namespace

int main(int argc, char** argv) {
    int device = 0, reps = 5;
    int64_t t = 4096;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--device")) device = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--t")) t = std::max(40, std::atoi(argv[i + 1]));
        else if (!std::strcmp(argv[i], "--reps")) reps = std::max(1, std::atoi(argv[i + 1]));
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || device >= devices) { std::puts("SKIP: no such GPU"); return 77; }
    ck(cudaSetDevice(device), "cudaSetDevice");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, device), "properties");
    Bench b(t);
    std::printf("device %d: %s, %lld heads / %lld KV heads x %lld\n", device, prop.name, (long long) b.s.n_head,
                (long long) b.s.n_head_kv, (long long) b.s.head_dim);

    int cases = 0, failed = 0;
    const int32_t base[] = {0, 1, 3, 31, 33, 63, 64, 65, 1023, 1024, 2051, 2112};
    for (int64_t cap : {(int64_t) 64, (int64_t) 130, (int64_t) 2051, (int64_t) 2112})
        for (int n_q : {1, 3, 40})
            for (int near = 0; near < 2; ++near)
                for (int w = 0; w < 14; ++w) {
                    std::vector<int32_t> widths;
                    for (int i = 0; i < n_q; ++i) widths.push_back(std::min<int32_t>((int32_t) cap, base[w < 12 ? w : (int) (b.rng() % 12u)]));
                    b.select(cap, n_q, widths, near != 0);
                    char what[96];
                    std::snprintf(what, sizeof what, "cap %d, %d queries, width %d, %s", (int) cap, n_q, widths[0], near ? "blocks" : "random");
                    const int r = b.compare(n_q, what);
                    if (r < 0) { std::puts("SKIP: this build has no RDNA2 kernels, or they decline this shape"); return 77; }
                    ++cases;
                    failed += r;
                }
    std::printf("%d cases, %d different\n", cases, failed);

    b.select(2112, t, std::vector<int32_t>((size_t) t, 2112), true);
    if (b.compare(t, "full chunk") != 0) ++failed;
    double ms[2] = {1e30, 1e30};
    for (int r = 0; r < reps; ++r)
        for (int f = 0; f < 2; ++f) {
            ck(cudaDeviceSynchronize(), "sync");
            const auto a = std::chrono::steady_clock::now();
            b.run(f == 1, t);
            ck(cudaDeviceSynchronize(), "sync");
            ms[f] = std::min(ms[f], std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
        }
    std::printf("%lld queries, 2112 cells: usual %.2f ms, STRATA_PATTN_RDNA2 %.2f ms (x%.2f)\n", (long long) t, ms[0], ms[1], ms[0] / ms[1]);
    std::puts(failed == 0 ? "PASS" : "FAIL");
    return failed == 0 ? 0 : 1;
}
