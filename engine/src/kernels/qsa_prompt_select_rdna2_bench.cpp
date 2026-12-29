// src/kernels/qsa_prompt_select_rdna2_bench.cpp - STRATA_PSELECT_RDNA2's selection against the FP32 GEMM scorer and
// qsa_block_topk (what the prompt runs from 28,672 tokens on gfx103x): the same cells, and timed.  GPU, synthetic, no model.
//
//   STRATA_SELECT_SIMT=2 is set here (the reference on every card).
//   qsa_prompt_select_rdna2_bench [--device N] [--t QUERIES] [--reps R]
//   exit 0: every selection is identical; 1: a difference; 77: no GPU or a build without the kernels
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_prompt_select_rdna2.hpp"
#include "strata/kernels/qsa_select.hpp"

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
constexpr int64_t kSelBatch = 256;   // prefill.cpp's sel_batch
void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "qsa_prompt_select_rdna2_bench: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}
template <typename T> T* dalloc(int64_t n) {
    T* p = nullptr;
    ck(cudaMalloc((void**) &p, (size_t) n * sizeof(T) + 256), "cudaMalloc");
    return p;
}
template <typename T> void put(T* d, const std::vector<T>& h) {
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
}
}  // namespace

int main(int argc, char** argv) {
    int device = 0, reps = 3;
    int64_t t = 4096;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--device")) device = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--t")) t = std::max(64, std::atoi(argv[i + 1]));
        else if (!std::strcmp(argv[i], "--reps")) reps = std::max(1, std::atoi(argv[i + 1]));
    }
#if defined(_WIN32)
    _putenv_s("STRATA_SELECT_SIMT", "2");
#else
    setenv("STRATA_SELECT_SIMT", "2", 1);
#endif
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || device >= devices) { std::puts("SKIP: no such GPU"); return 77; }
    ck(cudaSetDevice(device), "cudaSetDevice");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, device), "properties");
    std::printf("device %d: %s, %lld queries\n", device, prop.name, (long long) t);

    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t D = s.idx_dim, H = s.idx_n_head, R = s.idx_block, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t max_blocks = 200000 / R + t / R + 64;
    const strata::operations::SelectorOp op{};
    std::mt19937 rng(20261229u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto* pooled = dalloc<float>(max_blocks * D);
    auto* dead = dalloc<float>(D);
    auto* q = dalloc<float>(t * H * D);
    auto* steps = dalloc<int32_t>(t * k::kStepCount);
    auto* scores = dalloc<float>(kSelBatch * max_blocks);
    int32_t* ids[2] = {dalloc<int32_t>(t * cap), dalloc<int32_t>(t * cap)};
    auto* redone = dalloc<int32_t>(1);
    put(dead, std::vector<float>((size_t) D, 0.5f));

    // keys and queries of unit RMS: independent draws, or topics that last a few hundred tokens (what a text gives: the
    // scores have a heavy tail and neighbours resemble each other); `ties` repeats blocks, so equal scores meet the cut-off;
    // `odd` makes every 16th block, those the cut-off guess is read from, larger than the rest, and some blocks zero or huge
    const auto data = [&](bool topics, bool ties, bool odd) {
        std::vector<float> centre((size_t) (64 * D)), kv((size_t) (max_blocks * D)), qv((size_t) (t * H * D));
        for (auto& x : centre) x = nd(rng);
        const auto row = [&](float* r, int topic) {
            for (int64_t d = 0; d < D; ++d) r[d] = topics ? 0.6f * centre[(size_t) (topic * D + d)] + 0.8f * nd(rng) : nd(rng);
        };
        int topic = 0;
        for (int64_t b = 0; b < max_blocks; ++b) {
            if (b % 64 == 0) topic = (int) (rng() % 64u);
            if (ties && b > 100 && rng() % 3 == 0) std::memcpy(&kv[(size_t) (b * D)], &kv[(size_t) ((b - 1 - rng() % 90) * D)], (size_t) D * 4);
            else row(&kv[(size_t) (b * D)], topic);
            if (odd) {
                const float f = b % 16 == 0 ? 1.6f : b % 1001 == 1000 ? 0.0f : b % 3001 == 3000 ? 1e18f : 1.0f;
                for (int64_t d = 0; d < D; ++d) kv[(size_t) (b * D + d)] *= f;
            }
        }
        for (int64_t i = 0; i < t * H; ++i) row(&qv[(size_t) (i * D)], (int) ((i / H / 200 + i % H * 7) % 64));
        put(pooled, kv);
        put(q, qv);
    };
    const auto at = [&](int64_t p0, int64_t n) {
        std::vector<int32_t> st((size_t) (n * k::kStepCount));
        for (int64_t i = 0; i < n; ++i) k::qsa_step_fill(st.data() + i * k::kStepCount, p0 + i, s);
        put(steps, st);
        return (int64_t) st[(size_t) ((n - 1) * k::kStepCount + k::kStepNBid)] + 1;
    };
    const auto run = [&](bool fast, int64_t n, int64_t active) -> bool {
        if (fast)
            return k::qsa_prompt_select_rdna2_any_arch(pooled, q, steps, n, active, cap, s, ids[1], scores,
                                                       (uint64_t) (kSelBatch * max_blocks) * 4, nullptr, redone);
        for (int64_t t0 = 0; t0 < n; t0 += kSelBatch) {
            const int64_t nb = std::min(kSelBatch, n - t0);
            const int32_t* sb = steps + t0 * k::kStepCount;
            if (!k::qsa_block_scores_tc(pooled, dead, q + t0 * H * D, sb, nb, max_blocks, s, scores, nullptr, active)) return false;
            k::qsa_block_topk(op, scores, sb, nb, max_blocks, cap, s, ids[0] + t0 * cap, nullptr, active);
        }
        return true;
    };
    int cases = 0, failed = 0;
    const auto compare = [&](int64_t p0, int64_t n, const char* what) {
        const int64_t active = at(p0, n);
        std::vector<int32_t> r[2] = {std::vector<int32_t>((size_t) (n * cap)), std::vector<int32_t>((size_t) (n * cap))};
        ck(cudaMemset(redone, 0, 4), "clear");
        for (int f = 0; f < 2; ++f) {
            ck(cudaMemset(scores, 0xFF, (size_t) (kSelBatch * max_blocks) * 4), "fill");
            ck(cudaMemset(ids[f], 0xFF, (size_t) (n * cap) * 4), "fill");
            if (!run(f == 1, n, active)) { std::puts("SKIP: this build has no such kernels, or they decline this shape"); std::exit(77); }
            ck(cudaMemcpy(r[f].data(), ids[f], (size_t) (n * cap) * 4, cudaMemcpyDeviceToHost), "read");
        }
        int32_t again = 0;
        ck(cudaMemcpy(&again, redone, 4, cudaMemcpyDeviceToHost), "read");
        int64_t bad = 0, first = -1;
        for (int64_t i = 0; i < n; ++i)
            if (std::memcmp(&r[0][(size_t) (i * cap)], &r[1][(size_t) (i * cap)], (size_t) cap * 4) != 0) { ++bad; if (first < 0) first = i; }
        ++cases;
        failed += bad != 0;
        std::printf("  %-22s position %7lld, %4lld queries: %lld differ, %d redone%s\n", what, (long long) p0, (long long) n,
                    (long long) bad, again, bad ? "  <-- DIFFERENT" : "");
        if (bad) {
            int64_t j = 0;
            while (r[0][(size_t) (first * cap + j)] == r[1][(size_t) (first * cap + j)]) ++j;
            std::printf("    first: query %lld, entry %lld: %d vs %d\n", (long long) first, (long long) j,
                        r[0][(size_t) (first * cap + j)], r[1][(size_t) (first * cap + j)]);
        }
    };
    const int64_t few = std::min<int64_t>(t, 512);
    for (int mode = 0; mode < 4; ++mode) {
        const char* const name[4] = {"independent", "topics", "topics, equal blocks", "misleading sample"};
        data(mode > 0, mode == 2, mode == 3);
        for (int64_t p0 : {(int64_t) 0, (int64_t) 1900, (int64_t) 8191, (int64_t) 30001, (int64_t) 65534, (int64_t) 131072, (int64_t) 199999})
            compare(p0, few, name[mode]);
        compare(50003, 33, name[mode]);
    }
    std::printf("%d cases, %d different\n", cases, failed);
    data(true, false, false);
    for (int64_t p0 : {(int64_t) 4096, (int64_t) 8192, (int64_t) 16000, (int64_t) 30000, (int64_t) 60000, (int64_t) 100000, (int64_t) 196000}) {
        const int64_t active = at(p0, t);
        double ms[3] = {1e30, 1e30, 1e30};   // 2: the warp scorer, the default below 28,672 tokens
        for (int r = 0; r < reps; ++r)
            for (int f = 0; f < (p0 < 28672 ? 3 : 2); ++f) {
                ck(cudaDeviceSynchronize(), "sync");
                const auto a = std::chrono::steady_clock::now();
                if (f < 2) run(f == 1, t, active);
                else for (int64_t t0 = 0; t0 < t; t0 += kSelBatch) {
                    const int64_t nb = std::min(kSelBatch, t - t0);
                    const int32_t* sb = steps + t0 * k::kStepCount;
                    k::qsa_block_scores(op, pooled, dead, q + t0 * H * D, sb, nb, max_blocks, s, scores, nullptr, active);
                    k::qsa_block_topk(op, scores, sb, nb, max_blocks, cap, s, ids[0] + t0 * cap, nullptr, active);
                }
                ck(cudaDeviceSynchronize(), "sync");
                ms[f] = std::min(ms[f], std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
            }
        std::printf("%lld queries at %lld tokens: FP32 GEMM %.2f ms, STRATA_PSELECT_RDNA2 %.2f ms (x%.2f)", (long long) t, (long long) p0,
                    ms[0], ms[1], ms[0] / ms[1]);
        if (p0 < 28672) std::printf(", warp scorer %.2f ms", ms[2]);
        std::puts("");
    }
    std::puts(failed == 0 ? "PASS" : "FAIL");
    return failed == 0 ? 0 : 1;
}
