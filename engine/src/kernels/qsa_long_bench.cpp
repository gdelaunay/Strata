// src/kernels/qsa_long_bench.cpp - the decode window's sparse-attention select (block scores + top-k) at long contexts:
// the stock pair against the STRATA_SELECT_LONG pair with whatever switches are set (synthetic, no model).
//
//   qsa_long_bench [queries=5] [layers=10] [windows=60]
//
//   STRATA_SCORES_DX=1      the FP32 scorer without shuffles
//   STRATA_E12_DECODE=1     the INT8 shadow, exact scores for the blocks near the threshold
//   STRATA_TOPK_MULTI=0     the one-group top-k behind either
//
// Per context: milliseconds a window for `layers` layers, and whether the selected cells are the same.  Then the same
// check on hard keys (ties at the threshold, zero rows, huge rows, NaN).  Exit code 1: some selection differs.
#include "strata/kernels/e12_decode_contract.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}
template <typename T> T* dev(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T)), "memset");
    return p;
}
template <typename T> void put(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
uint64_t hash(const std::vector<int32_t>& v) {
    uint64_t h = 1469598103934665603ull;
    for (int32_t x : v) h = (h ^ (uint32_t) x) * 1099511628211ull;
    return h;
}
} // namespace

int main(int argc, char** argv) {
    const int nq = argc > 1 ? std::atoi(argv[1]) : 5, layers = argc > 2 ? std::atoi(argv[2]) : 10, windows = argc > 3 ? std::atoi(argv[3]) : 60;
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t max_blocks = 262144 / s.idx_block + 2, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int D = (int) s.idx_dim, H = (int) s.idx_n_head;
    if (nq < 1 || nq > 8) return 2;

    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> topics(16 * D), keys((size_t) max_blocks * D), q((size_t) nq * H * D), dead(D);
    for (float& x : topics) x = nd(rng);
    for (int64_t b = 0; b < max_blocks; ++b) {            // neighbours share a topic, as the blocks of a text do
        const float* t = topics.data() + (size_t) ((b / 37) % 16) * D;
        for (int d = 0; d < D; ++d) keys[(size_t) b * D + d] = 0.4f * t[d] + nd(rng);
    }
    for (size_t i = 0; i < q.size(); ++i) q[i] = 0.5f * topics[(i / D % 5) * D + i % D] + nd(rng);
    for (float& x : dead) x = nd(rng);

    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    float *d_keys = dev<float>(keys.size()), *d_q = dev<float>(q.size()), *d_dead = dev<float>(dead.size()), *d_sc = dev<float>((size_t) nq * max_blocks);
    int32_t *d_steps = dev<int32_t>((size_t) nq * k::kStepCount), *d_ids = dev<int32_t>((size_t) nq * cap);
    const int64_t mi = k::qsa_topk_multi_scratch_ints(nq);
    int32_t* d_multi = mi > 0 ? dev<int32_t>((size_t) mi) : nullptr;
    int8_t* d_q8 = nullptr;
    uint32_t* d_meta = nullptr;
    const bool e12 = k::e12_decode::e12_decode_enabled();
    if (e12) {
        d_q8 = dev<int8_t>((size_t) max_blocks * k::e12_decode::e12_decode_shadow_row_bytes(k::e12_decode::e12_decode_mode()));
        d_meta = dev<uint32_t>((size_t) max_blocks);
        k::e12_decode_register_pooled(d_keys, d_q8, d_meta, max_blocks, false);
        if (!k::qsa_e12_decode_prepare_scratch(0, st, nq, max_blocks)) return 2;
    }
    put(d_q, q);
    put(d_dead, dead);
    auto load_keys = [&] {
        put(d_keys, keys);
        if (e12) k::e12_decode_quantize_pooled_rows(d_keys, d_q8, d_meta, 0, max_blocks, st);
        ck(cudaDeviceSynchronize(), "sync");
    };
    auto at = [&](int64_t ctx) {
        std::vector<int32_t> steps((size_t) nq * k::kStepCount);
        for (int i = 0; i < nq; ++i) k::qsa_step_fill(steps.data() + (size_t) i * k::kStepCount, ctx - nq + i, s);
        put(d_steps, steps);
        ck(cudaMemset(d_ids, 0xA5, (size_t) nq * cap * 4), "memset");
        ck(cudaDeviceSynchronize(), "sync");
    };
    auto stock = [&] {
        k::qsa_block_scores(d_keys, d_dead, d_q, d_steps, nq, max_blocks, s, d_sc, st);
        k::qsa_block_topk(d_sc, d_steps, nq, max_blocks, cap, s, d_ids, st);
    };
    auto longer = [&] {
        k::qsa_block_scores_long(d_keys, d_dead, d_q, d_steps, nq, max_blocks, s, d_sc, st, -1);
        k::qsa_block_topk_long(d_sc, d_steps, nq, max_blocks, cap, s, d_ids, st, -1, d_multi);
    };
    auto ids = [&] {
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<int32_t> h((size_t) nq * cap);
        ck(cudaMemcpy(h.data(), d_ids, h.size() * 4, cudaMemcpyDeviceToHost), "down");
        return h;
    };
    auto timed = [&](auto&& f) {
        for (int i = 0; i < layers; ++i) f();
        ck(cudaStreamSynchronize(st), "sync");
        const auto t0 = std::chrono::steady_clock::now();
        for (int w = 0; w < windows; ++w) {
            for (int i = 0; i < layers; ++i) f();
            ck(cudaStreamSynchronize(st), "sync");
        }
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / windows;
    };

    int bad = 0;
    load_keys();
    std::printf("%d queries, %d layers, ms a window (E12 %d)\n   cells   stock    long   ids\n", nq, layers, (int) e12);
    for (int64_t ctx : {13000, 32000, 64000, 100000, 150000, 200000, 262000}) {
        at(ctx);
        const double a = timed(stock);
        const auto ia = ids();
        at(ctx);
        const double b = timed(longer);
        const auto ib = ids();
        const bool same = ia == ib;
        bad += !same;
        std::printf("%8lld %7.3f %7.3f   %s %016llx\n", (long long) ctx, a, b, same ? "same" : "DIFFER", (unsigned long long) hash(ib));
    }
    for (int pattern = 0; pattern < 5; ++pattern) {
        const char* name[] = {"ties", "zero rows", "huge rows", "NaN rows", "all equal"};
        const std::vector<float> keep = keys;
        for (int64_t b = 0; b < max_blocks; ++b) {
            float* r = keys.data() + (size_t) b * D;
            for (int d = 0; d < D; ++d) {
                if (pattern == 0) r[d] = keep[(size_t) (b % 97) * D + d];
                if (pattern == 1 && b % 3 != 0) r[d] = 0.f;
                if (pattern == 2 && b % 11 == 0) r[d] *= 1e20f;
                if (pattern == 3 && b % 501 == 0 && d == 5) r[d] = std::numeric_limits<float>::quiet_NaN();
                if (pattern == 4) r[d] = keep[(size_t) d];
            }
        }
        load_keys();
        for (int64_t ctx : {70001, 199998}) {
            at(ctx); stock(); const auto ia = ids();
            at(ctx); longer(); const auto ib = ids();
            const bool same = ia == ib;
            bad += !same;
            std::printf("%-10s %7lld   %s %016llx\n", name[pattern], (long long) ctx, same ? "same" : "DIFFER", (unsigned long long) hash(ib));
        }
        keys = keep;
    }
    std::printf(bad ? "%d selections DIFFER\n" : "every selection is the same\n", bad);
    return bad ? 1 : 0;
}
