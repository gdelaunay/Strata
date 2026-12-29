// src/kernels/qsa_dattn_rdna2_bench.cpp - the decode's and the drafter's attention (qsa_decode_attn_batch): the usual kernels, the usual
// chunk pass with STRATA_ATTN_MERGE_V2=1's merge, and STRATA_DATTN_RDNA2=1's, bitwise and timed on random int8 K/V (GPU, no model).
//
//   qsa_dattn_rdna2_bench [--device N] [--reps R]
//   exit 0: every case is bit-identical; 1: a difference; 77: no GPU or a build without the kernels
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_pattn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "qsa_dattn_rdna2_bench: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}
template <typename T> T* up(const std::vector<T>& h) {
    T* p = nullptr;
    ck(cudaMalloc((void**) &p, h.size() * sizeof(T) + 256), "cudaMalloc");
    ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}
}  // namespace

int main(int argc, char** argv) {
    int device = 0, reps = 60;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--device")) device = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--reps")) reps = std::max(3, std::atoi(argv[i + 1]));
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || device >= devices) { std::puts("SKIP: no such GPU"); return 77; }
    ck(cudaSetDevice(device), "cudaSetDevice");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, device), "properties");
    std::printf("device %d: %s\n", device, prop.name);

    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int64_t kCells = 40960, kHole = 8192;   // 256 cells from kHole have no page
    const int64_t pages = kCells / s.page_size, rows = kCells * s.n_head_kv, width_q = s.n_head * s.head_dim;
    std::mt19937 rng{20261229u};
    std::vector<int32_t> tab((size_t) pages);
    for (int64_t i = 0; i < pages; ++i) tab[(size_t) i] = (int32_t) i;
    std::shuffle(tab.begin(), tab.end(), rng);
    std::vector<int32_t> holed = tab;
    for (int64_t i = kHole / s.page_size; i < (kHole + 256) / s.page_size; ++i) holed[(size_t) i] = -1;
    std::vector<int8_t> c((size_t) (rows * s.head_dim));
    std::vector<uint16_t> sc((size_t) (rows * s.head_dim / 64));
    k::QsaAttnPools pools;
    const auto fill = [&] {
        for (auto& x : c) x = (int8_t) ((int) (rng() % 255u) - 127);
        for (auto& x : sc) x = (uint16_t) ((9u << 10) | (rng() & 0x3FFu));   // fp16 in [1/64, 1/32)
    };
    fill(); pools.k_q = up(c); pools.k_scale = up(sc);
    fill(); pools.v_q = up(c); pools.v_scale = up(sc);
    const int32_t* const full = up(tab);
    const int32_t* const part = up(holed);
    std::vector<float> hq((size_t) (4 * width_q));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& x : hq) x = nd(rng);
    const float* const q = up(hq);

    struct Case { const char* name; int64_t cap; int n_q; int width; bool draft, holes; };
    std::vector<Case> cases = {
        {"verify, 1 token", 2112, 1, 2112, false, false}, {"verify, 3 tokens", 2112, 3, 2112, false, false},
        {"verify, 4 tokens", 2112, 4, 2112, false, false}, {"draft, 1k cells", 32768, 1, 1024, true, false},
        {"draft, 13k cells", 32768, 1, 13000, true, false}, {"draft, 32k cells", 32768, 1, 32768, true, false},
    };
    const size_t timed = cases.size();
    for (int w : {1, 3, 31, 33, 63, 64, 65, 1023, 2051}) {   // edges of a wave and of a chunk, absent cells
        cases.push_back({"edge", 2112, 3, w, false, true});
        cases.push_back({"edge, draft", 32768, 1, w, true, true});
    }
    int failed = 0;
    std::printf("%-20s %10s %10s %10s   us a call: usual, merge v2, STRATA_DATTN_RDNA2\n", "case", "usual", "merge v2", "rdna2");
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const Case& a = cases[ci];
        std::vector<int32_t> ids((size_t) (a.n_q * a.cap)), st((size_t) (a.n_q * k::kStepCount), 0);
        for (int t = 0; t < a.n_q; ++t) {
            st[(size_t) (t * k::kStepCount + k::kStepWidth)] = a.width;
            for (int64_t j = 0; j < a.cap; ++j)
                ids[(size_t) (t * a.cap + j)] = a.draft ? (int32_t) (j + (a.holes ? kHole - 40 : 0))
                                              : a.holes && rng() % 8 == 0 ? (int32_t) (kHole + rng() % 256) : (int32_t) (rng() % (uint32_t) kCells);
        }
        int32_t *di = up(ids), *ds = up(st);
        pools.page_table = a.holes ? part : full;
        const size_t sf = (size_t) a.n_q * k::qsa_decode_attn_scratch_floats(a.cap, s), n = (size_t) (a.n_q * width_q);
        float* scratch = up(std::vector<float>(sf));
        float* out = up(std::vector<float>(n));
        std::vector<float> r[3];
        double us[3] = {};
        for (int v = 0; v < 3; ++v) {
            k::qsa_dattn_variant() = v;
            ck(cudaMemset(scratch, 0xFF, sf * 4), "fill");   // a partial read before it is written shows up
            ck(cudaMemset(out, 0x7F, n * 4), "fill");
            const auto run = [&] { k::qsa_decode_attn_batch(q, pools, di, ds, a.cap, s, scratch, out, a.n_q, nullptr); };
            run();
            ck(cudaDeviceSynchronize(), "run");
            r[v].resize(n);
            ck(cudaMemcpy(r[v].data(), out, n * 4, cudaMemcpyDeviceToHost), "read");
            if (v == 2) {   // the kernels ran, or the build has none
                float* const acc = scratch;
                if (k::qsa_dattn_rdna2_chunks(q, pools, di, ds, a.cap, s, acc, acc + (a.cap + 63) / 64 * width_q, acc + (a.cap + 63) / 64 * (width_q + s.n_head),
                                              (int64_t) k::qsa_decode_attn_scratch_floats(a.cap, s), a.n_q, nullptr) == false) {
                    std::puts("SKIP: this build has no RDNA2 kernels");
                    return 77;
                }
                ck(cudaDeviceSynchronize(), "run");
            }
            if (ci >= timed) continue;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) run();
            ck(cudaDeviceSynchronize(), "run");
            us[v] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
        }
        for (int v = 1; v < 3; ++v) {
            size_t diff = 0;
            for (size_t i = 0; i < n; ++i) diff += std::memcmp(&r[0][i], &r[v][i], 4) != 0;
            if (diff != 0) { ++failed; std::printf("DIFFERENT: %s, width %d, variant %d: %zu of %zu values\n", a.name, a.width, v, diff, n); }
        }
        if (ci < timed) std::printf("%-20s %10.1f %10.1f %10.1f\n", a.name, us[0], us[1], us[2]);
        cudaFree(di); cudaFree(ds); cudaFree(scratch); cudaFree(out);
    }
    std::printf("%zu cases, %d different\n", cases.size(), failed);
    return failed != 0;
}
