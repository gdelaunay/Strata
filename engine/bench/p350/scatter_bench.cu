// bench/p350/scatter_bench.cu - moe_scatter_add, the layer-major prompt's add of a group's expert rows to their tokens, on a layer's groups.
//   scatter_bench [tokens]     us a layer, and a checksum of acc; STRATA_PF_SCATTER_TOK=1 for the kernel that takes a token a block: the checksum is the same
#include "strata/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(2); } } while (0)
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) {
    constexpr int N = 2048, K = 8, NE = 256, PER = 4;   // a group: 4 experts, as the 64 groups a layer of the archived runs
    const int T = argc > 1 ? std::atoi(argv[1]) : 2100;
    std::mt19937 rng(3); std::vector<std::vector<int>> of(NE);
    for (int t = 0; t < T; ++t) { std::vector<int> s; while ((int) s.size() < K) { const int e = std::min<int>(NE - 1, (int) (NE * std::pow(rng() / 4294967296.0, 1.6))); if (std::find(s.begin(), s.end(), e) == s.end()) s.push_back(e); } for (int e : s) of[e].push_back(t); }
    struct Group { int at_u, at_o, at_r, nu, nr; }; std::vector<Group> gs; std::vector<int32_t> tok, off, rows; std::vector<float> w; int maxr = 1;
    for (int g = 0; g < NE / PER; ++g) {
        Group G{(int) tok.size(), (int) off.size(), (int) rows.size(), 0, 0}; std::vector<std::pair<int, int>> p;
        for (int e = 0; e < PER; ++e) for (int t : of[g * PER + e]) p.emplace_back(t, (int) p.size());
        std::sort(p.begin(), p.end()); G.nr = (int) p.size(); maxr = std::max(maxr, G.nr);
        for (int i = 0; i < G.nr; ++i) { if (i == 0 || p[i].first != p[i - 1].first) { tok.push_back(p[i].first); off.push_back(i); ++G.nu; } rows.push_back(p[i].second); w.push_back((rng() % 1000) / 4000.0f); }
        off.push_back(G.nr); gs.push_back(G);
    }
    const auto up = [](const void* h, size_t b) { void* d; CK(cudaMalloc(&d, b + 64)); CK(cudaMemcpy(d, h, b, cudaMemcpyHostToDevice)); return d; };
    std::vector<float> dm((size_t) maxr * N); for (auto& x : dm) x = (int) (rng() % 20001 - 10000) * 1e-4f;
    float *Dm = (float*) up(dm.data(), dm.size() * 4), *acc; CK(cudaMalloc((void**) &acc, (size_t) T * N * 4)); auto *dt = (int32_t*) up(tok.data(), tok.size() * 4), *dof = (int32_t*) up(off.data(), off.size() * 4), *dr = (int32_t*) up(rows.data(), rows.size() * 4);
    float* dw = (float*) up(w.data(), w.size() * 4); cudaStream_t st; CK(cudaStreamCreate(&st)); double best = 1e9;
    for (int i = 0; i < 8; ++i) {
        CK(cudaMemsetAsync(acc, 0, (size_t) T * N * 4, st)); CK(cudaStreamSynchronize(st)); const double t0 = now();
        for (const Group& g : gs) if (g.nu > 0) strata::prefill::moe_scatter_add(Dm, dt + g.at_u, dof + g.at_o, dr + g.at_r, dw + g.at_r, g.nu, acc, st);
        CK(cudaStreamSynchronize(st)); best = std::min(best, now() - t0);
    }
    std::vector<uint32_t> a((size_t) T * N); CK(cudaMemcpy(a.data(), acc, a.size() * 4, cudaMemcpyDeviceToHost)); uint64_t h = 1469598103934665603ull; for (uint32_t x : a) h = (h ^ x) * 1099511628211ull;
    std::printf("%d tokens, %zu groups, %zu tokens of groups, %zu rows: %.0f us a layer, %.1f GB/s, acc %016llx\n", T, gs.size(), tok.size(), rows.size(), best * 1e6, (rows.size() + 2.0 * tok.size()) * N * 4 / best / 1e9, (unsigned long long) h);
    return 0;
}
