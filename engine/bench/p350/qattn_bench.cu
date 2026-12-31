// bench/p350/qattn_bench.cu - the decode's QSA attention over INT8 pools: qsa_decode_attn_batch's kernels against qattn_tu117.
//
//   qattn_bench parity   every output to the bit against what a T1000 runs today (STRATA_ATTN_V3=1: attn_chunk_q8_v3_kernel,
//                        attn_merge_kernel).  The print it ends with covers qsa_decode_attn_batch's outputs: run again under another environment, it must not move
//   qattn_bench speed    us a call, cold K and V (another layer's at each call), 1 to 4 and 8 queries.  The first line is the environment's path:
//                          STRATA_ATTN_V3=1                                   sm_75's default
//                          STRATA_ATTN_V3=1 STRATA_ATTN_MERGE_V2=1            and the merge with its loads batched (STRATA_ATTN_DAILY=1 sets only that)
//                          STRATA_ATTN_V3=0 STRATA_ATTN_DAILY=1               the pre-sm_75 chunk kernel
//                          STRATA_ATTN_LANECELL=1                             a cell a thread
//                        and the second qattn_tu117
#include "strata/kernels/qattn_tu117.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <vector>

namespace k = strata::kernels;
#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(2); } } while (0)
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

template <typename T> struct Dev {
    T* p = nullptr;
    explicit Dev(size_t n) { CK(cudaMalloc((void**) &p, n * sizeof(T) + 64)); }
    explicit Dev(const std::vector<T>& h) : Dev(h.size()) { CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    Dev(const Dev&) = delete;
    ~Dev() { cudaFree(p); }
};
float h2f(uint16_t b) { __half h; std::memcpy(&h, &b, 2); return __half2float(h); }
uint16_t f2h(float f) { __half h = __float2half(f); uint16_t b; std::memcpy(&b, &h, 2); return b; }

// a window: queries at positions pos0 .. pos0 + nq - 1 over int8 pools behind a shuffled page table
struct Case {
    k::QsaShapes s = k::qsa_real_shapes();
    int64_t pos0, nq, cap, rows;
    std::vector<int8_t> kq, vq;
    std::vector<uint16_t> ks, vs;
    std::vector<int32_t> table, ids, steps;
    std::vector<float> q;
    int64_t cells = 0;   // selected cells over all queries

    // drift: the share of the older half replaced from one query to the next; masked: some pages absent (-1)
    Case(int64_t pos0_, int64_t nq_, double drift, bool masked, unsigned seed, int64_t cap_ = 0) : pos0(pos0_), nq(nq_) {
        const int64_t ctx = pos0 + nq, pages = (ctx + s.page_size - 1) / s.page_size, HD = s.head_dim;
        cap = cap_ ? cap_ : k::qsa_selection_width(k::kTopkMaxCells, s);
        rows = pages * s.n_head_kv * s.page_size;
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.f, 2.f);
        std::uniform_real_distribution<float> sc(0.005f, 0.03f);
        kq.resize(rows * HD); vq.resize(rows * HD); ks.resize(rows * 4); vs.resize(rows * 4);
        for (size_t i = 0; i < kq.size(); i += 4) { const uint32_t a = rng(), b = rng(); std::memcpy(&kq[i], &a, 4); std::memcpy(&vq[i], &b, 4); }
        for (auto& x : ks) x = f2h(sc(rng));
        for (auto& x : vs) x = f2h(sc(rng));
        for (size_t i = 3; i < ks.size(); i += 101)   // an all-zero group: codes and scale 0
            for (int side = 0; side < 2; ++side) { (side ? vs : ks)[i] = 0; std::memset(&(side ? vq : kq)[i * 64], 0, 64); }
        table.resize(pages);
        for (int64_t i = 0; i < pages; ++i) table[i] = (int32_t) i;
        std::shuffle(table.begin(), table.end(), rng);
        if (masked) for (int64_t i = 5; i < pages; i += 37) table[i] = -1;
        q.resize(nq * s.n_head * HD);
        for (auto& x : q) x = nd(rng) * 0.4f;
        ids.assign(nq * cap, 0);
        steps.assign(nq * k::kStepCount, 0);
        std::vector<int32_t> blocks;   // the selection is made of whole blocks of four cells plus the incomplete tail
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t nkv = pos0 + i + 1, w = cap_ ? nkv : k::qsa_selection_width(nkv, s);
            steps[i * k::kStepCount + k::kStepPos] = (int32_t) (nkv - 1);
            steps[i * k::kStepCount + k::kStepNKv] = (int32_t) nkv;
            steps[i * k::kStepCount + k::kStepNBid] = (int32_t) (nkv / s.idx_block);
            steps[i * k::kStepCount + k::kStepWidth] = (int32_t) w;
            cells += w;
            int32_t* sel = &ids[i * cap];
            if (w == nkv) { for (int64_t c = 0; c < w; ++c) sel[c] = (int32_t) c; continue; }
            const int64_t tail = w - s.idx_top_k, nb = s.idx_top_k / s.idx_block, avail = (nkv - tail) / s.idx_block;
            if (blocks.empty()) {
                std::vector<int32_t> all(avail);
                for (int64_t b = 0; b < avail; ++b) all[b] = (int32_t) b;
                std::shuffle(all.begin(), all.end(), rng);
                blocks.assign(all.begin(), all.begin() + nb);
            } else {
                for (int64_t r = 0; r < (int64_t) (drift * nb); ++r) {
                    const int32_t b = (int32_t) (rng() % avail);
                    if (std::find(blocks.begin(), blocks.end(), b) == blocks.end()) blocks[rng() % nb] = b;
                }
            }
            std::vector<int32_t> v(blocks);
            std::sort(v.begin(), v.end());
            int64_t o = 0;
            for (const int32_t b : v) for (int j = 0; j < 4; ++j) sel[o++] = b * 4 + j;
            for (int64_t c = nkv - tail; c < nkv; ++c) sel[o++] = (int32_t) c;
        }
    }
};

struct Loaded {
    Dev<int8_t> kq, vq;
    Dev<uint16_t> ks, vs;
    Dev<int32_t> table, ids, steps;
    Dev<float> q, attn, scratch;
    k::QsaAttnPools pools;
    explicit Loaded(const Case& c)
        : kq(c.kq), vq(c.vq), ks(c.ks), vs(c.vs), table(c.table), ids(c.ids), steps(c.steps), q(c.q), attn(c.q.size()),
          scratch(c.nq * k::qsa_decode_attn_scratch_floats(c.cap, c.s)) {
        pools.k_q = kq.p; pools.v_q = vq.p; pools.k_scale = ks.p; pools.v_scale = vs.p; pools.page_table = table.p;
        pools.storage = strata::memory::KvFormat::Int8;
    }
};

void engine(const Case& c, Loaded& d, cudaStream_t st) { k::qsa_decode_attn_batch(d.q.p, d.pools, d.ids.p, d.steps.p, c.cap, c.s, d.scratch.p, d.attn.p, c.nq, st); }
void ours(const Case& c, Loaded& d, cudaStream_t st) {
    if (!k::qattn_tu117(d.q.p, d.pools, d.ids.p, d.steps.p, c.cap, c.s, d.scratch.p, d.attn.p, c.nq, st)) { std::printf("refused\n"); std::exit(1); }
}
using Path = std::function<void(const Case&, Loaded&, cudaStream_t)>;

int main(int argc, char** argv) {
    const bool speed = argc > 1 && !std::strcmp(argv[1], "speed");
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    std::printf("%s, sm_%d%d, %d SM\n", p.name, p.major, p.minor, p.multiProcessorCount);
    cudaStream_t st; CK(cudaStreamCreate(&st));
    if (!speed) {
        int n = 0, bad = 0; size_t values = 0, live = 0; uint64_t print = 1469598103934665603ull;   // of the engine's outputs: the same for every path of the environment
        const auto check = [&](const Case& c, const char* what) {
            Loaded d(c); std::vector<uint32_t> a(c.q.size()), b(c.q.size());
            const auto out = [&](const Path& f, std::vector<uint32_t>& y) {
                CK(cudaMemset(d.attn.p, 0xff, y.size() * 4)); CK(cudaMemset(d.scratch.p, 0xff, c.nq * k::qsa_decode_attn_scratch_floats(c.cap, c.s) * 4));
                f(c, d, st); CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(y.data(), d.attn.p, y.size() * 4, cudaMemcpyDeviceToHost));
            };
            out(engine, a); out(ours, b);
            size_t diff = 0, first = 0; for (size_t i = 0; i < a.size(); ++i) { if (a[i] != b[i]) { if (!diff) first = i; ++diff; } live += (a[i] & 0x7fffffffu) && (a[i] & 0x7f800000u) != 0x7f800000u; }
            for (uint32_t v : a) print = (print ^ v) * 1099511628211ull;
            ++n; values += a.size();
            if (diff && ++bad <= 12) { float x, y; std::memcpy(&x, &b[first], 4); std::memcpy(&y, &a[first], 4); std::printf("DIFFERENT %s pos %lld nq %lld: %zu, first %zu: %.9g for %.9g\n", what, (long long) c.pos0, (long long) c.nq, diff, first, x, y); }
        };
        for (const int64_t pos : {0, 5, 62, 63, 64, 255, 1023, 1500, 2047, 2048, 2050, 3438, 9000}) for (const int64_t nq : {1, 2, 3, 4, 5, 8, 12})
            for (const bool masked : {false, true}) check(Case(pos, nq, 0.05, masked, (unsigned) (pos * 31 + nq * 2 + masked)), masked ? "pages absent" : "window");
        for (const int64_t cap : {4096, 8192, 32768}) for (const int64_t nq : {1, 3}) for (const int64_t pos : {100, 4000}) check(Case(pos, nq, 0, false, (unsigned) (cap + nq), cap), "drafter");
        std::printf("%zu values, %.2f %% finite and not zero\n%d checks, %d different; the engine's outputs %016llx\n", values, 100.0 * live / values, n, bad, (unsigned long long) print);
        return bad != 0;
    }
    // a graph of 20 calls over 10 layers' pools: each call finds its K and V cold (over 2 MB a query)
    constexpr int LAYERS = 10, CALLS = 20;
    for (const int64_t cells : {256, 586, 1024, 2051}) {
        std::printf("%lld cells\n", (long long) cells);
        for (int which = 0; which < 2; ++which) {
            const Path f = which ? Path(ours) : Path(engine); std::printf("  %-8s", which ? "tu117" : "engine");
            for (const int64_t nq : {1, 2, 3, 4, 8}) {
                Case c(cells == 2051 ? 8190 : cells - nq, nq, 0.02, false, 7);
                std::vector<std::unique_ptr<Loaded>> d; for (int l = 0; l < LAYERS; ++l) d.push_back(std::make_unique<Loaded>(c));
                cudaGraph_t g; cudaGraphExec_t ge; CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed)); for (int i = 0; i < CALLS; ++i) f(c, *d[i % LAYERS], st);
                CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
                double best = 1e9; for (int r = 0; r < 8; ++r) { CK(cudaStreamSynchronize(st)); const double t0 = now(); CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st)); if (r) best = std::min(best, now() - t0); }
                CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g)); std::printf("  T=%lld %7.1f us", (long long) nq, best * 1e6 / CALLS);
            }
            std::printf("\n");
        }
    }
    return 0;
}
