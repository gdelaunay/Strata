// bench/p350/qsa_attn_bench.cu - the prompt path's QSA attention without tensor cores: parity of qsa_prompt_attn_simt.cu and its speed.
//
//   qsa_attn_bench parity       bit for bit against qsa_decode_attn_batch (the engine's FP32 path), and the distance of both to an FP64 host sum
//   qsa_attn_bench speed [n_q]  every path at the prompt's shapes: a dense chunk (every past cell) and sparse ones (2,051 selected cells)
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_pattn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_prompt_attn_simt.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;
#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(2); } } while (0)

template <typename T> struct Dev {
    T* p = nullptr;
    explicit Dev(size_t n) { CK(cudaMalloc((void**) &p, n * sizeof(T) + 64)); }
    explicit Dev(const std::vector<T>& h) : Dev(h.size()) { CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    Dev(const Dev&) = delete;
    ~Dev() { cudaFree(p); }
};
float h2f(uint16_t b) { __half h; std::memcpy(&h, &b, 2); return __half2float(h); }
uint16_t f2h(float f) { __half h = __float2half(f); uint16_t b; std::memcpy(&b, &h, 2); return b; }

// a prompt chunk: queries at positions pos0 .. pos0 + nq - 1 over int8 pools behind a shuffled page table
struct Case {
    k::QsaShapes s = k::qsa_real_shapes();
    int64_t pos0, nq, cap, rows;
    std::vector<int8_t> kq, vq;
    std::vector<uint16_t> ks, vs;
    std::vector<int32_t> table, ids, steps;
    std::vector<float> q;
    int64_t cells = 0;   // selected cells over all queries

    // drift: the share of the older half replaced from one query to the next; masked: some pages absent (-1)
    Case(int64_t pos0_, int64_t nq_, double drift, bool masked, unsigned seed) : pos0(pos0_), nq(nq_) {
        const int64_t ctx = pos0 + nq, pages = (ctx + s.page_size - 1) / s.page_size, HD = s.head_dim;
        cap = k::qsa_selection_width(k::kTopkMaxCells, s);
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
            const int64_t nkv = pos0 + i + 1, w = k::qsa_selection_width(nkv, s);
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
    uint64_t scratch_floats;
    explicit Loaded(const Case& c)
        : kq(c.kq), vq(c.vq), ks(c.ks), vs(c.vs), table(c.table), ids(c.ids), steps(c.steps), q(c.q), attn(c.q.size()),
          scratch(32 * k::qsa_decode_attn_scratch_floats(c.cap, c.s)) {
        scratch_floats = 32 * k::qsa_decode_attn_scratch_floats(c.cap, c.s);   // prefill.cpp: attn_batch = 32
        pools.k_q = kq.p; pools.v_q = vq.p; pools.k_scale = ks.p; pools.v_scale = vs.p; pools.page_table = table.p;
        pools.storage = strata::memory::KvFormat::Int8;
    }
};

enum Path { kOld, kPattn, kMma, kSimt, kScores, kValues };
const char* kName[] = {"FP32 du moteur (OLD=1)", "pattn (sm_6x)", "prompt_attn (mma)", "simt", "  dont scores", "  dont valeurs"};
bool run(Path p, const Case& c, Loaded& d) {
    const int64_t w = c.s.n_head * c.s.head_dim;
    switch (p) {
        case kOld:
            for (int64_t t0 = 0; t0 < c.nq; t0 += 32)
                k::qsa_decode_attn_batch(d.q.p + t0 * w, d.pools, d.ids.p + t0 * c.cap, d.steps.p + t0 * k::kStepCount, c.cap, c.s, d.scratch.p,
                                         d.attn.p + t0 * w, std::min<int64_t>(32, c.nq - t0), nullptr);
            return true;
        case kPattn: return k::qsa_pattn_batch_any_arch(d.q.p, d.pools, d.ids.p, d.steps.p, c.cap, c.s, d.scratch.p, d.scratch_floats, d.attn.p, c.nq, nullptr);
#if defined(QA_WITH_MMA)
        case kMma: return k::qsa_prompt_attn_batch(d.q.p, d.pools, d.ids.p, d.steps.p, c.cap, c.s, d.attn.p, c.nq, nullptr);
#else
        case kMma: return false;
#endif
        case kSimt: return k::qsa_prompt_attn_simt(d.q.p, d.pools, d.ids.p, d.steps.p, c.cap, c.s, d.scratch.p, d.scratch_floats, d.attn.p, c.nq, nullptr);
        case kScores: case kValues:
            return k::qsa_prompt_attn_simt(d.q.p, d.pools, d.ids.p, d.steps.p, c.cap, c.s, d.scratch.p, d.scratch_floats, d.attn.p, c.nq, nullptr,
                                           p == kScores ? k::SimtAttnPhase::kScores : k::SimtAttnPhase::kValues);
    }
    return false;
}

std::vector<float> output(Path p, const Case& c, Loaded& d, bool& ok) {
    std::vector<float> y(c.q.size());
    CK(cudaMemset(d.attn.p, 0xff, y.size() * 4));
    CK(cudaMemset(d.scratch.p, 0xff, d.scratch_floats * 4));
    ok = run(p, c, d);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(y.data(), d.attn.p, y.size() * 4, cudaMemcpyDeviceToHost));
    return y;
}

// the largest error against FP64 sums over a few queries, relative to the largest output
double host_error(const Case& c, const std::vector<float>& y) {
    const int64_t HD = c.s.head_dim, G = c.s.n_head / c.s.n_head_kv, PS = c.s.page_size;
    double worst = 0, scale = 0;
    for (int64_t i = 0; i < c.nq; i += std::max<int64_t>(1, c.nq / 3)) {
        const int64_t n = c.steps[i * k::kStepCount + k::kStepWidth];
        for (int64_t h = 0; h < c.s.n_head; h += 5) {
            const float* q = &c.q[(i * c.s.n_head + h) * HD];
            std::vector<double> sc(n, -1e300);
            std::vector<int64_t> row(n, -1);
            double m = -1e300;
            for (int64_t j = 0; j < n; ++j) {
                const int32_t cell = c.ids[i * c.cap + j], page = c.table[cell / PS];
                if (page < 0) continue;
                row[j] = (page * c.s.n_head_kv + h / G) * PS + cell % PS;
                double a = 0;
                for (int64_t d = 0; d < HD; ++d) a += (double) c.kq[row[j] * HD + d] * h2f(c.ks[row[j] * 4 + d / 64]) * q[d];
                sc[j] = a / 16.0;
                m = std::max(m, sc[j]);
            }
            double L = 0;
            std::vector<double> o(HD, 0.0);
            for (int64_t j = 0; j < n; ++j) {
                if (row[j] < 0) continue;
                const double e = std::exp(sc[j] - m);
                L += e;
                for (int64_t d = 0; d < HD; ++d) o[d] += e * c.vq[row[j] * HD + d] * h2f(c.vs[row[j] * 4 + d / 64]);
            }
            for (int64_t d = 0; d < HD; ++d) {
                worst = std::max(worst, std::fabs(o[d] / L - y[(i * c.s.n_head + h) * HD + d]));
                scale = std::max(scale, std::fabs(o[d] / L));
            }
        }
    }
    return worst / scale;
}

int parity() {
    int bad = 0;
    struct S { int64_t pos0, nq; double drift; bool masked; };
    const S sets[] = {{0, 200, 0, false}, {1900, 300, 0.05, false}, {3000, 130, 0.05, false}, {3000, 70, 1.0, true}, {62, 5, 0, true}, {9000, 40, 0.3, false}, {2050, 3, 0.1, false}, {700, 1, 0, false}};
    for (const S& x : sets) {
        const Case c(x.pos0, x.nq, x.drift, x.masked, 11 + (unsigned) x.pos0);
        Loaded d(c);
        bool ok_o, ok_s;
        const uint64_t l0 = k::simt_attn_launches();
        const auto yo = output(kOld, c, d, ok_o);
        std::vector<float> ys;
        size_t diff = 0, nz = 0;
        for (int v = 2; v >= 0; --v) {
            k::simt_attn_set_variant(v);
            ys = output(kSimt, c, d, ok_s);
            bad += !ok_s;
            for (size_t i = 0; i < yo.size(); ++i) diff += std::memcmp(&yo[i], &ys[i], 4) != 0;
        }
        for (const float y : yo) nz += y != 0.0f;
        std::printf("pos %5lld requetes %3lld masque %d: %zu / 3 x %zu differents (%zu non nuls), lancements %llu, erreur contre FP64 : moteur %.2e, simt %.2e\n",
                    (long long) x.pos0, (long long) x.nq, x.masked, diff, yo.size(), nz, (unsigned long long) (k::simt_attn_launches() - l0), host_error(c, yo), host_error(c, ys));
        bad += !ok_s || diff != 0 || nz == 0 || k::simt_attn_launches() == l0;
        bool ok_m;   // the original path, where the card runs it (sm_75): another summation order, so a distance and not a bit count
        const auto ym = output(kMma, c, d, ok_m);
        if (ok_m) std::printf("    chemin d'origine (mma) : erreur contre FP64 %.2e\n", host_error(c, ym));
    }
    std::printf(bad ? "PARITE: ECHEC (%d)\n" : "PARITE: OK\n", bad);
    return bad != 0;
}

int speed(int64_t nq) {
    struct S { const char* name; int64_t pos0; double drift; };
    const S sets[] = {{"dense, positions 1024+", 1024, 0}, {"creux, positions 3000+, voisins 95 %", 3000, 0.05}, {"creux, positions 9000+, voisins 70 %", 9000, 0.3}};
    for (const S& x : sets) {
        const Case c(x.pos0, nq, x.drift, false, 5);
        Loaded d(c);
        const double mult = (double) c.cells * c.s.n_head * c.s.head_dim * 2;
        std::printf("%s : %lld requetes, %.2f M cellules, %.2e produits\n", x.name, (long long) nq, c.cells * 1e-6, mult);
        struct R { Path p; int v; };
        for (const R r : {R{kOld, 0}, R{kPattn, 0}, R{kMma, 0}, R{kSimt, 0}, R{kScores, 0}, R{kValues, 0}, R{kSimt, 1}, R{kSimt, 2}}) {
            const Path p = r.p;
            k::simt_attn_set_variant(r.v);
            double best = 1e9;
            bool ok = true;
            for (int i = 0; i < 4 && ok; ++i) {
                CK(cudaDeviceSynchronize());
                const auto a = std::chrono::steady_clock::now();
                ok = run(p, c, d);
                CK(cudaDeviceSynchronize());
                if (i > 0) best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
            }
            if (ok) std::printf("  %-24s v%d %8.2f ms  %.3fe12 produits/s\n", kName[p], r.v, best, (p >= kScores ? 0.5 : 1.0) * mult / best * 1e-9);
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    std::printf("%s, calcul %d.%d, %d SM, %d MHz\n", p.name, p.major, p.minor, p.multiProcessorCount, p.clockRate / 1000);
    if (argc > 1 && std::strcmp(argv[1], "speed") == 0) return speed(argc > 2 ? std::atoll(argv[2]) : 512);
    return parity();
}
