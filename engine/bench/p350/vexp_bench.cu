// bench/p350/vexp_bench.cu - the decode's experts held on the card (Qwen4: 2048 x 512, the model's i-quant pairs): native_expert_grouped against vexp_tu117.
//
//   vexp_bench parity FILE   every output to the bit: 1, 2, 3, 4, 5, 8 and 12 tokens, 0 to 8 experts present a token, some shared by several tokens, a null expert.
//                            Without STRATA_VEXP_TU117 (writes FILE; STRATA_EXP_MODE=4: sm_75's default), then with STRATA_VEXP_TU117=1 (compares)
//   vexp_bench speed [all]   us a call, cold weights (another layer's experts at each launch), and the line fixed + a expert; "all": every pair, else the
//                            40-layer mix.  The path is the environment's, read once a process:
//                              STRATA_EXP_MODE=4                                          sm_75's default
//                              STRATA_EXP_MODE=8 STRATA_IQ_SUB64=1                        the fused gate/up
//                              STRATA_EXP_MODE=0 STRATA_IQ_SUB64=1 STRATA_GU_SWIGLU=1     the CUDA layout
//                              STRATA_VEXP_TU117=1                                        this file's subject (BENCH_ENGINE=1: through native_expert_grouped)
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/vexp_tu117.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;
#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(2); } } while (0)
constexpr int N = 2048, FF = 512, MT = 12, LAYERS = 40;
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <typename T> T* dev(size_t n) { T* p = nullptr; CK(cudaMalloc((void**) &p, n * sizeof(T) + 256)); return p; }
int block_bytes(int type) { return type == 16 ? 66 : type == 17 ? 74 : type == 18 ? 98 : type == 21 ? 110 : type == 22 ? 82 : 56; }
void random_rows(int type, int64_t values, std::mt19937_64& rng, uint8_t* out) {
    const int by = block_bytes(type);
    for (int64_t i = 0; i < values / 256 * by; i += 2) { const uint64_t r = rng(); std::memcpy(out + i, &r, 2); }
    for (int64_t b = 0; b < values / 256; ++b) {   // a finite scale, now and then a negative or a subnormal one
        const uint16_t d = (uint16_t) (rng() % 97 == 0 ? rng() & 0x83ff : 0x1000 + (rng() & 0x7ff));
        uint8_t* p = out + b * by;
        if (type != 29) { std::memcpy(p, &d, 2); continue; }
        for (int i = 0; i < 4; ++i) p[49 + 2 * i] = (uint8_t) ((p[49 + 2 * i] & 0x0f) | (((d >> (4 * i)) & 15) << 4));
    }
}
struct Pair { int gu, d, layers; };   // the model's 40 layers: the counts keep each format's own (gate/up 21 x18, 22 x9, 16 x5, 17 x4, 18 x3, 29; down 21 x30, 18 x4, 22 x4, 16, 17)
constexpr Pair PAIRS[] = {{21, 21, 18}, {16, 21, 4}, {22, 21, 4}, {18, 21, 3}, {22, 22, 3}, {22, 18, 2}, {17, 18, 2}, {17, 21, 1}, {17, 22, 1}, {16, 17, 1}, {29, 16, 1}};

struct Lists {   // a window's lists on the card, as verify.cpp makes them: a group an expert, its entries the tokens that route it
    unsigned long long* ptr = dev<unsigned long long>(8 * MT);
    int32_t *start = dev<int32_t>(8 * MT + 1), *n = dev<int32_t>(1), *dst = dev<int32_t>(8 * MT), *tok = dev<int32_t>(8 * MT);
    int groups = 0, entries = 0;
    // `present` of each token's 8 routes are held; about 15 % of them are an expert an earlier token routes too
    template <class Blob> void make(int T, int present, std::mt19937& rng, Blob blob, bool null_one) {
        std::vector<std::vector<int>> g;
        for (int t = 0; t < T; ++t) for (int e = 0; e < present; ++e) {
            int at = -1;
            if (t && rng() % 100 < 15) for (int tries = 0; tries < 8 && at < 0; ++tries) { const int c = (int) (rng() % g.size()); if (g[c].back() != t) at = c; }
            if (at < 0) { at = (int) g.size(); g.emplace_back(); }
            g[at].push_back(t);
        }
        std::vector<unsigned long long> p(8 * MT, 0xdead0000ull); std::vector<int32_t> s(1, 0), d(8 * MT, -1), k_(8 * MT, 0);
        std::vector<int> used(T, 0);
        for (size_t i = 0; i < g.size(); ++i) {
            p[i] = null_one && i == g.size() / 2 ? 0 : blob((int) i);
            int at = s.back(); for (int t : g[i]) { d[at] = t * 8 + used[t]++; k_[at++] = t; }
            s.push_back(at);
        }
        groups = (int) g.size(); entries = s.back(); s.resize(8 * MT + 1, entries);
        CK(cudaMemcpy(ptr, p.data(), p.size() * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(start, s.data(), s.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(n, &groups, 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dst, d.data(), d.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(tok, k_.data(), k_.size() * 4, cudaMemcpyHostToDevice));
    }
};

int main(int argc, char** argv) {
    const bool speed = argc > 1 && !std::strcmp(argv[1], "speed"), all = argc > 2 && !std::strcmp(argv[2], "all");
    const bool ours = k::vexp_tu117_on() && !std::getenv("BENCH_ENGINE");
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    std::printf("%s, sm_%d%d, %d SM\n", p.name, p.major, p.minor, p.multiProcessorCount);
    cudaStream_t st; CK(cudaStreamCreate(&st));
    float* x = dev<float>((size_t) MT * N); uint8_t* xq = dev<uint8_t>((size_t) MT * N / 32 * 36); float* out = dev<float>((size_t) MT * 8 * N);
    uint8_t* scr = dev<uint8_t>(k::native_expert_scratch_bytes(MT * 8, FF));
    {
        std::mt19937 rng(5); std::normal_distribution<float> nd; std::vector<float> h((size_t) MT * N);
        for (size_t i = 0; i < h.size(); ++i) h[i] = nd(rng) * (i / 32 % 41 == 7 ? 0.0f : i % 1009 == 3 ? 60.0f : 1.0f);   // zero blocks, large values
        CK(cudaMemcpy(x, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); k::quantize_q8_1_rows(x, MT, N, xq, st); CK(cudaStreamSynchronize(st));
    }
    const auto run = [&](const k::NativeExpertLayout& L, const Lists& l, int T) {
        if (!ours) k::native_expert_grouped(L, l.ptr, l.start, l.n, l.dst, l.tok, 8 * T, 8 * T, xq, scr, out, st, 0);
        else if (!k::vexp_tu117(L, l.ptr, l.start, l.n, l.dst, l.tok, 8 * T, 8 * T, xq, scr, out, st)) { std::printf("refused: %d / %d, T=%d\n", L.gu_type, L.d_type, T); std::exit(1); }
    };
    const auto fill = [&](const k::NativeExpertLayout& L, int distinct, int copies) {   // blobs in one allocation, 256-byte slots; contents repeat, addresses do not
        const size_t slot = (L.bytes + 255) & ~(size_t) 255; std::mt19937_64 rng(3 + L.gu_type * 64 + L.d_type); std::vector<uint8_t> h(slot * distinct);
        for (int b = 0; b < distinct; ++b) { random_rows(L.gu_type, (int64_t) 2 * FF * N, rng, &h[slot * b]); random_rows(L.d_type, (int64_t) N * FF, rng, &h[slot * b + L.down_off]); }
        uint8_t* d = dev<uint8_t>(slot * distinct * copies);
        for (int c = 0; c < copies; ++c) CK(cudaMemcpy(d + slot * distinct * c, h.data(), h.size(), cudaMemcpyHostToDevice));
        return std::make_pair(d, slot);
    };
    if (!speed) {
        std::FILE* f = std::fopen(argv[2], ours || std::getenv("BENCH_ENGINE") ? "rb" : "wb"); if (!f) return 1;
        const bool check = ours || std::getenv("BENCH_ENGINE");
        int n = 0, bad = 0; size_t live = 0, wrote = 0; int nulls = 0, seen = 0; Lists l; volatile uint32_t* mapped = ours ? nullptr : k::native_expert_null_hits_mapped(0); std::vector<uint32_t> o((size_t) MT * 8 * N), r(o.size());
        for (const Pair& pr : PAIRS) {
            const auto L = k::native_expert_layout(pr.gu, pr.d, N, FF); const auto [blobs, slot] = fill(L, 24, 1);
            for (int T : {1, 2, 3, 4, 5, 8, 12}) for (int present : {0, 1, 2, 3, 5, 8}) for (int seed = 0; seed < 2; ++seed) {
                std::mt19937 rng(seed * 100 + T * 10 + present);
                uint8_t* const b0 = blobs; const size_t sl = slot;
                l.make(T, present, rng, [&](int) { return (unsigned long long) (b0 + sl * (rng() % 24)); }, seed && present > 1);
                CK(cudaMemset(out, 0x7f, o.size() * 4)); CK(cudaMemset(scr, 0x55, k::native_expert_scratch_bytes(MT * 8, FF)));
                run(L, l, T); CK(cudaStreamSynchronize(st)); if (!ours && seed && present > 1) { ++nulls; const uint32_t h = k::native_expert_null_hits_take(); seen += h != 0 && mapped && mapped[0] == h; if (mapped) mapped[0] = 0; }
                CK(cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost));
                for (uint32_t v : o) if (v != 0x7f7f7f7fu) { ++wrote; live += (v & 0x7fffffffu) != 0 && (v & 0x7f800000u) != 0x7f800000u; }
                if (!check) { std::fwrite(o.data(), 4, o.size(), f); continue; }
                if (std::fread(r.data(), 4, r.size(), f) != r.size()) { std::printf("short reference\n"); return 1; }
                size_t d = 0, first = 0; for (size_t i = 0; i < o.size(); ++i) if (o[i] != r[i]) { if (!d) first = i; ++d; }
                ++n; if (d && ++bad <= 12) { float a, b; std::memcpy(&a, &o[first], 4); std::memcpy(&b, &r[first], 4);
                    std::printf("DIFFERENT %d / %d T=%d present=%d seed=%d: %zu values, first %zu (entry %zu, row %zu) %.9g for %.9g\n", pr.gu, pr.d, T, present, seed, d, first, first / N, first % N, a, b); }
            }
            cudaFree(blobs);
        }
        std::fclose(f); std::printf("%zu values written, %.2f %% finite and not zero\n", wrote, 100.0 * live / wrote);
        if (!ours) std::printf("null experts recorded: %d of %d\n", seen, nulls); std::printf(check ? "%d checks, %d different\n" : "reference written\n", n, bad); return bad != 0;
    }
    // speed: a graph of 40 calls; every call another set of experts, 400 in turn (about 480 MB)
    const int PRES[] = {1, 2, 4, 6, 8};
    std::vector<Lists> ll(LAYERS); double mix[6][5] = {}, bytes = 0;
    for (const Pair& pr : PAIRS) {
        const auto L = k::native_expert_layout(pr.gu, pr.d, N, FF); const auto [blobs, slot] = fill(L, 40, 10); uint8_t* const b0 = blobs; const size_t sl = slot;
        bytes += (double) L.bytes * pr.layers / 40;
        if (all) std::printf("%d / %d, %.2f MB\n", pr.gu, pr.d, L.bytes / 1e6);
        int ti = 0;
        for (int T : {1, 2, 3, 4, 8, 12}) {
            double sx = 0, sy = 0, sxx = 0, sxy = 0; if (all) std::printf("  T=%d", T);
            for (int pi = 0; pi < 5; ++pi) {
                std::mt19937 rng(17 + T * 8 + PRES[pi]); int next = 0; double groups = 0;
                for (auto& l : ll) { l.make(T, PRES[pi], rng, [&](int) { return (unsigned long long) (b0 + sl * (size_t) (next++ % 400)); }, false); groups += l.groups / (double) LAYERS; }
                cudaGraph_t g; cudaGraphExec_t ge;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed)); for (auto& l : ll) run(L, l, T); CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
                double best = 1e9; for (int r = 0; r < 6; ++r) { CK(cudaStreamSynchronize(st)); const double t0 = now(); CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st)); if (r) best = std::min(best, now() - t0); }
                CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g));
                const double us = best * 1e6 / LAYERS; sx += groups; sy += us; sxx += groups * groups; sxy += groups * us; mix[ti][pi] += us * pr.layers / 40;
                if (all) std::printf("  %5.1f:%7.1f", groups, us);
            }
            const double b = (5 * sxy - sx * sy) / (5 * sxx - sx * sx); if (all) std::printf("   fixed %6.1f + %5.1f a group (%.0f GB/s)\n", (sy - b * sx) / 5, b, L.bytes / b / 1e3);
            ++ti;
        }
        cudaFree(blobs);
    }
    std::printf("the 40 layers' mix, %.2f MB an expert; us a call at 1, 2, 4, 6, 8 experts present a token\n", bytes / 1e6);
    int ti = 0;
    for (int T : {1, 2, 3, 4, 8, 12}) {
        double sx = 0, sy = 0, sxx = 0, sxy = 0; std::printf("  T=%d", T);
        for (int pi = 0; pi < 5; ++pi) {
            std::mt19937 rng(17 + T * 8 + PRES[pi]); double groups = 0; Lists& l = ll[0];
            for (int i = 0; i < LAYERS; ++i) { l.make(T, PRES[pi], rng, [&](int) { return 0ull; }, false); groups += l.groups / (double) LAYERS; }
            const double us = mix[ti][pi]; sx += groups; sy += us; sxx += groups * groups; sxy += groups * us; std::printf("  %5.1f:%7.1f", groups, us);
        }
        const double b = (5 * sxy - sx * sy) / (5 * sxx - sx * sx); std::printf("   fixed %6.1f + %5.1f a group (%.0f GB/s)\n", (sy - b * sx) / 5, b, bytes / b / 1e3); ++ti;
    }
    return 0;
}
