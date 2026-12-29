// src/kernels/rdna2_mmvq_bench.cpp - the dense projections of Qwen4-35B-A3B GSQ-RCO IQ3_XXS at 1..8 columns:
// native_mmvq (what runs by default), the interleaved kernels at 1 / 2 / 4 rows a wave and rdna2_mmvq at 1 / 2 rows.
//
//     rdna2_mmvq_bench [reps, default 200; 0 = parity only] [device, default 0]
//
// Every variant's output is compared bit for bit with native_mmvq's.  Times are GPU events around back-to-back calls
// over copies of the weights that exceed the 32 MB cache (cold, as a layer finds them); the interleaved kernels'
// time includes the launch that interleaves their input.  The last table sums the calls of one decode window (its
// layers' formats, head included) on this card.  Exit code 1 if an output of rdna2_mmvq differs (the interleaved kernels
// add IQ4_XS in the one-column kernel's order, not native_mmvq's: they differ there by design).  The last tables compare
// STRATA_FUSE_LAUNCHES=2's launches with those they replace: a GDN layer's projections and gates (three, one) and the head of
// the expert half, routing to doorbell and the shared expert (six, three).
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/moe_front_rdna2.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/rdna2_mmvq.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <tuple>
#include <vector>

namespace K = strata::kernels;

namespace {

struct Case { const char* name; int type, n_in, n_out, bytes, scale_at[2], calls; };   // calls: of this shape and format a window
const Case CASES[] = {
    {"qkv/q Q4_K", 12, 2048, 8192, 144, {0, 2}, 7},     {"qkv/q Q5_K", 13, 2048, 8192, 176, {0, 2}, 17},
    {"qkv/q IQ4_XS", 23, 2048, 8192, 136, {0, -1}, 16}, {"gate Q4_K", 12, 2048, 4096, 144, {0, 2}, 6},
    {"gate Q5_K", 13, 2048, 4096, 176, {0, 2}, 14},     {"gate IQ4_XS", 23, 2048, 4096, 136, {0, -1}, 10},
    {"out Q4_K", 12, 4096, 2048, 144, {0, 2}, 7},       {"out Q5_K", 13, 4096, 2048, 176, {0, 2}, 20},
    {"out Q6_K", 14, 4096, 2048, 210, {208, -1}, 9},    {"out IQ4_XS", 23, 4096, 2048, 136, {0, -1}, 4},
    {"head Q6_K", 14, 2048, 248320, 210, {208, -1}, 1}, {"odd rows Q5_K", 13, 2048, 2051, 176, {0, 2}, 0},
    {"odd rows Q6_K", 14, 4096, 1027, 210, {208, -1}, 0},
};
enum Var { REF, IL1, IL2, IL4, R1, R2, NVAR };
const char* const NAMES[NVAR] = {"native", "il r1", "il r2", "il r4", "rdna2 r1", "rdna2 r2"};

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("GPU error: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
void* dev_alloc(size_t n) { void* p = nullptr; ck(cudaMalloc(&p, n), "malloc"); return p; }

struct Io { void *xq, *xil; float* y; };

bool has(Var v, int T) {
    if (v == REF) return true;
    if (v <= IL4) return T >= 2 && (v != IL4 || T <= 4);
    return T >= 2;
}
void call(Var v, const Case& c, const void* w, const Io& io, int T, cudaStream_t s) {
    K::rdna2_mmvq_tune(v == R1 ? 1 : v == R2 ? 2 : 0);
    if (v >= IL1 && v <= IL4) {
        K::native_mmvq_il_tune(v == IL1 ? 1 : v == IL2 ? 2 : 4);
        K::native_q8_1_interleave(io.xq, io.xil, c.n_in, T, s);
        K::native_mmvq_il(c.type, w, io.xq, io.xil, io.y, c.n_in, c.n_out, T, s);
        K::native_mmvq_il_tune(0);
    } else {
        K::native_mmvq(c.type, w, io.xq, io.y, c.n_in, c.n_out, T, s);
    }
}

// q/k/v, z and the alpha / beta gates of a GDN layer: the three launches against the one; outputs that differ
long long gdn_layer(int reps, cudaStream_t s) {
    constexpr int N = 2048, C = 8192, Z = 4096, H = 32;
    std::printf("\na GDN layer's projections and gates, us\n%-8s %2s %9s %9s\n", "format", "T", "3 calls", "1 launch");
    long long bad = 0;
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    std::mt19937 rng(4711);
    std::normal_distribution<float> nd(0.f, 1.f);
    const auto floats = [&](size_t n, float scale) {
        std::vector<float> v(n);
        for (float& f : v) f = scale * nd(rng);
        void* p = dev_alloc(n * 4);
        ck(cudaMemcpy(p, v.data(), n * 4, cudaMemcpyHostToDevice), "floats");
        return (float*) p;
    };
    const auto bf16 = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (uint16_t& h : v) { const float f = 0.02f * nd(rng); uint32_t u; std::memcpy(&u, &f, 4); h = (uint16_t) (u >> 16); }
        void* p = dev_alloc(n * 2);
        ck(cudaMemcpy(p, v.data(), n * 2, cudaMemcpyHostToDevice), "bf16");
        return (uint16_t*) p;
    };
    float *x = floats((size_t) 8 * N, 1.f), *dt = floats(H, 1.f), *ssm = floats(H, 1.f);
    uint16_t *wa = bf16((size_t) H * N), *wb = bf16((size_t) H * N);
    void* xq = dev_alloc(K::native_q8_1_bytes(N, 8));
    K::quantize_q8_1_rows(x, 8, N, xq, s);
    constexpr size_t OUT = (size_t) 8 * (C + Z + 2 * H);
    float* y = (float*) dev_alloc(OUT * 4);
    for (const auto& [type, bytes, name, second] : {std::tuple{12, 144, "Q4_K", 2}, std::tuple{13, 176, "Q5_K", 2}, std::tuple{23, 136, "IQ4_XS", 0}}) {
        const size_t wbytes = (size_t) (C + Z) * (N / 256) * bytes;
        std::vector<uint8_t> b(wbytes);
        for (size_t i = 0; i + 4 <= wbytes; i += 4) { const uint32_t r = rng(); std::memcpy(&b[i], &r, 4); }
        for (size_t k = 0; k < wbytes / bytes; ++k)
            for (int at : {0, second}) { const uint16_t h = (uint16_t) (((5u + rng() % 5u) << 10) | (rng() & 0x3ffu)); std::memcpy(&b[k * bytes + at], &h, 2); }
        std::vector<void*> w(reps > 0 ? (size_t(64) << 20) / wbytes + 1 : 1);
        for (void*& p : w) { p = dev_alloc(wbytes); ck(cudaMemcpy(p, b.data(), wbytes, cudaMemcpyHostToDevice), "weights"); }
        for (int T = 2; T <= 8; ++T) {
            const auto run = [&](bool one, const void* wq) {
                const void* wz = (const uint8_t*) wq + (size_t) C * (N / 256) * bytes;
                float *z = y + (size_t) T * C, *gate = z + (size_t) T * Z, *beta = gate + (size_t) T * H;
                if (one) {
                    const K::GdnProj p{wq, wz, xq, y, z, N, C, Z, x, wa, wb, dt, ssm, gate, beta};
                    if (!K::rdna2_gdn_proj(p, type, type, N, H, T, s)) { std::printf("not taken\n"); std::exit(1); }
                } else {
                    bool ok = K::rdna2_mmvq(type, wq, xq, y, N, C, T, s);   // what native_mmvq runs, but for a Pascal card's Q4_K
                    K::gdn_ab_multi(x, wa, wb, dt, ssm, gate, beta, N, H, T, s);
                    ok = K::rdna2_mmvq(type, wz, xq, z, N, Z, T, s) && ok;
                    if (!ok) { std::printf("not taken\n"); std::exit(1); }
                }
            };
            K::rdna2_mmvq_tune(2);
            std::vector<uint32_t> o[2];
            double us[2] = {};
            for (int one = 0; one < 2; ++one) {
                o[one].resize((size_t) T * (C + Z + 2 * H));
                ck(cudaMemset(y, 0xff, OUT * 4), "memset");
                run(one, w[0]);
                ck(cudaStreamSynchronize(s), "run");
                ck(cudaMemcpy(o[one].data(), y, o[one].size() * 4, cudaMemcpyDeviceToHost), "read");
            }
            size_t n = 0;
            for (size_t i = 0; i < o[0].size(); ++i) n += o[0][i] != o[1][i];
            bad += n != 0;
            std::vector<double> t[2];
            for (int round = 0; reps > 0 && round < 5; ++round)
                for (int one = 0; one < 2; ++one) {
                    for (int i = 0; i < 4; ++i) run(one, w[i % w.size()]);
                    ck(cudaEventRecord(e0, s), "record");
                    for (int i = 0; i < reps; ++i) run(one, w[i % w.size()]);
                    ck(cudaEventRecord(e1, s), "record");
                    ck(cudaEventSynchronize(e1), "wait");
                    float ms = 0;
                    ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                    t[one].push_back(1000.0 * ms / reps);
                }
            for (int one = 0; one < 2 && reps > 0; ++one) { std::sort(t[one].begin(), t[one].end()); us[one] = t[one][2]; }
            std::printf("%-8s %2d %9.1f %9.1f", name, T, us[0], us[1]);
            if (n) std::printf("  %zu outputs differ!", n);
            std::printf("\n");
        }
        for (void* p : w) cudaFree(p);
    }
    return bad;
}

// the head of the expert half: router, top k, doorbell with the plan, shared expert; outputs that differ
long long expert_head(int reps, cudaStream_t s) {
    constexpr int N = 2048, F = 512, E = 256, TOP = 8, CAP = 8 * TOP;
    std::printf("\nthe head of the expert half, us\n%2s %9s %9s\n", "T", "6 calls", "3");
    long long bad = 0;
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.f, 1.f);
    const auto up = [&](const void* p, size_t n) { void* d = dev_alloc(n); ck(cudaMemcpy(d, p, n, cudaMemcpyHostToDevice), "upload"); return d; };
    std::vector<float> xh((size_t) 8 * N);
    for (float& f : xh) f = nd(rng);
    std::vector<uint16_t> wr((size_t) (E + 1) * N);
    for (uint16_t& h : wr) { const float f = 0.03f * nd(rng); uint32_t u; std::memcpy(&u, &f, 4); h = (uint16_t) (u >> 16); }
    std::vector<uint8_t> q((size_t) 3 * F * N / 32 * 34);
    for (size_t i = 0; i < q.size(); ++i) q[i] = (uint8_t) rng();
    for (size_t i = 0; i < q.size(); i += 34) { const uint16_t h = (uint16_t) ((4u + rng() % 3u) << 10 | (rng() & 0x3ffu)); std::memcpy(&q[i], &h, 2); }
    std::vector<int32_t> resident(E);
    for (int32_t& r : resident) r = rng() % 5 ? (int32_t) (rng() % 4000) : -1;
    float* x = (float*) up(xh.data(), xh.size() * 4);
    uint16_t* w = (uint16_t*) up(wr.data(), wr.size() * 2);
    const int32_t* res = (const int32_t*) up(resident.data(), E * 4);
    void* xq = dev_alloc(K::native_q8_1_bytes(N, 8));
    K::quantize_q8_1_rows(x, 8, N, xq, s);
    std::vector<void*> sh(reps > 0 ? (size_t(64) << 20) / q.size() + 1 : 1);
    for (void*& p : sh) p = up(q.data(), q.size());
    constexpr size_t WORDS = (size_t) 8 * (E + 1 + 2 * F + F / 32 * 9 + N + 2 * TOP + N + TOP) + 4 + 4096;
    uint32_t* o = (uint32_t*) dev_alloc(WORDS * 4);
    for (int T = 2; T <= 8; ++T) {
        const auto run = [&](bool fused, const void* weights) {
            const uint8_t* g = (const uint8_t*) weights;
            const size_t part = q.size() / 3;
            uint32_t* p = o;
            const auto take = [&](size_t n) { uint32_t* r = p; p += 8 * n; return r; };
            K::MoeFront f{};
            f.n = T; f.k = TOP; f.x = x; f.xq = xq; f.w_router = w; f.w_gate = w + (size_t) E * N;
            f.logits = (float*) take(E); f.gate_logit = (float*) take(1);
            f.sh_gate = g; f.sh_up = g + part; f.sh_down = g + 2 * part;
            f.gate = (float*) take(F); f.up = (float*) take(F); f.sh_xq = take(F / 32 * 9); f.shared = (float*) take(N);
            f.ids = (int*) take(TOP); f.weights = (float*) take(TOP); f.x_out = (float*) take(N); f.ids_out = (int32_t*) take(TOP);
            f.seq = p; f.plan = (int32_t*) p + 4;   // holds 8-byte pointers
            f.res = res; f.cache_base = nullptr; f.slot_off = nullptr; f.blob = 1 << 20; f.capx = CAP; f.mark = T % 2 != 0;
            if (fused) {
                if (!K::moe_front_rdna2(f, s)) { std::printf("not taken\n"); std::exit(1); }
                return;
            }
            if (!K::bf16_gemv_fp32_mmvf_multi_aux(x, N, f.w_router, f.logits, E, N, E, T, f.w_gate, f.gate_logit, 1, s, true)) { std::printf("no router product\n"); std::exit(1); }
            K::router_top10(f.logits, T, E, TOP, f.ids, f.weights, s);
            if (!K::doorbell_hits_plan(x, f.ids, (int64_t) T * N, T * TOP, TOP, f.x_out, f.ids_out, f.seq, res, E, f.cache_base, f.slot_off, f.blob, f.plan, f.capx, f.mark, s)) {
                std::printf("no doorbell\n");
                std::exit(1);
            }
            if (!K::native_mmvq_pair(8, f.sh_gate, f.sh_up, xq, f.gate, f.up, N, F, T, s)) {
                K::native_mmvq(8, f.sh_gate, xq, f.gate, N, F, T, s);
                K::native_mmvq(8, f.sh_up, xq, f.up, N, F, T, s);
            }
            K::native_swiglu_quantize_q8_1(f.gate, f.up, f.sh_xq, F, T, s);
            K::native_mmvq(8, f.sh_down, f.sh_xq, f.shared, F, N, T, s);
        };
        std::vector<uint32_t> got[2];
        for (int fused = 0; fused < 2; ++fused) {
            got[fused].resize(WORDS);
            ck(cudaMemset(o, 0, WORDS * 4), "memset");
            run(fused, sh[0]);
            ck(cudaStreamSynchronize(s), "run");
            ck(cudaMemcpy(got[fused].data(), o, WORDS * 4, cudaMemcpyDeviceToHost), "read");
        }
        size_t n = 0;
        for (size_t i = 0; i < WORDS; ++i) n += got[0][i] != got[1][i];
        bad += n != 0;
        double us[2] = {};
        std::vector<double> t[2];
        for (int round = 0; reps > 0 && round < 5; ++round)
            for (int fused = 0; fused < 2; ++fused) {
                for (int i = 0; i < 4; ++i) run(fused, sh[i % sh.size()]);
                ck(cudaEventRecord(e0, s), "record");
                for (int i = 0; i < reps; ++i) run(fused, sh[i % sh.size()]);
                ck(cudaEventRecord(e1, s), "record");
                ck(cudaEventSynchronize(e1), "wait");
                float ms = 0;
                ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                t[fused].push_back(1000.0 * ms / reps);
            }
        for (int fused = 0; fused < 2 && reps > 0; ++fused) { std::sort(t[fused].begin(), t[fused].end()); us[fused] = t[fused][2]; }
        std::printf("%2d %9.1f %9.1f", T, us[0], us[1]);
        if (n) std::printf("  %zu words differ!", n);
        std::printf("\n");
    }
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
#if defined(_WIN32)
    _putenv_s("STRATA_HIP_MMVQ_IL", "1");   // HIP: the interleaved kernels are opt-in (native_mmvq does not use them)
#else
    setenv("STRATA_HIP_MMVQ_IL", "1", 1);
#endif
    const int reps = argc > 1 ? std::atoi(argv[1]) : 200;
    ck(cudaSetDevice(argc > 2 ? std::atoi(argv[2]) : 0), "device");
    cudaDeviceProp pr{};
    int dev = 0;
    cudaGetDevice(&dev);
    ck(cudaGetDeviceProperties(&pr, dev), "properties");
    std::printf("%s, %d reps, us a call\n%-14s %2s", pr.name, reps, "case", "T");
    for (const char* n : NAMES) std::printf(" %9s", n);
    std::printf("\n");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    double window[9][NVAR] = {};
    long long bad = 0;
    for (const Case& c : CASES) {
        const size_t wbytes = (size_t) c.n_out * (c.n_in / 256) * c.bytes;
        std::mt19937 rng(77u + (unsigned) c.type * 131u + (unsigned) c.n_out);
        std::vector<uint32_t> raw(wbytes / 4 + 1);
        for (auto& v : raw) v = rng();
        auto* b = reinterpret_cast<uint8_t*>(raw.data());
        for (size_t k = 0; k < wbytes / c.bytes; ++k)
            for (int at : c.scale_at)
                if (at >= 0) {   // block scales: normal fp16 values, so that every output is finite
                    const uint32_t r = rng();
                    const uint16_t h = (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
                    std::memcpy(b + k * c.bytes + at, &h, 2);
                }
        const size_t copies = reps == 0 || c.calls == 0 ? 1 : (size_t(64) << 20) / wbytes + 1;
        std::vector<void*> w(copies);
        for (void*& p : w) { p = dev_alloc(wbytes); ck(cudaMemcpy(p, b, wbytes, cudaMemcpyHostToDevice), "weights"); }
        std::vector<float> x((size_t) 8 * c.n_in);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (float& v : x) v = nd(rng);
        auto* xf = (float*) dev_alloc(x.size() * 4);
        ck(cudaMemcpy(xf, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        const Io io{dev_alloc(K::native_q8_1_bytes(c.n_in, 8)), dev_alloc(K::native_q8_1_il_bytes(c.n_in, 8)),
                    (float*) dev_alloc((size_t) 8 * c.n_out * 4)};
        K::quantize_q8_1_rows(xf, 8, c.n_in, io.xq, s);
        for (int T = 1; T <= 8; ++T) {
            std::vector<uint32_t> ref((size_t) T * c.n_out), out(ref.size());
            double us[NVAR] = {};
            bool diff[NVAR] = {};
            for (int v = 0; v < NVAR; ++v) {
                if (!has((Var) v, T)) continue;
                std::vector<uint32_t>& o = v == REF ? ref : out;
                ck(cudaMemset(io.y, 0xff, o.size() * 4), "memset");
                call((Var) v, c, w[0], io, T, s);
                ck(cudaStreamSynchronize(s), "run");
                ck(cudaMemcpy(o.data(), io.y, o.size() * 4, cudaMemcpyDeviceToHost), "read");
                if (v == REF) {
                    for (uint32_t u : ref) {
                        float f;
                        std::memcpy(&f, &u, 4);
                        if (!std::isfinite(f)) { std::printf("%s: the reference is not finite\n", c.name); return 1; }
                    }
                } else if (std::memcmp(ref.data(), out.data(), ref.size() * 4) != 0) {
                    diff[v] = true;
                    bad += v >= R1;
                    size_t n = 0;
                    double rms = 0, dmax = 0;   // against the reference's rms: 1e-7 is a rounding order, more is a wrong value
                    for (size_t i = 0; i < ref.size(); ++i) {
                        float a, d;
                        std::memcpy(&a, &ref[i], 4);
                        std::memcpy(&d, &out[i], 4);
                        n += ref[i] != out[i];
                        rms += (double) a * a;
                        dmax = std::isfinite(d) ? std::max(dmax, std::fabs((double) a - d)) : INFINITY;
                    }
                    std::printf("  %s T%d %s: %zu of %zu differ, worst %.1e of the rms\n", c.name, T, NAMES[v], n, ref.size(),
                                dmax / std::sqrt(rms / (double) ref.size()));
                }
            }
            if (reps > 0 && c.calls > 0) {
                const int n = c.n_out > 100000 ? std::max(10, reps / 10) : reps;
                std::vector<double> t[NVAR];
                for (int round = 0; round < 3; ++round)   // the variants interleaved, the median round of each
                    for (int v = 0; v < NVAR; ++v) {
                        if (!has((Var) v, T)) continue;
                        for (int i = 0; i < 8; ++i) call((Var) v, c, w[i % copies], io, T, s);
                        ck(cudaEventRecord(e0, s), "record");
                        for (int i = 0; i < n; ++i) call((Var) v, c, w[i % copies], io, T, s);
                        ck(cudaEventRecord(e1, s), "record");
                        ck(cudaEventSynchronize(e1), "wait");
                        float ms = 0;
                        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                        t[v].push_back(1000.0 * ms / n);
                    }
                for (int v = 0; v < NVAR; ++v) {
                    const Var src = has((Var) v, T) ? (Var) v : REF;
                    if (v == src) { std::sort(t[v].begin(), t[v].end()); us[v] = t[v][1]; }
                    window[T][v] += c.calls * us[src] / 1000.0;
                }
            }
            std::printf("%-14s %2d", c.name, T);
            for (int v = 0; v < NVAR; ++v) {
                if (!has((Var) v, T)) std::printf(" %9s", "-");
                else std::printf(" %8.1f%c", us[v], diff[v] ? '!' : ' ');
            }
            std::printf("\n");
        }
        for (void* p : w) cudaFree(p);
        cudaFree(xf); cudaFree(io.xq); cudaFree(io.xil); cudaFree(io.y);
    }
    if (reps > 0) {
        std::printf("\nms a window (all dense projections and the head on this card)\n%2s", "T");
        for (const char* n : NAMES) std::printf(" %9s", n);
        std::printf("\n");
        for (int T = 1; T <= 8; ++T) {
            std::printf("%2d", T);
            for (int v = 0; v < NVAR; ++v) std::printf(" %9.2f", window[T][v]);
            std::printf("\n");
        }
    }
    bad += gdn_layer(reps, s);
    bad += expert_head(reps, s);
    std::printf("\nrdna2_mmvq_bench: rdna2 %s (%lld outputs differ, marked !)\n", bad ? "DIFFERENT" : "bitwise ok", bad);
    return bad ? 1 : 0;
}
