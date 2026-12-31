// bench/p350/head_planes_bench.cu - the two-pass output head (head_planes_tu117.cu) against native_mmvq.
//
//   head_planes_bench parity [rows]   k = 1, 20, 64 best rows exact to the bit, every other row strictly below them and not under its own score; k = 0 and
//                                     head_planes_full: every row to the bit.  Random and adverse data, 1, 2, 4 and 12 columns
//   head_planes_bench speed [rows]    today's kernels, the full product, each pass, against how far the k-th best score stands from the others
#include "../../src/kernels/cuda/head_planes_tu117.cu"

#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <thread>
#include <vector>

namespace k = strata::kernels;
#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(2); } } while (0)

template <typename T> struct Dev {
    T* p = nullptr;
    explicit Dev(size_t n) { CK(cudaMalloc((void**) &p, n * sizeof(T) + 64)); }
    Dev(const Dev&) = delete;
    ~Dev() { cudaFree(p); }
};
uint16_t f2h(float f) { __half h = __float2half(f); uint16_t b; std::memcpy(&b, &h, 2); return b; }
float hf(uint16_t b) { __half h; std::memcpy(&h, &b, 2); return __half2float(h); }

constexpr int N = 2048;
int V = 248320;
using Row = std::vector<float>;   // 2048 values

// ggml's Q6_K order: weight i of a block <-> its nibble of ql and its two bits of qh
int code(const k::Q6Block& b, int i) {
    const int j = i / 128, l = i % 128, h = l % 64;
    return ((b.ql[j * 64 + h] >> (l >= 64 ? 4 : 0)) & 15) | (((b.qh[j * 32 + h % 32] >> (2 * (l / 32))) & 3) << 4);
}
void set_code(k::Q6Block& b, int i, int q) {
    const int j = i / 128, l = i % 128, h = l % 64, s = l >= 64 ? 4 : 0, t = 2 * (l / 32);
    uint8_t &lo = b.ql[j * 64 + h], &hi = b.qh[j * 32 + h % 32];
    lo = uint8_t((lo & ~(15 << s)) | ((q & 15) << s));
    hi = uint8_t((hi & ~(3 << t)) | ((q >> 4) << t));
}
float weight(const k::Q6Block* r, int i) { const auto& b = r[i / 256]; return hf(b.d) * float(b.scales[(i % 256) / 16]) * float(code(b, i % 256) - 32); }

// normal weights, quantized as Q6_K does: 16 of them share a scale that puts the largest at 32, either sign
std::vector<k::Q6Block> make_head() {
    std::vector<k::Q6Block> w(size_t(V) * 8);
    const unsigned nt = std::max(1u, std::thread::hardware_concurrency() / 2);
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < nt; ++t) pool.emplace_back([&, t] {
        std::mt19937 rng(1000 + t);
        std::normal_distribution<float> nd;
        std::vector<float> g(1 << 16);
        for (auto& x : g) x = nd(rng);
        uint64_t s = 88172645463325252ull + t;
        for (size_t b = w.size() * t / nt; b < w.size() * (t + 1) / nt; ++b) {
            k::Q6Block& o = w[b];
            std::memset(&o, 0, sizeof o);
            float v[256], big = 0.f, m[16];
            for (int i = 0; i < 256; i += 4) {
                s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                for (int j = 0; j < 4; ++j) v[i + j] = g[(s >> (16 * j)) & 0xffff];
            }
            for (int q = 0; q < 16; ++q) {
                m[q] = 0.f;
                for (int i = 0; i < 16; ++i) if (std::fabs(v[q * 16 + i]) > std::fabs(m[q])) m[q] = v[q * 16 + i];
                if (std::fabs(m[q]) > std::fabs(big)) big = m[q];
            }
            const float d = big / 32.f / 128.f * 0.01f;
            o.d = f2h(d);
            for (int q = 0; q < 16; ++q) {
                const int sc = std::max(-128, std::min(127, (int) std::lround(-m[q] / big * 128.f)));
                o.scales[q] = int8_t(sc);
                const float step = sc ? hf(o.d) * float(sc) * 100.f : 1.f;
                for (int i = 0; i < 16; ++i) set_code(o, q * 16 + i, std::max(0, std::min(63, (int) std::lround(v[q * 16 + i] / step) + 32)));
            }
        }
    });
    for (auto& t : pool) t.join();
    return w;
}

struct Bench {
    std::vector<k::Q6Block> hw = make_head();
    Dev<uint8_t> w{size_t(V) * 1680}, p{size_t(V) * 1680}, scratch{k::head_planes_scratch_bytes(V)};
    Dev<float> x{N * 16}, ya{size_t(V) * 12}, yb{size_t(V) * 12};
    Dev<uint8_t> xq{k::native_q8_1_bytes(N, 12)}, xil{k::native_q8_1_il_bytes(N, 12)};
    std::vector<float> ha = std::vector<float>(size_t(V) * 12), hb = ha;
    int32_t* kh = nullptr;
    cudaStream_t st = nullptr;
    int bad = 0;
    Bench() { CK(cudaStreamCreate(&st)); CK(cudaMallocHost((void**) &kh, 4)); upload(); }
    void upload() {
        CK(cudaMemcpy(w.p, hw.data(), size_t(V) * 1680, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(p.p, w.p, size_t(V) * 1680, cudaMemcpyDeviceToDevice));
        if (!k::head_planes_pack(p.p, N, V, scratch.p, st)) { std::puts("pack: refused"); std::exit(2); }
    }
    void set_x(const std::vector<Row>& cols) {
        for (size_t c = 0; c < cols.size(); ++c) CK(cudaMemcpy(x.p + c * N, cols[c].data(), N * 4, cudaMemcpyHostToDevice));
        k::native_quantize_q8_1(x.p, xq.p, N, (int) cols.size(), st);
        CK(cudaStreamSynchronize(st));
    }
    void ref(int T) {
        k::native_mmvq(14, w.p, xq.p, ya.p, N, V, T, st);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(ha.data(), ya.p, size_t(V) * T * 4, cudaMemcpyDeviceToHost));
    }
    void got(int T) { CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(hb.data(), yb.p, size_t(V) * T * 4, cudaMemcpyDeviceToHost)); }
    long diff(int T) const {
        long n = 0;
        for (size_t i = 0; i < size_t(V) * T; ++i) n += std::memcmp(&ha[i], &hb[i], 4) != 0 && !(ha[i] != ha[i] && hb[i] != hb[i]);
        return n;
    }
    void check_full(const char* name, int T) {
        ref(T);
        CK(cudaMemset(yb.p, 0x7f, size_t(V) * T * 4));
        k::head_planes_full(p.p, xq.p, yb.p, V, T, scratch.p, st);
        got(T);
        const long a = diff(T);
        long b = 0, c = -1;
        if (T <= k::kHeadPlanesMaxT) {
            CK(cudaMemset(yb.p, 0x7f, size_t(V) * T * 4));
            *kh = 0;
            k::head_planes_top(p.p, xq.p, yb.p, V, T, kh, scratch.p, st);
            got(T);
            b = diff(T);
        }
        if (T <= 8 && k::native_mmvq_il_supported(14, T, V)) {   // the engine's other path to the same scores
            if (T > 1) k::native_q8_1_interleave(xq.p, xil.p, N, T, st);
            k::native_mmvq_il(14, w.p, xq.p, xil.p, yb.p, N, V, T, st);
            got(T);
            c = diff(T);
        }
        bad += a != 0 || b != 0 || c > 0;
        std::printf("%-12s T=%-2d full product: %ld different scores, k = 0: %ld, native_mmvq_il: %ld%s\n", name, T, a, b, c, a || b || c > 0 ? "  ERROR" : "");
    }
    void check_top(const char* name, int T, int K) {
        ref(T);
        CK(cudaMemset(yb.p, 0x7f, size_t(V) * T * 4));
        CK(cudaMemset(scratch.p, 0, sizeof(k::State)));   // the two passes even where the previous window told to give them up
        *kh = K;
        k::head_planes_top(p.p, xq.p, yb.p, V, T, kh, scratch.p, st);
        got(T);
        const auto s1 = k::head_planes_stats(scratch.p);
        long wrong_top = 0, not_below = 0, under = 0, exact = 0;
        float z = 0.f;
        for (int c = 0; c < T; ++c) {
            const float *a = &ha[size_t(c) * V], *b = &hb[size_t(c) * V];
            std::vector<float> o(a, a + V);
            const bool nan = std::any_of(o.begin(), o.end(), [](float v) { return !std::isfinite(v); });
            if (nan) { z = -1.f; for (int i = 0; i < V; ++i) wrong_top += std::memcmp(a + i, b + i, 4) != 0 && !(a[i] != a[i] && b[i] != b[i]); continue; }
            std::nth_element(o.begin(), o.begin() + K - 1, o.end(), std::greater<float>());
            const float kth = o[K - 1];
            double m = 0, v = 0;
            for (int i = 0; i < V; ++i) m += a[i];
            m /= V;
            for (int i = 0; i < V; ++i) v += (a[i] - m) * (a[i] - m);
            z += float((kth - m) / std::max(1e-30, std::sqrt(v / V))) / T;
            for (int i = 0; i < V; ++i) {
                const bool same = std::memcmp(a + i, b + i, 4) == 0;
                exact += same;
                if (a[i] >= kth) wrong_top += !same;
                else if (!same) { not_below += !(b[i] < kth); under += b[i] < a[i]; }
            }
        }
        const bool e = wrong_top || not_below || under || s1.two_pass != 1;
        bad += e;
        std::printf("%-12s T=%-2d k=%-3d k-th best at %5.1f sigma: %ld best rows wrong, %ld others not below, %ld bounds under the score; bit 1 read %.3f%%, whole %.4f%%%s\n", name, T, K, z,
                    wrong_top, not_below, under, 100.0 * s1.rows_bit1 / V / T, 100.0 * s1.rows_exact / V / T, e ? "  ERROR" : "");
    }
    Row weights_of(int r) const { Row v(N); for (int i = 0; i < N; ++i) v[i] = weight(&hw[size_t(r) * 8], i); return v; }
};

Row noise(std::mt19937& g, float s = 1.f) { std::normal_distribution<float> nd(0.f, s); Row x(N); for (auto& v : x) v = nd(g); return x; }
// a state that lines up with `n` rows: they score far above the others, as a language model's candidates do.  `cosine`: with their mean direction
Row toward(const Bench& b, std::mt19937& g, int n, float cosine) {
    Row dir(N, 0.f), x = noise(g);
    for (int j = 0; j < n; ++j) {
        const Row w = b.weights_of(int(g() % V));
        const float a = 1.f + 0.5f * float(n - j) / n;
        for (int i = 0; i < N; ++i) dir[i] += a * w[i];
    }
    double d2 = 0, x2 = 0;
    for (int i = 0; i < N; ++i) { d2 += double(dir[i]) * dir[i]; x2 += double(x[i]) * x[i]; }
    const float s = cosine * float(std::sqrt(x2 / d2));
    for (int i = 0; i < N; ++i) x[i] = x[i] * std::sqrt(1.f - cosine * cosine) + s * dir[i];
    return x;
}
std::vector<Row> cols(int T, const std::function<Row(int)>& f) { std::vector<Row> v; for (int c = 0; c < T; ++c) v.push_back(f(c)); return v; }

int parity() {
    Bench b;
    std::mt19937 g(7);
    const auto all = [&](const char* name, const std::function<Row(int)>& f) {
        for (int T : {1, 2, 4}) {
            b.set_x(cols(T, f));
            for (int K : {1, 20, 64}) b.check_top(name, T, K);
        }
        b.set_x(cols(4, f));
        b.check_top(name, 3, k::kHeadPlanesMaxK);
    };
    all("noise", [&](int) { return noise(g); });
    all("candidates", [&](int c) { return toward(b, g, 40 + 20 * c, 0.6f); });
    all("one row", [&](int) { return toward(b, g, 1, 0.5f); });
    all("channels", [&](int c) { Row x = toward(b, g, 40, 0.5f); for (int i = 0; i < 6; ++i) x[(i * 331 + c) % N] *= 40.f; return x; });
    all("sparse", [&](int c) { Row x(N, 0.f); for (int i = 0; i < 5; ++i) x[(i * 401 + c * 7) % N] = 1.f - 0.3f * i; return x; });
    all("tiny", [&](int) { return noise(g, 1e-30f); });
    all("zero", [&](int) { return Row(N, 0.f); });   // every score equal
    for (uint16_t d : {0x7c00, 0x7e00}) {   // an activation scale at infinity, NaN (sigma -1: reference scores not finite, every row must then be the reference's)
        b.set_x(cols(2, [&](int) { return noise(g); }));
        CK(cudaMemcpy(b.xq.p + 64 * 36 + 13 * 36, &d, 2, cudaMemcpyHostToDevice));
        b.check_top("not finite", 2, 20);
    }
    for (int T : {1, 2, 3, 4, 5, 8, 12}) { b.set_x(cols(T, [&](int c) { return toward(b, g, 40, 0.2f * (c % 4)); })); b.check_full("noise", T); }

    // rows written against the bound: the two low bits of 300 rows all push the score the way of the activations, which no assumption of chance allows;
    // and 100 copies of one of the best rows
    const Row x = noise(g);
    const auto worst = [&](int r) {
        for (int i = 0; i < N; ++i) {
            k::Q6Block& q = b.hw[size_t(r) * 8 + i / 256];
            const float s = hf(q.d) * float(q.scales[(i % 256) / 16]) * x[i];
            set_code(q, i % 256, (code(q, i % 256) & 60) | (s > 0.f ? 3 : 0));
        }
    };
    for (int i = 0; i < 300; ++i) worst(int(g() % V));
    b.upload();
    b.set_x({x, x, noise(g), x});
    for (int T : {1, 4}) for (int K : {1, 20, 64}) b.check_top("adverse", T, K);
    b.check_full("adverse", 4);
    b.ref(1);
    const int top = int(std::max_element(b.ha.begin(), b.ha.begin() + V) - b.ha.begin());
    for (int i = 0; i < 100; ++i) std::memcpy(&b.hw[size_t(g() % V) * 8], &b.hw[size_t(top) * 8], 1680);
    b.upload();
    b.set_x({x, x, noise(g), x});
    for (int T : {1, 4}) for (int K : {1, 20, 64}) b.check_top("copies", T, K);
    std::printf(b.bad ? "parity: %d ERRORS\n" : "parity: OK\n", b.bad);
    return b.bad != 0;
}

double time_ms(cudaStream_t st, const std::function<void()>& f, int n = 9) {
    std::vector<double> t;
    for (int i = 0; i < n + 1; ++i) {
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        CK(cudaEventRecord(a, st)); f(); CK(cudaEventRecord(b, st));
        CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        if (i) t.push_back(ms);
        cudaEventDestroy(a); cudaEventDestroy(b);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

int speed() {
    Bench b;
    std::mt19937 g(11);
    k::Scratch s;
    k::lay(b.scratch.p, V, &s);
    std::printf("bytes: full product %.1f MB, first pass %.1f MB (%.1f%%), beside the weights %.2f MiB\n", V * 1680e-6, V * 1184e-6, 118400.0 / 1680, k::head_planes_scratch_bytes(V) / 1048576.0);
    for (int T : {1, 2, 3, 4, 8, 12}) {
        b.set_x(cols(T, [&](int) { return toward(b, g, 40, 0.6f); }));
        const double old = time_ms(b.st, [&] { k::native_mmvq(14, b.w.p, b.xq.p, b.ya.p, N, V, T, b.st); });
        double il = 0;
        if (T <= 8 && k::native_mmvq_il_supported(14, T, V))
            il = time_ms(b.st, [&] { if (T > 1) k::native_q8_1_interleave(b.xq.p, b.xil.p, N, T, b.st); k::native_mmvq_il(14, b.w.p, b.xq.p, b.xil.p, b.ya.p, N, V, T, b.st); });
        const double full = time_ms(b.st, [&] { k::head_planes_full(b.p.p, b.xq.p, b.yb.p, V, T, b.scratch.p, b.st); });
        std::printf("T=%-2d native_mmvq %.3f ms, native_mmvq_il %.3f, full product on the new layout %.3f", T, old, il, full);
        if (T <= k::kHeadPlanesMaxT) {
            *b.kh = 20;
            k::head_planes_top(b.p.p, b.xq.p, b.yb.p, V, T, b.kh, b.scratch.p, b.st);
            const auto* w = b.p.p;
            CK(cudaMemsetAsync(b.scratch.p, 0, sizeof(k::State), b.st));
            const double t0 = time_ms(b.st, [&] { k::begin_kernel<<<T, 32, 0, b.st>>>((const k::XBlock*) b.xq.p, s.x, s.st, b.kh, V, T, true); });
            const double t1 = time_ms(b.st, [&] { k::launch_bound(w, s, b.yb.p, V, T, b.st); });
            const double t2 = time_ms(b.st, [&] { k::seed_kernel<<<T, dim3(32, k::kSeeds / 32), 0, b.st>>>(w, s.x, s.st, s.cand, V); });
            const double t3 = time_ms(b.st, [&] { k::launch_full(w, s, b.yb.p, V, T, true, b.st); });
            std::printf("; begin %.3f, first pass %.3f, threshold %.3f, idle full %.3f", t0, t1, t2, t3);
        }
        std::puts("");
    }
    for (int T : {1, 2, 4})
        for (float co : {0.f, 0.3f, 0.45f, 0.6f, 0.75f, 0.9f})
            for (int K : {1, 20}) {
                b.set_x(cols(T, [&](int) { return toward(b, g, 40, co); }));
                b.check_top("sweep", T, K);
                std::printf("      two passes %.3f ms\n", time_ms(b.st, [&] {
                    CK(cudaMemsetAsync(b.scratch.p, 0, sizeof(k::State), b.st));
                    k::head_planes_top(b.p.p, b.xq.p, b.yb.p, V, T, b.kh, b.scratch.p, b.st);
                }, 5));
            }
    return b.bad != 0;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc > 2) V = std::atoi(argv[2]) / 128 * 128;
    return argc > 1 && std::strcmp(argv[1], "speed") == 0 ? speed() : parity();
}
