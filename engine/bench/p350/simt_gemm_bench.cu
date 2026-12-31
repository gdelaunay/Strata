// bench/p350/simt_gemm_bench.cu - the prompt path's dense products: parity of simt_gemm.cu and the speed of each route.
//
//   simt_gemm_bench parity     the bits of every variant and weight format against each other and dequant_f16; the distance to cuBLAS
//   simt_gemm_bench speed [T]  every route at the model's own shapes (Qwen4-35B-A3B), best of 3 after a warm-up
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/dequant_values8.cuh"
#include "strata/prefill/simt_gemm.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

// dequant_bf16.cu's other formats, not used here
namespace strata::kernels {
bool iq_supported(int) noexcept { return false; }
size_t iq_row_bytes(int, int64_t) noexcept { return 0; }
void iq_dequant_f16(int, const void*, int64_t, uint16_t*, void*, const float*) {}
void iq_dequant_f32(int, const void*, int64_t, float*, void*) {}
bool native_q8_0_packed_lookup(const void*, const int8_t**, const void**, int*, int*) { return false; }
}  // namespace strata::kernels

namespace simt = strata::prefill::simt;
namespace dq = strata::kernels::dq;

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(2); } } while (0)

__global__ void widen_kernel(const uint16_t* in, float* out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(__ushort_as_half(in[i]));
}
__global__ void round_kernel(const float* in, uint16_t* out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half_as_ushort(__float2half_rn(in[i]));
}

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { CK(cudaMalloc(&p, n)); }
    ~Dev() { cudaFree(p); }
    template <typename T> T* as() const { return reinterpret_cast<T*>(p); }
};

// Random blocks with plausible scales: the code bytes are uniform, the FP16 scales a normal positive number.
std::vector<uint8_t> random_blocks(int type, int64_t N, int64_t K, std::mt19937& rng) {
    std::vector<uint8_t> v((size_t) (N * dq::row_bytes(type, K)));
    for (auto& b : v) b = (uint8_t) rng();
    const int64_t bs = type == 8 ? 34 : type == 12 ? 144 : type == 13 ? 176 : type == 14 ? 210 : 136;
    for (size_t o = 0; o < v.size(); o += (size_t) bs) {
        const uint16_t d = (uint16_t) (0x0800 + (rng() & 0x07ff)), m = (uint16_t) (0x1000 + (rng() & 0x07ff));
        std::memcpy(&v[o + (type == 14 ? 208 : 0)], &d, 2);
        if (type == 12 || type == 13) std::memcpy(&v[o + 2], &m, 2);
    }
    return v;
}

cublasHandle_t g_h;
void gemm_ex(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K) {
    const float one = 1.0f, zero = 0.0f;
    const auto s = cublasGemmEx(g_h, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &one, W, CUDA_R_16F, (int) K, X, CUDA_R_16F,
                                (int) K, &zero, Y, CUDA_R_32F, (int) N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (s != CUBLAS_STATUS_SUCCESS) std::fprintf(stderr, "cublasGemmEx: %d\n", (int) s);
}
void sgemm(const float* X, const float* W, float* Y, int64_t T, int64_t N, int64_t K) {
    const float one = 1.0f, zero = 0.0f;
    const auto s = cublasSgemm(g_h, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &one, W, (int) K, X, (int) K, &zero, Y, (int) N);
    if (s != CUBLAS_STATUS_SUCCESS) std::fprintf(stderr, "cublasSgemm: %d\n", (int) s);
}

struct Diff { size_t bits = 0; double max_abs = 0, rel = 0; };
Diff diff(const std::vector<float>& a, const std::vector<float>& b) {
    Diff d; double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        d.bits += std::memcmp(&a[i], &b[i], 4) != 0;
        const double e = (double) a[i] - b[i];
        d.max_abs = std::max(d.max_abs, std::fabs(e)); num += e * e; den += (double) a[i] * a[i];
    }
    d.rel = den > 0 ? std::sqrt(num / den) : 0;
    return d;
}

int parity() {
    std::mt19937 rng(7);
    std::normal_distribution<float> g(0.0f, 1.0f);
    int bad = 0;
    struct S { int type; int64_t T, N, K; };
    const S shapes[] = {{12, 512, 1024, 2048}, {12, 77, 200, 2048}, {13, 512, 512, 8192}, {23, 130, 512, 2048}, {14, 33, 1000, 2048}, {8, 256, 512, 2048}, {13, 1, 136, 4096}};
    for (const S& s : shapes) {
        const int64_t T = s.T, N = s.N, K = s.K;
        std::vector<uint16_t> x((size_t) (T * K));
        std::vector<float> xf(x.size());
        for (size_t i = 0; i < x.size(); ++i) xf[i] = g(rng) * ((i % 97) == 0 ? 1e-6f : (i % 89) == 0 ? 60.0f : 1.0f);   // subnormal and large values too
        const auto wb = random_blocks(s.type, N, K, rng);
        Dev X(x.size() * 2), Xf(x.size() * 4), B(wb.size()), W((size_t) (N * K * 2)), Wf((size_t) (N * K * 4)), Y((size_t) (T * N * 4));
        CK(cudaMemcpy(Xf.p, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice));
        round_kernel<<<(unsigned) ((x.size() + 255) / 256), 256>>>(Xf.as<float>(), X.as<uint16_t>(), (int64_t) x.size());
        widen_kernel<<<(unsigned) ((x.size() + 255) / 256), 256>>>(X.as<uint16_t>(), Xf.as<float>(), (int64_t) x.size());
        CK(cudaMemcpy(B.p, wb.data(), wb.size(), cudaMemcpyHostToDevice));
        strata::kernels::dequant_f16(s.type, B.p, 0, N, K, W.as<uint16_t>(), nullptr);
        widen_kernel<<<(unsigned) ((N * K + 255) / 256), 256>>>(W.as<uint16_t>(), Wf.as<float>(), N * K);
        CK(cudaDeviceSynchronize());
        const auto run = [&](auto&& f) {
            std::vector<float> y((size_t) (T * N));
            CK(cudaMemset(Y.p, 0xff, y.size() * 4));
            f();
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(y.data(), Y.p, y.size() * 4, cudaMemcpyDeviceToHost));
            return y;
        };
        // reference: the same sums on the host, for a few outputs (ascending k, one rounding a product)
        std::vector<uint16_t> wh((size_t) (N * K)), xh(x.size());
        std::vector<float> whf(wh.size()), xhf(x.size());
        CK(cudaMemcpy(whf.data(), Wf.p, whf.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(xhf.data(), Xf.p, xhf.size() * 4, cudaMemcpyDeviceToHost));
        const uint64_t l0 = simt::launches();
        std::vector<std::vector<float>> ys;
        for (int src = 0; src < 2; ++src)
            for (int v = 0; v < 3; ++v) {
                simt::set_variant(v);
                bool ok = false;
                ys.push_back(run([&] { ok = simt::gemm(simt::kF16, X.as<uint16_t>(), src ? s.type : simt::kF16, src ? B.p : W.p, Y.as<float>(), T, N, K, 0, nullptr); }));
                if (!ok) { std::printf("  pas de noyau: type %d\n", s.type); ++bad; }
            }
        size_t host_bad = 0;
        for (int q = 0; q < 200; ++q) {
            const int64_t t = rng() % T, n = rng() % N;
            float a = 0.0f;
            for (int64_t k = 0; k < K; ++k) a = std::fma(xhf[(size_t) (t * K + k)], whf[(size_t) (n * K + k)], a);
            host_bad += std::memcmp(&a, &ys[0][(size_t) (t * N + n)], 4) != 0;
        }
        size_t var_bad = 0;
        for (size_t i = 1; i < ys.size(); ++i) var_bad += diff(ys[0], ys[i]).bits;
        const auto yc = run([&] { gemm_ex(X.as<uint16_t>(), W.as<uint16_t>(), Y.as<float>(), T, N, K); });
        const auto ysg = run([&] { sgemm(Xf.as<float>(), Wf.as<float>(), Y.as<float>(), T, N, K); });
        const Diff dc = diff(yc, ys[0]), ds = diff(ysg, ys[0]), dcs = diff(yc, ysg);
        std::printf("type %2d T %3lld N %4lld K %4lld: variantes/formats %zu bits differents, hote %zu/200, lancements %llu | contre cublasGemmEx: %zu/%zu, "
                    "ecart relatif %.2e (Sgemm contre GemmEx %.2e, contre Sgemm %.2e)\n", s.type, (long long) T, (long long) N, (long long) K, var_bad, host_bad,
                    (unsigned long long) (simt::launches() - l0), dc.bits, yc.size(), dc.rel, dcs.rel, ds.rel);
        bad += var_bad != 0 || host_bad != 0;
    }
    // BF16 x BF16 (hyper-connections, router) and FP16 x BF16: against the host's sums and cublasSgemm
    const int64_t bf[][3] = {{512, 256, 8192}, {512, 8192, 256}, {187, 256, 2048}, {130, 512, 2048}, {5, 24, 2048}, {512, 4, 8192}, {367, 4, 8192}, {130, 1, 2048}, {77, 3, 2048}};
    for (const auto& s : bf) {
        const int64_t T = s[0], N = s[1], K = s[2];
        std::vector<float> xf((size_t) (T * K)), wf((size_t) (N * K));
        std::vector<uint16_t> x(xf.size()), w(wf.size());
        const auto to_bf = [&](std::vector<float>& f, std::vector<uint16_t>& b) {   // truncated: any BF16 value will do
            for (size_t i = 0; i < f.size(); ++i) {
                uint32_t u; f[i] = g(rng) * 0.05f; std::memcpy(&u, &f[i], 4); b[i] = (uint16_t) (u >> 16); u &= 0xffff0000u; std::memcpy(&f[i], &u, 4);
            }
        };
        to_bf(xf, x); to_bf(wf, w);
        Dev X(x.size() * 2), Xf(xf.size() * 4), W(w.size() * 2), Wf(wf.size() * 4), Y((size_t) (T * N * 4));
        CK(cudaMemcpy(X.p, x.data(), x.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(Xf.p, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(W.p, w.data(), w.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(Wf.p, wf.data(), wf.size() * 4, cudaMemcpyHostToDevice));
        std::vector<std::vector<float>> ys;
        for (int v = 0; v < 4; ++v) {
            CK(cudaMemset(Y.p, 0xff, (size_t) (T * N * 4)));
            bool ok = true;
            if (v < 3) { simt::set_variant(v); simt::set_narrow(v == 0); ok = simt::gemm(simt::kBf16, X.as<uint16_t>(), simt::kBf16, W.p, Y.as<float>(), T, N, K, 0, nullptr); }
            else sgemm(Xf.as<float>(), Wf.as<float>(), Y.as<float>(), T, N, K);
            CK(cudaDeviceSynchronize());
            ys.emplace_back((size_t) (T * N));
            CK(cudaMemcpy(ys.back().data(), Y.p, (size_t) (T * N * 4), cudaMemcpyDeviceToHost));
            bad += !ok;
        }
        size_t host_bad = 0;
        for (int q = 0; q < 200; ++q) {
            const int64_t t = rng() % T, n = rng() % N;
            float a = 0.0f;
            for (int64_t k = 0; k < K; ++k) a = std::fma(xf[(size_t) (t * K + k)], wf[(size_t) (n * K + k)], a);
            host_bad += std::memcmp(&a, &ys[0][(size_t) (t * N + n)], 4) != 0;
        }
        const size_t vb = diff(ys[0], ys[1]).bits + diff(ys[0], ys[2]).bits;
        std::printf("BF16 T %3lld N %4lld K %4lld: variantes %zu bits differents, hote %zu/200 | contre cublasSgemm: ecart relatif %.2e\n", (long long) T, (long long) N,
                    (long long) K, vb, host_bad, diff(ys[3], ys[0]).rel);
        bad += vb != 0 || host_bad != 0;
    }
    simt::set_narrow(true);
    std::printf(bad ? "PARITE: ECHEC (%d)\n" : "PARITE: OK\n", bad);
    return bad != 0;
}

int speed(int64_t T) {
    {   // the hyper-connections' inject: 4 outputs of 8192 values, by the general kernel and by the narrow one
        Dev X((size_t) (T * 8192 * 2)), W(4 * 8192 * 2), Y((size_t) (T * 4 * 4));
        CK(cudaMemset(X.p, 0x3c, (size_t) (T * 8192 * 2))); CK(cudaMemset(W.p, 0x3c, 4 * 8192 * 2));
        double best[2] = {1e9, 1e9};
        for (int i = 0; i < 6; ++i)
            for (int n = 0; n < 2; ++n) {
                simt::set_narrow(n == 1); simt::set_variant(0);
                CK(cudaDeviceSynchronize());
                const auto a = std::chrono::steady_clock::now();
                for (int q = 0; q < 10; ++q) simt::gemm(simt::kBf16, X.as<uint16_t>(), simt::kBf16, W.p, Y.as<float>(), T, 4, 8192, 0, nullptr);
                CK(cudaDeviceSynchronize());
                best[n] = std::min(best[n], std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / 10);
            }
        simt::set_narrow(true);
        std::printf("inject 8192 -> 4, T %lld : noyau general %.0f us, noyau etroit %.0f us\n", (long long) T, best[0], best[1]);
    }
    struct S { const char* name; int type; int64_t N, K; };
    const S shapes[] = {{"attn_qkv  Q4_K ", 12, 8192, 2048}, {"attn_gate Q4_K ", 12, 4096, 2048}, {"ssm_out   Q5_K ", 13, 2048, 8192}, {"attn_q    IQ4_XS", 23, 8192, 2048}, {"partage   Q8_0 ", 8, 512, 2048}};
    std::mt19937 rng(7);
    std::printf("%-16s %5s %5s | %9s %9s %9s | %8s %8s %8s | %8s %8s %8s   (T %lld; ms puis 1e12 mult/s du meilleur)\n", "poids", "N", "K", "GemmEx16", "Sgemm", "+dequant",
                "f16 v0", "f16 v1", "f16 v2", "blocs v0", "blocs v1", "blocs v2", (long long) T);
    for (const S& s : shapes) {
        const auto wb = random_blocks(s.type, s.N, s.K, rng);
        Dev X((size_t) (T * s.K * 2)), Xf((size_t) (T * s.K * 4)), B(wb.size()), W((size_t) (s.N * s.K * 2)), Wf((size_t) (s.N * s.K * 4)), Y((size_t) (T * s.N * 4));
        CK(cudaMemset(X.p, 0x35, (size_t) (T * s.K * 2)));
        CK(cudaMemcpy(B.p, wb.data(), wb.size(), cudaMemcpyHostToDevice));
        strata::kernels::dequant_f16(s.type, B.p, 0, s.N, s.K, W.as<uint16_t>(), nullptr);
        widen_kernel<<<(unsigned) ((s.N * s.K + 255) / 256), 256>>>(W.as<uint16_t>(), Wf.as<float>(), s.N * s.K);
        widen_kernel<<<(unsigned) ((T * s.K + 255) / 256), 256>>>(X.as<uint16_t>(), Xf.as<float>(), T * s.K);
        const auto ms = [&](auto&& f) {
            double best = 1e9;
            for (int i = 0; i < 4; ++i) {
                CK(cudaDeviceSynchronize());
                const auto a = std::chrono::steady_clock::now();
                f();
                CK(cudaDeviceSynchronize());
                const double d = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
                if (i > 0 && d < best) best = d;
            }
            return best;
        };
        double r[9];
        r[0] = ms([&] { gemm_ex(X.as<uint16_t>(), W.as<uint16_t>(), Y.as<float>(), T, s.N, s.K); });
        r[1] = ms([&] { sgemm(Xf.as<float>(), Wf.as<float>(), Y.as<float>(), T, s.N, s.K); });
        r[2] = ms([&] { strata::kernels::dequant_f16(s.type, B.p, 0, s.N, s.K, W.as<uint16_t>(), nullptr); });
        for (int src = 0; src < 2; ++src)
            for (int v = 0; v < 3; ++v) {
                simt::set_variant(v);
                r[3 + src * 3 + v] = ms([&] { simt::gemm(simt::kF16, X.as<uint16_t>(), src ? s.type : simt::kF16, src ? B.p : W.p, Y.as<float>(), T, s.N, s.K, 0, nullptr); });
            }
        double best = r[1];
        for (int i = 3; i < 9; ++i) best = std::min(best, r[i]);
        std::printf("%-16s %5lld %5lld | %9.2f %9.2f %9.2f | %8.2f %8.2f %8.2f | %8.2f %8.2f %8.2f   %.3f (GemmEx16 %.3f)\n", s.name, (long long) s.N, (long long) s.K, r[0], r[1], r[2], r[3], r[4],
                    r[5], r[6], r[7], r[8], (double) T * s.N * s.K / best * 1e-9, (double) T * s.N * s.K / r[0] * 1e-9);
    }
    return 0;
}

int main(int argc, char** argv) {
    if (cublasCreate(&g_h) != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "cublasCreate\n"); return 2; }
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    std::printf("%s, calcul %d.%d, %d SM, %d MHz\n", p.name, p.major, p.minor, p.multiProcessorCount, p.clockRate / 1000);
    if (argc > 1 && std::strcmp(argv[1], "speed") == 0) return speed(argc > 2 ? std::atoll(argv[2]) : 512);
    return parity();
}
