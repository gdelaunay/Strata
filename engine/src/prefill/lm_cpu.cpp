// src/prefill/lm_cpu.cpp - the CPU's part of the layer-major prompt read (strata/prefill/lm_cpu.hpp)
#include "strata/prefill/lm_cpu.hpp"

#include "strata/core/expert_source.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/rows32.hpp"
#include "strata/prefill/simt_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

namespace strata::prefill {
namespace {

using Clock = std::chrono::steady_clock;
double ms_between(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

constexpr int kRoutes = 8;          // experts a token
constexpr int kTaskRows = 64;       // the most rows of one expert in one task
constexpr int kBlock = 32;          // weight rows walked before the next group of tokens: they stay in the core's own cache

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx2,fma"))) void weighted_sum(const float* rows, const float* w, int n, float* out) {
    for (int d = 0; d < n; d += 8) {
        __m256 s = _mm256_setzero_ps();
        for (int k = 0; k < kRoutes; ++k) s = _mm256_fmadd_ps(_mm256_set1_ps(w[k]), _mm256_loadu_ps(rows + (size_t) k * n + d), s);
        _mm256_storeu_ps(out + d, s);
    }
}
bool cpu_ok() { return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"); }
#else
void weighted_sum(const float*, const float*, int, float*) {}
bool cpu_ok() { return false; }
#endif

struct Blob { const uint8_t* p = nullptr; size_t up = 0, down = 0; };   // gate rows, and how far the up and down rows are from them
struct Task { int32_t e, at, n; };                                      // n rows of expert e from place `at` of the sorted rows

struct Slot {
    cudaEvent_t ready = nullptr, in = nullptr, out = nullptr;           // attention half done | inputs in RAM | sums back in VRAM
    int64_t t0 = 0, n = 0;
    float* x = nullptr;
    bool done = false;
    int64_t layer = 0;
    std::vector<float> base;                                            // checking: the rows before any expert
};

}  // namespace

struct LmCpu::Impl {
    kernels::cpu::ExpertPool* pool;
    int device;
    cudaStream_t down = nullptr, up = nullptr;
    std::vector<Slot> slots;
    int64_t cap = 0;                                                    // tokens the buffers hold
    float *x = nullptr, *out = nullptr, *w = nullptr;                   // pinned: inputs, sums, route weights
    int32_t* ids = nullptr;                                             // pinned: routes
    // the current layer (written while the worker is idle or on another copy: a job carries its own)
    struct Layer { kernels::cpu::NativeFmt f; std::vector<Blob> blob; };
    std::shared_ptr<Layer> layer;
    int64_t layer_at = 0;
    struct Job { int c; std::shared_ptr<Layer> layer; };
    std::deque<Job> jobs;
    bool busy = false, stop = false;
    std::string failed;
    std::mutex mu;
    std::condition_variable cv;
    std::thread th;
    // work of one job
    std::vector<kernels::cpu::Act32> act;
    std::vector<float> rows;
    std::vector<int32_t> place;
    std::vector<Task> tasks;
    // the balance
    double rate = 0.0, layer_ms = 0.0, eta = 0.8;                       // tokens a ms | a layer's length | the part of it the CPU is given
    bool starved = false, waited = false, timed = false;
    Clock::time_point t_layer;
    // since the last report
    int64_t did = 0, seen = 0;
    double busy_ms = 0.0, starved_ms = 0.0;

    void free_buffers() {
        for (void* p : {(void*) x, (void*) out, (void*) w, (void*) ids}) if (p) cudaFreeHost(p);
        x = out = w = nullptr; ids = nullptr; cap = 0;
    }
    void compute(const Slot& s, const Layer& ly);
    void loop();
};

namespace {
struct Ctx {
    const kernels::cpu::NativeFmt* f;
    const Blob* blob;
    const Task* tasks;
    const int32_t* place;
    const float *x, *w;
    kernels::cpu::Act32* act;
    float *rows, *out;
    int64_t n;
};
void quant_task(void* vp, int i) {
    const Ctx& c = *(const Ctx*) vp;
    const int64_t N = c.f->n_embd;
    for (int64_t t = (int64_t) i * 16; t < std::min<int64_t>(c.n, (int64_t) (i + 1) * 16); ++t) kernels::cpu::act32_quant(c.x + t * N, (int) N, c.act + t * (N / 256));
}
void expert_task(void* vp, int i) {
    using kernels::cpu::Act32;
    const Ctx& c = *(const Ctx*) vp;
    const Task& k = c.tasks[i];
    const Blob& b = c.blob[k.e];
    const kernels::cpu::NativeFmt& f = *c.f;
    const int N = (int) f.n_embd, FF = (int) f.n_ff;
    thread_local std::vector<float> ff;
    thread_local std::vector<Act32> hq;
    ff.resize((size_t) kTaskRows * FF); hq.resize((size_t) kTaskRows * (FF / 256));
    const Act32 *a[kTaskRows], *hp[kTaskRows];
    float *h[kTaskRows], *o[kTaskRows], gate[8][kBlock], up[8][kBlock], *gp[8], *upp[8];
    for (int j = 0; j < 8; ++j) { gp[j] = gate[j]; upp[j] = up[j]; }
    for (int r = 0; r < k.n; ++r) {
        const int32_t at = c.place[(size_t) k.at + r];
        a[r] = c.act + (size_t) (at / kRoutes) * (N / 256);
        h[r] = ff.data() + (size_t) r * FF;
        hp[r] = hq.data() + (size_t) r * (FF / 256);
        o[r] = c.rows + (size_t) at * N;
    }
    for (int r = 0; r < FF; r += kBlock)
        for (int g = 0; g < k.n; g += 8) {
            const int nt = std::min(8, k.n - g), nr = std::min(kBlock, FF - r);
            kernels::cpu::rows32(f.gu_type, b.p + (size_t) r * f.gu_row, f.gu_row, N, a + g, nt, gp, nr);
            kernels::cpu::rows32(f.gu_type, b.p + b.up + (size_t) r * f.gu_row, f.gu_row, N, a + g, nt, upp, nr);
            for (int t = 0; t < nt; ++t) for (int j = 0; j < nr; ++j) h[g + t][r + j] = (gate[t][j] / (1.0f + std::exp(-gate[t][j]))) * up[t][j];
        }
    for (int r = 0; r < k.n; ++r) kernels::cpu::act32_quant(h[r], FF, hq.data() + (size_t) r * (FF / 256));
    for (int r = 0; r < N; r += kBlock)
        for (int g = 0; g < k.n; g += 8) {
            const int nt = std::min(8, k.n - g);
            float* op[8];
            for (int t = 0; t < nt; ++t) op[t] = o[g + t] + r;
            kernels::cpu::rows32(f.d_type, b.p + b.down + (size_t) r * f.d_row, f.d_row, FF, hp + g, nt, op, std::min(kBlock, N - r));
        }
}
void sum_task(void* vp, int i) {
    const Ctx& c = *(const Ctx*) vp;
    const int N = (int) c.f->n_embd;
    for (int64_t t = (int64_t) i * 16; t < std::min<int64_t>(c.n, (int64_t) (i + 1) * 16); ++t)
        weighted_sum(c.rows + (size_t) t * kRoutes * N, c.w + t * kRoutes, N, c.out + t * N);
}
}  // namespace

void LmCpu::Impl::compute(const Slot& s, const Layer& ly) {
    const int64_t n = s.n, N = ly.f.n_embd;
    const int32_t* id = ids + s.t0 * kRoutes;
    Ctx c;
    c.f = &ly.f; c.blob = ly.blob.data(); c.n = n;
    c.x = x + s.t0 * N; c.w = w + s.t0 * kRoutes; c.out = out + s.t0 * N;
    if (act.size() < (size_t) (n * (N / 256))) act.resize((size_t) (n * (N / 256)));
    if (rows.size() < (size_t) (n * kRoutes * N)) rows.resize((size_t) (n * kRoutes * N));
    c.act = act.data(); c.rows = rows.data();
    // the rows by expert, token order inside one; the longest tasks first
    std::vector<int32_t> off(ly.blob.size() + 1, 0);
    for (int64_t i = 0; i < n * kRoutes; ++i) ++off[(size_t) id[i] + 1];
    for (size_t e = 0; e < ly.blob.size(); ++e) off[e + 1] += off[e];
    place.resize((size_t) (n * kRoutes));
    std::vector<int32_t> fill(off.begin(), off.end() - 1);
    for (int64_t i = 0; i < n * kRoutes; ++i) place[(size_t) fill[(size_t) id[i]]++] = (int32_t) i;
    tasks.clear();
    for (size_t e = 0; e < ly.blob.size(); ++e)
        for (int32_t at = off[e]; at < off[e + 1]; at += kTaskRows) tasks.push_back({(int32_t) e, at, std::min<int32_t>(kTaskRows, off[e + 1] - at)});
    std::stable_sort(tasks.begin(), tasks.end(), [](const Task& a, const Task& b) { return a.n > b.n; });
    c.tasks = tasks.data(); c.place = place.data();
    pool->run_range((int) ((n + 15) / 16), quant_task, &c);
    pool->run_range((int) tasks.size(), expert_task, &c);
    pool->run_range((int) ((n + 15) / 16), sum_task, &c);
}

void LmCpu::Impl::loop() {
    if (device >= 0) cudaSetDevice(device);
    for (;;) {
        Job j;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return stop || !jobs.empty(); });
            if (jobs.empty()) return;
            j = std::move(jobs.front());
            jobs.pop_front();
            busy = true;
        }
        Slot& s = slots[(size_t) j.c];
        std::string why;
        double ms = 0.0;
        if (const cudaError_t e = cudaEventSynchronize(s.in); e != cudaSuccess) why = cudaGetErrorString(e);
        const int32_t* id = ids + s.t0 * kRoutes;
        for (int64_t i = 0; why.empty() && i < s.n * kRoutes; ++i)
            if (id[i] < 0 || (size_t) id[i] >= j.layer->blob.size()) why = "a routed id is out of range";
        if (why.empty()) {
            const auto a = Clock::now();
            compute(s, *j.layer);
            ms = ms_between(a, Clock::now());
            const int64_t N = j.layer->f.n_embd;
            cudaError_t e = checking() ? cudaSuccess : cudaMemcpyAsync(s.x, out + s.t0 * N, (size_t) (s.n * N) * 4, cudaMemcpyHostToDevice, up);   // (checking: the card still reads s.x)
            if (e == cudaSuccess) e = cudaEventRecord(s.out, up);
            if (e != cudaSuccess) why = cudaGetErrorString(e);
        }
        std::lock_guard<std::mutex> lk(mu);
        if (!why.empty() && failed.empty()) failed = why;
        if (ms > 0.0) {
            const double r = (double) s.n / ms;
            rate = rate > 0.0 ? 0.7 * rate + 0.3 * r : r;
            busy_ms += ms;
            did += s.n;
        }
        s.done = true;
        busy = false;
        cv.notify_all();
    }
}

int64_t LmCpu::asked() {
    static const int64_t v = [] { const char* e = std::getenv("STRATA_PF_LM_CPU"); return e != nullptr && cpu_ok() ? std::max<int64_t>(0, std::atoll(e)) : (int64_t) 0; }();
    return v;
}

bool LmCpu::checking() {
    static const bool on = [] { const char* e = std::getenv("STRATA_PF_LM_CPU_CHECK"); return e != nullptr && e[0] == '1'; }();
    return on;
}

LmCpu::LmCpu(kernels::cpu::ExpertPool* pool, int device) : p_(new Impl) {
    p_->pool = pool;
    p_->device = device;
}

LmCpu::~LmCpu() {
    drain();
    { std::lock_guard<std::mutex> lk(p_->mu); p_->stop = true; }
    p_->cv.notify_all();
    if (p_->th.joinable()) p_->th.join();
    for (Slot& s : p_->slots) for (cudaEvent_t e : {s.ready, s.in, s.out}) if (e) cudaEventDestroy(e);
    if (p_->down) cudaStreamDestroy(p_->down);
    if (p_->up) cudaStreamDestroy(p_->up);
    p_->free_buffers();
}

bool LmCpu::reserve(int64_t tokens, int subs) {
    Impl& m = *p_;
    const int64_t N = kernels::cpu::expert_layout().native ? kernels::cpu::expert_layout().fmt[0].n_embd : 0, want = tokens;
    if (N <= 0 || N % 8 != 0 || want <= 0) return false;
    if (m.cap < want) {
        m.free_buffers();
        const auto pin = [](auto** p, size_t n) { return cudaHostAlloc((void**) p, n * 4, cudaHostAllocDefault) == cudaSuccess; };
        if (!pin(&m.x, (size_t) (want * N)) || !pin(&m.out, (size_t) (want * N)) || !pin(&m.w, (size_t) (want * kRoutes)) || !pin(&m.ids, (size_t) (want * kRoutes))) {
            (void) cudaGetLastError();
            m.free_buffers();
            return false;
        }
        m.cap = want;
    }
    if (!m.down && (cudaStreamCreateWithFlags(&m.down, cudaStreamNonBlocking) != cudaSuccess || cudaStreamCreateWithFlags(&m.up, cudaStreamNonBlocking) != cudaSuccess)) return false;
    while ((int) m.slots.size() < subs) {
        Slot s;
        if (cudaEventCreateWithFlags(&s.ready, cudaEventDisableTiming) != cudaSuccess || cudaEventCreateWithFlags(&s.out, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&s.in, cudaEventDisableTiming | cudaEventBlockingSync) != cudaSuccess) return false;
        m.slots.push_back(s);
    }
    m.timed = false;   // the time between two prompts is not a layer's
    if (!m.th.joinable()) m.th = std::thread([this] { p_->loop(); });
    return true;
}

int64_t LmCpu::begin_layer(int64_t l, int64_t tokens, int n_expert, const kernels::cpu::NativeFmt& f, core::ExpertSource* src) {
    Impl& m = *p_;
    const auto now = Clock::now();
    double rate;
    {
        std::lock_guard<std::mutex> lk(m.mu);
        rate = m.rate;
    }
    if (m.timed) {
        const double d = ms_between(m.t_layer, now);
        m.layer_ms = m.layer_ms > 0.0 ? 0.6 * m.layer_ms + 0.4 * d : d;
        if (m.starved) m.eta = std::max(0.2, m.eta - 0.05);
        else if (!m.waited) m.eta = std::min(1.0, m.eta + 0.01);
    }
    m.t_layer = now;
    m.timed = true;
    m.starved = m.waited = false;
    m.seen += tokens;
    if (src == nullptr || f.had_gu || f.had_d || f.tail_off != 0 || !kernels::cpu::rows32_ok(f.gu_type) || !kernels::cpu::rows32_ok(f.d_type) || f.n_embd % 256 != 0 || f.n_ff % 256 != 0) return 0;
    int64_t X = asked();
    if (X == 1) X = rate > 0.0 && m.layer_ms > 0.0 ? (int64_t) (m.eta * m.layer_ms * rate) : 128;
    X = std::min(X, m.cap) & ~(int64_t) 15;
    if (X + 32 > tokens) X = std::min(tokens, m.cap);   // every token: the card reads no expert of this layer
    if (X <= 0) return 0;
    auto ly = std::make_shared<Impl::Layer>();
    ly->f = f;
    ly->blob.resize((size_t) n_expert);
    for (int e = 0; e < n_expert; ++e) {   // the source is not thread-safe: every pointer is taken here
        Blob& b = ly->blob[(size_t) e];
        core::BlobPart q[3];
        if (!src->pinned(l, e) && src->blob_parts(l, e, q) == 3 && q[0].at == 0 && q[1].at == f.up_off && q[2].at == f.down_off) {   // the GGUF mapped in place
            b = {q[0].p, (size_t) (q[1].p - q[0].p), (size_t) (q[2].p - q[0].p)};
        } else if (src->pinned(l, e) || !src->transient(l, e)) {
            b = {src->blob_stable(l, e), f.up_off, f.down_off};
        }
        if (b.p == nullptr) {
            static bool said = false;
            if (!said) std::fprintf(stderr, "strata prefill: STRATA_PF_LM_CPU: layer %lld stays on the card: expert %d has no lasting place in RAM\n", (long long) l, e);
            said = true;
            return 0;
        }
    }
    m.layer = std::move(ly);
    m.layer_at = l;
    return X;
}

bool LmCpu::submit(int c, int64_t t0, int64_t n, float* x, const int32_t* ids, const float* w, const float* acc, void* cs, std::string& err) {
    Impl& m = *p_;
    Slot& s = m.slots[(size_t) c];
    const int64_t N = m.layer->f.n_embd;
    s.t0 = t0; s.n = n; s.x = x; s.done = false; s.layer = m.layer_at;
    if (checking()) {
        s.base.resize((size_t) (n * N));
        cudaMemcpyAsync(s.base.data(), acc, s.base.size() * 4, cudaMemcpyDeviceToHost, (cudaStream_t) cs);
        cudaStreamSynchronize((cudaStream_t) cs);
    }
    cudaError_t e = cudaEventRecord(s.ready, (cudaStream_t) cs);
    if (e == cudaSuccess) e = cudaStreamWaitEvent(m.down, s.ready, 0);
    if (e == cudaSuccess) e = cudaMemcpyAsync(m.x + t0 * N, x, (size_t) (n * N) * 4, cudaMemcpyDeviceToHost, m.down);
    if (e == cudaSuccess) e = cudaMemcpyAsync(m.ids + t0 * kRoutes, ids, (size_t) (n * kRoutes) * 4, cudaMemcpyDeviceToHost, m.down);
    if (e == cudaSuccess) e = cudaMemcpyAsync(m.w + t0 * kRoutes, w, (size_t) (n * kRoutes) * 4, cudaMemcpyDeviceToHost, m.down);
    if (e == cudaSuccess) e = cudaEventRecord(s.in, m.down);
    if (e != cudaSuccess) { s.n = 0; err = std::string("prefill (layer-major): the CPU's rows: ") + cudaGetErrorString(e); return false; }
    { std::lock_guard<std::mutex> lk(m.mu); m.jobs.push_back({c, m.layer}); }
    m.cv.notify_all();
    return true;
}

bool LmCpu::collect(int c, float* acc, void* cs, std::string& err) {
    Impl& m = *p_;
    if ((size_t) c >= m.slots.size() || m.slots[(size_t) c].n == 0) return true;
    Slot& s = m.slots[(size_t) c];
    {
        std::unique_lock<std::mutex> lk(m.mu);
        if (!s.done) {
            m.waited = true;
            m.cv.wait(lk, [&] { return s.done; });
            lk.unlock();
            if (cudaStreamQuery((cudaStream_t) cs) == cudaSuccess) m.starved = true;   // the card has run dry: too many tokens for the CPU
            lk.lock();
        }
        if (!m.failed.empty()) { err = "prefill (layer-major): the CPU's experts: " + m.failed; return false; }
    }
    const int64_t n = s.n * m.layer->f.n_embd;
    s.n = 0;
    if (const cudaError_t e = cudaStreamWaitEvent((cudaStream_t) cs, s.out, 0); e != cudaSuccess) { err = std::string("prefill (layer-major): the CPU's sums: ") + cudaGetErrorString(e); return false; }
    if (checking()) {   // the card did these tokens too: what its experts added, against the CPU's sums
        std::vector<float> card((size_t) n);
        const float* cpu = m.out + s.t0 * m.layer->f.n_embd;
        cudaMemcpyAsync(card.data(), acc, card.size() * 4, cudaMemcpyDeviceToHost, (cudaStream_t) cs);
        cudaStreamSynchronize((cudaStream_t) cs);
        double d = 0.0, a = 0.0;
        for (size_t i = 0; i < card.size(); ++i) { const double v = (double) card[i] - s.base[i], e = cpu[i] - v; d += e * e; a += v * v; }
        const double rel = a > 0.0 ? std::sqrt(d / a) : 0.0;
        std::fprintf(stderr, "lm cpu check: layer %lld, sub-chunk %d, %lld tokens: relative distance to the card's %.2e\n", (long long) s.layer, c, (long long) (n / m.layer->f.n_embd), rel);
        return true;
    }
    simt::add_to(s.x, acc, n, cs);
    return true;
}

void LmCpu::drain() {
    Impl& m = *p_;
    {
        std::unique_lock<std::mutex> lk(m.mu);
        m.cv.wait(lk, [&] { return m.jobs.empty() && !m.busy; });
        m.failed.clear();
    }
    if (m.down) cudaStreamSynchronize(m.down);
    if (m.up) cudaStreamSynchronize(m.up);
    for (Slot& s : m.slots) s.n = 0;
}

std::string LmCpu::report() {
    Impl& m = *p_;
    std::lock_guard<std::mutex> lk(m.mu);
    char b[320];
    std::snprintf(b, sizeof b, "STRATA_PF_LM_CPU: the CPU computed the experts of %lld of %lld token-layers (%.0f%%) in %.0f ms (%.2f tokens a ms and layer)", (long long) m.did,
                  (long long) m.seen, m.seen ? 100.0 * (double) m.did / (double) m.seen : 0.0, m.busy_ms, m.busy_ms > 0 ? (double) m.did / m.busy_ms : 0.0);
    m.did = m.seen = 0;
    m.busy_ms = 0.0;
    return b;
}

}  // namespace strata::prefill
