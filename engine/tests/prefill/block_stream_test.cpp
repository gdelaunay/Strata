// tests/prefill/block_stream_test.cpp - STRATA_PREFILL_BLOCK_STREAM on a simulated card (block_stream.hpp).
//
// Two FIFO streams (copy, compute) run on their own threads with CUDA's event rule: a wait takes the event's latest
// record at the time of the call.  The walk is prefill.cpp's streamed one: groups of 16 routed experts, resident and
// unrouted entries in between, one release event per group.  Every "kernel" checks the bytes of the experts it reads.
#include "strata/prefill/block_stream.hpp"

#include <cstdio>
#include <cstdlib>
#include <deque>
#include <random>

namespace bs = strata::prefill::block_stream;

namespace {
int g_fail = 0;
void expect(bool ok, const char* what) { if (!ok) { ++g_fail; std::fprintf(stderr, "FAIL: %s\n", what); } }

struct Event {
    std::atomic<uint64_t> recorded{0}, done{0};
};
struct Stream {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::function<void()>> q;
    bool quit = false;
    uint64_t submissions = 0;
    std::thread t{[this] {
        for (;;) {
            std::function<void()> f;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || !q.empty(); });
                if (q.empty()) return;
                f = std::move(q.front());
                q.pop_front();
            }
            f();
        }
    }};
    ~Stream() { { std::lock_guard<std::mutex> lk(mu); quit = true; } cv.notify_all(); t.join(); }
    void push(std::function<void()> f) {
        { std::lock_guard<std::mutex> lk(mu); q.push_back(std::move(f)); ++submissions; }
        cv.notify_all();
    }
    void record(Event& e) { const uint64_t r = ++e.recorded; push([&e, r] { e.done.store(r); }); }
    void wait(Event& e) { const uint64_t r = e.recorded.load(); push([&e, r] { while (e.done.load() < r) std::this_thread::yield(); }); }
};
void sync(Event& e) { const uint64_t r = e.recorded.load(); while (e.done.load() < r) std::this_thread::yield(); }

struct Result { uint64_t copies = 0, launches = 0, bad = 0; };

Result run(uint32_t seed, int per, int ring_slots, int hosts, bool defer, int chunks) {
    std::mt19937 rng(seed);
    const size_t slot = 4096;
    const int layers = 6, experts = 64;
    std::vector<uint8_t> dev((size_t) ring_slots * slot);
    std::vector<std::vector<uint8_t>> hb((size_t) hosts, std::vector<uint8_t>((size_t) per * slot));
    std::vector<uint8_t*> hp;
    for (auto& h : hb) hp.push_back(h.data());
    std::vector<Event> copied((size_t) ring_slots), used((size_t) ring_slots), host_ev((size_t) hosts);
    std::vector<int> used_of((size_t) ring_slots, 0);
    std::vector<char> live((size_t) ring_slots, 0);
    Result res;
    std::atomic<uint64_t> bad{0};
    Stream copy, comp;
    bs::HostBlocks host(hp, 3, [&](size_t h) { sync(host_ev[h]); });

    for (int c = 0; c < chunks; ++c) {
        struct Entry { int l, e; uint8_t tag; size_t bytes; };
        std::vector<Entry> seq;
        std::vector<size_t> start((size_t) layers + 1, 0), bytes;
        std::vector<char> streamed((size_t) layers * experts, 0);
        for (int l = 0; l < layers; ++l) {
            start[(size_t) l] = seq.size();
            const size_t b = 1000 + rng() % 3000;
            for (int e = 0; e < experts; ++e)
                if (rng() % 100 < 60) {
                    streamed[(size_t) (l * experts + e)] = 1;
                    seq.push_back({l, e, (uint8_t) rng(), b});
                    bytes.push_back(b);
                }
        }
        start[(size_t) layers] = seq.size();
        bs::Plan plan;
        if (!bs::make_plan(plan, (size_t) ring_slots, slot, per, bytes)) { expect(false, "make_plan"); break; }
        const size_t RN = plan.ring();
        host.start(plan, [&](size_t k, uint8_t* dst) { for (size_t i = 0; i < seq[k].bytes; ++i) dst[i] = (uint8_t) (seq[k].tag + i); });
        std::atomic<size_t> a_issued{0}, a_consumed{0};
        std::atomic<bool> stop{false};
        std::thread issuer([&] {
            for (size_t b = 0; b < plan.count(); ++b) {
                while (!plan.issuable(b, a_consumed.load(std::memory_order_acquire))) std::this_thread::yield();
                const uint8_t* src = host.wait(b, stop);
                const size_t d = b % plan.blocks;
                int prev = -1;
                for (size_t s = d * (size_t) per; s < (d + 1) * (size_t) per; ++s) {
                    if (live[s] && used_of[s] != prev) { copy.wait(used[(size_t) used_of[s]]); prev = used_of[s]; }
                    live[s] = 1;
                }
                uint8_t* dst = dev.data() + d * (size_t) per * slot;
                const size_t n = plan.bytes[b];
                copy.push([src, dst, n] { std::copy(src, src + n, dst); });
                copy.record(copied[d]);
                copy.record(host_ev[b % host.hosts()]);
                ++res.copies;
                host.issued(b);
                a_issued.store(plan.end_of(b), std::memory_order_release);
            }
        });
        size_t given = 0, waited = 0;
        for (int l = 0; l < layers; ++l) {
            std::vector<char> routed((size_t) experts);
            for (auto& r : routed) r = rng() % 100 < 80;
            std::vector<int> order;
            for (int e = 0; e < experts; ++e) if (routed[(size_t) e]) order.push_back(e);
            size_t k = start[(size_t) l];
            const size_t kend = start[(size_t) l + 1];
            std::vector<size_t> open;   // the group's ring entries
            int gn = 0;
            auto flush = [&] {
                if (gn == 0) return;
                if (!open.empty()) {
                    const size_t b = plan.block_of(open.back());
                    if (b + 1 > waited) { comp.wait(copied[b % plan.blocks]); waited = b + 1; }
                }
                std::vector<std::pair<const uint8_t*, Entry>> rd;
                for (size_t q : open)
                    rd.push_back({dev.data() + (plan.block_of(q) % plan.blocks) * (size_t) per * slot + plan.off[q], seq[q]});
                comp.push([rd, &bad] {
                    for (const auto& [p, en] : rd)
                        for (size_t i = 0; i < en.bytes; ++i) if (p[i] != (uint8_t) (en.tag + i)) { ++bad; break; }
                });
                ++res.launches;
                if (!open.empty()) {
                    const int rel = (int) (open.back() % RN);
                    comp.record(used[(size_t) rel]);
                    for (size_t q : open) used_of[q % RN] = rel;
                }
                open.clear();
                gn = 0;
            };
            auto give = [&](size_t upto) { given = upto; a_consumed.store(upto, std::memory_order_release); };
            auto release_to = [&](int e_stop) {
                while (k < kend && seq[k].e < e_stop) {
                    const bool d = defer && !open.empty() && plan.can_defer(k, given, 16);
                    if (!open.empty() && !d) flush();
                    ++k;
                    if (!d) give(k);
                }
            };
            for (size_t j = 0; j < order.size(); ++j) {
                release_to(order[j]);
                if (k < kend && seq[k].e == order[j]) {
                    while (a_issued.load(std::memory_order_acquire) <= k) std::this_thread::yield();
                    open.push_back(k);
                    ++k;
                }
                ++gn;
                if (j % 16 == 15 || j + 1 == order.size()) flush();
                if (open.empty()) give(k);
            }
            release_to(experts);
        }
        issuer.join();
        host.finish();
        expect(given == seq.size(), "every entry handed back");
    }
    Event e1, e2;
    copy.record(e1); comp.record(e2);
    sync(e1); sync(e2);
    res.bad = bad.load();
    return res;
}
}  // namespace

int main() {
    {
        bs::Plan p;
        expect(!bs::make_plan(p, 40, 4096, 16, std::vector<size_t>(10, 100)), "two blocks are too few");
        expect(!bs::make_plan(p, 64, 4096, 16, std::vector<size_t>(16, 5000)), "a block larger than its slots");
        expect(bs::make_plan(p, 64, 4112, 16, std::vector<size_t>(16, 4112)) && p.off[1] == 4112, "a full block, slots of 16-byte units");
        expect(!bs::make_plan(p, 64, 4100, 16, std::vector<size_t>(16, 100)), "slots the kernels could not read");
        expect(!bs::make_plan(p, 64, 4096, 0, std::vector<size_t>(10, 100)), "off");
        expect(bs::make_plan(p, 98, 4096, 16, std::vector<size_t>(35, 300)), "a plan");
        expect(p.blocks == 6 && p.count() == 3 && p.end_of(2) == 35, "the plan's shape");
        expect(p.off[1] == 512 && p.off[16] == 0 && p.bytes[2] == 2 * 512 + 300, "the packing");
        expect(p.issuable(5, 0) && !p.issuable(6, 15) && p.issuable(6, 16), "issuable");
        expect(bs::entries_from(1) == 0 && bs::entries_from(16) == 16 && bs::entries_from(99) == bs::kMaxEntries, "entries_from");
    }
    uint64_t copies = 0, launches[2] = {0, 0};
    for (uint32_t seed = 1; seed <= 60; ++seed)
        for (int cfg = 0; cfg < 4; ++cfg) {
            const int per = cfg == 0 ? 16 : cfg == 1 ? 8 : cfg == 2 ? 4 : 16;
            const int ring = cfg == 0 ? 98 : cfg == 1 ? 50 : cfg == 2 ? 40 : 48;   // 48: the shortest ring at 16 a block
            const bool defer = seed % 2 == 0;
            const Result r = run(seed, per, ring, 2 + (int) (seed % 3), defer, 3);
            expect(r.bad == 0, "the kernels read the right bytes");
            copies += r.copies;
            launches[defer] += r.launches;
        }
    std::printf("block_stream: %llu block copies, %llu launches cut at skipped entries, %llu with the group kept open, %d failures\n",
                (unsigned long long) copies, (unsigned long long) launches[0], (unsigned long long) launches[1], g_fail);
    return g_fail ? 1 : 0;
}
