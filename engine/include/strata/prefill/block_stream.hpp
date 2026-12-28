// strata/prefill/block_stream.hpp - STRATA_PREFILL_BLOCK_STREAM=N: the streamed prompt walk copies N experts per DMA.
//
// The default walk copies each streamed expert on its own: a memcpy, a `copied` record, the host buffer's record (an
// expert that is not in pinned RAM) and a wait on its slot's release.  Under WDDM every record and cross-stream wait is
// a submission of its own (prefill.cpp measured ~80 and ~45 us on a 6900 XT), against ~170 us of link time for a 1.1 MB
// expert on PCIe 3.0 x8.
//
// Here N consecutive ring entries are one block: the host threads pack them back to back into one pinned buffer, and
// one memcpy, one record and the block's distinct release events move them to the same layout in the device ring.  The
// kernels read the same bytes, at other addresses.
//
// No CUDA in this header: the plan and the host side are checked by tests/prefill/block_stream_test.cpp.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace strata::prefill::block_stream {

constexpr int kMaxEntries = 32;
constexpr size_t kMinBlocks = 3;   // the open expert group may hold entries of two blocks while a third one is filled
/// Where an entry starts in its block: 256 bytes as the cache slots, or the 16 the expert kernels ask for when the ring's
/// slots are not multiples of 256 themselves (a full block of the largest blobs has to fit).
inline size_t align_for(size_t slot_bytes) { return slot_bytes % 256 == 0 ? 256 : 16; }

/// Entries per block from the switch's value; 0: off.
inline int entries_from(int v) { return v <= 1 ? 0 : std::min(v, kMaxEntries); }

struct Plan {
    size_t n = 0;        // ring entries of the chunk
    size_t per = 0;      // entries per block
    size_t blocks = 0;   // device blocks in the ring
    std::vector<size_t> off;     // entry -> byte offset in its block
    std::vector<size_t> bytes;   // block -> bytes to copy

    size_t ring() const { return per * blocks; }
    size_t count() const { return per ? (n + per - 1) / per : 0; }
    size_t block_of(size_t k) const { return k / per; }
    size_t begin_of(size_t b) const { return b * per; }
    size_t end_of(size_t b) const { return std::min(n, (b + 1) * per); }

    /// Block b may overwrite its device block once every entry of the block before it there was handed back.
    bool issuable(size_t b, size_t consumed) const { return b < blocks || consumed >= (b - blocks + 1) * per; }

    /// The walk may pass skipped entry k and keep the expert group open: every entry the group can still ask for before
    /// the next check (group_max of them) stays issuable with `given` entries handed back.
    bool can_defer(size_t k, size_t given, size_t group_max) const {
        return ring() > per && (k + 1 - given) + group_max + 2 < ring() - per;
    }
};

/// `slot_bytes`: the distance between two ring slots.  False: a block does not fit in its slots, or the ring is too short.
inline bool make_plan(Plan& p, size_t ring_slots, size_t slot_bytes, int per, const std::vector<size_t>& entry_bytes) {
    p = Plan{};
    if (per <= 1 || slot_bytes == 0 || slot_bytes % 16 != 0) return false;
    p.per = (size_t) per;
    p.blocks = ring_slots / p.per;
    p.n = entry_bytes.size();
    if (p.blocks < kMinBlocks || p.n == 0) return false;
    p.off.resize(p.n);
    p.bytes.assign(p.count(), 0);
    const size_t a = align_for(slot_bytes);
    for (size_t k = 0; k < p.n; ++k) {
        const size_t b = p.block_of(k);
        const size_t at = (p.bytes[b] + a - 1) / a * a;
        if (entry_bytes[k] == 0 || at + entry_bytes[k] > p.per * slot_bytes) return false;
        p.off[k] = at;
        p.bytes[b] = at + entry_bytes[k];
    }
    return true;
}

/// The host side: threads pack the entries into `hosts` buffers of one block each, in entry order.
class HostBlocks {
public:
    /// Writes entry k's bytes at dst (called from the threads).
    using Fill = std::function<void(size_t k, uint8_t* dst)>;
    /// Returns once the last copy out of host buffer h is done (an event never recorded returns at once).
    using Sync = std::function<void(size_t h)>;

    HostBlocks(std::vector<uint8_t*> buffers, int threads, Sync sync, std::function<void()> thread_init = {})
        : buf_(std::move(buffers)), sync_(std::move(sync)) {
        for (int t = 0; t < threads; ++t)
            threads_.emplace_back([this, thread_init] {
                if (thread_init) thread_init();
                work();
            });
    }
    ~HostBlocks() {
        finish();
        { std::lock_guard<std::mutex> lk(mu_); quit_ = true; }
        cv_.notify_all();
        for (auto& t : threads_) t.join();
    }
    HostBlocks(const HostBlocks&) = delete;
    HostBlocks& operator=(const HostBlocks&) = delete;

    /// A chunk's entries.  `plan` must outlive finish().
    void start(const Plan& plan, Fill fill) {
        finish();
        std::lock_guard<std::mutex> lk(mu_);
        plan_ = &plan;
        fill_ = std::move(fill);
        ready_.reset(new std::atomic<size_t>[plan.count()]);
        for (size_t b = 0; b < plan.count(); ++b) ready_[b].store(0, std::memory_order_relaxed);
        next_.store(0, std::memory_order_relaxed);
        opened_.store(0, std::memory_order_relaxed);
        issued_.store(0, std::memory_order_relaxed);
        stop_.store(false, std::memory_order_relaxed);
        ++gen_;
        cv_.notify_all();
    }
    /// Block b's packed bytes, or nullptr when `give_up` turned true first.
    const uint8_t* wait(size_t b, const std::atomic<bool>& give_up) const {
        const size_t want = plan_->end_of(b) - plan_->begin_of(b);
        while (ready_[b].load(std::memory_order_acquire) < want) {
            if (give_up.load(std::memory_order_acquire)) return nullptr;
            std::this_thread::yield();
        }
        return buf_[b % buf_.size()];
    }
    /// The copy of block b, and the event Sync waits for, are queued.
    void issued(size_t b) { issued_.store(b + 1, std::memory_order_release); }
    /// No thread touches the plan or the entries after this.
    void finish() {
        stop_.store(true, std::memory_order_release);
        std::unique_lock<std::mutex> lk(mu_);
        idle_.wait(lk, [&] { return active_ == 0; });
    }
    size_t hosts() const { return buf_.size(); }

private:
    bool stopped() const { return stop_.load(std::memory_order_acquire); }

    void work() {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || gen_ != seen; });
                if (quit_) return;
                seen = gen_;
                ++active_;
            }
            fill_all();
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--active_ == 0) idle_.notify_all();
            }
        }
    }
    void fill_all() {
        while (!stopped()) {
            const size_t k = next_.fetch_add(1, std::memory_order_acq_rel);
            if (k >= plan_->n) return;
            const size_t b = plan_->block_of(k), h = b % buf_.size();
            if (k == plan_->begin_of(b)) {   // the block's first entry opens the buffer, in block order
                while (opened_.load(std::memory_order_acquire) < b) {
                    if (stopped()) return;
                    std::this_thread::yield();
                }
                if (b >= buf_.size())
                    while (issued_.load(std::memory_order_acquire) <= b - buf_.size()) {
                        if (stopped()) return;
                        std::this_thread::yield();
                    }
                sync_(h);   // also a chunk's first buffers: the chunk before may still be copying out of them
                opened_.store(b + 1, std::memory_order_release);
            } else {
                while (opened_.load(std::memory_order_acquire) <= b) {
                    if (stopped()) return;
                    std::this_thread::yield();
                }
            }
            fill_(k, buf_[h] + plan_->off[k]);
            ready_[b].fetch_add(1, std::memory_order_acq_rel);
        }
    }

    std::vector<uint8_t*> buf_;
    Sync sync_;
    Fill fill_;
    const Plan* plan_ = nullptr;
    std::unique_ptr<std::atomic<size_t>[]> ready_;
    std::atomic<size_t> next_{0}, opened_{0}, issued_{0};
    std::atomic<bool> stop_{true};
    std::mutex mu_;
    std::condition_variable cv_, idle_;
    uint64_t gen_ = 0;
    int active_ = 0;
    bool quit_ = false;
    std::vector<std::thread> threads_;
};

}  // namespace strata::prefill::block_stream
