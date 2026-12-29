#pragma once
// STRATA_CACHE_AHEAD=1 (off by default): the verify window's next-layer weights, read ahead into the card's memory-side cache.
//
// About half of a decode window is launches, waits and arithmetic during which the memory bus is idle, and the dense weights that
// follow are bound by it.  One small kernel on a stream of its own runs beside the window's graph, follows the layers through the
// doorbell word they already ring, and reads each next layer's weights while the bus has room (RX 6600 / 6600 XT: 32 MB of Infinity
// Cache).  It writes nothing the engine reads: the window's values are the same bits.
#include <cstdint>
#include <vector>

namespace strata::kernels {

struct CacheAheadRange {
    const void* ptr = nullptr;
    uint64_t bytes = 0;
};
/// One layer: `first` is read as soon as the layer before it has rung, `second` when `split` of a layer's time has passed since.
struct CacheAheadStep {
    std::vector<CacheAheadRange> first, second;
};
struct CacheAheadPlan {
    void* table = nullptr;         ///< device: the ranges, then where each half-step starts
    uint32_t* counts = nullptr;    ///< host: [1] layers read ahead so far, [2] layers the window had already passed, [3] windows given up
    uint32_t* sink = nullptr;      ///< the same words as the device sees them
    int steps = 0, ranges = 0;
    int blocks = 8;                ///< of 256 threads
    float split = 0.5f;
    float layer_us = 500.0f;       ///< the first layer's time; the later ones are measured
    float give_up_ms = 10.0f;      ///< without a ring for this long the kernel ends
};
/// Uploads the plan to the current device.  false: allocation failure (nothing kept).
bool cache_ahead_build(const std::vector<CacheAheadStep>& steps, CacheAheadPlan& plan);
void cache_ahead_free(CacheAheadPlan& plan);
/// `seq`: the doorbell word as the device sees it, zeroed before the window; step j starts at *seq >= j * rings.  Launch it BEFORE
/// the window's graph: a launch beside a window that waits on the host can block in the driver.  On a runtime that puts both streams
/// on one hardware queue nothing rings while it runs: it gives up, and the caller stops using it (counts[3]).
bool cache_ahead_launch(const CacheAheadPlan& plan, const uint32_t* seq, int rings, void* stream);

// ---- cache_ahead_bench
bool cache_ahead_bench_read(const void* p, uint64_t bytes, uint32_t* sink, void* stream);
bool cache_ahead_bench_ring(uint32_t* seq, uint32_t value, float spin_us, void* stream);
bool cache_ahead_bench_meet(uint32_t* mine, const uint32_t* other, float limit_us, uint32_t* met, void* stream);

}  // namespace strata::kernels
