// include/strata/core/hit_balance.hpp - STRATA_HIT_BALANCE=shared,fixed,hit,sync,miss (nanoseconds; not set: off).
//
// A layer's card (shared expert, then the experts it holds) and its CPU pool (the others) run side by side and the slower one is waited for.  Where the
// card would finish last, the layer's last cached experts in routing order go to the CPU instead.  The card's plan and the host's take the same decision
// from the same counts, so nothing is exchanged and a run repeats; which experts the CPU computes changes, as with --pcie-frac.
//   shared: the card's shared expert; fixed, hit: its launches over cached experts and one such expert; sync, miss: the pool's wake-up and one expert.
// Needs STRATA_VERIFY_DEVICE_HITS=1 and --pcie-frac 0, and the experts in RAM (a cached one is read there).
#pragma once

#include <cstdio>
#include <cstdlib>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_HB_HD __host__ __device__
#else
#define STRATA_HB_HD
#endif

namespace strata::core {

struct HitBalance { int shared = 0, fixed = 0, hit = 0, sync = 0, miss = 0; };

/// How many of `hits` distinct cached experts the CPU takes beside `misses` others: the fewest that give the shortest layer.
STRATA_HB_HD inline int hits_to_cpu(const HitBalance& b, int hits, int misses) {
    int best = 0;
    if (b.miss > 0)
        for (int k = 0, t = 0; k <= hits; ++k) {
            const int card = b.shared + (hits > k ? b.fixed + b.hit * (hits - k) : 0), cpu = misses + k > 0 ? b.sync + b.miss * (misses + k) : 0, m = card > cpu ? card : cpu;
            if (k == 0 || m < t) { t = m; best = k; }
        }
    return best;
}

inline const HitBalance& hit_balance() {
    static const HitBalance b = [] {
        HitBalance v; const char* e = std::getenv("STRATA_HIT_BALANCE");
        if (e == nullptr || e[0] == '\0' || (e[0] == '0' && e[1] == '\0')) return v;
        if (std::sscanf(e, "%d,%d,%d,%d,%d", &v.shared, &v.fixed, &v.hit, &v.sync, &v.miss) != 5 || v.shared < 0 || v.fixed < 0 || v.hit <= 0 || v.sync < 0 || v.miss <= 0 ||
            v.shared > 1000000 || v.fixed > 1000000 || v.hit > 1000000 || v.sync > 1000000 || v.miss > 1000000) {
            std::fprintf(stderr, "strata: STRATA_HIT_BALANCE=%s ignored: five times in ns, shared,fixed,hit,sync,miss\n", e);
            return HitBalance{};
        }
        std::fprintf(stderr, "strata: STRATA_HIT_BALANCE=%s: cached experts go to the CPU where the card would finish last\n", e);
        return v;
    }();
    return b;
}

}  // namespace strata::core
