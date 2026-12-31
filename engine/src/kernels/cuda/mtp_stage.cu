// src/kernels/cuda/mtp_stage.cu - see mtp_stage.hpp
#include "strata/kernels/mtp_stage.hpp"

#include <cuda_runtime.h>

namespace strata::kernels {
namespace {

// state: steps, asked, copied, hand, n_copy, then slot_of[n_expert] (slot + 1, 0: none), owner[slots] (expert + 1), ref[slots], copy_from[k], copy_to[k]
enum { kSteps, kAsked, kCopied, kHand, kNCopy, kHead };

__global__ void plan_kernel(MtpStage s, unsigned long long* __restrict__ ptr, const int32_t* __restrict__ counts) {   // one thread: at most 8 groups
    int32_t* st = s.state;
    int32_t *slot_of = st + kHead, *owner = slot_of + s.n_expert, *ref = owner + s.slots, *from = ref + s.slots, *to = from + s.k;
    const int n = min(counts[0], s.k);
    int id[32];
    for (int g = 0; g < n; ++g) {   // the experts already there first: this step must not evict them
        id[g] = (int) ((ptr[g] - (unsigned long long) s.host) / (unsigned long long) s.bytes);
        if (slot_of[id[g]] != 0) ref[slot_of[id[g]] - 1] = 2;
    }
    int hand = st[kHand], nc = 0;
    for (int g = 0; g < n; ++g) {
        int slot = slot_of[id[g]] - 1;
        if (slot < 0) {
            for (;; hand = hand + 1 == s.slots ? 0 : hand + 1) {   // ref 2: used by this step; 1: used lately, one more turn
                if (ref[hand] == 2) continue;
                if (ref[hand] == 0) break;
                ref[hand] = 0;
            }
            slot = hand;
            if (owner[slot] != 0) slot_of[owner[slot] - 1] = 0;
            owner[slot] = id[g] + 1;
            slot_of[id[g]] = slot + 1;
            ref[slot] = 2;
            from[nc] = id[g];
            to[nc++] = slot;
        }
        ptr[g] = (unsigned long long) (s.stage + (int64_t) slot * s.bytes);
    }
    for (int g = 0; g < n; ++g) ref[slot_of[id[g]] - 1] = 1;
    st[kHand] = hand;
    st[kNCopy] = nc;
    ++st[kSteps];
    st[kAsked] += n;
    st[kCopied] += nc;
}

constexpr int kThreads = 256, kPer = 4;   // 16 bytes a load, 4 loads a thread: 16 KiB a block
__global__ void copy_kernel(MtpStage s) {
    const int32_t *st = s.state, *from = st + kHead + s.n_expert + 2 * s.slots, *to = from + s.k;
    const int c = blockIdx.y;
    if (c >= st[kNCopy]) return;
    const uint4* src = (const uint4*) (s.host + (int64_t) from[c] * s.bytes);
    uint4* dst = (uint4*) (s.stage + (int64_t) to[c] * s.bytes);
    const int64_t n = s.bytes / 16, at = (int64_t) blockIdx.x * kThreads * kPer + threadIdx.x;
    uint4 v[kPer];
#pragma unroll
    for (int i = 0; i < kPer; ++i) if (at + i * kThreads < n) v[i] = src[at + i * kThreads];
#pragma unroll
    for (int i = 0; i < kPer; ++i) if (at + i * kThreads < n) dst[at + i * kThreads] = v[i];
}

}  // namespace

size_t mtp_stage_state_bytes(int n_expert, int slots, int k) { return (size_t) (kHead + n_expert + 2 * slots + 2 * k) * 4; }

void mtp_stage_fetch(const MtpStage& s, unsigned long long* grp_ptr, const int32_t* counts, void* stream) {
    const cudaStream_t cs = (cudaStream_t) stream;
    plan_kernel<<<1, 1, 0, cs>>>(s, grp_ptr, counts);
    copy_kernel<<<dim3((unsigned) ((s.bytes / 16 + kThreads * kPer - 1) / (kThreads * kPer)), (unsigned) s.k), kThreads, 0, cs>>>(s);
}

MtpStageStats mtp_stage_stats(const MtpStage& s) {
    int32_t v[3] = {};
    if (s.state) (void) cudaMemcpy(v, s.state, sizeof v, cudaMemcpyDeviceToHost);
    return {v[kSteps], v[kAsked], v[kCopied]};
}

}  // namespace strata::kernels
