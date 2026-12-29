// The bodies of verify_kernels.cu's resident_hits_plan_kernel and doorbell_hits_plan_kernel, shared with moe_front_rdna2.cu.
#pragma once

#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace strata::kernels {
namespace {

// the body of resident_hits_plan_kernel, shared with doorbell_hits_plan_kernel (NT threads, every one in every barrier)
template <int NT>
__device__ __forceinline__ void resident_hits_plan_body(int32_t eid, int32_t slot, int n, int k,
                                                        const uint8_t* cache_base, const unsigned long long* slot_off,
                                                        long long blob, int32_t* __restrict__ pl, long long capx) {
    constexpr int NW = NT / 32;
    __shared__ int32_t s_ids[NT];
    __shared__ int32_t s_excl[NT];
    __shared__ int32_t s_wsum[NW];
    const int tid = threadIdx.x;

    s_ids[tid] = slot >= 0 ? eid : -1;
    __syncthreads();

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    const bool hit = (tid < n && slot >= 0);
    if (hit) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }
    const bool is_first = (hit && first_j == tid);
    const int my_cnt = is_first ? count_same : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    s_excl[tid] = pref - my_pack;
    if (lane == 31) s_wsum[warp] = pref;
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (is_first) {
        int tot = s_excl[tid];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < warp) tot += s_wsum[w];
        }
        const int grp_idx = tot & 0xffff;
        const int ent_start = tot >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (hit) {
        const int fj_warp = first_j >> 5;
        int fj_tot = s_excl[first_j];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < fj_warp) fj_tot += s_wsum[w];
        }
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    if (tid == 0) {
        int tot = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) tot += s_wsum[w];
        const int groups = tot & 0xffff;
        const int entries = tot >> 16;
        start[groups] = entries;
        start2[0] = entries;
        counts[0] = groups;
        counts[1] = entries;
        counts[2] = 0;
    }
}

// STRATA_FUSE_LAUNCHES: doorbell_publish_res, then resident_hits_plan, in one launch.  mark: a published id carries kPublishedHit
// where this plan computes it on the card; the table may change under this kernel then (--pipeline-windows), so an expert's
// first row reads it for all of them, once
template <int NT>
__device__ __forceinline__ void doorbell_hits_plan_body(const float* __restrict__ x, const int32_t* __restrict__ ids,
                                                    int nx, int n, int k, float* x_out, int32_t* ids_out, uint32_t* seq,
                                                    const int32_t* __restrict__ res, int n_expert,
                                                    const uint8_t* cache_base,
                                                    const unsigned long long* slot_off, long long blob,
                                                    int32_t* __restrict__ pl, long long capx, bool mark) {
    const int tid = threadIdx.x;
    const int32_t id = tid < n ? ids[tid] : -1;
    int32_t slot = id >= 0 && id < n_expert ? res[id] : -1;
    if (mark) {
        __shared__ int32_t s_id[NT], s_slot[NT];
        s_id[tid] = id;
        s_slot[tid] = slot;
        __syncthreads();
        int j = 0;
        while (j < tid && s_id[j] != id) ++j;
        slot = s_slot[j];
    }
    int any_miss = 0;
    if (tid < n) {
        ids_out[tid] = mark && slot >= 0 ? id | kPublishedHit : id;
        if (slot < 0) any_miss = 1;
    }
    if (__syncthreads_or(any_miss)) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* o4 = reinterpret_cast<float4*>(x_out);
        for (int i = tid; i < nx / 4; i += NT) o4[i] = x4[i];
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        *(volatile uint32_t*) seq = *(volatile uint32_t*) seq + 1u;
        __threadfence_system();
    }
    resident_hits_plan_body<NT>(id, slot, n, k, cache_base, slot_off, blob, pl, capx);
}

}  // namespace
}  // namespace strata::kernels
