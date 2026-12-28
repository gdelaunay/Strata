// Device-memory reads for the kernels written for RDNA2 (rdna2_mmvq.cu, rdna2_gr.cuh): a scalar base every lane shares, a
// 32-bit lane offset and an immediate, the form of a global load that takes no VALU address arithmetic.  Plain loads on CUDA.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace strata::kernels::rdna2 {

#if defined(__HIPCC__)
#define STRATA_GLOBAL __attribute__((address_space(1)))   // device memory: global loads (scalar base + lane offset), not flat ones
#else
#define STRATA_GLOBAL
#endif
using Bytes = const STRATA_GLOBAL uint8_t*;

// `off` differs between the lanes, `imm` is a constant (the load's immediate)
template <class T>
__device__ __forceinline__ T ld(Bytes base, uint32_t off, uint32_t imm = 0) {
    return *(const STRATA_GLOBAL T*) (base + (size_t) off + (size_t) imm);
}
__device__ __forceinline__ uint32_t ld32(Bytes base, uint32_t off, uint32_t imm = 0) { return ld<uint32_t>(base, off, imm); }
__device__ __forceinline__ uint32_t ld32a2(Bytes base, uint32_t off, uint32_t imm = 0) {   // 2-byte aligned
#if defined(__HIPCC__)
    typedef uint32_t __attribute__((aligned(2))) u32a2;
    return *(const STRATA_GLOBAL u32a2*) (base + (size_t) off + (size_t) imm);
#else
    return uint32_t(ld<uint16_t>(base, off, imm)) | (uint32_t(ld<uint16_t>(base, off, imm + 2)) << 16);
#endif
}
__device__ __forceinline__ float ldhalf(Bytes base, uint32_t off, uint32_t imm = 0) {
    return __half2float(__ushort_as_half(ld<unsigned short>(base, off, imm)));
}
__device__ __forceinline__ float4 ldf4(Bytes base, uint32_t off, uint32_t imm = 0) {
    const float x = ld<float>(base, off, imm), y = ld<float>(base, off, imm + 4), z = ld<float>(base, off, imm + 8),
                w = ld<float>(base, off, imm + 12);
    return make_float4(x, y, z, w);
}
// loads issued before this stay before those issued after it (a wave's loads complete in issue order: the small ones first)
__device__ __forceinline__ void issue_order() {
#if defined(__HIPCC__)
    asm volatile("" : : : "memory");
#endif
}
// a base every lane shares, kept in scalar registers: the loads are then base + 32-bit lane offset + immediate (without
// it the compiler folds the columns into one base and adds the difference in 64-bit VALU pairs)
__device__ __forceinline__ Bytes uniform(Bytes p) {
#if defined(__HIPCC__)
    uint64_t q;
    asm("" : "=s"(q) : "0"((uint64_t) p));
    return (Bytes) q;
#else
    return p;
#endif
}
template <class T>
__device__ __forceinline__ Bytes uniform(const T* p) { return uniform((Bytes) (uintptr_t) p); }

}  // namespace strata::kernels::rdna2
