#pragma once
// Static CUDA per-thread stack limit sizing helper (A2-K4).
// Computes align_up(max(32, max_verified), 32) clamped fail-closed to a bounded cap,
// and raises cudaLimitStackSize only when needed (never lowers an active higher limit).

#include "es_kernels/common.h"
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace es_internal {

constexpr size_t kEsStackLimitAlignBytes = 32u;
constexpr size_t kEsMaxStackLimitBytes = 64u * 1024u;

inline bool es_compute_stack_limit_bytes(size_t max_verified_bytes, size_t* out_bytes) {
    if (out_bytes == nullptr) return false;
    *out_bytes = 0u;
    const size_t base = (max_verified_bytes < kEsStackLimitAlignBytes)
        ? kEsStackLimitAlignBytes
        : max_verified_bytes;
    if (base > SIZE_MAX - (kEsStackLimitAlignBytes - 1u)) {
        return false;
    }
    const size_t aligned = (base + (kEsStackLimitAlignBytes - 1u)) & ~(kEsStackLimitAlignBytes - 1u);
    if (aligned > kEsMaxStackLimitBytes) {
        return false;
    }
    *out_bytes = aligned;
    return true;
}

inline es_status_t es_ensure_cuda_stack_limit(size_t max_verified_bytes, size_t* out_applied_bytes) {
    if (out_applied_bytes != nullptr) *out_applied_bytes = 0u;
    size_t target = 0u;
    if (!es_compute_stack_limit_bytes(max_verified_bytes, &target)) {
        return ES_ERR_INVALID_ARG;
    }
    size_t cur_limit = 0u;
    if (cudaDeviceGetLimit(&cur_limit, cudaLimitStackSize) != cudaSuccess) {
        (void)cudaGetLastError();
        return ES_ERR_CUDA;
    }
    if (target > cur_limit) {
        if (cudaDeviceSetLimit(cudaLimitStackSize, target) != cudaSuccess) {
            (void)cudaGetLastError();
            return ES_ERR_CUDA;
        }
        cur_limit = target;
    }
    if (out_applied_bytes != nullptr) *out_applied_bytes = cur_limit;
    return ES_OK;
}

}  // namespace es_internal
