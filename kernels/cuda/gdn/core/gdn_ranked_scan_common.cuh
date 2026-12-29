#pragma once

#include "es_kernels/gdn.h"

#include <cuda_runtime.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <vector>

namespace gdn_scan_internal {

struct KeyIdx {
    int64_t key;
    int32_t idx;
};

__device__ __forceinline__ bool key_idx_gt(const KeyIdx& a, const KeyIdx& b) {
    return (a.key > b.key) || (a.key == b.key && a.idx > b.idx);
}


inline int32_t next_pow2_i32(int32_t v) {
    int32_t p = 1;
    while (p < v && p < (1 << 30)) p <<= 1;
    return p;
}

cudaError_t launch_stable_bitonic_sort(
    KeyIdx* d_pairs,
    int32_t n_pow2,
    cudaStream_t stream);

cudaError_t launch_inclusive_scan_sum(
    const int32_t* d_in,
    int32_t* d_out,
    int32_t* d_block_tmp,
    int32_t* d_block_scan,
    int32_t n,
    cudaStream_t stream);

cudaError_t launch_inclusive_scan_max(
    const int32_t* d_in,
    int32_t* d_out,
    int32_t* d_block_tmp,
    int32_t* d_block_scan,
    int32_t n,
    cudaStream_t stream);

}  // namespace gdn_scan_internal
