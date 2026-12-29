#include "es_kernels/ops.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

namespace {

std::atomic<int> g_deterministic_mode{0};

__global__ __launch_bounds__(32) void spec_select_bucket_dev_kernel(
    int* __restrict__ out_bucket,
    const float* __restrict__ draft_conf,
    int max_draft,
    float thresh)
{
    if (blockIdx.x != 0) return;
    const int lane = (int)threadIdx.x;

    int k_conf = 0;
    for (int base = 0; base < max_draft; base += 32) {
        const int i = base + lane;
        const bool ok = (i < max_draft) && (draft_conf[i] >= thresh);
        const unsigned int fail_mask = __ballot_sync(0xFFFFFFFFu, !ok);
        if (fail_mask != 0u) {
            k_conf = base + (__ffs(static_cast<int>(fail_mask)) - 1);
            break;
        }
        k_conf = base + 32;
    }

    if (lane == 0) {
        int bucket = 2;
        if (k_conf >= 8 && max_draft >= 8) {
            bucket = 8;
        } else if (k_conf >= 4 && max_draft >= 4) {
            bucket = 4;
        }
        *out_bucket = bucket;
    }
}

__global__ void gdn_fold_bg_copy_kernel(
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ src,
    unsigned long long bytes)
{
    const unsigned long long tid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
                                   (unsigned long long)threadIdx.x;
    const unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    const uintptr_t d_addr = reinterpret_cast<uintptr_t>(dst);
    const uintptr_t s_addr = reinterpret_cast<uintptr_t>(src);
    const bool aligned16 = ((d_addr | s_addr) & 15u) == 0u;

    if (aligned16) {
        const unsigned long long vec_count = bytes >> 4;
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        for (unsigned long long i = tid; i < vec_count; i += stride) {
            dst4[i] = src4[i];
        }
        const unsigned long long tail_base = vec_count << 4;
        for (unsigned long long i = tail_base + tid; i < bytes; i += stride) {
            dst[i] = src[i];
        }
    } else {
        for (unsigned long long i = tid; i < bytes; i += stride) {
            dst[i] = src[i];
        }
    }
}

}  // namespace

extern "C" {

int es_spec_select_bucket_dev(
    int* out_bucket,
    const float* draft_conf,
    int max_draft,
    float thresh,
    es_stream_t stream)
{
    if (!out_bucket || !draft_conf || max_draft <= 0) {
        return ES_ERR_INVALID_ARG;
    }

    spec_select_bucket_dev_kernel<<<1u, 32u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        out_bucket,
        draft_conf,
        max_draft,
        thresh);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

int es_gdn_fold_bg_copy(
    void* dst_state,
    const void* src_state,
    unsigned long long bytes,
    int max_ctas,
    es_stream_t aux_stream)
{
    if (!dst_state || !src_state) {
        return ES_ERR_INVALID_ARG;
    }
    if (bytes == 0ULL) {
        return ES_OK;
    }

    int ctas = (max_ctas <= 0) ? 128 : max_ctas;
    if (ctas > 128) ctas = 128;
    if (ctas < 1) ctas = 1;

    const unsigned int threads = 256u;
    const unsigned long long work_items = (bytes + 15ULL) >> 4;
    const unsigned long long needed_ctas = (work_items + threads - 1ULL) / threads;
    unsigned int launch_ctas = (needed_ctas < (unsigned long long)ctas)
                                   ? (unsigned int)(needed_ctas > 0ULL ? needed_ctas : 1ULL)
                                   : (unsigned int)ctas;

    gdn_fold_bg_copy_kernel<<<launch_ctas, threads, 0, reinterpret_cast<cudaStream_t>(aux_stream)>>>(
        reinterpret_cast<uint8_t*>(dst_state),
        reinterpret_cast<const uint8_t*>(src_state),
        bytes);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

int es_set_deterministic_mode(int enabled) {
    g_deterministic_mode.store(enabled ? 1 : 0, std::memory_order_relaxed);
    return ES_OK;
}

int es_get_deterministic_mode(void) {
    return g_deterministic_mode.load(std::memory_order_relaxed);
}

}  // extern "C"
