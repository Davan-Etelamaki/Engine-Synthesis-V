#pragma once

// Shared internal workspace, host state, and prefill cuBLAS launchers for MoE runtime.

#include "moe/routing/moe_common.cuh"
#include "es_kernels/ops.h"
#include <cublasLt.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace es_internal_moe_rt {

MoeRuntimeWorkspace* get_moe_ws(cudaStream_t stream);
bool moe_device_is_sm120_plus();
int32_t moe_device_sm_count();
void launch_moe_f32_to_f16_vec4(float* src, half* dst, int64_t n, cudaStream_t stream);

#if defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120600
struct MoeCublasPinnedHost {
    int32_t counts[MOE_MAX_EXPERTS];
    int32_t eids[MOE_MAX_EXPERTS];
    int32_t pair_off[MOE_MAX_EXPERTS];
    int32_t loc_off[2 * MOE_MAX_EXPERTS];
    int32_t batch_counts[MOE_MAX_EXPERTS];
    void* ptr_w[MOE_MAX_EXPERTS];
    void* ptr_x[MOE_MAX_EXPERTS];
    void* ptr_gate[MOE_MAX_EXPERTS];
    void* ptr_up[MOE_MAX_EXPERTS];
    void* ptr_act[MOE_MAX_EXPERTS];
    void* ptr_down[MOE_MAX_EXPERTS];
};

struct MoeCublasHostState {
    MoeCublasPinnedHost* pinned = nullptr;
    void** d_ptr_act = nullptr;
    void** d_ptr_down = nullptr;
    cudaEvent_t counts_ev = nullptr;
    cudaEvent_t h2d_ev = nullptr;
    bool h2d_recorded = false;

    ~MoeCublasHostState() {
        if (h2d_ev) {
            (void)cudaEventDestroy(h2d_ev);
            h2d_ev = nullptr;
        }
        if (counts_ev) {
            (void)cudaEventDestroy(counts_ev);
            counts_ev = nullptr;
        }
        if (d_ptr_down) {
            (void)cudaFree(d_ptr_down);
            d_ptr_down = nullptr;
        }
        if (d_ptr_act) {
            (void)cudaFree(d_ptr_act);
            d_ptr_act = nullptr;
        }
        if (pinned) {
            (void)cudaFreeHost(pinned);
            pinned = nullptr;
        }
        (void)cudaGetLastError();
    }

    bool ensure_init() {
        if (!pinned) {
            if (cudaHostAlloc((void**)&pinned, sizeof(MoeCublasPinnedHost), cudaHostAllocDefault) != cudaSuccess) {
                pinned = nullptr;
                return false;
            }
        }
        if (!d_ptr_act) {
            if (cudaMalloc(&d_ptr_act, MOE_MAX_EXPERTS * sizeof(void*)) != cudaSuccess) {
                d_ptr_act = nullptr;
                return false;
            }
        }
        if (!d_ptr_down) {
            if (cudaMalloc(&d_ptr_down, MOE_MAX_EXPERTS * sizeof(void*)) != cudaSuccess) {
                d_ptr_down = nullptr;
                return false;
            }
        }
        if (!counts_ev) {
            if (cudaEventCreateWithFlags(&counts_ev, cudaEventDisableTiming) != cudaSuccess) {
                counts_ev = nullptr;
                return false;
            }
        }
        if (!h2d_ev) {
            if (cudaEventCreateWithFlags(&h2d_ev, cudaEventDisableTiming) != cudaSuccess) {
                h2d_ev = nullptr;
                return false;
            }
        }
        return true;
    }
};

MoeCublasHostState& get_moe_cublas_host();
#endif

bool try_moe_exl3_fp8_strided_cublas_cb(int32_t cb, 
    cudaStream_t stream,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    half* out_f16,
    int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    int32_t gate_up_bpw, int32_t down_bpw,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw, const uint8_t* d_down_bpw,
    cudaError_t* out_err);

bool try_moe_exl3_grouped_cublas_cb(int32_t cb, 
    cudaStream_t stream,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    half* out_f16,
    int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    int32_t gate_up_bpw, int32_t down_bpw,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw, const uint8_t* d_down_bpw,
    cudaError_t* out_err);

}  // namespace es_internal_moe_rt
