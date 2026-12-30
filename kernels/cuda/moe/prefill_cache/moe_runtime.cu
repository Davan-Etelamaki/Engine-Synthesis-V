#include "es_kernels/moe.h"
#include "moe_runtime_internal.cuh"
#include "common/es_stream_scratch.cuh"
#include "common/es_pdl_restrict.cuh"
#include <atomic>
#include <mutex>
#include <stdio.h>
#include <stdlib.h>

extern "C" int32_t es_get_prefill_nvfp4_enabled(void);
extern "C" int32_t es_get_moe_ballot_verify_enabled(void);

namespace es_internal {

cudaError_t launch_moe_gu_decode(
    int32_t bits, int32_t cb, cudaStream_t stream,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    half* act_buf, int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw,
    const void* const* d_down_suh);

cudaError_t launch_moe_ballot_gu(
    int32_t bits, int32_t cb, cudaStream_t stream,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    half* act_buf, int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw);

cudaError_t launch_moe_ballot_dn(
    int32_t bits, int32_t cb, cudaStream_t stream,
    const half* act_buf, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    float* d_out_f32, int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_down_bpw, half* fused_out_f16 = nullptr, int* done_counters = nullptr,
    float* det_partials = nullptr);

bool try_moe_exl3_nvfp4_prefill(
    int32_t cb,
    MoeRuntimeWorkspace& ws,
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

cudaError_t launch_moe_group_fused_1cta(cudaStream_t, const MoeRuntimeWorkspace&, const int32_t*, const float*, int32_t, int32_t);
cudaError_t prealloc_moe_gu_splitk(int32_t, int32_t, int32_t, cudaStream_t);
cudaError_t prealloc_moe_dn_splitk(int32_t, int32_t, int32_t, cudaStream_t);
cudaError_t launch_moe_gu_grouped_ex(int32_t, int32_t, int32_t, int32_t, int32_t, cudaStream_t, dim3, const MoeRuntimeWorkspace&, const half*, const int32_t*, const float*, const void* const*, const void* const*, const void* const*, const void* const*, const void* const*, const void* const*, half*, int32_t, int32_t, int32_t, const uint8_t*, const uint8_t*, const void* const* = nullptr, bool = false);
cudaError_t launch_moe_dn_grouped_ex(int32_t, int32_t, int32_t, int32_t, int32_t, cudaStream_t, dim3, const MoeRuntimeWorkspace&, const half*, const int32_t*, const float*, const void* const*, const void* const*, const void* const*, float*, int32_t, int32_t, int32_t, const uint8_t*, half*, half* = nullptr, int32_t* = nullptr, bool* = nullptr);

}  // namespace es_internal

namespace {

inline constexpr int kMoeWsMaxDevices = 16;
inline constexpr int kMoeWsMaxStreams = 32;

struct MoeWsSlot {
    bool valid = false;
    cudaStream_t stream = nullptr;
    MoeRuntimeWorkspace ws;
};

struct MoeWsTable {
    std::mutex mu;
    MoeWsSlot slots[kMoeWsMaxDevices][kMoeWsMaxStreams];
    es_internal::EsRetiredBuf* retired[kMoeWsMaxDevices] = {};
};

static MoeWsTable& moe_ws_table() {
    static MoeWsTable tbl;
    return tbl;
}

static void moe_ws_on_unpin(int dev, cudaStream_t s) {
    if (dev < 0 || dev >= kMoeWsMaxDevices) return;
    MoeWsTable& tbl = moe_ws_table();
    bool should_drain = false;
    {
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int i = 0; i < kMoeWsMaxStreams; ++i) {
            if (tbl.slots[dev][i].valid && tbl.slots[dev][i].stream == s) {
                tbl.slots[dev][i].ws.pinned_by_graph.store(false, std::memory_order_release);
            }
        }
        should_drain = (tbl.retired[dev] != nullptr);
    }
    if (should_drain && es_internal::es_dev_active_captured_graphs(dev) == 0) {
        (void)es_internal::es_drain_retired_bufs_device_wide(tbl.retired, tbl.mu, dev);
    }
}

static void moe_ws_on_release(int cur_dev, cudaStream_t s) {
    MoeWsTable& tbl = moe_ws_table();
    bool drain_dev[kMoeWsMaxDevices] = {};
    int32_t active[kMoeWsMaxDevices] = {};
    for (int dev = 0; dev < kMoeWsMaxDevices; ++dev) {
        if (s != nullptr && cur_dev >= 0 && dev != cur_dev) continue;
        active[dev] = es_internal::es_dev_active_captured_graphs(dev);
    }
    {
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int dev = 0; dev < kMoeWsMaxDevices; ++dev) {
            if (s != nullptr && cur_dev >= 0 && dev != cur_dev) continue;
            bool touched = false;
            bool released_pinned = false;
            bool any_pinned_left = false;
            for (int i = 0; i < kMoeWsMaxStreams; ++i) {
                MoeWsSlot& sl = tbl.slots[dev][i];
                if (!sl.valid) continue;
                if (sl.stream != s) {
                    if (sl.ws.pinned_by_graph.load(std::memory_order_acquire)) any_pinned_left = true;
                    continue;
                }
                touched = true;
                const bool slot_pinned = sl.ws.pinned_by_graph.load(std::memory_order_acquire);
                if (slot_pinned) released_pinned = true;
                const bool must_retire = slot_pinned || active[dev] > 0;
                sl.ws.destroy(dev, &tbl.retired[dev], must_retire);
                sl.valid = false;
                sl.stream = nullptr;
            }
            if (touched && !released_pinned && !any_pinned_left &&
                active[dev] == 0 && tbl.retired[dev] != nullptr) {
                drain_dev[dev] = true;
            }
        }
    }
    for (int dev = 0; dev < kMoeWsMaxDevices; ++dev) {
        if (drain_dev[dev]) {
            (void)es_internal::es_drain_retired_bufs_device_wide(tbl.retired, tbl.mu, dev);
        }
    }
}

static MoeRuntimeWorkspace* get_moe_ws_impl(cudaStream_t stream) {
    int dev = 0;
    cudaError_t dev_err = cudaGetDevice(&dev);
    if (dev_err != cudaSuccess || dev < 0 || dev >= kMoeWsMaxDevices) {
        fprintf(stderr, "[moe_ws] cudaGetDevice failed or out of range (dev=%d): %s\n",
                dev, cudaGetErrorString(dev_err));
        (void)cudaGetLastError();
        return nullptr;
    }
    es_internal::es_register_stream_graph_unpin_cb(&moe_ws_on_unpin);
    es_internal::es_register_stream_release_cb(&moe_ws_on_release);
    MoeWsTable& tbl = moe_ws_table();
    std::lock_guard<std::mutex> lock(tbl.mu);
    int free_idx = -1;
    for (int i = 0; i < kMoeWsMaxStreams; ++i) {
        if (tbl.slots[dev][i].valid) {
            if (tbl.slots[dev][i].stream == stream) {
                return &tbl.slots[dev][i].ws;
            }
        } else if (free_idx < 0) {
            free_idx = i;
        }
    }
    if (free_idx < 0) {
        fprintf(stderr, "[moe_ws] stream slot table full (dev=%d, max=%d)\n",
                dev, kMoeWsMaxStreams);
        return nullptr;
    }
    MoeWsSlot& sl = tbl.slots[dev][free_idx];
    sl.valid = true;
    sl.stream = stream;
    sl.ws.owner_dev = dev;
    sl.ws.dev_retired = &tbl.retired[dev];
    sl.ws.dev_retired_mu = &tbl.mu;
    return &sl.ws;
}


__global__ __launch_bounds__(128)
void moe_svh_scatter_add_padded_f16_kernel(
    const half* __restrict__ down_out,
    const float* __restrict__ d_weights,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ d_batch_eids,
    const int32_t* __restrict__ d_batch_pair_off,
    const int32_t* __restrict__ d_batch_counts,
    const void* const* __restrict__ d_down_svh,
    half* __restrict__ out_f16,
    int32_t max_c,
    int32_t n_pad,
    int32_t hidden_dim,
    int32_t top_k,
    half* __restrict__ det_partials = nullptr)
{
    constexpr float r_scale = 0.088388347648f;
    const int32_t slot = (int32_t)blockIdx.x;
    const int32_t b = slot / max_c;
    const int32_t r = slot - b * max_c;
    if (r >= d_batch_counts[b]) return;

    __shared__ int32_t sh_pair;
    __shared__ int32_t sh_row;
    __shared__ float sh_rw;
    __shared__ const half* sh_d_svh;
    if (threadIdx.x == 0) {
        const int32_t eid = d_batch_eids[b];
        const int32_t pair = sorted_pairs[d_batch_pair_off[b] + r];
        sh_pair = pair;
        sh_row = ((top_k & (top_k - 1)) == 0) ? (pair >> (__ffs(top_k) - 1)) : (pair / top_k);
        sh_rw = d_weights[pair];
        sh_d_svh = d_down_svh ? (const half*)d_down_svh[eid] : nullptr;
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = ((int)blockIdx.y * 4 + warp) * 128;
    if (n0 >= hidden_dim) return;

    const int64_t p_pad = (int64_t)b * n_pad + r;
    const int32_t row = sh_row;
    const float rw = sh_rw;
    const half* d_svh = sh_d_svh;
    const half* src = down_out + p_pad * hidden_dim + n0;

    es_half4 vd = es_load_128_half_warp(src, lane);
    float2 v01 = __half22float2(vd.x);
    float2 v23 = __half22float2(vd.y);
    float d0 = v01.x, d1 = v01.y, d2 = v23.x, d3 = v23.y;

    if (d_svh) {
        moe_fwht128_warp(d0, d1, d2, d3, lane, rw * r_scale);
        es_half4 sc = es_load_128_half_warp(d_svh + n0, lane);
        float2 sc0 = __half22float2(sc.x);
        float2 sc1 = __half22float2(sc.y);
        d0 *= sc0.x;
        d1 *= sc0.y;
        d2 *= sc1.x;
        d3 *= sc1.y;
    } else {
        d0 *= rw;
        d1 *= rw;
        d2 *= rw;
        d3 *= rw;
    }

    if (det_partials != nullptr) {
        half* dp = det_partials + (int64_t)sh_pair * hidden_dim + n0 + lane * 4;
        if (n0 + lane * 4 + 4 <= hidden_dim && ((((uintptr_t)dp) & 7) == 0)) {
            es_half4 h;
            h.x = __floats2half2_rn(d0, d1);
            h.y = __floats2half2_rn(d2, d3);
            *reinterpret_cast<es_half4*>(dp) = h;
        } else {
            const int col = n0 + lane * 4;
            if (col + 0 < hidden_dim) dp[0] = __float2half_rn(d0);
            if (col + 1 < hidden_dim) dp[1] = __float2half_rn(d1);
            if (col + 2 < hidden_dim) dp[2] = __float2half_rn(d2);
            if (col + 3 < hidden_dim) dp[3] = __float2half_rn(d3);
        }
        return;
    }

    half2 h01 = __floats2half2_rn(d0, d1);
    half2 h23 = __floats2half2_rn(d2, d3);
    half* dp = out_f16 + (int64_t)row * hidden_dim + n0 + lane * 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t u01 = *reinterpret_cast<const uint32_t*>(&h01);
    uint32_t u23 = *reinterpret_cast<const uint32_t*>(&h23);
    asm volatile("red.global.add.noftz.f16x2 [%0], %1;\n" :: "l"(dp), "r"(u01) : "memory");
    asm volatile("red.global.add.noftz.f16x2 [%0], %1;\n" :: "l"(dp + 2), "r"(u23) : "memory");
#else
    atomicAdd(reinterpret_cast<__half2*>(dp), h01);
    atomicAdd(reinterpret_cast<__half2*>(dp + 2), h23);
#endif
}

__global__ __launch_bounds__(256)
void moe_f32_to_f16_vec4_kernel(
    float* ES_PDL_RESTRICT src,
    half* ES_PDL_RESTRICT dst,
    size_t n_elems)
{
    es_internal::es_pdl_wait();
    size_t idx4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t base = idx4 << 2;
    if (base + 3 < n_elems && (((uintptr_t)src & 15) == 0) && (((uintptr_t)dst & 7) == 0)) {
        float4* src4 = reinterpret_cast<float4*>(src);
        float4 v = src4[idx4];
        src4[idx4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        es_half4 h;
        h.x = __floats2half2_rn(v.x, v.y);
        h.y = __floats2half2_rn(v.z, v.w);
        reinterpret_cast<es_half4*>(dst)[idx4] = h;
    } else {
        for (size_t i = base; i < base + 4 && i < n_elems; ++i) {
            dst[i] = __float2half_rn(src[i]);
            src[i] = 0.0f;
        }
    }
    es_internal::es_pdl_trigger_block();
}

static cudaError_t ensure_out_f32_zeroed(MoeRuntimeWorkspace& ws, size_t need_floats, cudaStream_t s) {
    float* prev_dec = ws.dec_out_f32;
    size_t prev_dec_cap = ws.dec_cap_out_f32;
    float* prev_prefill = ws.prefill_out_f32;
    size_t prev_prefill_cap = ws.prefill_cap_out_f32;
    cudaError_t err = ws.ensure_out_f32(need_floats, s);
    if (err != cudaSuccess) return err;
    if (ws.dec_out_f32 != prev_dec || ws.dec_cap_out_f32 != prev_dec_cap) {
        err = cudaMemsetAsync(ws.dec_out_f32, 0, ws.dec_cap_out_f32 * sizeof(float), s);
        if (err != cudaSuccess) return err;
    }
    if (ws.prefill_out_f32 != prev_prefill || ws.prefill_cap_out_f32 != prev_prefill_cap) {
        err = cudaMemsetAsync(ws.prefill_out_f32, 0, ws.prefill_cap_out_f32 * sizeof(float), s);
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

// Determinism invariant: for top_k <= 32, valid_mask = __ballot_sync(0xffffffffu, lane_valid)
// captures the exact subset of lanes k < top_k with valid eid and non-zero weight;
// iterating k = __ffs(m) - 1 clears LSBs in strictly ascending k order, yielding bit-exact
// FP32 accumulation and FP16 rounding identical to the scalar 0..top_k-1 loop.
__global__ __launch_bounds__(32)
void moe_det_reduce_f16_to_f16_vec8_kernel(
    const half* ES_PDL_RESTRICT det_partials,
    const int32_t* ES_PDL_RESTRICT d_expert_ids,
    const float* ES_PDL_RESTRICT d_weights,
    half* ES_PDL_RESTRICT out_f16,
    int32_t rows,
    int32_t top_k,
    int32_t hidden_dim)
{
    const int32_t lane = (int32_t)threadIdx.x;
    const int32_t col8 = (int32_t)(blockIdx.x * 32u + (unsigned)lane), r = (int32_t)blockIdx.y, h8 = hidden_dim >> 3;
    const int64_t row_e_base = (int64_t)r * top_k;
    const uint4* base8 = reinterpret_cast<const uint4*>(det_partials) + row_e_base * h8 + col8;
    const int32_t* eid_row = d_expert_ids ? (d_expert_ids + row_e_base) : nullptr;
    const float* w_row = d_weights ? (d_weights + row_e_base) : nullptr;
    es_internal::es_pdl_wait();
    if (top_k <= 32) {
        bool lane_valid = false;
        if (r < rows && lane < top_k) {
            lane_valid = true;
            if (eid_row && (uint32_t)__ldcg(eid_row + lane) >= (uint32_t)MOE_MAX_EXPERTS) lane_valid = false;
            if (lane_valid && w_row && __ldcg(w_row + lane) == 0.0f) lane_valid = false;
        }
        const uint32_t valid_mask = __ballot_sync(0xffffffffu, lane_valid);
        if (r < rows && col8 < h8) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            uint32_t m = valid_mask;
            #pragma unroll 1
            while (m) {
                const int k = __ffs(m) - 1;
                m &= m - 1u;
                const uint4 q = __ldcg(base8 + (int64_t)k * h8);
                const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&q.x));
                const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&q.y));
                const float2 f45 = __half22float2(*reinterpret_cast<const half2*>(&q.z));
                const float2 f67 = __half22float2(*reinterpret_cast<const half2*>(&q.w));
                a0 += f01.x;
                a1 += f01.y;
                a2 += f23.x;
                a3 += f23.y;
                a4 += f45.x;
                a5 += f45.y;
                a6 += f67.x;
                a7 += f67.y;
            }
            half2 h01 = __floats2half2_rn(a0, a1), h23 = __floats2half2_rn(a2, a3);
            half2 h45 = __floats2half2_rn(a4, a5), h67 = __floats2half2_rn(a6, a7);
            uint4 outv = make_uint4(
                *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23),
                *reinterpret_cast<const uint32_t*>(&h45), *reinterpret_cast<const uint32_t*>(&h67));
            reinterpret_cast<uint4*>(out_f16)[(int64_t)r * h8 + col8] = outv;
        }
    } else if (r < rows && col8 < h8) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        const uint4* p = base8;
        #pragma unroll 1
        for (int k = 0; k < top_k; ++k, p += h8) {
            if (eid_row && (uint32_t)__ldcg(eid_row + k) >= (uint32_t)MOE_MAX_EXPERTS) continue;
            if (w_row && __ldcg(w_row + k) == 0.0f) continue;
            const uint4 q = __ldcg(p);
            const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&q.x));
            const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&q.y));
            const float2 f45 = __half22float2(*reinterpret_cast<const half2*>(&q.z));
            const float2 f67 = __half22float2(*reinterpret_cast<const half2*>(&q.w));
            a0 += f01.x;
            a1 += f01.y;
            a2 += f23.x;
            a3 += f23.y;
            a4 += f45.x;
            a5 += f45.y;
            a6 += f67.x;
            a7 += f67.y;
        }
        half2 h01 = __floats2half2_rn(a0, a1), h23 = __floats2half2_rn(a2, a3);
        half2 h45 = __floats2half2_rn(a4, a5), h67 = __floats2half2_rn(a6, a7);
        uint4 outv = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23),
            *reinterpret_cast<const uint32_t*>(&h45), *reinterpret_cast<const uint32_t*>(&h67));
        reinterpret_cast<uint4*>(out_f16)[(int64_t)r * h8 + col8] = outv;
    }
    es_internal::es_pdl_trigger_block();
}

__global__ __launch_bounds__(256)
void moe_det_reduce_f16_to_f16_kernel(
    const half* ES_PDL_RESTRICT det_partials,
    const int32_t* ES_PDL_RESTRICT d_expert_ids,
    const float* ES_PDL_RESTRICT d_weights,
    half* ES_PDL_RESTRICT out_f16,
    int32_t rows,
    int32_t top_k,
    int32_t hidden_dim)
{
    es_internal::es_pdl_wait();
    const int32_t col = (int32_t)(blockIdx.x * 256u + threadIdx.x);
    const int32_t r = (int32_t)blockIdx.y;
    if (r < rows && col < hidden_dim) {
        float acc = 0.0f;
        const int64_t row_e_base = (int64_t)r * top_k;
        const half* p = det_partials + row_e_base * hidden_dim + col;
        const int32_t* eid_row = d_expert_ids ? (d_expert_ids + row_e_base) : nullptr;
        const float* w_row = d_weights ? (d_weights + row_e_base) : nullptr;
        #pragma unroll 1
        for (int k = 0; k < top_k; ++k, p += hidden_dim) {
            if (eid_row && (uint32_t)__ldcg(eid_row + k) >= (uint32_t)MOE_MAX_EXPERTS) continue;
            if (w_row && __ldcg(w_row + k) == 0.0f) continue;
            acc += __half2float(__ldcg(p));
        }
        out_f16[(int64_t)r * hidden_dim + col] = __float2half_rn(acc);
    }
    es_internal::es_pdl_trigger_block();
}

__global__ void moe_group_count_kernel(
    const int32_t* ES_PDL_RESTRICT d_expert_ids,
    const float* ES_PDL_RESTRICT d_weights,
    int32_t* ES_PDL_RESTRICT counts,
    int32_t total_pairs)
{
    int p = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    es_internal::es_pdl_wait();
    if (p < total_pairs) {
        int32_t eid = d_expert_ids[p];
        float rw = d_weights[p];
        if (eid >= 0 && eid < MOE_MAX_EXPERTS && rw != 0.0f) atomicAdd(&counts[eid], 1);
    }
    es_internal::es_pdl_trigger_block();
}

__global__ void moe_group_scan_tiles_kernel(
    const int32_t* ES_PDL_RESTRICT counts,
    int32_t* ES_PDL_RESTRICT offsets,
    int32_t* ES_PDL_RESTRICT write_pos,
    int32_t* ES_PDL_RESTRICT tile_eid,
    int32_t* ES_PDL_RESTRICT tile_start,
    int32_t* ES_PDL_RESTRICT tile_len,
    int32_t* ES_PDL_RESTRICT d_num_tiles,
    int32_t tile_tm = MOE_GROUP_TM)
{
    // Single-CTA scan over MOE_MAX_EXPERTS (2048 ints -> 8 per thread for 256 threads).
    constexpr int EPT = MOE_MAX_EXPERTS / 256;
    __shared__ int32_t sh_pair_sum[256];
    __shared__ int32_t sh_tile_sum[256];

    int tid = (int)threadIdx.x;
    int base = tid * EPT;
    int32_t c_loc[EPT];
    int32_t p_sum = 0, t_sum = 0;
    es_internal::es_pdl_wait();
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        int32_t c = counts[base + i];
        c_loc[i] = c;
        p_sum += c;
        t_sum += (c + tile_tm - 1) / tile_tm;
    }
    sh_pair_sum[tid] = p_sum;
    sh_tile_sum[tid] = t_sum;
    __syncthreads();

    // Exclusive scan over 256 threads (single thread 0 is ~256 adds, <1 us, zero bank conflicts).
    if (tid == 0) {
        int32_t p_acc = 0, t_acc = 0;
        for (int i = 0; i < 256; ++i) {
            int32_t pv = sh_pair_sum[i], tv = sh_tile_sum[i];
            sh_pair_sum[i] = p_acc; sh_tile_sum[i] = t_acc;
            p_acc += pv; t_acc += tv;
        }
        offsets[MOE_MAX_EXPERTS] = p_acc;
        *d_num_tiles = t_acc;
    }
    __syncthreads();

    const int32_t total_tiles = *d_num_tiles;
    int32_t p_cur = sh_pair_sum[tid], t_cur = sh_tile_sum[tid];
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        int32_t e = base + i, c = c_loc[i];
        offsets[e] = p_cur; write_pos[e] = p_cur;
        int32_t rem = c, s = p_cur;
        while (rem > 0) {
            int32_t len = rem > tile_tm ? tile_tm : rem;
            const int32_t dst_t = total_tiles - 1 - t_cur;
            tile_eid[dst_t] = e;
            tile_start[dst_t] = s;
            tile_len[dst_t] = len;
            t_cur += 1;
            s += len;
            rem -= len;
        }
        p_cur += c;
    }
    es_internal::es_pdl_trigger_block();
}

// Deterministic token-to-expert bucket scatter: processes pairs in strictly
// ascending chunk order without atomicAdd(&write_pos[eid], 1) so every expert
// bucket receives its pairs in identical, strictly ascending pair-index order.
__global__ __launch_bounds__(256) void moe_group_scatter_kernel(
    const int32_t* ES_PDL_RESTRICT d_expert_ids,
    const float* ES_PDL_RESTRICT d_weights,
    int32_t* ES_PDL_RESTRICT write_pos,
    int32_t* ES_PDL_RESTRICT sorted_pairs,
    int32_t total_pairs)
{
    __shared__ int32_t sh_eid[256];
    const int tid = (int)threadIdx.x;
    es_internal::es_pdl_wait();

    for (int32_t base = 0; base < total_pairs; base += 256) {
        const int32_t chunk_len = (total_pairs - base < 256) ? (total_pairs - base) : 256;
        const int32_t p = base + tid;
        int32_t eid = -1;
        if (tid < chunk_len) {
            const int32_t raw_eid = d_expert_ids[p];
            const float rw = d_weights[p];
            if (raw_eid >= 0 && raw_eid < MOE_MAX_EXPERTS && rw != 0.0f) eid = raw_eid;
        }
        sh_eid[tid] = eid;
        __syncthreads();

        int32_t rank = 0;
        bool is_last = true;
        if (eid >= 0) {
            #pragma unroll 8
            for (int j = 0; j < chunk_len; ++j) {
                if (sh_eid[j] == eid) {
                    if (j < tid) ++rank;
                    else if (j > tid) is_last = false;
                }
            }
            sorted_pairs[write_pos[eid] + rank] = p;
        }
        __syncthreads();
        if (eid >= 0 && is_last) write_pos[eid] += rank + 1;
        __syncthreads();
    }
    es_internal::es_pdl_trigger_block();
}

// CUDA 13.4+ cublasGemmGroupedBatchedEx hot-expert MoE prefill path (rows >= 512, uniform & mixed bpw).
// Returns true if executed (with status in *out_err), or false to cleanly fall back to TM=64 grouped kernels.

static bool moe_device_is_sm120_plus_impl() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    static std::atomic<int8_t> cached[16] = {};
    int8_t c = cached[dev].load(std::memory_order_relaxed);
    if (c != 0) return c == 2;
    int major = 0;
    bool ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
               major >= 10);
    cached[dev].store(ok ? 2 : 1, std::memory_order_relaxed);
    return ok;
}

static int32_t moe_device_sm_count_impl() {
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 128;
    static std::atomic<int32_t> cached[16] = {};
    int32_t c = cached[dev].load(std::memory_order_relaxed);
    if (c == 0) {
        c = (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) ? (int32_t)sms : 128;
        cached[dev].store(c, std::memory_order_relaxed);
    }
    return c;
}


static cudaError_t launch_moe_exl3_mixed_cb(
    int32_t cb,
    cudaStream_t stream,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    half* act_buf, half* out_f16,
    int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    int32_t gate_up_bpw, int32_t down_bpw,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw, const uint8_t* d_down_bpw)
{
    cudaError_t err = cudaSuccess;
    size_t out_elems = (size_t)rows * (size_t)hidden_dim;
    unsigned cvt_blocks = (unsigned)(((out_elems + 3) / 4 + 255) / 256);

    MoeRuntimeWorkspace* ws_p = get_moe_ws_impl(stream);
    if (!ws_p) return cudaErrorMemoryAllocation;
    MoeRuntimeWorkspace& ws = *ws_p;
    bool is_capturing = false;
    if (!es_internal::es_stream_capture_query(stream, &is_capturing)) {
        return cudaErrorStreamCaptureUnsupported;
    }
    if (is_capturing) ws.pinned_by_graph.store(true, std::memory_order_release);
    const int32_t total_pairs = rows * top_k;
    const bool det_mode = (es_get_deterministic_mode() != 0);
    const size_t det_elems = (size_t)rows * (size_t)top_k * (size_t)hidden_dim;
    const bool det_ws_ready =
        (det_mode || det_elems * sizeof(half) <= (128ULL << 20)) &&
        ws.prefill_det_partials != nullptr &&
        ws.cap_prefill_det_partials >= det_elems;
    const bool ws_ready = (ws.cap_pairs >= total_pairs &&
                           ws.counts != nullptr &&
                           (det_ws_ready || (ws.cap_out_f32 >= out_elems && ws.out_f32 != nullptr)));
    const bool ballot_verify_eligible =
        es_get_moe_ballot_verify_enabled() &&
        rows <= 12 &&
        total_pairs <= 128 &&
        out_elems <= MOE_DECODE_OUT_F32_CAP;
    if (rows >= 2 && !ballot_verify_eligible && (!is_capturing || ws_ready)) {
        const bool use_det = det_ws_ready ||
                             ((det_mode || det_elems * sizeof(half) <= (128ULL << 20)) &&
                              !is_capturing &&
                              (ws.ensure_prefill_det_partials(det_elems, stream) == cudaSuccess));
        if (!ws_ready) {
            err = ws.ensure_group(total_pairs, stream);
            if (err != cudaSuccess) return err;
            if (!use_det) {
                err = ensure_out_f32_zeroed(ws, out_elems, stream);
                if (err != cudaSuccess) return err;
            }
        }
        const int32_t tile_tm = (rows <= 32) ? 8 : ((rows <= 64) ? 16 : ((rows <= 256) ? 32 : MOE_GROUP_TM));
        static int cublas_grouped_env = -1;
        if (cublas_grouped_env < 0) {
            const char* env = getenv("EXL3_MOE_CUBLAS_GROUPED");
            cublas_grouped_env = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
        }
        const bool can_grouped_moe = cublas_grouped_env && ((moe_device_is_sm120_plus_impl() && rows >= 512 && total_pairs >= 4096) ||
            (rows >= 1024 && total_pairs >= 8192));
        const unsigned max_gy = (rows <= 64)
            ? (unsigned)(total_pairs < 512 ? total_pairs : 512)
            : (unsigned)(512 + (total_pairs / tile_tm) + 64);
        unsigned grid_y = (unsigned)((unsigned)total_pairs < max_gy ? (unsigned)total_pairs : max_gy);
        if (grid_y > 65535u) grid_y = 65535u;
        const unsigned gu_gx = (unsigned)((inter_dim + 127) / 128), dn_gx = (unsigned)((hidden_dim + 127) / 128);
        const int64_t num_sms = (int64_t)moe_device_sm_count_impl();
        const int64_t est_tiles = (total_pairs < 64) ? (int64_t)total_pairs : 64;
        auto pick_sk = [&](int64_t tiles, int32_t k_dim, bool is_gu) -> int32_t {
            if (tile_tm > 16 || k_dim < 256) return 1;
            if (rows <= 32 && (hidden_dim & 127) == 0 && (inter_dim & 127) == 0) {
                const int64_t est_ctas = (is_gu ? ((int64_t)gu_gx * 2) : (int64_t)dn_gx) * est_tiles;
                if (!is_gu && est_ctas >= num_sms) return 1;
                if (est_ctas < num_sms && k_dim >= 512) return 4;
                if (is_gu && moe_device_is_sm120_plus_impl()) {
                    const int64_t gu_base = (int64_t)gu_gx * est_tiles;
                    if (gu_base >= num_sms * 2) return 1;
                    if (gu_base < (num_sms / 2) && k_dim >= 512) return 4;
                    return 2;
                }
                if (est_ctas < num_sms * 2) return 2;
                return (is_gu && !moe_device_is_sm120_plus_impl()) ? 2 : 1;
            }
            if (tiles < num_sms) return (k_dim >= 512) ? 4 : 2;
            return (tiles < num_sms * 2) ? 2 : 1;
        };
        const int32_t gu_sk = pick_sk((int64_t)gu_gx * grid_y, hidden_dim, true);
        const int32_t dn_sk = pick_sk((int64_t)dn_gx * grid_y, inter_dim, false);
        const bool fuse_group_into_rot_x =
            (total_pairs <= 2048) && !can_grouped_moe &&
            (tile_tm == 8) && (total_pairs > 0) && (d_expert_ids != nullptr) &&
            ((hidden_dim & 127) == 0) && ((inter_dim & 127) == 0) &&
            (gate_up_bpw == -1 || gate_up_bpw == 0 || (gate_up_bpw >= 2 && gate_up_bpw <= 5)) &&
            !(gu_sk == 1 && (hidden_dim & 511) == 0 && top_k > 0);
        if (total_pairs <= 2048) {
            if (!fuse_group_into_rot_x) {
                err = es_internal::launch_moe_group_fused_1cta(stream, ws, d_expert_ids, d_weights, total_pairs, tile_tm);
                if (err != cudaSuccess) return err;
            }
        } else {
            err = cudaMemsetAsync(ws.counts, 0, MOE_MAX_EXPERTS * sizeof(int32_t), stream);
            if (err != cudaSuccess) return err;
            err = cudaMemsetAsync(ws.d_num_tiles, 0, sizeof(int32_t), stream);
            if (err != cudaSuccess) return err;
            err = es_internal::launch_kernel_pdl(moe_group_count_kernel, dim3((unsigned)((total_pairs + 255) / 256), 1, 1), dim3(256, 1, 1), 0, stream, d_expert_ids, d_weights, ws.counts, total_pairs);
            if (err != cudaSuccess) return err;
            err = es_internal::launch_kernel_pdl(moe_group_scan_tiles_kernel, dim3(1, 1, 1), dim3(256, 1, 1), 0, stream, ws.counts, ws.offsets, ws.write_pos, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles, tile_tm);
            if (err != cudaSuccess) return err;
            err = es_internal::launch_kernel_pdl(moe_group_scatter_kernel, dim3(1, 1, 1), dim3(256, 1, 1), 0, stream, d_expert_ids, d_weights, ws.write_pos, ws.sorted_pairs, total_pairs);
            if (err != cudaSuccess) return err;
        }

        static int moe_fp8_env = -1;
        if (moe_fp8_env < 0) {
            const char* env = getenv("EXL3_MOE_FP8");
            if (env && env[0] == '0' && env[1] == '\0') moe_fp8_env = 0;
            else if (env && env[0] == '1' && env[1] == '\0') moe_fp8_env = 1;
            else moe_fp8_env = moe_device_is_sm120_plus_impl() ? 1 : 0;
        }
        const int32_t pf_gu_bpw = (gate_up_bpw < 0) ? 0 : gate_up_bpw;
        const int32_t pf_dn_bpw = (down_bpw < 0) ? 0 : down_bpw;
        if (can_grouped_moe && es_get_prefill_nvfp4_enabled() && moe_device_is_sm120_plus_impl()) {
            cudaError_t nvfp4_err = cudaSuccess;
            if (es_internal::try_moe_exl3_nvfp4_prefill(
                    cb, ws, stream, hidden_f16, d_expert_ids, d_weights,
                    d_gate_trellis, d_gate_suh, d_gate_svh,
                    d_up_trellis, d_up_suh, d_up_svh,
                    d_down_trellis, d_down_suh, d_down_svh,
                    out_f16, rows, hidden_dim, inter_dim, top_k,
                    pf_gu_bpw, pf_dn_bpw, d_gate_bpw, d_up_bpw, d_down_bpw, &nvfp4_err)) {
                return nvfp4_err;
            }
        }
        if (can_grouped_moe && moe_fp8_env) {
            cudaError_t cb_err = cudaSuccess;
            bool ran = false;
            ran = es_internal_moe_rt::try_moe_exl3_fp8_strided_cublas_cb(cb, stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, out_f16, rows, hidden_dim, inter_dim, top_k, pf_gu_bpw, pf_dn_bpw, d_gate_bpw, d_up_bpw, d_down_bpw, &cb_err);
            if (ran) return cb_err;
        }
        if (can_grouped_moe) {
            cudaError_t cb_err = cudaSuccess;
            bool ran = false;
            ran = es_internal_moe_rt::try_moe_exl3_grouped_cublas_cb(cb, stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, out_f16, rows, hidden_dim, inter_dim, top_k, pf_gu_bpw, pf_dn_bpw, d_gate_bpw, d_up_bpw, d_down_bpw, &cb_err);
            if (ran) return cb_err;
        }

        const bool fuse_dn_suh = (d_down_suh != nullptr && (inter_dim & 127) == 0);
        err = es_internal::launch_moe_gu_grouped_ex(
            gate_up_bpw, cb, tile_tm, gu_sk, total_pairs, stream, dim3(gu_gx, grid_y, 1), ws,
            hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh,
            d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k,
            gate_up_bpw <= 0 ? d_gate_bpw : nullptr, gate_up_bpw <= 0 ? d_up_bpw : nullptr,
            fuse_dn_suh ? d_down_suh : nullptr,
            fuse_group_into_rot_x);
        if (err != cudaSuccess) return err;

        es_internal::MoeStaticBufs det_sb{};
        const bool have_det_sb = es_internal::get_moe_static_bufs_stream(&det_sb, stream);
        int32_t* d_done = have_det_sb ? det_sb.down_done : nullptr;
        const bool try_fuse_det = use_det &&
                                  (rows <= 32) &&
                                  (dn_gx <= MOE_DECODE_DONE_CHUNKS) &&
                                  (d_done != nullptr);
        bool fused_det = false;
        err = es_internal::launch_moe_dn_grouped_ex(
            down_bpw, cb, tile_tm, dn_sk, total_pairs, stream, dim3(dn_gx, grid_y, 1), ws,
            act_buf, d_expert_ids, d_weights, d_down_trellis, fuse_dn_suh ? nullptr : d_down_suh, d_down_svh,
            ws.out_f32, hidden_dim, inter_dim, top_k,
            down_bpw <= 0 ? d_down_bpw : nullptr, use_det ? ws.prefill_det_partials : nullptr,
            try_fuse_det ? out_f16 : nullptr, try_fuse_det ? d_done : nullptr, &fused_det);
        if (err != cudaSuccess) return err;

        if (use_det) {
            if (fused_det) return cudaSuccess;
            return es_internal::launch_moe_det_reduce_f16_to_f16(
                ws.prefill_det_partials, d_expert_ids, d_weights, out_f16, rows, top_k, hidden_dim, stream);
        }
        return es_internal::launch_kernel_pdl(
            moe_f32_to_f16_vec4_kernel,
            dim3(cvt_blocks, 1, 1), dim3(256, 1, 1), 0, stream,
            ws.out_f32, out_f16, out_elems);
    }

    if (es_get_moe_ballot_verify_enabled() &&
        rows >= 2 && rows <= 12 && total_pairs <= 128 &&
        out_elems <= MOE_DECODE_OUT_F32_CAP) {
        es_internal::MoeStaticBufs ver_sb{};
        const bool have_ver_sb = es_internal::get_moe_static_bufs_stream(&ver_sb, stream);
        float* d_out_f32 = have_ver_sb ? ver_sb.decode_out_f32 : nullptr;
        int* d_done = have_ver_sb ? ver_sb.down_done : nullptr;
        const int32_t dn_nchunks = (hidden_dim + 127) / 128;
        const bool can_fuse = (dn_nchunks <= MOE_DECODE_DONE_CHUNKS && d_done != nullptr);
        if (d_out_f32 != nullptr) {
            const int32_t b_gu_bpw = (gate_up_bpw < 0) ? 0 : gate_up_bpw;
            const int32_t b_dn_bpw = (down_bpw < 0) ? 0 : down_bpw;
            err = es_internal::launch_moe_ballot_gu(
                b_gu_bpw, cb, stream,
                hidden_f16, d_expert_ids, d_weights,
                d_gate_trellis, d_gate_suh, d_gate_svh,
                d_up_trellis, d_up_suh, d_up_svh,
                act_buf, rows, hidden_dim, inter_dim, top_k,
                b_gu_bpw == 0 ? d_gate_bpw : nullptr,
                b_gu_bpw == 0 ? d_up_bpw : nullptr);
            if (err != cudaSuccess) return err;

            float* d_det_partials = nullptr;
            if (can_fuse) {
                const size_t need_det =
                    (size_t)rows * (size_t)dn_nchunks * (size_t)top_k * 128u;
                if (ws.decode_det_partials != nullptr && ws.cap_decode_det_partials >= need_det) {
                    d_det_partials = ws.decode_det_partials;
                } else if (!is_capturing) {
                    err = ws.ensure_decode_det_partials(need_det, stream);
                    if (err == cudaSuccess) {
                        d_det_partials = ws.decode_det_partials;
                    } else if (err != cudaErrorMemoryAllocation) {
                        return err;
                    }
                }
            } else {
                err = cudaMemsetAsync(d_out_f32, 0, out_elems * sizeof(float), stream);
                if (err != cudaSuccess) return err;
            }

            err = es_internal::launch_moe_ballot_dn(
                b_dn_bpw, cb, stream,
                act_buf, d_expert_ids, d_weights,
                d_down_trellis, d_down_suh, d_down_svh,
                d_out_f32, rows, hidden_dim, inter_dim, top_k,
                b_dn_bpw == 0 ? d_down_bpw : nullptr,
                can_fuse ? out_f16 : nullptr,
                can_fuse ? d_done : nullptr,
                d_det_partials);
            if (err != cudaSuccess) return err;
            if (can_fuse) return cudaSuccess;

            return es_internal::launch_kernel_pdl(
                moe_f32_to_f16_vec4_kernel,
                dim3(cvt_blocks, 1, 1), dim3(256, 1, 1), 0, stream,
                d_out_f32, out_f16, out_elems);
        }
    }

    const int32_t dn_nchunks = (int32_t)(((int64_t)hidden_dim + 127) / 128);
    const int32_t num_sms = moe_device_sm_count_impl();
    const int64_t dn_base_ctas = (int64_t)dn_nchunks * (int64_t)top_k * (int64_t)rows;
    const int32_t dn_split_k =
        (num_sms >= 160 && dn_base_ctas < num_sms && inter_dim >= 256 && (inter_dim & 127) == 0) ? 2 : 1;
    if (top_k <= 0 || top_k > 65535 || rows <= 0 || (int64_t)rows * (int64_t)dn_split_k > 65535) {
        return cudaErrorInvalidValue;
    }

    const bool fuse_dn_suh_decode = (d_down_suh != nullptr && (inter_dim & 127) == 0);
    err = es_internal::launch_moe_gu_decode(
        gate_up_bpw, cb, stream,
        hidden_f16, d_expert_ids, d_weights,
        d_gate_trellis, d_gate_suh, d_gate_svh,
        d_up_trellis, d_up_suh, d_up_svh,
        act_buf, rows, hidden_dim, inter_dim, top_k,
        gate_up_bpw <= 0 ? d_gate_bpw : nullptr,
        gate_up_bpw <= 0 ? d_up_bpw : nullptr,
        fuse_dn_suh_decode ? d_down_suh : nullptr);
    if (err != cudaSuccess) return err;

    float* d_out_f32 = nullptr;
    int* d_done = nullptr;
    float* d_det_partials = nullptr;
    const bool use_fused_decode_out =
        (rows <= 16 && dn_nchunks <= MOE_DECODE_DONE_CHUNKS && out_elems <= MOE_DECODE_OUT_F32_CAP);
    if (use_fused_decode_out) {
        es_internal::MoeStaticBufs dec_sb{};
        if (!es_internal::get_moe_static_bufs_stream(&dec_sb, stream)) {
            return cudaErrorMemoryAllocation;
        }
        d_out_f32 = dec_sb.decode_out_f32;
        d_done = dec_sb.down_done;
        const size_t need_det =
            (size_t)rows * (size_t)dn_nchunks * (size_t)top_k * (size_t)dn_split_k * 128u;
        if (ws.decode_det_partials != nullptr && ws.cap_decode_det_partials >= need_det) {
            d_det_partials = ws.decode_det_partials;
        } else if (!is_capturing) {
            err = ws.ensure_decode_det_partials(need_det, stream);
            if (err == cudaSuccess) {
                d_det_partials = ws.decode_det_partials;
            } else if (err != cudaErrorMemoryAllocation) {
                return err;
            }
        }
    } else {
        err = ensure_out_f32_zeroed(ws, out_elems, stream);
        if (err != cudaSuccess) return err;
        d_out_f32 = ws.out_f32;
    }

    half* fused_out = use_fused_decode_out ? out_f16 : nullptr;
    dim3 dn_grid((unsigned)dn_nchunks, (unsigned)top_k, (unsigned)(rows * dn_split_k));
    err = es_internal::launch_moe_dn_decode(
        down_bpw, cb, dn_split_k, stream, dn_grid,
        act_buf, d_expert_ids, d_weights, d_down_trellis, fuse_dn_suh_decode ? nullptr : d_down_suh, d_down_svh,
        d_out_f32, hidden_dim, inter_dim, top_k,
        down_bpw <= 0 ? d_down_bpw : nullptr, fused_out, d_done, d_det_partials);
    if (err != cudaSuccess) return err;
    if (use_fused_decode_out) return cudaSuccess;

    return es_internal::launch_kernel_pdl(
        moe_f32_to_f16_vec4_kernel,
        dim3(cvt_blocks, 1, 1), dim3(256, 1, 1), 0, stream,
        d_out_f32, out_f16, out_elems);
}


}  // namespace

namespace es_internal {
bool moe_det_scratch_has_stream(cudaStream_t stream) {
    return moe_det_scratch_slot_present(stream);
}
}  // namespace es_internal

namespace es_internal_moe_rt {

MoeRuntimeWorkspace* get_moe_ws(cudaStream_t stream) { return get_moe_ws_impl(stream); }
bool moe_ws_has_stream(cudaStream_t stream) {
    int dev = 0;
    if (!es_internal::es_pin_cur_device(dev) || dev >= kMoeWsMaxDevices) return false;
    MoeWsTable& tbl = moe_ws_table();
    std::lock_guard<std::mutex> lock(tbl.mu);
    for (int i = 0; i < kMoeWsMaxStreams; ++i) {
        if (tbl.slots[dev][i].valid && tbl.slots[dev][i].stream == stream) return true;
    }
    return false;
}
bool moe_device_is_sm120_plus() { return moe_device_is_sm120_plus_impl(); }
int32_t moe_device_sm_count() { return moe_device_sm_count_impl(); }
void launch_moe_f32_to_f16_vec4(float* src, half* dst, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    const uint32_t cvt_blocks = (uint32_t)((n + 1023) / 1024);
    (void)es_internal::launch_kernel_pdl(
        moe_f32_to_f16_vec4_kernel, dim3(cvt_blocks, 1, 1), dim3(256, 1, 1), 0, stream,
        src, dst, n);
}

}  // namespace es_internal_moe_rt

namespace es_internal {

bool get_moe_static_bufs_stream(MoeStaticBufs* out, cudaStream_t stream) {
    if (!out) return false;
    static std::mutex s_mu_p, s_mu_o, s_mu_d;
    static es_internal::EsStreamBufSlot s_slots_p[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsStreamBufSlot s_slots_o[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsStreamBufSlot s_slots_d[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_ret_p[es_internal::kEsMaxDevices] = {};
    static es_internal::EsRetiredBuf* s_ret_o[es_internal::kEsMaxDevices] = {};
    static es_internal::EsRetiredBuf* s_ret_d[es_internal::kEsMaxDevices] = {};
    float* p = es_internal::es_get_stream_buf_slot<float>(
        s_slots_p, s_ret_p, s_mu_p, nullptr, 0u, MOE_SPLITK_PARTIALS_CAP, false, stream);
    float* o = es_internal::es_get_stream_buf_slot<float>(
        s_slots_o, s_ret_o, s_mu_o, nullptr, 0u, MOE_DECODE_OUT_F32_CAP, true, stream);
    int* d = es_internal::es_get_stream_buf_slot<int>(
        s_slots_d, s_ret_d, s_mu_d, nullptr, 0u, (size_t)(32 * MOE_DECODE_DONE_CHUNKS), true, stream);
    if (!p || !o || !d) return false;
    out->splitk_partials = p;
    out->decode_out_f32 = o;
    out->down_done = d;
    return true;
}

bool get_moe_static_bufs(MoeStaticBufs* out) {
    return get_moe_static_bufs_stream(out, nullptr);
}

cudaError_t launch_moe_det_reduce_f16_to_f16(
    const half* det_partials,
    const int32_t* d_expert_ids,
    const float* d_weights,
    half* out_f16,
    int32_t rows,
    int32_t top_k,
    int32_t hidden_dim,
    cudaStream_t stream)
{
    if (rows <= 0 || hidden_dim <= 0) return cudaSuccess;
    if (rows > 65535) return cudaErrorInvalidValue;
    if ((hidden_dim & 7) == 0 &&
        ((((uintptr_t)det_partials) & 15) == 0) &&
        ((((uintptr_t)out_f16) & 15) == 0)) {
        const int32_t h8 = hidden_dim >> 3;
        dim3 det_grid((unsigned)((h8 + 31) / 32), (unsigned)rows, 1);
        return es_internal::launch_kernel_pdl(
            moe_det_reduce_f16_to_f16_vec8_kernel,
            det_grid, dim3(32, 1, 1), 0, stream,
            det_partials, d_expert_ids, d_weights, out_f16, rows, top_k, hidden_dim);
    }
    dim3 det_grid((unsigned)((hidden_dim + 255) / 256), (unsigned)rows, 1);
    return es_internal::launch_kernel_pdl(
        moe_det_reduce_f16_to_f16_kernel,
        det_grid, dim3(256, 1, 1), 0, stream,
        det_partials, d_expert_ids, d_weights, out_f16, rows, top_k, hidden_dim);
}

cudaError_t launch_moe_svh_scatter_add_padded_f16(
    cudaStream_t stream,
    const half* down_out,
    const float* d_weights,
    const int32_t* sorted_pairs,
    const int32_t* d_batch_eids,
    const int32_t* d_batch_pair_off,
    const int32_t* d_batch_counts,
    const void* const* d_down_svh,
    half* out_f16,
    int32_t B,
    int32_t max_c,
    int32_t n_pad,
    int32_t hidden_dim,
    int32_t top_k,
    half* det_partials)
{
    if (B <= 0 || max_c <= 0) return cudaSuccess;
    const int64_t hid_blk = ((int64_t)hidden_dim + 511) / 512;
    if (hid_blk <= 0 || hid_blk > 65535) return cudaErrorInvalidValue;
    dim3 scatter_grid((unsigned)(B * max_c), (unsigned)hid_blk, 1);
    moe_svh_scatter_add_padded_f16_kernel<<<scatter_grid, 128, 0, stream>>>(
        down_out, d_weights, sorted_pairs, d_batch_eids, d_batch_pair_off, d_batch_counts,
        d_down_svh, out_f16, max_c, n_pad, hidden_dim, top_k, det_partials);
    return cudaGetLastError();
}

}  // namespace es_internal

extern "C" {

es_status_t es_moe_experts_exl3_mixed(
    const void* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh,
    const void* const* d_gate_svh, const void* const* d_up_trellis,
    const void* const* d_up_suh, const void* const* d_up_svh,
    const void* const* d_down_trellis, const void* const* d_down_suh,
    const void* const* d_down_svh, void* scratch, void* out_f16,
    int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    int32_t gate_up_bpw, int32_t down_bpw,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw, const uint8_t* d_down_bpw,
    int32_t cb, es_stream_t stream)
{
    if (!hidden_f16 || !d_expert_ids || !d_weights ||
        !d_gate_trellis || !d_up_trellis || !d_down_trellis ||
        !scratch || !out_f16 ||
        hidden_dim <= 0 || inter_dim <= 0 || top_k <= 0 ||
        (hidden_dim & 15) != 0 || (inter_dim & 15) != 0 ||
        gate_up_bpw < -1 || gate_up_bpw > 8 ||
        down_bpw < -1 || down_bpw > 8 ||
        (gate_up_bpw <= 0 && (!d_gate_bpw || !d_up_bpw)) ||
        (down_bpw <= 0 && !d_down_bpw) ||
        cb < 0 || cb > 2) {
        return ES_ERR_INVALID_ARG;
    }
    if ((d_gate_suh || d_up_suh || d_down_svh) && (hidden_dim & 127) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if ((d_gate_svh || d_up_svh || d_down_suh) && (inter_dim & 127) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;

    cudaStream_t cu_stream = (cudaStream_t)stream;
    cudaError_t err = launch_moe_exl3_mixed_cb(
        cb, cu_stream, (const half*)hidden_f16, d_expert_ids, d_weights,
        d_gate_trellis, d_gate_suh, d_gate_svh,
        d_up_trellis, d_up_suh, d_up_svh,
        d_down_trellis, d_down_suh, d_down_svh,
        (half*)scratch, (half*)out_f16, rows, hidden_dim, inter_dim, top_k,
        gate_up_bpw, down_bpw, d_gate_bpw, d_up_bpw, d_down_bpw);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_moe_prealloc_workspace(
    int32_t max_rows, int32_t hidden_dim, int32_t top_k, es_stream_t stream)
{
    if (max_rows <= 0 || hidden_dim <= 0 || top_k <= 0) return ES_ERR_INVALID_ARG;
    cudaStream_t cu_stream = (cudaStream_t)stream;
    if (MoeRuntimeWorkspace::check_not_capturing("es_moe_prealloc_workspace", cu_stream) != cudaSuccess) {
        return ES_ERR_CUDA;
    }
    size_t max_pairs = 0, out_elems = 0, det_elems = 0, det_bytes = 0, dec_det_elems = 0, tmp = 0;
    const size_t det_rows = (size_t)(max_rows < 16 ? max_rows : 16);
    const size_t dn_nchunks = ((size_t)hidden_dim + 127u) / 128u;
    if (!es_internal::moe_checked_mul_sz((size_t)max_rows, (size_t)top_k, &max_pairs) ||
        max_pairs > (size_t)INT32_MAX ||
        !es_internal::moe_checked_mul_sz((size_t)max_rows, (size_t)hidden_dim, &out_elems) ||
        !es_internal::moe_checked_mul_sz(max_pairs, (size_t)hidden_dim, &det_elems) ||
        !es_internal::moe_checked_mul_sz(det_elems, sizeof(half), &det_bytes) ||
        !es_internal::moe_checked_mul_sz(det_rows, dn_nchunks, &tmp) ||
        !es_internal::moe_checked_mul_sz(tmp, (size_t)top_k, &tmp) ||
        !es_internal::moe_checked_mul_sz(tmp, 256u, &dec_det_elems)) {
        return ES_ERR_INVALID_ARG;
    }
    MoeRuntimeWorkspace* ws_p = get_moe_ws_impl(cu_stream);
    if (!ws_p) return ES_ERR_CUDA;
    MoeRuntimeWorkspace& ws = *ws_p;
    cudaError_t err = ws.ensure_group((int32_t)max_pairs, cu_stream);
    if (err != cudaSuccess) return ES_ERR_CUDA;
    err = ensure_out_f32_zeroed(ws, out_elems, cu_stream);
    if (err != cudaSuccess) return ES_ERR_CUDA;
    err = ws.ensure_decode_det_partials(dec_det_elems, cu_stream);
    if (err != cudaSuccess) return ES_ERR_CUDA;
    if (det_bytes <= (128ULL << 20)) {
        err = ws.ensure_prefill_det_partials(det_elems, cu_stream);
        if (err != cudaSuccess) return ES_ERR_CUDA;
    }
    err = es_internal::prealloc_moe_gu_splitk(max_rows, top_k, hidden_dim, cu_stream);
    if (err != cudaSuccess) return ES_ERR_CUDA;
    err = es_internal::prealloc_moe_dn_splitk(max_rows, top_k, hidden_dim, cu_stream);
    if (err != cudaSuccess) return ES_ERR_CUDA;
    es_internal::MoeStaticBufs sb{};
    if (!es_internal::get_moe_static_bufs_stream(&sb, cu_stream)) return ES_ERR_CUDA;
    return ES_OK;
}

}  // extern "C"
