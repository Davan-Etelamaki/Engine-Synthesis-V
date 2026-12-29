// Router, LayerNorm-bias, and INT8 W32 embedding/GEMV kernels for NemoChonk.
#include "es_kernels/nemochonk.h"
#include "common/es_pdl.cuh"
#include "common/es_stream_scratch.cuh"
#include "nc_ops_common.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <mutex>
#include <stddef.h>
#include <stdint.h>

namespace {

using namespace es_nc_ops;

constexpr int32_t kNcRouterMaxRows = 8;
constexpr int32_t kNcRouterMaxExperts = 2048;
constexpr size_t kNcRouterElems = (size_t)kNcRouterMaxRows * (size_t)kNcRouterMaxExperts;
__device__ __align__(16) float g_nc_router_p[kNcRouterMaxRows * kNcRouterMaxExperts];
__device__ __align__(16) float g_nc_router_keys[kNcRouterMaxRows * kNcRouterMaxExperts];

static bool nc_get_router_ptrs(cudaStream_t stream, float** p_out, float** keys_out) {
    *p_out = nullptr;
    *keys_out = nullptr;
    int dev = 0;
    if (!es_internal::es_pin_cur_device(dev)) return false;
    static std::mutex s_p_mu;
    static std::mutex s_k_mu;
    static es_internal::EsStreamBufSlot s_p_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsStreamBufSlot s_k_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_p_ret[es_internal::kEsMaxDevices] = {};
    static es_internal::EsRetiredBuf* s_k_ret[es_internal::kEsMaxDevices] = {};
    static void* s_p_sym[es_internal::kEsMaxDevices] = {};
    static void* s_k_sym[es_internal::kEsMaxDevices] = {};
    void* p_sym = nullptr;
    void* k_sym = nullptr;
    {
        std::lock_guard<std::mutex> lock(s_p_mu);
        p_sym = s_p_sym[dev];
        k_sym = s_k_sym[dev];
    }
    if (!p_sym || !k_sym) {
        if (cudaGetSymbolAddress(&p_sym, g_nc_router_p) != cudaSuccess ||
            cudaGetSymbolAddress(&k_sym, g_nc_router_keys) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::lock_guard<std::mutex> lock(s_p_mu);
        s_p_sym[dev] = p_sym;
        s_k_sym[dev] = k_sym;
    }
    float* p = es_internal::es_get_stream_buf_slot<float>(
        s_p_slots, s_p_ret, s_p_mu, p_sym, kNcRouterElems, kNcRouterElems, false, stream);
    if (!p) return false;
    float* keys = es_internal::es_get_stream_buf_slot<float>(
        s_k_slots, s_k_ret, s_k_mu, k_sym, kNcRouterElems, kNcRouterElems, false, stream);
    if (!keys) return false;
    *p_out = p;
    *keys_out = keys;
    return true;
}

struct NcRouterCublasState {
    bool valid = false;
    cudaStream_t stream = nullptr;
    std::mutex mu;
    cublasHandle_t handle = nullptr;
    float* logits_buf = nullptr;
    size_t logits_cap = 0;
    bool logits_pinned_by_graph = false;
};

struct NcRouterCublasTable {
    std::mutex mu;
    std::mutex retired_mu;
    es_internal::EsRetiredBuf* retired[es_internal::kEsMaxDevices] = {};
    NcRouterCublasState* st = new NcRouterCublasState[es_internal::kEsMaxDevices * es_internal::kEsMaxStreams]();
};

static NcRouterCublasTable& nc_router_cublas_table() {
    static NcRouterCublasTable* tbl = new NcRouterCublasTable();
    return *tbl;
}

static void nc_router_cublas_on_unpin(int dev, cudaStream_t s) {
    if (dev < 0 || dev >= es_internal::kEsMaxDevices) return;
    auto& tbl = nc_router_cublas_table();
    {
        std::lock_guard<std::mutex> lock(tbl.mu);
        NcRouterCublasState* base = tbl.st + dev * es_internal::kEsMaxStreams;
        for (int i = 0; i < es_internal::kEsMaxStreams; ++i) {
            if (!base[i].valid || base[i].stream != s) continue;
            std::lock_guard<std::mutex> slock(base[i].mu);
            base[i].logits_pinned_by_graph = false;
        }
    }
    bool should_drain = false;
    {
        std::lock_guard<std::mutex> rlock(tbl.retired_mu);
        should_drain = (tbl.retired[dev] != nullptr);
    }
    if (should_drain && es_internal::es_dev_active_captured_graphs(dev) == 0) {
        (void)es_internal::es_drain_retired_bufs_device_wide(tbl.retired, tbl.retired_mu, dev);
    }
}

static void nc_router_cublas_on_release(int cur_dev, cudaStream_t s) {
    int32_t act[es_internal::kEsMaxDevices] = {};
    for (int dev = 0; dev < es_internal::kEsMaxDevices; ++dev) {
        if (s != nullptr && cur_dev >= 0 && dev != cur_dev) continue;
        act[dev] = es_internal::es_dev_active_captured_graphs(dev);
    }
    struct PendingFree {
        int dev;
        void* ptr;
    };
    cublasHandle_t to_destroy[es_internal::kEsMaxDevices * es_internal::kEsMaxStreams];
    PendingFree to_free[es_internal::kEsMaxDevices * es_internal::kEsMaxStreams];
    int n_destroy = 0;
    int n_free = 0;
    bool drain_dev[es_internal::kEsMaxDevices] = {};
    {
        auto& tbl = nc_router_cublas_table();
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int dev = 0; dev < es_internal::kEsMaxDevices; ++dev) {
            if (s != nullptr && cur_dev >= 0 && dev != cur_dev) continue;
            bool touched = false;
            bool released_pinned = false;
            bool any_pinned_left = false;
            NcRouterCublasState* base = tbl.st + dev * es_internal::kEsMaxStreams;
            for (int i = 0; i < es_internal::kEsMaxStreams; ++i) {
                if (!base[i].valid) continue;
                std::lock_guard<std::mutex> slock(base[i].mu);
                if (base[i].stream != s) {
                    if (base[i].logits_pinned_by_graph) any_pinned_left = true;
                    continue;
                }
                touched = true;
                if (base[i].logits_pinned_by_graph || act[dev] > 0) {
                    released_pinned = true;
                    if (base[i].logits_buf) {
                        fprintf(stderr,
                                "release_nc_ops_stream: skipping graph-pinned logits_buf on dev=%d\n",
                                dev);
                    }
                    continue;
                }
                if (base[i].handle && n_destroy < es_internal::kEsMaxDevices * es_internal::kEsMaxStreams) {
                    to_destroy[n_destroy++] = base[i].handle;
                }
                if (base[i].logits_buf && n_free < es_internal::kEsMaxDevices * es_internal::kEsMaxStreams) {
                    to_free[n_free++] = {dev, base[i].logits_buf};
                }
                base[i].handle = nullptr;
                base[i].logits_buf = nullptr;
                base[i].logits_cap = 0;
                base[i].logits_pinned_by_graph = false;
                base[i].stream = nullptr;
                base[i].valid = false;
            }
            if (touched && !released_pinned && !any_pinned_left && act[dev] == 0) {
                std::lock_guard<std::mutex> rlock(tbl.retired_mu);
                if (tbl.retired[dev] != nullptr) drain_dev[dev] = true;
            }
        }
    }
    for (int i = 0; i < n_destroy; ++i) cublasDestroy(to_destroy[i]);
    for (int i = 0; i < n_free; ++i) es_internal::es_free_buf_on_dev(to_free[i].dev, to_free[i].ptr);
    auto& tbl = nc_router_cublas_table();
    for (int dev = 0; dev < es_internal::kEsMaxDevices; ++dev) {
        if (drain_dev[dev]) {
            (void)es_internal::es_drain_retired_bufs_device_wide(tbl.retired, tbl.retired_mu, dev);
        }
    }
}

static NcRouterCublasState* nc_router_cublas_state_stream(cudaStream_t stream) {
    int dev = 0;
    if (!es_internal::es_pin_cur_device(dev)) return nullptr;
    es_internal::es_register_stream_graph_unpin_cb(&nc_router_cublas_on_unpin);
    es_internal::es_register_stream_release_cb(&nc_router_cublas_on_release);
    auto& tbl = nc_router_cublas_table();
    std::lock_guard<std::mutex> lock(tbl.mu);
    NcRouterCublasState* base = tbl.st + dev * es_internal::kEsMaxStreams;
    int free_idx = -1;
    for (int i = 0; i < es_internal::kEsMaxStreams; ++i) {
        if (base[i].valid && base[i].stream == stream) return &base[i];
        if (!base[i].valid && free_idx < 0) free_idx = i;
    }
    if (free_idx < 0) return nullptr;
    base[free_idx].valid = true;
    base[free_idx].stream = stream;
    return &base[free_idx];
}

__device__ __forceinline__ float nc_router_sigmoid_stable_f32(float x) {
    if (x >= 0.0f) {
        const float z = expf(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = expf(x);
    return z / (1.0f + z);
}

__device__ __forceinline__ float nc_router_logit_key(float x) {
    if (isnan(x)) return x;
    // Clamp at exact IEEE-754 FP32 sigmoid saturation plateaus so raw-logit
    // tie-breaking matches post-sigmoid tie-breaking (lowest index wins).
    return fminf(fmaxf(x, -103.972077f), 16.635532f);
}

__device__ __forceinline__ bool nc_router_better(
    float cand_val, int32_t cand_idx, float best_val, int32_t best_idx)
{
    if (cand_idx < 0) return false;
    if (best_idx < 0) return true;
    const bool c_nan = isnan(cand_val);
    const bool b_nan = isnan(best_val);
    if (c_nan != b_nan) return !c_nan;
    if (c_nan) return cand_idx < best_idx;
    return (cand_val > best_val) || (cand_val == best_val && cand_idx < best_idx);
}

__device__ __forceinline__ void nc_router_block_topk(
    const float* sh_p,
    float* sh_keys,
    float* sh_warp_val,
    int32_t* sh_warp_idx,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int32_t row,
    int32_t num_experts,
    int32_t top_k,
    float routed_scale,
    bool defer_sigmoid)
{
    int32_t tid = (int32_t)threadIdx.x;
    int32_t lane = tid & 31;
    int32_t warp_id = tid >> 5;
    int32_t num_warps = (int32_t)(blockDim.x >> 5);
    int64_t out_base = (int64_t)row * top_k;
    float sum_p = 0.0f;
    int32_t picked = 0;
    for (int32_t k = 0; k < top_k; ++k) {
        float best_val = -FLT_MAX;
        int32_t best_idx = -1;
        for (int32_t e = tid; e < num_experts; e += (int32_t)blockDim.x) {
            float v = sh_keys[e];
            if (nc_router_better(v, e, best_val, best_idx)) {
                best_val = v;
                best_idx = e;
            }
        }
        for (int m = 16; m > 0; m >>= 1) {
            float other_val = __shfl_xor_sync(0xFFFFFFFFu, best_val, m);
            int32_t other_idx = __shfl_xor_sync(0xFFFFFFFFu, best_idx, m);
            if (nc_router_better(other_val, other_idx, best_val, best_idx)) {
                best_val = other_val;
                best_idx = other_idx;
            }
        }
        if (lane == 0) {
            sh_warp_val[warp_id] = best_val;
            sh_warp_idx[warp_id] = best_idx;
        }
        __syncthreads();
        if (warp_id == 0) {
            float w_val = (lane < num_warps) ? sh_warp_val[lane] : -FLT_MAX;
            int32_t w_idx = (lane < num_warps) ? sh_warp_idx[lane] : -1;
            for (int m = 16; m > 0; m >>= 1) {
                float other_val = __shfl_xor_sync(0xFFFFFFFFu, w_val, m);
                int32_t other_idx = __shfl_xor_sync(0xFFFFFFFFu, w_idx, m);
                if (nc_router_better(other_val, other_idx, w_val, w_idx)) {
                    w_val = other_val;
                    w_idx = other_idx;
                }
            }
            if (lane == 0) {
                if (w_idx >= 0) {
                    float raw_sel = sh_p[w_idx];
                    float p_sel = defer_sigmoid ? nc_router_sigmoid_stable_f32(raw_sel) : raw_sel;
                    sh_keys[w_idx] = -FLT_MAX;
                    out_ids[out_base + k] = w_idx;
                    out_weights[out_base + k] = p_sel;
                    sum_p += p_sel;
                    ++picked;
                } else {
                    out_ids[out_base + k] = 0;
                    out_weights[out_base + k] = 0.0f;
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0 && picked > 0) {
        float inv_sum = routed_scale / (sum_p + 1e-20f);
        for (int32_t k = 0; k < top_k; ++k) {
            out_weights[out_base + k] *= inv_sum;
        }
    }
}

__global__ void nc_router_scores_f32_kernel(
    const half* __restrict__ x,
    const half* __restrict__ gate,
    const float* __restrict__ router_biases,
    float* __restrict__ router_p,
    float* __restrict__ router_keys,
    int32_t hidden_dim,
    int32_t num_experts)
{
    es_internal::es_pdl_wait();
    int32_t warp_in_block = (int32_t)(threadIdx.x >> 5);
    int32_t lane = (int32_t)(threadIdx.x & 31);
    int32_t e = (int32_t)(blockIdx.x * 4 + warp_in_block);
    int32_t row = (int32_t)blockIdx.y;
    if (e < num_experts) {
        const half* x_row = x + (int64_t)row * hidden_dim;
        const half* g_row = gate + (int64_t)e * hidden_dim;
        float acc = nc_dot_f16_warp(x_row, g_row, hidden_dim, lane);
        if (lane == 0) {
            int32_t idx = row * num_experts + e;
            if (router_biases == nullptr) {
                router_p[idx] = acc;
                router_keys[idx] = nc_router_logit_key(acc);
            } else {
                float p = nc_router_sigmoid_stable_f32(acc);
                router_p[idx] = p;
                router_keys[idx] = p + router_biases[e];
            }
        }
    }
    es_internal::es_pdl_trigger();
}

__global__ void nc_router_topk_only_f32_kernel(
    const float* __restrict__ router_p,
    const float* __restrict__ router_keys,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int32_t num_experts,
    int32_t top_k,
    float routed_scale,
    int32_t defer_sigmoid)
{
    extern __shared__ __align__(16) float smem[];
    __shared__ float sh_warp_val[32];
    __shared__ int32_t sh_warp_idx[32];
    float* sh_p = smem;
    float* sh_keys = smem + num_experts;
    es_internal::es_pdl_wait();

    int32_t row = (int32_t)blockIdx.x;
    int32_t tid = (int32_t)threadIdx.x;
    int32_t base = row * num_experts;

    const float* src_p = router_p + base;
    const float* src_keys = router_keys + base;
    const bool vec4_ok = ((num_experts & 3) == 0) &&
                         (((uintptr_t)src_p & 15u) == 0u) &&
                         (((uintptr_t)src_keys & 15u) == 0u);
    if (vec4_ok) {
        int32_t n4 = num_experts >> 2;
        const float4* src_p4 = reinterpret_cast<const float4*>(src_p);
        const float4* src_k4 = reinterpret_cast<const float4*>(src_keys);
        float4* sh_p4 = reinterpret_cast<float4*>(sh_p);
        float4* sh_k4 = reinterpret_cast<float4*>(sh_keys);
        for (int32_t i = tid; i < n4; i += (int32_t)blockDim.x) {
            sh_p4[i] = src_p4[i];
            sh_k4[i] = src_k4[i];
        }
    } else {
        for (int32_t e = tid; e < num_experts; e += (int32_t)blockDim.x) {
            sh_p[e] = src_p[e];
            sh_keys[e] = src_keys[e];
        }
    }
    __syncthreads();

    nc_router_block_topk(
        sh_p, sh_keys, sh_warp_val, sh_warp_idx,
        out_ids, out_weights, row, num_experts, top_k, routed_scale,
        defer_sigmoid != 0);
    es_internal::es_pdl_trigger();
}

__global__ void nc_router_logits_sigmoid_topk_f32_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ router_biases,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int32_t num_experts,
    int32_t top_k,
    float routed_scale)
{
    extern __shared__ __align__(16) float smem[];
    __shared__ float sh_warp_val[32];
    __shared__ int32_t sh_warp_idx[32];
    float* sh_p = smem;
    float* sh_keys = smem + num_experts;
    es_internal::es_pdl_wait();

    int32_t row = (int32_t)blockIdx.x;
    int32_t tid = (int32_t)threadIdx.x;
    int64_t base = (int64_t)row * num_experts;
    const float* logits_row = logits + base;
    const bool defer_sigmoid = (router_biases == nullptr);

    const bool vec4_ok = ((num_experts & 3) == 0) &&
                         (((uintptr_t)logits_row & 15u) == 0u) &&
                         (!router_biases || (((uintptr_t)router_biases & 15u) == 0u));
    if (vec4_ok) {
        int32_t n4 = num_experts >> 2;
        const float4* __restrict__ logits4 = reinterpret_cast<const float4*>(logits_row);
        const float4* __restrict__ bias4 = router_biases
            ? reinterpret_cast<const float4*>(router_biases) : nullptr;
        float4* sh_p4 = reinterpret_cast<float4*>(sh_p);
        float4* sh_k4 = reinterpret_cast<float4*>(sh_keys);
        for (int32_t i = tid; i < n4; i += (int32_t)blockDim.x) {
            float4 l = logits4[i];
            if (defer_sigmoid) {
                sh_p4[i] = l;
                sh_k4[i] = make_float4(
                    nc_router_logit_key(l.x), nc_router_logit_key(l.y),
                    nc_router_logit_key(l.z), nc_router_logit_key(l.w));
            } else {
                float4 b = bias4[i];
                float4 p;
                p.x = nc_router_sigmoid_stable_f32(l.x);
                p.y = nc_router_sigmoid_stable_f32(l.y);
                p.z = nc_router_sigmoid_stable_f32(l.z);
                p.w = nc_router_sigmoid_stable_f32(l.w);
                sh_p4[i] = p;
                sh_k4[i] = make_float4(p.x + b.x, p.y + b.y, p.z + b.z, p.w + b.w);
            }
        }
    } else {
        for (int32_t e = tid; e < num_experts; e += (int32_t)blockDim.x) {
            float l = logits_row[e];
            if (defer_sigmoid) {
                sh_p[e] = l;
                sh_keys[e] = nc_router_logit_key(l);
            } else {
                float p = nc_router_sigmoid_stable_f32(l);
                sh_p[e] = p;
                sh_keys[e] = p + router_biases[e];
            }
        }
    }
    __syncthreads();

    nc_router_block_topk(
        sh_p, sh_keys, sh_warp_val, sh_warp_idx,
        out_ids, out_weights, row, num_experts, top_k, routed_scale,
        defer_sigmoid);
    es_internal::es_pdl_trigger();
}

__global__ void nc_router_norm_sigmoid_topk_f32_kernel(
    const half* __restrict__ x,
    const half* __restrict__ gate,
    const float* __restrict__ router_biases,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k,
    float routed_scale)
{
    extern __shared__ float smem[];
    __shared__ float sh_warp_val[32];
    __shared__ int32_t sh_warp_idx[32];
    float* sh_p = smem;
    float* sh_keys = smem + num_experts;
    es_internal::es_pdl_wait();

    int32_t row = (int32_t)blockIdx.x;
    int32_t tid = (int32_t)threadIdx.x;
    int32_t lane = tid & 31;
    int32_t warp_id = tid >> 5;
    int32_t num_warps = (int32_t)(blockDim.x >> 5);
    const bool defer_sigmoid = (router_biases == nullptr);
    const half* x_row = x + (int64_t)row * hidden_dim;

    for (int32_t e = warp_id; e < num_experts; e += num_warps) {
        const half* g_row = gate + (int64_t)e * hidden_dim;
        float acc = nc_dot_f16_warp(x_row, g_row, hidden_dim, lane);
        if (lane == 0) {
            if (defer_sigmoid) {
                sh_p[e] = acc;
                sh_keys[e] = nc_router_logit_key(acc);
            } else {
                float p = nc_router_sigmoid_stable_f32(acc);
                sh_p[e] = p;
                sh_keys[e] = p + router_biases[e];
            }
        }
    }
    __syncthreads();

    nc_router_block_topk(
        sh_p, sh_keys, sh_warp_val, sh_warp_idx,
        out_ids, out_weights, row, num_experts, top_k, routed_scale,
        defer_sigmoid);
    es_internal::es_pdl_trigger();
}

__global__ void nc_layernorm_bias_f16_kernel(
    const half* x,
    const half* __restrict__ weight,
    const half* __restrict__ bias,
    half* out,
    int32_t hidden_dim,
    float eps)
{
    __shared__ float sh_warps[32];
    int32_t row = (int32_t)blockIdx.x;
    int32_t tid = (int32_t)threadIdx.x;
    int32_t stride = (int32_t)blockDim.x;
    int num_warps = (stride + 31) >> 5;
    int64_t row_off = (int64_t)row * hidden_dim;
    const half* x_row = x + row_off;
    half* out_row = out + row_off;
    es_internal::es_pdl_wait();

    float sum_x = 0.0f;
    for (int32_t h = tid; h < hidden_dim; h += stride) {
        sum_x += __half2float(x_row[h]);
    }
    float mean = nc_block_sum(sum_x, sh_warps, num_warps) / (float)hidden_dim;

    float sum_sq = 0.0f;
    for (int32_t h = tid; h < hidden_dim; h += stride) {
        float d = __half2float(x_row[h]) - mean;
        sum_sq += d * d;
    }
    float inv_std = rsqrtf(nc_block_sum(sum_sq, sh_warps, num_warps) / (float)hidden_dim + eps);

    for (int32_t h = tid; h < hidden_dim; h += stride) {
        float y = (__half2float(x_row[h]) - mean) * inv_std * __half2float(weight[h]);
        if (bias != nullptr) {
            y += __half2float(bias[h]);
        }
        out_row[h] = __float2half_rn(y);
    }
    es_internal::es_pdl_trigger();
}

__global__ void nc_embed_lookup_int8_w32_f16_kernel(
    const int32_t* __restrict__ token_ids,
    const int8_t* __restrict__ weight_i8,
    const half* __restrict__ scales_f16,
    half* __restrict__ out_f16,
    int32_t hidden_dim,
    int32_t vocab_size)
{
    es_internal::es_pdl_wait();
    int32_t r = (int32_t)blockIdx.x;
    int32_t d = (int32_t)(blockIdx.y * blockDim.x + threadIdx.x);
    if (d < hidden_dim) {
        int32_t tid = token_ids[r];
        int64_t out_idx = (int64_t)r * hidden_dim + d;
        if (tid < 0 || tid >= vocab_size) {
            out_f16[out_idx] = __float2half_rn(0.0f);
        } else {
            int32_t groups = hidden_dim >> 5;
            float w = (float)weight_i8[(int64_t)tid * hidden_dim + d];
            float s = __half2float(scales_f16[(int64_t)tid * groups + (d >> 5)]);
            out_f16[out_idx] = __float2half_rn(w * s);
        }
    }
    es_internal::es_pdl_trigger();
}

__global__ void nc_gemv_int8_w32_f16_kernel(
    const half* __restrict__ x_f16,
    const int8_t* __restrict__ weight_i8,
    const half* __restrict__ scales_f16,
    half* __restrict__ y_f16,
    int32_t k_dim,
    int32_t n_dim)
{
    es_internal::es_pdl_wait();
    int32_t warp_in_block = (int32_t)(threadIdx.x >> 5);
    int32_t lane = (int32_t)(threadIdx.x & 31);
    int32_t r = (int32_t)blockIdx.x;
    int32_t n = (int32_t)(blockIdx.y * 4 + warp_in_block);
    if (n < n_dim) {
        int32_t num_groups = k_dim >> 5;
        const half* x_row = x_f16 + (int64_t)r * k_dim;
        const int8_t* w_row = weight_i8 + (int64_t)n * k_dim;
        const half* s_row = scales_f16 + (int64_t)n * num_groups;

        float acc = 0.0f;
        int32_t g = 0;
        const int32_t sub_g = lane >> 3;
        const int32_t lane4 = lane << 2;
        const bool vec_ok =
            (((uintptr_t)w_row & 3u) == 0u) &&
            (((uintptr_t)x_row & 7u) == 0u);
        if (vec_ok) {
            for (; g + 3 < num_groups; g += 4) {
                int32_t k_off = (g << 5) + lane4;
                uint32_t w4 = __ldcs(reinterpret_cast<const uint32_t*>(w_row + k_off));
                uint2 x4 = __ldg(reinterpret_cast<const uint2*>(x_row + k_off));
                float s = __half2float(__ldg(s_row + g + sub_g));

                float w0 = (float)(int8_t)(w4 & 0xffu);
                float w1 = (float)(int8_t)((w4 >> 8) & 0xffu);
                float w2 = (float)(int8_t)((w4 >> 16) & 0xffu);
                float w3 = (float)(int8_t)((w4 >> 24) & 0xffu);

                float2 xf01 = __half22float2(*reinterpret_cast<const half2*>(&x4.x));
                float2 xf23 = __half22float2(*reinterpret_cast<const half2*>(&x4.y));
                float dot4 = xf01.x * w0 + xf01.y * w1 + xf23.x * w2 + xf23.y * w3;
                acc = fmaf(dot4, s, acc);
            }
        }
        for (; g < num_groups; ++g) {
            int32_t k = (g << 5) + lane;
            float s = __half2float(__ldg(s_row + g));
            float xv = __half2float(__ldg(x_row + k));
            float wv = (float)__ldcs(w_row + k);
            acc = fmaf(xv, wv * s, acc);
        }
        for (int m = 16; m > 0; m >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
        }
        if (lane == 0) {
            y_f16[(int64_t)r * n_dim + n] = __float2half_rn(acc);
        }
    }
    es_internal::es_pdl_trigger();
}

}  // namespace

extern "C" {

es_status_t es_nc_router_norm_sigmoid_topk_f32(
    const void* x_f16,
    const void* gate_f16,
    const float* router_biases_f32,
    int32_t* out_ids,
    float* out_weights,
    int32_t rows,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k,
    float routed_scale,
    es_stream_t stream)
{
    if (!x_f16 || !gate_f16 || !out_ids || !out_weights ||
        rows <= 0 || hidden_dim <= 0 || num_experts <= 0 ||
        top_k <= 0 || top_k > num_experts) {
        return ES_ERR_INVALID_ARG;
    }
    if ((int64_t)num_experts > (int64_t)(0x7fffffff / 8)) {
        return ES_ERR_INVALID_ARG;
    }
    size_t smem_bytes = (size_t)num_experts * 2u * sizeof(float);
    cudaStream_t cu_stream = (cudaStream_t)stream;
    if (rows <= kNcRouterMaxRows && num_experts >= 64 && num_experts <= kNcRouterMaxExperts) {
        float* router_p = nullptr;
        float* router_keys = nullptr;
        if (nc_get_router_ptrs(cu_stream, &router_p, &router_keys)) {
            dim3 score_block(128);
            dim3 score_grid((uint32_t)((num_experts + 3) / 4), (uint32_t)rows);
            cudaError_t s_err = es_internal::launch_kernel_pdl(
                nc_router_scores_f32_kernel,
                score_grid, score_block, 0, cu_stream,
                (const half*)x_f16,
                (const half*)gate_f16,
                router_biases_f32,
                router_p,
                router_keys,
                hidden_dim,
                num_experts);
            if (s_err != cudaSuccess) {
                return ES_ERR_CUDA;
            }
            cudaError_t t_err = es_internal::launch_kernel_pdl(
                nc_router_topk_only_f32_kernel,
                dim3((uint32_t)rows), dim3(128u), smem_bytes, cu_stream,
                router_p,
                router_keys,
                out_ids,
                out_weights,
                num_experts,
                top_k,
                routed_scale,
                (router_biases_f32 == nullptr) ? 1 : 0);
            return (t_err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
        }
    }
    if (rows >= 16 && num_experts >= 64 && num_experts <= kNcRouterMaxExperts &&
        !nc_stream_is_capturing(cu_stream)) {
        NcRouterCublasState* st_ptr = nc_router_cublas_state_stream(cu_stream);
        if (st_ptr != nullptr) {
        NcRouterCublasState& st = *st_ptr;
        std::lock_guard<std::mutex> lock(st.mu);
        if (!st.handle) {
            if (cublasCreate(&st.handle) != CUBLAS_STATUS_SUCCESS) {
                st.handle = nullptr;
            } else {
                cublasSetMathMode(st.handle, CUBLAS_DEFAULT_MATH);
            }
        }
        const bool capturing = nc_stream_is_capturing(cu_stream);
        size_t need = (size_t)rows * (size_t)num_experts;
        if (st.handle && need <= SIZE_MAX / sizeof(float) && need > st.logits_cap && !capturing) {
            float* new_buf = nullptr;
            if (cudaMalloc(&new_buf, need * sizeof(float)) == cudaSuccess) {
                if (st.logits_buf) {
                    if (cudaDeviceSynchronize() == cudaSuccess) {
                        int dev_cur = -1;
                        const bool dev_ok = es_internal::es_pin_cur_device(dev_cur);
                        const bool must_retire = st.logits_pinned_by_graph || !dev_ok ||
                                                 es_internal::es_dev_active_captured_graphs(dev_cur) > 0;
                        if (must_retire && dev_ok) {
                            auto& tbl = nc_router_cublas_table();
                            std::lock_guard<std::mutex> rlock(tbl.retired_mu);
                            tbl.retired[dev_cur] = new es_internal::EsRetiredBuf{st.logits_buf, tbl.retired[dev_cur]};
                        } else if (!must_retire) {
                            (void)cudaFree(st.logits_buf);
                        } else {
                            // dev_ok is false: keep device-indexed retired list untouched; leak loudly rather than UAF.
                            fprintf(stderr, "nc_ops: cannot determine device to retire logits_buf safely\n");
                        }
                        st.logits_pinned_by_graph = false;
                        st.logits_buf = new_buf;
                        st.logits_cap = need;
                    } else {
                        (void)cudaGetLastError();
                        (void)cudaFree(new_buf);
                    }
                } else {
                    st.logits_buf = new_buf;
                    st.logits_cap = need;
                }
            } else {
                (void)cudaGetLastError();
            }
        }
        if (st.handle && st.logits_buf && st.logits_cap >= need &&
            cublasSetStream(st.handle, cu_stream) == CUBLAS_STATUS_SUCCESS) {
            if (capturing) {
                st.logits_pinned_by_graph = true;
            }
            const float alpha = 1.0f;
            const float beta = 0.0f;
            cublasStatus_t cst = cublasGemmEx(
                st.handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                num_experts,
                rows,
                hidden_dim,
                &alpha,
                gate_f16,
                CUDA_R_16F,
                hidden_dim,
                x_f16,
                CUDA_R_16F,
                hidden_dim,
                &beta,
                st.logits_buf,
                CUDA_R_32F,
                num_experts,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (cst == CUBLAS_STATUS_SUCCESS) {
                cudaError_t l_err = es_internal::launch_kernel_pdl(
                    nc_router_logits_sigmoid_topk_f32_kernel,
                    dim3((uint32_t)rows), dim3(128u), smem_bytes, cu_stream,
                    st.logits_buf,
                    router_biases_f32,
                    out_ids,
                    out_weights,
                    num_experts,
                    top_k,
                    routed_scale);
                return (l_err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
            }
        }
        }
    }
    if (smem_bytes > 49152u) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
            return ES_ERR_CUDA;
        }
        static std::mutex s_smem_mu;
        static size_t s_max_smem[16] = {};
        std::lock_guard<std::mutex> lock(s_smem_mu);
        if (smem_bytes > s_max_smem[dev]) {
            int max_optin = 0;
            if (cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
                smem_bytes > (size_t)max_optin) {
                (void)cudaGetLastError();
                return ES_ERR_INVALID_ARG;
            }
            if (cudaFuncSetAttribute(
                    nc_router_norm_sigmoid_topk_f32_kernel,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    (int)smem_bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                return ES_ERR_INVALID_ARG;
            }
            s_max_smem[dev] = smem_bytes;
        }
    }
    cudaError_t r_err = es_internal::launch_kernel_pdl(
        nc_router_norm_sigmoid_topk_f32_kernel,
        dim3((uint32_t)rows), dim3(256u), smem_bytes, cu_stream,
        (const half*)x_f16,
        (const half*)gate_f16,
        router_biases_f32,
        out_ids,
        out_weights,
        hidden_dim,
        num_experts,
        top_k,
        routed_scale);
    return (r_err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_nc_layernorm_bias_f16(
    const void* x_f16,
    const void* weight_f16,
    const void* bias_f16,
    void* out_f16,
    int32_t rows,
    int32_t hidden_dim,
    float eps,
    es_stream_t stream)
{
    if (!x_f16 || !weight_f16 || !out_f16 || rows <= 0 || hidden_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    cudaError_t err = es_internal::launch_kernel_pdl(
        nc_layernorm_bias_f16_kernel,
        dim3((uint32_t)rows), dim3(256u), 0, (cudaStream_t)stream,
        (const half*)x_f16,
        (const half*)weight_f16,
        (const half*)bias_f16,
        (half*)out_f16,
        hidden_dim,
        eps);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_nc_embed_lookup_int8_w32_f16(
    const int32_t* token_ids,
    const int8_t* weight_i8,
    const void* scales_f16,
    void* out_f16,
    int32_t rows,
    int32_t hidden_dim,
    int32_t vocab_size,
    es_stream_t stream)
{
    if (!token_ids || !weight_i8 || !scales_f16 || !out_f16 ||
        rows <= 0 || hidden_dim <= 0 || (hidden_dim & 31) != 0 || vocab_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    int32_t grid_y = (hidden_dim + 255) / 256;
    if (grid_y > 65535) {
        return ES_ERR_INVALID_ARG;
    }
    dim3 block(256);
    dim3 grid((uint32_t)rows, (uint32_t)grid_y);
    cudaError_t err = es_internal::launch_kernel_pdl(
        nc_embed_lookup_int8_w32_f16_kernel,
        grid, block, 0, (cudaStream_t)stream,
        token_ids,
        weight_i8,
        (const half*)scales_f16,
        (half*)out_f16,
        hidden_dim,
        vocab_size);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_nc_gemv_int8_w32_f16(
    const void* x_f16,
    const int8_t* weight_i8,
    const void* scales_f16,
    void* y_f16,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    es_stream_t stream)
{
    if (!x_f16 || !weight_i8 || !scales_f16 || !y_f16 ||
        rows <= 0 || k_dim <= 0 || (k_dim & 31) != 0 || n_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    int32_t grid_y = (n_dim + 3) / 4;
    if (grid_y > 65535) {
        return ES_ERR_INVALID_ARG;
    }
    dim3 block(128);
    dim3 grid((uint32_t)rows, (uint32_t)grid_y);
    cudaError_t err = es_internal::launch_kernel_pdl(
        nc_gemv_int8_w32_f16_kernel,
        grid, block, 0, (cudaStream_t)stream,
        (const half*)x_f16,
        weight_i8,
        (const half*)scales_f16,
        (half*)y_f16,
        k_dim,
        n_dim);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"

namespace es_internal {

void release_nc_ops_stream(cudaStream_t s) {
    if (!s) return;
    int cur_dev = -1;
    const bool have_dev = es_internal::es_pin_cur_device(cur_dev);
    (void)cudaStreamSynchronize(s);
    nc_router_cublas_on_release(have_dev ? cur_dev : -1, s);
}

}  // namespace es_internal
