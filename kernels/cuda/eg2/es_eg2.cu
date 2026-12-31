// EmbeddingGemma-2 CUDA kernels:
//   - es_eg2_is_unified_memory: runtime integrated/unified memory probe (Jetson Orin sm_87)
//   - es_eg2_gemm_f32: FP32 linear projection Y = X @ W^T (cuBLAS SGEMM + float4 GEMV fallback)
//   - es_eg2_rmsnorm_f32: Gemma unit-offset (+1) RMSNorm (full-row or per-head, in-place safe)
//   - es_eg2_rmsnorm_res_scale_f32: fused post-RMSNorm + residual add + layer_scalar multiply
//   - es_eg2_rope_f32: in-place Neox RoPE for [seq_len, n_heads, head_dim]
//   - es_eg2_geglu_tanh_f32: tanh-approx GeGLU activation
//   - es_eg2_attn_bidir_f32: bidirectional GQA/MQA attention with optional sliding window
//   - es_eg2_mean_pool_l2_f32: masked mean-pool + linear projection (768x512) + L2 normalize
// Targets: sm_87, sm_89, sm_120 (pure FP32 + cuBLAS + standard CUDA math/shuffles).

#include "es_kernels/eg2.h"
#include "gemv/dense_nvfp4/gemv_common.cuh"
#include "common/es_stream_scratch.cuh"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <math.h>
#include <stdint.h>
#include <mutex>

namespace {

static constexpr int kEg2MaxStreams = es_internal::kEsMaxStreams;
struct Eg2CublasSlot {
    bool valid = false;
    bool pinned_by_graph = false;
    cudaStream_t stream = nullptr;
    std::mutex mu;
    cublasHandle_t handle = nullptr;
};
struct Eg2CublasDeferredHandle {
    int dev = -1;
    cublasHandle_t handle = nullptr;
};
struct Eg2CublasTable {
    std::mutex mu;
    Eg2CublasSlot slots[es_internal::kEsMaxDevices][kEg2MaxStreams] = {};
    Eg2CublasDeferredHandle deferred[es_internal::kEsMaxDevices * kEg2MaxStreams] = {};
    int deferred_count = 0;
};

// Intentionally leak-on-exit (no static destructor CUDA runtime calls) to avoid
// static-destruction-order crashes after CUDA driver shutdown; stream churn is
// reclaimed by eg2_cublas_on_release via es_register_stream_release_cb().
static Eg2CublasTable& eg2_cublas_table() {
    static Eg2CublasTable* tbl = new Eg2CublasTable();
    return *tbl;
}

static void eg2_cublas_destroy_handles(int target_dev, const cublasHandle_t* handles, int count) {
    for (int i = 0; i < count; ++i) {
        if (!handles[i]) continue;
        cublasStatus_t dst = cublasDestroy(handles[i]);
        if (dst != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "eg2_cublas: cublasDestroy failed on dev=%d status=%d\n",
                    target_dev, (int)dst);
        }
    }
}

static void eg2_cublas_drain_deferred(int dev) {
    if (dev < 0 || dev >= es_internal::kEsMaxDevices) return;
    if (es_internal::es_dev_active_captured_graphs(dev) > 0) return;
    auto& tbl = eg2_cublas_table();
    cublasHandle_t to_destroy[es_internal::kEsMaxDevices * kEg2MaxStreams];
    int n_destroy = 0;
    {
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int i = 0; i < tbl.deferred_count; ) {
            if (tbl.deferred[i].dev == dev) {
                to_destroy[n_destroy++] = tbl.deferred[i].handle;
                tbl.deferred[i] = tbl.deferred[--tbl.deferred_count];
                tbl.deferred[tbl.deferred_count] = {};
            } else {
                ++i;
            }
        }
    }
    if (n_destroy == 0) return;
    int prev_dev = -1;
    bool switched = false;
    if (cudaGetDevice(&prev_dev) != cudaSuccess) {
        fprintf(stderr, "eg2_cublas_drain_deferred: cudaGetDevice failed for dev=%d; deferring %d handle(s)\n",
                dev, n_destroy);
        (void)cudaGetLastError();
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int i = 0; i < n_destroy; ++i) {
            if (tbl.deferred_count < es_internal::kEsMaxDevices * kEg2MaxStreams) {
                tbl.deferred[tbl.deferred_count++] = {dev, to_destroy[i]};
            } else {
                fprintf(stderr, "eg2_cublas_drain_deferred: deferred table full on dev=%d\n", dev);
            }
        }
        return;
    }
    if (prev_dev != dev) {
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void)cudaGetLastError();
            std::lock_guard<std::mutex> lock(tbl.mu);
            for (int i = 0; i < n_destroy; ++i) {
                if (tbl.deferred_count < es_internal::kEsMaxDevices * kEg2MaxStreams) {
                    tbl.deferred[tbl.deferred_count++] = {dev, to_destroy[i]};
                } else {
                    fprintf(stderr, "eg2_cublas_drain_deferred: deferred table full on dev=%d\n", dev);
                }
            }
            return;
        }
        switched = true;
    }
    cudaError_t sync_err = cudaDeviceSynchronize();
    if (sync_err != cudaSuccess) {
        fprintf(stderr, "eg2_cublas_drain_deferred: cudaDeviceSynchronize failed on dev=%d: %s\n",
                dev, cudaGetErrorString(sync_err));
        (void)cudaGetLastError();
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int i = 0; i < n_destroy; ++i) {
            if (tbl.deferred_count < es_internal::kEsMaxDevices * kEg2MaxStreams) {
                tbl.deferred[tbl.deferred_count++] = {dev, to_destroy[i]};
            } else {
                fprintf(stderr, "eg2_cublas_drain_deferred: deferred table full on dev=%d\n", dev);
            }
        }
    } else {
        eg2_cublas_destroy_handles(dev, to_destroy, n_destroy);
    }
    if (switched) (void)cudaSetDevice(prev_dev);
}

static void eg2_cublas_on_unpin(int dev, cudaStream_t s) {
    if (dev < 0 || dev >= es_internal::kEsMaxDevices) return;
    auto& tbl = eg2_cublas_table();
    {
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int i = 0; i < kEg2MaxStreams; ++i) {
            Eg2CublasSlot& sl = tbl.slots[dev][i];
            if (!sl.valid || sl.stream != s) continue;
            std::lock_guard<std::mutex> slock(sl.mu);
            sl.pinned_by_graph = false;
        }
    }
    eg2_cublas_drain_deferred(dev);
}

static void eg2_cublas_on_release(int cur_dev, cudaStream_t s) {
    auto& tbl = eg2_cublas_table();
    int target_dev = -1;
    int other_match_devs = 0;
    {
        std::lock_guard<std::mutex> lock(tbl.mu);
        if (cur_dev >= 0 && cur_dev < es_internal::kEsMaxDevices) {
            for (int i = 0; i < kEg2MaxStreams; ++i) {
                if (tbl.slots[cur_dev][i].valid && tbl.slots[cur_dev][i].stream == s) {
                    target_dev = cur_dev;
                    break;
                }
            }
        }
        if (target_dev < 0) {
            for (int dev = 0; dev < es_internal::kEsMaxDevices; ++dev) {
                bool found = false;
                for (int i = 0; i < kEg2MaxStreams; ++i) {
                    if (tbl.slots[dev][i].valid && tbl.slots[dev][i].stream == s) {
                        found = true;
                        break;
                    }
                }
                if (found) {
                    if (target_dev < 0) target_dev = dev;
                    else ++other_match_devs;
                }
            }
        }
    }
    if (target_dev < 0) return;
    if (other_match_devs > 0) {
        fprintf(stderr,
                "eg2_cublas_on_release: WARN %d additional device(s) hold matching stream=%p; releasing dev=%d\n",
                other_match_devs, (void*)s, target_dev);
    }

    int prev_dev = cur_dev;
    bool switched = false;
    if (target_dev != cur_dev) {
        if (cudaSetDevice(target_dev) != cudaSuccess) {
            fprintf(stderr, "eg2_cublas_on_release: cudaSetDevice(%d) failed\n", target_dev);
            (void)cudaGetLastError();
            return;
        }
        switched = (prev_dev >= 0 && prev_dev < es_internal::kEsMaxDevices);
    }

    bool capturing = false;
    if (!es_internal::es_stream_capture_query(s, &capturing) || capturing) {
        if (switched) (void)cudaSetDevice(prev_dev);
        return;
    }

    const int32_t dev_active = es_internal::es_dev_active_captured_graphs(target_dev);
    cublasHandle_t to_destroy[kEg2MaxStreams];
    int n_destroy = 0;
    {
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int i = 0; i < kEg2MaxStreams; ++i) {
            Eg2CublasSlot& sl = tbl.slots[target_dev][i];
            if (!sl.valid || sl.stream != s) continue;
            std::lock_guard<std::mutex> slock(sl.mu);
            if (sl.pinned_by_graph) {
                fprintf(stderr,
                        "eg2_cublas_on_release: skipping slot=%d dev=%d (pinned_by_graph=true, dev_active=%d)\n",
                        i, target_dev, dev_active);
                continue;
            }
            if (sl.handle && n_destroy < kEg2MaxStreams) {
                to_destroy[n_destroy++] = sl.handle;
            }
            sl.handle = nullptr;
            sl.stream = nullptr;
            sl.pinned_by_graph = false;
            sl.valid = false;
        }
    }
    if (n_destroy == 0) {
        if (switched) (void)cudaSetDevice(prev_dev);
        return;
    }

    cudaError_t sync_err = cudaStreamSynchronize(s);
    if (sync_err != cudaSuccess) {
        fprintf(stderr,
                "eg2_cublas_on_release: cudaStreamSynchronize failed on dev=%d (%s); deferring %d handle(s)\n",
                target_dev, cudaGetErrorString(sync_err), n_destroy);
        (void)cudaGetLastError();
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int i = 0; i < n_destroy; ++i) {
            if (tbl.deferred_count < es_internal::kEsMaxDevices * kEg2MaxStreams) {
                tbl.deferred[tbl.deferred_count++] = {target_dev, to_destroy[i]};
            } else {
                fprintf(stderr, "eg2_cublas_on_release: deferred table full on dev=%d\n", target_dev);
            }
        }
        if (switched) (void)cudaSetDevice(prev_dev);
        return;
    }

    eg2_cublas_destroy_handles(target_dev, to_destroy, n_destroy);
    if (switched) (void)cudaSetDevice(prev_dev);
    if (dev_active == 0) {
        eg2_cublas_drain_deferred(target_dev);
    }
}

static bool ensure_eg2_cublas_callbacks_registered() {
    static std::atomic<bool> s_reg{false};
    if (s_reg.load(std::memory_order_acquire)) return true;
    const bool u = es_internal::es_register_stream_graph_unpin_cb(&eg2_cublas_on_unpin);
    const bool r = es_internal::es_register_stream_release_cb(&eg2_cublas_on_release);
    if (u && r) {
        s_reg.store(true, std::memory_order_release);
        return true;
    }
    fprintf(stderr, "eg2_cublas: callback registration failed (unpin=%d release=%d)\n",
            (int)u, (int)r);
    return false;
}

static Eg2CublasSlot* eg2_get_cublas_slot_locked(
    Eg2CublasTable& tbl, int dev, cudaStream_t stream, bool capturing) {
    if (dev < 0 || dev >= es_internal::kEsMaxDevices) return nullptr;
    int free_idx = -1;
    for (int i = 0; i < kEg2MaxStreams; ++i) {
        Eg2CublasSlot& sl = tbl.slots[dev][i];
        if (sl.valid && sl.stream == stream) {
            if (capturing) sl.pinned_by_graph = true;
            return &sl;
        }
        if (!sl.valid && free_idx < 0) {
            free_idx = i;
        }
    }
    if (capturing || free_idx < 0) {
        // Capturing or table full: fail-safe to nullptr so caller runs the stream-isolated GEMV fallback.
        return nullptr;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        return nullptr;
    }
    cublasStatus_t mst = cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    if (mst != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "eg2_get_cublas_slot_locked: cublasSetMathMode failed on dev=%d status=%d\n",
                dev, (int)mst);
    }
    cublasStatus_t sst = cublasSetStream(h, stream);
    if (sst != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "eg2_get_cublas_slot_locked: cublasSetStream failed on dev=%d status=%d\n",
                dev, (int)sst);
        cublasStatus_t dst = cublasDestroy(h);
        if (dst != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "eg2_get_cublas_slot_locked: cublasDestroy failed on dev=%d status=%d\n",
                    dev, (int)dst);
        }
        return nullptr;
    }
    Eg2CublasSlot& sl = tbl.slots[dev][free_idx];
    sl.valid = true;
    sl.pinned_by_graph = false;
    sl.stream = stream;
    sl.handle = h;
    return &sl;
}

// Warp-per-row FP32 GEMV/GEMM fallback (used for rows==1 or if cuBLAS is unavailable).
// Computes Y[rows, out_dim] = X[rows, in_dim] @ W[out_dim, in_dim]^T.
__global__ void eg2_gemv_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int rows,
    int in_dim,
    int out_dim) {
    const int out_row = blockIdx.x * blockDim.y + threadIdx.y;
    const int batch_row = blockIdx.y;
    if (out_row >= out_dim || batch_row >= rows) return;

    const int lane = threadIdx.x;
    const float* x_row = x + (size_t)batch_row * in_dim;
    const float* w_row = w + (size_t)out_row * in_dim;

    float acc = 0.0f;
    if (((in_dim & 3) == 0) && ((((uintptr_t)x_row | (uintptr_t)w_row) & 15u) == 0u)) {
        const int vec_n = in_dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        for (int i = lane; i < vec_n; i += 32) {
            float4 xv = x4[i];
            float4 wv = w4[i];
            acc += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
        }
    } else {
        for (int i = lane; i < in_dim; i += 32) {
            acc += x_row[i] * w_row[i];
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) {
        y[(size_t)batch_row * out_dim + out_row] = acc;
    }
}

__device__ __forceinline__ float eg2_block_sum_256(float val, float* warp_sums) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    if (lane == 0) {
        warp_sums[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? warp_sums[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1) {
            t += __shfl_down_sync(0xFFFFFFFFu, t, offset);
        }
        if (lane == 0) {
            warp_sums[0] = t;
        }
    }
    __syncthreads();
    return warp_sums[0];
}

// Gemma unit-offset (+1) RMSNorm on [rows, dim]. Safe when out == x (in-place).
__global__ void eg2_rmsnorm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int rows,
    int dim,
    float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;

    __shared__ float warp_sums[8];
    const float* x_row = x + (size_t)row * dim;
    float* o_row = out + (size_t)row * dim;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = x_row[d];
        sq += v * v;
    }
    float total_sq = eg2_block_sum_256(sq, warp_sums);
    float inv_rms = rsqrtf(total_sq / (float)dim + eps);

    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float scale = (w != nullptr) ? (1.0f + w[d]) : 1.0f;
        o_row[d] = x_row[d] * inv_rms * scale;
    }
}

// Fused post-RMSNorm + residual add + layer_scalar multiply:
// residual[r, d] = (residual[r, d] + rmsnorm(x[r, :], w, eps)[d]) * layer_scale.
__global__ void eg2_rmsnorm_res_scale_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ residual,
    int rows,
    int dim,
    float eps,
    float layer_scale) {
    const int row = blockIdx.x;
    if (row >= rows) return;

    __shared__ float warp_sums[8];
    const float* x_row = x + (size_t)row * dim;
    float* r_row = residual + (size_t)row * dim;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = x_row[d];
        sq += v * v;
    }
    float total_sq = eg2_block_sum_256(sq, warp_sums);
    float inv_rms = rsqrtf(total_sq / (float)dim + eps);

    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float w_scale = (w != nullptr) ? (1.0f + w[d]) : 1.0f;
        float normed = x_row[d] * inv_rms * w_scale;
        r_row[d] = (r_row[d] + normed) * layer_scale;
    }
}

// In-place Neox RoPE on vec[seq_len, n_heads, head_dim].
__global__ void eg2_rope_f32_kernel(
    float* __restrict__ vec,
    int seq_len,
    int n_heads,
    int head_dim,
    float theta) {
    const int pos = blockIdx.x;
    const int head = blockIdx.y;
    if (pos >= seq_len || head >= n_heads) return;

    const int half = head_dim >> 1;
    const float inv_head_dim = 1.0f / (float)head_dim;
    const float pos_f = (float)pos;
    float* row = vec + ((size_t)pos * n_heads + head) * head_dim;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float freq = 1.0f / powf(theta, (float)(2 * i) * inv_head_dim);
        float ang = pos_f * freq;
        float sin_v, cos_v;
        __sincosf(ang, &sin_v, &cos_v);
        float x0 = row[i];
        float x1 = row[i + half];
        row[i] = x0 * cos_v - x1 * sin_v;
        row[i + half] = x0 * sin_v + x1 * cos_v;
    }
}

__device__ __forceinline__ float gelu_tanh_approx(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f; // sqrt(2 / pi)
    constexpr float kCoeff = 0.044715f;
    float x3 = x * x * x;
    float inner = kSqrt2OverPi * (x + kCoeff * x3);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__global__ void eg2_geglu_tanh_f32_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = gelu_tanh_approx(gate[idx]) * up[idx];
    }
}

// One block per (q_pos, q_head). Supports GQA/MQA (n_heads >= n_kv_heads),
// non-causal bidirectional attention, optional symmetric sliding window
// (window_size > 0 => |q_pos - k_pos| <= window_size), and optional mask (1=valid, 0=pad).
__global__ void eg2_attn_bidir_f32_kernel(
    const float* __restrict__ Q,          // [seq_len, n_heads, head_dim]
    const float* __restrict__ K,          // [seq_len, n_kv_heads, head_dim]
    const float* __restrict__ V,          // [seq_len, n_kv_heads, head_dim]
    const uint8_t* __restrict__ mask,     // [seq_len] or nullptr
    float* __restrict__ O,                // [seq_len, n_heads, head_dim]
    int seq_len,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int window_size,
    float scale) {
    const int q_pos = blockIdx.x;
    const int q_head = blockIdx.y;
    if (q_pos >= seq_len || q_head >= n_heads) {
        return;
    }
    const int kv_group = (n_kv_heads > 0) ? (n_heads / n_kv_heads) : 1;
    const int kv_head = (kv_group > 0) ? (q_head / kv_group) : 0;

    const float* q_vec = Q + ((size_t)q_pos * n_heads + q_head) * head_dim;
    float* o_vec = O + ((size_t)q_pos * n_heads + q_head) * head_dim;

    // If this query position is masked out, zero output and return.
    if (mask != nullptr && mask[q_pos] == 0) {
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            o_vec[d] = 0.0f;
        }
        return;
    }

    int k_start = 0;
    int k_end = seq_len;
    if (window_size > 0) {
        int lo = q_pos - window_size;
        int hi = q_pos + window_size + 1;
        if (lo > k_start) k_start = lo;
        if (hi < k_end) k_end = hi;
    }

    extern __shared__ float smem[];
    // smem[0 .. blockDim.x - 1] for block reduction.
    float* red = smem;

    // Online softmax across k_pos in [k_start, k_end).
    // Each thread accumulates its own subset of head_dim coordinates.
    // Max head_dim for EG2 is 512; with blockDim.x = 128, each thread holds at most 4 floats.
    float acc[8];
    const int max_local = 8;
    for (int i = 0; i < max_local; ++i) {
        acc[i] = 0.0f;
    }

    float m_prev = -1e30f;
    float l_prev = 0.0f;

    for (int k_pos = k_start; k_pos < k_end; ++k_pos) {
        if (mask != nullptr && mask[k_pos] == 0) {
            continue;
        }
        const float* k_vec = K + ((size_t)k_pos * n_kv_heads + kv_head) * head_dim;
        const float* v_vec = V + ((size_t)k_pos * n_kv_heads + kv_head) * head_dim;

        float partial = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            partial += q_vec[d] * k_vec[d];
        }
        red[threadIdx.x] = partial;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                red[threadIdx.x] += red[threadIdx.x + stride];
            }
            __syncthreads();
        }
        float score = red[0] * scale;
        __syncthreads();

        float m_new = (l_prev > 0.0f) ? fmaxf(m_prev, score) : score;
        float alpha = (l_prev > 0.0f) ? expf(m_prev - m_new) : 0.0f;
        float p = expf(score - m_new);
        float l_new = l_prev * alpha + p;

        int local_idx = 0;
        for (int d = threadIdx.x; d < head_dim && local_idx < max_local; d += blockDim.x, ++local_idx) {
            acc[local_idx] = acc[local_idx] * alpha + p * v_vec[d];
        }
        m_prev = m_new;
        l_prev = l_new;
    }

    float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    int local_idx = 0;
    for (int d = threadIdx.x; d < head_dim && local_idx < max_local; d += blockDim.x, ++local_idx) {
        o_vec[d] = acc[local_idx] * inv_l;
    }
}

// Single-block masked mean-pool over [seq_len, hidden_dim] -> linear projection
// [out_dim, hidden_dim] (e.g. 768x512) -> L2 normalize -> out [out_dim].
__global__ void eg2_mean_pool_l2_f32_kernel(
    const float* __restrict__ hidden,     // [seq_len, hidden_dim]
    const uint8_t* __restrict__ mask,     // [seq_len] or nullptr
    const float* __restrict__ proj_w,     // [out_dim, hidden_dim] or nullptr (identity when out_dim == hidden_dim)
    float* __restrict__ out,              // [out_dim]
    int seq_len,
    int hidden_dim,
    int out_dim) {
    extern __shared__ float smem[];
    // smem[0 .. hidden_dim - 1] = pooled hidden vector
    // smem[hidden_dim .. hidden_dim + blockDim.x - 1] = L2 norm reduction buffer
    float* pooled = smem;
    float* red = smem + hidden_dim;

    // Count valid tokens.
    int valid_cnt = 0;
    if (mask == nullptr) {
        valid_cnt = seq_len;
    } else {
        for (int t = 0; t < seq_len; ++t) {
            if (mask[t] != 0) valid_cnt++;
        }
    }
    float inv_cnt = (valid_cnt > 0) ? (1.0f / (float)valid_cnt) : 0.0f;

    // Masked mean pool into shared memory.
    for (int h = threadIdx.x; h < hidden_dim; h += blockDim.x) {
        float sum = 0.0f;
        for (int t = 0; t < seq_len; ++t) {
            if (mask == nullptr || mask[t] != 0) {
                sum += hidden[(size_t)t * hidden_dim + h];
            }
        }
        pooled[h] = sum * inv_cnt;
    }
    __syncthreads();

    // Coalesced warp-per-row linear projection [out_dim, hidden_dim] (or copy if proj_w == nullptr)
    // and accumulate L2 norm.
    float local_sq = 0.0f;
    if (proj_w != nullptr) {
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int num_warps = blockDim.x >> 5;
        const bool vec4_ok = ((hidden_dim & 3) == 0);
        for (int o = warp; o < out_dim; o += num_warps) {
            const float* w_row = proj_w + (size_t)o * hidden_dim;
            float acc = 0.0f;
            if (vec4_ok && ((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u)) {
                const int vec_n = hidden_dim >> 2;
                const float4* w4 = reinterpret_cast<const float4*>(w_row);
                const float4* p4 = reinterpret_cast<const float4*>(pooled);
                for (int i = lane; i < vec_n; i += 32) {
                    float4 wv = w4[i];
                    float4 pv = p4[i];
                    acc = fmaf(wv.x, pv.x, acc);
                    acc = fmaf(wv.y, pv.y, acc);
                    acc = fmaf(wv.z, pv.z, acc);
                    acc = fmaf(wv.w, pv.w, acc);
                }
            } else {
                for (int h = lane; h < hidden_dim; h += 32) {
                    acc = fmaf(w_row[h], pooled[h], acc);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            }
            if (lane == 0) {
                out[o] = acc;
                local_sq += acc * acc;
            }
        }
    } else {
        for (int o = threadIdx.x; o < out_dim; o += blockDim.x) {
            float val = (o < hidden_dim) ? pooled[o] : 0.0f;
            out[o] = val;
            local_sq += val * val;
        }
    }
    red[threadIdx.x] = local_sq;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            red[threadIdx.x] += red[threadIdx.x + stride];
        }
        __syncthreads();
    }
    float norm = sqrtf(red[0]);
    float inv_norm = (norm > 1e-12f) ? (1.0f / norm) : 0.0f;
    __syncthreads();

    for (int o = threadIdx.x; o < out_dim; o += blockDim.x) {
        out[o] *= inv_norm;
    }
}

} // namespace

extern "C" {

int es_eg2_geglu_tanh_f32(
    const float* gate,
    const float* up,
    float* out,
    int n,
    es_stream_t stream_raw) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    if (n <= 0) return (int)cudaErrorInvalidValue;
    if (!gate || !up || !out) return (int)cudaErrorInvalidValue;
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    eg2_geglu_tanh_f32_kernel<<<blocks, threads, 0, stream>>>(gate, up, out, n);
    return (int)cudaGetLastError();
}

int es_eg2_attn_bidir_f32(
    const float* Q,
    const float* K,
    const float* V,
    const uint8_t* mask,
    float* O,
    int seq_len,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int window_size,
    float scale,
    es_stream_t stream_raw) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    if (seq_len <= 0 || n_heads <= 0 || head_dim <= 0) return (int)cudaErrorInvalidValue;
    if (!Q || !K || !V || !O || n_kv_heads <= 0 || n_heads < n_kv_heads ||
        (n_heads % n_kv_heads) != 0 || head_dim > 1024) {
        return (int)cudaErrorInvalidValue;
    }
    if (n_heads > 65535) {
        return (int)cudaErrorInvalidValue;
    }
    const int threads = 128;
    dim3 grid((unsigned int)seq_len, (unsigned int)n_heads, 1);
    size_t smem_bytes = (size_t)threads * sizeof(float);
    eg2_attn_bidir_f32_kernel<<<grid, threads, smem_bytes, stream>>>(
        Q, K, V, mask, O, seq_len, n_heads, n_kv_heads, head_dim, window_size, scale);
    return (int)cudaGetLastError();
}

int es_eg2_mean_pool_l2_f32(
    const float* hidden,
    const uint8_t* mask,
    const float* proj_w,
    float* out,
    int seq_len,
    int hidden_dim,
    int out_dim,
    es_stream_t stream_raw) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    if (seq_len <= 0 || hidden_dim <= 0 || out_dim <= 0) return (int)cudaErrorInvalidValue;
    if (!hidden || !out) return (int)cudaErrorInvalidValue;
    const int threads = 256;
    size_t smem_bytes = (size_t)(hidden_dim + threads) * sizeof(float);
    if (smem_bytes > 48ULL * 1024ULL) {
        static std::atomic<int> s_max_optin[16] = {};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
            return (int)cudaErrorInvalidValue;
        }
        int max_optin = s_max_optin[dev].load(std::memory_order_relaxed);
        if (max_optin == 0) {
            if (cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || max_optin <= 0) {
                return (int)cudaErrorInvalidValue;
            }
            s_max_optin[dev].store(max_optin, std::memory_order_relaxed);
        }
        if (smem_bytes > (size_t)max_optin) {
            return (int)cudaErrorInvalidValue;
        }
        cudaError_t attr_err = cudaFuncSetAttribute(
            eg2_mean_pool_l2_f32_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smem_bytes);
        if (attr_err != cudaSuccess) {
            return (int)attr_err;
        }
    }
    eg2_mean_pool_l2_f32_kernel<<<1, threads, smem_bytes, stream>>>(
        hidden, mask, proj_w, out, seq_len, hidden_dim, out_dim);
    return (int)cudaGetLastError();
}

int es_eg2_is_unified_memory(void) {
    static std::atomic<int> s_integrated[16] = {};  // 0=unknown, 1=no, 2=yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 0;
    int v = s_integrated[dev].load(std::memory_order_relaxed);
    if (v != 0) return (v == 2) ? 1 : 0;
    int integrated = 0;
    if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) != cudaSuccess) return 0;
    v = integrated ? 2 : 1;
    s_integrated[dev].store(v, std::memory_order_relaxed);
    return integrated ? 1 : 0;
}

int es_eg2_gemm_f32(
    const float* x,
    const float* w,
    float* y,
    int rows,
    int in_dim,
    int out_dim,
    es_stream_t stream_raw) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    if (rows <= 0 || in_dim <= 0 || out_dim <= 0) return (int)cudaErrorInvalidValue;
    if (!x || !w || !y) return (int)cudaErrorInvalidValue;

    if (rows >= 2) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < es_internal::kEsMaxDevices) {
            bool capturing = false;
            if (ensure_eg2_cublas_callbacks_registered() &&
                es_internal::es_stream_capture_query(stream, &capturing)) {
                auto& tbl = eg2_cublas_table();
                std::unique_lock<std::mutex> tlock(tbl.mu);
                Eg2CublasSlot* sl = eg2_get_cublas_slot_locked(tbl, dev, stream, capturing);
                if (sl && sl->handle) {
                    std::lock_guard<std::mutex> slock(sl->mu);
                    tlock.unlock();
                    // Row-major Y[rows, out_dim] = X[rows, in_dim] @ W[out_dim, in_dim]^T
                    // <=> Col-major Y^T[out_dim, rows] = W[out_dim, in_dim] @ X^T[in_dim, rows].
                    const float alpha = 1.0f;
                    const float beta = 0.0f;
                    cublasStatus_t st = cublasSgemm(
                        sl->handle,
                        CUBLAS_OP_T, CUBLAS_OP_N,
                        out_dim, rows, in_dim,
                        &alpha,
                        w, in_dim,
                        x, in_dim,
                        &beta,
                        y, out_dim);
                    if (st == CUBLAS_STATUS_SUCCESS) {
                        return 0;
                    }
                }
            }
        }
    }

    if (rows > 65535) return (int)cudaErrorInvalidValue;
    dim3 block(32, 8, 1);
    dim3 grid((unsigned int)((out_dim + 7) / 8), (unsigned int)rows, 1);
    eg2_gemv_f32_kernel<<<grid, block, 0, stream>>>(x, w, y, rows, in_dim, out_dim);
    return (int)cudaGetLastError();
}

int es_eg2_rmsnorm_f32(
    const float* x,
    const float* w,
    float* out,
    int rows,
    int dim,
    float eps,
    es_stream_t stream_raw) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    if (rows <= 0 || dim <= 0) return (int)cudaErrorInvalidValue;
    if (!x || !out) return (int)cudaErrorInvalidValue;
    eg2_rmsnorm_f32_kernel<<<(unsigned int)rows, 256, 0, stream>>>(x, w, out, rows, dim, eps);
    return (int)cudaGetLastError();
}

int es_eg2_rmsnorm_res_scale_f32(
    const float* x,
    const float* w,
    float* residual,
    int rows,
    int dim,
    float eps,
    float layer_scale,
    es_stream_t stream_raw) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    if (rows <= 0 || dim <= 0) return (int)cudaErrorInvalidValue;
    if (!x || !residual) return (int)cudaErrorInvalidValue;
    eg2_rmsnorm_res_scale_f32_kernel<<<(unsigned int)rows, 256, 0, stream>>>(
        x, w, residual, rows, dim, eps, layer_scale);
    return (int)cudaGetLastError();
}

int es_eg2_rope_f32(
    float* vec,
    int seq_len,
    int n_heads,
    int head_dim,
    float theta,
    es_stream_t stream_raw) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    if (seq_len <= 0 || n_heads <= 0 || head_dim <= 1) return (int)cudaErrorInvalidValue;
    if (!vec) return (int)cudaErrorInvalidValue;
    if (n_heads > 65535) return (int)cudaErrorInvalidValue;
    const int half = head_dim >> 1;
    const int threads = (half <= 256) ? half : 256;
    dim3 grid((unsigned int)seq_len, (unsigned int)n_heads, 1);
    eg2_rope_f32_kernel<<<grid, (unsigned int)threads, 0, stream>>>(vec, seq_len, n_heads, head_dim, theta);
    return (int)cudaGetLastError();
}

} // extern "C"

namespace {

template <int bits, int cb>
__global__ void eg2_dequant_exl3_had_128x128_kernel(
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    float* __restrict__ w_out_f32,
    int32_t k_dim,
    int32_t n_dim)
{
    extern __shared__ float sh[];  // [128 * 129]
    const int nb = (int)blockIdx.x;
    const int kb = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ntiles_total = n_dim >> 4;
    const int tile_u32 = 8 * bits;

    // Step 1: Decode 8x8 = 64 EXL3 16x16 tiles into sh[k_local * 129 + n_local].
    const int dn0 = lane >> 2;
    const int dn1 = dn0 + 8;
    const int kl = lane & 3;
    for (int t = warp; t < 64; t += 4) {
        const int kt_loc = t >> 3;
        const int nt_loc = t & 7;
        const int kt = kb * 8 + kt_loc;
        const int nt = nb * 8 + nt_loc;
        const uint32_t* ptr = trellis + ((size_t)kt * (size_t)ntiles_total + (size_t)nt) * (size_t)tile_u32;
        half2 frag0[2], frag1[2];
        es_dq_dispatch<bits, cb>(ptr, lane << 3, frag0, frag1);
        const float2 f0 = __half22float2(frag0[0]);
        const float2 f1 = __half22float2(frag0[1]);
        const float2 f2 = __half22float2(frag1[0]);
        const float2 f3 = __half22float2(frag1[1]);
        const int kbase = kt_loc * 16;
        const int n0 = nt_loc * 16 + dn0;
        const int n1 = nt_loc * 16 + dn1;
        sh[(kbase + 2 * kl + 0) * 129 + n0] = f0.x;
        sh[(kbase + 2 * kl + 1) * 129 + n0] = f0.y;
        sh[(kbase + 2 * kl + 8) * 129 + n0] = f1.x;
        sh[(kbase + 2 * kl + 9) * 129 + n0] = f1.y;
        sh[(kbase + 2 * kl + 0) * 129 + n1] = f2.x;
        sh[(kbase + 2 * kl + 1) * 129 + n1] = f2.y;
        sh[(kbase + 2 * kl + 8) * 129 + n1] = f3.x;
        sh[(kbase + 2 * kl + 9) * 129 + n1] = f3.y;
    }
    __syncthreads();

    constexpr float kInvSqrt128 = 0.08838834764831845f;

    // Step 2: Orthonormal FWHT-128 along N (rows of sh).
    for (int k_loc = warp; k_loc < 128; k_loc += 4) {
        float* row = sh + k_loc * 129 + lane * 4;
        float a = row[0], b = row[1], c = row[2], d = row[3];
        float t0 = a + b, t1 = a - b;
        float t2 = c + d, t3 = c - d;
        float v0 = t0 + t2, v1 = t1 + t3, v2 = t0 - t2, v3 = t1 - t3;
        es_shuffle_had_f4x32(v0, v1, v2, v3, lane);
        row[0] = v0 * kInvSqrt128;
        row[1] = v1 * kInvSqrt128;
        row[2] = v2 * kInvSqrt128;
        row[3] = v3 * kInvSqrt128;
    }
    __syncthreads();

    // Step 3: Orthonormal FWHT-128 along K (columns of sh), scale by suh[k]*svh[n],
    // and write transposed W_out[n, k] = [n_dim, k_dim] row-major FP32.
    const int k_base = kb * 128 + lane * 4;
    const float su0 = suh ? __half2float(suh[k_base + 0]) : 1.0f;
    const float su1 = suh ? __half2float(suh[k_base + 1]) : 1.0f;
    const float su2 = suh ? __half2float(suh[k_base + 2]) : 1.0f;
    const float su3 = suh ? __half2float(suh[k_base + 3]) : 1.0f;
    for (int n_loc = warp; n_loc < 128; n_loc += 4) {
        const int r0 = lane * 4;
        float a = sh[(r0 + 0) * 129 + n_loc];
        float b = sh[(r0 + 1) * 129 + n_loc];
        float c = sh[(r0 + 2) * 129 + n_loc];
        float d = sh[(r0 + 3) * 129 + n_loc];
        float t0 = a + b, t1 = a - b;
        float t2 = c + d, t3 = c - d;
        float v0 = t0 + t2, v1 = t1 + t3, v2 = t0 - t2, v3 = t1 - t3;
        es_shuffle_had_f4x32(v0, v1, v2, v3, lane);
        const int n_idx = nb * 128 + n_loc;
        const float sv = (svh ? __half2float(svh[n_idx]) : 1.0f) * kInvSqrt128;
        float4 out4;
        out4.x = v0 * sv * su0;
        out4.y = v1 * sv * su1;
        out4.z = v2 * sv * su2;
        out4.w = v3 * sv * su3;
        reinterpret_cast<float4*>(w_out_f32 + (size_t)n_idx * (size_t)k_dim + (size_t)k_base)[0] = out4;
    }
}

template <int bits, int cb>
static int launch_eg2_dequant_exl3_had_f32(
    const uint32_t* trellis,
    const half* suh,
    const half* svh,
    float* w_out_f32,
    int32_t k_dim,
    int32_t n_dim,
    cudaStream_t stream)
{
    constexpr size_t smem_bytes = 128u * 129u * sizeof(float);  // 66,048 B
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return (int)cudaErrorInvalidDevice;
    static std::atomic<bool> attr_set[16] = {};
    if (!attr_set[dev].load(std::memory_order_acquire)) {
        cudaError_t aerr = cudaFuncSetAttribute(
            eg2_dequant_exl3_had_128x128_kernel<bits, cb>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smem_bytes);
        if (aerr != cudaSuccess) return (int)aerr;
        attr_set[dev].store(true, std::memory_order_release);
    }
    dim3 grid((unsigned int)(n_dim >> 7), (unsigned int)(k_dim >> 7), 1);
    eg2_dequant_exl3_had_128x128_kernel<bits, cb><<<grid, 128, smem_bytes, stream>>>(
        trellis, suh, svh, w_out_f32, k_dim, n_dim);
    return (int)cudaGetLastError();
}

template <int bits>
static int dispatch_eg2_dequant_cb(
    const uint32_t* trellis, const half* suh, const half* svh,
    float* w_out_f32, int32_t k_dim, int32_t n_dim, int32_t cb, cudaStream_t stream)
{
    switch (cb) {
        case 0: return launch_eg2_dequant_exl3_had_f32<bits, 0>(trellis, suh, svh, w_out_f32, k_dim, n_dim, stream);
        case 1: return launch_eg2_dequant_exl3_had_f32<bits, 1>(trellis, suh, svh, w_out_f32, k_dim, n_dim, stream);
        case 2: return launch_eg2_dequant_exl3_had_f32<bits, 2>(trellis, suh, svh, w_out_f32, k_dim, n_dim, stream);
        default: return (int)cudaErrorInvalidValue;
    }
}

} // namespace

extern "C" int es_eg2_dequant_exl3_had_f32(
    const uint32_t* trellis,
    const void* suh,
    const void* svh,
    float* w_out_f32,
    int32_t k_dim,
    int32_t n_dim,
    int32_t bpw,
    int32_t cb,
    es_stream_t stream_raw)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    if (!trellis || !w_out_f32) return (int)cudaErrorInvalidValue;
    if (k_dim <= 0 || n_dim <= 0 || (k_dim & 127) != 0 || (n_dim & 127) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    const half* suh_h = reinterpret_cast<const half*>(suh);
    const half* svh_h = reinterpret_cast<const half*>(svh);
    switch (bpw) {
        case 2: return dispatch_eg2_dequant_cb<2>(trellis, suh_h, svh_h, w_out_f32, k_dim, n_dim, cb, stream);
        case 3: return dispatch_eg2_dequant_cb<3>(trellis, suh_h, svh_h, w_out_f32, k_dim, n_dim, cb, stream);
        case 4: return dispatch_eg2_dequant_cb<4>(trellis, suh_h, svh_h, w_out_f32, k_dim, n_dim, cb, stream);
        case 5: return dispatch_eg2_dequant_cb<5>(trellis, suh_h, svh_h, w_out_f32, k_dim, n_dim, cb, stream);
        case 6: return dispatch_eg2_dequant_cb<6>(trellis, suh_h, svh_h, w_out_f32, k_dim, n_dim, cb, stream);
        case 8: return dispatch_eg2_dequant_cb<8>(trellis, suh_h, svh_h, w_out_f32, k_dim, n_dim, cb, stream);
        default: return (int)cudaErrorInvalidValue;
    }
}

extern "C" void es_eg2_release_stream(es_stream_t stream) {
    if (!stream) return;
    es_internal::es_run_stream_cleanups(reinterpret_cast<cudaStream_t>(stream));
}
