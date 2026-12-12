#include "es_kernels/kv_attn.h"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace cg = cooperative_groups;

namespace {

static constexpr int kAttnThreads = 128;
static constexpr int kClusterSize = 4;
static constexpr int kMaxHeadDim = 256;
static constexpr int kGrThreads = 256;
static constexpr int kGrClusterMaxDim = 4096;

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem_warp) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem_warp[wid] = v;
    __syncthreads();
    float out = 0.0f;
    if (wid == 0) {
        out = (lane < nwarps) ? smem_warp[lane] : 0.0f;
        out = warp_reduce_sum(out);
        if (lane == 0) smem_warp[0] = out;
    }
    __syncthreads();
    return smem_warp[0];
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static int get_device_cc_major() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return 0;
    return major;
}

// ---------------------------------------------------------------------------
// 1. 1-Launch Cluster-4 DSMEM Decode Attention (SMEM < 46 KB)
// Layouts:
//   q_f16:    [num_q_heads, head_dim]
//   k_f16:    [seq_len, num_kv_heads, head_dim]
//   v_f16:    [seq_len, num_kv_heads, head_dim]
//   gate_f16: [num_q_heads, head_dim] or nullptr
//   out_f16:  [num_q_heads, head_dim]
// ---------------------------------------------------------------------------

struct AttnClusterSmem {
    float q[kMaxHeadDim];
    float acc[kMaxHeadDim];
    float warp_tmp[8];
    float m;
    float l;
};

__global__ void attn_cluster_decode_f16_kernel(
    half* __restrict__ out_f16,
    const half* __restrict__ q_f16,
    const half* __restrict__ k_f16,
    const half* __restrict__ v_f16,
    const half* __restrict__ gate_f16,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float scale)
{
    __shared__ AttnClusterSmem smem;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cg::cluster_group cluster = cg::this_cluster();
    const int cluster_rank = (int)cluster.block_rank();
    const int cluster_size = (int)cluster.dim_blocks().x;
    const int q_head = (int)(blockIdx.x / (unsigned int)cluster_size);
#else
    const int cluster_rank = 0;
    const int cluster_size = 1;
    const int q_head = (int)blockIdx.x;
#endif

    if (q_head >= num_q_heads) return;

    const int group_size = num_q_heads / num_kv_heads;
    const int kv_head = q_head / group_size;

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        smem.q[d] = __half2float(q_f16[q_head * head_dim + d]);
        smem.acc[d] = 0.0f;
    }
    __syncthreads();

    // Partition [0, seq_len) across the cluster ranks.
    const int chunk = (seq_len + cluster_size - 1) / cluster_size;
    const int t_start = cluster_rank * chunk;
    const int t_end = (t_start + chunk < seq_len) ? (t_start + chunk) : seq_len;

    float m_local = -FLT_MAX;
    float l_local = 0.0f;

    const size_t kv_stride_t = (size_t)num_kv_heads * (size_t)head_dim;
    const size_t kv_head_off = (size_t)kv_head * (size_t)head_dim;

    for (int t = t_start; t < t_end; ++t) {
        const half* k_ptr = k_f16 + (size_t)t * kv_stride_t + kv_head_off;
        const half* v_ptr = v_f16 + (size_t)t * kv_stride_t + kv_head_off;

        float partial_dot = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            partial_dot += smem.q[d] * __half2float(k_ptr[d]);
        }
        float score = block_reduce_sum(partial_dot, smem.warp_tmp) * scale;

        float m_new = fmaxf(m_local, score);
        float alpha = (m_local == -FLT_MAX) ? 0.0f : expf(m_local - m_new);
        float beta = expf(score - m_new);
        l_local = l_local * alpha + beta;
        m_local = m_new;

        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            smem.acc[d] = smem.acc[d] * alpha + beta * __half2float(v_ptr[d]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        smem.m = m_local;
        smem.l = l_local;
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cluster.sync();

    if (cluster_rank == 0) {
        float m_all[kClusterSize];
        float l_all[kClusterSize];
        float m_global = -FLT_MAX;
        for (int r = 0; r < cluster_size; ++r) {
            const AttnClusterSmem* peer = cluster.map_shared_rank(&smem, r);
            m_all[r] = peer->m;
            l_all[r] = peer->l;
            if (l_all[r] > 0.0f) {
                m_global = fmaxf(m_global, m_all[r]);
            }
        }
        float w_all[kClusterSize];
        float l_global = 0.0f;
        for (int r = 0; r < cluster_size; ++r) {
            if (l_all[r] > 0.0f) {
                w_all[r] = expf(m_all[r] - m_global);
                l_global += l_all[r] * w_all[r];
            } else {
                w_all[r] = 0.0f;
            }
        }
        float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            float sum = 0.0f;
            for (int r = 0; r < cluster_size; ++r) {
                if (w_all[r] > 0.0f) {
                    const AttnClusterSmem* peer = cluster.map_shared_rank(&smem, r);
                    sum += peer->acc[d] * w_all[r];
                }
            }
            float val = sum * inv_l;
            if (gate_f16 != nullptr) {
                val *= sigmoid_f32(__half2float(gate_f16[q_head * head_dim + d]));
            }
            out_f16[q_head * head_dim + d] = __float2half_rn(val);
        }
    }
    cluster.sync();
#else
    float inv_l = (l_local > 0.0f) ? (1.0f / l_local) : 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float val = smem.acc[d] * inv_l;
        if (gate_f16 != nullptr) {
            val *= sigmoid_f32(__half2float(gate_f16[q_head * head_dim + d]));
        }
        out_f16[q_head * head_dim + d] = __float2half_rn(val);
    }
#endif
}

__global__ void attn_standard_decode_f16_kernel(
    half* __restrict__ out_f16,
    const half* __restrict__ q_f16,
    const half* __restrict__ k_f16,
    const half* __restrict__ v_f16,
    const half* __restrict__ gate_f16,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float scale)
{
    __shared__ AttnClusterSmem smem;
    const int q_head = (int)blockIdx.x;
    if (q_head >= num_q_heads) return;

    const int group_size = num_q_heads / num_kv_heads;
    const int kv_head = q_head / group_size;

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        smem.q[d] = __half2float(q_f16[q_head * head_dim + d]);
        smem.acc[d] = 0.0f;
    }
    __syncthreads();

    float m_local = -FLT_MAX;
    float l_local = 0.0f;
    const size_t kv_stride_t = (size_t)num_kv_heads * (size_t)head_dim;
    const size_t kv_head_off = (size_t)kv_head * (size_t)head_dim;

    for (int t = 0; t < seq_len; ++t) {
        const half* k_ptr = k_f16 + (size_t)t * kv_stride_t + kv_head_off;
        const half* v_ptr = v_f16 + (size_t)t * kv_stride_t + kv_head_off;

        float partial_dot = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            partial_dot += smem.q[d] * __half2float(k_ptr[d]);
        }
        float score = block_reduce_sum(partial_dot, smem.warp_tmp) * scale;

        float m_new = fmaxf(m_local, score);
        float alpha = (m_local == -FLT_MAX) ? 0.0f : expf(m_local - m_new);
        float beta = expf(score - m_new);
        l_local = l_local * alpha + beta;
        m_local = m_new;

        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            smem.acc[d] = smem.acc[d] * alpha + beta * __half2float(v_ptr[d]);
        }
        __syncthreads();
    }

    float inv_l = (l_local > 0.0f) ? (1.0f / l_local) : 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float val = smem.acc[d] * inv_l;
        if (gate_f16 != nullptr) {
            val *= sigmoid_f32(__half2float(gate_f16[q_head * head_dim + d]));
        }
        out_f16[q_head * head_dim + d] = __float2half_rn(val);
    }
}

// ---------------------------------------------------------------------------
// 2. Cluster-4 GR Norm+Down Fusion (1 Launch)
// Layouts:
//   streams_f16: [rows, n_streams, dim]
//   norm_w_f16:  [n_streams, dim] (or nullptr -> 1.0)
//   down_w_f16:  [n_streams] (or nullptr -> 1.0)
//   out_f16:     [rows, dim]
// Computes:
//   out[r, d] = sum_{s=0}^{n_streams-1} down_w[s] *
//               (streams[r, s, d] / sqrt(mean(streams[r, s, :]^2) + eps)) * norm_w[s, d]
// ---------------------------------------------------------------------------

struct GrClusterSmem {
    float normed[kGrClusterMaxDim];  // 16 KB (< 46 KB limit)
    float warp_tmp[8];
};

__global__ void gr_cluster_norm_down_f16_kernel(
    half* __restrict__ out_f16,
    const half* __restrict__ streams_f16,
    const half* __restrict__ norm_w_f16,
    const half* __restrict__ down_w_f16,
    int rows,
    int dim,
    float eps)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __shared__ GrClusterSmem smem;
    cg::cluster_group cluster = cg::this_cluster();
    const int s = (int)cluster.block_rank();
    const int row = (int)(blockIdx.x / kClusterSize);
    if (row >= rows) return;

    const half* x_ptr = streams_f16 + ((size_t)row * kClusterSize + (size_t)s) * (size_t)dim;
    const half* nw_ptr = norm_w_f16 ? (norm_w_f16 + (size_t)s * (size_t)dim) : nullptr;
    const float dw = down_w_f16 ? __half2float(down_w_f16[s]) : 1.0f;

    float sq_sum = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = __half2float(x_ptr[d]);
        sq_sum += v * v;
    }
    float mean_sq = block_reduce_sum(sq_sum, smem.warp_tmp) / (float)dim;
    float inv_rms = rsqrtf(mean_sq + eps);

    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = __half2float(x_ptr[d]) * inv_rms;
        float nw = nw_ptr ? __half2float(nw_ptr[d]) : 1.0f;
        smem.normed[d] = v * nw * dw;
    }
    __syncthreads();
    cluster.sync();

    if (s == 0) {
        half* y_ptr = out_f16 + (size_t)row * (size_t)dim;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            float acc = smem.normed[d];
            #pragma unroll
            for (int r = 1; r < kClusterSize; ++r) {
                const GrClusterSmem* peer = cluster.map_shared_rank(&smem, r);
                acc += peer->normed[d];
            }
            y_ptr[d] = __float2half_rn(acc);
        }
    }
    cluster.sync();
#else
    (void)out_f16; (void)streams_f16; (void)norm_w_f16;
    (void)down_w_f16; (void)rows; (void)dim; (void)eps;
#endif
}

__global__ void gr_standard_norm_down_f16_kernel(
    half* __restrict__ out_f16,
    const half* __restrict__ streams_f16,
    const half* __restrict__ norm_w_f16,
    const half* __restrict__ down_w_f16,
    int rows,
    int n_streams,
    int dim,
    float eps)
{
    __shared__ float warp_tmp[8];
    __shared__ float inv_rms_s[32];

    const int row = (int)blockIdx.x;
    if (row >= rows) return;

    // First pass: compute per-stream inv_rms.
    for (int s = 0; s < n_streams; ++s) {
        const half* x_ptr = streams_f16 + ((size_t)row * (size_t)n_streams + (size_t)s) * (size_t)dim;
        float sq = 0.0f;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            float v = __half2float(x_ptr[d]);
            sq += v * v;
        }
        float mean_sq = block_reduce_sum(sq, warp_tmp) / (float)dim;
        if (threadIdx.x == 0 && s < 32) {
            inv_rms_s[s] = rsqrtf(mean_sq + eps);
        }
        __syncthreads();
    }

    half* y_ptr = out_f16 + (size_t)row * (size_t)dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < n_streams; ++s) {
            const half* x_ptr = streams_f16 + ((size_t)row * (size_t)n_streams + (size_t)s) * (size_t)dim;
            float v = __half2float(x_ptr[d]) * inv_rms_s[s];
            float nw = norm_w_f16 ? __half2float(norm_w_f16[(size_t)s * (size_t)dim + (size_t)d]) : 1.0f;
            float dw = down_w_f16 ? __half2float(down_w_f16[s]) : 1.0f;
            acc += v * nw * dw;
        }
        y_ptr[d] = __float2half_rn(acc);
    }
}

}  // namespace

extern "C" {

int es_attn_cluster_decode_f16(
    void* out_f16,
    const void* q_f16,
    const void* k_f16,
    const void* v_f16,
    const void* gate_f16,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float scale,
    void* stream)
{
    if (!out_f16 || !q_f16 || !k_f16 || !v_f16 ||
        seq_len <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
        head_dim <= 0 || head_dim > kMaxHeadDim ||
        (num_q_heads % num_kv_heads) != 0) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const int cc_major = get_device_cc_major();

    if (cc_major >= 9 && seq_len >= kClusterSize) {
        cudaLaunchConfig_t config{};
        config.gridDim = dim3((unsigned int)(num_q_heads * kClusterSize), 1u, 1u);
        config.blockDim = dim3(kAttnThreads, 1u, 1u);
        config.dynamicSmemBytes = 0;
        config.stream = cu_stream;

        cudaLaunchAttribute attrs[1];
        attrs[0].id = cudaLaunchAttributeClusterDimension;
        attrs[0].val.clusterDim.x = kClusterSize;
        attrs[0].val.clusterDim.y = 1;
        attrs[0].val.clusterDim.z = 1;
        config.attrs = attrs;
        config.numAttrs = 1;

        cudaError_t err = cudaLaunchKernelEx(
            &config,
            attn_cluster_decode_f16_kernel,
            reinterpret_cast<half*>(out_f16),
            reinterpret_cast<const half*>(q_f16),
            reinterpret_cast<const half*>(k_f16),
            reinterpret_cast<const half*>(v_f16),
            reinterpret_cast<const half*>(gate_f16),
            seq_len,
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale);
        if (err == cudaSuccess) {
            return ES_OK;
        }
        // Clear sticky error and fall back to standard CTA path.
        (void)cudaGetLastError();
    }

    attn_standard_decode_f16_kernel<<<(unsigned int)num_q_heads, kAttnThreads, 0, cu_stream>>>(
        reinterpret_cast<half*>(out_f16),
        reinterpret_cast<const half*>(q_f16),
        reinterpret_cast<const half*>(k_f16),
        reinterpret_cast<const half*>(v_f16),
        reinterpret_cast<const half*>(gate_f16),
        seq_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        scale);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

int es_gr_cluster_norm_down_f16(
    void* out_f16,
    const void* streams_f16,
    const void* norm_w_f16,
    const void* down_w_f16,
    int rows,
    int n_streams,
    int dim,
    float eps,
    void* stream)
{
    if (!out_f16 || !streams_f16 || rows <= 0 || n_streams <= 0 || n_streams > 32 || dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const int cc_major = get_device_cc_major();

    if (cc_major >= 9 && n_streams == kClusterSize && dim <= kGrClusterMaxDim) {
        cudaLaunchConfig_t config{};
        config.gridDim = dim3((unsigned int)(rows * kClusterSize), 1u, 1u);
        config.blockDim = dim3(kGrThreads, 1u, 1u);
        config.dynamicSmemBytes = 0;
        config.stream = cu_stream;

        cudaLaunchAttribute attrs[1];
        attrs[0].id = cudaLaunchAttributeClusterDimension;
        attrs[0].val.clusterDim.x = kClusterSize;
        attrs[0].val.clusterDim.y = 1;
        attrs[0].val.clusterDim.z = 1;
        config.attrs = attrs;
        config.numAttrs = 1;

        cudaError_t err = cudaLaunchKernelEx(
            &config,
            gr_cluster_norm_down_f16_kernel,
            reinterpret_cast<half*>(out_f16),
            reinterpret_cast<const half*>(streams_f16),
            reinterpret_cast<const half*>(norm_w_f16),
            reinterpret_cast<const half*>(down_w_f16),
            rows,
            dim,
            eps);
        if (err == cudaSuccess) {
            return ES_OK;
        }
        (void)cudaGetLastError();
    }

    gr_standard_norm_down_f16_kernel<<<(unsigned int)rows, kGrThreads, 0, cu_stream>>>(
        reinterpret_cast<half*>(out_f16),
        reinterpret_cast<const half*>(streams_f16),
        reinterpret_cast<const half*>(norm_w_f16),
        reinterpret_cast<const half*>(down_w_f16),
        rows,
        n_streams,
        dim,
        eps);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
