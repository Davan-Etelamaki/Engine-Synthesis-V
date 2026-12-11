#include "gemv/gemv_common.cuh"
#include <atomic>
#include <mutex>

namespace {

static std::atomic<float*> s_mtp_shortlist_scores[16] = {};
static std::mutex s_mtp_shortlist_mu;

static float* get_mtp_shortlist_scores() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        return nullptr;
    }
    float* cur = s_mtp_shortlist_scores[dev].load(std::memory_order_acquire);
    if (cur != nullptr) {
        return cur;
    }
    std::lock_guard<std::mutex> lock(s_mtp_shortlist_mu);
    cur = s_mtp_shortlist_scores[dev].load(std::memory_order_relaxed);
    if (cur != nullptr) {
        return cur;
    }
    float* p = nullptr;
    if (cudaMalloc(&p, (size_t)es_internal::LM_ARGMAX_MAX_BLOCKS * sizeof(float)) != cudaSuccess) {
        return nullptr;
    }
    s_mtp_shortlist_scores[dev].store(p, std::memory_order_release);
    return p;
}

// One-time boot kernel: decodes each 128-token EXL3 lm_head block using the exact same
// trellis decode + suh/svh FWHT-128 math as gemv_exl3_argmax.cu, and computes the
// L2-normalized block-mean prototype vector block_proto_f16[blk_id, 0..k-1].
template <int bits, int cb>
__global__ __launch_bounds__(256, 1)
void mtp_build_block_prototypes_exl3_kernel(
    const uint32_t* __restrict__ B32,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    half* __restrict__ block_proto_f16,
    int32_t k_dim,
    int32_t n_dim)
{
    constexpr int WK = 8;
    constexpr int NT = 8;
    constexpr int TILE_U32 = 8 * bits;
    constexpr int MAX_SH_PROTO = 8192;
    constexpr float r_scale = 0.088388347648f;  // 1 / sqrt(128)

    __shared__ float sh_cw[128];
    __shared__ uint32_t sh_tile[WK][64];
    __shared__ float sh_chunk[128];
    __shared__ float sh_red[WK];
    __shared__ float sh_proto[MAX_SH_PROTO];

    const int blk_id = (int)blockIdx.x;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int kl = lane & 3;
    const int col_in_tile = lane >> 2;
    const int ntiles = n_dim >> 4;
    const int nt_base = blk_id * NT;

    // 1. Precompute column-reduction weights sh_cw[0..127] = r_scale * H_128(svh_blk)
    //    so sum_j Q[r, j] * sh_cw[j] = r_scale * sum_c (Q @ H_128 @ diag(svh_blk))[r, c].
    if (warp == 0) {
        if (svh != nullptr) {
            const es_half4 sc = reinterpret_cast<const es_half4*>(svh + blk_id * 128)[lane];
            float v0 = __half2float(__low2half(sc.x));
            float v1 = __half2float(__high2half(sc.x));
            float v2 = __half2float(__low2half(sc.y));
            float v3 = __half2float(__high2half(sc.y));
            float s0 = v0 + v1, d0 = v0 - v1;
            float s1 = v2 + v3, d1 = v2 - v3;
            float h0 = s0 + s1, h1 = d0 + d1;
            float h2 = s0 - s1, h3 = d0 - d1;
            es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
            // Scale by r_scale^2 = 1/128 overall so values stay well-scaled in FP16 before L2 norm.
            constexpr float cw_scale = r_scale * r_scale;
            sh_cw[lane * 4 + 0] = h0 * cw_scale;
            sh_cw[lane * 4 + 1] = h1 * cw_scale;
            sh_cw[lane * 4 + 2] = h2 * cw_scale;
            sh_cw[lane * 4 + 3] = h3 * cw_scale;
        } else {
            sh_cw[lane * 4 + 0] = r_scale;
            sh_cw[lane * 4 + 1] = r_scale;
            sh_cw[lane * 4 + 2] = r_scale;
            sh_cw[lane * 4 + 3] = r_scale;
        }
    }
    __syncthreads();

    half* dst_row = block_proto_f16 + (size_t)blk_id * (size_t)k_dim;
    float local_norm_sq = 0.0f;

    // 2. Stream 128-row chunks of K, decode trellis tiles, reduce across 128 columns,
    //    apply adjoint input Hadamard (suh * H_128(u)), and write unnormalized FP16 prototype.
    for (int k0 = 0; k0 < k_dim; k0 += 128) {
        const int chunk_rows = (k_dim - k0 < 128) ? (k_dim - k0) : 128;
        const int chunk_kt = chunk_rows >> 4;
        if (warp < chunk_kt) {
            const int kt = (k0 >> 4) + warp;
            const uint32_t* tp_base = B32 + ((size_t)kt * (size_t)ntiles + (size_t)nt_base) * (size_t)TILE_U32;
            uint32_t* sh_tw = &sh_tile[warp][0];

            float acc_a0 = 0.0f;
            float acc_a1 = 0.0f;
            float acc_b0 = 0.0f;
            float acc_b1 = 0.0f;

            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const uint32_t* tp = tp_base + (size_t)t * (size_t)TILE_U32;
                if (lane < TILE_U32) {
                    sh_tw[lane] = __ldcs(tp + lane);
                }
                if (lane + 32 < TILE_U32) {
                    sh_tw[lane + 32] = __ldcs(tp + lane + 32);
                }
                __syncwarp();
                half2 f0[2], f1[2];
                es_dq_dispatch<bits, cb>(sh_tw, lane << 3, f0, f1);
                __syncwarp();

                const float cw0 = sh_cw[t * 16 + col_in_tile];
                const float cw1 = sh_cw[t * 16 + col_in_tile + 8];
                const float2 p00 = __half22float2(f0[0]);
                const float2 p01 = __half22float2(f0[1]);
                const float2 p10 = __half22float2(f1[0]);
                const float2 p11 = __half22float2(f1[1]);
                acc_a0 += p00.x * cw0 + p10.x * cw1;
                acc_a1 += p00.y * cw0 + p10.y * cw1;
                acc_b0 += p01.x * cw0 + p11.x * cw1;
                acc_b1 += p01.y * cw0 + p11.y * cw1;
            }

            // Reduce across the 8 col_in_tile lanes (strides 4, 8, 16) for each kl in 0..3.
            #pragma unroll
            for (int off = 4; off <= 16; off <<= 1) {
                acc_a0 += __shfl_xor_sync(0xffffffffu, acc_a0, off);
                acc_a1 += __shfl_xor_sync(0xffffffffu, acc_a1, off);
                acc_b0 += __shfl_xor_sync(0xffffffffu, acc_b0, off);
                acc_b1 += __shfl_xor_sync(0xffffffffu, acc_b1, off);
            }
            if (col_in_tile == 0) {
                const int r_base = warp * 16;
                sh_chunk[r_base + kl * 2 + 0] = acc_a0;
                sh_chunk[r_base + kl * 2 + 1] = acc_a1;
                sh_chunk[r_base + 8 + kl * 2 + 0] = acc_b0;
                sh_chunk[r_base + 8 + kl * 2 + 1] = acc_b1;
            }
        }
        __syncthreads();

        if (warp == 0) {
            const bool use_sh_proto = (k_dim <= MAX_SH_PROTO);
            if (suh != nullptr) {
                float v0 = sh_chunk[lane * 4 + 0];
                float v1 = sh_chunk[lane * 4 + 1];
                float v2 = sh_chunk[lane * 4 + 2];
                float v3 = sh_chunk[lane * 4 + 3];
                float s0 = v0 + v1, d0 = v0 - v1;
                float s1 = v2 + v3, d1 = v2 - v3;
                float h0 = s0 + s1, h1 = d0 + d1;
                float h2 = s0 - s1, h3 = d0 - d1;
                es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
                const es_half4 sc = reinterpret_cast<const es_half4*>(suh + k0)[lane];
                const float2 scx = __half22float2(sc.x);
                const float2 scy = __half22float2(sc.y);
                const float o0 = h0 * r_scale * scx.x;
                const float o1 = h1 * r_scale * scx.y;
                const float o2 = h2 * r_scale * scy.x;
                const float o3 = h3 * r_scale * scy.y;
                if (use_sh_proto) {
                    sh_proto[k0 + lane * 4 + 0] = o0;
                    sh_proto[k0 + lane * 4 + 1] = o1;
                    sh_proto[k0 + lane * 4 + 2] = o2;
                    sh_proto[k0 + lane * 4 + 3] = o3;
                } else {
                    es_half4 outv;
                    outv.x = __floats2half2_rn(o0, o1);
                    outv.y = __floats2half2_rn(o2, o3);
                    reinterpret_cast<es_half4*>(dst_row + k0)[lane] = outv;
                }
                local_norm_sq += o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
            } else {
                const int i0 = lane * 4;
                if (i0 < chunk_rows) {
                    const float o0 = sh_chunk[i0 + 0];
                    const float o1 = sh_chunk[i0 + 1];
                    const float o2 = sh_chunk[i0 + 2];
                    const float o3 = sh_chunk[i0 + 3];
                    if (use_sh_proto) {
                        sh_proto[k0 + i0 + 0] = o0;
                        sh_proto[k0 + i0 + 1] = o1;
                        sh_proto[k0 + i0 + 2] = o2;
                        sh_proto[k0 + i0 + 3] = o3;
                    } else {
                        es_half4 outv;
                        outv.x = __floats2half2_rn(o0, o1);
                        outv.y = __floats2half2_rn(o2, o3);
                        reinterpret_cast<es_half4*>(dst_row + k0)[lane] = outv;
                    }
                    local_norm_sq += o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
                }
            }
        }
        __syncthreads();
    }

    // 3. Reduce L2 norm across warp 0 and normalize in FP32 before FP16 conversion.
    if (warp == 0) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_norm_sq += __shfl_xor_sync(0xffffffffu, local_norm_sq, off);
        }
        if (lane == 0) {
            sh_red[0] = rsqrtf(local_norm_sq + 1e-12f);
        }
    }
    __syncthreads();

    const float inv_norm = sh_red[0];
    half2* dst_h2 = reinterpret_cast<half2*>(dst_row);
    const int k_h2 = k_dim >> 1;
    if (k_dim <= MAX_SH_PROTO) {
        for (int idx = (int)threadIdx.x; idx < k_h2; idx += 256) {
            dst_h2[idx] = __floats2half2_rn(
                sh_proto[idx * 2 + 0] * inv_norm,
                sh_proto[idx * 2 + 1] * inv_norm);
        }
    } else {
        for (int idx = (int)threadIdx.x; idx < k_h2; idx += 256) {
            const float2 f = __half22float2(dst_h2[idx]);
            dst_h2[idx] = __floats2half2_rn(f.x * inv_norm, f.y * inv_norm);
        }
    }
}

template <int cb>
static cudaError_t launch_build_proto_cb(
    dim3 grid, cudaStream_t stream,
    const uint32_t* B32, const half* suh, const half* svh, half* proto,
    int32_t k_dim, int32_t n_dim, int32_t bpw)
{
    switch (bpw) {
        case 1: mtp_build_block_prototypes_exl3_kernel<1, cb><<<grid, 256, 0, stream>>>(B32, suh, svh, proto, k_dim, n_dim); return cudaGetLastError();
        case 2: mtp_build_block_prototypes_exl3_kernel<2, cb><<<grid, 256, 0, stream>>>(B32, suh, svh, proto, k_dim, n_dim); return cudaGetLastError();
        case 3: mtp_build_block_prototypes_exl3_kernel<3, cb><<<grid, 256, 0, stream>>>(B32, suh, svh, proto, k_dim, n_dim); return cudaGetLastError();
        case 4: mtp_build_block_prototypes_exl3_kernel<4, cb><<<grid, 256, 0, stream>>>(B32, suh, svh, proto, k_dim, n_dim); return cudaGetLastError();
        case 5: mtp_build_block_prototypes_exl3_kernel<5, cb><<<grid, 256, 0, stream>>>(B32, suh, svh, proto, k_dim, n_dim); return cudaGetLastError();
        case 6: mtp_build_block_prototypes_exl3_kernel<6, cb><<<grid, 256, 0, stream>>>(B32, suh, svh, proto, k_dim, n_dim); return cudaGetLastError();
        case 7: mtp_build_block_prototypes_exl3_kernel<7, cb><<<grid, 256, 0, stream>>>(B32, suh, svh, proto, k_dim, n_dim); return cudaGetLastError();
        case 8: mtp_build_block_prototypes_exl3_kernel<8, cb><<<grid, 256, 0, stream>>>(B32, suh, svh, proto, k_dim, n_dim); return cudaGetLastError();
        default: return cudaErrorInvalidValue;
    }
}

// Stage 1 of shortlist selection: fast FP16 GEMV scoring all nb block prototypes.
// 8 warps/CTA, 1 warp per block prototype, vectorized 128-bit loads.
__global__ __launch_bounds__(256, 4)
void mtp_proto_score_f16_kernel(
    const half* __restrict__ x_f16,
    const half* __restrict__ block_proto_f16,
    float* __restrict__ out_scores,
    int32_t nb,
    int32_t hidden_dim)
{
    constexpr int MAX_SH_X_V4 = 1024;  // up to 8192 halfs = 16 KiB shared memory
    __shared__ uint4 sh_x[MAX_SH_X_V4];

    es_internal::es_pdl_wait();

    const bool aligned16 = ((((uintptr_t)x_f16 | (uintptr_t)block_proto_f16) & 15) == 0) && ((hidden_dim & 7) == 0);
    const int n_v4 = hidden_dim >> 3;
    const bool use_sh_x = aligned16 && (n_v4 <= MAX_SH_X_V4);
    const uint4* x_v4 = reinterpret_cast<const uint4*>(x_f16);
    if (use_sh_x) {
        for (int i = (int)threadIdx.x; i < n_v4; i += 256) {
            sh_x[i] = x_v4[i];
        }
        __syncthreads();
    }

    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int blk_id = (int)blockIdx.x * 8 + warp;

    if (blk_id < nb) {
        const half* p_row = block_proto_f16 + (size_t)blk_id * (size_t)hidden_dim;
        float acc = 0.0f;
        if (aligned16) {
            const uint4* p_v4 = reinterpret_cast<const uint4*>(p_row);
            for (int i = lane; i < n_v4; i += 32) {
                const uint4 xv = use_sh_x ? sh_x[i] : x_v4[i];
                const uint4 pv = __ldcs(p_v4 + i);
                const half2* xh = reinterpret_cast<const half2*>(&xv);
                const half2* ph = reinterpret_cast<const half2*>(&pv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 xf = __half22float2(xh[j]);
                    const float2 pf = __half22float2(ph[j]);
                    acc = fmaf(xf.x, pf.x, acc);
                    acc = fmaf(xf.y, pf.y, acc);
                }
            }
        } else {
            for (int i = lane; i < hidden_dim; i += 32) {
                acc = fmaf(__half2float(x_f16[i]), __half2float(p_row[i]), acc);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) {
            out_scores[blk_id] = acc;
        }
    }

    __syncthreads();
    es_internal::es_pdl_trigger();
}

__device__ __forceinline__ uint32_t float_to_order_key(float s) {
    if (isnan(s)) s = -INFINITY;
    uint32_t u = __float_as_uint(s);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Stage 2 of shortlist selection: single-CTA exact 4-pass MSB radix select.
// Pins valid unique pinned_blocks first, then selects top (num_hot_blocks - actual_pinned)
// remaining blocks by score into out_hot_blocks[0..num_hot_blocks-1].
__global__ __launch_bounds__(256)
void mtp_select_top_blocks_kernel(
    const float* __restrict__ d_scores,
    const uint16_t* __restrict__ pinned_blocks,
    int32_t num_pinned,
    uint16_t* __restrict__ out_hot_blocks,
    int32_t num_hot_blocks,
    int32_t nb)
{
    __shared__ uint32_t sh_keys[es_internal::LM_ARGMAX_MAX_BLOCKS];
    __shared__ uint32_t sh_pinned_mask[es_internal::LM_ARGMAX_MAX_BLOCKS / 32];
    __shared__ uint32_t sh_hist[256];
    __shared__ uint32_t sh_out_cnt;
    __shared__ uint32_t sh_need;
    __shared__ uint32_t sh_prefix;
    __shared__ uint32_t sh_mask;
    __shared__ uint32_t sh_rem;

    es_internal::es_pdl_wait();

    const int tid = (int)threadIdx.x;
    if (tid < (es_internal::LM_ARGMAX_MAX_BLOCKS / 32)) {
        sh_pinned_mask[tid] = 0u;
    }
    if (tid == 0) {
        sh_out_cnt = 0u;
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t cnt = 0u;
        if (pinned_blocks != nullptr && num_pinned > 0) {
            for (int i = 0; i < num_pinned && cnt < (uint32_t)num_hot_blocks; ++i) {
                const uint32_t b = (uint32_t)pinned_blocks[i];
                if (b < (uint32_t)nb) {
                    const uint32_t w = b >> 5;
                    const uint32_t bit = 1u << (b & 31u);
                    if ((sh_pinned_mask[w] & bit) == 0u) {
                        sh_pinned_mask[w] |= bit;
                        out_hot_blocks[cnt++] = (uint16_t)b;
                    }
                }
            }
        }
        sh_out_cnt = cnt;
        sh_need = (uint32_t)num_hot_blocks - cnt;
        sh_prefix = 0u;
        sh_mask = 0u;
        sh_rem = sh_need;
    }
    __syncthreads();

    if (sh_need == 0u) {
        es_internal::es_pdl_trigger();
        return;
    }

    for (int b = tid; b < nb; b += 256) {
        sh_keys[b] = float_to_order_key(d_scores[b]);
    }
    __syncthreads();

    // 4-pass 8-bit MSB radix select finds exact 32-bit threshold key sh_prefix.
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        sh_hist[tid] = 0u;
        __syncthreads();

        const uint32_t cur_prefix = sh_prefix;
        const uint32_t cur_mask = sh_mask;
        for (int b = tid; b < nb; b += 256) {
            if ((sh_pinned_mask[b >> 5] & (1u << (b & 31))) == 0u) {
                const uint32_t k = sh_keys[b];
                if ((k & cur_mask) == cur_prefix) {
                    atomicAdd(&sh_hist[(k >> shift) & 0xffu], 1u);
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            uint32_t chosen = 0u;
            const uint32_t rem = sh_rem;
            for (int bin = 255; bin >= 0; --bin) {
                const uint32_t h = sh_hist[bin];
                if (acc + h >= rem) {
                    chosen = (uint32_t)bin;
                    sh_rem = rem - acc;
                    break;
                }
                acc += h;
            }
            sh_prefix = cur_prefix | (chosen << shift);
            sh_mask = cur_mask | (0xffu << shift);
        }
        __syncthreads();
    }

    const uint32_t thresh = sh_prefix;

    // Emit all unpinned blocks strictly greater than thresh.
    for (int b = tid; b < nb; b += 256) {
        if ((sh_pinned_mask[b >> 5] & (1u << (b & 31))) == 0u && sh_keys[b] > thresh) {
            const uint32_t pos = atomicAdd(&sh_out_cnt, 1u);
            if (pos < (uint32_t)num_hot_blocks) {
                out_hot_blocks[pos] = (uint16_t)b;
            }
        }
    }
    __syncthreads();

    // Fill remaining slots with ties equal to thresh.
    for (int b = tid; b < nb; b += 256) {
        if ((sh_pinned_mask[b >> 5] & (1u << (b & 31))) == 0u && sh_keys[b] == thresh) {
            const uint32_t pos = atomicAdd(&sh_out_cnt, 1u);
            if (pos < (uint32_t)num_hot_blocks) {
                out_hot_blocks[pos] = (uint16_t)b;
            }
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger();
}

}  // namespace

extern "C" {

es_status_t es_mtp_build_block_prototypes_exl3_f16(
    const void* trellis,
    const void* suh,
    const void* svh,
    void* block_proto_f16,
    int32_t k,
    int32_t n,
    int32_t bpw,
    int32_t cb,
    es_stream_t stream)
{
    if (!trellis || !block_proto_f16 || k <= 0 || n <= 0 ||
        (k & 15) != 0 || (n & 127) != 0 || bpw < 1 || bpw > 8 || cb < 0 || cb > 2) {
        return ES_ERR_INVALID_ARG;
    }
    if (suh && (k & 127) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t nb = n >> 7;
    if (nb <= 0 || nb > es_internal::LM_ARGMAX_MAX_BLOCKS) {
        return ES_ERR_UNSUPPORTED;
    }
    // Pre-allocate shortlist score scratch at boot so first CUDA graph capture is allocation-free.
    if (!get_mtp_shortlist_scores()) {
        return ES_ERR_CUDA;
    }

    cudaStream_t cu_stream = (cudaStream_t)stream;
    dim3 grid((unsigned)nb, 1, 1);
    cudaError_t err = cudaSuccess;
    switch (cb) {
        case 0: err = launch_build_proto_cb<0>(grid, cu_stream, (const uint32_t*)trellis, (const half*)suh, (const half*)svh, (half*)block_proto_f16, k, n, bpw); break;
        case 1: err = launch_build_proto_cb<1>(grid, cu_stream, (const uint32_t*)trellis, (const half*)suh, (const half*)svh, (half*)block_proto_f16, k, n, bpw); break;
        case 2: err = launch_build_proto_cb<2>(grid, cu_stream, (const uint32_t*)trellis, (const half*)suh, (const half*)svh, (half*)block_proto_f16, k, n, bpw); break;
        default: return ES_ERR_INVALID_ARG;
    }
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_mtp_select_hot_blocks_f16(
    const void* x_f16,
    const void* block_proto_f16,
    const uint16_t* pinned_blocks,
    int32_t num_pinned,
    uint16_t* out_hot_blocks,
    int32_t num_hot_blocks,
    int32_t nb,
    int32_t hidden_dim,
    es_stream_t stream)
{
    if (!x_f16 || !block_proto_f16 || !out_hot_blocks ||
        nb <= 0 || nb > es_internal::LM_ARGMAX_MAX_BLOCKS ||
        hidden_dim <= 0 || (hidden_dim & 7) != 0 ||
        num_hot_blocks <= 0 || num_hot_blocks > nb ||
        num_pinned < 0 || (num_pinned > 0 && !pinned_blocks)) {
        return ES_ERR_INVALID_ARG;
    }

    float* d_scores = get_mtp_shortlist_scores();
    if (!d_scores) {
        return ES_ERR_CUDA;
    }

    cudaStream_t cu_stream = (cudaStream_t)stream;
    dim3 grid_score((unsigned)((nb + 7) >> 3), 1, 1);
    cudaError_t err = es_internal::launch_kernel_pdl(
        mtp_proto_score_f16_kernel,
        grid_score, dim3(256, 1, 1), 0, cu_stream,
        (const half*)x_f16, (const half*)block_proto_f16, d_scores, nb, hidden_dim);
    if (err != cudaSuccess) {
        return ES_ERR_CUDA;
    }

    err = es_internal::launch_kernel_pdl(
        mtp_select_top_blocks_kernel,
        dim3(1, 1, 1), dim3(256, 1, 1), 0, cu_stream,
        d_scores, pinned_blocks, num_pinned, out_hot_blocks, num_hot_blocks, nb);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
