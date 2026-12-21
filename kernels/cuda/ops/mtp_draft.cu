#include "es_kernels/ops.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

extern bool es_ops_try_fast_argmax_f32(
    const float* logits, int32_t* d_out_tokens, int32_t bsz,
    int32_t vocab_size, cudaStream_t stream);

namespace {

__device__ __forceinline__ void mtp_block_max_idx(
    float val, int32_t idx, float* sh_val, int32_t* sh_idx,
    int num_warps, float* out_val, int32_t* out_idx)
{
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, val, m);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, m);
        if (ov > val || (ov == val && oi >= 0 && (idx < 0 || oi < idx))) {
            val = ov;
            idx = oi;
        }
    }
    if (lane == 0) {
        sh_val[warp_id] = val;
        sh_idx[warp_id] = idx;
    }
    __syncthreads();
    if (warp_id == 0) {
        float wv = (lane < num_warps) ? sh_val[lane] : -INFINITY;
        int32_t wi = (lane < num_warps) ? sh_idx[lane] : -1;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, m);
            if (ov > wv || (ov == wv && oi >= 0 && (wi < 0 || oi < wi))) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            sh_val[0] = wv;
            sh_idx[0] = wi;
        }
    }
    __syncthreads();
    *out_val = sh_val[0];
    *out_idx = sh_idx[0];
}

// Coalesced warp-per-row MTP fusion projection:
// Grid: ((hidden_dim + 7) / 8, bsz, 1), Block: (32, 8, 1) (8 warps/CTA).
// Computes RMSNorm(hidden) and RMSNorm(tok_emb) once per CTA (cached in FP16 smem
// for hidden_dim <= 4096), then each warp computes one output column with 128-bit
// coalesced uint4 loads across [2 * hidden_dim].
__global__ __launch_bounds__(256) void mtp_fusion_proj_kernel(
    const half* __restrict__ hidden,
    const half* __restrict__ tok_emb,
    const half* __restrict__ proj_w,
    const half* __restrict__ norm_w,
    half* __restrict__ next_hidden,
    int32_t hidden_dim,
    float rms_eps)
{
    constexpr int MAX_SH_HALF = 4096;
    __shared__ float smem[2][8];
    alignas(16) __shared__ half sh_h[MAX_SH_HALF];
    alignas(16) __shared__ half sh_e[MAX_SH_HALF];

    const int b = (int)blockIdx.y;
    const int lane = (int)threadIdx.x;
    const int warp = (int)threadIdx.y;
    const int tid = warp * 32 + lane;
    const int64_t row_off = (int64_t)b * hidden_dim;
    const half* h_row = hidden + row_off;
    const half* e_row = tok_emb ? (tok_emb + row_off) : nullptr;

    const bool vec8_in = ((hidden_dim & 7) == 0) &&
                         ((reinterpret_cast<uintptr_t>(h_row) & 15u) == 0u) &&
                         (!e_row || ((reinterpret_cast<uintptr_t>(e_row) & 15u) == 0u)) &&
                         (!norm_w || ((reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u));

    float h_sq = 0.0f, e_sq = 0.0f;
    if (vec8_in) {
        const int vec_n = hidden_dim >> 3;
        const uint4* h4 = reinterpret_cast<const uint4*>(h_row);
        const uint4* e4 = reinterpret_cast<const uint4*>(e_row);
        for (int i = tid; i < vec_n; i += 256) {
            const uint4 hv = h4[i];
            const half2* hp = reinterpret_cast<const half2*>(&hv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(hp[j]);
                h_sq = fmaf(f.x, f.x, fmaf(f.y, f.y, h_sq));
            }
            if (e4) {
                const uint4 ev = e4[i];
                const half2* ep = reinterpret_cast<const half2*>(&ev);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __half22float2(ep[j]);
                    e_sq = fmaf(f.x, f.x, fmaf(f.y, f.y, e_sq));
                }
            }
        }
    } else {
        for (int d = tid; d < hidden_dim; d += 256) {
            float hv = __half2float(h_row[d]);
            float ev = e_row ? __half2float(e_row[d]) : 0.0f;
            h_sq = fmaf(hv, hv, h_sq);
            e_sq = fmaf(ev, ev, e_sq);
        }
    }

    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        h_sq += __shfl_xor_sync(0xFFFFFFFFu, h_sq, m);
        e_sq += __shfl_xor_sync(0xFFFFFFFFu, e_sq, m);
    }
    if (lane == 0) {
        smem[0][warp] = h_sq;
        smem[1][warp] = e_sq;
    }
    __syncthreads();
    float h_tot = (lane < 8) ? smem[0][lane] : 0.0f;
    float e_tot = (lane < 8) ? smem[1][lane] : 0.0f;
    #pragma unroll
    for (int m = 4; m > 0; m >>= 1) {
        h_tot += __shfl_xor_sync(0xFFFFFFFFu, h_tot, m);
        e_tot += __shfl_xor_sync(0xFFFFFFFFu, e_tot, m);
    }
    h_tot = __shfl_sync(0xFFFFFFFFu, h_tot, 0);
    e_tot = __shfl_sync(0xFFFFFFFFu, e_tot, 0);

    const float inv_h = rsqrtf(h_tot / (float)hidden_dim + rms_eps);
    const float inv_e = e_row ? rsqrtf(e_tot / (float)hidden_dim + rms_eps) : 0.0f;

    const bool use_sh = (hidden_dim <= MAX_SH_HALF);
    if (use_sh) {
        if (vec8_in) {
            const int vec_n = hidden_dim >> 3;
            const uint4* h4 = reinterpret_cast<const uint4*>(h_row);
            const uint4* e4 = reinterpret_cast<const uint4*>(e_row);
            const uint4* n4 = reinterpret_cast<const uint4*>(norm_w);
            uint4* sh_h4 = reinterpret_cast<uint4*>(sh_h);
            uint4* sh_e4 = reinterpret_cast<uint4*>(sh_e);
            for (int i = tid; i < vec_n; i += 256) {
                const uint4 hv = h4[i];
                const uint4 ev = e4 ? e4[i] : make_uint4(0u, 0u, 0u, 0u);
                const uint4 nv = n4 ? n4[i] : make_uint4(0u, 0u, 0u, 0u);
                const half2* hp = reinterpret_cast<const half2*>(&hv);
                const half2* ep = reinterpret_cast<const half2*>(&ev);
                const half2* np = reinterpret_cast<const half2*>(&nv);
                half2 oh[4], oe[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 hf = __half22float2(hp[j]);
                    const float2 nf = n4 ? __half22float2(np[j]) : make_float2(1.0f, 1.0f);
                    oh[j] = __floats2half2_rn(hf.x * inv_h * nf.x, hf.y * inv_h * nf.y);
                    if (e4) {
                        const float2 ef = __half22float2(ep[j]);
                        oe[j] = __floats2half2_rn(ef.x * inv_e * nf.x, ef.y * inv_e * nf.y);
                    } else {
                        oe[j] = __float2half2_rn(0.0f);
                    }
                }
                sh_h4[i] = *reinterpret_cast<const uint4*>(oh);
                sh_e4[i] = *reinterpret_cast<const uint4*>(oe);
            }
        } else {
            for (int d = tid; d < hidden_dim; d += 256) {
                float nw = norm_w ? __half2float(norm_w[d]) : 1.0f;
                sh_h[d] = __float2half_rn(__half2float(h_row[d]) * inv_h * nw);
                sh_e[d] = e_row ? __float2half_rn(__half2float(e_row[d]) * inv_e * nw) : __float2half_rn(0.0f);
            }
        }
        __syncthreads();
    }

    const int col = (int)blockIdx.x * 8 + warp;
    if (col >= hidden_dim) return;

    const int64_t proj_stride = (int64_t)2 * hidden_dim;
    const half* w_col = proj_w + (int64_t)col * proj_stride;
    const half* w_e = w_col + hidden_dim;
    const bool vec8_w = ((hidden_dim & 7) == 0) && ((reinterpret_cast<uintptr_t>(w_col) & 15u) == 0u);

    float acc = 0.0f;
    if (use_sh && vec8_w) {
        const int vec_n = hidden_dim >> 3;
        const uint4* sh_h4 = reinterpret_cast<const uint4*>(sh_h);
        const uint4* sh_e4 = reinterpret_cast<const uint4*>(sh_e);
        const uint4* wh4 = reinterpret_cast<const uint4*>(w_col);
        const uint4* we4 = reinterpret_cast<const uint4*>(w_e);
        for (int i = lane; i < vec_n; i += 32) {
            const uint4 hv = sh_h4[i];
            const uint4 wh = __ldcs(wh4 + i);
            const half2* hp = reinterpret_cast<const half2*>(&hv);
            const half2* whp = reinterpret_cast<const half2*>(&wh);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 hf = __half22float2(hp[j]);
                const float2 wf = __half22float2(whp[j]);
                acc = fmaf(hf.x, wf.x, fmaf(hf.y, wf.y, acc));
            }
            if (e_row) {
                const uint4 ev = sh_e4[i];
                const uint4 we = __ldcs(we4 + i);
                const half2* ep = reinterpret_cast<const half2*>(&ev);
                const half2* wep = reinterpret_cast<const half2*>(&we);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 ef = __half22float2(ep[j]);
                    const float2 wf = __half22float2(wep[j]);
                    acc = fmaf(ef.x, wf.x, fmaf(ef.y, wf.y, acc));
                }
            }
        }
    } else if (use_sh) {
        for (int k = lane; k < hidden_dim; k += 32) {
            acc = fmaf(__half2float(sh_h[k]), __half2float(w_col[k]), acc);
            if (e_row) {
                acc = fmaf(__half2float(sh_e[k]), __half2float(w_e[k]), acc);
            }
        }
    } else if (vec8_in && vec8_w) {
        const int vec_n = hidden_dim >> 3;
        const uint4* h4 = reinterpret_cast<const uint4*>(h_row);
        const uint4* e4 = reinterpret_cast<const uint4*>(e_row);
        const uint4* n4 = reinterpret_cast<const uint4*>(norm_w);
        const uint4* wh4 = reinterpret_cast<const uint4*>(w_col);
        const uint4* we4 = reinterpret_cast<const uint4*>(w_e);
        for (int i = lane; i < vec_n; i += 32) {
            const uint4 hv = h4[i];
            const uint4 nv = n4 ? n4[i] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 wh = __ldcs(wh4 + i);
            const half2* hp = reinterpret_cast<const half2*>(&hv);
            const half2* np = reinterpret_cast<const half2*>(&nv);
            const half2* whp = reinterpret_cast<const half2*>(&wh);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 hf = __half22float2(hp[j]);
                const float2 nf = n4 ? __half22float2(np[j]) : make_float2(1.0f, 1.0f);
                const float2 wf = __half22float2(whp[j]);
                acc = fmaf(hf.x * inv_h * nf.x, wf.x, fmaf(hf.y * inv_h * nf.y, wf.y, acc));
            }
            if (e4) {
                const uint4 ev = e4[i];
                const uint4 we = __ldcs(we4 + i);
                const half2* ep = reinterpret_cast<const half2*>(&ev);
                const half2* wep = reinterpret_cast<const half2*>(&we);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 ef = __half22float2(ep[j]);
                    const float2 nf = n4 ? __half22float2(np[j]) : make_float2(1.0f, 1.0f);
                    const float2 wf = __half22float2(wep[j]);
                    acc = fmaf(ef.x * inv_e * nf.x, wf.x, fmaf(ef.y * inv_e * nf.y, wf.y, acc));
                }
            }
        }
    } else {
        for (int k = lane; k < hidden_dim; k += 32) {
            float nw = norm_w ? __half2float(norm_w[k]) : 1.0f;
            float hv = __half2float(h_row[k]) * inv_h * nw;
            acc = fmaf(hv, __half2float(w_col[k]), acc);
            if (e_row) {
                float ev = __half2float(e_row[k]) * inv_e * nw;
                acc = fmaf(ev, __half2float(w_e[k]), acc);
            }
        }
    }

    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    }
    if (lane == 0) {
        next_hidden[row_off + col] = __float2half_rn(acc);
    }
}

__global__ __launch_bounds__(256) void mtp_lm_head_kernel(
    const half* __restrict__ next_hidden,
    const half* __restrict__ lm_head_w,
    float* __restrict__ logits_out,
    int32_t hidden_dim,
    int32_t vocab_size)
{
    int b = blockIdx.y;
    int v = blockIdx.x * blockDim.y + threadIdx.y;
    if (v >= vocab_size) return;

    int lane = threadIdx.x;
    const half* h_row = next_hidden + (int64_t)b * hidden_dim;
    const half* w_row = lm_head_w + (int64_t)v * hidden_dim;
    float acc = 0.0f;
    if (((hidden_dim & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(h_row) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u)) {
        const int vec_n = hidden_dim >> 3;
        const uint4* h4 = reinterpret_cast<const uint4*>(h_row);
        const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
        for (int i = lane; i < vec_n; i += 32) {
            const uint4 hv = __ldg(h4 + i);
            const uint4 wv = __ldcs(w4 + i);
            const half2* hp = reinterpret_cast<const half2*>(&hv);
            const half2* wp = reinterpret_cast<const half2*>(&wv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 hf = __half22float2(hp[j]);
                const float2 wf = __half22float2(wp[j]);
                acc = fmaf(hf.x, wf.x, fmaf(hf.y, wf.y, acc));
            }
        }
    } else {
        for (int k = lane; k < hidden_dim; k += 32) {
            acc = fmaf(__half2float(h_row[k]), __half2float(w_row[k]), acc);
        }
    }
    for (int m = 16; m > 0; m >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    }
    if (lane == 0) {
        logits_out[(int64_t)b * vocab_size + v] = acc;
    }
}

__global__ void mtp_argmax_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ draft_tok_out,
    int32_t vocab_size)
{
    __shared__ float sh_warps[32];
    __shared__ int32_t sh_idx[32];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int num_warps = blockDim.x >> 5;
    const float* row = logits + (int64_t)b * vocab_size;
    float best_v = -INFINITY;
    int32_t best_i = -1;
    auto update_best = [&](float lv, int32_t idx) {
        if (!isnan(lv) && (lv > best_v || (lv == best_v && (best_i < 0 || idx < best_i)))) {
            best_v = lv;
            best_i = idx;
        }
    };
    if ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) {
        const int vec_n = vocab_size >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i = tid; i < vec_n; i += blockDim.x) {
            const float4 v4 = row4[i];
            const int32_t base = i << 2;
            update_best(v4.x, base + 0);
            update_best(v4.y, base + 1);
            update_best(v4.z, base + 2);
            update_best(v4.w, base + 3);
        }
        for (int v = (vec_n << 2) + tid; v < vocab_size; v += blockDim.x) {
            update_best(row[v], v);
        }
    } else {
        for (int v = tid; v < vocab_size; v += blockDim.x) {
            update_best(row[v], v);
        }
    }
    float gmax = -INFINITY;
    int32_t gid = -1;
    mtp_block_max_idx(best_v, best_i, sh_warps, sh_idx, num_warps, &gmax, &gid);
    if (tid == 0) draft_tok_out[b] = (gid >= 0) ? gid : 0;
}

}  // namespace

extern "C" {

es_status_t es_mtp_draft_step(
    const void* hidden, const void* tok_emb, const void* proj_w,
    const void* norm_w, const void* lm_head_w, void* next_hidden_out,
    float* logits_out, int32_t* draft_tok_out, int32_t bsz,
    int32_t hidden_dim, int32_t vocab_size, float rms_eps,
    es_stream_t stream)
{
    if (!hidden || !proj_w || !next_hidden_out || hidden_dim <= 0) return ES_ERR_INVALID_ARG;
    if (bsz <= 0) return ES_OK;

    dim3 proj_block(32, 8, 1);
    dim3 proj_grid((unsigned)((hidden_dim + 7) / 8), (unsigned)bsz, 1);
    mtp_fusion_proj_kernel<<<proj_grid, proj_block, 0, (cudaStream_t)stream>>>(
        (const half*)hidden, (const half*)tok_emb, (const half*)proj_w,
        (const half*)norm_w, (half*)next_hidden_out, hidden_dim, rms_eps);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    if (lm_head_w && logits_out && vocab_size > 0) {
        dim3 block(32, 8, 1);
        dim3 grid((unsigned)((vocab_size + 7) / 8), (unsigned)bsz, 1);
        mtp_lm_head_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
            (const half*)next_hidden_out, (const half*)lm_head_w, logits_out,
            hidden_dim, vocab_size);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

        if (draft_tok_out) {
            if (!es_ops_try_fast_argmax_f32(
                    logits_out, draft_tok_out, bsz, vocab_size, (cudaStream_t)stream)) {
                mtp_argmax_kernel<<<(unsigned)bsz, 256, 0, (cudaStream_t)stream>>>(
                    logits_out, draft_tok_out, vocab_size);
            }
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        }
    }
    return ES_OK;
}

}  // extern "C"
