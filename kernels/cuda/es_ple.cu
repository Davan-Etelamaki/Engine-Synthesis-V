#include "es_kernels.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

/*
 * R-10 item-1: GPU-side PLE injection (kills the per-step blocking streams
 * D2H/H2D pair and the host matmul/norm/conv1d emulation, which is what kept
 * CUDA graphs disabled whenever PLE was loaded). Mirrors, formula-for-formula,
 * the host reference Qwen4ExpModel.execute_ple_injection_cpu: per-sequence
 * segmentation (uniform rows-per-sequence, slot ids one per sequence), RMS
 * gate over key/query halves, sigmoid-sqrt gating, dilated causal conv1d over
 * the per-slot gated history, per-slot sliding state. Float accumulation
 * order differs from the sequential host loops (cos-similarity grading, not
 * bit-exactness, is the contract for this path).
 *
 * Layout contracts (elements):
 *   streams / key / gated : [rows][hc_mult*hidden_dim]
 *   val / emb             : [rows][hidden_dim], [rows][ple_dim]
 *   state / state_next    : [slot][win][hc_mult*hidden_dim]
 *   slot_ids              : [nseg]
 * norm_* / conv_w are f16 deltas: effective weight = 1.0f + w, with the
 * host's length guards reproduced via the *_len parameters.
 */

namespace {

__device__ __forceinline__ float ple_block_sum(float val, float* sh_warps, int num_warps) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    for (int m = 16; m > 0; m >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, m);
    }
    if (lane == 0) sh_warps[warp_id] = val;
    __syncthreads();
    if (warp_id == 0) {
        float t = (lane < num_warps) ? sh_warps[lane] : 0.0f;
        for (int m = 16; m > 0; m >>= 1) {
            t += __shfl_xor_sync(0xFFFFFFFFu, t, m);
        }
        if (lane == 0) sh_warps[0] = t;
    }
    __syncthreads();
    return sh_warps[0];
}

// Phase A: key/val projections. One warp computes one output element with the
// K (ple_dim) contraction distributed across lanes. grid.(x=row, y=output tile).
__global__ void ple_proj_kernel(
    const float* __restrict__ emb,
    const half* __restrict__ key_w,
    const half* __restrict__ val_w,
    float* __restrict__ key_out,
    float* __restrict__ val_out,
    int32_t ple_dim,
    int32_t hc_hidden,
    int32_t hidden_dim)
{
    int row = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t o = (int64_t)blockIdx.y * (int64_t)(blockDim.x >> 5) + (int64_t)warp;
    const half* w;
    float* outp;
    if (o < (int64_t)hc_hidden) {
        w = key_w + o * (int64_t)ple_dim;
        outp = key_out + (int64_t)row * hc_hidden + o;
    } else {
        int64_t vv = o - (int64_t)hc_hidden;
        if (vv >= (int64_t)hidden_dim) return;
        w = val_w + vv * (int64_t)ple_dim;
        outp = val_out + (int64_t)row * hidden_dim + vv;
    }
    const float* erow = emb + (int64_t)row * ple_dim;
    float acc = 0.0f;
    for (int k = lane; k < ple_dim; k += 32) {
        acc += erow[k] * __half2float(__ldg(w + k));
    }
    for (int m = 16; m > 0; m >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    }
    if (lane == 0) *outp = acc;
}

// Phase B: per-half RMS norms, gated attention score, sigmoid-sqrt gate,
// value injection into streams, and the gated-history rows for this segment.
// grid.x = rows; one block per row, hc_mult halves processed in sequence.
__global__ void ple_gate_kernel(
    float* __restrict__ streams,
    const float* __restrict__ key,
    const float* __restrict__ val,
    const half* __restrict__ norm_key,
    const half* __restrict__ norm_qry,
    const half* __restrict__ norm_cnv,
    float* __restrict__ gated,
    int32_t hidden_dim,
    int32_t hc_hidden,
    int32_t hc_mult,
    int32_t norm_key_len,
    int32_t norm_qry_len,
    int32_t norm_cnv_len,
    float eps,
    float gate_scale)
{
    __shared__ float sh_warps[32];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int num_warps = (blockDim.x + 31) >> 5;
    int64_t v_base = (int64_t)row * hidden_dim;

    for (int h = 0; h < hc_mult; h++) {
        int64_t base = (int64_t)h * hidden_dim;
        int64_t s_base = (int64_t)row * hc_hidden + base;
        float sq_k = 0.0f;
        float sq_q = 0.0f;
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            float kv = key[s_base + d];
            float qv = streams[s_base + d];
            sq_k += kv * kv;
            sq_q += qv * qv;
        }
        sq_k = ple_block_sum(sq_k, sh_warps, num_warps);
        sq_q = ple_block_sum(sq_q, sh_warps, num_warps);
        float inv_k = 1.0f / sqrtf(sq_k / (float)hidden_dim + eps);
        float inv_q = 1.0f / sqrtf(sq_q / (float)hidden_dim + eps);
        float dot = 0.0f;
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            float nk_w = (base + d < norm_key_len) ? 1.0f + __half2float(norm_key[base + d]) : 1.0f;
            float nq_w = (base + d < norm_qry_len) ? 1.0f + __half2float(norm_qry[base + d]) : 1.0f;
            float kn = key[s_base + d] * inv_k * nk_w;
            float qn = streams[s_base + d] * inv_q * nq_w;
            dot += qn * kn;
        }
        dot = ple_block_sum(dot, sh_warps, num_warps);
        float g = dot * gate_scale;
        float ag = fabsf(g) > 1e-6f ? fabsf(g) : 1e-6f;
        float sq_g = sqrtf(ag);
        float ss = g < 0.0f ? -sq_g : (g > 0.0f ? sq_g : 0.0f);
        float sig = 1.0f / (1.0f + expf(-ss));
        float sq_c = 0.0f;
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            float gv = sig * val[v_base + d];
            streams[s_base + d] += gv;
            sq_c += gv * gv;
        }
        sq_c = ple_block_sum(sq_c, sh_warps, num_warps);
        float inv_c = 1.0f / sqrtf(sq_c / (float)hidden_dim + eps);
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            float gv = sig * val[v_base + d];
            float nc_w = (base + d < norm_cnv_len) ? 1.0f + __half2float(norm_cnv[base + d]) : 1.0f;
            gated[s_base + d] = gv * inv_c * nc_w;
        }
        __syncthreads();
    }
}

// Phase C: dilated causal conv1d over [per-slot history | segment rows], SiLU,
// accumulate into streams. Elementwise: grid.(x=channel tile, y=row).
__global__ void ple_conv_kernel(
    float* __restrict__ streams,
    const float* __restrict__ gated,
    const float* __restrict__ state,
    const half* __restrict__ conv_w,
    const int32_t* __restrict__ slot_ids,
    int32_t rps,
    int32_t hc_hidden,
    int32_t k_sz,
    int32_t dilation,
    int32_t win)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_hidden) return;
    int r = blockIdx.y;
    int si = r / rps;
    int lr = r - si * rps;
    int slot = slot_ids[si];
    float sum = 0.0f;
    for (int tap = 0; tap < k_sz; tap++) {
        int src = lr - (k_sz - 1 - tap) * dilation;
        const float* cell;
        if (src >= 0) {
            cell = gated + ((int64_t)si * rps + src) * hc_hidden + c;
        } else {
            int st = win + src;
            if (st < 0) continue;
            cell = state + (((int64_t)slot * win + st) * hc_hidden) + c;
        }
        sum += *cell * __half2float(conv_w[c * k_sz + tap]);
    }
    streams[(int64_t)r * hc_hidden + c] += sum / (1.0f + expf(-sum));
}

// Phase D: rotate per-slot sliding state. new[t] = value at virtual row
// (rps - win + t) of the concatenated [old state | segment] sequence.
// grid.(x=window tile, y=segment). Writes into the NEXT arena (no in-place
// permutation hazards); the launcher copies touched slots back.
__global__ void ple_state_update_kernel(
    float* __restrict__ next,
    const float* __restrict__ state,
    const float* __restrict__ gated,
    const int32_t* __restrict__ slot_ids,
    int32_t rps,
    int32_t win,
    int32_t hc_hidden)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)win * hc_hidden) return;
    int si = blockIdx.y;
    int64_t slot = (int64_t)slot_ids[si];
    int t = (int)(idx / hc_hidden);
    int c = (int)(idx % hc_hidden);
    int v = (int)rps - (int)win + t;
    float val;
    if (v >= 0) {
        val = gated[((int64_t)si * rps + v) * hc_hidden + c];
    } else {
        val = state[(slot * win + (win + v)) * hc_hidden + c];
    }
    next[(slot * win + t) * hc_hidden + c] = val;
}

}  // namespace

extern "C" {

es_status_t es_ple_inject_f32(
    float* streams_f32, const float* ple_emb,
    const void* key_proj, const void* val_proj,
    const void* norm_key, const void* norm_qry, const void* norm_cnv,
    const void* conv1d,
    float* tmp_key, float* tmp_val, float* tmp_gated,
    float* state, float* state_next, const int32_t* slot_ids,
    int32_t rows, int32_t rps, int32_t nseg,
    int32_t ple_dim, int32_t hidden_dim, int32_t hc_mult,
    int32_t win, int32_t k_sz, int32_t dilation,
    int32_t norm_key_len, int32_t norm_qry_len, int32_t norm_cnv_len, int32_t conv_len,
    float eps, float gate_scale,
    es_stream_t stream)
{
    if (!streams_f32 || !ple_emb || !key_proj || !val_proj || !tmp_key || !tmp_val ||
        !tmp_gated || !state || !state_next || !slot_ids) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0 || nseg <= 0 || rps <= 0 || rows != rps * nseg) return ES_ERR_INVALID_ARG;
    if (ple_dim <= 0 || hidden_dim <= 0 || hc_mult <= 0) return ES_ERR_INVALID_ARG;
    int32_t hc_hidden = hc_mult * hidden_dim;
    cudaStream_t s = (cudaStream_t)stream;

    int64_t out_total = (int64_t)hc_hidden + hidden_dim;
    int32_t warps_per_block = 8;
    int64_t tiles_a = (out_total + warps_per_block - 1) / warps_per_block;
    dim3 grid_a((unsigned)rows, (unsigned)tiles_a);
    ple_proj_kernel<<<grid_a, 256, 0, s>>>(
        ple_emb, (const half*)key_proj, (const half*)val_proj,
        tmp_key, tmp_val, ple_dim, hc_hidden, hidden_dim);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    ple_gate_kernel<<<(unsigned)rows, 256, 0, s>>>(
        streams_f32, tmp_key, tmp_val,
        (const half*)norm_key, (const half*)norm_qry, (const half*)norm_cnv,
        tmp_gated, hidden_dim, hc_hidden, hc_mult,
        norm_key_len, norm_qry_len, norm_cnv_len, eps, gate_scale);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    if (k_sz > 0 && conv1d && conv_len >= hc_hidden * k_sz) {
        dim3 grid_c((unsigned)((hc_hidden + 255) / 256), (unsigned)rows);
        ple_conv_kernel<<<grid_c, 256, 0, s>>>(
            streams_f32, tmp_gated, state, (const half*)conv1d, slot_ids,
            rps, hc_hidden, k_sz, dilation, win);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
    }

    if (win > 0) {
        int64_t win_elems = (int64_t)win * hc_hidden;
        dim3 grid_d((unsigned)((win_elems + 255) / 256), (unsigned)nseg);
        ple_state_update_kernel<<<grid_d, 256, 0, s>>>(
            state_next, state, tmp_gated, slot_ids, rps, win, hc_hidden);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        for (int32_t si = 0; si < nseg; si++) {
            int32_t slot = slot_ids[si];
            cudaMemcpyAsync(state + (int64_t)slot * win_elems,
                            state_next + (int64_t)slot * win_elems,
                            (size_t)win_elems * sizeof(float),
                            cudaMemcpyDeviceToDevice, s);
        }
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
    }
    return ES_OK;
}

}  // extern "C"
