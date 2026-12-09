// es_gdn_v2.cu — Gated Delta Net reference-faithful step/prefill/commit kernels.
#include <stdio.h>
// Implements the es_gdn_step_v2 ABI contract (es_kernels.h doc block; state-plane
// layout per ModelConfig::gdn_state_strides). Registry row 1.2 replaces the legacy
// staged path's three ABI defects: real per-v-head decay/beta from in_proj_a/b +
// A_log + dt_bias (legacy fabricated them from z-mean), per-(LAYER, slot) state
// addressing (legacy aliased one buffer across all 30 GDN layers), and the correct
// asymmetric k/v head unpack with separate z handled OUTSIDE this kernel — output
// here is the UNGATED delta-rule result; es_gdn_gated_rmsnorm_f16 applies silu(z)
// at the call site (double-gate fix, spec D4).
//
// Reference math (GDN_REFERENCE_SPEC.md §§2-4, transformers qwen3_next):
//   g_t   = -exp(A_log[h]) * softplus(a_t[h] + dt_bias[h])     (fp32, per v-head)
//   beta  = sigmoid(b_t[h])                                     (fp32, per v-head)
//   conv: causal depthwise K=4 over the q|k|v packed channels + SiLU (bias nil-safe)
//   q̂ = l2norm(conv_q, eps=1e-6) / sqrt(head_k_dim); k̂ = l2norm(conv_k, eps=1e-6)
//   per token: S <- S * exp(g); u = beta*(v - Sᵀ k̂); S += k̂ ⊗ u; o = S_updatedᵀ q̂
//   (o reads the UPDATED state — ref torch_recurrent_gated_delta_rule)
// Recurrence/accumulation is fp32 end to end; f16 only at tensor boundaries.
//
// Column order: FLAT blocks q_all | k_all | v_all (contract; per exllamav3
// qwen3_next conv-channel note). The unresolved intra-block group-major-vs-flat
// question is G-T2's; if it lands group-major, the fix rides this kernel's column
// mapping functions only (q_col/k_col/v_col) — call site and layout stay.
//
// Block model: grid (bsz, num_v_heads); block = head_v_dim threads. Thread j owns
// state column S[:, j] (head_k_dim f32 registers); q/k channels are convolved
// redundantly by the group_factor v-head blocks sharing a q/k head (cheap at 2).
#include "es_kernels.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

constexpr int GDN_K = 4;        // causal conv width (linear_conv_kernel_dim)
constexpr int GDN_MAX_D = 128;  // max head dim (register/shared sizing)
// R-8 item-2 (2026-12-09): server path uploads A_log/dt_bias into 64-slot f32
// bands (256 B/layer act-region carve, qwen4_exp.v init_device_arenas); the
// kernel contract caps v-heads at that band capacity so an over-wide geometry
// fails at the ABI boundary instead of reading past the band.
constexpr int GDN_MAX_V_HEADS = 64;

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

__device__ __forceinline__ float block_sum_f(float val, float* sh_warps, int num_warps) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, mask);
    }
    if (lane == 0) {
        sh_warps[warp_id] = val;
    }
    __syncthreads();
    if (warp_id == 0) {
        float total = (lane < num_warps) ? sh_warps[lane] : 0.0f;
        for (int mask = 16; mask > 0; mask >>= 1) {
            total += __shfl_xor_sync(0xFFFFFFFFu, total, mask);
        }
        if (lane == 0) sh_warps[0] = total;
    }
    __syncthreads();
    return sh_warps[0];
}

// Flat [q_all | k_all | v_all] channel mapping (contract column order).
__device__ __forceinline__ int q_col(int kg, int i, int k_heads, int k_dim) {
    return kg * k_dim + i;
}
__device__ __forceinline__ int k_col(int kg, int i, int k_heads, int k_dim) {
    return k_heads * k_dim + kg * k_dim + i;
}
__device__ __forceinline__ int v_col(int h, int j, int k_heads, int k_dim, int v_dim) {
    return 2 * k_heads * k_dim + h * v_dim + j;
}

// ---------------------------------------------------------------------------
// Commit: promote stage -> base for every GDN layer of each active row's slot.
// grid = (bsz), block = 256. Plane bases + derived per-(layer, slot) strides.
// ---------------------------------------------------------------------------
__global__ void gdn_v2_commit_kernel(
    half* __restrict__ base_conv, float* __restrict__ base_ssm,
    const half* __restrict__ stage_conv, const float* __restrict__ stage_ssm,
    const int32_t* __restrict__ d_slots,
    int32_t slots, int32_t num_gdn_layers,
    int64_t conv_per_ls, int64_t ssm_per_ls)
{
    int b = blockIdx.x;
    int slot = d_slots ? d_slots[b] : b;
    if (slot < 0 || slot >= slots) return;
    for (int L = 0; L < num_gdn_layers; ++L) {
        int64_t ls = (int64_t)L * slots + slot;
        const half* cs = stage_conv + ls * conv_per_ls;
        half*       cd = base_conv  + ls * conv_per_ls;
        for (int64_t o = threadIdx.x; o < conv_per_ls; o += blockDim.x) cd[o] = cs[o];
        const float* ss = stage_ssm + ls * ssm_per_ls;
        float*       sd = base_ssm  + ls * ssm_per_ls;
        for (int64_t o = threadIdx.x; o < ssm_per_ls; o += blockDim.x) sd[o] = ss[o];
    }
}

// ---------------------------------------------------------------------------
// Step/prefill kernel: one block per (row b, v-head h); blockDim.x = v_dim.
// ---------------------------------------------------------------------------
__global__ void gdn_v2_step_kernel(
    const half* __restrict__ qkv,
    const half* __restrict__ conv_w,
    const half* __restrict__ conv_b,          // nil => bias zero
    const half* __restrict__ src_conv, const float* __restrict__ src_ssm,
    half* __restrict__ dst_conv, float* __restrict__ dst_ssm,
    const half* __restrict__ a_proj,          // [rows, v_heads] f16 (in_proj_a out)
    const half* __restrict__ b_proj,          // [rows, v_heads] f16 (in_proj_b out)
    const float* __restrict__ A_log,          // [v_heads] f32
    const float* __restrict__ dt_bias,        // [v_heads] f32
    const int32_t* __restrict__ d_slots,
    half* __restrict__ out,                   // [rows, v_heads*v_dim] f16, UNGATED
    int32_t seqlen,
    int32_t k_heads, int32_t k_dim,
    int32_t v_heads, int32_t v_dim,
    int32_t group_factor,
    int64_t conv_per_ls, int64_t ssm_per_ls,
    int32_t slots, int32_t layer_idx)
{
    extern __shared__ float smem[];
    float* sh_q = smem;                       // [k_dim]
    float* sh_k = smem + k_dim;               // [k_dim]
    float* sh_scalar = smem + 2 * k_dim;      // [0]=decay [1]=beta
    float* sh_warps = smem + 2 * k_dim + 2;   // [32]

    int b = blockIdx.x;
    int h = blockIdx.y;
    int j = threadIdx.x;                      // v channel within head
    int kg = h / group_factor;                // q/k head shared by this group
    int num_warps = (blockDim.x + 31) >> 5;
    bool active = (j < v_dim);

    int slot = d_slots ? d_slots[b] : b;
    bool live = active && slot >= 0 && slot < slots;

    int width = 2 * k_heads * k_dim + v_heads * v_dim;
    int64_t ls = (int64_t)layer_idx * slots + slot;

    int cvc = v_col(h, j, k_heads, k_dim, v_dim);
    int qci = q_col(kg, j, k_heads, k_dim);
    int kci = k_col(kg, j, k_heads, k_dim);

    // Sliding conv windows: last-4 inputs including current, [channel][GDN_K].
    float cv[GDN_K] = {0, 0, 0, 0};
    float cq[GDN_K] = {0, 0, 0, 0}, ck[GDN_K] = {0, 0, 0, 0};

    float wv[GDN_K] = {1, 0, 0, 0};
    float wq[GDN_K] = {1, 0, 0, 0}, wk[GDN_K] = {1, 0, 0, 0};
    float bv = 0.0f, bq = 0.0f, bk = 0.0f;
    if (live) {
        const half* wr = conv_w + (int64_t)cvc * GDN_K;
        for (int p = 0; p < GDN_K; ++p) wv[p] = __half2float(wr[p]);
        if (j < k_dim) {
            const half* qwr = conv_w + (int64_t)qci * GDN_K;
            const half* kwr = conv_w + (int64_t)kci * GDN_K;
            for (int p = 0; p < GDN_K; ++p) {
                wq[p] = __half2float(qwr[p]);
                wk[p] = __half2float(kwr[p]);
            }
        }
        if (conv_b) {
            bv = __half2float(conv_b[cvc]);
            if (j < k_dim) { bq = __half2float(conv_b[qci]); bk = __half2float(conv_b[kci]); }
        }
    }

    float s_reg[GDN_MAX_D];
    // ssm_rel is the in-slab column index; ssm_col adds the slab offset for
    // whole-plane addressing (dst). Reads use an already-advancing src base.
    const int64_t ssm_rel = ((int64_t)h * k_dim) * v_dim + j;
    const int64_t ssm_col = ls * ssm_per_ls + ssm_rel;
    for (int i = 0; i < GDN_MAX_D; ++i) s_reg[i] = 0.0f;

    if (live) {
        const half* cs = src_conv + ls * conv_per_ls;
        const float* ss = src_ssm + ls * ssm_per_ls;
        for (int p = 0; p < GDN_K; ++p) cv[p] = __half2float(cs[(int64_t)cvc * GDN_K + p]);
        if (j < k_dim) {
            for (int p = 0; p < GDN_K; ++p) {
                cq[p] = __half2float(cs[(int64_t)qci * GDN_K + p]);
                ck[p] = __half2float(cs[(int64_t)kci * GDN_K + p]);
            }
        }
        for (int i = 0; i < k_dim; ++i) s_reg[i] = ss[ssm_rel + (int64_t)i * v_dim];
    }

    float q_scale = rsqrtf((float)k_dim);
    int64_t out_row_dim = (int64_t)v_heads * v_dim;

    for (int t = 0; t < seqlen; ++t) {
        int64_t tok = (int64_t)b * seqlen + t;
        const half* row = qkv + tok * width;

        float xv = 0.0f, xq = 0.0f, xk = 0.0f;
        if (live) {
            xv = __half2float(row[v_col(h, j, k_heads, k_dim, v_dim)]);
            if (j < k_dim) {
                xq = __half2float(row[qci]);
                xk = __half2float(row[kci]);
            }
        }

        // Causal depthwise conv K=4 + SiLU.
        cv[0] = cv[1]; cv[1] = cv[2]; cv[2] = cv[3]; cv[3] = xv;
        cq[0] = cq[1]; cq[1] = cq[2]; cq[2] = cq[3]; cq[3] = xq;
        ck[0] = ck[1]; ck[1] = ck[2]; ck[2] = ck[3]; ck[3] = xk;
        float vv = (live && active) ? silu_f(((cv[0]*wv[0] + cv[1]*wv[1]) + (cv[2]*wv[2] + cv[3]*wv[3])) + bv) : 0.0f;
        float qv = (live && j < k_dim) ? silu_f(((cq[0]*wq[0] + cq[1]*wq[1]) + (cq[2]*wq[2] + cq[3]*wq[3])) + bq) : 0.0f;
        float kv = (live && j < k_dim) ? silu_f(((ck[0]*wk[0] + ck[1]*wk[1]) + (ck[2]*wk[2] + ck[3]*wk[3])) + bk) : 0.0f;

        // l2norm over head width (eps 1e-6); q additionally scaled 1/sqrt(k_dim).
        float qn = block_sum_f(qv * qv, sh_warps, num_warps);
        float kn = block_sum_f(kv * kv, sh_warps, num_warps);
        if (live && j < k_dim) {
            sh_q[j] = (qv * rsqrtf(qn + 1e-6f)) * q_scale;
            sh_k[j] = kv * rsqrtf(kn + 1e-6f);
        }
        __syncthreads();

        // Trained decay/beta (spec §3.2): thread 0 publishes, block reads.
        if (threadIdx.x == 0 && live) {
            float a_in = __half2float(a_proj[tok * v_heads + h]);
            float b_in = __half2float(b_proj[tok * v_heads + h]);
            float g    = -expf(A_log[h]) * softplus_f(a_in + dt_bias[h]);
            sh_scalar[0] = expf(g);
            sh_scalar[1] = sigmoid_f(b_in);
        }
        __syncthreads();
        float decay = sh_scalar[0];
        float beta  = sh_scalar[1];

        if (live && active) {
            float v_pred = 0.0f;
            #pragma unroll 4
            for (int i = 0; i < k_dim; ++i) {
                s_reg[i] *= decay;
                v_pred += s_reg[i] * sh_k[i];
            }
            float delta = beta * (vv - v_pred);
            float o_val = 0.0f;
            #pragma unroll 4
            for (int i = 0; i < k_dim; ++i) {
                float s_new = s_reg[i] + sh_k[i] * delta;
                s_reg[i] = s_new;
                o_val += s_new * sh_q[i];
            }
            out[tok * out_row_dim + (int64_t)h * v_dim + j] = __float2half(o_val);
        }
        __syncthreads();   // sh_q/sh_k reusable next token
    }

    // Persist conv windows + state column to the destination plane.
    if (live) {
        if (dst_conv) {
            half* wdst = dst_conv + ls * conv_per_ls;
            for (int p = 0; p < GDN_K; ++p) wdst[(int64_t)cvc * GDN_K + p] = __float2half(cv[p]);
            if (j < k_dim) {
                for (int p = 0; p < GDN_K; ++p) {
                    wdst[(int64_t)qci * GDN_K + p] = __float2half(cq[p]);
                    wdst[(int64_t)kci * GDN_K + p] = __float2half(ck[p]);
                }
            }
        }
        if (dst_ssm) {
            for (int i = 0; i < k_dim; ++i) dst_ssm[ssm_col + (int64_t)i * v_dim] = s_reg[i];
        }
    }
}

}  // namespace

extern "C" {

es_status_t es_gdn_step_v2(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode, es_stream_t stream)
{
    if (num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads > GDN_MAX_V_HEADS ||
        head_k_dim <= 0 || head_k_dim > GDN_MAX_D ||
        head_v_dim <= 0 || head_v_dim > GDN_MAX_D ||
        head_k_dim != head_v_dim ||                    // block model contracts equality
        slots <= 0 || num_gdn_layers <= 0 ||
        (group_factor <= 0 && group_factor != -1) ||   // -1 = uniform heads
        (group_factor > 0 && num_k_heads * group_factor != num_v_heads)) {
        return ES_ERR_INVALID_ARG;
    }
    int gf = group_factor > 0 ? group_factor : 1;
    if (layer_idx < 0 || layer_idx >= num_gdn_layers) return ES_ERR_INVALID_ARG;
    if (bsz <= 0) return ES_OK;

    int width = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
    int64_t conv_per_ls = (int64_t)width * GDN_K;      // halves
    int64_t ssm_per_ls  = (int64_t)num_v_heads * head_k_dim * head_v_dim;  // floats

    if (staged_mode == 3) {
        if (!base_conv_state || !base_ssm_state || !stage_conv_state || !stage_ssm_state) {
            return ES_ERR_INVALID_ARG;
        }
        gdn_v2_commit_kernel<<<(unsigned)bsz, 256, 0, (cudaStream_t)stream>>>(
            (half*)base_conv_state, (float*)base_ssm_state,
            (const half*)stage_conv_state, (const float*)stage_ssm_state,
            d_slots, slots, num_gdn_layers, conv_per_ls, ssm_per_ls);
        const cudaError_t err_c = cudaGetLastError();
        if (err_c != cudaSuccess) {
            fprintf(stderr, "[es_gdn_step_v2:commit] launch failed: %s\n", cudaGetErrorString(err_c));
            return ES_ERR_CUDA;
        }
        return ES_OK;
    }

    if (!qkv || !conv_w || !out || !a_proj || !b_proj || !A_log || !dt_bias ||
        !base_conv_state || !base_ssm_state) {
        return ES_ERR_INVALID_ARG;
    }
    if (seqlen <= 0) return ES_OK;
    if ((staged_mode == 1 || staged_mode == 2) && (!stage_conv_state || !stage_ssm_state)) {
        return ES_ERR_INVALID_ARG;
    }

    const half* src_conv = (staged_mode == 2) ? (const half*)stage_conv_state : (const half*)base_conv_state;
    const float* src_ssm = (staged_mode == 2) ? (const float*)stage_ssm_state : (const float*)base_ssm_state;
    half*  dst_conv = (staged_mode != 0) ? (half*)stage_conv_state : (half*)base_conv_state;
    float* dst_ssm  = (staged_mode != 0) ? (float*)stage_ssm_state : (float*)base_ssm_state;

    int threads = ((head_v_dim + 31) / 32) * 32;
    size_t smem_bytes = ((size_t)(2 * head_k_dim) + 2 + 32) * sizeof(float);
    dim3 grid((unsigned)bsz, (unsigned)num_v_heads, 1);
    dim3 block((unsigned)threads, 1, 1);
    gdn_v2_step_kernel<<<grid, block, smem_bytes, (cudaStream_t)stream>>>(
        (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
        src_conv, src_ssm, dst_conv, dst_ssm,
        (const half*)a_proj, (const half*)b_proj,
        (const float*)A_log, (const float*)dt_bias,
        d_slots, (half*)out, seqlen,
        num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
        conv_per_ls, ssm_per_ls, slots, layer_idx);
    const cudaError_t err_s = cudaGetLastError();
    if (err_s != cudaSuccess) {
        fprintf(stderr, "[es_gdn_step_v2:step] launch failed: %s\n", cudaGetErrorString(err_s));
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

}  // extern "C"
