#include "gdn/core/gdn_common.cuh"
#include "common/es_pdl.cuh"
#include "common/es_stream_scratch.cuh"
#include <mutex>

namespace {

constexpr int GDN_DEC_V_TILE = 32;
constexpr int GDN_DEC_K_WARPS = 4;
constexpr int GDN_DEC_K_SLICE = GDN_MAX_D / GDN_DEC_K_WARPS;
constexpr int GDN_QK_DONE_CAP = 1024;
constexpr int GDN_VHEAD_DONE_CAP = 512;
constexpr float GDN_DEC_HAD128_SCALE = 0.08838834764831845f;  // 1 / sqrt(128)

struct GdnDecodeScratch {
    int qk_done[GDN_QK_DONE_CAP];
    int32_t vhead_done[GDN_VHEAD_DONE_CAP];
    alignas(16) half y_scratch[GDN_VHEAD_DONE_CAP * 128];
};

static GdnDecodeScratch* get_gdn_dec_scratch(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_retired[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<GdnDecodeScratch>(
        s_slots, s_retired, s_mu, nullptr, 0u, 1u, true, stream);
}

__device__ __forceinline__ void gdn_dec_shuffle_had_f4x32(
    float& h0, float& h1, float& h2, float& h3, const int lane_id)
{
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        const float sign = (lane_id & i) ? -1.0f : 1.0f;
        h0 = fmaf(sign, h0, __shfl_xor_sync(0xFFFFFFFFu, h0, i));
        h1 = fmaf(sign, h1, __shfl_xor_sync(0xFFFFFFFFu, h1, i));
        h2 = fmaf(sign, h2, __shfl_xor_sync(0xFFFFFFFFu, h2, i));
        h3 = fmaf(sign, h3, __shfl_xor_sync(0xFFFFFFFFu, h3, i));
    }
}

__device__ __forceinline__ float gdn_dec_silu_f(float x) {
    return __fdividef(x, 1.0f + __expf(-x));
}

__device__ __forceinline__ float gdn_dec_sigmoid_f(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

// Evict-first streaming scalar loads/stores for V-coalesced GDN recurrent SSM state.
__device__ __forceinline__ half gdn_dec_ldcs_h(const half* ptr) {
    return __ldcs(ptr);
}

__device__ __forceinline__ float gdn_dec_ldcs_f(const float* ptr) {
    return __ldcs(ptr);
}

__device__ __forceinline__ void gdn_dec_stcs_u16(half* ptr, unsigned short bits) {
    asm volatile("st.global.cs.b16 [%0], %1;" :: "l"(ptr), "h"(bits) : "memory");
}

__device__ __forceinline__ void gdn_dec_stcs_f(float* ptr, float v) {
    asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(ptr), "f"(v) : "memory");
}

template <bool ALIGNED = false>
__device__ __forceinline__ void load_conv4_h2(const half* ptr, half2& h0, half2& h1) {
    if (ALIGNED || (((uintptr_t)ptr & 7u) == 0u)) {
        uint2 raw = *reinterpret_cast<const uint2*>(ptr);
        h0 = *reinterpret_cast<const half2*>(&raw.x);
        h1 = *reinterpret_cast<const half2*>(&raw.y);
    } else {
        h0 = __halves2half2(ptr[0], ptr[1]);
        h1 = __halves2half2(ptr[2], ptr[3]);
    }
}

template <bool ALIGNED = false>
__device__ __forceinline__ void store_conv4_h2(half* ptr, half2 h0, half2 h1) {
    if (ALIGNED || (((uintptr_t)ptr & 7u) == 0u)) {
        uint2 raw;
        raw.x = *reinterpret_cast<const uint32_t*>(&h0);
        raw.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(ptr) = raw;
    } else {
        ptr[0] = __low2half(h0);
        ptr[1] = __high2half(h0);
        ptr[2] = __low2half(h1);
        ptr[3] = __high2half(h1);
    }
}

__device__ __forceinline__ float conv4_shift_dot_f32(
    half2& c0, half2& c1, half2 w0, half2 w1, half x_new, float bias)
{
    c0 = __halves2half2(__high2half(c0), __low2half(c1));
    c1 = __halves2half2(__high2half(c1), x_new);
    float2 fc0 = __half22float2(c0);
    float2 fc1 = __half22float2(c1);
    float2 fw0 = __half22float2(w0);
    float2 fw1 = __half22float2(w1);
    float s0 = fmaf(fc0.x, fw0.x, bias);
    float s1 = fc0.y * fw0.y;
    s0 = fmaf(fc1.x, fw1.x, s0);
    s1 = fmaf(fc1.y, fw1.y, s1);
    return s0 + s1;
}

template <bool CHECKPOINT>
__global__ void gdn_v2_qk_conv_update_kernel(
    const half* __restrict__ qkv,
    const half* src_conv,
    half* dst_conv,
    const int32_t* __restrict__ d_slots,
    int32_t seqlen,
    int32_t k_heads, int32_t k_dim,
    int32_t v_heads, int32_t v_dim,
    int64_t conv_per_ls,
    int32_t slots, int32_t layer_idx,
    int64_t step_conv_stride_elems)
{
    es_internal::es_pdl_wait();
    const int b = blockIdx.x;
    const int kg = blockIdx.y;
    const int i = threadIdx.x;
    const int slot = d_slots ? d_slots[b] : b;
    const bool active = (i < k_dim) && (dst_conv != nullptr) && (slot >= 0 && slot < slots);
    const int width = 2 * k_heads * k_dim + v_heads * v_dim;
    const int64_t ls = (int64_t)layer_idx * slots + slot;
    const int qci = q_col(kg, i, k_heads, k_dim);
    const int kci = k_col(kg, i, k_heads, k_dim);
    const half* cs = active ? (src_conv + ls * conv_per_ls) : nullptr;
    const bool need_prior = active && ((CHECKPOINT && step_conv_stride_elems > 0) || (seqlen < GDN_K));
    half2 nq0 = __float2half2_rn(0.0f), nq1 = __float2half2_rn(0.0f);
    half2 nk0 = __float2half2_rn(0.0f), nk1 = __float2half2_rn(0.0f);
    if (need_prior) {
        load_conv4_h2(cs + (int64_t)qci * GDN_K, nq0, nq1);
        load_conv4_h2(cs + (int64_t)kci * GDN_K, nk0, nk1);
    }

    if (active) {
        bool did_ckpt = false;
        if constexpr (CHECKPOINT) {
            if (step_conv_stride_elems > 0) {
                for (int t = 0; t < seqlen; ++t) {
                    int64_t tok = (int64_t)b * seqlen + t;
                    const half* row = qkv + tok * width;
                    nq0 = __halves2half2(__high2half(nq0), __low2half(nq1));
                    nq1 = __halves2half2(__high2half(nq1), row[qci]);
                    nk0 = __halves2half2(__high2half(nk0), __low2half(nk1));
                    nk1 = __halves2half2(__high2half(nk1), row[kci]);
                    half* wdst_t = dst_conv + (int64_t)t * step_conv_stride_elems + ls * conv_per_ls;
                    store_conv4_h2(wdst_t + (int64_t)qci * GDN_K, nq0, nq1);
                    store_conv4_h2(wdst_t + (int64_t)kci * GDN_K, nk0, nk1);
                }
                did_ckpt = true;
            }
        }

        if (!did_ckpt) {
            half* wdst = dst_conv + ls * conv_per_ls;
            if (seqlen >= GDN_K) {
                int t_base = seqlen - GDN_K;
                const half* r0 = qkv + ((int64_t)b * seqlen + (t_base + 0)) * width;
                const half* r1 = qkv + ((int64_t)b * seqlen + (t_base + 1)) * width;
                const half* r2 = qkv + ((int64_t)b * seqlen + (t_base + 2)) * width;
                const half* r3 = qkv + ((int64_t)b * seqlen + (t_base + 3)) * width;
                nq0 = __halves2half2(r0[qci], r1[qci]);
                nq1 = __halves2half2(r2[qci], r3[qci]);
                nk0 = __halves2half2(r0[kci], r1[kci]);
                nk1 = __halves2half2(r2[kci], r3[kci]);
            } else {
                for (int t = 0; t < seqlen; ++t) {
                    const half* row = qkv + ((int64_t)b * seqlen + t) * width;
                    nq0 = __halves2half2(__high2half(nq0), __low2half(nq1));
                    nq1 = __halves2half2(__high2half(nq1), row[qci]);
                    nk0 = __halves2half2(__high2half(nk0), __low2half(nk1));
                    nk1 = __halves2half2(__high2half(nk1), row[kci]);
                }
            }
            store_conv4_h2(wdst + (int64_t)qci * GDN_K, nq0, nq1);
            store_conv4_h2(wdst + (int64_t)kci * GDN_K, nk0, nk1);
        }
    }
    __syncthreads();
    gdn_pdl_trigger();
}

// ---------------------------------------------------------------------------
// Unified FP32 / FP16-State Step kernel (seqlen < GDN_WY_CHUNK):
// Multi-warp K-split + V-coalesced thread-per-column layout: 4 warps per CTA
// per (b, h, vt), blockDim = (32, 4, 1) = 128 threads/CTA. Each warp kw owns
// K-slice [kw*32, kw*32+32) and each lane owns 1 V column (v = vt*32 + lane),
// holding 32 K-elements in registers (16 packed half2 for half state, 32
// floats for float state). Every global SSM load/store across the 32 lanes of
// each warp is 100% stride-1 coalesced (64B/warp for half, 128B/warp for float).
// WRITE_QK_CONV == 1: designated CTA (vt == 0 && h == kg * gf) writes q/k conv.
// WRITE_QK_CONV == 2: last CTA per (b, kg) writes q/k conv in-place via atomicAdd.
// FUSED_NORM_HAD: seqlen == 1 fused gated RMSNorm + suh + Hadamard-128 epilogue.
// CAPTURE_KEEP: inline projection-keep capture of conv_hist_init/qkv/a/b.
// ---------------------------------------------------------------------------
template <
    typename SsmT,
    bool CHECKPOINT,
    int WRITE_QK_CONV,
    bool FUSED_NORM_HAD = false,
    bool CAPTURE_KEEP = false,
    bool FIXED_D128 = FUSED_NORM_HAD>
__global__ __launch_bounds__(GDN_DEC_V_TILE * GDN_DEC_K_WARPS, 4) void gdn_v2_step_impl_kernel(
    const half* __restrict__ qkv,
    const half* __restrict__ conv_w,
    const half* __restrict__ conv_b,          // nil => bias zero
    const half* src_conv, const SsmT* src_ssm,
    half* dst_conv, SsmT* dst_ssm,
    const half* __restrict__ a_proj,          // [rows, v_heads] f16
    const half* __restrict__ b_proj,          // [rows, v_heads] f16
    const float* __restrict__ A_log,          // [v_heads] f32
    const float* __restrict__ dt_bias,        // [v_heads] f32
    const int32_t* __restrict__ d_slots,
    half* __restrict__ out,                   // [rows, v_heads*v_dim] f16, UNGATED
    int32_t seqlen,
    int32_t k_heads, int32_t k_dim,
    int32_t v_heads, int32_t v_dim,
    int32_t group_factor,
    int64_t conv_per_ls, int64_t ssm_per_ls,
    int32_t slots, int32_t layer_idx,
    int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems,
    const half* __restrict__ z_f16 = nullptr,
    const half* __restrict__ norm_w_f16 = nullptr,
    const half* __restrict__ suh_f16 = nullptr,
    half* __restrict__ out_had = nullptr,
    float norm_eps = 1e-6f,
    int32_t is_sigmoid = 0,
    half* __restrict__ keep_qkv = nullptr,
    half* __restrict__ keep_a = nullptr,
    half* __restrict__ keep_b = nullptr,
    half* __restrict__ conv_hist_init = nullptr,
    GdnDecodeScratch* __restrict__ gdn_ws = nullptr)
{
    __shared__ float sh_q[GDN_MAX_D];
    __shared__ float sh_k[GDN_MAX_D];
    __shared__ float sh_vp[GDN_DEC_K_WARPS][GDN_DEC_V_TILE];
    __shared__ float sh_op[GDN_DEC_K_WARPS][GDN_DEC_V_TILE];
    __shared__ float sh_q2[GDN_DEC_K_WARPS];
    __shared__ float sh_k2[GDN_DEC_K_WARPS];
    __shared__ float sh_qk[GDN_DEC_K_WARPS];
    __shared__ float sh_vv[GDN_DEC_V_TILE];
    __shared__ float sh_decay;
    __shared__ float sh_beta;
    __shared__ int sh_is_last_qk;
    __shared__ bool sh_is_last;

    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int vt = blockIdx.z;
    const int kg = h / group_factor;
    const int lane = threadIdx.x;
    const int kw = threadIdx.y;
    const int k_base = kw * GDN_DEC_K_SLICE;
    const int k_idx = k_base + lane;
    const int v_col_idx = vt * GDN_DEC_V_TILE + lane;

    const int eff_k_dim = FIXED_D128 ? 128 : k_dim;
    const int eff_v_dim = FIXED_D128 ? 128 : v_dim;
    const int slot = d_slots ? d_slots[b] : b;
    const bool slot_live = (slot >= 0 && slot < slots);
    const bool v_live = slot_live && (FIXED_D128 ? true : (v_col_idx < eff_v_dim));
    const bool qk_writer = (WRITE_QK_CONV == 1) && slot_live && (vt == 0) && (h == kg * group_factor);

    const int width = 2 * k_heads * k_dim + v_heads * v_dim;
    const int32_t ls = layer_idx * slots + slot;
    const int cvc = v_col(h, v_col_idx, k_heads, k_dim, v_dim);
    half2 cv0 = __float2half2_rn(0.0f), cv1 = __float2half2_rn(0.0f);
    half2 wv0 = __float2half2_rn(0.0f), wv1 = __float2half2_rn(0.0f);
    float bv = 0.0f;

    half2 cq0 = __float2half2_rn(0.0f), cq1 = __float2half2_rn(0.0f);
    half2 ck0 = __float2half2_rn(0.0f), ck1 = __float2half2_rn(0.0f);

    if (kw == 0 && v_live) {
        load_conv4_h2<FIXED_D128>(conv_w + (int64_t)cvc * GDN_K, wv0, wv1);
        if (conv_b) bv = __half2float(__ldg(conv_b + cvc));
    }

    uint32_t s_u32[GDN_DEC_K_SLICE / 2];
    float s_f[GDN_DEC_K_SLICE];
    if constexpr (sizeof(SsmT) == 2) {
        #pragma unroll
        for (int p = 0; p < GDN_DEC_K_SLICE / 2; ++p) s_u32[p] = 0u;
    } else {
        #pragma unroll
        for (int k = 0; k < GDN_DEC_K_SLICE; ++k) s_f[k] = 0.0f;
    }

    const int64_t ssm_head_off = (int64_t)ls * ssm_per_ls + (int64_t)h * eff_k_dim * eff_v_dim;

    if (slot_live) {
        const half* cs = src_conv + (int64_t)ls * conv_per_ls;
        if (kw == 0 && v_live) {
            load_conv4_h2<FIXED_D128>(cs + (int64_t)cvc * GDN_K, cv0, cv1);
        }
        if (FIXED_D128 || k_idx < eff_k_dim) {
            const int qci = q_col(kg, k_idx, k_heads, k_dim);
            const int kci = k_col(kg, k_idx, k_heads, k_dim);
            load_conv4_h2<FIXED_D128>(cs + (int64_t)qci * GDN_K, cq0, cq1);
            load_conv4_h2<FIXED_D128>(cs + (int64_t)kci * GDN_K, ck0, ck1);
        }
        if (v_live) {
            const SsmT* ss_col = src_ssm + ssm_head_off + v_col_idx;
            if constexpr (sizeof(SsmT) == 2) {
                #pragma unroll
                for (int p = 0; p < GDN_DEC_K_SLICE / 2; ++p) {
                    const int k0 = k_base + p * 2;
                    const int k1 = k0 + 1;
                    half h0 = (FIXED_D128 || k0 < eff_k_dim) ? gdn_dec_ldcs_h(ss_col + (int64_t)k0 * eff_v_dim) : __float2half(0.0f);
                    half h1 = (FIXED_D128 || k1 < eff_k_dim) ? gdn_dec_ldcs_h(ss_col + (int64_t)k1 * eff_v_dim) : __float2half(0.0f);
                    half2 h2 = __halves2half2(h0, h1);
                    s_u32[p] = *reinterpret_cast<const uint32_t*>(&h2);
                }
            } else {
                #pragma unroll
                for (int k = 0; k < GDN_DEC_K_SLICE; ++k) {
                    const int kk = k_base + k;
                    if (FIXED_D128 || kk < eff_k_dim) {
                        s_f[k] = gdn_dec_ldcs_f(ss_col + (int64_t)kk * eff_v_dim);
                    }
                }
            }
        }
    }

    const float q_scale = FIXED_D128 ? GDN_DEC_HAD128_SCALE : rsqrtf((float)k_dim);
    const int32_t out_row_dim = v_heads * eff_v_dim;
    float neg_exp_a_log = 0.0f;
    float dt_bias_h = 0.0f;
    if (kw == 0 && lane == 0 && slot_live) {
        neg_exp_a_log = -exp2f(__ldg(A_log + h) * 1.4426950408889634f);
        dt_bias_h = __ldg(dt_bias + h);
    }

    if constexpr (CAPTURE_KEEP) {
        half* lane_hist = conv_hist_init + (int64_t)b * width * 3;
        if (kw == 0 && v_live) {
            half* dst_hv = lane_hist + (int64_t)cvc * 3;
            dst_hv[0] = __high2half(cv0);
            dst_hv[1] = __low2half(cv1);
            dst_hv[2] = __high2half(cv1);
        }
        if (qk_writer && (FIXED_D128 || k_idx < eff_k_dim)) {
            const int qci = q_col(kg, k_idx, k_heads, k_dim);
            const int kci = k_col(kg, k_idx, k_heads, k_dim);
            half* dst_hq = lane_hist + (int64_t)qci * 3;
            dst_hq[0] = __high2half(cq0);
            dst_hq[1] = __low2half(cq1);
            dst_hq[2] = __high2half(cq1);
            half* dst_hk = lane_hist + (int64_t)kci * 3;
            dst_hk[0] = __high2half(ck0);
            dst_hk[1] = __low2half(ck1);
            dst_hk[2] = __high2half(ck1);
        }
    }

    int is_last_qk = 0;
    const int loop_seqlen = (FUSED_NORM_HAD && !CHECKPOINT) ? 1 : seqlen;
    const int64_t tok_base = (FUSED_NORM_HAD && !CHECKPOINT) ? (int64_t)b : ((int64_t)b * seqlen);
    const half* row = qkv + tok_base * width;
    int64_t ab_off = tok_base * v_heads + h;
    half* out_t = out ? (out + tok_base * out_row_dim + (int64_t)h * eff_v_dim + v_col_idx) : nullptr;
    half* keep_qkv_row = CAPTURE_KEEP ? (keep_qkv + tok_base * width) : nullptr;
    half* wdst_ckpt = (CHECKPOINT && dst_conv) ? (dst_conv + (int64_t)ls * conv_per_ls) : nullptr;
    SsmT* ds_head_ckpt = (CHECKPOINT && dst_ssm) ? (dst_ssm + ssm_head_off) : nullptr;

    es_internal::es_pdl_wait();
    #pragma unroll 1
    for (int t = 0; t < loop_seqlen; ++t) {
        if constexpr (WRITE_QK_CONV == 2) {
            if (t == 0) {
                __syncthreads();
                if (kw == 0 && lane == 0) {
                    const int qk_idx = b * k_heads + kg;
                    const int expected = group_factor * (int)gridDim.z;
                    int last_flag = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                    unsigned int prev = 0u;
                    asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], %2;\n"
                                 : "=r"(prev) : "l"(&gdn_ws->qk_done[qk_idx]), "r"(1u) : "memory");
                    const int arrived = (int)prev + 1;
                    if (arrived == expected) {
                        atomicExch(&gdn_ws->qk_done[qk_idx], 0);
                        last_flag = 1;
                    }
#else
                    __threadfence();
                    const int arrived = atomicAdd(&gdn_ws->qk_done[qk_idx], 1) + 1;
                    if (arrived == expected) {
                        atomicExch(&gdn_ws->qk_done[qk_idx], 0);
                        last_flag = 1;
                        __threadfence();
                    }
#endif
                    sh_is_last_qk = last_flag;
                }
                __syncthreads();
                is_last_qk = sh_is_last_qk;
            }
        }

        if (kw == 0) {
            float vv_lane = 0.0f;
            if (v_live) {
                const half xv = row[cvc];
                if constexpr (CAPTURE_KEEP) {
                    keep_qkv_row[cvc] = xv;
                }
                vv_lane = gdn_dec_silu_f(conv4_shift_dot_f32(cv0, cv1, wv0, wv1, xv, bv));
            }
            sh_vv[lane] = vv_lane;
        }

        float qv = 0.0f;
        float kv = 0.0f;
        float q2 = 0.0f, k2 = 0.0f, qk = 0.0f;
        if (slot_live && (FIXED_D128 || k_idx < eff_k_dim)) {
            const int qci = q_col(kg, k_idx, k_heads, k_dim);
            const int kci = k_col(kg, k_idx, k_heads, k_dim);
            const half xq = row[qci];
            const half xk = row[kci];
            if constexpr (CAPTURE_KEEP) {
                if (qk_writer) {
                    keep_qkv_row[qci] = xq;
                    keep_qkv_row[kci] = xk;
                }
            }
            half2 wq0, wq1, wk0, wk1;
            load_conv4_h2<FIXED_D128>(conv_w + (int64_t)qci * GDN_K, wq0, wq1);
            load_conv4_h2<FIXED_D128>(conv_w + (int64_t)kci * GDN_K, wk0, wk1);
            const float bq = conv_b ? __half2float(__ldg(conv_b + qci)) : 0.0f;
            const float bk = conv_b ? __half2float(__ldg(conv_b + kci)) : 0.0f;
            qv = gdn_dec_silu_f(conv4_shift_dot_f32(cq0, cq1, wq0, wq1, xq, bq));
            kv = gdn_dec_silu_f(conv4_shift_dot_f32(ck0, ck1, wk0, wk1, xk, bk));
            q2 = qv * qv;
            k2 = kv * kv;
            qk = qv * kv;
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            q2 += __shfl_xor_sync(0xFFFFFFFFu, q2, mask);
            k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, mask);
            qk += __shfl_xor_sync(0xFFFFFFFFu, qk, mask);
        }
        if (lane == 0) {
            sh_q2[kw] = q2;
            sh_k2[kw] = k2;
            sh_qk[kw] = qk;
        }

        if (kw == 0 && lane == 0) {
            float d_val = 0.0f;
            float b_val = 0.0f;
            if (slot_live) {
                const half ha = a_proj[ab_off];
                const half hb = b_proj[ab_off];
                if constexpr (CAPTURE_KEEP) {
                    if (vt == 0) {
                        keep_a[ab_off] = ha;
                        keep_b[ab_off] = hb;
                    }
                }
                const float a_in = __half2float(ha);
                const float b_in = __half2float(hb);
                const float g = neg_exp_a_log * softplus_f(a_in + dt_bias_h);
                d_val = __expf(g);
                b_val = gdn_dec_sigmoid_f(b_in);
            }
            sh_decay = d_val;
            sh_beta = b_val;
        }
        __syncthreads();

        const float q2_tot = sh_q2[0] + sh_q2[1] + sh_q2[2] + sh_q2[3];
        const float k2_tot = sh_k2[0] + sh_k2[1] + sh_k2[2] + sh_k2[3];
        const float qk_tot = sh_qk[0] + sh_qk[1] + sh_qk[2] + sh_qk[3];
        const float q_inv = rsqrtf(q2_tot + 1e-6f) * q_scale;
        const float k_inv = rsqrtf(k2_tot + 1e-6f);
        const float kq_dot = qk_tot * q_inv * k_inv;

        if (FIXED_D128 || k_idx < eff_k_dim) {
            sh_q[k_idx] = qv * q_inv;
            sh_k[k_idx] = kv * k_inv;
        }
        const float decay = sh_decay;
        const float beta = sh_beta;
        const float vv = sh_vv[lane];
        __syncwarp();

        float vp_part = 0.0f;
        float op_part = 0.0f;
        if (v_live) {
            if constexpr (sizeof(SsmT) == 2) {
                #pragma unroll
                for (int p = 0; p < GDN_DEC_K_SLICE / 2; ++p) {
                    const int k0 = k_base + p * 2;
                    const int k1 = k0 + 1;
                    const uint32_t raw = s_u32[p];
                    const float2 sf = __half22float2(*reinterpret_cast<const half2*>(&raw));
                    if (FIXED_D128 || k0 < eff_k_dim) {
                        const float d0 = sf.x * decay;
                        vp_part = fmaf(d0, sh_k[k0], vp_part);
                        op_part = fmaf(d0, sh_q[k0], op_part);
                    }
                    if (FIXED_D128 || k1 < eff_k_dim) {
                        const float d1 = sf.y * decay;
                        vp_part = fmaf(d1, sh_k[k1], vp_part);
                        op_part = fmaf(d1, sh_q[k1], op_part);
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < GDN_DEC_K_SLICE; ++k) {
                    const int kk = k_base + k;
                    if (FIXED_D128 || kk < eff_k_dim) {
                        const float sv = s_f[k] * decay;
                        s_f[k] = sv;
                        vp_part = fmaf(sv, sh_k[kk], vp_part);
                        op_part = fmaf(sv, sh_q[kk], op_part);
                    }
                }
            }
        }
        sh_vp[kw][lane] = vp_part;
        sh_op[kw][lane] = op_part;
        __syncthreads();

        if (v_live) {
            const float vp = sh_vp[0][lane] + sh_vp[1][lane] + sh_vp[2][lane] + sh_vp[3][lane];
            const float delta = beta * (vv - vp);
            if constexpr (sizeof(SsmT) == 2) {
                #pragma unroll
                for (int p = 0; p < GDN_DEC_K_SLICE / 2; ++p) {
                    const int k0 = k_base + p * 2;
                    const int k1 = k0 + 1;
                    const uint32_t raw = s_u32[p];
                    float2 sf = __half22float2(*reinterpret_cast<const half2*>(&raw));
                    if (FIXED_D128 || k0 < eff_k_dim) {
                        sf.x = fmaf(sh_k[k0], delta, sf.x * decay);
                    }
                    if (FIXED_D128 || k1 < eff_k_dim) {
                        sf.y = fmaf(sh_k[k1], delta, sf.y * decay);
                    }
                    half2 h2 = __float22half2_rn(sf);
                    s_u32[p] = *reinterpret_cast<const uint32_t*>(&h2);
                }
                if (kw == 0) {
                    const float op_base = sh_op[0][lane] + sh_op[1][lane] + sh_op[2][lane] + sh_op[3][lane];
                    const float o = fmaf(delta, kq_dot, op_base);
                    if constexpr (FUSED_NORM_HAD) {
                        if (out_t) {
                            *out_t = __float2half_rn(o);
                        } else if (out_had && eff_v_dim == 128) {
                            if constexpr (CHECKPOINT) {
                                gdn_ws->y_scratch[(int64_t)((b * seqlen + t) * v_heads + h) * 128 + v_col_idx] = __float2half_rn(o);
                            } else if (seqlen == 1) {
                                gdn_ws->y_scratch[(int64_t)(b * v_heads + h) * 128 + v_col_idx] = __float2half_rn(o);
                            }
                        }
                    } else {
                        *out_t = __float2half_rn(o);
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < GDN_DEC_K_SLICE; ++k) {
                    const int kk = k_base + k;
                    if (FIXED_D128 || kk < eff_k_dim) {
                        s_f[k] = fmaf(sh_k[kk], delta, s_f[k]);
                    }
                }
                if (kw == 0) {
                    const float op_base = sh_op[0][lane] + sh_op[1][lane] + sh_op[2][lane] + sh_op[3][lane];
                    const float o = fmaf(delta, kq_dot, op_base);
                    *out_t = __float2half_rn(o);
                }
            }
        }

        if constexpr (CHECKPOINT) {
            if (step_conv_stride_elems > 0 && wdst_ckpt) {
                if (kw == 0 && v_live) {
                    store_conv4_h2<FIXED_D128>(wdst_ckpt + (int64_t)cvc * GDN_K, cv0, cv1);
                }
                if constexpr (WRITE_QK_CONV == 1) {
                    if (qk_writer && (FIXED_D128 || k_idx < eff_k_dim)) {
                        const int qci = q_col(kg, k_idx, k_heads, k_dim);
                        const int kci = k_col(kg, k_idx, k_heads, k_dim);
                        store_conv4_h2<FIXED_D128>(wdst_ckpt + (int64_t)qci * GDN_K, cq0, cq1);
                        store_conv4_h2<FIXED_D128>(wdst_ckpt + (int64_t)kci * GDN_K, ck0, ck1);
                    }
                }
                wdst_ckpt += step_conv_stride_elems;
            }
            if (step_ssm_stride_elems > 0 && ds_head_ckpt && v_live) {
                SsmT* d_col = ds_head_ckpt + v_col_idx + (int64_t)k_base * eff_v_dim;
                if constexpr (sizeof(SsmT) == 2) {
                    for (int p = 0; p < GDN_DEC_K_SLICE / 2; ++p) {
                        const int k0 = k_base + p * 2;
                        const uint32_t raw = s_u32[p];
                        if (FIXED_D128 || k0 < eff_k_dim) {
                            gdn_dec_stcs_u16(d_col, static_cast<unsigned short>(raw));
                        }
                        d_col += eff_v_dim;
                        if (FIXED_D128 || k0 + 1 < eff_k_dim) {
                            gdn_dec_stcs_u16(d_col, static_cast<unsigned short>(raw >> 16));
                        }
                        d_col += eff_v_dim;
                    }
                } else {
                    for (int k = 0; k < GDN_DEC_K_SLICE; ++k) {
                        if (FIXED_D128 || (k_base + k) < eff_k_dim) {
                            gdn_dec_stcs_f(d_col, s_f[k]);
                        }
                        d_col += eff_v_dim;
                    }
                }
                ds_head_ckpt += step_ssm_stride_elems;
            }
        }
        if constexpr (!FUSED_NORM_HAD || CHECKPOINT) {
            row += width;
            ab_off += v_heads;
            if (out_t) out_t += out_row_dim;
            if constexpr (CAPTURE_KEEP) {
                keep_qkv_row += width;
            }
            __syncthreads();
        }
    }

    if ((!CHECKPOINT || step_conv_stride_elems == 0) && dst_conv) {
        half* wdst = dst_conv + (int64_t)ls * conv_per_ls;
        if (kw == 0 && v_live) {
            store_conv4_h2<FIXED_D128>(wdst + (int64_t)cvc * GDN_K, cv0, cv1);
        }
        if constexpr (WRITE_QK_CONV == 1) {
            if (qk_writer && (FIXED_D128 || k_idx < eff_k_dim)) {
                const int qci = q_col(kg, k_idx, k_heads, k_dim);
                const int kci = k_col(kg, k_idx, k_heads, k_dim);
                store_conv4_h2<FIXED_D128>(wdst + (int64_t)qci * GDN_K, cq0, cq1);
                store_conv4_h2<FIXED_D128>(wdst + (int64_t)kci * GDN_K, ck0, ck1);
            }
        } else if constexpr (WRITE_QK_CONV == 2) {
            if (is_last_qk && slot_live && (FIXED_D128 || k_idx < eff_k_dim)) {
                const int qci = q_col(kg, k_idx, k_heads, k_dim);
                const int kci = k_col(kg, k_idx, k_heads, k_dim);
                store_conv4_h2<FIXED_D128>(wdst + (int64_t)qci * GDN_K, cq0, cq1);
                store_conv4_h2<FIXED_D128>(wdst + (int64_t)kci * GDN_K, ck0, ck1);
            }
        }
    }
    if ((!CHECKPOINT || step_ssm_stride_elems == 0) && dst_ssm && v_live) {
        SsmT* d_col = dst_ssm + ssm_head_off + v_col_idx + (int64_t)k_base * eff_v_dim;
        if constexpr (sizeof(SsmT) == 2) {
            #pragma unroll
            for (int p = 0; p < GDN_DEC_K_SLICE / 2; ++p) {
                const int k0 = k_base + p * 2;
                const uint32_t raw = s_u32[p];
                if (FIXED_D128 || k0 < eff_k_dim) {
                    gdn_dec_stcs_u16(d_col, static_cast<unsigned short>(raw));
                }
                d_col += eff_v_dim;
                if (FIXED_D128 || k0 + 1 < eff_k_dim) {
                    gdn_dec_stcs_u16(d_col, static_cast<unsigned short>(raw >> 16));
                }
                d_col += eff_v_dim;
            }
        } else {
            #pragma unroll
            for (int k = 0; k < GDN_DEC_K_SLICE; ++k) {
                if (FIXED_D128 || (k_base + k) < eff_k_dim) {
                    gdn_dec_stcs_f(d_col, s_f[k]);
                }
                d_col += eff_v_dim;
            }
        }
    }
    if constexpr (FUSED_NORM_HAD) {
        if (out_had != nullptr) {
            __syncthreads();
            if constexpr (CHECKPOINT) {
                const int vh_idx = b * v_heads + h;
                if (kw == 0) {
                    bool is_last = true;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                    __syncwarp();
                    unsigned int arrived = 0u;
                    if (lane == 0) {
                        asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], %2;\n"
                                     : "=r"(arrived) : "l"(&gdn_ws->vhead_done[vh_idx]), "r"(1u) : "memory");
                    }
                    __syncwarp();
                    is_last = ((int)__shfl_sync(0xFFFFFFFFu, arrived, 0) == (int)gridDim.z - 1);
#else
                    __threadfence();
                    __syncwarp();
                    int arrived = 0;
                    if (lane == 0) {
                        arrived = atomicAdd(&gdn_ws->vhead_done[vh_idx], 1);
                    }
                    __syncwarp();
                    is_last = (__shfl_sync(0xFFFFFFFFu, arrived, 0) == (int)gridDim.z - 1);
                    if (is_last) {
                        __threadfence();
                    }
#endif
                    if (lane == 0) {
                        sh_is_last = is_last;
                    }
                }
                __syncthreads();
                if (sh_is_last) {
                    if (slot_live) {
                        const int head_off = lane * 4;
                        float w0 = 1.0f, w1 = 1.0f, w2 = 1.0f, w3 = 1.0f;
                        if (norm_w_f16) {
                            if ((reinterpret_cast<uintptr_t>(norm_w_f16 + head_off) & 7u) == 0u) {
                                uint2 wv = __ldg(reinterpret_cast<const uint2*>(norm_w_f16 + head_off));
                                float2 wp0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
                                float2 wp1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
                                w0 = wp0.x;
                                w1 = wp0.y;
                                w2 = wp1.x;
                                w3 = wp1.y;
                            } else {
                                w0 = __half2float(__ldg(norm_w_f16 + head_off + 0));
                                w1 = __half2float(__ldg(norm_w_f16 + head_off + 1));
                                w2 = __half2float(__ldg(norm_w_f16 + head_off + 2));
                                w3 = __half2float(__ldg(norm_w_f16 + head_off + 3));
                            }
                        }

                        float s0 = 1.0f, s1 = 1.0f, s2 = 1.0f, s3 = 1.0f;
                        if (suh_f16) {
                            const int suh_off = h * 128 + head_off;
                            if ((reinterpret_cast<uintptr_t>(suh_f16 + suh_off) & 7u) == 0u) {
                                uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh_f16 + suh_off));
                                float2 sp0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
                                float2 sp1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
                                s0 = sp0.x;
                                s1 = sp0.y;
                                s2 = sp1.x;
                                s3 = sp1.y;
                            } else {
                                s0 = __half2float(__ldg(suh_f16 + suh_off + 0));
                                s1 = __half2float(__ldg(suh_f16 + suh_off + 1));
                                s2 = __half2float(__ldg(suh_f16 + suh_off + 2));
                                s3 = __half2float(__ldg(suh_f16 + suh_off + 3));
                            }
                        }
                        const float ws0 = w0 * s0;
                        const float ws1 = w1 * s1;
                        const float ws2 = w2 * s2;
                        const float ws3 = w3 * s3;

                        #pragma unroll 1
                        for (int t = kw; t < loop_seqlen; t += GDN_DEC_K_WARPS) {
                            const int64_t tok = tok_base + t;
                            const half* z_head = z_f16 + tok * out_row_dim + (int64_t)h * 128;
                            const half* y_head = out
                                ? (out + tok * out_row_dim + (int64_t)h * 128)
                                : (gdn_ws->y_scratch + (int64_t)((b * seqlen + t) * v_heads + h) * 128);

                            float y0, y1, y2, y3;
                            if ((reinterpret_cast<uintptr_t>(y_head + head_off) & 7u) == 0u) {
                                uint2 yv = __ldcg(reinterpret_cast<const uint2*>(y_head + head_off));
                                float2 yp0 = __half22float2(*reinterpret_cast<const half2*>(&yv.x));
                                float2 yp1 = __half22float2(*reinterpret_cast<const half2*>(&yv.y));
                                y0 = yp0.x;
                                y1 = yp0.y;
                                y2 = yp1.x;
                                y3 = yp1.y;
                            } else {
                                y0 = __half2float(__ldcg(y_head + head_off + 0));
                                y1 = __half2float(__ldcg(y_head + head_off + 1));
                                y2 = __half2float(__ldcg(y_head + head_off + 2));
                                y3 = __half2float(__ldcg(y_head + head_off + 3));
                            }

                            float z0, z1, z2, z3;
                            if ((reinterpret_cast<uintptr_t>(z_head + head_off) & 7u) == 0u) {
                                uint2 zv = *reinterpret_cast<const uint2*>(z_head + head_off);
                                float2 zp0 = __half22float2(*reinterpret_cast<const half2*>(&zv.x));
                                float2 zp1 = __half22float2(*reinterpret_cast<const half2*>(&zv.y));
                                z0 = zp0.x;
                                z1 = zp0.y;
                                z2 = zp1.x;
                                z3 = zp1.y;
                            } else {
                                z0 = __half2float(z_head[head_off + 0]); z1 = __half2float(z_head[head_off + 1]);
                                z2 = __half2float(z_head[head_off + 2]); z3 = __half2float(z_head[head_off + 3]);
                            }

                            float sq0 = fmaf(y0, y0, y1 * y1);
                            float sq1 = fmaf(y2, y2, y3 * y3);
                            float sq = sq0 + sq1;
                            #pragma unroll
                            for (int m = 16; m > 0; m >>= 1) {
                                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, m);
                            }
                            float inv_rms = rsqrtf(fmaf(sq, 1.0f / 128.0f, norm_eps));

                            float g0 = is_sigmoid ? gdn_dec_sigmoid_f(z0) : gdn_dec_silu_f(z0);
                            float g1 = is_sigmoid ? gdn_dec_sigmoid_f(z1) : gdn_dec_silu_f(z1);
                            float g2 = is_sigmoid ? gdn_dec_sigmoid_f(z2) : gdn_dec_silu_f(z2);
                            float g3 = is_sigmoid ? gdn_dec_sigmoid_f(z3) : gdn_dec_silu_f(z3);

                            float v0 = (y0 * inv_rms) * (ws0 * g0);
                            float v1 = (y1 * inv_rms) * (ws1 * g1);
                            float v2 = (y2 * inv_rms) * (ws2 * g2);
                            float v3 = (y3 * inv_rms) * (ws3 * g3);

                            float t0 = v0 + v1, d0 = v0 - v1;
                            float t1 = v2 + v3, d1 = v2 - v3;
                            float h0 = t0 + t1, h1 = d0 + d1, h2 = t0 - t1, h3 = d0 - d1;
                            gdn_dec_shuffle_had_f4x32(h0, h1, h2, h3, lane);

                            half2 o0 = __floats2half2_rn(h0 * GDN_DEC_HAD128_SCALE, h1 * GDN_DEC_HAD128_SCALE);
                            half2 o1 = __floats2half2_rn(h2 * GDN_DEC_HAD128_SCALE, h3 * GDN_DEC_HAD128_SCALE);
                            uint32_t u0 = *reinterpret_cast<const uint32_t*>(&o0);
                            uint32_t u1 = *reinterpret_cast<const uint32_t*>(&o1);
                            uint32_t n0 = __shfl_down_sync(0xFFFFFFFFu, u0, 1);
                            uint32_t n1 = __shfl_down_sync(0xFFFFFFFFu, u1, 1);

                            half* out_head = out_had + tok * out_row_dim + (int64_t)h * 128;
                            if ((reinterpret_cast<uintptr_t>(out_head) & 15u) == 0u) {
                                if ((lane & 1) == 0) {
                                    reinterpret_cast<uint4*>(out_head)[lane >> 1] = make_uint4(u0, u1, n0, n1);
                                }
                            } else {
                                out_head[head_off + 0] = __low2half(o0);
                                out_head[head_off + 1] = __high2half(o0);
                                out_head[head_off + 2] = __low2half(o1);
                                out_head[head_off + 3] = __high2half(o1);
                            }
                        }
                    }
                    __syncthreads();
                    if (kw == 0 && lane == 0) {
                        atomicExch(&gdn_ws->vhead_done[vh_idx], 0);
                    }
                }
            } else if (kw == 0) {
                const int vh_idx = b * v_heads + h;
                bool is_last = true;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                __syncwarp();
                unsigned int arrived = 0u;
                if (lane == 0) {
                    asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], %2;\n"
                                 : "=r"(arrived) : "l"(&gdn_ws->vhead_done[vh_idx]), "r"(1u) : "memory");
                }
                __syncwarp();
                is_last = ((int)__shfl_sync(0xFFFFFFFFu, arrived, 0) == (int)gridDim.z - 1);
#else
                __threadfence();
                __syncwarp();
                int arrived = 0;
                if (lane == 0) {
                    arrived = atomicAdd(&gdn_ws->vhead_done[vh_idx], 1);
                }
                __syncwarp();
                is_last = (__shfl_sync(0xFFFFFFFFu, arrived, 0) == (int)gridDim.z - 1);
                if (is_last) {
                    __threadfence();
                }
#endif
                if (is_last) {
                    if (slot_live) {
                        const int32_t out_row_dim = v_heads * eff_v_dim;
                        const half* z_head = z_f16 + (int64_t)b * out_row_dim + (int64_t)h * 128;
                        const int head_off = lane * 4;
                        float y0, y1, y2, y3;
                        const half* y_head = out
                            ? (out + (int64_t)b * out_row_dim + (int64_t)h * 128)
                            : (gdn_ws->y_scratch + (int64_t)vh_idx * 128);
                        if ((reinterpret_cast<uintptr_t>(y_head + head_off) & 7u) == 0u) {
                            uint2 yv = __ldcg(reinterpret_cast<const uint2*>(y_head + head_off));
                            float2 yp0 = __half22float2(*reinterpret_cast<const half2*>(&yv.x));
                            float2 yp1 = __half22float2(*reinterpret_cast<const half2*>(&yv.y));
                            y0 = yp0.x;
                            y1 = yp0.y;
                            y2 = yp1.x;
                            y3 = yp1.y;
                        } else {
                            y0 = __half2float(__ldcg(y_head + head_off + 0));
                            y1 = __half2float(__ldcg(y_head + head_off + 1));
                            y2 = __half2float(__ldcg(y_head + head_off + 2));
                            y3 = __half2float(__ldcg(y_head + head_off + 3));
                        }

                        float z0, z1, z2, z3;
                        if ((reinterpret_cast<uintptr_t>(z_head + head_off) & 7u) == 0u) {
                            uint2 zv = *reinterpret_cast<const uint2*>(z_head + head_off);
                            float2 zp0 = __half22float2(*reinterpret_cast<const half2*>(&zv.x));
                            float2 zp1 = __half22float2(*reinterpret_cast<const half2*>(&zv.y));
                            z0 = zp0.x;
                            z1 = zp0.y;
                            z2 = zp1.x;
                            z3 = zp1.y;
                        } else {
                            z0 = __half2float(z_head[head_off + 0]); z1 = __half2float(z_head[head_off + 1]);
                            z2 = __half2float(z_head[head_off + 2]); z3 = __half2float(z_head[head_off + 3]);
                        }

                        float w0 = 1.0f, w1 = 1.0f, w2 = 1.0f, w3 = 1.0f;
                        if (norm_w_f16) {
                            if ((reinterpret_cast<uintptr_t>(norm_w_f16 + head_off) & 7u) == 0u) {
                                uint2 wv = __ldg(reinterpret_cast<const uint2*>(norm_w_f16 + head_off));
                                float2 wp0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
                                float2 wp1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
                                w0 = wp0.x;
                                w1 = wp0.y;
                                w2 = wp1.x;
                                w3 = wp1.y;
                            } else {
                                w0 = __half2float(__ldg(norm_w_f16 + head_off + 0)); w1 = __half2float(__ldg(norm_w_f16 + head_off + 1));
                                w2 = __half2float(__ldg(norm_w_f16 + head_off + 2)); w3 = __half2float(__ldg(norm_w_f16 + head_off + 3));
                            }
                        }

                        float s0 = 1.0f, s1 = 1.0f, s2 = 1.0f, s3 = 1.0f;
                        if (suh_f16) {
                            const int suh_off = h * 128 + head_off;
                            if ((reinterpret_cast<uintptr_t>(suh_f16 + suh_off) & 7u) == 0u) {
                                uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh_f16 + suh_off));
                                float2 sp0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
                                float2 sp1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
                                s0 = sp0.x;
                                s1 = sp0.y;
                                s2 = sp1.x;
                                s3 = sp1.y;
                            } else {
                                s0 = __half2float(__ldg(suh_f16 + suh_off + 0)); s1 = __half2float(__ldg(suh_f16 + suh_off + 1));
                                s2 = __half2float(__ldg(suh_f16 + suh_off + 2)); s3 = __half2float(__ldg(suh_f16 + suh_off + 3));
                            }
                        }

                        float sq0 = fmaf(y0, y0, y1 * y1);
                        float sq1 = fmaf(y2, y2, y3 * y3);
                        float sq = sq0 + sq1;
                        #pragma unroll
                        for (int m = 16; m > 0; m >>= 1) {
                            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, m);
                        }
                        float inv_rms = rsqrtf(fmaf(sq, 1.0f / 128.0f, norm_eps));

                        float g0 = is_sigmoid ? gdn_dec_sigmoid_f(z0) : gdn_dec_silu_f(z0);
                        float g1 = is_sigmoid ? gdn_dec_sigmoid_f(z1) : gdn_dec_silu_f(z1);
                        float g2 = is_sigmoid ? gdn_dec_sigmoid_f(z2) : gdn_dec_silu_f(z2);
                        float g3 = is_sigmoid ? gdn_dec_sigmoid_f(z3) : gdn_dec_silu_f(z3);

                        float v0 = (y0 * inv_rms) * ((w0 * s0) * g0);
                        float v1 = (y1 * inv_rms) * ((w1 * s1) * g1);
                        float v2 = (y2 * inv_rms) * ((w2 * s2) * g2);
                        float v3 = (y3 * inv_rms) * ((w3 * s3) * g3);

                        float t0 = v0 + v1, d0 = v0 - v1;
                        float t1 = v2 + v3, d1 = v2 - v3;
                        float h0 = t0 + t1, h1 = d0 + d1, h2 = t0 - t1, h3 = d0 - d1;
                        gdn_dec_shuffle_had_f4x32(h0, h1, h2, h3, lane);

                        half2 o0 = __floats2half2_rn(h0 * GDN_DEC_HAD128_SCALE, h1 * GDN_DEC_HAD128_SCALE);
                        half2 o1 = __floats2half2_rn(h2 * GDN_DEC_HAD128_SCALE, h3 * GDN_DEC_HAD128_SCALE);
                        uint32_t u0 = *reinterpret_cast<const uint32_t*>(&o0);
                        uint32_t u1 = *reinterpret_cast<const uint32_t*>(&o1);
                        uint32_t n0 = __shfl_down_sync(0xFFFFFFFFu, u0, 1);
                        uint32_t n1 = __shfl_down_sync(0xFFFFFFFFu, u1, 1);

                        half* out_head = out_had + (int64_t)b * out_row_dim + (int64_t)h * 128;
                        if ((reinterpret_cast<uintptr_t>(out_head) & 15u) == 0u) {
                            if ((lane & 1) == 0) {
                                reinterpret_cast<uint4*>(out_head)[lane >> 1] = make_uint4(u0, u1, n0, n1);
                            }
                        } else {
                            out_head[head_off + 0] = __low2half(o0);
                            out_head[head_off + 1] = __high2half(o0);
                            out_head[head_off + 2] = __low2half(o1);
                            out_head[head_off + 3] = __high2half(o1);
                        }
                    }
                    __syncwarp();
                    if (lane == 0) {
                        atomicExch(&gdn_ws->vhead_done[vh_idx], 0);
                    }
                }
            }
        }
    }
    __syncthreads();
    gdn_pdl_trigger();
}

template <typename SsmT, bool FUSED_NORM_HAD = false>
static cudaError_t gdn_launch_step_vt(
    bool do_ckpt, int qk_mode,
    const void* qkv, const void* conv_w, const void* conv_b,
    const half* src_conv, const SsmT* src_ssm,
    half* dst_conv, SsmT* dst_ssm,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t gf,
    int64_t conv_per_ls, int64_t ssm_per_ls, int32_t slots, int32_t layer_idx,
    int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems,
    const half* z_f16, const half* norm_w_f16, const half* suh_f16, half* out_had,
    float norm_eps, int32_t is_sigmoid,
    cudaStream_t cu_stream)
{
    const int v_tiles = (head_v_dim + GDN_DEC_V_TILE - 1) / GDN_DEC_V_TILE;
    GdnDecodeScratch* gdn_ws = nullptr;
    if (FUSED_NORM_HAD || qk_mode == 2) {
        if (FUSED_NORM_HAD && (int64_t)bsz * (int64_t)(do_ckpt ? seqlen : 1) * (int64_t)num_v_heads > GDN_VHEAD_DONE_CAP) {
            return cudaErrorInvalidValue;
        }
        if (qk_mode == 2 && (int64_t)bsz * (int64_t)num_k_heads > GDN_QK_DONE_CAP) {
            return cudaErrorInvalidValue;
        }
        gdn_ws = get_gdn_dec_scratch(cu_stream);
        if (!gdn_ws) {
            if (es_internal::es_is_stream_capturing(cu_stream)) {
                fprintf(stderr, "[gdn_launch_step_vt] scratch slot unavailable during CUDA stream capture (warm stream eagerly before capture)\n");
                return cudaErrorStreamCaptureUnsupported;
            }
            return cudaErrorMemoryAllocation;
        }
    }
    dim3 grid((unsigned)bsz, (unsigned)num_v_heads, (unsigned)v_tiles);
    dim3 block((unsigned)GDN_DEC_V_TILE, (unsigned)GDN_DEC_K_WARPS, 1);
    auto run = [&](auto kernel, int64_t sc_str, int64_t ss_str) {
        return gdn_launch_kernel_pdl(
            kernel, grid, block, 0, cu_stream,
            (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
            src_conv, src_ssm, dst_conv, dst_ssm,
            (const half*)a_proj, (const half*)b_proj,
            (const float*)A_log, (const float*)dt_bias,
            d_slots, (half*)out, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
            conv_per_ls, ssm_per_ls, slots, layer_idx, sc_str, ss_str,
            z_f16, norm_w_f16, suh_f16, out_had, norm_eps, is_sigmoid,
            (half*)nullptr, (half*)nullptr, (half*)nullptr, (half*)nullptr, gdn_ws);
    };
    if constexpr (FUSED_NORM_HAD) {
        if (do_ckpt) {
            return (qk_mode == 1)
                ? run(gdn_v2_step_impl_kernel<SsmT, true, 1, true, false, true>, step_conv_stride_elems, step_ssm_stride_elems)
                : run(gdn_v2_step_impl_kernel<SsmT, true, 0, true, false, true>, step_conv_stride_elems, step_ssm_stride_elems);
        }
        if (qk_mode == 2) return run(gdn_v2_step_impl_kernel<SsmT, false, 2, true, false, true>, int64_t(0), int64_t(0));
        return (qk_mode == 1)
            ? run(gdn_v2_step_impl_kernel<SsmT, false, 1, true, false, true>, int64_t(0), int64_t(0))
            : run(gdn_v2_step_impl_kernel<SsmT, false, 0, true, false, true>, int64_t(0), int64_t(0));
    } else {
        if (do_ckpt) {
            return (qk_mode == 1)
                ? run(gdn_v2_step_impl_kernel<SsmT, true, 1, false, false, false>, step_conv_stride_elems, step_ssm_stride_elems)
                : run(gdn_v2_step_impl_kernel<SsmT, true, 0, false, false, false>, step_conv_stride_elems, step_ssm_stride_elems);
        }
        if (qk_mode == 2) return run(gdn_v2_step_impl_kernel<SsmT, false, 2, false, false, false>, int64_t(0), int64_t(0));
        return (qk_mode == 1)
            ? run(gdn_v2_step_impl_kernel<SsmT, false, 1, false, false, false>, int64_t(0), int64_t(0))
            : run(gdn_v2_step_impl_kernel<SsmT, false, 0, false, false, false>, int64_t(0), int64_t(0));
    }
}

template <typename SsmT>
static cudaError_t gdn_launch_step_proj_keep_vt(
    const void* qkv, const void* conv_w, const void* conv_b,
    const half* src_conv, const SsmT* src_ssm,
    half* dst_conv, SsmT* dst_ssm,
    half* keep_qkv, half* keep_a, half* keep_b, half* conv_hist_init,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t gf,
    int64_t conv_per_ls, int64_t ssm_per_ls, int32_t slots, int32_t layer_idx,
    cudaStream_t cu_stream)
{
    const int v_tiles = (head_v_dim + GDN_DEC_V_TILE - 1) / GDN_DEC_V_TILE;
    dim3 grid((unsigned)bsz, (unsigned)num_v_heads, (unsigned)v_tiles);
    dim3 block((unsigned)GDN_DEC_V_TILE, (unsigned)GDN_DEC_K_WARPS, 1);
    return gdn_launch_kernel_pdl(
        gdn_v2_step_impl_kernel<SsmT, false, 1, false, true>,
        grid, block, 0, cu_stream,
        (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
        src_conv, src_ssm, dst_conv, dst_ssm,
        (const half*)a_proj, (const half*)b_proj,
        (const float*)A_log, (const float*)dt_bias,
        d_slots, (half*)out, seqlen,
        num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
        conv_per_ls, ssm_per_ls, slots, layer_idx, int64_t(0), int64_t(0),
        (const half*)nullptr, (const half*)nullptr, (const half*)nullptr, (half*)nullptr,
        1e-6f, int32_t(0),
        keep_qkv, keep_a, keep_b, conv_hist_init, nullptr);
}

static es_status_t gdn_launch_qk_conv_fallback(
    const void* qkv, const half* src_conv, half* dst_conv, const int32_t* d_slots,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim,
    int64_t conv_per_ls, int32_t slots, int32_t layer_idx,
    int64_t step_conv_stride_elems, const char* tag, cudaStream_t cu_stream)
{
    dim3 qk_grid((unsigned)bsz, (unsigned)num_k_heads, 1);
    dim3 qk_block((unsigned)(((head_k_dim + 31) / 32) * 32), 1, 1);
    const cudaError_t err_q = (step_conv_stride_elems > 0)
        ? gdn_launch_kernel_pdl(
            gdn_v2_qk_conv_update_kernel<true>, qk_grid, qk_block, 0, cu_stream,
            (const half*)qkv, src_conv, dst_conv, d_slots, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim,
            conv_per_ls, slots, layer_idx, step_conv_stride_elems)
        : gdn_launch_kernel_pdl(
            gdn_v2_qk_conv_update_kernel<false>, qk_grid, qk_block, 0, cu_stream,
            (const half*)qkv, src_conv, dst_conv, d_slots, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim,
            conv_per_ls, slots, layer_idx, int64_t(0));
    if (err_q != cudaSuccess) {
        fprintf(stderr, "[%s:qk_conv] launch failed: %s\n", tag, cudaGetErrorString(err_q));
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

}  // namespace

es_status_t gdn_launch_step_f32(
    const void* qkv, const void* conv_w, const void* conv_b,
    const half* src_conv, const float* src_ssm,
    half* dst_conv, float* dst_ssm,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t gf,
    int64_t conv_per_ls, int64_t ssm_per_ls, int32_t slots, int32_t layer_idx,
    int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems,
    cudaStream_t cu_stream)
{
    const bool do_ckpt = (step_conv_stride_elems > 0) || (step_ssm_stride_elems > 0);
    const int qk_mode = (dst_conv == nullptr)
        ? 0
        : ((src_conv != dst_conv)
            ? 1
            : ((!do_ckpt && (int64_t)bsz * num_k_heads <= GDN_QK_DONE_CAP) ? 2 : 0));
    cudaError_t err_s = gdn_launch_step_vt<float, false>(
        do_ckpt, qk_mode, qkv, conv_w, conv_b, src_conv, src_ssm, dst_conv, dst_ssm,
        a_proj, b_proj, A_log, dt_bias, d_slots, out, bsz, seqlen,
        num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
        conv_per_ls, ssm_per_ls, slots, layer_idx,
        step_conv_stride_elems, step_ssm_stride_elems,
        nullptr, nullptr, nullptr, nullptr, 1e-6f, 0, cu_stream);
    if (err_s != cudaSuccess) {
        fprintf(stderr, "[es_gdn_step_v2:step] launch failed: %s\n", cudaGetErrorString(err_s));
        return ES_ERR_CUDA;
    }
    if (qk_mode == 0 && dst_conv != nullptr) {
        return gdn_launch_qk_conv_fallback(
            qkv, src_conv, dst_conv, d_slots, bsz, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim,
            conv_per_ls, slots, layer_idx, step_conv_stride_elems, "es_gdn_step_v2", cu_stream);
    }
    return ES_OK;
}

es_status_t gdn_launch_step_f16state(
    const void* qkv, const void* conv_w, const void* conv_b,
    const half* src_conv, const half* src_ssm,
    half* dst_conv, half* dst_ssm,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t gf,
    int64_t conv_per_ls, int64_t ssm_per_ls, int32_t slots, int32_t layer_idx,
    int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems,
    cudaStream_t cu_stream)
{
    const bool do_ckpt = (step_conv_stride_elems > 0) || (step_ssm_stride_elems > 0);
    const int qk_mode = (dst_conv == nullptr)
        ? 0
        : ((src_conv != dst_conv)
            ? 1
            : ((!do_ckpt && (int64_t)bsz * num_k_heads <= GDN_QK_DONE_CAP) ? 2 : 0));
    cudaError_t err_s = gdn_launch_step_vt<half, false>(
        do_ckpt, qk_mode, qkv, conv_w, conv_b, src_conv, src_ssm, dst_conv, dst_ssm,
        a_proj, b_proj, A_log, dt_bias, d_slots, out, bsz, seqlen,
        num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
        conv_per_ls, ssm_per_ls, slots, layer_idx,
        step_conv_stride_elems, step_ssm_stride_elems,
        nullptr, nullptr, nullptr, nullptr, 1e-6f, 0, cu_stream);
    if (err_s != cudaSuccess) {
        fprintf(stderr, "[es_gdn_step_v2_f16state:step] launch failed: %s\n", cudaGetErrorString(err_s));
        return ES_ERR_CUDA;
    }
    if (qk_mode == 0 && dst_conv != nullptr) {
        return gdn_launch_qk_conv_fallback(
            qkv, src_conv, dst_conv, d_slots, bsz, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim,
            conv_per_ls, slots, layer_idx, step_conv_stride_elems, "es_gdn_step_v2_f16state", cu_stream);
    }
    return ES_OK;
}

es_status_t gdn_launch_step_proj_keep(
    const void* qkv, const void* conv_w, const void* conv_b,
    const half* src_conv, const void* src_ssm,
    half* dst_conv, void* dst_ssm,
    half* keep_qkv, half* keep_a, half* keep_b, half* conv_hist_init,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t gf,
    int64_t conv_per_ls, int64_t ssm_per_ls, int32_t slots, int32_t layer_idx,
    int32_t state_is_f16, cudaStream_t cu_stream)
{
    cudaError_t err = state_is_f16
        ? gdn_launch_step_proj_keep_vt<half>(
            qkv, conv_w, conv_b, src_conv, (const half*)src_ssm, dst_conv, (half*)dst_ssm,
            keep_qkv, keep_a, keep_b, conv_hist_init,
            a_proj, b_proj, A_log, dt_bias, d_slots, out, bsz, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
            conv_per_ls, ssm_per_ls, slots, layer_idx, cu_stream)
        : gdn_launch_step_proj_keep_vt<float>(
            qkv, conv_w, conv_b, src_conv, (const float*)src_ssm, dst_conv, (float*)dst_ssm,
            keep_qkv, keep_a, keep_b, conv_hist_init,
            a_proj, b_proj, A_log, dt_bias, d_slots, out, bsz, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
            conv_per_ls, ssm_per_ls, slots, layer_idx, cu_stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "[es_gdn_step_proj_keep_v2:fused] launch failed: %s\n", cudaGetErrorString(err));
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

extern "C" es_status_t es_gdn_v2_prewarm_scratch(es_stream_t stream) {
    cudaStream_t cu_stream = (cudaStream_t)stream;
    if (es_internal::es_is_stream_capturing(cu_stream)) {
        return ES_ERR_INVALID_ARG;
    }
    return get_gdn_dec_scratch(cu_stream) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_gdn_step_v2_f16state_fused_norm_had(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out_y_scratch,
    const void* z_f16, const void* norm_w_f16, const void* suh_f16, void* out_had,
    float norm_eps, int32_t is_sigmoid,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode, es_stream_t stream)
{
    if (num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads > GDN_MAX_V_HEADS ||
        head_k_dim <= 0 || head_k_dim > GDN_MAX_D ||
        head_v_dim != 128 || head_k_dim != head_v_dim ||
        slots <= 0 || num_gdn_layers <= 0 ||
        (group_factor <= 0 && group_factor != -1) ||
        (group_factor > 0 && num_k_heads * group_factor != num_v_heads) ||
        (group_factor == -1 && (num_v_heads % num_k_heads) != 0)) {
        return ES_ERR_INVALID_ARG;
    }
    int gf = group_factor > 0 ? group_factor : (num_v_heads / num_k_heads);
    if (layer_idx < 0 || layer_idx >= num_gdn_layers) return ES_ERR_INVALID_ARG;
    if (bsz <= 0) return ES_OK;

    if (staged_mode == 3) {
        return es_gdn_step_v2_f16state(
            qkv, conv_w, conv_b, base_conv_state, base_ssm_state,
            stage_conv_state, stage_ssm_state, a_proj, b_proj, A_log, dt_bias,
            d_slots, out_y_scratch ? out_y_scratch : out_had,
            bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim,
            num_gdn_layers, slots, group_factor, layer_idx, staged_mode, stream);
    }

    if (!qkv || !conv_w || !z_f16 || !out_had || !a_proj || !b_proj || !A_log || !dt_bias ||
        !base_conv_state || !base_ssm_state) {
        return ES_ERR_INVALID_ARG;
    }
    if (seqlen <= 0) return ES_OK;
    if ((staged_mode == 1 || staged_mode == 2) && (!stage_conv_state || !stage_ssm_state)) {
        return ES_ERR_INVALID_ARG;
    }

    if (bsz >= 1 && bsz <= 8 && seqlen == 1 && (int64_t)bsz * num_v_heads <= GDN_VHEAD_DONE_CAP) {
        int width = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
        int64_t conv_per_ls = (int64_t)width * GDN_K;
        int64_t ssm_per_ls  = (int64_t)num_v_heads * head_k_dim * head_v_dim;
        cudaStream_t cu_stream = (cudaStream_t)stream;

        const half* src_conv = (staged_mode == 2) ? (const half*)stage_conv_state : (const half*)base_conv_state;
        const half* src_ssm  = (staged_mode == 2) ? (const half*)stage_ssm_state  : (const half*)base_ssm_state;
        half* dst_conv = (staged_mode != 0) ? (half*)stage_conv_state : (half*)base_conv_state;
        half* dst_ssm  = (staged_mode != 0) ? (half*)stage_ssm_state  : (half*)base_ssm_state;

        const int qk_mode = (dst_conv == nullptr)
            ? 0
            : ((src_conv != dst_conv)
                ? 1
                : (((int64_t)bsz * num_k_heads <= GDN_QK_DONE_CAP) ? 2 : 0));
        cudaError_t err_s = gdn_launch_step_vt<half, true>(
            false, qk_mode, qkv, conv_w, conv_b, src_conv, src_ssm, dst_conv, dst_ssm,
            a_proj, b_proj, A_log, dt_bias, d_slots, out_y_scratch, bsz, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
            conv_per_ls, ssm_per_ls, slots, layer_idx, int64_t(0), int64_t(0),
            (const half*)z_f16, (const half*)norm_w_f16, (const half*)suh_f16, (half*)out_had,
            norm_eps, is_sigmoid, cu_stream);
        if (err_s != cudaSuccess) {
            fprintf(stderr, "[es_gdn_step_v2_f16state_fused_norm_had:step] launch failed: %s\n", cudaGetErrorString(err_s));
            return ES_ERR_CUDA;
        }
        if (qk_mode == 0 && dst_conv != nullptr) {
            return gdn_launch_qk_conv_fallback(
                qkv, src_conv, dst_conv, d_slots, bsz, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                conv_per_ls, slots, layer_idx, int64_t(0), "es_gdn_step_v2_f16state_fused_norm_had", cu_stream);
        }
        return ES_OK;
    }

    void* y_buf = out_y_scratch ? out_y_scratch : out_had;
    es_status_t st = es_gdn_step_v2_f16state(
        qkv, conv_w, conv_b, base_conv_state, base_ssm_state,
        stage_conv_state, stage_ssm_state, a_proj, b_proj, A_log, dt_bias,
        d_slots, y_buf,
        bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim,
        num_gdn_layers, slots, group_factor, layer_idx, staged_mode, stream);
    if (st != ES_OK) return st;
    return es_gdn_gated_rmsnorm_suh_had_v2_f16(
        y_buf, z_f16, norm_w_f16, suh_f16, out_had,
        bsz * seqlen, num_v_heads, head_v_dim, norm_eps, is_sigmoid, stream);
}

extern "C" es_status_t es_gdn_step_v2_f16state_ckpt_fused_norm_had(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out_y_scratch,
    const void* z_f16, const void* norm_w_f16, const void* suh_f16, void* out_had,
    float norm_eps, int32_t is_sigmoid,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode, int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems,
    es_stream_t stream)
{
    if (num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads > GDN_MAX_V_HEADS ||
        head_k_dim <= 0 || head_k_dim > GDN_MAX_D ||
        head_v_dim != 128 || head_k_dim != head_v_dim ||
        slots <= 0 || num_gdn_layers <= 0 ||
        (group_factor <= 0 && group_factor != -1) ||
        (group_factor > 0 && num_k_heads * group_factor != num_v_heads) ||
        (group_factor == -1 && (num_v_heads % num_k_heads) != 0)) {
        return ES_ERR_INVALID_ARG;
    }
    int gf = group_factor > 0 ? group_factor : (num_v_heads / num_k_heads);
    if (layer_idx < 0 || layer_idx >= num_gdn_layers) return ES_ERR_INVALID_ARG;
    if (bsz <= 0) return ES_OK;

    if (staged_mode == 3) {
        return es_gdn_step_v2_f16state_ckpt(
            qkv, conv_w, conv_b, base_conv_state, base_ssm_state,
            stage_conv_state, stage_ssm_state, a_proj, b_proj, A_log, dt_bias,
            d_slots, out_y_scratch ? out_y_scratch : out_had,
            bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim,
            num_gdn_layers, slots, group_factor, layer_idx, staged_mode,
            step_conv_stride_elems, step_ssm_stride_elems, stream);
    }

    if (!qkv || !conv_w || !z_f16 || !out_had || !a_proj || !b_proj || !A_log || !dt_bias ||
        !base_conv_state || !base_ssm_state) {
        return ES_ERR_INVALID_ARG;
    }
    if (seqlen <= 0) return ES_OK;
    if ((staged_mode == 1 || staged_mode == 2) && (!stage_conv_state || !stage_ssm_state)) {
        return ES_ERR_INVALID_ARG;
    }

    if (bsz == 1 && seqlen >= 1 && seqlen <= 8 && (int64_t)seqlen * num_v_heads <= GDN_VHEAD_DONE_CAP) {
        int width = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
        int64_t conv_per_ls = (int64_t)width * GDN_K;
        int64_t ssm_per_ls  = (int64_t)num_v_heads * head_k_dim * head_v_dim;
        cudaStream_t cu_stream = (cudaStream_t)stream;

        const half* src_conv = (staged_mode == 2) ? (const half*)stage_conv_state : (const half*)base_conv_state;
        const half* src_ssm  = (staged_mode == 2) ? (const half*)stage_ssm_state  : (const half*)base_ssm_state;
        half* dst_conv = (staged_mode != 0) ? (half*)stage_conv_state : (half*)base_conv_state;
        half* dst_ssm  = (staged_mode != 0) ? (half*)stage_ssm_state  : (half*)base_ssm_state;

        const bool do_ckpt = (step_conv_stride_elems > 0) || (step_ssm_stride_elems > 0);
        const int qk_mode = (dst_conv == nullptr)
            ? 0
            : ((src_conv != dst_conv)
                ? 1
                : ((!do_ckpt && (int64_t)bsz * num_k_heads <= GDN_QK_DONE_CAP) ? 2 : 0));
        cudaError_t err_s = gdn_launch_step_vt<half, true>(
            do_ckpt, qk_mode, qkv, conv_w, conv_b, src_conv, src_ssm, dst_conv, dst_ssm,
            a_proj, b_proj, A_log, dt_bias, d_slots, out_y_scratch, bsz, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
            conv_per_ls, ssm_per_ls, slots, layer_idx,
            step_conv_stride_elems, step_ssm_stride_elems,
            (const half*)z_f16, (const half*)norm_w_f16, (const half*)suh_f16, (half*)out_had,
            norm_eps, is_sigmoid, cu_stream);
        if (err_s != cudaSuccess) {
            fprintf(stderr, "[es_gdn_step_v2_f16state_ckpt_fused_norm_had:step] launch failed: %s\n", cudaGetErrorString(err_s));
            return ES_ERR_CUDA;
        }
        if (qk_mode == 0 && dst_conv != nullptr) {
            return gdn_launch_qk_conv_fallback(
                qkv, src_conv, dst_conv, d_slots, bsz, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                conv_per_ls, slots, layer_idx, step_conv_stride_elems, "es_gdn_step_v2_f16state_ckpt_fused_norm_had", cu_stream);
        }
        return ES_OK;
    }

    void* y_buf = out_y_scratch ? out_y_scratch : out_had;
    es_status_t st = es_gdn_step_v2_f16state_ckpt(
        qkv, conv_w, conv_b, base_conv_state, base_ssm_state,
        stage_conv_state, stage_ssm_state, a_proj, b_proj, A_log, dt_bias,
        d_slots, y_buf,
        bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim,
        num_gdn_layers, slots, group_factor, layer_idx, staged_mode,
        step_conv_stride_elems, step_ssm_stride_elems, stream);
    if (st != ES_OK) return st;
    return es_gdn_gated_rmsnorm_suh_had_v2_f16(
        y_buf, z_f16, norm_w_f16, suh_f16, out_had,
        bsz * seqlen, num_v_heads, head_v_dim, norm_eps, is_sigmoid, stream);
}
