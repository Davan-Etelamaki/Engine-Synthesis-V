#include "gdn_v2_int8_state_common.cuh"
#include "common/es_stream_scratch.cuh"
#include <mutex>

using namespace gdn_i8_internal;

namespace {

struct GdnFp8sStreamScratch {
    int qk_done[GDN_I8_QK_DONE_CAP];
    int32_t vhead_done[GDN_I8_VHEAD_DONE_CAP];
    alignas(16) half y_scratch[GDN_I8_VHEAD_DONE_CAP * 128];
};

static GdnFp8sStreamScratch* get_gdn_fp8s_stream_scratch(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_retired[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<GdnFp8sStreamScratch>(
        s_slots, s_retired, s_mu, nullptr, 0u, 1u, true, stream);
}

}  // namespace

namespace {

constexpr int GDN_FP8_GROUP        = 32;   // 32 cols per FP32 scale (3.56x smaller than FP32)
constexpr int GDN_FP8_V_TILE       = 32;   // 1 group of 32 cols per CTA
constexpr int GDN_FP8_V_VEC4       = 8;    // 8 threads x 4 cols = 32 cols
constexpr int GDN_FP8_K_THREADS    = 32;   // 8 x 32 = 256 threads (8 warps)
constexpr int GDN_FP8_K_PER_THREAD = GDN_MAX_D / GDN_FP8_K_THREADS; // 4 rows x 4 cols = 16 floats
constexpr int GDN_FP8_NUM_WARPS    = 8;
constexpr float GDN_FP8_E4M3_MAX   = 448.0f;

constexpr int GDN_E8M0_V_VEC4      = 32;   // 32 lanes x 4 cols = 128 cols (full row in 1 warp)
constexpr int GDN_E8M0_K_THREADS   = 16;   // 32 x 16 = 512 threads (16 warps)
constexpr int GDN_E8M0_K_PER_THREAD = GDN_MAX_D / GDN_E8M0_K_THREADS; // 8 rows x 4 cols = 32 floats

__device__ __forceinline__ uint32_t fp8_e4m3_pack4(
    float v0, float v1, float v2, float v3, float inv_sc)
{
    __nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(
        make_float2(v0 * inv_sc, v1 * inv_sc), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(
        make_float2(v2 * inv_sc, v3 * inv_sc), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
}

__device__ __forceinline__ void fp8_e4m3_unpack4(
    uint32_t pkt, float sc, float out_v[4])
{
    __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(pkt & 0xFFFFu), __NV_E4M3);
    __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(pkt >> 16), __NV_E4M3);
    float2 f0 = __half22float2(half2(r0));
    float2 f1 = __half22float2(half2(r1));
    out_v[0] = f0.x * sc;
    out_v[1] = f0.y * sc;
    out_v[2] = f1.x * sc;
    out_v[3] = f1.y * sc;
}

__device__ __forceinline__ float fp8_e4m3_unpack1(uint8_t code, float sc) {
    __half_raw r = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(code), __NV_E4M3);
    return __half2float(half(r)) * sc;
}

__device__ __forceinline__ uint8_t fp8_e4m3_pack1(float v, float inv_sc) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_sc, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint8_t e8m0_encode_amax(float amax) {
    if (amax <= 0.0f) return 0u;
    uint32_t e = (__float_as_uint(amax) >> 23) & 0xFFu;
    if (e == 0u) return 0u;
    if (e > 253u) e = 253u;
    return static_cast<uint8_t>(e);
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t e) {
    if (e == 0u) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float e8m0_inv_to_f32(uint8_t e) {
    if (e == 0u) return 0.0f;
    return __uint_as_float((254u - static_cast<uint32_t>(e)) << 23);
}

__device__ __forceinline__ void e8m0_f16_load4(const half* ptr, float sc, float out_v[4]) {
    uint2 pkt = *reinterpret_cast<const uint2*>(ptr);
    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&pkt.x));
    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&pkt.y));
    out_v[0] = f0.x * sc;
    out_v[1] = f0.y * sc;
    out_v[2] = f1.x * sc;
    out_v[3] = f1.y * sc;
}

__device__ __forceinline__ void e8m0_f16_store4(half* ptr, const float in_v[4], float inv_sc) {
    half2 h0 = __floats2half2_rn(in_v[0] * inv_sc, in_v[1] * inv_sc);
    half2 h1 = __floats2half2_rn(in_v[2] * inv_sc, in_v[3] * inv_sc);
    uint2 pkt;
    pkt.x = *reinterpret_cast<const uint32_t*>(&h0);
    pkt.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(ptr) = pkt;
}

__global__ void gdn_fp8s_commit_kernel(
    half* __restrict__ base_conv,
    uint8_t* __restrict__ base_ssm,
    uint8_t* __restrict__ base_scales,
    const half* __restrict__ stage_conv,
    const uint8_t* __restrict__ stage_ssm,
    const uint8_t* __restrict__ stage_scales,
    const int32_t* __restrict__ d_slots,
    int32_t slots,
    int32_t num_gdn_layers,
    int64_t conv_bytes_per_ls,
    int64_t ssm_bytes_per_ls,
    int64_t scale_bytes_per_ls)
{
    es_internal::es_pdl_wait();
    int b = blockIdx.y;
    int slot = d_slots ? d_slots[b] : b;
    if (slot < 0 || slot >= slots) {
        gdn_pdl_trigger();
        return;
    }

    int64_t tid_global = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;

    for (int L = 0; L < num_gdn_layers; ++L) {
        int64_t ls = (int64_t)L * slots + slot;
        copy_bytes_grid_strided(
            reinterpret_cast<uint8_t*>(base_conv) + ls * conv_bytes_per_ls,
            reinterpret_cast<const uint8_t*>(stage_conv) + ls * conv_bytes_per_ls,
            conv_bytes_per_ls, tid_global, stride);
        copy_bytes_grid_strided(
            base_ssm + ls * ssm_bytes_per_ls,
            stage_ssm + ls * ssm_bytes_per_ls,
            ssm_bytes_per_ls, tid_global, stride);
        if (base_scales && stage_scales && scale_bytes_per_ls > 0) {
            copy_bytes_grid_strided(
                base_scales + ls * scale_bytes_per_ls,
                stage_scales + ls * scale_bytes_per_ls,
                scale_bytes_per_ls, tid_global, stride);
        }
    }
    gdn_pdl_trigger();
}

// ---------------------------------------------------------------------------
// Mode 1: Per-32-element FP32-scaled FP8-E4M3 state step kernel.
// Streams 1 group of 32 elements per K-row across 8 tx threads (s_reg[4][4], STACK == 0).
// Works for arbitrary bsz >= 1 and seqlen >= 1.
// ---------------------------------------------------------------------------
template <int WRITE_QK_CONV, bool FUSED_NORM_HAD = false>
__global__ __launch_bounds__(256, FUSED_NORM_HAD ? 4 : 2) void gdn_v2_step_fp8_e4m3_g32_kernel(
    const half* __restrict__ qkv,
    const half* __restrict__ conv_w,
    const half* __restrict__ conv_b,
    const half* src_conv,
    const uint8_t* src_ssm_fp8,
    const float* src_ssm_scales,
    half* dst_conv,
    uint8_t* dst_ssm_fp8,
    float* dst_ssm_scales,
    const half* __restrict__ a_proj,
    const half* __restrict__ b_proj,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const int32_t* __restrict__ d_slots,
    half* __restrict__ out,
    int32_t seqlen,
    int32_t k_heads, int32_t k_dim,
    int32_t v_heads, int32_t v_dim,
    int32_t group_factor,
    int64_t conv_per_ls, int64_t ssm_per_ls, int64_t scale_per_ls,
    int32_t slots, int32_t layer_idx,
    const half* __restrict__ z_f16 = nullptr,
    const half* __restrict__ norm_w_f16 = nullptr,
    const half* __restrict__ suh_f16 = nullptr,
    half* __restrict__ out_had = nullptr,
    float norm_eps = 1e-6f,
    int32_t is_sigmoid = 0,
    GdnFp8sStreamScratch* __restrict__ ws = nullptr)
{
    es_internal::es_pdl_wait();
    extern __shared__ float smem[];
    float* sh_q      = smem;                                            // [k_dim]
    float* sh_k      = sh_q + k_dim;                                    // [k_dim]
    float* sh_vv     = sh_k + k_dim;                                    // [32]
    float* sh_red_v  = sh_vv + GDN_FP8_V_TILE;                          // [8 * 32]
    float* sh_red_o  = sh_red_v + GDN_FP8_NUM_WARPS * GDN_FP8_V_TILE;   // [8 * 32]
    float* sh_scalar = sh_red_o + GDN_FP8_NUM_WARPS * GDN_FP8_V_TILE;   // [3] (decay, beta, q.k)
    float* sh_warps  = sh_scalar + 3;                                   // [3 * 8] (q2, k2, qk)
    __shared__ int sh_is_last;
    __shared__ half2 sh_cv[GDN_FP8_V_TILE][2];
    __shared__ half2 sh_cq[GDN_MAX_D][2];
    __shared__ half2 sh_ck[GDN_MAX_D][2];

    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int vt = blockIdx.z;
    const int kg = h / group_factor;
    const int tx = threadIdx.x;                                         // 0..7 (4 cols/thread)
    const int ty = threadIdx.y;                                         // 0..31 (k_dim slice)
    const int tid = ty * GDN_FP8_V_VEC4 + tx;                           // 0..255
    const int lane = tid & 31;
    const int warp_id = tid >> 5;                                       // 0..7
    const int j_base = vt * GDN_FP8_V_TILE + (tx << 2);
    const int j_conv = vt * GDN_FP8_V_TILE + tid;
    const int num_groups = v_dim / GDN_FP8_GROUP;

    const int slot = d_slots ? d_slots[b] : b;
    const bool slot_live = (slot >= 0 && slot < slots);
    const bool v_any_active = (j_base < v_dim);
    const bool v_full4 = (j_base + 3 < v_dim);
    const bool qk_active = (tid < k_dim);
    const bool v_conv_active = (tid < GDN_FP8_V_TILE) && (j_conv < v_dim);
    const bool v_live = slot_live && v_any_active;
    const bool qk_live = slot_live && qk_active;
    const bool v_conv_live = slot_live && v_conv_active;
    const bool qk_writer = (WRITE_QK_CONV == 1) && qk_live && (vt == 0) && (h == kg * group_factor);
    if constexpr (WRITE_QK_CONV == 2) {
        if (tid == 0) sh_is_last = 0;
    }

    const int width = 2 * k_heads * k_dim + v_heads * v_dim;
    const int64_t ls = (int64_t)layer_idx * slots + slot;

    if (v_conv_active) {
        sh_cv[tid][0] = __float2half2_rn(0.0f);
        sh_cv[tid][1] = __float2half2_rn(0.0f);
    }
    if (qk_active) {
        sh_cq[tid][0] = __float2half2_rn(0.0f);
        sh_cq[tid][1] = __float2half2_rn(0.0f);
        sh_ck[tid][0] = __float2half2_rn(0.0f);
        sh_ck[tid][1] = __float2half2_rn(0.0f);
    }

    float s_reg[GDN_FP8_K_PER_THREAD][4];
    #pragma unroll
    for (int m = 0; m < GDN_FP8_K_PER_THREAD; ++m) {
        s_reg[m][0] = 0.0f;
        s_reg[m][1] = 0.0f;
        s_reg[m][2] = 0.0f;
        s_reg[m][3] = 0.0f;
    }

    const int64_t ssm_head_off = ls * ssm_per_ls + (int64_t)h * k_dim * v_dim;
    const int64_t scale_head_off = ls * scale_per_ls + (int64_t)h * k_dim * num_groups;

    if (slot_live) {
        const half* cs = src_conv + ls * conv_per_ls;
        if (v_conv_active) {
            const int cvc = v_col(h, j_conv, k_heads, k_dim, v_dim);
            half2 t0, t1;
            i8_load_conv4_h2(cs + (int64_t)cvc * GDN_K, t0, t1);
            sh_cv[tid][0] = t0; sh_cv[tid][1] = t1;
        }
        if (qk_active) {
            const int qci = q_col(kg, tid, k_heads, k_dim);
            const int kci = k_col(kg, tid, k_heads, k_dim);
            half2 t0, t1;
            i8_load_conv4_h2(cs + (int64_t)qci * GDN_K, t0, t1);
            sh_cq[tid][0] = t0; sh_cq[tid][1] = t1;
            i8_load_conv4_h2(cs + (int64_t)kci * GDN_K, t0, t1);
            sh_ck[tid][0] = t0; sh_ck[tid][1] = t1;
        }
        if (v_any_active) {
            const uint8_t* ss_head = src_ssm_fp8 + ssm_head_off;
            const float* sc_head = src_ssm_scales + scale_head_off;
            const bool vec4_ok = v_full4 && (((uintptr_t)ss_head & 3u) == 0u);
            #pragma unroll
            for (int m = 0; m < GDN_FP8_K_PER_THREAD; ++m) {
                int i = ty + m * GDN_FP8_K_THREADS;
                if (i < k_dim) {
                    float sc = sc_head[i * num_groups + vt];
                    const uint8_t* row_p = ss_head + (i * v_dim + j_base);
                    if (vec4_ok) {
                        uint32_t pkt = *reinterpret_cast<const uint32_t*>(row_p);
                        fp8_e4m3_unpack4(pkt, sc, s_reg[m]);
                    } else {
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (j_base + c < v_dim) s_reg[m][c] = fp8_e4m3_unpack1(row_p[c], sc);
                        }
                    }
                }
            }
        }
    }

    const int64_t out_row_dim = (int64_t)v_heads * v_dim;
    const float q_scale = rsqrtf((float)k_dim);

    gdn_pdl_wait();

    const int loop_seqlen = FUSED_NORM_HAD ? 1 : seqlen;
    #pragma unroll 1
    for (int t = 0; t < loop_seqlen; ++t) {
        const int64_t tok = FUSED_NORM_HAD ? (int64_t)b : ((int64_t)b * seqlen + t);
        const half* row = qkv + tok * width;

        if (tid < GDN_FP8_V_TILE) {
            float vv = 0.0f;
            if (v_conv_live) {
                const int cvc = v_col(h, j_conv, k_heads, k_dim, v_dim);
                half xv = row[cvc];
                half2 cv0 = sh_cv[tid][0], cv1 = sh_cv[tid][1];
                half2 wv0, wv1;
                i8_load_conv4_h2(conv_w + (int64_t)cvc * GDN_K, wv0, wv1);
                float bv = conv_b ? __half2float(__ldg(conv_b + cvc)) : 0.0f;
                vv = silu_f(i8_conv4_shift_dot_f32(cv0, cv1, wv0, wv1, xv, bv));
                sh_cv[tid][0] = cv0; sh_cv[tid][1] = cv1;
            }
            sh_vv[tid] = vv;
        }

        float qv = 0.0f, kv = 0.0f;
        if (qk_live) {
            const int qci = q_col(kg, tid, k_heads, k_dim);
            const int kci = k_col(kg, tid, k_heads, k_dim);
            half2 cq0 = sh_cq[tid][0], cq1 = sh_cq[tid][1];
            half2 ck0 = sh_ck[tid][0], ck1 = sh_ck[tid][1];
            half2 wq0, wq1, wk0, wk1;
            i8_load_conv4_h2(conv_w + (int64_t)qci * GDN_K, wq0, wq1);
            i8_load_conv4_h2(conv_w + (int64_t)kci * GDN_K, wk0, wk1);
            float bq = conv_b ? __half2float(__ldg(conv_b + qci)) : 0.0f;
            float bk = conv_b ? __half2float(__ldg(conv_b + kci)) : 0.0f;
            qv = silu_f(i8_conv4_shift_dot_f32(cq0, cq1, wq0, wq1, row[qci], bq));
            kv = silu_f(i8_conv4_shift_dot_f32(ck0, ck1, wk0, wk1, row[kci], bk));
            sh_cq[tid][0] = cq0; sh_cq[tid][1] = cq1;
            sh_ck[tid][0] = ck0; sh_ck[tid][1] = ck1;
        }

        float q2 = qv * qv;
        float k2 = kv * kv;
        float qk = qv * kv;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            q2 += __shfl_xor_sync(0xFFFFFFFFu, q2, mask);
            k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, mask);
            qk += __shfl_xor_sync(0xFFFFFFFFu, qk, mask);
        }
        if (lane == 0) {
            sh_warps[warp_id] = q2;
            sh_warps[GDN_FP8_NUM_WARPS + warp_id] = k2;
            sh_warps[2 * GDN_FP8_NUM_WARPS + warp_id] = qk;
        }
        if (tid == 0 && slot_live) {
            float a_in = __half2float(a_proj[tok * v_heads + h]);
            float b_in = __half2float(b_proj[tok * v_heads + h]);
            float g    = -i8_fast_expf(A_log[h]) * softplus_f(a_in + dt_bias[h]);
            sh_scalar[0] = i8_fast_expf(g);
            sh_scalar[1] = sigmoid_f(b_in);
        }
        __syncthreads();

        if constexpr (WRITE_QK_CONV == 2) {
            if (t == 0 && tid == 0) {
                int qk_idx = b * k_heads + kg;
                int expected = group_factor * (int)gridDim.z;
                int arrived = atomicAdd(&ws->qk_done[qk_idx], 1) + 1;
                if (arrived == expected) {
                    atomicExch(&ws->qk_done[qk_idx], 0);
                    sh_is_last = 1;
                }
            }
        }

        if (qk_live) {
            float qn = (sh_warps[0] + sh_warps[1]) + (sh_warps[2] + sh_warps[3])
                     + (sh_warps[4] + sh_warps[5]) + (sh_warps[6] + sh_warps[7]);
            float kn = (sh_warps[8] + sh_warps[9]) + (sh_warps[10] + sh_warps[11])
                     + (sh_warps[12] + sh_warps[13]) + (sh_warps[14] + sh_warps[15]);
            float q_inv = rsqrtf(qn + 1e-6f) * q_scale;
            float k_inv = rsqrtf(kn + 1e-6f);
            sh_q[tid] = qv * q_inv;
            sh_k[tid] = kv * k_inv;
            if (tid == 0) {
                float qk_raw = (sh_warps[16] + sh_warps[17]) + (sh_warps[18] + sh_warps[19])
                             + (sh_warps[20] + sh_warps[21]) + (sh_warps[22] + sh_warps[23]);
                sh_scalar[2] = qk_raw * q_inv * k_inv;
            }
        }
        __syncthreads();

        const float decay = sh_scalar[0];
        const float beta  = sh_scalar[1];

        // Single-barrier algebraic recurrence: q^T S_new = q^T(gamma*S) + (q^T k) * delta^T.
        float vp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float op_base[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (v_live) {
            #pragma unroll
            for (int m = 0; m < GDN_FP8_K_PER_THREAD; ++m) {
                int i = ty + m * GDN_FP8_K_THREADS;
                if (i < k_dim) {
                    float ki = sh_k[i];
                    float qi = sh_q[i];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        float sv = s_reg[m][c] * decay;
                        s_reg[m][c] = sv;
                        vp[c] = fmaf(sv, ki, vp[c]);
                        op_base[c] = fmaf(sv, qi, op_base[c]);
                    }
                }
            }
        }
        sh_red_v[warp_id * GDN_FP8_V_TILE + (tx << 2) + (ty & 3)] =
            gdn_i8_warp_sum4_hi(vp[0], vp[1], vp[2], vp[3], lane);
        sh_red_o[warp_id * GDN_FP8_V_TILE + (tx << 2) + (ty & 3)] =
            gdn_i8_warp_sum4_hi(op_base[0], op_base[1], op_base[2], op_base[3], lane);
        __syncthreads();

        float delta[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int col_in_tile = (tx << 2) + c;
            float v_pred = ((sh_red_v[0 * GDN_FP8_V_TILE + col_in_tile] + sh_red_v[1 * GDN_FP8_V_TILE + col_in_tile])
                          + (sh_red_v[2 * GDN_FP8_V_TILE + col_in_tile] + sh_red_v[3 * GDN_FP8_V_TILE + col_in_tile]))
                         + ((sh_red_v[4 * GDN_FP8_V_TILE + col_in_tile] + sh_red_v[5 * GDN_FP8_V_TILE + col_in_tile])
                          + (sh_red_v[6 * GDN_FP8_V_TILE + col_in_tile] + sh_red_v[7 * GDN_FP8_V_TILE + col_in_tile]));
            delta[c] = beta * (sh_vv[col_in_tile] - v_pred);
        }

        if (v_live) {
            #pragma unroll
            for (int m = 0; m < GDN_FP8_K_PER_THREAD; ++m) {
                int i = ty + m * GDN_FP8_K_THREADS;
                if (i < k_dim) {
                    float ki = sh_k[i];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        s_reg[m][c] = fmaf(ki, delta[c], s_reg[m][c]);
                    }
                }
            }
        }

        if (ty == 0 && v_live) {
            const float kq_dot = sh_scalar[2];
            half* dst_o = nullptr;
            if constexpr (FUSED_NORM_HAD) {
                dst_o = out ? (out + tok * out_row_dim + (int64_t)h * v_dim + j_base)
                            : ((out_had && v_dim == 128) ? (ws->y_scratch + (int64_t)(b * v_heads + h) * 128 + j_base) : nullptr);
            } else {
                dst_o = out + tok * out_row_dim + (int64_t)h * v_dim + j_base;
            }
            if (dst_o) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    int col_in_tile = (tx << 2) + c;
                    float ob = ((sh_red_o[0 * GDN_FP8_V_TILE + col_in_tile] + sh_red_o[1 * GDN_FP8_V_TILE + col_in_tile])
                              + (sh_red_o[2 * GDN_FP8_V_TILE + col_in_tile] + sh_red_o[3 * GDN_FP8_V_TILE + col_in_tile]))
                             + ((sh_red_o[4 * GDN_FP8_V_TILE + col_in_tile] + sh_red_o[5 * GDN_FP8_V_TILE + col_in_tile])
                              + (sh_red_o[6 * GDN_FP8_V_TILE + col_in_tile] + sh_red_o[7 * GDN_FP8_V_TILE + col_in_tile]));
                    if (j_base + c < v_dim) dst_o[c] = __float2half_rn(fmaf(delta[c], kq_dot, ob));
                }
            }
        }

        if constexpr (!FUSED_NORM_HAD) {
            if (t + 1 < loop_seqlen) __syncthreads();
        }
    }

    if (dst_conv) {
        half* wdst = dst_conv + ls * conv_per_ls;
        if (v_conv_live) {
            const int cvc = v_col(h, j_conv, k_heads, k_dim, v_dim);
            i8_store_conv4_h2(wdst + (int64_t)cvc * GDN_K, sh_cv[tid][0], sh_cv[tid][1]);
        }
        if constexpr (WRITE_QK_CONV == 1) {
            if (qk_writer) {
                const int qci = q_col(kg, tid, k_heads, k_dim);
                const int kci = k_col(kg, tid, k_heads, k_dim);
                i8_store_conv4_h2(wdst + (int64_t)qci * GDN_K, sh_cq[tid][0], sh_cq[tid][1]);
                i8_store_conv4_h2(wdst + (int64_t)kci * GDN_K, sh_ck[tid][0], sh_ck[tid][1]);
            }
        } else if constexpr (WRITE_QK_CONV == 2) {
            if (sh_is_last && qk_live) {
                const int qci = q_col(kg, tid, k_heads, k_dim);
                const int kci = k_col(kg, tid, k_heads, k_dim);
                i8_store_conv4_h2(wdst + (int64_t)qci * GDN_K, sh_cq[tid][0], sh_cq[tid][1]);
                i8_store_conv4_h2(wdst + (int64_t)kci * GDN_K, sh_ck[tid][0], sh_ck[tid][1]);
            }
        }
    }

    // Stream 1 group of 32 elements at a time into uint8_t E4M3 codes + 1 FP32 scale.
    if (dst_ssm_fp8 && dst_ssm_scales && slot_live) {
        uint8_t* ds_head = dst_ssm_fp8 + ssm_head_off;
        float* dsc_head = dst_ssm_scales + scale_head_off;
        const bool vec4_ok = v_full4 && (((uintptr_t)ds_head & 3u) == 0u);
        #pragma unroll
        for (int m = 0; m < GDN_FP8_K_PER_THREAD; ++m) {
            int i = ty + m * GDN_FP8_K_THREADS;
            bool row_active = (i < k_dim) && v_any_active;
            float amax = 0.0f;
            if (row_active) {
                amax = fmaxf(
                    fmaxf(fabsf(s_reg[m][0]), fabsf(s_reg[m][1])),
                    fmaxf(fabsf(s_reg[m][2]), fabsf(s_reg[m][3])));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            if (row_active) {
                float sc = amax * (1.0f / GDN_FP8_E4M3_MAX);
                float inv_sc = (amax > 1e-30f) ? (GDN_FP8_E4M3_MAX / amax) : 0.0f;
                uint8_t* row_d = ds_head + (i * v_dim + j_base);
                if (vec4_ok) {
                    *reinterpret_cast<uint32_t*>(row_d) =
                        fp8_e4m3_pack4(s_reg[m][0], s_reg[m][1], s_reg[m][2], s_reg[m][3], inv_sc);
                } else {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (j_base + c < v_dim) row_d[c] = fp8_e4m3_pack1(s_reg[m][c], inv_sc);
                    }
                }
                if (tx == 0) {
                    dsc_head[i * num_groups + vt] = sc;
                }
            }
        }
    }

    if constexpr (FUSED_NORM_HAD) {
        if (out_had != nullptr) {
            if (warp_id == 0) {
                __threadfence();
                __syncwarp();
                const int vh_idx = b * v_heads + h;
                int arrived = 0;
                if (lane == 0) {
                    arrived = atomicAdd(&ws->vhead_done[vh_idx], 1);
                }
                const bool is_last = (__shfl_sync(0xFFFFFFFFu, arrived, 0) == (int)gridDim.z - 1);
                if (is_last) {
                    __threadfence();
                    if (slot_live) {
                        const half* y_head = out
                            ? (out + (int64_t)b * out_row_dim + (int64_t)h * 128)
                            : (ws->y_scratch + (int64_t)vh_idx * 128);
                        const half* z_head = z_f16 + (int64_t)b * out_row_dim + (int64_t)h * 128;
                        const int head_off = lane * 4;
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
                            uint2 zv = __ldcg(reinterpret_cast<const uint2*>(z_head + head_off));
                            float2 zp0 = __half22float2(*reinterpret_cast<const half2*>(&zv.x));
                            float2 zp1 = __half22float2(*reinterpret_cast<const half2*>(&zv.y));
                            z0 = zp0.x;
                            z1 = zp0.y;
                            z2 = zp1.x;
                            z3 = zp1.y;
                        } else {
                            z0 = __half2float(__ldcg(z_head + head_off + 0)); z1 = __half2float(__ldcg(z_head + head_off + 1));
                            z2 = __half2float(__ldcg(z_head + head_off + 2)); z3 = __half2float(__ldcg(z_head + head_off + 3));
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
                        float sq = fmaf(y0, y0, y1 * y1) + fmaf(y2, y2, y3 * y3);
                        #pragma unroll
                        for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, m);
                        float inv_rms = rsqrtf(fmaf(sq, 1.0f / 128.0f, norm_eps));
                        float g0 = is_sigmoid ? sigmoid_f(z0) : silu_f(z0);
                        float g1 = is_sigmoid ? sigmoid_f(z1) : silu_f(z1);
                        float g2 = is_sigmoid ? sigmoid_f(z2) : silu_f(z2);
                        float g3 = is_sigmoid ? sigmoid_f(z3) : silu_f(z3);
                        float v0 = (y0 * inv_rms) * ((w0 * s0) * g0);
                        float v1 = (y1 * inv_rms) * ((w1 * s1) * g1);
                        float v2 = (y2 * inv_rms) * ((w2 * s2) * g2);
                        float v3 = (y3 * inv_rms) * ((w3 * s3) * g3);
                        float t0 = v0 + v1, d0 = v0 - v1;
                        float t1 = v2 + v3, d1 = v2 - v3;
                        float h0 = t0 + t1, h1 = d0 + d1, h2 = t0 - t1, h3 = d0 - d1;
                        i8_shuffle_had_f4x32(h0, h1, h2, h3, lane);
                        half2 o0 = __floats2half2_rn(h0 * GDN_I8_HAD128_SCALE, h1 * GDN_I8_HAD128_SCALE);
                        half2 o1 = __floats2half2_rn(h2 * GDN_I8_HAD128_SCALE, h3 * GDN_I8_HAD128_SCALE);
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
                            out_head[head_off + 0] = __low2half(o0); out_head[head_off + 1] = __high2half(o0);
                            out_head[head_off + 2] = __low2half(o1); out_head[head_off + 3] = __high2half(o1);
                        }
                    }
                    __syncwarp();
                    if (lane == 0) atomicExch(&ws->vhead_done[vh_idx], 0);
                }
            }
        }
    }
    __syncthreads();
    gdn_pdl_trigger();
}

// ---------------------------------------------------------------------------
// Mode 2: Per-head-row E8M0-scaled FP16 state step kernel.
// 1 uint8_t power-of-two exponent per 128-element row (bit-shift scaling, 0 divisions).
// block = (32, 16, 1) = 512 threads: tx covers full 128-col row in 1 warp,
// ty covers 8 K-rows/thread (s_reg[8][4] = 32 floats, STACK == 0).
// Works for arbitrary bsz >= 1 and seqlen >= 1.
// ---------------------------------------------------------------------------
template <int WRITE_QK_CONV>
__global__ __launch_bounds__(512, 1) void gdn_v2_step_e8m0_f16_row_kernel(
    const half* __restrict__ qkv,
    const half* __restrict__ conv_w,
    const half* __restrict__ conv_b,
    const half* src_conv,
    const half* src_ssm_f16,
    const uint8_t* src_ssm_e8m0,
    half* dst_conv,
    half* dst_ssm_f16,
    uint8_t* dst_ssm_e8m0,
    const half* __restrict__ a_proj,
    const half* __restrict__ b_proj,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const int32_t* __restrict__ d_slots,
    half* __restrict__ out,
    int32_t seqlen,
    int32_t k_heads, int32_t k_dim,
    int32_t v_heads, int32_t v_dim,
    int32_t group_factor,
    int64_t conv_per_ls, int64_t ssm_per_ls, int64_t scale_per_ls,
    int32_t slots, int32_t layer_idx,
    GdnFp8sStreamScratch* __restrict__ ws)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_q[GDN_MAX_D];
    __shared__ float sh_k[GDN_MAX_D];
    __shared__ float sh_vv[GDN_MAX_D];
    __shared__ float sh_red[GDN_E8M0_K_THREADS][GDN_MAX_D];
    __shared__ float sh_warps[8];
    __shared__ float sh_scalar[2];
    __shared__ int sh_is_last;

    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int kg = h / group_factor;
    const int tx = threadIdx.x;                                         // 0..31 (4 v-cols/lane)
    const int ty = threadIdx.y;                                         // 0..15 (warp_id / k-slice)
    const int tid = ty * GDN_E8M0_V_VEC4 + tx;                          // 0..511
    const int j_base = tx << 2;                                         // 0, 4, ..., 124

    const int slot = d_slots ? d_slots[b] : b;
    const bool slot_live = (slot >= 0 && slot < slots);
    const bool v_any_active = (j_base < v_dim);
    const bool v_full4 = (j_base + 3 < v_dim);
    const bool qk_active = (tid < k_dim);
    const bool v_conv_active = (tid < v_dim);
    const bool v_live = slot_live && v_any_active;
    const bool qk_live = slot_live && qk_active;
    const bool v_conv_live = slot_live && v_conv_active;
    const bool qk_writer = (WRITE_QK_CONV == 1) && qk_live && (h == kg * group_factor);
    if constexpr (WRITE_QK_CONV == 2) {
        if (tid == 0) sh_is_last = 0;
    }

    const int width = 2 * k_heads * k_dim + v_heads * v_dim;
    const int64_t ls = (int64_t)layer_idx * slots + slot;

    const int cvc = v_col(h, tid, k_heads, k_dim, v_dim);
    const int qci = q_col(kg, tid, k_heads, k_dim);
    const int kci = k_col(kg, tid, k_heads, k_dim);

    half2 cv0 = __float2half2_rn(0.0f), cv1 = __float2half2_rn(0.0f);
    half2 cq0 = __float2half2_rn(0.0f), cq1 = __float2half2_rn(0.0f);
    half2 ck0 = __float2half2_rn(0.0f), ck1 = __float2half2_rn(0.0f);

    float s_reg[GDN_E8M0_K_PER_THREAD][4];
    #pragma unroll
    for (int m = 0; m < GDN_E8M0_K_PER_THREAD; ++m) {
        s_reg[m][0] = 0.0f;
        s_reg[m][1] = 0.0f;
        s_reg[m][2] = 0.0f;
        s_reg[m][3] = 0.0f;
    }

    const int64_t ssm_head_off = ls * ssm_per_ls + (int64_t)h * k_dim * v_dim;
    const int64_t scale_head_off = ls * scale_per_ls + (int64_t)h * k_dim;

    if (slot_live) {
        const half* cs = src_conv + ls * conv_per_ls;
        if (v_conv_active) {
            i8_load_conv4_h2(cs + (int64_t)cvc * GDN_K, cv0, cv1);
        }
        if (qk_active) {
            i8_load_conv4_h2(cs + (int64_t)qci * GDN_K, cq0, cq1);
            i8_load_conv4_h2(cs + (int64_t)kci * GDN_K, ck0, ck1);
        }
        if (v_any_active) {
            const half* ss_head = src_ssm_f16 + ssm_head_off;
            const uint8_t* sc_head = src_ssm_e8m0 + scale_head_off;
            const bool vec4_ok = v_full4 && ((v_dim & 3) == 0) && (((uintptr_t)ss_head & 7u) == 0u);
            #pragma unroll
            for (int m = 0; m < GDN_E8M0_K_PER_THREAD; ++m) {
                int i = ty + m * GDN_E8M0_K_THREADS;
                if (i < k_dim) {
                    float sc = e8m0_to_f32(sc_head[i]);
                    const half* row_p = ss_head + (int64_t)i * v_dim + j_base;
                    if (vec4_ok) {
                        e8m0_f16_load4(row_p, sc, s_reg[m]);
                    } else {
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (j_base + c < v_dim) s_reg[m][c] = __half2float(row_p[c]) * sc;
                        }
                    }
                }
            }
        }
    }

    const int64_t out_row_dim = (int64_t)v_heads * v_dim;
    const float q_scale = rsqrtf((float)k_dim);

    gdn_pdl_wait();

    #pragma unroll 1
    for (int t = 0; t < seqlen; ++t) {
        const int64_t tok = (int64_t)b * seqlen + t;
        const half* row = qkv + tok * width;

        if (tid < v_dim) {
            half xv = v_conv_live ? row[cvc] : __float2half(0.0f);
            float vv = 0.0f;
            if (v_conv_live) {
                half2 wv0, wv1;
                i8_load_conv4_h2(conv_w + (int64_t)cvc * GDN_K, wv0, wv1);
                float bv = conv_b ? __half2float(__ldg(conv_b + cvc)) : 0.0f;
                vv = silu_f(i8_conv4_shift_dot_f32(cv0, cv1, wv0, wv1, xv, bv));
            }
            sh_vv[tid] = vv;
        }

        float qv = 0.0f, kv = 0.0f;
        if (qk_live) {
            half2 wq0, wq1, wk0, wk1;
            i8_load_conv4_h2(conv_w + (int64_t)qci * GDN_K, wq0, wq1);
            i8_load_conv4_h2(conv_w + (int64_t)kci * GDN_K, wk0, wk1);
            float bq = conv_b ? __half2float(__ldg(conv_b + qci)) : 0.0f;
            float bk = conv_b ? __half2float(__ldg(conv_b + kci)) : 0.0f;
            qv = silu_f(i8_conv4_shift_dot_f32(cq0, cq1, wq0, wq1, row[qci], bq));
            kv = silu_f(i8_conv4_shift_dot_f32(ck0, ck1, wk0, wk1, row[kci], bk));
        }

        if (ty < 4) {
            float q2 = qv * qv;
            float k2 = kv * kv;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                q2 += __shfl_xor_sync(0xFFFFFFFFu, q2, mask);
                k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, mask);
            }
            if (tx == 0) {
                sh_warps[ty] = q2;
                sh_warps[4 + ty] = k2;
            }
        }
        if (tid == 0 && slot_live) {
            float a_in = __half2float(a_proj[tok * v_heads + h]);
            float b_in = __half2float(b_proj[tok * v_heads + h]);
            float g    = -i8_fast_expf(A_log[h]) * softplus_f(a_in + dt_bias[h]);
            sh_scalar[0] = i8_fast_expf(g);
            sh_scalar[1] = sigmoid_f(b_in);
        }
        __syncthreads();

        if constexpr (WRITE_QK_CONV == 2) {
            if (t == 0 && tid == 0) {
                int qk_idx = b * k_heads + kg;
                int arrived = atomicAdd(&ws->qk_done[qk_idx], 1) + 1;
                if (arrived == group_factor) {
                    atomicExch(&ws->qk_done[qk_idx], 0);
                    sh_is_last = 1;
                }
            }
        }

        if (qk_live) {
            float qn = (sh_warps[0] + sh_warps[1]) + (sh_warps[2] + sh_warps[3]);
            float kn = (sh_warps[4] + sh_warps[5]) + (sh_warps[6] + sh_warps[7]);
            sh_q[tid] = (qv * rsqrtf(qn + 1e-6f)) * q_scale;
            sh_k[tid] = kv * rsqrtf(kn + 1e-6f);
        }
        __syncthreads();

        const float decay = sh_scalar[0];
        const float beta  = sh_scalar[1];

        float vp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (v_live) {
            #pragma unroll
            for (int m = 0; m < GDN_E8M0_K_PER_THREAD; ++m) {
                int i = ty + m * GDN_E8M0_K_THREADS;
                if (i < k_dim) {
                    float ki = sh_k[i];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        s_reg[m][c] *= decay;
                        vp[c] = fmaf(s_reg[m][c], ki, vp[c]);
                    }
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            sh_red[ty][j_base + c] = vp[c];
        }
        __syncthreads();

        float delta[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int col = j_base + c;
            float s0 = (sh_red[0][col] + sh_red[1][col]) + (sh_red[2][col] + sh_red[3][col]);
            float s1 = (sh_red[4][col] + sh_red[5][col]) + (sh_red[6][col] + sh_red[7][col]);
            float s2 = (sh_red[8][col] + sh_red[9][col]) + (sh_red[10][col] + sh_red[11][col]);
            float s3 = (sh_red[12][col] + sh_red[13][col]) + (sh_red[14][col] + sh_red[15][col]);
            float v_pred = (s0 + s1) + (s2 + s3);
            delta[c] = (col < v_dim) ? (beta * (sh_vv[col] - v_pred)) : 0.0f;
        }
        __syncthreads();

        float op[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (v_live) {
            #pragma unroll
            for (int m = 0; m < GDN_E8M0_K_PER_THREAD; ++m) {
                int i = ty + m * GDN_E8M0_K_THREADS;
                if (i < k_dim) {
                    float ki = sh_k[i];
                    float qi = sh_q[i];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        float sv = fmaf(ki, delta[c], s_reg[m][c]);
                        s_reg[m][c] = sv;
                        op[c] = fmaf(sv, qi, op[c]);
                    }
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            sh_red[ty][j_base + c] = op[c];
        }
        __syncthreads();

        if (v_conv_live) {
            float s0 = (sh_red[0][tid] + sh_red[1][tid]) + (sh_red[2][tid] + sh_red[3][tid]);
            float s1 = (sh_red[4][tid] + sh_red[5][tid]) + (sh_red[6][tid] + sh_red[7][tid]);
            float s2 = (sh_red[8][tid] + sh_red[9][tid]) + (sh_red[10][tid] + sh_red[11][tid]);
            float s3 = (sh_red[12][tid] + sh_red[13][tid]) + (sh_red[14][tid] + sh_red[15][tid]);
            out[tok * out_row_dim + (int64_t)h * v_dim + tid] = __float2half_rn((s0 + s1) + (s2 + s3));
        }

        if (t + 1 < seqlen) __syncthreads();
    }

    if (dst_conv) {
        half* wdst = dst_conv + ls * conv_per_ls;
        if (v_conv_live) {
            i8_store_conv4_h2(wdst + (int64_t)cvc * GDN_K, cv0, cv1);
        }
        if constexpr (WRITE_QK_CONV == 1) {
            if (qk_writer) {
                i8_store_conv4_h2(wdst + (int64_t)qci * GDN_K, cq0, cq1);
                i8_store_conv4_h2(wdst + (int64_t)kci * GDN_K, ck0, ck1);
            }
        } else if constexpr (WRITE_QK_CONV == 2) {
            if (sh_is_last && qk_live) {
                i8_store_conv4_h2(wdst + (int64_t)qci * GDN_K, cq0, cq1);
                i8_store_conv4_h2(wdst + (int64_t)kci * GDN_K, ck0, ck1);
            }
        }
    }

    // Requantize updated state per-row into E8M0-scaled FP16 (bit-shift scaling, 0 divisions).
    if (dst_ssm_f16 && dst_ssm_e8m0 && slot_live) {
        half* ds_head = dst_ssm_f16 + ssm_head_off;
        uint8_t* dsc_head = dst_ssm_e8m0 + scale_head_off;
        const bool vec4_ok = v_full4 && ((v_dim & 3) == 0) && (((uintptr_t)ds_head & 7u) == 0u);
        #pragma unroll
        for (int m = 0; m < GDN_E8M0_K_PER_THREAD; ++m) {
            int i = ty + m * GDN_E8M0_K_THREADS;
            bool row_active = (i < k_dim) && v_any_active;
            float amax = 0.0f;
            if (row_active) {
                amax = fmaxf(
                    fmaxf(fabsf(s_reg[m][0]), fabsf(s_reg[m][1])),
                    fmaxf(fabsf(s_reg[m][2]), fabsf(s_reg[m][3])));
            }
            // Full 32-lane warp reduction across all 128 V-columns of K-row i.
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
            }
            if (row_active) {
                uint8_t e = e8m0_encode_amax(amax);
                float inv_sc = e8m0_inv_to_f32(e);
                half* row_d = ds_head + (int64_t)i * v_dim + j_base;
                if (vec4_ok) {
                    e8m0_f16_store4(row_d, s_reg[m], inv_sc);
                } else {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (j_base + c < v_dim) row_d[c] = __float2half_rn(s_reg[m][c] * inv_sc);
                    }
                }
                if (tx == 0) {
                    dsc_head[i] = e;
                }
            }
        }
    }
    gdn_pdl_trigger();
}

}  // namespace

extern "C" es_status_t es_gdn_step_v2_fp8s_state(
    const void* qkv,
    const void* conv_w,
    const void* conv_b,
    void* base_conv_state,
    void* base_ssm_state,
    void* base_ssm_scales,
    void* stage_conv_state,
    void* stage_ssm_state,
    void* stage_ssm_scales,
    const void* a_proj,
    const void* b_proj,
    const void* A_log,
    const void* dt_bias,
    const int32_t* d_slots,
    void* out,
    int32_t bsz,
    int32_t seqlen,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t group_factor,
    int32_t layer_idx,
    int32_t staged_mode,
    int32_t mode,
    uint64_t fp32_mask,
    es_stream_t stream)
{
    if (num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads > GDN_MAX_V_HEADS ||
        head_k_dim <= 0 || head_k_dim > GDN_MAX_D ||
        head_v_dim <= 0 || head_v_dim > GDN_MAX_D ||
        head_k_dim != head_v_dim ||
        slots <= 0 || num_gdn_layers <= 0 ||
        (group_factor <= 0 && group_factor != -1) ||
        (group_factor > 0 && num_k_heads * group_factor != num_v_heads) ||
        (group_factor == -1 && (num_v_heads % num_k_heads) != 0) ||
        (mode < 0 || mode > 2)) {
        return ES_ERR_INVALID_ARG;
    }
    const int gf = group_factor > 0 ? group_factor : (num_v_heads / num_k_heads);
    if (layer_idx < 0 || layer_idx >= num_gdn_layers) return ES_ERR_INVALID_ARG;
    if (bsz <= 0) return ES_OK;

    const bool use_fp32 = (mode == 0) || (layer_idx < 64 && (((fp32_mask >> layer_idx) & 1ULL) != 0ULL));
    const int width = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
    const int64_t conv_per_ls = (int64_t)width * GDN_K;
    const int64_t ssm_per_ls  = (int64_t)num_v_heads * head_k_dim * head_v_dim;
    cudaStream_t cu_stream = (cudaStream_t)stream;

    if (use_fp32) {
        if (staged_mode == 3) {
            if (!base_conv_state || !base_ssm_state || !stage_conv_state || !stage_ssm_state) {
                return ES_ERR_INVALID_ARG;
            }
            return gdn_launch_commit_f32(
                (half*)base_conv_state, (float*)base_ssm_state,
                (const half*)stage_conv_state, (const float*)stage_ssm_state,
                d_slots, bsz, slots, num_gdn_layers, conv_per_ls, ssm_per_ls, cu_stream);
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
        half* dst_conv = (staged_mode != 0) ? (half*)stage_conv_state : (half*)base_conv_state;
        float* dst_ssm = (staged_mode != 0) ? (float*)stage_ssm_state : (float*)base_ssm_state;
        return gdn_launch_step_f32(
            qkv, conv_w, conv_b, src_conv, src_ssm, dst_conv, dst_ssm,
            a_proj, b_proj, A_log, dt_bias, d_slots, out,
            bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
            conv_per_ls, ssm_per_ls, slots, layer_idx, 0, 0, cu_stream);
    }

    if (mode == 1 && (head_v_dim & (GDN_FP8_GROUP - 1)) != 0) {
        return ES_ERR_INVALID_ARG;
    }

    const int64_t scale_per_ls = (mode == 1)
        ? ((int64_t)num_v_heads * head_k_dim * (head_v_dim / GDN_FP8_GROUP))
        : ((int64_t)num_v_heads * head_k_dim);

    if (staged_mode == 3) {
        if (!base_conv_state || !base_ssm_state || !base_ssm_scales ||
            !stage_conv_state || !stage_ssm_state || !stage_ssm_scales) {
            return ES_ERR_INVALID_ARG;
        }
        if (bsz > 65535) return ES_ERR_INVALID_ARG;
        int blocks_x = num_gdn_layers * 8;
        if (blocks_x > 288) blocks_x = 288;
        dim3 cgrid((unsigned)blocks_x, (unsigned)bsz, 1);
        dim3 cblock(256, 1, 1);
        const int64_t ssm_bytes_per_ls = (mode == 1) ? ssm_per_ls : (ssm_per_ls * (int64_t)sizeof(half));
        const int64_t scale_bytes_per_ls = (mode == 1) ? (scale_per_ls * (int64_t)sizeof(float)) : scale_per_ls;
        cudaError_t err_c = gdn_launch_kernel_pdl(
            gdn_fp8s_commit_kernel, cgrid, cblock, 0, cu_stream,
            (half*)base_conv_state, (uint8_t*)base_ssm_state, (uint8_t*)base_ssm_scales,
            (const half*)stage_conv_state, (const uint8_t*)stage_ssm_state, (const uint8_t*)stage_ssm_scales,
            d_slots, slots, num_gdn_layers,
            conv_per_ls * (int64_t)sizeof(half), ssm_bytes_per_ls, scale_bytes_per_ls);
        if (err_c != cudaSuccess) {
            fprintf(stderr, "[es_gdn_step_v2_fp8s_state:commit] launch failed: %s\n", cudaGetErrorString(err_c));
            return ES_ERR_CUDA;
        }
        return ES_OK;
    }

    if (!qkv || !conv_w || !out || !a_proj || !b_proj || !A_log || !dt_bias ||
        !base_conv_state || !base_ssm_state || !base_ssm_scales) {
        return ES_ERR_INVALID_ARG;
    }
    if (seqlen <= 0) return ES_OK;
    if ((staged_mode == 1 || staged_mode == 2) &&
        (!stage_conv_state || !stage_ssm_state || !stage_ssm_scales)) {
        return ES_ERR_INVALID_ARG;
    }

    const half* src_conv = (staged_mode == 2) ? (const half*)stage_conv_state : (const half*)base_conv_state;
    const void* src_ssm  = (staged_mode == 2) ? stage_ssm_state : base_ssm_state;
    const void* src_sc   = (staged_mode == 2) ? stage_ssm_scales : base_ssm_scales;
    half* dst_conv = (staged_mode != 0) ? (half*)stage_conv_state : (half*)base_conv_state;
    void* dst_ssm  = (staged_mode != 0) ? stage_ssm_state : base_ssm_state;
    void* dst_sc   = (staged_mode != 0) ? stage_ssm_scales : base_ssm_scales;

    const int qk_mode = (dst_conv == nullptr)
        ? 0
        : ((src_conv != dst_conv)
            ? 1
            : (((int64_t)bsz * num_k_heads <= GDN_I8_QK_DONE_CAP) ? 2 : 0));

    GdnFp8sStreamScratch* ws = get_gdn_fp8s_stream_scratch(cu_stream);
    if (!ws) return ES_ERR_CUDA;
    cudaError_t err_s = cudaSuccess;
    if (mode == 1) {
        const int v_tiles = head_v_dim / GDN_FP8_V_TILE;
        dim3 step_grid((unsigned)bsz, (unsigned)num_v_heads, (unsigned)v_tiles);
        dim3 step_block((unsigned)GDN_FP8_V_VEC4, (unsigned)GDN_FP8_K_THREADS, 1);
        size_t smem_bytes = ((size_t)(2 * head_k_dim)
                           + (size_t)GDN_FP8_V_TILE
                           + (size_t)(2 * GDN_FP8_NUM_WARPS * GDN_FP8_V_TILE)
                           + 3 + (size_t)(3 * GDN_FP8_NUM_WARPS)) * sizeof(float);
        if (qk_mode == 2) {
            err_s = gdn_launch_kernel_pdl(
                gdn_v2_step_fp8_e4m3_g32_kernel<2, false>, step_grid, step_block, smem_bytes, cu_stream,
                (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
                src_conv, (const uint8_t*)src_ssm, (const float*)src_sc,
                dst_conv, (uint8_t*)dst_ssm, (float*)dst_sc,
                (const half*)a_proj, (const half*)b_proj,
                (const float*)A_log, (const float*)dt_bias,
                d_slots, (half*)out, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
                conv_per_ls, ssm_per_ls, scale_per_ls, slots, layer_idx,
                (const half*)nullptr, (const half*)nullptr, (const half*)nullptr, (half*)nullptr, 1e-6f, 0, ws);
        } else if (qk_mode == 1) {
            err_s = gdn_launch_kernel_pdl(
                gdn_v2_step_fp8_e4m3_g32_kernel<1, false>, step_grid, step_block, smem_bytes, cu_stream,
                (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
                src_conv, (const uint8_t*)src_ssm, (const float*)src_sc,
                dst_conv, (uint8_t*)dst_ssm, (float*)dst_sc,
                (const half*)a_proj, (const half*)b_proj,
                (const float*)A_log, (const float*)dt_bias,
                d_slots, (half*)out, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
                conv_per_ls, ssm_per_ls, scale_per_ls, slots, layer_idx,
                (const half*)nullptr, (const half*)nullptr, (const half*)nullptr, (half*)nullptr, 1e-6f, 0, ws);
        } else {
            err_s = gdn_launch_kernel_pdl(
                gdn_v2_step_fp8_e4m3_g32_kernel<0, false>, step_grid, step_block, smem_bytes, cu_stream,
                (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
                src_conv, (const uint8_t*)src_ssm, (const float*)src_sc,
                dst_conv, (uint8_t*)dst_ssm, (float*)dst_sc,
                (const half*)a_proj, (const half*)b_proj,
                (const float*)A_log, (const float*)dt_bias,
                d_slots, (half*)out, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
                conv_per_ls, ssm_per_ls, scale_per_ls, slots, layer_idx,
                (const half*)nullptr, (const half*)nullptr, (const half*)nullptr, (half*)nullptr, 1e-6f, 0, ws);
        }
    } else {
        dim3 step_grid((unsigned)bsz, (unsigned)num_v_heads, 1);
        dim3 step_block((unsigned)GDN_E8M0_V_VEC4, (unsigned)GDN_E8M0_K_THREADS, 1);
        if (qk_mode == 2) {
            err_s = gdn_launch_kernel_pdl(
                gdn_v2_step_e8m0_f16_row_kernel<2>, step_grid, step_block, 0, cu_stream,
                (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
                src_conv, (const half*)src_ssm, (const uint8_t*)src_sc,
                dst_conv, (half*)dst_ssm, (uint8_t*)dst_sc,
                (const half*)a_proj, (const half*)b_proj,
                (const float*)A_log, (const float*)dt_bias,
                d_slots, (half*)out, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
                conv_per_ls, ssm_per_ls, scale_per_ls, slots, layer_idx, ws);
        } else if (qk_mode == 1) {
            err_s = gdn_launch_kernel_pdl(
                gdn_v2_step_e8m0_f16_row_kernel<1>, step_grid, step_block, 0, cu_stream,
                (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
                src_conv, (const half*)src_ssm, (const uint8_t*)src_sc,
                dst_conv, (half*)dst_ssm, (uint8_t*)dst_sc,
                (const half*)a_proj, (const half*)b_proj,
                (const float*)A_log, (const float*)dt_bias,
                d_slots, (half*)out, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
                conv_per_ls, ssm_per_ls, scale_per_ls, slots, layer_idx, ws);
        } else {
            err_s = gdn_launch_kernel_pdl(
                gdn_v2_step_e8m0_f16_row_kernel<0>, step_grid, step_block, 0, cu_stream,
                (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
                src_conv, (const half*)src_ssm, (const uint8_t*)src_sc,
                dst_conv, (half*)dst_ssm, (uint8_t*)dst_sc,
                (const half*)a_proj, (const half*)b_proj,
                (const float*)A_log, (const float*)dt_bias,
                d_slots, (half*)out, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
                conv_per_ls, ssm_per_ls, scale_per_ls, slots, layer_idx, ws);
        }
    }

    if (err_s != cudaSuccess) {
        fprintf(stderr, "[es_gdn_step_v2_fp8s_state:step] launch failed: %s\n", cudaGetErrorString(err_s));
        return ES_ERR_CUDA;
    }

    if (qk_mode == 0 && dst_conv != nullptr) {
        cudaError_t err_q = launch_i8_qk_conv_update(
            (const half*)qkv, src_conv, dst_conv, d_slots, bsz, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim,
            conv_per_ls, slots, layer_idx, cu_stream);
        if (err_q != cudaSuccess) {
            fprintf(stderr, "[es_gdn_step_v2_fp8s_state:qk_conv] launch failed: %s\n", cudaGetErrorString(err_q));
            return ES_ERR_CUDA;
        }
    }
    return ES_OK;
}

extern "C" es_status_t es_gdn_step_v2_fp8s_state_fused_norm_had(
    const void* qkv,
    const void* conv_w,
    const void* conv_b,
    void* base_conv_state,
    void* base_ssm_state,
    void* base_ssm_scales,
    void* stage_conv_state,
    void* stage_ssm_state,
    void* stage_ssm_scales,
    const void* a_proj,
    const void* b_proj,
    const void* A_log,
    const void* dt_bias,
    const int32_t* d_slots,
    void* out_y_scratch,
    const void* z_f16,
    const void* norm_w_f16,
    const void* suh_f16,
    void* out_had,
    float norm_eps,
    int32_t is_sigmoid,
    int32_t bsz,
    int32_t seqlen,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t group_factor,
    int32_t layer_idx,
    int32_t staged_mode,
    int32_t mode,
    uint64_t fp32_mask,
    es_stream_t stream)
{
    if (mode != 1 || seqlen != 1 || head_k_dim != 128 || head_v_dim != 128 ||
        bsz <= 0 || num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads > GDN_MAX_V_HEADS ||
        slots <= 0 || num_gdn_layers <= 0 || layer_idx < 0 || layer_idx >= num_gdn_layers ||
        (int64_t)bsz * num_v_heads > GDN_I8_VHEAD_DONE_CAP ||
        !qkv || !conv_w || !a_proj || !b_proj || !A_log || !dt_bias ||
        !base_conv_state || !base_ssm_state || !base_ssm_scales || !z_f16 || !out_had) {
        return ES_ERR_INVALID_ARG;
    }
    if (layer_idx < 64 && (((fp32_mask >> layer_idx) & 1ULL) != 0ULL)) {
        return ES_ERR_INVALID_ARG;
    }
    const int gf = group_factor > 0 ? group_factor : (num_v_heads / num_k_heads);
    const int width = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
    const int64_t conv_per_ls = (int64_t)width * GDN_K;
    const int64_t ssm_per_ls  = (int64_t)num_v_heads * head_k_dim * head_v_dim;
    const int64_t scale_per_ls = (int64_t)num_v_heads * head_k_dim * (head_v_dim / GDN_FP8_GROUP);
    cudaStream_t cu_stream = (cudaStream_t)stream;

    if ((staged_mode == 1 || staged_mode == 2) &&
        (!stage_conv_state || !stage_ssm_state || !stage_ssm_scales)) {
        return ES_ERR_INVALID_ARG;
    }
    const half* src_conv = (staged_mode == 2) ? (const half*)stage_conv_state : (const half*)base_conv_state;
    const uint8_t* src_ssm = (staged_mode == 2) ? (const uint8_t*)stage_ssm_state : (const uint8_t*)base_ssm_state;
    const float* src_sc = (staged_mode == 2) ? (const float*)stage_ssm_scales : (const float*)base_ssm_scales;
    half* dst_conv = (staged_mode != 0) ? (half*)stage_conv_state : (half*)base_conv_state;
    uint8_t* dst_ssm = (staged_mode != 0) ? (uint8_t*)stage_ssm_state : (uint8_t*)base_ssm_state;
    float* dst_sc = (staged_mode != 0) ? (float*)stage_ssm_scales : (float*)base_ssm_scales;

    const int qk_mode = (dst_conv == nullptr)
        ? 0
        : ((src_conv != dst_conv)
            ? 1
            : (((int64_t)bsz * num_k_heads <= GDN_I8_QK_DONE_CAP) ? 2 : 0));

    const int v_tiles = head_v_dim / GDN_FP8_V_TILE;
    dim3 step_grid((unsigned)bsz, (unsigned)num_v_heads, (unsigned)v_tiles);
    dim3 step_block((unsigned)GDN_FP8_V_VEC4, (unsigned)GDN_FP8_K_THREADS, 1);
    size_t smem_bytes = ((size_t)(2 * head_k_dim)
                       + (size_t)GDN_FP8_V_TILE
                       + (size_t)(2 * GDN_FP8_NUM_WARPS * GDN_FP8_V_TILE)
                       + 3 + (size_t)(3 * GDN_FP8_NUM_WARPS)) * sizeof(float);

    GdnFp8sStreamScratch* ws = get_gdn_fp8s_stream_scratch(cu_stream);
    if (!ws) return ES_ERR_CUDA;
    auto launch = [&](auto kernel) {
        return gdn_launch_kernel_pdl(
            kernel, step_grid, step_block, smem_bytes, cu_stream,
            (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
            src_conv, src_ssm, src_sc, dst_conv, dst_ssm, dst_sc,
            (const half*)a_proj, (const half*)b_proj,
            (const float*)A_log, (const float*)dt_bias,
            d_slots, (half*)out_y_scratch, 1,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
            conv_per_ls, ssm_per_ls, scale_per_ls, slots, layer_idx,
            (const half*)z_f16, (const half*)norm_w_f16, (const half*)suh_f16,
            (half*)out_had, norm_eps, is_sigmoid, ws);
    };
    cudaError_t err_s = (qk_mode == 2)
        ? launch(gdn_v2_step_fp8_e4m3_g32_kernel<2, true>)
        : ((qk_mode == 1)
            ? launch(gdn_v2_step_fp8_e4m3_g32_kernel<1, true>)
            : launch(gdn_v2_step_fp8_e4m3_g32_kernel<0, true>));
    if (err_s != cudaSuccess) {
        fprintf(stderr, "[es_gdn_step_v2_fp8s_state_fused_norm_had:step] launch failed: %s\n", cudaGetErrorString(err_s));
        return ES_ERR_CUDA;
    }
    if (qk_mode == 0 && dst_conv != nullptr) {
        cudaError_t err_q = launch_i8_qk_conv_update(
            (const half*)qkv, src_conv, dst_conv, d_slots, bsz, 1,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim,
            conv_per_ls, slots, layer_idx, cu_stream);
        if (err_q != cudaSuccess) {
            fprintf(stderr, "[es_gdn_step_v2_fp8s_state_fused_norm_had:qk_conv] launch failed: %s\n", cudaGetErrorString(err_q));
            return ES_ERR_CUDA;
        }
    }
    return ES_OK;
}
