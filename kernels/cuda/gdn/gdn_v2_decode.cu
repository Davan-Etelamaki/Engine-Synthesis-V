#include "gdn_common.cuh"
#include <atomic>

namespace {

constexpr int GDN_DEC_V_TILE = 32;
constexpr int GDN_DEC_K_THREADS = 32;
constexpr int GDN_DEC_K_PER_THREAD = GDN_MAX_D / GDN_DEC_K_THREADS; // 4 rows/thread -> 16 floats/thread
constexpr int GDN_QK_DONE_CAP = 1024;
constexpr int GDN_VHEAD_DONE_CAP = 512;
constexpr float GDN_DEC_HAD128_SCALE = 0.08838834764831845f;  // 1 / sqrt(128)

__device__ int g_gdn_qk_done[GDN_QK_DONE_CAP];
__device__ int32_t g_gdn_vhead_done[GDN_VHEAD_DONE_CAP];
__device__ alignas(16) half g_gdn_y_scratch[GDN_VHEAD_DONE_CAP * 128];

// Bit-exact 4-way warp butterfly sum (6 shuffles vs 20: 2 @16, 1 @8, then 4, 2, 1).
// Lanes 8*r..8*r+7 receive warp_sum(v_r).
[[maybe_unused]] __device__ __forceinline__ float es_warp_sum4(
    float v0, float v1, float v2, float v3, int lane, unsigned mask = 0xFFFFFFFFu)
{
    const bool upper16 = (lane & 16) != 0;
    const float pair0 = (upper16 ? v2 : v0) + __shfl_xor_sync(mask, upper16 ? v0 : v2, 16);
    const float pair1 = (upper16 ? v3 : v1) + __shfl_xor_sync(mask, upper16 ? v1 : v3, 16);
    const bool upper8 = (lane & 8) != 0;
    float sum = (upper8 ? pair1 : pair0) + __shfl_xor_sync(mask, upper8 ? pair0 : pair1, 8);
    sum += __shfl_xor_sync(mask, sum, 4);
    sum += __shfl_xor_sync(mask, sum, 2);
    sum += __shfl_xor_sync(mask, sum, 1);
    return sum;
}

// Upper-half 4-way butterfly reduction across offsets 16 and 8 (3 shuffles vs 8).
// Lane with (lane >> 3) == c receives sum over {lane, lane^8, lane^16, lane^24} of v_c.
__device__ __forceinline__ float es_warp_sum4_hi(
    float v0, float v1, float v2, float v3, int lane, unsigned mask = 0xFFFFFFFFu)
{
    const bool upper16 = (lane & 16) != 0;
    const float pair0 = (upper16 ? v2 : v0) + __shfl_xor_sync(mask, upper16 ? v0 : v2, 16);
    const float pair1 = (upper16 ? v3 : v1) + __shfl_xor_sync(mask, upper16 ? v1 : v3, 16);
    const bool upper8 = (lane & 8) != 0;
    return (upper8 ? pair1 : pair0) + __shfl_xor_sync(mask, upper8 ? pair0 : pair1, 8);
}

template <int V_TILE>
__device__ __forceinline__ void gdn_dec_store_warp_red(
    float* sh_red, int warp_id, int tx, int ty, int lane,
    float v0, float v1, float v2, float v3)
{
    float s = es_warp_sum4_hi(v0, v1, v2, v3, lane);
    if constexpr (V_TILE == 32) {
        sh_red[warp_id * 32 + (tx << 2) + (ty & 3)] = s;
    } else {
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        if ((lane & 4) == 0) {
            sh_red[warp_id * 16 + (tx << 2) + (lane >> 3)] = s;
        }
    }
}

template <int NUM_WARPS>
__device__ __forceinline__ float gdn_dec_sum_warps(const float* base, int stride, int col) {
    if constexpr (NUM_WARPS == 8) {
        return ((base[0 * stride + col] + base[1 * stride + col])
              + (base[2 * stride + col] + base[3 * stride + col]))
             + ((base[4 * stride + col] + base[5 * stride + col])
              + (base[6 * stride + col] + base[7 * stride + col]));
    } else {
        return (base[0 * stride + col] + base[1 * stride + col])
             + (base[2 * stride + col] + base[3 * stride + col]);
    }
}

__device__ __forceinline__ void gdn_dec_shuffle_had_f4x32(
    float& h0, float& h1, float& h2, float& h3, const int lane_id)
{
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        uint32_t i0 = __float_as_uint(h0);
        uint32_t i1 = __float_as_uint(h1);
        uint32_t i2 = __float_as_uint(h2);
        uint32_t i3 = __float_as_uint(h3);
        uint64_t h01 = (uint64_t)i0 | (((uint64_t)i1) << 32);
        uint64_t h23 = (uint64_t)i2 | (((uint64_t)i3) << 32);
        uint64_t ph01 = __shfl_xor_sync(0xFFFFFFFFu, h01, i);
        uint64_t ph23 = __shfl_xor_sync(0xFFFFFFFFu, h23, i);
        float ph0 = __uint_as_float((uint32_t)(ph01 & 0xFFFFFFFFu));
        float ph1 = __uint_as_float((uint32_t)(ph01 >> 32));
        float ph2 = __uint_as_float((uint32_t)(ph23 & 0xFFFFFFFFu));
        float ph3 = __uint_as_float((uint32_t)(ph23 >> 32));
        int32_t sfm = -static_cast<int32_t>(lane_id & i) >> 31;
        i0 ^= sfm & 0x80000000u;
        i1 ^= sfm & 0x80000000u;
        i2 ^= sfm & 0x80000000u;
        i3 ^= sfm & 0x80000000u;
        h0 = __uint_as_float(i0) + ph0;
        h1 = __uint_as_float(i1) + ph1;
        h2 = __uint_as_float(i2) + ph2;
        h3 = __uint_as_float(i3) + ph3;
    }
}

__device__ __forceinline__ float gdn_dec_silu_f(float x) {
    return __fdividef(x, 1.0f + __expf(-x));
}

__device__ __forceinline__ float gdn_dec_sigmoid_f(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

__device__ __forceinline__ void gdn_dec_st_cs_f4(float* dst, float4 v) {
    asm volatile(
        "st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
        :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
        : "memory");
}

__device__ __forceinline__ void gdn_dec_st_cs_u2(void* dst, uint2 v) {
    asm volatile(
        "st.global.cs.v2.u32 [%0], {%1, %2};"
        :: "l"(dst), "r"(v.x), "r"(v.y)
        : "memory");
}

__device__ __forceinline__ void gdn_dec_store_out4(
    half* dst, float o0, float o1, float o2, float o3, int j_base, int v_dim)
{
    if (j_base + 3 < v_dim && (((uintptr_t)dst & 7u) == 0u)) {
        half2 h0 = __floats2half2_rn(o0, o1);
        half2 h1 = __floats2half2_rn(o2, o3);
        uint2 pkt;
        pkt.x = *reinterpret_cast<const uint32_t*>(&h0);
        pkt.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(dst) = pkt;
    } else {
        if (j_base + 0 < v_dim) dst[0] = __float2half(o0);
        if (j_base + 1 < v_dim) dst[1] = __float2half(o1);
        if (j_base + 2 < v_dim) dst[2] = __float2half(o2);
        if (j_base + 3 < v_dim) dst[3] = __float2half(o3);
    }
}

__device__ __forceinline__ void load_conv4_h2(const half* ptr, half2& h0, half2& h1) {
    if (((uintptr_t)ptr & 7u) == 0u) {
        uint2 raw = *reinterpret_cast<const uint2*>(ptr);
        h0 = *reinterpret_cast<const half2*>(&raw.x);
        h1 = *reinterpret_cast<const half2*>(&raw.y);
    } else {
        h0 = __halves2half2(ptr[0], ptr[1]);
        h1 = __halves2half2(ptr[2], ptr[3]);
    }
}

__device__ __forceinline__ void store_conv4_h2(half* ptr, half2 h0, half2 h1) {
    if (((uintptr_t)ptr & 7u) == 0u) {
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
    return ((fc0.x * fw0.x + fc0.y * fw0.y) + (fc1.x * fw1.x + fc1.y * fw1.y)) + bias;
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
    gdn_pdl_wait();
    int b = blockIdx.x;
    int kg = blockIdx.y;
    int i = threadIdx.x;
    int slot = d_slots ? d_slots[b] : b;
    bool active = (i < k_dim) && (dst_conv != nullptr) && (slot >= 0 && slot < slots);

    if (active) {
        int width = 2 * k_heads * k_dim + v_heads * v_dim;
        int64_t ls = (int64_t)layer_idx * slots + slot;
        int qci = q_col(kg, i, k_heads, k_dim);
        int kci = k_col(kg, i, k_heads, k_dim);

        const half* cs = src_conv + ls * conv_per_ls;

        bool did_ckpt = false;
        if constexpr (CHECKPOINT) {
            if (step_conv_stride_elems > 0) {
                half2 nq0, nq1, nk0, nk1;
                load_conv4_h2(cs + (int64_t)qci * GDN_K, nq0, nq1);
                load_conv4_h2(cs + (int64_t)kci * GDN_K, nk0, nk1);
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
            half2 nq0, nq1, nk0, nk1;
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
                load_conv4_h2(cs + (int64_t)qci * GDN_K, nq0, nq1);
                load_conv4_h2(cs + (int64_t)kci * GDN_K, nk0, nk1);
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
    gdn_pdl_trigger();
}

// ---------------------------------------------------------------------------
// FP32-State Step kernel (seqlen < GDN_WY_CHUNK): one CTA per (row b, v-head h, v-tile vt);
// v_tiles = 4 (V_TILE = 32 -> 192 CTAs on 48 v-heads = 102% SM fill on 188-SM Blackwell).
// blockDim = (GDN_DEC_V_VEC4=8, GDN_DEC_K_THREADS=32) = 256 threads (8 warps).
// Each thread loads/stores 4 contiguous floats (16B float4) per row -> 128B full cache line
// per row across 8 threads, 4 rows/thread = 16 floats/thread in s_reg[4][4].
// When WRITE_QK_CONV == 1 (src_conv != dst_conv), the designated CTA per k-head
// (vt == 0 && h % group_factor == 0) persists q/k conv windows inline.
// When WRITE_QK_CONV == 2 (src_conv == dst_conv, in-place decode), the last CTA
// per (b, kg) to finish reading src_conv (via atomicAdd on g_gdn_qk_done, zero
// spin-wait) persists q/k conv windows inline, eliminating the separate kernel launch.
// ---------------------------------------------------------------------------
template <bool CHECKPOINT, int WRITE_QK_CONV, int V_TILE = GDN_DEC_V_TILE>
__global__ __launch_bounds__((V_TILE / 4) * GDN_DEC_K_THREADS, 2) void gdn_v2_step_kernel(
    const half* __restrict__ qkv,
    const half* __restrict__ conv_w,
    const half* __restrict__ conv_b,          // nil => bias zero
    const half* src_conv, const float* src_ssm,
    half* dst_conv, float* dst_ssm,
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
    int32_t slots, int32_t layer_idx,
    int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems)
{
    static_assert(V_TILE == 16 || V_TILE == 32, "V_TILE must be 16 or 32");
    constexpr int V_VEC4 = V_TILE / 4;
    constexpr int NUM_WARPS = (V_VEC4 * GDN_DEC_K_THREADS) / 32;

    extern __shared__ float smem[];
    float* sh_q      = smem;                                          // [k_dim]
    float* sh_k      = sh_q + k_dim;                                  // [k_dim]
    float* sh_vv     = sh_k + k_dim;                                  // [2 * V_TILE] double-buffered
    float* sh_red_v  = sh_vv + 2 * V_TILE;                            // [NUM_WARPS * V_TILE]
    float* sh_red_o  = sh_red_v + NUM_WARPS * V_TILE;                 // [NUM_WARPS * V_TILE]
    float* sh_scalar = sh_red_o + NUM_WARPS * V_TILE;                 // [3] (decay, beta, q.k)
    float* sh_warps  = sh_scalar + 3;                                 // [3 * 4] (q2, k2, qk; k_dim <= 128)
    __shared__ int sh_is_last;

    int b = blockIdx.x;
    int h = blockIdx.y;
    int vt = blockIdx.z;
    int kg = h / group_factor;
    int tx = threadIdx.x;                                             // 0..V_VEC4-1
    int ty = threadIdx.y;                                             // 0..31 (k_dim slice)
    int tid = ty * V_VEC4 + tx;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int j_base = vt * V_TILE + (tx << 2);                             // 4 contiguous v-cols
    int j_conv = vt * V_TILE + tid;

    int slot = d_slots ? d_slots[b] : b;
    bool slot_live = (slot >= 0 && slot < slots);
    bool v_any_active = (j_base < v_dim);
    bool v_full4 = (j_base + 3 < v_dim);
    bool qk_active = (tid < k_dim);
    bool v_conv_active = (tid < V_TILE) && (j_conv < v_dim);
    bool v_live = slot_live && v_any_active;
    bool qk_live = slot_live && qk_active;
    bool v_conv_live = slot_live && v_conv_active;
    bool qk_writer = (WRITE_QK_CONV == 1) && qk_live && (vt == 0) && (h == kg * group_factor);
    if constexpr (WRITE_QK_CONV == 2) {
        if (tid == 0) sh_is_last = 0;
    }

    int width = 2 * k_heads * k_dim + v_heads * v_dim;
    int64_t ls = (int64_t)layer_idx * slots + slot;

    int cvc = v_col(h, j_conv, k_heads, k_dim, v_dim);
    int qci = q_col(kg, tid, k_heads, k_dim);
    int kci = k_col(kg, tid, k_heads, k_dim);

    half2 cv0 = __float2half2_rn(0.0f), cv1 = __float2half2_rn(0.0f);
    half2 cq0 = __float2half2_rn(0.0f), cq1 = __float2half2_rn(0.0f);
    half2 ck0 = __float2half2_rn(0.0f), ck1 = __float2half2_rn(0.0f);
    half2 wv0 = __float2half2_rn(0.0f), wv1 = __float2half2_rn(0.0f);
    half2 wq0 = __float2half2_rn(0.0f), wq1 = __float2half2_rn(0.0f);
    half2 wk0 = __float2half2_rn(0.0f), wk1 = __float2half2_rn(0.0f);
    float bv = 0.0f, bq = 0.0f, bk = 0.0f;

    if (v_conv_live) {
        load_conv4_h2(conv_w + (int64_t)cvc * GDN_K, wv0, wv1);
        if (conv_b) bv = __half2float(conv_b[cvc]);
    }
    if (qk_live) {
        load_conv4_h2(conv_w + (int64_t)qci * GDN_K, wq0, wq1);
        load_conv4_h2(conv_w + (int64_t)kci * GDN_K, wk0, wk1);
        if (conv_b) {
            bq = __half2float(conv_b[qci]);
            bk = __half2float(conv_b[kci]);
        }
    }

    float s_reg[GDN_DEC_K_PER_THREAD][4];
    #pragma unroll
    for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) s_reg[m][c] = 0.0f;
    }

    const int64_t ssm_head_off = ls * ssm_per_ls + (int64_t)h * k_dim * v_dim;

    if (slot_live) {
        const half* cs = src_conv + ls * conv_per_ls;
        if (v_conv_active) {
            load_conv4_h2(cs + (int64_t)cvc * GDN_K, cv0, cv1);
        }
        if (qk_active) {
            load_conv4_h2(cs + (int64_t)qci * GDN_K, cq0, cq1);
            load_conv4_h2(cs + (int64_t)kci * GDN_K, ck0, ck1);
        }
        if (v_any_active) {
            const float* ss_head = src_ssm + ssm_head_off;
            bool vec4_ok = v_full4 && ((v_dim & 3) == 0) && (((uintptr_t)ss_head & 15u) == 0u);
            if (vec4_ok) {
                #pragma unroll
                for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                    int i = ty + m * GDN_DEC_K_THREADS;
                    if (i < k_dim) {
                        float4 v = __ldcs(reinterpret_cast<const float4*>(ss_head + (int64_t)i * v_dim + j_base));
                        s_reg[m][0] = v.x; s_reg[m][1] = v.y; s_reg[m][2] = v.z; s_reg[m][3] = v.w;
                    }
                }
            } else {
                #pragma unroll
                for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                    int i = ty + m * GDN_DEC_K_THREADS;
                    if (i < k_dim) {
                        const float* row_s = ss_head + (int64_t)i * v_dim;
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (j_base + c < v_dim) s_reg[m][c] = row_s[j_base + c];
                        }
                    }
                }
            }
        }
    }

    float q_scale = rsqrtf((float)k_dim);
    int32_t out_row_dim = v_heads * v_dim;
    float neg_exp_a_log = 0.0f;
    float dt_bias_h = 0.0f;
    if (tid == 0 && slot_live) {
        neg_exp_a_log = -exp2f(A_log[h] * 1.4426950408889634f);
        dt_bias_h = dt_bias[h];
    }

    gdn_pdl_wait();

    #pragma unroll 1
    for (int t = 0; t < seqlen; ++t) {
        int64_t tok = (int64_t)b * seqlen + t;
        const half* row = qkv + tok * width;
        float* sh_vv_t = sh_vv + (t & 1) * V_TILE;

        if (tid < V_TILE) {
            half xv = v_conv_live ? row[cvc] : __float2half(0.0f);
            float vv = v_conv_live ? gdn_dec_silu_f(conv4_shift_dot_f32(cv0, cv1, wv0, wv1, xv, bv)) : 0.0f;
            sh_vv_t[tid] = vv;
        }

        float qv = 0.0f, kv = 0.0f;
        if (qk_live) {
            qv = gdn_dec_silu_f(conv4_shift_dot_f32(cq0, cq1, wq0, wq1, row[qci], bq));
            kv = gdn_dec_silu_f(conv4_shift_dot_f32(ck0, ck1, wk0, wk1, row[kci], bk));
        }

        // Fused q/k L2 norm + q.k dot reduction + scalar prep in a single barrier.
        // k_dim <= 128 so only warps 0..3 hold active q/k elements.
        if (warp_id < 4) {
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
                sh_warps[4 + warp_id] = k2;
                sh_warps[8 + warp_id] = qk;
            }
        }
        if (tid == 0) {
            if (slot_live) {
                float a_in = __half2float(a_proj[tok * v_heads + h]);
                float b_in = __half2float(b_proj[tok * v_heads + h]);
                float g    = neg_exp_a_log * softplus_f(a_in + dt_bias_h);
                sh_scalar[0] = __expf(g);
                sh_scalar[1] = gdn_dec_sigmoid_f(b_in);
            } else {
                sh_scalar[0] = 0.0f;
                sh_scalar[1] = 0.0f;
                sh_scalar[2] = 0.0f;
            }
        }
        __syncthreads();

        if constexpr (WRITE_QK_CONV == 2) {
            if (t == 0 && tid == 0) {
                int qk_idx = b * k_heads + kg;
                int expected = group_factor * (int)gridDim.z;
                int arrived = atomicAdd(&g_gdn_qk_done[qk_idx], 1) + 1;
                if (arrived == expected) {
                    atomicExch(&g_gdn_qk_done[qk_idx], 0);
                    sh_is_last = 1;
                }
            }
        }

        if (qk_live) {
            float qn = gdn_dec_sum_warps<4>(sh_warps, 1, 0);
            float kn = gdn_dec_sum_warps<4>(sh_warps + 4, 1, 0);
            float q_inv = rsqrtf(qn + 1e-6f) * q_scale;
            float k_inv = rsqrtf(kn + 1e-6f);
            sh_q[tid] = qv * q_inv;
            sh_k[tid] = kv * k_inv;
            if (tid == 0) {
                float qk_raw = gdn_dec_sum_warps<4>(sh_warps + 8, 1, 0);
                sh_scalar[2] = qk_raw * q_inv * k_inv;
            }
        }
        __syncthreads();

        float decay  = sh_scalar[0];
        float beta   = sh_scalar[1];

        // Single-barrier algebraic recurrence: q^T S_new = q^T(gamma*S) + (q^T k) * delta^T.
        float vp[4] = {0, 0, 0, 0};
        float op_base[4] = {0, 0, 0, 0};
        if (v_live) {
            #pragma unroll
            for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                int i = ty + m * GDN_DEC_K_THREADS;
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
        gdn_dec_store_warp_red<V_TILE>(sh_red_v, warp_id, tx, ty, lane, vp[0], vp[1], vp[2], vp[3]);
        gdn_dec_store_warp_red<V_TILE>(sh_red_o, warp_id, tx, ty, lane, op_base[0], op_base[1], op_base[2], op_base[3]);
        __syncthreads();

        float delta[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int col_in_tile = (tx << 2) + c;
            float v_pred = gdn_dec_sum_warps<NUM_WARPS>(sh_red_v, V_TILE, col_in_tile);
            delta[c] = beta * (sh_vv_t[col_in_tile] - v_pred);
        }

        if (ty == 0 && v_live) {
            float kq_dot = sh_scalar[2];
            int col0 = tx << 2;
            float o0 = fmaf(delta[0], kq_dot, gdn_dec_sum_warps<NUM_WARPS>(sh_red_o, V_TILE, col0 + 0));
            float o1 = fmaf(delta[1], kq_dot, gdn_dec_sum_warps<NUM_WARPS>(sh_red_o, V_TILE, col0 + 1));
            float o2 = fmaf(delta[2], kq_dot, gdn_dec_sum_warps<NUM_WARPS>(sh_red_o, V_TILE, col0 + 2));
            float o3 = fmaf(delta[3], kq_dot, gdn_dec_sum_warps<NUM_WARPS>(sh_red_o, V_TILE, col0 + 3));
            gdn_dec_store_out4(out + tok * out_row_dim + (int64_t)h * v_dim + j_base, o0, o1, o2, o3, j_base, v_dim);
        }

        if (v_live) {
            #pragma unroll
            for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                int i = ty + m * GDN_DEC_K_THREADS;
                if (i < k_dim) {
                    float ki = sh_k[i];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        s_reg[m][c] = fmaf(ki, delta[c], s_reg[m][c]);
                    }
                }
            }
        }

        if constexpr (CHECKPOINT) {
            if (step_conv_stride_elems > 0 && dst_conv) {
                half* wdst = dst_conv + (int64_t)t * step_conv_stride_elems + ls * conv_per_ls;
                if (v_conv_live) {
                    store_conv4_h2(wdst + (int64_t)cvc * GDN_K, cv0, cv1);
                }
                if constexpr (WRITE_QK_CONV == 1) {
                    if (qk_writer) {
                        store_conv4_h2(wdst + (int64_t)qci * GDN_K, cq0, cq1);
                        store_conv4_h2(wdst + (int64_t)kci * GDN_K, ck0, ck1);
                    }
                }
            }
            if (step_ssm_stride_elems > 0 && dst_ssm && v_live) {
                float* ds_head = dst_ssm + (int64_t)t * step_ssm_stride_elems + ssm_head_off;
                bool vec4_ok = v_full4 && ((v_dim & 3) == 0) && (((uintptr_t)ds_head & 15u) == 0u);
                if (vec4_ok) {
                    #pragma unroll
                    for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                        int i = ty + m * GDN_DEC_K_THREADS;
                        if (i < k_dim) {
                            gdn_dec_st_cs_f4(ds_head + (int64_t)i * v_dim + j_base,
                                make_float4(s_reg[m][0], s_reg[m][1], s_reg[m][2], s_reg[m][3]));
                        }
                    }
                } else {
                    #pragma unroll
                    for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                        int i = ty + m * GDN_DEC_K_THREADS;
                        if (i < k_dim) {
                            float* row_d = ds_head + (int64_t)i * v_dim;
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                if (j_base + c < v_dim) row_d[j_base + c] = s_reg[m][c];
                            }
                        }
                    }
                }
            }
        }
    }

    if ((!CHECKPOINT || step_conv_stride_elems == 0) && dst_conv) {
        half* wdst = dst_conv + ls * conv_per_ls;
        if (v_conv_live) {
            store_conv4_h2(wdst + (int64_t)cvc * GDN_K, cv0, cv1);
        }
        if constexpr (WRITE_QK_CONV == 1) {
            if (qk_writer) {
                store_conv4_h2(wdst + (int64_t)qci * GDN_K, cq0, cq1);
                store_conv4_h2(wdst + (int64_t)kci * GDN_K, ck0, ck1);
            }
        } else if constexpr (WRITE_QK_CONV == 2) {
            if (sh_is_last && qk_live) {
                store_conv4_h2(wdst + (int64_t)qci * GDN_K, cq0, cq1);
                store_conv4_h2(wdst + (int64_t)kci * GDN_K, ck0, ck1);
            }
        }
    }
    if ((!CHECKPOINT || step_ssm_stride_elems == 0) && dst_ssm && v_live) {
        float* ds_head = dst_ssm + ssm_head_off;
        bool vec4_ok = v_full4 && ((v_dim & 3) == 0) && (((uintptr_t)ds_head & 15u) == 0u);
        if (vec4_ok) {
            #pragma unroll
            for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                int i = ty + m * GDN_DEC_K_THREADS;
                if (i < k_dim) {
                    gdn_dec_st_cs_f4(ds_head + (int64_t)i * v_dim + j_base,
                        make_float4(s_reg[m][0], s_reg[m][1], s_reg[m][2], s_reg[m][3]));
                }
            }
        } else {
            #pragma unroll
            for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                int i = ty + m * GDN_DEC_K_THREADS;
                if (i < k_dim) {
                    float* row_d = ds_head + (int64_t)i * v_dim;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (j_base + c < v_dim) row_d[j_base + c] = s_reg[m][c];
                    }
                }
            }
        }
    }
    gdn_pdl_trigger();
}

// ---------------------------------------------------------------------------
// FP16-State Step kernel (seqlen < GDN_WY_CHUNK): one CTA per (row b, v-head h, v-tile vt);
// v_tiles = 4 (V_TILE = 32 -> 192 CTAs on 48 v-heads = 102% SM fill on 188-SM Blackwell).
// blockDim = (GDN_DEC_V_VEC4=8, GDN_DEC_K_THREADS=32) = 256 threads (8 warps),
// __launch_bounds__(256, 3). Loads/stores FP16 SSM state via coalesced 8B uint2
// (4 halves/thread -> 64B contiguous per row across 8 threads, 4 rows/warp instead of 16),
// unpacking into FP32 s_reg[4][4] (16 floats/thread, 0 spills).
// ---------------------------------------------------------------------------
template <bool CHECKPOINT, int WRITE_QK_CONV, int V_TILE = GDN_DEC_V_TILE>
__global__ __launch_bounds__((V_TILE / 4) * GDN_DEC_K_THREADS, 2) void gdn_v2_step_f16state_kernel(
    const half* __restrict__ qkv,
    const half* __restrict__ conv_w,
    const half* __restrict__ conv_b,          // nil => bias zero
    const half* src_conv, const half* src_ssm,
    half* dst_conv, half* dst_ssm,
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
    int32_t slots, int32_t layer_idx,
    int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems,
    const half* __restrict__ z_f16 = nullptr,
    const half* __restrict__ norm_w_f16 = nullptr,
    const half* __restrict__ suh_f16 = nullptr,
    half* __restrict__ out_had = nullptr,
    float norm_eps = 1e-6f,
    int32_t is_sigmoid = 0)
{
    static_assert(V_TILE == 16 || V_TILE == 32, "V_TILE must be 16 or 32");
    constexpr int V_VEC4 = V_TILE / 4;
    constexpr int NUM_WARPS = (V_VEC4 * GDN_DEC_K_THREADS) / 32;

    extern __shared__ float smem[];
    float* sh_q      = smem;                                          // [k_dim]
    float* sh_k      = sh_q + k_dim;                                  // [k_dim]
    float* sh_vv     = sh_k + k_dim;                                  // [2 * V_TILE] double-buffered
    float* sh_red_v  = sh_vv + 2 * V_TILE;                            // [NUM_WARPS * V_TILE]
    float* sh_red_o  = sh_red_v + NUM_WARPS * V_TILE;                 // [NUM_WARPS * V_TILE]
    float* sh_scalar = sh_red_o + NUM_WARPS * V_TILE;                 // [3] (decay, beta, q.k)
    float* sh_warps  = sh_scalar + 3;                                 // [3 * 4] (q2, k2, qk; k_dim <= 128)
    __shared__ int sh_is_last;

    int b = blockIdx.x;
    int h = blockIdx.y;
    int vt = blockIdx.z;
    int kg = h / group_factor;
    int tx = threadIdx.x;                                             // 0..V_VEC4-1
    int ty = threadIdx.y;                                             // 0..31 (k_dim slice)
    int tid = ty * V_VEC4 + tx;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int j_base = vt * V_TILE + (tx << 2);                             // 4 contiguous v-cols
    int j_conv = vt * V_TILE + tid;

    int slot = d_slots ? d_slots[b] : b;
    bool slot_live = (slot >= 0 && slot < slots);
    bool v_any_active = (j_base < v_dim);
    bool v_full4 = (j_base + 3 < v_dim);
    bool qk_active = (tid < k_dim);
    bool v_conv_active = (tid < V_TILE) && (j_conv < v_dim);
    bool v_live = slot_live && v_any_active;
    bool qk_live = slot_live && qk_active;
    bool v_conv_live = slot_live && v_conv_active;
    bool qk_writer = (WRITE_QK_CONV == 1) && qk_live && (vt == 0) && (h == kg * group_factor);
    if constexpr (WRITE_QK_CONV == 2) {
        if (tid == 0) sh_is_last = 0;
    }

    int width = 2 * k_heads * k_dim + v_heads * v_dim;
    int64_t ls = (int64_t)layer_idx * slots + slot;

    int cvc = v_col(h, j_conv, k_heads, k_dim, v_dim);
    int qci = q_col(kg, tid, k_heads, k_dim);
    int kci = k_col(kg, tid, k_heads, k_dim);

    half2 cv0 = __float2half2_rn(0.0f), cv1 = __float2half2_rn(0.0f);
    half2 cq0 = __float2half2_rn(0.0f), cq1 = __float2half2_rn(0.0f);
    half2 ck0 = __float2half2_rn(0.0f), ck1 = __float2half2_rn(0.0f);
    half2 wv0 = __float2half2_rn(0.0f), wv1 = __float2half2_rn(0.0f);
    half2 wq0 = __float2half2_rn(0.0f), wq1 = __float2half2_rn(0.0f);
    half2 wk0 = __float2half2_rn(0.0f), wk1 = __float2half2_rn(0.0f);
    float bv = 0.0f, bq = 0.0f, bk = 0.0f;

    if (v_conv_live) {
        load_conv4_h2(conv_w + (int64_t)cvc * GDN_K, wv0, wv1);
        if (conv_b) bv = __half2float(conv_b[cvc]);
    }
    if (qk_live) {
        load_conv4_h2(conv_w + (int64_t)qci * GDN_K, wq0, wq1);
        load_conv4_h2(conv_w + (int64_t)kci * GDN_K, wk0, wk1);
        if (conv_b) {
            bq = __half2float(conv_b[qci]);
            bk = __half2float(conv_b[kci]);
        }
    }

    float s_reg[GDN_DEC_K_PER_THREAD][4];
    #pragma unroll
    for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) s_reg[m][c] = 0.0f;
    }

    const int64_t ssm_head_off = ls * ssm_per_ls + (int64_t)h * k_dim * v_dim;

    if (slot_live) {
        const half* cs = src_conv + ls * conv_per_ls;
        if (v_conv_active) {
            load_conv4_h2(cs + (int64_t)cvc * GDN_K, cv0, cv1);
        }
        if (qk_active) {
            load_conv4_h2(cs + (int64_t)qci * GDN_K, cq0, cq1);
            load_conv4_h2(cs + (int64_t)kci * GDN_K, ck0, ck1);
        }
        if (v_any_active) {
            const half* ss_head = src_ssm + ssm_head_off;
            bool vec4_ok = v_full4 && ((v_dim & 3) == 0) && (((uintptr_t)ss_head & 7u) == 0u);
            if (vec4_ok) {
                #pragma unroll
                for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                    int i = ty + m * GDN_DEC_K_THREADS;
                    if (i < k_dim) {
                        uint2 pkt = __ldcs(reinterpret_cast<const uint2*>(ss_head + (i * v_dim + j_base)));
                        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&pkt.x));
                        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&pkt.y));
                        s_reg[m][0] = f0.x; s_reg[m][1] = f0.y;
                        s_reg[m][2] = f1.x; s_reg[m][3] = f1.y;
                    }
                }
            } else {
                #pragma unroll
                for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                    int i = ty + m * GDN_DEC_K_THREADS;
                    if (i < k_dim) {
                        const half* row_s = ss_head + i * v_dim;
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (j_base + c < v_dim) s_reg[m][c] = __half2float(row_s[j_base + c]);
                        }
                    }
                }
            }
        }
    }

    const float q_scale = rsqrtf((float)k_dim);
    float neg_exp_a_log = 0.0f;
    float dt_bias_h = 0.0f;
    if (tid == 0 && slot_live) {
        neg_exp_a_log = -exp2f(A_log[h] * 1.4426950408889634f);
        dt_bias_h = dt_bias[h];
    }

    gdn_pdl_wait();

    int32_t out_row_dim = v_heads * v_dim;

    #pragma unroll 1
    for (int t = 0; t < seqlen; ++t) {
        int64_t tok = (int64_t)b * seqlen + t;
        const half* row = qkv + tok * width;
        float* sh_vv_t = sh_vv + (t & 1) * V_TILE;

        if (tid < V_TILE) {
            half xv = v_conv_live ? row[cvc] : __float2half(0.0f);
            float vv = v_conv_live ? gdn_dec_silu_f(conv4_shift_dot_f32(cv0, cv1, wv0, wv1, xv, bv)) : 0.0f;
            sh_vv_t[tid] = vv;
        }

        float qv = 0.0f, kv = 0.0f;
        if (qk_live) {
            qv = gdn_dec_silu_f(conv4_shift_dot_f32(cq0, cq1, wq0, wq1, row[qci], bq));
            kv = gdn_dec_silu_f(conv4_shift_dot_f32(ck0, ck1, wk0, wk1, row[kci], bk));
        }

        if (warp_id < 4) {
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
                sh_warps[4 + warp_id] = k2;
                sh_warps[8 + warp_id] = qk;
            }
        }
        if (tid == 0) {
            if (slot_live) {
                float a_in = __half2float(a_proj[tok * v_heads + h]);
                float b_in = __half2float(b_proj[tok * v_heads + h]);
                float g    = neg_exp_a_log * softplus_f(a_in + dt_bias_h);
                sh_scalar[0] = __expf(g);
                sh_scalar[1] = gdn_dec_sigmoid_f(b_in);
            } else {
                sh_scalar[0] = 0.0f;
                sh_scalar[1] = 0.0f;
                sh_scalar[2] = 0.0f;
            }
        }
        __syncthreads();

        if constexpr (WRITE_QK_CONV == 2) {
            if (t == 0 && tid == 0) {
                int qk_idx = b * k_heads + kg;
                int expected = group_factor * (int)gridDim.z;
                int arrived = atomicAdd(&g_gdn_qk_done[qk_idx], 1) + 1;
                if (arrived == expected) {
                    atomicExch(&g_gdn_qk_done[qk_idx], 0);
                    sh_is_last = 1;
                }
            }
        }

        if (qk_live) {
            float qn = gdn_dec_sum_warps<4>(sh_warps, 1, 0);
            float kn = gdn_dec_sum_warps<4>(sh_warps + 4, 1, 0);
            float q_inv = rsqrtf(qn + 1e-6f) * q_scale;
            float k_inv = rsqrtf(kn + 1e-6f);
            sh_q[tid] = qv * q_inv;
            sh_k[tid] = kv * k_inv;
            if (tid == 0) {
                float qk_raw = gdn_dec_sum_warps<4>(sh_warps + 8, 1, 0);
                sh_scalar[2] = qk_raw * q_inv * k_inv;
            }
        }
        __syncthreads();

        float decay  = sh_scalar[0];
        float beta   = sh_scalar[1];

        // Single-barrier algebraic recurrence: q^T S_new = q^T(gamma*S) + (q^T k) * delta^T.
        float vp[4] = {0, 0, 0, 0};
        float op_base[4] = {0, 0, 0, 0};
        if (v_live) {
            #pragma unroll
            for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                int i = ty + m * GDN_DEC_K_THREADS;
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
        gdn_dec_store_warp_red<V_TILE>(sh_red_v, warp_id, tx, ty, lane, vp[0], vp[1], vp[2], vp[3]);
        gdn_dec_store_warp_red<V_TILE>(sh_red_o, warp_id, tx, ty, lane, op_base[0], op_base[1], op_base[2], op_base[3]);
        __syncthreads();

        float delta[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int col_in_tile = (tx << 2) + c;
            float v_pred = gdn_dec_sum_warps<NUM_WARPS>(sh_red_v, V_TILE, col_in_tile);
            delta[c] = beta * (sh_vv_t[col_in_tile] - v_pred);
        }

        if (v_live) {
            #pragma unroll
            for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                int i = ty + m * GDN_DEC_K_THREADS;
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
            float kq_dot = sh_scalar[2];
            int col0 = tx << 2;
            float o0 = fmaf(delta[0], kq_dot, gdn_dec_sum_warps<NUM_WARPS>(sh_red_o, V_TILE, col0 + 0));
            float o1 = fmaf(delta[1], kq_dot, gdn_dec_sum_warps<NUM_WARPS>(sh_red_o, V_TILE, col0 + 1));
            float o2 = fmaf(delta[2], kq_dot, gdn_dec_sum_warps<NUM_WARPS>(sh_red_o, V_TILE, col0 + 2));
            float o3 = fmaf(delta[3], kq_dot, gdn_dec_sum_warps<NUM_WARPS>(sh_red_o, V_TILE, col0 + 3));
            if (out) {
                gdn_dec_store_out4(out + tok * out_row_dim + (int64_t)h * v_dim + j_base, o0, o1, o2, o3, j_base, v_dim);
            } else if (out_had && seqlen == 1 && v_dim == 128) {
                gdn_dec_store_out4(g_gdn_y_scratch + (int64_t)(b * v_heads + h) * 128 + j_base, o0, o1, o2, o3, j_base, 128);
            }
        }

        if constexpr (CHECKPOINT) {
            if (step_conv_stride_elems > 0 && dst_conv) {
                half* wdst = dst_conv + (int64_t)t * step_conv_stride_elems + ls * conv_per_ls;
                if (v_conv_live) {
                    store_conv4_h2(wdst + (int64_t)cvc * GDN_K, cv0, cv1);
                }
                if constexpr (WRITE_QK_CONV == 1) {
                    if (qk_writer) {
                        store_conv4_h2(wdst + (int64_t)qci * GDN_K, cq0, cq1);
                        store_conv4_h2(wdst + (int64_t)kci * GDN_K, ck0, ck1);
                    }
                }
            }
            if (step_ssm_stride_elems > 0 && dst_ssm && v_live) {
                half* ds_head = dst_ssm + (int64_t)t * step_ssm_stride_elems + ssm_head_off;
                bool vec4_ok = v_full4 && ((v_dim & 3) == 0) && (((uintptr_t)ds_head & 7u) == 0u);
                if (vec4_ok) {
                    #pragma unroll
                    for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                        int i = ty + m * GDN_DEC_K_THREADS;
                        if (i < k_dim) {
                            half2 h0 = __floats2half2_rn(s_reg[m][0], s_reg[m][1]);
                            half2 h1 = __floats2half2_rn(s_reg[m][2], s_reg[m][3]);
                            uint2 pkt;
                            pkt.x = *reinterpret_cast<const uint32_t*>(&h0);
                            pkt.y = *reinterpret_cast<const uint32_t*>(&h1);
                            gdn_dec_st_cs_u2(ds_head + (int64_t)i * v_dim + j_base, pkt);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                        int i = ty + m * GDN_DEC_K_THREADS;
                        if (i < k_dim) {
                            half* row_d = ds_head + (int64_t)i * v_dim;
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                if (j_base + c < v_dim) row_d[j_base + c] = __float2half_rn(s_reg[m][c]);
                            }
                        }
                    }
                }
            }
        }
    }

    if (out_had != nullptr && seqlen == 1 && v_dim == 128) {
        if (warp_id == 0) {
            __threadfence();
            __syncwarp();
            const int vh_idx = b * v_heads + h;
            int arrived = 0;
            if (lane == 0) {
                arrived = atomicAdd(&g_gdn_vhead_done[vh_idx], 1);
            }
            const bool is_last = (__shfl_sync(0xFFFFFFFFu, arrived, 0) == (int)gridDim.z - 1);
            if (is_last) {
                __threadfence();
                if (slot_live) {
                    const half* y_head = out
                        ? (out + (int64_t)b * out_row_dim + (int64_t)h * 128)
                        : (g_gdn_y_scratch + (int64_t)vh_idx * 128);
                    const half* z_head = z_f16 + (int64_t)b * out_row_dim + (int64_t)h * 128;
                    const int head_off = lane * 4;
                    float y0, y1, y2, y3;
                    if ((reinterpret_cast<uintptr_t>(y_head + head_off) & 7u) == 0u) {
                        uint2 yv = __ldcg(reinterpret_cast<const uint2*>(y_head + head_off));
                        float2 yp0 = __half22float2(*reinterpret_cast<const half2*>(&yv.x));
                        float2 yp1 = __half22float2(*reinterpret_cast<const half2*>(&yv.y));
                        y0 = yp0.x; y1 = yp0.y; y2 = yp1.x; y3 = yp1.y;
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
                        z0 = zp0.x; z1 = zp0.y; z2 = zp1.x; z3 = zp1.y;
                    } else {
                        z0 = __half2float(z_head[head_off + 0]); z1 = __half2float(z_head[head_off + 1]);
                        z2 = __half2float(z_head[head_off + 2]); z3 = __half2float(z_head[head_off + 3]);
                    }

                    float w0 = 1.0f, w1 = 1.0f, w2 = 1.0f, w3 = 1.0f;
                    if (norm_w_f16) {
                        if ((reinterpret_cast<uintptr_t>(norm_w_f16 + head_off) & 7u) == 0u) {
                            uint2 wv = *reinterpret_cast<const uint2*>(norm_w_f16 + head_off);
                            float2 wp0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
                            float2 wp1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
                            w0 = wp0.x; w1 = wp0.y; w2 = wp1.x; w3 = wp1.y;
                        } else {
                            w0 = __half2float(norm_w_f16[head_off + 0]); w1 = __half2float(norm_w_f16[head_off + 1]);
                            w2 = __half2float(norm_w_f16[head_off + 2]); w3 = __half2float(norm_w_f16[head_off + 3]);
                        }
                    }

                    float s0 = 1.0f, s1 = 1.0f, s2 = 1.0f, s3 = 1.0f;
                    if (suh_f16) {
                        const int suh_off = h * 128 + head_off;
                        if ((reinterpret_cast<uintptr_t>(suh_f16 + suh_off) & 7u) == 0u) {
                            uint2 sv = *reinterpret_cast<const uint2*>(suh_f16 + suh_off);
                            float2 sp0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
                            float2 sp1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
                            s0 = sp0.x; s1 = sp0.y; s2 = sp1.x; s3 = sp1.y;
                        } else {
                            s0 = __half2float(suh_f16[suh_off + 0]); s1 = __half2float(suh_f16[suh_off + 1]);
                            s2 = __half2float(suh_f16[suh_off + 2]); s3 = __half2float(suh_f16[suh_off + 3]);
                        }
                    }

                    float sq = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3;
                    #pragma unroll
                    for (int m = 16; m > 0; m >>= 1) {
                        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, m);
                    }
                    float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + norm_eps);

                    float g0 = is_sigmoid ? gdn_dec_sigmoid_f(z0) : gdn_dec_silu_f(z0);
                    float g1 = is_sigmoid ? gdn_dec_sigmoid_f(z1) : gdn_dec_silu_f(z1);
                    float g2 = is_sigmoid ? gdn_dec_sigmoid_f(z2) : gdn_dec_silu_f(z2);
                    float g3 = is_sigmoid ? gdn_dec_sigmoid_f(z3) : gdn_dec_silu_f(z3);

                    float v0 = y0 * inv_rms * w0 * g0 * s0;
                    float v1 = y1 * inv_rms * w1 * g1 * s1;
                    float v2 = y2 * inv_rms * w2 * g2 * s2;
                    float v3 = y3 * inv_rms * w3 * g3 * s3;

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
                    atomicExch(&g_gdn_vhead_done[vh_idx], 0);
                }
                __threadfence();
            }
        }
    }

    if ((!CHECKPOINT || step_conv_stride_elems == 0) && dst_conv) {
        half* wdst = dst_conv + ls * conv_per_ls;
        if (v_conv_live) {
            store_conv4_h2(wdst + (int64_t)cvc * GDN_K, cv0, cv1);
        }
        if constexpr (WRITE_QK_CONV == 1) {
            if (qk_writer) {
                store_conv4_h2(wdst + (int64_t)qci * GDN_K, cq0, cq1);
                store_conv4_h2(wdst + (int64_t)kci * GDN_K, ck0, ck1);
            }
        } else if constexpr (WRITE_QK_CONV == 2) {
            if (sh_is_last && qk_live) {
                store_conv4_h2(wdst + (int64_t)qci * GDN_K, cq0, cq1);
                store_conv4_h2(wdst + (int64_t)kci * GDN_K, ck0, ck1);
            }
        }
    }
    if ((!CHECKPOINT || step_ssm_stride_elems == 0) && dst_ssm && v_live) {
        half* ds_head = dst_ssm + ssm_head_off;
        bool vec4_ok = v_full4 && ((v_dim & 3) == 0) && (((uintptr_t)ds_head & 7u) == 0u);
        if (vec4_ok) {
            #pragma unroll
            for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                int i = ty + m * GDN_DEC_K_THREADS;
                if (i < k_dim) {
                    half2 h0 = __floats2half2_rn(s_reg[m][0], s_reg[m][1]);
                    half2 h1 = __floats2half2_rn(s_reg[m][2], s_reg[m][3]);
                    uint2 pkt;
                    pkt.x = *reinterpret_cast<const uint32_t*>(&h0);
                    pkt.y = *reinterpret_cast<const uint32_t*>(&h1);
                    gdn_dec_st_cs_u2(ds_head + (i * v_dim + j_base), pkt);
                }
            }
        } else {
            #pragma unroll
            for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                int i = ty + m * GDN_DEC_K_THREADS;
                if (i < k_dim) {
                    half* row_d = ds_head + i * v_dim;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (j_base + c < v_dim) row_d[j_base + c] = __float2half_rn(s_reg[m][c]);
                    }
                }
            }
        }
    }
    gdn_pdl_trigger();
}

static int gdn_dec_num_sms() {
    static std::atomic<int> cached[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 128;
    int sms = cached[dev].load(std::memory_order_relaxed);
    if (sms == 0) {
        int attr = 0;
        sms = (cudaDeviceGetAttribute(&attr, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && attr > 0)
            ? attr : 128;
        cached[dev].store(sms, std::memory_order_relaxed);
    }
    return sms;
}

template <int V_TILE>
static cudaError_t gdn_launch_step_f32_vt(
    bool do_ckpt, int qk_mode,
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
    constexpr int V_VEC4 = V_TILE / 4;
    constexpr int NUM_WARPS = (V_VEC4 * GDN_DEC_K_THREADS) / 32;
    int v_tiles = (head_v_dim + V_TILE - 1) / V_TILE;
    dim3 grid((unsigned)bsz, (unsigned)num_v_heads, (unsigned)v_tiles);
    dim3 block((unsigned)V_VEC4, (unsigned)GDN_DEC_K_THREADS, 1);
    size_t smem_bytes = ((size_t)(2 * head_k_dim)
                       + (size_t)(2 * V_TILE)
                       + (size_t)(2 * NUM_WARPS * V_TILE)
                       + 3 + 12) * sizeof(float);
    auto run = [&](auto kernel, int64_t sc_str, int64_t ss_str) {
        return gdn_launch_kernel_pdl(
            kernel, grid, block, smem_bytes, cu_stream,
            (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
            src_conv, src_ssm, dst_conv, dst_ssm,
            (const half*)a_proj, (const half*)b_proj,
            (const float*)A_log, (const float*)dt_bias,
            d_slots, (half*)out, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
            conv_per_ls, ssm_per_ls, slots, layer_idx, sc_str, ss_str);
    };
    if (do_ckpt) {
        return (qk_mode == 1)
            ? run(gdn_v2_step_kernel<true, 1, V_TILE>, step_conv_stride_elems, step_ssm_stride_elems)
            : run(gdn_v2_step_kernel<true, 0, V_TILE>, step_conv_stride_elems, step_ssm_stride_elems);
    }
    if (qk_mode == 2) return run(gdn_v2_step_kernel<false, 2, V_TILE>, int64_t(0), int64_t(0));
    return (qk_mode == 1)
        ? run(gdn_v2_step_kernel<false, 1, V_TILE>, int64_t(0), int64_t(0))
        : run(gdn_v2_step_kernel<false, 0, V_TILE>, int64_t(0), int64_t(0));
}

template <int V_TILE>
static cudaError_t gdn_launch_step_f16_vt(
    bool do_ckpt, int qk_mode,
    const void* qkv, const void* conv_w, const void* conv_b,
    const half* src_conv, const half* src_ssm,
    half* dst_conv, half* dst_ssm,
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
    constexpr int V_VEC4 = V_TILE / 4;
    constexpr int NUM_WARPS = (V_VEC4 * GDN_DEC_K_THREADS) / 32;
    int v_tiles = (head_v_dim + V_TILE - 1) / V_TILE;
    dim3 grid((unsigned)bsz, (unsigned)num_v_heads, (unsigned)v_tiles);
    dim3 block((unsigned)V_VEC4, (unsigned)GDN_DEC_K_THREADS, 1);
    size_t smem_bytes = ((size_t)(2 * head_k_dim)
                       + (size_t)(2 * V_TILE)
                       + (size_t)(2 * NUM_WARPS * V_TILE)
                       + 3 + 12) * sizeof(float);
    auto run = [&](auto kernel, int64_t sc_str, int64_t ss_str) {
        return gdn_launch_kernel_pdl(
            kernel, grid, block, smem_bytes, cu_stream,
            (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
            src_conv, src_ssm, dst_conv, dst_ssm,
            (const half*)a_proj, (const half*)b_proj,
            (const float*)A_log, (const float*)dt_bias,
            d_slots, (half*)out, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
            conv_per_ls, ssm_per_ls, slots, layer_idx, sc_str, ss_str,
            z_f16, norm_w_f16, suh_f16, out_had, norm_eps, is_sigmoid);
    };
    if (do_ckpt) {
        return (qk_mode == 1)
            ? run(gdn_v2_step_f16state_kernel<true, 1, V_TILE>, step_conv_stride_elems, step_ssm_stride_elems)
            : run(gdn_v2_step_f16state_kernel<true, 0, V_TILE>, step_conv_stride_elems, step_ssm_stride_elems);
    }
    if (qk_mode == 2) return run(gdn_v2_step_f16state_kernel<false, 2, V_TILE>, int64_t(0), int64_t(0));
    return (qk_mode == 1)
        ? run(gdn_v2_step_f16state_kernel<false, 1, V_TILE>, int64_t(0), int64_t(0))
        : run(gdn_v2_step_f16state_kernel<false, 0, V_TILE>, int64_t(0), int64_t(0));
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
    const bool use_v16 = (int64_t)bsz * num_v_heads * ((head_v_dim + 31) / 32) < (int64_t)gdn_dec_num_sms();
    cudaError_t err_s = use_v16
        ? gdn_launch_step_f32_vt<16>(
            do_ckpt, qk_mode, qkv, conv_w, conv_b, src_conv, src_ssm, dst_conv, dst_ssm,
            a_proj, b_proj, A_log, dt_bias, d_slots, out, bsz, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
            conv_per_ls, ssm_per_ls, slots, layer_idx,
            step_conv_stride_elems, step_ssm_stride_elems, cu_stream)
        : gdn_launch_step_f32_vt<32>(
            do_ckpt, qk_mode, qkv, conv_w, conv_b, src_conv, src_ssm, dst_conv, dst_ssm,
            a_proj, b_proj, A_log, dt_bias, d_slots, out, bsz, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
            conv_per_ls, ssm_per_ls, slots, layer_idx,
            step_conv_stride_elems, step_ssm_stride_elems, cu_stream);
    if (err_s != cudaSuccess) {
        fprintf(stderr, "[es_gdn_step_v2:step] launch failed: %s\n", cudaGetErrorString(err_s));
        return ES_ERR_CUDA;
    }

    if (qk_mode == 0 && dst_conv != nullptr) {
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
            fprintf(stderr, "[es_gdn_step_v2:qk_conv] launch failed: %s\n", cudaGetErrorString(err_q));
            return ES_ERR_CUDA;
        }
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
    const bool use_v16 = (int64_t)bsz * num_v_heads * ((head_v_dim + 31) / 32) < (int64_t)gdn_dec_num_sms();
    cudaError_t err_s = use_v16
        ? gdn_launch_step_f16_vt<16>(
            do_ckpt, qk_mode, qkv, conv_w, conv_b, src_conv, src_ssm, dst_conv, dst_ssm,
            a_proj, b_proj, A_log, dt_bias, d_slots, out, bsz, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
            conv_per_ls, ssm_per_ls, slots, layer_idx,
            step_conv_stride_elems, step_ssm_stride_elems,
            nullptr, nullptr, nullptr, nullptr, 1e-6f, 0, cu_stream)
        : gdn_launch_step_f16_vt<32>(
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
            fprintf(stderr, "[es_gdn_step_v2_f16state:qk_conv] launch failed: %s\n", cudaGetErrorString(err_q));
            return ES_ERR_CUDA;
        }
    }
    return ES_OK;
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

    if (seqlen == 1 && (int64_t)bsz * num_v_heads <= GDN_VHEAD_DONE_CAP) {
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
        const bool use_v16 = (int64_t)bsz * num_v_heads * ((head_v_dim + 31) / 32) < (int64_t)gdn_dec_num_sms();
        cudaError_t err_s = use_v16
            ? gdn_launch_step_f16_vt<16>(
                false, qk_mode, qkv, conv_w, conv_b, src_conv, src_ssm, dst_conv, dst_ssm,
                a_proj, b_proj, A_log, dt_bias, d_slots, out_y_scratch, bsz, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
                conv_per_ls, ssm_per_ls, slots, layer_idx, int64_t(0), int64_t(0),
                (const half*)z_f16, (const half*)norm_w_f16, (const half*)suh_f16, (half*)out_had,
                norm_eps, is_sigmoid, cu_stream)
            : gdn_launch_step_f16_vt<32>(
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
            dim3 qk_grid((unsigned)bsz, (unsigned)num_k_heads, 1);
            dim3 qk_block((unsigned)(((head_k_dim + 31) / 32) * 32), 1, 1);
            cudaError_t err_q = gdn_launch_kernel_pdl(
                gdn_v2_qk_conv_update_kernel<false>, qk_grid, qk_block, 0, cu_stream,
                (const half*)qkv, src_conv, dst_conv, d_slots, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                conv_per_ls, slots, layer_idx, int64_t(0));
            if (err_q != cudaSuccess) {
                fprintf(stderr, "[es_gdn_step_v2_f16state_fused_norm_had:qk_conv] launch failed: %s\n", cudaGetErrorString(err_q));
                return ES_ERR_CUDA;
            }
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
