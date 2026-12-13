#include "gdn_common.cuh"
#include <atomic>

namespace {

constexpr int GDN_DEC_V_TILE = 32;
constexpr int GDN_DEC_K_THREADS = 32;
constexpr int GDN_DEC_K_PER_THREAD = GDN_MAX_D / GDN_DEC_K_THREADS;  // 4 rows/thread -> 16 floats/thread
constexpr int GDN_QK_DONE_CAP = 1024;
constexpr int GDN_VHEAD_DONE_CAP = 512;
constexpr float GDN_DEC_HAD128_SCALE = 0.08838834764831845f;  // 1 / sqrt(128)

__device__ int g_gdn_qk_done[GDN_QK_DONE_CAP];
__device__ int32_t g_gdn_vhead_done[GDN_VHEAD_DONE_CAP];
__device__ alignas(16) half g_gdn_y_scratch[GDN_VHEAD_DONE_CAP * 128];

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

// Full 32-lane 4-way butterfly reduction in 6 shuffles.
// Lane with (lane >> 3) == c receives the full 32-lane sum of v_c.
__device__ __forceinline__ float es_warp_sum4_full(
    float v0, float v1, float v2, float v3, int lane, unsigned mask = 0xFFFFFFFFu)
{
    float s = es_warp_sum4_hi(v0, v1, v2, v3, lane, mask);
    s += __shfl_xor_sync(mask, s, 4);
    s += __shfl_xor_sync(mask, s, 2);
    s += __shfl_xor_sync(mask, s, 1);
    return s;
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

template <int NUM_WARPS>
__device__ __forceinline__ float4 gdn_dec_sum_warps4(const float* base, int stride, int col0) {
    const float4* b4 = reinterpret_cast<const float4*>(base + col0);
    const int s4 = stride >> 2;
    float4 a = b4[0];
    #pragma unroll
    for (int w = 1; w < NUM_WARPS; ++w) {
        const float4 r = b4[w * s4];
        a.x += r.x;
        a.y += r.y;
        a.z += r.z;
        a.w += r.w;
    }
    return a;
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

// Evict-first streaming loads and stores for GDN recurrent SSM state.
template <typename SsmT>
__device__ __forceinline__ void gdn_dec_load_ssm4(const SsmT* ptr, float out[4]);

template <>
__device__ __forceinline__ void gdn_dec_load_ssm4<float>(const float* ptr, float out[4]) {
    const float4 v = __ldcs(reinterpret_cast<const float4*>(ptr));
    out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
}

template <>
__device__ __forceinline__ void gdn_dec_load_ssm4<half>(const half* ptr, float out[4]) {
    const uint2 pkt = __ldcs(reinterpret_cast<const uint2*>(ptr));
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&pkt.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&pkt.y));
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
}

template <typename SsmT>
__device__ __forceinline__ float gdn_dec_load_ssm1(const SsmT* ptr);

template <>
__device__ __forceinline__ float gdn_dec_load_ssm1<float>(const float* ptr) { return *ptr; }

template <>
__device__ __forceinline__ float gdn_dec_load_ssm1<half>(const half* ptr) { return __half2float(*ptr); }

template <typename SsmT>
__device__ __forceinline__ void gdn_dec_store_ssm4(SsmT* ptr, const float in[4]);

template <>
__device__ __forceinline__ void gdn_dec_store_ssm4<float>(float* ptr, const float in[4]) {
    asm volatile(
        "st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "f"(in[0]), "f"(in[1]), "f"(in[2]), "f"(in[3])
        : "memory");
}

template <>
__device__ __forceinline__ void gdn_dec_store_ssm4<half>(half* ptr, const float in[4]) {
    const half2 h0 = __floats2half2_rn(in[0], in[1]);
    const half2 h1 = __floats2half2_rn(in[2], in[3]);
    const uint32_t x = *reinterpret_cast<const uint32_t*>(&h0);
    const uint32_t y = *reinterpret_cast<const uint32_t*>(&h1);
    asm volatile(
        "st.global.cs.v2.u32 [%0], {%1, %2};"
        :: "l"(ptr), "r"(x), "r"(y)
        : "memory");
}

template <typename SsmT>
__device__ __forceinline__ void gdn_dec_store_ssm1(SsmT* ptr, float v);

template <>
__device__ __forceinline__ void gdn_dec_store_ssm1<float>(float* ptr, float v) { *ptr = v; }

template <>
__device__ __forceinline__ void gdn_dec_store_ssm1<half>(half* ptr, float v) { *ptr = __float2half_rn(v); }

template <bool ALIGNED = false>
__device__ __forceinline__ void gdn_dec_store_out4(
    half* dst, float o0, float o1, float o2, float o3, int j_base, int v_dim)
{
    if (ALIGNED || (j_base + 3 < v_dim && (((uintptr_t)dst & 7u) == 0u))) {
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

    gdn_pdl_wait();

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
    gdn_pdl_trigger();
}

// ---------------------------------------------------------------------------
// Unified FP32 / FP16-State Step kernel (seqlen < GDN_WY_CHUNK):
// One CTA per (row b, v-head h, v-tile vt), blockDim = (V_TILE/4, 32).
// Each thread holds 4 rows x 4 cols = 16 floats of S in s_reg[4][4].
// WRITE_QK_CONV == 1: designated CTA (vt == 0 && h == kg * gf) writes q/k conv.
// WRITE_QK_CONV == 2: last CTA per (b, kg) writes q/k conv in-place via atomicAdd.
// FUSED_NORM_HAD: seqlen == 1 fused gated RMSNorm + suh + Hadamard-128 epilogue.
// CAPTURE_KEEP: inline projection-keep capture of conv_hist_init/qkv/a/b.
// ---------------------------------------------------------------------------
template <
    typename SsmT,
    bool CHECKPOINT,
    int WRITE_QK_CONV,
    int V_TILE = GDN_DEC_V_TILE,
    bool FUSED_NORM_HAD = false,
    bool CAPTURE_KEEP = false,
    bool FIXED_D128 = FUSED_NORM_HAD>
__global__ __launch_bounds__((V_TILE / 4) * GDN_DEC_K_THREADS, (V_TILE == 16) ? 4 : 2) void gdn_v2_step_impl_kernel(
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
    half* __restrict__ conv_hist_init = nullptr)
{
    static_assert(V_TILE == 16 || V_TILE == 32, "V_TILE must be 16 or 32");
    constexpr int V_VEC4 = V_TILE / 4;
    constexpr int NUM_WARPS = (V_VEC4 * GDN_DEC_K_THREADS) / 32;
    constexpr bool WARP_K128 = FIXED_D128 && !FUSED_NORM_HAD;
    constexpr uintptr_t SSM_ALIGN_MASK = (sizeof(SsmT) == 4) ? 15u : 7u;

    const int k_dim_pad = (k_dim + 3) & ~3;
    extern __shared__ float smem[];
    float* sh_q      = smem;                                          // [k_dim_pad]
    float* sh_k      = sh_q + k_dim_pad;                              // [k_dim_pad]
    float* sh_vv     = sh_k + k_dim_pad;                              // [2 * V_TILE] double-buffered
    float* sh_red_v  = sh_vv + 2 * V_TILE;                            // [WARP_K128 ? 0 : NUM_WARPS * V_TILE]
    float* sh_red_o  = sh_red_v + (WARP_K128 ? 0 : NUM_WARPS * V_TILE);
    float* sh_scalar = sh_red_o + (WARP_K128 ? 0 : NUM_WARPS * V_TILE); // [6] double-buffered (decay, beta, q.k)
    float* sh_warps  = sh_scalar + 6;                                 // [3 * 4] (q2, k2, qk; k_dim <= 128)
    __shared__ int sh_is_last;

    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int vt = blockIdx.z;
    const int kg = h / group_factor;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * V_VEC4 + tx;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int v_grp = WARP_K128 ? warp_id : tx;
    const int k_lane = WARP_K128 ? lane : ty;
    const int j_base = vt * V_TILE + (v_grp << 2);
    const int j_conv = vt * V_TILE + tid;

    const int eff_k_dim = FIXED_D128 ? 128 : k_dim;
    const int eff_v_dim = FIXED_D128 ? 128 : v_dim;
    const int slot = d_slots ? d_slots[b] : b;
    const bool slot_live = (slot >= 0 && slot < slots);
    const bool v_any_active = FIXED_D128 ? true : (j_base < eff_v_dim);
    const bool v_full4 = FIXED_D128 ? true : (j_base + 3 < eff_v_dim);
    const bool qk_active = (FIXED_D128 && V_TILE == 16) ? true : (tid < eff_k_dim);
    const bool v_conv_active = FIXED_D128 ? (tid < V_TILE) : ((tid < V_TILE) && (j_conv < eff_v_dim));
    const bool v_live = slot_live && v_any_active;
    const bool qk_live = slot_live && qk_active;
    const bool v_conv_live = slot_live && v_conv_active;
    const bool qk_writer = (WRITE_QK_CONV == 1) && qk_live && (vt == 0) && (h == kg * group_factor);
    if constexpr (WRITE_QK_CONV == 2) {
        if (tid == 0) sh_is_last = 0;
    }

    const int width = 2 * k_heads * k_dim + v_heads * v_dim;
    const int64_t ls = (int64_t)layer_idx * slots + slot;

    const int cvc = v_col(h, j_conv, k_heads, k_dim, v_dim);
    const int qci = q_col(kg, tid, k_heads, k_dim);
    const int kci = k_col(kg, tid, k_heads, k_dim);

    half2 cv0 = __float2half2_rn(0.0f), cv1 = __float2half2_rn(0.0f);
    half2 cq0 = __float2half2_rn(0.0f), cq1 = __float2half2_rn(0.0f);
    half2 ck0 = __float2half2_rn(0.0f), ck1 = __float2half2_rn(0.0f);
    half2 wv0 = __float2half2_rn(0.0f), wv1 = __float2half2_rn(0.0f);
    half2 wq0 = __float2half2_rn(0.0f), wq1 = __float2half2_rn(0.0f);
    half2 wk0 = __float2half2_rn(0.0f), wk1 = __float2half2_rn(0.0f);
    float bv = 0.0f, bq = 0.0f, bk = 0.0f;

    if (v_conv_live) {
        load_conv4_h2<FIXED_D128>(conv_w + (int64_t)cvc * GDN_K, wv0, wv1);
        if (conv_b) bv = __half2float(__ldg(conv_b + cvc));
    }
    if (qk_live) {
        load_conv4_h2<FIXED_D128>(conv_w + (int64_t)qci * GDN_K, wq0, wq1);
        load_conv4_h2<FIXED_D128>(conv_w + (int64_t)kci * GDN_K, wk0, wk1);
        if (conv_b) {
            bq = __half2float(__ldg(conv_b + qci));
            bk = __half2float(__ldg(conv_b + kci));
        }
    }

    float s_reg[GDN_DEC_K_PER_THREAD][4];
    #pragma unroll
    for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) s_reg[m][c] = 0.0f;
    }

    const int64_t ssm_head_off = ls * ssm_per_ls + (int64_t)h * eff_k_dim * eff_v_dim;

    if (slot_live) {
        const half* cs = src_conv + ls * conv_per_ls;
        if (v_conv_active) {
            load_conv4_h2<FIXED_D128>(cs + (int64_t)cvc * GDN_K, cv0, cv1);
        }
        if (qk_active) {
            load_conv4_h2<FIXED_D128>(cs + (int64_t)qci * GDN_K, cq0, cq1);
            load_conv4_h2<FIXED_D128>(cs + (int64_t)kci * GDN_K, ck0, ck1);
        }
        if (v_any_active) {
            const SsmT* ss_head = src_ssm + ssm_head_off;
            const bool vec4_ok = FIXED_D128 || (v_full4 && ((eff_v_dim & 3) == 0) && (((uintptr_t)ss_head & SSM_ALIGN_MASK) == 0u));
            if (vec4_ok) {
                const int s_stride = GDN_DEC_K_THREADS * eff_v_dim;
                const SsmT* s_ptr = ss_head + k_lane * eff_v_dim + j_base;
                #pragma unroll
                for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                    int i = k_lane + m * GDN_DEC_K_THREADS;
                    if (FIXED_D128 || i < eff_k_dim) {
                        gdn_dec_load_ssm4<SsmT>(s_ptr, s_reg[m]);
                    }
                    s_ptr += s_stride;
                }
            } else {
                #pragma unroll
                for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                    int i = k_lane + m * GDN_DEC_K_THREADS;
                    if (FIXED_D128 || i < eff_k_dim) {
                        const SsmT* row_s = ss_head + i * eff_v_dim;
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (j_base + c < eff_v_dim) s_reg[m][c] = gdn_dec_load_ssm1<SsmT>(row_s + j_base + c);
                        }
                    }
                }
            }
        }
    }

    const float q_scale = FIXED_D128 ? GDN_DEC_HAD128_SCALE : rsqrtf((float)k_dim);
    const int32_t out_row_dim = v_heads * eff_v_dim;
    float neg_exp_a_log = 0.0f;
    float dt_bias_h = 0.0f;
    if (tid == 0 && slot_live) {
        neg_exp_a_log = -exp2f(__ldg(A_log + h) * 1.4426950408889634f);
        dt_bias_h = __ldg(dt_bias + h);
    }

    gdn_pdl_wait();

    if constexpr (CAPTURE_KEEP) {
        if (v_conv_live) {
            half* dst_hv = conv_hist_init + (int64_t)cvc * 3;
            dst_hv[0] = __high2half(cv0);
            dst_hv[1] = __low2half(cv1);
            dst_hv[2] = __high2half(cv1);
        }
        if (qk_writer) {
            half* dst_hq = conv_hist_init + (int64_t)qci * 3;
            dst_hq[0] = __high2half(cq0);
            dst_hq[1] = __low2half(cq1);
            dst_hq[2] = __high2half(cq1);
            half* dst_hk = conv_hist_init + (int64_t)kci * 3;
            dst_hk[0] = __high2half(ck0);
            dst_hk[1] = __low2half(ck1);
            dst_hk[2] = __high2half(ck1);
        }
    }

    const int loop_seqlen = FUSED_NORM_HAD ? 1 : seqlen;
    const int64_t tok_base = FUSED_NORM_HAD ? (int64_t)b : ((int64_t)b * seqlen);
    const half* row = qkv + tok_base * width;
    const half* a_ptr = a_proj + tok_base * v_heads + h;
    const half* b_ptr = b_proj + tok_base * v_heads + h;
    half* out_ptr = out ? (out + tok_base * out_row_dim + (int64_t)h * eff_v_dim + j_base) : nullptr;
    half* keep_qkv_row = CAPTURE_KEEP ? (keep_qkv + tok_base * width) : nullptr;
    half* keep_a_ptr = CAPTURE_KEEP ? (keep_a + tok_base * v_heads + h) : nullptr;
    half* keep_b_ptr = CAPTURE_KEEP ? (keep_b + tok_base * v_heads + h) : nullptr;
    half* wdst_ckpt = (CHECKPOINT && dst_conv) ? (dst_conv + ls * conv_per_ls) : nullptr;
    SsmT* ds_head_ckpt = (CHECKPOINT && dst_ssm) ? (dst_ssm + ssm_head_off) : nullptr;
    #pragma unroll 1
    for (int t = 0; t < loop_seqlen; ++t) {
        float* sh_vv_t = FUSED_NORM_HAD ? sh_vv : (sh_vv + (t & 1) * V_TILE);
        float* sh_scalar_t = WARP_K128 ? (sh_scalar + (t & 1) * 3) : sh_scalar;

        if (tid < V_TILE) {
            half xv = v_conv_live ? __ldg(row + cvc) : __float2half(0.0f);
            if constexpr (CAPTURE_KEEP) {
                if (v_conv_live) keep_qkv_row[cvc] = xv;
            }
            float vv = v_conv_live ? gdn_dec_silu_f(conv4_shift_dot_f32(cv0, cv1, wv0, wv1, xv, bv)) : 0.0f;
            sh_vv_t[tid] = vv;
        }

        float qv = 0.0f, kv = 0.0f;
        if (qk_live) {
            half xq = __ldg(row + qci);
            half xk = __ldg(row + kci);
            if constexpr (CAPTURE_KEEP) {
                if (qk_writer) {
                    keep_qkv_row[qci] = xq;
                    keep_qkv_row[kci] = xk;
                }
            }
            qv = gdn_dec_silu_f(conv4_shift_dot_f32(cq0, cq1, wq0, wq1, xq, bq));
            kv = gdn_dec_silu_f(conv4_shift_dot_f32(ck0, ck1, wk0, wk1, xk, bk));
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
                half ha = __ldg(a_ptr);
                half hb = __ldg(b_ptr);
                if constexpr (CAPTURE_KEEP) {
                    if (vt == 0) {
                        *keep_a_ptr = ha;
                        *keep_b_ptr = hb;
                    }
                }
                float a_in = __half2float(ha);
                float b_in = __half2float(hb);
                float g    = neg_exp_a_log * softplus_f(a_in + dt_bias_h);
                sh_scalar_t[0] = __expf(g);
                sh_scalar_t[1] = gdn_dec_sigmoid_f(b_in);
            } else {
                sh_scalar_t[0] = 0.0f;
                sh_scalar_t[1] = 0.0f;
                sh_scalar_t[2] = 0.0f;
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
                sh_scalar_t[2] = qk_raw * q_inv * k_inv;
            }
        }
        __syncthreads();

        const float decay = sh_scalar_t[0];
        const float beta  = sh_scalar_t[1];

        // Single-barrier algebraic recurrence: q^T S_new = q^T(gamma*S) + (q^T k) * delta^T.
        float vp[4] = {0, 0, 0, 0};
        float op_base[4] = {0, 0, 0, 0};
        float k_reg[GDN_DEC_K_PER_THREAD];
        const bool full_k = FIXED_D128 ? true : (k_dim == GDN_MAX_D);
        if (v_live) {
            #pragma unroll
            for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                int i = k_lane + m * GDN_DEC_K_THREADS;
                if (full_k || i < eff_k_dim) {
                    const float ki = sh_k[i];
                    const float qi = sh_q[i];
                    k_reg[m] = ki;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        float sv = s_reg[m][c] * decay;
                        s_reg[m][c] = sv;
                        if (m == 0) {
                            vp[c] = sv * ki;
                            op_base[c] = sv * qi;
                        } else {
                            vp[c] = fmaf(sv, ki, vp[c]);
                            op_base[c] = fmaf(sv, qi, op_base[c]);
                        }
                    }
                } else {
                    k_reg[m] = 0.0f;
                }
            }
        }
        const int col0 = v_grp << 2;
        float delta[4];
        if constexpr (WARP_K128) {
            const float v_pred_c = es_warp_sum4_full(vp[0], vp[1], vp[2], vp[3], lane);
            const float vv_c = sh_vv_t[col0 + (lane >> 3)];
            const float delta_c = beta * (vv_c - v_pred_c);
            delta[0] = __shfl_sync(0xFFFFFFFFu, delta_c, 0);
            delta[1] = __shfl_sync(0xFFFFFFFFu, delta_c, 8);
            delta[2] = __shfl_sync(0xFFFFFFFFu, delta_c, 16);
            delta[3] = __shfl_sync(0xFFFFFFFFu, delta_c, 24);

            if (v_live) {
                #pragma unroll
                for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                    const float ki = k_reg[m];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        s_reg[m][c] = fmaf(ki, delta[c], s_reg[m][c]);
                    }
                }
            }

            const float ob_c = es_warp_sum4_full(op_base[0], op_base[1], op_base[2], op_base[3], lane);
            const float o_c = fmaf(delta_c, sh_scalar_t[2], ob_c);
            const float o1 = __shfl_sync(0xFFFFFFFFu, o_c, 8);
            const float o2 = __shfl_sync(0xFFFFFFFFu, o_c, 16);
            const float o3 = __shfl_sync(0xFFFFFFFFu, o_c, 24);
            if (lane == 0 && v_live) {
                gdn_dec_store_out4<true>(out_ptr, o_c, o1, o2, o3, j_base, 128);
            }
        } else {
            gdn_dec_store_warp_red<V_TILE>(sh_red_v, warp_id, tx, ty, lane, vp[0], vp[1], vp[2], vp[3]);
            gdn_dec_store_warp_red<V_TILE>(sh_red_o, warp_id, tx, ty, lane, op_base[0], op_base[1], op_base[2], op_base[3]);
            __syncthreads();

            const float4 v_pred4 = gdn_dec_sum_warps4<NUM_WARPS>(sh_red_v, V_TILE, col0);
            const float4 vv4 = *reinterpret_cast<const float4*>(sh_vv_t + col0);
            delta[0] = beta * (vv4.x - v_pred4.x);
            delta[1] = beta * (vv4.y - v_pred4.y);
            delta[2] = beta * (vv4.z - v_pred4.z);
            delta[3] = beta * (vv4.w - v_pred4.w);

            if (v_live) {
                #pragma unroll
                for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                    int i = k_lane + m * GDN_DEC_K_THREADS;
                    if (full_k || i < eff_k_dim) {
                        const float ki = k_reg[m];
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            s_reg[m][c] = fmaf(ki, delta[c], s_reg[m][c]);
                        }
                    }
                }
            }

            if (ty == 0 && v_live) {
                const float kq_dot = sh_scalar_t[2];
                const float4 ob4 = gdn_dec_sum_warps4<NUM_WARPS>(sh_red_o, V_TILE, col0);
                float o0 = fmaf(delta[0], kq_dot, ob4.x);
                float o1 = fmaf(delta[1], kq_dot, ob4.y);
                float o2 = fmaf(delta[2], kq_dot, ob4.z);
                float o3 = fmaf(delta[3], kq_dot, ob4.w);
                if constexpr (FUSED_NORM_HAD) {
                    if (out_ptr) {
                        gdn_dec_store_out4<FIXED_D128>(out_ptr, o0, o1, o2, o3, j_base, eff_v_dim);
                    } else if (out_had && seqlen == 1 && eff_v_dim == 128) {
                        gdn_dec_store_out4<true>(g_gdn_y_scratch + (int64_t)(b * v_heads + h) * 128 + j_base, o0, o1, o2, o3, j_base, 128);
                    }
                } else {
                    gdn_dec_store_out4<FIXED_D128>(out_ptr, o0, o1, o2, o3, j_base, eff_v_dim);
                }
            }
        }

        if constexpr (CHECKPOINT) {
            if (step_conv_stride_elems > 0 && wdst_ckpt) {
                if (v_conv_live) {
                    store_conv4_h2<FIXED_D128>(wdst_ckpt + (int64_t)cvc * GDN_K, cv0, cv1);
                }
                if constexpr (WRITE_QK_CONV == 1) {
                    if (qk_writer) {
                        store_conv4_h2<FIXED_D128>(wdst_ckpt + (int64_t)qci * GDN_K, cq0, cq1);
                        store_conv4_h2<FIXED_D128>(wdst_ckpt + (int64_t)kci * GDN_K, ck0, ck1);
                    }
                }
                wdst_ckpt += step_conv_stride_elems;
            }
            if (step_ssm_stride_elems > 0 && ds_head_ckpt && v_live) {
                const bool vec4_ok = FIXED_D128 || (v_full4 && ((eff_v_dim & 3) == 0) && (((uintptr_t)ds_head_ckpt & SSM_ALIGN_MASK) == 0u));
                if (vec4_ok) {
                    const int s_stride = GDN_DEC_K_THREADS * eff_v_dim;
                    SsmT* d_ptr = ds_head_ckpt + k_lane * eff_v_dim + j_base;
                    #pragma unroll
                    for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                        int i = k_lane + m * GDN_DEC_K_THREADS;
                        if (FIXED_D128 || i < eff_k_dim) {
                            gdn_dec_store_ssm4<SsmT>(d_ptr, s_reg[m]);
                        }
                        d_ptr += s_stride;
                    }
                } else {
                    #pragma unroll
                    for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                        int i = k_lane + m * GDN_DEC_K_THREADS;
                        if (FIXED_D128 || i < eff_k_dim) {
                            SsmT* row_d = ds_head_ckpt + i * eff_v_dim;
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                if (j_base + c < eff_v_dim) gdn_dec_store_ssm1<SsmT>(row_d + j_base + c, s_reg[m][c]);
                            }
                        }
                    }
                }
                ds_head_ckpt += step_ssm_stride_elems;
            }
        }
        if constexpr (!FUSED_NORM_HAD) {
            row += width;
            a_ptr += v_heads;
            b_ptr += v_heads;
            if (out_ptr) out_ptr += out_row_dim;
            if constexpr (CAPTURE_KEEP) {
                keep_qkv_row += width;
                keep_a_ptr += v_heads;
                keep_b_ptr += v_heads;
            }
        }
    }

    if ((!CHECKPOINT || step_conv_stride_elems == 0) && dst_conv) {
        half* wdst = dst_conv + ls * conv_per_ls;
        if (v_conv_live) {
            store_conv4_h2<FIXED_D128>(wdst + (int64_t)cvc * GDN_K, cv0, cv1);
        }
        if constexpr (WRITE_QK_CONV == 1) {
            if (qk_writer) {
                store_conv4_h2<FIXED_D128>(wdst + (int64_t)qci * GDN_K, cq0, cq1);
                store_conv4_h2<FIXED_D128>(wdst + (int64_t)kci * GDN_K, ck0, ck1);
            }
        } else if constexpr (WRITE_QK_CONV == 2) {
            if (sh_is_last && qk_live) {
                store_conv4_h2<FIXED_D128>(wdst + (int64_t)qci * GDN_K, cq0, cq1);
                store_conv4_h2<FIXED_D128>(wdst + (int64_t)kci * GDN_K, ck0, ck1);
            }
        }
    }
    if ((!CHECKPOINT || step_ssm_stride_elems == 0) && dst_ssm && v_live) {
        SsmT* ds_head = dst_ssm + ssm_head_off;
        const bool vec4_ok = FIXED_D128 || (v_full4 && ((eff_v_dim & 3) == 0) && (((uintptr_t)ds_head & SSM_ALIGN_MASK) == 0u));
        if (vec4_ok) {
            const int s_stride = GDN_DEC_K_THREADS * eff_v_dim;
            SsmT* d_ptr = ds_head + k_lane * eff_v_dim + j_base;
            #pragma unroll
            for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                int i = k_lane + m * GDN_DEC_K_THREADS;
                if (FIXED_D128 || i < eff_k_dim) {
                    gdn_dec_store_ssm4<SsmT>(d_ptr, s_reg[m]);
                }
                d_ptr += s_stride;
            }
        } else {
            #pragma unroll
            for (int m = 0; m < GDN_DEC_K_PER_THREAD; ++m) {
                int i = k_lane + m * GDN_DEC_K_THREADS;
                if (FIXED_D128 || i < eff_k_dim) {
                    SsmT* row_d = ds_head + i * eff_v_dim;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (j_base + c < eff_v_dim) gdn_dec_store_ssm1<SsmT>(row_d + j_base + c, s_reg[m][c]);
                    }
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
                        atomicExch(&g_gdn_vhead_done[vh_idx], 0);
                    }
                    __threadfence();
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

template <typename SsmT, int V_TILE, bool FUSED_NORM_HAD = false>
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
    constexpr int V_VEC4 = V_TILE / 4;
    constexpr int NUM_WARPS = (V_VEC4 * GDN_DEC_K_THREADS) / 32;
    const int v_tiles = (head_v_dim + V_TILE - 1) / V_TILE;
    const int k_dim_pad = (head_k_dim + 3) & ~3;
    dim3 grid((unsigned)bsz, (unsigned)num_v_heads, (unsigned)v_tiles);
    dim3 block((unsigned)V_VEC4, (unsigned)GDN_DEC_K_THREADS, 1);
    const size_t smem_bytes = ((size_t)(2 * k_dim_pad)
                             + (size_t)(2 * V_TILE)
                             + (size_t)(2 * NUM_WARPS * V_TILE)
                             + 6 + 12) * sizeof(float);
    const size_t smem_bytes_warp_k128 = ((size_t)(2 * k_dim_pad)
                                       + (size_t)(2 * V_TILE)
                                       + 6 + 12) * sizeof(float);
    auto run = [&](auto kernel, int64_t sc_str, int64_t ss_str, size_t smem_sz = 0) {
        return gdn_launch_kernel_pdl(
            kernel, grid, block, smem_sz ? smem_sz : smem_bytes, cu_stream,
            (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
            src_conv, src_ssm, dst_conv, dst_ssm,
            (const half*)a_proj, (const half*)b_proj,
            (const float*)A_log, (const float*)dt_bias,
            d_slots, (half*)out, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
            conv_per_ls, ssm_per_ls, slots, layer_idx, sc_str, ss_str,
            z_f16, norm_w_f16, suh_f16, out_had, norm_eps, is_sigmoid,
            (half*)nullptr, (half*)nullptr, (half*)nullptr, (half*)nullptr);
    };
    if constexpr (FUSED_NORM_HAD) {
        if (qk_mode == 2) return run(gdn_v2_step_impl_kernel<SsmT, false, 2, V_TILE, true, false, true>, int64_t(0), int64_t(0));
        return (qk_mode == 1)
            ? run(gdn_v2_step_impl_kernel<SsmT, false, 1, V_TILE, true, false, true>, int64_t(0), int64_t(0))
            : run(gdn_v2_step_impl_kernel<SsmT, false, 0, V_TILE, true, false, true>, int64_t(0), int64_t(0));
    } else {
        constexpr uintptr_t SSM_ALIGN_MASK = (sizeof(SsmT) == 4) ? 15u : 7u;
        const bool fixed_d128 = (head_k_dim == 128 && head_v_dim == 128)
            && (((uintptr_t)src_ssm & SSM_ALIGN_MASK) == 0u)
            && (!dst_ssm || (((uintptr_t)dst_ssm & SSM_ALIGN_MASK) == 0u))
            && (!out || (((uintptr_t)out & 7u) == 0u))
            && (((uintptr_t)conv_w & 7u) == 0u)
            && (((uintptr_t)src_conv & 7u) == 0u)
            && (!dst_conv || (((uintptr_t)dst_conv & 7u) == 0u))
            && ((step_conv_stride_elems & 3) == 0)
            && ((step_ssm_stride_elems & 3) == 0);
        if (fixed_d128) {
            if (do_ckpt) {
                return (qk_mode == 1)
                    ? run(gdn_v2_step_impl_kernel<SsmT, true, 1, V_TILE, false, false, true>, step_conv_stride_elems, step_ssm_stride_elems, smem_bytes_warp_k128)
                    : run(gdn_v2_step_impl_kernel<SsmT, true, 0, V_TILE, false, false, true>, step_conv_stride_elems, step_ssm_stride_elems, smem_bytes_warp_k128);
            }
            if (qk_mode == 2) return run(gdn_v2_step_impl_kernel<SsmT, false, 2, V_TILE, false, false, true>, int64_t(0), int64_t(0), smem_bytes_warp_k128);
            return (qk_mode == 1)
                ? run(gdn_v2_step_impl_kernel<SsmT, false, 1, V_TILE, false, false, true>, int64_t(0), int64_t(0), smem_bytes_warp_k128)
                : run(gdn_v2_step_impl_kernel<SsmT, false, 0, V_TILE, false, false, true>, int64_t(0), int64_t(0), smem_bytes_warp_k128);
        }
        if (do_ckpt) {
            return (qk_mode == 1)
                ? run(gdn_v2_step_impl_kernel<SsmT, true, 1, V_TILE, false, false, false>, step_conv_stride_elems, step_ssm_stride_elems)
                : run(gdn_v2_step_impl_kernel<SsmT, true, 0, V_TILE, false, false, false>, step_conv_stride_elems, step_ssm_stride_elems);
        }
        if (qk_mode == 2) return run(gdn_v2_step_impl_kernel<SsmT, false, 2, V_TILE, false, false, false>, int64_t(0), int64_t(0));
        return (qk_mode == 1)
            ? run(gdn_v2_step_impl_kernel<SsmT, false, 1, V_TILE, false, false, false>, int64_t(0), int64_t(0))
            : run(gdn_v2_step_impl_kernel<SsmT, false, 0, V_TILE, false, false, false>, int64_t(0), int64_t(0));
    }
}

template <typename SsmT, int V_TILE>
static cudaError_t gdn_launch_step_proj_keep_vt(
    const void* qkv, const void* conv_w, const void* conv_b,
    const half* src_conv, const SsmT* src_ssm,
    half* dst_conv, SsmT* dst_ssm,
    half* keep_qkv, half* keep_a, half* keep_b, half* conv_hist_init,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t gf,
    int64_t conv_per_ls, int64_t ssm_per_ls, int32_t slots, int32_t layer_idx,
    cudaStream_t cu_stream)
{
    constexpr int V_VEC4 = V_TILE / 4;
    constexpr int NUM_WARPS = (V_VEC4 * GDN_DEC_K_THREADS) / 32;
    const int v_tiles = (head_v_dim + V_TILE - 1) / V_TILE;
    const int k_dim_pad = (head_k_dim + 3) & ~3;
    dim3 grid(1u, (unsigned)num_v_heads, (unsigned)v_tiles);
    dim3 block((unsigned)V_VEC4, (unsigned)GDN_DEC_K_THREADS, 1);
    const size_t smem_bytes = ((size_t)(2 * k_dim_pad)
                             + (size_t)(2 * V_TILE)
                             + (size_t)(2 * NUM_WARPS * V_TILE)
                             + 6 + 12) * sizeof(float);
    return gdn_launch_kernel_pdl(
        gdn_v2_step_impl_kernel<SsmT, false, 1, V_TILE, false, true>,
        grid, block, smem_bytes, cu_stream,
        (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
        src_conv, src_ssm, dst_conv, dst_ssm,
        (const half*)a_proj, (const half*)b_proj,
        (const float*)A_log, (const float*)dt_bias,
        d_slots, (half*)out, seqlen,
        num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
        conv_per_ls, ssm_per_ls, slots, layer_idx, int64_t(0), int64_t(0),
        (const half*)nullptr, (const half*)nullptr, (const half*)nullptr, (half*)nullptr,
        1e-6f, int32_t(0),
        keep_qkv, keep_a, keep_b, conv_hist_init);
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
    const bool use_v16 = (int64_t)bsz * num_v_heads * ((head_v_dim + 31) / 32) < (int64_t)gdn_dec_num_sms();
    cudaError_t err_s = use_v16
        ? gdn_launch_step_vt<float, 16, false>(
            do_ckpt, qk_mode, qkv, conv_w, conv_b, src_conv, src_ssm, dst_conv, dst_ssm,
            a_proj, b_proj, A_log, dt_bias, d_slots, out, bsz, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
            conv_per_ls, ssm_per_ls, slots, layer_idx,
            step_conv_stride_elems, step_ssm_stride_elems,
            nullptr, nullptr, nullptr, nullptr, 1e-6f, 0, cu_stream)
        : gdn_launch_step_vt<float, 32, false>(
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
    const bool use_v16 = (int64_t)bsz * num_v_heads * ((head_v_dim + 31) / 32) < (int64_t)gdn_dec_num_sms();
    cudaError_t err_s = use_v16
        ? gdn_launch_step_vt<half, 16, false>(
            do_ckpt, qk_mode, qkv, conv_w, conv_b, src_conv, src_ssm, dst_conv, dst_ssm,
            a_proj, b_proj, A_log, dt_bias, d_slots, out, bsz, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
            conv_per_ls, ssm_per_ls, slots, layer_idx,
            step_conv_stride_elems, step_ssm_stride_elems,
            nullptr, nullptr, nullptr, nullptr, 1e-6f, 0, cu_stream)
        : gdn_launch_step_vt<half, 32, false>(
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
    int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t gf,
    int64_t conv_per_ls, int64_t ssm_per_ls, int32_t slots, int32_t layer_idx,
    int32_t state_is_f16, cudaStream_t cu_stream)
{
    const bool use_v16 = (int64_t)num_v_heads * ((head_v_dim + 31) / 32) < (int64_t)gdn_dec_num_sms();
    cudaError_t err;
    if (state_is_f16) {
        err = use_v16
            ? gdn_launch_step_proj_keep_vt<half, 16>(
                qkv, conv_w, conv_b, src_conv, (const half*)src_ssm, dst_conv, (half*)dst_ssm,
                keep_qkv, keep_a, keep_b, conv_hist_init,
                a_proj, b_proj, A_log, dt_bias, d_slots, out, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
                conv_per_ls, ssm_per_ls, slots, layer_idx, cu_stream)
            : gdn_launch_step_proj_keep_vt<half, 32>(
                qkv, conv_w, conv_b, src_conv, (const half*)src_ssm, dst_conv, (half*)dst_ssm,
                keep_qkv, keep_a, keep_b, conv_hist_init,
                a_proj, b_proj, A_log, dt_bias, d_slots, out, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
                conv_per_ls, ssm_per_ls, slots, layer_idx, cu_stream);
    } else {
        err = use_v16
            ? gdn_launch_step_proj_keep_vt<float, 16>(
                qkv, conv_w, conv_b, src_conv, (const float*)src_ssm, dst_conv, (float*)dst_ssm,
                keep_qkv, keep_a, keep_b, conv_hist_init,
                a_proj, b_proj, A_log, dt_bias, d_slots, out, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
                conv_per_ls, ssm_per_ls, slots, layer_idx, cu_stream)
            : gdn_launch_step_proj_keep_vt<float, 32>(
                qkv, conv_w, conv_b, src_conv, (const float*)src_ssm, dst_conv, (float*)dst_ssm,
                keep_qkv, keep_a, keep_b, conv_hist_init,
                a_proj, b_proj, A_log, dt_bias, d_slots, out, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
                conv_per_ls, ssm_per_ls, slots, layer_idx, cu_stream);
    }
    if (err != cudaSuccess) {
        fprintf(stderr, "[es_gdn_step_proj_keep_v2:fused] launch failed: %s\n", cudaGetErrorString(err));
        return ES_ERR_CUDA;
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
            ? gdn_launch_step_vt<half, 16, true>(
                false, qk_mode, qkv, conv_w, conv_b, src_conv, src_ssm, dst_conv, dst_ssm,
                a_proj, b_proj, A_log, dt_bias, d_slots, out_y_scratch, bsz, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
                conv_per_ls, ssm_per_ls, slots, layer_idx, int64_t(0), int64_t(0),
                (const half*)z_f16, (const half*)norm_w_f16, (const half*)suh_f16, (half*)out_had,
                norm_eps, is_sigmoid, cu_stream)
            : gdn_launch_step_vt<half, 32, true>(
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
