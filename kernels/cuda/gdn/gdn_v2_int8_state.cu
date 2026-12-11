#include "gdn_common.cuh"

namespace {

constexpr int GDN_I8_GROUP = 64;     // 64 cols per FP32 scale -> 17 KB/head vs 32 KB FP16
constexpr int GDN_I8_V_TILE = 64;    // 1 quantization group per CTA (2 CTAs/head at dv=128)
constexpr int GDN_I8_V_VEC8 = 8;     // 8 threads x 8 int8s = 64 cols (8B uint2 coalesced)
constexpr int GDN_I8_K_THREADS = 32; // 8 x 32 = 256 threads (8 warps)
constexpr int GDN_I8_K_PER_THREAD = GDN_MAX_D / GDN_I8_K_THREADS; // 4 rows x 8 cols = 32 floats
constexpr int GDN_I8_NUM_WARPS = (GDN_I8_V_VEC8 * GDN_I8_K_THREADS) / 32; // 8 warps
constexpr int GDN_I8_QK_DONE_CAP = 1024;

__device__ int g_gdn_i8_qk_done[GDN_I8_QK_DONE_CAP];

// Bit-exact 4-way warp butterfly sum (6 shuffles vs 20: 2 @16, 1 @8, then 4, 2, 1).
[[maybe_unused]] __device__ __forceinline__ float gdn_i8_warp_sum4(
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
__device__ __forceinline__ float gdn_i8_warp_sum4_hi(
    float v0, float v1, float v2, float v3, int lane, unsigned mask = 0xFFFFFFFFu)
{
    const bool upper16 = (lane & 16) != 0;
    const float pair0 = (upper16 ? v2 : v0) + __shfl_xor_sync(mask, upper16 ? v0 : v2, 16);
    const float pair1 = (upper16 ? v3 : v1) + __shfl_xor_sync(mask, upper16 ? v1 : v3, 16);
    const bool upper8 = (lane & 8) != 0;
    return (upper8 ? pair1 : pair0) + __shfl_xor_sync(mask, upper8 ? pair0 : pair1, 8);
}

__device__ __forceinline__ void i8_load_conv4_h2(const half* ptr, half2& h0, half2& h1) {
    if (((uintptr_t)ptr & 7u) == 0u) {
        uint2 raw = *reinterpret_cast<const uint2*>(ptr);
        h0 = *reinterpret_cast<const half2*>(&raw.x);
        h1 = *reinterpret_cast<const half2*>(&raw.y);
    } else {
        h0 = __halves2half2(ptr[0], ptr[1]);
        h1 = __halves2half2(ptr[2], ptr[3]);
    }
}

__device__ __forceinline__ void i8_store_conv4_h2(half* ptr, half2 h0, half2 h1) {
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

__device__ __forceinline__ float i8_conv4_shift_dot_f32(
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

__device__ __forceinline__ uint32_t pack_4xi8_rn(
    float v0, float v1, float v2, float v3, float inv_sc)
{
    int q0 = max(-127, min(127, __float2int_rn(v0 * inv_sc)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv_sc)));
    int q2 = max(-127, min(127, __float2int_rn(v2 * inv_sc)));
    int q3 = max(-127, min(127, __float2int_rn(v3 * inv_sc)));
    return (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))))
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8)
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16)
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
}

// Quantize 8 floats into 8x int8 (uint2) + 8x signed 4-bit residual [-7..+7] (uint32_t).
// Each 4-bit nibble uses two's complement (0 -> 0) scaled by 0.5 * step_i8 / 7.0f = sc / 14.0f.
__device__ __forceinline__ void pack_8xi8_ef4_rn(
    const float v[8], float sc, float inv_sc, float inv_err_sc,
    uint2& out_i8, uint32_t& out_err_i4)
{
    int q8[8];
    uint32_t epkt = 0u;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        int q = max(-127, min(127, __float2int_rn(v[c] * inv_sc)));
        q8[c] = q;
        float r = v[c] - static_cast<float>(q) * sc;
        int e = max(-7, min(7, __float2int_rn(r * inv_err_sc)));
        epkt |= (static_cast<uint32_t>(e) & 0xFu) << (c * 4);
    }
    out_i8.x = (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q8[0]))))
             | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q8[1]))) << 8)
             | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q8[2]))) << 16)
             | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q8[3]))) << 24);
    out_i8.y = (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q8[4]))))
             | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q8[5]))) << 8)
             | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q8[6]))) << 16)
             | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q8[7]))) << 24);
    out_err_i4 = epkt;
}

__device__ __forceinline__ int decode_s4_nibble(uint32_t epkt, int idx) {
    return static_cast<int32_t>(epkt << (28 - idx * 4)) >> 28;
}

__device__ __forceinline__ void unpack_8xi8_ef4(
    uint2 pkt, uint32_t epkt, float sc, float out_v[8])
{
    const float sc_err = sc * (1.0f / 14.0f);
    out_v[0] = fmaf(static_cast<float>(decode_s4_nibble(epkt, 0)), sc_err,
                    static_cast<float>(static_cast<int8_t>(pkt.x & 0xFFu)) * sc);
    out_v[1] = fmaf(static_cast<float>(decode_s4_nibble(epkt, 1)), sc_err,
                    static_cast<float>(static_cast<int8_t>((pkt.x >> 8) & 0xFFu)) * sc);
    out_v[2] = fmaf(static_cast<float>(decode_s4_nibble(epkt, 2)), sc_err,
                    static_cast<float>(static_cast<int8_t>((pkt.x >> 16) & 0xFFu)) * sc);
    out_v[3] = fmaf(static_cast<float>(decode_s4_nibble(epkt, 3)), sc_err,
                    static_cast<float>(static_cast<int8_t>((pkt.x >> 24) & 0xFFu)) * sc);
    out_v[4] = fmaf(static_cast<float>(decode_s4_nibble(epkt, 4)), sc_err,
                    static_cast<float>(static_cast<int8_t>(pkt.y & 0xFFu)) * sc);
    out_v[5] = fmaf(static_cast<float>(decode_s4_nibble(epkt, 5)), sc_err,
                    static_cast<float>(static_cast<int8_t>((pkt.y >> 8) & 0xFFu)) * sc);
    out_v[6] = fmaf(static_cast<float>(decode_s4_nibble(epkt, 6)), sc_err,
                    static_cast<float>(static_cast<int8_t>((pkt.y >> 16) & 0xFFu)) * sc);
    out_v[7] = fmaf(static_cast<float>(decode_s4_nibble(epkt, 7)), sc_err,
                    static_cast<float>(static_cast<int8_t>((pkt.y >> 24) & 0xFFu)) * sc);
}

__global__ void gdn_i8_qk_conv_update_kernel(
    const half* __restrict__ qkv,
    const half* src_conv,
    half* dst_conv,
    const int32_t* __restrict__ d_slots,
    int32_t seqlen,
    int32_t k_heads, int32_t k_dim,
    int32_t v_heads, int32_t v_dim,
    int64_t conv_per_ls,
    int32_t slots, int32_t layer_idx)
{
    gdn_pdl_wait();
    int b = blockIdx.x;
    int kg = blockIdx.y;
    int i = threadIdx.x;
    int slot = d_slots ? d_slots[b] : b;
    if (i < k_dim && dst_conv && slot >= 0 && slot < slots) {
        int width = 2 * k_heads * k_dim + v_heads * v_dim;
        int64_t ls = (int64_t)layer_idx * slots + slot;
        int qci = q_col(kg, i, k_heads, k_dim);
        int kci = k_col(kg, i, k_heads, k_dim);
        const half* cs = src_conv + ls * conv_per_ls;
        half* wdst = dst_conv + ls * conv_per_ls;

        half nq[GDN_K];
        half nk[GDN_K];
        if (seqlen >= GDN_K) {
            int t_base = seqlen - GDN_K;
            #pragma unroll
            for (int p = 0; p < GDN_K; ++p) {
                int64_t tok = (int64_t)b * seqlen + (t_base + p);
                const half* row = qkv + tok * width;
                nq[p] = row[qci];
                nk[p] = row[kci];
            }
        } else {
            half2 cq0, cq1, ck0, ck1;
            i8_load_conv4_h2(cs + (int64_t)qci * GDN_K, cq0, cq1);
            i8_load_conv4_h2(cs + (int64_t)kci * GDN_K, ck0, ck1);
            half cq_arr[GDN_K] = { __low2half(cq0), __high2half(cq0), __low2half(cq1), __high2half(cq1) };
            half ck_arr[GDN_K] = { __low2half(ck0), __high2half(ck0), __low2half(ck1), __high2half(ck1) };
            #pragma unroll
            for (int p = 0; p < GDN_K; ++p) {
                int src_p = p + seqlen;
                if (src_p < GDN_K) {
                    nq[p] = cq_arr[src_p];
                    nk[p] = ck_arr[src_p];
                } else {
                    int t = src_p - GDN_K;
                    int64_t tok = (int64_t)b * seqlen + t;
                    const half* row = qkv + tok * width;
                    nq[p] = row[qci];
                    nk[p] = row[kci];
                }
            }
        }

        i8_store_conv4_h2(wdst + (int64_t)qci * GDN_K, __halves2half2(nq[0], nq[1]), __halves2half2(nq[2], nq[3]));
        i8_store_conv4_h2(wdst + (int64_t)kci * GDN_K, __halves2half2(nk[0], nk[1]), __halves2half2(nk[2], nk[3]));
    }
    gdn_pdl_trigger();
}

__global__ void gdn_i8_commit_kernel(
    half* __restrict__ base_conv,
    int8_t* __restrict__ base_ssm_i8,
    float* __restrict__ base_ssm_scales,
    uint8_t* __restrict__ base_ssm_err_i4,
    const half* __restrict__ stage_conv,
    const int8_t* __restrict__ stage_ssm_i8,
    const float* __restrict__ stage_ssm_scales,
    const uint8_t* __restrict__ stage_ssm_err_i4,
    const int32_t* __restrict__ d_slots,
    int32_t slots,
    int32_t num_gdn_layers,
    int64_t conv_per_ls,
    int64_t ssm_per_ls,
    int64_t scale_per_ls,
    int64_t err_per_ls)
{
    gdn_pdl_wait();
    int b = blockIdx.y;
    int slot = d_slots ? d_slots[b] : b;
    if (slot < 0 || slot >= slots) {
        gdn_pdl_trigger();
        return;
    }

    int64_t tid_global = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t conv_bytes = conv_per_ls * (int64_t)sizeof(half);
    int64_t ssm_bytes = ssm_per_ls * (int64_t)sizeof(int8_t);
    int64_t scale_bytes = scale_per_ls * (int64_t)sizeof(float);

    for (int L = 0; L < num_gdn_layers; ++L) {
        int64_t ls = (int64_t)L * slots + slot;
        copy_bytes_grid_strided(
            base_conv + ls * conv_per_ls,
            stage_conv + ls * conv_per_ls,
            conv_bytes, tid_global, stride);
        copy_bytes_grid_strided(
            base_ssm_i8 + ls * ssm_per_ls,
            stage_ssm_i8 + ls * ssm_per_ls,
            ssm_bytes, tid_global, stride);
        copy_bytes_grid_strided(
            base_ssm_scales + ls * scale_per_ls,
            stage_ssm_scales + ls * scale_per_ls,
            scale_bytes, tid_global, stride);
        if (base_ssm_err_i4 && stage_ssm_err_i4 && err_per_ls > 0) {
            copy_bytes_grid_strided(
                base_ssm_err_i4 + ls * err_per_ls,
                stage_ssm_err_i4 + ls * err_per_ls,
                err_per_ls, tid_global, stride);
        }
    }
    gdn_pdl_trigger();
}

// ---------------------------------------------------------------------------
// INT8-State Step kernel: one CTA per (row b, v-head h, v-group vt of 64 cols).
// blockDim = (8, 32) = 256 threads (8 warps). Each thread holds 4 k-rows x 8 v-cols
// = 32 floats in s_reg[4][8]. 8 tx threads cover one exact 64-col quantization group,
// enabling coalesced 8B uint2 loads/stores and 3-shuffle warp-local absmax quantization.
// When USE_EF4 is true, loads/stores packed 4-bit signed residuals (4B uint32_t/thread).
// ---------------------------------------------------------------------------
template <int WRITE_QK_CONV, bool USE_EF4 = false>
__global__ __launch_bounds__(256, 2) void gdn_v2_step_int8state_kernel(
    const half* __restrict__ qkv,
    const half* __restrict__ conv_w,
    const half* __restrict__ conv_b,
    const half* src_conv,
    const int8_t* src_ssm_i8,
    const float* src_ssm_scales,
    const uint8_t* src_ssm_err_i4,
    half* dst_conv,
    int8_t* dst_ssm_i8,
    float* dst_ssm_scales,
    uint8_t* dst_ssm_err_i4,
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
    int64_t conv_per_ls, int64_t ssm_per_ls, int64_t scale_per_ls, int64_t err_per_ls,
    int32_t slots, int32_t layer_idx)
{
    extern __shared__ float smem[];
    float* sh_q      = smem;                                          // [k_dim]
    float* sh_k      = sh_q + k_dim;                                  // [k_dim]
    float* sh_vv     = sh_k + k_dim;                                  // [64]
    float* sh_red_v  = sh_vv + GDN_I8_V_TILE;                         // [8 * 64]
    float* sh_red_o  = sh_red_v + GDN_I8_NUM_WARPS * GDN_I8_V_TILE;   // [8 * 64]
    float* sh_scalar = sh_red_o + GDN_I8_NUM_WARPS * GDN_I8_V_TILE;   // [2]
    float* sh_warps  = sh_scalar + 2;                                 // [16]
    __shared__ int sh_is_last;

    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int vt = blockIdx.z;
    const int kg = h / group_factor;
    const int tx = threadIdx.x;                                       // 0..7 (uint2 = 8 int8s)
    const int ty = threadIdx.y;                                       // 0..31 (k_dim slice)
    const int tid = ty * GDN_I8_V_VEC8 + tx;                          // 0..255
    const int lane = tid & 31;
    const int warp_id = tid >> 5;                                     // 0..7
    const int j_base = vt * GDN_I8_V_TILE + (tx << 3);                // 8 contiguous v-cols
    const int j_conv = vt * GDN_I8_V_TILE + tid;
    const int num_groups = v_dim / GDN_I8_GROUP;

    const int slot = d_slots ? d_slots[b] : b;
    const bool slot_live = (slot >= 0 && slot < slots);
    const bool v_any_active = (j_base < v_dim);
    const bool v_full8 = (j_base + 7 < v_dim);
    const bool qk_active = (tid < k_dim);
    const bool v_conv_active = (tid < GDN_I8_V_TILE) && (j_conv < v_dim);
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
        i8_load_conv4_h2(conv_w + (int64_t)cvc * GDN_K, wv0, wv1);
        if (conv_b) bv = __half2float(conv_b[cvc]);
    }
    if (qk_live) {
        i8_load_conv4_h2(conv_w + (int64_t)qci * GDN_K, wq0, wq1);
        i8_load_conv4_h2(conv_w + (int64_t)kci * GDN_K, wk0, wk1);
        if (conv_b) {
            bq = __half2float(conv_b[qci]);
            bk = __half2float(conv_b[kci]);
        }
    }

    float s_reg[GDN_I8_K_PER_THREAD][8];
    #pragma unroll
    for (int m = 0; m < GDN_I8_K_PER_THREAD; ++m) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) s_reg[m][c] = 0.0f;
    }

    const int64_t ssm_head_off = ls * ssm_per_ls + (int64_t)h * k_dim * v_dim;
    const int64_t scale_head_off = ls * scale_per_ls + (int64_t)h * k_dim * num_groups;
    const int64_t err_head_off = ls * err_per_ls + (int64_t)h * k_dim * (v_dim >> 1);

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
            const int8_t* ss_head = src_ssm_i8 + ssm_head_off;
            const float* sc_head = src_ssm_scales + scale_head_off;
            const uint8_t* se_head = USE_EF4 ? (src_ssm_err_i4 + err_head_off) : nullptr;
            const bool vec8_ok = v_full8 && (((uintptr_t)ss_head & 7u) == 0u);
            const bool ef_vec_ok = vec8_ok && (!USE_EF4 || (((uintptr_t)se_head & 3u) == 0u));
            #pragma unroll
            for (int m = 0; m < GDN_I8_K_PER_THREAD; ++m) {
                int i = ty + m * GDN_I8_K_THREADS;
                if (i < k_dim) {
                    float sc = sc_head[i * num_groups + vt];
                    const int8_t* row_p = ss_head + (i * v_dim + j_base);
                    if constexpr (USE_EF4) {
                        const uint8_t* row_e = se_head + (i * (v_dim >> 1) + (j_base >> 1));
                        if (ef_vec_ok) {
                            uint2 pkt = *reinterpret_cast<const uint2*>(row_p);
                            uint32_t epkt = *reinterpret_cast<const uint32_t*>(row_e);
                            unpack_8xi8_ef4(pkt, epkt, sc, s_reg[m]);
                        } else {
                            const float sc_err = sc * (1.0f / 14.0f);
                            #pragma unroll
                            for (int c = 0; c < 8; ++c) {
                                if (j_base + c < v_dim) {
                                    uint8_t eb = row_e[c >> 1];
                                    int q4 = (c & 1) ? (static_cast<int8_t>(eb) >> 4)
                                                     : (static_cast<int8_t>(eb << 4) >> 4);
                                    s_reg[m][c] = fmaf(static_cast<float>(q4), sc_err,
                                                       static_cast<float>(row_p[c]) * sc);
                                }
                            }
                        }
                    } else {
                        if (vec8_ok) {
                            uint2 pkt = *reinterpret_cast<const uint2*>(row_p);
                            s_reg[m][0] = static_cast<float>(static_cast<int8_t>(pkt.x & 0xFFu)) * sc;
                            s_reg[m][1] = static_cast<float>(static_cast<int8_t>((pkt.x >> 8) & 0xFFu)) * sc;
                            s_reg[m][2] = static_cast<float>(static_cast<int8_t>((pkt.x >> 16) & 0xFFu)) * sc;
                            s_reg[m][3] = static_cast<float>(static_cast<int8_t>((pkt.x >> 24) & 0xFFu)) * sc;
                            s_reg[m][4] = static_cast<float>(static_cast<int8_t>(pkt.y & 0xFFu)) * sc;
                            s_reg[m][5] = static_cast<float>(static_cast<int8_t>((pkt.y >> 8) & 0xFFu)) * sc;
                            s_reg[m][6] = static_cast<float>(static_cast<int8_t>((pkt.y >> 16) & 0xFFu)) * sc;
                            s_reg[m][7] = static_cast<float>(static_cast<int8_t>((pkt.y >> 24) & 0xFFu)) * sc;
                        } else {
                            #pragma unroll
                            for (int c = 0; c < 8; ++c) {
                                if (j_base + c < v_dim) s_reg[m][c] = static_cast<float>(row_p[c]) * sc;
                            }
                        }
                    }
                }
            }
        }
    }

    const int64_t out_row_dim = (int64_t)v_heads * v_dim;

    gdn_pdl_wait();

    #pragma unroll 1
    for (int t = 0; t < seqlen; ++t) {
        const int64_t tok = (int64_t)b * seqlen + t;
        const half* row = qkv + tok * width;

        if (tid < GDN_I8_V_TILE) {
            half xv = v_conv_live ? row[cvc] : __float2half(0.0f);
            float vv = v_conv_live ? silu_f(i8_conv4_shift_dot_f32(cv0, cv1, wv0, wv1, xv, bv)) : 0.0f;
            sh_vv[tid] = vv;
        }

        float qv = 0.0f, kv = 0.0f;
        if (qk_live) {
            qv = silu_f(i8_conv4_shift_dot_f32(cq0, cq1, wq0, wq1, row[qci], bq));
            kv = silu_f(i8_conv4_shift_dot_f32(ck0, ck1, wk0, wk1, row[kci], bk));
        }

        float q2 = qv * qv;
        float k2 = kv * kv;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            q2 += __shfl_xor_sync(0xFFFFFFFFu, q2, mask);
            k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, mask);
        }
        if (lane == 0) {
            sh_warps[warp_id] = q2;
            sh_warps[GDN_I8_NUM_WARPS + warp_id] = k2;
        }
        if (tid == 0 && slot_live) {
            float a_in = __half2float(a_proj[tok * v_heads + h]);
            float b_in = __half2float(b_proj[tok * v_heads + h]);
            float g    = -expf(A_log[h]) * softplus_f(a_in + dt_bias[h]);
            sh_scalar[0] = expf(g);
            sh_scalar[1] = sigmoid_f(b_in);
        }
        __syncthreads();

        if constexpr (WRITE_QK_CONV == 2) {
            if (t == 0 && tid == 0) {
                int qk_idx = b * k_heads + kg;
                int expected = group_factor * (int)gridDim.z;
                int arrived = atomicAdd(&g_gdn_i8_qk_done[qk_idx], 1) + 1;
                if (arrived == expected) {
                    atomicExch(&g_gdn_i8_qk_done[qk_idx], 0);
                    sh_is_last = 1;
                }
            }
        }

        if (qk_live) {
            float qn = (sh_warps[0] + sh_warps[1]) + (sh_warps[2] + sh_warps[3])
                     + (sh_warps[4] + sh_warps[5]) + (sh_warps[6] + sh_warps[7]);
            float kn = (sh_warps[8] + sh_warps[9]) + (sh_warps[10] + sh_warps[11])
                     + (sh_warps[12] + sh_warps[13]) + (sh_warps[14] + sh_warps[15]);
            sh_q[tid] = (qv * rsqrtf(qn + 1e-6f)) * rsqrtf((float)k_dim);
            sh_k[tid] = kv * rsqrtf(kn + 1e-6f);
        }
        __syncthreads();

        const float decay = sh_scalar[0];
        const float beta  = sh_scalar[1];

        float vp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (v_live) {
            #pragma unroll
            for (int m = 0; m < GDN_I8_K_PER_THREAD; ++m) {
                int i = ty + m * GDN_I8_K_THREADS;
                if (i < k_dim) {
                    float ki = sh_k[i];
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        s_reg[m][c] *= decay;
                        vp[c] = fmaf(s_reg[m][c], ki, vp[c]);
                    }
                }
            }
        }
        const int sub_c = ty & 3;
        sh_red_v[warp_id * GDN_I8_V_TILE + (tx << 3) + sub_c] =
            gdn_i8_warp_sum4_hi(vp[0], vp[1], vp[2], vp[3], lane);
        sh_red_v[warp_id * GDN_I8_V_TILE + (tx << 3) + 4 + sub_c] =
            gdn_i8_warp_sum4_hi(vp[4], vp[5], vp[6], vp[7], lane);
        __syncthreads();

        float delta[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            int col_in_tile = (tx << 3) + c;
            float v_pred = ((sh_red_v[0 * GDN_I8_V_TILE + col_in_tile] + sh_red_v[1 * GDN_I8_V_TILE + col_in_tile])
                          + (sh_red_v[2 * GDN_I8_V_TILE + col_in_tile] + sh_red_v[3 * GDN_I8_V_TILE + col_in_tile]))
                         + ((sh_red_v[4 * GDN_I8_V_TILE + col_in_tile] + sh_red_v[5 * GDN_I8_V_TILE + col_in_tile])
                          + (sh_red_v[6 * GDN_I8_V_TILE + col_in_tile] + sh_red_v[7 * GDN_I8_V_TILE + col_in_tile]));
            delta[c] = beta * (sh_vv[col_in_tile] - v_pred);
        }

        float op[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (v_live) {
            #pragma unroll
            for (int m = 0; m < GDN_I8_K_PER_THREAD; ++m) {
                int i = ty + m * GDN_I8_K_THREADS;
                if (i < k_dim) {
                    float ki = sh_k[i];
                    float qi = sh_q[i];
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        float sv = fmaf(ki, delta[c], s_reg[m][c]);
                        s_reg[m][c] = sv;
                        op[c] = fmaf(sv, qi, op[c]);
                    }
                }
            }
        }
        sh_red_o[warp_id * GDN_I8_V_TILE + (tx << 3) + sub_c] =
            gdn_i8_warp_sum4_hi(op[0], op[1], op[2], op[3], lane);
        sh_red_o[warp_id * GDN_I8_V_TILE + (tx << 3) + 4 + sub_c] =
            gdn_i8_warp_sum4_hi(op[4], op[5], op[6], op[7], lane);
        __syncthreads();

        if (v_conv_live) {
            float o_val = ((sh_red_o[0 * GDN_I8_V_TILE + tid] + sh_red_o[1 * GDN_I8_V_TILE + tid])
                         + (sh_red_o[2 * GDN_I8_V_TILE + tid] + sh_red_o[3 * GDN_I8_V_TILE + tid]))
                        + ((sh_red_o[4 * GDN_I8_V_TILE + tid] + sh_red_o[5 * GDN_I8_V_TILE + tid])
                         + (sh_red_o[6 * GDN_I8_V_TILE + tid] + sh_red_o[7 * GDN_I8_V_TILE + tid]));
            out[tok * out_row_dim + (int64_t)h * v_dim + j_conv] = __float2half(o_val);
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

    // Requantize updated state per-(row, 64 cols) into int8_t + FP32 scale (+ optional 4-bit EF).
    if (dst_ssm_i8 && dst_ssm_scales && slot_live) {
        int8_t* ds_head = dst_ssm_i8 + ssm_head_off;
        float* dsc_head = dst_ssm_scales + scale_head_off;
        uint8_t* de_head = USE_EF4 ? (dst_ssm_err_i4 + err_head_off) : nullptr;
        const bool vec8_ok = v_full8 && (((uintptr_t)ds_head & 7u) == 0u);
        const bool ef_vec_ok = vec8_ok && (!USE_EF4 || (((uintptr_t)de_head & 3u) == 0u));
        #pragma unroll
        for (int m = 0; m < GDN_I8_K_PER_THREAD; ++m) {
            int i = ty + m * GDN_I8_K_THREADS;
            bool row_active = (i < k_dim) && v_any_active;
            float amax = 0.0f;
            if (row_active) {
                amax = fmaxf(
                    fmaxf(fmaxf(fabsf(s_reg[m][0]), fabsf(s_reg[m][1])),
                          fmaxf(fabsf(s_reg[m][2]), fabsf(s_reg[m][3]))),
                    fmaxf(fmaxf(fabsf(s_reg[m][4]), fabsf(s_reg[m][5])),
                          fmaxf(fabsf(s_reg[m][6]), fabsf(s_reg[m][7]))));
            }
            // Reduce absmax across the 8 tx threads covering the 64-col group (bits 0..2).
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            if (row_active) {
                float sc = amax * (1.0f / 127.0f);
                float inv_sc = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
                if constexpr (USE_EF4) {
                    float inv_err_sc = (amax > 1e-30f) ? ((14.0f * 127.0f) / amax) : 0.0f;
                    if (ef_vec_ok) {
                        uint2 pkt;
                        uint32_t epkt;
                        pack_8xi8_ef4_rn(s_reg[m], sc, inv_sc, inv_err_sc, pkt, epkt);
                        *reinterpret_cast<uint2*>(ds_head + (i * v_dim + j_base)) = pkt;
                        *reinterpret_cast<uint32_t*>(de_head + (i * (v_dim >> 1) + (j_base >> 1))) = epkt;
                    } else {
                        int8_t* row_d = ds_head + (i * v_dim + j_base);
                        uint8_t* row_e = de_head + (i * (v_dim >> 1) + (j_base >> 1));
                        #pragma unroll
                        for (int c = 0; c < 8; c += 2) {
                            int e0 = 0, e1 = 0;
                            if (j_base + c < v_dim) {
                                int q0 = max(-127, min(127, __float2int_rn(s_reg[m][c] * inv_sc)));
                                row_d[c] = static_cast<int8_t>(q0);
                                e0 = max(-7, min(7, __float2int_rn((s_reg[m][c] - q0 * sc) * inv_err_sc)));
                            }
                            if (j_base + c + 1 < v_dim) {
                                int q1 = max(-127, min(127, __float2int_rn(s_reg[m][c + 1] * inv_sc)));
                                row_d[c + 1] = static_cast<int8_t>(q1);
                                e1 = max(-7, min(7, __float2int_rn((s_reg[m][c + 1] - q1 * sc) * inv_err_sc)));
                            }
                            if (j_base + c < v_dim) {
                                row_e[c >> 1] = static_cast<uint8_t>((e0 & 0xFu) | ((e1 & 0xFu) << 4));
                            }
                        }
                    }
                } else {
                    if (vec8_ok) {
                        uint2 pkt;
                        pkt.x = pack_4xi8_rn(s_reg[m][0], s_reg[m][1], s_reg[m][2], s_reg[m][3], inv_sc);
                        pkt.y = pack_4xi8_rn(s_reg[m][4], s_reg[m][5], s_reg[m][6], s_reg[m][7], inv_sc);
                        *reinterpret_cast<uint2*>(ds_head + (i * v_dim + j_base)) = pkt;
                    } else {
                        int8_t* row_d = ds_head + (i * v_dim + j_base);
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            if (j_base + c < v_dim) {
                                int q = max(-127, min(127, __float2int_rn(s_reg[m][c] * inv_sc)));
                                row_d[c] = static_cast<int8_t>(q);
                            }
                        }
                    }
                }
                if (tx == 0) {
                    dsc_head[i * num_groups + vt] = sc;
                }
            }
        }
    }
    gdn_pdl_trigger();
}

__global__ void gdn_state_quant_i8_kernel(
    const float* __restrict__ ssm_f32,
    int8_t* __restrict__ ssm_i8,
    float* __restrict__ ssm_scales,
    int64_t total_groups)
{
    // 1 warp (32 lanes) handles 4 groups of 64 elements (8 lanes x 8 elems per group).
    const int64_t warp_idx = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_g = lane >> 3;   // 0..3
    const int sub_t = lane & 7;    // 0..7
    const int64_t g = warp_idx * 4 + sub_g;
    if (g >= total_groups) return;

    const float* src = ssm_f32 + g * GDN_I8_GROUP + sub_t * 8;
    float v[8];
    float4 a = *reinterpret_cast<const float4*>(src);
    float4 b = *reinterpret_cast<const float4*>(src + 4);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
        fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    const unsigned sub_mask = 0xFFu << (sub_g * 8);
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 1));

    float sc = amax * (1.0f / 127.0f);
    float inv_sc = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    uint2 pkt;
    pkt.x = pack_4xi8_rn(v[0], v[1], v[2], v[3], inv_sc);
    pkt.y = pack_4xi8_rn(v[4], v[5], v[6], v[7], inv_sc);
    *reinterpret_cast<uint2*>(ssm_i8 + g * GDN_I8_GROUP + sub_t * 8) = pkt;
    if (sub_t == 0) {
        ssm_scales[g] = sc;
    }
}

__global__ void gdn_state_dequant_i8_kernel(
    const int8_t* __restrict__ ssm_i8,
    const float* __restrict__ ssm_scales,
    float* __restrict__ ssm_f32,
    int64_t total_groups)
{
    const int64_t warp_idx = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_g = lane >> 3;
    const int sub_t = lane & 7;
    const int64_t g = warp_idx * 4 + sub_g;
    if (g >= total_groups) return;

    const float sc = ssm_scales[g];
    const uint2 pkt = *reinterpret_cast<const uint2*>(ssm_i8 + g * GDN_I8_GROUP + sub_t * 8);
    float* dst = ssm_f32 + g * GDN_I8_GROUP + sub_t * 8;
    *reinterpret_cast<float4*>(dst) = make_float4(
        static_cast<float>(static_cast<int8_t>(pkt.x & 0xFFu)) * sc,
        static_cast<float>(static_cast<int8_t>((pkt.x >> 8) & 0xFFu)) * sc,
        static_cast<float>(static_cast<int8_t>((pkt.x >> 16) & 0xFFu)) * sc,
        static_cast<float>(static_cast<int8_t>((pkt.x >> 24) & 0xFFu)) * sc);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(
        static_cast<float>(static_cast<int8_t>(pkt.y & 0xFFu)) * sc,
        static_cast<float>(static_cast<int8_t>((pkt.y >> 8) & 0xFFu)) * sc,
        static_cast<float>(static_cast<int8_t>((pkt.y >> 16) & 0xFFu)) * sc,
        static_cast<float>(static_cast<int8_t>((pkt.y >> 24) & 0xFFu)) * sc);
}

__global__ void gdn_v2_pack_int8_ef_from_f16_kernel(
    const half* __restrict__ ssm_f16,
    int8_t* __restrict__ ssm_i8,
    float* __restrict__ ssm_scales,
    uint8_t* __restrict__ ssm_err_i4,
    int64_t total_groups)
{
    const int64_t warp_idx = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_g = lane >> 3;
    const int sub_t = lane & 7;
    const int64_t g = warp_idx * 4 + sub_g;
    if (g >= total_groups) return;

    const half* src = ssm_f16 + g * GDN_I8_GROUP + sub_t * 8;
    uint4 raw = *reinterpret_cast<const uint4*>(src);
    const half2* h2 = reinterpret_cast<const half2*>(&raw);
    float2 f0 = __half22float2(h2[0]);
    float2 f1 = __half22float2(h2[1]);
    float2 f2 = __half22float2(h2[2]);
    float2 f3 = __half22float2(h2[3]);
    float v[8] = { f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y };

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
        fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    const unsigned sub_mask = 0xFFu << (sub_g * 8);
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 1));

    float sc = amax * (1.0f / 127.0f);
    float inv_sc = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    float inv_err_sc = (amax > 1e-30f) ? ((14.0f * 127.0f) / amax) : 0.0f;
    uint2 pkt;
    uint32_t epkt;
    pack_8xi8_ef4_rn(v, sc, inv_sc, inv_err_sc, pkt, epkt);
    *reinterpret_cast<uint2*>(ssm_i8 + g * GDN_I8_GROUP + sub_t * 8) = pkt;
    *reinterpret_cast<uint32_t*>(ssm_err_i4 + g * (GDN_I8_GROUP >> 1) + sub_t * 4) = epkt;
    if (sub_t == 0) {
        ssm_scales[g] = sc;
    }
}

__global__ void gdn_v2_unpack_int8_ef_to_f16_kernel(
    const int8_t* __restrict__ ssm_i8,
    const float* __restrict__ ssm_scales,
    const uint8_t* __restrict__ ssm_err_i4,
    half* __restrict__ ssm_f16,
    int64_t total_groups)
{
    const int64_t warp_idx = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_g = lane >> 3;
    const int sub_t = lane & 7;
    const int64_t g = warp_idx * 4 + sub_g;
    if (g >= total_groups) return;

    const float sc = ssm_scales[g];
    const uint2 pkt = *reinterpret_cast<const uint2*>(ssm_i8 + g * GDN_I8_GROUP + sub_t * 8);
    const uint32_t epkt = *reinterpret_cast<const uint32_t*>(ssm_err_i4 + g * (GDN_I8_GROUP >> 1) + sub_t * 4);
    float v[8];
    unpack_8xi8_ef4(pkt, epkt, sc, v);

    uint4 out_raw;
    half2* h2 = reinterpret_cast<half2*>(&out_raw);
    h2[0] = __floats2half2_rn(v[0], v[1]);
    h2[1] = __floats2half2_rn(v[2], v[3]);
    h2[2] = __floats2half2_rn(v[4], v[5]);
    h2[3] = __floats2half2_rn(v[6], v[7]);
    *reinterpret_cast<uint4*>(ssm_f16 + g * GDN_I8_GROUP + sub_t * 8) = out_raw;
}

__global__ void gdn_state_i8_dequant_f16_kernel(
    const int8_t* __restrict__ ssm_i8,
    const half* __restrict__ ssm_scales,
    half* __restrict__ ssm_f16_out,
    int64_t total_groups)
{
    const int64_t warp_idx = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_g = lane >> 3;
    const int sub_t = lane & 7;
    const int64_t g = warp_idx * 4 + sub_g;
    if (g >= total_groups) return;

    const float sc = __half2float(ssm_scales[g]);
    const uint2 pkt = *reinterpret_cast<const uint2*>(ssm_i8 + g * GDN_I8_GROUP + sub_t * 8);
    uint4 out_raw;
    half2* h2 = reinterpret_cast<half2*>(&out_raw);
    h2[0] = __floats2half2_rn(
        static_cast<float>(static_cast<int8_t>(pkt.x & 0xFFu)) * sc,
        static_cast<float>(static_cast<int8_t>((pkt.x >> 8) & 0xFFu)) * sc);
    h2[1] = __floats2half2_rn(
        static_cast<float>(static_cast<int8_t>((pkt.x >> 16) & 0xFFu)) * sc,
        static_cast<float>(static_cast<int8_t>((pkt.x >> 24) & 0xFFu)) * sc);
    h2[2] = __floats2half2_rn(
        static_cast<float>(static_cast<int8_t>(pkt.y & 0xFFu)) * sc,
        static_cast<float>(static_cast<int8_t>((pkt.y >> 8) & 0xFFu)) * sc);
    h2[3] = __floats2half2_rn(
        static_cast<float>(static_cast<int8_t>((pkt.y >> 16) & 0xFFu)) * sc,
        static_cast<float>(static_cast<int8_t>((pkt.y >> 24) & 0xFFu)) * sc);
    *reinterpret_cast<uint4*>(ssm_f16_out + g * GDN_I8_GROUP + sub_t * 8) = out_raw;
}

}  // namespace

extern "C" es_status_t es_gdn_state_quant_i8(
    const float* ssm_f32,
    int8_t* ssm_i8,
    float* ssm_scales,
    int64_t num_rows,
    int32_t dv,
    es_stream_t stream)
{
    if (!ssm_f32 || !ssm_i8 || !ssm_scales || num_rows < 0 || dv <= 0 || (dv & (GDN_I8_GROUP - 1)) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_rows == 0) return ES_OK;
    const int64_t total_groups = num_rows * (int64_t)(dv / GDN_I8_GROUP);
    const int64_t num_warps = (total_groups + 3) / 4;
    const int64_t threads = 256;
    const int64_t blocks = (num_warps * 32 + threads - 1) / threads;
    gdn_state_quant_i8_kernel<<<(unsigned)blocks, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        ssm_f32, ssm_i8, ssm_scales, total_groups);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_gdn_state_dequant_i8(
    const int8_t* ssm_i8,
    const float* ssm_scales,
    float* ssm_f32,
    int64_t num_rows,
    int32_t dv,
    es_stream_t stream)
{
    if (!ssm_i8 || !ssm_scales || !ssm_f32 || num_rows < 0 || dv <= 0 || (dv & (GDN_I8_GROUP - 1)) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_rows == 0) return ES_OK;
    const int64_t total_groups = num_rows * (int64_t)(dv / GDN_I8_GROUP);
    const int64_t num_warps = (total_groups + 3) / 4;
    const int64_t threads = 256;
    const int64_t blocks = (num_warps * 32 + threads - 1) / threads;
    gdn_state_dequant_i8_kernel<<<(unsigned)blocks, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        ssm_i8, ssm_scales, ssm_f32, total_groups);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_gdn_state_i8_dequant_f16(
    const int8_t* ssm_i8,
    const void* ssm_scales,
    void* ssm_f16_out,
    int32_t num_rows,
    int32_t dv,
    es_stream_t stream)
{
    if (!ssm_i8 || !ssm_scales || !ssm_f16_out || num_rows < 0 || dv <= 0 || (dv & (GDN_I8_GROUP - 1)) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_rows == 0) return ES_OK;
    const int64_t total_groups = (int64_t)num_rows * (int64_t)(dv / GDN_I8_GROUP);
    const int64_t num_warps = (total_groups + 3) / 4;
    const int64_t threads = 256;
    const int64_t blocks = (num_warps * 32 + threads - 1) / threads;
    gdn_state_i8_dequant_f16_kernel<<<(unsigned)blocks, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        ssm_i8, (const half*)ssm_scales, (half*)ssm_f16_out, total_groups);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_gdn_step_v2_int8state(
    const void* qkv,
    const void* conv_w,
    const void* conv_b,
    void* base_conv_state,
    int8_t* base_ssm_i8,
    float* base_ssm_scales,
    void* stage_conv_state,
    int8_t* stage_ssm_i8,
    float* stage_ssm_scales,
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
    es_stream_t stream)
{
    if (num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads > GDN_MAX_V_HEADS ||
        head_k_dim <= 0 || head_k_dim > GDN_MAX_D ||
        head_v_dim <= 0 || head_v_dim > GDN_MAX_D ||
        (head_v_dim & (GDN_I8_GROUP - 1)) != 0 ||
        head_k_dim != head_v_dim ||
        slots <= 0 || num_gdn_layers <= 0 ||
        (group_factor <= 0 && group_factor != -1) ||
        (group_factor > 0 && num_k_heads * group_factor != num_v_heads) ||
        (group_factor == -1 && (num_v_heads % num_k_heads) != 0)) {
        return ES_ERR_INVALID_ARG;
    }
    const int gf = group_factor > 0 ? group_factor : (num_v_heads / num_k_heads);
    if (layer_idx < 0 || layer_idx >= num_gdn_layers) return ES_ERR_INVALID_ARG;
    if (bsz <= 0) return ES_OK;

    const int width = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
    const int64_t conv_per_ls = (int64_t)width * GDN_K;
    const int64_t ssm_per_ls = (int64_t)num_v_heads * head_k_dim * head_v_dim;
    const int64_t scale_per_ls = (int64_t)num_v_heads * head_k_dim * (head_v_dim / GDN_I8_GROUP);
    cudaStream_t cu_stream = (cudaStream_t)stream;

    if (staged_mode == 3) {
        if (!base_conv_state || !base_ssm_i8 || !base_ssm_scales ||
            !stage_conv_state || !stage_ssm_i8 || !stage_ssm_scales) {
            return ES_ERR_INVALID_ARG;
        }
        int blocks_x = num_gdn_layers * 8;
        if (blocks_x > 288) blocks_x = 288;
        dim3 cgrid((unsigned)blocks_x, (unsigned)bsz, 1);
        dim3 cblock(256, 1, 1);
        cudaError_t err_c = gdn_launch_kernel_pdl(
            gdn_i8_commit_kernel, cgrid, cblock, 0, cu_stream,
            (half*)base_conv_state, base_ssm_i8, base_ssm_scales, (uint8_t*)nullptr,
            (const half*)stage_conv_state, (const int8_t*)stage_ssm_i8, (const float*)stage_ssm_scales, (const uint8_t*)nullptr,
            d_slots, slots, num_gdn_layers, conv_per_ls, ssm_per_ls, scale_per_ls, (int64_t)0);
        if (err_c != cudaSuccess) {
            fprintf(stderr, "[es_gdn_step_v2_int8state:commit] launch failed: %s\n", cudaGetErrorString(err_c));
            return ES_ERR_CUDA;
        }
        return ES_OK;
    }

    if (!qkv || !conv_w || !out || !a_proj || !b_proj || !A_log || !dt_bias ||
        !base_conv_state || !base_ssm_i8 || !base_ssm_scales) {
        return ES_ERR_INVALID_ARG;
    }
    if (seqlen <= 0) return ES_OK;
    if ((staged_mode == 1 || staged_mode == 2) &&
        (!stage_conv_state || !stage_ssm_i8 || !stage_ssm_scales)) {
        return ES_ERR_INVALID_ARG;
    }

    const half* src_conv = (staged_mode == 2) ? (const half*)stage_conv_state : (const half*)base_conv_state;
    const int8_t* src_ssm_i8 = (staged_mode == 2) ? (const int8_t*)stage_ssm_i8 : (const int8_t*)base_ssm_i8;
    const float* src_ssm_scales = (staged_mode == 2) ? (const float*)stage_ssm_scales : (const float*)base_ssm_scales;
    half* dst_conv = (staged_mode != 0) ? (half*)stage_conv_state : (half*)base_conv_state;
    int8_t* dst_ssm_i8 = (staged_mode != 0) ? stage_ssm_i8 : base_ssm_i8;
    float* dst_ssm_scales = (staged_mode != 0) ? stage_ssm_scales : base_ssm_scales;

    const int qk_mode = (dst_conv == nullptr)
        ? 0
        : ((src_conv != dst_conv)
            ? 1
            : (((int64_t)bsz * num_k_heads <= GDN_I8_QK_DONE_CAP) ? 2 : 0));

    const int v_tiles = head_v_dim / GDN_I8_V_TILE;
    dim3 step_grid((unsigned)bsz, (unsigned)num_v_heads, (unsigned)v_tiles);
    dim3 step_block((unsigned)GDN_I8_V_VEC8, (unsigned)GDN_I8_K_THREADS, 1);
    size_t smem_bytes = ((size_t)(2 * head_k_dim)
                       + (size_t)GDN_I8_V_TILE
                       + (size_t)(2 * GDN_I8_NUM_WARPS * GDN_I8_V_TILE)
                       + 2 + (size_t)(2 * GDN_I8_NUM_WARPS)) * sizeof(float);

    cudaError_t err_s = cudaSuccess;
    if (qk_mode == 2) {
        err_s = gdn_launch_kernel_pdl(
            gdn_v2_step_int8state_kernel<2, false>, step_grid, step_block, smem_bytes, cu_stream,
            (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
            src_conv, src_ssm_i8, src_ssm_scales, (const uint8_t*)nullptr,
            dst_conv, dst_ssm_i8, dst_ssm_scales, (uint8_t*)nullptr,
            (const half*)a_proj, (const half*)b_proj,
            (const float*)A_log, (const float*)dt_bias,
            d_slots, (half*)out, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
            conv_per_ls, ssm_per_ls, scale_per_ls, (int64_t)0, slots, layer_idx);
    } else if (qk_mode == 1) {
        err_s = gdn_launch_kernel_pdl(
            gdn_v2_step_int8state_kernel<1, false>, step_grid, step_block, smem_bytes, cu_stream,
            (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
            src_conv, src_ssm_i8, src_ssm_scales, (const uint8_t*)nullptr,
            dst_conv, dst_ssm_i8, dst_ssm_scales, (uint8_t*)nullptr,
            (const half*)a_proj, (const half*)b_proj,
            (const float*)A_log, (const float*)dt_bias,
            d_slots, (half*)out, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
            conv_per_ls, ssm_per_ls, scale_per_ls, (int64_t)0, slots, layer_idx);
    } else {
        err_s = gdn_launch_kernel_pdl(
            gdn_v2_step_int8state_kernel<0, false>, step_grid, step_block, smem_bytes, cu_stream,
            (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
            src_conv, src_ssm_i8, src_ssm_scales, (const uint8_t*)nullptr,
            dst_conv, dst_ssm_i8, dst_ssm_scales, (uint8_t*)nullptr,
            (const half*)a_proj, (const half*)b_proj,
            (const float*)A_log, (const float*)dt_bias,
            d_slots, (half*)out, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
            conv_per_ls, ssm_per_ls, scale_per_ls, (int64_t)0, slots, layer_idx);
    }
    if (err_s != cudaSuccess) {
        fprintf(stderr, "[es_gdn_step_v2_int8state:step] launch failed: %s\n", cudaGetErrorString(err_s));
        return ES_ERR_CUDA;
    }

    if (qk_mode == 0 && dst_conv != nullptr) {
        dim3 qk_grid((unsigned)bsz, (unsigned)num_k_heads, 1);
        dim3 qk_block((unsigned)(((head_k_dim + 31) / 32) * 32), 1, 1);
        cudaError_t err_q = gdn_launch_kernel_pdl(
            gdn_i8_qk_conv_update_kernel, qk_grid, qk_block, 0, cu_stream,
            (const half*)qkv, src_conv, dst_conv, d_slots, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim,
            conv_per_ls, slots, layer_idx);
        if (err_q != cudaSuccess) {
            fprintf(stderr, "[es_gdn_step_v2_int8state:qk_conv] launch failed: %s\n", cudaGetErrorString(err_q));
            return ES_ERR_CUDA;
        }
    }
    return ES_OK;
}

extern "C" int es_gdn_v2_pack_int8_ef_from_f16(
    const void* ssm_f16,
    int8_t* ssm_i8,
    float* ssm_scales,
    uint8_t* ssm_err_i4,
    int64_t num_rows,
    int32_t dv,
    es_stream_t stream)
{
    if (!ssm_f16 || !ssm_i8 || !ssm_scales || !ssm_err_i4 ||
        num_rows < 0 || dv <= 0 || (dv & (GDN_I8_GROUP - 1)) != 0) {
        return (int)ES_ERR_INVALID_ARG;
    }
    if (num_rows == 0) return (int)ES_OK;
    const int64_t total_groups = num_rows * (int64_t)(dv / GDN_I8_GROUP);
    const int64_t num_warps = (total_groups + 3) / 4;
    const int64_t threads = 256;
    const int64_t blocks = (num_warps * 32 + threads - 1) / threads;
    gdn_v2_pack_int8_ef_from_f16_kernel<<<(unsigned)blocks, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        (const half*)ssm_f16, ssm_i8, ssm_scales, ssm_err_i4, total_groups);
    return (cudaGetLastError() == cudaSuccess) ? (int)ES_OK : (int)ES_ERR_CUDA;
}

extern "C" int es_gdn_v2_unpack_int8_ef_to_f16(
    const int8_t* ssm_i8,
    const float* ssm_scales,
    const uint8_t* ssm_err_i4,
    void* ssm_f16,
    int64_t num_rows,
    int32_t dv,
    es_stream_t stream)
{
    if (!ssm_i8 || !ssm_scales || !ssm_err_i4 || !ssm_f16 ||
        num_rows < 0 || dv <= 0 || (dv & (GDN_I8_GROUP - 1)) != 0) {
        return (int)ES_ERR_INVALID_ARG;
    }
    if (num_rows == 0) return (int)ES_OK;
    const int64_t total_groups = num_rows * (int64_t)(dv / GDN_I8_GROUP);
    const int64_t num_warps = (total_groups + 3) / 4;
    const int64_t threads = 256;
    const int64_t blocks = (num_warps * 32 + threads - 1) / threads;
    gdn_v2_unpack_int8_ef_to_f16_kernel<<<(unsigned)blocks, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        ssm_i8, ssm_scales, ssm_err_i4, (half*)ssm_f16, total_groups);
    return (cudaGetLastError() == cudaSuccess) ? (int)ES_OK : (int)ES_ERR_CUDA;
}

extern "C" int es_gdn_v2_decode_int8_ef_f16(
    const void* qkv,
    const void* conv_w,
    const void* conv_b,
    void* base_conv_state,
    int8_t* base_ssm_i8,
    float* base_ssm_scales,
    uint8_t* base_ssm_err_i4,
    void* stage_conv_state,
    int8_t* stage_ssm_i8,
    float* stage_ssm_scales,
    uint8_t* stage_ssm_err_i4,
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
    es_stream_t stream)
{
    if (num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads > GDN_MAX_V_HEADS ||
        head_k_dim <= 0 || head_k_dim > GDN_MAX_D ||
        head_v_dim <= 0 || head_v_dim > GDN_MAX_D ||
        (head_v_dim & (GDN_I8_GROUP - 1)) != 0 ||
        head_k_dim != head_v_dim ||
        slots <= 0 || num_gdn_layers <= 0 ||
        (group_factor <= 0 && group_factor != -1) ||
        (group_factor > 0 && num_k_heads * group_factor != num_v_heads) ||
        (group_factor == -1 && (num_v_heads % num_k_heads) != 0)) {
        return (int)ES_ERR_INVALID_ARG;
    }
    const int gf = group_factor > 0 ? group_factor : (num_v_heads / num_k_heads);
    if (layer_idx < 0 || layer_idx >= num_gdn_layers) return (int)ES_ERR_INVALID_ARG;
    if (bsz <= 0) return (int)ES_OK;

    const int width = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
    const int64_t conv_per_ls = (int64_t)width * GDN_K;
    const int64_t ssm_per_ls = (int64_t)num_v_heads * head_k_dim * head_v_dim;
    const int64_t scale_per_ls = (int64_t)num_v_heads * head_k_dim * (head_v_dim / GDN_I8_GROUP);
    const int64_t err_per_ls = (int64_t)num_v_heads * head_k_dim * (head_v_dim >> 1);
    cudaStream_t cu_stream = (cudaStream_t)stream;

    if (staged_mode == 3) {
        if (!base_conv_state || !base_ssm_i8 || !base_ssm_scales || !base_ssm_err_i4 ||
            !stage_conv_state || !stage_ssm_i8 || !stage_ssm_scales || !stage_ssm_err_i4) {
            return (int)ES_ERR_INVALID_ARG;
        }
        int blocks_x = num_gdn_layers * 8;
        if (blocks_x > 288) blocks_x = 288;
        dim3 cgrid((unsigned)blocks_x, (unsigned)bsz, 1);
        dim3 cblock(256, 1, 1);
        cudaError_t err_c = gdn_launch_kernel_pdl(
            gdn_i8_commit_kernel, cgrid, cblock, 0, cu_stream,
            (half*)base_conv_state, base_ssm_i8, base_ssm_scales, base_ssm_err_i4,
            (const half*)stage_conv_state, (const int8_t*)stage_ssm_i8,
            (const float*)stage_ssm_scales, (const uint8_t*)stage_ssm_err_i4,
            d_slots, slots, num_gdn_layers, conv_per_ls, ssm_per_ls, scale_per_ls, err_per_ls);
        if (err_c != cudaSuccess) {
            fprintf(stderr, "[es_gdn_v2_decode_int8_ef_f16:commit] launch failed: %s\n", cudaGetErrorString(err_c));
            return (int)ES_ERR_CUDA;
        }
        return (int)ES_OK;
    }

    if (!qkv || !conv_w || !out || !a_proj || !b_proj || !A_log || !dt_bias ||
        !base_conv_state || !base_ssm_i8 || !base_ssm_scales || !base_ssm_err_i4) {
        return (int)ES_ERR_INVALID_ARG;
    }
    if (seqlen <= 0) return (int)ES_OK;
    if ((staged_mode == 1 || staged_mode == 2) &&
        (!stage_conv_state || !stage_ssm_i8 || !stage_ssm_scales || !stage_ssm_err_i4)) {
        return (int)ES_ERR_INVALID_ARG;
    }

    const half* src_conv = (staged_mode == 2) ? (const half*)stage_conv_state : (const half*)base_conv_state;
    const int8_t* src_ssm_i8 = (staged_mode == 2) ? (const int8_t*)stage_ssm_i8 : (const int8_t*)base_ssm_i8;
    const float* src_ssm_scales = (staged_mode == 2) ? (const float*)stage_ssm_scales : (const float*)base_ssm_scales;
    const uint8_t* src_ssm_err = (staged_mode == 2) ? (const uint8_t*)stage_ssm_err_i4 : (const uint8_t*)base_ssm_err_i4;
    half* dst_conv = (staged_mode != 0) ? (half*)stage_conv_state : (half*)base_conv_state;
    int8_t* dst_ssm_i8 = (staged_mode != 0) ? stage_ssm_i8 : base_ssm_i8;
    float* dst_ssm_scales = (staged_mode != 0) ? stage_ssm_scales : base_ssm_scales;
    uint8_t* dst_ssm_err = (staged_mode != 0) ? stage_ssm_err_i4 : base_ssm_err_i4;

    const int qk_mode = (dst_conv == nullptr)
        ? 0
        : ((src_conv != dst_conv)
            ? 1
            : (((int64_t)bsz * num_k_heads <= GDN_I8_QK_DONE_CAP) ? 2 : 0));

    const int v_tiles = head_v_dim / GDN_I8_V_TILE;
    dim3 step_grid((unsigned)bsz, (unsigned)num_v_heads, (unsigned)v_tiles);
    dim3 step_block((unsigned)GDN_I8_V_VEC8, (unsigned)GDN_I8_K_THREADS, 1);
    size_t smem_bytes = ((size_t)(2 * head_k_dim)
                       + (size_t)GDN_I8_V_TILE
                       + (size_t)(2 * GDN_I8_NUM_WARPS * GDN_I8_V_TILE)
                       + 2 + (size_t)(2 * GDN_I8_NUM_WARPS)) * sizeof(float);

    cudaError_t err_s = cudaSuccess;
    if (qk_mode == 2) {
        err_s = gdn_launch_kernel_pdl(
            gdn_v2_step_int8state_kernel<2, true>, step_grid, step_block, smem_bytes, cu_stream,
            (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
            src_conv, src_ssm_i8, src_ssm_scales, src_ssm_err,
            dst_conv, dst_ssm_i8, dst_ssm_scales, dst_ssm_err,
            (const half*)a_proj, (const half*)b_proj,
            (const float*)A_log, (const float*)dt_bias,
            d_slots, (half*)out, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
            conv_per_ls, ssm_per_ls, scale_per_ls, err_per_ls, slots, layer_idx);
    } else if (qk_mode == 1) {
        err_s = gdn_launch_kernel_pdl(
            gdn_v2_step_int8state_kernel<1, true>, step_grid, step_block, smem_bytes, cu_stream,
            (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
            src_conv, src_ssm_i8, src_ssm_scales, src_ssm_err,
            dst_conv, dst_ssm_i8, dst_ssm_scales, dst_ssm_err,
            (const half*)a_proj, (const half*)b_proj,
            (const float*)A_log, (const float*)dt_bias,
            d_slots, (half*)out, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
            conv_per_ls, ssm_per_ls, scale_per_ls, err_per_ls, slots, layer_idx);
    } else {
        err_s = gdn_launch_kernel_pdl(
            gdn_v2_step_int8state_kernel<0, true>, step_grid, step_block, smem_bytes, cu_stream,
            (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
            src_conv, src_ssm_i8, src_ssm_scales, src_ssm_err,
            dst_conv, dst_ssm_i8, dst_ssm_scales, dst_ssm_err,
            (const half*)a_proj, (const half*)b_proj,
            (const float*)A_log, (const float*)dt_bias,
            d_slots, (half*)out, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
            conv_per_ls, ssm_per_ls, scale_per_ls, err_per_ls, slots, layer_idx);
    }
    if (err_s != cudaSuccess) {
        fprintf(stderr, "[es_gdn_v2_decode_int8_ef_f16:step] launch failed: %s\n", cudaGetErrorString(err_s));
        return (int)ES_ERR_CUDA;
    }

    if (qk_mode == 0 && dst_conv != nullptr) {
        dim3 qk_grid((unsigned)bsz, (unsigned)num_k_heads, 1);
        dim3 qk_block((unsigned)(((head_k_dim + 31) / 32) * 32), 1, 1);
        cudaError_t err_q = gdn_launch_kernel_pdl(
            gdn_i8_qk_conv_update_kernel, qk_grid, qk_block, 0, cu_stream,
            (const half*)qkv, src_conv, dst_conv, d_slots, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim,
            conv_per_ls, slots, layer_idx);
        if (err_q != cudaSuccess) {
            fprintf(stderr, "[es_gdn_v2_decode_int8_ef_f16:qk_conv] launch failed: %s\n", cudaGetErrorString(err_q));
            return (int)ES_ERR_CUDA;
        }
    }
    return (int)ES_OK;
}
