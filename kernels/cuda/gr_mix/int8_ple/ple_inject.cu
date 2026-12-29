#include "gr_mix/batch_fp16/gr_mix_common.cuh"
#include "common/es_pdl.cuh"

namespace {

struct PleInjectSlotState {
    int slot_mode;
    int slot0;
};

static PleInjectSlotState* get_ple_slot_state(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams] = {};
    static es_internal::EsRetiredBuf* s_retired[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<PleInjectSlotState>(
        s_slots, s_retired, s_mu, nullptr, 0u, 1u, true, stream);
}

static float* get_ple_inject_gn_buf(size_t gn_elems, cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams] = {};
    static es_internal::EsRetiredBuf* s_retired[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<float>(
        s_slots, s_retired, s_mu, nullptr, 0u, gn_elems, false, stream);
}

__device__ __forceinline__ float ple_silu_f(float x) {
    return __fdividef(x, 1.0f + __expf(-x));
}

__device__ __forceinline__ float ple_sigmoid_f(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

__device__ __forceinline__ float2 ple_block_sum2(float v0, float v1, float* sh_warps, int num_warps) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    for (int m = 16; m > 0; m >>= 1) {
        v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, m);
        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, m);
    }
    if (lane == 0) {
        sh_warps[warp_id] = v0;
        sh_warps[32 + warp_id] = v1;
    }
    __syncthreads();
    float t0 = (lane < num_warps) ? sh_warps[lane] : 0.0f;
    float t1 = (lane < num_warps) ? sh_warps[32 + lane] : 0.0f;
    for (int m = 16; m > 0; m >>= 1) {
        t0 += __shfl_xor_sync(0xFFFFFFFFu, t0, m);
        t1 += __shfl_xor_sync(0xFFFFFFFFu, t1, m);
    }
    __syncthreads();
    return make_float2(t0, t1);
}

__device__ __forceinline__ void load_half8_as_float4x2(const half* p, float4& a, float4& b) {
    uint4 raw = *reinterpret_cast<const uint4*>(p);
    float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
    float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
    float2 f45 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
    float2 f67 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
    a = make_float4(f01.x, f01.y, f23.x, f23.y);
    b = make_float4(f45.x, f45.y, f67.x, f67.y);
}

template <int DILATION>
__global__ __launch_bounds__(512, 2) void ple_inject_small_conv4_f32_kernel(
    float* __restrict__ streams_f32,
    const half* __restrict__ key_f16,
    const half* __restrict__ val_f16,
    const half* __restrict__ norm_key_w,
    const half* __restrict__ norm_query_w,
    const half* __restrict__ norm_conv_w,
    const half* __restrict__ conv1d_w,
    float* __restrict__ conv_state,
    const int32_t* __restrict__ d_slots,
    int32_t fixed_slot,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t max_slots,
    float eps)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_warps[64];
    int h = (int)blockIdx.x;
    if (h >= hc_mult) return;

    int tid = (int)threadIdx.x;
    int num_warps = (blockDim.x + 31) >> 5;
    int hc_hidden = hc_mult * hidden_dim;
    int base = h * hidden_dim;
    int vec_dim = hidden_dim >> 2;
    int64_t hc_vec = (int64_t)(hc_hidden >> 2);
    float inv_hidden = 1.0f / (float)hidden_dim;
    float gate_scale = rsqrtf((float)hidden_dim);
    const half* nkp = norm_key_w ? (norm_key_w + base) : nullptr;
    const half* nqp = norm_query_w ? (norm_query_w + base) : nullptr;
    const half* ncp = norm_conv_w ? (norm_conv_w + base) : nullptr;
    const half* cw_base = conv1d_w + (int64_t)base * 4;
    const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    int r_start = (gridDim.y > 1) ? (int)blockIdx.y : 0;
    int r_end = (gridDim.y > 1) ? (r_start + 1) : rows;
    if (r_start >= rows) return;

    for (int r = r_start; r < r_end; ++r) {
        int64_t s_base = (int64_t)r * hc_hidden + base;
        int64_t v_base = (int64_t)r * hidden_dim;
        float4* s4 = reinterpret_cast<float4*>(streams_f32 + s_base);
        const half* kp = key_f16 + s_base;
        const half* vp = val_f16 + v_base;

        float4 kv[2] = {zero4, zero4};
        float4 qv[2] = {zero4, zero4};
        float lsq_k = 0.0f, lsq_q = 0.0f;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int d4 = tid + i * (int)blockDim.x;
            if (d4 < vec_dim) {
                kv[i] = load_half4_as_float4(kp + (d4 << 2));
                qv[i] = s4[d4];
                lsq_k = fmaf(kv[i].x, kv[i].x, fmaf(kv[i].y, kv[i].y, fmaf(kv[i].z, kv[i].z, fmaf(kv[i].w, kv[i].w, lsq_k))));
                lsq_q = fmaf(qv[i].x, qv[i].x, fmaf(qv[i].y, qv[i].y, fmaf(qv[i].z, qv[i].z, fmaf(qv[i].w, qv[i].w, lsq_q))));
            }
        }
        float2 sq_kq = ple_block_sum2(lsq_k, lsq_q, sh_warps, num_warps);
        float inv_k = rsqrtf(sq_kq.x * inv_hidden + eps);
        float inv_q = rsqrtf(sq_kq.y * inv_hidden + eps);

        float ldot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int d4 = tid + i * (int)blockDim.x;
            if (d4 < vec_dim) {
                float4 nkw = nkp ? load_half4_as_float4(nkp + (d4 << 2)) : zero4;
                float4 nqw = nqp ? load_half4_as_float4(nqp + (d4 << 2)) : zero4;
                ldot = fmaf(qv[i].x * (1.0f + nqw.x), kv[i].x * (1.0f + nkw.x), ldot);
                ldot = fmaf(qv[i].y * (1.0f + nqw.y), kv[i].y * (1.0f + nkw.y), ldot);
                ldot = fmaf(qv[i].z * (1.0f + nqw.z), kv[i].z * (1.0f + nkw.z), ldot);
                ldot = fmaf(qv[i].w * (1.0f + nqw.w), kv[i].w * (1.0f + nkw.w), ldot);
            }
        }
        float dot = gr_block_sum(ldot, sh_warps, num_warps);
        float g = dot * (inv_q * inv_k * gate_scale);
        float ag = fmaxf(fabsf(g), 1e-6f);
        float ss = (g > 0.0f) ? sqrtf(ag) : ((g < 0.0f) ? -sqrtf(ag) : 0.0f);
        float sig = ple_sigmoid_f(ss);

        float4 vv[2] = {zero4, zero4};
        float lsq_v = 0.0f;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int d4 = tid + i * (int)blockDim.x;
            if (d4 < vec_dim) {
                vv[i] = load_half4_as_float4(vp + (d4 << 2));
                qv[i].x = fmaf(sig, vv[i].x, qv[i].x);
                qv[i].y = fmaf(sig, vv[i].y, qv[i].y);
                qv[i].z = fmaf(sig, vv[i].z, qv[i].z);
                qv[i].w = fmaf(sig, vv[i].w, qv[i].w);
                lsq_v = fmaf(vv[i].x, vv[i].x, fmaf(vv[i].y, vv[i].y, fmaf(vv[i].z, vv[i].z, fmaf(vv[i].w, vv[i].w, lsq_v))));
            }
        }
        float inv_c = rsqrtf((sig * sig) * gr_block_sum(lsq_v, sh_warps, num_warps) * inv_hidden + eps);

        float scale = sig * inv_c;
        int slot = (fixed_slot >= 0) ? fixed_slot : (d_slots ? d_slots[r] : 0);
        if (slot < 0 || slot >= max_slots) {
            if (r + 1 < r_end) {
                __syncthreads();
            }
            continue;
        }
        constexpr int WIN = 3 * DILATION;
        float4* st4_r = reinterpret_cast<float4*>(conv_state + (int64_t)slot * WIN * hc_hidden + base);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int d4 = tid + i * (int)blockDim.x;
            if (d4 < vec_dim) {
                float4 ncw = ncp ? load_half4_as_float4(ncp + (d4 << 2)) : zero4;
                float4 gn4 = make_float4(
                    vv[i].x * scale * (1.0f + ncw.x),
                    vv[i].y * scale * (1.0f + ncw.y),
                    vv[i].z * scale * (1.0f + ncw.z),
                    vv[i].w * scale * (1.0f + ncw.w));
                float4 c0 = st4_r[d4];
                float4 c1 = st4_r[(int64_t)DILATION * hc_vec + d4];
                float4 c2 = st4_r[(int64_t)(2 * DILATION) * hc_vec + d4];
                if constexpr (DILATION == 1) {
                    st4_r[d4] = c1;
                    st4_r[hc_vec + d4] = c2;
                    st4_r[(hc_vec << 1) + d4] = gn4;
                } else {
                    st4_r[d4] = st4_r[hc_vec + d4];
                    st4_r[hc_vec + d4] = st4_r[2 * hc_vec + d4];
                    st4_r[2 * hc_vec + d4] = c1;
                    st4_r[3 * hc_vec + d4] = st4_r[4 * hc_vec + d4];
                    st4_r[4 * hc_vec + d4] = st4_r[5 * hc_vec + d4];
                    st4_r[5 * hc_vec + d4] = c2;
                    st4_r[6 * hc_vec + d4] = st4_r[7 * hc_vec + d4];
                    st4_r[7 * hc_vec + d4] = st4_r[8 * hc_vec + d4];
                    st4_r[8 * hc_vec + d4] = gn4;
                }
                const half* wp = cw_base + (int64_t)d4 * 16;
                float4 w0, w1;
                load_half8_as_float4x2(wp, w0, w1);
                float cs0 = fmaf(c0.x, w0.x, fmaf(c1.x, w0.y, fmaf(c2.x, w0.z, gn4.x * w0.w)));
                float cs1 = fmaf(c0.y, w1.x, fmaf(c1.y, w1.y, fmaf(c2.y, w1.z, gn4.y * w1.w)));
                load_half8_as_float4x2(wp + 8, w0, w1);
                float cs2 = fmaf(c0.z, w0.x, fmaf(c1.z, w0.y, fmaf(c2.z, w0.z, gn4.z * w0.w)));
                float cs3 = fmaf(c0.w, w1.x, fmaf(c1.w, w1.y, fmaf(c2.w, w1.z, gn4.w * w1.w)));
                qv[i].x += ple_silu_f(cs0);
                qv[i].y += ple_silu_f(cs1);
                qv[i].z += ple_silu_f(cs2);
                qv[i].w += ple_silu_f(cs3);
                s4[d4] = qv[i];
            }
        }
        if (r + 1 < r_end) {
            __syncthreads();
        }
    }

    __syncthreads();
    gr_pdl_trigger();
}

__global__ __launch_bounds__(256, 2) void ple_inject_f32_kernel(
    float* __restrict__ streams_f32,
    const half* __restrict__ key_f16,
    const half* __restrict__ val_f16,
    const half* __restrict__ norm_key_w,
    const half* __restrict__ norm_query_w,
    const half* __restrict__ norm_conv_w,
    const half* __restrict__ conv1d_w,
    float* __restrict__ conv_state,
    const int32_t* __restrict__ d_slots,
    int32_t fixed_slot,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t conv_k,
    int32_t dilation,
    int32_t max_slots,
    float eps)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_warps[64];
    int h = (int)blockIdx.x;
    if (h >= hc_mult) return;
    int r_start = (gridDim.y > 1) ? (int)blockIdx.y : 0;
    int r_end = (gridDim.y > 1) ? (r_start + 1) : rows;
    if (r_start >= rows) return;

    int tid = (int)threadIdx.x;
    int num_warps = (blockDim.x + 31) >> 5;
    int hc_hidden = hc_mult * hidden_dim;
    int base = h * hidden_dim;
    int win = (conv_k > 1 && dilation > 0) ? (conv_k - 1) * dilation : 0;
    float inv_hidden = 1.0f / (float)hidden_dim;
    float gate_scale = rsqrtf((float)hidden_dim);
    const bool vec4_ok = ((hidden_dim & 3) == 0) &&
                         ((((uintptr_t)streams_f32) & 15) == 0) &&
                         ((((uintptr_t)key_f16) & 7) == 0) &&
                         ((((uintptr_t)val_f16) & 7) == 0) &&
                         (!norm_key_w || (((uintptr_t)norm_key_w) & 7) == 0) &&
                         (!norm_query_w || (((uintptr_t)norm_query_w) & 7) == 0) &&
                         (!norm_conv_w || (((uintptr_t)norm_conv_w) & 7) == 0);
    const int vec_dim = hidden_dim >> 2;
    const bool reg_cache_ok = vec4_ok && (vec_dim <= (int)blockDim.x * 3);
    gr_pdl_wait();

    for (int r = r_start; r < r_end; ++r) {
        int slot = 0;
        if (fixed_slot >= 0) {
            slot = fixed_slot;
        } else if (d_slots) {
            slot = d_slots[r];
        }
        if (slot < 0 || slot >= max_slots) continue;
        int64_t s_base = (int64_t)r * hc_hidden + base;
        int64_t k_base = (int64_t)r * hc_hidden + base;
        int64_t v_base = (int64_t)r * hidden_dim;

        if (reg_cache_ok) {
            float4* s4 = reinterpret_cast<float4*>(streams_f32 + s_base);
            const half* kp = key_f16 + k_base;
            const half* vp = val_f16 + v_base;
            const half* nkp = norm_key_w ? (norm_key_w + base) : nullptr;
            const half* nqp = norm_query_w ? (norm_query_w + base) : nullptr;
            const half* ncp = norm_conv_w ? (norm_conv_w + base) : nullptr;
            float4 reg_q[3];
            float4 reg_k[3];

            float lsq_k = 0.0f, lsq_q = 0.0f;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                int d4 = tid + i * (int)blockDim.x;
                if (d4 < vec_dim) {
                    float4 kv = load_half4_as_float4(kp + (d4 << 2));
                    float4 qv = s4[d4];
                    reg_k[i] = kv;
                    reg_q[i] = qv;
                    lsq_k = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, fmaf(kv.w, kv.w, lsq_k))));
                    lsq_q = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, fmaf(qv.w, qv.w, lsq_q))));
                }
            }
            float2 sq_kq = ple_block_sum2(lsq_k, lsq_q, sh_warps, num_warps);
            float inv_k = rsqrtf(sq_kq.x * inv_hidden + eps);
            float inv_q = rsqrtf(sq_kq.y * inv_hidden + eps);

            float ldot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                int d4 = tid + i * (int)blockDim.x;
                if (d4 < vec_dim) {
                    float4 kv = reg_k[i];
                    float4 qv = reg_q[i];
                    float4 nkw = nkp ? load_half4_as_float4(nkp + (d4 << 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float4 nqw = nqp ? load_half4_as_float4(nqp + (d4 << 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    ldot = fmaf(qv.x * (1.0f + nqw.x), kv.x * (1.0f + nkw.x), ldot);
                    ldot = fmaf(qv.y * (1.0f + nqw.y), kv.y * (1.0f + nkw.y), ldot);
                    ldot = fmaf(qv.z * (1.0f + nqw.z), kv.z * (1.0f + nkw.z), ldot);
                    ldot = fmaf(qv.w * (1.0f + nqw.w), kv.w * (1.0f + nkw.w), ldot);
                }
            }
            float dot = gr_block_sum(ldot, sh_warps, num_warps);
            float g = dot * (inv_q * inv_k * gate_scale);
            float ag = fmaxf(fabsf(g), 1e-6f);
            float ss = (g > 0.0f) ? sqrtf(ag) : ((g < 0.0f) ? -sqrtf(ag) : 0.0f);
            float sig = ple_sigmoid_f(ss);

            float4 reg_v[3];
            float lsq_v = 0.0f;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                int d4 = tid + i * (int)blockDim.x;
                if (d4 < vec_dim) {
                    float4 vv = load_half4_as_float4(vp + (d4 << 2));
                    reg_v[i] = vv;
                    reg_q[i].x = fmaf(sig, vv.x, reg_q[i].x);
                    reg_q[i].y = fmaf(sig, vv.y, reg_q[i].y);
                    reg_q[i].z = fmaf(sig, vv.z, reg_q[i].z);
                    reg_q[i].w = fmaf(sig, vv.w, reg_q[i].w);
                    lsq_v = fmaf(vv.x, vv.x, fmaf(vv.y, vv.y, fmaf(vv.z, vv.z, fmaf(vv.w, vv.w, lsq_v))));
                }
            }
            float inv_c = rsqrtf((sig * sig) * gr_block_sum(lsq_v, sh_warps, num_warps) * inv_hidden + eps);

            if (conv1d_w && conv_k > 0) {
                float scale = sig * inv_c;
                if ((!conv_state || win == 0) && conv_k == 1 && (((uintptr_t)conv1d_w) & 7) == 0) {
                    const half* cwp = conv1d_w + base;
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        int d4 = tid + i * (int)blockDim.x;
                        if (d4 < vec_dim) {
                            float4 vv = reg_v[i];
                            float4 ncw = ncp ? load_half4_as_float4(ncp + (d4 << 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            float4 cw = load_half4_as_float4(cwp + (d4 << 2));
                            float c0 = vv.x * scale * (1.0f + ncw.x) * cw.x;
                            float c1 = vv.y * scale * (1.0f + ncw.y) * cw.y;
                            float c2 = vv.z * scale * (1.0f + ncw.z) * cw.z;
                            float c3 = vv.w * scale * (1.0f + ncw.w) * cw.w;
                            reg_q[i].x += ple_silu_f(c0);
                            reg_q[i].y += ple_silu_f(c1);
                            reg_q[i].z += ple_silu_f(c2);
                            reg_q[i].w += ple_silu_f(c3);
                            s4[d4] = reg_q[i];
                        }
                    }
                } else if (conv_k == 4 && conv_state && win == 3 && dilation == 1 &&
                           ((((uintptr_t)conv_state) & 15) == 0) &&
                           ((((uintptr_t)conv1d_w) & 15) == 0)) {
                    float4* st4 = reinterpret_cast<float4*>(conv_state + (int64_t)slot * win * hc_hidden + base);
                    const int64_t hc_vec = (int64_t)(hc_hidden >> 2);
                    const half* cw_base = conv1d_w + (int64_t)base * 4;
                    const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        int d4 = tid + i * (int)blockDim.x;
                        if (d4 < vec_dim) {
                            float4 vv = reg_v[i];
                            float4 ncw = ncp ? load_half4_as_float4(ncp + (d4 << 2)) : zero4;
                            float4 gn4 = make_float4(
                                vv.x * scale * (1.0f + ncw.x),
                                vv.y * scale * (1.0f + ncw.y),
                                vv.z * scale * (1.0f + ncw.z),
                                vv.w * scale * (1.0f + ncw.w));
                            float4 h0 = st4[d4];
                            float4 h1 = st4[hc_vec + d4];
                            float4 h2 = st4[(hc_vec << 1) + d4];
                            st4[d4] = h1;
                            st4[hc_vec + d4] = h2;
                            st4[(hc_vec << 1) + d4] = gn4;
                            const half* wp = cw_base + (int64_t)d4 * 16;
                            float4 w0, w1;
                            load_half8_as_float4x2(wp, w0, w1);
                            float cs0 = fmaf(h0.x, w0.x, fmaf(h1.x, w0.y, fmaf(h2.x, w0.z, gn4.x * w0.w)));
                            float cs1 = fmaf(h0.y, w1.x, fmaf(h1.y, w1.y, fmaf(h2.y, w1.z, gn4.y * w1.w)));
                            float4 w2, w3;
                            load_half8_as_float4x2(wp + 8, w2, w3);
                            float cs2 = fmaf(h0.z, w2.x, fmaf(h1.z, w2.y, fmaf(h2.z, w2.z, gn4.z * w2.w)));
                            float cs3 = fmaf(h0.w, w3.x, fmaf(h1.w, w3.y, fmaf(h2.w, w3.z, gn4.w * w3.w)));
                            reg_q[i].x += ple_silu_f(cs0);
                            reg_q[i].y += ple_silu_f(cs1);
                            reg_q[i].z += ple_silu_f(cs2);
                            reg_q[i].w += ple_silu_f(cs3);
                            s4[d4] = reg_q[i];
                        }
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        int d4 = tid + i * (int)blockDim.x;
                        if (d4 < vec_dim) {
                            s4[d4] = reg_q[i];
                        }
                    }
                    int64_t slot_st_base = (int64_t)slot * win * hc_hidden + base;
                    for (int d = tid; d < hidden_dim; d += blockDim.x) {
                        float gv = sig * __half2float(val_f16[v_base + d]);
                        float ncw = norm_conv_w ? (1.0f + __half2float(norm_conv_w[base + d])) : 1.0f;
                        float gn = gv * inv_c * ncw;
                        int c = base + d;
                        float conv_sum = gn * __half2float(conv1d_w[(int64_t)c * conv_k + (conv_k - 1)]);
                        if (conv_state && win > 0) {
                            for (int tap = 0; tap < conv_k - 1; ++tap) {
                                int hist_t = win - (conv_k - 1 - tap) * dilation;
                                if (hist_t >= 0 && hist_t < win) {
                                    float hv = conv_state[slot_st_base + (int64_t)hist_t * hc_hidden + d];
                                    conv_sum = fmaf(hv, __half2float(conv1d_w[(int64_t)c * conv_k + tap]), conv_sum);
                                }
                            }
                            for (int t = 0; t < win - 1; ++t) {
                                conv_state[slot_st_base + (int64_t)t * hc_hidden + d] =
                                    conv_state[slot_st_base + (int64_t)(t + 1) * hc_hidden + d];
                            }
                            conv_state[slot_st_base + (int64_t)(win - 1) * hc_hidden + d] = gn;
                        }
                        streams_f32[s_base + d] += ple_silu_f(conv_sum);
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    int d4 = tid + i * (int)blockDim.x;
                    if (d4 < vec_dim) {
                        s4[d4] = reg_q[i];
                    }
                }
            }
            __syncthreads();
            continue;
        }

        float lsq_k = 0.0f, lsq_q = 0.0f;
        if (vec4_ok) {
            float4* s4 = reinterpret_cast<float4*>(streams_f32 + s_base);
            const half* kp = key_f16 + k_base;
            for (int d4 = tid; d4 < vec_dim; d4 += blockDim.x) {
                float4 kv = load_half4_as_float4(kp + (d4 << 2));
                float4 qv = s4[d4];
                lsq_k = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, fmaf(kv.w, kv.w, lsq_k))));
                lsq_q = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, fmaf(qv.w, qv.w, lsq_q))));
            }
        } else {
            for (int d = tid; d < hidden_dim; d += blockDim.x) {
                float kv = __half2float(key_f16[k_base + d]);
                float qv = streams_f32[s_base + d];
                lsq_k = fmaf(kv, kv, lsq_k);
                lsq_q = fmaf(qv, qv, lsq_q);
            }
        }
        float inv_k = rsqrtf(gr_block_sum(lsq_k, sh_warps, num_warps) / (float)hidden_dim + eps);
        float inv_q = rsqrtf(gr_block_sum(lsq_q, sh_warps, num_warps) / (float)hidden_dim + eps);

        float ldot = 0.0f;
        if (vec4_ok) {
            float4* s4 = reinterpret_cast<float4*>(streams_f32 + s_base);
            const half* kp = key_f16 + k_base;
            const half* nkp = norm_key_w ? (norm_key_w + base) : nullptr;
            const half* nqp = norm_query_w ? (norm_query_w + base) : nullptr;
            for (int d4 = tid; d4 < vec_dim; d4 += blockDim.x) {
                float4 kv = load_half4_as_float4(kp + (d4 << 2));
                float4 qv = s4[d4];
                float4 nkw = nkp ? load_half4_as_float4(nkp + (d4 << 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 nqw = nqp ? load_half4_as_float4(nqp + (d4 << 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                ldot = fmaf(qv.x * inv_q * (1.0f + nqw.x), kv.x * inv_k * (1.0f + nkw.x), ldot);
                ldot = fmaf(qv.y * inv_q * (1.0f + nqw.y), kv.y * inv_k * (1.0f + nkw.y), ldot);
                ldot = fmaf(qv.z * inv_q * (1.0f + nqw.z), kv.z * inv_k * (1.0f + nkw.z), ldot);
                ldot = fmaf(qv.w * inv_q * (1.0f + nqw.w), kv.w * inv_k * (1.0f + nkw.w), ldot);
            }
        } else {
            for (int d = tid; d < hidden_dim; d += blockDim.x) {
                float nkw = norm_key_w ? (1.0f + __half2float(norm_key_w[base + d])) : 1.0f;
                float nqw = norm_query_w ? (1.0f + __half2float(norm_query_w[base + d])) : 1.0f;
                float kn = __half2float(key_f16[k_base + d]) * inv_k * nkw;
                float qn = streams_f32[s_base + d] * inv_q * nqw;
                ldot = fmaf(qn, kn, ldot);
            }
        }
        float dot = gr_block_sum(ldot, sh_warps, num_warps);
        float g = dot * gate_scale;
        float ag = fmaxf(fabsf(g), 1e-6f);
        float ss = (g > 0.0f) ? sqrtf(ag) : ((g < 0.0f) ? -sqrtf(ag) : 0.0f);
        float sig = ple_sigmoid_f(ss);

        float lsq_c = 0.0f;
        if (vec4_ok) {
            float4* s4 = reinterpret_cast<float4*>(streams_f32 + s_base);
            const half* vp = val_f16 + v_base;
            for (int d4 = tid; d4 < vec_dim; d4 += blockDim.x) {
                float4 vv = load_half4_as_float4(vp + (d4 << 2));
                float4 gv = make_float4(sig * vv.x, sig * vv.y, sig * vv.z, sig * vv.w);
                float4 sv = s4[d4];
                sv.x += gv.x;
                sv.y += gv.y;
                sv.z += gv.z;
                sv.w += gv.w;
                s4[d4] = sv;
                lsq_c = fmaf(gv.x, gv.x, fmaf(gv.y, gv.y, fmaf(gv.z, gv.z, fmaf(gv.w, gv.w, lsq_c))));
            }
        } else {
            for (int d = tid; d < hidden_dim; d += blockDim.x) {
                float gv = sig * __half2float(val_f16[v_base + d]);
                streams_f32[s_base + d] += gv;
                lsq_c = fmaf(gv, gv, lsq_c);
            }
        }
        float inv_c = rsqrtf(gr_block_sum(lsq_c, sh_warps, num_warps) / (float)hidden_dim + eps);

        if (conv1d_w && conv_k > 0) {
            if (vec4_ok && (!conv_state || win == 0) && conv_k == 1 && (((uintptr_t)conv1d_w) & 7) == 0) {
                float4* s4 = reinterpret_cast<float4*>(streams_f32 + s_base);
                const half* vp = val_f16 + v_base;
                const half* ncp = norm_conv_w ? (norm_conv_w + base) : nullptr;
                const half* cwp = conv1d_w + base;
                for (int d4 = tid; d4 < vec_dim; d4 += blockDim.x) {
                    float4 vv = load_half4_as_float4(vp + (d4 << 2));
                    float4 ncw = ncp ? load_half4_as_float4(ncp + (d4 << 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float4 cw = load_half4_as_float4(cwp + (d4 << 2));
                    float c0 = sig * vv.x * inv_c * (1.0f + ncw.x) * cw.x;
                    float c1 = sig * vv.y * inv_c * (1.0f + ncw.y) * cw.y;
                    float c2 = sig * vv.z * inv_c * (1.0f + ncw.z) * cw.z;
                    float c3 = sig * vv.w * inv_c * (1.0f + ncw.w) * cw.w;
                    float4 sv = s4[d4];
                    sv.x += ple_silu_f(c0);
                    sv.y += ple_silu_f(c1);
                    sv.z += ple_silu_f(c2);
                    sv.w += ple_silu_f(c3);
                    s4[d4] = sv;
                }
            } else {
                int64_t slot_st_base = (int64_t)slot * win * hc_hidden + base;
                for (int d = tid; d < hidden_dim; d += blockDim.x) {
                    float gv = sig * __half2float(val_f16[v_base + d]);
                    float ncw = norm_conv_w ? (1.0f + __half2float(norm_conv_w[base + d])) : 1.0f;
                    float gn = gv * inv_c * ncw;
                    int c = base + d;
                    float conv_sum = gn * __half2float(conv1d_w[(int64_t)c * conv_k + (conv_k - 1)]);
                    if (conv_state && win > 0) {
                        for (int tap = 0; tap < conv_k - 1; ++tap) {
                            int hist_t = win - (conv_k - 1 - tap) * dilation;
                            if (hist_t >= 0 && hist_t < win) {
                                float hv = conv_state[slot_st_base + (int64_t)hist_t * hc_hidden + d];
                                conv_sum = fmaf(hv, __half2float(conv1d_w[(int64_t)c * conv_k + tap]), conv_sum);
                            }
                        }
                        for (int t = 0; t < win - 1; ++t) {
                            conv_state[slot_st_base + (int64_t)t * hc_hidden + d] =
                                conv_state[slot_st_base + (int64_t)(t + 1) * hc_hidden + d];
                        }
                        conv_state[slot_st_base + (int64_t)(win - 1) * hc_hidden + d] = gn;
                    }
                    streams_f32[s_base + d] += ple_silu_f(conv_sum);
                }
            }
        }
        __syncthreads();
    }
    gr_pdl_trigger();
}

__global__ __launch_bounds__(256, 4) void ple_inject_gate_gn_kernel(
    float* __restrict__ streams_f32,
    const half* __restrict__ key_f16,
    const half* __restrict__ val_f16,
    const half* __restrict__ norm_key_w,
    const half* __restrict__ norm_query_w,
    const half* __restrict__ norm_conv_w,
    float* __restrict__ gn_buf,
    const int32_t* __restrict__ d_slots,
    int32_t fixed_slot,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t max_slots,
    float eps,
    PleInjectSlotState* __restrict__ slot_state)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_warps[64];
    int h = (int)blockIdx.x;
    int r = (int)blockIdx.y;
    if (h >= hc_mult || r >= rows) return;

    int tid = (int)threadIdx.x;
    int num_warps = (blockDim.x + 31) >> 5;
    int hc_hidden = hc_mult * hidden_dim;
    int base = h * hidden_dim;
    int64_t s_base = (int64_t)r * hc_hidden + base;
    int64_t k_base = (int64_t)r * hc_hidden + base;
    int64_t v_base = (int64_t)r * hidden_dim;
    float inv_hidden = 1.0f / (float)hidden_dim;
    float gate_scale = rsqrtf((float)hidden_dim);

    const bool vec4_ok = ((hidden_dim & 3) == 0) &&
                         ((((uintptr_t)streams_f32) & 15) == 0) &&
                         ((((uintptr_t)gn_buf) & 15) == 0) &&
                         ((((uintptr_t)key_f16) & 7) == 0) &&
                         ((((uintptr_t)val_f16) & 7) == 0) &&
                         (!norm_key_w || (((uintptr_t)norm_key_w) & 7) == 0) &&
                         (!norm_query_w || (((uintptr_t)norm_query_w) & 7) == 0) &&
                         (!norm_conv_w || (((uintptr_t)norm_conv_w) & 7) == 0);
    const int vec_dim = hidden_dim >> 2;
    const bool reg_cache_ok = vec4_ok && (vec_dim <= (int)blockDim.x * 3);

    gr_pdl_wait();

    // Classify slot layout across all rows: 0 = single slot, 1 = pairwise distinct, 2 = mixed/invalid.
    if (h == 0 && r == 0 && tid == 0) {
        int s0 = (fixed_slot >= 0) ? fixed_slot : (d_slots ? d_slots[0] : 0);
        bool all_valid = (s0 >= 0 && s0 < max_slots);
        slot_state->slot0 = all_valid ? s0 : -1;
        int mode = all_valid ? 0 : 2;
        if (all_valid && fixed_slot < 0 && d_slots != nullptr && rows > 1) {
            bool all_equal = true;
            for (int i = 1; i < rows; ++i) {
                int si = d_slots[i];
                if (si < 0 || si >= max_slots) {
                    all_valid = false;
                    all_equal = false;
                    break;
                }
                if (si != s0) {
                    all_equal = false;
                }
            }
            if (!all_valid) {
                mode = 2;
            } else if (!all_equal) {
                bool distinct = (rows <= max_slots);
                if (distinct) {
                    for (int i = 0; i < rows && distinct; ++i) {
                        int si = d_slots[i];
                        for (int j = i + 1; j < rows; ++j) {
                            int sj = d_slots[j];
                            if (si == sj) {
                                distinct = false;
                                break;
                            }
                        }
                    }
                }
                mode = distinct ? 1 : 2;
            }
        }
        slot_state->slot_mode = mode;
    }

    if (reg_cache_ok) {
        float4* s4 = reinterpret_cast<float4*>(streams_f32 + s_base);
        float4* gn4 = reinterpret_cast<float4*>(gn_buf + s_base);
        const half* kp = key_f16 + k_base;
        const half* vp = val_f16 + v_base;
        const half* nkp = norm_key_w ? (norm_key_w + base) : nullptr;
        const half* nqp = norm_query_w ? (norm_query_w + base) : nullptr;
        const half* ncp = norm_conv_w ? (norm_conv_w + base) : nullptr;
        float4 reg_q[3];
        float4 reg_k[3];

        float lsq_k = 0.0f, lsq_q = 0.0f;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            int d4 = tid + i * (int)blockDim.x;
            if (d4 < vec_dim) {
                float4 kv = load_half4_as_float4(kp + (d4 << 2));
                float4 qv = s4[d4];
                reg_k[i] = kv;
                reg_q[i] = qv;
                lsq_k = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, fmaf(kv.w, kv.w, lsq_k))));
                lsq_q = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, fmaf(qv.w, qv.w, lsq_q))));
            }
        }
        float2 sq_kq = ple_block_sum2(lsq_k, lsq_q, sh_warps, num_warps);
        float inv_k = rsqrtf(sq_kq.x * inv_hidden + eps);
        float inv_q = rsqrtf(sq_kq.y * inv_hidden + eps);

        float ldot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            int d4 = tid + i * (int)blockDim.x;
            if (d4 < vec_dim) {
                float4 kv = reg_k[i];
                float4 qv = reg_q[i];
                float4 nkw = nkp ? load_half4_as_float4(nkp + (d4 << 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 nqw = nqp ? load_half4_as_float4(nqp + (d4 << 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                ldot = fmaf(qv.x * (1.0f + nqw.x), kv.x * (1.0f + nkw.x), ldot);
                ldot = fmaf(qv.y * (1.0f + nqw.y), kv.y * (1.0f + nkw.y), ldot);
                ldot = fmaf(qv.z * (1.0f + nqw.z), kv.z * (1.0f + nkw.z), ldot);
                ldot = fmaf(qv.w * (1.0f + nqw.w), kv.w * (1.0f + nkw.w), ldot);
            }
        }
        float dot = gr_block_sum(ldot, sh_warps, num_warps);
        float g = dot * (inv_q * inv_k * gate_scale);
        float ag = fmaxf(fabsf(g), 1e-6f);
        float ss = (g > 0.0f) ? sqrtf(ag) : ((g < 0.0f) ? -sqrtf(ag) : 0.0f);
        float sig = ple_sigmoid_f(ss);

        float4 reg_v[3];
        float lsq_v = 0.0f;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            int d4 = tid + i * (int)blockDim.x;
            if (d4 < vec_dim) {
                float4 vv = load_half4_as_float4(vp + (d4 << 2));
                reg_v[i] = vv;
                reg_q[i].x = fmaf(sig, vv.x, reg_q[i].x);
                reg_q[i].y = fmaf(sig, vv.y, reg_q[i].y);
                reg_q[i].z = fmaf(sig, vv.z, reg_q[i].z);
                reg_q[i].w = fmaf(sig, vv.w, reg_q[i].w);
                s4[d4] = reg_q[i];
                lsq_v = fmaf(vv.x, vv.x, fmaf(vv.y, vv.y, fmaf(vv.z, vv.z, fmaf(vv.w, vv.w, lsq_v))));
            }
        }
        float inv_c = rsqrtf((sig * sig) * gr_block_sum(lsq_v, sh_warps, num_warps) * inv_hidden + eps);

        float scale = sig * inv_c;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            int d4 = tid + i * (int)blockDim.x;
            if (d4 < vec_dim) {
                float4 vv = reg_v[i];
                float4 ncw = ncp ? load_half4_as_float4(ncp + (d4 << 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 gn;
                gn.x = vv.x * scale * (1.0f + ncw.x);
                gn.y = vv.y * scale * (1.0f + ncw.y);
                gn.z = vv.z * scale * (1.0f + ncw.z);
                gn.w = vv.w * scale * (1.0f + ncw.w);
                gn4[d4] = gn;
            }
        }
        __syncthreads();
        gr_pdl_trigger();
        return;
    }

    float lsq_k = 0.0f, lsq_q = 0.0f;
    if (vec4_ok) {
        float4* s4 = reinterpret_cast<float4*>(streams_f32 + s_base);
        const half* kp = key_f16 + k_base;
        for (int d4 = tid; d4 < vec_dim; d4 += blockDim.x) {
            float4 kv = load_half4_as_float4(kp + (d4 << 2));
            float4 qv = s4[d4];
            lsq_k = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, fmaf(kv.w, kv.w, lsq_k))));
            lsq_q = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, fmaf(qv.w, qv.w, lsq_q))));
        }
    } else {
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            float kv = __half2float(key_f16[k_base + d]);
            float qv = streams_f32[s_base + d];
            lsq_k = fmaf(kv, kv, lsq_k);
            lsq_q = fmaf(qv, qv, lsq_q);
        }
    }
    float inv_k = rsqrtf(gr_block_sum(lsq_k, sh_warps, num_warps) / (float)hidden_dim + eps);
    float inv_q = rsqrtf(gr_block_sum(lsq_q, sh_warps, num_warps) / (float)hidden_dim + eps);

    float ldot = 0.0f;
    if (vec4_ok) {
        float4* s4 = reinterpret_cast<float4*>(streams_f32 + s_base);
        const half* kp = key_f16 + k_base;
        const half* nkp = norm_key_w ? (norm_key_w + base) : nullptr;
        const half* nqp = norm_query_w ? (norm_query_w + base) : nullptr;
        for (int d4 = tid; d4 < vec_dim; d4 += blockDim.x) {
            float4 kv = load_half4_as_float4(kp + (d4 << 2));
            float4 qv = s4[d4];
            float4 nkw = nkp ? load_half4_as_float4(nkp + (d4 << 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 nqw = nqp ? load_half4_as_float4(nqp + (d4 << 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            ldot = fmaf(qv.x * inv_q * (1.0f + nqw.x), kv.x * inv_k * (1.0f + nkw.x), ldot);
            ldot = fmaf(qv.y * inv_q * (1.0f + nqw.y), kv.y * inv_k * (1.0f + nkw.y), ldot);
            ldot = fmaf(qv.z * inv_q * (1.0f + nqw.z), kv.z * inv_k * (1.0f + nkw.z), ldot);
            ldot = fmaf(qv.w * inv_q * (1.0f + nqw.w), kv.w * inv_k * (1.0f + nkw.w), ldot);
        }
    } else {
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            float nkw = norm_key_w ? (1.0f + __half2float(norm_key_w[base + d])) : 1.0f;
            float nqw = norm_query_w ? (1.0f + __half2float(norm_query_w[base + d])) : 1.0f;
            float kn = __half2float(key_f16[k_base + d]) * inv_k * nkw;
            float qn = streams_f32[s_base + d] * inv_q * nqw;
            ldot = fmaf(qn, kn, ldot);
        }
    }
    float dot = gr_block_sum(ldot, sh_warps, num_warps);
    float g = dot * gate_scale;
    float ag = fmaxf(fabsf(g), 1e-6f);
    float ss = (g > 0.0f) ? sqrtf(ag) : ((g < 0.0f) ? -sqrtf(ag) : 0.0f);
    float sig = ple_sigmoid_f(ss);

    float lsq_c = 0.0f;
    if (vec4_ok) {
        float4* s4 = reinterpret_cast<float4*>(streams_f32 + s_base);
        const half* vp = val_f16 + v_base;
        for (int d4 = tid; d4 < vec_dim; d4 += blockDim.x) {
            float4 vv = load_half4_as_float4(vp + (d4 << 2));
            float4 gv = make_float4(sig * vv.x, sig * vv.y, sig * vv.z, sig * vv.w);
            float4 sv = s4[d4];
            sv.x += gv.x;
            sv.y += gv.y;
            sv.z += gv.z;
            sv.w += gv.w;
            s4[d4] = sv;
            lsq_c = fmaf(gv.x, gv.x, fmaf(gv.y, gv.y, fmaf(gv.z, gv.z, fmaf(gv.w, gv.w, lsq_c))));
        }
    } else {
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            float gv = sig * __half2float(val_f16[v_base + d]);
            streams_f32[s_base + d] += gv;
            lsq_c = fmaf(gv, gv, lsq_c);
        }
    }
    float inv_c = rsqrtf(gr_block_sum(lsq_c, sh_warps, num_warps) / (float)hidden_dim + eps);

    if (vec4_ok) {
        float4* gn4 = reinterpret_cast<float4*>(gn_buf + s_base);
        const half* vp = val_f16 + v_base;
        const half* ncp = norm_conv_w ? (norm_conv_w + base) : nullptr;
        float scale = sig * inv_c;
        for (int d4 = tid; d4 < vec_dim; d4 += blockDim.x) {
            float4 vv = load_half4_as_float4(vp + (d4 << 2));
            float4 ncw = ncp ? load_half4_as_float4(ncp + (d4 << 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 gn;
            gn.x = vv.x * scale * (1.0f + ncw.x);
            gn.y = vv.y * scale * (1.0f + ncw.y);
            gn.z = vv.z * scale * (1.0f + ncw.z);
            gn.w = vv.w * scale * (1.0f + ncw.w);
            gn4[d4] = gn;
        }
    } else {
        float scale = sig * inv_c;
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            float ncw = norm_conv_w ? (1.0f + __half2float(norm_conv_w[base + d])) : 1.0f;
            gn_buf[s_base + d] = __half2float(val_f16[v_base + d]) * scale * ncw;
        }
    }
    __syncthreads();
    gr_pdl_trigger();
}

__global__ __launch_bounds__(256, 4) void ple_conv1d_parallel_kernel(
    float* __restrict__ streams_f32,
    const float* __restrict__ gn_buf,
    const half* __restrict__ conv1d_w,
    float* __restrict__ conv_state,
    const int32_t* __restrict__ d_slots,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t conv_k,
    int32_t dilation,
    int32_t max_slots,
    const PleInjectSlotState* __restrict__ slot_state)
{
    es_internal::es_pdl_wait();
    int h = (int)blockIdx.x;
    int r = (int)blockIdx.y;
    if (h >= hc_mult || r >= rows) return;

    int tid = (int)threadIdx.x;
    int hc_hidden = hc_mult * hidden_dim;
    int base = h * hidden_dim;
    int win = (conv_k - 1) * dilation;
    int64_t s_base = (int64_t)r * hc_hidden + base;
    const bool vec4_ok = ((hidden_dim & 3) == 0) &&
                         ((((uintptr_t)streams_f32) & 15) == 0) &&
                         ((((uintptr_t)gn_buf) & 15) == 0) &&
                         ((((uintptr_t)conv_state) & 15) == 0);
    const int vec_dim = hidden_dim >> 2;

    gr_pdl_wait();

    int mode = slot_state->slot_mode;
    if (mode == 2) {
        gr_pdl_trigger();
        return;
    }

    if (mode == 0) {
        if (r > 0 && r < win) {
            gr_pdl_trigger();
            return;
        }
        int slot = slot_state->slot0;
        if (slot < 0 || slot >= max_slots) {
            gr_pdl_trigger();
            return;
        }
        int64_t slot_st_base = (int64_t)slot * win * hc_hidden + base;

        if (vec4_ok && conv_k == 4 && dilation == 1 && rows >= 3 && ((((uintptr_t)conv1d_w) & 15) == 0)) {
            const half* cw_base = conv1d_w + (int64_t)base * 4;
            const int hc_vec = hc_hidden >> 2;
            int rr_start = (r == 0) ? 0 : r;
            int rr_end = (r == 0) ? 3 : (r + 1);
            #pragma unroll 1
            for (int rr = rr_start; rr < rr_end; ++rr) {
                const float4* gn_b = reinterpret_cast<const float4*>(gn_buf + base);
                const float4* st_b = reinterpret_cast<const float4*>(conv_state + slot_st_base);
                const float4* t0 = (rr >= 3) ? (gn_b + (int64_t)(rr - 3) * hc_vec) : (st_b + (int64_t)rr * hc_vec);
                const float4* t1 = (rr >= 2) ? (gn_b + (int64_t)(rr - 2) * hc_vec) : (st_b + (int64_t)(rr + 1) * hc_vec);
                const float4* t2 = (rr >= 1) ? (gn_b + (int64_t)(rr - 1) * hc_vec) : (st_b + (int64_t)2 * hc_vec);
                const float4* t3 = gn_b + (int64_t)rr * hc_vec;
                float4* sr = reinterpret_cast<float4*>(streams_f32 + (int64_t)rr * hc_hidden + base);
                #pragma unroll 1
                for (int d4 = tid; d4 < vec_dim; d4 += blockDim.x) {
                    float4 h0 = t0[d4];
                    float4 h1 = t1[d4];
                    float4 h2 = t2[d4];
                    float4 h3 = t3[d4];
                    const half* wp = cw_base + (int64_t)d4 * 16;
                    float4 w0 = load_half4_as_float4(wp);
                    float cs0 = fmaf(h0.x, w0.x, fmaf(h1.x, w0.y, fmaf(h2.x, w0.z, h3.x * w0.w)));
                    w0 = load_half4_as_float4(wp + 4);
                    float cs1 = fmaf(h0.y, w0.x, fmaf(h1.y, w0.y, fmaf(h2.y, w0.z, h3.y * w0.w)));
                    w0 = load_half4_as_float4(wp + 8);
                    float cs2 = fmaf(h0.z, w0.x, fmaf(h1.z, w0.y, fmaf(h2.z, w0.z, h3.z * w0.w)));
                    w0 = load_half4_as_float4(wp + 12);
                    float cs3 = fmaf(h0.w, w0.x, fmaf(h1.w, w0.y, fmaf(h2.w, w0.z, h3.w * w0.w)));
                    float4 sv = sr[d4];
                    sv.x += ple_silu_f(cs0);
                    sv.y += ple_silu_f(cs1);
                    sv.z += ple_silu_f(cs2);
                    sv.w += ple_silu_f(cs3);
                    sr[d4] = sv;
                }
            }
            if (blockIdx.y == 0) {
                int64_t st_off = (int64_t)slot_state->slot0 * win * hc_hidden + base;
                const float4* gn_tail = reinterpret_cast<const float4*>(gn_buf + (int64_t)(rows - 3) * hc_hidden + base);
                float4* st_b = reinterpret_cast<float4*>(conv_state + st_off);
                #pragma unroll 1
                for (int d4 = tid; d4 < vec_dim; d4 += blockDim.x) {
                    st_b[d4] = gn_tail[d4];
                    st_b[hc_vec + d4] = gn_tail[hc_vec + d4];
                    st_b[(hc_vec << 1) + d4] = gn_tail[(hc_vec << 1) + d4];
                }
            }
        } else {
            int rr_start = (r == 0) ? 0 : r;
            int rr_end = (r == 0) ? ((win < rows) ? win : rows) : (r + 1);
            #pragma unroll 1
            for (int rr = rr_start; rr < rr_end; ++rr) {
                for (int d = tid; d < hidden_dim; d += blockDim.x) {
                    int c = base + d;
                    float conv_sum = 0.0f;
                    for (int tap = 0; tap < conv_k; ++tap) {
                        int t = rr - (conv_k - 1 - tap) * dilation;
                        float hv = 0.0f;
                        if (t >= 0) {
                            hv = gn_buf[(int64_t)t * hc_hidden + base + d];
                        } else {
                            int hist_t = win + t;
                            if (hist_t >= 0 && hist_t < win) {
                                hv = conv_state[slot_st_base + (int64_t)hist_t * hc_hidden + d];
                            }
                        }
                        conv_sum = fmaf(hv, __half2float(conv1d_w[(int64_t)c * conv_k + tap]), conv_sum);
                    }
                    streams_f32[(int64_t)rr * hc_hidden + base + d] += ple_silu_f(conv_sum);
                }
            }
            if (r == 0) {
                for (int d = tid; d < hidden_dim; d += blockDim.x) {
                    for (int t = 0; t < win; ++t) {
                        int src = rows + t;
                        float v = (src < win)
                            ? conv_state[slot_st_base + (int64_t)src * hc_hidden + d]
                            : gn_buf[(int64_t)(src - win) * hc_hidden + base + d];
                        conv_state[slot_st_base + (int64_t)t * hc_hidden + d] = v;
                    }
                }
            }
        }
    } else {
        // mode == 1: all rows have pairwise-distinct slots, safe to update per-slot state in parallel.
        int slot = d_slots ? d_slots[r] : 0;
        if (slot < 0 || slot >= max_slots) {
            gr_pdl_trigger();
            return;
        }
        int64_t slot_st_base = (int64_t)slot * win * hc_hidden + base;
        if (vec4_ok && conv_k == 4 && ((((uintptr_t)conv1d_w) & 15) == 0)) {
            float4* st4 = reinterpret_cast<float4*>(conv_state + slot_st_base);
            const float4* gn4p = reinterpret_cast<const float4*>(gn_buf + s_base);
            float4* s4 = reinterpret_cast<float4*>(streams_f32 + s_base);
            const half* cw_base = conv1d_w + (int64_t)base * 4;
            const int hc_vec = hc_hidden >> 2;
            const int hist_t0 = win - 3 * dilation;
            const int hist_t1 = win - 2 * dilation;
            const int hist_t2 = win - 1 * dilation;
            const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll 1
            for (int d4 = tid; d4 < vec_dim; d4 += blockDim.x) {
                float4 gn4 = gn4p[d4];
                float4 h0 = (hist_t0 >= 0 && hist_t0 < win) ? st4[hist_t0 * hc_vec + d4] : zero4;
                float4 h1 = (hist_t1 >= 0 && hist_t1 < win) ? st4[hist_t1 * hc_vec + d4] : zero4;
                float4 h2 = (hist_t2 >= 0 && hist_t2 < win) ? st4[hist_t2 * hc_vec + d4] : zero4;
                if (win == 3 && dilation == 1) {
                    st4[d4] = h1;
                    st4[hc_vec + d4] = h2;
                    st4[(hc_vec << 1) + d4] = gn4;
                } else {
                    for (int t = 0; t < win - 1; ++t) {
                        st4[(int64_t)t * hc_vec + d4] = st4[(int64_t)(t + 1) * hc_vec + d4];
                    }
                    st4[(int64_t)(win - 1) * hc_vec + d4] = gn4;
                }
                const half* wp = cw_base + (int64_t)d4 * 16;
                float4 w0 = load_half4_as_float4(wp);
                float cs0 = fmaf(h0.x, w0.x, fmaf(h1.x, w0.y, fmaf(h2.x, w0.z, gn4.x * w0.w)));
                w0 = load_half4_as_float4(wp + 4);
                float cs1 = fmaf(h0.y, w0.x, fmaf(h1.y, w0.y, fmaf(h2.y, w0.z, gn4.y * w0.w)));
                w0 = load_half4_as_float4(wp + 8);
                float cs2 = fmaf(h0.z, w0.x, fmaf(h1.z, w0.y, fmaf(h2.z, w0.z, gn4.z * w0.w)));
                w0 = load_half4_as_float4(wp + 12);
                float cs3 = fmaf(h0.w, w0.x, fmaf(h1.w, w0.y, fmaf(h2.w, w0.z, gn4.w * w0.w)));
                float4 sv = s4[d4];
                sv.x += ple_silu_f(cs0);
                sv.y += ple_silu_f(cs1);
                sv.z += ple_silu_f(cs2);
                sv.w += ple_silu_f(cs3);
                s4[d4] = sv;
            }
        } else {
            for (int d = tid; d < hidden_dim; d += blockDim.x) {
                float gn = gn_buf[s_base + d];
                int c = base + d;
                float conv_sum = gn * __half2float(conv1d_w[(int64_t)c * conv_k + (conv_k - 1)]);
                for (int tap = 0; tap < conv_k - 1; ++tap) {
                    int hist_t = win - (conv_k - 1 - tap) * dilation;
                    if (hist_t >= 0 && hist_t < win) {
                        float hv = conv_state[slot_st_base + (int64_t)hist_t * hc_hidden + d];
                        conv_sum = fmaf(hv, __half2float(conv1d_w[(int64_t)c * conv_k + tap]), conv_sum);
                    }
                }
                for (int t = 0; t < win - 1; ++t) {
                    conv_state[slot_st_base + (int64_t)t * hc_hidden + d] =
                        conv_state[slot_st_base + (int64_t)(t + 1) * hc_hidden + d];
                }
                conv_state[slot_st_base + (int64_t)(win - 1) * hc_hidden + d] = gn;
                streams_f32[s_base + d] += ple_silu_f(conv_sum);
            }
        }
    }
    __syncthreads();
    gr_pdl_trigger();
}

__global__ __launch_bounds__(256, 3) void ple_update_conv_state_kernel(
    float* __restrict__ streams_f32,
    const float* __restrict__ gn_buf,
    const half* __restrict__ conv1d_w,
    float* __restrict__ conv_state,
    const int32_t* __restrict__ d_slots,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t conv_k,
    int32_t dilation,
    int32_t max_slots,
    const PleInjectSlotState* __restrict__ slot_state)
{
    es_internal::es_pdl_wait();
    int h = (int)blockIdx.x;
    if (h >= hc_mult) return;

    int tid = (int)threadIdx.x;
    int hc_hidden = hc_mult * hidden_dim;
    int base = h * hidden_dim;
    int win = (conv_k - 1) * dilation;

    gr_pdl_wait();

    int mode = slot_state->slot_mode;
    if (mode != 2) {
        gr_pdl_trigger();
        return;
    }

    // mode == 2: mixed-slot serial fallback.
    for (int r = 0; r < rows; ++r) {
        int slot = d_slots ? d_slots[r] : 0;
        if (slot < 0 || slot >= max_slots) continue;
        int64_t s_base = (int64_t)r * hc_hidden + base;
        int64_t slot_st_base = (int64_t)slot * win * hc_hidden + base;
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            float gn = gn_buf[s_base + d];
            int c = base + d;
            float conv_sum = gn * __half2float(conv1d_w[(int64_t)c * conv_k + (conv_k - 1)]);
            for (int tap = 0; tap < conv_k - 1; ++tap) {
                int hist_t = win - (conv_k - 1 - tap) * dilation;
                if (hist_t >= 0 && hist_t < win) {
                    float hv = conv_state[slot_st_base + (int64_t)hist_t * hc_hidden + d];
                    conv_sum = fmaf(hv, __half2float(conv1d_w[(int64_t)c * conv_k + tap]), conv_sum);
                }
            }
            for (int t = 0; t < win - 1; ++t) {
                conv_state[slot_st_base + (int64_t)t * hc_hidden + d] =
                    conv_state[slot_st_base + (int64_t)(t + 1) * hc_hidden + d];
            }
            conv_state[slot_st_base + (int64_t)(win - 1) * hc_hidden + d] = gn;
            streams_f32[s_base + d] += ple_silu_f(conv_sum);
        }
        __syncthreads();
    }
    gr_pdl_trigger();
}

}  // namespace

extern "C" {

static es_status_t es_ple_inject_impl(
    float* streams_f32, const void* key_f16, const void* val_f16,
    const void* norm_key_w, const void* norm_query_w, const void* norm_conv_w,
    const void* conv1d_w, float* conv_state, const int32_t* d_slots, int32_t fixed_slot,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult,
    int32_t conv_k, int32_t dilation, int32_t max_slots, float eps,
    es_stream_t stream)
{
    if (!streams_f32 || !key_f16 || !val_f16 || hidden_dim <= 0 || hc_mult <= 0 || max_slots <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    int threads = 256;
    if (hidden_dim < threads) {
        threads = ((hidden_dim + 31) / 32) * 32;
    }
    int win = (conv_k > 1 && dilation > 0) ? (conv_k - 1) * dilation : 0;
    bool has_conv_state_dep = (conv1d_w != nullptr && conv_k > 0 && conv_state != nullptr && win > 0);
    cudaStream_t cu_stream = (cudaStream_t)stream;

    if (has_conv_state_dep && rows < 8 &&
        conv_k == 4 && (dilation == 1 || dilation == 3) &&
        ((hidden_dim & 3) == 0) && ((hidden_dim >> 2) <= 1024) &&
        ((((uintptr_t)streams_f32) & 15) == 0) &&
        ((((uintptr_t)conv_state) & 15) == 0) &&
        ((((uintptr_t)key_f16) & 7) == 0) &&
        ((((uintptr_t)val_f16) & 7) == 0) &&
        ((((uintptr_t)conv1d_w) & 15) == 0) &&
        (!norm_key_w || (((uintptr_t)norm_key_w) & 7) == 0) &&
        (!norm_query_w || (((uintptr_t)norm_query_w) & 7) == 0) &&
        (!norm_conv_w || (((uintptr_t)norm_conv_w) & 7) == 0)) {
        int vec_dim = hidden_dim >> 2;
        int small_threads = (vec_dim > 512)
            ? (((vec_dim + 1) / 2 + 31) / 32 * 32)
            : ((vec_dim + 31) / 32 * 32);
        if (small_threads > 512) small_threads = 512;
        if (small_threads < 32) small_threads = 32;
        unsigned grid_y = (d_slots != nullptr && fixed_slot < 0 && rows > 1) ? (unsigned)rows : 1u;
        dim3 small_grid((unsigned)hc_mult, grid_y, 1u);
        cudaError_t err = (dilation == 1)
            ? launch_kernel_pdl(
                  ple_inject_small_conv4_f32_kernel<1>, small_grid, dim3((unsigned)small_threads), 0, cu_stream,
                  streams_f32, (const half*)key_f16, (const half*)val_f16,
                  (const half*)norm_key_w, (const half*)norm_query_w, (const half*)norm_conv_w,
                  (const half*)conv1d_w, conv_state, d_slots, fixed_slot,
                  rows, hidden_dim, hc_mult, max_slots, eps)
            : launch_kernel_pdl(
                  ple_inject_small_conv4_f32_kernel<3>, small_grid, dim3((unsigned)small_threads), 0, cu_stream,
                  streams_f32, (const half*)key_f16, (const half*)val_f16,
                  (const half*)norm_key_w, (const half*)norm_query_w, (const half*)norm_conv_w,
                  (const half*)conv1d_w, conv_state, d_slots, fixed_slot,
                  rows, hidden_dim, hc_mult, max_slots, eps);
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    if (has_conv_state_dep && rows >= 8) {
        size_t gn_elems = (size_t)rows * (size_t)hc_mult * (size_t)hidden_dim;
        PleInjectSlotState* slot_state = get_ple_slot_state(cu_stream);
        float* gn_buf = slot_state ? get_ple_inject_gn_buf(gn_elems, cu_stream) : nullptr;
        if (slot_state && gn_buf) {
            dim3 par_grid((unsigned)hc_mult, (unsigned)rows, 1u);
            if (launch_kernel_pdl(
                    ple_inject_gate_gn_kernel, par_grid, dim3((unsigned)threads), 0, cu_stream,
                    streams_f32, (const half*)key_f16, (const half*)val_f16,
                    (const half*)norm_key_w, (const half*)norm_query_w, (const half*)norm_conv_w,
                    gn_buf, d_slots, fixed_slot, rows, hidden_dim, hc_mult, max_slots, eps, slot_state) != cudaSuccess) {
                return ES_ERR_CUDA;
            }

            if (launch_kernel_pdl(
                    ple_conv1d_parallel_kernel, par_grid, dim3((unsigned)threads), 0, cu_stream,
                    streams_f32, gn_buf, (const half*)conv1d_w, conv_state, d_slots,
                    rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, slot_state) != cudaSuccess) {
                return ES_ERR_CUDA;
            }

            if (fixed_slot >= 0 || d_slots == nullptr) {
                return ES_OK;
            }

            dim3 upd_grid((unsigned)hc_mult, 1u, 1u);
            return launch_kernel_pdl(
                       ple_update_conv_state_kernel, upd_grid, dim3((unsigned)threads), 0, cu_stream,
                       streams_f32, gn_buf, (const half*)conv1d_w, conv_state, d_slots,
                       rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, slot_state) == cudaSuccess
                       ? ES_OK : ES_ERR_CUDA;
        }
    }

    dim3 grid((unsigned)hc_mult, has_conv_state_dep ? 1u : (unsigned)rows, 1u);
    return launch_kernel_pdl(
               ple_inject_f32_kernel, grid, dim3((unsigned)threads), 0, cu_stream,
               streams_f32, (const half*)key_f16, (const half*)val_f16,
               (const half*)norm_key_w, (const half*)norm_query_w, (const half*)norm_conv_w,
               (const half*)conv1d_w, conv_state, d_slots, fixed_slot,
               rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps) == cudaSuccess
               ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_ple_inject_f32(
    float* streams_f32, const void* key_f16, const void* val_f16,
    const void* norm_key_w, const void* norm_query_w, const void* norm_conv_w,
    const void* conv1d_w, float* conv_state, const int32_t* d_slots,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult,
    int32_t conv_k, int32_t dilation, int32_t max_slots, float eps,
    es_stream_t stream)
{
    return es_ple_inject_impl(
        streams_f32, key_f16, val_f16, norm_key_w, norm_query_w, norm_conv_w,
        conv1d_w, conv_state, d_slots, -1,
        rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, stream);
}

es_status_t es_ple_inject_slot_f32(
    float* streams_f32, const void* key_f16, const void* val_f16,
    const void* norm_key_w, const void* norm_query_w, const void* norm_conv_w,
    const void* conv1d_w, float* conv_state, int32_t slot,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult,
    int32_t conv_k, int32_t dilation, int32_t max_slots, float eps,
    es_stream_t stream)
{
    if (max_slots <= 0 || slot < 0 || slot >= max_slots) {
        return ES_ERR_INVALID_ARG;
    }
    return es_ple_inject_impl(
        streams_f32, key_f16, val_f16, norm_key_w, norm_query_w, norm_conv_w,
        conv1d_w, conv_state, nullptr, slot,
        rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, stream);
}

}  // extern "C"
