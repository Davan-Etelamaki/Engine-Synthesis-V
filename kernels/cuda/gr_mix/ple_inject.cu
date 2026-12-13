#include "gr_mix_common.cuh"

namespace {

static __device__ int g_ple_slot_mode = 0;
static __device__ int g_ple_slot0 = 0;

constexpr int32_t kPleStaticMaxRows = 16;
constexpr int32_t kPleStaticMaxHc = 4;
constexpr int32_t kPleStaticMaxHidden = 2560;
constexpr size_t kPleStaticGnElems =
    (size_t)kPleStaticMaxRows * (size_t)kPleStaticMaxHc * (size_t)kPleStaticMaxHidden;
__device__ alignas(16) float g_ple_gn_static[kPleStaticGnElems];

static float* ple_get_static_gn_buf() {
    static float* ptr = []() -> float* {
        void* p = nullptr;
        if (cudaGetSymbolAddress(&p, g_ple_gn_static) == cudaSuccess) {
            return reinterpret_cast<float*>(p);
        }
        return nullptr;
    }();
    return ptr;
}

__device__ __forceinline__ void ple_load_half8_ldg(const half* p, float4& lo, float4& hi) {
    uint4 raw = __ldg(reinterpret_cast<const uint4*>(p));
    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
    float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
    float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
    lo = make_float4(f0.x, f0.y, f1.x, f1.y);
    hi = make_float4(f2.x, f2.y, f3.x, f3.y);
}

__device__ __forceinline__ void ple_unpack_u4_to_f4x2(uint4 raw, float4& lo, float4& hi) {
    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
    float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
    float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
    lo = make_float4(f0.x, f0.y, f1.x, f1.y);
    hi = make_float4(f2.x, f2.y, f3.x, f3.y);
}

template <int NUM_WARPS>
__device__ __forceinline__ float ple_block_sum_1sync(float val, float* sh_warps) {
    val = gr_warp_sum(val);
    if ((threadIdx.x & 31) == 0) sh_warps[threadIdx.x >> 5] = val;
    __syncthreads();
    float t = 0.0f;
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) t += sh_warps[w];
    return t;
}

template <int NUM_WARPS>
__device__ __forceinline__ void ple_block_sum2_1sync(
    float v0, float v1, float* sh0, float* sh1, float& out0, float& out1)
{
    v0 = gr_warp_sum(v0);
    v1 = gr_warp_sum(v1);
    if ((threadIdx.x & 31) == 0) {
        int wid = threadIdx.x >> 5;
        sh0[wid] = v0;
        sh1[wid] = v1;
    }
    __syncthreads();
    float t0 = 0.0f, t1 = 0.0f;
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) {
        t0 += sh0[w];
        t1 += sh1[w];
    }
    out0 = t0;
    out1 = t1;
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
    __shared__ float sh_warps[32];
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
    float gate_scale = rsqrtf((float)hidden_dim);
    gr_pdl_wait();

    const bool vec4_ok = ((hidden_dim & 3) == 0) &&
                         ((((uintptr_t)streams_f32) & 15) == 0) &&
                         ((((uintptr_t)key_f16) & 7) == 0) &&
                         ((((uintptr_t)val_f16) & 7) == 0) &&
                         (!norm_key_w || (((uintptr_t)norm_key_w) & 7) == 0) &&
                         (!norm_query_w || (((uintptr_t)norm_query_w) & 7) == 0) &&
                         (!norm_conv_w || (((uintptr_t)norm_conv_w) & 7) == 0);
    const int vec_dim = hidden_dim >> 2;
    const bool reg_cache_ok = vec4_ok && (vec_dim <= (int)blockDim.x * 3);

    for (int r = r_start; r < r_end; ++r) {
        int slot = 0;
        if (fixed_slot >= 0) {
            slot = fixed_slot;
        } else if (d_slots) {
            slot = d_slots[r];
        }
        if (slot < 0 || slot >= max_slots) slot = 0;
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
            float inv_k = rsqrtf(gr_block_sum(lsq_k, sh_warps, num_warps) / (float)hidden_dim + eps);
            float inv_q = rsqrtf(gr_block_sum(lsq_q, sh_warps, num_warps) / (float)hidden_dim + eps);

            float ldot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                int d4 = tid + i * (int)blockDim.x;
                if (d4 < vec_dim) {
                    float4 kv = reg_k[i];
                    float4 qv = reg_q[i];
                    float4 nkw = nkp ? load_half4_as_float4(nkp + (d4 << 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float4 nqw = nqp ? load_half4_as_float4(nqp + (d4 << 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    ldot = fmaf(qv.x * inv_q * (1.0f + nqw.x), kv.x * inv_k * (1.0f + nkw.x), ldot);
                    ldot = fmaf(qv.y * inv_q * (1.0f + nqw.y), kv.y * inv_k * (1.0f + nkw.y), ldot);
                    ldot = fmaf(qv.z * inv_q * (1.0f + nqw.z), kv.z * inv_k * (1.0f + nkw.z), ldot);
                    ldot = fmaf(qv.w * inv_q * (1.0f + nqw.w), kv.w * inv_k * (1.0f + nkw.w), ldot);
                }
            }
            float dot = gr_block_sum(ldot, sh_warps, num_warps);
            float g = dot * gate_scale;
            float ag = fmaxf(fabsf(g), 1e-6f);
            float ss = (g > 0.0f) ? sqrtf(ag) : ((g < 0.0f) ? -sqrtf(ag) : 0.0f);
            float sig = 1.0f / (1.0f + expf(-ss));

            float4 reg_v[3];
            float lsq_c = 0.0f;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                int d4 = tid + i * (int)blockDim.x;
                if (d4 < vec_dim) {
                    float4 vv = load_half4_as_float4(vp + (d4 << 2));
                    reg_v[i] = vv;
                    float4 gv = make_float4(sig * vv.x, sig * vv.y, sig * vv.z, sig * vv.w);
                    reg_q[i].x += gv.x;
                    reg_q[i].y += gv.y;
                    reg_q[i].z += gv.z;
                    reg_q[i].w += gv.w;
                    lsq_c = fmaf(gv.x, gv.x, fmaf(gv.y, gv.y, fmaf(gv.z, gv.z, fmaf(gv.w, gv.w, lsq_c))));
                }
            }
            float inv_c = rsqrtf(gr_block_sum(lsq_c, sh_warps, num_warps) / (float)hidden_dim + eps);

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
                            reg_q[i].x += c0 / (1.0f + expf(-c0));
                            reg_q[i].y += c1 / (1.0f + expf(-c1));
                            reg_q[i].z += c2 / (1.0f + expf(-c2));
                            reg_q[i].w += c3 / (1.0f + expf(-c3));
                            s4[d4] = reg_q[i];
                        }
                    }
                } else {
                    int64_t slot_st_base = (int64_t)slot * win * hc_hidden + base;
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        int d4 = tid + i * (int)blockDim.x;
                        if (d4 < vec_dim) {
                            float4 vv = reg_v[i];
                            float4 ncw = ncp ? load_half4_as_float4(ncp + (d4 << 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            float gnv[4] = {
                                vv.x * scale * (1.0f + ncw.x),
                                vv.y * scale * (1.0f + ncw.y),
                                vv.z * scale * (1.0f + ncw.z),
                                vv.w * scale * (1.0f + ncw.w)
                            };
                            float silu_v[4];
                            for (int lane4 = 0; lane4 < 4; ++lane4) {
                                int d = (d4 << 2) + lane4;
                                int c = base + d;
                                float gn = gnv[lane4];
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
                                silu_v[lane4] = conv_sum / (1.0f + expf(-conv_sum));
                            }
                            reg_q[i].x += silu_v[0];
                            reg_q[i].y += silu_v[1];
                            reg_q[i].z += silu_v[2];
                            reg_q[i].w += silu_v[3];
                            s4[d4] = reg_q[i];
                        }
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
        float sig = 1.0f / (1.0f + expf(-ss));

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
                    sv.x += c0 / (1.0f + expf(-c0));
                    sv.y += c1 / (1.0f + expf(-c1));
                    sv.z += c2 / (1.0f + expf(-c2));
                    sv.w += c3 / (1.0f + expf(-c3));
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
                    float silu_c = conv_sum / (1.0f + expf(-conv_sum));
                    streams_f32[s_base + d] += silu_c;
                }
            }
        }
        __syncthreads();
    }
    gr_pdl_trigger();
}

template <int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, 2) void ple_inject_gate_gn_kernel(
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
    float eps)
{
    constexpr int NUM_WARPS = BLOCK_THREADS >> 5;
    __shared__ float sh_warps_a[NUM_WARPS];
    __shared__ float sh_warps_b[NUM_WARPS];
    __shared__ float sh_warps_c[NUM_WARPS];
    int h = (int)blockIdx.x;
    int r = (int)blockIdx.y;
    if (h >= hc_mult || r >= rows) return;

    int tid = (int)threadIdx.x;
    int hc_hidden = hc_mult * hidden_dim;
    int base = h * hidden_dim;
    int64_t s_base = (int64_t)r * hc_hidden + base;
    int64_t k_base = (int64_t)r * hc_hidden + base;
    int64_t v_base = (int64_t)r * hidden_dim;
    float gate_scale = rsqrtf((float)hidden_dim);

    const bool vec8_ok = ((hidden_dim & 7) == 0) &&
                         ((hidden_dim >> 3) <= BLOCK_THREADS) &&
                         ((((uintptr_t)streams_f32) & 15) == 0) &&
                         ((((uintptr_t)gn_buf) & 15) == 0) &&
                         ((((uintptr_t)key_f16) & 15) == 0) &&
                         ((((uintptr_t)val_f16) & 15) == 0) &&
                         (!norm_key_w || (((uintptr_t)norm_key_w) & 15) == 0) &&
                         (!norm_query_w || (((uintptr_t)norm_query_w) & 15) == 0) &&
                         (!norm_conv_w || (((uintptr_t)norm_conv_w) & 15) == 0);
    const int vec8_dim = hidden_dim >> 3;

    // Preload read-only norm weights before PDL wait to overlap with preceding projection tail.
    uint4 pre_nkw = make_uint4(0u, 0u, 0u, 0u);
    uint4 pre_nqw = make_uint4(0u, 0u, 0u, 0u);
    uint4 pre_ncw = make_uint4(0u, 0u, 0u, 0u);
    if (vec8_ok && tid < vec8_dim) {
        if (norm_key_w) pre_nkw = __ldg(reinterpret_cast<const uint4*>(norm_key_w + base) + tid);
        if (norm_query_w) pre_nqw = __ldg(reinterpret_cast<const uint4*>(norm_query_w + base) + tid);
        if (norm_conv_w) pre_ncw = __ldg(reinterpret_cast<const uint4*>(norm_conv_w + base) + tid);
    }

    gr_pdl_wait();

    // Classify slot layout across all rows: 0 = single slot, 1 = pairwise distinct, 2 = mixed.
    if (h == 0 && r == 0 && tid == 0) {
        int s0 = (fixed_slot >= 0) ? fixed_slot : (d_slots ? d_slots[0] : 0);
        if (s0 < 0 || s0 >= max_slots) s0 = 0;
        g_ple_slot0 = s0;
        int mode = 0;
        if (fixed_slot < 0 && d_slots != nullptr && rows > 1) {
            bool all_equal = true;
            for (int i = 1; i < rows; ++i) {
                int si = d_slots[i];
                if (si < 0 || si >= max_slots) si = 0;
                if (si != s0) {
                    all_equal = false;
                    break;
                }
            }
            if (!all_equal) {
                bool distinct = (rows <= max_slots);
                if (distinct) {
                    for (int i = 0; i < rows && distinct; ++i) {
                        int si = d_slots[i];
                        if (si < 0 || si >= max_slots) si = 0;
                        for (int j = i + 1; j < rows; ++j) {
                            int sj = d_slots[j];
                            if (sj < 0 || sj >= max_slots) sj = 0;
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
        g_ple_slot_mode = mode;
    }

    if (vec8_ok) {
        float4* s4 = reinterpret_cast<float4*>(streams_f32 + s_base);
        float4* gn4 = reinterpret_cast<float4*>(gn_buf + s_base);
        const half* kp = key_f16 + k_base;
        const half* vp = val_f16 + v_base;

        float4 k0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 k1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 q0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 q1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float lsq_k = 0.0f, lsq_q = 0.0f;
        const bool active = (tid < vec8_dim);
        if (active) {
            ple_load_half8_ldg(kp + (tid << 3), k0, k1);
            q0 = s4[tid << 1];
            q1 = s4[(tid << 1) + 1];
            lsq_k = fmaf(k0.x, k0.x, fmaf(k0.y, k0.y, fmaf(k0.z, k0.z, fmaf(k0.w, k0.w,
                    fmaf(k1.x, k1.x, fmaf(k1.y, k1.y, fmaf(k1.z, k1.z, k1.w * k1.w)))))));
            lsq_q = fmaf(q0.x, q0.x, fmaf(q0.y, q0.y, fmaf(q0.z, q0.z, fmaf(q0.w, q0.w,
                    fmaf(q1.x, q1.x, fmaf(q1.y, q1.y, fmaf(q1.z, q1.z, q1.w * q1.w)))))));
        }
        float sum_k = 0.0f, sum_q = 0.0f;
        ple_block_sum2_1sync<NUM_WARPS>(lsq_k, lsq_q, sh_warps_a, sh_warps_b, sum_k, sum_q);
        float inv_k = rsqrtf(sum_k / (float)hidden_dim + eps);
        float inv_q = rsqrtf(sum_q / (float)hidden_dim + eps);

        float ldot = 0.0f;
        if (active) {
            float4 nkw0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), nkw1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 nqw0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), nqw1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (norm_key_w) ple_unpack_u4_to_f4x2(pre_nkw, nkw0, nkw1);
            if (norm_query_w) ple_unpack_u4_to_f4x2(pre_nqw, nqw0, nqw1);
            ldot = fmaf(q0.x * inv_q * (1.0f + nqw0.x), k0.x * inv_k * (1.0f + nkw0.x), ldot);
            ldot = fmaf(q0.y * inv_q * (1.0f + nqw0.y), k0.y * inv_k * (1.0f + nkw0.y), ldot);
            ldot = fmaf(q0.z * inv_q * (1.0f + nqw0.z), k0.z * inv_k * (1.0f + nkw0.z), ldot);
            ldot = fmaf(q0.w * inv_q * (1.0f + nqw0.w), k0.w * inv_k * (1.0f + nkw0.w), ldot);
            ldot = fmaf(q1.x * inv_q * (1.0f + nqw1.x), k1.x * inv_k * (1.0f + nkw1.x), ldot);
            ldot = fmaf(q1.y * inv_q * (1.0f + nqw1.y), k1.y * inv_k * (1.0f + nkw1.y), ldot);
            ldot = fmaf(q1.z * inv_q * (1.0f + nqw1.z), k1.z * inv_k * (1.0f + nkw1.z), ldot);
            ldot = fmaf(q1.w * inv_q * (1.0f + nqw1.w), k1.w * inv_k * (1.0f + nkw1.w), ldot);
        }
        float dot = ple_block_sum_1sync<NUM_WARPS>(ldot, sh_warps_c);
        float g = dot * gate_scale;
        float ag = fmaxf(fabsf(g), 1e-6f);
        float ss = (g > 0.0f) ? sqrtf(ag) : ((g < 0.0f) ? -sqrtf(ag) : 0.0f);
        float sig = 1.0f / (1.0f + expf(-ss));

        float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float lsq_c = 0.0f;
        if (active) {
            ple_load_half8_ldg(vp + (tid << 3), v0, v1);
            float4 gv0 = make_float4(sig * v0.x, sig * v0.y, sig * v0.z, sig * v0.w);
            float4 gv1 = make_float4(sig * v1.x, sig * v1.y, sig * v1.z, sig * v1.w);
            q0.x += gv0.x; q0.y += gv0.y; q0.z += gv0.z; q0.w += gv0.w;
            q1.x += gv1.x; q1.y += gv1.y; q1.z += gv1.z; q1.w += gv1.w;
            s4[tid << 1] = q0;
            s4[(tid << 1) + 1] = q1;
            lsq_c = fmaf(gv0.x, gv0.x, fmaf(gv0.y, gv0.y, fmaf(gv0.z, gv0.z, fmaf(gv0.w, gv0.w,
                    fmaf(gv1.x, gv1.x, fmaf(gv1.y, gv1.y, fmaf(gv1.z, gv1.z, gv1.w * gv1.w)))))));
        }
        float inv_c = rsqrtf(ple_block_sum_1sync<NUM_WARPS>(lsq_c, sh_warps_a) / (float)hidden_dim + eps);

        if (active) {
            float scale = sig * inv_c;
            float4 ncw0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), ncw1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (norm_conv_w) ple_unpack_u4_to_f4x2(pre_ncw, ncw0, ncw1);
            gn4[tid << 1] = make_float4(
                v0.x * scale * (1.0f + ncw0.x), v0.y * scale * (1.0f + ncw0.y),
                v0.z * scale * (1.0f + ncw0.z), v0.w * scale * (1.0f + ncw0.w));
            gn4[(tid << 1) + 1] = make_float4(
                v1.x * scale * (1.0f + ncw1.x), v1.y * scale * (1.0f + ncw1.y),
                v1.z * scale * (1.0f + ncw1.z), v1.w * scale * (1.0f + ncw1.w));
        }
        gr_pdl_trigger();
        return;
    }

    const bool vec4_ok = ((hidden_dim & 3) == 0) &&
                         ((((uintptr_t)streams_f32) & 15) == 0) &&
                         ((((uintptr_t)gn_buf) & 15) == 0) &&
                         ((((uintptr_t)key_f16) & 7) == 0) &&
                         ((((uintptr_t)val_f16) & 7) == 0) &&
                         (!norm_key_w || (((uintptr_t)norm_key_w) & 7) == 0) &&
                         (!norm_query_w || (((uintptr_t)norm_query_w) & 7) == 0) &&
                         (!norm_conv_w || (((uintptr_t)norm_conv_w) & 7) == 0);
    const int vec_dim = hidden_dim >> 2;
    const bool reg_cache_ok = vec4_ok && (vec_dim <= BLOCK_THREADS * 3);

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
            int d4 = tid + i * BLOCK_THREADS;
            if (d4 < vec_dim) {
                float4 kv = load_half4_as_float4(kp + (d4 << 2));
                float4 qv = s4[d4];
                reg_k[i] = kv;
                reg_q[i] = qv;
                lsq_k = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, fmaf(kv.w, kv.w, lsq_k))));
                lsq_q = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, fmaf(qv.w, qv.w, lsq_q))));
            }
        }
        float sum_k = 0.0f, sum_q = 0.0f;
        ple_block_sum2_1sync<NUM_WARPS>(lsq_k, lsq_q, sh_warps_a, sh_warps_b, sum_k, sum_q);
        float inv_k = rsqrtf(sum_k / (float)hidden_dim + eps);
        float inv_q = rsqrtf(sum_q / (float)hidden_dim + eps);

        float ldot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            int d4 = tid + i * BLOCK_THREADS;
            if (d4 < vec_dim) {
                float4 kv = reg_k[i];
                float4 qv = reg_q[i];
                float4 nkw = nkp ? load_half4_as_float4(nkp + (d4 << 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 nqw = nqp ? load_half4_as_float4(nqp + (d4 << 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                ldot = fmaf(qv.x * inv_q * (1.0f + nqw.x), kv.x * inv_k * (1.0f + nkw.x), ldot);
                ldot = fmaf(qv.y * inv_q * (1.0f + nqw.y), kv.y * inv_k * (1.0f + nkw.y), ldot);
                ldot = fmaf(qv.z * inv_q * (1.0f + nqw.z), kv.z * inv_k * (1.0f + nkw.z), ldot);
                ldot = fmaf(qv.w * inv_q * (1.0f + nqw.w), kv.w * inv_k * (1.0f + nkw.w), ldot);
            }
        }
        float dot = ple_block_sum_1sync<NUM_WARPS>(ldot, sh_warps_c);
        float g = dot * gate_scale;
        float ag = fmaxf(fabsf(g), 1e-6f);
        float ss = (g > 0.0f) ? sqrtf(ag) : ((g < 0.0f) ? -sqrtf(ag) : 0.0f);
        float sig = 1.0f / (1.0f + expf(-ss));

        float4 reg_v[3];
        float lsq_c = 0.0f;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            int d4 = tid + i * BLOCK_THREADS;
            if (d4 < vec_dim) {
                float4 vv = load_half4_as_float4(vp + (d4 << 2));
                reg_v[i] = vv;
                float4 gv = make_float4(sig * vv.x, sig * vv.y, sig * vv.z, sig * vv.w);
                reg_q[i].x += gv.x;
                reg_q[i].y += gv.y;
                reg_q[i].z += gv.z;
                reg_q[i].w += gv.w;
                s4[d4] = reg_q[i];
                lsq_c = fmaf(gv.x, gv.x, fmaf(gv.y, gv.y, fmaf(gv.z, gv.z, fmaf(gv.w, gv.w, lsq_c))));
            }
        }
        float inv_c = rsqrtf(ple_block_sum_1sync<NUM_WARPS>(lsq_c, sh_warps_a) / (float)hidden_dim + eps);

        float scale = sig * inv_c;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            int d4 = tid + i * BLOCK_THREADS;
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
        gr_pdl_trigger();
        return;
    }

    float lsq_k = 0.0f, lsq_q = 0.0f;
    if (vec4_ok) {
        float4* s4 = reinterpret_cast<float4*>(streams_f32 + s_base);
        const half* kp = key_f16 + k_base;
        for (int d4 = tid; d4 < vec_dim; d4 += BLOCK_THREADS) {
            float4 kv = load_half4_as_float4(kp + (d4 << 2));
            float4 qv = s4[d4];
            lsq_k = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, fmaf(kv.w, kv.w, lsq_k))));
            lsq_q = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, fmaf(qv.w, qv.w, lsq_q))));
        }
    } else {
        for (int d = tid; d < hidden_dim; d += BLOCK_THREADS) {
            float kv = __half2float(key_f16[k_base + d]);
            float qv = streams_f32[s_base + d];
            lsq_k = fmaf(kv, kv, lsq_k);
            lsq_q = fmaf(qv, qv, lsq_q);
        }
    }
    float sum_k = 0.0f, sum_q = 0.0f;
    ple_block_sum2_1sync<NUM_WARPS>(lsq_k, lsq_q, sh_warps_a, sh_warps_b, sum_k, sum_q);
    float inv_k = rsqrtf(sum_k / (float)hidden_dim + eps);
    float inv_q = rsqrtf(sum_q / (float)hidden_dim + eps);

    float ldot = 0.0f;
    if (vec4_ok) {
        float4* s4 = reinterpret_cast<float4*>(streams_f32 + s_base);
        const half* kp = key_f16 + k_base;
        const half* nkp = norm_key_w ? (norm_key_w + base) : nullptr;
        const half* nqp = norm_query_w ? (norm_query_w + base) : nullptr;
        for (int d4 = tid; d4 < vec_dim; d4 += BLOCK_THREADS) {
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
        for (int d = tid; d < hidden_dim; d += BLOCK_THREADS) {
            float nkw = norm_key_w ? (1.0f + __half2float(norm_key_w[base + d])) : 1.0f;
            float nqw = norm_query_w ? (1.0f + __half2float(norm_query_w[base + d])) : 1.0f;
            float kn = __half2float(key_f16[k_base + d]) * inv_k * nkw;
            float qn = streams_f32[s_base + d] * inv_q * nqw;
            ldot = fmaf(qn, kn, ldot);
        }
    }
    float dot = ple_block_sum_1sync<NUM_WARPS>(ldot, sh_warps_c);
    float g = dot * gate_scale;
    float ag = fmaxf(fabsf(g), 1e-6f);
    float ss = (g > 0.0f) ? sqrtf(ag) : ((g < 0.0f) ? -sqrtf(ag) : 0.0f);
    float sig = 1.0f / (1.0f + expf(-ss));

    float lsq_c = 0.0f;
    if (vec4_ok) {
        float4* s4 = reinterpret_cast<float4*>(streams_f32 + s_base);
        const half* vp = val_f16 + v_base;
        for (int d4 = tid; d4 < vec_dim; d4 += BLOCK_THREADS) {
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
        for (int d = tid; d < hidden_dim; d += BLOCK_THREADS) {
            float gv = sig * __half2float(val_f16[v_base + d]);
            streams_f32[s_base + d] += gv;
            lsq_c = fmaf(gv, gv, lsq_c);
        }
    }
    float inv_c = rsqrtf(ple_block_sum_1sync<NUM_WARPS>(lsq_c, sh_warps_a) / (float)hidden_dim + eps);

    if (vec4_ok) {
        float4* gn4 = reinterpret_cast<float4*>(gn_buf + s_base);
        const half* vp = val_f16 + v_base;
        const half* ncp = norm_conv_w ? (norm_conv_w + base) : nullptr;
        float scale = sig * inv_c;
        for (int d4 = tid; d4 < vec_dim; d4 += BLOCK_THREADS) {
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
        for (int d = tid; d < hidden_dim; d += BLOCK_THREADS) {
            float ncw = norm_conv_w ? (1.0f + __half2float(norm_conv_w[base + d])) : 1.0f;
            gn_buf[s_base + d] = __half2float(val_f16[v_base + d]) * scale * ncw;
        }
    }
    gr_pdl_trigger();
}

__global__ void ple_conv1d_parallel_kernel(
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
    int32_t max_slots)
{
    int h = (int)blockIdx.x;
    int r = (int)blockIdx.y;
    if (h >= hc_mult || r >= rows) return;

    int tid = (int)threadIdx.x;
    int hc_hidden = hc_mult * hidden_dim;
    int base = h * hidden_dim;
    int win = (conv_k - 1) * dilation;
    int64_t s_base = (int64_t)r * hc_hidden + base;

    gr_pdl_wait();

    int mode = g_ple_slot_mode;
    if (mode == 2) {
        gr_pdl_trigger();
        return;
    }

    if (mode == 0) {
        int slot = g_ple_slot0;
        int64_t slot_st_base = (int64_t)slot * win * hc_hidden + base;
        const bool vec4_ok = ((hidden_dim & 3) == 0) &&
                             ((((uintptr_t)streams_f32) & 15) == 0) &&
                             ((((uintptr_t)gn_buf) & 15) == 0) &&
                             ((((uintptr_t)conv_state) & 15) == 0);
        const int vec_dim = hidden_dim >> 2;

        if (vec4_ok && conv_k == 4 && ((((uintptr_t)conv1d_w) & 7) == 0)) {
            const bool w_u4_ok = ((((uintptr_t)conv1d_w) & 15) == 0);
            const float4* tap_src[4];
            #pragma unroll
            for (int tap = 0; tap < 4; ++tap) {
                int t = r - (3 - tap) * dilation;
                if (t >= 0) {
                    tap_src[tap] = reinterpret_cast<const float4*>(gn_buf + (int64_t)t * hc_hidden + base);
                } else {
                    int hist_t = win + t;
                    tap_src[tap] = (hist_t >= 0 && hist_t < win)
                        ? reinterpret_cast<const float4*>(conv_state + slot_st_base + (int64_t)hist_t * hc_hidden)
                        : nullptr;
                }
            }
            float4* s4 = reinterpret_cast<float4*>(streams_f32 + s_base);
            float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int d4 = tid; d4 < vec_dim; d4 += blockDim.x) {
                float4 h0 = tap_src[0] ? tap_src[0][d4] : zero4;
                float4 h1 = tap_src[1] ? tap_src[1][d4] : zero4;
                float4 h2 = tap_src[2] ? tap_src[2][d4] : zero4;
                float4 h3 = tap_src[3] ? tap_src[3][d4] : zero4;
                int c0_idx = base + (d4 << 2);
                float4 w0, w1, w2, w3;
                if (w_u4_ok) {
                    ple_load_half8_ldg(conv1d_w + (int64_t)c0_idx * 4, w0, w1);
                    ple_load_half8_ldg(conv1d_w + (int64_t)(c0_idx + 2) * 4, w2, w3);
                } else {
                    w0 = load_half4_as_float4(conv1d_w + (int64_t)(c0_idx + 0) * 4);
                    w1 = load_half4_as_float4(conv1d_w + (int64_t)(c0_idx + 1) * 4);
                    w2 = load_half4_as_float4(conv1d_w + (int64_t)(c0_idx + 2) * 4);
                    w3 = load_half4_as_float4(conv1d_w + (int64_t)(c0_idx + 3) * 4);
                }
                float cs0 = fmaf(h0.x, w0.x, fmaf(h1.x, w0.y, fmaf(h2.x, w0.z, h3.x * w0.w)));
                float cs1 = fmaf(h0.y, w1.x, fmaf(h1.y, w1.y, fmaf(h2.y, w1.z, h3.y * w1.w)));
                float cs2 = fmaf(h0.z, w2.x, fmaf(h1.z, w2.y, fmaf(h2.z, w2.z, h3.z * w2.w)));
                float cs3 = fmaf(h0.w, w3.x, fmaf(h1.w, w3.y, fmaf(h2.w, w3.z, h3.w * w3.w)));
                float4 sv = s4[d4];
                sv.x += cs0 / (1.0f + expf(-cs0));
                sv.y += cs1 / (1.0f + expf(-cs1));
                sv.z += cs2 / (1.0f + expf(-cs2));
                sv.w += cs3 / (1.0f + expf(-cs3));
                s4[d4] = sv;
            }
        } else {
            for (int d = tid; d < hidden_dim; d += blockDim.x) {
                int c = base + d;
                float conv_sum = 0.0f;
                for (int tap = 0; tap < conv_k; ++tap) {
                    int t = r - (conv_k - 1 - tap) * dilation;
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
                streams_f32[s_base + d] += conv_sum / (1.0f + expf(-conv_sum));
            }
        }
    } else {
        // mode == 1: all rows have pairwise-distinct slots, safe to update per-slot state in parallel.
        int slot = d_slots ? d_slots[r] : 0;
        if (slot < 0 || slot >= max_slots) slot = 0;
        int64_t slot_st_base = (int64_t)slot * win * hc_hidden + base;
        const bool vec4_ok = ((hidden_dim & 3) == 0) &&
                             ((((uintptr_t)streams_f32) & 15) == 0) &&
                             ((((uintptr_t)gn_buf) & 15) == 0) &&
                             ((((uintptr_t)conv_state) & 15) == 0);
        if (vec4_ok && conv_k == 4 && ((((uintptr_t)conv1d_w) & 7) == 0)) {
            const int vec_dim = hidden_dim >> 2;
            const bool w_u4_ok = ((((uintptr_t)conv1d_w) & 15) == 0);
            const float4* gn4 = reinterpret_cast<const float4*>(gn_buf + s_base);
            float4* s4 = reinterpret_cast<float4*>(streams_f32 + s_base);
            const int ht0 = win - 3 * dilation;
            const int ht1 = win - 2 * dilation;
            const int ht2 = win - 1 * dilation;
            const float4* t0_ptr = (ht0 >= 0 && ht0 < win)
                ? reinterpret_cast<const float4*>(conv_state + slot_st_base + (int64_t)ht0 * hc_hidden) : nullptr;
            const float4* t1_ptr = (ht1 >= 0 && ht1 < win)
                ? reinterpret_cast<const float4*>(conv_state + slot_st_base + (int64_t)ht1 * hc_hidden) : nullptr;
            const float4* t2_ptr = (ht2 >= 0 && ht2 < win)
                ? reinterpret_cast<const float4*>(conv_state + slot_st_base + (int64_t)ht2 * hc_hidden) : nullptr;
            const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int d4 = tid; d4 < vec_dim; d4 += blockDim.x) {
                float4 gn = gn4[d4];
                float4 h0 = t0_ptr ? t0_ptr[d4] : zero4;
                float4 h1 = t1_ptr ? t1_ptr[d4] : zero4;
                float4 h2 = t2_ptr ? t2_ptr[d4] : zero4;
                int c0_idx = base + (d4 << 2);
                float4 w0, w1, w2, w3;
                if (w_u4_ok) {
                    ple_load_half8_ldg(conv1d_w + (int64_t)c0_idx * 4, w0, w1);
                    ple_load_half8_ldg(conv1d_w + (int64_t)(c0_idx + 2) * 4, w2, w3);
                } else {
                    w0 = load_half4_as_float4(conv1d_w + (int64_t)(c0_idx + 0) * 4);
                    w1 = load_half4_as_float4(conv1d_w + (int64_t)(c0_idx + 1) * 4);
                    w2 = load_half4_as_float4(conv1d_w + (int64_t)(c0_idx + 2) * 4);
                    w3 = load_half4_as_float4(conv1d_w + (int64_t)(c0_idx + 3) * 4);
                }
                float cs0 = fmaf(h0.x, w0.x, fmaf(h1.x, w0.y, fmaf(h2.x, w0.z, gn.x * w0.w)));
                float cs1 = fmaf(h0.y, w1.x, fmaf(h1.y, w1.y, fmaf(h2.y, w1.z, gn.y * w1.w)));
                float cs2 = fmaf(h0.z, w2.x, fmaf(h1.z, w2.y, fmaf(h2.z, w2.z, gn.z * w2.w)));
                float cs3 = fmaf(h0.w, w3.x, fmaf(h1.w, w3.y, fmaf(h2.w, w3.z, gn.w * w3.w)));
                for (int t = 0; t < win - 1; ++t) {
                    reinterpret_cast<float4*>(conv_state + slot_st_base + (int64_t)t * hc_hidden)[d4] =
                        reinterpret_cast<const float4*>(conv_state + slot_st_base + (int64_t)(t + 1) * hc_hidden)[d4];
                }
                reinterpret_cast<float4*>(conv_state + slot_st_base + (int64_t)(win - 1) * hc_hidden)[d4] = gn;
                float4 sv = s4[d4];
                sv.x += cs0 / (1.0f + expf(-cs0));
                sv.y += cs1 / (1.0f + expf(-cs1));
                sv.z += cs2 / (1.0f + expf(-cs2));
                sv.w += cs3 / (1.0f + expf(-cs3));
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
                streams_f32[s_base + d] += conv_sum / (1.0f + expf(-conv_sum));
            }
        }
    }
    gr_pdl_trigger();
}

__global__ void ple_update_conv_state_kernel(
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
    int32_t max_slots)
{
    int h = (int)blockIdx.x;
    if (h >= hc_mult) return;

    int tid = (int)threadIdx.x;
    int hc_hidden = hc_mult * hidden_dim;
    int base = h * hidden_dim;
    int win = (conv_k - 1) * dilation;

    gr_pdl_wait();

    int mode = g_ple_slot_mode;
    if (mode == 1) {
        gr_pdl_trigger();
        return;
    }

    if (mode == 0) {
        int slot = g_ple_slot0;
        int64_t slot_st_base = (int64_t)slot * win * hc_hidden + base;
        const bool vec4_ok = ((hidden_dim & 3) == 0) &&
                             ((((uintptr_t)gn_buf) & 15) == 0) &&
                             ((((uintptr_t)conv_state) & 15) == 0);
        if (vec4_ok) {
            int vec_dim = hidden_dim >> 2;
            for (int d4 = tid; d4 < vec_dim; d4 += blockDim.x) {
                for (int t = 0; t < win; ++t) {
                    int src = rows + t;
                    float4 v;
                    if (src < win) {
                        v = reinterpret_cast<const float4*>(conv_state + slot_st_base + (int64_t)src * hc_hidden)[d4];
                    } else {
                        v = reinterpret_cast<const float4*>(gn_buf + (int64_t)(src - win) * hc_hidden + base)[d4];
                    }
                    reinterpret_cast<float4*>(conv_state + slot_st_base + (int64_t)t * hc_hidden)[d4] = v;
                }
            }
        } else {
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
    } else {
        // mode == 2: mixed-slot serial fallback.
        for (int r = 0; r < rows; ++r) {
            int slot = d_slots ? d_slots[r] : 0;
            if (slot < 0 || slot >= max_slots) slot = 0;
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
                streams_f32[s_base + d] += conv_sum / (1.0f + expf(-conv_sum));
            }
            __syncthreads();
        }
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

    if (has_conv_state_dep && rows >= 2) {
        size_t gn_elems = (size_t)rows * (size_t)hc_mult * (size_t)hidden_dim;
        float* gn_buf = nullptr;
        std::unique_lock<std::mutex> ws_lock(gr_workspace().mu, std::defer_lock);
        if (gn_elems <= kPleStaticGnElems) {
            gn_buf = ple_get_static_gn_buf();
        } else if (rows >= 8 && !gr_stream_is_capturing(cu_stream)) {
            ws_lock.lock();
            gn_buf = reinterpret_cast<float*>(
                gr_ensure_workspace_locked(gr_workspace(), gn_elems * sizeof(float), cu_stream));
        }
        if (gn_buf) {
            dim3 par_grid((unsigned)hc_mult, (unsigned)rows, 1u);
            const bool use_320 = (hidden_dim > 2048 && hidden_dim <= 2560 && (hidden_dim & 7) == 0);
            int par_threads = use_320 ? 320 : 256;
            cudaError_t gate_err = use_320
                ? launch_kernel_pdl(
                    ple_inject_gate_gn_kernel<320>, par_grid, dim3(320u), 0, cu_stream,
                    streams_f32, (const half*)key_f16, (const half*)val_f16,
                    (const half*)norm_key_w, (const half*)norm_query_w, (const half*)norm_conv_w,
                    gn_buf, d_slots, fixed_slot, rows, hidden_dim, hc_mult, max_slots, eps)
                : launch_kernel_pdl(
                    ple_inject_gate_gn_kernel<256>, par_grid, dim3(256u), 0, cu_stream,
                    streams_f32, (const half*)key_f16, (const half*)val_f16,
                    (const half*)norm_key_w, (const half*)norm_query_w, (const half*)norm_conv_w,
                    gn_buf, d_slots, fixed_slot, rows, hidden_dim, hc_mult, max_slots, eps);
            if (gate_err != cudaSuccess) {
                return ES_ERR_CUDA;
            }

            if (launch_kernel_pdl(
                    ple_conv1d_parallel_kernel, par_grid, dim3((unsigned)par_threads), 0, cu_stream,
                    streams_f32, gn_buf, (const half*)conv1d_w, conv_state, d_slots,
                    rows, hidden_dim, hc_mult, conv_k, dilation, max_slots) != cudaSuccess) {
                return ES_ERR_CUDA;
            }

            dim3 upd_grid((unsigned)hc_mult, 1u, 1u);
            return launch_kernel_pdl(
                       ple_update_conv_state_kernel, upd_grid, dim3((unsigned)par_threads), 0, cu_stream,
                       streams_f32, gn_buf, (const half*)conv1d_w, conv_state, d_slots,
                       rows, hidden_dim, hc_mult, conv_k, dilation, max_slots) == cudaSuccess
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
    int32_t safe_slot = (slot >= 0 && slot < max_slots) ? slot : 0;
    return es_ple_inject_impl(
        streams_f32, key_f16, val_f16, norm_key_w, norm_query_w, norm_conv_w,
        conv1d_w, conv_state, nullptr, safe_slot,
        rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, stream);
}

}  // extern "C"
