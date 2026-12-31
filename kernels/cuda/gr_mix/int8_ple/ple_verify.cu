#include "gr_mix/batch_fp16/gr_mix_common.cuh"
#include "common/es_pdl.cuh"
#include <climits>
#include <cstdint>

namespace {

struct PleVerifyPool {
    std::mutex mu;
    es_internal::EsStreamBufSlot slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams] = {};
    es_internal::EsRetiredBuf* retired[es_internal::kEsMaxDevices] = {};
};

// Intentionally leak-on-exit (no static destructor CUDA runtime calls) to avoid
// static-destruction-order crashes after CUDA driver shutdown; per-(dev, stream)
// allocations are reclaimed automatically via es_register_stream_buf_pool().
static PleVerifyPool& ple_verify_pool() {
    static PleVerifyPool* p = new PleVerifyPool();
    return *p;
}

static bool ple_checked_mul_sz(size_t a, size_t b, size_t* out) {
    if (a != 0 && b > SIZE_MAX / a) {
        return false;
    }
    *out = a * b;
    return true;
}

static bool ple_checked_add_sz(size_t a, size_t b, size_t* out) {
    if (a > SIZE_MAX - b) {
        return false;
    }
    *out = a + b;
    return true;
}

static float* get_ple_verify_gn_buf(size_t need_elems, bool zero_on_alloc, cudaStream_t stream) {
    PleVerifyPool& pool = ple_verify_pool();
    return es_internal::es_get_stream_buf_slot<float>(
        pool.slots, pool.retired, pool.mu, nullptr, 0u, need_elems, zero_on_alloc, stream);
}

static float* lookup_ple_verify_gn_buf(
    size_t min_elems, cudaStream_t stream, size_t* out_cap_elems = nullptr)
{
    if (out_cap_elems) *out_cap_elems = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= es_internal::kEsMaxDevices) {
        (void)cudaGetLastError();
        return nullptr;
    }
    bool capturing = false;
    if (!es_internal::es_stream_capture_query(stream, &capturing)) {
        return nullptr;
    }
    PleVerifyPool& pool = ple_verify_pool();
    std::lock_guard<std::mutex> lock(pool.mu);
    for (int i = 0; i < es_internal::kEsMaxStreams; ++i) {
        es_internal::EsStreamBufSlot& sl = pool.slots[dev][i];
        if (sl.valid && sl.stream == stream) {
            if (sl.ptr != nullptr && sl.cap >= min_elems) {
                if (capturing) {
                    sl.pinned_by_graph = true;
                }
                if (out_cap_elems) *out_cap_elems = sl.cap;
                return static_cast<float*>(sl.ptr);
            }
            return nullptr;
        }
    }
    return nullptr;
}

template <bool TREE_MODE = false>
__global__ void ple_inject_verify_f32_kernel(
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
    float* __restrict__ verify_gn_ext,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t conv_k,
    int32_t dilation,
    int32_t max_slots,
    float eps,
    const int32_t* __restrict__ d_parent_idx = nullptr)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_warps[32];
    __shared__ int32_t sh_tap_node[16];
    __shared__ int32_t sh_tap_hist[16];
    int h = (int)blockIdx.x;
    if (h >= hc_mult) {
        gr_pdl_trigger();
        return;
    }
    int r_start = (gridDim.y > 1) ? (int)blockIdx.y : 0;
    int r_end = (gridDim.y > 1) ? (r_start + 1) : rows;
    if (r_start >= rows) {
        gr_pdl_trigger();
        return;
    }

    int tid = (int)threadIdx.x;
    int num_warps = (blockDim.x + 31) >> 5;
    int hc_hidden = hc_mult * hidden_dim;
    int base = h * hidden_dim;
    int win = (conv_k > 1 && dilation > 0) ? (conv_k - 1) * dilation : 0;
    float gate_scale = rsqrtf((float)hidden_dim);
    float* verify_gn = verify_gn_ext;
    if (!verify_gn) {
        gr_pdl_trigger();
        return;
    }

    const bool vec4_ok = ((hidden_dim & 3) == 0) &&
                         ((((uintptr_t)streams_f32) & 15) == 0) &&
                         ((((uintptr_t)verify_gn) & 15) == 0) &&
                         ((((uintptr_t)key_f16) & 7) == 0) &&
                         ((((uintptr_t)val_f16) & 7) == 0) &&
                         (!norm_key_w || (((uintptr_t)norm_key_w) & 7) == 0) &&
                         (!norm_query_w || (((uintptr_t)norm_query_w) & 7) == 0) &&
                         (!norm_conv_w || (((uintptr_t)norm_conv_w) & 7) == 0);
    const int vec_dim = hidden_dim >> 2;

    const int seq_idx = (int)blockIdx.z;
    const int row_base = seq_idx * rows;
    for (int r = r_start; r < r_end; ++r) {
        int slot = (fixed_slot >= 0) ? fixed_slot : (d_slots ? d_slots[seq_idx] : 0);
        if (slot < 0 || slot >= max_slots) slot = 0;
        const int global_r = row_base + r;
        int64_t s_base = (int64_t)global_r * hc_hidden + base;
        int64_t k_base = (int64_t)global_r * hc_hidden + base;
        int64_t v_base = (int64_t)global_r * hidden_dim;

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
                float4* gn4 = reinterpret_cast<float4*>(verify_gn + s_base);
                const half* vp = val_f16 + v_base;
                const half* ncp = norm_conv_w ? (norm_conv_w + base) : nullptr;
                const half* cwp = conv1d_w + base;
                float scale = sig * inv_c;
                for (int d4 = tid; d4 < vec_dim; d4 += blockDim.x) {
                    float4 vv = load_half4_as_float4(vp + (d4 << 2));
                    float4 ncw = ncp ? load_half4_as_float4(ncp + (d4 << 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float4 cw = load_half4_as_float4(cwp + (d4 << 2));
                    float4 gn;
                    gn.x = vv.x * scale * (1.0f + ncw.x);
                    gn.y = vv.y * scale * (1.0f + ncw.y);
                    gn.z = vv.z * scale * (1.0f + ncw.z);
                    gn.w = vv.w * scale * (1.0f + ncw.w);
                    gn4[d4] = gn;
                    float c0 = gn.x * cw.x;
                    float c1 = gn.y * cw.y;
                    float c2 = gn.z * cw.z;
                    float c3 = gn.w * cw.w;
                    float4 sv = s4[d4];
                    sv.x += c0 / (1.0f + expf(-c0));
                    sv.y += c1 / (1.0f + expf(-c1));
                    sv.z += c2 / (1.0f + expf(-c2));
                    sv.w += c3 / (1.0f + expf(-c3));
                    s4[d4] = sv;
                }
            } else {
                int64_t slot_st_base = (int64_t)slot * win * hc_hidden + base;
                if constexpr (TREE_MODE) {
                    if (conv_state && win > 0 && conv_k - 1 <= 16) {
                        if (tid < conv_k - 1) {
                            int cur = r;
                            int rem = (conv_k - 1 - tid) * dilation;
                            while (rem > 0 && cur >= 0) {
                                cur = d_parent_idx[cur];
                                --rem;
                            }
                            sh_tap_node[tid] = cur;
                            sh_tap_hist[tid] = (cur < 0) ? (win - 1 - rem) : -1;
                        }
                        __syncthreads();
                    }
                }
                for (int d = tid; d < hidden_dim; d += blockDim.x) {
                    float gv = sig * __half2float(val_f16[v_base + d]);
                    float ncw = norm_conv_w ? (1.0f + __half2float(norm_conv_w[base + d])) : 1.0f;
                    float gn = gv * inv_c * ncw;
                    verify_gn[s_base + d] = gn;
                    int c = base + d;
                    float conv_sum = gn * __half2float(conv1d_w[(int64_t)c * conv_k + (conv_k - 1)]);
                    if (conv_state && win > 0) {
                        if constexpr (TREE_MODE) {
                            for (int tap = 0; tap < conv_k - 1; ++tap) {
                                int node = -1;
                                int hist_t = -1;
                                if (conv_k - 1 <= 16) {
                                    node = sh_tap_node[tap];
                                    hist_t = sh_tap_hist[tap];
                                } else {
                                    int cur = r;
                                    int rem = (conv_k - 1 - tap) * dilation;
                                    while (rem > 0 && cur >= 0) {
                                        cur = d_parent_idx[cur];
                                        --rem;
                                    }
                                    node = cur;
                                    hist_t = (cur < 0) ? (win - 1 - rem) : -1;
                                }
                                float hv = 0.0f;
                                if (node >= 0) {
                                    hv = verify_gn[(int64_t)node * hc_hidden + base + d];
                                } else if (hist_t >= 0 && hist_t < win) {
                                    hv = conv_state[slot_st_base + (int64_t)hist_t * hc_hidden + d];
                                }
                                conv_sum = fmaf(hv, __half2float(conv1d_w[(int64_t)c * conv_k + tap]), conv_sum);
                            }
                        } else {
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
                    }
                    float silu_c = conv_sum / (1.0f + expf(-conv_sum));
                    streams_f32[s_base + d] += silu_c;
                }
            }
        } else {
            float scale = sig * inv_c;
            for (int d = tid; d < hidden_dim; d += blockDim.x) {
                float ncw = norm_conv_w ? (1.0f + __half2float(norm_conv_w[base + d])) : 1.0f;
                verify_gn[s_base + d] = __half2float(val_f16[v_base + d]) * scale * ncw;
            }
        }
        __syncthreads();
    }
    gr_pdl_trigger();
}

template <bool PATH_MODE = false>
__global__ __launch_bounds__(256) void ple_commit_verify_f32_kernel(
    float* __restrict__ conv_state,
    const float* __restrict__ stage_conv_state,
    const float* __restrict__ verify_gn_ext,
    int32_t keep_n,
    int32_t conv_win,
    int32_t hc_hidden,
    int32_t row_offset,
    const int32_t* __restrict__ d_accept_path = nullptr,
    int32_t verify_gn_rows = 0)
{
    es_internal::es_pdl_wait();
    int tid = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int stride = (int)gridDim.x * (int)blockDim.x;
    const float* verify_gn = verify_gn_ext;
    if (!verify_gn && keep_n > 0) {
        gr_pdl_trigger();
        return;
    }

    bool vec4_ok = ((hc_hidden & 3) == 0) &&
                   ((reinterpret_cast<uintptr_t>(conv_state) & 15) == 0) &&
                   ((reinterpret_cast<uintptr_t>(stage_conv_state) & 15) == 0) &&
                   ((reinterpret_cast<uintptr_t>(verify_gn) & 15) == 0);
    if (vec4_ok) {
        int vec_dim = hc_hidden >> 2;
        for (int c4 = tid; c4 < vec_dim; c4 += stride) {
            for (int t = 0; t < conv_win; ++t) {
                int src = keep_n + t;
                float4 v;
                if (src < conv_win) {
                    v = reinterpret_cast<const float4*>(stage_conv_state + (int64_t)src * hc_hidden)[c4];
                } else {
                    int idx = src - conv_win;
                    int node = PATH_MODE ? d_accept_path[idx] : idx;
                    if constexpr (PATH_MODE) {
                        if (node < 0 || node >= verify_gn_rows) {
                            continue;
                        }
                    }
                    v = reinterpret_cast<const float4*>(verify_gn + (int64_t)(row_offset + node) * hc_hidden)[c4];
                }
                reinterpret_cast<float4*>(conv_state + (int64_t)t * hc_hidden)[c4] = v;
            }
        }
    } else {
        for (int c = tid; c < hc_hidden; c += stride) {
            for (int t = 0; t < conv_win; ++t) {
                int src = keep_n + t;
                float v;
                if (src < conv_win) {
                    v = stage_conv_state[(int64_t)src * hc_hidden + c];
                } else {
                    int idx = src - conv_win;
                    int node = PATH_MODE ? d_accept_path[idx] : idx;
                    if constexpr (PATH_MODE) {
                        if (node < 0 || node >= verify_gn_rows) {
                            continue;
                        }
                    }
                    v = verify_gn[(int64_t)(row_offset + node) * hc_hidden + c];
                }
                conv_state[(int64_t)t * hc_hidden + c] = v;
            }
        }
    }
    gr_pdl_trigger();
}

}  // namespace

extern "C" {

es_status_t es_ple_prealloc_verify(
    int32_t max_rows, int32_t hc_hidden, es_stream_t stream)
{
    if (max_rows <= 0 || hc_hidden <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    size_t need_elems = 0;
    size_t need_bytes = 0;
    if (!ple_checked_mul_sz((size_t)max_rows, (size_t)hc_hidden, &need_elems) ||
        !ple_checked_mul_sz(need_elems, sizeof(float), &need_bytes)) {
        return ES_ERR_INVALID_ARG;
    }
    (void)need_bytes;
    cudaStream_t cu_stream = (cudaStream_t)stream;
    float* ptr = get_ple_verify_gn_buf(need_elems, true, cu_stream);
    return ptr != nullptr ? ES_OK : ES_ERR_CUDA;
}

static es_status_t es_ple_inject_verify_impl(
    float* streams_f32, const void* key_f16, const void* val_f16,
    const void* norm_key_w, const void* norm_query_w, const void* norm_conv_w,
    const void* conv1d_w, float* conv_state, const int32_t* d_slots, int32_t fixed_slot,
    int32_t bsz, int32_t rows, int32_t hidden_dim, int32_t hc_mult,
    int32_t conv_k, int32_t dilation, int32_t max_slots, float eps,
    const int32_t* d_parent_idx,
    es_stream_t stream)
{
    if (!streams_f32 || !key_f16 || !val_f16 ||
        hidden_dim <= 0 || hc_mult <= 0 || max_slots <= 0 || bsz <= 0 || rows < 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows == 0) return ES_OK;
    if (conv_k > 1 && dilation > 0 &&
        (int64_t)(conv_k - 1) * (int64_t)dilation > (int64_t)INT32_MAX) {
        return ES_ERR_INVALID_ARG;
    }

    size_t hc_hidden_sz = 0;
    size_t total_rows_sz = 0;
    size_t need_elems = 0;
    size_t need_bytes = 0;
    if (!ple_checked_mul_sz((size_t)hc_mult, (size_t)hidden_dim, &hc_hidden_sz) ||
        hc_hidden_sz > (size_t)INT32_MAX ||
        !ple_checked_mul_sz((size_t)bsz, (size_t)rows, &total_rows_sz) ||
        total_rows_sz > (size_t)INT32_MAX ||
        !ple_checked_mul_sz(total_rows_sz, hc_hidden_sz, &need_elems) ||
        !ple_checked_mul_sz(need_elems, sizeof(float), &need_bytes)) {
        return ES_ERR_INVALID_ARG;
    }
    (void)need_bytes;

    int win = (conv_k > 1 && dilation > 0) ? (conv_k - 1) * dilation : 0;
    if (conv_state != nullptr && win > 0) {
        size_t slot_win_sz = 0;
        size_t slot_st_sz = 0;
        if (!ple_checked_mul_sz((size_t)max_slots, (size_t)win, &slot_win_sz) ||
            !ple_checked_mul_sz(slot_win_sz, hc_hidden_sz, &slot_st_sz) ||
            slot_st_sz > (size_t)INT64_MAX) {
            return ES_ERR_INVALID_ARG;
        }
    }
    bool has_conv_state_dep = (conv1d_w != nullptr && conv_k > 0 && conv_state != nullptr && win > 0);
    unsigned grid_y = has_conv_state_dep ? 1u : (unsigned)rows;
    unsigned grid_z = (unsigned)bsz;
    if (grid_y > 65535u || grid_z > 65535u) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = (cudaStream_t)stream;
    float* verify_gn_ext = get_ple_verify_gn_buf(need_elems, true, cu_stream);
    if (!verify_gn_ext) {
        return ES_ERR_CUDA;
    }

    int threads = 256;
    if (hidden_dim < threads) {
        threads = ((hidden_dim + 31) / 32) * 32;
    }
    dim3 grid((unsigned)hc_mult, grid_y, grid_z);
    cudaError_t err = cudaSuccess;
    if (d_parent_idx != nullptr) {
        err = launch_kernel_pdl(
            ple_inject_verify_f32_kernel<true>, grid, dim3((unsigned)threads), 0, cu_stream,
            streams_f32, (const half*)key_f16, (const half*)val_f16,
            (const half*)norm_key_w, (const half*)norm_query_w, (const half*)norm_conv_w,
            (const half*)conv1d_w, conv_state, d_slots, fixed_slot, verify_gn_ext,
            rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, d_parent_idx);
    } else {
        err = launch_kernel_pdl(
            ple_inject_verify_f32_kernel<false>, grid, dim3((unsigned)threads), 0, cu_stream,
            streams_f32, (const half*)key_f16, (const half*)val_f16,
            (const half*)norm_key_w, (const half*)norm_query_w, (const half*)norm_conv_w,
            (const half*)conv1d_w, conv_state, d_slots, fixed_slot, verify_gn_ext,
            rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, (const int32_t*)nullptr);
    }
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_ple_inject_verify_f32(
    float* streams_f32, const void* key_f16, const void* val_f16,
    const void* norm_key_w, const void* norm_query_w, const void* norm_conv_w,
    const void* conv1d_w, float* conv_state, const int32_t* d_slots,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult,
    int32_t conv_k, int32_t dilation, int32_t max_slots, float eps,
    es_stream_t stream)
{
    return es_ple_inject_verify_impl(
        streams_f32, key_f16, val_f16, norm_key_w, norm_query_w, norm_conv_w,
        conv1d_w, conv_state, d_slots, -1,
        1, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, nullptr, stream);
}

es_status_t es_ple_inject_verify_batch_f32(
    float* streams_f32, const void* key_f16, const void* val_f16,
    const void* norm_key_w, const void* norm_query_w, const void* norm_conv_w,
    const void* conv1d_w, float* conv_state, const int32_t* d_slots,
    int32_t bsz, int32_t rows_per_seq, int32_t hidden_dim, int32_t hc_mult,
    int32_t conv_k, int32_t dilation, int32_t max_slots, float eps,
    es_stream_t stream)
{
    return es_ple_inject_verify_impl(
        streams_f32, key_f16, val_f16, norm_key_w, norm_query_w, norm_conv_w,
        conv1d_w, conv_state, d_slots, -1,
        bsz, rows_per_seq, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, nullptr, stream);
}

es_status_t es_ple_inject_verify_tree_f32(
    float* streams_f32, const void* key_f16, const void* val_f16,
    const void* norm_key_w, const void* norm_query_w, const void* norm_conv_w,
    const void* conv1d_w, float* conv_state, const int32_t* d_slots,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult,
    int32_t conv_k, int32_t dilation, int32_t max_slots, float eps,
    const int32_t* d_parent_idx,
    es_stream_t stream)
{
    return es_ple_inject_verify_impl(
        streams_f32, key_f16, val_f16, norm_key_w, norm_query_w, norm_conv_w,
        conv1d_w, conv_state, d_slots, -1,
        1, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, d_parent_idx, stream);
}

es_status_t es_ple_inject_verify_slot_f32(
    float* streams_f32, const void* key_f16, const void* val_f16,
    const void* norm_key_w, const void* norm_query_w, const void* norm_conv_w,
    const void* conv1d_w, float* conv_state, int32_t slot,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult,
    int32_t conv_k, int32_t dilation, int32_t max_slots, float eps,
    es_stream_t stream)
{
    int32_t safe_slot = (slot >= 0 && slot < max_slots) ? slot : 0;
    return es_ple_inject_verify_impl(
        streams_f32, key_f16, val_f16, norm_key_w, norm_query_w, norm_conv_w,
        conv1d_w, conv_state, nullptr, safe_slot,
        1, rows, hidden_dim, hc_mult, conv_k, dilation, max_slots, eps, nullptr, stream);
}

es_status_t es_ple_commit_verify_offset_f32(
    void* conv_state_dev, const void* stage_conv_state_dev,
    int32_t keep_n, int32_t conv_win, int32_t hc_hidden, int32_t row_offset, es_stream_t stream)
{
    if (!conv_state_dev || !stage_conv_state_dev || keep_n < 0 || conv_win < 0 || hc_hidden <= 0 || row_offset < 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (conv_win == 0) return ES_OK;

    size_t keep_plus_win = 0;
    size_t total_rows = 0;
    size_t need_elems = 0;
    size_t need_bytes = 0;
    if (!ple_checked_add_sz((size_t)keep_n, (size_t)conv_win, &keep_plus_win) ||
        keep_plus_win > (size_t)INT32_MAX ||
        !ple_checked_add_sz((size_t)row_offset, (size_t)keep_n, &total_rows) ||
        total_rows > (size_t)INT32_MAX ||
        !ple_checked_mul_sz(total_rows, (size_t)hc_hidden, &need_elems) ||
        !ple_checked_mul_sz(need_elems, sizeof(float), &need_bytes)) {
        return ES_ERR_INVALID_ARG;
    }
    (void)need_bytes;

    cudaStream_t cu_stream = (cudaStream_t)stream;
    const float* verify_gn_ext = nullptr;
    if (keep_n > 0) {
        verify_gn_ext = lookup_ple_verify_gn_buf(need_elems, cu_stream);
        if (!verify_gn_ext) {
            return ES_ERR_CUDA;
        }
    }

    return launch_kernel_pdl(
               ple_commit_verify_f32_kernel<false>, dim3(4u), dim3(256u), 0, cu_stream,
               (float*)conv_state_dev, (const float*)stage_conv_state_dev, verify_gn_ext,
               keep_n, conv_win, hc_hidden, row_offset, (const int32_t*)nullptr, 0) == cudaSuccess
               ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_ple_commit_verify_f32(
    void* conv_state_dev, const void* stage_conv_state_dev,
    int32_t keep_n, int32_t conv_win, int32_t hc_hidden, es_stream_t stream)
{
    return es_ple_commit_verify_offset_f32(
        conv_state_dev, stage_conv_state_dev, keep_n, conv_win, hc_hidden, 0, stream);
}

es_status_t es_ple_commit_verify_path_f32(
    void* conv_state_dev, const void* stage_conv_state_dev,
    const int32_t* d_accept_path,
    int32_t keep_n, int32_t conv_win, int32_t hc_hidden, es_stream_t stream)
{
    if (!d_accept_path) {
        return es_ple_commit_verify_f32(
            conv_state_dev, stage_conv_state_dev, keep_n, conv_win, hc_hidden, stream);
    }
    if (!conv_state_dev || !stage_conv_state_dev || keep_n < 0 || conv_win < 0 || hc_hidden <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (conv_win == 0) return ES_OK;

    size_t keep_plus_win = 0;
    size_t min_elems = 0;
    size_t min_bytes = 0;
    if (!ple_checked_add_sz((size_t)keep_n, (size_t)conv_win, &keep_plus_win) ||
        keep_plus_win > (size_t)INT32_MAX ||
        !ple_checked_mul_sz((size_t)keep_n, (size_t)hc_hidden, &min_elems) ||
        !ple_checked_mul_sz(min_elems, sizeof(float), &min_bytes)) {
        return ES_ERR_INVALID_ARG;
    }
    (void)min_bytes;

    cudaStream_t cu_stream = (cudaStream_t)stream;
    const float* verify_gn_ext = nullptr;
    size_t cap_elems = 0;
    if (keep_n > 0) {
        verify_gn_ext = lookup_ple_verify_gn_buf(min_elems, cu_stream, &cap_elems);
        if (!verify_gn_ext) {
            return ES_ERR_CUDA;
        }
    }
    size_t cap_rows_sz = (keep_n > 0) ? (cap_elems / (size_t)hc_hidden) : 0u;
    int32_t verify_gn_rows = (cap_rows_sz > (size_t)INT32_MAX) ? INT32_MAX : (int32_t)cap_rows_sz;

    return launch_kernel_pdl(
               ple_commit_verify_f32_kernel<true>, dim3(4u), dim3(256u), 0, cu_stream,
               (float*)conv_state_dev, (const float*)stage_conv_state_dev, verify_gn_ext,
               keep_n, conv_win, hc_hidden, 0, d_accept_path, verify_gn_rows) == cudaSuccess
               ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
