#include "gr_mix/batch_fp16/gr_mix_common.cuh"
#include "common/es_pdl.cuh"

namespace {

struct GrStaticScratch {
    alignas(16) half norm_s_f16[GR_SMALL_MAX_ROWS * GR_DECODE_MAX_K];
    alignas(16) float down_partials[GR_SMALL_MAX_ROWS * GR_DECODE_SPLIT_K * GR_DECODE_MAX_M];
    alignas(16) half t_f16[GR_SMALL_MAX_ROWS * GR_DECODE_MAX_M];
    alignas(16) float inject_f32[GR_SMALL_MAX_ROWS * GR_DECODE_MAX_HC];
    int splitk_done[GR_SMALL_MAX_ROWS * GR_DECODE_MAX_M];
    alignas(16) int8_t norm_s_i8[GR_SMALL_MAX_ROWS * GR_DECODE_MAX_K];
    alignas(16) half norm_s_sc[GR_SMALL_MAX_ROWS * GR_DECODE_MAX_GROUPS];
};

static GrStaticScratch* get_gr_static_scratch(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams] = {};
    static es_internal::EsRetiredBuf* s_retired[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<GrStaticScratch>(
        s_slots, s_retired, s_mu, nullptr, 0u, 1u, true, stream);
}


__global__ void hc_expand_f32_kernel(
    const half* __restrict__ x_f16,
    float* __restrict__ streams_f32,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t vec_mode)
{
    es_internal::es_pdl_wait();
    int64_t r = (int64_t)blockIdx.y;
    gr_pdl_wait();
    if (vec_mode == 4) {
        int32_t d4 = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
        int32_t d4_lim = hidden_dim >> 2;
        if (d4 < d4_lim) {
            const uint2* x4 = reinterpret_cast<const uint2*>(x_f16 + r * hidden_dim);
            uint2 raw = __ldcg(x4 + d4);
            float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
            float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
            float4 xf = make_float4(f01.x, f01.y, f23.x, f23.y);
            for (int32_t h = 0; h < hc_mult; ++h) {
                float4* dst4 = reinterpret_cast<float4*>(streams_f32 + (r * hc_mult + h) * hidden_dim);
                dst4[d4] = xf;
            }
        }
    } else if (vec_mode == 2) {
        int32_t d2 = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
        int32_t half_d = hidden_dim >> 1;
        if (d2 < half_d) {
            const half2* x2 = reinterpret_cast<const half2*>(x_f16 + r * hidden_dim);
            float2 xf = __half22float2(x2[d2]);
            for (int32_t h = 0; h < hc_mult; ++h) {
                float2* dst2 = reinterpret_cast<float2*>(streams_f32 + (r * hc_mult + h) * hidden_dim);
                dst2[d2] = xf;
            }
        }
    } else {
        int32_t d = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (d < hidden_dim) {
            float xv = __half2float(x_f16[r * hidden_dim + d]);
            for (int32_t h = 0; h < hc_mult; ++h) {
                streams_f32[(r * hc_mult + h) * hidden_dim + d] = xv;
            }
        }
    }
    gr_pdl_trigger();
}

__global__ void embed_hc_expand_f32_kernel(
    const int32_t* __restrict__ d_token_ids,
    const half* __restrict__ embed_w,
    float* __restrict__ streams_f32,
    int32_t hidden_dim,
    int32_t vocab_size,
    int32_t hc_mult,
    int32_t vec_mode)
{
    es_internal::es_pdl_wait();
    int64_t r = (int64_t)blockIdx.y;
    gr_pdl_wait();
    int32_t tok = d_token_ids[r];
    bool valid = (tok >= 0 && tok < vocab_size);
    const half* src_row = valid ? (embed_w + (int64_t)tok * hidden_dim) : nullptr;
    if (vec_mode == 4) {
        int32_t d4 = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
        int32_t d4_lim = hidden_dim >> 2;
        if (d4 < d4_lim) {
            float4 xf;
            if (valid) {
                const uint2* x4 = reinterpret_cast<const uint2*>(src_row);
                uint2 raw = __ldcg(x4 + d4);
                float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
                float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
                xf = make_float4(f01.x, f01.y, f23.x, f23.y);
            } else {
                xf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            for (int32_t h = 0; h < hc_mult; ++h) {
                float4* dst4 = reinterpret_cast<float4*>(streams_f32 + (r * hc_mult + h) * hidden_dim);
                dst4[d4] = xf;
            }
        }
    } else if (vec_mode == 2) {
        int32_t d2 = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
        int32_t half_d = hidden_dim >> 1;
        if (d2 < half_d) {
            float2 xf = valid ? __half22float2(reinterpret_cast<const half2*>(src_row)[d2]) : make_float2(0.0f, 0.0f);
            for (int32_t h = 0; h < hc_mult; ++h) {
                float2* dst2 = reinterpret_cast<float2*>(streams_f32 + (r * hc_mult + h) * hidden_dim);
                dst2[d2] = xf;
            }
        }
    } else {
        int32_t d = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (d < hidden_dim) {
            float xv = valid ? __half2float(src_row[d]) : 0.0f;
            for (int32_t h = 0; h < hc_mult; ++h) {
                streams_f32[(r * hc_mult + h) * hidden_dim + d] = xv;
            }
        }
    }
    gr_pdl_trigger();
}

__global__ void gr_apply_f32_kernel(
    float* __restrict__ streams_f32,
    const half* __restrict__ sub_f16,
    const float* __restrict__ post_w,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t vec_mode)
{
    es_internal::es_pdl_wait();
    int64_t r = (int64_t)blockIdx.y;
    gr_pdl_wait();
    if (vec_mode == 4) {
        int32_t d4 = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
        int32_t d4_lim = hidden_dim >> 2;
        if (d4 < d4_lim) {
            const uint2* s4 = reinterpret_cast<const uint2*>(sub_f16 + r * hidden_dim);
            uint2 raw = __ldcg(s4 + d4);
            float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
            float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
            for (int32_t h = 0; h < hc_mult; ++h) {
                float pw = __ldcg(post_w + r * hc_mult + h);
                float4* dst4 = reinterpret_cast<float4*>(streams_f32 + (r * hc_mult + h) * hidden_dim);
                float4 cur = dst4[d4];
                cur.x = fmaf(pw, f01.x, cur.x);
                cur.y = fmaf(pw, f01.y, cur.y);
                cur.z = fmaf(pw, f23.x, cur.z);
                cur.w = fmaf(pw, f23.y, cur.w);
                dst4[d4] = cur;
            }
        }
    } else if (vec_mode == 2) {
        int32_t d2 = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
        int32_t half_d = hidden_dim >> 1;
        if (d2 < half_d) {
            const half2* s2 = reinterpret_cast<const half2*>(sub_f16 + r * hidden_dim);
            float2 sf = __half22float2(s2[d2]);
            for (int32_t h = 0; h < hc_mult; ++h) {
                float pw = post_w[r * hc_mult + h];
                float2* dst2 = reinterpret_cast<float2*>(streams_f32 + (r * hc_mult + h) * hidden_dim);
                float2 cur = dst2[d2];
                cur.x = fmaf(pw, sf.x, cur.x);
                cur.y = fmaf(pw, sf.y, cur.y);
                dst2[d2] = cur;
            }
        }
    } else {
        int32_t d = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (d < hidden_dim) {
            float sv = __half2float(sub_f16[r * hidden_dim + d]);
            for (int32_t h = 0; h < hc_mult; ++h) {
                float pw = post_w[r * hc_mult + h];
                int64_t idx = (r * hc_mult + h) * hidden_dim + d;
                streams_f32[idx] = fmaf(pw, sv, streams_f32[idx]);
            }
        }
    }
    gr_pdl_trigger();
}

__global__ void hc_collapse_f16_kernel(
    const float* __restrict__ streams_f32,
    const half* __restrict__ hc_norm_w,
    const half* __restrict__ down_w,
    const half* __restrict__ up_w,
    float rms_eps,
    half* __restrict__ out_f16,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank)
{
    extern __shared__ float smem[];
    float* sh_rmr = smem;
    float* sh_warps = smem + hc_mult;
    float* sh_t = smem + ((hc_mult + 9) & ~1);

    int r = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int num_warps = blockDim.x >> 5;

    const float* s_row = streams_f32 + (int64_t)r * hc_mult * hidden_dim;
    gr_compute_rmr(s_row, sh_rmr, sh_warps, hidden_dim, hc_mult, rms_eps);

    bool vec2_ok = ((hidden_dim & 1) == 0) &&
                   ((reinterpret_cast<uintptr_t>(s_row) & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(down_w) & 3) == 0) &&
                   (!hc_norm_w || ((reinterpret_cast<uintptr_t>(hc_norm_w) & 3) == 0));

    for (int j = warp; j < lowrank; j += num_warps) {
        const half* w_row = down_w + (int64_t)j * hc_mult * hidden_dim;
        float dot = 0.0f;
        if (vec2_ok && ((reinterpret_cast<uintptr_t>(w_row) & 3) == 0)) {
            int d2_lim = hidden_dim >> 1;
            for (int32_t h = 0; h < hc_mult; ++h) {
                float rmr = sh_rmr[h];
                const float2* s2 = reinterpret_cast<const float2*>(s_row + (int64_t)h * hidden_dim);
                const half2* w2 = reinterpret_cast<const half2*>(w_row + (int64_t)h * hidden_dim);
                const half2* nw2 = hc_norm_w ? reinterpret_cast<const half2*>(hc_norm_w + (int64_t)h * hidden_dim) : nullptr;
                float h_dot = 0.0f;
                for (int c = lane; c < d2_lim; c += 32) {
                    float2 sv = s2[c];
                    float2 wv = __half22float2(w2[c]);
                    float2 nw = nw2 ? __half22float2(nw2[c]) : make_float2(0.0f, 0.0f);
                    float n0 = sv.x * (1.0f + nw.x);
                    float n1 = sv.y * (1.0f + nw.y);
                    h_dot = fmaf(n0, wv.x, fmaf(n1, wv.y, h_dot));
                }
                dot = fmaf(rmr, h_dot, dot);
            }
        } else {
            for (int32_t h = 0; h < hc_mult; ++h) {
                float rmr = sh_rmr[h];
                const float* sh = s_row + (int64_t)h * hidden_dim;
                const half* wh = w_row + (int64_t)h * hidden_dim;
                const half* nwh = hc_norm_w ? (hc_norm_w + (int64_t)h * hidden_dim) : nullptr;
                float h_dot = 0.0f;
                for (int d = lane; d < hidden_dim; d += 32) {
                    float nw = nwh ? (1.0f + __half2float(nwh[d])) : 1.0f;
                    h_dot = fmaf(sh[d] * nw, __half2float(wh[d]), h_dot);
                }
                dot = fmaf(rmr, h_dot, dot);
            }
        }
        dot = gr_warp_sum(dot);
        if (lane == 0) {
            float scaled = dot / (float)hc_mult;
            sh_t[j] = scaled / (1.0f + expf(-scaled));
        }
    }
    __syncthreads();

    int d = (int)blockIdx.x * blockDim.x + tid;
    if (d >= hidden_dim) return;

    bool vec2_lr = ((lowrank & 1) == 0) && ((reinterpret_cast<uintptr_t>(up_w) & 3) == 0);
    int lr2 = lowrank >> 1;
    float mixed_sum = 0.0f;

    for (int32_t h = 0; h < hc_mult; ++h) {
        const half* up_row = up_w + ((int64_t)h * hidden_dim + d) * lowrank;
        float g_acc = 0.0f;
        if (vec2_lr) {
            const half2* u2 = reinterpret_cast<const half2*>(up_row);
            const float2* t2 = reinterpret_cast<const float2*>(sh_t);
            for (int i = 0; i < lr2; ++i) {
                float2 uv = __half22float2(u2[i]);
                float2 tv = t2[i];
                g_acc = fmaf(tv.x, uv.x, fmaf(tv.y, uv.y, g_acc));
            }
        } else {
            for (int i = 0; i < lowrank; ++i) {
                g_acc = fmaf(sh_t[i], __half2float(up_row[i]), g_acc);
            }
        }
        float gate = 1.0f / (1.0f + expf(-g_acc));
        float nw = hc_norm_w ? (1.0f + __half2float(hc_norm_w[(int64_t)h * hidden_dim + d])) : 1.0f;
        float normed = s_row[(int64_t)h * hidden_dim + d] * sh_rmr[h] * nw;
        mixed_sum = fmaf(gate, normed, mixed_sum);
    }

    out_f16[(int64_t)r * hidden_dim + d] = __float2half_rn(mixed_sum / (float)hc_mult);
}

static void* ensure_hc_collapse_dots_scratch(size_t need_bytes, cudaStream_t stream) {
    static es_internal::EsStreamBufSlot slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams] = {};
    static es_internal::EsRetiredBuf* retired[es_internal::kEsMaxDevices] = {};
    static std::mutex mu;
    size_t alloc_bytes = gr_align256(need_bytes);
    return es_internal::es_get_stream_buf_slot<uint8_t>(
        slots, retired, mu, nullptr, 0, alloc_bytes, false, stream);
}

}  // namespace

GrStaticBufs get_gr_static_bufs(cudaStream_t stream) {
    GrStaticBufs b = {};
    GrStaticScratch* s = get_gr_static_scratch(stream);
    if (s != nullptr) {
        b.norm_s_f16 = s->norm_s_f16;
        b.down_partials = s->down_partials;
        b.t_f16 = s->t_f16;
        b.inject_f32 = s->inject_f32;
        b.splitk_done = s->splitk_done;
        b.norm_s_i8 = s->norm_s_i8;
        b.norm_s_sc = s->norm_s_sc;
    }
    return b;
}

static std::mutex g_gr_ws_retired_mu;
static es_internal::EsRetiredBuf* g_gr_ws_retired[es_internal::kEsMaxDevices] = {};

struct GrWorkspacePool {
    std::mutex mu;
    GrWorkspace* pool = new GrWorkspace[es_internal::kEsMaxDevices * es_internal::kEsMaxStreams]();
};

static GrWorkspacePool& gr_workspace_pool() {
    static GrWorkspacePool* p = new GrWorkspacePool();
    return *p;
}

GrWorkspace* gr_workspace(cudaStream_t stream) {
    auto& wp = gr_workspace_pool();
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= es_internal::kEsMaxDevices) {
        dev = 0;
    }
    GrWorkspace* dev_slots = wp.pool + (size_t)dev * es_internal::kEsMaxStreams;
    std::lock_guard<std::mutex> lock(wp.mu);
    int free_idx = -1;
    for (int i = 0; i < es_internal::kEsMaxStreams; ++i) {
        if (dev_slots[i].valid) {
            if (dev_slots[i].stream == stream) {
                return &dev_slots[i];
            }
        } else if (free_idx < 0) {
            free_idx = i;
        }
    }
    if (free_idx >= 0) {
        dev_slots[free_idx].valid = true;
        dev_slots[free_idx].stream = stream;
        return &dev_slots[free_idx];
    }
    return nullptr;
}

bool gr_stream_is_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &st) != cudaSuccess) {
        (void)cudaGetLastError();
        return true;
    }
    return st != cudaStreamCaptureStatusNone;
}

void* gr_ensure_workspace_locked(GrWorkspace& ws, size_t need_bytes, cudaStream_t stream) {
    const bool capturing = gr_stream_is_capturing(stream);
    if (ws.dev_buf && ws.dev_cap >= need_bytes) {
        if (capturing) ws.pinned_by_graph = true;
        return ws.dev_buf;
    }
    if (capturing) {
        return nullptr;
    }
    size_t alloc_bytes = gr_align256(need_bytes);
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, alloc_bytes) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    if (ws.dev_buf) {
        cudaError_t sync_err = (ws.stream == stream)
            ? cudaStreamSynchronize(stream)
            : cudaDeviceSynchronize();
        if (sync_err != cudaSuccess) {
            cudaGetLastError();
            cudaFree(ptr);
            return nullptr;
        }
        if (ws.pinned_by_graph) {
            int dev = 0;
            if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= es_internal::kEsMaxDevices) {
                dev = 0;
            }
            std::lock_guard<std::mutex> retired_lock(g_gr_ws_retired_mu);
            g_gr_ws_retired[dev] = new es_internal::EsRetiredBuf{ws.dev_buf, g_gr_ws_retired[dev]};
        } else {
            cudaFree(ws.dev_buf);
        }
    }
    ws.dev_buf = ptr;
    ws.dev_cap = alloc_bytes;
    ws.pinned_by_graph = false;
    return ws.dev_buf;
}

cublasHandle_t gr_ensure_cublas_locked(GrWorkspace& ws, cudaStream_t stream) {
    if (!ws.cublas) {
        if (gr_stream_is_capturing(stream)) {
            return nullptr;
        }
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
            return nullptr;
        }
        cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
        ws.cublas = h;
    }
    if (cublasSetStream(ws.cublas, stream) != CUBLAS_STATUS_SUCCESS) {
        return nullptr;
    }
    return ws.cublas;
}

extern "C" {

es_status_t es_hc_expand_f32(
    const void* x_f16, float* streams_f32, int32_t rows, int32_t hidden_dim,
    int32_t hc_mult, es_stream_t stream)
{
    if (!x_f16 || !streams_f32 || hidden_dim <= 0 || hc_mult <= 0) return ES_ERR_INVALID_ARG;
    if (rows <= 0) return ES_OK;
    int32_t vec_mode = 1;
    if (rows >= 16 && (hidden_dim & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(x_f16) & 7) == 0 &&
        (reinterpret_cast<uintptr_t>(streams_f32) & 15) == 0) {
        vec_mode = 4;
    } else if ((hidden_dim & 1) == 0 &&
               (reinterpret_cast<uintptr_t>(x_f16) & 3) == 0 &&
               (reinterpret_cast<uintptr_t>(streams_f32) & 7) == 0) {
        vec_mode = 2;
    }
    int32_t work = (vec_mode == 4) ? (hidden_dim >> 2) : (vec_mode == 2 ? (hidden_dim >> 1) : hidden_dim);
    int threads = 256;
    dim3 grid((unsigned)((work + threads - 1) / threads), (unsigned)rows, 1);
    return launch_kernel_pdl(
               hc_expand_f32_kernel, grid, dim3((unsigned)threads), 0, (cudaStream_t)stream,
               (const half*)x_f16, streams_f32, rows, hidden_dim, hc_mult, vec_mode) == cudaSuccess
               ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_embed_hc_expand_f32(
    const int32_t* d_token_ids, const void* embed_w, float* streams_f32,
    int32_t rows, int32_t hidden_dim, int32_t vocab_size,
    int32_t hc_mult, es_stream_t stream)
{
    if (!d_token_ids || !embed_w || !streams_f32 || hidden_dim <= 0 || vocab_size <= 0 || hc_mult <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    int32_t vec_mode = 1;
    if ((hidden_dim & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(embed_w) & 7) == 0 &&
        (reinterpret_cast<uintptr_t>(streams_f32) & 15) == 0) {
        vec_mode = 4;
    } else if ((hidden_dim & 1) == 0 &&
               (reinterpret_cast<uintptr_t>(embed_w) & 3) == 0 &&
               (reinterpret_cast<uintptr_t>(streams_f32) & 7) == 0) {
        vec_mode = 2;
    }
    int32_t work = (vec_mode == 4) ? (hidden_dim >> 2) : (vec_mode == 2 ? (hidden_dim >> 1) : hidden_dim);
    int threads = 256;
    dim3 grid((unsigned)((work + threads - 1) / threads), (unsigned)rows, 1);
    return launch_kernel_pdl(
               embed_hc_expand_f32_kernel, grid, dim3((unsigned)threads), 0, (cudaStream_t)stream,
               d_token_ids, (const half*)embed_w, streams_f32, hidden_dim, vocab_size, hc_mult, vec_mode) == cudaSuccess
               ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_gr_apply_f32(
    float* streams_f32, const void* sub_f16, const float* post_w,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, es_stream_t stream)
{
    if (!streams_f32 || !sub_f16 || !post_w || hidden_dim <= 0 || hc_mult <= 0) return ES_ERR_INVALID_ARG;
    if (rows <= 0) return ES_OK;
    int32_t vec_mode = 1;
    if (rows >= 16 && (hidden_dim & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(sub_f16) & 7) == 0 &&
        (reinterpret_cast<uintptr_t>(streams_f32) & 15) == 0) {
        vec_mode = 4;
    } else if ((hidden_dim & 1) == 0 &&
               (reinterpret_cast<uintptr_t>(sub_f16) & 3) == 0 &&
               (reinterpret_cast<uintptr_t>(streams_f32) & 7) == 0) {
        vec_mode = 2;
    }
    int32_t work = (vec_mode == 4) ? (hidden_dim >> 2) : (vec_mode == 2 ? (hidden_dim >> 1) : hidden_dim);
    int threads = 256;
    dim3 grid((unsigned)((work + threads - 1) / threads), (unsigned)rows, 1);
    return launch_kernel_pdl(
               gr_apply_f32_kernel, grid, dim3((unsigned)threads), 0, (cudaStream_t)stream,
               streams_f32, (const half*)sub_f16, post_w, hidden_dim, hc_mult, vec_mode) == cudaSuccess
               ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_hc_collapse_f16(
    const float* streams_f32, const void* hc_norm_w, const void* down_w,
    const void* up_w, float rms_eps, void* out_f16, int32_t rows,
    int32_t hidden_dim, int32_t hc_mult, int32_t lowrank, es_stream_t stream)
{
    if (!streams_f32 || !down_w || !up_w || !out_f16 ||
        hidden_dim <= 0 || hc_mult <= 0 || lowrank <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    int64_t k_hc = (int64_t)hc_mult * hidden_dim;
    if (rows <= GR_SMALL_MAX_ROWS && k_hc <= GR_DECODE_MAX_K && lowrank <= GR_DECODE_MAX_M) {
        return gr_launch_decode_fast_path(
            streams_f32, hc_norm_w, down_w, up_w, nullptr, rms_eps,
            nullptr, out_f16, nullptr,
            rows, hidden_dim, hc_mult, lowrank, (cudaStream_t)stream);
    }
    if (rows > GR_SMALL_MAX_ROWS) {
        size_t dots_bytes = (size_t)rows * (size_t)(lowrank + hc_mult) * sizeof(float);
        void* dots_scratch = ensure_hc_collapse_dots_scratch(dots_bytes, (cudaStream_t)stream);
        if (dots_scratch) {
            return es_gr_mix_f32(
                streams_f32, hc_norm_w, down_w, up_w, nullptr, rms_eps,
                nullptr, out_f16, dots_scratch,
                rows, hidden_dim, hc_mult, lowrank, stream);
        }
    }
    size_t smem = (size_t)(((hc_mult + 9) & ~1) + lowrank) * sizeof(float);
    if (smem > 48000) {
        cudaFuncSetAttribute(hc_collapse_f16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    }
    dim3 grid((unsigned)((hidden_dim + 255) / 256), (unsigned)rows, 1);
    hc_collapse_f16_kernel<<<grid, 256, smem, (cudaStream_t)stream>>>(
        streams_f32, (const half*)hc_norm_w, (const half*)down_w, (const half*)up_w,
        rms_eps, (half*)out_f16, hidden_dim, hc_mult, lowrank);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_gr_mix_prewarm_scratch(es_stream_t stream) {
    cudaStream_t cu_stream = (cudaStream_t)stream;
    GrStaticScratch* s = get_gr_static_scratch(cu_stream);
    if (s == nullptr || s->norm_s_f16 == nullptr || s->down_partials == nullptr ||
        s->t_f16 == nullptr || s->inject_f32 == nullptr || s->splitk_done == nullptr) {
        return ES_ERR_CUDA;
    }
    if (!gr_prewarm_verify16_scratch(cu_stream)) {
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

}  // extern "C"

namespace es_internal {

bool gr_mix_has_active_streams(int dev) {
    if (dev < 0 || dev >= kEsMaxDevices) return false;
    auto& wp = gr_workspace_pool();
    std::lock_guard<std::mutex> lock(wp.mu);
    GrWorkspace* dev_slots = wp.pool + (size_t)dev * kEsMaxStreams;
    for (int i = 0; i < kEsMaxStreams; ++i) {
        if (dev_slots[i].valid) return true;
    }
    return false;
}

void release_gr_mix_runtime_stream(cudaStream_t s) {
    if (!s) return;
    (void)cudaStreamSynchronize(s);
    struct PendingBuf {
        int dev;
        void* ptr;
    };
    cublasHandle_t to_destroy[kEsMaxDevices * kEsMaxStreams];
    PendingBuf to_free[kEsMaxDevices * kEsMaxStreams];
    int n_destroy = 0;
    int n_free = 0;
    bool drain_dev[kEsMaxDevices] = {};
    {
        auto& wp = gr_workspace_pool();
        std::lock_guard<std::mutex> lock(wp.mu);
        for (int dev = 0; dev < kEsMaxDevices; ++dev) {
            GrWorkspace* dev_slots = wp.pool + (size_t)dev * kEsMaxStreams;
            bool any_active = false;
            bool touched = false;
            for (int i = 0; i < kEsMaxStreams; ++i) {
                if (!dev_slots[i].valid) continue;
                if (dev_slots[i].stream == s) {
                    touched = true;
                    std::lock_guard<std::mutex> ws_lock(dev_slots[i].mu);
                    if (dev_slots[i].cublas && n_destroy < kEsMaxDevices * kEsMaxStreams) {
                        to_destroy[n_destroy++] = dev_slots[i].cublas;
                    }
                    dev_slots[i].cublas = nullptr;
                    if (dev_slots[i].dev_buf) {
                        if (dev_slots[i].pinned_by_graph) {
                            std::lock_guard<std::mutex> rlock(g_gr_ws_retired_mu);
                            g_gr_ws_retired[dev] = new EsRetiredBuf{dev_slots[i].dev_buf, g_gr_ws_retired[dev]};
                        } else if (n_free < kEsMaxDevices * kEsMaxStreams) {
                            to_free[n_free++] = {dev, dev_slots[i].dev_buf};
                        }
                    }
                    dev_slots[i].dev_buf = nullptr;
                    dev_slots[i].dev_cap = 0;
                    dev_slots[i].pinned_by_graph = false;
                    dev_slots[i].stream = nullptr;
                    dev_slots[i].valid = false;
                } else {
                    any_active = true;
                }
            }
            if (touched && !any_active) {
                drain_dev[dev] = true;
            }
        }
    }
    for (int i = 0; i < n_destroy; ++i) {
        cublasDestroy(to_destroy[i]);
    }
    for (int i = 0; i < n_free; ++i) {
        es_free_buf_on_dev(to_free[i].dev, to_free[i].ptr);
    }
    for (int dev = 0; dev < kEsMaxDevices; ++dev) {
        if (drain_dev[dev]) {
            (void)es_drain_retired_bufs_device_wide(g_gr_ws_retired, g_gr_ws_retired_mu, dev);
        }
    }
}

}  // namespace es_internal
