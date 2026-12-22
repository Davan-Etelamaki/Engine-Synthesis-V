// Clean-room CUDA kernels for DFlash2 32K draft LM head GEMV/GEMM and presence penalty.
// Supports both sm_89 and sm_120a targets with zero per-thread local stack usage.

#include "dflash2_common.cuh"
#include "common/es_pdl.cuh"
#include <atomic>

namespace {

// ============================================================================
// 3. Multi-row 32K INT8 Draft LM Head GEMV/GEMM (DP4A, 4/8-row weight reuse)
// ============================================================================
constexpr int kDraft32kMaxK = 8192;
constexpr int kDraft32kRowTile4 = 4;
constexpr int kDraft32kRowTile8 = 8;
constexpr int kDraft32kMaxK8 = 4096;

static int dflash2_device_sm_count() {
    static std::atomic<int> cached[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 128;
    int v = cached[dev].load(std::memory_order_relaxed);
    if (v > 0) return v;
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
        sms = 128;
    }
    cached[dev].store(sms, std::memory_order_relaxed);
    return sms;
}

template <int ROW_TILE>
__global__ __launch_bounds__(256, 4) void dflash2_draft_lm_head_32k_f16_kernel(
    const half* __restrict__ x_f16,
    const int8_t* __restrict__ draft_w_i8,
    const half* __restrict__ draft_scales_f16,
    half* __restrict__ out_logits_f16,
    int32_t rows,
    int32_t k_dim,
    int32_t draft_vocab_n)
{
    extern __shared__ char smem_raw[];
    const int k_words = k_dim >> 2;
    const int num_groups = k_dim >> 7;
    int32_t* sh_xq = reinterpret_cast<int32_t*>(smem_raw);
    float* sh_xs = reinterpret_cast<float*>(sh_xq + ROW_TILE * k_words);

    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int sub = lane >> 3;
    const int pos = lane & 7;
    const int r_base = (int)blockIdx.y * ROW_TILE;
    const int r_cnt = ((rows - r_base) < ROW_TILE) ? (rows - r_base) : ROW_TILE;

    // Warm L2 with the first weight row before PDL wait while producer finishes x_f16.
    const int32_t d0 = (int32_t)blockIdx.x * 8 + warp;
    if (r_cnt > 0 && d0 < draft_vocab_n && sub < num_groups) {
        const int8_t* p0 = draft_w_i8 + (size_t)d0 * (size_t)k_dim + (size_t)sub * 128 + (size_t)pos * 16;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p0));
    }

    es_internal::es_pdl_wait();

    if (r_cnt > 0) {
        const int total_rg = r_cnt * num_groups;
        for (int idx = warp; idx < total_rg; idx += 8) {
            const int r = idx / num_groups;
            const int g = idx - r * num_groups;
            const half* x_row = x_f16 + (size_t)(r_base + r) * (size_t)k_dim;
            const uint2 raw = reinterpret_cast<const uint2*>(x_row + g * 128)[lane];
            const half2 h0 = *reinterpret_cast<const half2*>(&raw.x);
            const half2 h1 = *reinterpret_cast<const half2*>(&raw.y);
            const float2 lo = __half22float2(h0);
            const float2 hi = __half22float2(h1);
            float mx = fmaxf(fmaxf(fabsf(lo.x), fabsf(lo.y)), fmaxf(fabsf(hi.x), fabsf(hi.y)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            }
            const float xs = mx / 127.0f;
            const float inv_xs = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
            auto q8 = [&](float v) -> uint32_t {
                int q = __float2int_rn(v * inv_xs);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                return (uint32_t)(q & 0xFF);
            };
            sh_xq[r * k_words + g * 32 + lane] =
                (int32_t)(q8(lo.x) | (q8(lo.y) << 8) | (q8(hi.x) << 16) | (q8(hi.y) << 24));
            if (lane == 0) {
                sh_xs[r * num_groups + g] = xs;
            }
        }
        __syncthreads();

        const int32_t total_warps = (int32_t)gridDim.x * 8;
        for (int32_t d = d0; d < draft_vocab_n; d += total_warps) {
            const int8_t* w_row = draft_w_i8 + (size_t)d * (size_t)k_dim;
            const half* s_row = draft_scales_f16 + (size_t)d * (size_t)num_groups;
            float acc[ROW_TILE];
            #pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                acc[r] = 0.0f;
            }

            // 2-stage register software pipeline over K-groups (4 groups = 512 elements per step)
            int g_cur = sub;
            int4 wv_cur = {0, 0, 0, 0};
            float ws_cur = 0.0f;
            if (g_cur < num_groups) {
                wv_cur = __ldcs(reinterpret_cast<const int4*>(w_row + (size_t)g_cur * 128) + pos);
                ws_cur = __half2float(__ldg(&s_row[g_cur]));
            }

            for (int g_base = 0; g_base < num_groups; g_base += 4) {
                const int g_nxt = g_base + 4 + sub;
                int4 wv_nxt = {0, 0, 0, 0};
                float ws_nxt = 0.0f;
                if (g_nxt < num_groups) {
                    wv_nxt = __ldcs(reinterpret_cast<const int4*>(w_row + (size_t)g_nxt * 128) + pos);
                    ws_nxt = __half2float(__ldg(&s_row[g_nxt]));
                }

                if (g_cur < num_groups) {
                    #pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const int re = (r < r_cnt) ? r : (r_cnt - 1);
                        const int4 xv = reinterpret_cast<const int4*>(&sh_xq[re * k_words + g_cur * 32])[pos];
                        int32_t dp = __dp4a(wv_cur.x, xv.x, 0);
                        dp = __dp4a(wv_cur.y, xv.y, dp);
                        dp = __dp4a(wv_cur.z, xv.z, dp);
                        dp = __dp4a(wv_cur.w, xv.w, dp);
                        acc[r] = fmaf((float)dp, ws_cur * sh_xs[re * num_groups + g_cur], acc[r]);
                    }
                }

                g_cur = g_nxt;
                wv_cur = wv_nxt;
                ws_cur = ws_nxt;
            }

            #pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                if (r >= r_cnt) break;
                acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 1);
                acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 2);
                acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 4);
                acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 8);
                acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 16);
                if (lane == 0) {
                    out_logits_f16[(size_t)(r_base + r) * (size_t)draft_vocab_n + (size_t)d] =
                        __float2half_rn(acc[r]);
                }
            }
        }
    }

    es_internal::es_pdl_trigger();
}


}  // namespace

// ============================================================================
// Extern "C" Launch Entry Points
// ============================================================================

extern "C" es_status_t es_dflash2_draft_lm_head_32k_f16(
    const void* x_f16, const int8_t* draft_w_i8, const void* draft_scales_f16, void* out_logits_f16,
    int32_t rows, int32_t k_dim, int32_t draft_vocab_n, es_stream_t stream)
{
    if (!x_f16 || !draft_w_i8 || !draft_scales_f16 || !out_logits_f16 ||
        rows <= 0 || k_dim <= 0 || (k_dim & 127) != 0 || k_dim > kDraft32kMaxK || draft_vocab_n <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    int32_t grid_x = (draft_vocab_n + 7) >> 3;
    const int32_t max_persistent = dflash2_device_sm_count() * 4;
    if (grid_x > max_persistent) grid_x = max_persistent;
    if (grid_x < 1) grid_x = 1;
    const cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    cudaError_t err;
    if (rows >= 5 && k_dim <= kDraft32kMaxK8) {
        const int32_t grid_y = (rows + kDraft32kRowTile8 - 1) / kDraft32kRowTile8;
        const size_t smem_bytes =
            (size_t)kDraft32kRowTile8 * (size_t)(k_dim >> 2) * sizeof(int32_t) +
            (size_t)kDraft32kRowTile8 * (size_t)(k_dim >> 7) * sizeof(float);
        err = es_internal::launch_kernel_pdl(
            dflash2_draft_lm_head_32k_f16_kernel<kDraft32kRowTile8>,
            dim3((unsigned)grid_x, (unsigned)grid_y, 1), dim3(256, 1, 1), smem_bytes, cu_stream,
            reinterpret_cast<const half*>(x_f16), draft_w_i8,
            reinterpret_cast<const half*>(draft_scales_f16), reinterpret_cast<half*>(out_logits_f16),
            rows, k_dim, draft_vocab_n);
    } else {
        const int32_t grid_y = (rows + kDraft32kRowTile4 - 1) / kDraft32kRowTile4;
        const size_t smem_bytes =
            (size_t)kDraft32kRowTile4 * (size_t)(k_dim >> 2) * sizeof(int32_t) +
            (size_t)kDraft32kRowTile4 * (size_t)(k_dim >> 7) * sizeof(float);
        err = es_internal::launch_kernel_pdl(
            dflash2_draft_lm_head_32k_f16_kernel<kDraft32kRowTile4>,
            dim3((unsigned)grid_x, (unsigned)grid_y, 1), dim3(256, 1, 1), smem_bytes, cu_stream,
            reinterpret_cast<const half*>(x_f16), draft_w_i8,
            reinterpret_cast<const half*>(draft_scales_f16), reinterpret_cast<half*>(out_logits_f16),
            rows, k_dim, draft_vocab_n);
    }
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}


__global__ __launch_bounds__(256) void dflash2_apply_presence_penalty_f16_kernel(
    half* __restrict__ logits_f16,
    const int32_t* __restrict__ d_unique_ids,
    const int32_t* __restrict__ d_count,
    const float* __restrict__ d_penalty,
    int32_t rows,
    int32_t eff_vocab,
    int32_t short_vocab)
{
    es_internal::es_pdl_wait();
    const int32_t row = (int32_t)blockIdx.y;
    const int32_t n = (d_count != nullptr) ? d_count[0] : 0;
    const float pen = (d_penalty != nullptr) ? d_penalty[0] : 0.0f;
    if (row < rows && n > 0 && pen != 0.0f) {
        const int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
        const int64_t n64 = (int64_t)n;
        for (int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
             idx < n64;
             idx += stride) {
            const int32_t tok = d_unique_ids[idx];
            int32_t col = -1;
            if (short_vocab == 98688) {
                if (tok >= 0 && tok < 98304) {
                    col = tok;
                } else if (tok >= 247936 && tok < 248320) {
                    col = 98304 + (tok - 247936);
                }
            } else if (short_vocab > 32) {
                const int32_t base_cov = short_vocab - 32;
                if (tok >= 0 && tok < base_cov) {
                    col = tok;
                } else if (tok >= 248044 && tok < 248076) {
                    col = base_cov + (tok - 248044);
                }
            } else if (tok >= 0 && tok < eff_vocab) {
                col = tok;
            }
            if (col >= 0 && col < eff_vocab) {
                const int64_t off = (int64_t)row * (int64_t)eff_vocab + (int64_t)col;
                const float v = __half2float(logits_f16[off]) - pen;
                logits_f16[off] = __float2half_rn(v);
            }
        }
    }
    es_internal::es_pdl_trigger();
}

extern "C" int es_dflash2_apply_presence_penalty_f16(
    void* logits_f16,
    const int32_t* d_unique_ids,
    const int32_t* d_count,
    const float* d_penalty,
    int32_t rows,
    int32_t eff_vocab,
    int32_t short_vocab,
    es_stream_t stream)
{
    if (logits_f16 == nullptr || d_unique_ids == nullptr || d_count == nullptr ||
        d_penalty == nullptr || rows <= 0 || eff_vocab <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    const cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const dim3 grid(16u, (unsigned)rows, 1u);
    const dim3 block(256u, 1u, 1u);
    return (int)es_internal::launch_kernel_pdl(
        dflash2_apply_presence_penalty_f16_kernel, grid, block, 0, cu_stream,
        reinterpret_cast<half*>(logits_f16), d_unique_ids, d_count, d_penalty,
        rows, eff_vocab, short_vocab);
}
