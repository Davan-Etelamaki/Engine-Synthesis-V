#include "common/es_l2_hint.cuh"
#include "gemv/exl3_wide/gemv_wide_common.cuh"
#include <atomic>
#include <mutex>


namespace {

inline constexpr int32_t TOPK_BATCH_MAX_ROWS = 16;
inline constexpr int32_t TOPK_BATCH_MAX_K = 64;
inline constexpr int32_t TOPK_BATCH_MAX_CTAS = 64;
inline constexpr int32_t TOPK_BATCH_SH_X_MAX = 4096;

struct LmTopkBatchScratch {
    float* d_vals = nullptr;   // [TOPK_BATCH_MAX_ROWS * TOPK_BATCH_MAX_CTAS * TOPK_BATCH_MAX_K]
    int32_t* d_ids = nullptr;  // [TOPK_BATCH_MAX_ROWS * TOPK_BATCH_MAX_CTAS * TOPK_BATCH_MAX_K]
    std::atomic<bool> ready{false};
};

static LmTopkBatchScratch s_topk_batch_scratch[16];
static std::mutex s_topk_batch_scratch_mu;

static LmTopkBatchScratch* get_lm_topk_batch_scratch(cudaStream_t cu_stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        return nullptr;
    }
    LmTopkBatchScratch& sc = s_topk_batch_scratch[dev];
    if (sc.ready.load(std::memory_order_acquire)) {
        return &sc;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(s_topk_batch_scratch_mu);
    if (sc.ready.load(std::memory_order_relaxed)) {
        return &sc;
    }
    const size_t cap = (size_t)TOPK_BATCH_MAX_ROWS * (size_t)TOPK_BATCH_MAX_CTAS * (size_t)TOPK_BATCH_MAX_K;
    if (cudaMalloc(&sc.d_vals, cap * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.d_ids, cap * sizeof(int32_t)) != cudaSuccess) {
        (void)cudaGetLastError();
        if (sc.d_vals) { cudaFree(sc.d_vals); sc.d_vals = nullptr; }
        if (sc.d_ids) { cudaFree(sc.d_ids); sc.d_ids = nullptr; }
        return nullptr;
    }
    sc.ready.store(true, std::memory_order_release);
    return &sc;
}

__device__ __forceinline__ bool topk_batch_better(float va, int32_t ia, float vb, int32_t ib) {
    if (va != vb) return va > vb;
    if (ia < 0) return false;
    if (ib < 0) return true;
    return ia < ib;
}

__device__ __forceinline__ void topk_batch_merge_sorted(
    const float* a_v, const int32_t* a_i,
    const float* b_v, const int32_t* b_i,
    float* dst_v, int32_t* dst_i,
    int32_t k)
{
    int ia = 0;
    int ib = 0;
    for (int m = 0; m < k; ++m) {
        const float va = (ia < k) ? a_v[ia] : -INFINITY;
        const int32_t ida = (ia < k) ? a_i[ia] : -1;
        const float vb = (ib < k) ? b_v[ib] : -INFINITY;
        const int32_t idb = (ib < k) ? b_i[ib] : -1;
        if (topk_batch_better(va, ida, vb, idb)) {
            dst_v[m] = va;
            dst_i[m] = ida;
            ++ia;
        } else {
            dst_v[m] = vb;
            dst_i[m] = idb;
            ++ib;
        }
    }
}

__global__ __launch_bounds__(256)
void lm_head_screen_topk_batch_stage1_kernel(
    const half* __restrict__ x_f16,
    const half* __restrict__ w_f16,
    int32_t vocab,
    int32_t hidden,
    int32_t top_k,
    int32_t num_ctas_v,
    float* __restrict__ stage1_vals,
    int32_t* __restrict__ stage1_ids)
{
    __shared__ half sh_x[TOPK_BATCH_SH_X_MAX];
    __shared__ float sh_v[8][TOPK_BATCH_MAX_K];
    __shared__ int32_t sh_i[8][TOPK_BATCH_MAX_K];
    __shared__ float sh_tmp_v[4][TOPK_BATCH_MAX_K];
    __shared__ int32_t sh_tmp_i[4][TOPK_BATCH_MAX_K];

    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int32_t r = (int32_t)blockIdx.y;
    const int32_t cta = (int32_t)blockIdx.x;
    const half* x_row = x_f16 + (size_t)r * (size_t)hidden;

    const bool use_sh_x = (hidden <= TOPK_BATCH_SH_X_MAX);
    for (int k = lane; k < top_k; k += 32) {
        sh_v[warp][k] = -INFINITY;
        sh_i[warp][k] = -1;
    }
    es_internal::es_pdl_wait();
    if (use_sh_x) {
        for (int h = (int)threadIdx.x; h < hidden; h += 256) {
            sh_x[h] = x_row[h];
        }
    }
    __syncthreads();

    const half* x_src = use_sh_x ? sh_x : x_row;
    const bool x_vec_ok = ((hidden & 1) == 0) && ((((uintptr_t)x_src) & 3u) == 0u);
    const int32_t total_warps = num_ctas_v * 8;

    for (int32_t v = cta * 8 + warp; v < vocab; v += total_warps) {
        const half* w_row = w_f16 + (size_t)v * (size_t)hidden;
        float acc = 0.0f;
        if (x_vec_ok && ((((uintptr_t)w_row) & 3u) == 0u)) {
            const half2* x2 = reinterpret_cast<const half2*>(x_src);
            const half2* w2 = reinterpret_cast<const half2*>(w_row);
            const int32_t h2_n = hidden >> 1;
            for (int32_t h2 = lane; h2 < h2_n; h2 += 32) {
                const float2 xf = __half22float2(x2[h2]);
                const float2 wf = __half22float2(w2[h2]);
                acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
            }
        } else {
            for (int32_t h = lane; h < hidden; h += 32) {
                acc = fmaf(__half2float(x_src[h]), __half2float(w_row[h]), acc);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) {
            if (isnan(acc)) acc = -INFINITY;
            const int32_t last = top_k - 1;
            if (topk_batch_better(acc, v, sh_v[warp][last], sh_i[warp][last])) {
                int pos = last;
                while (pos > 0 && topk_batch_better(acc, v, sh_v[warp][pos - 1], sh_i[warp][pos - 1])) {
                    sh_v[warp][pos] = sh_v[warp][pos - 1];
                    sh_i[warp][pos] = sh_i[warp][pos - 1];
                    --pos;
                }
                sh_v[warp][pos] = acc;
                sh_i[warp][pos] = v;
            }
        }
    }
    __syncthreads();

    // 3-step tree merge of 8 sorted warp lists into sh_v[0] / sh_i[0].
    if (warp < 4 && lane == 0) {
        topk_batch_merge_sorted(sh_v[warp], sh_i[warp], sh_v[warp + 4], sh_i[warp + 4],
                                sh_tmp_v[warp], sh_tmp_i[warp], top_k);
    }
    __syncthreads();
    if (warp < 2 && lane == 0) {
        topk_batch_merge_sorted(sh_tmp_v[warp], sh_tmp_i[warp], sh_tmp_v[warp + 2], sh_tmp_i[warp + 2],
                                sh_v[warp], sh_i[warp], top_k);
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        topk_batch_merge_sorted(sh_v[0], sh_i[0], sh_v[1], sh_i[1],
                                sh_tmp_v[0], sh_tmp_i[0], top_k);
    }
    __syncthreads();

    if (warp == 0) {
        const size_t out_base = ((size_t)r * (size_t)num_ctas_v + (size_t)cta) * (size_t)top_k;
        for (int k = lane; k < top_k; k += 32) {
            stage1_vals[out_base + k] = sh_tmp_v[0][k];
            stage1_ids[out_base + k] = sh_tmp_i[0][k];
        }
    }
    es_internal::es_pdl_trigger();
}

__global__ __launch_bounds__(256)
void lm_head_screen_topk_batch_stage2_kernel(
    const float* __restrict__ stage1_vals,
    const int32_t* __restrict__ stage1_ids,
    int32_t num_ctas_v,
    int32_t top_k,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_logits)
{
    __shared__ float sh_v[8][TOPK_BATCH_MAX_K];
    __shared__ int32_t sh_i[8][TOPK_BATCH_MAX_K];
    __shared__ float sh_tmp_v[8][TOPK_BATCH_MAX_K];
    __shared__ int32_t sh_tmp_i[8][TOPK_BATCH_MAX_K];

    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int32_t r = (int32_t)blockIdx.x;
    const size_t row_base = (size_t)r * (size_t)num_ctas_v * (size_t)top_k;

    for (int k = lane; k < top_k; k += 32) {
        sh_v[warp][k] = -INFINITY;
        sh_i[warp][k] = -1;
    }
    __syncwarp();
    es_internal::es_pdl_wait();

    if (lane == 0) {
        for (int32_t c = warp; c < num_ctas_v; c += 8) {
            const float* src_v = stage1_vals + row_base + (size_t)c * (size_t)top_k;
            const int32_t* src_i = stage1_ids + row_base + (size_t)c * (size_t)top_k;
            topk_batch_merge_sorted(sh_v[warp], sh_i[warp], src_v, src_i,
                                    sh_tmp_v[warp], sh_tmp_i[warp], top_k);
            for (int k = 0; k < top_k; ++k) {
                sh_v[warp][k] = sh_tmp_v[warp][k];
                sh_i[warp][k] = sh_tmp_i[warp][k];
            }
        }
    }
    __syncthreads();

    if (warp < 4 && lane == 0) {
        topk_batch_merge_sorted(sh_v[warp], sh_i[warp], sh_v[warp + 4], sh_i[warp + 4],
                                sh_tmp_v[warp], sh_tmp_i[warp], top_k);
    }
    __syncthreads();
    if (warp < 2 && lane == 0) {
        topk_batch_merge_sorted(sh_tmp_v[warp], sh_tmp_i[warp], sh_tmp_v[warp + 2], sh_tmp_i[warp + 2],
                                sh_v[warp], sh_i[warp], top_k);
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        topk_batch_merge_sorted(sh_v[0], sh_i[0], sh_v[1], sh_i[1],
                                sh_tmp_v[0], sh_tmp_i[0], top_k);
    }
    __syncthreads();

    if (warp == 0) {
        const size_t out_base = (size_t)r * (size_t)top_k;
        for (int k = lane; k < top_k; k += 32) {
            out_ids[out_base + k] = sh_tmp_i[0][k];
            out_logits[out_base + k] = sh_tmp_v[0][k];
        }
    }
    es_internal::es_pdl_trigger();
}

}  // namespace

extern "C" int es_lm_head_screen_topk_batch_f16(
    int* out_ids,
    float* out_logits,
    const void* x_f16,
    const void* w_f16,
    int rows,
    int vocab,
    int hidden,
    int top_k,
    es_stream_t stream)
{
    if (!out_ids || !out_logits || !x_f16 || !w_f16 ||
        rows <= 0 || rows > TOPK_BATCH_MAX_ROWS ||
        vocab <= 0 || hidden <= 0 ||
        top_k < 1 || top_k > TOPK_BATCH_MAX_K) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = (cudaStream_t)stream;
    LmTopkBatchScratch* sc = get_lm_topk_batch_scratch(cu_stream);
    if (!sc) return ES_ERR_CUDA;
    int32_t num_ctas_v = (vocab + 255) / 256;
    if (num_ctas_v < 1) num_ctas_v = 1;
    if (num_ctas_v > TOPK_BATCH_MAX_CTAS) num_ctas_v = TOPK_BATCH_MAX_CTAS;

    lm_head_screen_topk_batch_stage1_kernel<<<dim3((unsigned)num_ctas_v, (unsigned)rows, 1), 256, 0, cu_stream>>>(
        (const half*)x_f16, (const half*)w_f16,
        vocab, hidden, top_k, num_ctas_v,
        sc->d_vals, sc->d_ids);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    lm_head_screen_topk_batch_stage2_kernel<<<dim3((unsigned)rows, 1, 1), 256, 0, cu_stream>>>(
        sc->d_vals, sc->d_ids, num_ctas_v, top_k,
        out_ids, out_logits);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}
