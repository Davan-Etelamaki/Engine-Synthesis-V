#include "common/es_l2_hint.cuh"
#include "gemv/gemv_wide_common.cuh"
#include <atomic>
#include <mutex>

namespace {

inline constexpr int32_t DRAFT_CTRL_START = 248044;
inline constexpr int32_t DRAFT_CTRL_COUNT = 32;
inline constexpr int32_t DRAFT_MAX_CTAS = 256;
inline constexpr int32_t DRAFT_MAX_SUPP = 1024;
inline constexpr int32_t DRAFT_SUPP_CTAS = 32;
inline constexpr int32_t DRAFT_MAX_K = 8192;

inline constexpr int32_t SCREEN_MAX_ROWS = 16;
inline constexpr int32_t SCREEN_MAX_BLOCKS = 4096;
inline constexpr int32_t SCREEN_RESCORE_CTAS = 128;

struct LmScreenScratch {
    float* d_block_u = nullptr;      // [SCREEN_MAX_ROWS * SCREEN_MAX_BLOCKS]
    float* d_block_l = nullptr;      // [SCREEN_MAX_ROWS * SCREEN_MAX_BLOCKS]
    int32_t* d_surv_blocks = nullptr;// [SCREEN_MAX_ROWS * SCREEN_MAX_BLOCKS]
    int32_t* d_num_surv = nullptr;   // [SCREEN_MAX_ROWS]
    uint64_t* d_best_key = nullptr;  // [SCREEN_MAX_ROWS]
    int32_t* d_done_cnt = nullptr;   // [SCREEN_MAX_ROWS]
    int32_t* d_xq_e = nullptr;       // [SCREEN_MAX_ROWS * (DRAFT_MAX_K / 8)]
    int32_t* d_xq_o = nullptr;       // [SCREEN_MAX_ROWS * (DRAFT_MAX_K / 8)]
    float* d_xs = nullptr;           // [SCREEN_MAX_ROWS * (DRAFT_MAX_K / 128)]
    float* d_sx2 = nullptr;          // [SCREEN_MAX_ROWS * (DRAFT_MAX_K / 128)]
    int32_t* d_sx_q = nullptr;       // [SCREEN_MAX_ROWS * (DRAFT_MAX_K / 128)]
    float* d_red_vals = nullptr;     // [DRAFT_MAX_CTAS + DRAFT_MAX_SUPP]
    int32_t* d_red_idxs = nullptr;   // [DRAFT_MAX_CTAS + DRAFT_MAX_SUPP]
    std::atomic<bool> ready{false};
};

static LmScreenScratch s_screen_scratch[16];
static std::mutex s_screen_scratch_mu;

static LmScreenScratch* get_lm_screen_scratch() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
    LmScreenScratch& sc = s_screen_scratch[dev];
    if (sc.ready.load(std::memory_order_acquire)) return &sc;
    std::lock_guard<std::mutex> lock(s_screen_scratch_mu);
    if (sc.ready.load(std::memory_order_relaxed)) return &sc;
    const size_t blk_cap = (size_t)SCREEN_MAX_ROWS * (size_t)SCREEN_MAX_BLOCKS;
    const size_t q_cap = (size_t)SCREEN_MAX_ROWS * (size_t)(DRAFT_MAX_K / 8);
    const size_t g_cap = (size_t)SCREEN_MAX_ROWS * (size_t)(DRAFT_MAX_K / 128);
    const size_t red_cap = (size_t)(DRAFT_MAX_CTAS + DRAFT_MAX_SUPP);
    if (cudaMalloc(&sc.d_block_u, blk_cap * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.d_block_l, blk_cap * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.d_surv_blocks, blk_cap * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&sc.d_num_surv, (size_t)SCREEN_MAX_ROWS * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&sc.d_best_key, (size_t)SCREEN_MAX_ROWS * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&sc.d_done_cnt, (size_t)SCREEN_MAX_ROWS * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&sc.d_xq_e, q_cap * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&sc.d_xq_o, q_cap * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&sc.d_xs, g_cap * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.d_sx2, g_cap * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.d_sx_q, g_cap * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&sc.d_red_vals, red_cap * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.d_red_idxs, red_cap * sizeof(int32_t)) != cudaSuccess) {
        auto free_p = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        free_p(sc.d_block_u); free_p(sc.d_block_l); free_p(sc.d_surv_blocks);
        free_p(sc.d_num_surv); free_p(sc.d_best_key); free_p(sc.d_done_cnt);
        free_p(sc.d_xq_e); free_p(sc.d_xq_o); free_p(sc.d_xs); free_p(sc.d_sx2); free_p(sc.d_sx_q);
        free_p(sc.d_red_vals); free_p(sc.d_red_idxs);
        return nullptr;
    }
    sc.ready.store(true, std::memory_order_release);
    return &sc;
}

// ============================================================================
// Shared EXL3 128x128 tile decoder: decodes Q[k0..k0+127, n0..n0+127] into
// sh_w[128][136] and applies output FWHT-128 along N when svh != nullptr.
// ============================================================================
template <int bits, int cb>
__device__ __forceinline__ void exl3_decode_128x128_to_smem(
    const uint32_t* __restrict__ B32,
    bool apply_n_had,
    int32_t k_blk,
    int32_t n_blk,
    int32_t n_dim,
    half sh_w[128][136],
    uint32_t sh_tile[8][64])
{
    constexpr int TILE_U32 = 8 * bits;
    constexpr float r_scale = 0.088388347648f;

    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int kl = lane & 3;
    const int dn0 = lane >> 2;
    const int dn1 = dn0 + 8;
    const int ntiles = n_dim >> 4;
    const int kt = k_blk * 8 + warp;
    const int nt_base = n_blk * 8;
    const uint32_t* tp_base = B32 + ((size_t)kt * (size_t)ntiles + (size_t)nt_base) * (size_t)TILE_U32;
    uint32_t* sh_tw = &sh_tile[warp][0];

    const int r0 = warp * 16 + kl * 2;
    const uint64_t l2_pol = es_evict_first_policy();
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const uint32_t* tp = tp_base + (size_t)t * (size_t)TILE_U32;
        if (lane < TILE_U32) {
            sh_tw[lane] = es_ld_evict_first_u32(tp + lane, l2_pol);
        }
        if (lane + 32 < TILE_U32) {
            sh_tw[lane + 32] = es_ld_evict_first_u32(tp + lane + 32, l2_pol);
        }
        __syncwarp();
        half2 f0[2], f1[2];
        es_dq_dispatch<bits, cb>(sh_tw, lane << 3, f0, f1);
        __syncwarp();

        const int c0 = t * 16 + dn0;
        const int c1 = t * 16 + dn1;
        sh_w[r0 + 0][c0] = __low2half(f0[0]);
        sh_w[r0 + 1][c0] = __high2half(f0[0]);
        sh_w[r0 + 8][c0] = __low2half(f0[1]);
        sh_w[r0 + 9][c0] = __high2half(f0[1]);
        sh_w[r0 + 0][c1] = __low2half(f1[0]);
        sh_w[r0 + 1][c1] = __high2half(f1[0]);
        sh_w[r0 + 8][c1] = __low2half(f1[1]);
        sh_w[r0 + 9][c1] = __high2half(f1[1]);
    }
    __syncthreads();

    if (apply_n_had) {
        for (int r = warp; r < 128; r += 8) {
            es_half4 hv = reinterpret_cast<const es_half4*>(&sh_w[r][0])[lane];
            float v0 = __half2float(__low2half(hv.x));
            float v1 = __half2float(__high2half(hv.x));
            float v2 = __half2float(__low2half(hv.y));
            float v3 = __half2float(__high2half(hv.y));
            float s0 = v0 + v1, d0 = v0 - v1;
            float s1 = v2 + v3, d1 = v2 - v3;
            float h0 = s0 + s1, h1 = d0 + d1;
            float h2 = s0 - s1, h3 = d0 - d1;
            es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
            es_half4 outv;
            outv.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
            outv.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
            reinterpret_cast<es_half4*>(&sh_w[r][0])[lane] = outv;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void exl3_extract_col_128(
    const half sh_w[128][136],
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    int32_t k0,
    int32_t tok,
    int col_in_blk,
    int lane,
    float& o0,
    float& o1,
    float& o2,
    float& o3)
{
    constexpr float r_scale = 0.088388347648f;
    const int r_base = lane * 4;
    float v0 = __half2float(sh_w[r_base + 0][col_in_blk]);
    float v1 = __half2float(sh_w[r_base + 1][col_in_blk]);
    float v2 = __half2float(sh_w[r_base + 2][col_in_blk]);
    float v3 = __half2float(sh_w[r_base + 3][col_in_blk]);

    if (suh != nullptr) {
        float s0 = v0 + v1, d0 = v0 - v1;
        float s1 = v2 + v3, d1 = v2 - v3;
        float h0 = s0 + s1, h1 = d0 + d1;
        float h2 = s0 - s1, h3 = d0 - d1;
        es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
        const es_half4 sc = reinterpret_cast<const es_half4*>(suh + k0)[lane];
        const float2 scx = __half22float2(sc.x);
        const float2 scy = __half22float2(sc.y);
        v0 = h0 * r_scale * scx.x;
        v1 = h1 * r_scale * scx.y;
        v2 = h2 * r_scale * scy.x;
        v3 = h3 * r_scale * scy.y;
    }

    if (svh != nullptr) {
        const float sv = __half2float(svh[tok]);
        v0 *= sv;
        v1 *= sv;
        v2 *= sv;
        v3 *= sv;
    }

    o0 = v0;
    o1 = v1;
    o2 = v2;
    o3 = v3;
}

// ============================================================================
// Shared Stage-2 Argmax Reduction (1 CTA over num_items <= 1280)
// ============================================================================
__global__ __launch_bounds__(256)
void lm_screen_argmax_stage2_kernel(
    const float* __restrict__ vals,
    const int32_t* __restrict__ idxs,
    int32_t num_items,
    int32_t* __restrict__ d_out_tok)
{
    es_internal::es_pdl_wait();

    float best_v = -INFINITY;
    int32_t best_i = -1;
    for (int i = (int)threadIdx.x; i < num_items; i += 256) {
        float v = vals[i];
        if (isnan(v)) v = -INFINITY;
        int32_t idx = idxs[i];
        if (v > best_v || (v == best_v && idx >= 0 && (best_i < 0 || idx < best_i))) {
            best_v = v;
            best_i = idx;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    if (lane == 0) {
        sh_v[warp] = best_v;
        sh_i[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 8) ? sh_v[lane] : -INFINITY;
        int32_t idx = (lane < 8) ? sh_i[lane] : -1;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (ov > v || (ov == v && oi >= 0 && (idx < 0 || oi < idx))) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            d_out_tok[0] = (idx >= 0) ? idx : 0;
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger();
}

// ============================================================================
// PART A: 32K BPE-Rank L2-Resident INT8 Draft lm_head + 512-Token Supplement
// ============================================================================
__global__ __launch_bounds__(256)
void build_draft_token_ids_kernel(
    int32_t* __restrict__ out_token_ids,
    int32_t base_n,
    int32_t ctrl_base,
    int32_t draft_vocab_n)
{
    const int32_t d = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= draft_vocab_n) return;
    out_token_ids[d] = (d < base_n) ? d : (ctrl_base + (d - base_n));
}

template <int bits, int cb>
__global__ __launch_bounds__(256, 1)
void build_draft_lm_head_32k_exl3_kernel(
    const uint32_t* __restrict__ B32,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    int8_t* __restrict__ out_w_i8,
    half* __restrict__ out_scales_f16,
    int32_t k_dim,
    int32_t n_dim,
    int32_t base_n,
    int32_t num_base_blocks,
    int32_t ctrl_base,
    int32_t ctrl_count,
    int32_t cblk0,
    int32_t cblk1)
{
    __shared__ half sh_w[128][136];
    __shared__ uint32_t sh_tile[8][64];

    const int32_t bx = (int32_t)blockIdx.x;
    const int32_t k_blk = (int32_t)blockIdx.y;
    const bool is_ctrl = (bx >= num_base_blocks);
    const int32_t n_blk = !is_ctrl ? bx : ((bx == num_base_blocks) ? cblk0 : cblk1);

    exl3_decode_128x128_to_smem<bits, cb>(B32, svh != nullptr, k_blk, n_blk, n_dim, sh_w, sh_tile);

    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int32_t k0 = k_blk * 128;
    const int32_t n0 = n_blk * 128;
    const int32_t num_groups = k_dim >> 7;

    for (int c = warp; c < 128; c += 8) {
        const int32_t tok = n0 + c;
        int32_t draft_row = -1;
        if (!is_ctrl) {
            if (tok < base_n) draft_row = tok;
        } else {
            if (tok >= ctrl_base && tok < ctrl_base + ctrl_count) {
                draft_row = base_n + (tok - ctrl_base);
            }
        }
        if (draft_row < 0) continue;

        float v0, v1, v2, v3;
        exl3_extract_col_128(sh_w, suh, svh, k0, tok, c, lane, v0, v1, v2, v3);

        float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        }

        const float scale = mx * (1.0f / 127.0f);
        const float inv_scale = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;

        auto q8 = [&](float v) -> uint32_t {
            int q = __float2int_rn(v * inv_scale);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            return (uint32_t)(q & 0xFF);
        };
        const uint32_t packed = q8(v0) | (q8(v1) << 8) | (q8(v2) << 16) | (q8(v3) << 24);
        reinterpret_cast<uint32_t*>(out_w_i8 + (size_t)draft_row * (size_t)k_dim + k0)[lane] = packed;
        if (lane == 0) {
            out_scales_f16[(size_t)draft_row * (size_t)num_groups + k_blk] = __float2half_rn(scale);
        }
    }
}

template <int cb>
static cudaError_t launch_build_draft_cb(
    dim3 grid, cudaStream_t stream,
    const uint32_t* B32, const half* suh, const half* svh,
    int8_t* out_w_i8, half* out_scales_f16,
    int32_t k_dim, int32_t n_dim, int32_t bpw,
    int32_t base_n, int32_t num_base_blocks, int32_t ctrl_base, int32_t ctrl_count,
    int32_t cblk0, int32_t cblk1)
{
    switch (bpw) {
        case 1: build_draft_lm_head_32k_exl3_kernel<1, cb><<<grid, 256, 0, stream>>>(B32, suh, svh, out_w_i8, out_scales_f16, k_dim, n_dim, base_n, num_base_blocks, ctrl_base, ctrl_count, cblk0, cblk1); return cudaGetLastError();
        case 2: build_draft_lm_head_32k_exl3_kernel<2, cb><<<grid, 256, 0, stream>>>(B32, suh, svh, out_w_i8, out_scales_f16, k_dim, n_dim, base_n, num_base_blocks, ctrl_base, ctrl_count, cblk0, cblk1); return cudaGetLastError();
        case 3: build_draft_lm_head_32k_exl3_kernel<3, cb><<<grid, 256, 0, stream>>>(B32, suh, svh, out_w_i8, out_scales_f16, k_dim, n_dim, base_n, num_base_blocks, ctrl_base, ctrl_count, cblk0, cblk1); return cudaGetLastError();
        case 4: build_draft_lm_head_32k_exl3_kernel<4, cb><<<grid, 256, 0, stream>>>(B32, suh, svh, out_w_i8, out_scales_f16, k_dim, n_dim, base_n, num_base_blocks, ctrl_base, ctrl_count, cblk0, cblk1); return cudaGetLastError();
        case 5: build_draft_lm_head_32k_exl3_kernel<5, cb><<<grid, 256, 0, stream>>>(B32, suh, svh, out_w_i8, out_scales_f16, k_dim, n_dim, base_n, num_base_blocks, ctrl_base, ctrl_count, cblk0, cblk1); return cudaGetLastError();
        case 6: build_draft_lm_head_32k_exl3_kernel<6, cb><<<grid, 256, 0, stream>>>(B32, suh, svh, out_w_i8, out_scales_f16, k_dim, n_dim, base_n, num_base_blocks, ctrl_base, ctrl_count, cblk0, cblk1); return cudaGetLastError();
        case 7: build_draft_lm_head_32k_exl3_kernel<7, cb><<<grid, 256, 0, stream>>>(B32, suh, svh, out_w_i8, out_scales_f16, k_dim, n_dim, base_n, num_base_blocks, ctrl_base, ctrl_count, cblk0, cblk1); return cudaGetLastError();
        case 8: build_draft_lm_head_32k_exl3_kernel<8, cb><<<grid, 256, 0, stream>>>(B32, suh, svh, out_w_i8, out_scales_f16, k_dim, n_dim, base_n, num_base_blocks, ctrl_base, ctrl_count, cblk0, cblk1); return cudaGetLastError();
        default: return cudaErrorInvalidValue;
    }
}

__global__ __launch_bounds__(256, 4)
void draft_lm_head_32k_dp4a_argmax_kernel(
    const half* __restrict__ x_f16,
    const int8_t* __restrict__ draft_w_i8,
    const half* __restrict__ draft_scales_f16,
    const int32_t* __restrict__ draft_token_ids,
    int32_t draft_vocab_n,
    int32_t k_dim,
    float* __restrict__ out_block_vals,
    int32_t* __restrict__ out_block_idxs)
{
    alignas(16) __shared__ int32_t sh_xq[DRAFT_MAX_K / 4];
    __shared__ float sh_xs[DRAFT_MAX_K / 128];
    __shared__ float sh_bv[8];
    __shared__ int32_t sh_bi[8];

    es_internal::es_pdl_wait();

    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int num_groups = k_dim >> 7;

    // 1. Quantize x_f16 into per-128-elem INT8 in shared memory.
    for (int g = warp; g < num_groups; g += 8) {
        const es_half4 hv = reinterpret_cast<const es_half4*>(x_f16 + g * 128)[lane];
        const float2 lo = __half22float2(hv.x);
        const float2 hi = __half22float2(hv.y);
        float mx = fmaxf(fmaxf(fabsf(lo.x), fabsf(lo.y)), fmaxf(fabsf(hi.x), fabsf(hi.y)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        }
        const float xs = mx * (1.0f / 127.0f);
        const float inv_xs = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
        auto q8 = [&](float v) -> uint32_t {
            int q = __float2int_rn(v * inv_xs);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            return (uint32_t)(q & 0xFF);
        };
        sh_xq[g * 32 + lane] = (int32_t)(q8(lo.x) | (q8(lo.y) << 8) | (q8(hi.x) << 16) | (q8(hi.y) << 24));
        if (lane == 0) {
            sh_xs[g] = xs;
        }
    }
    __syncthreads();

    // 2. DP4A dot products: 1 warp per row, 4 groups (512 elems) per warp-step.
    const int sub = lane >> 3;  // 0..3
    const int pos = lane & 7;   // 0..7
    float best_v = -INFINITY;
    int32_t best_tok = -1;

    const int32_t total_warps = (int32_t)gridDim.x * 8;
    for (int32_t d = (int32_t)blockIdx.x * 8 + warp; d < draft_vocab_n; d += total_warps) {
        const int8_t* w_row = draft_w_i8 + (size_t)d * (size_t)k_dim;
        const half* s_row = draft_scales_f16 + (size_t)d * (size_t)num_groups;
        float acc = 0.0f;

        for (int g_base = 0; g_base < num_groups; g_base += 4) {
            const int g = g_base + sub;
            int32_t dp = 0;
            if (g < num_groups) {
                const int4 wv = reinterpret_cast<const int4*>(w_row + (size_t)g * 128)[pos];
                const int4 xv = reinterpret_cast<const int4*>(&sh_xq[g * 32])[pos];
                dp = __dp4a(wv.x, xv.x, dp);
                dp = __dp4a(wv.y, xv.y, dp);
                dp = __dp4a(wv.z, xv.z, dp);
                dp = __dp4a(wv.w, xv.w, dp);
            }
            dp += __shfl_xor_sync(0xffffffffu, dp, 1);
            dp += __shfl_xor_sync(0xffffffffu, dp, 2);
            dp += __shfl_xor_sync(0xffffffffu, dp, 4);
            if (pos == 0 && g < num_groups) {
                acc = fmaf((float)dp, __half2float(s_row[g]) * sh_xs[g], acc);
            }
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 8);
        acc += __shfl_xor_sync(0xffffffffu, acc, 16);
        if (lane == 0) {
            if (isnan(acc)) acc = -INFINITY;
            const int32_t tok = draft_token_ids[d];
            if (acc > best_v || (acc == best_v && tok >= 0 && (best_tok < 0 || tok < best_tok))) {
                best_v = acc;
                best_tok = tok;
            }
        }
    }

    if (lane == 0) {
        sh_bv[warp] = best_v;
        sh_bi[warp] = best_tok;
    }
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 8) ? sh_bv[lane] : -INFINITY;
        int32_t tok = (lane < 8) ? sh_bi[lane] : -1;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            int32_t ot = __shfl_xor_sync(0xffffffffu, tok, off);
            if (ov > v || (ov == v && ot >= 0 && (tok < 0 || ot < tok))) {
                v = ov;
                tok = ot;
            }
        }
        if (lane == 0) {
            out_block_vals[blockIdx.x] = v;
            out_block_idxs[blockIdx.x] = tok;
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger();
}

__device__ __forceinline__ void screen_warp0_svh_argmax(
    const float sh_out[128], const half* __restrict__ svh, int32_t blk_id,
    float& cta_best_v, int32_t& cta_best_i)
{
    const int lane = (int)(threadIdx.x & 31);
    const int n0 = blk_id * 128;
    const es_half4 outv = exl3_wide_nt8_svh_warp0(sh_out, svh, n0, lane);
    const float2 lo = __half22float2(outv.x), hi = __half22float2(outv.y);
    const int32_t base_col = n0 + lane * 4;
    const float v0 = isnan(lo.x) ? -INFINITY : lo.x, v1 = isnan(lo.y) ? -INFINITY : lo.y;
    const float v2 = isnan(hi.x) ? -INFINITY : hi.x, v3 = isnan(hi.y) ? -INFINITY : hi.y;
    float best_v = v0;
    int32_t best_i = base_col + 0;
    if (v1 > best_v) { best_v = v1; best_i = base_col + 1; }
    if (v2 > best_v) { best_v = v2; best_i = base_col + 2; }
    if (v3 > best_v) { best_v = v3; best_i = base_col + 3; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
            best_v = ov; best_i = oi;
        }
    }
    if (lane == 0 && (best_v > cta_best_v || (best_v == cta_best_v && best_i >= 0 && (cta_best_i < 0 || best_i < cta_best_i)))) {
        cta_best_v = best_v; cta_best_i = best_i;
    }
}

template <int bits, int cb>
__global__ __launch_bounds__(256, 2)
void draft_supplement_block_exl3_score_kernel(
    const half* __restrict__ X, const uint32_t* __restrict__ B32,
    const half* __restrict__ suh, const half* __restrict__ svh,
    const int32_t* __restrict__ d_supp_blocks, const int32_t* __restrict__ d_num_supp_blocks,
    int32_t k_dim, int32_t n_dim, float* __restrict__ out_vals, int32_t* __restrict__ out_idxs)
{
    __shared__ half2 sh_x[1024];
    __shared__ float sh_red[8][128], sh_out[128];
    [[maybe_unused]] __shared__ uint32_t sh_tile[(bits > 5) ? 8 : 1][(bits > 5) ? 64 : 1];

    es_internal::es_pdl_wait();
    const int32_t num_blocks = d_num_supp_blocks ? d_num_supp_blocks[0] : 0;
    const int32_t max_blk = n_dim >> 7;
    float cta_best_v = -INFINITY;
    int32_t cta_best_i = -1;

    for (int32_t s = (int32_t)blockIdx.x; s < num_blocks; s += (int32_t)gridDim.x) {
        const int32_t blk_id = d_supp_blocks[s];
        if (blk_id < 0 || blk_id >= max_blk) continue;
        exl3_wide_nt8_compute<bits, cb>(X, B32, suh, k_dim, n_dim, blk_id * 8, sh_x, sh_red, &sh_tile[0][0], sh_out);
        if ((threadIdx.x >> 5) == 0) screen_warp0_svh_argmax(sh_out, svh, blk_id, cta_best_v, cta_best_i);
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        out_vals[blockIdx.x] = cta_best_v;
        out_idxs[blockIdx.x] = cta_best_i;
    }
    __syncthreads();
    es_internal::es_pdl_trigger();
}

template <int cb>
static cudaError_t launch_draft_supp_block_cb(
    dim3 grid, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh,
    const int32_t* d_supp_blocks, const int32_t* d_num_supp_blocks,
    int32_t k_dim, int32_t n_dim, int32_t bpw,
    float* out_vals, int32_t* out_idxs)
{
    switch (bpw) {
        case 1: return es_internal::launch_kernel_pdl(draft_supplement_block_exl3_score_kernel<1, cb>, grid, dim3(256, 1, 1), 0, stream, X, B32, suh, svh, d_supp_blocks, d_num_supp_blocks, k_dim, n_dim, out_vals, out_idxs);
        case 2: return es_internal::launch_kernel_pdl(draft_supplement_block_exl3_score_kernel<2, cb>, grid, dim3(256, 1, 1), 0, stream, X, B32, suh, svh, d_supp_blocks, d_num_supp_blocks, k_dim, n_dim, out_vals, out_idxs);
        case 3: return es_internal::launch_kernel_pdl(draft_supplement_block_exl3_score_kernel<3, cb>, grid, dim3(256, 1, 1), 0, stream, X, B32, suh, svh, d_supp_blocks, d_num_supp_blocks, k_dim, n_dim, out_vals, out_idxs);
        case 4: return es_internal::launch_kernel_pdl(draft_supplement_block_exl3_score_kernel<4, cb>, grid, dim3(256, 1, 1), 0, stream, X, B32, suh, svh, d_supp_blocks, d_num_supp_blocks, k_dim, n_dim, out_vals, out_idxs);
        case 5: return es_internal::launch_kernel_pdl(draft_supplement_block_exl3_score_kernel<5, cb>, grid, dim3(256, 1, 1), 0, stream, X, B32, suh, svh, d_supp_blocks, d_num_supp_blocks, k_dim, n_dim, out_vals, out_idxs);
        case 6: return es_internal::launch_kernel_pdl(draft_supplement_block_exl3_score_kernel<6, cb>, grid, dim3(256, 1, 1), 0, stream, X, B32, suh, svh, d_supp_blocks, d_num_supp_blocks, k_dim, n_dim, out_vals, out_idxs);
        case 7: return es_internal::launch_kernel_pdl(draft_supplement_block_exl3_score_kernel<7, cb>, grid, dim3(256, 1, 1), 0, stream, X, B32, suh, svh, d_supp_blocks, d_num_supp_blocks, k_dim, n_dim, out_vals, out_idxs);
        case 8: return es_internal::launch_kernel_pdl(draft_supplement_block_exl3_score_kernel<8, cb>, grid, dim3(256, 1, 1), 0, stream, X, B32, suh, svh, d_supp_blocks, d_num_supp_blocks, k_dim, n_dim, out_vals, out_idxs);
        default: return cudaErrorInvalidValue;
    }
}

// ============================================================================
// PART B: 4-Bit Nibble-Plane Exact Target lm_head Screen + Exact EXL3 Rescore
// ============================================================================
template <int bits, int cb>
__global__ __launch_bounds__(256, 1)
void build_lm_head_screen_4bit_exl3_kernel(
    const uint32_t* __restrict__ B32,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    uint8_t* __restrict__ out_hi_nibbles,
    half* __restrict__ out_scales_f16,
    int32_t k_dim,
    int32_t n_dim)
{
    __shared__ half sh_w[128][136];
    __shared__ uint32_t sh_tile[8][64];

    const int32_t n_blk = (int32_t)blockIdx.x;
    const int32_t k_blk = (int32_t)blockIdx.y;

    exl3_decode_128x128_to_smem<bits, cb>(B32, svh != nullptr, k_blk, n_blk, n_dim, sh_w, sh_tile);

    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int32_t k0 = k_blk * 128;
    const int32_t n0 = n_blk * 128;
    const int32_t num_groups = k_dim >> 7;
    const int32_t row_bytes = k_dim >> 1;

    for (int c = warp; c < 128; c += 8) {
        const int32_t tok = n0 + c;
        float v0, v1, v2, v3;
        exl3_extract_col_128(sh_w, suh, svh, k0, tok, c, lane, v0, v1, v2, v3);

        float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        }

        const float scale = mx * (1.0f / 7.0f);
        const float inv_scale = (mx > 1e-12f) ? (7.0f / mx) : 0.0f;

        auto u4 = [&](float v) -> uint32_t {
            int q = __float2int_rn(v * inv_scale);
            if (q > 7) q = 7;
            if (q < -7) q = -7;
            return (uint32_t)(q + 8);  // 1..15, q = u4 - 8
        };
        const uint16_t packed = (uint16_t)(u4(v0) | (u4(v1) << 4) | (u4(v2) << 8) | (u4(v3) << 12));
        reinterpret_cast<uint16_t*>(out_hi_nibbles + (size_t)tok * (size_t)row_bytes + (k0 >> 1))[lane] = packed;
        if (lane == 0) {
            out_scales_f16[(size_t)tok * (size_t)num_groups + k_blk] = __float2half_rn(scale);
        }
    }
}

template <int cb>
static cudaError_t launch_build_screen_4bit_cb(
    dim3 grid, cudaStream_t stream,
    const uint32_t* B32, const half* suh, const half* svh,
    uint8_t* out_hi_nibbles, half* out_scales_f16,
    int32_t k_dim, int32_t n_dim, int32_t bpw)
{
    switch (bpw) {
        case 1: build_lm_head_screen_4bit_exl3_kernel<1, cb><<<grid, 256, 0, stream>>>(B32, suh, svh, out_hi_nibbles, out_scales_f16, k_dim, n_dim); return cudaGetLastError();
        case 2: build_lm_head_screen_4bit_exl3_kernel<2, cb><<<grid, 256, 0, stream>>>(B32, suh, svh, out_hi_nibbles, out_scales_f16, k_dim, n_dim); return cudaGetLastError();
        case 3: build_lm_head_screen_4bit_exl3_kernel<3, cb><<<grid, 256, 0, stream>>>(B32, suh, svh, out_hi_nibbles, out_scales_f16, k_dim, n_dim); return cudaGetLastError();
        case 4: build_lm_head_screen_4bit_exl3_kernel<4, cb><<<grid, 256, 0, stream>>>(B32, suh, svh, out_hi_nibbles, out_scales_f16, k_dim, n_dim); return cudaGetLastError();
        case 5: build_lm_head_screen_4bit_exl3_kernel<5, cb><<<grid, 256, 0, stream>>>(B32, suh, svh, out_hi_nibbles, out_scales_f16, k_dim, n_dim); return cudaGetLastError();
        case 6: build_lm_head_screen_4bit_exl3_kernel<6, cb><<<grid, 256, 0, stream>>>(B32, suh, svh, out_hi_nibbles, out_scales_f16, k_dim, n_dim); return cudaGetLastError();
        case 7: build_lm_head_screen_4bit_exl3_kernel<7, cb><<<grid, 256, 0, stream>>>(B32, suh, svh, out_hi_nibbles, out_scales_f16, k_dim, n_dim); return cudaGetLastError();
        case 8: build_lm_head_screen_4bit_exl3_kernel<8, cb><<<grid, 256, 0, stream>>>(B32, suh, svh, out_hi_nibbles, out_scales_f16, k_dim, n_dim); return cudaGetLastError();
        default: return cudaErrorInvalidValue;
    }
}

__device__ __forceinline__ uint32_t screen_float_to_ordered_u32(float v) {
    if (isnan(v)) v = -INFINITY;
    if (v == 0.0f) v = 0.0f;  // canonicalize -0.0f -> +0.0f
    uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ void screen_quant_x_group_128(
    const half* __restrict__ x_grp, int lane,
    int32_t* dst_e, int32_t* dst_o, float* dst_xs, float* dst_sx2, int32_t* dst_sx_q)
{
    const es_half4 hv = reinterpret_cast<const es_half4*>(x_grp)[lane];
    const float2 lo = __half22float2(hv.x), hi = __half22float2(hv.y);
    float mx = fmaxf(fmaxf(fabsf(lo.x), fabsf(lo.y)), fmaxf(fabsf(hi.x), fabsf(hi.y)));
    float sx2 = lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        sx2 += __shfl_xor_sync(0xffffffffu, sx2, off);
    }
    const float xs = mx * (1.0f / 127.0f), inv_xs = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
    const int32_t q0 = max(-127, min(127, __float2int_rn(lo.x * inv_xs)));
    const int32_t q1 = max(-127, min(127, __float2int_rn(lo.y * inv_xs)));
    const int32_t q2 = max(-127, min(127, __float2int_rn(hi.x * inv_xs)));
    const int32_t q3 = max(-127, min(127, __float2int_rn(hi.y * inv_xs)));
    int32_t sx_q = q0 + q1 + q2 + q3;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sx_q += __shfl_xor_sync(0xffffffffu, sx_q, off);
    const uint32_t e2 = ((uint32_t)(q0 & 0xFF)) | (((uint32_t)(q2 & 0xFF)) << 8);
    const uint32_t o2 = ((uint32_t)(q1 & 0xFF)) | (((uint32_t)(q3 & 0xFF)) << 8);
    const uint32_t e2_hi = __shfl_down_sync(0xffffffffu, e2, 1);
    const uint32_t o2_hi = __shfl_down_sync(0xffffffffu, o2, 1);
    if ((lane & 1) == 0) {
        dst_e[lane >> 1] = (int32_t)(e2 | (e2_hi << 16));
        dst_o[lane >> 1] = (int32_t)(o2 | (o2_hi << 16));
    }
    if (lane == 0) { *dst_xs = xs; *dst_sx2 = sx2; *dst_sx_q = sx_q; }
}

__device__ __forceinline__ int32_t screen_dp4a_u4(uint4 wv, int4 xe, int4 xo) {
    int32_t dp = __dp4a((int32_t)(wv.x & 0x0F0F0F0Fu), xe.x, 0);
    dp = __dp4a((int32_t)((wv.x >> 4) & 0x0F0F0F0Fu), xo.x, dp);
    dp = __dp4a((int32_t)(wv.y & 0x0F0F0F0Fu), xe.y, dp);
    dp = __dp4a((int32_t)((wv.y >> 4) & 0x0F0F0F0Fu), xo.y, dp);
    dp = __dp4a((int32_t)(wv.z & 0x0F0F0F0Fu), xe.z, dp);
    dp = __dp4a((int32_t)((wv.z >> 4) & 0x0F0F0F0Fu), xo.z, dp);
    dp = __dp4a((int32_t)(wv.w & 0x0F0F0F0Fu), xe.w, dp);
    return __dp4a((int32_t)((wv.w >> 4) & 0x0F0F0F0Fu), xo.w, dp);
}

// Pass 1 (rows == 1): 4-bit nibble-plane DP4A screen with 2-row MLP. 1 CTA = 1 EXL3 128-token block.
__global__ __launch_bounds__(256, 4)
void lm_head_screen_pass1_4bit_kernel(
    const half* __restrict__ x_f16, const uint8_t* __restrict__ hi_nibbles,
    const half* __restrict__ scales_f16, int32_t k_dim,
    float* __restrict__ out_block_u, float* __restrict__ out_block_l)
{
    alignas(16) __shared__ int32_t sh_xq_e[DRAFT_MAX_K / 8];
    alignas(16) __shared__ int32_t sh_xq_o[DRAFT_MAX_K / 8];
    __shared__ float sh_xs[DRAFT_MAX_K / 128], sh_sx2[DRAFT_MAX_K / 128], sh_u[8], sh_l[8];
    __shared__ int32_t sh_sx_q[DRAFT_MAX_K / 128];

    es_internal::es_pdl_wait();
    const int warp = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31);
    const int sub = lane >> 2, pos = lane & 3;
    const int32_t blk = (int32_t)blockIdx.x, v0 = blk * 128;
    const int32_t num_groups = k_dim >> 7, row_bytes = k_dim >> 1;

    for (int g = warp; g < num_groups; g += 8) {
        screen_quant_x_group_128(x_f16 + g * 128, lane,
            &sh_xq_e[g * 16], &sh_xq_o[g * 16], &sh_xs[g], &sh_sx2[g], &sh_sx_q[g]);
    }
    __syncthreads();

    const uint64_t l2_pol = es_evict_first_policy();
    float warp_max_u = -INFINITY, warp_max_l = -INFINITY;

    #pragma unroll 1
    for (int ri = 0; ri < 16; ri += 2) {
        const int32_t va = v0 + ri * 8 + warp, vb = va + 8;
        const uint8_t* ha = hi_nibbles + (size_t)va * (size_t)row_bytes;
        const uint8_t* hb = hi_nibbles + (size_t)vb * (size_t)row_bytes;
        const half* sa = scales_f16 + (size_t)va * (size_t)num_groups;
        const half* sb = scales_f16 + (size_t)vb * (size_t)num_groups;
        float scr_a = 0.0f, var_a = 0.0f, scr_b = 0.0f, var_b = 0.0f;

        for (int g_base = 0; g_base < num_groups; g_base += 8) {
            const int g = g_base + sub;
            int32_t dpa = 0, dpb = 0;
            if (g < num_groups) {
                const uint4 wva = es_ld_evict_first_u32x4(reinterpret_cast<const uint4*>(ha + (size_t)g * 64) + pos, l2_pol);
                const uint4 wvb = es_ld_evict_first_u32x4(reinterpret_cast<const uint4*>(hb + (size_t)g * 64) + pos, l2_pol);
                const int4 xe = reinterpret_cast<const int4*>(&sh_xq_e[g * 16])[pos];
                const int4 xo = reinterpret_cast<const int4*>(&sh_xq_o[g * 16])[pos];
                dpa = screen_dp4a_u4(wva, xe, xo);
                dpb = screen_dp4a_u4(wvb, xe, xo);
            }
            dpa += __shfl_xor_sync(0xffffffffu, dpa, 1); dpa += __shfl_xor_sync(0xffffffffu, dpa, 2);
            dpb += __shfl_xor_sync(0xffffffffu, dpb, 1); dpb += __shfl_xor_sync(0xffffffffu, dpb, 2);
            if (pos == 0 && g < num_groups) {
                const float xs = sh_xs[g], xvar = sh_sx2[g] + (128.0f * 49.0f / 3.0f) * xs * xs;
                const int32_t bias = 8 * sh_sx_q[g];
                const float s0 = __half2float(sa[g]), s1 = __half2float(sb[g]);
                scr_a = fmaf(s0 * xs, (float)(dpa - bias), scr_a); var_a = fmaf(s0 * s0, xvar, var_a);
                scr_b = fmaf(s1 * xs, (float)(dpb - bias), scr_b); var_b = fmaf(s1 * s1, xvar, var_b);
            }
        }
        #pragma unroll
        for (int off = 4; off <= 16; off <<= 1) {
            scr_a += __shfl_xor_sync(0xffffffffu, scr_a, off); var_a += __shfl_xor_sync(0xffffffffu, var_a, off);
            scr_b += __shfl_xor_sync(0xffffffffu, scr_b, off); var_b += __shfl_xor_sync(0xffffffffu, var_b, off);
        }
        if (lane == 0) {
            const float bnda = 3.2f * sqrtf(var_a * (1.0f / 12.0f)) + 1e-3f;
            const float bndb = 3.2f * sqrtf(var_b * (1.0f / 12.0f)) + 1e-3f;
            warp_max_u = fmaxf(warp_max_u, fmaxf(scr_a + bnda, scr_b + bndb));
            warp_max_l = fmaxf(warp_max_l, fmaxf(scr_a - bnda, scr_b - bndb));
        }
    }

    if (lane == 0) { sh_u[warp] = warp_max_u; sh_l[warp] = warp_max_l; }
    __syncthreads();
    if (warp == 0) {
        float u = (lane < 8) ? sh_u[lane] : -INFINITY, l = (lane < 8) ? sh_l[lane] : -INFINITY;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            u = fmaxf(u, __shfl_xor_sync(0xffffffffu, u, off));
            l = fmaxf(l, __shfl_xor_sync(0xffffffffu, l, off));
        }
        if (lane == 0) { out_block_u[blk] = u; out_block_l[blk] = l; }
    }
    __syncthreads();
    es_internal::es_pdl_trigger();
}

// Pre-quantize rows > 1 input hidden states into L2-resident INT8 even/odd planes.
__global__ __launch_bounds__(256)
void lm_head_screen_quant_x_rows_kernel(
    const half* __restrict__ x_f16, int32_t k_dim,
    int32_t* __restrict__ out_xq_e, int32_t* __restrict__ out_xq_o,
    float* __restrict__ out_xs, float* __restrict__ out_sx2, int32_t* __restrict__ out_sx_q)
{
    es_internal::es_pdl_wait();
    const int32_t r = (int32_t)blockIdx.x, num_groups = k_dim >> 7;
    const int warp = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31);
    const half* x_row = x_f16 + (size_t)r * (size_t)k_dim;
    int32_t* xqe = out_xq_e + (size_t)r * (size_t)(num_groups * 16);
    int32_t* xqo = out_xq_o + (size_t)r * (size_t)(num_groups * 16);
    float* xs_p = out_xs + (size_t)r * (size_t)num_groups;
    float* sx2_p = out_sx2 + (size_t)r * (size_t)num_groups;
    int32_t* sxq_p = out_sx_q + (size_t)r * (size_t)num_groups;
    for (int g = warp; g < num_groups; g += 8) {
        screen_quant_x_group_128(x_row + g * 128, lane,
            &xqe[g * 16], &xqo[g * 16], &xs_p[g], &sx2_p[g], &sxq_p[g]);
    }
    __syncthreads();
    es_internal::es_pdl_trigger();
}

// Pass 1 (rows = 2..16): loads 4-bit hi_nibbles ONCE per token and screens all rows simultaneously.
template <int R_MAX>
__global__ __launch_bounds__(256, 2)
void lm_head_screen_pass1_4bit_rows_kernel(
    const int32_t* __restrict__ xq_e, const int32_t* __restrict__ xq_o,
    const float* __restrict__ xs_in, const float* __restrict__ sx2_in, const int32_t* __restrict__ sx_q_in,
    const uint8_t* __restrict__ hi_nibbles, const half* __restrict__ scales_f16,
    int32_t rows, int32_t k_dim, int32_t total_blocks,
    float* __restrict__ out_block_u, float* __restrict__ out_block_l)
{
    __shared__ float sh_u[8][R_MAX], sh_l[8][R_MAX];
    es_internal::es_pdl_wait();
    const int warp = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31);
    const int sub = lane >> 2, pos = lane & 3;
    const int32_t blk = (int32_t)blockIdx.x, v0 = blk * 128;
    const int32_t num_groups = k_dim >> 7, q_stride = num_groups * 16, row_bytes = k_dim >> 1;

    if (lane < R_MAX) { sh_u[warp][lane] = -INFINITY; sh_l[warp][lane] = -INFINITY; }
    __syncwarp();

    const uint64_t l2_pol = es_evict_first_policy();
    #pragma unroll 1
    for (int ri = 0; ri < 16; ++ri) {
        const int32_t v = v0 + ri * 8 + warp;
        const uint8_t* h_row = hi_nibbles + (size_t)v * (size_t)row_bytes;
        const half* s_row = scales_f16 + (size_t)v * (size_t)num_groups;
        float scr[R_MAX], var[R_MAX];
        #pragma unroll
        for (int r = 0; r < R_MAX; ++r) { scr[r] = 0.0f; var[r] = 0.0f; }

        for (int g_base = 0; g_base < num_groups; g_base += 8) {
            const int g = g_base + sub;
            const bool g_ok = (g < num_groups);
            uint4 wv = {};
            float s = 0.0f;
            if (g_ok) {
                wv = es_ld_evict_first_u32x4(reinterpret_cast<const uint4*>(h_row + (size_t)g * 64) + pos, l2_pol);
                if (pos == 0) s = __half2float(s_row[g]);
            }
            const float s2 = s * s;
            #pragma unroll
            for (int r = 0; r < R_MAX; ++r) {
                if (r >= rows) break;
                int32_t dp = 0;
                if (g_ok) {
                    const int4 xe = __ldg(reinterpret_cast<const int4*>(xq_e + (size_t)r * q_stride + g * 16) + pos);
                    const int4 xo = __ldg(reinterpret_cast<const int4*>(xq_o + (size_t)r * q_stride + g * 16) + pos);
                    dp = screen_dp4a_u4(wv, xe, xo);
                }
                dp += __shfl_xor_sync(0xffffffffu, dp, 1); dp += __shfl_xor_sync(0xffffffffu, dp, 2);
                if (pos == 0 && g_ok) {
                    const size_t goff = (size_t)r * num_groups + g;
                    const float xs = __ldg(xs_in + goff);
                    scr[r] = fmaf(s * xs, (float)(dp - 8 * __ldg(sx_q_in + goff)), scr[r]);
                    var[r] = fmaf(s2, __ldg(sx2_in + goff) + (128.0f * 49.0f / 3.0f) * xs * xs, var[r]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            if (r >= rows) break;
            float sc = scr[r], vr = var[r];
            #pragma unroll
            for (int off = 4; off <= 16; off <<= 1) {
                sc += __shfl_xor_sync(0xffffffffu, sc, off);
                vr += __shfl_xor_sync(0xffffffffu, vr, off);
            }
            if (lane == 0) {
                const float bnd = 3.2f * sqrtf(vr * (1.0f / 12.0f)) + 1e-3f;
                sh_u[warp][r] = fmaxf(sh_u[warp][r], sc + bnd);
                sh_l[warp][r] = fmaxf(sh_l[warp][r], sc - bnd);
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
        for (int r = 0; r < rows; ++r) {
            float u = (lane < 8) ? sh_u[lane][r] : -INFINITY, l = (lane < 8) ? sh_l[lane][r] : -INFINITY;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                u = fmaxf(u, __shfl_xor_sync(0xffffffffu, u, off));
                l = fmaxf(l, __shfl_xor_sync(0xffffffffu, l, off));
            }
            if (lane == 0) { out_block_u[(size_t)r * total_blocks + blk] = u; out_block_l[(size_t)r * total_blocks + blk] = l; }
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger();
}

// Pass 2: Per-row threshold T = max(L), surviving block compaction, and Pass 3 atomic state reset.
__global__ __launch_bounds__(256)
void lm_head_screen_pass2_compact_kernel(
    const float* __restrict__ block_u_all,
    const float* __restrict__ block_l_all,
    int32_t total_blocks,
    int32_t* __restrict__ surv_blocks_all,
    int32_t* __restrict__ d_num_surv,
    uint64_t* __restrict__ d_best_key,
    int32_t* __restrict__ d_done_cnt)
{
    __shared__ float sh_l[8];
    __shared__ float sh_thresh;
    __shared__ int32_t sh_cnt;

    es_internal::es_pdl_wait();

    const int32_t r = (int32_t)blockIdx.y;
    const float* block_u = block_u_all + (size_t)r * total_blocks;
    const float* block_l = block_l_all + (size_t)r * total_blocks;
    int32_t* surv_blocks = surv_blocks_all + (size_t)r * total_blocks;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);

    float local_l = -INFINITY;
    for (int i = (int)threadIdx.x; i < total_blocks; i += 256) {
        local_l = fmaxf(local_l, block_l[i]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_l = fmaxf(local_l, __shfl_xor_sync(0xffffffffu, local_l, off));
    if (lane == 0) sh_l[warp] = local_l;
    __syncthreads();

    if (warp == 0) {
        float t = (lane < 8) ? sh_l[lane] : -INFINITY;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, off));
        if (lane == 0) {
            sh_thresh = t;
            sh_cnt = 0;
            d_best_key[r] = 0ull;
            d_done_cnt[r] = 0;
        }
    }
    __syncthreads();

    const float thresh = sh_thresh;
    for (int i = (int)threadIdx.x; i < total_blocks; i += 256) {
        if (block_u[i] >= thresh) {
            int pos = atomicAdd(&sh_cnt, 1);
            surv_blocks[pos] = i;
        }
    }
    __syncthreads();

    int32_t cnt = sh_cnt;
    if (cnt > 0) {
        if (threadIdx.x == 0) d_num_surv[r] = cnt;
        __syncthreads();
        es_internal::es_pdl_trigger();
        return;
    }

    for (int i = (int)threadIdx.x; i < total_blocks; i += 256) surv_blocks[i] = i;
    if (threadIdx.x == 0) d_num_surv[r] = total_blocks;
    __syncthreads();
    es_internal::es_pdl_trigger();
}

// Pass 3: Persistent exact EXL3 rescore over surviving blocks + fused deterministic argmax writeback.
template <int bits, int cb>
__global__ __launch_bounds__(256, 2)
void lm_head_screen_pass3_rescore_exl3_kernel(
    const half* __restrict__ X_all,
    const uint32_t* __restrict__ B32,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    int32_t k_dim,
    int32_t n_dim,
    int32_t total_blocks,
    const int32_t* __restrict__ surv_blocks_all,
    const int32_t* __restrict__ d_num_surv,
    uint64_t* __restrict__ d_best_key,
    int32_t* __restrict__ d_done_cnt,
    int32_t* __restrict__ d_out_tokens)
{
    __shared__ half2 sh_x[1024];
    __shared__ float sh_red[8][128];
    __shared__ float sh_out[128];
    [[maybe_unused]] __shared__ uint32_t sh_tile[(bits > 5) ? 8 : 1][(bits > 5) ? 64 : 1];

    es_internal::es_pdl_wait();

    const int32_t r = (int32_t)blockIdx.y;
    const half* X = X_all + (size_t)r * (size_t)k_dim;
    const int32_t* surv_blocks = surv_blocks_all + (size_t)r * (size_t)total_blocks;
    const int32_t num_surv = d_num_surv[r];
    float cta_best_v = -INFINITY;
    int32_t cta_best_i = -1;

    for (int32_t s = (int32_t)blockIdx.x; s < num_surv; s += (int32_t)gridDim.x) {
        const int blk_id = surv_blocks[s];
        exl3_wide_nt8_compute<bits, cb>(X, B32, suh, k_dim, n_dim, blk_id * 8, sh_x, sh_red, &sh_tile[0][0], sh_out);
        if ((threadIdx.x >> 5) == 0) screen_warp0_svh_argmax(sh_out, svh, blk_id, cta_best_v, cta_best_i);
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        if (cta_best_i >= 0) {
            const uint64_t key =
                ((uint64_t)screen_float_to_ordered_u32(cta_best_v) << 32) |
                (uint64_t)(~static_cast<uint32_t>(cta_best_i));
            atomicMax(reinterpret_cast<unsigned long long*>(&d_best_key[r]), (unsigned long long)key);
        }
        __threadfence();
        if (atomicAdd(&d_done_cnt[r], 1) == (int32_t)gridDim.x - 1) {
            const uint64_t best = atomicOr(reinterpret_cast<unsigned long long*>(&d_best_key[r]), 0ull);
            const uint32_t tie = (uint32_t)(best & 0xFFFFFFFFull);
            d_out_tokens[r] = (tie == 0u) ? 0 : (int32_t)(~tie);
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger();
}

template <int cb>
static cudaError_t launch_screen_rescore_cb(
    dim3 grid, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh,
    int32_t k_dim, int32_t n_dim, int32_t total_blocks, int32_t bpw,
    const int32_t* surv_blocks, const int32_t* d_num_surv,
    uint64_t* d_best_key, int32_t* d_done_cnt, int32_t* d_out_tokens)
{
    switch (bpw) {
        case 1: return es_internal::launch_kernel_pdl(lm_head_screen_pass3_rescore_exl3_kernel<1, cb>, grid, dim3(256, 1, 1), 0, stream, X, B32, suh, svh, k_dim, n_dim, total_blocks, surv_blocks, d_num_surv, d_best_key, d_done_cnt, d_out_tokens);
        case 2: return es_internal::launch_kernel_pdl(lm_head_screen_pass3_rescore_exl3_kernel<2, cb>, grid, dim3(256, 1, 1), 0, stream, X, B32, suh, svh, k_dim, n_dim, total_blocks, surv_blocks, d_num_surv, d_best_key, d_done_cnt, d_out_tokens);
        case 3: return es_internal::launch_kernel_pdl(lm_head_screen_pass3_rescore_exl3_kernel<3, cb>, grid, dim3(256, 1, 1), 0, stream, X, B32, suh, svh, k_dim, n_dim, total_blocks, surv_blocks, d_num_surv, d_best_key, d_done_cnt, d_out_tokens);
        case 4: return es_internal::launch_kernel_pdl(lm_head_screen_pass3_rescore_exl3_kernel<4, cb>, grid, dim3(256, 1, 1), 0, stream, X, B32, suh, svh, k_dim, n_dim, total_blocks, surv_blocks, d_num_surv, d_best_key, d_done_cnt, d_out_tokens);
        case 5: return es_internal::launch_kernel_pdl(lm_head_screen_pass3_rescore_exl3_kernel<5, cb>, grid, dim3(256, 1, 1), 0, stream, X, B32, suh, svh, k_dim, n_dim, total_blocks, surv_blocks, d_num_surv, d_best_key, d_done_cnt, d_out_tokens);
        case 6: return es_internal::launch_kernel_pdl(lm_head_screen_pass3_rescore_exl3_kernel<6, cb>, grid, dim3(256, 1, 1), 0, stream, X, B32, suh, svh, k_dim, n_dim, total_blocks, surv_blocks, d_num_surv, d_best_key, d_done_cnt, d_out_tokens);
        case 7: return es_internal::launch_kernel_pdl(lm_head_screen_pass3_rescore_exl3_kernel<7, cb>, grid, dim3(256, 1, 1), 0, stream, X, B32, suh, svh, k_dim, n_dim, total_blocks, surv_blocks, d_num_surv, d_best_key, d_done_cnt, d_out_tokens);
        case 8: return es_internal::launch_kernel_pdl(lm_head_screen_pass3_rescore_exl3_kernel<8, cb>, grid, dim3(256, 1, 1), 0, stream, X, B32, suh, svh, k_dim, n_dim, total_blocks, surv_blocks, d_num_surv, d_best_key, d_done_cnt, d_out_tokens);
        default: return cudaErrorInvalidValue;
    }
}

}  // namespace

extern "C" {

es_status_t es_build_draft_lm_head_32k_exl3(
    const void* trellis, const void* suh, const void* svh,
    int8_t* out_w_i8, void* out_scales_f16, int32_t* out_token_ids,
    int32_t k, int32_t n, int32_t bpw, int32_t cb, int32_t draft_vocab_n, es_stream_t stream)
{
    if (!trellis || !out_w_i8 || !out_scales_f16 || !out_token_ids ||
        k <= 0 || n <= 0 || (k & 127) != 0 || (n & 127) != 0 ||
        bpw < 1 || bpw > 8 || cb < 0 || cb > 2 ||
        draft_vocab_n <= 0 || draft_vocab_n > n) {
        return ES_ERR_INVALID_ARG;
    }

    const int32_t ctrl_count = (draft_vocab_n >= DRAFT_CTRL_COUNT) ? DRAFT_CTRL_COUNT : 0;
    const int32_t base_n = draft_vocab_n - ctrl_count;
    int32_t ctrl_base = 0;
    if (ctrl_count > 0) {
        if (n == 248320 && DRAFT_CTRL_START + ctrl_count <= n && base_n <= DRAFT_CTRL_START) {
            ctrl_base = DRAFT_CTRL_START;
        } else {
            ctrl_base = n - ctrl_count;
        }
    }

    cudaStream_t cu_stream = (cudaStream_t)stream;
    const dim3 id_grid((unsigned)((draft_vocab_n + 255) / 256), 1, 1);
    build_draft_token_ids_kernel<<<id_grid, 256, 0, cu_stream>>>(out_token_ids, base_n, ctrl_base, draft_vocab_n);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    const int32_t num_base_blocks = (base_n + 127) >> 7;
    int32_t cblk0 = 0;
    int32_t cblk1 = 0;
    int32_t num_ctrl_blocks = 0;
    if (ctrl_count > 0) {
        cblk0 = ctrl_base >> 7;
        cblk1 = (ctrl_base + ctrl_count - 1) >> 7;
        num_ctrl_blocks = (cblk1 == cblk0) ? 1 : 2;
    }

    const dim3 grid((unsigned)(num_base_blocks + num_ctrl_blocks), (unsigned)(k >> 7), 1);
    cudaError_t err = cudaSuccess;
    switch (cb) {
        case 0: err = launch_build_draft_cb<0>(grid, cu_stream, (const uint32_t*)trellis, (const half*)suh, (const half*)svh, out_w_i8, (half*)out_scales_f16, k, n, bpw, base_n, num_base_blocks, ctrl_base, ctrl_count, cblk0, cblk1); break;
        case 1: err = launch_build_draft_cb<1>(grid, cu_stream, (const uint32_t*)trellis, (const half*)suh, (const half*)svh, out_w_i8, (half*)out_scales_f16, k, n, bpw, base_n, num_base_blocks, ctrl_base, ctrl_count, cblk0, cblk1); break;
        case 2: err = launch_build_draft_cb<2>(grid, cu_stream, (const uint32_t*)trellis, (const half*)suh, (const half*)svh, out_w_i8, (half*)out_scales_f16, k, n, bpw, base_n, num_base_blocks, ctrl_base, ctrl_count, cblk0, cblk1); break;
        default: return ES_ERR_INVALID_ARG;
    }
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_draft_lm_head_32k_argmax_v2(
    const void* x_f16, const int8_t* draft_w_i8, const void* draft_scales_f16,
    const int32_t* draft_token_ids, int32_t draft_vocab_n,
    const void* full_trellis, const void* full_suh, const void* full_svh,
    const int32_t* d_supp_blocks, const int32_t* d_num_supp_blocks,
    int32_t k, int32_t n, int32_t bpw, int32_t cb, int32_t* d_out_token, es_stream_t stream)
{
    if (!x_f16 || !draft_w_i8 || !draft_scales_f16 || !draft_token_ids || !d_out_token ||
        draft_vocab_n <= 0 || k <= 0 || (k & 127) != 0 || k > DRAFT_MAX_K) {
        return ES_ERR_INVALID_ARG;
    }
    const bool use_supp = (d_supp_blocks != nullptr && d_num_supp_blocks != nullptr);
    if (use_supp) {
        if (!full_trellis || n <= 0 || (n & 127) != 0 || bpw < 1 || bpw > 8 || cb < 0 || cb > 2) {
            return ES_ERR_INVALID_ARG;
        }
    }

    LmScreenScratch* sc = get_lm_screen_scratch();
    if (!sc) return ES_ERR_CUDA;

    cudaStream_t cu_stream = (cudaStream_t)stream;
    int32_t draft_ctas = (draft_vocab_n + 127) >> 7;
    if (draft_ctas > DRAFT_MAX_CTAS) draft_ctas = DRAFT_MAX_CTAS;
    if (draft_ctas < 1) draft_ctas = 1;

    cudaError_t err = es_internal::launch_kernel_pdl(
        draft_lm_head_32k_dp4a_argmax_kernel,
        dim3((unsigned)draft_ctas, 1, 1), dim3(256, 1, 1), 0, cu_stream,
        (const half*)x_f16, draft_w_i8, (const half*)draft_scales_f16, draft_token_ids,
        draft_vocab_n, k, sc->d_red_vals, sc->d_red_idxs);
    if (err != cudaSuccess) return ES_ERR_CUDA;

    int32_t total_items = draft_ctas;
    if (use_supp) {
        constexpr float r_scale = 0.088388347648f;
        const half* fast_x = (const half*)x_f16;
        const half* fast_suh = (const half*)full_suh;
        if (full_suh != nullptr && (size_t)k <= es_internal::HAD_X_SCRATCH_CAP) {
            half* d_had_x = es_internal::get_had_x_scratch();
            if (!d_had_x) return ES_ERR_CUDA;
            if (es_internal::es_exl3_launch_had128(
                    true, false, false, true,
                    (const half*)x_f16, d_had_x, (const half*)full_suh, r_scale, 1, k, cu_stream) != cudaSuccess) {
                return ES_ERR_CUDA;
            }
            fast_x = d_had_x;
            fast_suh = nullptr;
        }

        const dim3 sgrid((unsigned)DRAFT_SUPP_CTAS, 1, 1);
        switch (cb) {
            case 0: err = launch_draft_supp_block_cb<0>(sgrid, cu_stream, fast_x, (const uint32_t*)full_trellis, fast_suh, (const half*)full_svh, d_supp_blocks, d_num_supp_blocks, k, n, bpw, sc->d_red_vals + draft_ctas, sc->d_red_idxs + draft_ctas); break;
            case 1: err = launch_draft_supp_block_cb<1>(sgrid, cu_stream, fast_x, (const uint32_t*)full_trellis, fast_suh, (const half*)full_svh, d_supp_blocks, d_num_supp_blocks, k, n, bpw, sc->d_red_vals + draft_ctas, sc->d_red_idxs + draft_ctas); break;
            case 2: err = launch_draft_supp_block_cb<2>(sgrid, cu_stream, fast_x, (const uint32_t*)full_trellis, fast_suh, (const half*)full_svh, d_supp_blocks, d_num_supp_blocks, k, n, bpw, sc->d_red_vals + draft_ctas, sc->d_red_idxs + draft_ctas); break;
            default: return ES_ERR_INVALID_ARG;
        }
        if (err != cudaSuccess) return ES_ERR_CUDA;
        total_items += DRAFT_SUPP_CTAS;
    }

    err = es_internal::launch_kernel_pdl(
        lm_screen_argmax_stage2_kernel,
        dim3(1, 1, 1), dim3(256, 1, 1), 0, cu_stream,
        sc->d_red_vals, sc->d_red_idxs, total_items, d_out_token);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_build_lm_head_screen_4bit_exl3(
    const void* trellis,
    const void* suh,
    const void* svh,
    uint8_t* out_hi_nibbles,
    void* out_scales_f16,
    int32_t k,
    int32_t n,
    int32_t bpw,
    int32_t cb,
    es_stream_t stream)
{
    if (!trellis || !out_hi_nibbles || !out_scales_f16 ||
        k <= 0 || n <= 0 || (k & 127) != 0 || (n & 127) != 0 ||
        bpw < 1 || bpw > 8 || cb < 0 || cb > 2) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = (cudaStream_t)stream;
    const dim3 grid((unsigned)(n >> 7), (unsigned)(k >> 7), 1);
    cudaError_t err = cudaSuccess;
    switch (cb) {
        case 0: err = launch_build_screen_4bit_cb<0>(grid, cu_stream, (const uint32_t*)trellis, (const half*)suh, (const half*)svh, out_hi_nibbles, (half*)out_scales_f16, k, n, bpw); break;
        case 1: err = launch_build_screen_4bit_cb<1>(grid, cu_stream, (const uint32_t*)trellis, (const half*)suh, (const half*)svh, out_hi_nibbles, (half*)out_scales_f16, k, n, bpw); break;
        case 2: err = launch_build_screen_4bit_cb<2>(grid, cu_stream, (const uint32_t*)trellis, (const half*)suh, (const half*)svh, out_hi_nibbles, (half*)out_scales_f16, k, n, bpw); break;
        default: return ES_ERR_INVALID_ARG;
    }
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_lm_head_screen_argmax_f16_rows(
    const void* x_f16, const uint8_t* hi_nibbles, const void* scales_f16,
    const void* full_trellis, const void* full_suh, const void* full_svh,
    int32_t rows, int32_t k, int32_t n, int32_t bpw, int32_t cb,
    int32_t* d_out_tokens, es_stream_t stream)
{
    if (!x_f16 || !hi_nibbles || !scales_f16 || !full_trellis || !d_out_tokens ||
        rows <= 0 || rows > SCREEN_MAX_ROWS ||
        k <= 0 || n <= 0 || (k & 127) != 0 || (n & 127) != 0 || k > DRAFT_MAX_K ||
        bpw < 1 || bpw > 8 || cb < 0 || cb > 2) {
        return ES_ERR_INVALID_ARG;
    }

    const int32_t total_blocks = n >> 7;
    if (total_blocks <= 0 || total_blocks > SCREEN_MAX_BLOCKS) {
        return ES_ERR_UNSUPPORTED;
    }

    LmScreenScratch* sc = get_lm_screen_scratch();
    if (!sc) return ES_ERR_CUDA;

    cudaStream_t cu_stream = (cudaStream_t)stream;
    cudaError_t err = cudaSuccess;

    if (rows == 1) {
        err = es_internal::launch_kernel_pdl(
            lm_head_screen_pass1_4bit_kernel,
            dim3((unsigned)total_blocks, 1, 1), dim3(256, 1, 1), 0, cu_stream,
            (const half*)x_f16, hi_nibbles, (const half*)scales_f16,
            k, sc->d_block_u, sc->d_block_l);
    } else {
        err = es_internal::launch_kernel_pdl(
            lm_head_screen_quant_x_rows_kernel,
            dim3((unsigned)rows, 1, 1), dim3(256, 1, 1), 0, cu_stream,
            (const half*)x_f16, k, sc->d_xq_e, sc->d_xq_o, sc->d_xs, sc->d_sx2, sc->d_sx_q);
        if (err != cudaSuccess) return ES_ERR_CUDA;
        const dim3 p1_grid((unsigned)total_blocks, 1, 1);
        if (rows <= 4) {
            err = es_internal::launch_kernel_pdl(
                lm_head_screen_pass1_4bit_rows_kernel<4>, p1_grid, dim3(256, 1, 1), 0, cu_stream,
                sc->d_xq_e, sc->d_xq_o, sc->d_xs, sc->d_sx2, sc->d_sx_q,
                hi_nibbles, (const half*)scales_f16, rows, k, total_blocks, sc->d_block_u, sc->d_block_l);
        } else if (rows <= 8) {
            err = es_internal::launch_kernel_pdl(
                lm_head_screen_pass1_4bit_rows_kernel<8>, p1_grid, dim3(256, 1, 1), 0, cu_stream,
                sc->d_xq_e, sc->d_xq_o, sc->d_xs, sc->d_sx2, sc->d_sx_q,
                hi_nibbles, (const half*)scales_f16, rows, k, total_blocks, sc->d_block_u, sc->d_block_l);
        } else {
            err = es_internal::launch_kernel_pdl(
                lm_head_screen_pass1_4bit_rows_kernel<16>, p1_grid, dim3(256, 1, 1), 0, cu_stream,
                sc->d_xq_e, sc->d_xq_o, sc->d_xs, sc->d_sx2, sc->d_sx_q,
                hi_nibbles, (const half*)scales_f16, rows, k, total_blocks, sc->d_block_u, sc->d_block_l);
        }
    }
    if (err != cudaSuccess) return ES_ERR_CUDA;

    err = es_internal::launch_kernel_pdl(
        lm_head_screen_pass2_compact_kernel,
        dim3(1, (unsigned)rows, 1), dim3(256, 1, 1), 0, cu_stream,
        sc->d_block_u, sc->d_block_l, total_blocks, sc->d_surv_blocks, sc->d_num_surv,
        sc->d_best_key, sc->d_done_cnt);
    if (err != cudaSuccess) return ES_ERR_CUDA;

    const int32_t max_ctas = (rows == 1) ? SCREEN_RESCORE_CTAS : 64;
    const int32_t rescore_ctas = (total_blocks < max_ctas) ? total_blocks : max_ctas;
    const dim3 rgrid((unsigned)rescore_ctas, (unsigned)rows, 1);
    switch (cb) {
        case 0: err = launch_screen_rescore_cb<0>(rgrid, cu_stream, (const half*)x_f16, (const uint32_t*)full_trellis, (const half*)full_suh, (const half*)full_svh, k, n, total_blocks, bpw, sc->d_surv_blocks, sc->d_num_surv, sc->d_best_key, sc->d_done_cnt, d_out_tokens); break;
        case 1: err = launch_screen_rescore_cb<1>(rgrid, cu_stream, (const half*)x_f16, (const uint32_t*)full_trellis, (const half*)full_suh, (const half*)full_svh, k, n, total_blocks, bpw, sc->d_surv_blocks, sc->d_num_surv, sc->d_best_key, sc->d_done_cnt, d_out_tokens); break;
        case 2: err = launch_screen_rescore_cb<2>(rgrid, cu_stream, (const half*)x_f16, (const uint32_t*)full_trellis, (const half*)full_suh, (const half*)full_svh, k, n, total_blocks, bpw, sc->d_surv_blocks, sc->d_num_surv, sc->d_best_key, sc->d_done_cnt, d_out_tokens); break;
        default: return ES_ERR_INVALID_ARG;
    }
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_lm_head_screen_argmax_f16(
    const void* x_f16, const uint8_t* hi_nibbles, const void* scales_f16,
    const void* full_trellis, const void* full_suh, const void* full_svh,
    int32_t k, int32_t n, int32_t bpw, int32_t cb, int32_t* d_out_token, es_stream_t stream)
{
    return es_lm_head_screen_argmax_f16_rows(
        x_f16, hi_nibbles, scales_f16, full_trellis, full_suh, full_svh,
        1, k, n, bpw, cb, d_out_token, stream);
}

}  // extern "C"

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

static LmTopkBatchScratch* get_lm_topk_batch_scratch() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        return nullptr;
    }
    LmTopkBatchScratch& sc = s_topk_batch_scratch[dev];
    if (sc.ready.load(std::memory_order_acquire)) {
        return &sc;
    }
    std::lock_guard<std::mutex> lock(s_topk_batch_scratch_mu);
    if (sc.ready.load(std::memory_order_relaxed)) {
        return &sc;
    }
    const size_t cap = (size_t)TOPK_BATCH_MAX_ROWS * (size_t)TOPK_BATCH_MAX_CTAS * (size_t)TOPK_BATCH_MAX_K;
    if (cudaMalloc(&sc.d_vals, cap * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.d_ids, cap * sizeof(int32_t)) != cudaSuccess) {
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
    if (use_sh_x) {
        for (int h = (int)threadIdx.x; h < hidden; h += 256) {
            sh_x[h] = x_row[h];
        }
    }
    for (int k = lane; k < top_k; k += 32) {
        sh_v[warp][k] = -INFINITY;
        sh_i[warp][k] = -1;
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
    void* stream)
{
    if (!out_ids || !out_logits || !x_f16 || !w_f16 ||
        rows <= 0 || rows > TOPK_BATCH_MAX_ROWS ||
        vocab <= 0 || hidden <= 0 ||
        top_k < 1 || top_k > TOPK_BATCH_MAX_K) {
        return ES_ERR_INVALID_ARG;
    }

    LmTopkBatchScratch* sc = get_lm_topk_batch_scratch();
    if (!sc) return ES_ERR_CUDA;

    cudaStream_t cu_stream = (cudaStream_t)stream;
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
