#include <atomic>
#include "gemv/exl3_wide/gemv_wide_common.cuh"

namespace {

static int get_argmax_sm_count() {
    static std::atomic<int> cached[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 128;
    int v = cached[dev].load(std::memory_order_relaxed);
    if (v > 0) return v;
    int sm = 0;
    v = (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0)
        ? sm
        : 128;
    cached[dev].store(v, std::memory_order_relaxed);
    return v;
}

template <int bits, int cb>
__global__ __launch_bounds__(128, (bits <= 4) ? 4 : 3)
void exl3_gemv_mma_z_argmax_kernel(
    const half* __restrict__ X,
    const uint32_t* __restrict__ B32,
    const half* __restrict__ svh,
    int32_t k_dim,
    int32_t n_dim,
    const uint16_t* __restrict__ d_hot_blocks,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs)
{
    __shared__ Exl3MmaSmem sh;
    __shared__ int sh_last;

    const int blk_id = (d_hot_blocks != nullptr) ? (int)d_hot_blocks[blockIdx.x] : (int)blockIdx.x;
    const int nt_base = blk_id * 8;
    const int n0 = nt_base * 16;

    es_internal::es_pdl_wait();

    float acc[8][2][2];
    exl3_mma_z_nt8_compute_r8<bits, cb, 4, false>(
        X, B32, nullptr, 1, k_dim, n_dim, nt_base, sh, acc, 0, k_dim);
    exl3_mma_nt8_epilogue_r8(
        acc, sh, sh_last, 0, 1, 1, n0, svh,
        nullptr, nullptr, 0, (size_t)n_dim, (size_t)n0,
        [&](int /*row*/, es_half4 outv, int lane) {
            float2 lo = __half22float2(outv.x);
            float2 hi = __half22float2(outv.y);
            int32_t base_col = n0 + lane * 4;
            float v0 = isnan(lo.x) ? -INFINITY : lo.x;
            float v1 = isnan(lo.y) ? -INFINITY : lo.y;
            float v2 = isnan(hi.x) ? -INFINITY : hi.x;
            float v3 = isnan(hi.y) ? -INFINITY : hi.y;
            float best_v = v0;
            int32_t best_i = base_col + 0;
            if (v1 > best_v) { best_v = v1; best_i = base_col + 1; }
            if (v2 > best_v) { best_v = v2; best_i = base_col + 2; }
            if (v3 > best_v) { best_v = v3; best_i = base_col + 3; }

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if (lane == 0) {
                block_vals[blockIdx.x] = best_v;
                block_idxs[blockIdx.x] = best_i;
            }
        });
    es_internal::es_pdl_trigger_block();
}

template <int cb>
static cudaError_t launch_exl3_mma_z_argmax_cb(
    dim3 grid, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* svh,
    int32_t k_dim, int32_t n_dim, int32_t bpw,
    const uint16_t* d_hot_blocks, float* d_bvals, int32_t* d_bidxs)
{
    switch (bpw) {
        case 3: return es_internal::launch_kernel_pdl(exl3_gemv_mma_z_argmax_kernel<3, cb>, grid, dim3(128, 1, 1), 0, stream, X, B32, svh, k_dim, n_dim, d_hot_blocks, d_bvals, d_bidxs);
        case 4: return es_internal::launch_kernel_pdl(exl3_gemv_mma_z_argmax_kernel<4, cb>, grid, dim3(128, 1, 1), 0, stream, X, B32, svh, k_dim, n_dim, d_hot_blocks, d_bvals, d_bidxs);
        case 5: return es_internal::launch_kernel_pdl(exl3_gemv_mma_z_argmax_kernel<5, cb>, grid, dim3(128, 1, 1), 0, stream, X, B32, svh, k_dim, n_dim, d_hot_blocks, d_bvals, d_bidxs);
        case 6: return es_internal::launch_kernel_pdl(exl3_gemv_mma_z_argmax_kernel<6, cb>, grid, dim3(128, 1, 1), 0, stream, X, B32, svh, k_dim, n_dim, d_hot_blocks, d_bvals, d_bidxs);
        default: return cudaErrorInvalidValue;
    }
}

template <int bits, int cb>
__global__ __launch_bounds__(256, (bits <= 4 && !(bits == 3 && cb == 2)) ? 3 : 2)
void exl3_gemv_fast_wide_argmax_kernel(
    const half* __restrict__ X,
    const uint32_t* __restrict__ B32,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    int32_t k_dim,
    int32_t n_dim,
    const uint16_t* __restrict__ d_hot_blocks,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs)
{
    __shared__ half2 sh_x[1024];
    __shared__ float sh_red[8][132]; // +4 pad (16B aligned) avoids bank conflicts
    __shared__ float sh_out[128];
    __shared__ int sh_nt_base;
    [[maybe_unused]] __shared__ uint32_t sh_tile[(bits > 5) ? 8 : 1][(bits > 5) ? 68 : 1]; // +4 pad (16B aligned)

    // Hoist read-only block metadata & first-word weight prefetch above PDL wait.
    const int blk_id = (d_hot_blocks != nullptr) ? (int)d_hot_blocks[blockIdx.x] : (int)blockIdx.x;
    const int nt_base = blk_id * 8;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    if (threadIdx.x == 0) sh_nt_base = nt_base;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    {
        const int ntiles = n_dim >> 4;
        constexpr int TILE_U32 = 8 * bits;
        if ((warp << 4) < k_dim && nt_base < ntiles) {
            const uint32_t* bp0 = B32 + ((size_t)warp * (size_t)ntiles + (size_t)nt_base) * (size_t)TILE_U32;
            const uint32_t* pf_ptr = bp0 + lane;
            asm volatile("prefetch.global.L1 [%0];\n" :: "l"(pf_ptr));
        }
    }
#endif

    es_internal::es_pdl_wait();

    constexpr bool USE_DIRECT_F32 = (bits == 3 || bits == 4 || bits == 5);
    exl3_wide_nt8_compute<bits, cb, USE_DIRECT_F32>(X, B32, suh, k_dim, n_dim, nt_base, sh_x, sh_red, &sh_tile[0][0], sh_out);

    if (warp == 0) {
        const int n0 = sh_nt_base * 16;
        es_half4 outv = exl3_wide_nt8_svh_warp0(sh_out, svh, n0, lane);
        float2 lo = __half22float2(outv.x);
        float2 hi = __half22float2(outv.y);
        int32_t base_col = n0 + lane * 4;
        float v0 = isnan(lo.x) ? -INFINITY : lo.x;
        float v1 = isnan(lo.y) ? -INFINITY : lo.y;
        float v2 = isnan(hi.x) ? -INFINITY : hi.x;
        float v3 = isnan(hi.y) ? -INFINITY : hi.y;
        float best_v = v0;
        int32_t best_i = base_col + 0;
        if (v1 > best_v) { best_v = v1; best_i = base_col + 1; }
        if (v2 > best_v) { best_v = v2; best_i = base_col + 2; }
        if (v3 > best_v) { best_v = v3; best_i = base_col + 3; }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            block_vals[blockIdx.x] = best_v;
            block_idxs[blockIdx.x] = best_i;
        }
        es_internal::es_pdl_trigger_warp();
    }
}

__device__ __forceinline__ uint64_t exl3_argmax_pack_key(float v, int32_t idx) {
    if (idx < 0) return 0ull;
    if (isnan(v)) v = -INFINITY;
    if (v == 0.0f) v = 0.0f;
    uint32_t u = __float_as_uint(v);
    uint32_t mask = -int32_t(u >> 31) | 0x80000000u;
    uint32_t ord = u ^ mask;
    return ((uint64_t)ord << 32) | (uint64_t)(0xFFFFFFFFu - (uint32_t)idx);
}

__global__ __launch_bounds__(256, 1)
void exl3_argmax_stage2_kernel(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idxs,
    int32_t num_blocks,
    int32_t* __restrict__ d_out_tok)
{
    __shared__ uint64_t sh_key[8];
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool vec4_ok = (num_blocks >= 4) &&
                         ((reinterpret_cast<uintptr_t>(block_vals) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(block_idxs) & 15) == 0);
    const int n4 = vec4_ok ? (num_blocks >> 2) : 0;
    const float4* v4_ptr = reinterpret_cast<const float4*>(block_vals);
    const int4* i4_ptr = reinterpret_cast<const int4*>(block_idxs);

    es_internal::es_pdl_wait();

    uint64_t best = 0ull;
    if (vec4_ok) {
        const float4* vp = v4_ptr + tid;
        const float4* vp_end = v4_ptr + n4;
        const int4* ip = i4_ptr + tid;
        #pragma unroll 2
        for (; vp < vp_end; vp += 256, ip += 256) {
            float4 vv = __ldcg(vp);
            int4 ii = __ldcg(ip);
            uint64_t k0 = exl3_argmax_pack_key(vv.x, ii.x);
            uint64_t k1 = exl3_argmax_pack_key(vv.y, ii.y);
            uint64_t k2 = exl3_argmax_pack_key(vv.z, ii.z);
            uint64_t k3 = exl3_argmax_pack_key(vv.w, ii.w);
            uint64_t m01 = (k0 > k1) ? k0 : k1;
            uint64_t m23 = (k2 > k3) ? k2 : k3;
            uint64_t m = (m01 > m23) ? m01 : m23;
            if (m > best) best = m;
        }
        const int tail_start = (n4 << 2) + tid;
        const float* v_tail = block_vals + tail_start;
        const float* v_end = block_vals + num_blocks;
        const int32_t* i_tail = block_idxs + tail_start;
        #pragma unroll 1
        for (; v_tail < v_end; v_tail += 256, i_tail += 256) {
            uint64_t k = exl3_argmax_pack_key(__ldcg(v_tail), __ldcg(i_tail));
            if (k > best) best = k;
        }
    } else {
        const float* vp = block_vals + tid;
        const float* vp_end = block_vals + num_blocks;
        const int32_t* ip = block_idxs + tid;
        #pragma unroll 1
        for (; vp < vp_end; vp += 256, ip += 256) {
            uint64_t k = exl3_argmax_pack_key(__ldcg(vp), __ldcg(ip));
            if (k > best) best = k;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint64_t ok = __shfl_xor_sync(0xffffffffu, best, off);
        if (ok > best) best = ok;
    }
    if (lane == 0) {
        sh_key[warp] = best;
    }
    __syncthreads();

    if (warp == 0) {
        uint64_t k = (lane < 8) ? sh_key[lane] : 0ull;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            uint64_t ok = __shfl_xor_sync(0xffffffffu, k, off);
            if (ok > k) k = ok;
        }
        if (lane == 0) {
            d_out_tok[0] = (k != 0ull) ? (int32_t)(0xFFFFFFFFu - (uint32_t)k) : 0;
        }
        es_internal::es_pdl_trigger_warp();
    }
}

template <int cb>
static cudaError_t launch_exl3_wide_argmax_cb(
    dim3 grid, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh,
    int32_t k_dim, int32_t n_dim, int32_t bpw,
    const uint16_t* d_hot_blocks, float* block_vals, int32_t* block_idxs)
{
    switch (bpw) {
        case 1: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_argmax_kernel<1, cb>, grid, dim3(256, 1, 1), 0, stream, X, B32, suh, svh, k_dim, n_dim, d_hot_blocks, block_vals, block_idxs);
        case 2: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_argmax_kernel<2, cb>, grid, dim3(256, 1, 1), 0, stream, X, B32, suh, svh, k_dim, n_dim, d_hot_blocks, block_vals, block_idxs);
        case 3: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_argmax_kernel<3, cb>, grid, dim3(256, 1, 1), 0, stream, X, B32, suh, svh, k_dim, n_dim, d_hot_blocks, block_vals, block_idxs);
        case 4: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_argmax_kernel<4, cb>, grid, dim3(256, 1, 1), 0, stream, X, B32, suh, svh, k_dim, n_dim, d_hot_blocks, block_vals, block_idxs);
        case 5: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_argmax_kernel<5, cb>, grid, dim3(256, 1, 1), 0, stream, X, B32, suh, svh, k_dim, n_dim, d_hot_blocks, block_vals, block_idxs);
        case 6: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_argmax_kernel<6, cb>, grid, dim3(256, 1, 1), 0, stream, X, B32, suh, svh, k_dim, n_dim, d_hot_blocks, block_vals, block_idxs);
        case 7: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_argmax_kernel<7, cb>, grid, dim3(256, 1, 1), 0, stream, X, B32, suh, svh, k_dim, n_dim, d_hot_blocks, block_vals, block_idxs);
        case 8: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_argmax_kernel<8, cb>, grid, dim3(256, 1, 1), 0, stream, X, B32, suh, svh, k_dim, n_dim, d_hot_blocks, block_vals, block_idxs);
        default: return cudaErrorInvalidValue;
    }
}

}  // namespace

extern "C" {

es_status_t es_gemv_exl3_argmax_f16(
    const void* x_f16, const void* trellis, const void* suh, const void* svh,
    int32_t* d_out_tok, int32_t k, int32_t n, int32_t bpw, int32_t cb,
    const uint16_t* d_hot_blocks, int32_t num_hot_blocks, es_stream_t stream)
{
    if (!x_f16 || !trellis || !d_out_tok || k <= 0 || n <= 0 ||
        (k & 15) != 0 || (n & 127) != 0 || bpw < 1 || bpw > 8 || cb < 0 || cb > 2) {
        return ES_ERR_INVALID_ARG;
    }
    if (suh && (k & 127) != 0) return ES_ERR_INVALID_ARG;

    const int32_t total_blocks = n >> 7;
    const bool use_hot = (d_hot_blocks != nullptr && num_hot_blocks > 0);
    const int32_t launch_blocks = use_hot ? num_hot_blocks : total_blocks;
    if (launch_blocks <= 0 || launch_blocks > es_internal::LM_ARGMAX_MAX_BLOCKS) {
        return ES_ERR_UNSUPPORTED;
    }

    cudaStream_t cu_stream = (cudaStream_t)stream;
    constexpr float r_scale = 0.088388347648f;

    const half* fast_x = (const half*)x_f16;
    const half* fast_suh = (const half*)suh;
    if (suh != nullptr && (size_t)k <= es_internal::HAD_X_SCRATCH_CAP) {
        half* d_had_x = es_internal::get_had_x_scratch(cu_stream);
        if (!d_had_x) return ES_ERR_CUDA;
        if (es_internal::es_exl3_launch_had128(
                true, false, false, true,
                (const half*)x_f16, d_had_x, (const half*)suh, r_scale, 1, k, cu_stream) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
        fast_x = d_had_x;
        fast_suh = nullptr;
    }

    float* d_bvals = nullptr;
    int32_t* d_bidxs = nullptr;
    if (!es_internal::get_lm_argmax_bufs_stream(cu_stream, &d_bvals, &d_bidxs)) {
        return ES_ERR_CUDA;
    }

    dim3 grid((unsigned)launch_blocks, 1, 1);
    const uint16_t* hot_ptr = use_hot ? d_hot_blocks : nullptr;
    cudaError_t err = cudaSuccess;
    if (fast_suh == nullptr && bpw >= 3 && bpw <= 6 && get_argmax_sm_count() >= 164) {
        switch (cb) {
            case 0: err = launch_exl3_mma_z_argmax_cb<0>(grid, cu_stream, fast_x, (const uint32_t*)trellis, (const half*)svh, k, n, bpw, hot_ptr, d_bvals, d_bidxs); break;
            case 1: err = launch_exl3_mma_z_argmax_cb<1>(grid, cu_stream, fast_x, (const uint32_t*)trellis, (const half*)svh, k, n, bpw, hot_ptr, d_bvals, d_bidxs); break;
            case 2: err = launch_exl3_mma_z_argmax_cb<2>(grid, cu_stream, fast_x, (const uint32_t*)trellis, (const half*)svh, k, n, bpw, hot_ptr, d_bvals, d_bidxs); break;
            default: return ES_ERR_INVALID_ARG;
        }
    } else {
        switch (cb) {
            case 0: err = launch_exl3_wide_argmax_cb<0>(grid, cu_stream, fast_x, (const uint32_t*)trellis, fast_suh, (const half*)svh, k, n, bpw, hot_ptr, d_bvals, d_bidxs); break;
            case 1: err = launch_exl3_wide_argmax_cb<1>(grid, cu_stream, fast_x, (const uint32_t*)trellis, fast_suh, (const half*)svh, k, n, bpw, hot_ptr, d_bvals, d_bidxs); break;
            case 2: err = launch_exl3_wide_argmax_cb<2>(grid, cu_stream, fast_x, (const uint32_t*)trellis, fast_suh, (const half*)svh, k, n, bpw, hot_ptr, d_bvals, d_bidxs); break;
            default: return ES_ERR_INVALID_ARG;
        }
    }
    if (err != cudaSuccess) return ES_ERR_CUDA;

    err = es_internal::launch_kernel_pdl(
        exl3_argmax_stage2_kernel,
        dim3(1, 1, 1), dim3(256, 1, 1), 0, cu_stream,
        d_bvals, d_bidxs, launch_blocks, d_out_tok);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
