#include "moe/moe_common.cuh"
#include <mutex>

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ uint32_t moe_dn_pdl_prefetch_u4(const uint32_t* ptr, uint64_t l2_pol) {
    uint4 v;
#if ES_USE_L2_CACHE_HINT
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(static_cast<unsigned long long>(l2_pol))
        : "memory");
#else
    (void)l2_pol;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
        : "memory");
#endif
    uint32_t tag = (v.x ^ v.y) ^ (v.z ^ v.w);
    asm volatile("" : "+r"(tag) :: "memory");
    return tag;
}
#endif

static float* get_dn_det_scratch(size_t need_floats, cudaStream_t stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
    static std::mutex mu;
    static float* ptrs[16] = {};
    static size_t caps[16] = {};
    std::lock_guard<std::mutex> lock(mu);
    if (caps[dev] >= need_floats && ptrs[dev] != nullptr) {
        return ptrs[dev];
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    if (ptrs[dev] != nullptr) {
        cudaFree(ptrs[dev]);
        ptrs[dev] = nullptr;
        caps[dev] = 0;
    }
    size_t alloc_floats = need_floats < 131072u ? 131072u : need_floats;
    float* p = nullptr;
    if (cudaMalloc(&p, alloc_floats * sizeof(float)) != cudaSuccess) {
        return nullptr;
    }
    ptrs[dev] = p;
    caps[dev] = alloc_floats;
    return p;
}

__global__ __launch_bounds__(128)
void moe_dn_det_reduce_to_f32_kernel(
    const float* __restrict__ det_partials,
    float* __restrict__ out_f32,
    int32_t hidden_dim,
    int32_t dn_nchunks,
    int32_t total_contributors)
{
    const int nb = (int)blockIdx.x;
    const int r = (int)blockIdx.y;
    const int col = nb * 128 + (int)threadIdx.x;
    if (col >= hidden_dim) return;

    const int64_t chunk_base = ((int64_t)r * dn_nchunks + nb) * total_contributors * 128 + (int)threadIdx.x;
    float sum = 0.0f;
    for (int c = 0; c < total_contributors; ++c) {
        sum += __ldcg(det_partials + chunk_base + (int64_t)c * 128);
    }
    out_f32[(int64_t)r * hidden_dim + col] = sum;
}

template <bool EVICT_FIRST>
__device__ __forceinline__ uint4 moe_ld_w4(const uint32_t* ptr, uint64_t l2_pol) {
    if constexpr (EVICT_FIRST) {
        return es_ld_evict_first_u32x4(ptr, l2_pol);
    } else {
        (void)l2_pol;
        return __ldcs(reinterpret_cast<const uint4*>(ptr));
    }
}

template <int cb, bool EVICT_FIRST = false>
__device__ __forceinline__ void moe_dn_b3_wnt8_pipelined(
    const uint32_t* __restrict__ d_trellis,
    const half2* __restrict__ sh_x,
    uint32_t* __restrict__ sh_b3_warp,
    int kt_base,
    int chunk_kt,
    int nt_base,
    int ntiles,
    int warp,
    int lane,
    int kl,
    float acc0[8],
    float acc1[8])
{
    constexpr int WK = 8;
    constexpr int B_TILE_U32 = 24;
    const int my_kt = (chunk_kt - warp + WK - 1) >> 3;
    if (my_kt <= 0) return;

    const uint32_t step_u32 = (uint32_t)(WK * ntiles * B_TILE_U32);
    const uint32_t* tp_lane = d_trellis + ((size_t)(kt_base + warp) * ntiles + nt_base) * B_TILE_U32 + lane * 4;
    const half2* sh_x_ptr = sh_x + warp * 8 + kl;

    const uint64_t l2_pol = EVICT_FIRST ? es_evict_first_policy() : 0ULL;

    int w0 = 0, off0 = 0;
    es_lane_start<3>(lane, w0, off0);
    (void)off0;
    const int w1 = (w0 + 1 >= 24) ? 0 : (w0 + 1);

    uint32_t* sh_s0 = sh_b3_warp;
    uint32_t* sh_s1 = sh_b3_warp + 96;

    if (lane < 24) {
        reinterpret_cast<uint4*>(sh_s0)[lane] = moe_ld_w4<EVICT_FIRST>(tp_lane, l2_pol);
    }
    __syncwarp();

    for (int i = 0; i < my_kt; ++i) {
        uint4 q1 = (lane < 24) ? moe_ld_w4<EVICT_FIRST>(tp_lane + 96, l2_pol) : make_uint4(0u, 0u, 0u, 0u);

        const float2 a0f = __half22float2(sh_x_ptr[0]);
        const float2 a1f = __half22float2(sh_x_ptr[4]);
        sh_x_ptr += WK * 8;

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t* tile_s = sh_s0 + j * 24;
            uint32_t w[2] = {tile_s[w0], tile_s[w1]};
            half2 f0[2], f1[2];
            es_decode_lane_z<3, cb>(w, lane, f0, f1);
            const float2 w00 = __half22float2(f0[0]), w01 = __half22float2(f0[1]);
            const float2 w10 = __half22float2(f1[0]), w11 = __half22float2(f1[1]);
            acc0[j] = fmaf(a0f.x, w00.x, fmaf(a0f.y, w00.y, fmaf(a1f.x, w01.x, fmaf(a1f.y, w01.y, acc0[j]))));
            acc1[j] = fmaf(a0f.x, w10.x, fmaf(a0f.y, w10.y, fmaf(a1f.x, w11.x, fmaf(a1f.y, w11.y, acc1[j]))));
        }

        if (lane < 24) {
            reinterpret_cast<uint4*>(sh_s1)[lane] = q1;
        }
        __syncwarp();

        tp_lane += step_u32;
        uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
        if (i + 1 < my_kt && lane < 24) {
            q0 = moe_ld_w4<EVICT_FIRST>(tp_lane, l2_pol);
        }

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t* tile_s = sh_s1 + j * 24;
            uint32_t w[2] = {tile_s[w0], tile_s[w1]};
            half2 f0[2], f1[2];
            es_decode_lane_z<3, cb>(w, lane, f0, f1);
            const float2 w00 = __half22float2(f0[0]), w01 = __half22float2(f0[1]);
            const float2 w10 = __half22float2(f1[0]), w11 = __half22float2(f1[1]);
            acc0[4 + j] = fmaf(a0f.x, w00.x, fmaf(a0f.y, w00.y, fmaf(a1f.x, w01.x, fmaf(a1f.y, w01.y, acc0[4 + j]))));
            acc1[4 + j] = fmaf(a0f.x, w10.x, fmaf(a0f.y, w10.y, fmaf(a1f.x, w11.x, fmaf(a1f.y, w11.y, acc1[4 + j]))));
        }

        if (i + 1 < my_kt) {
            if (lane < 24) {
                reinterpret_cast<uint4*>(sh_s0)[lane] = q0;
            }
            __syncwarp();
        }
    }
}

template <int bits, int cb, int SPLIT_K = 1, bool EVICT_FIRST = false>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__global__ __launch_bounds__(256, (bits == 0 || (bits == 5 && cb == 2)) ? 1 : ((bits == 5 || bits == -1) ? 2 : 3))
#else
__global__ __launch_bounds__(256, (bits == 0) ? 1 : ((bits == 5) ? 2 : 3))
#endif
void moe_exl3_down_accum_kernel(
    const half* __restrict__ act_buf,
    const int32_t* __restrict__ d_expert_ids,
    const float* __restrict__ d_weights,
    const void* const* __restrict__ d_down_trellis,
    const void* const* __restrict__ d_down_suh,
    const void* const* __restrict__ d_down_svh,
    float* __restrict__ out_f32,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t top_k,
    const uint8_t* __restrict__ d_down_bpw = nullptr,
    half* __restrict__ fused_out_f16 = nullptr,
    int* __restrict__ done_counters = nullptr,
    float* __restrict__ det_partials = nullptr)
{
    constexpr int WK = 8;
    constexpr int WNT = 8;
    constexpr int CHUNK_K = 640;
    [[maybe_unused]] constexpr int TILE_U32 = 8 * bits;
    (void)out_f32;

    const int nb = (int)blockIdx.x;
    const int k = (int)blockIdx.y;
    const int sk = (SPLIT_K > 1) ? (int)(blockIdx.z % (unsigned)SPLIT_K) : 0;
    const int r = (SPLIT_K > 1) ? (int)(blockIdx.z / (unsigned)SPLIT_K) : (int)blockIdx.z;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int kl = lane & 3;
    const int nt_base = nb * WNT;
    const int ntiles = hidden_dim >> 4;
    const int64_t rk_idx_in = (int64_t)r * top_k + k;

    int k_start = 0;
    int k_end = inter_dim;
    if constexpr (SPLIT_K > 1) {
        if (d_down_suh == nullptr) {
            int total_kt = inter_dim >> 4;
            int kt_per_sk = (int)(((unsigned)(total_kt + SPLIT_K - 1)) / (unsigned)SPLIT_K);
            k_start = (sk * kt_per_sk) << 4;
            k_end = ((sk + 1) * kt_per_sk) << 4;
            if (k_end > inter_dim) k_end = inter_dim;
        } else {
            int total_h128 = inter_dim >> 7;
            int h128_per_sk = (int)(((unsigned)(total_h128 + SPLIT_K - 1)) / (unsigned)SPLIT_K);
            k_start = (sk * h128_per_sk) << 7;
            k_end = ((sk + 1) * h128_per_sk) << 7;
            if (k_end > inter_dim) k_end = inter_dim;
        }
    }

    __shared__ half2 sh_x[CHUNK_K / 2];
    union __align__(16) DnSplitkSmem {
        float red[WK][128];
        uint32_t b3[(bits == 3 || bits <= 0) ? WK : 1][(bits == 3 || bits <= 0) ? 192 : 1];
    };
    __shared__ DnSplitkSmem sh_u;
    auto& sh_red = sh_u.red;
    __shared__ int sh_is_last;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t pf_tag = 0u;
    {
        const uint32_t* pf_ptr = (const uint32_t*)d_down_trellis[0];
        const int pf_bpw = (bits > 0) ? bits : ((d_down_bpw != nullptr) ? (int)d_down_bpw[0] : 0);
        const int kt0 = (k_start >> 4) + warp;
        if (pf_ptr != nullptr && pf_bpw > 0 && kt0 < (k_end >> 4) && nt_base < ntiles &&
            (((uintptr_t)pf_ptr) & 15u) == 0u) {
            const uint32_t tile_u32 = (uint32_t)(8 * pf_bpw);
            if (lane < (tile_u32 >> 2)) {
                pf_tag = moe_dn_pdl_prefetch_u4(
                    pf_ptr + ((size_t)kt0 * ntiles + nt_base) * tile_u32 + lane * 4,
                    es_evict_first_policy());
            }
        }
    }
    if (__builtin_expect(hidden_dim < 0 && pf_tag != 0u, 0)) {
        det_partials[threadIdx.x] = __uint_as_float(pf_tag);
    }
#endif

    es_internal::es_pdl_wait();

    int32_t eid = d_expert_ids[rk_idx_in];
    float rw = d_weights[rk_idx_in];
    const bool active = (eid >= 0 && rw != 0.0f);
    const uint32_t* d_trellis = (active && k_start < k_end) ? (const uint32_t*)d_down_trellis[eid] : nullptr;

    if (!active && !fused_out_f16 && det_partials == nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }

    if (active && k_start < k_end) {
        const half* d_suh = d_down_suh ? (const half*)d_down_suh[eid] : nullptr;
        const half* a_row = act_buf + rk_idx_in * inter_dim;
        [[maybe_unused]] const int d_bpw = (bits > 0) ? bits : (int)__ldg(&d_down_bpw[eid]);
        float acc0[WNT] = {}, acc1[WNT] = {};

        if constexpr (bits == 3) {
            const int step_k = (d_suh == nullptr) ? (k_end - k_start) : CHUNK_K;
            if (nt_base + WNT <= ntiles && ((((uintptr_t)d_trellis) & 15u) == 0u)) {
                for (int k0 = k_start; k0 < k_end; k0 += step_k) {
                    int chunk_len = k_end - k0;
                    if (chunk_len > step_k) chunk_len = step_k;
                    const half2* x_src;
                    if (d_suh != nullptr) {
                        moe_load_had_chunk(a_row, d_suh, sh_x, k0, chunk_len, warp, WK, lane);
                        __syncthreads();
                        x_src = sh_x;
                    } else {
                        x_src = reinterpret_cast<const half2*>(a_row + k0);
                    }
                    moe_dn_b3_wnt8_pipelined<cb, EVICT_FIRST>(
                        d_trellis, x_src, sh_u.b3[warp], k0 >> 4, chunk_len >> 4, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                    if (d_suh != nullptr && k0 + step_k < k_end) __syncthreads();
                }
            } else {
                for (int k0 = k_start; k0 < k_end; k0 += step_k) {
                    int chunk_len = k_end - k0;
                    if (chunk_len > step_k) chunk_len = step_k;
                    const half2* x_src;
                    if (d_suh != nullptr) {
                        moe_load_had_chunk(a_row, d_suh, sh_x, k0, chunk_len, warp, WK, lane);
                        __syncthreads();
                        x_src = sh_x;
                    } else {
                        x_src = reinterpret_cast<const half2*>(a_row + k0);
                    }
                    moe_down_shfl_step<3, cb, WNT, WK, false, EVICT_FIRST>(
                        d_trellis, x_src, k0 >> 4, chunk_len >> 4, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                    if (d_suh != nullptr && k0 + step_k < k_end) __syncthreads();
                }
            }
        } else if constexpr (bits > 0) {
            const int step_k = (d_suh == nullptr) ? (k_end - k_start) : CHUNK_K;
            for (int k0 = k_start; k0 < k_end; k0 += step_k) {
                int chunk_len = k_end - k0;
                if (chunk_len > step_k) chunk_len = step_k;

                const half2* x_src;
                if (d_suh != nullptr) {
                    moe_load_had_chunk(a_row, d_suh, sh_x, k0, chunk_len, warp, WK, lane);
                    __syncthreads();
                    x_src = sh_x;
                } else {
                    x_src = reinterpret_cast<const half2*>(a_row + k0);
                }

                int kt_base = k0 >> 4;
                int chunk_kt = chunk_len >> 4;

                if constexpr (bits >= 1 && bits <= 5) {
                    constexpr bool H2_DN = (bits != 2 && bits != 4 && bits != 5);
                    moe_down_shfl_step<bits, cb, WNT, WK, H2_DN, EVICT_FIRST>(
                        d_trellis, x_src, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                } else {
                    const size_t k_stride_u32 = (size_t)ntiles * TILE_U32;
                    const uint32_t* tp_row = d_trellis + ((size_t)(kt_base + warp) * ntiles + nt_base) * TILE_U32;
                    const half2* sh_x_ptr = x_src + warp * 8 + kl;
                    const int valid_wnt = (nt_base + WNT <= ntiles) ? WNT : (ntiles - nt_base);
                    for (int tk = warp; tk < chunk_kt; tk += WK) {
                        float2 a0f = __half22float2(sh_x_ptr[0]);
                        float2 a1f = __half22float2(sh_x_ptr[4]);
                        sh_x_ptr += WK * 8;
                        #pragma unroll
                        for (int t = 0; t < WNT; ++t) {
                            if (t >= valid_wnt) break;
                            half2 f0[2], f1[2];
                            moe_decode_tile<bits, cb>(tp_row + (size_t)t * TILE_U32, reinterpret_cast<uint32_t*>(sh_red[warp]), lane, f0, f1);
                            float2 w00 = __half22float2(f0[0]), w01 = __half22float2(f0[1]);
                            float2 w10 = __half22float2(f1[0]), w11 = __half22float2(f1[1]);
                            acc0[t] = fmaf(a0f.x, w00.x, fmaf(a0f.y, w00.y, fmaf(a1f.x, w01.x, fmaf(a1f.y, w01.y, acc0[t]))));
                            acc1[t] = fmaf(a0f.x, w10.x, fmaf(a0f.y, w10.y, fmaf(a1f.x, w11.x, fmaf(a1f.y, w11.y, acc1[t]))));
                        }
                        tp_row += (size_t)WK * k_stride_u32;
                    }
                }
                if (d_suh != nullptr && k0 + step_k < k_end) __syncthreads();
            }
        } else {
            if (d_bpw == 3) {
                const int step_k = (d_suh == nullptr) ? (k_end - k_start) : CHUNK_K;
                if (nt_base + WNT <= ntiles && ((((uintptr_t)d_trellis) & 15u) == 0u)) {
                    for (int k0 = k_start; k0 < k_end; k0 += step_k) {
                        int chunk_len = k_end - k0;
                        if (chunk_len > step_k) chunk_len = step_k;
                        const half2* x_src;
                        if (d_suh != nullptr) {
                            moe_load_had_chunk(a_row, d_suh, sh_x, k0, chunk_len, warp, WK, lane);
                            __syncthreads();
                            x_src = sh_x;
                        } else {
                            x_src = reinterpret_cast<const half2*>(a_row + k0);
                        }
                        moe_dn_b3_wnt8_pipelined<cb, EVICT_FIRST>(
                            d_trellis, x_src, sh_u.b3[warp], k0 >> 4, chunk_len >> 4, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                        if (d_suh != nullptr && k0 + step_k < k_end) __syncthreads();
                    }
                } else {
                    for (int k0 = k_start; k0 < k_end; k0 += step_k) {
                        int chunk_len = k_end - k0;
                        if (chunk_len > step_k) chunk_len = step_k;
                        const half2* x_src;
                        if (d_suh != nullptr) {
                            moe_load_had_chunk(a_row, d_suh, sh_x, k0, chunk_len, warp, WK, lane);
                            __syncthreads();
                            x_src = sh_x;
                        } else {
                            x_src = reinterpret_cast<const half2*>(a_row + k0);
                        }
                        moe_down_shfl_step<3, cb, WNT, WK, false, EVICT_FIRST>(
                            d_trellis, x_src, k0 >> 4, chunk_len >> 4, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                        if (d_suh != nullptr && k0 + step_k < k_end) __syncthreads();
                    }
                }
            } else if (d_bpw == 4) {
                const int step_k = (d_suh == nullptr) ? (k_end - k_start) : CHUNK_K;
                for (int k0 = k_start; k0 < k_end; k0 += step_k) {
                    int chunk_len = k_end - k0;
                    if (chunk_len > step_k) chunk_len = step_k;
                    const half2* x_src;
                    if (d_suh != nullptr) {
                        moe_load_had_chunk(a_row, d_suh, sh_x, k0, chunk_len, warp, WK, lane);
                        __syncthreads();
                        x_src = sh_x;
                    } else {
                        x_src = reinterpret_cast<const half2*>(a_row + k0);
                    }
                    int kt_base = k0 >> 4;
                    int chunk_kt = chunk_len >> 4;
                    moe_down_shfl_step<4, cb, WNT, WK, false, EVICT_FIRST>(
                        d_trellis, x_src, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                    if (d_suh != nullptr && k0 + step_k < k_end) __syncthreads();
                }
            } else if (d_bpw == 2) {
                for (int k0 = k_start; k0 < k_end; k0 += CHUNK_K) {
                    int chunk_len = k_end - k0;
                    if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;
                    moe_load_had_chunk(a_row, d_suh, sh_x, k0, chunk_len, warp, WK, lane);
                    __syncthreads();
                    int kt_base = k0 >> 4;
                    int chunk_kt = chunk_len >> 4;
                    moe_down_shfl_step<2, cb, WNT, WK, false, EVICT_FIRST>(
                        d_trellis, sh_x, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                    if (k0 + CHUNK_K < k_end) __syncthreads();
                }
            } else if (d_bpw == 6) {
                for (int k0 = k_start; k0 < k_end; k0 += CHUNK_K) {
                    int chunk_len = k_end - k0;
                    if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;
                    moe_load_had_chunk(a_row, d_suh, sh_x, k0, chunk_len, warp, WK, lane);
                    __syncthreads();
                    int kt_base = k0 >> 4;
                    int chunk_kt = chunk_len >> 4;
                    moe_down_shfl_step<6, cb, WNT, WK, false, EVICT_FIRST>(
                        d_trellis, sh_x, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                    if (k0 + CHUNK_K < k_end) __syncthreads();
                }
            } else if constexpr (bits == 0) {
                if (d_bpw == 5) {
            const uint64_t l2_pol = EVICT_FIRST ? es_evict_first_policy() : 0ULL;
            const size_t k_stride_u32 = (size_t)ntiles * 40u;
            const int valid_wnt = (nt_base + WNT <= ntiles) ? WNT : (ntiles - nt_base);
            for (int k0 = k_start; k0 < k_end; k0 += CHUNK_K) {
                int chunk_len = k_end - k0;
                if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;
                moe_load_had_chunk(a_row, d_suh, sh_x, k0, chunk_len, warp, WK, lane);
                __syncthreads();
                int kt_base = k0 >> 4;
                int chunk_kt = chunk_len >> 4;
                const uint32_t* tp_row = d_trellis + ((size_t)(kt_base + warp) * ntiles + nt_base) * 40u;
                const half2* sh_x_ptr = sh_x + warp * 8 + kl;
                for (int tk = warp; tk < chunk_kt; tk += WK) {
                    const half2 a0 = sh_x_ptr[0];
                    const half2 a1 = sh_x_ptr[4];
                    sh_x_ptr += WK * 8;
                    #pragma unroll 1
                    for (int t = 0; t < WNT; ++t) {
                        if (t >= valid_wnt) break;
                        const uint32_t* tp = tp_row + (size_t)t * 40u;
                        const uint32_t wl = moe_ld_w<EVICT_FIRST>(tp + lane, l2_pol);
                        const uint32_t wh = (lane < 8) ? moe_ld_w<EVICT_FIRST>(tp + 32 + lane, l2_pol) : 0u;
                        half2 f0[2], f1[2];
                        es_dq5_shfl<cb>(wl, wh, lane, f0, f1);
                        const float2 fp0 = __half22float2(__hfma2(a0, f0[0], __hmul2(a1, f0[1])));
                        const float2 fp1 = __half22float2(__hfma2(a0, f1[0], __hmul2(a1, f1[1])));
                        const float d0 = fp0.x + fp0.y;
                        const float d1 = fp1.x + fp1.y;
                        #pragma unroll
                        for (int u = 0; u < WNT; ++u) {
                            if (u == t) { acc0[u] += d0; acc1[u] += d1; }
                        }
                    }
                    tp_row += (size_t)WK * k_stride_u32;
                }
                if (k0 + CHUNK_K < k_end) __syncthreads();
            }
        } else {
            const size_t d_tile_u32 = (size_t)(8 * d_bpw);
            const size_t k_stride_u32 = (size_t)ntiles * d_tile_u32;
            const int valid_wnt = (nt_base + WNT <= ntiles) ? WNT : (ntiles - nt_base);
            uint32_t* sh_tw = reinterpret_cast<uint32_t*>(sh_red[warp]);
            for (int k0 = k_start; k0 < k_end; k0 += CHUNK_K) {
                int chunk_len = k_end - k0;
                if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;
                moe_load_had_chunk(a_row, d_suh, sh_x, k0, chunk_len, warp, WK, lane);
                __syncthreads();
                int kt_base = k0 >> 4;
                int chunk_kt = chunk_len >> 4;
                const uint32_t* tp_row = d_trellis + ((size_t)(kt_base + warp) * ntiles + nt_base) * d_tile_u32;
                const half2* sh_x_ptr = sh_x + warp * 8 + kl;
                for (int tk = warp; tk < chunk_kt; tk += WK) {
                    float2 a0f = __half22float2(sh_x_ptr[0]);
                    float2 a1f = __half22float2(sh_x_ptr[4]);
                    sh_x_ptr += WK * 8;
                    #pragma unroll 1
                    for (int t = 0; t < WNT; ++t) {
                        if (t >= valid_wnt) break;
                        half2 f0[2], f1[2];
                        moe_decode_tile_slow<cb>(d_bpw, tp_row + (size_t)t * d_tile_u32, sh_tw, lane, f0, f1);
                        float2 w00 = __half22float2(f0[0]), w01 = __half22float2(f0[1]);
                        float2 w10 = __half22float2(f1[0]), w11 = __half22float2(f1[1]);
                        const float d0 = fmaf(a0f.x, w00.x, fmaf(a0f.y, w00.y, fmaf(a1f.x, w01.x, a1f.y * w01.y)));
                        const float d1 = fmaf(a0f.x, w10.x, fmaf(a0f.y, w10.y, fmaf(a1f.x, w11.x, a1f.y * w11.y)));
                        #pragma unroll
                        for (int u = 0; u < WNT; ++u) {
                            if (u == t) { acc0[u] += d0; acc1[u] += d1; }
                        }
                    }
                    tp_row += (size_t)WK * k_stride_u32;
                }
                if (k0 + CHUNK_K < k_end) __syncthreads();
            }
                }
            }
        }

        if constexpr (bits == 3 || bits <= 0) {
            __syncthreads();
        }
        int col_in_tile = lane >> 2;
        #pragma unroll
        for (int t = 0; t < WNT; ++t) {
            float s0 = acc0[t], s1 = acc1[t];
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
            if (kl == 0) {
                sh_red[warp][t * 16 + col_in_tile] = s0;
                sh_red[warp][t * 16 + col_in_tile + 8] = s1;
            }
        }
        __syncthreads();

        if (warp == 0) {
            const int64_t rk_idx = (int64_t)r * top_k + k;
            const int total_contributors = top_k * SPLIT_K;
            const int contrib_idx = k * SPLIT_K + sk;
            const int dn_nchunks = (hidden_dim + 127) >> 7;
            const int32_t eid_out = d_expert_ids[rk_idx];
            const half* d_svh = d_down_svh ? (const half*)d_down_svh[eid_out] : nullptr;
            const float rw_out = d_weights[rk_idx];
            const int n0 = nb * 128;
            float dv[4];
            moe_finalize_svh_warp(sh_red, d_svh, n0, lane, dv);
            const int64_t slot_off = (((int64_t)r * dn_nchunks + nb) * total_contributors + contrib_idx) * 128;
            if (n0 + 128 <= hidden_dim) {
                float* p_slot = det_partials + slot_off + lane * 4;
                *reinterpret_cast<float4*>(p_slot) = make_float4(
                    rw_out * dv[0], rw_out * dv[1], rw_out * dv[2], rw_out * dv[3]);
            } else {
                const int c0 = n0 + lane * 4;
                if (c0 + 0 < hidden_dim) det_partials[slot_off + lane * 4 + 0] = rw_out * dv[0];
                if (c0 + 1 < hidden_dim) det_partials[slot_off + lane * 4 + 1] = rw_out * dv[1];
                if (c0 + 2 < hidden_dim) det_partials[slot_off + lane * 4 + 2] = rw_out * dv[2];
                if (c0 + 3 < hidden_dim) det_partials[slot_off + lane * 4 + 3] = rw_out * dv[3];
            }
        }
    } else if (warp == 0) {
        const int total_contributors = top_k * SPLIT_K;
        const int contrib_idx = k * SPLIT_K + sk;
        const int dn_nchunks = (hidden_dim + 127) >> 7;
        const int n0 = nb * 128;
        const int64_t slot_off = (((int64_t)r * dn_nchunks + nb) * total_contributors + contrib_idx) * 128;
        if (n0 + 128 <= hidden_dim) {
            float* p_slot = det_partials + slot_off + lane * 4;
            *reinterpret_cast<float4*>(p_slot) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            const int c0 = n0 + lane * 4;
            if (c0 + 0 < hidden_dim) det_partials[slot_off + lane * 4 + 0] = 0.0f;
            if (c0 + 1 < hidden_dim) det_partials[slot_off + lane * 4 + 1] = 0.0f;
            if (c0 + 2 < hidden_dim) det_partials[slot_off + lane * 4 + 2] = 0.0f;
            if (c0 + 3 < hidden_dim) det_partials[slot_off + lane * 4 + 3] = 0.0f;
        }
    }

    if (fused_out_f16 != nullptr && done_counters != nullptr) {
        const int total_contributors = top_k * SPLIT_K;
        const int dn_nchunks = (hidden_dim + 127) >> 7;
        __syncthreads();
        if (threadIdx.x == 0) {
            const int counter_idx = r * dn_nchunks + nb;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            int prev;
            asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], %2;\n"
                         : "=r"(prev)
                         : "l"(&done_counters[counter_idx]), "r"(1)
                         : "memory");
            const int done = prev + 1;
#else
            __threadfence();
            const int done = atomicAdd(&done_counters[counter_idx], 1) + 1;
#endif
            if (done == total_contributors) {
                done_counters[counter_idx] = 0;
                sh_is_last = 1;
            } else {
                sh_is_last = 0;
            }
        }
        __syncthreads();
        if (sh_is_last) {
            const int col = nb * 128 + (int)threadIdx.x;
            if (threadIdx.x < 128 && col < hidden_dim) {
                const int64_t chunk_base =
                    ((int64_t)r * dn_nchunks + nb) * total_contributors * 128 + (int)threadIdx.x;
                float sum = 0.0f;
                for (int c = 0; c < total_contributors; ++c) {
                    sum += __ldcg(det_partials + chunk_base + (int64_t)c * 128);
                }
                fused_out_f16[(int64_t)r * hidden_dim + col] = __float2half_rn(sum);
            }
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger_block();
}

template <int bits, int cb, int SPLIT_K, bool EVICT_FIRST>
static cudaError_t launch_moe_dn_decode_evict(
    cudaStream_t stream,
    dim3 dn_grid,
    const half* act_buf, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    float* d_out_f32,
    int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_down_bpw,
    half* fused_out_f16,
    int* done_counters,
    float* det_partials)
{
    return es_internal::launch_kernel_pdl(
        moe_exl3_down_accum_kernel<bits, cb, SPLIT_K, EVICT_FIRST>,
        dn_grid, dim3(256, 1, 1), 0, stream,
        act_buf, d_expert_ids, d_weights,
        d_down_trellis, d_down_suh, d_down_svh,
        d_out_f32, hidden_dim, inter_dim, top_k, d_down_bpw,
        fused_out_f16, done_counters, det_partials);
}

template <int bits, int cb, int SPLIT_K = 1>
static cudaError_t launch_moe_dn_decode_bits(
    cudaStream_t stream,
    dim3 dn_grid,
    const half* act_buf, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    float* d_out_f32,
    int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_down_bpw,
    half* fused_out_f16 = nullptr,
    int* done_counters = nullptr,
    float* det_partials = nullptr)
{
    if (dn_grid.z <= (unsigned)(4 * SPLIT_K)) {
        return launch_moe_dn_decode_evict<bits, cb, SPLIT_K, true>(
            stream, dn_grid, act_buf, d_expert_ids, d_weights,
            d_down_trellis, d_down_suh, d_down_svh,
            d_out_f32, hidden_dim, inter_dim, top_k, d_down_bpw,
            fused_out_f16, done_counters, det_partials);
    }
    return launch_moe_dn_decode_evict<bits, cb, SPLIT_K, false>(
        stream, dn_grid, act_buf, d_expert_ids, d_weights,
        d_down_trellis, d_down_suh, d_down_svh,
        d_out_f32, hidden_dim, inter_dim, top_k, d_down_bpw,
        fused_out_f16, done_counters, det_partials);
}

template <int cb, int SPLIT_K>
static cudaError_t launch_moe_dn_decode_cb(
    int32_t bits, cudaStream_t stream, dim3 dn_grid,
    const half* act_buf, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    float* d_out_f32, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_down_bpw, half* fused_out_f16, int* done_counters, float* det_partials)
{
    switch (bits) {
        case -1: return launch_moe_dn_decode_bits<-1, cb, SPLIT_K>(stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, fused_out_f16, done_counters, det_partials);
        case 0: return launch_moe_dn_decode_bits<0, cb, SPLIT_K>(stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, fused_out_f16, done_counters, det_partials);
        case 1: return launch_moe_dn_decode_bits<1, cb, SPLIT_K>(stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, nullptr, fused_out_f16, done_counters, det_partials);
        case 2: return launch_moe_dn_decode_bits<2, cb, SPLIT_K>(stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, nullptr, fused_out_f16, done_counters, det_partials);
        case 3: return launch_moe_dn_decode_bits<3, cb, SPLIT_K>(stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, nullptr, fused_out_f16, done_counters, det_partials);
        case 4: return launch_moe_dn_decode_bits<4, cb, SPLIT_K>(stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, nullptr, fused_out_f16, done_counters, det_partials);
        case 5: return launch_moe_dn_decode_bits<5, cb, SPLIT_K>(stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, nullptr, fused_out_f16, done_counters, det_partials);
        case 6: return launch_moe_dn_decode_bits<6, cb, SPLIT_K>(stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, nullptr, fused_out_f16, done_counters, det_partials);
        case 7: return launch_moe_dn_decode_bits<7, cb, SPLIT_K>(stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, nullptr, fused_out_f16, done_counters, det_partials);
        case 8: return launch_moe_dn_decode_bits<8, cb, SPLIT_K>(stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, nullptr, fused_out_f16, done_counters, det_partials);
        default: return cudaErrorInvalidValue;
    }
}

}  // namespace

namespace es_internal {

cudaError_t launch_moe_dn_decode(
    int32_t bits, int32_t cb, int32_t split_k,
    cudaStream_t stream, dim3 dn_grid,
    const half* act_buf, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    float* d_out_f32, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_down_bpw, half* fused_out_f16, int* done_counters, float* det_partials)
{
    const int32_t dn_nchunks = (hidden_dim + 127) >> 7;
    const int32_t rows = (split_k > 1) ? (int32_t)(dn_grid.z / (unsigned)split_k) : (int32_t)dn_grid.z;
    const int32_t total_contributors = top_k * split_k;
    const size_t need_det = (size_t)rows * (size_t)dn_nchunks * (size_t)total_contributors * 128u;
    if (det_partials == nullptr) {
        det_partials = get_dn_det_scratch(need_det, stream);
        if (det_partials == nullptr) {
            return cudaErrorMemoryAllocation;
        }
    }
    if (fused_out_f16 != nullptr && done_counters == nullptr) {
        es_internal::MoeStaticBufs sbufs{};
        if (!es_internal::get_moe_static_bufs_stream(&sbufs, stream)) {
            return cudaErrorInvalidSymbol;
        }
        done_counters = sbufs.down_done;
    }

    cudaError_t err = cudaErrorInvalidValue;
    if (split_k == 1) {
        switch (cb) {
            case 0: err = launch_moe_dn_decode_cb<0, 1>(bits, stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, fused_out_f16, done_counters, det_partials); break;
            case 1: err = launch_moe_dn_decode_cb<1, 1>(bits, stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, fused_out_f16, done_counters, det_partials); break;
            case 2: err = launch_moe_dn_decode_cb<2, 1>(bits, stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, fused_out_f16, done_counters, det_partials); break;
            default: return cudaErrorInvalidValue;
        }
    } else if (split_k == 2) {
        switch (cb) {
            case 0: err = launch_moe_dn_decode_cb<0, 2>(bits, stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, fused_out_f16, done_counters, det_partials); break;
            case 1: err = launch_moe_dn_decode_cb<1, 2>(bits, stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, fused_out_f16, done_counters, det_partials); break;
            case 2: err = launch_moe_dn_decode_cb<2, 2>(bits, stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, fused_out_f16, done_counters, det_partials); break;
            default: return cudaErrorInvalidValue;
        }
    }
    if (err != cudaSuccess) return err;

    if (fused_out_f16 != nullptr) {
        return cudaSuccess;
    }
    if (rows <= 0 || rows > 65535) {
        return cudaErrorInvalidValue;
    }
    dim3 red_grid((unsigned)dn_nchunks, (unsigned)rows, 1u);
    moe_dn_det_reduce_to_f32_kernel<<<red_grid, 128, 0, stream>>>(
        det_partials, d_out_f32, hidden_dim, dn_nchunks, total_contributors);
    return cudaGetLastError();
}

}  // namespace es_internal
