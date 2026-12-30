#include "es_kernels/nemochonk.h"
#include "common/es_l2_hint.cuh"
#include "common/es_pdl.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mutex>
#include <stdint.h>

namespace {

constexpr int NC_SPLITK_MAX = 16;
constexpr size_t NC_SPLITK_BUF_CAP = (size_t)NC_SPLITK_MAX * 32768u;
constexpr int32_t NC_SPLITK_DONE_CAP = 1024;

__device__ float g_nc_splitk_buf[NC_SPLITK_BUF_CAP];
__device__ int32_t g_nc_splitk_done[NC_SPLITK_DONE_CAP];

__device__ __forceinline__ int32_t nc_atom_add_acq_rel_gpu(int32_t* addr, int32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    int32_t old;
    asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], %2;\n"
                 : "=r"(old)
                 : "l"(addr), "r"(val)
                 : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ void nc_st_release_gpu(int32_t* addr, int32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.release.gpu.s32 [%0], %1;\n"
                 :: "l"(addr), "r"(val)
                 : "memory");
#else
    *addr = val;
    __threadfence();
#endif
}

__device__ __forceinline__ float2 nc_decode_mul24_f32x2(uint32_t x0, uint32_t x1) {
    uint32_t p0 = (x0 & 0xffffu) * 0x00DCD12Du;
    uint32_t p1 = (x1 & 0xffffu) * 0x00DCD12Du;
    int32_t q0 = ((int32_t)__dp4a(p0, 0x01010101u, 0u) - 509) >> 2;
    int32_t q1 = ((int32_t)__dp4a(p1, 0x01010101u, 0u) - 509) >> 2;
    constexpr float S_FIX = 4.0f * 887.0f / 131072.0f;
    return make_float2((float)q0 * S_FIX, (float)q1 * S_FIX);
}

__device__ __forceinline__ void nc_warp_fwht128(
    const half* __restrict__ x_f16,
    const half* __restrict__ suh_f16,
    bool x_aligned8,
    bool suh_aligned8,
    int kb,
    int lane,
    float* __restrict__ sh_out)
{
    const int k_off = kb * 128 + lane * 4;
    float v0, v1, v2, v3;
    if (x_aligned8) {
        const uint2 xq = *reinterpret_cast<const uint2*>(x_f16 + k_off);
        const float2 xf0 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
        const float2 xf1 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
        v0 = xf0.x;
        v1 = xf0.y;
        v2 = xf1.x;
        v3 = xf1.y;
    } else {
        v0 = __half2float(x_f16[k_off + 0]);
        v1 = __half2float(x_f16[k_off + 1]);
        v2 = __half2float(x_f16[k_off + 2]);
        v3 = __half2float(x_f16[k_off + 3]);
    }
    if (suh_f16) {
        if (suh_aligned8) {
            const uint2 sq = *reinterpret_cast<const uint2*>(suh_f16 + k_off);
            const float2 sf0 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
            const float2 sf1 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
            v0 *= sf0.x;
            v1 *= sf0.y;
            v2 *= sf1.x;
            v3 *= sf1.y;
        } else {
            v0 *= __half2float(suh_f16[k_off + 0]);
            v1 *= __half2float(suh_f16[k_off + 1]);
            v2 *= __half2float(suh_f16[k_off + 2]);
            v3 *= __half2float(suh_f16[k_off + 3]);
        }
    }

    // In-register butterfly stages: stride 1 and stride 2
    const float a0 = v0 + v1;
    const float a1 = v0 - v1;
    const float a2 = v2 + v3;
    const float a3 = v2 - v3;
    v0 = a0 + a2;
    v2 = a0 - a2;
    v1 = a1 + a3;
    v3 = a1 - a3;

    // Warp-shuffle butterfly stages: strides 4, 8, 16, 32, 64 (lane bits 0..4)
    #pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        const bool hi = (lane & s) != 0;
        const float o0 = __shfl_xor_sync(0xffffffffu, v0, s);
        const float o1 = __shfl_xor_sync(0xffffffffu, v1, s);
        const float o2 = __shfl_xor_sync(0xffffffffu, v2, s);
        const float o3 = __shfl_xor_sync(0xffffffffu, v3, s);
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }

    constexpr float INV_SQRT_128 = 0.08838834764831843f;
    reinterpret_cast<float4*>(sh_out)[lane] = make_float4(
        v0 * INV_SQRT_128, v1 * INV_SQRT_128, v2 * INV_SQRT_128, v3 * INV_SQRT_128);
    __syncwarp();
}

__device__ __forceinline__ void nc_had128_smem(float* sh, int tid) {
    float v = sh[tid];
    #pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        float other = __shfl_xor_sync(0xffffffffu, v, s);
        v = ((tid & s) == 0) ? (v + other) : (other - v);
    }
    sh[tid] = v;
    __syncthreads();
    {
        float other = sh[tid ^ 32];
        __syncthreads();
        v = ((tid & 32) == 0) ? (v + other) : (other - v);
        sh[tid] = v;
        __syncthreads();
    }
    {
        float other = sh[tid ^ 64];
        __syncthreads();
        v = ((tid & 64) == 0) ? (v + other) : (other - v);
        sh[tid] = v * 0.08838834764831843f;
        __syncthreads();
    }
}

template <int bits>
__global__ __launch_bounds__(128, 8)
void nc_gemv_exl3_mul24_decode_f16_kernel(
    const half* __restrict__ x_f16,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ suh_f16,
    const half* __restrict__ svh_f16,
    half* __restrict__ y_f16,
    int32_t k_dim,
    int32_t n_dim,
    float* __restrict__ splitk_partials,
    int32_t* __restrict__ splitk_done)
{
    constexpr int TILE_U32 = 8 * bits;
    constexpr int TILE_U4 = 2 * bits;

    const int n_block = (int)blockIdx.x;
    const int sk = (int)blockIdx.y;
    const int num_sk = (int)gridDim.y;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int n_base = n_block * 128;
    const int ntiles = n_dim >> 4;
    const int nt_base = n_block * 8 + warp_id * 2;
    const int r_base = 8 * (lane >> 4);

    const int total_kb = k_dim >> 7;
    const int kb_per_sk = (total_kb + num_sk - 1) / num_sk;
    const int kb_start = sk * kb_per_sk;
    int kb_end = (sk + 1) * kb_per_sk;
    if (kb_end > total_kb) kb_end = total_kb;

    alignas(16) __shared__ float sh_x[4][132]; // +4 pad (16B aligned) avoids bank conflicts
    alignas(16) __shared__ uint32_t sh_tile[4][TILE_U32];
    __shared__ int sh_is_last;

    const uint64_t l2_pol = es_evict_first_policy();
    const bool aligned16 = ((((uintptr_t)trellis) & 15u) == 0u);
    const bool x_aligned8 = ((((uintptr_t)x_f16) & 7u) == 0u);
    const bool suh_aligned8 = (suh_f16 != nullptr) && ((((uintptr_t)suh_f16) & 7u) == 0u);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    es_internal::es_pdl_wait();

    for (int kb = kb_start; kb < kb_end; ++kb) {
        nc_warp_fwht128(x_f16, suh_f16, x_aligned8, suh_aligned8, kb, lane, sh_x[warp_id]);

        #pragma unroll
        for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
            const int kt = kb * 8 + kt_loc;
            const int x_base = kt_loc * 16 + r_base;
            const float x0 = sh_x[warp_id][x_base + 0];
            const float x1 = sh_x[warp_id][x_base + 1];
            const float x2 = sh_x[warp_id][x_base + 2];
            const float x3 = sh_x[warp_id][x_base + 3];
            const float x4 = sh_x[warp_id][x_base + 4];
            const float x5 = sh_x[warp_id][x_base + 5];
            const float x6 = sh_x[warp_id][x_base + 6];
            const float x7 = sh_x[warp_id][x_base + 7];

            const uint32_t* tp0 = trellis + ((size_t)kt * ntiles + nt_base) * (size_t)TILE_U32;
            const uint32_t* tp1 = tp0 + TILE_U32;

            uint4 v_next;
            if (aligned16) {
                if (lane < TILE_U4) {
                    uint4 v0 = es_ld_evict_first_u32x4(tp0 + lane * 4, l2_pol);
                    v_next = es_ld_evict_first_u32x4(tp1 + lane * 4, l2_pol);
                    reinterpret_cast<uint4*>(sh_tile[warp_id])[lane] = v0;
                }
            } else {
                for (int i = lane; i < TILE_U32; i += 32) {
                    sh_tile[warp_id][i] = __ldcs(tp0 + i);
                }
            }
            __syncwarp();

            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                if (t == 1) {
                    if (aligned16) {
                        if (lane < TILE_U4) {
                            reinterpret_cast<uint4*>(sh_tile[warp_id])[lane] = v_next;
                        }
                    } else {
                        for (int i = lane; i < TILE_U32; i += 32) {
                            sh_tile[warp_id][i] = __ldcs(tp1 + i);
                        }
                    }
                    __syncwarp();
                }

                uint32_t w[8];
                if constexpr (bits == 6) {
                    const int k = lane >> 1;
                    if ((lane & 1) == 0) {
                        const int idx0 = (k == 0) ? 47 : (3 * k - 1);
                        const int idx1 = 3 * k;
                        const int idx2 = 3 * k + 1;
                        const uint32_t u0 = sh_tile[warp_id][idx0];
                        const uint32_t u1 = sh_tile[warp_id][idx1];
                        const uint32_t u2 = sh_tile[warp_id][idx2];
                        w[0] = __funnelshift_r(u1, u0, 26);
                        w[1] = __funnelshift_r(u1, u0, 20);
                        w[2] = u1 >> 14;
                        w[3] = u1 >> 8;
                        w[4] = u1 >> 2;
                        w[5] = __funnelshift_r(u2, u1, 28);
                        w[6] = __funnelshift_r(u2, u1, 22);
                        w[7] = u2 >> 16;
                    } else {
                        const int idx0 = 3 * k + 1;
                        const int idx1 = 3 * k + 2;
                        const uint32_t u0 = sh_tile[warp_id][idx0];
                        const uint32_t u1 = sh_tile[warp_id][idx1];
                        w[0] = u0 >> 10;
                        w[1] = u0 >> 4;
                        w[2] = __funnelshift_r(u1, u0, 30);
                        w[3] = __funnelshift_r(u1, u0, 24);
                        w[4] = __funnelshift_r(u1, u0, 18);
                        w[5] = u1 >> 12;
                        w[6] = u1 >> 6;
                        w[7] = u1;
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int t_idx = (lane << 3) + j;
                        const int b1 = (t_idx + 257) * bits;
                        const int b0 = b1 - 16;
                        const int i0 = b0 >> 5;
                        const int i1 = (b1 - 1) >> 5;
                        const int s0 = ((i1 + 1) << 5) - b1;
                        const int idx0 = (i0 >= TILE_U32) ? (i0 - TILE_U32) : i0;
                        const int idx1 = i1 - TILE_U32;
                        const uint32_t a = sh_tile[warp_id][idx0];
                        const uint32_t b = sh_tile[warp_id][idx1];
                        w[j] = __funnelshift_r(b, a, s0) & 0xffffu;
                    }
                }
                const float2 f00 = nc_decode_mul24_f32x2(w[0], w[1]);
                const float2 f01 = nc_decode_mul24_f32x2(w[2], w[3]);
                const float2 f10 = nc_decode_mul24_f32x2(w[4], w[5]);
                const float2 f11 = nc_decode_mul24_f32x2(w[6], w[7]);

                const float dot =
                    x0 * f00.x + x1 * f00.y +
                    x2 * f01.x + x3 * f01.y +
                    x4 * f10.x + x5 * f10.y +
                    x6 * f11.x + x7 * f11.y;
                if (t == 0) acc0 += dot;
                else acc1 += dot;
                __syncwarp();
            }
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 16);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 16);
    __syncthreads();
    if (lane < 16) {
        sh_x[0][warp_id * 32 + lane] = acc0;
        sh_x[0][warp_id * 32 + 16 + lane] = acc1;
    }
    __syncthreads();

    if (splitk_partials != nullptr) {
        const float my_v = sh_x[0][tid];
        splitk_partials[(size_t)sk * (size_t)n_dim + n_base + tid] = my_v;
        __syncthreads();
        if (tid == 0) {
            const int arrived = nc_atom_add_acq_rel_gpu(&splitk_done[n_block], 1);
            sh_is_last = (arrived == num_sk - 1) ? 1 : 0;
        }
        __syncthreads();
        if (sh_is_last) {
            float sum = 0.0f;
            for (int s = 0; s < num_sk; ++s) {
                sum += (s == sk) ? my_v : __ldcg(&splitk_partials[(size_t)s * (size_t)n_dim + n_base + tid]);
            }
            sh_x[0][tid] = sum;
            __syncthreads();
            nc_had128_smem(sh_x[0], tid);
            float y = sh_x[0][tid];
            if (svh_f16) {
                y *= __half2float(svh_f16[n_base + tid]);
            }
            y_f16[n_base + tid] = __float2half_rn(y);
            __syncthreads();
            if (tid == 0) {
                nc_st_release_gpu(&splitk_done[n_block], 0);
            }
        }
    } else {
        nc_had128_smem(sh_x[0], tid);
        float y = sh_x[0][tid];
        if (svh_f16) {
            y *= __half2float(svh_f16[n_base + tid]);
        }
        y_f16[n_base + tid] = __float2half_rn(y);
    }

    es_internal::es_pdl_trigger();
}

static bool get_nc_splitk_ptrs(cudaStream_t stream, float** partials_out, int32_t** done_out) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    constexpr int NC_SPLITK_MAX_STREAMS = 16;
    struct NcSplitkSlot {
        cudaStream_t stream = nullptr;
        float* partials = nullptr;
        int32_t* done = nullptr;
        bool valid = false;
    };
    static std::mutex s_mu;
    static NcSplitkSlot s_slots[16][NC_SPLITK_MAX_STREAMS];
    std::unique_lock<std::mutex> lock(s_mu);

    for (int i = 0; i < NC_SPLITK_MAX_STREAMS; ++i) {
        NcSplitkSlot& slot = s_slots[dev][i];
        if (slot.valid && slot.stream == stream) {
            *partials_out = slot.partials;
            *done_out = slot.done;
            return true;
        }
    }

    int free_idx = -1;
    for (int i = 0; i < NC_SPLITK_MAX_STREAMS; ++i) {
        if (!s_slots[dev][i].valid) {
            free_idx = i;
            break;
        }
    }
    if (free_idx < 0) {
        return false;
    }

    float* p = nullptr;
    int32_t* d = nullptr;
    if (free_idx == 0) {
        if (cudaGetSymbolAddress((void**)&p, g_nc_splitk_buf) != cudaSuccess ||
            cudaGetSymbolAddress((void**)&d, g_nc_splitk_done) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    } else {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess ||
            cap_status != cudaStreamCaptureStatusNone) {
            (void)cudaGetLastError();
            return false;
        }
        if (cudaMalloc(&p, NC_SPLITK_BUF_CAP * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (cudaMalloc(&d, (size_t)NC_SPLITK_DONE_CAP * sizeof(int32_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            cudaFree(p);
            return false;
        }
        if (cudaMemsetAsync(d, 0, (size_t)NC_SPLITK_DONE_CAP * sizeof(int32_t), stream) != cudaSuccess) {
            lock.unlock();
            (void)cudaGetLastError();
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                cap_st == cudaStreamCaptureStatusNone &&
                cudaStreamSynchronize(stream) == cudaSuccess) {
                (void)cudaFree(d);
                (void)cudaFree(p);
            }
            (void)cudaGetLastError();
            return false;
        }
    }

    s_slots[dev][free_idx].stream = stream;
    s_slots[dev][free_idx].partials = p;
    s_slots[dev][free_idx].done = d;
    s_slots[dev][free_idx].valid = true;
    *partials_out = p;
    *done_out = d;
    return true;
}

template <int bits>
static es_status_t launch_nc_gemv_exl3_mul24_decode_f16(
    const half* x_f16,
    const uint32_t* trellis,
    const half* suh_f16,
    const half* svh_f16,
    half* y_f16,
    int32_t k_dim,
    int32_t n_dim,
    cudaStream_t stream)
{
    const int n_blocks = n_dim >> 7;
    const int k_blocks = k_dim >> 7;
    constexpr int TARGET_CTAS = 376;
    int split_k = (TARGET_CTAS + n_blocks - 1) / n_blocks;
    if (split_k > NC_SPLITK_MAX) split_k = NC_SPLITK_MAX;
    const int max_sk_by_k = (k_blocks >= 2) ? (k_blocks >> 1) : 1;
    if (split_k > max_sk_by_k) split_k = max_sk_by_k;
    if (split_k < 1) split_k = 1;

    float* partials = nullptr;
    int32_t* done_ctr = nullptr;
    if (split_k > 1) {
        if (n_blocks <= NC_SPLITK_DONE_CAP &&
            (size_t)split_k * (size_t)n_dim <= NC_SPLITK_BUF_CAP &&
            get_nc_splitk_ptrs(stream, &partials, &done_ctr)) {
        } else {
            split_k = 1;
        }
    }

    dim3 grid(n_blocks, split_k, 1);
    dim3 block(128, 1, 1);
    cudaError_t err = es_internal::launch_kernel_pdl(
        nc_gemv_exl3_mul24_decode_f16_kernel<bits>,
        grid, block, 0, stream,
        x_f16, trellis, suh_f16, svh_f16, y_f16, k_dim, n_dim, partials, done_ctr);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

} // namespace

extern "C" {

es_status_t es_nc_gemv_exl3_mul24_decode_f16(
    const void* x_f16,
    const void* trellis,
    const void* suh_f16,
    const void* svh_f16,
    void* y_f16,
    int32_t k_dim,
    int32_t n_dim,
    int32_t bpw,
    es_stream_t stream)
{
    if (!x_f16 || !trellis || !y_f16 ||
        k_dim <= 0 || n_dim <= 0 ||
        (k_dim & 127) != 0 || (n_dim & 127) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const half* x = reinterpret_cast<const half*>(x_f16);
    const uint32_t* t = reinterpret_cast<const uint32_t*>(trellis);
    const half* suh = reinterpret_cast<const half*>(suh_f16);
    const half* svh = reinterpret_cast<const half*>(svh_f16);
    half* y = reinterpret_cast<half*>(y_f16);

    switch (bpw) {
        case 3: return launch_nc_gemv_exl3_mul24_decode_f16<3>(x, t, suh, svh, y, k_dim, n_dim, cu_stream);
        case 4: return launch_nc_gemv_exl3_mul24_decode_f16<4>(x, t, suh, svh, y, k_dim, n_dim, cu_stream);
        case 5: return launch_nc_gemv_exl3_mul24_decode_f16<5>(x, t, suh, svh, y, k_dim, n_dim, cu_stream);
        case 6: return launch_nc_gemv_exl3_mul24_decode_f16<6>(x, t, suh, svh, y, k_dim, n_dim, cu_stream);
        case 8: return launch_nc_gemv_exl3_mul24_decode_f16<8>(x, t, suh, svh, y, k_dim, n_dim, cu_stream);
        default: return ES_ERR_INVALID_ARG;
    }
}

} // extern "C"
