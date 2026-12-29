#pragma once
#include <atomic>
#include "gemv/dense_nvfp4/gemv_common.cuh"
#include "common/es_l2_hint.cuh"
#include "gemv_wide_decode.cuh"

namespace es_internal {

inline constexpr int MMA_SPLITK_MAX = 32;
inline constexpr int32_t MMA_SPLITK_DONE_CAP = 1024;
inline constexpr size_t MMA_SPLITK_BUF_CAP = 2097152ULL;
inline constexpr size_t HAD_X_GROUP_SCRATCH_CAP = 3ULL * 16ULL * 8192ULL;  // 768 KiB static scratch (CUDA-graph safe)

float* get_mma_splitk_buf(cudaStream_t s);
int32_t* get_mma_splitk_done(cudaStream_t s);

cudaError_t launch_exl3_mma_had_cb(
    int32_t bits,
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb);

template <int N_MATS>
__global__ __launch_bounds__(128)
void exl3_had_128_group_kernel(
    const half* __restrict__ input_ptr,
    half* __restrict__ output_base,
    const half* __restrict__ suh0,
    const half* __restrict__ suh1,
    const half* __restrict__ suh2,
    float r_scale,
    int32_t rows,
    int32_t k_dim)
{
    const int warp = threadIdx.x >> 5;
    const int t = threadIdx.x & 31;
    const int row = (int)blockIdx.x * 4 + warp;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

    if (row < rows) {
        const size_t k_off = (size_t)blockIdx.y * 128;
        const size_t block_off = (size_t)row * (size_t)k_dim + k_off;
        const size_t mat_stride = (size_t)rows * (size_t)k_dim;
        const es_half4 x_raw = es_load_128_half_warp(input_ptr + block_off, t);

        const half* suhs[3] = {suh0, suh1, suh2};
        #pragma unroll
        for (int m = 0; m < N_MATS; ++m) {
            const half* s_ptr = suhs[m];
            if (s_ptr != nullptr) {
                es_half4 scales = es_load_128_half_warp(s_ptr + k_off, t);
                es_half4 v;
                v.x = __hmul2(x_raw.x, scales.x);
                v.y = __hmul2(x_raw.y, scales.y);
                float v0 = __half2float(__low2half(v.x));
                float v1 = __half2float(__high2half(v.x));
                float v2 = __half2float(__low2half(v.y));
                float v3 = __half2float(__high2half(v.y));
                float s0 = v0 + v1;
                float d0 = v0 - v1;
                float s1 = v2 + v3;
                float d1 = v2 - v3;
                float h0 = s0 + s1;
                float h1 = d0 + d1;
                float h2 = s0 - s1;
                float h3 = d0 - d1;
                es_shuffle_had_f4x32(h0, h1, h2, h3, t);
                v.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
                v.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
                es_store_128_half_warp(output_base + (size_t)m * mat_stride + block_off, v, t);
            }
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <int N_MATS>
inline cudaError_t es_exl3_launch_had128_group(
    const half* input_ptr,
    half* output_base,
    const half* suh0,
    const half* suh1,
    const half* suh2,
    float r_scale,
    int32_t rows,
    int32_t k_dim,
    cudaStream_t stream)
{
    dim3 grid((unsigned)((rows + 3) / 4), (unsigned)(k_dim >> 7), 1);
    return launch_kernel_pdl(
        exl3_had_128_group_kernel<N_MATS>, grid, dim3(128, 1, 1), 0, stream,
        input_ptr, output_base, suh0, suh1, suh2, r_scale, rows, k_dim);
}

}  // namespace es_internal

inline int es_choose_mma_splitk(
    int blocks_x, int k_dim, int rows, size_t total_n, int sm, bool has_suh,
    int max_occ = 4)
{
    if (blocks_x <= 0 || rows <= 0 || total_n == 0) return 1;
    const int num_passes = (rows + 15) / 16;
    if ((size_t)num_passes * (size_t)blocks_x > (size_t)es_internal::MMA_SPLITK_DONE_CAP) {
        return 1;
    }
    const int k_unit = has_suh ? 128 : 64;
    if ((k_dim % k_unit) != 0) return 1;
    const int num_units = k_dim / k_unit;
    if (num_units < 4) return 1;
    static std::atomic<int> s_cc_major[16] = {};
    int cc_major = 8;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16) {
        int cached_cc = s_cc_major[dev].load(std::memory_order_relaxed);
        if (cached_cc == 0) {
            int maj = 0;
            cached_cc = (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && maj > 0)
                ? maj
                : 8;
            s_cc_major[dev].store(cached_cc, std::memory_order_relaxed);
        }
        cc_major = cached_cc;
    }
    int wave_ctas = sm * ((!has_suh && cc_major >= 9) ? max_occ : 3);
    if (cc_major >= 9 && !has_suh && rows >= 1 && rows <= 8 && blocks_x >= 64) {
        wave_ctas = sm * 5;
    } else if (cc_major >= 9 && rows >= 4 && blocks_x >= 64) {
        wave_ctas = sm * 2;
    }
    if (blocks_x >= wave_ctas) return 1;
    int max_sk = wave_ctas / blocks_x;
    const int min_u = 4;
    const int u_cap = num_units / min_u;
    if (max_sk > u_cap) max_sk = u_cap;
    const int sk_cap = (cc_major >= 9)
        ? ((blocks_x <= 32 && rows <= 8) ? 24
           : ((rows >= 6 && blocks_x >= 64) ? 2
              : ((rows >= 4) ? ((blocks_x <= 32) ? 8 : 4) : 8)))
        : 16;
    if (max_sk > sk_cap) max_sk = sk_cap;
    const size_t row_n = (size_t)rows * total_n;
    const int buf_sk = (int)(es_internal::MMA_SPLITK_BUF_CAP / row_n);
    if (max_sk > buf_sk) max_sk = buf_sk;
    if (max_sk <= 1) return 1;
    const int u_per_sk = (num_units + max_sk - 1) / max_sk;
    const int best_sk = (num_units + u_per_sk - 1) / u_per_sk;
    return (best_sk > 1) ? best_sk : 1;
}

struct __align__(16) Exl3MmaKStage {
    half2 x[16][64];
    uint32_t tile[4][64];
    float cs[16];
};

union __align__(16) Exl3MmaSmem {
    float red[4][8][132];
    Exl3MmaKStage k;
};

inline size_t es_exl3_mma_dyn_smem_bytes(int32_t rows, bool needs_k_stage = false) {
    const int32_t r_red = (rows < 8) ? ((rows > 0) ? rows : 1) : 8;
    const size_t red_bytes = (size_t)4 * (size_t)r_red * 132 * sizeof(float);
    const size_t k_bytes = needs_k_stage ? sizeof(Exl3MmaKStage) : (size_t)4 * 192 * sizeof(uint32_t);
    return (red_bytes > k_bytes) ? red_bytes : k_bytes;
}

__device__ __forceinline__ int32_t es_mma_atom_add_acq_rel_gpu(int32_t* addr, int32_t val) {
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

__device__ __forceinline__ void es_mma_st_release_gpu(int32_t* addr, int32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.release.gpu.s32 [%0], %1;\n"
                 :: "l"(addr), "r"(val)
                 : "memory");
#else
    *addr = val;
    __threadfence();
#endif
}

__device__ __forceinline__ void es_mma_m16n8k16_f32_f16(
    float d[4], const uint32_t a[4], const uint32_t b[2])
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
#else
    (void)d;
    (void)a;
    (void)b;
#endif
}

__device__ __forceinline__ void es_mma_m16n8k16_f32_f16_r8(
    float d01[2], const uint32_t a[4], const uint32_t b[2])
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float s2 = 0.0f, s3 = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d01[0]), "+f"(d01[1]), "+f"(s2), "+f"(s3)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
#else
    (void)d01;
    (void)a;
    (void)b;
#endif
}

// On-the-fly EXL3 trellis decode + mma.sync.aligned.m16n8k16 compute core for 1..8 rows (suh == nullptr).
// Uses 32 FP32 accumulator regs/thread (half of 1..16 core) and 2 X loads/step (half of 1..16 core).
template <int bits, int cb>
__device__ __forceinline__ void exl3_mma_nt8_compute_r8(
    const half* __restrict__ X,
    const uint32_t* __restrict__ B32,
    int32_t cur_rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t nt_base,
    Exl3MmaSmem& sh,
    float acc[8][2][2],
    int32_t k_start,
    int32_t k_end)
{
    constexpr int WK = 4;
    constexpr int NT = 8;
    constexpr int TILE_U32 = 8 * bits;

    #pragma unroll
    for (int i = 0; i < NT; ++i) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            acc[i][h][0] = 0.0f;
            acc[i][h][1] = 0.0f;
        }
    }
    if (k_start >= k_end) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int ntiles = n_dim >> 4;
    const size_t slice_stride = (size_t)ntiles * TILE_U32;
    const uint64_t l2_pol = es_evict_first_policy();

    const int r0 = (g < cur_rows) ? g : (cur_rows - 1);
    const half* x0 = X + (size_t)r0 * k_dim;
    const int kt_start = k_start >> 4;
    const int num_kt = (k_end - k_start) >> 4;
    const int my_kt = (num_kt > warp) ? ((num_kt - warp + WK - 1) / WK) : 0;
    if (my_kt <= 0) return;

    const size_t step_u32 = (size_t)WK * slice_stride;
    const uint32_t* bp = B32 + ((size_t)(kt_start + warp) * ntiles + nt_base) * TILE_U32;

    auto load_x = [&](int kt, uint32_t a[4]) {
        a[0] = *reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t);
        a[1] = 0u;
        a[2] = *reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8);
        a[3] = 0u;
    };
    auto mma_tile = [&](int j, const uint32_t a[4], const half2 f0[2], const half2 f1[2]) {
        uint32_t b0[2] = {
            *reinterpret_cast<const uint32_t*>(&f0[0]),
            *reinterpret_cast<const uint32_t*>(&f0[1])
        };
        uint32_t b1[2] = {
            *reinterpret_cast<const uint32_t*>(&f1[0]),
            *reinterpret_cast<const uint32_t*>(&f1[1])
        };
        es_mma_m16n8k16_f32_f16_r8(acc[j][0], a, b0);
        es_mma_m16n8k16_f32_f16_r8(acc[j][1], a, b1);
    };

    if constexpr (bits == 3) {
        const uint32_t* tp = bp;
        uint32_t buf0[3], buf1[3];
        #pragma unroll
        for (int w = 0; w < 3; ++w) {
            buf0[w] = es_ld_evict_first_u32(tp + w * 32 + lane, l2_pol);
        }
        for (int i = 0; i < my_kt; ++i) {
            #pragma unroll
            for (int w = 0; w < 3; ++w) {
                buf1[w] = es_ld_evict_first_u32(tp + (w + 3) * 32 + lane, l2_pol);
            }
            const int kt = kt_start + warp + i * WK;
            uint32_t a[4];
            load_x(kt, a);
            uint32_t wt[4];
            es_unpack4_3bpw(buf0[0], buf0[1], buf0[2], lane, wt[0], wt[1], wt[2], wt[3]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                half2 f0[2], f1[2];
                es_dq_shfl<3, cb>(wt[j], lane, f0, f1);
                mma_tile(j, a, f0, f1);
            }
            tp += step_u32;
            if (i + 1 < my_kt) {
                #pragma unroll
                for (int w = 0; w < 3; ++w) {
                    buf0[w] = es_ld_evict_first_u32(tp + w * 32 + lane, l2_pol);
                }
            }
            es_unpack4_3bpw(buf1[0], buf1[1], buf1[2], lane, wt[0], wt[1], wt[2], wt[3]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                half2 f0[2], f1[2];
                es_dq_shfl<3, cb>(wt[j], lane, f0, f1);
                mma_tile(4 + j, a, f0, f1);
            }
        }
    } else if constexpr (bits == 4) {
        uint32_t raw[NT];
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            raw[j] = es_ld_evict_first_u32(bp + j * 32 + lane, l2_pol);
        }
        for (int i = 0; i < my_kt; ++i) {
            uint32_t nxt[NT];
            if (i + 1 < my_kt) {
                const uint32_t* tp_nxt = bp + (size_t)(i + 1) * step_u32;
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    nxt[j] = es_ld_evict_first_u32(tp_nxt + j * 32 + lane, l2_pol);
                }
            }
            const int kt = kt_start + warp + i * WK;
            uint32_t a[4];
            load_x(kt, a);
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                half2 f0[2], f1[2];
                es_dq_shfl<4, cb>(raw[j], lane, f0, f1);
                mma_tile(j, a, f0, f1);
            }
            if (i + 1 < my_kt) {
                #pragma unroll
                for (int j = 0; j < NT; ++j) raw[j] = nxt[j];
            }
        }
    } else if constexpr (bits == 5) {
        int i0 = (40 * lane + 1269) >> 5;
        if (i0 >= 40) i0 -= 40;
        const int i1 = (i0 == 39) ? 0 : i0 + 1;
        const int i2 = (i1 == 39) ? 0 : i1 + 1;
        const int r_sh = (8 * lane + 21) & 31;
        const uint32_t* tp = bp;
        uint32_t buf0[5], buf1[5];
        #pragma unroll
        for (int w = 0; w < 5; ++w) buf0[w] = es_ld_evict_first_u32(tp + w * 32 + lane, l2_pol);
        for (int i = 0; i < my_kt; ++i) {
            #pragma unroll
            for (int w = 0; w < 5; ++w) buf1[w] = es_ld_evict_first_u32(tp + 160 + w * 32 + lane, l2_pol);
            const int kt = kt_start + warp + i * WK;
            uint32_t a[4];
            load_x(kt, a);
            half2 f0[2], f1[2];
            exl3_dq5_shfl_pair<cb, 0>(buf0[0], buf0[1], i0, i1, i2, r_sh, f0, f1); mma_tile(0, a, f0, f1);
            exl3_dq5_shfl_pair<cb, 1>(buf0[1], buf0[2], i0, i1, i2, r_sh, f0, f1); mma_tile(1, a, f0, f1);
            exl3_dq5_shfl_pair<cb, 2>(buf0[2], buf0[3], i0, i1, i2, r_sh, f0, f1); mma_tile(2, a, f0, f1);
            exl3_dq5_shfl_pair<cb, 3>(buf0[3], buf0[4], i0, i1, i2, r_sh, f0, f1); mma_tile(3, a, f0, f1);
            tp += step_u32;
            if (i + 1 < my_kt) {
                #pragma unroll
                for (int w = 0; w < 5; ++w) buf0[w] = es_ld_evict_first_u32(tp + w * 32 + lane, l2_pol);
            }
            exl3_dq5_shfl_pair<cb, 0>(buf1[0], buf1[1], i0, i1, i2, r_sh, f0, f1); mma_tile(4, a, f0, f1);
            exl3_dq5_shfl_pair<cb, 1>(buf1[1], buf1[2], i0, i1, i2, r_sh, f0, f1); mma_tile(5, a, f0, f1);
            exl3_dq5_shfl_pair<cb, 2>(buf1[2], buf1[3], i0, i1, i2, r_sh, f0, f1); mma_tile(6, a, f0, f1);
            exl3_dq5_shfl_pair<cb, 3>(buf1[3], buf1[4], i0, i1, i2, r_sh, f0, f1); mma_tile(7, a, f0, f1);
        }
    } else if constexpr (bits == 6) {
        int word0 = 0, offset0 = 0;
        es_lane_start<6>(lane, word0, offset0);
        (void)offset0;
        int widx[3];
        #pragma unroll
        for (int q = 0; q < 3; ++q) {
            const int wi = word0 + q;
            widx[q] = (wi >= TILE_U32) ? (wi - TILE_U32) : wi;
        }
        auto load2 = [&](const uint32_t* p, int j0, uint32_t (&buf)[6]) {
            const uint32_t* p0 = p + (size_t)j0 * TILE_U32;
            const uint32_t* p1 = p0 + TILE_U32;
            #pragma unroll
            for (int q = 0; q < 3; ++q) buf[q] = es_ld_l1_evict_first_u32(p0 + widx[q], l2_pol);
            #pragma unroll
            for (int q = 0; q < 3; ++q) buf[3 + q] = es_ld_l1_evict_first_u32(p1 + widx[q], l2_pol);
        };
        auto decode2 = [&](const uint32_t (&buf)[6], int j0, const uint32_t a[4]) {
            uint32_t w0[3] = {buf[0], buf[1], buf[2]};
            uint32_t w1[3] = {buf[3], buf[4], buf[5]};
            half2 f0[2], f1[2];
            es_decode_lane_z<6, cb>(w0, lane, f0, f1); mma_tile(j0, a, f0, f1);
            es_decode_lane_z<6, cb>(w1, lane, f0, f1); mma_tile(j0 + 1, a, f0, f1);
        };
        const uint32_t* tp = bp;
        uint32_t buf0[6], buf1[6];
        load2(tp, 0, buf0);
        for (int i = 0; i < my_kt; ++i) {
            const int kt = kt_start + warp + i * WK;
            uint32_t a[4];
            load_x(kt, a);
            load2(tp, 2, buf1); decode2(buf0, 0, a);
            load2(tp, 4, buf0); decode2(buf1, 2, a);
            load2(tp, 6, buf1); decode2(buf0, 4, a);
            tp += step_u32;
            if (i + 1 < my_kt) load2(tp, 0, buf0);
            decode2(buf1, 6, a);
        }
    } else {
        uint32_t* sh_tw = sh.k.tile[warp];
        for (int i = 0; i < my_kt; ++i) {
            const uint32_t* tp = bp + (size_t)i * step_u32;
            const int kt = kt_start + warp + i * WK;
            uint32_t a[4];
            load_x(kt, a);
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                const uint32_t* tjp = tp + (size_t)j * TILE_U32;
                sh_tw[lane] = es_ld_evict_first_u32(tjp + lane, l2_pol);
                if (lane + 32 < TILE_U32) sh_tw[lane + 32] = es_ld_evict_first_u32(tjp + lane + 32, l2_pol);
                __syncwarp();
                half2 f0[2], f1[2];
                es_dq_dispatch<bits, cb>(sh_tw, lane << 3, f0, f1);
                __syncwarp();
                mma_tile(j, a, f0, f1);
            }
        }
    }
}

// On-the-fly EXL3 trellis decode + mma.sync.aligned.m16n8k16 compute core for 1..16 rows.
// WK = 4 warps (128 threads), NT = 8 N-tiles (128 output cols = 1 exact FWHT-128 block).
// Uses 64 FP32 accumulator regs/thread for all 1..16 rows and 16 KiB shared memory total.
template <int bits, int cb>
__device__ __forceinline__ void exl3_mma_nt8_compute(
    const half* __restrict__ X,
    const uint32_t* __restrict__ B32,
    const half* __restrict__ suh,
    int32_t cur_rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t nt_base,
    Exl3MmaSmem& sh,
    float acc[8][2][4],
    int32_t k_start,
    int32_t k_end)
{
    constexpr int WK = 4;
    constexpr int NT = 8;
    constexpr int TILE_U32 = 8 * bits;
    constexpr float r_scale = 0.088388347648f;

    #pragma unroll
    for (int i = 0; i < NT; ++i) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc[i][h][c] = 0.0f;
            }
        }
    }
    if (k_start >= k_end) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int ntiles = n_dim >> 4;
    const size_t slice_stride = (size_t)ntiles * TILE_U32;
    const uint64_t l2_pol = es_evict_first_policy();

    const int r0 = (g < cur_rows) ? g : (cur_rows - 1);
    const int r1 = (g + 8 < cur_rows) ? (g + 8) : (cur_rows - 1);

    auto mma_tile = [&](int j, const uint32_t a[4], const half2 f0[2], const half2 f1[2]) {
        uint32_t b0[2] = {
            *reinterpret_cast<const uint32_t*>(&f0[0]),
            *reinterpret_cast<const uint32_t*>(&f0[1])
        };
        uint32_t b1[2] = {
            *reinterpret_cast<const uint32_t*>(&f1[0]),
            *reinterpret_cast<const uint32_t*>(&f1[1])
        };
        es_mma_m16n8k16_f32_f16(acc[j][0], a, b0);
        es_mma_m16n8k16_f32_f16(acc[j][1], a, b1);
    };

    if (suh == nullptr) {
        const half* x0 = X + (size_t)r0 * k_dim;
        const half* x1 = X + (size_t)r1 * k_dim;
        const int kt_start = k_start >> 4;
        const int num_kt = (k_end - k_start) >> 4;
        const int my_kt = (num_kt > warp) ? ((num_kt - warp + WK - 1) / WK) : 0;
        if (my_kt <= 0) return;

        const size_t step_u32 = (size_t)WK * slice_stride;
        const uint32_t* bp = B32 + ((size_t)(kt_start + warp) * ntiles + nt_base) * TILE_U32;

        auto load_x = [&](int kt, uint32_t a[4]) {
            a[0] = *reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t);
            a[1] = *reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t);
            a[2] = *reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8);
            a[3] = *reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t + 8);
        };

        if constexpr (bits == 3) {
            const uint32_t* tp = bp;
            uint32_t buf0[3], buf1[3];
            #pragma unroll
            for (int w = 0; w < 3; ++w) {
                buf0[w] = es_ld_evict_first_u32(tp + w * 32 + lane, l2_pol);
            }
            uint32_t a[4];
            load_x(kt_start + warp, a);
            for (int i = 0; i < my_kt; ++i) {
                #pragma unroll
                for (int w = 0; w < 3; ++w) {
                    buf1[w] = es_ld_evict_first_u32(tp + (w + 3) * 32 + lane, l2_pol);
                }
                const int kt = kt_start + warp + i * WK;
                uint32_t an[4];
                if (i + 1 < my_kt) {
                    load_x(kt + WK, an);
                }
                uint32_t wt[4];
                es_unpack4_3bpw(buf0[0], buf0[1], buf0[2], lane, wt[0], wt[1], wt[2], wt[3]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    half2 f0[2], f1[2];
                    es_dq_shfl<3, cb>(wt[j], lane, f0, f1);
                    mma_tile(j, a, f0, f1);
                }
                tp += step_u32;
                if (i + 1 < my_kt) {
                    #pragma unroll
                    for (int w = 0; w < 3; ++w) {
                        buf0[w] = es_ld_evict_first_u32(tp + w * 32 + lane, l2_pol);
                    }
                }
                es_unpack4_3bpw(buf1[0], buf1[1], buf1[2], lane, wt[0], wt[1], wt[2], wt[3]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    half2 f0[2], f1[2];
                    es_dq_shfl<3, cb>(wt[j], lane, f0, f1);
                    mma_tile(4 + j, a, f0, f1);
                }
                if (i + 1 < my_kt) {
                    a[0] = an[0];
                    a[1] = an[1];
                    a[2] = an[2];
                    a[3] = an[3];
                }
            }
        } else if constexpr (bits == 4) {
            uint32_t raw[NT];
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                raw[j] = es_ld_evict_first_u32(bp + j * 32 + lane, l2_pol);
            }
            for (int i = 0; i < my_kt; ++i) {
                uint32_t nxt[NT];
                if (i + 1 < my_kt) {
                    const uint32_t* tp_nxt = bp + (size_t)(i + 1) * step_u32;
                    #pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        nxt[j] = es_ld_evict_first_u32(tp_nxt + j * 32 + lane, l2_pol);
                    }
                }
                const int kt = kt_start + warp + i * WK;
                uint32_t a[4];
                load_x(kt, a);
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    half2 f0[2], f1[2];
                    es_dq_shfl<4, cb>(raw[j], lane, f0, f1);
                    mma_tile(j, a, f0, f1);
                }
                if (i + 1 < my_kt) {
                    #pragma unroll
                    for (int j = 0; j < NT; ++j) raw[j] = nxt[j];
                }
            }
        } else if constexpr (bits == 5) {
            int i0 = (40 * lane + 1269) >> 5;
            if (i0 >= 40) i0 -= 40;
            const int i1 = (i0 == 39) ? 0 : i0 + 1;
            const int i2 = (i1 == 39) ? 0 : i1 + 1;
            const int r_sh = (8 * lane + 21) & 31;

            const uint32_t* tp = bp;
            uint32_t buf0[5], buf1[5];
            #pragma unroll
            for (int w = 0; w < 5; ++w) buf0[w] = es_ld_evict_first_u32(tp + w * 32 + lane, l2_pol);

            for (int i = 0; i < my_kt; ++i) {
                #pragma unroll
                for (int w = 0; w < 5; ++w) buf1[w] = es_ld_evict_first_u32(tp + 160 + w * 32 + lane, l2_pol);
                const int kt = kt_start + warp + i * WK;
                uint32_t a[4];
                load_x(kt, a);
                half2 f0[2], f1[2];

                exl3_dq5_shfl_pair<cb, 0>(buf0[0], buf0[1], i0, i1, i2, r_sh, f0, f1); mma_tile(0, a, f0, f1);
                exl3_dq5_shfl_pair<cb, 1>(buf0[1], buf0[2], i0, i1, i2, r_sh, f0, f1); mma_tile(1, a, f0, f1);
                exl3_dq5_shfl_pair<cb, 2>(buf0[2], buf0[3], i0, i1, i2, r_sh, f0, f1); mma_tile(2, a, f0, f1);
                exl3_dq5_shfl_pair<cb, 3>(buf0[3], buf0[4], i0, i1, i2, r_sh, f0, f1); mma_tile(3, a, f0, f1);

                tp += step_u32;
                if (i + 1 < my_kt) {
                    #pragma unroll
                    for (int w = 0; w < 5; ++w) buf0[w] = es_ld_evict_first_u32(tp + w * 32 + lane, l2_pol);
                }

                exl3_dq5_shfl_pair<cb, 0>(buf1[0], buf1[1], i0, i1, i2, r_sh, f0, f1); mma_tile(4, a, f0, f1);
                exl3_dq5_shfl_pair<cb, 1>(buf1[1], buf1[2], i0, i1, i2, r_sh, f0, f1); mma_tile(5, a, f0, f1);
                exl3_dq5_shfl_pair<cb, 2>(buf1[2], buf1[3], i0, i1, i2, r_sh, f0, f1); mma_tile(6, a, f0, f1);
                exl3_dq5_shfl_pair<cb, 3>(buf1[3], buf1[4], i0, i1, i2, r_sh, f0, f1); mma_tile(7, a, f0, f1);
            }
        } else if constexpr (bits <= 2) {
            const bool lane_in = (lane < TILE_U32);
            for (int i = 0; i < my_kt; ++i) {
                const uint32_t* tp = bp + (size_t)i * step_u32;
                const int kt = kt_start + warp + i * WK;
                uint32_t cur[NT];
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    cur[j] = lane_in ? es_ld_evict_first_u32(tp + (size_t)j * TILE_U32 + lane, l2_pol) : 0u;
                }
                uint32_t a[4];
                load_x(kt, a);
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    half2 f0[2], f1[2];
                    es_dq_shfl<bits, cb>(cur[j], lane, f0, f1);
                    mma_tile(j, a, f0, f1);
                }
            }
        } else if constexpr (bits == 6) {
            if (my_kt > 0) {
                int word0 = 0, offset0 = 0;
                es_lane_start<6>(lane, word0, offset0);
                (void)offset0;
                int widx[3];
                #pragma unroll
                for (int q = 0; q < 3; ++q) {
                    const int wi = word0 + q;
                    widx[q] = (wi >= TILE_U32) ? (wi - TILE_U32) : wi;
                }
                auto load2 = [&](const uint32_t* p, int j0, uint32_t (&buf)[6]) {
                    const uint32_t* p0 = p + (size_t)j0 * TILE_U32;
                    const uint32_t* p1 = p0 + TILE_U32;
                    #pragma unroll
                    for (int q = 0; q < 3; ++q) buf[q] = es_ld_l1_evict_first_u32(p0 + widx[q], l2_pol);
                    #pragma unroll
                    for (int q = 0; q < 3; ++q) buf[3 + q] = es_ld_l1_evict_first_u32(p1 + widx[q], l2_pol);
                };
                auto decode2 = [&](const uint32_t (&buf)[6], int j0, const uint32_t a[4]) {
                    uint32_t w0[3] = {buf[0], buf[1], buf[2]};
                    uint32_t w1[3] = {buf[3], buf[4], buf[5]};
                    half2 f0[2], f1[2];
                    es_decode_lane_z<6, cb>(w0, lane, f0, f1);
                    mma_tile(j0, a, f0, f1);
                    es_decode_lane_z<6, cb>(w1, lane, f0, f1);
                    mma_tile(j0 + 1, a, f0, f1);
                };
                const uint32_t* tp = bp;
                uint32_t buf0[6], buf1[6];
                load2(tp, 0, buf0);
                #pragma unroll 1
                for (int i = 0; i < my_kt; ++i) {
                    const int kt = kt_start + warp + i * WK;
                    uint32_t a[4];
                    load_x(kt, a);

                    load2(tp, 2, buf1);
                    decode2(buf0, 0, a);

                    load2(tp, 4, buf0);
                    decode2(buf1, 2, a);

                    load2(tp, 6, buf1);
                    decode2(buf0, 4, a);

                    tp += step_u32;
                    if (i + 1 < my_kt) {
                        load2(tp, 0, buf0);
                    }
                    decode2(buf1, 6, a);
                }
            }
        } else {
            uint32_t* sh_tw = sh.k.tile[warp];
            for (int i = 0; i < my_kt; ++i) {
                const uint32_t* tp_base = bp + (size_t)i * step_u32;
                const int kt = kt_start + warp + i * WK;
                uint32_t a[4];
                load_x(kt, a);
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const uint32_t* tp = tp_base + (size_t)j * TILE_U32;
                    sh_tw[lane] = es_ld_evict_first_u32(tp + lane, l2_pol);
                    if (lane + 32 < TILE_U32) {
                        sh_tw[lane + 32] = es_ld_evict_first_u32(tp + lane + 32, l2_pol);
                    }
                    __syncwarp();
                    half2 f0[2], f1[2];
                    es_dq_dispatch<bits, cb>(sh_tw, lane << 3, f0, f1);
                    __syncwarp();
                    mma_tile(j, a, f0, f1);
                }
            }
        }
        return;
    }

    // Fused suh FWHT-128 path (when X could not be pre-rotated into static scratch).
    for (int k0 = k_start; k0 < k_end; k0 += 128) {
        es_half4 s = ((const es_half4*)(suh + k0))[lane];
        for (int r = warp; r < cur_rows; r += WK) {
            es_half4 v = ((const es_half4*)(X + (size_t)r * k_dim + k0))[lane];
            v.x = __hmul2(v.x, s.x);
            v.y = __hmul2(v.y, s.y);
            float v0 = __half2float(__low2half(v.x)), v1 = __half2float(__high2half(v.x));
            float v2 = __half2float(__low2half(v.y)), v3 = __half2float(__high2half(v.y));
            float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
            float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
            es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
            v.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
            v.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
            ((es_half4*)(&sh.k.x[r][0]))[lane] = v;
        }
        __syncthreads();

        const int kt_base = k0 >> 4;
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int tk = warp + step * WK;
            const uint32_t* tp = B32 + ((size_t)(kt_base + tk) * ntiles + nt_base) * TILE_U32;
            uint32_t a[4] = {
                *reinterpret_cast<const uint32_t*>(&sh.k.x[r0][tk * 8 + t]),
                *reinterpret_cast<const uint32_t*>(&sh.k.x[r1][tk * 8 + t]),
                *reinterpret_cast<const uint32_t*>(&sh.k.x[r0][tk * 8 + t + 4]),
                *reinterpret_cast<const uint32_t*>(&sh.k.x[r1][tk * 8 + t + 4])
            };
            if constexpr (bits == 3) {
                uint32_t raw[6];
                #pragma unroll
                for (int w = 0; w < 6; ++w) raw[w] = es_ld_evict_first_u32(tp + w * 32 + lane, l2_pol);
                #pragma unroll
                for (int grp = 0; grp < 2; ++grp) {
                    uint32_t wt[4];
                    es_unpack4_3bpw(raw[grp * 3 + 0], raw[grp * 3 + 1], raw[grp * 3 + 2], lane, wt[0], wt[1], wt[2], wt[3]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        half2 f0[2], f1[2];
                        es_dq_shfl<3, cb>(wt[j], lane, f0, f1);
                        mma_tile(grp * 4 + j, a, f0, f1);
                    }
                }
            } else if constexpr (bits == 4) {
                uint32_t cur[NT];
                #pragma unroll
                for (int j = 0; j < NT; ++j) cur[j] = es_ld_evict_first_u32(tp + j * 32 + lane, l2_pol);
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    half2 f0[2], f1[2];
                    es_dq_shfl<4, cb>(cur[j], lane, f0, f1);
                    mma_tile(j, a, f0, f1);
                }
            } else if constexpr (bits == 5) {
                int i0 = (40 * lane + 1269) >> 5;
                if (i0 >= 40) i0 -= 40;
                const int i1 = (i0 == 39) ? 0 : i0 + 1;
                const int i2 = (i1 == 39) ? 0 : i1 + 1;
                const int r_sh = (8 * lane + 21) & 31;
                half2 f0[2], f1[2];
                #pragma unroll
                for (int grp = 0; grp < 2; ++grp) {
                    uint32_t cur[5];
                    #pragma unroll
                    for (int w = 0; w < 5; ++w) cur[w] = es_ld_evict_first_u32(tp + grp * 160 + w * 32 + lane, l2_pol);
                    const int t0 = grp * 4;
                    exl3_dq5_shfl_pair<cb, 0>(cur[0], cur[1], i0, i1, i2, r_sh, f0, f1); mma_tile(t0 + 0, a, f0, f1);
                    exl3_dq5_shfl_pair<cb, 1>(cur[1], cur[2], i0, i1, i2, r_sh, f0, f1); mma_tile(t0 + 1, a, f0, f1);
                    exl3_dq5_shfl_pair<cb, 2>(cur[2], cur[3], i0, i1, i2, r_sh, f0, f1); mma_tile(t0 + 2, a, f0, f1);
                    exl3_dq5_shfl_pair<cb, 3>(cur[3], cur[4], i0, i1, i2, r_sh, f0, f1); mma_tile(t0 + 3, a, f0, f1);
                }
            } else if constexpr (bits <= 2) {
                const bool lane_in = (lane < TILE_U32);
                uint32_t cur[NT];
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    cur[j] = lane_in ? es_ld_evict_first_u32(tp + (size_t)j * TILE_U32 + lane, l2_pol) : 0u;
                }
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    half2 f0[2], f1[2];
                    es_dq_shfl<bits, cb>(cur[j], lane, f0, f1);
                    mma_tile(j, a, f0, f1);
                }
            } else if constexpr (bits == 6) {
                int word0 = 0, offset0 = 0;
                es_lane_start<6>(lane, word0, offset0);
                (void)offset0;
                int widx[3];
                #pragma unroll
                for (int q = 0; q < 3; ++q) {
                    const int wi = word0 + q;
                    widx[q] = (wi >= TILE_U32) ? (wi - TILE_U32) : wi;
                }
                auto load2 = [&](int j0, uint32_t (&buf)[6]) {
                    const uint32_t* p0 = tp + (size_t)j0 * TILE_U32;
                    const uint32_t* p1 = p0 + TILE_U32;
                    #pragma unroll
                    for (int q = 0; q < 3; ++q) buf[q] = es_ld_l1_evict_first_u32(p0 + widx[q], l2_pol);
                    #pragma unroll
                    for (int q = 0; q < 3; ++q) buf[3 + q] = es_ld_l1_evict_first_u32(p1 + widx[q], l2_pol);
                };
                auto decode2 = [&](const uint32_t (&buf)[6], int j0) {
                    uint32_t w0[3] = {buf[0], buf[1], buf[2]};
                    uint32_t w1[3] = {buf[3], buf[4], buf[5]};
                    half2 f0[2], f1[2];
                    es_decode_lane_z<6, cb>(w0, lane, f0, f1);
                    mma_tile(j0, a, f0, f1);
                    es_decode_lane_z<6, cb>(w1, lane, f0, f1);
                    mma_tile(j0 + 1, a, f0, f1);
                };
                uint32_t buf0[6], buf1[6];
                load2(0, buf0);
                load2(2, buf1); decode2(buf0, 0);
                load2(4, buf0); decode2(buf1, 2);
                load2(6, buf1); decode2(buf0, 4);
                decode2(buf1, 6);
            } else {
                uint32_t* sh_tw = sh.k.tile[warp];
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const uint32_t* tjp = tp + (size_t)j * TILE_U32;
                    sh_tw[lane] = es_ld_evict_first_u32(tjp + lane, l2_pol);
                    if (lane + 32 < TILE_U32) {
                        sh_tw[lane + 32] = es_ld_evict_first_u32(tjp + lane + 32, l2_pol);
                    }
                    __syncwarp();
                    half2 f0[2], f1[2];
                    es_dq_dispatch<bits, cb>(sh_tw, lane << 3, f0, f1);
                    __syncwarp();
                    mma_tile(j, a, f0, f1);
                }
            }
        }
        if (k0 + 128 < k_end) __syncthreads();
    }
}

// Zero-shuffle per-lane EXL3 decode + mma.sync.aligned.m16n8k16 compute core (bits in {3, 4, 5, 6}).
// WK = 4 warps (128 threads), NT = 8 N-tiles (128 cols), double-buffered es_ld_l1_evict_first_u32,
// 0 __shfl_sync and 0 SMEM tile staging, 32 FP32 acc regs/thread for 1..8 rows.
// Caller __global__ kernels must call es_pdl_trigger_block() AFTER exl3_mma_nt8_epilogue_r8.
