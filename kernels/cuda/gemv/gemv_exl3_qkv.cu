#include "gemv/gemv_common.cuh"
#include "gemv/gemv_wide_common.cuh"
#include "common/es_l2_hint.cuh"

namespace {

__device__ __forceinline__ void store_half4_safe(half* dst, es_half4 outv) {
    if ((((uintptr_t)dst) & 7) == 0) {
        *reinterpret_cast<es_half4*>(dst) = outv;
    } else {
        dst[0] = __low2half(outv.x);
        dst[1] = __high2half(outv.x);
        dst[2] = __low2half(outv.y);
        dst[3] = __high2half(outv.y);
    }
}

constexpr int QKV_MR_SPLITK_MAX = 4;
constexpr size_t QKV_MR_SPLITK_BUF_CAP = (size_t)QKV_MR_SPLITK_MAX * 8 * 20480;
constexpr int32_t QKV_MR_SPLITK_DONE_CAP = 512;
__device__ float g_qkv_mr_splitk_buf[QKV_MR_SPLITK_BUF_CAP];
__device__ int32_t g_qkv_mr_splitk_done[QKV_MR_SPLITK_DONE_CAP];

static int get_qkv_sm_count() {
    static int cached = 0;
    if (cached == 0) {
        int dev = 0;
        int sm = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
            sm > 0) {
            cached = sm;
        } else {
            cached = 128;
        }
    }
    return cached;
}

template <int bits, int cb>
__global__ __launch_bounds__(256, (bits <= 4 && !(bits == 3 && cb == 2)) ? 3 : 2)
void exl3_gemv_fast_wide_qkv_deinterleave_same_kernel(
    const half* __restrict__ X,
    const uint32_t* __restrict__ q_trellis, const half* __restrict__ q_suh, const half* __restrict__ q_svh,
    half* __restrict__ q_out, half* __restrict__ gate_out, int32_t q_n, int32_t head_dim,
    const uint32_t* __restrict__ k_trellis, const half* __restrict__ k_suh, const half* __restrict__ k_svh,
    half* __restrict__ k_out, int32_t k_n,
    const uint32_t* __restrict__ v_trellis, const half* __restrict__ v_suh, const half* __restrict__ v_svh,
    half* __restrict__ v_out, int32_t v_n,
    int32_t k_dim,
    float* __restrict__ splitk_partials = nullptr,
    int32_t* __restrict__ splitk_done = nullptr)
{
    __shared__ half2 sh_x[1024];
    __shared__ float sh_red[8][128];
    __shared__ float sh_out[128];
    [[maybe_unused]] __shared__ uint32_t sh_tile[(bits > 5) ? 8 : 1][(bits > 5) ? 64 : 1];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

    {
        const int blocks_q = q_n >> 7;
        const int blocks_k = k_n >> 7;
        const int bx = (int)blockIdx.x;
        const int row = (splitk_partials != nullptr) ? 0 : (int)blockIdx.y;
        const half* X_row = X + (size_t)row * k_dim;

        int32_t k_start = 0, k_end = k_dim;
        if (splitk_partials != nullptr) {
            const int sk = (int)blockIdx.y;
            const int num_sk = (int)gridDim.y;
            const int total_h128 = k_dim >> 7;
            const int h128_per_sk = (total_h128 + num_sk - 1) / num_sk;
            k_start = (sk * h128_per_sk) << 7;
            k_end = ((sk + 1) * h128_per_sk) << 7;
            if (k_end > k_dim) k_end = k_dim;
        }

        if constexpr (bits <= 4) {
            if (bx < blocks_q) {
                exl3_wide_nt8_compute<bits, cb>(
                    X_row, q_trellis, q_suh, k_dim, q_n, bx * 8,
                    sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end);
            } else if (bx < blocks_q + blocks_k) {
                exl3_wide_nt8_compute<bits, cb>(
                    X_row, k_trellis, k_suh, k_dim, k_n, (bx - blocks_q) * 8,
                    sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end);
            } else {
                exl3_wide_nt8_compute<bits, cb>(
                    X_row, v_trellis, v_suh, k_dim, v_n, (bx - blocks_q - blocks_k) * 8,
                    sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end);
            }
        } else {
            int blk = bx;
            const uint32_t* B32 = q_trellis;
            const half* suh = q_suh;
            int32_t n_dim = q_n;
            if (bx >= blocks_q + blocks_k) {
                blk = bx - (blocks_q + blocks_k);
                B32 = v_trellis; suh = v_suh; n_dim = v_n;
            } else if (bx >= blocks_q) {
                blk = bx - blocks_q;
                B32 = k_trellis; suh = k_suh; n_dim = k_n;
            }
            exl3_wide_nt8_compute<bits, cb>(
                X_row, B32, suh, k_dim, n_dim, blk * 8,
                sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end);
        }
    }

    if ((threadIdx.x >> 5) == 0) {
        const int lane = threadIdx.x & 31;
        const int blocks_q = q_n >> 7;
        const int blocks_k = k_n >> 7;
        const int bx = (int)blockIdx.x;
        int mode = 0;
        int blk = bx;
        const half* svh = q_svh;
        if (bx >= blocks_q + blocks_k) {
            mode = 2;
            blk = bx - (blocks_q + blocks_k);
            svh = v_svh;
        } else if (bx >= blocks_q) {
            mode = 1;
            blk = bx - blocks_q;
            svh = k_svh;
        }
        const int n0 = blk * 128;

        if (splitk_partials != nullptr) {
            const int sk = (int)blockIdx.y;
            const size_t total_n = (size_t)q_n + (size_t)k_n + (size_t)v_n;
            const size_t col_base = (size_t)bx * 128;
            const int c = lane * 4;
            float v0 = sh_out[c + 0];
            float v1 = sh_out[c + 1];
            float v2 = sh_out[c + 2];
            float v3 = sh_out[c + 3];
            reinterpret_cast<float4*>(splitk_partials + (size_t)sk * total_n + col_base)[lane] =
                make_float4(v0, v1, v2, v3);
            if (splitk_done != nullptr) {
                __threadfence();
                __syncwarp();
                int arrived = 0;
                if (lane == 0) {
                    arrived = atomicAdd(&splitk_done[bx], 1);
                }
                const bool is_last = (__shfl_sync(0xffffffffu, arrived, 0) == (int)gridDim.y - 1);
                if (is_last) {
                    const int num_sk = (int)gridDim.y;
                    const float4 my_v = make_float4(v0, v1, v2, v3);
                    v0 = 0.0f; v1 = 0.0f; v2 = 0.0f; v3 = 0.0f;
                    for (int s = 0; s < num_sk; ++s) {
                        float4 part = (s == sk) ? my_v : __ldcg(
                            reinterpret_cast<const float4*>(
                                splitk_partials + (size_t)s * total_n + col_base) + lane);
                        v0 += part.x;
                        v1 += part.y;
                        v2 += part.z;
                        v3 += part.w;
                    }
                    es_half4 outv = exl3_wide_svh_f4_warp0(v0, v1, v2, v3, svh, n0, lane);
                    if (mode == 0) {
                        if ((head_dim & 127) == 0) {
                            const int chunk_idx = n0 / head_dim;
                            const int h = chunk_idx >> 1;
                            const int in_off = n0 - chunk_idx * head_dim;
                            half* dst = ((chunk_idx & 1) ? gate_out : q_out) + (size_t)h * head_dim + in_off;
                            es_store_128_half_warp(dst, outv, lane);
                        } else {
                            const int col = n0 + lane * 4;
                            const int chunk_idx = col / head_dim;
                            const int h = chunk_idx >> 1;
                            const int in_off = col - chunk_idx * head_dim;
                            half* dst = ((chunk_idx & 1) ? gate_out : q_out) + (size_t)h * head_dim + in_off;
                            store_half4_safe(dst, outv);
                        }
                    } else if (mode == 1) {
                        es_store_128_half_warp(k_out + n0, outv, lane);
                    } else {
                        es_store_128_half_warp(v_out + n0, outv, lane);
                    }
                    __syncwarp();
                    if (lane == 0) {
                        atomicExch(&splitk_done[bx], 0);
                    }
                    __threadfence();
                }
            }
        } else {
            const int row = (int)blockIdx.y;
            es_half4 outv = exl3_wide_nt8_svh_warp0(sh_out, svh, n0, lane);
            if (mode == 0) {
                const int32_t half_qn = q_n >> 1;
                half* q_row = q_out + (size_t)row * half_qn;
                half* g_row = gate_out + (size_t)row * half_qn;
                if ((head_dim & 127) == 0) {
                    const int chunk_idx = n0 / head_dim;
                    const int h = chunk_idx >> 1;
                    const int in_off = n0 - chunk_idx * head_dim;
                    half* dst = ((chunk_idx & 1) ? g_row : q_row) + (size_t)h * head_dim + in_off;
                    es_store_128_half_warp(dst, outv, lane);
                } else {
                    const int col = n0 + lane * 4;
                    const int chunk_idx = col / head_dim;
                    const int h = chunk_idx >> 1;
                    const int in_off = col - chunk_idx * head_dim;
                    half* dst = ((chunk_idx & 1) ? g_row : q_row) + (size_t)h * head_dim + in_off;
                    store_half4_safe(dst, outv);
                }
            } else if (mode == 1) {
                es_store_128_half_warp(k_out + (size_t)row * k_n + n0, outv, lane);
            } else {
                es_store_128_half_warp(v_out + (size_t)row * v_n + n0, outv, lane);
            }
        }
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int cb>
__global__ __launch_bounds__(256)
void exl3_gemv_fast_wide_qkv_deinterleave_dyn_kernel(
    const half* __restrict__ X,
    const uint32_t* __restrict__ q_trellis, const half* __restrict__ q_suh, const half* __restrict__ q_svh,
    half* __restrict__ q_out, half* __restrict__ gate_out, int32_t q_n, int32_t q_bpw, int32_t head_dim,
    const uint32_t* __restrict__ k_trellis, const half* __restrict__ k_suh, const half* __restrict__ k_svh,
    half* __restrict__ k_out, int32_t k_n, int32_t k_bpw,
    const uint32_t* __restrict__ v_trellis, const half* __restrict__ v_suh, const half* __restrict__ v_svh,
    half* __restrict__ v_out, int32_t v_n, int32_t v_bpw,
    int32_t k_dim,
    float* __restrict__ splitk_partials = nullptr,
    int32_t* __restrict__ splitk_done = nullptr)
{
    __shared__ half2 sh_x[1024];
    __shared__ float sh_red[8][128];
    __shared__ float sh_out[128];
    __shared__ uint32_t sh_tile[8][64];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

    const int blocks_q = q_n >> 7;
    const int blocks_k = k_n >> 7;
    const int bx = (int)blockIdx.x;
    const int row = (splitk_partials != nullptr) ? 0 : (int)blockIdx.y;

    int32_t k_start = 0, k_end = k_dim;
    if (splitk_partials != nullptr) {
        const int sk = (int)blockIdx.y;
        const int num_sk = (int)gridDim.y;
        const int total_h128 = k_dim >> 7;
        const int h128_per_sk = (total_h128 + num_sk - 1) / num_sk;
        k_start = (sk * h128_per_sk) << 7;
        k_end = ((sk + 1) * h128_per_sk) << 7;
        if (k_end > k_dim) k_end = k_dim;
    }

    const half* X_row = X + (size_t)row * k_dim;

    int mode = 0;
    int blk = bx;
    const uint32_t* B32 = q_trellis;
    const half* suh = q_suh;
    const half* svh = q_svh;
    int32_t n_dim = q_n;
    int32_t bpw = q_bpw;
    if (bx >= blocks_q + blocks_k) {
        mode = 2;
        blk = bx - (blocks_q + blocks_k);
        B32 = v_trellis; suh = v_suh; svh = v_svh; n_dim = v_n; bpw = v_bpw;
    } else if (bx >= blocks_q) {
        mode = 1;
        blk = bx - blocks_q;
        B32 = k_trellis; suh = k_suh; svh = k_svh; n_dim = k_n; bpw = k_bpw;
    }

    const int nt_base = blk * 8;
    switch (bpw) {
        case 3: exl3_wide_nt8_compute<3, cb>(X_row, B32, suh, k_dim, n_dim, nt_base, sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end); break;
        case 4: exl3_wide_nt8_compute<4, cb>(X_row, B32, suh, k_dim, n_dim, nt_base, sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end); break;
        case 5: exl3_wide_nt8_compute<5, cb>(X_row, B32, suh, k_dim, n_dim, nt_base, sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end); break;
        case 6: exl3_wide_nt8_compute<6, cb>(X_row, B32, suh, k_dim, n_dim, nt_base, sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end); break;
        default: exl3_wide_nt8_compute<8, cb>(X_row, B32, suh, k_dim, n_dim, nt_base, sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end); break;
    }

    if (splitk_partials != nullptr) {
        if ((threadIdx.x >> 5) == 0) {
            const int lane = threadIdx.x & 31;
            const int sk = (int)blockIdx.y;
            const size_t total_n = (size_t)q_n + (size_t)k_n + (size_t)v_n;
            const size_t col_base = (size_t)bx * 128;
            const int c = lane * 4;
            float v0 = sh_out[c + 0];
            float v1 = sh_out[c + 1];
            float v2 = sh_out[c + 2];
            float v3 = sh_out[c + 3];
            reinterpret_cast<float4*>(splitk_partials + (size_t)sk * total_n + col_base)[lane] =
                make_float4(v0, v1, v2, v3);
            if (splitk_done != nullptr) {
                __threadfence();
                __syncwarp();
                int arrived = 0;
                if (lane == 0) {
                    arrived = atomicAdd(&splitk_done[bx], 1);
                }
                const bool is_last = (__shfl_sync(0xffffffffu, arrived, 0) == (int)gridDim.y - 1);
                if (is_last) {
                    const int num_sk = (int)gridDim.y;
                    const float4 my_v = make_float4(v0, v1, v2, v3);
                    v0 = 0.0f; v1 = 0.0f; v2 = 0.0f; v3 = 0.0f;
                    for (int s = 0; s < num_sk; ++s) {
                        float4 part = (s == sk) ? my_v : __ldcg(
                            reinterpret_cast<const float4*>(
                                splitk_partials + (size_t)s * total_n + col_base) + lane);
                        v0 += part.x;
                        v1 += part.y;
                        v2 += part.z;
                        v3 += part.w;
                    }
                    const int n0 = nt_base * 16;
                    es_half4 outv = exl3_wide_svh_f4_warp0(v0, v1, v2, v3, svh, n0, lane);
                    if (mode == 0) {
                        if ((head_dim & 127) == 0) {
                            const int chunk_idx = n0 / head_dim;
                            const int h = chunk_idx >> 1;
                            const int in_off = n0 - chunk_idx * head_dim;
                            half* dst = ((chunk_idx & 1) ? gate_out : q_out) + (size_t)h * head_dim + in_off;
                            es_store_128_half_warp(dst, outv, lane);
                        } else {
                            const int col = n0 + lane * 4;
                            const int chunk_idx = col / head_dim;
                            const int h = chunk_idx >> 1;
                            const int in_off = col - chunk_idx * head_dim;
                            half* dst = ((chunk_idx & 1) ? gate_out : q_out) + (size_t)h * head_dim + in_off;
                            store_half4_safe(dst, outv);
                        }
                    } else if (mode == 1) {
                        es_store_128_half_warp(k_out + n0, outv, lane);
                    } else {
                        es_store_128_half_warp(v_out + n0, outv, lane);
                    }
                    __syncwarp();
                    if (lane == 0) {
                        atomicExch(&splitk_done[bx], 0);
                    }
                    __threadfence();
                }
            }
        }
    } else if ((threadIdx.x >> 5) == 0) {
        const int lane = threadIdx.x & 31;
        const int n0 = nt_base * 16;
        es_half4 outv = exl3_wide_nt8_svh_warp0(sh_out, svh, n0, lane);
        if (mode == 0) {
            const int32_t half_qn = q_n >> 1;
            half* q_row = q_out + (size_t)row * half_qn;
            half* g_row = gate_out + (size_t)row * half_qn;
            if ((head_dim & 127) == 0) {
                const int chunk_idx = n0 / head_dim;
                const int h = chunk_idx >> 1;
                const int in_off = n0 - chunk_idx * head_dim;
                half* dst = ((chunk_idx & 1) ? g_row : q_row) + (size_t)h * head_dim + in_off;
                es_store_128_half_warp(dst, outv, lane);
            } else {
                const int col = n0 + lane * 4;
                const int chunk_idx = col / head_dim;
                const int h = chunk_idx >> 1;
                const int in_off = col - chunk_idx * head_dim;
                half* dst = ((chunk_idx & 1) ? g_row : q_row) + (size_t)h * head_dim + in_off;
                store_half4_safe(dst, outv);
            }
        } else if (mode == 1) {
            es_store_128_half_warp(k_out + (size_t)row * k_n + n0, outv, lane);
        } else {
            es_store_128_half_warp(v_out + (size_t)row * v_n + n0, outv, lane);
        }
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int bits, int cb, int MAX_ROWS>
__global__ __launch_bounds__(256, (MAX_ROWS <= 4) ? 2 : 1)
void exl3_gemv_fast_wide_qkv_deinterleave_mr_same_kernel(
    const half* __restrict__ X,
    const uint32_t* __restrict__ q_trellis, const half* __restrict__ q_suh, const half* __restrict__ q_svh,
    half* __restrict__ q_out, half* __restrict__ gate_out, int32_t q_n, int32_t head_dim,
    const uint32_t* __restrict__ k_trellis, const half* __restrict__ k_suh, const half* __restrict__ k_svh,
    half* __restrict__ k_out, int32_t k_n,
    const uint32_t* __restrict__ v_trellis, const half* __restrict__ v_suh, const half* __restrict__ v_svh,
    half* __restrict__ v_out, int32_t v_n,
    int32_t rows, int32_t k_dim,
    float* __restrict__ splitk_partials = nullptr,
    int32_t* __restrict__ splitk_done = nullptr)
{
    __shared__ half2 sh_x[MAX_ROWS][256];
    __shared__ float sh_red[8][128];
    __shared__ float sh_out[128];
    [[maybe_unused]] __shared__ uint32_t sh_tile[(bits > 5) ? 8 : 1][(bits > 5) ? 64 : 1];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

    const int blocks_q = q_n >> 7;
    const int blocks_k = k_n >> 7;
    const int bx = (int)blockIdx.x;
    const int row_base = (splitk_partials != nullptr) ? 0 : ((int)blockIdx.y * MAX_ROWS);
    const int cur_rows = (rows - row_base < MAX_ROWS) ? (rows - row_base) : MAX_ROWS;
    if (cur_rows <= 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }

    int32_t k_start = 0, k_end = k_dim;
    if (splitk_partials != nullptr) {
        const int sk = (int)blockIdx.y;
        const int num_sk = (int)gridDim.y;
        const int total_h128 = k_dim >> 7;
        const int h128_per_sk = (total_h128 + num_sk - 1) / num_sk;
        k_start = (sk * h128_per_sk) << 7;
        k_end = ((sk + 1) * h128_per_sk) << 7;
        if (k_end > k_dim) k_end = k_dim;
    }

    const half* X_base = X + (size_t)row_base * k_dim;
    int mode = 0;  // 0 = Q+gate, 1 = K, 2 = V
    int blk = bx;
    const uint32_t* B32 = q_trellis;
    const half* suh = q_suh;
    const half* svh = q_svh;
    int32_t n_dim = q_n;
    if (bx >= blocks_q + blocks_k) {
        mode = 2;
        blk = bx - (blocks_q + blocks_k);
        B32 = v_trellis; suh = v_suh; svh = v_svh; n_dim = v_n;
    } else if (bx >= blocks_q) {
        mode = 1;
        blk = bx - blocks_q;
        B32 = k_trellis; suh = k_suh; svh = k_svh; n_dim = k_n;
    }

    const int nt_base = blk * 8;
    float acc0[MAX_ROWS][8], acc1[MAX_ROWS][8];
    exl3_wide_nt8_compute_mr<bits, cb, MAX_ROWS>(
        X_base, B32, suh, cur_rows, k_dim, n_dim, nt_base, sh_x, &sh_tile[0][0], acc0, acc1, k_start, k_end);

    const int n0 = nt_base * 16;
    auto store_qkv_row = [&](int row, es_half4 outv, int lane) {
        if (mode == 0) {
            const int32_t half_qn = q_n >> 1;
            half* q_row = q_out + (size_t)row * half_qn;
            half* g_row = gate_out + (size_t)row * half_qn;
            if ((head_dim & 127) == 0) {
                const int chunk_idx = n0 / head_dim;
                const int h = chunk_idx >> 1;
                const int in_off = n0 - chunk_idx * head_dim;
                half* dst = ((chunk_idx & 1) ? g_row : q_row) + (size_t)h * head_dim + in_off;
                es_store_128_half_warp(dst, outv, lane);
            } else {
                const int col = n0 + lane * 4;
                const int chunk_idx = col / head_dim;
                const int h = chunk_idx >> 1;
                const int in_off = col - chunk_idx * head_dim;
                half* dst = ((chunk_idx & 1) ? g_row : q_row) + (size_t)h * head_dim + in_off;
                store_half4_safe(dst, outv);
            }
        } else if (mode == 1) {
            es_store_128_half_warp(k_out + (size_t)row * k_n + n0, outv, lane);
        } else {
            es_store_128_half_warp(v_out + (size_t)row * v_n + n0, outv, lane);
        }
    };

    if (splitk_partials != nullptr) {
        const int sk = (int)blockIdx.y;
        const int num_sk = (int)gridDim.y;
        const size_t total_n = (size_t)q_n + (size_t)k_n + (size_t)v_n;
        const size_t col_base = (size_t)bx * 128;
        #pragma unroll
        for (int r = 0; r < MAX_ROWS; ++r) {
            if (r >= cur_rows) break;
            exl3_wide_nt8_reduce_row(acc0[r], acc1[r], sh_red, sh_out);
            if ((threadIdx.x >> 5) == 0) {
                const int lane = threadIdx.x & 31;
                const int c = lane * 4;
                reinterpret_cast<float4*>(
                    splitk_partials + ((size_t)sk * (size_t)cur_rows + (size_t)r) * total_n + col_base)[lane] =
                    make_float4(sh_out[c + 0], sh_out[c + 1], sh_out[c + 2], sh_out[c + 3]);
            }
            if (r + 1 < cur_rows) __syncthreads();
        }
        if ((threadIdx.x >> 5) == 0 && splitk_done != nullptr) {
            const int lane = threadIdx.x & 31;
            __threadfence();
            __syncwarp();
            int arrived = 0;
            if (lane == 0) {
                arrived = atomicAdd(&splitk_done[bx], 1);
            }
            const bool is_last = (__shfl_sync(0xffffffffu, arrived, 0) == num_sk - 1);
            if (is_last) {
                #pragma unroll
                for (int r = 0; r < MAX_ROWS; ++r) {
                    if (r >= cur_rows) break;
                    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                    for (int s = 0; s < num_sk; ++s) {
                        float4 part = __ldcg(
                            reinterpret_cast<const float4*>(
                                splitk_partials + ((size_t)s * (size_t)cur_rows + (size_t)r) * total_n + col_base) + lane);
                        v0 += part.x;
                        v1 += part.y;
                        v2 += part.z;
                        v3 += part.w;
                    }
                    es_half4 outv = exl3_wide_svh_f4_warp0(v0, v1, v2, v3, svh, n0, lane);
                    store_qkv_row(row_base + r, outv, lane);
                }
                __syncwarp();
                if (lane == 0) {
                    atomicExch(&splitk_done[bx], 0);
                }
                __threadfence();
            }
        }
    } else {
        #pragma unroll
        for (int r = 0; r < MAX_ROWS; ++r) {
            if (r >= cur_rows) break;
            exl3_wide_nt8_reduce_row(acc0[r], acc1[r], sh_red, sh_out);
            if ((threadIdx.x >> 5) == 0) {
                const int lane = threadIdx.x & 31;
                es_half4 outv = exl3_wide_nt8_svh_warp0(sh_out, svh, n0, lane);
                store_qkv_row(row_base + r, outv, lane);
            }
            if (r + 1 < cur_rows) __syncthreads();
        }
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int cb, int MAX_ROWS>
__global__ __launch_bounds__(256, 1)
void exl3_gemv_fast_wide_qkv_deinterleave_mr_dyn_kernel(
    const half* __restrict__ X,
    const uint32_t* __restrict__ q_trellis, const half* __restrict__ q_suh, const half* __restrict__ q_svh,
    half* __restrict__ q_out, half* __restrict__ gate_out, int32_t q_n, int32_t q_bpw, int32_t head_dim,
    const uint32_t* __restrict__ k_trellis, const half* __restrict__ k_suh, const half* __restrict__ k_svh,
    half* __restrict__ k_out, int32_t k_n, int32_t k_bpw,
    const uint32_t* __restrict__ v_trellis, const half* __restrict__ v_suh, const half* __restrict__ v_svh,
    half* __restrict__ v_out, int32_t v_n, int32_t v_bpw,
    int32_t rows, int32_t k_dim,
    float* __restrict__ splitk_partials = nullptr,
    int32_t* __restrict__ splitk_done = nullptr)
{
    __shared__ half2 sh_x[MAX_ROWS][256];
    __shared__ float sh_red[8][128];
    __shared__ float sh_out[128];
    __shared__ uint32_t sh_tile[8][64];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

    const int blocks_q = q_n >> 7;
    const int blocks_k = k_n >> 7;
    const int bx = (int)blockIdx.x;
    const int row_base = (splitk_partials != nullptr) ? 0 : ((int)blockIdx.y * MAX_ROWS);
    const int cur_rows = (rows - row_base < MAX_ROWS) ? (rows - row_base) : MAX_ROWS;
    if (cur_rows <= 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }

    int32_t k_start = 0, k_end = k_dim;
    if (splitk_partials != nullptr) {
        const int sk = (int)blockIdx.y;
        const int num_sk = (int)gridDim.y;
        const int total_h128 = k_dim >> 7;
        const int h128_per_sk = (total_h128 + num_sk - 1) / num_sk;
        k_start = (sk * h128_per_sk) << 7;
        k_end = ((sk + 1) * h128_per_sk) << 7;
        if (k_end > k_dim) k_end = k_dim;
    }

    const half* X_base = X + (size_t)row_base * k_dim;
    int mode = 0;
    int blk = bx;
    const uint32_t* B32 = q_trellis;
    const half* suh = q_suh;
    const half* svh = q_svh;
    int32_t n_dim = q_n;
    int32_t bpw = q_bpw;
    if (bx >= blocks_q + blocks_k) {
        mode = 2;
        blk = bx - (blocks_q + blocks_k);
        B32 = v_trellis; suh = v_suh; svh = v_svh; n_dim = v_n; bpw = v_bpw;
    } else if (bx >= blocks_q) {
        mode = 1;
        blk = bx - blocks_q;
        B32 = k_trellis; suh = k_suh; svh = k_svh; n_dim = k_n; bpw = k_bpw;
    }

    const int nt_base = blk * 8;
    float acc0[MAX_ROWS][8], acc1[MAX_ROWS][8];
    switch (bpw) {
        case 3: exl3_wide_nt8_compute_mr<3, cb, MAX_ROWS>(X_base, B32, suh, cur_rows, k_dim, n_dim, nt_base, sh_x, &sh_tile[0][0], acc0, acc1, k_start, k_end); break;
        case 4: exl3_wide_nt8_compute_mr<4, cb, MAX_ROWS>(X_base, B32, suh, cur_rows, k_dim, n_dim, nt_base, sh_x, &sh_tile[0][0], acc0, acc1, k_start, k_end); break;
        case 5: exl3_wide_nt8_compute_mr<5, cb, MAX_ROWS>(X_base, B32, suh, cur_rows, k_dim, n_dim, nt_base, sh_x, &sh_tile[0][0], acc0, acc1, k_start, k_end); break;
        case 6: exl3_wide_nt8_compute_mr<6, cb, MAX_ROWS>(X_base, B32, suh, cur_rows, k_dim, n_dim, nt_base, sh_x, &sh_tile[0][0], acc0, acc1, k_start, k_end); break;
        default: exl3_wide_nt8_compute_mr<8, cb, MAX_ROWS>(X_base, B32, suh, cur_rows, k_dim, n_dim, nt_base, sh_x, &sh_tile[0][0], acc0, acc1, k_start, k_end); break;
    }

    const int n0 = nt_base * 16;
    auto store_qkv_row = [&](int row, es_half4 outv, int lane) {
        if (mode == 0) {
            const int32_t half_qn = q_n >> 1;
            half* q_row = q_out + (size_t)row * half_qn;
            half* g_row = gate_out + (size_t)row * half_qn;
            if ((head_dim & 127) == 0) {
                const int chunk_idx = n0 / head_dim;
                const int h = chunk_idx >> 1;
                const int in_off = n0 - chunk_idx * head_dim;
                half* dst = ((chunk_idx & 1) ? g_row : q_row) + (size_t)h * head_dim + in_off;
                es_store_128_half_warp(dst, outv, lane);
            } else {
                const int col = n0 + lane * 4;
                const int chunk_idx = col / head_dim;
                const int h = chunk_idx >> 1;
                const int in_off = col - chunk_idx * head_dim;
                half* dst = ((chunk_idx & 1) ? g_row : q_row) + (size_t)h * head_dim + in_off;
                store_half4_safe(dst, outv);
            }
        } else if (mode == 1) {
            es_store_128_half_warp(k_out + (size_t)row * k_n + n0, outv, lane);
        } else {
            es_store_128_half_warp(v_out + (size_t)row * v_n + n0, outv, lane);
        }
    };

    if (splitk_partials != nullptr) {
        const int sk = (int)blockIdx.y;
        const int num_sk = (int)gridDim.y;
        const size_t total_n = (size_t)q_n + (size_t)k_n + (size_t)v_n;
        const size_t col_base = (size_t)bx * 128;
        #pragma unroll
        for (int r = 0; r < MAX_ROWS; ++r) {
            if (r >= cur_rows) break;
            exl3_wide_nt8_reduce_row(acc0[r], acc1[r], sh_red, sh_out);
            if ((threadIdx.x >> 5) == 0) {
                const int lane = threadIdx.x & 31;
                const int c = lane * 4;
                reinterpret_cast<float4*>(
                    splitk_partials + ((size_t)sk * (size_t)cur_rows + (size_t)r) * total_n + col_base)[lane] =
                    make_float4(sh_out[c + 0], sh_out[c + 1], sh_out[c + 2], sh_out[c + 3]);
            }
            if (r + 1 < cur_rows) __syncthreads();
        }
        if ((threadIdx.x >> 5) == 0 && splitk_done != nullptr) {
            const int lane = threadIdx.x & 31;
            __threadfence();
            __syncwarp();
            int arrived = 0;
            if (lane == 0) {
                arrived = atomicAdd(&splitk_done[bx], 1);
            }
            const bool is_last = (__shfl_sync(0xffffffffu, arrived, 0) == num_sk - 1);
            if (is_last) {
                #pragma unroll
                for (int r = 0; r < MAX_ROWS; ++r) {
                    if (r >= cur_rows) break;
                    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                    for (int s = 0; s < num_sk; ++s) {
                        float4 part = __ldcg(
                            reinterpret_cast<const float4*>(
                                splitk_partials + ((size_t)s * (size_t)cur_rows + (size_t)r) * total_n + col_base) + lane);
                        v0 += part.x;
                        v1 += part.y;
                        v2 += part.z;
                        v3 += part.w;
                    }
                    es_half4 outv = exl3_wide_svh_f4_warp0(v0, v1, v2, v3, svh, n0, lane);
                    store_qkv_row(row_base + r, outv, lane);
                }
                __syncwarp();
                if (lane == 0) {
                    atomicExch(&splitk_done[bx], 0);
                }
                __threadfence();
            }
        }
    } else {
        #pragma unroll
        for (int r = 0; r < MAX_ROWS; ++r) {
            if (r >= cur_rows) break;
            exl3_wide_nt8_reduce_row(acc0[r], acc1[r], sh_red, sh_out);
            if ((threadIdx.x >> 5) == 0) {
                const int lane = threadIdx.x & 31;
                es_half4 outv = exl3_wide_nt8_svh_warp0(sh_out, svh, n0, lane);
                store_qkv_row(row_base + r, outv, lane);
            }
            if (r + 1 < cur_rows) __syncthreads();
        }
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int cb>
static cudaError_t launch_exl3_wide_qkv_deinterleave_cb(
    cudaStream_t stream,
    const half* X,
    const uint32_t* q_trellis, const half* q_suh, const half* q_svh,
    half* q_out, half* gate_out, int32_t q_n, int32_t q_bpw, int32_t head_dim,
    const uint32_t* k_trellis, const half* k_suh, const half* k_svh,
    half* k_out, int32_t k_n, int32_t k_bpw,
    const uint32_t* v_trellis, const half* v_suh, const half* v_svh,
    half* v_out, int32_t v_n, int32_t v_bpw,
    int32_t rows, int32_t k_dim)
{
    const unsigned blocks_x = (unsigned)((q_n >> 7) + (k_n >> 7) + (v_n >> 7));
    const half* fast_x = X;
    const half* fast_q_suh = q_suh;
    const half* fast_k_suh = k_suh;
    const half* fast_v_suh = v_suh;
    if (q_suh != nullptr && q_suh == k_suh && q_suh == v_suh &&
        (rows > 1 || blocks_x > 256) &&
        (size_t)rows * (size_t)k_dim <= es_internal::HAD_X_SCRATCH_CAP) {
        half* d_had_x = es_internal::get_had_x_scratch();
        if (d_had_x) {
            constexpr float r_scale = 0.088388347648f;
            cudaError_t herr = es_internal::es_exl3_launch_had128(
                true, false, false, true,
                X, d_had_x, q_suh, r_scale, rows, k_dim, stream);
            if (herr != cudaSuccess) return herr;
            fast_x = d_had_x;
            fast_q_suh = nullptr;
            fast_k_suh = nullptr;
            fast_v_suh = nullptr;
        }
    }
    if (rows == 1) {
        const size_t total_n = (size_t)q_n + (size_t)k_n + (size_t)v_n;
        const int sm = get_qkv_sm_count();
        const int occ = (q_bpw == k_bpw && q_bpw == v_bpw && q_bpw <= 4 && !(q_bpw == 3 && cb == 2)) ? 3 : 2;
        const int wave_ctas = sm * occ;
        const int total_h128 = k_dim >> 7;
        int qkv_split_k = 1;
        if (blocks_x > 0 && blocks_x <= (unsigned)es_internal::EXL3_SPLITK_DONE_CAP &&
            k_dim >= 1024 && (k_dim & 127) == 0 && (int)blocks_x < wave_ctas) {
            int max_sk = wave_ctas / (int)blocks_x;
            const int h_cap = total_h128 / 2;
            const int buf_sk = (int)(es_internal::EXL3_SPLITK_BUF_CAP / total_n);
            if (max_sk > h_cap) max_sk = h_cap;
            if (max_sk > buf_sk) max_sk = buf_sk;
            if (max_sk > 16) max_sk = 16;
            if (max_sk > 1) {
                const int h_per_sk = (total_h128 + max_sk - 1) / max_sk;
                qkv_split_k = (total_h128 + h_per_sk - 1) / h_per_sk;
            }
        }
        if (qkv_split_k > 1 &&
            (size_t)qkv_split_k * total_n <= es_internal::EXL3_SPLITK_BUF_CAP) {
            float* d_sk_buf = es_internal::get_exl3_splitk_buf();
            int32_t* d_sk_done = es_internal::get_exl3_splitk_done();
            if (d_sk_buf && d_sk_done) {
                dim3 sk_grid(blocks_x, (unsigned)qkv_split_k, 1);
                if (q_bpw == k_bpw && q_bpw == v_bpw) {
                    switch (q_bpw) {
                        case 3: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_same_kernel<3, cb>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, k_dim, d_sk_buf, d_sk_done);
                        case 4: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_same_kernel<4, cb>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, k_dim, d_sk_buf, d_sk_done);
                        case 5: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_same_kernel<5, cb>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, k_dim, d_sk_buf, d_sk_done);
                        case 6: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_same_kernel<6, cb>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, k_dim, d_sk_buf, d_sk_done);
                        case 8: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_same_kernel<8, cb>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, k_dim, d_sk_buf, d_sk_done);
                        default: return cudaErrorInvalidValue;
                    }
                }
                return es_internal::launch_kernel_pdl(
                    exl3_gemv_fast_wide_qkv_deinterleave_dyn_kernel<cb>, sk_grid, dim3(256, 1, 1), 0, stream,
                    fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, q_bpw, head_dim,
                    k_trellis, fast_k_suh, k_svh, k_out, k_n, k_bpw,
                    v_trellis, fast_v_suh, v_svh, v_out, v_n, v_bpw, k_dim, d_sk_buf, d_sk_done);
            }
        }
        dim3 grid(blocks_x, 1, 1);
        float* no_sk = nullptr;
        int32_t* no_done = nullptr;
        if (q_bpw == k_bpw && q_bpw == v_bpw) {
            switch (q_bpw) {
                case 3: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_same_kernel<3, cb>, grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, k_dim, no_sk, no_done);
                case 4: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_same_kernel<4, cb>, grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, k_dim, no_sk, no_done);
                case 5: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_same_kernel<5, cb>, grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, k_dim, no_sk, no_done);
                case 6: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_same_kernel<6, cb>, grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, k_dim, no_sk, no_done);
                case 8: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_same_kernel<8, cb>, grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, k_dim, no_sk, no_done);
                default: return cudaErrorInvalidValue;
            }
        }
        return es_internal::launch_kernel_pdl(
            exl3_gemv_fast_wide_qkv_deinterleave_dyn_kernel<cb>, grid, dim3(256, 1, 1), 0, stream,
            fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, q_bpw, head_dim,
            k_trellis, fast_k_suh, k_svh, k_out, k_n, k_bpw,
            v_trellis, fast_v_suh, v_svh, v_out, v_n, v_bpw, k_dim, no_sk, no_done);
    }
    if (rows <= 4) {
        const size_t total_n = (size_t)q_n + (size_t)k_n + (size_t)v_n;
        const int sm = get_qkv_sm_count();
        const int wave_ctas = sm * 2;
        const int total_h128 = k_dim >> 7;
        int mr_split_k = 1;
        if (blocks_x > 0 && blocks_x <= (unsigned)QKV_MR_SPLITK_DONE_CAP &&
            k_dim >= 1024 && (k_dim & 127) == 0 && (int)blocks_x < wave_ctas) {
            int max_sk = wave_ctas / (int)blocks_x;
            const int h_cap = total_h128 / 2;
            const int buf_sk = (int)(QKV_MR_SPLITK_BUF_CAP / ((size_t)rows * total_n));
            if (max_sk > h_cap) max_sk = h_cap;
            if (max_sk > buf_sk) max_sk = buf_sk;
            if (max_sk > QKV_MR_SPLITK_MAX) max_sk = QKV_MR_SPLITK_MAX;
            if (max_sk > 1) {
                const int h_per_sk = (total_h128 + max_sk - 1) / max_sk;
                mr_split_k = (total_h128 + h_per_sk - 1) / h_per_sk;
            }
        }
        float* d_mr_buf = nullptr;
        int32_t* d_mr_done = nullptr;
        if (mr_split_k > 1 &&
            (size_t)mr_split_k * (size_t)rows * total_n <= QKV_MR_SPLITK_BUF_CAP &&
            cudaGetSymbolAddress((void**)&d_mr_buf, g_qkv_mr_splitk_buf) == cudaSuccess &&
            cudaGetSymbolAddress((void**)&d_mr_done, g_qkv_mr_splitk_done) == cudaSuccess &&
            d_mr_buf && d_mr_done) {
            dim3 sk_grid(blocks_x, (unsigned)mr_split_k, 1);
            if (q_bpw == k_bpw && q_bpw == v_bpw) {
                switch (q_bpw) {
                    case 3: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_mr_same_kernel<3, cb, 4>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_mr_buf, d_mr_done);
                    case 4: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_mr_same_kernel<4, cb, 4>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_mr_buf, d_mr_done);
                    case 5: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_mr_same_kernel<5, cb, 4>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_mr_buf, d_mr_done);
                    case 6: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_mr_same_kernel<6, cb, 4>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_mr_buf, d_mr_done);
                    case 8: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_mr_same_kernel<8, cb, 4>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_mr_buf, d_mr_done);
                    default: return cudaErrorInvalidValue;
                }
            }
            return es_internal::launch_kernel_pdl(
                exl3_gemv_fast_wide_qkv_deinterleave_mr_dyn_kernel<cb, 4>, sk_grid, dim3(256, 1, 1), 0, stream,
                fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, q_bpw, head_dim,
                k_trellis, fast_k_suh, k_svh, k_out, k_n, k_bpw,
                v_trellis, fast_v_suh, v_svh, v_out, v_n, v_bpw, rows, k_dim, d_mr_buf, d_mr_done);
        }
        dim3 grid(blocks_x, 1, 1);
        float* no_sk = nullptr;
        int32_t* no_done = nullptr;
        if (q_bpw == k_bpw && q_bpw == v_bpw) {
            switch (q_bpw) {
                case 3: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_mr_same_kernel<3, cb, 4>, grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, no_sk, no_done);
                case 4: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_mr_same_kernel<4, cb, 4>, grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, no_sk, no_done);
                case 5: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_mr_same_kernel<5, cb, 4>, grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, no_sk, no_done);
                case 6: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_mr_same_kernel<6, cb, 4>, grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, no_sk, no_done);
                case 8: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_mr_same_kernel<8, cb, 4>, grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, no_sk, no_done);
                default: return cudaErrorInvalidValue;
            }
        }
        return es_internal::launch_kernel_pdl(
            exl3_gemv_fast_wide_qkv_deinterleave_mr_dyn_kernel<cb, 4>, grid, dim3(256, 1, 1), 0, stream,
            fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, q_bpw, head_dim,
            k_trellis, fast_k_suh, k_svh, k_out, k_n, k_bpw,
            v_trellis, fast_v_suh, v_svh, v_out, v_n, v_bpw, rows, k_dim, no_sk, no_done);
    }
    if (rows <= 8) {
        const size_t total_n = (size_t)q_n + (size_t)k_n + (size_t)v_n;
        const int sm = get_qkv_sm_count();
        const int mr_split_k = (sm >= 160 && blocks_x <= 64 && k_dim >= 1536) ? 3 : 2;
        float* d_mr_buf = nullptr;
        int32_t* d_mr_done = nullptr;
        if (blocks_x <= 128 && blocks_x <= (unsigned)QKV_MR_SPLITK_DONE_CAP &&
            k_dim >= 1024 && (k_dim & 127) == 0 &&
            (size_t)mr_split_k * (size_t)rows * total_n <= QKV_MR_SPLITK_BUF_CAP &&
            cudaGetSymbolAddress((void**)&d_mr_buf, g_qkv_mr_splitk_buf) == cudaSuccess &&
            cudaGetSymbolAddress((void**)&d_mr_done, g_qkv_mr_splitk_done) == cudaSuccess &&
            d_mr_buf && d_mr_done) {
            dim3 sk_grid(blocks_x, (unsigned)mr_split_k, 1);
            if (q_bpw == k_bpw && q_bpw == v_bpw) {
                switch (q_bpw) {
                    case 3: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_mr_same_kernel<3, cb, 8>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_mr_buf, d_mr_done);
                    case 4: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_mr_same_kernel<4, cb, 8>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_mr_buf, d_mr_done);
                    case 5: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_mr_same_kernel<5, cb, 8>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_mr_buf, d_mr_done);
                    case 6: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_mr_same_kernel<6, cb, 8>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_mr_buf, d_mr_done);
                    case 8: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_mr_same_kernel<8, cb, 8>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_mr_buf, d_mr_done);
                    default: return cudaErrorInvalidValue;
                }
            }
            return es_internal::launch_kernel_pdl(
                exl3_gemv_fast_wide_qkv_deinterleave_mr_dyn_kernel<cb, 8>, sk_grid, dim3(256, 1, 1), 0, stream,
                fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, q_bpw, head_dim,
                k_trellis, fast_k_suh, k_svh, k_out, k_n, k_bpw,
                v_trellis, fast_v_suh, v_svh, v_out, v_n, v_bpw, rows, k_dim, d_mr_buf, d_mr_done);
        }
    }
    dim3 grid(blocks_x, (unsigned)((rows + 7) / 8), 1);
    float* no_sk8 = nullptr;
    int32_t* no_done8 = nullptr;
    if (q_bpw == k_bpw && q_bpw == v_bpw) {
        switch (q_bpw) {
            case 3: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_mr_same_kernel<3, cb, 8>, grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, no_sk8, no_done8);
            case 4: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_mr_same_kernel<4, cb, 8>, grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, no_sk8, no_done8);
            case 5: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_mr_same_kernel<5, cb, 8>, grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, no_sk8, no_done8);
            case 6: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_mr_same_kernel<6, cb, 8>, grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, no_sk8, no_done8);
            case 8: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_mr_same_kernel<8, cb, 8>, grid, dim3(256, 1, 1), 0, stream, fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, no_sk8, no_done8);
            default: return cudaErrorInvalidValue;
        }
    }
    return es_internal::launch_kernel_pdl(
        exl3_gemv_fast_wide_qkv_deinterleave_mr_dyn_kernel<cb, 8>, grid, dim3(256, 1, 1), 0, stream,
        fast_x, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, q_bpw, head_dim,
        k_trellis, fast_k_suh, k_svh, k_out, k_n, k_bpw,
        v_trellis, fast_v_suh, v_svh, v_out, v_n, v_bpw, rows, k_dim, no_sk8, no_done8);
}

__global__ __launch_bounds__(256)
void deinterleave_q_gate_f16_kernel(
    const half* __restrict__ qg_in,
    half* __restrict__ q_out,
    half* __restrict__ gate_out,
    int32_t rows,
    int32_t q_n,
    int32_t head_dim)
{
    const size_t total = (size_t)rows * (size_t)q_n;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int32_t row = (int32_t)(idx / (size_t)q_n);
    const int32_t col = (int32_t)(idx - (size_t)row * (size_t)q_n);
    const int32_t half_qn = q_n >> 1;
    const int32_t chunk_idx = col / head_dim;
    const int32_t h = chunk_idx >> 1;
    const int32_t in_off = col - chunk_idx * head_dim;
    half* dst = (chunk_idx & 1) ? gate_out : q_out;
    dst[(size_t)row * half_qn + (size_t)h * head_dim + in_off] = qg_in[idx];
}

}  // namespace

extern "C" {

es_status_t es_gemv_exl3_had_qkv_deinterleave(
    const void* x_f16,
    const void* q_trellis, const void* q_suh, const void* q_svh,
    void* q_out_f16, void* gate_out_f16, int32_t q_n, int32_t q_bpw, int32_t head_dim,
    const void* k_trellis, const void* k_suh, const void* k_svh,
    void* k_out_f16, int32_t k_n, int32_t k_bpw,
    const void* v_trellis, const void* v_suh, const void* v_svh,
    void* v_out_f16, int32_t v_n, int32_t v_bpw,
    int32_t rows, int32_t k, int32_t cb, es_stream_t stream)
{
    if (!x_f16 || !q_trellis || !q_out_f16 || !gate_out_f16 ||
        !k_trellis || !k_out_f16 || !v_trellis || !v_out_f16 ||
        k <= 0 || q_n <= 0 || k_n <= 0 || v_n <= 0 || head_dim <= 0 ||
        (k & 15) != 0 || (q_n & 15) != 0 || (k_n & 15) != 0 || (v_n & 15) != 0 ||
        (q_n % (2 * head_dim)) != 0 ||
        q_bpw < 1 || q_bpw > 8 || k_bpw < 1 || k_bpw > 8 || v_bpw < 1 || v_bpw > 8 ||
        cb < 0 || cb > 2) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;

    cudaStream_t cu_stream = (cudaStream_t)stream;
    auto bpw_wide_ok = [](int32_t b) { return b == 3 || b == 4 || b == 5 || b == 6 || b == 8; };
    if (rows <= 16 && (k & 127) == 0 && (q_n & 127) == 0 && (k_n & 127) == 0 && (v_n & 127) == 0 &&
        (head_dim & 3) == 0 && bpw_wide_ok(q_bpw) && bpw_wide_ok(k_bpw) && bpw_wide_ok(v_bpw)) {
        cudaError_t err = cudaSuccess;
        switch (cb) {
            case 0: err = launch_exl3_wide_qkv_deinterleave_cb<0>(cu_stream, (const half*)x_f16, (const uint32_t*)q_trellis, (const half*)q_suh, (const half*)q_svh, (half*)q_out_f16, (half*)gate_out_f16, q_n, q_bpw, head_dim, (const uint32_t*)k_trellis, (const half*)k_suh, (const half*)k_svh, (half*)k_out_f16, k_n, k_bpw, (const uint32_t*)v_trellis, (const half*)v_suh, (const half*)v_svh, (half*)v_out_f16, v_n, v_bpw, rows, k); break;
            case 1: err = launch_exl3_wide_qkv_deinterleave_cb<1>(cu_stream, (const half*)x_f16, (const uint32_t*)q_trellis, (const half*)q_suh, (const half*)q_svh, (half*)q_out_f16, (half*)gate_out_f16, q_n, q_bpw, head_dim, (const uint32_t*)k_trellis, (const half*)k_suh, (const half*)k_svh, (half*)k_out_f16, k_n, k_bpw, (const uint32_t*)v_trellis, (const half*)v_suh, (const half*)v_svh, (half*)v_out_f16, v_n, v_bpw, rows, k); break;
            case 2: err = launch_exl3_wide_qkv_deinterleave_cb<2>(cu_stream, (const half*)x_f16, (const uint32_t*)q_trellis, (const half*)q_suh, (const half*)q_svh, (half*)q_out_f16, (half*)gate_out_f16, q_n, q_bpw, head_dim, (const uint32_t*)k_trellis, (const half*)k_suh, (const half*)k_svh, (half*)k_out_f16, k_n, k_bpw, (const uint32_t*)v_trellis, (const half*)v_suh, (const half*)v_svh, (half*)v_out_f16, v_n, v_bpw, rows, k); break;
            default: return ES_ERR_INVALID_ARG;
        }
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    void* work_x = nullptr;
    if (q_suh || k_suh || v_suh) {
        if ((size_t)rows * (size_t)k <= es_internal::HAD_X_SCRATCH_CAP) {
            half* d_had = es_internal::get_had_x_scratch();
            if (!d_had) return ES_ERR_CUDA;
            work_x = d_had;
        } else {
            work_x = es_internal::get_aux_f16_scratch(0, (size_t)rows * (size_t)k * sizeof(half), cu_stream);
            if (!work_x) return ES_ERR_CUDA;
        }
    }
    half* qg_tmp = es_internal::get_aux_f16_scratch(1, (size_t)rows * (size_t)q_n * sizeof(half), cu_stream);
    if (!qg_tmp) return ES_ERR_CUDA;

    es_status_t st = es_gemv_exl3_had(x_f16, q_trellis, q_suh, q_svh, work_x, qg_tmp, rows, k, q_n, q_bpw, cb, stream);
    if (st != ES_OK) return st;
    size_t total_q = (size_t)rows * (size_t)q_n;
    deinterleave_q_gate_f16_kernel<<<(unsigned)((total_q + 255) / 256), 256, 0, cu_stream>>>(
        qg_tmp, (half*)q_out_f16, (half*)gate_out_f16, rows, q_n, head_dim);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    st = es_gemv_exl3_had(x_f16, k_trellis, k_suh, k_svh, work_x, k_out_f16, rows, k, k_n, k_bpw, cb, stream);
    if (st != ES_OK) return st;
    return es_gemv_exl3_had(x_f16, v_trellis, v_suh, v_svh, work_x, v_out_f16, rows, k, v_n, v_bpw, cb, stream);
}

}  // extern "C"
