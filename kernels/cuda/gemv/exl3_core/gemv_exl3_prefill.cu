#include "gemv_exl3_prefill_common.cuh"

using gemv_prefill_internal::exl3_row_absmax_f16;

namespace {


template <int bits, int cb>
__global__ __launch_bounds__(128)
void exl3_trellis_matmul_kernel(
    const half* __restrict__ A,
    const uint32_t* __restrict__ B32,
    half* __restrict__ Y,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    const int32_t* __restrict__ d_row_exp = nullptr)
{
    constexpr int NT_PER_BLK = 4;
    constexpr int TILE_U32 = 8 * bits;

    int warp_id = threadIdx.x >> 5;
    int lane_id = threadIdx.x & 31;
    int nt = blockIdx.x * NT_PER_BLK + warp_id;
    int row_base = blockIdx.y * 16;
    int ktiles = k_dim >> 4;
    int ntiles = n_dim >> 4;
    bool nt_valid = (nt < ntiles);

    __shared__ uint32_t sh_tile[NT_PER_BLK][68]; // +4 pad (16B aligned) avoids bank conflicts
    __shared__ uint32_t sh_a[16][12];

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

    const uint32_t* A2 = reinterpret_cast<const uint32_t*>(A);
    const int k_half2 = k_dim >> 1;

    const int a_r = threadIdx.x >> 3;
    const int a_c2 = threadIdx.x & 7;
    const int gr = row_base + a_r;
    const bool valid_a_r = (gr < rows);

    const int lr0 = lane_id >> 2;
    const int lr1 = lr0 + 8;
    const int k_lane = lane_id & 3;

    const uint32_t* a_ptr = valid_a_r ? (A2 + (size_t)gr * k_half2 + a_c2) : nullptr;
    const size_t b_k_stride = (size_t)ntiles * TILE_U32;
    const uint32_t* tp = nt_valid ? (B32 + (size_t)nt * TILE_U32) : nullptr;
    uint32_t* sh_tile_w = sh_tile[warp_id];

    for (int kt = 0; kt < ktiles; ++kt) {
        if (valid_a_r) {
            sh_a[a_r][a_c2] = *a_ptr;
            a_ptr += 8;
        } else {
            sh_a[a_r][a_c2] = 0u;
        }
        __syncthreads();

        if (nt_valid) {
            if constexpr (TILE_U32 <= 32) {
                if (lane_id < TILE_U32) {
                    sh_tile_w[lane_id] = __ldcs(tp + lane_id);
                }
            } else {
                sh_tile_w[lane_id] = __ldcs(tp + lane_id);
                if (lane_id + 32 < TILE_U32) {
                    sh_tile_w[lane_id + 32] = __ldcs(tp + lane_id + 32);
                }
            }
            tp += b_k_stride;
            __syncwarp();

            const uint32_t a_reg0 = sh_a[lr0][k_lane];
            const uint32_t a_reg1 = sh_a[lr1][k_lane];
            const uint32_t a_reg2 = sh_a[lr0][k_lane + 4];
            const uint32_t a_reg3 = sh_a[lr1][k_lane + 4];

            half2 f0[2], f1[2];
            es_dq_dispatch<bits, cb>(sh_tile_w, lane_id << 3, f0, f1);
            __syncwarp();

            const uint32_t b00 = (uint32_t)__half_as_ushort(__low2half(f0[0])) |
                                 ((uint32_t)__half_as_ushort(__high2half(f0[0])) << 16);
            const uint32_t b01 = (uint32_t)__half_as_ushort(__low2half(f0[1])) |
                                 ((uint32_t)__half_as_ushort(__high2half(f0[1])) << 16);
            const uint32_t b10 = (uint32_t)__half_as_ushort(__low2half(f1[0])) |
                                 ((uint32_t)__half_as_ushort(__high2half(f1[0])) << 16);
            const uint32_t b11 = (uint32_t)__half_as_ushort(__low2half(f1[1])) |
                                 ((uint32_t)__half_as_ushort(__high2half(f1[1])) << 16);

            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(c00), "+f"(c01), "+f"(c02), "+f"(c03)
                : "r"(a_reg0), "r"(a_reg1), "r"(a_reg2), "r"(a_reg3),
                  "r"(b00), "r"(b01)
            );
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(c10), "+f"(c11), "+f"(c12), "+f"(c13)
                : "r"(a_reg0), "r"(a_reg1), "r"(a_reg2), "r"(a_reg3),
                  "r"(b10), "r"(b11)
            );
        }
        __syncthreads();
    }

    if (nt_valid) {
        half2* Y2 = reinterpret_cast<half2*>(Y);
        const int n_half2 = n_dim >> 1;
        const int n_off = nt * 8 + k_lane;
        const int r0 = row_base + lr0;
        const int r1 = row_base + lr1;
        if (r0 < rows) {
            if (d_row_exp != nullptr) {
                const int32_t e0 = d_row_exp[r0];
                if (e0 > 0) {
                    const float s0 = ldexpf(1.0f, e0);
                    c00 *= s0;
                    c01 *= s0;
                    c10 *= s0;
                    c11 *= s0;
                }
            }
            half2* y_r0 = Y2 + (size_t)r0 * n_half2 + n_off;
            y_r0[0] = __floats2half2_rn(c00, c01);
            y_r0[4] = __floats2half2_rn(c10, c11);
        }
        if (r1 < rows) {
            if (d_row_exp != nullptr) {
                const int32_t e1 = d_row_exp[r1];
                if (e1 > 0) {
                    const float s1 = ldexpf(1.0f, e1);
                    c02 *= s1;
                    c03 *= s1;
                    c12 *= s1;
                    c13 *= s1;
                }
            }
            half2* y_r1 = Y2 + (size_t)r1 * n_half2 + n_off;
            y_r1[0] = __floats2half2_rn(c02, c03);
            y_r1[4] = __floats2half2_rn(c12, c13);
        }
    }
}

template <int bits>
static cudaError_t launch_exl3_trellis_cb(
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* A, const uint32_t* B32, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb,
    const int32_t* d_row_exp = nullptr)
{
    switch (cb) {
        case 0:
            exl3_trellis_matmul_kernel<bits, 0><<<grid, block, 0, stream>>>(A, B32, Y, rows, k_dim, n_dim, d_row_exp);
            return cudaGetLastError();
        case 1:
            exl3_trellis_matmul_kernel<bits, 1><<<grid, block, 0, stream>>>(A, B32, Y, rows, k_dim, n_dim, d_row_exp);
            return cudaGetLastError();
        case 2:
            exl3_trellis_matmul_kernel<bits, 2><<<grid, block, 0, stream>>>(A, B32, Y, rows, k_dim, n_dim, d_row_exp);
            return cudaGetLastError();
        default:
            return cudaErrorInvalidValue;
    }
}

// Reconstruct EXL3 trellis weights [K/16, N/16, TILE_U32] into row-major FP16 W_f16[K, N].
// Each CTA processes 4 contiguous N-tiles (64 columns) x 1 K-tile (16 rows) and writes
// 128-byte coalesced uint4 lines across N.
template <int bits, int cb>
__global__ __launch_bounds__(128)
void exl3_reconstruct_f16_kernel(
    const uint32_t* __restrict__ B32,
    half* __restrict__ W_f16,
    int32_t n_dim,
    int32_t nt_off = 0,
    int32_t n_dim_out = 0)
{
    constexpr int NT_PER_BLK = 4;
    constexpr int TILE_U32 = 8 * bits;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt_base = blockIdx.x * NT_PER_BLK;
    const int nt_dst = nt_base + warp_id;
    const int nt_src = nt_off + nt_dst;
    const int kt = blockIdx.y;
    const int ntiles_src = n_dim >> 4;
    const int out_stride = (n_dim_out > 0) ? n_dim_out : n_dim;
    const int ntiles_out = out_stride >> 4;

    alignas(16) __shared__ half sh_w[16][72];
    [[maybe_unused]] __shared__ uint32_t sh_tile[bits > 4 ? NT_PER_BLK : 1][bits > 4 ? 64 : 1];

    if (nt_dst < ntiles_out && nt_src < ntiles_src) {
        const uint32_t* tp = B32 + ((size_t)kt * ntiles_src + nt_src) * TILE_U32;
        half2 f0[2], f1[2];
        if constexpr (bits <= 4) {
            uint32_t wl = (TILE_U32 == 32 || lane < TILE_U32) ? __ldcs(tp + lane) : 0u;
            es_dq_shfl<bits, cb>(wl, lane, f0, f1);
        } else {
            sh_tile[warp_id][lane] = __ldcs(tp + lane);
            if (lane + 32 < TILE_U32) {
                sh_tile[warp_id][lane + 32] = __ldcs(tp + lane + 32);
            }
            __syncwarp();
            es_dq_dispatch<bits, cb>(sh_tile[warp_id], lane << 3, f0, f1);
        }

        const int dn0 = lane >> 2;
        const int dn1 = dn0 + 8;
        const int kl = lane & 3;
        const int base_n = warp_id * 16;

        sh_w[2 * kl    ][base_n + dn0] = __low2half(f0[0]);
        sh_w[2 * kl + 1][base_n + dn0] = __high2half(f0[0]);
        sh_w[2 * kl + 8][base_n + dn0] = __low2half(f0[1]);
        sh_w[2 * kl + 9][base_n + dn0] = __high2half(f0[1]);
        sh_w[2 * kl    ][base_n + dn1] = __low2half(f1[0]);
        sh_w[2 * kl + 1][base_n + dn1] = __high2half(f1[0]);
        sh_w[2 * kl + 8][base_n + dn1] = __low2half(f1[1]);
        sh_w[2 * kl + 9][base_n + dn1] = __high2half(f1[1]);
    }
    __syncthreads();

    const int r = threadIdx.x >> 3;
    const int c8 = threadIdx.x & 7;
    const int nt_w = nt_base + (c8 >> 1);
    if (nt_w < ntiles_out && (nt_off + nt_w) < ntiles_src) {
        const uint4 v = *reinterpret_cast<const uint4*>(&sh_w[r][c8 * 8]);
        *reinterpret_cast<uint4*>(
            W_f16 + (size_t)(kt * 16 + r) * out_stride + (size_t)nt_base * 16 + c8 * 8) = v;
    }
}

template <int bits>
static cudaError_t launch_exl3_reconstruct_cb(
    dim3 grid, dim3 block, cudaStream_t stream,
    const uint32_t* B32, half* W_f16, int32_t n_dim, int32_t cb,
    int32_t nt_off = 0, int32_t n_dim_out = 0)
{
    switch (cb) {
        case 0:
            exl3_reconstruct_f16_kernel<bits, 0><<<grid, block, 0, stream>>>(B32, W_f16, n_dim, nt_off, n_dim_out);
            return cudaGetLastError();
        case 1:
            exl3_reconstruct_f16_kernel<bits, 1><<<grid, block, 0, stream>>>(B32, W_f16, n_dim, nt_off, n_dim_out);
            return cudaGetLastError();
        case 2:
            exl3_reconstruct_f16_kernel<bits, 2><<<grid, block, 0, stream>>>(B32, W_f16, n_dim, nt_off, n_dim_out);
            return cudaGetLastError();
        default:
            return cudaErrorInvalidValue;
    }
}

static cudaError_t launch_exl3_reconstruct_bits(
    dim3 grid, dim3 block, cudaStream_t stream,
    const uint32_t* B32, half* W_f16, int32_t n_dim, int32_t bits, int32_t cb,
    int32_t nt_off = 0, int32_t n_dim_out = 0)
{
    switch (bits) {
        case 1: return launch_exl3_reconstruct_cb<1>(grid, block, stream, B32, W_f16, n_dim, cb, nt_off, n_dim_out);
        case 2: return launch_exl3_reconstruct_cb<2>(grid, block, stream, B32, W_f16, n_dim, cb, nt_off, n_dim_out);
        case 3: return launch_exl3_reconstruct_cb<3>(grid, block, stream, B32, W_f16, n_dim, cb, nt_off, n_dim_out);
        case 4: return launch_exl3_reconstruct_cb<4>(grid, block, stream, B32, W_f16, n_dim, cb, nt_off, n_dim_out);
        case 5: return launch_exl3_reconstruct_cb<5>(grid, block, stream, B32, W_f16, n_dim, cb, nt_off, n_dim_out);
        case 6: return launch_exl3_reconstruct_cb<6>(grid, block, stream, B32, W_f16, n_dim, cb, nt_off, n_dim_out);
        case 7: return launch_exl3_reconstruct_cb<7>(grid, block, stream, B32, W_f16, n_dim, cb, nt_off, n_dim_out);
        case 8: return launch_exl3_reconstruct_cb<8>(grid, block, stream, B32, W_f16, n_dim, cb, nt_off, n_dim_out);
        default: return cudaErrorInvalidValue;
    }
}

// Batched EXL3 trellis reconstruction for B experts in one launch:
// grid = ((ntiles + 3) / 4, ktiles, B), writes row-major W_f16[b, K, N].
template <int bits, int cb>
__global__ __launch_bounds__(128)
void exl3_reconstruct_f16_batch_kernel(
    const void* const* __restrict__ d_trellis_arr,
    const int32_t* __restrict__ d_batch_eids,
    half* __restrict__ W_f16_base,
    int32_t k_dim,
    int32_t n_dim)
{
    constexpr int NT_PER_BLK = 4;
    constexpr int TILE_U32 = 8 * bits;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt_base = blockIdx.x * NT_PER_BLK;
    const int nt = nt_base + warp_id;
    const int kt = blockIdx.y;
    const int b = (int)blockIdx.z;
    const int ntiles = n_dim >> 4;

    const int32_t eid = d_batch_eids[b];
    const uint32_t* B32 = (const uint32_t*)d_trellis_arr[eid];
    half* W_f16 = W_f16_base + (size_t)b * (size_t)k_dim * (size_t)n_dim;

    alignas(16) __shared__ half sh_w[16][72];
    [[maybe_unused]] __shared__ uint32_t sh_tile[bits > 4 ? NT_PER_BLK : 1][bits > 4 ? 64 : 1];

    if (nt < ntiles) {
        const uint32_t* tp = B32 + ((size_t)kt * ntiles + nt) * TILE_U32;
        half2 f0[2], f1[2];
        if constexpr (bits <= 4) {
            uint32_t wl = (TILE_U32 == 32 || lane < TILE_U32) ? __ldcs(tp + lane) : 0u;
            es_dq_shfl<bits, cb>(wl, lane, f0, f1);
        } else {
            sh_tile[warp_id][lane] = __ldcs(tp + lane);
            if (lane + 32 < TILE_U32) {
                sh_tile[warp_id][lane + 32] = __ldcs(tp + lane + 32);
            }
            __syncwarp();
            es_dq_dispatch<bits, cb>(sh_tile[warp_id], lane << 3, f0, f1);
        }

        const int dn0 = lane >> 2;
        const int dn1 = dn0 + 8;
        const int kl = lane & 3;
        const int base_n = warp_id * 16;

        sh_w[2 * kl    ][base_n + dn0] = __low2half(f0[0]);
        sh_w[2 * kl + 1][base_n + dn0] = __high2half(f0[0]);
        sh_w[2 * kl + 8][base_n + dn0] = __low2half(f0[1]);
        sh_w[2 * kl + 9][base_n + dn0] = __high2half(f0[1]);
        sh_w[2 * kl    ][base_n + dn1] = __low2half(f1[0]);
        sh_w[2 * kl + 1][base_n + dn1] = __high2half(f1[0]);
        sh_w[2 * kl + 8][base_n + dn1] = __low2half(f1[1]);
        sh_w[2 * kl + 9][base_n + dn1] = __high2half(f1[1]);
    }
    __syncthreads();

    const int r = threadIdx.x >> 3;
    const int c8 = threadIdx.x & 7;
    const int nt_w = nt_base + (c8 >> 1);
    if (nt_w < ntiles) {
        const uint4 v = *reinterpret_cast<const uint4*>(&sh_w[r][c8 * 8]);
        *reinterpret_cast<uint4*>(
            W_f16 + (size_t)(kt * 16 + r) * n_dim + (size_t)nt_base * 16 + c8 * 8) = v;
    }
}

template <int cb>
__global__ __launch_bounds__(128)
void exl3_reconstruct_f16_batch_mixed_kernel(
    const void* const* __restrict__ d_trellis_arr,
    const int32_t* __restrict__ d_batch_eids,
    const uint8_t* __restrict__ d_bpw,
    half* __restrict__ W_f16_base,
    int32_t k_dim,
    int32_t n_dim)
{
    constexpr int NT_PER_BLK = 4;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt_base = blockIdx.x * NT_PER_BLK;
    const int nt = nt_base + warp_id;
    const int kt = blockIdx.y;
    const int b = (int)blockIdx.z;
    const int ntiles = n_dim >> 4;

    const int32_t eid = d_batch_eids[b];
    const int ebits = (int)d_bpw[eid];
    const uint32_t* B32 = (const uint32_t*)d_trellis_arr[eid];
    half* W_f16 = W_f16_base + (size_t)b * (size_t)k_dim * (size_t)n_dim;

    alignas(16) __shared__ half sh_w[16][72];
    __shared__ uint32_t sh_tile[NT_PER_BLK][68]; // +4 pad (16B aligned) avoids bank conflicts

    if (nt < ntiles) {
        const int tile_u32 = 8 * ebits;
        const uint32_t* tp = B32 + ((size_t)kt * ntiles + nt) * tile_u32;
        half2 f0[2], f1[2];
        switch (ebits) {
            case 1: {
                uint32_t wl = (lane < 8) ? __ldcs(tp + lane) : 0u;
                es_dq_shfl<1, cb>(wl, lane, f0, f1);
                break;
            }
            case 2: {
                uint32_t wl = (lane < 16) ? __ldcs(tp + lane) : 0u;
                es_dq_shfl<2, cb>(wl, lane, f0, f1);
                break;
            }
            case 3: {
                uint32_t wl = (lane < 24) ? __ldcs(tp + lane) : 0u;
                es_dq_shfl<3, cb>(wl, lane, f0, f1);
                break;
            }
            case 4: {
                uint32_t wl = __ldcs(tp + lane);
                es_dq_shfl<4, cb>(wl, lane, f0, f1);
                break;
            }
            case 5: {
                uint32_t wl = __ldcs(tp + lane);
                uint32_t wh = (lane < 8) ? __ldcs(tp + 32 + lane) : 0u;
                es_dq5_shfl<cb>(wl, wh, lane, f0, f1);
                break;
            }
            case 6: {
                sh_tile[warp_id][lane] = __ldcs(tp + lane);
                if (lane + 32 < 48) sh_tile[warp_id][lane + 32] = __ldcs(tp + lane + 32);
                __syncwarp();
                es_dq_dispatch<6, cb>(sh_tile[warp_id], lane << 3, f0, f1);
                break;
            }
            case 7: {
                sh_tile[warp_id][lane] = __ldcs(tp + lane);
                if (lane + 32 < 56) sh_tile[warp_id][lane + 32] = __ldcs(tp + lane + 32);
                __syncwarp();
                es_dq_dispatch<7, cb>(sh_tile[warp_id], lane << 3, f0, f1);
                break;
            }
            default: {
                sh_tile[warp_id][lane] = __ldcs(tp + lane);
                sh_tile[warp_id][lane + 32] = __ldcs(tp + lane + 32);
                __syncwarp();
                es_dq_dispatch<8, cb>(sh_tile[warp_id], lane << 3, f0, f1);
                break;
            }
        }

        const int dn0 = lane >> 2;
        const int dn1 = dn0 + 8;
        const int kl = lane & 3;
        const int base_n = warp_id * 16;

        sh_w[2 * kl    ][base_n + dn0] = __low2half(f0[0]);
        sh_w[2 * kl + 1][base_n + dn0] = __high2half(f0[0]);
        sh_w[2 * kl + 8][base_n + dn0] = __low2half(f0[1]);
        sh_w[2 * kl + 9][base_n + dn0] = __high2half(f0[1]);
        sh_w[2 * kl    ][base_n + dn1] = __low2half(f1[0]);
        sh_w[2 * kl + 1][base_n + dn1] = __high2half(f1[0]);
        sh_w[2 * kl + 8][base_n + dn1] = __low2half(f1[1]);
        sh_w[2 * kl + 9][base_n + dn1] = __high2half(f1[1]);
    }
    __syncthreads();

    const int r = threadIdx.x >> 3;
    const int c8 = threadIdx.x & 7;
    const int nt_w = nt_base + (c8 >> 1);
    if (nt_w < ntiles) {
        const uint4 v = *reinterpret_cast<const uint4*>(&sh_w[r][c8 * 8]);
        *reinterpret_cast<uint4*>(
            W_f16 + (size_t)(kt * 16 + r) * n_dim + (size_t)nt_base * 16 + c8 * 8) = v;
    }
}

template <int cb>
static cudaError_t launch_exl3_reconstruct_batch_bits(
    dim3 grid, dim3 block, cudaStream_t stream,
    const void* const* d_trellis_arr, const int32_t* d_batch_eids,
    half* W_f16_base, int32_t k_dim, int32_t n_dim, int32_t bits,
    const uint8_t* d_bpw)
{
    if (bits == 0) {
        if (!d_bpw) return cudaErrorInvalidValue;
        exl3_reconstruct_f16_batch_mixed_kernel<cb><<<grid, block, 0, stream>>>(
            d_trellis_arr, d_batch_eids, d_bpw, W_f16_base, k_dim, n_dim);
        return cudaGetLastError();
    }
    switch (bits) {
        case 1: exl3_reconstruct_f16_batch_kernel<1, cb><<<grid, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_f16_base, k_dim, n_dim); return cudaGetLastError();
        case 2: exl3_reconstruct_f16_batch_kernel<2, cb><<<grid, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_f16_base, k_dim, n_dim); return cudaGetLastError();
        case 3: exl3_reconstruct_f16_batch_kernel<3, cb><<<grid, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_f16_base, k_dim, n_dim); return cudaGetLastError();
        case 4: exl3_reconstruct_f16_batch_kernel<4, cb><<<grid, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_f16_base, k_dim, n_dim); return cudaGetLastError();
        case 5: exl3_reconstruct_f16_batch_kernel<5, cb><<<grid, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_f16_base, k_dim, n_dim); return cudaGetLastError();
        case 6: exl3_reconstruct_f16_batch_kernel<6, cb><<<grid, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_f16_base, k_dim, n_dim); return cudaGetLastError();
        case 7: exl3_reconstruct_f16_batch_kernel<7, cb><<<grid, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_f16_base, k_dim, n_dim); return cudaGetLastError();
        case 8: exl3_reconstruct_f16_batch_kernel<8, cb><<<grid, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_f16_base, k_dim, n_dim); return cudaGetLastError();
        default: return cudaErrorInvalidValue;
    }
}

__global__ __launch_bounds__(256)
void exl3_f16_absmax_kernel(
    const half* __restrict__ x_f16,
    size_t n_elems,
    uint32_t* __restrict__ d_absmax_u32)
{
    float local_max = 0.0f;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if ((((uintptr_t)x_f16) & 15) == 0 && (n_elems & 15) == 0) {
        const size_t n16 = n_elems >> 4;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_f16);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        half2 hmax = __float2half2_rn(0.0f);
        for (size_t i = tid; i < n16; i += stride) {
            uint4 q0 = __ldcs(x4 + (i << 1));
            uint4 q1 = __ldcs(x4 + (i << 1) + 1);
            half2 m0 = __hmax2(__habs2(*reinterpret_cast<const half2*>(&q0.x)),
                               __habs2(*reinterpret_cast<const half2*>(&q0.y)));
            half2 m1 = __hmax2(__habs2(*reinterpret_cast<const half2*>(&q0.z)),
                               __habs2(*reinterpret_cast<const half2*>(&q0.w)));
            half2 m2 = __hmax2(__habs2(*reinterpret_cast<const half2*>(&q1.x)),
                               __habs2(*reinterpret_cast<const half2*>(&q1.y)));
            half2 m3 = __hmax2(__habs2(*reinterpret_cast<const half2*>(&q1.z)),
                               __habs2(*reinterpret_cast<const half2*>(&q1.w)));
            hmax = __hmax2(hmax, __hmax2(__hmax2(m0, m1), __hmax2(m2, m3)));
        }
        float2 mf = __half22float2(hmax);
        local_max = fmaxf(mf.x, mf.y);
#else
        for (size_t i = tid; i < n16; i += stride) {
            uint4 q0 = __ldcs(x4 + (i << 1));
            uint4 q1 = __ldcs(x4 + (i << 1) + 1);
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&q0.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&q0.y));
            float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&q0.z));
            float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&q0.w));
            float2 f4 = __half22float2(*reinterpret_cast<const half2*>(&q1.x));
            float2 f5 = __half22float2(*reinterpret_cast<const half2*>(&q1.y));
            float2 f6 = __half22float2(*reinterpret_cast<const half2*>(&q1.z));
            float2 f7 = __half22float2(*reinterpret_cast<const half2*>(&q1.w));
            float m0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            float m1 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
            float m2 = fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y)));
            float m3 = fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y)));
            local_max = fmaxf(local_max, fmaxf(fmaxf(m0, m1), fmaxf(m2, m3)));
        }
#endif
    } else if ((((uintptr_t)x_f16) & 15) == 0 && (n_elems & 7) == 0) {
        const size_t n8 = n_elems >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_f16);
        for (size_t i = tid; i < n8; i += stride) {
            uint4 q = __ldcs(x4 + i);
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&q.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&q.y));
            float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&q.z));
            float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&q.w));
            float m0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            float m1 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
            local_max = fmaxf(local_max, fmaxf(m0, m1));
        }
    } else {
        for (size_t i = tid; i < n_elems; i += stride) {
            local_max = fmaxf(local_max, fabsf(__half2float(x_f16[i])));
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    __shared__ float sh_max[8];
    if ((threadIdx.x & 31) == 0) sh_max[threadIdx.x >> 5] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = sh_max[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) m = fmaxf(m, sh_max[w]);
        if (isfinite(m) && m > 0.0f) {
            atomicMax(d_absmax_u32, __float_as_uint(m));
        }
    }
}


// Per-row lossless power-of-2 prescale before Hadamard-128:
// exp = max(0, ilogb(amax / 5789.8f) + 1), scales input by 2^(-exp) so Hadamard-128
// cannot saturate FP16 (5789.8f * sqrt(128) <= 65504.0f).
__global__ __launch_bounds__(256)
void exl3_row_pow2_prescale_f16_kernel(
    const half* __restrict__ x_in,
    half* __restrict__ x_out,
    int32_t* __restrict__ d_row_exp,
    int32_t rows,
    int32_t k_dim)
{
    const int32_t r = (int32_t)blockIdx.x;
    if (r >= rows) return;
    const int tid = (int)threadIdx.x;
    const half* row_in = x_in + (size_t)r * (size_t)k_dim;
    const bool aligned8 =
        (((uintptr_t)row_in & 15u) == 0u) &&
        (x_out == nullptr || (((uintptr_t)(x_out + (size_t)r * (size_t)k_dim) & 15u) == 0u)) &&
        ((k_dim & 7) == 0);
    const float local_max = exl3_row_absmax_f16(row_in, k_dim, tid, aligned8);
    __shared__ float sh_max[8];
    __shared__ int32_t sh_exp;
    if ((tid & 31) == 0) sh_max[tid >> 5] = local_max;
    __syncthreads();
    if (tid == 0) {
        float m = sh_max[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) m = fmaxf(m, sh_max[w]);
        int exp = 0;
        if (isfinite(m) && m > 5789.8f) {
            frexpf(m / 5789.8f, &exp);
        }
        if (exp < 0) exp = 0;
        sh_exp = (int32_t)exp;
        d_row_exp[r] = (int32_t)exp;
    }
    if (x_out == nullptr) return;
    __syncthreads();

    half* row_out = x_out + (size_t)r * (size_t)k_dim;
    const int32_t exp = sh_exp;
    if (exp == 0 && row_in == row_out) return;
    const float sc = (exp > 0) ? ldexpf(1.0f, -exp) : 1.0f;

    if (aligned8) {
        const int n8 = k_dim >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(row_in);
        uint4* y4 = reinterpret_cast<uint4*>(row_out);
        if (exp == 0) {
            for (int i = tid; i < n8; i += 256) y4[i] = x4[i];
        } else {
            for (int i = tid; i < n8; i += 256) {
                uint4 q = x4[i];
                float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&q.x));
                float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&q.y));
                float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&q.z));
                float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&q.w));
                half2 h0 = __floats2half2_rn(f0.x * sc, f0.y * sc);
                half2 h1 = __floats2half2_rn(f1.x * sc, f1.y * sc);
                half2 h2 = __floats2half2_rn(f2.x * sc, f2.y * sc);
                half2 h3 = __floats2half2_rn(f3.x * sc, f3.y * sc);
                y4[i] = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
            }
        }
    } else {
        for (int c = tid; c < k_dim; c += 256) {
            row_out[c] = (exp == 0) ? row_in[c] : __float2half_rn(__half2float(row_in[c]) * sc);
        }
    }
}

__global__ __launch_bounds__(256)
void exl3_row_pow2_unscale_f16_kernel(
    half* __restrict__ y,
    const int32_t* __restrict__ d_row_exp,
    int32_t rows,
    int32_t n_dim)
{
    const int32_t r = (int32_t)blockIdx.y;
    if (r >= rows) return;
    const int32_t exp = d_row_exp[r];
    if (exp <= 0) return;
    const float sc = ldexpf(1.0f, exp);
    half* row = y + (size_t)r * (size_t)n_dim;
    const int32_t col = (int32_t)blockIdx.x * 256 + (int32_t)threadIdx.x;
    if ((((uintptr_t)row & 15u) == 0u) && ((n_dim & 7) == 0)) {
        const int32_t n8 = n_dim >> 3;
        if (col >= n8) return;
        uint4* y4 = reinterpret_cast<uint4*>(row);
        uint4 q = y4[col];
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&q.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&q.y));
        float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&q.z));
        float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&q.w));
        half2 h0 = __floats2half2_rn(f0.x * sc, f0.y * sc);
        half2 h1 = __floats2half2_rn(f1.x * sc, f1.y * sc);
        half2 h2 = __floats2half2_rn(f2.x * sc, f2.y * sc);
        half2 h3 = __floats2half2_rn(f3.x * sc, f3.y * sc);
        y4[col] = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0),
            *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2),
            *reinterpret_cast<const uint32_t*>(&h3));
    } else if (col < n_dim) {
        row[col] = __float2half_rn(__half2float(row[col]) * sc);
    }
}

// ============================================================================
// INT8 Tensor-Core EXL3 Prefill (exact round(w * 32) in [-126, 126])
// ============================================================================

__device__ __forceinline__ uint32_t exl3_h2_to_i8x2_x32(half2 h) {
    const float2 f = __half22float2(h);
    const int32_t q0 = max(-127, min(127, __float2int_rn(f.x * 32.0f)));
    const int32_t q1 = max(-127, min(127, __float2int_rn(f.y * 32.0f)));
    return (static_cast<uint32_t>(static_cast<uint8_t>(q0))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8);
}


template <int bits, int cb>
__global__ __launch_bounds__(128)
void exl3_reconstruct_i8_kernel(
    const uint32_t* __restrict__ B32,
    int8_t* __restrict__ W_i8,
    int32_t k_dim,
    int32_t n_dim,
    int32_t nt_off = 0)
{
    constexpr int KT_PER_BLK = 4;
    constexpr int TILE_U32 = 8 * bits;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt_dst = (int)blockIdx.x;
    const int nt_src = nt_off + nt_dst;
    const int kt_base = (int)blockIdx.y * KT_PER_BLK;
    const int kt = kt_base + warp_id;
    const int ntiles = n_dim >> 4;
    const int ktiles = k_dim >> 4;

    alignas(16) __shared__ int8_t sh_w[16][80];
    [[maybe_unused]] __shared__ uint32_t sh_tile[bits > 5 ? KT_PER_BLK : 1][bits > 5 ? 64 : 1];

    if (kt < ktiles && nt_src < ntiles) {
        const uint32_t* tp = B32 + ((size_t)kt * ntiles + nt_src) * TILE_U32;
        half2 f0[2], f1[2];
        if constexpr (bits <= 4) {
            uint32_t wl = (TILE_U32 == 32 || lane < TILE_U32) ? __ldcs(tp + lane) : 0u;
            es_dq_shfl<bits, cb>(wl, lane, f0, f1);
        } else if constexpr (bits == 5) {
            uint32_t wl = __ldcs(tp + lane);
            uint32_t wh = (lane < 8) ? __ldcs(tp + 32 + lane) : 0u;
            es_dq5_shfl<cb>(wl, wh, lane, f0, f1);
        } else {
            sh_tile[warp_id][lane] = __ldcs(tp + lane);
            if (lane + 32 < TILE_U32) {
                sh_tile[warp_id][lane + 32] = __ldcs(tp + lane + 32);
            }
            __syncwarp();
            es_dq_dispatch<bits, cb>(sh_tile[warp_id], lane << 3, f0, f1);
        }

        const int dn0 = lane >> 2;
        const int dn1 = dn0 + 8;
        const int kl = lane & 3;
        const int base_k = warp_id * 16;

        uint32_t u00 = exl3_h2_to_i8x2_x32(f0[0]);
        uint32_t u01 = exl3_h2_to_i8x2_x32(f0[1]);
        uint32_t u10 = exl3_h2_to_i8x2_x32(f1[0]);
        uint32_t u11 = exl3_h2_to_i8x2_x32(f1[1]);
        uint32_t hi00 = __shfl_down_sync(0xffffffffu, u00, 1);
        uint32_t hi01 = __shfl_down_sync(0xffffffffu, u01, 1);
        uint32_t hi10 = __shfl_down_sync(0xffffffffu, u10, 1);
        uint32_t hi11 = __shfl_down_sync(0xffffffffu, u11, 1);
        if ((kl & 1) == 0) {
            *reinterpret_cast<uint32_t*>(&sh_w[dn0][base_k + 2 * kl    ]) = u00 | (hi00 << 16);
            *reinterpret_cast<uint32_t*>(&sh_w[dn0][base_k + 2 * kl + 8]) = u01 | (hi01 << 16);
            *reinterpret_cast<uint32_t*>(&sh_w[dn1][base_k + 2 * kl    ]) = u10 | (hi10 << 16);
            *reinterpret_cast<uint32_t*>(&sh_w[dn1][base_k + 2 * kl + 8]) = u11 | (hi11 << 16);
        }
    }
    __syncthreads();

    if (threadIdx.x < 64 && nt_src < ntiles) {
        const int r = threadIdx.x >> 2;
        const int c16 = threadIdx.x & 3;
        const int kt_w = kt_base + c16;
        if (kt_w < ktiles) {
            const uint4 v = *reinterpret_cast<const uint4*>(&sh_w[r][c16 * 16]);
            *reinterpret_cast<uint4*>(
                W_i8 + (size_t)(nt_dst * 16 + r) * k_dim + (size_t)kt_w * 16) = v;
        }
    }
}

template <int bits>
static cudaError_t launch_exl3_reconstruct_i8_cb(
    dim3 grid, dim3 block, cudaStream_t stream,
    const uint32_t* B32, int8_t* W_i8, int32_t k_dim, int32_t n_dim, int32_t cb,
    int32_t nt_off = 0)
{
    switch (cb) {
        case 0:
            exl3_reconstruct_i8_kernel<bits, 0><<<grid, block, 0, stream>>>(B32, W_i8, k_dim, n_dim, nt_off);
            return cudaGetLastError();
        case 1:
            exl3_reconstruct_i8_kernel<bits, 1><<<grid, block, 0, stream>>>(B32, W_i8, k_dim, n_dim, nt_off);
            return cudaGetLastError();
        case 2:
            exl3_reconstruct_i8_kernel<bits, 2><<<grid, block, 0, stream>>>(B32, W_i8, k_dim, n_dim, nt_off);
            return cudaGetLastError();
        default:
            return cudaErrorInvalidValue;
    }
}

static cudaError_t launch_exl3_reconstruct_i8_bits(
    dim3 grid, dim3 block, cudaStream_t stream,
    const uint32_t* B32, int8_t* W_i8, int32_t k_dim, int32_t n_dim, int32_t bits, int32_t cb,
    int32_t nt_off = 0)
{
    switch (bits) {
        case 1: return launch_exl3_reconstruct_i8_cb<1>(grid, block, stream, B32, W_i8, k_dim, n_dim, cb, nt_off);
        case 2: return launch_exl3_reconstruct_i8_cb<2>(grid, block, stream, B32, W_i8, k_dim, n_dim, cb, nt_off);
        case 3: return launch_exl3_reconstruct_i8_cb<3>(grid, block, stream, B32, W_i8, k_dim, n_dim, cb, nt_off);
        case 4: return launch_exl3_reconstruct_i8_cb<4>(grid, block, stream, B32, W_i8, k_dim, n_dim, cb, nt_off);
        case 5: return launch_exl3_reconstruct_i8_cb<5>(grid, block, stream, B32, W_i8, k_dim, n_dim, cb, nt_off);
        case 6: return launch_exl3_reconstruct_i8_cb<6>(grid, block, stream, B32, W_i8, k_dim, n_dim, cb, nt_off);
        case 7: return launch_exl3_reconstruct_i8_cb<7>(grid, block, stream, B32, W_i8, k_dim, n_dim, cb, nt_off);
        case 8: return launch_exl3_reconstruct_i8_cb<8>(grid, block, stream, B32, W_i8, k_dim, n_dim, cb, nt_off);
        default: return cudaErrorInvalidValue;
    }
}

__global__ __launch_bounds__(256)
void exl3_f16_to_fp8_e4m3_kernel(
    const half* __restrict__ x_f16,
    __nv_fp8_e4m3* __restrict__ x_fp8,
    size_t n_elems,
    uint32_t* __restrict__ d_scale_buf)
{
    const float amax = __uint_as_float(d_scale_buf[0]);
    const float scale_x = isnan(amax) ? amax : ((amax > 1e-6f) ? (amax / 448.0f) : 1.0f);
    const float inv_scale_x = 1.0f / scale_x;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        float* fbuf = reinterpret_cast<float*>(d_scale_buf);
        fbuf[1] = scale_x;
        fbuf[2] = 1.0f;
    }

    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if ((((uintptr_t)x_f16) & 15) == 0 && (((uintptr_t)x_fp8) & 15) == 0 && (n_elems & 15) == 0) {
        const size_t n16 = n_elems >> 4;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_f16);
        uint4* y4 = reinterpret_cast<uint4*>(x_fp8);
        for (size_t i = tid; i < n16; i += stride) {
            uint4 q0 = __ldcs(x4 + (i << 1));
            uint4 q1 = __ldcs(x4 + (i << 1) + 1);
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&q0.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&q0.y));
            float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&q0.z));
            float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&q0.w));
            float2 f4 = __half22float2(*reinterpret_cast<const half2*>(&q1.x));
            float2 f5 = __half22float2(*reinterpret_cast<const half2*>(&q1.y));
            float2 f6 = __half22float2(*reinterpret_cast<const half2*>(&q1.z));
            float2 f7 = __half22float2(*reinterpret_cast<const half2*>(&q1.w));
            f0.x *= inv_scale_x; f0.y *= inv_scale_x;
            f1.x *= inv_scale_x; f1.y *= inv_scale_x;
            f2.x *= inv_scale_x; f2.y *= inv_scale_x;
            f3.x *= inv_scale_x; f3.y *= inv_scale_x;
            f4.x *= inv_scale_x; f4.y *= inv_scale_x;
            f5.x *= inv_scale_x; f5.y *= inv_scale_x;
            f6.x *= inv_scale_x; f6.y *= inv_scale_x;
            f7.x *= inv_scale_x; f7.y *= inv_scale_x;
            __nv_fp8x2_e4m3 p0(f0);
            __nv_fp8x2_e4m3 p1(f1);
            __nv_fp8x2_e4m3 p2(f2);
            __nv_fp8x2_e4m3 p3(f3);
            __nv_fp8x2_e4m3 p4(f4);
            __nv_fp8x2_e4m3 p5(f5);
            __nv_fp8x2_e4m3 p6(f6);
            __nv_fp8x2_e4m3 p7(f7);
            uint32_t w0 = (uint32_t)p0.__x | ((uint32_t)p1.__x << 16);
            uint32_t w1 = (uint32_t)p2.__x | ((uint32_t)p3.__x << 16);
            uint32_t w2 = (uint32_t)p4.__x | ((uint32_t)p5.__x << 16);
            uint32_t w3 = (uint32_t)p6.__x | ((uint32_t)p7.__x << 16);
            y4[i] = make_uint4(w0, w1, w2, w3);
        }
    } else if ((((uintptr_t)x_f16) & 15) == 0 && (((uintptr_t)x_fp8) & 7) == 0 && (n_elems & 7) == 0) {
        const size_t n8 = n_elems >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_f16);
        uint2* y2 = reinterpret_cast<uint2*>(x_fp8);
        for (size_t i = tid; i < n8; i += stride) {
            uint4 q = __ldcs(x4 + i);
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&q.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&q.y));
            float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&q.z));
            float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&q.w));
            f0.x *= inv_scale_x; f0.y *= inv_scale_x;
            f1.x *= inv_scale_x; f1.y *= inv_scale_x;
            f2.x *= inv_scale_x; f2.y *= inv_scale_x;
            f3.x *= inv_scale_x; f3.y *= inv_scale_x;
            __nv_fp8x2_e4m3 p0(f0);
            __nv_fp8x2_e4m3 p1(f1);
            __nv_fp8x2_e4m3 p2(f2);
            __nv_fp8x2_e4m3 p3(f3);
            uint32_t lo = (uint32_t)(*reinterpret_cast<const uint16_t*>(&p0)) |
                          ((uint32_t)(*reinterpret_cast<const uint16_t*>(&p1)) << 16);
            uint32_t hi = (uint32_t)(*reinterpret_cast<const uint16_t*>(&p2)) |
                          ((uint32_t)(*reinterpret_cast<const uint16_t*>(&p3)) << 16);
            y2[i] = make_uint2(lo, hi);
        }
    } else {
        for (size_t i = tid; i < n_elems; i += stride) {
            x_fp8[i] = __nv_fp8_e4m3(__half2float(x_f16[i]) * inv_scale_x);
        }
    }
}



}  // namespace


namespace gemv_prefill_internal {

cudaError_t launch_exl3_reconstruct_bits_ext(
    dim3 grid, dim3 block, cudaStream_t stream,
    const uint32_t* B32, half* W_f16, int32_t n_dim, int32_t bits, int32_t cb,
    int32_t nt_off, int32_t n_dim_out)
{
    return ::launch_exl3_reconstruct_bits(grid, block, stream, B32, W_f16, n_dim, bits, cb, nt_off, n_dim_out);
}

cudaError_t launch_exl3_reconstruct_i8_bits_ext(
    dim3 grid, dim3 block, cudaStream_t stream,
    const uint32_t* B32, int8_t* W_i8, int32_t k_dim, int32_t n_dim, int32_t bits, int32_t cb,
    int32_t nt_off)
{
    return ::launch_exl3_reconstruct_i8_bits(grid, block, stream, B32, W_i8, k_dim, n_dim, bits, cb, nt_off);
}

}  // namespace gemv_prefill_internal

namespace es_internal {

cudaError_t launch_exl3_trellis_cb(
    int32_t bits,
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* A, const uint32_t* B32, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb)
{
    cudaError_t fast_err = cudaSuccess;
    if (gemv_prefill_internal::try_exl3_dense_prefill_fast_ext(bits, stream, A, B32, Y, rows, k_dim, n_dim, cb, &fast_err)) {
        return fast_err;
    }
    switch (bits) {
        case 1: return ::launch_exl3_trellis_cb<1>(grid, block, stream, A, B32, Y, rows, k_dim, n_dim, cb);
        case 2: return ::launch_exl3_trellis_cb<2>(grid, block, stream, A, B32, Y, rows, k_dim, n_dim, cb);
        case 3: return ::launch_exl3_trellis_cb<3>(grid, block, stream, A, B32, Y, rows, k_dim, n_dim, cb);
        case 4: return ::launch_exl3_trellis_cb<4>(grid, block, stream, A, B32, Y, rows, k_dim, n_dim, cb);
        case 5: return ::launch_exl3_trellis_cb<5>(grid, block, stream, A, B32, Y, rows, k_dim, n_dim, cb);
        case 6: return ::launch_exl3_trellis_cb<6>(grid, block, stream, A, B32, Y, rows, k_dim, n_dim, cb);
        case 7: return ::launch_exl3_trellis_cb<7>(grid, block, stream, A, B32, Y, rows, k_dim, n_dim, cb);
        case 8: return ::launch_exl3_trellis_cb<8>(grid, block, stream, A, B32, Y, rows, k_dim, n_dim, cb);
        default: return cudaErrorInvalidValue;
    }
}

cudaError_t launch_exl3_reconstruct_bits(
    dim3 grid, dim3 block, cudaStream_t stream,
    const uint32_t* B32, half* W_f16, int32_t n_dim, int32_t bits, int32_t cb)
{
    return ::launch_exl3_reconstruct_bits(grid, block, stream, B32, W_f16, n_dim, bits, cb);
}

cudaError_t launch_exl3_reconstruct_batch_bits(
    int32_t cb,
    dim3 grid, dim3 block, cudaStream_t stream,
    const void* const* d_trellis_arr, const int32_t* d_batch_eids,
    half* W_f16_base, int32_t k_dim, int32_t n_dim, int32_t bits,
    const uint8_t* d_bpw)
{
    switch (cb) {
        case 0: return ::launch_exl3_reconstruct_batch_bits<0>(grid, block, stream, d_trellis_arr, d_batch_eids, W_f16_base, k_dim, n_dim, bits, d_bpw);
        case 1: return ::launch_exl3_reconstruct_batch_bits<1>(grid, block, stream, d_trellis_arr, d_batch_eids, W_f16_base, k_dim, n_dim, bits, d_bpw);
        case 2: return ::launch_exl3_reconstruct_batch_bits<2>(grid, block, stream, d_trellis_arr, d_batch_eids, W_f16_base, k_dim, n_dim, bits, d_bpw);
        default: return cudaErrorInvalidValue;
    }
}


cudaError_t launch_exl3_f16_absmax(
    const half* x_f16, size_t n_elems, uint32_t* d_absmax_u32, cudaStream_t stream)
{
    size_t n_vec = (n_elems + 7) / 8;
    unsigned blocks = (unsigned)((n_vec + 255) / 256);
    if (blocks == 0) blocks = 1;
    if (blocks > 1024) blocks = 1024;
    exl3_f16_absmax_kernel<<<blocks, 256, 0, stream>>>(x_f16, n_elems, d_absmax_u32);
    return cudaGetLastError();
}

cudaError_t launch_exl3_f16_to_fp8_e4m3(
    const half* x_f16, void* x_fp8, size_t n_elems, uint32_t* d_scale_buf, cudaStream_t stream)
{
    size_t n_vec = (n_elems + 7) / 8;
    unsigned blocks = (unsigned)((n_vec + 255) / 256);
    if (blocks == 0) blocks = 1;
    if (blocks > 2048) blocks = 2048;
    exl3_f16_to_fp8_e4m3_kernel<<<blocks, 256, 0, stream>>>(
        x_f16, reinterpret_cast<__nv_fp8_e4m3*>(x_fp8), n_elems, d_scale_buf);
    return cudaGetLastError();
}



cudaError_t launch_exl3_row_pow2_prescale(
    const half* x_in, half* x_out, int32_t* d_row_exp,
    int32_t rows, int32_t k_dim, cudaStream_t stream)
{
    if (rows <= 0 || k_dim <= 0) return cudaSuccess;
    exl3_row_pow2_prescale_f16_kernel<<<(unsigned)rows, 256, 0, stream>>>(
        x_in, x_out, d_row_exp, rows, k_dim);
    return cudaGetLastError();
}

cudaError_t launch_exl3_row_pow2_unscale(
    half* y, const int32_t* d_row_exp,
    int32_t rows, int32_t n_dim, cudaStream_t stream)
{
    if (rows <= 0 || n_dim <= 0 || !d_row_exp) return cudaSuccess;
    const int32_t vec_cols = ((n_dim & 7) == 0 && (((uintptr_t)y & 15u) == 0u)) ? (n_dim >> 3) : n_dim;
    dim3 grid((unsigned)((vec_cols + 255) / 256), (unsigned)rows, 1u);
    exl3_row_pow2_unscale_f16_kernel<<<grid, 256, 0, stream>>>(y, d_row_exp, rows, n_dim);
    return cudaGetLastError();
}

}  // namespace es_internal
