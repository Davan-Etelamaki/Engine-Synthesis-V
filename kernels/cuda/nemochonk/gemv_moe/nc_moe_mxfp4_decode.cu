// Decode, grouping, scratch pool, and deterministic W2 reduce kernels for NemoChonk MXFP4 MoE.
#include "es_kernels/nemochonk.h"
#include "common/es_stream_scratch.cuh"
#include "nc_moe_mxfp4_common.cuh"
#include "nc_moe_mxfp4_det.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <mutex>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

namespace {
using namespace es_nc_mxfp4;
// High-bandwidth rows=1 W1 decode:
// - Loads x once into __shared__ per CTA (when use_smem != 0)
// - Uses 16 lanes/row (8 rows/CTA) when num_groups <= 32, else 32 lanes/row (4 rows/CTA)
// - Software-pipelines uint4 weight loads
template <bool USE_SMEM>
// 10 CTAs/SM (48 regs max) keeps the software-pipelined loop from overshooting 64 regs and spilling on sm_89.
__global__ void __launch_bounds__(128, 10)
nc_moe_mxfp4_w1_decode1_f16_kernel(
    const half* __restrict__ latent_in_f16,
    const int32_t* __restrict__ moe_ids,
    void* const* __restrict__ w1_w_ptrs,
    void* const* __restrict__ w1_sc_ptrs,
    half* __restrict__ out_act_f16,
    int32_t num_experts,
    int32_t latent_dim,
    int32_t moe_inter,
    float clamp_scale)
{
    extern __shared__ uint4 sh_x_u4[];

    const int num_groups = latent_dim >> 5;
    const uint4* x_src_u4 = reinterpret_cast<const uint4*>(latent_in_f16);
    if constexpr (USE_SMEM) {
        const int x_u4_count = latent_dim >> 3;
        for (int i = threadIdx.x; i < x_u4_count; i += 128) {
            sh_x_u4[i] = x_src_u4[i];
        }
        __syncthreads();
    }

    const int rk = (int)blockIdx.y;
    const int eid = moe_ids[rk];
    const bool half_warp = (num_groups <= 32);
    const int row_in_cta = half_warp ? (threadIdx.x >> 4) : (threadIdx.x >> 5);
    const int lane = half_warp ? (threadIdx.x & 15) : (threadIdx.x & 31);
    const int rows_per_cta = half_warp ? 8 : 4;
    const int n = (int)blockIdx.x * rows_per_cta + row_in_cta;
    if (n >= moe_inter) return;

    if (eid < 0 || eid >= num_experts) {
        if (lane == 0) {
            out_act_f16[(int64_t)rk * moe_inter + n] = __float2half_rn(0.0f);
        }
        return;
    }

    const uint8_t* w_base = static_cast<const uint8_t*>(w1_w_ptrs[eid]);
    const uint8_t* sc_base = static_cast<const uint8_t*>(w1_sc_ptrs[eid]);
    if (!w_base || !sc_base) {
        if (lane == 0) {
            out_act_f16[(int64_t)rk * moe_inter + n] = __float2half_rn(0.0f);
        }
        return;
    }

    const uint4* w_row_u4 = reinterpret_cast<const uint4*>(
        w_base + (int64_t)n * (latent_dim >> 1));
    const uint8_t* sc_row = sc_base + (int64_t)n * num_groups;

    float acc = 0.0f;
    if constexpr (USE_SMEM) {
        acc = nc_mxfp4_dot_row_pipelined(
            w_row_u4, sc_row, sh_x_u4, num_groups, lane, half_warp ? 16 : 32);
    } else {
        acc = nc_mxfp4_dot_row_pipelined(
            w_row_u4, sc_row, x_src_u4, num_groups, lane, half_warp ? 16 : 32);
    }
    acc = half_warp ? nc_mxfp4_halfwarp_reduce_sum(acc) : nc_mxfp4_warp_reduce_sum(acc);

    if (lane == 0) {
        float y = 0.0f;
        if (acc > 0.0f) {
            float v = clamp_scale * tanhf(acc / clamp_scale);
            y = v * v;
        }
        out_act_f16[(int64_t)rk * moe_inter + n] = __float2half_rn(y);
    }
}

// High-bandwidth fused rows=1 W2 decode:
// - 1 output row per CTA (grid_x = latent_dim), 4 warps/CTA (128 threads)
// - Splits top_k across the 4 warps (k = warp_id, warp_id + 4, ...) with 1 final
//   warp-reduction in __shared__ (zero barriers inside the k loop, zero dynamic smem)
// - Streams weights with L1::evict_first so act_in_f16 stays hot in L1/L2
// - Eliminates cudaMemsetAsync, atomicAdd, and f32_to_f16 cast kernel on rows=1
__global__ void __launch_bounds__(128, 8)
nc_moe_mxfp4_w2_decode1_f16_kernel(
    const half* __restrict__ act_in_f16,
    const int32_t* __restrict__ moe_ids,
    const float* __restrict__ moe_weights,
    void* const* __restrict__ w2_w_ptrs,
    void* const* __restrict__ w2_sc_ptrs,
    half* __restrict__ out_sum_f16,
    int32_t top_k,
    int32_t num_experts,
    int32_t moe_inter,
    int32_t latent_dim)
{
    __shared__ float sh_warp_acc[4];

    const int n = (int)blockIdx.x;
    if (n >= latent_dim) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_groups = moe_inter >> 5;
    const int64_t w_row_off = (int64_t)n * (moe_inter >> 1);
    const int64_t sc_row_off = (int64_t)n * num_groups;

    float warp_acc = 0.0f;

    for (int k = warp_id; k < top_k; k += 4) {
        const int eid = moe_ids[k];
        const float wt = moe_weights[k];
        if (eid < 0 || eid >= num_experts || wt == 0.0f) {
            continue;
        }
        const uint8_t* w_base = static_cast<const uint8_t*>(w2_w_ptrs[eid]);
        const uint8_t* sc_base = static_cast<const uint8_t*>(w2_sc_ptrs[eid]);
        if (!w_base || !sc_base) {
            continue;
        }

        const uint4* x_u4 = reinterpret_cast<const uint4*>(
            act_in_f16 + (int64_t)k * moe_inter);
        const uint4* w_row_u4 = reinterpret_cast<const uint4*>(w_base + w_row_off);
        const uint8_t* sc_row = sc_base + sc_row_off;

        float acc = nc_mxfp4_dot_row_pipelined(
            w_row_u4, sc_row, x_u4, num_groups, lane, 32);
        acc = nc_mxfp4_warp_reduce_sum(acc);
        if (lane == 0) {
            warp_acc = fmaf(acc, wt, warp_acc);
        }
    }

    if (lane == 0) {
        sh_warp_acc[warp_id] = warp_acc;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const float total_acc =
            (sh_warp_acc[0] + sh_warp_acc[1]) + (sh_warp_acc[2] + sh_warp_acc[3]);
        out_sum_f16[n] = __float2half_rn(total_acc);
    }
}

template <bool SPLIT_K_ONE>
__device__ __forceinline__ float nc_moe_det_load_split_f32(
    const float* __restrict__ pk, int32_t split_k, int32_t latent_dim) {
    if constexpr (SPLIT_K_ONE) {
        return pk[0];
    } else {
        float acc = 0.0f;
        for (int32_t sb = 0; sb < split_k; sb += 8) {
            const float s0 = pk[(int64_t)sb * latent_dim];
            const float s1 = (sb + 1 < split_k) ? pk[(int64_t)(sb + 1) * latent_dim] : 0.0f;
            const float s2 = (sb + 2 < split_k) ? pk[(int64_t)(sb + 2) * latent_dim] : 0.0f;
            const float s3 = (sb + 3 < split_k) ? pk[(int64_t)(sb + 3) * latent_dim] : 0.0f;
            const float s4 = (sb + 4 < split_k) ? pk[(int64_t)(sb + 4) * latent_dim] : 0.0f;
            const float s5 = (sb + 5 < split_k) ? pk[(int64_t)(sb + 5) * latent_dim] : 0.0f;
            const float s6 = (sb + 6 < split_k) ? pk[(int64_t)(sb + 6) * latent_dim] : 0.0f;
            const float s7 = (sb + 7 < split_k) ? pk[(int64_t)(sb + 7) * latent_dim] : 0.0f;
            const float chunk = nc_mxfp4_det_tree8_f32(s0, s1, s2, s3, s4, s5, s6, s7);
            acc = (sb == 0) ? chunk : (acc + chunk);
        }
        return acc;
    }
}

template <bool SPLIT_K_ONE>
__device__ __forceinline__ float2 nc_moe_det_load_split_f2(
    const float* __restrict__ pk, int32_t split_k, int32_t latent_dim) {
    if constexpr (SPLIT_K_ONE) {
        return *reinterpret_cast<const float2*>(pk);
    } else {
        const float2 z = make_float2(0.0f, 0.0f);
        float2 acc = z;
        for (int32_t sb = 0; sb < split_k; sb += 8) {
            const float2 s0 = *reinterpret_cast<const float2*>(pk + (int64_t)sb * latent_dim);
            const float2 s1 = (sb + 1 < split_k) ? *reinterpret_cast<const float2*>(pk + (int64_t)(sb + 1) * latent_dim) : z;
            const float2 s2 = (sb + 2 < split_k) ? *reinterpret_cast<const float2*>(pk + (int64_t)(sb + 2) * latent_dim) : z;
            const float2 s3 = (sb + 3 < split_k) ? *reinterpret_cast<const float2*>(pk + (int64_t)(sb + 3) * latent_dim) : z;
            const float2 s4 = (sb + 4 < split_k) ? *reinterpret_cast<const float2*>(pk + (int64_t)(sb + 4) * latent_dim) : z;
            const float2 s5 = (sb + 5 < split_k) ? *reinterpret_cast<const float2*>(pk + (int64_t)(sb + 5) * latent_dim) : z;
            const float2 s6 = (sb + 6 < split_k) ? *reinterpret_cast<const float2*>(pk + (int64_t)(sb + 6) * latent_dim) : z;
            const float2 s7 = (sb + 7 < split_k) ? *reinterpret_cast<const float2*>(pk + (int64_t)(sb + 7) * latent_dim) : z;
            const float2 chunk = nc_mxfp4_det_tree8_f2(s0, s1, s2, s3, s4, s5, s6, s7);
            acc = (sb == 0) ? chunk : nc_mxfp4_add_f2(acc, chunk);
        }
        return acc;
    }
}

template <bool SPLIT_K_ONE>
__device__ __forceinline__ float4 nc_moe_det_load_split_f4(
    const float* __restrict__ pk, int32_t split_k, int32_t latent_dim) {
    if constexpr (SPLIT_K_ONE) {
        return *reinterpret_cast<const float4*>(pk);
    } else {
        const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 acc = z;
        for (int32_t sb = 0; sb < split_k; sb += 8) {
            const float4 s0 = *reinterpret_cast<const float4*>(pk + (int64_t)sb * latent_dim);
            const float4 s1 = (sb + 1 < split_k) ? *reinterpret_cast<const float4*>(pk + (int64_t)(sb + 1) * latent_dim) : z;
            const float4 s2 = (sb + 2 < split_k) ? *reinterpret_cast<const float4*>(pk + (int64_t)(sb + 2) * latent_dim) : z;
            const float4 s3 = (sb + 3 < split_k) ? *reinterpret_cast<const float4*>(pk + (int64_t)(sb + 3) * latent_dim) : z;
            const float4 s4 = (sb + 4 < split_k) ? *reinterpret_cast<const float4*>(pk + (int64_t)(sb + 4) * latent_dim) : z;
            const float4 s5 = (sb + 5 < split_k) ? *reinterpret_cast<const float4*>(pk + (int64_t)(sb + 5) * latent_dim) : z;
            const float4 s6 = (sb + 6 < split_k) ? *reinterpret_cast<const float4*>(pk + (int64_t)(sb + 6) * latent_dim) : z;
            const float4 s7 = (sb + 7 < split_k) ? *reinterpret_cast<const float4*>(pk + (int64_t)(sb + 7) * latent_dim) : z;
            const float4 chunk = nc_mxfp4_det_tree8_f4(s0, s1, s2, s3, s4, s5, s6, s7);
            acc = (sb == 0) ? chunk : nc_mxfp4_add_f4(acc, chunk);
        }
        return acc;
    }
}

template <bool SPLIT_K_ONE, int VEC_W>
__global__ void nc_moe_mxfp4_det_reduce_f32_to_f16_kernel(
    const float* __restrict__ partials,
    const int32_t* __restrict__ moe_ids,
    half* __restrict__ out_f16,
    int32_t rows,
    int32_t top_k,
    int32_t split_k,
    int32_t num_experts,
    int32_t latent_dim)
{
    static_assert(VEC_W == 1 || VEC_W == 2 || VEC_W == 4, "VEC_W must be 1, 2, or 4");
    const int32_t idx = (int32_t)blockIdx.x * blockDim.x + (int32_t)threadIdx.x;
    const int32_t n = (VEC_W == 4) ? (idx << 2) : ((VEC_W == 2) ? (idx << 1) : idx);
    if (n >= latent_dim) return;
    const int32_t eff_split = SPLIT_K_ONE ? 1 : split_k;
    const int64_t row_stride = (int64_t)top_k * (int64_t)eff_split * (int64_t)latent_dim;
    const int64_t split_stride = (int64_t)eff_split * (int64_t)latent_dim;
    for (int32_t r = (int32_t)blockIdx.y; r < rows; r += (int32_t)gridDim.y) {
        const float* p_row = partials + (int64_t)r * row_stride + n;
        const int32_t* ids_row = moe_ids + (int64_t)r * top_k;
        if constexpr (VEC_W == 4) {
            const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 acc = z;
            for (int32_t kb = 0; kb < top_k; kb += 8) {
                auto load_k = [&](int32_t off) -> float4 {
                    const int32_t k = kb + off;
                    if (k >= top_k) return z;
                    const int32_t eid = ids_row[k];
                    if (eid < 0 || eid >= num_experts) return z;
                    return nc_moe_det_load_split_f4<SPLIT_K_ONE>(
                        p_row + (int64_t)k * split_stride, split_k, latent_dim);
                };
                const float4 chunk = nc_mxfp4_det_tree8_f4(
                    load_k(0), load_k(1), load_k(2), load_k(3),
                    load_k(4), load_k(5), load_k(6), load_k(7));
                acc = (kb == 0) ? chunk : nc_mxfp4_add_f4(acc, chunk);
            }
            const half2 h01 = __floats2half2_rn(acc.x, acc.y);
            const half2 h23 = __floats2half2_rn(acc.z, acc.w);
            uint2 packed;
            memcpy(&packed.x, &h01, sizeof(uint32_t));
            memcpy(&packed.y, &h23, sizeof(uint32_t));
            *reinterpret_cast<uint2*>(&out_f16[(int64_t)r * latent_dim + n]) = packed;
        } else if constexpr (VEC_W == 2) {
            const float2 z = make_float2(0.0f, 0.0f);
            float2 acc = z;
            for (int32_t kb = 0; kb < top_k; kb += 8) {
                auto load_k = [&](int32_t off) -> float2 {
                    const int32_t k = kb + off;
                    if (k >= top_k) return z;
                    const int32_t eid = ids_row[k];
                    if (eid < 0 || eid >= num_experts) return z;
                    return nc_moe_det_load_split_f2<SPLIT_K_ONE>(
                        p_row + (int64_t)k * split_stride, split_k, latent_dim);
                };
                const float2 chunk = nc_mxfp4_det_tree8_f2(
                    load_k(0), load_k(1), load_k(2), load_k(3),
                    load_k(4), load_k(5), load_k(6), load_k(7));
                acc = (kb == 0) ? chunk : nc_mxfp4_add_f2(acc, chunk);
            }
            *reinterpret_cast<half2*>(&out_f16[(int64_t)r * latent_dim + n]) =
                __floats2half2_rn(acc.x, acc.y);
        } else {
            float acc = 0.0f;
            for (int32_t kb = 0; kb < top_k; kb += 8) {
                auto load_k = [&](int32_t off) -> float {
                    const int32_t k = kb + off;
                    if (k >= top_k) return 0.0f;
                    const int32_t eid = ids_row[k];
                    if (eid < 0 || eid >= num_experts) return 0.0f;
                    return nc_moe_det_load_split_f32<SPLIT_K_ONE>(
                        p_row + (int64_t)k * split_stride, split_k, latent_dim);
                };
                const float chunk = nc_mxfp4_det_tree8_f32(
                    load_k(0), load_k(1), load_k(2), load_k(3),
                    load_k(4), load_k(5), load_k(6), load_k(7));
                acc = (kb == 0) ? chunk : (acc + chunk);
            }
            out_f16[(int64_t)r * latent_dim + n] = __float2half_rn(acc);
        }
    }
}

struct NcMoeRetiredPtr {
    void* ptr;
    NcMoeRetiredPtr* next;
};

__global__ void nc_moe_mxfp4_count_kernel(
    const int32_t* __restrict__ moe_ids,
    int32_t* __restrict__ counts,
    int32_t total_rk,
    int32_t num_experts)
{
    const int rk = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (rk < total_rk) {
        const int eid = moe_ids[rk];
        if (eid >= 0 && eid < num_experts) {
            atomicAdd(&counts[eid], 1);
        }
    }
}

__device__ __forceinline__ int32_t nc_moe_warp_scan_inc(int32_t v, int lane) {
    #pragma unroll
    for (int delta = 1; delta < 32; delta <<= 1) {
        int32_t n = __shfl_up_sync(0xffffffffu, v, delta);
        if (lane >= delta) v += n;
    }
    return v;
}

__global__ void __launch_bounds__(256, 1)
nc_moe_mxfp4_prefix_sum_worklist_kernel(
    const int32_t* __restrict__ counts,
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ cursors,
    int32_t* __restrict__ active_experts,
    int32_t* __restrict__ active_count,
    int32_t* __restrict__ wl_eid,
    int32_t* __restrict__ wl_tbase,
    int32_t* __restrict__ wl_total,
    int32_t num_experts,
    int32_t tile_shift,
    int32_t tile_mask)
{
    __shared__ int32_t sh_c[8];
    __shared__ int32_t sh_a[8];
    __shared__ int32_t sh_w[8];

    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    int32_t running_sum = 0;
    int32_t running_act = 0;
    int32_t running_wl = 0;

    for (int32_t base = 0; base < num_experts; base += 256) {
        const int32_t e = base + tid;
        const int32_t c = (e < num_experts) ? counts[e] : 0;
        const int32_t is_act = (c > 0) ? 1 : 0;
        const int32_t tiles = (c > 0) ? ((c + tile_mask) >> tile_shift) : 0;

        const int32_t inc_c = nc_moe_warp_scan_inc(c, lane);
        const int32_t inc_a = nc_moe_warp_scan_inc(is_act, lane);
        const int32_t inc_w = nc_moe_warp_scan_inc(tiles, lane);

        if (lane == 31) {
            sh_c[warp_id] = inc_c;
            sh_a[warp_id] = inc_a;
            sh_w[warp_id] = inc_w;
        }
        __syncthreads();

        if (warp_id == 0) {
            int32_t wc = (lane < 8) ? sh_c[lane] : 0;
            int32_t wa = (lane < 8) ? sh_a[lane] : 0;
            int32_t ww = (lane < 8) ? sh_w[lane] : 0;
            #pragma unroll
            for (int delta = 1; delta < 8; delta <<= 1) {
                int32_t nc = __shfl_up_sync(0xffffffffu, wc, delta);
                int32_t na = __shfl_up_sync(0xffffffffu, wa, delta);
                int32_t nw = __shfl_up_sync(0xffffffffu, ww, delta);
                if (lane >= delta) {
                    wc += nc;
                    wa += na;
                    ww += nw;
                }
            }
            if (lane < 8) {
                sh_c[lane] = wc;
                sh_a[lane] = wa;
                sh_w[lane] = ww;
            }
        }
        __syncthreads();

        const int32_t warp_off_c = (warp_id > 0) ? sh_c[warp_id - 1] : 0;
        const int32_t warp_off_a = (warp_id > 0) ? sh_a[warp_id - 1] : 0;
        const int32_t warp_off_w = (warp_id > 0) ? sh_w[warp_id - 1] : 0;

        if (e < num_experts) {
            const int32_t exc_c = running_sum + warp_off_c + (inc_c - c);
            offsets[e] = exc_c;
            cursors[e] = exc_c;
            if (c > 0) {
                const int32_t exc_a = running_act + warp_off_a + (inc_a - is_act);
                const int32_t exc_w = running_wl + warp_off_w + (inc_w - tiles);
                active_experts[exc_a] = e;
                for (int32_t t = 0; t < tiles; ++t) {
                    wl_eid[exc_w + t] = e;
                    wl_tbase[exc_w + t] = t << tile_shift;
                }
            }
        }

        running_sum += sh_c[7];
        running_act += sh_a[7];
        running_wl += sh_w[7];
        __syncthreads();
    }

    if (tid == 0) {
        offsets[num_experts] = running_sum;
        *active_count = running_act;
        *wl_total = running_wl;
    }
}

__global__ void nc_moe_mxfp4_scatter_kernel(
    const int32_t* __restrict__ moe_ids,
    int32_t* __restrict__ cursors,
    int32_t* __restrict__ sorted_rk,
    half* __restrict__ out_act_f16,
    int32_t moe_inter,
    int32_t total_rk,
    int32_t num_experts)
{
    const int rk = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (rk < total_rk) {
        const int eid = moe_ids[rk];
        if (eid >= 0 && eid < num_experts) {
            const int pos = atomicAdd(&cursors[eid], 1);
            sorted_rk[pos] = rk;
        } else if (out_act_f16 != nullptr) {
            half* dst = out_act_f16 + (int64_t)rk * moe_inter;
            for (int i = 0; i < moe_inter; ++i) {
                dst[i] = __float2half_rn(0.0f);
            }
        }
    }
}

struct NcMoeMxfp4GroupScratch {
    int32_t* counts = nullptr;
    int32_t* offsets = nullptr;
    int32_t* cursors = nullptr;
    int32_t* active_experts = nullptr;
    int32_t* active_count = nullptr;
    int32_t* sorted_rk = nullptr;
    int32_t* wl_eid = nullptr;
    int32_t* wl_tbase = nullptr;
    int32_t* wl_total = nullptr;
    int32_t cap_experts = 0;
    int32_t cap_rk = 0;
    int32_t cap_wl = 0;
    const int32_t* last_moe_ids = nullptr;
    int32_t last_total_rk = 0;
    int32_t last_num_experts = 0;
    int32_t last_tile_m = 0;
    cudaStream_t last_stream = nullptr;
    bool valid = false;
    bool pinned_by_graph = false;
    NcMoeRetiredPtr* retired = nullptr;
};

static std::mutex g_nc_moe_group_mu;
static NcMoeMxfp4GroupScratch g_nc_moe_group_table[2][16];
static int32_t g_nc_moe_mxfp4_max_experts = 512;

static void retire_or_free_nc_moe_ptr(NcMoeMxfp4GroupScratch& s, void* ptr) {
    if (!ptr) return;
    if (s.pinned_by_graph) {
        s.retired = new NcMoeRetiredPtr{ptr, s.retired};
    } else {
        (void)cudaFree(ptr);
    }
}

static bool alloc_nc_moe_group_scratch_locked(
    NcMoeMxfp4GroupScratch& s,
    int32_t need_experts,
    int32_t need_rk,
    int32_t need_wl,
    cudaStream_t stream)
{
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing =
        (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
         cap_status != cudaStreamCaptureStatusNone);
    const bool need_experts_alloc = (s.cap_experts < need_experts ||
        !s.counts || !s.offsets || !s.cursors || !s.active_experts || !s.active_count || !s.wl_total);
    const bool need_rk_alloc = (s.cap_rk < need_rk || !s.sorted_rk);
    const bool need_wl_alloc = (s.cap_wl < need_wl || !s.wl_eid || !s.wl_tbase);
    if (!need_experts_alloc && !need_rk_alloc && !need_wl_alloc) {
        if (capturing) {
            s.pinned_by_graph = true;
        }
        return true;
    }

    if (capturing) {
        return false;
    }

    const bool has_live_ptr =
        (need_experts_alloc && (s.counts || s.offsets || s.cursors || s.active_experts || s.active_count || s.wl_total)) ||
        (need_rk_alloc && s.sorted_rk) ||
        (need_wl_alloc && (s.wl_eid || s.wl_tbase));
    if (has_live_ptr) {
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    }

    if (need_experts_alloc) {
        const int32_t alloc_e = need_experts < 512 ? 512 : need_experts;
        int32_t *n_counts = nullptr, *n_offsets = nullptr, *n_cursors = nullptr;
        int32_t *n_active_experts = nullptr, *n_active_count = nullptr, *n_wl_total = nullptr;
        if (cudaMalloc(&n_counts, (size_t)alloc_e * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&n_offsets, (size_t)(alloc_e + 1) * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&n_cursors, (size_t)alloc_e * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&n_active_experts, (size_t)alloc_e * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&n_active_count, sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&n_wl_total, sizeof(int32_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            if (n_counts) (void)cudaFree(n_counts);
            if (n_offsets) (void)cudaFree(n_offsets);
            if (n_cursors) (void)cudaFree(n_cursors);
            if (n_active_experts) (void)cudaFree(n_active_experts);
            if (n_active_count) (void)cudaFree(n_active_count);
            if (n_wl_total) (void)cudaFree(n_wl_total);
            return false;
        }
        retire_or_free_nc_moe_ptr(s, s.counts);
        retire_or_free_nc_moe_ptr(s, s.offsets);
        retire_or_free_nc_moe_ptr(s, s.cursors);
        retire_or_free_nc_moe_ptr(s, s.active_experts);
        retire_or_free_nc_moe_ptr(s, s.active_count);
        retire_or_free_nc_moe_ptr(s, s.wl_total);
        s.counts = n_counts;
        s.offsets = n_offsets;
        s.cursors = n_cursors;
        s.active_experts = n_active_experts;
        s.active_count = n_active_count;
        s.wl_total = n_wl_total;
        s.cap_experts = alloc_e;
        s.valid = false;
        s.last_moe_ids = nullptr;
    }

    if (need_rk_alloc) {
        const int32_t alloc_rk = need_rk < 32768 ? 32768 : need_rk;
        int32_t* n_sorted_rk = nullptr;
        if (cudaMalloc(&n_sorted_rk, (size_t)alloc_rk * sizeof(int32_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        retire_or_free_nc_moe_ptr(s, s.sorted_rk);
        s.sorted_rk = n_sorted_rk;
        s.cap_rk = alloc_rk;
        s.valid = false;
        s.last_moe_ids = nullptr;
    }

    if (need_wl_alloc) {
        const int32_t alloc_wl = need_wl < 4096 ? 4096 : need_wl;
        int32_t *n_wl_eid = nullptr, *n_wl_tbase = nullptr;
        if (cudaMalloc(&n_wl_eid, (size_t)alloc_wl * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&n_wl_tbase, (size_t)alloc_wl * sizeof(int32_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            if (n_wl_eid) (void)cudaFree(n_wl_eid);
            if (n_wl_tbase) (void)cudaFree(n_wl_tbase);
            return false;
        }
        retire_or_free_nc_moe_ptr(s, s.wl_eid);
        retire_or_free_nc_moe_ptr(s, s.wl_tbase);
        s.wl_eid = n_wl_eid;
        s.wl_tbase = n_wl_tbase;
        s.cap_wl = alloc_wl;
        s.valid = false;
        s.last_moe_ids = nullptr;
    }

    // Leave s.pinned_by_graph latched once captured, since partial resizes keep the other sub-buffers live.
    return true;
}

static bool prewarm_nc_moe_mxfp4_group_scratch(
    int32_t max_experts,
    int32_t max_rk,
    bool eager_pool,
    cudaStream_t stream)
{
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    const int pool = eager_pool ? 1 : 0;
    std::lock_guard<std::mutex> lock(g_nc_moe_group_mu);
    const int64_t need_wl64 = ((int64_t)max_rk + 31) / 32 + (int64_t)max_experts;
    if (need_wl64 <= 0 || need_wl64 > 0x7fffffffLL) return false;
    return alloc_nc_moe_group_scratch_locked(
        g_nc_moe_group_table[pool][dev], max_experts, max_rk, (int32_t)need_wl64, stream);
}

// Graph-safe expert-grouped multi-row decode (rows=2..15):
// Loads each active expert's w_pack ONCE and dots against up to 4 tokens in registers
// to stay <= 64 regs/thread (8 CTAs/SM occupancy, zero stack spills).
// HALF_WARP=true assigns 16 lanes/row (2 rows/warp, 8 rows/CTA) when num_groups <= 32.
template <bool HALF_WARP>
__global__ void __launch_bounds__(128, 8)
nc_moe_mxfp4_w1_grouped_decode_f16_kernel(
    const half* __restrict__ latent_in_f16,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_rk,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ active_count,
    void* const* __restrict__ w1_w_ptrs,
    void* const* __restrict__ w1_sc_ptrs,
    half* __restrict__ out_act_f16,
    int32_t top_k,
    int32_t latent_dim,
    int32_t moe_inter,
    float clamp_scale,
    float inv_clamp_scale)
{
    if ((int)blockIdx.y >= *active_count) return;
    const int eid = active_experts[blockIdx.y];
    const int start = offsets[eid];
    const int end = offsets[eid + 1];
    const int count = end - start;
    if (count <= 0) return;

    const int lane_stride = HALF_WARP ? 16 : 32;
    const int rows_per_cta = HALF_WARP ? 8 : 4;
    const int row_in_cta = HALF_WARP ? (threadIdx.x >> 4) : (threadIdx.x >> 5);
    const int lane = HALF_WARP ? (threadIdx.x & 15) : (threadIdx.x & 31);
    const int n = (int)blockIdx.x * rows_per_cta + row_in_cta;
    if (n >= moe_inter) return;

    const uint8_t* w_base = static_cast<const uint8_t*>(w1_w_ptrs[eid]);
    const uint8_t* sc_base = static_cast<const uint8_t*>(w1_sc_ptrs[eid]);
    if (!w_base || !sc_base) {
        if (lane == 0) {
            for (int t = 0; t < count; ++t) {
                const int rk = sorted_rk[start + t];
                out_act_f16[(int64_t)rk * moe_inter + n] = __float2half_rn(0.0f);
            }
        }
        return;
    }

    const int num_groups = latent_dim >> 5;
    const int64_t x_stride_u4 = (int64_t)(latent_dim >> 3);
    const uint4* x_base_u4 = reinterpret_cast<const uint4*>(latent_in_f16);
    const uint4* w_row_u4 = reinterpret_cast<const uint4*>(
        w_base + (int64_t)n * (latent_dim >> 1));
    const uint8_t* sc_row = sc_base + (int64_t)n * num_groups;

    for (int t_base = 0; t_base < count; t_base += 4) {
        const int tile_m = (count - t_base < 4) ? (count - t_base) : 4;
        int32_t rows_idx[4];
        float acc[4];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            rows_idx[m] = (m < tile_m) ? (sorted_rk[start + t_base + m] / top_k) : 0;
            acc[m] = 0.0f;
        }

        for (int g = lane; g < num_groups; g += lane_stride) {
            const uint4 w_pack = nc_mxfp4_ld_evict_first_u32x4(&w_row_u4[g]);
            const float sc = nc_ue8m0_to_f32(nc_mxfp4_ld_evict_first_u8(&sc_row[g]));
            const int x_off = g * 4;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < tile_m) {
                    const uint4* xp = x_base_u4 + (int64_t)rows_idx[m] * x_stride_u4 + x_off;
                    float g_sum = nc_mxfp4_dot8(w_pack.x, xp[0]);
                    g_sum += nc_mxfp4_dot8(w_pack.y, xp[1]);
                    g_sum += nc_mxfp4_dot8(w_pack.z, xp[2]);
                    g_sum += nc_mxfp4_dot8(w_pack.w, xp[3]);
                    acc[m] = fmaf(g_sum, sc, acc[m]);
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < tile_m) {
                const float sum = HALF_WARP
                    ? nc_mxfp4_halfwarp_reduce_sum_masked(acc[m])
                    : nc_mxfp4_warp_reduce_sum(acc[m]);
                if (lane == 0) {
                    const float y = nc_mxfp4_relu_tanh2(sum, clamp_scale, inv_clamp_scale);
                    const int rk = sorted_rk[start + t_base + m];
                    out_act_f16[(int64_t)rk * moe_inter + n] = __float2half_rn(y);
                }
            }
        }
    }
}

__device__ __forceinline__ void nc_mxfp4_accum4_group(
    uint4 w_pack,
    uint8_t sc_u8,
    const uint4* __restrict__ x_base_u4,
    int64_t x_stride_u4,
    const int32_t rks[4],
    int tile_m,
    int x_off,
    float acc[4])
{
    const float sc = nc_ue8m0_to_f32(sc_u8);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < tile_m) {
            const uint4* xp = x_base_u4 + (int64_t)rks[m] * x_stride_u4 + x_off;
            float g_sum = nc_mxfp4_dot8(w_pack.x, xp[0]);
            g_sum += nc_mxfp4_dot8(w_pack.y, xp[1]);
            g_sum += nc_mxfp4_dot8(w_pack.z, xp[2]);
            g_sum += nc_mxfp4_dot8(w_pack.w, xp[3]);
            acc[m] = fmaf(g_sum, sc, acc[m]);
        }
    }
}

__global__ void __launch_bounds__(128, 6)
nc_moe_mxfp4_w2_grouped_decode_f32_kernel(
    const half* __restrict__ act_in_f16,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_rk,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ active_count,
    const float* __restrict__ moe_weights,
    void* const* __restrict__ w2_w_ptrs,
    void* const* __restrict__ w2_sc_ptrs,
    float* __restrict__ out_sum_f32,
    int32_t moe_inter,
    int32_t latent_dim,
    int32_t split_k)
{
    if ((int)blockIdx.y >= *active_count) return;
    const int eid = active_experts[blockIdx.y];
    const int start = offsets[eid];
    const int end = offsets[eid + 1];
    const int count = end - start;
    if (count <= 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = (int)blockIdx.x * 4 + warp_id;
    if (n >= latent_dim) return;

    const uint8_t* w_base = static_cast<const uint8_t*>(w2_w_ptrs[eid]);
    const uint8_t* sc_base = static_cast<const uint8_t*>(w2_sc_ptrs[eid]);
    const int num_groups = moe_inter >> 5;
    const int groups_per_split = (num_groups + split_k - 1) / split_k;
    const int g_start = (int)blockIdx.z * groups_per_split;
    if (!w_base || !sc_base || g_start >= num_groups) {
        if (lane == 0) {
            for (int t = 0; t < count; ++t) {
                const int rk = sorted_rk[start + t];
                nc_mxfp4_store_det_f32(
                    out_sum_f32, ((int64_t)rk * split_k + (int64_t)blockIdx.z) * latent_dim + n, 0.0f);
            }
        }
        return;
    }
    int g_end = g_start + groups_per_split;
    if (g_end > num_groups) g_end = num_groups;

    const int64_t x_stride_u4 = (int64_t)(moe_inter >> 3);
    const uint4* x_base_u4 = reinterpret_cast<const uint4*>(act_in_f16);
    const uint4* w_row_u4 = reinterpret_cast<const uint4*>(
        w_base + (int64_t)n * (moe_inter >> 1));
    const uint8_t* sc_row = sc_base + (int64_t)n * num_groups;

    for (int t_base = 0; t_base < count; t_base += 4) {
        const int tile_m = (count - t_base < 4) ? (count - t_base) : 4;
        int32_t rks[4];
        float acc[4];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            rks[m] = (m < tile_m) ? sorted_rk[start + t_base + m] : 0;
            acc[m] = 0.0f;
        }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
        int g = g_start + lane;
        if (g < g_end) {
            uint4 w_cur = nc_mxfp4_ld_evict_first_u32x4(&w_row_u4[g]);
            uint8_t s_cur = nc_mxfp4_ld_evict_first_u8(&sc_row[g]);
            for (; g + 32 < g_end; g += 32) {
                const uint4 w_next = nc_mxfp4_ld_evict_first_u32x4(&w_row_u4[g + 32]);
                const uint8_t s_next = nc_mxfp4_ld_evict_first_u8(&sc_row[g + 32]);
                nc_mxfp4_accum4_group(w_cur, s_cur, x_base_u4, x_stride_u4, rks, tile_m, g * 4, acc);
                w_cur = w_next;
                s_cur = s_next;
            }
            nc_mxfp4_accum4_group(w_cur, s_cur, x_base_u4, x_stride_u4, rks, tile_m, g * 4, acc);
        }
#else
        // Without native e2m1x2->f16x2 conversion, double-buffering w_next/s_next spills under launch_bounds.
        for (int g = g_start + lane; g < g_end; g += 32) {
            const uint4 w_cur = nc_mxfp4_ld_evict_first_u32x4(&w_row_u4[g]);
            const uint8_t s_cur = nc_mxfp4_ld_evict_first_u8(&sc_row[g]);
            nc_mxfp4_accum4_group(w_cur, s_cur, x_base_u4, x_stride_u4, rks, tile_m, g * 4, acc);
        }
#endif

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < tile_m) {
                const float sum = nc_mxfp4_warp_reduce_sum(acc[m]);
                if (lane == 0) {
                    const int rk = rks[m];
                    const float wt = moe_weights[rk];
                    nc_mxfp4_store_det_f32(
                        out_sum_f32,
                        ((int64_t)rk * split_k + (int64_t)blockIdx.z) * latent_dim + n,
                        (wt != 0.0f) ? (sum * wt) : 0.0f);
                }
            }
        }
    }
}
}  // namespace
namespace es_nc_mxfp4 {
float* get_f32_scratch(
    size_t need_floats,
    bool eager_pool,
    cudaStream_t stream) {
    const int pool = eager_pool ? 1 : 0;
    size_t alloc_floats = need_floats < 131072u ? 131072u : need_floats;
    static std::mutex s_mu[2];
    static es_internal::EsStreamBufSlot s_slots[2][es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_ret[2][es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<float>(
        s_slots[pool], s_ret[pool], s_mu[pool], nullptr, 0u, alloc_floats, false, stream);
}

bool ensure_group(
    const int32_t* moe_ids,
    int32_t total_rk,
    int32_t num_experts,
    int32_t tile_m,
    bool eager_pool,
    cudaStream_t stream,
    bool allow_reuse,
    half* out_act_f16,
    int32_t moe_inter,
    NcMoeGroupView* out_view)
{
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    const int pool = eager_pool ? 1 : 0;
    std::lock_guard<std::mutex> lock(g_nc_moe_group_mu);
    NcMoeMxfp4GroupScratch& s = g_nc_moe_group_table[pool][dev];

    if (allow_reuse && s.valid &&
        s.last_moe_ids == moe_ids &&
        s.last_total_rk == total_rk &&
        s.last_num_experts == num_experts &&
        s.last_tile_m == tile_m &&
        s.last_stream == stream &&
        s.offsets != nullptr && s.sorted_rk != nullptr &&
        s.active_experts != nullptr && s.active_count != nullptr &&
        s.wl_eid != nullptr && s.wl_tbase != nullptr && s.wl_total != nullptr) {
        out_view->offsets = s.offsets;
        out_view->sorted_rk = s.sorted_rk;
        out_view->active_experts = s.active_experts;
        out_view->active_count = s.active_count;
        out_view->wl_eid = s.wl_eid;
        out_view->wl_tbase = s.wl_tbase;
        out_view->wl_total = s.wl_total;
        out_view->tile_m = tile_m;
        s.valid = false;
        s.last_moe_ids = nullptr;
        return true;
    }

    if (num_experts > g_nc_moe_mxfp4_max_experts) {
        g_nc_moe_mxfp4_max_experts = num_experts;
    }
    const int32_t tile_shift = tile_m_to_shift(tile_m);
    const int32_t tile_mask = (1 << tile_shift) - 1;
    const int32_t need_wl = ((total_rk + tile_mask) >> tile_shift) + num_experts;
    if (!alloc_nc_moe_group_scratch_locked(s, num_experts, total_rk, need_wl, stream)) {
        return false;
    }

    if (cudaMemsetAsync(s.counts, 0, (size_t)num_experts * sizeof(int32_t), stream) != cudaSuccess) {
        s.valid = false;
        return false;
    }
    const uint32_t blk = 256u;
    const uint32_t grd = (uint32_t)((total_rk + (int32_t)blk - 1) / (int32_t)blk);
    nc_moe_mxfp4_count_kernel<<<grd, blk, 0, stream>>>(moe_ids, s.counts, total_rk, num_experts);
    nc_moe_mxfp4_prefix_sum_worklist_kernel<<<1, 256, 0, stream>>>(
        s.counts, s.offsets, s.cursors,
        s.active_experts, s.active_count,
        s.wl_eid, s.wl_tbase, s.wl_total,
        num_experts, tile_shift, tile_mask);
    nc_moe_mxfp4_scatter_kernel<<<grd, blk, 0, stream>>>(
        moe_ids, s.cursors, s.sorted_rk, out_act_f16, moe_inter, total_rk, num_experts);
    if (cudaGetLastError() != cudaSuccess) {
        s.valid = false;
        return false;
    }

    s.last_moe_ids = moe_ids;
    s.last_total_rk = total_rk;
    s.last_num_experts = num_experts;
    s.last_tile_m = tile_m;
    s.last_stream = stream;
    s.valid = true;
    out_view->offsets = s.offsets;
    out_view->sorted_rk = s.sorted_rk;
    out_view->active_experts = s.active_experts;
    out_view->active_count = s.active_count;
    out_view->wl_eid = s.wl_eid;
    out_view->wl_tbase = s.wl_tbase;
    out_view->wl_total = s.wl_total;
    out_view->tile_m = tile_m;
    return true;
}

bool prewarm_scratch(int32_t max_rows, int32_t latent_dim, cudaStream_t stream) {
    const int64_t rk64 = (int64_t)max_rows * 16;
    const size_t split_factor = (max_rows <= 64) ? 4u : 1u;
    const size_t base_floats = (size_t)max_rows * (size_t)latent_dim;
    size_t need_floats = base_floats;
    if (split_factor <= kMaxDetPartialsFloats / 16u &&
        base_floats <= kMaxDetPartialsFloats / (16u * split_factor)) {
        need_floats = base_floats * 16u * split_factor;
    }
    if (!get_f32_scratch(need_floats, false, stream)) return false;
    const int32_t max_rk = (rk64 < 32768) ? 32768 : (int32_t)rk64;
    int32_t max_experts = 512;
    {
        std::lock_guard<std::mutex> lock(g_nc_moe_group_mu);
        if (g_nc_moe_mxfp4_max_experts > max_experts) max_experts = g_nc_moe_mxfp4_max_experts;
    }
    return prewarm_nc_moe_mxfp4_group_scratch(max_experts, max_rk, false, stream);
}
void launch_w1_decode1(
    dim3 grid, dim3 block, size_t smem_bytes, cudaStream_t cu_stream, int32_t use_smem,
    const half* latent_in_f16, const int32_t* moe_ids, void* const* w1_w_ptrs,
    void* const* w1_sc_ptrs, half* out_act_f16, int32_t num_experts, int32_t latent_dim,
    int32_t moe_inter, float clamp_scale) {
    if (use_smem) {
        nc_moe_mxfp4_w1_decode1_f16_kernel<true><<<grid, block, smem_bytes, cu_stream>>>(
            latent_in_f16, moe_ids, w1_w_ptrs, w1_sc_ptrs, out_act_f16, num_experts, latent_dim, moe_inter, clamp_scale);
    } else {
        nc_moe_mxfp4_w1_decode1_f16_kernel<false><<<grid, block, 0, cu_stream>>>(
            latent_in_f16, moe_ids, w1_w_ptrs, w1_sc_ptrs, out_act_f16, num_experts, latent_dim, moe_inter, clamp_scale);
    }
}
void launch_w2_decode1(
    dim3 grid, dim3 block, cudaStream_t cu_stream,
    const half* act_in_f16, const int32_t* moe_ids, const float* moe_weights,
    void* const* w2_w_ptrs, void* const* w2_sc_ptrs, half* out_sum_f16,
    int32_t top_k, int32_t num_experts, int32_t moe_inter, int32_t latent_dim) {
    nc_moe_mxfp4_w2_decode1_f16_kernel<<<grid, block, 0, cu_stream>>>(
        act_in_f16, moe_ids, moe_weights, w2_w_ptrs, w2_sc_ptrs, out_sum_f16, top_k, num_experts, moe_inter, latent_dim);
}
void launch_w1_grouped_decode(
    dim3 grid, dim3 block, cudaStream_t cu_stream, bool half_warp,
    const half* latent_in_f16, const NcMoeGroupView& grp, void* const* w1_w_ptrs,
    void* const* w1_sc_ptrs, half* out_act_f16, int32_t top_k, int32_t latent_dim,
    int32_t moe_inter, float clamp_scale, float inv_clamp_scale) {
    if (half_warp) {
        nc_moe_mxfp4_w1_grouped_decode_f16_kernel<true><<<grid, block, 0, cu_stream>>>(
            latent_in_f16, grp.offsets, grp.sorted_rk, grp.active_experts, grp.active_count,
            w1_w_ptrs, w1_sc_ptrs, out_act_f16, top_k, latent_dim, moe_inter, clamp_scale, inv_clamp_scale);
    } else {
        nc_moe_mxfp4_w1_grouped_decode_f16_kernel<false><<<grid, block, 0, cu_stream>>>(
            latent_in_f16, grp.offsets, grp.sorted_rk, grp.active_experts, grp.active_count,
            w1_w_ptrs, w1_sc_ptrs, out_act_f16, top_k, latent_dim, moe_inter, clamp_scale, inv_clamp_scale);
    }
}
void launch_w2_grouped_decode(
    dim3 grid, dim3 block, cudaStream_t cu_stream,
    const half* act_in_f16, const NcMoeGroupView& grp, const float* moe_weights,
    void* const* w2_w_ptrs, void* const* w2_sc_ptrs, float* scratch,
    int32_t moe_inter, int32_t latent_dim, int32_t split_k) {
    nc_moe_mxfp4_w2_grouped_decode_f32_kernel<<<grid, block, 0, cu_stream>>>(
        act_in_f16, grp.offsets, grp.sorted_rk, grp.active_experts, grp.active_count,
        moe_weights, w2_w_ptrs, w2_sc_ptrs, scratch, moe_inter, latent_dim, split_k);
}
void launch_w2_det_reduce_f32_to_f16(
    cudaStream_t cu_stream, const float* partials, const int32_t* moe_ids,
    half* out_sum_f16, int32_t rows, int32_t top_k, int32_t split_k,
    int32_t num_experts, int32_t latent_dim) {
    const bool vec4_ok = ((latent_dim & 3) == 0) &&
        (((uintptr_t)partials & 15u) == 0u) &&
        (((uintptr_t)out_sum_f16 & 7u) == 0u);
    const bool vec2_ok = !vec4_ok && ((latent_dim & 1) == 0) &&
        (((uintptr_t)partials & 7u) == 0u) &&
        (((uintptr_t)out_sum_f16 & 3u) == 0u);
    const int32_t work_items = vec4_ok ? (latent_dim >> 2) : (vec2_ok ? (latent_dim >> 1) : latent_dim);
    const uint32_t blk = (vec4_ok && rows <= 16) ? 128u : 256u;
    const uint32_t gx = (uint32_t)((work_items + (int32_t)blk - 1) / (int32_t)blk);
    const uint32_t gy = (uint32_t)(rows < 65535 ? rows : 65535);
    if (split_k == 1) {
        if (vec4_ok) {
            nc_moe_mxfp4_det_reduce_f32_to_f16_kernel<true, 4><<<dim3(gx, gy), blk, 0, cu_stream>>>(
                partials, moe_ids, out_sum_f16, rows, top_k, 1, num_experts, latent_dim);
        } else if (vec2_ok) {
            nc_moe_mxfp4_det_reduce_f32_to_f16_kernel<true, 2><<<dim3(gx, gy), blk, 0, cu_stream>>>(
                partials, moe_ids, out_sum_f16, rows, top_k, 1, num_experts, latent_dim);
        } else {
            nc_moe_mxfp4_det_reduce_f32_to_f16_kernel<true, 1><<<dim3(gx, gy), blk, 0, cu_stream>>>(
                partials, moe_ids, out_sum_f16, rows, top_k, 1, num_experts, latent_dim);
        }
    } else if (vec4_ok) {
        nc_moe_mxfp4_det_reduce_f32_to_f16_kernel<false, 4><<<dim3(gx, gy), blk, 0, cu_stream>>>(
            partials, moe_ids, out_sum_f16, rows, top_k, split_k, num_experts, latent_dim);
    } else if (vec2_ok) {
        nc_moe_mxfp4_det_reduce_f32_to_f16_kernel<false, 2><<<dim3(gx, gy), blk, 0, cu_stream>>>(
            partials, moe_ids, out_sum_f16, rows, top_k, split_k, num_experts, latent_dim);
    } else {
        nc_moe_mxfp4_det_reduce_f32_to_f16_kernel<false, 1><<<dim3(gx, gy), blk, 0, cu_stream>>>(
            partials, moe_ids, out_sum_f16, rows, top_k, split_k, num_experts, latent_dim);
    }
}
}  // namespace es_nc_mxfp4
