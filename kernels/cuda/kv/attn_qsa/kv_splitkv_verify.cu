#include "common/es_pdl.cuh"
#include "es_kernels/kv_attn.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

static constexpr int kMaxVerifyLen = 64;
static constexpr int kMaxHeadDim = 256;
static constexpr int kMaxPrefixSplits = 170;
static constexpr int kBkTile = 16;
static constexpr int kStage1Warps = 4;
static constexpr int kStage1Threads = kStage1Warps * 32;  // 128
static constexpr float kLog2E = 1.4426950408889634f;
static constexpr float kLn2 = 0.6931471805599453f;
static constexpr float SPLITKV_LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float splitkv_ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, uint32_t addr) {
    asm volatile(
        "ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_half2_u32(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
#endif

// Stage 1 (Tensor-Core MMA): GQA-packed (G * L) Split-KV verify attention.
// Each warp owns 16 packed query rows; all warps share K/V tiles [16, kD] in SMEM
// with kStride = kD + 8 for bank-conflict-free ldmatrix loads.
template <int kD, int kWarps>
__global__ void kv_gqa_splitkv_verify_stage1_mma_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_prefix,
    const half* __restrict__ v_prefix,
    const half* __restrict__ k_verify,
    const half* __restrict__ v_verify,
    const uint64_t* __restrict__ d_tree_mask,
    float* __restrict__ d_split_out,
    float* __restrict__ d_split_lse,
    int32_t verify_len,
    int32_t prefix_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t num_prefix_splits,
    float sm_scale)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kThreads = kWarps * 32;
    constexpr int kStride = kD + 8;
    constexpr int kStrideV8 = kStride >> 3;
    constexpr int kDV8 = kD >> 3;
    constexpr int kNTilesO = kD >> 3;
    constexpr float kPScale = 32768.0f;
    constexpr float kPInvScale = 1.0f / 32768.0f;

    extern __shared__ half smem_buf[];
    half* s_k = smem_buf;                                   // [16, kStride]
    half* s_v = s_k + kBkTile * kStride;                    // [16, kStride]
    half* s_q = s_v + kBkTile * kStride;                    // [kWarps * 16, kStride]

    const int kv_h = static_cast<int>(blockIdx.x);
    const int split_idx = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;

    const int G = num_q_heads / num_kv_heads;
    const int total_rows = G * verify_len;
    const int total_splits = num_prefix_splits + 1;
    const bool is_verify_split = (split_idx == num_prefix_splits);
    const float kScaleLog2 = sm_scale * kLog2E;

    int tok_start = 0;
    int tok_end = 0;
    const half* k_src = nullptr;
    const half* v_src = nullptr;
    const int64_t kv_seq_stride = (int64_t)num_kv_heads * kD;

    if (is_verify_split) {
        tok_start = 0;
        tok_end = verify_len;
        k_src = k_verify + static_cast<size_t>(b) * verify_len * kv_seq_stride;
        v_src = v_verify + static_cast<size_t>(b) * verify_len * kv_seq_stride;
    } else {
        if (prefix_len > 0 && num_prefix_splits > 0) {
            int chunk = (prefix_len + num_prefix_splits - 1) / num_prefix_splits;
            tok_start = split_idx * chunk;
            tok_end = tok_start + chunk;
            if (tok_start > prefix_len) tok_start = prefix_len;
            if (tok_end > prefix_len) tok_end = prefix_len;
        }
        k_src = k_prefix + static_cast<size_t>(b) * prefix_len * kv_seq_stride;
        v_src = v_prefix + static_cast<size_t>(b) * prefix_len * kv_seq_stride;
    }

    const int num_k_toks = tok_end - tok_start;
    const half* q_batch = q + static_cast<size_t>(b) * verify_len * num_q_heads * kD;
    float* out_base = d_split_out +
                      (static_cast<size_t>(b) * total_splits + split_idx) *
                          static_cast<size_t>(verify_len) * num_q_heads * kD;
    float* lse_base = d_split_lse +
                      (static_cast<size_t>(b) * total_splits + split_idx) *
                          static_cast<size_t>(verify_len) * num_q_heads;

    const bool vec8_kv_ok = ((reinterpret_cast<uintptr_t>(k_src) & 15) == 0) &&
                            ((reinterpret_cast<uintptr_t>(v_src) & 15) == 0);
    const bool vec8_q_ok = ((reinterpret_cast<uintptr_t>(q_batch) & 15) == 0);

    es_internal::es_pdl_wait();

    if (num_k_toks <= 0) {
        for (int row = warp_id; row < total_rows; row += kWarps) {
            const int g = row / verify_len;
            const int l = row - g * verify_len;
            const int qh = kv_h * G + g;
            float* o_ptr = out_base + (static_cast<size_t>(l) * num_q_heads + qh) * kD;
            for (int d = lane; d < kD; d += 32) {
                o_ptr[d] = 0.0f;
            }
            if (lane == 0) {
                lse_base[static_cast<size_t>(l) * num_q_heads + qh] = -INFINITY;
            }
        }
        es_internal::es_pdl_trigger();
        return;
    }

    const int rows_per_pass = kWarps * 16;
    const int num_row_passes = (total_rows + rows_per_pass - 1) / rows_per_pass;
    half* s_q_warp = s_q + warp_id * 16 * kStride;

    for (int pass = 0; pass < num_row_passes; ++pass) {
        const int pass_row_base = pass * rows_per_pass;
        const int warp_row_base = pass_row_base + warp_id * 16;

        // Cooperatively load [rows_per_pass, kD] of Q into s_q with kStride padding.
        if (vec8_q_ok) {
            const int total_v8 = rows_per_pass * kDV8;
            uint4* sq4 = reinterpret_cast<uint4*>(s_q);
            const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
            for (int idx = tid; idx < total_v8; idx += kThreads) {
                int r_loc = idx / kDV8;
                int d8 = idx - r_loc * kDV8;
                int row = pass_row_base + r_loc;
                if (row < total_rows) {
                    int g = row / verify_len;
                    int l = row - g * verify_len;
                    int qh = kv_h * G + g;
                    const half* q_ptr = q_batch + (static_cast<size_t>(l) * num_q_heads + qh) * kD + (d8 << 3);
                    sq4[r_loc * kStrideV8 + d8] = *reinterpret_cast<const uint4*>(q_ptr);
                } else {
                    sq4[r_loc * kStrideV8 + d8] = zero4;
                }
            }
        } else {
            const int total_elems = rows_per_pass * kD;
            for (int idx = tid; idx < total_elems; idx += kThreads) {
                int r_loc = idx / kD;
                int d = idx - r_loc * kD;
                int row = pass_row_base + r_loc;
                if (row < total_rows) {
                    int g = row / verify_len;
                    int l = row - g * verify_len;
                    int qh = kv_h * G + g;
                    s_q[r_loc * kStride + d] = q_batch[(static_cast<size_t>(l) * num_q_heads + qh) * kD + d];
                } else {
                    s_q[r_loc * kStride + d] = __float2half_rn(0.0f);
                }
            }
        }

        const int row0 = warp_row_base + group_id;
        const int row1 = warp_row_base + group_id + 8;
        const bool row0_valid = (row0 < total_rows);
        const bool row1_valid = (row1 < total_rows);

        uint64_t mask0 = ~0ULL;
        uint64_t mask1 = ~0ULL;
        if (is_verify_split) {
            if (row0_valid) {
                int l0 = row0 % verify_len;
                mask0 = d_tree_mask ? d_tree_mask[static_cast<size_t>(b) * verify_len + l0]
                                    : ((l0 == 63) ? ~0ULL : ((1ULL << (l0 + 1)) - 1ULL));
            }
            if (row1_valid) {
                int l1 = row1 % verify_len;
                mask1 = d_tree_mask ? d_tree_mask[static_cast<size_t>(b) * verify_len + l1]
                                    : ((l1 == 63) ? ~0ULL : ((1ULL << (l1 + 1)) - 1ULL));
            }
        }

        float o_acc[kNTilesO][4];
        #pragma unroll
        for (int j = 0; j < kNTilesO; ++j) {
            o_acc[j][0] = 0.0f;
            o_acc[j][1] = 0.0f;
            o_acc[j][2] = 0.0f;
            o_acc[j][3] = 0.0f;
        }
        float m_i0 = -INFINITY;
        float m_i1 = -INFINITY;
        float l_i0 = 0.0f;
        float l_i1 = 0.0f;

        __syncthreads();

        const int q_ld_row = lane & 15;
        const int q_ld_col_off = (lane >> 4) << 3;
        const int k_ld_row = (lane & 7) + ((lane >> 4) << 3);
        const int k_ld_col_off = ((lane >> 3) & 1) << 3;
        const int v_ld_row = lane & 15;

        for (int t0 = 0; t0 < num_k_toks; t0 += kBkTile) {
            const int tile_len = ((num_k_toks - t0) < kBkTile) ? (num_k_toks - t0) : kBkTile;

            if (vec8_kv_ok) {
                const int total_v8 = kBkTile * kDV8;
                uint4* sk4 = reinterpret_cast<uint4*>(s_k);
                uint4* sv4 = reinterpret_cast<uint4*>(s_v);
                const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                for (int idx = tid; idx < total_v8; idx += kThreads) {
                    int k_loc = idx / kDV8;
                    int d8 = idx - k_loc * kDV8;
                    if (k_loc < tile_len) {
                        int k_tok = tok_start + t0 + k_loc;
                        size_t kv_off = static_cast<size_t>(k_tok) * kv_seq_stride +
                                        static_cast<size_t>(kv_h) * kD + (d8 << 3);
                        sk4[k_loc * kStrideV8 + d8] = __ldcs(reinterpret_cast<const uint4*>(k_src + kv_off));
                        sv4[k_loc * kStrideV8 + d8] = __ldcs(reinterpret_cast<const uint4*>(v_src + kv_off));
                    } else {
                        sk4[k_loc * kStrideV8 + d8] = zero4;
                        sv4[k_loc * kStrideV8 + d8] = zero4;
                    }
                }
            } else {
                const int total_elems = kBkTile * kD;
                for (int idx = tid; idx < total_elems; idx += kThreads) {
                    int k_loc = idx / kD;
                    int d = idx - k_loc * kD;
                    if (k_loc < tile_len) {
                        int k_tok = tok_start + t0 + k_loc;
                        size_t kv_off = static_cast<size_t>(k_tok) * kv_seq_stride +
                                        static_cast<size_t>(kv_h) * kD + d;
                        s_k[k_loc * kStride + d] = __ldcs(k_src + kv_off);
                        s_v[k_loc * kStride + d] = __ldcs(v_src + kv_off);
                    } else {
                        s_k[k_loc * kStride + d] = __float2half_rn(0.0f);
                        s_v[k_loc * kStride + d] = __float2half_rn(0.0f);
                    }
                }
            }
            __syncthreads();

            // S = Q * K^T : [16, 16] via two m16n8k16 N-tiles.
            float s0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            float s1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

            #pragma unroll
            for (int k0 = 0; k0 < kD; k0 += 16) {
                uint32_t a0, a1, a2, a3;
                uint32_t b00, b01, b10, b11;
                ldmatrix_x4(a0, a1, a2, a3,
                            smem_u32addr(s_q_warp + q_ld_row * kStride + k0 + q_ld_col_off));
                ldmatrix_x4(b00, b01, b10, b11,
                            smem_u32addr(s_k + k_ld_row * kStride + k0 + k_ld_col_off));
                mma_m16n8k16_f32_f16(s0[0], s0[1], s0[2], s0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(s1[0], s1[1], s1[2], s1[3], a0, a1, a2, a3, b10, b11);
            }

            // Scale to log2 space and apply tile-bounds + causal/tree mask.
            const int c0 = 2 * tid_in_group;
            const int c1 = c0 + 1;
            const int c2 = 8 + c0;
            const int c3 = 8 + c1;

            auto mask_score = [&](float val, int col, uint64_t mbits) -> float {
                if (col >= tile_len) return -INFINITY;
                if (is_verify_split && (((mbits >> (t0 + col)) & 1ULL) == 0ULL)) {
                    return -INFINITY;
                }
                return val * kScaleLog2;
            };

            s0[0] = mask_score(s0[0], c0, mask0);
            s0[1] = mask_score(s0[1], c1, mask0);
            s1[0] = mask_score(s1[0], c2, mask0);
            s1[1] = mask_score(s1[1], c3, mask0);

            s0[2] = mask_score(s0[2], c0, mask1);
            s0[3] = mask_score(s0[3], c1, mask1);
            s1[2] = mask_score(s1[2], c2, mask1);
            s1[3] = mask_score(s1[3], c3, mask1);

            // Online softmax (log2) for row0 and row1 across 4-thread groups.
            float m_tile0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 1));
            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 2));

            float alpha0 = 1.0f;
            float p00 = 0.0f, p01 = 0.0f, p02 = 0.0f, p03 = 0.0f;
            if (m_tile0 > -INFINITY) {
                float m_new0 = fmaxf(m_i0, m_tile0);
                alpha0 = (m_i0 == -INFINITY) ? 0.0f : exp2f(m_i0 - m_new0);
                p00 = (s0[0] == -INFINITY) ? 0.0f : exp2f(s0[0] - m_new0);
                p01 = (s0[1] == -INFINITY) ? 0.0f : exp2f(s0[1] - m_new0);
                p02 = (s1[0] == -INFINITY) ? 0.0f : exp2f(s1[0] - m_new0);
                p03 = (s1[1] == -INFINITY) ? 0.0f : exp2f(s1[1] - m_new0);
                float l_tile0 = (p00 + p01) + (p02 + p03);
                l_tile0 += __shfl_xor_sync(0xFFFFFFFFu, l_tile0, 1);
                l_tile0 += __shfl_xor_sync(0xFFFFFFFFu, l_tile0, 2);
                l_i0 = l_i0 * alpha0 + l_tile0;
                m_i0 = m_new0;
            }

            float m_tile1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 1));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 2));

            float alpha1 = 1.0f;
            float p10 = 0.0f, p11 = 0.0f, p12 = 0.0f, p13 = 0.0f;
            if (m_tile1 > -INFINITY) {
                float m_new1 = fmaxf(m_i1, m_tile1);
                alpha1 = (m_i1 == -INFINITY) ? 0.0f : exp2f(m_i1 - m_new1);
                p10 = (s0[2] == -INFINITY) ? 0.0f : exp2f(s0[2] - m_new1);
                p11 = (s0[3] == -INFINITY) ? 0.0f : exp2f(s0[3] - m_new1);
                p12 = (s1[2] == -INFINITY) ? 0.0f : exp2f(s1[2] - m_new1);
                p13 = (s1[3] == -INFINITY) ? 0.0f : exp2f(s1[3] - m_new1);
                float l_tile1 = (p10 + p11) + (p12 + p13);
                l_tile1 += __shfl_xor_sync(0xFFFFFFFFu, l_tile1, 1);
                l_tile1 += __shfl_xor_sync(0xFFFFFFFFu, l_tile1, 2);
                l_i1 = l_i1 * alpha1 + l_tile1;
                m_i1 = m_new1;
            }

            const uint32_t pa0 = pack_half2_u32(p00 * kPScale, p01 * kPScale);
            const uint32_t pa1 = pack_half2_u32(p10 * kPScale, p11 * kPScale);
            const uint32_t pa2 = pack_half2_u32(p02 * kPScale, p03 * kPScale);
            const uint32_t pa3 = pack_half2_u32(p12 * kPScale, p13 * kPScale);

            #pragma unroll
            for (int j = 0; j < kNTilesO; ++j) {
                o_acc[j][0] *= alpha0;
                o_acc[j][1] *= alpha0;
                o_acc[j][2] *= alpha1;
                o_acc[j][3] *= alpha1;
                uint32_t vb0, vb1;
                ldmatrix_x2_trans(vb0, vb1,
                                  smem_u32addr(s_v + v_ld_row * kStride + (j << 3)));
                mma_m16n8k16_f32_f16(
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3],
                    pa0, pa1, pa2, pa3, vb0, vb1);
            }

            __syncthreads();
        }

        // Write normalized FP32 split output + natural-log LSE.
        if (row0_valid) {
            const int g0 = row0 / verify_len;
            const int l0 = row0 - g0 * verify_len;
            const int qh0 = kv_h * G + g0;
            float* o_ptr0 = out_base + (static_cast<size_t>(l0) * num_q_heads + qh0) * kD;
            const float inv_l0 = (l_i0 > 0.0f) ? (__fdividef(1.0f, l_i0) * kPInvScale) : 0.0f;
            #pragma unroll
            for (int j = 0; j < kNTilesO; ++j) {
                int d0 = (j << 3) + 2 * tid_in_group;
                o_ptr0[d0] = o_acc[j][0] * inv_l0;
                o_ptr0[d0 + 1] = o_acc[j][1] * inv_l0;
            }
            if (tid_in_group == 0) {
                lse_base[static_cast<size_t>(l0) * num_q_heads + qh0] =
                    (l_i0 > 0.0f) ? (m_i0 * kLn2 + logf(l_i0)) : -INFINITY;
            }
        }
        if (row1_valid) {
            const int g1 = row1 / verify_len;
            const int l1 = row1 - g1 * verify_len;
            const int qh1 = kv_h * G + g1;
            float* o_ptr1 = out_base + (static_cast<size_t>(l1) * num_q_heads + qh1) * kD;
            const float inv_l1 = (l_i1 > 0.0f) ? (__fdividef(1.0f, l_i1) * kPInvScale) : 0.0f;
            #pragma unroll
            for (int j = 0; j < kNTilesO; ++j) {
                int d0 = (j << 3) + 2 * tid_in_group;
                o_ptr1[d0] = o_acc[j][2] * inv_l1;
                o_ptr1[d0 + 1] = o_acc[j][3] * inv_l1;
            }
            if (tid_in_group == 0) {
                lse_base[static_cast<size_t>(l1) * num_q_heads + qh1] =
                    (l_i1 > 0.0f) ? (m_i1 * kLn2 + logf(l_i1)) : -INFINITY;
            }
        }
    }
    es_internal::es_pdl_trigger();
#endif
}

// Stage 1: GQA-packed (G * L) Split-KV verify attention.
// Grid: (num_kv_heads, num_prefix_splits + 1, bsz)
// Split s in [0, num_prefix_splits): attends all G*L query rows to a slice of prefix K/V.
// Split s == num_prefix_splits: dedicated L x L draft-to-draft split with causal or tree bitmask.
__global__ void kv_gqa_splitkv_verify_stage1_kernel(
    const half* __restrict__ q,          // [bsz, L, num_q_heads, head_dim]
    const half* __restrict__ k_prefix,   // [bsz, prefix_len, num_kv_heads, head_dim]
    const half* __restrict__ v_prefix,   // [bsz, prefix_len, num_kv_heads, head_dim]
    const half* __restrict__ k_verify,   // [bsz, L, num_kv_heads, head_dim]
    const half* __restrict__ v_verify,   // [bsz, L, num_kv_heads, head_dim]
    const uint64_t* __restrict__ d_tree_mask,  // optional [bsz, L] bitmask
    float* __restrict__ d_split_out,     // [bsz, total_splits, L, num_q_heads, head_dim]
    float* __restrict__ d_split_lse,     // [bsz, total_splits, L, num_q_heads]
    int32_t verify_len,
    int32_t prefix_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t num_prefix_splits,
    float sm_scale)
{
    extern __shared__ half smem_kv[];
    half* s_k = smem_kv;                            // [kBkTile, head_dim]
    half* s_v = smem_kv + kBkTile * head_dim;       // [kBkTile, head_dim]

    const int kv_h = static_cast<int>(blockIdx.x);
    const int split_idx = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int G = num_q_heads / num_kv_heads;
    const int total_rows = G * verify_len;
    const int total_splits = num_prefix_splits + 1;
    const bool is_verify_split = (split_idx == num_prefix_splits);

    // Determine KV token range [tok_start, tok_end) for this split.
    int tok_start = 0;
    int tok_end = 0;
    const half* k_src = nullptr;
    const half* v_src = nullptr;
    int64_t kv_seq_stride = 0;

    if (is_verify_split) {
        tok_start = 0;
        tok_end = verify_len;
        k_src = k_verify + static_cast<size_t>(b) * verify_len * num_kv_heads * head_dim;
        v_src = v_verify + static_cast<size_t>(b) * verify_len * num_kv_heads * head_dim;
        kv_seq_stride = (int64_t)num_kv_heads * head_dim;
    } else {
        if (prefix_len > 0 && num_prefix_splits > 0) {
            int chunk = (prefix_len + num_prefix_splits - 1) / num_prefix_splits;
            tok_start = split_idx * chunk;
            tok_end = tok_start + chunk;
            if (tok_start > prefix_len) tok_start = prefix_len;
            if (tok_end > prefix_len) tok_end = prefix_len;
        }
        k_src = k_prefix + static_cast<size_t>(b) * prefix_len * num_kv_heads * head_dim;
        v_src = v_prefix + static_cast<size_t>(b) * prefix_len * num_kv_heads * head_dim;
        kv_seq_stride = (int64_t)num_kv_heads * head_dim;
    }

    const int num_k_toks = tok_end - tok_start;
    const int num_row_passes = (total_rows + kStage1Warps - 1) / kStage1Warps;

    const half* q_batch = q + static_cast<size_t>(b) * verify_len * num_q_heads * head_dim;
    float* out_base = d_split_out +
                      (static_cast<size_t>(b) * total_splits + split_idx) *
                          static_cast<size_t>(verify_len) * num_q_heads * head_dim;
    float* lse_base = d_split_lse +
                      (static_cast<size_t>(b) * total_splits + split_idx) *
                          static_cast<size_t>(verify_len) * num_q_heads;
    const bool vec8_kv_ok = ((head_dim & 7) == 0) &&
                            ((reinterpret_cast<uintptr_t>(k_src) & 15) == 0) &&
                            ((reinterpret_cast<uintptr_t>(v_src) & 15) == 0);
    const int head_dim_v8 = head_dim >> 3;

    es_internal::es_pdl_wait();

    // Empty prefix split: emit -INFINITY LSE and zero output immediately.
    if (num_k_toks <= 0) {
        for (int row = warp_id; row < total_rows; row += kStage1Warps) {
            const int g = row / verify_len;
            const int l = row - g * verify_len;
            const int qh = kv_h * G + g;
            float* o_ptr = out_base + (static_cast<size_t>(l) * num_q_heads + qh) * head_dim;
            for (int d = lane; d < head_dim; d += 32) {
                o_ptr[d] = 0.0f;
            }
            if (lane == 0) {
                lse_base[static_cast<size_t>(l) * num_q_heads + qh] = -INFINITY;
            }
        }
        es_internal::es_pdl_trigger();
        return;
    }

    // Iterate over packed G*L query rows in waves of kStage1Warps (4 rows per pass).
    // All 4 warps share the SMEM K/V tile cooperatively loaded once per tile.
    for (int pass = 0; pass < num_row_passes; ++pass) {
        const int row = pass * kStage1Warps + warp_id;
        const bool row_valid = (row < total_rows);

        int g = 0;
        int l = 0;
        int qh = 0;
        uint64_t mask_bits = ~0ULL;
        float q_reg[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        float m_i = -INFINITY;
        float l_i = 0.0f;

        if (row_valid) {
            g = row / verify_len;
            l = row - g * verify_len;
            qh = kv_h * G + g;
            if (is_verify_split) {
                if (d_tree_mask) {
                    mask_bits = d_tree_mask[static_cast<size_t>(b) * verify_len + l];
                } else {
                    // Causal mask: bits 0..l inclusive.
                    mask_bits = (l == 63) ? ~0ULL : ((1ULL << (l + 1)) - 1ULL);
                }
            }
            const half* q_ptr = q_batch + (static_cast<size_t>(l) * num_q_heads + qh) * head_dim;
            #pragma unroll
            for (int di = 0; di < 8; ++di) {
                int d = lane + di * 32;
                if (d < head_dim) {
                    q_reg[di] = __half2float(q_ptr[d]);
                }
            }
        }

        // Sweep K/V tiles of size kBkTile.
        for (int t0 = 0; t0 < num_k_toks; t0 += kBkTile) {
            const int tile_len = ((num_k_toks - t0) < kBkTile) ? (num_k_toks - t0) : kBkTile;

            if (vec8_kv_ok) {
                const int total_v8 = tile_len * head_dim_v8;
                uint4* sk4 = reinterpret_cast<uint4*>(s_k);
                uint4* sv4 = reinterpret_cast<uint4*>(s_v);
                for (int idx = tid; idx < total_v8; idx += kStage1Threads) {
                    int k_loc = idx / head_dim_v8;
                    int d8 = idx - k_loc * head_dim_v8;
                    int k_tok = tok_start + t0 + k_loc;
                    size_t kv_off = static_cast<size_t>(k_tok) * kv_seq_stride +
                                    static_cast<size_t>(kv_h) * head_dim + (d8 << 3);
                    sk4[idx] = *reinterpret_cast<const uint4*>(k_src + kv_off);
                    sv4[idx] = *reinterpret_cast<const uint4*>(v_src + kv_off);
                }
            } else {
                const int total_elems = tile_len * head_dim;
                for (int idx = tid; idx < total_elems; idx += kStage1Threads) {
                    int k_loc = idx / head_dim;
                    int d = idx - k_loc * head_dim;
                    int k_tok = tok_start + t0 + k_loc;
                    size_t kv_off = static_cast<size_t>(k_tok) * kv_seq_stride +
                                    static_cast<size_t>(kv_h) * head_dim + d;
                    s_k[idx] = k_src[kv_off];
                    s_v[idx] = v_src[kv_off];
                }
            }
            __syncthreads();

            if (row_valid) {
                for (int k_loc = 0; k_loc < tile_len; ++k_loc) {
                    if (is_verify_split) {
                        int k_tok = t0 + k_loc;
                        if (((mask_bits >> k_tok) & 1ULL) == 0ULL) {
                            continue;
                        }
                    }

                    const half* k_row = s_k + k_loc * head_dim;
                    const half* v_row = s_v + k_loc * head_dim;

                    float dot = 0.0f;
                    #pragma unroll
                    for (int di = 0; di < 8; ++di) {
                        int d = lane + di * 32;
                        if (d < head_dim) {
                            dot = fmaf(q_reg[di], __half2float(k_row[d]), dot);
                        }
                    }
                    #pragma unroll
                    for (int s = 16; s > 0; s >>= 1) {
                        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, s);
                    }

                    float score = dot * sm_scale;
                    float m_new = fmaxf(m_i, score);
                    float alpha = (m_i == -INFINITY) ? 0.0f : splitkv_ex2_approx((m_i - m_new) * SPLITKV_LOG2E);
                    float p = splitkv_ex2_approx((score - m_new) * SPLITKV_LOG2E);
                    l_i = l_i * alpha + p;
                    #pragma unroll
                    for (int di = 0; di < 8; ++di) {
                        int d = lane + di * 32;
                        if (d < head_dim) {
                            acc[di] = fmaf(p, __half2float(v_row[d]), acc[di] * alpha);
                        }
                    }
                    m_i = m_new;
                }
            }
            __syncthreads();
        }

        if (row_valid) {
            float* o_ptr = out_base + (static_cast<size_t>(l) * num_q_heads + qh) * head_dim;
            if (l_i > 0.0f) {
                float inv_l = __fdividef(1.0f, l_i);
                #pragma unroll
                for (int di = 0; di < 8; ++di) {
                    int d = lane + di * 32;
                    if (d < head_dim) {
                        o_ptr[d] = acc[di] * inv_l;
                    }
                }
                if (lane == 0) {
                    lse_base[static_cast<size_t>(l) * num_q_heads + qh] = m_i + logf(l_i);
                }
            } else {
                #pragma unroll
                for (int di = 0; di < 8; ++di) {
                    int d = lane + di * 32;
                    if (d < head_dim) {
                        o_ptr[d] = 0.0f;
                    }
                }
                if (lane == 0) {
                    lse_base[static_cast<size_t>(l) * num_q_heads + qh] = -INFINITY;
                }
            }
        }
    }
    es_internal::es_pdl_trigger();
}

// Stage 2: Exact online-softmax LSE merge across all (S + 1) splits into FP16 output + FP32 LSE.
// Grid: (num_q_heads, verify_len, bsz), Block: (32)
__global__ void kv_gqa_splitkv_verify_merge_kernel(
    const float* __restrict__ d_split_out,  // [bsz, total_splits, L, num_q_heads, head_dim]
    const float* __restrict__ d_split_lse,  // [bsz, total_splits, L, num_q_heads]
    half* __restrict__ out,                 // [bsz, L, num_q_heads, head_dim]
    float* __restrict__ out_lse,            // optional [bsz, L, num_q_heads]
    int32_t verify_len,
    int32_t num_q_heads,
    int32_t head_dim,
    int32_t total_splits)
{
    const int qh = static_cast<int>(blockIdx.x);
    const int l = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int lane = static_cast<int>(threadIdx.x);

    const size_t split_lse_stride = static_cast<size_t>(verify_len) * num_q_heads;
    const size_t split_out_stride = split_lse_stride * head_dim;
    const size_t lse_elem_off = static_cast<size_t>(l) * num_q_heads + qh;
    const size_t out_elem_off = lse_elem_off * head_dim;

    const float* batch_lse = d_split_lse + static_cast<size_t>(b) * total_splits * split_lse_stride;
    const float* batch_out = d_split_out + static_cast<size_t>(b) * total_splits * split_out_stride;
    half* final_out = out + static_cast<size_t>(b) * split_out_stride + out_elem_off;

    __shared__ float s_w[kMaxPrefixSplits + 1];

    es_internal::es_pdl_wait();

    // 1. Single-warp parallel max LSE across all splits.
    float m_local = -INFINITY;
    for (int s = lane; s < total_splits; s += 32) {
        float lse_s = batch_lse[static_cast<size_t>(s) * split_lse_stride + lse_elem_off];
        m_local = fmaxf(m_local, lse_s);
    }
    float m_max = m_local;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        m_max = fmaxf(m_max, __shfl_xor_sync(0xFFFFFFFFu, m_max, mask));
    }

    if (m_max == -INFINITY) {
        for (int d = lane; d < head_dim; d += 32) {
            final_out[d] = __float2half_rn(0.0f);
        }
        if (lane == 0 && out_lse) {
            out_lse[static_cast<size_t>(b) * split_lse_stride + lse_elem_off] = -INFINITY;
        }
        es_internal::es_pdl_trigger_warp();
        return;
    }

    // 2. Single-warp parallel denominator and shared-memory weight cache.
    float denom_local = 0.0f;
    for (int s = lane; s < total_splits; s += 32) {
        float lse_s = batch_lse[static_cast<size_t>(s) * split_lse_stride + lse_elem_off];
        float w = (lse_s > -INFINITY) ? splitkv_ex2_approx((lse_s - m_max) * SPLITKV_LOG2E) : 0.0f;
        s_w[s] = w;
        denom_local += w;
    }
    float denom = denom_local;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        denom += __shfl_xor_sync(0xFFFFFFFFu, denom, mask);
    }
    const float inv_denom = __fdividef(1.0f, denom);
    __syncwarp();

    // 3. Weighted merge of split outputs using cached softmax weights.
    for (int d = lane; d < head_dim; d += 32) {
        float acc = 0.0f;
        for (int s = 0; s < total_splits; ++s) {
            float w = s_w[s];
            if (w > 0.0f) {
                float v = batch_out[static_cast<size_t>(s) * split_out_stride + out_elem_off + d];
                acc = fmaf(w * inv_denom, v, acc);
            }
        }
        final_out[d] = __float2half_rn(acc);
    }

    if (lane == 0 && out_lse) {
        out_lse[static_cast<size_t>(b) * split_lse_stride + lse_elem_off] = m_max + logf(denom);
    }
    es_internal::es_pdl_trigger_warp();
}

}  // namespace

extern "C" {

es_status_t es_kv_gqa_splitkv_verify_f16(
    const void* q,
    const void* k_prefix,
    const void* v_prefix,
    const void* k_verify,
    const void* v_verify,
    const uint64_t* d_tree_mask,
    float* d_split_out,
    float* d_split_lse,
    void* out,
    float* out_lse,
    int32_t bsz,
    int32_t verify_len,
    int32_t prefix_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t num_prefix_splits,
    float sm_scale,
    es_stream_t stream)
{
    if (!q || !k_verify || !v_verify || !d_split_out || !d_split_lse || !out) {
        return ES_ERR_INVALID_ARG;
    }
    if (bsz <= 0 || verify_len <= 0 || verify_len > kMaxVerifyLen || prefix_len < 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (prefix_len > 0 && (!k_prefix || !v_prefix)) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (head_dim <= 0 || head_dim > kMaxHeadDim) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_prefix_splits < 0 || (prefix_len > 0 && num_prefix_splits == 0)) {
        return ES_ERR_INVALID_ARG;
    }

    if (num_prefix_splits > kMaxPrefixSplits) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const int32_t eff_prefix_splits = num_prefix_splits;
    const int32_t total_splits = eff_prefix_splits + 1;
    const int32_t G = num_q_heads / num_kv_heads;

    dim3 grid1(static_cast<unsigned int>(num_kv_heads),
               static_cast<unsigned int>(total_splits),
               static_cast<unsigned int>(bsz));

    cudaError_t stage1_err = cudaSuccess;
    if (verify_len >= 2 && G >= 4 && head_dim == 128) {
        constexpr int kMmaWarps128 = 4;
        constexpr int kStride128 = 128 + 8;
        const size_t mma_smem =
            static_cast<size_t>((2 * kBkTile + kMmaWarps128 * 16) * kStride128) * sizeof(half);
        dim3 block1(kMmaWarps128 * 32u, 1u, 1u);
        stage1_err = es_internal::launch_kernel_pdl(
            kv_gqa_splitkv_verify_stage1_mma_kernel<128, kMmaWarps128>,
            grid1, block1, mma_smem, cu_stream,
            reinterpret_cast<const half*>(q),
            reinterpret_cast<const half*>(k_prefix),
            reinterpret_cast<const half*>(v_prefix),
            reinterpret_cast<const half*>(k_verify),
            reinterpret_cast<const half*>(v_verify),
            d_tree_mask,
            d_split_out,
            d_split_lse,
            verify_len,
            prefix_len,
            num_q_heads,
            num_kv_heads,
            eff_prefix_splits,
            sm_scale);
    } else if (verify_len >= 2 && G >= 4 && head_dim == 256) {
        constexpr int kMmaWarps256 = 2;
        constexpr int kStride256 = 256 + 8;
        const size_t mma_smem =
            static_cast<size_t>((2 * kBkTile + kMmaWarps256 * 16) * kStride256) * sizeof(half);
        dim3 block1(kMmaWarps256 * 32u, 1u, 1u);
        stage1_err = es_internal::launch_kernel_pdl(
            kv_gqa_splitkv_verify_stage1_mma_kernel<256, kMmaWarps256>,
            grid1, block1, mma_smem, cu_stream,
            reinterpret_cast<const half*>(q),
            reinterpret_cast<const half*>(k_prefix),
            reinterpret_cast<const half*>(v_prefix),
            reinterpret_cast<const half*>(k_verify),
            reinterpret_cast<const half*>(v_verify),
            d_tree_mask,
            d_split_out,
            d_split_lse,
            verify_len,
            prefix_len,
            num_q_heads,
            num_kv_heads,
            eff_prefix_splits,
            sm_scale);
    } else {
        const size_t smem_bytes = static_cast<size_t>(2 * kBkTile * head_dim) * sizeof(half);
        dim3 block1(kStage1Threads, 1u, 1u);
        stage1_err = es_internal::launch_kernel_pdl(
            kv_gqa_splitkv_verify_stage1_kernel,
            grid1, block1, smem_bytes, cu_stream,
            reinterpret_cast<const half*>(q),
            reinterpret_cast<const half*>(k_prefix),
            reinterpret_cast<const half*>(v_prefix),
            reinterpret_cast<const half*>(k_verify),
            reinterpret_cast<const half*>(v_verify),
            d_tree_mask,
            d_split_out,
            d_split_lse,
            verify_len,
            prefix_len,
            num_q_heads,
            num_kv_heads,
            head_dim,
            eff_prefix_splits,
            sm_scale);
    }
    if (stage1_err != cudaSuccess) {
        return ES_ERR_CUDA;
    }

    dim3 grid2(static_cast<unsigned int>(num_q_heads),
               static_cast<unsigned int>(verify_len),
               static_cast<unsigned int>(bsz));
    dim3 block2(32u, 1u, 1u);

    cudaError_t err = es_internal::launch_kernel_pdl(
        kv_gqa_splitkv_verify_merge_kernel,
        grid2, block2, 0, cu_stream,
        d_split_out,
        d_split_lse,
        reinterpret_cast<half*>(out),
        out_lse,
        verify_len,
        num_q_heads,
        head_dim,
        total_splits);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
