#include "es_kernels/moe.h"
#include "common/es_pdl.cuh"
#include "common/es_pdl_restrict.cuh"
#include <atomic>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

// ============================================================================
// Native sm_120a TMA (cp.async.bulk) + Block-Scaled W4A4 NVFP4
// (kind::mxf4nvf4 m16n8k64) & MXFP8 (kind::mxf8f6f4 m16n8k32) Grouped MoE
// Prefill + L2 Atomic Reduction
// ============================================================================

#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
__device__ __forceinline__ float decode_e2m1_nibble(uint8_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float decode_ue4m3_byte(uint8_t s) {
    // Standard NVFP4 FP8 E4M3FN
    __nv_fp8_e4m3 v;
    v.__x = s;
    return (float)v;
}

__device__ __forceinline__ float decode_ue8m0_byte(uint8_t s) {
    if (s == 0xFFu) return 0.0f;
    if (s == 0x00u) return __uint_as_float(0x00400000u);  // 2^-127 (IEEE FP32 subnormal)
    uint32_t bits = ((uint32_t)s) << 23;
    return __uint_as_float(bits);
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void tma_mbarrier_init(uint64_t* mbar, uint32_t count) {
    uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_ptr), "r"(count));
}

__device__ __forceinline__ void tma_mbarrier_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
    uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_ptr), "r"(tx_bytes));
}

__device__ __forceinline__ void tma_cp_async_bulk_1d(void* dst_smem, const void* src_gmem, uint32_t bytes, uint64_t* mbar) {
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
        :: "r"(dst_addr), "l"(src_gmem), "r"(bytes), "r"(mbar_addr)
        : "memory");
}

__device__ __forceinline__ void tma_mbarrier_wait_parity(uint64_t* mbar, uint32_t parity) {
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "{\n"
        "  .reg .pred P1;\n"
        "  LAB_WAIT:\n"
        "  mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "  @!P1 bra.uni LAB_WAIT;\n"
        "}\n"
        :: "r"(mbar_addr), "r"(parity)
        : "memory");
}
#endif

// Block-scaled W4A4 NVFP4 grouped MoE prefill kernel.
// Each CTA computes one (m_tile=16, n_tile=8) output tile for one active expert.
// K must be a multiple of 64.
// Layouts:
//   a_fp4:      [total_rows, K/2] packed e2m1 (2 nibbles/byte, low nibble = even k)
//   a_sf_ue4m3: [total_rows, K/16] E4M3FN scales (1 scale per 16 elements)
//   b_fp4:      [num_experts, N, K/2] packed e2m1
//   b_sf_ue4m3: [num_experts, N, K/16] E4M3FN scales
//   expert_offsets: [num_active_experts + 1] row ranges in a_fp4 / out_f16
//   expert_ids:     [num_active_experts] expert index into b_fp4
__global__ __launch_bounds__(32)
void moe_sm120_nvfp4_grouped_mma_kernel(
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ a_sf_ue4m3,
    const uint8_t* __restrict__ b_fp4,
    const uint8_t* __restrict__ b_sf_ue4m3,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_ids,
    half* __restrict__ out_f16,
    int32_t N,
    int32_t K,
    float global_scale)
{
    const int active_idx = (int)blockIdx.z;
    const int row_start = expert_offsets[active_idx];
    const int row_end = expert_offsets[active_idx + 1];
    const int m_local = (int)blockIdx.y * 16;
    if (row_start + m_local >= row_end) return;

    const int n_base = (int)blockIdx.x * 8;
    if (n_base >= N) return;

    const int eid = expert_ids[active_idx];
    if (eid < 0) return;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 2;   // 0..7
    const int t = lane & 3;    // 0..3

    const int k_bytes = K >> 1;
    const int k_sfs = K >> 4;
    const int n_k64 = K >> 6;

    const uint8_t* b_exp = b_fp4 + (size_t)eid * (size_t)N * (size_t)k_bytes;
    const uint8_t* bsf_exp = b_sf_ue4m3 + (size_t)eid * (size_t)N * (size_t)k_sfs;

    __shared__ alignas(16) uint8_t sh_a[16][32];   // 16 rows x 64 e2m1 (32 bytes)
    __shared__ alignas(16) uint8_t sh_b[8][32];    // 8 cols x 64 e2m1 (32 bytes)
    __shared__ alignas(16) uint8_t sh_sfa[16][4];  // 16 rows x 4 scales
    __shared__ alignas(16) uint8_t sh_sfb[8][4];   // 8 cols x 4 scales
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __shared__ alignas(8) uint64_t mbar;
    if (lane == 0) {
        tma_mbarrier_init(&mbar, 1u);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    uint32_t parity = 0u;
#endif

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    for (int kt = 0; kt < n_k64; ++kt) {
        const int k_byte_off = kt * 32;
        const int k_sf_off = kt * 4;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        // Use TMA 1D bulk async copy for aligned global rows when row is in-bounds
        uint32_t tx_bytes = 0u;
        if (lane == 0) {
            for (int r = 0; r < 16; ++r) {
                int gr = row_start + m_local + r;
                if (gr < row_end) {
                    const uint8_t* src_a = a_fp4 + (size_t)gr * (size_t)k_bytes + k_byte_off;
                    if ((((uintptr_t)src_a) & 15u) == 0u) {
                        tma_cp_async_bulk_1d(sh_a[r], src_a, 32u, &mbar);
                        tx_bytes += 32u;
                    }
                }
            }
            for (int c = 0; c < 8; ++c) {
                int gc = n_base + c;
                if (gc < N) {
                    const uint8_t* src_b = b_exp + (size_t)gc * (size_t)k_bytes + k_byte_off;
                    if ((((uintptr_t)src_b) & 15u) == 0u) {
                        tma_cp_async_bulk_1d(sh_b[c], src_b, 32u, &mbar);
                        tx_bytes += 32u;
                    }
                }
            }
            tma_mbarrier_expect_tx(&mbar, tx_bytes);
        }
        // Fallback fill for out-of-bounds or unaligned rows
        for (int r = lane; r < 16; r += 32) {
            int gr = row_start + m_local + r;
            if (gr >= row_end) {
                for (int j = 0; j < 32; ++j) sh_a[r][j] = 0u;
                for (int j = 0; j < 4; ++j) sh_sfa[r][j] = 0u;
            } else {
                const uint8_t* src_a = a_fp4 + (size_t)gr * (size_t)k_bytes + k_byte_off;
                if ((((uintptr_t)src_a) & 15u) != 0u) {
                    for (int j = 0; j < 32; ++j) sh_a[r][j] = src_a[j];
                }
                const uint8_t* sfa_ptr = a_sf_ue4m3 + (size_t)gr * (size_t)k_sfs + k_sf_off;
                for (int j = 0; j < 4; ++j) sh_sfa[r][j] = sfa_ptr[j];
            }
        }
        for (int c = lane; c < 8; c += 32) {
            int gc = n_base + c;
            if (gc >= N) {
                for (int j = 0; j < 32; ++j) sh_b[c][j] = 0u;
                for (int j = 0; j < 4; ++j) sh_sfb[c][j] = 0u;
            } else {
                const uint8_t* src_b = b_exp + (size_t)gc * (size_t)k_bytes + k_byte_off;
                if ((((uintptr_t)src_b) & 15u) != 0u) {
                    for (int j = 0; j < 32; ++j) sh_b[c][j] = src_b[j];
                }
                const uint8_t* sfb_ptr = bsf_exp + (size_t)gc * (size_t)k_sfs + k_sf_off;
                for (int j = 0; j < 4; ++j) sh_sfb[c][j] = sfb_ptr[j];
            }
        }
        tma_mbarrier_wait_parity(&mbar, parity);
        parity ^= 1u;
        __syncthreads();
#else
        for (int r = lane; r < 16; r += 32) {
            int gr = row_start + m_local + r;
            if (gr < row_end) {
                const uint8_t* src_a = a_fp4 + (size_t)gr * (size_t)k_bytes + k_byte_off;
                const uint8_t* sfa_ptr = a_sf_ue4m3 + (size_t)gr * (size_t)k_sfs + k_sf_off;
                for (int j = 0; j < 32; ++j) sh_a[r][j] = src_a[j];
                for (int j = 0; j < 4; ++j) sh_sfa[r][j] = sfa_ptr[j];
            } else {
                for (int j = 0; j < 32; ++j) sh_a[r][j] = 0u;
                for (int j = 0; j < 4; ++j) sh_sfa[r][j] = 0u;
            }
        }
        for (int c = lane; c < 8; c += 32) {
            int gc = n_base + c;
            if (gc < N) {
                const uint8_t* src_b = b_exp + (size_t)gc * (size_t)k_bytes + k_byte_off;
                const uint8_t* sfb_ptr = bsf_exp + (size_t)gc * (size_t)k_sfs + k_sf_off;
                for (int j = 0; j < 32; ++j) sh_b[c][j] = src_b[j];
                for (int j = 0; j < 4; ++j) sh_sfb[c][j] = sfb_ptr[j];
            } else {
                for (int j = 0; j < 32; ++j) sh_b[c][j] = 0u;
                for (int j = 0; j < 4; ++j) sh_sfb[c][j] = 0u;
            }
        }
        __syncwarp();
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
        // Native Blackwell sm_120a block-scaled W4A4 NVFP4 MMA m16n8k64
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_a[g][t * 4]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_a[g + 8][t * 4]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_a[g][16 + t * 4]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_a[g + 8][16 + t * 4]);

        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_b[g][t * 4]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_b[g][16 + t * 4]);

        // Pack 4X UE4M3 scale factors:
        // For bidA=0, tidA=0: t=0 holds row g's 4 scales, t=1 holds row g+8's 4 scales
        uint32_t sfa = 0u;
        if (t == 0) {
            sfa = *reinterpret_cast<const uint32_t*>(&sh_sfa[g][0]);
        } else if (t == 1) {
            sfa = *reinterpret_cast<const uint32_t*>(&sh_sfa[g + 8][0]);
        }
        uint32_t sfb = 0u;
        if (t == 0) {
            sfb = *reinterpret_cast<const uint32_t*>(&sh_sfb[g][0]);
        }

        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
              "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
        // Scalar reference fallback for < sm_120
        const int r0 = g;
        const int r1 = g + 8;
        const int col0 = t * 2;
        const int col1 = t * 2 + 1;
        for (int sb = 0; sb < 4; ++sb) {
            float sa0 = decode_ue4m3_byte(sh_sfa[r0][sb]);
            float sa1 = decode_ue4m3_byte(sh_sfa[r1][sb]);
            float sb0 = decode_ue4m3_byte(sh_sfb[col0][sb]);
            float sb1 = decode_ue4m3_byte(sh_sfb[col1][sb]);
            float p00 = 0.0f, p01 = 0.0f, p10 = 0.0f, p11 = 0.0f;
            for (int kk = 0; kk < 8; ++kk) {
                uint8_t ba0 = sh_a[r0][sb * 8 + kk];
                uint8_t ba1 = sh_a[r1][sb * 8 + kk];
                uint8_t bb0 = sh_b[col0][sb * 8 + kk];
                uint8_t bb1 = sh_b[col1][sb * 8 + kk];
                float fa0_lo = decode_e2m1_nibble(ba0 & 0xFu), fa0_hi = decode_e2m1_nibble(ba0 >> 4);
                float fa1_lo = decode_e2m1_nibble(ba1 & 0xFu), fa1_hi = decode_e2m1_nibble(ba1 >> 4);
                float fb0_lo = decode_e2m1_nibble(bb0 & 0xFu), fb0_hi = decode_e2m1_nibble(bb0 >> 4);
                float fb1_lo = decode_e2m1_nibble(bb1 & 0xFu), fb1_hi = decode_e2m1_nibble(bb1 >> 4);
                p00 += fa0_lo * fb0_lo + fa0_hi * fb0_hi;
                p01 += fa0_lo * fb1_lo + fa0_hi * fb1_hi;
                p10 += fa1_lo * fb0_lo + fa1_hi * fb0_hi;
                p11 += fa1_lo * fb1_lo + fa1_hi * fb1_hi;
            }
            c0 += p00 * sa0 * sb0;
            c1 += p01 * sa0 * sb1;
            c2 += p10 * sa1 * sb0;
            c3 += p11 * sa1 * sb1;
        }
#endif
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
    }

    const int gr0 = row_start + m_local + g;
    const int gr1 = row_start + m_local + g + 8;
    const int gc0 = n_base + t * 2;
    const int gc1 = gc0 + 1;
    if (gr0 < row_end) {
        if (gc0 < N) out_f16[(size_t)gr0 * (size_t)N + gc0] = __float2half_rn(c0 * global_scale);
        if (gc1 < N) out_f16[(size_t)gr0 * (size_t)N + gc1] = __float2half_rn(c1 * global_scale);
    }
    if (gr1 < row_end) {
        if (gc0 < N) out_f16[(size_t)gr1 * (size_t)N + gc0] = __float2half_rn(c2 * global_scale);
        if (gc1 < N) out_f16[(size_t)gr1 * (size_t)N + gc1] = __float2half_rn(c3 * global_scale);
    }
}

// Block-scaled MXFP8 (kind::mxf8f6f4 m16n8k32, UE8M0 scales) grouped MoE prefill kernel.
// K must be a multiple of 32.
__global__ __launch_bounds__(32)
void moe_sm120_mxfp8_grouped_mma_kernel(
    const uint8_t* __restrict__ a_e4m3,
    const uint8_t* __restrict__ a_sf_ue8m0,
    const uint8_t* __restrict__ b_e4m3,
    const uint8_t* __restrict__ b_sf_ue8m0,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_ids,
    half* __restrict__ out_f16,
    int32_t N,
    int32_t K)
{
    const int active_idx = (int)blockIdx.z;
    const int row_start = expert_offsets[active_idx];
    const int row_end = expert_offsets[active_idx + 1];
    const int m_local = (int)blockIdx.y * 16;
    if (row_start + m_local >= row_end) return;

    const int n_base = (int)blockIdx.x * 8;
    if (n_base >= N) return;

    const int eid = expert_ids[active_idx];
    if (eid < 0) return;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int k_sfs = K >> 5;
    const uint8_t* b_exp = b_e4m3 + (size_t)eid * (size_t)N * (size_t)K;
    const uint8_t* bsf_exp = b_sf_ue8m0 + (size_t)eid * (size_t)N * (size_t)k_sfs;

    __shared__ alignas(16) uint8_t sh_a[16][32];
    __shared__ alignas(16) uint8_t sh_b[8][32];
    __shared__ alignas(16) uint8_t sh_sfa[16];
    __shared__ alignas(16) uint8_t sh_sfb[8];

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    for (int kt = 0; kt < k_sfs; ++kt) {
        const int k_off = kt * 32;
        for (int r = lane; r < 16; r += 32) {
            int gr = row_start + m_local + r;
            if (gr < row_end) {
                const uint8_t* src_a = a_e4m3 + (size_t)gr * (size_t)K + k_off;
                for (int j = 0; j < 32; ++j) sh_a[r][j] = src_a[j];
                sh_sfa[r] = a_sf_ue8m0[(size_t)gr * (size_t)k_sfs + kt];
            } else {
                for (int j = 0; j < 32; ++j) sh_a[r][j] = 0u;
                sh_sfa[r] = 127u;
            }
        }
        for (int c = lane; c < 8; c += 32) {
            int gc = n_base + c;
            if (gc < N) {
                const uint8_t* src_b = b_exp + (size_t)gc * (size_t)K + k_off;
                for (int j = 0; j < 32; ++j) sh_b[c][j] = src_b[j];
                sh_sfb[c] = bsf_exp[(size_t)gc * (size_t)k_sfs + kt];
            } else {
                for (int j = 0; j < 32; ++j) sh_b[c][j] = 0u;
                sh_sfb[c] = 127u;
            }
        }
        __syncwarp();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_a[g][t * 4]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_a[g + 8][t * 4]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_a[g][16 + t * 4]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_a[g + 8][16 + t * 4]);

        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_b[g][t * 4]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_b[g][16 + t * 4]);

        uint32_t sfa = 0u;
        if (t == 0) sfa = (uint32_t)sh_sfa[g];
        else if (t == 1) sfa = (uint32_t)sh_sfa[g + 8];
        uint32_t sfb = (t == 0) ? (uint32_t)sh_sfb[g] : 0u;

        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
              "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
        const int r0 = g, r1 = g + 8;
        const int col0 = t * 2, col1 = t * 2 + 1;
        float sa0 = decode_ue8m0_byte(sh_sfa[r0]);
        float sa1 = decode_ue8m0_byte(sh_sfa[r1]);
        float sb0 = decode_ue8m0_byte(sh_sfb[col0]);
        float sb1 = decode_ue8m0_byte(sh_sfb[col1]);
        float p00 = 0.0f, p01 = 0.0f, p10 = 0.0f, p11 = 0.0f;
        for (int kk = 0; kk < 32; ++kk) {
            float fa0 = decode_ue4m3_byte(sh_a[r0][kk]);
            float fa1 = decode_ue4m3_byte(sh_a[r1][kk]);
            float fb0 = decode_ue4m3_byte(sh_b[col0][kk]);
            float fb1 = decode_ue4m3_byte(sh_b[col1][kk]);
            p00 += fa0 * fb0;
            p01 += fa0 * fb1;
            p10 += fa1 * fb0;
            p11 += fa1 * fb1;
        }
        c0 += p00 * sa0 * sb0;
        c1 += p01 * sa0 * sb1;
        c2 += p10 * sa1 * sb0;
        c3 += p11 * sa1 * sb1;
#endif
        __syncwarp();
    }

    const int gr0 = row_start + m_local + g;
    const int gr1 = row_start + m_local + g + 8;
    const int gc0 = n_base + t * 2;
    const int gc1 = gc0 + 1;
    if (gr0 < row_end) {
        if (gc0 < N) out_f16[(size_t)gr0 * (size_t)N + gc0] = __float2half_rn(c0);
        if (gc1 < N) out_f16[(size_t)gr0 * (size_t)N + gc1] = __float2half_rn(c1);
    }
    if (gr1 < row_end) {
        if (gc0 < N) out_f16[(size_t)gr1 * (size_t)N + gc0] = __float2half_rn(c2);
        if (gc1 < N) out_f16[(size_t)gr1 * (size_t)N + gc1] = __float2half_rn(c3);
    }
}

// ============================================================================
// 2-Sublayer Static PDL Megakernel with Zero-Memset
// Self-Rearming Sentinels + Fenced PDL (es_pdl_wait + fence, ld_dep_f16)
// ============================================================================

__device__ __forceinline__ half ld_dep_f16(const half* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint16_t val;
    asm volatile("ld.global.acquire.gpu.b16 %0, [%1];\n" : "=h"(val) : "l"(ptr));
    return __ushort_as_half(val);
#else
    return *ptr;
#endif
}

// Zero-memset self-rearming grid barrier using monotonic step_epoch:
// Each CTA arrives via atomicAdd(&sentinel[0], 1) and spins until
// ld.global.acquire.gpu >= step_epoch * total_ctas.
// Requires sentinel[0] == 0 ONLY at initial allocation; subsequent calls pass
// step_epoch = 1, 2, 3, ... with ZERO cudaMemset between launches!
__device__ __forceinline__ void self_rearming_grid_barrier(
    uint32_t* sentinel_buf,
    uint32_t expected_total)
{
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(sentinel_buf, 1u);
        uint32_t seen = 0u;
        do {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("ld.global.acquire.gpu.u32 %0, [%1];\n" : "=r"(seen) : "l"(sentinel_buf));
#else
            seen = *((volatile uint32_t*)sentinel_buf);
#endif
        } while ((int32_t)(seen - expected_total) < 0);
    }
    __syncthreads();
}

// Persistent 2-Sublayer Static PDL Megakernel:
//   Sublayer 1: RMSNorm(x_f16, norm_w_f16, eps) -> SwiGLU(gate_w, up_w) -> scratch_inter_f32
//   Zero-memset self-rearming sentinel barrier across all persistent CTAs
//   Sublayer 2: Down projection (scratch_inter_f32 @ down_w^T) + residual x_f16 -> out_f16
//   Fenced PDL trigger at completion.
// Launch with num_ctas <= max_resident_ctas (e.g. 16 or 32) so all CTAs are
// guaranteed co-resident for deadlock-free grid barrier.
__global__ __launch_bounds__(128)
void moe_sublayer_pdl_megakernel_f16_kernel(
    const half* ES_PDL_RESTRICT x_f16,
    const half* ES_PDL_RESTRICT norm_w_f16,
    const half* ES_PDL_RESTRICT gate_w_f16,
    const half* ES_PDL_RESTRICT up_w_f16,
    const half* ES_PDL_RESTRICT down_w_f16,
    half* ES_PDL_RESTRICT out_f16,
    float* ES_PDL_RESTRICT scratch_inter_f32,
    uint32_t* ES_PDL_RESTRICT sentinel_epoch_buf,
    int32_t rows,
    int32_t hidden_dim,
    int32_t inter_dim,
    float eps,
    uint32_t step_epoch)
{
    const int cta_id = (int)blockIdx.x;
    const int num_ctas = (int)gridDim.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int WARPS = 4;

    es_internal::es_pdl_wait();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#else
    __threadfence();
#endif
    // Prefetch first weight cache line after fenced PDL wait so zero memory ops precede ACQBULK.
    if (tid == 0 && hidden_dim > 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("prefetch.global.L2 [%0];\n" :: "l"(norm_w_f16));
#endif
    }

    // Sublayer 1: persistent strided loop over (row, inter_col)
    // Each CTA computes RMSNorm factor for the current row and its assigned inter_dim columns.
    __shared__ float sh_warp_ss[WARPS];
    __shared__ float sh_inv_rms;

    for (int r = 0; r < rows; ++r) {
        const half* x_row = x_f16 + (int64_t)r * hidden_dim;
        float ss = 0.0f;
        for (int k = tid; k < hidden_dim; k += (int)blockDim.x) {
            float xv = __half2float(ld_dep_f16(x_row + k));
            ss += xv * xv;
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
        if (lane == 0) sh_warp_ss[warp] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < WARPS; ++w) tot += sh_warp_ss[w];
            sh_inv_rms = rsqrtf(tot / (float)hidden_dim + eps);
        }
        __syncthreads();
        const float inv_rms = sh_inv_rms;

        for (int col = cta_id * WARPS + warp; col < inter_dim; col += num_ctas * WARPS) {
            const half* wg = gate_w_f16 + (int64_t)col * hidden_dim;
            const half* wu = up_w_f16 + (int64_t)col * hidden_dim;
            float acc_g = 0.0f;
            float acc_u = 0.0f;
            for (int k = lane; k < hidden_dim; k += 32) {
                float xn = __half2float(x_row[k]) * inv_rms * __half2float(norm_w_f16[k]);
                acc_g = fmaf(xn, __half2float(wg[k]), acc_g);
                acc_u = fmaf(xn, __half2float(wu[k]), acc_u);
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, m);
                acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, m);
            }
            if (lane == 0) {
                float silu = acc_g / (1.0f + expf(-acc_g));
                scratch_inter_f32[(int64_t)r * inter_dim + col] = silu * acc_u;
            }
        }
        __syncthreads();
    }

    // Zero-memset self-rearming grid barrier between Sublayer 1 and Sublayer 2
    self_rearming_grid_barrier(sentinel_epoch_buf, step_epoch * (uint32_t)num_ctas);

    // Sublayer 2: Down projection + residual add -> out_f16
    for (int r = 0; r < rows; ++r) {
        const float* inter_row = scratch_inter_f32 + (int64_t)r * inter_dim;
        const half* x_row = x_f16 + (int64_t)r * hidden_dim;
        half* out_row = out_f16 + (int64_t)r * hidden_dim;

        for (int col = cta_id * WARPS + warp; col < hidden_dim; col += num_ctas * WARPS) {
            const half* wd = down_w_f16 + (int64_t)col * inter_dim;
            float acc = 0.0f;
            for (int k = lane; k < inter_dim; k += 32) {
                acc = fmaf(inter_row[k], __half2float(wd[k]), acc);
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
            }
            if (lane == 0) {
                float res = __half2float(x_row[col]);
                out_row[col] = __float2half_rn(acc + res);
            }
        }
    }

    es_internal::es_pdl_trigger();
}

}  // namespace

extern "C" {

es_status_t es_moe_sm120_nvfp4_grouped_mma_f16(
    const uint8_t* a_fp4,
    const uint8_t* a_sf_ue4m3,
    const uint8_t* b_fp4,
    const uint8_t* b_sf_ue4m3,
    const int32_t* expert_offsets,
    const int32_t* expert_ids,
    void* out_f16,
    int32_t num_active_experts,
    int32_t max_rows_per_expert,
    int32_t N,
    int32_t K,
    float global_scale,
    es_stream_t stream)
{
    if (!a_fp4 || !a_sf_ue4m3 || !b_fp4 || !b_sf_ue4m3 ||
        !expert_offsets || !expert_ids || !out_f16 ||
        num_active_experts <= 0 || max_rows_per_expert <= 0 ||
        N <= 0 || K <= 0 || (K & 63) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int64_t grid_y = ((int64_t)max_rows_per_expert + 15) / 16;
    if (grid_y > 65535 || num_active_experts > 65535) {
        return ES_ERR_INVALID_ARG;
    }
    dim3 grid((unsigned)((N + 7) / 8),
              (unsigned)grid_y,
              (unsigned)num_active_experts);
    dim3 block(32u, 1u, 1u);
    moe_sm120_nvfp4_grouped_mma_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        a_fp4, a_sf_ue4m3, b_fp4, b_sf_ue4m3,
        expert_offsets, expert_ids, (half*)out_f16,
        N, K, global_scale);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_moe_sm120_mxfp8_grouped_mma_f16(
    const uint8_t* a_e4m3,
    const uint8_t* a_sf_ue8m0,
    const uint8_t* b_e4m3,
    const uint8_t* b_sf_ue8m0,
    const int32_t* expert_offsets,
    const int32_t* expert_ids,
    void* out_f16,
    int32_t num_active_experts,
    int32_t max_rows_per_expert,
    int32_t N,
    int32_t K,
    es_stream_t stream)
{
    if (!a_e4m3 || !a_sf_ue8m0 || !b_e4m3 || !b_sf_ue8m0 ||
        !expert_offsets || !expert_ids || !out_f16 ||
        num_active_experts <= 0 || max_rows_per_expert <= 0 ||
        N <= 0 || K <= 0 || (K & 31) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int64_t grid_y = ((int64_t)max_rows_per_expert + 15) / 16;
    if (grid_y > 65535 || num_active_experts > 65535) {
        return ES_ERR_INVALID_ARG;
    }
    dim3 grid((unsigned)((N + 7) / 8),
              (unsigned)grid_y,
              (unsigned)num_active_experts);
    dim3 block(32u, 1u, 1u);
    moe_sm120_mxfp8_grouped_mma_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        a_e4m3, a_sf_ue8m0, b_e4m3, b_sf_ue8m0,
        expert_offsets, expert_ids, (half*)out_f16,
        N, K);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_moe_sublayer_pdl_megakernel_f16(
    const void* x_f16,
    const void* norm_w_f16,
    const void* gate_w_f16,
    const void* up_w_f16,
    const void* down_w_f16,
    void* out_f16,
    float* scratch_inter_f32,
    uint32_t* sentinel_epoch_buf,
    int32_t rows,
    int32_t hidden_dim,
    int32_t inter_dim,
    float eps,
    uint32_t step_epoch,
    es_stream_t stream)
{
    if (!x_f16 || !norm_w_f16 || !gate_w_f16 || !up_w_f16 || !down_w_f16 ||
        !out_f16 || !scratch_inter_f32 || !sentinel_epoch_buf ||
        rows <= 0 || hidden_dim <= 0 || inter_dim <= 0 || !isfinite(eps) || eps <= 0.0f || step_epoch == 0u) {
        return ES_ERR_INVALID_ARG;
    }
    int dev = 0;
    int sm_count = 16;
    static std::atomic<int> s_sm_count[16] = {};
    static std::atomic<int> s_coop_supported[16] = {};  // 0=unknown, 1=no, 2=yes
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16) {
        int cached_sm = s_sm_count[dev].load(std::memory_order_relaxed);
        if (cached_sm == 0) {
            int sm = 0;
            cached_sm = (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0) ? sm : 16;
            s_sm_count[dev].store(cached_sm, std::memory_order_relaxed);
        }
        sm_count = cached_sm;
    }
    int max_dim = (inter_dim > hidden_dim) ? inter_dim : hidden_dim;
    int needed_ctas = (max_dim + 3) / 4;
    int cap_ctas = sm_count < 32 ? sm_count : 32;
    if (cap_ctas < 1) cap_ctas = 1;
    int bpsm = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &bpsm, moe_sublayer_pdl_megakernel_f16_kernel, 128, 0) != cudaSuccess || bpsm <= 0) {
        (void)cudaGetLastError();
        return ES_ERR_UNSUPPORTED;
    }
    int max_resident = bpsm * sm_count;
    if (max_resident < 1) return ES_ERR_UNSUPPORTED;
    if (cap_ctas > max_resident) cap_ctas = max_resident;
    int num_ctas = (needed_ctas < cap_ctas) ? needed_ctas : cap_ctas;
    if (num_ctas < 1) num_ctas = 1;

    int coop_supported = 0;
    if (dev >= 0 && dev < 16) {
        int cached_coop = s_coop_supported[dev].load(std::memory_order_relaxed);
        if (cached_coop == 0) {
            int cs = 0;
            bool ok = (cudaDeviceGetAttribute(&cs, cudaDevAttrCooperativeLaunch, dev) == cudaSuccess && cs != 0);
            cached_coop = ok ? 2 : 1;
            s_coop_supported[dev].store(cached_coop, std::memory_order_relaxed);
        }
        coop_supported = (cached_coop == 2) ? 1 : 0;
    }
    // Prefer cooperative launch whenever supported so multi-CTA grid barriers
    // synchronize safely across all SMs; PDL launch is only valid for single-CTA.
    if (coop_supported) {
        const half* x_h = (const half*)x_f16;
        const half* nw_h = (const half*)norm_w_f16;
        const half* gw_h = (const half*)gate_w_f16;
        const half* uw_h = (const half*)up_w_f16;
        const half* dw_h = (const half*)down_w_f16;
        half* out_h = (half*)out_f16;
        void* args[] = {
            (void*)&x_h, (void*)&nw_h, (void*)&gw_h, (void*)&uw_h, (void*)&dw_h,
            (void*)&out_h, (void*)&scratch_inter_f32, (void*)&sentinel_epoch_buf,
            (void*)&rows, (void*)&hidden_dim, (void*)&inter_dim, (void*)&eps, (void*)&step_epoch
        };
        cudaError_t cerr = cudaLaunchCooperativeKernel(
            (void*)moe_sublayer_pdl_megakernel_f16_kernel,
            dim3((unsigned)num_ctas, 1u, 1u),
            dim3(128u, 1u, 1u),
            args,
            0,
            (cudaStream_t)stream);
        return cerr == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }
    if (num_ctas > 1) return ES_ERR_UNSUPPORTED;

    cudaError_t err = es_internal::launch_kernel_pdl(
        moe_sublayer_pdl_megakernel_f16_kernel,
        dim3((unsigned)num_ctas, 1u, 1u),
        dim3(128u, 1u, 1u),
        0,
        (cudaStream_t)stream,
        (const half*)x_f16, (const half*)norm_w_f16,
        (const half*)gate_w_f16, (const half*)up_w_f16, (const half*)down_w_f16,
        (half*)out_f16, scratch_inter_f32, sentinel_epoch_buf,
        rows, hidden_dim, inter_dim, eps, step_epoch);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
