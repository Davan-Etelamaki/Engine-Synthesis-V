#include "gemv/dense_nvfp4/gemv_lowrank_mxfp4_trellis_common.cuh"
#include "common/es_nvfp4_4over6.cuh"

using namespace gemv_lr_internal;

namespace {

__device__ __forceinline__ void exl3_extract_8w(
    const uint32_t* __restrict__ tile,
    int32_t bits2,
    int lane,
    uint32_t w_out[8])
{
    const int32_t tile_u32 = 4 * bits2;
    const int32_t base_j = lane << 3;
    const int32_t ka = bits2 >> 1;
    if ((bits2 & 1) == 0) {
        // Integer bit rate: bits = ka
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int32_t end_bit = (base_j + s + 1) * ka;
            w_out[s] = exl3_extract_window16(tile, tile_u32, end_bit);
        }
    } else {
        // Half-integer bit rate: KA + 0.5 (2 weights per bits2 = 2*KA+1 bits; 4 windows span 18 + 3*KA bits)
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int32_t g = (base_j >> 1) + p;
            const int32_t end_even = g * bits2 + ka;
            const int32_t end_odd  = (g + 1) * bits2;
            w_out[2 * p + 0] = exl3_extract_window16(tile, tile_u32, end_even);
            w_out[2 * p + 1] = exl3_extract_window16(tile, tile_u32, end_odd);
        }
    }
}

__device__ __forceinline__ int32_t dp4a_u32_s32(uint32_t a_u8x4, uint32_t b_s8x4, int32_t acc) {
    int32_t res = acc;
    asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(res) : "r"(a_u8x4), "r"(b_s8x4));
    return res;
}

// Grid: (N / 16, M, 1), block: 32 (1 warp per 16 output columns and 1 row).
// Exact affine mul1 (cb=2) identity:
//   w(x) = k_inv * sum_b byte_b(x * 0x83DCD12D) + (1024 * k_inv + k_bias)
//   k_inv = fp16(0x1EEE), k_bias = fp16(0xC931), q2 = q / 254.0f
__global__ __launch_bounds__(32)
void exl3_dual_dp4a_mul1_gemv_f16_kernel(
    const half* __restrict__ x_f16,
    const uint32_t* __restrict__ trellis_u32,
    half* __restrict__ y_f16,
    int32_t M,
    int32_t K,
    int32_t N,
    int32_t bits2,
    int32_t residual_mode)
{
    const int32_t nt = (int32_t)blockIdx.x;
    const int32_t row = (int32_t)blockIdx.y;
    const int lane = (int)threadIdx.x & 31;
    const int32_t ntiles = N >> 4;
    const int32_t ktiles = K >> 4;
    if (nt >= ntiles || row >= M) return;

    const half* x_row = x_f16 + (size_t)row * (size_t)K;

    // Step 1: compute exact row amax via REDUX warp-max.
    float local_amax = 0.0f;
    for (int32_t k = lane; k < K; k += 32) {
        local_amax = fmaxf(local_amax, fabsf(__half2float(x_row[k])));
    }
    const float amax = warp_redux_max_nonneg(local_amax);
    if (!(amax > 0.0f)) {
        if (lane < 16) {
            y_f16[(size_t)row * (size_t)N + (size_t)(nt * 16 + lane)] = __float2half(0.0f);
        }
        return;
    }

    const float q = es_internal::es_fdiv127_rn_fast(amax);
    const float inv_q = 127.0f / amax;
    const float q2 = q * (1.0f / 254.0f);
    const float inv_q2 = 254.0f / q;

    const int32_t tile_u32 = 4 * bits2;
    const int dn0 = lane >> 2;
    const int dn1 = dn0 + 8;
    const int kl = lane & 3;

    __shared__ uint32_t sh_tile[64];
    __shared__ uint32_t sh_s1[16];
    __shared__ uint32_t sh_s2[16];

    int32_t acc1_0 = 0, acc1_1 = 0;
    int32_t acc2_0 = 0, acc2_1 = 0;
    int32_t sum1_local = 0, sum2_local = 0;

    for (int32_t kt = 0; kt < ktiles; ++kt) {
        // Quantize this 16-element K-tile of x_row to 2-stage residual INT8 splats.
        if (lane < 16) {
            const float a = __half2float(x_row[kt * 16 + lane]);
            const float f1 = fminf(fmaxf(rintf(a * inv_q), -127.0f), 127.0f);
            const int32_t i1 = (int32_t)f1;
            sum1_local += i1;
            sh_s1[lane] = (uint32_t)(uint8_t)(int8_t)i1 * 0x01010101u;

            if (residual_mode) {
                const float r = a - q * (float)i1;
                const float f2 = fminf(fmaxf(rintf(r * inv_q2), -127.0f), 127.0f);
                const int32_t i2 = (int32_t)f2;
                sum2_local += i2;
                sh_s2[lane] = (uint32_t)(uint8_t)(int8_t)i2 * 0x01010101u;
            } else {
                sh_s2[lane] = 0u;
            }
        }

        // Load trellis tile words into SMEM.
        const uint32_t* tp = trellis_u32 + ((size_t)kt * (size_t)ntiles + (size_t)nt) * (size_t)tile_u32;
        if (lane < tile_u32) sh_tile[lane] = tp[lane];
        if (lane + 32 < tile_u32) sh_tile[lane + 32] = tp[lane + 32];
        __syncwarp();

        uint32_t w[8];
        exl3_extract_8w(sh_tile, bits2, lane, w);

        const int k0 = kl * 2 + 0;
        const int k1 = kl * 2 + 1;
        const int k2 = 8 + kl * 2 + 0;
        const int k3 = 8 + kl * 2 + 1;

        const uint32_t s1_0 = sh_s1[k0], s1_1 = sh_s1[k1], s1_2 = sh_s1[k2], s1_3 = sh_s1[k3];
        const uint32_t s2_0 = sh_s2[k0], s2_1 = sh_s2[k1], s2_2 = sh_s2[k2], s2_3 = sh_s2[k3];

        // Row dn0: w[0..3]
        const uint32_t p0 = w[0] * 0x83DCD12Du;
        const uint32_t p1 = w[1] * 0x83DCD12Du;
        const uint32_t p2 = w[2] * 0x83DCD12Du;
        const uint32_t p3 = w[3] * 0x83DCD12Du;
        acc1_0 = dp4a_u32_s32(p0, s1_0, acc1_0);
        acc1_0 = dp4a_u32_s32(p1, s1_1, acc1_0);
        acc1_0 = dp4a_u32_s32(p2, s1_2, acc1_0);
        acc1_0 = dp4a_u32_s32(p3, s1_3, acc1_0);
        if (residual_mode) {
            acc2_0 = dp4a_u32_s32(p0, s2_0, acc2_0);
            acc2_0 = dp4a_u32_s32(p1, s2_1, acc2_0);
            acc2_0 = dp4a_u32_s32(p2, s2_2, acc2_0);
            acc2_0 = dp4a_u32_s32(p3, s2_3, acc2_0);
        }

        // Row dn1: w[4..7]
        const uint32_t p4 = w[4] * 0x83DCD12Du;
        const uint32_t p5 = w[5] * 0x83DCD12Du;
        const uint32_t p6 = w[6] * 0x83DCD12Du;
        const uint32_t p7 = w[7] * 0x83DCD12Du;
        acc1_1 = dp4a_u32_s32(p4, s1_0, acc1_1);
        acc1_1 = dp4a_u32_s32(p5, s1_1, acc1_1);
        acc1_1 = dp4a_u32_s32(p6, s1_2, acc1_1);
        acc1_1 = dp4a_u32_s32(p7, s1_3, acc1_1);
        if (residual_mode) {
            acc2_1 = dp4a_u32_s32(p4, s2_0, acc2_1);
            acc2_1 = dp4a_u32_s32(p5, s2_1, acc2_1);
            acc2_1 = dp4a_u32_s32(p6, s2_2, acc2_1);
            acc2_1 = dp4a_u32_s32(p7, s2_3, acc2_1);
        }
        __syncwarp();
    }

    // Reduce across the 4 kl lanes sharing each output column dn0 / dn1.
    acc1_0 += __shfl_xor_sync(0xffffffffu, acc1_0, 1);
    acc1_0 += __shfl_xor_sync(0xffffffffu, acc1_0, 2);
    acc1_1 += __shfl_xor_sync(0xffffffffu, acc1_1, 1);
    acc1_1 += __shfl_xor_sync(0xffffffffu, acc1_1, 2);

    acc2_0 += __shfl_xor_sync(0xffffffffu, acc2_0, 1);
    acc2_0 += __shfl_xor_sync(0xffffffffu, acc2_0, 2);
    acc2_1 += __shfl_xor_sync(0xffffffffu, acc2_1, 1);
    acc2_1 += __shfl_xor_sync(0xffffffffu, acc2_1, 2);

    // Reduce exact per-row INT32 sums across lanes 0..15.
    int32_t sum1 = sum1_local;
    int32_t sum2 = sum2_local;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, off);
        sum2 += __shfl_xor_sync(0xffffffffu, sum2, off);
    }

    const float k_inv = __half2float(__ushort_as_half(0x1EEEu));
    const float k_bias = __half2float(__ushort_as_half(0xC931u));
    const float k_const = 1024.0f * k_inv + k_bias;
    const float bias_term = k_const * (q * (float)sum1 + q2 * (float)sum2);

    if (kl == 0) {
        const float y0 = k_inv * (q * (float)acc1_0 + q2 * (float)acc2_0) + bias_term;
        const float y1 = k_inv * (q * (float)acc1_1 + q2 * (float)acc2_1) + bias_term;
        y_f16[(size_t)row * (size_t)N + (size_t)(nt * 16 + dn0)] = __float2half(y0);
        y_f16[(size_t)row * (size_t)N + (size_t)(nt * 16 + dn1)] = __float2half(y1);
    }
}

// ============================================================================
// 7. 2-Launch Cooperative Fused Decode MoE for EXL3
//    Per-128-Col Atomic Completion Counters + In-Block Hadamard (bsz=1)
//    + Multi-Token Run-Table Expert Coalescing (bsz>1)
// ============================================================================

__device__ __forceinline__ void fwht128_warp_4x32(float& v0, float& v1, float& v2, float& v3, int lane) {
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    float s0 = v0 + v1, d0 = v0 - v1;
    float s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        float p0 = __shfl_xor_sync(0xffffffffu, h0, step);
        float p1 = __shfl_xor_sync(0xffffffffu, h1, step);
        float p2 = __shfl_xor_sync(0xffffffffu, h2, step);
        float p3 = __shfl_xor_sync(0xffffffffu, h3, step);
        float sign = ((lane & step) == 0) ? 1.0f : -1.0f;
        h0 = fmaf(h0, sign, p0);
        h1 = fmaf(h1, sign, p1);
        h2 = fmaf(h2, sign, p2);
        h3 = fmaf(h3, sign, p3);
    }
    v0 = h0 * kInvSqrt128;
    v1 = h1 * kInvSqrt128;
    v2 = h2 * kInvSqrt128;
    v3 = h3 * kInvSqrt128;
}

__device__ __forceinline__ float decode_exl3_mul1_f32(uint32_t x16) {
    const uint32_t p = x16 * 0x83DCD12Du;
    const uint32_t bsum = __dp4a(p, 0x01010101u, 0u);
    const float k_inv = __half2float(__ushort_as_half(0x1EEEu));
    const float k_bias = __half2float(__ushort_as_half(0xC931u));
    return k_inv * (float)(1024u + bsum) + k_bias;
}

// Launch 1: Gate + Up + per-128-col atomic completion -> fused svh + SiLU(*up) + down_suh + FWHT-128.
// For bsz == 1: runs input suh + FWHT-128 in-block (zero global scratch round-trip).
// For bsz > 1: builds compact run table grouping identical expert_id slots so each expert's
//              trellis weights are loaded once across all tokens routed to it.
// Grid: (inter_dim / 128, split_k, num_work_units), block: 256 (8 warps = 8 16-col tiles = 128 cols).
__global__ __launch_bounds__(256, 2)
void exl3_coop_moe_launch1_kernel(
    const half* __restrict__ x_f16,
    const int32_t* __restrict__ expert_ids,
    const uint32_t* const* __restrict__ gate_trellis,
    const uint32_t* const* __restrict__ up_trellis,
    const half* const* __restrict__ gate_suh,
    const half* const* __restrict__ gate_svh,
    const half* const* __restrict__ up_svh,
    const half* const* __restrict__ down_suh,
    float* __restrict__ gate_partials,   // [slots, inter_dim]
    float* __restrict__ up_partials,     // [slots, inter_dim]
    float* __restrict__ act_out,         // [slots, inter_dim]
    int32_t* __restrict__ ctr_a,         // [slots, inter_dim / 128]
    int32_t* __restrict__ runs_buf,      // [2 + (slots + 1) + slots]
    int32_t bsz,
    int32_t top_k,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t bits2,
    int32_t gated,
    int32_t split_k)
{
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t slots = bsz * top_k;
    const int32_t col_chunk = (int32_t)blockIdx.x;  // 0 .. inter_dim/128 - 1
    const int32_t sk = (int32_t)blockIdx.y;         // 0 .. split_k - 1
    const int32_t unit_idx = (int32_t)blockIdx.z;   // slot (bsz==1) or run_idx (bsz>1)
    const int32_t chunks_i = inter_dim >> 7;

    // Build compact run table in shared memory for bsz > 1 (also mirrors to runs_buf for observability).
    __shared__ int32_t sh_run_n;
    __shared__ int32_t sh_run_start[65];
    __shared__ int32_t sh_order[64];
    if (bsz > 1) {
        if (tid == 0) {
            uint64_t used_mask = 0ull;
            int32_t n_runs = 0;
            int32_t pos = 0;
            for (int32_t i = 0; i < slots; ++i) {
                if ((used_mask >> i) & 1ull) continue;
                const int32_t eid = expert_ids[i];
                sh_run_start[n_runs] = pos;
                for (int32_t j = i; j < slots; ++j) {
                    if (!((used_mask >> j) & 1ull) && expert_ids[j] == eid) {
                        used_mask |= (1ull << j);
                        sh_order[pos++] = j;
                    }
                }
                ++n_runs;
            }
            sh_run_start[n_runs] = pos;
            sh_run_n = n_runs;
            if (col_chunk == 0 && sk == 0 && unit_idx == 0 && runs_buf) {
                runs_buf[0] = n_runs;
                runs_buf[1] = 0;
                for (int32_t i = 0; i <= n_runs; ++i) runs_buf[2 + i] = sh_run_start[i];
                for (int32_t i = 0; i < slots; ++i) runs_buf[2 + (slots + 1) + i] = sh_order[i];
            }
        }
        __syncthreads();
        if (unit_idx >= sh_run_n) return;
    } else {
        if (unit_idx >= slots) return;
    }

    const int32_t run_begin = (bsz > 1) ? sh_run_start[unit_idx] : unit_idx;
    const int32_t run_end   = (bsz > 1) ? sh_run_start[unit_idx + 1] : (unit_idx + 1);
    const int32_t run_len   = run_end - run_begin;
    const int32_t first_slot = (bsz > 1) ? sh_order[run_begin] : unit_idx;
    const int32_t eid = expert_ids[first_slot];
    if (eid < 0) return;

    const int32_t ntiles = inter_dim >> 4;
    const int32_t k_chunks128 = hidden_dim >> 7;
    const int32_t c_per_sk = (k_chunks128 + split_k - 1) / split_k;
    const int32_t kc_begin = sk * c_per_sk;
    int32_t kc_end = kc_begin + c_per_sk;
    if (kc_end > k_chunks128) kc_end = k_chunks128;

    const int32_t nt = col_chunk * 8 + warp;  // 8 warps cover 128 output columns
    const int32_t tile_u32 = 4 * bits2;
    const int dn0 = lane >> 2;
    const int dn1 = dn0 + 8;
    const int kl = lane & 3;

    const uint32_t* g_tr = gate_trellis ? gate_trellis[eid] : nullptr;
    const uint32_t* u_tr = up_trellis ? up_trellis[eid] : nullptr;
    const half* suh_ptr = gate_suh ? gate_suh[eid] : nullptr;

    __shared__ uint32_t sh_gtile[8][68];
    __shared__ uint32_t sh_utile[8][68];
    __shared__ float sh_x128[4][132];  // Up to 4 coalesced slots per run (bounded per sub-batch, +4 pad avoids bank conflicts)

    // Process slots in chunks of up to 4 so registers & shared memory stay compact (STACK:0).
    for (int32_t sub = 0; sub < run_len; sub += 4) {
        const int32_t sub_len = (run_len - sub < 4) ? (run_len - sub) : 4;
        float acc_g0[4] = {}, acc_g1[4] = {};
        float acc_u0[4] = {}, acc_u1[4] = {};

        for (int32_t kc = kc_begin; kc < kc_end; ++kc) {
            const int32_t k_base = kc * 128;

            // Load + in-block input suh + FWHT-128 for every slot in this sub-run.
            for (int32_t s = 0; s < sub_len; ++s) {
                if (warp == s) {
                    const int32_t slot = (bsz > 1) ? sh_order[run_begin + sub + s] : unit_idx;
                    const int32_t tok = slot / top_k;
                    const half* xr = x_f16 + (size_t)tok * (size_t)hidden_dim + k_base;
                    float v0 = __half2float(xr[lane * 4 + 0]);
                    float v1 = __half2float(xr[lane * 4 + 1]);
                    float v2 = __half2float(xr[lane * 4 + 2]);
                    float v3 = __half2float(xr[lane * 4 + 3]);
                    if (suh_ptr) {
                        v0 *= __half2float(suh_ptr[k_base + lane * 4 + 0]);
                        v1 *= __half2float(suh_ptr[k_base + lane * 4 + 1]);
                        v2 *= __half2float(suh_ptr[k_base + lane * 4 + 2]);
                        v3 *= __half2float(suh_ptr[k_base + lane * 4 + 3]);
                        fwht128_warp_4x32(v0, v1, v2, v3, lane);
                    }
                    sh_x128[s][lane * 4 + 0] = v0;
                    sh_x128[s][lane * 4 + 1] = v1;
                    sh_x128[s][lane * 4 + 2] = v2;
                    sh_x128[s][lane * 4 + 3] = v3;
                }
            }
            __syncthreads();

            // 8 K-tiles of 16 elements inside this 128-element K-chunk.
            // Each expert's trellis tile is loaded ONCE and reused across all sub_len coalesced tokens!
            for (int32_t kt_loc = 0; kt_loc < 8; ++kt_loc) {
                const int32_t kt = kc * 8 + kt_loc;
                if (gated && g_tr) {
                    const uint32_t* tp = g_tr + ((size_t)kt * (size_t)ntiles + (size_t)nt) * (size_t)tile_u32;
                    if (lane < tile_u32) sh_gtile[warp][lane] = tp[lane];
                    if (lane + 32 < tile_u32) sh_gtile[warp][lane + 32] = tp[lane + 32];
                }
                if (u_tr) {
                    const uint32_t* tp = u_tr + ((size_t)kt * (size_t)ntiles + (size_t)nt) * (size_t)tile_u32;
                    if (lane < tile_u32) sh_utile[warp][lane] = tp[lane];
                    if (lane + 32 < tile_u32) sh_utile[warp][lane + 32] = tp[lane + 32];
                }
                __syncwarp();

                const int k0 = kt_loc * 16 + kl * 2 + 0;
                const int k1 = kt_loc * 16 + kl * 2 + 1;
                const int k2 = kt_loc * 16 + 8 + kl * 2 + 0;
                const int k3 = kt_loc * 16 + 8 + kl * 2 + 1;

                if (gated && g_tr) {
                    uint32_t wq[8];
                    exl3_extract_8w(sh_gtile[warp], bits2, lane, wq);
                    float w[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) w[i] = decode_exl3_mul1_f32(wq[i]);
                    #pragma unroll
                    for (int32_t s = 0; s < 4; ++s) {
                        if (s >= sub_len) break;
                        const float x0 = sh_x128[s][k0];
                        const float x1 = sh_x128[s][k1];
                        const float x2 = sh_x128[s][k2];
                        const float x3 = sh_x128[s][k3];
                        acc_g0[s] += w[0] * x0 + w[1] * x1 + w[2] * x2 + w[3] * x3;
                        acc_g1[s] += w[4] * x0 + w[5] * x1 + w[6] * x2 + w[7] * x3;
                    }
                }
                if (u_tr) {
                    uint32_t wq[8];
                    exl3_extract_8w(sh_utile[warp], bits2, lane, wq);
                    float w[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) w[i] = decode_exl3_mul1_f32(wq[i]);
                    #pragma unroll
                    for (int32_t s = 0; s < 4; ++s) {
                        if (s >= sub_len) break;
                        const float x0 = sh_x128[s][k0];
                        const float x1 = sh_x128[s][k1];
                        const float x2 = sh_x128[s][k2];
                        const float x3 = sh_x128[s][k3];
                        acc_u0[s] += w[0] * x0 + w[1] * x1 + w[2] * x2 + w[3] * x3;
                        acc_u1[s] += w[4] * x0 + w[5] * x1 + w[6] * x2 + w[7] * x3;
                    }
                }
                __syncwarp();
            }
            __syncthreads();
        }

        // Reduce within each 4-lane kl group and accumulate split-K partials + atomic completion.
        #pragma unroll
        for (int32_t s = 0; s < 4; ++s) {
            if (s >= sub_len) break;
            const int32_t slot = (bsz > 1) ? sh_order[run_begin + sub + s] : unit_idx;

            acc_g0[s] += __shfl_xor_sync(0xffffffffu, acc_g0[s], 1);
            acc_g0[s] += __shfl_xor_sync(0xffffffffu, acc_g0[s], 2);
            acc_g1[s] += __shfl_xor_sync(0xffffffffu, acc_g1[s], 1);
            acc_g1[s] += __shfl_xor_sync(0xffffffffu, acc_g1[s], 2);

            acc_u0[s] += __shfl_xor_sync(0xffffffffu, acc_u0[s], 1);
            acc_u0[s] += __shfl_xor_sync(0xffffffffu, acc_u0[s], 2);
            acc_u1[s] += __shfl_xor_sync(0xffffffffu, acc_u1[s], 1);
            acc_u1[s] += __shfl_xor_sync(0xffffffffu, acc_u1[s], 2);

            const size_t row_off = (size_t)slot * (size_t)inter_dim;
            if (kl == 0) {
                if (gated) {
                    atomicAdd(&gate_partials[row_off + (size_t)(nt * 16 + dn0)], acc_g0[s]);
                    atomicAdd(&gate_partials[row_off + (size_t)(nt * 16 + dn1)], acc_g1[s]);
                }
                atomicAdd(&up_partials[row_off + (size_t)(nt * 16 + dn0)], acc_u0[s]);
                atomicAdd(&up_partials[row_off + (size_t)(nt * 16 + dn1)], acc_u1[s]);
            }
            __syncthreads();
            __threadfence();

            __shared__ int32_t sh_is_last;
            if (tid == 0) {
                const int32_t prev = atomicAdd(&ctr_a[slot * chunks_i + col_chunk], 1);
                sh_is_last = (prev + 1 == split_k) ? 1 : 0;
            }
            __syncthreads();

            if (sh_is_last) {
                // Last split-K CTA for (slot, col_chunk): fuse svh + SiLU(*up) + down_suh + FWHT-128
                // and reset partials + counter to 0 for CUDA-graph replayability!
                if (warp == 0) {
                    const int32_t c_base = col_chunk * 128;
                    const half* g_svh_p = gate_svh ? gate_svh[eid] : nullptr;
                    const half* u_svh_p = up_svh ? up_svh[eid] : nullptr;
                    const half* d_suh_p = down_suh ? down_suh[eid] : nullptr;

                    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                    if (gated) {
                        g0 = atomicExch(&gate_partials[row_off + c_base + lane * 4 + 0], 0.0f);
                        g1 = atomicExch(&gate_partials[row_off + c_base + lane * 4 + 1], 0.0f);
                        g2 = atomicExch(&gate_partials[row_off + c_base + lane * 4 + 2], 0.0f);
                        g3 = atomicExch(&gate_partials[row_off + c_base + lane * 4 + 3], 0.0f);
                        if (g_svh_p) {
                            fwht128_warp_4x32(g0, g1, g2, g3, lane);
                            g0 *= __half2float(g_svh_p[c_base + lane * 4 + 0]);
                            g1 *= __half2float(g_svh_p[c_base + lane * 4 + 1]);
                            g2 *= __half2float(g_svh_p[c_base + lane * 4 + 2]);
                            g3 *= __half2float(g_svh_p[c_base + lane * 4 + 3]);
                        }
                    }

                    float u0 = atomicExch(&up_partials[row_off + c_base + lane * 4 + 0], 0.0f);
                    float u1 = atomicExch(&up_partials[row_off + c_base + lane * 4 + 1], 0.0f);
                    float u2 = atomicExch(&up_partials[row_off + c_base + lane * 4 + 2], 0.0f);
                    float u3 = atomicExch(&up_partials[row_off + c_base + lane * 4 + 3], 0.0f);
                    if (u_svh_p) {
                        fwht128_warp_4x32(u0, u1, u2, u3, lane);
                        u0 *= __half2float(u_svh_p[c_base + lane * 4 + 0]);
                        u1 *= __half2float(u_svh_p[c_base + lane * 4 + 1]);
                        u2 *= __half2float(u_svh_p[c_base + lane * 4 + 2]);
                        u3 *= __half2float(u_svh_p[c_base + lane * 4 + 3]);
                    }

                    float a0, a1, a2, a3;
                    if (gated) {
                        a0 = (g0 / (1.0f + expf(-g0))) * u0;
                        a1 = (g1 / (1.0f + expf(-g1))) * u1;
                        a2 = (g2 / (1.0f + expf(-g2))) * u2;
                        a3 = (g3 / (1.0f + expf(-g3))) * u3;
                    } else {
                        a0 = u0 / (1.0f + expf(-u0));
                        a1 = u1 / (1.0f + expf(-u1));
                        a2 = u2 / (1.0f + expf(-u2));
                        a3 = u3 / (1.0f + expf(-u3));
                    }

                    if (d_suh_p) {
                        a0 *= __half2float(d_suh_p[c_base + lane * 4 + 0]);
                        a1 *= __half2float(d_suh_p[c_base + lane * 4 + 1]);
                        a2 *= __half2float(d_suh_p[c_base + lane * 4 + 2]);
                        a3 *= __half2float(d_suh_p[c_base + lane * 4 + 3]);
                        fwht128_warp_4x32(a0, a1, a2, a3, lane);
                    }

                    act_out[row_off + c_base + lane * 4 + 0] = a0;
                    act_out[row_off + c_base + lane * 4 + 1] = a1;
                    act_out[row_off + c_base + lane * 4 + 2] = a2;
                    act_out[row_off + c_base + lane * 4 + 3] = a3;
                    if (lane == 0) {
                        atomicExch(&ctr_a[slot * chunks_i + col_chunk], 0);
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Launch 2: Down projection + per-(token, 128-col-chunk) atomic completion ->
//           fused down_svh + routing_weight combine + optional shared-expert sigmoid gate -> out_f16.
// Grid: (hidden_dim / 128, split_k, slots), block: 256 (8 warps = 128 output columns).
__global__ __launch_bounds__(256, 2)
void exl3_coop_moe_launch2_kernel(
    const half* __restrict__ x_f16,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ routing_weights,
    const uint32_t* const* __restrict__ down_trellis,
    const half* const* __restrict__ down_svh,
    const half* __restrict__ shared_gate_w_f16,
    const half* __restrict__ shared_out_f16,
    const float* __restrict__ act_out,       // [slots, inter_dim]
    float* __restrict__ down_partials,       // [bsz, hidden_dim]
    half* __restrict__ out_f16,              // [bsz, hidden_dim]
    int32_t* __restrict__ ctr_b,             // [bsz, hidden_dim / 128]
    int32_t bsz,
    int32_t top_k,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t bits2,
    int32_t split_k)
{
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t col_chunk = (int32_t)blockIdx.x;
    const int32_t sk = (int32_t)blockIdx.y;
    const int32_t slot = (int32_t)blockIdx.z;
    const int32_t slots = bsz * top_k;
    if (slot >= slots) return;

    const int32_t tok = slot / top_k;
    const int32_t eid = expert_ids[slot];
    if (eid < 0) return;
    const float r_weight = routing_weights[slot];
    const int32_t chunks_h = hidden_dim >> 7;
    const int32_t ntiles = hidden_dim >> 4;
    const int32_t ktiles = inter_dim >> 4;
    const int32_t kt_per_sk = (ktiles + split_k - 1) / split_k;
    const int32_t kt_begin = sk * kt_per_sk;
    int32_t kt_end = kt_begin + kt_per_sk;
    if (kt_end > ktiles) kt_end = ktiles;

    const int32_t nt = col_chunk * 8 + warp;
    const int32_t tile_u32 = 4 * bits2;
    const int dn0 = lane >> 2;
    const int dn1 = dn0 + 8;
    const int kl = lane & 3;

    const uint32_t* d_tr = down_trellis[eid];
    const float* a_row = act_out + (size_t)slot * (size_t)inter_dim;

    __shared__ uint32_t sh_tile[8][68];
    __shared__ float sh_out128[128];

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int32_t kt = kt_begin; kt < kt_end; ++kt) {
        const uint32_t* tp = d_tr + ((size_t)kt * (size_t)ntiles + (size_t)nt) * (size_t)tile_u32;
        if (lane < tile_u32) sh_tile[warp][lane] = tp[lane];
        if (lane + 32 < tile_u32) sh_tile[warp][lane + 32] = tp[lane + 32];
        __syncwarp();

        uint32_t wq[8];
        exl3_extract_8w(sh_tile[warp], bits2, lane, wq);

        const int k0 = kt * 16 + kl * 2 + 0;
        const int k1 = kt * 16 + kl * 2 + 1;
        const int k2 = kt * 16 + 8 + kl * 2 + 0;
        const int k3 = kt * 16 + 8 + kl * 2 + 1;
        const float x0 = a_row[k0];
        const float x1 = a_row[k1];
        const float x2 = a_row[k2];
        const float x3 = a_row[k3];

        acc0 += decode_exl3_mul1_f32(wq[0]) * x0 + decode_exl3_mul1_f32(wq[1]) * x1 +
                decode_exl3_mul1_f32(wq[2]) * x2 + decode_exl3_mul1_f32(wq[3]) * x3;
        acc1 += decode_exl3_mul1_f32(wq[4]) * x0 + decode_exl3_mul1_f32(wq[5]) * x1 +
                decode_exl3_mul1_f32(wq[6]) * x2 + decode_exl3_mul1_f32(wq[7]) * x3;
        __syncwarp();
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

    if (kl == 0) {
        sh_out128[warp * 16 + dn0] = acc0;
        sh_out128[warp * 16 + dn1] = acc1;
    }
    __syncthreads();

    // Apply per-expert down_svh (with FWHT-128) and routing weight before adding to token accumulator.
    const int32_t c_base = col_chunk * 128;
    const size_t tok_off = (size_t)tok * (size_t)hidden_dim;
    if (warp == 0) {
        float y0 = sh_out128[lane * 4 + 0];
        float y1 = sh_out128[lane * 4 + 1];
        float y2 = sh_out128[lane * 4 + 2];
        float y3 = sh_out128[lane * 4 + 3];
        const half* d_svh_p = down_svh ? down_svh[eid] : nullptr;
        if (d_svh_p) {
            fwht128_warp_4x32(y0, y1, y2, y3, lane);
            y0 *= __half2float(d_svh_p[c_base + lane * 4 + 0]);
            y1 *= __half2float(d_svh_p[c_base + lane * 4 + 1]);
            y2 *= __half2float(d_svh_p[c_base + lane * 4 + 2]);
            y3 *= __half2float(d_svh_p[c_base + lane * 4 + 3]);
        }
        atomicAdd(&down_partials[tok_off + c_base + lane * 4 + 0], y0 * r_weight);
        atomicAdd(&down_partials[tok_off + c_base + lane * 4 + 1], y1 * r_weight);
        atomicAdd(&down_partials[tok_off + c_base + lane * 4 + 2], y2 * r_weight);
        atomicAdd(&down_partials[tok_off + c_base + lane * 4 + 3], y3 * r_weight);
    }
    __syncthreads();
    __threadfence();

    __shared__ int32_t sh_is_last;
    if (tid == 0) {
        const int32_t prev = atomicAdd(&ctr_b[tok * chunks_h + col_chunk], 1);
        sh_is_last = (prev + 1 == split_k * top_k) ? 1 : 0;
    }
    __syncthreads();

    if (sh_is_last && warp == 0) {
        float sh_gate = 0.0f;
        if (shared_gate_w_f16 && shared_out_f16) {
            float dot = 0.0f;
            const half* xr = x_f16 + tok_off;
            for (int32_t k = lane; k < hidden_dim; k += 32) {
                dot += __half2float(xr[k]) * __half2float(shared_gate_w_f16[k]);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            sh_gate = 1.0f / (1.0f + expf(-dot));
        }

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int32_t col = c_base + lane * 4 + s;
            float v = atomicExch(&down_partials[tok_off + col], 0.0f);
            if (shared_gate_w_f16 && shared_out_f16) {
                v += sh_gate * __half2float(shared_out_f16[tok_off + col]);
            }
            out_f16[tok_off + col] = __float2half(v);
        }
        if (lane == 0) {
            atomicExch(&ctr_b[tok * chunks_h + col_chunk], 0);
        }
    }
}


}  // namespace

extern "C" {

es_status_t es_exl3_dual_dp4a_mul1_gemv_f16(
    const void* x_f16,
    const uint32_t* trellis_u32,
    void* y_f16,
    int32_t M,
    int32_t K,
    int32_t N,
    int32_t bits2,
    int32_t residual_mode,
    es_stream_t stream)
{
    if (!x_f16 || !trellis_u32 || !y_f16 ||
        M <= 0 || K <= 0 || N <= 0 || (K & 15) != 0 || (N & 15) != 0 ||
        bits2 < 4 || bits2 > 12) {
        return ES_ERR_INVALID_ARG;
    }
    dim3 grid((unsigned)(N >> 4), (unsigned)M, 1);
    exl3_dual_dp4a_mul1_gemv_f16_kernel<<<grid, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const half*>(x_f16), trellis_u32, static_cast<half*>(y_f16), M, K, N, bits2, residual_mode);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_exl3_coop_decode_moe_f16(
    const void* x_f16,
    const int32_t* expert_ids,
    const float* routing_weights,
    const uint32_t* const* gate_trellis,
    const uint32_t* const* up_trellis,
    const uint32_t* const* down_trellis,
    const void* const* gate_suh,
    const void* const* gate_svh,
    const void* const* up_svh,
    const void* const* down_suh,
    const void* const* down_svh,
    const void* shared_gate_w_f16,
    const void* shared_out_f16,
    void* out_f16,
    float* scratch_f32,
    int32_t* scratch_i32,
    int32_t bsz,
    int32_t top_k,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t bits2,
    int32_t gated,
    es_stream_t stream)
{
    const int32_t slots = bsz * top_k;
    if (!x_f16 || !expert_ids || !routing_weights || !up_trellis || !down_trellis ||
        (gated && !gate_trellis) || !out_f16 || !scratch_f32 || !scratch_i32 ||
        bsz <= 0 || top_k <= 0 || slots > 64 ||
        hidden_dim <= 0 || inter_dim <= 0 || (hidden_dim & 127) != 0 || (inter_dim & 127) != 0 ||
        bits2 < 4 || bits2 > 12) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const int32_t chunks_i = inter_dim >> 7;
    const int32_t chunks_h = hidden_dim >> 7;
    const int32_t split_k_1 = (hidden_dim >= 512) ? 2 : 1;
    const int32_t split_k_2 = (inter_dim >= 512) ? 2 : 1;

    // Partition static scratch_f32: [gate_partials | up_partials | act_out | down_partials]
    float* gate_partials = scratch_f32;
    float* up_partials   = gate_partials + (size_t)slots * (size_t)inter_dim;
    float* act_out       = up_partials   + (size_t)slots * (size_t)inter_dim;
    float* down_partials = act_out       + (size_t)slots * (size_t)inter_dim;

    // Partition static scratch_i32: [ctr_a | ctr_b | runs_buf]
    int32_t* ctr_a    = scratch_i32;
    int32_t* ctr_b    = ctr_a + (size_t)slots * (size_t)chunks_i;
    int32_t* runs_buf = ctr_b + (size_t)bsz   * (size_t)chunks_h;

    // Launch 1: Gate + Up + fused epilogue (svh + SiLU(*up) + down_suh + FWHT-128)
    dim3 grid1((unsigned)chunks_i, (unsigned)split_k_1, (unsigned)slots);
    exl3_coop_moe_launch1_kernel<<<grid1, 256, 0, cu_stream>>>(
        static_cast<const half*>(x_f16), expert_ids, gate_trellis, up_trellis,
        reinterpret_cast<const half* const*>(gate_suh),
        reinterpret_cast<const half* const*>(gate_svh),
        reinterpret_cast<const half* const*>(up_svh),
        reinterpret_cast<const half* const*>(down_suh),
        gate_partials, up_partials, act_out, ctr_a, runs_buf,
        bsz, top_k, hidden_dim, inter_dim, bits2, gated, split_k_1);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    // Launch 2: Down + fused epilogue (down_svh + routing_weight combine + optional shared-expert gate)
    dim3 grid2((unsigned)chunks_h, (unsigned)split_k_2, (unsigned)slots);
    exl3_coop_moe_launch2_kernel<<<grid2, 256, 0, cu_stream>>>(
        static_cast<const half*>(x_f16), expert_ids, routing_weights, down_trellis,
        reinterpret_cast<const half* const*>(down_svh),
        static_cast<const half*>(shared_gate_w_f16),
        static_cast<const half*>(shared_out_f16),
        act_out, down_partials, static_cast<half*>(out_f16), ctr_b,
        bsz, top_k, hidden_dim, inter_dim, bits2, split_k_2);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
