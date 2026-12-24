// Register-only __byte_perm SWAR Tail-Biting 16-State Trellis KV Codec,
// Calibration-free Dual-Axis Variance-Balanced KV (arXiv:2612.20134),
// VQ_INDIRECT Fixed-Max + Deferred Power-of-Two 2^r Scale-Shift Softmax,
// and Race-Free Even/Odd Nibble-Paired V^T Writer.
//
// Stateless, stream-safe, zero static per-device globals or thread_local
// scratch, spill-free (STACK:0 LOCAL:0) across sm_87 / sm_89 / sm_120a.

#include "es_kernels/es_kv_synth.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

// ============================================================================
// 1. Register-only __byte_perm SWAR Tail-Biting 16-State Trellis KV Codec
// ============================================================================
// Dual-table pre-biased +64 uint32 immediates:
//   TA[0..7] = {0, 1, 2, 3, 4, 5, 6, 7}
//   TB[0..7] = {11, 15, 43, 47, 75, 79, 107, 111}
//   TA[a] + TB[b] spans [11, 118] (< 128 per byte => ZERO carry in single
//   32-bit add!). Subtracting 64 recovers symmetric levels in [-53, +54].
constexpr uint32_t kTrellisTALo = 0x03020100u;  // bytes 0..3: 0, 1, 2, 3
constexpr uint32_t kTrellisTAHi = 0x07060504u;  // bytes 4..7: 4, 5, 6, 7
constexpr uint32_t kTrellisTBLo = 0x2F2B0F0Bu;  // bytes 0..3: 11, 15, 43, 47
constexpr uint32_t kTrellisTBHi = 0x6F6B4F4Bu;  // bytes 4..7: 75, 79, 107, 111

constexpr int32_t kTrellisMaxDim = 512;
constexpr int32_t kTrellisEncThreads = 128;  // 8 half-warps (16 lanes = 16 states each)
constexpr int32_t kTrellisEncGroups = kTrellisEncThreads / 16;
constexpr size_t kTrellisEncSmemBytes =
    sizeof(uint8_t) * kTrellisEncGroups * kTrellisMaxDim * 4 +  // 2-bit backpointers (4 bytes/step)
    sizeof(uint8_t) * kTrellisEncGroups * (kTrellisMaxDim / 4); // packed symbols

static_assert(kTrellisEncThreads % 32 == 0, "Trellis encoder threads must be warp-aligned");
static_assert(kTrellisEncSmemBytes <= 48u * 1024u, "Trellis encoder SMEM exceeds 48 KiB budget");

__device__ __forceinline__ float trellis_codeword_scalar(uint32_t state, uint32_t sym2) {
    uint32_t idx_a = state & 7u;
    uint32_t idx_b = ((state >> 3) & 1u) | ((sym2 & 3u) << 1);
    uint32_t a = __byte_perm(kTrellisTALo, kTrellisTAHi, idx_a) & 0xFFu;
    uint32_t b = __byte_perm(kTrellisTBLo, kTrellisTBHi, idx_b) & 0xFFu;
    return static_cast<float>(static_cast<int32_t>(a + b) - 64);
}

// Warp-cooperative 16-state tail-biting Viterbi encoder:
// 16 lanes (half-warp) per row, 1 lane per trellis state => 1 metric float/lane,
// zero local register arrays, STACK:0 LOCAL:0.
__global__ __launch_bounds__(128)
void kv_trellis_encode_kernel(
    const float* __restrict__ x_in,
    int8_t* __restrict__ codes_out,
    float* __restrict__ scales_out,
    int32_t num_rows,
    int32_t dim) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t group_in_cta = tid >> 4;   // 0..7
    const int32_t s = tid & 15;              // trellis state 0..15
    const int32_t row = static_cast<int32_t>(blockIdx.x) * kTrellisEncGroups + group_in_cta;
    if (row >= num_rows) return;

    const uint32_t half_mask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    const float* row_x = x_in + static_cast<size_t>(row) * dim;
    int8_t* row_codes = codes_out + static_cast<size_t>(row) * (dim >> 2);

    // Backpointer storage: 4 bytes (32 bits = 16 states * 2 bits) per step per group.
    __shared__ uint32_t s_bt[kTrellisEncGroups][kTrellisMaxDim];

    // Compute per-row max_abs across 16 lanes.
    float local_max = 0.0f;
    for (int32_t d = s; d < dim; d += 16) {
        local_max = fmaxf(local_max, fabsf(row_x[d]));
    }
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(half_mask, local_max, offset, 16));
    }
    const float scale = fmaxf(local_max / 63.0f, 1e-12f);
    const float inv_scale = 1.0f / scale;
    if (s == 0) {
        scales_out[row] = scale;
    }

    // 16-state transition: next_state = ((prev_state << 2) | sym2) & 0xF.
    // Therefore for state s: sym2 = s & 3, and the 4 predecessors are
    // p = (s >> 2) | (k << 2) for k in 0..3.
    const uint32_t sym2 = static_cast<uint32_t>(s & 3);
    float metric = 0.0f;

    // Tail-biting circular warm-up over last min(dim, 8) steps.
    const int32_t warmup = (dim < 8) ? dim : 8;
    for (int32_t w = dim - warmup; w < dim; ++w) {
        float target = row_x[w] * inv_scale;
        float best_c = 1e30f;
        #pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            uint32_t p = static_cast<uint32_t>(s >> 2) | (k << 2);
            float mp = __shfl_sync(half_mask, metric, static_cast<int>(p), 16);
            float q = trellis_codeword_scalar(p, sym2);
            float diff = target - q;
            float c = fmaf(diff, diff, mp);
            if (c < best_c) best_c = c;
        }
        // Renormalize metrics to prevent drift.
        float min_m = best_c;
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            min_m = fminf(min_m, __shfl_xor_sync(half_mask, min_m, offset, 16));
        }
        metric = best_c - min_m;
    }

    // Main Viterbi forward pass recording 2-bit backpointers per state.
    for (int32_t t = 0; t < dim; ++t) {
        float target = row_x[t] * inv_scale;
        float best_c = 1e30f;
        uint32_t best_k = 0u;
        #pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            uint32_t p = static_cast<uint32_t>(s >> 2) | (k << 2);
            float mp = __shfl_sync(half_mask, metric, static_cast<int>(p), 16);
            float q = trellis_codeword_scalar(p, sym2);
            float diff = target - q;
            float c = fmaf(diff, diff, mp);
            if (c < best_c) {
                best_c = c;
                best_k = k;
            }
        }
        // Pack 16 lanes' 2-bit best_k into one uint32_t via warp ballot (zero atomics).
        uint32_t b0 = __ballot_sync(half_mask, (best_k & 1u) != 0u);
        uint32_t b1 = __ballot_sync(half_mask, (best_k & 2u) != 0u);
        if (tid & 16) {
            b0 >>= 16;
            b1 >>= 16;
        }
        if (s == 0) {
            s_bt[group_in_cta][t] = (b0 & 0xFFFFu) | ((b1 & 0xFFFFu) << 16);
        }
        float min_m = best_c;
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            min_m = fminf(min_m, __shfl_xor_sync(half_mask, min_m, offset, 16));
        }
        metric = best_c - min_m;
    }

    // Pick best ending state across 16 lanes.
    float best_end = metric;
    int32_t best_s = s;
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        float om = __shfl_down_sync(half_mask, best_end, offset, 16);
        int32_t os = __shfl_down_sync(half_mask, best_s, offset, 16);
        if (om < best_end || (om == best_end && os < best_s)) {
            best_end = om;
            best_s = os;
        }
    }

    // Lane 0 performs traceback and writes packed 4x2-bit bytes.
    if (s == 0) {
        uint32_t cur = static_cast<uint32_t>(best_s);
        for (int32_t blk = (dim >> 2) - 1; blk >= 0; --blk) {
            uint8_t packed = 0u;
            #pragma unroll
            for (int32_t j = 3; j >= 0; --j) {
                int32_t t = (blk << 2) + j;
                uint32_t sym = cur & 3u;
                packed |= static_cast<uint8_t>(sym << (j * 2));
                uint32_t bt_word = s_bt[group_in_cta][t];
                uint32_t k0 = (bt_word >> cur) & 1u;
                uint32_t k1 = (bt_word >> (cur + 16u)) & 1u;
                uint32_t k = k0 | (k1 << 1);
                cur = (cur >> 2) | (k << 2);
            }
            row_codes[blk] = static_cast<int8_t>(packed);
        }
    }
}

// Register-only __byte_perm SWAR Tail-Biting 16-State Trellis Decoder:
// 1 thread per row; decodes 4 values per __byte_perm + zero-carry 32-bit add.
__global__ __launch_bounds__(256)
void kv_trellis_decode_swar_kernel(
    const int8_t* __restrict__ codes_in,
    const float* __restrict__ scales_in,
    float* __restrict__ x_out,
    int32_t num_rows,
    int32_t dim) {
    const int32_t row = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= num_rows) return;

    const int32_t num_bytes = dim >> 2;
    const int8_t* row_codes = codes_in + static_cast<size_t>(row) * num_bytes;
    float* row_out = x_out + static_cast<size_t>(row) * dim;
    const float scale = scales_in[row];

    // Tail-biting initial state reconstructed directly from last 2 symbols:
    // s_0 = ((u_{dim-2} << 2) | u_{dim-1}) & 0xF.
    uint32_t last_byte = static_cast<uint8_t>(row_codes[num_bytes - 1]);
    uint32_t u_prev2 = (last_byte >> 4) & 3u;
    uint32_t u_prev1 = (last_byte >> 6) & 3u;
    uint32_t state = ((u_prev2 << 2) | u_prev1) & 0xFu;

    for (int32_t b = 0; b < num_bytes; ++b) {
        uint32_t packed = static_cast<uint8_t>(row_codes[b]);
        uint32_t u0 = packed & 3u;
        uint32_t u1 = (packed >> 2) & 3u;
        uint32_t u2 = (packed >> 4) & 3u;
        uint32_t u3 = (packed >> 6) & 3u;

        // Build 4-lane selectors for dual-table __byte_perm (4 values/instruction).
        uint32_t s0 = state;
        uint32_t s1 = ((s0 << 2) | u0) & 0xFu;
        uint32_t s2 = ((s1 << 2) | u1) & 0xFu;
        uint32_t s3 = ((s2 << 2) | u2) & 0xFu;
        state = ((s3 << 2) | u3) & 0xFu;

        uint32_t sel_a = (s0 & 7u) | ((s1 & 7u) << 4) | ((s2 & 7u) << 8) | ((s3 & 7u) << 12);
        uint32_t ib0 = ((s0 >> 3) & 1u) | (u0 << 1);
        uint32_t ib1 = ((s1 >> 3) & 1u) | (u1 << 1);
        uint32_t ib2 = ((s2 >> 3) & 1u) | (u2 << 1);
        uint32_t ib3 = ((s3 >> 3) & 1u) | (u3 << 1);
        uint32_t sel_b = ib0 | (ib1 << 4) | (ib2 << 8) | (ib3 << 12);

        // Pre-biased +64 dual-table SWAR lookup + zero-carry 32-bit add (4 values at once).
        uint32_t va = __byte_perm(kTrellisTALo, kTrellisTAHi, sel_a);
        uint32_t vb = __byte_perm(kTrellisTBLo, kTrellisTBHi, sel_b);
        uint32_t q4 = va + vb;  // Each byte in [1, 127], strictly < 128 => zero carry!

        float4 out4;
        out4.x = static_cast<float>(static_cast<int32_t>(q4 & 0xFFu) - 64) * scale;
        out4.y = static_cast<float>(static_cast<int32_t>((q4 >> 8) & 0xFFu) - 64) * scale;
        out4.z = static_cast<float>(static_cast<int32_t>((q4 >> 16) & 0xFFu) - 64) * scale;
        out4.w = static_cast<float>(static_cast<int32_t>((q4 >> 24) & 0xFFu) - 64) * scale;
        reinterpret_cast<float4*>(row_out)[b] = out4;
    }
}

// ============================================================================
// 2. Calibration-free Dual-Axis Variance-Balanced KV + Fixed-Max Scale-Shift
//    Softmax + VQ_INDIRECT Decode + Race-Free Nibble-Paired V^T Writer
// ============================================================================

constexpr int32_t kVarBalMaxHeadDim = 128;
constexpr int32_t kSinkhornIters = 8;
constexpr int32_t kDecodeThreads = 128;  // 4 warps
constexpr int32_t kDecodeWarps = kDecodeThreads / 32;
constexpr size_t kDecodeSmemBytes =
    sizeof(float) * kVarBalMaxHeadDim +       // s_q_rot
    sizeof(float) * kDecodeWarps +            // s_warp_max / s_warp_sum
    sizeof(float) * kDecodeWarps * kVarBalMaxHeadDim;  // s_o_warps

static_assert(kDecodeThreads % 32 == 0, "Decode CTA threads must be warp-aligned");
static_assert(kDecodeSmemBytes <= 48u * 1024u, "Decode CTA SMEM exceeds 48 KiB budget");

__host__ __device__ __forceinline__ size_t align256_vb(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

// Portable warp max for non-negative floats using __reduce_max_sync on sm_80+.
__device__ __forceinline__ float warp_reduce_max_nonneg(float x) {
    float pos = fmaxf(x, 0.0f);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int32_t bits = __float_as_int(pos);
    int32_t mx = __reduce_max_sync(0xFFFFFFFFu, bits);
    return __int_as_float(mx);
#else
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        pos = fmaxf(pos, __shfl_xor_sync(0xFFFFFFFFu, pos, offset));
    }
    return pos;
#endif
}

__device__ __forceinline__ float warp_reduce_max_signed(float x) {
    // Shift by warp lane 0 value? Even simpler: standard shuffle for arbitrary signed,
    // plus non-negative refinement via __reduce_max_sync on __float_as_int(fmaxf(x - base, 0)).
    float base = __shfl_sync(0xFFFFFFFFu, x, 0);
    float diff = fmaxf(x - base, 0.0f);
    float max_diff = warp_reduce_max_nonneg(diff);
    return base + max_diff;
}

__device__ __forceinline__ float warp_reduce_sum_vb(float x) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xFFFFFFFFu, x, offset);
    }
    return x;
}

// FTZ-safe two-half power-of-two scaling: computes x * 2^r without subnormal flush.
__device__ __forceinline__ float es_scale_pow2i_ftz_safe(float x, int32_t r) {
    if (r < -252) return 0.0f;
    if (r > 127) r = 127;
    int32_t r1 = r >> 1;
    int32_t r2 = r - r1;
    float p1 = __int_as_float((r1 + 127) << 23);
    float p2 = __int_as_float((r2 + 127) << 23);
    return (x * p1) * p2;
}

// In-place normalized Sylvester Hadamard transform in shared memory for D in {32, 64, 128}.
__device__ __forceinline__ void cta_sylvester_hadamard_smem(float* s_buf, int32_t D) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    for (int32_t stride = 1; stride < D; stride <<= 1) {
        __syncthreads();
        if (tid < (D >> 1)) {
            int32_t block_id = tid / stride;
            int32_t offset = tid % stride;
            int32_t i0 = block_id * (stride << 1) + offset;
            int32_t i1 = i0 + stride;
            float a = s_buf[i0];
            float b = s_buf[i1];
            s_buf[i0] = a + b;
            s_buf[i1] = a - b;
        }
    }
    __syncthreads();
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
    if (tid < D) {
        s_buf[tid] *= inv_sqrt_d;
    }
    __syncthreads();
}

// Stage 1: Normalized Sylvester Hadamard transform on K -> k_rot [num_heads, seq_len, D].
__global__ __launch_bounds__(128)
void kv_varbal_hadamard_kernel(
    const float* __restrict__ k_in,
    float* __restrict__ k_rot,
    int32_t num_heads,
    int32_t seq_len,
    int32_t head_dim) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    if (h >= num_heads || t >= seq_len) return;

    __shared__ float s_vec[kVarBalMaxHeadDim];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const size_t base = (static_cast<size_t>(h) * seq_len + t) * head_dim;
    if (tid < head_dim) {
        s_vec[tid] = k_in[base + tid];
    }
    cta_sylvester_hadamard_smem(s_vec, head_dim);
    if (tid < head_dim) {
        k_rot[base + tid] = s_vec[tid];
    }
}

// Stage 2: 8-iteration log-domain Sinkhorn balancing per head (1 CTA per head).
// Computes log-row scales u[h, t] and log-col scales v[h, d], storing
// col_scale_out[h, d] = exp(-v[h, d]) for query absorption.
__global__ __launch_bounds__(128)
void kv_varbal_sinkhorn_kernel(
    const float* __restrict__ k_rot,
    float* __restrict__ u_log,
    float* __restrict__ col_scale_out,
    int32_t num_heads,
    int32_t seq_len,
    int32_t head_dim) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= num_heads) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const float* k_h = k_rot + static_cast<size_t>(h) * seq_len * head_dim;
    float* u_h = u_log + static_cast<size_t>(h) * seq_len;

    __shared__ float s_v[kVarBalMaxHeadDim];
    __shared__ float s_exp2v[kVarBalMaxHeadDim];

    if (tid < head_dim) {
        s_v[tid] = 0.0f;
        s_exp2v[tid] = 1.0f;
    }
    for (int32_t t = tid; t < seq_len; t += blockDim.x) {
        u_h[t] = 0.0f;
    }
    __syncthreads();

    const float inv_d = 1.0f / static_cast<float>(head_dim);
    const float inv_t = 1.0f / static_cast<float>(seq_len);

    for (int32_t iter = 0; iter < kSinkhornIters; ++iter) {
        // Row update: u[t] = -0.5 * log(mean_d(exp(2*v[d]) * (K_rot[t,d]^2 + 1e-6)))
        for (int32_t t = tid; t < seq_len; t += blockDim.x) {
            const size_t row_off = static_cast<size_t>(t) * head_dim;
            float sum = 0.0f;
            for (int32_t d = 0; d < head_dim; ++d) {
                float x = k_h[row_off + d];
                float m = fmaf(x, x, 1e-6f);
                sum = fmaf(s_exp2v[d], m, sum);
            }
            float u_val = -0.5f * logf(fmaxf(sum * inv_d, 1e-12f));
            u_h[t] = fminf(fmaxf(u_val, -6.0f), 6.0f);
        }
        __syncthreads();

        // Col update: v[d] = -0.5 * log(mean_t(exp(2*u[t]) * (K_rot[t,d]^2 + 1e-6)))
        if (tid < head_dim) {
            float sum = 0.0f;
            for (int32_t t = 0; t < seq_len; ++t) {
                float x = k_h[static_cast<size_t>(t) * head_dim + tid];
                float m = fmaf(x, x, 1e-6f);
                float e2u = expf(2.0f * u_h[t]);
                sum = fmaf(e2u, m, sum);
            }
            float v_val = -0.5f * logf(fmaxf(sum * inv_t, 1e-12f));
            v_val = fminf(fmaxf(v_val, -6.0f), 6.0f);
            s_v[tid] = v_val;
            s_exp2v[tid] = expf(2.0f * v_val);
        }
        __syncthreads();
    }

    if (tid < head_dim) {
        // Inverse col scale for Q_rot absorption: exp(-v[d]).
        col_scale_out[static_cast<size_t>(h) * head_dim + tid] = expf(-s_v[tid]);
    }
}

// Stage 3: Absorbed-scale asymmetric RTN quantization for K (4-bit) and V (2-bit).
__global__ __launch_bounds__(128)
void kv_varbal_quant_rtn_kernel(
    const float* __restrict__ k_rot,
    const float* __restrict__ v_in,
    const float* __restrict__ u_log,
    const float* __restrict__ col_scale_out,
    uint8_t* __restrict__ k4_out,
    float* __restrict__ k_scale_out,
    float* __restrict__ k_zp_out,
    uint8_t* __restrict__ v2_out,
    float* __restrict__ v_scale_out,
    float* __restrict__ v_zp_out,
    int32_t num_heads,
    int32_t seq_len,
    int32_t head_dim) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    if (h >= num_heads || t >= seq_len) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const size_t kv_base = (static_cast<size_t>(h) * seq_len + t) * head_dim;
    const size_t meta_idx = static_cast<size_t>(h) * seq_len + t;

    __shared__ float s_kbal[kVarBalMaxHeadDim];
    __shared__ float s_vraw[kVarBalMaxHeadDim];
    __shared__ float s_kmin, s_kscale, s_vmin, s_vscale;

    const float u_t = u_log[meta_idx];
    const float exp_u = expf(u_t);
    const float exp_neg_u = expf(-u_t);

    if (tid < head_dim) {
        // col_scale_out stores exp(-v[d]), so exp(v[d]) = 1 / col_scale_out.
        float inv_cs = 1.0f / fmaxf(col_scale_out[static_cast<size_t>(h) * head_dim + tid], 1e-12f);
        s_kbal[tid] = k_rot[kv_base + tid] * exp_u * inv_cs;
        s_vraw[tid] = v_in[kv_base + tid];
    }
    __syncthreads();

    if (tid == 0) {
        float kmn = s_kbal[0], kmx = s_kbal[0];
        float vmn = s_vraw[0], vmx = s_vraw[0];
        for (int32_t d = 1; d < head_dim; ++d) {
            kmn = fminf(kmn, s_kbal[d]);
            kmx = fmaxf(kmx, s_kbal[d]);
            vmn = fminf(vmn, s_vraw[d]);
            vmx = fmaxf(vmx, s_vraw[d]);
        }
        float ks = fmaxf((kmx - kmn) / 15.0f, 1e-12f);
        float vs = fmaxf((vmx - vmn) / 3.0f, 1e-12f);
        s_kmin = kmn;
        s_kscale = ks;
        s_vmin = vmn;
        s_vscale = vs;
        // Absorb exp(-u[t]) directly into K scale and zero-point!
        k_scale_out[meta_idx] = ks * exp_neg_u;
        k_zp_out[meta_idx] = kmn * exp_neg_u;
        v_scale_out[meta_idx] = vs;
        v_zp_out[meta_idx] = vmn;
    }
    __syncthreads();

    // Pack K4 (2 nibbles/byte)
    if (tid < (head_dim >> 1)) {
        const float inv_ks = 1.0f / s_kscale;
        int32_t q0 = __float2int_rn((s_kbal[tid * 2] - s_kmin) * inv_ks);
        int32_t q1 = __float2int_rn((s_kbal[tid * 2 + 1] - s_kmin) * inv_ks);
        q0 = max(0, min(15, q0));
        q1 = max(0, min(15, q1));
        k4_out[(static_cast<size_t>(h) * seq_len + t) * (head_dim >> 1) + tid] =
            static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
    }

    // Pack V2 (4x2-bit/byte)
    if (tid < (head_dim >> 2)) {
        const float inv_vs = 1.0f / s_vscale;
        int32_t d0 = tid * 4;
        int32_t q0 = max(0, min(3, __float2int_rn((s_vraw[d0 + 0] - s_vmin) * inv_vs)));
        int32_t q1 = max(0, min(3, __float2int_rn((s_vraw[d0 + 1] - s_vmin) * inv_vs)));
        int32_t q2 = max(0, min(3, __float2int_rn((s_vraw[d0 + 2] - s_vmin) * inv_vs)));
        int32_t q3 = max(0, min(3, __float2int_rn((s_vraw[d0 + 3] - s_vmin) * inv_vs)));
        v2_out[(static_cast<size_t>(h) * seq_len + t) * (head_dim >> 2) + tid] =
            static_cast<uint8_t>(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6));
    }
}

// VQ_INDIRECT per-query decode with Fixed-Max + deferred power-of-two 2^r
// scale-shift softmax (zero per-tile O rescaling, FTZ-safe two-half pow2i).
__global__ __launch_bounds__(128)
void kv_varbal_decode_indirect_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ k4_pool,
    const float* __restrict__ k_scale_pool,
    const float* __restrict__ k_zp_pool,
    const uint8_t* __restrict__ v2_pool,
    const float* __restrict__ v_scale_pool,
    const float* __restrict__ v_zp_pool,
    const float* __restrict__ col_scale_pool,
    const int32_t* __restrict__ req_row_ptr,
    const int32_t* __restrict__ seq_len_ptr,
    float* __restrict__ out,
    int32_t num_queries,
    int32_t num_reqs,
    int32_t num_heads,
    int32_t max_seq_len,
    int32_t head_dim,
    float sm_scale) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    const int32_t q = static_cast<int32_t>(blockIdx.y);
    if (q >= num_queries || h >= num_heads) return;

    const int32_t req_row = req_row_ptr[q];
    const int32_t seq_len = seq_len_ptr[q];
    if (req_row < 0 || req_row >= num_reqs || seq_len <= 0 || seq_len > max_seq_len) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;

    __shared__ float s_q[kVarBalMaxHeadDim];
    __shared__ float s_warp_tmp[kDecodeWarps];
    __shared__ float s_o_warps[kDecodeWarps][kVarBalMaxHeadDim];
    __shared__ int32_t s_r_max;
    __shared__ float s_l_total;

    const size_t q_base = (static_cast<size_t>(q) * num_heads + h) * head_dim;
    if (tid < head_dim) {
        s_q[tid] = q_in[q_base + tid];
    }
    // Transform query with Sylvester Hadamard + absorbed inverse column scale.
    cta_sylvester_hadamard_smem(s_q, head_dim);
    const size_t cs_base = (static_cast<size_t>(req_row) * num_heads + h) * head_dim;
    if (tid < head_dim) {
        s_q[tid] *= col_scale_pool[cs_base + tid] * sm_scale;
    }
    __syncthreads();

    const size_t head_seq_base = (static_cast<size_t>(req_row) * num_heads + h) * max_seq_len;
    const uint8_t* k4_h = k4_pool + head_seq_base * (head_dim >> 1);
    const float* ks_h = k_scale_pool + head_seq_base;
    const float* kz_h = k_zp_pool + head_seq_base;
    const uint8_t* v2_h = v2_pool + head_seq_base * (head_dim >> 2);
    const float* vs_h = v_scale_pool + head_seq_base;
    const float* vz_h = v_zp_pool + head_seq_base;

    // Pass 1 (Fixed-Max): compute exact global max logit across 0..seq_len-1
    // using __reduce_max_sync on __float_as_int(fmaxf(x, 0)).
    float local_max = -1e30f;
    for (int32_t t = tid; t < seq_len; t += blockDim.x) {
        const uint8_t* k_row = k4_h + static_cast<size_t>(t) * (head_dim >> 1);
        const float ks = ks_h[t];
        const float kz = kz_h[t];
        float dot = 0.0f;
        for (int32_t p = 0; p < (head_dim >> 1); ++p) {
            uint8_t byte = k_row[p];
            float k0 = fmaf(static_cast<float>(byte & 0xFu), ks, kz);
            float k1 = fmaf(static_cast<float>(byte >> 4), ks, kz);
            dot = fmaf(s_q[p * 2], k0, fmaf(s_q[p * 2 + 1], k1, dot));
        }
        local_max = fmaxf(local_max, dot);
    }

    float w_max = warp_reduce_max_signed(local_max);
    if (lane == 0) s_warp_tmp[warp] = w_max;
    __syncthreads();
    if (tid == 0) {
        float g_max = s_warp_tmp[0];
        #pragma unroll
        for (int w = 1; w < kDecodeWarps; ++w) {
            g_max = fmaxf(g_max, s_warp_tmp[w]);
        }
        // Integer log2 ceiling anchor r_max: guarantees s - r_max * ln(2) <= 0
        // for all tokens, eliminating all per-tile O rescaling!
        constexpr float kLog2E = 1.4426950408889634f;
        s_r_max = static_cast<int32_t>(ceilf(g_max * kLog2E));
    }
    __syncthreads();

    // Clear warp O accumulators in SMEM (no local array => STACK:0 LOCAL:0).
    for (int32_t d = lane; d < head_dim; d += 32) {
        s_o_warps[warp][d] = 0.0f;
    }
    __syncwarp();

    // Pass 2 (Zero per-tile O rescaling): accumulate deferred power-of-two
    // scale-shifted weights w_t = 2^(s_t * log2(e) - r_max) using FTZ-safe pow2i.
    const int32_t r_max = s_r_max;
    constexpr float kLog2E = 1.4426950408889634f;
    float local_l = 0.0f;

    // Each warp cooperates on token t: all 32 lanes compute dot & accumulate V.
    for (int32_t t = warp; t < seq_len; t += kDecodeWarps) {
        const uint8_t* k_row = k4_h + static_cast<size_t>(t) * (head_dim >> 1);
        const float ks = ks_h[t];
        const float kz = kz_h[t];
        float partial_dot = 0.0f;
        for (int32_t p = lane; p < (head_dim >> 1); p += 32) {
            uint8_t byte = k_row[p];
            float k0 = fmaf(static_cast<float>(byte & 0xFu), ks, kz);
            float k1 = fmaf(static_cast<float>(byte >> 4), ks, kz);
            partial_dot = fmaf(s_q[p * 2], k0, fmaf(s_q[p * 2 + 1], k1, partial_dot));
        }
        float dot = warp_reduce_sum_vb(partial_dot);

        // Split exponent into integer shift r_diff and fractional part f_rem in [-1, 0]:
        // 2^(dot*log2e - r_max) = 2^(f_rem) * 2^(r_diff) via FTZ-safe two-half pow2i.
        float log2_p = dot * kLog2E - static_cast<float>(r_max);
        int32_t r_diff = static_cast<int32_t>(floorf(log2_p));
        float f_rem = log2_p - static_cast<float>(r_diff);
        float w = es_scale_pow2i_ftz_safe(exp2f(f_rem), r_diff);

        if (lane == 0) {
            local_l += w;
        }

        const uint8_t* v_row = v2_h + static_cast<size_t>(t) * (head_dim >> 2);
        const float vs = vs_h[t];
        const float vz = vz_h[t];
        for (int32_t d = lane; d < head_dim; d += 32) {
            uint8_t vb = v_row[d >> 2];
            uint32_t q2 = (vb >> ((d & 3) * 2)) & 3u;
            float v_val = fmaf(static_cast<float>(q2), vs, vz);
            s_o_warps[warp][d] = fmaf(w, v_val, s_o_warps[warp][d]);
        }
    }

    if (lane == 0) {
        s_warp_tmp[warp] = local_l;
    }
    __syncthreads();

    if (tid == 0) {
        float l_sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < kDecodeWarps; ++w) {
            l_sum += s_warp_tmp[w];
        }
        s_l_total = fmaxf(l_sum, 1e-24f);
    }
    __syncthreads();

    if (tid < head_dim) {
        float o_sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < kDecodeWarps; ++w) {
            o_sum += s_o_warps[w][tid];
        }
        out[q_base + tid] = o_sum / s_l_total;
    }
}

// Race-free even/odd nibble-paired V^T writer:
// Each thread owns one unique byte k = pair_idx in vt_out[h, d, k].
__global__ __launch_bounds__(256)
void kv_write_vt_nibble_paired_kernel(
    const float* __restrict__ v_in,
    const float* __restrict__ v_scale,
    const float* __restrict__ v_zp,
    uint8_t* __restrict__ vt_out,
    int32_t num_heads,
    int32_t head_dim,
    int32_t max_seq_len,
    int32_t start_pos,
    int32_t num_tokens,
    int32_t first_pair,
    int32_t num_pairs) {
    const int32_t pair_offset = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t d = static_cast<int32_t>(blockIdx.y);
    const int32_t h = static_cast<int32_t>(blockIdx.z);
    if (h >= num_heads || d >= head_dim || pair_offset >= num_pairs) return;

    const int32_t k = first_pair + pair_offset;
    const int32_t t_even = k * 2;
    const int32_t t_odd = t_even + 1;
    const int32_t end_pos = start_pos + num_tokens;

    const size_t vt_idx = (static_cast<size_t>(h) * head_dim + d) * (max_seq_len >> 1) + k;
    uint8_t existing = (t_even < start_pos || t_odd >= end_pos) ? vt_out[vt_idx] : 0u;

    uint32_t n_even = existing & 0xFu;
    uint32_t n_odd = (existing >> 4) & 0xFu;

    if (t_even >= start_pos && t_even < end_pos) {
        int32_t rel = t_even - start_pos;
        float sc = fmaxf(v_scale[static_cast<size_t>(h) * num_tokens + rel], 1e-12f);
        float zp = v_zp[static_cast<size_t>(h) * num_tokens + rel];
        float val = v_in[(static_cast<size_t>(h) * num_tokens + rel) * head_dim + d];
        int32_t q = max(0, min(15, __float2int_rn((val - zp) / sc)));
        n_even = static_cast<uint32_t>(q);
    }

    if (t_odd >= start_pos && t_odd < end_pos) {
        int32_t rel = t_odd - start_pos;
        float sc = fmaxf(v_scale[static_cast<size_t>(h) * num_tokens + rel], 1e-12f);
        float zp = v_zp[static_cast<size_t>(h) * num_tokens + rel];
        float val = v_in[(static_cast<size_t>(h) * num_tokens + rel) * head_dim + d];
        int32_t q = max(0, min(15, __float2int_rn((val - zp) / sc)));
        n_odd = static_cast<uint32_t>(q);
    }

    vt_out[vt_idx] = static_cast<uint8_t>((n_even & 0xFu) | ((n_odd & 0xFu) << 4));
}

}  // namespace

extern "C" {

es_status_t es_kv_trellis_encode_i8(
    const float* x_in,
    int8_t* codes_out,
    float* scales_out,
    int32_t num_rows,
    int32_t dim,
    es_stream_t stream) {
    if (!x_in || !codes_out || !scales_out || num_rows <= 0 ||
        dim < 4 || dim > kTrellisMaxDim || (dim & 3) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    uint32_t grid = static_cast<uint32_t>((num_rows + kTrellisEncGroups - 1) / kTrellisEncGroups);
    kv_trellis_encode_kernel<<<grid, kTrellisEncThreads, 0, cu_stream>>>(
        x_in, codes_out, scales_out, num_rows, dim);
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_kv_trellis_decode_f32(
    const int8_t* codes_in,
    const float* scales_in,
    float* x_out,
    int32_t num_rows,
    int32_t dim,
    es_stream_t stream) {
    if (!codes_in || !scales_in || !x_out || num_rows <= 0 ||
        dim < 4 || (dim & 3) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    uint32_t grid = static_cast<uint32_t>((num_rows + 255) / 256);
    kv_trellis_decode_swar_kernel<<<grid, 256, 0, cu_stream>>>(
        codes_in, scales_in, x_out, num_rows, dim);
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

size_t es_kv_varbal_quant_scratch_bytes(
    int32_t num_heads,
    int32_t seq_len,
    int32_t head_dim) {
    if (num_heads <= 0 || seq_len <= 0 ||
        !(head_dim == 32 || head_dim == 64 || head_dim == 128)) {
        return 0;
    }
    const size_t k_rot_bytes = static_cast<size_t>(num_heads) * seq_len * head_dim * sizeof(float);
    const size_t u_log_bytes = static_cast<size_t>(num_heads) * seq_len * sizeof(float);
    return align256_vb(k_rot_bytes) + align256_vb(u_log_bytes);
}

es_status_t es_kv_varbal_quant_k4v2(
    const float* k_in,
    const float* v_in,
    uint8_t* k4_out,
    float* k_scale_out,
    float* k_zp_out,
    uint8_t* v2_out,
    float* v_scale_out,
    float* v_zp_out,
    float* col_scale_out,
    void* scratch,
    size_t scratch_bytes,
    int32_t num_heads,
    int32_t seq_len,
    int32_t head_dim,
    es_stream_t stream) {
    if (!k_in || !v_in || !k4_out || !k_scale_out || !k_zp_out ||
        !v2_out || !v_scale_out || !v_zp_out || !col_scale_out || !scratch) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_heads <= 0 || seq_len <= 0 || num_heads > 65535 ||
        !(head_dim == 32 || head_dim == 64 || head_dim == 128)) {
        return ES_ERR_INVALID_ARG;
    }
    const size_t req = es_kv_varbal_quant_scratch_bytes(num_heads, seq_len, head_dim);
    if (req == 0 || scratch_bytes < req) {
        return ES_ERR_INVALID_ARG;
    }

    auto* base = static_cast<uint8_t*>(scratch);
    const size_t k_rot_bytes = align256_vb(static_cast<size_t>(num_heads) * seq_len * head_dim * sizeof(float));
    float* k_rot = reinterpret_cast<float*>(base);
    float* u_log = reinterpret_cast<float*>(base + k_rot_bytes);

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    // 1. Sylvester Hadamard transform
    dim3 had_grid(static_cast<uint32_t>(seq_len), static_cast<uint32_t>(num_heads), 1u);
    kv_varbal_hadamard_kernel<<<had_grid, 128, 0, cu_stream>>>(
        k_in, k_rot, num_heads, seq_len, head_dim);

    // 2. 8-iteration log-domain Sinkhorn
    kv_varbal_sinkhorn_kernel<<<static_cast<uint32_t>(num_heads), 128, 0, cu_stream>>>(
        k_rot, u_log, col_scale_out, num_heads, seq_len, head_dim);

    // 3. Absorbed-scale asymmetric RTN
    kv_varbal_quant_rtn_kernel<<<had_grid, 128, 0, cu_stream>>>(
        k_rot, v_in, u_log, col_scale_out,
        k4_out, k_scale_out, k_zp_out, v2_out, v_scale_out, v_zp_out,
        num_heads, seq_len, head_dim);

    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_kv_varbal_decode_indirect_f32(
    const float* q_in,
    const uint8_t* k4_pool,
    const float* k_scale_pool,
    const float* k_zp_pool,
    const uint8_t* v2_pool,
    const float* v_scale_pool,
    const float* v_zp_pool,
    const float* col_scale_pool,
    const int32_t* req_row_ptr,
    const int32_t* seq_len_ptr,
    float* out,
    int32_t num_queries,
    int32_t num_reqs,
    int32_t num_heads,
    int32_t max_seq_len,
    int32_t head_dim,
    float sm_scale,
    es_stream_t stream) {
    if (!q_in || !k4_pool || !k_scale_pool || !k_zp_pool ||
        !v2_pool || !v_scale_pool || !v_zp_pool || !col_scale_pool ||
        !req_row_ptr || !seq_len_ptr || !out) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_queries <= 0 || num_reqs <= 0 || num_heads <= 0 || max_seq_len <= 0 ||
        num_queries > 65535 || num_heads > 65535 ||
        !(head_dim == 32 || head_dim == 64 || head_dim == 128)) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    dim3 grid(static_cast<uint32_t>(num_heads), static_cast<uint32_t>(num_queries), 1u);
    kv_varbal_decode_indirect_kernel<<<grid, kDecodeThreads, 0, cu_stream>>>(
        q_in, k4_pool, k_scale_pool, k_zp_pool, v2_pool, v_scale_pool, v_zp_pool,
        col_scale_pool, req_row_ptr, seq_len_ptr, out,
        num_queries, num_reqs, num_heads, max_seq_len, head_dim, sm_scale);
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_kv_write_vt_nibble_paired(
    const float* v_in,
    const float* v_scale,
    const float* v_zp,
    uint8_t* vt_out,
    int32_t num_heads,
    int32_t head_dim,
    int32_t max_seq_len,
    int32_t start_pos,
    int32_t num_tokens,
    es_stream_t stream) {
    if (!v_in || !v_scale || !v_zp || !vt_out ||
        num_heads <= 0 || head_dim <= 0 || max_seq_len <= 0 || (max_seq_len & 1) != 0 ||
        start_pos < 0 || num_tokens <= 0 || start_pos + num_tokens > max_seq_len ||
        num_heads > 65535 || head_dim > 65535) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t first_pair = start_pos >> 1;
    const int32_t last_pair = (start_pos + num_tokens - 1) >> 1;
    const int32_t num_pairs = last_pair - first_pair + 1;

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    dim3 grid(
        static_cast<uint32_t>((num_pairs + 255) / 256),
        static_cast<uint32_t>(head_dim),
        static_cast<uint32_t>(num_heads));
    kv_write_vt_nibble_paired_kernel<<<grid, 256, 0, cu_stream>>>(
        v_in, v_scale, v_zp, vt_out,
        num_heads, head_dim, max_seq_len, start_pos, num_tokens,
        first_pair, num_pairs);
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
