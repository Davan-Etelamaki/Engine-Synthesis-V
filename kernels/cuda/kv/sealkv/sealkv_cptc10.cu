#include "es_kernels/kv_cache.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

// ============================================================================
// SealKV CPTC-10 (10-state Convolutional / Trellis Quantization)
//   - Symmetric 64-entry E2M5 table (bit-exact in FP16 & BF16, exact zero mean)
//   - Tail-biting Viterbi encoder (2.0 bits/val payload + FP16 mean/scale)
//   - 64 KiB paired-word zero-bank-conflict LUT in dynamic shared memory
//   - Three-region rollback-proof ring layout (W_eff = 240, Delta = 208, ring = 256)
// ============================================================================

constexpr int32_t k_cptc10_states = 1024;
constexpr int32_t k_cptc10_max_head_dim = 256;
constexpr int32_t k_cptc10_ring_cap = 256;
constexpr int32_t k_cptc10_w_eff = 240;
constexpr int32_t k_cptc10_delta = 208;
constexpr int32_t k_cptc10_dec_warps = 8;
constexpr int32_t k_cptc10_dec_threads = k_cptc10_dec_warps * 32;  // 256
constexpr size_t k_cptc10_lut_elems = 32768u + 1024u;              // 66 KiB in uint16_t
constexpr size_t k_cptc10_max_smem_optin = 99u * 1024u;
constexpr float k_cptc10_tab_sigma = 2.0f;

// 64-entry symmetric E2M5 quantization table (m / 2^k, m < 64 => bit-exact in FP16 and BF16).
__device__ const float k_cptc10_tab64[64] = {
    -4.875f,     -4.0f,       -3.5f,       -3.1875f,    -2.9375f,    -2.75f,      -2.5625f,    -2.375f,
    -2.25f,      -2.0625f,    -1.96875f,   -1.84375f,   -1.71875f,   -1.59375f,   -1.5f,       -1.40625f,
    -1.3125f,    -1.21875f,   -1.125f,     -1.03125f,   -0.9375f,    -0.84375f,   -0.765625f,  -0.671875f,
    -0.59375f,   -0.515625f,  -0.4375f,    -0.3515625f, -0.2734375f, -0.1953125f, -0.1171875f, -0.0390625f,
     0.0390625f,  0.1171875f,  0.1953125f,  0.2734375f,  0.3515625f,  0.4375f,     0.515625f,   0.59375f,
     0.671875f,   0.765625f,   0.84375f,    0.9375f,     1.03125f,    1.125f,      1.21875f,    1.3125f,
     1.40625f,    1.5f,        1.59375f,    1.71875f,    1.84375f,    1.96875f,    2.0625f,     2.25f,
     2.375f,      2.5625f,     2.75f,       2.9375f,     3.1875f,     3.5f,        4.0f,        4.875f
};

__device__ __forceinline__ uint32_t cptc10_idx0(uint32_t w) {
    return ((0x39C0u * w) & 0xFFFFu) >> 10;
}

__device__ __forceinline__ uint32_t cptc10_idx1(uint32_t w) {
    return ((0x4E00u * w) & 0xFFFFu) >> 10;
}

__device__ __forceinline__ uint32_t cptc10_unpack_sym(const uint8_t* codes, int32_t step) {
    const uint8_t byte = codes[step >> 1];
    return (step & 1) ? static_cast<uint32_t>((byte >> 4) & 0xFu)
                      : static_cast<uint32_t>(byte & 0xFu);
}

// Reconstruct initial 10-bit tail-biting state from the last 10 bits of the cyclic 4-bit stream.
__device__ __forceinline__ uint32_t cptc10_tail_state(const uint8_t* codes, int32_t num_steps) {
    const uint32_t u_m3 = cptc10_unpack_sym(codes, num_steps - 3);
    const uint32_t u_m2 = cptc10_unpack_sym(codes, num_steps - 2);
    const uint32_t u_m1 = cptc10_unpack_sym(codes, num_steps - 1);
    return ((u_m3 & 0x3u) << 8) | (u_m2 << 4) | u_m1;
}

// Tail-biting Viterbi encoder: 1 CTA (256 threads) per vector of length head_dim.
// Each thread owns 4 of the 1024 trellis states.
__global__ void sealkv_cptc10_encode_f16_kernel(
    const half* __restrict__ src_f16,
    uint8_t* __restrict__ out_codes,
    half* __restrict__ out_meta_f16,
    int32_t num_vecs,
    int32_t head_dim)
{
    const int32_t vec_id = blockIdx.x;
    if (vec_id >= num_vecs) return;

    const int tid = threadIdx.x;  // 0..255
    const int32_t num_steps = head_dim >> 1;  // pairs per vector (<= 128)

    extern __shared__ uint8_t smem_raw[];
    // Shared memory layout:
    //   float   sh_x[k_cptc10_max_head_dim]       (1 KiB)
    //   float   sh_cost_a[1024]                   (4 KiB)
    //   float   sh_cost_b[1024]                   (4 KiB)
    //   float   sh_red[256]                       (1 KiB)
    //   int32_t sh_red_idx[256]                   (1 KiB)
    //   uint8_t sh_sym[128]                       (128 B)
    //   uint8_t sh_bp[num_steps * 512]            (up to 64 KiB for head_dim=256, 32 KiB for head_dim=128)
    float* sh_x = reinterpret_cast<float*>(smem_raw);
    float* sh_cost_a = sh_x + k_cptc10_max_head_dim;
    float* sh_cost_b = sh_cost_a + k_cptc10_states;
    float* sh_red = sh_cost_b + k_cptc10_states;
    int32_t* sh_red_idx = reinterpret_cast<int32_t*>(sh_red + 256);
    uint8_t* sh_sym = reinterpret_cast<uint8_t*>(sh_red_idx + 256);
    uint8_t* sh_bp = sh_sym + 128;

    const half* vec_in = src_f16 + static_cast<size_t>(vec_id) * head_dim;

    // 1. Load input vector & compute FP32 mean and RMS scale.
    float val = (tid < head_dim) ? __half2float(vec_in[tid]) : 0.0f;
    if (tid < head_dim) sh_x[tid] = val;
    sh_red[tid] = val;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sh_red[tid] += sh_red[tid + s];
        __syncthreads();
    }
    const float mean = sh_red[0] / static_cast<float>(head_dim);
    __syncthreads();

    float diff = (tid < head_dim) ? (sh_x[tid] - mean) : 0.0f;
    sh_red[tid] = diff * diff;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sh_red[tid] += sh_red[tid + s];
        __syncthreads();
    }
    const float rms = sqrtf(sh_red[0] / static_cast<float>(head_dim));
    const float scale = (rms > 1e-6f) ? (rms / k_cptc10_tab_sigma) : 0.0f;
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

    if (tid < head_dim) {
        sh_x[tid] = (sh_x[tid] - mean) * inv_scale;
    }
    if (tid == 0) {
        out_meta_f16[static_cast<size_t>(vec_id) * 2 + 0] = __float2half_rn(mean);
        out_meta_f16[static_cast<size_t>(vec_id) * 2 + 1] = __float2half_rn(scale);
    }

    // Precompute emission pair (v0, v1) in registers for each of this thread's 4 states.
    float ev0[4], ev1[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t s = static_cast<uint32_t>(tid * 4 + k);
        ev0[k] = k_cptc10_tab64[cptc10_idx0(s)];
        ev1[k] = k_cptc10_tab64[cptc10_idx1(s)];
        sh_cost_a[s] = 0.0f;
    }
    __syncthreads();

    float* prev_c = sh_cost_a;
    float* curr_c = sh_cost_b;

    // 2. Pass 1: Circular warm-up Viterbi to find optimal tail-biting anchor state s_star.
    for (int32_t step = 0; step < num_steps; ++step) {
        const float y0 = sh_x[step * 2 + 0];
        const float y1 = sh_x[step * 2 + 1];

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t ns = static_cast<uint32_t>(tid * 4 + k);
            const float d0 = y0 - ev0[k];
            const float d1 = y1 - ev1[k];
            const float emit = d0 * d0 + d1 * d1;
            const uint32_t base_ps = ns >> 4;
            float best = 1e30f;
            #pragma unroll
            for (uint32_t h = 0; h < 16u; ++h) {
                const float c = prev_c[base_ps | (h << 6)];
                if (c < best) best = c;
            }
            curr_c[ns] = best + emit;
        }
        __syncthreads();
        float* tmp = prev_c;
        prev_c = curr_c;
        curr_c = tmp;
    }

    // Find global argmin state s_star across 1024 states.
    float loc_min = 1e30f;
    int32_t loc_arg = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int32_t s = tid * 4 + k;
        const float c = prev_c[s];
        if (c < loc_min) {
            loc_min = c;
            loc_arg = s;
        }
    }
    sh_red[tid] = loc_min;
    sh_red_idx[tid] = loc_arg;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sh_red[tid + s] < sh_red[tid]) {
            sh_red[tid] = sh_red[tid + s];
            sh_red_idx[tid] = sh_red_idx[tid + s];
        }
        __syncthreads();
    }
    const uint32_t s_star = static_cast<uint32_t>(sh_red_idx[0]);

    // 3. Pass 2: Closed tail-biting Viterbi anchored at s_0 = s_star -> s_T = s_star.
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t s = static_cast<uint32_t>(tid * 4 + k);
        prev_c[s] = (s == s_star) ? 0.0f : 1e30f;
    }
    __syncthreads();

    for (int32_t step = 0; step < num_steps; ++step) {
        const float y0 = sh_x[step * 2 + 0];
        const float y1 = sh_x[step * 2 + 1];
        uint8_t* bp_row = sh_bp + static_cast<size_t>(step) * 512;

        uint8_t bp4[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t ns = static_cast<uint32_t>(tid * 4 + k);
            const float d0 = y0 - ev0[k];
            const float d1 = y1 - ev1[k];
            const float emit = d0 * d0 + d1 * d1;
            const uint32_t base_ps = ns >> 4;
            float best = 1e30f;
            uint8_t best_h = 0u;
            #pragma unroll
            for (uint32_t h = 0; h < 16u; ++h) {
                const float c = prev_c[base_ps | (h << 6)];
                if (c < best) {
                    best = c;
                    best_h = static_cast<uint8_t>(h);
                }
            }
            curr_c[ns] = best + emit;
            bp4[k] = best_h;
        }
        // Pack 4 x 4-bit backpointers into 2 bytes per thread.
        bp_row[tid * 2 + 0] = static_cast<uint8_t>((bp4[0] & 0xFu) | ((bp4[1] & 0xFu) << 4));
        bp_row[tid * 2 + 1] = static_cast<uint8_t>((bp4[2] & 0xFu) | ((bp4[3] & 0xFu) << 4));
        __syncthreads();

        float* tmp = prev_c;
        prev_c = curr_c;
        curr_c = tmp;
    }

    // 4. Backtrack from s_end = s_star so s_T == s_0 == s_star (exact closed cycle).
    if (tid == 0) {
        uint32_t s = s_star;
        for (int32_t step = num_steps - 1; step >= 0; --step) {
            sh_sym[step] = static_cast<uint8_t>(s & 0xFu);
            const uint8_t* bp_row = sh_bp + static_cast<size_t>(step) * 512;
            const uint8_t packed = bp_row[s >> 1];
            const uint32_t h = (s & 1u) ? ((packed >> 4) & 0xFu) : (packed & 0xFu);
            s = (s >> 4) | (h << 6);
        }
        uint8_t* dst = out_codes + static_cast<size_t>(vec_id) * (head_dim >> 2);
        for (int32_t i = 0; i < (num_steps >> 1); ++i) {
            dst[i] = static_cast<uint8_t>((sh_sym[i * 2] & 0xFu) | ((sh_sym[i * 2 + 1] & 0xFu) << 4));
        }
    }
}

// Fused 3-region rollback-proof SealKV CPTC-10 decode + attention kernel.
// Uses 64 KiB paired-word zero-bank-conflict LUT for v0:
//   index = ((w >> 1) << 6) | (lane << 1) | (w & 1)  (512 * 32 * 4 B = 64 KiB, 0% bank conflicts)
// plus 2 KiB LUT for v1 shared across 8 warps/CTA (256 threads, ~16.7% occ on sm_89/sm_120a).
__global__ __launch_bounds__(k_cptc10_dec_threads) void sealkv_cptc10_decode_attn_f16_kernel(
    const half* __restrict__ q_f16,
    const half* __restrict__ sink_k_f16,
    const half* __restrict__ sink_v_f16,
    const uint8_t* __restrict__ sealed_k_codes,
    const half* __restrict__ sealed_k_meta_f16,
    const uint8_t* __restrict__ sealed_v_codes,
    const half* __restrict__ sealed_v_meta_f16,
    const half* __restrict__ ring_k_f16,
    const half* __restrict__ ring_v_f16,
    half* __restrict__ out_f16,
    int32_t seq_len,
    int32_t sink_len,
    int32_t sealed_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale)
{
    extern __shared__ uint16_t smem_u16[];
    // 64 KiB paired-word zero-bank-conflict LUT for v0 (32768 uint16_t = 512 * 32 * 4 B)
    uint16_t* sh_lut_v0 = smem_u16;
    // 2 KiB LUT for v1 (1024 uint16_t)
    uint16_t* sh_lut_v1 = smem_u16 + 32768;
    // Cross-warp online-softmax reduction scratch (byte offset 67584 is 16-byte aligned).
    float* sh_m = reinterpret_cast<float*>(smem_u16 + k_cptc10_lut_elems);
    float* sh_l = sh_m + k_cptc10_dec_warps;
    float* sh_o = sh_l + k_cptc10_dec_warps;

    const int32_t qh = blockIdx.x;
    if (qh >= num_q_heads) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // Cooperatively populate the single 66 KiB LUT across all 8 warps.
    for (uint32_t w = static_cast<uint32_t>(tid); w < 1024u; w += static_cast<uint32_t>(k_cptc10_dec_threads)) {
        const uint16_t h0 = __half_as_ushort(__float2half_rn(k_cptc10_tab64[cptc10_idx0(w)]));
        const uint16_t h1 = __half_as_ushort(__float2half_rn(k_cptc10_tab64[cptc10_idx1(w)]));
        sh_lut_v1[w] = h1;
        const uint32_t row_base = (w >> 1) << 6;
        const uint32_t parity = w & 1u;
        for (uint32_t b = 0u; b < 32u; ++b) {
            sh_lut_v0[row_base | (b << 1) | parity] = h0;
        }
    }
    __syncthreads();

    const int32_t gqa_ratio = num_q_heads / num_kv_heads;
    const int32_t kvh = qh / gqa_ratio;
    const int32_t code_bytes = head_dim >> 2;
    const int32_t num_steps = head_dim >> 1;

    // Load Q into registers (each lane holds head_dim / 32 elements at indices lane + 32*r).
    constexpr int32_t k_max_r = k_cptc10_max_head_dim / 32;  // 8
    float q_reg[k_max_r];
    float acc_o[k_max_r];
    const int32_t n_r = head_dim >> 5;
    const half* q_ptr = q_f16 + static_cast<size_t>(qh) * head_dim;
    #pragma unroll
    for (int32_t r = 0; r < k_max_r; ++r) {
        q_reg[r] = (r < n_r) ? __half2float(q_ptr[r * 32 + lane]) : 0.0f;
        acc_o[r] = 0.0f;
    }

    float m_run = -INFINITY;
    float l_run = 0.0f;

    // Clamp sealed_tokens to rollback-proof boundary: sealed interior ends at <= seq_len - Delta
    // (or whatever caller committed within seq_len - sink_len).
    const int32_t eff_sink = (seq_len < sink_len) ? seq_len : sink_len;
    const int32_t max_possible_sealed = (seq_len > eff_sink) ? (seq_len - eff_sink) : 0;
    const int32_t eff_sealed = (sealed_tokens < max_possible_sealed) ? sealed_tokens : max_possible_sealed;
    const int32_t ring_start = eff_sink + eff_sealed;

    // Helper lambda for online softmax update given a token's dot product and V in registers.
    auto online_update = [&](float dot_partial, const float v_reg[k_max_r]) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot_partial += __shfl_xor_sync(0xffffffffu, dot_partial, offset);
        }
        const float score = dot_partial * sm_scale;
        const bool first = (l_run == 0.0f);
        const float m_new = (first || isnan(score)) ? score : fmaxf(m_run, score);
        const float alpha = first ? 0.0f : __expf(m_run - m_new);
        const float p = __expf(score - m_new);
        l_run = l_run * alpha + p;
        #pragma unroll
        for (int32_t r = 0; r < k_max_r; ++r) {
            if (r < n_r) {
                acc_o[r] = acc_o[r] * alpha + p * v_reg[r];
            }
        }
        m_run = m_new;
    };

    // Region 1: FP16 Sink [0, eff_sink), strided across the 8 warps.
    for (int32_t t = warp_id; t < eff_sink; t += k_cptc10_dec_warps) {
        const size_t kv_off = (static_cast<size_t>(t) * num_kv_heads + kvh) * head_dim;
        float dot = 0.0f;
        float v_reg[k_max_r];
        #pragma unroll
        for (int32_t r = 0; r < k_max_r; ++r) {
            if (r < n_r) {
                const int32_t d = r * 32 + lane;
                dot = fmaf(q_reg[r], __half2float(sink_k_f16[kv_off + d]), dot);
                v_reg[r] = __half2float(sink_v_f16[kv_off + d]);
            } else {
                v_reg[r] = 0.0f;
            }
        }
        online_update(dot, v_reg);
    }

    // Region 2: Sealed CPTC-10 Interior [eff_sink, eff_sink + eff_sealed), strided across 8 warps.
    // Decodes K and V via the single shared 64 KiB paired-word zero-bank-conflict LUT.
    for (int32_t st = warp_id; st < eff_sealed; st += k_cptc10_dec_warps) {
        const size_t vec_idx = static_cast<size_t>(st) * num_kv_heads + kvh;
        const uint8_t* kc = sealed_k_codes + vec_idx * code_bytes;
        const uint8_t* vc = sealed_v_codes + vec_idx * code_bytes;
        const float k_mean = __half2float(sealed_k_meta_f16[vec_idx * 2 + 0]);
        const float k_scale = __half2float(sealed_k_meta_f16[vec_idx * 2 + 1]);
        const float v_mean = __half2float(sealed_v_meta_f16[vec_idx * 2 + 0]);
        const float v_scale = __half2float(sealed_v_meta_f16[vec_idx * 2 + 1]);

        uint32_t ks = cptc10_tail_state(kc, num_steps);
        uint32_t vs = cptc10_tail_state(vc, num_steps);

        float dot = 0.0f;
        float v_reg[k_max_r];
        #pragma unroll
        for (int32_t r = 0; r < k_max_r; ++r) v_reg[r] = 0.0f;

        // Each lane decodes its own elements d = r * 32 + lane.
        // Because the 10-bit shift register is 3 steps deep (12 bits >= 10 bits),
        // any step p's state s_p depends ONLY on symbols u_{p-2}, u_{p-1}, u_p (cyclic)!
        #pragma unroll
        for (int32_t r = 0; r < k_max_r; ++r) {
            if (r < n_r) {
                const int32_t d = r * 32 + lane;
                const int32_t step = d >> 1;
                const int32_t s_m2 = (step - 2 + num_steps) % num_steps;
                const int32_t s_m1 = (step - 1 + num_steps) % num_steps;

                const uint32_t kw =
                    ((cptc10_unpack_sym(kc, s_m2) & 0x3u) << 8) |
                    (cptc10_unpack_sym(kc, s_m1) << 4) |
                    cptc10_unpack_sym(kc, step);
                const uint32_t vw =
                    ((cptc10_unpack_sym(vc, s_m2) & 0x3u) << 8) |
                    (cptc10_unpack_sym(vc, s_m1) << 4) |
                    cptc10_unpack_sym(vc, step);

                // Paired-word zero-bank-conflict 64 KiB LUT for even element (v0),
                // 2 KiB LUT for odd element (v1).
                const uint32_t k_lut_idx = ((kw >> 1) << 6) | (static_cast<uint32_t>(lane) << 1) | (kw & 1u);
                const uint32_t v_lut_idx = ((vw >> 1) << 6) | (static_cast<uint32_t>(lane) << 1) | (vw & 1u);

                const uint16_t kh_bits = (d & 1) ? sh_lut_v1[kw] : sh_lut_v0[k_lut_idx];
                const uint16_t vh_bits = (d & 1) ? sh_lut_v1[vw] : sh_lut_v0[v_lut_idx];

                const float kv_val = fmaf(__half2float(__ushort_as_half(kh_bits)), k_scale, k_mean);
                const float vv_val = fmaf(__half2float(__ushort_as_half(vh_bits)), v_scale, v_mean);

                dot = fmaf(q_reg[r], kv_val, dot);
                v_reg[r] = vv_val;
            }
        }
        (void)ks;
        (void)vs;
        online_update(dot, v_reg);
    }

    // Region 3: Rollback-proof 256-slot circular FP16 ring [ring_start, seq_len), strided across 8 warps.
    for (int32_t t = ring_start + warp_id; t < seq_len; t += k_cptc10_dec_warps) {
        const int32_t slot = t & (k_cptc10_ring_cap - 1);
        const size_t kv_off = (static_cast<size_t>(slot) * num_kv_heads + kvh) * head_dim;
        float dot = 0.0f;
        float v_reg[k_max_r];
        #pragma unroll
        for (int32_t r = 0; r < k_max_r; ++r) {
            if (r < n_r) {
                const int32_t d = r * 32 + lane;
                dot = fmaf(q_reg[r], __half2float(ring_k_f16[kv_off + d]), dot);
                v_reg[r] = __half2float(ring_v_f16[kv_off + d]);
            } else {
                v_reg[r] = 0.0f;
            }
        }
        online_update(dot, v_reg);
    }

    // Publish each warp's partial online-softmax state into shared memory.
    if (lane == 0) {
        sh_m[warp_id] = m_run;
        sh_l[warp_id] = l_run;
    }
    #pragma unroll
    for (int32_t r = 0; r < k_max_r; ++r) {
        if (r < n_r) {
            sh_o[warp_id * head_dim + r * 32 + lane] = acc_o[r];
        }
    }
    __syncthreads();

    // Exact cross-warp log-sum-exp reduction in warp 0 (propagates NaN from any warp).
    if (warp_id == 0) {
        bool any_bad = false;
        float m_tot = -INFINITY;
        #pragma unroll
        for (int w = 0; w < k_cptc10_dec_warps; ++w) {
            const float mw = sh_m[w];
            const float lw = sh_l[w];
            if (isnan(lw) || isnan(mw)) {
                any_bad = true;
            } else if (lw > 0.0f) {
                m_tot = fmaxf(m_tot, mw);
            }
        }
        float l_tot = 0.0f;
        #pragma unroll
        for (int32_t r = 0; r < k_max_r; ++r) {
            acc_o[r] = 0.0f;
        }
        if (!any_bad) {
            #pragma unroll
            for (int w = 0; w < k_cptc10_dec_warps; ++w) {
                const float lw = sh_l[w];
                if (lw > 0.0f) {
                    const float scale_w = __expf(sh_m[w] - m_tot);
                    l_tot = fmaf(lw, scale_w, l_tot);
                    #pragma unroll
                    for (int32_t r = 0; r < k_max_r; ++r) {
                        if (r < n_r) {
                            acc_o[r] = fmaf(sh_o[w * head_dim + r * 32 + lane], scale_w, acc_o[r]);
                        }
                    }
                }
            }
        }
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        half* out_ptr = out_f16 + static_cast<size_t>(qh) * head_dim;
        #pragma unroll
        for (int32_t r = 0; r < k_max_r; ++r) {
            if (r < n_r) {
                out_ptr[r * 32 + lane] = any_bad
                    ? __ushort_as_half(0x7E00u)
                    : __float2half_rn(acc_o[r] * inv_l);
            }
        }
    }
}

}  // namespace

extern "C" {

es_status_t es_sealkv_cptc10_encode_f16(
    const void* src_f16,
    uint8_t* out_codes,
    void* out_meta_f16,
    int32_t num_vecs,
    int32_t head_dim,
    es_stream_t stream)
{
    if (src_f16 == nullptr || out_codes == nullptr || out_meta_f16 == nullptr ||
        num_vecs <= 0 || head_dim < 16 || head_dim > k_cptc10_max_head_dim || (head_dim & 15) != 0)
    {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t num_steps = head_dim >> 1;
    const size_t smem_bytes =
        (k_cptc10_max_head_dim + 2 * k_cptc10_states + 256) * sizeof(float) +
        256 * sizeof(int32_t) +
        128 +
        static_cast<size_t>(num_steps) * 512;

    if (smem_bytes > 48u * 1024u) {
        cudaError_t attr_err = cudaFuncSetAttribute(
            sealkv_cptc10_encode_f16_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes));
        if (attr_err != cudaSuccess) return ES_ERR_CUDA;
    }

    sealkv_cptc10_encode_f16_kernel<<<num_vecs, 256, smem_bytes, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const half*>(src_f16),
        out_codes,
        reinterpret_cast<half*>(out_meta_f16),
        num_vecs,
        head_dim);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_sealkv_cptc10_decode_attn_f16(
    const void* q_f16,
    const void* sink_k_f16,
    const void* sink_v_f16,
    const uint8_t* sealed_k_codes,
    const void* sealed_k_meta_f16,
    const uint8_t* sealed_v_codes,
    const void* sealed_v_meta_f16,
    const void* ring_k_f16,
    const void* ring_v_f16,
    void* out_f16,
    int32_t seq_len,
    int32_t sink_len,
    int32_t sealed_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    es_stream_t stream)
{
    if (q_f16 == nullptr || out_f16 == nullptr ||
        seq_len <= 0 || sink_len < 0 || sealed_tokens < 0 ||
        num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0 ||
        head_dim < 32 || head_dim > k_cptc10_max_head_dim || (head_dim & 31) != 0)
    {
        return ES_ERR_INVALID_ARG;
    }
    if (sink_len > 0 && (sink_k_f16 == nullptr || sink_v_f16 == nullptr)) {
        return ES_ERR_INVALID_ARG;
    }
    if (sealed_tokens > 0 &&
        (sealed_k_codes == nullptr || sealed_k_meta_f16 == nullptr ||
         sealed_v_codes == nullptr || sealed_v_meta_f16 == nullptr))
    {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t eff_sink = (seq_len < sink_len) ? seq_len : sink_len;
    const int32_t eff_sealed = (sealed_tokens < (seq_len - eff_sink)) ? sealed_tokens : (seq_len - eff_sink);
    const int32_t ring_len = seq_len - eff_sink - eff_sealed;
    if (ring_len > k_cptc10_w_eff) {
        return ES_ERR_INVALID_ARG;
    }
    if (ring_len > 0 && (ring_k_f16 == nullptr || ring_v_f16 == nullptr)) {
        return ES_ERR_INVALID_ARG;
    }
    (void)k_cptc10_delta;

    // Single 66 KiB LUT shared across 8 warps + cross-warp reduction scratch (<= 74.1 KiB <= 99 KiB opt-in).
    const size_t lut_bytes = k_cptc10_lut_elems * sizeof(uint16_t);
    const size_t red_bytes =
        static_cast<size_t>(k_cptc10_dec_warps) * (2u + static_cast<size_t>(head_dim)) * sizeof(float);
    const size_t smem_bytes = lut_bytes + red_bytes;
    if (smem_bytes > k_cptc10_max_smem_optin) {
        return ES_ERR_INVALID_ARG;
    }
    cudaError_t attr_err = cudaFuncSetAttribute(
        sealkv_cptc10_decode_attn_f16_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes));
    if (attr_err != cudaSuccess) return ES_ERR_CUDA;

    sealkv_cptc10_decode_attn_f16_kernel<<<num_q_heads, k_cptc10_dec_threads, smem_bytes, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const half*>(q_f16),
        reinterpret_cast<const half*>(sink_k_f16),
        reinterpret_cast<const half*>(sink_v_f16),
        sealed_k_codes,
        reinterpret_cast<const half*>(sealed_k_meta_f16),
        sealed_v_codes,
        reinterpret_cast<const half*>(sealed_v_meta_f16),
        reinterpret_cast<const half*>(ring_k_f16),
        reinterpret_cast<const half*>(ring_v_f16),
        reinterpret_cast<half*>(out_f16),
        seq_len,
        sink_len,
        sealed_tokens,
        num_q_heads,
        num_kv_heads,
        head_dim,
        sm_scale);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
