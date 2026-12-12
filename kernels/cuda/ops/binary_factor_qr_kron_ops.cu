#include "es_kernels/ops.h"
#include "common/es_nvfp4_4over6.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

// ============================================================================
// 1. Compile-Time Shared Memory Layout Overlap Guard
// ============================================================================

struct TiledGemmSmemLayout {
    int32_t pipeline_int4;
    int32_t reduce_int4;
    int32_t global_reduce_int4;
    int32_t write_result_int4;
    int32_t total_int4;
    bool reduce_before_s_out;
    bool epilogue_disjoint_from_tail;

    static constexpr int32_t align_up(int32_t v, int32_t a) {
        return ((v + a - 1) / a) * a;
    }

    static constexpr int32_t max2(int32_t a, int32_t b) {
        return (a > b) ? a : b;
    }

    static constexpr TiledGemmSmemLayout compute(
        int32_t stages,
        int32_t tile_a_int4,
        int32_t tile_b_int4,
        int32_t warps,
        int32_t tile_c_int4,
        int32_t out_stage_int4)
    {
        const int32_t pipe = align_up(stages * (tile_a_int4 + tile_b_int4), 8);
        const int32_t red = align_up(warps * tile_c_int4, 8);
        const int32_t gred = align_up(tile_c_int4, 8);
        const int32_t wres = align_up(out_stage_int4, 8);
        const int32_t tot = max2(pipe, max2(red + wres, gred + wres));
        const bool red_ok = (red + wres <= tot) && (red <= pipe || pipe + wres <= tot);
        const bool disj = (red <= tot - wres) && (gred <= tot - wres);
        return TiledGemmSmemLayout{pipe, red, gred, wres, tot, red_ok, disj};
    }

    constexpr int32_t bytes() const { return total_int4 * 16; }
    constexpr int32_t s_out_offset_int4() const { return total_int4 - write_result_int4; }
    constexpr bool non_overlapping_epilogue() const {
        return reduce_before_s_out && epilogue_disjoint_from_tail &&
               (reduce_int4 <= s_out_offset_int4()) &&
               (global_reduce_int4 <= s_out_offset_int4());
    }
};

constexpr TiledGemmSmemLayout kLayout16x64 =
    TiledGemmSmemLayout::compute(4, 16 * 4, 64 * 4, 4, 16 * 4, 16 * 4);
constexpr TiledGemmSmemLayout kLayout32x128 =
    TiledGemmSmemLayout::compute(3, 32 * 4, 128 * 4, 8, 32 * 4, 32 * 4);
constexpr TiledGemmSmemLayout kLayout64x128 =
    TiledGemmSmemLayout::compute(2, 64 * 4, 128 * 4, 8, 64 * 4, 32 * 4);

static_assert(kLayout16x64.non_overlapping_epilogue(),
              "SMEM layout 16x64 must keep reduction disjoint from output staging");
static_assert(kLayout32x128.non_overlapping_epilogue(),
              "SMEM layout 32x128 must keep reduction disjoint from output staging");
static_assert(kLayout64x128.non_overlapping_epilogue(),
              "SMEM layout 64x128 must keep reduction disjoint from output staging");
static_assert(kLayout16x64.bytes() <= 49152 && kLayout32x128.bytes() <= 49152 &&
              kLayout64x128.bytes() <= 49152,
              "SMEM layout must fit within 48 KiB static shared memory budget");

// ============================================================================
// Common Device Helpers
// ============================================================================

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ uint64_t read_globaltimer_ns() {
    uint64_t t = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// ============================================================================
// 2. 4-Way Sign-Bit XOR Branchless Binary-Factored GEMV
//    W = diag(s_h) * V * diag(s_l) * U * diag(s_g), U, V in {-1, +1}.
//    Sign bit packing per 32-element word w:
//      even index 2*i -> bit i       (0..15)
//      odd  index 2*i+1 -> bit 16+i  (16..31)
//      bit == 1 denotes -1, bit == 0 denotes +1.
// ============================================================================

__device__ __forceinline__ void apply_sign_xor4(uint4& x4, uint32_t shifted) {
    x4.x ^= (shifted << 15) & 0x80008000u;
    x4.y ^= (shifted << 14) & 0x80008000u;
    x4.z ^= (shifted << 13) & 0x80008000u;
    x4.w ^= (shifted << 12) & 0x80008000u;
}

__device__ __forceinline__ void accum_uint4_h2(
    float& acc0, float& acc1, float& acc2, float& acc3, const uint4& x4)
{
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&x4.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&x4.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&x4.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&x4.w));
    acc0 += f0.x + f0.y;
    acc1 += f1.x + f1.y;
    acc2 += f2.x + f2.y;
    acc3 += f3.x + f3.y;
}

__global__ void binary_xor4_stage_kernel(
    const half* __restrict__ x,          // [M, K]
    const half* __restrict__ s_in,       // [K] optional (nullptr => 1.0)
    const uint32_t* __restrict__ w_bits, // [N, K/32]
    const half* __restrict__ s_out,      // [N] optional (nullptr => 1.0)
    half* __restrict__ y,                // [M, N]
    int32_t M,
    int32_t K,
    int32_t N)
{
    const int32_t row_m = static_cast<int32_t>(blockIdx.y);
    const int32_t warp_in_cta = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t out_n = static_cast<int32_t>(blockIdx.x) * 4 + warp_in_cta;
    if (row_m >= M || out_n >= N) return;

    const int32_t k_words = K >> 5; // K / 32
    const half* x_row = x + static_cast<size_t>(row_m) * static_cast<size_t>(K);
    const uint32_t* w_row = w_bits + static_cast<size_t>(out_n) * static_cast<size_t>(k_words);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    // 2-stage register pipeline over 32-element binary words per lane
    int32_t wi = lane;
    uint32_t w_cur = (wi < k_words) ? w_row[wi] : 0u;
    for (; wi < k_words; wi += 32) {
        const int32_t wi_next = wi + 32;
        const uint32_t w_next = (wi_next < k_words) ? w_row[wi_next] : 0u;
        const int32_t k_base = wi << 5;

        uint32_t shifted = w_cur;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int32_t idx = k_base + g * 8;
            uint4 x4 = *reinterpret_cast<const uint4*>(x_row + idx);
            if (s_in != nullptr) {
                const uint4 s4 = *reinterpret_cast<const uint4*>(s_in + idx);
                half2* xh = reinterpret_cast<half2*>(&x4);
                const half2* sh = reinterpret_cast<const half2*>(&s4);
                xh[0] = __hmul2(xh[0], sh[0]);
                xh[1] = __hmul2(xh[1], sh[1]);
                xh[2] = __hmul2(xh[2], sh[2]);
                xh[3] = __hmul2(xh[3], sh[3]);
            }
            apply_sign_xor4(x4, shifted);
            accum_uint4_h2(acc0, acc1, acc2, acc3, x4);
            shifted >>= 4;
        }
        w_cur = w_next;
    }

    float sum = (acc0 + acc1) + (acc2 + acc3);
    sum = warp_reduce_sum_f32(sum);
    if (lane == 0) {
        const float so = (s_out != nullptr) ? __half2float(s_out[out_n]) : 1.0f;
        y[static_cast<size_t>(row_m) * static_cast<size_t>(N) + static_cast<size_t>(out_n)] =
            __float2half_rn(sum * so);
    }
}

// ============================================================================
// 3. Fused MoE Gather + SwiGLU + RouterWeight + Rademacher +
//    Non-Pow2 Kronecker Hadamard (Q in {12, 20, 28}, N in {16, 32, 64, 128})
//    + NVFP4 Block Quantization (16-element blocks)
// ============================================================================

__device__ __forceinline__ int32_t legendre_mod_p(int32_t a, int32_t p) {
    a %= p;
    if (a < 0) a += p;
    if (a == 0) return 0;
    // Euler's criterion: a^((p-1)/2) mod p
    int32_t res = 1;
    int32_t base = a;
    int32_t exp = (p - 1) >> 1;
    while (exp > 0) {
        if (exp & 1) res = (res * base) % p;
        base = (base * base) % p;
        exp >>= 1;
    }
    return (res == 1) ? 1 : -1;
}

// Exact Paley Type I (Q=12 from p=11, Q=20 from p=19) and
// Paley Type II (Q=28 from p=13) orthogonal Hadamard entry in {-1.0f, +1.0f}.
__device__ __forceinline__ float paley_hadamard_entry(int32_t Q, int32_t r, int32_t c) {
    if (Q == 12 || Q == 20) {
        const int32_t p = Q - 1;
        if (r == 0 || c == 0) return 1.0f;
        if (r == c) return -1.0f;
        return static_cast<float>(legendre_mod_p((r - 1) - (c - 1), p));
    }
    if (Q == 28) {
        // Paley Type II: p = 13 (p = 1 mod 4), conference matrix C of order 14
        const int32_t p = 13;
        const int32_t br = r >> 1;
        const int32_t bc = c >> 1;
        const int32_t lr = r & 1;
        const int32_t lc = c & 1;
        int32_t cv = 0;
        if (br == bc) {
            cv = 0;
        } else if (br == 0 || bc == 0) {
            cv = 1;
        } else {
            cv = legendre_mod_p((br - 1) - (bc - 1), p);
        }
        // 0  -> [[ 1, -1], [-1, -1]]
        // +1 -> [[ 1,  1], [ 1, -1]]
        // -1 -> [[-1, -1], [-1,  1]]
        if (cv == 0) {
            return (lr == 0 && lc == 0) ? 1.0f : -1.0f;
        }
        const float b = (lr == 1 && lc == 1) ? -1.0f : 1.0f;
        return (cv > 0) ? b : -b;
    }
    return (r == c) ? 1.0f : 0.0f;
}

__global__ void moe_swiglu_kronecker_had_nvfp4_kernel(
    const half* __restrict__ gate,          // [num_src_rows, D]
    const half* __restrict__ up,            // [num_src_rows, D]
    const int32_t* __restrict__ token_idx,  // [T] optional gather index
    const float* __restrict__ router_w,     // [T] optional router weight
    const int8_t* __restrict__ rad_signs,   // [D] optional {-1, +1} signs
    uint8_t* __restrict__ out_q,            // [T, D/2] packed NVFP4 E2M1
    uint8_t* __restrict__ out_scales,       // [T, D/16] UE4M3 block scales
    int32_t T,
    int32_t Q,
    int32_t N)
{
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= T) return;

    const int32_t D = Q * N;
    const int32_t src_row = (token_idx != nullptr) ? token_idx[t] : t;
    const float rw = (router_w != nullptr) ? router_w[t] : 1.0f;

    extern __shared__ float smem[];
    float* buf_a = smem;       // [Q * N]
    float* buf_b = smem + D;   // [Q * N]

    const half* g_row = gate + static_cast<size_t>(src_row) * static_cast<size_t>(D);
    const half* u_row = up + static_cast<size_t>(src_row) * static_cast<size_t>(D);

    // Stage 1: Gather + SwiGLU + RouterWeight + Rademacher sign
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < D;
         i += static_cast<int32_t>(blockDim.x)) {
        const float g = __half2float(g_row[i]);
        const float u = __half2float(u_row[i]);
        const float silu_g = g / (1.0f + expf(-g));
        const float sgn = (rad_signs != nullptr) ? static_cast<float>(rad_signs[i]) : 1.0f;
        buf_a[i] = silu_g * u * rw * sgn;
    }
    __syncthreads();

    // Stage 2: Row-wise Sylvester FWHT of size N (power of two)
    for (int32_t stride = 1; stride < N; stride <<= 1) {
        const int32_t half_total = (Q * N) >> 1;
        for (int32_t p = static_cast<int32_t>(threadIdx.x); p < half_total;
             p += static_cast<int32_t>(blockDim.x)) {
            const int32_t q_row = p / (N >> 1);
            const int32_t local_p = p % (N >> 1);
            const int32_t blk = local_p / stride;
            const int32_t off = local_p % stride;
            const int32_t idx0 = q_row * N + blk * (stride << 1) + off;
            const int32_t idx1 = idx0 + stride;
            const float a = buf_a[idx0];
            const float b = buf_a[idx1];
            buf_a[idx0] = a + b;
            buf_a[idx1] = a - b;
        }
        __syncthreads();
    }

    // Stage 3: Column-wise Paley Hadamard of size Q with 1/sqrt(Q*N) normalization
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
    for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < D;
         idx += static_cast<int32_t>(blockDim.x)) {
        const int32_t r = idx / N;
        const int32_t c = idx % N;
        float acc = 0.0f;
        for (int32_t k = 0; k < Q; ++k) {
            acc += paley_hadamard_entry(Q, r, k) * buf_a[k * N + c];
        }
        buf_b[idx] = acc * inv_sqrt_d;
    }
    __syncthreads();

    // Stage 4: NVFP4 16-element block quantization
    const int32_t num_blocks = D >> 4;
    uint8_t* q_row_out = out_q + static_cast<size_t>(t) * static_cast<size_t>(D >> 1);
    uint8_t* sc_row_out = out_scales + static_cast<size_t>(t) * static_cast<size_t>(num_blocks);

    for (int32_t b = static_cast<int32_t>(threadIdx.x); b < num_blocks;
         b += static_cast<int32_t>(blockDim.x)) {
        const int32_t base = b << 4;
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            amax = fmaxf(amax, fabsf(buf_b[base + j]));
        }
        const uint8_t sc_u8 = es_internal::es_nvfp4_f32_to_ue4m3(amax * (1.0f / 6.0f));
        const float sc_f32 = es_internal::es_nvfp4_ue4m3_to_f32(sc_u8);
        const float inv_sc = (sc_f32 > 0.0f) ? (1.0f / sc_f32) : 0.0f;
        sc_row_out[b] = sc_u8;

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v0 = buf_b[base + 2 * j] * inv_sc;
            const float v1 = buf_b[base + 2 * j + 1] * inv_sc;
            q_row_out[b * 8 + j] = es_internal::es_nvfp4_quant_e2m1x2(v0, v1);
        }
    }
}

// ============================================================================
// 4. Single-Pass Fused [k, q] 1-GEMV GDN Recurrent Step with In-Place State
//    + Optional Speculative Ring Snapshot
// ============================================================================

__global__ void gdn_single_pass_kq_step_kernel(
    float* __restrict__ state,          // [BH, Dk, Dv] in-place
    float* __restrict__ ring_snapshots, // [ring_cap, BH, Dk, Dv] optional
    const float* __restrict__ k_in,     // [BH, Dk]
    const float* __restrict__ q_in,     // [BH, Dk]
    const float* __restrict__ v_in,     // [BH, Dv]
    const float* __restrict__ gamma_in, // [BH]
    const float* __restrict__ beta_in,  // [BH]
    float* __restrict__ o_out,          // [BH, Dv]
    int32_t BH,
    int32_t Dk,
    int32_t Dv,
    int32_t ring_slot,
    int32_t ring_cap)
{
    const int32_t bh = static_cast<int32_t>(blockIdx.x);
    if (bh >= BH) return;

    extern __shared__ float smem[];
    float* s_k = smem;          // [Dk]
    float* s_q = smem + Dk;     // [Dk]
    __shared__ float s_qk_dot;

    const float* k_bh = k_in + static_cast<size_t>(bh) * static_cast<size_t>(Dk);
    const float* q_bh = q_in + static_cast<size_t>(bh) * static_cast<size_t>(Dk);
    const float* v_bh = v_in + static_cast<size_t>(bh) * static_cast<size_t>(Dv);
    float* o_bh = o_out + static_cast<size_t>(bh) * static_cast<size_t>(Dv);

    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < Dk;
         i += static_cast<int32_t>(blockDim.x)) {
        s_k[i] = k_bh[i];
        s_q[i] = q_bh[i];
    }
    __syncthreads();

    // Compute q . k once per CTA
    if (threadIdx.x < 32) {
        float partial = 0.0f;
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < Dk; i += 32) {
            partial += s_q[i] * s_k[i];
        }
        partial = warp_reduce_sum_f32(partial);
        if (threadIdx.x == 0) s_qk_dot = partial;
    }
    __syncthreads();

    const float gamma = gamma_in[bh];
    const float beta = beta_in[bh];
    const float qk = s_qk_dot;

    const size_t mat_stride = static_cast<size_t>(Dk) * static_cast<size_t>(Dv);
    float* S_bh = state + static_cast<size_t>(bh) * mat_stride;
    float* snap_bh = nullptr;
    if (ring_snapshots != nullptr && ring_cap > 0) {
        const int32_t slot = ((ring_slot % ring_cap) + ring_cap) % ring_cap;
        snap_bh = ring_snapshots +
                  (static_cast<size_t>(slot) * static_cast<size_t>(BH) +
                   static_cast<size_t>(bh)) *
                      mat_stride;
    }

    // Coalesced single-pass over S: compute r_k and r_q simultaneously,
    // emit output via rank-1 identity o = gamma*r_q + (q.k)*delta,
    // and update S in-place.
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < Dv;
         j += static_cast<int32_t>(blockDim.x)) {
        float rk = 0.0f;
        float rq = 0.0f;
        if (Dk <= 64) {
            float s_reg[64];
            for (int32_t i = 0; i < Dk; ++i) {
                const float sij = S_bh[static_cast<size_t>(i) * static_cast<size_t>(Dv) +
                                       static_cast<size_t>(j)];
                s_reg[i] = sij;
                if (snap_bh != nullptr) {
                    snap_bh[static_cast<size_t>(i) * static_cast<size_t>(Dv) +
                            static_cast<size_t>(j)] = sij;
                }
                rk += sij * s_k[i];
                rq += sij * s_q[i];
            }
            const float delta = (v_bh[j] - gamma * rk) * beta;
            o_bh[j] = gamma * rq + qk * delta;
            for (int32_t i = 0; i < Dk; ++i) {
                S_bh[static_cast<size_t>(i) * static_cast<size_t>(Dv) +
                     static_cast<size_t>(j)] = gamma * s_reg[i] + s_k[i] * delta;
            }
        } else {
            for (int32_t i = 0; i < Dk; ++i) {
                const float sij = S_bh[static_cast<size_t>(i) * static_cast<size_t>(Dv) +
                                       static_cast<size_t>(j)];
                if (snap_bh != nullptr) {
                    snap_bh[static_cast<size_t>(i) * static_cast<size_t>(Dv) +
                            static_cast<size_t>(j)] = sij;
                }
                rk += sij * s_k[i];
                rq += sij * s_q[i];
            }
            const float delta = (v_bh[j] - gamma * rk) * beta;
            o_bh[j] = gamma * rq + qk * delta;
            for (int32_t i = 0; i < Dk; ++i) {
                const size_t idx =
                    static_cast<size_t>(i) * static_cast<size_t>(Dv) + static_cast<size_t>(j);
                S_bh[idx] = gamma * S_bh[idx] + s_k[i] * delta;
            }
        }
    }
}

// ============================================================================
// 5. Mezzadri Sign-Corrected Householder QR Orthogonalization +
//    Dimension-Parameterized Beta-PDF Antisymmetric Lloyd-Max Codebook +
//    k8v4 Scale Contract Quantizer
//    Paper inspiration: Mezzadri (2007), "How to generate random matrices
//    from the classical compact groups" (Notices of the AMS).
// ============================================================================

__global__ void householder_qr_mezzadri_kernel(
    const float* __restrict__ in_a, // [D, D] row-major
    float* __restrict__ out_q,      // [D, D] row-major Haar orthogonal
    float* __restrict__ work_r,     // [D, D] scratch for R
    int32_t D)
{
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t nthreads = static_cast<int32_t>(blockDim.x);

    // Initialize work_r = in_a, out_q = I
    for (int32_t idx = tid; idx < D * D; idx += nthreads) {
        const int32_t r = idx / D;
        const int32_t c = idx % D;
        work_r[idx] = in_a[idx];
        out_q[idx] = (r == c) ? 1.0f : 0.0f;
    }
    __syncthreads();

    extern __shared__ float smem[];
    float* v = smem;       // [D] Householder vector
    float* diag_s = v + D; // [D] Mezzadri signs
    __shared__ float s_tau;

    for (int32_t k = 0; k < D; ++k) {
        if (tid == 0) {
            double norm_sq = 0.0;
            for (int32_t i = k; i < D; ++i) {
                const double x = static_cast<double>(work_r[i * D + k]);
                norm_sq += x * x;
            }
            const double norm = sqrt(norm_sq);
            const double x0 = static_cast<double>(work_r[k * D + k]);
            if (norm == 0.0) {
                s_tau = 0.0f;
                for (int32_t i = k; i < D; ++i) v[i] = 0.0f;
            } else {
                const double alpha = (x0 >= 0.0) ? -norm : norm;
                const double v0 = x0 - alpha;
                v[k] = 1.0f;
                double v_norm_sq = 1.0;
                const double inv_v0 = 1.0 / v0;
                for (int32_t i = k + 1; i < D; ++i) {
                    const double vi = static_cast<double>(work_r[i * D + k]) * inv_v0;
                    v[i] = static_cast<float>(vi);
                    v_norm_sq += vi * vi;
                }
                s_tau = static_cast<float>(2.0 / v_norm_sq);
            }
        }
        __syncthreads();

        const float tau = s_tau;
        if (tau != 0.0f) {
            // Apply H_k = I - tau * v * v^T from the left to R[:, k..D-1]
            for (int32_t c = k + tid; c < D; c += nthreads) {
                double dot = 0.0;
                for (int32_t i = k; i < D; ++i) {
                    dot += static_cast<double>(v[i]) * static_cast<double>(work_r[i * D + c]);
                }
                const double scale = static_cast<double>(tau) * dot;
                for (int32_t i = k; i < D; ++i) {
                    work_r[i * D + c] = static_cast<float>(
                        static_cast<double>(work_r[i * D + c]) - scale * static_cast<double>(v[i]));
                }
            }
            // Accumulate Q = Q * H_k from the right on Q[0..D-1, k..D-1]
            for (int32_t r = tid; r < D; r += nthreads) {
                double dot = 0.0;
                for (int32_t i = k; i < D; ++i) {
                    dot += static_cast<double>(out_q[r * D + i]) * static_cast<double>(v[i]);
                }
                const double scale = static_cast<double>(tau) * dot;
                for (int32_t i = k; i < D; ++i) {
                    out_q[r * D + i] = static_cast<float>(
                        static_cast<double>(out_q[r * D + i]) - scale * static_cast<double>(v[i]));
                }
            }
        }
        __syncthreads();
    }

    // Mezzadri sign correction: s_j = sign(R[j, j]) (+1 if >= 0 else -1), Q[:, j] *= s_j
    for (int32_t j = tid; j < D; j += nthreads) {
        diag_s[j] = (work_r[j * D + j] < 0.0f) ? -1.0f : 1.0f;
    }
    __syncthreads();

    for (int32_t idx = tid; idx < D * D; idx += nthreads) {
        const int32_t c = idx % D;
        out_q[idx] *= diag_s[c];
    }
}

__global__ void beta_lloydmax_antisym_kernel(
    float* __restrict__ out_centroids, // [num_levels]
    int32_t dim,
    int32_t num_levels,
    int32_t max_iters)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    // Unit-sphere marginal PDF: f_D(z) \propto (1 - z^2)^((D - 3) / 2), z in [-1, 1]
    const double exponent = 0.5 * static_cast<double>(dim - 3);
    const double sigma = 1.0 / sqrt(static_cast<double>(dim));

    // Symmetric initialization spanning [-2.5*sigma, +2.5*sigma] clamped to (-0.98, 0.98)
    double c[32];
    double t[33];
    const int32_t L = num_levels;
    const double span = fmin(2.5 * sigma, 0.95);
    for (int32_t k = 0; k < L; ++k) {
        const double frac = (L > 1) ? (-1.0 + 2.0 * (static_cast<double>(k) + 0.5) / static_cast<double>(L)) : 0.0;
        c[k] = frac * span;
    }

    constexpr int32_t kQuadPts = 64;
    for (int32_t it = 0; it < max_iters; ++it) {
        t[0] = -1.0;
        t[L] = 1.0;
        for (int32_t k = 0; k < L - 1; ++k) {
            t[k + 1] = 0.5 * (c[k] + c[k + 1]);
        }
        // Enforce exact antisymmetry on midpoint threshold
        if ((L & 1) == 0) {
            t[L / 2] = 0.0;
        }

        // Update positive half and mirror for exact antisymmetry c[k] = -c[L - 1 - k]
        const int32_t half_L = L / 2;
        for (int32_t k = half_L; k < L; ++k) {
            const double lo = t[k];
            const double hi = t[k + 1];
            const double h = (hi - lo) / static_cast<double>(kQuadPts);
            double num = 0.0;
            double den = 0.0;
            for (int32_t q = 0; q < kQuadPts; ++q) {
                const double z = lo + (static_cast<double>(q) + 0.5) * h;
                const double one_m_z2 = fmax(1.0 - z * z, 0.0);
                const double w = (exponent == 0.0) ? 1.0 : pow(one_m_z2, exponent);
                num += z * w;
                den += w;
            }
            if (den > 1e-300) {
                c[k] = num / den;
            }
            c[L - 1 - k] = -c[k];
        }
    }

    for (int32_t k = 0; k < L; ++k) {
        out_centroids[k] = static_cast<float>(c[k]);
    }
}

__global__ void k8v4_scale_contract_kernel(
    const float* __restrict__ k_in,     // [N_rows, D]
    const float* __restrict__ v_in,     // [N_rows, D]
    int8_t* __restrict__ k_q,           // [N_rows, D]
    uint16_t* __restrict__ k_scale_f16, // [N_rows]
    uint8_t* __restrict__ v_q,          // [N_rows, D/2] packed +8 offset INT4
    uint16_t* __restrict__ v_scale_f16, // [N_rows]
    int32_t* __restrict__ err_count,    // [1] non-finite contract violations
    int32_t N_rows,
    int32_t D)
{
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= N_rows) return;

    constexpr float kMinAmax = 1e-8f; // 0x322BCC77u

    const float* k_row = k_in + static_cast<size_t>(row) * static_cast<size_t>(D);
    const float* v_row = v_in + static_cast<size_t>(row) * static_cast<size_t>(D);
    int8_t* kq_row = k_q + static_cast<size_t>(row) * static_cast<size_t>(D);
    uint8_t* vq_row = v_q + static_cast<size_t>(row) * static_cast<size_t>(D >> 1);

    float k_amax = 0.0f;
    float v_amax = 0.0f;
    int32_t local_bad = 0;

    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < D;
         i += static_cast<int32_t>(blockDim.x)) {
        const float kv = k_row[i];
        const float vv = v_row[i];
        if (!isfinite(kv) || !isfinite(vv)) {
            local_bad = 1;
        } else {
            k_amax = fmaxf(k_amax, fabsf(kv));
            v_amax = fmaxf(v_amax, fabsf(vv));
        }
    }

    __shared__ float s_kmax[32];
    __shared__ float s_vmax[32];
    __shared__ int32_t s_bad;
    if (threadIdx.x == 0) s_bad = 0;
    __syncthreads();

    if (local_bad) atomicOr(&s_bad, 1);
    k_amax = warp_reduce_max_f32(k_amax);
    v_amax = warp_reduce_max_f32(v_amax);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t nwarps = static_cast<int32_t>((blockDim.x + 31) >> 5);
    if (lane == 0) {
        s_kmax[warp] = k_amax;
        s_vmax[warp] = v_amax;
    }
    __syncthreads();

    __shared__ uint16_t s_ks_bits;
    __shared__ uint16_t s_vs_bits;
    __shared__ float s_ks_inv;
    __shared__ float s_vs_inv;
    __shared__ int32_t s_k_zero;
    __shared__ int32_t s_v_zero;

    if (threadIdx.x == 0) {
        float km = 0.0f;
        float vm = 0.0f;
        for (int32_t w = 0; w < nwarps; ++w) {
            km = fmaxf(km, s_kmax[w]);
            vm = fmaxf(vm, s_vmax[w]);
        }

        if (s_bad) {
            if (err_count != nullptr) atomicAdd(err_count, 1);
            s_ks_bits = 0x0000u;
            s_vs_bits = 0x0000u;
            s_ks_inv = 0.0f;
            s_vs_inv = 0.0f;
            s_k_zero = 1;
            s_v_zero = 1;
        } else {
            if (km < kMinAmax) {
                s_ks_bits = 0x0000u;
                s_ks_inv = 0.0f;
                s_k_zero = 1;
            } else {
                const half kh = __float2half_rn(km / 127.0f);
                const float kf = __half2float(kh);
                if (!isfinite(kf) || kf == 0.0f) {
                    if (!isfinite(kf) && err_count != nullptr) atomicAdd(err_count, 1);
                    s_ks_bits = 0x0000u;
                    s_ks_inv = 0.0f;
                    s_k_zero = 1;
                } else {
                    s_ks_bits = __half_as_ushort(kh);
                    s_ks_inv = 1.0f / kf;
                    s_k_zero = 0;
                }
            }

            if (vm < kMinAmax) {
                s_vs_bits = 0x0000u;
                s_vs_inv = 0.0f;
                s_v_zero = 1;
            } else {
                const half vh = __float2half_rn(vm / 7.0f);
                const float vf = __half2float(vh);
                if (!isfinite(vf) || vf == 0.0f) {
                    if (!isfinite(vf) && err_count != nullptr) atomicAdd(err_count, 1);
                    s_vs_bits = 0x0000u;
                    s_vs_inv = 0.0f;
                    s_v_zero = 1;
                } else {
                    s_vs_bits = __half_as_ushort(vh);
                    s_vs_inv = 1.0f / vf;
                    s_v_zero = 0;
                }
            }
        }
        k_scale_f16[row] = s_ks_bits;
        v_scale_f16[row] = s_vs_bits;
    }
    __syncthreads();

    const int32_t k_zero = s_k_zero;
    const int32_t v_zero = s_v_zero;
    const float ks_inv = s_ks_inv;
    const float vs_inv = s_vs_inv;

    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < D;
         i += static_cast<int32_t>(blockDim.x)) {
        if (k_zero) {
            kq_row[i] = 0;
        } else {
            const float qf = rintf(k_row[i] * ks_inv);
            const int32_t qi = max(-127, min(127, static_cast<int32_t>(qf)));
            kq_row[i] = static_cast<int8_t>(qi);
        }
    }

    const int32_t half_D = D >> 1;
    for (int32_t p = static_cast<int32_t>(threadIdx.x); p < half_D;
         p += static_cast<int32_t>(blockDim.x)) {
        if (v_zero) {
            vq_row[p] = 0x88u; // Canonical +8 offset zero nibbles
        } else {
            const int32_t q0 = max(-7, min(7, static_cast<int32_t>(rintf(v_row[2 * p] * vs_inv))));
            const int32_t q1 = max(-7, min(7, static_cast<int32_t>(rintf(v_row[2 * p + 1] * vs_inv))));
            const uint8_t n0 = static_cast<uint8_t>(q0 + 8);
            const uint8_t n1 = static_cast<uint8_t>(q1 + 8);
            vq_row[p] = static_cast<uint8_t>((n0 & 0x0Fu) | ((n1 & 0x0Fu) << 4));
        }
    }
}

// ============================================================================
// 6. Kronecker-Factored Matrix-Memory LSTM (Recurrent & Chunkwise WY)
//    Paper inspiration: "Kronecker Delta Rule for Long Context Linear
//    Attention" (arXiv:2610.26834).
// ============================================================================

__global__ void kronecker_lstm_recurrent_kernel(
    const float* __restrict__ q_in,    // [BH, T, K]
    const float* __restrict__ k_in,    // [BH, T, K]
    const float* __restrict__ v_in,    // [BH, T, V]
    const float* __restrict__ g_in,    // [BH, T, K] natural-log decay <= 0
    const float* __restrict__ beta_in, // [BH, T]
    const float* __restrict__ c_in,    // [BH, T]
    float* __restrict__ state,         // [BH, K, V] in-place
    float* __restrict__ o_out,         // [BH, T, V]
    int32_t BH,
    int32_t T,
    int32_t K,
    int32_t V,
    float eig_scale,
    float beta_max)
{
    const int32_t bh = static_cast<int32_t>(blockIdx.x);
    if (bh >= BH) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t nthreads = static_cast<int32_t>(blockDim.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const int32_t nwarps = (nthreads + 31) >> 5;

    constexpr float kRcpLn2 = 1.4426950408889634f;
    float* S_bh = state + static_cast<size_t>(bh) * static_cast<size_t>(K) * static_cast<size_t>(V);

    __shared__ float s_warp_y[32];
    __shared__ float s_warp_vn[32];
    __shared__ float s_u_t;

    for (int32_t t = 0; t < T; ++t) {
        const size_t tk_off =
            (static_cast<size_t>(bh) * static_cast<size_t>(T) + static_cast<size_t>(t)) *
            static_cast<size_t>(K);
        const size_t tv_off =
            (static_cast<size_t>(bh) * static_cast<size_t>(T) + static_cast<size_t>(t)) *
            static_cast<size_t>(V);
        const size_t ts_off =
            static_cast<size_t>(bh) * static_cast<size_t>(T) + static_cast<size_t>(t);

        const float* kt = k_in + tk_off;
        const float* qt = q_in + tk_off;
        const float* gt = g_in + tk_off;
        const float* vt = v_in + tv_off;
        float* ot = o_out + tv_off;

        // Compute y_t = k_t^T Diag(exp(g_t)) S_{t-1} v_t and ||v_t||^2
        float partial_y = 0.0f;
        for (int32_t idx = tid; idx < K * V; idx += nthreads) {
            const int32_t d = idx / V;
            const int32_t r = idx % V;
            const float decay = exp2f(gt[d] * kRcpLn2);
            partial_y += kt[d] * decay * S_bh[idx] * vt[r];
        }
        float partial_vn = 0.0f;
        for (int32_t r = tid; r < V; r += nthreads) {
            partial_vn += vt[r] * vt[r];
        }

        partial_y = warp_reduce_sum_f32(partial_y);
        partial_vn = warp_reduce_sum_f32(partial_vn);
        if (lane == 0) {
            s_warp_y[warp] = partial_y;
            s_warp_vn[warp] = partial_vn;
        }
        __syncthreads();

        if (tid == 0) {
            float yt = 0.0f;
            float vn2 = 0.0f;
            for (int32_t w = 0; w < nwarps; ++w) {
                yt += s_warp_y[w];
                vn2 += s_warp_vn[w];
            }
            const float denom = fmaxf(vn2, 1e-18f);
            const float beta_star = (eig_scale * beta_in[ts_off]) / denom;
            s_u_t = beta_max * c_in[ts_off] * vn2 - beta_star * yt;
        }
        __syncthreads();

        const float u_t = s_u_t;
        // Update S_t = D_t S_{t-1} + u_t k_t v_t^T
        for (int32_t idx = tid; idx < K * V; idx += nthreads) {
            const int32_t d = idx / V;
            const int32_t r = idx % V;
            const float decay = exp2f(gt[d] * kRcpLn2);
            S_bh[idx] = decay * S_bh[idx] + u_t * kt[d] * vt[r];
        }
        __syncthreads();

        // Output o_t = S_t^T q_t
        for (int32_t r = tid; r < V; r += nthreads) {
            float acc = 0.0f;
            for (int32_t d = 0; d < K; ++d) {
                acc += S_bh[d * V + r] * qt[d];
            }
            ot[r] = acc;
        }
        __syncthreads();
    }
}

__global__ void kronecker_lstm_chunk_wy_kernel(
    const float* __restrict__ q_in,    // [BH, T, K]
    const float* __restrict__ k_in,    // [BH, T, K]
    const float* __restrict__ v_in,    // [BH, T, V]
    const float* __restrict__ g_in,    // [BH, T, K] natural-log decay <= 0
    const float* __restrict__ beta_in, // [BH, T]
    const float* __restrict__ c_in,    // [BH, T]
    float* __restrict__ state,         // [BH, K, V] in-place
    float* __restrict__ o_out,         // [BH, T, V]
    int32_t BH,
    int32_t T,
    int32_t K,
    int32_t V,
    int32_t C,
    float eig_scale,
    float beta_max)
{
    const int32_t bh = static_cast<int32_t>(blockIdx.x);
    if (bh >= BH) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t nthreads = static_cast<int32_t>(blockDim.x);
    constexpr float kRcpLn2 = 1.4426950408889634f;
    constexpr int32_t kMaxC = 32;

    float* S_bh = state + static_cast<size_t>(bh) * static_cast<size_t>(K) * static_cast<size_t>(V);

    extern __shared__ float smem[];
    // gc: [C, K] log2 cumulative decay within chunk
    float* gc = smem;

    __shared__ float s_p[kMaxC];
    __shared__ float s_tau[kMaxC];
    __shared__ float s_bstar[kMaxC];
    __shared__ float s_u[kMaxC];
    __shared__ float s_M[kMaxC * kMaxC];
    __shared__ float s_Aqk[kMaxC * kMaxC];

    for (int32_t t0 = 0; t0 < T; t0 += C) {
        const int32_t clen = min(C, T - t0);

        // 1. Compute log2 cumulative decay gc[t, d] = sum_{i=0..t} g[t0+i, d] * RCP_LN2
        for (int32_t d = tid; d < K; d += nthreads) {
            float running = 0.0f;
            for (int32_t i = 0; i < clen; ++i) {
                const size_t off =
                    (static_cast<size_t>(bh) * static_cast<size_t>(T) +
                     static_cast<size_t>(t0 + i)) *
                        static_cast<size_t>(K) +
                    static_cast<size_t>(d);
                running += g_in[off] * kRcpLn2;
                gc[i * K + d] = running;
            }
        }
        __syncthreads();

        // 2. Compute scalar projections p_i, norms tau_i = ||v_i||^2, and beta*_i
        for (int32_t i = tid; i < clen; i += nthreads) {
            const size_t tk_off =
                (static_cast<size_t>(bh) * static_cast<size_t>(T) +
                 static_cast<size_t>(t0 + i)) *
                static_cast<size_t>(K);
            const size_t tv_off =
                (static_cast<size_t>(bh) * static_cast<size_t>(T) +
                 static_cast<size_t>(t0 + i)) *
                static_cast<size_t>(V);
            const size_t ts_off =
                static_cast<size_t>(bh) * static_cast<size_t>(T) +
                static_cast<size_t>(t0 + i);

            const float* ki = k_in + tk_off;
            const float* vi = v_in + tv_off;

            float vn2 = 0.0f;
            for (int32_t r = 0; r < V; ++r) vn2 += vi[r] * vi[r];
            s_tau[i] = vn2;
            s_bstar[i] = (eig_scale * beta_in[ts_off]) / fmaxf(vn2, 1e-18f);

            float pi = 0.0f;
            for (int32_t d = 0; d < K; ++d) {
                const float kd = ki[d] * exp2f(gc[i * K + d]);
                float sv = 0.0f;
                for (int32_t r = 0; r < V; ++r) {
                    sv += S_bh[d * V + r] * vi[r];
                }
                pi += kd * sv;
            }
            s_p[i] = pi;
        }
        __syncthreads();

        // 3. Build strictly lower-triangular M[i, j] = beta*_i * A_kk[i, j] * A_vv[i, j]
        //    and lower-triangular A_qk[i, j] for outputs (without materializing K*V Kronecker features)
        for (int32_t idx = tid; idx < clen * clen; idx += nthreads) {
            const int32_t i = idx / clen;
            const int32_t j = idx % clen;
            if (j <= i) {
                const size_t tki =
                    (static_cast<size_t>(bh) * static_cast<size_t>(T) +
                     static_cast<size_t>(t0 + i)) *
                    static_cast<size_t>(K);
                const size_t tkj =
                    (static_cast<size_t>(bh) * static_cast<size_t>(T) +
                     static_cast<size_t>(t0 + j)) *
                    static_cast<size_t>(K);
                const float* qi = q_in + tki;
                const float* kj = k_in + tkj;

                float aqk = 0.0f;
                for (int32_t d = 0; d < K; ++d) {
                    const float diff = fminf(gc[i * K + d] - gc[j * K + d], 0.0f);
                    aqk += qi[d] * kj[d] * exp2f(diff);
                }
                s_Aqk[i * kMaxC + j] = aqk;

                if (j < i) {
                    const float* ki = k_in + tki;
                    const size_t tvi =
                        (static_cast<size_t>(bh) * static_cast<size_t>(T) +
                         static_cast<size_t>(t0 + i)) *
                        static_cast<size_t>(V);
                    const size_t tvj =
                        (static_cast<size_t>(bh) * static_cast<size_t>(T) +
                         static_cast<size_t>(t0 + j)) *
                        static_cast<size_t>(V);
                    const float* vi = v_in + tvi;
                    const float* vj = v_in + tvj;

                    float akk = 0.0f;
                    for (int32_t d = 0; d < K; ++d) {
                        const float diff = fminf(gc[i * K + d] - gc[j * K + d], 0.0f);
                        akk += ki[d] * kj[d] * exp2f(diff);
                    }
                    float avv = 0.0f;
                    for (int32_t r = 0; r < V; ++r) avv += vi[r] * vj[r];
                    s_M[i * kMaxC + j] = s_bstar[i] * akk * avv;
                } else {
                    s_M[i * kMaxC + j] = 0.0f;
                }
            } else {
                s_M[i * kMaxC + j] = 0.0f;
                s_Aqk[i * kMaxC + j] = 0.0f;
            }
        }
        __syncthreads();

        // 4. Solve (I + M) u = beta_max * c * tau - beta* * p via forward substitution
        if (tid == 0) {
            for (int32_t i = 0; i < clen; ++i) {
                const size_t ts_off =
                    static_cast<size_t>(bh) * static_cast<size_t>(T) +
                    static_cast<size_t>(t0 + i);
                float rhs = beta_max * c_in[ts_off] * s_tau[i] - s_bstar[i] * s_p[i];
                for (int32_t j = 0; j < i; ++j) {
                    rhs -= s_M[i * kMaxC + j] * s_u[j];
                }
                s_u[i] = rhs;
            }
        }
        __syncthreads();

        // 5. Compute chunk outputs o_i[r] = (q_i * 2^{gc_i})^T S_in[:, r] + sum_{j<=i} u_j A_qk[i, j] v_j[r]
        for (int32_t idx = tid; idx < clen * V; idx += nthreads) {
            const int32_t i = idx / V;
            const int32_t r = idx % V;
            const size_t tki =
                (static_cast<size_t>(bh) * static_cast<size_t>(T) +
                 static_cast<size_t>(t0 + i)) *
                static_cast<size_t>(K);
            const size_t tvi =
                (static_cast<size_t>(bh) * static_cast<size_t>(T) +
                 static_cast<size_t>(t0 + i)) *
                static_cast<size_t>(V);
            const float* qi = q_in + tki;

            float acc = 0.0f;
            for (int32_t d = 0; d < K; ++d) {
                acc += qi[d] * exp2f(gc[i * K + d]) * S_bh[d * V + r];
            }
            for (int32_t j = 0; j <= i; ++j) {
                const size_t tvj =
                    (static_cast<size_t>(bh) * static_cast<size_t>(T) +
                     static_cast<size_t>(t0 + j)) *
                    static_cast<size_t>(V);
                acc += s_u[j] * s_Aqk[i * kMaxC + j] * v_in[tvj + static_cast<size_t>(r)];
            }
            o_out[tvi + static_cast<size_t>(r)] = acc;
        }
        __syncthreads();

        // 6. Advance chunk-end state S_out[d, r] = 2^{gc_{end, d}} S_in[d, r] + sum_i u_i (k_i 2^{gc_end - gc_i}) v_i
        const int32_t last = clen - 1;
        for (int32_t idx = tid; idx < K * V; idx += nthreads) {
            const int32_t d = idx / V;
            const int32_t r = idx % V;
            const float g_end = gc[last * K + d];
            float s_new = exp2f(g_end) * S_bh[idx];
            for (int32_t i = 0; i < clen; ++i) {
                const size_t tki =
                    (static_cast<size_t>(bh) * static_cast<size_t>(T) +
                     static_cast<size_t>(t0 + i)) *
                    static_cast<size_t>(K);
                const size_t tvi =
                    (static_cast<size_t>(bh) * static_cast<size_t>(T) +
                     static_cast<size_t>(t0 + i)) *
                    static_cast<size_t>(V);
                const float decay = exp2f(fminf(g_end - gc[i * K + d], 0.0f));
                s_new += s_u[i] * k_in[tki + static_cast<size_t>(d)] * decay *
                         v_in[tvi + static_cast<size_t>(r)];
            }
            S_bh[idx] = s_new;
        }
        __syncthreads();
    }
}

// ============================================================================
// 7. Thin-M Packed A-Page Helper + 1-Wave Dual-Mode Decode Attention
//    (Head-Parallel vs Strided Split-KV with Fused RoPE+Append) +
//    Compile-Gated globaltimer Tracer & Stuck-Barrier Watchdog
// ============================================================================

#ifndef ES_ENABLE_KERNEL_TRACE
#define ES_ENABLE_KERNEL_TRACE 1
#endif

struct EsTraceEvent {
    uint32_t cta_id;
    uint32_t role_id;
    uint32_t event_tag;
    uint32_t extra;
    uint64_t timestamp_ns;
};

__device__ __forceinline__ void record_trace_event(
    EsTraceEvent* trace_buf,
    uint32_t* trace_cursor,
    uint32_t trace_cap,
    uint32_t role_id,
    uint32_t event_tag,
    uint32_t extra)
{
#if ES_ENABLE_KERNEL_TRACE
    if (trace_buf != nullptr && trace_cursor != nullptr && trace_cap > 0) {
        const uint32_t pos = atomicAdd(trace_cursor, 1u);
        const uint32_t slot = pos % trace_cap;
        trace_buf[slot].cta_id = blockIdx.x + blockIdx.y * gridDim.x;
        trace_buf[slot].role_id = role_id;
        trace_buf[slot].event_tag = event_tag;
        trace_buf[slot].extra = extra;
        trace_buf[slot].timestamp_ns = read_globaltimer_ns();
    }
#else
    (void)trace_buf;
    (void)trace_cursor;
    (void)trace_cap;
    (void)role_id;
    (void)event_tag;
    (void)extra;
#endif
}

// Explicit spin-wait barrier with watchdog: breaks out instead of hanging if
// spin count reaches watchdog_limit, logging a watchdog fault event.
__device__ __forceinline__ bool wait_phase_barrier_watchdog(
    volatile uint32_t* barrier_phase,
    uint32_t expected_phase,
    uint32_t watchdog_limit,
    uint32_t barrier_tag,
    EsTraceEvent* trace_buf,
    uint32_t* trace_cursor,
    uint32_t trace_cap,
    uint32_t* watchdog_faults)
{
    uint32_t spins = 0u;
    while (*barrier_phase != expected_phase) {
        if (++spins >= watchdog_limit) {
            if (watchdog_faults != nullptr) {
                atomicAdd(watchdog_faults, 1u);
            }
            record_trace_event(
                trace_buf, trace_cursor, trace_cap,
                threadIdx.x >> 5, 0xBAD00000u | (barrier_tag & 0xFFFFu), spins);
            return false;
        }
        asm volatile("nanosleep.u32 64;");
    }
    return true;
}

// Thin-M packed A-page helper (M <= 64): packs kca k-tiles of Mg (multiple of 8)
// rows sequentially inside one 32 KiB SW128-style A-page so rows >= M safely
// overlap neighboring k-tiles' rows into discarded accumulator lanes.
__global__ void thin_m_apage_gemm_kernel(
    const half* __restrict__ A, // [M, K]
    const half* __restrict__ B, // [N, K] row-major (compute A * B^T)
    half* __restrict__ C,       // [M, N]
    int32_t M,
    int32_t N,
    int32_t K)
{
    constexpr int32_t kTileK = 64;
    const int32_t Mg = ((M + 7) / 8) * 8; // 8..64
    // Number of k-tiles packed into a single 32 KiB (16384 half) A-page
    const int32_t kca = max(1, min(16384 / (Mg * kTileK), (K + kTileK - 1) / kTileK));

    extern __shared__ half s_apage[]; // [kca * Mg * kTileK] <= 32 KiB

    const int32_t n_col = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                          static_cast<int32_t>(threadIdx.x);
    float acc[64];
    for (int32_t m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int32_t k_outer = 0; k_outer < K; k_outer += kca * kTileK) {
        const int32_t tiles_this_page =
            min(kca, (K - k_outer + kTileK - 1) / kTileK);
        // Pack tiles_this_page k-tiles of Mg rows into one contiguous A-page
        const int32_t total_elems = tiles_this_page * Mg * kTileK;
        for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < total_elems;
             idx += static_cast<int32_t>(blockDim.x)) {
            const int32_t kt = idx / (Mg * kTileK);
            const int32_t rem = idx % (Mg * kTileK);
            const int32_t r = rem / kTileK;
            const int32_t c = rem % kTileK;
            const int32_t k_idx = k_outer + kt * kTileK + c;
            // SW128-style 8-half XOR swizzle along k within each 8-row group
            const int32_t swz_c = c ^ ((r & 7) << 3);
            const int32_t dst = kt * (Mg * kTileK) + r * kTileK + swz_c;
            s_apage[dst] = (r < M && k_idx < K)
                               ? A[static_cast<size_t>(r) * static_cast<size_t>(K) +
                                   static_cast<size_t>(k_idx)]
                               : __float2half_rn(0.0f);
        }
        __syncthreads();

        if (n_col < N) {
            const half* b_row = B + static_cast<size_t>(n_col) * static_cast<size_t>(K);
            for (int32_t kt = 0; kt < tiles_this_page; ++kt) {
                const int32_t k_base = k_outer + kt * kTileK;
                const int32_t k_lim = min(kTileK, K - k_base);
                const half* page_tile = s_apage + kt * (Mg * kTileK);
                for (int32_t c = 0; c < k_lim; ++c) {
                    const float bv = __half2float(b_row[k_base + c]);
                    for (int32_t m = 0; m < M; ++m) {
                        const int32_t swz_c = c ^ ((m & 7) << 3);
                        acc[m] += __half2float(page_tile[m * kTileK + swz_c]) * bv;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (n_col < N) {
        for (int32_t m = 0; m < M; ++m) {
            C[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n_col)] =
                __float2half_rn(acc[m]);
        }
    }
}

__device__ __forceinline__ void apply_rope_pair(
    float x0, float x1, float cos_v, float sin_v, float& y0, float& y1)
{
    y0 = x0 * cos_v - x1 * sin_v;
    y1 = x0 * sin_v + x1 * cos_v;
}

// Mode 0: 1-wave strided split-KV decode attention (with fused RoPE+append on split 0)
__global__ void dual_attn_splitkv_kernel(
    const half* __restrict__ q_in,        // [B, Hq, D]
    half* __restrict__ k_cache,           // [B, Hkv, max_seq, D]
    half* __restrict__ v_cache,           // [B, Hkv, max_seq, D]
    const half* __restrict__ k_new,       // [B, Hkv, D] optional
    const half* __restrict__ v_new,       // [B, Hkv, D] optional
    const float* __restrict__ cos_pos,    // [D/2] optional RoPE cos
    const float* __restrict__ sin_pos,    // [D/2] optional RoPE sin
    float* __restrict__ partial_o,        // [B, Hq, splits, D]
    float* __restrict__ partial_m,        // [B, Hq, splits]
    float* __restrict__ partial_l,        // [B, Hq, splits]
    int32_t B,
    int32_t Hq,
    int32_t Hkv,
    int32_t seq_len,
    int32_t max_seq,
    int32_t D,
    int32_t splits,
    float scale,
    EsTraceEvent* trace_buf,
    uint32_t* trace_cursor,
    uint32_t trace_cap,
    uint32_t watchdog_limit,
    uint32_t* watchdog_faults,
    int32_t trigger_watchdog_test)
{
    const int32_t b_hkv = static_cast<int32_t>(blockIdx.x);
    const int32_t s = static_cast<int32_t>(blockIdx.y);
    if (b_hkv >= B * Hkv || s >= splits) return;

    const int32_t b = b_hkv / Hkv;
    const int32_t hkv = b_hkv % Hkv;
    const int32_t gqa = Hq / Hkv;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    __shared__ volatile uint32_t s_phase;
    if (tid == 0) {
        s_phase = 0u;
        record_trace_event(trace_buf, trace_cursor, trace_cap, 0u, 1u, static_cast<uint32_t>(s));
    }
    __syncthreads();

    extern __shared__ float smem[];
    float* s_knew = smem;       // [D]
    float* s_vnew = smem + D;   // [D]

    // Fused RoPE + KV-cache append for the newest token (pos = seq_len - 1) on split 0,
    // also staged into SMEM so split 0 attends it directly without global re-read.
    const bool has_new = (k_new != nullptr && v_new != nullptr && seq_len > 0);
    if (has_new) {
        const size_t new_off = static_cast<size_t>(b_hkv) * static_cast<size_t>(D);
        const size_t dst_off =
            (static_cast<size_t>(b_hkv) * static_cast<size_t>(max_seq) +
             static_cast<size_t>(seq_len - 1)) *
            static_cast<size_t>(D);
        for (int32_t i = tid; i < (D >> 1); i += static_cast<int32_t>(blockDim.x)) {
            const float k0 = __half2float(k_new[new_off + static_cast<size_t>(2 * i)]);
            const float k1 = __half2float(k_new[new_off + static_cast<size_t>(2 * i + 1)]);
            float rk0 = k0, rk1 = k1;
            if (cos_pos != nullptr && sin_pos != nullptr) {
                apply_rope_pair(k0, k1, cos_pos[i], sin_pos[i], rk0, rk1);
            }
            s_knew[2 * i] = rk0;
            s_knew[2 * i + 1] = rk1;
            const float v0 = __half2float(v_new[new_off + static_cast<size_t>(2 * i)]);
            const float v1 = __half2float(v_new[new_off + static_cast<size_t>(2 * i + 1)]);
            s_vnew[2 * i] = v0;
            s_vnew[2 * i + 1] = v1;
            if (s == 0) {
                k_cache[dst_off + static_cast<size_t>(2 * i)] = __float2half_rn(rk0);
                k_cache[dst_off + static_cast<size_t>(2 * i + 1)] = __float2half_rn(rk1);
                v_cache[dst_off + static_cast<size_t>(2 * i)] = __float2half_rn(v0);
                v_cache[dst_off + static_cast<size_t>(2 * i + 1)] = __float2half_rn(v1);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        if (!trigger_watchdog_test) {
            s_phase = 1u;
        }
        wait_phase_barrier_watchdog(
            &s_phase, 1u, watchdog_limit, 1u,
            trace_buf, trace_cursor, trace_cap, watchdog_faults);
    }
    __syncthreads();

    const int32_t prefix_len = has_new ? (seq_len - 1) : seq_len;

    for (int32_t g = 0; g < gqa; ++g) {
        const int32_t hq = hkv * gqa + g;
        const half* q_ptr =
            q_in + (static_cast<size_t>(b) * static_cast<size_t>(Hq) + static_cast<size_t>(hq)) *
                       static_cast<size_t>(D);

        float q_reg = (tid < D) ? __half2float(q_ptr[tid]) : 0.0f;
        // Apply RoPE to Q if cos/sin provided
        if (cos_pos != nullptr && sin_pos != nullptr && tid < D) {
            const int32_t pair = tid >> 1;
            const float q_other = __shfl_xor_sync(0xFFFFFFFFu, q_reg, 1);
            const float c = cos_pos[pair];
            const float sn = sin_pos[pair];
            q_reg = ((tid & 1) == 0) ? (q_reg * c - q_other * sn) : (q_other * sn + q_reg * c);
        }

        float m_val = -1e30f;
        float l_val = 0.0f;
        float o_val = 0.0f;

        // Strided loop over prefix_len
        for (int32_t pos = s; pos < prefix_len; pos += splits) {
            const size_t kv_off =
                (static_cast<size_t>(b_hkv) * static_cast<size_t>(max_seq) +
                 static_cast<size_t>(pos)) *
                static_cast<size_t>(D);
            const float k_val = (tid < D) ? __half2float(k_cache[kv_off + static_cast<size_t>(tid)]) : 0.0f;
            float dot = q_reg * k_val;
            // Warp/block reduce across D (supports D <= 128 via 4 warps)
            __shared__ float s_dot_w[4];
            dot = warp_reduce_sum_f32(dot);
            if ((tid & 31) == 0) s_dot_w[tid >> 5] = dot;
            __syncthreads();
            float score = 0.0f;
            const int32_t nwarps = (static_cast<int32_t>(blockDim.x) + 31) >> 5;
            for (int32_t w = 0; w < nwarps; ++w) score += s_dot_w[w];
            score *= scale;

            const float m_new = fmaxf(m_val, score);
            const float alpha = expf(m_val - m_new);
            const float p = expf(score - m_new);
            const float v_val = (tid < D) ? __half2float(v_cache[kv_off + static_cast<size_t>(tid)]) : 0.0f;
            o_val = o_val * alpha + p * v_val;
            l_val = l_val * alpha + p;
            m_val = m_new;
        }

        // Attend to the new token directly from SMEM on split 0 (zero global round-trip)
        if (has_new && s == 0) {
            const float k_val = (tid < D) ? s_knew[tid] : 0.0f;
            float dot = q_reg * k_val;
            __shared__ float s_dot_w[4];
            dot = warp_reduce_sum_f32(dot);
            if ((tid & 31) == 0) s_dot_w[tid >> 5] = dot;
            __syncthreads();
            float score = 0.0f;
            const int32_t nwarps = (static_cast<int32_t>(blockDim.x) + 31) >> 5;
            for (int32_t w = 0; w < nwarps; ++w) score += s_dot_w[w];
            score *= scale;

            const float m_new = fmaxf(m_val, score);
            const float alpha = expf(m_val - m_new);
            const float p = expf(score - m_new);
            const float v_val = (tid < D) ? s_vnew[tid] : 0.0f;
            o_val = o_val * alpha + p * v_val;
            l_val = l_val * alpha + p;
            m_val = m_new;
        }

        const size_t p_idx =
            (static_cast<size_t>(b) * static_cast<size_t>(Hq) + static_cast<size_t>(hq)) *
                static_cast<size_t>(splits) +
            static_cast<size_t>(s);
        if (tid < D) {
            partial_o[p_idx * static_cast<size_t>(D) + static_cast<size_t>(tid)] = o_val;
        }
        if (tid == 0) {
            partial_m[p_idx] = m_val;
            partial_l[p_idx] = l_val;
        }
        __syncthreads();
    }

    if (tid == 0) {
        record_trace_event(trace_buf, trace_cursor, trace_cap, 0u, 2u, static_cast<uint32_t>(s));
    }
}

__global__ void dual_attn_splitkv_combine_kernel(
    const float* __restrict__ partial_o, // [B, Hq, splits, D]
    const float* __restrict__ partial_m, // [B, Hq, splits]
    const float* __restrict__ partial_l, // [B, Hq, splits]
    half* __restrict__ o_out,            // [B, Hq, D]
    int32_t B,
    int32_t Hq,
    int32_t splits,
    int32_t D)
{
    const int32_t b_hq = static_cast<int32_t>(blockIdx.x);
    if (b_hq >= B * Hq) return;
    const int32_t d = static_cast<int32_t>(threadIdx.x);
    if (d >= D) return;

    const size_t base = static_cast<size_t>(b_hq) * static_cast<size_t>(splits);
    float m_max = -1e30f;
    for (int32_t s = 0; s < splits; ++s) {
        if (partial_l[base + static_cast<size_t>(s)] > 0.0f) {
            m_max = fmaxf(m_max, partial_m[base + static_cast<size_t>(s)]);
        }
    }

    float l_sum = 0.0f;
    float o_sum = 0.0f;
    for (int32_t s = 0; s < splits; ++s) {
        const float ls = partial_l[base + static_cast<size_t>(s)];
        if (ls > 0.0f) {
            const float w = expf(partial_m[base + static_cast<size_t>(s)] - m_max);
            l_sum += ls * w;
            o_sum += partial_o[(base + static_cast<size_t>(s)) * static_cast<size_t>(D) +
                               static_cast<size_t>(d)] *
                     w;
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    o_out[static_cast<size_t>(b_hq) * static_cast<size_t>(D) + static_cast<size_t>(d)] =
        __float2half_rn(o_sum * inv_l);
}

// Mode 1: Head-Parallel decode attention (4 KV heads per CTA, zero split-KV combine)
__global__ void dual_attn_head_parallel_kernel(
    const half* __restrict__ q_in,     // [B, Hq, D]
    half* __restrict__ k_cache,        // [B, Hkv, max_seq, D]
    half* __restrict__ v_cache,        // [B, Hkv, max_seq, D]
    const half* __restrict__ k_new,    // [B, Hkv, D] optional
    const half* __restrict__ v_new,    // [B, Hkv, D] optional
    const float* __restrict__ cos_pos, // [D/2] optional
    const float* __restrict__ sin_pos, // [D/2] optional
    half* __restrict__ o_out,          // [B, Hq, D]
    int32_t B,
    int32_t Hq,
    int32_t Hkv,
    int32_t seq_len,
    int32_t max_seq,
    int32_t D,
    float scale,
    EsTraceEvent* trace_buf,
    uint32_t* trace_cursor,
    uint32_t trace_cap)
{
    const int32_t heads_per_cta = 4;
    const int32_t local_h = static_cast<int32_t>(threadIdx.y); // 0..3
    const int32_t b_hkv = static_cast<int32_t>(blockIdx.x) * heads_per_cta + local_h;
    if (b_hkv >= B * Hkv) return;

    const int32_t b = b_hkv / Hkv;
    const int32_t hkv = b_hkv % Hkv;
    const int32_t gqa = Hq / Hkv;
    const int32_t lane = static_cast<int32_t>(threadIdx.x); // 0..31

    if (local_h == 0 && lane == 0) {
        record_trace_event(trace_buf, trace_cursor, trace_cap, 1u, 10u, static_cast<uint32_t>(b_hkv));
    }

    const bool has_new = (k_new != nullptr && v_new != nullptr && seq_len > 0);
    const int32_t prefix_len = has_new ? (seq_len - 1) : seq_len;

    extern __shared__ float smem[];
    float* s_knew = smem + static_cast<size_t>(local_h) * static_cast<size_t>(2 * D);
    float* s_vnew = s_knew + D;

    if (has_new) {
        const size_t new_off = static_cast<size_t>(b_hkv) * static_cast<size_t>(D);
        const size_t dst_off =
            (static_cast<size_t>(b_hkv) * static_cast<size_t>(max_seq) +
             static_cast<size_t>(seq_len - 1)) *
            static_cast<size_t>(D);
        for (int32_t i = lane; i < (D >> 1); i += 32) {
            const float k0 = __half2float(k_new[new_off + static_cast<size_t>(2 * i)]);
            const float k1 = __half2float(k_new[new_off + static_cast<size_t>(2 * i + 1)]);
            float rk0 = k0, rk1 = k1;
            if (cos_pos != nullptr && sin_pos != nullptr) {
                apply_rope_pair(k0, k1, cos_pos[i], sin_pos[i], rk0, rk1);
            }
            s_knew[2 * i] = rk0;
            s_knew[2 * i + 1] = rk1;
            const float v0 = __half2float(v_new[new_off + static_cast<size_t>(2 * i)]);
            const float v1 = __half2float(v_new[new_off + static_cast<size_t>(2 * i + 1)]);
            s_vnew[2 * i] = v0;
            s_vnew[2 * i + 1] = v1;
            k_cache[dst_off + static_cast<size_t>(2 * i)] = __float2half_rn(rk0);
            k_cache[dst_off + static_cast<size_t>(2 * i + 1)] = __float2half_rn(rk1);
            v_cache[dst_off + static_cast<size_t>(2 * i)] = __float2half_rn(v0);
            v_cache[dst_off + static_cast<size_t>(2 * i + 1)] = __float2half_rn(v1);
        }
    }
    __syncwarp();

    for (int32_t g = 0; g < gqa; ++g) {
        const int32_t hq = hkv * gqa + g;
        const half* q_ptr =
            q_in + (static_cast<size_t>(b) * static_cast<size_t>(Hq) + static_cast<size_t>(hq)) *
                       static_cast<size_t>(D);
        half* o_ptr =
            o_out + (static_cast<size_t>(b) * static_cast<size_t>(Hq) + static_cast<size_t>(hq)) *
                        static_cast<size_t>(D);

        // Each warp handles D <= 128 via up to 4 elements per lane
        float q_vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float o_vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int32_t e = 0; e < 4; ++e) {
            const int32_t d = lane + e * 32;
            if (d < D) {
                q_vals[e] = __half2float(q_ptr[d]);
            }
        }
        if (cos_pos != nullptr && sin_pos != nullptr) {
            for (int32_t e = 0; e < 4; ++e) {
                const int32_t d = lane + e * 32;
                if (d < D) {
                    const float q_other = __shfl_xor_sync(0xFFFFFFFFu, q_vals[e], 1);
                    const float c = cos_pos[d >> 1];
                    const float sn = sin_pos[d >> 1];
                    q_vals[e] = ((d & 1) == 0) ? (q_vals[e] * c - q_other * sn)
                                               : (q_other * sn + q_vals[e] * c);
                }
            }
        }

        float m_val = -1e30f;
        float l_val = 0.0f;

        for (int32_t pos = 0; pos < prefix_len; ++pos) {
            const size_t kv_off =
                (static_cast<size_t>(b_hkv) * static_cast<size_t>(max_seq) +
                 static_cast<size_t>(pos)) *
                static_cast<size_t>(D);
            float dot = 0.0f;
            for (int32_t e = 0; e < 4; ++e) {
                const int32_t d = lane + e * 32;
                if (d < D) dot += q_vals[e] * __half2float(k_cache[kv_off + static_cast<size_t>(d)]);
            }
            const float score = warp_reduce_sum_f32(dot) * scale;
            const float m_new = fmaxf(m_val, score);
            const float alpha = expf(m_val - m_new);
            const float p = expf(score - m_new);
            for (int32_t e = 0; e < 4; ++e) {
                const int32_t d = lane + e * 32;
                if (d < D) {
                    o_vals[e] = o_vals[e] * alpha +
                                p * __half2float(v_cache[kv_off + static_cast<size_t>(d)]);
                }
            }
            l_val = l_val * alpha + p;
            m_val = m_new;
        }

        if (has_new) {
            float dot = 0.0f;
            for (int32_t e = 0; e < 4; ++e) {
                const int32_t d = lane + e * 32;
                if (d < D) dot += q_vals[e] * s_knew[d];
            }
            const float score = warp_reduce_sum_f32(dot) * scale;
            const float m_new = fmaxf(m_val, score);
            const float alpha = expf(m_val - m_new);
            const float p = expf(score - m_new);
            for (int32_t e = 0; e < 4; ++e) {
                const int32_t d = lane + e * 32;
                if (d < D) o_vals[e] = o_vals[e] * alpha + p * s_vnew[d];
            }
            l_val = l_val * alpha + p;
            m_val = m_new;
        }

        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        for (int32_t e = 0; e < 4; ++e) {
            const int32_t d = lane + e * 32;
            if (d < D) o_ptr[d] = __float2half_rn(o_vals[e] * inv_l);
        }
    }

    if (local_h == 0 && lane == 0) {
        record_trace_event(trace_buf, trace_cursor, trace_cap, 1u, 11u, static_cast<uint32_t>(b_hkv));
    }
}

} // namespace

// ============================================================================
// Public C ABI Entry Points
// ============================================================================

extern "C" {

es_status_t es_binary_xor4_factored_gemv_f16(
    const void* x_f16,
    const void* s_g_f16,
    const uint32_t* u_bits,
    const void* s_l_f16,
    const uint32_t* v_bits,
    const void* s_h_f16,
    void* z_scratch_f16,
    void* y_f16,
    int32_t M,
    int32_t K,
    int32_t R,
    int32_t N,
    es_stream_t stream)
{
    if (!x_f16 || !u_bits || !v_bits || !z_scratch_f16 || !y_f16) {
        return ES_ERR_INVALID_ARG;
    }
    if (M <= 0 || K <= 0 || R <= 0 || N <= 0 || (K & 31) != 0 || (R & 31) != 0) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    // Stage 1: z = diag(s_l) * U * (x * s_g)
    {
        dim3 grid(static_cast<uint32_t>((R + 3) / 4), static_cast<uint32_t>(M));
        dim3 block(128u);
        binary_xor4_stage_kernel<<<grid, block, 0, cu_stream>>>(
            static_cast<const half*>(x_f16),
            static_cast<const half*>(s_g_f16),
            u_bits,
            static_cast<const half*>(s_l_f16),
            static_cast<half*>(z_scratch_f16),
            M, K, R);
    }
    // Stage 2: y = diag(s_h) * V * z
    {
        dim3 grid(static_cast<uint32_t>((N + 3) / 4), static_cast<uint32_t>(M));
        dim3 block(128u);
        binary_xor4_stage_kernel<<<grid, block, 0, cu_stream>>>(
            static_cast<const half*>(z_scratch_f16),
            nullptr,
            v_bits,
            static_cast<const half*>(s_h_f16),
            static_cast<half*>(y_f16),
            M, R, N);
    }

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_moe_swiglu_kronecker_had_nvfp4_f16(
    const void* gate_f16,
    const void* up_f16,
    const int32_t* token_idx,
    const float* router_w,
    const int8_t* rad_signs,
    uint8_t* out_q,
    uint8_t* out_scales,
    int32_t T,
    int32_t Q,
    int32_t N,
    es_stream_t stream)
{
    if (!gate_f16 || !up_f16 || !out_q || !out_scales || T <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (Q != 12 && Q != 20 && Q != 28) {
        return ES_ERR_INVALID_ARG;
    }
    if (N != 16 && N != 32 && N != 64 && N != 128) {
        return ES_ERR_INVALID_ARG;
    }

    const int32_t D = Q * N;
    const size_t smem_bytes = static_cast<size_t>(2 * D) * sizeof(float);
    if (smem_bytes > 49152u) {
        return ES_ERR_UNSUPPORTED;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    moe_swiglu_kronecker_had_nvfp4_kernel<<<
        static_cast<uint32_t>(T), 256u, smem_bytes, cu_stream>>>(
        static_cast<const half*>(gate_f16),
        static_cast<const half*>(up_f16),
        token_idx,
        router_w,
        rad_signs,
        out_q,
        out_scales,
        T, Q, N);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_gdn_single_pass_kq_step_f32(
    float* state,
    float* ring_snapshots,
    const float* k_in,
    const float* q_in,
    const float* v_in,
    const float* gamma_in,
    const float* beta_in,
    float* o_out,
    int32_t BH,
    int32_t Dk,
    int32_t Dv,
    int32_t ring_slot,
    int32_t ring_cap,
    es_stream_t stream)
{
    if (!state || !k_in || !q_in || !v_in || !gamma_in || !beta_in || !o_out) {
        return ES_ERR_INVALID_ARG;
    }
    if (BH <= 0 || Dk <= 0 || Dv <= 0 || Dk > 512) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const size_t smem_bytes = static_cast<size_t>(2 * Dk) * sizeof(float);
    const uint32_t threads = static_cast<uint32_t>(min(256, max(32, ((Dv + 31) / 32) * 32)));

    gdn_single_pass_kq_step_kernel<<<
        static_cast<uint32_t>(BH), threads, smem_bytes, cu_stream>>>(
        state, ring_snapshots, k_in, q_in, v_in, gamma_in, beta_in, o_out,
        BH, Dk, Dv, ring_slot, ring_cap);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_householder_qr_beta_lloydmax_f32(
    const float* in_a,
    float* out_q,
    float* work_r,
    int32_t qr_dim,
    float* out_centroids,
    int32_t num_levels,
    int32_t lloyd_iters,
    const float* k_in,
    const float* v_in,
    int8_t* k_q,
    uint16_t* k_scale_f16,
    uint8_t* v_q,
    uint16_t* v_scale_f16,
    int32_t* contract_err_count,
    int32_t kv_rows,
    int32_t kv_dim,
    es_stream_t stream)
{
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    if (in_a != nullptr && out_q != nullptr && work_r != nullptr) {
        if (qr_dim <= 0 || qr_dim > 256) return ES_ERR_INVALID_ARG;
        const size_t smem_bytes = static_cast<size_t>(2 * qr_dim) * sizeof(float);
        householder_qr_mezzadri_kernel<<<1u, 128u, smem_bytes, cu_stream>>>(
            in_a, out_q, work_r, qr_dim);
    }

    if (out_centroids != nullptr) {
        if (qr_dim < 3 || num_levels < 2 || num_levels > 32 || (num_levels & 1) != 0 ||
            lloyd_iters <= 0) {
            return ES_ERR_INVALID_ARG;
        }
        beta_lloydmax_antisym_kernel<<<1u, 1u, 0, cu_stream>>>(
            out_centroids, qr_dim, num_levels, lloyd_iters);
    }

    if (k_in != nullptr && v_in != nullptr && k_q != nullptr &&
        k_scale_f16 != nullptr && v_q != nullptr && v_scale_f16 != nullptr) {
        if (kv_rows <= 0 || kv_dim <= 0 || (kv_dim & 1) != 0) {
            return ES_ERR_INVALID_ARG;
        }
        k8v4_scale_contract_kernel<<<static_cast<uint32_t>(kv_rows), 128u, 0, cu_stream>>>(
            k_in, v_in, k_q, k_scale_f16, v_q, v_scale_f16, contract_err_count, kv_rows, kv_dim);
    }

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_kronecker_lstm_chunk_f32(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    const float* g_in,
    const float* beta_in,
    const float* c_in,
    float* state,
    float* o_out,
    int32_t BH,
    int32_t T,
    int32_t K,
    int32_t V,
    int32_t chunk_size,
    int32_t allow_neg_eig,
    float beta_max,
    es_stream_t stream)
{
    if (!q_in || !k_in || !v_in || !g_in || !beta_in || !c_in || !state || !o_out) {
        return ES_ERR_INVALID_ARG;
    }
    if (BH <= 0 || T <= 0 || K <= 0 || V <= 0 || chunk_size <= 0 || chunk_size > 32) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const float eig_scale = allow_neg_eig ? 2.0f : 1.0f;

    if (chunk_size == 1) {
        const uint32_t threads = (K * V <= 16384) ? 128u : 256u;
        kronecker_lstm_recurrent_kernel<<<
            static_cast<uint32_t>(BH), threads, 0, cu_stream>>>(
            q_in, k_in, v_in, g_in, beta_in, c_in, state, o_out,
            BH, T, K, V, eig_scale, beta_max);
    } else {
        const size_t smem_bytes = static_cast<size_t>(chunk_size * K) * sizeof(float);
        if (smem_bytes > 49152u) return ES_ERR_UNSUPPORTED;
        kronecker_lstm_chunk_wy_kernel<<<
            static_cast<uint32_t>(BH), 128u, smem_bytes, cu_stream>>>(
            q_in, k_in, v_in, g_in, beta_in, c_in, state, o_out,
            BH, T, K, V, chunk_size, eig_scale, beta_max);
    }

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_thin_m_apage_dual_attn_f16(
    const void* thin_a_f16,
    const void* thin_b_f16,
    void* thin_c_f16,
    int32_t thin_M,
    int32_t thin_N,
    int32_t thin_K,
    const void* q_f16,
    void* k_cache_f16,
    void* v_cache_f16,
    const void* k_new_f16,
    const void* v_new_f16,
    const float* cos_pos,
    const float* sin_pos,
    float* split_partial_o,
    float* split_partial_m,
    float* split_partial_l,
    void* o_out_f16,
    int32_t B,
    int32_t Hq,
    int32_t Hkv,
    int32_t seq_len,
    int32_t max_seq,
    int32_t head_dim,
    int32_t sm_count,
    int32_t max_splits,
    int32_t* out_selected_mode,
    int32_t* out_selected_splits,
    void* trace_buf,
    uint32_t* trace_cursor,
    uint32_t trace_cap,
    uint32_t watchdog_limit,
    uint32_t* watchdog_faults,
    int32_t trigger_watchdog_test,
    es_stream_t stream)
{
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    // Optional Thin-M packed A-page GEMM helper (M <= 64)
    if (thin_a_f16 != nullptr && thin_b_f16 != nullptr && thin_c_f16 != nullptr) {
        if (thin_M <= 0 || thin_M > 64 || thin_N <= 0 || thin_K <= 0) {
            return ES_ERR_INVALID_ARG;
        }
        constexpr int32_t kTileK = 64;
        const int32_t Mg = ((thin_M + 7) / 8) * 8;
        const int32_t kca = max(1, min(16384 / (Mg * kTileK), (thin_K + kTileK - 1) / kTileK));
        const size_t smem_bytes = static_cast<size_t>(kca * Mg * kTileK) * sizeof(half);
        const uint32_t blocks = static_cast<uint32_t>((thin_N + 127) / 128);
        thin_m_apage_gemm_kernel<<<blocks, 128u, smem_bytes, cu_stream>>>(
            static_cast<const half*>(thin_a_f16),
            static_cast<const half*>(thin_b_f16),
            static_cast<half*>(thin_c_f16),
            thin_M, thin_N, thin_K);
    }

    // Dual-Mode 1-Wave Decode Attention (Head-Parallel vs Strided Split-KV)
    if (q_f16 != nullptr && k_cache_f16 != nullptr && v_cache_f16 != nullptr &&
        o_out_f16 != nullptr) {
        if (B <= 0 || Hq <= 0 || Hkv <= 0 || (Hq % Hkv) != 0 ||
            seq_len <= 0 || max_seq < seq_len || head_dim <= 0 || head_dim > 128 ||
            (head_dim & 1) != 0 || sm_count <= 0 || max_splits <= 0) {
            return ES_ERR_INVALID_ARG;
        }

        const float scale = rsqrtf(static_cast<float>(head_dim));
        const int32_t total_kv_heads = B * Hkv;
        const bool use_head_parallel = (total_kv_heads > 2 * sm_count) && !trigger_watchdog_test;

        if (use_head_parallel) {
            if (out_selected_mode) *out_selected_mode = 1;
            if (out_selected_splits) *out_selected_splits = 1;
            const uint32_t blocks = static_cast<uint32_t>((total_kv_heads + 3) / 4);
            dim3 block(32u, 4u);
            const size_t smem_bytes = static_cast<size_t>(4 * 2 * head_dim) * sizeof(float);
            dual_attn_head_parallel_kernel<<<blocks, block, smem_bytes, cu_stream>>>(
                static_cast<const half*>(q_f16),
                static_cast<half*>(k_cache_f16),
                static_cast<half*>(v_cache_f16),
                static_cast<const half*>(k_new_f16),
                static_cast<const half*>(v_new_f16),
                cos_pos, sin_pos,
                static_cast<half*>(o_out_f16),
                B, Hq, Hkv, seq_len, max_seq, head_dim, scale,
                static_cast<EsTraceEvent*>(trace_buf), trace_cursor, trace_cap);
        } else {
            if (!split_partial_o || !split_partial_m || !split_partial_l) {
                return ES_ERR_INVALID_ARG;
            }
            // Strictly cap split-KV to 1 wave (splits <= sm_count / (B * Hkv))
            int32_t splits = sm_count / total_kv_heads;
            if (splits < 1) splits = 1;
            if (splits > max_splits) splits = max_splits;
            if (splits > seq_len) splits = seq_len;

            if (out_selected_mode) *out_selected_mode = 0;
            if (out_selected_splits) *out_selected_splits = splits;

            const uint32_t wd_lim = (watchdog_limit > 0u) ? watchdog_limit : (1u << 22);
            const uint32_t threads =
                static_cast<uint32_t>(min(128, max(32, ((head_dim + 31) / 32) * 32)));
            const size_t smem_bytes = static_cast<size_t>(2 * head_dim) * sizeof(float);
            dim3 grid(static_cast<uint32_t>(total_kv_heads), static_cast<uint32_t>(splits));
            dual_attn_splitkv_kernel<<<grid, threads, smem_bytes, cu_stream>>>(
                static_cast<const half*>(q_f16),
                static_cast<half*>(k_cache_f16),
                static_cast<half*>(v_cache_f16),
                static_cast<const half*>(k_new_f16),
                static_cast<const half*>(v_new_f16),
                cos_pos, sin_pos,
                split_partial_o, split_partial_m, split_partial_l,
                B, Hq, Hkv, seq_len, max_seq, head_dim, splits, scale,
                static_cast<EsTraceEvent*>(trace_buf), trace_cursor, trace_cap,
                wd_lim, watchdog_faults, trigger_watchdog_test);

            dual_attn_splitkv_combine_kernel<<<
                static_cast<uint32_t>(B * Hq), static_cast<uint32_t>(head_dim), 0, cu_stream>>>(
                split_partial_o, split_partial_m, split_partial_l,
                static_cast<half*>(o_out_f16),
                B, Hq, splits, head_dim);
        }
    }

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

} // extern "C"
