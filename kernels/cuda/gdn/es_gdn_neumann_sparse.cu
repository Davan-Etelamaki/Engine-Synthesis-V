// Block-Diagonal Neumann Series (I + A)^(-1) for BT=64 Chunked GDN
// and Chunk-Boundary-Independent Sparse GDN State Snapshot.
// Spill-free (STACK:0 LOCAL:0) across sm_87, sm_89, sm_120a; zero static globals.

#include "es_kernels/es_gdn_tp_gap.h"
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int ES_NEUMANN_BT = 64;
constexpr int ES_NEUMANN_BLK = 16;
constexpr int ES_NEUMANN_STRIDE = 68; // 16-byte aligned + bank-conflict-free stride for 64 cols
constexpr int ES_NEUMANN_THREADS = 256;

constexpr int ES_SNAP_TILE_K = 16;
constexpr int ES_SNAP_TILE_V = 16;
constexpr int ES_SNAP_MAX_CHUNK = 64;

__device__ __forceinline__ float gdn_gap_safe_exp_neg(float x) {
    if (!isfinite(x)) return 0.0f;
    const float clamped = fminf(fmaxf(x, -80.0f), 0.0f);
    return __expf(clamped);
}

// Multiply two 16x16 blocks stored inside 64x68 SMEM matrices:
//   dst[r_dst + lr][c_dst + lc] = sum_{m=0..15} lhs[r_lhs + lr][c_lhs + m] * rhs[r_rhs + m][c_rhs + lc]
// Uses all 256 threads in the CTA (1 thread per output element (lr, lc)).
__device__ __forceinline__ float smem_mm16_elem(
    const float (*lhs)[ES_NEUMANN_STRIDE], int r_lhs, int c_lhs,
    const float (*rhs)[ES_NEUMANN_STRIDE], int r_rhs, int c_rhs,
    int lr, int lc)
{
    float acc = 0.0f;
    #pragma unroll
    for (int m = 0; m < ES_NEUMANN_BLK; ++m) {
        acc = fmaf(lhs[r_lhs + lr][c_lhs + m], rhs[r_rhs + m][c_rhs + lc], acc);
    }
    return acc;
}

// ============================================================================
// 1a. Block-Diagonal Neumann Series inverse T = (I + A)^(-1) for BT=64.
//     1 CTA (256 threads) per 64x64 matrix.
//     SMEM: 2 * 64 * 68 * 4 = 34,816 bytes (< 48 KB static SMEM cap).
//     Phase 1: Invert four 16x16 diagonal blocks D_0..D_3 in parallel (15 rounds).
//     Phase 2: Compute strictly block-lower M = D^(-1) N (6 off-diagonal 16x16 blocks).
//     Phase 3: Compute M^2 (3 off-diagonal 16x16 blocks).
//     Phase 4: Compute P = (I - M)(I + M^2) = I - M + M^2 - M^3 (exact, M^4 = 0).
//     Phase 5: Compute T = P D^(-1) (6 off-diagonal 16x16 blocks; diag already D^(-1)).
// ============================================================================
__global__ void __launch_bounds__(ES_NEUMANN_THREADS, 1)
es_gdn_neumann_inv64_f32_kernel(
    const float* __restrict__ a_in,
    float* __restrict__ t_out,
    int32_t valid_len)
{
    const int32_t mat_idx = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int lr = tid >> 4;   // 0..15
    const int lc = tid & 15;   // 0..15

    const int64_t mat_off = static_cast<int64_t>(mat_idx) * (ES_NEUMANN_BT * ES_NEUMANN_BT);
    const float* a_mat = a_in + mat_off;
    float* t_mat = t_out + mat_off;

    __shared__ float sh_A[ES_NEUMANN_BT][ES_NEUMANN_STRIDE];
    __shared__ float sh_T[ES_NEUMANN_BT][ES_NEUMANN_STRIDE];

    // Load strict lower triangle of A into sh_A; initialize sh_T to identity.
    for (int idx = tid; idx < ES_NEUMANN_BT * ES_NEUMANN_BT; idx += ES_NEUMANN_THREADS) {
        const int r = idx >> 6;
        const int c = idx & 63;
        float aval = 0.0f;
        if (r < valid_len && c < r) {
            const float raw = a_mat[idx];
            aval = isfinite(raw) ? raw : 0.0f;
        }
        sh_A[r][c] = aval;
        sh_T[r][c] = (r == c) ? 1.0f : 0.0f;
    }
    __syncthreads();

    // Phase 1: Parallel inversion of the four 16x16 unit lower-triangular diagonal blocks D_0..D_3.
    // 256 threads = 4 groups of 64 threads (1 group per diagonal block b = 0..3).
    // Within each block b, 15 sequential rounds compute row r = 1..15 of D_b^(-1).
    {
        const int b = tid >> 6;       // 0..3
        const int sub = tid & 63;     // 0..63
        const int col = sub & 15;     // 0..15
        const int lane_grp = sub >> 4; // 0..3 (only lane_grp == 0 computes column j < r)
        const int base = b * ES_NEUMANN_BLK;

        for (int r = 1; r < ES_NEUMANN_BLK; ++r) {
            if (lane_grp == 0 && col < r) {
                float acc = 0.0f;
                for (int m = col; m < r; ++m) {
                    acc = fmaf(sh_A[base + r][base + m], sh_T[base + m][base + col], acc);
                }
                sh_T[base + r][base + col] = -acc;
            }
            __syncthreads();
        }
    }

    // Phase 2: Compute M = D^(-1) N into off-diagonal 16x16 blocks of sh_T.
    // Diagonal blocks of sh_T hold D_b^(-1); off-diagonal blocks of sh_A hold N_{ab}.
    {
        const float m10 = smem_mm16_elem(sh_T, 16, 16, sh_A, 16, 0, lr, lc);
        const float m20 = smem_mm16_elem(sh_T, 32, 32, sh_A, 32, 0, lr, lc);
        const float m21 = smem_mm16_elem(sh_T, 32, 32, sh_A, 32, 16, lr, lc);
        const float m30 = smem_mm16_elem(sh_T, 48, 48, sh_A, 48, 0, lr, lc);
        const float m31 = smem_mm16_elem(sh_T, 48, 48, sh_A, 48, 16, lr, lc);
        const float m32 = smem_mm16_elem(sh_T, 48, 48, sh_A, 48, 32, lr, lc);
        __syncthreads();
        sh_T[16 + lr][0 + lc]  = m10;
        sh_T[32 + lr][0 + lc]  = m20;
        sh_T[32 + lr][16 + lc] = m21;
        sh_T[48 + lr][0 + lc]  = m30;
        sh_T[48 + lr][16 + lc] = m31;
        sh_T[48 + lr][32 + lc] = m32;
    }
    __syncthreads();

    // Phase 3: Compute M^2 into off-diagonal blocks (2,0), (3,0), (3,1) of sh_A.
    //   (M^2)_20 = M_21 * M_10
    //   (M^2)_30 = M_31 * M_10 + M_32 * M_20
    //   (M^2)_31 = M_32 * M_21
    {
        const float m2_20 = smem_mm16_elem(sh_T, 32, 16, sh_T, 16, 0, lr, lc);
        const float m2_30 = smem_mm16_elem(sh_T, 48, 16, sh_T, 16, 0, lr, lc)
                          + smem_mm16_elem(sh_T, 48, 32, sh_T, 32, 0, lr, lc);
        const float m2_31 = smem_mm16_elem(sh_T, 48, 32, sh_T, 32, 16, lr, lc);
        sh_A[32 + lr][0 + lc]  = m2_20;
        sh_A[48 + lr][0 + lc]  = m2_30;
        sh_A[48 + lr][16 + lc] = m2_31;
    }
    __syncthreads();

    // Phase 4: Compute P = (I - M)(I + M^2) = I - M + M^2 - M^3 into off-diagonal sh_A.
    //   P_10 = -M_10
    //   P_21 = -M_21
    //   P_32 = -M_32
    //   P_20 = -M_20 + (M^2)_20
    //   P_31 = -M_31 + (M^2)_31
    //   P_30 = -M_30 + (M^2)_30 - M_32 * (M^2)_20
    {
        const float m3_30 = smem_mm16_elem(sh_T, 48, 32, sh_A, 32, 0, lr, lc);
        const float p20 = -sh_T[32 + lr][0 + lc] + sh_A[32 + lr][0 + lc];
        const float p31 = -sh_T[48 + lr][16 + lc] + sh_A[48 + lr][16 + lc];
        const float p30 = -sh_T[48 + lr][0 + lc] + sh_A[48 + lr][0 + lc] - m3_30;
        __syncthreads();
        sh_A[16 + lr][0 + lc]  = -sh_T[16 + lr][0 + lc];
        sh_A[32 + lr][16 + lc] = -sh_T[32 + lr][16 + lc];
        sh_A[48 + lr][32 + lc] = -sh_T[48 + lr][32 + lc];
        sh_A[32 + lr][0 + lc]  = p20;
        sh_A[48 + lr][16 + lc] = p31;
        sh_A[48 + lr][0 + lc]  = p30;
    }
    __syncthreads();

    // Phase 5: Compute T = P D^(-1) for all 6 off-diagonal blocks (diag blocks already D^(-1)).
    {
        const float t10 = smem_mm16_elem(sh_A, 16, 0,  sh_T, 0,  0,  lr, lc);
        const float t20 = smem_mm16_elem(sh_A, 32, 0,  sh_T, 0,  0,  lr, lc);
        const float t21 = smem_mm16_elem(sh_A, 32, 16, sh_T, 16, 16, lr, lc);
        const float t30 = smem_mm16_elem(sh_A, 48, 0,  sh_T, 0,  0,  lr, lc);
        const float t31 = smem_mm16_elem(sh_A, 48, 16, sh_T, 16, 16, lr, lc);
        const float t32 = smem_mm16_elem(sh_A, 48, 32, sh_T, 32, 32, lr, lc);
        __syncthreads();
        sh_T[16 + lr][0 + lc]  = t10;
        sh_T[32 + lr][0 + lc]  = t20;
        sh_T[32 + lr][16 + lc] = t21;
        sh_T[48 + lr][0 + lc]  = t30;
        sh_T[48 + lr][16 + lc] = t31;
        sh_T[48 + lr][32 + lc] = t32;
    }
    __syncthreads();

    // Write result T (zeroing upper triangle and any rows/cols >= valid_len).
    for (int idx = tid; idx < ES_NEUMANN_BT * ES_NEUMANN_BT; idx += ES_NEUMANN_THREADS) {
        const int r = idx >> 6;
        const int c = idx & 63;
        float out_v = 0.0f;
        if (r < valid_len && c <= r) {
            out_v = sh_T[r][c];
        }
        t_mat[idx] = out_v;
    }
}

// ============================================================================
// 1b. Chunk-boundary-independent sparse GDN state snapshot.
//     Grid: (ceil(v_dim / 16) * ceil(k_dim / 16), bh_total, seqlen)
//     Immediate early exit when out_rows[t] == 0 (zero work for unmarked rows).
// ============================================================================
__global__ void __launch_bounds__(ES_SNAP_TILE_K * ES_SNAP_TILE_V, 2)
es_gdn_sparse_state_snap_f32_kernel(
    const float* __restrict__ s_chunk_init,
    const float* __restrict__ k_in,
    const float* __restrict__ v_new_in,
    const float* __restrict__ g_cum_in,
    const int32_t* __restrict__ out_rows,
    float* __restrict__ snap_out,
    int32_t bh_total,
    int32_t seqlen,
    int32_t k_dim,
    int32_t v_dim,
    int32_t chunk_size,
    int32_t num_chunks,
    int32_t max_snaps,
    int32_t v_tiles)
{
    const int32_t t = static_cast<int32_t>(blockIdx.z);
    if (t >= seqlen) return;

    const int32_t slot_1based = out_rows[t];
    if (slot_1based <= 0 || slot_1based > max_snaps) return;

    const int32_t bh = static_cast<int32_t>(blockIdx.y);
    if (bh >= bh_total) return;

    const int32_t tile_idx = static_cast<int32_t>(blockIdx.x);
    const int32_t kt = tile_idx / v_tiles;
    const int32_t vt = tile_idx - kt * v_tiles;

    const int32_t dk_local = static_cast<int32_t>(threadIdx.y); // 0..15
    const int32_t dv_local = static_cast<int32_t>(threadIdx.x); // 0..15
    const int32_t dk = kt * ES_SNAP_TILE_K + dk_local;
    const int32_t dv = vt * ES_SNAP_TILE_V + dv_local;

    const int32_t chunk_idx = t / chunk_size;
    const int32_t t0 = chunk_idx * chunk_size;
    const int32_t r = t - t0; // intra-chunk offset in [0, chunk_size - 1]
    const int32_t count = r + 1;

    const int64_t seq_bh_base = static_cast<int64_t>(bh) * static_cast<int64_t>(seqlen);
    const float* g_chunk = g_cum_in + seq_bh_base + t0;
    const float* k_chunk = k_in + (seq_bh_base + t0) * static_cast<int64_t>(k_dim);
    const float* v_chunk = v_new_in + (seq_bh_base + t0) * static_cast<int64_t>(v_dim);

    __shared__ float sh_decay[ES_SNAP_MAX_CHUNK];
    __shared__ float sh_k[ES_SNAP_MAX_CHUNK][ES_SNAP_TILE_K + 1];
    __shared__ float sh_v[ES_SNAP_MAX_CHUNK][ES_SNAP_TILE_V + 1];

    const int32_t tid = dk_local * ES_SNAP_TILE_V + dv_local;
    const float g_r_raw = g_chunk[r];
    const float g_r = isfinite(g_r_raw) ? g_r_raw : 0.0f;

    if (tid < count) {
        const float gj_raw = g_chunk[tid];
        const float gj = isfinite(gj_raw) ? gj_raw : 0.0f;
        sh_decay[tid] = gdn_gap_safe_exp_neg(g_r - gj);
    }

    // Load k[t0..t, kt*16..+15] and v_new[t0..t, vt*16..+15] into SMEM.
    for (int j = dk_local; j < count; j += ES_SNAP_TILE_K) {
        const int32_t k_col = kt * ES_SNAP_TILE_K + dv_local;
        float kv = 0.0f;
        if (k_col < k_dim) {
            const float raw = k_chunk[static_cast<int64_t>(j) * k_dim + k_col];
            kv = isfinite(raw) ? raw : 0.0f;
        }
        sh_k[j][dv_local] = kv;

        const int32_t v_col = vt * ES_SNAP_TILE_V + dv_local;
        float vv = 0.0f;
        if (v_col < v_dim) {
            const float raw = v_chunk[static_cast<int64_t>(j) * v_dim + v_col];
            vv = isfinite(raw) ? raw : 0.0f;
        }
        sh_v[j][dv_local] = vv;
    }
    __syncthreads();

    if (dk >= k_dim || dv >= v_dim) return;

    const int64_t s_init_off = ((static_cast<int64_t>(bh) * num_chunks + chunk_idx) * k_dim + dk) * v_dim + dv;
    const float s0_raw = s_chunk_init[s_init_off];
    const float s0 = isfinite(s0_raw) ? s0_raw : 0.0f;

    float acc = gdn_gap_safe_exp_neg(g_r) * s0;
    for (int j = 0; j < count; ++j) {
        acc = fmaf(sh_decay[j] * sh_k[j][dk_local], sh_v[j][dv_local], acc);
    }

    const int64_t out_off = ((static_cast<int64_t>(slot_1based - 1) * bh_total + bh) * k_dim + dk) * v_dim + dv;
    snap_out[out_off] = acc;
}

} // namespace

extern "C" {

es_status_t es_gdn_neumann_inv64_f32(
    const float* a_in,
    float* t_out,
    int32_t num_mats,
    int32_t valid_len,
    es_stream_t stream)
{
    if (!a_in || !t_out) return ES_ERR_INVALID_ARG;
    if (num_mats <= 0 || valid_len <= 0 || valid_len > ES_NEUMANN_BT) return ES_ERR_INVALID_ARG;

    const dim3 grid(static_cast<unsigned int>(num_mats), 1u, 1u);
    const dim3 block(static_cast<unsigned int>(ES_NEUMANN_THREADS), 1u, 1u);
    es_gdn_neumann_inv64_f32_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        a_in, t_out, valid_len);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_gdn_sparse_state_snap_f32(
    const float* s_chunk_init,
    const float* k,
    const float* v_new,
    const float* g_cum,
    const int32_t* out_rows,
    float* snap_out,
    int32_t bsz,
    int32_t num_heads,
    int32_t seqlen,
    int32_t k_dim,
    int32_t v_dim,
    int32_t chunk_size,
    int32_t max_snaps,
    es_stream_t stream)
{
    if (!s_chunk_init || !k || !v_new || !g_cum || !out_rows || !snap_out) return ES_ERR_INVALID_ARG;
    if (bsz <= 0 || num_heads <= 0 || seqlen <= 0 || k_dim <= 0 || v_dim <= 0) return ES_ERR_INVALID_ARG;
    if (chunk_size <= 0 || chunk_size > ES_SNAP_MAX_CHUNK || max_snaps <= 0) return ES_ERR_INVALID_ARG;

    const int64_t bh64 = static_cast<int64_t>(bsz) * static_cast<int64_t>(num_heads);
    if (bh64 <= 0 || bh64 > 65535) return ES_ERR_INVALID_ARG;
    if (seqlen > 65535) return ES_ERR_INVALID_ARG;

    const int32_t bh_total = static_cast<int32_t>(bh64);
    const int32_t num_chunks = (seqlen + chunk_size - 1) / chunk_size;
    const int32_t k_tiles = (k_dim + ES_SNAP_TILE_K - 1) / ES_SNAP_TILE_K;
    const int32_t v_tiles = (v_dim + ES_SNAP_TILE_V - 1) / ES_SNAP_TILE_V;
    const int32_t total_tiles = k_tiles * v_tiles;
    if (total_tiles <= 0) return ES_ERR_INVALID_ARG;

    const dim3 grid(
        static_cast<unsigned int>(total_tiles),
        static_cast<unsigned int>(bh_total),
        static_cast<unsigned int>(seqlen));
    const dim3 block(
        static_cast<unsigned int>(ES_SNAP_TILE_V),
        static_cast<unsigned int>(ES_SNAP_TILE_K),
        1u);

    es_gdn_sparse_state_snap_f32_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        s_chunk_init, k, v_new, g_cum, out_rows, snap_out,
        bh_total, seqlen, k_dim, v_dim, chunk_size, num_chunks, max_snaps, v_tiles);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

} // extern "C"
