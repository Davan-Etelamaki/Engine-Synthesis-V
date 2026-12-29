#include "gdn_common.cuh"
#include "common/es_pdl.cuh"

namespace {

constexpr int SR_V_TILE = 32;
constexpr int SR_V_VEC4 = 8;                           // 8 threads x 4 cols = 32 cols
constexpr int SR_K_THREADS = 32;                       // 8 x 32 = 256 threads (8 warps)
constexpr int SR_K_PER_THREAD = GDN_MAX_D / SR_K_THREADS; // 4 k-rows/thread -> 16 floats/thread
constexpr int SR_NUM_WARPS = (SR_V_VEC4 * SR_K_THREADS) / 32; // 8 warps
constexpr int SR_T_CHUNK = 16;                         // batch-load 16 anchors into SMEM

// Upper-half 4-way butterfly reduction across offsets 16 and 8 (3 shuffles).
// Lane with (lane >> 3) == c receives sum over {lane, lane^8, lane^16, lane^24} of v_c.
__device__ __forceinline__ float sr_warp_sum4_hi(
    float v0, float v1, float v2, float v3, int lane, unsigned mask = 0xFFFFFFFFu)
{
    const bool upper16 = (lane & 16) != 0;
    const float pair0 = (upper16 ? v2 : v0) + __shfl_xor_sync(mask, upper16 ? v0 : v2, 16);
    const float pair1 = (upper16 ? v3 : v1) + __shfl_xor_sync(mask, upper16 ? v1 : v3, 16);
    const bool upper8 = (lane & 8) != 0;
    return (upper8 ? pair1 : pair0) + __shfl_xor_sync(mask, upper8 ? pair0 : pair1, 8);
}

__device__ __forceinline__ float sr_clamp_f16_f32(float v) {
    constexpr float FP16_MAX = 65504.0f;
    if (isnan(v)) return 0.0f;
    if (v > FP16_MAX) return FP16_MAX;
    if (v < -FP16_MAX) return -FP16_MAX;
    return v;
}

// Fused SuffixReplay kernel (arXiv:2609.33477):
// Zero-initializes S[nh_v, dk, dv] in registers and replays n_anchors (k, v, alpha, beta)
// tuples with zero global state round-trips between anchor steps.
// Enforces finite guards, alpha in [0, 1], spectral contraction 0 <= beta * ||k||^2 <= 2,
// and clamped FP16 output stores.
// grid = (nh_v, (dv + 31) / 32), block = (8, 32) = 256 threads.
__global__ __launch_bounds__(256, 2) void gdn_suffix_replay_f16_kernel(
    const half* __restrict__ k_anchors,
    const half* __restrict__ v_anchors,
    const float* __restrict__ alpha_anchors,
    const float* __restrict__ beta_anchors,
    half* __restrict__ state_out_f16,
    int32_t n_anchors,
    int32_t nh_v,
    int32_t nh_k,
    int32_t group_factor,
    int32_t dk,
    int32_t dv)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_k[SR_T_CHUNK][GDN_MAX_D];
    __shared__ float sh_v[SR_T_CHUNK][SR_V_TILE];
    __shared__ float sh_alpha[SR_T_CHUNK];
    __shared__ float sh_beta[SR_T_CHUNK];
    __shared__ float sh_beta_eff[2];
    __shared__ float sh_red[2][SR_NUM_WARPS * SR_V_TILE];

    const int h = blockIdx.x;
    const int vt = blockIdx.y;
    const int kg = h / group_factor;
    const int tx = threadIdx.x;              // 0..7 (4 v-cols per thread)
    const int ty = threadIdx.y;              // 0..31 (k_dim slice)
    const int tid = ty * SR_V_VEC4 + tx;     // 0..255
    const int lane = tid & 31;
    const int warp_id = tid >> 5;            // 0..7
    const int sub_c = ty & 3;
    const int v_tile_base = vt * SR_V_TILE;
    const int j_base = v_tile_base + (tx << 2);
    const bool v_any_active = (j_base < dv);
    const bool v_full4 = (j_base + 3 < dv);

    float s_reg[SR_K_PER_THREAD][4];
    #pragma unroll
    for (int m = 0; m < SR_K_PER_THREAD; ++m) {
        s_reg[m][0] = 0.0f;
        s_reg[m][1] = 0.0f;
        s_reg[m][2] = 0.0f;
        s_reg[m][3] = 0.0f;
    }

    int red_buf = 0;
    const int64_t k_step_stride = (int64_t)nh_k * dk;
    const int64_t v_step_stride = (int64_t)nh_v * dv;

    for (int t_base = 0; t_base < n_anchors; t_base += SR_T_CHUNK) {
        const int t_len = min(SR_T_CHUNK, n_anchors - t_base);

        // Cooperatively load k_anchors[t_base..t_base+t_len-1, kg, 0..dk-1]
        const int total_k = t_len * dk;
        for (int idx = tid; idx < total_k; idx += 256) {
            int dt = idx / dk;
            int ki = idx - dt * dk;
            int t = t_base + dt;
            float kv_raw = __half2float(k_anchors[(int64_t)t * k_step_stride + (int64_t)kg * dk + ki]);
            sh_k[dt][ki] = isfinite(kv_raw) ? kv_raw : 0.0f;
        }

        // Cooperatively load v_anchors[t_base..t_base+t_len-1, h, v_tile_base..+31]
        const int total_v = t_len * SR_V_TILE;
        for (int idx = tid; idx < total_v; idx += 256) {
            int dt = idx >> 5;
            int vj = idx & 31;
            int j = v_tile_base + vj;
            int t = t_base + dt;
            float vv_raw = (j < dv)
                ? __half2float(v_anchors[(int64_t)t * v_step_stride + (int64_t)h * dv + j])
                : 0.0f;
            sh_v[dt][vj] = isfinite(vv_raw) ? vv_raw : 0.0f;
        }

        if (tid < t_len) {
            int t = t_base + tid;
            float a_raw = alpha_anchors[(int64_t)t * nh_v + h];
            float b_raw = beta_anchors[(int64_t)t * nh_v + h];
            sh_alpha[tid] = isfinite(a_raw) ? fminf(fmaxf(a_raw, 0.0f), 1.0f) : 0.0f;
            sh_beta[tid]  = (isfinite(b_raw) && b_raw > 0.0f) ? b_raw : 0.0f;
        }
        __syncthreads();

        #pragma unroll 1
        for (int dt = 0; dt < t_len; ++dt) {
            const float decay = sh_alpha[dt];

            if (warp_id == 0) {
                float k_sq = 0.0f;
                bool k_ok = true;
                const half* k_row = k_anchors + (int64_t)(t_base + dt) * k_step_stride + (int64_t)kg * dk;
                for (int i = lane; i < dk; i += 32) {
                    float kr = __half2float(k_row[i]);
                    if (!isfinite(kr)) {
                        k_ok = false;
                    } else {
                        k_sq = fmaf(kr, kr, k_sq);
                    }
                }
                const bool warp_ok = __all_sync(0xFFFFFFFFu, k_ok);
                #pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, mask);
                }
                if (lane == 0) {
                    const float b = sh_beta[dt];
                    float b_eff = 0.0f;
                    if (warp_ok && isfinite(k_sq) && k_sq > 0.0f && isfinite(b) && b > 0.0f) {
                        b_eff = (b * k_sq > 2.0f) ? (2.0f / k_sq) : b;
                    }
                    sh_beta_eff[red_buf] = b_eff;
                }
            }

            float vp0 = 0.0f, vp1 = 0.0f, vp2 = 0.0f, vp3 = 0.0f;
            if (v_any_active) {
                if (decay == 0.0f) {
                    #pragma unroll
                    for (int m = 0; m < SR_K_PER_THREAD; ++m) {
                        s_reg[m][0] = 0.0f;
                        s_reg[m][1] = 0.0f;
                        s_reg[m][2] = 0.0f;
                        s_reg[m][3] = 0.0f;
                    }
                } else {
                    #pragma unroll
                    for (int m = 0; m < SR_K_PER_THREAD; ++m) {
                        int i = ty + m * SR_K_THREADS;
                        if (i < dk) {
                            float ki = sh_k[dt][i];
                            s_reg[m][0] *= decay;
                            s_reg[m][1] *= decay;
                            s_reg[m][2] *= decay;
                            s_reg[m][3] *= decay;
                            vp0 = fmaf(s_reg[m][0], ki, vp0);
                            vp1 = fmaf(s_reg[m][1], ki, vp1);
                            vp2 = fmaf(s_reg[m][2], ki, vp2);
                            vp3 = fmaf(s_reg[m][3], ki, vp3);
                        }
                    }
                }
            }

            float* red_cur = sh_red[red_buf];
            red_cur[warp_id * SR_V_TILE + (tx << 2) + sub_c] =
                sr_warp_sum4_hi(vp0, vp1, vp2, vp3, lane);
            __syncthreads();

            const float beta = sh_beta_eff[red_buf];
            float delta[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int col = (tx << 2) + c;
                if (beta == 0.0f) {
                    delta[c] = 0.0f;
                } else {
                    float v_pred = ((red_cur[0 * SR_V_TILE + col] + red_cur[1 * SR_V_TILE + col])
                                  + (red_cur[2 * SR_V_TILE + col] + red_cur[3 * SR_V_TILE + col]))
                                 + ((red_cur[4 * SR_V_TILE + col] + red_cur[5 * SR_V_TILE + col])
                                  + (red_cur[6 * SR_V_TILE + col] + red_cur[7 * SR_V_TILE + col]));
                    float d_val = beta * (sh_v[dt][col] - v_pred);
                    delta[c] = isfinite(d_val) ? d_val : 0.0f;
                }
            }

            if (v_any_active) {
                #pragma unroll
                for (int m = 0; m < SR_K_PER_THREAD; ++m) {
                    int i = ty + m * SR_K_THREADS;
                    if (i < dk) {
                        float ki = sh_k[dt][i];
                        s_reg[m][0] = fmaf(ki, delta[0], s_reg[m][0]);
                        s_reg[m][1] = fmaf(ki, delta[1], s_reg[m][1]);
                        s_reg[m][2] = fmaf(ki, delta[2], s_reg[m][2]);
                        s_reg[m][3] = fmaf(ki, delta[3], s_reg[m][3]);
                    }
                }
            }

            red_buf ^= 1;
        }

        if (t_base + SR_T_CHUNK < n_anchors) {
            __syncthreads();
        }
    }

    if (v_any_active) {
        half* dst_head = state_out_f16 + (int64_t)h * dk * dv;
        const bool vec4_ok = v_full4 && (((uintptr_t)(dst_head + j_base) & 7u) == 0u) && ((dv & 3) == 0);
        #pragma unroll
        for (int m = 0; m < SR_K_PER_THREAD; ++m) {
            int i = ty + m * SR_K_THREADS;
            if (i < dk) {
                half* row_d = dst_head + (int64_t)i * dv + j_base;
                if (vec4_ok) {
                    half2 h0 = __floats2half2_rn(sr_clamp_f16_f32(s_reg[m][0]), sr_clamp_f16_f32(s_reg[m][1]));
                    half2 h1 = __floats2half2_rn(sr_clamp_f16_f32(s_reg[m][2]), sr_clamp_f16_f32(s_reg[m][3]));
                    uint2 pkt;
                    pkt.x = *reinterpret_cast<const uint32_t*>(&h0);
                    pkt.y = *reinterpret_cast<const uint32_t*>(&h1);
                    *reinterpret_cast<uint2*>(row_d) = pkt;
                } else {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (j_base + c < dv) {
                            row_d[c] = __float2half_rn(sr_clamp_f16_f32(s_reg[m][c]));
                        }
                    }
                }
            }
        }
    }

    gdn_pdl_trigger();
}

}  // namespace

extern "C" int es_gdn_suffix_replay_f16(
    const void* q_anchors,
    const void* k_anchors,
    const void* v_anchors,
    const float* alpha_anchors,
    const float* beta_anchors,
    void* state_out_f16,
    int n_anchors,
    int nh_v,
    int nh_k,
    int dk,
    int dv,
    es_stream_t stream)
{
    // Retained for C ABI stability: SuffixReplay reconstructs S from (k, v, alpha, beta)
    // anchors alone and never queries S against q_anchors.
    (void)q_anchors;
    if (!state_out_f16 || n_anchors < 0 ||
        nh_v <= 0 || nh_k <= 0 || (nh_v % nh_k) != 0 ||
        dk <= 0 || dk > GDN_MAX_D || dv <= 0 || dv > GDN_MAX_D) {
        return (int)ES_ERR_INVALID_ARG;
    }
    if (n_anchors > 0 && (!k_anchors || !v_anchors || !alpha_anchors || !beta_anchors)) {
        return (int)ES_ERR_INVALID_ARG;
    }

    const int gf = nh_v / nh_k;
    const int v_tiles = (dv + SR_V_TILE - 1) / SR_V_TILE;
    dim3 grid((unsigned)nh_v, (unsigned)v_tiles, 1);
    dim3 block((unsigned)SR_V_VEC4, (unsigned)SR_K_THREADS, 1);
    cudaError_t err = gdn_launch_kernel_pdl(
        gdn_suffix_replay_f16_kernel, grid, block, 0, (cudaStream_t)stream,
        (const half*)k_anchors, (const half*)v_anchors,
        alpha_anchors, beta_anchors, (half*)state_out_f16,
        n_anchors, nh_v, nh_k, gf, dk, dv);
    if (err != cudaSuccess) {
        fprintf(stderr, "[es_gdn_suffix_replay_f16] launch failed: %s\n", cudaGetErrorString(err));
        return (int)ES_ERR_CUDA;
    }
    return (int)ES_OK;
}
