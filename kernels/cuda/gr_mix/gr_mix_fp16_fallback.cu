#include "gr_mix_common.cuh"

namespace {

__global__ void gr_compute_rmr_kernel(
    const float* __restrict__ streams_f32,
    float* __restrict__ rmr_out,
    int32_t hidden_dim,
    int32_t hc_mult,
    float rms_eps)
{
    extern __shared__ float smem[];
    float* sh_rmr = smem;
    float* sh_warps = smem + hc_mult;
    int r = (int)blockIdx.x;
    const float* s_row = streams_f32 + (int64_t)r * hc_mult * hidden_dim;
    gr_compute_rmr(s_row, sh_rmr, sh_warps, hidden_dim, hc_mult, rms_eps);
    if (threadIdx.x < (unsigned)hc_mult) {
        rmr_out[(int64_t)r * hc_mult + threadIdx.x] = sh_rmr[threadIdx.x];
    }
}

__device__ __forceinline__ void gr_mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
    d0 = c0;
    d1 = c1;
    d2 = c2;
    d3 = c3;
#endif
}

__device__ __forceinline__ uint32_t gr_load_half2_u32(
    const half* __restrict__ ptr, int idx, int limit, bool aligned4)
{
    if (aligned4 && idx + 1 < limit) {
        return *reinterpret_cast<const uint32_t*>(ptr + idx);
    }
    half h0 = (idx < limit) ? ptr[idx] : __float2half_rn(0.0f);
    half h1 = (idx + 1 < limit) ? ptr[idx + 1] : __float2half_rn(0.0f);
    half2 h2 = __halves2half2(h0, h1);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__global__ void gr_mix_down_tc_kernel(
    const float* __restrict__ streams_f32,
    const half* __restrict__ hc_norm_w,
    const half* __restrict__ down_w,
    const half* __restrict__ inject_w,
    const float* __restrict__ rmr_in,
    float* __restrict__ post_out,
    float* __restrict__ t_out,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank,
    int32_t total_m)
{
    __shared__ half sh_A[16][72];
    __shared__ float sh_rmr[16];

    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int t_in_grp = lane & 3;

    int r_base = (int)blockIdx.y * 16;
    int j_base = (int)blockIdx.x * 32;
    int j_warp = j_base + warp * 8;
    int j_n = j_warp + group_id;

    int row_local = tid >> 3;
    int col_local = (tid & 7) << 3;
    int r_load = r_base + row_local;

    const half* w_row_base = nullptr;
    if (j_n < total_m) {
        w_row_base = (j_n < lowrank)
            ? (down_w + (int64_t)j_n * hc_mult * hidden_dim)
            : (inject_w + (int64_t)(j_n - lowrank) * hc_mult * hidden_dim);
    }

    bool s_vec4_ok = ((hidden_dim & 7) == 0) &&
                     ((reinterpret_cast<uintptr_t>(streams_f32) & 15) == 0) &&
                     (!hc_norm_w || ((reinterpret_cast<uintptr_t>(hc_norm_w) & 15) == 0));

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    for (int32_t h = 0; h < hc_mult; ++h) {
        if (tid < 16) {
            int r_cur = r_base + tid;
            sh_rmr[tid] = (r_cur < rows) ? rmr_in[(int64_t)r_cur * hc_mult + h] : 0.0f;
        }
        __syncthreads();

        float rmr_load = sh_rmr[row_local];
        const float* s_ptr = (r_load < rows)
            ? (streams_f32 + ((int64_t)r_load * hc_mult + h) * hidden_dim)
            : nullptr;
        const half* nw_ptr = hc_norm_w ? (hc_norm_w + (int64_t)h * hidden_dim) : nullptr;
        const half* w_h = w_row_base ? (w_row_base + (int64_t)h * hidden_dim) : nullptr;
        bool w_aligned4 = w_h && ((reinterpret_cast<uintptr_t>(w_h) & 3) == 0);

        for (int d_base = 0; d_base < hidden_dim; d_base += 64) {
            int d_idx = d_base + col_local;
            if (s_ptr && s_vec4_ok && d_idx + 7 < hidden_dim) {
                const float4* s4 = reinterpret_cast<const float4*>(s_ptr + d_idx);
                float4 v0 = s4[0];
                float4 v1 = s4[1];
                half2* dst2 = reinterpret_cast<half2*>(&sh_A[row_local][col_local]);
                if (nw_ptr) {
                    uint4 nw8 = *reinterpret_cast<const uint4*>(nw_ptr + d_idx);
                    float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nw8.x));
                    float2 n1 = __half22float2(*reinterpret_cast<const half2*>(&nw8.y));
                    float2 n2 = __half22float2(*reinterpret_cast<const half2*>(&nw8.z));
                    float2 n3 = __half22float2(*reinterpret_cast<const half2*>(&nw8.w));
                    dst2[0] = __floats2half2_rn(v0.x * rmr_load * (1.0f + n0.x), v0.y * rmr_load * (1.0f + n0.y));
                    dst2[1] = __floats2half2_rn(v0.z * rmr_load * (1.0f + n1.x), v0.w * rmr_load * (1.0f + n1.y));
                    dst2[2] = __floats2half2_rn(v1.x * rmr_load * (1.0f + n2.x), v1.y * rmr_load * (1.0f + n2.y));
                    dst2[3] = __floats2half2_rn(v1.z * rmr_load * (1.0f + n3.x), v1.w * rmr_load * (1.0f + n3.y));
                } else {
                    dst2[0] = __floats2half2_rn(v0.x * rmr_load, v0.y * rmr_load);
                    dst2[1] = __floats2half2_rn(v0.z * rmr_load, v0.w * rmr_load);
                    dst2[2] = __floats2half2_rn(v1.x * rmr_load, v1.y * rmr_load);
                    dst2[3] = __floats2half2_rn(v1.z * rmr_load, v1.w * rmr_load);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    int d = d_idx + u;
                    if (s_ptr && d < hidden_dim) {
                        float nw = nw_ptr ? (1.0f + __half2float(nw_ptr[d])) : 1.0f;
                        sh_A[row_local][col_local + u] = __float2half_rn(s_ptr[d] * rmr_load * nw);
                    } else {
                        sh_A[row_local][col_local + u] = __float2half_rn(0.0f);
                    }
                }
            }
            __syncthreads();

            #pragma unroll
            for (int k_step = 0; k_step < 64; k_step += 16) {
                if (d_base + k_step >= hidden_dim) break;
                int k_col0 = k_step + (t_in_grp << 1);
                int k_col1 = k_col0 + 8;

                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_A[group_id][k_col0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_A[group_id + 8][k_col0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_A[group_id][k_col1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_A[group_id + 8][k_col1]);

                uint32_t b0 = 0u, b1 = 0u;
                if (w_h) {
                    b0 = gr_load_half2_u32(w_h, d_base + k_col0, hidden_dim, w_aligned4);
                    b1 = gr_load_half2_u32(w_h, d_base + k_col1, hidden_dim, w_aligned4);
                }
                gr_mma_m16n8k16_f16_f32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
            }
            __syncthreads();
        }
    }

    float inv_hc = 1.0f / (float)hc_mult;
    int r0 = r_base + group_id;
    int r1 = r0 + 8;
    int j0 = j_warp + (t_in_grp << 1);
    int j1 = j0 + 1;

    auto store_out = [&](int r, int j, float val) {
        if (r < rows && j < total_m) {
            float scaled = val * inv_hc;
            if (j < lowrank) {
                t_out[(int64_t)r * lowrank + j] = scaled / (1.0f + expf(-scaled));
            } else if (post_out) {
                post_out[(int64_t)r * hc_mult + (j - lowrank)] = 2.0f / (1.0f + expf(-scaled));
            }
        }
    };
    store_out(r0, j0, c0);
    store_out(r0, j1, c1);
    store_out(r1, j0, c2);
    store_out(r1, j1, c3);
}

__global__ void gr_mix_up_tc_kernel(
    const float* __restrict__ streams_f32,
    const half* __restrict__ hc_norm_w,
    const half* __restrict__ up_w,
    const float* __restrict__ t_in,
    const float* __restrict__ rmr_in,
    half* __restrict__ mixed_f16,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank)
{
    __shared__ half sh_T[16][72];
    __shared__ float sh_rmr[16];

    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int t_in_grp = lane & 3;

    int r_base = (int)blockIdx.y * 16;
    int d_base = (int)blockIdx.x * 32;
    int d_warp = d_base + warp * 8;
    int d_n = d_warp + group_id;

    int row_local = tid >> 3;
    int col_local = (tid & 7) << 3;
    int r_load = r_base + row_local;

    int r0 = r_base + group_id;
    int r1 = r0 + 8;
    int d0 = d_warp + (t_in_grp << 1);
    int d1 = d0 + 1;

    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;

    bool reuse_t = (lowrank <= 64);
    if (reuse_t) {
        const float* t_ptr = (r_load < rows) ? (t_in + (int64_t)r_load * lowrank) : nullptr;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int i = col_local + u;
            sh_T[row_local][i] = (t_ptr && i < lowrank) ? __float2half_rn(t_ptr[i]) : __float2half_rn(0.0f);
        }
        __syncthreads();
    }

    for (int32_t h = 0; h < hc_mult; ++h) {
        if (tid < 16) {
            int r_cur = r_base + tid;
            sh_rmr[tid] = (r_cur < rows) ? rmr_in[(int64_t)r_cur * hc_mult + h] : 0.0f;
        }
        __syncthreads();

        const half* up_row = (d_n < hidden_dim)
            ? (up_w + ((int64_t)h * hidden_dim + d_n) * lowrank)
            : nullptr;
        bool u_aligned4 = up_row && ((reinterpret_cast<uintptr_t>(up_row) & 3) == 0);

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;

        if (reuse_t) {
            #pragma unroll
            for (int k_step = 0; k_step < 64; k_step += 16) {
                if (k_step >= lowrank) break;
                int k_col0 = k_step + (t_in_grp << 1);
                int k_col1 = k_col0 + 8;

                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_T[group_id][k_col0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_T[group_id + 8][k_col0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_T[group_id][k_col1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_T[group_id + 8][k_col1]);

                uint32_t b0 = 0u, b1 = 0u;
                if (up_row) {
                    b0 = gr_load_half2_u32(up_row, k_col0, lowrank, u_aligned4);
                    b1 = gr_load_half2_u32(up_row, k_col1, lowrank, u_aligned4);
                }
                gr_mma_m16n8k16_f16_f32(g0, g1, g2, g3, a0, a1, a2, a3, b0, b1, g0, g1, g2, g3);
            }
        } else {
            const float* t_ptr = (r_load < rows) ? (t_in + (int64_t)r_load * lowrank) : nullptr;
            for (int i_base = 0; i_base < lowrank; i_base += 64) {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    int i = i_base + col_local + u;
                    sh_T[row_local][col_local + u] = (t_ptr && i < lowrank) ? __float2half_rn(t_ptr[i]) : __float2half_rn(0.0f);
                }
                __syncthreads();

                #pragma unroll
                for (int k_step = 0; k_step < 64; k_step += 16) {
                    if (i_base + k_step >= lowrank) break;
                    int k_col0 = k_step + (t_in_grp << 1);
                    int k_col1 = k_col0 + 8;

                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_T[group_id][k_col0]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_T[group_id + 8][k_col0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_T[group_id][k_col1]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_T[group_id + 8][k_col1]);

                    uint32_t b0 = 0u, b1 = 0u;
                    if (up_row) {
                        b0 = gr_load_half2_u32(up_row, i_base + k_col0, lowrank, u_aligned4);
                        b1 = gr_load_half2_u32(up_row, i_base + k_col1, lowrank, u_aligned4);
                    }
                    gr_mma_m16n8k16_f16_f32(g0, g1, g2, g3, a0, a1, a2, a3, b0, b1, g0, g1, g2, g3);
                }
                __syncthreads();
            }
        }

        float nw0 = (hc_norm_w && d0 < hidden_dim) ? (1.0f + __half2float(hc_norm_w[(int64_t)h * hidden_dim + d0])) : 1.0f;
        float nw1 = (hc_norm_w && d1 < hidden_dim) ? (1.0f + __half2float(hc_norm_w[(int64_t)h * hidden_dim + d1])) : 1.0f;
        float rmr0 = sh_rmr[group_id];
        float rmr1 = sh_rmr[group_id + 8];

        if (r0 < rows && d0 < hidden_dim) {
            float gate = 1.0f / (1.0f + expf(-g0));
            float normed = streams_f32[((int64_t)r0 * hc_mult + h) * hidden_dim + d0] * rmr0 * nw0;
            m0 = fmaf(gate, normed, m0);
        }
        if (r0 < rows && d1 < hidden_dim) {
            float gate = 1.0f / (1.0f + expf(-g1));
            float normed = streams_f32[((int64_t)r0 * hc_mult + h) * hidden_dim + d1] * rmr0 * nw1;
            m1 = fmaf(gate, normed, m1);
        }
        if (r1 < rows && d0 < hidden_dim) {
            float gate = 1.0f / (1.0f + expf(-g2));
            float normed = streams_f32[((int64_t)r1 * hc_mult + h) * hidden_dim + d0] * rmr1 * nw0;
            m2 = fmaf(gate, normed, m2);
        }
        if (r1 < rows && d1 < hidden_dim) {
            float gate = 1.0f / (1.0f + expf(-g3));
            float normed = streams_f32[((int64_t)r1 * hc_mult + h) * hidden_dim + d1] * rmr1 * nw1;
            m3 = fmaf(gate, normed, m3);
        }
        __syncthreads();
    }

    float inv_hc = 1.0f / (float)hc_mult;
    if (r0 < rows && d0 < hidden_dim) mixed_f16[(int64_t)r0 * hidden_dim + d0] = __float2half_rn(m0 * inv_hc);
    if (r0 < rows && d1 < hidden_dim) mixed_f16[(int64_t)r0 * hidden_dim + d1] = __float2half_rn(m1 * inv_hc);
    if (r1 < rows && d0 < hidden_dim) mixed_f16[(int64_t)r1 * hidden_dim + d0] = __float2half_rn(m2 * inv_hc);
    if (r1 < rows && d1 < hidden_dim) mixed_f16[(int64_t)r1 * hidden_dim + d1] = __float2half_rn(m3 * inv_hc);
}

__global__ void gr_mix_down_kernel(
    const float* __restrict__ streams_f32,
    const half* __restrict__ hc_norm_w,
    const half* __restrict__ down_w,
    const half* __restrict__ inject_w,
    const float* __restrict__ rmr_in,
    float* __restrict__ rmr_out,
    float rms_eps,
    float* __restrict__ post_out,
    float* __restrict__ t_out,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank,
    int32_t total_m)
{
    extern __shared__ float smem[];
    float* sh_rmr = smem;
    float* sh_warps = smem + hc_mult;

    int r = (int)blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int num_warps = blockDim.x >> 5;
    int j = (int)blockIdx.x * num_warps + warp;

    const float* s_row = streams_f32 + (int64_t)r * hc_mult * hidden_dim;
    if (rmr_in) {
        if (threadIdx.x < (unsigned)hc_mult) {
            sh_rmr[threadIdx.x] = rmr_in[(int64_t)r * hc_mult + threadIdx.x];
        }
        __syncthreads();
    } else {
        gr_compute_rmr(s_row, sh_rmr, sh_warps, hidden_dim, hc_mult, rms_eps);
        if (rmr_out && blockIdx.x == 0 && threadIdx.x < (unsigned)hc_mult) {
            rmr_out[(int64_t)r * hc_mult + threadIdx.x] = sh_rmr[threadIdx.x];
        }
    }

    if (j >= total_m) return;

    const half* w_row = (j < lowrank)
        ? (down_w + (int64_t)j * hc_mult * hidden_dim)
        : (inject_w + (int64_t)(j - lowrank) * hc_mult * hidden_dim);

    bool vec8_ok = ((hidden_dim & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(s_row) & 15) == 0) &&
                   ((reinterpret_cast<uintptr_t>(w_row) & 15) == 0) &&
                   (!hc_norm_w || ((reinterpret_cast<uintptr_t>(hc_norm_w) & 15) == 0));

    bool vec2_ok = ((hidden_dim & 1) == 0) &&
                   ((reinterpret_cast<uintptr_t>(s_row) & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(w_row) & 3) == 0) &&
                   (!hc_norm_w || ((reinterpret_cast<uintptr_t>(hc_norm_w) & 3) == 0));

    float dot = 0.0f;
    if (vec8_ok) {
        int d8_lim = hidden_dim >> 3;
        for (int32_t h = 0; h < hc_mult; ++h) {
            float rmr = sh_rmr[h];
            const float4* s4 = reinterpret_cast<const float4*>(s_row + (int64_t)h * hidden_dim);
            const uint4* w8 = reinterpret_cast<const uint4*>(w_row + (int64_t)h * hidden_dim);
            const uint4* nw8 = hc_norm_w ? reinterpret_cast<const uint4*>(hc_norm_w + (int64_t)h * hidden_dim) : nullptr;
            float h_dot = 0.0f;
            for (int c = lane; c < d8_lim; c += 32) {
                float4 sv0 = s4[c << 1];
                float4 sv1 = s4[(c << 1) + 1];
                uint4 wv = __ldcs(w8 + c);
                float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
                float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
                float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
                float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
                if (nw8) {
                    uint4 nv = nw8[c];
                    float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nv.x));
                    float2 n1 = __half22float2(*reinterpret_cast<const half2*>(&nv.y));
                    float2 n2 = __half22float2(*reinterpret_cast<const half2*>(&nv.z));
                    float2 n3 = __half22float2(*reinterpret_cast<const half2*>(&nv.w));
                    h_dot = fmaf(sv0.x * (1.0f + n0.x), w0.x, h_dot);
                    h_dot = fmaf(sv0.y * (1.0f + n0.y), w0.y, h_dot);
                    h_dot = fmaf(sv0.z * (1.0f + n1.x), w1.x, h_dot);
                    h_dot = fmaf(sv0.w * (1.0f + n1.y), w1.y, h_dot);
                    h_dot = fmaf(sv1.x * (1.0f + n2.x), w2.x, h_dot);
                    h_dot = fmaf(sv1.y * (1.0f + n2.y), w2.y, h_dot);
                    h_dot = fmaf(sv1.z * (1.0f + n3.x), w3.x, h_dot);
                    h_dot = fmaf(sv1.w * (1.0f + n3.y), w3.y, h_dot);
                } else {
                    h_dot = fmaf(sv0.x, w0.x, h_dot);
                    h_dot = fmaf(sv0.y, w0.y, h_dot);
                    h_dot = fmaf(sv0.z, w1.x, h_dot);
                    h_dot = fmaf(sv0.w, w1.y, h_dot);
                    h_dot = fmaf(sv1.x, w2.x, h_dot);
                    h_dot = fmaf(sv1.y, w2.y, h_dot);
                    h_dot = fmaf(sv1.z, w3.x, h_dot);
                    h_dot = fmaf(sv1.w, w3.y, h_dot);
                }
            }
            dot = fmaf(rmr, h_dot, dot);
        }
    } else if (vec2_ok) {
        int d2_lim = hidden_dim >> 1;
        for (int32_t h = 0; h < hc_mult; ++h) {
            float rmr = sh_rmr[h];
            const float2* s2 = reinterpret_cast<const float2*>(s_row + (int64_t)h * hidden_dim);
            const half2* w2 = reinterpret_cast<const half2*>(w_row + (int64_t)h * hidden_dim);
            const half2* nw2 = hc_norm_w ? reinterpret_cast<const half2*>(hc_norm_w + (int64_t)h * hidden_dim) : nullptr;
            float h_dot = 0.0f;
            for (int c = lane; c < d2_lim; c += 32) {
                float2 sv = s2[c];
                float2 wv = __half22float2(w2[c]);
                float2 nw = nw2 ? __half22float2(nw2[c]) : make_float2(0.0f, 0.0f);
                float n0 = sv.x * (1.0f + nw.x);
                float n1 = sv.y * (1.0f + nw.y);
                h_dot = fmaf(n0, wv.x, fmaf(n1, wv.y, h_dot));
            }
            dot = fmaf(rmr, h_dot, dot);
        }
    } else {
        for (int32_t h = 0; h < hc_mult; ++h) {
            float rmr = sh_rmr[h];
            const float* sh = s_row + (int64_t)h * hidden_dim;
            const half* wh = w_row + (int64_t)h * hidden_dim;
            const half* nwh = hc_norm_w ? (hc_norm_w + (int64_t)h * hidden_dim) : nullptr;
            float h_dot = 0.0f;
            for (int d = lane; d < hidden_dim; d += 32) {
                float nw = nwh ? (1.0f + __half2float(nwh[d])) : 1.0f;
                h_dot = fmaf(sh[d] * nw, __half2float(wh[d]), h_dot);
            }
            dot = fmaf(rmr, h_dot, dot);
        }
    }

    dot = gr_warp_sum(dot);
    if (lane == 0) {
        float scaled = dot / (float)hc_mult;
        if (j < lowrank) {
            t_out[(int64_t)r * lowrank + j] = scaled / (1.0f + expf(-scaled));
        } else if (post_out) {
            post_out[(int64_t)r * hc_mult + (j - lowrank)] = 2.0f / (1.0f + expf(-scaled));
        }
    }
}

__global__ void gr_mix_up_kernel(
    const float* __restrict__ streams_f32,
    const half* __restrict__ hc_norm_w,
    const half* __restrict__ up_w,
    const float* __restrict__ t_in,
    const float* __restrict__ rmr_in,
    float rms_eps,
    half* __restrict__ mixed_f16,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank)
{
    extern __shared__ float smem[];
    float* sh_rmr = smem;
    float* sh_warps = smem + hc_mult;
    float* sh_t = smem + ((hc_mult + 11) & ~3);

    int r = (int)blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int num_warps = blockDim.x >> 5;
    int d = (int)blockIdx.x * num_warps + warp;

    const float* s_row = streams_f32 + (int64_t)r * hc_mult * hidden_dim;
    if (rmr_in) {
        if (threadIdx.x < (unsigned)hc_mult) {
            sh_rmr[threadIdx.x] = rmr_in[(int64_t)r * hc_mult + threadIdx.x];
        }
    } else {
        gr_compute_rmr(s_row, sh_rmr, sh_warps, hidden_dim, hc_mult, rms_eps);
    }

    const float* t_row = t_in + (int64_t)r * lowrank;
    for (int i = threadIdx.x; i < lowrank; i += blockDim.x) {
        sh_t[i] = t_row[i];
    }
    __syncthreads();

    if (d >= hidden_dim) return;

    bool vec8_lr = ((lowrank & 7) == 0) && ((reinterpret_cast<uintptr_t>(up_w) & 15) == 0);
    bool vec2_lr = ((lowrank & 1) == 0) && ((reinterpret_cast<uintptr_t>(up_w) & 3) == 0);
    int lr8 = lowrank >> 3;
    int lr2 = lowrank >> 1;
    float mixed_sum = 0.0f;

    for (int32_t h = 0; h < hc_mult; ++h) {
        const half* up_row = up_w + ((int64_t)h * hidden_dim + d) * lowrank;
        float g_acc = 0.0f;
        if (vec8_lr) {
            const uint4* u8 = reinterpret_cast<const uint4*>(up_row);
            const float4* t4 = reinterpret_cast<const float4*>(sh_t);
            for (int i = lane; i < lr8; i += 32) {
                uint4 uv = __ldcs(u8 + i);
                float4 tv0 = t4[i << 1];
                float4 tv1 = t4[(i << 1) + 1];
                float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&uv.x));
                float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&uv.y));
                float2 u2 = __half22float2(*reinterpret_cast<const half2*>(&uv.z));
                float2 u3 = __half22float2(*reinterpret_cast<const half2*>(&uv.w));
                g_acc = fmaf(tv0.x, u0.x, g_acc);
                g_acc = fmaf(tv0.y, u0.y, g_acc);
                g_acc = fmaf(tv0.z, u1.x, g_acc);
                g_acc = fmaf(tv0.w, u1.y, g_acc);
                g_acc = fmaf(tv1.x, u2.x, g_acc);
                g_acc = fmaf(tv1.y, u2.y, g_acc);
                g_acc = fmaf(tv1.z, u3.x, g_acc);
                g_acc = fmaf(tv1.w, u3.y, g_acc);
            }
        } else if (vec2_lr) {
            const half2* u2 = reinterpret_cast<const half2*>(up_row);
            const float2* t2 = reinterpret_cast<const float2*>(sh_t);
            for (int i = lane; i < lr2; i += 32) {
                float2 uv = __half22float2(u2[i]);
                float2 tv = t2[i];
                g_acc = fmaf(tv.x, uv.x, fmaf(tv.y, uv.y, g_acc));
            }
        } else {
            for (int i = lane; i < lowrank; i += 32) {
                g_acc = fmaf(sh_t[i], __half2float(up_row[i]), g_acc);
            }
        }
        g_acc = gr_warp_sum(g_acc);
        if (lane == 0) {
            float gate = 1.0f / (1.0f + expf(-g_acc));
            float nw = hc_norm_w ? (1.0f + __half2float(hc_norm_w[(int64_t)h * hidden_dim + d])) : 1.0f;
            float normed = s_row[(int64_t)h * hidden_dim + d] * sh_rmr[h] * nw;
            mixed_sum = fmaf(gate, normed, mixed_sum);
        }
    }

    if (lane == 0) {
        mixed_f16[(int64_t)r * hidden_dim + d] = __float2half_rn(mixed_sum / (float)hc_mult);
    }
}

__global__ void gr_mix_single_block_kernel(
    const float* __restrict__ streams_f32,
    const half* __restrict__ hc_norm_w,
    const half* __restrict__ down_w,
    const half* __restrict__ up_w,
    const half* __restrict__ inject_w,
    float rms_eps,
    float* __restrict__ post_out,
    half* __restrict__ mixed_f16,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank)
{
    extern __shared__ float smem[];
    float* sh_rmr = smem;
    float* sh_warps = smem + hc_mult;
    float* sh_t = smem + ((hc_mult + 17) & ~1);

    int r = (int)blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int num_warps = blockDim.x >> 5;

    const float* s_row = streams_f32 + (int64_t)r * hc_mult * hidden_dim;
    gr_compute_rmr(s_row, sh_rmr, sh_warps, hidden_dim, hc_mult, rms_eps);

    int total_m = lowrank + (inject_w && post_out ? hc_mult : 0);
    for (int j = warp; j < total_m; j += num_warps) {
        const half* w_row = (j < lowrank)
            ? (down_w + (int64_t)j * hc_mult * hidden_dim)
            : (inject_w + (int64_t)(j - lowrank) * hc_mult * hidden_dim);
        float dot = 0.0f;
        for (int32_t h = 0; h < hc_mult; ++h) {
            float rmr = sh_rmr[h];
            const float* sh = s_row + (int64_t)h * hidden_dim;
            const half* wh = w_row + (int64_t)h * hidden_dim;
            const half* nwh = hc_norm_w ? (hc_norm_w + (int64_t)h * hidden_dim) : nullptr;
            float h_dot = 0.0f;
            for (int d = lane; d < hidden_dim; d += 32) {
                float nw = nwh ? (1.0f + __half2float(nwh[d])) : 1.0f;
                h_dot = fmaf(sh[d] * nw, __half2float(wh[d]), h_dot);
            }
            dot = fmaf(rmr, h_dot, dot);
        }
        dot = gr_warp_sum(dot);
        if (lane == 0) {
            float scaled = dot / (float)hc_mult;
            if (j < lowrank) {
                sh_t[j] = scaled / (1.0f + expf(-scaled));
            } else if (post_out) {
                post_out[(int64_t)r * hc_mult + (j - lowrank)] = 2.0f / (1.0f + expf(-scaled));
            }
        }
    }
    __syncthreads();

    bool vec2_lr = ((lowrank & 1) == 0) && ((reinterpret_cast<uintptr_t>(up_w) & 3) == 0);
    int lr2 = lowrank >> 1;
    for (int d = warp; d < hidden_dim; d += num_warps) {
        float mixed_sum = 0.0f;
        for (int32_t h = 0; h < hc_mult; ++h) {
            const half* up_row = up_w + ((int64_t)h * hidden_dim + d) * lowrank;
            float g_acc = 0.0f;
            if (vec2_lr) {
                const half2* u2 = reinterpret_cast<const half2*>(up_row);
                const float2* t2 = reinterpret_cast<const float2*>(sh_t);
                for (int i = lane; i < lr2; i += 32) {
                    float2 uv = __half22float2(u2[i]);
                    float2 tv = t2[i];
                    g_acc = fmaf(tv.x, uv.x, fmaf(tv.y, uv.y, g_acc));
                }
            } else {
                for (int i = lane; i < lowrank; i += 32) {
                    g_acc = fmaf(sh_t[i], __half2float(up_row[i]), g_acc);
                }
            }
            g_acc = gr_warp_sum(g_acc);
            if (lane == 0) {
                float gate = 1.0f / (1.0f + expf(-g_acc));
                float nw = hc_norm_w ? (1.0f + __half2float(hc_norm_w[(int64_t)h * hidden_dim + d])) : 1.0f;
                float normed = s_row[(int64_t)h * hidden_dim + d] * sh_rmr[h] * nw;
                mixed_sum = fmaf(gate, normed, mixed_sum);
            }
        }
        if (lane == 0) {
            mixed_f16[(int64_t)r * hidden_dim + d] = __float2half_rn(mixed_sum / (float)hc_mult);
        }
    }
}

}  // namespace

es_status_t gr_launch_fp16_tc_fallback(
    const float* streams_f32, const void* hc_norm_w, const void* down_w,
    const void* up_w, const void* inject_w, float rms_eps, float* post_out,
    void* mixed_f16, float* dots_f32, float* rmr_buf,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    int32_t total_m, cudaStream_t cu_stream)
{
    size_t rmr_smem = (size_t)(hc_mult + 8) * sizeof(float);
    gr_compute_rmr_kernel<<<(unsigned)rows, 256, rmr_smem, cu_stream>>>(
        streams_f32, rmr_buf, hidden_dim, hc_mult, rms_eps);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    dim3 down_tc_grid((unsigned)((total_m + 31) / 32), (unsigned)((rows + 15) / 16), 1);
    gr_mix_down_tc_kernel<<<down_tc_grid, 128, 0, cu_stream>>>(
        streams_f32, (const half*)hc_norm_w, (const half*)down_w, (const half*)inject_w,
        rmr_buf, post_out, dots_f32, rows, hidden_dim, hc_mult, lowrank, total_m);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    dim3 up_tc_grid((unsigned)((hidden_dim + 31) / 32), (unsigned)((rows + 15) / 16), 1);
    gr_mix_up_tc_kernel<<<up_tc_grid, 128, 0, cu_stream>>>(
        streams_f32, (const half*)hc_norm_w, (const half*)up_w, (const float*)dots_f32,
        rmr_buf, (half*)mixed_f16, rows, hidden_dim, hc_mult, lowrank);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t gr_launch_fp16_small_fallback(
    const float* streams_f32, const void* hc_norm_w, const void* down_w,
    const void* up_w, const void* inject_w, float rms_eps, float* post_out,
    void* mixed_f16, float* dots_f32, float* rmr_buf,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    int32_t total_m, cudaStream_t cu_stream)
{
    if (rows == 1) {
        int down_threads = 128;
        int down_warps = down_threads >> 5;
        dim3 down_grid((unsigned)((total_m + down_warps - 1) / down_warps), 1, 1);
        size_t down_smem = (size_t)(hc_mult + down_warps) * sizeof(float);
        gr_mix_down_kernel<<<down_grid, (unsigned)down_threads, down_smem, cu_stream>>>(
            streams_f32, (const half*)hc_norm_w, (const half*)down_w, (const half*)inject_w,
            nullptr, rmr_buf, rms_eps, post_out, dots_f32, hidden_dim, hc_mult, lowrank, total_m);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
    } else {
        size_t rmr_smem = (size_t)(hc_mult + 8) * sizeof(float);
        gr_compute_rmr_kernel<<<(unsigned)rows, 256, rmr_smem, cu_stream>>>(
            streams_f32, rmr_buf, hidden_dim, hc_mult, rms_eps);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

        dim3 down_grid((unsigned)((total_m + 7) / 8), (unsigned)rows, 1);
        size_t down_smem = (size_t)(hc_mult + 8) * sizeof(float);
        gr_mix_down_kernel<<<down_grid, 256, down_smem, cu_stream>>>(
            streams_f32, (const half*)hc_norm_w, (const half*)down_w, (const half*)inject_w,
            rmr_buf, nullptr, rms_eps, post_out, dots_f32, hidden_dim, hc_mult, lowrank, total_m);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
    }

    dim3 up_grid((unsigned)((hidden_dim + 7) / 8), (unsigned)rows, 1);
    size_t up_smem = (size_t)(((hc_mult + 11) & ~3) + lowrank) * sizeof(float);
    if (up_smem > 48000) {
        cudaFuncSetAttribute(gr_mix_up_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)up_smem);
    }
    gr_mix_up_kernel<<<up_grid, 256, up_smem, cu_stream>>>(
        streams_f32, (const half*)hc_norm_w, (const half*)up_w, (const float*)dots_f32,
        rmr_buf, rms_eps, (half*)mixed_f16, hidden_dim, hc_mult, lowrank);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t gr_launch_fp16_single_block_fallback(
    const float* streams_f32, const void* hc_norm_w, const void* down_w,
    const void* up_w, const void* inject_w, float rms_eps, float* post_out,
    void* mixed_f16, int32_t rows, int32_t hidden_dim, int32_t hc_mult,
    int32_t lowrank, cudaStream_t cu_stream)
{
    size_t smem = (size_t)(((hc_mult + 17) & ~1) + lowrank) * sizeof(float);
    if (smem > 48000) {
        cudaFuncSetAttribute(gr_mix_single_block_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    }
    gr_mix_single_block_kernel<<<(unsigned)rows, 512, smem, cu_stream>>>(
        streams_f32, (const half*)hc_norm_w, (const half*)down_w, (const half*)up_w,
        (const half*)inject_w, rms_eps, post_out, (half*)mixed_f16, hidden_dim, hc_mult, lowrank);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}
