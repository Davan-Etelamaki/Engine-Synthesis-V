#include "gdn_common.cuh"
#include "gdn_pingpong_b2_internal.cuh"
#include "../common/es_pdl.cuh"

namespace {

constexpr int UNW_TRACK_THREADS = 128; // 4 warps, covers dk <= 128
constexpr int UNW_TRACK_WARPS = UNW_TRACK_THREADS / 32;
constexpr int UNW_APPLY_K_TILE = 8;
constexpr int UNW_APPLY_R_TILE = 8;

// arXiv:2612.04321 (Unwrite): Track low-rank excision factor U[nh_v, dk, rank]
// across subsequent tokens: U <- alpha * (U - beta * k * (k^T U)).
// grid = (nh_v), block = (128).
__global__ void gdn_unwrite_track_delta_f16_kernel(
    float* __restrict__ u_buf_f32,
    const half* __restrict__ k_f16,
    float alpha,
    float beta,
    int32_t nh_v,
    int32_t group_factor,
    int32_t dk,
    int32_t rank)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_warp[UNW_TRACK_WARPS][4];

    const int h = blockIdx.x;
    const int kg = h / group_factor;
    const int i = threadIdx.x;
    const int lane = i & 31;
    const int warp_id = i >> 5;
    const bool active = (i < dk);

    const float ki = active ? __half2float(k_f16[(int64_t)kg * dk + i]) : 0.0f;
    float* u_head = u_buf_f32 + (int64_t)h * dk * rank;

    for (int r_base = 0; r_base < rank; r_base += 4) {
        const int r_len = min(4, rank - r_base);
        float u_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float p_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (active) {
            float* u_row = u_head + (int64_t)i * rank + r_base;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < r_len) {
                    u_val[c] = u_row[c];
                    p_val[c] = ki * u_val[c];
                }
            }
        }

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float s = p_val[c];
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                s += __shfl_xor_sync(0xFFFFFFFFu, s, mask);
            }
            if (lane == 0) {
                sh_warp[warp_id][c] = s;
            }
        }
        __syncthreads();

        if (active) {
            float* u_row = u_head + (int64_t)i * rank + r_base;
            const float neg_beta_ki = -beta * ki;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < r_len) {
                    float dot = (sh_warp[0][c] + sh_warp[1][c])
                              + (sh_warp[2][c] + sh_warp[3][c]);
                    u_row[c] = alpha * fmaf(neg_beta_ki, dot, u_val[c]);
                }
            }
        }

        if (r_base + 4 < rank) {
            __syncthreads();
        }
    }

    gdn_pdl_trigger();
}

// arXiv:2612.04321 (Unwrite): Apply low-rank excision S <- S + U * V^T in-place.
// U: [nh_v, dk, rank] FP32, V: [nh_v, dv, rank] FP32, S: [nh_v, dk, dv] FP16.
// grid = (nh_v, ceil(dk / 8)), block = (128).
__global__ void gdn_unwrite_apply_f16_kernel(
    half* __restrict__ state_f16,
    const float* __restrict__ u_buf_f32,
    const float* __restrict__ v_buf_f32,
    int32_t dk,
    int32_t dv,
    int32_t rank)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_u[UNW_APPLY_K_TILE][UNW_APPLY_R_TILE];

    const int h = blockIdx.x;
    const int i_base = blockIdx.y * UNW_APPLY_K_TILE;
    const int j = threadIdx.x;
    const bool j_active = (j < dv);

    const float* u_head = u_buf_f32 + (int64_t)h * dk * rank;
    const float* v_head = v_buf_f32 + (int64_t)h * dv * rank;

    float acc[UNW_APPLY_K_TILE];
    #pragma unroll
    for (int m = 0; m < UNW_APPLY_K_TILE; ++m) acc[m] = 0.0f;

    for (int r_base = 0; r_base < rank; r_base += UNW_APPLY_R_TILE) {
        const int r_len = min(UNW_APPLY_R_TILE, rank - r_base);

        if (j < UNW_APPLY_K_TILE * UNW_APPLY_R_TILE) {
            int m = j / UNW_APPLY_R_TILE;
            int rr = j - m * UNW_APPLY_R_TILE;
            int i = i_base + m;
            sh_u[m][rr] = (i < dk && rr < r_len)
                ? u_head[(int64_t)i * rank + (r_base + rr)]
                : 0.0f;
        }
        __syncthreads();

        if (j_active) {
            const float* v_row = v_head + (int64_t)j * rank + r_base;
            #pragma unroll
            for (int rr = 0; rr < UNW_APPLY_R_TILE; ++rr) {
                if (rr < r_len) {
                    float vr = v_row[rr];
                    #pragma unroll
                    for (int m = 0; m < UNW_APPLY_K_TILE; ++m) {
                        acc[m] = fmaf(sh_u[m][rr], vr, acc[m]);
                    }
                }
            }
        }

        if (r_base + UNW_APPLY_R_TILE < rank) {
            __syncthreads();
        }
    }

    if (j_active) {
        half* s_head = state_f16 + (int64_t)h * dk * dv;
        #pragma unroll
        for (int m = 0; m < UNW_APPLY_K_TILE; ++m) {
            int i = i_base + m;
            if (i < dk) {
                int64_t idx = (int64_t)i * dv + j;
                s_head[idx] = __float2half_rn(__half2float(s_head[idx]) + acc[m]);
            }
        }
    }

    gdn_pdl_trigger();
}

}  // namespace

extern "C" int es_gdn_unwrite_track_delta_f16(
    void* u_buf_f32,
    const void* k_f16,
    float alpha,
    float beta,
    int nh_v,
    int nh_k,
    int dk,
    int rank,
    es_stream_t stream)
{
    if (!u_buf_f32 || !k_f16 ||
        nh_v <= 0 || nh_k <= 0 || (nh_v % nh_k) != 0 ||
        dk <= 0 || dk > GDN_MAX_D || rank < 0) {
        return (int)ES_ERR_INVALID_ARG;
    }
    if (rank == 0) return (int)ES_OK;

    const int gf = nh_v / nh_k;
    dim3 grid((unsigned)nh_v, 1, 1);
    dim3 block((unsigned)UNW_TRACK_THREADS, 1, 1);
    cudaError_t err = gdn_launch_kernel_pdl(
        gdn_unwrite_track_delta_f16_kernel, grid, block, 0, (cudaStream_t)stream,
        (float*)u_buf_f32, (const half*)k_f16, alpha, beta, nh_v, gf, dk, rank);
    if (err != cudaSuccess) {
        fprintf(stderr, "[es_gdn_unwrite_track_delta_f16] launch failed: %s\n", cudaGetErrorString(err));
        return (int)ES_ERR_CUDA;
    }
    return (int)ES_OK;
}

extern "C" int es_gdn_unwrite_apply_f16(
    void* state_f16,
    const void* u_buf_f32,
    const void* v_buf_f32,
    int nh_v,
    int dk,
    int dv,
    int rank,
    es_stream_t stream)
{
    if (!state_f16 || !u_buf_f32 || !v_buf_f32 ||
        nh_v <= 0 || dk <= 0 || dv <= 0 || dv > GDN_MAX_D || rank < 0) {
        return (int)ES_ERR_INVALID_ARG;
    }
    if (rank == 0) return (int)ES_OK;

    const int k_tiles = (dk + UNW_APPLY_K_TILE - 1) / UNW_APPLY_K_TILE;
    dim3 grid((unsigned)nh_v, (unsigned)k_tiles, 1);
    dim3 block((unsigned)GDN_MAX_D, 1, 1);
    cudaError_t err = gdn_launch_kernel_pdl(
        gdn_unwrite_apply_f16_kernel, grid, block, 0, (cudaStream_t)stream,
        (half*)state_f16, (const float*)u_buf_f32, (const float*)v_buf_f32,
        dk, dv, rank);
    if (err != cudaSuccess) {
        fprintf(stderr, "[es_gdn_unwrite_apply_f16] launch failed: %s\n", cudaGetErrorString(err));
        return (int)ES_ERR_CUDA;
    }
    return (int)ES_OK;
}

namespace {

__global__ void gdn_pingpong_b2_kernel(
    const float* src_m0,
    float* dst_m1,
    float* dst_m2,
    const float* q0,
    const float* k0,
    const float* v0,
    const float* q1,
    const float* k1,
    const float* v1,
    const float* decay0,
    const float* beta0,
    const float* decay1,
    const float* beta1,
    float* out_y0,
    float* out_y1,
    int32_t* done_flags,
    int32_t num_heads,
    int32_t dim)
{
    es_gdn_pp::gdn_pp_b2_cta_body(
        src_m0, dst_m1, dst_m2, q0, k0, v0, q1, k1, v1,
        decay0, beta0, decay1, beta1, out_y0, out_y1, done_flags,
        num_heads, dim,
        static_cast<int32_t>(blockIdx.x),
        static_cast<int32_t>(blockIdx.y),
        static_cast<int32_t>(threadIdx.x));
}

}  // namespace

extern "C" es_status_t es_gdn_pingpong_b2_f32(
    const float* src_m0,
    float* dst_m1,
    float* dst_m2,
    const float* q0,
    const float* k0,
    const float* v0,
    const float* q1,
    const float* k1,
    const float* v1,
    const float* decay0,
    const float* beta0,
    const float* decay1,
    const float* beta1,
    float* out_y0,
    float* out_y1,
    int32_t num_heads,
    int32_t dim,
    es_stream_t stream)
{
    if (!src_m0 || !dst_m1 || !dst_m2 || !q0 || !k0 || !v0 || !q1 || !k1 || !v1 ||
        !decay0 || !beta0 || !decay1 || !beta1 || !out_y0 || !out_y1 ||
        num_heads <= 0 || num_heads > 65535 || dim <= 0 || (dim & 1) != 0 || dim > 128) {
        return ES_ERR_INVALID_ARG;
    }
    const size_t smem_bytes = static_cast<size_t>(dim / 2) * static_cast<size_t>(dim) * sizeof(float);
    if (smem_bytes > 48u * 1024u) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    int32_t* done_flags = es_gdn_pp::acquire_pingpong_done_scratch(
        static_cast<size_t>(num_heads), cu_stream);
    if (!done_flags) {
        return ES_ERR_CUDA;
    }
    if (cudaMemsetAsync(done_flags, 0, static_cast<size_t>(num_heads) * sizeof(int32_t), cu_stream) != cudaSuccess) {
        return ES_ERR_CUDA;
    }
    gdn_pingpong_b2_kernel<<<dim3(static_cast<uint32_t>(num_heads), 2u), static_cast<uint32_t>(dim / 2), smem_bytes, cu_stream>>>(
        src_m0, dst_m1, dst_m2, q0, k0, v0, q1, k1, v1,
        decay0, beta0, decay1, beta1, out_y0, out_y1, done_flags, num_heads, dim);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
