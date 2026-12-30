#include "gr_mix/batch_fp16/gr_mix_common.cuh"
#include "common/es_nvfp4_4over6.cuh"
#include "common/es_pdl.cuh"

namespace {

constexpr float GRMIX_PRE_LOG2E = 1.4426950408889634f;
__device__ __forceinline__ float grmix_pre_ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__global__ __launch_bounds__(128) void gr_norm_quant_int8_kernel(
    const float* __restrict__ streams_f32,
    const half* __restrict__ hc_norm_w,
    half* __restrict__ norm_s_f16,
    int8_t* __restrict__ norm_s_i8,
    half* __restrict__ norm_s_sc,
    int32_t hidden_dim,
    int32_t hc_mult,
    float rms_eps,
    int32_t k_pad,
    int32_t num_groups)
{
    es_internal::es_pdl_wait();
    extern __shared__ float smem[];
    float* sh_rmr = smem;
    float* sh_warps = smem + hc_mult;

    int r = (int)blockIdx.x;
    int warp = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int k_dim = hc_mult * hidden_dim;

    gr_pdl_wait();
    const float* s_row = streams_f32 + (int64_t)r * k_dim;
    gr_compute_rmr(s_row, sh_rmr, sh_warps, hidden_dim, hc_mult, rms_eps);

    half* dst_f16 = norm_s_f16 + (int64_t)r * k_dim;
    int8_t* dst_i8 = norm_s_i8 + (int64_t)r * k_pad;
    int32_t sc_stride = norm_s_sc ? num_groups : GR_DECODE_MAX_GROUPS;
    half* dst_sc = norm_s_sc + (int64_t)r * sc_stride;

    bool aligned_h128 = ((hidden_dim & 127) == 0) &&
                        ((reinterpret_cast<uintptr_t>(s_row) & 15) == 0) &&
                        ((reinterpret_cast<uintptr_t>(dst_f16) & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(dst_i8) & 3) == 0) &&
                        (!hc_norm_w || ((reinterpret_cast<uintptr_t>(hc_norm_w) & 15) == 0));

    for (int g = warp; g < num_groups; g += 4) {
        int k0 = g * 128 + lane * 4;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (aligned_h128) {
            int h = (g * 128) / hidden_dim;
            int d0 = (g * 128) - h * hidden_dim + lane * 4;
            float rmr = sh_rmr[h];
            float4 sv = *reinterpret_cast<const float4*>(s_row + (int64_t)h * hidden_dim + d0);
            if (hc_norm_w) {
                float4 nw = load_half4_as_float4(hc_norm_w + (int64_t)h * hidden_dim + d0);
                v0 = sv.x * rmr * (1.0f + nw.x);
                v1 = sv.y * rmr * (1.0f + nw.y);
                v2 = sv.z * rmr * (1.0f + nw.z);
                v3 = sv.w * rmr * (1.0f + nw.w);
            } else {
                v0 = sv.x * rmr;
                v1 = sv.y * rmr;
                v2 = sv.z * rmr;
                v3 = sv.w * rmr;
            }
            half2 h0 = __floats2half2_rn(v0, v1);
            half2 h1 = __floats2half2_rn(v2, v3);
            uint2 out_h;
            out_h.x = *reinterpret_cast<const uint32_t*>(&h0);
            out_h.y = *reinterpret_cast<const uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(dst_f16 + k0) = out_h;
        } else {
            auto norm_at = [&](int k) -> float {
                if (k >= k_dim) return 0.0f;
                int h = k / hidden_dim;
                int d = k - h * hidden_dim;
                float nw = hc_norm_w ? (1.0f + __half2float(hc_norm_w[(int64_t)h * hidden_dim + d])) : 1.0f;
                float val = s_row[k] * sh_rmr[h] * nw;
                dst_f16[k] = __float2half_rn(val);
                return val;
            };
            v0 = norm_at(k0 + 0);
            v1 = norm_at(k0 + 1);
            v2 = norm_at(k0 + 2);
            v3 = norm_at(k0 + 3);
        }

        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = gr_warp_max(amax);
        half sc_h = __float2half_rn(es_internal::es_fdiv127_rn_fast(amax));
        float sc_f = __half2float(sc_h);
        float inv_sc = (sc_f > 0.0f) ? __fdividef(1.0f, sc_f) : 0.0f;
        if (lane == 0) {
            dst_sc[g] = sc_h;
        }
        *reinterpret_cast<uint32_t*>(dst_i8 + k0) = gr_quant4_i8(v0, v1, v2, v3, inv_sc);
    }
    gr_pdl_trigger();
}

__global__ __launch_bounds__(128) void gr_mix_down_int8_general_kernel(
    const int8_t* __restrict__ norm_s_i8,
    const half* __restrict__ norm_s_sc,
    const int8_t* __restrict__ down_i8,
    const half* __restrict__ down_sc,
    const int8_t* __restrict__ inject_i8,
    const half* __restrict__ inject_sc,
    float* __restrict__ post_out,
    half* __restrict__ t_f16,
    float* __restrict__ dots_f32,
    int32_t k_dim,
    int32_t k_pad,
    int32_t num_groups,
    int32_t hc_mult,
    int32_t lowrank,
    int32_t total_m,
    float inv_hc)
{
    int warp = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int j = (int)blockIdx.x * 4 + warp;
    int r = (int)blockIdx.y;
    if (j >= total_m) return;

    const int8_t* s_row = norm_s_i8 + (int64_t)r * k_pad;
    const half* s_sc = norm_s_sc + (int64_t)r * num_groups;
    const int8_t* w_row = (j < lowrank)
        ? (down_i8 + (int64_t)j * k_dim)
        : (inject_i8 + (int64_t)(j - lowrank) * k_dim);
    const half* w_sc = (j < lowrank)
        ? (down_sc + (int64_t)j * num_groups)
        : (inject_sc + (int64_t)(j - lowrank) * num_groups);

    float f_acc = 0.0f;
    bool vec16_ok = ((k_dim & 127) == 0) &&
                    ((reinterpret_cast<uintptr_t>(w_row) & 15) == 0) &&
                    ((reinterpret_cast<uintptr_t>(s_row) & 15) == 0);
    if (vec16_ok) {
        int grp_in_warp = lane >> 3;
        int glane = lane & 7;
        const int4* w16 = reinterpret_cast<const int4*>(w_row);
        const int4* s16 = reinterpret_cast<const int4*>(s_row);
        for (int g = grp_in_warp; g < num_groups; g += 4) {
            int4 wv = __ldcs(w16 + (g << 3) + glane);
            int4 sv = s16[(g << 3) + glane];
            int id = __dp4a(sv.x, wv.x, 0);
            id = __dp4a(sv.y, wv.y, id);
            id = __dp4a(sv.z, wv.z, id);
            id = __dp4a(sv.w, wv.w, id);
            float sc = __half2float(s_sc[g]) * __half2float(gr_ldg_half(w_sc + g));
            f_acc = fmaf((float)id, sc, f_acc);
        }
    } else {
        for (int g = 0; g < num_groups; ++g) {
            int k_base = g * 128;
            int k_lim = k_dim - k_base;
            if (k_lim > 128) k_lim = 128;
            int id = 0;
            for (int i = lane; i < k_lim; i += 32) {
                id += (int)s_row[k_base + i] * (int)w_row[k_base + i];
            }
            float sc = __half2float(s_sc[g]) * __half2float(w_sc[g]);
            f_acc = fmaf((float)id, sc, f_acc);
        }
    }

    f_acc = gr_warp_sum(f_acc);
    if (lane == 0) {
        float scaled = f_acc * inv_hc;
        if (j < lowrank) {
            float t_val = __fdividef(scaled, 1.0f + grmix_pre_ex2_approx(-scaled * GRMIX_PRE_LOG2E));
            t_f16[(int64_t)r * lowrank + j] = __float2half_rn(t_val);
            if (dots_f32) dots_f32[(int64_t)r * lowrank + j] = t_val;
        } else if (post_out) {
            post_out[(int64_t)r * hc_mult + (j - lowrank)] = __fdividef(2.0f, 1.0f + grmix_pre_ex2_approx(-scaled * GRMIX_PRE_LOG2E));
        }
    }
}

__global__ void gr_mix_int8_fallback_kernel(
    const float* __restrict__ streams_f32,
    const half* __restrict__ hc_norm_w,
    const int8_t* __restrict__ down_i8,
    const half* __restrict__ down_sc,
    const int8_t* __restrict__ up_i8,
    const half* __restrict__ up_sc,
    const int8_t* __restrict__ inject_i8,
    const half* __restrict__ inject_sc,
    float rms_eps,
    float* __restrict__ post_out,
    half* __restrict__ mixed_f16,
    float* __restrict__ dots_f32,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank)
{
    extern __shared__ float smem[];
    float* sh_rmr = smem;
    float* sh_warps = smem + hc_mult;
    float* sh_t = smem + ((hc_mult + 17) & ~1);

    int r = (int)blockIdx.x;
    int warp = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int num_warps = (int)(blockDim.x >> 5);
    int k_dim = hc_mult * hidden_dim;
    int num_groups = (k_dim + 127) >> 7;
    const float inv_hc = __fdividef(1.0f, (float)hc_mult);

    const float* s_row = streams_f32 + (int64_t)r * k_dim;
    gr_compute_rmr(s_row, sh_rmr, sh_warps, hidden_dim, hc_mult, rms_eps);

    int total_m = lowrank + (inject_i8 && post_out ? hc_mult : 0);
    for (int j = warp; j < total_m; j += num_warps) {
        const int8_t* w_row = (j < lowrank)
            ? (down_i8 + (int64_t)j * k_dim)
            : (inject_i8 + (int64_t)(j - lowrank) * k_dim);
        const half* w_sc = (j < lowrank)
            ? (down_sc + (int64_t)j * num_groups)
            : (inject_sc + (int64_t)(j - lowrank) * num_groups);

        float dot = 0.0f;
        for (int g = 0; g < num_groups; ++g) {
            int k_base = g * 128;
            int k_lim = k_dim - k_base;
            if (k_lim > 128) k_lim = 128;
            float g_dot = 0.0f;
            for (int i = lane; i < k_lim; i += 32) {
                int k = k_base + i;
                int h = k / hidden_dim;
                int d = k - h * hidden_dim;
                float nw = hc_norm_w ? (1.0f + __half2float(hc_norm_w[(int64_t)h * hidden_dim + d])) : 1.0f;
                float nv = s_row[k] * sh_rmr[h] * nw;
                g_dot = fmaf(nv, (float)w_row[k], g_dot);
            }
            dot = fmaf(g_dot, __half2float(w_sc[g]), dot);
        }
        dot = gr_warp_sum(dot);
        if (lane == 0) {
            float scaled = dot * inv_hc;
            if (j < lowrank) {
                float t_val = __fdividef(scaled, 1.0f + grmix_pre_ex2_approx(-scaled * GRMIX_PRE_LOG2E));
                sh_t[j] = t_val;
                if (dots_f32) dots_f32[(int64_t)r * lowrank + j] = t_val;
            } else if (post_out) {
                post_out[(int64_t)r * hc_mult + (j - lowrank)] = __fdividef(2.0f, 1.0f + grmix_pre_ex2_approx(-scaled * GRMIX_PRE_LOG2E));
            }
        }
    }
    __syncthreads();

    bool repacked = ((hidden_dim & 15) == 0) && ((lowrank & 15) == 0);
    int hd16 = hidden_dim >> 4;
    int lr16 = lowrank >> 4;
    for (int d = warp; d < hidden_dim; d += num_warps) {
        float mixed_sum = 0.0f;
        for (int32_t h = 0; h < hc_mult; ++h) {
            int64_t row_idx = (int64_t)h * hidden_dim + d;
            float g_acc = 0.0f;
            if (repacked) {
                int64_t tile_base = ((int64_t)h * hd16 + (d >> 4)) * lr16;
                int d_in = d & 15;
                for (int i = lane; i < lowrank; i += 32) {
                    int64_t up_off = ((tile_base + (i >> 4)) * 16 + d_in) * 16 + (i & 15);
                    g_acc = fmaf(sh_t[i], (float)up_i8[up_off], g_acc);
                }
            } else {
                const int8_t* up_row = up_i8 + row_idx * lowrank;
                for (int i = lane; i < lowrank; i += 32) {
                    g_acc = fmaf(sh_t[i], (float)up_row[i], g_acc);
                }
            }
            g_acc = gr_warp_sum(g_acc);
            if (lane == 0) {
                float g_val = g_acc * __half2float(up_sc[row_idx]);
                float gate = __fdividef(1.0f, 1.0f + grmix_pre_ex2_approx(-g_val * GRMIX_PRE_LOG2E));
                float nw = hc_norm_w ? (1.0f + __half2float(hc_norm_w[row_idx])) : 1.0f;
                float normed = s_row[row_idx] * sh_rmr[h] * nw;
                mixed_sum = fmaf(gate, normed, mixed_sum);
            }
        }
        if (lane == 0) {
            mixed_f16[(int64_t)r * hidden_dim + d] = __float2half_rn(mixed_sum * inv_hc);
        }
    }
}

}  // namespace

es_status_t gr_launch_int8_decode_norm_general(
    const float* streams_f32, const void* hc_norm_w,
    half* norm_s_f16, int8_t* norm_s_i8, half* norm_s_sc,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, float rms_eps,
    int32_t k_pad, int32_t num_groups, bool use_pdl, cudaStream_t stream)
{
    size_t norm_smem = (size_t)(hc_mult + 32) * sizeof(float);
    if (use_pdl) {
        return launch_kernel_pdl(
                   gr_norm_quant_int8_kernel, dim3((unsigned)rows), dim3(128), norm_smem, stream,
                   streams_f32, (const half*)hc_norm_w,
                   norm_s_f16, norm_s_i8, norm_s_sc,
                   hidden_dim, hc_mult, rms_eps, k_pad, num_groups) == cudaSuccess
                   ? ES_OK : ES_ERR_CUDA;
    }
    gr_norm_quant_int8_kernel<<<(unsigned)rows, 128, norm_smem, stream>>>(
        streams_f32, (const half*)hc_norm_w,
        norm_s_f16, norm_s_i8, norm_s_sc,
        hidden_dim, hc_mult, rms_eps, k_pad, num_groups);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t gr_launch_int8_prefill_or_fallback(
    const float* streams_f32, const void* hc_norm_w,
    const int8_t* down_i8, const void* down_sc,
    const int8_t* up_i8, const void* up_sc,
    const int8_t* inject_i8, const void* inject_sc,
    float rms_eps, float* post_out, void* mixed_f16, void* dots_f32,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    cudaStream_t cu_stream)
{
    int32_t total_m = lowrank + (inject_i8 && post_out ? hc_mult : 0);
    int64_t k_hc = (int64_t)hc_mult * hidden_dim;

    if (!gr_stream_is_capturing(cu_stream) && lowrank <= GR_DECODE_MAX_M) {
        int32_t k_i32 = (int32_t)k_hc;
        int32_t num_groups = (k_i32 + 127) / 128;
        int32_t k_pad = num_groups * 128;

        size_t norm_f16_bytes = gr_align256((size_t)rows * (size_t)k_i32 * sizeof(half));
        size_t norm_i8_bytes = gr_align256((size_t)rows * (size_t)k_pad * sizeof(int8_t));
        size_t norm_sc_bytes = gr_align256((size_t)rows * (size_t)num_groups * sizeof(half));
        size_t t_f16_bytes = gr_align256((size_t)rows * (size_t)lowrank * sizeof(half));
        size_t need_bytes = norm_f16_bytes + norm_i8_bytes + norm_sc_bytes + t_f16_bytes;

        GrWorkspace* ws_ptr = gr_workspace(cu_stream);
        if (ws_ptr) {
            GrWorkspace& ws = *ws_ptr;
            std::lock_guard<std::mutex> lock(ws.mu);
            void* base_ws = gr_ensure_workspace_locked(ws, need_bytes, cu_stream);
            if (base_ws) {
                uint8_t* ptr = reinterpret_cast<uint8_t*>(base_ws);
                half* norm_s_f16 = reinterpret_cast<half*>(ptr); ptr += norm_f16_bytes;
                int8_t* norm_s_i8 = reinterpret_cast<int8_t*>(ptr); ptr += norm_i8_bytes;
                half* norm_s_sc = reinterpret_cast<half*>(ptr); ptr += norm_sc_bytes;
                half* t_f16 = reinterpret_cast<half*>(ptr);

                size_t norm_smem = (size_t)(hc_mult + 32) * sizeof(float);
                gr_norm_quant_int8_kernel<<<(unsigned)rows, 128, norm_smem, cu_stream>>>(
                    streams_f32, (const half*)hc_norm_w,
                    norm_s_f16, norm_s_i8, norm_s_sc,
                    hidden_dim, hc_mult, rms_eps, k_pad, num_groups);
                if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

                dim3 down_grid((unsigned)((total_m + 3) / 4), (unsigned)rows, 1);
                gr_mix_down_int8_general_kernel<<<down_grid, 128, 0, cu_stream>>>(
                    norm_s_i8, norm_s_sc,
                    down_i8, (const half*)down_sc,
                    inject_i8, (const half*)inject_sc,
                    post_out, t_f16, (float*)dots_f32,
                    k_i32, k_pad, num_groups, hc_mult, lowrank, total_m, 1.0f / (float)hc_mult);
                if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

                return gr_launch_int8_up_general(
                    up_i8, up_sc, t_f16, norm_s_f16, (half*)mixed_f16,
                    rows, hidden_dim, hc_mult, lowrank, cu_stream);
            }
        }
    }

    size_t smem = (size_t)(((hc_mult + 17) & ~1) + lowrank) * sizeof(float);
    if (smem > 48000) {
        cudaFuncSetAttribute(gr_mix_int8_fallback_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    }
    gr_mix_int8_fallback_kernel<<<(unsigned)rows, 512, smem, cu_stream>>>(
        streams_f32, (const half*)hc_norm_w,
        down_i8, (const half*)down_sc,
        up_i8, (const half*)up_sc,
        inject_i8, (const half*)inject_sc,
        rms_eps, post_out, (half*)mixed_f16, (float*)dots_f32,
        hidden_dim, hc_mult, lowrank);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}
