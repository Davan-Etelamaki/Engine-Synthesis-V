#include "gr_mix_common.cuh"
#include "../common/es_pdl.cuh"

namespace {

constexpr float GR_LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float gr_ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__global__ void gr_norm_streams_to_f16_kernel(
    const float* __restrict__ streams_f32,
    const half* __restrict__ hc_norm_w,
    half* __restrict__ norm_s_f16,
    int32_t hidden_dim,
    int32_t hc_mult,
    float inv_hidden,
    float rms_eps)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_warps[32];
    int h = (int)blockIdx.x;
    int r = (int)blockIdx.y;
    if (h >= hc_mult) return;

    int tid = (int)threadIdx.x;
    int num_warps = (blockDim.x + 31) >> 5;
    int64_t offset = ((int64_t)r * hc_mult + h) * hidden_dim;
    const float* s_ptr = streams_f32 + offset;
    const half* nw_ptr = hc_norm_w ? (hc_norm_w + (int64_t)h * hidden_dim) : nullptr;
    half* dst_base = norm_s_f16;
    half* dst_ptr = dst_base + offset;

    bool vec4_s = ((hidden_dim & 3) == 0) && ((reinterpret_cast<uintptr_t>(s_ptr) & 15) == 0);
    float sq = 0.0f;
    if (vec4_s) {
        const float4* s4 = reinterpret_cast<const float4*>(s_ptr);
        int d4_lim = hidden_dim >> 2;
        for (int c = tid; c < d4_lim; c += blockDim.x) {
            float4 v = s4[c];
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
    } else {
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            float v = s_ptr[d];
            sq = fmaf(v, v, sq);
        }
    }
    float total_sq = gr_block_sum(sq, sh_warps, num_warps);
    float rmr = rsqrtf(fmaf(total_sq, inv_hidden, rms_eps));

    bool vec8_ok = ((hidden_dim & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(s_ptr) & 15) == 0) &&
                   ((reinterpret_cast<uintptr_t>(dst_ptr) & 15) == 0) &&
                   (!nw_ptr || ((reinterpret_cast<uintptr_t>(nw_ptr) & 15) == 0));

    if (vec8_ok) {
        const float4* s4 = reinterpret_cast<const float4*>(s_ptr);
        const uint4* nw8 = nw_ptr ? reinterpret_cast<const uint4*>(nw_ptr) : nullptr;
        uint4* dst8 = reinterpret_cast<uint4*>(dst_ptr);
        int d8_lim = hidden_dim >> 3;
        for (int c = tid; c < d8_lim; c += blockDim.x) {
            float4 v0 = s4[c << 1];
            float4 v1 = s4[(c << 1) + 1];
            half2 h0, h1, h2, h3;
            if (nw8) {
                uint4 nv = nw8[c];
                float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nv.x));
                float2 n1 = __half22float2(*reinterpret_cast<const half2*>(&nv.y));
                float2 n2 = __half22float2(*reinterpret_cast<const half2*>(&nv.z));
                float2 n3 = __half22float2(*reinterpret_cast<const half2*>(&nv.w));
                h0 = __floats2half2_rn(v0.x * rmr * (1.0f + n0.x), v0.y * rmr * (1.0f + n0.y));
                h1 = __floats2half2_rn(v0.z * rmr * (1.0f + n1.x), v0.w * rmr * (1.0f + n1.y));
                h2 = __floats2half2_rn(v1.x * rmr * (1.0f + n2.x), v1.y * rmr * (1.0f + n2.y));
                h3 = __floats2half2_rn(v1.z * rmr * (1.0f + n3.x), v1.w * rmr * (1.0f + n3.y));
            } else {
                h0 = __floats2half2_rn(v0.x * rmr, v0.y * rmr);
                h1 = __floats2half2_rn(v0.z * rmr, v0.w * rmr);
                h2 = __floats2half2_rn(v1.x * rmr, v1.y * rmr);
                h3 = __floats2half2_rn(v1.z * rmr, v1.w * rmr);
            }
            uint4 out;
            out.x = *reinterpret_cast<const uint32_t*>(&h0);
            out.y = *reinterpret_cast<const uint32_t*>(&h1);
            out.z = *reinterpret_cast<const uint32_t*>(&h2);
            out.w = *reinterpret_cast<const uint32_t*>(&h3);
            dst8[c] = out;
        }
    } else {
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            float nw = nw_ptr ? (1.0f + __half2float(nw_ptr[d])) : 1.0f;
            dst_ptr[d] = __float2half_rn(s_ptr[d] * rmr * nw);
        }
    }
    gr_pdl_trigger();
}

__global__ __launch_bounds__(128) void gr_mix_down_splitk_f16_kernel(
    const half* __restrict__ down_w,
    const half* __restrict__ inject_w,
    float* __restrict__ post_out,
    float* __restrict__ t_out,
    int32_t k_dim,
    int32_t hc_mult,
    int32_t lowrank,
    int32_t total_m,
    float inv_hc,
    GrStaticBufs bufs)
{
    es_internal::es_pdl_wait();
    int warp = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int num_warps = (int)(blockDim.x >> 5);
    int j = (int)blockIdx.x * num_warps + warp;
    int sk = (int)blockIdx.y;
    int r = (int)blockIdx.z;
    if (j < total_m) {
        const half* s_row = bufs.norm_s_f16 + (int64_t)r * k_dim;
        const half* w_row = (j < lowrank)
            ? (down_w + (int64_t)j * k_dim)
            : (inject_w + (int64_t)(j - lowrank) * k_dim);

        float f_acc = 0.0f;
        bool vec8_ok = ((k_dim & 7) == 0) &&
                       ((reinterpret_cast<uintptr_t>(s_row) & 15) == 0) &&
                       ((reinterpret_cast<uintptr_t>(w_row) & 15) == 0);
        if (vec8_ok) {
            int k8 = k_dim >> 3;
            int chunk = (k8 + GR_DECODE_SPLIT_K - 1) / GR_DECODE_SPLIT_K;
            int c_start = sk * chunk;
            int c_end = c_start + chunk;
            if (c_end > k8) c_end = k8;

            const uint4* s8 = reinterpret_cast<const uint4*>(s_row);
            const uint4* w8 = reinterpret_cast<const uint4*>(w_row);
            half2 z = __float2half2_rn(0.0f);
            half2 acc0 = z, acc1 = z, acc2 = z, acc3 = z;
            int it = 0;
            int c = c_start + lane;
            for (; c + 32 < c_end; c += 64) {
                uint4 sv0 = s8[c];
                uint4 wv0 = __ldcs(w8 + c);
                uint4 sv1 = s8[c + 32];
                uint4 wv1 = __ldcs(w8 + c + 32);
                acc0 = __hfma2(*reinterpret_cast<const half2*>(&sv0.x), *reinterpret_cast<const half2*>(&wv0.x), acc0);
                acc1 = __hfma2(*reinterpret_cast<const half2*>(&sv0.y), *reinterpret_cast<const half2*>(&wv0.y), acc1);
                acc2 = __hfma2(*reinterpret_cast<const half2*>(&sv0.z), *reinterpret_cast<const half2*>(&wv0.z), acc2);
                acc3 = __hfma2(*reinterpret_cast<const half2*>(&sv0.w), *reinterpret_cast<const half2*>(&wv0.w), acc3);
                acc0 = __hfma2(*reinterpret_cast<const half2*>(&sv1.x), *reinterpret_cast<const half2*>(&wv1.x), acc0);
                acc1 = __hfma2(*reinterpret_cast<const half2*>(&sv1.y), *reinterpret_cast<const half2*>(&wv1.y), acc1);
                acc2 = __hfma2(*reinterpret_cast<const half2*>(&sv1.z), *reinterpret_cast<const half2*>(&wv1.z), acc2);
                acc3 = __hfma2(*reinterpret_cast<const half2*>(&sv1.w), *reinterpret_cast<const half2*>(&wv1.w), acc3);
                it += 2;
                if ((it & 7) == 0) {
                    f_acc += gr_flush_hfma2_4(acc0, acc1, acc2, acc3);
                }
            }
            for (; c < c_end; c += 32) {
                uint4 sv = s8[c];
                uint4 wv = __ldcs(w8 + c);
                acc0 = __hfma2(*reinterpret_cast<const half2*>(&sv.x), *reinterpret_cast<const half2*>(&wv.x), acc0);
                acc1 = __hfma2(*reinterpret_cast<const half2*>(&sv.y), *reinterpret_cast<const half2*>(&wv.y), acc1);
                acc2 = __hfma2(*reinterpret_cast<const half2*>(&sv.z), *reinterpret_cast<const half2*>(&wv.z), acc2);
                acc3 = __hfma2(*reinterpret_cast<const half2*>(&sv.w), *reinterpret_cast<const half2*>(&wv.w), acc3);
                if ((++it & 7) == 0) {
                    f_acc += gr_flush_hfma2_4(acc0, acc1, acc2, acc3);
                }
            }
            if (it & 7) {
                f_acc += gr_flush_hfma2_4(acc0, acc1, acc2, acc3);
            }
        } else {
            int chunk = (k_dim + GR_DECODE_SPLIT_K - 1) / GR_DECODE_SPLIT_K;
            int k_start = sk * chunk;
            int k_end = k_start + chunk;
            if (k_end > k_dim) k_end = k_dim;
            for (int k = k_start + lane; k < k_end; k += 32) {
                f_acc = fmaf(__half2float(s_row[k]), __half2float(w_row[k]), f_acc);
            }
        }

        f_acc = gr_warp_sum(f_acc);
        if (lane == 0) {
            int64_t row_part_off = (int64_t)r * GR_DECODE_SPLIT_K * total_m;
            bufs.down_partials[row_part_off + (int64_t)sk * total_m + j] = f_acc;
            int done_idx = r * total_m + j;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            int old_done;
            asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], %2;\n"
                         : "=r"(old_done)
                         : "l"(&bufs.splitk_done[done_idx]), "r"(1)
                         : "memory");
            int done = old_done + 1;
#else
            __threadfence();
            int done = atomicAdd(&bufs.splitk_done[done_idx], 1) + 1;
#endif
            if (done == GR_DECODE_SPLIT_K) {
                atomicExch(&bufs.splitk_done[done_idx], 0);
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 700
                __threadfence();
#endif
                float dot = 0.0f;
                #pragma unroll
                for (int s = 0; s < GR_DECODE_SPLIT_K; ++s) {
                    dot += __ldcg(&bufs.down_partials[row_part_off + (int64_t)s * total_m + j]);
                }
                float scaled = dot * inv_hc;
                if (j < lowrank) {
                    float t_val = __fdividef(scaled, 1.0f + gr_ex2_approx(-scaled * GR_LOG2E));
                    bufs.t_f16[(int64_t)r * lowrank + j] = __float2half_rn(t_val);
                    if (t_out) t_out[(int64_t)r * lowrank + j] = t_val;
                } else if (post_out) {
                    post_out[(int64_t)r * hc_mult + (j - lowrank)] = __fdividef(2.0f, 1.0f + gr_ex2_approx(-scaled * GR_LOG2E));
                }
            }
        }
    }
    gr_pdl_trigger();
}

__global__ __launch_bounds__(64) void gr_mix_up_decode_f16_kernel(
    const half* __restrict__ up_w,
    half* __restrict__ mixed_f16,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank,
    float inv_hc,
    GrStaticBufs bufs)
{
    es_internal::es_pdl_wait();
    __shared__ alignas(16) half sh_t[GR_DECODE_MAX_M];

    int tid = (int)threadIdx.x;
    int r = (int)blockIdx.y;
    const half* t_src = bufs.t_f16 + (int64_t)r * lowrank;

    if (((lowrank & 7) == 0) && ((reinterpret_cast<uintptr_t>(t_src) & 15) == 0)) {
        int lr8 = lowrank >> 3;
        const uint4* src8 = reinterpret_cast<const uint4*>(t_src);
        uint4* dst8 = reinterpret_cast<uint4*>(sh_t);
        for (int i = tid; i < lr8; i += (int)blockDim.x) {
            dst8[i] = src8[i];
        }
    } else if (((lowrank & 1) == 0) && ((reinterpret_cast<uintptr_t>(t_src) & 3) == 0)) {
        int lr2 = lowrank >> 1;
        const half2* src2 = reinterpret_cast<const half2*>(t_src);
        half2* dst2 = reinterpret_cast<half2*>(sh_t);
        for (int i = tid; i < lr2; i += (int)blockDim.x) {
            dst2[i] = src2[i];
        }
    } else {
        for (int i = tid; i < lowrank; i += (int)blockDim.x) {
            sh_t[i] = t_src[i];
        }
    }
    __syncthreads();

    // 8-lane sub-warps per output d (8 outputs/CTA for 64 threads).
    int subwarp = tid >> 3;
    int slane = tid & 7;
    int d = (int)blockIdx.x * 8 + subwarp;
    bool valid_d = (d < hidden_dim);

    bool vec8_lr = ((lowrank & 7) == 0) && ((reinterpret_cast<uintptr_t>(up_w) & 15) == 0);
    bool vec2_lr = ((lowrank & 1) == 0) && ((reinterpret_cast<uintptr_t>(up_w) & 3) == 0);
    int lr8 = lowrank >> 3;
    int lr2 = lowrank >> 1;
    const half* norm_s_row = bufs.norm_s_f16 + (int64_t)r * hc_mult * hidden_dim;
    float mixed_sum = 0.0f;
    half2 z = __float2half2_rn(0.0f);

    for (int32_t h = 0; h < hc_mult; ++h) {
        float g_acc = 0.0f;
        if (valid_d) {
            const half* up_row = up_w + ((int64_t)h * hidden_dim + d) * lowrank;
            if (vec8_lr) {
                const uint4* u8 = reinterpret_cast<const uint4*>(up_row);
                const uint4* t8 = reinterpret_cast<const uint4*>(sh_t);
                half2 acc0 = z, acc1 = z, acc2 = z, acc3 = z;
                if (lr8 <= 64) {
                    int i = slane;
                    for (; i + 8 < lr8; i += 16) {
                        uint4 uv0 = __ldcs(u8 + i);
                        uint4 tv0 = t8[i];
                        uint4 uv1 = __ldcs(u8 + i + 8);
                        uint4 tv1 = t8[i + 8];
                        acc0 = __hfma2(*reinterpret_cast<const half2*>(&tv0.x), *reinterpret_cast<const half2*>(&uv0.x), acc0);
                        acc1 = __hfma2(*reinterpret_cast<const half2*>(&tv0.y), *reinterpret_cast<const half2*>(&uv0.y), acc1);
                        acc2 = __hfma2(*reinterpret_cast<const half2*>(&tv0.z), *reinterpret_cast<const half2*>(&uv0.z), acc2);
                        acc3 = __hfma2(*reinterpret_cast<const half2*>(&tv0.w), *reinterpret_cast<const half2*>(&uv0.w), acc3);
                        acc0 = __hfma2(*reinterpret_cast<const half2*>(&tv1.x), *reinterpret_cast<const half2*>(&uv1.x), acc0);
                        acc1 = __hfma2(*reinterpret_cast<const half2*>(&tv1.y), *reinterpret_cast<const half2*>(&uv1.y), acc1);
                        acc2 = __hfma2(*reinterpret_cast<const half2*>(&tv1.z), *reinterpret_cast<const half2*>(&uv1.z), acc2);
                        acc3 = __hfma2(*reinterpret_cast<const half2*>(&tv1.w), *reinterpret_cast<const half2*>(&uv1.w), acc3);
                    }
                    for (; i < lr8; i += 8) {
                        uint4 uv = __ldcs(u8 + i);
                        uint4 tv = t8[i];
                        acc0 = __hfma2(*reinterpret_cast<const half2*>(&tv.x), *reinterpret_cast<const half2*>(&uv.x), acc0);
                        acc1 = __hfma2(*reinterpret_cast<const half2*>(&tv.y), *reinterpret_cast<const half2*>(&uv.y), acc1);
                        acc2 = __hfma2(*reinterpret_cast<const half2*>(&tv.z), *reinterpret_cast<const half2*>(&uv.z), acc2);
                        acc3 = __hfma2(*reinterpret_cast<const half2*>(&tv.w), *reinterpret_cast<const half2*>(&uv.w), acc3);
                    }
                    g_acc = gr_flush_hfma2_4(acc0, acc1, acc2, acc3);
                } else {
                    int it = 0;
                    for (int i = slane; i < lr8; i += 8) {
                        uint4 uv = __ldcs(u8 + i);
                        uint4 tv = t8[i];
                        acc0 = __hfma2(*reinterpret_cast<const half2*>(&tv.x), *reinterpret_cast<const half2*>(&uv.x), acc0);
                        acc1 = __hfma2(*reinterpret_cast<const half2*>(&tv.y), *reinterpret_cast<const half2*>(&uv.y), acc1);
                        acc2 = __hfma2(*reinterpret_cast<const half2*>(&tv.z), *reinterpret_cast<const half2*>(&uv.z), acc2);
                        acc3 = __hfma2(*reinterpret_cast<const half2*>(&tv.w), *reinterpret_cast<const half2*>(&uv.w), acc3);
                        if ((++it & 7) == 0) {
                            g_acc += gr_flush_hfma2_4(acc0, acc1, acc2, acc3);
                        }
                    }
                    if (it & 7) {
                        g_acc += gr_flush_hfma2_4(acc0, acc1, acc2, acc3);
                    }
                }
            } else if (vec2_lr) {
                const half2* u2 = reinterpret_cast<const half2*>(up_row);
                const half2* t2 = reinterpret_cast<const half2*>(sh_t);
                half2 acc = z;
                int it = 0;
                for (int i = slane; i < lr2; i += 8) {
                    acc = __hfma2(t2[i], u2[i], acc);
                    if ((++it & 7) == 0) {
                        float2 f = __half22float2(acc);
                        g_acc += f.x + f.y;
                        acc = z;
                    }
                }
                if (it & 7) {
                    float2 f = __half22float2(acc);
                    g_acc += f.x + f.y;
                }
            } else {
                for (int i = slane; i < lowrank; i += 8) {
                    g_acc = fmaf(__half2float(sh_t[i]), __half2float(up_row[i]), g_acc);
                }
            }
        }
        g_acc = gr_subwarp8_sum(g_acc);
        if (valid_d && slane == 0) {
            float gate = __fdividef(1.0f, 1.0f + gr_ex2_approx(-g_acc * GR_LOG2E));
            float normed = __half2float(norm_s_row[(int64_t)h * hidden_dim + d]);
            mixed_sum = fmaf(gate, normed, mixed_sum);
        }
    }

    // 1-sync epilogue: pack 4 sub-warp outputs per warp via warp shuffle (no sh_out, no 2nd __syncthreads).
    uint16_t out_bits = 0;
    if (valid_d && slane == 0) {
        half h_val = __float2half_rn(mixed_sum * inv_hc);
        out_bits = *reinterpret_cast<const uint16_t*>(&h_val);
    }
    uint32_t v0 = __shfl_sync(0xFFFFFFFFu, (uint32_t)out_bits, 0);
    uint32_t v1 = __shfl_sync(0xFFFFFFFFu, (uint32_t)out_bits, 8);
    uint32_t v2 = __shfl_sync(0xFFFFFFFFu, (uint32_t)out_bits, 16);
    uint32_t v3 = __shfl_sync(0xFFFFFFFFu, (uint32_t)out_bits, 24);

    int warp = tid >> 5;
    int lane = tid & 31;
    int d_warp = (int)blockIdx.x * 8 + warp * 4;
    half* dst_warp = mixed_f16 + (int64_t)r * hidden_dim + d_warp;
    if (d_warp + 4 <= hidden_dim && ((reinterpret_cast<uintptr_t>(dst_warp) & 7) == 0)) {
        if (lane == 0) {
            uint2 packed;
            packed.x = v0 | (v1 << 16);
            packed.y = v2 | (v3 << 16);
            *reinterpret_cast<uint2*>(dst_warp) = packed;
        }
    } else if (valid_d && slane == 0) {
        half h_val = *reinterpret_cast<const half*>(&out_bits);
        mixed_f16[(int64_t)r * hidden_dim + d] = h_val;
    }
    gr_pdl_trigger();
}

}  // namespace

es_status_t gr_launch_norm_streams_to_f16(
    const float* streams_f32, const void* hc_norm_w, half* norm_s_f16,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, float rms_eps,
    cudaStream_t stream)
{
    dim3 norm_grid((unsigned)hc_mult, (unsigned)rows, 1);
    gr_norm_streams_to_f16_kernel<<<norm_grid, 256, 0, stream>>>(
        streams_f32, (const half*)hc_norm_w, norm_s_f16, hidden_dim, hc_mult,
        1.0f / (float)hidden_dim, rms_eps);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t gr_launch_decode_fast_path(
    const float* streams_f32, const void* hc_norm_w, const void* down_w,
    const void* up_w, const void* inject_w, float rms_eps, float* post_out,
    void* mixed_f16, float* t_out, int32_t rows, int32_t hidden_dim,
    int32_t hc_mult, int32_t lowrank, cudaStream_t cu_stream)
{
    int32_t total_m = lowrank + (inject_w && post_out ? hc_mult : 0);
    int32_t k_hc = hc_mult * hidden_dim;
    float inv_hidden = 1.0f / (float)hidden_dim;
    float inv_hc = 1.0f / (float)hc_mult;
    GrStaticBufs bufs = get_gr_static_bufs(cu_stream);
    if (bufs.norm_s_f16 == nullptr || bufs.down_partials == nullptr ||
        bufs.t_f16 == nullptr || bufs.inject_f32 == nullptr ||
        bufs.splitk_done == nullptr) {
        return ES_ERR_CUDA;
    }

    // Step A: Normalize streams into static norm_s_f16 arena.
    dim3 norm_grid((unsigned)hc_mult, (unsigned)rows, 1);
    if (launch_kernel_pdl(
            gr_norm_streams_to_f16_kernel, norm_grid, dim3(256), 0, cu_stream,
            streams_f32, (const half*)hc_norm_w, bufs.norm_s_f16, hidden_dim, hc_mult, inv_hidden, rms_eps) != cudaSuccess) {
        return ES_ERR_CUDA;
    }

    // Step B: Split-K (4) down + optional inject GEMV with fused atomic finalize.
    dim3 splitk_grid((unsigned)((total_m + 3) / 4), (unsigned)GR_DECODE_SPLIT_K, (unsigned)rows);
    if (launch_kernel_pdl(
            gr_mix_down_splitk_f16_kernel, splitk_grid, dim3(128), 0, cu_stream,
            (const half*)down_w, (const half*)inject_w, post_out, t_out,
            k_hc, hc_mult, lowrank, total_m, inv_hc, bufs) != cudaSuccess) {
        return ES_ERR_CUDA;
    }

    // Step C: Up GEMV with 8-lane sub-warps reading vectorized sh_t + pre-normalized norm_s_f16.
    dim3 up_grid((unsigned)((hidden_dim + 7) / 8), (unsigned)rows, 1);
    return launch_kernel_pdl(
               gr_mix_up_decode_f16_kernel, up_grid, dim3(64), 0, cu_stream,
               (const half*)up_w, (half*)mixed_f16, hidden_dim, hc_mult, lowrank, inv_hc, bufs) == cudaSuccess
               ? ES_OK : ES_ERR_CUDA;
}
