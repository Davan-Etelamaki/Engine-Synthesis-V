// Grouped FP16 cuBLAS prefill path and batch gather/SwiGLU/scatter kernels.

#include "moe_runtime_internal.cuh"
#include <stdio.h>
#include <stdlib.h>

namespace {

__device__ __forceinline__ int moe_find_batch_expert(
    const int32_t* __restrict__ loc_off, int32_t B, int32_t p_loc)
{
    int lo = 0;
    int hi = B;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (loc_off[mid] <= p_loc) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// Gather hidden_f16 rows for a batch of B active experts and apply per-expert suh + FWHT-128.
// Grid: ((hidden_dim + 127) / 128, (batch_pairs + 3) / 4, 1), block: 128 (4 warps/CTA).
__global__ __launch_bounds__(128)
void moe_gather_had_batch_kernel(
    const half* __restrict__ hidden_f16,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ d_batch_eids,
    const int32_t* __restrict__ d_batch_pair_off,
    const int32_t* __restrict__ d_batch_loc_off,
    const void* const* __restrict__ d_suh_arr,
    half* __restrict__ x_buf,
    int32_t B,
    int32_t batch_pairs,
    int32_t hidden_dim,
    int32_t top_k)
{
    constexpr float r_scale = 0.088388347648f;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t p_loc = (int32_t)blockIdx.y * 4 + warp;
    if (p_loc >= batch_pairs) return;

    const int b = moe_find_batch_expert(d_batch_loc_off, B, p_loc);
    const int32_t eid = d_batch_eids[b];
    const int32_t global_pos = d_batch_pair_off[b] + (p_loc - d_batch_loc_off[b]);
    const int32_t pair = sorted_pairs[global_pos];
    const int32_t row = pair / top_k;
    const int koff = (int)blockIdx.x * 128;

    const half* suh = d_suh_arr ? (const half*)d_suh_arr[eid] : nullptr;
    const half* src = hidden_f16 + (int64_t)row * hidden_dim + koff;
    half* dst = x_buf + (int64_t)p_loc * hidden_dim + koff;

    if (suh) {
        es_half4 v = ((const es_half4*)src)[lane];
        es_half4 s = ((const es_half4*)(suh + koff))[lane];
        v.x = __hmul2(v.x, s.x);
        v.y = __hmul2(v.y, s.y);
        float v0 = __half2float(__low2half(v.x)), v1 = __half2float(__high2half(v.x));
        float v2 = __half2float(__low2half(v.y)), v3 = __half2float(__high2half(v.y));
        float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
        float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
        es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
        v.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
        v.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
        ((es_half4*)dst)[lane] = v;
    } else if (koff + lane * 4 < hidden_dim) {
        ((es_half4*)dst)[lane] = ((const es_half4*)src)[lane];
    }
}

// Fused gate_svh FWHT-128 + up_svh FWHT-128 + SwiGLU + down_suh FWHT-128 (FP32 in -> FP16 out).
// Grid: ((inter_dim + 127) / 128, (batch_pairs + 3) / 4, 1), block: 128 (4 warps/CTA).
__global__ __launch_bounds__(128)
void moe_svh_swiglu_dsuh_batch_kernel(
    const float* __restrict__ gate_in,
    const float* __restrict__ up_in,
    half* __restrict__ down_in_f16,
    const int32_t* __restrict__ d_batch_eids,
    const int32_t* __restrict__ d_batch_loc_off,
    const void* const* __restrict__ d_gate_svh,
    const void* const* __restrict__ d_up_svh,
    const void* const* __restrict__ d_down_suh,
    int32_t B,
    int32_t batch_pairs,
    int32_t inter_dim)
{
    constexpr float r_scale = 0.088388347648f;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t p_loc = (int32_t)blockIdx.y * 4 + warp;
    if (p_loc >= batch_pairs) return;

    const int b = moe_find_batch_expert(d_batch_loc_off, B, p_loc);
    const int32_t eid = d_batch_eids[b];
    const int n0 = (int)blockIdx.x * 128;

    const half* g_svh = d_gate_svh ? (const half*)d_gate_svh[eid] : nullptr;
    const half* u_svh = d_up_svh ? (const half*)d_up_svh[eid] : nullptr;
    const half* d_suh = d_down_suh ? (const half*)d_down_suh[eid] : nullptr;

    const float* g_ptr = gate_in + (int64_t)p_loc * inter_dim + n0;
    const float* u_ptr = up_in + (int64_t)p_loc * inter_dim + n0;
    half* out_ptr = down_in_f16 + (int64_t)p_loc * inter_dim + n0;

    const bool valid = (n0 + lane * 4 < inter_dim);
    float4 vg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 vu = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (valid) {
        vg = reinterpret_cast<const float4*>(g_ptr)[lane];
        vu = reinterpret_cast<const float4*>(u_ptr)[lane];
    }

    float g0 = vg.x, g1 = vg.y, g2 = vg.z, g3 = vg.w;
    if (g_svh) {
        float s0 = g0 + g1, d0 = g0 - g1, s1 = g2 + g3, d1 = g2 - g3;
        float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
        es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
        es_half4 sc = ((const es_half4*)(g_svh + n0))[lane];
        float2 sc0 = __half22float2(sc.x);
        float2 sc1 = __half22float2(sc.y);
        g0 = (h0 * r_scale) * sc0.x;
        g1 = (h1 * r_scale) * sc0.y;
        g2 = (h2 * r_scale) * sc1.x;
        g3 = (h3 * r_scale) * sc1.y;
    }

    float u0 = vu.x, u1 = vu.y, u2 = vu.z, u3 = vu.w;
    if (u_svh) {
        float s0 = u0 + u1, d0 = u0 - u1, s1 = u2 + u3, d1 = u2 - u3;
        float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
        es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
        es_half4 sc = ((const es_half4*)(u_svh + n0))[lane];
        float2 sc0 = __half22float2(sc.x);
        float2 sc1 = __half22float2(sc.y);
        u0 = (h0 * r_scale) * sc0.x;
        u1 = (h1 * r_scale) * sc0.y;
        u2 = (h2 * r_scale) * sc1.x;
        u3 = (h3 * r_scale) * sc1.y;
    }

    float a0 = (g0 / (1.0f + expf(-g0))) * u0;
    float a1 = (g1 / (1.0f + expf(-g1))) * u1;
    float a2 = (g2 / (1.0f + expf(-g2))) * u2;
    float a3 = (g3 / (1.0f + expf(-g3))) * u3;

    es_half4 va;
    if (d_suh) {
        es_half4 sc = ((const es_half4*)(d_suh + n0))[lane];
        float2 sc0 = __half22float2(sc.x);
        float2 sc1 = __half22float2(sc.y);
        float v0 = a0 * sc0.x, v1 = a1 * sc0.y, v2 = a2 * sc1.x, v3 = a3 * sc1.y;
        float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
        float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
        es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
        va.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
        va.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
    } else {
        va.x = __floats2half2_rn(a0, a1);
        va.y = __floats2half2_rn(a2, a3);
    }

    if (valid) {
        ((es_half4*)out_ptr)[lane] = va;
    }
}

// Fused down_svh FWHT-128 + routing weight multiply + FP32 atomicAdd scatter into out_f32.
// Grid: ((hidden_dim + 511) / 512, batch_pairs, 1), block: 128 (4 warps/CTA along hidden_dim).
__global__ __launch_bounds__(128)
void moe_svh_scatter_add_batch_kernel(
    const float* __restrict__ down_out,
    const float* __restrict__ d_weights,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ d_batch_eids,
    const int32_t* __restrict__ d_batch_pair_off,
    const int32_t* __restrict__ d_batch_loc_off,
    const void* const* __restrict__ d_down_svh,
    float* __restrict__ out_f32,
    int32_t B,
    int32_t batch_pairs,
    int32_t hidden_dim,
    int32_t top_k,
    half* __restrict__ det_partials = nullptr)
{
    constexpr float r_scale = 0.088388347648f;
    const int32_t p_loc = (int32_t)blockIdx.x;
    if (p_loc >= batch_pairs) return;

    __shared__ int32_t sh_pair;
    __shared__ int32_t sh_row;
    __shared__ float sh_rw;
    __shared__ const half* sh_d_svh;
    if (threadIdx.x == 0) {
        const int b = moe_find_batch_expert(d_batch_loc_off, B, p_loc);
        const int32_t eid = d_batch_eids[b];
        const int32_t global_pos = d_batch_pair_off[b] + (p_loc - d_batch_loc_off[b]);
        const int32_t pair = sorted_pairs[global_pos];
        sh_pair = pair;
        sh_row = ((top_k & (top_k - 1)) == 0) ? (pair >> (__ffs(top_k) - 1)) : (pair / top_k);
        sh_rw = d_weights[pair];
        sh_d_svh = d_down_svh ? (const half*)d_down_svh[eid] : nullptr;
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = ((int)blockIdx.y * 4 + warp) * 128;
    if (n0 >= hidden_dim) return;

    const int32_t row = sh_row;
    const float rw = sh_rw;
    const half* d_svh = sh_d_svh;
    const float* src = down_out + (int64_t)p_loc * hidden_dim + n0;

    if (n0 + 128 <= hidden_dim) {
        float4 vd = reinterpret_cast<const float4*>(src)[lane];
        float d0 = vd.x, d1 = vd.y, d2 = vd.z, d3 = vd.w;

        if (d_svh) {
            float s0 = d0 + d1, df0 = d0 - d1, s1 = d2 + d3, df1 = d2 - d3;
            float h0 = s0 + s1, h1 = df0 + df1, h2 = s0 - s1, h3 = df0 - df1;
            es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
            es_half4 sc = es_load_128_half_warp(d_svh + n0, lane);
            float2 sc0 = __half22float2(sc.x);
            float2 sc1 = __half22float2(sc.y);
            const float rws = rw * r_scale;
            d0 = (h0 * rws) * sc0.x;
            d1 = (h1 * rws) * sc0.y;
            d2 = (h2 * rws) * sc1.x;
            d3 = (h3 * rws) * sc1.y;
        } else {
            d0 *= rw;
            d1 *= rw;
            d2 *= rw;
            d3 *= rw;
        }

        if (det_partials != nullptr) {
            half* det_dp = det_partials + (int64_t)sh_pair * hidden_dim + n0 + lane * 4;
            es_half4 h;
            h.x = __floats2half2_rn(d0, d1);
            h.y = __floats2half2_rn(d2, d3);
            if ((((uintptr_t)det_dp) & 7) == 0) {
                *reinterpret_cast<es_half4*>(det_dp) = h;
            } else {
                det_dp[0] = __low2half(h.x);
                det_dp[1] = __high2half(h.x);
                det_dp[2] = __low2half(h.y);
                det_dp[3] = __high2half(h.y);
            }
        } else {
            float* row_dst = out_f32 + (int64_t)row * hidden_dim + n0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            float* dp = row_dst + lane * 4;
            if ((((uintptr_t)dp) & 15u) == 0u) {
                asm volatile(
                    "red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n"
                    :: "l"(dp), "f"(d0), "f"(d1), "f"(d2), "f"(d3)
                    : "memory");
            } else {
                atomicAdd(dp + 0, d0);
                atomicAdd(dp + 1, d1);
                atomicAdd(dp + 2, d2);
                atomicAdd(dp + 3, d3);
            }
#else
            __shared__ float sh_out[4][129]; // +1 pad avoids 32-bank stride
            sh_out[warp][lane * 4 + 0] = d0;
            sh_out[warp][lane * 4 + 1] = d1;
            sh_out[warp][lane * 4 + 2] = d2;
            sh_out[warp][lane * 4 + 3] = d3;
            __syncwarp();
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int col = i * 32 + lane;
                atomicAdd(row_dst + col, sh_out[warp][col]);
            }
#endif
        }
    } else if (n0 + lane * 4 < hidden_dim) {
        float4 vd = reinterpret_cast<const float4*>(src)[lane];
        float2 v01 = make_float2(vd.x, vd.y);
        float2 v23 = make_float2(vd.z, vd.w);
        if (det_partials != nullptr) {
            half* dp = det_partials + (int64_t)sh_pair * hidden_dim + n0 + lane * 4;
            if (n0 + lane * 4 + 4 <= hidden_dim && ((((uintptr_t)dp) & 7) == 0)) {
                es_half4 h;
                h.x = __floats2half2_rn(rw * v01.x, rw * v01.y);
                h.y = __floats2half2_rn(rw * v23.x, rw * v23.y);
                *reinterpret_cast<es_half4*>(dp) = h;
            } else {
                const int col = n0 + lane * 4;
                if (col + 0 < hidden_dim) dp[0] = __float2half_rn(rw * v01.x);
                if (col + 1 < hidden_dim) dp[1] = __float2half_rn(rw * v01.y);
                if (col + 2 < hidden_dim) dp[2] = __float2half_rn(rw * v23.x);
                if (col + 3 < hidden_dim) dp[3] = __float2half_rn(rw * v23.y);
            }
        } else {
            float* dp = out_f32 + (int64_t)row * hidden_dim + n0 + lane * 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            if (n0 + lane * 4 + 4 <= hidden_dim && ((((uintptr_t)dp) & 7) == 0)) {
                const float r0 = rw * v01.x;
                const float r1 = rw * v01.y;
                const float r2 = rw * v23.x;
                const float r3 = rw * v23.y;
                asm volatile(
                    "red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n"
                    :: "l"(dp), "f"(r0), "f"(r1)
                    : "memory");
                asm volatile(
                    "red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n"
                    :: "l"(dp + 2), "f"(r2), "f"(r3)
                    : "memory");
            } else {
                const int col = n0 + lane * 4;
                if (col + 0 < hidden_dim) atomicAdd(dp + 0, rw * v01.x);
                if (col + 1 < hidden_dim) atomicAdd(dp + 1, rw * v01.y);
                if (col + 2 < hidden_dim) atomicAdd(dp + 2, rw * v23.x);
                if (col + 3 < hidden_dim) atomicAdd(dp + 3, rw * v23.y);
            }
#else
            const int col = n0 + lane * 4;
            if (col + 0 < hidden_dim) atomicAdd(dp + 0, rw * v01.x);
            if (col + 1 < hidden_dim) atomicAdd(dp + 1, rw * v01.y);
            if (col + 2 < hidden_dim) atomicAdd(dp + 2, rw * v23.x);
            if (col + 3 < hidden_dim) atomicAdd(dp + 3, rw * v23.y);
#endif
        }
    }
}

// Padded strided-batched FP8 MoE kernels:
// Data layout per batch: [B, N_pad, dim] where active rows for expert b are r in [0, d_batch_counts[b]).

// Compute global absmax of hidden_f16 and active experts' gate_suh / up_suh once per layer.
// d_fp8_scales layout:
//   [0]=h_amax(u32), [1]=scale_gate(f32), [2]=g_suh_amax(u32), [3]=scale_up(f32),
//   [4]=act_amax(u32), [5]=scale_act(f32), [6]=scale_w(1.0f), [7]=u_suh_amax(u32).

#if defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120600
static es_internal_moe_rt::MoeCublasHostState g_moe_cublas_host_arr[16];
#endif

template <int cb>
static bool try_moe_exl3_grouped_cublas(
    cudaStream_t stream,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    half* out_f16,
    int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    int32_t gate_up_bpw, int32_t down_bpw,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw, const uint8_t* d_down_bpw,
    cudaError_t* out_err)
{
#if defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120600
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return false;
    }

    const size_t recon_max_bytes = es_internal::get_recon_f16_max_bytes();
    const size_t w_elems = (size_t)hidden_dim * (size_t)inter_dim;
    const size_t w_bytes = w_elems * sizeof(half);
    if (w_bytes == 0 || w_bytes > recon_max_bytes) {
        return false;
    }
    constexpr int MAX_BATCH_EXPERTS = 64;
    int max_B = (int)(recon_max_bytes / w_bytes);
    if (max_B > MAX_BATCH_EXPERTS) max_B = MAX_BATCH_EXPERTS;
    if (max_B < 1) return false;

    cublasHandle_t cublas_h = es_internal::get_es_cublas_handle(stream);
    if (!cublas_h) return false;

    MoeRuntimeWorkspace* ws_p = es_internal_moe_rt::get_moe_ws(stream);
    if (!ws_p) return false;
    MoeRuntimeWorkspace& ws = *ws_p;
    es_internal_moe_rt::MoeCublasHostState& ch = es_internal_moe_rt::get_moe_cublas_host();
    if (!ch.ensure_init()) return false;
    es_internal_moe_rt::MoeCublasPinnedHost* ph = ch.pinned;

    if (cudaMemcpyAsync(ph->counts, ws.counts, MOE_MAX_EXPERTS * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaEventRecord(ch.counts_ev, stream) != cudaSuccess ||
        cudaEventSynchronize(ch.counts_ev) != cudaSuccess) {
        return false;
    }

    const size_t out_elems = (size_t)rows * (size_t)hidden_dim;

    int32_t h_offsets[MOE_MAX_EXPERTS + 1];
    int32_t active_eids[MOE_MAX_EXPERTS];
    int32_t num_active = 0;
    int32_t off_acc = 0;
    for (int32_t e = 0; e < MOE_MAX_EXPERTS; ++e) {
        h_offsets[e] = off_acc;
        int32_t c = ph->counts[e];
        if (c > 0) {
            active_eids[num_active++] = e;
            off_acc += c;
        }
    }
    h_offsets[MOE_MAX_EXPERTS] = off_acc;

    if (num_active == 0) {
        es_internal_moe_rt::launch_moe_f32_to_f16_vec4(ws.out_f32, out_f16, out_elems, stream);
        *out_err = cudaGetLastError();
        return true;
    }

    if (ch.h2d_recorded) {
        if (cudaEventSynchronize(ch.h2d_ev) != cudaSuccess) {
            return false;
        }
    }

    struct BatchInfo {
        int32_t exp_start;
        int32_t exp_count;
        int32_t loc_off_base;
        int32_t batch_pairs;
    };
    BatchInfo batches[MOE_MAX_EXPERTS];
    int32_t num_batches = 0;
    int32_t peak_B = 0;
    int32_t peak_batch_pairs = 0;

    int32_t* h_eids = ph->eids;
    int32_t* h_pair_off = ph->pair_off;
    int32_t* h_loc_off = ph->loc_off;
    int32_t loc_cursor = 0;

    const int32_t batch_pairs_target = (recon_max_bytes >= (256ULL << 20)) ? 16384 : 4096;
    int32_t idx = 0;
    while (idx < num_active) {
        int32_t b_start = idx;
        int32_t b_cnt = 0;
        int32_t b_pairs = 0;
        int32_t lo_base = loc_cursor;
        h_loc_off[loc_cursor++] = 0;
        while (idx < num_active && b_cnt < max_B) {
            int32_t e = active_eids[idx];
            int32_t c = ph->counts[e];
            if (b_cnt > 0 && b_pairs + c > batch_pairs_target) {
                break;
            }
            h_eids[idx] = e;
            h_pair_off[idx] = h_offsets[e];
            b_pairs += c;
            h_loc_off[loc_cursor++] = b_pairs;
            ++b_cnt;
            ++idx;
        }
        batches[num_batches++] = BatchInfo{b_start, b_cnt, lo_base, b_pairs};
        if (b_cnt > peak_B) peak_B = b_cnt;
        if (b_pairs > peak_batch_pairs) peak_batch_pairs = b_pairs;
    }

    half* w_recon = es_internal::get_recon_f16_scratch((size_t)peak_B * w_bytes, stream);
    if (!w_recon) return false;

    const size_t need_x_halfs = (size_t)2 * (size_t)peak_batch_pairs * (size_t)hidden_dim;
    const size_t need_inter_halfs = (size_t)5 * (size_t)peak_batch_pairs * (size_t)inter_dim;
    if (ws.ensure_cublas_batch(need_x_halfs, need_inter_halfs, stream) != cudaSuccess) {
        return false;
    }

    half* x_buf = ws.cublas_x_buf;
    float* down_out_f32 = reinterpret_cast<float*>(ws.cublas_x_buf);
    float* gate_out_f32 = reinterpret_cast<float*>(ws.cublas_inter_buf);
    float* up_out_f32 = reinterpret_cast<float*>(ws.cublas_inter_buf + (size_t)2 * (size_t)peak_batch_pairs * (size_t)inter_dim);
    half* act_out_f16 = ws.cublas_inter_buf + (size_t)4 * (size_t)peak_batch_pairs * (size_t)inter_dim;

    void** h_ptr_w = ph->ptr_w;
    void** h_ptr_x = ph->ptr_x;
    void** h_ptr_gate = ph->ptr_gate;
    void** h_ptr_up = ph->ptr_up;
    void** h_ptr_act = ph->ptr_act;
    void** h_ptr_down = ph->ptr_down;
    for (int32_t b = 0; b < num_batches; ++b) {
        const BatchInfo& bi = batches[b];
        for (int32_t i = 0; i < bi.exp_count; ++i) {
            int32_t g_i = bi.exp_start + i;
            int32_t loc = h_loc_off[bi.loc_off_base + i];
            h_ptr_w[g_i] = (void*)(w_recon + (size_t)i * w_elems);
            h_ptr_x[g_i] = (void*)(x_buf + (size_t)loc * (size_t)hidden_dim);
            h_ptr_gate[g_i] = (void*)(gate_out_f32 + (size_t)loc * (size_t)inter_dim);
            h_ptr_up[g_i] = (void*)(up_out_f32 + (size_t)loc * (size_t)inter_dim);
            h_ptr_act[g_i] = (void*)(act_out_f16 + (size_t)loc * (size_t)inter_dim);
            h_ptr_down[g_i] = (void*)(down_out_f32 + (size_t)loc * (size_t)hidden_dim);
        }
    }

    if (cudaMemcpyAsync(ws.d_batch_eids, h_eids, (size_t)num_active * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(ws.d_batch_pair_off, h_pair_off, (size_t)num_active * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(ws.d_batch_loc_off, h_loc_off, (size_t)loc_cursor * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(ws.d_ptr_w, h_ptr_w, (size_t)num_active * sizeof(void*),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(ws.d_ptr_x, h_ptr_x, (size_t)num_active * sizeof(void*),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(ws.d_ptr_gate, h_ptr_gate, (size_t)num_active * sizeof(void*),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(ws.d_ptr_up, h_ptr_up, (size_t)num_active * sizeof(void*),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(ch.d_ptr_act, h_ptr_act, (size_t)num_active * sizeof(void*),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(ch.d_ptr_down, h_ptr_down, (size_t)num_active * sizeof(void*),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return false;
    }
    if (cudaEventRecord(ch.h2d_ev, stream) == cudaSuccess) {
        ch.h2d_recorded = true;
    }

    const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;

    cublasOperation_t h_op_n[MAX_BATCH_EXPERTS];
    int h_grp_one[MAX_BATCH_EXPERTS];
    float h_alpha_f32[MAX_BATCH_EXPERTS];
    float h_beta_f32[MAX_BATCH_EXPERTS];
    int h_m_gu[MAX_BATCH_EXPERTS];
    int h_k_gu[MAX_BATCH_EXPERTS];
    int h_m_dn[MAX_BATCH_EXPERTS];
    int h_k_dn[MAX_BATCH_EXPERTS];
    int h_n[MAX_BATCH_EXPERTS];
    for (int i = 0; i < peak_B; ++i) {
        h_op_n[i] = CUBLAS_OP_N;
        h_grp_one[i] = 1;
        h_alpha_f32[i] = 1.0f;
        h_beta_f32[i] = 0.0f;
        h_m_gu[i] = inter_dim;
        h_k_gu[i] = hidden_dim;
        h_m_dn[i] = hidden_dim;
        h_k_dn[i] = inter_dim;
    }
    const void* p_alpha = (const void*)h_alpha_f32;
    const void* p_beta = (const void*)h_beta_f32;
    static bool logged_cublas_fail = false;

    const int32_t hid_h128 = (hidden_dim + 127) / 128;
    const int32_t int_h128 = (inter_dim + 127) / 128;
    const int32_t gu_ntiles = inter_dim >> 4;
    const int32_t gu_ktiles = hidden_dim >> 4;
    const int32_t dn_ntiles = hidden_dim >> 4;
    const int32_t dn_ktiles = inter_dim >> 4;
    const bool same_gu_suh = (d_gate_suh == d_up_suh);
    const bool det_mode = (es_get_deterministic_mode() != 0);
    const size_t det_elems = (size_t)rows * (size_t)top_k * (size_t)hidden_dim;
    const bool use_det = (det_mode || det_elems * sizeof(half) <= (128ULL << 20)) &&
                         (ws.ensure_prefill_det_partials(det_elems, stream) == cudaSuccess);

    for (int32_t b = 0; b < num_batches; ++b) {
        const BatchInfo& bi = batches[b];
        const int32_t B = bi.exp_count;
        const int32_t bp = bi.batch_pairs;
        const int32_t* d_eids_b = ws.d_batch_eids + bi.exp_start;
        const int32_t* d_poff_b = ws.d_batch_pair_off + bi.exp_start;
        const int32_t* d_loff_b = ws.d_batch_loc_off + bi.loc_off_base;
        for (int32_t i = 0; i < B; ++i) {
            h_n[i] = ph->counts[h_eids[bi.exp_start + i]];
        }

        // 1. Gather X + gate suh FWHT-128 into x_buf.
        dim3 gather_grid((unsigned)hid_h128, (unsigned)((bp + 3) / 4), 1);
        moe_gather_had_batch_kernel<<<gather_grid, 128, 0, stream>>>(
            hidden_f16, ws.sorted_pairs, d_eids_b, d_poff_b, d_loff_b,
            d_gate_suh, x_buf, B, bp, hidden_dim, top_k);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) { *out_err = err; return true; }

        // 2. Reconstruct Gate weights [B, hidden_dim, inter_dim] + grouped cuBLAS GEMM.
        dim3 gu_recon_grid((unsigned)((gu_ntiles + 3) / 4), (unsigned)gu_ktiles, (unsigned)B);
        err = es_internal::launch_exl3_reconstruct_batch_bits(
            cb, gu_recon_grid, dim3(128, 1, 1), stream,
            d_gate_trellis, d_eids_b, w_recon, hidden_dim, inter_dim, gate_up_bpw,
            gate_up_bpw == 0 ? d_gate_bpw : nullptr);
        if (err != cudaSuccess) { *out_err = err; return true; }

        cublasStatus_t cst = cublasGemmGroupedBatchedEx(
            cublas_h,
            h_op_n, h_op_n,
            h_m_gu, h_n, h_k_gu,
            p_alpha,
            (const void* const*)(ws.d_ptr_w + bi.exp_start), CUDA_R_16F, h_m_gu,
            (const void* const*)(ws.d_ptr_x + bi.exp_start), CUDA_R_16F, h_k_gu,
            p_beta,
            (void* const*)(ws.d_ptr_gate + bi.exp_start), CUDA_R_32F, h_m_gu,
            B, h_grp_one, compute_type);
        if (cst != CUBLAS_STATUS_SUCCESS) {
            if (!logged_cublas_fail) {
                logged_cublas_fail = true;
                fprintf(stderr, "[moe_cublas] cublasGemmGroupedBatchedEx failed: status=%d\n", (int)cst);
            }
            if (b == 0) return false;  // Clean fallback before touching out_f32.
            *out_err = cudaErrorUnknown;
            return true;
        }

        // 3. Gather X + up suh FWHT-128 (skip if d_up_suh == d_gate_suh) + Up recon + GEMM.
        if (!same_gu_suh) {
            moe_gather_had_batch_kernel<<<gather_grid, 128, 0, stream>>>(
                hidden_f16, ws.sorted_pairs, d_eids_b, d_poff_b, d_loff_b,
                d_up_suh, x_buf, B, bp, hidden_dim, top_k);
            err = cudaGetLastError();
            if (err != cudaSuccess) { *out_err = err; return true; }
        }

        err = es_internal::launch_exl3_reconstruct_batch_bits(
            cb, gu_recon_grid, dim3(128, 1, 1), stream,
            d_up_trellis, d_eids_b, w_recon, hidden_dim, inter_dim, gate_up_bpw,
            gate_up_bpw == 0 ? d_up_bpw : nullptr);
        if (err != cudaSuccess) { *out_err = err; return true; }

        cst = cublasGemmGroupedBatchedEx(
            cublas_h,
            h_op_n, h_op_n,
            h_m_gu, h_n, h_k_gu,
            p_alpha,
            (const void* const*)(ws.d_ptr_w + bi.exp_start), CUDA_R_16F, h_m_gu,
            (const void* const*)(ws.d_ptr_x + bi.exp_start), CUDA_R_16F, h_k_gu,
            p_beta,
            (void* const*)(ws.d_ptr_up + bi.exp_start), CUDA_R_32F, h_m_gu,
            B, h_grp_one, compute_type);
        if (cst != CUBLAS_STATUS_SUCCESS) {
            if (!logged_cublas_fail) {
                logged_cublas_fail = true;
                fprintf(stderr, "[moe_cublas] cublasGemmGroupedBatchedEx failed: status=%d\n", (int)cst);
            }
            *out_err = cudaErrorUnknown;
            return true;
        }

        // 4. Fused gate_svh + up_svh + SwiGLU + down_suh (FP32 in -> FP16 act_out_f16).
        dim3 act_grid((unsigned)int_h128, (unsigned)((bp + 3) / 4), 1);
        moe_svh_swiglu_dsuh_batch_kernel<<<act_grid, 128, 0, stream>>>(
            gate_out_f32, up_out_f32, act_out_f16, d_eids_b, d_loff_b,
            d_gate_svh, d_up_svh, d_down_suh,
            B, bp, inter_dim);
        err = cudaGetLastError();
        if (err != cudaSuccess) { *out_err = err; return true; }

        // 5. Reconstruct Down weights [B, inter_dim, hidden_dim] + grouped cuBLAS GEMM into down_out_f32.
        dim3 dn_recon_grid((unsigned)((dn_ntiles + 3) / 4), (unsigned)dn_ktiles, (unsigned)B);
        err = es_internal::launch_exl3_reconstruct_batch_bits(
            cb, dn_recon_grid, dim3(128, 1, 1), stream,
            d_down_trellis, d_eids_b, w_recon, inter_dim, hidden_dim, down_bpw,
            down_bpw == 0 ? d_down_bpw : nullptr);
        if (err != cudaSuccess) { *out_err = err; return true; }

        cst = cublasGemmGroupedBatchedEx(
            cublas_h,
            h_op_n, h_op_n,
            h_m_dn, h_n, h_k_dn,
            p_alpha,
            (const void* const*)(ws.d_ptr_w + bi.exp_start), CUDA_R_16F, h_m_dn,
            (const void* const*)(ch.d_ptr_act + bi.exp_start), CUDA_R_16F, h_k_dn,
            p_beta,
            (void* const*)(ch.d_ptr_down + bi.exp_start), CUDA_R_32F, h_m_dn,
            B, h_grp_one, compute_type);
        if (cst != CUBLAS_STATUS_SUCCESS) {
            if (!logged_cublas_fail) {
                logged_cublas_fail = true;
                fprintf(stderr, "[moe_cublas] cublasGemmGroupedBatchedEx failed: status=%d\n", (int)cst);
            }
            *out_err = cudaErrorUnknown;
            return true;
        }

        // 6. Fused down_svh + weighted scatter-add into det_partials or out_f32.
        dim3 scatter_grid((unsigned)bp, (unsigned)((hidden_dim + 511) / 512), 1);
        moe_svh_scatter_add_batch_kernel<<<scatter_grid, 128, 0, stream>>>(
            down_out_f32, d_weights, ws.sorted_pairs, d_eids_b, d_poff_b, d_loff_b,
            d_down_svh, ws.out_f32, B, bp, hidden_dim, top_k,
            use_det ? ws.prefill_det_partials : nullptr);
        err = cudaGetLastError();
        if (err != cudaSuccess) { *out_err = err; return true; }
    }

    if (use_det) {
        *out_err = es_internal::launch_moe_det_reduce_f16_to_f16(
            ws.prefill_det_partials, d_expert_ids, d_weights, out_f16, rows, top_k, hidden_dim, stream);
    } else {
        es_internal_moe_rt::launch_moe_f32_to_f16_vec4(ws.out_f32, out_f16, out_elems, stream);
        *out_err = cudaGetLastError();
    }
    return true;
#else
    (void)stream;
    (void)hidden_f16;
    (void)d_expert_ids;
    (void)d_weights;
    (void)d_gate_trellis;
    (void)d_gate_suh;
    (void)d_gate_svh;
    (void)d_up_trellis;
    (void)d_up_suh;
    (void)d_up_svh;
    (void)d_down_trellis;
    (void)d_down_suh;
    (void)d_down_svh;
    (void)out_f16;
    (void)rows;
    (void)hidden_dim;
    (void)inter_dim;
    (void)top_k;
    (void)gate_up_bpw;
    (void)down_bpw;
    (void)d_gate_bpw;
    (void)d_up_bpw;
    (void)d_down_bpw;
    (void)out_err;
    return false;
#endif
}

}  // namespace

namespace es_internal_moe_rt {

#if defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120600
MoeCublasHostState& get_moe_cublas_host() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) dev = 0;
    return g_moe_cublas_host_arr[dev];
}
#endif

bool try_moe_exl3_grouped_cublas_cb(int32_t cb, 
    cudaStream_t stream,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    half* out_f16,
    int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    int32_t gate_up_bpw, int32_t down_bpw,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw, const uint8_t* d_down_bpw,
    cudaError_t* out_err) {
    if (cb == 0) return try_moe_exl3_grouped_cublas<0>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, out_f16, rows, hidden_dim, inter_dim, top_k, gate_up_bpw, down_bpw, d_gate_bpw, d_up_bpw, d_down_bpw, out_err);
    if (cb == 1) return try_moe_exl3_grouped_cublas<1>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, out_f16, rows, hidden_dim, inter_dim, top_k, gate_up_bpw, down_bpw, d_gate_bpw, d_up_bpw, d_down_bpw, out_err);
    if (cb == 2) return try_moe_exl3_grouped_cublas<2>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, out_f16, rows, hidden_dim, inter_dim, top_k, gate_up_bpw, down_bpw, d_gate_bpw, d_up_bpw, d_down_bpw, out_err);
    return false;
}

}  // namespace es_internal_moe_rt
