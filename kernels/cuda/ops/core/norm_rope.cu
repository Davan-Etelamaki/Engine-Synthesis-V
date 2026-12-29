#include "norm_rope_helpers.cuh"

namespace {

using es_internal_norm_rope::ES_HAD128_SCALE;
using es_internal_norm_rope::ES_PI;
using es_internal_norm_rope::cluster_rmsnorm_mix_f16_kernel;
using es_internal_norm_rope::pack_f8_to_u4;
using es_internal_norm_rope::rmsnorm_f16_kernel;
using es_internal_norm_rope::rmsnorm_grouped_f32_f16_kernel;
using es_internal_norm_rope::rmsnorm_per_head_f16_kernel;
using es_internal_norm_rope::rope_mrope_3d_f16_kernel;
using es_internal_norm_rope::rope_yarn_f16_vec8_kernel;
using es_internal_norm_rope::unpack_u4_to_f8;

__global__ void swiglu_f16_kernel(
    const half* __restrict__ gate,
    const half* __restrict__ up,
    half* __restrict__ out,
    int64_t total_elems,
    int32_t use_vec8)
{
    es_internal::es_pdl_wait();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (use_vec8) {
        int64_t vec_total = total_elems >> 3;
        if (idx < vec_total) {
            const uint4* g4 = reinterpret_cast<const uint4*>(gate);
            const uint4* u4 = reinterpret_cast<const uint4*>(up);
            uint4* o4 = reinterpret_cast<uint4*>(out);
            float g[8], u[8], r[8];
            unpack_u4_to_f8(g4[idx], g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7]);
            unpack_u4_to_f8(u4[idx], u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                r[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
            }
            o4[idx] = pack_f8_to_u4(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
        }
        int64_t tail_start = vec_total << 3;
        int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
        for (int64_t t = tail_start + idx; t < total_elems; t += stride) {
            float gv = __half2float(gate[t]);
            float uv = __half2float(up[t]);
            out[t] = __float2half((gv / (1.0f + expf(-gv))) * uv);
        }
    } else if (idx < total_elems) {
        float gv = __half2float(gate[idx]);
        float uv = __half2float(up[idx]);
        out[idx] = __float2half((gv / (1.0f + expf(-gv))) * uv);
    }
    es_internal::es_pdl_trigger_block();
}

__global__ void embed_lookup_f16_kernel(
    const int32_t* __restrict__ d_token_ids,
    const half* __restrict__ embed_w,
    half* __restrict__ out,
    int32_t hidden_dim,
    int32_t vocab_size)
{
    es_internal::es_pdl_wait();
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int32_t tok = d_token_ids[row];
    half* out_row = out + (int64_t)row * hidden_dim;
    bool valid = (tok >= 0 && tok < vocab_size);
    const half* src_row = valid ? (embed_w + (int64_t)tok * hidden_dim) : nullptr;

    if ((hidden_dim & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(out_row) & 15) == 0) &&
        (!valid || ((reinterpret_cast<uintptr_t>(src_row) & 15) == 0))) {
        int vecs = hidden_dim >> 3;
        uint4* dst4 = reinterpret_cast<uint4*>(out_row);
        const uint4* src4 = reinterpret_cast<const uint4*>(src_row);
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int i = tid; i < vecs; i += blockDim.x) {
            dst4[i] = valid ? src4[i] : z;
        }
    } else {
        half zh = __ushort_as_half(0);
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            out_row[d] = valid ? src_row[d] : zh;
        }
    }
    es_internal::es_pdl_trigger_block();
}

__global__ void residual_add_f16_kernel(
    half* __restrict__ dst,
    const half* __restrict__ addend,
    int32_t elems,
    int32_t use_vec8)
{
    es_internal::es_pdl_wait();
    int32_t idx = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (use_vec8) {
        int32_t vec_elems = elems >> 3;
        if (idx < vec_elems) {
            uint4* d4 = reinterpret_cast<uint4*>(dst);
            const uint4* a4 = reinterpret_cast<const uint4*>(addend);
            float d0, d1, d2, d3, d4v, d5, d6, d7;
            float a0, a1, a2, a3, a4v, a5, a6, a7;
            unpack_u4_to_f8(d4[idx], d0, d1, d2, d3, d4v, d5, d6, d7);
            unpack_u4_to_f8(a4[idx], a0, a1, a2, a3, a4v, a5, a6, a7);
            d4[idx] = pack_f8_to_u4(
                d0 + a0, d1 + a1, d2 + a2, d3 + a3,
                d4v + a4v, d5 + a5, d6 + a6, d7 + a7);
        }
        int64_t tail_start = (int64_t)vec_elems << 3;
        int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
        for (int64_t t = tail_start + (int64_t)idx; t < (int64_t)elems; t += stride) {
            dst[t] = __float2half_rn(__half2float(dst[t]) + __half2float(addend[t]));
        }
    } else if (idx < elems) {
        dst[idx] = __float2half_rn(__half2float(dst[idx]) + __half2float(addend[idx]));
    }
    es_internal::es_pdl_trigger_block();
}

__global__ void cast_f16_to_f32_kernel(
    const half* __restrict__ src,
    float* __restrict__ dst,
    int32_t elems,
    int32_t use_vec4)
{
    es_internal::es_pdl_wait();
    int32_t idx = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (use_vec4) {
        int32_t vec_elems = elems >> 2;
        if (idx < vec_elems) {
            const uint2* s2 = reinterpret_cast<const uint2*>(src);
            float4* d4 = reinterpret_cast<float4*>(dst);
            uint2 v = s2[idx];
            float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
            float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
            d4[idx] = make_float4(p0.x, p0.y, p1.x, p1.y);
        }
        int64_t tail_start = (int64_t)vec_elems << 2;
        int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
        for (int64_t t = tail_start + (int64_t)idx; t < (int64_t)elems; t += stride) {
            dst[t] = __half2float(src[t]);
        }
    } else if (idx < elems) {
        dst[idx] = __half2float(src[idx]);
    }
    es_internal::es_pdl_trigger_block();
}

__global__ void attn_sigmoid_gate_f16_kernel(
    const half* __restrict__ q_interleaved,
    const half* __restrict__ attn_in,
    half* __restrict__ attn_out,
    int64_t total_elems,
    int32_t head_dim,
    int32_t use_vec8)
{
    es_internal::es_pdl_wait();
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (use_vec8) {
        int64_t vec_total = total_elems >> 3;
        if (idx < vec_total) {
            int32_t hd8 = head_dim >> 3;
            int64_t head_idx = idx / hd8;
            int32_t d8 = (int32_t)(idx - head_idx * hd8);
            const uint4* q4 = reinterpret_cast<const uint4*>(q_interleaved);
            const uint4* in4 = reinterpret_cast<const uint4*>(attn_in);
            uint4* out4 = reinterpret_cast<uint4*>(attn_out);
            float g[8], v[8], o[8];
            unpack_u4_to_f8(q4[(head_idx * 2 + 1) * hd8 + d8], g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7]);
            unpack_u4_to_f8(in4[idx], v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                o[i] = (g[i] <= -88.0f) ? 0.0f : ((g[i] >= 88.0f) ? v[i] : (v[i] / (1.0f + expf(-g[i]))));
            }
            out4[idx] = pack_f8_to_u4(o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7]);
        }
    } else if (idx < total_elems) {
        int64_t head_idx = idx / head_dim;
        int32_t d = (int32_t)(idx - head_idx * head_dim);
        float g = __half2float(q_interleaved[(head_idx * 2 + 1) * head_dim + d]);
        float v = __half2float(attn_in[idx]);
        float out_v = (g <= -88.0f) ? 0.0f : ((g >= 88.0f) ? v : (v / (1.0f + expf(-g))));
        attn_out[idx] = __float2half_rn(out_v);
    }
    es_internal::es_pdl_trigger_block();
}

// Fused attention sigmoid gate + suh sign-flip + FWHT-128 (H_128):
// 1 warp per 128-dim block, 4 warps/CTA, coalesced 16B STG.128 stores.
__global__ __launch_bounds__(128) void attn_sigmoid_gate_suh_had_f16_kernel(
    const half* __restrict__ attn_f16,
    const half* __restrict__ gate_f16,
    const half* __restrict__ suh_f16,
    half* __restrict__ out_f16,
    int32_t rows,
    int32_t hidden_dim)
{
    int warp_in_cta = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int num_h128 = hidden_dim >> 7;
    int64_t global_warp = (int64_t)blockIdx.x * 4 + warp_in_cta;
    int64_t total_warps = (int64_t)rows * num_h128;
    bool active = (global_warp < total_warps);

    int row = 0;
    int hb = 0;
    int col_base = 0;
    float s0 = 1.0f, s1 = 1.0f, s2 = 1.0f, s3 = 1.0f;
    if (active) {
        row = (int)(global_warp / num_h128);
        hb = (int)(global_warp - (int64_t)row * num_h128);
        col_base = hb * 128 + lane * 4;
        if (suh_f16) {
            if ((reinterpret_cast<uintptr_t>(suh_f16 + col_base) & 7u) == 0u) {
                uint2 sv = *reinterpret_cast<const uint2*>(suh_f16 + col_base);
                float2 sp0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
                float2 sp1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
                s0 = sp0.x;
                s1 = sp0.y;
                s2 = sp1.x;
                s3 = sp1.y;
            } else {
                s0 = __half2float(suh_f16[col_base + 0]);
                s1 = __half2float(suh_f16[col_base + 1]);
                s2 = __half2float(suh_f16[col_base + 2]);
                s3 = __half2float(suh_f16[col_base + 3]);
            }
        }
    }

    es_internal::es_pdl_wait();

    if (active) {
        int64_t off = (int64_t)row * hidden_dim + col_base;
        float a0, a1, a2, a3;
        float g0, g1, g2, g3;

        if (((reinterpret_cast<uintptr_t>(attn_f16 + off) & 7u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(gate_f16 + off) & 7u) == 0u)) {
            uint2 av = *reinterpret_cast<const uint2*>(attn_f16 + off);
            uint2 gv = *reinterpret_cast<const uint2*>(gate_f16 + off);
            float2 ap0 = __half22float2(*reinterpret_cast<const half2*>(&av.x));
            float2 ap1 = __half22float2(*reinterpret_cast<const half2*>(&av.y));
            float2 gp0 = __half22float2(*reinterpret_cast<const half2*>(&gv.x));
            float2 gp1 = __half22float2(*reinterpret_cast<const half2*>(&gv.y));
            a0 = ap0.x;
            a1 = ap0.y;
            a2 = ap1.x;
            a3 = ap1.y;
            g0 = gp0.x;
            g1 = gp0.y;
            g2 = gp1.x;
            g3 = gp1.y;
        } else {
            a0 = __half2float(attn_f16[off + 0]);
            a1 = __half2float(attn_f16[off + 1]);
            a2 = __half2float(attn_f16[off + 2]);
            a3 = __half2float(attn_f16[off + 3]);
            g0 = __half2float(gate_f16[off + 0]);
            g1 = __half2float(gate_f16[off + 1]);
            g2 = __half2float(gate_f16[off + 2]);
            g3 = __half2float(gate_f16[off + 3]);
        }

        float v0 = (a0 / (1.0f + expf(-g0))) * s0;
        float v1 = (a1 / (1.0f + expf(-g1))) * s1;
        float v2 = (a2 / (1.0f + expf(-g2))) * s2;
        float v3 = (a3 / (1.0f + expf(-g3))) * s3;

        float t0 = v0 + v1;
        float d0 = v0 - v1;
        float t1 = v2 + v3;
        float d1 = v2 - v3;
        float h0 = t0 + t1;
        float h1 = d0 + d1;
        float h2 = t0 - t1;
        float h3 = d0 - d1;
        es_shuffle_had_f4x32(h0, h1, h2, h3, lane);

        half2 o0 = __floats2half2_rn(h0 * ES_HAD128_SCALE, h1 * ES_HAD128_SCALE);
        half2 o1 = __floats2half2_rn(h2 * ES_HAD128_SCALE, h3 * ES_HAD128_SCALE);
        uint32_t u0 = *reinterpret_cast<const uint32_t*>(&o0);
        uint32_t u1 = *reinterpret_cast<const uint32_t*>(&o1);

        uint32_t n0 = __shfl_down_sync(0xFFFFFFFFu, u0, 1);
        uint32_t n1 = __shfl_down_sync(0xFFFFFFFFu, u1, 1);

        half* out_blk = out_f16 + (int64_t)row * hidden_dim + hb * 128;
        if ((reinterpret_cast<uintptr_t>(out_blk) & 15u) == 0u) {
            if ((lane & 1) == 0) {
                uint4 pkt = make_uint4(u0, u1, n0, n1);
                reinterpret_cast<uint4*>(out_blk)[lane >> 1] = pkt;
            }
        } else {
            out_blk[lane * 4 + 0] = __low2half(o0);
            out_blk[lane * 4 + 1] = __high2half(o0);
            out_blk[lane * 4 + 2] = __low2half(o1);
            out_blk[lane * 4 + 3] = __high2half(o1);
        }
    }
    es_internal::es_pdl_trigger_block();
}

// dst[row*hidden + i] += gate[row] * addend[row*hidden + i]
// gate[row] is a device-resident f32 (MoE shared-expert sigmoid gate).
__global__ void gate_scaled_residual_add_f16_kernel(
    half* __restrict__ dst,
    const half* __restrict__ addend,
    const float* __restrict__ gate_row,
    int64_t work,
    int32_t hidden_dim,
    int32_t use_vec8)
{
    es_internal::es_pdl_wait();
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < work) {
        if (use_vec8) {
            int32_t hd8 = hidden_dim >> 3;
            float g = gate_row[idx / hd8];
            uint4* d4 = reinterpret_cast<uint4*>(dst);
            const uint4* a4 = reinterpret_cast<const uint4*>(addend);
            float d0, d1, d2, d3, d4v, d5, d6, d7;
            float a0, a1, a2, a3, a4v, a5, a6, a7;
            unpack_u4_to_f8(d4[idx], d0, d1, d2, d3, d4v, d5, d6, d7);
            unpack_u4_to_f8(a4[idx], a0, a1, a2, a3, a4v, a5, a6, a7);
            d4[idx] = pack_f8_to_u4(
                d0 + g * a0, d1 + g * a1, d2 + g * a2, d3 + g * a3,
                d4v + g * a4v, d5 + g * a5, d6 + g * a6, d7 + g * a7);
        } else {
            float g = gate_row[idx / hidden_dim];
            dst[idx] = __float2half_rn(__half2float(dst[idx]) + g * __half2float(addend[idx]));
        }
    }
    es_internal::es_pdl_trigger_block();
}

__global__ void deinterleave_q_gate_f16_vec4_kernel(
    const uint4* __restrict__ q_gate,
    uint4* __restrict__ q_out,
    uint4* __restrict__ gate_out,
    int64_t total_vecs,
    int32_t vecs_per_head)
{
    es_internal::es_pdl_wait();
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_vecs) {
        int64_t rh = idx / vecs_per_head;
        int64_t v = idx - rh * vecs_per_head;
        const uint4* src = q_gate + rh * (2 * (int64_t)vecs_per_head);
        q_out[idx] = src[v];
        if (gate_out) {
            gate_out[idx] = src[vecs_per_head + v];
        }
    }
    es_internal::es_pdl_trigger_block();
}

__global__ void deinterleave_q_gate_f16_scalar_kernel(
    const half* __restrict__ q_gate,
    half* __restrict__ q_out,
    half* __restrict__ gate_out,
    int64_t total_elems,
    int32_t head_dim)
{
    es_internal::es_pdl_wait();
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elems) {
        int64_t rh = idx / head_dim;
        int64_t d = idx - rh * head_dim;
        const half* src = q_gate + rh * (2 * (int64_t)head_dim);
        q_out[idx] = src[d];
        if (gate_out) {
            gate_out[idx] = src[head_dim + d];
        }
    }
    es_internal::es_pdl_trigger_block();
}

}  // namespace

extern "C" {

es_status_t es_cluster_rmsnorm_mix_f16(
    const void* x_f16,
    const void* residual_f16,
    const void* weight_f16,
    void* out_f16,
    int32_t rows,
    int32_t hidden_dim,
    float eps,
    es_stream_t stream)
{
    if (!x_f16 || !out_f16 || rows <= 0 || hidden_dim <= 0 || eps < 0.0f) {
        return ES_ERR_INVALID_ARG;
    }
    int dev = 0;
    int major = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    }
    const unsigned int cluster_x = (major >= 9) ? 4u : 1u;
    dim3 grid(cluster_x, (unsigned)rows, 1u);
    dim3 block(128u, 1u, 1u);
    if (cluster_x > 1u) {
        cudaLaunchAttribute attrs[1];
        attrs[0].id = cudaLaunchAttributeClusterDimension;
        attrs[0].val.clusterDim.x = cluster_x;
        attrs[0].val.clusterDim.y = 1u;
        attrs[0].val.clusterDim.z = 1u;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = 0;
        cfg.stream = (cudaStream_t)stream;
        cfg.attrs = attrs;
        cfg.numAttrs = 1;
        cudaError_t err = cudaLaunchKernelEx(
            &cfg, cluster_rmsnorm_mix_f16_kernel,
            (const half*)x_f16, (const half*)residual_f16,
            (const half*)weight_f16, (half*)out_f16,
            hidden_dim, eps);
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }
    cluster_rmsnorm_mix_f16_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const half*)x_f16, (const half*)residual_f16,
        (const half*)weight_f16, (half*)out_f16,
        hidden_dim, eps);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

__global__ void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out,
    int32_t hidden_dim,
    float eps,
    int32_t add_residual)
{
    const int row = blockIdx.x;
    const __nv_bfloat16* xr = x + (size_t)row * hidden_dim;
    __nv_bfloat16* res = residual ? (residual + (size_t)row * hidden_dim) : nullptr;
    __nv_bfloat16* yr = out + (size_t)row * hidden_dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        if (add_residual && res) {
            v += __bfloat162float(res[i]);
            res[i] = __float2bfloat16(v);
        }
        sum_sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }
    __shared__ float warp_sums[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        warp_sums[warp] = sum_sq;
    }
    __syncthreads();
    if (warp == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float s = (lane < nw) ? warp_sums[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            s += __shfl_xor_sync(0xffffffffu, s, off);
        }
        if (lane == 0) {
            warp_sums[0] = rsqrtf(s / (float)hidden_dim + eps);
        }
    }
    __syncthreads();
    const float inv_rms = warp_sums[0];
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        float v = (add_residual && res) ? __bfloat162float(res[i]) : __bfloat162float(xr[i]);
        float w = weight ? __bfloat162float(weight[i]) : 1.0f;
        yr[i] = __float2bfloat16(v * inv_rms * w);
    }
}

es_status_t es_rmsnorm_f16(
    const void* x, const void* weight, void* residual, void* out,
    int32_t rows, int32_t hidden_dim, float eps,
    int32_t add_residual, int32_t unit_offset, es_stream_t stream)
{
    if (!x || !out || hidden_dim <= 0) return ES_ERR_INVALID_ARG;
    if (rows <= 0) return ES_OK;
    int threads = 256;
    if (hidden_dim < threads) {
        threads = ((hidden_dim + 31) / 32) * 32;
    }
    if (unit_offset == 2) {
        rmsnorm_bf16_kernel<<<dim3((unsigned)rows, 1, 1), dim3((unsigned)threads, 1, 1), 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)x, (const __nv_bfloat16*)weight, (__nv_bfloat16*)residual, (__nv_bfloat16*)out,
            hidden_dim, eps, add_residual);
        return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }
    return es_internal::launch_kernel_pdl(
               rmsnorm_f16_kernel, dim3((unsigned)rows, 1, 1), dim3((unsigned)threads, 1, 1),
               0, (cudaStream_t)stream,
               (const half*)x, (const half*)weight, (half*)residual, (half*)out,
               hidden_dim, eps, add_residual, unit_offset) == cudaSuccess
               ? ES_OK
               : ES_ERR_CUDA;
}

es_status_t es_rope_yarn_f16(
    void* q, void* k, const int32_t* d_positions,
    int32_t rows, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t rotary_dim, float base_theta,
    float yarn_scale, float yarn_attn_factor, float beta_fast,
    float beta_slow, int32_t orig_max_pos, es_stream_t stream)
{
    if (!q || num_q_heads <= 0 || head_dim <= 0 || rotary_dim <= 0 ||
        rotary_dim > head_dim || (rotary_dim & 1) != 0 || base_theta <= 1.0f) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    int32_t half_rot = rotary_dim >> 1;
    if (half_rot > 1024) return ES_ERR_INVALID_ARG;

    float log_base = logf(base_theta);
    float orig_f = (orig_max_pos > 0) ? (float)orig_max_pos : 32768.0f;
    float bf = (beta_fast > 0.0f) ? beta_fast : 32.0f;
    float bs = (beta_slow > 0.0f) ? beta_slow : 1.0f;
    float max_pair = (float)(half_rot - 1);
    float low_dim = floorf(((float)rotary_dim * logf(orig_f / (bf * 2.0f * ES_PI))) / (2.0f * log_base));
    float high_dim = ceilf(((float)rotary_dim * logf(orig_f / (bs * 2.0f * ES_PI))) / (2.0f * log_base));
    low_dim = fminf(fmaxf(low_dim, 0.0f), max_pair);
    high_dim = fminf(fmaxf(high_dim, 0.0f), max_pair);
    float neg_log2_base_over_half_rot = -log2f(base_theta) / (float)half_rot;

    int32_t max_heads = num_q_heads > num_kv_heads ? num_q_heads : num_kv_heads;
    int32_t heads_per_cta = (max_heads >= 8) ? 8 : max_heads;
    dim3 grid((unsigned)rows, (unsigned)((max_heads + heads_per_cta - 1) / heads_per_cta), 1);
    int32_t threads = ((half_rot + 31) / 32) * 32;
    return es_internal::launch_kernel_pdl(
               rope_yarn_f16_vec8_kernel, grid, dim3((unsigned)threads, 1, 1),
               0, (cudaStream_t)stream,
               (half*)q, (half*)k, d_positions, num_q_heads, num_kv_heads,
               head_dim, rotary_dim, neg_log2_base_over_half_rot, yarn_scale, yarn_attn_factor,
               low_dim, high_dim, heads_per_cta) == cudaSuccess
               ? ES_OK
               : ES_ERR_CUDA;
}

es_status_t es_swiglu_f16(
    const void* gate, const void* up, void* out,
    int32_t rows, int32_t inter_dim, es_stream_t stream)
{
    if (!gate || !up || !out || inter_dim <= 0) return ES_ERR_INVALID_ARG;
    if (rows <= 0) return ES_OK;
    int64_t total = (int64_t)rows * inter_dim;
    int32_t use_vec8 = ((total >= 8) &&
                        ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(up) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)) ? 1 : 0;
    int64_t work = use_vec8 ? (total >> 3) : total;
    int threads = 256;
    int64_t blocks = (work + threads - 1) / threads;
    return es_internal::launch_kernel_pdl(
               swiglu_f16_kernel, dim3((unsigned)blocks, 1, 1), dim3((unsigned)threads, 1, 1),
               0, (cudaStream_t)stream,
               (const half*)gate, (const half*)up, (half*)out, total, use_vec8) == cudaSuccess
               ? ES_OK
               : ES_ERR_CUDA;
}

__global__ void swiglu_ephemeral_patch_f16_kernel(
    const half* __restrict__ gate,
    const half* __restrict__ up,
    half* __restrict__ out,
    const int32_t* __restrict__ unit_indices,
    const float* __restrict__ scale_gate,
    const float* __restrict__ mix_up_to_gate,
    const float* __restrict__ scale_down,
    int32_t rows,
    int32_t inter_dim,
    int32_t num_edits)
{
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)rows * (int64_t)num_edits;
    if (tid >= total) return;
    int32_t row = (int32_t)(tid / num_edits);
    int32_t ei = (int32_t)(tid - (int64_t)row * num_edits);
    int32_t j = unit_indices[ei];
    if (j < 0 || j >= inter_dim) return;
    int64_t off = (int64_t)row * inter_dim + j;
    float g = __half2float(gate[off]);
    float u = __half2float(up[off]);
    float g_eff = scale_gate[ei] * g + mix_up_to_gate[ei] * u;
    float act = scale_down[ei] * (g_eff / (1.0f + expf(-g_eff))) * u;
    out[off] = __float2half_rn(act);
}

es_status_t es_swiglu_ephemeral_patch_f16(
    const void* gate, const void* up, void* out,
    const int32_t* unit_indices, const float* scale_gate,
    const float* mix_up_to_gate, const float* scale_down,
    int32_t rows, int32_t inter_dim, int32_t num_edits, es_stream_t stream)
{
    if (num_edits <= 0 || rows <= 0) return ES_OK;
    if (!gate || !up || !out || !unit_indices || !scale_gate || !mix_up_to_gate || !scale_down || inter_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    int64_t total = (int64_t)rows * (int64_t)num_edits;
    int threads = 128;
    int64_t blocks = (total + threads - 1) / threads;
    swiglu_ephemeral_patch_f16_kernel<<<dim3((unsigned)blocks, 1, 1), dim3((unsigned)threads, 1, 1), 0, (cudaStream_t)stream>>>(
        (const half*)gate, (const half*)up, (half*)out,
        unit_indices, scale_gate, mix_up_to_gate, scale_down,
        rows, inter_dim, num_edits);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_embed_lookup_f16(
    const int32_t* d_token_ids, const void* embed_w, void* out,
    int32_t rows, int32_t hidden_dim, int32_t vocab_size, es_stream_t stream)
{
    if (!d_token_ids || !embed_w || !out || hidden_dim <= 0 || vocab_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    int threads = 256;
    if (hidden_dim < threads) {
        threads = ((hidden_dim + 31) / 32) * 32;
    }
    return es_internal::launch_kernel_pdl(
               embed_lookup_f16_kernel, dim3((unsigned)rows, 1, 1), dim3((unsigned)threads, 1, 1),
               0, (cudaStream_t)stream,
               d_token_ids, (const half*)embed_w, (half*)out, hidden_dim, vocab_size) == cudaSuccess
               ? ES_OK
               : ES_ERR_CUDA;
}

es_status_t es_residual_add_f16(
    void* dst, const void* addend, int32_t elems, es_stream_t stream)
{
    if (!dst || !addend || elems < 0) return ES_ERR_INVALID_ARG;
    if (elems == 0) return ES_OK;
    int32_t use_vec8 = (((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(addend) & 15u) == 0u) &&
                        (elems >= 8)) ? 1 : 0;
    int32_t work = use_vec8 ? (elems >> 3) : elems;
    int threads = 256;
    int blocks = (work + threads - 1) / threads;
    return es_internal::launch_kernel_pdl(
               residual_add_f16_kernel, dim3((unsigned)blocks, 1, 1), dim3((unsigned)threads, 1, 1),
               0, (cudaStream_t)stream,
               (half*)dst, (const half*)addend, elems, use_vec8) == cudaSuccess
               ? ES_OK
               : ES_ERR_CUDA;
}

es_status_t es_gate_scaled_residual_add_f16(
    void* dst, const void* addend, const float* gate_row,
    int32_t rows, int32_t hidden_dim, es_stream_t stream)
{
    if (!dst || !addend || !gate_row || rows <= 0 || hidden_dim <= 0) return ES_ERR_INVALID_ARG;
    int64_t elems = (int64_t)rows * (int64_t)hidden_dim;
    int32_t use_vec8 = (((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(addend) & 15u) == 0u) &&
                        ((hidden_dim & 7) == 0)) ? 1 : 0;
    int64_t work = use_vec8 ? (elems >> 3) : elems;
    int threads = 256;
    int64_t blocks = (work + threads - 1) / threads;
    return es_internal::launch_kernel_pdl(
               gate_scaled_residual_add_f16_kernel, dim3((unsigned)blocks, 1, 1), dim3((unsigned)threads, 1, 1),
               0, (cudaStream_t)stream,
               (half*)dst, (const half*)addend, gate_row, work, hidden_dim, use_vec8) == cudaSuccess
               ? ES_OK
               : ES_ERR_CUDA;
}

es_status_t es_rmsnorm_per_head_f16(
    void* x, const void* weight, int32_t rows, int32_t num_heads,
    int32_t head_dim, float eps, int32_t unit_offset, es_stream_t stream)
{
    if (!x || num_heads <= 0 || head_dim <= 0) return ES_ERR_INVALID_ARG;
    if (rows <= 0) return ES_OK;
    int64_t total_slices = (int64_t)rows * num_heads;
    int threads = 256;
    if (head_dim < threads) {
        threads = ((head_dim + 31) / 32) * 32;
    }
    return es_internal::launch_kernel_pdl(
               rmsnorm_per_head_f16_kernel, dim3((unsigned)total_slices, 1, 1), dim3((unsigned)threads, 1, 1),
               0, (cudaStream_t)stream,
               (half*)x, (const half*)weight, head_dim, eps, unit_offset) == cudaSuccess
               ? ES_OK
               : ES_ERR_CUDA;
}

es_status_t es_rmsnorm_grouped_f32_f16(
    const void* x, const void* weight, void* out_f16, int32_t rows_total,
    int32_t num_groups, int32_t group_dim, float eps, int32_t unit_offset,
    es_stream_t stream)
{
    if (!x || !out_f16 || num_groups <= 0 || group_dim <= 0) return ES_ERR_INVALID_ARG;
    if (rows_total <= 0) return ES_OK;
    int threads = 256;
    if (group_dim < threads) {
        threads = ((group_dim + 31) / 32) * 32;
    }
    return es_internal::launch_kernel_pdl(
               rmsnorm_grouped_f32_f16_kernel, dim3((unsigned)rows_total, 1, 1), dim3((unsigned)threads, 1, 1),
               0, (cudaStream_t)stream,
               (const float*)x, (const half*)weight, (half*)out_f16, group_dim, num_groups, eps, unit_offset) == cudaSuccess
               ? ES_OK
               : ES_ERR_CUDA;
}

es_status_t es_cast_f16_to_f32(
    const void* src, float* dst, int32_t elems, es_stream_t stream)
{
    if (!src || !dst || elems < 0) return ES_ERR_INVALID_ARG;
    if (elems == 0) return ES_OK;
    int32_t use_vec4 = (((reinterpret_cast<uintptr_t>(src) & 7u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
                        (elems >= 4)) ? 1 : 0;
    int32_t work = use_vec4 ? (elems >> 2) : elems;
    int threads = 256;
    int blocks = (work + threads - 1) / threads;
    return es_internal::launch_kernel_pdl(
               cast_f16_to_f32_kernel, dim3((unsigned)blocks, 1, 1), dim3((unsigned)threads, 1, 1),
               0, (cudaStream_t)stream,
               (const half*)src, dst, elems, use_vec4) == cudaSuccess
               ? ES_OK
               : ES_ERR_CUDA;
}

es_status_t es_attn_sigmoid_gate_f16(
    const void* q_interleaved, const void* attn_in, void* attn_out,
    int32_t rows, int32_t num_q_heads, int32_t head_dim, es_stream_t stream)
{
    if (!q_interleaved || !attn_in || !attn_out || num_q_heads <= 0 || head_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    int64_t total = (int64_t)rows * num_q_heads * head_dim;
    int32_t use_vec8 = (((head_dim & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(q_interleaved) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(attn_in) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(attn_out) & 15u) == 0u)) ? 1 : 0;
    int64_t work = use_vec8 ? (total >> 3) : total;
    int threads = 256;
    int64_t blocks = (work + threads - 1) / threads;
    return es_internal::launch_kernel_pdl(
               attn_sigmoid_gate_f16_kernel, dim3((unsigned)blocks, 1, 1), dim3((unsigned)threads, 1, 1),
               0, (cudaStream_t)stream,
               (const half*)q_interleaved, (const half*)attn_in, (half*)attn_out,
               total, head_dim, use_vec8) == cudaSuccess
               ? ES_OK
               : ES_ERR_CUDA;
}

es_status_t es_attn_sigmoid_gate_suh_had_f16(
    const void* attn_f16,
    const void* gate_f16,
    const void* suh_f16,
    void* out_f16,
    int32_t rows,
    int32_t hidden_dim,
    es_stream_t stream)
{
    if (!attn_f16 || !gate_f16 || !out_f16 || hidden_dim <= 0 || (hidden_dim & 127) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    int64_t total_warps = (int64_t)rows * (hidden_dim >> 7);
    int64_t blocks = (total_warps + 3) / 4;
    return es_internal::launch_kernel_pdl(
               attn_sigmoid_gate_suh_had_f16_kernel, dim3((unsigned)blocks, 1, 1), dim3(128, 1, 1),
               0, (cudaStream_t)stream,
               (const half*)attn_f16, (const half*)gate_f16, (const half*)suh_f16,
               (half*)out_f16, rows, hidden_dim) == cudaSuccess
               ? ES_OK
               : ES_ERR_CUDA;
}

es_status_t es_deinterleave_q_gate_f16(
    const void* q_gate_interleaved, void* q_out, void* gate_out,
    int32_t rows, int32_t num_q_heads, int32_t head_dim, es_stream_t stream)
{
    if (!q_gate_interleaved || !q_out || num_q_heads <= 0 || head_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    int threads = 256;
    bool can_vec4 = ((head_dim & 7) == 0) &&
                    ((reinterpret_cast<uintptr_t>(q_gate_interleaved) & 15) == 0) &&
                    ((reinterpret_cast<uintptr_t>(q_out) & 15) == 0) &&
                    (!gate_out || ((reinterpret_cast<uintptr_t>(gate_out) & 15) == 0));
    if (can_vec4) {
        int32_t vecs_per_head = head_dim >> 3;
        int64_t total_vecs = (int64_t)rows * num_q_heads * vecs_per_head;
        int64_t blocks = (total_vecs + threads - 1) / threads;
        return es_internal::launch_kernel_pdl(
                   deinterleave_q_gate_f16_vec4_kernel, dim3((unsigned)blocks, 1, 1), dim3((unsigned)threads, 1, 1),
                   0, (cudaStream_t)stream,
                   (const uint4*)q_gate_interleaved, (uint4*)q_out, (uint4*)gate_out,
                   total_vecs, vecs_per_head) == cudaSuccess
                   ? ES_OK
                   : ES_ERR_CUDA;
    } else {
        int64_t total_elems = (int64_t)rows * num_q_heads * head_dim;
        int64_t blocks = (total_elems + threads - 1) / threads;
        return es_internal::launch_kernel_pdl(
                   deinterleave_q_gate_f16_scalar_kernel, dim3((unsigned)blocks, 1, 1), dim3((unsigned)threads, 1, 1),
                   0, (cudaStream_t)stream,
                   (const half*)q_gate_interleaved, (half*)q_out, (half*)gate_out,
                   total_elems, head_dim) == cudaSuccess
                   ? ES_OK
                   : ES_ERR_CUDA;
    }
}

int es_rope_mrope_3d_yarn_f16(
    void* q_f16, void* k_f16,
    const int* pos_t, const int* pos_h, const int* pos_w,
    int n_toks, int n_q_heads, int n_kv_heads, int head_dim, int rot_dim,
    int sec_t, int sec_h, int sec_w, float rope_theta, float yarn_factor,
    float yarn_attn_factor, float beta_fast, float beta_slow, int orig_max_pos,
    es_stream_t stream)
{
    (void)sec_t;
    if (!q_f16 || !pos_t || !pos_h || !pos_w || n_q_heads <= 0 || n_kv_heads < 0 ||
        head_dim <= 0 || rot_dim <= 0 || rot_dim > head_dim || (rot_dim & 1) != 0 ||
        sec_t < 0 || sec_h < 0 || sec_w < 0 || rope_theta <= 1.0f) {
        return ES_ERR_INVALID_ARG;
    }
    if (n_toks <= 0) return ES_OK;
    int32_t half_rot = rot_dim >> 1;
    if (half_rot > 1024) return ES_ERR_INVALID_ARG;

    float log_base = logf(rope_theta);
    float orig_f = (orig_max_pos > 0) ? (float)orig_max_pos : 32768.0f;
    float bf = (beta_fast > 0.0f) ? beta_fast : 32.0f;
    float bs = (beta_slow > 0.0f) ? beta_slow : 1.0f;
    float max_pair = (float)(half_rot - 1);
    float low_dim = floorf(((float)rot_dim * logf(orig_f / (bf * 2.0f * ES_PI))) / (2.0f * log_base));
    float high_dim = ceilf(((float)rot_dim * logf(orig_f / (bs * 2.0f * ES_PI))) / (2.0f * log_base));
    low_dim = fminf(fmaxf(low_dim, 0.0f), max_pair);
    high_dim = fminf(fmaxf(high_dim, 0.0f), max_pair);
    float neg_log2_base_over_half_rot = -log2f(rope_theta) / (float)half_rot;
    float eff_yarn_scale = (yarn_factor > 1.0f) ? yarn_factor : 1.0f;
    float eff_attn_factor = (yarn_attn_factor > 0.0f) ? yarn_attn_factor : 1.0f;

    int32_t max_heads = (n_q_heads > n_kv_heads) ? n_q_heads : n_kv_heads;
    int32_t heads_per_cta = (max_heads >= 8) ? 8 : max_heads;
    dim3 grid((unsigned)n_toks, (unsigned)((max_heads + heads_per_cta - 1) / heads_per_cta), 1);
    int32_t threads = ((half_rot + 31) / 32) * 32;
    return es_internal::launch_kernel_pdl(
               rope_mrope_3d_f16_kernel, grid, dim3((unsigned)threads, 1, 1),
               0, (cudaStream_t)stream,
               (half*)q_f16, (half*)k_f16,
               (const int32_t*)pos_t, (const int32_t*)pos_h, (const int32_t*)pos_w,
               (int32_t)n_q_heads, (int32_t)n_kv_heads, (int32_t)head_dim, (int32_t)rot_dim,
               (int32_t)sec_h, (int32_t)sec_w,
               neg_log2_base_over_half_rot, eff_yarn_scale, eff_attn_factor,
               low_dim, high_dim, heads_per_cta) == cudaSuccess
               ? ES_OK
               : ES_ERR_CUDA;
}

}  // extern "C"
