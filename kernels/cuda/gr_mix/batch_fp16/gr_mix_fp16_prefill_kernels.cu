#include "gr_mix_fp16_prefill_common.cuh"

using namespace gr_pre_internal;

namespace {

__global__ __launch_bounds__(128) void gr_prefill_inject_f16_kernel(
    const half* __restrict__ norm_s_f16,
    const half* __restrict__ inject_w,
    float* __restrict__ post_out,
    int32_t m_cur,
    int32_t k_dim,
    int32_t hc_mult,
    float inv_hc)
{
    int warp = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r = (int)blockIdx.x * 4 + warp;
    int h = (int)blockIdx.y;
    if (r >= m_cur || h >= hc_mult) return;

    const half* s_row = norm_s_f16 + (int64_t)r * k_dim;
    const half* w_row = inject_w + (int64_t)h * k_dim;

    float f_acc = 0.0f;
    bool vec8_ok = ((k_dim & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(s_row) & 15) == 0) &&
                   ((reinterpret_cast<uintptr_t>(w_row) & 15) == 0);
    if (vec8_ok) {
        int k8 = k_dim >> 3;
        const uint4* s8 = reinterpret_cast<const uint4*>(s_row);
        const uint4* w8 = reinterpret_cast<const uint4*>(w_row);
        half2 z = __float2half2_rn(0.0f);
        half2 acc0 = z, acc1 = z, acc2 = z, acc3 = z;
        int it = 0;
        int c = lane;
        for (; c + 32 < k8; c += 64) {
            uint4 sv0 = s8[c];
            uint4 wv0 = w8[c];
            uint4 sv1 = s8[c + 32];
            uint4 wv1 = w8[c + 32];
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
        for (; c < k8; c += 32) {
            uint4 sv = s8[c];
            uint4 wv = w8[c];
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
        for (int k = lane; k < k_dim; k += 32) {
            f_acc = fmaf(__half2float(s_row[k]), __half2float(w_row[k]), f_acc);
        }
    }

    f_acc = gr_warp_sum(f_acc);
    if (lane == 0) {
        float scaled = f_acc * inv_hc;
        post_out[(int64_t)r * hc_mult + h] = __fdividef(2.0f, 1.0f + grmix_pre_ex2_approx(-scaled * GRMIX_PRE_LOG2E));
    }
}

__device__ __forceinline__ float gr_dot_f32x8_u4(
    float2 n0, float2 n1, float2 n2, float2 n3, uint4 wv, float acc)
{
    float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
    float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
    float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
    float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
    acc = fmaf(n0.x, w0.x, acc);
    acc = fmaf(n0.y, w0.y, acc);
    acc = fmaf(n1.x, w1.x, acc);
    acc = fmaf(n1.y, w1.y, acc);
    acc = fmaf(n2.x, w2.x, acc);
    acc = fmaf(n2.y, w2.y, acc);
    acc = fmaf(n3.x, w3.x, acc);
    acc = fmaf(n3.y, w3.y, acc);
    return acc;
}

template <bool DO_POST, int HC_STATIC>
__global__ __launch_bounds__(256, 4) void gr_gate_mix_f16_vec8_row_kernel(
    const half* __restrict__ gate_f16,
    const half* __restrict__ norm_s_f16,
    const half* __restrict__ inject_w,
    float* __restrict__ post_out,
    half* __restrict__ mixed_f16,
    int32_t hidden_dim,
    int32_t hc_mult)
{
    const int hc = (HC_STATIC > 0) ? HC_STATIC : hc_mult;
    const int r = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int d8_lim = hidden_dim >> 3;
    const float inv_hc = 1.0f / (float)hc;
    const int64_t k_dim = (int64_t)hc * hidden_dim;
    const int64_t row_base = (int64_t)r * k_dim;
    uint4* mixed_u4 = reinterpret_cast<uint4*>(mixed_f16 + (int64_t)r * hidden_dim);

    float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;

    for (int c = tid; c < d8_lim; c += (int)blockDim.x) {
        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
        float m4 = 0.0f, m5 = 0.0f, m6 = 0.0f, m7 = 0.0f;
        #pragma unroll 1
        for (int h = 0; h < hc; ++h) {
            int64_t off = row_base + (int64_t)h * hidden_dim;
            uint4 gv = reinterpret_cast<const uint4*>(gate_f16 + off)[c];
            uint4 nv = reinterpret_cast<const uint4*>(norm_s_f16 + off)[c];
            float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gv.x));
            float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gv.y));
            float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gv.z));
            float2 g3 = __half22float2(*reinterpret_cast<const half2*>(&gv.w));
            float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nv.x));
            float2 n1 = __half22float2(*reinterpret_cast<const half2*>(&nv.y));
            float2 n2 = __half22float2(*reinterpret_cast<const half2*>(&nv.z));
            float2 n3 = __half22float2(*reinterpret_cast<const half2*>(&nv.w));
            m0 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g0.x)), n0.x, m0);
            m1 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g0.y)), n0.y, m1);
            m2 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g1.x)), n1.x, m2);
            m3 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g1.y)), n1.y, m3);
            m4 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g2.x)), n2.x, m4);
            m5 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g2.y)), n2.y, m5);
            m6 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g3.x)), n3.x, m6);
            m7 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g3.y)), n3.y, m7);

            if constexpr (DO_POST && HC_STATIC == 4) {
                int64_t h_off = (int64_t)h * hidden_dim;
                inj0 = gr_dot_f32x8_u4(n0, n1, n2, n3, __ldg(reinterpret_cast<const uint4*>(inject_w + 0 * k_dim + h_off) + c), inj0);
                inj1 = gr_dot_f32x8_u4(n0, n1, n2, n3, __ldg(reinterpret_cast<const uint4*>(inject_w + 1 * k_dim + h_off) + c), inj1);
                inj2 = gr_dot_f32x8_u4(n0, n1, n2, n3, __ldg(reinterpret_cast<const uint4*>(inject_w + 2 * k_dim + h_off) + c), inj2);
                inj3 = gr_dot_f32x8_u4(n0, n1, n2, n3, __ldg(reinterpret_cast<const uint4*>(inject_w + 3 * k_dim + h_off) + c), inj3);
            }
        }
        half2 o0 = __floats2half2_rn(m0 * inv_hc, m1 * inv_hc);
        half2 o1 = __floats2half2_rn(m2 * inv_hc, m3 * inv_hc);
        half2 o2 = __floats2half2_rn(m4 * inv_hc, m5 * inv_hc);
        half2 o3 = __floats2half2_rn(m6 * inv_hc, m7 * inv_hc);
        uint4 out;
        out.x = *reinterpret_cast<const uint32_t*>(&o0);
        out.y = *reinterpret_cast<const uint32_t*>(&o1);
        out.z = *reinterpret_cast<const uint32_t*>(&o2);
        out.w = *reinterpret_cast<const uint32_t*>(&o3);
        mixed_u4[c] = out;
    }

    if constexpr (DO_POST && HC_STATIC == 4) {
        __shared__ float sh_inj[8][4];
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int num_warps = (int)blockDim.x >> 5;
        float v0 = gr_warp_sum(inj0);
        float v1 = gr_warp_sum(inj1);
        float v2 = gr_warp_sum(inj2);
        float v3 = gr_warp_sum(inj3);
        if (lane == 0) {
            sh_inj[warp][0] = v0;
            sh_inj[warp][1] = v1;
            sh_inj[warp][2] = v2;
            sh_inj[warp][3] = v3;
        }
        __syncthreads();
        if (tid < 4) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < num_warps) sum += sh_inj[w][tid];
            }
            float scaled = sum * inv_hc;
            post_out[(int64_t)r * 4 + tid] = __fdividef(2.0f, 1.0f + __expf(-scaled));
        }
    }
}

__global__ void gr_gate_mix_f16_kernel(
    const half* __restrict__ gate_f16,
    const half* __restrict__ norm_s_f16,
    half* __restrict__ mixed_f16,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t use_vec8)
{
    int r = (int)blockIdx.y;
    float inv_hc = 1.0f / (float)hc_mult;
    int64_t row_base = (int64_t)r * hc_mult * hidden_dim;

    if (use_vec8) {
        int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
        int d8_lim = hidden_dim >> 3;
        if (c >= d8_lim) return;
        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
        float m4 = 0.0f, m5 = 0.0f, m6 = 0.0f, m7 = 0.0f;
        for (int32_t h = 0; h < hc_mult; ++h) {
            int64_t off = row_base + (int64_t)h * hidden_dim;
            uint4 gv = reinterpret_cast<const uint4*>(gate_f16 + off)[c];
            uint4 nv = reinterpret_cast<const uint4*>(norm_s_f16 + off)[c];
            float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gv.x));
            float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gv.y));
            float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gv.z));
            float2 g3 = __half22float2(*reinterpret_cast<const half2*>(&gv.w));
            float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nv.x));
            float2 n1 = __half22float2(*reinterpret_cast<const half2*>(&nv.y));
            float2 n2 = __half22float2(*reinterpret_cast<const half2*>(&nv.z));
            float2 n3 = __half22float2(*reinterpret_cast<const half2*>(&nv.w));
            m0 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g0.x)), n0.x, m0);
            m1 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g0.y)), n0.y, m1);
            m2 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g1.x)), n1.x, m2);
            m3 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g1.y)), n1.y, m3);
            m4 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g2.x)), n2.x, m4);
            m5 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g2.y)), n2.y, m5);
            m6 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g3.x)), n3.x, m6);
            m7 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g3.y)), n3.y, m7);
        }
        half2 o0 = __floats2half2_rn(m0 * inv_hc, m1 * inv_hc);
        half2 o1 = __floats2half2_rn(m2 * inv_hc, m3 * inv_hc);
        half2 o2 = __floats2half2_rn(m4 * inv_hc, m5 * inv_hc);
        half2 o3 = __floats2half2_rn(m6 * inv_hc, m7 * inv_hc);
        uint4 out;
        out.x = *reinterpret_cast<const uint32_t*>(&o0);
        out.y = *reinterpret_cast<const uint32_t*>(&o1);
        out.z = *reinterpret_cast<const uint32_t*>(&o2);
        out.w = *reinterpret_cast<const uint32_t*>(&o3);
        reinterpret_cast<uint4*>(mixed_f16 + (int64_t)r * hidden_dim)[c] = out;
    } else {
        int d = (int)blockIdx.x * blockDim.x + threadIdx.x;
        if (d >= hidden_dim) return;
        float m = 0.0f;
        for (int32_t h = 0; h < hc_mult; ++h) {
            int64_t idx = row_base + (int64_t)h * hidden_dim + d;
            float g = __half2float(gate_f16[idx]);
            float n = __half2float(norm_s_f16[idx]);
            m = fmaf(__fdividef(1.0f, 1.0f + __expf(-g)), n, m);
        }
        mixed_f16[(int64_t)r * hidden_dim + d] = __float2half_rn(m * inv_hc);
    }
}


__device__ __forceinline__ uint32_t gr_smem_u32(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
#else
    (void)p;
    return 0u;
#endif
}

__device__ __forceinline__ void gr_ldmatrix_x4(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t addr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(addr));
#else
    a0 = a1 = a2 = a3 = 0u;
    (void)addr;
#endif
}

__device__ __forceinline__ void gr_ldmatrix_x2(
    uint32_t& b0, uint32_t& b1, uint32_t addr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(b0), "=r"(b1)
        : "r"(addr));
#else
    b0 = b1 = 0u;
    (void)addr;
#endif
}

__device__ __forceinline__ void gr_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0;
    (void)d1;
    (void)d2;
    (void)d3;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
#endif
}

__device__ __forceinline__ void gr_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0;
    (void)d1;
    (void)d2;
    (void)d3;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
#endif
}

__device__ __forceinline__ float gr_sigmoid_lut(float x, const uint16_t* __restrict__ lut) {
    float ax = fabsf(x);
    int idx = __float2int_rn(fminf(ax * 200.0f, 2047.0f));
    float s = (float)lut[idx] * (1.0f / 65535.0f);
    return (x >= 0.0f) ? s : (1.0f - s);
}

// Fused hc_up + SMEM 16-bit sigmoid LUT + stream-mix prefill kernel.
// Keeps t_f16[64, lowrank] (lowrank <= 256, multiple of 16) resident in SMEM across all
// hc_mult streams, computes up_w MMA tiles via Tensor Core m16n8k16, applies the SMEM
// 16-bit sigmoid LUT, multiplies by streaming norm_s_f16, and accumulates mixed_f16
// in registers without writing or reading an intermediate gate_f16 DRAM tensor.
template <int HC_STATIC>
__global__ __launch_bounds__(256, 2) void gr_fused_up_lut_mix_prefill_f16_kernel(
    const half* __restrict__ t_f16,
    const half* __restrict__ up_w,
    const half* __restrict__ norm_s_f16,
    half* __restrict__ mixed_f16,
    int32_t m_cur,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank)
{
    __shared__ alignas(16) half sh_t[64][264];
    __shared__ alignas(16) half sh_u[64][40];
    __shared__ alignas(16) uint16_t sh_sig_lut[2048];

    const int hc = (HC_STATIC > 0) ? HC_STATIC : hc_mult;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp >> 1;   // 0..3 (16 rows each -> 64 rows)
    const int warp_n = warp & 1;    // 0..1 (32 cols each -> 64 cols)
    const int d_tile = (int)blockIdx.x * 64;
    const int r_tile = (int)blockIdx.y * 64;
    const int64_t k_dim = (int64_t)hc * hidden_dim;

    // 1. Populate symmetric 16-bit sigmoid LUT in SMEM: x in [0, 10.24], dx = 0.005.
    #pragma unroll
    for (int i = tid; i < 2048; i += 256) {
        float s = __fdividef(1.0f, 1.0f + __expf(-(float)i * 0.005f));
        sh_sig_lut[i] = (uint16_t)__float2int_rn(s * 65535.0f);
    }

    // 2. Load t_f16[r_tile..r_tile+63, 0..lowrank-1] into SMEM once for all hc streams.
    const int lr8 = lowrank >> 3;
    const int total_t_u4 = 64 * lr8;
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    for (int idx = tid; idx < total_t_u4; idx += 256) {
        int rr = idx / lr8;
        int k8 = idx - rr * lr8;
        int r_glob = r_tile + rr;
        uint4 v = zero_u4;
        if (r_glob < m_cur) {
            v = __ldg(reinterpret_cast<const uint4*>(t_f16 + (int64_t)r_glob * lowrank) + k8);
        }
        *reinterpret_cast<uint4*>(&sh_t[rr][k8 << 3]) = v;
    }
    __syncthreads();

    float mix_acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        mix_acc[nt][0] = 0.0f;
        mix_acc[nt][1] = 0.0f;
        mix_acc[nt][2] = 0.0f;
        mix_acc[nt][3] = 0.0f;
    }

    const int u_n_local = tid >> 2;  // 0..63
    const int u_k8 = tid & 3;        // 0..3 (32 halfs per BK step)
    const int u_d_glob = d_tile + u_n_local;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int r0 = r_tile + warp_m * 16 + gid;
    const int r1 = r0 + 8;

    const int a_row = warp_m * 16 + (lane & 15);
    const int a_k_off = (lane >> 4) << 3;
    const int b_k_off = ((lane >> 3) & 1) << 3;

    #pragma unroll 1
    for (int h = 0; h < hc; ++h) {
        float gate_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            gate_acc[nt][0] = 0.0f;
            gate_acc[nt][1] = 0.0f;
            gate_acc[nt][2] = 0.0f;
            gate_acc[nt][3] = 0.0f;
        }

        const int64_t h_off = (int64_t)h * hidden_dim;
        const half* up_h_row = (u_d_glob < hidden_dim)
            ? (up_w + (h_off + u_d_glob) * lowrank)
            : nullptr;

        for (int k0 = 0; k0 < lowrank; k0 += 32) {
            int k_col = k0 + (u_k8 << 3);
            uint4 uv = zero_u4;
            if (up_h_row && k_col < lowrank) {
                uv = __ldg(reinterpret_cast<const uint4*>(up_h_row + k_col));
            }
            *reinterpret_cast<uint4*>(&sh_u[u_n_local][u_k8 << 3]) = uv;
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                if (k0 + kk < lowrank) {
                    uint32_t a0, a1, a2, a3;
                    gr_ldmatrix_x4(
                        a0, a1, a2, a3,
                        gr_smem_u32(&sh_t[a_row][k0 + kk + a_k_off]));
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        uint32_t b0, b1;
                        int b_row = warp_n * 32 + nt * 8 + (lane & 7);
                        gr_ldmatrix_x2(
                            b0, b1,
                            gr_smem_u32(&sh_u[b_row][kk + b_k_off]));
                        gr_mma_m16n8k16_f16(
                            gate_acc[nt][0], gate_acc[nt][1],
                            gate_acc[nt][2], gate_acc[nt][3],
                            a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            __syncthreads();
        }

        // Apply SMEM 16-bit sigmoid LUT and fuse stream-mix directly in registers.
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int d_col = d_tile + warp_n * 32 + nt * 8 + (tid_g << 1);
            if (d_col + 1 < hidden_dim) {
                if (r0 < m_cur) {
                    half2 nv = __ldg(reinterpret_cast<const half2*>(
                        norm_s_f16 + (int64_t)r0 * k_dim + h_off + d_col));
                    float2 nf = __half22float2(nv);
                    mix_acc[nt][0] = fmaf(gr_sigmoid_lut(gate_acc[nt][0], sh_sig_lut), nf.x, mix_acc[nt][0]);
                    mix_acc[nt][1] = fmaf(gr_sigmoid_lut(gate_acc[nt][1], sh_sig_lut), nf.y, mix_acc[nt][1]);
                }
                if (r1 < m_cur) {
                    half2 nv = __ldg(reinterpret_cast<const half2*>(
                        norm_s_f16 + (int64_t)r1 * k_dim + h_off + d_col));
                    float2 nf = __half22float2(nv);
                    mix_acc[nt][2] = fmaf(gr_sigmoid_lut(gate_acc[nt][2], sh_sig_lut), nf.x, mix_acc[nt][2]);
                    mix_acc[nt][3] = fmaf(gr_sigmoid_lut(gate_acc[nt][3], sh_sig_lut), nf.y, mix_acc[nt][3]);
                }
            }
        }
    }

    const float inv_hc = 1.0f / (float)hc;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int d_col = d_tile + warp_n * 32 + nt * 8 + (tid_g << 1);
        if (d_col + 1 < hidden_dim) {
            if (r0 < m_cur) {
                half2 out0 = __floats2half2_rn(mix_acc[nt][0] * inv_hc, mix_acc[nt][1] * inv_hc);
                *reinterpret_cast<half2*>(mixed_f16 + (int64_t)r0 * hidden_dim + d_col) = out0;
            }
            if (r1 < m_cur) {
                half2 out1 = __floats2half2_rn(mix_acc[nt][2] * inv_hc, mix_acc[nt][3] * inv_hc);
                *reinterpret_cast<half2*>(mixed_f16 + (int64_t)r1 * hidden_dim + d_col) = out1;
            }
        }
    }
}

// Fused apply + RMSNorm + exact FP16/BF16 N=4 inject_w Tensor Core MMA kernel.
// Computes norm_s_f16 and immediately consumes norm_s hot in SMEM via m16n8k16 MMA
// against inject_w[4, 4*hidden_dim], eliminating the DRAM re-read of norm_s_f16.
template <bool DO_APPLY, bool IS_BF16>
__global__ __launch_bounds__(256, 2) void gr_apply_and_norm_inject_prefill_mma_kernel(
    float* __restrict__ streams_f32,
    const half* __restrict__ sublayer_out_f16,
    const float* __restrict__ prev_post_f32,
    const half* __restrict__ next_hc_norm_w,
    const uint16_t* __restrict__ inject_w_u16,
    half* __restrict__ norm_s_f16,
    float* __restrict__ post_out,
    int32_t rows,
    int32_t hidden_dim,
    float rms_eps)
{
    es_internal::es_pdl_wait();
    __shared__ alignas(16) uint16_t sh_norm[16][136];
    __shared__ alignas(16) uint16_t sh_inj[8][136];
    __shared__ float sh_rmr[16];
    __shared__ float sh_acc[8][16][4];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_loc = tid >> 4;   // 0..15 (one half-warp per row)
    const int hlane = tid & 15;   // 0..15
    const int r_base = (int)blockIdx.x * 16;
    const int r = r_base + r_loc;
    const int64_t k_dim = (int64_t)4 * hidden_dim;
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);

    // Zero padded rows 4..7 of sh_inj once for m16n8k16.
    if (tid < 64) {
        int o = 4 + (tid >> 4);
        int c8 = (tid & 15) << 3;
        *reinterpret_cast<uint4*>(&sh_inj[o][c8]) = zero_u4;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const bool vec_s = ((reinterpret_cast<uintptr_t>(streams_f32) & 15) == 0);
    const bool vec_sub = (!DO_APPLY || ((reinterpret_cast<uintptr_t>(sublayer_out_f16) & 7) == 0));
    const bool vec_nw = (!next_hc_norm_w || ((reinterpret_cast<uintptr_t>(next_hc_norm_w) & 15) == 0));
    const bool vec_inj = ((reinterpret_cast<uintptr_t>(inject_w_u16) & 15) == 0);
    const float inv_hidden_dim = __fdividef(1.0f, (float)hidden_dim);

    gr_pdl_wait();

    #pragma unroll 1
    for (int h = 0; h < 4; ++h) {
        const int64_t h_off = (int64_t)h * hidden_dim;
        float* s_ptr = (r < rows) ? (streams_f32 + (int64_t)r * k_dim + h_off) : nullptr;

        // Pass 1: optional residual apply + RMSNorm energy over hidden_dim.
        float sq = 0.0f;
        if (s_ptr) {
            if constexpr (DO_APPLY) {
                const float pw = __ldcg(prev_post_f32 + (int64_t)r * 4 + h);
                const half* sub_ptr = sublayer_out_f16 + (int64_t)r * hidden_dim;
                if (vec_s && vec_sub) {
                    float4* s4 = reinterpret_cast<float4*>(s_ptr);
                    const uint2* sub2 = reinterpret_cast<const uint2*>(sub_ptr);
                    int d4_lim = hidden_dim >> 2;
                    for (int c = hlane; c < d4_lim; c += 16) {
                        float4 sv = s4[c];
                        uint2 raw_sub = __ldg(sub2 + c);
                        float2 d01 = __half22float2(*reinterpret_cast<const half2*>(&raw_sub.x));
                        float2 d23 = __half22float2(*reinterpret_cast<const half2*>(&raw_sub.y));
                        sv.x = fmaf(pw, d01.x, sv.x);
                        sv.y = fmaf(pw, d01.y, sv.y);
                        sv.z = fmaf(pw, d23.x, sv.z);
                        sv.w = fmaf(pw, d23.y, sv.w);
                        s4[c] = sv;
                        sq = fmaf(sv.x, sv.x, fmaf(sv.y, sv.y, fmaf(sv.z, sv.z, fmaf(sv.w, sv.w, sq))));
                    }
                } else {
                    for (int d = hlane; d < hidden_dim; d += 16) {
                        float sv = fmaf(pw, __half2float(sub_ptr[d]), s_ptr[d]);
                        s_ptr[d] = sv;
                        sq = fmaf(sv, sv, sq);
                    }
                }
            } else {
                if (vec_s) {
                    const float4* s4 = reinterpret_cast<const float4*>(s_ptr);
                    int d4_lim = hidden_dim >> 2;
                    for (int c = hlane; c < d4_lim; c += 16) {
                        float4 sv = __ldcg(s4 + c);
                        sq = fmaf(sv.x, sv.x, fmaf(sv.y, sv.y, fmaf(sv.z, sv.z, fmaf(sv.w, sv.w, sq))));
                    }
                } else {
                    for (int d = hlane; d < hidden_dim; d += 16) {
                        float sv = s_ptr[d];
                        sq = fmaf(sv, sv, sq);
                    }
                }
            }
        }
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
        if (hlane == 0) {
            sh_rmr[r_loc] = (r < rows) ? rsqrtf(sq * inv_hidden_dim + rms_eps) : 0.0f;
        }
        __syncthreads();

        const float rmr = sh_rmr[r_loc];
        const half* nw_ptr = next_hc_norm_w ? (next_hc_norm_w + h_off) : nullptr;
        half* dst_ptr = (r < rows) ? (norm_s_f16 + (int64_t)r * k_dim + h_off) : nullptr;

        // Pass 2: normalize into norm_s_f16 + SMEM sh_norm[16][128], and run m16n8k16 MMA.
        for (int d0 = 0; d0 < hidden_dim; d0 += 128) {
            const int d_rem = (hidden_dim - d0 < 128) ? (hidden_dim - d0) : 128;
            const int d_off = hlane << 3;
            uint4 sm_u4 = zero_u4;
            if (s_ptr && d_off < d_rem) {
                float vals[8];
                if (vec_s) {
                    const float4* s4 = reinterpret_cast<const float4*>(s_ptr + d0 + d_off);
                    float4 sv0 = s4[0];
                    float4 sv1 = s4[1];
                    vals[0] = sv0.x;
                    vals[1] = sv0.y;
                    vals[2] = sv0.z;
                    vals[3] = sv0.w;
                    vals[4] = sv1.x;
                    vals[5] = sv1.y;
                    vals[6] = sv1.z;
                    vals[7] = sv1.w;
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) vals[i] = s_ptr[d0 + d_off + i];
                }
                if (nw_ptr) {
                    if (vec_nw) {
                        uint4 nw_u4 = __ldg(reinterpret_cast<const uint4*>(nw_ptr + d0 + d_off));
                        float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&nw_u4.x));
                        float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&nw_u4.y));
                        float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&nw_u4.z));
                        float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&nw_u4.w));
                        vals[0] *= rmr * (1.0f + w0.x); vals[1] *= rmr * (1.0f + w0.y);
                        vals[2] *= rmr * (1.0f + w1.x); vals[3] *= rmr * (1.0f + w1.y);
                        vals[4] *= rmr * (1.0f + w2.x); vals[5] *= rmr * (1.0f + w2.y);
                        vals[6] *= rmr * (1.0f + w3.x); vals[7] *= rmr * (1.0f + w3.y);
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            vals[i] *= rmr * (1.0f + __half2float(nw_ptr[d0 + d_off + i]));
                        }
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) vals[i] *= rmr;
                }

                half2 h0 = __floats2half2_rn(vals[0], vals[1]);
                half2 h1 = __floats2half2_rn(vals[2], vals[3]);
                half2 h2 = __floats2half2_rn(vals[4], vals[5]);
                half2 h3 = __floats2half2_rn(vals[6], vals[7]);
                uint4 f16_u4;
                f16_u4.x = *reinterpret_cast<const uint32_t*>(&h0);
                f16_u4.y = *reinterpret_cast<const uint32_t*>(&h1);
                f16_u4.z = *reinterpret_cast<const uint32_t*>(&h2);
                f16_u4.w = *reinterpret_cast<const uint32_t*>(&h3);
                *reinterpret_cast<uint4*>(dst_ptr + d0 + d_off) = f16_u4;

                if constexpr (IS_BF16) {
                    __nv_bfloat162 b0 = __floats2bfloat162_rn(vals[0], vals[1]);
                    __nv_bfloat162 b1 = __floats2bfloat162_rn(vals[2], vals[3]);
                    __nv_bfloat162 b2 = __floats2bfloat162_rn(vals[4], vals[5]);
                    __nv_bfloat162 b3 = __floats2bfloat162_rn(vals[6], vals[7]);
                    sm_u4.x = *reinterpret_cast<const uint32_t*>(&b0);
                    sm_u4.y = *reinterpret_cast<const uint32_t*>(&b1);
                    sm_u4.z = *reinterpret_cast<const uint32_t*>(&b2);
                    sm_u4.w = *reinterpret_cast<const uint32_t*>(&b3);
                } else {
                    sm_u4 = f16_u4;
                }
            }
            *reinterpret_cast<uint4*>(&sh_norm[r_loc][d_off]) = sm_u4;

            if (tid < 64) {
                int o = tid >> 4;
                int c8 = (tid & 15) << 3;
                uint4 wv = zero_u4;
                if (c8 < d_rem) {
                    const uint16_t* wsrc = inject_w_u16 + (int64_t)o * k_dim + h_off + d0 + c8;
                    if (vec_inj) {
                        wv = __ldg(reinterpret_cast<const uint4*>(wsrc));
                    } else {
                        uint16_t tmp[8];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) tmp[i] = __ldg(wsrc + i);
                        wv = *reinterpret_cast<const uint4*>(tmp);
                    }
                }
                *reinterpret_cast<uint4*>(&sh_inj[o][c8]) = wv;
            }
            __syncthreads();

            const int k_sub = warp * 16;
            if (k_sub < d_rem) {
                uint32_t a0, a1, a2, a3, b0, b1;
                gr_ldmatrix_x4(
                    a0, a1, a2, a3,
                    gr_smem_u32(&sh_norm[lane & 15][k_sub + ((lane >> 4) << 3)]));
                gr_ldmatrix_x2(
                    b0, b1,
                    gr_smem_u32(&sh_inj[lane & 7][k_sub + (((lane >> 3) & 1) << 3)]));
                if constexpr (IS_BF16) {
                    gr_mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
                } else {
                    gr_mma_m16n8k16_f16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }
    }

    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    if (tid_g < 2) {
        sh_acc[warp][gid][tid_g * 2 + 0]     = acc0;
        sh_acc[warp][gid][tid_g * 2 + 1]     = acc1;
        sh_acc[warp][gid + 8][tid_g * 2 + 0] = acc2;
        sh_acc[warp][gid + 8][tid_g * 2 + 1] = acc3;
    }
    __syncthreads();

    if (tid < 64) {
        const int rl = tid >> 2;
        const int o = tid & 3;
        const int r_out = r_base + rl;
        if (r_out < rows) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += sh_acc[w][rl][o];
            float scaled = sum * 0.25f;
            post_out[(int64_t)r_out * 4 + o] = __fdividef(2.0f, 1.0f + __expf(-scaled));
        }
    }

    gr_pdl_trigger();
}


}  // namespace

namespace gr_pre_internal {

cudaError_t launch_prefill_inject_f16(
    const half* norm_s_f16, const half* inject_w, float* post_tile,
    int32_t m_cur, int32_t k_i32, int32_t hc_mult, float inv_hc,
    dim3 inj_grid, cudaStream_t cu_stream)
{
    gr_prefill_inject_f16_kernel<<<inj_grid, 128, 0, cu_stream>>>(
        norm_s_f16, inject_w, post_tile, m_cur, k_i32, hc_mult, inv_hc);
    return cudaGetLastError();
}

cudaError_t launch_fused_up_lut_mix_prefill_f16(
    const half* t_f16, const half* up_w, const half* norm_s_f16, half* mixed_tile,
    int32_t m_cur, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    dim3 fused_grid, cudaStream_t cu_stream)
{
    if (hc_mult == 4) {
        gr_fused_up_lut_mix_prefill_f16_kernel<4><<<fused_grid, 256, 0, cu_stream>>>(
            t_f16, up_w, norm_s_f16, mixed_tile, m_cur, hidden_dim, hc_mult, lowrank);
    } else {
        gr_fused_up_lut_mix_prefill_f16_kernel<0><<<fused_grid, 256, 0, cu_stream>>>(
            t_f16, up_w, norm_s_f16, mixed_tile, m_cur, hidden_dim, hc_mult, lowrank);
    }
    return cudaGetLastError();
}

cudaError_t launch_gate_mix_f16_vec8_row(
    bool fuse_post_in_mix, int32_t hc_mult,
    const half* gate_f16, const half* norm_s_f16, const half* inject_w,
    float* post_tile, half* mixed_tile, int32_t m_cur, int32_t mix_threads,
    int32_t hidden_dim, cudaStream_t cu_stream)
{
    if (fuse_post_in_mix) {
        gr_gate_mix_f16_vec8_row_kernel<true, 4><<<(unsigned)m_cur, mix_threads, 0, cu_stream>>>(
            gate_f16, norm_s_f16, inject_w, post_tile, mixed_tile, hidden_dim, hc_mult);
    } else if (hc_mult == 4) {
        gr_gate_mix_f16_vec8_row_kernel<false, 4><<<(unsigned)m_cur, mix_threads, 0, cu_stream>>>(
            gate_f16, norm_s_f16, nullptr, nullptr, mixed_tile, hidden_dim, hc_mult);
    } else {
        gr_gate_mix_f16_vec8_row_kernel<false, 0><<<(unsigned)m_cur, mix_threads, 0, cu_stream>>>(
            gate_f16, norm_s_f16, nullptr, nullptr, mixed_tile, hidden_dim, hc_mult);
    }
    return cudaGetLastError();
}

cudaError_t launch_gate_mix_f16(
    const half* gate_f16, const half* norm_s_f16, half* mixed_tile,
    int32_t hidden_dim, int32_t hc_mult, int32_t m_cur, cudaStream_t cu_stream)
{
    dim3 mix_grid((unsigned)((hidden_dim + 255) / 256), (unsigned)m_cur, 1);
    gr_gate_mix_f16_kernel<<<mix_grid, 256, 0, cu_stream>>>(
        gate_f16, norm_s_f16, mixed_tile, hidden_dim, hc_mult, 0);
    return cudaGetLastError();
}

cudaError_t launch_apply_and_norm_inject_prefill_mma(
    bool do_apply, bool is_bf16,
    float* streams_f32, const half* sublayer_out_f16, const float* prev_post_f32,
    const half* next_hc_norm_w, const uint16_t* inject_w,
    half* norm_s_f16, float* post_out, int32_t rows, int32_t hidden_dim,
    float rms_eps, dim3 grid, cudaStream_t cu_stream)
{
    if (do_apply) {
        if (is_bf16) {
            return launch_kernel_pdl(
                gr_apply_and_norm_inject_prefill_mma_kernel<true, true>, grid, dim3(256u), 0, cu_stream,
                streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w, inject_w,
                norm_s_f16, post_out, rows, hidden_dim, rms_eps);
        }
        return launch_kernel_pdl(
            gr_apply_and_norm_inject_prefill_mma_kernel<true, false>, grid, dim3(256u), 0, cu_stream,
            streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w, inject_w,
            norm_s_f16, post_out, rows, hidden_dim, rms_eps);
    }
    return launch_kernel_pdl(
        gr_apply_and_norm_inject_prefill_mma_kernel<false, false>, grid, dim3(256u), 0, cu_stream,
        streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w, inject_w,
        norm_s_f16, post_out, rows, hidden_dim, rms_eps);
}

}  // namespace gr_pre_internal
