// Multi-arch FlashAttention-3 (BF16 & FP8 E4M3 w/ optional warp-shuffle FWHT).
// Tile: BM=128, BN=64, 8 consumer warps + 1 producer warp (288 threads/CTA),
// 3-stage cp.async ring buffer, XOR-swizzled SMEM, folded log2(448) softmax scale,
// 8x8 register V transpose (no LDS.U16 bank conflicts), zero BF16 rounding after FWHT.
// SageAttention2 lives in attn_sage2.cu.
// Tensor layout: BSHD row-major contiguous BF16.

#include "attn_common.cuh"
#include "es_kernels/diffusion.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

using namespace es_attn;

template <int HD>
__device__ __forceinline__ void fa3_bf16_3stage_body(
    __nv_bfloat16* __restrict__ sh_kv,
    uint32_t* __restrict__ sh_q,
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out,
    int32_t q_len, int32_t kv_len, int32_t n_qh, int32_t n_kvh,
    int32_t is_causal, float scale_l2, int32_t vec8, int32_t out_al16)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int SE = kBlockN * HD;
    constexpr int DT8 = HD / 8;
    constexpr int KS = HD / 16;
    constexpr int NT8 = kBlockN / 8;
    constexpr int NT16 = kBlockN / 16;
    constexpr bool kQInSmem = (HD == 128);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int bi = blockIdx.z, qh = blockIdx.y, kvh = qh / (n_qh / n_kvh);
    const int q_off = kv_len - q_len;
    const int64_t kv_rs = int64_t(n_kvh) * HD;
    const __nv_bfloat16* kb = k + int64_t(bi) * kv_len * kv_rs;
    const __nv_bfloat16* vb = v + int64_t(bi) * kv_len * kv_rs;
    const int kv_ho = kvh * HD;
    const int blk_lim = attn_block_k_lim(blockIdx.x * kBlockM, q_len, q_off, kv_len, is_causal);
    const int num_tiles = (blk_lim > 0) ? ((blk_lim + kBlockN - 1) / kBlockN) : 0;
    const int total_steps = num_tiles * 2;
    if (warp == kProdWarp) {
        attn_producer_3stage<HD>(sh_kv, kb, vb, total_steps, blk_lim, kv_rs, kv_ho, lane, vec8, out_al16, num_tiles);
        return;
    }
    const int ctid = tid, gid = lane >> 2, tlg = lane & 3, wqr = warp * 16;
    const int qi_lo = static_cast<int>(blockIdx.x) * kBlockM + wqr + gid, qi_hi = qi_lo + 8;
    const bool act_lo = (qi_lo < q_len), act_hi = (qi_hi < q_len);
    uint32_t qr[kQInSmem ? 1 : KS][4];
    {
        const int64_t q_rs_ld = int64_t(n_qh) * HD;
        const __nv_bfloat16* qb = q + int64_t(bi) * q_len * q_rs_ld + qh * HD;
        const __nv_bfloat16* qpl = act_lo ? (qb + int64_t(qi_lo) * q_rs_ld) : nullptr;
        const __nv_bfloat16* qph = act_hi ? (qb + int64_t(qi_hi) * q_rs_ld) : nullptr;
        #pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            const int c = ks * 16 + tlg * 2;
            const uint32_t qv0 = qpl ? (vec8 ? *reinterpret_cast<const uint32_t*>(qpl + c) : attn_ld_bf162(qpl + c)) : 0u;
            const uint32_t qv1 = qph ? (vec8 ? *reinterpret_cast<const uint32_t*>(qph + c) : attn_ld_bf162(qph + c)) : 0u;
            const uint32_t qv2 = qpl ? (vec8 ? *reinterpret_cast<const uint32_t*>(qpl + c + 8) : attn_ld_bf162(qpl + c + 8)) : 0u;
            const uint32_t qv3 = qph ? (vec8 ? *reinterpret_cast<const uint32_t*>(qph + c + 8) : attn_ld_bf162(qph + c + 8)) : 0u;
            if constexpr (kQInSmem) {
                sh_q[(ks * 4 + 0) * kConsThr + ctid] = qv0;
                sh_q[(ks * 4 + 1) * kConsThr + ctid] = qv1;
                sh_q[(ks * 4 + 2) * kConsThr + ctid] = qv2;
                sh_q[(ks * 4 + 3) * kConsThr + ctid] = qv3;
            } else {
                qr[ks][0] = qv0;
                qr[ks][1] = qv1;
                qr[ks][2] = qv2;
                qr[ks][3] = qv3;
            }
        }
    }
    float o[DT8][4];
    #pragma unroll
    for (int d = 0; d < DT8; ++d) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.0f;
    float m_lo = -INFINITY, m_hi = -INFINITY, l_lo = 0.0f, l_hi = 0.0f;
    const int kl_lo = act_lo ? attn_k_lim(qi_lo, q_off, kv_len, is_causal) : 0;
    const int kl_hi = act_hi ? attn_k_lim(qi_hi, q_off, kv_len, is_causal) : 0;
    for (int t = 0; t < num_tiles; ++t) {
        const int sks = t * 2, svs = sks + 1, sk_sl = sks % kRingStages, sv_sl = svs % kRingStages, kb0 = t * kBlockN;
        const int ld_r = lane & 15, ld_hi = lane >> 4, swz_m = ld_r & 7;
        attn_bar(1 + sk_sl, kTotalThr);
        const __nv_bfloat16* sk = sh_kv + sk_sl * SE;
        float s[NT8][4];
        #pragma unroll
        for (int n = 0; n < NT8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
        constexpr int kKsUnroll = kQInSmem ? 1 : KS;
        const uint32_t* sh_q_loc = kQInSmem
            ? reinterpret_cast<const uint32_t*>(sh_kv + kRingStages * SE)
            : nullptr;
        #pragma unroll kKsUnroll
        for (int ks = 0; ks < KS; ++ks) {
            const uint32_t qv0 = kQInSmem ? sh_q_loc[(ks * 4 + 0) * kConsThr + ctid] : qr[ks][0];
            const uint32_t qv1 = kQInSmem ? sh_q_loc[(ks * 4 + 1) * kConsThr + ctid] : qr[ks][1];
            const uint32_t qv2 = kQInSmem ? sh_q_loc[(ks * 4 + 2) * kConsThr + ctid] : qr[ks][2];
            const uint32_t qv3 = kQInSmem ? sh_q_loc[(ks * 4 + 3) * kConsThr + ctid] : qr[ks][3];
            const int kc8 = (ks * 2 + ld_hi) ^ swz_m;
            #pragma unroll
            for (int nt = 0; nt < NT16; ++nt) {
                uint32_t b00, b10, b01, b11;
                attn_ldm_x4(b00, b10, b01, b11, sk + (nt * 16 + ld_r) * HD + (kc8 << 3));
                attn_mma_bf16(s[nt * 2], qv0, qv1, qv2, qv3, b00, b01);
                attn_mma_bf16(s[nt * 2 + 1], qv0, qv1, qv2, qv3, b10, b11);
            }
        }
        if (sks + kRingStages < total_steps) attn_bar(4 + sk_sl, kTotalThr);
        const bool unm = (!is_causal) ? (kb0 + kBlockN <= kv_len)
                                      : ((kb0 + kBlockN <= kl_lo) && (kb0 + kBlockN <= kl_hi));
        float rml = -INFINITY, rmh = -INFINITY;
        #pragma unroll
        for (int n = 0; n < NT8; ++n) {
            if (unm) {
                s[n][0] *= scale_l2;
                s[n][1] *= scale_l2;
                s[n][2] *= scale_l2;
                s[n][3] *= scale_l2;
            } else {
                const int kj0 = kb0 + n * 8 + tlg * 2, kj1 = kj0 + 1;
                s[n][0] = (act_lo && kj0 < kl_lo) ? (s[n][0] * scale_l2) : -INFINITY;
                s[n][1] = (act_lo && kj1 < kl_lo) ? (s[n][1] * scale_l2) : -INFINITY;
                s[n][2] = (act_hi && kj0 < kl_hi) ? (s[n][2] * scale_l2) : -INFINITY;
                s[n][3] = (act_hi && kj1 < kl_hi) ? (s[n][3] * scale_l2) : -INFINITY;
            }
            rml = fmaxf(rml, fmaxf(s[n][0], s[n][1]));
            rmh = fmaxf(rmh, fmaxf(s[n][2], s[n][3]));
        }
        const float mln = fmaxf(m_lo, attn_qmax(rml)), mhn = fmaxf(m_hi, attn_qmax(rmh));
        const float al = (m_lo == -INFINITY) ? 0.0f : attn_ex2(m_lo - mln);
        const float ah = (m_hi == -INFINITY) ? 0.0f : attn_ex2(m_hi - mhn);
        const float sl = (mln == -INFINITY) ? 0.0f : mln, sh = (mhn == -INFINITY) ? 0.0f : mhn;
        if (__any_sync(0xFFFFFFFFu, (al != 1.0f) || (ah != 1.0f))) {
            #pragma unroll
            for (int d = 0; d < DT8; ++d) {
                o[d][0] *= al;
                o[d][1] *= al;
                o[d][2] *= ah;
                o[d][3] *= ah;
            }
        }
        float psl = 0.0f, psh = 0.0f;
        attn_bar(1 + sv_sl, kTotalThr);
        const __nv_bfloat16* sv = sh_kv + sv_sl * SE;
        if constexpr (kQInSmem) {
            uint32_t* sh_p = reinterpret_cast<uint32_t*>(sh_kv + kRingStages * SE) + (KS * 4 * kConsThr);
            #pragma unroll
            for (int nt = 0; nt < NT16; ++nt) {
                const float p00 = attn_ex2(s[nt * 2][0] - sl), p01 = attn_ex2(s[nt * 2][1] - sl);
                const float p02 = attn_ex2(s[nt * 2][2] - sh), p03 = attn_ex2(s[nt * 2][3] - sh);
                const float p10 = attn_ex2(s[nt * 2 + 1][0] - sl), p11 = attn_ex2(s[nt * 2 + 1][1] - sl);
                const float p12 = attn_ex2(s[nt * 2 + 1][2] - sh), p13 = attn_ex2(s[nt * 2 + 1][3] - sh);
                psl += (p00 + p01) + (p10 + p11);
                psh += (p02 + p03) + (p12 + p13);
                sh_p[(nt * 4 + 0) * kConsThr + ctid] = attn_pack_bf162(p00, p01);
                sh_p[(nt * 4 + 1) * kConsThr + ctid] = attn_pack_bf162(p02, p03);
                sh_p[(nt * 4 + 2) * kConsThr + ctid] = attn_pack_bf162(p10, p11);
                sh_p[(nt * 4 + 3) * kConsThr + ctid] = attn_pack_bf162(p12, p13);
            }
            #pragma unroll
            for (int nt = 0; nt < NT16; ++nt) {
                const uint32_t pa0 = sh_p[(nt * 4 + 0) * kConsThr + ctid];
                const uint32_t pa1 = sh_p[(nt * 4 + 1) * kConsThr + ctid];
                const uint32_t pa2 = sh_p[(nt * 4 + 2) * kConsThr + ctid];
                const uint32_t pa3 = sh_p[(nt * 4 + 3) * kConsThr + ctid];
                const __nv_bfloat16* svr = sv + (nt * 16 + ld_r) * HD;
                #pragma unroll
                for (int dt = 0; dt < DT8; dt += 2) {
                    uint32_t v00, v01, v10, v11;
                    attn_ldm_x4_t(v00, v01, v10, v11, svr + (((dt + ld_hi) ^ swz_m) << 3));
                    attn_mma_bf16(o[dt], pa0, pa1, pa2, pa3, v00, v01);
                    attn_mma_bf16(o[dt + 1], pa0, pa1, pa2, pa3, v10, v11);
                }
                __syncwarp();
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < NT16; ++nt) {
                const float p00 = attn_ex2(s[nt * 2][0] - sl), p01 = attn_ex2(s[nt * 2][1] - sl);
                const float p02 = attn_ex2(s[nt * 2][2] - sh), p03 = attn_ex2(s[nt * 2][3] - sh);
                const float p10 = attn_ex2(s[nt * 2 + 1][0] - sl), p11 = attn_ex2(s[nt * 2 + 1][1] - sl);
                const float p12 = attn_ex2(s[nt * 2 + 1][2] - sh), p13 = attn_ex2(s[nt * 2 + 1][3] - sh);
                psl += (p00 + p01) + (p10 + p11);
                psh += (p02 + p03) + (p12 + p13);
                const uint32_t pa0 = attn_pack_bf162(p00, p01), pa1 = attn_pack_bf162(p02, p03);
                const uint32_t pa2 = attn_pack_bf162(p10, p11), pa3 = attn_pack_bf162(p12, p13);
                const __nv_bfloat16* svr = sv + (nt * 16 + ld_r) * HD;
                #pragma unroll
                for (int dt = 0; dt < DT8; dt += 2) {
                    uint32_t v00, v01, v10, v11;
                    attn_ldm_x4_t(v00, v01, v10, v11, svr + (((dt + ld_hi) ^ swz_m) << 3));
                    attn_mma_bf16(o[dt], pa0, pa1, pa2, pa3, v00, v01);
                    attn_mma_bf16(o[dt + 1], pa0, pa1, pa2, pa3, v10, v11);
                }
            }
        }
        l_lo = l_lo * al + attn_qsum(psl);
        l_hi = l_hi * ah + attn_qsum(psh);
        m_lo = mln; m_hi = mhn;
        if (svs + kRingStages < total_steps) attn_bar(4 + sv_sl, kTotalThr);
    }
    {
        const int q0_st = static_cast<int>(blockIdx.x) * kBlockM;
        const int64_t q_rs_st = int64_t(n_qh) * HD;
        __nv_bfloat16* ob_st = out + int64_t(blockIdx.z) * q_len * q_rs_st;
        const int q_ho_st = static_cast<int>(blockIdx.y) * HD;
        attn_store_out<HD>(ob_st, sh_kv, o, nullptr, (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f,
            (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f, 0.0f, 0.0f,
            num_tiles, out_al16, q0_st, q_len, wqr, qi_lo, qi_hi, act_lo, act_hi, gid, tlg, lane, q_rs_st, q_ho_st);
    }
#else
    (void)sh_kv;
    (void)sh_q;
    (void)q;
    (void)k;
    (void)v;
    (void)out;
    (void)q_len;
    (void)kv_len;
    (void)n_qh;
    (void)n_kvh;
    (void)is_causal;
    (void)scale_l2;
    (void)vec8;
    (void)out_al16;
    __trap();
#endif
}

template <int HD>
__global__ __launch_bounds__(kTotalThr, 1) void fa3_bf16_3stage_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out,
    int32_t q_len, int32_t kv_len, int32_t n_qh, int32_t n_kvh,
    int32_t is_causal, float scale_l2, int32_t vec8, int32_t out_al16)
{
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    __nv_bfloat16* sh_kv = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
    uint32_t* sh_q = (HD == 128)
        ? reinterpret_cast<uint32_t*>(dyn_smem + kRingStages * kBlockN * HD * sizeof(__nv_bfloat16))
        : nullptr;
    fa3_bf16_3stage_body<HD>(sh_kv, sh_q, q, k, v, out, q_len, kv_len, n_qh, n_kvh, is_causal, scale_l2, vec8, out_al16);
}

template <int HD, bool USE_FWHT>
__global__ __launch_bounds__(kTotalThr, 1) void fa3_fp8_unified_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out,
    int32_t q_len, int32_t kv_len, int32_t n_qh, int32_t n_kvh,
    int32_t is_causal, float scale_l2, int32_t vec8, int32_t out_al16)
{
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    __nv_bfloat16* sh_kv = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
#if ES_ARCH_HAS_FP8_MMA
    constexpr int SE = kBlockN * HD;
    constexpr int DT8 = HD / 8, KS32 = HD / 32, NT8 = kBlockN / 8;
    constexpr int WPR_SHIFT = (HD == 128) ? 5 : 4;  // HD / 4 = 32 or 16
    constexpr int WPR_MASK = (1 << WPR_SHIFT) - 1;
    uint8_t* sh_kf = dyn_smem + kRingStages * SE * sizeof(__nv_bfloat16);
    // Overlap sh_k_fwht (float) and sh_vft (uint8_t) since K FWHT finishes before V arrives.
    uint8_t* sh_vft = sh_kf + kBlockN * HD;
    float* sh_k_fwht = reinterpret_cast<float*>(sh_vft);
    constexpr size_t kUnionBytes = USE_FWHT ? (size_t(kBlockN) * HD * sizeof(float))
                                            : (size_t(HD) * kBlockN);
    float* sh_vs = reinterpret_cast<float*>(sh_vft + kUnionBytes);
    float* sh_red = sh_vs + HD;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int bi = blockIdx.z, qh = blockIdx.y, kvh = qh / (n_qh / n_kvh), q0 = blockIdx.x * kBlockM;
    const int q_off = kv_len - q_len;
    const int64_t q_rs = int64_t(n_qh) * HD, kv_rs = int64_t(n_kvh) * HD;
    const __nv_bfloat16* qb = q + int64_t(bi) * q_len * q_rs;
    const __nv_bfloat16* kb = k + int64_t(bi) * kv_len * kv_rs;
    const __nv_bfloat16* vb = v + int64_t(bi) * kv_len * kv_rs;
    __nv_bfloat16* ob = out + int64_t(bi) * q_len * q_rs;
    const int q_ho = qh * HD, kv_ho = kvh * HD;
    const int blk_lim = attn_block_k_lim(q0, q_len, q_off, kv_len, is_causal);
    const int num_tiles = (blk_lim > 0) ? ((blk_lim + kBlockN - 1) / kBlockN) : 0;
    const int total_steps = num_tiles * 2;
    if (warp == kProdWarp) {
        attn_producer_3stage<HD>(sh_kv, kb, vb, total_steps, blk_lim, kv_rs, kv_ho, lane, vec8, out_al16, num_tiles);
        return;
    }
    const int ctid = tid, gid = lane >> 2, tlg = lane & 3, wqr = warp * 16;
    const int qi_lo = q0 + wqr + gid, qi_hi = qi_lo + 8;
    const bool act_lo = (qi_lo < q_len), act_hi = (qi_hi < q_len);
    float* my_qr = sh_k_fwht + warp * HD;
    uint32_t qr[KS32][4];
    float qs_lo = 1.0f, qs_hi = 1.0f;
    for (int h = 0; h < 2; ++h) {
        const int base_qr = q0 + wqr + h * 8;
        for (int g = 0; g < 8; ++g) {
            const int qi_g = base_qr + g;
            const __nv_bfloat16* qp_g = (qi_g < q_len) ? (qb + int64_t(qi_g) * q_rs + q_ho) : nullptr;
            float am = 0.0f;
            if constexpr (HD == 128) {
                float x0 = qp_g ? attn_fin(__bfloat162float(qp_g[lane * 4 + 0])) : 0.0f;
                float x1 = qp_g ? attn_fin(__bfloat162float(qp_g[lane * 4 + 1])) : 0.0f;
                float x2 = qp_g ? attn_fin(__bfloat162float(qp_g[lane * 4 + 2])) : 0.0f;
                float x3 = qp_g ? attn_fin(__bfloat162float(qp_g[lane * 4 + 3])) : 0.0f;
                if constexpr (USE_FWHT) attn_fwht_128_shfl(x0, x1, x2, x3, lane);
                *reinterpret_cast<float4*>(my_qr + lane * 4) = make_float4(x0, x1, x2, x3);
                am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
            } else {
                float x0 = qp_g ? attn_fin(__bfloat162float(qp_g[lane * 2 + 0])) : 0.0f;
                float x1 = qp_g ? attn_fin(__bfloat162float(qp_g[lane * 2 + 1])) : 0.0f;
                if constexpr (USE_FWHT) attn_fwht_64_shfl(x0, x1, lane);
                *reinterpret_cast<float2*>(my_qr + lane * 2) = make_float2(x0, x1);
                am = fmaxf(fabsf(x0), fabsf(x1));
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
            __syncwarp();
            if (gid == g) {
                float qsc = 0.0f, qin = 0.0f;
                attn_fp8_scale(am, qsc, qin);
                if (h == 0) qs_lo = qsc; else qs_hi = qsc;
                #pragma unroll
                for (int ks = 0; ks < KS32; ++ks) {
                    const int c = ks * 32 + tlg * 4;
                    const float4 a = *reinterpret_cast<const float4*>(my_qr + c);
                    const float4 b = *reinterpret_cast<const float4*>(my_qr + c + 16);
                    const uint32_t p0 = attn_f4_e4m3(a.x * qin, a.y * qin, a.z * qin, a.w * qin);
                    const uint32_t p1 = attn_f4_e4m3(b.x * qin, b.y * qin, b.z * qin, b.w * qin);
                    if (h == 0) {
                        qr[ks][0] = p0;
                        qr[ks][2] = p1;
                    } else {
                        qr[ks][1] = p0;
                        qr[ks][3] = p1;
                    }
                }
            }
            __syncwarp();
        }
    }
    attn_bar(7, kConsThr);
    float o[DT8][4];
    #pragma unroll
    for (int d = 0; d < DT8; ++d) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.0f;
    float m_lo = -INFINITY, m_hi = -INFINITY, l_lo = 0.0f, l_hi = 0.0f;
    const int kl_lo = act_lo ? attn_k_lim(qi_lo, q_off, kv_len, is_causal) : 0;
    const int kl_hi = act_hi ? attn_k_lim(qi_hi, q_off, kv_len, is_causal) : 0;
    for (int t = 0; t < num_tiles; ++t) {
        const int sks = t * 2, svs = sks + 1, sk_sl = sks % kRingStages, sv_sl = svs % kRingStages, kb0 = t * kBlockN;
        const int vrows = ((blk_lim - kb0) < kBlockN) ? (blk_lim - kb0) : kBlockN;
        attn_bar(1 + sk_sl, kTotalThr);
        const __nv_bfloat16* sk = sh_kv + sk_sl * SE;
        float kam = 0.0f;
        if constexpr (USE_FWHT) {
            // Warp-shuffle FWHT on K kept in FP32 SMEM (zero BF16 rounding before FP8 quant!).
            for (int r = warp; r < vrows; r += kConsWarps) {
                if constexpr (HD == 128) {
                    const uint2 u = *reinterpret_cast<const uint2*>(
                        sk + r * HD + (attn_swz(r, lane >> 1) << 3) + ((lane & 1) << 2));
                    const float2 f0 = es_diff_internal::bf162_to_f2(u.x);
                    const float2 f1 = es_diff_internal::bf162_to_f2(u.y);
                    float x0 = attn_fin(f0.x), x1 = attn_fin(f0.y), x2 = attn_fin(f1.x), x3 = attn_fin(f1.y);
                    attn_fwht_128_shfl(x0, x1, x2, x3, lane);
                    kam = fmaxf(kam, fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))));
                    *reinterpret_cast<float4*>(sh_k_fwht + r * HD + lane * 4) = make_float4(x0, x1, x2, x3);
                } else {
                    const uint32_t u = *reinterpret_cast<const uint32_t*>(
                        sk + r * HD + (attn_swz(r, lane >> 2) << 3) + ((lane & 3) << 1));
                    const float2 f0 = es_diff_internal::bf162_to_f2(u);
                    float x0 = attn_fin(f0.x), x1 = attn_fin(f0.y);
                    attn_fwht_64_shfl(x0, x1, lane);
                    kam = fmaxf(kam, fmaxf(fabsf(x0), fabsf(x1)));
                    *reinterpret_cast<float2*>(sh_k_fwht + r * HD + lane * 2) = make_float2(x0, x1);
                }
            }
            const float kmax = attn_cons_max(kam, sh_red, ctid);
            if (sks + kRingStages < total_steps) attn_bar(4 + sk_sl, kTotalThr);
            float ksc = 0.0f, kin = 0.0f;
            attn_fp8_scale(kmax, ksc, kin);
            for (int wi = ctid; wi < kBlockN * (HD / 4); wi += kConsThr) {
                const int r = wi >> WPR_SHIFT, c4 = wi & WPR_MASK;
                uint32_t pk = 0u;
                if (r < vrows && kin > 0.0f) {
                    const float4 fv = *reinterpret_cast<const float4*>(sh_k_fwht + r * HD + (c4 << 2));
                    pk = attn_f4_e4m3(fv.x * kin, fv.y * kin, fv.z * kin, fv.w * kin);
                }
                *reinterpret_cast<uint32_t*>(sh_kf + r * HD + (attn_swz(r, c4) << 2)) = pk;
            }
            attn_bar(7, kConsThr);
            const float slc = qs_lo * ksc * scale_l2, shc = qs_hi * ksc * scale_l2;
            float s[NT8][4];
            #pragma unroll
            for (int n = 0; n < NT8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < KS32; ++ks) {
                #pragma unroll
                for (int nt = 0; nt < NT8; ++nt) {
                    const int kr = nt * 8 + gid, c4 = ks * 8 + tlg;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sh_kf + kr * HD + (attn_swz(kr, c4) << 2));
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sh_kf + kr * HD + (attn_swz(kr, c4 + 4) << 2));
                    attn_mma_fp8(s[nt], qr[ks][0], qr[ks][1], qr[ks][2], qr[ks][3], b0, b1);
                }
            }
            const bool unm = (!is_causal) ? (kb0 + kBlockN <= kv_len)
                                          : ((kb0 + kBlockN <= kl_lo) && (kb0 + kBlockN <= kl_hi));
            float rml = -INFINITY, rmh = -INFINITY;
            #pragma unroll
            for (int n = 0; n < NT8; ++n) {
                if (unm) {
                s[n][0] *= slc;
                s[n][1] *= slc;
                s[n][2] *= shc;
                s[n][3] *= shc;
            } else {
                    const int kj0 = kb0 + n * 8 + tlg * 2, kj1 = kj0 + 1;
                    s[n][0] = (act_lo && kj0 < kl_lo) ? (s[n][0] * slc) : -INFINITY;
                    s[n][1] = (act_lo && kj1 < kl_lo) ? (s[n][1] * slc) : -INFINITY;
                    s[n][2] = (act_hi && kj0 < kl_hi) ? (s[n][2] * shc) : -INFINITY;
                    s[n][3] = (act_hi && kj1 < kl_hi) ? (s[n][3] * shc) : -INFINITY;
                }
                rml = fmaxf(rml, fmaxf(s[n][0], s[n][1]));
                rmh = fmaxf(rmh, fmaxf(s[n][2], s[n][3]));
            }
            const float mln = fmaxf(m_lo, attn_qmax(rml)), mhn = fmaxf(m_hi, attn_qmax(rmh));
            const float al = (m_lo == -INFINITY) ? 0.0f : attn_ex2(m_lo - mln);
            const float ah = (m_hi == -INFINITY) ? 0.0f : attn_ex2(m_hi - mhn);
            // Fold log2(448) into sl/sh so ex2 outputs P scaled directly for FP8 E4M3!
            const float sl_p = ((mln == -INFINITY) ? 0.0f : mln) - kLog2Fp8Max;
            const float sh_p = ((mhn == -INFINITY) ? 0.0f : mhn) - kLog2Fp8Max;
            float psl = 0.0f, psh = 0.0f;
            uint16_t plo[NT8], phi[NT8];
            #pragma unroll
            for (int n = 0; n < NT8; ++n) {
                const float p0 = attn_ex2(s[n][0] - sl_p), p1 = attn_ex2(s[n][1] - sl_p);
                const float p2 = attn_ex2(s[n][2] - sh_p), p3 = attn_ex2(s[n][3] - sh_p);
                psl += p0 + p1; psh += p2 + p3;
                plo[n] = attn_f2_e4m3(p0, p1);
                phi[n] = attn_f2_e4m3(p2, p3);
            }
            l_lo = l_lo * al + attn_qsum(psl);
            l_hi = l_hi * ah + attn_qsum(psh);
            m_lo = mln;
            m_hi = mhn;
            attn_bar(1 + sv_sl, kTotalThr);
            attn_quant_transpose_v_fp8<HD, false>(sh_kv + sv_sl * SE, nullptr, sh_vft, sh_vs, vrows, ctid);
            attn_bar(7, kConsThr);
            if (svs + kRingStages < total_steps) attn_bar(4 + sv_sl, kTotalThr);
            #pragma unroll
            for (int dt = 0; dt < DT8; ++dt) {
                const int d = dt * 8 + gid;
                float to[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int kp = 0; kp < (kBlockN / 32); ++kp) {
                    uint32_t pa0, pa1, pa2, pa3;
                    attn_pack_p_fp8(pa0, pa1, pa2, pa3, plo, phi, kp * 4, gid, tlg);
                    const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(sh_vft + d * kBlockN + (attn_swz(d, kp * 8 + tlg) << 2));
                    const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(sh_vft + d * kBlockN + (attn_swz(d, kp * 8 + 4 + tlg) << 2));
                    attn_mma_fp8(to, pa0, pa1, pa2, pa3, vb0, vb1);
                }
                const float vs0 = sh_vs[dt * 8 + tlg * 2], vs1 = sh_vs[dt * 8 + tlg * 2 + 1];
                o[dt][0] = fmaf(o[dt][0], al, to[0] * vs0); o[dt][1] = fmaf(o[dt][1], al, to[1] * vs1);
                o[dt][2] = fmaf(o[dt][2], ah, to[2] * vs0); o[dt][3] = fmaf(o[dt][3], ah, to[3] * vs1);
            }
        } else {
            // Vectorized uint4 amax + uint4 BF16->FP8 quant for K (zero div/mod).
            const int u4_per_row = HD / 8;
            const int total_u4 = vrows * u4_per_row;
            const uint4* sk_u4 = reinterpret_cast<const uint4*>(sk);
            for (int i = ctid; i < total_u4; i += kConsThr) {
                const uint4 u = sk_u4[i];
                const float2 f0 = es_diff_internal::bf162_to_f2(u.x);
                const float2 f1 = es_diff_internal::bf162_to_f2(u.y);
                const float2 f2 = es_diff_internal::bf162_to_f2(u.z);
                const float2 f3 = es_diff_internal::bf162_to_f2(u.w);
                kam = fmaxf(kam, fmaxf(fabsf(attn_fin(f0.x)), fabsf(attn_fin(f0.y))));
                kam = fmaxf(kam, fmaxf(fabsf(attn_fin(f1.x)), fabsf(attn_fin(f1.y))));
                kam = fmaxf(kam, fmaxf(fabsf(attn_fin(f2.x)), fabsf(attn_fin(f2.y))));
                kam = fmaxf(kam, fmaxf(fabsf(attn_fin(f3.x)), fabsf(attn_fin(f3.y))));
            }
            const float kmax = attn_cons_max(kam, sh_red, ctid);
            float ksc = 0.0f, kin = 0.0f;
            attn_fp8_scale(kmax, ksc, kin);
            for (int wi = ctid; wi < kBlockN * (HD / 4); wi += kConsThr) {
                const int r = wi >> WPR_SHIFT, c4 = wi & WPR_MASK;
                uint32_t pk = 0u;
                if (r < vrows && kin > 0.0f) {
                    const uint2 u = *reinterpret_cast<const uint2*>(
                        sk + r * HD + (attn_swz(r, c4 >> 1) << 3) + ((c4 & 1) << 2));
                    const float2 f0 = es_diff_internal::bf162_to_f2(u.x);
                    const float2 f1 = es_diff_internal::bf162_to_f2(u.y);
                    pk = attn_f4_e4m3(attn_fin(f0.x) * kin, attn_fin(f0.y) * kin,
                                      attn_fin(f1.x) * kin, attn_fin(f1.y) * kin);
                }
                *reinterpret_cast<uint32_t*>(sh_kf + r * HD + (attn_swz(r, c4) << 2)) = pk;
            }
            attn_bar(7, kConsThr);
            if (sks + kRingStages < total_steps) attn_bar(4 + sk_sl, kTotalThr);
            const float slc = qs_lo * ksc * scale_l2, shc = qs_hi * ksc * scale_l2;
            float s[NT8][4];
            #pragma unroll
            for (int n = 0; n < NT8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < KS32; ++ks) {
                #pragma unroll
                for (int nt = 0; nt < NT8; ++nt) {
                    const int kr = nt * 8 + gid, c4 = ks * 8 + tlg;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sh_kf + kr * HD + (attn_swz(kr, c4) << 2));
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sh_kf + kr * HD + (attn_swz(kr, c4 + 4) << 2));
                    attn_mma_fp8(s[nt], qr[ks][0], qr[ks][1], qr[ks][2], qr[ks][3], b0, b1);
                }
            }
            const bool unm = (!is_causal) ? (kb0 + kBlockN <= kv_len)
                                          : ((kb0 + kBlockN <= kl_lo) && (kb0 + kBlockN <= kl_hi));
            float rml = -INFINITY, rmh = -INFINITY;
            #pragma unroll
            for (int n = 0; n < NT8; ++n) {
                if (unm) {
                s[n][0] *= slc;
                s[n][1] *= slc;
                s[n][2] *= shc;
                s[n][3] *= shc;
            } else {
                    const int kj0 = kb0 + n * 8 + tlg * 2, kj1 = kj0 + 1;
                    s[n][0] = (act_lo && kj0 < kl_lo) ? (s[n][0] * slc) : -INFINITY;
                    s[n][1] = (act_lo && kj1 < kl_lo) ? (s[n][1] * slc) : -INFINITY;
                    s[n][2] = (act_hi && kj0 < kl_hi) ? (s[n][2] * shc) : -INFINITY;
                    s[n][3] = (act_hi && kj1 < kl_hi) ? (s[n][3] * shc) : -INFINITY;
                }
                rml = fmaxf(rml, fmaxf(s[n][0], s[n][1]));
                rmh = fmaxf(rmh, fmaxf(s[n][2], s[n][3]));
            }
            const float mln = fmaxf(m_lo, attn_qmax(rml)), mhn = fmaxf(m_hi, attn_qmax(rmh));
            const float al = (m_lo == -INFINITY) ? 0.0f : attn_ex2(m_lo - mln);
            const float ah = (m_hi == -INFINITY) ? 0.0f : attn_ex2(m_hi - mhn);
            const float sl_p = ((mln == -INFINITY) ? 0.0f : mln) - kLog2Fp8Max;
            const float sh_p = ((mhn == -INFINITY) ? 0.0f : mhn) - kLog2Fp8Max;
            float psl = 0.0f, psh = 0.0f;
            uint16_t plo[NT8], phi[NT8];
            #pragma unroll
            for (int n = 0; n < NT8; ++n) {
                const float p0 = attn_ex2(s[n][0] - sl_p), p1 = attn_ex2(s[n][1] - sl_p);
                const float p2 = attn_ex2(s[n][2] - sh_p), p3 = attn_ex2(s[n][3] - sh_p);
                psl += p0 + p1; psh += p2 + p3;
                plo[n] = attn_f2_e4m3(p0, p1);
                phi[n] = attn_f2_e4m3(p2, p3);
            }
            l_lo = l_lo * al + attn_qsum(psl);
            l_hi = l_hi * ah + attn_qsum(psh);
            m_lo = mln;
            m_hi = mhn;
            attn_bar(1 + sv_sl, kTotalThr);
            attn_quant_transpose_v_fp8<HD, false>(sh_kv + sv_sl * SE, nullptr, sh_vft, sh_vs, vrows, ctid);
            attn_bar(7, kConsThr);
            if (svs + kRingStages < total_steps) attn_bar(4 + sv_sl, kTotalThr);
            #pragma unroll
            for (int dt = 0; dt < DT8; ++dt) {
                const int d = dt * 8 + gid;
                float to[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int kp = 0; kp < (kBlockN / 32); ++kp) {
                    uint32_t pa0, pa1, pa2, pa3;
                    attn_pack_p_fp8(pa0, pa1, pa2, pa3, plo, phi, kp * 4, gid, tlg);
                    const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(sh_vft + d * kBlockN + (attn_swz(d, kp * 8 + tlg) << 2));
                    const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(sh_vft + d * kBlockN + (attn_swz(d, kp * 8 + 4 + tlg) << 2));
                    attn_mma_fp8(to, pa0, pa1, pa2, pa3, vb0, vb1);
                }
                const float vs0 = sh_vs[dt * 8 + tlg * 2], vs1 = sh_vs[dt * 8 + tlg * 2 + 1];
                o[dt][0] = fmaf(o[dt][0], al, to[0] * vs0); o[dt][1] = fmaf(o[dt][1], al, to[1] * vs1);
                o[dt][2] = fmaf(o[dt][2], ah, to[2] * vs0); o[dt][3] = fmaf(o[dt][3], ah, to[3] * vs1);
            }
        }
    }
    // l_lo/l_hi are scaled by kFp8Max (448); pass inv_l = 448 / l to recover unscaled P*V / sum(P).
    attn_store_out<HD>(ob, sh_kv, o, nullptr,
        (l_lo > 0.0f) ? (kFp8Max / l_lo) : 0.0f,
        (l_hi > 0.0f) ? (kFp8Max / l_hi) : 0.0f, 0.0f, 0.0f,
        num_tiles, out_al16, q0, q_len, wqr, qi_lo, qi_hi, act_lo, act_hi, gid, tlg, lane, q_rs, q_ho);
#else
    (void)USE_FWHT;
    uint32_t* sh_q = (HD == 128)
        ? reinterpret_cast<uint32_t*>(dyn_smem + kRingStages * kBlockN * HD * sizeof(__nv_bfloat16))
        : nullptr;
    fa3_bf16_3stage_body<HD>(sh_kv, sh_q, q, k, v, out, q_len, kv_len, n_qh, n_kvh, is_causal, scale_l2, vec8, out_al16);
#endif
}

template <int HD>
inline size_t fa3_bf16_smem_bytes() {
    constexpr size_t kv = size_t(kRingStages) * kBlockN * HD * sizeof(__nv_bfloat16);
    constexpr size_t q_soa = (HD == 128) ? (size_t(HD / 16) * 4 * kConsThr * sizeof(uint32_t)) : 0ULL;
    constexpr size_t p_soa = (HD == 128) ? (size_t(kBlockN / 16) * 4 * kConsThr * sizeof(uint32_t)) : 0ULL;
    return (kv + q_soa + p_soa + 15ULL) & ~15ULL;
}

template <int HD, bool USE_FWHT>
inline size_t fa3_fp8_smem_bytes() {
    constexpr size_t kv = size_t(kRingStages) * kBlockN * HD * sizeof(__nv_bfloat16);
    constexpr size_t kf = size_t(kBlockN) * HD;
    constexpr size_t un = USE_FWHT ? (size_t(kBlockN) * HD * sizeof(float)) : (size_t(HD) * kBlockN);
    constexpr size_t tail = size_t(HD + kConsWarps + 4) * sizeof(float);
    return (kv + kf + un + tail + 15ULL) & ~15ULL;
}

}  // namespace

extern "C" es_status_t es_diff_fa3_bf16(
    void* out, const void* q, const void* k, const void* v,
    int32_t batch, int32_t q_len, int32_t kv_len, int32_t n_q_heads, int32_t n_kv_heads,
    int32_t head_dim, float scale, int32_t is_causal, int32_t force_bf16_path, es_stream_t stream)
{
    (void)force_bf16_path;
    const es_status_t st = validate_attn(out, q, k, v, batch, q_len, kv_len, n_q_heads, n_kv_heads, head_dim, scale, is_causal);
    if (st != ES_OK) return st;
    const int32_t v8 = (((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) | reinterpret_cast<uintptr_t>(v)) & 15u) == 0) ? 1 : 0;
    const int32_t oa = ((reinterpret_cast<uintptr_t>(out) & 15u) == 0) ? 1 : 0;
    const int64_t gx64 = (static_cast<int64_t>(q_len) + kBlockM - 1LL) / kBlockM;
    if (gx64 <= 0 || gx64 > 2147483647LL || n_q_heads > 65535 || batch > 65535) {
        return ES_ERR_INVALID_ARG;
    }
    const dim3 g(static_cast<unsigned>(gx64), static_cast<unsigned>(n_q_heads), static_cast<unsigned>(batch));
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const es_diff_internal::DiffDevCap cap = es_diff_internal::query_dev_cap();
    static std::atomic<uint8_t> b128[16] = {};
    if (head_dim == 64) {
        const size_t sm = fa3_bf16_smem_bytes<64>();
        fa3_bf16_3stage_kernel<64><<<g, kTotalThr, sm, s>>>(
            static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
            static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out),
            q_len, kv_len, n_q_heads, n_kv_heads, is_causal ? 1 : 0, scale * kLog2e, v8, oa);
    } else {
        const size_t sm = fa3_bf16_smem_bytes<128>();
        if (cap.valid && !ensure_dyn_smem_attr(fa3_bf16_3stage_kernel<128>, sm, cap.dev, b128, s)) return ES_ERR_CUDA;
        fa3_bf16_3stage_kernel<128><<<g, kTotalThr, sm, s>>>(
            static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
            static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out),
            q_len, kv_len, n_q_heads, n_kv_heads, is_causal ? 1 : 0, scale * kLog2e, v8, oa);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_fa3_fp8(
    void* out, const void* q, const void* k, const void* v,
    int32_t batch, int32_t q_len, int32_t kv_len, int32_t n_q_heads, int32_t n_kv_heads,
    int32_t head_dim, float scale, int32_t is_causal, int32_t use_hadamard, int32_t force_bf16_path, es_stream_t stream)
{
    const es_status_t st = validate_attn(out, q, k, v, batch, q_len, kv_len, n_q_heads, n_kv_heads, head_dim, scale, is_causal);
    if (st != ES_OK) return st;
    const int32_t v8 = (((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) | reinterpret_cast<uintptr_t>(v)) & 15u) == 0) ? 1 : 0;
    const int32_t oa = ((reinterpret_cast<uintptr_t>(out) & 15u) == 0) ? 1 : 0;
    const int64_t gx64 = (static_cast<int64_t>(q_len) + kBlockM - 1LL) / kBlockM;
    if (gx64 <= 0 || gx64 > 2147483647LL || n_q_heads > 65535 || batch > 65535) {
        return ES_ERR_INVALID_ARG;
    }
    const dim3 g(static_cast<unsigned>(gx64), static_cast<unsigned>(n_q_heads), static_cast<unsigned>(batch));
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const es_diff_internal::DiffDevCap cap = es_diff_internal::query_dev_cap();
    bool launched_fp8 = false;
    if (!force_bf16_path && cap.valid && cap.has_fp8_mma) {
        static std::atomic<uint8_t> f64_0[16] = {}, f64_1[16] = {}, f128_0[16] = {}, f128_1[16] = {};
        if (head_dim == 64) {
            if (use_hadamard) {
                const size_t sm = fa3_fp8_smem_bytes<64, true>();
                if (ensure_dyn_smem_attr(fa3_fp8_unified_kernel<64, true>, sm, cap.dev, f64_1, s)) {
                    fa3_fp8_unified_kernel<64, true><<<g, kTotalThr, sm, s>>>(
                        static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
                        static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out),
                        q_len, kv_len, n_q_heads, n_kv_heads, is_causal ? 1 : 0, scale * kLog2e, v8, oa);
                    launched_fp8 = true;
                }
            } else {
                const size_t sm = fa3_fp8_smem_bytes<64, false>();
                if (ensure_dyn_smem_attr(fa3_fp8_unified_kernel<64, false>, sm, cap.dev, f64_0, s)) {
                    fa3_fp8_unified_kernel<64, false><<<g, kTotalThr, sm, s>>>(
                        static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
                        static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out),
                        q_len, kv_len, n_q_heads, n_kv_heads, is_causal ? 1 : 0, scale * kLog2e, v8, oa);
                    launched_fp8 = true;
                }
            }
        } else {
            if (use_hadamard) {
                const size_t sm = fa3_fp8_smem_bytes<128, true>();
                if (ensure_dyn_smem_attr(fa3_fp8_unified_kernel<128, true>, sm, cap.dev, f128_1, s)) {
                    fa3_fp8_unified_kernel<128, true><<<g, kTotalThr, sm, s>>>(
                        static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
                        static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out),
                        q_len, kv_len, n_q_heads, n_kv_heads, is_causal ? 1 : 0, scale * kLog2e, v8, oa);
                    launched_fp8 = true;
                }
            } else {
                const size_t sm = fa3_fp8_smem_bytes<128, false>();
                if (ensure_dyn_smem_attr(fa3_fp8_unified_kernel<128, false>, sm, cap.dev, f128_0, s)) {
                    fa3_fp8_unified_kernel<128, false><<<g, kTotalThr, sm, s>>>(
                        static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
                        static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out),
                        q_len, kv_len, n_q_heads, n_kv_heads, is_causal ? 1 : 0, scale * kLog2e, v8, oa);
                    launched_fp8 = true;
                }
            }
        }
    }
    if (!launched_fp8) {
        static std::atomic<uint8_t> b128_fb[16] = {};
        if (head_dim == 64) {
            const size_t sm = fa3_bf16_smem_bytes<64>();
            fa3_bf16_3stage_kernel<64><<<g, kTotalThr, sm, s>>>(
                static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
                static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out),
                q_len, kv_len, n_q_heads, n_kv_heads, is_causal ? 1 : 0, scale * kLog2e, v8, oa);
        } else {
            const size_t sm = fa3_bf16_smem_bytes<128>();
            if (cap.valid && !ensure_dyn_smem_attr(fa3_bf16_3stage_kernel<128>, sm, cap.dev, b128_fb, s)) return ES_ERR_CUDA;
            fa3_bf16_3stage_kernel<128><<<g, kTotalThr, sm, s>>>(
                static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
                static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out),
                q_len, kv_len, n_q_heads, n_kv_heads, is_causal ? 1 : 0, scale * kLog2e, v8, oa);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
