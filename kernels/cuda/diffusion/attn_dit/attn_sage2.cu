// Multi-arch SageAttention2 (INT8 m16n8k32 QK^T + FP8/BF16 P*V with Q/K/V smoothing).
// Non-causal K/V/Q per-head means are computed once in a coalesced uint4 reduction
// kernel (eliminating O(q_len/BM * kv_len) redundant reads inside the attention kernel).
// Tile: BM=128, BN=64, 8 consumer warps + 1 producer warp (288 threads/CTA),
// 3-stage cp.async ring buffer, 8x8 register V transpose, folded log2(448) softmax.

#include "attn_common.cuh"
#include "diffusion_lt.cuh"
#include "es_kernels/diffusion.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

using namespace es_attn;

// Coalesced uint4 per-head mean reduction for non-causal SageAttention2.
// Writes km[batch, n_kvh, HD], vm[batch, n_kvh, HD], qm[batch, n_qh, HD].
template <int HD>
__global__ __launch_bounds__(256) void sage_attn2_means_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    float* __restrict__ km_out,
    float* __restrict__ vm_out,
    float* __restrict__ qm_out,
    int32_t q_len,
    int32_t kv_len,
    int32_t n_qh,
    int32_t n_kvh,
    int32_t vec8_ok)
{
    constexpr int D8 = HD / 8;  // 8 or 16
    constexpr int ROWS_PER_STEP = 256 / D8;  // 32 or 16
    __shared__ float sh_sum[ROWS_PER_STEP][HD];

    const int bi = blockIdx.y;
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int r_id = tid / D8;
    const int c8 = tid - r_id * D8;
    const int d0 = c8 << 3;

    auto reduce_tensor_head = [&](const __nv_bfloat16* base, int32_t seq_len, int64_t row_stride, float* dst) {
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
        const __nv_bfloat16* hp = base + (int64_t(bi) * seq_len * row_stride) + int64_t(head) * HD;
        if (vec8_ok) {
            for (int r = r_id; r < seq_len; r += ROWS_PER_STEP) {
                const uint4 u = *reinterpret_cast<const uint4*>(hp + int64_t(r) * row_stride + d0);
                const float2 f0 = es_diff_internal::bf162_to_f2(u.x);
                const float2 f1 = es_diff_internal::bf162_to_f2(u.y);
                const float2 f2 = es_diff_internal::bf162_to_f2(u.z);
                const float2 f3 = es_diff_internal::bf162_to_f2(u.w);
                s0 += f0.x;
                s1 += f0.y;
                s2 += f1.x;
                s3 += f1.y;
                s4 += f2.x;
                s5 += f2.y;
                s6 += f3.x;
                s7 += f3.y;
            }
        } else {
            for (int r = r_id; r < seq_len; r += ROWS_PER_STEP) {
                const __nv_bfloat16* rp = hp + int64_t(r) * row_stride + d0;
                s0 += __bfloat162float(rp[0]);
                s1 += __bfloat162float(rp[1]);
                s2 += __bfloat162float(rp[2]);
                s3 += __bfloat162float(rp[3]);
                s4 += __bfloat162float(rp[4]);
                s5 += __bfloat162float(rp[5]);
                s6 += __bfloat162float(rp[6]);
                s7 += __bfloat162float(rp[7]);
            }
        }
        sh_sum[r_id][d0 + 0] = s0; sh_sum[r_id][d0 + 1] = s1;
        sh_sum[r_id][d0 + 2] = s2; sh_sum[r_id][d0 + 3] = s3;
        sh_sum[r_id][d0 + 4] = s4; sh_sum[r_id][d0 + 5] = s5;
        sh_sum[r_id][d0 + 6] = s6; sh_sum[r_id][d0 + 7] = s7;
        __syncthreads();
        if (tid < HD) {
            float ts = 0.0f;
            #pragma unroll
            for (int rr = 0; rr < ROWS_PER_STEP; ++rr) {
                ts += sh_sum[rr][tid];
            }
            // Every row in [0, seq_len) contributes unconditionally to every channel.
            dst[tid] = (seq_len > 0) ? (ts / static_cast<float>(seq_len)) : 0.0f;
        }
        __syncthreads();
    };

    const int64_t q_rs = int64_t(n_qh) * HD;
    const int64_t kv_rs = int64_t(n_kvh) * HD;
    if (head < n_kvh) {
        reduce_tensor_head(k, kv_len, kv_rs, km_out + (int64_t(bi) * n_kvh + head) * HD);
        reduce_tensor_head(v, kv_len, kv_rs, vm_out + (int64_t(bi) * n_kvh + head) * HD);
    }
    if (head < n_qh) {
        reduce_tensor_head(q, q_len, q_rs, qm_out + (int64_t(bi) * n_qh + head) * HD);
    }
}

template <int HD, bool USE_FP8_PV>
__global__ __launch_bounds__(kTotalThr, 1) void sage_attn2_3stage_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out,
    const float* __restrict__ km_g, const float* __restrict__ vm_g, const float* __restrict__ qm_g,
    int32_t q_len, int32_t kv_len, int32_t n_qh, int32_t n_kvh,
    int32_t is_causal, float scale_l2, int32_t vec8, int32_t out_al16)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    constexpr bool kFp8Pv = USE_FP8_PV && (ES_ARCH_HAS_FP8_MMA != 0);
    constexpr int SE = kBlockN * HD, DT8 = HD / 8, KS32 = HD / 32, NT8 = kBlockN / 8, NT16 = kBlockN / 16;
    constexpr int WPR_SHIFT = (HD == 128) ? 5 : 4;
    constexpr int WPR_MASK = (1 << WPR_SHIFT) - 1;
    constexpr bool kQInSmem = (HD == 128);

    constexpr int kSmemKiOff = kRingStages * SE * static_cast<int>(sizeof(__nv_bfloat16));
    constexpr int kSmemVqOff = kSmemKiOff + kBlockN * HD;
    constexpr int kSmemFOff = kSmemVqOff + (kFp8Pv ? (HD * kBlockN) : 16);
    constexpr int kSmemKmOff = kSmemFOff;
    constexpr int kSmemVmOff = kSmemKmOff + HD * static_cast<int>(sizeof(float));
    constexpr int kSmemQmOff = kSmemVmOff + HD * static_cast<int>(sizeof(float));
    constexpr int kSmemQmKOff = kSmemQmOff + HD * static_cast<int>(sizeof(float));
    constexpr int kSmemKsOff = kSmemQmKOff + kBlockN * static_cast<int>(sizeof(float));
    constexpr int kSmemKinOff = kSmemKsOff + kBlockN * static_cast<int>(sizeof(float));
    constexpr int kSmemVsOff = kSmemKinOff + kBlockN * static_cast<int>(sizeof(float));
    constexpr int kSmemQOff = kSmemVsOff + (kFp8Pv ? HD : 4) * static_cast<int>(sizeof(float));

    __nv_bfloat16* sh_kv = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
    uint8_t* sh_ki = dyn_smem + kSmemKiOff;
    uint8_t* sh_vq = dyn_smem + kSmemVqOff;
    float* sh_km = reinterpret_cast<float*>(dyn_smem + kSmemKmOff);
    float* sh_vm = reinterpret_cast<float*>(dyn_smem + kSmemVmOff);
    float* sh_qm = reinterpret_cast<float*>(dyn_smem + kSmemQmOff);
    float* sh_qm_k = reinterpret_cast<float*>(dyn_smem + kSmemQmKOff);
    float* sh_ks = reinterpret_cast<float*>(dyn_smem + kSmemKsOff);
    float* sh_kin = reinterpret_cast<float*>(dyn_smem + kSmemKinOff);
    float* sh_vs = reinterpret_cast<float*>(dyn_smem + kSmemVsOff);
    uint32_t* sh_q = reinterpret_cast<uint32_t*>(dyn_smem + kSmemQOff);
    (void)sh_vq;
    (void)sh_vs;
    (void)sh_q;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int bi = blockIdx.z, qh = blockIdx.y, kvh = qh / (n_qh / n_kvh);
    const int q_off = kv_len - q_len;
    const int64_t kv_rs = int64_t(n_kvh) * HD;
    const __nv_bfloat16* kb = k + int64_t(bi) * kv_len * kv_rs;
    const __nv_bfloat16* vb = v + int64_t(bi) * kv_len * kv_rs;
    const int kv_ho = kvh * HD;
    const int blk_lim = attn_block_k_lim(static_cast<int>(blockIdx.x) * kBlockM, q_len, q_off, kv_len, is_causal);
    const int num_tiles = (blk_lim > 0) ? ((blk_lim + kBlockN - 1) / kBlockN) : 0;
    const int total_steps = num_tiles * 2;

    if (tid < HD) {
        if (is_causal) {
            // Exact zero means guarantee zero future-token leakage under causal masking.
            sh_km[tid] = 0.0f;
            sh_vm[tid] = 0.0f;
            sh_qm[tid] = 0.0f;
        } else if (km_g && vm_g && qm_g) {
            sh_km[tid] = km_g[(int64_t(bi) * n_kvh + kvh) * HD + tid];
            sh_vm[tid] = vm_g[(int64_t(bi) * n_kvh + kvh) * HD + tid];
            sh_qm[tid] = qm_g[(int64_t(bi) * n_qh + qh) * HD + tid];
        } else {
            // Fallback only if stream capture prevents scratch allocation on first call.
            const int64_t q_rs_fb = int64_t(n_qh) * HD;
            const __nv_bfloat16* qb_fb = q + int64_t(bi) * q_len * q_rs_fb + qh * HD;
            float ks = 0.0f, vs = 0.0f, qs = 0.0f;
            int kc = 0, vc = 0, qcf = 0;
            for (int r = 0; r < kv_len; ++r) {
                const int64_t off = int64_t(r) * kv_rs + kv_ho + tid;
                const float kv = __bfloat162float(kb[off]), vv = __bfloat162float(vb[off]);
                if (isfinite(kv)) { ks += kv; ++kc; }
                if (isfinite(vv)) { vs += vv; ++vc; }
            }
            for (int r = 0; r < q_len; ++r) {
                const float qv = __bfloat162float(qb_fb[int64_t(r) * q_rs_fb + tid]);
                if (isfinite(qv)) { qs += qv; ++qcf; }
            }
            sh_km[tid] = (kc > 0) ? (ks / static_cast<float>(kc)) : 0.0f;
            sh_vm[tid] = (vc > 0) ? (vs / static_cast<float>(vc)) : 0.0f;
            sh_qm[tid] = (qcf > 0) ? (qs / static_cast<float>(qcf)) : 0.0f;
        }
    }
    __syncthreads();
    if (warp == kProdWarp) {
        attn_producer_3stage<HD>(sh_kv, kb, vb, total_steps, blk_lim, kv_rs, kv_ho, lane, vec8, out_al16, num_tiles);
        return;
    }
    const int ctid = tid, gid = lane >> 2, tlg = lane & 3, wqr = warp * 16;
    const int qi_lo = static_cast<int>(blockIdx.x) * kBlockM + wqr + gid, qi_hi = qi_lo + 8;
    const bool act_lo = (qi_lo < q_len), act_hi = (qi_hi < q_len);
    float qsl = 0.0f, qsh = 0.0f;
    uint32_t qr[kQInSmem ? 1 : KS32][4];
    {
        const int64_t q_rs_ld = int64_t(n_qh) * HD;
        const __nv_bfloat16* qb = q + int64_t(bi) * q_len * q_rs_ld + qh * HD;
        const __nv_bfloat16* qpl = act_lo ? (qb + int64_t(qi_lo) * q_rs_ld) : nullptr;
        const __nv_bfloat16* qph = act_hi ? (qb + int64_t(qi_hi) * q_rs_ld) : nullptr;
        float qal = 0.0f, qah = 0.0f;
        for (int d = tlg; d < HD; d += 4) {
            const float qm = sh_qm[d];
            if (qpl) { const float v0 = __bfloat162float(qpl[d]) - qm; if (isfinite(v0)) qal = fmaxf(qal, fabsf(v0)); }
            if (qph) { const float v1 = __bfloat162float(qph[d]) - qm; if (isfinite(v1)) qah = fmaxf(qah, fabsf(v1)); }
        }
        qal = attn_qmax(qal); qah = attn_qmax(qah);
        float qil = 0.0f, qih = 0.0f;
        attn_i8_scale(qal, qsl, qil); attn_i8_scale(qah, qsh, qih);
        #pragma unroll
        for (int ks = 0; ks < KS32; ++ks) {
            const int c = ks * 32 + tlg * 4;
            const uint32_t qv0 = qpl ? attn_f4_s8(attn_csub(__bfloat162float(qpl[c]), sh_qm[c]) * qil, attn_csub(__bfloat162float(qpl[c + 1]), sh_qm[c + 1]) * qil,
                                                  attn_csub(__bfloat162float(qpl[c + 2]), sh_qm[c + 2]) * qil, attn_csub(__bfloat162float(qpl[c + 3]), sh_qm[c + 3]) * qil) : 0u;
            const uint32_t qv2 = qpl ? attn_f4_s8(attn_csub(__bfloat162float(qpl[c + 16]), sh_qm[c + 16]) * qil, attn_csub(__bfloat162float(qpl[c + 17]), sh_qm[c + 17]) * qil,
                                                  attn_csub(__bfloat162float(qpl[c + 18]), sh_qm[c + 18]) * qil, attn_csub(__bfloat162float(qpl[c + 19]), sh_qm[c + 19]) * qil) : 0u;
            const uint32_t qv1 = qph ? attn_f4_s8(attn_csub(__bfloat162float(qph[c]), sh_qm[c]) * qih, attn_csub(__bfloat162float(qph[c + 1]), sh_qm[c + 1]) * qih,
                                                  attn_csub(__bfloat162float(qph[c + 2]), sh_qm[c + 2]) * qih, attn_csub(__bfloat162float(qph[c + 3]), sh_qm[c + 3]) * qih) : 0u;
            const uint32_t qv3 = qph ? attn_f4_s8(attn_csub(__bfloat162float(qph[c + 16]), sh_qm[c + 16]) * qih, attn_csub(__bfloat162float(qph[c + 17]), sh_qm[c + 17]) * qih,
                                                  attn_csub(__bfloat162float(qph[c + 18]), sh_qm[c + 18]) * qih, attn_csub(__bfloat162float(qph[c + 19]), sh_qm[c + 19]) * qih) : 0u;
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
    constexpr int kOStateSmem = (HD == 128 && kFp8Pv) ? 4 : 0;
    constexpr int kORegs = DT8 - kOStateSmem;
    float o[kORegs][4];
    #pragma unroll
    for (int d = 0; d < kORegs; ++d) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.0f;
    float* sh_o_hi = reinterpret_cast<float*>(
        dyn_smem + kSmemQOff + (HD / 32) * 4 * kConsThr * static_cast<int>(sizeof(uint32_t)));
    if constexpr (kOStateSmem > 0) {
        #pragma unroll
        for (int d = 0; d < kOStateSmem; ++d) {
            sh_o_hi[(d * 4 + 0) * kConsThr + ctid] = 0.0f;
            sh_o_hi[(d * 4 + 1) * kConsThr + ctid] = 0.0f;
            sh_o_hi[(d * 4 + 2) * kConsThr + ctid] = 0.0f;
            sh_o_hi[(d * 4 + 3) * kConsThr + ctid] = 0.0f;
        }
    }
    float m_lo = -INFINITY, m_hi = -INFINITY, l_lo = 0.0f, l_hi = 0.0f;
    const int kl_lo = act_lo ? attn_k_lim(qi_lo, q_off, kv_len, is_causal) : 0;
    const int kl_hi = act_hi ? attn_k_lim(qi_hi, q_off, kv_len, is_causal) : 0;
    for (int t = 0; t < num_tiles; ++t) {
        const int sks = t * 2, svs = sks + 1, sk_sl = sks % kRingStages, sv_sl = svs % kRingStages, kb0 = t * kBlockN;
        const int ld_r = lane & 15, ld_hi = lane >> 4, swz_m = ld_r & 7;
        const int vrows = ((blk_lim - kb0) < kBlockN) ? (blk_lim - kb0) : kBlockN;
        attn_bar(1 + sk_sl, kTotalThr);
        const __nv_bfloat16* sk = sh_kv + sk_sl * SE;
        for (int r = warp; r < kBlockN; r += kConsWarps) {
            float dot = 0.0f, r_am = 0.0f;
            if (r < vrows) {
                for (int d = lane; d < HD; d += 32) {
                    const float kv = __bfloat162float(sk[r * HD + (attn_swz(r, d >> 3) << 3) + (d & 7)]) - sh_km[d];
                    if (isfinite(kv)) { r_am = fmaxf(r_am, fabsf(kv)); dot = fmaf(sh_qm[d], kv, dot); }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                r_am = fmaxf(r_am, __shfl_xor_sync(0xFFFFFFFFu, r_am, off));
            }
            if (lane == 0) {
                float rsc = 0.0f, rin = 0.0f;
                attn_i8_scale(r_am, rsc, rin);
                sh_qm_k[r] = dot;
                sh_ks[r] = rsc;
                sh_kin[r] = rin;
            }
        }
        attn_bar(7, kConsThr);
        for (int wi = ctid; wi < kBlockN * (HD / 4); wi += kConsThr) {
            const int r = wi >> WPR_SHIFT, c4 = wi & WPR_MASK;
            const float rin = (r < vrows) ? sh_kin[r] : 0.0f;
            uint32_t pk = 0u;
            if (rin > 0.0f) {
                const int d0 = c4 << 2;
                const uint2 u = *reinterpret_cast<const uint2*>(
                    sk + r * HD + (attn_swz(r, c4 >> 1) << 3) + ((c4 & 1) << 2));
                const float2 f0 = es_diff_internal::bf162_to_f2(u.x);
                const float2 f1 = es_diff_internal::bf162_to_f2(u.y);
                pk = attn_f4_s8(attn_csub(f0.x, sh_km[d0]) * rin, attn_csub(f0.y, sh_km[d0 + 1]) * rin,
                                attn_csub(f1.x, sh_km[d0 + 2]) * rin, attn_csub(f1.y, sh_km[d0 + 3]) * rin);
            }
            *reinterpret_cast<uint32_t*>(sh_ki + r * HD + (attn_swz(r, c4) << 2)) = pk;
        }
        attn_bar(7, kConsThr);
        if (sks + kRingStages < total_steps) attn_bar(4 + sk_sl, kTotalThr);
        // Reuse a single NT8x4 register array for INT32 MMA accumulators and FP32 scores.
        union SVal {
            int32_t i;
            float f;
        };
        SVal sr[NT8][4];
        #pragma unroll
        for (int n = 0; n < NT8; ++n) sr[n][0].i = sr[n][1].i = sr[n][2].i = sr[n][3].i = 0;
        constexpr int kKsUnroll = kQInSmem ? 1 : KS32;
        uint8_t* sh_ki_loc = dyn_smem + kSmemKiOff;
        uint32_t* sh_q_loc = reinterpret_cast<uint32_t*>(dyn_smem + kSmemQOff);
        #pragma unroll kKsUnroll
        for (int ks = 0; ks < KS32; ++ks) {
            const uint32_t qv0 = kQInSmem ? sh_q_loc[(ks * 4 + 0) * kConsThr + ctid] : qr[ks][0];
            const uint32_t qv1 = kQInSmem ? sh_q_loc[(ks * 4 + 1) * kConsThr + ctid] : qr[ks][1];
            const uint32_t qv2 = kQInSmem ? sh_q_loc[(ks * 4 + 2) * kConsThr + ctid] : qr[ks][2];
            const uint32_t qv3 = kQInSmem ? sh_q_loc[(ks * 4 + 3) * kConsThr + ctid] : qr[ks][3];
            const int c4_0 = (ks << 3) + (tlg ^ gid);
            const int c4_1 = (ks << 3) + ((tlg + 4) ^ gid);
            const uint8_t* sk0 = sh_ki_loc + gid * HD + (c4_0 << 2);
            const uint8_t* sk1 = sh_ki_loc + gid * HD + (c4_1 << 2);
            #pragma unroll
            for (int nt = 0; nt < NT8; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sk0 + nt * (8 * HD));
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sk1 + nt * (8 * HD));
                int32_t acc[4] = {sr[nt][0].i, sr[nt][1].i, sr[nt][2].i, sr[nt][3].i};
                attn_mma_s8(acc, qv0, qv1, qv2, qv3, b0, b1);
                sr[nt][0].i = acc[0];
                sr[nt][1].i = acc[1];
                sr[nt][2].i = acc[2];
                sr[nt][3].i = acc[3];
            }
        }
        const bool unm = (!is_causal) ? (kb0 + kBlockN <= kv_len)
                                      : ((kb0 + kBlockN <= kl_lo) && (kb0 + kBlockN <= kl_hi));
        float rml = -INFINITY, rmh = -INFINITY;
        #pragma unroll
        for (int n = 0; n < NT8; ++n) {
            const int l0 = n * 8 + tlg * 2, l1 = l0 + 1;
            const float ks0 = sh_ks[l0], ks1 = sh_ks[l1];
            const float qmk0 = sh_qm_k[l0], qmk1 = sh_qm_k[l1];
            const float v0 = fmaf(static_cast<float>(sr[n][0].i), qsl * ks0, qmk0) * scale_l2;
            const float v1 = fmaf(static_cast<float>(sr[n][1].i), qsl * ks1, qmk1) * scale_l2;
            const float v2 = fmaf(static_cast<float>(sr[n][2].i), qsh * ks0, qmk0) * scale_l2;
            const float v3 = fmaf(static_cast<float>(sr[n][3].i), qsh * ks1, qmk1) * scale_l2;
            if (unm) {
                sr[n][0].f = v0;
                sr[n][1].f = v1;
                sr[n][2].f = v2;
                sr[n][3].f = v3;
            } else {
                const int kj0 = kb0 + l0, kj1 = kb0 + l1;
                sr[n][0].f = (act_lo && kj0 < kl_lo) ? v0 : -INFINITY;
                sr[n][1].f = (act_lo && kj1 < kl_lo) ? v1 : -INFINITY;
                sr[n][2].f = (act_hi && kj0 < kl_hi) ? v2 : -INFINITY;
                sr[n][3].f = (act_hi && kj1 < kl_hi) ? v3 : -INFINITY;
            }
            rml = fmaxf(rml, fmaxf(sr[n][0].f, sr[n][1].f));
            rmh = fmaxf(rmh, fmaxf(sr[n][2].f, sr[n][3].f));
        }
        const float mln = fmaxf(m_lo, attn_qmax(rml)), mhn = fmaxf(m_hi, attn_qmax(rmh));
        const float al = (m_lo == -INFINITY) ? 0.0f : attn_ex2(m_lo - mln);
        const float ah = (m_hi == -INFINITY) ? 0.0f : attn_ex2(m_hi - mhn);
        const float sl = (mln == -INFINITY) ? 0.0f : mln, sh = (mhn == -INFINITY) ? 0.0f : mhn;
        m_lo = mln; m_hi = mhn;
        l_lo *= al; l_hi *= ah;
        if (__any_sync(0xFFFFFFFFu, (al != 1.0f) || (ah != 1.0f))) {
            #pragma unroll
            for (int d = 0; d < kORegs; ++d) {
                o[d][0] *= al;
                o[d][1] *= al;
                o[d][2] *= ah;
                o[d][3] *= ah;
            }
            if constexpr (kOStateSmem > 0) {
                #pragma unroll
                for (int d = 0; d < kOStateSmem; ++d) {
                    sh_o_hi[(d * 4 + 0) * kConsThr + ctid] *= al;
                    sh_o_hi[(d * 4 + 1) * kConsThr + ctid] *= al;
                    sh_o_hi[(d * 4 + 2) * kConsThr + ctid] *= ah;
                    sh_o_hi[(d * 4 + 3) * kConsThr + ctid] *= ah;
                }
            }
        }
        float psl = 0.0f, psh = 0.0f;
        // Pack BF16 P into dead SMEM (sh_ki + sh_vq = 16 KiB when HD=128 && kFp8Pv) to keep regs <= 168.
        auto run_bf16_pv = [&]() {
            constexpr bool kSmemP = kQInSmem && kFp8Pv;
            uint32_t pa[kSmemP ? 1 : NT16][4];
            uint32_t* sh_pb = reinterpret_cast<uint32_t*>(sh_ki);
            #pragma unroll
            for (int nt = 0; nt < NT16; ++nt) {
                const float p00 = attn_ex2(sr[nt * 2][0].f - sl), p01 = attn_ex2(sr[nt * 2][1].f - sl);
                const float p02 = attn_ex2(sr[nt * 2][2].f - sh), p03 = attn_ex2(sr[nt * 2][3].f - sh);
                const float p10 = attn_ex2(sr[nt * 2 + 1][0].f - sl), p11 = attn_ex2(sr[nt * 2 + 1][1].f - sl);
                const float p12 = attn_ex2(sr[nt * 2 + 1][2].f - sh), p13 = attn_ex2(sr[nt * 2 + 1][3].f - sh);
                psl += (p00 + p01) + (p10 + p11); psh += (p02 + p03) + (p12 + p13);
                const uint32_t a0 = attn_pack_bf162(p00, p01), a1 = attn_pack_bf162(p02, p03);
                const uint32_t a2 = attn_pack_bf162(p10, p11), a3 = attn_pack_bf162(p12, p13);
                if constexpr (kSmemP) {
                    sh_pb[(nt * 4 + 0) * kConsThr + ctid] = a0;
                    sh_pb[(nt * 4 + 1) * kConsThr + ctid] = a1;
                    sh_pb[(nt * 4 + 2) * kConsThr + ctid] = a2;
                    sh_pb[(nt * 4 + 3) * kConsThr + ctid] = a3;
                } else {
                    pa[nt][0] = a0; pa[nt][1] = a1;
                    pa[nt][2] = a2; pa[nt][3] = a3;
                }
            }
            attn_bar(1 + sv_sl, kTotalThr);
            __nv_bfloat16* sv = sh_kv + sv_sl * SE;
            for (int i = ctid; i < kBlockN * HD; i += kConsThr) {
                const int r = i / HD, c = i - r * HD;
                const int pos = r * HD + (attn_swz(r, c >> 3) << 3) + (c & 7);
                const float fv = (r < vrows) ? attn_csub(__bfloat162float(sv[pos]), sh_vm[c]) : 0.0f;
                sv[pos] = __float2bfloat16_rn(fv);
            }
            attn_bar(7, kConsThr);
            #pragma unroll
            for (int nt = 0; nt < NT16; ++nt) {
                const uint32_t a0 = kSmemP ? sh_pb[(nt * 4 + 0) * kConsThr + ctid] : pa[nt][0];
                const uint32_t a1 = kSmemP ? sh_pb[(nt * 4 + 1) * kConsThr + ctid] : pa[nt][1];
                const uint32_t a2 = kSmemP ? sh_pb[(nt * 4 + 2) * kConsThr + ctid] : pa[nt][2];
                const uint32_t a3 = kSmemP ? sh_pb[(nt * 4 + 3) * kConsThr + ctid] : pa[nt][3];
                const __nv_bfloat16* svr = sv + (nt * 16 + ld_r) * HD;
                #pragma unroll
                for (int dt = 0; dt < DT8; dt += 2) {
                    uint32_t v00, v01, v10, v11;
                    attn_ldm_x4_t(v00, v01, v10, v11, svr + (((dt + ld_hi) ^ swz_m) << 3));
                    if (dt < kORegs) {
                        attn_mma_bf16(o[dt], a0, a1, a2, a3, v00, v01);
                    } else if constexpr (kOStateSmem > 0) {
                        const int s0 = dt - kORegs;
                        float tmp[4] = {
                            sh_o_hi[(s0 * 4 + 0) * kConsThr + ctid],
                            sh_o_hi[(s0 * 4 + 1) * kConsThr + ctid],
                            sh_o_hi[(s0 * 4 + 2) * kConsThr + ctid],
                            sh_o_hi[(s0 * 4 + 3) * kConsThr + ctid]};
                        attn_mma_bf16(tmp, a0, a1, a2, a3, v00, v01);
                        sh_o_hi[(s0 * 4 + 0) * kConsThr + ctid] = tmp[0];
                        sh_o_hi[(s0 * 4 + 1) * kConsThr + ctid] = tmp[1];
                        sh_o_hi[(s0 * 4 + 2) * kConsThr + ctid] = tmp[2];
                        sh_o_hi[(s0 * 4 + 3) * kConsThr + ctid] = tmp[3];
                    }
                    if (dt + 1 < kORegs) {
                        attn_mma_bf16(o[dt + 1], a0, a1, a2, a3, v10, v11);
                    } else if constexpr (kOStateSmem > 0) {
                        const int s1 = (dt + 1) - kORegs;
                        float tmp[4] = {
                            sh_o_hi[(s1 * 4 + 0) * kConsThr + ctid],
                            sh_o_hi[(s1 * 4 + 1) * kConsThr + ctid],
                            sh_o_hi[(s1 * 4 + 2) * kConsThr + ctid],
                            sh_o_hi[(s1 * 4 + 3) * kConsThr + ctid]};
                        attn_mma_bf16(tmp, a0, a1, a2, a3, v10, v11);
                        sh_o_hi[(s1 * 4 + 0) * kConsThr + ctid] = tmp[0];
                        sh_o_hi[(s1 * 4 + 1) * kConsThr + ctid] = tmp[1];
                        sh_o_hi[(s1 * 4 + 2) * kConsThr + ctid] = tmp[2];
                        sh_o_hi[(s1 * 4 + 3) * kConsThr + ctid] = tmp[3];
                    }
                }
                if constexpr (kQInSmem) __syncwarp();
            }
            if (svs + kRingStages < total_steps) attn_bar(4 + sv_sl, kTotalThr);
        };
        if constexpr (kFp8Pv) {
#if ES_ARCH_HAS_FP8_MMA
            const bool diag_tile = (is_causal != 0) && (kb0 + kBlockN > (q_off + static_cast<int>(blockIdx.x) * kBlockM + 1));
            if (!diag_tile) {
                // Fold log2(448) into sl_p/sh_p so ex2 directly produces FP8-scaled P.
                // For HD=128, reuse dead sh_ki (8 KiB == 8*256*4B) as SoA uint32_t buffer for plo/phi.
                const float sl_p = sl - kLog2Fp8Max;
                const float sh_p = sh - kLog2Fp8Max;
                uint32_t plo32[kQInSmem ? 1 : (NT8 / 2)], phi32[kQInSmem ? 1 : (NT8 / 2)];
                uint32_t* sh_pp = reinterpret_cast<uint32_t*>(sh_ki);
                if constexpr (kQInSmem) attn_bar(7, kConsThr);
                #pragma unroll
                for (int nh = 0; nh < (NT8 / 2); ++nh) {
                    const int n0 = nh * 2, n1 = n0 + 1;
                    const float p0 = attn_ex2(sr[n0][0].f - sl_p), p1 = attn_ex2(sr[n0][1].f - sl_p);
                    const float p2 = attn_ex2(sr[n0][2].f - sh_p), p3 = attn_ex2(sr[n0][3].f - sh_p);
                    psl += p0 + p1; psh += p2 + p3;
                    const uint16_t l0 = attn_f2_e4m3(p0, p1), h0 = attn_f2_e4m3(p2, p3);
                    const float q0 = attn_ex2(sr[n1][0].f - sl_p), q1 = attn_ex2(sr[n1][1].f - sl_p);
                    const float q2 = attn_ex2(sr[n1][2].f - sh_p), q3 = attn_ex2(sr[n1][3].f - sh_p);
                    psl += q0 + q1; psh += q2 + q3;
                    const uint16_t l1 = attn_f2_e4m3(q0, q1), h1 = attn_f2_e4m3(q2, q3);
                    const uint32_t lp = uint32_t(l0) | (uint32_t(l1) << 16);
                    const uint32_t hp = uint32_t(h0) | (uint32_t(h1) << 16);
                    if constexpr (kQInSmem) {
                        sh_pp[nh * kConsThr + ctid] = lp;
                        sh_pp[(NT8 / 2 + nh) * kConsThr + ctid] = hp;
                    } else {
                        plo32[nh] = lp;
                        phi32[nh] = hp;
                    }
                }
                attn_bar(1 + sv_sl, kTotalThr);
                attn_quant_transpose_v_fp8<HD, true>(sh_kv + sv_sl * SE, sh_vm, sh_vq, sh_vs, vrows, ctid);
                attn_bar(7, kConsThr);
                if (svs + kRingStages < total_steps) attn_bar(4 + sv_sl, kTotalThr);
                const int tid_p = static_cast<int>(threadIdx.x);
                const int gid_p = (tid_p & 31) >> 2;
                const int tlg_p = tid_p & 3;
                uint8_t* sh_vq_p = dyn_smem + kRingStages * SE * sizeof(__nv_bfloat16) + kBlockN * HD;
                float* sh_vs_p = reinterpret_cast<float*>(sh_vq_p + (kFp8Pv ? (HD * kBlockN) : 16)) + (HD * 3 + kBlockN * 3);
                const int voff0 = gid_p * kBlockN + ((tlg_p ^ gid_p) << 2);
                const int voff1 = gid_p * kBlockN + (((tlg_p + 4) ^ gid_p) << 2);
                #pragma unroll
                for (int dt = 0; dt < DT8; ++dt) {
                    float to[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int kp = 0; kp < (kBlockN / 32); ++kp) {
                        const uint32_t pl_a = kQInSmem ? sh_pp[(kp * 2 + 0) * kConsThr + tid_p] : plo32[kp * 2];
                        const uint32_t pl_b = kQInSmem ? sh_pp[(kp * 2 + 1) * kConsThr + tid_p] : plo32[kp * 2 + 1];
                        const uint32_t ph_a = kQInSmem ? sh_pp[(NT8 / 2 + kp * 2 + 0) * kConsThr + tid_p] : phi32[kp * 2];
                        const uint32_t ph_b = kQInSmem ? sh_pp[(NT8 / 2 + kp * 2 + 1) * kConsThr + tid_p] : phi32[kp * 2 + 1];
                        uint16_t pl4[4], ph4[4];
                        pl4[0] = uint16_t(pl_a & 0xFFFFu); pl4[1] = uint16_t(pl_a >> 16);
                        pl4[2] = uint16_t(pl_b & 0xFFFFu); pl4[3] = uint16_t(pl_b >> 16);
                        ph4[0] = uint16_t(ph_a & 0xFFFFu); ph4[1] = uint16_t(ph_a >> 16);
                        ph4[2] = uint16_t(ph_b & 0xFFFFu); ph4[3] = uint16_t(ph_b >> 16);
                        uint32_t pa0, pa1, pa2, pa3;
                        attn_pack_p_fp8(pa0, pa1, pa2, pa3, pl4, ph4, 0, gid_p, tlg_p);
                        const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(sh_vq_p + voff0 + dt * (8 * kBlockN) + (kp << 5));
                        const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(sh_vq_p + voff1 + dt * (8 * kBlockN) + (kp << 5));
                        attn_mma_fp8(to, pa0, pa1, pa2, pa3, vb0, vb1);
                    }
                    const float vs0 = sh_vs_p[dt * 8 + tlg_p * 2], vs1 = sh_vs_p[dt * 8 + tlg_p * 2 + 1];
                    if (dt < kORegs) {
                        o[dt][0] = fmaf(to[0], vs0, o[dt][0]);
                        o[dt][1] = fmaf(to[1], vs1, o[dt][1]);
                        o[dt][2] = fmaf(to[2], vs0, o[dt][2]);
                        o[dt][3] = fmaf(to[3], vs1, o[dt][3]);
                    } else if constexpr (kOStateSmem > 0) {
                        const int s_idx = dt - kORegs;
                        sh_o_hi[(s_idx * 4 + 0) * kConsThr + tid_p] = fmaf(to[0], vs0, sh_o_hi[(s_idx * 4 + 0) * kConsThr + tid_p]);
                        sh_o_hi[(s_idx * 4 + 1) * kConsThr + tid_p] = fmaf(to[1], vs1, sh_o_hi[(s_idx * 4 + 1) * kConsThr + tid_p]);
                        sh_o_hi[(s_idx * 4 + 2) * kConsThr + tid_p] = fmaf(to[2], vs0, sh_o_hi[(s_idx * 4 + 2) * kConsThr + tid_p]);
                        sh_o_hi[(s_idx * 4 + 3) * kConsThr + tid_p] = fmaf(to[3], vs1, sh_o_hi[(s_idx * 4 + 3) * kConsThr + tid_p]);
                    }
                }
                psl = es_internal::es_fdiv448_rn_fast(psl);
                psh = es_internal::es_fdiv448_rn_fast(psh);
            } else {
                run_bf16_pv();
            }
#endif
        } else {
            run_bf16_pv();
        }
        l_lo += attn_qsum(psl);
        l_hi += attn_qsum(psh);
    }
    {
        const int q0_st = static_cast<int>(blockIdx.x) * kBlockM;
        const int64_t q_rs_st = int64_t(n_qh) * HD;
        __nv_bfloat16* ob_st = out + int64_t(blockIdx.z) * q_len * q_rs_st;
        const int q_ho_st = static_cast<int>(blockIdx.y) * HD;
        float o_full[DT8][4];
        #pragma unroll
        for (int d = 0; d < kORegs; ++d) {
            o_full[d][0] = o[d][0];
            o_full[d][1] = o[d][1];
            o_full[d][2] = o[d][2];
            o_full[d][3] = o[d][3];
        }
        if constexpr (kOStateSmem > 0) {
            #pragma unroll
            for (int d = 0; d < kOStateSmem; ++d) {
                o_full[kORegs + d][0] = sh_o_hi[(d * 4 + 0) * kConsThr + ctid];
                o_full[kORegs + d][1] = sh_o_hi[(d * 4 + 1) * kConsThr + ctid];
                o_full[kORegs + d][2] = sh_o_hi[(d * 4 + 2) * kConsThr + ctid];
                o_full[kORegs + d][3] = sh_o_hi[(d * 4 + 3) * kConsThr + ctid];
            }
        }
        attn_store_out<HD>(ob_st, sh_kv, o_full, sh_vm, (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f,
            (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f, (l_lo > 0.0f) ? 1.0f : 0.0f, (l_hi > 0.0f) ? 1.0f : 0.0f,
            num_tiles, out_al16, q0_st, q_len, wqr, qi_lo, qi_hi, act_lo, act_hi, gid, tlg, lane, q_rs_st, q_ho_st);
    }
#else
    (void)q;
    (void)k;
    (void)v;
    (void)out;
    (void)km_g;
    (void)vm_g;
    (void)qm_g;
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

template <int HD, bool USE_FP8_PV>
inline size_t sage2_smem_bytes() {
    constexpr size_t kv = size_t(kRingStages) * kBlockN * HD * sizeof(__nv_bfloat16);
    constexpr size_t ki = size_t(kBlockN) * HD;
    constexpr size_t vq = USE_FP8_PV ? (size_t(HD) * kBlockN) : 16ULL;
    constexpr size_t fl = size_t(HD * 3 + kBlockN * 3 + (USE_FP8_PV ? HD : 4)) * sizeof(float);
    constexpr size_t q_soa = (HD == 128) ? (size_t(HD / 32) * 4 * kConsThr * sizeof(uint32_t)) : 0ULL;
    constexpr size_t o_hi = (HD == 128 && USE_FP8_PV) ? (size_t(4) * 4 * kConsThr * sizeof(float)) : 0ULL;
    return (kv + ki + vq + fl + q_soa + o_hi + 15ULL) & ~15ULL;
}

}  // namespace

extern "C" es_status_t es_diff_sage_attn2_bf16(
    void* out, const void* q, const void* k, const void* v,
    int32_t batch, int32_t q_len, int32_t kv_len, int32_t n_q_heads, int32_t n_kv_heads,
    int32_t head_dim, float scale, int32_t is_causal, int32_t force_sm87_pv_bf16, es_stream_t stream)
{
    const es_status_t st = validate_attn(out, q, k, v, batch, q_len, kv_len, n_q_heads, n_kv_heads, head_dim, scale, is_causal);
    if (st != ES_OK) return st;
    const int32_t v8 = (((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) | reinterpret_cast<uintptr_t>(v)) & 15u) == 0) ? 1 : 0;
    const int32_t oa = ((reinterpret_cast<uintptr_t>(out) & 15u) == 0) ? 1 : 0;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const es_diff_internal::DiffDevCap cap = es_diff_internal::query_dev_cap();
    const bool use_fp8 = (!force_sm87_pv_bf16) && cap.valid && cap.has_fp8_mma;

    // Precompute non-causal K/V/Q per-head means once using coalesced uint4 reduction kernel.
    const float* km_ptr = nullptr;
    const float* vm_ptr = nullptr;
    const float* qm_ptr = nullptr;
    if (!is_causal) {
        const size_t kv_m = size_t(batch) * n_kv_heads * head_dim;
        const size_t q_m = size_t(batch) * n_q_heads * head_dim;
        const size_t need = (kv_m * 2 + q_m) * sizeof(float);
        float* buf = static_cast<float*>(es_diff_internal::diff_stream_scratch_get(
            es_diff_internal::kDiffScratchSageMeans, need, s));
        if (buf) {
            float* km_w = buf;
            float* vm_w = km_w + kv_m;
            float* qm_w = vm_w + kv_m;
            const int32_t max_h = (n_q_heads > n_kv_heads) ? n_q_heads : n_kv_heads;
            const dim3 mg(static_cast<unsigned>(max_h), static_cast<unsigned>(batch));
            if (head_dim == 64) {
                sage_attn2_means_kernel<64><<<mg, 256, 0, s>>>(
                    static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
                    static_cast<const __nv_bfloat16*>(v), km_w, vm_w, qm_w,
                    q_len, kv_len, n_q_heads, n_kv_heads, v8);
            } else {
                sage_attn2_means_kernel<128><<<mg, 256, 0, s>>>(
                    static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
                    static_cast<const __nv_bfloat16*>(v), km_w, vm_w, qm_w,
                    q_len, kv_len, n_q_heads, n_kv_heads, v8);
            }
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
            km_ptr = km_w;
            vm_ptr = vm_w;
            qm_ptr = qm_w;
        }
    }

    const int64_t gx64 = (static_cast<int64_t>(q_len) + kBlockM - 1LL) / kBlockM;
    if (gx64 <= 0 || gx64 > 2147483647LL || n_q_heads > 65535 || batch > 65535) {
        return ES_ERR_INVALID_ARG;
    }
    const dim3 g(static_cast<unsigned>(gx64), static_cast<unsigned>(n_q_heads), static_cast<unsigned>(batch));
    static std::atomic<uint8_t> s64_0[16] = {}, s64_1[16] = {}, s128_0[16] = {}, s128_1[16] = {};
    if (use_fp8) {
        if (head_dim == 64) {
            const size_t sm = sage2_smem_bytes<64, true>();
            if (!ensure_dyn_smem_attr(sage_attn2_3stage_kernel<64, true>, sm, cap.dev, s64_1, s)) return ES_ERR_CUDA;
            sage_attn2_3stage_kernel<64, true><<<g, kTotalThr, sm, s>>>(
                static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
                static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out),
                km_ptr, vm_ptr, qm_ptr, q_len, kv_len, n_q_heads, n_kv_heads, is_causal ? 1 : 0, scale * kLog2e, v8, oa);
        } else {
            const size_t sm = sage2_smem_bytes<128, true>();
            if (!ensure_dyn_smem_attr(sage_attn2_3stage_kernel<128, true>, sm, cap.dev, s128_1, s)) return ES_ERR_CUDA;
            sage_attn2_3stage_kernel<128, true><<<g, kTotalThr, sm, s>>>(
                static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
                static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out),
                km_ptr, vm_ptr, qm_ptr, q_len, kv_len, n_q_heads, n_kv_heads, is_causal ? 1 : 0, scale * kLog2e, v8, oa);
        }
    } else {
        if (head_dim == 64) {
            const size_t sm = sage2_smem_bytes<64, false>();
            if (cap.valid && !ensure_dyn_smem_attr(sage_attn2_3stage_kernel<64, false>, sm, cap.dev, s64_0, s)) return ES_ERR_CUDA;
            sage_attn2_3stage_kernel<64, false><<<g, kTotalThr, sm, s>>>(
                static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
                static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out),
                km_ptr, vm_ptr, qm_ptr, q_len, kv_len, n_q_heads, n_kv_heads, is_causal ? 1 : 0, scale * kLog2e, v8, oa);
        } else {
            const size_t sm = sage2_smem_bytes<128, false>();
            if (cap.valid && !ensure_dyn_smem_attr(sage_attn2_3stage_kernel<128, false>, sm, cap.dev, s128_0, s)) return ES_ERR_CUDA;
            sage_attn2_3stage_kernel<128, false><<<g, kTotalThr, sm, s>>>(
                static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
                static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out),
                km_ptr, vm_ptr, qm_ptr, q_len, kv_len, n_q_heads, n_kv_heads, is_causal ? 1 : 0, scale * kLog2e, v8, oa);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
