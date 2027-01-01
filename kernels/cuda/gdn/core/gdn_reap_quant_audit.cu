#include "gdn_ranked_scan_common.cuh"
#include "common/es_nvfp4_4over6.cuh"

using namespace gdn_scan_internal;

namespace {

// ============================================================================
// Kernel 2: MoE Norm-Weighted Importance, Co-Routing Lift & Router Audit
// ============================================================================

__global__ void moe_reap_corouting_accum_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const float* __restrict__ expert_out_norms,
    const float* __restrict__ router_probs,
    float* __restrict__ reap_importance,
    int32_t* __restrict__ expert_counts,
    float* __restrict__ corouting_lift,
    float* __restrict__ layer_metrics,
    int32_t* __restrict__ pruned_mask,
    int32_t* __restrict__ out_guard_counts,
    int32_t num_tokens,
    int32_t num_experts,
    int32_t top_k,
    float prune_weight_thresh)
{
    const int32_t t = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
    if (t >= num_tokens) return;

    const int32_t* ids_t = topk_ids + static_cast<size_t>(t) * top_k;
    const float* w_t = topk_weights + static_cast<size_t>(t) * top_k;
    const float* norm_t = (expert_out_norms != nullptr)
        ? (expert_out_norms + static_cast<size_t>(t) * top_k)
        : nullptr;

    // 1. Expert counts, norm-weighted importance, and pruning guard.
    int32_t best_slot = 0;
    float best_w = -FLT_MAX;
    int32_t surviving_pre = 0;

    for (int32_t k = 0; k < top_k; ++k) {
        const int32_t e = ids_t[k];
        const float w = w_t[k];
        const float nrm = (norm_t != nullptr) ? norm_t[k] : 1.0f;
        if (e >= 0 && e < num_experts) {
            atomicAdd(&expert_counts[e], 1);
            atomicAdd(&reap_importance[e], w * nrm);
        }
        if (w > best_w) {
            best_w = w;
            best_slot = k;
        }
        if (w >= prune_weight_thresh) {
            ++surviving_pre;
        }
    }

    if (pruned_mask != nullptr || out_guard_counts != nullptr) {
        const bool need_rescue = (surviving_pre == 0);
        if (need_rescue && out_guard_counts != nullptr) {
            atomicAdd(&out_guard_counts[1], 1);  // rescued fallback count
        }
        int32_t surviving_post = 0;
        for (int32_t k = 0; k < top_k; ++k) {
            const int32_t keep = ((w_t[k] >= prune_weight_thresh) || (need_rescue && k == best_slot)) ? 1 : 0;
            surviving_post += keep;
            if (pruned_mask != nullptr) {
                pruned_mask[static_cast<size_t>(t) * top_k + k] = keep;
            }
        }
        if (surviving_post == 0 && out_guard_counts != nullptr) {
            atomicAdd(&out_guard_counts[0], 1);  // all_selected_pruned_tokens (guaranteed 0)
        }
    }

    // 2. Co-routing counts (raw co-occurrence matrix accumulated into corouting_lift).
    if (corouting_lift != nullptr) {
        for (int32_t i = 0; i < top_k; ++i) {
            const int32_t ea = ids_t[i];
            if (ea < 0 || ea >= num_experts) continue;
            for (int32_t j = 0; j < top_k; ++j) {
                const int32_t eb = ids_t[j];
                if (eb < 0 || eb >= num_experts) continue;
                atomicAdd(&corouting_lift[static_cast<size_t>(ea) * num_experts + eb], 1.0f);
            }
        }
    }

    // 3. Per-token router entropy and top1-top2 margin.
    float H_t = 0.0f;
    float top1 = -FLT_MAX;
    float top2 = -FLT_MAX;

    if (router_probs != nullptr) {
        const float* p_t = router_probs + static_cast<size_t>(t) * num_experts;
        for (int32_t e = 0; e < num_experts; ++e) {
            const float p = p_t[e];
            if (p > 1e-12f) {
                H_t -= p * logf(p);
            }
            if (p > top1) {
                top2 = top1;
                top1 = p;
            } else if (p > top2) {
                top2 = p;
            }
        }
    } else {
        float w_sum = 0.0f;
        for (int32_t k = 0; k < top_k; ++k) {
            const float w = (w_t[k] > 0.0f) ? w_t[k] : 0.0f;
            w_sum += w;
            if (w > top1) {
                top2 = top1;
                top1 = w;
            } else if (w > top2) {
                top2 = w;
            }
        }
        const float inv_s = (w_sum > 1e-12f) ? (1.0f / w_sum) : 0.0f;
        for (int32_t k = 0; k < top_k; ++k) {
            const float p = ((w_t[k] > 0.0f) ? w_t[k] : 0.0f) * inv_s;
            if (p > 1e-12f) {
                H_t -= p * logf(p);
            }
        }
    }
    const float margin = (top2 > -0.5f * FLT_MAX) ? (top1 - top2) : ((top1 > -0.5f * FLT_MAX) ? top1 : 0.0f);
    atomicAdd(&layer_metrics[0], H_t);
    atomicAdd(&layer_metrics[2], margin);
}

__global__ void moe_reap_corouting_finalize_kernel(
    float* __restrict__ reap_importance,
    const int32_t* __restrict__ expert_counts,
    float* __restrict__ corouting_lift,
    float* __restrict__ layer_metrics,
    int32_t num_tokens,
    int32_t num_experts,
    int32_t min_cooccur)
{
    const int32_t tid = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                        static_cast<int32_t>(threadIdx.x);

    if (tid < num_experts) {
        const int32_t cnt = expert_counts[tid];
        reap_importance[tid] = (cnt > 0) ? (reap_importance[tid] / static_cast<float>(cnt)) : 0.0f;
    }

    if (corouting_lift != nullptr) {
        const int32_t total_pairs = num_experts * num_experts;
        for (int32_t idx = tid; idx < total_pairs; idx += static_cast<int32_t>(gridDim.x) * static_cast<int32_t>(blockDim.x)) {
            const int32_t a = idx / num_experts;
            const int32_t b = idx % num_experts;
            const float co = corouting_lift[idx];
            const int32_t na = expert_counts[a];
            const int32_t nb = expert_counts[b];
            if (co >= static_cast<float>(min_cooccur) && na > 0 && nb > 0) {
                const double lift = (static_cast<double>(co) * static_cast<double>(num_tokens)) /
                                    (static_cast<double>(na) * static_cast<double>(nb));
                corouting_lift[idx] = static_cast<float>(lift);
            } else {
                corouting_lift[idx] = 0.0f;
            }
        }
    }

    if (tid == 0) {
        const double inv_n = 1.0 / static_cast<double>(num_tokens);
        const double H_mean = static_cast<double>(layer_metrics[0]) * inv_n;
        const double log_e = (num_experts > 1) ? log(static_cast<double>(num_experts)) : 1.0;
        layer_metrics[0] = static_cast<float>(H_mean / log_e);
        layer_metrics[1] = static_cast<float>(exp(H_mean));
        layer_metrics[2] = static_cast<float>(static_cast<double>(layer_metrics[2]) * inv_n);

        // Selected count Gini concentration.
        double total_c = 0.0;
        for (int32_t i = 0; i < num_experts; ++i) {
            total_c += static_cast<double>(expert_counts[i]);
        }
        double gini = 0.0;
        if (total_c > 0.0 && num_experts > 0) {
            double diff_sum = 0.0;
            for (int32_t i = 0; i < num_experts; ++i) {
                const double ci = static_cast<double>(expert_counts[i]);
                for (int32_t j = 0; j < num_experts; ++j) {
                    diff_sum += fabs(ci - static_cast<double>(expert_counts[j]));
                }
            }
            gini = diff_sum / (2.0 * static_cast<double>(num_experts) * total_c);
        }
        layer_metrics[3] = static_cast<float>(gini);
    }
}

// ============================================================================
// Kernel 3: Per-Layer Tail-25% KL Fragility, SQNR, Outlier & NVFP4 QDQ Audit
// ============================================================================

__device__ __forceinline__ float qdq_e2m1_scalar(float v) {
    const float av = fabsf(v);
    float q;
    if (av <= 0.25f) q = 0.0f;
    else if (av < 0.75f) q = 0.5f;
    else if (av <= 1.25f) q = 1.0f;
    else if (av < 1.75f) q = 1.5f;
    else if (av <= 2.50f) q = 2.0f;
    else if (av < 3.50f) q = 3.0f;
    else if (av <= 5.00f) q = 4.0f;
    else q = 6.0f;
    return (v < 0.0f) ? -q : q;
}

__device__ __forceinline__ float qdq_ue4m3_scalar(float x) {
    if (!(x > 0.0f)) return 0.0f;
    if (x >= 448.0f) return 448.0f;
    // E4M3 bias = 7: min normal = 2^-6 = 0.015625, min subnormal = 2^-9 = 0.001953125.
    const float min_normal = 0.015625f;
    const float sub_step = 0.001953125f;
    if (x < min_normal) {
        return rintf(x / sub_step) * sub_step;
    }
    uint32_t bits = __float_as_uint(x);
    const uint32_t rounding = 0x0007FFFFu + ((bits >> 20) & 1u);
    bits = (bits + rounding) & 0xFFF00000u;
    const float q = __uint_as_float(bits);
    return (q > 448.0f) ? 448.0f : q;
}

__global__ void tail25_kl_fragility_kernel(
    const float* __restrict__ base_logits,
    const float* __restrict__ quant_logits,
    double* __restrict__ d_kl_sum,
    int32_t t_start,
    int32_t seq_len,
    int32_t vocab_size)
{
    const int32_t t = t_start + static_cast<int32_t>(blockIdx.x);
    if (t >= seq_len) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);

    const float* b_row = base_logits + static_cast<size_t>(t) * vocab_size;
    const float* q_row = quant_logits + static_cast<size_t>(t) * vocab_size;

    __shared__ double s_red[256];
    __shared__ double s_max_b;
    __shared__ double s_max_q;
    __shared__ double s_lse_b;
    __shared__ double s_lse_q;

    // Pass 1: max base and quant logits
    double lb = -DBL_MAX;
    double lq = -DBL_MAX;
    for (int32_t v = tid; v < vocab_size; v += bdim) {
        const double bv = static_cast<double>(b_row[v]);
        const double qv = static_cast<double>(q_row[v]);
        if (bv > lb) lb = bv;
        if (qv > lq) lq = qv;
    }
    s_red[tid] = lb;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s && s_red[tid + s] > s_red[tid]) s_red[tid] = s_red[tid + s];
        __syncthreads();
    }
    if (tid == 0) s_max_b = s_red[0];
    __syncthreads();

    s_red[tid] = lq;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s && s_red[tid + s] > s_red[tid]) s_red[tid] = s_red[tid + s];
        __syncthreads();
    }
    if (tid == 0) s_max_q = s_red[0];
    __syncthreads();

    // Pass 2: sum exp
    const double mb = s_max_b;
    const double mq = s_max_q;
    double sb = 0.0;
    double sq = 0.0;
    for (int32_t v = tid; v < vocab_size; v += bdim) {
        sb += exp(static_cast<double>(b_row[v]) - mb);
        sq += exp(static_cast<double>(q_row[v]) - mq);
    }
    s_red[tid] = sb;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    if (tid == 0) s_lse_b = mb + log(s_red[0]);
    __syncthreads();

    s_red[tid] = sq;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    if (tid == 0) s_lse_q = mq + log(s_red[0]);
    __syncthreads();

    // Pass 3: KL(base || quant)
    const double lseb = s_lse_b;
    const double lseq = s_lse_q;
    double kl = 0.0;
    for (int32_t v = tid; v < vocab_size; v += bdim) {
        const double log_pb = static_cast<double>(b_row[v]) - lseb;
        const double log_pq = static_cast<double>(q_row[v]) - lseq;
        const double pb = exp(log_pb);
        kl += pb * (log_pb - log_pq);
    }
    s_red[tid] = kl;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(d_kl_sum, (s_red[0] > 0.0) ? s_red[0] : 0.0);
    }
}

__global__ void act_sqnr_and_amax_kernel(
    const float* __restrict__ act_orig,
    const float* __restrict__ act_quant,
    double* __restrict__ d_accum,  // [0]=sig_sq, [1]=err_sq, [2]=amax_bits_as_double
    int32_t total_elems)
{
    __shared__ double s_sig[256];
    __shared__ double s_err[256];
    __shared__ float s_amax[256];
    const int tid = static_cast<int>(threadIdx.x);
    const int32_t gid = static_cast<int32_t>(blockIdx.x) * 256 + tid;
    const int32_t stride = static_cast<int32_t>(gridDim.x) * 256;

    double sig = 0.0;
    double err = 0.0;
    float amax = 0.0f;
    for (int32_t i = gid; i < total_elems; i += stride) {
        const float x = act_orig[i];
        const float ax = fabsf(x);
        if (ax > amax) amax = ax;
        sig += static_cast<double>(x) * static_cast<double>(x);
        if (act_quant != nullptr) {
            const double d = static_cast<double>(x) - static_cast<double>(act_quant[i]);
            err += d * d;
        }
    }
    s_sig[tid] = sig;
    s_err[tid] = err;
    s_amax[tid] = amax;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_sig[tid] += s_sig[tid + s];
            s_err[tid] += s_err[tid + s];
            if (s_amax[tid + s] > s_amax[tid]) s_amax[tid] = s_amax[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&d_accum[0], s_sig[0]);
        atomicAdd(&d_accum[1], s_err[0]);
        // Atomic max for non-negative float stored in uint32_t slot via CAS on double slot 2.
        unsigned long long int* addr = reinterpret_cast<unsigned long long int*>(&d_accum[2]);
        unsigned long long int old = *addr;
        unsigned long long int assumed;
        const double cand = static_cast<double>(s_amax[0]);
        do {
            assumed = old;
            if (__longlong_as_double(static_cast<long long>(assumed)) >= cand) break;
            old = atomicCAS(addr, assumed, static_cast<unsigned long long int>(__double_as_longlong(cand)));
        } while (assumed != old);
    }
}

__global__ void channel_abs_mean_kernel(
    const float* __restrict__ act_orig,
    float* __restrict__ chan_means,
    int32_t num_rows,
    int32_t channels)
{
    const int32_t c = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
    if (c >= channels) return;
    double sum = 0.0;
    for (int32_t r = 0; r < num_rows; ++r) {
        sum += fabs(static_cast<double>(act_orig[static_cast<size_t>(r) * channels + c]));
    }
    chan_means[c] = static_cast<float>(sum / static_cast<double>(num_rows));
}

__global__ void nvfp4_qdq_audit_blocks_kernel(
    const float* __restrict__ act_orig,
    const double* __restrict__ d_accum_in,  // [2] = amax
    double* __restrict__ d_nvfp4_stats,     // [0]=ideal_err_sq, [1]=dep_err_sq, [2]=nonzero_cnt, [3]=zeroed_cnt
    float deployed_global_scale,
    int32_t num_blocks16)
{
    const int32_t blk = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                        static_cast<int32_t>(threadIdx.x);
    if (blk >= num_blocks16) return;

    const float amax_all = static_cast<float>(d_accum_in[2]);
    const float ideal_gs = (amax_all > 0.0f) ? es_internal::es_fdiv2688_rn_fast(amax_all) : 1.0f;

    const float* ptr = act_orig + static_cast<size_t>(blk) * 16;
    float vals[16];
    float b_amax = 0.0f;
    for (int i = 0; i < 16; ++i) {
        vals[i] = ptr[i];
        const float av = fabsf(vals[i]);
        if (av > b_amax) b_amax = av;
    }

    const float ideal_bs = qdq_ue4m3_scalar(b_amax / (6.0f * ideal_gs));
    const float ideal_eff = ideal_gs * ideal_bs;

    const float dep_bs = qdq_ue4m3_scalar(b_amax / (6.0f * deployed_global_scale));
    const float dep_eff = deployed_global_scale * dep_bs;

    double ideal_err = 0.0;
    double dep_err = 0.0;
    double nz = 0.0;
    double z_under = 0.0;

    for (int i = 0; i < 16; ++i) {
        const float x = vals[i];
        const float x_ideal = (ideal_eff > 0.0f) ? (qdq_e2m1_scalar(x / ideal_eff) * ideal_eff) : 0.0f;
        const float x_dep = (dep_eff > 0.0f) ? (qdq_e2m1_scalar(x / dep_eff) * dep_eff) : 0.0f;

        const double di = static_cast<double>(x) - static_cast<double>(x_ideal);
        const double dd = static_cast<double>(x) - static_cast<double>(x_dep);
        ideal_err += di * di;
        dep_err += dd * dd;

        if (fabsf(x) > 1e-12f) {
            nz += 1.0;
            if (x_dep == 0.0f) {
                z_under += 1.0;
            }
        }
    }

    atomicAdd(&d_nvfp4_stats[0], ideal_err);
    atomicAdd(&d_nvfp4_stats[1], dep_err);
    atomicAdd(&d_nvfp4_stats[2], nz);
    atomicAdd(&d_nvfp4_stats[3], z_under);
}

__device__ __forceinline__ float sqnr_db_from_sums(double sig_sq, double err_sq) {
    if (err_sq <= 0.0 || (sig_sq > 0.0 && err_sq <= 1e-20 * sig_sq)) {
        return 999.0f;
    }
    if (sig_sq <= 0.0) {
        return 0.0f;
    }
    const double denom = (err_sq > 1e-20) ? err_sq : 1e-20;
    const double db = 10.0 * log10(sig_sq / denom);
    return (db > 999.0) ? 999.0f : static_cast<float>(db);
}

__global__ void finalize_quant_audit_kernel(
    const double* __restrict__ d_kl_sum,
    const double* __restrict__ d_accum,
    const double* __restrict__ d_nvfp4_stats,
    const float* __restrict__ chan_means,
    float* __restrict__ out_metrics,
    int32_t n_tail,
    int32_t channels,
    int32_t has_kl,
    int32_t has_sqnr,
    int32_t has_act,
    int32_t has_nvfp4)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    out_metrics[0] = (has_kl && n_tail > 0)
        ? static_cast<float>(d_kl_sum[0] / static_cast<double>(n_tail))
        : 0.0f;

    const double sig_sq = d_accum[0];
    out_metrics[1] = has_sqnr ? sqnr_db_from_sums(sig_sq, d_accum[1]) : 0.0f;

    if (has_act && channels > 0 && chan_means != nullptr) {
        // Compute exact max and median via in-place O(C) selection or simple sort?
        // For typical C <= 16384 we do exact median on a tiny host/device pass;
        // here we use the sorted values already prepared in chan_means!
        const float max_m = chan_means[channels - 1];
        const float med_m = (channels & 1)
            ? chan_means[channels >> 1]
            : 0.5f * (chan_means[(channels >> 1) - 1] + chan_means[channels >> 1]);
        const float denom = (med_m > 1e-8f) ? med_m : 1e-8f;
        out_metrics[2] = max_m / denom;
        int32_t n_out = 0;
        const float thresh = 5.0f * med_m;
        for (int32_t c = 0; c < channels; ++c) {
            if (chan_means[c] > thresh) ++n_out;
        }
        out_metrics[3] = static_cast<float>(n_out);
    } else {
        out_metrics[2] = 0.0f;
        out_metrics[3] = 0.0f;
    }

    if (has_nvfp4) {
        const float ideal_db = sqnr_db_from_sums(sig_sq, d_nvfp4_stats[0]);
        const float dep_db = sqnr_db_from_sums(sig_sq, d_nvfp4_stats[1]);
        const double nz = (d_nvfp4_stats[2] > 1.0) ? d_nvfp4_stats[2] : 1.0;
        const float zero_frac = static_cast<float>(d_nvfp4_stats[3] / nz);
        out_metrics[4] = ideal_db;
        out_metrics[5] = dep_db;
        out_metrics[6] = zero_frac;
        out_metrics[7] = ((ideal_db - dep_db) > 3.0f) ? 1.0f : 0.0f;
    } else {
        out_metrics[4] = 0.0f;
        out_metrics[5] = 0.0f;
        out_metrics[6] = 0.0f;
        out_metrics[7] = 0.0f;
    }
}



__global__ void float_to_keyidx_kernel(
    const float* __restrict__ vals,
    KeyIdx* __restrict__ pairs,
    int32_t n,
    int32_t n_pow2)
{
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
    if (i >= n_pow2) return;
    if (i < n) {
        // Non-negative float IEEE-754 bits preserve numeric order as unsigned int32 -> int64.
        const uint32_t bits = __float_as_uint(vals[i]);
        pairs[i] = KeyIdx{static_cast<int64_t>(bits), i};
    } else {
        pairs[i] = KeyIdx{INT64_MAX, INT32_MAX};
    }
}

__global__ void keyidx_to_float_kernel(
    const KeyIdx* __restrict__ pairs,
    float* __restrict__ vals,
    int32_t n)
{
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
    if (i >= n) return;
    vals[i] = __uint_as_float(static_cast<uint32_t>(pairs[i].key));
}

}  // namespace

extern "C" {

es_status_t es_moe_reap_corouting_audit_f32(
    const int32_t* topk_ids,
    const float* topk_weights,
    const float* expert_out_norms,
    const float* router_probs,
    float* reap_importance,
    int32_t* expert_counts,
    float* corouting_lift,
    float* layer_metrics,
    int32_t* pruned_mask,
    int32_t* out_guard_counts,
    int32_t num_tokens,
    int32_t num_experts,
    int32_t top_k,
    int32_t min_cooccur,
    float prune_weight_thresh,
    es_stream_t stream)
{
    if (!topk_ids || !topk_weights || !reap_importance || !expert_counts || !layer_metrics) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_tokens <= 0 || num_experts <= 0 || top_k <= 0 || top_k > num_experts) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const int32_t eff_min_co = (min_cooccur > 0) ? min_cooccur : 1;

    cudaMemsetAsync(reap_importance, 0, sizeof(float) * num_experts, cu_stream);
    cudaMemsetAsync(expert_counts, 0, sizeof(int32_t) * num_experts, cu_stream);
    cudaMemsetAsync(layer_metrics, 0, sizeof(float) * 4, cu_stream);
    if (corouting_lift != nullptr) {
        cudaMemsetAsync(corouting_lift, 0, sizeof(float) * static_cast<size_t>(num_experts) * num_experts, cu_stream);
    }
    if (out_guard_counts != nullptr) {
        cudaMemsetAsync(out_guard_counts, 0, sizeof(int32_t) * 2, cu_stream);
    }

    const int threads = 256;
    const int blocks = (num_tokens + threads - 1) / threads;
    moe_reap_corouting_accum_kernel<<<blocks, threads, 0, cu_stream>>>(
        topk_ids, topk_weights, expert_out_norms, router_probs,
        reap_importance, expert_counts, corouting_lift, layer_metrics,
        pruned_mask, out_guard_counts,
        num_tokens, num_experts, top_k, prune_weight_thresh);

    const int32_t fin_work = (corouting_lift != nullptr)
        ? ((num_experts * num_experts > num_experts) ? (num_experts * num_experts) : num_experts)
        : num_experts;
    const int fin_blocks = (fin_work + threads - 1) / threads;
    moe_reap_corouting_finalize_kernel<<<fin_blocks > 0 ? fin_blocks : 1, threads, 0, cu_stream>>>(
        reap_importance, expert_counts, corouting_lift, layer_metrics,
        num_tokens, num_experts, eff_min_co);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_quant_fragility_qdq_audit_f32(
    const float* base_logits,
    const float* quant_logits,
    const float* act_orig,
    const float* act_quant,
    float* out_metrics,
    int32_t seq_len,
    int32_t vocab_size,
    int32_t num_rows,
    int32_t channels,
    float deployed_global_scale,
    es_stream_t stream)
{
    if (!out_metrics) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t has_kl = (base_logits != nullptr && quant_logits != nullptr && seq_len > 0 && vocab_size > 0) ? 1 : 0;
    const int32_t has_act = (act_orig != nullptr && num_rows > 0 && channels > 0) ? 1 : 0;
    const int32_t has_sqnr = (has_act && act_quant != nullptr) ? 1 : 0;
    const int32_t has_nvfp4 = (has_act && deployed_global_scale > 0.0f && (channels % 16) == 0) ? 1 : 0;

    if (!has_kl && !has_act) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    double* d_kl_sum = nullptr;
    double* d_accum = nullptr;
    double* d_nvfp4 = nullptr;
    float* d_chan_means = nullptr;
    KeyIdx* d_chan_pairs = nullptr;

    auto cleanup = [&]() {
        cudaFree(d_kl_sum);
        cudaFree(d_accum);
        cudaFree(d_nvfp4);
        cudaFree(d_chan_means);
        cudaFree(d_chan_pairs);
    };

    if (cudaMalloc(&d_kl_sum, sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_accum, sizeof(double) * 3) != cudaSuccess ||
        cudaMalloc(&d_nvfp4, sizeof(double) * 4) != cudaSuccess) {
        cleanup();
        return ES_ERR_CUDA;
    }
    cudaMemsetAsync(d_kl_sum, 0, sizeof(double), cu_stream);
    cudaMemsetAsync(d_accum, 0, sizeof(double) * 3, cu_stream);
    cudaMemsetAsync(d_nvfp4, 0, sizeof(double) * 4, cu_stream);

    int32_t n_tail = 0;
    if (has_kl) {
        const int32_t t_start = (3 * seq_len) / 4;
        n_tail = seq_len - t_start;
        tail25_kl_fragility_kernel<<<n_tail, 256, 0, cu_stream>>>(
            base_logits, quant_logits, d_kl_sum, t_start, seq_len, vocab_size);
    }

    if (has_act) {
        const int32_t total_elems = num_rows * channels;
        const int blocks = ((total_elems + 255) / 256 < 256) ? ((total_elems + 255) / 256) : 256;
        act_sqnr_and_amax_kernel<<<blocks > 0 ? blocks : 1, 256, 0, cu_stream>>>(
            act_orig, act_quant, d_accum, total_elems);

        const int32_t ch_pow2 = next_pow2_i32(channels);
        if (cudaMalloc(&d_chan_means, sizeof(float) * channels) != cudaSuccess ||
            cudaMalloc(&d_chan_pairs, sizeof(KeyIdx) * ch_pow2) != cudaSuccess) {
            cleanup();
            return ES_ERR_CUDA;
        }
        channel_abs_mean_kernel<<<(channels + 255) / 256, 256, 0, cu_stream>>>(
            act_orig, d_chan_means, num_rows, channels);
        float_to_keyidx_kernel<<<(ch_pow2 + 255) / 256, 256, 0, cu_stream>>>(
            d_chan_means, d_chan_pairs, channels, ch_pow2);
        if (launch_stable_bitonic_sort(d_chan_pairs, ch_pow2, cu_stream) != cudaSuccess) {
            cleanup();
            return ES_ERR_CUDA;
        }
        keyidx_to_float_kernel<<<(channels + 255) / 256, 256, 0, cu_stream>>>(
            d_chan_pairs, d_chan_means, channels);

        if (has_nvfp4) {
            const int32_t num_blk16 = total_elems / 16;
            nvfp4_qdq_audit_blocks_kernel<<<(num_blk16 + 255) / 256, 256, 0, cu_stream>>>(
                act_orig, d_accum, d_nvfp4, deployed_global_scale, num_blk16);
        }
    }

    finalize_quant_audit_kernel<<<1, 32, 0, cu_stream>>>(
        d_kl_sum, d_accum, d_nvfp4, d_chan_means, out_metrics,
        n_tail, channels, has_kl, has_sqnr, has_act, has_nvfp4);

    const cudaError_t err = cudaStreamSynchronize(cu_stream);
    cleanup();
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}


}  // extern "C"
