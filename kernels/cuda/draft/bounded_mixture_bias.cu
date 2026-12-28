// Scope: Closed-form bounded-mixture logit bias on post-temperature FP32 logits.
// Targets: es_draft_bounded_mixture_bias_f32.
// Invariants: 0 < alpha < 1, single-pass double online LSE/entropy/top2/p_stop reduction,
//   fail-closed bit-identical skip on masked/stop/non-finite candidate, STACK:0 LOCAL:0,
//   zero per-call allocations and zero cross-stream mutable state.

#include "es_kernels/draft.h"
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kBiasBlockThreads = 256;
constexpr int kBiasNumWarps = kBiasBlockThreads / 32;
constexpr int kBiasMaxCachedStops = 64;

struct BiasOnlineState {
    double m;
    double s_exp;
    double s_dz;
    double s_stop;
    float top1;
    float top2;
};

__device__ __forceinline__ BiasOnlineState bias_empty_state() {
    BiasOnlineState s;
    s.m = -INFINITY;
    s.s_exp = 0.0;
    s.s_dz = 0.0;
    s.s_stop = 0.0;
    s.top1 = -INFINITY;
    s.top2 = -INFINITY;
    return s;
}

__device__ __forceinline__ void bias_push_top2(float& t1, float& t2, float v) {
    if (v > t1) {
        t2 = t1;
        t1 = v;
    } else if (v > t2) {
        t2 = v;
    }
}

__device__ __forceinline__ BiasOnlineState bias_merge(
    const BiasOnlineState& a,
    const BiasOnlineState& b)
{
    if (a.s_exp == 0.0) return b;
    if (b.s_exp == 0.0) return a;
    BiasOnlineState out;
    const double m = fmax(a.m, b.m);
    const double da = a.m - m;
    const double db = b.m - m;
    const double ra = exp(da);
    const double rb = exp(db);
    out.m = m;
    out.s_exp = a.s_exp * ra + b.s_exp * rb;
    out.s_dz = (a.s_dz + da * a.s_exp) * ra + (b.s_dz + db * b.s_exp) * rb;
    out.s_stop = a.s_stop * ra + b.s_stop * rb;
    float t1 = a.top1;
    float t2 = a.top2;
    bias_push_top2(t1, t2, b.top1);
    bias_push_top2(t1, t2, b.top2);
    out.top1 = t1;
    out.top2 = t2;
    return out;
}

__device__ __forceinline__ void bias_update(
    BiasOnlineState& st,
    float z_f,
    bool is_stop)
{
    const double z = static_cast<double>(z_f);
    if (st.s_exp == 0.0) {
        st.m = z;
        st.s_exp = 1.0;
        st.s_dz = 0.0;
        st.s_stop = is_stop ? 1.0 : 0.0;
        st.top1 = z_f;
        st.top2 = -INFINITY;
        return;
    }
    if (z > st.m) {
        const double d_prev = st.m - z;
        const double r = exp(d_prev);
        st.s_dz = (st.s_dz + d_prev * st.s_exp) * r;
        st.s_exp = st.s_exp * r + 1.0;
        st.s_stop = st.s_stop * r + (is_stop ? 1.0 : 0.0);
        st.m = z;
        st.top2 = st.top1;
        st.top1 = z_f;
    } else {
        const double d_cur = z - st.m;
        const double e = exp(d_cur);
        st.s_exp += e;
        st.s_dz += d_cur * e;
        if (is_stop) st.s_stop += e;
        if (z_f > st.top2) st.top2 = z_f;
    }
}

__device__ __forceinline__ BiasOnlineState bias_shfl_xor(
    const BiasOnlineState& st,
    int offset)
{
    BiasOnlineState other;
    other.m = __shfl_xor_sync(0xFFFFFFFFu, st.m, offset);
    other.s_exp = __shfl_xor_sync(0xFFFFFFFFu, st.s_exp, offset);
    other.s_dz = __shfl_xor_sync(0xFFFFFFFFu, st.s_dz, offset);
    other.s_stop = __shfl_xor_sync(0xFFFFFFFFu, st.s_stop, offset);
    other.top1 = __shfl_xor_sync(0xFFFFFFFFu, st.top1, offset);
    other.top2 = __shfl_xor_sync(0xFFFFFFFFu, st.top2, offset);
    return other;
}

__device__ __forceinline__ bool bias_is_stop_token(
    int32_t tok_id,
    const int32_t* sh_stops,
    const int32_t* d_stop_tokens,
    int32_t num_stop_tokens)
{
    if (num_stop_tokens <= 0) return false;
    const int32_t* src = (num_stop_tokens <= kBiasMaxCachedStops) ? sh_stops : d_stop_tokens;
    for (int32_t s = 0; s < num_stop_tokens; ++s) {
        if (src[s] == tok_id) return true;
    }
    return false;
}

__device__ __forceinline__ double bias_stable_softplus(double d) {
    if (d > 40.0) return d;
    if (d < -40.0) return exp(d);
    return log1p(exp(d));
}

__global__ __launch_bounds__(kBiasBlockThreads)
void draft_bounded_mixture_bias_f32_kernel(
    float* __restrict__ d_logits,
    const uint32_t* __restrict__ d_token_bitmask,
    const int32_t* __restrict__ d_stop_tokens,
    int32_t num_stop_tokens,
    int32_t vocab,
    int32_t cand_id,
    float alpha,
    int32_t* __restrict__ d_out_skipped,
    float* __restrict__ d_out_stats)
{
    __shared__ BiasOnlineState sh_warps[kBiasNumWarps];
    __shared__ int32_t sh_stops[kBiasMaxCachedStops];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (num_stop_tokens > 0 && num_stop_tokens <= kBiasMaxCachedStops) {
        if (tid < num_stop_tokens) {
            sh_stops[tid] = d_stop_tokens[tid];
        }
        __syncthreads();
    }

    BiasOnlineState st = bias_empty_state();
    for (int32_t i = tid; i < vocab; i += kBiasBlockThreads) {
        if (d_token_bitmask != nullptr) {
            const uint32_t word = d_token_bitmask[i >> 5];
            if (((word >> (i & 31)) & 1u) == 0u) {
                continue;
            }
        }
        const float z_f = d_logits[i];
        if (!isfinite(z_f)) {
            continue;
        }
        const bool is_stop = bias_is_stop_token(i, sh_stops, d_stop_tokens, num_stop_tokens);
        bias_update(st, z_f, is_stop);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const BiasOnlineState peer = bias_shfl_xor(st, off);
        st = bias_merge(st, peer);
    }
    if (lane == 0) {
        sh_warps[warp] = st;
    }
    __syncthreads();

    if (warp == 0) {
        BiasOnlineState block_st = (lane < kBiasNumWarps) ? sh_warps[lane] : bias_empty_state();
        #pragma unroll
        for (int off = kBiasNumWarps >> 1; off > 0; off >>= 1) {
            const BiasOnlineState peer = bias_shfl_xor(block_st, off);
            block_st = bias_merge(block_st, peer);
        }
        if (lane == 0) {
            const float z_cand_f = d_logits[cand_id];
            const bool cand_masked =
                (d_token_bitmask != nullptr) &&
                (((d_token_bitmask[cand_id >> 5] >> (cand_id & 31)) & 1u) == 0u);
            const bool cand_stop =
                bias_is_stop_token(cand_id, sh_stops, d_stop_tokens, num_stop_tokens);
            const bool valid_sum = (block_st.s_exp > 0.0) && isfinite(block_st.s_exp) && isfinite(block_st.m);

            int32_t skipped = 1;
            double applied_delta = 0.0;
            if (!cand_masked && !cand_stop && isfinite(z_cand_f) && valid_sum) {
                const double log_z = block_st.m + log(block_st.s_exp);
                const double a = static_cast<double>(alpha);
                const double d = log(a / (1.0 - a)) + log_z - static_cast<double>(z_cand_f);
                const double delta_z = bias_stable_softplus(d);
                const float updated = static_cast<float>(static_cast<double>(z_cand_f) + delta_z);
                if (isfinite(delta_z) && isfinite(updated)) {
                    d_logits[cand_id] = updated;
                    applied_delta = delta_z;
                    skipped = 0;
                }
            }

            if (d_out_skipped != nullptr) {
                d_out_skipped[0] = skipped;
            }
            if (d_out_stats != nullptr) {
                if (valid_sum) {
                    double ent = log(block_st.s_exp) - (block_st.s_dz / block_st.s_exp);
                    if (ent < 0.0) ent = 0.0;
                    const double p_stop = block_st.s_stop / block_st.s_exp;
                    d_out_stats[0] = static_cast<float>(ent);
                    d_out_stats[1] = block_st.top1;
                    d_out_stats[2] = block_st.top2;
                    d_out_stats[3] = static_cast<float>(p_stop);
                    d_out_stats[4] = static_cast<float>(applied_delta);
                } else {
                    d_out_stats[0] = 0.0f;
                    d_out_stats[1] = -INFINITY;
                    d_out_stats[2] = -INFINITY;
                    d_out_stats[3] = 0.0f;
                    d_out_stats[4] = 0.0f;
                }
            }
        }
    }
}

}  // namespace

extern "C" es_status_t es_draft_bounded_mixture_bias_f32(
    float* d_logits,
    const uint32_t* d_token_bitmask,
    const int32_t* d_stop_tokens,
    int32_t num_stop_tokens,
    int32_t vocab,
    int32_t cand_id,
    float alpha,
    int32_t* d_out_skipped,
    float* d_out_stats,
    es_stream_t stream)
{
    if (!d_logits || vocab <= 0 || cand_id < 0 || cand_id >= vocab ||
        num_stop_tokens < 0 || (num_stop_tokens > 0 && !d_stop_tokens) ||
        !isfinite(alpha) || !(alpha > 0.0f && alpha < 1.0f)) {
        return ES_ERR_INVALID_ARG;
    }

    const cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    draft_bounded_mixture_bias_f32_kernel<<<1, kBiasBlockThreads, 0, cu_stream>>>(
        d_logits,
        d_token_bitmask,
        d_stop_tokens,
        num_stop_tokens,
        vocab,
        cand_id,
        alpha,
        d_out_skipped,
        d_out_stats);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
