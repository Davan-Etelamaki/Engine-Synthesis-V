#include "sample_internal.cuh"
#include "common/es_stream_scratch.cuh"
#include <mutex>

using namespace es_internal_sample;

namespace {

struct SampleTopKScratch {
    float argmax_partial_val[ARGMAX_MAX_BSZ * ARGMAX_GRID_X];
    int32_t argmax_partial_idx[ARGMAX_MAX_BSZ * ARGMAX_GRID_X];
    float argmax_partial_sum[ARGMAX_MAX_BSZ * ARGMAX_GRID_X];
    float sample_partial_min[ARGMAX_MAX_BSZ * ARGMAX_GRID_X];
    float sample_hist_mass[ARGMAX_MAX_BSZ * SAMPLE_HIST_BINS];
    uint32_t sample_hist_cnt[ARGMAX_MAX_BSZ * SAMPLE_HIST_BINS];
    SampleRowState sample_state[ARGMAX_MAX_BSZ];
    float sample_cand_val[ARGMAX_MAX_BSZ * SAMPLE_CAND_MAX];
    int32_t sample_cand_id[ARGMAX_MAX_BSZ * SAMPLE_CAND_MAX];
    uint32_t sample_strict_cnt[ARGMAX_MAX_BSZ];
    uint32_t sample_bnd_cnt[ARGMAX_MAX_BSZ];
};

static SampleTopKScratch* get_sample_topk_scratch(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_retired[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<SampleTopKScratch>(
        s_slots, s_retired, s_mu, nullptr, 0u, 1u, false, stream);
}

__global__ void sample_stats_stage1_kernel(
    const float* __restrict__ logits,
    int32_t vocab_size,
    float inv_temp,
    SampleTopKScratch* __restrict__ ws)
{
    __shared__ float sh_val[32];
    __shared__ int32_t sh_idx[32];
    __shared__ float sh_sum[32];
    __shared__ float sh_min[32];

    const int b = blockIdx.y;
    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    const int num_warps = blockDim.x >> 5;
    const float* row = logits + (int64_t)b * vocab_size;

    const int chunk = (vocab_size + ARGMAX_GRID_X - 1) / ARGMAX_GRID_X;
    const int c_start = cta * chunk;
    const int c_end = min(vocab_size, c_start + chunk);

    float lmax = -INFINITY;
    int32_t lmax_id = -1;
    float lsum = 0.0f;
    float lmin = INFINITY;

    auto process_elem = [&](float lv, int32_t id) {
        if (isfinite(lv)) {
            argmax_accum_elem(lv, id, inv_temp, lmax, lmax_id, lsum);
            lmin = fminf(lmin, lv);
        }
    };

    if (c_start < c_end) {
        uintptr_t base_addr = reinterpret_cast<uintptr_t>(row + c_start);
        int head_rem = (int)((16u - (base_addr & 15u)) & 15u);
        bool can_vec = ((head_rem & 3) == 0);
        if (can_vec) {
            int head_elems = head_rem >> 2;
            int vec_start = min(c_end, c_start + head_elems);
            for (int v = c_start + tid; v < vec_start; v += blockDim.x) {
                process_elem(row[v], v);
            }
            int vec_n = (c_end - vec_start) >> 2;
            const float4* ptr4 = reinterpret_cast<const float4*>(row + vec_start);
            for (int vi = tid; vi < vec_n; vi += blockDim.x) {
                float4 v4 = ptr4[vi];
                int base = vec_start + (vi << 2);
                process_elem(v4.x, base);
                process_elem(v4.y, base + 1);
                process_elem(v4.z, base + 2);
                process_elem(v4.w, base + 3);
            }
            int tail_start = vec_start + (vec_n << 2);
            for (int v = tail_start + tid; v < c_end; v += blockDim.x) {
                process_elem(row[v], v);
            }
        } else {
            for (int v = c_start + tid; v < c_end; v += blockDim.x) {
                process_elem(row[v], v);
            }
        }
    }

    float best_v = -INFINITY;
    int32_t best_i = -1;
    float best_s = 0.0f;
    float best_min = INFINITY;
    sample_block_max_idx_lse_min_tid0(
        lmax, lmax_id, lsum, lmin, inv_temp,
        sh_val, sh_idx, sh_sum, sh_min, num_warps,
        &best_v, &best_i, &best_s, &best_min);
    if (tid == 0) {
        const int out_off = b * ARGMAX_GRID_X + cta;
        ws->argmax_partial_val[out_off] = best_v;
        ws->argmax_partial_idx[out_off] = best_i;
        ws->argmax_partial_sum[out_off] = best_s;
        ws->sample_partial_min[out_off] = best_min;
    }
}

__global__ void sample_pure_temp_stage2_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ d_out_tokens,
    float* __restrict__ d_out_logprobs,
    int32_t vocab_size,
    float inv_temp,
    uint64_t rng_seed,
    const SampleTopKScratch* __restrict__ ws)
{
    __shared__ float sh_val[32];
    __shared__ int32_t sh_idx[32];
    __shared__ float sh_sum[32];
    __shared__ float sh_cta_w[ARGMAX_GRID_X];
    __shared__ float sh_w[256];
    __shared__ int32_t sh_target_cta;
    __shared__ float sh_u_rem;
    __shared__ int32_t sh_chosen;
    __shared__ int32_t sh_done;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int num_warps = blockDim.x >> 5;
    const int base = b * ARGMAX_GRID_X;

    float v = (tid < ARGMAX_GRID_X) ? ws->argmax_partial_val[base + tid] : -INFINITY;
    int32_t idx = (tid < ARGMAX_GRID_X) ? ws->argmax_partial_idx[base + tid] : -1;
    float s = (tid < ARGMAX_GRID_X) ? ws->argmax_partial_sum[base + tid] : 0.0f;

    float gmax = -INFINITY;
    int32_t gid = -1;
    float gsum = 0.0f;
    sample_block_max_idx_lse(
        v, idx, s, inv_temp,
        sh_val, sh_idx, sh_sum, num_warps,
        &gmax, &gid, &gsum);

    if (tid < ARGMAX_GRID_X) {
        sh_cta_w[tid] = (s > 0.0f && isfinite(v) && isfinite(gmax))
                            ? (s * expf((v - gmax) * inv_temp))
                            : 0.0f;
    }
    __syncthreads();

    if (!isfinite(gmax) || gsum <= 0.0f || gid < 0) {
        if (tid == 0) {
            if (d_out_tokens) d_out_tokens[b] = (gid >= 0) ? gid : 0;
            if (d_out_logprobs) d_out_logprobs[b] = 0.0f;
        }
        return;
    }

    if (tid == 0) {
        float u01 = splitmix64_u01(rng_seed ^ ((uint64_t)b * 0x9E3779B97F4A7C15ULL + 1ULL));
        u01 = fminf(fmaxf(u01, 5.9604644775390625e-8f), 1.0f - 5.9604644775390625e-8f);
        float u_target = u01 * gsum;
        float pref = 0.0f;
        int32_t t_cta = -1;
        int32_t last_pos_cta = -1;
        float rem = 0.0f;
        for (int c = 0; c < ARGMAX_GRID_X; ++c) {
            float cw = sh_cta_w[c];
            if (cw > 0.0f) {
                last_pos_cta = c;
                if (pref + cw >= u_target) {
                    t_cta = c;
                    rem = fmaxf(0.0f, u_target - pref);
                    break;
                }
                pref += cw;
            }
        }
        if (t_cta < 0) {
            t_cta = (last_pos_cta >= 0) ? last_pos_cta : 0;
            rem = 0.0f;
        }
        sh_target_cta = t_cta;
        sh_u_rem = rem;
        sh_chosen = gid;
        sh_done = 0;
    }
    __syncthreads();

    const int chunk = (vocab_size + ARGMAX_GRID_X - 1) / ARGMAX_GRID_X;
    const int c_start = sh_target_cta * chunk;
    const int c_end = min(vocab_size, c_start + chunk);
    const float* row = logits + (int64_t)b * vocab_size;
    float pref = 0.0f;
    const float u_rem = sh_u_rem;

    for (int pos = c_start; pos < c_end; pos += blockDim.x) {
        int tok = pos + tid;
        float w = 0.0f;
        if (tok < c_end) {
            float lv = row[tok];
            if (isfinite(lv)) w = expf((lv - gmax) * inv_temp);
        }
        sh_w[tid] = w;
        __syncthreads();
        if (tid == 0) {
            for (int j = 0; j < blockDim.x && (pos + j) < c_end; ++j) {
                float w = sh_w[j];
                if (w > 0.0f) {
                    pref += w;
                    if (pref >= u_rem) {
                        sh_chosen = pos + j;
                        sh_done = 1;
                        break;
                    }
                }
            }
        }
        __syncthreads();
        if (sh_done) break;
    }

    if (tid == 0) {
        int32_t chosen = sh_chosen;
        float log_z = gmax * inv_temp + logf(fmaxf(gsum, 1e-20f));
        d_out_tokens[b] = chosen;
        if (d_out_logprobs) {
            d_out_logprobs[b] = row[chosen] * inv_temp - log_z;
        }
    }
}

__global__ void sample_stats_stage2_kernel(
    int32_t* __restrict__ d_out_tokens,
    float* __restrict__ d_out_logprobs,
    float inv_temp,
    float top_p,
    SampleTopKScratch* __restrict__ ws)
{
    __shared__ float sh_val[32];
    __shared__ int32_t sh_idx[32];
    __shared__ float sh_sum[32];
    __shared__ float sh_min[32];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int num_warps = blockDim.x >> 5;
    const int base = b * ARGMAX_GRID_X;

    // Clear per-row histogram buffers for the upcoming pass.
    if (tid < SAMPLE_HIST_BINS) {
        ws->sample_hist_mass[b * SAMPLE_HIST_BINS + tid] = 0.0f;
        ws->sample_hist_cnt[b * SAMPLE_HIST_BINS + tid] = 0u;
    }

    float v = (tid < ARGMAX_GRID_X) ? ws->argmax_partial_val[base + tid] : -INFINITY;
    int32_t idx = (tid < ARGMAX_GRID_X) ? ws->argmax_partial_idx[base + tid] : -1;
    float s = (tid < ARGMAX_GRID_X) ? ws->argmax_partial_sum[base + tid] : 0.0f;
    float mn = (tid < ARGMAX_GRID_X) ? ws->sample_partial_min[base + tid] : INFINITY;

    float gmax = -INFINITY;
    int32_t gid = -1;
    float gsum = 0.0f;
    float gmin = INFINITY;
    sample_block_max_idx_lse_min_tid0(
        v, idx, s, mn, inv_temp,
        sh_val, sh_idx, sh_sum, sh_min, num_warps,
        &gmax, &gid, &gsum, &gmin);

    if (tid == 0) {
        ws->sample_strict_cnt[b] = 0u;
        ws->sample_bnd_cnt[b] = 0u;
        SampleRowState st;
        st.global_max = gmax;
        st.total_sum = gsum;
        st.log_z = gmax * inv_temp + logf(fmaxf(gsum, 1e-20f));
        st.mass_above = 0.0f;
        st.target_mass = ((top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f) * gsum;
        st.argmax_id = gid;
        st.cnt_above = 0u;
        st.cnt_in_bin = 0u;
        st.tie_cutoff_id = -1;
        st.tie_cutoff_cta = -1;
        st.tie_rem_in_cta = 0u;
        if (!isfinite(gmax) || !isfinite(gmin) || gsum <= 0.0f || gid < 0) {
            st.u_lo = 0u;
            st.u_hi = 0u;
            st.shift = 0u;
            st.done = 1u;
            st.refine_done = 1u;
            if (d_out_tokens) d_out_tokens[b] = (gid >= 0) ? gid : 0;
            if (d_out_logprobs) d_out_logprobs[b] = 0.0f;
        } else {
            st.u_hi = float_to_ordered_u32(gmax);
            st.u_lo = float_to_ordered_u32(gmin);
            st.shift = calc_hist_shift(st.u_hi - st.u_lo);
            st.done = 0u;
            st.refine_done = (st.u_lo == st.u_hi) ? 1u : 0u;
        }
        ws->sample_state[b] = st;
    }
}

template <bool IS_TOPP>
__global__ void sample_hist_pass_kernel(
    const float* __restrict__ logits,
    int32_t vocab_size,
    float inv_temp,
    SampleTopKScratch* __restrict__ ws)
{
    __shared__ float sh_mass[SAMPLE_HIST_BINS];
    __shared__ uint32_t sh_cnt[SAMPLE_HIST_BINS];

    const int b = blockIdx.y;
    const SampleRowState st = ws->sample_state[b];
    if (st.done || st.refine_done) return;

    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = logits + (int64_t)b * vocab_size;
    const uint32_t u_lo = st.u_lo;
    const uint32_t u_hi = st.u_hi;
    const uint32_t shift = st.shift;
    const float gmax = st.global_max;

    if constexpr (IS_TOPP) {
        atomicExch(&sh_mass[tid], 0.0f);
    } else {
        atomicExch(&sh_cnt[tid], 0u);
    }
    __syncthreads();

    const int chunk = (vocab_size + ARGMAX_GRID_X - 1) / ARGMAX_GRID_X;
    const int c_start = cta * chunk;
    const int c_end = min(vocab_size, c_start + chunk);

    auto accum = [&](float lv) {
        if (isfinite(lv)) {
            uint32_t u = float_to_ordered_u32(lv);
            if (u >= u_lo && u <= u_hi) {
                uint32_t bin = (u_hi - u) >> shift;
                if constexpr (IS_TOPP) {
                    atomicAdd(&sh_mass[bin], expf((lv - gmax) * inv_temp));
                } else {
                    atomicAdd(&sh_cnt[bin], 1u);
                }
            }
        }
    };

    if (c_start < c_end) {
        uintptr_t base_addr = reinterpret_cast<uintptr_t>(row + c_start);
        int head_rem = (int)((16u - (base_addr & 15u)) & 15u);
        if ((head_rem & 3) == 0) {
            int head_elems = head_rem >> 2;
            int vec_start = min(c_end, c_start + head_elems);
            for (int v = c_start + tid; v < vec_start; v += blockDim.x) {
                accum(row[v]);
            }
            int vec_n = (c_end - vec_start) >> 2;
            const float4* ptr4 = reinterpret_cast<const float4*>(row + vec_start);
            for (int vi = tid; vi < vec_n; vi += blockDim.x) {
                float4 v4 = ptr4[vi];
                accum(v4.x);
                accum(v4.y);
                accum(v4.z);
                accum(v4.w);
            }
            int tail_start = vec_start + (vec_n << 2);
            for (int v = tail_start + tid; v < c_end; v += blockDim.x) {
                accum(row[v]);
            }
        } else {
            for (int v = c_start + tid; v < c_end; v += blockDim.x) {
                accum(row[v]);
            }
        }
    }
    __syncthreads();

    if constexpr (IS_TOPP) {
        float m = sh_mass[tid];
        if (m > 0.0f) {
            atomicAdd(&ws->sample_hist_mass[b * SAMPLE_HIST_BINS + tid], m);
        }
    } else {
        uint32_t c = sh_cnt[tid];
        if (c > 0u) {
            atomicAdd(&ws->sample_hist_cnt[b * SAMPLE_HIST_BINS + tid], c);
        }
    }
}

template <bool IS_TOPP>
__global__ void sample_hist_step_kernel(int32_t top_k, SampleTopKScratch* __restrict__ ws)
{
    __shared__ float sh_mass[SAMPLE_HIST_BINS];
    __shared__ uint32_t sh_cnt[SAMPLE_HIST_BINS];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const SampleRowState* st_ptr = &ws->sample_state[b];
    if (st_ptr->done || st_ptr->refine_done) return;

    if constexpr (IS_TOPP) {
        sh_mass[tid] = ws->sample_hist_mass[b * SAMPLE_HIST_BINS + tid];
        ws->sample_hist_mass[b * SAMPLE_HIST_BINS + tid] = 0.0f;
    } else {
        sh_cnt[tid] = ws->sample_hist_cnt[b * SAMPLE_HIST_BINS + tid];
        ws->sample_hist_cnt[b * SAMPLE_HIST_BINS + tid] = 0u;
    }
    __syncthreads();

    if (tid == 0) {
        SampleRowState* st = &ws->sample_state[b];
        uint32_t u_lo = st->u_lo;
        uint32_t u_hi = st->u_hi;
        uint32_t shift = st->shift;
        if constexpr (IS_TOPP) {
            float mass_above = st->mass_above;
            float target_mass = st->target_mass;
            float cum = mass_above;
            int b_cut = -1;
            int last_nz = 0;
            #pragma unroll 1
            for (int i = 0; i < SAMPLE_HIST_BINS; ++i) {
                float mi = sh_mass[i];
                if (mi > 0.0f) last_nz = i;
                if (cum + mi >= target_mass) {
                    b_cut = i;
                    break;
                }
                cum += mi;
            }
            if (b_cut < 0) {
                b_cut = last_nz;
                cum = mass_above;
                #pragma unroll 1
                for (int i = 0; i < b_cut; ++i) cum += sh_mass[i];
            }
            st->mass_above = cum;
            uint64_t hi_off = (uint64_t)b_cut << shift;
            uint64_t lo_off = (((uint64_t)(b_cut + 1) << shift) - 1ULL);
            uint32_t new_hi = (uint32_t)((uint64_t)u_hi - hi_off);
            uint32_t new_lo = ((uint64_t)(u_hi - u_lo) >= lo_off)
                                  ? (uint32_t)((uint64_t)u_hi - lo_off)
                                  : u_lo;
            st->u_hi = new_hi;
            st->u_lo = new_lo;
            st->shift = calc_hist_shift(new_hi - new_lo);
            if (new_lo == new_hi) st->refine_done = 1u;
        } else {
            uint32_t cnt_above = st->cnt_above;
            uint32_t total_in_range = 0u;
            #pragma unroll 1
            for (int i = 0; i < SAMPLE_HIST_BINS; ++i) total_in_range += sh_cnt[i];
            if (cnt_above + total_in_range <= (uint32_t)top_k) {
                st->cnt_above = 0u;
                st->cnt_in_bin = cnt_above + total_in_range;
                st->u_hi = float_to_ordered_u32(st->global_max);
                st->shift = 0u;
                st->refine_done = 1u;
            } else {
                uint32_t cum = cnt_above;
                int b_cut = SAMPLE_HIST_BINS - 1;
                #pragma unroll 1
                for (int i = 0; i < SAMPLE_HIST_BINS; ++i) {
                    uint32_t ci = sh_cnt[i];
                    if (cum + ci >= (uint32_t)top_k) {
                        b_cut = i;
                        break;
                    }
                    cum += ci;
                }
                st->cnt_above = cum;
                st->cnt_in_bin = sh_cnt[b_cut];
                uint64_t hi_off = (uint64_t)b_cut << shift;
                uint64_t lo_off = (((uint64_t)(b_cut + 1) << shift) - 1ULL);
                uint32_t new_hi = (uint32_t)((uint64_t)u_hi - hi_off);
                uint32_t new_lo = ((uint64_t)(u_hi - u_lo) >= lo_off)
                                      ? (uint32_t)((uint64_t)u_hi - lo_off)
                                      : u_lo;
                st->u_hi = new_hi;
                st->u_lo = new_lo;
                st->shift = calc_hist_shift(new_hi - new_lo);
                if (new_lo == new_hi) st->refine_done = 1u;
            }
        }
    }
}

__global__ void sample_top_p_cta_mass_kernel(
    const float* __restrict__ logits,
    int32_t vocab_size,
    float inv_temp,
    SampleTopKScratch* __restrict__ ws)
{
    __shared__ float sh_warps[32];
    __shared__ uint32_t sh_cnt[32];

    const int b = blockIdx.y;
    const SampleRowState st = ws->sample_state[b];
    if (st.done) return;

    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = blockDim.x >> 5;
    const float* row = logits + (int64_t)b * vocab_size;
    const uint32_t u_ex = st.u_lo;
    const float gmax = st.global_max;

    const int chunk = (vocab_size + ARGMAX_GRID_X - 1) / ARGMAX_GRID_X;
    const int c_start = cta * chunk;
    const int c_end = min(vocab_size, c_start + chunk);

    float local_sum = 0.0f;
    uint32_t local_tie = 0u;
    auto accum = [&](float lv) {
        if (isfinite(lv)) {
            uint32_t u = float_to_ordered_u32(lv);
            if (u > u_ex) {
                local_sum += expf((lv - gmax) * inv_temp);
            } else if (u == u_ex) {
                ++local_tie;
            }
        }
    };

    if (c_start < c_end) {
        uintptr_t base_addr = reinterpret_cast<uintptr_t>(row + c_start);
        int head_rem = (int)((16u - (base_addr & 15u)) & 15u);
        if ((head_rem & 3) == 0) {
            int head_elems = head_rem >> 2;
            int vec_start = min(c_end, c_start + head_elems);
            for (int v = c_start + tid; v < vec_start; v += blockDim.x) {
                accum(row[v]);
            }
            int vec_n = (c_end - vec_start) >> 2;
            const float4* ptr4 = reinterpret_cast<const float4*>(row + vec_start);
            for (int vi = tid; vi < vec_n; vi += blockDim.x) {
                float4 v4 = ptr4[vi];
                accum(v4.x);
                accum(v4.y);
                accum(v4.z);
                accum(v4.w);
            }
            int tail_start = vec_start + (vec_n << 2);
            for (int v = tail_start + tid; v < c_end; v += blockDim.x) {
                accum(row[v]);
            }
        } else {
            for (int v = c_start + tid; v < c_end; v += blockDim.x) {
                accum(row[v]);
            }
        }
    }

    float cta_mass = sample_block_sum(local_sum, sh_warps, num_warps);
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        local_tie += __shfl_xor_sync(0xFFFFFFFFu, local_tie, m);
    }
    if (lane == 0) sh_cnt[warp_id] = local_tie;
    __syncthreads();
    if (tid == 0) {
        uint32_t cta_tie = 0u;
        for (int w = 0; w < num_warps; ++w) cta_tie += sh_cnt[w];
        ws->argmax_partial_sum[b * ARGMAX_GRID_X + cta] = cta_mass;
        ws->sample_hist_cnt[b * SAMPLE_HIST_BINS + cta] = cta_tie;
    }
}

__global__ void sample_top_p_tie_resolve_kernel(
    const float* __restrict__ logits,
    int32_t vocab_size,
    float inv_temp,
    SampleTopKScratch* __restrict__ ws)
{
    __shared__ uint32_t sh_cnt[ARGMAX_GRID_X];
    __shared__ uint8_t sh_flag[256];
    __shared__ int32_t sh_target_cta;
    __shared__ uint32_t sh_rem_in_cta;
    __shared__ int32_t sh_cutoff_id;
    __shared__ int32_t sh_done;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const SampleRowState st = ws->sample_state[b];
    if (st.done) return;

    if (tid < ARGMAX_GRID_X) sh_cnt[tid] = ws->sample_hist_cnt[b * SAMPLE_HIST_BINS + tid];
    __syncthreads();

    const uint32_t u_ex = st.u_lo;
    if (tid == 0) {
        float strict_mass = 0.0f;
        for (int c = 0; c < ARGMAX_GRID_X; ++c) {
            float sm = ws->argmax_partial_sum[b * ARGMAX_GRID_X + c];
            if (sm > 0.0f) strict_mass += sm;
        }
        float w_ex = expf((ordered_u32_to_float(u_ex) - st.global_max) * inv_temp);
        float rem = st.target_mass - strict_mass;
        uint32_t tie_need = 0u;
        if (rem <= 0.0f) {
            tie_need = (strict_mass > 0.0f) ? 0u : 1u;
        } else if (w_ex > 0.0f && isfinite(w_ex)) {
            tie_need = (uint32_t)fmaxf(1.0f, fminf((float)vocab_size, ceilf(rem / w_ex)));
            while (tie_need > 1u && ((float)(tie_need - 1u) * w_ex) >= rem) --tie_need;
        } else {
            tie_need = 1u;
        }

        sh_target_cta = -1;
        sh_rem_in_cta = 0u;
        sh_cutoff_id = -1;
        sh_done = 1;
        if (tie_need > 0u) {
            uint32_t pref = 0u;
            int32_t t_cta = -1;
            uint32_t rem_c = 0u;
            for (int c = 0; c < ARGMAX_GRID_X; ++c) {
                uint32_t cc = sh_cnt[c];
                if (cc > 0u) {
                    if (pref + cc >= tie_need) {
                        t_cta = c;
                        rem_c = tie_need - pref;
                        break;
                    }
                    pref += cc;
                }
            }
            if (t_cta < 0) {
                sh_target_cta = ARGMAX_GRID_X;
                sh_cutoff_id = vocab_size - 1;
            } else {
                sh_target_cta = t_cta;
                sh_rem_in_cta = rem_c;
                sh_done = 0;
            }
        }
    }
    __syncthreads();

    if (!sh_done) {
        const int chunk = (vocab_size + ARGMAX_GRID_X - 1) / ARGMAX_GRID_X;
        const int c_start = sh_target_cta * chunk;
        const int c_end = min(vocab_size, c_start + chunk);
        const float* row = logits + (int64_t)b * vocab_size;
        uint32_t seen = 0u;
        const uint32_t rem_c = sh_rem_in_cta;
        for (int pos = c_start; pos < c_end; pos += blockDim.x) {
            int tok = pos + tid;
            uint8_t hit = 0u;
            if (tok < c_end) {
                float lv = row[tok];
                if (isfinite(lv) && float_to_ordered_u32(lv) == u_ex) hit = 1u;
            }
            sh_flag[tid] = hit;
            __syncthreads();
            if (tid == 0) {
                for (int j = 0; j < blockDim.x && (pos + j) < c_end; ++j) {
                    if (sh_flag[j]) {
                        ++seen;
                        if (seen == rem_c) {
                            sh_cutoff_id = pos + j;
                            sh_done = 1;
                            break;
                        }
                    }
                }
            }
            __syncthreads();
            if (sh_done) break;
        }
    }

    if (tid == 0) {
        SampleRowState* st_mut = &ws->sample_state[b];
        st_mut->tie_cutoff_id = sh_cutoff_id;
        st_mut->tie_cutoff_cta = sh_target_cta;
        st_mut->tie_rem_in_cta = sh_rem_in_cta;
    }
}

__global__ void sample_top_p_select_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ d_out_tokens,
    float* __restrict__ d_out_logprobs,
    int32_t vocab_size,
    float inv_temp,
    uint64_t rng_seed,
    const SampleTopKScratch* __restrict__ ws)
{
    __shared__ float sh_cta_w[ARGMAX_GRID_X];
    __shared__ float sh_w[256];
    __shared__ int32_t sh_target_cta;
    __shared__ float sh_u_rem;
    __shared__ int32_t sh_chosen;
    __shared__ int32_t sh_done;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const SampleRowState st = ws->sample_state[b];
    if (st.done) return;

    const uint32_t u_ex = st.u_lo;
    const int32_t tie_cutoff_id = st.tie_cutoff_id;
    const int32_t tie_cutoff_cta = st.tie_cutoff_cta;
    const uint32_t tie_rem_in_cta = st.tie_rem_in_cta;

    if (tid < ARGMAX_GRID_X) {
        float cw = ws->argmax_partial_sum[b * ARGMAX_GRID_X + tid];
        float lv_ex = ordered_u32_to_float(u_ex);
        float w_ex = expf((lv_ex - st.global_max) * inv_temp);
        if (tid < tie_cutoff_cta) {
            cw += (float)ws->sample_hist_cnt[b * SAMPLE_HIST_BINS + tid] * w_ex;
        } else if (tid == tie_cutoff_cta) {
            cw += (float)tie_rem_in_cta * w_ex;
        }
        sh_cta_w[tid] = cw;
    }
    __syncthreads();

    if (tid == 0) {
        float kept_mass = 0.0f;
        for (int c = 0; c < ARGMAX_GRID_X; ++c) {
            if (sh_cta_w[c] > 0.0f) kept_mass += sh_cta_w[c];
        }
        float u01 = splitmix64_u01(rng_seed ^ ((uint64_t)b * 0x9E3779B97F4A7C15ULL + 1ULL));
        u01 = fminf(fmaxf(u01, 5.9604644775390625e-8f), 1.0f - 5.9604644775390625e-8f);
        float u_target = u01 * kept_mass;
        float pref = 0.0f;
        int32_t t_cta = -1;
        int32_t last_pos_cta = -1;
        float rem = 0.0f;
        for (int c = 0; c < ARGMAX_GRID_X; ++c) {
            float cw = sh_cta_w[c];
            if (cw > 0.0f) {
                last_pos_cta = c;
                if (pref + cw >= u_target) {
                    t_cta = c;
                    rem = fmaxf(0.0f, u_target - pref);
                    break;
                }
                pref += cw;
            }
        }
        if (t_cta < 0) {
            t_cta = (last_pos_cta >= 0) ? last_pos_cta : 0;
            rem = 0.0f;
        }
        sh_target_cta = t_cta;
        sh_u_rem = rem;
        sh_chosen = st.argmax_id;
        sh_done = (kept_mass <= 0.0f) ? 1 : 0;
    }
    __syncthreads();

    const int chunk = (vocab_size + ARGMAX_GRID_X - 1) / ARGMAX_GRID_X;
    const int c_start = sh_target_cta * chunk;
    const int c_end = min(vocab_size, c_start + chunk);
    const float* row = logits + (int64_t)b * vocab_size;
    const float gmax = st.global_max;
    const float u_rem = sh_u_rem;
    float pref = 0.0f;

    if (!sh_done) {
        for (int pos = c_start; pos < c_end; pos += blockDim.x) {
            int tok = pos + tid;
            float w = 0.0f;
            if (tok < c_end) {
                float lv = row[tok];
                if (isfinite(lv)) {
                    uint32_t u = float_to_ordered_u32(lv);
                    if (u > u_ex || (u == u_ex && tok <= tie_cutoff_id)) {
                        w = expf((lv - gmax) * inv_temp);
                    }
                }
            }
            sh_w[tid] = w;
            __syncthreads();
            if (tid == 0) {
                for (int j = 0; j < blockDim.x && (pos + j) < c_end; ++j) {
                    float w = sh_w[j];
                    if (w > 0.0f) {
                        pref += w;
                        if (pref >= u_rem) {
                            sh_chosen = pos + j;
                            sh_done = 1;
                            break;
                        }
                    }
                }
            }
            __syncthreads();
            if (sh_done) break;
        }
    }

    if (tid == 0) {
        int32_t chosen = sh_chosen;
        d_out_tokens[b] = chosen;
        if (d_out_logprobs) {
            d_out_logprobs[b] = row[chosen] * inv_temp - st.log_z;
        }
    }
}

__global__ void sample_topk_collect_kernel(
    const float* __restrict__ logits,
    int32_t vocab_size,
    SampleTopKScratch* __restrict__ ws)
{
    const int b = blockIdx.y;
    const SampleRowState st = ws->sample_state[b];
    if (st.done) return;

    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = logits + (int64_t)b * vocab_size;
    const uint32_t u_lo = st.u_lo;
    const uint32_t u_hi = st.u_hi;
    const uint32_t cnt_above = st.cnt_above;
    const int cand_base = b * SAMPLE_CAND_MAX;

    const int chunk = (vocab_size + ARGMAX_GRID_X - 1) / ARGMAX_GRID_X;
    const int c_start = cta * chunk;
    const int c_end = min(vocab_size, c_start + chunk);

    auto collect = [&](float lv, int32_t id) {
        if (isfinite(lv)) {
            uint32_t u = float_to_ordered_u32(lv);
            if (u > u_hi) {
                uint32_t pos = atomicAdd(&ws->sample_strict_cnt[b], 1u);
                if (pos < cnt_above && pos < (uint32_t)SAMPLE_CAND_MAX) {
                    ws->sample_cand_val[cand_base + pos] = lv;
                    ws->sample_cand_id[cand_base + pos] = id;
                }
            } else if (u >= u_lo) {
                uint32_t pos = atomicAdd(&ws->sample_bnd_cnt[b], 1u);
                uint32_t slot = cnt_above + pos;
                if (slot < (uint32_t)SAMPLE_CAND_MAX) {
                    ws->sample_cand_val[cand_base + slot] = lv;
                    ws->sample_cand_id[cand_base + slot] = id;
                }
            }
        }
    };

    if (c_start < c_end) {
        uintptr_t base_addr = reinterpret_cast<uintptr_t>(row + c_start);
        int head_rem = (int)((16u - (base_addr & 15u)) & 15u);
        if ((head_rem & 3) == 0) {
            int head_elems = head_rem >> 2;
            int vec_start = min(c_end, c_start + head_elems);
            for (int v = c_start + tid; v < vec_start; v += blockDim.x) {
                collect(row[v], v);
            }
            int vec_n = (c_end - vec_start) >> 2;
            const float4* ptr4 = reinterpret_cast<const float4*>(row + vec_start);
            for (int vi = tid; vi < vec_n; vi += blockDim.x) {
                float4 v4 = ptr4[vi];
                int base = vec_start + (vi << 2);
                collect(v4.x, base);
                collect(v4.y, base + 1);
                collect(v4.z, base + 2);
                collect(v4.w, base + 3);
            }
            int tail_start = vec_start + (vec_n << 2);
            for (int v = tail_start + tid; v < c_end; v += blockDim.x) {
                collect(row[v], v);
            }
        } else {
            for (int v = c_start + tid; v < c_end; v += blockDim.x) {
                collect(row[v], v);
            }
        }
    }
}

__global__ void sample_topk_finalize_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ d_out_tokens,
    float* __restrict__ d_out_logprobs,
    int32_t vocab_size,
    float inv_temp,
    int32_t top_k,
    float top_p,
    uint64_t rng_seed,
    const SampleTopKScratch* __restrict__ ws)
{
    __shared__ float sh_cand_val[SAMPLE_CAND_MAX];
    __shared__ int32_t sh_cand_id[SAMPLE_CAND_MAX];
    __shared__ float sh_sel_prob[256];
    __shared__ int32_t sh_sel_id[256];
    __shared__ uint32_t sh_cnt[SAMPLE_HIST_BINS];
    __shared__ uint32_t sh_exact_u;
    __shared__ int32_t sh_n_cand;
    __shared__ uint32_t sh_tie_rem;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const SampleRowState st = ws->sample_state[b];
    if (st.done) return;

    const float* row = logits + (int64_t)b * vocab_size;
    const int cand_base = b * SAMPLE_CAND_MAX;
    const uint32_t strict_n = min(ws->sample_strict_cnt[b], st.cnt_above);
    const uint32_t bnd_total = ws->sample_bnd_cnt[b];

    int total_n = 0;
    if (st.cnt_above + bnd_total <= (uint32_t)SAMPLE_CAND_MAX) {
        // Fast path: all strict + boundary candidates fit in ws->sample_cand.
        total_n = (int)(strict_n + bnd_total);
        for (int i = tid; i < (int)strict_n; i += blockDim.x) {
            sh_cand_val[i] = ws->sample_cand_val[cand_base + i];
            sh_cand_id[i] = ws->sample_cand_id[cand_base + i];
        }
        for (int i = tid; i < (int)bnd_total; i += blockDim.x) {
            sh_cand_val[strict_n + i] = ws->sample_cand_val[cand_base + st.cnt_above + i];
            sh_cand_id[strict_n + i] = ws->sample_cand_id[cand_base + st.cnt_above + i];
        }
        __syncthreads();
    } else {
        // Boundary tie overflow path: after 3 radix passes u_hi - u_lo <= 255 ULPs.
        for (int i = tid; i < (int)strict_n; i += blockDim.x) {
            sh_cand_val[i] = ws->sample_cand_val[cand_base + i];
            sh_cand_id[i] = ws->sample_cand_id[cand_base + i];
        }
        atomicExch(&sh_cnt[tid], 0u);
        __syncthreads();

        const uint32_t u_lo = st.u_lo;
        const uint32_t u_hi = st.u_hi;
        if (u_lo < u_hi) {
            for (int v = tid; v < vocab_size; v += blockDim.x) {
                float lv = row[v];
                if (isfinite(lv)) {
                    uint32_t u = float_to_ordered_u32(lv);
                    if (u >= u_lo && u <= u_hi) {
                        atomicAdd(&sh_cnt[u_hi - u], 1u);
                    }
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            uint32_t cum = strict_n;
            uint32_t u_ex = u_lo;
            if (u_lo < u_hi) {
                uint32_t diff = u_hi - u_lo;
                for (uint32_t d = 0; d <= diff; ++d) {
                    if (cum + sh_cnt[d] >= (uint32_t)top_k) {
                        u_ex = u_hi - d;
                        break;
                    }
                    cum += sh_cnt[d];
                }
            }
            sh_exact_u = u_ex;
            sh_n_cand = (int)strict_n;
            sh_tie_rem = ((uint32_t)top_k > cum) ? ((uint32_t)top_k - cum) : 0u;
        }
        __syncthreads();

        const uint32_t u_ex = sh_exact_u;
        for (int pos = 0; pos < vocab_size; pos += blockDim.x) {
            int v = pos + tid;
            float lv = (v < vocab_size) ? row[v] : -INFINITY;
            uint32_t u = isfinite(lv) ? float_to_ordered_u32(lv) : 0u;
            int flag = 0;
            if (v < vocab_size && isfinite(lv)) {
                if (u > u_ex && u <= u_hi) flag = 2;
                else if (u == u_ex) flag = 1;
            }
            atomicExch(&sh_cnt[tid], (uint32_t)flag);
            __syncthreads();
            if (tid == 0) {
                for (int j = 0; j < blockDim.x && (pos + j) < vocab_size; ++j) {
                    uint32_t f = sh_cnt[j];
                    if (f == 2u && sh_n_cand < SAMPLE_CAND_MAX) {
                        int slot = sh_n_cand++;
                        sh_cand_val[slot] = row[pos + j];
                        sh_cand_id[slot] = pos + j;
                    } else if (f == 1u && sh_tie_rem > 0u && sh_n_cand < SAMPLE_CAND_MAX) {
                        int slot = sh_n_cand++;
                        sh_cand_val[slot] = row[pos + j];
                        sh_cand_id[slot] = pos + j;
                        --sh_tie_rem;
                    }
                }
            }
            __syncthreads();
            if (sh_n_cand >= top_k && sh_tie_rem == 0u && u_ex == u_hi) break;
        }
        total_n = sh_n_cand;
    }

    const int k_eff = min(top_k, total_n);
    if (k_eff <= 0) {
        if (tid == 0) {
            d_out_tokens[b] = (st.argmax_id >= 0) ? st.argmax_id : 0;
            if (d_out_logprobs) d_out_logprobs[b] = 0.0f;
        }
        return;
    }

    // Block bitonic sort over n_pow2 <= SAMPLE_CAND_MAX in descending (logit, -id) order.
    int n_pow2 = 1;
    while (n_pow2 < total_n && n_pow2 < SAMPLE_CAND_MAX) n_pow2 <<= 1;
    for (int i = total_n + tid; i < n_pow2; i += blockDim.x) {
        sh_cand_val[i] = -INFINITY;
        sh_cand_id[i] = -1;
    }
    __syncthreads();

    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n_pow2; i += blockDim.x) {
                int ixj = i ^ j;
                if (ixj > i) {
                    const bool desc = ((i & k) == 0);
                    const float vi = sh_cand_val[i];
                    const int32_t ii = sh_cand_id[i];
                    const float vj = sh_cand_val[ixj];
                    const int32_t ij = sh_cand_id[ixj];
                    const bool j_better = raw_topk_better(vj, ij, vi, ii);
                    if (desc ? j_better : (!j_better && (vj != vi || ij != ii))) {
                        sh_cand_val[i] = vj;
                        sh_cand_id[i] = ij;
                        sh_cand_val[ixj] = vi;
                        sh_cand_id[ixj] = ii;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid < k_eff) {
        sh_sel_id[tid] = sh_cand_id[tid];
        sh_sel_prob[tid] = expf((sh_cand_val[tid] - st.global_max) * inv_temp);
    }
    __syncthreads();

    if (tid == 0) {
        float cand_sum = 0.0f;
        for (int k = 0; k < k_eff; ++k) cand_sum += sh_sel_prob[k];
        float p_cut = (top_p > 0.0f && top_p < 1.0f) ? (top_p * cand_sum) : cand_sum;
        float kept_sum = 0.0f;
        int keep_n = 0;
        for (int k = 0; k < k_eff; ++k) {
            if (k == 0 || kept_sum < p_cut) {
                kept_sum += sh_sel_prob[k];
                keep_n = k + 1;
            } else {
                break;
            }
        }
        float u = splitmix64_u01(rng_seed ^ ((uint64_t)b * 0x9E3779B97F4A7C15ULL + 1ULL)) * kept_sum;
        float cdf = 0.0f;
        int32_t chosen = sh_sel_id[0];
        for (int k = 0; k < keep_n; ++k) {
            cdf += sh_sel_prob[k];
            if (cdf >= u) {
                chosen = sh_sel_id[k];
                break;
            }
        }
        if (chosen < 0) chosen = (st.argmax_id >= 0) ? st.argmax_id : 0;
        d_out_tokens[b] = chosen;
        if (d_out_logprobs) d_out_logprobs[b] = row[chosen] * inv_temp - st.log_z;
    }
}

__global__ void sample_topk_filter_resolve_kernel(
    const float* __restrict__ logits,
    int32_t vocab_size,
    float inv_temp,
    int32_t top_k,
    float top_p,
    SampleTopKScratch* __restrict__ ws)
{
    __shared__ float sh_cand_val[SAMPLE_CAND_MAX];
    __shared__ int32_t sh_cand_id[SAMPLE_CAND_MAX];
    __shared__ float sh_sel_prob[256];
    __shared__ uint32_t sh_cnt[SAMPLE_HIST_BINS];
    __shared__ uint32_t sh_exact_u;
    __shared__ int32_t sh_n_cand;
    __shared__ uint32_t sh_tie_rem;
    __shared__ int32_t sh_keep_n;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const SampleRowState st = ws->sample_state[b];
    if (st.done) return;

    const float* row = logits + (int64_t)b * vocab_size;
    const int cand_base = b * SAMPLE_CAND_MAX;
    const uint32_t strict_n = min(ws->sample_strict_cnt[b], st.cnt_above);
    const uint32_t bnd_total = ws->sample_bnd_cnt[b];

    int total_n = 0;
    if (st.cnt_above + bnd_total <= (uint32_t)SAMPLE_CAND_MAX) {
        total_n = (int)(strict_n + bnd_total);
        for (int i = tid; i < (int)strict_n; i += blockDim.x) {
            sh_cand_val[i] = ws->sample_cand_val[cand_base + i];
            sh_cand_id[i] = ws->sample_cand_id[cand_base + i];
        }
        for (int i = tid; i < (int)bnd_total; i += blockDim.x) {
            sh_cand_val[strict_n + i] = ws->sample_cand_val[cand_base + st.cnt_above + i];
            sh_cand_id[strict_n + i] = ws->sample_cand_id[cand_base + st.cnt_above + i];
        }
        __syncthreads();
    } else {
        for (int i = tid; i < (int)strict_n; i += blockDim.x) {
            sh_cand_val[i] = ws->sample_cand_val[cand_base + i];
            sh_cand_id[i] = ws->sample_cand_id[cand_base + i];
        }
        atomicExch(&sh_cnt[tid], 0u);
        __syncthreads();

        const uint32_t u_lo = st.u_lo;
        const uint32_t u_hi = st.u_hi;
        if (u_lo < u_hi) {
            for (int v = tid; v < vocab_size; v += blockDim.x) {
                float lv = row[v];
                if (isfinite(lv)) {
                    uint32_t u = float_to_ordered_u32(lv);
                    if (u >= u_lo && u <= u_hi) {
                        atomicAdd(&sh_cnt[u_hi - u], 1u);
                    }
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            uint32_t cum = strict_n;
            uint32_t u_ex = u_lo;
            if (u_lo < u_hi) {
                uint32_t diff = u_hi - u_lo;
                for (uint32_t d = 0; d <= diff; ++d) {
                    if (cum + sh_cnt[d] >= (uint32_t)top_k) {
                        u_ex = u_hi - d;
                        break;
                    }
                    cum += sh_cnt[d];
                }
            }
            sh_exact_u = u_ex;
            sh_n_cand = (int)strict_n;
            sh_tie_rem = ((uint32_t)top_k > cum) ? ((uint32_t)top_k - cum) : 0u;
        }
        __syncthreads();

        const uint32_t u_ex = sh_exact_u;
        for (int pos = 0; pos < vocab_size; pos += blockDim.x) {
            int v = pos + tid;
            float lv = (v < vocab_size) ? row[v] : -INFINITY;
            uint32_t u = isfinite(lv) ? float_to_ordered_u32(lv) : 0u;
            int flag = 0;
            if (v < vocab_size && isfinite(lv)) {
                if (u > u_ex && u <= u_hi) flag = 2;
                else if (u == u_ex) flag = 1;
            }
            atomicExch(&sh_cnt[tid], (uint32_t)flag);
            __syncthreads();
            if (tid == 0) {
                for (int j = 0; j < blockDim.x && (pos + j) < vocab_size; ++j) {
                    uint32_t f = sh_cnt[j];
                    if (f == 2u && sh_n_cand < SAMPLE_CAND_MAX) {
                        int slot = sh_n_cand++;
                        sh_cand_val[slot] = row[pos + j];
                        sh_cand_id[slot] = pos + j;
                    } else if (f == 1u && sh_tie_rem > 0u && sh_n_cand < SAMPLE_CAND_MAX) {
                        int slot = sh_n_cand++;
                        sh_cand_val[slot] = row[pos + j];
                        sh_cand_id[slot] = pos + j;
                        --sh_tie_rem;
                    }
                }
            }
            __syncthreads();
            if (sh_n_cand >= top_k && sh_tie_rem == 0u && u_ex == u_hi) break;
        }
        total_n = sh_n_cand;
    }

    const int k_eff = min(top_k, total_n);
    if (k_eff <= 0) {
        if (tid == 0) {
            ws->sample_strict_cnt[b] = 0u;
        }
        return;
    }

    int n_pow2 = 1;
    while (n_pow2 < total_n && n_pow2 < SAMPLE_CAND_MAX) n_pow2 <<= 1;
    for (int i = total_n + tid; i < n_pow2; i += blockDim.x) {
        sh_cand_val[i] = -INFINITY;
        sh_cand_id[i] = -1;
    }
    __syncthreads();

    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n_pow2; i += blockDim.x) {
                int ixj = i ^ j;
                if (ixj > i) {
                    const bool desc = ((i & k) == 0);
                    const float vi = sh_cand_val[i];
                    const int32_t ii = sh_cand_id[i];
                    const float vj = sh_cand_val[ixj];
                    const int32_t ij = sh_cand_id[ixj];
                    const bool j_better = raw_topk_better(vj, ij, vi, ii);
                    if (desc ? j_better : (!j_better && (vj != vi || ij != ii))) {
                        sh_cand_val[i] = vj;
                        sh_cand_id[i] = ij;
                        sh_cand_val[ixj] = vi;
                        sh_cand_id[ixj] = ii;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid < k_eff) {
        sh_sel_prob[tid] = expf((sh_cand_val[tid] - st.global_max) * inv_temp);
    }
    __syncthreads();

    if (tid == 0) {
        int keep_n = k_eff;
        if (top_p > 0.0f && top_p < 1.0f) {
            float cand_sum = 0.0f;
            for (int k = 0; k < k_eff; ++k) cand_sum += sh_sel_prob[k];
            float p_cut = top_p * cand_sum;
            float kept_sum = 0.0f;
            keep_n = 0;
            for (int k = 0; k < k_eff; ++k) {
                if (k == 0 || kept_sum < p_cut) {
                    kept_sum += sh_sel_prob[k];
                    keep_n = k + 1;
                } else {
                    break;
                }
            }
        }
        sh_keep_n = keep_n;
        ws->sample_strict_cnt[b] = (uint32_t)keep_n;
    }
    __syncthreads();

    const int keep_n = sh_keep_n;
    if (tid < keep_n) {
        ws->sample_cand_id[cand_base + tid] = sh_cand_id[tid];
        ws->sample_cand_val[cand_base + tid] = sh_cand_val[tid];
    }
}

__global__ void sample_mask_all_minus_inf_kernel(
    float* __restrict__ logits,
    int32_t vocab_size,
    const SampleTopKScratch* __restrict__ ws)
{
    const int b = blockIdx.y;
    const SampleRowState st = ws->sample_state[b];
    if (st.done) return;
    if (ws->sample_strict_cnt[b] == 0u) return;

    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    float* row = logits + (int64_t)b * vocab_size;
    const int chunk = (vocab_size + ARGMAX_GRID_X - 1) / ARGMAX_GRID_X;
    const int c_start = cta * chunk;
    const int c_end = min(vocab_size, c_start + chunk);
    for (int v = c_start + tid; v < c_end; v += blockDim.x) {
        row[v] = -INFINITY;
    }
}

__global__ void sample_scatter_kept_kernel(
    float* __restrict__ logits,
    int32_t vocab_size,
    const SampleTopKScratch* __restrict__ ws)
{
    const int b = blockIdx.x;
    const SampleRowState st = ws->sample_state[b];
    if (st.done) return;
    const int keep_n = (int)ws->sample_strict_cnt[b];
    if (keep_n <= 0) return;

    const int tid = threadIdx.x;
    if (tid < keep_n) {
        const int cand_base = b * SAMPLE_CAND_MAX;
        const int32_t id = ws->sample_cand_id[cand_base + tid];
        const float val = ws->sample_cand_val[cand_base + tid];
        if (id >= 0 && id < vocab_size) {
            logits[(int64_t)b * vocab_size + id] = val;
        }
    }
}

__global__ void sample_top_p_mask_kernel(
    float* __restrict__ logits,
    int32_t vocab_size,
    const SampleTopKScratch* __restrict__ ws)
{
    const int b = blockIdx.y;
    const SampleRowState st = ws->sample_state[b];
    if (st.done) return;

    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    float* row = logits + (int64_t)b * vocab_size;
    const uint32_t u_ex = st.u_lo;
    const int32_t tie_cutoff_id = st.tie_cutoff_id;
    const int32_t argmax_id = st.argmax_id;

    const int chunk = (vocab_size + ARGMAX_GRID_X - 1) / ARGMAX_GRID_X;
    const int c_start = cta * chunk;
    const int c_end = min(vocab_size, c_start + chunk);
    for (int v = c_start + tid; v < c_end; v += blockDim.x) {
        float lv = row[v];
        if (v != argmax_id && isfinite(lv)) {
            uint32_t u = float_to_ordered_u32(lv);
            if (u < u_ex || (u == u_ex && v > tie_cutoff_id)) {
                row[v] = -INFINITY;
            }
        }
    }
}


}  // namespace

extern "C" {


es_status_t es_sample_top_k_p(
    float* logits, const int32_t* d_history, const int32_t* d_hist_lens,
    int32_t* d_out_tokens, float* d_out_logprobs, int32_t bsz,
    int32_t vocab_size, int32_t history_stride, float temperature,
    int32_t top_k, float top_p, float rep_penalty, float freq_penalty,
    float pres_penalty, uint64_t rng_seed, es_stream_t stream)
{
    if (!logits || !d_out_tokens || vocab_size <= 0 ||
        !isfinite(temperature) || !isfinite(top_p) ||
        top_p < 0.0f || top_p > 1.0f || top_k < 0 || top_k > 256) {
        return ES_ERR_INVALID_ARG;
    }
    if (bsz <= 0) return ES_OK;

    es_status_t pen_st = es_apply_penalties_f32(
        logits, d_history, d_hist_lens, bsz, vocab_size, history_stride,
        rep_penalty, freq_penalty, pres_penalty, stream);
    if (pen_st != ES_OK) return pen_st;
    if (bsz <= ARGMAX_MAX_BSZ && vocab_size >= 4096) {
        dim3 grid1((unsigned)ARGMAX_GRID_X, (unsigned)bsz, 1u);
        if (temperature <= 0.0f || top_k == 1) {
            float inv_temp = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;
            es_internal_sample::launch_argmax_f32(
                logits, d_out_tokens, d_out_logprobs, bsz, vocab_size, inv_temp, (cudaStream_t)stream);
            return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
        }

        const float inv_temp = 1.0f / temperature;
        if (bsz == 1 && top_k > 1 && top_k <= 32) {
            es_internal_sample::launch_sample_topk32(
                logits, d_out_tokens, d_out_logprobs, vocab_size,
                inv_temp, top_k, top_p, rng_seed, (cudaStream_t)stream);
            return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
        }

        SampleTopKScratch* ws = get_sample_topk_scratch((cudaStream_t)stream);
        if (!ws) {
            es_internal_sample::launch_sample_top_k_p_fallback(
                logits, d_out_tokens, d_out_logprobs, bsz, vocab_size, temperature,
                top_k, top_p, rng_seed, (cudaStream_t)stream);
            return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
        }

        sample_stats_stage1_kernel<<<grid1, 256, 0, (cudaStream_t)stream>>>(
            logits, vocab_size, inv_temp, ws);

        if (top_k > 1 && top_k <= 256) {
            // Multi-CTA exact top-k (+ optional top-p): 3-pass 256-bin radix histogram + parallel collect.
            sample_stats_stage2_kernel<<<(unsigned)bsz, 256, 0, (cudaStream_t)stream>>>(
                d_out_tokens, d_out_logprobs, inv_temp, top_p, ws);
            for (int pass = 0; pass < 3; ++pass) {
                sample_hist_pass_kernel<false><<<grid1, 256, 0, (cudaStream_t)stream>>>(
                    logits, vocab_size, inv_temp, ws);
                sample_hist_step_kernel<false><<<(unsigned)bsz, 256, 0, (cudaStream_t)stream>>>(top_k, ws);
            }
            sample_topk_collect_kernel<<<grid1, 256, 0, (cudaStream_t)stream>>>(logits, vocab_size, ws);
            sample_topk_finalize_kernel<<<(unsigned)bsz, 256, 0, (cudaStream_t)stream>>>(
                logits, d_out_tokens, d_out_logprobs, vocab_size, inv_temp, top_k, top_p, rng_seed, ws);
        } else if (top_p <= 0.0f || top_p >= 1.0f) {
            // Pure temperature sampling: 2-stage multi-CTA without nucleus search.
            sample_pure_temp_stage2_kernel<<<(unsigned)bsz, 256, 0, (cudaStream_t)stream>>>(
                logits, d_out_tokens, d_out_logprobs, vocab_size, inv_temp, rng_seed, ws);
        } else {
            // Multi-CTA top-p nucleus sampling: 4-pass 256-bin histogram (exact 1-ULP on pass 3) + tie cutoff + CDF select.
            sample_stats_stage2_kernel<<<(unsigned)bsz, 256, 0, (cudaStream_t)stream>>>(
                d_out_tokens, d_out_logprobs, inv_temp, top_p, ws);
            for (int pass = 0; pass < 4; ++pass) {
                sample_hist_pass_kernel<true><<<grid1, 256, 0, (cudaStream_t)stream>>>(
                    logits, vocab_size, inv_temp, ws);
                sample_hist_step_kernel<true><<<(unsigned)bsz, 256, 0, (cudaStream_t)stream>>>(top_k, ws);
            }
            sample_top_p_cta_mass_kernel<<<grid1, 256, 0, (cudaStream_t)stream>>>(
                logits, vocab_size, inv_temp, ws);
            sample_top_p_tie_resolve_kernel<<<(unsigned)bsz, 256, 0, (cudaStream_t)stream>>>(
                logits, vocab_size, inv_temp, ws);
            sample_top_p_select_kernel<<<(unsigned)bsz, 256, 0, (cudaStream_t)stream>>>(
                logits, d_out_tokens, d_out_logprobs, vocab_size, inv_temp, rng_seed, ws);
        }
        return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }
    es_internal_sample::launch_sample_top_k_p_fallback(
        logits, d_out_tokens, d_out_logprobs, bsz, vocab_size, temperature,
        top_k, top_p, rng_seed, (cudaStream_t)stream);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_top_k_p_filter_f32(
    float* logits, int32_t vocab_size, int32_t rows,
    float temperature, int32_t top_k, float top_p, es_stream_t stream)
{
    if (!logits || vocab_size <= 0 || rows < 0 ||
        !(temperature > 0.0f) || !isfinite(temperature) ||
        !isfinite(top_p) || top_p < 0.0f || top_p > 1.0f ||
        top_k < 0 || top_k > 256) {
        return ES_ERR_INVALID_ARG;
    }
    const bool has_topk = (top_k > 0);
    const bool has_topp = (top_p > 0.0f && top_p < 1.0f);
    if (rows == 0 || (!has_topk && !has_topp)) {
        return ES_OK;
    }
    cudaStream_t cu_stream = (cudaStream_t)stream;
    const float inv_temp = 1.0f / temperature;

    if (rows <= ARGMAX_MAX_BSZ && vocab_size >= 4096) {
        SampleTopKScratch* ws = get_sample_topk_scratch(cu_stream);
        if (!ws) {
            es_internal_sample::launch_top_k_p_filter_fallback(
                logits, rows, vocab_size, inv_temp, top_k, top_p, cu_stream);
            return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
        }
        dim3 grid1((unsigned)ARGMAX_GRID_X, (unsigned)rows, 1u);
        sample_stats_stage1_kernel<<<grid1, 256, 0, cu_stream>>>(
            logits, vocab_size, inv_temp, ws);
        sample_stats_stage2_kernel<<<(unsigned)rows, 256, 0, cu_stream>>>(
            nullptr, nullptr, inv_temp, top_p, ws);
        if (top_k > 0 && top_k <= 256) {
            for (int pass = 0; pass < 3; ++pass) {
                sample_hist_pass_kernel<false><<<grid1, 256, 0, cu_stream>>>(
                    logits, vocab_size, inv_temp, ws);
                sample_hist_step_kernel<false><<<(unsigned)rows, 256, 0, cu_stream>>>(top_k, ws);
            }
            sample_topk_collect_kernel<<<grid1, 256, 0, cu_stream>>>(logits, vocab_size, ws);
            sample_topk_filter_resolve_kernel<<<(unsigned)rows, 256, 0, cu_stream>>>(
                logits, vocab_size, inv_temp, top_k, top_p, ws);
            sample_mask_all_minus_inf_kernel<<<grid1, 256, 0, cu_stream>>>(logits, vocab_size, ws);
            sample_scatter_kept_kernel<<<(unsigned)rows, 256, 0, cu_stream>>>(logits, vocab_size, ws);
        } else {
            for (int pass = 0; pass < 4; ++pass) {
                sample_hist_pass_kernel<true><<<grid1, 256, 0, cu_stream>>>(
                    logits, vocab_size, inv_temp, ws);
                sample_hist_step_kernel<true><<<(unsigned)rows, 256, 0, cu_stream>>>(top_k, ws);
            }
            sample_top_p_cta_mass_kernel<<<grid1, 256, 0, cu_stream>>>(
                logits, vocab_size, inv_temp, ws);
            sample_top_p_tie_resolve_kernel<<<(unsigned)rows, 256, 0, cu_stream>>>(
                logits, vocab_size, inv_temp, ws);
            sample_top_p_mask_kernel<<<grid1, 256, 0, cu_stream>>>(logits, vocab_size, ws);
        }
        return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    es_internal_sample::launch_top_k_p_filter_fallback(
        logits, rows, vocab_size, inv_temp, top_k, top_p, cu_stream);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
