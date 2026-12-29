// Scope: Fused QK-norm/RoPE/KV-append, SealKV MR4 shared-KV decode, boundary sweep, async shift, and graphs.
// Targets: es_qk_norm_rope_kv_append_v3, es_nvfp4_paged_attn_decode_mr*, es_async_attn_shift_prefill_f16.
// Invariants: MR4 NaN poison sweep, bounded splits, cross-phase graph replay, roofline, and sabotage RED arm.
#include "es_kernels/kv_attn.h"
#include "es_kernels/kv_cache.h"
#include "es_kernels/ops.h"
#include "test_common.cuh"
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" {
es_status_t es_sealkv_seal_page_kvarn(
    const void* sealkv_fp16, const int32_t* page_fp16_slot,
    void* k_nvfp4, void* k_scales_e4m3, void* k_mean_fp16, void* k_std_fp16,
    void* v_nvfp4, void* v_scales_e4m3,
    int32_t num_pages, int32_t page_size, int32_t num_kv_heads, int32_t head_dim,
    const int32_t* d_page_ids, es_stream_t stream);

es_status_t es_nvfp4_dequant_kv_layer_f16_kvarn(
    const void* k_nvfp4, const void* k_scales,
    const void* k_mean_fp16, const void* k_std_fp16,
    const void* v_nvfp4, const void* v_scales,
    const void* k_fp16_ring, const void* v_fp16_ring,
    const int32_t* d_block_table, const int32_t* d_page_fp16_slot,
    void* k_flat_f16, void* v_flat_f16,
    int32_t kv_len, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, int32_t tail_pages, es_stream_t stream);

es_status_t es_flash_attn_prefill_triangle_f16(
    const void* q_f16, const void* k_flat_f16, const void* v_flat_f16, void* out_f16,
    int32_t q_len, int32_t kv_len, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, float sm_scale, int32_t causal_offset,
    int32_t sink_tokens, int32_t window_tokens, int32_t last_full_tokens,
    es_stream_t stream);

es_status_t es_flash_attn_prefill_scored_f16(
    const void* q_f16, const void* k_flat_f16, const void* v_flat_f16, void* out_f16,
    int32_t q_len, int32_t kv_len, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, float sm_scale, int32_t causal_offset,
    float* d_block_scores, es_stream_t stream);

es_status_t es_uniprefill_select_and_compact_f32(
    const float* d_block_scores, float* streams_f32, int32_t* d_positions,
    int32_t* h_out_kept_rows, int32_t rows, int32_t hidden_dim, int32_t hc_mult,
    int32_t block_size, int32_t sink_blocks, int32_t tail_blocks,
    float keep_ratio, es_stream_t stream);

es_status_t es_kv_append_nvfp4_indexed(
    const void* k_new, const void* v_new, void* k_nvfp4,
    void* k_scales_e4m3, const void* k_mean_fp16, void* v_nvfp4,
    void* v_scales_e4m3, const EsGraphDesc* desc, const int32_t* d_positions,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size,
    es_stream_t stream);

int es_hydragen_shared_prefix_qsa_f16(
    const void* q_f16, const void* k_nvfp4, const void* k_scales, const void* k_mean,
    const void* v_nvfp4, const void* v_scales, const void* sealkv_fp16, const int32_t* page_fp16_slot,
    const int32_t* shared_page_ids, int n_shared_pages, int shared_len, int B, int num_q_heads,
    int num_kv_heads, int head_dim, int page_size, float scale,
    void* o_prefix_f16, float* lse_prefix_f32, es_stream_t stream);

int es_hydragen_merge_prefix_suffix_f16(
    const void* o_pfx_f16, const float* lse_pfx,
    const void* o_sfx_f16, const float* lse_sfx,
    void* o_out_f16, int B, int num_q_heads, int head_dim, es_stream_t stream);

int es_relaxkv_rerope_k_f16(
    const void* k_in_f16, void* k_out_f16,
    int num_tokens, int num_kv_heads, int head_dim, int rot_dim,
    int delta_pos, float rope_theta, float yarn_mscale, es_stream_t stream);

int es_specache_pack_k_2bit(
    const void* k_page_mean_f16, uint8_t* out_codes_2bit, void* out_scale_zero_f16,
    int num_pages, int num_kv_heads, int head_dim, es_stream_t stream);

int es_specache_score_pages_2bit(
    const void* q_f16, const uint8_t* codes_2bit, const void* scale_zero_f16,
    float* out_scores_f32, int num_pages, int num_q_heads, int num_kv_heads,
    int head_dim, es_stream_t stream);

int es_pillar_accumulate_scores_f16(
    const float* verify_page_scores, float* ema_page_scores,
    int num_pages, float ema_decay, es_stream_t stream);

int es_pillar_select_topk_pages(
    const float* ema_page_scores, int32_t* out_page_indices,
    int num_pages, int top_k, int sink_pages, int recent_pages, es_stream_t stream);
}

namespace {

static float host_e2m1_lut(uint8_t nib) {
    static constexpr float LUT[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = LUT[nib & 7u];
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float ref_e2m1_lut(uint8_t nib) {
    constexpr float LUT[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = LUT[nib & 7u];
    return (nib & 8u) ? -v : v;
}

__global__ void ref_paged_attn_decode_f32_kernel(
    const half* __restrict__ q,
    const uint8_t* __restrict__ k_nvfp4,
    const __nv_fp8_e4m3* __restrict__ k_scales,
    const half* __restrict__ k_mean,
    const uint8_t* __restrict__ v_nvfp4,
    const __nv_fp8_e4m3* __restrict__ v_scales,
    const half* __restrict__ sealkv_fp16,
    const int32_t* __restrict__ page_fp16_slot,
    const int32_t* __restrict__ block_table,
    float* __restrict__ out_f32,
    int32_t seq_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale)
{
    const int qh = (int)blockIdx.x;
    const int d = (int)threadIdx.x;
    if (qh >= num_q_heads || d >= head_dim) return;
    const int kvh = qh / (num_q_heads / num_kv_heads);

    __shared__ float sh_dot[256];
    const float qv = __half2float(q[(size_t)qh * head_dim + d]);
    const int64_t slot_plane = (int64_t)page_size * num_kv_heads * head_dim;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    for (int pos = 0; pos < seq_len; ++pos) {
        int pg = pos / page_size;
        int off = pos % page_size;
        int phys = block_table[pg];
        int slot = page_fp16_slot[phys];

        float kv = 0.0f, vv = 0.0f;
        if (slot >= 0) {
            int64_t base = (int64_t)slot * 2 * slot_plane +
                           ((int64_t)off * num_kv_heads + kvh) * head_dim + d;
            kv = __half2float(sealkv_fp16[base]);
            vv = __half2float(sealkv_fp16[base + slot_plane]);
        } else {
            int64_t sc_off = ((int64_t)phys * page_size + off) * (num_kv_heads * (head_dim / 16)) +
                             kvh * (head_dim / 16) + (d >> 4);
            int64_t pk_off = ((int64_t)phys * page_size + off) * (num_kv_heads * (head_dim / 2)) +
                             kvh * (head_dim / 2) + (d >> 1);
            uint8_t kb = k_nvfp4[pk_off];
            uint8_t vb = v_nvfp4[pk_off];
            uint8_t kn = (d & 1) ? (kb >> 4) : (kb & 0xFu);
            uint8_t vn = (d & 1) ? (vb >> 4) : (vb & 0xFu);
            float ks = (float)k_scales[sc_off];
            float vs = (float)v_scales[sc_off];
            float km = __half2float(k_mean[((int64_t)phys * num_kv_heads + kvh) * head_dim + d]);
            kv = ref_e2m1_lut(kn) * ks + km;
            vv = ref_e2m1_lut(vn) * vs;
        }

        sh_dot[d] = qv * kv;
        __syncthreads();
        for (int stride = head_dim >> 1; stride > 0; stride >>= 1) {
            if (d < stride) sh_dot[d] += sh_dot[d + stride];
            __syncthreads();
        }
        float score = sh_dot[0] * sm_scale;
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float w = expf(score - m_new);
        l_sum = l_sum * alpha + w;
        o_acc = o_acc * alpha + w * vv;
        m_max = m_new;
        __syncthreads();
    }
    out_f32[(size_t)qh * head_dim + d] = o_acc / l_sum;
}

static void run_sealkv_decode_mr_shared_kv_r4(const TestArgs& args, int& fails) {
    const int32_t rows = 4;
    const int32_t page_size = 16;
    const int32_t num_q_heads = 16;
    const int32_t num_kv_heads = 4;
    const int32_t g_ratio = num_q_heads / num_kv_heads;
    const int32_t hd_list[2] = {128, 256};

    float worst_abs = 0.0f;
    float worst_rel = 0.0f;
    float us_mr4_hd128 = 0.0f;
    float speedup_hd128 = 0.0f;
    float us_rows_short_hd256 = 0.0f;
    bool all_ok = true;

    for (int hi = 0; hi < 2; ++hi) {
        const int32_t head_dim = hd_list[hi];
        const int32_t acc_total_kv = 256;
        const int32_t acc_base_kv = acc_total_kv - rows;
        const int32_t phys_pages = acc_total_kv / page_size;  // 16 pages
        const int64_t slot_plane = (int64_t)page_size * num_kv_heads * head_dim;
        const float sm_scale = 1.0f / std::sqrt((float)head_dim);

        Xorshift32 rng(0x4400u + (uint32_t)head_dim);
        std::vector<half> h_q((size_t)rows * num_q_heads * head_dim);
        std::vector<half> h_fp16((size_t)phys_pages * 2 * (size_t)slot_plane);
        fill_rand_f16(h_q, rng, -0.45f, 0.45f);
        fill_rand_f16(h_fp16, rng, -0.45f, 0.45f);

        std::vector<int32_t> h_seal_slots(phys_pages), h_seal_ids(phys_pages);
        for (int p = 0; p < phys_pages; ++p) { h_seal_slots[p] = p; h_seal_ids[p] = p; }
        std::vector<int32_t> h_live_slots(phys_pages, -1);
        h_live_slots[phys_pages - 1] = phys_pages - 1;  // last page open-tail FP16

        const int32_t max_bench_kv = 4096;
        const int32_t max_bench_pages = (max_bench_kv + page_size - 1) / page_size;
        std::vector<int32_t> h_bt((size_t)max_bench_pages);
        for (int p = 0; p < max_bench_pages; ++p) h_bt[p] = p % phys_pages;

        const size_t nv_bytes = (size_t)phys_pages * page_size * num_kv_heads * (head_dim / 2);
        const size_t sc_bytes = (size_t)phys_pages * page_size * num_kv_heads * (head_dim / 16);
        const size_t km_elems = (size_t)phys_pages * num_kv_heads * head_dim;

        half *d_q = nullptr, *d_fp16 = nullptr, *d_kmean = nullptr, *d_out_shared = nullptr, *d_out_rows = nullptr;
        uint8_t *d_knv = nullptr, *d_vnv = nullptr;
        __nv_fp8_e4m3 *d_ksc = nullptr, *d_vsc = nullptr;
        int32_t *d_pslot = nullptr, *d_pids = nullptr, *d_bt = nullptr, *d_rids = nullptr;
        int32_t *d_seq_mr = nullptr;

        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_fp16, h_fp16.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_kmean, km_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_knv, nv_bytes));
        CUDA_CHECK(cudaMalloc(&d_vnv, nv_bytes));
        CUDA_CHECK(cudaMalloc(&d_ksc, sc_bytes));
        CUDA_CHECK(cudaMalloc(&d_vsc, sc_bytes));
        CUDA_CHECK(cudaMalloc(&d_pslot, (size_t)phys_pages * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pids, (size_t)phys_pages * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_bt, (size_t)max_bench_pages * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_rids, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_seq_mr, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_out_shared, h_q.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out_rows, h_q.size() * sizeof(half)));

        int32_t h_r0 = 0;
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_fp16, h_fp16.data(), h_fp16.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pslot, h_seal_slots.data(), (size_t)phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pids, h_seal_ids.data(), (size_t)phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), (size_t)max_bench_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rids, &h_r0, sizeof(int32_t), cudaMemcpyHostToDevice));

        ES_CHECK(es_sealkv_seal_page(d_fp16, d_pslot, d_knv, d_ksc, d_kmean, d_vnv, d_vsc,
                                     phys_pages, page_size, num_kv_heads, head_dim, d_pids, nullptr));
        CUDA_CHECK(cudaMemcpy(d_pslot, h_live_slots.data(), (size_t)phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());

        // Accuracy check at acc_total_kv=256 against exact CPU FP32 reference for both shared-KV and rows-grid paths.
        CUDA_CHECK(cudaMemcpy(d_seq_mr, &acc_base_kv, sizeof(int32_t), cudaMemcpyHostToDevice));
        EsGraphDesc desc_acc = {};
        desc_acc.active_rows = 1;
        desc_acc.bucket_rows = 1;
        desc_acc.max_seq_pages = phys_pages;
        desc_acc.extra_tokens = rows;
        desc_acc.d_cache_seqlens = d_seq_mr;
        desc_acc.d_block_table = d_bt;
        desc_acc.d_row_ids = d_rids;

        ES_CHECK(es_nvfp4_paged_attn_decode_mr_ex(
            d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc_acc, d_out_shared,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr, 0, rows, 1, nullptr));
        ES_CHECK(es_nvfp4_paged_attn_decode_mr_ex(
            d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc_acc, d_out_rows,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr, 0, rows, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint8_t> h_knv(nv_bytes), h_vnv(nv_bytes);
        std::vector<__nv_fp8_e4m3> h_ksc(sc_bytes), h_vsc(sc_bytes);
        std::vector<half> h_kmean(km_elems), h_out_shared(h_q.size()), h_out_rows(h_q.size());
        CUDA_CHECK(cudaMemcpy(h_knv.data(), d_knv, nv_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_vnv.data(), d_vnv, nv_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ksc.data(), d_ksc, sc_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_vsc.data(), d_vsc, sc_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_kmean.data(), d_kmean, km_elems * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out_shared.data(), d_out_shared, h_out_shared.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out_rows.data(), d_out_rows, h_out_rows.size() * sizeof(half), cudaMemcpyDeviceToHost));

        // Pre-dequantize all acc_total_kv K and V tokens on CPU for fast exact reference.
        std::vector<float> cpu_k((size_t)acc_total_kv * num_kv_heads * head_dim);
        std::vector<float> cpu_v((size_t)acc_total_kv * num_kv_heads * head_dim);
        for (int pos = 0; pos < acc_total_kv; ++pos) {
            int pg = pos / page_size;
            int off = pos % page_size;
            int phys = h_bt[pg];
            int slot = h_live_slots[phys];
            for (int kvh = 0; kvh < num_kv_heads; ++kvh) {
                for (int d = 0; d < head_dim; ++d) {
                    size_t dst_i = ((size_t)pos * num_kv_heads + kvh) * head_dim + d;
                    if (slot >= 0) {
                        int64_t base = (int64_t)slot * 2 * slot_plane +
                                       ((int64_t)off * num_kv_heads + kvh) * head_dim + d;
                        cpu_k[dst_i] = f16_to_f32(h_fp16[(size_t)base]);
                        cpu_v[dst_i] = f16_to_f32(h_fp16[(size_t)(base + slot_plane)]);
                    } else {
                        int64_t sc_off = ((int64_t)phys * page_size + off) * (num_kv_heads * (head_dim / 16)) +
                                         kvh * (head_dim / 16) + (d >> 4);
                        int64_t pk_off = ((int64_t)phys * page_size + off) * (num_kv_heads * (head_dim / 2)) +
                                         kvh * (head_dim / 2) + (d >> 1);
                        uint8_t kb = h_knv[(size_t)pk_off];
                        uint8_t vb = h_vnv[(size_t)pk_off];
                        uint8_t kn = (d & 1) ? (kb >> 4) : (kb & 0xFu);
                        uint8_t vn = (d & 1) ? (vb >> 4) : (vb & 0xFu);
                        float ks = (float)h_ksc[(size_t)sc_off];
                        float vs = (float)h_vsc[(size_t)sc_off];
                        float km = f16_to_f32(h_kmean[((size_t)phys * num_kv_heads + kvh) * head_dim + d]);
                        cpu_k[dst_i] = host_e2m1_lut(kn) * ks + km;
                        cpu_v[dst_i] = host_e2m1_lut(vn) * vs;
                    }
                }
            }
        }

        std::vector<float> cpu_ref(h_q.size(), 0.0f);
        for (int r = 0; r < rows; ++r) {
            int r_len = acc_base_kv + r + 1;
            for (int qh = 0; qh < num_q_heads; ++qh) {
                int kvh = qh / g_ratio;
                const half* q_ptr = h_q.data() + ((size_t)r * num_q_heads + qh) * head_dim;
                float m_max = -1e30f;
                float l_sum = 0.0f;
                std::vector<float> o_acc((size_t)head_dim, 0.0f);
                for (int pos = 0; pos < r_len; ++pos) {
                    const float* kp = cpu_k.data() + ((size_t)pos * num_kv_heads + kvh) * head_dim;
                    const float* vp = cpu_v.data() + ((size_t)pos * num_kv_heads + kvh) * head_dim;
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; ++d) dot = std::fma(f16_to_f32(q_ptr[d]), kp[d], dot);
                    float score = dot * sm_scale;
                    float m_new = std::max(m_max, score);
                    float alpha = std::exp(m_max - m_new);
                    float w = std::exp(score - m_new);
                    l_sum = l_sum * alpha + w;
                    for (int d = 0; d < head_dim; ++d) o_acc[d] = o_acc[d] * alpha + w * vp[d];
                    m_max = m_new;
                }
                float* dst = cpu_ref.data() + ((size_t)r * num_q_heads + qh) * head_dim;
                for (int d = 0; d < head_dim; ++d) dst[d] = o_acc[d] / l_sum;
            }
        }

        ErrStats err_sh = compute_err_f16(h_out_shared.data(), cpu_ref.data(), h_out_shared.size());
        ErrStats err_rg = compute_err_f16(h_out_rows.data(), cpu_ref.data(), h_out_rows.size());
        float case_abs = std::max(err_sh.max_abs, err_rg.max_abs);
        float case_rel = std::max(err_sh.rel_l2, err_rg.rel_l2);
        worst_abs = std::max(worst_abs, case_abs);
        worst_rel = std::max(worst_rel, case_rel);
        if (case_abs > 1.0e-2f) all_ok = false;

        // Direct apples-to-apples benchmark: shared-KV (prefer_shared_kv=1) vs rows-grid (prefer_shared_kv=0)
        // at both short L2-resident (seq=256) and long HBM-bound (seq=4096) contexts.
        const int32_t bench_seqs[2] = {256, 4096};
        CudaTimer timer;
        for (int si = 0; si < 2; ++si) {
            const int32_t bench_total_kv = bench_seqs[si];
            const int32_t bench_pages = (bench_total_kv + page_size - 1) / page_size;
            const int32_t bench_base_kv = bench_total_kv - rows;
            CUDA_CHECK(cudaMemcpy(d_seq_mr, &bench_base_kv, sizeof(int32_t), cudaMemcpyHostToDevice));
            EsGraphDesc desc_mr = {};
            desc_mr.active_rows = 1;
            desc_mr.bucket_rows = 1;
            desc_mr.max_seq_pages = bench_pages;
            desc_mr.extra_tokens = rows;
            desc_mr.d_cache_seqlens = d_seq_mr;
            desc_mr.d_block_table = d_bt;
            desc_mr.d_row_ids = d_rids;

            float us_shared = timer.measure_us([&]() {
                ES_CHECK(es_nvfp4_paged_attn_decode_mr_ex(
                    d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc_mr, d_out_shared,
                    num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr, 0, rows, 1, nullptr));
            }, args.warmup, args.iters);

            float us_rows = timer.measure_us([&]() {
                ES_CHECK(es_nvfp4_paged_attn_decode_mr_ex(
                    d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc_mr, d_out_rows,
                    num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr, 0, rows, 0, nullptr));
            }, args.warmup, args.iters);

            float ratio = (us_shared > 1e-6f) ? (us_rows / us_shared) : 0.0f;
            if (head_dim == 128 && bench_total_kv == 4096) {
                us_mr4_hd128 = us_shared;
                speedup_hd128 = ratio;
            }
            if (head_dim == 256 && bench_total_kv == 256) {
                us_rows_short_hd256 = us_rows;
            }
            std::printf("  [sealkv_mr4 hd=%d seq=%d] max_abs=%.5f rel_l2=%.5f | shared_kv=%.2f us vs rows_grid=%.2f us (ratio=%.2fx)\n",
                        head_dim, bench_total_kv, case_abs, case_rel, us_shared, us_rows, ratio);
        }

        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_fp16));
        CUDA_CHECK(cudaFree(d_kmean));
        CUDA_CHECK(cudaFree(d_knv)); CUDA_CHECK(cudaFree(d_vnv));
        CUDA_CHECK(cudaFree(d_ksc)); CUDA_CHECK(cudaFree(d_vsc));
        CUDA_CHECK(cudaFree(d_pslot)); CUDA_CHECK(cudaFree(d_pids));
        CUDA_CHECK(cudaFree(d_bt)); CUDA_CHECK(cudaFree(d_rids));
        CUDA_CHECK(cudaFree(d_seq_mr));
        CUDA_CHECK(cudaFree(d_out_shared)); CUDA_CHECK(cudaFree(d_out_rows));
    }

    report_case("sealkv_decode_mr_shared_kv_r4", all_ok, worst_abs, worst_rel, us_mr4_hd128, 0.0, 0.0, fails);
    if (args.bench) {
        std::printf("BENCH sealkv_mr4_shared_speedup %.3f\n", (double)speedup_hd128);
        std::printf("BENCH sealkv_mr4_short_us %.3f\n", (double)us_rows_short_hd256);
        std::printf("BENCH sealkv_mr4_long_speedup %.3f\n", (double)speedup_hd128);
    }
}

static void run_sealkv_mr4_boundary_sweep_and_nan_poison(int& fails) {
    const int32_t rows = 4;
    const int32_t page_size = 256;
    const int32_t head_dim = 128;
    const int32_t num_q_heads = 16;
    const int32_t num_kv_heads = 4;
    const int32_t g_ratio = num_q_heads / num_kv_heads;
    const float sm_scale = 1.0f / std::sqrt((float)head_dim);

    const int32_t sweep_seqlens[] = {1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257, 513};
    const int32_t num_sweep = (int32_t)(sizeof(sweep_seqlens) / sizeof(sweep_seqlens[0]));
    const int32_t max_total_kv = 513 + rows - 1;
    const int32_t phys_pages = (max_total_kv + page_size - 1) / page_size;
    const int64_t slot_plane = (int64_t)page_size * num_kv_heads * head_dim;

    Xorshift32 rng(0xB00Du);
    std::vector<half> h_q((size_t)rows * num_q_heads * head_dim);
    std::vector<half> h_fp16((size_t)phys_pages * 2 * (size_t)slot_plane);
    fill_rand_f16(h_q, rng, -0.45f, 0.45f);
    fill_rand_f16(h_fp16, rng, -0.45f, 0.45f);

    // Add per-channel DC bias to K so sealed k_mean is strictly non-zero.
    for (int32_t p = 0; p < phys_pages; ++p) {
        int64_t page_base = (int64_t)p * 2 * slot_plane;
        for (int32_t off = 0; off < page_size; ++off) {
            for (int32_t kvh = 0; kvh < num_kv_heads; ++kvh) {
                for (int32_t d = 0; d < head_dim; ++d) {
                    size_t idx = (size_t)(page_base + ((int64_t)off * num_kv_heads + kvh) * head_dim + d);
                    float bias = ((d & 1) == 0) ? 0.35f : -0.25f;
                    h_fp16[idx] = f32_to_f16(f16_to_f32(h_fp16[idx]) + bias);
                }
            }
        }
    }

    std::vector<int32_t> h_seal_slots(phys_pages), h_seal_ids(phys_pages), h_bt(phys_pages);
    for (int32_t p = 0; p < phys_pages; ++p) {
        h_seal_slots[p] = p;
        h_seal_ids[p] = p;
        h_bt[p] = p;
    }
    // Mixed cache: page 0 = NVFP4 (with non-zero k_mean), page 1 = FP16 SealKV, page 2 = NVFP4.
    std::vector<int32_t> h_live_slots(phys_pages, -1);
    if (phys_pages > 1) h_live_slots[1] = 1;

    const size_t nv_bytes = (size_t)phys_pages * page_size * num_kv_heads * (head_dim / 2);
    const size_t sc_bytes = (size_t)phys_pages * page_size * num_kv_heads * (head_dim / 16);
    const size_t km_elems = (size_t)phys_pages * num_kv_heads * head_dim;

    half *d_q = nullptr, *d_fp16 = nullptr, *d_kmean = nullptr, *d_out_shared = nullptr, *d_out_rows = nullptr;
    uint8_t *d_knv = nullptr, *d_vnv = nullptr;
    __nv_fp8_e4m3 *d_ksc = nullptr, *d_vsc = nullptr;
    int32_t *d_pslot = nullptr, *d_pids = nullptr, *d_bt = nullptr, *d_rids = nullptr, *d_seq_mr = nullptr;

    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_fp16, h_fp16.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kmean, km_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_knv, nv_bytes));
    CUDA_CHECK(cudaMalloc(&d_vnv, nv_bytes));
    CUDA_CHECK(cudaMalloc(&d_ksc, sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_vsc, sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_pslot, (size_t)phys_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pids, (size_t)phys_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_bt, (size_t)phys_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rids, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seq_mr, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_shared, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out_rows, h_q.size() * sizeof(half)));

    int32_t h_r0 = 0;
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fp16, h_fp16.data(), h_fp16.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_seal_slots.data(), (size_t)phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pids, h_seal_ids.data(), (size_t)phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), (size_t)phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rids, &h_r0, sizeof(int32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_sealkv_seal_page(d_fp16, d_pslot, d_knv, d_ksc, d_kmean, d_vnv, d_vsc,
                                 phys_pages, page_size, num_kv_heads, head_dim, d_pids, nullptr));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_live_slots.data(), (size_t)phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_knv(nv_bytes), h_vnv(nv_bytes);
    std::vector<__nv_fp8_e4m3> h_ksc(sc_bytes), h_vsc(sc_bytes);
    std::vector<half> h_kmean(km_elems);
    CUDA_CHECK(cudaMemcpy(h_knv.data(), d_knv, nv_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vnv.data(), d_vnv, nv_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ksc.data(), d_ksc, sc_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vsc.data(), d_vsc, sc_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_kmean.data(), d_kmean, km_elems * sizeof(half), cudaMemcpyDeviceToHost));

    float kmean_max_abs = 0.0f;
    for (size_t i = 0; i < km_elems; ++i) {
        kmean_max_abs = std::max(kmean_max_abs, std::fabs(f16_to_f32(h_kmean[i])));
    }

    // Pre-dequantize all max_total_kv K/V tokens for exact CPU FP32 reference.
    std::vector<float> cpu_k((size_t)max_total_kv * num_kv_heads * head_dim);
    std::vector<float> cpu_v((size_t)max_total_kv * num_kv_heads * head_dim);
    for (int32_t pos = 0; pos < max_total_kv; ++pos) {
        int32_t pg = pos / page_size;
        int32_t off = pos % page_size;
        int32_t phys = h_bt[pg];
        int32_t slot = h_live_slots[phys];
        for (int32_t kvh = 0; kvh < num_kv_heads; ++kvh) {
            for (int32_t d = 0; d < head_dim; ++d) {
                size_t dst_i = ((size_t)pos * num_kv_heads + kvh) * head_dim + d;
                if (slot >= 0) {
                    int64_t base = (int64_t)slot * 2 * slot_plane +
                                   ((int64_t)off * num_kv_heads + kvh) * head_dim + d;
                    cpu_k[dst_i] = f16_to_f32(h_fp16[(size_t)base]);
                    cpu_v[dst_i] = f16_to_f32(h_fp16[(size_t)(base + slot_plane)]);
                } else {
                    int64_t sc_off = ((int64_t)phys * page_size + off) * (num_kv_heads * (head_dim / 16)) +
                                     kvh * (head_dim / 16) + (d >> 4);
                    int64_t pk_off = ((int64_t)phys * page_size + off) * (num_kv_heads * (head_dim / 2)) +
                                     kvh * (head_dim / 2) + (d >> 1);
                    uint8_t kb = h_knv[(size_t)pk_off];
                    uint8_t vb = h_vnv[(size_t)pk_off];
                    uint8_t kn = (d & 1) ? (kb >> 4) : (kb & 0xFu);
                    uint8_t vn = (d & 1) ? (vb >> 4) : (vb & 0xFu);
                    float ks = (float)h_ksc[(size_t)sc_off];
                    float vs = (float)h_vsc[(size_t)sc_off];
                    float km = f16_to_f32(h_kmean[((size_t)phys * num_kv_heads + kvh) * head_dim + d]);
                    cpu_k[dst_i] = host_e2m1_lut(kn) * ks + km;
                    cpu_v[dst_i] = host_e2m1_lut(vn) * vs;
                }
            }
        }
    }

    std::vector<uint16_t> h_nan_poison(h_q.size(), 0x7E00u);
    std::vector<half> h_out_shared(h_q.size()), h_out_rows(h_q.size());
    std::vector<float> cpu_ref(h_q.size(), 0.0f);

    float worst_abs = 0.0f;
    float worst_rel = 0.0f;
    int total_nonfinite = 0;
    bool sweep_ok = (kmean_max_abs > 0.1f);

    for (int32_t si = 0; si < num_sweep; ++si) {
        const int32_t seqlen = sweep_seqlens[si];
        const int32_t base_kv = seqlen - 1;
        const int32_t total_kv = base_kv + rows;
        const int32_t active_pages = (total_kv + page_size - 1) / page_size;
        CUDA_CHECK(cudaMemcpy(d_seq_mr, &base_kv, sizeof(int32_t), cudaMemcpyHostToDevice));

        EsGraphDesc desc = {};
        desc.active_rows = 1;
        desc.bucket_rows = 1;
        desc.max_seq_pages = active_pages;
        desc.extra_tokens = rows;
        desc.d_cache_seqlens = d_seq_mr;
        desc.d_block_table = d_bt;
        desc.d_row_ids = d_rids;

        CUDA_CHECK(cudaMemcpy(d_out_shared, h_nan_poison.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_nvfp4_paged_attn_decode_mr_ex(
            d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc, d_out_shared,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr, 0, rows, 1, nullptr));

        CUDA_CHECK(cudaMemcpy(d_out_rows, h_nan_poison.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
        ES_CHECK(es_nvfp4_paged_attn_decode_mr_ex(
            d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc, d_out_rows,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr, 0, rows, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(h_out_shared.data(), d_out_shared, h_out_shared.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out_rows.data(), d_out_rows, h_out_rows.size() * sizeof(half), cudaMemcpyDeviceToHost));

        for (int32_t r = 0; r < rows; ++r) {
            int32_t r_len = base_kv + r + 1;
            for (int32_t qh = 0; qh < num_q_heads; ++qh) {
                int32_t kvh = qh / g_ratio;
                const half* q_ptr = h_q.data() + ((size_t)r * num_q_heads + qh) * head_dim;
                float m_max = -1e30f;
                float l_sum = 0.0f;
                std::vector<float> o_acc((size_t)head_dim, 0.0f);
                for (int32_t pos = 0; pos < r_len; ++pos) {
                    const float* kp = cpu_k.data() + ((size_t)pos * num_kv_heads + kvh) * head_dim;
                    const float* vp = cpu_v.data() + ((size_t)pos * num_kv_heads + kvh) * head_dim;
                    float dot = 0.0f;
                    for (int32_t d = 0; d < head_dim; ++d) dot = std::fma(f16_to_f32(q_ptr[d]), kp[d], dot);
                    float score = dot * sm_scale;
                    float m_new = std::max(m_max, score);
                    float alpha = std::exp(m_max - m_new);
                    float w = std::exp(score - m_new);
                    l_sum = l_sum * alpha + w;
                    for (int32_t d = 0; d < head_dim; ++d) o_acc[d] = o_acc[d] * alpha + w * vp[d];
                    m_max = m_new;
                }
                float* dst = cpu_ref.data() + ((size_t)r * num_q_heads + qh) * head_dim;
                for (int32_t d = 0; d < head_dim; ++d) dst[d] = o_acc[d] / l_sum;
            }
        }

        int case_nonfinite = 0;
        for (size_t i = 0; i < h_out_shared.size(); ++i) {
            if (!std::isfinite(f16_to_f32(h_out_shared[i]))) ++case_nonfinite;
            if (!std::isfinite(f16_to_f32(h_out_rows[i]))) ++case_nonfinite;
        }
        total_nonfinite += case_nonfinite;

        ErrStats err_sh = compute_err_f16(h_out_shared.data(), cpu_ref.data(), h_out_shared.size());
        ErrStats err_rg = compute_err_f16(h_out_rows.data(), cpu_ref.data(), h_out_rows.size());
        float case_abs = std::max(err_sh.max_abs, err_rg.max_abs);
        float case_rel = std::max(err_sh.rel_l2, err_rg.rel_l2);
        worst_abs = std::max(worst_abs, case_abs);
        worst_rel = std::max(worst_rel, case_rel);
        if (case_nonfinite != 0 || err_sh.max_abs > 2.0e-2f || err_rg.max_abs > 2.0e-2f) {
            sweep_ok = false;
            std::printf("  [sealkv_mr4_boundary FAIL seq=%d] nonfinite=%d shared_abs=%.5f rows_abs=%.5f\n",
                        seqlen, case_nonfinite, err_sh.max_abs, err_rg.max_abs);
        }
    }

    // 10-run consecutive bit-exact determinism at seqlen=513 for both prefer_shared_kv=1 and 0.
    bool det_ok = true;
    {
        const int32_t det_seqlen = 513;
        const int32_t base_kv = det_seqlen - 1;
        const int32_t total_kv = base_kv + rows;
        const int32_t active_pages = (total_kv + page_size - 1) / page_size;
        CUDA_CHECK(cudaMemcpy(d_seq_mr, &base_kv, sizeof(int32_t), cudaMemcpyHostToDevice));

        EsGraphDesc desc = {};
        desc.active_rows = 1;
        desc.bucket_rows = 1;
        desc.max_seq_pages = active_pages;
        desc.extra_tokens = rows;
        desc.d_cache_seqlens = d_seq_mr;
        desc.d_block_table = d_bt;
        desc.d_row_ids = d_rids;

        std::vector<half> h_det_ref(h_q.size()), h_det_cur(h_q.size());
        for (int mode_idx = 0; mode_idx < 2; ++mode_idx) {
            const int32_t prefer_shared = (mode_idx == 0) ? 1 : 0;
            for (int rep = 0; rep < 10; ++rep) {
                CUDA_CHECK(cudaMemcpy(d_out_shared, h_nan_poison.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
                ES_CHECK(es_nvfp4_paged_attn_decode_mr_ex(
                    d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc, d_out_shared,
                    num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr, 0, rows, prefer_shared, nullptr));
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(h_det_cur.data(), d_out_shared, h_det_cur.size() * sizeof(half), cudaMemcpyDeviceToHost));
                if (rep == 0) {
                    h_det_ref = h_det_cur;
                } else if (std::memcmp(h_det_ref.data(), h_det_cur.data(), h_det_ref.size() * sizeof(half)) != 0) {
                    det_ok = false;
                    std::printf("  [sealkv_mr4_boundary FAIL det] prefer_shared_kv=%d rep=%d bit mismatch\n",
                                prefer_shared, rep);
                }
            }
        }
    }

    std::printf("  [sealkv_mr4_boundary 14 seqlens + 10x det@513] worst_abs=%.5f worst_rel=%.5f nonfinite=%d kmean_max=%.3f det=%s\n",
                worst_abs, worst_rel, total_nonfinite, kmean_max_abs, det_ok ? "BIT_EXACT" : "DIFF");
    report_case("sealkv_mr4_boundary_sweep_and_nan_poison", sweep_ok && det_ok,
                worst_abs, worst_rel, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_fp16));
    CUDA_CHECK(cudaFree(d_kmean));
    CUDA_CHECK(cudaFree(d_knv)); CUDA_CHECK(cudaFree(d_vnv));
    CUDA_CHECK(cudaFree(d_ksc)); CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_pslot)); CUDA_CHECK(cudaFree(d_pids));
    CUDA_CHECK(cudaFree(d_bt)); CUDA_CHECK(cudaFree(d_rids));
    CUDA_CHECK(cudaFree(d_seq_mr));
    CUDA_CHECK(cudaFree(d_out_shared)); CUDA_CHECK(cudaFree(d_out_rows));
}

static void run_sealkv_bounded_splits_async_overlap(const TestArgs& args, int& fails) {
    es_set_sealkv_max_splits(8);

    Xorshift32 rng(0x5B17u);
    const int32_t seq_len = 1024;
    const int32_t page_size = 16;
    const int32_t num_q_heads = 16;
    const int32_t num_kv_heads = 4;
    const int32_t head_dim = 128;
    const int32_t num_pages = seq_len / page_size;
    const int32_t phys_pages = 16;
    const int64_t slot_plane = (int64_t)page_size * num_kv_heads * head_dim;
    const float sm_scale = 1.0f / std::sqrt((float)head_dim);

    std::vector<half> h_q((size_t)num_q_heads * head_dim);
    std::vector<half> h_fp16((size_t)phys_pages * 2 * (size_t)slot_plane);
    fill_rand_f16(h_q, rng, -0.5f, 0.5f);
    fill_rand_f16(h_fp16, rng, -0.5f, 0.5f);

    std::vector<int32_t> h_seal_slots(phys_pages), h_seal_ids(phys_pages), h_live_slots(phys_pages, -1);
    for (int p = 0; p < phys_pages; ++p) { h_seal_slots[p] = p; h_seal_ids[p] = p; }
    h_live_slots[phys_pages - 1] = phys_pages - 1;
    std::vector<int32_t> h_bt((size_t)num_pages);
    for (int p = 0; p < num_pages; ++p) h_bt[p] = p % phys_pages;

    const size_t nv_bytes = (size_t)phys_pages * page_size * num_kv_heads * (head_dim / 2);
    const size_t sc_bytes = (size_t)phys_pages * page_size * num_kv_heads * (head_dim / 16);
    const size_t km_elems = (size_t)phys_pages * num_kv_heads * head_dim;

    half *d_q = nullptr, *d_fp16 = nullptr, *d_kmean = nullptr, *d_out = nullptr;
    float* d_ref = nullptr;
    uint8_t *d_knv = nullptr, *d_vnv = nullptr;
    __nv_fp8_e4m3 *d_ksc = nullptr, *d_vsc = nullptr;
    int32_t *d_pslot = nullptr, *d_pids = nullptr, *d_seqlens = nullptr, *d_bt = nullptr, *d_rids = nullptr;

    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_fp16, h_fp16.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kmean, km_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_knv, nv_bytes));
    CUDA_CHECK(cudaMalloc(&d_vnv, nv_bytes));
    CUDA_CHECK(cudaMalloc(&d_ksc, sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_vsc, sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_pslot, (size_t)phys_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pids, (size_t)phys_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seqlens, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_bt, (size_t)num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rids, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ref, h_q.size() * sizeof(float)));

    // PHOTON concurrent stream buffers
    const int32_t ph_chunks = 16;
    const int32_t ph_chunk_sz = 16;
    const size_t ph_fine_elems = (size_t)(ph_chunks * ph_chunk_sz) * num_kv_heads * head_dim;
    const size_t ph_coarse_elems = (size_t)ph_chunks * num_kv_heads * head_dim;
    std::vector<half> h_kf(ph_fine_elems), h_vf(ph_fine_elems);
    fill_rand_f16(h_kf, rng, -0.4f, 0.4f);
    fill_rand_f16(h_vf, rng, -0.4f, 0.4f);
    half *d_kf = nullptr, *d_vf = nullptr, *d_kc = nullptr, *d_vc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_kf, ph_fine_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_vf, ph_fine_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kc, ph_coarse_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_vc, ph_coarse_elems * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_kf, h_kf.data(), ph_fine_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vf, h_vf.data(), ph_fine_elems * sizeof(half), cudaMemcpyHostToDevice));

    int32_t h_r0 = 0;
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fp16, h_fp16.data(), h_fp16.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_seal_slots.data(), (size_t)phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pids, h_seal_ids.data(), (size_t)phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seqlens, &seq_len, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), (size_t)num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rids, &h_r0, sizeof(int32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_sealkv_seal_page(d_fp16, d_pslot, d_knv, d_ksc, d_kmean, d_vnv, d_vsc,
                                 phys_pages, page_size, num_kv_heads, head_dim, d_pids, nullptr));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_live_slots.data(), (size_t)phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());

    EsGraphDesc desc = {};
    desc.active_rows = 1;
    desc.bucket_rows = 1;
    desc.max_seq_pages = num_pages;
    desc.extra_tokens = 0;
    desc.d_cache_seqlens = d_seqlens;
    desc.d_block_table = d_bt;
    desc.d_row_ids = d_rids;

    cudaStream_t s_dec = nullptr, s_ph = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s_dec, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s_ph, cudaStreamNonBlocking));

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_nvfp4_paged_attn_decode(
            d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc, d_out,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr, 0, reinterpret_cast<es_stream_t>(s_dec)));
        ES_CHECK(es_photon_chunk_compress_f16(
            d_kf, d_vf, d_kc, d_vc, ph_chunks, ph_chunk_sz, num_kv_heads, head_dim, reinterpret_cast<es_stream_t>(s_ph)));
        CUDA_CHECK(cudaStreamSynchronize(s_dec));
        CUDA_CHECK(cudaStreamSynchronize(s_ph));
    }, args.warmup, args.iters);

    ref_paged_attn_decode_f32_kernel<<<(unsigned)num_q_heads, (unsigned)head_dim>>>(
        d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, d_bt, d_ref,
        seq_len, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_out(h_q.size()), h_kc(ph_coarse_elems), h_vc(ph_coarse_elems);
    std::vector<float> h_ref(h_q.size());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_kc.data(), d_kc, h_kc.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vc.data(), d_vc, h_vc.size() * sizeof(half), cudaMemcpyDeviceToHost));

    ErrStats err = compute_err_f16(h_out.data(), h_ref.data(), h_out.size());
    bool photon_ok = true;
    float kc_max = 0.0f;
    for (size_t i = 0; i < ph_coarse_elems; ++i) {
        float kv = f16_to_f32(h_kc[i]);
        float vv = f16_to_f32(h_vc[i]);
        if (!std::isfinite(kv) || !std::isfinite(vv)) photon_ok = false;
        kc_max = std::max(kc_max, std::fabs(kv));
    }
    if (kc_max <= 0.0f) photon_ok = false;

    es_set_sealkv_max_splits(0);

    bool pass = (err.max_abs < 1.5e-2f && err.rel_l2 < 1.5e-2f) && photon_ok;
    report_case("sealkv_bounded_splits_async_overlap", pass, err.max_abs, err.rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaStreamDestroy(s_dec)); CUDA_CHECK(cudaStreamDestroy(s_ph));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_fp16));
    CUDA_CHECK(cudaFree(d_kmean));
    CUDA_CHECK(cudaFree(d_knv)); CUDA_CHECK(cudaFree(d_vnv));
    CUDA_CHECK(cudaFree(d_ksc)); CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_pslot)); CUDA_CHECK(cudaFree(d_pids));
    CUDA_CHECK(cudaFree(d_seqlens));
    CUDA_CHECK(cudaFree(d_bt));
    CUDA_CHECK(cudaFree(d_rids));
    CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_ref));
    CUDA_CHECK(cudaFree(d_kf)); CUDA_CHECK(cudaFree(d_vf));
    CUDA_CHECK(cudaFree(d_kc)); CUDA_CHECK(cudaFree(d_vc));
}

static void run_async_attn_shift_prefill_f16(const TestArgs& args, int& fails) {
    Xorshift32 rng(0xA51Fu);
    const int32_t rows = 64;
    const int32_t hidden_dim = 256;
    const int32_t shift_n = 1;
    const size_t numel = (size_t)rows * hidden_dim;

    std::vector<half> h_in(numel), h_out(numel);
    fill_rand_f16(h_in, rng, -2.0f, 2.0f);

    half *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, numel * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, numel * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), numel * sizeof(half), cudaMemcpyHostToDevice));

    // Verify in-place aliasing (in == out with shift_n > 0) returns ES_ERR_INVALID_ARG.
    es_status_t alias_st = es_async_attn_shift_prefill_f16(d_in, d_in, rows, hidden_dim, shift_n, nullptr);

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_async_attn_shift_prefill_f16(d_in, d_out, rows, hidden_dim, shift_n, nullptr));
    }, args.warmup, args.iters);

    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, numel * sizeof(half), cudaMemcpyDeviceToHost));

    int mismatches = 0;
    for (int32_t d = 0; d < hidden_dim; ++d) {
        if (f16_to_f32(h_out[(size_t)d]) != 0.0f) ++mismatches;
    }
    const uint16_t* u_in = reinterpret_cast<const uint16_t*>(h_in.data());
    const uint16_t* u_out = reinterpret_cast<const uint16_t*>(h_out.data());
    for (int32_t r = 1; r < rows; ++r) {
        for (int32_t d = 0; d < hidden_dim; ++d) {
            if (u_out[(size_t)r * hidden_dim + d] != u_in[(size_t)(r - 1) * hidden_dim + d]) {
                ++mismatches;
            }
        }
    }

    bool pass = (alias_st == ES_ERR_INVALID_ARG) && (mismatches == 0);
    double bytes = (double)numel * 4.0;
    report_case("async_attn_shift_prefill_f16", pass, (float)mismatches,
                (alias_st == ES_ERR_INVALID_ARG) ? 0.0f : 1.0f, us, bytes, 0.0, fails);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}

void run_sealkv_decode_graph_cross_phase(const TestArgs& /*args*/, int& fails) {
    Xorshift32 rng(0x6BA942u);
    const int32_t page_size = 16;
    const int32_t num_q_heads = 16;
    const int32_t num_kv_heads = 4;
    const int32_t head_dim = 128;
    const int32_t seq_len = 2048;
    const int32_t num_pages = seq_len / page_size;
    const int32_t phys_pages = 16;
    const int64_t slot_plane = (int64_t)page_size * num_kv_heads * head_dim;
    const float sm_scale = 1.0f / std::sqrt((float)head_dim);

    std::vector<half> h_q((size_t)num_q_heads * head_dim);
    std::vector<half> h_fp16((size_t)phys_pages * 2 * (size_t)slot_plane);
    fill_rand_f16(h_q, rng, -0.5f, 0.5f);
    fill_rand_f16(h_fp16, rng, -0.5f, 0.5f);

    std::vector<int32_t> h_seal_slots(phys_pages), h_seal_ids(phys_pages), h_live_slots(phys_pages, -1);
    for (int p = 0; p < phys_pages; ++p) { h_seal_slots[p] = p; h_seal_ids[p] = p; }
    h_live_slots[phys_pages - 1] = phys_pages - 1;
    std::vector<int32_t> h_bt(num_pages);
    for (int p = 0; p < num_pages; ++p) h_bt[p] = p % phys_pages;

    half *d_q = nullptr, *d_fp16 = nullptr, *d_kmean = nullptr, *d_out = nullptr;
    uint8_t *d_knv = nullptr, *d_vnv = nullptr;
    __nv_fp8_e4m3 *d_ksc = nullptr, *d_vsc = nullptr;
    int32_t *d_pslot = nullptr, *d_pids = nullptr, *d_seqlens = nullptr, *d_bt = nullptr, *d_rids = nullptr;

    const size_t nv_bytes = (size_t)phys_pages * page_size * num_kv_heads * (head_dim / 2);
    const size_t sc_bytes = (size_t)phys_pages * page_size * num_kv_heads * (head_dim / 16);
    const size_t km_elems = (size_t)phys_pages * num_kv_heads * head_dim;
    const size_t out_bytes = (size_t)num_q_heads * head_dim * sizeof(half);

    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_fp16, h_fp16.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kmean, km_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_knv, nv_bytes));
    CUDA_CHECK(cudaMalloc(&d_vnv, nv_bytes));
    CUDA_CHECK(cudaMalloc(&d_ksc, sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_vsc, sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_pslot, (size_t)phys_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pids, (size_t)phys_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seqlens, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_bt, (size_t)num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rids, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out, out_bytes));

    int32_t h_r0 = 0;
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fp16, h_fp16.data(), h_fp16.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_seal_slots.data(), (size_t)phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pids, h_seal_ids.data(), (size_t)phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seqlens, &seq_len, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), (size_t)num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rids, &h_r0, sizeof(int32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_sealkv_seal_page(d_fp16, d_pslot, d_knv, d_ksc, d_kmean, d_vnv, d_vsc,
                                 phys_pages, page_size, num_kv_heads, head_dim, d_pids, nullptr));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_live_slots.data(), (size_t)phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));

    EsGraphDesc desc = {};
    desc.active_rows = 1;
    desc.bucket_rows = 1;
    desc.max_seq_pages = num_pages;
    desc.extra_tokens = 0;
    desc.d_cache_seqlens = d_seqlens;
    desc.d_block_table = d_bt;
    desc.d_row_ids = d_rids;

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    bool ok = true;

    // Eager reference
    if (es_nvfp4_paged_attn_decode(
            d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc, d_out,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr, 0, (es_stream_t)stream) != ES_OK) ok = false;
    if (cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
    std::vector<half> h_ref((size_t)num_q_heads * head_dim), h_got((size_t)num_q_heads * head_dim);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));

    // Capture SealKV decode graph
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess) ok = false;
    if (ok && es_nvfp4_paged_attn_decode(
            d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc, d_out,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr, 0, (es_stream_t)stream) != ES_OK) ok = false;
    if (cudaStreamEndCapture(stream, &graph) != cudaSuccess || !graph) ok = false;
    if (ok && cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) ok = false;

    // Run large FA2 prefill + PHOTON chunk compression between capture and replay
    if (ok) {
        const int32_t pre_q = 512, pre_kv = 512;
        half *d_pq = nullptr, *d_pk = nullptr, *d_pv = nullptr, *d_po = nullptr, *d_kc = nullptr, *d_vc = nullptr;
        CUDA_CHECK(cudaMalloc(&d_pq, (size_t)pre_q * num_q_heads * head_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_pk, (size_t)pre_kv * num_kv_heads * head_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_pv, (size_t)pre_kv * num_kv_heads * head_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_po, (size_t)pre_q * num_q_heads * head_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_kc, (size_t)(pre_kv / 16) * num_kv_heads * head_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_vc, (size_t)(pre_kv / 16) * num_kv_heads * head_dim * sizeof(half)));
        CUDA_CHECK(cudaMemsetAsync(d_pq, 0x38, (size_t)pre_q * num_q_heads * head_dim * sizeof(half), stream));
        CUDA_CHECK(cudaMemsetAsync(d_pk, 0x38, (size_t)pre_kv * num_kv_heads * head_dim * sizeof(half), stream));
        CUDA_CHECK(cudaMemsetAsync(d_pv, 0x38, (size_t)pre_kv * num_kv_heads * head_dim * sizeof(half), stream));
        if (es_flash_attn_prefill_flat_f16(
                d_pq, d_pk, d_pv, d_po, pre_q, pre_kv, num_q_heads, num_kv_heads, head_dim,
                sm_scale, 0, (es_stream_t)stream) != ES_OK) ok = false;
        if (es_photon_chunk_compress_f16(
                d_pk, d_pv, d_kc, d_vc, pre_kv / 16, 16, num_kv_heads, head_dim, (es_stream_t)stream) != ES_OK) ok = false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
        CUDA_CHECK(cudaFree(d_pq));
        CUDA_CHECK(cudaFree(d_pk));
        CUDA_CHECK(cudaFree(d_pv));
        CUDA_CHECK(cudaFree(d_po));
        CUDA_CHECK(cudaFree(d_kc));
        CUDA_CHECK(cudaFree(d_vc));
    }

    // Replay decode graph & verify memcmp == 0
    if (ok) {
        CUDA_CHECK(cudaMemsetAsync(d_out, 0x7E, out_bytes, stream));
        if (cudaGraphLaunch(exec, stream) != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(h_got.data(), h_ref.data(), out_bytes) != 0) ok = false;
    }

    report_case("sealkv_decode_graph_cross_phase", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_fp16));
    CUDA_CHECK(cudaFree(d_kmean));
    CUDA_CHECK(cudaFree(d_knv));
    CUDA_CHECK(cudaFree(d_vnv));
    CUDA_CHECK(cudaFree(d_ksc));
    CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_pslot));
    CUDA_CHECK(cudaFree(d_pids));
    CUDA_CHECK(cudaFree(d_seqlens));
    CUDA_CHECK(cudaFree(d_bt));
    CUDA_CHECK(cudaFree(d_rids));
    CUDA_CHECK(cudaFree(d_out));
}

void run_kv_fa2_photon_qsa_det10(const TestArgs& /*args*/, int& fails) {
    constexpr int kRuns = 10;
    Xorshift32 rng(0xDE7FA2u);

    // 1. SealKV split-K decode (seq=4096) 10-run determinism
    {
        bool ok = true;
        const int32_t page_size = 16, num_q_heads = 16, num_kv_heads = 4, head_dim = 128;
        const int32_t seq_len = 4096, num_pages = seq_len / page_size, phys_pages = 16;
        const int64_t slot_plane = (int64_t)page_size * num_kv_heads * head_dim;
        const float sm_scale = 1.0f / std::sqrt((float)head_dim);
        std::vector<half> h_q((size_t)num_q_heads * head_dim), h_fp16((size_t)phys_pages * 2 * (size_t)slot_plane);
        fill_rand_f16(h_q, rng, -0.5f, 0.5f);
        fill_rand_f16(h_fp16, rng, -0.5f, 0.5f);
        std::vector<int32_t> h_seal_slots(phys_pages), h_seal_ids(phys_pages), h_live_slots(phys_pages, -1), h_bt(num_pages);
        for (int p = 0; p < phys_pages; ++p) { h_seal_slots[p] = p; h_seal_ids[p] = p; }
        h_live_slots[phys_pages - 1] = phys_pages - 1;
        for (int p = 0; p < num_pages; ++p) h_bt[p] = p % phys_pages;

        half *d_q = nullptr, *d_fp16 = nullptr, *d_kmean = nullptr, *d_out = nullptr;
        uint8_t *d_knv = nullptr, *d_vnv = nullptr;
        __nv_fp8_e4m3 *d_ksc = nullptr, *d_vsc = nullptr;
        int32_t *d_pslot = nullptr, *d_pids = nullptr, *d_seqlens = nullptr, *d_bt = nullptr, *d_rids = nullptr;
        const size_t nv_bytes = (size_t)phys_pages * page_size * num_kv_heads * (head_dim / 2);
        const size_t sc_bytes = (size_t)phys_pages * page_size * num_kv_heads * (head_dim / 16);
        const size_t out_bytes = h_q.size() * sizeof(half);
        CUDA_CHECK(cudaMalloc(&d_q, out_bytes));
        CUDA_CHECK(cudaMalloc(&d_fp16, h_fp16.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_kmean, (size_t)phys_pages * num_kv_heads * head_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_knv, nv_bytes)); CUDA_CHECK(cudaMalloc(&d_vnv, nv_bytes));
        CUDA_CHECK(cudaMalloc(&d_ksc, sc_bytes)); CUDA_CHECK(cudaMalloc(&d_vsc, sc_bytes));
        CUDA_CHECK(cudaMalloc(&d_pslot, (size_t)phys_pages * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pids, (size_t)phys_pages * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_seqlens, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_bt, (size_t)num_pages * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_rids, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_out, out_bytes));
        int32_t h_r0 = 0;
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), out_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_fp16, h_fp16.data(), h_fp16.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pslot, h_seal_slots.data(), (size_t)phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pids, h_seal_ids.data(), (size_t)phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_seqlens, &seq_len, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), (size_t)num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rids, &h_r0, sizeof(int32_t), cudaMemcpyHostToDevice));
        ES_CHECK(es_sealkv_seal_page(d_fp16, d_pslot, d_knv, d_ksc, d_kmean, d_vnv, d_vsc,
                                     phys_pages, page_size, num_kv_heads, head_dim, d_pids, nullptr));
        CUDA_CHECK(cudaMemcpy(d_pslot, h_live_slots.data(), (size_t)phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
        EsGraphDesc desc = {};
        desc.active_rows = 1;
        desc.bucket_rows = 1;
        desc.max_seq_pages = num_pages;
        desc.d_cache_seqlens = d_seqlens;
        desc.d_block_table = d_bt;
        desc.d_row_ids = d_rids;

        std::vector<half> ref(h_q.size()), cur(h_q.size());
        for (int run = 0; run < kRuns; ++run) {
            CUDA_CHECK(cudaMemset(d_out, 0x7E, out_bytes));
            ES_CHECK(es_nvfp4_paged_attn_decode(
                d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc, d_out,
                num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr, 0, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(cur.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
            if (run == 0) ref = cur;
            else if (std::memcmp(ref.data(), cur.data(), out_bytes) != 0) ok = false;
        }
        report_case("sealkv_splitk_det10", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_fp16));
        CUDA_CHECK(cudaFree(d_kmean));
        CUDA_CHECK(cudaFree(d_knv));
        CUDA_CHECK(cudaFree(d_vnv));
        CUDA_CHECK(cudaFree(d_ksc));
        CUDA_CHECK(cudaFree(d_vsc));
        CUDA_CHECK(cudaFree(d_pslot));
        CUDA_CHECK(cudaFree(d_pids));
        CUDA_CHECK(cudaFree(d_seqlens));
        CUDA_CHECK(cudaFree(d_bt));
        CUDA_CHECK(cudaFree(d_rids));
        CUDA_CHECK(cudaFree(d_out));
    }

    // 2. FA2 prefill + UniPrefill scored block scores 10-run determinism
    {
        bool ok = true;
        const int32_t q_len = 256, kv_len = 256, num_q_heads = 16, num_kv_heads = 4, head_dim = 128;
        const int32_t num_blocks = (kv_len + 63) / 64;
        const float sm_scale = 1.0f / std::sqrt((float)head_dim);
        std::vector<half> h_q((size_t)q_len * num_q_heads * head_dim);
        std::vector<half> h_k((size_t)kv_len * num_kv_heads * head_dim);
        std::vector<half> h_v((size_t)kv_len * num_kv_heads * head_dim);
        fill_rand_f16(h_q, rng, -0.4f, 0.4f);
        fill_rand_f16(h_k, rng, -0.4f, 0.4f);
        fill_rand_f16(h_v, rng, -0.4f, 0.4f);

        half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr;
        float* d_scores = nullptr;
        const size_t out_bytes = h_q.size() * sizeof(half);
        const size_t sc_bytes = (size_t)num_blocks * sizeof(float);
        CUDA_CHECK(cudaMalloc(&d_q, out_bytes));
        CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, out_bytes));
        CUDA_CHECK(cudaMalloc(&d_scores, sc_bytes));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), out_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(half), cudaMemcpyHostToDevice));

        std::vector<half> ref_o(h_q.size()), cur_o(h_q.size());
        std::vector<float> ref_s((size_t)num_blocks), cur_s((size_t)num_blocks);
        for (int run = 0; run < kRuns; ++run) {
            CUDA_CHECK(cudaMemset(d_out, 0x7E, out_bytes));
            CUDA_CHECK(cudaMemset(d_scores, 0, sc_bytes));
            ES_CHECK(es_flash_attn_prefill_scored_f16(
                d_q, d_k, d_v, d_out, q_len, kv_len, num_q_heads, num_kv_heads, head_dim,
                sm_scale, 0, d_scores, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(cur_o.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cur_s.data(), d_scores, sc_bytes, cudaMemcpyDeviceToHost));
            if (run == 0) { ref_o = cur_o; ref_s = cur_s; }
            else if (std::memcmp(ref_o.data(), cur_o.data(), out_bytes) != 0 ||
                     std::memcmp(ref_s.data(), cur_s.data(), sc_bytes) != 0) ok = false;
        }
        report_case("fa2_prefill_scored_det10", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_k));
        CUDA_CHECK(cudaFree(d_v));
        CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_scores));
    }

    // 3. PHOTON compress + hier decode 10-run determinism
    {
        bool ok = true;
        const int32_t rows = 1, num_chunks = 8, chunk_size = 16, fine_len = 32;
        const int32_t num_q_heads = 8, num_kv_heads = 2, head_dim = 128;
        const float sm_scale = 1.0f / std::sqrt((float)head_dim);
        std::vector<half> h_q((size_t)rows * num_q_heads * head_dim);
        std::vector<half> h_kf((size_t)(num_chunks * chunk_size) * num_kv_heads * head_dim);
        std::vector<half> h_vf((size_t)(num_chunks * chunk_size) * num_kv_heads * head_dim);
        fill_rand_f16(h_q, rng, -0.4f, 0.4f);
        fill_rand_f16(h_kf, rng, -0.4f, 0.4f);
        fill_rand_f16(h_vf, rng, -0.4f, 0.4f);
        half *d_q = nullptr, *d_kf = nullptr, *d_vf = nullptr, *d_kc = nullptr, *d_vc = nullptr, *d_out = nullptr;
        const size_t out_bytes = h_q.size() * sizeof(half);
        CUDA_CHECK(cudaMalloc(&d_q, out_bytes));
        CUDA_CHECK(cudaMalloc(&d_kf, h_kf.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_vf, h_vf.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_kc, (size_t)num_chunks * num_kv_heads * head_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_vc, (size_t)num_chunks * num_kv_heads * head_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, out_bytes));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), out_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kf, h_kf.data(), h_kf.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vf, h_vf.data(), h_vf.size() * sizeof(half), cudaMemcpyHostToDevice));

        std::vector<half> ref(h_q.size()), cur(h_q.size());
        for (int run = 0; run < kRuns; ++run) {
            CUDA_CHECK(cudaMemset(d_out, 0x7E, out_bytes));
            ES_CHECK(es_photon_chunk_compress_f16(d_kf, d_vf, d_kc, d_vc, num_chunks, chunk_size, num_kv_heads, head_dim, nullptr));
            ES_CHECK(es_photon_hier_attn_decode_f16(d_q, d_kf, d_vf, d_kc, d_vc, d_out, rows, fine_len, num_chunks, num_q_heads, num_kv_heads, head_dim, sm_scale, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(cur.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
            if (run == 0) ref = cur;
            else if (std::memcmp(ref.data(), cur.data(), out_bytes) != 0) ok = false;
        }
        report_case("photon_hier_decode_det10", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_kf));
        CUDA_CHECK(cudaFree(d_vf));
        CUDA_CHECK(cudaFree(d_kc));
        CUDA_CHECK(cudaFree(d_vc));
        CUDA_CHECK(cudaFree(d_out));
    }

    // 4. QSA stage_and_pool_v2 + topk_v3 10-run determinism
    {
        bool ok = true;
        const int32_t bsz = 2, num_slots = 4, num_q_heads = 16, num_kv_heads = 4, head_dim = 256;
        const int32_t page_size = 16, n_pages = 32, max_blocks = 40, topk_n = 8;
        const int32_t prefill_tokens = n_pages * page_size;
        const int32_t h_slots[2] = {2, 0};
        const int32_t h_seq0[2] = {0, 0};
        const int32_t h_seq_dec[2] = {prefill_tokens, prefill_tokens};
        std::vector<half> h_k((size_t)bsz * prefill_tokens * num_kv_heads * head_dim);
        std::vector<half> h_q((size_t)bsz * num_q_heads * head_dim);
        fill_rand_f16(h_k, rng, -0.2f, 0.2f);
        fill_rand_f16(h_q, rng, -0.2f, 0.2f);
        const size_t pool_elems = (size_t)num_slots * max_blocks * 128;
        half *d_k = nullptr, *d_q = nullptr, *d_pool = nullptr;
        int32_t *d_seqlens = nullptr, *d_slots = nullptr, *d_topk = nullptr;
        CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_pool, pool_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_seqlens, (size_t)bsz * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_slots, (size_t)bsz * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_topk, (size_t)bsz * topk_n * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slots, h_slots, (size_t)bsz * sizeof(int32_t), cudaMemcpyHostToDevice));

        std::vector<int32_t> ref_tk((size_t)bsz * topk_n), cur_tk((size_t)bsz * topk_n);
        for (int run = 0; run < kRuns; ++run) {
            CUDA_CHECK(cudaMemset(d_pool, 0, pool_elems * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_topk, 0xFF, (size_t)bsz * topk_n * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_seqlens, h_seq0, (size_t)bsz * sizeof(int32_t), cudaMemcpyHostToDevice));
            ES_CHECK(es_qsa_stage_and_pool_v2(d_k, d_pool, d_seqlens, d_slots, bsz, prefill_tokens, max_blocks, num_kv_heads, head_dim, page_size, nullptr));
            CUDA_CHECK(cudaMemcpy(d_seqlens, h_seq_dec, (size_t)bsz * sizeof(int32_t), cudaMemcpyHostToDevice));
            ES_CHECK(es_qsa_topk_v3(d_q, d_pool, d_seqlens, d_slots, d_topk, bsz, max_blocks, num_q_heads, num_kv_heads, head_dim, page_size, topk_n, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(cur_tk.data(), d_topk, cur_tk.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (run == 0) ref_tk = cur_tk;
            else if (std::memcmp(ref_tk.data(), cur_tk.data(), cur_tk.size() * sizeof(int32_t)) != 0) ok = false;
        }
        report_case("qsa_v2_v3_det10", ok, ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
        CUDA_CHECK(cudaFree(d_k));
        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_pool));
        CUDA_CHECK(cudaFree(d_seqlens));
        CUDA_CHECK(cudaFree(d_slots));
        CUDA_CHECK(cudaFree(d_topk));
    }
}



void run_kv_law33_poison_roofline_sabotage(int& fails) {
    const int32_t q_len = 256, kv_len = 256, nqh = 16, nkvh = 4, hd = 128;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const size_t q_n = static_cast<size_t>(q_len) * nqh * hd;
    const size_t kv_n = static_cast<size_t>(kv_len) * nkvh * hd;
    Xorshift32 rng(0xFA233101u);
    std::vector<half> h_q(q_n), h_k(kv_n), h_v(kv_n);
    fill_rand_f16(h_q, rng, -0.5f, 0.5f);
    fill_rand_f16(h_k, rng, -0.5f, 0.5f);
    fill_rand_f16(h_v, rng, -0.5f, 0.5f);

    law33::GuardedBuf<half> g_q(q_n), g_k(kv_n), g_v(kv_n), g_o(q_n);
    g_q.upload(h_q);
    g_k.upload(h_k);
    g_v.upload(h_v);
    g_o.poison_and_verify(0x1);

    auto launch = [&]() {
        ES_CHECK(es_flash_attn_prefill_flat_f16(
            g_q.cptr(), g_k.cptr(), g_v.cptr(), g_o.ptr(),
            q_len, kv_len, nqh, nkvh, hd, sm_scale, 0, nullptr));
    };
    launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    const bool guard_ok = g_q.verify_canaries("kv_fa2_q") && g_o.verify_canaries("kv_fa2_o");
    std::vector<half> h_clean = g_o.download();
    bool finite_ok = true;
    for (half v : h_clean) {
        if (!std::isfinite(f16_to_f32(v))) { finite_ok = false; break; }
    }

    // Sabotage / negative-control RED arm: invert V values and confirm output diverges.
    std::vector<half> h_v_sab(kv_n);
    for (size_t i = 0; i < kv_n; ++i) h_v_sab[i] = f32_to_f16(-f16_to_f32(h_v[i]));
    g_v.upload(h_v_sab);
    g_o.poison_and_verify(0x2);
    launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> h_sab = g_o.download();
    const bool sab_ok = (std::memcmp(h_clean.data(), h_sab.data(), q_n * sizeof(half)) != 0);
    g_v.upload(h_v);

    const double bytes_moved = static_cast<double>(2 * q_n + 2 * kv_n) * sizeof(half);
    const law33::RooflineMetrics rm = law33::measure_roofline(2, 10, bytes_moved, launch);
    law33::report_roofline("kv_fa2_law33_poison_sabotage_roofline",
                           guard_ok && finite_ok && sab_ok && rm.ms > 0.0 && rm.gbs > 0.0,
                           0.0, 0.0, rm, "FA2 prefill", fails);
    law33::run_canary_self_test(fails);
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_kv_sealkv_mr4_graph (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    run_sealkv_decode_mr_shared_kv_r4(args, fails);
    run_sealkv_mr4_boundary_sweep_and_nan_poison(fails);
    run_sealkv_bounded_splits_async_overlap(args, fails);
    run_async_attn_shift_prefill_f16(args, fails);
    run_sealkv_decode_graph_cross_phase(args, fails);
    run_kv_fa2_photon_qsa_det10(args, fails);
    run_kv_law33_poison_roofline_sabotage(fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
