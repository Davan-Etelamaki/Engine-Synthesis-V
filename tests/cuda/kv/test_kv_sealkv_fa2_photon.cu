// Scope: SealKV mirror/kvarn dequant, NVFP4 paged decode, FA2 prefill, PHOTON, and triangle-mix prefill.
// Targets: es_sealkv_seal_page_kvarn, es_nvfp4_{dequant_kv_layer_f16_kvarn,paged_attn_decode}, es_flash_attn_*.
// Invariants: max_abs/rel_l2 vs FP32 ref, NaN poison guards, HBM roofline, and sabotage RED arm.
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

__global__ void ref_fa2_flat_f32_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k,
    const half* __restrict__ v,
    float* __restrict__ out_f32,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t causal_offset)
{
    const int qh = (int)blockIdx.x;
    const int qi = (int)blockIdx.y;
    const int d = (int)threadIdx.x;
    if (qh >= num_q_heads || qi >= q_len || d >= head_dim) return;
    const int kvh = qh / (num_q_heads / num_kv_heads);

    __shared__ float sh_dot[256];
    const float qv = __half2float(q[((size_t)qi * num_q_heads + qh) * head_dim + d]);
    const int max_k = (causal_offset >= 0) ? min(kv_len - 1, causal_offset + qi) : (kv_len - 1);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    for (int ki = 0; ki <= max_k; ++ki) {
        size_t kv_idx = ((size_t)ki * num_kv_heads + kvh) * head_dim + d;
        float kv = __half2float(k[kv_idx]);
        float vv = __half2float(v[kv_idx]);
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
    out_f32[((size_t)qi * num_q_heads + qh) * head_dim + d] = (l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f;
}

void run_sealkv_seal_mirror_roundtrip(const TestArgs& args, int& fails) {
    Xorshift32 rng(0x5EA1u);
    const int32_t num_pages = 4;
    const int32_t page_size = 16;
    const int32_t num_kv_heads = 4;
    const int32_t head_dim = 128;
    const int64_t slot_plane = (int64_t)page_size * num_kv_heads * head_dim;
    const int32_t num_slots = num_pages + 1;  // extra slot for mirror target

    std::vector<half> h_fp16((size_t)num_slots * 2 * (size_t)slot_plane, f32_to_f16(0.0f));
    for (int p = 0; p < num_pages; ++p) {
        for (int t = 0; t < page_size; ++t) {
            for (int h = 0; h < num_kv_heads; ++h) {
                for (int d = 0; d < head_dim; ++d) {
                    // Add a non-zero per-channel bias on K to verify per-page K-mean centering.
                    float bias = 0.5f * std::sin((float)(d + h * 7 + p * 3));
                    int64_t idx = (int64_t)p * 2 * slot_plane + ((int64_t)t * num_kv_heads + h) * head_dim + d;
                    h_fp16[idx] = f32_to_f16(bias + rng.next_f32(-0.5f, 0.5f));
                    h_fp16[idx + slot_plane] = f32_to_f16(rng.next_f32(-0.5f, 0.5f));
                }
            }
        }
    }

    std::vector<int32_t> h_page_slot(num_pages);
    std::vector<int32_t> h_page_ids(num_pages);
    for (int p = 0; p < num_pages; ++p) { h_page_slot[p] = p; h_page_ids[p] = p; }
    int32_t h_seqlen = num_pages * page_size;

    half *d_fp16 = nullptr, *d_kmean = nullptr;
    uint8_t *d_knv = nullptr, *d_vnv = nullptr;
    __nv_fp8_e4m3 *d_ksc = nullptr, *d_vsc = nullptr;
    int32_t *d_pslot = nullptr, *d_pids = nullptr, *d_seqlens = nullptr, *d_bt = nullptr, *d_rids = nullptr;

    const size_t nv_bytes = (size_t)num_pages * page_size * num_kv_heads * (head_dim / 2);
    const size_t sc_bytes = (size_t)num_pages * page_size * num_kv_heads * (head_dim / 16);
    const size_t km_elems = (size_t)num_pages * num_kv_heads * head_dim;

    CUDA_CHECK(cudaMalloc(&d_fp16, h_fp16.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kmean, km_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_knv, nv_bytes));
    CUDA_CHECK(cudaMalloc(&d_vnv, nv_bytes));
    CUDA_CHECK(cudaMalloc(&d_ksc, sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_vsc, sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_pslot, (size_t)num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pids, (size_t)num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seqlens, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_bt, (size_t)num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rids, sizeof(int32_t)));

    int32_t h_r0 = 0;
    CUDA_CHECK(cudaMemcpy(d_fp16, h_fp16.data(), h_fp16.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_page_slot.data(), (size_t)num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pids, h_page_ids.data(), (size_t)num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seqlens, &h_seqlen, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, h_page_ids.data(), (size_t)num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rids, &h_r0, sizeof(int32_t), cudaMemcpyHostToDevice));

    EsGraphDesc desc = {};
    desc.active_rows = 1;
    desc.bucket_rows = 1;
    desc.max_seq_pages = num_pages;
    desc.extra_tokens = 0;
    desc.d_cache_seqlens = d_seqlens;
    desc.d_block_table = d_bt;
    desc.d_row_ids = d_rids;

    const int32_t mirror_slot = num_pages;
    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_sealkv_seal_page(d_fp16, d_pslot, d_knv, d_ksc, d_kmean, d_vnv, d_vsc,
                                     num_pages, page_size, num_kv_heads, head_dim, d_pids, nullptr));
        ES_CHECK(es_nvfp4_mirror_page(d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, &desc,
                                      0, 0, mirror_slot, num_kv_heads, head_dim, page_size, nullptr));
    }, args.warmup, args.iters);

    std::vector<half> h_mirrored((size_t)(2 * slot_plane));
    CUDA_CHECK(cudaMemcpy(h_mirrored.data(), d_fp16 + (size_t)mirror_slot * 2 * (size_t)slot_plane,
                          h_mirrored.size() * sizeof(half), cudaMemcpyDeviceToHost));

    std::vector<float> orig_f((size_t)(2 * slot_plane));
    for (size_t i = 0; i < orig_f.size(); ++i) orig_f[i] = f16_to_f32(h_fp16[i]);
    ErrStats err = compute_err_f16(h_mirrored.data(), orig_f.data(), orig_f.size());

    double bytes = (double)(num_pages * 2 * slot_plane) * 2.0 + (double)(nv_bytes * 2 + sc_bytes * 2);
    // NVFP4 (E2M1) has ~10% relative quantization error; check tight bound for roundtrip sanity.
    bool pass = (err.rel_l2 < 0.16f && err.max_abs < 0.25f);
    report_case("sealkv_seal_mirror_nvfp4_roundtrip", pass, err.max_abs, err.rel_l2, us, bytes, 0.0, fails);

    CUDA_CHECK(cudaFree(d_fp16));   CUDA_CHECK(cudaFree(d_kmean));
    CUDA_CHECK(cudaFree(d_knv));    CUDA_CHECK(cudaFree(d_vnv));
    CUDA_CHECK(cudaFree(d_ksc));    CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_pslot));  CUDA_CHECK(cudaFree(d_pids));
    CUDA_CHECK(cudaFree(d_seqlens));
    CUDA_CHECK(cudaFree(d_bt));
    CUDA_CHECK(cudaFree(d_rids));
}

void run_nvfp4_decode_case(int32_t seq_len, const TestArgs& args, int& fails) {
    Xorshift32 rng(0xD3C0u + (uint32_t)seq_len);
    const int32_t page_size = 16;
    const int32_t num_q_heads = 16;
    const int32_t num_kv_heads = 4;
    const int32_t head_dim = 128;
    const int32_t num_pages = (seq_len + page_size - 1) / page_size;
    // Reuse 16 distinct physical pages cyclically for long seq_len to keep host setup <2ms
    // while still exercising full seq_len compute_eff_splits and memory traffic.
    const int32_t phys_pages = std::min<int32_t>(num_pages, 16);
    const int64_t slot_plane = (int64_t)page_size * num_kv_heads * head_dim;
    const float sm_scale = 1.0f / std::sqrt((float)head_dim);

    std::vector<half> h_q((size_t)num_q_heads * head_dim);
    fill_rand_f16(h_q, rng, -0.5f, 0.5f);
    std::vector<half> h_fp16((size_t)phys_pages * 2 * (size_t)slot_plane);
    fill_rand_f16(h_fp16, rng, -0.5f, 0.5f);

    std::vector<int32_t> h_seal_slots(phys_pages), h_seal_ids(phys_pages);
    for (int p = 0; p < phys_pages; ++p) { h_seal_slots[p] = p; h_seal_ids[p] = p; }

    // After sealing, mark all pages except the last physical page as sealed (-1); keep 1 open-tail slot.
    std::vector<int32_t> h_live_slots(phys_pages, -1);
    h_live_slots[phys_pages - 1] = phys_pages - 1;

    std::vector<int32_t> h_bt((size_t)num_pages);
    for (int p = 0; p < num_pages; ++p) h_bt[p] = p % phys_pages;

    half *d_q = nullptr, *d_fp16 = nullptr, *d_kmean = nullptr, *d_out = nullptr;
    float* d_ref = nullptr;
    uint8_t *d_knv = nullptr, *d_vnv = nullptr;
    __nv_fp8_e4m3 *d_ksc = nullptr, *d_vsc = nullptr;
    int32_t *d_pslot = nullptr, *d_pids = nullptr, *d_seqlens = nullptr, *d_bt = nullptr, *d_rids = nullptr;

    const size_t nv_bytes = (size_t)phys_pages * page_size * num_kv_heads * (head_dim / 2);
    const size_t sc_bytes = (size_t)phys_pages * page_size * num_kv_heads * (head_dim / 16);
    const size_t km_elems = (size_t)phys_pages * num_kv_heads * head_dim;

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
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)num_q_heads * head_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ref, (size_t)num_q_heads * head_dim * sizeof(float)));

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

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_nvfp4_paged_attn_decode(
            d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc, d_out,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr, 0, nullptr));
    }, args.warmup, args.iters);

    ref_paged_attn_decode_f32_kernel<<<(unsigned)num_q_heads, (unsigned)head_dim>>>(
        d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, d_bt, d_ref,
        seq_len, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale);
    CUDA_CHECK(cudaGetLastError());

    std::vector<half> h_out((size_t)num_q_heads * head_dim);
    std::vector<float> h_ref((size_t)num_q_heads * head_dim);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    ErrStats err = compute_err_f16(h_out.data(), h_ref.data(), h_out.size());

    // Effective KV bytes read (NVFP4 0.5 B/elem + FP8 scale 1/16 B/elem for K and V).
    double bytes = (double)seq_len * (double)num_kv_heads * (double)head_dim * (2.0 * (0.5 + 1.0 / 16.0));
    char label[64];
    std::snprintf(label, sizeof(label), "nvfp4_paged_decode_seq%d_qh16_hd128", seq_len);
    bool pass = (err.rel_l2 < 1.5e-2f && err.max_abs < 1.5e-2f);
    report_case(label, pass, err.max_abs, err.rel_l2, us, bytes, 0.0, fails);
    if (args.bench && seq_len == 4096) {
        std::printf("BENCH kv_fa2_decode_nvfp4_us %.2f\n", (double)us);
    }

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_fp16));
    CUDA_CHECK(cudaFree(d_kmean));
    CUDA_CHECK(cudaFree(d_knv));    CUDA_CHECK(cudaFree(d_vnv));
    CUDA_CHECK(cudaFree(d_ksc));    CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_pslot));  CUDA_CHECK(cudaFree(d_pids));
    CUDA_CHECK(cudaFree(d_seqlens));
    CUDA_CHECK(cudaFree(d_bt));
    CUDA_CHECK(cudaFree(d_rids));
    CUDA_CHECK(cudaFree(d_out));    CUDA_CHECK(cudaFree(d_ref));
}

void run_fa2_prefill_case(int32_t head_dim, int32_t q_len, int32_t kv_len, int32_t start_pos,
                          const TestArgs& args, int& fails) {
    Xorshift32 rng(0xFA20u + (uint32_t)head_dim + (uint32_t)start_pos);
    const int32_t num_q_heads = 16;
    const int32_t num_kv_heads = 4;
    const float sm_scale = 1.0f / std::sqrt((float)head_dim);

    std::vector<half> h_q((size_t)q_len * num_q_heads * head_dim);
    std::vector<half> h_k((size_t)kv_len * num_kv_heads * head_dim);
    std::vector<half> h_v((size_t)kv_len * num_kv_heads * head_dim);
    fill_rand_f16(h_q, rng, -0.4f, 0.4f);
    fill_rand_f16(h_k, rng, -0.4f, 0.4f);
    fill_rand_f16(h_v, rng, -0.4f, 0.4f);

    half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr;
    float* d_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ref, h_q.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(half), cudaMemcpyHostToDevice));

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_flash_attn_prefill_flat_f16(
            d_q, d_k, d_v, d_out, q_len, kv_len, num_q_heads, num_kv_heads, head_dim,
            sm_scale, start_pos, nullptr));
    }, args.warmup, args.iters);

    dim3 ref_grid((unsigned)num_q_heads, (unsigned)q_len, 1u);
    ref_fa2_flat_f32_kernel<<<ref_grid, (unsigned)head_dim>>>(
        d_q, d_k, d_v, d_ref, q_len, kv_len, num_q_heads, num_kv_heads, head_dim, sm_scale, start_pos);
    CUDA_CHECK(cudaGetLastError());

    std::vector<half> h_out(h_q.size());
    std::vector<float> h_ref(h_q.size());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    ErrStats err = compute_err_f16(h_out.data(), h_ref.data(), h_out.size());

    // Exact causal FLOPs: 4 * num_q_heads * head_dim * sum_{i=0}^{q_len-1} min(kv_len, start_pos + i + 1)
    double active_pairs = 0.0;
    for (int i = 0; i < q_len; ++i) active_pairs += (double)std::min<int32_t>(kv_len, start_pos + i + 1);
    double flops = 4.0 * (double)num_q_heads * (double)head_dim * active_pairs;

    char label[64];
    std::snprintf(label, sizeof(label), "fa2_prefill_hd%d_q%d_kv%d_sp%d", head_dim, q_len, kv_len, start_pos);
    bool pass = (err.rel_l2 < 1.5e-2f && err.max_abs < 1.5e-2f);
    report_case(label, pass, err.max_abs, err.rel_l2, us, 0.0, flops, fails);

    CUDA_CHECK(cudaFree(d_q));   CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));   CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_ref));
}

void run_photon_case(const TestArgs& args, int& fails) {
    Xorshift32 rng(0xF070u);
    const int32_t rows = 1;
    const int32_t num_chunks = 8;
    const int32_t chunk_size = 16;
    const int32_t fine_len = 32;
    const int32_t num_q_heads = 8;
    const int32_t num_kv_heads = 2;
    const int32_t head_dim = 128;
    const float sm_scale = 1.0f / std::sqrt((float)head_dim);

    std::vector<half> h_q((size_t)rows * num_q_heads * head_dim);
    std::vector<half> h_kf((size_t)(num_chunks * chunk_size) * num_kv_heads * head_dim);
    std::vector<half> h_vf((size_t)(num_chunks * chunk_size) * num_kv_heads * head_dim);
    fill_rand_f16(h_q, rng, -0.4f, 0.4f);
    fill_rand_f16(h_kf, rng, -0.4f, 0.4f);
    fill_rand_f16(h_vf, rng, -0.4f, 0.4f);

    half *d_q = nullptr, *d_kf = nullptr, *d_vf = nullptr, *d_kc = nullptr, *d_vc = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kf, h_kf.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_vf, h_vf.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kc, (size_t)num_chunks * num_kv_heads * head_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_vc, (size_t)num_chunks * num_kv_heads * head_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kf, h_kf.data(), h_kf.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vf, h_vf.data(), h_vf.size() * sizeof(half), cudaMemcpyHostToDevice));

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_photon_chunk_compress_f16(d_kf, d_vf, d_kc, d_vc,
                                              num_chunks, chunk_size, num_kv_heads, head_dim, nullptr));
        ES_CHECK(es_photon_hier_attn_decode_f16(d_q, d_kf, d_vf, d_kc, d_vc, d_out,
                                                rows, fine_len, num_chunks, num_q_heads, num_kv_heads,
                                                head_dim, sm_scale, nullptr));
    }, args.warmup, args.iters);

    std::vector<half> h_kc((size_t)num_chunks * num_kv_heads * head_dim);
    std::vector<half> h_vc((size_t)num_chunks * num_kv_heads * head_dim);
    std::vector<half> h_out(h_q.size());
    CUDA_CHECK(cudaMemcpy(h_kc.data(), d_kc, h_kc.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vc.data(), d_vc, h_vc.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));

    // Host FP32 reference for hierarchical decode attention over [k_coarse; k_fine].
    // Coarse chunks carry +log(chunk_size) softmax mass bias (photon.cu:413).
    const float coarse_log_bias = std::log((float)chunk_size);
    std::vector<float> ref_out(h_q.size(), 0.0f);
    for (int qh = 0; qh < num_q_heads; ++qh) {
        int kvh = qh / (num_q_heads / num_kv_heads);
        int total_k = num_chunks + fine_len;
        std::vector<float> scores((size_t)total_k);
        float max_s = -1e30f;
        for (int ki = 0; ki < total_k; ++ki) {
            const half* kp = (ki < num_chunks)
                ? (h_kc.data() + ((size_t)ki * num_kv_heads + kvh) * head_dim)
                : (h_kf.data() + ((size_t)(ki - num_chunks) * num_kv_heads + kvh) * head_dim);
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                dot = std::fma(f16_to_f32(h_q[(size_t)qh * head_dim + d]), f16_to_f32(kp[d]), dot);
            }
            scores[ki] = dot * sm_scale + ((ki < num_chunks) ? coarse_log_bias : 0.0f);
            max_s = std::max(max_s, scores[ki]);
        }
        float sum_w = 0.0f;
        for (int ki = 0; ki < total_k; ++ki) {
            scores[ki] = std::exp(scores[ki] - max_s);
            sum_w += scores[ki];
        }
        for (int d = 0; d < head_dim; ++d) {
            float acc = 0.0f;
            for (int ki = 0; ki < total_k; ++ki) {
                const half* vp = (ki < num_chunks)
                    ? (h_vc.data() + ((size_t)ki * num_kv_heads + kvh) * head_dim)
                    : (h_vf.data() + ((size_t)(ki - num_chunks) * num_kv_heads + kvh) * head_dim);
                acc += scores[ki] * f16_to_f32(vp[d]);
            }
            ref_out[(size_t)qh * head_dim + d] = acc / sum_w;
        }
    }

    ErrStats err = compute_err_f16(h_out.data(), ref_out.data(), h_out.size());
    double bytes = (double)(h_kf.size() + h_vf.size() + h_kc.size() + h_vc.size()) * 2.0;
    bool pass = (err.rel_l2 < 1.5e-2f && err.max_abs < 1.5e-2f);
    report_case("photon_compress_and_hier_decode", pass, err.max_abs, err.rel_l2, us, bytes, 0.0, fails);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_kf));
    CUDA_CHECK(cudaFree(d_vf));
    CUDA_CHECK(cudaFree(d_kc));
    CUDA_CHECK(cudaFree(d_vc));
    CUDA_CHECK(cudaFree(d_out));
}

static float host_quant_e2m1_val(float v) {
    constexpr float LUT[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float av = std::fabs(v);
    int idx = (av > 0.25f) + (av > 0.75f) + (av > 1.25f) + (av > 1.75f) +
              (av > 2.50f) + (av > 3.50f) + (av > 5.00f);
    return (v < 0.0f) ? -LUT[idx] : LUT[idx];
}

void run_nvfp4_dequant_kmean_and_kvarn_test(const TestArgs& args, int& fails) {
    Xorshift32 rng(0xB17Du);
    const int32_t num_pages = 4;
    const int32_t page_size = 16;
    const int32_t num_kv_heads = 4;
    const int32_t head_dim = 128;
    const int32_t kv_len = num_pages * page_size;
    const int64_t slot_plane = (int64_t)page_size * num_kv_heads * head_dim;
    const size_t flat_elems = (size_t)kv_len * num_kv_heads * head_dim;
    const size_t nv_bytes = (size_t)num_pages * page_size * num_kv_heads * (head_dim / 2);
    const size_t sc_bytes = (size_t)num_pages * page_size * num_kv_heads * (head_dim / 16);
    const size_t km_elems = (size_t)num_pages * num_kv_heads * head_dim;

    // --- Part (a): Verify es_nvfp4_dequant_kv_layer_f16_kvarn restores non-zero k_mean_fp16
    //     and gracefully handles k_mean_fp16 == nullptr and zeroed k_mean_fp16.
    std::vector<half> h_fp16((size_t)num_pages * 2 * (size_t)slot_plane, f32_to_f16(0.0f));
    std::vector<float> h_k_orig(flat_elems, 0.0f);
    for (int p = 0; p < num_pages; ++p) {
        for (int t = 0; t < page_size; ++t) {
            int tok = p * page_size + t;
            for (int h = 0; h < num_kv_heads; ++h) {
                for (int d = 0; d < head_dim; ++d) {
                    float bias = 2.5f * std::sin((float)(d * 3 + h * 11 + p * 5)) + 1.25f;
                    float kv = bias + rng.next_f32(-0.35f, 0.35f);
                    float vv = rng.next_f32(-0.5f, 0.5f);
                    int64_t sidx = (int64_t)p * 2 * slot_plane + ((int64_t)t * num_kv_heads + h) * head_dim + d;
                    h_fp16[sidx] = f32_to_f16(kv);
                    h_fp16[sidx + slot_plane] = f32_to_f16(vv);
                    h_k_orig[((size_t)tok * num_kv_heads + h) * head_dim + d] = f16_to_f32(h_fp16[sidx]);
                }
            }
        }
    }

    std::vector<int32_t> h_seal_slots(num_pages), h_pids(num_pages), h_sealed_slots(num_pages, -1);
    for (int p = 0; p < num_pages; ++p) { h_seal_slots[p] = p; h_pids[p] = p; }

    half *d_fp16 = nullptr, *d_kmean = nullptr, *d_kmean_zero = nullptr, *d_kstd = nullptr;
    half *d_kflat = nullptr, *d_vflat = nullptr, *d_kflat_null = nullptr;
    uint8_t *d_knv = nullptr, *d_vnv = nullptr;
    __nv_fp8_e4m3 *d_ksc = nullptr, *d_vsc = nullptr;
    int32_t *d_pslot = nullptr, *d_pids = nullptr, *d_bt = nullptr;

    CUDA_CHECK(cudaMalloc(&d_fp16, h_fp16.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kmean, km_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kmean_zero, km_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kstd, km_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kflat, flat_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_vflat, flat_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kflat_null, flat_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_knv, nv_bytes));
    CUDA_CHECK(cudaMalloc(&d_vnv, nv_bytes));
    CUDA_CHECK(cudaMalloc(&d_ksc, sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_vsc, sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_pslot, (size_t)num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pids, (size_t)num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_bt, (size_t)num_pages * sizeof(int32_t)));

    CUDA_CHECK(cudaMemset(d_kmean_zero, 0, km_elems * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_fp16, h_fp16.data(), h_fp16.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_seal_slots.data(), (size_t)num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pids, h_pids.data(), (size_t)num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, h_pids.data(), (size_t)num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_sealkv_seal_page(d_fp16, d_pslot, d_knv, d_ksc, d_kmean, d_vnv, d_vsc,
                                 num_pages, page_size, num_kv_heads, head_dim, d_pids, nullptr));
    // Mark all pages sealed (-1) so dequant exercises the NVFP4 path.
    CUDA_CHECK(cudaMemcpy(d_pslot, h_sealed_slots.data(), (size_t)num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_nvfp4_dequant_kv_layer_f16_kvarn(
            d_knv, d_ksc, d_kmean, nullptr, d_vnv, d_vsc,
            d_fp16, nullptr, d_bt, d_pslot, d_kflat, d_vflat,
            kv_len, num_kv_heads, head_dim, page_size, 0, nullptr));
    }, args.warmup, args.iters);

    std::vector<half> h_kflat(flat_elems);
    CUDA_CHECK(cudaMemcpy(h_kflat.data(), d_kflat, flat_elems * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats err_mean = compute_err_f16(h_kflat.data(), h_k_orig.data(), flat_elems);

    // Check nullptr vs zeroed k_mean_fp16 produce bit-identical results.
    ES_CHECK(es_nvfp4_dequant_kv_layer_f16_kvarn(
        d_knv, d_ksc, nullptr, nullptr, d_vnv, d_vsc,
        d_fp16, nullptr, d_bt, d_pslot, d_kflat_null, d_vflat,
        kv_len, num_kv_heads, head_dim, page_size, 0, nullptr));
    ES_CHECK(es_nvfp4_dequant_kv_layer_f16_kvarn(
        d_knv, d_ksc, d_kmean_zero, nullptr, d_vnv, d_vsc,
        d_fp16, nullptr, d_bt, d_pslot, d_kflat, d_vflat,
        kv_len, num_kv_heads, head_dim, page_size, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_knull(flat_elems), h_kzero(flat_elems);
    CUDA_CHECK(cudaMemcpy(h_knull.data(), d_kflat_null, flat_elems * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_kzero.data(), d_kflat, flat_elems * sizeof(half), cudaMemcpyDeviceToHost));
    float null_vs_zero_max = 0.0f;
    for (size_t i = 0; i < flat_elems; ++i) {
        null_vs_zero_max = std::max(null_vs_zero_max, std::fabs(f16_to_f32(h_knull[i]) - f16_to_f32(h_kzero[i])));
    }
    ErrStats err_dropped = compute_err_f16(h_knull.data(), h_k_orig.data(), flat_elems);

    double bytes = (double)(nv_bytes * 2 + sc_bytes * 2 + km_elems * sizeof(half) + flat_elems * 4);
    bool pass_mean = (err_mean.rel_l2 < 0.05f && err_mean.max_abs < 0.25f &&
                      err_dropped.rel_l2 > 0.70f && null_vs_zero_max == 0.0f);
    report_case("nvfp4_dequant_kmean_restore", pass_mean, err_mean.max_abs, err_mean.rel_l2, us, bytes, 0.0, fails);

    // --- Part (b): Outlier-channel K quantization with k_mean + k_std (KVarN / BitDecoding-FP4)
    //     vs naive uncentered NVFP4 on synthetic outlier-heavy K tensors.
    for (int p = 0; p < num_pages; ++p) {
        for (int t = 0; t < page_size; ++t) {
            int tok = p * page_size + t;
            for (int h = 0; h < num_kv_heads; ++h) {
                for (int d = 0; d < head_dim; ++d) {
                    float kv = 0.0f;
                    if ((d & 15) == 0) {
                        // Primary outlier channel: large persistent offset + 5x wider variance.
                        float bias = 8.0f * (((d >> 4) & 1) ? 1.0f : -1.0f);
                        kv = bias + rng.next_f32(-2.0f, 2.0f);
                    } else if ((d & 15) == 1) {
                        // Secondary outlier channel in the same 16-elem NVFP4 block.
                        float bias = 5.0f * (((d >> 4) & 1) ? -1.0f : 1.0f);
                        kv = bias + rng.next_f32(-1.0f, 1.0f);
                    } else {
                        // Normal channels sharing the same 16-elem NVFP4 scale group.
                        float bias = 0.4f * std::cos((float)(d + h * 5));
                        kv = bias + rng.next_f32(-0.35f, 0.35f);
                    }
                    int64_t sidx = (int64_t)p * 2 * slot_plane + ((int64_t)t * num_kv_heads + h) * head_dim + d;
                    h_fp16[sidx] = f32_to_f16(kv);
                    h_k_orig[((size_t)tok * num_kv_heads + h) * head_dim + d] = f16_to_f32(h_fp16[sidx]);
                }
            }
        }
    }

    CUDA_CHECK(cudaMemcpy(d_fp16, h_fp16.data(), h_fp16.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_seal_slots.data(), (size_t)num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Seal with KVarN (k_mean + k_std) and dequant back to flat FP16.
    ES_CHECK(es_sealkv_seal_page_kvarn(
        d_fp16, d_pslot, d_knv, d_ksc, d_kmean, d_kstd, d_vnv, d_vsc,
        num_pages, page_size, num_kv_heads, head_dim, d_pids, nullptr));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_sealed_slots.data(), (size_t)num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));

    float us_kvarn = timer.measure_us([&]() {
        ES_CHECK(es_nvfp4_dequant_kv_layer_f16_kvarn(
            d_knv, d_ksc, d_kmean, d_kstd, d_vnv, d_vsc,
            d_fp16, nullptr, d_bt, d_pslot, d_kflat, d_vflat,
            kv_len, num_kv_heads, head_dim, page_size, 0, nullptr));
    }, args.warmup, args.iters);

    CUDA_CHECK(cudaMemcpy(h_kflat.data(), d_kflat, flat_elems * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats err_kvarn = compute_err_f16(h_kflat.data(), h_k_orig.data(), flat_elems);

    // Compute host reference for naive uncentered 16-elem-block NVFP4 on the same outlier K tensor.
    double sq_err_naive = 0.0, sq_err_kvarn = 0.0;
    double sq_err_naive_norm = 0.0, sq_err_kvarn_norm = 0.0;
    float max_abs_naive = 0.0f, max_abs_naive_norm = 0.0f, max_abs_kvarn_norm = 0.0f;
    size_t norm_cnt = 0;
    for (int tok = 0; tok < kv_len; ++tok) {
        for (int h = 0; h < num_kv_heads; ++h) {
            for (int blk = 0; blk < head_dim / 16; ++blk) {
                size_t base = ((size_t)tok * num_kv_heads + h) * head_dim + (size_t)blk * 16;
                float amax = 0.0f;
                for (int e = 0; e < 16; ++e) amax = std::max(amax, std::fabs(h_k_orig[base + e]));
                float s = (float)__nv_fp8_e4m3(std::min(amax / 6.0f, 448.0f));
                float den = (s == 0.0f) ? 1.0f : s;
                for (int e = 0; e < 16; ++e) {
                    float orig = h_k_orig[base + e];
                    float naive_q = host_quant_e2m1_val(orig / den) * s;
                    float kvarn_q = f16_to_f32(h_kflat[base + e]);
                    float en = std::fabs(naive_q - orig);
                    float ek = std::fabs(kvarn_q - orig);
                    sq_err_naive += (double)en * en;
                    sq_err_kvarn += (double)ek * ek;
                    max_abs_naive = std::max(max_abs_naive, en);
                    if (e >= 2) {
                        sq_err_naive_norm += (double)en * en;
                        sq_err_kvarn_norm += (double)ek * ek;
                        max_abs_naive_norm = std::max(max_abs_naive_norm, en);
                        max_abs_kvarn_norm = std::max(max_abs_kvarn_norm, ek);
                        ++norm_cnt;
                    }
                }
            }
        }
    }
    float rmse_naive = (float)std::sqrt(sq_err_naive / (double)flat_elems);
    float rmse_kvarn = (float)std::sqrt(sq_err_kvarn / (double)flat_elems);
    float rmse_naive_norm = (float)std::sqrt(sq_err_naive_norm / (double)norm_cnt);
    float rmse_kvarn_norm = (float)std::sqrt(sq_err_kvarn_norm / (double)norm_cnt);
    std::printf("  [KVarN outlier K] overall RMSE: naive=%.4f vs kvarn=%.4f (max_abs: naive=%.4f vs kvarn=%.4f) | "
                "normal-ch RMSE: naive=%.4f vs kvarn=%.4f (max_abs: naive=%.4f vs kvarn=%.4f)\n",
                rmse_naive, rmse_kvarn, max_abs_naive, err_kvarn.max_abs,
                rmse_naive_norm, rmse_kvarn_norm, max_abs_naive_norm, max_abs_kvarn_norm);

    bool pass_kvarn = (rmse_kvarn < rmse_naive * 0.35f &&
                       err_kvarn.max_abs < max_abs_naive * 0.50f &&
                       rmse_kvarn_norm < rmse_naive_norm * 0.25f &&
                       max_abs_kvarn_norm < max_abs_naive_norm * 0.25f);
    report_case("nvfp4_kvarn_outlier_k_accuracy", pass_kvarn, err_kvarn.max_abs, err_kvarn.rel_l2, us_kvarn, bytes, 0.0, fails);

    CUDA_CHECK(cudaFree(d_fp16));
    CUDA_CHECK(cudaFree(d_kmean));
    CUDA_CHECK(cudaFree(d_kmean_zero));
    CUDA_CHECK(cudaFree(d_kstd));
    CUDA_CHECK(cudaFree(d_kflat));
    CUDA_CHECK(cudaFree(d_vflat));
    CUDA_CHECK(cudaFree(d_kflat_null));
    CUDA_CHECK(cudaFree(d_knv));    CUDA_CHECK(cudaFree(d_vnv));
    CUDA_CHECK(cudaFree(d_ksc));    CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_pslot));
    CUDA_CHECK(cudaFree(d_pids));
    CUDA_CHECK(cudaFree(d_bt));
}

__global__ void ref_fa2_triangle_slice_f32_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k,
    const half* __restrict__ v,
    float* __restrict__ out_f32,
    int32_t q_start,
    int32_t q_count,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t causal_offset,
    int32_t br_tile,
    int32_t sink_tokens,
    int32_t window_tokens,
    int32_t last_full_tokens)
{
    const int qh = (int)blockIdx.x;
    const int local_q = (int)blockIdx.y;
    const int d = (int)threadIdx.x;
    if (qh >= num_q_heads || local_q >= q_count || d >= head_dim) return;
    const int qi = q_start + local_q;
    if (qi >= q_len) return;
    const int kvh = qh / (num_q_heads / num_kv_heads);

    __shared__ float sh_dot[256];
    const float qv = __half2float(q[((size_t)qi * num_q_heads + qh) * head_dim + d]);
    const int max_k = (causal_offset >= 0) ? min(kv_len - 1, causal_offset + qi) : (kv_len - 1);

    const int q_base = (qi / br_tile) * br_tile;
    const bool is_sparse = (causal_offset >= 0) && (q_base + br_tile <= q_len - last_full_tokens);
    const int sink_end = is_sparse
        ? ((sink_tokens > 0) ? min(kv_len, ((sink_tokens + 63) & ~63)) : 0)
        : 0;
    const int win_raw = causal_offset + q_base - window_tokens;
    const int k_win_start = is_sparse
        ? max(sink_end, (win_raw > 0) ? (win_raw & ~63) : 0)
        : 0;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    for (int ki = 0; ki <= max_k; ++ki) {
        if (is_sparse && ki >= sink_end && ki < k_win_start) continue;
        size_t kv_idx = ((size_t)ki * num_kv_heads + kvh) * head_dim + d;
        float kv = __half2float(k[kv_idx]);
        float vv = __half2float(v[kv_idx]);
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
    out_f32[((size_t)local_q * num_q_heads + qh) * head_dim + d] = (l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f;
}

void run_triangle_mix_prefill_case(
    const char* tag,
    int32_t q_len, int32_t head_dim, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t sink_tokens, int32_t window_tokens, int32_t last_full_tokens,
    int32_t mid_q_start, int32_t mid_q_count,
    const TestArgs& args, int& fails)
{
    Xorshift32 rng(0x7A1Au + (uint32_t)q_len + (uint32_t)head_dim);
    const int32_t kv_len = q_len;
    const float sm_scale = 1.0f / std::sqrt((float)head_dim);
    const int32_t ctas_br128 = num_q_heads * ((q_len + 127) / 128);
    const int32_t br_tile = (ctas_br128 < 128) ? 64 : 128;

    std::vector<half> h_q((size_t)q_len * num_q_heads * head_dim);
    std::vector<half> h_k((size_t)kv_len * num_kv_heads * head_dim);
    std::vector<half> h_v((size_t)kv_len * num_kv_heads * head_dim);
    fill_rand_f16(h_q, rng, -0.4f, 0.4f);
    fill_rand_f16(h_k, rng, -0.4f, 0.4f);
    fill_rand_f16(h_v, rng, -0.4f, 0.4f);

    half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out_dense = nullptr, *d_out_tri = nullptr;
    float* d_ref_mid = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out_dense, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out_tri, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ref_mid, (size_t)mid_q_count * num_q_heads * head_dim * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(half), cudaMemcpyHostToDevice));

    CudaTimer timer;
    float us_dense = timer.measure_us([&]() {
        ES_CHECK(es_flash_attn_prefill_flat_f16(
            d_q, d_k, d_v, d_out_dense, q_len, kv_len, num_q_heads, num_kv_heads, head_dim,
            sm_scale, 0, nullptr));
    }, args.warmup, args.iters);

    float us_tri = timer.measure_us([&]() {
        ES_CHECK(es_flash_attn_prefill_triangle_f16(
            d_q, d_k, d_v, d_out_tri, q_len, kv_len, num_q_heads, num_kv_heads, head_dim,
            sm_scale, 0, sink_tokens, window_tokens, last_full_tokens, nullptr));
    }, args.warmup, args.iters);

    dim3 ref_grid((unsigned)num_q_heads, (unsigned)mid_q_count, 1u);
    ref_fa2_triangle_slice_f32_kernel<<<ref_grid, (unsigned)head_dim>>>(
        d_q, d_k, d_v, d_ref_mid, mid_q_start, mid_q_count, q_len, kv_len,
        num_q_heads, num_kv_heads, head_dim, sm_scale, 0,
        br_tile, sink_tokens, window_tokens, last_full_tokens);
    CUDA_CHECK(cudaGetLastError());

    std::vector<half> h_dense(h_q.size()), h_tri(h_q.size());
    std::vector<float> h_ref_mid((size_t)mid_q_count * num_q_heads * head_dim);
    CUDA_CHECK(cudaMemcpy(h_dense.data(), d_out_dense, h_dense.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_tri.data(), d_out_tri, h_tri.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref_mid.data(), d_ref_mid, h_ref_mid.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Verify tail Q-tiles match dense FA2 bit-exact (< 1e-4).
    const size_t row_elems = (size_t)num_q_heads * head_dim;
    const size_t tail_off = (size_t)(q_len - last_full_tokens) * row_elems;
    const size_t tail_elems = (size_t)last_full_tokens * row_elems;
    float tail_max_err = 0.0f;
    for (size_t i = 0; i < tail_elems; ++i) {
        tail_max_err = std::max(tail_max_err, std::fabs(f16_to_f32(h_tri[tail_off + i]) - f16_to_f32(h_dense[tail_off + i])));
    }

    // Verify middle Q-tile matches exact sink+window FP32 reference.
    const size_t mid_off = (size_t)mid_q_start * row_elems;
    const size_t mid_elems = (size_t)mid_q_count * row_elems;
    ErrStats mid_err = compute_err_f16(h_tri.data() + mid_off, h_ref_mid.data(), mid_elems);

    // Also verify middle Q-tile actually skipped blocks (differs from dense).
    float mid_vs_dense = 0.0f;
    for (size_t i = 0; i < mid_elems; ++i) {
        mid_vs_dense = std::max(mid_vs_dense, std::fabs(f16_to_f32(h_tri[mid_off + i]) - f16_to_f32(h_dense[mid_off + i])));
    }

    double dense_flops = 4.0 * (double)num_q_heads * (double)head_dim * ((double)q_len * (double)(q_len + 1) * 0.5);
    double dense_tflops = (us_dense > 0.0f) ? (dense_flops / ((double)us_dense * 1e6)) : 0.0;
    double eff_tflops = (us_tri > 0.0f) ? (dense_flops / ((double)us_tri * 1e6)) : 0.0;
    double speedup = (us_tri > 0.0f) ? ((double)us_dense / (double)us_tri) : 0.0;

    std::printf("  [TriangleMix %s br=%d] dense=%.1fus (%.1f TFLOPS) tri=%.1fus (eff %.1f TFLOPS, %.2fx speedup) | "
                "tail_vs_dense=%.2e mid_vs_ref=(max=%.2e rel=%.2e) mid_vs_dense=%.2e\n",
                tag, br_tile, us_dense, dense_tflops, us_tri, eff_tflops, speedup,
                tail_max_err, mid_err.max_abs, mid_err.rel_l2, mid_vs_dense);

    bool pass = (tail_max_err < 1e-4f && mid_err.rel_l2 < 1.5e-2f && mid_err.max_abs < 1.5e-2f && mid_vs_dense > 1e-3f);
    report_case(tag, pass, mid_err.max_abs, mid_err.rel_l2, us_tri, 0.0, dense_flops, fails);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_out_dense));
    CUDA_CHECK(cudaFree(d_out_tri));
    CUDA_CHECK(cudaFree(d_ref_mid));
}


static void run_qk_norm_rope_kv_append_v3_fused_qsa_test(const TestArgs& args, int& fails) {
    constexpr int32_t bsz = 4;
    constexpr int32_t num_q_heads = 16;
    constexpr int32_t num_kv_heads = 4;
    constexpr int32_t head_dim = 128;
    constexpr int32_t page_size = 256;
    constexpr int32_t max_blocks = 8;
    constexpr int32_t max_slots = 6;
    constexpr int32_t pool_dim = 64;

    Xorshift32 rng(20261210u);
    std::vector<half> h_q0((size_t)bsz * num_q_heads * head_dim);
    std::vector<half> h_k0((size_t)bsz * num_kv_heads * head_dim);
    std::vector<half> h_v((size_t)bsz * num_kv_heads * head_dim);
    std::vector<half> h_qw((size_t)head_dim);
    std::vector<half> h_kw((size_t)head_dim);
    fill_rand_f16(h_q0, rng, -1.0f, 1.0f);
    fill_rand_f16(h_k0, rng, -1.0f, 1.0f);
    fill_rand_f16(h_v, rng, -1.0f, 1.0f);
    fill_rand_f16(h_qw, rng, 0.5f, 1.5f);
    fill_rand_f16(h_kw, rng, 0.5f, 1.5f);

    std::vector<int32_t> h_slots = {0, 2, 3, 5};
    std::vector<int32_t> h_bt((size_t)bsz * max_blocks, -1);
    for (int b = 0; b < bsz; ++b) {
        h_bt[(size_t)b * max_blocks + 0] = b;
        h_bt[(size_t)b * max_blocks + 1] = bsz + b;
    }

    const size_t pool_elems = (size_t)max_slots * max_blocks * 2 * pool_dim;
    half *d_q_ref = nullptr, *d_k_ref = nullptr, *d_q_got = nullptr, *d_k_got = nullptr;
    half *d_v = nullptr, *d_qw = nullptr, *d_kw = nullptr;
    half *d_pool_ref = nullptr, *d_pool_got = nullptr;
    int32_t *d_pos = nullptr, *d_slots = nullptr, *d_bt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q_ref, h_q0.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_ref, h_k0.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q_got, h_q0.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_got, h_k0.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_qw, h_qw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kw, h_kw.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_pool_ref, pool_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_pool_got, pool_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_pos, (size_t)bsz * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_slots, (size_t)bsz * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qw, h_qw.data(), h_qw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_pool_ref, 0, pool_elems * sizeof(half)));
    CUDA_CHECK(cudaMemset(d_pool_got, 0, pool_elems * sizeof(half)));

    // Step across page start (pos=0), mid-page (pos=1, pos=2), and next-page start (pos=256).
    const int32_t steps[4] = {0, 1, 2, 256};
    for (int st = 0; st < 4; ++st) {
        fill_rand_f16(h_q0, rng, -1.0f, 1.0f);
        fill_rand_f16(h_k0, rng, -1.0f, 1.0f);
        CUDA_CHECK(cudaMemcpy(d_q_ref, h_q0.data(), h_q0.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k_ref, h_k0.data(), h_k0.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q_got, h_q0.data(), h_q0.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k_got, h_k0.data(), h_k0.size() * sizeof(half), cudaMemcpyHostToDevice));
        std::vector<int32_t> h_pos(bsz, steps[st]);
        CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        ES_CHECK(es_qk_norm_rope_kv_append_v3(
            d_q_ref, d_k_ref, d_v, d_qw, d_kw, d_pos, d_bt, nullptr, max_blocks,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            bsz, num_q_heads, num_kv_heads, head_dim, page_size, 0, head_dim,
            10000000.0f, 1.0f, 1.0f, 32768.0f, 1e-6f, 1,
            nullptr, nullptr, 0, nullptr));
        ES_CHECK(es_qsa_stage_and_pool_v2(
            d_k_ref, d_pool_ref, d_pos, d_slots, bsz, 1, max_blocks, num_kv_heads, head_dim, page_size, nullptr));

        ES_CHECK(es_qk_norm_rope_kv_append_v3(
            d_q_got, d_k_got, d_v, d_qw, d_kw, d_pos, d_bt, nullptr, max_blocks,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            bsz, num_q_heads, num_kv_heads, head_dim, page_size, 0, head_dim,
            10000000.0f, 1.0f, 1.0f, 32768.0f, 1e-6f, 1,
            d_pool_got, d_slots, max_blocks, nullptr));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> h_ref(pool_elems), h_got(pool_elems);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_pool_ref, pool_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_pool_got, pool_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    int mismatches = 0;
    for (size_t i = 0; i < pool_elems; ++i) {
        if (h_ref[i] != h_got[i]) ++mismatches;
    }

    CudaTimer timer;
    float us_v3 = timer.measure_us([&]() {
        ES_CHECK(es_qk_norm_rope_kv_append_v3(
            d_q_got, d_k_got, d_v, d_qw, d_kw, d_pos, d_bt, nullptr, max_blocks,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            bsz, num_q_heads, num_kv_heads, head_dim, page_size, 0, head_dim,
            10000000.0f, 1.0f, 1.0f, 32768.0f, 1e-6f, 1,
            d_pool_got, d_slots, max_blocks, nullptr));
    }, args.warmup, args.iters);

    bool pass = (mismatches == 0);
    report_case("qk_norm_rope_kv_append_v3_fused_qsa_pool", pass,
                (float)mismatches, (float)mismatches, us_v3,
                (double)(bsz * (num_q_heads + num_kv_heads) * head_dim * 2), 0.0, fails);

    CUDA_CHECK(cudaFree(d_q_ref)); CUDA_CHECK(cudaFree(d_k_ref));
    CUDA_CHECK(cudaFree(d_q_got)); CUDA_CHECK(cudaFree(d_k_got));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_qw));
    CUDA_CHECK(cudaFree(d_kw));
    CUDA_CHECK(cudaFree(d_pool_ref)); CUDA_CHECK(cudaFree(d_pool_got));
    CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_slots));
    CUDA_CHECK(cudaFree(d_bt));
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
    std::printf("=== test_kv_sealkv_fa2_photon (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    run_sealkv_seal_mirror_roundtrip(args, fails);
    run_nvfp4_dequant_kmean_and_kvarn_test(args, fails);
    run_nvfp4_decode_case(64, args, fails);
    run_nvfp4_decode_case(4096, args, fails);
    run_nvfp4_decode_case(32768, args, fails);

    const int32_t ql = args.bench ? 512 : 256;
    run_fa2_prefill_case(128, ql, ql, 0, args, fails);
    run_fa2_prefill_case(256, ql, ql + 128, 128, args, fails);
    run_triangle_mix_prefill_case(
        "triangle_br64_q1024_hd128",
        1024, 128, 8, 2, 128, 256, 128, 512, 64, args, fails);
    run_triangle_mix_prefill_case(
        "triangle_br128_q4096_hd256",
        4096, 256, 16, 4, 128, 512, 256, 2048, 128, args, fails);
    run_photon_case(args, fails);
    run_qk_norm_rope_kv_append_v3_fused_qsa_test(args, fails);
    run_kv_law33_poison_roofline_sabotage(fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
