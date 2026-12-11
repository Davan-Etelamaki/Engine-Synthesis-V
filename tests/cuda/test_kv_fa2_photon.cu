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
    CUDA_CHECK(cudaFree(d_seqlens)); CUDA_CHECK(cudaFree(d_bt)); CUDA_CHECK(cudaFree(d_rids));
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

    CUDA_CHECK(cudaFree(d_q));      CUDA_CHECK(cudaFree(d_fp16));  CUDA_CHECK(cudaFree(d_kmean));
    CUDA_CHECK(cudaFree(d_knv));    CUDA_CHECK(cudaFree(d_vnv));
    CUDA_CHECK(cudaFree(d_ksc));    CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_pslot));  CUDA_CHECK(cudaFree(d_pids));
    CUDA_CHECK(cudaFree(d_seqlens)); CUDA_CHECK(cudaFree(d_bt));   CUDA_CHECK(cudaFree(d_rids));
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

    CUDA_CHECK(cudaFree(d_q));  CUDA_CHECK(cudaFree(d_kf)); CUDA_CHECK(cudaFree(d_vf));
    CUDA_CHECK(cudaFree(d_kc)); CUDA_CHECK(cudaFree(d_vc)); CUDA_CHECK(cudaFree(d_out));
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

    CUDA_CHECK(cudaFree(d_fp16));   CUDA_CHECK(cudaFree(d_kmean)); CUDA_CHECK(cudaFree(d_kmean_zero));
    CUDA_CHECK(cudaFree(d_kstd));   CUDA_CHECK(cudaFree(d_kflat)); CUDA_CHECK(cudaFree(d_vflat));
    CUDA_CHECK(cudaFree(d_kflat_null));
    CUDA_CHECK(cudaFree(d_knv));    CUDA_CHECK(cudaFree(d_vnv));
    CUDA_CHECK(cudaFree(d_ksc));    CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_pslot));  CUDA_CHECK(cudaFree(d_pids));  CUDA_CHECK(cudaFree(d_bt));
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

    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_k)); CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_out_dense)); CUDA_CHECK(cudaFree(d_out_tri)); CUDA_CHECK(cudaFree(d_ref_mid));
}

void run_uniprefill_compact_and_indexed_kv_test(const TestArgs& args, int& fails) {
    Xorshift32 rng(0x9A1Fu);
    const int32_t rows = 512;
    const int32_t block_size = 64;
    const int32_t n_blocks = rows / block_size;  // 8
    const int32_t sink_blocks = 1;
    const int32_t tail_blocks = 1;
    const float keep_ratio = 0.5f;               // keeps 4 blocks: {0, 3, 5, 7} -> 256 rows
    const int32_t num_q_heads = 16;
    const int32_t num_kv_heads = 4;
    const int32_t head_dim = 128;
    const int32_t hidden_dim = 256;
    const int32_t hc_mult = 4;
    const int32_t page_size = 16;
    const int32_t num_pages = rows / page_size;  // 32
    const float sm_scale = 1.0f / std::sqrt((float)head_dim);

    // Craft Q, K, V so middle blocks 3 and 5 get the highest attention mass.
    std::vector<half> h_q((size_t)rows * num_q_heads * head_dim);
    std::vector<half> h_k((size_t)rows * num_kv_heads * head_dim);
    std::vector<half> h_v((size_t)rows * num_kv_heads * head_dim);
    fill_rand_f16(h_q, rng, -0.15f, 0.15f);
    fill_rand_f16(h_k, rng, -0.15f, 0.15f);
    fill_rand_f16(h_v, rng, -0.4f, 0.4f);

    for (int t = 0; t < rows; ++t) {
        int blk = t / block_size;
        for (int qh = 0; qh < num_q_heads; ++qh) {
            for (int d = 0; d < 32; ++d) {
                h_q[((size_t)t * num_q_heads + qh) * head_dim + d] = f32_to_f16(0.6f);
            }
        }
        float k_sig = -0.3f;
        if (blk == 0) k_sig = 1.0f;       // attention sink at block 0
        else if (blk == 3) k_sig = 1.5f;  // salient middle block 3
        else if (blk == 5) k_sig = 1.8f;  // salient middle block 5
        for (int kvh = 0; kvh < num_kv_heads; ++kvh) {
            for (int d = 0; d < 32; ++d) {
                h_k[((size_t)t * num_kv_heads + kvh) * head_dim + d] = f32_to_f16(k_sig);
            }
        }
    }

    half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out_dense = nullptr, *d_out_scored = nullptr;
    float* d_scores = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out_dense, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out_scored, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_scores, (size_t)n_blocks * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_scores, 0, (size_t)n_blocks * sizeof(float)));

    ES_CHECK(es_flash_attn_prefill_flat_f16(
        d_q, d_k, d_v, d_out_dense, rows, rows, num_q_heads, num_kv_heads, head_dim, sm_scale, 0, nullptr));
    ES_CHECK(es_flash_attn_prefill_scored_f16(
        d_q, d_k, d_v, d_out_scored, rows, rows, num_q_heads, num_kv_heads, head_dim, sm_scale, 0, d_scores, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_dense(h_q.size()), h_scored(h_q.size());
    std::vector<float> h_scores((size_t)n_blocks, 0.0f);
    CUDA_CHECK(cudaMemcpy(h_dense.data(), d_out_dense, h_dense.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_scored.data(), d_out_scored, h_scored.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_scores.data(), d_scores, h_scores.size() * sizeof(float), cudaMemcpyDeviceToHost));

    float scored_max_err = 0.0f;
    for (size_t i = 0; i < h_dense.size(); ++i) {
        scored_max_err = std::max(scored_max_err, std::fabs(f16_to_f32(h_scored[i]) - f16_to_f32(h_dense[i])));
    }
    bool scores_ok = (scored_max_err < 1e-5f);
    for (int b : {1, 2, 4, 6}) {
        if (!(h_scores[3] > h_scores[b] && h_scores[5] > h_scores[b])) scores_ok = false;
    }

    // Compact streams_f32 and d_positions in-place.
    const int64_t row_stride = (int64_t)hc_mult * hidden_dim;
    std::vector<float> h_streams_orig((size_t)rows * (size_t)row_stride);
    std::vector<int32_t> h_pos_orig((size_t)rows);
    for (int r = 0; r < rows; ++r) {
        h_pos_orig[r] = r;
        for (int64_t c = 0; c < row_stride; ++c) {
            h_streams_orig[(size_t)r * (size_t)row_stride + (size_t)c] = (float)r * 1000.0f + (float)c * 0.01f;
        }
    }

    float* d_streams = nullptr;
    int32_t* d_pos = nullptr;
    CUDA_CHECK(cudaMalloc(&d_streams, h_streams_orig.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pos, h_pos_orig.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_streams, h_streams_orig.data(), h_streams_orig.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos_orig.data(), h_pos_orig.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    int32_t kept_rows = -1;
    CudaTimer timer;
    // Measure compaction latency on a fresh copy each iter is not needed for quick correctness;
    // run once for exact verification, then time on streams_f32.
    ES_CHECK(es_uniprefill_select_and_compact_f32(
        d_scores, d_streams, d_pos, &kept_rows,
        rows, hidden_dim, hc_mult, block_size, sink_blocks, tail_blocks, keep_ratio, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_streams_out((size_t)rows * (size_t)row_stride);
    std::vector<int32_t> h_pos_out((size_t)rows);
    CUDA_CHECK(cudaMemcpy(h_streams_out.data(), d_streams, h_streams_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_pos_out.data(), d_pos, h_pos_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    const int32_t expected_blocks[4] = {0, 3, 5, 7};
    bool compact_ok = (kept_rows == 256);
    float stream_max_err = 0.0f;
    if (compact_ok) {
        for (int db = 0; db < 4; ++db) {
            int sb = expected_blocks[db];
            for (int r = 0; r < block_size; ++r) {
                int dst_row = db * block_size + r;
                int src_row = sb * block_size + r;
                if (h_pos_out[dst_row] != src_row) compact_ok = false;
                if (dst_row > 0 && h_pos_out[dst_row] <= h_pos_out[dst_row - 1]) compact_ok = false;
                for (int64_t c = 0; c < row_stride; ++c) {
                    float diff = std::fabs(
                        h_streams_out[(size_t)dst_row * (size_t)row_stride + (size_t)c] -
                        h_streams_orig[(size_t)src_row * (size_t)row_stride + (size_t)c]);
                    stream_max_err = std::max(stream_max_err, diff);
                }
            }
        }
    }
    if (stream_max_err != 0.0f) compact_ok = false;

    float us_compact = timer.measure_us([&]() {
        int32_t kr_tmp = 0;
        ES_CHECK(es_uniprefill_select_and_compact_f32(
            d_scores, d_streams, nullptr, &kr_tmp,
            rows, hidden_dim, hc_mult, block_size, sink_blocks, tail_blocks, keep_ratio, nullptr));
    }, args.warmup, args.iters);

    // Indexed NVFP4 KV append for the 256 compacted rows at their original logical positions.
    std::vector<half> h_k_comp((size_t)kept_rows * num_kv_heads * head_dim);
    std::vector<half> h_v_comp((size_t)kept_rows * num_kv_heads * head_dim);
    for (int t = 0; t < kept_rows; ++t) {
        int src_r = h_pos_out[t];
        for (int h = 0; h < num_kv_heads; ++h) {
            for (int d = 0; d < head_dim; ++d) {
                size_t dst_i = ((size_t)t * num_kv_heads + h) * head_dim + d;
                size_t src_i = ((size_t)src_r * num_kv_heads + h) * head_dim + d;
                h_k_comp[dst_i] = h_k[src_i];
                h_v_comp[dst_i] = h_v[src_i];
            }
        }
    }

    const size_t nv_bytes = (size_t)num_pages * page_size * num_kv_heads * (head_dim / 2);
    const size_t sc_bytes = (size_t)num_pages * page_size * num_kv_heads * (head_dim / 16);
    const size_t flat_elems = (size_t)rows * num_kv_heads * head_dim;

    half *d_kc = nullptr, *d_vc = nullptr, *d_kflat = nullptr, *d_vflat = nullptr;
    uint8_t *d_knv = nullptr, *d_vnv = nullptr;
    __nv_fp8_e4m3 *d_ksc = nullptr, *d_vsc = nullptr;
    int32_t *d_bt = nullptr, *d_pslot = nullptr, *d_seqlens = nullptr, *d_rids = nullptr;

    CUDA_CHECK(cudaMalloc(&d_kc, h_k_comp.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_vc, h_v_comp.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_knv, nv_bytes));
    CUDA_CHECK(cudaMalloc(&d_vnv, nv_bytes));
    CUDA_CHECK(cudaMalloc(&d_ksc, sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_vsc, sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_kflat, flat_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_vflat, flat_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bt, (size_t)num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pslot, (size_t)num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seqlens, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rids, sizeof(int32_t)));

    CUDA_CHECK(cudaMemset(d_knv, 0, nv_bytes));
    CUDA_CHECK(cudaMemset(d_vnv, 0, nv_bytes));
    CUDA_CHECK(cudaMemset(d_ksc, 0, sc_bytes));
    CUDA_CHECK(cudaMemset(d_vsc, 0, sc_bytes));
    CUDA_CHECK(cudaMemcpy(d_kc, h_k_comp.data(), h_k_comp.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vc, h_v_comp.data(), h_v_comp.size() * sizeof(half), cudaMemcpyHostToDevice));
    std::vector<int32_t> h_bt(num_pages), h_sealed(num_pages, -1);
    for (int p = 0; p < num_pages; ++p) h_bt[p] = p;
    int32_t h_zero = 0;
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), (size_t)num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_sealed.data(), (size_t)num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seqlens, &h_zero, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rids, &h_zero, sizeof(int32_t), cudaMemcpyHostToDevice));

    EsGraphDesc desc = {};
    desc.active_rows = 1;
    desc.bucket_rows = 1;
    desc.max_seq_pages = num_pages;
    desc.extra_tokens = kept_rows;
    desc.d_cache_seqlens = d_seqlens;
    desc.d_block_table = d_bt;
    desc.d_row_ids = d_rids;

    ES_CHECK(es_kv_append_nvfp4_indexed(
        d_kc, d_vc, d_knv, d_ksc, nullptr, d_vnv, d_vsc, &desc, d_pos,
        num_kv_heads, head_dim, page_size, nullptr));
    ES_CHECK(es_nvfp4_dequant_kv_layer_f16_kvarn(
        d_knv, d_ksc, nullptr, nullptr, d_vnv, d_vsc,
        nullptr, nullptr, d_bt, d_pslot, d_kflat, d_vflat,
        rows, num_kv_heads, head_dim, page_size, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_kflat(flat_elems), h_vflat(flat_elems);
    CUDA_CHECK(cudaMemcpy(h_kflat.data(), d_kflat, flat_elems * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vflat.data(), d_vflat, flat_elems * sizeof(half), cudaMemcpyDeviceToHost));

    // Verify kept positions match quantized K/V and pruned positions remain exactly zero.
    std::vector<bool> is_kept((size_t)rows, false);
    for (int t = 0; t < kept_rows; ++t) is_kept[h_pos_out[t]] = true;

    std::vector<half> kept_k_out, kept_v_out;
    std::vector<float> kept_k_ref, kept_v_ref;
    kept_k_out.reserve(h_k_comp.size());
    kept_v_out.reserve(h_v_comp.size());
    kept_k_ref.reserve(h_k_comp.size());
    kept_v_ref.reserve(h_v_comp.size());

    float pruned_max_nz = 0.0f;
    for (int r = 0; r < rows; ++r) {
        size_t base = (size_t)r * num_kv_heads * head_dim;
        size_t n = (size_t)num_kv_heads * head_dim;
        if (is_kept[r]) {
            for (size_t i = 0; i < n; ++i) {
                kept_k_out.push_back(h_kflat[base + i]);
                kept_v_out.push_back(h_vflat[base + i]);
                kept_k_ref.push_back(f16_to_f32(h_k[base + i]));
                kept_v_ref.push_back(f16_to_f32(h_v[base + i]));
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                pruned_max_nz = std::max(pruned_max_nz, std::fabs(f16_to_f32(h_kflat[base + i])));
                pruned_max_nz = std::max(pruned_max_nz, std::fabs(f16_to_f32(h_vflat[base + i])));
            }
        }
    }
    ErrStats err_k = compute_err_f16(kept_k_out.data(), kept_k_ref.data(), kept_k_out.size());
    ErrStats err_v = compute_err_f16(kept_v_out.data(), kept_v_ref.data(), kept_v_out.size());
    bool kv_ok = (err_k.rel_l2 < 0.16f && err_v.rel_l2 < 0.16f && pruned_max_nz == 0.0f);

    std::printf("  [UniPrefill scored+compact+indexed_kv] scores_b3=%.1f scores_b5=%.1f (bg_b2=%.1f) | "
                "kept_rows=%d compact_err=%.1e | kv_k_rel=%.4f kv_v_rel=%.4f pruned_nz=%.1e\n",
                h_scores[3], h_scores[5], h_scores[2], kept_rows, stream_max_err,
                err_k.rel_l2, err_v.rel_l2, pruned_max_nz);

    bool pass = (scores_ok && compact_ok && kv_ok);
    double bytes = (double)(kept_rows * row_stride) * 8.0;
    report_case("uniprefill_scored_compact_indexed_kv", pass,
                std::max(scored_max_err, std::max(stream_max_err, pruned_max_nz)),
                std::max(err_k.rel_l2, err_v.rel_l2), us_compact, bytes, 0.0, fails);

    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_k)); CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_out_dense)); CUDA_CHECK(cudaFree(d_out_scored)); CUDA_CHECK(cudaFree(d_scores));
    CUDA_CHECK(cudaFree(d_streams)); CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_kc)); CUDA_CHECK(cudaFree(d_vc));
    CUDA_CHECK(cudaFree(d_knv)); CUDA_CHECK(cudaFree(d_vnv));
    CUDA_CHECK(cudaFree(d_ksc)); CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_kflat)); CUDA_CHECK(cudaFree(d_vflat));
    CUDA_CHECK(cudaFree(d_bt)); CUDA_CHECK(cudaFree(d_pslot));
    CUDA_CHECK(cudaFree(d_seqlens)); CUDA_CHECK(cudaFree(d_rids));
}

void run_qsa_v2_v3_multislot_needle_test(const TestArgs& args, int& fails) {
    Xorshift32 rng(0x05A3u);
    const int32_t bsz = 2;
    const int32_t num_slots = 4;
    const int32_t h_slots[2] = {2, 0};  // swapped, non-contiguous; slots 1 and 3 untouched
    const int32_t num_q_heads = 16;
    const int32_t num_kv_heads = 4;
    const int32_t head_dim = 256;
    const int32_t page_size = 16;
    const int32_t n_pages = 32;
    const int32_t max_blocks = 40;
    const int32_t topk_n = 8;
    const int32_t prefill_tokens = n_pages * page_size - 1;  // 511
    const int32_t needle_page_b0 = 13;
    const int32_t needle_page_b1 = 21;
    const int32_t needle_kvh = 3;
    const int32_t needle_dim = 192;  // per_h=16, d_step=16 -> j=12 -> c=3*16+12=60

    std::vector<half> h_k_prefill((size_t)bsz * prefill_tokens * num_kv_heads * head_dim);
    std::vector<half> h_k_decode((size_t)bsz * 1 * num_kv_heads * head_dim);
    std::vector<half> h_q((size_t)bsz * num_q_heads * head_dim);
    fill_rand_f16(h_k_prefill, rng, -0.1f, 0.1f);
    fill_rand_f16(h_k_decode, rng, -0.1f, 0.1f);
    fill_rand_f16(h_q, rng, -0.1f, 0.1f);

    // Plant needle for b=0 (slot 2) at page 13, token 5, KV head 3, dim 192 (positive)
    {
        int32_t tok = needle_page_b0 * page_size + 5;
        size_t k_idx = (((size_t)0 * prefill_tokens + tok) * num_kv_heads + needle_kvh) * head_dim + needle_dim;
        h_k_prefill[k_idx] = f32_to_f16(6.0f);
        int32_t qh = needle_kvh * (num_q_heads / num_kv_heads) + 2;
        size_t q_idx = ((size_t)0 * num_q_heads + qh) * head_dim + needle_dim;
        h_q[q_idx] = f32_to_f16(4.0f);
    }
    // Plant needle for b=1 (slot 0) at page 21, token 9, KV head 3, dim 192 (negative -> tests min envelope)
    {
        int32_t tok = needle_page_b1 * page_size + 9;
        size_t k_idx = (((size_t)1 * prefill_tokens + tok) * num_kv_heads + needle_kvh) * head_dim + needle_dim;
        h_k_prefill[k_idx] = f32_to_f16(-6.0f);
        int32_t qh = needle_kvh * (num_q_heads / num_kv_heads) + 1;
        size_t q_idx = ((size_t)1 * num_q_heads + qh) * head_dim + needle_dim;
        h_q[q_idx] = f32_to_f16(-4.0f);
    }

    const size_t pool_elems = (size_t)num_slots * max_blocks * 128;
    const half sentinel = f32_to_f16(7.25f);
    std::vector<half> h_pool_init(pool_elems, sentinel);

    half *d_k_pre = nullptr, *d_k_dec = nullptr, *d_q = nullptr, *d_pool = nullptr;
    int32_t *d_seqlens = nullptr, *d_slots = nullptr, *d_topk = nullptr;
    CUDA_CHECK(cudaMalloc(&d_k_pre, h_k_prefill.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_dec, h_k_decode.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_pool, pool_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_seqlens, (size_t)bsz * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_slots, (size_t)bsz * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk, (size_t)bsz * topk_n * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_k_pre, h_k_prefill.data(), h_k_prefill.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_dec, h_k_decode.data(), h_k_decode.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pool, h_pool_init.data(), pool_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, h_slots, (size_t)bsz * sizeof(int32_t), cudaMemcpyHostToDevice));

    int32_t h_seq0[2] = {0, 0};
    CUDA_CHECK(cudaMemcpy(d_seqlens, h_seq0, (size_t)bsz * sizeof(int32_t), cudaMemcpyHostToDevice));
    ES_CHECK(es_qsa_stage_and_pool_v2(
        d_k_pre, d_pool, d_seqlens, d_slots, bsz, prefill_tokens, max_blocks,
        num_kv_heads, head_dim, page_size, nullptr));

    int32_t h_seq_dec[2] = {prefill_tokens, prefill_tokens};
    CUDA_CHECK(cudaMemcpy(d_seqlens, h_seq_dec, (size_t)bsz * sizeof(int32_t), cudaMemcpyHostToDevice));
    ES_CHECK(es_qsa_stage_and_pool_v2(
        d_k_dec, d_pool, d_seqlens, d_slots, bsz, 1, max_blocks,
        num_kv_heads, head_dim, page_size, nullptr));

    ES_CHECK(es_qsa_topk_v3(
        d_q, d_pool, d_seqlens, d_slots, d_topk, bsz, max_blocks,
        num_q_heads, num_kv_heads, head_dim, page_size, topk_n, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_pool_out(pool_elems);
    std::vector<int32_t> h_topk((size_t)bsz * topk_n, -1);
    CUDA_CHECK(cudaMemcpy(h_pool_out.data(), d_pool, pool_elems * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_topk.data(), d_topk, h_topk.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    // Verify untouched slots 1 and 3 have zero corruption.
    bool slot_clean = true;
    for (int s : {1, 3}) {
        size_t base = (size_t)s * max_blocks * 128;
        for (size_t i = 0; i < (size_t)max_blocks * 128; ++i) {
            if (f16_to_f32(h_pool_out[base + i]) != f16_to_f32(sentinel)) {
                slot_clean = false;
                break;
            }
        }
    }

    auto has_page = [&](int b, int32_t target) -> bool {
        for (int k = 0; k < topk_n; ++k) {
            if (h_topk[(size_t)b * topk_n + k] == target) return true;
        }
        return false;
    };
    auto is_sorted_strict = [&](int b) -> bool {
        for (int k = 1; k < topk_n; ++k) {
            if (h_topk[(size_t)b * topk_n + k] <= h_topk[(size_t)b * topk_n + k - 1]) return false;
        }
        return h_topk[(size_t)b * topk_n + 0] == 0 && h_topk[(size_t)b * topk_n + topk_n - 1] == n_pages - 1;
    };

    bool b0_ok = is_sorted_strict(0) && has_page(0, 0) && has_page(0, n_pages - 2) &&
                 has_page(0, n_pages - 1) && has_page(0, needle_page_b0);
    bool b1_ok = is_sorted_strict(1) && has_page(1, 0) && has_page(1, n_pages - 2) &&
                 has_page(1, n_pages - 1) && has_page(1, needle_page_b1);

    CudaTimer timer;
    float us_pool = timer.measure_us([&]() {
        ES_CHECK(es_qsa_stage_and_pool_v2(
            d_k_dec, d_pool, d_seqlens, d_slots, bsz, 1, max_blocks,
            num_kv_heads, head_dim, page_size, nullptr));
    }, args.warmup, args.iters);
    float us_topk = timer.measure_us([&]() {
        ES_CHECK(es_qsa_topk_v3(
            d_q, d_pool, d_seqlens, d_slots, d_topk, bsz, max_blocks,
            num_q_heads, num_kv_heads, head_dim, page_size, topk_n, nullptr));
    }, args.warmup, args.iters);

    std::printf("  [QSA v2/v3 multi-slot] slot_clean=%d b0_needle(p%d)=%d b1_needle(p%d)=%d | "
                "pool_dec=%.1fus topk_v3=%.1fus\n",
                (int)slot_clean, needle_page_b0, (int)b0_ok, needle_page_b1, (int)b1_ok,
                us_pool, us_topk);

    bool pass = slot_clean && b0_ok && b1_ok;
    report_case("qsa_v2_v3_multislot_needle_kvh3_d192", pass,
                pass ? 0.0f : 1.0f, pass ? 0.0f : 1.0f, us_topk, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_k_pre)); CUDA_CHECK(cudaFree(d_k_dec));
    CUDA_CHECK(cudaFree(d_q));     CUDA_CHECK(cudaFree(d_pool));
    CUDA_CHECK(cudaFree(d_seqlens)); CUDA_CHECK(cudaFree(d_slots));
    CUDA_CHECK(cudaFree(d_topk));
}

void run_photon_tail_and_select_pages_test(const TestArgs& args, int& fails) {
    Xorshift32 rng(0xF070u);

    // Part A: es_photon_tail_append_f16 ring wrap-around correctness
    const int32_t tail_cap = 64;
    const int32_t num_kv_heads = 4;
    const int32_t head_dim = 256;
    const int32_t row_elems = num_kv_heads * head_dim;
    const int32_t total_rows = 100;  // 0..63 then 64..99 wraps over slots 0..35

    std::vector<half> h_k_all((size_t)total_rows * row_elems);
    std::vector<half> h_v_all((size_t)total_rows * row_elems);
    fill_rand_f16(h_k_all, rng, -2.0f, 2.0f);
    fill_rand_f16(h_v_all, rng, -2.0f, 2.0f);

    std::vector<int32_t> h_pos1(64), h_pos2(36);
    for (int i = 0; i < 64; ++i) h_pos1[i] = i;
    for (int i = 0; i < 36; ++i) h_pos2[i] = 64 + i;

    half *d_k_new = nullptr, *d_v_new = nullptr, *d_k_ring = nullptr, *d_v_ring = nullptr;
    int32_t *d_pos1 = nullptr, *d_pos2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_k_new, h_k_all.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v_new, h_v_all.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_ring, (size_t)tail_cap * row_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v_ring, (size_t)tail_cap * row_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_pos1, 64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pos2, 36 * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_k_new, h_k_all.data(), h_k_all.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_new, h_v_all.data(), h_v_all.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos1, h_pos1.data(), 64 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos2, h_pos2.data(), 36 * sizeof(int32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_photon_tail_append_f16(
        d_k_new, d_v_new, d_k_ring, d_v_ring, d_pos1, 64, tail_cap, num_kv_heads, head_dim, nullptr));
    ES_CHECK(es_photon_tail_append_f16(
        d_k_new + (size_t)64 * row_elems, d_v_new + (size_t)64 * row_elems,
        d_k_ring, d_v_ring, d_pos2, 36, tail_cap, num_kv_heads, head_dim, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_k_ring((size_t)tail_cap * row_elems);
    std::vector<half> h_v_ring((size_t)tail_cap * row_elems);
    CUDA_CHECK(cudaMemcpy(h_k_ring.data(), d_k_ring, h_k_ring.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_v_ring.data(), d_v_ring, h_v_ring.size() * sizeof(half), cudaMemcpyDeviceToHost));

    float ring_max_err = 0.0f;
    for (int s = 0; s < tail_cap; ++s) {
        int expected_row = (s < 36) ? (64 + s) : s;
        for (int i = 0; i < row_elems; ++i) {
            float ek = std::fabs(f16_to_f32(h_k_ring[(size_t)s * row_elems + i]) -
                                 f16_to_f32(h_k_all[(size_t)expected_row * row_elems + i]));
            float ev = std::fabs(f16_to_f32(h_v_ring[(size_t)s * row_elems + i]) -
                                 f16_to_f32(h_v_all[(size_t)expected_row * row_elems + i]));
            ring_max_err = std::max(ring_max_err, std::max(ek, ev));
        }
    }

    CudaTimer timer;
    float us_append = timer.measure_us([&]() {
        ES_CHECK(es_photon_tail_append_f16(
            d_k_new, d_v_new, d_k_ring, d_v_ring, d_pos1, 1, tail_cap, num_kv_heads, head_dim, nullptr));
    }, args.warmup, args.iters);

    bool ring_ok = (ring_max_err == 0.0f);
    report_case("photon_tail_append_ring_wrap", ring_ok, ring_max_err, ring_max_err, us_append,
                (double)(2 * row_elems * sizeof(half)), 0.0, fails);

    CUDA_CHECK(cudaFree(d_k_new)); CUDA_CHECK(cudaFree(d_v_new));
    CUDA_CHECK(cudaFree(d_k_ring)); CUDA_CHECK(cudaFree(d_v_ring));
    CUDA_CHECK(cudaFree(d_pos1)); CUDA_CHECK(cudaFree(d_pos2));

    // Part B: es_photon_select_pages_f16 40-page (10,240-tok) coarse-to-fine needle page recall
    const int32_t num_pages = 40;
    const int32_t page_size = 256;
    const int32_t seqlen = num_pages * page_size;  // 10,240
    const int32_t chunk_size = 16;
    const int32_t coarse_len = seqlen / chunk_size;  // 640
    const int32_t num_q_heads = 16;
    const int32_t topk_pages = 16;
    const int32_t needle_p1 = 17;
    const int32_t needle_p2 = 29;

    std::vector<half> h_q((size_t)num_q_heads * head_dim);
    std::vector<half> h_kc((size_t)coarse_len * num_kv_heads * head_dim);
    fill_rand_f16(h_q, rng, -0.1f, 0.1f);
    fill_rand_f16(h_kc, rng, -0.1f, 0.1f);

    // Plant needle 1 in page 17 (chunk 17*16+7) at KV head 2 aligned with Q head 11 (2*4+3)
    {
        int32_t c = needle_p1 * (page_size / chunk_size) + 7;
        int32_t kh = 2;
        int32_t qh = kh * (num_q_heads / num_kv_heads) + 3;
        for (int d = 0; d < 32; ++d) {
            h_kc[((size_t)c * num_kv_heads + kh) * head_dim + d] = f32_to_f16(2.5f);
            h_q[(size_t)qh * head_dim + d] = f32_to_f16(2.5f);
        }
    }
    // Plant needle 2 in page 29 (chunk 29*16+3) at KV head 0 aligned with Q head 1
    {
        int32_t c = needle_p2 * (page_size / chunk_size) + 3;
        int32_t kh = 0;
        int32_t qh = kh * (num_q_heads / num_kv_heads) + 1;
        for (int d = 64; d < 96; ++d) {
            h_kc[((size_t)c * num_kv_heads + kh) * head_dim + d] = f32_to_f16(-2.5f);
            h_q[(size_t)qh * head_dim + d] = f32_to_f16(-2.5f);
        }
    }

    half *d_q = nullptr, *d_kc = nullptr;
    int32_t *d_seq = nullptr, *d_pages = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kc, h_kc.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_seq, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pages, (size_t)topk_pages * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seq, &seqlen, sizeof(int32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_photon_select_pages_f16(
        d_q, d_kc, d_seq, d_pages, coarse_len, chunk_size, page_size,
        num_q_heads, num_kv_heads, head_dim, topk_pages, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> h_pages((size_t)topk_pages, -1);
    CUDA_CHECK(cudaMemcpy(h_pages.data(), d_pages, h_pages.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    auto has_pg = [&](int32_t target) -> bool {
        for (int k = 0; k < topk_pages; ++k) {
            if (h_pages[k] == target) return true;
        }
        return false;
    };
    bool sorted_ok = (h_pages[0] == 0 && h_pages[topk_pages - 1] == num_pages - 1);
    for (int k = 1; k < topk_pages; ++k) {
        if (h_pages[k] <= h_pages[k - 1] || h_pages[k] >= num_pages) sorted_ok = false;
    }
    bool recall_ok = sorted_ok && has_pg(0) && has_pg(num_pages - 2) && has_pg(num_pages - 1) &&
                     has_pg(needle_p1) && has_pg(needle_p2);

    // Also verify n_pages <= topk_pages padding behavior (10 pages -> 0..9 + six -1s)
    int32_t short_seq = 10 * page_size;
    CUDA_CHECK(cudaMemcpy(d_seq, &short_seq, sizeof(int32_t), cudaMemcpyHostToDevice));
    ES_CHECK(es_photon_select_pages_f16(
        d_q, d_kc, d_seq, d_pages, 10 * (page_size / chunk_size), chunk_size, page_size,
        num_q_heads, num_kv_heads, head_dim, topk_pages, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int32_t> h_short((size_t)topk_pages, -99);
    CUDA_CHECK(cudaMemcpy(h_short.data(), d_pages, h_short.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    bool pad_ok = true;
    for (int k = 0; k < topk_pages; ++k) {
        int32_t exp = (k < 10) ? k : -1;
        if (h_short[k] != exp) pad_ok = false;
    }

    CUDA_CHECK(cudaMemcpy(d_seq, &seqlen, sizeof(int32_t), cudaMemcpyHostToDevice));
    float us_sel = timer.measure_us([&]() {
        ES_CHECK(es_photon_select_pages_f16(
            d_q, d_kc, d_seq, d_pages, coarse_len, chunk_size, page_size,
            num_q_heads, num_kv_heads, head_dim, topk_pages, nullptr));
    }, args.warmup, args.iters);

    std::printf("  [PHOTON select_pages 40p/10240tok] sorted=%d p17=%d p29=%d frontier=%d pad_ok=%d | "
                "select_us=%.1fus\n",
                (int)sorted_ok, (int)has_pg(needle_p1), (int)has_pg(needle_p2),
                (int)(has_pg(num_pages - 2) && has_pg(num_pages - 1)), (int)pad_ok, us_sel);

    bool sel_pass = recall_ok && pad_ok;
    report_case("photon_select_pages_40p_needle_recall", sel_pass,
                sel_pass ? 0.0f : 1.0f, sel_pass ? 0.0f : 1.0f, us_sel,
                (double)(h_kc.size() * sizeof(half)), 0.0, fails);

    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_kc));
    CUDA_CHECK(cudaFree(d_seq)); CUDA_CHECK(cudaFree(d_pages));
}

// Batched 1-page unique-suffix NVFP4 attention kernel for Hydragen end-to-end benchmark.
// Grid: (B, num_kv_heads), Block: 128 (4 warps, 1 warp per GQA query head for gqa=4).
__global__ void hydragen_batched_suffix_1page_nvfp4_kernel(
    const half* __restrict__ q_f16,
    const uint8_t* __restrict__ k_nvfp4,
    const __nv_fp8_e4m3* __restrict__ k_scales,
    const half* __restrict__ k_mean,
    const uint8_t* __restrict__ v_nvfp4,
    const __nv_fp8_e4m3* __restrict__ v_scales,
    const int32_t* __restrict__ suffix_page_ids,
    int suffix_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int page_size,
    float sm_scale,
    half* __restrict__ o_sfx_f16,
    float* __restrict__ lse_sfx_f32)
{
    int b = (int)blockIdx.x;
    int kvh = (int)blockIdx.y;
    int gqa_group = num_q_heads / num_kv_heads;
    int warp_id = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    if (warp_id >= gqa_group) return;

    int qh = kvh * gqa_group + warp_id;
    int phys = suffix_page_ids[b];
    int d_base = lane * 4;

    const half* q_ptr = q_f16 + ((int64_t)b * num_q_heads + qh) * head_dim;
    const half* km_ptr = k_mean ? (k_mean + ((int64_t)phys * num_kv_heads + kvh) * head_dim) : nullptr;
    float qv[4], oa[4] = {0.f, 0.f, 0.f, 0.f};
    float q_km_dot = 0.f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        qv[e] = __half2float(q_ptr[d_base + e]);
        if (km_ptr) q_km_dot = fmaf(qv[e], __half2float(km_ptr[d_base + e]), q_km_dot);
    }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) q_km_dot += __shfl_xor_sync(0xFFFFFFFFu, q_km_dot, m);

    int blocks_per_head = head_dim >> 4;
    int64_t tok_pk_stride = (int64_t)num_kv_heads * (head_dim >> 1);
    int64_t tok_sc_stride = (int64_t)num_kv_heads * blocks_per_head;
    int64_t kvh_pk_off = (int64_t)kvh * (head_dim >> 1) + (d_base >> 1);
    int64_t kvh_sc_off = (int64_t)kvh * blocks_per_head + (d_base >> 4);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (int t = 0; t < suffix_len; ++t) {
        int64_t tok_g = (int64_t)phys * page_size + t;
        uint16_t k_pk2 = *reinterpret_cast<const uint16_t*>(k_nvfp4 + tok_g * tok_pk_stride + kvh_pk_off);
        uint16_t v_pk2 = *reinterpret_cast<const uint16_t*>(v_nvfp4 + tok_g * tok_pk_stride + kvh_pk_off);
        float ks = (float)k_scales[tok_g * tok_sc_stride + kvh_sc_off];
        float vs = (float)v_scales[tok_g * tok_sc_stride + kvh_sc_off];
        float kv[4], vv[4];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint8_t kb = (uint8_t)((k_pk2 >> (i * 8)) & 0xFFu);
            uint8_t vb = (uint8_t)((v_pk2 >> (i * 8)) & 0xFFu);
            auto dec2 = [](uint8_t bv) -> float2 {
                const uint32_t aa = 0x3E3C3800u;
                const uint32_t bb = 0x46444240u;
                uint32_t c = (uint32_t)bv;
                uint32_t s0 = c & 7u, s1 = (c >> 4) & 7u;
                uint32_t d0, d1;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d0) : "r"(aa), "r"(bb), "r"(s0));
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d1) : "r"(aa), "r"(bb), "r"(s1));
                uint32_t v1 = (d0 << 8) ^ ((c & 8u) << 12);
                uint32_t v2 = (d1 << 8) ^ ((c & 0x80u) << 8);
                uint32_t pk = (v1 & 0xFFFFu) | ((v2 & 0xFFFFu) << 16);
                return __half22float2(*reinterpret_cast<const half2*>(&pk));
            };
            float2 kf = dec2(kb);
            float2 vf = dec2(vb);
            kv[i * 2 + 0] = kf.x * ks;
            kv[i * 2 + 1] = kf.y * ks;
            vv[i * 2 + 0] = vf.x * vs;
            vv[i * 2 + 1] = vf.y * vs;
        }
        float dot = fmaf(qv[0], kv[0], fmaf(qv[1], kv[1], fmaf(qv[2], kv[2], qv[3] * kv[3])));
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, m);
        float score = (dot + q_km_dot) * sm_scale;
        float m_new = fmaxf(m_max, score);
        float alpha = __expf(m_max - m_new);
        float w = __expf(score - m_new);
        l_sum = fmaf(l_sum, alpha, w);
        m_max = m_new;
        #pragma unroll
        for (int e = 0; e < 4; ++e) oa[e] = fmaf(w, vv[e], oa[e] * alpha);
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    int64_t bq = (int64_t)b * num_q_heads + qh;
    half* o_dst = o_sfx_f16 + bq * head_dim;
    #pragma unroll
    for (int e = 0; e < 4; ++e) o_dst[d_base + e] = __float2half_rn(oa[e] * inv_l);
    if (lane == 0) lse_sfx_f32[bq] = (l_sum > 0.0f) ? (m_max + logf(l_sum)) : -1e30f;
}

void run_hydragen_shared_prefix_case(int32_t B, const TestArgs& args, int& fails) {
    Xorshift32 rng(0x47D4u + (uint32_t)B);
    const int32_t page_size = 256;
    const int32_t n_shared_pages = 16;             // 4096 shared prefix tokens
    const int32_t shared_len = n_shared_pages * page_size;
    const int32_t suffix_len = 256;                // 1 unique suffix page per query
    const int32_t total_seq = shared_len + suffix_len;
    const int32_t total_pages_per_q = n_shared_pages + 1;
    const int32_t phys_pages = n_shared_pages + B; // 16 shared + B unique suffix pages
    const int32_t num_q_heads = 16;
    const int32_t num_kv_heads = 4;
    const int32_t head_dim = 128;
    const float sm_scale = 1.0f / std::sqrt((float)head_dim);
    const int64_t slot_plane = (int64_t)page_size * num_kv_heads * head_dim;

    std::vector<half> h_q((size_t)B * num_q_heads * head_dim);
    fill_rand_f16(h_q, rng, -0.4f, 0.4f);

    std::vector<half> h_fp16((size_t)phys_pages * 2 * (size_t)slot_plane);
    fill_rand_f16(h_fp16, rng, -0.4f, 0.4f);

    std::vector<int32_t> h_seal_slots(phys_pages), h_seal_ids(phys_pages), h_sealed_slots(phys_pages, -1);
    for (int p = 0; p < phys_pages; ++p) {
        h_seal_slots[p] = p;
        h_seal_ids[p] = p;
    }

    std::vector<int32_t> h_shared_ids(n_shared_pages);
    for (int p = 0; p < n_shared_pages; ++p) h_shared_ids[p] = p;

    std::vector<int32_t> h_suffix_ids(B);
    std::vector<int32_t> h_bt_all((size_t)B * total_pages_per_q);
    for (int b = 0; b < B; ++b) {
        h_suffix_ids[b] = n_shared_pages + b;
        for (int p = 0; p < n_shared_pages; ++p) {
            h_bt_all[(size_t)b * total_pages_per_q + p] = p;
        }
        h_bt_all[(size_t)b * total_pages_per_q + n_shared_pages] = n_shared_pages + b;
    }

    const size_t nv_bytes = (size_t)phys_pages * page_size * num_kv_heads * (head_dim / 2);
    const size_t sc_bytes = (size_t)phys_pages * page_size * num_kv_heads * (head_dim / 16);
    const size_t km_elems = (size_t)phys_pages * num_kv_heads * head_dim;
    const size_t out_elems = (size_t)B * num_q_heads * head_dim;

    half *d_q = nullptr, *d_fp16 = nullptr, *d_kmean = nullptr;
    half *d_o_pfx = nullptr, *d_o_sfx = nullptr, *d_o_hydra = nullptr, *d_o_indep = nullptr;
    float *d_lse_pfx = nullptr, *d_lse_sfx = nullptr;
    uint8_t *d_knv = nullptr, *d_vnv = nullptr;
    __nv_fp8_e4m3 *d_ksc = nullptr, *d_vsc = nullptr;
    int32_t *d_pslot = nullptr, *d_pids = nullptr, *d_shared_ids = nullptr, *d_suffix_ids = nullptr;
    int32_t *d_bt_all = nullptr, *d_seqlen = nullptr, *d_r0 = nullptr;

    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_fp16, h_fp16.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kmean, km_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_knv, nv_bytes));
    CUDA_CHECK(cudaMalloc(&d_vnv, nv_bytes));
    CUDA_CHECK(cudaMalloc(&d_ksc, sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_vsc, sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_pslot, (size_t)phys_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pids, (size_t)phys_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_shared_ids, (size_t)n_shared_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_suffix_ids, (size_t)B * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_bt_all, h_bt_all.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seqlen, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_r0, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_o_pfx, out_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_o_sfx, out_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_o_hydra, out_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_o_indep, out_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_lse_pfx, (size_t)B * num_q_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lse_sfx, (size_t)B * num_q_heads * sizeof(float)));

    int32_t zero_i = 0;
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fp16, h_fp16.data(), h_fp16.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_seal_slots.data(), (size_t)phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pids, h_seal_ids.data(), (size_t)phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_shared_ids, h_shared_ids.data(), (size_t)n_shared_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suffix_ids, h_suffix_ids.data(), (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt_all, h_bt_all.data(), h_bt_all.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seqlen, &total_seq, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r0, &zero_i, sizeof(int32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_sealkv_seal_page(d_fp16, d_pslot, d_knv, d_ksc, d_kmean, d_vnv, d_vsc,
                                 phys_pages, page_size, num_kv_heads, head_dim, d_pids, nullptr));
    // Mark all pages sealed so both Hydragen and baseline read identical NVFP4 planes.
    CUDA_CHECK(cudaMemcpy(d_pslot, h_sealed_slots.data(), (size_t)phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));

    CudaTimer timer;
    // Baseline: B independent es_nvfp4_paged_attn_decode calls over 4096+256 tokens
    float us_indep = timer.measure_us([&]() {
        for (int b = 0; b < B; ++b) {
            EsGraphDesc desc = {};
            desc.active_rows = 1;
            desc.bucket_rows = 1;
            desc.max_seq_pages = total_pages_per_q;
            desc.extra_tokens = 0;
            desc.d_cache_seqlens = d_seqlen;
            desc.d_block_table = d_bt_all + (size_t)b * total_pages_per_q;
            desc.d_row_ids = d_r0;
            ES_CHECK((es_status_t)es_nvfp4_paged_attn_decode(
                d_q + (size_t)b * num_q_heads * head_dim,
                d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc,
                d_o_indep + (size_t)b * num_q_heads * head_dim,
                num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr, 0, nullptr));
        }
    }, args.warmup, args.iters);

    // Hydragen: 1 batched shared-prefix call + B unique 256-tok suffix calls + 1 LSE merge call
    float us_pfx = timer.measure_us([&]() {
        ES_CHECK((es_status_t)es_hydragen_shared_prefix_qsa_f16(
            d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, d_shared_ids, n_shared_pages, shared_len,
            B, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
            d_o_pfx, d_lse_pfx, nullptr));
    }, args.warmup, args.iters);
    float us_sfx = timer.measure_us([&]() {
        dim3 sfx_grid((unsigned)B, (unsigned)num_kv_heads, 1u);
        hydragen_batched_suffix_1page_nvfp4_kernel<<<sfx_grid, 128u>>>(
            d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_suffix_ids, suffix_len,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
            d_o_sfx, d_lse_sfx);
        CUDA_CHECK(cudaGetLastError());
    }, args.warmup, args.iters);
    float us_mrg = timer.measure_us([&]() {
        ES_CHECK((es_status_t)es_hydragen_merge_prefix_suffix_f16(
            d_o_pfx, d_lse_pfx, d_o_sfx, d_lse_sfx, d_o_hydra,
            B, num_q_heads, head_dim, nullptr));
    }, args.warmup, args.iters);
    float us_hydra = us_pfx + us_sfx + us_mrg;

    std::vector<half> h_hydra(out_elems), h_indep(out_elems);
    CUDA_CHECK(cudaMemcpy(h_hydra.data(), d_o_hydra, out_elems * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_indep.data(), d_o_indep, out_elems * sizeof(half), cudaMemcpyDeviceToHost));

    std::vector<float> ref_f(out_elems);
    for (size_t i = 0; i < out_elems; ++i) ref_f[i] = f16_to_f32(h_indep[i]);
    ErrStats err = compute_err_f16(h_hydra.data(), ref_f.data(), out_elems);
    double speedup = (us_hydra > 0.0f) ? ((double)us_indep / (double)us_hydra) : 0.0;

    std::printf("  [Hydragen B=%d shared=%d+sfx=%d] indep=%.1fus hydra=%.1fus (pfx=%.1f sfx=%.1f mrg=%.1f) speedup=%.2fx | max_err=%.2e rel_l2=%.2e\n",
                B, shared_len, suffix_len, us_indep, us_hydra, us_pfx, us_sfx, us_mrg, speedup, err.max_abs, err.rel_l2);

    char label[64];
    std::snprintf(label, sizeof(label), "hydragen_shared_prefix_B%d_seq4096_sfx256", B);
    bool pass = (err.max_abs < 2e-3f);
    double bytes = (double)(shared_len + B * suffix_len) * num_kv_heads * head_dim * (2.0 * (0.5 + 1.0 / 16.0));
    report_case(label, pass, err.max_abs, err.rel_l2, us_hydra, bytes, 0.0, fails);

    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_fp16)); CUDA_CHECK(cudaFree(d_kmean));
    CUDA_CHECK(cudaFree(d_knv)); CUDA_CHECK(cudaFree(d_vnv));
    CUDA_CHECK(cudaFree(d_ksc)); CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_pslot)); CUDA_CHECK(cudaFree(d_pids));
    CUDA_CHECK(cudaFree(d_shared_ids)); CUDA_CHECK(cudaFree(d_suffix_ids));
    CUDA_CHECK(cudaFree(d_bt_all)); CUDA_CHECK(cudaFree(d_seqlen)); CUDA_CHECK(cudaFree(d_r0));
    CUDA_CHECK(cudaFree(d_o_pfx)); CUDA_CHECK(cudaFree(d_o_sfx));
    CUDA_CHECK(cudaFree(d_o_hydra)); CUDA_CHECK(cudaFree(d_o_indep));
    CUDA_CHECK(cudaFree(d_lse_pfx)); CUDA_CHECK(cudaFree(d_lse_sfx));
}

void run_relaxkv_rerope_test(const TestArgs& args, int& fails) {
    Xorshift32 rng(0x7E1Au);
    const int32_t num_tokens = 256;
    const int32_t num_q_heads = 4;
    const int32_t num_kv_heads = 4;
    const int32_t head_dim = 128;
    const int32_t rot_dim = 96;  // partial RoPE to verify both rotated and passthrough dims
    const float rope_theta = 1000000.0f;
    const int32_t pos_old = 100;
    const int32_t delta_pos = 400;
    const int32_t pos_new = pos_old + delta_pos;  // 500
    const size_t elems = (size_t)num_tokens * num_kv_heads * head_dim;

    std::vector<half> h_k_orig(elems);
    fill_rand_f16(h_k_orig, rng, -1.0f, 1.0f);
    std::vector<int32_t> h_pos_old(num_tokens), h_pos_new(num_tokens);
    for (int t = 0; t < num_tokens; ++t) {
        h_pos_old[t] = pos_old + t;
        h_pos_new[t] = pos_new + t;
    }

    half *d_q_dummy = nullptr, *d_k_100 = nullptr, *d_k_500 = nullptr, *d_k_rerope = nullptr;
    int32_t *d_pos_old = nullptr, *d_pos_new = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q_dummy, elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_100, elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_500, elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_rerope, elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_pos_old, (size_t)num_tokens * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pos_new, (size_t)num_tokens * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_q_dummy, h_k_orig.data(), elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_100, h_k_orig.data(), elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_500, h_k_orig.data(), elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos_old, h_pos_old.data(), (size_t)num_tokens * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos_new, h_pos_new.data(), (size_t)num_tokens * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Apply direct RoPE at pos=100+t and direct RoPE at pos=500+t
    ES_CHECK(es_rope_yarn_f16(d_q_dummy, d_k_100, d_pos_old, num_tokens, num_q_heads, num_kv_heads,
                              head_dim, rot_dim, rope_theta, 1.0f, 1.0f, 32.0f, 1.0f, 32768, nullptr));
    ES_CHECK(es_rope_yarn_f16(d_q_dummy, d_k_500, d_pos_new, num_tokens, num_q_heads, num_kv_heads,
                              head_dim, rot_dim, rope_theta, 1.0f, 1.0f, 32.0f, 1.0f, 32768, nullptr));

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK((es_status_t)es_relaxkv_rerope_k_f16(
            d_k_100, d_k_rerope, num_tokens, num_kv_heads, head_dim, rot_dim,
            delta_pos, rope_theta, 1.0f, nullptr));
    }, args.warmup, args.iters);

    std::vector<half> h_k_rerope(elems), h_k_500(elems);
    CUDA_CHECK(cudaMemcpy(h_k_rerope.data(), d_k_rerope, elems * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_k_500.data(), d_k_500, elems * sizeof(half), cudaMemcpyDeviceToHost));

    std::vector<float> ref_f(elems);
    for (size_t i = 0; i < elems; ++i) ref_f[i] = f16_to_f32(h_k_500[i]);
    ErrStats err = compute_err_f16(h_k_rerope.data(), ref_f.data(), elems);

    bool pass = (err.max_abs < 2e-3f);
    std::printf("  [RelaxKV delta-RoPE +400] max_err=%.2e rel_l2=%.2e us=%.1fus\n",
                err.max_abs, err.rel_l2, us);
    report_case("relaxkv_rerope_k_f16_delta400", pass, err.max_abs, err.rel_l2, us,
                (double)(elems * sizeof(half) * 2), 0.0, fails);

    CUDA_CHECK(cudaFree(d_q_dummy)); CUDA_CHECK(cudaFree(d_k_100));
    CUDA_CHECK(cudaFree(d_k_500));   CUDA_CHECK(cudaFree(d_k_rerope));
    CUDA_CHECK(cudaFree(d_pos_old)); CUDA_CHECK(cudaFree(d_pos_new));
}

void run_specache_2bit_proxy_test(const TestArgs& args, int& fails) {
    Xorshift32 rng(0x5BECu);
    const int32_t num_pages = 128;
    const int32_t num_q_heads = 16;
    const int32_t num_kv_heads = 4;
    const int32_t head_dim = 128;
    const int32_t needle_p1 = 37;
    const int32_t needle_p2 = 91;

    std::vector<half> h_q((size_t)num_q_heads * head_dim);
    std::vector<half> h_kmean((size_t)num_pages * num_kv_heads * head_dim);
    fill_rand_f16(h_q, rng, -0.2f, 0.2f);
    fill_rand_f16(h_kmean, rng, -0.2f, 0.2f);

    // Plant needle 1 at page 37 on KV head 1 (aligned with Q head 5)
    for (int d = 0; d < 64; ++d) {
        float s = (d & 1) ? 1.8f : -1.8f;
        h_kmean[((size_t)needle_p1 * num_kv_heads + 1) * head_dim + d] = f32_to_f16(s);
        h_q[(size_t)(1 * 4 + 1) * head_dim + d] = f32_to_f16(s);
    }
    // Plant needle 2 at page 91 on KV head 3 (aligned with Q head 14)
    for (int d = 64; d < 128; ++d) {
        float s = (d & 1) ? -1.8f : 1.8f;
        h_kmean[((size_t)needle_p2 * num_kv_heads + 3) * head_dim + d] = f32_to_f16(s);
        h_q[(size_t)(3 * 4 + 2) * head_dim + d] = f32_to_f16(s);
    }

    const size_t codes_bytes = (size_t)num_pages * num_kv_heads * (head_dim / 4);
    const size_t sz_bytes = (size_t)num_pages * num_kv_heads * 2 * sizeof(half);

    half *d_q = nullptr, *d_kmean = nullptr, *d_sz = nullptr;
    uint8_t* d_codes = nullptr;
    float* d_scores = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kmean, h_kmean.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_codes, codes_bytes));
    CUDA_CHECK(cudaMalloc(&d_sz, sz_bytes));
    CUDA_CHECK(cudaMalloc(&d_scores, (size_t)num_pages * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kmean, h_kmean.data(), h_kmean.size() * sizeof(half), cudaMemcpyHostToDevice));

    ES_CHECK((es_status_t)es_specache_pack_k_2bit(
        d_kmean, d_codes, d_sz, num_pages, num_kv_heads, head_dim, nullptr));

    CudaTimer timer;
    float us_score = timer.measure_us([&]() {
        ES_CHECK((es_status_t)es_specache_score_pages_2bit(
            d_q, d_codes, d_sz, d_scores, num_pages, num_q_heads, num_kv_heads, head_dim, nullptr));
    }, args.warmup, args.iters);

    std::vector<float> h_scores(num_pages);
    CUDA_CHECK(cudaMemcpy(h_scores.data(), d_scores, (size_t)num_pages * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<int32_t> order(num_pages);
    for (int p = 0; p < num_pages; ++p) order[p] = p;
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        return h_scores[a] > h_scores[b];
    });

    bool found1 = false, found2 = false;
    for (int k = 0; k < 4; ++k) {
        if (order[k] == needle_p1) found1 = true;
        if (order[k] == needle_p2) found2 = true;
    }
    int hits = (int)found1 + (int)found2;
    bool pass = (hits == 2);

    std::printf("  [SpeCache 2-bit 128p] top4=[%d,%d,%d,%d] needle_recall=%d/2 (%.0f%%) score_us=%.1fus\n",
                order[0], order[1], order[2], order[3], hits, 50.0f * (float)hits, us_score);
    report_case("specache_2bit_proxy_128p_top4_recall", pass,
                pass ? 0.0f : 1.0f, pass ? 0.0f : 1.0f, us_score,
                (double)(codes_bytes + sz_bytes + h_q.size() * sizeof(half)), 0.0, fails);

    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_kmean));
    CUDA_CHECK(cudaFree(d_codes)); CUDA_CHECK(cudaFree(d_sz));
    CUDA_CHECK(cudaFree(d_scores));
}

void run_pillar_attn_reuse_test(const TestArgs& args, int& fails) {
    Xorshift32 rng(0xB11Au);
    const int32_t num_pages = 128;
    const int32_t top_k = 16;
    const int32_t sink_pages = 2;
    const int32_t recent_pages = 4;
    const float ema_decay = 0.7f;
    const int32_t needles[3] = {23, 67, 105};

    std::vector<float> h_ema(num_pages, 0.0f);
    std::vector<float> h_verify(num_pages, 0.0f);
    std::vector<float> ref_ema(num_pages, 0.0f);

    float *d_verify = nullptr, *d_ema = nullptr;
    int32_t* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_verify, (size_t)num_pages * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ema, (size_t)num_pages * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)top_k * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_ema, 0, (size_t)num_pages * sizeof(float)));

    // Simulate 5 verification steps accumulating EMA page scores
    for (int step = 0; step < 5; ++step) {
        for (int p = 0; p < num_pages; ++p) {
            h_verify[p] = rng.next_f32(0.0f, 0.25f);
        }
        h_verify[needles[0]] = 4.5f;
        h_verify[needles[1]] = 5.2f;
        h_verify[needles[2]] = 3.8f;
        for (int p = 0; p < num_pages; ++p) {
            ref_ema[p] = ema_decay * ref_ema[p] + (1.0f - ema_decay) * h_verify[p];
        }
        CUDA_CHECK(cudaMemcpy(d_verify, h_verify.data(), (size_t)num_pages * sizeof(float), cudaMemcpyHostToDevice));
        ES_CHECK((es_status_t)es_pillar_accumulate_scores_f16(
            d_verify, d_ema, num_pages, ema_decay, nullptr));
    }

    ES_CHECK((es_status_t)es_pillar_select_topk_pages(
        d_ema, d_out, num_pages, top_k, sink_pages, recent_pages, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_ema.data(), d_ema, (size_t)num_pages * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<int32_t> h_out(top_k, -1);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, (size_t)top_k * sizeof(int32_t), cudaMemcpyDeviceToHost));

    float ema_max_err = 0.0f;
    for (int p = 0; p < num_pages; ++p) {
        ema_max_err = std::max(ema_max_err, std::fabs(h_ema[p] - ref_ema[p]));
    }

    auto has_page = [&](int32_t target) -> bool {
        for (int k = 0; k < top_k; ++k) {
            if (h_out[k] == target) return true;
        }
        return false;
    };

    bool sorted_ok = true;
    for (int k = 1; k < top_k; ++k) {
        if (h_out[k] <= h_out[k - 1] || h_out[k] < 0 || h_out[k] >= num_pages) sorted_ok = false;
    }
    bool sink_ok = has_page(0) && has_page(1);
    bool recent_ok = has_page(num_pages - 4) && has_page(num_pages - 3) &&
                     has_page(num_pages - 2) && has_page(num_pages - 1);
    bool needles_ok = has_page(needles[0]) && has_page(needles[1]) && has_page(needles[2]);

    CudaTimer timer;
    float us_pillar = timer.measure_us([&]() {
        ES_CHECK((es_status_t)es_pillar_accumulate_scores_f16(
            d_verify, d_ema, num_pages, ema_decay, nullptr));
        ES_CHECK((es_status_t)es_pillar_select_topk_pages(
            d_ema, d_out, num_pages, top_k, sink_pages, recent_pages, nullptr));
    }, args.warmup, args.iters);

    bool pass = (ema_max_err < 1e-5f) && sorted_ok && sink_ok && recent_ok && needles_ok;
    std::printf("  [PillarAttn 128p->top16] ema_err=%.2e sorted=%d sink=%d recent=%d needles=%d | us=%.1fus\n",
                ema_max_err, (int)sorted_ok, (int)sink_ok, (int)recent_ok, (int)needles_ok, us_pillar);
    report_case("pillar_attn_verify_score_reuse_128p", pass,
                ema_max_err, ema_max_err, us_pillar,
                (double)(num_pages * sizeof(float) * 2), 0.0, fails);

    CUDA_CHECK(cudaFree(d_verify));
    CUDA_CHECK(cudaFree(d_ema));
    CUDA_CHECK(cudaFree(d_out));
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
    CUDA_CHECK(cudaFree(d_v)); CUDA_CHECK(cudaFree(d_qw)); CUDA_CHECK(cudaFree(d_kw));
    CUDA_CHECK(cudaFree(d_pool_ref)); CUDA_CHECK(cudaFree(d_pool_got));
    CUDA_CHECK(cudaFree(d_pos)); CUDA_CHECK(cudaFree(d_slots)); CUDA_CHECK(cudaFree(d_bt));
}

static float host_e2m1_lut(uint8_t nib) {
    static constexpr float LUT[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = LUT[nib & 7u];
    return (nib & 8u) ? -v : v;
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

        CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_fp16)); CUDA_CHECK(cudaFree(d_kmean));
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

    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_fp16)); CUDA_CHECK(cudaFree(d_kmean));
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
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr, 0, s_dec));
        ES_CHECK(es_photon_chunk_compress_f16(
            d_kf, d_vf, d_kc, d_vc, ph_chunks, ph_chunk_sz, num_kv_heads, head_dim, s_ph));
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
    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_fp16)); CUDA_CHECK(cudaFree(d_kmean));
    CUDA_CHECK(cudaFree(d_knv)); CUDA_CHECK(cudaFree(d_vnv));
    CUDA_CHECK(cudaFree(d_ksc)); CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_pslot)); CUDA_CHECK(cudaFree(d_pids));
    CUDA_CHECK(cudaFree(d_seqlens)); CUDA_CHECK(cudaFree(d_bt)); CUDA_CHECK(cudaFree(d_rids));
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
        CUDA_CHECK(cudaFree(d_pq)); CUDA_CHECK(cudaFree(d_pk)); CUDA_CHECK(cudaFree(d_pv));
        CUDA_CHECK(cudaFree(d_po)); CUDA_CHECK(cudaFree(d_kc)); CUDA_CHECK(cudaFree(d_vc));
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
    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_fp16)); CUDA_CHECK(cudaFree(d_kmean));
    CUDA_CHECK(cudaFree(d_knv)); CUDA_CHECK(cudaFree(d_vnv)); CUDA_CHECK(cudaFree(d_ksc)); CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_pslot)); CUDA_CHECK(cudaFree(d_pids)); CUDA_CHECK(cudaFree(d_seqlens));
    CUDA_CHECK(cudaFree(d_bt)); CUDA_CHECK(cudaFree(d_rids)); CUDA_CHECK(cudaFree(d_out));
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
        desc.active_rows = 1; desc.bucket_rows = 1; desc.max_seq_pages = num_pages;
        desc.d_cache_seqlens = d_seqlens; desc.d_block_table = d_bt; desc.d_row_ids = d_rids;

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
        CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_fp16)); CUDA_CHECK(cudaFree(d_kmean));
        CUDA_CHECK(cudaFree(d_knv)); CUDA_CHECK(cudaFree(d_vnv)); CUDA_CHECK(cudaFree(d_ksc)); CUDA_CHECK(cudaFree(d_vsc));
        CUDA_CHECK(cudaFree(d_pslot)); CUDA_CHECK(cudaFree(d_pids)); CUDA_CHECK(cudaFree(d_seqlens));
        CUDA_CHECK(cudaFree(d_bt)); CUDA_CHECK(cudaFree(d_rids)); CUDA_CHECK(cudaFree(d_out));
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
        CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_k)); CUDA_CHECK(cudaFree(d_v));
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
        CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_kf)); CUDA_CHECK(cudaFree(d_vf));
        CUDA_CHECK(cudaFree(d_kc)); CUDA_CHECK(cudaFree(d_vc)); CUDA_CHECK(cudaFree(d_out));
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
        CUDA_CHECK(cudaFree(d_k)); CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_pool));
        CUDA_CHECK(cudaFree(d_seqlens)); CUDA_CHECK(cudaFree(d_slots)); CUDA_CHECK(cudaFree(d_topk));
    }
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_kv_fa2_photon (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    run_sealkv_seal_mirror_roundtrip(args, fails);
    run_nvfp4_dequant_kmean_and_kvarn_test(args, fails);

    run_nvfp4_decode_case(64, args, fails);
    run_nvfp4_decode_case(4096, args, fails);
    run_nvfp4_decode_case(32768, args, fails);
    run_sealkv_decode_mr_shared_kv_r4(args, fails);
    run_sealkv_mr4_boundary_sweep_and_nan_poison(fails);
    run_sealkv_bounded_splits_async_overlap(args, fails);
    run_async_attn_shift_prefill_f16(args, fails);

    const int32_t ql = args.bench ? 512 : 256;
    run_fa2_prefill_case(128, ql, ql, 0, args, fails);
    run_fa2_prefill_case(256, ql, ql + 128, 128, args, fails);

    run_triangle_mix_prefill_case(
        "triangle_br64_q1024_hd128",
        1024, 128, 8, 2, 128, 256, 128, 512, 64, args, fails);
    run_triangle_mix_prefill_case(
        "triangle_br128_q4096_hd256",
        4096, 256, 16, 4, 128, 512, 256, 2048, 128, args, fails);
    run_uniprefill_compact_and_indexed_kv_test(args, fails);
    run_qsa_v2_v3_multislot_needle_test(args, fails);

    run_photon_case(args, fails);
    run_photon_tail_and_select_pages_test(args, fails);

    run_hydragen_shared_prefix_case(16, args, fails);
    run_hydragen_shared_prefix_case(32, args, fails);
    run_relaxkv_rerope_test(args, fails);
    run_specache_2bit_proxy_test(args, fails);
    run_pillar_attn_reuse_test(args, fails);
    run_qk_norm_rope_kv_append_v3_fused_qsa_test(args, fails);
    run_sealkv_decode_graph_cross_phase(args, fails);
    run_kv_fa2_photon_qsa_det10(args, fails);

    // Regression: Hydragen must read SealKV FP16 hot-tail pages when page_fp16_slot >= 0
    {
        const int32_t B = 2, nqh = 8, nkvh = 2, hd = 128, ps = 64, seq = 48;
        const float sm_scale = 1.0f / std::sqrt((float)hd);
        Xorshift32 rng(0x5EA1B7u);
        std::vector<half> h_q((size_t)B * nqh * hd);
        std::vector<half> h_k((size_t)ps * nkvh * hd), h_v((size_t)ps * nkvh * hd);
        fill_rand_f16(h_q, rng, -0.5f, 0.5f);
        fill_rand_f16(h_k, rng, -0.5f, 0.5f);
        fill_rand_f16(h_v, rng, -0.5f, 0.5f);

        std::vector<half> h_sealkv((size_t)2 * ps * nkvh * hd);
        std::memcpy(h_sealkv.data(), h_k.data(), h_k.size() * sizeof(half));
        std::memcpy(h_sealkv.data() + h_k.size(), h_v.data(), h_v.size() * sizeof(half));

        std::vector<float> ref_o((size_t)B * nqh * hd, 0.0f);
        const int gqa = nqh / nkvh;
        for (int b = 0; b < B; ++b) {
            for (int qh = 0; qh < nqh; ++qh) {
                int kvh = qh / gqa;
                std::vector<float> sc(seq);
                float mx = -1e30f;
                for (int t = 0; t < seq; ++t) {
                    float dot = 0.0f;
                    for (int d = 0; d < hd; ++d) {
                        dot += f16_to_f32(h_q[((size_t)b * nqh + qh) * hd + d]) *
                               f16_to_f32(h_k[((size_t)t * nkvh + kvh) * hd + d]);
                    }
                    sc[t] = dot * sm_scale;
                    if (sc[t] > mx) mx = sc[t];
                }
                float denom = 0.0f;
                for (int t = 0; t < seq; ++t) { sc[t] = std::exp(sc[t] - mx); denom += sc[t]; }
                for (int d = 0; d < hd; ++d) {
                    float acc = 0.0f;
                    for (int t = 0; t < seq; ++t) {
                        acc += sc[t] * f16_to_f32(h_v[((size_t)t * nkvh + kvh) * hd + d]);
                    }
                    ref_o[((size_t)b * nqh + qh) * hd + d] = acc / denom;
                }
            }
        }

        half *d_q = nullptr, *d_sk = nullptr, *d_kmean = nullptr, *d_out = nullptr;
        uint8_t *d_knv = nullptr, *d_vnv = nullptr, *d_ksc = nullptr, *d_vsc = nullptr;
        int32_t *d_pslot = nullptr, *d_pids = nullptr;
        float *d_lse = nullptr;
        const size_t nv_bytes = (size_t)ps * nkvh * (hd / 2);
        const size_t sc_bytes = (size_t)ps * nkvh * (hd / 16);
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_sk, h_sealkv.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_kmean, (size_t)nkvh * hd * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_knv, nv_bytes));
        CUDA_CHECK(cudaMalloc(&d_vnv, nv_bytes));
        CUDA_CHECK(cudaMalloc(&d_ksc, sc_bytes));
        CUDA_CHECK(cudaMalloc(&d_vsc, sc_bytes));
        CUDA_CHECK(cudaMalloc(&d_pslot, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pids, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)B * nqh * hd * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_lse, (size_t)B * nqh * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sk, h_sealkv.data(), h_sealkv.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_kmean, 0, (size_t)nkvh * hd * sizeof(half)));
        // Zero NVFP4 buffers so any read from NVFP4 instead of SealKV FP16 immediately fails!
        CUDA_CHECK(cudaMemset(d_knv, 0, nv_bytes));
        CUDA_CHECK(cudaMemset(d_vnv, 0, nv_bytes));
        CUDA_CHECK(cudaMemset(d_ksc, 0, sc_bytes));
        CUDA_CHECK(cudaMemset(d_vsc, 0, sc_bytes));
        int32_t h_zero = 0;
        CUDA_CHECK(cudaMemcpy(d_pslot, &h_zero, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pids, &h_zero, sizeof(int32_t), cudaMemcpyHostToDevice));

        ES_CHECK((es_status_t)es_hydragen_shared_prefix_qsa_f16(
            d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_sk, d_pslot, d_pids,
            1, seq, B, nqh, nkvh, hd, ps, sm_scale, d_out, d_lse, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> h_out((size_t)B * nqh * hd);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats e = compute_err_f16(h_out.data(), ref_o.data(), h_out.size());
        report_case("hydragen_sealkv_fp16_hot_tail", e.max_abs < 2e-3f, e.max_abs, e.rel_l2, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_sk)); CUDA_CHECK(cudaFree(d_kmean));
        CUDA_CHECK(cudaFree(d_knv)); CUDA_CHECK(cudaFree(d_vnv));
        CUDA_CHECK(cudaFree(d_ksc)); CUDA_CHECK(cudaFree(d_vsc));
        CUDA_CHECK(cudaFree(d_pslot)); CUDA_CHECK(cudaFree(d_pids));
        CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_lse));
    }

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
