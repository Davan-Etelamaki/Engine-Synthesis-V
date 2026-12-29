// Scope: UniPrefill compaction, QSA v2/v3 needle, PHOTON tail, Hydragen, RelaxKV, SpecCache, and Pillar reuse.
// Targets: es_uniprefill_*, es_photon_*, es_hydragen_*, es_relaxkv_*, es_specache_*, es_pillar_*.
// Invariants: max_abs/rel_l2 vs CPU ref, SealKV FP16 hot-tail, NaN poison, HBM roofline, and sabotage RED arm.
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

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_out_dense));
    CUDA_CHECK(cudaFree(d_out_scored));
    CUDA_CHECK(cudaFree(d_scores));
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

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_fp16));
    CUDA_CHECK(cudaFree(d_kmean));
    CUDA_CHECK(cudaFree(d_knv)); CUDA_CHECK(cudaFree(d_vnv));
    CUDA_CHECK(cudaFree(d_ksc)); CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_pslot)); CUDA_CHECK(cudaFree(d_pids));
    CUDA_CHECK(cudaFree(d_shared_ids)); CUDA_CHECK(cudaFree(d_suffix_ids));
    CUDA_CHECK(cudaFree(d_bt_all));
    CUDA_CHECK(cudaFree(d_seqlen));
    CUDA_CHECK(cudaFree(d_r0));
    CUDA_CHECK(cudaFree(d_o_pfx)); CUDA_CHECK(cudaFree(d_o_sfx));
    CUDA_CHECK(cudaFree(d_o_hydra)); CUDA_CHECK(cudaFree(d_o_indep));
    CUDA_CHECK(cudaFree(d_lse_pfx)); CUDA_CHECK(cudaFree(d_lse_sfx));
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
    std::printf("=== test_kv_qsa_hydragen_reuse (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    run_uniprefill_compact_and_indexed_kv_test(args, fails);
    run_qsa_v2_v3_multislot_needle_test(args, fails);
    run_photon_tail_and_select_pages_test(args, fails);
    run_hydragen_shared_prefix_case(16, args, fails);
    run_hydragen_shared_prefix_case(32, args, fails);
    run_kv_law33_poison_roofline_sabotage(fails);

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

        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_sk));
        CUDA_CHECK(cudaFree(d_kmean));
        CUDA_CHECK(cudaFree(d_knv)); CUDA_CHECK(cudaFree(d_vnv));
        CUDA_CHECK(cudaFree(d_ksc)); CUDA_CHECK(cudaFree(d_vsc));
        CUDA_CHECK(cudaFree(d_pslot)); CUDA_CHECK(cudaFree(d_pids));
        CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_lse));
    }

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
