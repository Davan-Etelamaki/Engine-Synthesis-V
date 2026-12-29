// Proof test for GQA-packed Split-KV wide multi-row causal verify attention
// (rows in {2, 8, 16, 32, 64, 128}), dense and QSA sparse top-K + local tail window,
// plus fused sigmoid-gate + suh + FWHT-128 combine.

#include "es_kernels/kv_attn.h"
#include "es_kernels/kv_cache.h"
#include "test_common.cuh"
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

extern "C" {

es_status_t es_nvfp4_paged_attn_wide_verify(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc, void* out,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    int32_t local_tail_pages, int32_t rows, es_stream_t stream);

es_status_t es_nvfp4_paged_attn_wide_verify_gated(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc,
    const void* gate_buf, const void* o_suh, void* out_had,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    int32_t local_tail_pages, int32_t rows, es_stream_t stream);

}  // extern "C"

namespace {

constexpr float kE2M1Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float decode_e2m1_nibble(uint8_t nib) {
    return kE2M1Lut[nib & 0xFu];
}

inline bool has_nonfinite_f16(const std::vector<half>& v) {
    for (half h : v) {
        float x = f16_to_f32(h);
        if (std::isnan(x) || std::isinf(x)) return true;
    }
    return false;
}

inline void poison_f16_dev(half* d_ptr, size_t n) {
    std::vector<uint16_t> nan_bits(n, 0x7E00u);
    CUDA_CHECK(cudaMemcpy(d_ptr, nan_bits.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice));
}

inline void cpu_fwht_128_inplace(float* x) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float a = x[i + j];
                float b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const float inv_sqrt128 = 1.0f / std::sqrt(128.0f);
    for (int i = 0; i < 128; ++i) x[i] *= inv_sqrt128;
}

// Exact CPU FP32 causal paged attention reference for a single query row.
// Supports mixed NVFP4 + k_mean pages and FP16 frontier pages, plus optional
// QSA sparse top-K page list unioned with the local tail window.
void ref_paged_attn_wide_row_f32(
    const half* q_row,
    const std::vector<uint8_t>& k_nvfp4,
    const std::vector<__nv_fp8_e4m3>& k_scales,
    const std::vector<half>& k_mean,
    const std::vector<uint8_t>& v_nvfp4,
    const std::vector<__nv_fp8_e4m3>& v_scales,
    const std::vector<half>& sealkv_fp16,
    const std::vector<int32_t>& page_fp16_slot,
    const int32_t* block_table,
    int32_t max_seq_pages,
    int32_t base_kv,
    int32_t total_kv,
    int32_t row_idx,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale,
    const int32_t* topk_indices,
    int32_t top_k,
    int32_t local_tail_pages,
    float* out_row)
{
    const int32_t row_limit = base_kv + row_idx + 1;
    if (total_kv <= 0 || row_limit <= 0) {
        std::fill(out_row, out_row + static_cast<size_t>(num_q_heads) * head_dim, 0.0f);
        return;
    }

    const int32_t g_ratio = num_q_heads / num_kv_heads;
    const int32_t blocks_per_head = head_dim / 16;
    const int64_t slot_plane_stride = static_cast<int64_t>(page_size) * num_kv_heads * head_dim;
    const int64_t pk_tok_stride = static_cast<int64_t>(num_kv_heads) * (head_dim / 2);
    const int64_t sc_tok_stride = static_cast<int64_t>(num_kv_heads) * blocks_per_head;

    const int32_t total_pages = std::min((total_kv + page_size - 1) / page_size, max_seq_pages);
    const int32_t n_pages = std::min((row_limit + page_size - 1) / page_size, max_seq_pages);
    const int32_t verify_start_page = (base_kv > 0) ? (base_kv / page_size) : 0;
    int32_t tail_start_page = verify_start_page;
    if (local_tail_pages > 0) {
        int32_t tail_by_param = std::max(0, total_pages - local_tail_pages);
        tail_start_page = std::min(tail_start_page, tail_by_param);
    }
    if (tail_start_page > n_pages) tail_start_page = n_pages;

    const bool use_topk = (topk_indices != nullptr && top_k > 0 && top_k < tail_start_page);

    std::vector<int32_t> active_pages;
    if (use_topk) {
        active_pages.reserve(static_cast<size_t>(top_k + (n_pages - tail_start_page)));
        for (int32_t i = 0; i < top_k; ++i) {
            int32_t p = topk_indices[i];
            if (p >= 0 && p < tail_start_page) active_pages.push_back(p);
        }
        for (int32_t p = tail_start_page; p < n_pages; ++p) {
            active_pages.push_back(p);
        }
    } else {
        active_pages.reserve(static_cast<size_t>(n_pages));
        for (int32_t p = 0; p < n_pages; ++p) {
            active_pages.push_back(p);
        }
    }

    std::vector<float> kv(head_dim), vv(head_dim);
    std::vector<float> q_f32(static_cast<size_t>(g_ratio) * head_dim);
    std::vector<float> acc(static_cast<size_t>(g_ratio) * head_dim);
    std::vector<float> m_max(static_cast<size_t>(g_ratio));
    std::vector<float> l_sum(static_cast<size_t>(g_ratio));

    for (int32_t kvh = 0; kvh < num_kv_heads; ++kvh) {
        for (int32_t g = 0; g < g_ratio; ++g) {
            const int32_t qh = kvh * g_ratio + g;
            const half* q_ptr = q_row + static_cast<size_t>(qh) * head_dim;
            for (int32_t d = 0; d < head_dim; ++d) {
                q_f32[static_cast<size_t>(g) * head_dim + d] = f16_to_f32(q_ptr[d]);
            }
            m_max[g] = -1e30f;
            l_sum[g] = 0.0f;
        }
        std::fill(acc.begin(), acc.end(), 0.0f);

        for (int32_t p : active_pages) {
            const int32_t phys = block_table[p];
            if (phys < 0) continue;
            const int32_t tok_end = std::min(page_size, row_limit - p * page_size);
            if (tok_end <= 0) continue;
            const int32_t fp16_slot = page_fp16_slot[phys];
            const int64_t km_base = (static_cast<int64_t>(phys) * num_kv_heads + kvh) * head_dim;

            for (int32_t t = 0; t < tok_end; ++t) {
                if (fp16_slot >= 0) {
                    const int64_t tok_off = (static_cast<int64_t>(t) * num_kv_heads + kvh) * head_dim;
                    const int64_t k_off = (static_cast<int64_t>(fp16_slot) * 2 + 0) * slot_plane_stride + tok_off;
                    const int64_t v_off = (static_cast<int64_t>(fp16_slot) * 2 + 1) * slot_plane_stride + tok_off;
                    for (int32_t d = 0; d < head_dim; ++d) {
                        kv[d] = f16_to_f32(sealkv_fp16[k_off + d]);
                        vv[d] = f16_to_f32(sealkv_fp16[v_off + d]);
                    }
                } else {
                    const int64_t tok_pk_base =
                        (static_cast<int64_t>(phys) * page_size + t) * pk_tok_stride +
                        static_cast<int64_t>(kvh) * (head_dim / 2);
                    const int64_t tok_sc_base =
                        (static_cast<int64_t>(phys) * page_size + t) * sc_tok_stride +
                        static_cast<int64_t>(kvh) * blocks_per_head;
                    for (int32_t d = 0; d < head_dim; ++d) {
                        uint8_t kb = k_nvfp4[tok_pk_base + (d >> 1)];
                        uint8_t vb = v_nvfp4[tok_pk_base + (d >> 1)];
                        float ks = static_cast<float>(k_scales[tok_sc_base + (d >> 4)]);
                        float vs = static_cast<float>(v_scales[tok_sc_base + (d >> 4)]);
                        float k_nib = decode_e2m1_nibble((d & 1) ? (kb >> 4) : (kb & 0xFu));
                        float v_nib = decode_e2m1_nibble((d & 1) ? (vb >> 4) : (vb & 0xFu));
                        float km = f16_to_f32(k_mean[km_base + d]);
                        kv[d] = k_nib * ks + km;
                        vv[d] = v_nib * vs;
                    }
                }

                for (int32_t g = 0; g < g_ratio; ++g) {
                    const float* qg = q_f32.data() + static_cast<size_t>(g) * head_dim;
                    float* accg = acc.data() + static_cast<size_t>(g) * head_dim;
                    float dot = 0.0f;
                    for (int32_t d = 0; d < head_dim; ++d) {
                        dot += qg[d] * kv[d];
                    }
                    const float score = dot * sm_scale;
                    const float m_new = std::max(m_max[g], score);
                    const float alpha = std::exp(m_max[g] - m_new);
                    const float w = std::exp(score - m_new);
                    l_sum[g] = l_sum[g] * alpha + w;
                    for (int32_t d = 0; d < head_dim; ++d) {
                        accg[d] = accg[d] * alpha + w * vv[d];
                    }
                    m_max[g] = m_new;
                }
            }
        }

        for (int32_t g = 0; g < g_ratio; ++g) {
            const int32_t qh = kvh * g_ratio + g;
            float* o_ptr = out_row + static_cast<size_t>(qh) * head_dim;
            const float* accg = acc.data() + static_cast<size_t>(g) * head_dim;
            const float inv_l = (l_sum[g] > 0.0f) ? (1.0f / l_sum[g]) : 0.0f;
            for (int32_t d = 0; d < head_dim; ++d) {
                o_ptr[d] = accg[d] * inv_l;
            }
        }
    }
}

struct SealedKvFixture {
    int32_t num_pages = 0;
    int32_t page_size = 0;
    int32_t num_kv_heads = 0;
    int32_t head_dim = 0;

    std::vector<half> h_fp16;
    std::vector<uint8_t> h_knv;
    std::vector<uint8_t> h_vnv;
    std::vector<__nv_fp8_e4m3> h_ksc;
    std::vector<__nv_fp8_e4m3> h_vsc;
    std::vector<half> h_kmean;
    std::vector<int32_t> h_live_slots;
    std::vector<int32_t> h_bt;

    half* d_fp16 = nullptr;
    half* d_kmean = nullptr;
    uint8_t* d_knv = nullptr;
    uint8_t* d_vnv = nullptr;
    __nv_fp8_e4m3* d_ksc = nullptr;
    __nv_fp8_e4m3* d_vsc = nullptr;
    int32_t* d_pslot = nullptr;
    int32_t* d_bt = nullptr;

    void init(int32_t pages, int32_t ps, int32_t n_kvh, int32_t hd, Xorshift32& rng) {
        num_pages = pages;
        page_size = ps;
        num_kv_heads = n_kvh;
        head_dim = hd;

        const int64_t slot_plane = static_cast<int64_t>(page_size) * num_kv_heads * head_dim;
        const size_t fp16_n = static_cast<size_t>(num_pages) * 2 * static_cast<size_t>(slot_plane);
        const size_t nv_n = static_cast<size_t>(num_pages) * page_size * num_kv_heads * (head_dim / 2);
        const size_t sc_n = static_cast<size_t>(num_pages) * page_size * num_kv_heads * (head_dim / 16);
        const size_t km_n = static_cast<size_t>(num_pages) * num_kv_heads * head_dim;

        h_fp16.resize(fp16_n);
        fill_rand_f16(h_fp16, rng, -0.45f, 0.45f);

        // Permuted physical block table to verify non-identity page mapping.
        h_bt.resize(num_pages);
        for (int32_t p = 0; p < num_pages; ++p) h_bt[p] = (p * 7 + 3) % num_pages;
        // Make sure h_bt is a bijection (fallback if gcd(7, num_pages) != 1).
        if (num_pages % 7 == 0) {
            for (int32_t p = 0; p < num_pages; ++p) h_bt[p] = (num_pages - 1) - p;
        }

        std::vector<int32_t> h_seal_slots(num_pages), h_seal_ids(num_pages);
        h_live_slots.assign(num_pages, -1);
        for (int32_t p = 0; p < num_pages; ++p) {
            h_seal_slots[p] = p;
            h_seal_ids[p] = p;
        }
        // Keep the last 2 logical pages in FP16 frontier staging; all earlier pages use NVFP4 + k_mean.
        for (int32_t lp = std::max(0, num_pages - 2); lp < num_pages; ++lp) {
            int32_t phys = h_bt[lp];
            h_live_slots[phys] = phys;
        }

        int32_t* d_pids = nullptr;
        CUDA_CHECK(cudaMalloc(&d_fp16, fp16_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_kmean, km_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_knv, nv_n));
        CUDA_CHECK(cudaMalloc(&d_vnv, nv_n));
        CUDA_CHECK(cudaMalloc(&d_ksc, sc_n));
        CUDA_CHECK(cudaMalloc(&d_vsc, sc_n));
        CUDA_CHECK(cudaMalloc(&d_pslot, num_pages * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pids, num_pages * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_bt, num_pages * sizeof(int32_t)));

        CUDA_CHECK(cudaMemcpy(d_fp16, h_fp16.data(), fp16_n * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pslot, h_seal_slots.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pids, h_seal_ids.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));

        ES_CHECK(es_sealkv_seal_page(
            d_fp16, d_pslot, d_knv, d_ksc, d_kmean, d_vnv, d_vsc,
            num_pages, page_size, num_kv_heads, head_dim, d_pids, nullptr));
        CUDA_CHECK(cudaMemcpy(d_pslot, h_live_slots.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(d_pids));

        h_knv.resize(nv_n);
        h_vnv.resize(nv_n);
        h_ksc.resize(sc_n);
        h_vsc.resize(sc_n);
        h_kmean.resize(km_n);
        CUDA_CHECK(cudaMemcpy(h_knv.data(), d_knv, nv_n, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_vnv.data(), d_vnv, nv_n, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ksc.data(), d_ksc, sc_n, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_vsc.data(), d_vsc, sc_n, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_kmean.data(), d_kmean, km_n * sizeof(half), cudaMemcpyDeviceToHost));
    }

    ~SealedKvFixture() {
        if (d_fp16) cudaFree(d_fp16);
        if (d_kmean) cudaFree(d_kmean);
        if (d_knv) cudaFree(d_knv);
        if (d_vnv) cudaFree(d_vnv);
        if (d_ksc) cudaFree(d_ksc);
        if (d_vsc) cudaFree(d_vsc);
        if (d_pslot) cudaFree(d_pslot);
        if (d_bt) cudaFree(d_bt);
    }
};

void run_wide_verify_case(
    const char* label,
    const SealedKvFixture& kv,
    int32_t num_q_heads,
    int32_t base_kv,
    int32_t rows,
    bool use_mr_ex,
    const std::vector<int32_t>* topk_list,
    int32_t local_tail_pages,
    bool gated_had,
    const TestArgs& args,
    Xorshift32& rng,
    int& fails)
{
    const int32_t total_kv = base_kv + rows;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(kv.head_dim));
    const size_t q_n = static_cast<size_t>(rows) * num_q_heads * kv.head_dim;

    std::vector<half> h_q(q_n);
    fill_rand_f16(h_q, rng, -0.5f, 0.5f);

    std::vector<half> h_gate, h_suh;
    half *d_q = nullptr, *d_out = nullptr, *d_gate = nullptr, *d_suh = nullptr;
    int32_t *d_seq = nullptr, *d_rid = nullptr, *d_topk = nullptr;
    int32_t h_rid = 0;

    CUDA_CHECK(cudaMalloc(&d_q, q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_seq, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rid, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seq, &base_kv, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rid, &h_rid, sizeof(int32_t), cudaMemcpyHostToDevice));

    int32_t top_k = 0;
    if (topk_list && !topk_list->empty()) {
        top_k = static_cast<int32_t>(topk_list->size());
        CUDA_CHECK(cudaMalloc(&d_topk, static_cast<size_t>(top_k) * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_topk, topk_list->data(),
                              static_cast<size_t>(top_k) * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    if (gated_had) {
        h_gate.resize(q_n);
        h_suh.resize(static_cast<size_t>(num_q_heads) * kv.head_dim);
        fill_rand_f16(h_gate, rng, -1.5f, 1.5f);
        fill_rand_f16(h_suh, rng, -1.0f, 1.0f);
        CUDA_CHECK(cudaMalloc(&d_gate, q_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_suh, h_suh.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), q_n * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half), cudaMemcpyHostToDevice));
    }

    EsGraphDesc desc = {};
    desc.active_rows = 1;
    desc.bucket_rows = 1;
    desc.max_seq_pages = kv.num_pages;
    desc.extra_tokens = rows;
    desc.d_cache_seqlens = d_seq;
    desc.d_block_table = kv.d_bt;
    desc.d_row_ids = d_rid;

    auto launch = [&]() {
        if (gated_had) {
            ES_CHECK(es_nvfp4_paged_attn_wide_verify_gated(
                d_q, kv.d_knv, kv.d_ksc, kv.d_kmean, kv.d_vnv, kv.d_vsc, kv.d_fp16, kv.d_pslot,
                &desc, d_gate, d_suh, d_out,
                num_q_heads, kv.num_kv_heads, kv.head_dim, kv.page_size, sm_scale,
                d_topk, top_k, local_tail_pages, rows, nullptr));
        } else if (use_mr_ex) {
            ES_CHECK(es_nvfp4_paged_attn_decode_mr_ex(
                d_q, kv.d_knv, kv.d_ksc, kv.d_kmean, kv.d_vnv, kv.d_vsc, kv.d_fp16, kv.d_pslot,
                &desc, d_out,
                num_q_heads, kv.num_kv_heads, kv.head_dim, kv.page_size, sm_scale,
                d_topk, top_k, rows, -1, nullptr));
        } else {
            ES_CHECK(es_nvfp4_paged_attn_wide_verify(
                d_q, kv.d_knv, kv.d_ksc, kv.d_kmean, kv.d_vnv, kv.d_vsc, kv.d_fp16, kv.d_pslot,
                &desc, d_out,
                num_q_heads, kv.num_kv_heads, kv.head_dim, kv.page_size, sm_scale,
                d_topk, top_k, local_tail_pages, rows, nullptr));
        }
    };

    poison_f16_dev(d_out, q_n);
    launch();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got(q_n);
    CUDA_CHECK(cudaMemcpy(got.data(), d_out, q_n * sizeof(half), cudaMemcpyDeviceToHost));

    std::vector<float> ref(q_n, 0.0f);
    auto eval_row = [&](int32_t r) {
        ref_paged_attn_wide_row_f32(
            h_q.data() + static_cast<size_t>(r) * num_q_heads * kv.head_dim,
            kv.h_knv, kv.h_ksc, kv.h_kmean, kv.h_vnv, kv.h_vsc, kv.h_fp16, kv.h_live_slots,
            kv.h_bt.data(), kv.num_pages, base_kv, total_kv, r,
            num_q_heads, kv.num_kv_heads, kv.head_dim, kv.page_size, sm_scale,
            topk_list ? topk_list->data() : nullptr, top_k, local_tail_pages,
            ref.data() + static_cast<size_t>(r) * num_q_heads * kv.head_dim);
    };
    if (!args.bench) {
        parallel_for(rows, eval_row, 8);
    } else {
        for (int32_t r = 0; r < rows; ++r) eval_row(r);
    }

    if (gated_had) {
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t qh = 0; qh < num_q_heads; ++qh) {
                const size_t base = (static_cast<size_t>(r) * num_q_heads + qh) * kv.head_dim;
                for (int32_t d = 0; d < kv.head_dim; ++d) {
                    float g = f16_to_f32(h_gate[base + d]);
                    float s = f16_to_f32(h_suh[static_cast<size_t>(qh) * kv.head_dim + d]);
                    ref[base + d] = (ref[base + d] / (1.0f + std::exp(-g))) * s;
                }
                for (int32_t b = 0; b < kv.head_dim; b += 128) {
                    cpu_fwht_128_inplace(ref.data() + base + b);
                }
            }
        }
    }

    ErrStats e = compute_err_f16(got.data(), ref.data(), q_n);
    const float max_tol = gated_had ? 8e-3f : 5e-3f;
    const float rel_tol = gated_had ? 5e-3f : 3e-3f;
    const bool ok = !has_nonfinite_f16(got) && e.max_abs < max_tol && e.rel_l2 < rel_tol;

    CudaTimer timer;
    float us = timer.measure_us(launch, args.warmup, args.iters);
    report_case(label, ok, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_seq));
    CUDA_CHECK(cudaFree(d_rid));
    if (d_topk) CUDA_CHECK(cudaFree(d_topk));
    if (d_gate) CUDA_CHECK(cudaFree(d_gate));
    if (d_suh) CUDA_CHECK(cudaFree(d_suh));
}

void test_arg_guards(int& fails) {
    bool ok = true;
    EsGraphDesc dummy = {};
    int32_t dummy_i = 0;
    half dummy_h = f32_to_f16(0.0f);
    uint8_t dummy_u = 0;

    if (es_nvfp4_paged_attn_wide_verify(
            nullptr, &dummy_u, &dummy_u, nullptr, &dummy_u, &dummy_u, nullptr, nullptr,
            &dummy, &dummy_h, 8, 2, 128, 16, 0.1f, nullptr, 0, 0, 16, nullptr) != ES_ERR_INVALID_ARG) {
        ok = false;
    }
    if (es_nvfp4_paged_attn_wide_verify(
            &dummy_h, &dummy_u, &dummy_u, nullptr, &dummy_u, &dummy_u, nullptr, nullptr,
            &dummy, &dummy_h, 8, 2, 128, 16, 0.1f, nullptr, 0, 0, 0, nullptr) != ES_OK) {
        ok = false;
    }
    if (es_nvfp4_paged_attn_wide_verify(
            &dummy_h, &dummy_u, &dummy_u, nullptr, &dummy_u, &dummy_u, nullptr, nullptr,
            &dummy, &dummy_h, 8, 2, 128, 16, 0.1f, nullptr, 0, 0, 257, nullptr) != ES_ERR_UNSUPPORTED) {
        ok = false;
    }
    if (es_nvfp4_paged_attn_wide_verify_gated(
            &dummy_h, &dummy_u, &dummy_u, nullptr, &dummy_u, &dummy_u, nullptr, nullptr,
            &dummy, &dummy_h, &dummy_h, &dummy_h, 8, 2, 64, 16, 0.1f, nullptr, 0, 0, 16, nullptr) != ES_ERR_INVALID_ARG) {
        ok = false;
    }
    if (es_nvfp4_paged_attn_wide_verify_gated(
            &dummy_h, &dummy_u, &dummy_u, nullptr, &dummy_u, &dummy_u, nullptr, nullptr,
            &dummy, &dummy_h, &dummy_h, &dummy_h, 8, 2, 128, 16, 0.1f, &dummy_i, 1, 0, 0, nullptr) != ES_OK) {
        ok = false;
    }
    report_case("wide_verify_arg_guards", ok, 0.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    int fails = 0;

    test_arg_guards(fails);

    const int32_t row_counts[] = {2, 8, 16, 32, 64, 128};

    // Fixture 1: G=8 (16 Q heads, 2 KV heads), head_dim=128, page_size=16, 32 pages (512 tokens).
    {
        Xorshift32 rng(0x5EA1u);
        SealedKvFixture kv128;
        kv128.init(/*pages=*/32, /*ps=*/16, /*n_kvh=*/2, /*hd=*/128, rng);

        // Sparse top-K selection includes prefix pages + an intentionally overlapping tail page (30)
        // to verify zero double-counting with the local tail window.
        const std::vector<int32_t> topk_pages = {0, 2, 5, 9, 13, 17, 30};

        for (int32_t rows : row_counts) {
            const int32_t base_kv = 365;  // non-page-aligned start_pos; base_kv + 128 = 493 <= 512
            char name[96];

            std::snprintf(name, sizeof(name), "dense_wide_verify_hd128_G8_r%d", rows);
            run_wide_verify_case(name, kv128, 16, base_kv, rows, false, nullptr, 0, false, args, rng, fails);

            std::snprintf(name, sizeof(name), "dense_mr_ex_hd128_G8_r%d", rows);
            run_wide_verify_case(name, kv128, 16, base_kv, rows, true, nullptr, 0, false, args, rng, fails);

            std::snprintf(name, sizeof(name), "qsa_topk_wide_verify_hd128_G8_r%d", rows);
            run_wide_verify_case(name, kv128, 16, base_kv, rows, false, &topk_pages, 4, false, args, rng, fails);
        }

        // Fused gated + suh + FWHT-128 checks (dense and sparse top-K).
        const int32_t gated_rows[] = {16, 64, 128};
        for (int32_t rows : gated_rows) {
            const int32_t base_kv = 365;
            char name[96];
            std::snprintf(name, sizeof(name), "gated_had_dense_hd128_G8_r%d", rows);
            run_wide_verify_case(name, kv128, 16, base_kv, rows, false, nullptr, 0, true, args, rng, fails);

            std::snprintf(name, sizeof(name), "gated_had_qsa_topk_hd128_G8_r%d", rows);
            run_wide_verify_case(name, kv128, 16, base_kv, rows, false, &topk_pages, 4, true, args, rng, fails);
        }
    }

    // Fixture 2: G=4 (8 Q heads, 2 KV heads), head_dim=256, page_size=16, 24 pages (384 tokens).
    {
        Xorshift32 rng(0x5EA2u);
        SealedKvFixture kv256;
        kv256.init(/*pages=*/24, /*ps=*/16, /*n_kvh=*/2, /*hd=*/256, rng);

        const std::vector<int32_t> topk_pages = {0, 3, 6, 10, 12};
        const int32_t hd256_rows[] = {2, 16, 64, 128};
        for (int32_t rows : hd256_rows) {
            const int32_t base_kv = 245;  // base_kv + 128 = 373 <= 384
            char name[96];

            std::snprintf(name, sizeof(name), "dense_wide_verify_hd256_G4_r%d", rows);
            run_wide_verify_case(name, kv256, 8, base_kv, rows, false, nullptr, 0, false, args, rng, fails);

            std::snprintf(name, sizeof(name), "qsa_topk_wide_verify_hd256_G4_r%d", rows);
            run_wide_verify_case(name, kv256, 8, base_kv, rows, false, &topk_pages, 3, false, args, rng, fails);
        }

        run_wide_verify_case(
            "gated_had_dense_hd256_G4_r128", kv256, 8, 245, 128, false, nullptr, 0, true, args, rng, fails);
    }

    // Roofline (GB/s, bytes_moved) + sabotage / negative-control RED arm on real-dim SealKV wide verify.
    {
        Xorshift32 rng(0x5EA3u);
        SealedKvFixture kv_r;
        const int32_t pages = 32, ps = 16, n_kvh = 2, n_qh = 16, hd = 128, rows = 64, base_kv = 365;
        kv_r.init(pages, ps, n_kvh, hd, rng);
        const size_t q_n = (size_t)rows * n_qh * hd;
        std::vector<half> h_q(q_n);
        fill_rand_f16(h_q, rng, -0.5f, 0.5f);
        law33::GuardedBuf<half> g_q(q_n), g_out(q_n);
        g_q.upload(h_q);
        g_out.poison_and_verify(0x1);

        int32_t *d_bt = nullptr, *d_cl = nullptr;
        std::vector<int32_t> h_bt(pages);
        for (int32_t p = 0; p < pages; ++p) h_bt[p] = p;
        const int32_t cl = base_kv + rows;
        CUDA_CHECK(cudaMalloc(&d_bt, pages * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_cl, sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), pages * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cl, &cl, sizeof(int32_t), cudaMemcpyHostToDevice));
        EsGraphDesc desc = {};
        desc.active_rows = 1;
        desc.bucket_rows = 1;
        desc.max_seq_pages = pages;
        desc.extra_tokens = rows;
        desc.d_cache_seqlens = d_cl;
        desc.d_block_table = d_bt;
        const float sm_scale = 1.0f / std::sqrt((float)hd);

        auto launch = [&]() {
            ES_CHECK(es_nvfp4_paged_attn_wide_verify(
                g_q.cptr(), kv_r.d_knv, kv_r.d_ksc, kv_r.d_kmean,
                kv_r.d_vnv, kv_r.d_vsc, kv_r.d_fp16, kv_r.d_pslot,
                &desc, g_out.ptr(), n_qh, n_kvh, hd, ps, sm_scale, nullptr, 0, 0, rows, nullptr));
        };
        const double bytes_moved = (double)(q_n * 2) * sizeof(half)
                                 + (double)(pages * ps * n_kvh * hd);
        const law33::RooflineMetrics rm = law33::measure_roofline(2, 10, bytes_moved, launch);
        std::vector<half> h_clean = g_out.download();
        const bool can_ok = g_q.verify_canaries("wv_q") && g_out.verify_canaries("wv_out");

        // Sabotage RED arm: perturb q and verify output diverges.
        std::vector<half> h_q_sab = h_q;
        for (size_t i = 0; i < q_n; ++i) h_q_sab[i] = f32_to_f16(-f16_to_f32(h_q_sab[i]));
        g_q.upload(h_q_sab);
        g_out.poison_and_verify(0x2);
        launch();
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> h_sab = g_out.download();
        const bool sab_ok = (std::memcmp(h_clean.data(), h_sab.data(), q_n * sizeof(half)) != 0);
        law33::report_roofline("wide_verify_roofline_sabotage",
                               rm.ms > 0.0 && rm.gbs > 0.0 && can_ok && sab_ok,
                               0.0, 0.0, rm, "NVFP4 wide verify", fails);
        law33::run_canary_self_test(fails);
        CUDA_CHECK(cudaFree(d_bt));
        CUDA_CHECK(cudaFree(d_cl));
    }

    std::printf("test_sealkv_wide_verify: %s (fails=%d)\n", fails == 0 ? "ALL PASS" : "FAILED", fails);
    return fails == 0 ? 0 : 1;
}
