// KV-cache, paged NVFP4 attention, PHOTON compression, and SRH scoring suite.
//
// Proven invariants:
// 1. es_nvfp4_paged_attn_decode_gated_suh_had: mixed sealed-NVFP4 + open-tail
//    FP16 paged decode attention with sigmoid gate, SUH flip, and FWHT-128
//    matches FP32 reference (max_abs < 5e-3, rel_l2 < 3e-3).
// 2. es_nvfp4_paged_attn_decode_mr: multi-row causal paged decode across sealed
//    NVFP4 and open-tail FP16 pages matches FP32 reference (max_abs < 5e-3,
//    rel_l2 < 3e-3).
// 3. es_nvfp4_paged_attn_prefill: multi-sequence causal prefill over mixed
//    NVFP4 + FP16 pages matches FP32 reference (max_abs < 5e-3, rel_l2 < 3e-3).
// 4. es_kv_append_fp16: bit-exact (max_abs == 0) scatter into slot-indexed FP16
//    open-tail pages for both decode (extra_tokens = 1) and prefill (6).
// 5. es_kv_append_nvfp4 & es_nvfp4_dequant_kv_layer_f16_kvarn: NVFP4 write
//    roundtrip matches source within quantization error (rel_l2 < 0.12), and
//    dequant matches CPU decode (max_abs < 2e-3, rel_l2 < 1e-3).
// 6. es_photon_compress_streams_f32: norm-weighted energy-preserving prefix
//    compression with exact tail preservation matches FP32 reference
//    (max_abs < 1e-4, rel_l2 < 1e-5).
// 7. es_compute_srh_head_scores_f32: grouped Q/K cosine similarity with exact
//    zero-norm guard (denom <= 1e-6 -> 0.0) matches FP32 reference
//    (max_abs < 1e-5, rel_l2 < 1e-5).
#include "es_kernels/kv_attn.h"
#include "es_kernels/kv_cache.h"
#include "test_common.cuh"
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

constexpr float kHad128Scale = 0.08838834764831845f;  // 1 / sqrt(128)

inline void poison_f16_dev(void* d_ptr, size_t n) {
    std::vector<uint16_t> h(n, 0x7E00u);
    CUDA_CHECK(cudaMemcpy(d_ptr, h.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice));
}

inline void poison_f32_dev(void* d_ptr, size_t n) {
    std::vector<uint32_t> h(n, 0x7FC00000u);
    CUDA_CHECK(cudaMemcpy(d_ptr, h.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));
}

inline void poison_u8_dev(void* d_ptr, size_t n) {
    CUDA_CHECK(cudaMemset(d_ptr, 0xFF, n));
}

inline bool has_nonfinite_f16(const std::vector<half>& v) {
    for (half h : v) {
        float f = f16_to_f32(h);
        if (std::isnan(f) || std::isinf(f)) return true;
    }
    return false;
}

inline bool has_nonfinite_f32(const std::vector<float>& v) {
    for (float f : v) {
        if (std::isnan(f) || std::isinf(f)) return true;
    }
    return false;
}

inline float sigmoid_ref(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline void fwht128_inplace(float x[128]) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    for (int i = 0; i < 128; ++i) x[i] *= kHad128Scale;
}

inline float e2m1_lut_host(uint8_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

inline float fp8_e4m3_to_f32_host(__nv_fp8_e4m3 x) {
    return static_cast<float>(x);
}

inline void ref_paged_attn_row_f32(
    const half* q_row,
    const std::vector<uint8_t>& k_nvfp4,
    const std::vector<__nv_fp8_e4m3>& k_scales,
    const std::vector<half>& k_mean,
    const std::vector<uint8_t>& v_nvfp4,
    const std::vector<__nv_fp8_e4m3>& v_scales,
    const std::vector<half>& sealkv_fp16,
    const std::vector<int32_t>& page_fp16_slot,
    const int32_t* block_table,
    int32_t kv_limit,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale,
    float* out_row_f32)
{
    const int64_t slot_plane = static_cast<int64_t>(page_size) * num_kv_heads * head_dim;
    const int g_ratio = num_q_heads / num_kv_heads;
    const int blocks_per_head = head_dim / 16;

    std::vector<double> scores(static_cast<size_t>(kv_limit));

    for (int qh = 0; qh < num_q_heads; ++qh) {
        const int kvh = qh / g_ratio;
        const half* qp = q_row + static_cast<size_t>(qh) * head_dim;
        double max_s = -1e30;

        for (int pos = 0; pos < kv_limit; ++pos) {
            int p_idx = pos / page_size;
            int t = pos % page_size;
            int phys = block_table[p_idx];
            int slot = page_fp16_slot.empty() ? -1 : page_fp16_slot[phys];

            double dot = 0.0;
            if (slot >= 0) {
                int64_t base = static_cast<int64_t>(slot) * 2 * slot_plane +
                               (static_cast<int64_t>(t) * num_kv_heads + kvh) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(f16_to_f32(qp[d])) *
                           static_cast<double>(f16_to_f32(sealkv_fp16[static_cast<size_t>(base + d)]));
                }
            } else {
                int64_t pk_base = (static_cast<int64_t>(phys) * page_size + t) * (num_kv_heads * (head_dim / 2)) +
                                  static_cast<int64_t>(kvh) * (head_dim / 2);
                int64_t sc_base = (static_cast<int64_t>(phys) * page_size + t) * (num_kv_heads * blocks_per_head) +
                                  static_cast<int64_t>(kvh) * blocks_per_head;
                int64_t km_base = (static_cast<int64_t>(phys) * num_kv_heads + kvh) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    uint8_t kb = k_nvfp4[static_cast<size_t>(pk_base + (d >> 1))];
                    uint8_t nib = (d & 1) ? (kb >> 4) : (kb & 0xFu);
                    float ks = fp8_e4m3_to_f32_host(k_scales[static_cast<size_t>(sc_base + (d >> 4))]);
                    float km = k_mean.empty() ? 0.0f : f16_to_f32(k_mean[static_cast<size_t>(km_base + d)]);
                    float kv = e2m1_lut_host(nib) * ks + km;
                    dot += static_cast<double>(f16_to_f32(qp[d])) * static_cast<double>(kv);
                }
            }
            double sc = dot * static_cast<double>(sm_scale);
            scores[static_cast<size_t>(pos)] = sc;
            if (sc > max_s) max_s = sc;
        }

        std::vector<double> acc(static_cast<size_t>(head_dim), 0.0);
        double denom = 0.0;
        for (int pos = 0; pos < kv_limit; ++pos) {
            double w = std::exp(scores[static_cast<size_t>(pos)] - max_s);
            denom += w;
            int p_idx = pos / page_size;
            int t = pos % page_size;
            int phys = block_table[p_idx];
            int slot = page_fp16_slot.empty() ? -1 : page_fp16_slot[phys];

            if (slot >= 0) {
                int64_t base = (static_cast<int64_t>(slot) * 2 + 1) * slot_plane +
                               (static_cast<int64_t>(t) * num_kv_heads + kvh) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    acc[static_cast<size_t>(d)] += w * static_cast<double>(f16_to_f32(sealkv_fp16[static_cast<size_t>(base + d)]));
                }
            } else {
                int64_t pk_base = (static_cast<int64_t>(phys) * page_size + t) * (num_kv_heads * (head_dim / 2)) +
                                  static_cast<int64_t>(kvh) * (head_dim / 2);
                int64_t sc_base = (static_cast<int64_t>(phys) * page_size + t) * (num_kv_heads * blocks_per_head) +
                                  static_cast<int64_t>(kvh) * blocks_per_head;
                for (int d = 0; d < head_dim; ++d) {
                    uint8_t vb = v_nvfp4[static_cast<size_t>(pk_base + (d >> 1))];
                    uint8_t nib = (d & 1) ? (vb >> 4) : (vb & 0xFu);
                    float vs = fp8_e4m3_to_f32_host(v_scales[static_cast<size_t>(sc_base + (d >> 4))]);
                    acc[static_cast<size_t>(d)] += w * static_cast<double>(e2m1_lut_host(nib) * vs);
                }
            }
        }
        float* op = out_row_f32 + static_cast<size_t>(qh) * head_dim;
        for (int d = 0; d < head_dim; ++d) {
            op[d] = (denom > 0.0) ? static_cast<float>(acc[static_cast<size_t>(d)] / denom) : 0.0f;
        }
    }
}

void test_nvfp4_paged_attn_decode_gated_suh_had(const TestArgs& args, int& fails) {
    const int32_t num_q_heads = 8;
    const int32_t num_kv_heads = 2;
    const int32_t head_dim = 128;
    const int32_t page_size = 16;
    const int32_t num_pages = 3;
    const int32_t kv_len = 40;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int64_t slot_plane = static_cast<int64_t>(page_size) * num_kv_heads * head_dim;

    Xorshift32 rng(0x2010u);
    const size_t q_n = static_cast<size_t>(num_q_heads) * head_dim;
    const size_t fp16_n = static_cast<size_t>(num_pages) * 2 * static_cast<size_t>(slot_plane);
    const size_t nv_n = static_cast<size_t>(num_pages) * page_size * num_kv_heads * (head_dim / 2);
    const size_t sc_n = static_cast<size_t>(num_pages) * page_size * num_kv_heads * (head_dim / 16);
    const size_t km_n = static_cast<size_t>(num_pages) * num_kv_heads * head_dim;

    std::vector<half> h_q(q_n), h_gate(q_n), h_suh(q_n), h_fp16(fp16_n);
    fill_rand_f16(h_q, rng, -0.5f, 0.5f);
    fill_rand_f16(h_gate, rng, -0.8f, 0.8f);
    fill_rand_f16(h_fp16, rng, -0.5f, 0.5f);
    for (size_t i = 0; i < q_n; ++i) h_suh[i] = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);

    std::vector<int32_t> h_seal_slots = {0, 1, 2};
    std::vector<int32_t> h_seal_ids = {0, 1, 2};
    std::vector<int32_t> h_live_slots = {-1, -1, 2};  // pages 0,1 sealed NVFP4; page 2 open-tail FP16
    std::vector<int32_t> h_bt = {0, 1, 2};
    int32_t h_seqlen = kv_len, h_rid = 0;

    half *d_q = nullptr, *d_gate = nullptr, *d_suh = nullptr, *d_fp16 = nullptr, *d_kmean = nullptr, *d_out = nullptr;
    uint8_t *d_knv = nullptr, *d_vnv = nullptr;
    __nv_fp8_e4m3 *d_ksc = nullptr, *d_vsc = nullptr;
    int32_t *d_pslot = nullptr, *d_pids = nullptr, *d_bt = nullptr, *d_seq = nullptr, *d_rid = nullptr;

    CUDA_CHECK(cudaMalloc(&d_q, q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_gate, q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_suh, q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_fp16, fp16_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kmean, km_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_knv, nv_n));
    CUDA_CHECK(cudaMalloc(&d_vnv, nv_n));
    CUDA_CHECK(cudaMalloc(&d_ksc, sc_n));
    CUDA_CHECK(cudaMalloc(&d_vsc, sc_n));
    CUDA_CHECK(cudaMalloc(&d_pslot, num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pids, num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_bt, num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seq, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rid, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), q_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), q_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fp16, h_fp16.data(), fp16_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_seal_slots.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pids, h_seal_ids.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seq, &h_seqlen, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rid, &h_rid, sizeof(int32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_sealkv_seal_page(d_fp16, d_pslot, d_knv, d_ksc, d_kmean, d_vnv, d_vsc,
                                 num_pages, page_size, num_kv_heads, head_dim, d_pids, nullptr));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_live_slots.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_knv(nv_n), h_vnv(nv_n);
    std::vector<__nv_fp8_e4m3> h_ksc(sc_n), h_vsc(sc_n);
    std::vector<half> h_kmean(km_n);
    CUDA_CHECK(cudaMemcpy(h_knv.data(), d_knv, nv_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vnv.data(), d_vnv, nv_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ksc.data(), d_ksc, sc_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vsc.data(), d_vsc, sc_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_kmean.data(), d_kmean, km_n * sizeof(half), cudaMemcpyDeviceToHost));

    EsGraphDesc desc = {};
    desc.active_rows = 1;
    desc.bucket_rows = 1;
    desc.max_seq_pages = num_pages;
    desc.extra_tokens = 0;
    desc.d_cache_seqlens = d_seq;
    desc.d_block_table = d_bt;
    desc.d_row_ids = d_rid;

    poison_f16_dev(d_out, q_n);
    ES_CHECK(es_nvfp4_paged_attn_decode_gated_suh_had(
        d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc,
        d_gate, d_suh, d_out, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
        nullptr, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got(q_n);
    CUDA_CHECK(cudaMemcpy(got.data(), d_out, q_n * sizeof(half), cudaMemcpyDeviceToHost));

    std::vector<float> ref_attn(q_n, 0.0f);
    ref_paged_attn_row_f32(h_q.data(), h_knv, h_ksc, h_kmean, h_vnv, h_vsc,
                           h_fp16, h_live_slots, h_bt.data(), kv_len,
                           num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, ref_attn.data());

    std::vector<float> ref_had(q_n, 0.0f);
    for (int qh = 0; qh < num_q_heads; ++qh) {
        float buf[128];
        for (int d = 0; d < 128; ++d) {
            size_t idx = static_cast<size_t>(qh) * 128 + d;
            buf[d] = ref_attn[idx] * sigmoid_ref(f16_to_f32(h_gate[idx])) * f16_to_f32(h_suh[idx]);
        }
        fwht128_inplace(buf);
        for (int d = 0; d < 128; ++d) ref_had[static_cast<size_t>(qh) * 128 + d] = buf[d];
    }

    ErrStats e = compute_err_f16(got.data(), ref_had.data(), q_n);
    bool ok = !has_nonfinite_f16(got) && e.max_abs < 5e-3f && e.rel_l2 < 3e-3f;

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_nvfp4_paged_attn_decode_gated_suh_had(
            d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc,
            d_gate, d_suh, d_out, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
            nullptr, 0, nullptr));
    }, args.warmup, args.iters);

    report_case("es_nvfp4_paged_attn_decode_gated_suh_had", ok, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_gate));
    CUDA_CHECK(cudaFree(d_suh));
    CUDA_CHECK(cudaFree(d_fp16));
    CUDA_CHECK(cudaFree(d_kmean));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_knv));
    CUDA_CHECK(cudaFree(d_vnv));
    CUDA_CHECK(cudaFree(d_ksc));
    CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_pslot));
    CUDA_CHECK(cudaFree(d_pids));
    CUDA_CHECK(cudaFree(d_bt));
    CUDA_CHECK(cudaFree(d_seq));
    CUDA_CHECK(cudaFree(d_rid));
}

void test_nvfp4_paged_attn_decode_mr(const TestArgs& args, int& fails) {
    const int32_t rows = 4;
    const int32_t num_q_heads = 8;
    const int32_t num_kv_heads = 2;
    const int32_t head_dim = 128;
    const int32_t page_size = 16;
    const int32_t total_kv = 64;
    const int32_t base_kv = total_kv - rows;
    const int32_t num_pages = total_kv / page_size;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int64_t slot_plane = static_cast<int64_t>(page_size) * num_kv_heads * head_dim;

    Xorshift32 rng(0x2011u);
    const size_t q_n = static_cast<size_t>(rows) * num_q_heads * head_dim;
    const size_t fp16_n = static_cast<size_t>(num_pages) * 2 * static_cast<size_t>(slot_plane);
    const size_t nv_n = static_cast<size_t>(num_pages) * page_size * num_kv_heads * (head_dim / 2);
    const size_t sc_n = static_cast<size_t>(num_pages) * page_size * num_kv_heads * (head_dim / 16);
    const size_t km_n = static_cast<size_t>(num_pages) * num_kv_heads * head_dim;

    std::vector<half> h_q(q_n), h_fp16(fp16_n);
    fill_rand_f16(h_q, rng, -0.5f, 0.5f);
    fill_rand_f16(h_fp16, rng, -0.5f, 0.5f);

    std::vector<int32_t> h_seal_slots(num_pages), h_seal_ids(num_pages), h_live_slots(num_pages, -1), h_bt(num_pages);
    for (int p = 0; p < num_pages; ++p) {
        h_seal_slots[p] = p;
        h_seal_ids[p] = p;
        h_bt[p] = p;
    }
    h_live_slots[num_pages - 1] = num_pages - 1;
    int32_t h_rid = 0;

    half *d_q = nullptr, *d_fp16 = nullptr, *d_kmean = nullptr, *d_out = nullptr;
    uint8_t *d_knv = nullptr, *d_vnv = nullptr;
    __nv_fp8_e4m3 *d_ksc = nullptr, *d_vsc = nullptr;
    int32_t *d_pslot = nullptr, *d_pids = nullptr, *d_bt = nullptr, *d_seq = nullptr, *d_rid = nullptr;

    CUDA_CHECK(cudaMalloc(&d_q, q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_fp16, fp16_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kmean, km_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_knv, nv_n));
    CUDA_CHECK(cudaMalloc(&d_vnv, nv_n));
    CUDA_CHECK(cudaMalloc(&d_ksc, sc_n));
    CUDA_CHECK(cudaMalloc(&d_vsc, sc_n));
    CUDA_CHECK(cudaMalloc(&d_pslot, num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pids, num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_bt, num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seq, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rid, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fp16, h_fp16.data(), fp16_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_seal_slots.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pids, h_seal_ids.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seq, &base_kv, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rid, &h_rid, sizeof(int32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_sealkv_seal_page(d_fp16, d_pslot, d_knv, d_ksc, d_kmean, d_vnv, d_vsc,
                                 num_pages, page_size, num_kv_heads, head_dim, d_pids, nullptr));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_live_slots.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_knv(nv_n), h_vnv(nv_n);
    std::vector<__nv_fp8_e4m3> h_ksc(sc_n), h_vsc(sc_n);
    std::vector<half> h_kmean(km_n);
    CUDA_CHECK(cudaMemcpy(h_knv.data(), d_knv, nv_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vnv.data(), d_vnv, nv_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ksc.data(), d_ksc, sc_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vsc.data(), d_vsc, sc_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_kmean.data(), d_kmean, km_n * sizeof(half), cudaMemcpyDeviceToHost));

    EsGraphDesc desc = {};
    desc.active_rows = 1;
    desc.bucket_rows = 1;
    desc.max_seq_pages = num_pages;
    desc.extra_tokens = rows;
    desc.d_cache_seqlens = d_seq;
    desc.d_block_table = d_bt;
    desc.d_row_ids = d_rid;

    poison_f16_dev(d_out, q_n);
    ES_CHECK(es_nvfp4_paged_attn_decode_mr(
        d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc, d_out,
        num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr, 0, rows, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got(q_n);
    CUDA_CHECK(cudaMemcpy(got.data(), d_out, q_n * sizeof(half), cudaMemcpyDeviceToHost));

    std::vector<float> ref(q_n, 0.0f);
    for (int r = 0; r < rows; ++r) {
        ref_paged_attn_row_f32(
            h_q.data() + static_cast<size_t>(r) * num_q_heads * head_dim,
            h_knv, h_ksc, h_kmean, h_vnv, h_vsc, h_fp16, h_live_slots, h_bt.data(),
            base_kv + r + 1, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
            ref.data() + static_cast<size_t>(r) * num_q_heads * head_dim);
    }

    ErrStats e = compute_err_f16(got.data(), ref.data(), q_n);
    bool ok = !has_nonfinite_f16(got) && e.max_abs < 5e-3f && e.rel_l2 < 3e-3f;

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_nvfp4_paged_attn_decode_mr(
            d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc, d_out,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr, 0, rows, nullptr));
    }, args.warmup, args.iters);

    report_case("es_nvfp4_paged_attn_decode_mr", ok, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_fp16));
    CUDA_CHECK(cudaFree(d_kmean));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_knv));
    CUDA_CHECK(cudaFree(d_vnv));
    CUDA_CHECK(cudaFree(d_ksc));
    CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_pslot));
    CUDA_CHECK(cudaFree(d_pids));
    CUDA_CHECK(cudaFree(d_bt));
    CUDA_CHECK(cudaFree(d_seq));
    CUDA_CHECK(cudaFree(d_rid));
}

void test_nvfp4_paged_attn_prefill(const TestArgs& args, int& fails) {
    const int32_t active_rows = 2;
    const int32_t extra_tokens = 20;
    const int32_t total_tokens = active_rows * extra_tokens;
    const int32_t prefix_lens[2] = {12, 8};
    const int32_t num_q_heads = 8;
    const int32_t num_kv_heads = 2;
    const int32_t head_dim = 128;
    const int32_t page_size = 16;
    const int32_t max_seq_pages = 3;
    const int32_t phys_pages = active_rows * max_seq_pages;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int64_t slot_plane = static_cast<int64_t>(page_size) * num_kv_heads * head_dim;

    Xorshift32 rng(0x2012u);
    const size_t q_n = static_cast<size_t>(total_tokens) * num_q_heads * head_dim;
    const size_t fp16_n = static_cast<size_t>(phys_pages) * 2 * static_cast<size_t>(slot_plane);
    const size_t nv_n = static_cast<size_t>(phys_pages) * page_size * num_kv_heads * (head_dim / 2);
    const size_t sc_n = static_cast<size_t>(phys_pages) * page_size * num_kv_heads * (head_dim / 16);
    const size_t km_n = static_cast<size_t>(phys_pages) * num_kv_heads * head_dim;

    std::vector<half> h_q(q_n), h_fp16(fp16_n);
    fill_rand_f16(h_q, rng, -0.45f, 0.45f);
    fill_rand_f16(h_fp16, rng, -0.45f, 0.45f);

    std::vector<int32_t> h_seal_slots(phys_pages), h_seal_ids(phys_pages), h_live_slots(phys_pages, -1);
    for (int p = 0; p < phys_pages; ++p) { h_seal_slots[p] = p; h_seal_ids[p] = p; }
    // Last page of each sequence stays in FP16 open-tail; earlier pages use NVFP4.
    h_live_slots[2] = 2;
    h_live_slots[5] = 5;
    std::vector<int32_t> h_bt = {0, 1, 2, 3, 4, 5};
    std::vector<int32_t> h_seq = {prefix_lens[0], prefix_lens[1]};
    std::vector<int32_t> h_rids = {0, 1};

    half *d_q = nullptr, *d_fp16 = nullptr, *d_kmean = nullptr, *d_out = nullptr;
    uint8_t *d_knv = nullptr, *d_vnv = nullptr;
    __nv_fp8_e4m3 *d_ksc = nullptr, *d_vsc = nullptr;
    int32_t *d_pslot = nullptr, *d_pids = nullptr, *d_bt = nullptr, *d_seq = nullptr, *d_rids = nullptr;

    CUDA_CHECK(cudaMalloc(&d_q, q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_fp16, fp16_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kmean, km_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, q_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_knv, nv_n));
    CUDA_CHECK(cudaMalloc(&d_vnv, nv_n));
    CUDA_CHECK(cudaMalloc(&d_ksc, sc_n));
    CUDA_CHECK(cudaMalloc(&d_vsc, sc_n));
    CUDA_CHECK(cudaMalloc(&d_pslot, phys_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pids, phys_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seq, h_seq.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rids, h_rids.size() * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fp16, h_fp16.data(), fp16_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_seal_slots.data(), phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pids, h_seal_ids.data(), phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seq, h_seq.data(), h_seq.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rids, h_rids.data(), h_rids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    ES_CHECK(es_sealkv_seal_page(d_fp16, d_pslot, d_knv, d_ksc, d_kmean, d_vnv, d_vsc,
                                 phys_pages, page_size, num_kv_heads, head_dim, d_pids, nullptr));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_live_slots.data(), phys_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_knv(nv_n), h_vnv(nv_n);
    std::vector<__nv_fp8_e4m3> h_ksc(sc_n), h_vsc(sc_n);
    std::vector<half> h_kmean(km_n);
    CUDA_CHECK(cudaMemcpy(h_knv.data(), d_knv, nv_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vnv.data(), d_vnv, nv_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ksc.data(), d_ksc, sc_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vsc.data(), d_vsc, sc_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_kmean.data(), d_kmean, km_n * sizeof(half), cudaMemcpyDeviceToHost));

    EsGraphDesc desc = {};
    desc.active_rows = active_rows;
    desc.bucket_rows = active_rows;
    desc.max_seq_pages = max_seq_pages;
    desc.extra_tokens = extra_tokens;
    desc.d_cache_seqlens = d_seq;
    desc.d_block_table = d_bt;
    desc.d_row_ids = d_rids;

    poison_f16_dev(d_out, q_n);
    ES_CHECK(es_nvfp4_paged_attn_prefill(
        d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc, d_out,
        total_tokens, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got(q_n);
    CUDA_CHECK(cudaMemcpy(got.data(), d_out, q_n * sizeof(half), cudaMemcpyDeviceToHost));

    std::vector<float> ref(q_n, 0.0f);
    for (int r = 0; r < active_rows; ++r) {
        for (int t = 0; t < extra_tokens; ++t) {
            int tok_g = r * extra_tokens + t;
            ref_paged_attn_row_f32(
                h_q.data() + static_cast<size_t>(tok_g) * num_q_heads * head_dim,
                h_knv, h_ksc, h_kmean, h_vnv, h_vsc, h_fp16, h_live_slots,
                h_bt.data() + static_cast<size_t>(r) * max_seq_pages,
                prefix_lens[r] + t + 1, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
                ref.data() + static_cast<size_t>(tok_g) * num_q_heads * head_dim);
        }
    }

    ErrStats e = compute_err_f16(got.data(), ref.data(), q_n);
    bool ok = !has_nonfinite_f16(got) && e.max_abs < 5e-3f && e.rel_l2 < 3e-3f;

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_nvfp4_paged_attn_prefill(
            d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_fp16, d_pslot, &desc, d_out,
            total_tokens, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr));
    }, args.warmup, args.iters);

    report_case("es_nvfp4_paged_attn_prefill", ok, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_fp16));
    CUDA_CHECK(cudaFree(d_kmean));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_knv));
    CUDA_CHECK(cudaFree(d_vnv));
    CUDA_CHECK(cudaFree(d_ksc));
    CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_pslot));
    CUDA_CHECK(cudaFree(d_pids));
    CUDA_CHECK(cudaFree(d_bt));
    CUDA_CHECK(cudaFree(d_seq));
    CUDA_CHECK(cudaFree(d_rids));
}

void test_kv_append_fp16(const TestArgs& args, int& fails) {
    const int32_t active_rows = 2;
    const int32_t num_kv_heads = 2;
    const int32_t head_dim = 128;
    const int32_t page_size = 16;
    const int32_t max_seq_pages = 3;
    const int32_t num_slots = 4;
    const int64_t slot_plane = static_cast<int64_t>(page_size) * num_kv_heads * head_dim;
    const size_t sealkv_n = static_cast<size_t>(num_slots) * 2 * static_cast<size_t>(slot_plane);

    Xorshift32 rng(0x2013u);
    std::vector<int32_t> h_bt = {1, 2, 0,  3, 0, 1};
    std::vector<int32_t> h_pslot = {2, 0, 3, 1};
    std::vector<int32_t> h_rids = {0, 1};

    half* d_sealkv = nullptr;
    int32_t *d_bt = nullptr, *d_pslot = nullptr, *d_seq = nullptr, *d_rids = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sealkv, sealkv_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pslot, h_pslot.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seq, active_rows * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rids, active_rows * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_pslot.data(), h_pslot.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rids, h_rids.data(), active_rows * sizeof(int32_t), cudaMemcpyHostToDevice));

    bool all_ok = true;
    float worst_err = 0.0f;

    // Exercise both decode (extra_tokens=1) and prefill (extra_tokens=6) paths.
    const int32_t extras[2] = {1, 6};
    const int32_t base_pos[2][2] = {{3, 14}, {13, 15}};
    half *d_k_bench = nullptr, *d_v_bench = nullptr;

    for (int pass = 0; pass < 2; ++pass) {
        int32_t extra = extras[pass];
        size_t kv_n = static_cast<size_t>(active_rows) * extra * num_kv_heads * head_dim;
        std::vector<half> h_k(kv_n), h_v(kv_n);
        fill_rand_f16(h_k, rng, -1.0f, 1.0f);
        fill_rand_f16(h_v, rng, -1.0f, 1.0f);

        half *d_k = nullptr, *d_v = nullptr;
        CUDA_CHECK(cudaMalloc(&d_k, kv_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_v, kv_n * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), kv_n * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), kv_n * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_seq, base_pos[pass], active_rows * sizeof(int32_t), cudaMemcpyHostToDevice));

        poison_f16_dev(d_sealkv, sealkv_n);
        EsGraphDesc desc = {};
        desc.active_rows = active_rows;
        desc.bucket_rows = active_rows;
        desc.max_seq_pages = max_seq_pages;
        desc.extra_tokens = extra;
        desc.d_cache_seqlens = d_seq;
        desc.d_block_table = d_bt;
        desc.d_row_ids = d_rids;

        ES_CHECK(es_kv_append_fp16(d_k, d_v, d_sealkv, d_pslot, &desc, num_kv_heads, head_dim, page_size, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> got(sealkv_n);
        CUDA_CHECK(cudaMemcpy(got.data(), d_sealkv, sealkv_n * sizeof(half), cudaMemcpyDeviceToHost));

        for (int r = 0; r < active_rows; ++r) {
            for (int t_off = 0; t_off < extra; ++t_off) {
                int pos = base_pos[pass][r] + t_off;
                int p_idx = pos / page_size;
                int t = pos % page_size;
                int phys = h_bt[static_cast<size_t>(r) * max_seq_pages + p_idx];
                int slot = h_pslot[phys];
                for (int kvh = 0; kvh < num_kv_heads; ++kvh) {
                    for (int d = 0; d < head_dim; ++d) {
                        size_t src_off = ((static_cast<size_t>(r) * extra + t_off) * num_kv_heads + kvh) * head_dim + d;
                        size_t tok_off = (static_cast<size_t>(t) * num_kv_heads + kvh) * head_dim + d;
                        float gk = f16_to_f32(got[(static_cast<size_t>(slot) * 2 + 0) * slot_plane + tok_off]);
                        float gv = f16_to_f32(got[(static_cast<size_t>(slot) * 2 + 1) * slot_plane + tok_off]);
                        float rk = f16_to_f32(h_k[src_off]);
                        float rv = f16_to_f32(h_v[src_off]);
                        if (std::isnan(gk) || std::isnan(gv)) all_ok = false;
                        worst_err = std::max(worst_err, std::max(std::fabs(gk - rk), std::fabs(gv - rv)));
                    }
                }
            }
        }
        if (pass == 1) {
            d_k_bench = d_k;
            d_v_bench = d_v;
        } else {
            CUDA_CHECK(cudaFree(d_k));
            CUDA_CHECK(cudaFree(d_v));
        }
    }

    EsGraphDesc desc_b = {};
    desc_b.active_rows = active_rows;
    desc_b.bucket_rows = active_rows;
    desc_b.max_seq_pages = max_seq_pages;
    desc_b.extra_tokens = extras[1];
    desc_b.d_cache_seqlens = d_seq;
    desc_b.d_block_table = d_bt;
    desc_b.d_row_ids = d_rids;

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_kv_append_fp16(d_k_bench, d_v_bench, d_sealkv, d_pslot, &desc_b, num_kv_heads, head_dim, page_size, nullptr));
    }, args.warmup, args.iters);

    report_case("es_kv_append_fp16", all_ok && worst_err == 0.0f, worst_err, 0.0f, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_k_bench));
    CUDA_CHECK(cudaFree(d_v_bench));
    CUDA_CHECK(cudaFree(d_sealkv));
    CUDA_CHECK(cudaFree(d_bt));
    CUDA_CHECK(cudaFree(d_pslot));
    CUDA_CHECK(cudaFree(d_seq));
    CUDA_CHECK(cudaFree(d_rids));
}

void test_kv_append_nvfp4_and_dequant(const TestArgs& args, int& fails) {
    const int32_t num_kv_heads = 2;
    const int32_t head_dim = 128;
    const int32_t page_size = 16;
    const int32_t kv_len = 36;  // 2 full NVFP4 pages (32 toks) + 4 toks on page 2 (FP16 open-tail)
    const int32_t num_pages = 3;
    const int64_t slot_plane = static_cast<int64_t>(page_size) * num_kv_heads * head_dim;

    Xorshift32 rng(0x2014u);
    const size_t flat_n = static_cast<size_t>(kv_len) * num_kv_heads * head_dim;
    const size_t nv_n = static_cast<size_t>(num_pages) * page_size * num_kv_heads * (head_dim / 2);
    const size_t sc_n = static_cast<size_t>(num_pages) * page_size * num_kv_heads * (head_dim / 16);
    const size_t sealkv_n = static_cast<size_t>(num_pages) * 2 * static_cast<size_t>(slot_plane);

    std::vector<half> h_k(flat_n), h_v(flat_n);
    fill_rand_f16(h_k, rng, -1.5f, 1.5f);
    fill_rand_f16(h_v, rng, -1.5f, 1.5f);

    std::vector<int32_t> h_bt = {2, 0, 1};
    std::vector<int32_t> h_pslot = {-1, 0, -1};  // phys page 1 (logical page 2) uses FP16 slot 0
    int32_t h_seq0 = 0, h_rid0 = 0;

    half *d_k = nullptr, *d_v = nullptr, *d_sealkv = nullptr, *d_k_flat = nullptr, *d_v_flat = nullptr;
    uint8_t *d_knv = nullptr, *d_vnv = nullptr;
    __nv_fp8_e4m3 *d_ksc = nullptr, *d_vsc = nullptr;
    int32_t *d_bt = nullptr, *d_pslot = nullptr, *d_seq = nullptr, *d_rid = nullptr;

    CUDA_CHECK(cudaMalloc(&d_k, flat_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v, flat_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sealkv, sealkv_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_flat, flat_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v_flat, flat_n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_knv, nv_n));
    CUDA_CHECK(cudaMalloc(&d_vnv, nv_n));
    CUDA_CHECK(cudaMalloc(&d_ksc, sc_n));
    CUDA_CHECK(cudaMalloc(&d_vsc, sc_n));
    CUDA_CHECK(cudaMalloc(&d_bt, num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pslot, num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seq, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rid, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), flat_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), flat_n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pslot, h_pslot.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seq, &h_seq0, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rid, &h_rid0, sizeof(int32_t), cudaMemcpyHostToDevice));

    poison_u8_dev(d_knv, nv_n);
    poison_u8_dev(d_vnv, nv_n);
    poison_u8_dev(d_ksc, sc_n);
    poison_u8_dev(d_vsc, sc_n);
    poison_f16_dev(d_sealkv, sealkv_n);

    EsGraphDesc desc = {};
    desc.active_rows = 1;
    desc.bucket_rows = 1;
    desc.max_seq_pages = num_pages;
    desc.extra_tokens = kv_len;
    desc.d_cache_seqlens = d_seq;
    desc.d_block_table = d_bt;
    desc.d_row_ids = d_rid;

    ES_CHECK(es_kv_append_nvfp4(d_k, d_v, d_knv, d_ksc, nullptr, d_vnv, d_vsc, &desc, num_kv_heads, head_dim, page_size, nullptr));
    ES_CHECK(es_kv_append_fp16(d_k, d_v, d_sealkv, d_pslot, &desc, num_kv_heads, head_dim, page_size, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_knv(nv_n), h_vnv(nv_n);
    std::vector<__nv_fp8_e4m3> h_ksc(sc_n), h_vsc(sc_n);
    CUDA_CHECK(cudaMemcpy(h_knv.data(), d_knv, nv_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vnv.data(), d_vnv, nv_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ksc.data(), d_ksc, sc_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vsc.data(), d_vsc, sc_n, cudaMemcpyDeviceToHost));

    std::vector<float> cpu_k_deq(flat_n), cpu_v_deq(flat_n), h_k_f32(flat_n), h_v_f32(flat_n);
    const int blocks_per_head = head_dim / 16;
    for (int tok = 0; tok < kv_len; ++tok) {
        int p_idx = tok / page_size;
        int t = tok % page_size;
        int phys = h_bt[p_idx];
        for (int kvh = 0; kvh < num_kv_heads; ++kvh) {
            int64_t pk_base = (static_cast<int64_t>(phys) * page_size + t) * (num_kv_heads * (head_dim / 2)) + kvh * (head_dim / 2);
            int64_t sc_base = (static_cast<int64_t>(phys) * page_size + t) * (num_kv_heads * blocks_per_head) + kvh * blocks_per_head;
            for (int d = 0; d < head_dim; ++d) {
                size_t idx = (static_cast<size_t>(tok) * num_kv_heads + kvh) * head_dim + d;
                h_k_f32[idx] = f16_to_f32(h_k[idx]);
                h_v_f32[idx] = f16_to_f32(h_v[idx]);
                if (h_pslot[phys] >= 0) {
                    cpu_k_deq[idx] = h_k_f32[idx];
                    cpu_v_deq[idx] = h_v_f32[idx];
                } else {
                    uint8_t kb = h_knv[static_cast<size_t>(pk_base + (d >> 1))];
                    uint8_t vb = h_vnv[static_cast<size_t>(pk_base + (d >> 1))];
                    uint8_t kn = (d & 1) ? (kb >> 4) : (kb & 0xFu);
                    uint8_t vn = (d & 1) ? (vb >> 4) : (vb & 0xFu);
                    float ks = fp8_e4m3_to_f32_host(h_ksc[static_cast<size_t>(sc_base + (d >> 4))]);
                    float vs = fp8_e4m3_to_f32_host(h_vsc[static_cast<size_t>(sc_base + (d >> 4))]);
                    cpu_k_deq[idx] = e2m1_lut_host(kn) * ks;
                    cpu_v_deq[idx] = e2m1_lut_host(vn) * vs;
                }
            }
        }
    }
    ErrStats ert_k = compute_err_f32(cpu_k_deq.data(), h_k_f32.data(), flat_n);
    ErrStats ert_v = compute_err_f32(cpu_v_deq.data(), h_v_f32.data(), flat_n);
    bool app_ok = !has_nonfinite_f32(cpu_k_deq) && !has_nonfinite_f32(cpu_v_deq) &&
                  std::max(ert_k.rel_l2, ert_v.rel_l2) < 0.12f;

    CudaTimer timer;
    float us_app = timer.measure_us([&]() {
        ES_CHECK(es_kv_append_nvfp4(d_k, d_v, d_knv, d_ksc, nullptr, d_vnv, d_vsc, &desc, num_kv_heads, head_dim, page_size, nullptr));
    }, args.warmup, args.iters);
    report_case("es_kv_append_nvfp4", app_ok, std::max(ert_k.max_abs, ert_v.max_abs),
                std::max(ert_k.rel_l2, ert_v.rel_l2), us_app, 0.0, 0.0, fails);

    // es_nvfp4_dequant_kv_layer_f16_kvarn must match CPU dequant.
    poison_f16_dev(d_k_flat, flat_n);
    poison_f16_dev(d_v_flat, flat_n);
    ES_CHECK(es_nvfp4_dequant_kv_layer_f16_kvarn(
        d_knv, d_ksc, nullptr, nullptr, d_vnv, d_vsc, d_sealkv, nullptr, d_bt, d_pslot,
        d_k_flat, d_v_flat, kv_len, num_kv_heads, head_dim, page_size, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> got_kf(flat_n), got_vf(flat_n);
    CUDA_CHECK(cudaMemcpy(got_kf.data(), d_k_flat, flat_n * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_vf.data(), d_v_flat, flat_n * sizeof(half), cudaMemcpyDeviceToHost));

    ErrStats edk = compute_err_f16(got_kf.data(), cpu_k_deq.data(), flat_n);
    ErrStats edv = compute_err_f16(got_vf.data(), cpu_v_deq.data(), flat_n);
    bool deq_ok = !has_nonfinite_f16(got_kf) && !has_nonfinite_f16(got_vf) &&
                  std::max(edk.max_abs, edv.max_abs) < 2e-3f && std::max(edk.rel_l2, edv.rel_l2) < 1e-3f;

    float us_deq = timer.measure_us([&]() {
        ES_CHECK(es_nvfp4_dequant_kv_layer_f16_kvarn(
            d_knv, d_ksc, nullptr, nullptr, d_vnv, d_vsc, d_sealkv, nullptr, d_bt, d_pslot,
            d_k_flat, d_v_flat, kv_len, num_kv_heads, head_dim, page_size, 0, nullptr));
    }, args.warmup, args.iters);
    report_case("es_nvfp4_dequant_kv_layer_f16_kvarn", deq_ok, std::max(edk.max_abs, edv.max_abs),
                std::max(edk.rel_l2, edv.rel_l2), us_deq, static_cast<double>(flat_n * 4), 0.0, fails);

    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_sealkv));
    CUDA_CHECK(cudaFree(d_k_flat));
    CUDA_CHECK(cudaFree(d_v_flat));
    CUDA_CHECK(cudaFree(d_knv));
    CUDA_CHECK(cudaFree(d_vnv));
    CUDA_CHECK(cudaFree(d_ksc));
    CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_bt));
    CUDA_CHECK(cudaFree(d_pslot));
    CUDA_CHECK(cudaFree(d_seq));
    CUDA_CHECK(cudaFree(d_rid));
}

void test_photon_compress_streams_f32(const TestArgs& args, int& fails) {
    const int32_t rows_in = 19;
    const int32_t tail_keep = 5;
    const int32_t stride = 4;
    const int32_t hidden_dim = 128;
    const int32_t hc_mult = 4;
    const int32_t prefix_rows = rows_in - tail_keep;                  // 14
    const int32_t comp_prefix = (prefix_rows + stride - 1) / stride;  // 4
    const int32_t rows_out = comp_prefix + tail_keep;                 // 9
    const size_t row_stride = static_cast<size_t>(hc_mult) * hidden_dim;
    const size_t in_n = static_cast<size_t>(rows_in) * row_stride;
    const size_t out_n = static_cast<size_t>(rows_out) * row_stride;

    Xorshift32 rng(0x2020u);
    std::vector<float> h_in(in_n);
    fill_rand_f32(h_in, rng, -1.0f, 1.0f);

    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, in_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, out_n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), in_n * sizeof(float), cudaMemcpyHostToDevice));

    poison_f32_dev(d_out, out_n);
    ES_CHECK(es_photon_compress_streams_f32(d_in, d_out, rows_in, tail_keep, stride, hidden_dim, hc_mult, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got(out_n);
    CUDA_CHECK(cudaMemcpy(got.data(), d_out, out_n * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> ref(out_n, 0.0f);
    for (int out_r = 0; out_r < rows_out; ++out_r) {
        for (int h = 0; h < hc_mult; ++h) {
            size_t out_off = static_cast<size_t>(out_r) * row_stride + static_cast<size_t>(h) * hidden_dim;
            if (out_r >= comp_prefix) {
                int in_r = prefix_rows + (out_r - comp_prefix);
                size_t in_off = static_cast<size_t>(in_r) * row_stride + static_cast<size_t>(h) * hidden_dim;
                for (int d = 0; d < hidden_dim; ++d) ref[out_off + d] = h_in[in_off + d];
                continue;
            }
            int t0 = out_r * stride;
            int t1 = std::min(t0 + stride, prefix_rows);
            int clen = t1 - t0;
            double w_sum = 0.0, e_sq = 0.0;
            std::vector<double> acc(static_cast<size_t>(hidden_dim), 0.0);
            for (int t = t0; t < t1; ++t) {
                size_t in_off = static_cast<size_t>(t) * row_stride + static_cast<size_t>(h) * hidden_dim;
                double sq = 0.0;
                for (int d = 0; d < hidden_dim; ++d) {
                    double v = h_in[in_off + d];
                    sq += v * v;
                }
                double wt = std::sqrt(sq) + 1e-6;
                w_sum += wt;
                e_sq += sq;
                for (int d = 0; d < hidden_dim; ++d) acc[static_cast<size_t>(d)] += wt * h_in[in_off + d];
            }
            double inv_w = (w_sum > 0.0) ? (1.0 / w_sum) : 0.0;
            double y_sq = 0.0;
            for (int d = 0; d < hidden_dim; ++d) {
                double y = acc[static_cast<size_t>(d)] * inv_w;
                y_sq += y * y;
            }
            double y_norm = std::sqrt(y_sq);
            double target = std::sqrt(e_sq / static_cast<double>(clen));
            double gain = (y_norm > 1e-6) ? std::min(target / y_norm, std::sqrt(static_cast<double>(clen))) : 1.0;
            double fscale = inv_w * gain;
            for (int d = 0; d < hidden_dim; ++d) ref[out_off + d] = static_cast<float>(acc[static_cast<size_t>(d)] * fscale);
        }
    }

    ErrStats e = compute_err_f32(got.data(), ref.data(), out_n);
    bool ok = !has_nonfinite_f32(got) && e.max_abs < 1e-4f && e.rel_l2 < 1e-5f;

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_photon_compress_streams_f32(d_in, d_out, rows_in, tail_keep, stride, hidden_dim, hc_mult, nullptr));
    }, args.warmup, args.iters);

    report_case("es_photon_compress_streams_f32", ok, e.max_abs, e.rel_l2,
                us, static_cast<double>((in_n + out_n) * sizeof(float)), 0.0, fails);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}

void test_compute_srh_head_scores_f32(const TestArgs& args, int& fails) {
    const int32_t num_q_heads = 16;
    const int32_t num_kv_heads = 4;
    const int32_t head_dim = 128;
    const int32_t group_size = num_q_heads / num_kv_heads;

    Xorshift32 rng(0x2021u);
    std::vector<half> h_q(static_cast<size_t>(num_q_heads) * head_dim);
    std::vector<half> h_k(static_cast<size_t>(num_kv_heads) * head_dim);
    fill_rand_f16(h_q, rng, -1.0f, 1.0f);
    fill_rand_f16(h_k, rng, -1.0f, 1.0f);
    // Zero out last Q head to exercise the denom <= 1e-6 -> 0.0 guard.
    for (int d = 0; d < head_dim; ++d) h_q[static_cast<size_t>(num_q_heads - 1) * head_dim + d] = f32_to_f16(0.0f);

    half *d_q = nullptr, *d_k = nullptr;
    float* d_scores = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_scores, static_cast<size_t>(num_q_heads) * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));

    poison_f32_dev(d_scores, static_cast<size_t>(num_q_heads));
    ES_CHECK(es_compute_srh_head_scores_f32(d_q, d_k, d_scores, num_q_heads, num_kv_heads, head_dim, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got(static_cast<size_t>(num_q_heads));
    CUDA_CHECK(cudaMemcpy(got.data(), d_scores, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> ref(static_cast<size_t>(num_q_heads), 0.0f);
    for (int qh = 0; qh < num_q_heads; ++qh) {
        int kvh = qh / group_size;
        double dot = 0.0, qsq = 0.0, ksq = 0.0;
        for (int d = 0; d < head_dim; ++d) {
            double qv = f16_to_f32(h_q[static_cast<size_t>(qh) * head_dim + d]);
            double kv = f16_to_f32(h_k[static_cast<size_t>(kvh) * head_dim + d]);
            dot += qv * kv;
            qsq += qv * qv;
            ksq += kv * kv;
        }
        double denom = std::sqrt(qsq) * std::sqrt(ksq);
        ref[static_cast<size_t>(qh)] = (denom > 1e-6) ? static_cast<float>(dot / denom) : 0.0f;
    }

    ErrStats e = compute_err_f32(got.data(), ref.data(), static_cast<size_t>(num_q_heads));
    bool ok = !has_nonfinite_f32(got) && e.max_abs < 1e-5f && e.rel_l2 < 1e-5f;

    CudaTimer timer;
    float us = timer.measure_us([&]() {
        ES_CHECK(es_compute_srh_head_scores_f32(d_q, d_k, d_scores, num_q_heads, num_kv_heads, head_dim, nullptr));
    }, args.warmup, args.iters);

    report_case("es_compute_srh_head_scores_f32", ok, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_scores));
}

void test_aqua_kv_all_6(int& fails) {
    Xorshift32 rng(0xA0AA01u);
    const int32_t num_tokens = 4;
    const int32_t d_in_a = 32;
    const int32_t d_in_b = 16;
    const int32_t d_out = 64;
    const int32_t group_size = 32;
    const int32_t total = num_tokens * d_out;
    const int32_t num_groups = total / group_size;

    std::vector<half> h_xa((size_t)num_tokens * d_in_a), h_xb((size_t)num_tokens * d_in_b);
    std::vector<half> h_w((size_t)(d_in_a + d_in_b) * d_out), h_b(d_out);
    std::vector<half> h_y(total);
    fill_rand_f16(h_xa, rng, -0.5f, 0.5f);
    fill_rand_f16(h_xb, rng, -0.5f, 0.5f);
    fill_rand_f16(h_w, rng, -0.3f, 0.3f);
    fill_rand_f16(h_b, rng, -0.2f, 0.2f);
    fill_rand_f16(h_y, rng, -1.5f, 1.5f);

    // 1. es_aqua_kv_predict_f16
    std::vector<float> ref_pred(total, 0.0f);
    for (int32_t t = 0; t < num_tokens; ++t) {
        for (int32_t j = 0; j < d_out; ++j) {
            double acc = f16_to_f32(h_b[j]);
            for (int32_t i = 0; i < d_in_a; ++i) {
                acc += (double)f16_to_f32(h_xa[(size_t)t * d_in_a + i]) *
                       (double)f16_to_f32(h_w[(size_t)i * d_out + j]);
            }
            for (int32_t i = 0; i < d_in_b; ++i) {
                acc += (double)f16_to_f32(h_xb[(size_t)t * d_in_b + i]) *
                       (double)f16_to_f32(h_w[(size_t)(d_in_a + i) * d_out + j]);
            }
            ref_pred[(size_t)t * d_out + j] = (float)acc;
        }
    }

    half *d_xa = nullptr, *d_xb = nullptr, *d_w = nullptr, *d_b = nullptr;
    half *d_pred = nullptr, *d_y = nullptr, *d_rec1 = nullptr, *d_rec2 = nullptr, *d_fused = nullptr;
    uint8_t *d_c2 = nullptr, *d_c4 = nullptr;
    float *d_s2 = nullptr, *d_s4 = nullptr, *d_m4 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_xa, h_xa.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_xb, h_xb.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_pred, total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y, total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_rec1, total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_rec2, total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_fused, total * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_c2, (size_t)total / 4));
    CUDA_CHECK(cudaMalloc(&d_c4, (size_t)total / 2));
    CUDA_CHECK(cudaMalloc(&d_s2, (size_t)num_groups * 2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_s4, (size_t)num_groups * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_m4, (size_t)num_groups * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_xa, h_xa.data(), h_xa.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xb, h_xb.data(), h_xb.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, h_y.data(), h_y.size() * sizeof(half), cudaMemcpyHostToDevice));

    poison_f16_dev(d_pred, total);
    ES_CHECK(es_aqua_kv_predict_f16(d_xa, d_xb, d_w, d_b, d_pred, num_tokens, d_in_a, d_in_b, d_out, nullptr));
    std::vector<half> h_pred(total);
    CUDA_CHECK(cudaMemcpy(h_pred.data(), d_pred, total * sizeof(half), cudaMemcpyDeviceToHost));
    ErrStats ep = compute_err_f16(h_pred.data(), ref_pred.data(), total);
    bool g_pred = (es_aqua_kv_predict_f16(nullptr, d_xb, d_w, d_b, d_pred, num_tokens, d_in_a, d_in_b, d_out, nullptr) == ES_ERR_INVALID_ARG);
    report_case("es_aqua_kv_predict_f16", g_pred && !has_nonfinite_f16(h_pred) && ep.max_abs < 3e-3f,
                ep.max_abs, ep.rel_l2, 0.0f, 0.0, 0.0, fails);

    // 2 & 3. es_aqua_kv_quant_residual_2bit + es_aqua_kv_dequant_reconstruct_f16 (both uniform=0 and lloyd_max=1)
    bool q2_ok = true, dq2_ok = true, fus_ok = true;
    float q2_err = 0.0f, dq2_err = 0.0f, fus_err = 0.0f;
    std::vector<float> h_yf(total);
    for (int i = 0; i < total; ++i) h_yf[i] = f16_to_f32(h_y[i]);
    for (int mode = 0; mode < 2; ++mode) {
        poison_f16_dev(d_rec1, total);
        poison_f16_dev(d_rec2, total);
        poison_f16_dev(d_fused, total);
        ES_CHECK(es_aqua_kv_quant_residual_2bit(d_y, d_pred, d_c2, d_s2, d_rec1, num_tokens, d_out, group_size, mode, nullptr));
        ES_CHECK(es_aqua_kv_dequant_reconstruct_f16(d_c2, d_s2, d_pred, d_rec2, num_tokens, d_out, group_size, mode, nullptr));
        // Fused predict + dequant uses x_a only (d_in_a, d_w[:d_in_a])
        ES_CHECK(es_aqua_kv_fused_predict_dequant_f16(
            d_xa, d_w, d_b, d_c2, d_s2, nullptr, d_fused, num_tokens, d_in_a, d_out, group_size, mode, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> r1(total), r2(total), rf(total);
        CUDA_CHECK(cudaMemcpy(r1.data(), d_rec1, total * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(r2.data(), d_rec2, total * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(rf.data(), d_fused, total * sizeof(half), cudaMemcpyDeviceToHost));
        std::vector<float> r1f(total);
        for (int i = 0; i < total; ++i) r1f[i] = f16_to_f32(r1[i]);
        ErrStats eq = compute_err_f16(r1.data(), h_yf.data(), total);
        ErrStats ed = compute_err_f16(r2.data(), r1f.data(), total);
        q2_err = std::max(q2_err, eq.rel_l2);
        dq2_err = std::max(dq2_err, ed.max_abs);
        if (has_nonfinite_f16(r1) || eq.rel_l2 > 0.42f) q2_ok = false;
        if (has_nonfinite_f16(r2) || ed.max_abs != 0.0f) dq2_ok = false;

        // Verify fused_predict_dequant matches (predict_a + dequant_residual)
        ES_CHECK(es_aqua_kv_predict_f16(d_xa, nullptr, d_w, d_b, d_pred, num_tokens, d_in_a, 0, d_out, nullptr));
        ES_CHECK(es_aqua_kv_dequant_reconstruct_f16(d_c2, d_s2, d_pred, d_rec2, num_tokens, d_out, group_size, mode, nullptr));
        CUDA_CHECK(cudaMemcpy(r2.data(), d_rec2, total * sizeof(half), cudaMemcpyDeviceToHost));
        std::vector<float> r2f(total);
        for (int i = 0; i < total; ++i) r2f[i] = f16_to_f32(r2[i]);
        ErrStats ef = compute_err_f16(rf.data(), r2f.data(), total);
        fus_err = std::max(fus_err, ef.max_abs);
        if (has_nonfinite_f16(rf) || ef.max_abs > 3e-3f) fus_ok = false;

        // Restore full pred for mode=1
        ES_CHECK(es_aqua_kv_predict_f16(d_xa, d_xb, d_w, d_b, d_pred, num_tokens, d_in_a, d_in_b, d_out, nullptr));
    }
    report_case("es_aqua_kv_quant_residual_2bit", q2_ok, q2_err, q2_err, 0.0f, 0.0, 0.0, fails);
    report_case("es_aqua_kv_dequant_reconstruct_f16", dq2_ok, dq2_err, 0.0f, 0.0f, 0.0, 0.0, fails);
    report_case("es_aqua_kv_fused_predict_dequant_f16", fus_ok, fus_err, 0.0f, 0.0f, 0.0, 0.0, fails);

    // 4 & 5. es_aqua_kv_anchor_4bit_quant_f16 + es_aqua_kv_anchor_4bit_dequant_f16 (asym + sym)
    bool a4_ok = true;
    float a4_err = 0.0f;
    for (int asym = 0; asym < 2; ++asym) {
        float* mins_p = asym ? d_m4 : nullptr;
        poison_f16_dev(d_rec1, total);
        ES_CHECK(es_aqua_kv_anchor_4bit_quant_f16(d_y, d_c4, d_s4, mins_p, num_tokens, d_out, group_size, nullptr));
        ES_CHECK(es_aqua_kv_anchor_4bit_dequant_f16(d_c4, d_s4, mins_p, d_rec1, num_tokens, d_out, group_size, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> r4(total);
        CUDA_CHECK(cudaMemcpy(r4.data(), d_rec1, total * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats ea = compute_err_f16(r4.data(), h_yf.data(), total);
        a4_err = std::max(a4_err, ea.rel_l2);
        if (has_nonfinite_f16(r4) || ea.rel_l2 > 0.16f) a4_ok = false;
    }
    bool g4 = (es_aqua_kv_anchor_4bit_quant_f16(nullptr, d_c4, d_s4, d_m4, num_tokens, d_out, group_size, nullptr) == ES_ERR_INVALID_ARG) &&
              (es_aqua_kv_anchor_4bit_dequant_f16(nullptr, d_s4, d_m4, d_rec1, num_tokens, d_out, group_size, nullptr) == ES_ERR_INVALID_ARG);
    report_case("es_aqua_kv_anchor_4bit_quant_dequant", a4_ok && g4, a4_err, a4_err, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_xa));
    CUDA_CHECK(cudaFree(d_xb));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_pred));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_rec1));
    CUDA_CHECK(cudaFree(d_rec2)); CUDA_CHECK(cudaFree(d_fused));
    CUDA_CHECK(cudaFree(d_c2)); CUDA_CHECK(cudaFree(d_c4));
    CUDA_CHECK(cudaFree(d_s2));
    CUDA_CHECK(cudaFree(d_s4));
    CUDA_CHECK(cudaFree(d_m4));
}

void test_sgf_rerope_qsa_repool_and_mr_gated(int& fails) {
    Xorshift32 rng(0x56F001u);

    // 1. es_sgf_rerope_slots_f16: zero-delta identity + (+d, -d) roundtrip + norm preservation
    {
        const int32_t n_slots = 4, n_kv_heads = 2, head_dim = 128, rot_dim = 64;
        const size_t total = (size_t)n_slots * n_kv_heads * head_dim;
        std::vector<half> h_k(total);
        fill_rand_f16(h_k, rng, -1.0f, 1.0f);
        std::vector<float> h_dp_zero = {0.0f, 0.0f, 0.0f, 0.0f};
        std::vector<float> h_dp_pos = {0.0f, 17.0f, 128.0f, -43.0f};
        std::vector<float> h_dp_neg = {0.0f, -17.0f, -128.0f, 43.0f};

        half* d_k = nullptr;
        float* d_dp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_k, total * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_dp, n_slots * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), total * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dp, h_dp_zero.data(), n_slots * sizeof(float), cudaMemcpyHostToDevice));
        ES_CHECK(es_sgf_rerope_slots_f16(d_k, d_dp, n_slots, n_kv_heads, head_dim, rot_dim, 10000.0f, 1.0f, nullptr));
        std::vector<half> h_z(total);
        CUDA_CHECK(cudaMemcpy(h_z.data(), d_k, total * sizeof(half), cudaMemcpyDeviceToHost));
        bool id_ok = (std::memcmp(h_z.data(), h_k.data(), total * sizeof(half)) == 0);

        CUDA_CHECK(cudaMemcpy(d_dp, h_dp_pos.data(), n_slots * sizeof(float), cudaMemcpyHostToDevice));
        ES_CHECK(es_sgf_rerope_slots_f16(d_k, d_dp, n_slots, n_kv_heads, head_dim, rot_dim, 10000.0f, 1.0f, nullptr));
        // Independent CPU oracle: every token row (slot) must rotate by its own delta.
        std::vector<float> h_fwd_ref(total, 0.0f);
        for (int s = 0; s < n_slots; ++s) {
            for (int hh = 0; hh < n_kv_heads; ++hh) {
                const int64_t base = ((int64_t)s * n_kv_heads + hh) * head_dim;
                for (int p = 0; p < rot_dim / 2; ++p) {
                    const double freq = 1.0 / std::pow(10000.0, (2.0 * p) / (double)rot_dim);
                    const double ang = (double)h_dp_pos[s] * freq;
                    const float sv = (float)std::sin(ang);
                    const float cv = (float)std::cos(ang);
                    const float x0 = f16_to_f32(h_k[base + p]);
                    const float x1 = f16_to_f32(h_k[base + p + rot_dim / 2]);
                    h_fwd_ref[base + p] = x0 * cv - x1 * sv;
                    h_fwd_ref[base + p + rot_dim / 2] = x1 * cv + x0 * sv;
                }
                for (int d = rot_dim; d < head_dim; ++d) {
                    h_fwd_ref[base + d] = f16_to_f32(h_k[base + d]);
                }
            }
        }
        std::vector<half> h_fwd(total);
        CUDA_CHECK(cudaMemcpy(h_fwd.data(), d_k, total * sizeof(half), cudaMemcpyDeviceToHost));
        ErrStats ef = compute_err_f16(h_fwd.data(), h_fwd_ref.data(), total);
        bool fwd_ok = (ef.max_abs < 5e-3f) && (ef.rel_l2 < 3e-3f);
        // Rows 1..n_slots-1 must actually differ from the input (not left unrotated).
        bool multi_row_ok = true;
        for (int s = 1; s < n_slots; ++s) {
            float row_diff = 0.0f;
            for (int hh = 0; hh < n_kv_heads; ++hh) {
                const int64_t base = ((int64_t)s * n_kv_heads + hh) * head_dim;
                for (int d = 0; d < rot_dim; ++d) {
                    row_diff = std::max(row_diff, std::fabs(f16_to_f32(h_fwd[base + d]) - f16_to_f32(h_k[base + d])));
                }
            }
            if (row_diff < 0.01f) multi_row_ok = false;
        }
        CUDA_CHECK(cudaMemcpy(d_dp, h_dp_neg.data(), n_slots * sizeof(float), cudaMemcpyHostToDevice));
        ES_CHECK(es_sgf_rerope_slots_f16(d_k, d_dp, n_slots, n_kv_heads, head_dim, rot_dim, 10000.0f, 1.0f, nullptr));
        std::vector<half> h_rt(total);
        CUDA_CHECK(cudaMemcpy(h_rt.data(), d_k, total * sizeof(half), cudaMemcpyDeviceToHost));
        std::vector<float> ref_k(total);
        for (size_t i = 0; i < total; ++i) ref_k[i] = f16_to_f32(h_k[i]);
        ErrStats er = compute_err_f16(h_rt.data(), ref_k.data(), total);
        bool g_ok = (es_sgf_rerope_slots_f16(nullptr, d_dp, n_slots, n_kv_heads, head_dim, rot_dim, 10000.0f, 1.0f, nullptr) == ES_ERR_INVALID_ARG);
        report_case("es_sgf_rerope_slots_f16", id_ok && g_ok && fwd_ok && multi_row_ok && er.max_abs < 5e-3f && er.rel_l2 < 3e-3f,
                    std::max(er.max_abs, ef.max_abs), er.rel_l2, 0.0f, 0.0, 0.0, fails);
        CUDA_CHECK(cudaFree(d_k)); CUDA_CHECK(cudaFree(d_dp));
    }

    // 2. es_qsa_repool_nvfp4_f16 + 3. es_nvfp4_paged_attn_decode_mr_gated
    {
        const int32_t num_pages = 2, page_size = 16, num_q_heads = 8, num_kv_heads = 2, head_dim = 128;
        const int32_t rows = 2, seq_len = 24; // page 0 sealed NVFP4, page 1 FP16 open tail
        const int64_t slot_plane = (int64_t)page_size * num_kv_heads * head_dim;
        const size_t sealkv_n = (size_t)num_pages * 2 * (size_t)slot_plane;
        const size_t nv_n = (size_t)num_pages * page_size * num_kv_heads * (head_dim / 2);
        const size_t sc_n = (size_t)num_pages * page_size * num_kv_heads * (head_dim / 16);
        const size_t pool_n = (size_t)num_pages * 128;
        const size_t q_n = (size_t)rows * num_q_heads * head_dim;

        std::vector<half> h_sealkv(sealkv_n), h_q(q_n), h_gate(q_n), h_suh((size_t)num_q_heads * head_dim);
        fill_rand_f16(h_sealkv, rng, -0.8f, 0.8f);
        fill_rand_f16(h_q, rng, -0.6f, 0.6f);
        fill_rand_f16(h_gate, rng, -2.0f, 2.0f);
        for (auto& s : h_suh) s = f32_to_f16((rng.next_u32() & 1u) ? 1.0f : -1.0f);
        std::vector<int32_t> h_bt = {0, 1};
        std::vector<int32_t> h_pslot = {0, 1};
        std::vector<int32_t> h_pids = {0, 1};
        int32_t h_cache_len = seq_len - rows;

        half *d_sealkv = nullptr, *d_q = nullptr, *d_gate = nullptr, *d_suh = nullptr;
        half *d_out_mr = nullptr, *d_out_gated = nullptr, *d_pool = nullptr, *d_kmean = nullptr;
        uint8_t *d_knv = nullptr, *d_vnv = nullptr;
        __nv_fp8_e4m3 *d_ksc = nullptr, *d_vsc = nullptr;
        int32_t *d_bt = nullptr, *d_pslot = nullptr, *d_pids = nullptr, *d_clen = nullptr;
        CUDA_CHECK(cudaMalloc(&d_sealkv, sealkv_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_q, q_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_gate, q_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_suh, h_suh.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out_mr, q_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out_gated, q_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_pool, pool_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_kmean, (size_t)num_pages * num_kv_heads * head_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_knv, nv_n)); CUDA_CHECK(cudaMalloc(&d_vnv, nv_n));
        CUDA_CHECK(cudaMalloc(&d_ksc, sc_n)); CUDA_CHECK(cudaMalloc(&d_vsc, sc_n));
        CUDA_CHECK(cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pslot, h_pslot.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pids, h_pids.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_clen, sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_sealkv, h_sealkv.data(), sealkv_n * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_n * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), q_n * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pslot, h_pslot.data(), h_pslot.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pids, h_pids.data(), h_pids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_clen, &h_cache_len, sizeof(int32_t), cudaMemcpyHostToDevice));
        ES_CHECK(es_sealkv_seal_page(d_sealkv, d_pslot, d_knv, d_ksc, d_kmean, d_vnv, d_vsc,
                                     1, page_size, num_kv_heads, head_dim, d_pids, nullptr));
        h_pslot[0] = -1; // page 0 sealed NVFP4, page 1 FP16 open tail
        CUDA_CHECK(cudaMemcpy(d_pslot, h_pslot.data(), h_pslot.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        // qsa_repool_nvfp4_f16
        poison_f16_dev(d_pool, pool_n);
        ES_CHECK(es_qsa_repool_nvfp4_f16(d_knv, d_ksc, d_kmean, d_sealkv, d_pslot, d_bt, d_pool,
                                         0, seq_len, num_pages, num_kv_heads, head_dim, page_size, nullptr));
        std::vector<half> h_pool(pool_n);
        CUDA_CHECK(cudaMemcpy(h_pool.data(), d_pool, pool_n * sizeof(half), cudaMemcpyDeviceToHost));
        // Verify page 1 (FP16 open tail, tokens 0..7) exact min/max per pooled dim.
        int per_h = 64 / num_kv_heads;
        int d_step = head_dim / per_h;
        float pool_err = 0.0f;
        for (int c = 0; c < 64; ++c) {
            int h = c / per_h, j = c % per_h, dim_idx = j * d_step;
            float mn = 1e30f, mx = -1e30f;
            for (int t = 0; t < seq_len - page_size; ++t) {
                float kv = f16_to_f32(h_sealkv[1 * 2 * slot_plane + ((size_t)t * num_kv_heads + h) * head_dim + dim_idx]);
                mn = std::min(mn, kv); mx = std::max(mx, kv);
            }
            pool_err = std::max(pool_err, std::fabs(f16_to_f32(h_pool[128 + c]) - mn));
            pool_err = std::max(pool_err, std::fabs(f16_to_f32(h_pool[128 + 64 + c]) - mx));
        }
        bool g_rep = (es_qsa_repool_nvfp4_f16(nullptr, d_ksc, d_kmean, d_sealkv, d_pslot, d_bt, d_pool,
                                              0, seq_len, num_pages, num_kv_heads, head_dim, page_size, nullptr) == ES_ERR_INVALID_ARG);
        report_case("es_qsa_repool_nvfp4_f16", g_rep && !has_nonfinite_f16(h_pool) && pool_err == 0.0f,
                    pool_err, 0.0f, 0.0f, 0.0, 0.0, fails);

        // nvfp4_paged_attn_decode_mr_gated vs decode_mr + CPU sigmoid*suh*fwht128
        EsGraphDesc desc = {};
        desc.active_rows = 1;
        desc.bucket_rows = 1;
        desc.max_seq_pages = num_pages;
        desc.extra_tokens = rows;
        desc.d_cache_seqlens = d_clen;
        desc.d_block_table = d_bt;
        desc.d_row_ids = nullptr;
        float sm_scale = 1.0f / std::sqrt((float)head_dim);
        poison_f16_dev(d_out_mr, q_n);
        poison_f16_dev(d_out_gated, q_n);
        ES_CHECK(es_nvfp4_paged_attn_decode_mr(
            d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_sealkv, d_pslot, &desc, d_out_mr,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr, 0, rows, nullptr));
        ES_CHECK(es_nvfp4_paged_attn_decode_mr_gated(
            d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_sealkv, d_pslot, &desc, d_gate, d_suh, d_out_gated,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr, 0, rows, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> h_mr(q_n), h_gt(q_n);
        CUDA_CHECK(cudaMemcpy(h_mr.data(), d_out_mr, q_n * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_gt.data(), d_out_gated, q_n * sizeof(half), cudaMemcpyDeviceToHost));
        int32_t hidden = num_q_heads * head_dim;
        std::vector<float> ref_g(q_n);
        for (int r = 0; r < rows; ++r) {
            for (int blk = 0; blk < hidden; blk += 128) {
                float tmp[128];
                for (int d = 0; d < 128; ++d) {
                    size_t idx = (size_t)r * hidden + blk + d;
                    tmp[d] = f16_to_f32(h_mr[idx]) * sigmoid_ref(f16_to_f32(h_gate[idx])) * f16_to_f32(h_suh[blk + d]);
                }
                fwht128_inplace(tmp);
                for (int d = 0; d < 128; ++d) ref_g[(size_t)r * hidden + blk + d] = tmp[d];
            }
        }
        ErrStats eg = compute_err_f16(h_gt.data(), ref_g.data(), q_n);
        bool g_mr = (es_nvfp4_paged_attn_decode_mr_gated(
            d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_sealkv, d_pslot, &desc, nullptr, d_suh, d_out_gated,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr, 0, rows, 0, nullptr) == ES_ERR_INVALID_ARG);
        report_case("es_nvfp4_paged_attn_decode_mr_gated", g_mr && !has_nonfinite_f16(h_gt) && eg.max_abs < 5e-3f && eg.rel_l2 < 5e-3f,
                    eg.max_abs, eg.rel_l2, 0.0f, 0.0, 0.0, fails);

        // Roofline (bytes_moved, GB/s) on decode_mr + sabotage RED arm (mutated q -> output diverges) + canary self-test.
        const double bytes_moved = (double)(q_n * 2) * sizeof(half) + (double)(num_pages * page_size * num_kv_heads * head_dim);
        const law33::RooflineMetrics rm = law33::measure_roofline(2, 10, bytes_moved, [&]() {
            ES_CHECK(es_nvfp4_paged_attn_decode_mr(
                d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_sealkv, d_pslot, &desc, d_out_mr,
                num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr, 0, rows, nullptr));
        });
        std::vector<half> h_q_sab(q_n, f32_to_f16(3.5f));
        CUDA_CHECK(cudaMemcpy(d_q, h_q_sab.data(), q_n * sizeof(half), cudaMemcpyHostToDevice));
        poison_f16_dev(d_out_mr, q_n);
        ES_CHECK(es_nvfp4_paged_attn_decode_mr(
            d_q, d_knv, d_ksc, d_kmean, d_vnv, d_vsc, d_sealkv, d_pslot, &desc, d_out_mr,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr, 0, rows, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> h_mr_sab(q_n);
        CUDA_CHECK(cudaMemcpy(h_mr_sab.data(), d_out_mr, q_n * sizeof(half), cudaMemcpyDeviceToHost));
        const bool sab_ok = (std::memcmp(h_mr.data(), h_mr_sab.data(), q_n * sizeof(half)) != 0);
        law33::report_roofline("decode_mr_roofline_sabotage", (rm.ms > 0.0 && rm.gbs > 0.0 && sab_ok),
                               0.0, 0.0, rm, "NVFP4 decode_mr", fails);
        law33::run_canary_self_test(fails);

        const es_status_t prewarm_rc = es_sealkv_prewarm_scratch(nullptr);
        report_case("es_sealkv_prewarm_scratch", prewarm_rc == ES_OK,
                    (float)prewarm_rc, 0.0f, 0.0f, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_sealkv));
        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_gate));
        CUDA_CHECK(cudaFree(d_suh));
        CUDA_CHECK(cudaFree(d_out_mr));
        CUDA_CHECK(cudaFree(d_out_gated));
        CUDA_CHECK(cudaFree(d_pool)); CUDA_CHECK(cudaFree(d_kmean));
        CUDA_CHECK(cudaFree(d_knv)); CUDA_CHECK(cudaFree(d_vnv));
        CUDA_CHECK(cudaFree(d_ksc)); CUDA_CHECK(cudaFree(d_vsc));
        CUDA_CHECK(cudaFree(d_bt)); CUDA_CHECK(cudaFree(d_pslot));
        CUDA_CHECK(cudaFree(d_pids)); CUDA_CHECK(cudaFree(d_clen));
    }
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    std::printf("=== test_kv_hotpath (%s) ===\n", args.bench ? "bench" : "quick");
    int fails = 0;

    test_nvfp4_paged_attn_decode_gated_suh_had(args, fails);
    test_nvfp4_paged_attn_decode_mr(args, fails);
    test_nvfp4_paged_attn_prefill(args, fails);
    test_kv_append_fp16(args, fails);
    test_kv_append_nvfp4_and_dequant(args, fails);
    test_photon_compress_streams_f32(args, fails);
    test_compute_srh_head_scores_f32(args, fails);
    test_aqua_kv_all_6(fails);
    test_sgf_rerope_qsa_repool_and_mr_gated(fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
