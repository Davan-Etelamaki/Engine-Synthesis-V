// Scope: First-principles proofs for attention algebra, bit-exact causality, Hydragen LSE, and async shift.
// Targets: es_flash_attn_prefill_*, es_nvfp4_paged_attn_decode*, es_hydragen_*, es_async_attn_shift_*.
// Invariants: Partition-of-unity, shift invariance, memcmp==0 causality, NaN poison, roofline, and sabotage.
#include "es_kernels/kv_attn.h"
#include "es_kernels/kv_cache.h"
#include "test_common.cuh"
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <vector>

namespace {

// ============================================================================
// Helper: Paged KV / SealKV allocation & setup for decode / mr_ex / tree / hydragen
// ============================================================================
struct PagedKvFixture {
    int32_t phys_pages = 0;
    int32_t page_size = 16;
    int32_t num_kv_heads = 4;
    int32_t head_dim = 128;
    size_t slot_plane = 0;
    size_t nv_bytes = 0;
    size_t sc_bytes = 0;
    size_t km_elems = 0;

    std::vector<half> h_fp16;          // [phys_pages, 2, page_size, num_kv_heads, head_dim]
    std::vector<int32_t> h_live_slots; // [phys_pages]

    half* d_fp16 = nullptr;
    half* d_kmean = nullptr;
    uint8_t* d_knv = nullptr;
    uint8_t* d_vnv = nullptr;
    __nv_fp8_e4m3* d_ksc = nullptr;
    __nv_fp8_e4m3* d_vsc = nullptr;
    int32_t* d_pslot = nullptr;
    int32_t* d_pids = nullptr;

    void init(int32_t pages, int32_t pg_sz, int32_t kv_h, int32_t hd) {
        phys_pages = pages;
        page_size = pg_sz;
        num_kv_heads = kv_h;
        head_dim = hd;
        slot_plane = (size_t)page_size * num_kv_heads * head_dim;
        nv_bytes = (size_t)phys_pages * page_size * num_kv_heads * (head_dim / 2);
        sc_bytes = (size_t)phys_pages * page_size * num_kv_heads * (head_dim / 16);
        km_elems = (size_t)phys_pages * num_kv_heads * head_dim;

        h_fp16.assign((size_t)phys_pages * 2 * slot_plane, f32_to_f16(0.0f));
        h_live_slots.resize((size_t)phys_pages);
        for (int32_t p = 0; p < phys_pages; ++p) h_live_slots[p] = p;

        CUDA_CHECK(cudaMalloc(&d_fp16, h_fp16.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_kmean, km_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_knv, nv_bytes));
        CUDA_CHECK(cudaMalloc(&d_vnv, nv_bytes));
        CUDA_CHECK(cudaMalloc(&d_ksc, sc_bytes));
        CUDA_CHECK(cudaMalloc(&d_vsc, sc_bytes));
        CUDA_CHECK(cudaMalloc(&d_pslot, (size_t)phys_pages * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pids, (size_t)phys_pages * sizeof(int32_t)));

        std::vector<int32_t> pids((size_t)phys_pages);
        for (int32_t p = 0; p < phys_pages; ++p) pids[p] = p;
        CUDA_CHECK(cudaMemcpy(d_pids, pids.data(), pids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    void destroy() {
        if (d_fp16) CUDA_CHECK(cudaFree(d_fp16));
        if (d_kmean) CUDA_CHECK(cudaFree(d_kmean));
        if (d_knv) CUDA_CHECK(cudaFree(d_knv));
        if (d_vnv) CUDA_CHECK(cudaFree(d_vnv));
        if (d_ksc) CUDA_CHECK(cudaFree(d_ksc));
        if (d_vsc) CUDA_CHECK(cudaFree(d_vsc));
        if (d_pslot) CUDA_CHECK(cudaFree(d_pslot));
        if (d_pids) CUDA_CHECK(cudaFree(d_pids));
        d_fp16 = d_kmean = nullptr;
        d_knv = d_vnv = nullptr;
        d_ksc = d_vsc = nullptr;
        d_pslot = d_pids = nullptr;
    }

    half& k_at(int32_t p, int32_t t, int32_t h, int32_t d) {
        return h_fp16[(size_t)p * 2 * slot_plane + ((size_t)t * num_kv_heads + h) * head_dim + d];
    }
    half& v_at(int32_t p, int32_t t, int32_t h, int32_t d) {
        return h_fp16[((size_t)p * 2 + 1) * slot_plane + ((size_t)t * num_kv_heads + h) * head_dim + d];
    }

    // Upload h_fp16, seal all pages into NVFP4, then set live page_fp16_slot.
    // sealed_count: pages [0 .. sealed_count-1] marked -1 (NVFP4), rest kept in FP16 slot.
    void upload_and_seal(int32_t sealed_count) {
        std::vector<int32_t> all_slots((size_t)phys_pages);
        for (int32_t p = 0; p < phys_pages; ++p) all_slots[p] = p;
        CUDA_CHECK(cudaMemcpy(d_fp16, h_fp16.data(), h_fp16.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pslot, all_slots.data(), all_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        ES_CHECK(es_sealkv_seal_page(
            d_fp16, d_pslot, d_knv, d_ksc, d_kmean, d_vnv, d_vsc,
            phys_pages, page_size, num_kv_heads, head_dim, d_pids, nullptr));
        for (int32_t p = 0; p < phys_pages; ++p) {
            h_live_slots[p] = (p < sealed_count) ? -1 : p;
        }
        CUDA_CHECK(cudaMemcpy(d_pslot, h_live_slots.data(), h_live_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
};

// ============================================================================
// Theorem 1: Attention Partition-of-Unity, Shift-Invariance, Zero-Scale Mean,
//            and One-Hot Delta Concentration across all 5 attention kernels
// ============================================================================

static void prove_prefill_algebraic_theorems(bool is_triangle, const TestArgs& args, int& fails) {
    Xorshift32 rng(is_triangle ? 0x1102u : 0x1101u);
    const int32_t q_len = is_triangle ? 320 : 64;
    const int32_t kv_len = is_triangle ? 320 : 64;
    const int32_t causal_offset = 0;
    const int32_t num_q_heads = 8;
    const int32_t num_kv_heads = 2;
    const int32_t g_ratio = num_q_heads / num_kv_heads;
    const int32_t head_dim = 128;
    const float sm_scale = 1.0f / std::sqrt((float)head_dim);

    // TriangleMix operates at BC=64 KV-block granularity (BR=64 when num_q_heads*ceil(q_len/128)<128).
    // With q_len=320, sink=64, window=64, last_full=64: Q-tile [192..255] skips KV tile [64..127],
    // while Q-tile [256..319] runs full causal attention.
    const int32_t sink_toks = 64;
    const int32_t win_toks = 64;
    const int32_t last_full = 64;

    const size_t q_elems = (size_t)q_len * num_q_heads * head_dim;
    const size_t kv_elems = (size_t)kv_len * num_kv_heads * head_dim;

    std::vector<half> h_q(q_elems), h_k(kv_elems), h_v(kv_elems), h_out(q_elems);
    half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, q_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, kv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v, kv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, q_elems * sizeof(half)));

    auto run_kernel = [&](float scale) {
        if (is_triangle) {
            ES_CHECK(es_flash_attn_prefill_triangle_f16(
                d_q, d_k, d_v, d_out, q_len, kv_len, num_q_heads, num_kv_heads,
                head_dim, scale, causal_offset, sink_toks, win_toks, last_full, nullptr));
        } else {
            ES_CHECK(es_flash_attn_prefill_flat_f16(
                d_q, d_k, d_v, d_out, q_len, kv_len, num_q_heads, num_kv_heads,
                head_dim, scale, causal_offset, nullptr));
        }
    };

    const char* pfx = is_triangle ? "prefill_triangle" : "prefill_flat";
    CudaTimer timer;

    // 1a. Constant-V Identity: V_t == v_0 => Attn(Q, K, V) == v_0
    {
        fill_rand_f16(h_q, rng, -1.0f, 1.0f);
        fill_rand_f16(h_k, rng, -1.0f, 1.0f);
        std::vector<half> v0((size_t)num_kv_heads * head_dim);
        fill_rand_f16(v0, rng, -1.5f, 1.5f);
        for (int32_t t = 0; t < kv_len; ++t) {
            for (int32_t h = 0; h < num_kv_heads; ++h) {
                for (int32_t d = 0; d < head_dim; ++d) {
                    h_v[((size_t)t * num_kv_heads + h) * head_dim + d] = v0[(size_t)h * head_dim + d];
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), kv_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), kv_elems * sizeof(half), cudaMemcpyHostToDevice));

        float us = timer.measure_us([&]() { run_kernel(sm_scale); }, args.warmup, args.iters);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, q_elems * sizeof(half), cudaMemcpyDeviceToHost));

        std::vector<float> ref(q_elems);
        for (int32_t r = 0; r < q_len; ++r) {
            for (int32_t qh = 0; qh < num_q_heads; ++qh) {
                int32_t kvh = qh / g_ratio;
                for (int32_t d = 0; d < head_dim; ++d) {
                    ref[((size_t)r * num_q_heads + qh) * head_dim + d] = f16_to_f32(v0[(size_t)kvh * head_dim + d]);
                }
            }
        }
        ErrStats e = compute_err_f16(h_out.data(), ref.data(), q_elems);
        char name[64];
        std::snprintf(name, sizeof(name), "thm1a_%s_const_v_unity", pfx);
        report_case(name, e.max_abs < 5e-3f, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);
    }

    // 1b. Key Shift Invariance: K_t -> K_t + c leaves Attn(Q, K, V) invariant
    {
        fill_rand_f16(h_q, rng, -0.5f, 0.5f);
        fill_rand_f16(h_k, rng, -0.5f, 0.5f);
        fill_rand_f16(h_v, rng, -1.0f, 1.0f);
        std::vector<half> c_vec((size_t)num_kv_heads * head_dim);
        fill_rand_f16(c_vec, rng, -1.5f, 1.5f);

        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), kv_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), kv_elems * sizeof(half), cudaMemcpyHostToDevice));
        run_kernel(sm_scale);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> h_out_base(q_elems);
        CUDA_CHECK(cudaMemcpy(h_out_base.data(), d_out, q_elems * sizeof(half), cudaMemcpyDeviceToHost));

        std::vector<half> h_k_shift(kv_elems);
        for (int32_t t = 0; t < kv_len; ++t) {
            for (int32_t h = 0; h < num_kv_heads; ++h) {
                for (int32_t d = 0; d < head_dim; ++d) {
                    size_t idx = ((size_t)t * num_kv_heads + h) * head_dim + d;
                    float shifted = f16_to_f32(h_k[idx]) + f16_to_f32(c_vec[(size_t)h * head_dim + d]);
                    h_k_shift[idx] = f32_to_f16(shifted);
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(d_k, h_k_shift.data(), kv_elems * sizeof(half), cudaMemcpyHostToDevice));
        float us = timer.measure_us([&]() { run_kernel(sm_scale); }, args.warmup, args.iters);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, q_elems * sizeof(half), cudaMemcpyDeviceToHost));

        std::vector<float> ref(q_elems);
        for (size_t i = 0; i < q_elems; ++i) ref[i] = f16_to_f32(h_out_base[i]);
        ErrStats e = compute_err_f16(h_out.data(), ref.data(), q_elems);
        char name[64];
        std::snprintf(name, sizeof(name), "thm1b_%s_key_shift_invar", pfx);
        report_case(name, e.max_abs < 8e-3f && e.rel_l2 < 5e-3f, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);
    }

    // 1c. Zero-Scale Mean Theorem: sm_scale == 0.0f => exact uniform mean over attended V_t
    {
        fill_rand_f16(h_q, rng, -1.0f, 1.0f);
        fill_rand_f16(h_k, rng, -1.0f, 1.0f);
        fill_rand_f16(h_v, rng, -1.0f, 1.0f);
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), kv_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), kv_elems * sizeof(half), cudaMemcpyHostToDevice));

        float us = timer.measure_us([&]() { run_kernel(0.0f); }, args.warmup, args.iters);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, q_elems * sizeof(half), cudaMemcpyDeviceToHost));

        std::vector<float> ref(q_elems, 0.0f);
        const int32_t BR = 64;
        const int32_t BC = 64;
        for (int32_t r = 0; r < q_len; ++r) {
            int32_t q_pos = causal_offset + r;
            int32_t q_base = (r / BR) * BR;
            int32_t q_max_in_tile = std::min(q_base + BR - 1, q_len - 1);
            int32_t k_limit = std::min(kv_len, causal_offset + q_max_in_tile + 1);
            bool is_sparse = is_triangle && (q_base + BR <= q_len - last_full);
            int32_t sink_end = is_sparse ? std::min(k_limit, ((sink_toks + BC - 1) & ~(BC - 1))) : 0;
            int32_t win_raw = causal_offset + q_base - win_toks;
            int32_t k_win_start = is_sparse ? std::max(sink_end, (win_raw > 0) ? (win_raw & ~(BC - 1)) : 0) : 0;
            for (int32_t qh = 0; qh < num_q_heads; ++qh) {
                int32_t kvh = qh / g_ratio;
                int32_t cnt = 0;
                for (int32_t t = 0; t <= q_pos && t < kv_len; ++t) {
                    if (is_sparse && !(t < sink_end || t >= k_win_start)) continue;
                    ++cnt;
                    for (int32_t d = 0; d < head_dim; ++d) {
                        ref[((size_t)r * num_q_heads + qh) * head_dim + d] +=
                            f16_to_f32(h_v[((size_t)t * num_kv_heads + kvh) * head_dim + d]);
                    }
                }
                for (int32_t d = 0; d < head_dim; ++d) {
                    ref[((size_t)r * num_q_heads + qh) * head_dim + d] /= (float)cnt;
                }
            }
        }
        ErrStats e = compute_err_f16(h_out.data(), ref.data(), q_elems);
        char name[64];
        std::snprintf(name, sizeof(name), "thm1c_%s_zero_scale_mean", pfx);
        report_case(name, e.max_abs < 5e-3f && e.rel_l2 < 5e-3f, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);
    }

    // 1d. One-Hot Delta Concentration: align Q with K_{t*} (in sink region t*=3 so attended by all r>=3)
    {
        const int32_t t_star = 3;
        fill_rand_f16(h_k, rng, -0.05f, 0.05f);
        fill_rand_f16(h_v, rng, -1.5f, 1.5f);
        for (int32_t h = 0; h < num_kv_heads; ++h) {
            for (int32_t d = 0; d < head_dim; ++d) {
                float sgn = ((d + h) & 1) ? 1.0f : -1.0f;
                h_k[((size_t)t_star * num_kv_heads + h) * head_dim + d] = f32_to_f16(2.0f * sgn);
            }
        }
        for (int32_t r = 0; r < q_len; ++r) {
            for (int32_t qh = 0; qh < num_q_heads; ++qh) {
                int32_t kvh = qh / g_ratio;
                for (int32_t d = 0; d < head_dim; ++d) {
                    float sgn = ((d + kvh) & 1) ? 1.0f : -1.0f;
                    h_q[((size_t)r * num_q_heads + qh) * head_dim + d] = f32_to_f16(1.0f * sgn);
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), kv_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), kv_elems * sizeof(half), cudaMemcpyHostToDevice));

        float us = timer.measure_us([&]() { run_kernel(sm_scale); }, args.warmup, args.iters);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, q_elems * sizeof(half), cudaMemcpyDeviceToHost));

        // Check all rows r >= t_star: score(t_star) = 256 / sqrt(128) = 22.6 vs ~0 => weight > 0.9999999
        size_t check_start = (size_t)t_star * num_q_heads * head_dim;
        size_t check_n = q_elems - check_start;
        std::vector<float> ref(check_n);
        for (int32_t r = t_star; r < q_len; ++r) {
            for (int32_t qh = 0; qh < num_q_heads; ++qh) {
                int32_t kvh = qh / g_ratio;
                for (int32_t d = 0; d < head_dim; ++d) {
                    ref[((size_t)(r - t_star) * num_q_heads + qh) * head_dim + d] =
                        f16_to_f32(h_v[((size_t)t_star * num_kv_heads + kvh) * head_dim + d]);
                }
            }
        }
        ErrStats e = compute_err_f16(h_out.data() + check_start, ref.data(), check_n);
        char name[64];
        std::snprintf(name, sizeof(name), "thm1d_%s_onehot_delta", pfx);
        report_case(name, e.max_abs < 5e-3f && e.rel_l2 < 5e-3f, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);
    }

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_out));
}

// Covers: es_nvfp4_paged_attn_decode (mode=0), es_nvfp4_paged_attn_decode_mr_ex prefer_shared_kv=0 (mode=1),
//         es_nvfp4_paged_attn_decode_mr_ex prefer_shared_kv=1 (mode=2), es_nvfp4_paged_attn_decode_tree (mode=3).
static void prove_paged_decode_algebraic_theorems(int mode, const TestArgs& args, int& fails) {
    Xorshift32 rng(0x1200u + (uint32_t)mode * 17u);
    const int32_t page_size = 16;
    const int32_t num_pages = 4;  // 64 total tokens
    const int32_t num_q_heads = 8;
    const int32_t num_kv_heads = 2;
    const int32_t g_ratio = num_q_heads / num_kv_heads;
    const int32_t head_dim = 128;
    const float sm_scale = 1.0f / std::sqrt((float)head_dim);

    const int32_t rows = (mode == 0) ? 1 : ((mode == 3) ? 6 : 4);
    const int32_t base_kv = (mode == 0) ? 64 : (64 - rows);
    const int32_t total_kv = (mode == 0) ? 64 : (base_kv + rows);

    // Branching tree mask for mode == 3 (6 nodes)
    const uint16_t h_tree_mask[6] = {
        0x0001u,  // node 0: root
        0x0003u,  // node 1: 0 -> 1
        0x0007u,  // node 2: 0 -> 1 -> 2
        0x0009u,  // node 3: 0 -> 3
        0x0019u,  // node 4: 0 -> 3 -> 4
        0x0029u   // node 5: 0 -> 3 -> 5
    };

    const char* tag = (mode == 0) ? "paged_decode"
                    : (mode == 1) ? "decode_mr_std"
                    : (mode == 2) ? "decode_mr_shkv"
                                  : "decode_tree";

    PagedKvFixture kv;
    kv.init(num_pages, page_size, num_kv_heads, head_dim);

    const size_t q_elems = (size_t)rows * num_q_heads * head_dim;
    std::vector<half> h_q(q_elems), h_out(q_elems);
    half *d_q = nullptr, *d_out = nullptr;
    int32_t *d_seqlen = nullptr, *d_bt = nullptr, *d_rids = nullptr;
    uint16_t* d_tmask = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, q_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, q_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_seqlen, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_bt, (size_t)num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rids, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tmask, 6 * sizeof(uint16_t)));

    std::vector<int32_t> h_bt(num_pages);
    for (int32_t p = 0; p < num_pages; ++p) h_bt[p] = p;
    int32_t h_r0 = 0;
    CUDA_CHECK(cudaMemcpy(d_seqlen, &base_kv, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rids, &h_r0, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tmask, h_tree_mask, 6 * sizeof(uint16_t), cudaMemcpyHostToDevice));

    EsGraphDesc desc = {};
    desc.active_rows = 1;
    desc.bucket_rows = 1;
    desc.max_seq_pages = num_pages;
    desc.extra_tokens = (mode == 0) ? 0 : rows;
    desc.d_cache_seqlens = d_seqlen;
    desc.d_block_table = d_bt;
    desc.d_row_ids = d_rids;

    auto run_kernel = [&](float scale) {
        if (mode == 0) {
            ES_CHECK(es_nvfp4_paged_attn_decode(
                d_q, kv.d_knv, kv.d_ksc, kv.d_kmean, kv.d_vnv, kv.d_vsc, kv.d_fp16, kv.d_pslot,
                &desc, d_out, num_q_heads, num_kv_heads, head_dim, page_size, scale, nullptr, 0, nullptr));
        } else if (mode == 1) {
            ES_CHECK(es_nvfp4_paged_attn_decode_mr_ex(
                d_q, kv.d_knv, kv.d_ksc, kv.d_kmean, kv.d_vnv, kv.d_vsc, kv.d_fp16, kv.d_pslot,
                &desc, d_out, num_q_heads, num_kv_heads, head_dim, page_size, scale, nullptr, 0, rows, 0, nullptr));
        } else if (mode == 2) {
            ES_CHECK(es_nvfp4_paged_attn_decode_mr_ex(
                d_q, kv.d_knv, kv.d_ksc, kv.d_kmean, kv.d_vnv, kv.d_vsc, kv.d_fp16, kv.d_pslot,
                &desc, d_out, num_q_heads, num_kv_heads, head_dim, page_size, scale, nullptr, 0, rows, 1, nullptr));
        } else {
            ES_CHECK(es_nvfp4_paged_attn_decode_tree(
                d_q, kv.d_knv, kv.d_ksc, kv.d_kmean, kv.d_vnv, kv.d_vsc, kv.d_fp16, kv.d_pslot,
                &desc, d_out, num_q_heads, num_kv_heads, head_dim, page_size, scale, nullptr, 0, rows, d_tmask, nullptr));
        }
    };

    CudaTimer timer;

    // 1a. Constant-V Identity (mixed sealed NVFP4 + SealKV FP16 pages; V chosen on exact E2M1 grid
    //     so even NVFP4 sealed pages represent v0 with zero quantization error!)
    {
        fill_rand_f16(h_q, rng, -0.8f, 0.8f);
        static const float e2m1_vals[8] = {-6.0f, -3.0f, -1.5f, -0.5f, 0.5f, 1.5f, 3.0f, 6.0f};
        std::vector<half> v0((size_t)num_kv_heads * head_dim);
        for (int32_t h = 0; h < num_kv_heads; ++h) {
            for (int32_t d = 0; d < head_dim; ++d) {
                // Ensure each 16-elem block has max=6.0 so E4M3 scale == 1.0 exactly
                float val = ((d & 15) == 0) ? 6.0f : e2m1_vals[(rng.next_u32()) & 7u];
                v0[(size_t)h * head_dim + d] = f32_to_f16(val);
            }
        }
        for (int32_t p = 0; p < num_pages; ++p) {
            for (int32_t t = 0; t < page_size; ++t) {
                for (int32_t h = 0; h < num_kv_heads; ++h) {
                    for (int32_t d = 0; d < head_dim; ++d) {
                        kv.k_at(p, t, h, d) = f32_to_f16(rng.next_f32(-0.8f, 0.8f));
                        kv.v_at(p, t, h, d) = v0[(size_t)h * head_dim + d];
                    }
                }
            }
        }
        kv.upload_and_seal(num_pages - 1);  // pages 0..2 sealed NVFP4, page 3 open FP16 tail
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(half), cudaMemcpyHostToDevice));

        float us = timer.measure_us([&]() { run_kernel(sm_scale); }, args.warmup, args.iters);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, q_elems * sizeof(half), cudaMemcpyDeviceToHost));

        std::vector<float> ref(q_elems);
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t qh = 0; qh < num_q_heads; ++qh) {
                int32_t kvh = qh / g_ratio;
                for (int32_t d = 0; d < head_dim; ++d) {
                    ref[((size_t)r * num_q_heads + qh) * head_dim + d] = f16_to_f32(v0[(size_t)kvh * head_dim + d]);
                }
            }
        }
        ErrStats e = compute_err_f16(h_out.data(), ref.data(), q_elems);
        char name[64];
        std::snprintf(name, sizeof(name), "thm1a_%s_const_v_unity", tag);
        report_case(name, e.max_abs < 8e-3f && e.rel_l2 < 2e-3f, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);
    }

    // 1b. Key Shift Invariance (using FP16 SealKV pages so K+c is exact without NVFP4 requantization)
    {
        fill_rand_f16(h_q, rng, -0.5f, 0.5f);
        std::vector<half> c_vec((size_t)num_kv_heads * head_dim);
        fill_rand_f16(c_vec, rng, -1.5f, 1.5f);
        for (int32_t p = 0; p < num_pages; ++p) {
            for (int32_t t = 0; t < page_size; ++t) {
                for (int32_t h = 0; h < num_kv_heads; ++h) {
                    for (int32_t d = 0; d < head_dim; ++d) {
                        kv.k_at(p, t, h, d) = f32_to_f16(rng.next_f32(-0.5f, 0.5f));
                        kv.v_at(p, t, h, d) = f32_to_f16(rng.next_f32(-1.0f, 1.0f));
                    }
                }
            }
        }
        kv.upload_and_seal(0);  // all FP16 slots active
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(half), cudaMemcpyHostToDevice));
        run_kernel(sm_scale);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> h_base(q_elems);
        CUDA_CHECK(cudaMemcpy(h_base.data(), d_out, q_elems * sizeof(half), cudaMemcpyDeviceToHost));

        for (int32_t p = 0; p < num_pages; ++p) {
            for (int32_t t = 0; t < page_size; ++t) {
                for (int32_t h = 0; h < num_kv_heads; ++h) {
                    for (int32_t d = 0; d < head_dim; ++d) {
                        float shifted = f16_to_f32(kv.k_at(p, t, h, d)) + f16_to_f32(c_vec[(size_t)h * head_dim + d]);
                        kv.k_at(p, t, h, d) = f32_to_f16(shifted);
                    }
                }
            }
        }
        kv.upload_and_seal(0);
        float us = timer.measure_us([&]() { run_kernel(sm_scale); }, args.warmup, args.iters);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, q_elems * sizeof(half), cudaMemcpyDeviceToHost));

        std::vector<float> ref(q_elems);
        for (size_t i = 0; i < q_elems; ++i) ref[i] = f16_to_f32(h_base[i]);
        ErrStats e = compute_err_f16(h_out.data(), ref.data(), q_elems);
        char name[64];
        std::snprintf(name, sizeof(name), "thm1b_%s_key_shift_invar", tag);
        report_case(name, e.max_abs < 8e-3f && e.rel_l2 < 5e-3f, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);
    }

    // 1c. Zero-Scale Mean Theorem: sm_scale == 0.0f => exact uniform mean over attended V_t
    {
        fill_rand_f16(h_q, rng, -1.0f, 1.0f);
        for (int32_t p = 0; p < num_pages; ++p) {
            for (int32_t t = 0; t < page_size; ++t) {
                for (int32_t h = 0; h < num_kv_heads; ++h) {
                    for (int32_t d = 0; d < head_dim; ++d) {
                        kv.k_at(p, t, h, d) = f32_to_f16(rng.next_f32(-1.0f, 1.0f));
                        kv.v_at(p, t, h, d) = f32_to_f16(rng.next_f32(-1.0f, 1.0f));
                    }
                }
            }
        }
        kv.upload_and_seal(0);
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(half), cudaMemcpyHostToDevice));

        float us = timer.measure_us([&]() { run_kernel(0.0f); }, args.warmup, args.iters);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, q_elems * sizeof(half), cudaMemcpyDeviceToHost));

        std::vector<float> ref(q_elems, 0.0f);
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t qh = 0; qh < num_q_heads; ++qh) {
                int32_t kvh = qh / g_ratio;
                int32_t cnt = 0;
                for (int32_t pos = 0; pos < total_kv; ++pos) {
                    if (mode == 1 || mode == 2) {
                        if (pos > base_kv + r) continue;
                    } else if (mode == 3) {
                        if (pos >= base_kv && (((h_tree_mask[r] >> (pos - base_kv)) & 1u) == 0u)) continue;
                    }
                    ++cnt;
                    int32_t p = pos / page_size;
                    int32_t t = pos % page_size;
                    for (int32_t d = 0; d < head_dim; ++d) {
                        ref[((size_t)r * num_q_heads + qh) * head_dim + d] += f16_to_f32(kv.v_at(p, t, kvh, d));
                    }
                }
                for (int32_t d = 0; d < head_dim; ++d) {
                    ref[((size_t)r * num_q_heads + qh) * head_dim + d] /= (float)cnt;
                }
            }
        }
        ErrStats e = compute_err_f16(h_out.data(), ref.data(), q_elems);
        char name[64];
        std::snprintf(name, sizeof(name), "thm1c_%s_zero_scale_mean", tag);
        report_case(name, e.max_abs < 5e-3f && e.rel_l2 < 5e-3f, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);
    }

    // 1d. One-Hot Delta Concentration (target token t* = 21 in sealed NVFP4 page 1)
    {
        const int32_t t_star = 21;  // page 1, offset 5
        const int32_t p_star = t_star / page_size;
        const int32_t o_star = t_star % page_size;
        static const float e2m1_vals[8] = {-6.0f, -3.0f, -1.5f, -0.5f, 0.5f, 1.5f, 3.0f, 6.0f};
        std::vector<half> v_star((size_t)num_kv_heads * head_dim);
        for (int32_t h = 0; h < num_kv_heads; ++h) {
            for (int32_t d = 0; d < head_dim; ++d) {
                float val = ((d & 15) == 0) ? 6.0f : e2m1_vals[rng.next_u32() & 7u];
                v_star[(size_t)h * head_dim + d] = f32_to_f16(val);
            }
        }
        for (int32_t p = 0; p < num_pages; ++p) {
            for (int32_t t = 0; t < page_size; ++t) {
                for (int32_t h = 0; h < num_kv_heads; ++h) {
                    for (int32_t d = 0; d < head_dim; ++d) {
                        if (p == p_star && t == o_star) {
                            float sgn = ((d + h) & 1) ? 1.0f : -1.0f;
                            kv.k_at(p, t, h, d) = f32_to_f16(3.0f * sgn);
                            kv.v_at(p, t, h, d) = v_star[(size_t)h * head_dim + d];
                        } else {
                            kv.k_at(p, t, h, d) = f32_to_f16(rng.next_f32(-0.05f, 0.05f));
                            kv.v_at(p, t, h, d) = f32_to_f16(rng.next_f32(-1.0f, 1.0f));
                        }
                    }
                }
            }
        }
        kv.upload_and_seal(num_pages - 1);  // p_star=1 is sealed NVFP4!
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t qh = 0; qh < num_q_heads; ++qh) {
                int32_t kvh = qh / g_ratio;
                for (int32_t d = 0; d < head_dim; ++d) {
                    float sgn = ((d + kvh) & 1) ? 1.0f : -1.0f;
                    h_q[((size_t)r * num_q_heads + qh) * head_dim + d] = f32_to_f16(1.0f * sgn);
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(half), cudaMemcpyHostToDevice));

        float us = timer.measure_us([&]() { run_kernel(sm_scale); }, args.warmup, args.iters);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, q_elems * sizeof(half), cudaMemcpyDeviceToHost));

        std::vector<float> ref(q_elems);
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t qh = 0; qh < num_q_heads; ++qh) {
                int32_t kvh = qh / g_ratio;
                for (int32_t d = 0; d < head_dim; ++d) {
                    ref[((size_t)r * num_q_heads + qh) * head_dim + d] = f16_to_f32(v_star[(size_t)kvh * head_dim + d]);
                }
            }
        }
        ErrStats e = compute_err_f16(h_out.data(), ref.data(), q_elems);
        char name[64];
        std::snprintf(name, sizeof(name), "thm1d_%s_onehot_delta", tag);
        report_case(name, e.max_abs < 8e-3f && e.rel_l2 < 2e-3f, e.max_abs, e.rel_l2, us, 0.0, 0.0, fails);
    }

    kv.destroy();
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_seqlen));
    CUDA_CHECK(cudaFree(d_bt));
    CUDA_CHECK(cudaFree(d_rids));
    CUDA_CHECK(cudaFree(d_tmask));
}

// ============================================================================
// Theorem 2: Strict Bit-Exact Causality (memcmp == 0)
// ============================================================================

static void prove_bitexact_causality(const TestArgs& args, int& fails) {
    Xorshift32 rng(0x2200u);
    const int32_t num_q_heads = 8;
    const int32_t num_kv_heads = 2;
    const int32_t head_dim = 128;
    const float sm_scale = 1.0f / std::sqrt((float)head_dim);
    CudaTimer timer;

    // 2a & 2b: es_flash_attn_prefill_flat_f16 and es_flash_attn_prefill_triangle_f16
    for (int is_tri = 0; is_tri < 2; ++is_tri) {
        const int32_t q_len = 64;
        const int32_t causal_offset = is_tri ? 0 : 32;
        const int32_t kv_len = causal_offset + q_len;
        const int32_t cut_row = 27;  // query rows 0..27 attend at most to kv_pos <= causal_offset + 27
        const int32_t cut_kv = causal_offset + cut_row;

        const size_t q_elems = (size_t)q_len * num_q_heads * head_dim;
        const size_t kv_elems = (size_t)kv_len * num_kv_heads * head_dim;
        std::vector<half> h_q(q_elems), h_k(kv_elems), h_v(kv_elems);
        fill_rand_f16(h_q, rng, -0.5f, 0.5f);
        fill_rand_f16(h_k, rng, -0.5f, 0.5f);
        fill_rand_f16(h_v, rng, -0.5f, 0.5f);

        half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out1 = nullptr, *d_out2 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q, q_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_k, kv_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_v, kv_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out1, q_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out2, q_elems * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), kv_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), kv_elems * sizeof(half), cudaMemcpyHostToDevice));

        auto call_fn = [&](half* out_ptr) {
            if (is_tri) {
                ES_CHECK(es_flash_attn_prefill_triangle_f16(
                    d_q, d_k, d_v, out_ptr, q_len, kv_len, num_q_heads, num_kv_heads,
                    head_dim, sm_scale, causal_offset, 16, 16, 16, nullptr));
            } else {
                ES_CHECK(es_flash_attn_prefill_flat_f16(
                    d_q, d_k, d_v, out_ptr, q_len, kv_len, num_q_heads, num_kv_heads,
                    head_dim, sm_scale, causal_offset, nullptr));
            }
        };

        call_fn(d_out1);
        CUDA_CHECK(cudaDeviceSynchronize());

        // Perturb all K_j, V_j for j > cut_kv by +/- 50.0
        for (int32_t j = cut_kv + 1; j < kv_len; ++j) {
            for (int32_t h = 0; h < num_kv_heads; ++h) {
                for (int32_t d = 0; d < head_dim; ++d) {
                    size_t idx = ((size_t)j * num_kv_heads + h) * head_dim + d;
                    h_k[idx] = f32_to_f16(((j + d) & 1) ? 50.0f : -50.0f);
                    h_v[idx] = f32_to_f16(((j + h + d) & 1) ? -50.0f : 50.0f);
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), kv_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), kv_elems * sizeof(half), cudaMemcpyHostToDevice));

        float us = timer.measure_us([&]() { call_fn(d_out2); }, args.warmup, args.iters);

        std::vector<half> h_o1(q_elems), h_o2(q_elems);
        CUDA_CHECK(cudaMemcpy(h_o1.data(), d_out1, q_elems * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_o2.data(), d_out2, q_elems * sizeof(half), cudaMemcpyDeviceToHost));

        size_t prefix_bytes = (size_t)(cut_row + 1) * num_q_heads * head_dim * sizeof(half);
        int cmp_prefix = std::memcmp(h_o1.data(), h_o2.data(), prefix_bytes);
        // Positive control: rows > cut_row MUST change when future K/V are perturbed by +/-50
        size_t suffix_bytes = q_elems * sizeof(half) - prefix_bytes;
        int cmp_suffix = std::memcmp(reinterpret_cast<const uint8_t*>(h_o1.data()) + prefix_bytes,
                                     reinterpret_cast<const uint8_t*>(h_o2.data()) + prefix_bytes,
                                     suffix_bytes);

        int diff_bits = 0;
        const uint16_t* u1 = reinterpret_cast<const uint16_t*>(h_o1.data());
        const uint16_t* u2 = reinterpret_cast<const uint16_t*>(h_o2.data());
        for (size_t i = 0; i < prefix_bytes / 2; ++i) {
            if (u1[i] != u2[i]) ++diff_bits;
        }
        bool pass = (cmp_prefix == 0) && (diff_bits == 0) && (cmp_suffix != 0);
        const char* name = is_tri ? "thm2b_prefill_triangle_causal_bitexact"
                                  : "thm2a_prefill_flat_causal_bitexact";
        report_case(name, pass, (float)diff_bits, (cmp_suffix != 0) ? 0.0f : 1.0f, us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_k));
        CUDA_CHECK(cudaFree(d_v));
        CUDA_CHECK(cudaFree(d_out1));
        CUDA_CHECK(cudaFree(d_out2));
    }

    // 2c: es_nvfp4_paged_attn_decode_tree sibling-branch isolation (memcmp == 0)
    {
        const int32_t page_size = 16;
        const int32_t num_pages = 3;
        const int32_t base_kv = 32;  // pages 0, 1 sealed; page 2 holds 6 tree nodes [0..5]
        const int32_t tree_rows = 6;
        const uint16_t h_tree_mask[6] = {
            0x0001u,  // 0: root
            0x0003u,  // 1: 0->1 (branch A)
            0x0007u,  // 2: 0->1->2 (branch A)
            0x0009u,  // 3: 0->3 (branch B)
            0x0019u,  // 4: 0->3->4 (branch B)
            0x0029u   // 5: 0->3->5 (branch B)
        };

        PagedKvFixture kv;
        kv.init(num_pages, page_size, num_kv_heads, head_dim);
        for (int32_t p = 0; p < num_pages; ++p) {
            for (int32_t t = 0; t < page_size; ++t) {
                for (int32_t h = 0; h < num_kv_heads; ++h) {
                    for (int32_t d = 0; d < head_dim; ++d) {
                        kv.k_at(p, t, h, d) = f32_to_f16(rng.next_f32(-0.5f, 0.5f));
                        kv.v_at(p, t, h, d) = f32_to_f16(rng.next_f32(-0.5f, 0.5f));
                    }
                }
            }
        }
        kv.upload_and_seal(2);  // pages 0,1 sealed NVFP4; page 2 open FP16 tail

        const size_t q_elems = (size_t)tree_rows * num_q_heads * head_dim;
        std::vector<half> h_q(q_elems);
        fill_rand_f16(h_q, rng, -0.5f, 0.5f);

        half *d_q = nullptr, *d_out1 = nullptr, *d_out2 = nullptr;
        int32_t *d_seqlen = nullptr, *d_bt = nullptr;
        uint16_t* d_tmask = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q, q_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out1, q_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out2, q_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_seqlen, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_bt, (size_t)num_pages * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tmask, 6 * sizeof(uint16_t)));

        int32_t h_bt[3] = {0, 1, 2};
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_seqlen, &base_kv, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bt, h_bt, sizeof(h_bt), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tmask, h_tree_mask, sizeof(h_tree_mask), cudaMemcpyHostToDevice));

        EsGraphDesc desc = {};
        desc.active_rows = 1;
        desc.bucket_rows = 1;
        desc.max_seq_pages = num_pages;
        desc.extra_tokens = tree_rows;
        desc.d_cache_seqlens = d_seqlen;
        desc.d_block_table = d_bt;
        desc.d_row_ids = nullptr;

        ES_CHECK(es_nvfp4_paged_attn_decode_tree(
            d_q, kv.d_knv, kv.d_ksc, kv.d_kmean, kv.d_vnv, kv.d_vsc, kv.d_fp16, kv.d_pslot,
            &desc, d_out1, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
            nullptr, 0, tree_rows, d_tmask, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        // Perturb branch B nodes {3, 4, 5} (page 2, offsets 3, 4, 5) by +/- 50.0
        for (int32_t node = 3; node <= 5; ++node) {
            for (int32_t h = 0; h < num_kv_heads; ++h) {
                for (int32_t d = 0; d < head_dim; ++d) {
                    kv.k_at(2, node, h, d) = f32_to_f16(((node + d) & 1) ? 50.0f : -50.0f);
                    kv.v_at(2, node, h, d) = f32_to_f16(((node + h + d) & 1) ? -50.0f : 50.0f);
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(kv.d_fp16, kv.h_fp16.data(), kv.h_fp16.size() * sizeof(half), cudaMemcpyHostToDevice));

        float us = timer.measure_us([&]() {
            ES_CHECK(es_nvfp4_paged_attn_decode_tree(
                d_q, kv.d_knv, kv.d_ksc, kv.d_kmean, kv.d_vnv, kv.d_vsc, kv.d_fp16, kv.d_pslot,
                &desc, d_out2, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
                nullptr, 0, tree_rows, d_tmask, nullptr));
        }, args.warmup, args.iters);

        std::vector<half> h_o1(q_elems), h_o2(q_elems);
        CUDA_CHECK(cudaMemcpy(h_o1.data(), d_out1, q_elems * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_o2.data(), d_out2, q_elems * sizeof(half), cudaMemcpyDeviceToHost));

        // Branch A nodes {0, 1, 2} must have EXACTLY 0 differing bits; branch B {3, 4, 5} must differ
        size_t row_bytes = (size_t)num_q_heads * head_dim * sizeof(half);
        int cmp_branch_a = std::memcmp(h_o1.data(), h_o2.data(), 3 * row_bytes);
        int cmp_branch_b = std::memcmp(reinterpret_cast<const uint8_t*>(h_o1.data()) + 3 * row_bytes,
                                       reinterpret_cast<const uint8_t*>(h_o2.data()) + 3 * row_bytes,
                                       3 * row_bytes);
        int diff_bits = 0;
        const uint16_t* u1 = reinterpret_cast<const uint16_t*>(h_o1.data());
        const uint16_t* u2 = reinterpret_cast<const uint16_t*>(h_o2.data());
        for (size_t i = 0; i < (3 * row_bytes) / 2; ++i) {
            if (u1[i] != u2[i]) ++diff_bits;
        }
        bool pass = (cmp_branch_a == 0) && (diff_bits == 0) && (cmp_branch_b != 0);
        report_case("thm2c_decode_tree_sibling_bitexact", pass, (float)diff_bits,
                    (cmp_branch_b != 0) ? 0.0f : 1.0f, us, 0.0, 0.0, fails);

        kv.destroy();
        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_out1));
        CUDA_CHECK(cudaFree(d_out2));
        CUDA_CHECK(cudaFree(d_seqlen));
        CUDA_CHECK(cudaFree(d_bt));
        CUDA_CHECK(cudaFree(d_tmask));
    }
}

// ============================================================================
// Theorem 3: Hydragen Exact Log-Sum-Exp Decomposition Theorem
//   merge(prefix_qsa(P), prefix_qsa(S)) == single-pass paged_attn_decode(P U S)
//   across multiple split points, both NVFP4 sealed pages AND SealKV FP16 hot-tail pages
// ============================================================================

static void prove_hydragen_lse_decomposition(const TestArgs& args, int& fails) {
    Xorshift32 rng(0x3300u);
    const int32_t B = 4;
    const int32_t num_q_heads = 16;
    const int32_t num_kv_heads = 4;
    const int32_t head_dim = 128;
    const int32_t page_size = 16;
    const int32_t total_pages = 8;
    const float sm_scale = 1.0f / std::sqrt((float)head_dim);

    PagedKvFixture kv;
    kv.init(total_pages, page_size, num_kv_heads, head_dim);
    for (int32_t p = 0; p < total_pages; ++p) {
        for (int32_t t = 0; t < page_size; ++t) {
            for (int32_t h = 0; h < num_kv_heads; ++h) {
                for (int32_t d = 0; d < head_dim; ++d) {
                    kv.k_at(p, t, h, d) = f32_to_f16(rng.next_f32(-0.6f, 0.6f));
                    kv.v_at(p, t, h, d) = f32_to_f16(rng.next_f32(-0.6f, 0.6f));
                }
            }
        }
    }

    const size_t q_elems = (size_t)B * num_q_heads * head_dim;
    std::vector<half> h_q(q_elems);
    fill_rand_f16(h_q, rng, -0.6f, 0.6f);

    half *d_q = nullptr, *d_o_pfx = nullptr, *d_o_sfx = nullptr, *d_o_mrg = nullptr, *d_o_swap = nullptr, *d_o_ref = nullptr;
    float *d_lse_pfx = nullptr, *d_lse_sfx = nullptr;
    int32_t *d_pfx_ids = nullptr, *d_sfx_ids = nullptr, *d_all_ids = nullptr, *d_seqlen = nullptr, *d_r0 = nullptr;

    CUDA_CHECK(cudaMalloc(&d_q, q_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_o_pfx, q_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_o_sfx, q_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_o_mrg, q_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_o_swap, q_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_o_ref, q_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_lse_pfx, (size_t)B * num_q_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lse_sfx, (size_t)B * num_q_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pfx_ids, (size_t)total_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sfx_ids, (size_t)total_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_all_ids, (size_t)total_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seqlen, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_r0, sizeof(int32_t)));

    int32_t zero_i = 0;
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r0, &zero_i, sizeof(int32_t), cudaMemcpyHostToDevice));

    struct SplitCase {
        const char* label;
        int32_t pfx_pages;
        int32_t sfx_len;     // may be partial last page!
        int32_t sealed_cnt;  // how many leading pages are sealed NVFP4 vs SealKV FP16 hot-tail
    };
    const SplitCase cases[4] = {
        {"thm3a_hydragen_nvfp4_split1p_7p", 1, 7 * page_size, total_pages},
        {"thm3b_hydragen_nvfp4_split4p_4p", 4, 4 * page_size, total_pages},
        {"thm3c_hydragen_mixed_hottail_split5p", 5, 2 * page_size + 11, 5},  // P=NVFP4, S=FP16 hot-tail, partial tail
        {"thm3d_hydragen_fp16_split6p_2p", 6, 2 * page_size - 3, 0}        // all SealKV FP16
    };

    CudaTimer timer;
    for (int ci = 0; ci < 4; ++ci) {
        const auto& sc = cases[ci];
        kv.upload_and_seal(sc.sealed_cnt);

        int32_t pfx_len = sc.pfx_pages * page_size;
        int32_t sfx_pages = (sc.sfx_len + page_size - 1) / page_size;
        int32_t total_len = pfx_len + sc.sfx_len;
        int32_t used_pages = sc.pfx_pages + sfx_pages;

        std::vector<int32_t> h_pfx_ids((size_t)sc.pfx_pages);
        std::vector<int32_t> h_sfx_ids((size_t)sfx_pages);
        std::vector<int32_t> h_all_ids((size_t)used_pages);
        for (int32_t i = 0; i < sc.pfx_pages; ++i) { h_pfx_ids[i] = i; h_all_ids[i] = i; }
        for (int32_t i = 0; i < sfx_pages; ++i) { h_sfx_ids[i] = sc.pfx_pages + i; h_all_ids[sc.pfx_pages + i] = sc.pfx_pages + i; }

        CUDA_CHECK(cudaMemcpy(d_pfx_ids, h_pfx_ids.data(), h_pfx_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sfx_ids, h_sfx_ids.data(), h_sfx_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_all_ids, h_all_ids.data(), h_all_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_seqlen, &total_len, sizeof(int32_t), cudaMemcpyHostToDevice));

        // Single-pass baseline via es_nvfp4_paged_attn_decode for each batch element b
        for (int32_t b = 0; b < B; ++b) {
            EsGraphDesc desc = {};
            desc.active_rows = 1;
            desc.bucket_rows = 1;
            desc.max_seq_pages = used_pages;
            desc.extra_tokens = 0;
            desc.d_cache_seqlens = d_seqlen;
            desc.d_block_table = d_all_ids;
            desc.d_row_ids = d_r0;
            ES_CHECK(es_nvfp4_paged_attn_decode(
                d_q + (size_t)b * num_q_heads * head_dim,
                kv.d_knv, kv.d_ksc, kv.d_kmean, kv.d_vnv, kv.d_vsc, kv.d_fp16, kv.d_pslot,
                &desc, d_o_ref + (size_t)b * num_q_heads * head_dim,
                num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, nullptr, 0, nullptr));
        }

        // Two-pass Hydragen LSE decomposition: P, S, then merge(P, S)
        float us = timer.measure_us([&]() {
            ES_CHECK((es_status_t)es_hydragen_shared_prefix_qsa_f16(
                d_q, kv.d_knv, kv.d_ksc, kv.d_kmean, kv.d_vnv, kv.d_vsc, kv.d_fp16, kv.d_pslot,
                d_pfx_ids, sc.pfx_pages, pfx_len, B, num_q_heads, num_kv_heads, head_dim,
                page_size, sm_scale, d_o_pfx, d_lse_pfx, nullptr));
            ES_CHECK((es_status_t)es_hydragen_shared_prefix_qsa_f16(
                d_q, kv.d_knv, kv.d_ksc, kv.d_kmean, kv.d_vnv, kv.d_vsc, kv.d_fp16, kv.d_pslot,
                d_sfx_ids, sfx_pages, sc.sfx_len, B, num_q_heads, num_kv_heads, head_dim,
                page_size, sm_scale, d_o_sfx, d_lse_sfx, nullptr));
            ES_CHECK((es_status_t)es_hydragen_merge_prefix_suffix_f16(
                d_o_pfx, d_lse_pfx, d_o_sfx, d_lse_sfx, d_o_mrg,
                B, num_q_heads, head_dim, nullptr));
        }, args.warmup, args.iters);

        // Also check merge commutativity: merge(S, P) == merge(P, S)
        ES_CHECK((es_status_t)es_hydragen_merge_prefix_suffix_f16(
            d_o_sfx, d_lse_sfx, d_o_pfx, d_lse_pfx, d_o_swap,
            B, num_q_heads, head_dim, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> h_mrg(q_elems), h_swap(q_elems), h_ref(q_elems);
        CUDA_CHECK(cudaMemcpy(h_mrg.data(), d_o_mrg, q_elems * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_swap.data(), d_o_swap, q_elems * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_o_ref, q_elems * sizeof(half), cudaMemcpyDeviceToHost));

        std::vector<float> ref_f(q_elems), mrg_f(q_elems);
        for (size_t i = 0; i < q_elems; ++i) {
            ref_f[i] = f16_to_f32(h_ref[i]);
            mrg_f[i] = f16_to_f32(h_mrg[i]);
        }
        ErrStats e_dec = compute_err_f16(h_mrg.data(), ref_f.data(), q_elems);
        ErrStats e_comm = compute_err_f16(h_swap.data(), mrg_f.data(), q_elems);
        bool pass = (e_dec.max_abs < 3e-3f && e_dec.rel_l2 < 3e-3f && e_comm.max_abs < 1e-3f);
        report_case(sc.label, pass, std::max(e_dec.max_abs, e_comm.max_abs), e_dec.rel_l2, us, 0.0, 0.0, fails);
    }

    kv.destroy();
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_o_pfx));
    CUDA_CHECK(cudaFree(d_o_sfx));
    CUDA_CHECK(cudaFree(d_o_mrg));
    CUDA_CHECK(cudaFree(d_o_swap));
    CUDA_CHECK(cudaFree(d_o_ref));
    CUDA_CHECK(cudaFree(d_lse_pfx));
    CUDA_CHECK(cudaFree(d_lse_sfx));
    CUDA_CHECK(cudaFree(d_pfx_ids));
    CUDA_CHECK(cudaFree(d_sfx_ids));
    CUDA_CHECK(cudaFree(d_all_ids));
    CUDA_CHECK(cudaFree(d_seqlen));
    CUDA_CHECK(cudaFree(d_r0));
}

// ============================================================================
// Theorem 4: Async Attention Exact Shift & Alias Guard Theorem
// ============================================================================

static void prove_async_attn_shift_theorems(const TestArgs& args, int& fails) {
    Xorshift32 rng(0x4400u);
    const int32_t rows = 64;
    const int32_t hidden_dim = 256;
    const size_t numel = (size_t)rows * hidden_dim;
    const size_t bytes = numel * sizeof(half);

    std::vector<half> h_in(numel), h_out(numel);
    fill_rand_f16(h_in, rng, -3.0f, 3.0f);

    half *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));

    CudaTimer timer;
    const int32_t shifts[5] = {0, 1, 3, 7, rows + 2};
    int total_mismatches = 0;
    float last_us = 0.0f;

    for (int si = 0; si < 5; ++si) {
        int32_t s = shifts[si];
        // Poison output buffer before every run
        CUDA_CHECK(cudaMemset(d_out, 0x5A, bytes));
        last_us = timer.measure_us([&]() {
            ES_CHECK(es_async_attn_shift_prefill_f16(d_in, d_out, rows, hidden_dim, s, nullptr));
        }, args.warmup, args.iters);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));

        int32_t zero_rows = std::min(s, rows);
        const uint16_t* u_out = reinterpret_cast<const uint16_t*>(h_out.data());
        for (int32_t r = 0; r < zero_rows; ++r) {
            for (int32_t d = 0; d < hidden_dim; ++d) {
                if (u_out[(size_t)r * hidden_dim + d] != 0u) ++total_mismatches;
            }
        }
        if (s < rows) {
            size_t copy_bytes = (size_t)(rows - s) * hidden_dim * sizeof(half);
            if (std::memcmp(h_out.data() + (size_t)s * hidden_dim, h_in.data(), copy_bytes) != 0) {
                ++total_mismatches;
            }
        }
    }

    // Alias guard: in == out with shift_n > 0 MUST return ES_ERR_INVALID_ARG
    es_status_t st_alias1 = es_async_attn_shift_prefill_f16(d_in, d_in, rows, hidden_dim, 1, nullptr);
    es_status_t st_alias5 = es_async_attn_shift_prefill_f16(d_in, d_in, rows, hidden_dim, 5, nullptr);
    bool alias_ok = (st_alias1 == ES_ERR_INVALID_ARG) && (st_alias5 == ES_ERR_INVALID_ARG);

    bool pass = (total_mismatches == 0) && alias_ok;
    report_case("thm4_async_attn_shift_exact_and_alias", pass, (float)total_mismatches,
                alias_ok ? 0.0f : 1.0f, last_us, (double)(bytes * 2), 0.0, fails);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}

static void prove_attn_law33_roofline_and_sabotage(int& fails) {
    const int32_t q_len = 256, kv_len = 256, nqh = 16, nkvh = 4, hd = 128;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const size_t q_n = static_cast<size_t>(q_len) * nqh * hd;
    const size_t kv_n = static_cast<size_t>(kv_len) * nkvh * hd;
    Xorshift32 rng(0xCA05A117u);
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
    std::vector<half> h_clean = g_o.download();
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
    law33::report_roofline("attn_causality_law33_roofline_sabotage",
                           sab_ok && g_o.verify_canaries("attn_o") && rm.ms > 0.0 && rm.gbs > 0.0,
                           0.0, 0.0, rm, "FA2 causality proof", fails);
    law33::run_canary_self_test(fails);
}
}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    int fails = 0;
    std::printf("=== First-Principles Math Proofs: Attention Algebra & Causality ===\n");

    prove_prefill_algebraic_theorems(false, args, fails);
    prove_prefill_algebraic_theorems(true, args, fails);
    for (int mode = 0; mode < 4; ++mode) {
        prove_paged_decode_algebraic_theorems(mode, args, fails);
    }
    prove_bitexact_causality(args, fails);
    prove_hydragen_lse_decomposition(args, fails);
    prove_async_attn_shift_theorems(args, fails);
    prove_attn_law33_roofline_and_sabotage(fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
