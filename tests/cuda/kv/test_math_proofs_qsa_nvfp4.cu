// Scope: First-principles proofs for NVFP4/KVarN bounds, QSA/PHOTON/Re-RoPE laws, and Law 33 roofline.
// Targets: es_nvfp4_*, es_qsa_*, es_photon_*, es_relaxkv_rerope_k_f16.
// Invariants: E2M1 round-trip, KVarN MSE dominance, QSA ring wrap/eviction, NaN poison, roofline, sabotage.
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

// ============================================================================
// Theorem 5: NVFP4 E2M1 Exact Grid Round-Trip & KVarN MSE Dominance
// ============================================================================

static void prove_nvfp4_and_kvarn_bounds(const TestArgs& args, int& fails) {
    Xorshift32 rng(0x5500u);
    const int32_t num_pages = 4;
    const int32_t page_size = 16;
    const int32_t kv_len = num_pages * page_size;
    const int32_t num_kv_heads = 4;
    const int32_t head_dim = 128;
    const size_t flat_elems = (size_t)kv_len * num_kv_heads * head_dim;

    PagedKvFixture kv;
    kv.init(num_pages, page_size, num_kv_heads, head_dim);

    half *d_kstd = nullptr, *d_kflat = nullptr, *d_vflat = nullptr;
    int32_t* d_bt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_kstd, kv.km_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kflat, flat_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_vflat, flat_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bt, (size_t)num_pages * sizeof(int32_t)));

    std::vector<int32_t> h_bt(num_pages);
    for (int32_t p = 0; p < num_pages; ++p) h_bt[p] = p;
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    CudaTimer timer;

    // 5a. Exact 0.0 round-trip on E2M1 grid {0, +/-0.5, +/-1, +/-1.5, +/-2, +/-3, +/-4, +/-6}
    //     Use exact power-of-two block scales {0.25, 0.5, 1.0, 2.0} and paired +/- across tokens
    //     so per-page channel mean is identically 0.0f.
    {
        static const float e2m1_grid[15] = {
            0.0f, 0.5f, -0.5f, 1.0f, -1.0f, 1.5f, -1.5f,
            2.0f, -2.0f, 3.0f, -3.0f, 4.0f, -4.0f, 6.0f, -6.0f
        };
        static const float pow2_scales[4] = {0.25f, 0.5f, 1.0f, 2.0f};

        std::vector<float> orig_k(flat_elems), orig_v(flat_elems);
        for (int32_t p = 0; p < num_pages; ++p) {
            float blk_scale = pow2_scales[p & 3];
            for (int32_t t = 0; t < page_size; t += 2) {
                for (int32_t h = 0; h < num_kv_heads; ++h) {
                    for (int32_t blk = 0; blk < head_dim / 16; ++blk) {
                        for (int32_t e = 0; e < 16; ++e) {
                            int32_t d = blk * 16 + e;
                            // Element 0 in every 16-elem block is 6.0*blk_scale so amax/6 == blk_scale (exact E4M3!)
                            float kval = (e == 0) ? (6.0f * blk_scale)
                                                  : (e2m1_grid[(t * 7 + h * 3 + blk * 5 + e) % 15] * blk_scale);
                            float vval = (e == 0) ? (-6.0f * blk_scale)
                                                  : (e2m1_grid[(t * 5 + h * 11 + blk * 3 + e) % 15] * blk_scale);
                            // Pair (t, t+1) with opposite signs so channel mean across page_size==16 is EXACTLY 0.0
                            kv.k_at(p, t, h, d) = f32_to_f16(kval);
                            kv.k_at(p, t + 1, h, d) = f32_to_f16(-kval);
                            kv.v_at(p, t, h, d) = f32_to_f16(vval);
                            kv.v_at(p, t + 1, h, d) = f32_to_f16(-vval);

                            int32_t tok0 = p * page_size + t;
                            int32_t tok1 = tok0 + 1;
                            orig_k[((size_t)tok0 * num_kv_heads + h) * head_dim + d] = kval;
                            orig_k[((size_t)tok1 * num_kv_heads + h) * head_dim + d] = -kval;
                            orig_v[((size_t)tok0 * num_kv_heads + h) * head_dim + d] = vval;
                            orig_v[((size_t)tok1 * num_kv_heads + h) * head_dim + d] = -vval;
                        }
                    }
                }
            }
        }
        kv.upload_and_seal(num_pages);  // all pages sealed to NVFP4

        float us = timer.measure_us([&]() {
            ES_CHECK(es_nvfp4_dequant_kv_layer_f16_kvarn(
                kv.d_knv, kv.d_ksc, kv.d_kmean, nullptr, kv.d_vnv, kv.d_vsc,
                kv.d_fp16, nullptr, d_bt, kv.d_pslot, d_kflat, d_vflat,
                kv_len, num_kv_heads, head_dim, page_size, 0, nullptr));
        }, args.warmup, args.iters);

        std::vector<half> h_kf(flat_elems), h_vf(flat_elems);
        CUDA_CHECK(cudaMemcpy(h_kf.data(), d_kflat, flat_elems * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_vf.data(), d_vflat, flat_elems * sizeof(half), cudaMemcpyDeviceToHost));

        ErrStats ek = compute_err_f16(h_kf.data(), orig_k.data(), flat_elems);
        ErrStats ev = compute_err_f16(h_vf.data(), orig_v.data(), flat_elems);
        float max_e = std::max(ek.max_abs, ev.max_abs);
        bool pass = (max_e == 0.0f);
        report_case("thm5a_nvfp4_e2m1_grid_exact_zero_err", pass, max_e, std::max(ek.rel_l2, ev.rel_l2), us, 0.0, 0.0, fails);
    }

    // 5b. KVarN mean-centered + variance-normalized sealing strictly reduces MSE vs zero-mean NVFP4
    {
        std::vector<float> orig_k(flat_elems);
        std::vector<half> h_k_flat_in(flat_elems), h_v_flat_in(flat_elems);
        for (int32_t p = 0; p < num_pages; ++p) {
            for (int32_t t = 0; t < page_size; ++t) {
                int32_t tok = p * page_size + t;
                for (int32_t h = 0; h < num_kv_heads; ++h) {
                    for (int32_t d = 0; d < head_dim; ++d) {
                        // Strong channel bias + outlier channel variance in each 16-elem NVFP4 block
                        float bias = ((d & 15) == 0) ? 7.5f : (2.0f * std::sin((float)(d * 3 + h * 7 + p)));
                        float spread = ((d & 15) == 0) ? 1.5f : 0.25f;
                        float kval = bias + rng.next_f32(-spread, spread);
                        float vval = rng.next_f32(-0.5f, 0.5f);
                        half kh = f32_to_f16(kval);
                        half vh = f32_to_f16(vval);
                        kv.k_at(p, t, h, d) = kh;
                        kv.v_at(p, t, h, d) = vh;
                        size_t fi = ((size_t)tok * num_kv_heads + h) * head_dim + d;
                        h_k_flat_in[fi] = kh;
                        h_v_flat_in[fi] = vh;
                        orig_k[fi] = f16_to_f32(kh);
                    }
                }
            }
        }

        // Path A: Zero-mean uncentered NVFP4 via es_kv_append_nvfp4 (k_mean == nullptr)
        half *d_k_in = nullptr, *d_v_in = nullptr;
        int32_t *d_seq0 = nullptr, *d_r0 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_k_in, flat_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_v_in, flat_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_seq0, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_r0, sizeof(int32_t)));
        int32_t zero_i = 0;
        CUDA_CHECK(cudaMemcpy(d_k_in, h_k_flat_in.data(), flat_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v_in, h_v_flat_in.data(), flat_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_seq0, &zero_i, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_r0, &zero_i, sizeof(int32_t), cudaMemcpyHostToDevice));

        EsGraphDesc desc = {};
        desc.active_rows = 1;
        desc.bucket_rows = 1;
        desc.max_seq_pages = num_pages;
        desc.extra_tokens = kv_len;
        desc.d_cache_seqlens = d_seq0;
        desc.d_block_table = d_bt;
        desc.d_row_ids = d_r0;

        ES_CHECK(es_kv_append_nvfp4(
            d_k_in, d_v_in, kv.d_knv, kv.d_ksc, nullptr, kv.d_vnv, kv.d_vsc,
            &desc, num_kv_heads, head_dim, page_size, nullptr));
        std::vector<int32_t> sealed_all(num_pages, -1);
        CUDA_CHECK(cudaMemcpy(kv.d_pslot, sealed_all.data(), sealed_all.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        ES_CHECK(es_nvfp4_dequant_kv_layer_f16_kvarn(
            kv.d_knv, kv.d_ksc, nullptr, nullptr, kv.d_vnv, kv.d_vsc, nullptr, nullptr, d_bt, kv.d_pslot,
            d_kflat, d_vflat, kv_len, num_kv_heads, head_dim, page_size, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> h_k_zeromean(flat_elems);
        CUDA_CHECK(cudaMemcpy(h_k_zeromean.data(), d_kflat, flat_elems * sizeof(half), cudaMemcpyDeviceToHost));

        // Path B: KVarN mean-centered + std-normalized sealing
        std::vector<int32_t> open_all(num_pages);
        for (int32_t p = 0; p < num_pages; ++p) open_all[p] = p;
        CUDA_CHECK(cudaMemcpy(kv.d_fp16, kv.h_fp16.data(), kv.h_fp16.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(kv.d_pslot, open_all.data(), open_all.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        float us = timer.measure_us([&]() {
            ES_CHECK(es_sealkv_seal_page_kvarn(
                kv.d_fp16, kv.d_pslot, kv.d_knv, kv.d_ksc, kv.d_kmean, d_kstd, kv.d_vnv, kv.d_vsc,
                num_pages, page_size, num_kv_heads, head_dim, kv.d_pids, nullptr));
        }, args.warmup, args.iters);
        CUDA_CHECK(cudaMemcpy(kv.d_pslot, sealed_all.data(), sealed_all.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        ES_CHECK(es_nvfp4_dequant_kv_layer_f16_kvarn(
            kv.d_knv, kv.d_ksc, kv.d_kmean, d_kstd, kv.d_vnv, kv.d_vsc,
            kv.d_fp16, nullptr, d_bt, kv.d_pslot, d_kflat, d_vflat,
            kv_len, num_kv_heads, head_dim, page_size, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> h_k_kvarn(flat_elems);
        CUDA_CHECK(cudaMemcpy(h_k_kvarn.data(), d_kflat, flat_elems * sizeof(half), cudaMemcpyDeviceToHost));

        double mse_zm = 0.0, mse_kv = 0.0;
        for (size_t i = 0; i < flat_elems; ++i) {
            double dz = (double)f16_to_f32(h_k_zeromean[i]) - (double)orig_k[i];
            double dk = (double)f16_to_f32(h_k_kvarn[i]) - (double)orig_k[i];
            mse_zm += dz * dz;
            mse_kv += dk * dk;
        }
        mse_zm /= (double)flat_elems;
        mse_kv /= (double)flat_elems;

        std::printf("  [KVarN vs zero-mean NVFP4] MSE_zeromean=%.5f MSE_kvarn=%.5f ratio=%.2fx\n",
                    mse_zm, mse_kv, (mse_kv > 0.0) ? (mse_zm / mse_kv) : 0.0);
        bool pass = (mse_kv < mse_zm * 0.25);  // strictly much lower MSE
        report_case("thm5b_kvarn_mse_strictly_below_zeromean", pass, (float)mse_kv, (float)(mse_kv / (mse_zm + 1e-12)), us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_k_in));
        CUDA_CHECK(cudaFree(d_v_in));
        CUDA_CHECK(cudaFree(d_seq0));
        CUDA_CHECK(cudaFree(d_r0));
    }

    kv.destroy();
    CUDA_CHECK(cudaFree(d_kstd));
    CUDA_CHECK(cudaFree(d_kflat));
    CUDA_CHECK(cudaFree(d_vflat));
    CUDA_CHECK(cudaFree(d_bt));
}

// ============================================================================
// Theorem 6: QSA Top-K Dominance, PHOTON Selection & RelaxKV Re-RoPE Group Laws
// ============================================================================

static void prove_qsa_photon_and_rerope_laws(const TestArgs& args, int& fails) {
    Xorshift32 rng(0x6600u);
    CudaTimer timer;

    // 6a. es_qsa_topk_v3 strict dominance: min_{sel} >= max_{unsel} over unpinned pages + unique valid sorted IDs
    {
        const int32_t bsz = 2;
        const int32_t num_slots = 4;
        const int32_t h_slots[2] = {0, 2};
        const int32_t page_size = 16;
        const int32_t n_pages = 48;
        const int32_t max_blocks = 64;
        const int32_t seqlen = n_pages * page_size;
        const int32_t num_q_heads = 16;
        const int32_t num_kv_heads = 4;
        const int32_t gqa_ratio = num_q_heads / num_kv_heads;
        const int32_t head_dim = 128;
        const int32_t topk_n = 12;
        const int32_t qsa_idx_dim = 64;

        std::vector<half> h_k((size_t)bsz * seqlen * num_kv_heads * head_dim);
        std::vector<half> h_q((size_t)bsz * num_q_heads * head_dim);
        fill_rand_f16(h_k, rng, -0.5f, 0.5f);
        fill_rand_f16(h_q, rng, -0.5f, 0.5f);

        // Give distinct score amplitudes to different pages so ranking is nontrivial
        for (int32_t b = 0; b < bsz; ++b) {
            for (int32_t p = 1; p < n_pages - 2; ++p) {
                float boost = (float)((p * 13 + b * 7) % 17) * 0.12f;
                int32_t tok = p * page_size + (p % page_size);
                for (int32_t h = 0; h < num_kv_heads; ++h) {
                    for (int32_t d = 0; d < head_dim; d += 4) {
                        size_t idx = (((size_t)b * seqlen + tok) * num_kv_heads + h) * head_dim + d;
                        h_k[idx] = f32_to_f16(f16_to_f32(h_k[idx]) + boost);
                    }
                }
            }
        }

        const size_t pool_elems = (size_t)num_slots * max_blocks * (2 * qsa_idx_dim);
        half *d_k = nullptr, *d_q = nullptr, *d_pool = nullptr;
        int32_t *d_seqlens = nullptr, *d_slots = nullptr, *d_topk = nullptr;
        CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_pool, pool_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_seqlens, (size_t)bsz * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_slots, (size_t)bsz * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_topk, (size_t)bsz * topk_n * sizeof(int32_t)));

        int32_t h_seq0[2] = {0, 0};
        // es_qsa_topk_v3 computes n_pages = d_seqlens[b] / page_size + 1; seqlen-1 yields exact n_pages=48.
        int32_t h_seq_full[2] = {seqlen - 1, seqlen - 1};
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slots, h_slots, sizeof(h_slots), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_seqlens, h_seq0, sizeof(h_seq0), cudaMemcpyHostToDevice));

        ES_CHECK(es_qsa_stage_and_pool_v2(
            d_k, d_pool, d_seqlens, d_slots, bsz, seqlen, max_blocks,
            num_kv_heads, head_dim, page_size, nullptr));
        CUDA_CHECK(cudaMemcpy(d_seqlens, h_seq_full, sizeof(h_seq_full), cudaMemcpyHostToDevice));

        float us = timer.measure_us([&]() {
            ES_CHECK(es_qsa_topk_v3(
                d_q, d_pool, d_seqlens, d_slots, d_topk, bsz, max_blocks,
                num_q_heads, num_kv_heads, head_dim, page_size, topk_n, nullptr));
        }, args.warmup, args.iters);

        std::vector<half> h_pool(pool_elems);
        std::vector<int32_t> h_topk((size_t)bsz * topk_n);
        CUDA_CHECK(cudaMemcpy(h_pool.data(), d_pool, pool_elems * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_topk.data(), d_topk, h_topk.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

        bool all_ok = true;
        float worst_violation = 0.0f;
        for (int32_t b = 0; b < bsz; ++b) {
            // Compute exact Quest min-max upper-bound score for each page
            int32_t per_h = std::max(1, qsa_idx_dim / num_kv_heads);
            int32_t d_step = std::max(1, head_dim / per_h);
            float q_min[64], q_max[64];
            for (int32_t c = 0; c < qsa_idx_dim; ++c) {
                int32_t h = c / per_h;
                int32_t dim_idx = (c - h * per_h) * d_step;
                if (h < num_kv_heads && dim_idx < head_dim) {
                    int32_t qh0 = h * gqa_ratio;
                    float qmn = f16_to_f32(h_q[((size_t)b * num_q_heads + qh0) * head_dim + dim_idx]);
                    float qmx = qmn;
                    for (int32_t g = 1; g < gqa_ratio; ++g) {
                        float qv = f16_to_f32(h_q[((size_t)b * num_q_heads + qh0 + g) * head_dim + dim_idx]);
                        qmn = std::min(qmn, qv);
                        qmx = std::max(qmx, qv);
                    }
                    q_min[c] = qmn;
                    q_max[c] = qmx;
                } else {
                    q_min[c] = 0.0f;
                    q_max[c] = 0.0f;
                }
            }
            std::vector<float> scores((size_t)n_pages, 0.0f);
            int64_t base_page = (int64_t)h_slots[b] * max_blocks;
            for (int32_t p = 0; p < n_pages; ++p) {
                const half* km = h_pool.data() + (base_page + p) * (2 * qsa_idx_dim);
                const half* kx = km + qsa_idx_dim;
                float sc = 0.0f;
                for (int32_t c = 0; c < qsa_idx_dim; ++c) {
                    float kmn = f16_to_f32(km[c]);
                    float kmx = f16_to_f32(kx[c]);
                    float s0 = std::max(q_min[c] * kmn, q_min[c] * kmx);
                    float s1 = std::max(q_max[c] * kmn, q_max[c] * kmx);
                    sc += std::max(s0, s1);
                }
                scores[p] = sc;
            }

            std::set<int32_t> sel_set;
            for (int32_t k = 0; k < topk_n; ++k) {
                int32_t pid = h_topk[(size_t)b * topk_n + k];
                if (pid < 0 || pid >= n_pages) all_ok = false;
                if (k > 0 && pid <= h_topk[(size_t)b * topk_n + k - 1]) all_ok = false;
                sel_set.insert(pid);
            }
            if ((int32_t)sel_set.size() != topk_n) all_ok = false;
            for (int32_t sp = 0; sp < 4 && sp < n_pages; ++sp) {
                if (!sel_set.count(sp)) all_ok = false;
            }
            for (int32_t rp = std::max(0, n_pages - 8); rp < n_pages; ++rp) {
                if (!sel_set.count(rp)) all_ok = false;
            }

            float min_sel = 1e30f;
            float max_unsel = -1e30f;
            for (int32_t p = 4; p < n_pages - 8; ++p) {
                if (sel_set.count(p)) min_sel = std::min(min_sel, scores[p]);
                else max_unsel = std::max(max_unsel, scores[p]);
            }
            float viol = max_unsel - min_sel;
            if (viol > 1e-3f) {
                all_ok = false;
                worst_violation = std::max(worst_violation, viol);
            }
        }
        report_case("thm6a_qsa_topk_v3_strict_dominance", all_ok, worst_violation, all_ok ? 0.0f : 1.0f, us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_k));
        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_pool));
        CUDA_CHECK(cudaFree(d_seqlens));
        CUDA_CHECK(cudaFree(d_slots));
        CUDA_CHECK(cudaFree(d_topk));
    }

    // 6a2. es_qsa_topk_v3 mandatory 4 sink + 8 recent pages pinning under adversarial scores
    {
        const int32_t bsz = 2;
        const int32_t page_size = 16;
        const int32_t n_pages = 48;
        const int32_t seqlen = n_pages * page_size;
        const int32_t max_blocks = 64;
        const int32_t num_q_heads = 16;
        const int32_t num_kv_heads = 4;
        const int32_t head_dim = 128;
        const int32_t k_cap = 16;
        const int32_t qsa_idx_dim = 64;

        const size_t q_elems = (size_t)bsz * num_q_heads * head_dim;
        const size_t pool_elems = (size_t)bsz * max_blocks * 2 * qsa_idx_dim;
        std::vector<half> h_q(q_elems, f32_to_f16(1.0f));
        std::vector<half> h_pool(pool_elems, f32_to_f16(0.0f));
        int32_t h_slots[2] = {1, 0};
        int32_t h_seq_full[2] = {seqlen - 1, seqlen - 1};

        // Adversarial page scores:
        //   sink [0..3] and recent [n_pages-8..n_pages-1]: -16384.0f * 64 = -1.048576e6f (< -1e6f)
        //   middle [4..n_pages-9]:                         +16384.0f * 64 = +1.048576e6f (> +1e6f)
        const half h_neg = f32_to_f16(-16384.0f);
        const half h_pos = f32_to_f16(16384.0f);
        for (int32_t b = 0; b < bsz; ++b) {
            int64_t base_page = (int64_t)h_slots[b] * max_blocks;
            for (int32_t p = 0; p < n_pages; ++p) {
                bool is_mandatory = (p < 4) || (p >= n_pages - 8);
                half val = is_mandatory ? h_neg : h_pos;
                half* page_ptr = h_pool.data() + (base_page + p) * (2 * qsa_idx_dim);
                for (int32_t c = 0; c < 2 * qsa_idx_dim; ++c) {
                    page_ptr[c] = val;
                }
            }
        }

        half *d_q = nullptr, *d_pool = nullptr;
        int32_t *d_seqlens = nullptr, *d_slots = nullptr, *d_topk = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q, q_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_pool, pool_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_seqlens, (size_t)bsz * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_slots, (size_t)bsz * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_topk, (size_t)bsz * k_cap * sizeof(int32_t)));

        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pool, h_pool.data(), pool_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_seqlens, h_seq_full, sizeof(h_seq_full), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slots, h_slots, sizeof(h_slots), cudaMemcpyHostToDevice));

        float us = timer.measure_us([&]() {
            ES_CHECK(es_qsa_topk_v3(
                d_q, d_pool, d_seqlens, d_slots, d_topk, bsz, max_blocks,
                num_q_heads, num_kv_heads, head_dim, page_size, k_cap, nullptr));
        }, args.warmup, args.iters);

        std::vector<int32_t> h_topk((size_t)bsz * k_cap);
        CUDA_CHECK(cudaMemcpy(h_topk.data(), d_topk, h_topk.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

        bool all_ok = true;
        int32_t missing_mandatory = 0;
        int32_t dup_count = 0;
        for (int32_t b = 0; b < bsz; ++b) {
            std::set<int32_t> sel_set;
            int32_t valid_count = 0;
            for (int32_t k = 0; k < k_cap; ++k) {
                int32_t pid = h_topk[(size_t)b * k_cap + k];
                if (pid < 0 || pid >= n_pages) {
                    all_ok = false;
                    continue;
                }
                ++valid_count;
                if (k > 0 && pid <= h_topk[(size_t)b * k_cap + k - 1]) all_ok = false;
                if (!sel_set.insert(pid).second) {
                    ++dup_count;
                    all_ok = false;
                }
            }
            if (valid_count > k_cap || (int32_t)sel_set.size() != valid_count) all_ok = false;
            for (int32_t p = 0; p < 4; ++p) {
                if (!sel_set.count(p)) {
                    ++missing_mandatory;
                    all_ok = false;
                }
            }
            for (int32_t p = n_pages - 8; p < n_pages; ++p) {
                if (!sel_set.count(p)) {
                    ++missing_mandatory;
                    all_ok = false;
                }
            }
        }
        report_case("thm6a2_qsa_topk_v3_mandatory_sink_recent", all_ok,
                    (float)missing_mandatory, (float)dup_count, us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_pool));
        CUDA_CHECK(cudaFree(d_seqlens));
        CUDA_CHECK(cudaFree(d_slots));
        CUDA_CHECK(cudaFree(d_topk));
    }

    // 6b. es_photon_select_pages_f16 strict dominance & short-seq padding
    {
        const int32_t num_pages = 32;
        const int32_t page_size = 64;
        const int32_t chunk_size = 16;
        const int32_t seqlen = num_pages * page_size;
        const int32_t coarse_len = seqlen / chunk_size;  // 128
        const int32_t num_q_heads = 16;
        const int32_t num_kv_heads = 4;
        const int32_t gqa_ratio = num_q_heads / num_kv_heads;
        const int32_t head_dim = 128;
        const int32_t topk_pages = 10;

        std::vector<half> h_q((size_t)num_q_heads * head_dim);
        std::vector<half> h_kc((size_t)coarse_len * num_kv_heads * head_dim);
        fill_rand_f16(h_q, rng, -0.5f, 0.5f);
        fill_rand_f16(h_kc, rng, -0.5f, 0.5f);

        half *d_q = nullptr, *d_kc = nullptr;
        int32_t *d_seq = nullptr, *d_pages = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_kc, h_kc.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_seq, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pages, (size_t)topk_pages * sizeof(int32_t)));

        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_seq, &seqlen, sizeof(int32_t), cudaMemcpyHostToDevice));

        float us = timer.measure_us([&]() {
            ES_CHECK(es_photon_select_pages_f16(
                d_q, d_kc, d_seq, d_pages, coarse_len, chunk_size, page_size,
                num_q_heads, num_kv_heads, head_dim, topk_pages, nullptr));
        }, args.warmup, args.iters);

        std::vector<int32_t> h_pages((size_t)topk_pages);
        CUDA_CHECK(cudaMemcpy(h_pages.data(), d_pages, h_pages.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

        // Exact CPU page score matching photon_score_page_warp
        std::vector<float> page_scores((size_t)num_pages, -1e30f);
        int32_t chunks_per_page = page_size / chunk_size;
        for (int32_t p = 0; p < num_pages; ++p) {
            float best_p = -1e30f;
            for (int32_t c = p * chunks_per_page; c < (p + 1) * chunks_per_page; ++c) {
                float c_score = 0.0f;
                for (int32_t kvh = 0; kvh < num_kv_heads; ++kvh) {
                    float max_dot = -1e30f;
                    for (int32_t g = 0; g < gqa_ratio; ++g) {
                        int32_t qh = kvh * gqa_ratio + g;
                        float dot = 0.0f;
                        for (int32_t d = 0; d < head_dim; ++d) {
                            dot = std::fma(
                                f16_to_f32(h_q[(size_t)qh * head_dim + d]),
                                f16_to_f32(h_kc[((size_t)c * num_kv_heads + kvh) * head_dim + d]),
                                dot);
                        }
                        max_dot = std::max(max_dot, dot);
                    }
                    c_score += max_dot;
                }
                best_p = std::max(best_p, c_score);
            }
            page_scores[p] = best_p;
        }

        bool ok = true;
        std::set<int32_t> sel;
        for (int32_t k = 0; k < topk_pages; ++k) {
            if (h_pages[k] < 0 || h_pages[k] >= num_pages) ok = false;
            if (k > 0 && h_pages[k] <= h_pages[k - 1]) ok = false;
            sel.insert(h_pages[k]);
        }
        if ((int32_t)sel.size() != topk_pages) ok = false;
        if (!sel.count(0) || !sel.count(num_pages - 2) || !sel.count(num_pages - 1)) ok = false;

        float min_sel = 1e30f, max_unsel = -1e30f;
        for (int32_t p = 1; p < num_pages - 2; ++p) {
            if (sel.count(p)) min_sel = std::min(min_sel, page_scores[p]);
            else max_unsel = std::max(max_unsel, page_scores[p]);
        }
        float viol = std::max(0.0f, max_unsel - min_sel);
        if (viol > 1e-3f) ok = false;

        // Also check short-sequence exact identity + (-1) padding
        int32_t short_pages = 6;
        int32_t short_seq = short_pages * page_size;
        CUDA_CHECK(cudaMemcpy(d_seq, &short_seq, sizeof(int32_t), cudaMemcpyHostToDevice));
        ES_CHECK(es_photon_select_pages_f16(
            d_q, d_kc, d_seq, d_pages, short_pages * chunks_per_page, chunk_size, page_size,
            num_q_heads, num_kv_heads, head_dim, topk_pages, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_pages.data(), d_pages, h_pages.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int32_t k = 0; k < topk_pages; ++k) {
            int32_t exp = (k < short_pages) ? k : -1;
            if (h_pages[k] != exp) ok = false;
        }

        report_case("thm6b_photon_select_pages_dominance", ok, viol, ok ? 0.0f : 1.0f, us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_kc));
        CUDA_CHECK(cudaFree(d_seq));
        CUDA_CHECK(cudaFree(d_pages));
    }

    // 6c. es_relaxkv_rerope_k_f16 SO(2) Group Laws:
    //     R_0(K) == K, ||R_d(K)||_2 == ||K||_2, R_{d1}(R_{d2}(K)) == R_{d1+d2}(K), R_{-d}(R_d(K)) == K
    {
        const int32_t num_tokens = 128;
        const int32_t num_kv_heads = 4;
        const int32_t head_dim = 128;
        const int32_t rot_dim = 96;  // partial RoPE: [0..95] rotated, [96..127] passthrough
        const float rope_theta = 1000000.0f;
        const size_t elems = (size_t)num_tokens * num_kv_heads * head_dim;

        std::vector<half> h_k(elems);
        fill_rand_f16(h_k, rng, -1.5f, 1.5f);

        half *d_k = nullptr, *d_r0 = nullptr, *d_r1 = nullptr, *d_r12 = nullptr, *d_rsum = nullptr, *d_rinv = nullptr;
        CUDA_CHECK(cudaMalloc(&d_k, elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_r0, elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_r1, elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_r12, elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_rsum, elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_rinv, elems * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), elems * sizeof(half), cudaMemcpyHostToDevice));

        const int32_t d1 = 73;
        const int32_t d2 = 129;

        // Identity: R_0(K)
        ES_CHECK((es_status_t)es_relaxkv_rerope_k_f16(
            d_k, d_r0, num_tokens, num_kv_heads, head_dim, rot_dim, 0, rope_theta, 1.0f, nullptr));
        // R_{d2}(K)
        ES_CHECK((es_status_t)es_relaxkv_rerope_k_f16(
            d_k, d_r1, num_tokens, num_kv_heads, head_dim, rot_dim, d2, rope_theta, 1.0f, nullptr));
        // R_{d1}(R_{d2}(K))
        ES_CHECK((es_status_t)es_relaxkv_rerope_k_f16(
            d_r1, d_r12, num_tokens, num_kv_heads, head_dim, rot_dim, d1, rope_theta, 1.0f, nullptr));
        // R_{d1+d2}(K)
        float us = timer.measure_us([&]() {
            ES_CHECK((es_status_t)es_relaxkv_rerope_k_f16(
                d_k, d_rsum, num_tokens, num_kv_heads, head_dim, rot_dim, d1 + d2, rope_theta, 1.0f, nullptr));
        }, args.warmup, args.iters);
        // Exact inverse: R_{-d2}(R_{d2}(K))
        ES_CHECK((es_status_t)es_relaxkv_rerope_k_f16(
            d_r1, d_rinv, num_tokens, num_kv_heads, head_dim, rot_dim, -d2, rope_theta, 1.0f, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> h_r0(elems), h_r1(elems), h_r12(elems), h_rsum(elems), h_rinv(elems);
        CUDA_CHECK(cudaMemcpy(h_r0.data(), d_r0, elems * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_r1.data(), d_r1, elems * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_r12.data(), d_r12, elems * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_rsum.data(), d_rsum, elems * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_rinv.data(), d_rinv, elems * sizeof(half), cudaMemcpyDeviceToHost));

        std::vector<float> k_f(elems), rsum_f(elems);
        for (size_t i = 0; i < elems; ++i) {
            k_f[i] = f16_to_f32(h_k[i]);
            rsum_f[i] = f16_to_f32(h_rsum[i]);
        }

        // 1. Identity R_0(K) == K (bit-exact!)
        int id_cmp = std::memcmp(h_r0.data(), h_k.data(), elems * sizeof(half));
        ErrStats e_id = compute_err_f16(h_r0.data(), k_f.data(), elems);

        // 2. Norm preservation ||R_{d2}(K)||_2 == ||K||_2 + passthrough dims bit-exact
        float max_norm_rel = 0.0f;
        int passthrough_diffs = 0;
        for (int32_t t = 0; t < num_tokens; ++t) {
            for (int32_t h = 0; h < num_kv_heads; ++h) {
                size_t base = ((size_t)t * num_kv_heads + h) * head_dim;
                double n_orig = 0.0, n_rot = 0.0;
                for (int32_t d = 0; d < head_dim; ++d) {
                    double a = (double)f16_to_f32(h_k[base + d]);
                    double b = (double)f16_to_f32(h_r1[base + d]);
                    n_orig += a * a;
                    n_rot += b * b;
                }
                double nr_o = std::sqrt(n_orig);
                double nr_r = std::sqrt(n_rot);
                float rel = (float)(std::fabs(nr_r - nr_o) / (nr_o + 1e-12));
                max_norm_rel = std::max(max_norm_rel, rel);
                if (std::memcmp(&h_r1[base + rot_dim], &h_k[base + rot_dim], (size_t)(head_dim - rot_dim) * sizeof(half)) != 0) {
                    ++passthrough_diffs;
                }
            }
        }

        // 3. Composition law: R_{d1}(R_{d2}(K)) == R_{d1+d2}(K)
        ErrStats e_comp = compute_err_f16(h_r12.data(), rsum_f.data(), elems);

        // 4. Inverse law: R_{-d2}(R_{d2}(K)) == K
        ErrStats e_inv = compute_err_f16(h_rinv.data(), k_f.data(), elems);

        bool pass_id = (id_cmp == 0) && (e_id.max_abs == 0.0f);
        bool pass_norm = (max_norm_rel < 2e-3f) && (passthrough_diffs == 0);
        bool pass_comp = (e_comp.max_abs < 4e-3f && e_comp.rel_l2 < 2e-3f);
        bool pass_inv = (e_inv.max_abs < 4e-3f && e_inv.rel_l2 < 2e-3f);

        report_case("thm6c1_rerope_identity_R0_bitexact", pass_id, e_id.max_abs, (float)(id_cmp != 0), us, 0.0, 0.0, fails);
        report_case("thm6c2_rerope_norm_preserve_passthrough", pass_norm, max_norm_rel, (float)passthrough_diffs, us, 0.0, 0.0, fails);
        report_case("thm6c3_rerope_composition_R_d1_d2", pass_comp, e_comp.max_abs, e_comp.rel_l2, us, 0.0, 0.0, fails);
        report_case("thm6c4_rerope_inverse_R_neg_d", pass_inv, e_inv.max_abs, e_inv.rel_l2, us, 0.0, 0.0, fails);

        CUDA_CHECK(cudaFree(d_k));
        CUDA_CHECK(cudaFree(d_r0));
        CUDA_CHECK(cudaFree(d_r1));
        CUDA_CHECK(cudaFree(d_r12));
        CUDA_CHECK(cudaFree(d_rsum));
        CUDA_CHECK(cudaFree(d_rinv));
    }
}

// ============================================================================
// Theorem 7: QSA Ring Wrap-Around, BM32 Indexer Eviction & Sparse Verify Split-K
//   - es_qsa_fused_prepare_ring_f16 + es_qsa_ring_read_slot_f16: null guard,
//     modulo-16 ring wrap across positions 14..17, and FP64 RMSNorm parity on
//     wrapped slot 17 (index 1).
//   - es_qsa_indexer_bm32_fp8_topk: null/undersized-scratch guards, small
//     num_blocks=4 top-2 ordering, and scale-zeroing sabotage evicting block 2.
//   - es_qsa_sparse_verify_splitk_f16: null guard, M=1 n_splits=1, bit-exact
//     zero leak from poisoned unselected block 1 (memcmp == 0), and positive
//     control divergence from poisoned selected block 0.
// ============================================================================
static void prove_qsa_ring_bm32_splitk_sabotage(int& fails) {
    Xorshift32 rng(0xA0040001u);

    // 7a. Ring wrap-around at pos 14..17 (slots 14, 15, 0, 1)
    const int n_tok = 4, n_heads = 2, hd = 32, half_d = 16;
    std::vector<half> h_q(n_tok * n_heads * hd), h_k(n_tok * n_heads * hd), h_w(hd, f32_to_f16(1.0f));
    fill_rand_f16(h_q, rng, -0.8f, 0.8f);
    fill_rand_f16(h_k, rng, -0.8f, 0.8f);
    std::vector<float> h_cos(32 * half_d, 1.0f), h_sin(32 * half_d, 0.0f);

    half *d_q, *d_k, *d_w, *d_qo, *d_ring, *d_rb;
    uint8_t *d_kfp8, *d_bfp8;
    float *d_cos, *d_sin, *d_ksc, *d_bsc;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w, hd * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_cos, h_cos.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sin, h_sin.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qo, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kfp8, h_k.size()));
    CUDA_CHECK(cudaMalloc(&d_ksc, n_tok * n_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ring, 16 * n_heads * hd * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_bfp8, 8 * n_heads * hd));
    CUDA_CHECK(cudaMalloc(&d_bsc, 8 * n_heads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rb, n_heads * hd * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), hd * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cos, h_cos.data(), h_cos.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sin, h_sin.data(), h_sin.size() * sizeof(float), cudaMemcpyHostToDevice));

    bool ok_ring = (es_qsa_ring_read_slot_f16(nullptr, d_rb, 0, n_heads, hd, nullptr) == ES_ERR_INVALID_ARG);
    ES_CHECK(es_qsa_fused_prepare_ring_f16(d_q, d_k, d_w, d_w, d_cos, d_sin, d_qo, d_kfp8, d_ksc, d_ring, d_bfp8, d_bsc,
                                           n_tok, n_heads, hd, 14, 1e-6f, nullptr));
    ES_CHECK(es_qsa_ring_read_slot_f16(d_ring, d_rb, 17, n_heads, hd, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> got_rb(n_heads * hd);
    CUDA_CHECK(cudaMemcpy(got_rb.data(), d_rb, got_rb.size() * sizeof(half), cudaMemcpyDeviceToHost));
    double ring_err = 0.0;
    for (int h = 0; h < n_heads; ++h) {
        double sq = 0.0;
        for (int d = 0; d < hd; ++d) { double v = (double)f16_to_f32(h_k[(3 * n_heads + h) * hd + d]); sq += v * v; }
        double inv = 1.0 / std::sqrt(sq / (double)hd + 1e-6);
        for (int d = 0; d < hd; ++d) {
            double ref = (double)f16_to_f32(h_k[(3 * n_heads + h) * hd + d]) * inv;
            ring_err = std::max(ring_err, std::fabs((double)f16_to_f32(got_rb[h * hd + d]) - ref));
        }
    }
    ok_ring &= (ring_err < 3e-3);
    report_case("thm7a_qsa_ring_wrap_pos17_slot1", ok_ring, (float)ring_err, 0.0f, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_cos));
    CUDA_CHECK(cudaFree(d_sin));
    CUDA_CHECK(cudaFree(d_qo));
    CUDA_CHECK(cudaFree(d_kfp8));
    CUDA_CHECK(cudaFree(d_ksc));
    CUDA_CHECK(cudaFree(d_ring));
    CUDA_CHECK(cudaFree(d_bfp8));
    CUDA_CHECK(cudaFree(d_bsc));
    CUDA_CHECK(cudaFree(d_rb));

    // 7b. es_qsa_indexer_bm32_fp8_topk: small num_blocks=4 + sabotage eviction
    const int nb = 4, ih = 2, idim = 16, tk = 2;
    std::vector<half> h_qi(ih * idim, f32_to_f16(1.0f));
    std::vector<uint8_t> h_kbf(nb * ih * idim, __nv_fp8_e4m3(0.5f).__x);
    std::vector<float> h_kbs(nb * ih, 0.5f);
    h_kbs[2 * ih + 0] = 10.0f; h_kbs[2 * ih + 1] = 10.0f;
    h_kbs[1 * ih + 0] = 5.0f;  h_kbs[1 * ih + 1] = 5.0f;
    half* d_qi;
    uint8_t* d_kbf;
    float *d_kbs, *d_isc, *d_osc;
    int32_t* d_obid;
    void* d_meta;
    CUDA_CHECK(cudaMalloc(&d_qi, h_qi.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kbf, h_kbf.size()));
    CUDA_CHECK(cudaMalloc(&d_kbs, h_kbs.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_isc, nb * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_osc, tk * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_obid, tk * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_meta, 8192));
    CUDA_CHECK(cudaMemcpy(d_qi, h_qi.data(), h_qi.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kbf, h_kbf.data(), h_kbf.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kbs, h_kbs.data(), h_kbs.size() * sizeof(float), cudaMemcpyHostToDevice));
    bool ok_bm = (es_qsa_indexer_bm32_fp8_topk(nullptr, d_kbf, d_kbs, nullptr, d_obid, d_osc, d_isc, d_meta, 8192, nb, ih, idim, tk, nullptr) == ES_ERR_INVALID_ARG) &&
                 (es_qsa_indexer_bm32_fp8_topk(d_qi, d_kbf, d_kbs, nullptr, d_obid, d_osc, d_isc, d_meta, 1024, nb, ih, idim, tk, nullptr) == ES_ERR_INVALID_ARG);
    ES_CHECK(es_qsa_indexer_bm32_fp8_topk(d_qi, d_kbf, d_kbs, nullptr, d_obid, d_osc, d_isc, d_meta, 8192, nb, ih, idim, tk, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t got_b[2] = {-1, -1};
    CUDA_CHECK(cudaMemcpy(got_b, d_obid, sizeof(got_b), cudaMemcpyDeviceToHost));
    ok_bm &= (got_b[0] == 2 && got_b[1] == 1);
    // Sabotage: zero block 2 scale -> block 2 evicted, block 1 promoted to top-0
    h_kbs[2 * ih + 0] = 0.0f; h_kbs[2 * ih + 1] = 0.0f;
    CUDA_CHECK(cudaMemcpy(d_kbs, h_kbs.data(), h_kbs.size() * sizeof(float), cudaMemcpyHostToDevice));
    ES_CHECK(es_qsa_indexer_bm32_fp8_topk(d_qi, d_kbf, d_kbs, nullptr, d_obid, d_osc, d_isc, d_meta, 8192, nb, ih, idim, tk, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(got_b, d_obid, sizeof(got_b), cudaMemcpyDeviceToHost));
    ok_bm &= (got_b[0] == 1);
    report_case("thm7b_qsa_indexer_bm32_small_sab_evict", ok_bm, ok_bm ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);
    CUDA_CHECK(cudaFree(d_qi));
    CUDA_CHECK(cudaFree(d_kbf));
    CUDA_CHECK(cudaFree(d_kbs));
    CUDA_CHECK(cudaFree(d_isc));
    CUDA_CHECK(cudaFree(d_osc));
    CUDA_CHECK(cudaFree(d_obid));
    CUDA_CHECK(cudaFree(d_meta));

    // 7c. es_qsa_sparse_verify_splitk_f16: unselected-block 0-ULP poison + selected-block control
    const int M = 1, nh = 2, nkvh = 1, shd = 32, btok = 4, nblks = 4, sk_tk = 2, nsp = 1;
    std::vector<half> h_qv(nh * shd), h_kc(nblks * btok * shd), h_vc(nblks * btok * shd);
    fill_rand_f16(h_qv, rng, -0.5f, 0.5f);
    fill_rand_f16(h_kc, rng, -0.5f, 0.5f);
    fill_rand_f16(h_vc, rng, -0.5f, 0.5f);
    int32_t h_sel[2] = {0, 2};
    half *d_qv, *d_kc, *d_vc, *d_ov;
    int32_t* d_sel;
    float *d_po, *d_pl;
    CUDA_CHECK(cudaMalloc(&d_qv, h_qv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_kc, h_kc.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_vc, h_vc.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ov, h_qv.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sel, sizeof(h_sel)));
    CUDA_CHECK(cudaMalloc(&d_po, nh * nsp * shd * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pl, nh * nsp * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_qv, h_qv.data(), h_qv.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sel, h_sel, sizeof(h_sel), cudaMemcpyHostToDevice));

    float sc = 1.0f / std::sqrt((float)shd);
    bool ok_sv = (es_qsa_sparse_verify_splitk_f16(nullptr, d_kc, d_vc, d_sel, d_ov, d_po, d_pl, M, nh, nkvh, shd, sk_tk, btok, nsp, sc, nullptr) == ES_ERR_INVALID_ARG);
    ES_CHECK(es_qsa_sparse_verify_splitk_f16(d_qv, d_kc, d_vc, d_sel, d_ov, d_po, d_pl, M, nh, nkvh, shd, sk_tk, btok, nsp, sc, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> o0(h_qv.size()), o1(h_qv.size()), o2(h_qv.size());
    CUDA_CHECK(cudaMemcpy(o0.data(), d_ov, o0.size() * sizeof(half), cudaMemcpyDeviceToHost));
    // Poison unselected block 1 -> 0-ULP leak
    for (int t = 4; t < 8; ++t) for (int d = 0; d < shd; ++d) h_vc[t * shd + d] = f32_to_f16(50.0f);
    CUDA_CHECK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * sizeof(half), cudaMemcpyHostToDevice));
    ES_CHECK(es_qsa_sparse_verify_splitk_f16(d_qv, d_kc, d_vc, d_sel, d_ov, d_po, d_pl, M, nh, nkvh, shd, sk_tk, btok, nsp, sc, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(o1.data(), d_ov, o1.size() * sizeof(half), cudaMemcpyDeviceToHost));
    bool unsel_zero_leak = (std::memcmp(o0.data(), o1.data(), o0.size() * sizeof(half)) == 0);
    // Positive control: poison selected block 0 -> must diverge
    for (int t = 0; t < 4; ++t) for (int d = 0; d < shd; ++d) h_vc[t * shd + d] = f32_to_f16(50.0f);
    CUDA_CHECK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * sizeof(half), cudaMemcpyHostToDevice));
    ES_CHECK(es_qsa_sparse_verify_splitk_f16(d_qv, d_kc, d_vc, d_sel, d_ov, d_po, d_pl, M, nh, nkvh, shd, sk_tk, btok, nsp, sc, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(o2.data(), d_ov, o2.size() * sizeof(half), cudaMemcpyDeviceToHost));
    float diff_sel = 0.0f;
    for (size_t i = 0; i < o0.size(); ++i) diff_sel = std::max(diff_sel, std::fabs(f16_to_f32(o0[i]) - f16_to_f32(o2[i])));
    ok_sv &= unsel_zero_leak && (diff_sel > 1.0f);
    report_case("thm7c_qsa_sparse_verify_splitk_poison", ok_sv, unsel_zero_leak ? 0.0f : 1.0f, diff_sel, 0.0f, 0.0, 0.0, fails);

    CUDA_CHECK(cudaFree(d_qv));
    CUDA_CHECK(cudaFree(d_kc));
    CUDA_CHECK(cudaFree(d_vc));
    CUDA_CHECK(cudaFree(d_ov));
    CUDA_CHECK(cudaFree(d_sel));
    CUDA_CHECK(cudaFree(d_po));
    CUDA_CHECK(cudaFree(d_pl));
}

static void prove_kv_law33_and_roofline(int& fails) {
    law33::run_canary_self_test(fails);

    Xorshift32 rng(0xB1AC40u);
    const int32_t hq = 32, hkv = 4, hd = 128;
    const float sm_scale = 1.0f / std::sqrt((float)hd);

    // 1. Real-dim flat causal prefill (q=256, kv=256, hq=32, hkv=4, hd=128)
    {
        const int32_t q_len = 256, kv_len = 256;
        std::vector<half> h_q((size_t)q_len * hq * hd), h_k((size_t)kv_len * hkv * hd), h_v((size_t)kv_len * hkv * hd);
        fill_rand_f16(h_q, rng, -0.5f, 0.5f);
        fill_rand_f16(h_k, rng, -0.5f, 0.5f);
        fill_rand_f16(h_v, rng, -0.5f, 0.5f);
        law33::GuardedBuf<half> g_q(h_q.size()), g_k(h_k.size()), g_v(h_v.size()), g_o(h_q.size());
        g_q.upload(h_q);
        g_k.upload(h_k);
        g_v.upload(h_v);
        g_o.poison_and_verify(1);
        ES_CHECK(es_flash_attn_prefill_flat_f16(g_q.cptr(), g_k.cptr(), g_v.cptr(), g_o.ptr(),
                                                q_len, kv_len, hq, hkv, hd, sm_scale, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto ho = g_o.download();
        bool fin = true;
        for (half h : ho) if (!std::isfinite(f16_to_f32(h))) { fin = false; break; }
        bool can = g_o.verify_canaries("kv_prefill_flat_out");
        double bytes = (double)(h_q.size() * 2 + h_k.size() + h_v.size()) * 2.0;
        auto rm = law33::measure_roofline(3, 15, bytes, [&]() {
            ES_CHECK(es_flash_attn_prefill_flat_f16(g_q.cptr(), g_k.cptr(), g_v.cptr(), g_o.ptr(),
                                                    q_len, kv_len, hq, hkv, hd, sm_scale, 0, nullptr));
        });
        law33::report_roofline("kv_prefill_flat_256_32q_4kv_hd128", fin && can,
                               fin && can ? 0.0 : 1.0, 0.0, rm,
                               "compute-bound tiled FA2 L2-hot (4.5 MiB min traffic)", fails);
    }

    // 2. Real-dim NVFP4 paged decode (ctx=2048, pages=128, page_size=16, hq=32, hkv=4, hd=128)
    {
        const int32_t pages = 128, pg_sz = 16, ctx = pages * pg_sz;
        PagedKvFixture kv;
        kv.init(pages, pg_sz, hkv, hd);
        for (int32_t p = 0; p < pages; ++p)
            for (int32_t t = 0; t < pg_sz; ++t)
                for (int32_t h = 0; h < hkv; ++h)
                    for (int32_t d = 0; d < hd; ++d) {
                        kv.k_at(p, t, h, d) = f32_to_f16(rng.next_f32(-0.5f, 0.5f));
                        kv.v_at(p, t, h, d) = f32_to_f16(rng.next_f32(-0.5f, 0.5f));
                    }
        kv.upload_and_seal(pages - 1);

        std::vector<half> h_q((size_t)hq * hd);
        fill_rand_f16(h_q, rng, -0.5f, 0.5f);
        std::vector<int32_t> h_bt(pages);
        for (int32_t p = 0; p < pages; ++p) h_bt[p] = p;
        law33::GuardedBuf<half> g_q(h_q.size()), g_o(h_q.size());
        law33::GuardedBuf<int32_t> g_bt(pages), g_seq(1), g_rid(1);
        g_q.upload(h_q); g_bt.upload(h_bt);
        g_seq.upload(std::vector<int32_t>{ctx});
        g_rid.upload(std::vector<int32_t>{0});
        g_o.poison_and_verify(2);

        EsGraphDesc desc = {};
        desc.active_rows = 1;
        desc.bucket_rows = 1;
        desc.max_seq_pages = pages;
        desc.extra_tokens = 0;
        desc.d_cache_seqlens = g_seq.ptr();
        desc.d_block_table = g_bt.ptr();
        desc.d_row_ids = g_rid.ptr();

        ES_CHECK(es_nvfp4_paged_attn_decode(
            g_q.cptr(), kv.d_knv, kv.d_ksc, kv.d_kmean, kv.d_vnv, kv.d_vsc, kv.d_fp16, kv.d_pslot,
            &desc, g_o.ptr(), hq, hkv, hd, pg_sz, sm_scale, nullptr, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto ho = g_o.download();
        bool fin = true;
        for (half h : ho) if (!std::isfinite(f16_to_f32(h))) { fin = false; break; }
        bool can = g_o.verify_canaries("kv_decode_nvfp4_out");
        double bytes = (double)(kv.nv_bytes * 2 + kv.sc_bytes * 2 + h_q.size() * 4);
        auto rm = law33::measure_roofline(3, 15, bytes, [&]() {
            ES_CHECK(es_nvfp4_paged_attn_decode(
                g_q.cptr(), kv.d_knv, kv.d_ksc, kv.d_kmean, kv.d_vnv, kv.d_vsc, kv.d_fp16, kv.d_pslot,
                &desc, g_o.ptr(), hq, hkv, hd, pg_sz, sm_scale, nullptr, 0, nullptr));
        });
        law33::report_roofline("kv_nvfp4_decode_ctx2048_32q_4kv_hd128", fin && can,
                               fin && can ? 0.0 : 1.0, 0.0, rm,
                               "4-KV-head split-KV L2-hot NVFP4 dequant overhead", fails);
        kv.destroy();
    }
}


}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    int fails = 0;
    std::printf("=== First-Principles Math Proofs: NVFP4, KVarN, QSA, PHOTON & Re-RoPE ===\n");

    prove_nvfp4_and_kvarn_bounds(args, fails);
    prove_qsa_photon_and_rerope_laws(args, fails);
    prove_qsa_ring_bm32_splitk_sabotage(fails);
    prove_kv_law33_and_roofline(fails);

    std::printf("=== Summary: %d failed ===\n", fails);
    return fails == 0 ? 0 : 1;
}
