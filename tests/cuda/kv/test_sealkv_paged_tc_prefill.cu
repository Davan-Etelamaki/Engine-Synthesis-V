// Scope: SealKV NVFP4 paged tensor-core GQA prefill verification.
// Targets: es_nvfp4_paged_prefill_gqa_tc.
// Invariants: max_abs and rel_l2 within tolerance against FP32 CPU reference.
#include "test_common.cuh"
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

extern "C" int es_nvfp4_paged_prefill_gqa_tc(
    const void* q,
    const void* k_nvfp4,
    const void* k_scales,
    const void* k_mean,
    const void* v_nvfp4,
    const void* v_scales,
    const void* page_fp16_buf,
    const int32_t* page_fp16_slot,
    const int32_t* block_table,
    void* out,
    int32_t rows,
    int32_t start_pos,
    int32_t kv_len,
    int32_t max_seq_pages,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale,
    const int32_t* topk_indices,
    int32_t topk_k,
    void* stream);

namespace {

static constexpr float kE2M1Lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

static uint8_t quant_e2m1_host(float v) {
    float av = std::fabs(v);
    uint8_t idx = (uint8_t)((av > 0.25f) + (av > 0.75f) + (av > 1.25f) + (av > 1.75f) +
                            (av > 2.50f) + (av > 3.50f) + (av > 5.00f));
    return (uint8_t)(idx | (v < 0.0f ? 8u : 0u));
}

static float decode_e2m1_host(uint8_t nib) {
    float mag = kE2M1Lut[nib & 7u];
    return (nib & 8u) ? -mag : mag;
}

struct PagedKvFixture {
    int32_t num_phys_pages = 0;
    int32_t max_seq_pages = 0;
    int32_t page_size = 0;
    int32_t num_kv_heads = 0;
    int32_t head_dim = 0;
    int32_t kv_len = 0;
    int32_t open_tail_phys = -1;

    std::vector<int32_t> block_table;
    std::vector<int32_t> page_fp16_slot;
    std::vector<half> page_fp16_buf;

    // Original FP32 K/V indexed by [pos, kvh, d]
    std::vector<float> k_orig_f32;
    std::vector<float> v_orig_f32;
    // Exact dequantized FP16-rounded K/V indexed by [pos, kvh, d]
    std::vector<float> k_deq_f32;
    std::vector<float> v_deq_f32;

    // Device-layout paged NVFP4 buffers
    std::vector<uint8_t> k_nvfp4;
    std::vector<__nv_fp8_e4m3> k_scales;
    std::vector<half> k_mean;
    std::vector<uint8_t> v_nvfp4;
    std::vector<__nv_fp8_e4m3> v_scales;
};

static PagedKvFixture build_paged_kv_fixture(
    int32_t kv_len,
    int32_t page_size,
    int32_t num_kv_heads,
    int32_t head_dim,
    bool use_open_tail_fp16,
    Xorshift32& rng)
{
    PagedKvFixture fx;
    fx.page_size = page_size;
    fx.num_kv_heads = num_kv_heads;
    fx.head_dim = head_dim;
    fx.kv_len = kv_len;

    const int32_t n_logical = (kv_len + page_size - 1) / page_size;
    fx.max_seq_pages = n_logical + 2;
    fx.num_phys_pages = n_logical + 4;

    // Permuted physical page table to verify non-identity paging.
    fx.block_table.assign((size_t)fx.max_seq_pages, -1);
    for (int32_t p = 0; p < n_logical; ++p) {
        fx.block_table[(size_t)p] = (n_logical - 1 - p) + 2;
    }

    fx.k_orig_f32.resize((size_t)kv_len * num_kv_heads * head_dim);
    fx.v_orig_f32.resize((size_t)kv_len * num_kv_heads * head_dim);
    fx.k_deq_f32.resize((size_t)kv_len * num_kv_heads * head_dim);
    fx.v_deq_f32.resize((size_t)kv_len * num_kv_heads * head_dim);

    for (size_t i = 0; i < fx.k_orig_f32.size(); ++i) {
        fx.k_orig_f32[i] = rng.next_f32(-0.6f, 0.6f);
        fx.v_orig_f32[i] = rng.next_f32(-0.6f, 0.6f);
    }

    const int32_t blocks_per_head = head_dim / 16;
    const size_t total_phys_toks = (size_t)fx.num_phys_pages * page_size;
    fx.k_nvfp4.assign(total_phys_toks * num_kv_heads * (head_dim / 2), 0u);
    fx.v_nvfp4.assign(total_phys_toks * num_kv_heads * (head_dim / 2), 0u);
    fx.k_scales.assign(total_phys_toks * num_kv_heads * blocks_per_head, __nv_fp8_e4m3(0.0f));
    fx.v_scales.assign(total_phys_toks * num_kv_heads * blocks_per_head, __nv_fp8_e4m3(0.0f));
    fx.k_mean.assign((size_t)fx.num_phys_pages * num_kv_heads * head_dim, f32_to_f16(0.0f));

    fx.page_fp16_slot.assign((size_t)fx.num_phys_pages, -1);
    if (use_open_tail_fp16 && n_logical > 0) {
        fx.open_tail_phys = fx.block_table[(size_t)(n_logical - 1)];
        fx.page_fp16_slot[(size_t)fx.open_tail_phys] = 0;
        const size_t slot_plane = (size_t)page_size * num_kv_heads * head_dim;
        fx.page_fp16_buf.assign(2 * slot_plane, f32_to_f16(0.0f));
    }

    const size_t pk_tok_stride = (size_t)num_kv_heads * (head_dim / 2);
    const size_t sc_tok_stride = (size_t)num_kv_heads * blocks_per_head;
    const size_t slot_plane_stride = (size_t)page_size * num_kv_heads * head_dim;

    for (int32_t p = 0; p < n_logical; ++p) {
        const int32_t phys = fx.block_table[(size_t)p];
        const int32_t tok_end = std::min(page_size, kv_len - p * page_size);
        const bool is_fp16_slot = (use_open_tail_fp16 && phys == fx.open_tail_phys);

        if (is_fp16_slot) {
            for (int32_t t = 0; t < tok_end; ++t) {
                const int32_t pos = p * page_size + t;
                for (int32_t kvh = 0; kvh < num_kv_heads; ++kvh) {
                    for (int32_t d = 0; d < head_dim; ++d) {
                        const size_t orig_idx = ((size_t)pos * num_kv_heads + kvh) * head_dim + d;
                        const size_t tok_off = ((size_t)t * num_kv_heads + kvh) * head_dim + d;
                        half kh = f32_to_f16(fx.k_orig_f32[orig_idx]);
                        half vh = f32_to_f16(fx.v_orig_f32[orig_idx]);
                        fx.page_fp16_buf[0 * slot_plane_stride + tok_off] = kh;
                        fx.page_fp16_buf[1 * slot_plane_stride + tok_off] = vh;
                        fx.k_deq_f32[orig_idx] = f16_to_f32(kh);
                        fx.v_deq_f32[orig_idx] = f16_to_f32(vh);
                    }
                }
            }
            continue;
        }

        // Compute per-page, per-head K channel mean (rounded to FP16).
        for (int32_t kvh = 0; kvh < num_kv_heads; ++kvh) {
            for (int32_t d = 0; d < head_dim; ++d) {
                float sum = 0.0f;
                for (int32_t t = 0; t < tok_end; ++t) {
                    const int32_t pos = p * page_size + t;
                    sum += fx.k_orig_f32[((size_t)pos * num_kv_heads + kvh) * head_dim + d];
                }
                const float mean_v = (tok_end > 0) ? (sum / (float)tok_end) : 0.0f;
                fx.k_mean[((size_t)phys * num_kv_heads + kvh) * head_dim + d] = f32_to_f16(mean_v);
            }
        }

        // Quantize K residual and V into NVFP4 + FP8 E4M3 scales per 16-element block.
        for (int32_t t = 0; t < tok_end; ++t) {
            const int32_t pos = p * page_size + t;
            const size_t phys_tok = (size_t)phys * page_size + t;
            for (int32_t kvh = 0; kvh < num_kv_heads; ++kvh) {
                for (int32_t blk = 0; blk < blocks_per_head; ++blk) {
                    const int32_t d0 = blk * 16;
                    float k_max = 0.0f;
                    float v_max = 0.0f;
                    float k_res[16];
                    float v_raw[16];
                    for (int32_t i = 0; i < 16; ++i) {
                        const int32_t d = d0 + i;
                        const size_t orig_idx = ((size_t)pos * num_kv_heads + kvh) * head_dim + d;
                        const float km = f16_to_f32(fx.k_mean[((size_t)phys * num_kv_heads + kvh) * head_dim + d]);
                        k_res[i] = fx.k_orig_f32[orig_idx] - km;
                        v_raw[i] = fx.v_orig_f32[orig_idx];
                        k_max = std::max(k_max, std::fabs(k_res[i]));
                        v_max = std::max(v_max, std::fabs(v_raw[i]));
                    }
                    __nv_fp8_e4m3 ks_fp8(std::max(k_max / 6.0f, 1e-4f));
                    __nv_fp8_e4m3 vs_fp8(std::max(v_max / 6.0f, 1e-4f));
                    const float ks_f = (float)ks_fp8;
                    const float vs_f = (float)vs_fp8;
                    const size_t sc_idx = phys_tok * sc_tok_stride + (size_t)kvh * blocks_per_head + blk;
                    fx.k_scales[sc_idx] = ks_fp8;
                    fx.v_scales[sc_idx] = vs_fp8;

                    for (int32_t i = 0; i < 16; i += 2) {
                        const int32_t d = d0 + i;
                        uint8_t kn0 = quant_e2m1_host(k_res[i] / ks_f);
                        uint8_t kn1 = quant_e2m1_host(k_res[i + 1] / ks_f);
                        uint8_t vn0 = quant_e2m1_host(v_raw[i] / vs_f);
                        uint8_t vn1 = quant_e2m1_host(v_raw[i + 1] / vs_f);
                        const size_t pk_idx = phys_tok * pk_tok_stride + (size_t)kvh * (head_dim / 2) + (d / 2);
                        fx.k_nvfp4[pk_idx] = (uint8_t)(kn0 | (kn1 << 4));
                        fx.v_nvfp4[pk_idx] = (uint8_t)(vn0 | (vn1 << 4));

                        const float km0 = f16_to_f32(fx.k_mean[((size_t)phys * num_kv_heads + kvh) * head_dim + d]);
                        const float km1 = f16_to_f32(fx.k_mean[((size_t)phys * num_kv_heads + kvh) * head_dim + d + 1]);
                        const float ks_h = f16_to_f32(static_cast<half>(ks_fp8));
                        const float vs_h = f16_to_f32(static_cast<half>(vs_fp8));
                        const size_t o0 = ((size_t)pos * num_kv_heads + kvh) * head_dim + d;
                        fx.k_deq_f32[o0] = f16_to_f32(f32_to_f16(decode_e2m1_host(kn0) * ks_h + km0));
                        fx.k_deq_f32[o0 + 1] = f16_to_f32(f32_to_f16(decode_e2m1_host(kn1) * ks_h + km1));
                        fx.v_deq_f32[o0] = f16_to_f32(f32_to_f16(decode_e2m1_host(vn0) * vs_h));
                        fx.v_deq_f32[o0 + 1] = f16_to_f32(f32_to_f16(decode_e2m1_host(vn1) * vs_h));
                    }
                }
            }
        }
    }
    return fx;
}

static void cpu_causal_paged_attn_ref(
    const std::vector<half>& q,
    const std::vector<float>& k_f32,
    const std::vector<float>& v_f32,
    const std::vector<int32_t>& block_table,
    const int32_t* topk_indices,
    int32_t topk_k,
    int32_t rows,
    int32_t start_pos,
    int32_t kv_len,
    int32_t max_seq_pages,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale,
    std::vector<float>& out_ref)
{
    out_ref.assign((size_t)rows * num_q_heads * head_dim, 0.0f);
    const int32_t gqa = num_q_heads / num_kv_heads;
    const bool use_sparse = (topk_indices != nullptr && topk_k > 0);

    for (int32_t r = 0; r < rows; ++r) {
        const int32_t kv_limit = std::min(kv_len, start_pos + r + 1);
        if (kv_limit <= 0) continue;

        std::vector<int32_t> pages;
        if (use_sparse) {
            for (int32_t k = 0; k < topk_k; ++k) {
                int32_t p = topk_indices[(size_t)r * topk_k + k];
                if (p >= 0 && p < max_seq_pages && block_table[(size_t)p] >= 0) {
                    pages.push_back(p);
                }
            }
        } else {
            int32_t n_pages = std::min((kv_limit + page_size - 1) / page_size, max_seq_pages);
            for (int32_t p = 0; p < n_pages; ++p) {
                if (block_table[(size_t)p] >= 0) pages.push_back(p);
            }
        }

        for (int32_t qh = 0; qh < num_q_heads; ++qh) {
            const int32_t kvh = qh / gqa;
            const size_t q_off = ((size_t)r * num_q_heads + qh) * head_dim;

            std::vector<float> scores;
            std::vector<int32_t> positions;
            float max_s = -1e30f;

            for (int32_t p : pages) {
                int32_t tok_end = std::min(page_size, kv_limit - p * page_size);
                for (int32_t t = 0; t < tok_end; ++t) {
                    int32_t pos = p * page_size + t;
                    const size_t kv_off = ((size_t)pos * num_kv_heads + kvh) * head_dim;
                    float dot = 0.0f;
                    for (int32_t d = 0; d < head_dim; ++d) {
                        dot += f16_to_f32(q[q_off + d]) * k_f32[kv_off + d];
                    }
                    float s = dot * sm_scale;
                    scores.push_back(s);
                    positions.push_back(pos);
                    if (s > max_s) max_s = s;
                }
            }

            if (positions.empty()) continue;
            float sum_w = 0.0f;
            std::vector<float> weights(scores.size());
            for (size_t i = 0; i < scores.size(); ++i) {
                weights[i] = std::exp(scores[i] - max_s);
                sum_w += weights[i];
            }
            const float inv_sum = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
            for (int32_t d = 0; d < head_dim; ++d) {
                float acc = 0.0f;
                for (size_t i = 0; i < positions.size(); ++i) {
                    const size_t kv_off = ((size_t)positions[i] * num_kv_heads + kvh) * head_dim + d;
                    acc += weights[i] * v_f32[kv_off];
                }
                out_ref[q_off + d] = acc * inv_sum;
            }
        }
    }
}

static void run_case(
    const char* label,
    int32_t rows,
    int32_t start_pos,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    bool use_open_tail_fp16,
    int32_t topk_k,
    const TestArgs& args,
    uint32_t seed,
    int& fail_count)
{
    Xorshift32 rng(seed);
    PagedKvFixture fx = build_paged_kv_fixture(
        kv_len, page_size, num_kv_heads, head_dim, use_open_tail_fp16, rng);

    std::vector<half> h_q((size_t)rows * num_q_heads * head_dim);
    fill_rand_f16(h_q, rng, -0.5f, 0.5f);

    std::vector<int32_t> h_topk;
    if (topk_k > 0) {
        h_topk.assign((size_t)rows * topk_k, -1);
        for (int32_t r = 0; r < rows; ++r) {
            int32_t kv_limit = std::min(kv_len, start_pos + r + 1);
            int32_t n_avail = std::min((kv_limit + page_size - 1) / page_size, fx.max_seq_pages);
            if (n_avail <= 0) continue;
            // Select sink page 0, latest causal page, and distinct interior pages (with -1 pad if n_avail < topk_k).
            std::vector<int32_t> chosen;
            chosen.push_back(0);
            if (n_avail > 1) chosen.push_back(n_avail - 1);
            for (int32_t s = 1; (int32_t)chosen.size() < topk_k && s < n_avail - 1; ++s) {
                int32_t cand = (int32_t)((rng.next_u32() % (uint32_t)(n_avail - 2)) + 1u);
                if (std::find(chosen.begin(), chosen.end(), cand) == chosen.end()) {
                    chosen.push_back(cand);
                }
            }
            for (size_t k = 0; k < chosen.size() && (int32_t)k < topk_k; ++k) {
                h_topk[(size_t)r * topk_k + k] = chosen[k];
            }
        }
    }

    const float sm_scale = 1.0f / std::sqrt((float)head_dim);
    std::vector<float> ref_orig;
    std::vector<float> ref_deq;
    cpu_causal_paged_attn_ref(
        h_q, fx.k_orig_f32, fx.v_orig_f32, fx.block_table,
        h_topk.empty() ? nullptr : h_topk.data(), topk_k,
        rows, start_pos, kv_len, fx.max_seq_pages,
        num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, ref_orig);
    cpu_causal_paged_attn_ref(
        h_q, fx.k_deq_f32, fx.v_deq_f32, fx.block_table,
        h_topk.empty() ? nullptr : h_topk.data(), topk_k,
        rows, start_pos, kv_len, fx.max_seq_pages,
        num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, ref_deq);

    half* d_q = nullptr;
    uint8_t* d_k_nvfp4 = nullptr;
    __nv_fp8_e4m3* d_k_sc = nullptr;
    half* d_k_mean = nullptr;
    uint8_t* d_v_nvfp4 = nullptr;
    __nv_fp8_e4m3* d_v_sc = nullptr;
    half* d_fp16_buf = nullptr;
    int32_t* d_fp16_slot = nullptr;
    int32_t* d_bt = nullptr;
    int32_t* d_topk = nullptr;
    half* d_out = nullptr;

    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_nvfp4, fx.k_nvfp4.size() * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_k_sc, fx.k_scales.size() * sizeof(__nv_fp8_e4m3)));
    CUDA_CHECK(cudaMalloc(&d_k_mean, fx.k_mean.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v_nvfp4, fx.v_nvfp4.size() * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_v_sc, fx.v_scales.size() * sizeof(__nv_fp8_e4m3)));
    CUDA_CHECK(cudaMalloc(&d_bt, fx.block_table.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_nvfp4, fx.k_nvfp4.data(), fx.k_nvfp4.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_sc, fx.k_scales.data(), fx.k_scales.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_mean, fx.k_mean.data(), fx.k_mean.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_nvfp4, fx.v_nvfp4.data(), fx.v_nvfp4.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_sc, fx.v_scales.data(), fx.v_scales.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, fx.block_table.data(), fx.block_table.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    if (use_open_tail_fp16) {
        CUDA_CHECK(cudaMalloc(&d_fp16_buf, fx.page_fp16_buf.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_fp16_slot, fx.page_fp16_slot.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_fp16_buf, fx.page_fp16_buf.data(), fx.page_fp16_buf.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_fp16_slot, fx.page_fp16_slot.data(), fx.page_fp16_slot.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    if (!h_topk.empty()) {
        CUDA_CHECK(cudaMalloc(&d_topk, h_topk.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_topk, h_topk.data(), h_topk.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    auto launch = [&]() {
        int rc = es_nvfp4_paged_prefill_gqa_tc(
            d_q, d_k_nvfp4, d_k_sc, d_k_mean, d_v_nvfp4, d_v_sc,
            d_fp16_buf, d_fp16_slot, d_bt, d_out,
            rows, start_pos, kv_len, fx.max_seq_pages,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
            d_topk, topk_k, nullptr);
        if (rc != ES_OK) {
            std::fprintf(stderr, "es_nvfp4_paged_prefill_gqa_tc failed: rc=%d\n", rc);
            std::exit(1);
        }
    };

    // Poison output buffer with FP16 qNaN and verify landed before kernel launch.
    std::vector<uint16_t> h_poison(h_q.size(), 0x7E12u);
    std::vector<uint16_t> h_poison_rb(h_q.size(), 0u);
    CUDA_CHECK(cudaMemcpy(d_out, h_poison.data(), h_poison.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(h_poison_rb.data(), d_out, h_poison_rb.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    if (std::memcmp(h_poison.data(), h_poison_rb.data(), h_poison.size() * sizeof(uint16_t)) != 0) {
        std::fprintf(stderr, "FATAL: %s NaN poison failed to land\n", label);
        std::exit(1);
    }

    launch();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_out(h_q.size());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < h_out.size(); ++i) {
        if (!std::isfinite(f16_to_f32(h_out[i]))) {
            std::fprintf(stderr, "FAIL: %s output retained NaN/Inf at %zu\n", label, i);
            ++fail_count;
            break;
        }
    }

    ErrStats err_orig = compute_err_f16(h_out.data(), ref_orig.data(), h_out.size());
    ErrStats err_deq = compute_err_f16(h_out.data(), ref_deq.data(), h_out.size());

    // Sabotage / negative-control RED arm: negate queries and verify output diverges.
    std::vector<half> h_q_sab(h_q.size());
    for (size_t i = 0; i < h_q.size(); ++i) h_q_sab[i] = f32_to_f16(-f16_to_f32(h_q[i]));
    CUDA_CHECK(cudaMemcpy(d_q, h_q_sab.data(), h_q_sab.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_out, h_poison.data(), h_poison.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> h_out_sab(h_q.size());
    CUDA_CHECK(cudaMemcpy(h_out_sab.data(), d_out, h_out_sab.size() * sizeof(half), cudaMemcpyDeviceToHost));
    const bool sab_caught = (std::memcmp(h_out.data(), h_out_sab.data(), h_out.size() * sizeof(half)) != 0);
    if (!sab_caught) {
        std::fprintf(stderr, "FAIL: %s sabotage arm did not diverge\n", label);
        ++fail_count;
    }
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));

    CudaTimer timer;
    float us = timer.measure_us(launch, args.warmup, args.iters);

    const float orig_tol = (start_pos == 0) ? 1.5e-1f : 2e-2f;
    const bool pass = (err_orig.max_abs < orig_tol) && (err_deq.max_abs < 2e-3f) && sab_caught;
    double avg_kv = (topk_k > 0) ? (double)(topk_k * page_size) : (double)(start_pos + rows * 0.5);
    double flops = 4.0 * (double)rows * avg_kv * (double)num_q_heads * (double)head_dim;
    report_case(label, pass, err_deq.max_abs, err_deq.rel_l2, us, 0.0, flops, fail_count);
    std::printf("       vs_orig_fp32_max_err=%.3e (tol<%.1e)  vs_deq_fp16_max_err=%.3e (tol<2.0e-3)\n",
                err_orig.max_abs, orig_tol, err_deq.max_abs);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k_nvfp4));
    CUDA_CHECK(cudaFree(d_k_sc));
    CUDA_CHECK(cudaFree(d_k_mean));
    CUDA_CHECK(cudaFree(d_v_nvfp4));
    CUDA_CHECK(cudaFree(d_v_sc));
    CUDA_CHECK(cudaFree(d_bt));
    CUDA_CHECK(cudaFree(d_out));
    if (d_fp16_buf) CUDA_CHECK(cudaFree(d_fp16_buf));
    if (d_fp16_slot) CUDA_CHECK(cudaFree(d_fp16_slot));
    if (d_topk) CUDA_CHECK(cudaFree(d_topk));
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    int fail_count = 0;

    // 1. Dense multi-chunk prefill (start_pos=256, rows=128, G=8, hd=128, open-tail FP16 page)
    run_case("dense_chunk_sp256_r128_g8_hd128_tail",
             128, 256, 384, 16, 2, 128, 32, true, 0, args, 0x1001u, fail_count);

    // 2. Dense initial prefill (start_pos=0, odd rows=65, G=4, hd=256, page_size=16, pure NVFP4)
    run_case("dense_init_sp0_r65_g4_hd256_p16",
             65, 0, 65, 12, 3, 256, 16, false, 0, args, 0x2002u, fail_count);

    // 3. QSA-sparse multi-chunk prefill (start_pos=256, rows=64, G=8, hd=128, topk_k=4)
    run_case("sparse_chunk_sp256_r64_g8_hd128_k4",
             64, 256, 320, 16, 2, 128, 32, true, 4, args, 0x3003u, fail_count);

    // 4. QSA-sparse multi-chunk prefill (start_pos=128, rows=32, G=4, hd=256, topk_k=3)
    run_case("sparse_chunk_sp128_r32_g4_hd256_k3",
             32, 128, 160, 8, 2, 256, 32, false, 3, args, 0x4004u, fail_count);

    // 5. Invalid argument checks (no GPU launch expected)
    int rc_bad_gqa = es_nvfp4_paged_prefill_gqa_tc(
        (const void*)1, (const void*)1, (const void*)1, nullptr,
        (const void*)1, (const void*)1, nullptr, nullptr, (const int32_t*)1, (void*)1,
        16, 0, 16, 1, 16, 1, 128, 32, 0.1f, nullptr, 0, nullptr);
    int rc_bad_hd = es_nvfp4_paged_prefill_gqa_tc(
        (const void*)1, (const void*)1, (const void*)1, nullptr,
        (const void*)1, (const void*)1, nullptr, nullptr, (const int32_t*)1, (void*)1,
        16, 0, 16, 1, 8, 1, 120, 32, 0.1f, nullptr, 0, nullptr);
    int rc_zero_rows = es_nvfp4_paged_prefill_gqa_tc(
        (const void*)1, (const void*)1, (const void*)1, nullptr,
        (const void*)1, (const void*)1, nullptr, nullptr, (const int32_t*)1, (void*)1,
        0, 0, 16, 1, 8, 1, 128, 32, 0.1f, nullptr, 0, nullptr);
    bool arg_ok = (rc_bad_gqa == ES_ERR_INVALID_ARG) &&
                  (rc_bad_hd == ES_ERR_INVALID_ARG) &&
                  (rc_zero_rows == ES_OK);
    report_case("arg_validation", arg_ok, 0.0f, 0.0f, 0.0f, 0.0, 0.0, fail_count);

    if (fail_count != 0) {
        std::fprintf(stderr, "FAILED: %d case(s)\n", fail_count);
        return 1;
    }
    std::printf("ALL PASS\n");
    return 0;
}
