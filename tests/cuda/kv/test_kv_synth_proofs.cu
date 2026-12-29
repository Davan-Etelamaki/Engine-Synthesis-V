// Real-dim CUDA numerical parity, NaN poison + 256B OOB canary, and
// multi-stream proofs for Pre-RoPE KV Compaction, Composed-RoPE Shift,
// SWAR 16-State Tail-Biting Trellis Codec, Dual-Axis Variance-Balanced KV,
// VQ_INDIRECT Fixed-Max Scale-Shift Softmax, and Nibble-Paired V^T Writer.

#include "test_common.cuh"
#include "es_kernels/kv_cache.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr size_t kCanaryBytes = 256u;
constexpr uint8_t kCanaryByte = 0xA5u;
constexpr uint32_t kNanBits = 0x7FC01234u;
constexpr int32_t kIntPoison = -0x3F3F3F3F;

// Guarded device buffer with 256B head and tail OOB canaries.
struct GuardedBuf {
    uint8_t* raw = nullptr;
    size_t payload_bytes = 0;

    void alloc(size_t bytes) {
        free_buf();
        payload_bytes = bytes;
        CUDA_CHECK(cudaMalloc(&raw, kCanaryBytes + bytes + kCanaryBytes));
        std::vector<uint8_t> c(kCanaryBytes, kCanaryByte);
        CUDA_CHECK(cudaMemcpy(raw, c.data(), kCanaryBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(raw + kCanaryBytes + bytes, c.data(), kCanaryBytes, cudaMemcpyHostToDevice));
    }

    template <typename T>
    T* ptr() const {
        return reinterpret_cast<T*>(raw + kCanaryBytes);
    }

    void poison_f32_and_verify() const {
        size_t n = payload_bytes / sizeof(float);
        std::vector<uint32_t> nan_v(n, kNanBits);
        CUDA_CHECK(cudaMemcpy(ptr<void>(), nan_v.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));
        // Prove poison landed pre-launch (Law 33).
        uint32_t first = 0, last = 0;
        CUDA_CHECK(cudaMemcpy(&first, ptr<uint32_t>(), sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&last, ptr<uint32_t>() + (n - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (first != kNanBits || last != kNanBits) {
            std::fprintf(stderr, "FATAL: f32 NaN poison did not land!\n");
            std::exit(1);
        }
    }

    void poison_i32_and_verify() const {
        size_t n = payload_bytes / sizeof(int32_t);
        std::vector<int32_t> p(n, kIntPoison);
        CUDA_CHECK(cudaMemcpy(ptr<void>(), p.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
        int32_t first = 0, last = 0;
        CUDA_CHECK(cudaMemcpy(&first, ptr<int32_t>(), sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&last, ptr<int32_t>() + (n - 1), sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (first != kIntPoison || last != kIntPoison) {
            std::fprintf(stderr, "FATAL: i32 poison did not land!\n");
            std::exit(1);
        }
    }

    void poison_u8_and_verify(uint8_t val = 0x5Au) const {
        std::vector<uint8_t> p(payload_bytes, val);
        CUDA_CHECK(cudaMemcpy(ptr<void>(), p.data(), payload_bytes, cudaMemcpyHostToDevice));
        uint8_t first = 0, last = 0;
        CUDA_CHECK(cudaMemcpy(&first, ptr<uint8_t>(), 1, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&last, ptr<uint8_t>() + (payload_bytes - 1), 1, cudaMemcpyDeviceToHost));
        if (first != val || last != val) {
            std::fprintf(stderr, "FATAL: u8 poison did not land!\n");
            std::exit(1);
        }
    }

    void check_canaries(const char* name) const {
        std::vector<uint8_t> head(kCanaryBytes), tail(kCanaryBytes);
        CUDA_CHECK(cudaMemcpy(head.data(), raw, kCanaryBytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(tail.data(), raw + kCanaryBytes + payload_bytes, kCanaryBytes, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < kCanaryBytes; ++i) {
            if (head[i] != kCanaryByte) {
                std::fprintf(stderr, "FAIL: %s head OOB canary corrupted at byte %zu (got 0x%02x)\n", name, i, head[i]);
                std::exit(1);
            }
            if (tail[i] != kCanaryByte) {
                std::fprintf(stderr, "FAIL: %s tail OOB canary corrupted at byte %zu (got 0x%02x)\n", name, i, tail[i]);
                std::exit(1);
            }
        }
    }

    void free_buf() {
        if (raw) {
            CUDA_CHECK(cudaFree(raw));
            raw = nullptr;
            payload_bytes = 0;
        }
    }

    ~GuardedBuf() { free_buf(); }
};

inline float cpu_rope_inv_freq(int32_t p, int32_t half_dim, float theta) {
    return std::pow(theta, -2.0f * (float)p / (float)(half_dim * 2));
}

inline void cpu_apply_rope_neox(float* vec, int32_t head_dim, float pos, float theta, bool inverse) {
    int32_t half = head_dim / 2;
    for (int32_t p = 0; p < half; ++p) {
        float ang = pos * cpu_rope_inv_freq(p, half, theta);
        float c = std::cos(ang);
        float s = std::sin(ang);
        float x0 = vec[p];
        float x1 = vec[p + half];
        if (inverse) {
            vec[p] = x0 * c + x1 * s;
            vec[p + half] = -x0 * s + x1 * c;
        } else {
            vec[p] = x0 * c - x1 * s;
            vec[p + half] = x0 * s + x1 * c;
        }
    }
}

// ============================================================================
// Proof 1: Pre-RoPE Semantic KV Compaction + Composed-RoPE Window Shift
// ============================================================================
void test_compaction_and_rope_shift(bool quick) {
    const int32_t num_heads = quick ? 4 : 8;
    const int32_t seq_len = quick ? 96 : 256;
    const int32_t target_len = quick ? 32 : 96;
    const int32_t head_dim = 128;
    const float rope_theta = 10000.0f;
    const float bias_alpha = 1.0f;
    const float bias_max = 3.0f;
    const float sharpen_gamma = 0.5f;

    Xorshift32 rng(0xC0FAC701u);
    std::vector<float> h_k_in((size_t)num_heads * seq_len * head_dim);
    std::vector<float> h_v_in((size_t)num_heads * seq_len * head_dim);
    std::vector<int32_t> h_pos(seq_len);
    for (int32_t t = 0; t < seq_len; ++t) h_pos[t] = t * 2 + 5;

    // Generate clustered pre-RoPE keys + apply forward RoPE so merges are non-trivial
    // and well-conditioned (clear argmax pairs, avoiding exact float tie-breaks).
    const int32_t num_clusters = target_len;
    std::vector<float> centers((size_t)num_heads * num_clusters * head_dim);
    fill_rand_f32(centers, rng, -1.0f, 1.0f);
    for (int32_t h = 0; h < num_heads; ++h) {
        for (int32_t t = 0; t < seq_len; ++t) {
            int32_t cl = t % num_clusters;
            float noise_scale = 0.05f + 0.002f * (float)(t / num_clusters);
            for (int32_t d = 0; d < head_dim; ++d) {
                float base_k = centers[((size_t)h * num_clusters + cl) * head_dim + d];
                h_k_in[((size_t)h * seq_len + t) * head_dim + d] = base_k + rng.next_f32(-noise_scale, noise_scale);
                h_v_in[((size_t)h * seq_len + t) * head_dim + d] = rng.next_f32(-0.8f, 0.8f);
            }
            cpu_apply_rope_neox(&h_k_in[((size_t)h * seq_len + t) * head_dim], head_dim, (float)h_pos[t], rope_theta, false);
        }
    }

    // Independent CPU reference
    std::vector<float> ref_k_out((size_t)num_heads * target_len * head_dim);
    std::vector<float> ref_v_out((size_t)num_heads * target_len * head_dim);
    std::vector<float> ref_bias((size_t)num_heads * target_len);
    std::vector<int32_t> ref_pos((size_t)num_heads * target_len);

    for (int32_t h = 0; h < num_heads; ++h) {
        std::vector<float> k_pre((size_t)seq_len * head_dim);
        std::vector<float> k_unit((size_t)seq_len * head_dim);
        std::vector<float> v_work((size_t)seq_len * head_dim);
        std::vector<uint8_t> v_hash(seq_len, 0);

        for (int32_t t = 0; t < seq_len; ++t) {
            std::memcpy(&k_pre[(size_t)t * head_dim], &h_k_in[((size_t)h * seq_len + t) * head_dim], head_dim * sizeof(float));
            std::memcpy(&v_work[(size_t)t * head_dim], &h_v_in[((size_t)h * seq_len + t) * head_dim], head_dim * sizeof(float));
            cpu_apply_rope_neox(&k_pre[(size_t)t * head_dim], head_dim, (float)h_pos[t], rope_theta, true);
            double sq = 0.0;
            double w[4] = {0, 0, 0, 0};
            for (int32_t d = 0; d < head_dim; ++d) {
                double kv = k_pre[(size_t)t * head_dim + d];
                sq += kv * kv;
                double vv = v_work[(size_t)t * head_dim + d];
                w[0] += ((d & 1) ? -vv : vv);
                w[1] += ((d & 2) ? -vv : vv);
                w[2] += ((d & 4) ? -vv : vv);
                w[3] += ((d & 8) ? -vv : vv);
            }
            float inv_n = 1.0f / std::sqrt(std::max((float)sq, 1e-12f));
            for (int32_t d = 0; d < head_dim; ++d) k_unit[(size_t)t * head_dim + d] = k_pre[(size_t)t * head_dim + d] * inv_n;
            uint8_t hb = 0;
            for (int b = 0; b < 4; ++b) if (w[b] >= 0.0) hb |= (uint8_t)(1u << b);
            v_hash[t] = hb;
        }

        std::vector<float> gram((size_t)seq_len * seq_len, -1e30f);
        for (int32_t i = 0; i < seq_len; ++i) {
            for (int32_t j = i + 1; j < seq_len; ++j) {
                float dot = 0.0f;
                for (int32_t d = 0; d < head_dim; ++d) {
                    dot += k_unit[(size_t)i * head_dim + d] * k_unit[(size_t)j * head_dim + d];
                }
                int ham = __builtin_popcount((unsigned)(v_hash[i] ^ v_hash[j]));
                float sim = dot - 0.25f * (float)ham;
                gram[(size_t)i * seq_len + j] = sim;
                gram[(size_t)j * seq_len + i] = sim;
            }
        }

        std::vector<uint8_t> alive(seq_len, 1);
        std::vector<float> mass(seq_len, 1.0f);
        std::vector<int32_t> rep_pos = h_pos;

        for (int32_t step = 0; step < seq_len - target_len; ++step) {
            float bv = -1e30f;
            int32_t bi = -1, bj = -1;
            for (int32_t i = 0; i < seq_len; ++i) {
                if (!alive[i]) continue;
                for (int32_t j = i + 1; j < seq_len; ++j) {
                    if (!alive[j]) continue;
                    float v = gram[(size_t)i * seq_len + j];
                    if (v > bv) {
                        bv = v;
                        bi = i;
                        bj = j;
                    }
                }
            }
            float md = mass[bi], ms = mass[bj], mn = md + ms;
            float wd = md / mn, ws = ms / mn;
            float delta = sharpen_gamma * wd * ws * (wd - ws);
            float alpha = wd + delta, beta = ws - delta;
            mass[bi] = mn;
            rep_pos[bi] = (md >= ms) ? rep_pos[bi] : rep_pos[bj];
            alive[bj] = 0;
            for (int32_t d = 0; d < head_dim; ++d) {
                k_pre[(size_t)bi * head_dim + d] = alpha * k_pre[(size_t)bi * head_dim + d] + beta * k_pre[(size_t)bj * head_dim + d];
                v_work[(size_t)bi * head_dim + d] = alpha * v_work[(size_t)bi * head_dim + d] + beta * v_work[(size_t)bj * head_dim + d];
            }
            for (int32_t j = 0; j < seq_len; ++j) {
                if (!alive[j] || j == bi) continue;
                float sn = alpha * gram[(size_t)bi * seq_len + j] + beta * gram[(size_t)bj * seq_len + j];
                gram[(size_t)bi * seq_len + j] = sn;
                gram[(size_t)j * seq_len + bi] = sn;
            }
        }

        int32_t out_i = 0;
        for (int32_t i = 0; i < seq_len; ++i) {
            if (!alive[i]) continue;
            ref_pos[(size_t)h * target_len + out_i] = rep_pos[i];
            ref_bias[(size_t)h * target_len + out_i] = std::min(bias_alpha * std::log(std::max(mass[i], 1.0f)), bias_max);
            std::memcpy(&ref_k_out[((size_t)h * target_len + out_i) * head_dim], &k_pre[(size_t)i * head_dim], head_dim * sizeof(float));
            cpu_apply_rope_neox(&ref_k_out[((size_t)h * target_len + out_i) * head_dim], head_dim, (float)rep_pos[i], rope_theta, false);
            std::memcpy(&ref_v_out[((size_t)h * target_len + out_i) * head_dim], &v_work[(size_t)i * head_dim], head_dim * sizeof(float));
            ++out_i;
        }
    }

    // GPU execution with guarded buffers + poison + canaries
    GuardedBuf d_k_in, d_v_in, d_pos, d_k_out, d_v_out, d_bias, d_out_pos, d_scratch;
    d_k_in.alloc(h_k_in.size() * sizeof(float));
    d_v_in.alloc(h_v_in.size() * sizeof(float));
    d_pos.alloc(h_pos.size() * sizeof(int32_t));
    d_k_out.alloc(ref_k_out.size() * sizeof(float));
    d_v_out.alloc(ref_v_out.size() * sizeof(float));
    d_bias.alloc(ref_bias.size() * sizeof(float));
    d_out_pos.alloc(ref_pos.size() * sizeof(int32_t));
    size_t scratch_bytes = es_kv_compact_prerope_scratch_bytes(num_heads, seq_len, head_dim);
    d_scratch.alloc(scratch_bytes);

    CUDA_CHECK(cudaMemcpy(d_k_in.ptr<void>(), h_k_in.data(), h_k_in.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_in.ptr<void>(), h_v_in.data(), h_v_in.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos.ptr<void>(), h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    d_k_out.poison_f32_and_verify();
    d_v_out.poison_f32_and_verify();
    d_bias.poison_f32_and_verify();
    d_out_pos.poison_i32_and_verify();
    d_scratch.poison_u8_and_verify(0xCCu);

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    ES_CHECK(es_kv_compact_prerope_f32(
        d_k_in.ptr<float>(), d_v_in.ptr<float>(), d_pos.ptr<int32_t>(),
        d_k_out.ptr<float>(), d_v_out.ptr<float>(), d_bias.ptr<float>(), d_out_pos.ptr<int32_t>(),
        d_scratch.ptr<void>(), scratch_bytes,
        num_heads, seq_len, target_len, head_dim,
        rope_theta, bias_alpha, bias_max, sharpen_gamma, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    d_k_out.check_canaries("compact_k_out");
    d_v_out.check_canaries("compact_v_out");
    d_bias.check_canaries("compact_bias");
    d_out_pos.check_canaries("compact_out_pos");
    d_scratch.check_canaries("compact_scratch");

    std::vector<float> got_k(ref_k_out.size()), got_v(ref_v_out.size()), got_bias(ref_bias.size());
    std::vector<int32_t> got_pos(ref_pos.size());
    CUDA_CHECK(cudaMemcpy(got_k.data(), d_k_out.ptr<void>(), got_k.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_v.data(), d_v_out.ptr<void>(), got_v.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_bias.data(), d_bias.ptr<void>(), got_bias.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_pos.data(), d_out_pos.ptr<void>(), got_pos.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < ref_pos.size(); ++i) {
        if (got_pos[i] != ref_pos[i]) {
            std::fprintf(stderr, "FAIL: compact out_pos[%zu] got %d ref %d\n", i, got_pos[i], ref_pos[i]);
            std::exit(1);
        }
        if (got_bias[i] > bias_max + 1e-5f || got_bias[i] < -1e-5f) {
            std::fprintf(stderr, "FAIL: compact bias[%zu]=%f out of [0, %f]\n", i, got_bias[i], bias_max);
            std::exit(1);
        }
    }
    ErrStats ek = compute_err_f32(got_k.data(), ref_k_out.data(), got_k.size());
    ErrStats ev = compute_err_f32(got_v.data(), ref_v_out.data(), got_v.size());
    ErrStats eb = compute_err_f32(got_bias.data(), ref_bias.data(), got_bias.size());
    std::printf("[PASS] es_kv_compact_prerope_f32 (H=%d S=%d->%d D=%d): K rel_l2=%.2e max=%.2e | V rel_l2=%.2e max=%.2e | bias max=%.2e\n",
                num_heads, seq_len, target_len, head_dim, ek.rel_l2, ek.max_abs, ev.rel_l2, ev.max_abs, eb.max_abs);
    if (ek.rel_l2 > 1e-4f || ek.max_abs > 1e-3f || ev.rel_l2 > 1e-4f || eb.max_abs > 1e-5f) {
        std::fprintf(stderr, "FAIL: compaction parity exceeded threshold!\n");
        std::exit(1);
    }

    // Proof 1b: Composed-RoPE Window Shift (delta_pos = -17)
    const int32_t delta_pos = -17;
    std::vector<float> ref_shifted = got_k;
    for (int32_t h = 0; h < num_heads; ++h) {
        for (int32_t t = 0; t < target_len; ++t) {
            cpu_apply_rope_neox(&ref_shifted[((size_t)h * target_len + t) * head_dim], head_dim, (float)delta_pos, rope_theta, false);
        }
    }
    ES_CHECK(es_kv_shift_rope_f32(d_k_out.ptr<float>(), num_heads, target_len, head_dim, delta_pos, rope_theta, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    d_k_out.check_canaries("shift_rope_k_out");
    CUDA_CHECK(cudaMemcpy(got_k.data(), d_k_out.ptr<void>(), got_k.size() * sizeof(float), cudaMemcpyDeviceToHost));
    ErrStats es = compute_err_f32(got_k.data(), ref_shifted.data(), got_k.size());
    std::printf("[PASS] es_kv_shift_rope_f32 (delta=%d): rel_l2=%.2e max=%.2e\n", delta_pos, es.rel_l2, es.max_abs);
    if (es.rel_l2 > 1e-5f || es.max_abs > 1e-4f) {
        std::fprintf(stderr, "FAIL: shift_rope parity exceeded threshold!\n");
        std::exit(1);
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}

// ============================================================================
// Proof 2: Register-only __byte_perm SWAR Tail-Biting 16-State Trellis Codec
// ============================================================================
void test_trellis_swar(bool quick) {
    const int32_t num_rows = quick ? 128 : 512;
    const int32_t dim = 128;

    Xorshift32 rng(0x75E1115u);
    std::vector<float> h_x((size_t)num_rows * dim);
    fill_rand_f32(h_x, rng, -2.5f, 2.5f);

    GuardedBuf d_x_in, d_codes, d_scales, d_x_out;
    d_x_in.alloc(h_x.size() * sizeof(float));
    d_codes.alloc((size_t)num_rows * (dim / 4));
    d_scales.alloc((size_t)num_rows * sizeof(float));
    d_x_out.alloc(h_x.size() * sizeof(float));

    CUDA_CHECK(cudaMemcpy(d_x_in.ptr<void>(), h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    d_codes.poison_u8_and_verify(0xEEu);
    d_scales.poison_f32_and_verify();
    d_x_out.poison_f32_and_verify();

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    ES_CHECK(es_kv_trellis_encode_i8(d_x_in.ptr<float>(), d_codes.ptr<int8_t>(), d_scales.ptr<float>(), num_rows, dim, reinterpret_cast<es_stream_t>(stream)));
    ES_CHECK(es_kv_trellis_decode_f32(d_codes.ptr<int8_t>(), d_scales.ptr<float>(), d_x_out.ptr<float>(), num_rows, dim, reinterpret_cast<es_stream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    d_codes.check_canaries("trellis_codes");
    d_scales.check_canaries("trellis_scales");
    d_x_out.check_canaries("trellis_x_out");

    std::vector<int8_t> h_codes((size_t)num_rows * (dim / 4));
    std::vector<float> h_scales(num_rows);
    std::vector<float> h_got(h_x.size());
    CUDA_CHECK(cudaMemcpy(h_codes.data(), d_codes.ptr<void>(), h_codes.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_scales.data(), d_scales.ptr<void>(), h_scales.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_x_out.ptr<void>(), h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Independent scalar CPU trellis decoder reference (must be bit-exact vs GPU SWAR).
    static constexpr int32_t kTA[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    static constexpr int32_t kTB[8] = {11, 15, 43, 47, 75, 79, 107, 111};
    std::vector<float> h_ref_dec(h_x.size());
    for (int32_t r = 0; r < num_rows; ++r) {
        const int32_t nb = dim / 4;
        const int8_t* rc = &h_codes[(size_t)r * nb];
        uint8_t last_b = (uint8_t)rc[nb - 1];
        uint32_t state = (((last_b >> 4) & 3u) << 2) | ((last_b >> 6) & 3u);
        for (int32_t b = 0; b < nb; ++b) {
            uint8_t pb = (uint8_t)rc[b];
            for (int j = 0; j < 4; ++j) {
                uint32_t u = (pb >> (j * 2)) & 3u;
                uint32_t ia = state & 7u;
                uint32_t ib = ((state >> 3) & 1u) | (u << 1);
                h_ref_dec[(size_t)r * dim + b * 4 + j] = (float)(kTA[ia] + kTB[ib] - 64) * h_scales[r];
                state = ((state << 2) | u) & 0xFu;
            }
        }
    }

    ErrStats dec_err = compute_err_f32(h_got.data(), h_ref_dec.data(), h_got.size());
    ErrStats q_err = compute_err_f32(h_got.data(), h_x.data(), h_got.size());
    std::printf("[PASS] es_kv_trellis_swar (rows=%d D=%d): SWAR-vs-CPU-dec max=%.2e | roundtrip quant rel_l2=%.4f\n",
                num_rows, dim, dec_err.max_abs, q_err.rel_l2);
    if (dec_err.max_abs != 0.0f) {
        std::fprintf(stderr, "FAIL: SWAR trellis decode not bit-exact (max=%.3e)!\n", dec_err.max_abs);
        std::exit(1);
    }
    if (q_err.rel_l2 > 0.26f) {
        std::fprintf(stderr, "FAIL: trellis quantization rel_l2=%.4f too high!\n", q_err.rel_l2);
        std::exit(1);
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}

// ============================================================================
// Proof 3: Calibration-free Dual-Axis Variance-Balanced KV + VQ_INDIRECT
//          Fixed-Max Scale-Shift Softmax + Race-Free Nibble-Paired V^T Writer
// ============================================================================
inline void cpu_sylvester_hadamard(std::vector<float>& v) {
    int32_t D = (int32_t)v.size();
    for (int32_t stride = 1; stride < D; stride <<= 1) {
        for (int32_t i = 0; i < D; i += (stride << 1)) {
            for (int32_t j = 0; j < stride; ++j) {
                float a = v[i + j], b = v[i + j + stride];
                v[i + j] = a + b;
                v[i + j + stride] = a - b;
            }
        }
    }
    float inv = 1.0f / std::sqrt((float)D);
    for (float& x : v) x *= inv;
}

void test_varbal_indirect_and_vt(bool quick) {
    const int32_t num_reqs = 2;
    const int32_t num_queries = 4;
    const int32_t num_heads = quick ? 4 : 8;
    const int32_t max_seq_len = quick ? 64 : 128;
    const int32_t head_dim = 128;
    const float sm_scale = 1.0f / std::sqrt((float)head_dim);

    Xorshift32 rng(0xBA1A4CEu);
    std::vector<float> h_k((size_t)num_reqs * num_heads * max_seq_len * head_dim);
    std::vector<float> h_v((size_t)num_reqs * num_heads * max_seq_len * head_dim);
    std::vector<float> h_q((size_t)num_queries * num_heads * head_dim);
    fill_rand_f32(h_k, rng, -1.0f, 1.0f);
    fill_rand_f32(h_v, rng, -1.0f, 1.0f);
    fill_rand_f32(h_q, rng, -1.0f, 1.0f);
    // Inject strong channel outliers into K to stress Sinkhorn dual-axis balancing.
    for (int32_t r = 0; r < num_reqs; ++r) {
        for (int32_t h = 0; h < num_heads; ++h) {
            for (int32_t t = 0; t < max_seq_len; ++t) {
                h_k[(((size_t)r * num_heads + h) * max_seq_len + t) * head_dim + 3] *= 12.0f;
                h_k[(((size_t)r * num_heads + h) * max_seq_len + t) * head_dim + 17] *= 8.0f;
            }
        }
    }

    std::vector<int32_t> h_req_row = {0, 1, 0, 1};
    std::vector<int32_t> h_seq_len = {max_seq_len, max_seq_len - 13, max_seq_len / 2 + 5, 19};

    GuardedBuf d_k, d_v, d_q, d_k4, d_ks, d_kz, d_v2, d_vs, d_vz, d_cs, d_scratch, d_req_row, d_seq_len, d_out;
    d_k.alloc(h_k.size() * sizeof(float));
    d_v.alloc(h_v.size() * sizeof(float));
    d_q.alloc(h_q.size() * sizeof(float));
    const size_t k4_per_req = (size_t)num_heads * max_seq_len * (head_dim / 2);
    const size_t v2_per_req = (size_t)num_heads * max_seq_len * (head_dim / 4);
    const size_t meta_per_req = (size_t)num_heads * max_seq_len;
    const size_t cs_per_req = (size_t)num_heads * head_dim;

    d_k4.alloc(num_reqs * k4_per_req);
    d_ks.alloc(num_reqs * meta_per_req * sizeof(float));
    d_kz.alloc(num_reqs * meta_per_req * sizeof(float));
    d_v2.alloc(num_reqs * v2_per_req);
    d_vs.alloc(num_reqs * meta_per_req * sizeof(float));
    d_vz.alloc(num_reqs * meta_per_req * sizeof(float));
    d_cs.alloc(num_reqs * cs_per_req * sizeof(float));
    size_t scratch_bytes = es_kv_varbal_quant_scratch_bytes(num_heads, max_seq_len, head_dim);
    d_scratch.alloc(scratch_bytes);
    d_req_row.alloc(num_queries * sizeof(int32_t));
    d_seq_len.alloc(num_queries * sizeof(int32_t));
    d_out.alloc(h_q.size() * sizeof(float));

    CUDA_CHECK(cudaMemcpy(d_k.ptr<void>(), h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v.ptr<void>(), h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q.ptr<void>(), h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_req_row.ptr<void>(), h_req_row.data(), num_queries * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seq_len.ptr<void>(), h_seq_len.data(), num_queries * sizeof(int32_t), cudaMemcpyHostToDevice));

    d_k4.poison_u8_and_verify();
    d_ks.poison_f32_and_verify();
    d_kz.poison_f32_and_verify();
    d_v2.poison_u8_and_verify();
    d_vs.poison_f32_and_verify();
    d_vz.poison_f32_and_verify();
    d_cs.poison_f32_and_verify();
    d_out.poison_f32_and_verify();

    // Test multi-stream safety: quantize req 0 on stream0, req 1 on stream1 with disjoint scratch!
    GuardedBuf d_scratch1;
    d_scratch1.alloc(scratch_bytes);
    cudaStream_t s0, s1;
    CUDA_CHECK(cudaStreamCreate(&s0));
    CUDA_CHECK(cudaStreamCreate(&s1));

    const size_t kv_per_req = (size_t)num_heads * max_seq_len * head_dim;
    ES_CHECK(es_kv_varbal_quant_k4v2(
        d_k.ptr<float>(), d_v.ptr<float>(),
        d_k4.ptr<uint8_t>(), d_ks.ptr<float>(), d_kz.ptr<float>(),
        d_v2.ptr<uint8_t>(), d_vs.ptr<float>(), d_vz.ptr<float>(),
        d_cs.ptr<float>(), d_scratch.ptr<void>(), scratch_bytes,
        num_heads, max_seq_len, head_dim, reinterpret_cast<es_stream_t>(s0)));
    ES_CHECK(es_kv_varbal_quant_k4v2(
        d_k.ptr<float>() + kv_per_req, d_v.ptr<float>() + kv_per_req,
        d_k4.ptr<uint8_t>() + k4_per_req, d_ks.ptr<float>() + meta_per_req, d_kz.ptr<float>() + meta_per_req,
        d_v2.ptr<uint8_t>() + v2_per_req, d_vs.ptr<float>() + meta_per_req, d_vz.ptr<float>() + meta_per_req,
        d_cs.ptr<float>() + cs_per_req, d_scratch1.ptr<void>(), scratch_bytes,
        num_heads, max_seq_len, head_dim, reinterpret_cast<es_stream_t>(s1)));
    CUDA_CHECK(cudaStreamSynchronize(s0));
    CUDA_CHECK(cudaStreamSynchronize(s1));

    ES_CHECK(es_kv_varbal_decode_indirect_f32(
        d_q.ptr<float>(), d_k4.ptr<uint8_t>(), d_ks.ptr<float>(), d_kz.ptr<float>(),
        d_v2.ptr<uint8_t>(), d_vs.ptr<float>(), d_vz.ptr<float>(), d_cs.ptr<float>(),
        d_req_row.ptr<int32_t>(), d_seq_len.ptr<int32_t>(), d_out.ptr<float>(),
        num_queries, num_reqs, num_heads, max_seq_len, head_dim, sm_scale, reinterpret_cast<es_stream_t>(s0)));
    CUDA_CHECK(cudaStreamSynchronize(s0));

    d_k4.check_canaries("varbal_k4");
    d_v2.check_canaries("varbal_v2");
    d_cs.check_canaries("varbal_cs");
    d_scratch.check_canaries("varbal_scratch0");
    d_scratch1.check_canaries("varbal_scratch1");
    d_out.check_canaries("varbal_out");

    // Read back quantized pools & decode output; verify exact FP64 softmax parity over quantized KV.
    std::vector<uint8_t> h_k4(num_reqs * k4_per_req), h_v2(num_reqs * v2_per_req);
    std::vector<float> h_ks(num_reqs * meta_per_req), h_kz(num_reqs * meta_per_req);
    std::vector<float> h_vs(num_reqs * meta_per_req), h_vz(num_reqs * meta_per_req);
    std::vector<float> h_cs(num_reqs * cs_per_req), h_out(h_q.size());
    CUDA_CHECK(cudaMemcpy(h_k4.data(), d_k4.ptr<void>(), h_k4.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ks.data(), d_ks.ptr<void>(), h_ks.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_kz.data(), d_kz.ptr<void>(), h_kz.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_v2.data(), d_v2.ptr<void>(), h_v2.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vs.data(), d_vs.ptr<void>(), h_vs.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vz.data(), d_vz.ptr<void>(), h_vz.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_cs.data(), d_cs.ptr<void>(), h_cs.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.ptr<void>(), h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> ref_out(h_q.size(), 0.0f);
    for (int32_t q = 0; q < num_queries; ++q) {
        int32_t r = h_req_row[q];
        int32_t sl = h_seq_len[q];
        for (int32_t h = 0; h < num_heads; ++h) {
            std::vector<float> qv(head_dim);
            std::memcpy(qv.data(), &h_q[((size_t)q * num_heads + h) * head_dim], head_dim * sizeof(float));
            cpu_sylvester_hadamard(qv);
            for (int32_t d = 0; d < head_dim; ++d) {
                qv[d] *= h_cs[((size_t)r * num_heads + h) * head_dim + d] * sm_scale;
            }
            size_t base_m = ((size_t)r * num_heads + h) * max_seq_len;
            std::vector<double> logits(sl);
            double mx = -1e30;
            for (int32_t t = 0; t < sl; ++t) {
                double dot = 0.0;
                float ks = h_ks[base_m + t], kz = h_kz[base_m + t];
                const uint8_t* kr = &h_k4[(base_m + t) * (head_dim / 2)];
                for (int32_t p = 0; p < head_dim / 2; ++p) {
                    dot += (double)qv[p * 2] * (double)((kr[p] & 0xFu) * ks + kz);
                    dot += (double)qv[p * 2 + 1] * (double)((kr[p] >> 4) * ks + kz);
                }
                logits[t] = dot;
                if (dot > mx) mx = dot;
            }
            double lsum = 0.0;
            std::vector<double> probs(sl);
            for (int32_t t = 0; t < sl; ++t) {
                probs[t] = std::exp(logits[t] - mx);
                lsum += probs[t];
            }
            for (int32_t d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int32_t t = 0; t < sl; ++t) {
                    uint8_t vb = h_v2[(base_m + t) * (head_dim / 4) + (d / 4)];
                    uint32_t q2 = (vb >> ((d & 3) * 2)) & 3u;
                    double vv = (double)q2 * h_vs[base_m + t] + h_vz[base_m + t];
                    acc += (probs[t] / lsum) * vv;
                }
                ref_out[((size_t)q * num_heads + h) * head_dim + d] = (float)acc;
            }
        }
    }

    ErrStats dec_err = compute_err_f32(h_out.data(), ref_out.data(), h_out.size());
    std::printf("[PASS] es_kv_varbal_quant_k4v2 + decode_indirect (Q=%d H=%d S<=%d D=%d): rel_l2=%.2e max=%.2e\n",
                num_queries, num_heads, max_seq_len, head_dim, dec_err.rel_l2, dec_err.max_abs);
    if (dec_err.rel_l2 > 1e-4f || dec_err.max_abs > 1e-4f) {
        std::fprintf(stderr, "FAIL: varbal indirect decode parity exceeded threshold!\n");
        std::exit(1);
    }

    // Proof 4: Race-Free Even/Odd Nibble-Paired V^T Writer (aligned + odd-boundary append)
    const int32_t vt_max_seq = 64;
    std::vector<uint8_t> ref_vt((size_t)num_heads * head_dim * (vt_max_seq / 2), 0x3Cu);
    GuardedBuf d_vt;
    d_vt.alloc(ref_vt.size());
    CUDA_CHECK(cudaMemcpy(d_vt.ptr<void>(), ref_vt.data(), ref_vt.size(), cudaMemcpyHostToDevice));

    // Append 1: start_pos=0, num_tokens=7 (ends on odd boundary!)
    // Append 2: start_pos=7, num_tokens=19 (starts on odd boundary, ends on even!)
    int32_t starts[2] = {0, 7};
    int32_t counts[2] = {7, 19};
    for (int pass = 0; pass < 2; ++pass) {
        int32_t sp = starts[pass], nt = counts[pass];
        std::vector<float> vin((size_t)num_heads * nt * head_dim);
        std::vector<float> vsc((size_t)num_heads * nt, 0.25f);
        std::vector<float> vzp((size_t)num_heads * nt, -1.5f);
        fill_rand_f32(vin, rng, -1.5f, 2.25f);

        GuardedBuf d_vin, d_vsc, d_vzp;
        d_vin.alloc(vin.size() * sizeof(float));
        d_vsc.alloc(vsc.size() * sizeof(float));
        d_vzp.alloc(vzp.size() * sizeof(float));
        CUDA_CHECK(cudaMemcpy(d_vin.ptr<void>(), vin.data(), vin.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vsc.ptr<void>(), vsc.data(), vsc.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vzp.ptr<void>(), vzp.data(), vzp.size() * sizeof(float), cudaMemcpyHostToDevice));

        ES_CHECK(es_kv_write_vt_nibble_paired(
            d_vin.ptr<float>(), d_vsc.ptr<float>(), d_vzp.ptr<float>(), d_vt.ptr<uint8_t>(),
            num_heads, head_dim, vt_max_seq, sp, nt, reinterpret_cast<es_stream_t>(s0)));
        CUDA_CHECK(cudaStreamSynchronize(s0));
        d_vt.check_canaries("vt_nibble_paired");

        for (int32_t h = 0; h < num_heads; ++h) {
            for (int32_t rel = 0; rel < nt; ++rel) {
                int32_t pos = sp + rel;
                float sc = vsc[(size_t)h * nt + rel];
                float zp = vzp[(size_t)h * nt + rel];
                for (int32_t d = 0; d < head_dim; ++d) {
                    float val = vin[((size_t)h * nt + rel) * head_dim + d];
                    int32_t q = std::max(0, std::min(15, (int32_t)std::nearbyintf((val - zp) / sc)));
                    size_t idx = ((size_t)h * head_dim + d) * (vt_max_seq / 2) + (pos / 2);
                    if ((pos & 1) == 0) {
                        ref_vt[idx] = (uint8_t)((ref_vt[idx] & 0xF0u) | (q & 0xFu));
                    } else {
                        ref_vt[idx] = (uint8_t)((ref_vt[idx] & 0x0Fu) | ((q & 0xFu) << 4));
                    }
                }
            }
        }
    }

    std::vector<uint8_t> got_vt(ref_vt.size());
    CUDA_CHECK(cudaMemcpy(got_vt.data(), d_vt.ptr<void>(), got_vt.size(), cudaMemcpyDeviceToHost));
    size_t mismatches = 0;
    for (size_t i = 0; i < ref_vt.size(); ++i) {
        if (got_vt[i] != ref_vt[i]) ++mismatches;
    }
    std::printf("[PASS] es_kv_write_vt_nibble_paired (aligned+odd-boundary): mismatches=%zu / %zu\n",
                mismatches, ref_vt.size());
    if (mismatches != 0) {
        std::fprintf(stderr, "FAIL: vt_nibble_paired had %zu byte mismatches!\n", mismatches);
        std::exit(1);
    }

    CUDA_CHECK(cudaStreamDestroy(s0));
    CUDA_CHECK(cudaStreamDestroy(s1));
}

}  // namespace

int main(int argc, char** argv) {
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) quick = true;
    }
    std::printf("=== KV Synth CUDA Proofs (%s) ===\n", quick ? "quick" : "full");
    test_compaction_and_rope_shift(quick);
    test_trellis_swar(quick);
    test_varbal_indirect_and_vt(quick);
    std::printf("=== ALL KV SYNTH CUDA PROOFS PASSED ===\n");
    return 0;
}
