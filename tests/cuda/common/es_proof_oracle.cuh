#pragma once
// Shared CUDA proof oracle helpers (A2-K9):
//   - Dtype-aware full-padded-span output poisoning (NaN / INT_MIN / UINT_MAX / 0x01 bool).
//   - Chunked comparison with allow_negative_inf, all-zero collapse guard, max_error_cap.
//   - First-byte bitwise mismatch reporter.
//   - Deterministic SHA-256 golden spec-tile digest helper (no external deps).
//   - 256 MB L2 cache flush helper for cold-start kernel timing proofs.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace es_proof {

inline void poison_output_f32(std::vector<float>& buf) {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = qnan;
}

inline void poison_output_f16(std::vector<half>& buf) {
    const half qnan = __ushort_as_half(0x7E00u);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = qnan;
}

inline void poison_output_bf16(std::vector<__nv_bfloat16>& buf) {
    const __nv_bfloat16 qnan = __ushort_as_bfloat16(0x7FC0u);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = qnan;
}

inline void poison_output_i32(std::vector<int32_t>& buf) {
    const int32_t v = std::numeric_limits<int32_t>::min();
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = v;
}

inline void poison_output_u32(std::vector<uint32_t>& buf) {
    const uint32_t v = std::numeric_limits<uint32_t>::max();
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = v;
}

inline void poison_output_bool(std::vector<uint8_t>& buf) {
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = 0xA5u;
}

struct CompareReport {
    bool ok = false;
    bool all_zero_collapse = false;
    double max_abs = 0.0;
    size_t first_bad_idx = 0;
    size_t first_bad_byte = 0;
    uint8_t got_byte = 0;
    uint8_t ref_byte = 0;
};

inline bool first_byte_mismatch(
    const void* got,
    const void* ref,
    size_t n_bytes,
    size_t* out_byte_off,
    uint8_t* out_got,
    uint8_t* out_ref)
{
    const uint8_t* g = static_cast<const uint8_t*>(got);
    const uint8_t* r = static_cast<const uint8_t*>(ref);
    for (size_t i = 0; i < n_bytes; ++i) {
        if (g[i] != r[i]) {
            if (out_byte_off) *out_byte_off = i;
            if (out_got) *out_got = g[i];
            if (out_ref) *out_ref = r[i];
            return true;
        }
    }
    return false;
}

inline CompareReport compare_f32_chunked(
    const float* got,
    const float* ref,
    size_t n,
    double max_error_cap,
    bool allow_negative_inf,
    bool reject_all_zero_collapse)
{
    CompareReport rep{};
    if (!got || !ref || n == 0 || !std::isfinite(max_error_cap) || max_error_cap < 0.0) {
        return rep;
    }
    bool got_any_nz = false;
    bool ref_any_nz = false;
    bool failed = false;
    constexpr size_t kChunk = 4096u;
    for (size_t base = 0; base < n; base += kChunk) {
        const size_t end = (base + kChunk < n) ? (base + kChunk) : n;
        for (size_t i = base; i < end; ++i) {
            const float gv = got[i];
            const float rv = ref[i];
            if (gv != 0.0f) got_any_nz = true;
            if (rv != 0.0f) ref_any_nz = true;
            if (allow_negative_inf && std::isinf(gv) && gv < 0.0f && std::isinf(rv) && rv < 0.0f) {
                continue;
            }
            if (!std::isfinite(gv) || !std::isfinite(rv)) {
                if (!failed) {
                    failed = true;
                    rep.first_bad_idx = i;
                }
                rep.max_abs = INFINITY;
                continue;
            }
            const double diff = std::fabs(static_cast<double>(gv) - static_cast<double>(rv));
            if (diff > rep.max_abs) rep.max_abs = diff;
            if (diff > max_error_cap && !failed) {
                failed = true;
                rep.first_bad_idx = i;
            }
        }
    }
    if (reject_all_zero_collapse && ref_any_nz && !got_any_nz) {
        rep.all_zero_collapse = true;
        failed = true;
    }
    if (failed) {
        size_t boff = 0;
        uint8_t gb = 0;
        uint8_t rb = 0;
        if (first_byte_mismatch(got, ref, n * sizeof(float), &boff, &gb, &rb)) {
            rep.first_bad_byte = boff;
            rep.got_byte = gb;
            rep.ref_byte = rb;
        }
    }
    rep.ok = !failed;
    return rep;
}

inline uint32_t sha_rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

inline void sha256_compress(uint32_t h[8], const uint8_t block[64]) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
               (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
               (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
               static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = sha_rotr(w[i - 15], 7) ^ sha_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = sha_rotr(w[i - 2], 17) ^ sha_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t s1 = sha_rotr(e, 6) ^ sha_rotr(e, 11) ^ sha_rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = hh + s1 + ch + k[i] + w[i];
        uint32_t s0 = sha_rotr(a, 2) ^ sha_rotr(a, 13) ^ sha_rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        hh = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
}

inline void sha256_bytes(const void* data, size_t len, uint8_t out[32]) {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t rem = len;
    while (rem >= 64u) {
        sha256_compress(h, p);
        p += 64u;
        rem -= 64u;
    }
    uint8_t tail[128];
    std::memset(tail, 0, sizeof(tail));
    if (rem > 0u) std::memcpy(tail, p, rem);
    tail[rem] = 0x80u;
    const size_t pad_len = (rem < 56u) ? 64u : 128u;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[pad_len - 1u - i] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu);
    }
    sha256_compress(h, tail);
    if (pad_len == 128u) sha256_compress(h, tail + 64u);
    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xFFu);
    }
}

inline void sha256_hex(const void* data, size_t len, char out_hex[65]) {
    uint8_t dig[32];
    sha256_bytes(data, len, dig);
    static const char kHex[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        out_hex[i * 2 + 0] = kHex[(dig[i] >> 4) & 0x0Fu];
        out_hex[i * 2 + 1] = kHex[dig[i] & 0x0Fu];
    }
    out_hex[64] = '\0';
}

inline cudaError_t l2_flush_256mb(cudaStream_t stream) {
    constexpr size_t kFlushBytes = 256u * 1024u * 1024u;
    void* d_flush = nullptr;
    cudaError_t err = cudaMalloc(&d_flush, kFlushBytes);
    if (err != cudaSuccess) return err;
    err = cudaMemsetAsync(d_flush, 0x5Au, kFlushBytes, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    cudaError_t ferr = cudaFree(d_flush);
    return (err != cudaSuccess) ? err : ferr;
}

}  // namespace es_proof
