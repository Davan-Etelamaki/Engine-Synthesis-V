#pragma once
// EXLR8 codebook/width helpers (trellis format v4).
//
// Existing EXL3 codebook ids 0..5 are untouched; EXLR8 adds ids 6..14:
//   6 mcg E4M3, 7 mul1 E4M3, 8 pmcgx E4M3, 9 pmul1x E4M3, 10 q7x E4M3,
//   11 mcg-f16, 12 mul1-f16, 13 pmcgx-f16, 14 pmul1x-f16.
// Width argument (bits_per_weight / bits_code):
//   * 16-bit codebooks: plain K (1..5 E4M3, 1..6 -f16)
//   * pair codebooks: plain integer K in 1..6 (K2 = 2K) or 100 + K2 (101..112, K=0.5..6)
//   * q7x: 200 + K4 (203/204/205 for K=0.75/1/1.25), or plain K4 in {3,4,5}, or K=1
// Every codebook value that needs E4M3 is rounded to nearest-even and saturated
// to +-448 (FORMAT.md "Decode" / "Codebook").
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace es_exlr8 {

constexpr int CB_MCG = 6;
constexpr int CB_MUL1 = 7;
constexpr int CB_PMCGX = 8;
constexpr int CB_PMUL1X = 9;
constexpr int CB_Q7X = 10;
constexpr int CB_MCG_F16 = 11;
constexpr int CB_MUL1_F16 = 12;
constexpr int CB_PMCGX_F16 = 13;
constexpr int CB_PMUL1X_F16 = 14;

constexpr uint32_t MCG = 0xCBAC1FEDu;
constexpr uint32_t MCG2 = 0xBCA14C51u;
constexpr uint32_t MUL1 = 0x83DCD12Du;
constexpr uint32_t PMUL1X_1 = 0x13755EC1u;
constexpr uint32_t PMUL1X_2 = 0xF8D9B559u;
constexpr float C_MUL1 = 0.00676727294921875f;  // fp16 0x1EEE

__host__ __device__ inline bool is_codebook(int cb) { return cb >= CB_MCG && cb <= CB_PMUL1X_F16; }

// 0 = 16-bit state, 1 = 20-bit pair state, 2 = 20-bit quad state.
__host__ __device__ inline int codebook_kind(int cb) {
    if (cb <= CB_Q7X) return (cb >= CB_PMCGX && cb <= CB_PMUL1X) || cb == CB_Q7X ? (cb == CB_Q7X ? 2 : 1) : 0;
    return (cb == CB_PMCGX_F16 || cb == CB_PMUL1X_F16) ? 1 : 0;
}

__host__ __device__ inline bool is_f16_codebook(int cb) { return cb >= CB_MCG_F16 && cb <= CB_PMUL1X_F16; }

// Resolve the width code. out_kind: 0/1/2, out_unit_bits: K / 2K / 4K,
// out_tile_words: u32 words per tile.
__host__ __device__ inline bool resolve_width(
    int cb, int bits_code, int* out_kind, int* out_unit_bits, int* out_tile_words)
{
    if (!is_codebook(cb)) return false;
    const int kind = codebook_kind(cb);
    int unit_bits = 0;
    if (kind == 0) {
        const int max_k = is_f16_codebook(cb) ? 6 : 5;
        if (bits_code < 1 || bits_code > max_k) return false;
        unit_bits = bits_code;
    } else if (kind == 1) {
        int k2 = 0;
        if (bits_code >= 101 && bits_code <= 112) k2 = bits_code - 100;
        else if (bits_code >= 1 && bits_code <= 6) k2 = bits_code * 2;
        else return false;
        const int max_k2 = is_f16_codebook(cb) ? 12 : 10;
        if (k2 < 1 || k2 > max_k2) return false;
        unit_bits = k2;
    } else {
        int k4 = 0;
        if (bits_code >= 200) k4 = bits_code - 200;
        else if (bits_code == 1) k4 = 4;  // canonical integer K=1 for mixed widths
        else if (bits_code >= 3 && bits_code <= 5) k4 = bits_code;
        else return false;
        if (k4 < 3 || k4 > 5) return false;
        unit_bits = k4;
    }
    if (out_kind) *out_kind = kind;
    if (out_unit_bits) *out_unit_bits = unit_bits;
    if (out_tile_words) {
        const int states = kind == 0 ? 256 : (kind == 1 ? 128 : 64);
        *out_tile_words = (states * unit_bits) / 32;
    }
    return true;
}

// For mixed-codebook files every unit id must be an EXLR8 codebook valid at the
// shared width. Returns the per-codebook kind/unit_bits; false on invalid unit id.
__host__ __device__ inline bool resolve_unit_width(
    int cb, int bits_code, int* out_kind, int* out_unit_bits)
{
    return resolve_width(cb, bits_code, out_kind, out_unit_bits, nullptr);
}

// ---------------------------------------------------------------------------
// Device decode helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ __half h16(uint32_t bits) {
    return __ushort_as_half(static_cast<unsigned short>(bits));
}

__device__ __forceinline__ uint32_t mcg_mask(uint32_t x) {
    uint32_t r;
    asm("lop3.b32 %0, %1, 0x8fff8fff, 0x3b603b60, 0x6a;" : "=r"(r) : "r"(x));
    return r;
}

// E4M3 round-to-nearest-even, saturating to +-448, returned as fp32.
__device__ __forceinline__ float round_e4m3(__half v) {
    __nv_fp8_storage_t q = __nv_cvt_halfraw_to_fp8(static_cast<__half_raw>(v), __NV_SATFINITE, __NV_E4M3);
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(q, __NV_E4M3)));
}

__device__ __forceinline__ float mcg_half_value(uint32_t state) {
    const uint32_t x = mcg_mask(state * MCG);
    return __half2float(__hadd(h16(x & 0xFFFFu), h16(x >> 16)));
}

template <int CB>
__device__ __forceinline__ float value16(uint32_t state) {
    if constexpr (CB == CB_MCG || CB == CB_MCG_F16) {
        const uint32_t x = mcg_mask(state * MCG);
        const __half v = __hadd(h16(x & 0xFFFFu), h16(x >> 16));
        if constexpr (CB == CB_MCG_F16) return __half2float(v);
        else return round_e4m3(v);
    } else if constexpr (CB == CB_MUL1 || CB == CB_MUL1_F16) {
        const uint32_t s = state * MUL1;
        const uint32_t sum = __dp4a(s, 0x01010101u, 0u);
        if constexpr (CB == CB_MUL1_F16) {
            return static_cast<float>(static_cast<int>(sum) - 510) * C_MUL1;
        } else {
            const __half v = __hfma(__float2half_rn(1024.0f + static_cast<float>(sum)), h16(0x1EEEu), h16(0xC931u));
            return round_e4m3(v);
        }
    } else {
        return 0.0f;
    }
}

template <int CB>
__device__ __forceinline__ void value_pair(uint32_t w, float& v0, float& v1) {
    if constexpr (CB == CB_PMCGX || CB == CB_PMCGX_F16) {
        const uint32_t x0 = mcg_mask(w * MCG);
        const uint32_t x1 = mcg_mask(w * MCG2);
        const __half a = __hadd(h16(x0 & 0xFFFFu), h16(x1 >> 16));
        const __half b = __hadd(h16(x0 >> 16), h16(x1 & 0xFFFFu));
        if constexpr (CB == CB_PMCGX_F16) {
            v0 = __half2float(a);
            v1 = __half2float(b);
        } else {
            v0 = round_e4m3(a);
            v1 = round_e4m3(b);
        }
    } else {
        const uint32_t x1 = w * PMUL1X_1;
        const uint32_t x2 = w * PMUL1X_2;
        const uint32_t s0 = ((x1 >> 0) & 0xFFu) + ((x1 >> 8) & 0xFFu) +
                            ((x2 >> 16) & 0xFFu) + ((x2 >> 24) & 0xFFu);
        const uint32_t s1 = ((x1 >> 16) & 0xFFu) + ((x1 >> 24) & 0xFFu) +
                            ((x2 >> 0) & 0xFFu) + ((x2 >> 8) & 0xFFu);
        if constexpr (CB == CB_PMUL1X_F16) {
            v0 = static_cast<float>(static_cast<int>(s0) - 510) * C_MUL1;
            v1 = static_cast<float>(static_cast<int>(s1) - 510) * C_MUL1;
        } else {
            const __half a = __hfma(__float2half_rn(1024.0f + static_cast<float>(s0)), h16(0x1EEEu), h16(0xC931u));
            const __half b = __hfma(__float2half_rn(1024.0f + static_cast<float>(s1)), h16(0x1EEEu), h16(0xC931u));
            v0 = round_e4m3(a);
            v1 = round_e4m3(b);
        }
    }
}

__device__ __forceinline__ void value_quad(uint32_t state, float (&v)[4]) {
    const uint32_t x = state << 12;
    const uint32_t h1 = static_cast<uint32_t>((static_cast<uint64_t>(x) * 0x13755EC1u) >> 32);
    const uint32_t h2 = static_cast<uint32_t>((static_cast<uint64_t>(x) * 0xF8D9B559u) >> 32);
    v[0] = static_cast<float>(__popc(h1 & 0x3Fu) - 3);
    v[1] = static_cast<float>(__popc((h1 >> 8) & 0x3Fu) - 3);
    v[2] = static_cast<float>(__popc(h2 & 0x3Fu) - 3);
    v[3] = static_cast<float>(__popc((h2 >> 8) & 0x3Fu) - 3);
}

__device__ __forceinline__ float value16_rt(int cb, uint32_t state) {
    switch (cb) {
        case CB_MCG: return value16<CB_MCG>(state);
        case CB_MUL1: return value16<CB_MUL1>(state);
        case CB_MCG_F16: return value16<CB_MCG_F16>(state);
        case CB_MUL1_F16: return value16<CB_MUL1_F16>(state);
        default: return 0.0f;
    }
}

__device__ __forceinline__ void value_pair_rt(int cb, uint32_t w, float& v0, float& v1) {
    switch (cb) {
        case CB_PMCGX: value_pair<CB_PMCGX>(w, v0, v1); break;
        case CB_PMUL1X: value_pair<CB_PMUL1X>(w, v0, v1); break;
        case CB_PMCGX_F16: value_pair<CB_PMCGX_F16>(w, v0, v1); break;
        case CB_PMUL1X_F16: value_pair<CB_PMUL1X_F16>(w, v0, v1); break;
        default: v0 = 0.0f;
        v1 = 0.0f;
        break;
    }
}

// Read a `width`-bit state ending at stream bit `end_bit` from a ring of u32
// words (little-endian words read MSB-first, matching FORMAT.md "Decode").
__device__ __forceinline__ uint32_t read_state(const uint32_t* words, int nwords, int end_bit, int width) {
    const int total = nwords * 32;
    int start = end_bit - width;
    start %= total;
    if (start < 0) start += total;
    const int wi = start >> 5;
    const int off = start & 31;
    const uint32_t w0 = words[wi];
    const uint32_t w1 = words[(wi + 1 == nwords) ? 0 : (wi + 1)];
    const uint64_t pair = (static_cast<uint64_t>(w0) << 32) | static_cast<uint64_t>(w1);
    return static_cast<uint32_t>((pair << off) >> (64 - width));
}

// Stream-position value j (0..255) of a tile, using the tile's packed layout.
__device__ __forceinline__ float tile_stream_value(
    const uint32_t* words, int nwords, int kind, int unit_bits, int cb, int j)
{
    if (kind == 0) {
        const uint32_t st = read_state(words, nwords, (j + 1) * unit_bits, 16);
        return value16_rt(cb, st);
    }
    if (kind == 1) {
        const int p = j >> 1;
        const uint32_t st = read_state(words, nwords, (p + 1) * unit_bits, 20);
        float a, b;
        value_pair_rt(cb, st, a, b);
        return (j & 1) ? b : a;
    }
    const int q = j >> 2;
    const uint32_t st = read_state(words, nwords, (q + 1) * unit_bits, 20);
    float v[4];
    value_quad(st, v);
    return v[j & 3];
}

// Template typed fast path for single-codebook tiles (same semantics).
template <int CB>
__device__ __forceinline__ float tile_stream_value_t(const uint32_t* words, int nwords, int unit_bits, int j) {
    constexpr int KIND = (CB == CB_PMCGX || CB == CB_PMUL1X || CB == CB_PMCGX_F16 || CB == CB_PMUL1X_F16) ? 1 :
                         (CB == CB_Q7X ? 2 : 0);
    if constexpr (KIND == 0) {
        const uint32_t st = read_state(words, nwords, (j + 1) * unit_bits, 16);
        return value16<CB>(st);
    } else if constexpr (KIND == 1) {
        const int p = j >> 1;
        const uint32_t st = read_state(words, nwords, (p + 1) * unit_bits, 20);
        float a, b;
        value_pair<CB>(st, a, b);
        return (j & 1) ? b : a;
    } else if constexpr (CB == CB_Q7X) {
        const int q = j >> 2;
        const uint32_t st = read_state(words, nwords, (q + 1) * unit_bits, 20);
        float v[4];
        value_quad(st, v);
        return v[j & 3];
    } else {
        return 0.0f;
    }
}

// Reconstruct fast path: mul1-f16 / pmul1x-f16 keep the exact integer and fold
// C_MUL1 into the final output scale (uniform-codebook path only).
template <int CB>
__device__ __forceinline__ float recon_stream_value_t(const uint32_t* words, int nwords, int unit_bits, int j) {
    if constexpr (CB == CB_MUL1_F16) {
        const uint32_t st = read_state(words, nwords, (j + 1) * unit_bits, 16);
        const uint32_t sum = __dp4a(st * MUL1, 0x01010101u, 0u);
        return static_cast<float>(static_cast<int>(sum) - 510);
    } else if constexpr (CB == CB_PMUL1X_F16) {
        const int p = j >> 1;
        const uint32_t st = read_state(words, nwords, (p + 1) * unit_bits, 20);
        const uint32_t x1 = st * PMUL1X_1;
        const uint32_t x2 = st * PMUL1X_2;
        const bool hi = (j & 1) != 0;
        const uint32_t s = hi
            ? (((x1 >> 16) & 0xFFu) + ((x1 >> 24) & 0xFFu) + ((x2 >> 0) & 0xFFu) + ((x2 >> 8) & 0xFFu))
            : (((x1 >> 0) & 0xFFu) + ((x1 >> 8) & 0xFFu) + ((x2 >> 16) & 0xFFu) + ((x2 >> 24) & 0xFFu));
        return static_cast<float>(static_cast<int>(s) - 510);
    } else {
        return tile_stream_value_t<CB>(words, nwords, unit_bits, j);
    }
}

// Row-trellis lookup: tile bytes hold 256 values in stream order; no tile
// permutation. words must be 4-byte aligned (tile byte length is a multiple of 4).
__device__ __forceinline__ float row_tile_value(
    const uint8_t* tile_ptr, int tile_bytes, int kind, int unit_bits, int cb, int elem)
{
    const uint32_t* words = reinterpret_cast<const uint32_t*>(tile_ptr);
    const int nwords = tile_bytes >> 2;
    if (kind == 0) {
        const uint32_t st = read_state(words, nwords, (elem + 1) * unit_bits, 16);
        return value16_rt(cb, st);
    }
    if (kind == 1) {
        const int p = elem >> 1;
        const uint32_t st = read_state(words, nwords, (p + 1) * unit_bits, 20);
        float a, b;
        value_pair_rt(cb, st, a, b);
        return (elem & 1) ? b : a;
    }
    const int q = elem >> 2;
    const uint32_t st = read_state(words, nwords, (q + 1) * unit_bits, 20);
    float v[4];
    value_quad(st, v);
    return v[elem & 3];
}

}  // namespace es_exlr8
