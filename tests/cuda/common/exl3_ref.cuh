#pragma once
// Host-side EXL3 trellis codebook-0 reference dequantizer (bpw in {3, 4, 5}) for CUDA tests.

#include "test_common.cuh"
#include <cstdint>
#include <vector>

namespace exl3_ref {

inline uint32_t fshift_r(uint32_t lo, uint32_t hi, int s) {
    uint64_t m = ((uint64_t)hi << 32) | (uint64_t)lo;
    return (uint32_t)(m >> (s & 31));
}

inline uint32_t fshift_l(uint32_t lo, uint32_t hi, int s) {
    int sh = s & 31;
    if (sh == 0) return hi;
    uint64_t m = ((uint64_t)hi << 32) | (uint64_t)lo;
    return (uint32_t)(m >> (32 - sh));
}

inline uint32_t fshift_wide(uint32_t b, uint32_t a, int shift) {
    uint64_t m = ((uint64_t)a << 32) | (uint64_t)b;
    return (uint32_t)(m >> shift);
}

inline float decode_cb0_one(uint32_t x) {
    x = x * 89226354u + 64248484u;
    x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
    __half_raw lo_r, hi_r;
    lo_r.x = (unsigned short)(x & 0xffffu);
    hi_r.x = (unsigned short)(x >> 16);
    float sum = f16_to_f32(__half(lo_r)) + f16_to_f32(__half(hi_r));
    return f16_to_f32(f32_to_f16(sum));
}

// Host-side independent EXL3 trellis dequantizer for cb=0, bpw in {3, 4, 5}.
// Output W is row-major [k_dim, n_dim] FP32.
inline void dequant_exl3_cb0(
    const uint32_t* trellis, int32_t k_dim, int32_t n_dim, int32_t bpw,
    std::vector<float>& w_out)
{
    w_out.assign((size_t)k_dim * (size_t)n_dim, 0.0f);
    const int ktiles = k_dim >> 4;
    const int ntiles = n_dim >> 4;
    const int tile_u32 = 8 * bpw;

    for (int kt = 0; kt < ktiles; ++kt) {
        for (int nt = 0; nt < ntiles; ++nt) {
            const uint32_t* ptr = trellis + ((size_t)kt * ntiles + nt) * tile_u32;
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t w[8] = {};
                if (bpw == 3) {
                    int idx = lane << 3;
                    int b1 = (idx + 257) * 3;
                    int b0 = b1 - 16;
                    int b2 = b1 + 21;
                    int i0 = (b0 >> 5); if (i0 >= 24) i0 -= 24;
                    int i2 = ((b2 - 1) >> 5); if (i2 >= 24) i2 -= 24;
                    int s2 = (-b2) & 31;
                    uint32_t a = ptr[i0], b = ptr[i2];
                    uint32_t t7 = fshift_r(b, a, s2);
                    uint32_t t3 = fshift_wide(b, a, s2 + 12);
                    w[7] = t7 & 0xffffu; w[6] = (t7 >> 3) & 0xffffu;
                    w[5] = (t7 >> 6) & 0xffffu; w[4] = (t7 >> 9) & 0xffffu;
                    w[3] = t3 & 0xffffu; w[2] = (t3 >> 3) & 0xffffu;
                    w[1] = (t3 >> 6) & 0xffffu; w[0] = (t3 >> 9) & 0xffffu;
                } else if (bpw == 4) {
                    uint32_t a = ptr[(lane + 31) & 31];
                    uint32_t b = ptr[lane];
                    uint32_t s = fshift_r(b, a, 20);
                    w[7] = b & 0xffffu; w[6] = (b >> 4) & 0xffffu;
                    w[5] = (b >> 8) & 0xffffu; w[4] = (b >> 12) & 0xffffu;
                    w[3] = (b >> 16) & 0xffffu; w[2] = s & 0xffffu;
                    w[1] = (s >> 4) & 0xffffu; w[0] = (s >> 8) & 0xffffu;
                } else {  // bpw == 5
                    int i0 = (40 * lane + 1269) >> 5;
                    if (i0 >= 40) i0 -= 40;
                    int i1 = (i0 == 39) ? 0 : i0 + 1;
                    int i2 = (i1 == 39) ? 0 : i1 + 1;
                    int r = (8 * lane + 21) & 31;
                    uint32_t hi = fshift_l(ptr[i1], ptr[i0], r);
                    uint32_t lo = fshift_l(ptr[i2], ptr[i1], r);
                    uint32_t mid = fshift_r(lo, hi, 13);
                    w[0] = hi >> 16; w[1] = (hi >> 11) & 0xffffu;
                    w[2] = (hi >> 6) & 0xffffu; w[3] = (hi >> 1) & 0xffffu;
                    w[4] = (mid >> 15) & 0xffffu; w[5] = (mid >> 10) & 0xffffu;
                    w[6] = (mid >> 5) & 0xffffu; w[7] = mid & 0xffffu;
                }

                float v[8];
                for (int i = 0; i < 8; ++i) v[i] = decode_cb0_one(w[i]);
                int dn0 = lane >> 2;
                int dn1 = dn0 + 8;
                int kl = lane & 3;
                int n0 = nt * 16 + dn0;
                int n1 = nt * 16 + dn1;
                w_out[(size_t)(kt * 16 + 2 * kl + 0) * n_dim + n0] = v[0];
                w_out[(size_t)(kt * 16 + 2 * kl + 1) * n_dim + n0] = v[1];
                w_out[(size_t)(kt * 16 + 2 * kl + 8) * n_dim + n0] = v[2];
                w_out[(size_t)(kt * 16 + 2 * kl + 9) * n_dim + n0] = v[3];
                w_out[(size_t)(kt * 16 + 2 * kl + 0) * n_dim + n1] = v[4];
                w_out[(size_t)(kt * 16 + 2 * kl + 1) * n_dim + n1] = v[5];
                w_out[(size_t)(kt * 16 + 2 * kl + 8) * n_dim + n1] = v[6];
                w_out[(size_t)(kt * 16 + 2 * kl + 9) * n_dim + n1] = v[7];
            }
        }
    }
}

// In-place 128-element orthonormal FWHT across blocks of 128.
inline void fwht128_f32(float* data, int32_t dim) {
    constexpr float inv_sqrt128 = 0.088388347648f;
    for (int32_t base = 0; base < dim; base += 128) {
        float* p = data + base;
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += len * 2) {
                for (int j = 0; j < len; ++j) {
                    float a = p[i + j];
                    float b = p[i + j + len];
                    p[i + j] = a + b;
                    p[i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < 128; ++i) p[i] *= inv_sqrt128;
    }
}

inline void fill_rand_trellis(std::vector<uint32_t>& t, Xorshift32& rng) {
    for (uint32_t& u : t) u = rng.next_u32();
}

}  // namespace exl3_ref
