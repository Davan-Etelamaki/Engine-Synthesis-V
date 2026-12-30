#include "es_kernels/gdn.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

namespace {

static constexpr uint32_t kGdnCodecMagic = 0x31564B47u;  // "GKV1"
static constexpr uint32_t kGdnCodecVersion = 1u;
static constexpr int kMatDim = 128;
static constexpr int kMatElems = kMatDim * kMatDim;      // 16384
static constexpr int kMatBytes = kMatElems * 4;          // 65536
static constexpr int kMaxPivots = 64;
static constexpr int kRansProbBits = 12;
static constexpr uint32_t kRansProbScale = 1u << kRansProbBits;  // 4096
static constexpr uint32_t kRansL = 1u << 23;
static constexpr int kRansWays = 32;
static constexpr int kLaneSyms = kMatBytes / kRansWays;  // 2048
static constexpr int kMinPacketStride = 73728;           // 72 KiB

struct alignas(16) GdnLosslessHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t flags;               // bit 0: 1 = rANS compressed, 0 = raw fallback
    uint32_t num_pivots;          // 0, 8, 16, 32, or 64
    uint32_t payload_bytes;       // bytes following this header
    uint32_t total_packet_bytes;  // sizeof(GdnLosslessHeader) + payload_bytes
    uint32_t payload_crc32;       // IEEE 802.3 CRC32 over payload
    uint32_t header_crc32;        // IEEE 802.3 CRC32 over header with this field = 0
    uint16_t freq[256];           // 12-bit rANS symbol frequencies (sum = 4096)
    uint32_t rans_init_state[kRansWays];
    uint32_t lane_byte_len[kRansWays];
};

static_assert(sizeof(GdnLosslessHeader) == 800, "GdnLosslessHeader must be 800 bytes");

// XOR-swizzled 128x128 SMEM index: bank-conflict-free for both row and column walks.
__device__ __forceinline__ int swiz_idx(int r, int c) {
    return r * kMatDim + (c ^ (r & 31));
}

// Order-preserving IEEE-754 float <-> uint32 bijection (-0.0 and +0.0 distinct & adjacent).
__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(u >> 31)) | 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t o) {
    uint32_t mask = ((o >> 31) - 1u) | 0x80000000u;
    return __uint_as_float(o ^ mask);
}

// Lossless 32-bit zigzag bijection.
__device__ __forceinline__ uint32_t zigzag_encode_u32(uint32_t diff) {
    int32_t s = static_cast<int32_t>(diff);
    return (static_cast<uint32_t>(s) << 1) ^ static_cast<uint32_t>(s >> 31);
}

__device__ __forceinline__ uint32_t zigzag_decode_u32(uint32_t zz) {
    return (zz >> 1) ^ (~(zz & 1u) + 1u);
}

// Pure-ALU reflected IEEE 802.3 CRC32 step (zero global lookup tables).
__device__ __forceinline__ uint32_t crc32_update_byte(uint32_t crc, uint8_t b) {
    crc ^= static_cast<uint32_t>(b);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(crc & 1u));
        asm("" : "+r"(mask));
        crc = (crc >> 1) ^ (0xEDB88320u & mask);
    }
    return crc;
}

// Warp-cooperative GF(2) matrix ops: lane n holds row n of the 32x32 matrix (zero local stack).
__device__ __forceinline__ uint32_t gf2_matrix_times_warp(uint32_t mat_row, uint32_t vec, int lane) {
    uint32_t v = ((vec >> lane) & 1u) ? mat_row : 0u;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v ^= __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    }
    return v;
}

__device__ __forceinline__ uint32_t gf2_matrix_square_warp(uint32_t mat_row, int lane) {
    uint32_t res = 0u;
    #pragma unroll 4
    for (int j = 0; j < 32; ++j) {
        uint32_t col = __shfl_sync(0xFFFFFFFFu, mat_row, j);
        if ((mat_row >> j) & 1u) {
            res ^= col;
        }
    }
    return res;
}

// Combine CRC32(A) and CRC32(B) where len2 is byte length of B, cooperatively across warp 0.
__device__ uint32_t crc32_combine_gf2_warp(uint32_t crc1, uint32_t crc2, uint32_t len2, int lane) {
    len2 = __shfl_sync(0xFFFFFFFFu, len2, 0);
    if (len2 == 0u) return crc1;
    uint32_t odd_row = (lane == 0) ? 0xEDB88320u : (1u << ((lane - 1) & 31));
    uint32_t even_row = gf2_matrix_square_warp(odd_row, lane);
    odd_row = gf2_matrix_square_warp(even_row, lane);
    // odd_row now represents shifting by 4 bits; square once more for 8 bits (1 byte).
    uint32_t len = len2;
    do {
        even_row = gf2_matrix_square_warp(odd_row, lane);
        if (len & 1u) {
            crc1 = gf2_matrix_times_warp(even_row, crc1, lane);
        }
        len >>= 1;
        if (len == 0u) break;
        odd_row = gf2_matrix_square_warp(even_row, lane);
        if (len & 1u) {
            crc1 = gf2_matrix_times_warp(odd_row, crc1, lane);
        }
        len >>= 1;
    } while (len != 0u);
    return crc1 ^ crc2;
}

// Warp-parallel GF(2) CRC32 over [data, data + len). Must be called by warp 0 (lanes 0..31).
// Returns identical IEEE 802.3 CRC32 in lane 0.
__device__ uint32_t warp_parallel_crc32(const uint8_t* data, uint32_t len, int lane) {
    uint32_t chunk = (len + 31u) / 32u;
    uint32_t start = static_cast<uint32_t>(lane) * chunk;
    uint32_t end = start + chunk;
    if (start > len) start = len;
    if (end > len) end = len;
    uint32_t my_len = end - start;

    uint32_t crc = 0xFFFFFFFFu;
    for (uint32_t i = start; i < end; ++i) {
        crc = crc32_update_byte(crc, data[i]);
    }
    crc ^= 0xFFFFFFFFu;

    uint32_t acc = crc;
    for (int src = 1; src < 32; ++src) {
        uint32_t other_crc = __shfl_sync(0xFFFFFFFFu, crc, src);
        uint32_t other_len = __shfl_sync(0xFFFFFFFFu, my_len, src);
        acc = crc32_combine_gf2_warp(acc, other_crc, other_len, lane);
    }
    return acc;
}

// Compute header CRC32 (with header_crc32 field treated as 0) using warp 0.
__device__ uint32_t warp_header_crc32(const GdnLosslessHeader* hdr, int lane) {
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(hdr);
    constexpr uint32_t kTotal = static_cast<uint32_t>(sizeof(GdnLosslessHeader));
    constexpr uint32_t kCrcOff = static_cast<uint32_t>(offsetof(GdnLosslessHeader, header_crc32));

    uint32_t chunk = (kTotal + 31u) / 32u;
    uint32_t start = static_cast<uint32_t>(lane) * chunk;
    uint32_t end = start + chunk;
    if (start > kTotal) start = kTotal;
    if (end > kTotal) end = kTotal;
    uint32_t my_len = end - start;

    uint32_t crc = 0xFFFFFFFFu;
    for (uint32_t i = start; i < end; ++i) {
        uint8_t b = (i >= kCrcOff && i < kCrcOff + 4u) ? 0u : bytes[i];
        crc = crc32_update_byte(crc, b);
    }
    crc ^= 0xFFFFFFFFu;

    uint32_t acc = crc;
    for (int src = 1; src < 32; ++src) {
        uint32_t other_crc = __shfl_sync(0xFFFFFFFFu, crc, src);
        uint32_t other_len = __shfl_sync(0xFFFFFFFFu, my_len, src);
        acc = crc32_combine_gf2_warp(acc, other_crc, other_len, lane);
    }
    return acc;
}

// Deterministic in-place P-pivot Modified Gram-Schmidt on rows 0..P-1 of XOR-swizzled SMEM.
// Orthonormalizes U = smem[0..P-1, 0..P-1] and applies identical row transforms to
// V = smem[0..P-1, P..127]. Sets pivot_active[k] = 1 iff row k is linearly independent.
// Must be called by all 128 threads (4 warps) of the CTA.
__device__ void mgs_orthonormalize_pivots(
    float* smem_mat,
    uint8_t* pivot_active,
    float* smem_reduce,
    int P,
    float rel_tol,
    int tid)
{
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    float max_norm2 = 0.0f;

    for (int k = 0; k < P; ++k) {
        // Compute norm2 of U[k, 0..P-1] deterministically in thread order.
        float partial = 0.0f;
        if (tid < P) {
            float v = smem_mat[swiz_idx(k, tid)];
            if (!isfinite(v)) v = 0.0f;
            partial = v * v;
        }
        // Warp-level sum
        for (int s = 16; s > 0; s >>= 1) {
            partial += __shfl_down_sync(0xFFFFFFFFu, partial, s);
        }
        if (lane == 0) smem_reduce[warp_id] = partial;
        __syncthreads();

        float norm2 = smem_reduce[0] + smem_reduce[1];
        if (norm2 > max_norm2 && isfinite(norm2)) {
            max_norm2 = norm2;
        }
        float thresh = fmaxf(1e-12f, rel_tol * max_norm2);
        if (tid == 0) {
            pivot_active[k] = (norm2 > thresh && isfinite(norm2)) ? 1u : 0u;
        }
        __syncthreads();

        if (pivot_active[k]) {
            float inv_norm = 1.0f / sqrtf(norm2);
            // Scale entire row k (columns 0..127)
            float val = smem_mat[swiz_idx(k, tid)];
            if (!isfinite(val)) val = 0.0f;
            smem_mat[swiz_idx(k, tid)] = val * inv_norm;
            __syncthreads();

            // Orthogonalize subsequent rows i = k+1 .. P-1 against row k.
            for (int i = k + 1; i < P; ++i) {
                float dp = 0.0f;
                if (tid < P) {
                    float vi = smem_mat[swiz_idx(i, tid)];
                    float vk = smem_mat[swiz_idx(k, tid)];
                    if (!isfinite(vi)) vi = 0.0f;
                    dp = vi * vk;
                }
                for (int s = 16; s > 0; s >>= 1) {
                    dp += __shfl_down_sync(0xFFFFFFFFu, dp, s);
                }
                if (lane == 0) smem_reduce[warp_id] = dp;
                __syncthreads();

                float dot = smem_reduce[0] + smem_reduce[1];
                float vi_full = smem_mat[swiz_idx(i, tid)];
                float vk_full = smem_mat[swiz_idx(k, tid)];
                if (!isfinite(vi_full)) vi_full = 0.0f;
                smem_mat[swiz_idx(i, tid)] = vi_full - dot * vk_full;
                __syncthreads();
            }
        } else {
            smem_mat[swiz_idx(k, tid)] = 0.0f;
            __syncthreads();
        }
    }
}

// Compute deterministic low-rank prediction for (r, c) with r >= P, c >= P
// given orthonormalized [U, V] in smem_mat[0..P-1, :] and C[r, 0..P-1] in smem_mat[r, 0..P-1].
// Uses a fixed k-loop + j-loop order so encode and decode produce bit-identical FP32 pred.
__device__ __forceinline__ float compute_lowrank_pred(
    const float* smem_mat,
    const uint8_t* pivot_active,
    int P,
    int r,
    int c)
{
    float pred = 0.0f;
    for (int k = 0; k < P; ++k) {
        if (!pivot_active[k]) continue;
        float coeff = 0.0f;
        for (int j = 0; j < P; ++j) {
            float cj = smem_mat[swiz_idx(r, j)];
            if (!isfinite(cj)) cj = 0.0f;
            coeff = fmaf(cj, smem_mat[swiz_idx(k, j)], coeff);
        }
        pred = fmaf(coeff, smem_mat[swiz_idx(k, c)], pred);
    }
    return isfinite(pred) ? pred : 0.0f;
}

// Shared memory layout for encode/decode CTA (~73 KiB dynamic SMEM).
struct CodecSmem {
    float mat[kMatElems];             // 65536 B (reinterpreted as uint32_t for residuals)
    uint32_t hist[256];               // 1024 B
    uint16_t freq[256];               // 512 B
    uint16_t cum[256];                // 512 B
    uint8_t lut_sym[kRansProbScale];  // 4096 B (decode O(1) lookup table)
    uint8_t pivot_active[kMaxPivots]; // 64 B
    float reduce[4];                  // 16 B
    uint32_t lane_len[kRansWays];     // 128 B
    uint32_t lane_off[kRansWays];     // 128 B
    uint32_t rans_state[kRansWays];   // 128 B
    int32_t chosen_p;                 // 4 B
    uint32_t total_rans_bytes;        // 4 B
};

__global__ void gdn_lossless_encode_kernel(
    const float* __restrict__ d_states,
    uint8_t* __restrict__ d_packets,
    uint32_t* __restrict__ d_packet_sizes,
    int32_t packet_stride_bytes)
{
    extern __shared__ uint8_t smem_raw[];
    CodecSmem* S = reinterpret_cast<CodecSmem*>(smem_raw);

    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);  // 0..127
    const float* in_mat = d_states + static_cast<size_t>(m) * kMatElems;
    uint8_t* out_pkt = d_packets + static_cast<size_t>(m) * static_cast<size_t>(packet_stride_bytes);
    GdnLosslessHeader* hdr = reinterpret_cast<GdnLosslessHeader*>(out_pkt);
    uint8_t* payload = out_pkt + sizeof(GdnLosslessHeader);

    // 1. Load 128x128 FP32 matrix into 64 KiB XOR-swizzled SMEM for 64-pivot rank probe.
    for (int r = 0; r < kMatDim; ++r) {
        S->mat[swiz_idx(r, tid)] = in_mat[r * kMatDim + tid];
    }
    __syncthreads();

    // 2. Probe effective rank using 64-pivot MGS on rows 0..63, cols 0..63.
    mgs_orthonormalize_pivots(S->mat, S->pivot_active, S->reduce, kMaxPivots, 1e-5f, tid);

    if (tid == 0) {
        int eff_rank = 0;
        for (int k = 0; k < kMaxPivots; ++k) {
            eff_rank += static_cast<int>(S->pivot_active[k]);
        }
        if (eff_rank == 0) {
            S->chosen_p = 0;
        } else if (eff_rank <= 8) {
            S->chosen_p = 8;
        } else if (eff_rank <= 16) {
            S->chosen_p = 16;
        } else if (eff_rank <= 32) {
            S->chosen_p = 32;
        } else if (eff_rank <= 60) {
            S->chosen_p = 64;
        } else {
            S->chosen_p = 0;
        }
    }
    __syncthreads();
    const int P = S->chosen_p;

    // 3. Reload clean matrix from L2 into XOR-swizzled SMEM.
    for (int r = 0; r < kMatDim; ++r) {
        S->mat[swiz_idx(r, tid)] = in_mat[r * kMatDim + tid];
    }
    __syncthreads();

    uint32_t* smem_u32 = reinterpret_cast<uint32_t*>(S->mat);

    // 4. If P > 0, orthonormalize P pivot rows in-place and compute predicted residuals for (r>=P, c>=P).
    if (P > 0) {
        mgs_orthonormalize_pivots(S->mat, S->pivot_active, S->reduce, P, 1e-8f, tid);

        // Compute residuals for predicted region (r >= P, c >= P).
        // Writing to smem_u32[swiz_idx(r, c)] for c >= P does not touch U, V (r < P) or C (c < P).
        if (tid >= P) {
            for (int r = P; r < kMatDim; ++r) {
                float pred = compute_lowrank_pred(S->mat, S->pivot_active, P, r, tid);
                float actual = in_mat[r * kMatDim + tid];
                uint32_t diff = float_to_ordered_u32(actual) - float_to_ordered_u32(pred);
                smem_u32[swiz_idx(r, tid)] = zigzag_encode_u32(diff);
            }
        }
        __syncthreads();

        // Fill unpredicted pivot region (r < P || c < P) with raw order-preserving zigzag values.
        for (int r = 0; r < kMatDim; ++r) {
            if (r < P || tid < P) {
                float actual = in_mat[r * kMatDim + tid];
                smem_u32[swiz_idx(r, tid)] = zigzag_encode_u32(float_to_ordered_u32(actual));
            }
        }
    } else {
        // P == 0: store raw order-preserving zigzag values for all elements.
        for (int r = 0; r < kMatDim; ++r) {
            float actual = in_mat[r * kMatDim + tid];
            smem_u32[swiz_idx(r, tid)] = zigzag_encode_u32(float_to_ordered_u32(actual));
        }
    }
    __syncthreads();

    // 5. Build 256-symbol byte histogram over all 65536 residual bytes.
    atomicExch(&S->hist[tid], 0u);
    atomicExch(&S->hist[tid + 128], 0u);
    __syncthreads();

    for (int r = 0; r < kMatDim; ++r) {
        uint32_t w = smem_u32[swiz_idx(r, tid)];
        atomicAdd(&S->hist[w & 0xFFu], 1u);
        atomicAdd(&S->hist[(w >> 8) & 0xFFu], 1u);
        atomicAdd(&S->hist[(w >> 16) & 0xFFu], 1u);
        atomicAdd(&S->hist[(w >> 24) & 0xFFu], 1u);
    }
    __syncthreads();

    // 6. Normalize histogram to 12-bit rANS frequencies summing to 4096.
    if (tid == 0) {
        uint32_t sum = 0u;
        int max_sym = 0;
        uint32_t max_cnt = 0u;
        for (int s = 0; s < 256; ++s) {
            uint32_t c = S->hist[s];
            if (c > max_cnt) {
                max_cnt = c;
                max_sym = s;
            }
            if (c > 0u) {
                uint32_t f = (c * kRansProbScale + (kMatBytes >> 1)) / kMatBytes;
                if (f == 0u) f = 1u;
                S->freq[s] = static_cast<uint16_t>(f);
                sum += f;
            } else {
                S->freq[s] = 0u;
            }
        }
        if (sum < kRansProbScale) {
            S->freq[max_sym] = static_cast<uint16_t>(S->freq[max_sym] + (kRansProbScale - sum));
        } else if (sum > kRansProbScale) {
            uint32_t excess = sum - kRansProbScale;
            while (excess > 0u) {
                int best = -1;
                uint16_t best_f = 1u;
                for (int s = 0; s < 256; ++s) {
                    if (S->freq[s] > best_f) {
                        best_f = S->freq[s];
                        best = s;
                    }
                }
                if (best < 0) break;
                S->freq[best] = static_cast<uint16_t>(S->freq[best] - 1u);
                --excess;
            }
        }
        uint16_t csum = 0u;
        for (int s = 0; s < 256; ++s) {
            S->cum[s] = csum;
            csum = static_cast<uint16_t>(csum + S->freq[s]);
        }
    }
    __syncthreads();

    // 7. 32-way warp-parallel 12-bit rANS encode (warp 0).
    // Stage each lane's compressed bytes at temporary stride 2200 inside payload
    // (32 * 2200 = 70400 <= 73728 - 800 = 72928 bytes), then compact contiguously.
    constexpr uint32_t kStageStride = 2200u;
    if (tid < kRansWays) {
        const int lane = tid;
        uint8_t* stage_buf = payload + static_cast<uint32_t>(lane) * kStageStride;
        uint32_t out_pos = 0u;
        uint32_t x = kRansL;

        // Encode in reverse symbol order: t = kLaneSyms - 1 down to 0.
        for (int t = kLaneSyms - 1; t >= 0; --t) {
            int b = lane + t * kRansWays;
            int byte_lane = b >> 14;         // 0..3
            int elem_idx = b & (kMatElems - 1);
            int r = elem_idx >> 7;
            int c = elem_idx & 127;
            uint32_t word = smem_u32[swiz_idx(r, c)];
            uint8_t sym = static_cast<uint8_t>((word >> (byte_lane * 8)) & 0xFFu);

            uint32_t f = S->freq[sym];
            uint32_t start = S->cum[sym];
            uint32_t x_max = ((kRansL >> kRansProbBits) << 8) * f;
            while (x >= x_max) {
                stage_buf[out_pos++] = static_cast<uint8_t>(x & 0xFFu);
                x >>= 8;
            }
            x = ((x / f) << kRansProbBits) + (x % f) + start;
        }
        S->rans_state[lane] = x;
        S->lane_len[lane] = out_pos;
    }
    __syncthreads();

    // Compute prefix sums of lane lengths and decide rANS vs raw fallback.
    if (tid == 0) {
        uint32_t off = 0u;
        for (int l = 0; l < kRansWays; ++l) {
            S->lane_off[l] = off;
            off += S->lane_len[l];
        }
        S->total_rans_bytes = off;
    }
    __syncthreads();

    const bool use_rans = (S->total_rans_bytes < static_cast<uint32_t>(kMatBytes));

    if (use_rans) {
        // Compact staged lanes into contiguous payload[0 .. total_rans_bytes).
        // Because lane_off[l] <= l * kStageStride for all l, copying lane-by-lane
        // in ascending lane order (using 128 threads per lane) is overlap-safe!
        for (int l = 0; l < kRansWays; ++l) {
            uint32_t src_off = static_cast<uint32_t>(l) * kStageStride;
            uint32_t dst_off = S->lane_off[l];
            uint32_t len = S->lane_len[l];
            if (dst_off != src_off) {
                for (uint32_t i = static_cast<uint32_t>(tid); i < len; i += 128u) {
                    payload[dst_off + i] = payload[src_off + i];
                }
            }
            __syncthreads();
        }
    } else {
        // Raw fallback: store exact IEEE-754 float bytes directly (zero expansion beyond header).
        const uint8_t* raw_in = reinterpret_cast<const uint8_t*>(in_mat);
        for (int i = tid; i < kMatBytes; i += 128) {
            payload[i] = raw_in[i];
        }
        __syncthreads();
    }

    const uint32_t final_payload_bytes = use_rans ? S->total_rans_bytes : static_cast<uint32_t>(kMatBytes);

    // 8. Compute parallel GF(2) CRC32 over payload (warp 0).
    uint32_t payload_crc = 0u;
    if (tid < 32) {
        payload_crc = warp_parallel_crc32(payload, final_payload_bytes, tid);
    }

    // 9. Populate packet header.
    if (tid == 0) {
        hdr->magic = kGdnCodecMagic;
        hdr->version = kGdnCodecVersion;
        hdr->flags = use_rans ? 1u : 0u;
        hdr->num_pivots = static_cast<uint32_t>(P);
        hdr->payload_bytes = final_payload_bytes;
        hdr->total_packet_bytes = static_cast<uint32_t>(sizeof(GdnLosslessHeader)) + final_payload_bytes;
        hdr->payload_crc32 = payload_crc;
        hdr->header_crc32 = 0u;
        if (d_packet_sizes) {
            d_packet_sizes[m] = hdr->total_packet_bytes;
        }
    }
    hdr->freq[tid] = S->freq[tid];
    hdr->freq[tid + 128] = S->freq[tid + 128];
    if (tid < kRansWays) {
        hdr->rans_init_state[tid] = S->rans_state[tid];
        hdr->lane_byte_len[tid] = S->lane_len[tid];
    }
    __syncthreads();

    // 10. Compute parallel GF(2) CRC32 over header (warp 0) and store.
    if (tid < 32) {
        uint32_t hcrc = warp_header_crc32(hdr, tid);
        if (tid == 0) {
            hdr->header_crc32 = hcrc;
        }
    }
}

__global__ void gdn_lossless_decode_kernel(
    const uint8_t* __restrict__ d_packets,
    float* __restrict__ d_states_out,
    int32_t* __restrict__ d_matrix_status,
    int32_t* __restrict__ d_any_error,
    int32_t packet_stride_bytes)
{
    extern __shared__ uint8_t smem_raw[];
    CodecSmem* S = reinterpret_cast<CodecSmem*>(smem_raw);

    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);  // 0..127
    const uint8_t* in_pkt = d_packets + static_cast<size_t>(m) * static_cast<size_t>(packet_stride_bytes);
    const GdnLosslessHeader* hdr = reinterpret_cast<const GdnLosslessHeader*>(in_pkt);
    const uint8_t* payload = in_pkt + sizeof(GdnLosslessHeader);
    float* out_mat = d_states_out + static_cast<size_t>(m) * kMatElems;

    // 1. Validate header magic, version, bounds, and parallel GF(2) header CRC32.
    uint32_t computed_hcrc = 0u;
    if (tid < 32) {
        computed_hcrc = warp_header_crc32(hdr, tid);
    }
    if (tid == 0) {
        int32_t st = 0;
        if (hdr->magic != kGdnCodecMagic || hdr->version != kGdnCodecVersion) {
            st = 2;
        } else if (computed_hcrc != hdr->header_crc32) {
            st = 1;
        } else if (hdr->payload_bytes > static_cast<uint32_t>(packet_stride_bytes) - sizeof(GdnLosslessHeader)) {
            st = 2;
        } else if (hdr->num_pivots != 0u && hdr->num_pivots != 8u &&
                   hdr->num_pivots != 16u && hdr->num_pivots != 32u &&
                   hdr->num_pivots != 64u) {
            st = 2;
        }
        S->chosen_p = st;  // temporarily hold error status
    }
    __syncthreads();

    if (S->chosen_p != 0) {
        if (tid == 0) {
            if (d_matrix_status) d_matrix_status[m] = S->chosen_p;
            if (d_any_error) atomicMax(d_any_error, S->chosen_p);
        }
        return;
    }

    // 2. Verify parallel GF(2) payload CRC32.
    uint32_t computed_pcrc = 0u;
    if (tid < 32) {
        computed_pcrc = warp_parallel_crc32(payload, hdr->payload_bytes, tid);
    }
    if (tid == 0) {
        S->chosen_p = (computed_pcrc != hdr->payload_crc32) ? 1 : 0;
    }
    __syncthreads();

    if (S->chosen_p != 0) {
        if (tid == 0) {
            if (d_matrix_status) d_matrix_status[m] = 1;
            if (d_any_error) atomicMax(d_any_error, 1);
        }
        return;
    }

    // 3. Raw uncompressed fallback path.
    if ((hdr->flags & 1u) == 0u) {
        if (hdr->payload_bytes != static_cast<uint32_t>(kMatBytes)) {
            if (tid == 0) {
                if (d_matrix_status) d_matrix_status[m] = 2;
                if (d_any_error) atomicMax(d_any_error, 2);
            }
            return;
        }
        uint8_t* raw_out = reinterpret_cast<uint8_t*>(out_mat);
        for (int i = tid; i < kMatBytes; i += 128) {
            raw_out[i] = payload[i];
        }
        if (tid == 0 && d_matrix_status) {
            d_matrix_status[m] = 0;
        }
        return;
    }

    // 4. Load rANS frequency table & build O(1) 4096-entry decode LUT.
    S->freq[tid] = hdr->freq[tid];
    S->freq[tid + 128] = hdr->freq[tid + 128];
    if (tid < kRansWays) {
        S->rans_state[tid] = hdr->rans_init_state[tid];
        S->lane_len[tid] = hdr->lane_byte_len[tid];
    }
    __syncthreads();

    if (tid == 0) {
        uint16_t csum = 0u;
        for (int s = 0; s < 256; ++s) {
            S->cum[s] = csum;
            csum = static_cast<uint16_t>(csum + S->freq[s]);
        }
        uint32_t off = 0u;
        for (int l = 0; l < kRansWays; ++l) {
            S->lane_off[l] = off;
            off += S->lane_len[l];
        }
        S->total_rans_bytes = (csum == kRansProbScale && off == hdr->payload_bytes) ? 0u : 2u;
    }
    __syncthreads();

    if (S->total_rans_bytes != 0u) {
        if (tid == 0) {
            if (d_matrix_status) d_matrix_status[m] = 2;
            if (d_any_error) atomicMax(d_any_error, 2);
        }
        return;
    }

    // Populate 4096-entry LUT in parallel across 128 threads.
    for (int s = tid; s < 256; s += 128) {
        uint16_t st = S->cum[s];
        uint16_t fl = S->freq[s];
        for (uint16_t k = 0; k < fl; ++k) {
            S->lut_sym[st + k] = static_cast<uint8_t>(s);
        }
    }

    // Zero smem_u32 so 32-way decode can OR bytes into distinct words cleanly.
    uint32_t* smem_u32 = reinterpret_cast<uint32_t*>(S->mat);
    for (int r = 0; r < kMatDim; ++r) {
        smem_u32[swiz_idx(r, tid)] = 0u;
    }
    __syncthreads();

    // 5. 32-way warp-parallel 12-bit rANS decode (warp 0).
    if (tid < kRansWays) {
        const int lane = tid;
        const uint8_t* lane_start = payload + S->lane_off[lane];
        const uint8_t* ptr = lane_start + S->lane_len[lane];
        uint32_t x = S->rans_state[lane];

        for (int t = 0; t < kLaneSyms; ++t) {
            uint32_t slot = x & (kRansProbScale - 1u);
            uint8_t sym = S->lut_sym[slot];
            uint32_t f = S->freq[sym];
            uint32_t start = S->cum[sym];
            x = f * (x >> kRansProbBits) + slot - start;
            while (x < kRansL && ptr > lane_start) {
                x = (x << 8) | static_cast<uint32_t>(*(--ptr));
            }
            int b = lane + t * kRansWays;
            int byte_lane = b >> 14;
            int elem_idx = b & (kMatElems - 1);
            int r = elem_idx >> 7;
            int c = elem_idx & 127;
            smem_u32[swiz_idx(r, c)] |= (static_cast<uint32_t>(sym) << (byte_lane * 8));
        }
    }
    __syncthreads();

    // 6. Reconstruct exact FP32 matrix via inverse zigzag + P-pivot low-rank predictor.
    const int P = static_cast<int>(hdr->num_pivots);
    if (P == 0) {
        for (int r = 0; r < kMatDim; ++r) {
            uint32_t zz = smem_u32[swiz_idx(r, tid)];
            out_mat[r * kMatDim + tid] = ordered_u32_to_float(zigzag_decode_u32(zz));
        }
    } else {
        // Reconstruct pivot region (r < P || c < P) in-place into SMEM and write to out_mat.
        for (int r = 0; r < kMatDim; ++r) {
            if (r < P || tid < P) {
                uint32_t zz = smem_u32[swiz_idx(r, tid)];
                float val = ordered_u32_to_float(zigzag_decode_u32(zz));
                S->mat[swiz_idx(r, tid)] = val;
                out_mat[r * kMatDim + tid] = val;
            }
        }
        __syncthreads();

        // Run bit-identical P-pivot MGS on SMEM rows 0..P-1.
        mgs_orthonormalize_pivots(S->mat, S->pivot_active, S->reduce, P, 1e-8f, tid);

        // Reconstruct predicted region (r >= P, c >= P).
        if (tid >= P) {
            for (int r = P; r < kMatDim; ++r) {
                float pred = compute_lowrank_pred(S->mat, S->pivot_active, P, r, tid);
                uint32_t zz = smem_u32[swiz_idx(r, tid)];
                uint32_t ord = float_to_ordered_u32(pred) + zigzag_decode_u32(zz);
                out_mat[r * kMatDim + tid] = ordered_u32_to_float(ord);
            }
        }
    }

    if (tid == 0 && d_matrix_status) {
        d_matrix_status[m] = 0;
    }
}

}  // namespace

extern "C" {

es_status_t es_gdn_state_lossless_encode_f32(
    const float* d_states,
    void* d_packets,
    uint32_t* d_packet_sizes,
    int32_t num_matrices,
    int32_t packet_stride_bytes,
    es_stream_t stream)
{
    if (!d_states || !d_packets || num_matrices <= 0 || packet_stride_bytes < kMinPacketStride) {
        return ES_ERR_INVALID_ARG;
    }

    const size_t smem_bytes = sizeof(CodecSmem);
    cudaError_t attr_err = cudaFuncSetAttribute(
        gdn_lossless_encode_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes));
    if (attr_err != cudaSuccess) {
        return ES_ERR_CUDA;
    }

    gdn_lossless_encode_kernel<<<num_matrices, 128, smem_bytes, reinterpret_cast<cudaStream_t>(stream)>>>(
        d_states,
        reinterpret_cast<uint8_t*>(d_packets),
        d_packet_sizes,
        packet_stride_bytes);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_gdn_state_lossless_decode_f32(
    const void* d_packets,
    float* d_states_out,
    int32_t* d_matrix_status,
    int32_t num_matrices,
    int32_t packet_stride_bytes,
    int32_t verify_crc_sync,
    es_stream_t stream)
{
    if (!d_packets || !d_states_out || num_matrices <= 0 || packet_stride_bytes < kMinPacketStride) {
        return ES_ERR_INVALID_ARG;
    }

    const size_t smem_bytes = sizeof(CodecSmem);
    cudaError_t attr_err = cudaFuncSetAttribute(
        gdn_lossless_decode_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes));
    if (attr_err != cudaSuccess) {
        return ES_ERR_CUDA;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    int32_t* d_any_err = nullptr;
    if (verify_crc_sync != 0) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cu_stream, &cap_st) != cudaSuccess ||
            cap_st != cudaStreamCaptureStatusNone) {
            (void)cudaGetLastError();
            return ES_ERR_CUDA;
        }
        if (cudaMalloc(&d_any_err, sizeof(int32_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            return ES_ERR_CUDA;
        }
        if (cudaMemsetAsync(d_any_err, 0, sizeof(int32_t), cu_stream) != cudaSuccess) {
            (void)cudaGetLastError();
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(cu_stream, &cap_st) == cudaSuccess &&
                cap_st == cudaStreamCaptureStatusNone &&
                cudaStreamSynchronize(cu_stream) == cudaSuccess) {
                (void)cudaFree(d_any_err);
            }
            (void)cudaGetLastError();
            return ES_ERR_CUDA;
        }
    }

    gdn_lossless_decode_kernel<<<num_matrices, 128, smem_bytes, cu_stream>>>(
        reinterpret_cast<const uint8_t*>(d_packets),
        d_states_out,
        d_matrix_status,
        d_any_err,
        packet_stride_bytes);
    if (cudaGetLastError() != cudaSuccess) {
        if (d_any_err) {
            // Drain the queued zero-init cudaMemsetAsync before releasing d_any_err.
            cudaError_t sync_err = cudaStreamSynchronize(cu_stream);
            if (sync_err == cudaSuccess) {
                cudaError_t free_err = cudaFree(d_any_err);
                if (free_err != cudaSuccess) {
                    fprintf(stderr, "es_gdn_state_lossless_decode_f32: cudaFree(d_any_err) failed: %s\n",
                            cudaGetErrorString(free_err));
                }
            } else {
                fprintf(stderr, "es_gdn_state_lossless_decode_f32: cudaStreamSynchronize failed before freeing d_any_err: %s\n",
                        cudaGetErrorString(sync_err));
            }
        }
        return ES_ERR_CUDA;
    }

    if (verify_crc_sync != 0) {
        int32_t h_err = 0;
        cudaError_t e1 = cudaMemcpyAsync(&h_err, d_any_err, sizeof(int32_t), cudaMemcpyDeviceToHost, cu_stream);
        cudaError_t e2 = cudaStreamSynchronize(cu_stream);
        cudaFree(d_any_err);
        if (e1 != cudaSuccess || e2 != cudaSuccess) {
            return ES_ERR_CUDA;
        }
        if (h_err != 0) {
            return ES_ERR_INVALID_ARG;
        }
    }
    return ES_OK;
}

}  // extern "C"
