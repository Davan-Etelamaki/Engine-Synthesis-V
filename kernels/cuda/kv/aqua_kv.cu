#include "es_kernels/kv_cache.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __constant__ float kAquaLm2Centroids[4] = {
    -1.5104f, -0.4528f, 0.4528f, 1.5104f
};

__device__ __constant__ float kAquaLm2Thresholds[3] = {
    -0.9816f, 0.0f, 0.9816f
};

constexpr uint64_t kAquaRhtDefaultSeed = 0x9e3779b97f4a7c15ULL;

__device__ __forceinline__ float aqua_rademacher_sign(uint64_t seed, int32_t elem_in_group) {
  uint64_t z = seed ^ ((uint64_t)(uint32_t)elem_in_group * 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z = z ^ (z >> 31);
  return (z & 1ULL) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void had_4_inreg(float& v0, float& v1, float& v2, float& v3) {
  const float a0 = v0 + v1;
  const float a1 = v0 - v1;
  const float a2 = v2 + v3;
  const float a3 = v2 - v3;
  v0 = a0 + a2;
  v1 = a1 + a3;
  v2 = a0 - a2;
  v3 = a1 - a3;
}

__device__ __forceinline__ void had_8_subgroup(
    float& v0, float& v1, float& v2, float& v3, unsigned mask, int32_t sub_lane) {
  #pragma unroll
  for (int32_t delta = 1; delta <= 4; delta <<= 1) {
    const float o0 = __shfl_xor_sync(mask, v0, delta);
    const float o1 = __shfl_xor_sync(mask, v1, delta);
    const float o2 = __shfl_xor_sync(mask, v2, delta);
    const float o3 = __shfl_xor_sync(mask, v3, delta);
    const bool hi = (sub_lane & delta) != 0;
    v0 = hi ? (o0 - v0) : (v0 + o0);
    v1 = hi ? (o1 - v1) : (v1 + o1);
    v2 = hi ? (o2 - v2) : (v2 + o2);
    v3 = hi ? (o3 - v3) : (v3 + o3);
  }
}

__device__ __forceinline__ uint8_t aqua_lm2_quant_val(float x) {
  if (x < kAquaLm2Thresholds[0]) return 0;
  if (x < kAquaLm2Thresholds[1]) return 1;
  if (x < kAquaLm2Thresholds[2]) return 2;
  return 3;
}

__global__ void aqua_kv_predict_f16_kernel(
    const half* __restrict__ x_a,
    const half* __restrict__ x_b,
    const half* __restrict__ weight,
    const half* __restrict__ bias,
    half* __restrict__ out,
    int32_t num_tokens,
    int32_t d_in_a,
    int32_t d_in_b,
    int32_t d_out) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t total = num_tokens * d_out;
  if (idx >= total) return;

  const int32_t t = idx / d_out;
  const int32_t j = idx % d_out;
  float acc = bias ? __half2float(bias[j]) : 0.0f;

  const half* xa_row = x_a + (int64_t)t * d_in_a;
  if ((d_in_a & 1) == 0) {
    const half2* xa2 = reinterpret_cast<const half2*>(xa_row);
    const int32_t pairs = d_in_a >> 1;
    for (int32_t p = 0; p < pairs; ++p) {
      const half2 xv = xa2[p];
      const int32_t i = p << 1;
      acc += __low2float(xv) * __half2float(weight[(int64_t)i * d_out + j]);
      acc += __high2float(xv) * __half2float(weight[(int64_t)(i + 1) * d_out + j]);
    }
  } else {
    for (int32_t i = 0; i < d_in_a; ++i) {
      acc += __half2float(xa_row[i]) * __half2float(weight[(int64_t)i * d_out + j]);
    }
  }

  if (x_b != nullptr && d_in_b > 0) {
    const half* xb_row = x_b + (int64_t)t * d_in_b;
    if ((d_in_b & 1) == 0) {
      const half2* xb2 = reinterpret_cast<const half2*>(xb_row);
      const int32_t pairs = d_in_b >> 1;
      for (int32_t p = 0; p < pairs; ++p) {
        const half2 xv = xb2[p];
        const int32_t i = p << 1;
        acc += __low2float(xv) * __half2float(weight[(int64_t)(d_in_a + i) * d_out + j]);
        acc += __high2float(xv) * __half2float(weight[(int64_t)(d_in_a + i + 1) * d_out + j]);
      }
    } else {
      for (int32_t i = 0; i < d_in_b; ++i) {
        const int64_t w_row = (int64_t)(d_in_a + i) * d_out + j;
        acc += __half2float(xb_row[i]) * __half2float(weight[w_row]);
      }
    }
  }
  out[idx] = __float2half(acc);
}

// Fast path: group_size == 32, total_elems % 32 == 0.
// 1 warp = 4 groups of 32 (8-lane subgroup per group, 4 consecutive elements/lane).
__global__ void aqua_kv_quant_residual_2bit_g32_kernel(
    const half* __restrict__ y,
    const half* __restrict__ y_pred,
    uint8_t* __restrict__ out_codes,
    float* __restrict__ out_scales,
    half* __restrict__ out_rec,
    int32_t num_groups,
    int32_t use_lloyd_max) {
  const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t warp_id = tid >> 5;
  const int32_t lane_id = tid & 31;
  const int32_t sub_id = lane_id >> 3;
  const int32_t sub_lane = lane_id & 7;
  const int32_t g = warp_id * 4 + sub_id;
  if (g >= num_groups) return;

  const unsigned mask = 0xffu << (sub_id * 8);
  const int32_t base = g * 32 + sub_lane * 4;

  const half2 y01 = *reinterpret_cast<const half2*>(y + base);
  const half2 y23 = *reinterpret_cast<const half2*>(y + base + 2);
  const half2 p01 = *reinterpret_cast<const half2*>(y_pred + base);
  const half2 p23 = *reinterpret_cast<const half2*>(y_pred + base + 2);

  const float p0 = __low2float(p01);
  const float p1 = __high2float(p01);
  const float p2 = __low2float(p23);
  const float p3 = __high2float(p23);

  float r0 = __low2float(y01) - p0;
  float r1 = __high2float(y01) - p1;
  float r2 = __low2float(y23) - p2;
  float r3 = __high2float(y23) - p3;

  if (use_lloyd_max) {
    const int32_t e0 = sub_lane * 4;
    const float s0 = aqua_rademacher_sign(kAquaRhtDefaultSeed, e0 + 0);
    const float s1 = aqua_rademacher_sign(kAquaRhtDefaultSeed, e0 + 1);
    const float s2 = aqua_rademacher_sign(kAquaRhtDefaultSeed, e0 + 2);
    const float s3 = aqua_rademacher_sign(kAquaRhtDefaultSeed, e0 + 3);

    r0 *= s0;
    r1 *= s1;
    r2 *= s2;
    r3 *= s3;
    had_4_inreg(r0, r1, r2, r3);
    had_8_subgroup(r0, r1, r2, r3, mask, sub_lane);
    const float inv_sqrt32 = rsqrtf(32.0f);
    r0 *= inv_sqrt32;
    r1 *= inv_sqrt32;
    r2 *= inv_sqrt32;
    r3 *= inv_sqrt32;

    float sq = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
    sq += __shfl_xor_sync(mask, sq, 1);
    sq += __shfl_xor_sync(mask, sq, 2);
    sq += __shfl_xor_sync(mask, sq, 4);
    const float rms = sqrtf(sq * (1.0f / 32.0f));
    const float scale = (rms > 1e-8f) ? rms : 1.0f;
    const float inv = 1.0f / scale;
    if (sub_lane == 0) {
      out_scales[g] = scale;
    }

    const uint8_t c0 = aqua_lm2_quant_val(r0 * inv);
    const uint8_t c1 = aqua_lm2_quant_val(r1 * inv);
    const uint8_t c2 = aqua_lm2_quant_val(r2 * inv);
    const uint8_t c3 = aqua_lm2_quant_val(r3 * inv);
    out_codes[g * 8 + sub_lane] = (uint8_t)(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));

    if (out_rec != nullptr) {
      float d0 = kAquaLm2Centroids[c0] * scale;
      float d1 = kAquaLm2Centroids[c1] * scale;
      float d2 = kAquaLm2Centroids[c2] * scale;
      float d3 = kAquaLm2Centroids[c3] * scale;
      had_4_inreg(d0, d1, d2, d3);
      had_8_subgroup(d0, d1, d2, d3, mask, sub_lane);
      d0 = d0 * inv_sqrt32 * s0 + p0;
      d1 = d1 * inv_sqrt32 * s1 + p1;
      d2 = d2 * inv_sqrt32 * s2 + p2;
      d3 = d3 * inv_sqrt32 * s3 + p3;
      *reinterpret_cast<half2*>(out_rec + base) = __floats2half2_rn(d0, d1);
      *reinterpret_cast<half2*>(out_rec + base + 2) = __floats2half2_rn(d2, d3);
    }
  } else {
    float vmin = fminf(fminf(r0, r1), fminf(r2, r3));
    float vmax = fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
    vmin = fminf(vmin, __shfl_xor_sync(mask, vmin, 1));
    vmin = fminf(vmin, __shfl_xor_sync(mask, vmin, 2));
    vmin = fminf(vmin, __shfl_xor_sync(mask, vmin, 4));
    vmax = fmaxf(vmax, __shfl_xor_sync(mask, vmax, 1));
    vmax = fmaxf(vmax, __shfl_xor_sync(mask, vmax, 2));
    vmax = fmaxf(vmax, __shfl_xor_sync(mask, vmax, 4));

    const float span = vmax - vmin;
    const float step = (span > 1e-8f) ? (span / 3.0f) : 0.0f;
    if (sub_lane == 0) {
      out_scales[g * 2] = vmin;
      out_scales[g * 2 + 1] = step;
    }

    auto q_u2 = [&](float v) -> uint8_t {
      if (step <= 0.0f) return 0;
      int32_t q = (int32_t)llroundf((v - vmin) / step);
      if (q < 0) q = 0;
      else if (q > 3) q = 3;
      return (uint8_t)q;
    };
    const uint8_t c0 = q_u2(r0);
    const uint8_t c1 = q_u2(r1);
    const uint8_t c2 = q_u2(r2);
    const uint8_t c3 = q_u2(r3);
    out_codes[g * 8 + sub_lane] = (uint8_t)(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));

    if (out_rec != nullptr) {
      *reinterpret_cast<half2*>(out_rec + base) =
          __floats2half2_rn(p0 + vmin + (float)c0 * step, p1 + vmin + (float)c1 * step);
      *reinterpret_cast<half2*>(out_rec + base + 2) =
          __floats2half2_rn(p2 + vmin + (float)c2 * step, p3 + vmin + (float)c3 * step);
    }
  }
}

__global__ void aqua_kv_dequant_reconstruct_f16_g32_kernel(
    const uint8_t* __restrict__ codes,
    const float* __restrict__ scales,
    const half* __restrict__ y_pred,
    half* __restrict__ out_rec,
    int32_t num_groups,
    int32_t use_lloyd_max) {
  const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t warp_id = tid >> 5;
  const int32_t lane_id = tid & 31;
  const int32_t sub_id = lane_id >> 3;
  const int32_t sub_lane = lane_id & 7;
  const int32_t g = warp_id * 4 + sub_id;
  if (g >= num_groups) return;

  const unsigned mask = 0xffu << (sub_id * 8);
  const int32_t base = g * 32 + sub_lane * 4;
  const uint8_t packed = codes[g * 8 + sub_lane];
  const uint8_t c0 = packed & 0x03;
  const uint8_t c1 = (packed >> 2) & 0x03;
  const uint8_t c2 = (packed >> 4) & 0x03;
  const uint8_t c3 = (packed >> 6) & 0x03;

  float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
  if (y_pred != nullptr) {
    const half2 p01 = *reinterpret_cast<const half2*>(y_pred + base);
    const half2 p23 = *reinterpret_cast<const half2*>(y_pred + base + 2);
    p0 = __low2float(p01);
    p1 = __high2float(p01);
    p2 = __low2float(p23);
    p3 = __high2float(p23);
  }

  float d0, d1, d2, d3;
  if (use_lloyd_max) {
    const float scale = scales[g];
    d0 = kAquaLm2Centroids[c0] * scale;
    d1 = kAquaLm2Centroids[c1] * scale;
    d2 = kAquaLm2Centroids[c2] * scale;
    d3 = kAquaLm2Centroids[c3] * scale;
    had_4_inreg(d0, d1, d2, d3);
    had_8_subgroup(d0, d1, d2, d3, mask, sub_lane);
    const float inv_sqrt32 = rsqrtf(32.0f);
    const int32_t e0 = sub_lane * 4;
    d0 = d0 * inv_sqrt32 * aqua_rademacher_sign(kAquaRhtDefaultSeed, e0 + 0) + p0;
    d1 = d1 * inv_sqrt32 * aqua_rademacher_sign(kAquaRhtDefaultSeed, e0 + 1) + p1;
    d2 = d2 * inv_sqrt32 * aqua_rademacher_sign(kAquaRhtDefaultSeed, e0 + 2) + p2;
    d3 = d3 * inv_sqrt32 * aqua_rademacher_sign(kAquaRhtDefaultSeed, e0 + 3) + p3;
  } else {
    const float vmin = scales[g * 2];
    const float step = scales[g * 2 + 1];
    d0 = p0 + vmin + (float)c0 * step;
    d1 = p1 + vmin + (float)c1 * step;
    d2 = p2 + vmin + (float)c2 * step;
    d3 = p3 + vmin + (float)c3 * step;
  }

  *reinterpret_cast<half2*>(out_rec + base) = __floats2half2_rn(d0, d1);
  *reinterpret_cast<half2*>(out_rec + base + 2) = __floats2half2_rn(d2, d3);
}

__global__ void aqua_kv_quant_residual_2bit_kernel(
    const half* __restrict__ y,
    const half* __restrict__ y_pred,
    uint8_t* __restrict__ out_codes,
    float* __restrict__ out_scales,
    half* __restrict__ out_rec,
    int32_t total_elems,
    int32_t group_size,
    int32_t use_lloyd_max) {
  const int32_t g = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t num_groups = (total_elems + group_size - 1) / group_size;
  if (g >= num_groups) return;

  const int32_t start = g * group_size;
  const int32_t end = (start + group_size < total_elems) ? (start + group_size) : total_elems;
  const int32_t count = end - start;

  if (use_lloyd_max) {
    float sq = 0.0f;
    for (int32_t i = start; i < end; ++i) {
      const float r = __half2float(y[i]) - __half2float(y_pred[i]);
      sq += r * r;
    }
    const float rms = sqrtf(sq / (float)count);
    const float scale = (rms > 1e-8f) ? rms : 1.0f;
    const float inv = 1.0f / scale;
    out_scales[g] = scale;

    for (int32_t i = start; i < end; i += 4) {
      uint8_t packed = 0;
      for (int32_t lane = 0; lane < 4 && (i + lane) < end; ++lane) {
        const int32_t idx = i + lane;
        const float yp = __half2float(y_pred[idx]);
        const float r = (__half2float(y[idx]) - yp) * inv;
        uint8_t c = 3;
        if (r < kAquaLm2Thresholds[0]) c = 0;
        else if (r < kAquaLm2Thresholds[1]) c = 1;
        else if (r < kAquaLm2Thresholds[2]) c = 2;
        packed |= (uint8_t)(c << (lane * 2));
        if (out_rec != nullptr) {
          out_rec[idx] = __float2half(yp + kAquaLm2Centroids[c] * scale);
        }
      }
      out_codes[i >> 2] = packed;
    }
  } else {
    float vmin = __half2float(y[start]) - __half2float(y_pred[start]);
    float vmax = vmin;
    for (int32_t i = start + 1; i < end; ++i) {
      const float r = __half2float(y[i]) - __half2float(y_pred[i]);
      if (r < vmin) vmin = r;
      if (r > vmax) vmax = r;
    }
    const float span = vmax - vmin;
    const float step = (span > 1e-8f) ? (span / 3.0f) : 0.0f;
    out_scales[g * 2] = vmin;
    out_scales[g * 2 + 1] = step;

    for (int32_t i = start; i < end; i += 4) {
      uint8_t packed = 0;
      for (int32_t lane = 0; lane < 4 && (i + lane) < end; ++lane) {
        const int32_t idx = i + lane;
        const float yp = __half2float(y_pred[idx]);
        const float r = __half2float(y[idx]) - yp;
        int32_t q = 0;
        if (step > 0.0f) {
          q = (int32_t)llroundf((r - vmin) / step);
          if (q < 0) q = 0;
          else if (q > 3) q = 3;
        }
        packed |= (uint8_t)((uint8_t)q << (lane * 2));
        if (out_rec != nullptr) {
          out_rec[idx] = __float2half(yp + vmin + (float)q * step);
        }
      }
      out_codes[i >> 2] = packed;
    }
  }
}

__global__ void aqua_kv_dequant_reconstruct_f16_kernel(
    const uint8_t* __restrict__ codes,
    const float* __restrict__ scales,
    const half* __restrict__ y_pred,
    half* __restrict__ out_rec,
    int32_t total_elems,
    int32_t group_size,
    int32_t use_lloyd_max) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_elems) return;

  const int32_t g = idx / group_size;
  const uint8_t c = (codes[idx >> 2] >> ((idx & 3) * 2)) & 0x03;
  const float yp = y_pred ? __half2float(y_pred[idx]) : 0.0f;
  float r_dq = 0.0f;
  if (use_lloyd_max) {
    r_dq = kAquaLm2Centroids[c] * scales[g];
  } else {
    r_dq = scales[g * 2] + (float)c * scales[g * 2 + 1];
  }
  out_rec[idx] = __float2half(yp + r_dq);
}

__global__ void aqua_kv_anchor_4bit_quant_f16_kernel(
    const half* __restrict__ y,
    uint8_t* __restrict__ out_codes,
    float* __restrict__ out_scales,
    float* __restrict__ out_mins,
    int32_t total_elems,
    int32_t group_size) {
  const int32_t g = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t num_groups = (total_elems + group_size - 1) / group_size;
  if (g >= num_groups) return;

  const int32_t start = g * group_size;
  const int32_t end = (start + group_size < total_elems) ? (start + group_size) : total_elems;

  if (out_mins != nullptr) {
    float vmin = __half2float(y[start]);
    float vmax = vmin;
    for (int32_t i = start + 1; i < end; ++i) {
      const float v = __half2float(y[i]);
      if (v < vmin) vmin = v;
      if (v > vmax) vmax = v;
    }
    const float span = vmax - vmin;
    const float step = (span > 1e-8f) ? (span / 15.0f) : 0.0f;
    out_scales[g] = step;
    out_mins[g] = vmin;

    for (int32_t i = start; i < end; i += 2) {
      uint8_t packed = 0;
      for (int32_t lane = 0; lane < 2 && (i + lane) < end; ++lane) {
        const float v = __half2float(y[i + lane]);
        int32_t q = 0;
        if (step > 0.0f) {
          q = (int32_t)llroundf((v - vmin) / step);
          if (q < 0) q = 0;
          else if (q > 15) q = 15;
        }
        packed |= (uint8_t)(((uint8_t)q & 0x0f) << (lane * 4));
      }
      out_codes[i >> 1] = packed;
    }
  } else {
    float absmax = 0.0f;
    for (int32_t i = start; i < end; ++i) {
      const float a = fabsf(__half2float(y[i]));
      if (a > absmax) absmax = a;
    }
    const float scale = (absmax > 1e-8f) ? (absmax / 7.0f) : 1.0f;
    const float inv = 1.0f / scale;
    out_scales[g] = scale;

    for (int32_t i = start; i < end; i += 2) {
      uint8_t packed = 0;
      for (int32_t lane = 0; lane < 2 && (i + lane) < end; ++lane) {
        const float v = __half2float(y[i + lane]);
        int32_t q = (int32_t)llroundf(v * inv);
        if (q < -7) q = -7;
        else if (q > 7) q = 7;
        const uint8_t nib = (uint8_t)(q + 8) & 0x0f;
        packed |= (uint8_t)(nib << (lane * 4));
      }
      out_codes[i >> 1] = packed;
    }
  }
}

__global__ void aqua_kv_anchor_4bit_dequant_f16_kernel(
    const uint8_t* __restrict__ codes,
    const float* __restrict__ scales,
    const float* __restrict__ mins,
    half* __restrict__ out_y,
    int32_t total_elems,
    int32_t group_size) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_elems) return;

  const int32_t g = idx / group_size;
  const uint8_t nib = (codes[idx >> 1] >> ((idx & 1) * 4)) & 0x0f;
  float val = 0.0f;
  if (mins != nullptr) {
    val = mins[g] + (float)nib * scales[g];
  } else {
    val = (float)((int32_t)nib - 8) * scales[g];
  }
  out_y[idx] = __float2half(val);
}

// Fused linear prediction + inverse-RHT 2-bit residual dequantize in a single HBM output pass.
// Fast path: group_size == 32, d_out % 32 == 0.
__global__ void aqua_kv_fused_predict_dequant_f16_g32_kernel(
    const half* __restrict__ x_prev,
    const half* __restrict__ weight,
    const half* __restrict__ bias,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ scales,
    const float* __restrict__ mins,
    half* __restrict__ out_rec,
    int32_t num_tokens,
    int32_t d_in,
    int32_t d_out,
    int32_t mode) {
  const int32_t groups_per_tok = d_out >> 5;
  const int32_t num_groups = num_tokens * groups_per_tok;
  const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t warp_id = tid >> 5;
  const int32_t lane_id = tid & 31;
  const int32_t sub_id = lane_id >> 3;
  const int32_t sub_lane = lane_id & 7;
  const int32_t g = warp_id * 4 + sub_id;
  if (g >= num_groups) return;

  const unsigned mask = 0xffu << (sub_id * 8);
  const int32_t t = g / groups_per_tok;
  const int32_t g_tok = g - t * groups_per_tok;
  const int32_t d_base = g_tok * 32 + sub_lane * 4;
  const int32_t out_base = t * d_out + d_base;

  float p0 = bias ? __half2float(bias[d_base + 0]) : 0.0f;
  float p1 = bias ? __half2float(bias[d_base + 1]) : 0.0f;
  float p2 = bias ? __half2float(bias[d_base + 2]) : 0.0f;
  float p3 = bias ? __half2float(bias[d_base + 3]) : 0.0f;

  const half* x_row = x_prev + (int64_t)t * d_in;
  if ((d_in & 1) == 0) {
    const half2* x2 = reinterpret_cast<const half2*>(x_row);
    const int32_t pairs = d_in >> 1;
    for (int32_t pr = 0; pr < pairs; ++pr) {
      const half2 xv = x2[pr];
      const float x_lo = __low2float(xv);
      const float x_hi = __high2float(xv);
      const int64_t w_off0 = (int64_t)(pr << 1) * d_out + d_base;
      const int64_t w_off1 = w_off0 + d_out;
      const half2 w0_01 = *reinterpret_cast<const half2*>(weight + w_off0);
      const half2 w0_23 = *reinterpret_cast<const half2*>(weight + w_off0 + 2);
      const half2 w1_01 = *reinterpret_cast<const half2*>(weight + w_off1);
      const half2 w1_23 = *reinterpret_cast<const half2*>(weight + w_off1 + 2);
      p0 += x_lo * __low2float(w0_01) + x_hi * __low2float(w1_01);
      p1 += x_lo * __high2float(w0_01) + x_hi * __high2float(w1_01);
      p2 += x_lo * __low2float(w0_23) + x_hi * __low2float(w1_23);
      p3 += x_lo * __high2float(w0_23) + x_hi * __high2float(w1_23);
    }
  } else {
    for (int32_t i = 0; i < d_in; ++i) {
      const float xv = __half2float(x_row[i]);
      const int64_t w_off = (int64_t)i * d_out + d_base;
      const half2 w_01 = *reinterpret_cast<const half2*>(weight + w_off);
      const half2 w_23 = *reinterpret_cast<const half2*>(weight + w_off + 2);
      p0 += xv * __low2float(w_01);
      p1 += xv * __high2float(w_01);
      p2 += xv * __low2float(w_23);
      p3 += xv * __high2float(w_23);
    }
  }

  const uint8_t packed = codes[g * 8 + sub_lane];
  const uint8_t c0 = packed & 0x03;
  const uint8_t c1 = (packed >> 2) & 0x03;
  const uint8_t c2 = (packed >> 4) & 0x03;
  const uint8_t c3 = (packed >> 6) & 0x03;

  float d0, d1, d2, d3;
  if (mode != 0) {
    const float scale = scales[g];
    d0 = kAquaLm2Centroids[c0] * scale;
    d1 = kAquaLm2Centroids[c1] * scale;
    d2 = kAquaLm2Centroids[c2] * scale;
    d3 = kAquaLm2Centroids[c3] * scale;
    had_4_inreg(d0, d1, d2, d3);
    had_8_subgroup(d0, d1, d2, d3, mask, sub_lane);
    const float inv_sqrt32 = rsqrtf(32.0f);
    const int32_t e0 = sub_lane * 4;
    d0 = d0 * inv_sqrt32 * aqua_rademacher_sign(kAquaRhtDefaultSeed, e0 + 0) + p0;
    d1 = d1 * inv_sqrt32 * aqua_rademacher_sign(kAquaRhtDefaultSeed, e0 + 1) + p1;
    d2 = d2 * inv_sqrt32 * aqua_rademacher_sign(kAquaRhtDefaultSeed, e0 + 2) + p2;
    d3 = d3 * inv_sqrt32 * aqua_rademacher_sign(kAquaRhtDefaultSeed, e0 + 3) + p3;
  } else {
    const float vmin = (mins != nullptr) ? mins[g] : scales[g * 2];
    const float step = (mins != nullptr) ? scales[g] : scales[g * 2 + 1];
    d0 = p0 + vmin + (float)c0 * step;
    d1 = p1 + vmin + (float)c1 * step;
    d2 = p2 + vmin + (float)c2 * step;
    d3 = p3 + vmin + (float)c3 * step;
  }

  *reinterpret_cast<half2*>(out_rec + out_base) = __floats2half2_rn(d0, d1);
  *reinterpret_cast<half2*>(out_rec + out_base + 2) = __floats2half2_rn(d2, d3);
}

__global__ void aqua_kv_fused_predict_dequant_f16_generic_kernel(
    const half* __restrict__ x_prev,
    const half* __restrict__ weight,
    const half* __restrict__ bias,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ scales,
    const float* __restrict__ mins,
    half* __restrict__ out_rec,
    int32_t num_tokens,
    int32_t d_in,
    int32_t d_out,
    int32_t group_size,
    int32_t mode) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t total = num_tokens * d_out;
  if (idx >= total) return;

  const int32_t t = idx / d_out;
  const int32_t j = idx % d_out;
  float acc = bias ? __half2float(bias[j]) : 0.0f;
  const half* x_row = x_prev + (int64_t)t * d_in;
  for (int32_t i = 0; i < d_in; ++i) {
    acc += __half2float(x_row[i]) * __half2float(weight[(int64_t)i * d_out + j]);
  }

  const int32_t g = idx / group_size;
  const uint8_t c = (codes[idx >> 2] >> ((idx & 3) * 2)) & 0x03;
  float r_dq = 0.0f;
  if (mode != 0) {
    r_dq = kAquaLm2Centroids[c] * scales[g];
  } else {
    const float vmin = (mins != nullptr) ? mins[g] : scales[g * 2];
    const float step = (mins != nullptr) ? scales[g] : scales[g * 2 + 1];
    r_dq = vmin + (float)c * step;
  }
  out_rec[idx] = __float2half(acc + r_dq);
}

}  // namespace

extern "C" {

es_status_t es_aqua_kv_predict_f16(
    const void* x_a_f16,
    const void* x_b_f16,
    const void* weight_f16,
    const void* bias_f16,
    void* out_f16,
    int32_t num_tokens,
    int32_t d_in_a,
    int32_t d_in_b,
    int32_t d_out,
    es_stream_t stream) {
  if (!x_a_f16 || !weight_f16 || !out_f16 || num_tokens <= 0 || d_in_a <= 0 || d_out <= 0) {
    return ES_ERR_INVALID_ARG;
  }
  const int32_t total = num_tokens * d_out;
  const int32_t threads = 256;
  const int32_t blocks = (total + threads - 1) / threads;
  aqua_kv_predict_f16_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
      (const half*)x_a_f16,
      (const half*)x_b_f16,
      (const half*)weight_f16,
      (const half*)bias_f16,
      (half*)out_f16,
      num_tokens,
      d_in_a,
      d_in_b,
      d_out);
  return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_aqua_kv_quant_residual_2bit(
    const void* y_f16,
    const void* y_pred_f16,
    uint8_t* out_codes,
    float* out_scales,
    void* out_rec_f16,
    int32_t num_tokens,
    int32_t dim,
    int32_t group_size,
    int32_t use_lloyd_max,
    es_stream_t stream) {
  if (!y_f16 || !y_pred_f16 || !out_codes || !out_scales || num_tokens <= 0 || dim <= 0 ||
      group_size <= 0 || (group_size % 4) != 0) {
    return ES_ERR_INVALID_ARG;
  }
  const int32_t total = num_tokens * dim;
  if (group_size == 32 && (total % 32) == 0) {
    const int32_t num_groups = total >> 5;
    const int32_t threads = 128;  // 4 warps = 16 groups/block
    const int32_t groups_per_block = (threads >> 5) * 4;
    const int32_t blocks = (num_groups + groups_per_block - 1) / groups_per_block;
    aqua_kv_quant_residual_2bit_g32_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        (const half*)y_f16,
        (const half*)y_pred_f16,
        out_codes,
        out_scales,
        (half*)out_rec_f16,
        num_groups,
        use_lloyd_max);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
  }
  const int32_t num_groups = (total + group_size - 1) / group_size;
  const int32_t threads = 128;
  const int32_t blocks = (num_groups + threads - 1) / threads;
  aqua_kv_quant_residual_2bit_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
      (const half*)y_f16,
      (const half*)y_pred_f16,
      out_codes,
      out_scales,
      (half*)out_rec_f16,
      total,
      group_size,
      use_lloyd_max);
  return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_aqua_kv_dequant_reconstruct_f16(
    const uint8_t* codes,
    const float* scales,
    const void* y_pred_f16,
    void* out_rec_f16,
    int32_t num_tokens,
    int32_t dim,
    int32_t group_size,
    int32_t use_lloyd_max,
    es_stream_t stream) {
  if (!codes || !scales || !out_rec_f16 || num_tokens <= 0 || dim <= 0 ||
      group_size <= 0 || (group_size % 4) != 0) {
    return ES_ERR_INVALID_ARG;
  }
  const int32_t total = num_tokens * dim;
  if (group_size == 32 && (total % 32) == 0) {
    const int32_t num_groups = total >> 5;
    const int32_t threads = 128;
    const int32_t groups_per_block = (threads >> 5) * 4;
    const int32_t blocks = (num_groups + groups_per_block - 1) / groups_per_block;
    aqua_kv_dequant_reconstruct_f16_g32_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        codes,
        scales,
        (const half*)y_pred_f16,
        (half*)out_rec_f16,
        num_groups,
        use_lloyd_max);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
  }
  const int32_t threads = 256;
  const int32_t blocks = (total + threads - 1) / threads;
  aqua_kv_dequant_reconstruct_f16_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
      codes,
      scales,
      (const half*)y_pred_f16,
      (half*)out_rec_f16,
      total,
      group_size,
      use_lloyd_max);
  return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_aqua_kv_anchor_4bit_quant_f16(
    const void* y_f16,
    uint8_t* out_codes,
    float* out_scales,
    float* out_mins,
    int32_t num_tokens,
    int32_t dim,
    int32_t group_size,
    es_stream_t stream) {
  if (!y_f16 || !out_codes || !out_scales || num_tokens <= 0 || dim <= 0 ||
      group_size <= 0 || (group_size % 2) != 0) {
    return ES_ERR_INVALID_ARG;
  }
  const int32_t total = num_tokens * dim;
  const int32_t num_groups = (total + group_size - 1) / group_size;
  const int32_t threads = 128;
  const int32_t blocks = (num_groups + threads - 1) / threads;
  aqua_kv_anchor_4bit_quant_f16_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
      (const half*)y_f16,
      out_codes,
      out_scales,
      out_mins,
      total,
      group_size);
  return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_aqua_kv_anchor_4bit_dequant_f16(
    const uint8_t* codes,
    const float* scales,
    const float* mins,
    void* out_y_f16,
    int32_t num_tokens,
    int32_t dim,
    int32_t group_size,
    es_stream_t stream) {
  if (!codes || !scales || !out_y_f16 || num_tokens <= 0 || dim <= 0 ||
      group_size <= 0 || (group_size % 2) != 0) {
    return ES_ERR_INVALID_ARG;
  }
  const int32_t total = num_tokens * dim;
  const int32_t threads = 256;
  const int32_t blocks = (total + threads - 1) / threads;
  aqua_kv_anchor_4bit_dequant_f16_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
      codes,
      scales,
      mins,
      (half*)out_y_f16,
      total,
      group_size);
  return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_aqua_kv_fused_predict_dequant_f16(
    const void* x_prev_f16,
    const void* weight_f16,
    const void* bias_f16,
    const uint8_t* codes,
    const float* scales,
    const float* mins,
    void* out_rec_f16,
    int32_t num_tokens,
    int32_t d_in,
    int32_t d_out,
    int32_t group_size,
    int32_t mode,
    es_stream_t stream) {
  if (!x_prev_f16 || !weight_f16 || !codes || !scales || !out_rec_f16 ||
      num_tokens <= 0 || d_in <= 0 || d_out <= 0 || group_size <= 0 || (group_size % 4) != 0) {
    return ES_ERR_INVALID_ARG;
  }
  if (group_size == 32 && (d_out % 32) == 0) {
    const int32_t num_groups = num_tokens * (d_out >> 5);
    const int32_t threads = 128;
    const int32_t groups_per_block = (threads >> 5) * 4;
    const int32_t blocks = (num_groups + groups_per_block - 1) / groups_per_block;
    aqua_kv_fused_predict_dequant_f16_g32_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        (const half*)x_prev_f16,
        (const half*)weight_f16,
        (const half*)bias_f16,
        codes,
        scales,
        mins,
        (half*)out_rec_f16,
        num_tokens,
        d_in,
        d_out,
        mode);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
  }
  const int32_t total = num_tokens * d_out;
  const int32_t threads = 256;
  const int32_t blocks = (total + threads - 1) / threads;
  aqua_kv_fused_predict_dequant_f16_generic_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
      (const half*)x_prev_f16,
      (const half*)weight_f16,
      (const half*)bias_f16,
      codes,
      scales,
      mins,
      (half*)out_rec_f16,
      num_tokens,
      d_in,
      d_out,
      group_size,
      mode);
  return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
