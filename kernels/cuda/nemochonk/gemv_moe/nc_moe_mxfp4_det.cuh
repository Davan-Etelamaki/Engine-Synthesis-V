// Shared deterministic partial-store and det_tree8 reduction helpers for NemoChonk MXFP4 MoE W2 kernels.
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace es_nc_mxfp4 {

__device__ __forceinline__ void nc_mxfp4_store_det_f32(float* dst, int64_t idx, float val) {
    dst[idx] = val;
}

__device__ __forceinline__ float2 nc_mxfp4_add_f2(float2 a, float2 b) {
    return make_float2(a.x + b.x, a.y + b.y);
}

__device__ __forceinline__ float4 nc_mxfp4_add_f4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

// Balanced 8-wide pairwise binary-tree helpers (zero atomics, zero SMEM, fixed FP32 order).
__device__ __forceinline__ float nc_mxfp4_det_tree8_f32(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7) {
    const float lo = (v0 + v1) + (v2 + v3);
    const float hi = (v4 + v5) + (v6 + v7);
    return lo + hi;
}

__device__ __forceinline__ float2 nc_mxfp4_det_tree8_f2(
    float2 v0, float2 v1, float2 v2, float2 v3,
    float2 v4, float2 v5, float2 v6, float2 v7) {
    const float2 lo = nc_mxfp4_add_f2(nc_mxfp4_add_f2(v0, v1), nc_mxfp4_add_f2(v2, v3));
    const float2 hi = nc_mxfp4_add_f2(nc_mxfp4_add_f2(v4, v5), nc_mxfp4_add_f2(v6, v7));
    return nc_mxfp4_add_f2(lo, hi);
}

__device__ __forceinline__ float4 nc_mxfp4_det_tree8_f4(
    float4 v0, float4 v1, float4 v2, float4 v3,
    float4 v4, float4 v5, float4 v6, float4 v7) {
    const float4 lo = nc_mxfp4_add_f4(nc_mxfp4_add_f4(v0, v1), nc_mxfp4_add_f4(v2, v3));
    const float4 hi = nc_mxfp4_add_f4(nc_mxfp4_add_f4(v4, v5), nc_mxfp4_add_f4(v6, v7));
    return nc_mxfp4_add_f4(lo, hi);
}

}  // namespace es_nc_mxfp4
