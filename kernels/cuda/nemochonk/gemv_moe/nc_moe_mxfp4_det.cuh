// Shared deterministic partial-store helper for NemoChonk MXFP4 MoE W2 kernels.
#pragma once

#include <stdint.h>

namespace es_nc_mxfp4 {

__device__ __forceinline__ void nc_mxfp4_store_det_f32(float* dst, int64_t idx, float val) {
    dst[idx] = val;
}

}  // namespace es_nc_mxfp4
