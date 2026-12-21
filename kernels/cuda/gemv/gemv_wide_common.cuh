#pragma once
#include "gemv/gemv_common.cuh"
#include "common/es_l2_hint.cuh"
#include "gemv/gemv_wide_decode.cuh"
#include "gemv/gemv_wide_tiles.cuh"
#include "gemv/gemv_wide_epilogue.cuh"

namespace es_internal {

inline constexpr int WIDE_SPLITK_MAX = 32;
inline constexpr size_t WIDE_SPLITK_BUF_CAP = (size_t)WIDE_SPLITK_MAX * 16384;
inline constexpr int32_t WIDE_SPLITK_DONE_CAP = 512;

bool get_wide_splitk_ptrs(cudaStream_t stream, float** partials_out, int32_t** done_out);

}  // namespace es_internal
