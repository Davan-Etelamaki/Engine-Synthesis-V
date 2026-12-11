#include "gemv/gemv_exl3_fast_kernel.cuh"

namespace es_internal {

cudaError_t launch_exl3_fast_wk16_small(
    int32_t rows_tmpl,
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t bits, int32_t cb,
    float* splitk_out)
{
    switch (rows_tmpl) {
        case 1: return launch_exl3_fast_bits<16, 1, false>(grid, block, stream, X, B32, suh, Y, rows, k_dim, n_dim, bits, cb, splitk_out);
        case 2: return launch_exl3_fast_bits<16, 2, false>(grid, block, stream, X, B32, suh, Y, rows, k_dim, n_dim, bits, cb, splitk_out);
        case 4: return launch_exl3_fast_bits<16, 4, false>(grid, block, stream, X, B32, suh, Y, rows, k_dim, n_dim, bits, cb, splitk_out);
        default: return cudaErrorInvalidValue;
    }
}

}  // namespace es_internal
