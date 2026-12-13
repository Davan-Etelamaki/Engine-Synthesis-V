#include "gemv/gemv_common.cuh"
#include "gemv/gemv_wide_common.cuh"
#include <stdlib.h>

extern "C" int32_t es_get_prefill_nvfp4_enabled(void);

namespace es_internal {
bool es_exl3_try_nvfp4_prefill(
    const half* x, const uint32_t* trellis, const half* suh, const half* svh, half* y,
    int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bits_per_weight, int32_t codebook_id,
    cudaStream_t stream, cudaError_t* out_err);

cudaError_t es_exl3_pair_reconstruct_f16(
    const uint32_t* trellis_words,
    half* w_f16,
    int32_t k_dim,
    int32_t n_dim,
    int32_t bits_x2,
    int32_t pair_cb,
    cudaStream_t stream);

bool device_prefers_int8_prefill();

bool try_exl3_int8_tc_prefill(
    int32_t bits, int32_t cb,
    const half* A, const uint32_t* B32, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim,
    const int32_t* d_row_exp,
    cudaStream_t stream, cudaError_t* out_err);

int32_t* get_exl3_row_pow2_exp_scratch(int32_t rows, cudaStream_t stream);

cudaError_t launch_exl3_row_pow2_prescale(
    const half* x_in, half* x_out, int32_t* d_row_exp,
    int32_t rows, int32_t k_dim, cudaStream_t stream);

cudaError_t launch_exl3_row_pow2_unscale(
    half* y, const int32_t* d_row_exp,
    int32_t rows, int32_t n_dim, cudaStream_t stream);

cudaError_t es_had128_tc_mma_f16_pdl(
    bool pre_scale,
    bool post_scale,
    bool use_pdl,
    const half* x,
    half* y,
    const half* scale_ptr,
    int32_t rows,
    int32_t cols,
    cudaStream_t stream);
}  // namespace es_internal

namespace {

static cudaError_t dispatch_had128(
    bool pre_scale,
    bool post_scale,
    bool use_w4,
    bool use_pdl,
    const half* input_ptr,
    half* output_ptr,
    const half* scale_ptr,
    float r_scale,
    int32_t rows,
    int32_t dim,
    cudaStream_t stream)
{
    if (rows >= 2 && (dim & 127) == 0 && (pre_scale != post_scale)) {
        return es_internal::es_had128_tc_mma_f16_pdl(
            pre_scale, post_scale, use_pdl,
            input_ptr, output_ptr, scale_ptr, rows, dim, stream);
    }
    return es_internal::es_exl3_launch_had128(
        pre_scale, post_scale, use_w4, use_pdl,
        input_ptr, output_ptr, scale_ptr, r_scale, rows, dim, stream);
}

static int get_had_sm_count() {
    static int cached = 0;
    if (cached == 0) {
        int dev = 0;
        int sm = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
            sm > 0) {
            cached = sm;
        } else {
            cached = 128;
        }
    }
    return cached;
}

static int choose_wide_splitk(
    int blocks_x, int total_h128, int rows, int bpw, int n_dim)
{
    constexpr int MAX_SK_BUF = 24;
    constexpr size_t BUF_CAP = (size_t)MAX_SK_BUF * 16384;
    constexpr int DONE_CAP = 512;
    if (blocks_x <= 0 || blocks_x > DONE_CAP || total_h128 < 4) return 1;
    const int sm = get_had_sm_count();
    const int occ = (rows == 1 && bpw <= 4) ? 3 : ((rows <= 4) ? 2 : 1);
    const int wave_ctas = sm * occ;
    if (blocks_x >= wave_ctas) return 1;
    int max_sk = wave_ctas / blocks_x;
    const int h_cap = total_h128 / 2;
    const int cap_sk = 16;
    if (max_sk > h_cap) max_sk = h_cap;
    if (max_sk > cap_sk) max_sk = cap_sk;
    const size_t row_n = (size_t)rows * (size_t)n_dim;
    if (row_n == 0) return 1;
    const int buf_sk = (int)(BUF_CAP / row_n);
    if (max_sk > buf_sk) max_sk = buf_sk;
    if (max_sk <= 1) return 1;
    const int h_per_sk = (total_h128 + max_sk - 1) / max_sk;
    const int best_sk = (total_h128 + h_per_sk - 1) / h_per_sk;
    return (best_sk > 1) ? best_sk : 1;
}

}  // namespace

extern "C" {

es_status_t es_gemv_exl3_had(
    const void* x, const void* trellis, const void* suh, const void* svh,
    void* work_x, void* y, int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bits_per_weight, int32_t codebook_id, es_stream_t stream)
{
    if (!x || !trellis || !y || k_dim <= 0 || n_dim <= 0 ||
        (k_dim & 15) != 0 || (n_dim & 15) != 0 ||
        bits_per_weight < 1 || bits_per_weight > 8 ||
        codebook_id < 0 || codebook_id > 4) {
        return ES_ERR_INVALID_ARG;
    }
    if (codebook_id >= 3 && bits_per_weight > 6) {
        return ES_ERR_INVALID_ARG;
    }
    if (suh && ((k_dim & 127) != 0 || !work_x)) {
        return ES_ERR_INVALID_ARG;
    }
    if (svh && (n_dim & 127) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;

    cudaStream_t cu_stream = (cudaStream_t)stream;
    constexpr float r_scale = 0.088388347648f;  // 1 / sqrt(128)

    if (codebook_id == 3 || codebook_id == 4) {
        int32_t* d_row_exp = nullptr;
        const half* x_mat = (const half*)x;
        if (suh) {
            if (rows >= 16) {
                d_row_exp = es_internal::get_exl3_row_pow2_exp_scratch(rows, cu_stream);
                if (d_row_exp) {
                    if (es_internal::launch_exl3_row_pow2_prescale(
                            (const half*)x, (half*)work_x, d_row_exp, rows, k_dim, cu_stream) != cudaSuccess) {
                        return ES_ERR_CUDA;
                    }
                    if (dispatch_had128(
                            true, false, rows >= 64, false,
                            (const half*)work_x, (half*)work_x, (const half*)suh, r_scale,
                            rows, k_dim, cu_stream) != cudaSuccess) {
                        return ES_ERR_CUDA;
                    }
                } else if (dispatch_had128(
                               true, false, rows >= 64, false,
                               (const half*)x, (half*)work_x, (const half*)suh, r_scale,
                               rows, k_dim, cu_stream) != cudaSuccess) {
                    return ES_ERR_CUDA;
                }
            } else if (dispatch_had128(
                           true, false, false, false,
                           (const half*)x, (half*)work_x, (const half*)suh, r_scale,
                           rows, k_dim, cu_stream) != cudaSuccess) {
                return ES_ERR_CUDA;
            }
            x_mat = (const half*)work_x;
        }

        const size_t recon_bytes = (size_t)k_dim * (size_t)n_dim * sizeof(half);
        half* w_f16 = es_internal::get_recon_f16_scratch(recon_bytes, cu_stream);
        cublasHandle_t cublas_h = w_f16 ? es_internal::get_es_cublas_handle(cu_stream) : nullptr;
        if (!w_f16 || !cublas_h) return ES_ERR_CUDA;

        const int32_t pair_cb = codebook_id - 3;
        if (es_internal::es_exl3_pair_reconstruct_f16(
                (const uint32_t*)trellis, w_f16, k_dim, n_dim,
                bits_per_weight * 2, pair_cb, cu_stream) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
        const float alpha = 1.0f;
        const float beta = 0.0f;
        cublasStatus_t cst = cublasGemmEx(
            cublas_h,
            CUBLAS_OP_N, CUBLAS_OP_N,
            n_dim, rows, k_dim,
            &alpha,
            w_f16, CUDA_R_16F, n_dim,
            x_mat, CUDA_R_16F, k_dim,
            &beta,
            y, CUDA_R_16F, n_dim,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (cst != CUBLAS_STATUS_SUCCESS) return ES_ERR_CUDA;

        if (svh) {
            if (dispatch_had128(
                    false, true, rows >= 64, false,
                    (const half*)y, (half*)y, (const half*)svh, r_scale,
                    rows, n_dim, cu_stream) != cudaSuccess) {
                return ES_ERR_CUDA;
            }
        }
        if (d_row_exp) {
            if (es_internal::launch_exl3_row_pow2_unscale(
                    (half*)y, d_row_exp, rows, n_dim, cu_stream) != cudaSuccess) {
                return ES_ERR_CUDA;
            }
        }
        return ES_OK;
    }

    static int det_band_env = -1;
    if (det_band_env < 0) {
        const char* v = getenv("EXL3_DET_BAND");
        det_band_env = (v && v[0] == '1') ? 1 : 0;
    }

    const bool bpw_wide_ok =
        (bits_per_weight == 3 || bits_per_weight == 4 || bits_per_weight == 5 ||
         bits_per_weight == 6 || bits_per_weight == 8);
    if (!det_band_env && rows >= 2 && rows <= 32 && bpw_wide_ok &&
        ((n_dim >> 4) & 7) == 0 && (k_dim & 127) == 0) {
        const half* fast_x = (const half*)x;
        const half* fast_suh = (const half*)suh;
        if (suh != nullptr && (size_t)rows * (size_t)k_dim <= es_internal::HAD_X_SCRATCH_CAP) {
            half* d_had_x = es_internal::get_had_x_scratch();
            if (d_had_x) {
                if (dispatch_had128(
                        true, false, false, true,
                        (const half*)x, d_had_x, (const half*)suh, r_scale,
                        rows, k_dim, cu_stream) != cudaSuccess) {
                    return ES_ERR_CUDA;
                }
                fast_x = d_had_x;
                fast_suh = nullptr;
            }
        }
        const int blocks_x = n_dim >> 7;
        const int split_k = es_choose_mma_splitk(
            blocks_x, k_dim, rows, (size_t)n_dim, get_had_sm_count(), fast_suh != nullptr);
        dim3 mma_grid((unsigned)blocks_x, (unsigned)split_k, 1);
        cudaError_t merr = es_internal::launch_exl3_mma_had_cb(
            bits_per_weight, mma_grid, dim3(128, 1, 1), cu_stream,
            fast_x, (const uint32_t*)trellis, fast_suh, (const half*)svh, (half*)y,
            rows, k_dim, n_dim, codebook_id);
        return merr == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    constexpr int32_t MAX_DET_ROWS = 16;
    if (rows <= MAX_DET_ROWS && (det_band_env || rows < 16)) {
        int32_t ntiles = n_dim >> 4;
        dim3 fast_grid((unsigned)ntiles, 1, 1);

        const half* fast_x = (const half*)x;
        const half* fast_suh = (const half*)suh;
        if (n_dim >= 32768 && suh != nullptr && (size_t)rows * (size_t)k_dim <= es_internal::HAD_X_SCRATCH_CAP) {
            half* d_had_x = es_internal::get_had_x_scratch();
            if (d_had_x) {
                if (dispatch_had128(
                        true, false, false, true,
                        (const half*)x, d_had_x, (const half*)suh, r_scale,
                        rows, k_dim, cu_stream) != cudaSuccess) {
                    return ES_ERR_CUDA;
                }
                fast_x = d_had_x;
                fast_suh = nullptr;
            }
        }

        if (!det_band_env && rows == 1 && bpw_wide_ok &&
            (ntiles & 7) == 0 && (k_dim & 127) == 0) {
            const int blocks_x = ntiles >> 3;
            const int total_h128 = k_dim >> 7;
            const int split_k = choose_wide_splitk(blocks_x, total_h128, rows, bits_per_weight, n_dim);
            dim3 wide_grid((unsigned)blocks_x, (unsigned)split_k, 1);
            cudaError_t werr = es_internal::launch_exl3_fast_wide_cb(
                bits_per_weight, 8, wide_grid, dim3(256, 1, 1), cu_stream,
                fast_x, (const uint32_t*)trellis, fast_suh, (const half*)svh, (half*)y,
                k_dim, n_dim, codebook_id);
            return werr == cudaSuccess ? ES_OK : ES_ERR_CUDA;
        }

        if (rows <= 8 && ntiles <= 160 && k_dim >= 1024 && (k_dim & 127) == 0 &&
            (size_t)rows * (size_t)es_internal::EXL3_SPLITK_MAX * (size_t)n_dim <= es_internal::EXL3_SPLITK_BUF_CAP) {
            float* d_sk_buf = es_internal::get_exl3_splitk_buf();
            if (!d_sk_buf) {
                return ES_ERR_CUDA;
            }
            dim3 sk_grid((unsigned)ntiles, (unsigned)es_internal::EXL3_SPLITK_MAX, 1);
            cudaError_t sk_err = cudaSuccess;
            if (!det_band_env && rows <= 4) {
                int32_t rows_tmpl = (rows == 1) ? 1 : ((rows == 2) ? 2 : 4);
                sk_err = es_internal::launch_exl3_fast_wk8_small(
                    rows_tmpl, sk_grid, dim3(256, 1, 1), cu_stream,
                    fast_x, (const uint32_t*)trellis, fast_suh, (half*)y,
                    rows, k_dim, n_dim, bits_per_weight, codebook_id, d_sk_buf);
            } else {
                sk_err = es_internal::launch_exl3_fast_wk8_large(
                    8, sk_grid, dim3(256, 1, 1), cu_stream,
                    fast_x, (const uint32_t*)trellis, fast_suh, (half*)y,
                    rows, k_dim, n_dim, bits_per_weight, codebook_id, d_sk_buf);
            }
            if (sk_err != cudaSuccess) return ES_ERR_CUDA;

            dim3 fin_grid((unsigned)((n_dim + 127) / 128), (unsigned)rows, 1);
            sk_err = es_internal::launch_exl3_splitk_finalize_svh(
                fin_grid, dim3(32, 1, 1), cu_stream,
                d_sk_buf, (const half*)svh, (half*)y, n_dim);
            return sk_err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
        }

        cudaError_t err = cudaSuccess;
        bool svh_fused = false;
        const bool use_wk16 = (ntiles <= 192 && k_dim >= 256);
        if (!det_band_env && rows == 1 &&
            (bits_per_weight == 4 || bits_per_weight == 5 || bits_per_weight == 6 || bits_per_weight == 8) &&
            ntiles >= 1024 && (ntiles & 7) == 0) {
            dim3 wide_grid((unsigned)(ntiles >> 3), 1, 1);
            err = es_internal::launch_exl3_fast_wide_cb(
                bits_per_weight, 8, wide_grid, dim3(256, 1, 1), cu_stream,
                fast_x, (const uint32_t*)trellis, fast_suh, (const half*)svh, (half*)y,
                k_dim, n_dim, codebook_id);
            svh_fused = true;
        } else if (!det_band_env && rows == 1 && (bits_per_weight == 4 || bits_per_weight == 5) &&
                   ntiles >= 768 && (ntiles & 3) == 0) {
            dim3 wide_grid((unsigned)(ntiles >> 2), 1, 1);
            err = es_internal::launch_exl3_fast_wide_cb(
                bits_per_weight, 4, wide_grid, dim3(256, 1, 1), cu_stream,
                fast_x, (const uint32_t*)trellis, fast_suh, nullptr, (half*)y,
                k_dim, n_dim, codebook_id);
        } else if (!det_band_env && rows == 1 && (bits_per_weight == 4 || bits_per_weight == 5) &&
                   ntiles >= 384 && (ntiles & 1) == 0) {
            dim3 wide_grid((unsigned)(ntiles >> 1), 1, 1);
            err = es_internal::launch_exl3_fast_wide_cb(
                bits_per_weight, 2, wide_grid, dim3(256, 1, 1), cu_stream,
                fast_x, (const uint32_t*)trellis, fast_suh, nullptr, (half*)y,
                k_dim, n_dim, codebook_id);
        } else if (!det_band_env && rows <= 4) {
            int32_t rows_tmpl = (rows == 1) ? 1 : ((rows == 2) ? 2 : 4);
            if (use_wk16) {
                err = es_internal::launch_exl3_fast_wk16_small(
                    rows_tmpl, fast_grid, dim3(512, 1, 1), cu_stream,
                    fast_x, (const uint32_t*)trellis, fast_suh, (half*)y,
                    rows, k_dim, n_dim, bits_per_weight, codebook_id);
            } else {
                err = es_internal::launch_exl3_fast_wk8_small(
                    rows_tmpl, fast_grid, dim3(256, 1, 1), cu_stream,
                    fast_x, (const uint32_t*)trellis, fast_suh, (half*)y,
                    rows, k_dim, n_dim, bits_per_weight, codebook_id);
            }
        } else {
            int32_t rows_tmpl = (rows <= 8) ? 8 : 16;
            if (use_wk16) {
                err = es_internal::launch_exl3_fast_wk16_large(
                    rows_tmpl, fast_grid, dim3(512, 1, 1), cu_stream,
                    fast_x, (const uint32_t*)trellis, fast_suh, (half*)y,
                    rows, k_dim, n_dim, bits_per_weight, codebook_id);
            } else {
                err = es_internal::launch_exl3_fast_wk8_large(
                    rows_tmpl, fast_grid, dim3(256, 1, 1), cu_stream,
                    fast_x, (const uint32_t*)trellis, fast_suh, (half*)y,
                    rows, k_dim, n_dim, bits_per_weight, codebook_id);
            }
        }
        if (err != cudaSuccess) return ES_ERR_CUDA;

        if (svh && !svh_fused) {
            if (dispatch_had128(
                    false, true, false, true,
                    (const half*)y, (half*)y, (const half*)svh, r_scale,
                    rows, n_dim, cu_stream) != cudaSuccess) {
                return ES_ERR_CUDA;
            }
        }
        return ES_OK;
    }

    int32_t* d_row_exp = nullptr;
    const half* x_pre = (const half*)x;
    if (suh && rows >= 16) {
        d_row_exp = es_internal::get_exl3_row_pow2_exp_scratch(rows, cu_stream);
        if (d_row_exp) {
            if (es_internal::launch_exl3_row_pow2_prescale(
                    (const half*)x, (half*)work_x, d_row_exp, rows, k_dim, cu_stream) != cudaSuccess) {
                return ES_ERR_CUDA;
            }
            x_pre = (const half*)work_x;
        }
    }

    if (rows >= 64 && (k_dim & 63) == 0 && es_get_prefill_nvfp4_enabled() &&
        !es_internal::device_prefers_int8_prefill()) {
        cudaError_t fp4_err = cudaSuccess;
        if (es_internal::es_exl3_try_nvfp4_prefill(
                x_pre, (const uint32_t*)trellis, (const half*)suh, (const half*)svh,
                (half*)y, rows, k_dim, n_dim, bits_per_weight, codebook_id, cu_stream, &fp4_err)) {
            if (fp4_err != cudaSuccess) return ES_ERR_CUDA;
            if (d_row_exp) {
                if (es_internal::launch_exl3_row_pow2_unscale(
                        (half*)y, d_row_exp, rows, n_dim, cu_stream) != cudaSuccess) {
                    return ES_ERR_CUDA;
                }
            }
            return ES_OK;
        }
    }

    const bool want_int8 = (rows >= 16) && es_internal::device_prefers_int8_prefill();

    static int prefill_fp8_env = -1;
    if (prefill_fp8_env < 0) {
        const char* env = getenv("EXL3_PREFILL_FP8");
        prefill_fp8_env = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
    }
    const bool want_fp8 =
        !want_int8 && (rows >= 16) && prefill_fp8_env && es_internal::device_supports_fp8_prefill();
    uint32_t* d_fp8_scales = want_fp8 ? es_internal::get_fp8_scale_buf() : nullptr;
    void* w_fp8 = nullptr;
    void* x_fp8 = nullptr;
    bool try_fp8 = false;
    if (want_fp8 && d_fp8_scales) {
        size_t w_fp8_bytes = (size_t)k_dim * (size_t)n_dim;
        size_t x_fp8_bytes = (size_t)rows * (size_t)k_dim;
        w_fp8 = (void*)es_internal::get_recon_f16_scratch(w_fp8_bytes, cu_stream);
        x_fp8 = w_fp8 ? es_internal::get_fp8_x_scratch(x_fp8_bytes, cu_stream) : nullptr;
        if (w_fp8 && x_fp8) {
            try_fp8 = true;
        }
    }

    const half* x_mat = x_pre;
    if (suh) {
        if (try_fp8) {
            if (cudaMemsetAsync(d_fp8_scales, 0, sizeof(uint32_t), cu_stream) != cudaSuccess ||
                es_internal::es_exl3_launch_had128_absmax(
                    x_pre, (half*)work_x, (const half*)suh, r_scale,
                    rows, k_dim, d_fp8_scales, cu_stream) != cudaSuccess) {
                return ES_ERR_CUDA;
            }
        } else {
            if (dispatch_had128(
                    true, false, rows >= 64, false,
                    x_pre, (half*)work_x, (const half*)suh, r_scale,
                    rows, k_dim, cu_stream) != cudaSuccess) {
                return ES_ERR_CUDA;
            }
        }
        x_mat = (const half*)work_x;
    }

    bool used_cublas = false;
    bool unscaled_in_epilogue = false;
    if (want_int8) {
        cudaError_t i8_err = cudaSuccess;
        const int32_t* ep_row_exp = (svh == nullptr) ? d_row_exp : nullptr;
        if (es_internal::try_exl3_int8_tc_prefill(
                bits_per_weight, codebook_id,
                x_mat, (const uint32_t*)trellis, (half*)y,
                rows, k_dim, n_dim, ep_row_exp, cu_stream, &i8_err)) {
            if (i8_err != cudaSuccess) return ES_ERR_CUDA;
            used_cublas = true;
            unscaled_in_epilogue = (ep_row_exp != nullptr);
        }
    }
    if (!used_cublas && try_fp8) {
        const size_t x_elems = (size_t)rows * (size_t)k_dim;
        cudaError_t ferr = cudaSuccess;
        if (!suh) {
            ferr = cudaMemsetAsync(d_fp8_scales, 0, sizeof(uint32_t), cu_stream);
            if (ferr == cudaSuccess) {
                ferr = es_internal::launch_exl3_f16_absmax(
                    x_mat, x_elems, d_fp8_scales, cu_stream);
            }
        }
        if (ferr == cudaSuccess) {
            ferr = es_internal::launch_exl3_f16_to_fp8_e4m3(
                x_mat, x_fp8, x_elems, d_fp8_scales, cu_stream);
        }
        if (ferr == cudaSuccess) {
            constexpr int KT_PER_BLK = 4;
            int32_t ntiles = n_dim >> 4;
            int32_t ktiles = k_dim >> 4;
            dim3 recon_grid((unsigned)ntiles, (unsigned)((ktiles + KT_PER_BLK - 1) / KT_PER_BLK), 1);
            dim3 recon_block(128, 1, 1);
            ferr = es_internal::launch_exl3_reconstruct_fp8_bits(
                recon_grid, recon_block, cu_stream,
                (const uint32_t*)trellis, w_fp8, k_dim, n_dim, bits_per_weight, codebook_id);
        }
        if (ferr != cudaSuccess) return ES_ERR_CUDA;

        const float* d_scale_x = reinterpret_cast<const float*>(d_fp8_scales) + 1;
        const float* d_scale_w = reinterpret_cast<const float*>(d_fp8_scales) + 2;
        if (es_internal::run_cublaslt_fp8_matmul(
                w_fp8, x_fp8, y, d_scale_w, d_scale_x,
                rows, k_dim, n_dim, cu_stream)) {
            used_cublas = true;
        }
    }

    if (!used_cublas && rows >= 16) {
        size_t recon_bytes = (size_t)k_dim * (size_t)n_dim * sizeof(half);
        half* w_f16 = es_internal::get_recon_f16_scratch(recon_bytes, cu_stream);
        cublasHandle_t cublas_h = w_f16 ? es_internal::get_es_cublas_handle(cu_stream) : nullptr;
        if (w_f16 && cublas_h) {
            constexpr int NT_PER_BLK = 4;
            int32_t ntiles = n_dim >> 4;
            int32_t ktiles = k_dim >> 4;
            dim3 recon_grid((unsigned)((ntiles + NT_PER_BLK - 1) / NT_PER_BLK), (unsigned)ktiles, 1);
            dim3 recon_block(128, 1, 1);
            cudaError_t rerr = es_internal::launch_exl3_reconstruct_bits(
                recon_grid, recon_block, cu_stream,
                (const uint32_t*)trellis, w_f16, n_dim, bits_per_weight, codebook_id);
            if (rerr != cudaSuccess) return ES_ERR_CUDA;

            static int prefill_f32_acc_env = -1;
            if (prefill_f32_acc_env < 0) {
                const char* env = getenv("EXL3_PREFILL_F32_ACC");
                prefill_f32_acc_env = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
            }
            cublasStatus_t cst;
            if (prefill_f32_acc_env) {
                const float alpha = 1.0f;
                const float beta = 0.0f;
                cst = cublasGemmEx(
                    cublas_h,
                    CUBLAS_OP_N, CUBLAS_OP_N,
                    n_dim, rows, k_dim,
                    &alpha,
                    w_f16, CUDA_R_16F, n_dim,
                    x_mat, CUDA_R_16F, k_dim,
                    &beta,
                    y, CUDA_R_16F, n_dim,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            } else {
                const __half h_one = __float2half(1.0f);
                const __half h_zero = __float2half(0.0f);
                cst = cublasGemmEx(
                    cublas_h,
                    CUBLAS_OP_N, CUBLAS_OP_N,
                    n_dim, rows, k_dim,
                    &h_one,
                    w_f16, CUDA_R_16F, n_dim,
                    x_mat, CUDA_R_16F, k_dim,
                    &h_zero,
                    y, CUDA_R_16F, n_dim,
                    CUBLAS_COMPUTE_16F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
            if (cst == CUBLAS_STATUS_SUCCESS) {
                used_cublas = true;
            }
        }
    }

    if (!used_cublas) {
        constexpr int NT_PER_BLK = 4;
        dim3 mm_grid((unsigned)((n_dim / 16 + NT_PER_BLK - 1) / NT_PER_BLK), (unsigned)((rows + 15) / 16), 1);
        dim3 mm_block(128, 1, 1);
        cudaError_t err = es_internal::launch_exl3_trellis_cb(
            bits_per_weight, mm_grid, mm_block, cu_stream,
            x_mat, (const uint32_t*)trellis, (half*)y, rows, k_dim, n_dim, codebook_id);
        if (err != cudaSuccess) return ES_ERR_CUDA;
    }

    if (svh) {
        if (dispatch_had128(
                false, true, rows >= 64, false,
                (const half*)y, (half*)y, (const half*)svh, r_scale,
                rows, n_dim, cu_stream) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
    }
    if (d_row_exp && !unscaled_in_epilogue) {
        if (es_internal::launch_exl3_row_pow2_unscale(
                (half*)y, d_row_exp, rows, n_dim, cu_stream) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
    }
    return ES_OK;
}

es_status_t es_gemv_exl3_had_f16_scratch(
    const void* x, const void* trellis, const void* suh, const void* svh,
    void* work_x, void* w_f16_scratch, void* y, int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bits_per_weight, int32_t codebook_id, es_stream_t stream)
{
    if (!x || !trellis || !w_f16_scratch || !y || k_dim <= 0 || n_dim <= 0 ||
        (k_dim & 15) != 0 || (n_dim & 15) != 0 ||
        bits_per_weight < 1 || bits_per_weight > 8 ||
        codebook_id < 0 || codebook_id > 4) {
        return ES_ERR_INVALID_ARG;
    }
    if (codebook_id >= 3 && bits_per_weight > 6) {
        return ES_ERR_INVALID_ARG;
    }
    if (suh && ((k_dim & 127) != 0 || !work_x)) {
        return ES_ERR_INVALID_ARG;
    }
    if (svh && (n_dim & 127) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;

    cudaStream_t cu_stream = (cudaStream_t)stream;
    constexpr float r_scale = 0.088388347648f;

    int32_t* d_row_exp = nullptr;
    const half* x_mat = (const half*)x;
    if (suh) {
        const half* x_pre = (const half*)x;
        if (rows >= 16) {
            d_row_exp = es_internal::get_exl3_row_pow2_exp_scratch(rows, cu_stream);
            if (d_row_exp) {
                if (es_internal::launch_exl3_row_pow2_prescale(
                        (const half*)x, (half*)work_x, d_row_exp, rows, k_dim, cu_stream) != cudaSuccess) {
                    return ES_ERR_CUDA;
                }
                x_pre = (const half*)work_x;
            }
        }
        if (dispatch_had128(
                true, false, rows >= 64, false,
                x_pre, (half*)work_x, (const half*)suh, r_scale,
                rows, k_dim, cu_stream) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
        x_mat = (const half*)work_x;
    }

    half* w_f16 = (half*)w_f16_scratch;
    if (codebook_id == 3 || codebook_id == 4) {
        if (es_internal::es_exl3_pair_reconstruct_f16(
                (const uint32_t*)trellis, w_f16, k_dim, n_dim,
                bits_per_weight * 2, codebook_id - 3, cu_stream) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
    } else {
        constexpr int NT_PER_BLK = 4;
        int32_t ntiles = n_dim >> 4;
        int32_t ktiles = k_dim >> 4;
        dim3 recon_grid((unsigned)((ntiles + NT_PER_BLK - 1) / NT_PER_BLK), (unsigned)ktiles, 1);
        dim3 recon_block(128, 1, 1);
        cudaError_t rerr = es_internal::launch_exl3_reconstruct_bits(
            recon_grid, recon_block, cu_stream,
            (const uint32_t*)trellis, w_f16, n_dim, bits_per_weight, codebook_id);
        if (rerr != cudaSuccess) return ES_ERR_CUDA;
    }

    struct ThreadLocalCublas {
        cublasHandle_t h = nullptr;
        ~ThreadLocalCublas() {
            if (h) cublasDestroy(h);
        }
    };
    thread_local ThreadLocalCublas tl_cublas;
    if (!tl_cublas.h) {
        if (cublasCreate(&tl_cublas.h) != CUBLAS_STATUS_SUCCESS) {
            tl_cublas.h = nullptr;
        }
    }
    bool used_cublas = false;
    if (tl_cublas.h && cublasSetStream(tl_cublas.h, cu_stream) == CUBLAS_STATUS_SUCCESS) {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        cublasStatus_t cst = cublasGemmEx(
            tl_cublas.h,
            CUBLAS_OP_N, CUBLAS_OP_N,
            n_dim, rows, k_dim,
            &alpha,
            w_f16, CUDA_R_16F, n_dim,
            x_mat, CUDA_R_16F, k_dim,
            &beta,
            y, CUDA_R_16F, n_dim,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (cst == CUBLAS_STATUS_SUCCESS) {
            used_cublas = true;
        }
    }
    if (!used_cublas) {
        if (codebook_id >= 3) return ES_ERR_CUDA;
        constexpr int NT_PER_BLK = 4;
        dim3 mm_grid((unsigned)((n_dim / 16 + NT_PER_BLK - 1) / NT_PER_BLK), (unsigned)((rows + 15) / 16), 1);
        dim3 mm_block(128, 1, 1);
        cudaError_t err = es_internal::launch_exl3_trellis_cb(
            bits_per_weight, mm_grid, mm_block, cu_stream,
            x_mat, (const uint32_t*)trellis, (half*)y, rows, k_dim, n_dim, codebook_id);
        if (err != cudaSuccess) return ES_ERR_CUDA;
    }

    if (svh) {
        if (dispatch_had128(
                false, true, rows >= 64, false,
                (const half*)y, (half*)y, (const half*)svh, r_scale,
                rows, n_dim, cu_stream) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
    }
    if (d_row_exp) {
        if (es_internal::launch_exl3_row_pow2_unscale(
                (half*)y, d_row_exp, rows, n_dim, cu_stream) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
    }
    return ES_OK;
}

}  // extern "C"
