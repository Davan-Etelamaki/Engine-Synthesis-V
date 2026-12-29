// gemv_dense_micro.cu — standalone pre-deploy probe for es_gemv_dense
// (gemv_dense_f16_kernel). First-live-exercise doctrine (QA, boot #2
// postmortem): a kernel-only probe costs seconds, not a GPU boot. Exercises
// the real GDN in_proj_a/b shapes (k_dim=2048, n_dim=32), prefill-sized rows,
// a k_dim=2047 scalar-fallback case, and re-runs every launch twice so a
// sticky async fault (cudaErrorMisalignedAddress) cannot hide.
//
// Build (from repo root, CUDA host with GPU):
//   /usr/local/cuda-13.4/bin/nvcc -O2 -std=c++20 -I kernels/include \
//       tools/micro/gemv_dense_micro.cu bin/libes_kernels.so \
//       -o /tmp/gemv_dense_micro -Wl,-rpath,$PWD/bin
// Exit 0 = all cases match fp32 CPU reference and no CUDA error.
#include "es_kernels/gemv.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int g_fail = 0;

static double frand(void) { return (rand() / (double)RAND_MAX) * 2.0 - 1.0; }

static int run_case(int rows, int k_dim, int n_dim)
{
    const size_t xn = (size_t)rows * k_dim, wn = (size_t)n_dim * k_dim, yn = (size_t)rows * n_dim;
    half *hx = (half*)malloc(xn * 2), *hw = (half*)malloc(wn * 2), *hy = (half*)malloc(yn * 2);
    float *ref = (float*)malloc(yn * 4);
    void *dx, *dw, *dy;
    for (size_t i = 0; i < xn; ++i) hx[i] = __float2half((float)frand());
    for (size_t i = 0; i < wn; ++i) hw[i] = __float2half((float)frand());
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < n_dim; ++c) {
            float acc = 0.f;
            for (int k = 0; k < k_dim; ++k)
                acc += __half2float(hx[(size_t)r * k_dim + k]) * __half2float(hw[(size_t)c * k_dim + k]);
            ref[(size_t)r * n_dim + c] = acc;
        }
    if (cudaMalloc(&dx, xn * 2) != cudaSuccess || cudaMalloc(&dw, wn * 2) != cudaSuccess ||
        cudaMalloc(&dy, yn * 2) != cudaSuccess) {
        printf("case rows=%d k=%d n=%d: cudaMalloc failed\n", rows, k_dim, n_dim);
        g_fail = 1; free(hx); free(hw); free(hy); free(ref); return 1;
    }
    cudaMemcpy(dx, hx, xn * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw, wn * 2, cudaMemcpyHostToDevice);
    int bad = 0;
    for (int rep = 0; rep < 2; ++rep) {  // second run catches sticky async faults
        const es_status_t st = es_gemv_dense(dx, dw, dy, rows, k_dim, n_dim, 0, 0);
        const cudaError_t sync = cudaDeviceSynchronize();
        if (st != ES_OK || sync != cudaSuccess) {
            printf("case rows=%d k=%d n=%d rep=%d: status=%d cuda=\"%s\"\n", rows, k_dim, n_dim, rep,
                   (int)st, cudaGetErrorString(sync != cudaSuccess ? sync : cudaGetLastError()));
            bad = g_fail = 1; break;
        }
        cudaMemcpy(hy, dy, yn * 2, cudaMemcpyDeviceToHost);
        size_t viol = 0; double worst = 0.0;
        for (size_t i = 0; i < yn; ++i) {
            const double got = __half2float(hy[i]), want = ref[i];
            const double tol = 1e-2 + 1e-2 * fabs(want);  // f16 output + fmaf ordering slack
            const double err = fabs(got - want);
            if (err > worst) worst = err / tol;  // worst scaled error ratio
            if (err > tol) ++viol;
        }
        if (viol) {
            printf("case rows=%d k=%d n=%d rep=%d: MISMATCH viol=%zu/%zu worst_ratio=%.3g\n", rows,
                   k_dim, n_dim, rep, viol, yn, worst);
            bad = g_fail = 1;
        } else if (rep == 0) {
            printf("case rows=%d k=%d n=%d: PASS (worst_tol_ratio=%.3g)\n", rows, k_dim, n_dim, worst);
        }
    }
    cudaFree(dx); cudaFree(dw); cudaFree(dy);
    free(hx); free(hw); free(hy); free(ref);
    return bad;
}

int main(void)
{
    srand(20261209u);
    run_case(1, 2048, 32);      // decode row (in_proj_a/b live shape)
    run_case(32, 2048, 32);     // short prefill chunk
    run_case(256, 2048, 32);    // full prefill clamp width
    run_case(8, 2048, 2048);    // wide-n vector-leg stress
    run_case(4, 2047, 32);      // scalar fallback leg
    run_case(2, 2056, 16);      // k_dim%8==0 non-power-of-two (k_vec tail)
    printf(g_fail ? "GEMV_DENSE_MICRO: FAIL\n" : "GEMV_DENSE_MICRO: PASS\n");
    return g_fail;
}
