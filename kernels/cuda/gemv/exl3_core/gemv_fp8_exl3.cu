#include "gemv/dense_nvfp4/gemv_common.cuh"
#include "common/es_stream_scratch.cuh"
#include <atomic>
#include <cublasLt.h>
#include <cuda_fp8.h>
#include <dlfcn.h>
#include <math.h>
#include <mutex>
#include <stdint.h>

namespace {

// ============================================================================
// Native FP8 W8A8 MMA Linear Registry (fp8_a8 with a8_min_tokens
// crossover & fused epilogues) + Startup-Warmed 64-Entry FP8 E4M3 cublasLt
// ============================================================================

enum Fp8EpilogueMode : int32_t {
    ES_FP8_EPILOGUE_NONE     = 0,
    ES_FP8_EPILOGUE_BIAS     = 1,
    ES_FP8_EPILOGUE_SILU     = 2,
    ES_FP8_EPILOGUE_RESIDUAL = 3,
};

__device__ __forceinline__ float apply_fp8_epilogue(
    float val,
    int32_t epilogue_mode,
    const half* aux_f16,
    int32_t row,
    int32_t col,
    int32_t N)
{
    if (epilogue_mode == ES_FP8_EPILOGUE_BIAS && aux_f16) {
        return val + __half2float(aux_f16[col]);
    }
    if (epilogue_mode == ES_FP8_EPILOGUE_SILU) {
        return val / (1.0f + expf(-val));
    }
    if (epilogue_mode == ES_FP8_EPILOGUE_RESIDUAL && aux_f16) {
        return val + __half2float(aux_f16[(size_t)row * (size_t)N + col]);
    }
    return val;
}

// Native sm_89+ / sm_120a FP8 E4M3 W8A8 MMA m16n8k32 kernel with fused epilogues.
// A_e4m3: [M, K] row-major, B_e4m3: [N, K] row-major (col-major B^T), Out: [M, N] FP16.
// K must be a multiple of 32.
__global__ __launch_bounds__(128)
void fp8_w8a8_mma_linear_f16_kernel(
    const uint8_t* __restrict__ a_e4m3,
    const uint8_t* __restrict__ b_e4m3,
    float combined_scale,
    const half* __restrict__ epilogue_aux_f16,
    half* __restrict__ out_f16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t epilogue_mode)
{
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    const int m_base = (int)blockIdx.y * 16;
    const int n_base = ((int)blockIdx.x * 4 + warp) * 8;
    if (m_base >= M) return;
    const bool warp_n_valid = (n_base < N);

    __shared__ uint8_t sh_a[16][32];
    __shared__ uint8_t sh_b[4][8][32];

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    const int k_tiles = K >> 5;

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int k_off = kt * 32;
        // Cooperative load of sh_a[16][32] = 512 bytes by all 128 threads (4 bytes/thread)
        {
            const int r = (int)threadIdx.x >> 3;         // 0..15
            const int c4 = ((int)threadIdx.x & 7) << 2;  // 0,4,...,28
            const int gr = m_base + r;
            if (gr < M) {
                *reinterpret_cast<uint32_t*>(&sh_a[r][c4]) =
                    *reinterpret_cast<const uint32_t*>(a_e4m3 + (size_t)gr * (size_t)K + k_off + c4);
            } else {
                *reinterpret_cast<uint32_t*>(&sh_a[r][c4]) = 0u;
            }
        }
        // Per-warp load of sh_b[warp][8][32] = 256 bytes by 32 lanes (8 bytes/lane)
        if (warp_n_valid) {
            const int c = lane >> 2;          // 0..7
            const int k8 = (lane & 3) << 3;   // 0,8,16,24
            const int gc = n_base + c;
            if (gc < N) {
                *reinterpret_cast<uint2*>(&sh_b[warp][c][k8]) =
                    *reinterpret_cast<const uint2*>(b_e4m3 + (size_t)gc * (size_t)K + k_off + k8);
            } else {
                *reinterpret_cast<uint2*>(&sh_b[warp][c][k8]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        if (warp_n_valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_a[g][t * 4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_a[g + 8][t * 4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_a[g][16 + t * 4]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_a[g + 8][16 + t * 4]);

            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_b[warp][g][t * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_b[warp][g][16 + t * 4]);

            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
            const int r0 = g, r1 = g + 8;
            const int col0 = t * 2, col1 = t * 2 + 1;
            for (int kk = 0; kk < 32; ++kk) {
                __nv_fp8_e4m3 fa0, fa1, fb0, fb1;
                fa0.__x = sh_a[r0][kk]; fa1.__x = sh_a[r1][kk];
                fb0.__x = sh_b[warp][col0][kk]; fb1.__x = sh_b[warp][col1][kk];
                c0 += (float)fa0 * (float)fb0;
                c1 += (float)fa0 * (float)fb1;
                c2 += (float)fa1 * (float)fb0;
                c3 += (float)fa1 * (float)fb1;
            }
#endif
        }
        __syncthreads();
    }

    if (!warp_n_valid) return;

    const int gr0 = m_base + g;
    const int gr1 = m_base + g + 8;
    const int gc0 = n_base + t * 2;
    const int gc1 = gc0 + 1;

    if (gr0 < M) {
        if (gc0 < N) {
            float v = apply_fp8_epilogue(c0 * combined_scale, epilogue_mode, epilogue_aux_f16, gr0, gc0, N);
            out_f16[(size_t)gr0 * (size_t)N + gc0] = __float2half_rn(v);
        }
        if (gc1 < N) {
            float v = apply_fp8_epilogue(c1 * combined_scale, epilogue_mode, epilogue_aux_f16, gr0, gc1, N);
            out_f16[(size_t)gr0 * (size_t)N + gc1] = __float2half_rn(v);
        }
    }
    if (gr1 < M) {
        if (gc0 < N) {
            float v = apply_fp8_epilogue(c2 * combined_scale, epilogue_mode, epilogue_aux_f16, gr1, gc0, N);
            out_f16[(size_t)gr1 * (size_t)N + gc0] = __float2half_rn(v);
        }
        if (gc1 < N) {
            float v = apply_fp8_epilogue(c3 * combined_scale, epilogue_mode, epilogue_aux_f16, gr1, gc1, N);
            out_f16[(size_t)gr1 * (size_t)N + gc1] = __float2half_rn(v);
        }
    }
}

__global__ void fp8_epilogue_post_f16_kernel(
    half* __restrict__ out_f16,
    const half* __restrict__ aux_f16,
    int32_t M,
    int32_t N,
    int32_t epilogue_mode)
{
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t total = (size_t)M * (size_t)N;
    if (idx >= total) return;
    const int32_t row = (int32_t)(idx / (size_t)N);
    const int32_t col = (int32_t)(idx - (size_t)row * (size_t)N);
    float v = __half2float(out_f16[idx]);
    out_f16[idx] = __float2half_rn(apply_fp8_epilogue(v, epilogue_mode, aux_f16, row, col, N));
}

// 64-entry startup-warmed FP8 E4M3 cublasLt heuristic cache
struct Fp8CublasLtApi {
    using CreateFn = cublasStatus_t (*)(cublasLtHandle_t*);
    using DestroyFn = cublasStatus_t (*)(cublasLtHandle_t);
    using DescCreateFn = cublasStatus_t (*)(cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t);
    using DescSetAttrFn = cublasStatus_t (*)(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t);
    using DescDestroyFn = cublasStatus_t (*)(cublasLtMatmulDesc_t);
    using LayoutCreateFn = cublasStatus_t (*)(cublasLtMatrixLayout_t*, cudaDataType_t, uint64_t, uint64_t, int64_t);
    using LayoutDestroyFn = cublasStatus_t (*)(cublasLtMatrixLayout_t);
    using PrefCreateFn = cublasStatus_t (*)(cublasLtMatmulPreference_t*);
    using PrefSetAttrFn = cublasStatus_t (*)(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, const void*, size_t);
    using PrefDestroyFn = cublasStatus_t (*)(cublasLtMatmulPreference_t);
    using HeuristicFn = cublasStatus_t (*)(
        cublasLtHandle_t, cublasLtMatmulDesc_t,
        cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
        cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t*, int*);
    using MatmulFn = cublasStatus_t (*)(
        cublasLtHandle_t, cublasLtMatmulDesc_t,
        const void*, const void*, cublasLtMatrixLayout_t,
        const void*, cublasLtMatrixLayout_t,
        const void*, const void*, cublasLtMatrixLayout_t,
        void*, cublasLtMatrixLayout_t,
        const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t);

    CreateFn create = nullptr;
    DestroyFn destroy = nullptr;
    DescCreateFn desc_create = nullptr;
    DescSetAttrFn desc_set_attr = nullptr;
    DescDestroyFn desc_destroy = nullptr;
    LayoutCreateFn layout_create = nullptr;
    LayoutDestroyFn layout_destroy = nullptr;
    PrefCreateFn pref_create = nullptr;
    PrefSetAttrFn pref_set_attr = nullptr;
    PrefDestroyFn pref_destroy = nullptr;
    HeuristicFn get_heuristic = nullptr;
    MatmulFn matmul = nullptr;
    bool loaded = false;
};

static Fp8CublasLtApi& get_fp8_lt_api() {
    static Fp8CublasLtApi api;
    static std::once_flag once;
    std::call_once(once, [&]() {
        void* dl = nullptr;
        auto resolve = [](void* h, const char* sym) -> void* {
            void* p = dlsym(RTLD_DEFAULT, sym);
            if (!p && h) p = dlsym(h, sym);
            return p;
        };
        if (!dlsym(RTLD_DEFAULT, "cublasLtMatmul")) {
            dl = dlopen("libcublasLt.so.13", RTLD_LAZY | RTLD_LOCAL);
            if (!dl) dl = dlopen("libcublasLt.so.12", RTLD_LAZY | RTLD_LOCAL);
            if (!dl) dl = dlopen("libcublasLt.so", RTLD_LAZY | RTLD_LOCAL);
        }
        api.create         = reinterpret_cast<Fp8CublasLtApi::CreateFn>(resolve(dl, "cublasLtCreate"));
        api.destroy        = reinterpret_cast<Fp8CublasLtApi::DestroyFn>(resolve(dl, "cublasLtDestroy"));
        api.desc_create    = reinterpret_cast<Fp8CublasLtApi::DescCreateFn>(resolve(dl, "cublasLtMatmulDescCreate"));
        api.desc_set_attr  = reinterpret_cast<Fp8CublasLtApi::DescSetAttrFn>(resolve(dl, "cublasLtMatmulDescSetAttribute"));
        api.desc_destroy   = reinterpret_cast<Fp8CublasLtApi::DescDestroyFn>(resolve(dl, "cublasLtMatmulDescDestroy"));
        api.layout_create  = reinterpret_cast<Fp8CublasLtApi::LayoutCreateFn>(resolve(dl, "cublasLtMatrixLayoutCreate"));
        api.layout_destroy = reinterpret_cast<Fp8CublasLtApi::LayoutDestroyFn>(resolve(dl, "cublasLtMatrixLayoutDestroy"));
        api.pref_create    = reinterpret_cast<Fp8CublasLtApi::PrefCreateFn>(resolve(dl, "cublasLtMatmulPreferenceCreate"));
        api.pref_set_attr  = reinterpret_cast<Fp8CublasLtApi::PrefSetAttrFn>(resolve(dl, "cublasLtMatmulPreferenceSetAttribute"));
        api.pref_destroy   = reinterpret_cast<Fp8CublasLtApi::PrefDestroyFn>(resolve(dl, "cublasLtMatmulPreferenceDestroy"));
        api.get_heuristic  = reinterpret_cast<Fp8CublasLtApi::HeuristicFn>(resolve(dl, "cublasLtMatmulAlgoGetHeuristic"));
        api.matmul         = reinterpret_cast<Fp8CublasLtApi::MatmulFn>(resolve(dl, "cublasLtMatmul"));
        api.loaded = (api.create && api.destroy && api.desc_create && api.desc_set_attr && api.desc_destroy &&
                      api.layout_create && api.layout_destroy && api.pref_create && api.pref_set_attr &&
                      api.pref_destroy && api.get_heuristic && api.matmul);
    });
    return api;
}

struct Fp8LtCacheEntry {
    int32_t M = 0;
    int32_t N = 0;
    int32_t K = 0;
    bool valid = false;
    cublasLtMatmulAlgo_t algo{};
};

constexpr int FP8_LT_CACHE_CAP = 64;
constexpr int FP8_LT_MAX_DEVS = es_internal::kEsMaxDevices;
constexpr int FP8_LT_MAX_STREAMS = es_internal::kEsMaxStreams;
static constexpr size_t FP8_LT_WS_BYTES = 4ULL * 1024ULL * 1024ULL;

struct Fp8LtStreamSlot {
    bool valid = false;
    bool pinned_by_graph = false;
    cudaStream_t stream = nullptr;
    cublasLtHandle_t handle = nullptr;
};

struct Fp8LtDeferredHandle {
    int dev = -1;
    cublasLtHandle_t handle = nullptr;
};

struct Fp8LtStreamTable {
    std::mutex mu;
    Fp8LtStreamSlot slots[FP8_LT_MAX_DEVS][FP8_LT_MAX_STREAMS] = {};
    Fp8LtDeferredHandle deferred[FP8_LT_MAX_DEVS * FP8_LT_MAX_STREAMS] = {};
    int deferred_count = 0;
};

// Intentionally leak-on-exit (no static destructor CUDA runtime calls) to avoid
// static-destruction-order crashes after CUDA driver shutdown; stream churn is
// reclaimed by fp8_lt_on_release via es_register_stream_release_cb().
static Fp8LtStreamTable& fp8_lt_stream_table() {
    static Fp8LtStreamTable* tbl = new Fp8LtStreamTable();
    return *tbl;
}

static uint8_t* get_fp8_lt_ws(size_t need_bytes, cudaStream_t s) {
    if (need_bytes == 0) return nullptr;
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[FP8_LT_MAX_DEVS][FP8_LT_MAX_STREAMS];
    static es_internal::EsRetiredBuf* s_ret[FP8_LT_MAX_DEVS] = {};
    return es_internal::es_get_stream_buf_slot<uint8_t>(
        s_slots, s_ret, s_mu, nullptr, 0, need_bytes, false, s);
}

static Fp8LtCacheEntry g_fp8_lt_cache[FP8_LT_MAX_DEVS][FP8_LT_CACHE_CAP];
static int g_fp8_lt_next[FP8_LT_MAX_DEVS] = {};

static void fp8_lt_destroy_handles(int target_dev, const cublasLtHandle_t* handles, int count) {
    Fp8CublasLtApi& api = get_fp8_lt_api();
    if (!api.destroy) return;
    for (int i = 0; i < count; ++i) {
        if (!handles[i]) continue;
        cublasStatus_t dst = api.destroy(handles[i]);
        if (dst != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "fp8_lt: cublasLtDestroy failed on dev=%d status=%d\n",
                    target_dev, (int)dst);
        }
    }
}

static void fp8_lt_drain_deferred(int dev) {
    if (dev < 0 || dev >= FP8_LT_MAX_DEVS) return;
    if (es_internal::es_dev_active_captured_graphs(dev) > 0) return;
    auto& tbl = fp8_lt_stream_table();
    cublasLtHandle_t to_destroy[FP8_LT_MAX_DEVS * FP8_LT_MAX_STREAMS];
    int n_destroy = 0;
    {
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int i = 0; i < tbl.deferred_count; ) {
            if (tbl.deferred[i].dev == dev) {
                to_destroy[n_destroy++] = tbl.deferred[i].handle;
                tbl.deferred[i] = tbl.deferred[--tbl.deferred_count];
                tbl.deferred[tbl.deferred_count] = {};
            } else {
                ++i;
            }
        }
    }
    if (n_destroy == 0) return;
    int prev_dev = -1;
    bool switched = false;
    if (cudaGetDevice(&prev_dev) != cudaSuccess) {
        fprintf(stderr, "fp8_lt_drain_deferred: cudaGetDevice failed for dev=%d; deferring %d handle(s)\n",
                dev, n_destroy);
        (void)cudaGetLastError();
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int i = 0; i < n_destroy; ++i) {
            if (tbl.deferred_count < FP8_LT_MAX_DEVS * FP8_LT_MAX_STREAMS) {
                tbl.deferred[tbl.deferred_count++] = {dev, to_destroy[i]};
            } else {
                fprintf(stderr, "fp8_lt_drain_deferred: deferred table full on dev=%d\n", dev);
            }
        }
        return;
    }
    if (prev_dev != dev) {
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void)cudaGetLastError();
            std::lock_guard<std::mutex> lock(tbl.mu);
            for (int i = 0; i < n_destroy; ++i) {
                if (tbl.deferred_count < FP8_LT_MAX_DEVS * FP8_LT_MAX_STREAMS) {
                    tbl.deferred[tbl.deferred_count++] = {dev, to_destroy[i]};
                } else {
                    fprintf(stderr, "fp8_lt_drain_deferred: deferred table full on dev=%d\n", dev);
                }
            }
            return;
        }
        switched = true;
    }
    cudaError_t sync_err = cudaDeviceSynchronize();
    if (sync_err != cudaSuccess) {
        fprintf(stderr, "fp8_lt_drain_deferred: cudaDeviceSynchronize failed on dev=%d: %s\n",
                dev, cudaGetErrorString(sync_err));
        (void)cudaGetLastError();
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int i = 0; i < n_destroy; ++i) {
            if (tbl.deferred_count < FP8_LT_MAX_DEVS * FP8_LT_MAX_STREAMS) {
                tbl.deferred[tbl.deferred_count++] = {dev, to_destroy[i]};
            } else {
                fprintf(stderr, "fp8_lt_drain_deferred: deferred table full on dev=%d\n", dev);
            }
        }
    } else {
        fp8_lt_destroy_handles(dev, to_destroy, n_destroy);
    }
    if (switched) (void)cudaSetDevice(prev_dev);
}

static void fp8_lt_on_unpin(int dev, cudaStream_t s) {
    if (dev < 0 || dev >= FP8_LT_MAX_DEVS) return;
    auto& tbl = fp8_lt_stream_table();
    {
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int i = 0; i < FP8_LT_MAX_STREAMS; ++i) {
            Fp8LtStreamSlot& sl = tbl.slots[dev][i];
            if (sl.valid && sl.stream == s) {
                sl.pinned_by_graph = false;
            }
        }
    }
    fp8_lt_drain_deferred(dev);
}

static void fp8_lt_on_release(int cur_dev, cudaStream_t s) {
    auto& tbl = fp8_lt_stream_table();
    int target_dev = -1;
    int other_match_devs = 0;
    {
        std::lock_guard<std::mutex> lock(tbl.mu);
        if (cur_dev >= 0 && cur_dev < FP8_LT_MAX_DEVS) {
            for (int i = 0; i < FP8_LT_MAX_STREAMS; ++i) {
                if (tbl.slots[cur_dev][i].valid && tbl.slots[cur_dev][i].stream == s) {
                    target_dev = cur_dev;
                    break;
                }
            }
        }
        if (target_dev < 0) {
            for (int dev = 0; dev < FP8_LT_MAX_DEVS; ++dev) {
                bool found = false;
                for (int i = 0; i < FP8_LT_MAX_STREAMS; ++i) {
                    if (tbl.slots[dev][i].valid && tbl.slots[dev][i].stream == s) {
                        found = true;
                        break;
                    }
                }
                if (found) {
                    if (target_dev < 0) target_dev = dev;
                    else ++other_match_devs;
                }
            }
        }
    }
    if (target_dev < 0) return;
    if (other_match_devs > 0) {
        fprintf(stderr,
                "fp8_lt_on_release: WARN %d additional device(s) hold matching stream=%p; releasing dev=%d\n",
                other_match_devs, (void*)s, target_dev);
    }

    int prev_dev = cur_dev;
    bool switched = false;
    if (target_dev != cur_dev) {
        if (cudaSetDevice(target_dev) != cudaSuccess) {
            fprintf(stderr, "fp8_lt_on_release: cudaSetDevice(%d) failed\n", target_dev);
            (void)cudaGetLastError();
            return;
        }
        switched = (prev_dev >= 0 && prev_dev < FP8_LT_MAX_DEVS);
    }

    bool capturing = false;
    if (!es_internal::es_stream_capture_query(s, &capturing) || capturing) {
        if (switched) (void)cudaSetDevice(prev_dev);
        return;
    }

    const int32_t dev_active = es_internal::es_dev_active_captured_graphs(target_dev);
    cublasLtHandle_t to_destroy[FP8_LT_MAX_STREAMS];
    int n_destroy = 0;
    {
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int i = 0; i < FP8_LT_MAX_STREAMS; ++i) {
            Fp8LtStreamSlot& sl = tbl.slots[target_dev][i];
            if (!sl.valid || sl.stream != s) continue;
            if (sl.pinned_by_graph) {
                fprintf(stderr,
                        "fp8_lt_on_release: skipping slot=%d dev=%d (pinned_by_graph=true, dev_active=%d)\n",
                        i, target_dev, dev_active);
                continue;
            }
            if (sl.handle && n_destroy < FP8_LT_MAX_STREAMS) {
                to_destroy[n_destroy++] = sl.handle;
            }
            sl = Fp8LtStreamSlot{};
        }
    }
    if (n_destroy == 0) {
        if (switched) (void)cudaSetDevice(prev_dev);
        return;
    }

    cudaError_t sync_err = cudaStreamSynchronize(s);
    if (sync_err != cudaSuccess) {
        fprintf(stderr,
                "fp8_lt_on_release: cudaStreamSynchronize failed on dev=%d (%s); deferring %d handle(s)\n",
                target_dev, cudaGetErrorString(sync_err), n_destroy);
        (void)cudaGetLastError();
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int i = 0; i < n_destroy; ++i) {
            if (tbl.deferred_count < FP8_LT_MAX_DEVS * FP8_LT_MAX_STREAMS) {
                tbl.deferred[tbl.deferred_count++] = {target_dev, to_destroy[i]};
            } else {
                fprintf(stderr, "fp8_lt_on_release: deferred table full on dev=%d\n", target_dev);
            }
        }
        if (switched) (void)cudaSetDevice(prev_dev);
        return;
    }

    fp8_lt_destroy_handles(target_dev, to_destroy, n_destroy);
    if (switched) (void)cudaSetDevice(prev_dev);
    if (dev_active == 0) {
        fp8_lt_drain_deferred(target_dev);
    }
}

static bool ensure_fp8_lt_callbacks_registered() {
    static std::atomic<bool> s_reg{false};
    if (s_reg.load(std::memory_order_acquire)) return true;
    const bool u = es_internal::es_register_stream_graph_unpin_cb(&fp8_lt_on_unpin);
    const bool r = es_internal::es_register_stream_release_cb(&fp8_lt_on_release);
    if (u && r) {
        s_reg.store(true, std::memory_order_release);
        return true;
    }
    fprintf(stderr, "fp8_lt: callback registration failed (unpin=%d release=%d)\n",
            (int)u, (int)r);
    return false;
}

static bool ensure_fp8_lt_slot_locked(
    Fp8CublasLtApi& api,
    Fp8LtStreamTable& tbl,
    int dev,
    cudaStream_t stream,
    bool capturing,
    cublasLtHandle_t* out_handle)
{
    if (!api.loaded || dev < 0 || dev >= FP8_LT_MAX_DEVS) return false;
    int match = -1;
    int free_idx = -1;
    for (int i = 0; i < FP8_LT_MAX_STREAMS; ++i) {
        if (tbl.slots[dev][i].valid) {
            if (tbl.slots[dev][i].stream == stream) {
                match = i;
                break;
            }
        } else if (free_idx < 0) {
            free_idx = i;
        }
    }
    if (match >= 0) {
        Fp8LtStreamSlot& sl = tbl.slots[dev][match];
        if (!sl.handle) return false;
        if (capturing) sl.pinned_by_graph = true;
        *out_handle = sl.handle;
        return true;
    }
    if (capturing || free_idx < 0) return false;
    Fp8LtStreamSlot& sl = tbl.slots[dev][free_idx];
    if (!sl.handle) {
        if (api.create(&sl.handle) != CUBLAS_STATUS_SUCCESS) {
            sl.handle = nullptr;
            return false;
        }
    }
    sl.valid = true;
    sl.pinned_by_graph = false;
    sl.stream = stream;
    *out_handle = sl.handle;
    return true;
}

static bool lookup_or_query_fp8_lt_algo_locked(
    Fp8CublasLtApi& api,
    int dev,
    cublasLtHandle_t lt_handle,
    int32_t M, int32_t N, int32_t K,
    cublasLtMatmulDesc_t op_desc,
    cublasLtMatrixLayout_t a_desc,
    cublasLtMatrixLayout_t b_desc,
    cublasLtMatrixLayout_t c_desc,
    cublasLtMatmulAlgo_t& out_algo)
{
    for (int i = 0; i < FP8_LT_CACHE_CAP; ++i) {
        if (g_fp8_lt_cache[dev][i].valid &&
            g_fp8_lt_cache[dev][i].M == M && g_fp8_lt_cache[dev][i].N == N && g_fp8_lt_cache[dev][i].K == K) {
            out_algo = g_fp8_lt_cache[dev][i].algo;
            return true;
        }
    }
    cublasLtMatmulPreference_t pref = nullptr;
    if (api.pref_create(&pref) != CUBLAS_STATUS_SUCCESS) return false;
    size_t max_ws = FP8_LT_WS_BYTES;
    api.pref_set_attr(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));
    cublasLtMatmulHeuristicResult_t res{};
    int returned = 0;
    cublasStatus_t st = api.get_heuristic(
        lt_handle, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &res, &returned);
    api.pref_destroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS || returned <= 0) return false;

    out_algo = res.algo;
    int slot = g_fp8_lt_next[dev] % FP8_LT_CACHE_CAP;
    g_fp8_lt_next[dev] = (g_fp8_lt_next[dev] + 1) % FP8_LT_CACHE_CAP;
    g_fp8_lt_cache[dev][slot].M = M;
    g_fp8_lt_cache[dev][slot].N = N;
    g_fp8_lt_cache[dev][slot].K = K;
    g_fp8_lt_cache[dev][slot].algo = res.algo;
    g_fp8_lt_cache[dev][slot].valid = true;
    return true;
}

static bool run_fp8_cublaslt_gemm(
    const uint8_t* a_e4m3,
    const uint8_t* b_e4m3,
    float combined_scale,
    half* out_f16,
    int32_t M,
    int32_t N,
    int32_t K,
    cudaStream_t stream)
{
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= FP8_LT_MAX_DEVS) return false;
    bool capturing = false;
    if (!es_internal::es_stream_capture_query(stream, &capturing)) return false;
    if (!ensure_fp8_lt_callbacks_registered()) return false;
    void* lt_ws = get_fp8_lt_ws(FP8_LT_WS_BYTES, stream);
    if (!lt_ws) return false;
    Fp8CublasLtApi& api = get_fp8_lt_api();
    auto& tbl = fp8_lt_stream_table();
    std::lock_guard<std::mutex> lk(tbl.mu);
    cublasLtHandle_t lt_handle = nullptr;
    if (!ensure_fp8_lt_slot_locked(api, tbl, dev, stream, capturing, &lt_handle)) return false;

    // Row-major C[M,N] = A[M,K] * B[N,K]^T  <=>  Col-major C^T[N,M] = B_col[K,N]^T * A_col[K,M]
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr, a_desc = nullptr, c_desc = nullptr;
    if (api.desc_create(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t opT = CUBLAS_OP_T;
    cublasOperation_t opN = CUBLAS_OP_N;
    api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

    bool ok = (api.layout_create(&b_desc, CUDA_R_8F_E4M3, (uint64_t)K, (uint64_t)N, (int64_t)K) == CUBLAS_STATUS_SUCCESS) &&
              (api.layout_create(&a_desc, CUDA_R_8F_E4M3, (uint64_t)K, (uint64_t)M, (int64_t)K) == CUBLAS_STATUS_SUCCESS) &&
              (api.layout_create(&c_desc, CUDA_R_16F,     (uint64_t)N, (uint64_t)M, (int64_t)N) == CUBLAS_STATUS_SUCCESS);

    if (ok) {
        cublasLtMatmulAlgo_t algo{};
        ok = lookup_or_query_fp8_lt_algo_locked(api, dev, lt_handle, M, N, K, op_desc, b_desc, a_desc, c_desc, algo);
        if (ok) {
            float alpha = combined_scale;
            float beta = 0.0f;
            cublasStatus_t st = api.matmul(
                lt_handle, op_desc,
                &alpha,
                b_e4m3, b_desc,
                a_e4m3, a_desc,
                &beta,
                out_f16, c_desc,
                out_f16, c_desc,
                &algo, lt_ws, FP8_LT_WS_BYTES, stream);
            ok = (st == CUBLAS_STATUS_SUCCESS);
        }
    }

    if (c_desc) api.layout_destroy(c_desc);
    if (a_desc) api.layout_destroy(a_desc);
    if (b_desc) api.layout_destroy(b_desc);
    if (op_desc) api.desc_destroy(op_desc);
    return ok;
}

// ============================================================================
// Deterministic Atomic-Free Split-K + L2-Cold Power-Capped Tuning
// Stage 1: Each CTA computes one (split_idx, row, n_tile) partial sum into
//          splitk_partials_f32[split_idx, row, n] with optional __ldcs L2-cold
//          streaming loads.
// Stage 2: Fixed-order sequential reduction over s = 0..split_k-1 (ZERO atomics),
//          guaranteeing bit-exact determinism across runs.
// ============================================================================
__global__ __launch_bounds__(128)
void gemv_splitk_det_stage1_kernel(
    const half* __restrict__ x_f16,
    const half* __restrict__ w_f16,
    float* __restrict__ splitk_partials_f32,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t split_k,
    int32_t l2_cold_hint)
{
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n = (int)blockIdx.x * 4 + warp;
    const int m = (int)blockIdx.y;
    const int s = (int)blockIdx.z;
    if (n >= N || m >= M || s >= split_k) return;

    const int k_chunk = (K + split_k - 1) / split_k;
    const int k_begin = s * k_chunk;
    const int k_end = (k_begin + k_chunk < K) ? (k_begin + k_chunk) : K;

    const half* x_row = x_f16 + (size_t)m * (size_t)K;
    const half* w_row = w_f16 + (size_t)n * (size_t)K;

    float acc = 0.0f;
    if (l2_cold_hint) {
        for (int k = k_begin + lane; k < k_end; k += 32) {
            uint16_t wu = __ldcs(reinterpret_cast<const uint16_t*>(w_row + k));
            acc = fmaf(__half2float(x_row[k]), __half2float(__ushort_as_half(wu)), acc);
        }
    } else {
        for (int k = k_begin + lane; k < k_end; k += 32) {
            acc = fmaf(__half2float(x_row[k]), __half2float(w_row[k]), acc);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }

    if (lane == 0) {
        const size_t stride_mn = (size_t)M * (size_t)N;
        splitk_partials_f32[(size_t)s * stride_mn + (size_t)m * (size_t)N + (size_t)n] = acc;
    }
}

__global__ __launch_bounds__(128)
void gemv_splitk_det_stage2_kernel(
    const float* __restrict__ splitk_partials_f32,
    half* __restrict__ y_f16,
    int32_t M,
    int32_t N,
    int32_t split_k)
{
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t total = (size_t)M * (size_t)N;
    if (idx >= total) return;

    float sum = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        sum += splitk_partials_f32[(size_t)s * total + idx];
    }
    y_f16[idx] = __float2half_rn(sum);
}

// ============================================================================
// EXL3 Tall-M / Rotated-Fragment / ReLU^2 & Bit-Exact FP32-Accum Mode 3
// ============================================================================
template <int bits, int cb>
__global__ __launch_bounds__(128)
void exl3_tall_m_relu2_kernel(
    const half* __restrict__ A,
    const uint32_t* __restrict__ B32,
    const half* __restrict__ suh_f16,
    const half* __restrict__ svh_f16,
    half* __restrict__ Y,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t apply_relu2,
    int32_t mode3_fp32_accum)
{
    constexpr int NT_PER_BLK = 4;
    constexpr int TILE_U32 = 8 * bits;

    const int warp_id = (int)threadIdx.x >> 5;
    const int lane_id = (int)threadIdx.x & 31;
    const int nt = (int)blockIdx.x * NT_PER_BLK + warp_id;
    const int row_base = (int)blockIdx.y * 16;
    const int ktiles = k_dim >> 4;
    const int ntiles = n_dim >> 4;
    const bool nt_valid = (nt < ntiles);

    __shared__ uint32_t sh_tile[NT_PER_BLK][68]; // +4 pad (16B aligned) avoids bank conflicts
    __shared__ float sh_a_f32[16][16];
    __shared__ half2 sh_a_h2[16][8];

    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int lr0 = lane_id >> 2;
    const int lr1 = lr0 + 8;
    const int k_lane = lane_id & 3;

    for (int kt = 0; kt < ktiles; ++kt) {
        const int k_off = kt * 16;
        // Cooperative load of 16x16 A tile (with optional suh sign scaling)
        for (int idx = (int)threadIdx.x; idx < 256; idx += 128) {
            int ar = idx >> 4;
            int ac = idx & 15;
            int gr = row_base + ar;
            float v = 0.0f;
            if (gr < rows) {
                v = __half2float(A[(size_t)gr * (size_t)k_dim + k_off + ac]);
                if (suh_f16) v *= __half2float(suh_f16[k_off + ac]);
            }
            sh_a_f32[ar][ac] = v;
        }
        __syncthreads();
        if (!mode3_fp32_accum) {
            const int ar = (int)threadIdx.x >> 3;
            const int ac2 = (int)threadIdx.x & 7;
            sh_a_h2[ar][ac2] = __floats2half2_rn(sh_a_f32[ar][ac2 * 2], sh_a_f32[ar][ac2 * 2 + 1]);
            __syncthreads();
        }

        if (nt_valid) {
            const uint32_t* tp = B32 + ((size_t)kt * (size_t)ntiles + (size_t)nt) * TILE_U32;
            if constexpr (TILE_U32 <= 32) {
                if (lane_id < TILE_U32) sh_tile[warp_id][lane_id] = __ldcs(tp + lane_id);
            } else {
                sh_tile[warp_id][lane_id] = __ldcs(tp + lane_id);
                if (lane_id + 32 < TILE_U32) sh_tile[warp_id][lane_id + 32] = __ldcs(tp + lane_id + 32);
            }
            __syncwarp();

            half2 f0[2], f1[2];
            es_dq_dispatch<bits, cb>(sh_tile[warp_id], lane_id << 3, f0, f1);
            __syncwarp();

            if (mode3_fp32_accum) {
                // Bit-exact FP32-accumulated path using MMA-fragment geometry reconstructed in FP32
                // Each lane holds 4 elements of B (f0[0], f0[1] for n-half 0; f1[0], f1[1] for n-half 1)
                // Reconstruct full 16x16 B tile in shared memory via warp-level scatter would need 1KB;
                // Instead, use exact FP32 dot product via MMA with FP16 A/B rounded identically OR
                // warp-shuffle B fragments into FP32 FMA for exact IEEE-754 FP32 accumulation!
                // Note: f0[0] = (B[k_lane*2, lr0], B[k_lane*2+1, lr0])
                //       f0[1] = (B[8+k_lane*2, lr0], B[8+k_lane*2+1, lr0])
                //       f1[0] = (B[k_lane*2, lr0+8], B[k_lane*2+1, lr0+8])
                //       f1[1] = (B[8+k_lane*2, lr0+8], B[8+k_lane*2+1, lr0+8])
                float2 bf0_lo = __half22float2(f0[0]);
                float2 bf0_hi = __half22float2(f0[1]);
                float2 bf1_lo = __half22float2(f1[0]);
                float2 bf1_hi = __half22float2(f1[1]);

                // Thread (lr0, k_lane) computes output (lr0, k_lane*2), (lr0, k_lane*2+1),
                // (lr1, k_lane*2), (lr1, k_lane*2+1) for n-half 0 (c0) and n-half 1 (c1).
                const int nc0 = k_lane * 2;
                const int nc1 = nc0 + 1;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int src_lane0 = (nc0 << 2) | ks;
                    const int src_lane1 = (nc1 << 2) | ks;
                    float b00_x = __shfl_sync(0xFFFFFFFFu, bf0_lo.x, src_lane0);
                    float b00_y = __shfl_sync(0xFFFFFFFFu, bf0_lo.y, src_lane0);
                    float b01_x = __shfl_sync(0xFFFFFFFFu, bf0_hi.x, src_lane0);
                    float b01_y = __shfl_sync(0xFFFFFFFFu, bf0_hi.y, src_lane0);

                    float b10_x = __shfl_sync(0xFFFFFFFFu, bf0_lo.x, src_lane1);
                    float b10_y = __shfl_sync(0xFFFFFFFFu, bf0_lo.y, src_lane1);
                    float b11_x = __shfl_sync(0xFFFFFFFFu, bf0_hi.x, src_lane1);
                    float b11_y = __shfl_sync(0xFFFFFFFFu, bf0_hi.y, src_lane1);

                    float a_r0_0 = sh_a_f32[lr0][ks * 2];
                    float a_r0_1 = sh_a_f32[lr0][ks * 2 + 1];
                    float a_r0_2 = sh_a_f32[lr0][8 + ks * 2];
                    float a_r0_3 = sh_a_f32[lr0][8 + ks * 2 + 1];

                    float a_r1_0 = sh_a_f32[lr1][ks * 2];
                    float a_r1_1 = sh_a_f32[lr1][ks * 2 + 1];
                    float a_r1_2 = sh_a_f32[lr1][8 + ks * 2];
                    float a_r1_3 = sh_a_f32[lr1][8 + ks * 2 + 1];

                    c0[0] = fmaf(a_r0_0, b00_x, fmaf(a_r0_1, b00_y, fmaf(a_r0_2, b01_x, fmaf(a_r0_3, b01_y, c0[0]))));
                    c0[1] = fmaf(a_r0_0, b10_x, fmaf(a_r0_1, b10_y, fmaf(a_r0_2, b11_x, fmaf(a_r0_3, b11_y, c0[1]))));
                    c0[2] = fmaf(a_r1_0, b00_x, fmaf(a_r1_1, b00_y, fmaf(a_r1_2, b01_x, fmaf(a_r1_3, b01_y, c0[2]))));
                    c0[3] = fmaf(a_r1_0, b10_x, fmaf(a_r1_1, b10_y, fmaf(a_r1_2, b11_x, fmaf(a_r1_3, b11_y, c0[3]))));

                    float d00_x = __shfl_sync(0xFFFFFFFFu, bf1_lo.x, src_lane0);
                    float d00_y = __shfl_sync(0xFFFFFFFFu, bf1_lo.y, src_lane0);
                    float d01_x = __shfl_sync(0xFFFFFFFFu, bf1_hi.x, src_lane0);
                    float d01_y = __shfl_sync(0xFFFFFFFFu, bf1_hi.y, src_lane0);

                    float d10_x = __shfl_sync(0xFFFFFFFFu, bf1_lo.x, src_lane1);
                    float d10_y = __shfl_sync(0xFFFFFFFFu, bf1_lo.y, src_lane1);
                    float d11_x = __shfl_sync(0xFFFFFFFFu, bf1_hi.x, src_lane1);
                    float d11_y = __shfl_sync(0xFFFFFFFFu, bf1_hi.y, src_lane1);

                    c1[0] = fmaf(a_r0_0, d00_x, fmaf(a_r0_1, d00_y, fmaf(a_r0_2, d01_x, fmaf(a_r0_3, d01_y, c1[0]))));
                    c1[1] = fmaf(a_r0_0, d10_x, fmaf(a_r0_1, d10_y, fmaf(a_r0_2, d11_x, fmaf(a_r0_3, d11_y, c1[1]))));
                    c1[2] = fmaf(a_r1_0, d00_x, fmaf(a_r1_1, d00_y, fmaf(a_r1_2, d01_x, fmaf(a_r1_3, d01_y, c1[2]))));
                    c1[3] = fmaf(a_r1_0, d10_x, fmaf(a_r1_1, d10_y, fmaf(a_r1_2, d11_x, fmaf(a_r1_3, d11_y, c1[3]))));
                }
            } else {
                const uint32_t a_reg0 = *reinterpret_cast<const uint32_t*>(&sh_a_h2[lr0][k_lane]);
                const uint32_t a_reg1 = *reinterpret_cast<const uint32_t*>(&sh_a_h2[lr1][k_lane]);
                const uint32_t a_reg2 = *reinterpret_cast<const uint32_t*>(&sh_a_h2[lr0][k_lane + 4]);
                const uint32_t a_reg3 = *reinterpret_cast<const uint32_t*>(&sh_a_h2[lr1][k_lane + 4]);
                const uint32_t* b0 = reinterpret_cast<const uint32_t*>(f0);
                const uint32_t* b1 = reinterpret_cast<const uint32_t*>(f1);

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(c0[0]), "+f"(c0[1]), "+f"(c0[2]), "+f"(c0[3])
                    : "r"(a_reg0), "r"(a_reg1), "r"(a_reg2), "r"(a_reg3),
                      "r"(b0[0]), "r"(b0[1]));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(c1[0]), "+f"(c1[1]), "+f"(c1[2]), "+f"(c1[3])
                    : "r"(a_reg0), "r"(a_reg1), "r"(a_reg2), "r"(a_reg3),
                      "r"(b1[0]), "r"(b1[1]));
            }
        }
        __syncthreads();
    }

    if (nt_valid) {
        const int col0 = nt * 16 + k_lane * 2;
        const int col1 = col0 + 1;
        const int col2 = col0 + 8;
        const int col3 = col2 + 1;

        auto finalize = [&](float v, int col) -> half {
            if (svh_f16) v *= __half2float(svh_f16[col]);
            if (apply_relu2) {
                v = v > 0.0f ? (v * v) : 0.0f;
            }
            return __float2half_rn(v);
        };

        if (row_base + lr0 < rows) {
            Y[(size_t)(row_base + lr0) * (size_t)n_dim + col0] = finalize(c0[0], col0);
            Y[(size_t)(row_base + lr0) * (size_t)n_dim + col1] = finalize(c0[1], col1);
            Y[(size_t)(row_base + lr0) * (size_t)n_dim + col2] = finalize(c1[0], col2);
            Y[(size_t)(row_base + lr0) * (size_t)n_dim + col3] = finalize(c1[1], col3);
        }
        if (row_base + lr1 < rows) {
            Y[(size_t)(row_base + lr1) * (size_t)n_dim + col0] = finalize(c0[2], col0);
            Y[(size_t)(row_base + lr1) * (size_t)n_dim + col1] = finalize(c0[3], col1);
            Y[(size_t)(row_base + lr1) * (size_t)n_dim + col2] = finalize(c1[2], col2);
            Y[(size_t)(row_base + lr1) * (size_t)n_dim + col3] = finalize(c1[3], col3);
        }
    }
}

template <int bits>
static cudaError_t launch_exl3_tall_cb(
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* A, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb,
    int32_t apply_relu2, int32_t mode3_fp32_accum)
{
    switch (cb) {
        case 0:
            exl3_tall_m_relu2_kernel<bits, 0><<<grid, block, 0, stream>>>(
                A, B32, suh, svh, Y, rows, k_dim, n_dim, apply_relu2, mode3_fp32_accum);
            return cudaGetLastError();
        case 1:
            exl3_tall_m_relu2_kernel<bits, 1><<<grid, block, 0, stream>>>(
                A, B32, suh, svh, Y, rows, k_dim, n_dim, apply_relu2, mode3_fp32_accum);
            return cudaGetLastError();
        case 2:
            exl3_tall_m_relu2_kernel<bits, 2><<<grid, block, 0, stream>>>(
                A, B32, suh, svh, Y, rows, k_dim, n_dim, apply_relu2, mode3_fp32_accum);
            return cudaGetLastError();
        default:
            return cudaErrorInvalidValue;
    }
}

}  // namespace

extern "C" {

es_status_t es_fp8_w8a8_warmup_cache(es_stream_t stream) {
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= FP8_LT_MAX_DEVS) return ES_OK;
    bool capturing = false;
    if (!es_internal::es_stream_capture_query(cu_stream, &capturing) || capturing) return ES_OK;
    if (!ensure_fp8_lt_callbacks_registered()) return ES_OK;
    void* lt_ws = get_fp8_lt_ws(FP8_LT_WS_BYTES, cu_stream);
    if (!lt_ws) return ES_OK;
    Fp8CublasLtApi& api = get_fp8_lt_api();
    auto& tbl = fp8_lt_stream_table();
    std::lock_guard<std::mutex> lk(tbl.mu);
    cublasLtHandle_t lt_handle = nullptr;
    if (!ensure_fp8_lt_slot_locked(api, tbl, dev, cu_stream, false, &lt_handle)) return ES_OK;

    static constexpr int32_t kWarmShapes[][3] = {
        {32, 64, 64}, {64, 128, 128}, {64, 256, 256},
        {128, 512, 512}, {256, 1024, 1024}, {128, 2048, 2048},
    };
    for (const auto& s : kWarmShapes) {
        cublasLtMatmulDesc_t op_desc = nullptr;
        cublasLtMatrixLayout_t b_desc = nullptr, a_desc = nullptr, c_desc = nullptr;
        if (api.desc_create(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) continue;
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        if (api.layout_create(&b_desc, CUDA_R_8F_E4M3, (uint64_t)s[2], (uint64_t)s[1], (int64_t)s[2]) == CUBLAS_STATUS_SUCCESS &&
            api.layout_create(&a_desc, CUDA_R_8F_E4M3, (uint64_t)s[2], (uint64_t)s[0], (int64_t)s[2]) == CUBLAS_STATUS_SUCCESS &&
            api.layout_create(&c_desc, CUDA_R_16F,     (uint64_t)s[1], (uint64_t)s[0], (int64_t)s[1]) == CUBLAS_STATUS_SUCCESS) {
            cublasLtMatmulAlgo_t algo{};
            (void)lookup_or_query_fp8_lt_algo_locked(api, dev, lt_handle, s[0], s[1], s[2], op_desc, b_desc, a_desc, c_desc, algo);
        }
        if (c_desc) api.layout_destroy(c_desc);
        if (a_desc) api.layout_destroy(a_desc);
        if (b_desc) api.layout_destroy(b_desc);
        if (op_desc) api.desc_destroy(op_desc);
    }
    return ES_OK;
}

es_status_t es_fp8_w8a8_linear_f16(
    const uint8_t* a_e4m3,
    const uint8_t* b_e4m3,
    float scale_a,
    float scale_b,
    const void* epilogue_aux_f16,
    void* out_f16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t epilogue_mode,
    int32_t a8_min_tokens,
    es_stream_t stream)
{
    if (!a_e4m3 || !b_e4m3 || !out_f16 || M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    const float combined_scale = scale_a * scale_b;
    const int32_t threshold = (a8_min_tokens > 0) ? a8_min_tokens : 64;

    // Large-M crossover to startup-warmed 64-entry FP8 E4M3 cublasLt dense prefill
    if (M >= threshold && (M & 15) == 0 && (N & 15) == 0) {
        if (run_fp8_cublaslt_gemm(a_e4m3, b_e4m3, combined_scale, (half*)out_f16, M, N, K, (cudaStream_t)stream)) {
            if (epilogue_mode != ES_FP8_EPILOGUE_NONE) {
                const size_t total = (size_t)M * (size_t)N;
                const unsigned blocks = (unsigned)((total + 255ULL) / 256ULL);
                fp8_epilogue_post_f16_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
                    (half*)out_f16, (const half*)epilogue_aux_f16, M, N, epilogue_mode);
                if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
            }
            return ES_OK;
        }
    }

    // Native FP8 W8A8 MMA kernel with fused epilogues
    dim3 grid((unsigned)((N + 31) / 32), (unsigned)((M + 15) / 16), 1u);
    dim3 block(128u, 1u, 1u);
    fp8_w8a8_mma_linear_f16_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        a_e4m3, b_e4m3, combined_scale,
        (const half*)epilogue_aux_f16, (half*)out_f16,
        M, N, K, epilogue_mode);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_gemv_splitk_det_f16(
    const void* x_f16,
    const void* w_f16,
    void* y_f16,
    float* splitk_partials_f32,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t split_k,
    int32_t l2_cold_hint,
    es_stream_t stream)
{
    if (!x_f16 || !w_f16 || !y_f16 || !splitk_partials_f32 ||
        M <= 0 || N <= 0 || K <= 0 || split_k <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    dim3 g1((unsigned)((N + 3) / 4), (unsigned)M, (unsigned)split_k);
    dim3 b1(128u, 1u, 1u);
    gemv_splitk_det_stage1_kernel<<<g1, b1, 0, (cudaStream_t)stream>>>(
        (const half*)x_f16, (const half*)w_f16, splitk_partials_f32,
        M, N, K, split_k, l2_cold_hint);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    const size_t total = (size_t)M * (size_t)N;
    dim3 g2((unsigned)((total + 127ULL) / 128ULL), 1u, 1u);
    gemv_splitk_det_stage2_kernel<<<g2, 128u, 0, (cudaStream_t)stream>>>(
        splitk_partials_f32, (half*)y_f16, M, N, split_k);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_exl3_tall_m_relu2_f16(
    const void* x_f16,
    const uint32_t* trellis_w,
    const void* suh_f16,
    const void* svh_f16,
    void* y_f16,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t bits,
    int32_t cb,
    int32_t apply_relu2,
    int32_t mode3_fp32_accum,
    es_stream_t stream)
{
    if (!x_f16 || !trellis_w || !y_f16 || rows <= 0 ||
        k_dim <= 0 || (k_dim & 15) != 0 || n_dim <= 0 || (n_dim & 15) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int ntiles = n_dim >> 4;
    dim3 grid((unsigned)((ntiles + 3) / 4), (unsigned)((rows + 15) / 16), 1u);
    dim3 block(128u, 1u, 1u);
    cudaError_t err = cudaErrorInvalidValue;
    switch (bits) {
        case 2: err = launch_exl3_tall_cb<2>(grid, block, (cudaStream_t)stream, (const half*)x_f16, trellis_w, (const half*)suh_f16, (const half*)svh_f16, (half*)y_f16, rows, k_dim, n_dim, cb, apply_relu2, mode3_fp32_accum); break;
        case 3: err = launch_exl3_tall_cb<3>(grid, block, (cudaStream_t)stream, (const half*)x_f16, trellis_w, (const half*)suh_f16, (const half*)svh_f16, (half*)y_f16, rows, k_dim, n_dim, cb, apply_relu2, mode3_fp32_accum); break;
        case 4: err = launch_exl3_tall_cb<4>(grid, block, (cudaStream_t)stream, (const half*)x_f16, trellis_w, (const half*)suh_f16, (const half*)svh_f16, (half*)y_f16, rows, k_dim, n_dim, cb, apply_relu2, mode3_fp32_accum); break;
        case 5: err = launch_exl3_tall_cb<5>(grid, block, (cudaStream_t)stream, (const half*)x_f16, trellis_w, (const half*)suh_f16, (const half*)svh_f16, (half*)y_f16, rows, k_dim, n_dim, cb, apply_relu2, mode3_fp32_accum); break;
        case 6: err = launch_exl3_tall_cb<6>(grid, block, (cudaStream_t)stream, (const half*)x_f16, trellis_w, (const half*)suh_f16, (const half*)svh_f16, (half*)y_f16, rows, k_dim, n_dim, cb, apply_relu2, mode3_fp32_accum); break;
        case 8: err = launch_exl3_tall_cb<8>(grid, block, (cudaStream_t)stream, (const half*)x_f16, trellis_w, (const half*)suh_f16, (const half*)svh_f16, (half*)y_f16, rows, k_dim, n_dim, cb, apply_relu2, mode3_fp32_accum); break;
        default: return ES_ERR_UNSUPPORTED;
    }
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
