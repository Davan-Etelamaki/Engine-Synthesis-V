#include "gemv/gemv_common.cuh"
#include "gemv/gemv_wide_common.cuh"
#include <atomic>
#include <cublasLt.h>
#include <dlfcn.h>
#include <mutex>

namespace {

__device__ half g_had_x_scratch[es_internal::HAD_X_SCRATCH_CAP];
__device__ float g_lm_argmax_val[es_internal::LM_ARGMAX_MAX_BLOCKS];
__device__ int32_t g_lm_argmax_idx[es_internal::LM_ARGMAX_MAX_BLOCKS];
__device__ float g_exl3_splitk_buf[es_internal::EXL3_SPLITK_BUF_CAP];
__device__ int32_t g_exl3_splitk_done[es_internal::EXL3_SPLITK_DONE_CAP];
__device__ float g_wide_splitk_buf[es_internal::WIDE_SPLITK_BUF_CAP];
__device__ int32_t g_wide_splitk_done[es_internal::WIDE_SPLITK_DONE_CAP];
__device__ float g_mma_splitk_buf[2097152];
__device__ int32_t g_mma_splitk_done[1024];
__device__ float g_dense_splitk_f32[es_internal::DENSE_SPLITK_K * es_internal::DENSE_SPLITK_MAX_N];
__device__ uint32_t g_fp8_scale_buf[4];

template <bool pre_scale, bool post_scale>
__global__ __launch_bounds__(32)
void exl3_had_128_kernel(
    const half* __restrict__ input_ptr,
    half* __restrict__ output_ptr,
    const half* __restrict__ scale,
    const float r_scale)
{
    int t = threadIdx.x & 31;
    size_t block_off = (size_t)gridDim.y * 128 * blockIdx.x + (size_t)blockIdx.y * 128;
    const half* in_p = input_ptr + block_off;
    half* out_p = output_ptr + block_off;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

    es_half4 v = es_load_128_half_warp(in_p, t);

    if constexpr (pre_scale) {
        es_half4 scales = es_load_128_half_warp(scale + (size_t)blockIdx.y * 128, t);
        v.x = __hmul2(v.x, scales.x);
        v.y = __hmul2(v.y, scales.y);
    }

    float v0 = __half2float(__low2half(v.x));
    float v1 = __half2float(__high2half(v.x));
    float v2 = __half2float(__low2half(v.y));
    float v3 = __half2float(__high2half(v.y));
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;

    es_shuffle_had_f4x32(h0, h1, h2, h3, t);
    v.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
    v.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);

    if constexpr (post_scale) {
        es_half4 scales = es_load_128_half_warp(scale + (size_t)blockIdx.y * 128, t);
        v.x = __hmul2(v.x, scales.x);
        v.y = __hmul2(v.y, scales.y);
    }

    es_store_128_half_warp(out_p, v, t);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <bool pre_scale, bool post_scale>
__global__ __launch_bounds__(128)
void exl3_had_128_w4_kernel(
    const half* __restrict__ input_ptr,
    half* __restrict__ output_ptr,
    const half* __restrict__ scale,
    const float r_scale,
    int32_t rows)
{
    const int warp = threadIdx.x >> 5;
    const int t = threadIdx.x & 31;
    const int row = (int)blockIdx.x * 4 + warp;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

    if (row < rows) {
        const size_t block_off = (size_t)row * (size_t)gridDim.y * 128 + (size_t)blockIdx.y * 128;
        const half* in_p = input_ptr + block_off;
        half* out_p = output_ptr + block_off;

        es_half4 v = es_load_128_half_warp(in_p, t);

        if constexpr (pre_scale) {
            es_half4 scales = es_load_128_half_warp(scale + (size_t)blockIdx.y * 128, t);
            v.x = __hmul2(v.x, scales.x);
            v.y = __hmul2(v.y, scales.y);
        }

        float v0 = __half2float(__low2half(v.x));
        float v1 = __half2float(__high2half(v.x));
        float v2 = __half2float(__low2half(v.y));
        float v3 = __half2float(__high2half(v.y));
        float s0 = v0 + v1;
        float d0 = v0 - v1;
        float s1 = v2 + v3;
        float d1 = v2 - v3;
        float h0 = s0 + s1;
        float h1 = d0 + d1;
        float h2 = s0 - s1;
        float h3 = d0 - d1;

        es_shuffle_had_f4x32(h0, h1, h2, h3, t);
        v.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
        v.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);

        if constexpr (post_scale) {
            es_half4 scales = es_load_128_half_warp(scale + (size_t)blockIdx.y * 128, t);
            v.x = __hmul2(v.x, scales.x);
            v.y = __hmul2(v.y, scales.y);
        }

        es_store_128_half_warp(out_p, v, t);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__global__ __launch_bounds__(128)
void exl3_had_128_w4_absmax_kernel(
    const half* __restrict__ input_ptr,
    half* __restrict__ output_ptr,
    const half* __restrict__ scale,
    const float r_scale,
    int32_t rows,
    uint32_t* __restrict__ d_absmax_u32)
{
    const int warp = threadIdx.x >> 5;
    const int t = threadIdx.x & 31;
    const int row = (int)blockIdx.x * 4 + warp;

    float local_max = 0.0f;
    bool has_nan = false;
    if (row < rows) {
        const size_t block_off = (size_t)row * (size_t)gridDim.y * 128 + (size_t)blockIdx.y * 128;
        const half* in_p = input_ptr + block_off;
        half* out_p = output_ptr + block_off;

        es_half4 v = es_load_128_half_warp(in_p, t);
        es_half4 scales = es_load_128_half_warp(scale + (size_t)blockIdx.y * 128, t);
        v.x = __hmul2(v.x, scales.x);
        v.y = __hmul2(v.y, scales.y);

        float v0 = __half2float(__low2half(v.x));
        float v1 = __half2float(__high2half(v.x));
        float v2 = __half2float(__low2half(v.y));
        float v3 = __half2float(__high2half(v.y));
        float s0 = v0 + v1;
        float d0 = v0 - v1;
        float s1 = v2 + v3;
        float d1 = v2 - v3;
        float h0 = s0 + s1;
        float h1 = d0 + d1;
        float h2 = s0 - s1;
        float h3 = d0 - d1;

        es_shuffle_had_f4x32(h0, h1, h2, h3, t);
        float o0 = h0 * r_scale;
        float o1 = h1 * r_scale;
        float o2 = h2 * r_scale;
        float o3 = h3 * r_scale;
        v.x = __floats2half2_rn(o0, o1);
        v.y = __floats2half2_rn(o2, o3);
        es_store_128_half_warp(out_p, v, t);

        float a0 = fabsf(o0), a1 = fabsf(o1), a2 = fabsf(o2), a3 = fabsf(o3);
        has_nan = isnan(a0) || isnan(a1) || isnan(a2) || isnan(a3);
        local_max = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
    }

    const int warp_nan = __any_sync(0xffffffffu, has_nan) ? 1 : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    __shared__ float sh_max[4];
    __shared__ int sh_nan[4];
    if (t == 0) {
        sh_max[warp] = local_max;
        sh_nan[warp] = warp_nan;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int any_nan = sh_nan[0] | sh_nan[1] | sh_nan[2] | sh_nan[3];
        if (any_nan) {
            // Propagate canonical qNaN instead of masking NaN as 65504.0f.
            atomicMax(d_absmax_u32, 0x7FC00000u);
        } else {
            float m = fmaxf(fmaxf(sh_max[0], sh_max[1]), fmaxf(sh_max[2], sh_max[3]));
            if (m > 0.0f) {
                atomicMax(d_absmax_u32, __float_as_uint(m));
            }
        }
    }
}

struct CublasLtApi {
    using CreateFn = cublasStatus_t (*)(cublasLtHandle_t*);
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
    bool ready = false;
};

static const CublasLtApi& get_cublaslt_api() {
    static CublasLtApi api;
    static std::once_flag once;
    std::call_once(once, []() {
        auto resolve = [](void* handle, const char* sym) -> void* {
            void* p = dlsym(RTLD_DEFAULT, sym);
            if (!p && handle) p = dlsym(handle, sym);
            return p;
        };
        void* dl = nullptr;
        if (!dlsym(RTLD_DEFAULT, "cublasLtMatmul")) {
            dl = dlopen("libcublasLt.so.13", RTLD_LAZY | RTLD_LOCAL);
            if (!dl) dl = dlopen("libcublasLt.so.12", RTLD_LAZY | RTLD_LOCAL);
            if (!dl) dl = dlopen("libcublasLt.so", RTLD_LAZY | RTLD_LOCAL);
        }
        api.create         = reinterpret_cast<CublasLtApi::CreateFn>(resolve(dl, "cublasLtCreate"));
        api.desc_create    = reinterpret_cast<CublasLtApi::DescCreateFn>(resolve(dl, "cublasLtMatmulDescCreate"));
        api.desc_set_attr  = reinterpret_cast<CublasLtApi::DescSetAttrFn>(resolve(dl, "cublasLtMatmulDescSetAttribute"));
        api.desc_destroy   = reinterpret_cast<CublasLtApi::DescDestroyFn>(resolve(dl, "cublasLtMatmulDescDestroy"));
        api.layout_create  = reinterpret_cast<CublasLtApi::LayoutCreateFn>(resolve(dl, "cublasLtMatrixLayoutCreate"));
        api.layout_destroy = reinterpret_cast<CublasLtApi::LayoutDestroyFn>(resolve(dl, "cublasLtMatrixLayoutDestroy"));
        api.pref_create    = reinterpret_cast<CublasLtApi::PrefCreateFn>(resolve(dl, "cublasLtMatmulPreferenceCreate"));
        api.pref_set_attr  = reinterpret_cast<CublasLtApi::PrefSetAttrFn>(resolve(dl, "cublasLtMatmulPreferenceSetAttribute"));
        api.pref_destroy   = reinterpret_cast<CublasLtApi::PrefDestroyFn>(resolve(dl, "cublasLtMatmulPreferenceDestroy"));
        api.get_heuristic  = reinterpret_cast<CublasLtApi::HeuristicFn>(resolve(dl, "cublasLtMatmulAlgoGetHeuristic"));
        api.matmul         = reinterpret_cast<CublasLtApi::MatmulFn>(resolve(dl, "cublasLtMatmul"));
        api.ready = api.create && api.desc_create && api.desc_set_attr && api.desc_destroy &&
                    api.layout_create && api.layout_destroy && api.pref_create && api.pref_set_attr &&
                    api.pref_destroy && api.get_heuristic && api.matmul;
    });
    return api;
}

}  // namespace

namespace es_internal {

struct CublasStreamHandleEntry {
    int dev = -1;
    cudaStream_t stream = nullptr;
    cublasHandle_t handle = nullptr;
};

constexpr int ES_MAX_CUBLAS_STREAM_HANDLES = 64;

struct CublasStreamHandleTable {
    std::mutex mu;
    CublasStreamHandleEntry entries[ES_MAX_CUBLAS_STREAM_HANDLES];
    int count = 0;
};

static CublasStreamHandleTable& cublas_handle_table() {
    static CublasStreamHandleTable tbl;
    return tbl;
}

cublasHandle_t get_es_cublas_handle(cudaStream_t s) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        return nullptr;
    }
    auto& tbl = cublas_handle_table();
    std::lock_guard<std::mutex> lock(tbl.mu);
    for (int i = 0; i < tbl.count; ++i) {
        if (tbl.entries[i].dev == dev && tbl.entries[i].stream == s) {
            return tbl.entries[i].handle;
        }
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(s, &cap_status) == cudaSuccess &&
                            cap_status != cudaStreamCaptureStatusNone);
    if (capturing) {
        // Never hijack another stream's handle or call cublasSetStream on a shared handle during capture.
        return nullptr;
    }
    if (tbl.count < ES_MAX_CUBLAS_STREAM_HANDLES) {
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
            return nullptr;
        }
        cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
        if (cublasSetStream(h, s) != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(h);
            return nullptr;
        }
        tbl.entries[tbl.count++] = {dev, s, h};
        return h;
    }
    // Table full: return nullptr instead of racing a shared handle across streams.
    return nullptr;
}

size_t get_recon_f16_max_bytes() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        return 64ULL * 1024ULL * 1024ULL;
    }
    static std::atomic<size_t> max_bytes[16] = {};
    size_t cached = max_bytes[dev].load(std::memory_order_acquire);
    if (cached != 0) return cached;
    size_t free_b = 0, total_b = 0;
    size_t cap = 64ULL * 1024ULL * 1024ULL;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b >= (48ULL << 30)) {
        cap = ES_RECON_F16_MAX_BYTES;
    }
    max_bytes[dev].store(cap, std::memory_order_release);
    return cap;
}

constexpr int kGemvMaxStreams = 16;

struct GemvStreamSlot {
    cudaStream_t stream = nullptr;
    void* ptr = nullptr;
    bool valid = false;
    bool owned = false;  // true only for cudaMalloc'd buffers (never static __device__ symbols)
};

struct GemvStreamSlotTable {
    std::mutex mu;
    GemvStreamSlot slots[16][kGemvMaxStreams];
};

static void gemv_free_on_dev(int dev, void* ptr) {
    if (!ptr) return;
    int orig_dev = -1;
    bool switched = false;
    if (cudaGetDevice(&orig_dev) == cudaSuccess && orig_dev != dev) {
        if (cudaSetDevice(dev) == cudaSuccess) switched = true;
    }
    if (cudaFree(ptr) != cudaSuccess) {
        (void)cudaGetLastError();
    }
    if (switched) {
        (void)cudaSetDevice(orig_dev);
    }
}

static void gemv_release_slot_table(GemvStreamSlotTable& tbl, cudaStream_t s) {
    int free_devs[16 * kGemvMaxStreams];
    void* free_ptrs[16 * kGemvMaxStreams];
    int n_free = 0;
    {
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int dev = 0; dev < 16; ++dev) {
            for (int i = 0; i < kGemvMaxStreams; ++i) {
                GemvStreamSlot& slot = tbl.slots[dev][i];
                if (slot.valid && slot.stream == s) {
                    void* p = slot.ptr;
                    const bool owned = slot.owned;
                    slot = {};
                    if (owned && p) {
                        free_devs[n_free] = dev;
                        free_ptrs[n_free] = p;
                        ++n_free;
                    }
                }
            }
        }
    }
    if (n_free > 0) {
        (void)cudaStreamSynchronize(s);
        for (int k = 0; k < n_free; ++k) gemv_free_on_dev(free_devs[k], free_ptrs[k]);
    }
}

template <typename T>
static T* gemv_get_symbol_or_alloc_stream(
    GemvStreamSlotTable& tbl,
    void* sym_addr,
    size_t count,
    bool zero_init,
    cudaStream_t s)
{
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
    std::lock_guard<std::mutex> lock(tbl.mu);

    bool sym_in_use = false;
    int free_idx = -1;
    for (int i = 0; i < kGemvMaxStreams; ++i) {
        GemvStreamSlot& slot = tbl.slots[dev][i];
        if (slot.valid) {
            if (slot.stream == s) {
                return reinterpret_cast<T*>(slot.ptr);
            }
            if (!slot.owned) sym_in_use = true;
        } else if (free_idx < 0) {
            free_idx = i;
        }
    }
    if (free_idx < 0) return nullptr;

    void* p = nullptr;
    bool owned = false;
    if (!sym_in_use) {
        p = sym_addr;
        if (!p) return nullptr;
    } else {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(s, &cap_status) == cudaSuccess &&
            cap_status != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
        const size_t bytes = count * sizeof(T);
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        if (zero_init && cudaMemsetAsync(p, 0, bytes, s) != cudaSuccess) {
            (void)cudaGetLastError();
            cudaFree(p);
            return nullptr;
        }
        owned = true;
    }

    tbl.slots[dev][free_idx].stream = s;
    tbl.slots[dev][free_idx].ptr = p;
    tbl.slots[dev][free_idx].valid = true;
    tbl.slots[dev][free_idx].owned = owned;
    return reinterpret_cast<T*>(p);
}

static GemvStreamSlotTable& g_fp8_scale_tbl() { static GemvStreamSlotTable t; return t; }
static GemvStreamSlotTable& g_had_x_tbl() { static GemvStreamSlotTable t; return t; }
static GemvStreamSlotTable& g_exl3_splitk_buf_tbl() { static GemvStreamSlotTable t; return t; }
static GemvStreamSlotTable& g_exl3_splitk_done_tbl() { static GemvStreamSlotTable t; return t; }
static GemvStreamSlotTable& g_mma_splitk_buf_tbl() { static GemvStreamSlotTable t; return t; }
static GemvStreamSlotTable& g_mma_splitk_done_tbl() { static GemvStreamSlotTable t; return t; }
static GemvStreamSlotTable& g_dense_splitk_tbl() { static GemvStreamSlotTable t; return t; }
static GemvStreamSlotTable& g_lm_argmax_val_tbl() { static GemvStreamSlotTable t; return t; }
static GemvStreamSlotTable& g_lm_argmax_idx_tbl() { static GemvStreamSlotTable t; return t; }

static int gemv_lookup_or_assign_stream_slot(
    cudaStream_t (&streams)[16][kGemvMaxStreams],
    bool (&valid)[16][kGemvMaxStreams],
    int dev,
    cudaStream_t s)
{
    for (int i = 0; i < kGemvMaxStreams; ++i) {
        if (valid[dev][i] && streams[dev][i] == s) return i;
    }
    for (int i = 0; i < kGemvMaxStreams; ++i) {
        if (!valid[dev][i]) {
            valid[dev][i] = true;
            streams[dev][i] = s;
            return i;
        }
    }
    return -1;
}

struct GemvRetiredPtr {
    void* ptr;
    GemvRetiredPtr* next;
};

static bool gemv_stream_is_capturing(cudaStream_t s) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    return (cudaStreamIsCapturing(s, &cap_status) == cudaSuccess &&
            cap_status != cudaStreamCaptureStatusNone);
}

static bool gemv_retire_or_free(void* old_ptr, void* new_ptr, bool& pinned, GemvRetiredPtr*& retired) {
    if (!old_ptr) return true;
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void)cudaGetLastError();
        if (new_ptr) (void)cudaFree(new_ptr);
        return false;
    }
    if (pinned) {
        retired = new GemvRetiredPtr{old_ptr, retired};
    } else if (cudaFree(old_ptr) != cudaSuccess) {
        (void)cudaGetLastError();
    }
    pinned = false;
    return true;
}

struct ReconF16ScratchTable {
    std::mutex mu;
    cudaStream_t streams[16][kGemvMaxStreams] = {};
    bool valid[16][kGemvMaxStreams] = {};
    half* ptrs[16][kGemvMaxStreams] = {};
    size_t caps[16][kGemvMaxStreams] = {};
    bool pinned[16][kGemvMaxStreams] = {};
    GemvRetiredPtr* retired[16][kGemvMaxStreams] = {};
};
static ReconF16ScratchTable& g_recon_f16_tbl() { static ReconF16ScratchTable t; return t; }

struct AuxF16ScratchTable {
    std::mutex mu;
    cudaStream_t streams[2][16][kGemvMaxStreams] = {};
    bool valid[2][16][kGemvMaxStreams] = {};
    half* decode_ptrs[2][16][kGemvMaxStreams] = {};
    half* prefill_ptrs[2][16][kGemvMaxStreams] = {};
    size_t prefill_caps[2][16][kGemvMaxStreams] = {};
    bool prefill_pinned[2][16][kGemvMaxStreams] = {};
    GemvRetiredPtr* prefill_retired[2][16][kGemvMaxStreams] = {};
};
static AuxF16ScratchTable& g_aux_f16_tbl() { static AuxF16ScratchTable t; return t; }

struct Fp8XScratchTable {
    std::mutex mu;
    cudaStream_t streams[16][kGemvMaxStreams] = {};
    bool valid[16][kGemvMaxStreams] = {};
    void* ptrs[16][kGemvMaxStreams] = {};
    size_t caps[16][kGemvMaxStreams] = {};
    bool pinned[16][kGemvMaxStreams] = {};
    GemvRetiredPtr* retired[16][kGemvMaxStreams] = {};
};
static Fp8XScratchTable& g_fp8_x_tbl() { static Fp8XScratchTable t; return t; }

struct WideSplitKSlot {
    cudaStream_t stream = nullptr;
    float* partials = nullptr;
    int32_t* done = nullptr;
    bool valid = false;
    bool owned = false;
};
struct WideSplitKTable {
    std::mutex mu;
    WideSplitKSlot slots[16][kGemvMaxStreams];
};
static WideSplitKTable& g_wide_splitk_tbl() { static WideSplitKTable t; return t; }

struct CublasLtWsTable {
    std::mutex mu;
    cublasLtHandle_t handles[16] = {};
    cudaStream_t ws_streams[16][kGemvMaxStreams] = {};
    bool ws_valid[16][kGemvMaxStreams] = {};
    void* ws_ptrs[16][kGemvMaxStreams] = {};
    size_t ws_caps[16][kGemvMaxStreams] = {};
};
static CublasLtWsTable& g_cublaslt_tbl() { static CublasLtWsTable t; return t; }

static void gemv_free_retired_list(int dev, GemvRetiredPtr*& head) {
    while (head) {
        GemvRetiredPtr* cur = head;
        head = cur->next;
        gemv_free_on_dev(dev, cur->ptr);
        delete cur;
    }
}

half* get_recon_f16_scratch(size_t need_bytes, cudaStream_t s) {
    if (need_bytes == 0 || need_bytes > get_recon_f16_max_bytes()) {
        return nullptr;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        return nullptr;
    }
    const bool capturing = gemv_stream_is_capturing(s);
    auto& tbl = g_recon_f16_tbl();
    std::lock_guard<std::mutex> lock(tbl.mu);
    const int slot = gemv_lookup_or_assign_stream_slot(tbl.streams, tbl.valid, dev, s);
    if (slot < 0) return nullptr;
    if (tbl.ptrs[dev][slot] && tbl.caps[dev][slot] >= need_bytes) {
        if (capturing) tbl.pinned[dev][slot] = true;
        return tbl.ptrs[dev][slot];
    }
    if (capturing) return nullptr;
    const size_t max_b = get_recon_f16_max_bytes();
    const size_t floor_b = (max_b >= (256ULL << 20)) ? (128ULL << 20) : (64ULL << 20);
    size_t alloc_bytes = (need_bytes < floor_b) ? floor_b : need_bytes;
    if (alloc_bytes > max_b) alloc_bytes = max_b;
    half* p = nullptr;
    if (cudaMalloc(&p, alloc_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        if (alloc_bytes == need_bytes || cudaMalloc(&p, need_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        alloc_bytes = need_bytes;
    }
    if (!gemv_retire_or_free(tbl.ptrs[dev][slot], p, tbl.pinned[dev][slot], tbl.retired[dev][slot])) {
        return nullptr;
    }
    tbl.ptrs[dev][slot] = p;
    tbl.caps[dev][slot] = alloc_bytes;
    return p;
}

half* get_aux_f16_scratch(int slot, size_t need_bytes, cudaStream_t s) {
    if (need_bytes == 0 || slot < 0 || slot >= 2) return nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
    constexpr size_t kAuxDecodeCapBytes = 4ULL * 1024ULL * 1024ULL;
    constexpr size_t kAuxPrefillFloorBytes = 16ULL * 1024ULL * 1024ULL;
    const bool capturing = gemv_stream_is_capturing(s);
    auto& tbl = g_aux_f16_tbl();
    std::lock_guard<std::mutex> lock(tbl.mu);
    const int st_idx = gemv_lookup_or_assign_stream_slot(tbl.streams[slot], tbl.valid[slot], dev, s);
    if (st_idx < 0) return nullptr;
    if (need_bytes <= kAuxDecodeCapBytes) {
        if (tbl.decode_ptrs[slot][dev][st_idx]) return tbl.decode_ptrs[slot][dev][st_idx];
        if (capturing) return nullptr;
        half* p = nullptr;
        if (cudaMalloc(&p, kAuxDecodeCapBytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        tbl.decode_ptrs[slot][dev][st_idx] = p;
        return p;
    }
    if (tbl.prefill_ptrs[slot][dev][st_idx] && tbl.prefill_caps[slot][dev][st_idx] >= need_bytes) {
        if (capturing) tbl.prefill_pinned[slot][dev][st_idx] = true;
        return tbl.prefill_ptrs[slot][dev][st_idx];
    }
    if (capturing) return nullptr;
    size_t alloc_bytes = (need_bytes < kAuxPrefillFloorBytes) ? kAuxPrefillFloorBytes : need_bytes;
    half* p = nullptr;
    if (cudaMalloc(&p, alloc_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        if (alloc_bytes == need_bytes || cudaMalloc(&p, need_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        alloc_bytes = need_bytes;
    }
    if (!gemv_retire_or_free(tbl.prefill_ptrs[slot][dev][st_idx], p,
                             tbl.prefill_pinned[slot][dev][st_idx],
                             tbl.prefill_retired[slot][dev][st_idx])) {
        return nullptr;
    }
    tbl.prefill_ptrs[slot][dev][st_idx] = p;
    tbl.prefill_caps[slot][dev][st_idx] = alloc_bytes;
    return p;
}

void* get_fp8_x_scratch(size_t need_bytes, cudaStream_t s) {
    if (need_bytes == 0) return nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
    constexpr size_t kFp8XFloorBytes = 8ULL * 1024ULL * 1024ULL;
    const bool capturing = gemv_stream_is_capturing(s);
    auto& tbl = g_fp8_x_tbl();
    std::lock_guard<std::mutex> lock(tbl.mu);
    const int slot = gemv_lookup_or_assign_stream_slot(tbl.streams, tbl.valid, dev, s);
    if (slot < 0) return nullptr;
    if (tbl.ptrs[dev][slot] && tbl.caps[dev][slot] >= need_bytes) {
        if (capturing) tbl.pinned[dev][slot] = true;
        return tbl.ptrs[dev][slot];
    }
    if (capturing) return nullptr;
    size_t alloc_bytes = (need_bytes < kFp8XFloorBytes) ? kFp8XFloorBytes : need_bytes;
    void* p = nullptr;
    if (cudaMalloc(&p, alloc_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        if (alloc_bytes == need_bytes || cudaMalloc(&p, need_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        alloc_bytes = need_bytes;
    }
    if (!gemv_retire_or_free(tbl.ptrs[dev][slot], p, tbl.pinned[dev][slot], tbl.retired[dev][slot])) {
        return nullptr;
    }
    tbl.ptrs[dev][slot] = p;
    tbl.caps[dev][slot] = alloc_bytes;
    return p;
}

uint32_t* get_fp8_scale_buf(cudaStream_t s) {
    void* sym = nullptr;
    if (cudaGetSymbolAddress(&sym, g_fp8_scale_buf) != cudaSuccess) return nullptr;
    return gemv_get_symbol_or_alloc_stream<uint32_t>(g_fp8_scale_tbl(), sym, 4, false, s);
}

bool device_supports_fp8_prefill() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    static std::atomic<int8_t> cached[16] = {};
    int8_t c = cached[dev].load(std::memory_order_relaxed);
    if (c != 0) return c == 2;
    int major = 0, minor = 0;
    bool ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
               cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
               (major > 8 || (major == 8 && minor >= 9)));
    cached[dev].store(ok ? 2 : 1, std::memory_order_relaxed);
    return ok;
}

bool run_cublaslt_fp8_matmul(
    const void* w_fp8_nk,
    const void* x_fp8_rk,
    void* y_f16_rn,
    const float* d_scale_w,
    const float* d_scale_x,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    cudaStream_t stream)
{
    const CublasLtApi& api = get_cublaslt_api();
    if (!api.ready) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;

    struct PlanCacheEntry {
        bool valid = false;
        int dev = -1;
        int32_t m = 0, n = 0, k = 0;
        cudaDataType_t a_type = CUDA_R_8F_E4M3;
        cudaDataType_t b_type = CUDA_R_8F_E4M3;
        cudaDataType_t c_type = CUDA_R_16F;
        int64_t lda = 0, ldb = 0, ldc = 0;
        const float* sa = nullptr;
        const float* sb = nullptr;
        size_t ws_bytes = 0;
        cublasLtMatmulDesc_t op_desc = nullptr;
        cublasLtMatrixLayout_t a_desc = nullptr;
        cublasLtMatrixLayout_t b_desc = nullptr;
        cublasLtMatrixLayout_t c_desc = nullptr;
        cublasLtMatmulAlgo_t algo = {};
    };
    constexpr int CACHE_SZ = 256;
    constexpr int PROBE_MAX = 16;

    const int32_t m = n_dim;
    const int32_t n = rows;
    const int32_t k = k_dim;
    const cudaDataType_t a_type = CUDA_R_8F_E4M3;
    const cudaDataType_t b_type = CUDA_R_8F_E4M3;
    const cudaDataType_t c_type = CUDA_R_16F;
    const int64_t lda = (int64_t)k_dim;
    const int64_t ldb = (int64_t)k_dim;
    const int64_t ldc = (int64_t)n_dim;

    cublasLtHandle_t lt_h = nullptr;
    void* ws_ptr = nullptr;
    size_t ws_bytes = 0;
    bool plan_hit = false;
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t cached_algo = {};

    auto& lt_tbl = g_cublaslt_tbl();
    auto& mu = lt_tbl.mu;
    auto& handles = lt_tbl.handles;
    auto& ws_streams = lt_tbl.ws_streams;
    auto& ws_valid = lt_tbl.ws_valid;
    auto& ws_ptrs = lt_tbl.ws_ptrs;
    auto& ws_caps = lt_tbl.ws_caps;
    static PlanCacheEntry plan_cache[CACHE_SZ];

    uint64_t pa = reinterpret_cast<uintptr_t>(d_scale_w);
    uint64_t pb = reinterpret_cast<uintptr_t>(d_scale_x);
    uint32_t h = (uint32_t)dev * 2654435761u ^
                 ((uint32_t)m * 2246822519u) ^ ((uint32_t)n * 3266489917u) ^
                 ((uint32_t)k * 668265263u) ^
                 ((uint32_t)a_type * 374761393u) ^ ((uint32_t)b_type * 668265263u) ^
                 ((uint32_t)c_type * 2246822519u) ^
                 ((uint32_t)lda * 40503u) ^ ((uint32_t)ldb * 1597334677u) ^
                 ((uint32_t)ldc * 2654435761u) ^
                 (uint32_t)(pa ^ (pa >> 16)) ^
                 ((uint32_t)(pb ^ (pb >> 16)) * 1597334677u);
    int base_slot = (int)(h & (CACHE_SZ - 1));

    std::unique_lock<std::mutex> lock(mu);
    lt_h = handles[dev];
    if (!lt_h) {
        if (api.create(&lt_h) != CUBLAS_STATUS_SUCCESS) return false;
        handles[dev] = lt_h;
    }
    const int ws_slot = gemv_lookup_or_assign_stream_slot(ws_streams, ws_valid, dev, stream);
    if (ws_slot >= 0) {
        if (!ws_ptrs[dev][ws_slot]) {
            cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
            bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                              cap_status != cudaStreamCaptureStatusNone);
            if (!capturing) {
                size_t want = (get_recon_f16_max_bytes() >= (256ULL << 20))
                    ? (32ULL * 1024ULL * 1024ULL)
                    : (16ULL * 1024ULL * 1024ULL);
                void* p = nullptr;
                if (cudaMalloc(&p, want) == cudaSuccess) {
                    ws_ptrs[dev][ws_slot] = p;
                    ws_caps[dev][ws_slot] = want;
                }
            }
        }
        ws_ptr = ws_ptrs[dev][ws_slot];
        ws_bytes = ws_caps[dev][ws_slot];
    }
    for (int p = 0; p < PROBE_MAX; ++p) {
        const PlanCacheEntry& e = plan_cache[(base_slot + p) & (CACHE_SZ - 1)];
        if (!e.valid) break;
        if (e.dev == dev && e.m == m && e.n == n && e.k == k &&
            e.a_type == a_type && e.b_type == b_type && e.c_type == c_type &&
            e.lda == lda && e.ldb == ldb && e.ldc == ldc &&
            e.sa == d_scale_w && e.sb == d_scale_x && e.ws_bytes == ws_bytes) {
            op_desc = e.op_desc;
            a_desc = e.a_desc;
            b_desc = e.b_desc;
            c_desc = e.c_desc;
            cached_algo = e.algo;
            plan_hit = true;
            break;
        }
    }

    if (!plan_hit) {
        lock.unlock();
        cublasLtMatmulPreference_t pref = nullptr;
        auto cleanup_new = [&]() {
            if (pref) api.pref_destroy(pref);
            if (c_desc) api.layout_destroy(c_desc);
            if (b_desc) api.layout_destroy(b_desc);
            if (a_desc) api.layout_destroy(a_desc);
            if (op_desc) api.desc_destroy(op_desc);
        };

        if (api.desc_create(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
            cleanup_new();
            return false;
        }
        cublasOperation_t op_t = CUBLAS_OP_T;
        cublasOperation_t op_n = CUBLAS_OP_N;
        int8_t fast_accum = 1;
        const void* a_scale_p = (const void*)d_scale_w;
        const void* b_scale_p = (const void*)d_scale_x;
        if (api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) != CUBLAS_STATUS_SUCCESS ||
            api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS ||
            api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale_p, sizeof(a_scale_p)) != CUBLAS_STATUS_SUCCESS ||
            api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale_p, sizeof(b_scale_p)) != CUBLAS_STATUS_SUCCESS ||
            api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)) != CUBLAS_STATUS_SUCCESS) {
            cleanup_new();
            return false;
        }

        if (api.layout_create(&a_desc, a_type, (uint64_t)k, (uint64_t)m, lda) != CUBLAS_STATUS_SUCCESS ||
            api.layout_create(&b_desc, b_type, (uint64_t)k, (uint64_t)n, ldb) != CUBLAS_STATUS_SUCCESS ||
            api.layout_create(&c_desc, c_type, (uint64_t)m, (uint64_t)n, ldc) != CUBLAS_STATUS_SUCCESS ||
            api.pref_create(&pref) != CUBLAS_STATUS_SUCCESS) {
            cleanup_new();
            return false;
        }

        uint64_t max_ws = (uint64_t)ws_bytes;
        if (api.pref_set_attr(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)) != CUBLAS_STATUS_SUCCESS) {
            cleanup_new();
            return false;
        }

        cublasLtMatmulHeuristicResult_t heuristic = {};
        int returned_results = 0;
        cublasStatus_t hst = api.get_heuristic(
            lt_h, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &heuristic, &returned_results);
        api.pref_destroy(pref);
        pref = nullptr;
        if (hst != CUBLAS_STATUS_SUCCESS || returned_results <= 0) {
            cleanup_new();
            return false;
        }
        cached_algo = heuristic.algo;

        lock.lock();
        int ins_slot = base_slot;
        for (int p = 0; p < PROBE_MAX; ++p) {
            int s = (base_slot + p) & (CACHE_SZ - 1);
            if (!plan_cache[s].valid) {
                ins_slot = s;
                break;
            }
            if (plan_cache[s].dev == dev && plan_cache[s].m == m &&
                plan_cache[s].n == n && plan_cache[s].k == k &&
                plan_cache[s].a_type == a_type && plan_cache[s].b_type == b_type &&
                plan_cache[s].c_type == c_type && plan_cache[s].lda == lda &&
                plan_cache[s].ldb == ldb && plan_cache[s].ldc == ldc &&
                plan_cache[s].sa == d_scale_w && plan_cache[s].sb == d_scale_x &&
                plan_cache[s].ws_bytes == ws_bytes) {
                cleanup_new();
                op_desc = plan_cache[s].op_desc;
                a_desc = plan_cache[s].a_desc;
                b_desc = plan_cache[s].b_desc;
                c_desc = plan_cache[s].c_desc;
                cached_algo = plan_cache[s].algo;
                ins_slot = -1;
                break;
            }
        }
        if (ins_slot >= 0) {
            PlanCacheEntry& dst = plan_cache[ins_slot];
            if (dst.valid) {
                if (dst.c_desc) api.layout_destroy(dst.c_desc);
                if (dst.b_desc) api.layout_destroy(dst.b_desc);
                if (dst.a_desc) api.layout_destroy(dst.a_desc);
                if (dst.op_desc) api.desc_destroy(dst.op_desc);
            }
            dst = PlanCacheEntry{true, dev, m, n, k, a_type, b_type, c_type,
                                 lda, ldb, ldc, d_scale_w, d_scale_x, ws_bytes,
                                 op_desc, a_desc, b_desc, c_desc, cached_algo};
        }
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t st = api.matmul(
        lt_h, op_desc,
        &alpha,
        w_fp8_nk, a_desc,
        x_fp8_rk, b_desc,
        &beta,
        y_f16_rn, c_desc,
        y_f16_rn, c_desc,
        &cached_algo,
        ws_ptr, ws_bytes,
        stream);
    return st == CUBLAS_STATUS_SUCCESS;
}

half* get_had_x_scratch(cudaStream_t s) {
    void* sym = nullptr;
    if (cudaGetSymbolAddress(&sym, g_had_x_scratch) != cudaSuccess) return nullptr;
    return gemv_get_symbol_or_alloc_stream<half>(g_had_x_tbl(), sym, HAD_X_SCRATCH_CAP, false, s);
}

float* get_exl3_splitk_buf(cudaStream_t s) {
    void* sym = nullptr;
    if (cudaGetSymbolAddress(&sym, g_exl3_splitk_buf) != cudaSuccess) return nullptr;
    return gemv_get_symbol_or_alloc_stream<float>(g_exl3_splitk_buf_tbl(), sym, EXL3_SPLITK_BUF_CAP, false, s);
}

int32_t* get_exl3_splitk_done(cudaStream_t s) {
    void* sym = nullptr;
    if (cudaGetSymbolAddress(&sym, g_exl3_splitk_done) != cudaSuccess) return nullptr;
    return gemv_get_symbol_or_alloc_stream<int32_t>(g_exl3_splitk_done_tbl(), sym, EXL3_SPLITK_DONE_CAP, true, s);
}

float* get_mma_splitk_buf(cudaStream_t s) {
    void* sym = nullptr;
    if (cudaGetSymbolAddress(&sym, g_mma_splitk_buf) != cudaSuccess) return nullptr;
    return gemv_get_symbol_or_alloc_stream<float>(g_mma_splitk_buf_tbl(), sym, 2097152ULL, false, s);
}

int32_t* get_mma_splitk_done(cudaStream_t s) {
    void* sym = nullptr;
    if (cudaGetSymbolAddress(&sym, g_mma_splitk_done) != cudaSuccess) return nullptr;
    return gemv_get_symbol_or_alloc_stream<int32_t>(g_mma_splitk_done_tbl(), sym, 1024ULL, true, s);
}

bool get_wide_splitk_ptrs(cudaStream_t stream, float** partials_out, int32_t** done_out) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    auto& tbl = g_wide_splitk_tbl();
    std::lock_guard<std::mutex> lock(tbl.mu);

    bool sym_in_use = false;
    int free_idx = -1;
    for (int i = 0; i < kGemvMaxStreams; ++i) {
        WideSplitKSlot& slot = tbl.slots[dev][i];
        if (slot.valid) {
            if (slot.stream == stream) {
                *partials_out = slot.partials;
                *done_out = slot.done;
                return true;
            }
            if (!slot.owned) sym_in_use = true;
        } else if (free_idx < 0) {
            free_idx = i;
        }
    }
    if (free_idx < 0) return false;

    float* p = nullptr;
    int32_t* d = nullptr;
    bool owned = false;
    if (!sym_in_use) {
        if (cudaGetSymbolAddress((void**)&p, g_wide_splitk_buf) != cudaSuccess ||
            cudaGetSymbolAddress((void**)&d, g_wide_splitk_done) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    } else {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
            cap_status != cudaStreamCaptureStatusNone) {
            return false;
        }
        if (cudaMalloc(&p, WIDE_SPLITK_BUF_CAP * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (cudaMalloc(&d, (size_t)WIDE_SPLITK_DONE_CAP * sizeof(int32_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            cudaFree(p);
            return false;
        }
        if (cudaMemsetAsync(d, 0, (size_t)WIDE_SPLITK_DONE_CAP * sizeof(int32_t), stream) != cudaSuccess) {
            (void)cudaGetLastError();
            cudaFree(d);
            cudaFree(p);
            return false;
        }
        owned = true;
    }

    tbl.slots[dev][free_idx].stream = stream;
    tbl.slots[dev][free_idx].partials = p;
    tbl.slots[dev][free_idx].done = d;
    tbl.slots[dev][free_idx].valid = true;
    tbl.slots[dev][free_idx].owned = owned;
    *partials_out = p;
    *done_out = d;
    return true;
}

float* get_dense_splitk_f32_stream(cudaStream_t s) {
    void* sym = nullptr;
    if (cudaGetSymbolAddress(&sym, g_dense_splitk_f32) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    return gemv_get_symbol_or_alloc_stream<float>(
        g_dense_splitk_tbl(), sym, (size_t)DENSE_SPLITK_K * (size_t)DENSE_SPLITK_MAX_N, false, s);
}

float* get_dense_splitk_f32() {
    return get_dense_splitk_f32_stream(nullptr);
}

bool get_lm_argmax_bufs_stream(cudaStream_t s, float** out_vals, int32_t** out_idxs) {
    void* sym_v = nullptr;
    void* sym_i = nullptr;
    if (cudaGetSymbolAddress(&sym_v, g_lm_argmax_val) != cudaSuccess ||
        cudaGetSymbolAddress(&sym_i, g_lm_argmax_idx) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    float* v = gemv_get_symbol_or_alloc_stream<float>(
        g_lm_argmax_val_tbl(), sym_v, (size_t)LM_ARGMAX_MAX_BLOCKS, false, s);
    int32_t* idx = gemv_get_symbol_or_alloc_stream<int32_t>(
        g_lm_argmax_idx_tbl(), sym_i, (size_t)LM_ARGMAX_MAX_BLOCKS, false, s);
    if (!v || !idx) return false;
    *out_vals = v;
    *out_idxs = idx;
    return true;
}

static void release_gemv_stream_slots(cudaStream_t s) {
    {
        auto& tbl = g_recon_f16_tbl();
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int dev = 0; dev < 16; ++dev) {
            for (int i = 0; i < kGemvMaxStreams; ++i) {
                if (tbl.valid[dev][i] && tbl.streams[dev][i] == s) {
                    gemv_free_on_dev(dev, tbl.ptrs[dev][i]);
                    gemv_free_retired_list(dev, tbl.retired[dev][i]);
                    tbl.ptrs[dev][i] = nullptr;
                    tbl.caps[dev][i] = 0;
                    tbl.pinned[dev][i] = false;
                    tbl.streams[dev][i] = nullptr;
                    tbl.valid[dev][i] = false;
                }
            }
        }
    }
    {
        auto& tbl = g_aux_f16_tbl();
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int slot = 0; slot < 2; ++slot) {
            for (int dev = 0; dev < 16; ++dev) {
                for (int i = 0; i < kGemvMaxStreams; ++i) {
                    if (tbl.valid[slot][dev][i] && tbl.streams[slot][dev][i] == s) {
                        gemv_free_on_dev(dev, tbl.decode_ptrs[slot][dev][i]);
                        gemv_free_on_dev(dev, tbl.prefill_ptrs[slot][dev][i]);
                        gemv_free_retired_list(dev, tbl.prefill_retired[slot][dev][i]);
                        tbl.decode_ptrs[slot][dev][i] = nullptr;
                        tbl.prefill_ptrs[slot][dev][i] = nullptr;
                        tbl.prefill_caps[slot][dev][i] = 0;
                        tbl.prefill_pinned[slot][dev][i] = false;
                        tbl.streams[slot][dev][i] = nullptr;
                        tbl.valid[slot][dev][i] = false;
                    }
                }
            }
        }
    }
    {
        auto& tbl = g_fp8_x_tbl();
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int dev = 0; dev < 16; ++dev) {
            for (int i = 0; i < kGemvMaxStreams; ++i) {
                if (tbl.valid[dev][i] && tbl.streams[dev][i] == s) {
                    gemv_free_on_dev(dev, tbl.ptrs[dev][i]);
                    gemv_free_retired_list(dev, tbl.retired[dev][i]);
                    tbl.ptrs[dev][i] = nullptr;
                    tbl.caps[dev][i] = 0;
                    tbl.pinned[dev][i] = false;
                    tbl.streams[dev][i] = nullptr;
                    tbl.valid[dev][i] = false;
                }
            }
        }
    }
    {
        auto& tbl = g_cublaslt_tbl();
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int dev = 0; dev < 16; ++dev) {
            for (int i = 0; i < kGemvMaxStreams; ++i) {
                if (tbl.ws_valid[dev][i] && tbl.ws_streams[dev][i] == s) {
                    gemv_free_on_dev(dev, tbl.ws_ptrs[dev][i]);
                    tbl.ws_ptrs[dev][i] = nullptr;
                    tbl.ws_caps[dev][i] = 0;
                    tbl.ws_streams[dev][i] = nullptr;
                    tbl.ws_valid[dev][i] = false;
                }
            }
        }
    }
    {
        auto& tbl = g_wide_splitk_tbl();
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int dev = 0; dev < 16; ++dev) {
            for (int i = 0; i < kGemvMaxStreams; ++i) {
                WideSplitKSlot& slot = tbl.slots[dev][i];
                if (slot.valid && slot.stream == s) {
                    float* p = slot.partials;
                    int32_t* d = slot.done;
                    const bool owned = slot.owned;
                    slot = {};
                    if (owned) {
                        gemv_free_on_dev(dev, d);
                        gemv_free_on_dev(dev, p);
                    }
                }
            }
        }
    }
    gemv_release_slot_table(g_fp8_scale_tbl(), s);
    gemv_release_slot_table(g_had_x_tbl(), s);
    gemv_release_slot_table(g_exl3_splitk_buf_tbl(), s);
    gemv_release_slot_table(g_exl3_splitk_done_tbl(), s);
    gemv_release_slot_table(g_mma_splitk_buf_tbl(), s);
    gemv_release_slot_table(g_mma_splitk_done_tbl(), s);
    gemv_release_slot_table(g_dense_splitk_tbl(), s);
    gemv_release_slot_table(g_lm_argmax_val_tbl(), s);
    gemv_release_slot_table(g_lm_argmax_idx_tbl(), s);
}

bool get_lm_argmax_bufs(float** out_vals, int32_t** out_idxs) {
    return get_lm_argmax_bufs_stream(nullptr, out_vals, out_idxs);
}

cudaError_t es_exl3_launch_had128(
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
    if (use_w4) {
        dim3 grid((unsigned)((rows + 3) / 4), (unsigned)(dim / 128), 1);
        if (pre_scale && !post_scale) {
            if (use_pdl) return launch_kernel_pdl(exl3_had_128_w4_kernel<true, false>, grid, dim3(128, 1, 1), 0, stream, input_ptr, output_ptr, scale_ptr, r_scale, rows);
            exl3_had_128_w4_kernel<true, false><<<grid, 128, 0, stream>>>(input_ptr, output_ptr, scale_ptr, r_scale, rows);
            return cudaGetLastError();
        }
        if (!pre_scale && post_scale) {
            if (use_pdl) return launch_kernel_pdl(exl3_had_128_w4_kernel<false, true>, grid, dim3(128, 1, 1), 0, stream, input_ptr, output_ptr, scale_ptr, r_scale, rows);
            exl3_had_128_w4_kernel<false, true><<<grid, 128, 0, stream>>>(input_ptr, output_ptr, scale_ptr, r_scale, rows);
            return cudaGetLastError();
        }
        return cudaErrorInvalidValue;
    }
    dim3 grid((unsigned)rows, (unsigned)(dim / 128), 1);
    if (pre_scale && !post_scale) {
        if (use_pdl) return launch_kernel_pdl(exl3_had_128_kernel<true, false>, grid, dim3(32, 1, 1), 0, stream, input_ptr, output_ptr, scale_ptr, r_scale);
        exl3_had_128_kernel<true, false><<<grid, 32, 0, stream>>>(input_ptr, output_ptr, scale_ptr, r_scale);
        return cudaGetLastError();
    }
    if (!pre_scale && post_scale) {
        if (use_pdl) return launch_kernel_pdl(exl3_had_128_kernel<false, true>, grid, dim3(32, 1, 1), 0, stream, input_ptr, output_ptr, scale_ptr, r_scale);
        exl3_had_128_kernel<false, true><<<grid, 32, 0, stream>>>(input_ptr, output_ptr, scale_ptr, r_scale);
        return cudaGetLastError();
    }
    return cudaErrorInvalidValue;
}

cudaError_t es_exl3_launch_had128_absmax(
    const half* input_ptr,
    half* output_ptr,
    const half* scale_ptr,
    float r_scale,
    int32_t rows,
    int32_t dim,
    uint32_t* d_absmax_u32,
    cudaStream_t stream)
{
    dim3 grid((unsigned)((rows + 3) / 4), (unsigned)(dim / 128), 1);
    exl3_had_128_w4_absmax_kernel<<<grid, 128, 0, stream>>>(
        input_ptr, output_ptr, scale_ptr, r_scale, rows, d_absmax_u32);
    return cudaGetLastError();
}

void release_diff_graph_ops_stream(cudaStream_t s);
void release_diff_conv_vae_stream(cudaStream_t s);

}  // namespace es_internal

extern "C" void es_cublas_release_stream(es_stream_t stream) {
    if (!stream) return;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    // Synchronize the stream once before tearing down stream-owned buffers and handles.
    (void)cudaStreamSynchronize(s);
    es_internal::release_diff_graph_ops_stream(s);
    es_internal::release_diff_conv_vae_stream(s);
    es_internal::release_gemv_stream_slots(s);
    auto& tbl = es_internal::cublas_handle_table();
    std::lock_guard<std::mutex> lock(tbl.mu);
    for (int i = 0; i < tbl.count; ) {
        if (tbl.entries[i].stream == s) {
            cublasHandle_t h = tbl.entries[i].handle;
            tbl.entries[i] = tbl.entries[--tbl.count];
            tbl.entries[tbl.count] = {};
            if (h) {
                cublasDestroy(h);
            }
        } else {
            ++i;
        }
    }
}
