#include "gr_mix_common.cuh"
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <dlfcn.h>
#include <unordered_map>

namespace {

static bool gr_prefill_fp8_disabled() {
    static const bool flag = []() {
        const char* v = getenv("ES_GR_PREFILL_NO_FP8");
        return (v != nullptr && v[0] == '1');
    }();
    return flag;
}

static bool gr_device_supports_fp8() {
    static int cached[16] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    int v = cached[dev];
    if (v < 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            v = 0;
        } else {
            v = (major > 8 || (major == 8 && minor >= 9)) ? 1 : 0;
        }
        cached[dev] = v;
    }
    return v != 0;
}

static bool gr_prefill_f32_acc() {
    static const bool flag = []() {
        const char* v = getenv("EXL3_PREFILL_F32_ACC");
        return (v != nullptr && v[0] == '1');
    }();
    return flag;
}

struct GrCublasLtApi {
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

    bool ready = false;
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
};

static const GrCublasLtApi& gr_get_cublaslt_api() {
    static const GrCublasLtApi api = []() {
        GrCublasLtApi a;
        auto resolve = [](void* h, const char* sym) -> void* {
            void* p = dlsym(RTLD_DEFAULT, sym);
            if (!p && h) p = dlsym(h, sym);
            return p;
        };
        void* dl = nullptr;
        if (!dlsym(RTLD_DEFAULT, "cublasLtMatmul")) {
            dl = dlopen("libcublasLt.so.13", RTLD_LAZY | RTLD_LOCAL);
            if (!dl) dl = dlopen("libcublasLt.so.12", RTLD_LAZY | RTLD_LOCAL);
            if (!dl) dl = dlopen("libcublasLt.so", RTLD_LAZY | RTLD_LOCAL);
        }
        a.create         = reinterpret_cast<GrCublasLtApi::CreateFn>(resolve(dl, "cublasLtCreate"));
        a.desc_create    = reinterpret_cast<GrCublasLtApi::DescCreateFn>(resolve(dl, "cublasLtMatmulDescCreate"));
        a.desc_set_attr  = reinterpret_cast<GrCublasLtApi::DescSetAttrFn>(resolve(dl, "cublasLtMatmulDescSetAttribute"));
        a.desc_destroy   = reinterpret_cast<GrCublasLtApi::DescDestroyFn>(resolve(dl, "cublasLtMatmulDescDestroy"));
        a.layout_create  = reinterpret_cast<GrCublasLtApi::LayoutCreateFn>(resolve(dl, "cublasLtMatrixLayoutCreate"));
        a.layout_destroy = reinterpret_cast<GrCublasLtApi::LayoutDestroyFn>(resolve(dl, "cublasLtMatrixLayoutDestroy"));
        a.pref_create    = reinterpret_cast<GrCublasLtApi::PrefCreateFn>(resolve(dl, "cublasLtMatmulPreferenceCreate"));
        a.pref_set_attr  = reinterpret_cast<GrCublasLtApi::PrefSetAttrFn>(resolve(dl, "cublasLtMatmulPreferenceSetAttribute"));
        a.pref_destroy   = reinterpret_cast<GrCublasLtApi::PrefDestroyFn>(resolve(dl, "cublasLtMatmulPreferenceDestroy"));
        a.get_heuristic  = reinterpret_cast<GrCublasLtApi::HeuristicFn>(resolve(dl, "cublasLtMatmulAlgoGetHeuristic"));
        a.matmul         = reinterpret_cast<GrCublasLtApi::MatmulFn>(resolve(dl, "cublasLtMatmul"));
        a.ready = a.create && a.desc_create && a.desc_set_attr && a.desc_destroy &&
                  a.layout_create && a.layout_destroy && a.pref_create && a.pref_set_attr &&
                  a.pref_destroy && a.get_heuristic && a.matmul;
        return a;
    }();
    return api;
}

struct GrLtShapeKey {
    int dev;
    int m_rows;
    int n_dim;
    int k_dim;
    bool operator==(const GrLtShapeKey& o) const {
        return dev == o.dev && m_rows == o.m_rows && n_dim == o.n_dim && k_dim == o.k_dim;
    }
};

struct GrLtShapeHash {
    size_t operator()(const GrLtShapeKey& k) const {
        size_t h = (size_t)k.dev * 0x9e3779b97f4a7c15ULL;
        h ^= (size_t)k.m_rows + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= (size_t)k.n_dim + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= (size_t)k.k_dim + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct GrLtPlanKey {
    int dev;
    int m_rows;
    int n_dim;
    int k_dim;
    bool operator==(const GrLtPlanKey& o) const {
        return dev == o.dev && m_rows == o.m_rows && n_dim == o.n_dim && k_dim == o.k_dim;
    }
};

struct GrLtPlanHash {
    size_t operator()(const GrLtPlanKey& k) const {
        return GrLtShapeHash{}({k.dev, k.m_rows, k.n_dim, k.k_dim});
    }
};

struct GrLtPlan {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo = {};
};

struct GrFp8WeightKey {
    int dev;
    const void* ptr;
    bool operator==(const GrFp8WeightKey& o) const {
        return dev == o.dev && ptr == o.ptr;
    }
};

struct GrFp8WeightHash {
    size_t operator()(const GrFp8WeightKey& k) const {
        size_t h = (size_t)k.dev * 0x9e3779b97f4a7c15ULL;
        h ^= reinterpret_cast<uintptr_t>(k.ptr) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct GrFp8WeightEntry {
    uint8_t* w_fp8 = nullptr;
    float* d_scale_buf = nullptr;  // [0]=amax, [1]=scale
    size_t elems = 0;
};

struct GrLtState {
    cublasLtHandle_t handles[16] = {};
    void* ws_ptrs[16] = {};
    size_t ws_caps[16] = {};
    float* act_scales[16] = {};  // [0]=amax_norm, [1]=scale_norm, [2]=amax_t, [3]=scale_t
    std::unordered_map<GrLtShapeKey, cublasLtMatmulAlgo_t, GrLtShapeHash> algos;
    std::unordered_map<GrLtPlanKey, GrLtPlan, GrLtPlanHash> plans;
    std::unordered_map<GrFp8WeightKey, GrFp8WeightEntry, GrFp8WeightHash> weight_cache;
};

static GrLtState& gr_lt_state() {
    static GrLtState* st = new GrLtState();
    return *st;
}

static float* gr_ensure_act_scales_locked(GrLtState& lts, int dev, cudaStream_t stream) {
    if (!lts.act_scales[dev]) {
        if (gr_stream_is_capturing(stream)) return nullptr;
        void* p = nullptr;
        if (cudaMalloc(&p, 256u) == cudaSuccess) lts.act_scales[dev] = reinterpret_cast<float*>(p);
    }
    if (!lts.ws_ptrs[dev] && !gr_stream_is_capturing(stream)) {
        size_t want = 32ULL * 1024ULL * 1024ULL;
        void* p = nullptr;
        if (cudaMalloc(&p, want) == cudaSuccess) { lts.ws_ptrs[dev] = p; lts.ws_caps[dev] = want; }
    }
    return lts.act_scales[dev];
}

// Forward declarations for weight-cache quant kernels
__global__ void gr_fp8_zero_f32_kernel(float* ptr);
__global__ __launch_bounds__(256) void gr_absmax_f16_vec8_kernel(
    const half* __restrict__ in_f16, int64_t n_vec8, float* __restrict__ amax_out);
__global__ __launch_bounds__(256) void gr_quant_f16_to_fp8_vec8_kernel(
    const half* __restrict__ in_f16, uint8_t* __restrict__ out_fp8,
    int64_t n_vec8, const float* __restrict__ amax_in, float* __restrict__ scale_out);

static bool gr_get_or_quant_fp8_weight_locked(
    int dev,
    const void* w_f16,
    size_t elems,
    cudaStream_t stream,
    const uint8_t*& out_w_fp8,
    const float*& out_scale)
{
    if (!w_f16 || elems == 0 || (elems & 7) != 0) return false;
    GrLtState& lts = gr_lt_state();
    GrFp8WeightKey key{dev, w_f16};
    auto it = lts.weight_cache.find(key);
    if (it != lts.weight_cache.end() && it->second.elems == elems &&
        it->second.w_fp8 != nullptr && it->second.d_scale_buf != nullptr) {
        out_w_fp8 = it->second.w_fp8;
        out_scale = it->second.d_scale_buf + 1;
        return true;
    }
    if (gr_stream_is_capturing(stream)) return false;
    if (it != lts.weight_cache.end()) {
        cudaStreamSynchronize(stream);
        if (it->second.w_fp8) cudaFree(it->second.w_fp8);
        if (it->second.d_scale_buf) cudaFree(it->second.d_scale_buf);
        lts.weight_cache.erase(it);
    }
    void* w_ptr = nullptr; void* sc_ptr = nullptr;
    if (cudaMalloc(&w_ptr, gr_align256(elems)) != cudaSuccess) { cudaGetLastError(); return false; }
    if (cudaMalloc(&sc_ptr, 256u) != cudaSuccess) { cudaGetLastError(); cudaFree(w_ptr); return false; }

    uint8_t* w_fp8 = reinterpret_cast<uint8_t*>(w_ptr);
    float* sc_buf = reinterpret_cast<float*>(sc_ptr);
    int64_t w_vec8 = (int64_t)(elems >> 3);
    unsigned q_blocks = (unsigned)((w_vec8 + 255) / 256);
    unsigned amax_blocks = q_blocks < 128u ? q_blocks : 128u;
    gr_fp8_zero_f32_kernel<<<1, 1, 0, stream>>>(sc_buf + 0);
    gr_absmax_f16_vec8_kernel<<<amax_blocks, 256, 0, stream>>>(
        (const half*)w_f16, w_vec8, sc_buf + 0);
    gr_quant_f16_to_fp8_vec8_kernel<<<q_blocks, 256, 0, stream>>>(
        (const half*)w_f16, w_fp8, w_vec8, sc_buf + 0, sc_buf + 1);
    if (cudaGetLastError() != cudaSuccess) {
        cudaStreamSynchronize(stream);
        cudaFree(w_ptr);
        cudaFree(sc_ptr);
        return false;
    }

    lts.weight_cache[key] = GrFp8WeightEntry{w_fp8, sc_buf, elems};
    out_w_fp8 = w_fp8;
    out_scale = sc_buf + 1;
    return true;
}

static bool gr_run_fp8_matmul_locked(
    const uint8_t* w_fp8_nk,
    const uint8_t* x_fp8_rk,
    half* y_f16_rn,
    const float* d_scale_w,
    const float* d_scale_x,
    int32_t m_rows,
    int32_t k_dim,
    int32_t n_dim,
    cudaStream_t stream)
{
    const GrCublasLtApi& api = gr_get_cublaslt_api();
    if (!api.ready) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;

    GrLtState& lts = gr_lt_state();
    if (!lts.handles[dev]) {
        if (gr_stream_is_capturing(stream) || api.create(&lts.handles[dev]) != CUBLAS_STATUS_SUCCESS) return false;
    }
    if (!lts.ws_ptrs[dev] && !gr_stream_is_capturing(stream)) {
        size_t want = 32ULL * 1024ULL * 1024ULL;
        void* p = nullptr;
        if (cudaMalloc(&p, want) == cudaSuccess) { lts.ws_ptrs[dev] = p; lts.ws_caps[dev] = want; }
    }
    cublasLtHandle_t lt_h = lts.handles[dev];
    void* ws_ptr = lts.ws_ptrs[dev];
    size_t ws_bytes = lts.ws_caps[dev];

    GrLtPlanKey pkey{dev, m_rows, n_dim, k_dim};
    auto pit = lts.plans.find(pkey);
    if (pit == lts.plans.end()) {
        GrLtPlan plan;
        auto cleanup_plan = [&]() {
            if (plan.c_desc) api.layout_destroy(plan.c_desc);
            if (plan.b_desc) api.layout_destroy(plan.b_desc);
            if (plan.a_desc) api.layout_destroy(plan.a_desc);
            if (plan.op_desc) api.desc_destroy(plan.op_desc);
        };
        if (api.desc_create(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
            cleanup_plan();
            return false;
        }
        cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
        int8_t fast_accum = 1;
        const void* sa_p = (const void*)d_scale_w;
        const void* sb_p = (const void*)d_scale_x;
        if (api.desc_set_attr(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) != CUBLAS_STATUS_SUCCESS ||
            api.desc_set_attr(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS ||
            api.desc_set_attr(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa_p, sizeof(sa_p)) != CUBLAS_STATUS_SUCCESS ||
            api.desc_set_attr(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb_p, sizeof(sb_p)) != CUBLAS_STATUS_SUCCESS ||
            api.desc_set_attr(plan.op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)) != CUBLAS_STATUS_SUCCESS) {
            cleanup_plan();
            return false;
        }
        if (api.layout_create(&plan.a_desc, CUDA_R_8F_E4M3, (uint64_t)k_dim, (uint64_t)n_dim, (int64_t)k_dim) != CUBLAS_STATUS_SUCCESS ||
            api.layout_create(&plan.b_desc, CUDA_R_8F_E4M3, (uint64_t)k_dim, (uint64_t)m_rows, (int64_t)k_dim) != CUBLAS_STATUS_SUCCESS ||
            api.layout_create(&plan.c_desc, CUDA_R_16F, (uint64_t)n_dim, (uint64_t)m_rows, (int64_t)n_dim) != CUBLAS_STATUS_SUCCESS) {
            cleanup_plan();
            return false;
        }

        GrLtShapeKey skey{dev, m_rows, n_dim, k_dim};
        auto ait = lts.algos.find(skey);
        if (ait != lts.algos.end()) {
            plan.algo = ait->second;
        } else {
            cublasLtMatmulPreference_t pref = nullptr;
            if (api.pref_create(&pref) != CUBLAS_STATUS_SUCCESS) {
                cleanup_plan();
                return false;
            }
            uint64_t max_ws = (uint64_t)ws_bytes;
            if (api.pref_set_attr(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)) != CUBLAS_STATUS_SUCCESS) {
                api.pref_destroy(pref);
                cleanup_plan();
                return false;
            }
            cublasLtMatmulHeuristicResult_t heur = {};
            int returned = 0;
            cublasStatus_t hst = api.get_heuristic(
                lt_h, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
                pref, 1, &heur, &returned);
            api.pref_destroy(pref);
            if (hst != CUBLAS_STATUS_SUCCESS || returned <= 0) {
                cleanup_plan();
                return false;
            }
            plan.algo = heur.algo;
            lts.algos.emplace(skey, plan.algo);
        }
        pit = lts.plans.emplace(pkey, plan).first;
    }

    const GrLtPlan& plan = pit->second;
    const void* sa_p = (const void*)d_scale_w;
    const void* sb_p = (const void*)d_scale_x;
    if (api.desc_set_attr(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa_p, sizeof(sa_p)) != CUBLAS_STATUS_SUCCESS ||
        api.desc_set_attr(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb_p, sizeof(sb_p)) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = api.matmul(
        lt_h, plan.op_desc, &alpha, w_fp8_nk, plan.a_desc, x_fp8_rk, plan.b_desc, &beta,
        y_f16_rn, plan.c_desc, y_f16_rn, plan.c_desc, &plan.algo, ws_ptr, ws_bytes, stream);
    return st == CUBLAS_STATUS_SUCCESS;
}

__device__ __forceinline__ uint32_t gr_pack_f32x4_to_fp8x4(float a, float b, float c, float d) {
    __nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
    return (uint32_t)p0 | ((uint32_t)p1 << 16);
}

__global__ void gr_fp8_zero_f32_kernel(float* ptr) {
    if (threadIdx.x == 0) *ptr = 0.0f;
}

__global__ __launch_bounds__(256) void gr_absmax_f16_vec8_kernel(
    const half* __restrict__ in_f16,
    int64_t n_vec8,
    float* __restrict__ amax_out)
{
    const uint4* ptr = reinterpret_cast<const uint4*>(in_f16);
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    float mx = 0.0f;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n_vec8; idx += stride) {
        uint4 v = __ldg(ptr + idx);
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
        float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
        float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
        mx = fmaxf(mx, fmaxf(fabsf(f0.x), fabsf(f0.y)));
        mx = fmaxf(mx, fmaxf(fabsf(f1.x), fabsf(f1.y)));
        mx = fmaxf(mx, fmaxf(fabsf(f2.x), fabsf(f2.y)));
        mx = fmaxf(mx, fmaxf(fabsf(f3.x), fabsf(f3.y)));
    }
    mx = gr_warp_max(mx);
    __shared__ float sh_w[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) sh_w[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? sh_w[lane] : 0.0f;
        t = gr_warp_max(t);
        if (lane == 0 && t > 0.0f) {
            atomicMax(reinterpret_cast<unsigned int*>(amax_out), __float_as_uint(t));
        }
    }
}

__global__ __launch_bounds__(256) void gr_quant_f16_to_fp8_vec8_kernel(
    const half* __restrict__ in_f16,
    uint8_t* __restrict__ out_fp8,
    int64_t n_vec8,
    const float* __restrict__ amax_in,
    float* __restrict__ scale_out)
{
    float amax = *amax_in;
    float scale = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *scale_out = scale;
    }
    float inv_scale = 1.0f / scale;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec8) return;
    uint4 v = __ldg(reinterpret_cast<const uint4*>(in_f16) + idx);
    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
    float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
    float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
    uint2 q;
    q.x = gr_pack_f32x4_to_fp8x4(f0.x * inv_scale, f0.y * inv_scale, f1.x * inv_scale, f1.y * inv_scale);
    q.y = gr_pack_f32x4_to_fp8x4(f2.x * inv_scale, f2.y * inv_scale, f3.x * inv_scale, f3.y * inv_scale);
    reinterpret_cast<uint2*>(out_fp8)[idx] = q;
}

__global__ __launch_bounds__(256) void gr_prefill_act_f16_and_amax_vec8_kernel(
    half* __restrict__ t_f16,
    int64_t n_vec8,
    float inv_hc,
    float* __restrict__ amax_out)
{
    uint4* ptr = reinterpret_cast<uint4*>(t_f16);
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    float mx = 0.0f;
    if (idx < n_vec8) {
        uint4 v = ptr[idx];
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
        float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
        float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
        auto silu = [inv_hc](float x) -> float {
            float s = x * inv_hc;
            return s * __fdividef(1.0f, 1.0f + __expf(-s));
        };
        float a0 = silu(f0.x), a1 = silu(f0.y);
        float a2 = silu(f1.x), a3 = silu(f1.y);
        float a4 = silu(f2.x), a5 = silu(f2.y);
        float a6 = silu(f3.x), a7 = silu(f3.y);
        mx = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(a4), fabsf(a5)), fmaxf(fabsf(a6), fabsf(a7))));
        half2 o0 = __floats2half2_rn(a0, a1);
        half2 o1 = __floats2half2_rn(a2, a3);
        half2 o2 = __floats2half2_rn(a4, a5);
        half2 o3 = __floats2half2_rn(a6, a7);
        uint4 out;
        out.x = *reinterpret_cast<const uint32_t*>(&o0);
        out.y = *reinterpret_cast<const uint32_t*>(&o1);
        out.z = *reinterpret_cast<const uint32_t*>(&o2);
        out.w = *reinterpret_cast<const uint32_t*>(&o3);
        ptr[idx] = out;
    }
    mx = gr_warp_max(mx);
    __shared__ float sh_w[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) sh_w[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? sh_w[lane] : 0.0f;
        t = gr_warp_max(t);
        if (lane == 0 && t > 0.0f) {
            atomicMax(reinterpret_cast<unsigned int*>(amax_out), __float_as_uint(t));
        }
    }
}

__global__ void gr_prefill_act_f16_inplace_kernel(
    half* __restrict__ t_f16,
    int64_t n_t,
    float inv_hc)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_t) {
        float scaled = __half2float(t_f16[idx]) * inv_hc;
        t_f16[idx] = __float2half_rn(scaled * __fdividef(1.0f, 1.0f + __expf(-scaled)));
    }
}

__device__ __forceinline__ float gr_silu_scaled(float x, float inv_hc) {
    float s = x * inv_hc;
    return s * __fdividef(1.0f, 1.0f + __expf(-s));
}

__global__ void gr_prefill_act_f16_inplace_vec8_kernel(
    half* __restrict__ t_f16,
    int64_t n_vec8,
    float inv_hc)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec8) return;
    uint4* ptr = reinterpret_cast<uint4*>(t_f16);
    uint4 v = ptr[idx];
    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
    float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
    float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
    half2 o0 = __floats2half2_rn(gr_silu_scaled(f0.x, inv_hc), gr_silu_scaled(f0.y, inv_hc));
    half2 o1 = __floats2half2_rn(gr_silu_scaled(f1.x, inv_hc), gr_silu_scaled(f1.y, inv_hc));
    half2 o2 = __floats2half2_rn(gr_silu_scaled(f2.x, inv_hc), gr_silu_scaled(f2.y, inv_hc));
    half2 o3 = __floats2half2_rn(gr_silu_scaled(f3.x, inv_hc), gr_silu_scaled(f3.y, inv_hc));
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&o0);
    out.y = *reinterpret_cast<const uint32_t*>(&o1);
    out.z = *reinterpret_cast<const uint32_t*>(&o2);
    out.w = *reinterpret_cast<const uint32_t*>(&o3);
    ptr[idx] = out;
}

__global__ __launch_bounds__(128) void gr_prefill_inject_f16_kernel(
    const half* __restrict__ norm_s_f16,
    const half* __restrict__ inject_w,
    float* __restrict__ post_out,
    int32_t m_cur,
    int32_t k_dim,
    int32_t hc_mult,
    float inv_hc)
{
    int warp = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r = (int)blockIdx.x * 4 + warp;
    int h = (int)blockIdx.y;
    if (r >= m_cur || h >= hc_mult) return;

    const half* s_row = norm_s_f16 + (int64_t)r * k_dim;
    const half* w_row = inject_w + (int64_t)h * k_dim;

    float f_acc = 0.0f;
    bool vec8_ok = ((k_dim & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(s_row) & 15) == 0) &&
                   ((reinterpret_cast<uintptr_t>(w_row) & 15) == 0);
    if (vec8_ok) {
        int k8 = k_dim >> 3;
        const uint4* s8 = reinterpret_cast<const uint4*>(s_row);
        const uint4* w8 = reinterpret_cast<const uint4*>(w_row);
        half2 z = __float2half2_rn(0.0f);
        half2 acc0 = z, acc1 = z, acc2 = z, acc3 = z;
        int it = 0;
        int c = lane;
        for (; c + 32 < k8; c += 64) {
            uint4 sv0 = s8[c];
            uint4 wv0 = w8[c];
            uint4 sv1 = s8[c + 32];
            uint4 wv1 = w8[c + 32];
            acc0 = __hfma2(*reinterpret_cast<const half2*>(&sv0.x), *reinterpret_cast<const half2*>(&wv0.x), acc0);
            acc1 = __hfma2(*reinterpret_cast<const half2*>(&sv0.y), *reinterpret_cast<const half2*>(&wv0.y), acc1);
            acc2 = __hfma2(*reinterpret_cast<const half2*>(&sv0.z), *reinterpret_cast<const half2*>(&wv0.z), acc2);
            acc3 = __hfma2(*reinterpret_cast<const half2*>(&sv0.w), *reinterpret_cast<const half2*>(&wv0.w), acc3);
            acc0 = __hfma2(*reinterpret_cast<const half2*>(&sv1.x), *reinterpret_cast<const half2*>(&wv1.x), acc0);
            acc1 = __hfma2(*reinterpret_cast<const half2*>(&sv1.y), *reinterpret_cast<const half2*>(&wv1.y), acc1);
            acc2 = __hfma2(*reinterpret_cast<const half2*>(&sv1.z), *reinterpret_cast<const half2*>(&wv1.z), acc2);
            acc3 = __hfma2(*reinterpret_cast<const half2*>(&sv1.w), *reinterpret_cast<const half2*>(&wv1.w), acc3);
            it += 2;
            if ((it & 7) == 0) {
                f_acc += gr_flush_hfma2_4(acc0, acc1, acc2, acc3);
            }
        }
        for (; c < k8; c += 32) {
            uint4 sv = s8[c];
            uint4 wv = w8[c];
            acc0 = __hfma2(*reinterpret_cast<const half2*>(&sv.x), *reinterpret_cast<const half2*>(&wv.x), acc0);
            acc1 = __hfma2(*reinterpret_cast<const half2*>(&sv.y), *reinterpret_cast<const half2*>(&wv.y), acc1);
            acc2 = __hfma2(*reinterpret_cast<const half2*>(&sv.z), *reinterpret_cast<const half2*>(&wv.z), acc2);
            acc3 = __hfma2(*reinterpret_cast<const half2*>(&sv.w), *reinterpret_cast<const half2*>(&wv.w), acc3);
            if ((++it & 7) == 0) {
                f_acc += gr_flush_hfma2_4(acc0, acc1, acc2, acc3);
            }
        }
        if (it & 7) {
            f_acc += gr_flush_hfma2_4(acc0, acc1, acc2, acc3);
        }
    } else {
        for (int k = lane; k < k_dim; k += 32) {
            f_acc = fmaf(__half2float(s_row[k]), __half2float(w_row[k]), f_acc);
        }
    }

    f_acc = gr_warp_sum(f_acc);
    if (lane == 0) {
        float scaled = f_acc * inv_hc;
        post_out[(int64_t)r * hc_mult + h] = 2.0f / (1.0f + expf(-scaled));
    }
}

__device__ __forceinline__ float gr_dot_f32x8_u4(
    float2 n0, float2 n1, float2 n2, float2 n3, uint4 wv, float acc)
{
    float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
    float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
    float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
    float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
    acc = fmaf(n0.x, w0.x, acc);
    acc = fmaf(n0.y, w0.y, acc);
    acc = fmaf(n1.x, w1.x, acc);
    acc = fmaf(n1.y, w1.y, acc);
    acc = fmaf(n2.x, w2.x, acc);
    acc = fmaf(n2.y, w2.y, acc);
    acc = fmaf(n3.x, w3.x, acc);
    acc = fmaf(n3.y, w3.y, acc);
    return acc;
}

template <bool DO_POST, int HC_STATIC>
__global__ __launch_bounds__(256, 4) void gr_gate_mix_f16_vec8_row_kernel(
    const half* __restrict__ gate_f16,
    const half* __restrict__ norm_s_f16,
    const half* __restrict__ inject_w,
    float* __restrict__ post_out,
    half* __restrict__ mixed_f16,
    int32_t hidden_dim,
    int32_t hc_mult)
{
    const int hc = (HC_STATIC > 0) ? HC_STATIC : hc_mult;
    const int r = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int d8_lim = hidden_dim >> 3;
    const float inv_hc = 1.0f / (float)hc;
    const int64_t k_dim = (int64_t)hc * hidden_dim;
    const int64_t row_base = (int64_t)r * k_dim;
    uint4* mixed_u4 = reinterpret_cast<uint4*>(mixed_f16 + (int64_t)r * hidden_dim);

    float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;

    for (int c = tid; c < d8_lim; c += (int)blockDim.x) {
        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
        float m4 = 0.0f, m5 = 0.0f, m6 = 0.0f, m7 = 0.0f;
        #pragma unroll 1
        for (int h = 0; h < hc; ++h) {
            int64_t off = row_base + (int64_t)h * hidden_dim;
            uint4 gv = reinterpret_cast<const uint4*>(gate_f16 + off)[c];
            uint4 nv = reinterpret_cast<const uint4*>(norm_s_f16 + off)[c];
            float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gv.x));
            float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gv.y));
            float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gv.z));
            float2 g3 = __half22float2(*reinterpret_cast<const half2*>(&gv.w));
            float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nv.x));
            float2 n1 = __half22float2(*reinterpret_cast<const half2*>(&nv.y));
            float2 n2 = __half22float2(*reinterpret_cast<const half2*>(&nv.z));
            float2 n3 = __half22float2(*reinterpret_cast<const half2*>(&nv.w));
            m0 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g0.x)), n0.x, m0);
            m1 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g0.y)), n0.y, m1);
            m2 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g1.x)), n1.x, m2);
            m3 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g1.y)), n1.y, m3);
            m4 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g2.x)), n2.x, m4);
            m5 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g2.y)), n2.y, m5);
            m6 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g3.x)), n3.x, m6);
            m7 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g3.y)), n3.y, m7);

            if constexpr (DO_POST && HC_STATIC == 4) {
                int64_t h_off = (int64_t)h * hidden_dim;
                inj0 = gr_dot_f32x8_u4(n0, n1, n2, n3, __ldg(reinterpret_cast<const uint4*>(inject_w + 0 * k_dim + h_off) + c), inj0);
                inj1 = gr_dot_f32x8_u4(n0, n1, n2, n3, __ldg(reinterpret_cast<const uint4*>(inject_w + 1 * k_dim + h_off) + c), inj1);
                inj2 = gr_dot_f32x8_u4(n0, n1, n2, n3, __ldg(reinterpret_cast<const uint4*>(inject_w + 2 * k_dim + h_off) + c), inj2);
                inj3 = gr_dot_f32x8_u4(n0, n1, n2, n3, __ldg(reinterpret_cast<const uint4*>(inject_w + 3 * k_dim + h_off) + c), inj3);
            }
        }
        half2 o0 = __floats2half2_rn(m0 * inv_hc, m1 * inv_hc);
        half2 o1 = __floats2half2_rn(m2 * inv_hc, m3 * inv_hc);
        half2 o2 = __floats2half2_rn(m4 * inv_hc, m5 * inv_hc);
        half2 o3 = __floats2half2_rn(m6 * inv_hc, m7 * inv_hc);
        uint4 out;
        out.x = *reinterpret_cast<const uint32_t*>(&o0);
        out.y = *reinterpret_cast<const uint32_t*>(&o1);
        out.z = *reinterpret_cast<const uint32_t*>(&o2);
        out.w = *reinterpret_cast<const uint32_t*>(&o3);
        mixed_u4[c] = out;
    }

    if constexpr (DO_POST && HC_STATIC == 4) {
        __shared__ float sh_inj[8][4];
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int num_warps = (int)blockDim.x >> 5;
        float v0 = gr_warp_sum(inj0);
        float v1 = gr_warp_sum(inj1);
        float v2 = gr_warp_sum(inj2);
        float v3 = gr_warp_sum(inj3);
        if (lane == 0) {
            sh_inj[warp][0] = v0;
            sh_inj[warp][1] = v1;
            sh_inj[warp][2] = v2;
            sh_inj[warp][3] = v3;
        }
        __syncthreads();
        if (tid < 4) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < num_warps) sum += sh_inj[w][tid];
            }
            float scaled = sum * inv_hc;
            post_out[(int64_t)r * 4 + tid] = __fdividef(2.0f, 1.0f + __expf(-scaled));
        }
    }
}

__global__ void gr_gate_mix_f16_kernel(
    const half* __restrict__ gate_f16,
    const half* __restrict__ norm_s_f16,
    half* __restrict__ mixed_f16,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t use_vec8)
{
    int r = (int)blockIdx.y;
    float inv_hc = 1.0f / (float)hc_mult;
    int64_t row_base = (int64_t)r * hc_mult * hidden_dim;

    if (use_vec8) {
        int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
        int d8_lim = hidden_dim >> 3;
        if (c >= d8_lim) return;
        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
        float m4 = 0.0f, m5 = 0.0f, m6 = 0.0f, m7 = 0.0f;
        for (int32_t h = 0; h < hc_mult; ++h) {
            int64_t off = row_base + (int64_t)h * hidden_dim;
            uint4 gv = reinterpret_cast<const uint4*>(gate_f16 + off)[c];
            uint4 nv = reinterpret_cast<const uint4*>(norm_s_f16 + off)[c];
            float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gv.x));
            float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gv.y));
            float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gv.z));
            float2 g3 = __half22float2(*reinterpret_cast<const half2*>(&gv.w));
            float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nv.x));
            float2 n1 = __half22float2(*reinterpret_cast<const half2*>(&nv.y));
            float2 n2 = __half22float2(*reinterpret_cast<const half2*>(&nv.z));
            float2 n3 = __half22float2(*reinterpret_cast<const half2*>(&nv.w));
            m0 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g0.x)), n0.x, m0);
            m1 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g0.y)), n0.y, m1);
            m2 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g1.x)), n1.x, m2);
            m3 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g1.y)), n1.y, m3);
            m4 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g2.x)), n2.x, m4);
            m5 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g2.y)), n2.y, m5);
            m6 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g3.x)), n3.x, m6);
            m7 = fmaf(__fdividef(1.0f, 1.0f + __expf(-g3.y)), n3.y, m7);
        }
        half2 o0 = __floats2half2_rn(m0 * inv_hc, m1 * inv_hc);
        half2 o1 = __floats2half2_rn(m2 * inv_hc, m3 * inv_hc);
        half2 o2 = __floats2half2_rn(m4 * inv_hc, m5 * inv_hc);
        half2 o3 = __floats2half2_rn(m6 * inv_hc, m7 * inv_hc);
        uint4 out;
        out.x = *reinterpret_cast<const uint32_t*>(&o0);
        out.y = *reinterpret_cast<const uint32_t*>(&o1);
        out.z = *reinterpret_cast<const uint32_t*>(&o2);
        out.w = *reinterpret_cast<const uint32_t*>(&o3);
        reinterpret_cast<uint4*>(mixed_f16 + (int64_t)r * hidden_dim)[c] = out;
    } else {
        int d = (int)blockIdx.x * blockDim.x + threadIdx.x;
        if (d >= hidden_dim) return;
        float m = 0.0f;
        for (int32_t h = 0; h < hc_mult; ++h) {
            int64_t idx = row_base + (int64_t)h * hidden_dim + d;
            float g = __half2float(gate_f16[idx]);
            float n = __half2float(norm_s_f16[idx]);
            m = fmaf(__fdividef(1.0f, 1.0f + __expf(-g)), n, m);
        }
        mixed_f16[(int64_t)r * hidden_dim + d] = __float2half_rn(m * inv_hc);
    }
}

constexpr int GR_PREFILL_FUSED_THREADS = 256;
constexpr int GR_PREFILL_FUSED_MAX_V4 = 4;  // 256 * 4 * 4 = 4096 floats/stream in registers

__device__ __forceinline__ uint32_t gr_smem_u32(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
#else
    (void)p;
    return 0u;
#endif
}

__device__ __forceinline__ void gr_ldmatrix_x4(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t addr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(addr));
#else
    a0 = a1 = a2 = a3 = 0u;
    (void)addr;
#endif
}

__device__ __forceinline__ void gr_ldmatrix_x2(
    uint32_t& b0, uint32_t& b1, uint32_t addr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(b0), "=r"(b1)
        : "r"(addr));
#else
    b0 = b1 = 0u;
    (void)addr;
#endif
}

__device__ __forceinline__ void gr_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void gr_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ float gr_sigmoid_lut(float x, const uint16_t* __restrict__ lut) {
    float ax = fabsf(x);
    int idx = __float2int_rn(fminf(ax * 200.0f, 2047.0f));
    float s = (float)lut[idx] * (1.0f / 65535.0f);
    return (x >= 0.0f) ? s : (1.0f - s);
}

// Fused hc_up + SMEM 16-bit sigmoid LUT + stream-mix prefill kernel.
// Keeps t_f16[64, lowrank] (lowrank <= 256, multiple of 16) resident in SMEM across all
// hc_mult streams, computes up_w MMA tiles via Tensor Core m16n8k16, applies the SMEM
// 16-bit sigmoid LUT, multiplies by streaming norm_s_f16, and accumulates mixed_f16
// in registers without writing or reading an intermediate gate_f16 DRAM tensor.
template <int HC_STATIC>
__global__ __launch_bounds__(256, 2) void gr_fused_up_lut_mix_prefill_f16_kernel(
    const half* __restrict__ t_f16,
    const half* __restrict__ up_w,
    const half* __restrict__ norm_s_f16,
    half* __restrict__ mixed_f16,
    int32_t m_cur,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank)
{
    __shared__ alignas(16) half sh_t[64][264];
    __shared__ alignas(16) half sh_u[64][40];
    __shared__ alignas(16) uint16_t sh_sig_lut[2048];

    const int hc = (HC_STATIC > 0) ? HC_STATIC : hc_mult;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp >> 1;   // 0..3 (16 rows each -> 64 rows)
    const int warp_n = warp & 1;    // 0..1 (32 cols each -> 64 cols)
    const int d_tile = (int)blockIdx.x * 64;
    const int r_tile = (int)blockIdx.y * 64;
    const int64_t k_dim = (int64_t)hc * hidden_dim;

    // 1. Populate symmetric 16-bit sigmoid LUT in SMEM: x in [0, 10.24], dx = 0.005.
    #pragma unroll
    for (int i = tid; i < 2048; i += 256) {
        float s = __fdividef(1.0f, 1.0f + __expf(-(float)i * 0.005f));
        sh_sig_lut[i] = (uint16_t)__float2int_rn(s * 65535.0f);
    }

    // 2. Load t_f16[r_tile..r_tile+63, 0..lowrank-1] into SMEM once for all hc streams.
    const int lr8 = lowrank >> 3;
    const int total_t_u4 = 64 * lr8;
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    for (int idx = tid; idx < total_t_u4; idx += 256) {
        int rr = idx / lr8;
        int k8 = idx - rr * lr8;
        int r_glob = r_tile + rr;
        uint4 v = zero_u4;
        if (r_glob < m_cur) {
            v = __ldg(reinterpret_cast<const uint4*>(t_f16 + (int64_t)r_glob * lowrank) + k8);
        }
        *reinterpret_cast<uint4*>(&sh_t[rr][k8 << 3]) = v;
    }
    __syncthreads();

    float mix_acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        mix_acc[nt][0] = 0.0f;
        mix_acc[nt][1] = 0.0f;
        mix_acc[nt][2] = 0.0f;
        mix_acc[nt][3] = 0.0f;
    }

    const int u_n_local = tid >> 2;  // 0..63
    const int u_k8 = tid & 3;        // 0..3 (32 halfs per BK step)
    const int u_d_glob = d_tile + u_n_local;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int r0 = r_tile + warp_m * 16 + gid;
    const int r1 = r0 + 8;

    const int a_row = warp_m * 16 + (lane & 15);
    const int a_k_off = (lane >> 4) << 3;
    const int b_k_off = ((lane >> 3) & 1) << 3;

    #pragma unroll 1
    for (int h = 0; h < hc; ++h) {
        float gate_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            gate_acc[nt][0] = 0.0f;
            gate_acc[nt][1] = 0.0f;
            gate_acc[nt][2] = 0.0f;
            gate_acc[nt][3] = 0.0f;
        }

        const int64_t h_off = (int64_t)h * hidden_dim;
        const half* up_h_row = (u_d_glob < hidden_dim)
            ? (up_w + (h_off + u_d_glob) * lowrank)
            : nullptr;

        for (int k0 = 0; k0 < lowrank; k0 += 32) {
            int k_col = k0 + (u_k8 << 3);
            uint4 uv = zero_u4;
            if (up_h_row && k_col < lowrank) {
                uv = __ldg(reinterpret_cast<const uint4*>(up_h_row + k_col));
            }
            *reinterpret_cast<uint4*>(&sh_u[u_n_local][u_k8 << 3]) = uv;
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                if (k0 + kk < lowrank) {
                    uint32_t a0, a1, a2, a3;
                    gr_ldmatrix_x4(
                        a0, a1, a2, a3,
                        gr_smem_u32(&sh_t[a_row][k0 + kk + a_k_off]));
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        uint32_t b0, b1;
                        int b_row = warp_n * 32 + nt * 8 + (lane & 7);
                        gr_ldmatrix_x2(
                            b0, b1,
                            gr_smem_u32(&sh_u[b_row][kk + b_k_off]));
                        gr_mma_m16n8k16_f16(
                            gate_acc[nt][0], gate_acc[nt][1],
                            gate_acc[nt][2], gate_acc[nt][3],
                            a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            __syncthreads();
        }

        // Apply SMEM 16-bit sigmoid LUT and fuse stream-mix directly in registers.
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int d_col = d_tile + warp_n * 32 + nt * 8 + (tid_g << 1);
            if (d_col + 1 < hidden_dim) {
                if (r0 < m_cur) {
                    half2 nv = __ldg(reinterpret_cast<const half2*>(
                        norm_s_f16 + (int64_t)r0 * k_dim + h_off + d_col));
                    float2 nf = __half22float2(nv);
                    mix_acc[nt][0] = fmaf(gr_sigmoid_lut(gate_acc[nt][0], sh_sig_lut), nf.x, mix_acc[nt][0]);
                    mix_acc[nt][1] = fmaf(gr_sigmoid_lut(gate_acc[nt][1], sh_sig_lut), nf.y, mix_acc[nt][1]);
                }
                if (r1 < m_cur) {
                    half2 nv = __ldg(reinterpret_cast<const half2*>(
                        norm_s_f16 + (int64_t)r1 * k_dim + h_off + d_col));
                    float2 nf = __half22float2(nv);
                    mix_acc[nt][2] = fmaf(gr_sigmoid_lut(gate_acc[nt][2], sh_sig_lut), nf.x, mix_acc[nt][2]);
                    mix_acc[nt][3] = fmaf(gr_sigmoid_lut(gate_acc[nt][3], sh_sig_lut), nf.y, mix_acc[nt][3]);
                }
            }
        }
    }

    const float inv_hc = 1.0f / (float)hc;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int d_col = d_tile + warp_n * 32 + nt * 8 + (tid_g << 1);
        if (d_col + 1 < hidden_dim) {
            if (r0 < m_cur) {
                half2 out0 = __floats2half2_rn(mix_acc[nt][0] * inv_hc, mix_acc[nt][1] * inv_hc);
                *reinterpret_cast<half2*>(mixed_f16 + (int64_t)r0 * hidden_dim + d_col) = out0;
            }
            if (r1 < m_cur) {
                half2 out1 = __floats2half2_rn(mix_acc[nt][2] * inv_hc, mix_acc[nt][3] * inv_hc);
                *reinterpret_cast<half2*>(mixed_f16 + (int64_t)r1 * hidden_dim + d_col) = out1;
            }
        }
    }
}

// Fused apply + RMSNorm + exact FP16/BF16 N=4 inject_w Tensor Core MMA kernel.
// Computes norm_s_f16 and immediately consumes norm_s hot in SMEM via m16n8k16 MMA
// against inject_w[4, 4*hidden_dim], eliminating the DRAM re-read of norm_s_f16.
template <bool DO_APPLY, bool IS_BF16>
__global__ __launch_bounds__(256, 2) void gr_apply_and_norm_inject_prefill_mma_kernel(
    float* __restrict__ streams_f32,
    const half* __restrict__ sublayer_out_f16,
    const float* __restrict__ prev_post_f32,
    const half* __restrict__ next_hc_norm_w,
    const uint16_t* __restrict__ inject_w_u16,
    half* __restrict__ norm_s_f16,
    float* __restrict__ post_out,
    int32_t rows,
    int32_t hidden_dim,
    float rms_eps)
{
    __shared__ alignas(16) uint16_t sh_norm[16][136];
    __shared__ alignas(16) uint16_t sh_inj[8][136];
    __shared__ float sh_rmr[16];
    __shared__ float sh_acc[8][16][4];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_loc = tid >> 4;   // 0..15 (one half-warp per row)
    const int hlane = tid & 15;   // 0..15
    const int r_base = (int)blockIdx.x * 16;
    const int r = r_base + r_loc;
    const int64_t k_dim = (int64_t)4 * hidden_dim;
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);

    // Zero padded rows 4..7 of sh_inj once for m16n8k16.
    if (tid < 64) {
        int o = 4 + (tid >> 4);
        int c8 = (tid & 15) << 3;
        *reinterpret_cast<uint4*>(&sh_inj[o][c8]) = zero_u4;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const bool vec_s = ((reinterpret_cast<uintptr_t>(streams_f32) & 15) == 0);
    const bool vec_sub = (!DO_APPLY || ((reinterpret_cast<uintptr_t>(sublayer_out_f16) & 7) == 0));
    const bool vec_nw = (!next_hc_norm_w || ((reinterpret_cast<uintptr_t>(next_hc_norm_w) & 15) == 0));
    const bool vec_inj = ((reinterpret_cast<uintptr_t>(inject_w_u16) & 15) == 0);

    gr_pdl_wait();

    #pragma unroll 1
    for (int h = 0; h < 4; ++h) {
        const int64_t h_off = (int64_t)h * hidden_dim;
        float* s_ptr = (r < rows) ? (streams_f32 + (int64_t)r * k_dim + h_off) : nullptr;

        // Pass 1: optional residual apply + RMSNorm energy over hidden_dim.
        float sq = 0.0f;
        if (s_ptr) {
            if constexpr (DO_APPLY) {
                const float pw = __ldg(prev_post_f32 + (int64_t)r * 4 + h);
                const half* sub_ptr = sublayer_out_f16 + (int64_t)r * hidden_dim;
                if (vec_s && vec_sub) {
                    float4* s4 = reinterpret_cast<float4*>(s_ptr);
                    const uint2* sub2 = reinterpret_cast<const uint2*>(sub_ptr);
                    int d4_lim = hidden_dim >> 2;
                    for (int c = hlane; c < d4_lim; c += 16) {
                        float4 sv = s4[c];
                        uint2 raw_sub = __ldg(sub2 + c);
                        float2 d01 = __half22float2(*reinterpret_cast<const half2*>(&raw_sub.x));
                        float2 d23 = __half22float2(*reinterpret_cast<const half2*>(&raw_sub.y));
                        sv.x = fmaf(pw, d01.x, sv.x);
                        sv.y = fmaf(pw, d01.y, sv.y);
                        sv.z = fmaf(pw, d23.x, sv.z);
                        sv.w = fmaf(pw, d23.y, sv.w);
                        s4[c] = sv;
                        sq = fmaf(sv.x, sv.x, fmaf(sv.y, sv.y, fmaf(sv.z, sv.z, fmaf(sv.w, sv.w, sq))));
                    }
                } else {
                    for (int d = hlane; d < hidden_dim; d += 16) {
                        float sv = fmaf(pw, __half2float(sub_ptr[d]), s_ptr[d]);
                        s_ptr[d] = sv;
                        sq = fmaf(sv, sv, sq);
                    }
                }
            } else {
                if (vec_s) {
                    const float4* s4 = reinterpret_cast<const float4*>(s_ptr);
                    int d4_lim = hidden_dim >> 2;
                    for (int c = hlane; c < d4_lim; c += 16) {
                        float4 sv = __ldg(s4 + c);
                        sq = fmaf(sv.x, sv.x, fmaf(sv.y, sv.y, fmaf(sv.z, sv.z, fmaf(sv.w, sv.w, sq))));
                    }
                } else {
                    for (int d = hlane; d < hidden_dim; d += 16) {
                        float sv = s_ptr[d];
                        sq = fmaf(sv, sv, sq);
                    }
                }
            }
        }
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
        if (hlane == 0) {
            sh_rmr[r_loc] = (r < rows) ? rsqrtf(sq / (float)hidden_dim + rms_eps) : 0.0f;
        }
        __syncthreads();

        const float rmr = sh_rmr[r_loc];
        const half* nw_ptr = next_hc_norm_w ? (next_hc_norm_w + h_off) : nullptr;
        half* dst_ptr = (r < rows) ? (norm_s_f16 + (int64_t)r * k_dim + h_off) : nullptr;

        // Pass 2: normalize into norm_s_f16 + SMEM sh_norm[16][128], and run m16n8k16 MMA.
        for (int d0 = 0; d0 < hidden_dim; d0 += 128) {
            const int d_rem = (hidden_dim - d0 < 128) ? (hidden_dim - d0) : 128;
            const int d_off = hlane << 3;
            uint4 sm_u4 = zero_u4;
            if (s_ptr && d_off < d_rem) {
                float vals[8];
                if (vec_s) {
                    const float4* s4 = reinterpret_cast<const float4*>(s_ptr + d0 + d_off);
                    float4 sv0 = s4[0];
                    float4 sv1 = s4[1];
                    vals[0] = sv0.x; vals[1] = sv0.y; vals[2] = sv0.z; vals[3] = sv0.w;
                    vals[4] = sv1.x; vals[5] = sv1.y; vals[6] = sv1.z; vals[7] = sv1.w;
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) vals[i] = s_ptr[d0 + d_off + i];
                }
                if (nw_ptr) {
                    if (vec_nw) {
                        uint4 nw_u4 = __ldg(reinterpret_cast<const uint4*>(nw_ptr + d0 + d_off));
                        float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&nw_u4.x));
                        float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&nw_u4.y));
                        float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&nw_u4.z));
                        float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&nw_u4.w));
                        vals[0] *= rmr * (1.0f + w0.x); vals[1] *= rmr * (1.0f + w0.y);
                        vals[2] *= rmr * (1.0f + w1.x); vals[3] *= rmr * (1.0f + w1.y);
                        vals[4] *= rmr * (1.0f + w2.x); vals[5] *= rmr * (1.0f + w2.y);
                        vals[6] *= rmr * (1.0f + w3.x); vals[7] *= rmr * (1.0f + w3.y);
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            vals[i] *= rmr * (1.0f + __half2float(nw_ptr[d0 + d_off + i]));
                        }
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) vals[i] *= rmr;
                }

                half2 h0 = __floats2half2_rn(vals[0], vals[1]);
                half2 h1 = __floats2half2_rn(vals[2], vals[3]);
                half2 h2 = __floats2half2_rn(vals[4], vals[5]);
                half2 h3 = __floats2half2_rn(vals[6], vals[7]);
                uint4 f16_u4;
                f16_u4.x = *reinterpret_cast<const uint32_t*>(&h0);
                f16_u4.y = *reinterpret_cast<const uint32_t*>(&h1);
                f16_u4.z = *reinterpret_cast<const uint32_t*>(&h2);
                f16_u4.w = *reinterpret_cast<const uint32_t*>(&h3);
                *reinterpret_cast<uint4*>(dst_ptr + d0 + d_off) = f16_u4;

                if constexpr (IS_BF16) {
                    __nv_bfloat162 b0 = __floats2bfloat162_rn(vals[0], vals[1]);
                    __nv_bfloat162 b1 = __floats2bfloat162_rn(vals[2], vals[3]);
                    __nv_bfloat162 b2 = __floats2bfloat162_rn(vals[4], vals[5]);
                    __nv_bfloat162 b3 = __floats2bfloat162_rn(vals[6], vals[7]);
                    sm_u4.x = *reinterpret_cast<const uint32_t*>(&b0);
                    sm_u4.y = *reinterpret_cast<const uint32_t*>(&b1);
                    sm_u4.z = *reinterpret_cast<const uint32_t*>(&b2);
                    sm_u4.w = *reinterpret_cast<const uint32_t*>(&b3);
                } else {
                    sm_u4 = f16_u4;
                }
            }
            *reinterpret_cast<uint4*>(&sh_norm[r_loc][d_off]) = sm_u4;

            if (tid < 64) {
                int o = tid >> 4;
                int c8 = (tid & 15) << 3;
                uint4 wv = zero_u4;
                if (c8 < d_rem) {
                    const uint16_t* wsrc = inject_w_u16 + (int64_t)o * k_dim + h_off + d0 + c8;
                    if (vec_inj) {
                        wv = __ldg(reinterpret_cast<const uint4*>(wsrc));
                    } else {
                        uint16_t tmp[8];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) tmp[i] = __ldg(wsrc + i);
                        wv = *reinterpret_cast<const uint4*>(tmp);
                    }
                }
                *reinterpret_cast<uint4*>(&sh_inj[o][c8]) = wv;
            }
            __syncthreads();

            const int k_sub = warp * 16;
            if (k_sub < d_rem) {
                uint32_t a0, a1, a2, a3, b0, b1;
                gr_ldmatrix_x4(
                    a0, a1, a2, a3,
                    gr_smem_u32(&sh_norm[lane & 15][k_sub + ((lane >> 4) << 3)]));
                gr_ldmatrix_x2(
                    b0, b1,
                    gr_smem_u32(&sh_inj[lane & 7][k_sub + (((lane >> 3) & 1) << 3)]));
                if constexpr (IS_BF16) {
                    gr_mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
                } else {
                    gr_mma_m16n8k16_f16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }
    }

    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    if (tid_g < 2) {
        sh_acc[warp][gid][tid_g * 2 + 0]     = acc0;
        sh_acc[warp][gid][tid_g * 2 + 1]     = acc1;
        sh_acc[warp][gid + 8][tid_g * 2 + 0] = acc2;
        sh_acc[warp][gid + 8][tid_g * 2 + 1] = acc3;
    }
    __syncthreads();

    if (tid < 64) {
        const int rl = tid >> 2;
        const int o = tid & 3;
        const int r_out = r_base + rl;
        if (r_out < rows) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += sh_acc[w][rl][o];
            float scaled = sum * 0.25f;
            post_out[(int64_t)r_out * 4 + o] = __fdividef(2.0f, 1.0f + __expf(-scaled));
        }
    }

    gr_pdl_trigger();
}

struct GrPrefillPrenormState {
    half* buf = nullptr;
    size_t cap = 0;
    bool valid = false;
    bool post_valid = false;
    const float* streams_f32 = nullptr;
    const void* hc_norm_w = nullptr;
    const void* inject_w = nullptr;
    const float* post_out = nullptr;
    int32_t rows = 0;
    int32_t hidden_dim = 0;
    int32_t hc_mult = 0;
    float rms_eps = 0.0f;
    cudaStream_t stream = nullptr;
};

static GrPrefillPrenormState& gr_prefill_prenorm_state() {
    static GrPrefillPrenormState* st = new GrPrefillPrenormState[16]();
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        dev = 0;
    }
    return st[dev];
}

static half* gr_ensure_prenorm_buf_locked(
    GrPrefillPrenormState& pst, size_t need_bytes, cudaStream_t stream)
{
    if (pst.buf && pst.cap >= need_bytes) {
        return pst.buf;
    }
    if (gr_stream_is_capturing(stream)) {
        return nullptr;
    }
    if (pst.buf) {
        cudaStreamSynchronize(stream);
        cudaFree(pst.buf);
        pst.buf = nullptr;
        pst.cap = 0;
    }
    size_t alloc_bytes = gr_align256(need_bytes);
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, alloc_bytes) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    pst.buf = reinterpret_cast<half*>(ptr);
    pst.cap = alloc_bytes;
    return pst.buf;
}

template <int BLOCK_THREADS, int MAX_V4>
__global__ __launch_bounds__(BLOCK_THREADS) void gr_apply_and_norm_prefill_vec4_kernel(
    float* __restrict__ streams_f32,
    const half* __restrict__ sublayer_out_f16,
    const float* __restrict__ prev_post_f32,
    const half* __restrict__ next_hc_norm_w,
    half* __restrict__ norm_s_f16,
    int32_t hidden_dim,
    int32_t hc_mult,
    float rms_eps)
{
    __shared__ float sh_warps[32];
    int h = (int)blockIdx.x;
    int r = (int)blockIdx.y;
    if (h >= hc_mult) return;

    int tid = (int)threadIdx.x;
    int d4_lim = hidden_dim >> 2;
    int64_t offset = ((int64_t)r * hc_mult + h) * hidden_dim;
    float4* s4 = reinterpret_cast<float4*>(streams_f32 + offset);
    const uint2* sub_u2 = reinterpret_cast<const uint2*>(sublayer_out_f16 + (int64_t)r * hidden_dim);
    const uint2* nw_u2 = next_hc_norm_w
        ? reinterpret_cast<const uint2*>(next_hc_norm_w + (int64_t)h * hidden_dim)
        : nullptr;
    uint2* dst2 = reinterpret_cast<uint2*>(norm_s_f16 + offset);

    gr_pdl_wait();

    float pw = __ldg(prev_post_f32 + (int64_t)r * hc_mult + h);
    float4 reg[MAX_V4];
    float sq = 0.0f;

    #pragma unroll
    for (int k = 0; k < MAX_V4; ++k) {
        int c = tid + k * BLOCK_THREADS;
        if (c < d4_lim) {
            float4 sv = s4[c];
            uint2 raw_sub = __ldg(sub_u2 + c);
            float2 d01 = __half22float2(*reinterpret_cast<const half2*>(&raw_sub.x));
            float2 d23 = __half22float2(*reinterpret_cast<const half2*>(&raw_sub.y));
            sv.x = fmaf(pw, d01.x, sv.x);
            sv.y = fmaf(pw, d01.y, sv.y);
            sv.z = fmaf(pw, d23.x, sv.z);
            sv.w = fmaf(pw, d23.y, sv.w);
            s4[c] = sv;
            sq = fmaf(sv.x, sv.x, fmaf(sv.y, sv.y, fmaf(sv.z, sv.z, fmaf(sv.w, sv.w, sq))));
            reg[k] = sv;
        }
    }

    float total_sq = gr_block_sum(sq, sh_warps, BLOCK_THREADS >> 5);
    float rmr = rsqrtf(total_sq / (float)hidden_dim + rms_eps);

    if (nw_u2) {
        #pragma unroll
        for (int k = 0; k < MAX_V4; ++k) {
            int c = tid + k * BLOCK_THREADS;
            if (c < d4_lim) {
                float4 sv = reg[k];
                uint2 raw_nw = __ldg(nw_u2 + c);
                float2 n01 = __half22float2(*reinterpret_cast<const half2*>(&raw_nw.x));
                float2 n23 = __half22float2(*reinterpret_cast<const half2*>(&raw_nw.y));
                half2 h0 = __floats2half2_rn(sv.x * rmr * (1.0f + n01.x), sv.y * rmr * (1.0f + n01.y));
                half2 h1 = __floats2half2_rn(sv.z * rmr * (1.0f + n23.x), sv.w * rmr * (1.0f + n23.y));
                uint2 out;
                out.x = *reinterpret_cast<const uint32_t*>(&h0);
                out.y = *reinterpret_cast<const uint32_t*>(&h1);
                dst2[c] = out;
            }
        }
    } else {
        #pragma unroll
        for (int k = 0; k < MAX_V4; ++k) {
            int c = tid + k * BLOCK_THREADS;
            if (c < d4_lim) {
                float4 sv = reg[k];
                half2 h0 = __floats2half2_rn(sv.x * rmr, sv.y * rmr);
                half2 h1 = __floats2half2_rn(sv.z * rmr, sv.w * rmr);
                uint2 out;
                out.x = *reinterpret_cast<const uint32_t*>(&h0);
                out.y = *reinterpret_cast<const uint32_t*>(&h1);
                dst2[c] = out;
            }
        }
    }

    gr_pdl_trigger();
}

__global__ __launch_bounds__(GR_PREFILL_FUSED_THREADS) void gr_apply_and_norm_prefill_general_kernel(
    float* __restrict__ streams_f32,
    const half* __restrict__ sublayer_out_f16,
    const float* __restrict__ prev_post_f32,
    const half* __restrict__ next_hc_norm_w,
    half* __restrict__ norm_s_f16,
    int32_t hidden_dim,
    int32_t hc_mult,
    float rms_eps)
{
    __shared__ float sh_warps[32];
    int h = (int)blockIdx.x;
    int r = (int)blockIdx.y;
    if (h >= hc_mult) return;

    int tid = (int)threadIdx.x;
    int64_t offset = ((int64_t)r * hc_mult + h) * hidden_dim;
    float* s_ptr = streams_f32 + offset;
    const half* sub_row = sublayer_out_f16 + (int64_t)r * hidden_dim;
    const half* nw_ptr = next_hc_norm_w ? (next_hc_norm_w + (int64_t)h * hidden_dim) : nullptr;
    half* dst_ptr = norm_s_f16 + offset;

    gr_pdl_wait();

    float pw = prev_post_f32[(int64_t)r * hc_mult + h];
    float sq = 0.0f;
    for (int d = tid; d < hidden_dim; d += blockDim.x) {
        float v = fmaf(pw, __half2float(sub_row[d]), s_ptr[d]);
        s_ptr[d] = v;
        sq = fmaf(v, v, sq);
    }

    float total_sq = gr_block_sum(sq, sh_warps, GR_PREFILL_FUSED_THREADS >> 5);
    float rmr = rsqrtf(total_sq / (float)hidden_dim + rms_eps);

    for (int d = tid; d < hidden_dim; d += blockDim.x) {
        float nw = nw_ptr ? (1.0f + __half2float(nw_ptr[d])) : 1.0f;
        dst_ptr[d] = __float2half_rn(s_ptr[d] * rmr * nw);
    }

    gr_pdl_trigger();
}

static es_status_t gr_mix_f32_impl(
    const float* streams_f32, const void* hc_norm_w, const void* down_w,
    const void* up_w, const void* inject_w, float rms_eps, float* post_out,
    void* mixed_f16, void* dots_f32, int32_t rows, int32_t hidden_dim,
    int32_t hc_mult, int32_t lowrank, es_stream_t stream, bool use_prenorm)
{
    if (!streams_f32 || !down_w || !up_w || !mixed_f16 ||
        hidden_dim <= 0 || hc_mult <= 0 || lowrank <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    cudaStream_t cu_stream = (cudaStream_t)stream;

    if (dots_f32) {
        float* rmr_buf = (float*)dots_f32 + (int64_t)rows * lowrank;
        int32_t total_m = lowrank + (inject_w && post_out ? hc_mult : 0);
        int64_t k_hc = (int64_t)hc_mult * hidden_dim;

        if (rows >= 16) {
            bool cublas_ran = false;
            if (!gr_stream_is_capturing(cu_stream)) {
                int dev = 0;
                if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) dev = 0;

                // Size M_TILE to device L2 cache (96 MiB Blackwell -> 2048, 72 MiB Ada -> 1536..2048, Orin -> L2-fit).
                static int l2_bytes_cache[16] = {};
                int l2_bytes = l2_bytes_cache[dev];
                if (l2_bytes <= 0) {
                    int q = 0;
                    if (cudaDeviceGetAttribute(&q, cudaDevAttrL2CacheSize, dev) == cudaSuccess && q > 0) {
                        l2_bytes = q;
                    } else {
                        l2_bytes = (int)(40ULL * 1024ULL * 1024ULL);
                    }
                    l2_bytes_cache[dev] = l2_bytes;
                }
                size_t l2_budget = ((size_t)l2_bytes >= (48ULL << 20))
                    ? ((size_t)l2_bytes * 7u / 8u)
                    : (size_t)l2_bytes;
                size_t row_bytes = (size_t)k_hc * sizeof(half) * 2u;
                int32_t m_tile = (row_bytes > 0) ? (int32_t)(l2_budget / row_bytes) : 2048;
                m_tile = (m_tile / 64) * 64;
                if (m_tile < 128) m_tile = 128;
                if (m_tile > 2048) m_tile = 2048;
                int32_t tile_max = (rows < m_tile) ? rows : m_tile;

                GrWorkspace& ws = gr_workspace();
                GrPrefillPrenormState& pst = gr_prefill_prenorm_state();
                std::lock_guard<std::mutex> lock(ws.mu);
                bool prenorm_hit = use_prenorm && pst.valid && pst.buf != nullptr &&
                                   pst.streams_f32 == streams_f32 &&
                                   pst.hc_norm_w == hc_norm_w &&
                                   pst.rows == rows &&
                                   pst.hidden_dim == hidden_dim &&
                                   pst.hc_mult == hc_mult &&
                                   pst.rms_eps == rms_eps &&
                                   pst.stream == cu_stream;
                bool post_hit = prenorm_hit && pst.post_valid &&
                                pst.inject_w == inject_w &&
                                pst.post_out == post_out;
                pst.valid = false;
                pst.post_valid = false;

                const bool f32_acc = gr_prefill_f32_acc();
                const int k_i32 = (int)k_hc;
                const bool use_fused_up_lut_mix =
                    ((lowrank & 15) == 0) && (lowrank <= 256) &&
                    ((hidden_dim & 7) == 0) &&
                    ((reinterpret_cast<uintptr_t>(up_w) & 15) == 0) &&
                    ((reinterpret_cast<uintptr_t>(mixed_f16) & 3) == 0);
                const bool fp8_base = !use_fused_up_lut_mix && !f32_acc && gr_device_supports_fp8() &&
                                      !gr_prefill_fp8_disabled() &&
                                      gr_get_cublaslt_api().ready && (rows >= 1024) &&
                                      (inject_w != nullptr) &&
                                      ((k_i32 & 15) == 0) && ((lowrank & 15) == 0);
                const bool use_fp8_up = fp8_base && ((reinterpret_cast<uintptr_t>(up_w) & 15) == 0);
                // Keep down_w in direct FP16 cublasGemmEx: quantizing the wide [rows, k_hc] norm_s_f16
                // buffer to FP8 costs 3x memory traffic vs reading it once in FP16 Tensor Cores.
                const bool use_fp8_down = false;

                GrLtState& lts = gr_lt_state();
                float* act_scales = (use_fp8_up || use_fp8_down) ? gr_ensure_act_scales_locked(lts, dev, cu_stream) : nullptr;
                const uint8_t* up_w_fp8 = nullptr;
                const float* up_w_scale = nullptr;
                const uint8_t* down_w_fp8 = nullptr;
                const float* down_w_scale = nullptr;
                bool fp8_up_ready = use_fp8_up && act_scales &&
                    gr_get_or_quant_fp8_weight_locked(
                        dev, up_w, (size_t)k_hc * (size_t)lowrank, cu_stream, up_w_fp8, up_w_scale);
                bool fp8_down_ready = use_fp8_down && act_scales &&
                    gr_get_or_quant_fp8_weight_locked(
                        dev, down_w, (size_t)lowrank * (size_t)k_hc, cu_stream, down_w_fp8, down_w_scale);

                const bool batch_down = prenorm_hit && (rows <= 8192);
                const bool batch_down_fp8 = batch_down && fp8_down_ready && ((rows & 15) == 0) && (rows >= 64);
                const int32_t t_rows_alloc = batch_down ? rows : tile_max;

                size_t norm_bytes = prenorm_hit ? 0 : gr_align256((size_t)tile_max * (size_t)k_hc * sizeof(half));
                size_t t_bytes = gr_align256((size_t)t_rows_alloc * (size_t)lowrank * sizeof(half));
                size_t gate_bytes = use_fused_up_lut_mix ? 0 : gr_align256((size_t)tile_max * (size_t)k_hc * sizeof(half));
                size_t fp8_t_bytes = fp8_up_ready ? gr_align256((size_t)t_rows_alloc * (size_t)lowrank) : 0;
                size_t fp8_norm_bytes = fp8_down_ready
                    ? gr_align256((size_t)(batch_down_fp8 ? rows : tile_max) * (size_t)k_hc)
                    : 0;
                size_t need_bytes = norm_bytes + t_bytes + gate_bytes + fp8_t_bytes + fp8_norm_bytes;

                cublasHandle_t handle = gr_ensure_cublas_locked(ws, cu_stream);
                void* base_ws = handle ? gr_ensure_workspace_locked(ws, need_bytes, cu_stream) : nullptr;
                if (handle && base_ws) {
                    uint8_t* cur = reinterpret_cast<uint8_t*>(base_ws);
                    half* ws_norm_s_f16 = prenorm_hit ? nullptr : reinterpret_cast<half*>(cur); cur += norm_bytes;
                    half* t_f16_base = reinterpret_cast<half*>(cur); cur += t_bytes;
                    half* gate_f16 = gate_bytes ? reinterpret_cast<half*>(cur) : nullptr; cur += gate_bytes;
                    uint8_t* t_fp8_base = fp8_t_bytes ? cur : nullptr; cur += fp8_t_bytes;
                    uint8_t* norm_s_fp8_base = fp8_norm_bytes ? cur : nullptr;

                    const float alpha_f32 = 1.0f;
                    const float beta_f32 = 0.0f;
                    const __half h_one = __float2half(1.0f);
                    const __half h_zero = __float2half(0.0f);
                    const void* gemm_alpha = f32_acc ? (const void*)&alpha_f32 : (const void*)&h_one;
                    const void* gemm_beta = f32_acc ? (const void*)&beta_f32 : (const void*)&h_zero;
                    const cublasComputeType_t gemm_compute = f32_acc ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_16F;
                    const float inv_hc = 1.0f / (float)hc_mult;
                    bool do_post = (inject_w != nullptr && post_out != nullptr) && !post_hit;
                    bool all_tiles_ok = true;

                    auto run_down_gemm = [&](const half* norm_in, uint8_t* norm_fp8_buf,
                                             half* t_out_f16, int32_t m_rows, bool allow_fp8) -> bool {
                        if (allow_fp8 && fp8_down_ready && norm_fp8_buf && ((m_rows & 15) == 0) && (m_rows >= 64)) {
                            int64_t n_vec8 = ((int64_t)m_rows * (int64_t)k_i32) >> 3;
                            unsigned q_blocks = (unsigned)((n_vec8 + 255) / 256);
                            unsigned amax_blocks = q_blocks < 128u ? q_blocks : 128u;
                            gr_fp8_zero_f32_kernel<<<1, 1, 0, cu_stream>>>(act_scales + 0);
                            gr_absmax_f16_vec8_kernel<<<amax_blocks, 256, 0, cu_stream>>>(
                                norm_in, n_vec8, act_scales + 0);
                            gr_quant_f16_to_fp8_vec8_kernel<<<q_blocks, 256, 0, cu_stream>>>(
                                norm_in, norm_fp8_buf, n_vec8, act_scales + 0, act_scales + 1);
                            if (cudaGetLastError() == cudaSuccess &&
                                gr_run_fp8_matmul_locked(
                                    down_w_fp8, norm_fp8_buf, t_out_f16,
                                    down_w_scale, act_scales + 1,
                                    m_rows, k_i32, lowrank, cu_stream)) {
                                return true;
                            }
                        }
                        return cublasGemmEx(
                            handle, CUBLAS_OP_T, CUBLAS_OP_N,
                            lowrank, m_rows, k_i32,
                            gemm_alpha,
                            down_w, CUDA_R_16F, k_i32,
                            norm_in, CUDA_R_16F, k_i32,
                            gemm_beta,
                            t_out_f16, CUDA_R_16F, lowrank,
                            gemm_compute, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
                    };

                    bool batch_down_ok = false;
                    bool batch_t_fp8_ok = false;
                    if (batch_down) {
                        if (run_down_gemm(pst.buf, norm_s_fp8_base, t_f16_base, rows, batch_down_fp8)) {
                            int64_t n_t_all = (int64_t)rows * lowrank;
                            if (fp8_up_ready && ((n_t_all & 7) == 0)) {
                                int64_t n_vec8 = n_t_all >> 3;
                                unsigned act_blocks = (unsigned)((n_vec8 + 255) / 256);
                                gr_fp8_zero_f32_kernel<<<1, 1, 0, cu_stream>>>(act_scales + 2);
                                gr_prefill_act_f16_and_amax_vec8_kernel<<<act_blocks, 256, 0, cu_stream>>>(
                                    t_f16_base, n_vec8, inv_hc, act_scales + 2);
                                gr_quant_f16_to_fp8_vec8_kernel<<<act_blocks, 256, 0, cu_stream>>>(
                                    t_f16_base, t_fp8_base, n_vec8, act_scales + 2, act_scales + 3);
                                batch_t_fp8_ok = true;
                            } else if ((n_t_all & 7) == 0) {
                                int64_t n_vec8 = n_t_all >> 3;
                                unsigned act_blocks = (unsigned)((n_vec8 + 255) / 256);
                                gr_prefill_act_f16_inplace_vec8_kernel<<<act_blocks, 256, 0, cu_stream>>>(
                                    t_f16_base, n_vec8, inv_hc);
                            } else {
                                unsigned act_blocks = (unsigned)((n_t_all + 255) / 256);
                                gr_prefill_act_f16_inplace_kernel<<<act_blocks, 256, 0, cu_stream>>>(
                                    t_f16_base, n_t_all, inv_hc);
                            }
                            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
                            batch_down_ok = true;
                        }
                    }

                    for (int32_t r0 = 0; r0 < rows; r0 += m_tile) {
                        int32_t m_cur = (rows - r0 < m_tile) ? (rows - r0) : m_tile;
                        const float* streams_tile = streams_f32 + (int64_t)r0 * k_hc;
                        float* post_tile = do_post ? (post_out + (int64_t)r0 * hc_mult) : nullptr;
                        half* mixed_tile = (half*)mixed_f16 + (int64_t)r0 * hidden_dim;
                        half* t_f16 = batch_down_ok ? (t_f16_base + (int64_t)r0 * lowrank) : t_f16_base;
                        uint8_t* t_fp8 = batch_t_fp8_ok ? (t_fp8_base + (int64_t)r0 * lowrank) : t_fp8_base;

                        const half* norm_s_f16 = prenorm_hit ? (pst.buf + (int64_t)r0 * k_hc) : ws_norm_s_f16;
                        bool tile_post_done = false;
                        if (!prenorm_hit) {
                            if (do_post && hc_mult == 4 && (hidden_dim & 15) == 0) {
                                dim3 norm_inj_grid((unsigned)((m_cur + 15) / 16), 1u, 1u);
                                cudaError_t ni_err = launch_kernel_pdl(
                                    gr_apply_and_norm_inject_prefill_mma_kernel<false, false>,
                                    norm_inj_grid, dim3(256u), 0, cu_stream,
                                    const_cast<float*>(streams_tile), (const half*)nullptr, (const float*)nullptr,
                                    (const half*)hc_norm_w, (const uint16_t*)inject_w,
                                    ws_norm_s_f16, post_tile, m_cur, hidden_dim, rms_eps);
                                if (ni_err != cudaSuccess) return ES_ERR_CUDA;
                                tile_post_done = true;
                            } else if (gr_launch_norm_streams_to_f16(
                                           streams_tile, hc_norm_w, ws_norm_s_f16, m_cur, hidden_dim, hc_mult, rms_eps, cu_stream) != ES_OK) {
                                return ES_ERR_CUDA;
                            }
                        }

                        const bool use_vec8_mix = ((hidden_dim & 7) == 0) &&
                                                  ((reinterpret_cast<uintptr_t>(mixed_tile) & 15) == 0) &&
                                                  ((reinterpret_cast<uintptr_t>(norm_s_f16) & 15) == 0);
                        const bool fuse_post_in_mix = !use_fused_up_lut_mix && do_post && !tile_post_done &&
                                                      use_vec8_mix && (hc_mult == 4) &&
                                                      ((reinterpret_cast<uintptr_t>(inject_w) & 15) == 0);

                        if (do_post && !tile_post_done && !fuse_post_in_mix) {
                            dim3 inj_grid((unsigned)((m_cur + 3) / 4), (unsigned)hc_mult, 1);
                            gr_prefill_inject_f16_kernel<<<inj_grid, 128, 0, cu_stream>>>(
                                norm_s_f16, (const half*)inject_w, post_tile,
                                m_cur, k_i32, hc_mult, inv_hc);
                            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
                        }

                        const bool tile_fp8_up_ok = fp8_up_ready && ((m_cur & 15) == 0) && (m_cur >= 64);

                        bool tile_ok = true;
                        bool tile_t_fp8_ready = batch_t_fp8_ok;
                        if (!batch_down_ok) {
                            tile_ok = run_down_gemm(norm_s_f16, norm_s_fp8_base, t_f16, m_cur, fp8_down_ready);
                            if (tile_ok) {
                                int64_t n_t = (int64_t)m_cur * lowrank;
                                if (tile_fp8_up_ok && ((n_t & 7) == 0)) {
                                    int64_t n_vec8 = n_t >> 3;
                                    unsigned act_blocks = (unsigned)((n_vec8 + 255) / 256);
                                    gr_fp8_zero_f32_kernel<<<1, 1, 0, cu_stream>>>(act_scales + 2);
                                    gr_prefill_act_f16_and_amax_vec8_kernel<<<act_blocks, 256, 0, cu_stream>>>(
                                        t_f16, n_vec8, inv_hc, act_scales + 2);
                                    gr_quant_f16_to_fp8_vec8_kernel<<<act_blocks, 256, 0, cu_stream>>>(
                                        t_f16, t_fp8, n_vec8, act_scales + 2, act_scales + 3);
                                    tile_t_fp8_ready = true;
                                } else if ((n_t & 7) == 0 && ((reinterpret_cast<uintptr_t>(t_f16) & 15) == 0)) {
                                    int64_t n_vec8 = n_t >> 3;
                                    unsigned act_blocks = (unsigned)((n_vec8 + 255) / 256);
                                    gr_prefill_act_f16_inplace_vec8_kernel<<<act_blocks, 256, 0, cu_stream>>>(
                                        t_f16, n_vec8, inv_hc);
                                } else {
                                    unsigned act_blocks = (unsigned)((n_t + 255) / 256);
                                    gr_prefill_act_f16_inplace_kernel<<<act_blocks, 256, 0, cu_stream>>>(
                                        t_f16, n_t, inv_hc);
                                }
                                if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
                            }
                        }

                        if (!tile_ok) {
                            all_tiles_ok = false;
                            break;
                        }

                        if (use_fused_up_lut_mix) {
                            dim3 fused_grid((unsigned)((hidden_dim + 63) / 64), (unsigned)((m_cur + 63) / 64), 1u);
                            if (hc_mult == 4) {
                                gr_fused_up_lut_mix_prefill_f16_kernel<4><<<fused_grid, 256, 0, cu_stream>>>(
                                    t_f16, (const half*)up_w, norm_s_f16, mixed_tile,
                                    m_cur, hidden_dim, hc_mult, lowrank);
                            } else {
                                gr_fused_up_lut_mix_prefill_f16_kernel<0><<<fused_grid, 256, 0, cu_stream>>>(
                                    t_f16, (const half*)up_w, norm_s_f16, mixed_tile,
                                    m_cur, hidden_dim, hc_mult, lowrank);
                            }
                            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
                        } else {
                            bool up_ran = false;
                            if (tile_fp8_up_ok && tile_t_fp8_ready) {
                                up_ran = gr_run_fp8_matmul_locked(
                                    up_w_fp8, t_fp8, gate_f16,
                                    up_w_scale, act_scales + 3,
                                    m_cur, lowrank, k_i32, cu_stream);
                            }
                            if (!up_ran) {
                                tile_ok = (cublasGemmEx(
                                    handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                    k_i32, m_cur, lowrank,
                                    gemm_alpha,
                                    up_w, CUDA_R_16F, lowrank,
                                    t_f16, CUDA_R_16F, lowrank,
                                    gemm_beta,
                                    gate_f16, CUDA_R_16F, k_i32,
                                    gemm_compute, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS);
                            }
                            if (!tile_ok) {
                                all_tiles_ok = false;
                                break;
                            }

                            if (use_vec8_mix) {
                                int32_t d8_lim = hidden_dim >> 3;
                                unsigned mix_threads = (d8_lim <= 128) ? 128u : 256u;
                                if (fuse_post_in_mix) {
                                    gr_gate_mix_f16_vec8_row_kernel<true, 4><<<(unsigned)m_cur, mix_threads, 0, cu_stream>>>(
                                        gate_f16, norm_s_f16, (const half*)inject_w, post_tile, mixed_tile,
                                        hidden_dim, hc_mult);
                                } else if (hc_mult == 4) {
                                    gr_gate_mix_f16_vec8_row_kernel<false, 4><<<(unsigned)m_cur, mix_threads, 0, cu_stream>>>(
                                        gate_f16, norm_s_f16, nullptr, nullptr, mixed_tile,
                                        hidden_dim, hc_mult);
                                } else {
                                    gr_gate_mix_f16_vec8_row_kernel<false, 0><<<(unsigned)m_cur, mix_threads, 0, cu_stream>>>(
                                        gate_f16, norm_s_f16, nullptr, nullptr, mixed_tile,
                                        hidden_dim, hc_mult);
                                }
                            } else {
                                dim3 mix_grid((unsigned)((hidden_dim + 255) / 256), (unsigned)m_cur, 1);
                                gr_gate_mix_f16_kernel<<<mix_grid, 256, 0, cu_stream>>>(
                                    gate_f16, norm_s_f16, mixed_tile, hidden_dim, hc_mult, 0);
                            }
                            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
                        }
                    }
                    cublas_ran = all_tiles_ok;
                }
            }
            if (cublas_ran) return ES_OK;

            return gr_launch_fp16_tc_fallback(
                streams_f32, hc_norm_w, down_w, up_w, inject_w, rms_eps,
                post_out, mixed_f16, (float*)dots_f32, rmr_buf,
                rows, hidden_dim, hc_mult, lowrank, total_m, cu_stream);
        }

        if (rows <= GR_SMALL_MAX_ROWS && k_hc <= GR_DECODE_MAX_K && total_m <= GR_DECODE_MAX_M) {
            return gr_launch_decode_fast_path(
                streams_f32, hc_norm_w, down_w, up_w, inject_w, rms_eps,
                post_out, mixed_f16, (float*)dots_f32,
                rows, hidden_dim, hc_mult, lowrank, cu_stream);
        }

        return gr_launch_fp16_small_fallback(
            streams_f32, hc_norm_w, down_w, up_w, inject_w, rms_eps,
            post_out, mixed_f16, (float*)dots_f32, rmr_buf,
            rows, hidden_dim, hc_mult, lowrank, total_m, cu_stream);
    }

    int32_t total_m = lowrank + (inject_w && post_out ? hc_mult : 0);
    int64_t k_hc = (int64_t)hc_mult * hidden_dim;
    if (rows <= GR_SMALL_MAX_ROWS && k_hc <= GR_DECODE_MAX_K && total_m <= GR_DECODE_MAX_M) {
        return gr_launch_decode_fast_path(
            streams_f32, hc_norm_w, down_w, up_w, inject_w, rms_eps,
            post_out, mixed_f16, nullptr,
            rows, hidden_dim, hc_mult, lowrank, cu_stream);
    }

    return gr_launch_fp16_single_block_fallback(
        streams_f32, hc_norm_w, down_w, up_w, inject_w, rms_eps,
        post_out, mixed_f16, rows, hidden_dim, hc_mult, lowrank, cu_stream);
}

}  // namespace

extern "C" {

es_status_t es_gr_apply_and_norm_prefill_f32(
    float* streams_f32, const void* sublayer_out_f16, const float* prev_post_f32,
    const void* next_hc_norm_w, float rms_eps, int32_t rows, int32_t hidden_dim,
    int32_t hc_mult, es_stream_t stream)
{
    if (!streams_f32 || !sublayer_out_f16 || !prev_post_f32 ||
        hidden_dim <= 0 || hc_mult <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    cudaStream_t cu_stream = (cudaStream_t)stream;

    GrWorkspace& ws = gr_workspace();
    GrPrefillPrenormState& pst = gr_prefill_prenorm_state();
    if (rows < 16 || gr_stream_is_capturing(cu_stream)) {
        std::lock_guard<std::mutex> lock(ws.mu);
        pst.valid = false;
        return es_gr_apply_f32(
            streams_f32, sublayer_out_f16, prev_post_f32, rows, hidden_dim, hc_mult, stream);
    }

    int64_t k_hc = (int64_t)hc_mult * hidden_dim;
    size_t need_bytes = (size_t)rows * (size_t)k_hc * sizeof(half);
    std::lock_guard<std::mutex> lock(ws.mu);
    pst.valid = false;
    half* norm_s_f16 = gr_ensure_prenorm_buf_locked(pst, need_bytes, cu_stream);
    if (!norm_s_f16) {
        return es_gr_apply_f32(
            streams_f32, sublayer_out_f16, prev_post_f32, rows, hidden_dim, hc_mult, stream);
    }

    bool vec4_ok = ((hidden_dim & 3) == 0) &&
                   (hidden_dim <= GR_PREFILL_FUSED_THREADS * GR_PREFILL_FUSED_MAX_V4 * 4) &&
                   ((reinterpret_cast<uintptr_t>(streams_f32) & 15) == 0) &&
                   ((reinterpret_cast<uintptr_t>(sublayer_out_f16) & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(norm_s_f16) & 7) == 0) &&
                   (!next_hc_norm_w || ((reinterpret_cast<uintptr_t>(next_hc_norm_w) & 7) == 0));

    dim3 grid((unsigned)hc_mult, (unsigned)rows, 1);
    cudaError_t err;
    if (vec4_ok) {
        int32_t d4_lim = hidden_dim >> 2;
        if (d4_lim <= 256) {
            err = launch_kernel_pdl(
                gr_apply_and_norm_prefill_vec4_kernel<128, 2>, grid, dim3(128u), 0, cu_stream,
                streams_f32, (const half*)sublayer_out_f16, prev_post_f32,
                (const half*)next_hc_norm_w, norm_s_f16, hidden_dim, hc_mult, rms_eps);
        } else if (d4_lim <= 640) {
            err = launch_kernel_pdl(
                gr_apply_and_norm_prefill_vec4_kernel<128, 5>, grid, dim3(128u), 0, cu_stream,
                streams_f32, (const half*)sublayer_out_f16, prev_post_f32,
                (const half*)next_hc_norm_w, norm_s_f16, hidden_dim, hc_mult, rms_eps);
        } else {
            err = launch_kernel_pdl(
                gr_apply_and_norm_prefill_vec4_kernel<256, 4>, grid, dim3(256u), 0, cu_stream,
                streams_f32, (const half*)sublayer_out_f16, prev_post_f32,
                (const half*)next_hc_norm_w, norm_s_f16, hidden_dim, hc_mult, rms_eps);
        }
    } else {
        err = launch_kernel_pdl(
            gr_apply_and_norm_prefill_general_kernel, grid, dim3((unsigned)GR_PREFILL_FUSED_THREADS), 0, cu_stream,
            streams_f32, (const half*)sublayer_out_f16, prev_post_f32,
            (const half*)next_hc_norm_w, norm_s_f16, hidden_dim, hc_mult, rms_eps);
    }
    if (err != cudaSuccess) {
        return ES_ERR_CUDA;
    }

    pst.valid = true;
    pst.post_valid = false;
    pst.streams_f32 = streams_f32;
    pst.hc_norm_w = next_hc_norm_w;
    pst.inject_w = nullptr;
    pst.post_out = nullptr;
    pst.rows = rows;
    pst.hidden_dim = hidden_dim;
    pst.hc_mult = hc_mult;
    pst.rms_eps = rms_eps;
    pst.stream = cu_stream;
    return ES_OK;
}

es_status_t es_gr_apply_and_norm_inject_prefill_f32(
    float* streams_f32, const void* sublayer_out_f16, const float* prev_post_f32,
    const void* next_hc_norm_w, const void* inject_w, int32_t inject_is_bf16,
    float rms_eps, float* post_out, int32_t rows, int32_t hidden_dim,
    int32_t hc_mult, es_stream_t stream)
{
    if (!streams_f32 || !sublayer_out_f16 || !prev_post_f32 ||
        hidden_dim <= 0 || hc_mult <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    if (!inject_w || !post_out || hc_mult != 4 || (hidden_dim & 15) != 0) {
        return es_gr_apply_and_norm_prefill_f32(
            streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w,
            rms_eps, rows, hidden_dim, hc_mult, stream);
    }

    cudaStream_t cu_stream = (cudaStream_t)stream;
    GrWorkspace& ws = gr_workspace();
    GrPrefillPrenormState& pst = gr_prefill_prenorm_state();
    if (rows < 16 || gr_stream_is_capturing(cu_stream)) {
        std::lock_guard<std::mutex> lock(ws.mu);
        pst.valid = false;
        pst.post_valid = false;
        return es_gr_apply_f32(
            streams_f32, sublayer_out_f16, prev_post_f32, rows, hidden_dim, hc_mult, stream);
    }

    int64_t k_hc = (int64_t)hc_mult * hidden_dim;
    size_t need_bytes = (size_t)rows * (size_t)k_hc * sizeof(half);
    std::lock_guard<std::mutex> lock(ws.mu);
    pst.valid = false;
    pst.post_valid = false;
    half* norm_s_f16 = gr_ensure_prenorm_buf_locked(pst, need_bytes, cu_stream);
    if (!norm_s_f16) {
        return es_gr_apply_f32(
            streams_f32, sublayer_out_f16, prev_post_f32, rows, hidden_dim, hc_mult, stream);
    }

    dim3 grid((unsigned)((rows + 15) / 16), 1u, 1u);
    cudaError_t err;
    if (inject_is_bf16) {
        err = launch_kernel_pdl(
            gr_apply_and_norm_inject_prefill_mma_kernel<true, true>, grid, dim3(256u), 0, cu_stream,
            streams_f32, (const half*)sublayer_out_f16, prev_post_f32,
            (const half*)next_hc_norm_w, (const uint16_t*)inject_w,
            norm_s_f16, post_out, rows, hidden_dim, rms_eps);
    } else {
        err = launch_kernel_pdl(
            gr_apply_and_norm_inject_prefill_mma_kernel<true, false>, grid, dim3(256u), 0, cu_stream,
            streams_f32, (const half*)sublayer_out_f16, prev_post_f32,
            (const half*)next_hc_norm_w, (const uint16_t*)inject_w,
            norm_s_f16, post_out, rows, hidden_dim, rms_eps);
    }
    if (err != cudaSuccess) {
        return ES_ERR_CUDA;
    }

    pst.valid = true;
    pst.post_valid = true;
    pst.streams_f32 = streams_f32;
    pst.hc_norm_w = next_hc_norm_w;
    pst.inject_w = inject_w;
    pst.post_out = post_out;
    pst.rows = rows;
    pst.hidden_dim = hidden_dim;
    pst.hc_mult = hc_mult;
    pst.rms_eps = rms_eps;
    pst.stream = cu_stream;
    return ES_OK;
}

es_status_t es_gr_mix_f32(
    const float* streams_f32, const void* hc_norm_w, const void* down_w,
    const void* up_w, const void* inject_w, float rms_eps, float* post_out,
    void* mixed_f16, void* dots_f32, int32_t rows, int32_t hidden_dim,
    int32_t hc_mult, int32_t lowrank, es_stream_t stream)
{
    return gr_mix_f32_impl(
        streams_f32, hc_norm_w, down_w, up_w, inject_w, rms_eps, post_out,
        mixed_f16, dots_f32, rows, hidden_dim, hc_mult, lowrank, stream, false);
}

es_status_t es_gr_mix_prenorm_f32(
    const float* streams_f32, const void* hc_norm_w, const void* down_w,
    const void* up_w, const void* inject_w, float rms_eps, float* post_out,
    void* mixed_f16, void* dots_f32, int32_t rows, int32_t hidden_dim,
    int32_t hc_mult, int32_t lowrank, es_stream_t stream)
{
    return gr_mix_f32_impl(
        streams_f32, hc_norm_w, down_w, up_w, inject_w, rms_eps, post_out,
        mixed_f16, dots_f32, rows, hidden_dim, hc_mult, lowrank, stream, true);
}

}  // extern "C"
