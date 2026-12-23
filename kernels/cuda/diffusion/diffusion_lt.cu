// Shared dynamic cublasLt wrapper for diffusion CUDA kernels with:
//   - single dlopen/dlsym lookup across conv_vae, graph_ops, dit_ops, sota_ops
//   - open-addressed hash-table algo cache keyed by (kind, m, n, k, ldc, flags)
//   - per-device cached handles & compute capability
//   - stream-keyed workspaces & scratch pools with capture-safe retire-on-grow.

#include "diffusion_lt.cuh"
#include "es_kernels/diffusion.h"
#include "diffusion_common.cuh"

#include <cublasLt.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <mutex>
#include <stdint.h>

namespace es_internal {
size_t diff_conv_live_workspace_bytes(cudaStream_t s);
}

namespace es_diff_internal {
namespace {

constexpr int kMaxDevs = 16;
constexpr int kMaxStreams = 64;
constexpr int kCacheSlots = 256;
constexpr int kMaxProbes = 16;
constexpr size_t kLtWsBytes = 32ULL * 1024ULL * 1024ULL;
constexpr size_t kMaxScratchBytes = 64ULL * 1024ULL * 1024ULL;

struct LtApi {
    cublasStatus_t (*create)(cublasLtHandle_t*) = nullptr;
    cublasStatus_t (*destroy)(cublasLtHandle_t) = nullptr;
    cublasStatus_t (*desc_create)(cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t) = nullptr;
    cublasStatus_t (*desc_set)(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t) = nullptr;
    cublasStatus_t (*desc_destroy)(cublasLtMatmulDesc_t) = nullptr;
    cublasStatus_t (*layout_create)(cublasLtMatrixLayout_t*, cudaDataType_t, uint64_t, uint64_t, int64_t) = nullptr;
    cublasStatus_t (*layout_set)(cublasLtMatrixLayout_t, cublasLtMatrixLayoutAttribute_t, const void*, size_t) = nullptr;
    cublasStatus_t (*layout_destroy)(cublasLtMatrixLayout_t) = nullptr;
    cublasStatus_t (*pref_create)(cublasLtMatmulPreference_t*) = nullptr;
    cublasStatus_t (*pref_set)(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, const void*, size_t) = nullptr;
    cublasStatus_t (*pref_destroy)(cublasLtMatmulPreference_t) = nullptr;
    cublasStatus_t (*heuristic)(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t,
        cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
        cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t*, int*) = nullptr;
    cublasStatus_t (*matmul)(cublasLtHandle_t, cublasLtMatmulDesc_t, const void*, const void*,
        cublasLtMatrixLayout_t, const void*, cublasLtMatrixLayout_t, const void*, const void*,
        cublasLtMatrixLayout_t, void*, cublasLtMatrixLayout_t,
        const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t) = nullptr;
    bool ready = false;
};

const LtApi& get_lt_api() {
    static LtApi api = []() {
        LtApi a;
        void* dl = nullptr;
        auto res = [](void* h, const char* s) -> void* {
            return h ? dlsym(h, s) : dlsym(RTLD_DEFAULT, s);
        };
        if (!dlsym(RTLD_DEFAULT, "cublasLtMatmul")) {
            dl = dlopen("libcublasLt.so.13", RTLD_LAZY | RTLD_LOCAL);
            if (!dl) dl = dlopen("libcublasLt.so.12", RTLD_LAZY | RTLD_LOCAL);
            if (!dl) dl = dlopen("libcublasLt.so", RTLD_LAZY | RTLD_LOCAL);
        }
        a.create = reinterpret_cast<decltype(a.create)>(res(dl, "cublasLtCreate"));
        a.destroy = reinterpret_cast<decltype(a.destroy)>(res(dl, "cublasLtDestroy"));
        a.desc_create = reinterpret_cast<decltype(a.desc_create)>(res(dl, "cublasLtMatmulDescCreate"));
        a.desc_set = reinterpret_cast<decltype(a.desc_set)>(res(dl, "cublasLtMatmulDescSetAttribute"));
        a.desc_destroy = reinterpret_cast<decltype(a.desc_destroy)>(res(dl, "cublasLtMatmulDescDestroy"));
        a.layout_create = reinterpret_cast<decltype(a.layout_create)>(res(dl, "cublasLtMatrixLayoutCreate"));
        a.layout_set = reinterpret_cast<decltype(a.layout_set)>(res(dl, "cublasLtMatrixLayoutSetAttribute"));
        a.layout_destroy = reinterpret_cast<decltype(a.layout_destroy)>(res(dl, "cublasLtMatrixLayoutDestroy"));
        a.pref_create = reinterpret_cast<decltype(a.pref_create)>(res(dl, "cublasLtMatmulPreferenceCreate"));
        a.pref_set = reinterpret_cast<decltype(a.pref_set)>(res(dl, "cublasLtMatmulPreferenceSetAttribute"));
        a.pref_destroy = reinterpret_cast<decltype(a.pref_destroy)>(res(dl, "cublasLtMatmulPreferenceDestroy"));
        a.heuristic = reinterpret_cast<decltype(a.heuristic)>(res(dl, "cublasLtMatmulAlgoGetHeuristic"));
        a.matmul = reinterpret_cast<decltype(a.matmul)>(res(dl, "cublasLtMatmul"));
        a.ready = a.create && a.destroy && a.desc_create && a.desc_set && a.desc_destroy &&
                  a.layout_create && a.layout_set && a.layout_destroy &&
                  a.pref_create && a.pref_set && a.pref_destroy &&
                  a.heuristic && a.matmul;
        return a;
    }();
    return api;
}

struct AlgoKey {
    int32_t kind;   // 0=lin_bf16, 1=conv_row_bf16, 2=bf16_to_f32, 3=fp8_to_f32
    int32_t m;
    int32_t n;
    int32_t k;
    int32_t ldc;
    int32_t flags;  // bit0=has_bias, bit1=al16, bit2=trans_w, bit3=has_beta
};

inline bool algo_key_eq(const AlgoKey& a, const AlgoKey& b) {
    return a.kind == b.kind && a.m == b.m && a.n == b.n &&
           a.k == b.k && a.ldc == b.ldc && a.flags == b.flags;
}

inline uint32_t algo_key_hash(const AlgoKey& k) {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](uint32_t x) {
        h ^= static_cast<uint64_t>(x);
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint32_t>(k.kind));
    mix(static_cast<uint32_t>(k.m));
    mix(static_cast<uint32_t>(k.n));
    mix(static_cast<uint32_t>(k.k));
    mix(static_cast<uint32_t>(k.ldc));
    mix(static_cast<uint32_t>(k.flags));
    return static_cast<uint32_t>(h ^ (h >> 32));
}

struct RetiredNode {
    void* ptr;
    RetiredNode* next;
    size_t bytes;
};

struct StreamBufSlot {
    bool valid = false;
    cudaStream_t stream = nullptr;
    void* ptr = nullptr;
    size_t cap = 0;
    bool pinned = false;
    RetiredNode* retired = nullptr;
};

struct AlgoEntry {
    bool valid = false;
    AlgoKey key = {};
    cublasLtMatmulAlgo_t algo = {};
    size_t ws = 0;
};

struct HandleSlot {
    bool valid = false;
    cudaStream_t stream = nullptr;
    cublasLtHandle_t handle = nullptr;
};

struct LtState {
    std::mutex mu;
    HandleSlot handles[kMaxDevs][kMaxStreams] = {};
    StreamBufSlot ws[kMaxDevs][kMaxStreams] = {};
    StreamBufSlot pools[kDiffScratchPoolCount][kMaxDevs][kMaxStreams] = {};
    AlgoEntry cache[kMaxDevs][kCacheSlots] = {};
};

LtState& lt_state() {
    static LtState st;
    return st;
}

bool stream_is_capturing(cudaStream_t s) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return (cudaStreamIsCapturing(s, &st) == cudaSuccess) && (st != cudaStreamCaptureStatusNone);
}

void* acquire_slot_buf(StreamBufSlot* slots, int32_t dev, size_t need_bytes, size_t alloc_floor, cudaStream_t s) {
    const bool capturing = stream_is_capturing(s);
    auto& state = lt_state();
    std::lock_guard<std::mutex> lock(state.mu);
    int slot = -1;
    for (int i = 0; i < kMaxStreams; ++i) {
        if (slots[i].valid && slots[i].stream == s) { slot = i; break; }
    }
    if (slot < 0) {
        for (int i = 0; i < kMaxStreams; ++i) {
            if (!slots[i].valid) {
                slots[i].valid = true;
                slots[i].stream = s;
                slot = i;
                break;
            }
        }
    }
    if (slot < 0) return nullptr;
    StreamBufSlot& sl = slots[slot];
    if (sl.ptr && sl.cap >= need_bytes) {
        if (capturing) sl.pinned = true;
        return sl.ptr;
    }
    if (capturing) return nullptr;
    (void)dev;
    size_t alloc_bytes = (need_bytes > alloc_floor) ? need_bytes : alloc_floor;
    if (alloc_bytes > kMaxScratchBytes) alloc_bytes = need_bytes;
    void* p = nullptr;
    if (cudaMalloc(&p, alloc_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        if (alloc_bytes == need_bytes || cudaMalloc(&p, need_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        alloc_bytes = need_bytes;
    }
    if (sl.ptr) {
        if (cudaStreamSynchronize(s) != cudaSuccess) {
            (void)cudaGetLastError();
            (void)cudaFree(p);
            return nullptr;
        }
        if (sl.pinned) {
            sl.retired = new RetiredNode{sl.ptr, sl.retired, sl.cap};
            sl.pinned = false;
        } else {
            (void)cudaFree(sl.ptr);
        }
    }
    sl.ptr = p;
    sl.cap = alloc_bytes;
    return p;
}

bool acquire_lt_handle_ws(int32_t dev, cudaStream_t s, cublasLtHandle_t* out_h, void** out_ws) {
    if (dev < 0 || dev >= kMaxDevs) return false;
    const LtApi& lt = get_lt_api();
    if (!lt.ready) return false;
    {
        auto& st = lt_state();
        std::lock_guard<std::mutex> lock(st.mu);
        int match = -1;
        int free_idx = -1;
        for (int i = 0; i < kMaxStreams; ++i) {
            if (st.handles[dev][i].valid) {
                if (st.handles[dev][i].stream == s) {
                    match = i;
                    break;
                }
            } else if (free_idx < 0) {
                free_idx = i;
            }
        }
        const int idx = (match >= 0) ? match : free_idx;
        if (idx < 0) return false;
        HandleSlot& hs = st.handles[dev][idx];
        if (!hs.handle && lt.create(&hs.handle) != CUBLAS_STATUS_SUCCESS) {
            hs.handle = nullptr;
            return false;
        }
        hs.valid = true;
        hs.stream = s;
        *out_h = hs.handle;
    }
    *out_ws = acquire_slot_buf(lt_state().ws[dev], dev, kLtWsBytes, kLtWsBytes, s);
    return true;
}

bool lookup_cached_algo(int32_t dev, const AlgoKey& key, size_t max_ws, cublasLtMatmulAlgo_t* algo, size_t* ws_use) {
    auto& st = lt_state();
    std::lock_guard<std::mutex> lock(st.mu);
    const uint32_t base = algo_key_hash(key) & (kCacheSlots - 1);
    for (int p = 0; p < kMaxProbes; ++p) {
        const AlgoEntry& e = st.cache[dev][(base + p) & (kCacheSlots - 1)];
        if (!e.valid) return false;
        if (algo_key_eq(e.key, key) && e.ws <= max_ws) {
            *algo = e.algo;
            *ws_use = e.ws;
            return true;
        }
    }
    return false;
}

void store_cached_algo(int32_t dev, const AlgoKey& key, const cublasLtMatmulAlgo_t& algo, size_t ws_use) {
    auto& st = lt_state();
    std::lock_guard<std::mutex> lock(st.mu);
    const uint32_t base = algo_key_hash(key) & (kCacheSlots - 1);
    for (int p = 0; p < kMaxProbes; ++p) {
        AlgoEntry& e = st.cache[dev][(base + p) & (kCacheSlots - 1)];
        if (!e.valid || algo_key_eq(e.key, key)) {
            e.valid = true;
            e.key = key;
            e.algo = algo;
            e.ws = ws_use;
            return;
        }
    }
    AlgoEntry& ev = st.cache[dev][base];
    ev.valid = true;
    ev.key = key;
    ev.algo = algo;
    ev.ws = ws_use;
}

bool select_and_run_lt(
    const LtApi& lt,
    int32_t dev,
    cublasLtHandle_t h,
    cublasLtMatmulDesc_t op,
    cublasLtMatrixLayout_t ad,
    cublasLtMatrixLayout_t bd,
    cublasLtMatrixLayout_t cd,
    cublasLtMatrixLayout_t dd,
    const AlgoKey& key,
    const void* alpha,
    const void* a_ptr,
    const void* b_ptr,
    const void* beta,
    const void* c_ptr,
    void* d_ptr,
    void* ws,
    size_t max_ws,
    cudaStream_t s)
{
    cublasLtMatmulAlgo_t algo = {};
    size_t ws_use = 0;
    bool have = lookup_cached_algo(dev, key, max_ws, &algo, &ws_use);
    if (!have) {
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulHeuristicResult_t heur = {};
        int ret = 0;
        if (lt.pref_create(&pref) == CUBLAS_STATUS_SUCCESS) {
            if (lt.pref_set(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)) == CUBLAS_STATUS_SUCCESS &&
                lt.heuristic(h, op, ad, bd, cd, dd, pref, 1, &heur, &ret) == CUBLAS_STATUS_SUCCESS &&
                ret > 0) {
                algo = heur.algo;
                ws_use = heur.workspaceSize;
                have = true;
                store_cached_algo(dev, key, algo, ws_use);
            }
            lt.pref_destroy(pref);
        }
    }
    if (!have) return false;
    return lt.matmul(h, op, alpha, a_ptr, ad, b_ptr, bd, beta, c_ptr, cd, d_ptr, dd,
                     &algo, ws_use ? ws : nullptr, ws_use, s) == CUBLAS_STATUS_SUCCESS;
}

}  // namespace

void* diff_stream_scratch_get(int pool_id, size_t need_bytes, cudaStream_t s) {
    if (pool_id < 0 || pool_id >= kDiffScratchPoolCount || need_bytes == 0 || need_bytes > kMaxScratchBytes) {
        return nullptr;
    }
    const DiffDevCap cap = query_dev_cap();
    if (!cap.valid) return nullptr;
    const size_t floor_bytes = (pool_id == kDiffScratchSageMeans) ? (256ULL * 1024ULL) :
                               ((pool_id == kDiffScratchGroupNormPartials) ? (1024ULL * 1024ULL) : need_bytes);
    return acquire_slot_buf(lt_state().pools[pool_id][cap.dev], cap.dev, need_bytes, floor_bytes, s);
}

void release_diff_lt_stream(cudaStream_t s) {
    if (!s) return;
    int prev_dev = -1;
    if (cudaGetDevice(&prev_dev) != cudaSuccess) prev_dev = -1;
    struct FreeItem {
        int dev;
        void* ptr;
    };
    struct HandleItem {
        int dev;
        cublasLtHandle_t handle;
    };
    FreeItem items[128];
    int n_items = 0;
    HandleItem h_items[kMaxDevs * 4];
    int n_handles = 0;
    RetiredNode* ret_heads[kMaxDevs] = {};
    RetiredNode* handle_overflow[kMaxDevs] = {};
    bool any_found = false;

    auto collect_array = [&](StreamBufSlot (&arr)[kMaxDevs][kMaxStreams]) {
        auto& st = lt_state();
        std::lock_guard<std::mutex> lock(st.mu);
        for (int d = 0; d < kMaxDevs; ++d) {
            for (int i = 0; i < kMaxStreams; ++i) {
                StreamBufSlot& sl = arr[d][i];
                if (!sl.valid || sl.stream != s) continue;
                any_found = true;
                if (sl.ptr) {
                    if (n_items < 128) {
                        items[n_items++] = {d, sl.ptr};
                    } else {
                        ret_heads[d] = new RetiredNode{sl.ptr, ret_heads[d], sl.cap};
                    }
                }
                if (sl.retired) {
                    RetiredNode* h = sl.retired;
                    RetiredNode* t = h;
                    while (t->next) t = t->next;
                    t->next = ret_heads[d];
                    ret_heads[d] = h;
                    sl.retired = nullptr;
                }
                sl.ptr = nullptr;
                sl.cap = 0;
                sl.stream = nullptr;
                sl.valid = false;
                sl.pinned = false;
            }
        }
    };

    collect_array(lt_state().ws);
    for (int p = 0; p < kDiffScratchPoolCount; ++p) {
        collect_array(lt_state().pools[p]);
    }
    {
        auto& st = lt_state();
        std::lock_guard<std::mutex> lock(st.mu);
        for (int d = 0; d < kMaxDevs; ++d) {
            for (int i = 0; i < kMaxStreams; ++i) {
                HandleSlot& hs = st.handles[d][i];
                if (!hs.valid || hs.stream != s) continue;
                any_found = true;
                if (hs.handle) {
                    if (n_handles < kMaxDevs * 4) {
                        h_items[n_handles++] = {d, hs.handle};
                    } else {
                        handle_overflow[d] = new RetiredNode{reinterpret_cast<void*>(hs.handle), handle_overflow[d], 0};
                    }
                }
                hs.valid = false;
                hs.stream = nullptr;
                hs.handle = nullptr;
            }
        }
    }
    if (any_found) {
        (void)cudaStreamSynchronize(s);
    }
    const LtApi& lt = get_lt_api();
    for (int j = 0; j < n_handles; ++j) {
        if (prev_dev >= 0 && h_items[j].dev != prev_dev) (void)cudaSetDevice(h_items[j].dev);
        if (lt.destroy) (void)lt.destroy(h_items[j].handle);
        (void)cudaGetLastError();
    }
    for (int d = 0; d < kMaxDevs; ++d) {
        if (!handle_overflow[d]) continue;
        if (prev_dev >= 0 && d != prev_dev) (void)cudaSetDevice(d);
        for (RetiredNode* n = handle_overflow[d]; n; ) {
            RetiredNode* nx = n->next;
            if (lt.destroy && n->ptr) (void)lt.destroy(reinterpret_cast<cublasLtHandle_t>(n->ptr));
            delete n;
            n = nx;
        }
        (void)cudaGetLastError();
    }
    for (int j = 0; j < n_items; ++j) {
        if (prev_dev >= 0 && items[j].dev != prev_dev) (void)cudaSetDevice(items[j].dev);
        (void)cudaFree(items[j].ptr);
        (void)cudaGetLastError();
    }
    for (int d = 0; d < kMaxDevs; ++d) {
        if (!ret_heads[d]) continue;
        if (prev_dev >= 0 && d != prev_dev) (void)cudaSetDevice(d);
        for (RetiredNode* n = ret_heads[d]; n; ) {
            RetiredNode* nx = n->next;
            if (n->ptr) (void)cudaFree(n->ptr);
            delete n;
            n = nx;
        }
        (void)cudaGetLastError();
    }
    if (prev_dev >= 0) (void)cudaSetDevice(prev_dev);
}

bool diff_lt_linear_bf16(
    const void* x,
    const void* w,
    const void* bias,
    void* out,
    int32_t m_out,
    int32_t n_rows,
    int32_t k_dim,
    float alpha,
    float beta,
    cudaStream_t s)
{
    const DiffDevCap cap = query_dev_cap();
    const LtApi& lt = get_lt_api();
    if (!cap.valid || !lt.ready) return false;
    if (bias && beta != 0.0f) return false;
    cublasLtHandle_t h = nullptr;
    void* ws = nullptr;
    if (!acquire_lt_handle_ws(cap.dev, s, &h, &ws)) return false;
    const size_t max_ws = ws ? kLtWsBytes : 0;
    const int32_t hb = bias ? 1 : 0;
    const int32_t has_beta = (beta != 0.0f) ? 1 : 0;
    const int32_t al16 =
        (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) |
           reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(bias)) & 15u) == 0u) ? 1 : 0;

    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t ad = nullptr, bd = nullptr, cd = nullptr;
    bool ok = false;
    if (lt.desc_create(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
        const cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
        bool s_ok = (lt.desc_set(op, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) == CUBLAS_STATUS_SUCCESS) &&
                    (lt.desc_set(op, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) == CUBLAS_STATUS_SUCCESS);
        if (s_ok && hb) {
            const cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
            const cudaDataType_t bdt = CUDA_R_16BF;
            s_ok = (lt.desc_set(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)) == CUBLAS_STATUS_SUCCESS) &&
                   (lt.desc_set(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)) == CUBLAS_STATUS_SUCCESS) &&
                   (lt.desc_set(op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bdt, sizeof(bdt)) == CUBLAS_STATUS_SUCCESS);
        }
        if (s_ok &&
            lt.layout_create(&ad, CUDA_R_16BF, k_dim, m_out, k_dim) == CUBLAS_STATUS_SUCCESS &&
            lt.layout_create(&bd, CUDA_R_16BF, k_dim, n_rows, k_dim) == CUBLAS_STATUS_SUCCESS &&
            lt.layout_create(&cd, CUDA_R_16BF, m_out, n_rows, m_out) == CUBLAS_STATUS_SUCCESS) {
            const AlgoKey key = {0, m_out, n_rows, k_dim, m_out, hb | (al16 << 1) | (has_beta << 3)};
            ok = select_and_run_lt(lt, cap.dev, h, op, ad, bd, cd, cd, key,
                                   &alpha, w, x, &beta, out, out, ws, max_ws, s);
        }
    }
    if (cd) lt.layout_destroy(cd);
    if (bd) lt.layout_destroy(bd);
    if (ad) lt.layout_destroy(ad);
    if (op) lt.desc_destroy(op);
    return ok;
}

bool diff_lt_gemm_bf16_to_f32(
    const void* x,
    const void* w,
    float* out_f32,
    int32_t n_rows,
    int32_t m_out,
    int32_t k_dim,
    bool trans_w,
    cudaStream_t s)
{
    const DiffDevCap cap = query_dev_cap();
    const LtApi& lt = get_lt_api();
    if (!cap.valid || !lt.ready) return false;
    cublasLtHandle_t h = nullptr;
    void* ws = nullptr;
    if (!acquire_lt_handle_ws(cap.dev, s, &h, &ws)) return false;
    const size_t max_ws = ws ? kLtWsBytes : 0;
    const int32_t al16 =
        (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) |
           reinterpret_cast<uintptr_t>(out_f32)) & 15u) == 0u) ? 1 : 0;

    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t ad = nullptr, bd = nullptr, cd = nullptr;
    bool ok = false;
    if (lt.desc_create(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
        // Row-major out[n_rows, m_out] = x[n_rows, k_dim] @ w (trans_w ? [m_out, k_dim]^T : [k_dim, m_out])
        // Col-major out_col[m_out, n_rows] = (trans_w ? w_col^T : w_col) @ x_col[k_dim, n_rows].
        const cublasOperation_t op_a = trans_w ? CUBLAS_OP_T : CUBLAS_OP_N;
        const cublasOperation_t op_b = CUBLAS_OP_N;
        bool s_ok = (lt.desc_set(op, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)) == CUBLAS_STATUS_SUCCESS) &&
                    (lt.desc_set(op, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)) == CUBLAS_STATUS_SUCCESS);
        const uint64_t a_rows = trans_w ? static_cast<uint64_t>(k_dim) : static_cast<uint64_t>(m_out);
        const uint64_t a_cols = trans_w ? static_cast<uint64_t>(m_out) : static_cast<uint64_t>(k_dim);
        const int64_t lda = static_cast<int64_t>(a_rows);
        if (s_ok &&
            lt.layout_create(&ad, CUDA_R_16BF, a_rows, a_cols, lda) == CUBLAS_STATUS_SUCCESS &&
            lt.layout_create(&bd, CUDA_R_16BF, k_dim, n_rows, k_dim) == CUBLAS_STATUS_SUCCESS &&
            lt.layout_create(&cd, CUDA_R_32F, m_out, n_rows, m_out) == CUBLAS_STATUS_SUCCESS) {
            const float alpha = 1.0f, beta = 0.0f;
            const AlgoKey key = {2, m_out, n_rows, k_dim, m_out, (al16 << 1) | (trans_w ? (1 << 2) : 0)};
            ok = select_and_run_lt(lt, cap.dev, h, op, ad, bd, cd, cd, key,
                                   &alpha, w, x, &beta, out_f32, out_f32, ws, max_ws, s);
        }
    }
    if (cd) lt.layout_destroy(cd);
    if (bd) lt.layout_destroy(bd);
    if (ad) lt.layout_destroy(ad);
    if (op) lt.desc_destroy(op);
    return ok;
}

bool diff_lt_conv_row_bf16(
    const void* weight,
    const void* x_col,
    const void* bias,
    void* out,
    int32_t m_c,
    int32_t n_p,
    int32_t k,
    int32_t ldc,
    cudaStream_t s)
{
    const DiffDevCap cap = query_dev_cap();
    const LtApi& lt = get_lt_api();
    if (!cap.valid || !lt.ready) return false;
    cublasLtHandle_t h = nullptr;
    void* ws = nullptr;
    if (!acquire_lt_handle_ws(cap.dev, s, &h, &ws)) return false;
    const size_t max_ws = ws ? kLtWsBytes : 0;
    const int32_t hb = bias ? 1 : 0;
    const int32_t al16 =
        (((reinterpret_cast<uintptr_t>(weight) | reinterpret_cast<uintptr_t>(x_col) |
           reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(bias)) & 15u) == 0u) ? 1 : 0;
    const cublasLtOrder_t row_ord = CUBLASLT_ORDER_ROW;

    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t ad = nullptr, bd = nullptr, cd = nullptr;
    bool ok = false;
    if (lt.desc_create(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
        const cublasOperation_t op_n = CUBLAS_OP_N;
        bool s_ok = (lt.desc_set(op, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof(op_n)) == CUBLAS_STATUS_SUCCESS) &&
                    (lt.desc_set(op, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) == CUBLAS_STATUS_SUCCESS);
        if (s_ok && hb) {
            const cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
            const cudaDataType_t bdt = CUDA_R_16BF;
            s_ok = (lt.desc_set(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)) == CUBLAS_STATUS_SUCCESS) &&
                   (lt.desc_set(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)) == CUBLAS_STATUS_SUCCESS) &&
                   (lt.desc_set(op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bdt, sizeof(bdt)) == CUBLAS_STATUS_SUCCESS);
        }
        if (s_ok &&
            lt.layout_create(&ad, CUDA_R_16BF, m_c, k, k) == CUBLAS_STATUS_SUCCESS &&
            lt.layout_create(&bd, CUDA_R_16BF, k, n_p, n_p) == CUBLAS_STATUS_SUCCESS &&
            lt.layout_create(&cd, CUDA_R_16BF, m_c, n_p, ldc) == CUBLAS_STATUS_SUCCESS &&
            lt.layout_set(ad, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_ord, sizeof(row_ord)) == CUBLAS_STATUS_SUCCESS &&
            lt.layout_set(bd, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_ord, sizeof(row_ord)) == CUBLAS_STATUS_SUCCESS &&
            lt.layout_set(cd, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_ord, sizeof(row_ord)) == CUBLAS_STATUS_SUCCESS) {
            const float alpha = 1.0f, beta = 0.0f;
            const AlgoKey key = {1, m_c, n_p, k, ldc, hb | (al16 << 1)};
            ok = select_and_run_lt(lt, cap.dev, h, op, ad, bd, cd, cd, key,
                                   &alpha, weight, x_col, &beta, out, out, ws, max_ws, s);
        }
    }
    if (cd) lt.layout_destroy(cd);
    if (bd) lt.layout_destroy(bd);
    if (ad) lt.layout_destroy(ad);
    if (op) lt.desc_destroy(op);
    return ok;
}

bool diff_lt_gemm_fp8_to_f32(
    const uint8_t* x_fp8,
    const uint8_t* w_fp8,
    float* out_f32,
    int32_t m,
    int32_t n,
    int32_t k,
    cudaStream_t s)
{
    const DiffDevCap cap = query_dev_cap();
    const LtApi& lt = get_lt_api();
    if (!cap.valid || !cap.has_fp8_mma || !lt.ready) return false;
    if ((m & 15) != 0 || (n & 15) != 0 || (k & 15) != 0) return false;
    if (((reinterpret_cast<uintptr_t>(x_fp8) | reinterpret_cast<uintptr_t>(w_fp8) |
          reinterpret_cast<uintptr_t>(out_f32)) & 15u) != 0u) {
        return false;
    }
    cublasLtHandle_t h = nullptr;
    void* ws = nullptr;
    if (!acquire_lt_handle_ws(cap.dev, s, &h, &ws)) return false;
    const size_t max_ws = ws ? kLtWsBytes : 0;

    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t ad = nullptr, bd = nullptr, cd = nullptr;
    bool ok = false;
    if (lt.desc_create(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
        const cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
        bool s_ok = (lt.desc_set(op, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) == CUBLAS_STATUS_SUCCESS) &&
                    (lt.desc_set(op, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) == CUBLAS_STATUS_SUCCESS);
        if (s_ok &&
            lt.layout_create(&ad, CUDA_R_8F_E4M3, k, n, k) == CUBLAS_STATUS_SUCCESS &&
            lt.layout_create(&bd, CUDA_R_8F_E4M3, k, m, k) == CUBLAS_STATUS_SUCCESS &&
            lt.layout_create(&cd, CUDA_R_32F, n, m, n) == CUBLAS_STATUS_SUCCESS) {
            const float alpha = 1.0f, beta = 0.0f;
            const AlgoKey key = {3, n, m, k, n, 2};
            ok = select_and_run_lt(lt, cap.dev, h, op, ad, bd, cd, cd, key,
                                   &alpha, w_fp8, x_fp8, &beta, out_f32, out_f32, ws, max_ws, s);
        }
    }
    if (cd) lt.layout_destroy(cd);
    if (bd) lt.layout_destroy(bd);
    if (ad) lt.layout_destroy(ad);
    if (op) lt.desc_destroy(op);
    return ok;
}

size_t diff_lt_live_workspace_bytes(cudaStream_t s) {
    auto& st = lt_state();
    std::lock_guard<std::mutex> lock(st.mu);
    size_t total = 0;
    auto scan = [&](StreamBufSlot (&arr)[kMaxDevs][kMaxStreams]) {
        for (int d = 0; d < kMaxDevs; ++d) {
            for (int i = 0; i < kMaxStreams; ++i) {
                const StreamBufSlot& sl = arr[d][i];
                if (!sl.valid) continue;
                if (s != nullptr && sl.stream != s) continue;
                if (sl.ptr) total += sl.cap;
                for (RetiredNode* n = sl.retired; n; n = n->next) total += n->bytes;
            }
        }
    };
    scan(st.ws);
    for (int p = 0; p < kDiffScratchPoolCount; ++p) scan(st.pools[p]);
    return total;
}

uint32_t diff_lt_live_handles(cudaStream_t s) {
    auto& st = lt_state();
    std::lock_guard<std::mutex> lock(st.mu);
    uint32_t total = 0;
    for (int d = 0; d < kMaxDevs; ++d) {
        for (int i = 0; i < kMaxStreams; ++i) {
            const HandleSlot& hs = st.handles[d][i];
            if (!hs.valid) continue;
            if (s != nullptr && hs.stream != s) continue;
            ++total;
        }
    }
    return total;
}

}  // namespace es_diff_internal

extern "C" size_t es_diff_live_workspace_bytes(es_stream_t stream) {
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    return es_diff_internal::diff_lt_live_workspace_bytes(s) +
           es_internal::diff_conv_live_workspace_bytes(s);
}

extern "C" uint32_t es_diff_live_lt_handle_count(es_stream_t stream) {
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    return es_diff_internal::diff_lt_live_handles(s);
}
