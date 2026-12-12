#include "es_kernels/common.h"
#include <cuda_runtime.h>
#include <mutex>
#include <stdio.h>

namespace {

struct L2PersistCaps {
    int max_persist = 0;
    int max_window = 0;
    bool queried = false;
};

static std::mutex g_l2_persist_mu;
static L2PersistCaps g_l2_persist_cache[16];
static size_t g_l2_persist_hwm[16] = {};

static L2PersistCaps get_l2_persist_caps(int* out_dev = nullptr)
{
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        if (out_dev) *out_dev = -1;
        return L2PersistCaps{};
    }
    if (out_dev) *out_dev = dev;
    std::lock_guard<std::mutex> lock(g_l2_persist_mu);
    L2PersistCaps& c = g_l2_persist_cache[dev];
    if (!c.queried) {
        int mp = 0, mw = 0;
        if (cudaDeviceGetAttribute(&mp, cudaDevAttrMaxPersistingL2CacheSize, dev) != cudaSuccess) mp = 0;
        if (cudaDeviceGetAttribute(&mw, cudaDevAttrMaxAccessPolicyWindowSize, dev) != cudaSuccess) mw = 0;
        c.max_persist = mp;
        c.max_window = mw;
        c.queried = true;
    }
    return c;
}

static bool ensure_l2_persist_limit(int dev, size_t target_bytes, int max_persist)
{
    if (dev < 0 || dev >= 16 || max_persist <= 0) return false;
    constexpr size_t ES_MAX_PERSIST_CARVEOUT = 8ull * 1024ull * 1024ull;
    if (target_bytes > ES_MAX_PERSIST_CARVEOUT) {
        target_bytes = ES_MAX_PERSIST_CARVEOUT;
    }
    if (target_bytes > (size_t)max_persist) {
        target_bytes = (size_t)max_persist;
    }
    std::lock_guard<std::mutex> lock(g_l2_persist_mu);
    if (target_bytes <= g_l2_persist_hwm[dev]) {
        return true;
    }
    const cudaError_t err = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, target_bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "[es_set_l2_persist_window] cudaDeviceSetLimit(%zu) failed: %s\n",
                target_bytes, cudaGetErrorString(err));
        return false;
    }
    g_l2_persist_hwm[dev] = target_bytes;
    return true;
}

}  // namespace

extern "C" {

es_status_t es_set_l2_persist_window(
    void* base_ptr, uint64_t num_bytes, float hit_ratio, es_stream_t stream)
{
    if (!base_ptr || num_bytes == 0 || hit_ratio < 0.0f || hit_ratio > 1.0f) {
        return ES_ERR_INVALID_ARG;
    }
    int dev = -1;
    const L2PersistCaps caps = get_l2_persist_caps(&dev);
    if (dev < 0 || caps.max_persist <= 0 || caps.max_window <= 0) {
        return ES_OK;
    }
    constexpr size_t ES_MAX_PERSIST_CARVEOUT = 8ull * 1024ull * 1024ull;
    const size_t max_allowed = ((size_t)caps.max_persist < ES_MAX_PERSIST_CARVEOUT)
        ? (size_t)caps.max_persist : ES_MAX_PERSIST_CARVEOUT;
    // Skip persisting L2 carveout when the buffer exceeds the budget: a buffer
    // larger than the carveout thrashes 100% while shrinking general L2 capacity.
    if (num_bytes > (uint64_t)max_allowed || num_bytes > (uint64_t)caps.max_window) {
        return ES_OK;
    }
    const size_t target_persist = (size_t)num_bytes;
    if (!ensure_l2_persist_limit(dev, target_persist, caps.max_persist)) {
        return ES_ERR_CUDA;
    }
    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.base_ptr = base_ptr;
    attr.accessPolicyWindow.num_bytes = (size_t)num_bytes;
    attr.accessPolicyWindow.hitRatio = hit_ratio;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    const cudaError_t err = cudaStreamSetAttribute(
        (cudaStream_t)stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    if (err != cudaSuccess) {
        fprintf(stderr, "[es_set_l2_persist_window] failed: %s\n", cudaGetErrorString(err));
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

es_status_t es_reset_l2_persist_window(es_stream_t stream)
{
    const L2PersistCaps caps = get_l2_persist_caps();
    if (caps.max_persist <= 0 || caps.max_window <= 0) {
        return ES_OK;
    }
    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.num_bytes = 0;
    const cudaError_t err = cudaStreamSetAttribute(
        (cudaStream_t)stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    if (err != cudaSuccess) {
        fprintf(stderr, "[es_reset_l2_persist_window] failed: %s\n", cudaGetErrorString(err));
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

}  // extern "C"
