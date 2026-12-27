#include "es_kernels/common.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <math.h>
#include <mutex>
#include <stdio.h>
#include <vector>

namespace {

struct L2PersistCaps {
    int l2_size = 0;
    int max_persist = 0;
    int max_window = 0;
    bool queried = false;
    bool warned_unsupported = false;
};

static std::mutex g_l2_persist_mu;
static L2PersistCaps g_l2_persist_cache[16];
static size_t g_l2_persist_hwm[16] = {};
static std::vector<es_stream_t> g_l2_active_streams[16];

static size_t compute_persist_budget(const L2PersistCaps& caps)
{
    if (caps.max_persist <= 0) return 0;
    size_t budget = (size_t)caps.max_persist;
    if (caps.l2_size > 0) {
        // Reserve at most 3/8 of live L2 capacity for persisting windows so
        // streaming weights and gathers retain >= 62.5% of L2 across arches.
        const size_t l2_frac = ((size_t)caps.l2_size * 3u) / 8u;
        if (l2_frac < budget) budget = l2_frac;
    }
    return budget;
}

static L2PersistCaps get_l2_persist_caps(int* out_dev = nullptr, bool* out_warn_unsupported = nullptr)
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
        int l2 = 0, mp = 0, mw = 0;
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess) l2 = 0;
        if (cudaDeviceGetAttribute(&mp, cudaDevAttrMaxPersistingL2CacheSize, dev) != cudaSuccess) mp = 0;
        if (cudaDeviceGetAttribute(&mw, cudaDevAttrMaxAccessPolicyWindowSize, dev) != cudaSuccess) mw = 0;
        c.l2_size = l2;
        c.max_persist = mp;
        c.max_window = mw;
        c.queried = true;
    }
    if (out_warn_unsupported) {
        *out_warn_unsupported = false;
        if ((c.max_persist <= 0 || c.max_window <= 0) && !c.warned_unsupported) {
            c.warned_unsupported = true;
            *out_warn_unsupported = true;
        }
    }
    return c;
}

static bool ensure_l2_persist_limit(int dev, size_t target_bytes, const L2PersistCaps& caps)
{
    const size_t max_budget = compute_persist_budget(caps);
    if (dev < 0 || dev >= 16 || max_budget == 0) return false;
    if (target_bytes > max_budget) {
        fprintf(stderr, "[es_set_l2_persist_window] WARN: clamping persist limit %zu -> %zu bytes (l2_size=%d, max_persist=%d)\n",
                target_bytes, max_budget, caps.l2_size, caps.max_persist);
        target_bytes = max_budget;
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
    if (!base_ptr || num_bytes == 0 || !isfinite(hit_ratio) || hit_ratio < 0.0f || hit_ratio > 1.0f) {
        return ES_ERR_INVALID_ARG;
    }
    int dev = -1;
    bool warn_unsupported = false;
    const L2PersistCaps caps = get_l2_persist_caps(&dev, &warn_unsupported);
    if (dev < 0 || caps.max_persist <= 0 || caps.max_window <= 0) {
        if (warn_unsupported) {
            fprintf(stderr, "[es_set_l2_persist_window] WARN: persisting L2 unsupported on device %d (max_persist=%d, max_window=%d)\n",
                    dev, caps.max_persist, caps.max_window);
        }
        return ES_OK;
    }
    const size_t max_allowed = compute_persist_budget(caps);
    // Skip persisting L2 carveout when the buffer exceeds the device-probed budget:
    // a buffer larger than the carveout thrashes while shrinking general L2 capacity.
    // Emit a warning instead of skipping silently; return ES_OK for caller contract compatibility.
    if (max_allowed == 0 || num_bytes > (uint64_t)max_allowed || num_bytes > (uint64_t)caps.max_window) {
        fprintf(stderr, "[es_set_l2_persist_window] WARN: skipping persisting L2 window (requested=%llu bytes exceeds usable limit=%zu bytes, l2_size=%d, max_persist=%d, max_window=%d)\n",
                (unsigned long long)num_bytes, max_allowed, caps.l2_size, caps.max_persist, caps.max_window);
        return ES_OK;
    }
    const size_t target_persist = (size_t)num_bytes;
    if (!ensure_l2_persist_limit(dev, target_persist, caps)) {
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
    {
        std::lock_guard<std::mutex> lock(g_l2_persist_mu);
        auto& active = g_l2_active_streams[dev];
        if (std::find(active.begin(), active.end(), stream) == active.end()) {
            active.push_back(stream);
        }
    }
    return ES_OK;
}

es_status_t es_reset_l2_persist_window(es_stream_t stream)
{
    int dev = -1;
    const L2PersistCaps caps = get_l2_persist_caps(&dev);
    if (dev < 0 || caps.max_persist <= 0 || caps.max_window <= 0) {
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
    {
        std::lock_guard<std::mutex> lock(g_l2_persist_mu);
        auto& active = g_l2_active_streams[dev];
        active.erase(std::remove(active.begin(), active.end(), stream), active.end());
        if (active.empty() && g_l2_persist_hwm[dev] > 0) {
            const cudaError_t limit_err = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
            if (limit_err != cudaSuccess) {
                fprintf(stderr, "[es_reset_l2_persist_window] cudaDeviceSetLimit(0) failed: %s\n",
                        cudaGetErrorString(limit_err));
                return ES_ERR_CUDA;
            }
            g_l2_persist_hwm[dev] = 0;
        }
    }
    return ES_OK;
}

}  // extern "C"

namespace es_internal {

void release_l2_persist_stream(cudaStream_t s)
{
    const es_stream_t es_s = reinterpret_cast<es_stream_t>(s);
    int devs_to_reset[16];
    int n_reset = 0;
    {
        std::lock_guard<std::mutex> lock(g_l2_persist_mu);
        for (int dev = 0; dev < 16; ++dev) {
            auto& active = g_l2_active_streams[dev];
            const size_t before = active.size();
            active.erase(std::remove(active.begin(), active.end(), es_s), active.end());
            if (active.size() != before && active.empty() && g_l2_persist_hwm[dev] > 0) {
                devs_to_reset[n_reset++] = dev;
            }
        }
    }
    int cur_dev = -1;
    const bool have_cur = (cudaGetDevice(&cur_dev) == cudaSuccess);
    for (int i = 0; i < n_reset; ++i) {
        const int dev = devs_to_reset[i];
        bool switched = false;
        if (have_cur && cur_dev != dev) {
            if (cudaSetDevice(dev) != cudaSuccess) {
                (void)cudaGetLastError();
                continue;
            }
            switched = true;
        }
        std::lock_guard<std::mutex> lock(g_l2_persist_mu);
        if (g_l2_active_streams[dev].empty() && g_l2_persist_hwm[dev] > 0) {
            if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0) == cudaSuccess) {
                g_l2_persist_hwm[dev] = 0;
            } else {
                (void)cudaGetLastError();
            }
        }
        if (switched) {
            (void)cudaSetDevice(cur_dev);
        }
    }
}

}  // namespace es_internal
