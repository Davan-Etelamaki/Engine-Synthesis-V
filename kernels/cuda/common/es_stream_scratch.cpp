// Out-of-line host runtime for per-(device, stream) scratch pools and graph-pin cleanup.
#include "common/es_stream_scratch.cuh"
#include <limits.h>

namespace es_internal {

ES_SCRATCH_API bool es_retired_node_drainable(
    const EsRetiredBuf* node, bool drain_pinned, cudaStream_t unpin_stream, bool match_stream)
{
    if (!node->pinned_by_graph) return true;
    if (!drain_pinned) return false;
    if (!match_stream) return true;
    return node->tracked_pin || (node->owner_stream == unpin_stream);
}

ES_SCRATCH_API bool es_stream_capture_query(cudaStream_t s, bool* out_capturing) {
    if (out_capturing) *out_capturing = false;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    cudaError_t err = cudaStreamIsCapturing(s, &st);
    if (err != cudaSuccess) {
        fprintf(stderr, "es_stream_capture_query: cudaStreamIsCapturing failed: %s\n",
                cudaGetErrorString(err));
        (void)cudaGetLastError();
        return false;
    }
    if (out_capturing) *out_capturing = (st != cudaStreamCaptureStatusNone);
    return true;
}

ES_SCRATCH_API bool es_is_stream_capturing(cudaStream_t s) {
    bool cap = false;
    if (!es_stream_capture_query(s, &cap)) return true;
    return cap;
}

ES_SCRATCH_API EsStreamCleanupRegistry& es_stream_cleanup_registry() {
    static EsStreamCleanupRegistry* reg = new EsStreamCleanupRegistry();
    return *reg;
}

ES_SCRATCH_API void es_register_stream_buf_pool(
    EsStreamBufSlot slots[kEsMaxDevices][kEsMaxStreams],
    EsRetiredBuf* retired[kEsMaxDevices],
    std::mutex* mu)
{
    if (!slots || !retired || !mu) return;
    auto& reg = es_stream_cleanup_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    for (int i = 0; i < reg.pool_count; ++i) {
        if (reg.pools[i].slots == slots) {
            return;
        }
    }
    if (reg.pool_count < EsStreamCleanupRegistry::kMaxPools) {
        reg.pools[reg.pool_count++] = {slots, retired, mu};
    } else {
        fprintf(stderr,
                "es_register_stream_buf_pool: registry full (max=%d), pool will not be auto-released\n",
                EsStreamCleanupRegistry::kMaxPools);
    }
}

ES_SCRATCH_API bool es_register_stream_graph_unpin_cb(EsStreamGraphUnpinCb cb) {
    if (!cb) return false;
    auto& reg = es_stream_cleanup_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    for (int i = 0; i < reg.unpin_cb_count; ++i) {
        if (reg.unpin_cbs[i] == cb) return true;
    }
    if (reg.unpin_cb_count < EsStreamCleanupRegistry::kMaxUnpinCbs) {
        reg.unpin_cbs[reg.unpin_cb_count++] = cb;
        return true;
    }
    fprintf(stderr,
            "es_register_stream_graph_unpin_cb: registry full (max=%d), callback dropped\n",
            EsStreamCleanupRegistry::kMaxUnpinCbs);
    return false;
}

ES_SCRATCH_API bool es_register_stream_release_cb(EsStreamReleaseCb cb) {
    if (!cb) return false;
    auto& reg = es_stream_cleanup_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    for (int i = 0; i < reg.release_cb_count; ++i) {
        if (reg.release_cbs[i] == cb) return true;
    }
    if (reg.release_cb_count < EsStreamCleanupRegistry::kMaxReleaseCbs) {
        reg.release_cbs[reg.release_cb_count++] = cb;
        return true;
    }
    fprintf(stderr,
            "es_register_stream_release_cb: registry full (max=%d), callback dropped\n",
            EsStreamCleanupRegistry::kMaxReleaseCbs);
    return false;
}

ES_SCRATCH_API bool es_pin_cur_device(int& out_dev) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kEsMaxDevices) {
        (void)cudaGetLastError();
        return false;
    }
    out_dev = dev;
    return true;
}

ES_SCRATCH_API int32_t es_get_stream_graph_pin_count_dev(int dev, cudaStream_t s) {
    if (dev < 0 || dev >= kEsMaxDevices) return 0;
    auto& reg = es_stream_cleanup_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    for (int i = 0; i < EsStreamCleanupRegistry::kMaxPinEntries; ++i) {
        const EsStreamGraphPinEntry& pe = reg.pins[i];
        if (pe.valid && pe.dev == dev && pe.stream == s) {
            return pe.active_captured_graphs;
        }
    }
    return 0;
}

ES_SCRATCH_API int32_t es_get_stream_graph_pin_count(cudaStream_t s) {
    int dev = 0;
    if (!es_pin_cur_device(dev)) return 0;
    return es_get_stream_graph_pin_count_dev(dev, s);
}

ES_SCRATCH_API int32_t es_dev_active_captured_graphs(int dev) {
    if (dev < 0 || dev >= kEsMaxDevices) return 0;
    auto& reg = es_stream_cleanup_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    int32_t total = 0;
    for (int i = 0; i < EsStreamCleanupRegistry::kMaxPinEntries; ++i) {
        const EsStreamGraphPinEntry& pe = reg.pins[i];
        if (pe.valid && pe.dev == dev && pe.active_captured_graphs > 0) {
            total += pe.active_captured_graphs;
        }
    }
    return total;
}

ES_SCRATCH_API bool es_pin_stream_graph(cudaStream_t s) {
    int dev = 0;
    if (!es_pin_cur_device(dev)) return false;
    auto& reg = es_stream_cleanup_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    int free_idx = -1;
    for (int i = 0; i < EsStreamCleanupRegistry::kMaxPinEntries; ++i) {
        EsStreamGraphPinEntry& pe = reg.pins[i];
        if (pe.valid) {
            if (pe.dev == dev && pe.stream == s) {
                if (pe.active_captured_graphs == INT32_MAX) {
                    fprintf(stderr, "es_pin_stream_graph: refcount overflow on dev=%d stream=%p\n",
                            dev, (void*)s);
                    return false;
                }
                ++pe.active_captured_graphs;
                return true;
            }
        } else if (free_idx < 0) {
            free_idx = i;
        }
    }
    if (free_idx < 0) {
        fprintf(stderr, "es_pin_stream_graph: pin table full (max=%d) on dev=%d stream=%p\n",
                EsStreamCleanupRegistry::kMaxPinEntries, dev, (void*)s);
        return false;
    }
    reg.pins[free_idx] = {true, dev, s, 1};
    return true;
}

ES_SCRATCH_API void es_free_buf_on_dev(int dev, void* ptr) {
    if (!ptr || dev < 0 || dev >= kEsMaxDevices) return;
    int cur_dev = -1;
    bool switched = false;
    if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev != dev) {
        if (cudaSetDevice(dev) == cudaSuccess) {
            switched = true;
        } else {
            (void)cudaGetLastError();
            return;
        }
    }
    cudaError_t err = cudaFree(ptr);
    if (err != cudaSuccess) {
        fprintf(stderr, "es_free_buf_on_dev: cudaFree failed on dev=%d: %s\n",
                dev, cudaGetErrorString(err));
        (void)cudaGetLastError();
    }
    if (switched) {
        (void)cudaSetDevice(cur_dev);
    }
}

// Safely frees all retired buffers for `dev` once the caller guarantees `dev` is idle
// (e.g., after graph teardown or explicit stream/device synchronization).
ES_SCRATCH_API size_t es_drain_retired_bufs(
    EsRetiredBuf** retired, std::mutex& mu, int dev,
    bool drain_pinned, cudaStream_t unpin_stream, bool match_stream)
{
    if (retired == nullptr || dev < 0 || dev >= kEsMaxDevices) {
        return 0;
    }
    EsRetiredBuf* head = nullptr;
    EsRetiredBuf* keep = nullptr;
    {
        std::lock_guard<std::mutex> lock(mu);
        EsRetiredBuf* cur = retired[dev];
        while (cur != nullptr) {
            EsRetiredBuf* next = cur->next;
            if (es_retired_node_drainable(cur, drain_pinned, unpin_stream, match_stream)) {
                cur->next = head;
                head = cur;
            } else {
                cur->next = keep;
                keep = cur;
            }
            cur = next;
        }
        retired[dev] = keep;
    }
    size_t freed = 0;
    while (head != nullptr) {
        EsRetiredBuf* next = head->next;
        if (head->ptr != nullptr) {
            cudaError_t err = cudaFree(head->ptr);
            if (err != cudaSuccess) {
                fprintf(stderr, "es_drain_retired_bufs: cudaFree failed on dev=%d: %s\n",
                        dev, cudaGetErrorString(err));
                (void)cudaGetLastError();
            }
        }
        delete head;
        head = next;
        ++freed;
    }
    return freed;
}

// Device-wide safe reclaim for buffers owned by device-global caches that can be in
// flight on ANY stream/graph of `dev`. A single-stream sync is never sufficient:
// detach eligible retired nodes first (retaining pinned_by_graph nodes unless
// drain_pinned=true from explicit es_unpin_stream_graphs), synchronize the whole
// device, and only free the detached list if the device is confirmed idle. On sync
// failure the detached list is restored untouched with pinned flags preserved.
ES_SCRATCH_API size_t es_drain_retired_bufs_device_wide(
    EsRetiredBuf** retired, std::mutex& mu, int dev,
    bool drain_pinned, cudaStream_t unpin_stream, bool match_stream)
{
    if (retired == nullptr || dev < 0 || dev >= kEsMaxDevices) {
        return 0;
    }
    EsRetiredBuf* head = nullptr;
    EsRetiredBuf* keep = nullptr;
    {
        std::lock_guard<std::mutex> lock(mu);
        EsRetiredBuf* cur = retired[dev];
        while (cur != nullptr) {
            EsRetiredBuf* next = cur->next;
            if (es_retired_node_drainable(cur, drain_pinned, unpin_stream, match_stream)) {
                cur->next = head;
                head = cur;
            } else {
                cur->next = keep;
                keep = cur;
            }
            cur = next;
        }
        retired[dev] = keep;
    }
    if (head == nullptr) {
        return 0;
    }
    auto restore_list = [&]() {
        std::lock_guard<std::mutex> lock(mu);
        EsRetiredBuf* tail = head;
        while (tail->next != nullptr) tail = tail->next;
        tail->next = retired[dev];
        retired[dev] = head;
    };
    int cur_dev = -1;
    bool switched = false;
    cudaError_t dev_err = cudaGetDevice(&cur_dev);
    if (dev_err != cudaSuccess) {
        fprintf(stderr, "es_drain_retired_bufs_device_wide: cudaGetDevice failed for dev=%d: %s\n",
                dev, cudaGetErrorString(dev_err));
        (void)cudaGetLastError();
        restore_list();
        return 0;
    }
    if (cur_dev != dev) {
        cudaError_t set_err = cudaSetDevice(dev);
        if (set_err != cudaSuccess) {
            fprintf(stderr, "es_drain_retired_bufs_device_wide: cudaSetDevice(%d) failed: %s\n",
                    dev, cudaGetErrorString(set_err));
            (void)cudaGetLastError();
            restore_list();
            return 0;
        }
        switched = true;
    }
    cudaError_t sync_err = cudaDeviceSynchronize();
    if (sync_err != cudaSuccess) {
        fprintf(stderr, "es_drain_retired_bufs_device_wide: cudaDeviceSynchronize failed on dev=%d: %s\n",
                dev, cudaGetErrorString(sync_err));
        (void)cudaGetLastError();
        if (switched) {
            (void)cudaSetDevice(cur_dev);
        }
        restore_list();
        return 0;
    }
    size_t freed = 0;
    while (head != nullptr) {
        EsRetiredBuf* next = head->next;
        if (head->ptr != nullptr) {
            cudaError_t err = cudaFree(head->ptr);
            if (err != cudaSuccess) {
                fprintf(stderr, "es_drain_retired_bufs_device_wide: cudaFree failed on dev=%d: %s\n",
                        dev, cudaGetErrorString(err));
                (void)cudaGetLastError();
            }
        }
        delete head;
        head = next;
        ++freed;
    }
    if (switched) {
        (void)cudaSetDevice(cur_dev);
    }
    return freed;
}

ES_SCRATCH_API void es_release_stream_buf_pool(
    cudaStream_t s, int cur_dev, bool have_dev, const EsStreamBufPoolRef& pool)
{
    if (!pool.slots || !pool.retired || !pool.mu) return;
    struct PendingFree {
        int dev;
        void* ptr;
    };
    PendingFree to_free[kEsMaxDevices * kEsMaxStreams];
    int n_free = 0;
    bool drain_dev[kEsMaxDevices] = {};
    int32_t dev_active_graphs[kEsMaxDevices] = {};
    bool stream_explicit_pin[kEsMaxDevices] = {};
    for (int dev = 0; dev < kEsMaxDevices; ++dev) {
        if (s != nullptr && have_dev && dev != cur_dev) continue;
        dev_active_graphs[dev] = es_dev_active_captured_graphs(dev);
        stream_explicit_pin[dev] = (es_get_stream_graph_pin_count_dev(dev, s) > 0);
    }
    {
        std::lock_guard<std::mutex> lock(*pool.mu);
        for (int dev = 0; dev < kEsMaxDevices; ++dev) {
            if (s != nullptr && have_dev && dev != cur_dev) continue;
            bool any_active = false;
            bool any_pinned_left = false;
            bool released_pinned = false;
            bool touched = false;
            for (int i = 0; i < kEsMaxStreams; ++i) {
                EsStreamBufSlot& sl = pool.slots[dev][i];
                if (!sl.valid) continue;
                if (sl.stream == s) {
                    touched = true;
                    if (sl.pinned_by_graph) released_pinned = true;
                    if (!sl.is_symbol && sl.ptr != nullptr) {
                        if (sl.pinned_by_graph || dev_active_graphs[dev] > 0) {
                            pool.retired[dev] = new EsRetiredBuf{
                                sl.ptr, pool.retired[dev], sl.pinned_by_graph, sl.stream,
                                sl.pinned_by_graph && stream_explicit_pin[dev]};
                        } else if (n_free < kEsMaxDevices * kEsMaxStreams) {
                            to_free[n_free++] = {dev, sl.ptr};
                        }
                    }
                    sl = EsStreamBufSlot{};
                } else {
                    any_active = true;
                    if (sl.pinned_by_graph) any_pinned_left = true;
                }
            }
            if (touched && !any_active && !released_pinned && !any_pinned_left &&
                dev_active_graphs[dev] == 0 && pool.retired[dev] != nullptr) {
                drain_dev[dev] = true;
            }
        }
    }
    for (int i = 0; i < n_free; ++i) {
        es_free_buf_on_dev(to_free[i].dev, to_free[i].ptr);
    }
    for (int dev = 0; dev < kEsMaxDevices; ++dev) {
        if (drain_dev[dev]) {
            (void)es_drain_retired_bufs_device_wide(pool.retired, *pool.mu, dev);
        }
    }
}

ES_SCRATCH_API void es_run_stream_cleanups(cudaStream_t s) {
    int dev = -1;
    const bool have_dev = es_pin_cur_device(dev);
    auto& reg = es_stream_cleanup_registry();
    EsStreamBufPoolRef pool_snap[EsStreamCleanupRegistry::kMaxPools];
    EsStreamReleaseCb rel_snap[EsStreamCleanupRegistry::kMaxReleaseCbs];
    int n_pool = 0;
    int n_rel = 0;
    {
        std::lock_guard<std::mutex> lock(reg.mu);
        n_pool = reg.pool_count;
        for (int i = 0; i < n_pool; ++i) pool_snap[i] = reg.pools[i];
        n_rel = reg.release_cb_count;
        for (int i = 0; i < n_rel; ++i) rel_snap[i] = reg.release_cbs[i];
    }
    // Keep pin entry live while pools and release callbacks execute so
    // es_dev_active_captured_graphs(dev) stays > 0 and prevents premature free.
    for (int i = 0; i < n_pool; ++i) {
        es_release_stream_buf_pool(s, dev, have_dev, pool_snap[i]);
    }
    for (int i = 0; i < n_rel; ++i) {
        if (rel_snap[i]) rel_snap[i](have_dev ? dev : -1, s);
    }
    if (have_dev) {
        std::lock_guard<std::mutex> lock(reg.mu);
        for (int i = 0; i < EsStreamCleanupRegistry::kMaxPinEntries; ++i) {
            EsStreamGraphPinEntry& pe = reg.pins[i];
            if (pe.valid && pe.dev == dev && pe.stream == s) {
                if (pe.active_captured_graphs > 0) {
                    fprintf(stderr,
                            "es_run_stream_cleanups: WARN stream %p destroyed on dev=%d with active_captured_graphs=%d\n",
                            (void*)s, dev, pe.active_captured_graphs);
                }
                pe = EsStreamGraphPinEntry{};
            }
        }
    }
}

// Decrements the per-(device, stream) captured-graph refcount (clamped at 0,
// warning loudly on underflow). Clears pinned_by_graph flags across pools and
// registered module callbacks only when active_captured_graphs reaches 0, and
// drains retired pool buffers only when zero captured graphs remain on `dev`.
ES_SCRATCH_API bool es_unpin_stream_graphs(cudaStream_t s) {
    int dev = 0;
    if (!es_pin_cur_device(dev)) return false;
    auto& reg = es_stream_cleanup_registry();
    EsStreamBufPoolRef pool_snap[EsStreamCleanupRegistry::kMaxPools];
    EsStreamGraphUnpinCb cb_snap[EsStreamCleanupRegistry::kMaxUnpinCbs];
    int n_pool = 0;
    int n_cb = 0;
    bool any_dev_pinned = false;
    {
        std::lock_guard<std::mutex> lock(reg.mu);
        int match = -1;
        for (int i = 0; i < EsStreamCleanupRegistry::kMaxPinEntries; ++i) {
            const EsStreamGraphPinEntry& pe = reg.pins[i];
            if (pe.valid && pe.dev == dev && pe.stream == s) {
                match = i;
                break;
            }
        }
        if (match < 0 || reg.pins[match].active_captured_graphs <= 0) {
            const int cur = (match >= 0) ? reg.pins[match].active_captured_graphs : 0;
            if (match >= 0) reg.pins[match] = EsStreamGraphPinEntry{};
            fprintf(stderr,
                    "es_unpin_stream_graphs: WARNING underflow attempted for dev=%d stream=%p (active=%d); clamped to 0\n",
                    dev, (void*)s, cur);
            return false;
        }
        --reg.pins[match].active_captured_graphs;
        if (reg.pins[match].active_captured_graphs > 0) {
            return true;
        }
        reg.pins[match] = EsStreamGraphPinEntry{};
        for (int i = 0; i < EsStreamCleanupRegistry::kMaxPinEntries; ++i) {
            const EsStreamGraphPinEntry& pe = reg.pins[i];
            if (pe.valid && pe.dev == dev && pe.active_captured_graphs > 0) {
                any_dev_pinned = true;
                break;
            }
        }
        n_pool = reg.pool_count;
        for (int i = 0; i < n_pool; ++i) pool_snap[i] = reg.pools[i];
        n_cb = reg.unpin_cb_count;
        for (int i = 0; i < n_cb; ++i) cb_snap[i] = reg.unpin_cbs[i];
    }
    const bool allow_drain = !any_dev_pinned && !es_is_stream_capturing(s);
    for (int p = 0; p < n_pool; ++p) {
        const EsStreamBufPoolRef& pool = pool_snap[p];
        if (!pool.slots || !pool.mu) continue;
        bool should_drain = false;
        {
            std::lock_guard<std::mutex> lock(*pool.mu);
            for (int i = 0; i < kEsMaxStreams; ++i) {
                EsStreamBufSlot& sl = pool.slots[dev][i];
                if (sl.valid && sl.stream == s && sl.pinned_by_graph) {
                    sl.pinned_by_graph = false;
                }
            }
            if (allow_drain && pool.retired != nullptr && pool.retired[dev] != nullptr) {
                should_drain = true;
            }
        }
        if (should_drain) {
            (void)es_drain_retired_bufs_device_wide(pool.retired, *pool.mu, dev, true, s, true);
        }
    }
    for (int i = 0; i < n_cb; ++i) {
        if (cb_snap[i]) cb_snap[i](dev, s);
    }
    return true;
}

}  // namespace es_internal
