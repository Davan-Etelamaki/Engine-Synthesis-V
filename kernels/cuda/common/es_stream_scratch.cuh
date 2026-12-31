#pragma once
// Per-(device, stream) scratch and barrier buffer slots (CUDA-graph safe, zero cross-stream aliasing).
#include <cuda_runtime.h>
#include <mutex>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

namespace es_internal {

inline constexpr int kEsMaxDevices = 16;
inline constexpr int kEsMaxStreams = 32;

struct EsRetiredBuf {
    void* ptr = nullptr;
    EsRetiredBuf* next = nullptr;
    bool pinned_by_graph = false;
    cudaStream_t owner_stream = nullptr;
    bool tracked_pin = false;
};

inline bool es_retired_node_drainable(
    const EsRetiredBuf* node, bool drain_pinned, cudaStream_t unpin_stream, bool match_stream)
{
    if (!node->pinned_by_graph) return true;
    if (!drain_pinned) return false;
    if (!match_stream) return true;
    return node->tracked_pin || (node->owner_stream == unpin_stream);
}

struct EsStreamBufSlot {
    bool valid = false;
    bool is_symbol = false;
    bool pinned_by_graph = false;
    cudaStream_t stream = nullptr;
    void* ptr = nullptr;
    size_t cap = 0;
};

inline bool es_stream_capture_query(cudaStream_t s, bool* out_capturing) {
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

inline bool es_is_stream_capturing(cudaStream_t s) {
    bool cap = false;
    if (!es_stream_capture_query(s, &cap)) return true;
    return cap;
}

struct EsStreamBufPoolRef {
    EsStreamBufSlot (*slots)[kEsMaxStreams] = nullptr;
    EsRetiredBuf** retired = nullptr;
    std::mutex* mu = nullptr;
};

using EsStreamGraphUnpinCb = void (*)(int dev, cudaStream_t s);
using EsStreamReleaseCb = void (*)(int dev, cudaStream_t s);

struct EsStreamGraphPinEntry {
    bool valid = false;
    int dev = 0;
    cudaStream_t stream = nullptr;
    int32_t active_captured_graphs = 0;
};

struct EsStreamCleanupRegistry {
    static constexpr int kMaxPools = 256;
    static constexpr int kMaxUnpinCbs = 64;
    static constexpr int kMaxReleaseCbs = 64;
    static constexpr int kMaxPinEntries = kEsMaxDevices * kEsMaxStreams;
    std::mutex mu;
    EsStreamBufPoolRef pools[kMaxPools];
    int pool_count = 0;
    EsStreamGraphUnpinCb unpin_cbs[kMaxUnpinCbs] = {};
    int unpin_cb_count = 0;
    EsStreamReleaseCb release_cbs[kMaxReleaseCbs] = {};
    int release_cb_count = 0;
    EsStreamGraphPinEntry pins[kMaxPinEntries] = {};
};

inline EsStreamCleanupRegistry& es_stream_cleanup_registry() {
    static EsStreamCleanupRegistry* reg = new EsStreamCleanupRegistry();
    return *reg;
}

inline void es_register_stream_buf_pool(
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

inline bool es_register_stream_graph_unpin_cb(EsStreamGraphUnpinCb cb) {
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

inline bool es_register_stream_release_cb(EsStreamReleaseCb cb) {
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

inline bool es_pin_cur_device(int& out_dev) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kEsMaxDevices) {
        (void)cudaGetLastError();
        return false;
    }
    out_dev = dev;
    return true;
}

inline int32_t es_get_stream_graph_pin_count_dev(int dev, cudaStream_t s) {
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

inline int32_t es_get_stream_graph_pin_count(cudaStream_t s) {
    int dev = 0;
    if (!es_pin_cur_device(dev)) return 0;
    return es_get_stream_graph_pin_count_dev(dev, s);
}

inline int32_t es_dev_active_captured_graphs(int dev) {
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

inline bool es_pin_stream_graph(cudaStream_t s) {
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

inline void es_free_buf_on_dev(int dev, void* ptr) {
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
inline size_t es_drain_retired_bufs(
    EsRetiredBuf** retired, std::mutex& mu, int dev,
    bool drain_pinned = false, cudaStream_t unpin_stream = nullptr, bool match_stream = false)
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
inline size_t es_drain_retired_bufs_device_wide(
    EsRetiredBuf** retired, std::mutex& mu, int dev,
    bool drain_pinned = false, cudaStream_t unpin_stream = nullptr, bool match_stream = false)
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

inline void es_release_stream_buf_pool(cudaStream_t s, int cur_dev, bool have_dev, const EsStreamBufPoolRef& pool) {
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

inline void es_run_stream_cleanups(cudaStream_t s) {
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
inline bool es_unpin_stream_graphs(cudaStream_t s) {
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

template <typename T>
inline T* es_get_stream_buf_slot(
    EsStreamBufSlot slots[kEsMaxDevices][kEsMaxStreams],
    EsRetiredBuf* retired[kEsMaxDevices],
    std::mutex& mu,
    void* sym_base,
    size_t sym_elems,
    size_t need_elems,
    bool zero_on_alloc,
    cudaStream_t stream)
{
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kEsMaxDevices) {
        (void)cudaGetLastError();
        return nullptr;
    }
    if (need_elems == 0 || need_elems > SIZE_MAX / sizeof(T)) {
        return nullptr;
    }
    bool capturing = false;
    if (!es_stream_capture_query(stream, &capturing)) {
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(mu);
        int match = -1;
        int free_idx = -1;
        bool sym_taken = false;
        for (int i = 0; i < kEsMaxStreams; ++i) {
            if (slots[dev][i].valid) {
                if (slots[dev][i].is_symbol) sym_taken = true;
                if (slots[dev][i].stream == stream) {
                    match = i;
                }
            } else if (free_idx < 0) {
                free_idx = i;
            }
        }
        if (match >= 0) {
            EsStreamBufSlot& sl = slots[dev][match];
            if (sl.cap >= need_elems && sl.ptr != nullptr) {
                if (capturing) sl.pinned_by_graph = true;
                return static_cast<T*>(sl.ptr);
            }
            if (capturing) return nullptr;
        } else {
            if (free_idx < 0) return nullptr;
            if (!sym_taken && sym_base != nullptr && sym_elems >= need_elems) {
                EsStreamBufSlot& sl = slots[dev][free_idx];
                sl.valid = true;
                sl.is_symbol = true;
                sl.pinned_by_graph = capturing;
                sl.stream = stream;
                sl.ptr = sym_base;
                sl.cap = sym_elems;
                es_register_stream_buf_pool(slots, retired, &mu);
                return static_cast<T*>(sl.ptr);
            }
            if (capturing) return nullptr;
        }
    }

    es_register_stream_buf_pool(slots, retired, &mu);

    // Allocate outside the mutex so concurrent streams are not blocked.
    void* new_ptr = nullptr;
    const size_t bytes = need_elems * sizeof(T);
    cudaError_t err = cudaMalloc(&new_ptr, bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "es_get_stream_buf_slot: cudaMalloc(%zu) failed on dev=%d: %s\n",
                bytes, dev, cudaGetErrorString(err));
        (void)cudaGetLastError();
        return nullptr;
    }

    // Defer stream-ordered zero-init until winning the slot under mu so losing
    // allocations are never touched on `stream` before cudaFree(new_ptr),
    // and concurrent callers cannot observe a published slot before zero-init is queued.
    bool capture_aborted = false;
    bool defer_free = false;
    void* result_ptr = nullptr;
    int target_idx = -1;
    bool replacing_match = false;
    // Query explicit pin status before taking mu to preserve lock order (reg.mu before pool.mu).
    const bool stream_explicit_pin = (es_get_stream_graph_pin_count_dev(dev, stream) > 0);
    std::unique_lock<std::mutex> lock(mu);
    int match = -1;
    int free_idx = -1;
    bool sym_taken = false;
    for (int i = 0; i < kEsMaxStreams; ++i) {
        if (slots[dev][i].valid) {
            if (slots[dev][i].is_symbol) sym_taken = true;
            if (slots[dev][i].stream == stream) {
                match = i;
            }
        } else if (free_idx < 0) {
            free_idx = i;
        }
    }
    if (match >= 0) {
        EsStreamBufSlot& sl = slots[dev][match];
        bool capturing_now = false;
        const bool cap_ok = es_stream_capture_query(stream, &capturing_now);
        if (!cap_ok || capturing_now) defer_free = true;
        if (sl.cap >= need_elems && sl.ptr != nullptr) {
            if (cap_ok) {
                if (capturing_now) sl.pinned_by_graph = true;
                result_ptr = sl.ptr;
            }
        } else if (!cap_ok || capturing_now) {
            capture_aborted = true;
        } else {
            target_idx = match;
            replacing_match = true;
        }
    } else if (free_idx >= 0) {
        EsStreamBufSlot& sl = slots[dev][free_idx];
        bool capturing_now = false;
        const bool cap_ok = es_stream_capture_query(stream, &capturing_now);
        if (!cap_ok || capturing_now) defer_free = true;
        if (!sym_taken && sym_base != nullptr && sym_elems >= need_elems) {
            if (cap_ok) {
                sl.valid = true;
                sl.is_symbol = true;
                sl.pinned_by_graph = capturing_now;
                sl.stream = stream;
                sl.ptr = sym_base;
                sl.cap = sym_elems;
                result_ptr = sl.ptr;
            }
        } else if (!cap_ok || capturing_now) {
            capture_aborted = true;
        } else {
            target_idx = free_idx;
            replacing_match = false;
        }
    }

    if (target_idx < 0) {
        const bool must_defer = defer_free || es_is_stream_capturing(stream);
        if (must_defer) {
            retired[dev] = new EsRetiredBuf{new_ptr, retired[dev]};
            lock.unlock();
            if (capture_aborted) {
                fprintf(stderr, "es_get_stream_buf_slot: stream entered capture before zero-init on dev=%d\n",
                        dev);
            }
            return static_cast<T*>(result_ptr);
        }
        lock.unlock();
        cudaError_t free_err = cudaFree(new_ptr);
        if (free_err != cudaSuccess) {
            fprintf(stderr, "es_get_stream_buf_slot: cudaFree(unused) failed on dev=%d: %s\n",
                    dev, cudaGetErrorString(free_err));
            (void)cudaGetLastError();
        }
        return static_cast<T*>(result_ptr);
    }

    if (zero_on_alloc) {
        // Use stream-ordered memset on `stream` (never legacy-stream cudaMemset,
        // which can race against cudaStreamNonBlocking kernels and poison barrier counters).
        cudaError_t memset_err = cudaMemsetAsync(new_ptr, 0, bytes, stream);
        if (memset_err != cudaSuccess) {
            lock.unlock();
            fprintf(stderr, "es_get_stream_buf_slot: cudaMemsetAsync(%zu) failed on dev=%d: %s\n",
                    bytes, dev, cudaGetErrorString(memset_err));
            (void)cudaGetLastError();
            bool freed = false;
            if (!es_is_stream_capturing(stream) && cudaStreamSynchronize(stream) == cudaSuccess) {
                cudaError_t free_err = cudaFree(new_ptr);
                if (free_err == cudaSuccess) {
                    freed = true;
                } else {
                    fprintf(stderr, "es_get_stream_buf_slot: cudaFree(unused) failed on dev=%d: %s\n",
                            dev, cudaGetErrorString(free_err));
                }
            }
            if (!freed) {
                std::lock_guard<std::mutex> rlock(mu);
                retired[dev] = new EsRetiredBuf{new_ptr, retired[dev]};
            }
            (void)cudaGetLastError();
            return nullptr;
        }
    }

    EsStreamBufSlot& sl = slots[dev][target_idx];
    if (replacing_match) {
        // Always retire replaced non-symbol buffers under mu so another thread
        // holding the previous pointer on the same stream cannot hit a UAF.
        if (sl.ptr != nullptr && !sl.is_symbol) {
            retired[dev] = new EsRetiredBuf{
                sl.ptr, retired[dev], sl.pinned_by_graph, sl.stream,
                sl.pinned_by_graph && stream_explicit_pin};
        }
    } else {
        sl.valid = true;
        sl.stream = stream;
    }
    sl.ptr = new_ptr;
    sl.cap = need_elems;
    sl.is_symbol = false;
    sl.pinned_by_graph = false;
    return static_cast<T*>(sl.ptr);
}

}  // namespace es_internal
