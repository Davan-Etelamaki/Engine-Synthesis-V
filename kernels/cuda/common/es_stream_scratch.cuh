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
};

struct EsStreamBufSlot {
    bool valid = false;
    bool is_symbol = false;
    bool pinned_by_graph = false;
    cudaStream_t stream = nullptr;
    void* ptr = nullptr;
    size_t cap = 0;
};

inline bool es_is_stream_capturing(cudaStream_t s) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return (cudaStreamIsCapturing(s, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone);
}

using EsStreamCleanupFn = void (*)(cudaStream_t s, void* ctx);

struct EsStreamCleanupEntry {
    EsStreamCleanupFn fn = nullptr;
    void* ctx = nullptr;
};

struct EsStreamBufPoolRef {
    EsStreamBufSlot (*slots)[kEsMaxStreams] = nullptr;
    EsRetiredBuf** retired = nullptr;
    std::mutex* mu = nullptr;
};

struct EsStreamCleanupRegistry {
    static constexpr int kMaxCleanups = 256;
    static constexpr int kMaxPools = 256;
    std::mutex mu;
    EsStreamCleanupEntry entries[kMaxCleanups];
    int count = 0;
    EsStreamBufPoolRef pools[kMaxPools];
    int pool_count = 0;
};

inline EsStreamCleanupRegistry& es_stream_cleanup_registry() {
    static EsStreamCleanupRegistry* reg = new EsStreamCleanupRegistry();
    return *reg;
}

inline void es_register_stream_cleanup(EsStreamCleanupFn fn, void* ctx) {
    if (!fn) return;
    auto& reg = es_stream_cleanup_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    for (int i = 0; i < reg.count; ++i) {
        if (reg.entries[i].fn == fn && reg.entries[i].ctx == ctx) {
            return;
        }
    }
    if (reg.count < EsStreamCleanupRegistry::kMaxCleanups) {
        reg.entries[reg.count++] = {fn, ctx};
    }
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
    }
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
inline size_t es_drain_retired_bufs(EsRetiredBuf** retired, std::mutex& mu, int dev) {
    if (retired == nullptr || dev < 0 || dev >= kEsMaxDevices) {
        return 0;
    }
    EsRetiredBuf* head = nullptr;
    {
        std::lock_guard<std::mutex> lock(mu);
        head = retired[dev];
        retired[dev] = nullptr;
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
// detach the retired list first (so buffers retired afterwards stay queued), then
// synchronize the whole device, and only free the detached list if the device is
// confirmed idle. On sync failure the list is restored untouched -- live buffers are
// never freed.
inline size_t es_drain_retired_bufs_device_wide(EsRetiredBuf** retired, std::mutex& mu, int dev) {
    if (retired == nullptr || dev < 0 || dev >= kEsMaxDevices) {
        return 0;
    }
    EsRetiredBuf* head = nullptr;
    {
        std::lock_guard<std::mutex> lock(mu);
        head = retired[dev];
        retired[dev] = nullptr;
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

inline void es_release_stream_buf_pool(cudaStream_t s, const EsStreamBufPoolRef& pool) {
    if (!pool.slots || !pool.retired || !pool.mu) return;
    struct PendingFree {
        int dev;
        void* ptr;
    };
    PendingFree to_free[kEsMaxDevices * kEsMaxStreams];
    int n_free = 0;
    bool drain_dev[kEsMaxDevices] = {};
    {
        std::lock_guard<std::mutex> lock(*pool.mu);
        for (int dev = 0; dev < kEsMaxDevices; ++dev) {
            bool any_active = false;
            bool touched = false;
            for (int i = 0; i < kEsMaxStreams; ++i) {
                EsStreamBufSlot& sl = pool.slots[dev][i];
                if (!sl.valid) continue;
                if (sl.stream == s) {
                    touched = true;
                    if (!sl.is_symbol && sl.ptr != nullptr) {
                        if (sl.pinned_by_graph) {
                            pool.retired[dev] = new EsRetiredBuf{sl.ptr, pool.retired[dev]};
                        } else if (n_free < kEsMaxDevices * kEsMaxStreams) {
                            to_free[n_free++] = {dev, sl.ptr};
                        }
                    }
                    sl = EsStreamBufSlot{};
                } else {
                    any_active = true;
                }
            }
            if (touched && !any_active && pool.retired[dev] != nullptr) {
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
    auto& reg = es_stream_cleanup_registry();
    EsStreamCleanupEntry fn_snap[EsStreamCleanupRegistry::kMaxCleanups];
    EsStreamBufPoolRef pool_snap[EsStreamCleanupRegistry::kMaxPools];
    int n_fn = 0;
    int n_pool = 0;
    {
        std::lock_guard<std::mutex> lock(reg.mu);
        n_fn = reg.count;
        for (int i = 0; i < n_fn; ++i) fn_snap[i] = reg.entries[i];
        n_pool = reg.pool_count;
        for (int i = 0; i < n_pool; ++i) pool_snap[i] = reg.pools[i];
    }
    for (int i = 0; i < n_fn; ++i) {
        if (fn_snap[i].fn) fn_snap[i].fn(s, fn_snap[i].ctx);
    }
    for (int i = 0; i < n_pool; ++i) {
        es_release_stream_buf_pool(s, pool_snap[i]);
    }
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
    const bool capturing = es_is_stream_capturing(stream);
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

    // Allocate and optionally zero outside the mutex so concurrent streams are not blocked.
    void* new_ptr = nullptr;
    const size_t bytes = need_elems * sizeof(T);
    cudaError_t err = cudaMalloc(&new_ptr, bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "es_get_stream_buf_slot: cudaMalloc(%zu) failed on dev=%d: %s\n",
                bytes, dev, cudaGetErrorString(err));
        (void)cudaGetLastError();
        return nullptr;
    }
    if (zero_on_alloc) {
        // Use stream-ordered memset on `stream` (never legacy-stream cudaMemset,
        // which can race against cudaStreamNonBlocking kernels and poison barrier counters).
        err = cudaMemsetAsync(new_ptr, 0, bytes, stream);
        if (err != cudaSuccess) {
            fprintf(stderr, "es_get_stream_buf_slot: cudaMemsetAsync(%zu) failed on dev=%d: %s\n",
                    bytes, dev, cudaGetErrorString(err));
            (void)cudaGetLastError();
            (void)cudaFree(new_ptr);
            return nullptr;
        }
    }

    void* result_ptr = nullptr;
    void* unused_new_ptr = nullptr;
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
                result_ptr = sl.ptr;
                unused_new_ptr = new_ptr;
            } else {
                // Always retire replaced non-symbol buffers under mu so another thread
                // holding the previous pointer on the same stream cannot hit a UAF.
                if (sl.ptr != nullptr && !sl.is_symbol) {
                    retired[dev] = new EsRetiredBuf{sl.ptr, retired[dev]};
                }
                sl.ptr = new_ptr;
                sl.cap = need_elems;
                sl.is_symbol = false;
                sl.pinned_by_graph = false;
                result_ptr = sl.ptr;
            }
        } else if (free_idx >= 0) {
            EsStreamBufSlot& sl = slots[dev][free_idx];
            if (!sym_taken && sym_base != nullptr && sym_elems >= need_elems) {
                sl.valid = true;
                sl.is_symbol = true;
                sl.pinned_by_graph = capturing;
                sl.stream = stream;
                sl.ptr = sym_base;
                sl.cap = sym_elems;
                result_ptr = sl.ptr;
                unused_new_ptr = new_ptr;
            } else {
                sl.valid = true;
                sl.is_symbol = false;
                sl.pinned_by_graph = false;
                sl.stream = stream;
                sl.ptr = new_ptr;
                sl.cap = need_elems;
                result_ptr = sl.ptr;
            }
        } else {
            unused_new_ptr = new_ptr;
        }
    }

    if (unused_new_ptr != nullptr) {
        cudaError_t free_err = cudaFree(unused_new_ptr);
        if (free_err != cudaSuccess) {
            fprintf(stderr, "es_get_stream_buf_slot: cudaFree(unused) failed on dev=%d: %s\n",
                    dev, cudaGetErrorString(free_err));
            (void)cudaGetLastError();
        }
    }
    return static_cast<T*>(result_ptr);
}

}  // namespace es_internal
