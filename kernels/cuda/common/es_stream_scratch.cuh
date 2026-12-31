#pragma once
// Per-(device, stream) scratch and barrier buffer slots (CUDA-graph safe, zero cross-stream aliasing).
#include <cuda_runtime.h>
#include <mutex>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifndef ES_SCRATCH_API
#if defined(__GNUC__) || defined(__clang__)
#define ES_SCRATCH_API __attribute__((visibility("default")))
#else
#define ES_SCRATCH_API
#endif
#endif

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

struct EsStreamBufSlot {
    bool valid = false;
    bool is_symbol = false;
    bool pinned_by_graph = false;
    cudaStream_t stream = nullptr;
    void* ptr = nullptr;
    size_t cap = 0;
};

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

ES_SCRATCH_API bool es_retired_node_drainable(
    const EsRetiredBuf* node, bool drain_pinned, cudaStream_t unpin_stream, bool match_stream);

ES_SCRATCH_API bool es_stream_capture_query(cudaStream_t s, bool* out_capturing);
ES_SCRATCH_API bool es_is_stream_capturing(cudaStream_t s);
ES_SCRATCH_API EsStreamCleanupRegistry& es_stream_cleanup_registry();

ES_SCRATCH_API void es_register_stream_buf_pool(
    EsStreamBufSlot slots[kEsMaxDevices][kEsMaxStreams],
    EsRetiredBuf* retired[kEsMaxDevices],
    std::mutex* mu);
ES_SCRATCH_API bool es_register_stream_graph_unpin_cb(EsStreamGraphUnpinCb cb);
ES_SCRATCH_API bool es_register_stream_release_cb(EsStreamReleaseCb cb);

ES_SCRATCH_API bool es_pin_cur_device(int& out_dev);
ES_SCRATCH_API int32_t es_get_stream_graph_pin_count_dev(int dev, cudaStream_t s);
ES_SCRATCH_API int32_t es_get_stream_graph_pin_count(cudaStream_t s);
ES_SCRATCH_API int32_t es_dev_active_captured_graphs(int dev);
ES_SCRATCH_API bool es_pin_stream_graph(cudaStream_t s);

ES_SCRATCH_API void es_free_buf_on_dev(int dev, void* ptr);
ES_SCRATCH_API size_t es_drain_retired_bufs(
    EsRetiredBuf** retired, std::mutex& mu, int dev,
    bool drain_pinned = false, cudaStream_t unpin_stream = nullptr, bool match_stream = false);
ES_SCRATCH_API size_t es_drain_retired_bufs_device_wide(
    EsRetiredBuf** retired, std::mutex& mu, int dev,
    bool drain_pinned = false, cudaStream_t unpin_stream = nullptr, bool match_stream = false);
ES_SCRATCH_API void es_release_stream_buf_pool(
    cudaStream_t s, int cur_dev, bool have_dev, const EsStreamBufPoolRef& pool);
ES_SCRATCH_API void es_run_stream_cleanups(cudaStream_t s);
ES_SCRATCH_API bool es_unpin_stream_graphs(cudaStream_t s);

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
