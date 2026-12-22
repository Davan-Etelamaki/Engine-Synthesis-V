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
                return static_cast<T*>(sl.ptr);
            }
            if (capturing) return nullptr;
        }
    }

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
        err = cudaMemset(new_ptr, 0, bytes);
        if (err != cudaSuccess) {
            fprintf(stderr, "es_get_stream_buf_slot: cudaMemset(%zu) failed on dev=%d: %s\n",
                    bytes, dev, cudaGetErrorString(err));
            (void)cudaGetLastError();
            (void)cudaFree(new_ptr);
            return nullptr;
        }
    }

    void* result_ptr = nullptr;
    void* unused_new_ptr = nullptr;
    void* old_ptr_to_sync_free = nullptr;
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
                if (sl.ptr != nullptr && !sl.is_symbol) {
                    if (sl.pinned_by_graph) {
                        retired[dev] = new EsRetiredBuf{sl.ptr, retired[dev]};
                    } else {
                        old_ptr_to_sync_free = sl.ptr;
                    }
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
    if (old_ptr_to_sync_free != nullptr) {
        cudaError_t sync_err = cudaDeviceSynchronize();
        if (sync_err != cudaSuccess) {
            fprintf(stderr,
                    "es_get_stream_buf_slot: cudaDeviceSynchronize failed on dev=%d (%s); "
                    "retiring old buffer for deferred reclaim via es_drain_retired_bufs\n",
                    dev, cudaGetErrorString(sync_err));
            (void)cudaGetLastError();
            std::lock_guard<std::mutex> lock(mu);
            retired[dev] = new EsRetiredBuf{old_ptr_to_sync_free, retired[dev]};
        } else {
            cudaError_t free_err = cudaFree(old_ptr_to_sync_free);
            if (free_err != cudaSuccess) {
                fprintf(stderr, "es_get_stream_buf_slot: cudaFree(old) failed on dev=%d: %s\n",
                        dev, cudaGetErrorString(free_err));
                (void)cudaGetLastError();
            }
        }
    }
    return static_cast<T*>(result_ptr);
}

}  // namespace es_internal
