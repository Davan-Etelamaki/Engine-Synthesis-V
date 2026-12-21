#pragma once
// Per-(device, stream) scratch and barrier buffer slots (CUDA-graph safe, zero cross-stream aliasing).
#include <cuda_runtime.h>
#include <mutex>
#include <stddef.h>
#include <stdint.h>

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
        void* new_ptr = nullptr;
        if (cudaMalloc(&new_ptr, need_elems * sizeof(T)) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        if (zero_on_alloc) {
            if (cudaMemset(new_ptr, 0, need_elems * sizeof(T)) != cudaSuccess) {
                (void)cudaGetLastError();
                (void)cudaFree(new_ptr);
                return nullptr;
            }
        }
        if (sl.ptr != nullptr && !sl.is_symbol) {
            if (cudaDeviceSynchronize() != cudaSuccess) {
                (void)cudaGetLastError();
                (void)cudaFree(new_ptr);
                return nullptr;
            }
            if (sl.pinned_by_graph) {
                retired[dev] = new EsRetiredBuf{sl.ptr, retired[dev]};
            } else {
                (void)cudaFree(sl.ptr);
            }
        }
        sl.ptr = new_ptr;
        sl.cap = need_elems;
        sl.is_symbol = false;
        sl.pinned_by_graph = false;
        return static_cast<T*>(sl.ptr);
    }

    if (free_idx < 0) return nullptr;
    EsStreamBufSlot& sl = slots[dev][free_idx];
    if (!sym_taken && sym_base != nullptr && sym_elems >= need_elems) {
        sl.valid = true;
        sl.is_symbol = true;
        sl.pinned_by_graph = capturing;
        sl.stream = stream;
        sl.ptr = sym_base;
        sl.cap = sym_elems;
        return static_cast<T*>(sl.ptr);
    }
    if (capturing) return nullptr;
    void* new_ptr = nullptr;
    if (cudaMalloc(&new_ptr, need_elems * sizeof(T)) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    if (zero_on_alloc) {
        if (cudaMemset(new_ptr, 0, need_elems * sizeof(T)) != cudaSuccess) {
            (void)cudaGetLastError();
            (void)cudaFree(new_ptr);
            return nullptr;
        }
    }
    sl.valid = true;
    sl.is_symbol = false;
    sl.pinned_by_graph = false;
    sl.stream = stream;
    sl.ptr = new_ptr;
    sl.cap = need_elems;
    return static_cast<T*>(sl.ptr);
}

}  // namespace es_internal
