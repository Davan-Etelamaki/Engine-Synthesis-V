#pragma once
// Stream cleanup, graph-pin/retire lifecycle, and overflow-checked allocation
// helpers for MoeRuntimeWorkspace and MoeDetScratchTable.
#include "common/es_stream_scratch.cuh"
#include <cstdint>
#include <cstdio>
#include <mutex>

namespace es_internal {

inline bool moe_checked_mul_sz(size_t a, size_t b, size_t* out) {
    if (a != 0 && b > SIZE_MAX / a) {
        if (out) *out = 0;
        return false;
    }
    if (out) *out = a * b;
    return true;
}

inline void moe_retire_or_free_ptr(
    void* p,
    int dev,
    EsRetiredBuf** retired_head,
    bool must_retire)
{
    if (!p) return;
    if (must_retire && retired_head != nullptr) {
        *retired_head = new EsRetiredBuf{p, *retired_head};
    } else {
        es_free_buf_on_dev(dev, p);
    }
}

inline constexpr int kMoeDetMaxDevices = 16;
inline constexpr int kMoeDetMaxStreams = 32;

struct MoeDetStreamSlot {
    bool valid = false;
    bool pinned_by_graph = false;
    cudaStream_t stream = nullptr;
    float* ptr = nullptr;
    size_t cap_floats = 0;
};

struct MoeDetScratchTable {
    std::mutex mu;
    MoeDetStreamSlot slots[kMoeDetMaxDevices][kMoeDetMaxStreams];
    EsRetiredBuf* retired[kMoeDetMaxDevices] = {};
};

inline MoeDetScratchTable& moe_det_scratch_table() {
    static MoeDetScratchTable tbl;
    return tbl;
}

inline void moe_det_on_unpin(int dev, cudaStream_t s) {
    if (dev < 0 || dev >= kMoeDetMaxDevices) return;
    MoeDetScratchTable& tbl = moe_det_scratch_table();
    bool should_drain = false;
    {
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int i = 0; i < kMoeDetMaxStreams; ++i) {
            if (tbl.slots[dev][i].valid && tbl.slots[dev][i].stream == s) {
                tbl.slots[dev][i].pinned_by_graph = false;
            }
        }
        should_drain = (tbl.retired[dev] != nullptr);
    }
    if (should_drain && es_dev_active_captured_graphs(dev) == 0) {
        (void)es_drain_retired_bufs_device_wide(tbl.retired, tbl.mu, dev);
    }
}

inline void moe_det_on_release(int cur_dev, cudaStream_t s) {
    MoeDetScratchTable& tbl = moe_det_scratch_table();
    void* to_free[kMoeDetMaxDevices * kMoeDetMaxStreams];
    int free_dev[kMoeDetMaxDevices * kMoeDetMaxStreams];
    int n_free = 0;
    bool drain_dev[kMoeDetMaxDevices] = {};
    int32_t active[kMoeDetMaxDevices] = {};
    for (int dev = 0; dev < kMoeDetMaxDevices; ++dev) {
        if (s != nullptr && cur_dev >= 0 && dev != cur_dev) continue;
        active[dev] = es_dev_active_captured_graphs(dev);
    }
    {
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int dev = 0; dev < kMoeDetMaxDevices; ++dev) {
            if (s != nullptr && cur_dev >= 0 && dev != cur_dev) continue;
            bool touched = false;
            bool released_pinned = false;
            bool any_pinned_left = false;
            for (int i = 0; i < kMoeDetMaxStreams; ++i) {
                MoeDetStreamSlot& sl = tbl.slots[dev][i];
                if (!sl.valid) continue;
                if (sl.stream != s) {
                    if (sl.pinned_by_graph) any_pinned_left = true;
                    continue;
                }
                touched = true;
                if (sl.pinned_by_graph) released_pinned = true;
                if (sl.ptr != nullptr) {
                    if (sl.pinned_by_graph || active[dev] > 0) {
                        tbl.retired[dev] = new EsRetiredBuf{sl.ptr, tbl.retired[dev]};
                    } else if (n_free < kMoeDetMaxDevices * kMoeDetMaxStreams) {
                        free_dev[n_free] = dev;
                        to_free[n_free] = sl.ptr;
                        ++n_free;
                    }
                }
                sl = MoeDetStreamSlot{};
            }
            if (touched && !released_pinned && !any_pinned_left &&
                active[dev] == 0 && tbl.retired[dev] != nullptr) {
                drain_dev[dev] = true;
            }
        }
    }
    for (int i = 0; i < n_free; ++i) {
        es_free_buf_on_dev(free_dev[i], to_free[i]);
    }
    for (int dev = 0; dev < kMoeDetMaxDevices; ++dev) {
        if (drain_dev[dev]) {
            (void)es_drain_retired_bufs_device_wide(tbl.retired, tbl.mu, dev);
        }
    }
}

inline void register_moe_det_scratch_callbacks() {
    es_register_stream_graph_unpin_cb(&moe_det_on_unpin);
    es_register_stream_release_cb(&moe_det_on_release);
}

inline bool moe_det_scratch_slot_present(cudaStream_t stream) {
    int dev = 0;
    if (!es_pin_cur_device(dev) || dev >= kMoeDetMaxDevices) return false;
    MoeDetScratchTable& tbl = moe_det_scratch_table();
    std::lock_guard<std::mutex> lock(tbl.mu);
    for (int i = 0; i < kMoeDetMaxStreams; ++i) {
        if (tbl.slots[dev][i].valid && tbl.slots[dev][i].stream == stream) return true;
    }
    return false;
}

inline float* get_moe_det_scratch(size_t need_floats, cudaStream_t stream) {
    if (need_floats == 0) return nullptr;
    const size_t alloc_floats = need_floats < 131072u ? 131072u : need_floats;
    size_t alloc_bytes = 0;
    if (!moe_checked_mul_sz(alloc_floats, sizeof(float), &alloc_bytes)) return nullptr;
    int dev = 0;
    if (!es_pin_cur_device(dev) || dev >= kMoeDetMaxDevices) return nullptr;
    bool is_capturing = false;
    if (!es_stream_capture_query(stream, &is_capturing)) return nullptr;
    register_moe_det_scratch_callbacks();
    MoeDetScratchTable& tbl = moe_det_scratch_table();
    {
        std::lock_guard<std::mutex> lock(tbl.mu);
        int free_idx = -1;
        for (int i = 0; i < kMoeDetMaxStreams; ++i) {
            MoeDetStreamSlot& sl = tbl.slots[dev][i];
            if (sl.valid && sl.stream == stream) {
                if (sl.cap_floats >= need_floats && sl.ptr != nullptr) {
                    if (is_capturing) sl.pinned_by_graph = true;
                    return sl.ptr;
                }
                if (is_capturing) return nullptr;
                break;
            }
            if (!sl.valid && free_idx < 0) free_idx = i;
        }
        if (is_capturing) return nullptr;
        (void)free_idx;
    }

    // Allocate outside tbl.mu so concurrent streams are not stalled.
    float* new_ptr = nullptr;
    cudaError_t err_m = cudaMalloc(&new_ptr, alloc_bytes);
    if (err_m != cudaSuccess) {
        fprintf(stderr, "[moe_det_scratch] cudaMalloc(%zu) failed: %s\n",
                alloc_bytes, cudaGetErrorString(err_m));
        (void)cudaGetLastError();
        return nullptr;
    }

    float* result = nullptr;
    void* to_free_now = nullptr;
    {
        std::lock_guard<std::mutex> lock(tbl.mu);
        int match = -1;
        int free_idx = -1;
        for (int i = 0; i < kMoeDetMaxStreams; ++i) {
            MoeDetStreamSlot& sl = tbl.slots[dev][i];
            if (sl.valid && sl.stream == stream) {
                match = i;
                break;
            }
            if (!sl.valid && free_idx < 0) free_idx = i;
        }
        bool cap_now = false;
        const bool cap_ok = es_stream_capture_query(stream, &cap_now);
        if (match >= 0) {
            MoeDetStreamSlot& sl = tbl.slots[dev][match];
            if (sl.cap_floats >= need_floats && sl.ptr != nullptr) {
                if (cap_ok && cap_now) sl.pinned_by_graph = true;
                result = cap_ok ? sl.ptr : nullptr;
                to_free_now = new_ptr;
            } else if (!cap_ok || cap_now) {
                to_free_now = new_ptr;
            } else {
                // Always retire replaced non-null buffers under tbl.mu so a concurrent
                // host thread holding the previous pointer on the same stream cannot UAF.
                if (sl.ptr != nullptr) {
                    tbl.retired[dev] = new EsRetiredBuf{sl.ptr, tbl.retired[dev]};
                }
                sl.ptr = new_ptr;
                sl.cap_floats = alloc_floats;
                result = sl.ptr;
            }
        } else if (free_idx >= 0 && cap_ok && !cap_now) {
            MoeDetStreamSlot& sl = tbl.slots[dev][free_idx];
            sl.valid = true;
            sl.pinned_by_graph = false;
            sl.stream = stream;
            sl.ptr = new_ptr;
            sl.cap_floats = alloc_floats;
            result = sl.ptr;
        } else {
            to_free_now = new_ptr;
        }
    }
    if (to_free_now) {
        cudaError_t err_f = cudaFree(to_free_now);
        if (err_f != cudaSuccess) {
            fprintf(stderr, "[moe_det_scratch] cudaFree failed on dev=%d: %s\n",
                    dev, cudaGetErrorString(err_f));
            (void)cudaGetLastError();
        }
    }
    return result;
}

}  // namespace es_internal
