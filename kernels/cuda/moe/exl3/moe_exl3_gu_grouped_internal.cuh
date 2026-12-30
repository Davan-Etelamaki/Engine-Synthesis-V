#pragma once

// Shared internal device helpers and launchers for grouped EXL3 MoE gate+up projection.

#include "moe/routing/moe_common.cuh"
#include <mutex>

namespace es_internal_moe_gu {

constexpr int kGuMaxDevs = 16;
constexpr int kGuMaxStreams = 32;

struct GuSplitKScratch {
    float* partials = nullptr;
    size_t cap_floats = 0;
    bool p_pinned = false;
    int32_t* done = nullptr;
    size_t cap_done = 0;
    bool d_pinned = false;
};

struct GuSplitKSlot {
    bool valid = false;
    cudaStream_t stream = nullptr;
    GuSplitKScratch dec;
    GuSplitKScratch prefill;
};

struct GuRotXScratch {
    bool valid = false;
    cudaStream_t stream = nullptr;
    half* x_rot = nullptr;
    size_t cap_halfs = 0;
    bool pinned = false;
};

template <typename SlotT>
inline SlotT* gu_find_slot(
    SlotT slots[kGuMaxDevs][kGuMaxStreams], int dev, cudaStream_t stream, bool allow_create)
{
    int free_idx = -1;
    for (int i = 0; i < kGuMaxStreams; ++i) {
        if (slots[dev][i].valid) {
            if (slots[dev][i].stream == stream) {
                return &slots[dev][i];
            }
        } else if (free_idx < 0) {
            free_idx = i;
        }
    }
    if (!allow_create || free_idx < 0) {
        return nullptr;
    }
    SlotT& sl = slots[dev][free_idx];
    sl.valid = true;
    sl.stream = stream;
    return &sl;
}

struct GuSplitKTable {
    std::mutex mu;
    GuSplitKSlot slots[kGuMaxDevs][kGuMaxStreams];
    es_internal::EsRetiredBuf* retired[kGuMaxDevs] = {};
};

struct GuRotXTable {
    std::mutex mu;
    GuRotXScratch slots[kGuMaxDevs][kGuMaxStreams];
    es_internal::EsRetiredBuf* retired[kGuMaxDevs] = {};
};

inline GuSplitKTable& gu_splitk_table() {
    static GuSplitKTable t;
    return t;
}

inline GuRotXTable& gu_rot_x_table() {
    static GuRotXTable t;
    return t;
}

inline void gu_splitk_on_unpin(int dev, cudaStream_t s) {
    if (dev < 0 || dev >= kGuMaxDevs) {
        return;
    }
    GuSplitKTable& t = gu_splitk_table();
    bool drain = false;
    {
        std::lock_guard<std::mutex> lock(t.mu);
        for (int i = 0; i < kGuMaxStreams; ++i) {
            GuSplitKSlot& sl = t.slots[dev][i];
            if (sl.valid && sl.stream == s) {
                sl.dec.p_pinned = false;
                sl.dec.d_pinned = false;
                sl.prefill.p_pinned = false;
                sl.prefill.d_pinned = false;
            }
        }
        drain = (t.retired[dev] != nullptr);
    }
    if (drain && es_internal::es_dev_active_captured_graphs(dev) == 0) {
        (void)es_internal::es_drain_retired_bufs_device_wide(t.retired, t.mu, dev);
    }
}

inline void gu_splitk_on_release(int cur_dev, cudaStream_t s) {
    GuSplitKTable& t = gu_splitk_table();
    int32_t act[kGuMaxDevs] = {};
    for (int d = 0; d < kGuMaxDevs; ++d) {
        if (s == nullptr || cur_dev < 0 || d == cur_dev) {
            act[d] = es_internal::es_dev_active_captured_graphs(d);
        }
    }
    bool drain[kGuMaxDevs] = {};
    {
        std::lock_guard<std::mutex> lock(t.mu);
        for (int d = 0; d < kGuMaxDevs; ++d) {
            if (s != nullptr && cur_dev >= 0 && d != cur_dev) {
                continue;
            }
            bool touched = false;
            bool released_pinned = false;
            bool any_pinned_left = false;
            for (int i = 0; i < kGuMaxStreams; ++i) {
                GuSplitKSlot& sl = t.slots[d][i];
                if (!sl.valid) {
                    continue;
                }
                const bool sl_pinned = sl.dec.p_pinned || sl.dec.d_pinned ||
                                       sl.prefill.p_pinned || sl.prefill.d_pinned;
                if (sl.stream != s) {
                    if (sl_pinned) {
                        any_pinned_left = true;
                    }
                    continue;
                }
                touched = true;
                if (sl_pinned) {
                    released_pinned = true;
                }
                auto rf = [&](auto*& p, bool pin) {
                    if (p) {
                        es_internal::moe_retire_or_free_ptr(p, d, &t.retired[d], pin || act[d] > 0);
                        p = nullptr;
                    }
                };
                rf(sl.dec.partials, sl.dec.p_pinned);
                rf(sl.dec.done, sl.dec.d_pinned);
                rf(sl.prefill.partials, sl.prefill.p_pinned);
                rf(sl.prefill.done, sl.prefill.d_pinned);
                sl = GuSplitKSlot{};
            }
            if (touched && !released_pinned && !any_pinned_left &&
                act[d] == 0 && t.retired[d] != nullptr) {
                drain[d] = true;
            }
        }
    }
    for (int d = 0; d < kGuMaxDevs; ++d) {
        if (drain[d]) {
            (void)es_internal::es_drain_retired_bufs_device_wide(t.retired, t.mu, d);
        }
    }
}

inline void gu_rot_x_on_unpin(int dev, cudaStream_t s) {
    if (dev < 0 || dev >= kGuMaxDevs) {
        return;
    }
    GuRotXTable& t = gu_rot_x_table();
    bool drain = false;
    {
        std::lock_guard<std::mutex> lock(t.mu);
        for (int i = 0; i < kGuMaxStreams; ++i) {
            if (t.slots[dev][i].valid && t.slots[dev][i].stream == s) {
                t.slots[dev][i].pinned = false;
            }
        }
        drain = (t.retired[dev] != nullptr);
    }
    if (drain && es_internal::es_dev_active_captured_graphs(dev) == 0) {
        (void)es_internal::es_drain_retired_bufs_device_wide(t.retired, t.mu, dev);
    }
}

inline void gu_rot_x_on_release(int cur_dev, cudaStream_t s) {
    GuRotXTable& t = gu_rot_x_table();
    int32_t act[kGuMaxDevs] = {};
    for (int d = 0; d < kGuMaxDevs; ++d) {
        if (s == nullptr || cur_dev < 0 || d == cur_dev) {
            act[d] = es_internal::es_dev_active_captured_graphs(d);
        }
    }
    bool drain[kGuMaxDevs] = {};
    {
        std::lock_guard<std::mutex> lock(t.mu);
        for (int d = 0; d < kGuMaxDevs; ++d) {
            if (s != nullptr && cur_dev >= 0 && d != cur_dev) {
                continue;
            }
            bool touched = false;
            bool released_pinned = false;
            bool any_pinned_left = false;
            for (int i = 0; i < kGuMaxStreams; ++i) {
                GuRotXScratch& sl = t.slots[d][i];
                if (!sl.valid) {
                    continue;
                }
                if (sl.stream != s) {
                    if (sl.pinned) {
                        any_pinned_left = true;
                    }
                    continue;
                }
                touched = true;
                if (sl.pinned) {
                    released_pinned = true;
                }
                if (sl.x_rot) {
                    es_internal::moe_retire_or_free_ptr(
                        sl.x_rot, d, &t.retired[d], sl.pinned || act[d] > 0);
                }
                sl = GuRotXScratch{};
            }
            if (touched && !released_pinned && !any_pinned_left &&
                act[d] == 0 && t.retired[d] != nullptr) {
                drain[d] = true;
            }
        }
    }
    for (int d = 0; d < kGuMaxDevs; ++d) {
        if (drain[d]) {
            (void)es_internal::es_drain_retired_bufs_device_wide(t.retired, t.mu, d);
        }
    }
}

inline bool gu_ensure_buf(
    void** slot_ptr, size_t* slot_cap, bool* slot_pinned,
    size_t need_bytes, size_t alloc_bytes, bool zero_init,
    cudaStream_t stream, bool capturing, int dev, es_internal::EsRetiredBuf** retired,
    std::unique_lock<std::mutex>& lock)
{
    if (*slot_ptr != nullptr && *slot_cap >= need_bytes) {
        if (capturing) {
            *slot_pinned = true;
        }
        return true;
    }
    if (capturing) {
        return false;
    }
    void* new_ptr = nullptr;
    if (cudaMalloc(&new_ptr, alloc_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (zero_init && cudaMemsetAsync(new_ptr, 0, alloc_bytes, stream) != cudaSuccess) {
        lock.unlock();
        (void)cudaGetLastError();
        if (!es_internal::es_is_stream_capturing(stream) &&
            cudaStreamSynchronize(stream) == cudaSuccess) {
            (void)cudaFree(new_ptr);
        } else {
            lock.lock();
            es_internal::moe_retire_or_free_ptr(new_ptr, dev, retired, true);
            lock.unlock();
        }
        (void)cudaGetLastError();
        return false;
    }
    if (*slot_ptr != nullptr) {
        // Always retire replaced non-null buffers under the table mutex so a concurrent
        // host thread holding the previous pointer on the same stream cannot UAF.
        es_internal::moe_retire_or_free_ptr(*slot_ptr, dev, retired, true);
    }
    *slot_ptr = new_ptr;
    *slot_cap = alloc_bytes;
    return true;
}

__device__ __forceinline__ uint4 moe_ld_evict_first_128b_u32x4(const uint32_t* ptr, uint64_t l2_pol) {
#if ES_USE_L2_CACHE_HINT
    uint4 val;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::128B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
        : "l"(ptr), "l"(static_cast<unsigned long long>(l2_pol)));
    return val;
#else
    (void)l2_pol;
    return __ldcs(reinterpret_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ void moe_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr)
{
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ int32_t moe_atom_add_acq_rel_gpu(int32_t* addr, int32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    int32_t old;
    asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], %2;\n"
                 : "=r"(old)
                 : "l"(addr), "r"(val)
                 : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ void moe_st_release_gpu(int32_t* addr, int32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.release.gpu.s32 [%0], %1;\n"
                 :: "l"(addr), "r"(val)
                 : "memory");
#else
    *addr = val;
    __threadfence();
#endif
}

__device__ __forceinline__ void moe_fence_acq_rel_gpu() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#else
    __threadfence();
#endif
}


cudaError_t launch_moe_gu_fused_w8_dispatch(
    int32_t bits, int32_t cb, cudaStream_t stream, dim3 gu_grid, const MoeRuntimeWorkspace& ws,
    const half* x_rot_gate, const half* x_rot_up,
    const void* const* d_gate_trellis, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_svh,
    half* act_buf, int32_t hidden_dim, int32_t inter_dim,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw,
    const void* const* d_down_suh,
    const half* hidden_f16 = nullptr,
    const void* const* d_gate_suh = nullptr,
    const void* const* d_up_suh = nullptr,
    int32_t top_k = 0);

cudaError_t launch_moe_gu_ksplit_w4_dispatch(
    int32_t bits, int32_t cb, cudaStream_t stream, dim3 gu_grid, const MoeRuntimeWorkspace& ws,
    const half* x_rot_gate, const half* x_rot_up,
    const void* const* d_gate_trellis, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_svh,
    half* act_buf, int32_t hidden_dim, int32_t inter_dim, int32_t total_pairs,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw,
    float* gu_sk_partials, int32_t* gu_sk_done, int32_t split_k,
    const void* const* d_down_suh);

cudaError_t launch_moe_grouped_rot_x(
    cudaStream_t stream, dim3 rot_grid, const half* hidden_f16, const int32_t* d_expert_ids,
    const void* const* d_gate_suh, const void* const* d_up_suh, half* x_rot,
    int32_t hidden_dim, int32_t top_k, int32_t total_pairs, int32_t rot_gx, int32_t rot_gy,
    const float* d_weights, const MoeRuntimeWorkspace* ws_opt, int32_t tile_tm);

cudaError_t launch_moe_group_fused_1cta_impl(
    cudaStream_t stream, const MoeRuntimeWorkspace& ws,
    const int32_t* d_expert_ids, const float* d_weights,
    int32_t total_pairs, int32_t tile_tm);

}  // namespace es_internal_moe_gu
