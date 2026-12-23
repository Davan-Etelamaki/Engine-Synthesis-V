#include "es_kernels/common.h"
#include "es_pdl.cuh"
#include <cuda_runtime.h>
#include <stddef.h>
#include <mutex>
#include <unordered_map>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace {

constexpr uint64_t kThpMinBytes = 2ULL * 1024ULL * 1024ULL;

static std::mutex& thp_alloc_mu() {
    static std::mutex mu;
    return mu;
}

static std::unordered_map<void*, size_t>& thp_alloc_map() {
    static std::unordered_map<void*, size_t> m;
    return m;
}

}  // namespace

namespace es_internal {
std::atomic<int> g_es_pdl_enabled{1};
}

extern "C" {

void es_set_pdl_enabled(int en) {
    es_internal::g_es_pdl_enabled.store(en != 0 ? 1 : 0, std::memory_order_relaxed);
}

es_status_t es_host_alloc_mapped(
    void** host_ptr, void** dev_ptr, uint64_t bytes)
{
    if (!host_ptr || !dev_ptr) return ES_ERR_INVALID_ARG;
    *host_ptr = NULL;
    *dev_ptr = NULL;
    if (bytes == 0) return ES_OK;

#if defined(__linux__)
    if (bytes >= kThpMinBytes) {
        const size_t sz = (size_t)bytes;
        void* p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
#ifdef MADV_HUGEPAGE
            (void)madvise(p, sz, MADV_HUGEPAGE);
#endif
#ifdef MADV_POPULATE_WRITE
            (void)madvise(p, sz, MADV_POPULATE_WRITE);
#endif
            cudaError_t rerr = cudaHostRegister(p, sz, cudaHostRegisterMapped);
            if (rerr == cudaSuccess) {
                cudaError_t derr = cudaHostGetDevicePointer(dev_ptr, p, 0);
                if (derr == cudaSuccess) {
                    {
                        std::lock_guard<std::mutex> lock(thp_alloc_mu());
                        thp_alloc_map()[p] = sz;
                    }
                    *host_ptr = p;
                    return ES_OK;
                }
                (void)cudaHostUnregister(p);
                *dev_ptr = NULL;
            }
            (void)munmap(p, sz);
            (void)cudaGetLastError();
        }
    }
#endif

    cudaError_t err = cudaHostAlloc(host_ptr, (size_t)bytes, cudaHostAllocMapped);
    if (err != cudaSuccess) {
        *host_ptr = NULL;
        return ES_ERR_CUDA;
    }
    err = cudaHostGetDevicePointer(dev_ptr, *host_ptr, 0);
    if (err != cudaSuccess) {
        cudaFreeHost(*host_ptr);
        *host_ptr = NULL;
        *dev_ptr = NULL;
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

es_status_t es_host_free_mapped(void* host_ptr)
{
    if (!host_ptr) return ES_OK;
#if defined(__linux__)
    size_t mapped_sz = 0;
    bool is_thp = false;
    {
        std::lock_guard<std::mutex> lock(thp_alloc_mu());
        auto& m = thp_alloc_map();
        auto it = m.find(host_ptr);
        if (it != m.end()) {
            mapped_sz = it->second;
            m.erase(it);
            is_thp = true;
        }
    }
    if (is_thp) {
        cudaError_t uerr = cudaHostUnregister(host_ptr);
        int merr = munmap(host_ptr, mapped_sz);
        return (uerr == cudaSuccess && merr == 0) ? ES_OK : ES_ERR_CUDA;
    }
#endif
    return cudaFreeHost(host_ptr) == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

// Process-local tracking of device allocations issued through the host API.
// Deterministic leak oracle for GPU weight load/free tests: unaffected by other
// processes sharing the GPU (unlike device-global cudaMemGetInfo).
namespace {
std::mutex& dev_alloc_mu() {
    static std::mutex mu;
    return mu;
}
std::unordered_map<void*, size_t>& dev_alloc_map() {
    static std::unordered_map<void*, size_t> m;
    return m;
}
uint64_t g_dev_live_bytes = 0;
uint64_t g_dev_live_count = 0;
}  // namespace

int es_cuda_malloc_tracked(void** dev_ptr, uint64_t bytes) {
    if (dev_ptr == nullptr) return (int)cudaErrorInvalidValue;
    void* p = nullptr;
    cudaError_t err = cudaMalloc(&p, (size_t)bytes);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        *dev_ptr = nullptr;
        return (int)err;
    }
    if (p != nullptr) {
        std::lock_guard<std::mutex> lock(dev_alloc_mu());
        dev_alloc_map()[p] = (size_t)bytes;
        g_dev_live_bytes += (uint64_t)bytes;
        g_dev_live_count += 1u;
    }
    *dev_ptr = p;
    return (int)cudaSuccess;
}

int es_cuda_free_tracked(void* dev_ptr) {
    if (dev_ptr == nullptr) return (int)cudaSuccess;
    bool had_entry = false;
    size_t freed_bytes = 0;
    {
        std::lock_guard<std::mutex> lock(dev_alloc_mu());
        auto& m = dev_alloc_map();
        auto it = m.find(dev_ptr);
        if (it != m.end()) {
            had_entry = true;
            freed_bytes = it->second;
            if (g_dev_live_bytes >= freed_bytes) g_dev_live_bytes -= freed_bytes;
            else g_dev_live_bytes = 0;
            if (g_dev_live_count > 0) g_dev_live_count -= 1u;
            m.erase(it);
        }
    }
    cudaError_t err = cudaFree(dev_ptr);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        if (had_entry) {
            std::lock_guard<std::mutex> lock(dev_alloc_mu());
            dev_alloc_map()[dev_ptr] = freed_bytes;
            g_dev_live_bytes += (uint64_t)freed_bytes;
            g_dev_live_count += 1u;
        }
        return (int)err;
    }
    return (int)cudaSuccess;
}

uint64_t cuda_host_live_device_bytes(void) {
    std::lock_guard<std::mutex> lock(dev_alloc_mu());
    return g_dev_live_bytes;
}

uint64_t cuda_host_live_device_count(void) {
    std::lock_guard<std::mutex> lock(dev_alloc_mu());
    return g_dev_live_count;
}

}  // extern "C"
