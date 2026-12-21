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

}  // extern "C"
