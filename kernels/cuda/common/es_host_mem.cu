#include "es_kernels/common.h"
#include "es_pdl.cuh"
#include <cuda_runtime.h>
#include <atomic>
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <mutex>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace {

constexpr uint64_t kThpMinBytes = 2ULL * 1024ULL * 1024ULL;
constexpr uint64_t kPinChunkBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;  // 2 GiB
constexpr uint64_t kPretouchStrideBytes = 4096ULL;

static std::mutex& thp_alloc_mu() {
    static std::mutex mu;
    return mu;
}

static std::unordered_map<void*, size_t>& thp_alloc_map() {
    static std::unordered_map<void*, size_t> m;
    return m;
}

static std::mutex& host_reg_mu() {
    static std::mutex mu;
    return mu;
}

static std::unordered_map<void*, std::vector<void*>>& host_reg_map() {
    static std::unordered_map<void*, std::vector<void*>> m;
    return m;
}

#if defined(__linux__) && (defined(MADV_HUGEPAGE) || defined(MADV_POPULATE_WRITE))
static std::atomic<uint64_t> g_madvise_warn_count{0};
#ifdef MADV_HUGEPAGE
static std::atomic<uint64_t> g_madvise_fail_hugepage{0};
#endif
#ifdef MADV_POPULATE_WRITE
static std::atomic<uint64_t> g_madvise_fail_populate{0};
#endif
static constexpr uint64_t kMadviseWarnLimit = 4u;

static void record_madvise_failure(
    const char* advice_name,
    int rc,
    int err,
    size_t sz,
    std::atomic<uint64_t>& fail_counter)
{
    const uint64_t fail_n = fail_counter.fetch_add(1u, std::memory_order_relaxed) + 1u;
    const uint64_t warn_n = g_madvise_warn_count.fetch_add(1u, std::memory_order_relaxed) + 1u;
    if (warn_n <= kMadviseWarnLimit || (warn_n & (warn_n - 1u)) == 0u) {
        fprintf(stderr,
                "[es_host_alloc_mapped] WARNING: madvise(%s) failed "
                "(sz=%zu rc=%d errno=%d advice_failures=%llu total_warnings=%llu); continuing with fallback\n",
                advice_name,
                sz,
                rc,
                err,
                static_cast<unsigned long long>(fail_n),
                static_cast<unsigned long long>(warn_n));
    }
}
#endif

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
    if (bytes >= kThpMinBytes && bytes <= (uint64_t)SIZE_MAX - kPretouchStrideBytes) {
        const size_t sz = (size_t)((bytes + kPretouchStrideBytes - 1ULL) & ~(kPretouchStrideBytes - 1ULL));
        if (sz <= SIZE_MAX - (size_t)kThpMinBytes) {
            const size_t raw_sz = sz + (size_t)kThpMinBytes;
            void* raw = mmap(nullptr, raw_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (raw != MAP_FAILED) {
                const uintptr_t raw_base = reinterpret_cast<uintptr_t>(raw);
                const uintptr_t align_mask = (uintptr_t)kThpMinBytes - 1u;
                const uintptr_t aligned_base = (raw_base + align_mask) & ~align_mask;
                const size_t lead_sz = (size_t)(aligned_base - raw_base);
                const size_t trail_sz = raw_sz - lead_sz - sz;
                bool trim_ok = true;
                if (lead_sz > 0 && munmap(raw, lead_sz) != 0) {
                    (void)munmap(raw, raw_sz);
                    trim_ok = false;
                } else if (trail_sz > 0 &&
                           munmap(reinterpret_cast<void*>(aligned_base + sz), trail_sz) != 0) {
                    (void)munmap(reinterpret_cast<void*>(aligned_base), sz + trail_sz);
                    trim_ok = false;
                }
                if (trim_ok) {
                    void* p = reinterpret_cast<void*>(aligned_base);
#ifdef MADV_HUGEPAGE
                    const int hp_rc = madvise(p, sz, MADV_HUGEPAGE);
                    if (hp_rc != 0) {
                        const int hp_err = errno;
                        record_madvise_failure("MADV_HUGEPAGE", hp_rc, hp_err, sz, g_madvise_fail_hugepage);
                    }
#endif
#ifdef MADV_POPULATE_WRITE
                    const int pw_rc = madvise(p, sz, MADV_POPULATE_WRITE);
                    if (pw_rc != 0) {
                        const int pw_err = errno;
                        record_madvise_failure("MADV_POPULATE_WRITE", pw_rc, pw_err, sz, g_madvise_fail_populate);
                    }
#endif
                    if (es_host_register_chunked(p, sz, cudaHostRegisterMapped, nullptr) == ES_OK) {
                        cudaError_t derr = cudaHostGetDevicePointer(dev_ptr, p, 0);
                        if (derr == cudaSuccess) {
                            {
                                std::lock_guard<std::mutex> lock(thp_alloc_mu());
                                thp_alloc_map()[p] = sz;
                            }
                            *host_ptr = p;
                            return ES_OK;
                        }
                        (void)es_host_unregister_chunked(p);
                        *dev_ptr = NULL;
                    }
                    (void)munmap(p, sz);
                    (void)cudaGetLastError();
                }
            }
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
        es_status_t uerr = es_host_unregister_chunked(host_ptr);
        int merr = munmap(host_ptr, mapped_sz);
        return (uerr == ES_OK && merr == 0) ? ES_OK : ES_ERR_CUDA;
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

// Queries Linux /proc/meminfo MemAvailable in bytes with checked arithmetic.
// Fail-closed: returns ES_ERR_UNSUPPORTED if unavailable, zero, or malformed.
es_status_t es_host_query_mem_available(uint64_t* out_bytes) {
    if (out_bytes == nullptr) return ES_ERR_INVALID_ARG;
    *out_bytes = 0;
#if !defined(__linux__)
    return ES_ERR_UNSUPPORTED;
#else
    FILE* f = fopen("/proc/meminfo", "r");
    if (f == nullptr) return ES_ERR_UNSUPPORTED;
    char line[256];
    bool found = false;
    uint64_t avail_kb = 0;
    while (fgets(line, sizeof(line), f) != nullptr) {
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            const char* p = line + 13;
            while (*p == ' ' || *p == '\t') ++p;
            if (*p >= '0' && *p <= '9') {
                uint64_t v = 0;
                bool overflow = false;
                while (*p >= '0' && *p <= '9') {
                    const uint64_t digit = static_cast<uint64_t>(*p - '0');
                    if (v > (UINT64_MAX - digit) / 10ULL) {
                        overflow = true;
                        break;
                    }
                    v = v * 10ULL + digit;
                    ++p;
                }
                if (!overflow && v > 0) {
                    avail_kb = v;
                    found = true;
                }
            }
            break;
        }
    }
    fclose(f);
    if (!found || avail_kb > UINT64_MAX / 1024ULL) {
        return ES_ERR_UNSUPPORTED;
    }
    *out_bytes = avail_kb * 1024ULL;
    return ES_OK;
#endif
}

// Registers a 2 MiB-aligned host region in 2 GiB chunks after read-only page pre-touch.
// Transactional: on partial failure, every previously registered chunk is unregistered
// in reverse order before returning ES_ERR_CUDA.
es_status_t es_host_register_chunked(
    void* host_ptr, uint64_t bytes, uint32_t flags, uint64_t* out_registered_chunks)
{
    if (out_registered_chunks != nullptr) *out_registered_chunks = 0;
    if (host_ptr == nullptr || bytes == 0) return ES_ERR_INVALID_ARG;
    const uintptr_t base = reinterpret_cast<uintptr_t>(host_ptr);
    if ((base & (kThpMinBytes - 1ULL)) != 0ULL) return ES_ERR_INVALID_ARG;
    if (bytes > static_cast<uint64_t>(UINTPTR_MAX - base)) return ES_ERR_INVALID_ARG;

    {
        std::lock_guard<std::mutex> lock(host_reg_mu());
        if (host_reg_map().find(host_ptr) != host_reg_map().end()) {
            return ES_ERR_INVALID_ARG;
        }
    }

    // Read-only pre-touch faults pages in cleanly (safe for read-only mmap weight files).
    const volatile uint8_t* scan = static_cast<const volatile uint8_t*>(host_ptr);
    uint8_t sink = 0;
    for (uint64_t off = 0; off < bytes; off += kPretouchStrideBytes) {
        sink = static_cast<uint8_t>(sink ^ scan[off]);
    }
    sink = static_cast<uint8_t>(sink ^ scan[bytes - 1ULL]);
    (void)sink;

    std::vector<void*> registered;
    uintptr_t base_dev_addr = 0;
    bool have_base_dev = false;
    uint64_t off = 0;
    while (off < bytes) {
        const uint64_t remain = bytes - off;
        const uint64_t chunk = (remain < kPinChunkBytes) ? remain : kPinChunkBytes;
        void* chunk_ptr = static_cast<uint8_t*>(host_ptr) + off;
        cudaError_t err = cudaHostRegister(chunk_ptr, static_cast<size_t>(chunk), flags);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            for (size_t i = registered.size(); i > 0; --i) {
                if (cudaHostUnregister(registered[i - 1]) != cudaSuccess) {
                    (void)cudaGetLastError();
                }
            }
            return ES_ERR_CUDA;
        }
        registered.push_back(chunk_ptr);

        if ((flags & cudaHostRegisterMapped) != 0u) {
            void* chunk_dev = nullptr;
            cudaError_t derr = cudaHostGetDevicePointer(&chunk_dev, chunk_ptr, 0);
            const uintptr_t chunk_dev_addr = reinterpret_cast<uintptr_t>(chunk_dev);
            if (derr != cudaSuccess || chunk_dev == nullptr ||
                (have_base_dev && chunk_dev_addr != base_dev_addr + static_cast<uintptr_t>(off))) {
                if (derr != cudaSuccess) {
                    (void)cudaGetLastError();
                }
                fprintf(stderr,
                        "[es_host_register_chunked] ERROR: mapped UVA continuity failure at off=%llu "
                        "(derr=%d chunk_dev=%p base_dev=0x%llx)\n",
                        static_cast<unsigned long long>(off),
                        static_cast<int>(derr),
                        chunk_dev,
                        static_cast<unsigned long long>(base_dev_addr));
                for (size_t i = registered.size(); i > 0; --i) {
                    if (cudaHostUnregister(registered[i - 1]) != cudaSuccess) {
                        (void)cudaGetLastError();
                    }
                }
                return ES_ERR_CUDA;
            }
            if (!have_base_dev) {
                base_dev_addr = chunk_dev_addr;
                have_base_dev = true;
            }
        }
        off += chunk;
    }

    const uint64_t chunk_count = static_cast<uint64_t>(registered.size());
    {
        std::lock_guard<std::mutex> lock(host_reg_mu());
        host_reg_map()[host_ptr] = std::move(registered);
    }
    if (out_registered_chunks != nullptr) *out_registered_chunks = chunk_count;
    return ES_OK;
}

es_status_t es_host_unregister_chunked(void* host_ptr) {
    if (host_ptr == nullptr) return ES_OK;
    std::vector<void*> chunks;
    {
        std::lock_guard<std::mutex> lock(host_reg_mu());
        auto& m = host_reg_map();
        auto it = m.find(host_ptr);
        if (it == m.end()) return ES_ERR_INVALID_ARG;
        chunks = std::move(it->second);
        m.erase(it);
    }
    std::vector<void*> failed;
    for (size_t i = chunks.size(); i > 0; --i) {
        if (cudaHostUnregister(chunks[i - 1]) != cudaSuccess) {
            (void)cudaGetLastError();
            failed.push_back(chunks[i - 1]);
        }
    }
    if (!failed.empty()) {
        std::lock_guard<std::mutex> lock(host_reg_mu());
        auto& dst = host_reg_map()[host_ptr];
        for (void* c : failed) dst.push_back(c);
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

// Optional UVA registration helper for host-resident embedding tables.
// Maps a 2 MiB-aligned region in 2 GiB chunks and returns its device pointer.
// Transactionally rolls back registration if device pointer resolution fails.
es_status_t es_host_register_embed_uva(
    void* host_ptr, uint64_t bytes, void** out_dev_ptr)
{
    if (out_dev_ptr == nullptr) return ES_ERR_INVALID_ARG;
    *out_dev_ptr = nullptr;
    es_status_t st = es_host_register_chunked(host_ptr, bytes, cudaHostRegisterMapped, nullptr);
    if (st != ES_OK) return st;
    cudaError_t derr = cudaSuccess;
    {
        std::lock_guard<std::mutex> lock(host_reg_mu());
        auto& m = host_reg_map();
        if (m.find(host_ptr) == m.end()) {
            return ES_ERR_INVALID_ARG;
        }
        derr = cudaHostGetDevicePointer(out_dev_ptr, host_ptr, 0);
    }
    if (derr != cudaSuccess) {
        (void)cudaGetLastError();
        (void)es_host_unregister_chunked(host_ptr);
        *out_dev_ptr = nullptr;
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

}  // extern "C"
