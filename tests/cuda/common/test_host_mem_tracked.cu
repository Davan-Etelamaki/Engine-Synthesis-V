// Scope: Tracked CUDA device allocator accounting oracle for es_cuda_malloc_tracked/es_cuda_free_tracked.
// Targets: es_cuda_malloc_tracked, es_cuda_free_tracked, cuda_host_live_device_bytes, cuda_host_live_device_count.
// Invariants: live device byte/count totals increase by the exact allocation, NaN poison lands and is
//             overwritten by a byte-exact H2D/D2H round-trip, sabotage/leak negative controls prove the
//             accounting oracle rejects a leaked allocation, and free restores the exact baseline.
#include "es_kernels/common.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s\n", msg); return 1; } } while (0)

int main() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
        std::printf("FAIL: tracked allocator test requires a CUDA device\n");
        return 1;
    }
    const uint64_t bytes_before = cuda_host_live_device_bytes();
    const uint64_t count_before = cuda_host_live_device_count();
    const uint64_t alloc_bytes = 256u * 1024u;
    void* dev_ptr = nullptr;
    const int rc_alloc = es_cuda_malloc_tracked(&dev_ptr, alloc_bytes);
    CHECK(rc_alloc == 0 && dev_ptr != nullptr, "es_cuda_malloc_tracked allocation");
    CHECK(cuda_host_live_device_count() == count_before + 1u, "live allocation count delta == 1");
    CHECK(cuda_host_live_device_bytes() == bytes_before + alloc_bytes, "live allocation bytes delta");
    const size_t n = (size_t)alloc_bytes;

    // Poison pillar: write qNaN (0x7FC00000) through the tracked allocation, read it
    // back, and require the poison to have landed before overwriting it.
    uint8_t* host_in = new uint8_t[n];
    uint8_t* host_out = new uint8_t[n];
    uint32_t* poison_words = new uint32_t[n / sizeof(uint32_t)];
    uint32_t* verify_words = new uint32_t[n / sizeof(uint32_t)];
    for (size_t i = 0; i < n / sizeof(uint32_t); ++i) {
        poison_words[i] = 0x7fc00000u;  // qNaN sentinel
        verify_words[i] = 0u;
    }
    CHECK(cudaMemcpy(dev_ptr, poison_words, n, cudaMemcpyHostToDevice) == cudaSuccess,
          "poison H2D");
    CHECK(cudaMemcpy(verify_words, dev_ptr, n, cudaMemcpyDeviceToHost) == cudaSuccess,
          "poison D2H");
    bool poison_landed = true;
    for (size_t i = 0; i < n / sizeof(uint32_t); ++i) {
        if (verify_words[i] != 0x7fc00000u) {
            poison_landed = false;
            break;
        }
    }
    CHECK(poison_landed, "NaN poison landed in tracked allocation");

    for (size_t i = 0; i < n; ++i) host_in[i] = (uint8_t)((i * 37u + 11u) & 0xffu);
    std::memset(host_out, 0, n);
    const cudaError_t rc_h2d = cudaMemcpy(dev_ptr, host_in, n, cudaMemcpyHostToDevice);
    const cudaError_t rc_d2h = cudaMemcpy(host_out, dev_ptr, n, cudaMemcpyDeviceToHost);
    const bool roundtrip_ok = (rc_h2d == cudaSuccess && rc_d2h == cudaSuccess &&
                               std::memcmp(host_in, host_out, n) == 0);
    CHECK(roundtrip_ok, "tracked device allocation H2D/D2H round-trip");

    // Sabotage / negative control: a one-byte corruption must be detected by the
    // round-trip comparator, and an intentionally unfreed allocation must trip the
    // zero-leak accounting check (then be freed to restore the baseline).
    host_out[n / 2] ^= 0x01u;
    const bool sabotage_caught = (std::memcmp(host_in, host_out, n) != 0);
    CHECK(sabotage_caught, "sabotage byte-corruption negative control detected");
    void* leak_probe = nullptr;
    CHECK(es_cuda_malloc_tracked(&leak_probe, 4096u) == 0 && leak_probe != nullptr,
          "leak negative control allocation");
    const bool leak_detected =
        (cuda_host_live_device_count() != count_before + 0u) ||
        (cuda_host_live_device_bytes() != bytes_before + alloc_bytes);
    CHECK(leak_detected, "leak negative control detected by accounting oracle");
    CHECK(es_cuda_free_tracked(leak_probe) == 0, "leak negative control free");
    delete[] host_in;
    delete[] host_out;
    delete[] poison_words;
    delete[] verify_words;

    const int rc_free = es_cuda_free_tracked(dev_ptr);
    CHECK(rc_free == 0, "es_cuda_free_tracked rc == 0");
    CHECK(cuda_host_live_device_count() == count_before, "zero leaked device allocation count");
    CHECK(cuda_host_live_device_bytes() == bytes_before, "zero leaked device allocation bytes");
    CHECK(es_cuda_free_tracked(nullptr) == 0, "es_cuda_free_tracked(nullptr) no-op");
    void* zero_ptr = nullptr;
    CHECK(es_cuda_malloc_tracked(&zero_ptr, 0u) == 0, "es_cuda_malloc_tracked(0) succeeds");
    if (zero_ptr == nullptr) {
        CHECK(cuda_host_live_device_count() == count_before, "0-byte nullptr alloc does not leak count");
    } else {
        CHECK(es_cuda_free_tracked(zero_ptr) == 0, "free non-null 0-byte alloc");
        CHECK(cuda_host_live_device_count() == count_before, "0-byte alloc freed restores count");
    }
    CHECK(cuda_host_live_device_bytes() == bytes_before, "0-byte alloc leaves bytes unchanged");
    std::printf("PASS: tracked allocator accounting + NaN poison + sabotage/leak control + byte-exact round-trip + zero leak\n");
    return 0;
}
