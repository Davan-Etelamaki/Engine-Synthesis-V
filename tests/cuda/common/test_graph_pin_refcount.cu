// Scope: Standalone CUDA proof for refcounted per-stream CUDA Graph pinning.
// Targets: es_pin_stream_graph, es_unpin_stream_graphs, es_register_stream_graph_unpin_cb,
//   es_stream_graph_pin_begin, es_stream_graph_pin_end, es_run_stream_cleanups.
// Invariants: overlapping graphs keep pinned_by_graph=true and defer retired-buffer drain
//   until active_captured_graphs hits 0; underflow clamps at 0 loudly; multi-stream isolation.

#include "es_kernels/common.h"
#include "common/es_stream_scratch.cuh"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,  \
                         cudaGetErrorString(_e));                               \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

#define REQUIRE(cond, msg)                                                      \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);  \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

namespace {

static std::atomic<int> g_cb_calls{0};
static cudaStream_t g_last_cb_stream = nullptr;

static void test_unpin_cb(int dev, cudaStream_t s) {
    (void)dev;
    g_last_cb_stream = s;
    g_cb_calls.fetch_add(1, std::memory_order_relaxed);
}

static std::mutex g_pool_mu;
static es_internal::EsStreamBufSlot g_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams] = {};
static es_internal::EsRetiredBuf* g_retired[es_internal::kEsMaxDevices] = {};

static es_internal::EsStreamBufSlot* find_slot(int dev, cudaStream_t s) {
    std::lock_guard<std::mutex> lock(g_pool_mu);
    for (int i = 0; i < es_internal::kEsMaxStreams; ++i) {
        if (g_slots[dev][i].valid && g_slots[dev][i].stream == s) {
            return &g_slots[dev][i];
        }
    }
    return nullptr;
}

}  // namespace

int main() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaStream_t s1 = nullptr;
    cudaStream_t s2 = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));

    REQUIRE(es_internal::es_register_stream_graph_unpin_cb(&test_unpin_cb), "register cb failed");

    // Populate a pool slot on s1, poison with NaN + sentinel canary bytes, pin it, and grow.
    constexpr size_t kCanBytes = 256u;
    constexpr size_t kCanElems = kCanBytes / sizeof(float);
    constexpr float kCanVal = -91827.5f;
    float* p1 = es_internal::es_get_stream_buf_slot<float>(
        g_slots, g_retired, g_pool_mu, nullptr, 0u, 2u * kCanElems + 64u, true, s1);
    REQUIRE(p1 != nullptr, "alloc p1 failed");
    std::vector<float> h_poison(2u * kCanElems + 64u, NAN);
    for (size_t i = 0; i < kCanElems; ++i) {
        h_poison[i] = kCanVal;
        h_poison[kCanElems + 64u + i] = kCanVal;
    }
    const size_t bytes_moved = h_poison.size() * sizeof(float);
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, s1));
    CUDA_CHECK(cudaMemcpyAsync(p1, h_poison.data(), bytes_moved, cudaMemcpyHostToDevice, s1));
    float* p1_grown = es_internal::es_get_stream_buf_slot<float>(
        g_slots, g_retired, g_pool_mu, nullptr, 0u, 2u * kCanElems + 128u, false, s1);
    REQUIRE(p1_grown != nullptr && p1_grown != p1, "grow p1 failed");
    std::vector<float> h_read(h_poison.size(), 0.0f);
    CUDA_CHECK(cudaMemcpyAsync(h_read.data(), p1, bytes_moved, cudaMemcpyDeviceToHost, s1));
    CUDA_CHECK(cudaEventRecord(ev1, s1));
    CUDA_CHECK(cudaStreamSynchronize(s1));
    float el_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&el_ms, ev0, ev1));
    const double copy_gbs = (el_ms > 0.0f) ? (static_cast<double>(2u * bytes_moved) / (el_ms * 1e6)) : 0.0;
    for (size_t i = 0; i < kCanElems; ++i) {
        REQUIRE(h_read[i] == kCanVal && h_read[kCanElems + 64u + i] == kCanVal,
                "canary corrupted on retired pinned buffer");
    }
    REQUIRE(std::isnan(h_read[kCanElems]), "NaN poison did not land in retired pinned buffer");
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    {
        std::lock_guard<std::mutex> lock(g_pool_mu);
        for (int i = 0; i < es_internal::kEsMaxStreams; ++i) {
            if (g_slots[dev][i].valid && g_slots[dev][i].stream == s1) {
                g_slots[dev][i].pinned_by_graph = true;
            }
        }
        REQUIRE(g_retired[dev] != nullptr, "expected retired buffer after grow");
    }

    // 1. Two overlapping graphs on s1: destroying graph 1 must keep pin & retired list.
    REQUIRE(es_stream_graph_pin_begin(reinterpret_cast<es_stream_t>(s1)) == ES_OK, "pin_begin s1 #1");
    REQUIRE(es_stream_graph_pin_begin(reinterpret_cast<es_stream_t>(s1)) == ES_OK, "pin_begin s1 #2");
    REQUIRE(es_internal::es_get_stream_graph_pin_count(s1) == 2, "pin count must be 2");

    REQUIRE(es_stream_graph_pin_end(reinterpret_cast<es_stream_t>(s1)) == ES_OK, "pin_end s1 #1");
    REQUIRE(es_internal::es_get_stream_graph_pin_count(s1) == 1, "pin count must be 1");
    auto* sl1 = find_slot(dev, s1);
    REQUIRE(sl1 != nullptr && sl1->pinned_by_graph, "s1 must remain pinned after destroying graph 1");
    REQUIRE(g_cb_calls.load() == 0, "unpin cb must not fire while refcount > 0");
    {
        std::lock_guard<std::mutex> lock(g_pool_mu);
        REQUIRE(g_retired[dev] != nullptr, "retired buffer must not drain while refcount > 0");
    }

    // 2. Destroying graph 2 clears pinned_by_graph, invokes cb, and drains retired buffers.
    REQUIRE(es_stream_graph_pin_end(reinterpret_cast<es_stream_t>(s1)) == ES_OK, "pin_end s1 #2");
    REQUIRE(es_internal::es_get_stream_graph_pin_count(s1) == 0, "pin count must be 0");
    sl1 = find_slot(dev, s1);
    REQUIRE(sl1 != nullptr && !sl1->pinned_by_graph, "s1 must be unpinned when refcount hits 0");
    REQUIRE(g_cb_calls.load() == 1 && g_last_cb_stream == s1, "unpin cb must fire once for s1");
    {
        std::lock_guard<std::mutex> lock(g_pool_mu);
        REQUIRE(g_retired[dev] == nullptr, "retired buffer must drain when dev pin count hits 0");
    }

    // 3. Sabotage / underflow guard: extra unpin returns ES_ERR_INVALID_ARG, clamps at 0.
    const bool sabotage_underflow_ok = (es_stream_graph_pin_end(reinterpret_cast<es_stream_t>(s1)) == ES_ERR_INVALID_ARG);
    REQUIRE(sabotage_underflow_ok, "underflow must return ES_ERR_INVALID_ARG");
    REQUIRE(es_internal::es_get_stream_graph_pin_count(s1) == 0, "underflow must clamp at 0");
    REQUIRE(g_cb_calls.load() == 1, "underflow must not fire unpin cb again");

    // 4. Multi-stream isolation: retiring on s1 while s2 still pinned must defer drain.
    float* p2 = es_internal::es_get_stream_buf_slot<float>(
        g_slots, g_retired, g_pool_mu, nullptr, 0u, 64u, false, s2);
    REQUIRE(p2 != nullptr, "alloc p2 failed");
    float* p1_grown2 = es_internal::es_get_stream_buf_slot<float>(
        g_slots, g_retired, g_pool_mu, nullptr, 0u, 2u * kCanElems + 256u, false, s1);
    REQUIRE(p1_grown2 != nullptr, "grow2 p1 failed");
    {
        std::lock_guard<std::mutex> lock(g_pool_mu);
        for (int i = 0; i < es_internal::kEsMaxStreams; ++i) {
            if (g_slots[dev][i].valid && g_slots[dev][i].stream == s1) g_slots[dev][i].pinned_by_graph = true;
            if (g_slots[dev][i].valid && g_slots[dev][i].stream == s2) g_slots[dev][i].pinned_by_graph = true;
        }
        REQUIRE(g_retired[dev] != nullptr, "expected retired buffer for multi-stream test");
    }
    REQUIRE(es_stream_graph_pin_begin(reinterpret_cast<es_stream_t>(s1)) == ES_OK, "pin s1 multi");
    REQUIRE(es_stream_graph_pin_begin(reinterpret_cast<es_stream_t>(s2)) == ES_OK, "pin s2 multi");
    REQUIRE(es_stream_graph_pin_end(reinterpret_cast<es_stream_t>(s1)) == ES_OK, "unpin s1 multi");
    REQUIRE(!find_slot(dev, s1)->pinned_by_graph, "s1 unpinned");
    REQUIRE(find_slot(dev, s2)->pinned_by_graph, "s2 must stay pinned");
    {
        std::lock_guard<std::mutex> lock(g_pool_mu);
        REQUIRE(g_retired[dev] != nullptr, "retired drain must defer while s2 graph active");
    }
    REQUIRE(es_stream_graph_pin_end(reinterpret_cast<es_stream_t>(s2)) == ES_OK, "unpin s2 multi");
    REQUIRE(!find_slot(dev, s2)->pinned_by_graph, "s2 unpinned");
    {
        std::lock_guard<std::mutex> lock(g_pool_mu);
        REQUIRE(g_retired[dev] == nullptr, "retired buffer must drain once all dev graphs end");
    }

    // 5. Stream cleanup must retain a pinned_by_graph buffer when active_captured_graphs > 0,
    //    and still reset the leaked pin slot so reused stream ptrs start clean.
    cudaStream_t s3 = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s3, cudaStreamNonBlocking));
    float* p3 = es_internal::es_get_stream_buf_slot<float>(
        g_slots, g_retired, g_pool_mu, nullptr, 0u, 2u * kCanElems + 64u, false, s3);
    REQUIRE(p3 != nullptr, "alloc p3 failed");
    CUDA_CHECK(cudaMemcpyAsync(p3, h_poison.data(), bytes_moved, cudaMemcpyHostToDevice, s3));
    CUDA_CHECK(cudaStreamSynchronize(s3));
    {
        std::lock_guard<std::mutex> lock(g_pool_mu);
        for (int i = 0; i < es_internal::kEsMaxStreams; ++i) {
            if (g_slots[dev][i].valid && g_slots[dev][i].stream == s3) {
                g_slots[dev][i].pinned_by_graph = true;
            }
        }
    }
    REQUIRE(es_stream_graph_pin_begin(reinterpret_cast<es_stream_t>(s3)) == ES_OK, "leaked pin s3");
    es_internal::es_run_stream_cleanups(s3);
    REQUIRE(es_internal::es_get_stream_graph_pin_count(s3) == 0, "cleanup must reset pin slot");
    {
        std::lock_guard<std::mutex> lock(g_pool_mu);
        REQUIRE(g_retired[dev] != nullptr,
                "pinned_by_graph buffer must survive es_run_stream_cleanups while active_captured_graphs > 0");
    }
    // Verify the retired pinned buffer was not freed/corrupted, then drain cleanly via unpin.
    std::vector<float> h_p3_read(h_poison.size(), 0.0f);
    CUDA_CHECK(cudaMemcpyAsync(h_p3_read.data(), p3, bytes_moved, cudaMemcpyDeviceToHost, s1));
    CUDA_CHECK(cudaStreamSynchronize(s1));
    for (size_t i = 0; i < kCanElems; ++i) {
        REQUIRE(h_p3_read[i] == kCanVal && h_p3_read[kCanElems + 64u + i] == kCanVal,
                "canary corrupted on pinned buffer retained across es_run_stream_cleanups");
    }
    REQUIRE(std::isnan(h_p3_read[kCanElems]), "NaN poison lost on retained pinned buffer");
    REQUIRE(es_stream_graph_pin_begin(reinterpret_cast<es_stream_t>(s1)) == ES_OK, "drain pin s1");
    REQUIRE(es_stream_graph_pin_end(reinterpret_cast<es_stream_t>(s1)) == ES_OK, "drain unpin s1");
    {
        std::lock_guard<std::mutex> lock(g_pool_mu);
        REQUIRE(g_retired[dev] == nullptr, "retired buffer must drain cleanly after unpin");
    }
    REQUIRE(es_stream_graph_pin_begin(reinterpret_cast<es_stream_t>(s2)) == ES_OK, "leaked pin s2");
    es_internal::es_run_stream_cleanups(s2);
    REQUIRE(es_internal::es_get_stream_graph_pin_count(s2) == 0, "cleanup must reset pin slot");
    es_internal::es_run_stream_cleanups(s1);
    CUDA_CHECK(cudaStreamSynchronize(s3));
    CUDA_CHECK(cudaStreamDestroy(s3));
    CUDA_CHECK(cudaStreamSynchronize(s1));
    CUDA_CHECK(cudaStreamSynchronize(s2));
    CUDA_CHECK(cudaStreamDestroy(s1));
    CUDA_CHECK(cudaStreamDestroy(s2));

    std::printf("PASS test_graph_pin_refcount: overlap, drain, underflow, multi-stream, cleanup, poison/canary, sabotage=%d bytes=%zu ms=%.4f gb/s=%.2f\n",
                sabotage_underflow_ok ? 1 : 0, bytes_moved, el_ms, copy_gbs);
    return 0;
}
