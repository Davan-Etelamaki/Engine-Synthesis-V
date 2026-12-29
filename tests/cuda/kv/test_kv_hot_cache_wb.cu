// Scope: GPU proof for 4-way protect_decode hot_tags cache, pinned-slot admission,
//   concurrent duplicate-way CAS dedup, overflow-checked promote_bm enqueue, and
//   async writeback DMA burst flush into real mapped host memory.
// Targets: kernels/cuda/kv/kv_hot_cache_internal.cuh.
// Invariants: no __ldg on mutable tags, decode-protected ways survive prefill,
//   pinned blocks admit directly into [0, pin_blocks), concurrent admission produces
//   exactly 1 matching way per block, promote_bm never set on queue overflow,
//   writeback DMA clears dirty bit post __threadfence_system(), OOB canary preserved.
#include "kv/index_photon/kv_hot_cache_internal.cuh"
#include "test_common.cuh"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

__global__ void test_admit_protect_kernel(
    uint32_t* hot_tags,
    uint32_t* dirty_bm,
    int32_t dirty_bm_words,
    int32_t num_sets,
    int32_t pin_blocks,
    int32_t* out_slots)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    // Admit 4 decode blocks into set 0 (all collide mod num_sets=1) and bump to hot >= 4.
    for (int32_t i = 0; i < 4; ++i) {
        uint32_t blk = static_cast<uint32_t>(i);
        int32_t sl = es_kv_hot::admit_hot_slot_4way(
            hot_tags, dirty_bm, dirty_bm_words, num_sets, pin_blocks,
            blk, es_kv_hot::kAdmitAlways | es_kv_hot::kAdmitWritebackDmaFlag);
        // Hit 3 more times so hot rises from 2 -> 5 (>= 4 protected).
        for (int r = 0; r < 3; ++r) {
            sl = es_kv_hot::admit_hot_slot_4way(
                hot_tags, dirty_bm, dirty_bm_words, num_sets, pin_blocks,
                blk, es_kv_hot::kAdmitAlways);
        }
        out_slots[i] = sl;
    }
    // Prefill write with PROTECT_DECODE must NOT evict any hot>=4 decode block -> returns -1.
    out_slots[4] = es_kv_hot::admit_hot_slot_4way(
        hot_tags, dirty_bm, dirty_bm_words, num_sets, pin_blocks,
        99u, es_kv_hot::kAdmitProtectDecode);
    // Bypass mode must return -1 without modifying table.
    out_slots[5] = es_kv_hot::admit_hot_slot_4way(
        hot_tags, dirty_bm, dirty_bm_words, num_sets, pin_blocks,
        100u, es_kv_hot::kAdmitBypass);
    // Verify original block 2 is still present via mutable probe.
    out_slots[6] = es_kv_hot::probe_hot_tag_4way(hot_tags, num_sets, pin_blocks, 2u);
}

__global__ void test_pin_and_dup_race_kernel(
    uint32_t* hot_tags,
    int32_t num_sets,
    int32_t pin_blocks,
    int32_t* out_pin_admit,
    int32_t* out_pin_probe,
    int32_t* out_dup_slots)
{
    if (threadIdx.x == 0) {
        // Pinned block 1 (< pin_blocks=2) must admit directly into slot 1, not the 4-way region.
        *out_pin_admit = es_kv_hot::admit_hot_slot_4way(
            hot_tags, nullptr, 0, num_sets, pin_blocks, 1u, es_kv_hot::kAdmitAlways);
        *out_pin_probe = es_kv_hot::probe_hot_tag_4way(hot_tags, num_sets, pin_blocks, 1u);
    }
    __syncthreads();
    // All 32 threads race to admit the SAME unpinned block 7 into set 0 -> must map to exactly 1 way.
    out_dup_slots[threadIdx.x] = es_kv_hot::admit_hot_slot_4way(
        hot_tags, nullptr, 0, num_sets, pin_blocks, 7u, es_kv_hot::kAdmitAlways);
}

__global__ void test_promote_overflow_kernel(
    uint32_t* promote_bm,
    int32_t bm_words,
    int32_t* promote_count,
    int32_t* promote_slots,
    uint32_t* promote_blocks,
    int32_t max_q,
    int32_t* out_ok)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    out_ok[0] = es_kv_hot::promote_enqueue_checked(
        promote_bm, bm_words, promote_count, promote_slots, promote_blocks, max_q, -1, 10u) ? 1 : 0;
    out_ok[1] = es_kv_hot::promote_enqueue_checked(
        promote_bm, bm_words, promote_count, promote_slots, promote_blocks, max_q, bm_words * 32, 10u) ? 1 : 0;
    out_ok[2] = es_kv_hot::promote_enqueue_checked(
        promote_bm, bm_words, promote_count, promote_slots, promote_blocks, max_q, 0, es_kv_hot::kMaxBlockId + 1u) ? 1 : 0;
    out_ok[3] = es_kv_hot::promote_enqueue_checked(
        promote_bm, bm_words, promote_count, promote_slots, promote_blocks, max_q, 1, 11u) ? 1 : 0;
    out_ok[4] = es_kv_hot::promote_enqueue_checked(
        promote_bm, bm_words, promote_count, promote_slots, promote_blocks, max_q, 2, 12u) ? 1 : 0;
    out_ok[5] = es_kv_hot::promote_enqueue_checked(
        promote_bm, bm_words, promote_count, promote_slots, promote_blocks, max_q, 1, 11u) ? 1 : 0;
    out_ok[6] = es_kv_hot::promote_enqueue_checked(
        promote_bm, bm_words, promote_count, promote_slots, promote_blocks, max_q, 3, 13u) ? 1 : 0;
}

__global__ void test_writeback_dma_kernel(
    uint4* dst_host_row,
    const uint4* src_dev_row,
    uint32_t num_vec4,
    uint32_t* dirty_bm,
    int32_t dirty_bm_words,
    int32_t slot)
{
    // All threads enter uniformly (__syncthreads inside writeback_dma_flush_slot).
    es_kv_hot::writeback_dma_flush_slot(
        dst_host_row, src_dev_row, num_vec4, dirty_bm, dirty_bm_words,
        slot, static_cast<int32_t>(threadIdx.x), static_cast<int32_t>(blockDim.x));
}

}  // namespace

int main() {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // 1. 4-way protect_decode admission test.
    uint32_t* d_tags = nullptr;
    uint32_t* d_dirty = nullptr;
    int32_t* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tags, 4 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_dirty, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_out, 7 * sizeof(int32_t)));
    CUDA_CHECK(cudaMemsetAsync(d_tags, 0, 4 * sizeof(uint32_t), stream));
    CUDA_CHECK(cudaMemsetAsync(d_dirty, 0, sizeof(uint32_t), stream));
    test_admit_protect_kernel<<<1, 32, 0, stream>>>(d_tags, d_dirty, 1, 1, 0, d_out);
    int32_t h_out[7] = {};
    uint32_t h_dirty = 0;
    CUDA_CHECK(cudaMemcpyAsync(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&h_dirty, d_dirty, sizeof(h_dirty), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    bool ok_protect = (h_out[0] == 0 && h_out[1] == 1 && h_out[2] == 2 && h_out[3] == 3 &&
                       h_out[4] == -1 && h_out[5] == -1 && h_out[6] == 2 && h_dirty == 0x0Fu);
    std::printf("[%s] kv_hot_protect_decode slots=[%d,%d,%d,%d] prefill=%d bypass=%d probe2=%d dirty=0x%x\n",
                ok_protect ? "PASS" : "FAIL", h_out[0], h_out[1], h_out[2], h_out[3],
                h_out[4], h_out[5], h_out[6], h_dirty);

    // 2. Pinned-slot miss+admit+probe round-trip & 32-thread duplicate-way CAS race test.
    uint32_t* d_race_tags = nullptr;
    int32_t *d_pin_admit = nullptr, *d_pin_probe = nullptr, *d_dup_slots = nullptr;
    CUDA_CHECK(cudaMalloc(&d_race_tags, 6 * sizeof(uint32_t)));  // 2 pinned + 1 set * 4 ways
    CUDA_CHECK(cudaMalloc(&d_pin_admit, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pin_probe, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_dup_slots, 32 * sizeof(int32_t)));
    CUDA_CHECK(cudaMemsetAsync(d_race_tags, 0, 6 * sizeof(uint32_t), stream));
    test_pin_and_dup_race_kernel<<<1, 32, 0, stream>>>(
        d_race_tags, 1, 2, d_pin_admit, d_pin_probe, d_dup_slots);
    int32_t h_pin_admit = -1, h_pin_probe = -1, h_dup_slots[32] = {};
    uint32_t h_race_tags[6] = {};
    CUDA_CHECK(cudaMemcpyAsync(&h_pin_admit, d_pin_admit, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&h_pin_probe, d_pin_probe, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_dup_slots, d_dup_slots, sizeof(h_dup_slots), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_race_tags, d_race_tags, sizeof(h_race_tags), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int dup_count_blk7 = 0;
    for (int i = 2; i < 6; ++i) {
        if ((h_race_tags[i] & es_kv_hot::kTagValidBit) != 0u &&
            (h_race_tags[i] & es_kv_hot::kMaxBlockId) == 7u) {
            ++dup_count_blk7;
        }
    }
    bool all_same_slot = true;
    for (int i = 0; i < 32; ++i) {
        if (h_dup_slots[i] < 2 || h_dup_slots[i] >= 6 || h_dup_slots[i] != h_dup_slots[0]) {
            all_same_slot = false;
        }
    }
    bool ok_pin_dup = (h_pin_admit == 1 && h_pin_probe == 1 && dup_count_blk7 == 1 && all_same_slot);
    std::printf("[%s] kv_pin_and_dup_race pin_admit=%d pin_probe=%d ways_with_7=%d all_same=%d slot0=%d\n",
                ok_pin_dup ? "PASS" : "FAIL", h_pin_admit, h_pin_probe, dup_count_blk7,
                all_same_slot ? 1 : 0, h_dup_slots[0]);

    // 3. Overflow-checked promote_bm enqueue test.
    uint32_t* d_bm = nullptr;
    int32_t* d_cnt = nullptr;
    int32_t* d_pslots = nullptr;
    uint32_t* d_pblks = nullptr;
    int32_t* d_ok = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bm, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pslots, 2 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pblks, 2 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ok, 7 * sizeof(int32_t)));
    CUDA_CHECK(cudaMemsetAsync(d_bm, 0, sizeof(uint32_t), stream));
    CUDA_CHECK(cudaMemsetAsync(d_cnt, 0, sizeof(int32_t), stream));
    test_promote_overflow_kernel<<<1, 32, 0, stream>>>(d_bm, 1, d_cnt, d_pslots, d_pblks, 2, d_ok);
    int32_t h_ok[7] = {};
    int32_t h_cnt = -1;
    uint32_t h_bm = 0;
    CUDA_CHECK(cudaMemcpyAsync(h_ok, d_ok, sizeof(h_ok), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&h_cnt, d_cnt, sizeof(h_cnt), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&h_bm, d_bm, sizeof(h_bm), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    bool ok_promote = (h_ok[0] == 0 && h_ok[1] == 0 && h_ok[2] == 0 &&
                       h_ok[3] == 1 && h_ok[4] == 1 && h_ok[5] == 0 && h_ok[6] == 0 &&
                       h_cnt == 2 && h_bm == 0x06u);
    std::printf("[%s] kv_promote_overflow_checked ok=[%d,%d,%d,%d,%d,%d,%d] cnt=%d bm=0x%x\n",
                ok_promote ? "PASS" : "FAIL", h_ok[0], h_ok[1], h_ok[2], h_ok[3],
                h_ok[4], h_ok[5], h_ok[6], h_cnt, h_bm);

    // 4. Async writeback DMA flush into real mapped host memory (cudaHostAllocMapped) + OOB canary.
    constexpr uint32_t kVec4 = 64;
    constexpr uint32_t kCanary = 0xDEADBEEFu;
    std::vector<uint4> h_src(kVec4);
    for (uint32_t i = 0; i < kVec4; ++i) {
        h_src[i] = make_uint4(0x1000u + i, 0x2000u + i, 0x3000u + i, 0x4000u + i);
    }
    uint4* d_src = nullptr;
    uint4* h_mapped = nullptr;
    uint4* d_mapped = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, kVec4 * sizeof(uint4)));
    CUDA_CHECK(cudaHostAlloc(&h_mapped, (kVec4 + 2) * sizeof(uint4), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&d_mapped, h_mapped, 0));
    for (uint32_t i = 0; i < kVec4 + 2; ++i) {
        h_mapped[i] = make_uint4(0x7FC00000u, kCanary, kCanary, kCanary);
    }
    CUDA_CHECK(cudaMemcpyAsync(d_src, h_src.data(), kVec4 * sizeof(uint4), cudaMemcpyHostToDevice, stream));
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    CUDA_CHECK(cudaEventRecord(ev_start, stream));
    test_writeback_dma_kernel<<<1, 64, 0, stream>>>(d_mapped + 1, d_src, kVec4, d_dirty, 1, 2);
    CUDA_CHECK(cudaEventRecord(ev_stop, stream));
    uint32_t h_dirty_after = 0xFFFFFFFFu;
    CUDA_CHECK(cudaMemcpyAsync(&h_dirty_after, d_dirty, sizeof(h_dirty_after), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    float wb_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&wb_ms, ev_start, ev_stop));
    double wb_bytes = static_cast<double>(kVec4) * static_cast<double>(sizeof(uint4)) * 2.0;
    double wb_gbps = (wb_ms > 0.0f) ? (wb_bytes / (static_cast<double>(wb_ms) * 1.0e6)) : 0.0;
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    bool ok_wb = (h_mapped[0].y == kCanary && h_mapped[kVec4 + 1].y == kCanary && h_dirty_after == 0x0Bu);
    for (uint32_t i = 0; i < kVec4 && ok_wb; ++i) {
        ok_wb = (std::memcmp(&h_mapped[i + 1], &h_src[i], sizeof(uint4)) == 0);
    }
    std::printf("[%s] kv_writeback_dma_mapped_host canary_ok=%d dirty_after=0x%x roofline_ms=%.4f roofline_gbps=%.2f\n",
                ok_wb ? "PASS" : "FAIL", ok_wb ? 1 : 0, h_dirty_after, wb_ms, wb_gbps);

    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFreeHost(h_mapped));
    CUDA_CHECK(cudaFree(d_race_tags));
    CUDA_CHECK(cudaFree(d_pin_admit));
    CUDA_CHECK(cudaFree(d_pin_probe));
    CUDA_CHECK(cudaFree(d_dup_slots));
    CUDA_CHECK(cudaFree(d_bm));
    CUDA_CHECK(cudaFree(d_cnt));
    CUDA_CHECK(cudaFree(d_pslots));
    CUDA_CHECK(cudaFree(d_pblks));
    CUDA_CHECK(cudaFree(d_ok));
    CUDA_CHECK(cudaFree(d_tags));
    CUDA_CHECK(cudaFree(d_dirty));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return (ok_protect && ok_pin_dup && ok_promote && ok_wb) ? 0 : 1;
}
