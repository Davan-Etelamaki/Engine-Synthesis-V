// Scope: Real-dim CUDA proofs for Lamport -0.0 TP all-reduce, Pre-Ada E4M3x4->FP32, and XOR xxHash32 KV page hash.
// Targets: es_tp_lamport_init_buf_bf16, es_tp_lamport_allreduce_bf16, es_e4m3x4_to_f32, es_kv_page_xor_xxhash64.
// Invariants: Exact bit parity vs CPU oracles, host fault-release clean exit, all 256 E4M3 codes, NaN poison + 256B OOB.
#include "test_common.cuh"
#include "es_kernels/gdn.h"
#include <atomic>
#include <chrono>

namespace {

static uint16_t host_f32_to_bf16_bits(float v) {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    uint16_t bits = 0u;
    std::memcpy(&bits, &b, 2);
    return bits;
}

static float host_bf16_bits_to_f32(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Independent OCP FP8 E4M3FN CPU reference for all 256 byte values.
static float host_e4m3fn_to_f32(uint8_t b) {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp = (b >> 3) & 0xFu;
    const uint32_t mant = b & 0x7u;
    if (exp == 15u && mant == 7u) {
        return sign ? -std::numeric_limits<float>::quiet_NaN()
                    : std::numeric_limits<float>::quiet_NaN();
    }
    double val = 0.0;
    if (exp == 0u) {
        val = std::ldexp(static_cast<double>(mant), -9); // 2^(-6) * (mant / 8)
    } else {
        val = std::ldexp(1.0 + static_cast<double>(mant) / 8.0, static_cast<int>(exp) - 7);
    }
    return static_cast<float>(sign ? -val : val);
}

// Independent CPU reference for Order-Independent XOR xxHash32 KV Page Hash.
static uint32_t host_xxh32_rotl(uint32_t x, int r) {
    return (x << r) | (x >> (32 - r));
}

static uint32_t host_xxh32_avalanche(uint32_t h) {
    h ^= h >> 15;
    h *= 0x85EBCA77u;
    h ^= h >> 13;
    h *= 0xC2B2AE3Du;
    h ^= h >> 16;
    return h;
}

static uint32_t host_xxh32_mix_meta(uint32_t acc, uint32_t v) {
    acc += v * 0xC2B2AE3Du;
    acc = host_xxh32_rotl(acc, 17) * 0x27D4EB2Fu;
    return acc;
}

static uint64_t cpu_ref_kv_page_xor_xxhash64(
    const uint8_t* data,
    uint64_t page_bytes,
    uint32_t layer_id,
    uint32_t head_id,
    uint32_t page_idx,
    uint32_t kv_tag,
    uint32_t dtype_tag,
    bool reverse_order)
{
    const uint32_t n_lo = static_cast<uint32_t>(page_bytes & 0xFFFFFFFFull);
    const uint32_t n_hi = static_cast<uint32_t>(page_bytes >> 32);

    uint32_t s0 = 0x165667B1u;
    s0 = host_xxh32_mix_meta(s0, layer_id);
    s0 = host_xxh32_mix_meta(s0, head_id);
    s0 = host_xxh32_mix_meta(s0, page_idx);
    s0 = host_xxh32_mix_meta(s0, kv_tag);
    s0 = host_xxh32_mix_meta(s0, dtype_tag);
    s0 = host_xxh32_mix_meta(s0, n_lo);
    s0 = host_xxh32_mix_meta(s0, n_hi);
    const uint32_t seed_lo = host_xxh32_avalanche(s0);

    uint32_t s1 = 0x9E3779B1u ^ 0x27D4EB2Fu;
    s1 = host_xxh32_mix_meta(s1, n_hi);
    s1 = host_xxh32_mix_meta(s1, n_lo);
    s1 = host_xxh32_mix_meta(s1, dtype_tag);
    s1 = host_xxh32_mix_meta(s1, kv_tag);
    s1 = host_xxh32_mix_meta(s1, page_idx);
    s1 = host_xxh32_mix_meta(s1, head_id);
    s1 = host_xxh32_mix_meta(s1, layer_id);
    const uint32_t seed_hi = host_xxh32_avalanche(s1);

    const uint64_t full_words = page_bytes >> 2;
    const uint64_t rem_bytes = page_bytes & 3ull;
    const uint64_t total_words = full_words + (rem_bytes ? 1ull : 0ull);

    uint32_t acc_lo = 0u;
    uint32_t acc_hi = 0u;

    for (uint64_t step = 0; step < total_words; ++step) {
        const uint64_t idx = reverse_order ? (total_words - 1ull - step) : step;
        uint32_t word = 0u;
        const uint64_t bo = idx << 2;
        if (idx < full_words) {
            word = static_cast<uint32_t>(data[bo + 0]) |
                   (static_cast<uint32_t>(data[bo + 1]) << 8) |
                   (static_cast<uint32_t>(data[bo + 2]) << 16) |
                   (static_cast<uint32_t>(data[bo + 3]) << 24);
        } else {
            if (rem_bytes > 0) word |= static_cast<uint32_t>(data[bo + 0]);
            if (rem_bytes > 1) word |= static_cast<uint32_t>(data[bo + 1]) << 8;
            if (rem_bytes > 2) word |= static_cast<uint32_t>(data[bo + 2]) << 16;
        }
        const uint32_t idx32 = static_cast<uint32_t>(idx ^ (idx >> 32));
        acc_lo ^= host_xxh32_avalanche(word ^ (idx32 * 0x9E3779B1u + seed_lo));
        acc_hi ^= host_xxh32_avalanche(word ^ (idx32 * 0xC2B2AE3Du + seed_hi));
    }

    const uint32_t fin_lo = host_xxh32_avalanche(acc_lo ^ seed_lo);
    const uint32_t fin_hi = host_xxh32_avalanche(acc_hi ^ seed_hi);
    return (static_cast<uint64_t>(fin_hi) << 32) | static_cast<uint64_t>(fin_lo);
}

// ============================================================================
// Proof 1: Lamport Flag-Free (-0.0 / 0x8000) Double-Buffered TP All-Reduce
// ============================================================================
static void test_lamport_allreduce_multirank(
    const char* name,
    int32_t world_size,
    int32_t num_elems,
    int32_t num_steps,
    const TestArgs& args,
    int& fails)
{
    Xorshift32 rng(0x1A490001u ^ static_cast<uint32_t>(world_size * 97 + num_elems));

    std::vector<cudaStream_t> streams(world_size, nullptr);
    std::vector<law33::GuardedBuf<uint16_t>*> d_in(world_size, nullptr);
    std::vector<law33::GuardedBuf<uint16_t>*> d_out(world_size, nullptr);
    std::vector<law33::GuardedBuf<uint16_t>*> d_peer(world_size, nullptr);
    std::vector<uint16_t*> h_peer_ptrs(world_size, nullptr);

    const size_t staging_u16 = static_cast<size_t>(2) * world_size * num_elems;
    for (int32_t r = 0; r < world_size; ++r) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&streams[r], cudaStreamNonBlocking));
        d_in[r] = new law33::GuardedBuf<uint16_t>(num_elems);
        d_out[r] = new law33::GuardedBuf<uint16_t>(num_elems);
        d_peer[r] = new law33::GuardedBuf<uint16_t>(staging_u16);
        h_peer_ptrs[r] = d_peer[r]->ptr();
        ES_CHECK(es_tp_lamport_init_buf_bf16(d_peer[r]->ptr(), world_size, num_elems, reinterpret_cast<es_stream_t>(streams[r])));
    }
    uint16_t** d_peer_ptrs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_peer_ptrs, static_cast<size_t>(world_size) * sizeof(uint16_t*)));
    CUDA_CHECK(cudaMemcpy(d_peer_ptrs, h_peer_ptrs.data(),
                          static_cast<size_t>(world_size) * sizeof(uint16_t*),
                          cudaMemcpyHostToDevice));
    for (int32_t r = 0; r < world_size; ++r) CUDA_CHECK(cudaStreamSynchronize(streams[r]));

    bool all_ok = true;
    float max_err = 0.0f;

    // Run num_steps consecutive steps exercising double-buffer alternation (step & 1) and sentinel reset
    for (int32_t step = 0; step < num_steps; ++step) {
        std::vector<std::vector<uint16_t>> h_inputs(world_size, std::vector<uint16_t>(num_elems));
        for (int32_t r = 0; r < world_size; ++r) {
            for (int32_t i = 0; i < num_elems; ++i) {
                if (((i + r + step) % 17) == 0) {
                    h_inputs[r][i] = 0x8000u; // Explicit -0.0 injection to test sanitization!
                } else {
                    h_inputs[r][i] = host_f32_to_bf16_bits(rng.next_f32(-2.0f, 2.0f));
                }
            }
            d_in[r]->upload(h_inputs[r]);
            d_out[r]->poison_and_verify(static_cast<uint8_t>(step & 7));
        }

        // Fixed rank-order FP32 sum + single BF16 round CPU oracle
        std::vector<uint16_t> h_ref(num_elems);
        for (int32_t i = 0; i < num_elems; ++i) {
            float acc = 0.0f;
            for (int32_t r = 0; r < world_size; ++r) {
                uint16_t w = h_inputs[r][i];
                if (w == 0x8000u) w = 0x0000u;
                acc += host_bf16_bits_to_f32(w);
            }
            h_ref[i] = host_f32_to_bf16_bits(acc);
        }

        // Launch all ranks concurrently on independent streams
        for (int32_t r = 0; r < world_size; ++r) {
            ES_CHECK(es_tp_lamport_allreduce_bf16(
                d_in[r]->cptr(), d_out[r]->ptr(), d_peer_ptrs,
                nullptr, nullptr, r, world_size, num_elems, step, reinterpret_cast<es_stream_t>(streams[r])));
        }
        for (int32_t r = 0; r < world_size; ++r) {
            CUDA_CHECK(cudaStreamSynchronize(streams[r]));
        }

        // Verify bit-identical output across ALL ranks vs CPU oracle
        for (int32_t r = 0; r < world_size; ++r) {
            const auto got = d_out[r]->download();
            for (int32_t i = 0; i < num_elems; ++i) {
                if (got[i] != h_ref[i]) {
                    const float d = std::fabs(host_bf16_bits_to_f32(got[i]) - host_bf16_bits_to_f32(h_ref[i]));
                    if (d > max_err) max_err = d;
                    all_ok = false;
                }
            }
            all_ok &= d_in[r]->verify_canaries(name);
            all_ok &= d_out[r]->verify_canaries(name);
            all_ok &= d_peer[r]->verify_canaries(name);
        }
    }

    // Measure latency across double-buffered steps
    int32_t bench_step = num_steps;
    const double bytes = static_cast<double>(world_size) * num_elems * sizeof(uint16_t) * 2.0;
    const auto rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
        const int32_t s = bench_step++;
        for (int32_t r = 0; r < world_size; ++r) {
            ES_CHECK(es_tp_lamport_allreduce_bf16(
                d_in[r]->cptr(), d_out[r]->ptr(), d_peer_ptrs,
                nullptr, nullptr, r, world_size, num_elems, s, reinterpret_cast<es_stream_t>(streams[r])));
        }
        for (int32_t r = 0; r < world_size; ++r) {
            CUDA_CHECK(cudaStreamSynchronize(streams[r]));
        }
    });

    law33::report_roofline(name, all_ok, max_err, 0.0, rm, "lamport_allreduce_bf16", fails);

    CUDA_CHECK(cudaFree(d_peer_ptrs));
    for (int32_t r = 0; r < world_size; ++r) {
        CUDA_CHECK(cudaStreamDestroy(streams[r]));
        delete d_in[r];
        delete d_out[r];
        delete d_peer[r];
    }
}

static void test_lamport_host_fault_release(int& fails) {
    const int32_t world_size = 2;
    const int32_t num_elems = 1024;
    const size_t staging_u16 = static_cast<size_t>(2) * world_size * num_elems;

    law33::GuardedBuf<uint16_t> d_in0(num_elems);
    law33::GuardedBuf<uint16_t> d_out0(num_elems);
    law33::GuardedBuf<uint16_t> d_peer0(staging_u16);
    law33::GuardedBuf<uint16_t> d_peer1(staging_u16);
    std::vector<uint16_t> h_in0(num_elems, host_f32_to_bf16_bits(1.25f));
    d_in0.upload(h_in0);
    d_out0.poison_and_verify(6);

    ES_CHECK(es_tp_lamport_init_buf_bf16(d_peer0.ptr(), world_size, num_elems, nullptr));
    ES_CHECK(es_tp_lamport_init_buf_bf16(d_peer1.ptr(), world_size, num_elems, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    uint16_t* h_ptrs[2] = {d_peer0.ptr(), d_peer1.ptr()};
    uint16_t** d_ptrs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ptrs, 2 * sizeof(uint16_t*)));
    CUDA_CHECK(cudaMemcpy(d_ptrs, h_ptrs, 2 * sizeof(uint16_t*), cudaMemcpyHostToDevice));

    // Host-mapped pinned fault_flag so host thread can release polling GPU kernel immediately.
    int32_t* h_fault_flag = nullptr;
    int32_t* d_fault_flag = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_fault_flag, sizeof(int32_t), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&d_fault_flag, h_fault_flag, 0));
    *h_fault_flag = 0;

    int32_t* d_fault_triggered = nullptr;
    CUDA_CHECK(cudaMalloc(&d_fault_triggered, sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_fault_triggered, 0, sizeof(int32_t)));

    cudaStream_t s0 = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));

    // Launch ONLY rank 0 (rank 1 intentionally absent -> rank 0 polls on 0x8000 until fault_flag != 0)
    ES_CHECK(es_tp_lamport_allreduce_bf16(
        d_in0.cptr(), d_out0.ptr(), d_ptrs,
        d_fault_flag, d_fault_triggered, 0, world_size, num_elems, 0, reinterpret_cast<es_stream_t>(s0)));

    // Trigger host fault-release after 5 ms
    std::thread releaser([h_fault_flag]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        __atomic_store_n(h_fault_flag, 1, __ATOMIC_RELEASE);
    });

    const auto t0 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaStreamSynchronize(s0));
    const auto t1 = std::chrono::steady_clock::now();
    releaser.join();

    int32_t triggered = 0;
    CUDA_CHECK(cudaMemcpy(&triggered, d_fault_triggered, sizeof(int32_t), cudaMemcpyDeviceToHost));
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const bool ok = (triggered == 1) && (ms < 2000.0) &&
                    d_in0.verify_canaries("fault_in") && d_out0.verify_canaries("fault_out") &&
                    d_peer0.verify_canaries("fault_p0") && d_peer1.verify_canaries("fault_p1");
    report_case("lamport_host_fault_release_clean_exit", ok, ok ? 0.0f : 1.0f, 0.0f,
                static_cast<float>(ms * 1000.0), 0.0, 0.0, fails);

    CUDA_CHECK(cudaStreamDestroy(s0));
    CUDA_CHECK(cudaFree(d_fault_triggered));
    CUDA_CHECK(cudaFreeHost(h_fault_flag));
    CUDA_CHECK(cudaFree(d_ptrs));
}

// ============================================================================
// Proof 2: Pre-Ada Branchless Exact E4M3x4 -> FP32 (All 256 Codes + Real-Dim)
// ============================================================================
static void test_e4m3x4_all256_and_realdim(const TestArgs& args, int& fails) {
    // Part A: Exhaustive all 256 codes (normals, subnormals, +/-0.0, +/-448.0, +/-NaN)
    std::vector<uint8_t> h_all(256);
    for (int i = 0; i < 256; ++i) h_all[i] = static_cast<uint8_t>(i);

    law33::GuardedBuf<uint8_t> d_all(256);
    law33::GuardedBuf<float> d_out_all(256);
    d_all.upload(h_all);
    d_out_all.poison_and_verify(1);

    ES_CHECK(es_e4m3x4_to_f32(d_all.cptr(), d_out_all.ptr(), 256, 1.0f, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto h_got_all = d_out_all.download();

    bool all256_ok = d_all.verify_canaries("e4m3_256") && d_out_all.verify_canaries("e4m3_256_out");
    float max_err_256 = 0.0f;
    for (int i = 0; i < 256; ++i) {
        const float ref = host_e4m3fn_to_f32(static_cast<uint8_t>(i));
        const float got = h_got_all[i];
        if (std::isnan(ref)) {
            if (!std::isnan(got)) all256_ok = false;
        } else {
            uint32_t rb = 0u, gb = 0u;
            std::memcpy(&rb, &ref, 4);
            std::memcpy(&gb, &got, 4);
            if (rb != gb) {
                all256_ok = false;
                const float d = std::fabs(got - ref);
                if (d > max_err_256) max_err_256 = d;
            }
        }
    }
    report_case("e4m3x4_to_f32_all_256_codes_exact", all256_ok, max_err_256, 0.0f, 0.0f, 0.0, 0.0, fails);

    // Part B: Real-dim tensor with non-multiple-of-4 tail + extra_scale + misalignment
    const int64_t n = 131075; // 32768*4 + 3 tail
    const float extra_scale = 0.375f;
    Xorshift32 rng(0xE4330001u);
    std::vector<uint8_t> h_in(static_cast<size_t>(n));
    std::vector<float> h_ref(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        uint8_t code = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        if ((code & 0x7Fu) == 0x7Fu) code = 0x7Eu; // Keep finite for rel_l2
        h_in[static_cast<size_t>(i)] = code;
        h_ref[static_cast<size_t>(i)] = host_e4m3fn_to_f32(code) * extra_scale;
    }

    law33::GuardedBuf<uint8_t> d_in(static_cast<size_t>(n), 1); // intentionally misaligned by 1 byte
    law33::GuardedBuf<float> d_out(static_cast<size_t>(n));
    d_in.upload(h_in);
    d_out.poison_and_verify(2);

    ES_CHECK(es_e4m3x4_to_f32(d_in.cptr(), d_out.ptr(), n, extra_scale, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto h_got = d_out.download();
    const ErrStats err = compute_err_f32(h_got.data(), h_ref.data(), static_cast<size_t>(n));
    const bool ok = d_in.verify_canaries("e4m3_real") && d_out.verify_canaries("e4m3_real_out") &&
                    (err.max_abs == 0.0f) && (err.rel_l2 == 0.0f);

    // Aligned benchmark
    law33::GuardedBuf<uint8_t> d_in_al(static_cast<size_t>(n));
    d_in_al.upload(h_in);
    const double bytes = static_cast<double>(n) * (sizeof(uint8_t) + sizeof(float));
    const auto rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
        ES_CHECK(es_e4m3x4_to_f32(d_in_al.cptr(), d_out.ptr(), n, extra_scale, nullptr));
    });
    law33::report_roofline("e4m3x4_to_f32_realdim_131075_misalign", ok, err.max_abs, err.rel_l2, rm, "e4m3x4_to_f32", fails);
}

// ============================================================================
// Proof 3: Order-Independent Two-Pass XOR xxHash32 KV Page Hash
// ============================================================================
static void test_kv_page_xor_xxhash64(const TestArgs& args, int& fails) {
    const int32_t num_pages = 32;
    const uint64_t page_bytes = 65536ull; // 64 KB real KV page
    const uint32_t layer_id = 19u;
    const uint32_t head_id = 5u;
    const uint32_t base_page_idx = 1024u;
    const uint32_t kv_tag = 1u;
    const uint32_t dtype_tag = 2u;

    Xorshift32 rng(0xAA551234u);
    std::vector<uint8_t> h_pages(static_cast<size_t>(num_pages) * page_bytes);
    for (uint8_t& b : h_pages) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);

    std::vector<uint64_t> ref_fwd(num_pages, 0ull);
    std::vector<uint64_t> ref_rev(num_pages, 0ull);
    for (int32_t p = 0; p < num_pages; ++p) {
        const uint8_t* ptr = h_pages.data() + static_cast<size_t>(p) * page_bytes;
        ref_fwd[p] = cpu_ref_kv_page_xor_xxhash64(
            ptr, page_bytes, layer_id, head_id, base_page_idx + static_cast<uint32_t>(p),
            kv_tag, dtype_tag, false);
        ref_rev[p] = cpu_ref_kv_page_xor_xxhash64(
            ptr, page_bytes, layer_id, head_id, base_page_idx + static_cast<uint32_t>(p),
            kv_tag, dtype_tag, true);
    }

    law33::GuardedBuf<uint8_t> d_pages(h_pages.size());
    law33::GuardedBuf<uint64_t> d_out(num_pages);
    law33::GuardedBuf<uint64_t> d_scratch(static_cast<size_t>(num_pages) * 64u);
    d_pages.upload(h_pages);

    const int32_t bpp_list[4] = {1, 4, 16, 64};
    bool order_ok = true;
    for (int32_t bpp : bpp_list) {
        d_out.poison_and_verify(static_cast<uint8_t>(bpp & 7));
        d_scratch.poison_and_verify(static_cast<uint8_t>((bpp + 1) & 7));
        ES_CHECK(es_kv_page_xor_xxhash64(
            d_pages.cptr(), d_out.ptr(), (bpp > 1) ? d_scratch.ptr() : nullptr,
            num_pages, page_bytes, layer_id, head_id, base_page_idx, kv_tag, dtype_tag,
            bpp, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto got = d_out.download();
        for (int32_t p = 0; p < num_pages; ++p) {
            if (got[p] != ref_fwd[p] || ref_fwd[p] != ref_rev[p]) {
                order_ok = false;
            }
        }
        order_ok &= d_pages.verify_canaries("kvhash_pages") &&
                    d_out.verify_canaries("kvhash_out") &&
                    d_scratch.verify_canaries("kvhash_scratch");
    }

    const double bytes = static_cast<double>(num_pages) * static_cast<double>(page_bytes);
    const auto rm = law33::measure_roofline(args.warmup, args.iters, bytes, [&]() {
        ES_CHECK(es_kv_page_xor_xxhash64(
            d_pages.cptr(), d_out.ptr(), d_scratch.ptr(),
            num_pages, page_bytes, layer_id, head_id, base_page_idx, kv_tag, dtype_tag,
            16, nullptr));
    });
    law33::report_roofline("kv_page_xor_xxhash64_order_invariance", order_ok, order_ok ? 0.0 : 1.0,
                           0.0, rm, "kv_xor_xxhash64", fails);

    // Odd byte-length tail & 1-bit metadata/payload avalanche sensitivity
    const uint64_t odd_lens[4] = {1ull, 3ull, 17ull, 4099ull};
    bool tail_and_meta_ok = true;
    for (uint64_t len : odd_lens) {
        std::vector<uint8_t> hb(static_cast<size_t>(len));
        for (uint8_t& b : hb) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        law33::GuardedBuf<uint8_t> db(static_cast<size_t>(len), 1);
        law33::GuardedBuf<uint64_t> dh(1);
        law33::GuardedBuf<uint64_t> ds(4);
        db.upload(hb);
        dh.poison_and_verify(3);
        ES_CHECK(es_kv_page_xor_xxhash64(db.cptr(), dh.ptr(), ds.ptr(), 1, len, 1, 2, 3, 4, 5, 4, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        const uint64_t got = dh.download()[0];
        const uint64_t ref = cpu_ref_kv_page_xor_xxhash64(hb.data(), len, 1, 2, 3, 4, 5, false);
        if (got != ref) tail_and_meta_ok = false;

        // Flip 1 bit in each metadata field and payload byte 0
        if (cpu_ref_kv_page_xor_xxhash64(hb.data(), len, 0u, 2u, 3u, 4u, 5u, false) == ref) tail_and_meta_ok = false;
        if (cpu_ref_kv_page_xor_xxhash64(hb.data(), len, 1u, 3u, 3u, 4u, 5u, false) == ref) tail_and_meta_ok = false;
        if (cpu_ref_kv_page_xor_xxhash64(hb.data(), len, 1u, 2u, 2u, 4u, 5u, false) == ref) tail_and_meta_ok = false;
        if (cpu_ref_kv_page_xor_xxhash64(hb.data(), len, 1u, 2u, 3u, 5u, 5u, false) == ref) tail_and_meta_ok = false;
        if (cpu_ref_kv_page_xor_xxhash64(hb.data(), len, 1u, 2u, 3u, 4u, 4u, false) == ref) tail_and_meta_ok = false;
        hb[0] ^= 0x01u;
        if (cpu_ref_kv_page_xor_xxhash64(hb.data(), len, 1, 2, 3, 4, 5, false) == ref) tail_and_meta_ok = false;
        tail_and_meta_ok &= db.verify_canaries("odd_b") && dh.verify_canaries("odd_h") && ds.verify_canaries("odd_s");
    }
    report_case("kv_page_xor_xxhash64_odd_tails_avalanche", tail_and_meta_ok,
                tail_and_meta_ok ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fails);

    // Invalid-arg fail-closed guards across all entry points
    bool guards_ok = true;
    guards_ok &= (es_tp_lamport_init_buf_bf16(nullptr, 2, 16, nullptr) == ES_ERR_INVALID_ARG);
    guards_ok &= (es_tp_lamport_init_buf_bf16(reinterpret_cast<uint16_t*>(d_pages.ptr()), 9, 16, nullptr) == ES_ERR_INVALID_ARG);
    guards_ok &= (es_tp_lamport_allreduce_bf16(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 2, 16, 0, nullptr) == ES_ERR_INVALID_ARG);
    guards_ok &= (es_e4m3x4_to_f32(nullptr, nullptr, 16, 1.0f, nullptr) == ES_ERR_INVALID_ARG);
    guards_ok &= (es_e4m3x4_to_f32(d_pages.cptr(), reinterpret_cast<float*>(d_out.ptr()), 0, 1.0f, nullptr) == ES_ERR_INVALID_ARG);
    guards_ok &= (es_kv_page_xor_xxhash64(d_pages.cptr(), d_out.ptr(), nullptr, 1, 64, 0, 0, 0, 0, 0, 4, nullptr) == ES_ERR_INVALID_ARG);
    guards_ok &= (es_kv_page_xor_xxhash64(d_pages.cptr(), d_out.ptr(), nullptr, 0, 64, 0, 0, 0, 0, 0, 1, nullptr) == ES_ERR_INVALID_ARG);
    report_case("tp_lamport_e4m3_kvhash_invalid_arg_guards", guards_ok, guards_ok ? 0.0f : 1.0f,
                0.0f, 0.0f, 0.0, 0.0, fails);
}

} // namespace

int main(int argc, char** argv) {
    const TestArgs args = parse_test_args(argc, argv);
    int fails = 0;

    law33::run_canary_self_test(fails);

    test_lamport_allreduce_multirank("lamport_allreduce_tp4_4096_4steps", 4, 4096, 4, args, fails);
    test_lamport_allreduce_multirank("lamport_allreduce_tp2_16384_4steps", 2, 16384, 4, args, fails);
    test_lamport_host_fault_release(fails);

    test_e4m3x4_all256_and_realdim(args, fails);
    test_kv_page_xor_xxhash64(args, fails);

    std::printf("\n=== TP LAMPORT + E4M3 + KV XOR XXHASH64 PROOF: %s (fails=%d) ===\n",
                fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
