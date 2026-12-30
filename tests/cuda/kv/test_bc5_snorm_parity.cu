// Scope: 5-pillar exhaustive parity proof for hardware BC5_SNORM TMU decoding via cudaReadModeNormalizedFloat.
// Targets: cudaChannelFormatKindSignedBlockCompressed5 texture unit (Mode 8 36/72/144, Mode 6 48/96, -128 clamp).
// Invariants: 0/524,288 bit-exact mismatches across all (r0, r1, idx) in [-128..127]^2 x [0..7] on both R & G channels,
//   Law 33 NaN poison + 256B OOB canaries, cudaEvent_t GB/s roofline pillar, and sabotage mutants catching naive formulas.
// Roofline: texture-memory-bound BC5_SNORM decode across 1024x1024 texels (1 MiB compressed, 8 MiB float2 output).
#include "test_common.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

static int g_failures = 0;

#define REQUIRE(cond, msg, ...)                                                \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n",                    \
                         __FILE__, __LINE__, ##__VA_ARGS__);                   \
            ++g_failures;                                                      \
            return;                                                            \
        }                                                                      \
    } while (0)

struct Bc5Block {
    int8_t r0;
    int8_t r1;
    uint8_t r_idx[6];
    int8_t g0;
    int8_t g1;
    uint8_t g_idx[6];
};
static_assert(sizeof(Bc5Block) == 16, "BC5 block must be 16 bytes");

static void pack_bc4_indices(uint8_t out_idx[6], const uint8_t idx16[16]) {
    uint64_t bits = 0ULL;
    for (int i = 0; i < 16; ++i) {
        bits |= (static_cast<uint64_t>(idx16[i] & 7u) << (i * 3));
    }
    for (int b = 0; b < 6; ++b) {
        out_idx[b] = static_cast<uint8_t>((bits >> (b * 8)) & 0xFFu);
    }
}

// Expand clamped SNORM8 endpoint e in [-127, 127] to hardware SNORM16 via round(e * 32767 / 127).
static int snorm8_to_snorm16(int e) {
    const int s = (e >= 0) ? 1 : -1;
    const int a = (e >= 0) ? e : -e;
    return s * ((a * 32767 + 63) / 127);
}

// Compute exact NVIDIA TMU hardware BC5_SNORM normalized float (Mode 8: 36/72/144, Mode 6: 48/96, -128 clamp).
// Optional toggles isolate single-defect sabotage mutants (-128 clamp, Mode 6 -1/+1).
static float bc4_snorm_hw_ref(int8_t raw0, int8_t raw1, int idx, bool clamp_m128 = true, bool mode6_ext = true) {
    const int e0 = (clamp_m128 && raw0 == -128) ? -127 : static_cast<int>(raw0);
    const int e1 = (clamp_m128 && raw1 == -128) ? -127 : static_cast<int>(raw1);
    const int s0 = snorm8_to_snorm16(e0);
    const int s1 = snorm8_to_snorm16(e1);
    const int diff = e1 - e0;
    int q = 0;
    if (e0 > e1) {
        // Mode 8 (8-entry palette): symmetric steps 36/72/144 in SNORM16 units.
        switch (idx & 7) {
            case 0: q = s0; break;
            case 1: q = s1; break;
            case 2: q = s0 + diff * 36; break;
            case 3: q = s0 + diff * 72; break;
            case 4: q = s1 - diff * 144; break;
            case 5: q = s0 + diff * 144; break;
            case 6: q = s1 - diff * 72; break;
            default: q = s1 - diff * 36; break;
        }
    } else {
        // Mode 6 (6-entry palette + exact -1.0 / +1.0): symmetric steps 48/96 in SNORM16 units.
        switch (idx & 7) {
            case 0: q = s0; break;
            case 1: q = s1; break;
            case 2: q = s0 + diff * 48; break;
            case 3: q = s0 + diff * 96; break;
            case 4: q = s1 - diff * 96; break;
            case 5: q = s1 - diff * 48; break;
            case 6: q = mode6_ext ? -32767 : (s0 + diff * 192); break;
            default: q = mode6_ext ? 32767 : (s1 - diff * 192); break;
        }
    }
    return static_cast<float>(q) / 32767.0f;
}

// Compute naive DXGI float reference (for sabotage contrast vs hardware TMU SNORM16 weights).
static float bc4_snorm_naive_dxgi(int8_t raw0, int8_t raw1, int idx) {
    const int e0 = (raw0 == -128) ? -127 : static_cast<int>(raw0);
    const int e1 = (raw1 == -128) ? -127 : static_cast<int>(raw1);
    const float f0 = static_cast<float>(e0) / 127.0f;
    const float f1 = static_cast<float>(e1) / 127.0f;
    if (e0 > e1) {
        switch (idx & 7) {
            case 0: return f0;
            case 1: return f1;
            default: {
                int k = idx - 1;
                return ((7 - k) * f0 + k * f1) / 7.0f;
            }
        }
    }
    switch (idx & 7) {
        case 0: return f0;
        case 1: return f1;
        case 6: return -1.0f;
        case 7: return 1.0f;
        default: {
            int k = idx - 1;
            return ((5 - k) * f0 + k * f1) / 5.0f;
        }
    }
}

struct Bc5TextureGuard {
    cudaTextureObject_t tex = 0;
    cudaArray_t arr = nullptr;
    ~Bc5TextureGuard() {
        if (tex) {
            (void)cudaDestroyTextureObject(tex);
            tex = 0;
        }
        if (arr) {
            (void)cudaFreeArray(arr);
            arr = nullptr;
        }
    }
};

__global__ __launch_bounds__(256)
void bc5_snorm_sample_all_kernel(
    cudaTextureObject_t tex,
    float2* __restrict__ out_rg,
    int32_t width,
    int32_t height)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) +
                      static_cast<int32_t>(threadIdx.y);
    if (x >= width || y >= height) return;
    const float2 v = tex2D<float2>(tex, static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f);
    out_rg[static_cast<size_t>(y) * width + x] = v;
}

static uint32_t float_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

static void run_bc5_snorm_proof(bool bench) {
    constexpr int32_t kBlocksX = 256;
    constexpr int32_t kBlocksY = 256;
    constexpr int32_t kTexW = kBlocksX * 4;
    constexpr int32_t kTexH = kBlocksY * 4;
    constexpr size_t kNumBlocks = static_cast<size_t>(kBlocksX) * kBlocksY;
    constexpr size_t kNumTexels = static_cast<size_t>(kTexW) * kTexH;

    std::vector<Bc5Block> host_blocks(kNumBlocks);
    uint8_t idx_pattern[16];
    for (int i = 0; i < 16; ++i) idx_pattern[i] = static_cast<uint8_t>(i & 7);

    // Pack all 256x256 (r0, r1) pairs in R and swapped (r1, r0) pairs in G.
    for (int by = 0; by < kBlocksY; ++by) {
        for (int bx = 0; bx < kBlocksX; ++bx) {
            Bc5Block& blk = host_blocks[static_cast<size_t>(by) * kBlocksX + bx];
            blk.r0 = static_cast<int8_t>(bx - 128);
            blk.r1 = static_cast<int8_t>(by - 128);
            blk.g0 = static_cast<int8_t>(by - 128);
            blk.g1 = static_cast<int8_t>(bx - 128);
            pack_bc4_indices(blk.r_idx, idx_pattern);
            pack_bc4_indices(blk.g_idx, idx_pattern);
        }
    }

    Bc5TextureGuard guard;
    cudaChannelFormatDesc desc = cudaCreateChannelDesc<cudaChannelFormatKindSignedBlockCompressed5>();
    CUDA_CHECK(cudaMallocArray(&guard.arr, &desc, static_cast<size_t>(kTexW), static_cast<size_t>(kTexH), 0));
    const size_t row_bytes = static_cast<size_t>(kBlocksX) * sizeof(Bc5Block);
    CUDA_CHECK(cudaMemcpy2DToArray(
        guard.arr, 0, 0, host_blocks.data(), row_bytes, row_bytes, static_cast<size_t>(kBlocksY),
        cudaMemcpyHostToDevice));

    cudaResourceDesc res_desc{};
    res_desc.resType = cudaResourceTypeArray;
    res_desc.res.array.array = guard.arr;

    cudaTextureDesc tex_desc{};
    tex_desc.addressMode[0] = cudaAddressModeClamp;
    tex_desc.addressMode[1] = cudaAddressModeClamp;
    tex_desc.filterMode = cudaFilterModePoint;
    tex_desc.readMode = cudaReadModeNormalizedFloat;
    tex_desc.normalizedCoords = 0;

    CUDA_CHECK(cudaCreateTextureObject(&guard.tex, &res_desc, &tex_desc, nullptr));

    law33::GuardedBuf<float2> d_out(kNumTexels);
    {
        float qnan = 0.0f;
        const uint32_t qnan_bits = law33::kPoisonNanF32;
        std::memcpy(&qnan, &qnan_bits, sizeof(qnan));
        std::vector<float2> poison(kNumTexels, make_float2(qnan, qnan));
        d_out.upload(poison);
        std::vector<float2> rb = d_out.download();
        REQUIRE(std::memcmp(rb.data(), poison.data(), poison.size() * sizeof(float2)) == 0,
                "Law 33 qNaN poison failed to land");
    }

    const dim3 block(32, 8, 1);
    const dim3 grid((kTexW + 31) / 32, (kTexH + 7) / 8, 1);
    bc5_snorm_sample_all_kernel<<<grid, block>>>(guard.tex, d_out.ptr(), kTexW, kTexH);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    REQUIRE(d_out.verify_canaries("bc5_snorm_out"), "OOB canary corrupted");
    std::vector<float2> host_out = d_out.download();

    // Check R & G hardware values across all 524,288 combinations.
    int64_t mismatches_hw = 0;
    int64_t mismatches_dxgi = 0;
    int64_t mismatches_no_clamp = 0;
    int64_t mismatches_no_m6_ext = 0;
    int64_t mismatches_rg_sym = 0;
    float max_abs_hw = 0.0f;
    float max_abs_dxgi = 0.0f;

    int printed = 0;
    for (int by = 0; by < kBlocksY; ++by) {
        const int8_t r1 = static_cast<int8_t>(by - 128);
        for (int bx = 0; bx < kBlocksX; ++bx) {
            const int8_t r0 = static_cast<int8_t>(bx - 128);
            for (int idx = 0; idx < 8; ++idx) {
                const int tx = idx & 3;
                const int ty = idx >> 2;
                const size_t t_off = static_cast<size_t>(by * 4 + ty) * kTexW + (bx * 4 + tx);
                const float got_r = host_out[t_off].x;
                const size_t g_off = static_cast<size_t>(bx * 4 + ty) * kTexW + (by * 4 + tx);
                const float got_g = host_out[g_off].y;
                if (float_bits(got_r) != float_bits(got_g)) {
                    ++mismatches_rg_sym;
                }

                const float ref_hw = bc4_snorm_hw_ref(r0, r1, idx, true, true);
                const float ref_dxgi = bc4_snorm_naive_dxgi(r0, r1, idx);
                const float ref_noclamp = bc4_snorm_hw_ref(r0, r1, idx, false, true);
                const float ref_nom6 = bc4_snorm_hw_ref(r0, r1, idx, true, false);

                const float err_hw = std::fabs(got_r - ref_hw);
                const float err_dxgi = std::fabs(got_r - ref_dxgi);
                if (err_hw > max_abs_hw) max_abs_hw = err_hw;
                if (err_dxgi > max_abs_dxgi) max_abs_dxgi = err_dxgi;

                if (float_bits(got_r) != float_bits(ref_hw)) {
                    ++mismatches_hw;
                    if (printed < 12) {
                        std::printf("  HW mismatch r0=%d r1=%d idx=%d got=%.9f(0x%08x, q=%.3f) ref=%.9f(0x%08x, q=%.3f)\n",
                                    (int)r0, (int)r1, idx, got_r, float_bits(got_r), got_r * 32767.0f,
                                    ref_hw, float_bits(ref_hw), ref_hw * 32767.0f);
                        ++printed;
                    }
                }
                if (float_bits(got_r) != float_bits(ref_dxgi)) ++mismatches_dxgi;
                if (float_bits(got_r) != float_bits(ref_noclamp)) ++mismatches_no_clamp;
                if (float_bits(got_r) != float_bits(ref_nom6)) ++mismatches_no_m6_ext;
            }
        }
    }

    // Also measure roofline bandwidth using law33::measure_roofline (cudaEvent_t timing).
    const double bytes_moved = static_cast<double>(kNumBlocks) * sizeof(Bc5Block) +
                               static_cast<double>(kNumTexels) * sizeof(float2);
    const int warmup = bench ? 5 : 2;
    const int iters = bench ? 30 : 8;
    const law33::RooflineMetrics rm = law33::measure_roofline(warmup, iters, bytes_moved, [&]() {
        bc5_snorm_sample_all_kernel<<<grid, block>>>(guard.tex, d_out.ptr(), kTexW, kTexH);
    });
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    bc5_snorm_sample_all_kernel<<<grid, block>>>(guard.tex, d_out.ptr(), kTexW, kTexH);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float single_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&single_ms, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));

    const bool ok = (mismatches_rg_sym == 0) && (mismatches_hw == 0) &&
                    (mismatches_dxgi > 0) && (mismatches_no_clamp > 0) &&
                    (mismatches_no_m6_ext > 0) && (rm.gbs > 0.0);
    law33::report_roofline("bc5_snorm_524288_parity", ok, max_abs_hw, 0.0, rm, "tmu-bw", g_failures);
    std::printf(
        "BC5_SNORM 524,288-state report: rg_sym_mm=%lld hw_exact_mm=%lld(max=%.3e) dxgi_mm=%lld(max=%.3e) noclamp_mm=%lld nom6_mm=%lld  bytes_moved=%.0f  single_ms=%.4f  %.4f ms  %.1f GB/s (%.1f%% HBM roof)\n",
        (long long)mismatches_rg_sym,
        (long long)mismatches_hw, max_abs_hw,
        (long long)mismatches_dxgi, max_abs_dxgi,
        (long long)mismatches_no_clamp,
        (long long)mismatches_no_m6_ext,
        bytes_moved, single_ms, rm.ms, rm.gbs, rm.pct_roof);

    REQUIRE(mismatches_rg_sym == 0, "R vs G channel symmetry mismatch (%lld)", (long long)mismatches_rg_sym);
    REQUIRE(mismatches_hw == 0, "BC5_SNORM hardware bit-exact mismatch (%lld, max=%.3e)", (long long)mismatches_hw, max_abs_hw);
    REQUIRE(mismatches_dxgi > 0, "Sabotage (naive DXGI formula) did not mismatch");
    REQUIRE(mismatches_no_clamp > 0, "Sabotage (-128 unclamped) did not mismatch");
    REQUIRE(mismatches_no_m6_ext > 0, "Sabotage (missing Mode 6 -1/+1) did not mismatch");
    REQUIRE(rm.gbs > 0.0, "Invalid roofline bandwidth %.3f GB/s", rm.gbs);
}

}  // namespace

int main(int argc, char** argv) {
    const TestArgs args = parse_test_args(argc, argv);
    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count <= 0) {
        std::fprintf(stderr, "FAIL: no CUDA device available\n");
        return 1;
    }
    law33::run_canary_self_test(g_failures);
    run_bc5_snorm_proof(args.bench);
    if (g_failures > 0) {
        std::fprintf(stderr, "FAIL: test_bc5_snorm_parity (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("ALL PASS: test_bc5_snorm_parity\n");
    return 0;
}
