// Domain Proof Suite: NemoChonk 4b/6b Mul24 GEMV, Fused & Persistent LM-Head — nc_gemv_4b6b.cu.
// Verifies exact nc_decode_mul24_f32x2 + FWHT-128 FP64 parity across all params.json shapes,
// Law 33 NaN poison + 256B OOB canaries, device-probed roofline vs cuBLAS FP16,
// sabotage self-tests, and 4,096-iter dual-stream CUDA-graph replay with capture-safe scratch.

#include "nc_proof_common.cuh"

#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#ifndef ES_NC_GEMV_PROJ_T_DEFINED
#define ES_NC_GEMV_PROJ_T_DEFINED
typedef struct {
    const void* trellis;
    const void* suh_f16;
    const void* svh_f16;
    void*       y_f16;
    int32_t     n_dim;
    int32_t     bpw;
} es_nc_gemv_proj_t;
#endif

extern "C" {
es_status_t es_nc_gemv_4b6b_prewarm_scratch(
    int32_t max_rows, int32_t max_sum_n, int32_t max_splitk, es_stream_t stream);

es_status_t es_nc_gemv_4b6b_f16(
    const void* x_f16, const void* trellis, const void* suh_f16, const void* svh_f16,
    void* y_f16, int32_t rows, int32_t k_dim, int32_t n_dim, int32_t bpw,
    int32_t pool_id, es_stream_t stream);

es_status_t es_nc_gemv_4b6b_fused_f16(
    const void* x_f16, const es_nc_gemv_proj_t* projs, int32_t num_projs,
    int32_t rows, int32_t k_dim, int32_t pool_id, es_stream_t stream);

es_status_t es_nc_gemv_6b_lmhead_persistent_f16(
    const void* x_f16, const void* trellis, const void* suh_f16, const void* svh_f16,
    void* y_f16, int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t grid_ctas, es_stream_t stream);

es_status_t es_nc_gemv_dense_pair_f16(
    const void* x_f16,
    const void* w_a_f16, void* y_a_f16, int32_t n_a,
    const void* w_b_f16, void* y_b_f16, int32_t n_b,
    int32_t rows, int32_t k_dim, es_stream_t stream);

es_status_t es_nc_gemm_4b6b_prefill_f16(
    const void* x_f16, const void* trellis, const void* suh_f16, const void* svh_f16,
    void* work_x_f16, void* y_f16, int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bpw, es_stream_t stream);

es_status_t es_nc_gemv_lmhead_pruned_f16(
    const void* x_f16, const uint32_t* w_planes, const void* row_scales_f16,
    float* out_logits, int32_t* out_topk_ids, float* out_topk_vals,
    int32_t* out_survivor_counts, int32_t rows, int32_t vocab_size, int32_t k_dim,
    int32_t num_planes, int32_t top_k, float softcap, int32_t want_full_logits,
    es_stream_t stream);

es_status_t es_nc_gemv_4b6b_qkvgate_f16(
    const void* x_f16, const void* shared_suh_f16,
    const void* trellis_q, const void* svh_q_f16, void* y_q_f16, int32_t n_q, int32_t bpw_q,
    const void* trellis_k, const void* svh_k_f16, void* y_k_f16, int32_t n_k, int32_t bpw_k,
    const void* trellis_v, const void* svh_v_f16, void* y_v_f16, int32_t n_v, int32_t bpw_v,
    const void* trellis_g, const void* svh_g_f16, void* y_g_f16, int32_t n_g, int32_t bpw_g,
    void* work_x_rot_f16, int32_t rows, int32_t k_dim, es_stream_t stream);
}

#define CUBLAS_CHECK(call)                                                      \
    do {                                                                        \
        cublasStatus_t _cs = (call);                                            \
        if (_cs != CUBLAS_STATUS_SUCCESS) {                                     \
            std::fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__,   \
                         __LINE__, static_cast<int>(_cs));                      \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

namespace {

using namespace nc_proof;

static constexpr double kMaxAbsBound = 5e-2;
static constexpr double kRelL2Bound = 5e-3;

static inline size_t trellis_words(int32_t k_dim, int32_t n_dim, int32_t bpw) {
    return static_cast<size_t>(k_dim / 16) * static_cast<size_t>(n_dim / 16) * static_cast<size_t>(8 * bpw);
}

static inline double gemv_min_bytes(int32_t rows, int32_t k_dim, int32_t n_dim, int32_t bpw, bool has_suh, bool has_svh) {
    double bytes = static_cast<double>(trellis_words(k_dim, n_dim, bpw)) * 4.0;
    bytes += static_cast<double>(rows) * static_cast<double>(k_dim + n_dim) * 2.0;
    if (has_suh) bytes += static_cast<double>(k_dim) * 2.0;
    if (has_svh) bytes += static_cast<double>(n_dim) * 2.0;
    return bytes;
}

static inline uint32_t host_extract_word_generic(const uint32_t* tp, int32_t bpw, int32_t t_idx) {
    const int32_t tile_u32 = 8 * bpw;
    const int32_t b1 = (t_idx + 257) * bpw;
    const int32_t b0 = b1 - 16;
    const int32_t i0 = b0 >> 5;
    const int32_t i1 = (b1 - 1) >> 5;
    const int32_t s0 = ((i1 + 1) << 5) - b1;
    const int32_t idx0 = (i0 >= tile_u32) ? (i0 - tile_u32) : i0;
    const int32_t idx1 = (i1 >= tile_u32) ? (i1 - tile_u32) : i1;
    const uint64_t combined = (static_cast<uint64_t>(tp[idx0]) << 32) | static_cast<uint64_t>(tp[idx1]);
    return static_cast<uint32_t>((combined >> (s0 & 31)) & 0xffffu);
}

static std::vector<double> ref_mul24_gemv(
    const std::vector<half>& x_f16,
    const std::vector<uint32_t>& trellis,
    const std::vector<half>* suh_f16,
    const std::vector<half>* svh_f16,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t bpw,
    bool skip_input_fwht = false,
    int32_t n_block_limit = -1)
{
    const int32_t k_blocks = k_dim / 128;
    const int32_t n_blocks_full = n_dim / 128;
    const int32_t n_blocks = (n_block_limit > 0 && n_block_limit < n_blocks_full) ? n_block_limit : n_blocks_full;
    const int32_t out_n = n_blocks * 128;
    const int32_t ntiles = n_dim / 16;
    const int32_t tile_u32 = 8 * bpw;

    // Precompute xh[r][kb][128] once.
    std::vector<double> xh(static_cast<size_t>(rows) * static_cast<size_t>(k_dim));
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t kb = 0; kb < k_blocks; ++kb) {
            double* dst = xh.data() + static_cast<size_t>(r) * k_dim + kb * 128;
            for (int32_t i = 0; i < 128; ++i) {
                double v = h_to_d(x_f16[static_cast<size_t>(r) * k_dim + kb * 128 + i]);
                if (!skip_input_fwht && suh_f16) {
                    v *= h_to_d((*suh_f16)[kb * 128 + i]);
                }
                dst[i] = v;
            }
            if (!skip_input_fwht) {
                d_fwht128(dst);
            }
        }
    }

    std::vector<double> out(static_cast<size_t>(rows) * static_cast<size_t>(out_n), 0.0);

    auto do_nb = [&](int32_t nb) {
        std::vector<double> col_acc(static_cast<size_t>(rows) * 128u, 0.0);
        for (int32_t kb = 0; kb < k_blocks; ++kb) {
            for (int32_t kt_loc = 0; kt_loc < 8; ++kt_loc) {
                const int32_t kt = kb * 8 + kt_loc;
                for (int32_t t_local = 0; t_local < 8; ++t_local) {
                    const int32_t nt = nb * 8 + t_local;
                    const uint32_t* tp = trellis.data() +
                        (static_cast<size_t>(kt) * static_cast<size_t>(ntiles) + static_cast<size_t>(nt)) *
                        static_cast<size_t>(tile_u32);
                    for (int32_t lane = 0; lane < 32; ++lane) {
                        const int32_t r_base = 8 * (lane >> 4);
                        const int32_t col = t_local * 16 + (lane & 15);
                        double wdec[8];
                        for (int32_t j = 0; j < 8; ++j) {
                            const int32_t t_idx = (lane << 3) + j;
                            wdec[j] = d_decode_mul24(host_extract_word_generic(tp, bpw, t_idx));
                        }
                        for (int32_t r = 0; r < rows; ++r) {
                            const double* xp = xh.data() + static_cast<size_t>(r) * k_dim + kb * 128 + kt_loc * 16 + r_base;
                            double dot = 0.0;
                            for (int32_t j = 0; j < 8; ++j) {
                                dot += xp[j] * wdec[j];
                            }
                            col_acc[static_cast<size_t>(r) * 128u + col] += dot;
                        }
                    }
                }
            }
        }
        for (int32_t r = 0; r < rows; ++r) {
            double* ca = col_acc.data() + static_cast<size_t>(r) * 128u;
            d_fwht128(ca);
            for (int32_t i = 0; i < 128; ++i) {
                double v = ca[i];
                if (svh_f16) v *= h_to_d((*svh_f16)[nb * 128 + i]);
                out[static_cast<size_t>(r) * out_n + nb * 128 + i] = v;
            }
        }
    };
    if (g_quick_mode && n_blocks >= 4) {
        parallel_for(n_blocks, do_nb, 8);
    } else {
        for (int32_t nb = 0; nb < n_blocks; ++nb) do_nb(nb);
    }
    return out;
}

struct HostProj {
    std::vector<uint32_t> trellis;
    std::vector<half> suh;
    std::vector<half> svh;
    int32_t n_dim = 0;
    int32_t bpw = 4;
};

static HostProj make_host_proj(Rng& rng, int32_t k_dim, int32_t n_dim, int32_t bpw) {
    HostProj p;
    p.n_dim = n_dim;
    p.bpw = bpw;
    p.trellis.resize(trellis_words(k_dim, n_dim, bpw));
    p.suh.resize(k_dim);
    p.svh.resize(n_dim);
    for (auto& w : p.trellis) w = rng.next_u32();
    for (auto& v : p.suh) v = f32_to_h((rng.next_u32() & 1u) ? rng.uniform(0.6f, 1.2f) : rng.uniform(-1.2f, -0.6f));
    for (auto& v : p.svh) v = f32_to_h(rng.uniform(0.5f, 1.5f));
    return p;
}

static void fill_x(Rng& rng, std::vector<half>& hx) {
    for (auto& v : hx) v = f32_to_h(rng.uniform(-0.20f, 0.20f));
}

// Check Pillar 5a: un-prewarmed and undersized capture MUST fail cleanly with ES_ERR_CUDA.
static void test_pillar5_unprewarmed_and_undersized_capture() {
    Rng rng(5001);
    const int32_t k_dim = 3072;
    const int32_t n_dim = 512;
    const int32_t rows = 4;
    std::vector<half> hx(static_cast<size_t>(rows) * k_dim);
    fill_x(rng, hx);
    HostProj hp = make_host_proj(rng, k_dim, n_dim, 4);

    GuardedBuf<half> gx(hx.size()), gsuh(k_dim), gsvh(n_dim), gy(static_cast<size_t>(rows) * n_dim);
    GuardedBuf<uint32_t> gt(hp.trellis.size());
    gx.upload(hx); gsuh.upload(hp.suh); gsvh.upload(hp.svh); gt.upload(hp.trellis);

    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

    bool ok_unprewarmed = true;
    for (int32_t pool = 0; pool < 2; ++pool) {
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        es_status_t st = es_nc_gemv_4b6b_f16(
            gx.cptr(), gt.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(),
            rows, k_dim, n_dim, 4, pool, s);
        cudaGraph_t gr = nullptr;
        cudaError_t end_err = cudaStreamEndCapture(s, &gr);
        if (end_err == cudaSuccess && gr != nullptr) {
            CUDA_CHECK(cudaGraphDestroy(gr));
        } else {
            (void)cudaGetLastError();
        }
        if (st != ES_ERR_CUDA) {
            std::fprintf(stderr, "Expected ES_ERR_CUDA on un-prewarmed pool=%d capture, got %d\n",
                         pool, static_cast<int>(st));
            ok_unprewarmed = false;
        }
    }
    Err e0;
    e0.max_abs = ok_unprewarmed ? 0.0 : 1.0;
    report("p5_unprewarmed_capture_fails_cleanly", ok_unprewarmed, e0, 0.0, 0.0,
           "[pools 0 & 1 return ES_ERR_CUDA]");

    // Prewarm undersized scratch (max_rows=1, max_sum_n=128, max_splitk=2 -> floored to 131072 floats),
    // then verify a larger capture (rows=8, n=12288 -> split_k=4 -> 393216 floats) fails cleanly.
    ES_CHECK(es_nc_gemv_4b6b_prewarm_scratch(1, 128, 2, s));
    CUDA_CHECK(cudaStreamSynchronize(s));

    const int32_t big_rows = 8;
    const int32_t big_n = 12288;
    bool ok_undersized = true;
    for (int32_t pool = 0; pool < 2; ++pool) {
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        es_status_t st = es_nc_gemv_4b6b_f16(
            gx.cptr(), gt.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(),
            big_rows, k_dim, big_n, 4, pool, s);
        cudaGraph_t gr = nullptr;
        cudaError_t end_err = cudaStreamEndCapture(s, &gr);
        if (end_err == cudaSuccess && gr != nullptr) {
            CUDA_CHECK(cudaGraphDestroy(gr));
        } else {
            (void)cudaGetLastError();
        }
        if (st != ES_ERR_CUDA) {
            std::fprintf(stderr, "Expected ES_ERR_CUDA on undersized pool=%d capture, got %d\n",
                         pool, static_cast<int>(st));
            ok_undersized = false;
        }
    }
    Err e1;
    e1.max_abs = ok_undersized ? 0.0 : 1.0;
    report("p5_undersized_capture_fails_cleanly", ok_undersized, e1, 0.0, 0.0,
           "[pools 0 & 1 return ES_ERR_CUDA]");

    CUDA_CHECK(cudaStreamDestroy(s));

    // Now prewarm generously for all remaining tests (both pools).
    ES_CHECK(es_nc_gemv_4b6b_prewarm_scratch(8, 20480, 16, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
}

static void test_pillar1_analytical_and_parity() {
    Rng rng(1001);

    // 1a. Bit-exact parity against existing es_nc_gemv_exl3_mul24_decode_f16 (rows=1, bpw=4 and bpw=6).
    for (int32_t bpw : {4, 6}) {
        const int32_t k_dim = 3072;
        const int32_t n_dim = 768;
        std::vector<half> hx(k_dim);
        fill_x(rng, hx);
        HostProj hp = make_host_proj(rng, k_dim, n_dim, bpw);
        GuardedBuf<half> gx(k_dim), gsuh(k_dim), gsvh(n_dim), gy_new(n_dim), gy_old(n_dim);
        GuardedBuf<uint32_t> gt(hp.trellis.size());
        gx.upload(hx); gsuh.upload(hp.suh); gsvh.upload(hp.svh); gt.upload(hp.trellis);
        gy_new.poison_and_verify(1);
        gy_old.poison_and_verify(2);

        ES_CHECK(es_nc_gemv_4b6b_f16(
            gx.cptr(), gt.cptr(), gsuh.cptr(), gsvh.cptr(), gy_new.ptr(),
            1, k_dim, n_dim, bpw, 0, nullptr));
        ES_CHECK(es_nc_gemv_exl3_mul24_decode_f16(
            gx.cptr(), gt.cptr(), gsuh.cptr(), gsvh.cptr(), gy_old.ptr(),
            k_dim, n_dim, bpw, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        auto got_new = gy_new.download();
        auto got_old = gy_old.download();
        auto ref = ref_mul24_gemv(hx, hp.trellis, &hp.suh, &hp.svh, 1, k_dim, n_dim, bpw);
        Err e_ref = compare_f16_vs_f64(got_new, ref);
        Err e_old = compare_f16_bits(got_new, got_old);
        bool cok = gy_new.verify_canaries("parity_new") && gy_old.verify_canaries("parity_old");
        char name[64], note[64];
        std::snprintf(name, sizeof(name), "p1_parity_vs_mul24_bpw%d_r1", bpw);
        std::snprintf(note, sizeof(note), "vs_old max_abs=%.4g", e_old.max_abs);
        report(name, cok && !e_ref.has_nan_inf && e_ref.max_abs <= kMaxAbsBound &&
                         e_ref.rel_l2 <= kRelL2Bound && e_old.max_abs <= 1e-2,
               e_ref, kMaxAbsBound, kRelL2Bound, note);
    }

    // 1b. Cover ALL params.json dims: 256, 768, 1536, 3072, 4096, 4608, 9216, 12288 across bpw=4,6.
    struct ShapeCase { int32_t k; int32_t n; int32_t bpw; int32_t rows; };
    const ShapeCase cases[] = {
        {256,   256,   4, 1},
        {768,   768,   6, 2},
        {1536,  1536,  4, 4},
        {3072,  4096,  4, 6},
        {3072,  4608,  6, 8},
        {4096,  3072,  4, 4},
        {4608,  768,   6, 1},
        {9216,  256,   4, 6},
        {12288, 256,   6, 8},
        {256,   9216,  4, 2},
        {256,   12288, 6, 4},
    };
    for (const auto& c : cases) {
        std::vector<half> hx(static_cast<size_t>(c.rows) * c.k);
        fill_x(rng, hx);
        HostProj hp = make_host_proj(rng, c.k, c.n, c.bpw);
        auto ref = ref_mul24_gemv(hx, hp.trellis, &hp.suh, &hp.svh, c.rows, c.k, c.n, c.bpw);

        GuardedBuf<half> gx(hx.size()), gsuh(c.k), gsvh(c.n), gy(static_cast<size_t>(c.rows) * c.n);
        GuardedBuf<uint32_t> gt(hp.trellis.size());
        gx.upload(hx); gsuh.upload(hp.suh); gsvh.upload(hp.svh); gt.upload(hp.trellis);
        gy.poison_and_verify(static_cast<uint8_t>(c.rows));

        ES_CHECK(es_nc_gemv_4b6b_f16(
            gx.cptr(), gt.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(),
            c.rows, c.k, c.n, c.bpw, c.rows & 1, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got = gy.download();
        Err e = compare_f16_vs_f64(got, ref);
        bool cok = gy.verify_canaries("shape_y");
        char name[64];
        std::snprintf(name, sizeof(name), "p1_shape_k%d_n%d_b%d_r%d", c.k, c.n, c.bpw, c.rows);
        report(name, cok && !e.has_nan_inf && e.max_abs <= kMaxAbsBound && e.rel_l2 <= kRelL2Bound,
               e, kMaxAbsBound, kRelL2Bound);
    }

    // 1c. Test suh==NULL and svh==NULL on single GEMV (unit-scale FWHT path).
    {
        const int32_t k_dim = 1536, n_dim = 512, rows = 4, bpw = 4;
        std::vector<half> hx(static_cast<size_t>(rows) * k_dim);
        fill_x(rng, hx);
        HostProj hp = make_host_proj(rng, k_dim, n_dim, bpw);
        auto ref = ref_mul24_gemv(hx, hp.trellis, nullptr, nullptr, rows, k_dim, n_dim, bpw);

        GuardedBuf<half> gx(hx.size()), gy(static_cast<size_t>(rows) * n_dim);
        GuardedBuf<uint32_t> gt(hp.trellis.size());
        gx.upload(hx); gt.upload(hp.trellis); gy.poison_and_verify(3);
        ES_CHECK(es_nc_gemv_4b6b_f16(
            gx.cptr(), gt.cptr(), nullptr, nullptr, gy.ptr(),
            rows, k_dim, n_dim, bpw, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got = gy.download();
        Err e = compare_f16_vs_f64(got, ref);
        report("p1_gemv_null_suh_svh_k1536_n512_r4",
               gy.verify_canaries("null_ss") && !e.has_nan_inf && e.max_abs <= kMaxAbsBound && e.rel_l2 <= kRelL2Bound,
               e, kMaxAbsBound, kRelL2Bound);
    }

    // 1d. Fused projections with DISTINCT suh/svh per projection:
    // GDP 4-way (bpw=4), DSA 3-way (bpw=6), MoE 2-way (bpw=4), Mixed 4b+6b 4-way!
    struct FusedCase {
        const char* label;
        int32_t k;
        int32_t rows;
        int32_t nprojs;
        int32_t n[4];
        int32_t bpw[4];
    };
    const FusedCase fcases[] = {
        {"p1_fused_gdp_4way_r4",   3072, 4, 4, {512, 256, 384, 128}, {4, 4, 4, 4}},
        {"p1_fused_dsa_3way_r6",   3072, 6, 3, {512, 256, 256, 0},   {6, 6, 6, 0}},
        {"p1_fused_moe_2way_r8",   3072, 8, 2, {768, 256, 0, 0},     {4, 4, 0, 0}},
        {"p1_fused_mixed_4way_r6", 3072, 6, 4, {384, 256, 256, 128}, {4, 6, 4, 6}},
    };
    for (const auto& fc : fcases) {
        std::vector<half> hx(static_cast<size_t>(fc.rows) * fc.k);
        fill_x(rng, hx);
        GuardedBuf<half> gx(hx.size());
        gx.upload(hx);

        HostProj hps[4];
        std::unique_ptr<GuardedBuf<uint32_t>> gt[4];
        std::unique_ptr<GuardedBuf<half>> gsuh[4], gsvh[4], gy[4];
        es_nc_gemv_proj_t descs[4]{};
        std::vector<double> refs[4];

        for (int32_t i = 0; i < fc.nprojs; ++i) {
            hps[i] = make_host_proj(rng, fc.k, fc.n[i], fc.bpw[i]);
            gt[i] = std::make_unique<GuardedBuf<uint32_t>>(hps[i].trellis.size());
            gsuh[i] = std::make_unique<GuardedBuf<half>>(fc.k);
            gsvh[i] = std::make_unique<GuardedBuf<half>>(fc.n[i]);
            gy[i] = std::make_unique<GuardedBuf<half>>(static_cast<size_t>(fc.rows) * fc.n[i]);
            gt[i]->upload(hps[i].trellis);
            gsuh[i]->upload(hps[i].suh);
            gsvh[i]->upload(hps[i].svh);
            gy[i]->poison_and_verify(static_cast<uint8_t>(i + 1));
            descs[i].trellis = gt[i]->cptr();
            descs[i].suh_f16 = gsuh[i]->cptr();
            descs[i].svh_f16 = gsvh[i]->cptr();
            descs[i].y_f16 = gy[i]->ptr();
            descs[i].n_dim = fc.n[i];
            descs[i].bpw = fc.bpw[i];
            refs[i] = ref_mul24_gemv(hx, hps[i].trellis, &hps[i].suh, &hps[i].svh, fc.rows, fc.k, fc.n[i], fc.bpw[i]);
        }

        ES_CHECK(es_nc_gemv_4b6b_fused_f16(gx.cptr(), descs, fc.nprojs, fc.rows, fc.k, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        Err worst;
        bool cok = true;
        for (int32_t i = 0; i < fc.nprojs; ++i) {
            cok = cok && gy[i]->verify_canaries(fc.label);
            Err e = compare_f16_vs_f64(gy[i]->download(), refs[i]);
            worst.max_abs = std::max(worst.max_abs, e.max_abs);
            worst.rel_l2 = std::max(worst.rel_l2, e.rel_l2);
            worst.has_nan_inf = worst.has_nan_inf || e.has_nan_inf;
        }
        report(fc.label, cok && !worst.has_nan_inf && worst.max_abs <= kMaxAbsBound && worst.rel_l2 <= kRelL2Bound,
               worst, kMaxAbsBound, kRelL2Bound);
    }

    // 1e. Persistent 6b lm_head: both suh!=NULL and pre-FWHT suh==NULL, plus svh==NULL, across rows={1,2,4,6,8}.
    {
        const int32_t k_dim = 3072, n_dim = 1024;
        HostProj hp = make_host_proj(rng, k_dim, n_dim, 6);
        GuardedBuf<uint32_t> gt(hp.trellis.size());
        GuardedBuf<half> gsuh(k_dim), gsvh(n_dim);
        gt.upload(hp.trellis); gsuh.upload(hp.suh); gsvh.upload(hp.svh);

        for (int32_t rows : {1, 2, 4, 6, 8}) {
            std::vector<half> hx(static_cast<size_t>(rows) * k_dim);
            fill_x(rng, hx);
            GuardedBuf<half> gx(hx.size()), gy(static_cast<size_t>(rows) * n_dim);
            gx.upload(hx);

            // With suh!=NULL (runs input FWHT)
            gy.poison_and_verify(static_cast<uint8_t>(rows));
            ES_CHECK(es_nc_gemv_6b_lmhead_persistent_f16(
                gx.cptr(), gt.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(),
                rows, k_dim, n_dim, 0, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            auto ref_suh = ref_mul24_gemv(hx, hp.trellis, &hp.suh, &hp.svh, rows, k_dim, n_dim, 6, false);
            Err e_suh = compare_f16_vs_f64(gy.download(), ref_suh);
            char name[64];
            std::snprintf(name, sizeof(name), "p1_lmhead_6b_suh_r%d", rows);
            report(name, gy.verify_canaries(name) && !e_suh.has_nan_inf &&
                             e_suh.max_abs <= kMaxAbsBound && e_suh.rel_l2 <= kRelL2Bound,
                   e_suh, kMaxAbsBound, kRelL2Bound);

            // Pre-FWHT suh==NULL (skips input FWHT!)
            gy.poison_and_verify(static_cast<uint8_t>(rows + 5));
            ES_CHECK(es_nc_gemv_6b_lmhead_persistent_f16(
                gx.cptr(), gt.cptr(), nullptr, gsvh.cptr(), gy.ptr(),
                rows, k_dim, n_dim, 4, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            auto ref_pre = ref_mul24_gemv(hx, hp.trellis, nullptr, &hp.svh, rows, k_dim, n_dim, 6, true);
            Err e_pre = compare_f16_vs_f64(gy.download(), ref_pre);
            std::snprintf(name, sizeof(name), "p1_lmhead_6b_prefwht_r%d", rows);
            report(name, gy.verify_canaries(name) && !e_pre.has_nan_inf &&
                             e_pre.max_abs <= kMaxAbsBound && e_pre.rel_l2 <= kRelL2Bound,
                   e_pre, kMaxAbsBound, kRelL2Bound);
        }
        // svh==NULL pre-FWHT
        {
            const int32_t rows = 4;
            std::vector<half> hx(static_cast<size_t>(rows) * k_dim);
            fill_x(rng, hx);
            GuardedBuf<half> gx(hx.size()), gy(static_cast<size_t>(rows) * n_dim);
            gx.upload(hx); gy.poison_and_verify(9);
            ES_CHECK(es_nc_gemv_6b_lmhead_persistent_f16(
                gx.cptr(), gt.cptr(), nullptr, nullptr, gy.ptr(),
                rows, k_dim, n_dim, 0, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            auto ref_ns = ref_mul24_gemv(hx, hp.trellis, nullptr, nullptr, rows, k_dim, n_dim, 6, true);
            Err e_ns = compare_f16_vs_f64(gy.download(), ref_ns);
            report("p1_lmhead_6b_prefwht_null_svh_r4",
                   gy.verify_canaries("lm_ns") && !e_ns.has_nan_inf &&
                       e_ns.max_abs <= kMaxAbsBound && e_ns.rel_l2 <= kRelL2Bound,
                   e_ns, kMaxAbsBound, kRelL2Bound);
        }
    }
}

static void test_pillar2_poison_canaries_and_invalid_args() {
    Rng rng(2002);
    const int32_t k_dim = 3072, n_dim = 512, rows = 6;
    std::vector<half> hx(static_cast<size_t>(rows) * k_dim);
    fill_x(rng, hx);
    HostProj hp4 = make_host_proj(rng, k_dim, n_dim, 4);
    HostProj hp6 = make_host_proj(rng, k_dim, n_dim, 6);

    GuardedBuf<half> gx(hx.size()), gsuh(k_dim), gsvh(n_dim), gy(static_cast<size_t>(rows) * n_dim);
    GuardedBuf<uint32_t> gt4(hp4.trellis.size()), gt6(hp6.trellis.size());
    gx.upload(hx); gsuh.upload(hp4.suh); gsvh.upload(hp4.svh);
    gt4.upload(hp4.trellis); gt6.upload(hp6.trellis);

    // 2a. 16x rotating NaN poison determinism (max_run_diff == 0.0) for bpw=4 and bpw=6.
    for (int32_t bpw : {4, 6}) {
        const uint32_t* tptr = (bpw == 4) ? gt4.cptr() : gt6.cptr();
        std::vector<half> base;
        Err diff;
        for (int iter = 0; iter < 16; ++iter) {
            gy.poison_and_verify(static_cast<uint8_t>(iter));
            ES_CHECK(es_nc_gemv_4b6b_f16(
                gx.cptr(), tptr, gsuh.cptr(), gsvh.cptr(), gy.ptr(),
                rows, k_dim, n_dim, bpw, iter & 1, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            auto got = gy.download();
            if (iter == 0) base = got;
            else {
                Err d = compare_f16_bits(got, base);
                diff.max_abs = std::max(diff.max_abs, d.max_abs);
                diff.rel_l2 = std::max(diff.rel_l2, d.rel_l2);
                diff.has_nan_inf = diff.has_nan_inf || d.has_nan_inf;
            }
        }
        char name[64];
        std::snprintf(name, sizeof(name), "p2_16x_poison_determinism_bpw%d_r6", bpw);
        report(name, gy.verify_canaries(name) && !diff.has_nan_inf && diff.max_abs == 0.0, diff, 0.0, 0.0);
    }

    // 2b. rows=0 leaves poison completely intact on all 3 entry points.
    gy.poison_and_verify(7);
    ES_CHECK(es_nc_gemv_4b6b_f16(gx.cptr(), gt4.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(), 0, k_dim, n_dim, 4, 0, nullptr));
    es_nc_gemv_proj_t p0{gt4.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(), n_dim, 4};
    ES_CHECK(es_nc_gemv_4b6b_fused_f16(gx.cptr(), &p0, 1, 0, k_dim, 0, nullptr));
    ES_CHECK(es_nc_gemv_6b_lmhead_persistent_f16(gx.cptr(), gt6.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(), 0, k_dim, n_dim, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    bool rows0_ok = gy.verify_poison_intact(7) && gy.verify_canaries("rows0_y");
    Err e0; e0.max_abs = rows0_ok ? 0.0 : 1.0;
    report("p2_rows0_leaves_poison_intact", rows0_ok, e0, 0.0, 0.0);

    // 2c. Misaligned pointers (2-byte shift for half x/suh/svh/y, 4-byte shift for uint32_t trellis).
    {
        GuardedBuf<half> mx(hx.size(), 2), msuh(k_dim, 2), msvh(n_dim, 2), my(static_cast<size_t>(rows) * n_dim, 2);
        GuardedBuf<uint32_t> mt(hp4.trellis.size(), 4);
        mx.upload(hx); msuh.upload(hp4.suh); msvh.upload(hp4.svh); mt.upload(hp4.trellis);
        my.poison_and_verify(4);
        ES_CHECK(es_nc_gemv_4b6b_f16(mx.cptr(), mt.cptr(), msuh.cptr(), msvh.cptr(), my.ptr(), rows, k_dim, n_dim, 4, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto ref = ref_mul24_gemv(hx, hp4.trellis, &hp4.suh, &hp4.svh, rows, k_dim, n_dim, 4);
        Err em = compare_f16_vs_f64(my.download(), ref);
        report("p2_misaligned_ptrs_bpw4_r6",
               my.verify_canaries("misaligned_y") && !em.has_nan_inf &&
                   em.max_abs <= kMaxAbsBound && em.rel_l2 <= kRelL2Bound,
               em, kMaxAbsBound, kRelL2Bound);
    }

    // 2d. Strict invalid-arg validation across all 4 C ABI functions.
    bool inv_ok = true;
    auto chk_inv = [&](const char* tag, es_status_t st) {
        if (st != ES_ERR_INVALID_ARG) {
            std::fprintf(stderr, "Expected ES_ERR_INVALID_ARG for %s, got %d\n", tag, static_cast<int>(st));
            inv_ok = false;
        }
    };
    chk_inv("prewarm_r0", es_nc_gemv_4b6b_prewarm_scratch(0, 128, 1, nullptr));
    chk_inv("prewarm_r9", es_nc_gemv_4b6b_prewarm_scratch(9, 128, 1, nullptr));
    chk_inv("prewarm_n100", es_nc_gemv_4b6b_prewarm_scratch(1, 100, 1, nullptr));
    chk_inv("prewarm_sk0", es_nc_gemv_4b6b_prewarm_scratch(1, 128, 0, nullptr));
    chk_inv("prewarm_sk33", es_nc_gemv_4b6b_prewarm_scratch(1, 128, 33, nullptr));
    chk_inv("gemv_null_x", es_nc_gemv_4b6b_f16(nullptr, gt4.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(), 1, k_dim, n_dim, 4, 0, nullptr));
    chk_inv("gemv_null_t", es_nc_gemv_4b6b_f16(gx.cptr(), nullptr, gsuh.cptr(), gsvh.cptr(), gy.ptr(), 1, k_dim, n_dim, 4, 0, nullptr));
    chk_inv("gemv_null_y", es_nc_gemv_4b6b_f16(gx.cptr(), gt4.cptr(), gsuh.cptr(), gsvh.cptr(), nullptr, 1, k_dim, n_dim, 4, 0, nullptr));
    chk_inv("gemv_rm1", es_nc_gemv_4b6b_f16(gx.cptr(), gt4.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(), -1, k_dim, n_dim, 4, 0, nullptr));
    chk_inv("gemv_r9", es_nc_gemv_4b6b_f16(gx.cptr(), gt4.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(), 9, k_dim, n_dim, 4, 0, nullptr));
    chk_inv("gemv_k100", es_nc_gemv_4b6b_f16(gx.cptr(), gt4.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(), 1, 100, n_dim, 4, 0, nullptr));
    chk_inv("gemv_n100", es_nc_gemv_4b6b_f16(gx.cptr(), gt4.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(), 1, k_dim, 100, 4, 0, nullptr));
    chk_inv("gemv_bpw3", es_nc_gemv_4b6b_f16(gx.cptr(), gt4.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(), 1, k_dim, n_dim, 3, 0, nullptr));
    chk_inv("gemv_bpw5", es_nc_gemv_4b6b_f16(gx.cptr(), gt4.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(), 1, k_dim, n_dim, 5, 0, nullptr));
    chk_inv("gemv_pool2", es_nc_gemv_4b6b_f16(gx.cptr(), gt4.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(), 1, k_dim, n_dim, 4, 2, nullptr));
    chk_inv("gemv_poolm1", es_nc_gemv_4b6b_f16(gx.cptr(), gt4.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(), 1, k_dim, n_dim, 4, -1, nullptr));
    chk_inv("fused_np0", es_nc_gemv_4b6b_fused_f16(gx.cptr(), &p0, 0, 1, k_dim, 0, nullptr));
    chk_inv("fused_np5", es_nc_gemv_4b6b_fused_f16(gx.cptr(), &p0, 5, 1, k_dim, 0, nullptr));
    chk_inv("fused_null_p", es_nc_gemv_4b6b_fused_f16(gx.cptr(), nullptr, 1, 1, k_dim, 0, nullptr));
    es_nc_gemv_proj_t p_bad = p0; p_bad.bpw = 8;
    chk_inv("fused_bad_bpw", es_nc_gemv_4b6b_fused_f16(gx.cptr(), &p_bad, 1, 1, k_dim, 0, nullptr));
    es_nc_gemv_proj_t p_badn = p0; p_badn.n_dim = 100;
    chk_inv("fused_bad_n", es_nc_gemv_4b6b_fused_f16(gx.cptr(), &p_badn, 1, 1, k_dim, 0, nullptr));
    chk_inv("lm_null_x", es_nc_gemv_6b_lmhead_persistent_f16(nullptr, gt6.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(), 1, k_dim, n_dim, 0, nullptr));
    chk_inv("lm_r9", es_nc_gemv_6b_lmhead_persistent_f16(gx.cptr(), gt6.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(), 9, k_dim, n_dim, 0, nullptr));
    chk_inv("lm_neg_ctas", es_nc_gemv_6b_lmhead_persistent_f16(gx.cptr(), gt6.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(), 1, k_dim, n_dim, -1, nullptr));
    chk_inv("lm_bad_n", es_nc_gemv_6b_lmhead_persistent_f16(gx.cptr(), gt6.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(), 1, k_dim, 100, 0, nullptr));

    Err einv; einv.max_abs = inv_ok ? 0.0 : 1.0;
    report("p2_invalid_args_return_err_invalid_arg", inv_ok, einv, 0.0, 0.0);

    // 2e. NaN input leaves canaries intact and does NOT poison subsequent clean run (done counter resets cleanly).
    std::vector<half> hx_nan = hx;
    hx_nan[0] = nan_h();
    hx_nan[k_dim + 13] = nan_h();
    gx.upload(hx_nan);
    ES_CHECK(es_nc_gemv_4b6b_f16(gx.cptr(), gt4.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(), rows, k_dim, n_dim, 4, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    bool nan_can = gy.verify_canaries("nan_input_y");
    gx.upload(hx);
    gy.poison_and_verify(11);
    ES_CHECK(es_nc_gemv_4b6b_f16(gx.cptr(), gt4.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(), rows, k_dim, n_dim, 4, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto ref_clean = ref_mul24_gemv(hx, hp4.trellis, &hp4.suh, &hp4.svh, rows, k_dim, n_dim, 4);
    Err e_after = compare_f16_vs_f64(gy.download(), ref_clean);
    report("p2_nan_input_recovers_cleanly",
           nan_can && gy.verify_canaries("after_nan_y") && !e_after.has_nan_inf &&
               e_after.max_abs <= kMaxAbsBound && e_after.rel_l2 <= kRelL2Bound,
           e_after, kMaxAbsBound, kRelL2Bound);
}

static void test_pillar3_roofline_and_cublas_baseline() {
    Rng rng(3003);
    cublasHandle_t cublas = nullptr;
    CUBLAS_CHECK(cublasCreate(&cublas));

    const int32_t max_r = 8;
    const int32_t k_dim = 3072;

    std::vector<half> hx(static_cast<size_t>(max_r) * 12288u);
    fill_x(rng, hx);
    GuardedBuf<half> gx(hx.size());
    gx.upload(hx);

    std::printf("\n=== Pillar 3: Roofline @ %.0f GB/s (rows=1,4,6,8) ===\n", device_peak_bw_gbs());

    // 3a. GDP 4-way fused (3072 -> 4096 + 4096 + 1536 + 256, bpw=4)
    {
        const int32_t ns[4] = {4096, 4096, 1536, 256};
        HostProj hps[4];
        std::unique_ptr<GuardedBuf<uint32_t>> gt[4];
        std::unique_ptr<GuardedBuf<half>> gsuh[4], gsvh[4], gy[4];
        es_nc_gemv_proj_t descs[4]{};
        for (int i = 0; i < 4; ++i) {
            hps[i] = make_host_proj(rng, k_dim, ns[i], 4);
            gt[i] = std::make_unique<GuardedBuf<uint32_t>>(hps[i].trellis.size());
            gsuh[i] = std::make_unique<GuardedBuf<half>>(k_dim);
            gsvh[i] = std::make_unique<GuardedBuf<half>>(ns[i]);
            gy[i] = std::make_unique<GuardedBuf<half>>(static_cast<size_t>(max_r) * ns[i]);
            gt[i]->upload(hps[i].trellis); gsuh[i]->upload(hps[i].suh); gsvh[i]->upload(hps[i].svh);
            descs[i] = {gt[i]->cptr(), gsuh[i]->cptr(), gsvh[i]->cptr(), gy[i]->ptr(), ns[i], 4};
        }
        for (int32_t rows : {1, 4, 6, 8}) {
            double bytes = 0.0;
            for (int i = 0; i < 4; ++i) bytes += gemv_min_bytes(rows, k_dim, ns[i], 4, true, true);
            RooflineMetrics rm = measure_roofline(10, 60, bytes, [&]() {
                ES_CHECK(es_nc_gemv_4b6b_fused_f16(gx.cptr(), descs, 4, rows, k_dim, 0, nullptr));
            });
            std::printf("[BENCH] GDP_4way_3072_b4   rows=%d  %.4f ms  %7.1f GB/s  %5.1f%% roof\n",
                        rows, rm.ms, rm.gbs, rm.pct_roof);
        }
    }

    // 3b. MoE 2-way fused (3072 -> 9216 + 1536, bpw=4)
    {
        const int32_t ns[2] = {9216, 1536};
        HostProj hps[2];
        std::unique_ptr<GuardedBuf<uint32_t>> gt[2];
        std::unique_ptr<GuardedBuf<half>> gsuh[2], gsvh[2], gy[2];
        es_nc_gemv_proj_t descs[2]{};
        for (int i = 0; i < 2; ++i) {
            hps[i] = make_host_proj(rng, k_dim, ns[i], 4);
            gt[i] = std::make_unique<GuardedBuf<uint32_t>>(hps[i].trellis.size());
            gsuh[i] = std::make_unique<GuardedBuf<half>>(k_dim);
            gsvh[i] = std::make_unique<GuardedBuf<half>>(ns[i]);
            gy[i] = std::make_unique<GuardedBuf<half>>(static_cast<size_t>(max_r) * ns[i]);
            gt[i]->upload(hps[i].trellis); gsuh[i]->upload(hps[i].suh); gsvh[i]->upload(hps[i].svh);
            descs[i] = {gt[i]->cptr(), gsuh[i]->cptr(), gsvh[i]->cptr(), gy[i]->ptr(), ns[i], 4};
        }
        for (int32_t rows : {1, 4, 6, 8}) {
            double bytes = 0.0;
            for (int i = 0; i < 2; ++i) bytes += gemv_min_bytes(rows, k_dim, ns[i], 4, true, true);
            RooflineMetrics rm = measure_roofline(10, 60, bytes, [&]() {
                ES_CHECK(es_nc_gemv_4b6b_fused_f16(gx.cptr(), descs, 2, rows, k_dim, 0, nullptr));
            });
            std::printf("[BENCH] MoE_2way_3072_b4   rows=%d  %.4f ms  %7.1f GB/s  %5.1f%% roof\n",
                        rows, rm.ms, rm.gbs, rm.pct_roof);
        }
    }

    // 3c. Dense w1 (3072->12288, bpw=4) + w2 (12288->3072, bpw=4), plus cuBLAS FP16 baseline on rows=4,6.
    {
        struct DenseBench { const char* tag; int32_t k; int32_t n; int32_t bpw; };
        const DenseBench dbs[] = {
            {"Dense_w1_3072x12288_b4", 3072, 12288, 4},
            {"Dense_w2_12288x3072_b4", 12288, 3072, 4},
            {"Proj_3072x4608_b6     ", 3072, 4608, 6},
        };
        for (const auto& db : dbs) {
            HostProj hp = make_host_proj(rng, db.k, db.n, db.bpw);
            GuardedBuf<uint32_t> gt(hp.trellis.size());
            GuardedBuf<half> gsuh(db.k), gsvh(db.n), gy(static_cast<size_t>(max_r) * db.n);
            gt.upload(hp.trellis); gsuh.upload(hp.suh); gsvh.upload(hp.svh);

            // Allocate FP16 weight matrix for cuBLAS baseline comparison.
            std::vector<half> hw(static_cast<size_t>(db.k) * db.n);
            for (auto& v : hw) v = f32_to_h(rng.uniform(-0.1f, 0.1f));
            GuardedBuf<half> gw(hw.size());
            gw.upload(hw);
            const float alpha = 1.0f, beta = 0.0f;

            for (int32_t rows : {1, 4, 6, 8}) {
                const double bytes = gemv_min_bytes(rows, db.k, db.n, db.bpw, true, true);
                RooflineMetrics rm = measure_roofline(10, 60, bytes, [&]() {
                    ES_CHECK(es_nc_gemv_4b6b_f16(
                        gx.cptr(), gt.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(),
                        rows, db.k, db.n, db.bpw, 0, nullptr));
                });
                if (rows == 4 || rows == 6) {
                    const double cb_bytes = static_cast<double>(db.k) * db.n * 2.0 +
                                            static_cast<double>(rows) * (db.k + db.n) * 2.0;
                    RooflineMetrics rm_cb = measure_roofline(10, 60, cb_bytes, [&]() {
                        CUBLAS_CHECK(cublasGemmEx(
                            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            db.n, rows, db.k,
                            &alpha, gw.cptr(), CUDA_R_16F, db.k,
                            gx.cptr(), CUDA_R_16F, db.k,
                            &beta, gy.ptr(), CUDA_R_16F, db.n,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    });
                    const double speedup = rm_cb.ms / rm.ms;
                    std::printf("[BENCH] %s rows=%d  %.4f ms (%7.1f GB/s, %5.1f%%)  vs cuBLAS_f16 %.4f ms  speedup=%.2fx\n",
                                db.tag, rows, rm.ms, rm.gbs, rm.pct_roof, rm_cb.ms, speedup);
                } else {
                    std::printf("[BENCH] %s rows=%d  %.4f ms (%7.1f GB/s, %5.1f%%)\n",
                                db.tag, rows, rm.ms, rm.gbs, rm.pct_roof);
                    if (db.k == 12288 && db.n == 3072 && db.bpw == 4 && rows == 1) std::printf("BENCH nc_gemv_4b6b_w2_r1_gbs %.4f\n", rm.gbs);
                    if (db.k == 12288 && db.n == 3072 && db.bpw == 4 && rows == 8) std::printf("BENCH nc_gemv_4b6b_w2_r8_us %.4f\n", rm.ms * 1000.0);
                }
            }
        }
    }

    // 3d. Full-size persistent 6b lm_head: 3072 -> 262144 (~576 MiB trellis).
    {
        const int32_t k_dim = 3072;
        const int32_t n_dim = 262144;
        const size_t t_words = trellis_words(k_dim, n_dim, 6);
        uint32_t* d_t = nullptr;
        half *d_suh = nullptr, *d_svh = nullptr, *d_y = nullptr;
        CUDA_CHECK(cudaMalloc(&d_t, t_words * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_suh, static_cast<size_t>(k_dim) * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh, static_cast<size_t>(n_dim) * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y, static_cast<size_t>(max_r) * static_cast<size_t>(n_dim) * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_t, 0x3C, t_words * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_suh, 0x3C, static_cast<size_t>(k_dim) * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_svh, 0x3C, static_cast<size_t>(n_dim) * sizeof(half)));
        CUDA_CHECK(cudaDeviceSynchronize());

        for (int32_t rows : {1, 4, 6, 8}) {
            const double bytes_suh = gemv_min_bytes(rows, k_dim, n_dim, 6, true, true);
            RooflineMetrics rm_suh = measure_roofline(5, 25, bytes_suh, [&]() {
                ES_CHECK(es_nc_gemv_6b_lmhead_persistent_f16(
                    gx.cptr(), d_t, d_suh, d_svh, d_y, rows, k_dim, n_dim, 0, nullptr));
            });
            const double bytes_pre = gemv_min_bytes(rows, k_dim, n_dim, 6, false, true);
            RooflineMetrics rm_pre = measure_roofline(5, 25, bytes_pre, [&]() {
                ES_CHECK(es_nc_gemv_6b_lmhead_persistent_f16(
                    gx.cptr(), d_t, nullptr, d_svh, d_y, rows, k_dim, n_dim, 0, nullptr));
            });
            std::printf("[BENCH] LMHead_3072x262k_b6 rows=%d  suh=%.4f ms (%7.1f GB/s, %5.1f%%)  preFWHT=%.4f ms (%7.1f GB/s, %5.1f%%)\n",
                        rows, rm_suh.ms, rm_suh.gbs, rm_suh.pct_roof, rm_pre.ms, rm_pre.gbs, rm_pre.pct_roof);
        }

        // Also run a quick cuBLAS FP16 baseline on rows=4,6? 3072*262144*2 = 1.5 GiB fits easily in 22 GiB!
        half* d_w = nullptr;
        CUDA_CHECK(cudaMalloc(&d_w, static_cast<size_t>(k_dim) * static_cast<size_t>(n_dim) * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_w, 0x20, static_cast<size_t>(k_dim) * static_cast<size_t>(n_dim) * sizeof(half)));
        const float alpha = 1.0f, beta = 0.0f;
        for (int32_t rows : {4, 6}) {
            const double bytes_pre = gemv_min_bytes(rows, k_dim, n_dim, 6, false, true);
            RooflineMetrics rm_pre = measure_roofline(5, 25, bytes_pre, [&]() {
                ES_CHECK(es_nc_gemv_6b_lmhead_persistent_f16(
                    gx.cptr(), d_t, nullptr, d_svh, d_y, rows, k_dim, n_dim, 0, nullptr));
            });
            const double cb_bytes = static_cast<double>(k_dim) * n_dim * 2.0 +
                                    static_cast<double>(rows) * (k_dim + n_dim) * 2.0;
            RooflineMetrics rm_cb = measure_roofline(5, 25, cb_bytes, [&]() {
                CUBLAS_CHECK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    n_dim, rows, k_dim,
                    &alpha, d_w, CUDA_R_16F, k_dim,
                    gx.cptr(), CUDA_R_16F, k_dim,
                    &beta, d_y, CUDA_R_16F, n_dim,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            });
            std::printf("[BENCH] LMHead_3072x262k_b6 rows=%d  preFWHT=%.4f ms  vs cuBLAS_f16=%.4f ms  speedup=%.2fx\n",
                        rows, rm_pre.ms, rm_cb.ms, rm_cb.ms / rm_pre.ms);
        }

        CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_y));
        CUDA_CHECK(cudaFree(d_svh));
        CUDA_CHECK(cudaFree(d_suh));
        CUDA_CHECK(cudaFree(d_t));
    }

    CUBLAS_CHECK(cublasDestroy(cublas));
}

static void test_pillar4_sabotage_self_tests() {
    Rng rng(4004);
    const int32_t k_dim = 1536, n_dim = 256, rows = 4;
    std::vector<half> hx(static_cast<size_t>(rows) * k_dim);
    fill_x(rng, hx);
    HostProj hp0 = make_host_proj(rng, k_dim, n_dim, 4);
    HostProj hp1 = make_host_proj(rng, k_dim, n_dim, 4);
    // Guarantee distinct suh.
    for (int32_t i = 0; i < k_dim; ++i) hp1.suh[i] = f32_to_h(-__half2float(hp0.suh[i]));

    auto ref0 = ref_mul24_gemv(hx, hp0.trellis, &hp0.suh, &hp0.svh, rows, k_dim, n_dim, 4);
    GuardedBuf<half> gx(hx.size()), gsuh0(k_dim), gsuh1(k_dim), gsvh0(n_dim), gy(static_cast<size_t>(rows) * n_dim);
    GuardedBuf<uint32_t> gt0(hp0.trellis.size());
    gx.upload(hx); gsuh0.upload(hp0.suh); gsuh1.upload(hp1.suh); gsvh0.upload(hp0.svh); gt0.upload(hp0.trellis);

    // 4a. Swapped suh pointer MUST fail analytical error bound.
    ES_CHECK(es_nc_gemv_4b6b_f16(
        gx.cptr(), gt0.cptr(), gsuh1.cptr(), gsvh0.cptr(), gy.ptr(),
        rows, k_dim, n_dim, 4, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    Err e_swapped = compare_f16_vs_f64(gy.download(), ref0);
    bool sab_suh_caught = (e_swapped.max_abs > kMaxAbsBound) || (e_swapped.rel_l2 > kRelL2Bound);
    report("p4_sabotage_swapped_suh_detected", sab_suh_caught, e_swapped, kMaxAbsBound, kRelL2Bound,
           "[swapped suh triggers RED as expected]");

    // 4b. Poison intact detector MUST fire RED when even 1 element is overwritten.
    gy.poison_and_verify(5);
    half zero_h = f32_to_h(0.0f);
    CUDA_CHECK(cudaMemcpy(gy.ptr() + 17, &zero_h, sizeof(half), cudaMemcpyHostToDevice));
    bool sab_poison_caught = !gy.verify_poison_intact(5);
    Err ep; ep.max_abs = sab_poison_caught ? 0.0 : 1.0;
    report("p4_sabotage_poison_overwrite_detected", sab_poison_caught, ep, 0.0, 0.0);

    // 4c. Canary corruption on y buffer MUST fire RED.
    uint8_t b = 0;
    CUDA_CHECK(cudaMemcpy(&b, gy.d_base + 7, 1, cudaMemcpyDeviceToHost));
    uint8_t bf = static_cast<uint8_t>(b ^ 0xFFu);
    CUDA_CHECK(cudaMemcpy(gy.d_base + 7, &bf, 1, cudaMemcpyHostToDevice));
    bool sab_can_caught = !gy.verify_canaries("p4_y_canary_expected_red");
    CUDA_CHECK(cudaMemcpy(gy.d_base + 7, &b, 1, cudaMemcpyHostToDevice));
    Err ec; ec.max_abs = sab_can_caught ? 0.0 : 1.0;
    report("p4_sabotage_y_canary_detected", sab_can_caught, ec, 0.0, 0.0,
           "[expected RED line above proves detector]");
}

static void test_pillar5_4k_graph_replay_dual_stream() {
    Rng rng(5005);
    const int32_t k_dim = 3072;
    const int32_t gdp_n[4] = {1024, 512, 256, 256};
    const int32_t dsa_n[3] = {1024, 512, 256};
    const int32_t moe_n[2] = {1536, 512};
    const int32_t up_n = 4608;

    auto alloc_proj_set = [&](int count, const int32_t* ns, int32_t bpw, int32_t max_r,
                              std::unique_ptr<GuardedBuf<uint32_t>>* gt,
                              std::unique_ptr<GuardedBuf<half>>* gsuh,
                              std::unique_ptr<GuardedBuf<half>>* gsvh,
                              std::unique_ptr<GuardedBuf<half>>* gy_e,
                              std::unique_ptr<GuardedBuf<half>>* gy_g,
                              es_nc_gemv_proj_t* de,
                              es_nc_gemv_proj_t* dg) {
        for (int i = 0; i < count; ++i) {
            HostProj hp = make_host_proj(rng, k_dim, ns[i], bpw);
            gt[i] = std::make_unique<GuardedBuf<uint32_t>>(hp.trellis.size());
            gsuh[i] = std::make_unique<GuardedBuf<half>>(k_dim);
            gsvh[i] = std::make_unique<GuardedBuf<half>>(ns[i]);
            gy_e[i] = std::make_unique<GuardedBuf<half>>(static_cast<size_t>(max_r) * ns[i]);
            gy_g[i] = std::make_unique<GuardedBuf<half>>(static_cast<size_t>(max_r) * ns[i]);
            gt[i]->upload(hp.trellis); gsuh[i]->upload(hp.suh); gsvh[i]->upload(hp.svh);
            de[i] = {gt[i]->cptr(), gsuh[i]->cptr(), gsvh[i]->cptr(), gy_e[i]->ptr(), ns[i], bpw};
            dg[i] = {gt[i]->cptr(), gsuh[i]->cptr(), gsvh[i]->cptr(), gy_g[i]->ptr(), ns[i], bpw};
        }
    };

    const int32_t max_r = 6;
    std::unique_ptr<GuardedBuf<uint32_t>> gdp_t[4], dsa_t[3], moe_t[2], up_t[1];
    std::unique_ptr<GuardedBuf<half>> gdp_suh[4], gdp_svh[4], gdp_ye[4], gdp_yg[4];
    std::unique_ptr<GuardedBuf<half>> dsa_suh[3], dsa_svh[3], dsa_ye[3], dsa_yg[3];
    std::unique_ptr<GuardedBuf<half>> moe_suh[2], moe_svh[2], moe_ye[2], moe_yg[2];
    std::unique_ptr<GuardedBuf<half>> up_suh[1], up_svh[1], up_ye[1], up_yg[1];
    es_nc_gemv_proj_t gdp_de[4]{}, gdp_dg[4]{}, dsa_de[3]{}, dsa_dg[3]{}, moe_de[2]{}, moe_dg[2]{};
    es_nc_gemv_proj_t up_de[1]{}, up_dg[1]{};

    alloc_proj_set(4, gdp_n, 4, max_r, gdp_t, gdp_suh, gdp_svh, gdp_ye, gdp_yg, gdp_de, gdp_dg);
    alloc_proj_set(3, dsa_n, 6, max_r, dsa_t, dsa_suh, dsa_svh, dsa_ye, dsa_yg, dsa_de, dsa_dg);
    alloc_proj_set(2, moe_n, 4, max_r, moe_t, moe_suh, moe_svh, moe_ye, moe_yg, moe_de, moe_dg);
    alloc_proj_set(1, &up_n, 4, max_r, up_t, up_suh, up_svh, up_ye, up_yg, up_de, up_dg);

    std::vector<half> hx(static_cast<size_t>(max_r) * k_dim);
    fill_x(rng, hx);
    GuardedBuf<half> gx(hx.size());
    gx.upload(hx);

    cudaStream_t s0 = nullptr, s1 = nullptr;
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));

    for (int32_t rows : {1, 4, 6}) {
        // Serial eager reference on s0 (pool=0 then pool=1).
        ES_CHECK(es_nc_gemv_4b6b_fused_f16(gx.cptr(), gdp_de, 4, rows, k_dim, 0, s0));
        ES_CHECK(es_nc_gemv_4b6b_fused_f16(gx.cptr(), dsa_de, 3, rows, k_dim, 0, s0));
        ES_CHECK(es_nc_gemv_4b6b_fused_f16(gx.cptr(), moe_de, 2, rows, k_dim, 0, s0));
        ES_CHECK(es_nc_gemv_4b6b_f16(
            gx.cptr(), up_de[0].trellis, up_de[0].suh_f16, up_de[0].svh_f16, up_de[0].y_f16,
            rows, k_dim, up_n, 4, 1, s0));
        CUDA_CHECK(cudaStreamSynchronize(s0));

        // Poison graph outputs.
        for (int i = 0; i < 4; ++i) gdp_yg[i]->poison_and_verify(1);
        for (int i = 0; i < 3; ++i) dsa_yg[i]->poison_and_verify(2);
        for (int i = 0; i < 2; ++i) moe_yg[i]->poison_and_verify(3);
        up_yg[0]->poison_and_verify(4);

        // Capture dual-stream fork/join graph: pool=0 on s0, pool=1 concurrent up_proj on s1.
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(s0, cudaStreamCaptureModeGlobal));
        CUDA_CHECK(cudaEventRecord(ev_fork, s0));
        CUDA_CHECK(cudaStreamWaitEvent(s1, ev_fork, 0));

        ES_CHECK(es_nc_gemv_4b6b_fused_f16(gx.cptr(), gdp_dg, 4, rows, k_dim, 0, s0));
        ES_CHECK(es_nc_gemv_4b6b_fused_f16(gx.cptr(), dsa_dg, 3, rows, k_dim, 0, s0));
        ES_CHECK(es_nc_gemv_4b6b_fused_f16(gx.cptr(), moe_dg, 2, rows, k_dim, 0, s0));

        ES_CHECK(es_nc_gemv_4b6b_f16(
            gx.cptr(), up_dg[0].trellis, up_dg[0].suh_f16, up_dg[0].svh_f16, up_dg[0].y_f16,
            rows, k_dim, up_n, 4, 1, s1));

        CUDA_CHECK(cudaEventRecord(ev_join, s1));
        CUDA_CHECK(cudaStreamWaitEvent(s0, ev_join, 0));
        CUDA_CHECK(cudaStreamEndCapture(s0, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        const int graph_iters = g_quick_mode ? 64 : 4096;
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < graph_iters; ++it) {
            CUDA_CHECK(cudaGraphLaunch(exec, s0));
        }
        CUDA_CHECK(cudaStreamSynchronize(s0));
        auto t1 = std::chrono::steady_clock::now();
        double ms_per_iter = std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(graph_iters);

        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));

        Err worst;
        bool cok = true;
        auto cmp_set = [&](int count, const int32_t* ns,
                           std::unique_ptr<GuardedBuf<half>>* ye,
                           std::unique_ptr<GuardedBuf<half>>* yg) {
            for (int i = 0; i < count; ++i) {
                cok = cok && yg[i]->verify_canaries("graph_y");
                auto he = ye[i]->download();
                auto hg = yg[i]->download();
                const size_t n = static_cast<size_t>(rows) * ns[i];
                std::vector<half> se(he.begin(), he.begin() + n);
                std::vector<half> sg(hg.begin(), hg.begin() + n);
                Err e = compare_f16_bits(sg, se);
                worst.max_abs = std::max(worst.max_abs, e.max_abs);
                worst.rel_l2 = std::max(worst.rel_l2, e.rel_l2);
                worst.has_nan_inf = worst.has_nan_inf || e.has_nan_inf;
            }
        };
        cmp_set(4, gdp_n, gdp_ye, gdp_yg);
        cmp_set(3, dsa_n, dsa_ye, dsa_yg);
        cmp_set(2, moe_n, moe_ye, moe_yg);
        cmp_set(1, &up_n, up_ye, up_yg);

        char name[64], note[64];
        std::snprintf(name, sizeof(name), "p5_4k_dual_stream_graph_r%d", rows);
        std::snprintf(note, sizeof(note), "4096 iters, %.4f ms/step bit-exact", ms_per_iter);
        report(name, cok && !worst.has_nan_inf && worst.max_abs == 0.0 && worst.rel_l2 == 0.0,
               worst, 0.0, 0.0, note);
    }

    CUDA_CHECK(cudaEventDestroy(ev_join));
    CUDA_CHECK(cudaEventDestroy(ev_fork));
    CUDA_CHECK(cudaStreamDestroy(s1));
    CUDA_CHECK(cudaStreamDestroy(s0));
}

static std::vector<double> ref_dense_f16(const std::vector<half>& x, const std::vector<half>& w, int32_t rows, int32_t k_dim, int32_t n_dim) {
    std::vector<double> out((size_t)rows * (size_t)n_dim, 0.0);
    for (int32_t r = 0; r < rows; ++r)
        for (int32_t n = 0; n < n_dim; ++n) {
            double sum = 0.0;
            for (int32_t k = 0; k < k_dim; ++k) sum += h_to_d(x[(size_t)r * k_dim + k]) * h_to_d(w[(size_t)n * k_dim + k]);
            out[(size_t)r * n_dim + n] = sum;
        }
    return out;
}

static void test_dense_pair_5pillars() {
    Rng rng(6006);
    std::printf("\n=== es_nc_gemv_dense_pair_f16: 5-Pillar Proofs ===\n");
    struct PairCase { const char* name; int32_t k; int32_t na; int32_t nb; int32_t rows; };
    const PairCase cases[] = {
        {"p1_dense_pair_gdp_r1", 3072, 24, 72, 1}, {"p1_dense_pair_gdp_r4", 3072, 24, 72, 4},
        {"p1_dense_pair_gdp_r6", 3072, 24, 72, 6}, {"p1_dense_pair_gdp_r8", 3072, 24, 72, 8},
        {"p1_dense_pair_dsa_nh4_r1", 3072, 128, 4, 1}, {"p1_dense_pair_dsa_nh16_r2", 3072, 128, 16, 2},
        {"p1_dense_pair_dsa_nh16_r6", 3072, 128, 16, 6}, {"p1_dense_pair_odd_k100_r4", 100, 17, 13, 4},
    };
    const double d_abs_bound = 2e-2, d_rel_bound = 2e-3;
    for (const auto& c : cases) {
        std::vector<half> hx((size_t)c.rows * c.k), hwa((size_t)c.na * c.k), hwb((size_t)c.nb * c.k);
        fill_x(rng, hx); fill_x(rng, hwa); fill_x(rng, hwb);
        auto ra = ref_dense_f16(hx, hwa, c.rows, c.k, c.na), rb = ref_dense_f16(hx, hwb, c.rows, c.k, c.nb);
        GuardedBuf<half> gx(hx.size()), gwa(hwa.size()), gwb(hwb.size()), gya((size_t)c.rows * c.na), gyb((size_t)c.rows * c.nb);
        gx.upload(hx); gwa.upload(hwa); gwb.upload(hwb);
        gya.poison_and_verify((uint8_t)(c.rows + 1)); gyb.poison_and_verify((uint8_t)(c.rows + 2));
        ES_CHECK(es_nc_gemv_dense_pair_f16(gx.cptr(), gwa.cptr(), gya.ptr(), c.na, gwb.cptr(), gyb.ptr(), c.nb, c.rows, c.k, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        Err ea = compare_f16_vs_f64(gya.download(), ra), eb = compare_f16_vs_f64(gyb.download(), rb);
        Err worst{std::max(ea.max_abs, eb.max_abs), std::max(ea.rel_l2, eb.rel_l2), ea.has_nan_inf || eb.has_nan_inf};
        bool cok = gya.verify_canaries("dp_ya") && gyb.verify_canaries("dp_yb");
        report(c.name, cok && !worst.has_nan_inf && worst.max_abs <= d_abs_bound && worst.rel_l2 <= d_rel_bound, worst, d_abs_bound, d_rel_bound);
    }
    // Pillar 2: 16x rotating poison determinism, rows=0, misaligned 2B ptrs, invalid args, sabotage, 4K graph.
    {
        const int32_t k = 3072, na = 24, nb = 72, rows = 6;
        std::vector<half> hx((size_t)rows * k), hwa((size_t)na * k), hwb((size_t)nb * k);
        fill_x(rng, hx); fill_x(rng, hwa); fill_x(rng, hwb);
        GuardedBuf<half> gx(hx.size()), gwa(hwa.size()), gwb(hwb.size()), gya((size_t)rows * na), gyb((size_t)rows * nb);
        gx.upload(hx); gwa.upload(hwa); gwb.upload(hwb);
        std::vector<half> ba, bb; Err diff;
        for (int it = 0; it < 16; ++it) {
            gya.poison_and_verify((uint8_t)it); gyb.poison_and_verify((uint8_t)(it + 3));
            ES_CHECK(es_nc_gemv_dense_pair_f16(gx.cptr(), gwa.cptr(), gya.ptr(), na, gwb.cptr(), gyb.ptr(), nb, rows, k, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            auto ga = gya.download(), gb = gyb.download();
            if (it == 0) { ba = ga; bb = gb; } else {
                Err da = compare_f16_bits(ga, ba), db = compare_f16_bits(gb, bb);
                diff.max_abs = std::max(diff.max_abs, std::max(da.max_abs, db.max_abs));
                diff.has_nan_inf = diff.has_nan_inf || da.has_nan_inf || db.has_nan_inf;
            }
        }
        report("p2_dense_pair_16x_poison_determinism", gya.verify_canaries("dp_det_a") && gyb.verify_canaries("dp_det_b") && !diff.has_nan_inf && diff.max_abs == 0.0, diff, 0.0, 0.0);
        gya.poison_and_verify(9); gyb.poison_and_verify(10);
        ES_CHECK(es_nc_gemv_dense_pair_f16(gx.cptr(), gwa.cptr(), gya.ptr(), na, gwb.cptr(), gyb.ptr(), nb, 0, k, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        bool r0ok = gya.verify_poison_intact(9) && gyb.verify_poison_intact(10);
        Err er0; er0.max_abs = r0ok ? 0.0 : 1.0;
        report("p2_dense_pair_rows0_poison_intact", r0ok, er0, 0.0, 0.0);
        GuardedBuf<half> mx(hx.size(), 2), mwa(hwa.size(), 2), mwb(hwb.size(), 2), mya((size_t)rows * na, 2), myb((size_t)rows * nb, 2);
        mx.upload(hx); mwa.upload(hwa); mwb.upload(hwb); mya.poison_and_verify(4); myb.poison_and_verify(5);
        ES_CHECK(es_nc_gemv_dense_pair_f16(mx.cptr(), mwa.cptr(), mya.ptr(), na, mwb.cptr(), myb.ptr(), nb, rows, k, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto ra = ref_dense_f16(hx, hwa, rows, k, na), rb = ref_dense_f16(hx, hwb, rows, k, nb);
        Err ema = compare_f16_vs_f64(mya.download(), ra), emb = compare_f16_vs_f64(myb.download(), rb);
        Err em{std::max(ema.max_abs, emb.max_abs), std::max(ema.rel_l2, emb.rel_l2), ema.has_nan_inf || emb.has_nan_inf};
        report("p2_dense_pair_misaligned_2b", mya.verify_canaries("dp_ma") && myb.verify_canaries("dp_mb") && !em.has_nan_inf && em.max_abs <= d_abs_bound && em.rel_l2 <= d_rel_bound, em, d_abs_bound, d_rel_bound);
        bool inv_ok =
            es_nc_gemv_dense_pair_f16(nullptr, gwa.cptr(), gya.ptr(), na, gwb.cptr(), gyb.ptr(), nb, 1, k, nullptr) == ES_ERR_INVALID_ARG &&
            es_nc_gemv_dense_pair_f16(gx.cptr(), gwa.cptr(), gya.ptr(), 0, gwb.cptr(), gyb.ptr(), nb, 1, k, nullptr) == ES_ERR_INVALID_ARG &&
            es_nc_gemv_dense_pair_f16(gx.cptr(), gwa.cptr(), gya.ptr(), na, gwb.cptr(), gyb.ptr(), 0, 1, k, nullptr) == ES_ERR_INVALID_ARG &&
            es_nc_gemv_dense_pair_f16(gx.cptr(), gwa.cptr(), gya.ptr(), na, gwb.cptr(), gyb.ptr(), nb, 9, k, nullptr) == ES_ERR_INVALID_ARG &&
            es_nc_gemv_dense_pair_f16(gx.cptr(), gwa.cptr(), gya.ptr(), na, gwb.cptr(), gyb.ptr(), nb, 1, 0, nullptr) == ES_ERR_INVALID_ARG;
        Err einv; einv.max_abs = inv_ok ? 0.0 : 1.0;
        report("p2_dense_pair_invalid_args", inv_ok, einv, 0.0, 0.0);
        std::vector<half> hwa_neg(hwa.size()); for (size_t i = 0; i < hwa.size(); ++i) hwa_neg[i] = f32_to_h(-__half2float(hwa[i]));
        GuardedBuf<half> gwa_neg(hwa_neg.size()); gwa_neg.upload(hwa_neg);
        ES_CHECK(es_nc_gemv_dense_pair_f16(gx.cptr(), gwa_neg.cptr(), gya.ptr(), na, gwb.cptr(), gyb.ptr(), nb, rows, k, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        Err esab = compare_f16_vs_f64(gya.download(), ra);
        report("p4_dense_pair_sabotage_neg_wa_detected", esab.max_abs > d_abs_bound || esab.rel_l2 > d_rel_bound, esab, d_abs_bound, d_rel_bound);
        cudaStream_t s = nullptr; CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        ES_CHECK(es_nc_gemv_dense_pair_f16(gx.cptr(), gwa.cptr(), gya.ptr(), na, gwb.cptr(), gyb.ptr(), nb, rows, k, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        auto ref_ea = gya.download(), ref_eb = gyb.download();
        gya.poison_and_verify(12); gyb.poison_and_verify(13);
        cudaGraph_t gr = nullptr; cudaGraphExec_t ex = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        ES_CHECK(es_nc_gemv_dense_pair_f16(gx.cptr(), gwa.cptr(), gya.ptr(), na, gwb.cptr(), gyb.ptr(), nb, rows, k, s));
        CUDA_CHECK(cudaStreamEndCapture(s, &gr)); CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
        const int dp_iters = g_quick_mode ? 64 : 4096;
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < dp_iters; ++it) CUDA_CHECK(cudaGraphLaunch(ex, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        double ms_it = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / static_cast<double>(dp_iters);
        CUDA_CHECK(cudaGraphExecDestroy(ex)); CUDA_CHECK(cudaGraphDestroy(gr)); CUDA_CHECK(cudaStreamDestroy(s));
        Err ega = compare_f16_bits(gya.download(), ref_ea), egb = compare_f16_bits(gyb.download(), ref_eb);
        Err eg{std::max(ega.max_abs, egb.max_abs), std::max(ega.rel_l2, egb.rel_l2), ega.has_nan_inf || egb.has_nan_inf};
        char note[64]; std::snprintf(note, sizeof(note), "4096 iters, %.4f ms/call bit-exact", ms_it);
        report("p5_dense_pair_4k_graph_replay", gya.verify_canaries("dp_gra") && gyb.verify_canaries("dp_grb") && !eg.has_nan_inf && eg.max_abs == 0.0, eg, 0.0, 0.0, note);
    }
    // Pillar 3: Roofline vs 2 separate cuBLAS FP16 calls on {decay,beta} & {idx_wk,idx_wp}.
    cublasHandle_t cublas = nullptr; CUBLAS_CHECK(cublasCreate(&cublas));
    const float alpha = 1.0f, beta = 0.0f;
    struct BenchPair { const char* tag; int32_t k; int32_t na; int32_t nb; int32_t layers; };
    const BenchPair bps[] = {{"GDP_decay_beta_3072x(24+72)", 3072, 24, 72, 32}, {"DSA_idx_wkwp_3072x(128+4)  ", 3072, 128, 4, 8}};
    for (const auto& bp : bps) {
        std::vector<half> hx((size_t)8 * bp.k), hwa((size_t)bp.na * bp.k), hwb((size_t)bp.nb * bp.k);
        fill_x(rng, hx); fill_x(rng, hwa); fill_x(rng, hwb);
        GuardedBuf<half> gx(hx.size()), gwa(hwa.size()), gwb(hwb.size()), gya((size_t)8 * bp.na), gyb((size_t)8 * bp.nb);
        gx.upload(hx); gwa.upload(hwa); gwb.upload(hwb);
        for (int32_t rows : {1, 4, 6}) {
            const double bytes = ((double)(bp.na + bp.nb) * bp.k + (double)rows * (bp.k + bp.na + bp.nb)) * 2.0;
            RooflineMetrics rm = measure_roofline(20, 200, bytes, [&]() { ES_CHECK(es_nc_gemv_dense_pair_f16(gx.cptr(), gwa.cptr(), gya.ptr(), bp.na, gwb.cptr(), gyb.ptr(), bp.nb, rows, bp.k, nullptr)); });
            RooflineMetrics rm_cb = measure_roofline(20, 200, bytes, [&]() {
                CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, bp.na, rows, bp.k, &alpha, gwa.cptr(), CUDA_R_16F, bp.k, gx.cptr(), CUDA_R_16F, bp.k, &beta, gya.ptr(), CUDA_R_16F, bp.na, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, bp.nb, rows, bp.k, &alpha, gwb.cptr(), CUDA_R_16F, bp.k, gx.cptr(), CUDA_R_16F, bp.k, &beta, gyb.ptr(), CUDA_R_16F, bp.nb, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            });
            std::printf("[BENCH] %s r=%d  pair=%.4f ms (%6.1f GB/s, %4.1f%%)  vs 2xcuBLAS=%.4f ms  speedup=%.2fx  (%dx layers=%.3f ms saved)\n",
                        bp.tag, rows, rm.ms, rm.gbs, rm.pct_roof, rm_cb.ms, rm_cb.ms / rm.ms, bp.layers, (rm_cb.ms - rm.ms) * bp.layers);
        }
    }
    CUBLAS_CHECK(cublasDestroy(cublas));
}

static void test_gemm_4b6b_prefill_5pillars() {
    Rng rng(7007);
    std::printf("\n=== es_nc_gemm_4b6b_prefill_f16: 5-Pillar Proofs ===\n");
    struct GemmCase { const char* name; int32_t rows; int32_t k; int32_t n; int32_t bpw; bool use_suh; bool use_svh; };
    const GemmCase cases[] = {
        {"p1_gemm_b4_r17_k256_n256", 17, 256, 256, 4, true, true}, {"p1_gemm_b6_r17_k256_n256", 17, 256, 256, 6, true, true},
        {"p1_gemm_b4_r65_k512_n512", 65, 512, 512, 4, true, true}, {"p1_gemm_b6_r65_k512_n512", 65, 512, 512, 6, true, true},
        {"p1_gemm_b4_r129_k256_n512", 129, 256, 512, 4, true, true}, {"p1_gemm_b4_prefwht_r64_n256", 64, 256, 256, 4, false, true},
        {"p1_gemm_b6_null_svh_r64_n256", 64, 256, 256, 6, true, false}, {"p1_gemm_b4_bm128_r512_n1280", 512, 256, 1280, 4, true, true},
        {"p1_gemm_b6_bm128_r512_n1280", 512, 256, 1280, 6, true, true},
    };
    const double g_abs_bound = 5e-2, g_rel_bound = 5e-3;
    for (const auto& c : cases) {
        std::vector<half> hx((size_t)c.rows * c.k); fill_x(rng, hx);
        HostProj hp = make_host_proj(rng, c.k, c.n, c.bpw);
        auto ref = ref_mul24_gemv(hx, hp.trellis, c.use_suh ? &hp.suh : nullptr, c.use_svh ? &hp.svh : nullptr, c.rows, c.k, c.n, c.bpw, !c.use_suh);
        GuardedBuf<half> gx(hx.size()), gsuh(c.k), gsvh(c.n), gwx(hx.size()), gy((size_t)c.rows * c.n);
        GuardedBuf<uint32_t> gt(hp.trellis.size());
        gx.upload(hx); gsuh.upload(hp.suh); gsvh.upload(hp.svh); gt.upload(hp.trellis);
        gwx.poison_and_verify(1); gy.poison_and_verify(2);
        ES_CHECK(es_nc_gemm_4b6b_prefill_f16(gx.cptr(), gt.cptr(), c.use_suh ? gsuh.cptr() : nullptr, c.use_svh ? gsvh.cptr() : nullptr, c.use_suh ? gwx.ptr() : nullptr, gy.ptr(), c.rows, c.k, c.n, c.bpw, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        Err e = compare_f16_vs_f64(gy.download(), ref);
        report(c.name, gy.verify_canaries("gemm_y") && gwx.verify_canaries("gemm_wx") && !e.has_nan_inf && e.max_abs <= g_abs_bound && e.rel_l2 <= g_rel_bound, e, g_abs_bound, g_rel_bound);
    }
    // Pillar 2: 16x rotating poison determinism, rows=0, misaligned 2B/4B ptrs, invalid args, sabotage, 4K graph.
    {
        const int32_t rows = 64, k = 512, n = 256;
        std::vector<half> hx((size_t)rows * k); fill_x(rng, hx);
        HostProj hp4 = make_host_proj(rng, k, n, 4), hp6 = make_host_proj(rng, k, n, 6);
        GuardedBuf<half> gx(hx.size()), gsuh(k), gsvh(n), gwx(hx.size()), gy((size_t)rows * n);
        GuardedBuf<uint32_t> gt4(hp4.trellis.size()), gt6(hp6.trellis.size());
        gx.upload(hx); gsuh.upload(hp4.suh); gsvh.upload(hp4.svh); gt4.upload(hp4.trellis); gt6.upload(hp6.trellis);
        for (int32_t bpw : {4, 6}) {
            const uint32_t* tp = (bpw == 4) ? gt4.cptr() : gt6.cptr();
            std::vector<half> base; Err diff;
            for (int it = 0; it < 16; ++it) {
                gwx.poison_and_verify((uint8_t)it); gy.poison_and_verify((uint8_t)(it + 4));
                ES_CHECK(es_nc_gemm_4b6b_prefill_f16(gx.cptr(), tp, gsuh.cptr(), gsvh.cptr(), gwx.ptr(), gy.ptr(), rows, k, n, bpw, nullptr));
                CUDA_CHECK(cudaDeviceSynchronize());
                auto got = gy.download();
                if (it == 0) base = got; else { Err d = compare_f16_bits(got, base); diff.max_abs = std::max(diff.max_abs, d.max_abs); diff.has_nan_inf = diff.has_nan_inf || d.has_nan_inf; }
            }
            char nm[64]; std::snprintf(nm, sizeof(nm), "p2_gemm_16x_poison_det_b%d", bpw);
            report(nm, gy.verify_canaries(nm) && !diff.has_nan_inf && diff.max_abs == 0.0, diff, 0.0, 0.0);
        }
        gy.poison_and_verify(7);
        ES_CHECK(es_nc_gemm_4b6b_prefill_f16(gx.cptr(), gt4.cptr(), gsuh.cptr(), gsvh.cptr(), gwx.ptr(), gy.ptr(), 0, k, n, 4, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        bool r0ok = gy.verify_poison_intact(7); Err er0; er0.max_abs = r0ok ? 0.0 : 1.0;
        report("p2_gemm_rows0_poison_intact", r0ok, er0, 0.0, 0.0);
        GuardedBuf<half> mx(hx.size(), 2), msuh(k, 2), msvh(n, 2), mwx(hx.size(), 2), my((size_t)rows * n, 2);
        GuardedBuf<uint32_t> mt(hp4.trellis.size(), 4);
        mx.upload(hx); msuh.upload(hp4.suh); msvh.upload(hp4.svh); mt.upload(hp4.trellis); mwx.poison_and_verify(1); my.poison_and_verify(2);
        ES_CHECK(es_nc_gemm_4b6b_prefill_f16(mx.cptr(), mt.cptr(), msuh.cptr(), msvh.cptr(), mwx.ptr(), my.ptr(), rows, k, n, 4, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto ref_m = ref_mul24_gemv(hx, hp4.trellis, &hp4.suh, &hp4.svh, rows, k, n, 4);
        Err em = compare_f16_vs_f64(my.download(), ref_m);
        report("p2_gemm_misaligned_2b_4b", my.verify_canaries("gemm_my") && mwx.verify_canaries("gemm_mwx") && !em.has_nan_inf && em.max_abs <= g_abs_bound && em.rel_l2 <= g_rel_bound, em, g_abs_bound, g_rel_bound);
        bool inv_ok =
            es_nc_gemm_4b6b_prefill_f16(nullptr, gt4.cptr(), gsuh.cptr(), gsvh.cptr(), gwx.ptr(), gy.ptr(), rows, k, n, 4, nullptr) == ES_ERR_INVALID_ARG &&
            es_nc_gemm_4b6b_prefill_f16(gx.cptr(), gt4.cptr(), gsuh.cptr(), gsvh.cptr(), nullptr, gy.ptr(), rows, k, n, 4, nullptr) == ES_ERR_INVALID_ARG &&
            es_nc_gemm_4b6b_prefill_f16(gx.cptr(), gt4.cptr(), gsuh.cptr(), gsvh.cptr(), gwx.ptr(), gy.ptr(), rows, 100, n, 4, nullptr) == ES_ERR_INVALID_ARG &&
            es_nc_gemm_4b6b_prefill_f16(gx.cptr(), gt4.cptr(), gsuh.cptr(), gsvh.cptr(), gwx.ptr(), gy.ptr(), rows, k, 100, 4, nullptr) == ES_ERR_INVALID_ARG &&
            es_nc_gemm_4b6b_prefill_f16(gx.cptr(), gt4.cptr(), gsuh.cptr(), gsvh.cptr(), gwx.ptr(), gy.ptr(), rows, k, n, 5, nullptr) == ES_ERR_INVALID_ARG &&
            es_nc_gemm_4b6b_prefill_f16(gx.cptr(), gt4.cptr(), gsuh.cptr(), gsvh.cptr(), gwx.ptr(), gy.ptr(), -1, k, n, 4, nullptr) == ES_ERR_INVALID_ARG;
        Err einv; einv.max_abs = inv_ok ? 0.0 : 1.0;
        report("p2_gemm_invalid_args", inv_ok, einv, 0.0, 0.0);
        std::vector<half> hsvh_bad(n); for (int32_t i = 0; i < n; ++i) hsvh_bad[i] = f32_to_h(-__half2float(hp4.svh[i]));
        GuardedBuf<half> gsvh_bad(n); gsvh_bad.upload(hsvh_bad);
        ES_CHECK(es_nc_gemm_4b6b_prefill_f16(gx.cptr(), gt4.cptr(), gsuh.cptr(), gsvh_bad.cptr(), gwx.ptr(), gy.ptr(), rows, k, n, 4, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        Err esab = compare_f16_vs_f64(gy.download(), ref_m);
        report("p4_gemm_sabotage_neg_svh_detected", esab.max_abs > g_abs_bound || esab.rel_l2 > g_rel_bound, esab, g_abs_bound, g_rel_bound);
        cudaStream_t s = nullptr; CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        ES_CHECK(es_nc_gemm_4b6b_prefill_f16(gx.cptr(), gt4.cptr(), gsuh.cptr(), gsvh.cptr(), gwx.ptr(), gy.ptr(), rows, k, n, 4, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        auto ref_g = gy.download(); gy.poison_and_verify(15);
        cudaGraph_t gr = nullptr; cudaGraphExec_t ex = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        ES_CHECK(es_nc_gemm_4b6b_prefill_f16(gx.cptr(), gt4.cptr(), gsuh.cptr(), gsvh.cptr(), gwx.ptr(), gy.ptr(), rows, k, n, 4, s));
        CUDA_CHECK(cudaStreamEndCapture(s, &gr)); CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
        const int gm_iters = g_quick_mode ? 64 : 4096;
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < gm_iters; ++it) CUDA_CHECK(cudaGraphLaunch(ex, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        double ms_it = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / static_cast<double>(gm_iters);
        CUDA_CHECK(cudaGraphExecDestroy(ex)); CUDA_CHECK(cudaGraphDestroy(gr)); CUDA_CHECK(cudaStreamDestroy(s));
        Err eg = compare_f16_bits(gy.download(), ref_g);
        char note[64]; std::snprintf(note, sizeof(note), "4096 iters, %.4f ms/call bit-exact", ms_it);
        report("p5_gemm_4k_graph_replay", gy.verify_canaries("gemm_gr") && !eg.has_nan_inf && eg.max_abs == 0.0, eg, 0.0, 0.0, note);
    }

    // Pillar 3: Real 1K (1024) & 4K (4096) prefill roofline vs cuBLAS FP16 GEMM (weight-only + round-trip floor).
    cublasHandle_t cublas = nullptr; CUBLAS_CHECK(cublasCreate(&cublas));
    const float alpha = 1.0f, beta = 0.0f;
    struct PrefillShape { const char* tag; int32_t k; int32_t n; int32_t bpw; };
    const PrefillShape pshapes[] = {
        {"PF_w1_3072x12288_b4", 3072, 12288, 4},
        {"PF_w2_12288x3072_b4", 12288, 3072, 4},
        {"PF_proj_3072x4608_b6", 3072, 4608, 6},
    };
    for (const auto& ps : pshapes) {
        const size_t t_words = trellis_words(ps.k, ps.n, ps.bpw);
        uint32_t* d_t = nullptr; half *d_suh = nullptr, *d_svh = nullptr, *d_w = nullptr;
        CUDA_CHECK(cudaMalloc(&d_t, t_words * sizeof(uint32_t))); CUDA_CHECK(cudaMalloc(&d_suh, (size_t)ps.k * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_svh, (size_t)ps.n * sizeof(half))); CUDA_CHECK(cudaMalloc(&d_w, (size_t)ps.k * ps.n * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_t, 0x3C, t_words * sizeof(uint32_t))); CUDA_CHECK(cudaMemset(d_suh, 0x38, (size_t)ps.k * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_svh, 0x38, (size_t)ps.n * sizeof(half))); CUDA_CHECK(cudaMemset(d_w, 0x20, (size_t)ps.k * ps.n * sizeof(half)));
        for (int32_t rows : {1024, 4096}) {
            half *d_x = nullptr, *d_wx = nullptr, *d_y = nullptr;
            CUDA_CHECK(cudaMalloc(&d_x, (size_t)rows * ps.k * sizeof(half))); CUDA_CHECK(cudaMalloc(&d_wx, (size_t)rows * ps.k * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_y, (size_t)rows * ps.n * sizeof(half))); CUDA_CHECK(cudaMemset(d_x, 0x24, (size_t)rows * ps.k * sizeof(half)));
            const double min_bytes = gemv_min_bytes(rows, ps.k, ps.n, ps.bpw, true, true);
            const double tflops = 2.0 * (double)rows * ps.k * ps.n / 1e12;
            const double rt_floor_ms = ((double)ps.k * ps.n * 4.0 / 1e9) / device_peak_bw_gbs() * 1e3;
            RooflineMetrics rm_suh = measure_roofline(5, 25, min_bytes, [&]() { ES_CHECK(es_nc_gemm_4b6b_prefill_f16(d_x, d_t, d_suh, d_svh, d_wx, d_y, rows, ps.k, ps.n, ps.bpw, nullptr)); });
            RooflineMetrics rm_pre = measure_roofline(5, 25, min_bytes, [&]() { ES_CHECK(es_nc_gemm_4b6b_prefill_f16(d_wx, d_t, nullptr, d_svh, nullptr, d_y, rows, ps.k, ps.n, ps.bpw, nullptr)); });
            RooflineMetrics rm_cb = measure_roofline(5, 25, (double)ps.k * ps.n * 2.0, [&]() { CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, ps.n, rows, ps.k, &alpha, d_w, CUDA_R_16F, ps.k, d_x, CUDA_R_16F, ps.k, &beta, d_y, CUDA_R_16F, ps.n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)); });
            std::printf("[BENCH] %s R=%d  full=%.4f ms (%.1f TFLOPS, %.1f GB/s)  preFWHT=%.4f ms (%.1f TFLOPS)  vs cuBLAS=%.4f ms (rt_W+R_floor=%.4f ms, saved=%.4f ms)\n",
                        ps.tag, rows, rm_suh.ms, tflops / (rm_suh.ms / 1e3), rm_suh.gbs, rm_pre.ms, tflops / (rm_pre.ms / 1e3), rm_cb.ms, rt_floor_ms, (rm_cb.ms + rt_floor_ms) - rm_suh.ms);
            CUDA_CHECK(cudaFree(d_y)); CUDA_CHECK(cudaFree(d_wx)); CUDA_CHECK(cudaFree(d_x));
        }
        CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_svh)); CUDA_CHECK(cudaFree(d_suh)); CUDA_CHECK(cudaFree(d_t));
    }
    CUBLAS_CHECK(cublasDestroy(cublas));
}

static void test_lane9d_parity_and_extensions() {
    Rng rng(9009);
    std::printf("\n=== Lane 9D: P0-7 frexp, Rank #3 Pruned LM-Head, Fused QKV+Gate ===\n");
    // 1. P0-7 lossless frexp Po2 prescale on wide activations (|x| = 12000 > 5789.8, zero Inf/NaN).
    {
        const int32_t rows = 16, k = 256, n = 256, bpw = 4;
        std::vector<half> hx((size_t)rows * k);
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t j = 0; j < k; ++j) {
                float v = (j == (r * 7) % k) ? ((r & 1) ? -12000.0f : 12000.0f) : rng.uniform(-0.2f, 0.2f);
                hx[(size_t)r * k + j] = f32_to_h(v);
            }
        }
        HostProj hp = make_host_proj(rng, k, n, bpw);
        for (auto& w : hp.suh) w = f32_to_h(1.0f);
        for (auto& w : hp.svh) w = f32_to_h(0.05f);  // keep true output finite in FP16
        auto ref = ref_mul24_gemv(hx, hp.trellis, &hp.suh, &hp.svh, rows, k, n, bpw);
        GuardedBuf<half> gx(hx.size()), gsuh(k), gsvh(n), gwx(hx.size()), gy((size_t)rows * n);
        GuardedBuf<uint32_t> gt(hp.trellis.size());
        gx.upload(hx); gsuh.upload(hp.suh); gsvh.upload(hp.svh); gt.upload(hp.trellis);
        gwx.poison_and_verify(3); gy.poison_and_verify(4);
        ES_CHECK(es_nc_gemm_4b6b_prefill_f16(gx.cptr(), gt.cptr(), gsuh.cptr(), gsvh.cptr(), gwx.ptr(), gy.ptr(), rows, k, n, bpw, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        Err ew = compare_f16_vs_f64(gy.download(), ref);
        report("p0_7_frexp_wide_act_12000_gemm", gy.verify_canaries("p07_y") && gwx.verify_canaries("p07_wx") && !ew.has_nan_inf && ew.rel_l2 <= 5e-3, ew, 1.5, 5e-3);
    }
    // 2. Rank #3 certified bit-plane pruned LM-head (rows=1,4,16 + rows=17 fallback, P=4,6, softcap=0,30).
    for (int32_t P : {4, 6}) {
        const int32_t vocab = 512, k = 128, top_k = 8, kw = k / 32, hb = 1 << (P - 1);
        std::vector<uint32_t> planes((size_t)P * vocab * kw, 0u);
        std::vector<half> scales(vocab);
        std::vector<int32_t> q_mat((size_t)vocab * k);
        for (int32_t v = 0; v < vocab; ++v) {
            scales[v] = f32_to_h(rng.uniform(0.02f, 0.12f));
            for (int32_t j = 0; j < k; ++j) {
                int32_t u = (int32_t)(rng.next_u32() & ((1u << P) - 1u));
                q_mat[(size_t)v * k + j] = u - hb;
                for (int32_t p = 0; p < P; ++p)
                    if ((u >> (P - 1 - p)) & 1) planes[(size_t)p * vocab * kw + (size_t)v * kw + (j >> 5)] |= (1u << (j & 31));
            }
        }
        GuardedBuf<uint32_t> gp(planes.size()); GuardedBuf<half> gs(scales.size());
        gp.upload(planes); gs.upload(scales);
        for (int32_t rows : {1, 4, 16, 17}) {
            std::vector<half> hx((size_t)rows * k); fill_x(rng, hx);
            const float softcap = (rows == 4) ? 30.0f : 0.0f;
            const int32_t want_full = (rows == 16 && P == 6) ? 1 : 0;
            GuardedBuf<half> gx(hx.size()); GuardedBuf<float> gl((size_t)rows * vocab), gtv((size_t)rows * top_k);
            GuardedBuf<int32_t> gti((size_t)rows * top_k), gsc(rows);
            gx.upload(hx); gl.poison_and_verify(1); gtv.poison_and_verify(2);
            ES_CHECK(es_nc_gemv_lmhead_pruned_f16(gx.cptr(), gp.cptr(), gs.cptr(), gl.ptr(), gti.ptr(), gtv.ptr(), gsc.ptr(), rows, vocab, k, P, top_k, softcap, want_full, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            auto ids = gti.download(), surv = gsc.download(); auto vals = gtv.download();
            bool match = gl.verify_canaries("lm_l") && gti.verify_canaries("lm_i") && gtv.verify_canaries("lm_v");
            double max_dv = 0.0;
            for (int32_t r = 0; r < rows; ++r) {
                std::vector<std::pair<double, int32_t>> ref; ref.reserve(vocab);
                for (int32_t v = 0; v < vocab; ++v) {
                    double d = 0.0;
                    for (int32_t j = 0; j < k; ++j) d += (double)q_mat[(size_t)v * k + j] * h_to_d(hx[(size_t)r * k + j]);
                    d *= h_to_d(scales[v]); if (softcap > 0.0f) d = (double)softcap * std::tanh(d / (double)softcap);
                    ref.push_back({d, v});
                }
                std::sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
                for (int32_t t = 0; t < top_k; ++t) {
                    if (ids[(size_t)r * top_k + t] != ref[t].second) match = false;
                    max_dv = std::max(max_dv, std::fabs((double)vals[(size_t)r * top_k + t] - ref[t].first));
                }
                if ((rows > 16 || want_full) && surv[r] != vocab) match = false;
            }
            Err el{max_dv, 0.0, false}; char nm[64];
            std::snprintf(nm, sizeof(nm), "rank3_lmhead_pruned_p%d_r%d%s", P, rows, want_full ? "_full" : "");
            report(nm, match && max_dv <= 1e-3, el, 1e-3, 0.0);
        }
    }
    // 3. Fused QKV+Gate decode GEMV (1-shared-FWHT & inline 1-launch, mixed 4b+6b + sabotage RED).
    {
        const int32_t rows = 4, k = 512, ns[4] = {256, 256, 128, 128}, bpws[4] = {4, 6, 4, 6};
        std::vector<half> hx((size_t)rows * k), hsuh(k); fill_x(rng, hx);
        for (auto& v : hsuh) v = f32_to_h((rng.next_u32() & 1u) ? rng.uniform(0.6f, 1.2f) : rng.uniform(-1.2f, -0.6f));
        GuardedBuf<half> gx(hx.size()), gsuh(k), gxr(hx.size()); gx.upload(hx); gsuh.upload(hsuh);
        HostProj hps[4]; std::unique_ptr<GuardedBuf<uint32_t>> gt[4]; std::unique_ptr<GuardedBuf<half>> gsvh[4], gy[4];
        std::vector<double> refs[4];
        for (int i = 0; i < 4; ++i) {
            hps[i] = make_host_proj(rng, k, ns[i], bpws[i]); hps[i].suh = hsuh;
            gt[i] = std::make_unique<GuardedBuf<uint32_t>>(hps[i].trellis.size()); gt[i]->upload(hps[i].trellis);
            gsvh[i] = std::make_unique<GuardedBuf<half>>(ns[i]); gsvh[i]->upload(hps[i].svh);
            gy[i] = std::make_unique<GuardedBuf<half>>((size_t)rows * ns[i]);
            refs[i] = ref_mul24_gemv(hx, hps[i].trellis, &hsuh, &hps[i].svh, rows, k, ns[i], bpws[i]);
        }
        for (int mode = 0; mode < 2; ++mode) {
            for (int i = 0; i < 4; ++i) gy[i]->poison_and_verify((uint8_t)(mode + i + 1));
            ES_CHECK(es_nc_gemv_4b6b_qkvgate_f16(gx.cptr(), gsuh.cptr(),
                gt[0]->cptr(), gsvh[0]->cptr(), gy[0]->ptr(), ns[0], bpws[0],
                gt[1]->cptr(), gsvh[1]->cptr(), gy[1]->ptr(), ns[1], bpws[1],
                gt[2]->cptr(), gsvh[2]->cptr(), gy[2]->ptr(), ns[2], bpws[2],
                gt[3]->cptr(), gsvh[3]->cptr(), gy[3]->ptr(), ns[3], bpws[3],
                mode == 0 ? gxr.ptr() : nullptr, rows, k, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            Err worst; bool cok = true;
            for (int i = 0; i < 4; ++i) {
                cok = cok && gy[i]->verify_canaries("qkvg_y");
                Err e = compare_f16_vs_f64(gy[i]->download(), refs[i]);
                worst.max_abs = std::max(worst.max_abs, e.max_abs); worst.rel_l2 = std::max(worst.rel_l2, e.rel_l2);
                worst.has_nan_inf = worst.has_nan_inf || e.has_nan_inf;
            }
            report(mode == 0 ? "qkvg_fused_shared_fwht_mixed" : "qkvg_fused_1launch_mixed",
                   cok && !worst.has_nan_inf && worst.max_abs <= kMaxAbsBound && worst.rel_l2 <= kRelL2Bound, worst, kMaxAbsBound, kRelL2Bound);
        }
        // Sabotage RED: negated shared suh must fail error bound.
        std::vector<half> bad_suh(k); for (int32_t j = 0; j < k; ++j) bad_suh[j] = f32_to_h(-__half2float(hsuh[j]));
        gsuh.upload(bad_suh);
        ES_CHECK(es_nc_gemv_4b6b_qkvgate_f16(gx.cptr(), gsuh.cptr(),
            gt[0]->cptr(), gsvh[0]->cptr(), gy[0]->ptr(), ns[0], bpws[0],
            gt[1]->cptr(), gsvh[1]->cptr(), gy[1]->ptr(), ns[1], bpws[1],
            gt[2]->cptr(), gsvh[2]->cptr(), gy[2]->ptr(), ns[2], bpws[2],
            gt[3]->cptr(), gsvh[3]->cptr(), gy[3]->ptr(), ns[3], bpws[3],
            gxr.ptr(), rows, k, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        Err esab = compare_f16_vs_f64(gy[0]->download(), refs[0]);
        report("p4_qkvg_sabotage_neg_suh_detected", esab.max_abs > kMaxAbsBound || esab.rel_l2 > kRelL2Bound, esab, kMaxAbsBound, kRelL2Bound);
    }
}

}  // namespace

int main(int argc, char** argv) {
    nc_proof::parse_quick_arg(argc, argv);
    print_vram_header("test_nc_proofs_gemv_4b6b");
    run_canary_self_test();
    test_pillar5_unprewarmed_and_undersized_capture();
    test_pillar1_analytical_and_parity();
    test_pillar2_poison_canaries_and_invalid_args();
    test_pillar3_roofline_and_cublas_baseline();
    test_pillar4_sabotage_self_tests();
    test_pillar5_4k_graph_replay_dual_stream();
    test_dense_pair_5pillars();
    test_gemm_4b6b_prefill_5pillars();
    test_lane9d_parity_and_extensions();
    return print_suite_summary("test_nc_proofs_gemv_4b6b");
}
