#pragma once
// Error bounds and trellis sizing helpers for 4-bit/6-bit GEMV CUDA proofs.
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
    gx.upload(hx);
    gsuh.upload(hp.suh);
    gsvh.upload(hp.svh);
    gt.upload(hp.trellis);

    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

    bool ok_unprewarmed = true;
    for (int32_t pool = 0; pool < 2; ++pool) {
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        es_status_t st = es_nc_gemv_4b6b_f16(
            gx.cptr(), gt.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(),
            rows, k_dim, n_dim, 4, pool, reinterpret_cast<es_stream_t>(s));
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
    ES_CHECK(es_nc_gemv_4b6b_prewarm_scratch(1, 128, 2, reinterpret_cast<es_stream_t>(s)));
    CUDA_CHECK(cudaStreamSynchronize(s));

    const int32_t big_rows = 8;
    const int32_t big_n = 12288;
    bool ok_undersized = true;
    for (int32_t pool = 0; pool < 2; ++pool) {
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        es_status_t st = es_nc_gemv_4b6b_f16(
            gx.cptr(), gt.cptr(), gsuh.cptr(), gsvh.cptr(), gy.ptr(),
            big_rows, k_dim, big_n, 4, pool, reinterpret_cast<es_stream_t>(s));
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
#include "es_kernels/nemochonk.h"
