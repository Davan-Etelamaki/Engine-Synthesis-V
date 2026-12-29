// Scope: GDN projected-keep capture/replay verification across FP32 and FP16 state dtypes.
// Targets: es_gdn_proj_keep_capture_v2, es_gdn_proj_replay_v2, es_gdn_step_proj_keep_v2,
//   es_gdn_step_v2{,_f16state}.
// Invariants: max_abs and rel_l2 equivalence between captured replay and full step recurrence.
#include "es_kernels/gdn.h"
#include "test_common.cuh"

extern "C" {

int es_gdn_proj_keep_capture_v2(
    const void* qkv,
    const void* a_proj,
    const void* b_proj,
    const void* base_conv_state,
    void* keep_qkv,
    void* keep_a,
    void* keep_b,
    void* conv_hist_init,
    const int32_t* d_slots,
    int32_t slot,
    int32_t rows,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t layer_idx,
    es_stream_t stream);

int es_gdn_step_proj_keep_v2(
    const void* qkv,
    const void* conv_w,
    const void* conv_b,
    const void* base_conv_state,
    const void* base_ssm_state,
    void* spare_conv_state,
    void* spare_ssm_state,
    void* keep_qkv,
    void* keep_a,
    void* keep_b,
    void* conv_hist_init,
    const void* a_proj,
    const void* b_proj,
    const void* A_log,
    const void* dt_bias,
    const int32_t* d_slots,
    void* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t group_factor,
    int32_t layer_idx,
    int32_t state_is_f16,
    es_stream_t stream);

int es_gdn_proj_replay_v2(
    const void* keep_qkv,
    const void* keep_a,
    const void* keep_b,
    const void* conv_hist_init,
    const void* conv_w,
    const void* conv_b,
    const void* A_log,
    const void* dt_bias,
    void* base_conv_state,
    void* base_ssm_state,
    const int32_t* d_slots,
    int32_t slot,
    int32_t keep,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t group_factor,
    int32_t layer_idx,
    int32_t state_is_f16,
    es_stream_t stream);

}  // extern "C"

namespace {

constexpr int32_t kConvK = 4;

template <typename SsmT>
float max_abs_diff_vec(const std::vector<SsmT>& a, const std::vector<SsmT>& b);

template <>
float max_abs_diff_vec<float>(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > mx || std::isnan(d) || std::isinf(d)) {
            mx = (std::isnan(d) || std::isinf(d)) ? 1e30f : d;
        }
    }
    return mx;
}

template <>
float max_abs_diff_vec<half>(const std::vector<half>& a, const std::vector<half>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float d = std::fabs(f16_to_f32(a[i]) - f16_to_f32(b[i]));
        if (d > mx || std::isnan(d) || std::isinf(d)) {
            mx = (std::isnan(d) || std::isinf(d)) ? 1e30f : d;
        }
    }
    return mx;
}

template <typename SsmT>
ErrStats stats_vs_vec(const std::vector<SsmT>& got, const std::vector<SsmT>& ref) {
    double num = 0.0, den = 0.0;
    float mx = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        float g, r;
        if constexpr (sizeof(SsmT) == 4) {
            g = got[i];
            r = ref[i];
        } else {
            g = f16_to_f32(got[i]);
            r = f16_to_f32(ref[i]);
        }
        float d = std::fabs(g - r);
        if (d > mx || std::isnan(g) || std::isinf(g)) {
            mx = (std::isnan(g) || std::isinf(g)) ? 1e30f : d;
        }
        num += (double)d * (double)d;
        den += (double)r * (double)r;
    }
    ErrStats e;
    e.max_abs = mx;
    e.rel_l2 = (float)std::sqrt(num / (den + 1e-24));
    return e;
}

template <typename SsmT>
void run_suite_for_dtype(const char* dtype_tag, const TestArgs& args, int& fail_count) {
    constexpr int32_t state_is_f16 = (sizeof(SsmT) == 2) ? 1 : 0;
    const int32_t rows = 128;
    const int32_t kh = 4;
    const int32_t dk = 128;
    const int32_t vh = 8;
    const int32_t dv = 128;
    const int32_t gf = vh / kh;
    const int32_t num_gdn_layers = 3;
    const int32_t slots = 4;
    const int32_t target_slot = 2;
    const int32_t target_layer = 1;
    const int32_t conv_dim = 2 * kh * dk + vh * dv;

    const size_t conv_per_ls = (size_t)conv_dim * kConvK;
    const size_t ssm_per_ls  = (size_t)vh * dk * dv;
    const size_t total_conv_elems = (size_t)num_gdn_layers * slots * conv_per_ls;
    const size_t total_ssm_elems  = (size_t)num_gdn_layers * slots * ssm_per_ls;
    const size_t qkv_elems = (size_t)rows * conv_dim;
    const size_t ab_elems  = (size_t)rows * vh;
    const size_t out_elems = (size_t)rows * vh * dv;

    Xorshift32 rng(state_is_f16 ? 0x2468ACE1u : 0x13579BDFu);

    std::vector<half> h_qkv(qkv_elems);
    std::vector<half> h_a(ab_elems);
    std::vector<half> h_b(ab_elems);
    std::vector<half> h_conv_w((size_t)conv_dim * kConvK);
    std::vector<half> h_conv_b((size_t)conv_dim);
    std::vector<float> h_A_log((size_t)vh);
    std::vector<float> h_dt_bias((size_t)vh);
    std::vector<half> h_init_conv(total_conv_elems);
    std::vector<SsmT> h_init_ssm(total_ssm_elems);

    fill_rand_f16(h_qkv, rng, -0.35f, 0.35f);
    fill_rand_f16(h_a, rng, -1.5f, 0.5f);
    fill_rand_f16(h_b, rng, -1.0f, 1.0f);
    fill_rand_f16(h_conv_w, rng, -0.4f, 0.4f);
    fill_rand_f16(h_conv_b, rng, -0.15f, 0.15f);
    fill_rand_f32(h_A_log, rng, -2.5f, -0.5f);
    fill_rand_f32(h_dt_bias, rng, -1.0f, 0.5f);
    fill_rand_f16(h_init_conv, rng, -0.3f, 0.3f);
    if constexpr (sizeof(SsmT) == 4) {
        fill_rand_f32(h_init_ssm, rng, -0.2f, 0.2f);
    } else {
        fill_rand_f16(h_init_ssm, rng, -0.2f, 0.2f);
    }

    half* d_qkv = nullptr;
    half* d_a = nullptr;
    half* d_b = nullptr;
    half* d_conv_w = nullptr;
    half* d_conv_b = nullptr;
    float* d_A_log = nullptr;
    float* d_dt_bias = nullptr;
    half* d_base_conv = nullptr;
    SsmT* d_base_ssm = nullptr;
    half* d_spare_conv = nullptr;
    SsmT* d_spare_ssm = nullptr;
    half* d_ref_conv = nullptr;
    SsmT* d_ref_ssm = nullptr;
    half* d_keep_qkv = nullptr;
    half* d_keep_a = nullptr;
    half* d_keep_b = nullptr;
    half* d_conv_hist_init = nullptr;
    half* d_out = nullptr;
    int32_t* d_slots = nullptr;

    CUDA_CHECK(cudaMalloc(&d_qkv, qkv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a, ab_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, ab_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_conv_w, (size_t)conv_dim * kConvK * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_conv_b, (size_t)conv_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_A_log, (size_t)vh * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt_bias, (size_t)vh * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_base_conv, total_conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_base_ssm, total_ssm_elems * sizeof(SsmT)));
    CUDA_CHECK(cudaMalloc(&d_spare_conv, total_conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_spare_ssm, total_ssm_elems * sizeof(SsmT)));
    CUDA_CHECK(cudaMalloc(&d_ref_conv, total_conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ref_ssm, total_ssm_elems * sizeof(SsmT)));
    CUDA_CHECK(cudaMalloc(&d_keep_qkv, qkv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_keep_a, ab_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_keep_b, ab_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_conv_hist_init, (size_t)conv_dim * 3 * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, out_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_slots, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), qkv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), ab_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), ab_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_conv_w, h_conv_w.data(), (size_t)conv_dim * kConvK * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_conv_b, h_conv_b.data(), (size_t)conv_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_A_log, h_A_log.data(), (size_t)vh * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt_bias, h_dt_bias.data(), (size_t)vh * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, &target_slot, sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaStream_t aux_stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&aux_stream));

    // Step 1: Run 128-row speculative verify into spare buffers and verify base is untouched.
    CUDA_CHECK(cudaMemcpy(d_base_conv, h_init_conv.data(), total_conv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_base_ssm, h_init_ssm.data(), total_ssm_elems * sizeof(SsmT), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_spare_conv, 0, total_conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMemset(d_spare_ssm, 0, total_ssm_elems * sizeof(SsmT)));

    int st = es_gdn_step_proj_keep_v2(
        d_qkv, d_conv_w, d_conv_b,
        d_base_conv, d_base_ssm,
        d_spare_conv, d_spare_ssm,
        d_keep_qkv, d_keep_a, d_keep_b, d_conv_hist_init,
        d_a, d_b, d_A_log, d_dt_bias,
        d_slots, d_out,
        rows, kh, dk, vh, dv, num_gdn_layers, slots, gf, target_layer,
        state_is_f16, nullptr);
    if (st != (int)ES_OK) {
        std::fprintf(stderr, "es_gdn_step_proj_keep_v2 (%s) failed: %d\n", dtype_tag, st);
        ++fail_count;
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_base_conv_after_spec(total_conv_elems);
    std::vector<SsmT> h_base_ssm_after_spec(total_ssm_elems);
    CUDA_CHECK(cudaMemcpy(h_base_conv_after_spec.data(), d_base_conv, total_conv_elems * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_base_ssm_after_spec.data(), d_base_ssm, total_ssm_elems * sizeof(SsmT), cudaMemcpyDeviceToHost));

    float base_conv_drift = max_abs_diff_vec<half>(h_base_conv_after_spec, h_init_conv);
    float base_ssm_drift  = max_abs_diff_vec<SsmT>(h_base_ssm_after_spec, h_init_ssm);
    {
        char cname[96];
        std::snprintf(cname, sizeof(cname), "proj_keep_base_untouched_%s", dtype_tag);
        float mx = base_conv_drift > base_ssm_drift ? base_conv_drift : base_ssm_drift;
        report_case(cname, mx == 0.0f, mx, 0.0f, 0.0f, 0.0, 0.0, fail_count);
    }

    // Step 2: Compare sequential 1-by-1 stepping over `keep` tokens vs replay from captured projections.
    const int32_t keep_cases[] = {1, 7, 15, 31, 63, 127};
    std::vector<half> h_got_conv(total_conv_elems);
    std::vector<SsmT> h_got_ssm(total_ssm_elems);
    std::vector<half> h_ref_conv(total_conv_elems);
    std::vector<SsmT> h_ref_ssm(total_ssm_elems);

    for (int32_t keep : keep_cases) {
        // (a) Sequential 1-by-1 reference into d_ref_{conv,ssm}
        CUDA_CHECK(cudaMemcpy(d_ref_conv, h_init_conv.data(), total_conv_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ref_ssm, h_init_ssm.data(), total_ssm_elems * sizeof(SsmT), cudaMemcpyHostToDevice));
        for (int32_t t = 0; t < keep; ++t) {
            es_status_t rst = state_is_f16
                ? es_gdn_step_v2_f16state(
                      d_qkv + (size_t)t * conv_dim, d_conv_w, d_conv_b,
                      d_ref_conv, d_ref_ssm, nullptr, nullptr,
                      d_a + (size_t)t * vh, d_b + (size_t)t * vh, d_A_log, d_dt_bias,
                      d_slots, d_out + (size_t)t * vh * dv,
                      1, 1, kh, dk, vh, dv, num_gdn_layers, slots, gf, target_layer,
                      0, nullptr)
                : es_gdn_step_v2(
                      d_qkv + (size_t)t * conv_dim, d_conv_w, d_conv_b,
                      d_ref_conv, d_ref_ssm, nullptr, nullptr,
                      d_a + (size_t)t * vh, d_b + (size_t)t * vh, d_A_log, d_dt_bias,
                      d_slots, d_out + (size_t)t * vh * dv,
                      1, 1, kh, dk, vh, dv, num_gdn_layers, slots, gf, target_layer,
                      0, nullptr);
            ES_CHECK(rst);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_ref_conv.data(), d_ref_conv, total_conv_elems * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ref_ssm.data(), d_ref_ssm, total_ssm_elems * sizeof(SsmT), cudaMemcpyDeviceToHost));

        // (b) Reset base state to initial, run single-launch es_gdn_proj_replay_v2(keep) on aux_stream.
        CUDA_CHECK(cudaMemcpy(d_base_conv, h_init_conv.data(), total_conv_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_base_ssm, h_init_ssm.data(), total_ssm_elems * sizeof(SsmT), cudaMemcpyHostToDevice));

        int rpl_st = es_gdn_proj_replay_v2(
            d_keep_qkv, d_keep_a, d_keep_b, d_conv_hist_init,
            d_conv_w, d_conv_b, d_A_log, d_dt_bias,
            d_base_conv, d_base_ssm,
            d_slots, 0, keep,
            kh, dk, vh, dv, num_gdn_layers, slots, gf, target_layer,
            state_is_f16, reinterpret_cast<es_stream_t>(aux_stream));
        if (rpl_st != (int)ES_OK) {
            std::fprintf(stderr, "es_gdn_proj_replay_v2 (%s, keep=%d) failed: %d\n",
                         dtype_tag, keep, rpl_st);
            ++fail_count;
        }
        CUDA_CHECK(cudaStreamSynchronize(aux_stream));

        CUDA_CHECK(cudaMemcpy(h_got_conv.data(), d_base_conv, total_conv_elems * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_got_ssm.data(), d_base_ssm, total_ssm_elems * sizeof(SsmT), cudaMemcpyDeviceToHost));

        float conv_err = max_abs_diff_vec<half>(h_got_conv, h_ref_conv);
        ErrStats ssm_err = stats_vs_vec<SsmT>(h_got_ssm, h_ref_ssm);

        float us = 0.0f;
        if (args.bench && keep == 63) {
            CudaTimer timer;
            us = timer.measure_us([&]() {
                (void)es_gdn_proj_replay_v2(
                    d_keep_qkv, d_keep_a, d_keep_b, d_conv_hist_init,
                    d_conv_w, d_conv_b, d_A_log, d_dt_bias,
                    d_base_conv, d_base_ssm,
                    d_slots, 0, keep,
                    kh, dk, vh, dv, num_gdn_layers, slots, gf, target_layer,
                    state_is_f16, reinterpret_cast<es_stream_t>(aux_stream));
            }, args.warmup, args.iters, aux_stream);
        }

        char cname[96];
        std::snprintf(cname, sizeof(cname), "proj_replay_%s_keep%d", dtype_tag, keep);
        const bool pass = (conv_err == 0.0f) && (ssm_err.max_abs < 1e-3f);
        report_case(cname, pass, ssm_err.max_abs, ssm_err.rel_l2, us, 0.0, 0.0, fail_count);
    }

    // Step 3: Verify CUDA graph capture + replay on aux_stream (keep = 15).
    {
        const int32_t g_keep = 15;
        CUDA_CHECK(cudaMemcpy(d_ref_conv, h_init_conv.data(), total_conv_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ref_ssm, h_init_ssm.data(), total_ssm_elems * sizeof(SsmT), cudaMemcpyHostToDevice));
        for (int32_t t = 0; t < g_keep; ++t) {
            es_status_t rst = state_is_f16
                ? es_gdn_step_v2_f16state(
                      d_qkv + (size_t)t * conv_dim, d_conv_w, d_conv_b,
                      d_ref_conv, d_ref_ssm, nullptr, nullptr,
                      d_a + (size_t)t * vh, d_b + (size_t)t * vh, d_A_log, d_dt_bias,
                      d_slots, d_out + (size_t)t * vh * dv,
                      1, 1, kh, dk, vh, dv, num_gdn_layers, slots, gf, target_layer,
                      0, nullptr)
                : es_gdn_step_v2(
                      d_qkv + (size_t)t * conv_dim, d_conv_w, d_conv_b,
                      d_ref_conv, d_ref_ssm, nullptr, nullptr,
                      d_a + (size_t)t * vh, d_b + (size_t)t * vh, d_A_log, d_dt_bias,
                      d_slots, d_out + (size_t)t * vh * dv,
                      1, 1, kh, dk, vh, dv, num_gdn_layers, slots, gf, target_layer,
                      0, nullptr);
            ES_CHECK(rst);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_ref_conv.data(), d_ref_conv, total_conv_elems * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ref_ssm.data(), d_ref_ssm, total_ssm_elems * sizeof(SsmT), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(d_base_conv, h_init_conv.data(), total_conv_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_base_ssm, h_init_ssm.data(), total_ssm_elems * sizeof(SsmT), cudaMemcpyHostToDevice));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(aux_stream, cudaStreamCaptureModeGlobal));
        int gst = es_gdn_proj_replay_v2(
            d_keep_qkv, d_keep_a, d_keep_b, d_conv_hist_init,
            d_conv_w, d_conv_b, d_A_log, d_dt_bias,
            d_base_conv, d_base_ssm,
            d_slots, 0, g_keep,
            kh, dk, vh, dv, num_gdn_layers, slots, gf, target_layer,
            state_is_f16, reinterpret_cast<es_stream_t>(aux_stream));
        CUDA_CHECK(cudaStreamEndCapture(aux_stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(exec, aux_stream));
        CUDA_CHECK(cudaStreamSynchronize(aux_stream));
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));

        CUDA_CHECK(cudaMemcpy(h_got_conv.data(), d_base_conv, total_conv_elems * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_got_ssm.data(), d_base_ssm, total_ssm_elems * sizeof(SsmT), cudaMemcpyDeviceToHost));

        float conv_err = max_abs_diff_vec<half>(h_got_conv, h_ref_conv);
        ErrStats ssm_err = stats_vs_vec<SsmT>(h_got_ssm, h_ref_ssm);
        char cname[96];
        std::snprintf(cname, sizeof(cname), "proj_replay_graph_%s_keep15", dtype_tag);
        const bool pass = (gst == (int)ES_OK) && (conv_err == 0.0f) && (ssm_err.max_abs < 1e-3f);
        report_case(cname, pass, ssm_err.max_abs, ssm_err.rel_l2, 0.0f, 0.0, 0.0, fail_count);
    }

    CUDA_CHECK(cudaStreamDestroy(aux_stream));
    CUDA_CHECK(cudaFree(d_slots));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_conv_hist_init));
    CUDA_CHECK(cudaFree(d_keep_b));
    CUDA_CHECK(cudaFree(d_keep_a));
    CUDA_CHECK(cudaFree(d_keep_qkv));
    CUDA_CHECK(cudaFree(d_ref_ssm));
    CUDA_CHECK(cudaFree(d_ref_conv));
    CUDA_CHECK(cudaFree(d_spare_ssm));
    CUDA_CHECK(cudaFree(d_spare_conv));
    CUDA_CHECK(cudaFree(d_base_ssm));
    CUDA_CHECK(cudaFree(d_base_conv));
    CUDA_CHECK(cudaFree(d_dt_bias));
    CUDA_CHECK(cudaFree(d_A_log));
    CUDA_CHECK(cudaFree(d_conv_b));
    CUDA_CHECK(cudaFree(d_conv_w));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_qkv));
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    int fail_count = 0;

    // Validate negative/null argument guards.
    {
        int bad_cap = es_gdn_proj_keep_capture_v2(
            nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr,
            nullptr, 0, -1, 4, 128, 8, 128, 1, 1, 0, nullptr);
        int bad_rpl = es_gdn_proj_replay_v2(
            nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, 0, 5,
            4, 128, 8, 128, 1, 1, 2, 0, 0, nullptr);
        int noop_rpl = es_gdn_proj_replay_v2(
            nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, 0, 0,
            4, 128, 8, 128, 1, 1, 2, 0, 0, nullptr);
        bool pass = (bad_cap == (int)ES_ERR_INVALID_ARG) &&
                    (bad_rpl == (int)ES_ERR_INVALID_ARG) &&
                    (noop_rpl == (int)ES_OK);
        report_case("proj_replay_arg_guards", pass, 0.0f, 0.0f, 0.0f, 0.0, 0.0, fail_count);
    }

    run_suite_for_dtype<float>("f32", args, fail_count);
    run_suite_for_dtype<half>("f16", args, fail_count);

    // Direct batch-mode coverage: es_gdn_proj_keep_capture_batch_v2 & es_gdn_step_proj_keep_batch_v2.
    {
        const int32_t bsz = 2, seqlen = 4, kh = 2, dk = 128, vh = 4, dv = 128;
        const int32_t gf = vh / kh, num_layers = 1, slots = 4, layer_idx = 0;
        const int32_t conv_dim = 2 * kh * dk + vh * dv;
        const size_t conv_plane = (size_t)conv_dim * 4;
        // Contract layout of conv_hist_init: per-lane [conv_dim, 3] tapped halfs.
        const size_t hist_plane = (size_t)conv_dim * 3;
        const size_t ssm_plane = (size_t)vh * dk * dv;
        const size_t total_rows = (size_t)bsz * seqlen;

        Xorshift32 rng(0xBA7C41u);
        std::vector<half> h_qkv(total_rows * conv_dim), h_a(total_rows * vh), h_b(total_rows * vh);
        std::vector<half> h_cw(conv_plane), h_cb(conv_dim);
        std::vector<float> h_Alog(vh), h_dt(vh);
        std::vector<half> h_bconv((size_t)slots * conv_plane);
        std::vector<float> h_bssm((size_t)slots * ssm_plane);
        std::vector<int32_t> h_slots = {1, 3};
        fill_rand_f16(h_qkv, rng, -0.4f, 0.4f);
        fill_rand_f16(h_a, rng, -0.5f, 0.5f);
        fill_rand_f16(h_b, rng, -0.5f, 0.5f);
        fill_rand_f16(h_cw, rng, -0.3f, 0.3f);
        fill_rand_f16(h_cb, rng, -0.1f, 0.1f);
        fill_rand_f32(h_Alog, rng, -2.0f, -0.5f);
        fill_rand_f32(h_dt, rng, -0.4f, 0.4f);
        fill_rand_f16(h_bconv, rng, -0.2f, 0.2f);
        fill_rand_f32(h_bssm, rng, -0.1f, 0.1f);

        half *d_qkv = nullptr, *d_a = nullptr, *d_b = nullptr, *d_cw = nullptr, *d_cb = nullptr;
        half *d_bconv = nullptr, *d_sconv = nullptr, *d_kq = nullptr, *d_ka = nullptr, *d_kb = nullptr;
        half *d_ch = nullptr, *d_out = nullptr, *d_kq2 = nullptr, *d_ka2 = nullptr, *d_kb2 = nullptr, *d_ch2 = nullptr;
        float *d_Alog = nullptr, *d_dt = nullptr, *d_bssm = nullptr, *d_sssm = nullptr;
        int32_t* d_slots = nullptr;
        CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_cb, h_cb.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_Alog, h_Alog.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bconv, h_bconv.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_sconv, (size_t)bsz * conv_plane * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_bssm, h_bssm.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sssm, (size_t)bsz * ssm_plane * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_kq, total_rows * conv_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ka, total_rows * vh * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_kb, total_rows * vh * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ch, (size_t)bsz * hist_plane * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_kq2, total_rows * conv_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ka2, total_rows * vh * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_kb2, total_rows * vh * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ch2, (size_t)bsz * hist_plane * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, total_rows * vh * dv * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_slots, h_slots.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), h_cb.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bconv, h_bconv.data(), h_bconv.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bssm, h_bssm.data(), h_bssm.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_out, 0x7E, total_rows * vh * dv * sizeof(half)));
        // Poison capture scratch so every contract element must be written.
        CUDA_CHECK(cudaMemset(d_ch, 0x7E, (size_t)bsz * hist_plane * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_ch2, 0x7E, (size_t)bsz * hist_plane * sizeof(half)));

        int rc_cap = es_gdn_proj_keep_capture_batch_v2(
            d_qkv, d_a, d_b, d_bconv, d_kq, d_ka, d_kb, d_ch,
            d_slots, 0, bsz, seqlen, kh, dk, vh, dv, num_layers, slots, layer_idx, nullptr);
        int rc_stp = es_gdn_step_proj_keep_batch_v2(
            d_qkv, d_cw, d_cb, d_bconv, d_bssm, d_sconv, d_sssm,
            d_kq2, d_ka2, d_kb2, d_ch2, d_a, d_b, d_Alog, d_dt, d_slots, d_out,
            bsz, seqlen, kh, dk, vh, dv, num_layers, slots, gf, layer_idx, 0, nullptr);
        int rc_bad = es_gdn_proj_keep_capture_batch_v2(
            nullptr, d_a, d_b, d_bconv, d_kq, d_ka, d_kb, d_ch,
            d_slots, 0, bsz, seqlen, kh, dk, vh, dv, num_layers, slots, layer_idx, nullptr);
        int rc_bad2 = es_gdn_step_proj_keep_batch_v2(
            d_qkv, d_cw, d_cb, d_bconv, d_bssm, nullptr, nullptr,
            d_kq2, d_ka2, d_kb2, d_ch2, d_a, d_b, d_Alog, d_dt, d_slots, d_out,
            bsz, seqlen, kh, dk, vh, dv, num_layers, slots, gf, layer_idx, 0, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> got_kq(total_rows * conv_dim), got_kq2(total_rows * conv_dim);
        std::vector<half> got_ka(total_rows * vh), got_ka2(total_rows * vh);
        std::vector<half> got_kb(total_rows * vh), got_kb2(total_rows * vh);
        std::vector<half> got_ch((size_t)bsz * hist_plane), got_ch2((size_t)bsz * hist_plane);
        std::vector<half> after_bconv(h_bconv.size()), got_out(total_rows * vh * dv);
        std::vector<float> after_bssm(h_bssm.size());
        CUDA_CHECK(cudaMemcpy(got_kq.data(), d_kq, got_kq.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_kq2.data(), d_kq2, got_kq2.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_ka.data(), d_ka, got_ka.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_ka2.data(), d_ka2, got_ka2.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_kb.data(), d_kb, got_kb.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_kb2.data(), d_kb2, got_kb2.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_ch.data(), d_ch, got_ch.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_ch2.data(), d_ch2, got_ch2.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(after_bconv.data(), d_bconv, after_bconv.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(after_bssm.data(), d_bssm, after_bssm.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(half), cudaMemcpyDeviceToHost));

        // Independent oracle for the 3-tap conv history: source conv state slice [1..3]
        // of each lane's slot, laid out as [b, channel, 3] (contract stride conv_dim*3).
        std::vector<half> exp_ch((size_t)bsz * hist_plane);
        for (int32_t b = 0; b < bsz; ++b) {
            const half* src = h_bconv.data() + (size_t)h_slots[b] * conv_plane;
            half* dst = exp_ch.data() + (size_t)b * hist_plane;
            for (int32_t c = 0; c < conv_dim; ++c) {
                dst[(size_t)c * 3 + 0] = src[(size_t)c * 4 + 1];
                dst[(size_t)c * 3 + 1] = src[(size_t)c * 4 + 2];
                dst[(size_t)c * 3 + 2] = src[(size_t)c * 4 + 3];
            }
        }
        bool exact_cap = (std::memcmp(got_kq.data(), h_qkv.data(), got_kq.size() * sizeof(half)) == 0) &&
                         (std::memcmp(got_kq.data(), got_kq2.data(), got_kq.size() * sizeof(half)) == 0) &&
                         (std::memcmp(got_ka.data(), got_ka2.data(), got_ka.size() * sizeof(half)) == 0) &&
                         (std::memcmp(got_kb.data(), got_kb2.data(), got_kb.size() * sizeof(half)) == 0) &&
                         (std::memcmp(got_ch.data(), exp_ch.data(), got_ch.size() * sizeof(half)) == 0) &&
                         (std::memcmp(got_ch2.data(), exp_ch.data(), got_ch2.size() * sizeof(half)) == 0) &&
                         (std::memcmp(got_ch.data(), got_ch2.data(), got_ch.size() * sizeof(half)) == 0);
        bool base_ok = (std::memcmp(after_bconv.data(), h_bconv.data(), after_bconv.size() * sizeof(half)) == 0) &&
                       (std::memcmp(after_bssm.data(), h_bssm.data(), after_bssm.size() * sizeof(float)) == 0);
        bool out_fin = true;
        for (half h : got_out) {
            float f = f16_to_f32(h);
            if (!std::isfinite(f)) { out_fin = false; break; }
        }
        bool pass = (rc_cap == 0) && (rc_stp == 0) && (rc_bad == (int)ES_ERR_INVALID_ARG) &&
                    (rc_bad2 == (int)ES_ERR_INVALID_ARG) && exact_cap && base_ok && out_fin;
        report_case("proj_keep_capture_and_step_batch_v2", pass, pass ? 0.0f : 1.0f, 0.0f, 0.0f, 0.0, 0.0, fail_count);

        CUDA_CHECK(cudaFree(d_qkv));
        CUDA_CHECK(cudaFree(d_a));
        CUDA_CHECK(cudaFree(d_b));
        CUDA_CHECK(cudaFree(d_cw));
        CUDA_CHECK(cudaFree(d_cb));
        CUDA_CHECK(cudaFree(d_Alog));
        CUDA_CHECK(cudaFree(d_dt));
        CUDA_CHECK(cudaFree(d_bconv));
        CUDA_CHECK(cudaFree(d_sconv));
        CUDA_CHECK(cudaFree(d_bssm)); CUDA_CHECK(cudaFree(d_sssm));
        CUDA_CHECK(cudaFree(d_kq));
        CUDA_CHECK(cudaFree(d_ka));
        CUDA_CHECK(cudaFree(d_kb));
        CUDA_CHECK(cudaFree(d_ch));
        CUDA_CHECK(cudaFree(d_kq2));
        CUDA_CHECK(cudaFree(d_ka2));
        CUDA_CHECK(cudaFree(d_kb2));
        CUDA_CHECK(cudaFree(d_ch2));
        CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_slots));
    }

    // Law 33 NaN poison + readback, CUDA-event roofline, and sabotage RED arm.
    {
        law33::run_canary_self_test(fail_count);
        const int32_t kh = 4, dk = 128, vh = 8, dv = 128, rows = 8;
        const int32_t conv_dim = 2 * kh * dk + vh * dv;
        const size_t conv_plane = (size_t)conv_dim * kConvK;
        const size_t qkv_n = (size_t)rows * conv_dim;
        Xorshift32 rng(0x9012EFu);
        std::vector<half> h_qkv(qkv_n), h_a((size_t)rows * vh), h_b((size_t)rows * vh), h_bconv(conv_plane);
        fill_rand_f16(h_qkv, rng, -0.4f, 0.4f);
        fill_rand_f16(h_a, rng, -0.3f, 0.3f);
        fill_rand_f16(h_b, rng, -0.3f, 0.3f);
        fill_rand_f16(h_bconv, rng, -0.2f, 0.2f);

        law33::GuardedBuf<half> g_qkv(qkv_n), g_a(h_a.size()), g_b(h_b.size()), g_bconv(conv_plane);
        law33::GuardedBuf<half> g_kq(qkv_n), g_ka(h_a.size()), g_kb(h_b.size()), g_ch(conv_plane);
        law33::GuardedBuf<int32_t> g_slots(1);
        g_qkv.upload(h_qkv);
        g_a.upload(h_a);
        g_b.upload(h_b);
        g_bconv.upload(h_bconv);
        g_slots.upload(std::vector<int32_t>{0});
        g_kq.poison_and_verify(1);
        g_ka.poison_and_verify(2);
        g_kb.poison_and_verify(3);
        g_ch.poison_and_verify(4);

        int rc = es_gdn_proj_keep_capture_v2(
            g_qkv.cptr(), g_a.cptr(), g_b.cptr(), g_bconv.cptr(),
            g_kq.ptr(), g_ka.ptr(), g_kb.ptr(), g_ch.ptr(),
            g_slots.cptr(), 0, rows, kh, dk, vh, dv, 1, 1, 0, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got_kq = g_kq.download();
        bool clean_ok = (rc == 0) &&
                        (std::memcmp(got_kq.data(), h_qkv.data(), qkv_n * sizeof(half)) == 0) &&
                        g_kq.verify_canaries("proj_cap_kq") && g_ka.verify_canaries("proj_cap_ka") &&
                        g_kb.verify_canaries("proj_cap_kb") && g_ch.verify_canaries("proj_cap_ch");

        // Negative-control sabotage arm: perturb qkv[0] and verify captured buffer diverges.
        std::vector<half> h_qkv_sab = h_qkv;
        h_qkv_sab[0] = f32_to_f16(f16_to_f32(h_qkv[0]) + 1.0f);
        g_qkv.upload(h_qkv_sab);
        int rc_sab = es_gdn_proj_keep_capture_v2(
            g_qkv.cptr(), g_a.cptr(), g_b.cptr(), g_bconv.cptr(),
            g_kq.ptr(), g_ka.ptr(), g_kb.ptr(), g_ch.ptr(),
            g_slots.cptr(), 0, rows, kh, dk, vh, dv, 1, 1, 0, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto sab_kq = g_kq.download();
        float sab_diff = std::fabs(f16_to_f32(sab_kq[0]) - f16_to_f32(got_kq[0]));
        bool sab_ok = (rc_sab == 0) && (sab_diff > 0.5f) && g_kq.verify_canaries("proj_cap_kq_sab");
        report_case("proj_keep_capture_sabotage_qkv0_red", clean_ok && sab_ok,
                    sab_diff, 0.0f, 0.0f, 0.0, 0.0, fail_count);

        g_qkv.upload(h_qkv);
        const double bytes_moved = static_cast<double>(2u * (qkv_n + h_a.size() + h_b.size() + conv_plane)) * sizeof(half);
        auto rm = law33::measure_roofline(3, 20, bytes_moved, [&]() {
            ES_CHECK((es_status_t)es_gdn_proj_keep_capture_v2(
                g_qkv.cptr(), g_a.cptr(), g_b.cptr(), g_bconv.cptr(),
                g_kq.ptr(), g_ka.ptr(), g_kb.ptr(), g_ch.ptr(),
                g_slots.cptr(), 0, rows, kh, dk, vh, dv, 1, 1, 0, nullptr));
        });
        law33::report_roofline("proj_keep_capture_roofline", clean_ok, clean_ok ? 0.0 : 1.0, 0.0, rm,
                               "proj_keep_capture_v2 copy/snapshot bytes moved", fail_count);
    }

    if (fail_count != 0) {
        std::fprintf(stderr, "test_gdn_proj_replay FAILED (%d cases)\n", fail_count);
        return 1;
    }
    std::printf("test_gdn_proj_replay ALL PASSED\n");
    return 0;
}
