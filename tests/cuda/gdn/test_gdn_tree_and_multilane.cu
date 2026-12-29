// Scope: GDN Strahler tree verification/commit and multi-lane projection replay verification.
// Targets: es_gdn_tree_{keep_commit,verify_strahler}_v2, es_gdn_proj_replay_many_v2,
//   es_gdn_step_v2{,_f16state}.
// Invariants: max_abs and rel_l2 equivalence against sequential reference across tree branches and lanes.
#include "es_kernels/gdn.h"
#include "test_common.cuh"

extern "C" {

int es_gdn_tree_verify_strahler_v2(
    const void* qkv,
    const void* conv_w,
    const void* conv_b,
    const void* base_conv_state,
    const void* base_ssm_state,
    const void* a_proj,
    const void* b_proj,
    const void* A_log,
    const void* dt_bias,
    const int32_t* parent_idx,
    const int32_t* d_slots,
    int32_t slot,
    void* keep_qkv,
    void* keep_a,
    void* keep_b,
    void* conv_hist_init,
    void* out,
    int32_t num_nodes,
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

int es_gdn_tree_keep_commit_v2(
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
    const int32_t* accepted_nodes,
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

int es_gdn_proj_replay_many_v2(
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
    const int32_t* d_keep,
    int32_t num_lanes,
    int32_t lane_proj_stride,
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

template <typename T>
float max_abs_diff_vec(const std::vector<T>& a, const std::vector<T>& b);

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

template <typename T>
ErrStats stats_vs_vec(const std::vector<T>& got, const std::vector<T>& ref) {
    double num = 0.0, den = 0.0;
    float mx = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        float g = 0.0f, r = 0.0f;
        if constexpr (sizeof(T) == 4) {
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
void run_tree_suite(const char* dtype_tag, const TestArgs& args, int& fail_count) {
    constexpr int32_t state_is_f16 = (sizeof(SsmT) == 2) ? 1 : 0;
    constexpr int32_t num_nodes = 15;
    // 15-node branching tree: branching factor 4, depth 4.
    //   depth 1: 0
    //   depth 2: 1, 2, 3, 4 (children of 0)
    //   depth 3: 5, 6, 7, 8 (children of 1), 13, 14 (children of 2)
    //   depth 4: 9, 10, 11, 12 (children of 5)
    const int32_t h_parent[num_nodes] = {
        -1,
         0, 0, 0, 0,
         1, 1, 1, 1,
         5, 5, 5, 5,
         2, 2
    };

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
    const size_t qkv_elems = (size_t)num_nodes * conv_dim;
    const size_t ab_elems  = (size_t)num_nodes * vh;
    const size_t out_elems = (size_t)num_nodes * vh * dv;

    Xorshift32 rng(state_is_f16 ? 0x33445566u : 0x11223344u);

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
    half* d_ref_conv = nullptr;
    SsmT* d_ref_ssm = nullptr;
    half* d_keep_qkv = nullptr;
    half* d_keep_a = nullptr;
    half* d_keep_b = nullptr;
    half* d_conv_hist_init = nullptr;
    half* d_tree_out = nullptr;
    half* d_ref_step_out = nullptr;
    int32_t* d_parent = nullptr;
    int32_t* d_slots = nullptr;
    int32_t* d_acc = nullptr;

    CUDA_CHECK(cudaMalloc(&d_qkv, qkv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_a, ab_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, ab_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_conv_w, (size_t)conv_dim * kConvK * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_conv_b, (size_t)conv_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_A_log, (size_t)vh * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt_bias, (size_t)vh * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_base_conv, total_conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_base_ssm, total_ssm_elems * sizeof(SsmT)));
    CUDA_CHECK(cudaMalloc(&d_ref_conv, total_conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ref_ssm, total_ssm_elems * sizeof(SsmT)));
    CUDA_CHECK(cudaMalloc(&d_keep_qkv, qkv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_keep_a, ab_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_keep_b, ab_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_conv_hist_init, (size_t)conv_dim * 3 * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_tree_out, out_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ref_step_out, (size_t)vh * dv * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_parent, (size_t)num_nodes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_slots, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_acc, (size_t)num_nodes * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), qkv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), ab_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), ab_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_conv_w, h_conv_w.data(), (size_t)conv_dim * kConvK * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_conv_b, h_conv_b.data(), (size_t)conv_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_A_log, h_A_log.data(), (size_t)vh * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt_bias, h_dt_bias.data(), (size_t)vh * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_parent, h_parent, (size_t)num_nodes * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, &target_slot, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_base_conv, h_init_conv.data(), total_conv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_base_ssm, h_init_ssm.data(), total_ssm_elems * sizeof(SsmT), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_tree_out, 0, out_elems * sizeof(half)));

    cudaStream_t aux_stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&aux_stream));

    // 1. Run Strahler-DFS tree verify (read-only on base_ssm_state/base_conv_state).
    int vst = es_gdn_tree_verify_strahler_v2(
        d_qkv, d_conv_w, d_conv_b,
        d_base_conv, d_base_ssm,
        d_a, d_b, d_A_log, d_dt_bias,
        d_parent, d_slots, 0,
        d_keep_qkv, d_keep_a, d_keep_b, d_conv_hist_init,
        d_tree_out, num_nodes,
        kh, dk, vh, dv, num_gdn_layers, slots, gf, target_layer,
        state_is_f16, nullptr);
    if (vst != (int)ES_OK) {
        std::fprintf(stderr, "es_gdn_tree_verify_strahler_v2 (%s) failed: %d\n", dtype_tag, vst);
        ++fail_count;
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // 1a. Verify base_conv_state and base_ssm_state were not mutated.
    std::vector<half> h_base_conv_after(total_conv_elems);
    std::vector<SsmT> h_base_ssm_after(total_ssm_elems);
    CUDA_CHECK(cudaMemcpy(h_base_conv_after.data(), d_base_conv, total_conv_elems * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_base_ssm_after.data(), d_base_ssm, total_ssm_elems * sizeof(SsmT), cudaMemcpyDeviceToHost));
    {
        float dc = max_abs_diff_vec<half>(h_base_conv_after, h_init_conv);
        float ds = max_abs_diff_vec<SsmT>(h_base_ssm_after, h_init_ssm);
        float mx = dc > ds ? dc : ds;
        char cname[96];
        std::snprintf(cname, sizeof(cname), "tree_verify_base_untouched_%s", dtype_tag);
        report_case(cname, mx == 0.0f, mx, 0.0f, 0.0f, 0.0, 0.0, fail_count);
    }

    // 1b. Compare EVERY node's tree output against an independent root-to-node sequential GDN run.
    std::vector<half> h_tree_out(out_elems);
    CUDA_CHECK(cudaMemcpy(h_tree_out.data(), d_tree_out, out_elems * sizeof(half), cudaMemcpyDeviceToHost));

    std::vector<half> h_ref_all_out(out_elems);
    std::vector<half> h_step_out((size_t)vh * dv);
    for (int32_t u = 0; u < num_nodes; ++u) {
        int32_t path[num_nodes];
        int32_t plen = 0;
        for (int32_t cur = u; cur >= 0; cur = h_parent[cur]) {
            path[plen++] = cur;
        }
        CUDA_CHECK(cudaMemcpy(d_ref_conv, h_init_conv.data(), total_conv_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ref_ssm, h_init_ssm.data(), total_ssm_elems * sizeof(SsmT), cudaMemcpyHostToDevice));
        for (int32_t idx = plen - 1; idx >= 0; --idx) {
            int32_t node = path[idx];
            es_status_t rst = state_is_f16
                ? es_gdn_step_v2_f16state(
                      d_qkv + (size_t)node * conv_dim, d_conv_w, d_conv_b,
                      d_ref_conv, d_ref_ssm, nullptr, nullptr,
                      d_a + (size_t)node * vh, d_b + (size_t)node * vh, d_A_log, d_dt_bias,
                      d_slots, d_ref_step_out,
                      1, 1, kh, dk, vh, dv, num_gdn_layers, slots, gf, target_layer,
                      0, nullptr)
                : es_gdn_step_v2(
                      d_qkv + (size_t)node * conv_dim, d_conv_w, d_conv_b,
                      d_ref_conv, d_ref_ssm, nullptr, nullptr,
                      d_a + (size_t)node * vh, d_b + (size_t)node * vh, d_A_log, d_dt_bias,
                      d_slots, d_ref_step_out,
                      1, 1, kh, dk, vh, dv, num_gdn_layers, slots, gf, target_layer,
                      0, nullptr);
            ES_CHECK(rst);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_step_out.data(), d_ref_step_out, (size_t)vh * dv * sizeof(half), cudaMemcpyDeviceToHost));
        std::memcpy(h_ref_all_out.data() + (size_t)u * vh * dv, h_step_out.data(), (size_t)vh * dv * sizeof(half));
    }

    {
        ErrStats out_err = stats_vs_vec<half>(h_tree_out, h_ref_all_out);
        float us = 0.0f;
        if (args.bench) {
            CudaTimer timer;
            us = timer.measure_us([&]() {
                (void)es_gdn_tree_verify_strahler_v2(
                    d_qkv, d_conv_w, d_conv_b,
                    d_base_conv, d_base_ssm,
                    d_a, d_b, d_A_log, d_dt_bias,
                    d_parent, d_slots, 0,
                    d_keep_qkv, d_keep_a, d_keep_b, d_conv_hist_init,
                    d_tree_out, num_nodes,
                    kh, dk, vh, dv, num_gdn_layers, slots, gf, target_layer,
                    state_is_f16, nullptr);
            }, args.warmup, args.iters, nullptr);
        }
        char cname[96];
        std::snprintf(cname, sizeof(cname), "tree_verify_strahler_15n_%s", dtype_tag);
        report_case(cname, out_err.max_abs < 1e-3f, out_err.max_abs, out_err.rel_l2, us, 0.0, 0.0, fail_count);
    }

    // 2. Verify es_gdn_tree_keep_commit_v2 on a depth-4 root-to-leaf path (including CUDA Graph).
    const int32_t commit_paths[2][4] = {
        {0, 1, 5, 11},  // depth 4
        {0, 2, 14, -1}  // depth 3
    };
    const int32_t commit_lens[2] = {4, 3};

    std::vector<half> h_ref_conv(total_conv_elems);
    std::vector<SsmT> h_ref_ssm(total_ssm_elems);
    std::vector<half> h_got_conv(total_conv_elems);
    std::vector<SsmT> h_got_ssm(total_ssm_elems);

    for (int p = 0; p < 2; ++p) {
        const int32_t keep = commit_lens[p];
        CUDA_CHECK(cudaMemcpy(d_acc, commit_paths[p], (size_t)keep * sizeof(int32_t), cudaMemcpyHostToDevice));

        // Sequential reference along accepted path.
        CUDA_CHECK(cudaMemcpy(d_ref_conv, h_init_conv.data(), total_conv_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ref_ssm, h_init_ssm.data(), total_ssm_elems * sizeof(SsmT), cudaMemcpyHostToDevice));
        for (int32_t t = 0; t < keep; ++t) {
            int32_t node = commit_paths[p][t];
            es_status_t rst = state_is_f16
                ? es_gdn_step_v2_f16state(
                      d_qkv + (size_t)node * conv_dim, d_conv_w, d_conv_b,
                      d_ref_conv, d_ref_ssm, nullptr, nullptr,
                      d_a + (size_t)node * vh, d_b + (size_t)node * vh, d_A_log, d_dt_bias,
                      d_slots, d_ref_step_out,
                      1, 1, kh, dk, vh, dv, num_gdn_layers, slots, gf, target_layer,
                      0, nullptr)
                : es_gdn_step_v2(
                      d_qkv + (size_t)node * conv_dim, d_conv_w, d_conv_b,
                      d_ref_conv, d_ref_ssm, nullptr, nullptr,
                      d_a + (size_t)node * vh, d_b + (size_t)node * vh, d_A_log, d_dt_bias,
                      d_slots, d_ref_step_out,
                      1, 1, kh, dk, vh, dv, num_gdn_layers, slots, gf, target_layer,
                      0, nullptr);
            ES_CHECK(rst);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_ref_conv.data(), d_ref_conv, total_conv_elems * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ref_ssm.data(), d_ref_ssm, total_ssm_elems * sizeof(SsmT), cudaMemcpyDeviceToHost));

        // Reset base state and commit via es_gdn_tree_keep_commit_v2 (graph-captured on p == 0).
        CUDA_CHECK(cudaMemcpy(d_base_conv, h_init_conv.data(), total_conv_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_base_ssm, h_init_ssm.data(), total_ssm_elems * sizeof(SsmT), cudaMemcpyHostToDevice));

        int cst = (int)ES_OK;
        if (p == 0) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(aux_stream, cudaStreamCaptureModeGlobal));
            cst = es_gdn_tree_keep_commit_v2(
                d_keep_qkv, d_keep_a, d_keep_b, d_conv_hist_init,
                d_conv_w, d_conv_b, d_A_log, d_dt_bias,
                d_base_conv, d_base_ssm,
                d_acc, d_slots, 0, keep,
                kh, dk, vh, dv, num_gdn_layers, slots, gf, target_layer,
                state_is_f16, reinterpret_cast<es_stream_t>(aux_stream));
            CUDA_CHECK(cudaStreamEndCapture(aux_stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(exec, aux_stream));
            CUDA_CHECK(cudaStreamSynchronize(aux_stream));
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
        } else {
            cst = es_gdn_tree_keep_commit_v2(
                d_keep_qkv, d_keep_a, d_keep_b, d_conv_hist_init,
                d_conv_w, d_conv_b, d_A_log, d_dt_bias,
                d_base_conv, d_base_ssm,
                d_acc, d_slots, 0, keep,
                kh, dk, vh, dv, num_gdn_layers, slots, gf, target_layer,
                state_is_f16, reinterpret_cast<es_stream_t>(aux_stream));
            CUDA_CHECK(cudaStreamSynchronize(aux_stream));
        }

        CUDA_CHECK(cudaMemcpy(h_got_conv.data(), d_base_conv, total_conv_elems * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_got_ssm.data(), d_base_ssm, total_ssm_elems * sizeof(SsmT), cudaMemcpyDeviceToHost));

        float conv_err = max_abs_diff_vec<half>(h_got_conv, h_ref_conv);
        ErrStats ssm_err = stats_vs_vec<SsmT>(h_got_ssm, h_ref_ssm);

        char cname[96];
        std::snprintf(cname, sizeof(cname), "tree_keep_commit_%s_path%d_k%d", dtype_tag, p, keep);
        bool pass = (cst == (int)ES_OK) && (conv_err == 0.0f) && (ssm_err.max_abs < 1e-3f);
        report_case(cname, pass, ssm_err.max_abs, ssm_err.rel_l2, 0.0f, 0.0, 0.0, fail_count);
    }

    CUDA_CHECK(cudaStreamDestroy(aux_stream));
    CUDA_CHECK(cudaFree(d_acc));
    CUDA_CHECK(cudaFree(d_slots));
    CUDA_CHECK(cudaFree(d_parent));
    CUDA_CHECK(cudaFree(d_ref_step_out));
    CUDA_CHECK(cudaFree(d_tree_out));
    CUDA_CHECK(cudaFree(d_conv_hist_init));
    CUDA_CHECK(cudaFree(d_keep_b));
    CUDA_CHECK(cudaFree(d_keep_a));
    CUDA_CHECK(cudaFree(d_keep_qkv));
    CUDA_CHECK(cudaFree(d_ref_ssm));
    CUDA_CHECK(cudaFree(d_ref_conv));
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

template <typename SsmT>
void run_multilane_suite(const char* dtype_tag, const TestArgs& args, int& fail_count) {
    constexpr int32_t state_is_f16 = (sizeof(SsmT) == 2) ? 1 : 0;
    constexpr int32_t num_lanes = 8;
    constexpr int32_t lane_proj_stride = 128;
    const int32_t h_lane_slots[num_lanes] = {1, 3, 0, 7, 5, 10, 2, 9};
    const int32_t h_lane_keep[num_lanes]  = {0, 1, 3, 7, 15, 31, 63, 127};

    const int32_t kh = 4;
    const int32_t dk = 128;
    const int32_t vh = 8;
    const int32_t dv = 128;
    const int32_t gf = vh / kh;
    const int32_t num_gdn_layers = 3;
    const int32_t slots = 12;
    const int32_t target_layer = 1;
    const int32_t conv_dim = 2 * kh * dk + vh * dv;

    const size_t conv_per_ls = (size_t)conv_dim * kConvK;
    const size_t ssm_per_ls  = (size_t)vh * dk * dv;
    const size_t total_conv_elems = (size_t)num_gdn_layers * slots * conv_per_ls;
    const size_t total_ssm_elems  = (size_t)num_gdn_layers * slots * ssm_per_ls;
    const size_t qkv_elems  = (size_t)num_lanes * lane_proj_stride * conv_dim;
    const size_t ab_elems   = (size_t)num_lanes * lane_proj_stride * vh;
    const size_t hist_elems = (size_t)num_lanes * conv_dim * 3;

    Xorshift32 rng(state_is_f16 ? 0xAABBCCDDu : 0x55667788u);

    std::vector<half> h_keep_qkv(qkv_elems);
    std::vector<half> h_keep_a(ab_elems);
    std::vector<half> h_keep_b(ab_elems);
    std::vector<half> h_conv_hist_init(hist_elems);
    std::vector<half> h_conv_w((size_t)conv_dim * kConvK);
    std::vector<half> h_conv_b((size_t)conv_dim);
    std::vector<float> h_A_log((size_t)vh);
    std::vector<float> h_dt_bias((size_t)vh);
    std::vector<half> h_init_conv(total_conv_elems);
    std::vector<SsmT> h_init_ssm(total_ssm_elems);

    fill_rand_f16(h_keep_qkv, rng, -0.35f, 0.35f);
    fill_rand_f16(h_keep_a, rng, -1.5f, 0.5f);
    fill_rand_f16(h_keep_b, rng, -1.0f, 1.0f);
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

    // Populate per-lane initial 3-tap conv history from h_init_conv[target_layer, slot_b, :, 1..3].
    for (int32_t b = 0; b < num_lanes; ++b) {
        int32_t sl = h_lane_slots[b];
        size_t ls = (size_t)target_layer * slots + (size_t)sl;
        const half* src = h_init_conv.data() + ls * conv_per_ls;
        half* dst = h_conv_hist_init.data() + (size_t)b * conv_dim * 3;
        for (int32_t c = 0; c < conv_dim; ++c) {
            dst[(size_t)c * 3 + 0] = src[(size_t)c * kConvK + 1];
            dst[(size_t)c * 3 + 1] = src[(size_t)c * kConvK + 2];
            dst[(size_t)c * 3 + 2] = src[(size_t)c * kConvK + 3];
        }
    }

    half* d_keep_qkv = nullptr;
    half* d_keep_a = nullptr;
    half* d_keep_b = nullptr;
    half* d_conv_hist_init = nullptr;
    half* d_conv_w = nullptr;
    half* d_conv_b = nullptr;
    float* d_A_log = nullptr;
    float* d_dt_bias = nullptr;
    half* d_base_conv = nullptr;
    SsmT* d_base_ssm = nullptr;
    half* d_ref_conv = nullptr;
    SsmT* d_ref_ssm = nullptr;
    half* d_ref_out = nullptr;
    int32_t* d_slots = nullptr;
    int32_t* d_keep = nullptr;
    int32_t* d_single_slot = nullptr;

    CUDA_CHECK(cudaMalloc(&d_keep_qkv, qkv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_keep_a, ab_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_keep_b, ab_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_conv_hist_init, hist_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_conv_w, (size_t)conv_dim * kConvK * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_conv_b, (size_t)conv_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_A_log, (size_t)vh * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt_bias, (size_t)vh * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_base_conv, total_conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_base_ssm, total_ssm_elems * sizeof(SsmT)));
    CUDA_CHECK(cudaMalloc(&d_ref_conv, total_conv_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ref_ssm, total_ssm_elems * sizeof(SsmT)));
    CUDA_CHECK(cudaMalloc(&d_ref_out, (size_t)vh * dv * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_slots, (size_t)num_lanes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_keep, (size_t)num_lanes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_single_slot, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_keep_qkv, h_keep_qkv.data(), qkv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_keep_a, h_keep_a.data(), ab_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_keep_b, h_keep_b.data(), ab_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_conv_hist_init, h_conv_hist_init.data(), hist_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_conv_w, h_conv_w.data(), (size_t)conv_dim * kConvK * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_conv_b, h_conv_b.data(), (size_t)conv_dim * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_A_log, h_A_log.data(), (size_t)vh * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt_bias, h_dt_bias.data(), (size_t)vh * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, h_lane_slots, (size_t)num_lanes * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_keep, h_lane_keep, (size_t)num_lanes * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Sequential 1-by-1 reference per lane into d_ref_conv / d_ref_ssm.
    CUDA_CHECK(cudaMemcpy(d_ref_conv, h_init_conv.data(), total_conv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ref_ssm, h_init_ssm.data(), total_ssm_elems * sizeof(SsmT), cudaMemcpyHostToDevice));

    for (int32_t b = 0; b < num_lanes; ++b) {
        const int32_t sl = h_lane_slots[b];
        const int32_t kp = h_lane_keep[b];
        if (kp == 0) continue;
        CUDA_CHECK(cudaMemcpy(d_single_slot, &sl, sizeof(int32_t), cudaMemcpyHostToDevice));
        const half* lane_qkv = d_keep_qkv + (size_t)b * lane_proj_stride * conv_dim;
        const half* lane_a   = d_keep_a   + (size_t)b * lane_proj_stride * vh;
        const half* lane_b   = d_keep_b   + (size_t)b * lane_proj_stride * vh;
        for (int32_t t = 0; t < kp; ++t) {
            es_status_t rst = state_is_f16
                ? es_gdn_step_v2_f16state(
                      lane_qkv + (size_t)t * conv_dim, d_conv_w, d_conv_b,
                      d_ref_conv, d_ref_ssm, nullptr, nullptr,
                      lane_a + (size_t)t * vh, lane_b + (size_t)t * vh, d_A_log, d_dt_bias,
                      d_single_slot, d_ref_out,
                      1, 1, kh, dk, vh, dv, num_gdn_layers, slots, gf, target_layer,
                      0, nullptr)
                : es_gdn_step_v2(
                      lane_qkv + (size_t)t * conv_dim, d_conv_w, d_conv_b,
                      d_ref_conv, d_ref_ssm, nullptr, nullptr,
                      lane_a + (size_t)t * vh, lane_b + (size_t)t * vh, d_A_log, d_dt_bias,
                      d_single_slot, d_ref_out,
                      1, 1, kh, dk, vh, dv, num_gdn_layers, slots, gf, target_layer,
                      0, nullptr);
            ES_CHECK(rst);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_ref_conv(total_conv_elems);
    std::vector<SsmT> h_ref_ssm(total_ssm_elems);
    std::vector<half> h_got_conv(total_conv_elems);
    std::vector<SsmT> h_got_ssm(total_ssm_elems);
    CUDA_CHECK(cudaMemcpy(h_ref_conv.data(), d_ref_conv, total_conv_elems * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref_ssm.data(), d_ref_ssm, total_ssm_elems * sizeof(SsmT), cudaMemcpyDeviceToHost));

    cudaStream_t aux_stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&aux_stream));

    // Single-launch batched multi-lane replay on aux_stream.
    CUDA_CHECK(cudaMemcpy(d_base_conv, h_init_conv.data(), total_conv_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_base_ssm, h_init_ssm.data(), total_ssm_elems * sizeof(SsmT), cudaMemcpyHostToDevice));

    int mst = es_gdn_proj_replay_many_v2(
        d_keep_qkv, d_keep_a, d_keep_b, d_conv_hist_init,
        d_conv_w, d_conv_b, d_A_log, d_dt_bias,
        d_base_conv, d_base_ssm,
        d_slots, d_keep, num_lanes, lane_proj_stride,
        kh, dk, vh, dv, num_gdn_layers, slots, gf, target_layer,
        state_is_f16, reinterpret_cast<es_stream_t>(aux_stream));
    CUDA_CHECK(cudaStreamSynchronize(aux_stream));

    CUDA_CHECK(cudaMemcpy(h_got_conv.data(), d_base_conv, total_conv_elems * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_got_ssm.data(), d_base_ssm, total_ssm_elems * sizeof(SsmT), cudaMemcpyDeviceToHost));

    // Compare ALL slots and ALL layers (verifies all 8 active lanes + keep==0 + bystander slots).
    float conv_err = max_abs_diff_vec<half>(h_got_conv, h_ref_conv);
    ErrStats ssm_err = stats_vs_vec<SsmT>(h_got_ssm, h_ref_ssm);

    float us = 0.0f;
    if (args.bench) {
        CudaTimer timer;
        us = timer.measure_us([&]() {
            (void)es_gdn_proj_replay_many_v2(
                d_keep_qkv, d_keep_a, d_keep_b, d_conv_hist_init,
                d_conv_w, d_conv_b, d_A_log, d_dt_bias,
                d_base_conv, d_base_ssm,
                d_slots, d_keep, num_lanes, lane_proj_stride,
                kh, dk, vh, dv, num_gdn_layers, slots, gf, target_layer,
                state_is_f16, reinterpret_cast<es_stream_t>(aux_stream));
        }, args.warmup, args.iters, aux_stream);
    }

    {
        char cname[96];
        std::snprintf(cname, sizeof(cname), "proj_replay_many_8lanes_%s", dtype_tag);
        bool pass = (mst == (int)ES_OK) && (conv_err == 0.0f) && (ssm_err.max_abs < 1e-3f);
        report_case(cname, pass, ssm_err.max_abs, ssm_err.rel_l2, us, 0.0, 0.0, fail_count);
    }

    // Verify CUDA Graph capture + replay of es_gdn_proj_replay_many_v2 on aux_stream.
    {
        CUDA_CHECK(cudaMemcpy(d_base_conv, h_init_conv.data(), total_conv_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_base_ssm, h_init_ssm.data(), total_ssm_elems * sizeof(SsmT), cudaMemcpyHostToDevice));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(aux_stream, cudaStreamCaptureModeGlobal));
        int gst = es_gdn_proj_replay_many_v2(
            d_keep_qkv, d_keep_a, d_keep_b, d_conv_hist_init,
            d_conv_w, d_conv_b, d_A_log, d_dt_bias,
            d_base_conv, d_base_ssm,
            d_slots, d_keep, num_lanes, lane_proj_stride,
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

        float g_conv_err = max_abs_diff_vec<half>(h_got_conv, h_ref_conv);
        ErrStats g_ssm_err = stats_vs_vec<SsmT>(h_got_ssm, h_ref_ssm);

        char cname[96];
        std::snprintf(cname, sizeof(cname), "proj_replay_many_graph_%s", dtype_tag);
        bool pass = (gst == (int)ES_OK) && (g_conv_err == 0.0f) && (g_ssm_err.max_abs < 1e-3f);
        report_case(cname, pass, g_ssm_err.max_abs, g_ssm_err.rel_l2, 0.0f, 0.0, 0.0, fail_count);
    }

    CUDA_CHECK(cudaStreamDestroy(aux_stream));
    CUDA_CHECK(cudaFree(d_single_slot));
    CUDA_CHECK(cudaFree(d_keep));
    CUDA_CHECK(cudaFree(d_slots));
    CUDA_CHECK(cudaFree(d_ref_out));
    CUDA_CHECK(cudaFree(d_ref_ssm));
    CUDA_CHECK(cudaFree(d_ref_conv));
    CUDA_CHECK(cudaFree(d_base_ssm));
    CUDA_CHECK(cudaFree(d_base_conv));
    CUDA_CHECK(cudaFree(d_dt_bias));
    CUDA_CHECK(cudaFree(d_A_log));
    CUDA_CHECK(cudaFree(d_conv_b));
    CUDA_CHECK(cudaFree(d_conv_w));
    CUDA_CHECK(cudaFree(d_conv_hist_init));
    CUDA_CHECK(cudaFree(d_keep_b));
    CUDA_CHECK(cudaFree(d_keep_a));
    CUDA_CHECK(cudaFree(d_keep_qkv));
}

}  // namespace

int main(int argc, char** argv) {
    TestArgs args = parse_test_args(argc, argv);
    int fail_count = 0;

    // Validate argument guards.
    {
        int bad_tree = es_gdn_tree_verify_strahler_v2(
            nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr,
            17, 4, 128, 8, 128, 1, 1, 2, 0, 0, nullptr);
        int noop_commit = es_gdn_tree_keep_commit_v2(
            nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, 0, 0,
            4, 128, 8, 128, 1, 1, 2, 0, 0, nullptr);
        int bad_commit = es_gdn_tree_keep_commit_v2(
            nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, 0, 17,
            4, 128, 8, 128, 1, 1, 2, 0, 0, nullptr);
        int noop_many = es_gdn_proj_replay_many_v2(
            nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, 0, 128,
            4, 128, 8, 128, 1, 1, 2, 0, 0, nullptr);
        int bad_many = es_gdn_proj_replay_many_v2(
            nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, 17, 128,
            4, 128, 8, 128, 1, 1, 2, 0, 0, nullptr);
        bool pass = (bad_tree == (int)ES_ERR_INVALID_ARG) &&
                    (noop_commit == (int)ES_OK) &&
                    (bad_commit == (int)ES_ERR_INVALID_ARG) &&
                    (noop_many == (int)ES_OK) &&
                    (bad_many == (int)ES_ERR_INVALID_ARG);
        report_case("tree_and_multilane_arg_guards", pass, 0.0f, 0.0f, 0.0f, 0.0, 0.0, fail_count);
    }

    run_tree_suite<float>("f32", args, fail_count);
    run_tree_suite<half>("f16", args, fail_count);
    run_multilane_suite<float>("f32", args, fail_count);
    run_multilane_suite<half>("f16", args, fail_count);

    // Law 33 NaN poison + readback, CUDA-event roofline, and sabotage RED arm.
    {
        law33::run_canary_self_test(fail_count);
        const int32_t kh = 4, dk = 128, vh = 8, dv = 128, gf = vh / kh, num_nodes = 4;
        const int32_t width = 2 * kh * dk + vh * dv;
        const size_t conv_n = (size_t)width * kConvK;
        const size_t ssm_n = (size_t)vh * dk * dv;
        const size_t out_n = (size_t)num_nodes * vh * dv;
        Xorshift32 rng(0x7EE3A1u);
        std::vector<half> h_qkv((size_t)num_nodes * width), h_cw(conv_n), h_cb(width);
        std::vector<half> h_a((size_t)num_nodes * vh), h_b((size_t)num_nodes * vh), h_bconv(conv_n);
        std::vector<float> h_A(vh), h_dt(vh), h_bssm(ssm_n);
        fill_rand_f16(h_qkv, rng, -0.3f, 0.3f);
        fill_rand_f16(h_cw, rng, -0.2f, 0.2f);
        fill_rand_f16(h_cb, rng, -0.1f, 0.1f);
        fill_rand_f16(h_a, rng, -0.4f, 0.4f);
        fill_rand_f16(h_b, rng, -0.4f, 0.4f);
        fill_rand_f16(h_bconv, rng, -0.2f, 0.2f);
        fill_rand_f32(h_A, rng, -1.5f, -0.4f);
        fill_rand_f32(h_dt, rng, -0.3f, 0.3f);
        fill_rand_f32(h_bssm, rng, -0.1f, 0.1f);

        law33::GuardedBuf<half> g_qkv(h_qkv.size()), g_cw(conv_n), g_cb(width);
        law33::GuardedBuf<half> g_a(h_a.size()), g_b(h_b.size()), g_bconv(conv_n);
        law33::GuardedBuf<float> g_A(vh), g_dt(vh), g_bssm(ssm_n);
        law33::GuardedBuf<int32_t> g_parents(num_nodes), g_slots(1);
        law33::GuardedBuf<half> g_kq(h_qkv.size()), g_ka(h_a.size()), g_kb(h_b.size()), g_ch(conv_n);
        law33::GuardedBuf<half> g_out(out_n), g_out_sab(out_n);
        g_qkv.upload(h_qkv);
        g_cw.upload(h_cw);
        g_cb.upload(h_cb);
        g_a.upload(h_a);
        g_b.upload(h_b);
        g_bconv.upload(h_bconv);
        g_A.upload(h_A);
        g_dt.upload(h_dt);
        g_bssm.upload(h_bssm);
        g_slots.upload(std::vector<int32_t>{0});
        g_parents.upload(std::vector<int32_t>{-1, 0, 1, 2});
        g_kq.poison_and_verify(1);
        g_ka.poison_and_verify(2);
        g_kb.poison_and_verify(3);
        g_ch.poison_and_verify(4);
        g_out.poison_and_verify(5);
        g_out_sab.poison_and_verify(6);

        int rc = es_gdn_tree_verify_strahler_v2(
            g_qkv.cptr(), g_cw.cptr(), g_cb.cptr(), g_bconv.cptr(), g_bssm.cptr(),
            g_a.cptr(), g_b.cptr(), g_A.cptr(), g_dt.cptr(), g_parents.cptr(), g_slots.cptr(), 0,
            g_kq.ptr(), g_ka.ptr(), g_kb.ptr(), g_ch.ptr(), g_out.ptr(),
            num_nodes, kh, dk, vh, dv, 1, 1, gf, 0, 0, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto out_ref = g_out.download();
        bool fin_ok = (rc == 0);
        for (half h : out_ref) {
            if (!std::isfinite(f16_to_f32(h))) { fin_ok = false; break; }
        }
        bool can_ok = g_out.verify_canaries("tree_verify_out") && g_kq.verify_canaries("tree_verify_kq");

        // Negative-control sabotage arm: re-parent tree nodes and assert output divergence.
        g_parents.upload(std::vector<int32_t>{-1, 0, 0, 1});
        int rc_sab = es_gdn_tree_verify_strahler_v2(
            g_qkv.cptr(), g_cw.cptr(), g_cb.cptr(), g_bconv.cptr(), g_bssm.cptr(),
            g_a.cptr(), g_b.cptr(), g_A.cptr(), g_dt.cptr(), g_parents.cptr(), g_slots.cptr(), 0,
            g_kq.ptr(), g_ka.ptr(), g_kb.ptr(), g_ch.ptr(), g_out_sab.ptr(),
            num_nodes, kh, dk, vh, dv, 1, 1, gf, 0, 0, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto out_sab = g_out_sab.download();
        float sab_diff = 0.0f;
        for (size_t i = 0; i < out_n; ++i) {
            sab_diff = std::max(sab_diff, std::fabs(f16_to_f32(out_ref[i]) - f16_to_f32(out_sab[i])));
        }
        bool sab_ok = (rc_sab == 0) && (sab_diff > 1e-3f) && g_out_sab.verify_canaries("tree_verify_sab");
        report_case("tree_verify_strahler_sabotage_parent_red", fin_ok && can_ok && sab_ok,
                    sab_diff, 0.0f, 0.0f, 0.0, 0.0, fail_count);

        g_parents.upload(std::vector<int32_t>{-1, 0, 1, 2});
        const double bytes_moved = static_cast<double>(
            ssm_n * sizeof(float) +
            (2u * h_qkv.size() + 2u * conv_n + 2u * h_a.size() + 2u * h_b.size() + out_n) * sizeof(half));
        auto rm = law33::measure_roofline(3, 15, bytes_moved, [&]() {
            ES_CHECK((es_status_t)es_gdn_tree_verify_strahler_v2(
                g_qkv.cptr(), g_cw.cptr(), g_cb.cptr(), g_bconv.cptr(), g_bssm.cptr(),
                g_a.cptr(), g_b.cptr(), g_A.cptr(), g_dt.cptr(), g_parents.cptr(), g_slots.cptr(), 0,
                g_kq.ptr(), g_ka.ptr(), g_kb.ptr(), g_ch.ptr(), g_out.ptr(),
                num_nodes, kh, dk, vh, dv, 1, 1, gf, 0, 0, nullptr));
        });
        law33::report_roofline("tree_verify_strahler_roofline", fin_ok && can_ok,
                               fin_ok && can_ok ? 0.0 : 1.0, 0.0, rm,
                               "Strahler 4-node tree verify SSM + keep write", fail_count);
    }

    if (fail_count != 0) {
        std::fprintf(stderr, "test_gdn_tree_and_multilane FAILED (%d cases)\n", fail_count);
        return 1;
    }
    std::printf("test_gdn_tree_and_multilane ALL PASSED\n");
    return 0;
}
