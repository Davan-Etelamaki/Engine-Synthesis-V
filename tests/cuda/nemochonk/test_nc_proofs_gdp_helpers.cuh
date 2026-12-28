#pragma once
// FP64 CPU reference helpers for GDP recurrent-step CUDA proofs.
static std::vector<double> ref_gdp_step(
    const std::vector<half>& q_in,
    const std::vector<half>& k_in,
    const std::vector<half>& v_in,
    const std::vector<half>& w_beta,
    const std::vector<half>& w_decay,
    const std::vector<half>& wo_gate,
    const std::vector<half>& cw_q,
    const std::vector<half>& cw_k,
    const std::vector<half>& cw_v,
    const std::vector<float>& a_log,
    const std::vector<float>& dt_bias,
    const std::vector<half>& o_norm,
    std::vector<half> cs_q,
    std::vector<half> cs_k,
    std::vector<half> cs_v,
    std::vector<double> ssm,
    int32_t batch_size,
    int32_t seq_len,
    int32_t h_v,
    int32_t d_k,
    int32_t d_v,
    bool sabotage_drop_ge_256 = false) {
    constexpr int32_t N_HH = 3;
    constexpr int32_t CONV_K = 4;
    constexpr int32_t CONV_S = 3;
    std::vector<double> out(static_cast<size_t>(batch_size) * seq_len * h_v * d_v, 0.0);
    const double q_scale = 1.0 / std::sqrt(static_cast<double>(d_k));

    auto conv_step = [](half* st, const half* w, half x_h) -> double {
        const double s0 = h_to_d(st[0]);
        const double s1 = h_to_d(st[1]);
        const double s2 = h_to_d(st[2]);
        const double x = h_to_d(x_h);
        const double y = s0 * h_to_d(w[0]) + s1 * h_to_d(w[1]) + s2 * h_to_d(w[2]) + x * h_to_d(w[3]);
        st[0] = f32_to_h(static_cast<float>(s1));
        st[1] = f32_to_h(static_cast<float>(s2));
        st[2] = x_h;
        return d_silu(y);
    };

    auto do_bh = [&](int32_t bh_i) {
        const int32_t b = bh_i / h_v;
        const int32_t h = bh_i % h_v;
        const int64_t bh = static_cast<int64_t>(b) * h_v + h;
        half* cq = cs_q.data() + bh * d_k * CONV_S;
        half* ck = cs_k.data() + bh * N_HH * d_k * CONV_S;
        half* cv = cs_v.data() + bh * N_HH * d_v * CONV_S;
        double* g_state = ssm.data() + bh * d_v * d_k;
        const half* wq = cw_q.data() + static_cast<int64_t>(h) * d_k * CONV_K;
        const half* wk = cw_k.data() + static_cast<int64_t>(h) * N_HH * d_k * CONV_K;
        const half* wv = cw_v.data() + static_cast<int64_t>(h) * N_HH * d_v * CONV_K;
        const half* on = o_norm.data() + static_cast<int64_t>(h) * d_v;
        const double a_exp = std::exp(static_cast<double>(a_log[h]));
        const double dt_b = static_cast<double>(dt_bias[h]);

        std::vector<double> q(d_k), k(N_HH * d_k, 0.0), v(N_HH * d_v, 0.0), o(d_v, 0.0);
        for (int32_t t = 0; t < seq_len; ++t) {
            const int64_t bth = (static_cast<int64_t>(b) * seq_len + t) * h_v + h;
            for (int32_t i = 0; i < d_k; ++i) {
                q[i] = conv_step(cq + i * CONV_S, wq + i * CONV_K, q_in[bth * d_k + i]);
            }
            for (int32_t i = 0; i < N_HH * d_k; ++i) {
                if (sabotage_drop_ge_256 && i >= 256) {
                    k[i] = 0.0;
                } else {
                    k[i] = conv_step(ck + i * CONV_S, wk + i * CONV_K, k_in[bth * N_HH * d_k + i]);
                }
            }
            for (int32_t i = 0; i < N_HH * d_v; ++i) {
                v[i] = conv_step(cv + i * CONV_S, wv + i * CONV_K, v_in[bth * N_HH * d_v + i]);
            }
            double sq = 0.0;
            for (int32_t d = 0; d < d_k; ++d) sq += q[d] * q[d];
            const double inv_q = (1.0 / std::sqrt(sq + 1e-6)) * q_scale;
            for (int32_t d = 0; d < d_k; ++d) q[d] *= inv_q;
            for (int32_t j = 0; j < N_HH; ++j) {
                double sk = 0.0;
                for (int32_t d = 0; d < d_k; ++d) sk += k[j * d_k + d] * k[j * d_k + d];
                const double inv_k = 1.0 / std::sqrt(sk + 1e-6);
                for (int32_t d = 0; d < d_k; ++d) k[j * d_k + d] *= inv_k;
            }
            const double beta[N_HH] = {
                d_sigmoid(h_to_d(w_beta[bth * N_HH + 0])),
                d_sigmoid(h_to_d(w_beta[bth * N_HH + 1])),
                d_sigmoid(h_to_d(w_beta[bth * N_HH + 2])),
            };
            const double decay = std::exp(-a_exp * d_softplus(h_to_d(w_decay[bth]) + dt_b));
            for (int32_t r = 0; r < d_v; ++r) {
                double* row = g_state + r * d_k;
                for (int32_t d = 0; d < d_k; ++d) row[d] *= decay;
                for (int32_t j = 0; j < N_HH; ++j) {
                    double sk = 0.0;
                    for (int32_t d = 0; d < d_k; ++d) sk += row[d] * k[j * d_k + d];
                    const double dj = beta[j] * (v[j * d_v + r] - sk);
                    for (int32_t d = 0; d < d_k; ++d) row[d] += dj * k[j * d_k + d];
                }
                double ov = 0.0;
                for (int32_t d = 0; d < d_k; ++d) ov += row[d] * q[d];
                o[r] = ov * d_silu(h_to_d(wo_gate[bth * d_v + r]));
            }
            double sum_sq = 0.0;
            for (int32_t d = 0; d < d_v; ++d) sum_sq += o[d] * o[d];
            const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(d_v) + 1e-5);
            for (int32_t d = 0; d < d_v; ++d) {
                out[bth * d_v + d] = o[d] * inv_rms * h_to_d(on[d]);
            }
        }
    };
    const int32_t total_bh = batch_size * h_v;
    if (g_quick_mode && total_bh >= 4 && seq_len >= 16) {
        parallel_for(total_bh, do_bh, 8);
    } else {
        for (int32_t bh_i = 0; bh_i < total_bh; ++bh_i) do_bh(bh_i);
    }
    return out;
}
