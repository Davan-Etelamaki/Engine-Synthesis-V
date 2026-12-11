#include "gdn_common.cuh"

GdnWyScratch& gdn_wy_scratch() {
    static GdnWyScratch s;
    return s;
}

namespace {

static void* gdn_ensure_wy_scratch(size_t need_bytes, cudaStream_t cu_stream, const char* tag) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    bool is_capturing = (cudaStreamIsCapturing(cu_stream, &cap_status) == cudaSuccess &&
                         cap_status != cudaStreamCaptureStatusNone);
    GdnWyScratch& sc = gdn_wy_scratch();
    std::lock_guard<std::mutex> lock(sc.mu);
    if (sc.cap_bytes < need_bytes) {
        if (!is_capturing) {
            if (sc.ptr) {
                cudaStreamSynchronize(cu_stream);
                cudaFree(sc.ptr);
                sc.ptr = nullptr;
                sc.cap_bytes = 0;
            }
            void* new_ptr = nullptr;
            cudaError_t err_m = cudaMalloc(&new_ptr, need_bytes);
            if (err_m == cudaSuccess) {
                sc.ptr = new_ptr;
                sc.cap_bytes = need_bytes;
            } else {
                fprintf(stderr, "[%s:wy_scratch] cudaMalloc(%zu) failed: %s\n",
                        tag, need_bytes, cudaGetErrorString(err_m));
            }
        }
    }
    return (sc.cap_bytes >= need_bytes) ? sc.ptr : nullptr;
}

static es_status_t es_gdn_step_v2_impl(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode,
    int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems,
    es_stream_t stream)
{
    if (num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads > GDN_MAX_V_HEADS ||
        head_k_dim <= 0 || head_k_dim > GDN_MAX_D ||
        head_v_dim <= 0 || head_v_dim > GDN_MAX_D ||
        head_k_dim != head_v_dim ||
        slots <= 0 || num_gdn_layers <= 0 ||
        step_conv_stride_elems < 0 || step_ssm_stride_elems < 0 ||
        (group_factor <= 0 && group_factor != -1) ||
        (group_factor > 0 && num_k_heads * group_factor != num_v_heads) ||
        (group_factor == -1 && (num_v_heads % num_k_heads) != 0)) {
        return ES_ERR_INVALID_ARG;
    }
    int gf = group_factor > 0 ? group_factor : (num_v_heads / num_k_heads);
    if (layer_idx < 0 || layer_idx >= num_gdn_layers) return ES_ERR_INVALID_ARG;
    if (bsz <= 0) return ES_OK;

    int width = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
    int64_t conv_per_ls = (int64_t)width * GDN_K;
    int64_t ssm_per_ls  = (int64_t)num_v_heads * head_k_dim * head_v_dim;
    cudaStream_t cu_stream = (cudaStream_t)stream;

    if (staged_mode == 3) {
        if (!base_conv_state || !base_ssm_state || !stage_conv_state || !stage_ssm_state) {
            return ES_ERR_INVALID_ARG;
        }
        return gdn_launch_commit_f32(
            (half*)base_conv_state, (float*)base_ssm_state,
            (const half*)stage_conv_state, (const float*)stage_ssm_state,
            d_slots, bsz, slots, num_gdn_layers, conv_per_ls, ssm_per_ls, cu_stream);
    }

    if (!qkv || !conv_w || !out || !a_proj || !b_proj || !A_log || !dt_bias ||
        !base_conv_state || !base_ssm_state) {
        return ES_ERR_INVALID_ARG;
    }
    if (seqlen <= 0) return ES_OK;
    if ((staged_mode == 1 || staged_mode == 2) && (!stage_conv_state || !stage_ssm_state)) {
        return ES_ERR_INVALID_ARG;
    }

    const half* src_conv = (staged_mode == 2) ? (const half*)stage_conv_state : (const half*)base_conv_state;
    const float* src_ssm = (staged_mode == 2) ? (const float*)stage_ssm_state : (const float*)base_ssm_state;
    half*  dst_conv = (staged_mode != 0) ? (half*)stage_conv_state : (half*)base_conv_state;
    float* dst_ssm  = (staged_mode != 0) ? (float*)stage_ssm_state : (float*)base_ssm_state;

    const bool do_ckpt = (step_conv_stride_elems > 0) || (step_ssm_stride_elems > 0);

    if (!do_ckpt && seqlen >= GDN_WY_CHUNK) {
        int32_t seg_cap = (bsz > 1) ? ((GDN_WY_MAX_SEG / bsz) & ~(GDN_WY_CHUNK - 1)) : GDN_WY_MAX_SEG;
        if (seg_cap < GDN_WY_CHUNK) seg_cap = GDN_WY_CHUNK;
        int32_t max_seg = (seqlen < seg_cap) ? seqlen : seg_cap;
        int32_t max_chunks = (max_seg + GDN_WY_CHUNK - 1) / GDN_WY_CHUNK;

        size_t sz_q  = align256((size_t)bsz * num_k_heads * max_seg * head_k_dim * sizeof(half));
        size_t sz_k  = align256((size_t)bsz * num_k_heads * max_seg * head_k_dim * sizeof(half));
        size_t sz_vu = align256((size_t)bsz * num_v_heads * max_seg * head_v_dim * sizeof(half));
        size_t sz_w  = align256((size_t)bsz * num_v_heads * max_seg * head_k_dim * sizeof(half));
        size_t sz_g  = align256((size_t)bsz * num_v_heads * max_seg * sizeof(float));
        size_t sz_b  = align256((size_t)bsz * num_v_heads * max_seg * sizeof(float));
        size_t need_bytes = sz_q + sz_k + sz_vu + sz_w + sz_g + sz_b;

        void* scratch_base = gdn_ensure_wy_scratch(need_bytes, cu_stream, "es_gdn_step_v2");
        if (scratch_base) {
            char* base_c = static_cast<char*>(scratch_base);
            half*  d_q_norm   = reinterpret_cast<half*>(base_c);  base_c += sz_q;
            half*  d_k_norm   = reinterpret_cast<half*>(base_c);  base_c += sz_k;
            half*  d_vu       = reinterpret_cast<half*>(base_c);  base_c += sz_vu;
            half*  d_w_wy     = reinterpret_cast<half*>(base_c);  base_c += sz_w;
            half*  d_m_qk     = nullptr;  // computed on-the-fly in Stage 3 from SMEM Q/K
            float* d_g_cumsum = reinterpret_cast<float*>(base_c); base_c += sz_g;
            float* d_beta_out = reinterpret_cast<float*>(base_c);

            for (int32_t tok_offset = 0; tok_offset < seqlen; tok_offset += seg_cap) {
                int32_t seg_len = seqlen - tok_offset;
                if (seg_len > seg_cap) seg_len = seg_cap;
                int32_t num_chunks = (seg_len + GDN_WY_CHUNK - 1) / GDN_WY_CHUNK;
                const float* seg_src_ssm = (tok_offset == 0) ? src_ssm : dst_ssm;

                es_status_t st = gdn_launch_wy_stage1_prep(
                    (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
                    src_conv, (const half*)a_proj, (const half*)b_proj,
                    (const float*)A_log, (const float*)dt_bias, d_slots,
                    d_q_norm, d_k_norm, d_vu, d_g_cumsum, d_beta_out,
                    bsz, tok_offset, seg_len, seqlen, num_chunks,
                    num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                    conv_per_ls, slots, layer_idx, "es_gdn_step_v2", cu_stream);
                if (st != ES_OK) return st;

                st = gdn_launch_wy_stage2_factor(
                    d_q_norm, d_k_norm, d_vu, d_g_cumsum, d_beta_out,
                    d_w_wy, d_m_qk, d_slots,
                    bsz, seg_len, num_chunks,
                    num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                    gf, slots, "es_gdn_step_v2", cu_stream);
                if (st != ES_OK) return st;

                st = gdn_launch_wy_stage3_recur_f32(
                    d_q_norm, d_k_norm, d_vu, d_w_wy, d_m_qk, d_g_cumsum,
                    seg_src_ssm, dst_ssm, d_slots, (half*)out,
                    bsz, tok_offset, seg_len, seqlen, num_chunks,
                    num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                    gf, ssm_per_ls, slots, layer_idx, cu_stream);
                if (st != ES_OK) return st;
            }

            if (dst_conv) {
                return gdn_launch_all_conv_update(
                    (const half*)qkv, dst_conv, d_slots, bsz, seqlen, width,
                    conv_per_ls, slots, layer_idx, "es_gdn_step_v2", cu_stream);
            }
            return ES_OK;
        }
    }

    return gdn_launch_step_f32(
        qkv, conv_w, conv_b, src_conv, src_ssm, dst_conv, dst_ssm,
        a_proj, b_proj, A_log, dt_bias, d_slots, out,
        bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
        conv_per_ls, ssm_per_ls, slots, layer_idx,
        step_conv_stride_elems, step_ssm_stride_elems, cu_stream);
}

static es_status_t es_gdn_step_v2_f16state_impl(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode,
    int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems,
    es_stream_t stream)
{
    if (num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads > GDN_MAX_V_HEADS ||
        head_k_dim <= 0 || head_k_dim > GDN_MAX_D ||
        head_v_dim <= 0 || head_v_dim > GDN_MAX_D ||
        head_k_dim != head_v_dim ||
        slots <= 0 || num_gdn_layers <= 0 ||
        step_conv_stride_elems < 0 || step_ssm_stride_elems < 0 ||
        (group_factor <= 0 && group_factor != -1) ||
        (group_factor > 0 && num_k_heads * group_factor != num_v_heads) ||
        (group_factor == -1 && (num_v_heads % num_k_heads) != 0)) {
        return ES_ERR_INVALID_ARG;
    }
    int gf = group_factor > 0 ? group_factor : (num_v_heads / num_k_heads);
    if (layer_idx < 0 || layer_idx >= num_gdn_layers) return ES_ERR_INVALID_ARG;
    if (bsz <= 0) return ES_OK;

    int width = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
    int64_t conv_per_ls = (int64_t)width * GDN_K;
    int64_t ssm_per_ls  = (int64_t)num_v_heads * head_k_dim * head_v_dim;
    cudaStream_t cu_stream = (cudaStream_t)stream;

    if (staged_mode == 3) {
        if (!base_conv_state || !base_ssm_state || !stage_conv_state || !stage_ssm_state) {
            return ES_ERR_INVALID_ARG;
        }
        return gdn_launch_commit_f16state(
            (half*)base_conv_state, (half*)base_ssm_state,
            (const half*)stage_conv_state, (const half*)stage_ssm_state,
            d_slots, bsz, slots, num_gdn_layers, conv_per_ls, ssm_per_ls, cu_stream);
    }

    if (!qkv || !conv_w || !out || !a_proj || !b_proj || !A_log || !dt_bias ||
        !base_conv_state || !base_ssm_state) {
        return ES_ERR_INVALID_ARG;
    }
    if (seqlen <= 0) return ES_OK;
    if ((staged_mode == 1 || staged_mode == 2) && (!stage_conv_state || !stage_ssm_state)) {
        return ES_ERR_INVALID_ARG;
    }

    const half* src_conv = (staged_mode == 2) ? (const half*)stage_conv_state : (const half*)base_conv_state;
    const half* src_ssm  = (staged_mode == 2) ? (const half*)stage_ssm_state  : (const half*)base_ssm_state;
    half* dst_conv = (staged_mode != 0) ? (half*)stage_conv_state : (half*)base_conv_state;
    half* dst_ssm  = (staged_mode != 0) ? (half*)stage_ssm_state  : (half*)base_ssm_state;

    const bool do_ckpt = (step_conv_stride_elems > 0) || (step_ssm_stride_elems > 0);

    if (!do_ckpt && seqlen >= GDN_WY_CHUNK) {
        int32_t seg_cap = (bsz > 1) ? ((GDN_WY_MAX_SEG / bsz) & ~(GDN_WY_CHUNK - 1)) : GDN_WY_MAX_SEG;
        if (seg_cap < GDN_WY_CHUNK) seg_cap = GDN_WY_CHUNK;
        int32_t max_seg = (seqlen < seg_cap) ? seqlen : seg_cap;
        int32_t max_chunks = (max_seg + GDN_WY_CHUNK - 1) / GDN_WY_CHUNK;

        size_t sz_q  = align256((size_t)bsz * num_k_heads * max_seg * head_k_dim * sizeof(half));
        size_t sz_k  = align256((size_t)bsz * num_k_heads * max_seg * head_k_dim * sizeof(half));
        size_t sz_vu = align256((size_t)bsz * num_v_heads * max_seg * head_v_dim * sizeof(half));
        size_t sz_w  = align256((size_t)bsz * num_v_heads * max_seg * head_k_dim * sizeof(half));
        size_t sz_g  = align256((size_t)bsz * num_v_heads * max_seg * sizeof(float));
        size_t sz_b  = align256((size_t)bsz * num_v_heads * max_seg * sizeof(float));
        size_t need_bytes = sz_q + sz_k + sz_vu + sz_w + sz_g + sz_b;

        void* scratch_base = gdn_ensure_wy_scratch(need_bytes, cu_stream, "es_gdn_step_v2_f16state");
        if (scratch_base) {
            char* base_c = static_cast<char*>(scratch_base);
            half*  d_q_norm   = reinterpret_cast<half*>(base_c);  base_c += sz_q;
            half*  d_k_norm   = reinterpret_cast<half*>(base_c);  base_c += sz_k;
            half*  d_vu       = reinterpret_cast<half*>(base_c);  base_c += sz_vu;
            half*  d_w_wy     = reinterpret_cast<half*>(base_c);  base_c += sz_w;
            half*  d_m_qk     = nullptr;  // computed on-the-fly in Stage 3 from SMEM Q/K
            float* d_g_cumsum = reinterpret_cast<float*>(base_c); base_c += sz_g;
            float* d_beta_out = reinterpret_cast<float*>(base_c);

            for (int32_t tok_offset = 0; tok_offset < seqlen; tok_offset += seg_cap) {
                int32_t seg_len = seqlen - tok_offset;
                if (seg_len > seg_cap) seg_len = seg_cap;
                int32_t num_chunks = (seg_len + GDN_WY_CHUNK - 1) / GDN_WY_CHUNK;
                const half* seg_src_ssm = (tok_offset == 0) ? src_ssm : dst_ssm;

                es_status_t st = gdn_launch_wy_stage1_prep(
                    (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
                    src_conv, (const half*)a_proj, (const half*)b_proj,
                    (const float*)A_log, (const float*)dt_bias, d_slots,
                    d_q_norm, d_k_norm, d_vu, d_g_cumsum, d_beta_out,
                    bsz, tok_offset, seg_len, seqlen, num_chunks,
                    num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                    conv_per_ls, slots, layer_idx, "es_gdn_step_v2_f16state", cu_stream);
                if (st != ES_OK) return st;

                st = gdn_launch_wy_stage2_factor(
                    d_q_norm, d_k_norm, d_vu, d_g_cumsum, d_beta_out,
                    d_w_wy, d_m_qk, d_slots,
                    bsz, seg_len, num_chunks,
                    num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                    gf, slots, "es_gdn_step_v2_f16state", cu_stream);
                if (st != ES_OK) return st;

                st = gdn_launch_wy_stage3_recur_f16(
                    d_q_norm, d_k_norm, d_vu, d_w_wy, d_m_qk, d_g_cumsum,
                    seg_src_ssm, dst_ssm, d_slots, (half*)out,
                    bsz, tok_offset, seg_len, seqlen, num_chunks,
                    num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                    gf, ssm_per_ls, slots, layer_idx, cu_stream);
                if (st != ES_OK) return st;
            }

            if (dst_conv) {
                return gdn_launch_all_conv_update(
                    (const half*)qkv, dst_conv, d_slots, bsz, seqlen, width,
                    conv_per_ls, slots, layer_idx, "es_gdn_step_v2_f16state", cu_stream);
            }
            return ES_OK;
        }
    }

    return gdn_launch_step_f16state(
        qkv, conv_w, conv_b, src_conv, src_ssm, dst_conv, dst_ssm,
        a_proj, b_proj, A_log, dt_bias, d_slots, out,
        bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
        conv_per_ls, ssm_per_ls, slots, layer_idx,
        step_conv_stride_elems, step_ssm_stride_elems, cu_stream);
}

}  // namespace

extern "C" {

es_status_t es_gdn_step_v2(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode, es_stream_t stream)
{
    return es_gdn_step_v2_impl(
        qkv, conv_w, conv_b,
        base_conv_state, base_ssm_state,
        stage_conv_state, stage_ssm_state,
        a_proj, b_proj, A_log, dt_bias,
        d_slots, out,
        bsz, seqlen, num_k_heads, head_k_dim,
        num_v_heads, head_v_dim, num_gdn_layers,
        slots, group_factor, layer_idx,
        staged_mode, 0, 0, stream);
}

es_status_t es_gdn_step_v2_ckpt(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode,
    int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems,
    es_stream_t stream)
{
    return es_gdn_step_v2_impl(
        qkv, conv_w, conv_b,
        base_conv_state, base_ssm_state,
        stage_conv_state, stage_ssm_state,
        a_proj, b_proj, A_log, dt_bias,
        d_slots, out,
        bsz, seqlen, num_k_heads, head_k_dim,
        num_v_heads, head_v_dim, num_gdn_layers,
        slots, group_factor, layer_idx,
        staged_mode, step_conv_stride_elems, step_ssm_stride_elems, stream);
}

es_status_t es_gdn_step_v2_f16state(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode, es_stream_t stream)
{
    return es_gdn_step_v2_f16state_impl(
        qkv, conv_w, conv_b,
        base_conv_state, base_ssm_state,
        stage_conv_state, stage_ssm_state,
        a_proj, b_proj, A_log, dt_bias,
        d_slots, out,
        bsz, seqlen, num_k_heads, head_k_dim,
        num_v_heads, head_v_dim, num_gdn_layers,
        slots, group_factor, layer_idx,
        staged_mode, 0, 0, stream);
}

es_status_t es_gdn_step_v2_f16state_ckpt(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode,
    int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems,
    es_stream_t stream)
{
    return es_gdn_step_v2_f16state_impl(
        qkv, conv_w, conv_b,
        base_conv_state, base_ssm_state,
        stage_conv_state, stage_ssm_state,
        a_proj, b_proj, A_log, dt_bias,
        d_slots, out,
        bsz, seqlen, num_k_heads, head_k_dim,
        num_v_heads, head_v_dim, num_gdn_layers,
        slots, group_factor, layer_idx,
        staged_mode, step_conv_stride_elems, step_ssm_stride_elems, stream);
}

}  // extern "C"
