#include "es_kernels/common.h"
#include "es_kernels/kv_attn.h"
#include "es_kernels/moe.h"
#include "es_kernels/ops.h"

/* CPU/Orin-embed-only link stubs for frontier CUDA kernels. */

static int g_frontier_stub_deterministic = 0;

int es_green_ctx_create_pair(
    int decode_sms,
    int prefill_sms,
    es_stream_t* out_decode_stream,
    es_stream_t* out_prefill_stream,
    int* out_active)
{
    (void)decode_sms; (void)prefill_sms;
    if (out_decode_stream) *out_decode_stream = NULL;
    if (out_prefill_stream) *out_prefill_stream = NULL;
    if (out_active) *out_active = 0;
    return ES_ERR_UNSUPPORTED;
}

int es_green_ctx_destroy_pair(es_stream_t decode_stream, es_stream_t prefill_stream)
{
    (void)decode_stream; (void)prefill_stream;
    return ES_ERR_UNSUPPORTED;
}

int es_attn_cluster_decode_f16(
    void* out_f16,
    const void* q_f16,
    const void* k_f16,
    const void* v_f16,
    const void* gate_f16,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float scale,
    es_stream_t stream)
{
    (void)out_f16; (void)q_f16; (void)k_f16; (void)v_f16; (void)gate_f16;
    (void)seq_len; (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_gr_cluster_norm_down_f16(
    void* out_f16,
    const void* streams_f16,
    const void* norm_w_f16,
    const void* down_w_f16,
    int rows,
    int n_streams,
    int dim,
    float eps,
    es_stream_t stream)
{
    (void)out_f16; (void)streams_f16; (void)norm_w_f16; (void)down_w_f16;
    (void)rows; (void)n_streams; (void)dim; (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_moe_expdec_smem_f16(
    void* out_f16,
    const void* x_f16,
    const void* w_f16,
    int rows,
    int in_dim,
    int out_dim,
    es_stream_t stream)
{
    (void)out_f16; (void)x_f16; (void)w_f16;
    (void)rows; (void)in_dim; (void)out_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_moe_share_redirect_ids(
    int* expert_ids,
    float* expert_weights,
    int batch_size,
    int top_k,
    int num_experts,
    float min_ratio,
    es_stream_t stream)
{
    (void)expert_ids; (void)expert_weights;
    (void)batch_size; (void)top_k; (void)num_experts; (void)min_ratio; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_gemm_fp8_rowscaled_f16(
    void* out_f16,
    const void* x_f16,
    const void* w_fp8_e4m3,
    const float* row_scales,
    int rows,
    int in_dim,
    int out_dim,
    es_stream_t stream)
{
    (void)out_f16; (void)x_f16; (void)w_fp8_e4m3; (void)row_scales;
    (void)rows; (void)in_dim; (void)out_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_spec_select_bucket_dev(
    int* out_bucket,
    const float* draft_conf,
    int max_draft,
    float thresh,
    es_stream_t stream)
{
    (void)out_bucket; (void)draft_conf; (void)max_draft; (void)thresh; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_gdn_fold_bg_copy(
    void* dst_state,
    const void* src_state,
    unsigned long long bytes,
    int max_ctas,
    es_stream_t aux_stream)
{
    (void)dst_state; (void)src_state; (void)bytes; (void)max_ctas; (void)aux_stream;
    return ES_ERR_UNSUPPORTED;
}

int es_set_deterministic_mode(int enabled)
{
    g_frontier_stub_deterministic = enabled ? 1 : 0;
    return ES_OK;
}

int es_get_deterministic_mode(void)
{
    return g_frontier_stub_deterministic;
}
