#include "es_kernels/common.h"
#include "es_kernels/gemv.h"
#include "es_kernels/ops.h"

/* CPU/Orin-embed-only link stubs for turbo CUDA kernels. */

int es_lm_head_screen_topk_batch_f16(
    int* out_ids,
    float* out_logits,
    const void* x_f16,
    const void* w_f16,
    int rows,
    int vocab,
    int hidden,
    int top_k,
    es_stream_t stream)
{
    (void)out_ids; (void)out_logits; (void)x_f16; (void)w_f16;
    (void)rows; (void)vocab; (void)hidden; (void)top_k; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_spec_leviathan_verify_f16(
    int* out_accepted_count,
    int* out_bonus_token,
    const void* target_logits_f16,
    const int* draft_tokens,
    const float* draft_probs,
    int draft_len,
    int vocab,
    float temperature,
    float top_p,
    int top_k,
    unsigned long long seed,
    es_stream_t stream)
{
    (void)out_accepted_count; (void)out_bonus_token; (void)target_logits_f16;
    (void)draft_tokens; (void)draft_probs; (void)draft_len; (void)vocab;
    (void)temperature; (void)top_p; (void)top_k; (void)seed; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_spec_leviathan_accept_f32(
    int* out_accepted_count,
    float* logits_f32,
    const int* draft_tokens,
    int draft_len,
    int vocab,
    float temperature,
    unsigned long long seed,
    es_stream_t stream)
{
    (void)out_accepted_count; (void)logits_f32; (void)draft_tokens;
    (void)draft_len; (void)vocab; (void)temperature; (void)seed; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_loopcd_extrapolate_f16(
    void* dst_f16,
    const void* h_cur_f16,
    const void* h_ref_f16,
    int n_rows,
    int dim,
    float omega,
    int preserve_rms,
    es_stream_t stream)
{
    (void)dst_f16; (void)h_cur_f16; (void)h_ref_f16;
    (void)n_rows; (void)dim; (void)omega; (void)preserve_rms; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_lora_apply_f16(
    void* y_f16,
    const void* x_f16,
    const void* lora_a_f16,
    const void* lora_b_f16,
    int rows,
    int in_dim,
    int out_dim,
    int rank,
    float scale,
    es_stream_t stream)
{
    (void)y_f16; (void)x_f16; (void)lora_a_f16; (void)lora_b_f16;
    (void)rows; (void)in_dim; (void)out_dim; (void)rank; (void)scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_memcpy_batch_async(
    void** dsts,
    const void** srcs,
    const uint64_t* sizes,
    int count,
    int kind,
    es_stream_t stream)
{
    (void)dsts; (void)srcs; (void)sizes;
    (void)count; (void)kind; (void)stream;
    return ES_ERR_UNSUPPORTED;
}
