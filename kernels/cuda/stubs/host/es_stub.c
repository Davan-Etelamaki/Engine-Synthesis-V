#include "es_kernels/common.h"
#include "es_kernels/draft.h"
#include "es_kernels/eg2.h"
#include "es_kernels/ops.h"
#include <math.h>

/* CPU-only link stubs for offline conformance and host-engine wiring tests (common, ops, eg2, draft). */

es_status_t es_set_l2_persist_window(
    void* base_ptr, uint64_t num_bytes, float hit_ratio, es_stream_t stream) {
    (void)base_ptr; (void)num_bytes; (void)hit_ratio; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_reset_l2_persist_window(es_stream_t stream) {
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_rmsnorm_f16(
    const void* x, const void* weight, void* residual, void* out,
    int32_t rows, int32_t hidden_dim, float eps,
    int32_t add_residual, int32_t unit_offset, es_stream_t stream) {
    (void)x; (void)weight; (void)residual; (void)out;
    (void)rows; (void)hidden_dim; (void)eps;
    (void)add_residual; (void)unit_offset; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_rope_yarn_f16(
    void* q, void* k, const int32_t* d_positions,
    int32_t rows, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t rotary_dim, float base_theta,
    float yarn_scale, float yarn_attn_factor, float beta_fast,
    float beta_slow, int32_t orig_max_pos, es_stream_t stream) {
    (void)q; (void)k; (void)d_positions;
    (void)rows; (void)num_q_heads; (void)num_kv_heads;
    (void)head_dim; (void)rotary_dim; (void)base_theta;
    (void)yarn_scale; (void)yarn_attn_factor; (void)beta_fast;
    (void)beta_slow; (void)orig_max_pos; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_swiglu_f16(
    const void* gate, const void* up, void* out,
    int32_t rows, int32_t inter_dim, es_stream_t stream) {
    (void)gate; (void)up; (void)out;
    (void)rows; (void)inter_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_sample_top_k_p(
    float* logits, const int32_t* d_history, const int32_t* d_hist_lens,
    int32_t* d_out_tokens, float* d_out_logprobs, int32_t bsz,
    int32_t vocab_size, int32_t history_stride, float temperature,
    int32_t top_k, float top_p, float rep_penalty, float freq_penalty,
    float pres_penalty, uint64_t rng_seed, es_stream_t stream) {
    (void)logits; (void)d_history; (void)d_hist_lens;
    (void)d_out_tokens; (void)d_out_logprobs; (void)bsz;
    (void)vocab_size; (void)history_stride; (void)temperature;
    (void)top_k; (void)top_p; (void)rep_penalty; (void)freq_penalty;
    (void)pres_penalty; (void)rng_seed; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_apply_token_bitmask_f32(
    float* logits, const uint32_t* bitmask, int32_t vocab_size,
    int32_t rows, es_stream_t stream) {
    (void)logits; (void)bitmask; (void)vocab_size; (void)rows; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_min_p_filter_f32(
    float* logits, int32_t vocab_size, int32_t rows,
    float min_p, float inv_temp, es_stream_t stream) {
    (void)logits; (void)vocab_size; (void)rows;
    (void)min_p; (void)inv_temp; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_top_k_p_filter_f32(
    float* logits, int32_t vocab_size, int32_t rows,
    float temperature, int32_t top_k, float top_p, es_stream_t stream) {
    (void)logits; (void)vocab_size; (void)rows;
    (void)temperature; (void)top_k; (void)top_p; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_host_alloc_mapped(
    void** host_ptr, void** dev_ptr, uint64_t bytes) {
    (void)host_ptr; (void)dev_ptr; (void)bytes;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_host_free_mapped(void* host_ptr) {
    (void)host_ptr;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_host_query_mem_available(uint64_t* out_bytes) {
    if (out_bytes) *out_bytes = 0;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_host_register_chunked(
    void* host_ptr, uint64_t bytes, uint32_t flags, uint64_t* out_registered_chunks) {
    (void)host_ptr; (void)bytes; (void)flags;
    if (out_registered_chunks) *out_registered_chunks = 0;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_host_unregister_chunked(void* host_ptr) {
    (void)host_ptr;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_host_register_embed_uva(
    void* host_ptr, uint64_t bytes, void** out_dev_ptr) {
    (void)host_ptr; (void)bytes;
    if (out_dev_ptr) *out_dev_ptr = NULL;
    return ES_ERR_UNSUPPORTED;
}

int es_cuda_malloc_tracked(void** dev_ptr, uint64_t bytes) {
    (void)dev_ptr; (void)bytes;
    return (int)ES_ERR_UNSUPPORTED;
}

int es_cuda_free_tracked(void* dev_ptr) {
    (void)dev_ptr;
    return (int)ES_ERR_UNSUPPORTED;
}

uint64_t cuda_host_live_device_bytes(void) {
    return 0;
}

uint64_t cuda_host_live_device_count(void) {
    return 0;
}

es_status_t es_mtp_draft_step(
    const void* hidden, const void* tok_emb, const void* proj_w,
    const void* norm_w, const void* lm_head_w, void* next_hidden_out,
    float* logits_out, int32_t* draft_tok_out, int32_t bsz,
    int32_t hidden_dim, int32_t vocab_size, float rms_eps,
    es_stream_t stream) {
    (void)hidden; (void)tok_emb; (void)proj_w;
    (void)norm_w; (void)lm_head_w; (void)next_hidden_out;
    (void)logits_out; (void)draft_tok_out; (void)bsz;
    (void)hidden_dim; (void)vocab_size; (void)rms_eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_embed_lookup_f16(
    const int32_t* d_token_ids, const void* embed_w, void* out,
    int32_t rows, int32_t hidden_dim, int32_t vocab_size, es_stream_t stream) {
    (void)d_token_ids; (void)embed_w; (void)out;
    (void)rows; (void)hidden_dim; (void)vocab_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_residual_add_f16(
    void* dst, const void* addend, int32_t elems, es_stream_t stream) {
    (void)dst; (void)addend; (void)elems; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_rmsnorm_per_head_f16(
    void* x, const void* weight, int32_t rows, int32_t num_heads,
    int32_t head_dim, float eps, int32_t unit_offset, es_stream_t stream) {
    (void)x; (void)weight; (void)rows; (void)num_heads;
    (void)head_dim; (void)eps; (void)unit_offset; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_rmsnorm_grouped_f32_f16(
    const void* x, const void* weight, void* out_f16, int32_t rows_total,
    int32_t num_groups, int32_t group_dim, float eps, int32_t unit_offset,
    es_stream_t stream) {
    (void)x; (void)weight; (void)out_f16; (void)rows_total;
    (void)num_groups; (void)group_dim; (void)eps; (void)unit_offset; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_cast_f16_to_f32(
    const void* src, float* dst, int32_t elems, es_stream_t stream) {
    (void)src; (void)dst; (void)elems; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_attn_sigmoid_gate_f16(
    const void* q_interleaved, const void* attn_in, void* attn_out,
    int32_t rows, int32_t num_q_heads, int32_t head_dim, es_stream_t stream) {
    (void)q_interleaved; (void)attn_in; (void)attn_out;
    (void)rows; (void)num_q_heads; (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gate_scaled_residual_add_f16(
    void* dst, const void* addend, const float* gate_row,
    int32_t rows, int32_t hidden_dim, es_stream_t stream) {
    (void)dst; (void)addend; (void)gate_row;
    (void)rows; (void)hidden_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_deinterleave_q_gate_f16(
    const void* q_gate_interleaved, void* q_out, void* gate_out,
    int32_t rows, int32_t num_q_heads, int32_t head_dim, es_stream_t stream) {
    (void)q_gate_interleaved; (void)q_out; (void)gate_out;
    (void)rows; (void)num_q_heads; (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_cast_bf16_to_f16(
    const void* src_bf16, void* dst_f16, int64_t n, es_stream_t stream) {
    (void)src_bf16; (void)dst_f16; (void)n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_attn_sigmoid_gate_suh_had_f16(
    const void* attn_f16, const void* gate_f16, const void* suh_f16,
    void* out_f16, int32_t rows, int32_t hidden_dim, es_stream_t stream) {
    (void)attn_f16; (void)gate_f16; (void)suh_f16;
    (void)out_f16; (void)rows; (void)hidden_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_uniprefill_select_and_compact_f32(
    const float* d_block_scores, float* streams_f32, int32_t* d_positions,
    int32_t* h_out_kept_rows, int32_t rows, int32_t hidden_dim, int32_t hc_mult,
    int32_t block_size, int32_t sink_blocks, int32_t tail_blocks,
    float keep_ratio, es_stream_t stream) {
    (void)d_block_scores; (void)streams_f32; (void)d_positions; (void)h_out_kept_rows;
    (void)rows; (void)hidden_dim; (void)hc_mult; (void)block_size;
    (void)sink_blocks; (void)tail_blocks; (void)keep_ratio; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_sample_top_k_p_raw_f16(
    const void* logits_f16, int32_t vocab_size,
    float temperature, int32_t top_k, float top_p, uint64_t rng_seed,
    int32_t* d_out_token, es_stream_t stream) {
    (void)logits_f16; (void)vocab_size; (void)temperature; (void)top_k;
    (void)top_p; (void)rng_seed; (void)d_out_token; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_argmax_f16_rows(
    const void* logits_f16, int32_t* d_out_tokens,
    int32_t rows, int32_t vocab_size, es_stream_t stream) {
    (void)logits_f16; (void)d_out_tokens; (void)rows; (void)vocab_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_apply_logit_bias_f32(
    float* logits, const int32_t* d_ids, const float* d_deltas,
    int32_t n, int32_t vocab_size, es_stream_t stream) {
    (void)logits; (void)d_ids; (void)d_deltas;
    (void)n; (void)vocab_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_eg2_is_unified_memory(void) {
    return 0;
}

int es_eg2_gemm_f32(
    const float* x, const float* w, float* y,
    int rows, int in_dim, int out_dim, es_stream_t stream) {
    (void)x; (void)w; (void)y;
    (void)rows; (void)in_dim; (void)out_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_eg2_rmsnorm_f32(
    const float* x, const float* w, float* out,
    int rows, int dim, float eps, es_stream_t stream) {
    (void)x; (void)w; (void)out;
    (void)rows; (void)dim; (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_eg2_rmsnorm_res_scale_f32(
    const float* x, const float* w, float* residual,
    int rows, int dim, float eps, float layer_scale, es_stream_t stream) {
    (void)x; (void)w; (void)residual;
    (void)rows; (void)dim; (void)eps; (void)layer_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_eg2_rope_f32(
    float* vec, int seq_len, int n_heads, int head_dim,
    float theta, es_stream_t stream) {
    (void)vec; (void)seq_len; (void)n_heads; (void)head_dim;
    (void)theta; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_eg2_geglu_tanh_f32(
    const float* gate, const float* up, float* out,
    int n, es_stream_t stream) {
    (void)gate; (void)up; (void)out; (void)n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_eg2_attn_bidir_f32(
    const float* Q, const float* K, const float* V,
    const uint8_t* mask, float* O,
    int seq_len, int n_heads, int n_kv_heads, int head_dim,
    int window_size, float scale, es_stream_t stream) {
    (void)Q; (void)K; (void)V; (void)mask; (void)O;
    (void)seq_len; (void)n_heads; (void)n_kv_heads; (void)head_dim;
    (void)window_size; (void)scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_eg2_mean_pool_l2_f32(
    const float* hidden, const uint8_t* mask, const float* proj_w,
    float* out, int seq_len, int hidden_dim, int out_dim, es_stream_t stream) {
    (void)hidden; (void)mask; (void)proj_w; (void)out;
    (void)seq_len; (void)hidden_dim; (void)out_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_eg2_dequant_exl3_had_f32(
    const uint32_t* trellis, const void* suh, const void* svh,
    float* w_out_f32, int32_t k_dim, int32_t n_dim, int32_t bpw, int32_t cb,
    es_stream_t stream) {
    (void)trellis; (void)suh; (void)svh; (void)w_out_f32;
    (void)k_dim; (void)n_dim; (void)bpw; (void)cb; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_vision_layernorm_f16(
    void* dst_f16, const void* src_f16, const void* w_f16, const void* b_f16,
    int rows, int dim, float eps, es_stream_t stream) {
    (void)dst_f16; (void)src_f16; (void)w_f16; (void)b_f16;
    (void)rows; (void)dim; (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_vision_add_bias_f16(
    void* dst_f16, const void* bias_f16, int rows, int dim, es_stream_t stream) {
    (void)dst_f16; (void)bias_f16; (void)rows; (void)dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_vision_add_residual_f16(
    void* dst_f16, const void* add_f16, int n, es_stream_t stream) {
    (void)dst_f16; (void)add_f16; (void)n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_vision_gelu_tanh_f16(
    void* dst_f16, const void* src_f16, int n, es_stream_t stream) {
    (void)dst_f16; (void)src_f16; (void)n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_vision_rope_2d_f16(
    void* q_f16, void* k_f16, const void* inv_freq_f32,
    int seq_len, int num_heads, int head_dim, es_stream_t stream) {
    (void)q_f16; (void)k_f16; (void)inv_freq_f32;
    (void)seq_len; (void)num_heads; (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_vision_transpose_merge_f16(
    const void* src_f16, void* dst_f16,
    int32_t num_tokens, int32_t merge_sq, int32_t h_dim, es_stream_t stream) {
    (void)src_f16; (void)dst_f16; (void)num_tokens;
    (void)merge_sq; (void)h_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_vision_sdpa_f16(
    void* out_f16, const void* q_f16, const void* k_f16, const void* v_f16,
    int seq_len, int num_heads, int head_dim, es_stream_t stream) {
    (void)out_f16; (void)q_f16; (void)k_f16; (void)v_f16;
    (void)seq_len; (void)num_heads; (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_vision_bf16_to_f16(
    void* dst_f16, const void* src_bf16, int n, es_stream_t stream) {
    (void)dst_f16; (void)src_bf16; (void)n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_vision_split_qkv_f16(
    void* q_f16, void* k_f16, void* v_f16, const void* qkv_f16,
    int seq_len, int hidden_size, es_stream_t stream) {
    (void)q_f16; (void)k_f16; (void)v_f16; (void)qkv_f16;
    (void)seq_len; (void)hidden_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_rope_mrope_3d_yarn_f16(
    void* q_f16, void* k_f16,
    const int* pos_t, const int* pos_h, const int* pos_w,
    int n_toks, int n_q_heads, int n_kv_heads, int head_dim, int rot_dim,
    int sec_t, int sec_h, int sec_w, float rope_theta, float yarn_factor,
    float yarn_attn_factor, float beta_fast, float beta_slow, int orig_max_pos,
    es_stream_t stream) {
    (void)q_f16; (void)k_f16; (void)pos_t; (void)pos_h; (void)pos_w;
    (void)n_toks; (void)n_q_heads; (void)n_kv_heads; (void)head_dim; (void)rot_dim;
    (void)sec_t; (void)sec_h; (void)sec_w; (void)rope_theta; (void)yarn_factor;
    (void)yarn_attn_factor; (void)beta_fast; (void)beta_slow; (void)orig_max_pos;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_vision_resize_norm_patchify_f16(
    void* dst_patches_f16, const unsigned char* src_rgb_u8,
    int src_h, int src_w, int dst_h, int dst_w,
    int patch_size, int merge_size, int temporal_patch_size,
    float mean0, float mean1, float mean2,
    float inv_std0, float inv_std1, float inv_std2,
    es_stream_t stream) {
    (void)dst_patches_f16; (void)src_rgb_u8;
    (void)src_h; (void)src_w; (void)dst_h; (void)dst_w;
    (void)patch_size; (void)merge_size; (void)temporal_patch_size;
    (void)mean0; (void)mean1; (void)mean2;
    (void)inv_std0; (void)inv_std1; (void)inv_std2;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_vision_f16_to_bf16(
    void* dst_bf16, const void* src_f16, int n, es_stream_t stream) {
    (void)dst_bf16; (void)src_f16; (void)n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_vision_add_bias_bf16(
    void* dst_bf16, const void* bias_bf16, int rows, int dim, es_stream_t stream) {
    (void)dst_bf16; (void)bias_bf16; (void)rows; (void)dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_vision_gelu_tanh_bf16(
    void* dst_bf16, const void* src_bf16, int n, es_stream_t stream) {
    (void)dst_bf16; (void)src_bf16; (void)n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_vision_rope_2d_interleaved_bf16(
    void* q_bf16, void* k_bf16, const float* inv_freq_f32,
    int seq_len, int num_heads, int head_dim, es_stream_t stream) {
    (void)q_bf16; (void)k_bf16; (void)inv_freq_f32;
    (void)seq_len; (void)num_heads; (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_vision_sdpa_bf16(
    void* out_bf16, const void* q_bf16, const void* k_bf16, const void* v_bf16,
    int seq_len, int num_heads, int head_dim, es_stream_t stream) {
    (void)out_bf16; (void)q_bf16; (void)k_bf16; (void)v_bf16;
    (void)seq_len; (void)num_heads; (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_cluster_rmsnorm_mix_f16(
    const void* x_f16, const void* residual_f16, const void* weight_f16, void* out_f16,
    int32_t rows, int32_t hidden_dim, float eps, es_stream_t stream) {
    (void)x_f16; (void)residual_f16; (void)weight_f16; (void)out_f16;
    (void)rows; (void)hidden_dim; (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_lmhead_nvfp4_fused_mask_top32(
    const uint8_t* x_q, const uint8_t* x_sf, const float* x_gs,
    const uint8_t* w_q, const uint8_t* w_sf, float w_gs,
    const uint32_t* grammar_mask, float* out_top32_vals, int32_t* out_top32_ids,
    float* scratch_vals, int32_t* scratch_ids,
    int B, int V, int K, int num_chunks, es_stream_t stream) {
    (void)x_q; (void)x_sf; (void)x_gs; (void)w_q; (void)w_sf; (void)w_gs;
    (void)grammar_mask; (void)out_top32_vals; (void)out_top32_ids;
    (void)scratch_vals; (void)scratch_ids;
    (void)B; (void)V; (void)K; (void)num_chunks; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_lmhead_cluster_major_readout_f16(
    const void* x_f16, const void* centroids_f16,
    const int32_t* cluster_offsets, const int32_t* cluster_tok_ids,
    const void* w_clustered_f16, const uint32_t* grammar_mask,
    float* out_vals, int32_t* out_ids,
    int B, int V, int K, int num_clusters, int top_clusters, int top_k,
    es_stream_t stream) {
    (void)x_f16; (void)centroids_f16; (void)cluster_offsets; (void)cluster_tok_ids;
    (void)w_clustered_f16; (void)grammar_mask; (void)out_vals; (void)out_ids;
    (void)B; (void)V; (void)K; (void)num_clusters; (void)top_clusters; (void)top_k;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_split_vocab_gumbel_sample_f32(
    const float* logits, const uint32_t* grammar_mask,
    int32_t* out_token_ids, double* out_scores,
    void* scratch_buf, size_t scratch_bytes,
    int B, int V, float temperature, int top_k, float top_p,
    uint64_t seed, const uint64_t* seq_ids, const uint64_t* token_positions,
    es_stream_t stream) {
    (void)logits; (void)grammar_mask; (void)out_token_ids; (void)out_scores;
    (void)scratch_buf; (void)scratch_bytes;
    (void)B; (void)V; (void)temperature; (void)top_k; (void)top_p;
    (void)seed; (void)seq_ids; (void)token_positions; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_sparse_subvocab_residual_sample_f32(
    const float* p_sub, const float* q_sub, const int32_t* sub_to_full,
    int32_t* out_full_ids, float* out_residual_mass,
    int B, int M, uint64_t seed,
    const uint64_t* seq_ids, const uint64_t* token_positions,
    es_stream_t stream) {
    (void)p_sub; (void)q_sub; (void)sub_to_full;
    (void)out_full_ids; (void)out_residual_mass;
    (void)B; (void)M; (void)seed; (void)seq_ids; (void)token_positions;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_cpu_simd16_argmax_f32(
    const float* logits, int V, int32_t* out_id, float* out_val) {
    if (!logits || V <= 0 || !out_id) return ES_ERR_INVALID_ARG;
    int32_t best_id = -1;
    float best_v = 0.0f;
    for (int i = 0; i < V; ++i) {
        const float v = logits[i];
        if (isnan(v)) continue;
        if (best_id < 0 || v > best_v) {
            best_v = v;
            best_id = i;
        }
    }
    if (best_id < 0) return ES_ERR_INVALID_ARG;
    *out_id = best_id;
    if (out_val) *out_val = best_v;
    return ES_OK;
}

es_status_t es_cpu_exact_nucleus_f32(
    const float* logits, int V, float temperature, int top_k,
    float top_p, float min_p, double u01, int32_t* out_id, double* out_prob) {
    (void)logits;
    (void)V;
    (void)temperature;
    (void)top_k;
    (void)top_p;
    (void)min_p;
    (void)u01;
    (void)out_id;
    (void)out_prob;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_graph_switch_verify_create(
    es_graph_switch_handle_t* out_handle, int32_t* d_width, int32_t* d_packet_tokens,
    float* d_out_scores, int32_t* d_executed_width) {
    (void)out_handle; (void)d_width; (void)d_packet_tokens;
    (void)d_out_scores; (void)d_executed_width;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_graph_switch_verify_launch(
    es_graph_switch_handle_t handle, const es_verify_packet_t* host_pinned_packet, es_stream_t stream) {
    (void)handle; (void)host_pinned_packet; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_graph_switch_verify_destroy(es_graph_switch_handle_t handle) {
    (void)handle;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_three_stream_overlap_step(
    float* d_main, float* d_aux, float* d_bg, float* d_out, int n,
    es_stream_t main_stream, es_stream_t aux_stream, es_stream_t bg_stream) {
    (void)d_main; (void)d_aux; (void)d_bg; (void)d_out; (void)n;
    (void)main_stream; (void)aux_stream; (void)bg_stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_stream_write_value32_dma(
    uint32_t* host_mapped_flag, uint32_t value,
    int32_t* out_used_driver_memop, es_stream_t stream) {
    (void)host_mapped_flag; (void)value; (void)out_used_driver_memop; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_graph_cost_probe_us(
    es_graph_switch_handle_t handle, const es_verify_packet_t* host_pinned_packet, int iters,
    float* out_eager_us, float* out_graph_us, int32_t* out_recommend_graph,
    es_stream_t stream) {
    (void)handle; (void)host_pinned_packet; (void)iters;
    (void)out_eager_us; (void)out_graph_us; (void)out_recommend_graph; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_graph_registry_select_profile(
    int32_t sm_major, int32_t sm_minor, int32_t sm_count,
    es_graph_registry_profile_t* out_profile) {
    if (!out_profile || sm_major <= 0 || sm_count <= 0) return ES_ERR_INVALID_ARG;
    out_profile->sm_arch = sm_major * 10 + sm_minor;
    out_profile->max_graph_batch = (sm_major >= 12) ? 64 : 32;
    out_profile->supports_pdl = (sm_major >= 9) ? 1 : 0;
    out_profile->supports_cond_switch = 1;
    out_profile->verify_buckets[0] = 2;
    out_profile->verify_buckets[1] = 4;
    out_profile->verify_buckets[2] = 8;
    out_profile->l2_persist_mib = (sm_major >= 12) ? ((sm_count >= 180) ? 32 : 24) : 16;
    return ES_OK;
}

es_status_t es_ncm_residual_vq_step_f16(
    const void* residual_in_f16, const void* codebook_f16,
    int32_t* out_codes, void* out_quantized_f16,
    int32_t num_pos, int32_t codebook_size, int32_t dim, es_stream_t stream) {
    (void)residual_in_f16; (void)codebook_f16; (void)out_codes; (void)out_quantized_f16;
    (void)num_pos; (void)codebook_size; (void)dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_ncm_upsample_accum_f16(
    const void* coarse_f16, void* accum_f16, void* residual_inout_f16,
    int32_t coarse_len, int32_t target_len, int32_t dim, int32_t mode_linear, es_stream_t stream) {
    (void)coarse_f16; (void)accum_f16; (void)residual_inout_f16;
    (void)coarse_len; (void)target_len; (void)dim; (void)mode_linear; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_green_ctx_create_trio(
    int32_t transfer_sms, int32_t aux_sms, int32_t coscheduled_sm_count,
    es_stream_t* out_compute_stream, es_stream_t* out_transfer_stream, es_stream_t* out_aux_stream,
    int32_t* out_active, int32_t* out_compute_sms, int32_t* out_transfer_sms, int32_t* out_aux_sms) {
    (void)transfer_sms; (void)aux_sms; (void)coscheduled_sm_count;
    (void)out_compute_stream; (void)out_transfer_stream; (void)out_aux_stream;
    (void)out_active; (void)out_compute_sms; (void)out_transfer_sms; (void)out_aux_sms;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_green_ctx_destroy_trio(
    es_stream_t compute_stream, es_stream_t transfer_stream, es_stream_t aux_stream) {
    (void)compute_stream; (void)transfer_stream; (void)aux_stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_graph_add_deps_flushed(
    es_graph_t graph, const es_graph_node_t* from_nodes, const es_graph_node_t* to_nodes,
    const int32_t* edge_types, int32_t num_deps, int32_t* out_flush_count) {
    (void)graph; (void)from_nodes; (void)to_nodes;
    (void)edge_types; (void)num_deps; (void)out_flush_count;
    return ES_ERR_UNSUPPORTED;
}

int es_loopcd_extrapolate_guarded_f16(
    void* dst_f16, const void* h_cur_f16, const void* h_ref_f16,
    const uint8_t* think_mask_dev, int n_rows, int dim,
    float alpha, float outlier_rms_mult, int preserve_rms, es_stream_t stream) {
    (void)dst_f16; (void)h_cur_f16; (void)h_ref_f16; (void)think_mask_dev;
    (void)n_rows; (void)dim; (void)alpha; (void)outlier_rms_mult;
    (void)preserve_rms; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_folded_rmsnorm_splitk_add_f16(
    const void* x, const void* w_folded, const void* residual,
    float* d_workspace, int32_t* d_dep_counter, int32_t* d_done_counter,
    void* y, int32_t rows, int32_t k_dim, int32_t n_dim, int32_t split_k,
    int32_t dep_target, int32_t epoch, float eps, es_stream_t stream) {
    (void)x; (void)w_folded; (void)residual; (void)d_workspace;
    (void)d_dep_counter; (void)d_done_counter; (void)y; (void)rows;
    (void)k_dim; (void)n_dim; (void)split_k; (void)dep_target;
    (void)epoch; (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_sys_acquire_spin_wait_u64(
    const uint64_t* d_counter, uint64_t target_val, uint32_t max_spins,
    int32_t* d_status_out, uint64_t* d_observed_out, es_stream_t stream) {
    (void)d_counter; (void)target_val; (void)max_spins;
    (void)d_status_out; (void)d_observed_out; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_lora_stacked_sibling_blockdiag_f16(
    const void* x, const void* a_stacked, const void* b_packed,
    const int32_t* d_rank_off, const int32_t* d_rank_len,
    const int32_t* d_out_off, const int32_t* d_out_len,
    const int32_t* d_b_off, const float* d_slice_scales,
    float* d_mid_f32, void* y, int32_t rows, int32_t in_dim,
    int32_t total_out_dim, int32_t total_rank, int32_t num_slices,
    float global_scale, int32_t bypass_flag, es_stream_t stream) {
    (void)x; (void)a_stacked; (void)b_packed; (void)d_rank_off;
    (void)d_rank_len; (void)d_out_off; (void)d_out_len; (void)d_b_off;
    (void)d_slice_scales; (void)d_mid_f32; (void)y; (void)rows;
    (void)in_dim; (void)total_out_dim; (void)total_rank; (void)num_slices;
    (void)global_scale; (void)bypass_flag; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_shared_gumbel_couple_sample_f32(
    const float* logits, int32_t* d_out_tokens, float* d_out_scores,
    int32_t batch_size, int32_t vocab_size, float temperature,
    uint64_t seed, uint64_t base_counter, es_stream_t stream) {
    (void)logits; (void)d_out_tokens; (void)d_out_scores;
    (void)batch_size; (void)vocab_size; (void)temperature;
    (void)seed; (void)base_counter; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_lmhead_3bit_mma_f16(
    const void* x, const uint8_t* w_codes_3b, const void* w_scales_f16,
    const void* w_zeros_f16, float* logits_f32, int32_t rows,
    int32_t vocab_size, int32_t k_dim, es_stream_t stream) {
    (void)x; (void)w_codes_3b; (void)w_scales_f16; (void)w_zeros_f16;
    (void)logits_f32; (void)rows; (void)vocab_size; (void)k_dim;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_fwht128_nosmem_swizzle_f16(
    const void* x, const void* scale_in, void* y,
    int32_t num_chunks, int32_t swizzle_out, es_stream_t stream) {
    (void)x; (void)scale_in; (void)y; (void)num_chunks;
    (void)swizzle_out; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_compact_decode_prep_f16(
    const void* qkv_packed, const void* a_raw, const void* b_raw,
    const float* a_log, const float* dt_bias, void* q_out, void* k_out,
    void* v_out, float* g_out, float* beta_out, int32_t rows,
    int32_t num_heads, int32_t head_dim, int32_t val_dim,
    float eps, es_stream_t stream) {
    (void)qkv_packed; (void)a_raw; (void)b_raw; (void)a_log; (void)dt_bias;
    (void)q_out; (void)k_out; (void)v_out; (void)g_out; (void)beta_out;
    (void)rows; (void)num_heads; (void)head_dim; (void)val_dim;
    (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_compensated_bf16_pair_dot_f32(
    const float* a, const float* b, float* out,
    int32_t rows, int32_t n_dim, int32_t k_dim, es_stream_t stream) {
    (void)a; (void)b; (void)out; (void)rows; (void)n_dim; (void)k_dim;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_binary_xor4_factored_gemv_f16(
    const void* x_f16, const void* s_g_f16, const uint32_t* u_bits,
    const void* s_l_f16, const uint32_t* v_bits, const void* s_h_f16,
    void* z_scratch_f16, void* y_f16, int32_t M, int32_t K, int32_t R,
    int32_t N, es_stream_t stream) {
    (void)x_f16; (void)s_g_f16; (void)u_bits; (void)s_l_f16; (void)v_bits;
    (void)s_h_f16; (void)z_scratch_f16; (void)y_f16; (void)M; (void)K;
    (void)R; (void)N; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_swiglu_kronecker_had_nvfp4_f16(
    const void* gate_f16, const void* up_f16, const int32_t* token_idx,
    const float* router_w, const int8_t* rad_signs, uint8_t* out_q,
    uint8_t* out_scales, int32_t T, int32_t Q, int32_t N, es_stream_t stream) {
    (void)gate_f16; (void)up_f16; (void)token_idx; (void)router_w;
    (void)rad_signs; (void)out_q; (void)out_scales; (void)T; (void)Q;
    (void)N; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_single_pass_kq_step_f32(
    float* state, float* ring_snapshots, const float* k_in, const float* q_in,
    const float* v_in, const float* gamma_in, const float* beta_in,
    float* o_out, int32_t BH, int32_t Dk, int32_t Dv, int32_t ring_slot,
    int32_t ring_cap, es_stream_t stream) {
    (void)state; (void)ring_snapshots; (void)k_in; (void)q_in; (void)v_in;
    (void)gamma_in; (void)beta_in; (void)o_out; (void)BH; (void)Dk; (void)Dv;
    (void)ring_slot; (void)ring_cap; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_householder_qr_beta_lloydmax_f32(
    const float* in_a, float* out_q, float* work_r, int32_t qr_dim,
    float* out_centroids, int32_t num_levels, int32_t lloyd_iters,
    const float* k_in, const float* v_in, int8_t* k_q, uint16_t* k_scale_f16,
    uint8_t* v_q, uint16_t* v_scale_f16, int32_t* contract_err_count,
    int32_t kv_rows, int32_t kv_dim, es_stream_t stream) {
    (void)in_a; (void)out_q; (void)work_r; (void)qr_dim; (void)out_centroids;
    (void)num_levels; (void)lloyd_iters; (void)k_in; (void)v_in; (void)k_q;
    (void)k_scale_f16; (void)v_q; (void)v_scale_f16; (void)contract_err_count;
    (void)kv_rows; (void)kv_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kronecker_lstm_chunk_f32(
    const float* q_in, const float* k_in, const float* v_in, const float* g_in,
    const float* beta_in, const float* c_in, float* state, float* o_out,
    int32_t BH, int32_t T, int32_t K, int32_t V, int32_t chunk_size,
    int32_t allow_neg_eig, float beta_max, es_stream_t stream) {
    (void)q_in; (void)k_in; (void)v_in; (void)g_in; (void)beta_in; (void)c_in;
    (void)state; (void)o_out; (void)BH; (void)T; (void)K; (void)V;
    (void)chunk_size; (void)allow_neg_eig; (void)beta_max; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_thin_m_apage_dual_attn_f16(
    const void* thin_a_f16, const void* thin_b_f16, void* thin_c_f16,
    int32_t thin_M, int32_t thin_N, int32_t thin_K, const void* q_f16,
    void* k_cache_f16, void* v_cache_f16, const void* k_new_f16,
    const void* v_new_f16, const float* cos_pos, const float* sin_pos,
    float* split_partial_o, float* split_partial_m, float* split_partial_l,
    void* o_out_f16, int32_t B, int32_t Hq, int32_t Hkv, int32_t seq_len,
    int32_t max_seq, int32_t head_dim, int32_t sm_count, int32_t max_splits,
    int32_t* out_selected_mode, int32_t* out_selected_splits, void* trace_buf,
    uint32_t* trace_cursor, uint32_t trace_cap, uint32_t watchdog_limit,
    uint32_t* watchdog_faults, int32_t trigger_watchdog_test,
    es_stream_t stream) {
    (void)thin_a_f16; (void)thin_b_f16; (void)thin_c_f16; (void)thin_M;
    (void)thin_N; (void)thin_K; (void)q_f16; (void)k_cache_f16;
    (void)v_cache_f16; (void)k_new_f16; (void)v_new_f16; (void)cos_pos;
    (void)sin_pos; (void)split_partial_o; (void)split_partial_m;
    (void)split_partial_l; (void)o_out_f16; (void)B; (void)Hq; (void)Hkv;
    (void)seq_len; (void)max_seq; (void)head_dim; (void)sm_count;
    (void)max_splits; (void)out_selected_mode; (void)out_selected_splits;
    (void)trace_buf; (void)trace_cursor; (void)trace_cap; (void)watchdog_limit;
    (void)watchdog_faults; (void)trigger_watchdog_test; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_philox_gumbel_max_sample_f32(
    int32_t* out_tokens, float* out_gumbel_noise, uint32_t* out_revidx_offset,
    uint32_t* out_revidx_word, const float* logits_f32, int32_t batch_size,
    int32_t vocab_size, float temperature, uint64_t seed, es_stream_t stream) {
    (void)out_tokens; (void)out_gumbel_noise; (void)out_revidx_offset;
    (void)out_revidx_word; (void)logits_f32; (void)batch_size;
    (void)vocab_size; (void)temperature; (void)seed; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_epilogue_nextlayer_nvfp4_quant_f16(
    const float* acc_f32, const float* wcscales, const float* bias,
    const float* smooth_next, void* out_f16, uint8_t* out_q_e2m1,
    uint8_t* out_scales_e4m3, uint32_t* tile_counters, int32_t rows,
    int32_t cols, int32_t had_block_size, float global_scale,
    es_stream_t stream) {
    (void)acc_f32; (void)wcscales; (void)bias; (void)smooth_next;
    (void)out_f16; (void)out_q_e2m1; (void)out_scales_e4m3; (void)tile_counters;
    (void)rows; (void)cols; (void)had_block_size; (void)global_scale;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_givens_rot_lop3_int4_dequant_f16(
    const uint32_t* in_int4_packed, const void* in_f16, const float* scales,
    const int32_t* pair_indices, const float* pair_angles,
    const float* dxxt_corr, const int32_t* active_mask, void* out_f16,
    int32_t rows, int32_t cols, int32_t group_size, int32_t k_rot,
    int32_t reverse, int32_t is_routed_expert, es_stream_t stream) {
    (void)in_int4_packed; (void)in_f16; (void)scales; (void)pair_indices;
    (void)pair_angles; (void)dxxt_corr; (void)active_mask; (void)out_f16;
    (void)rows; (void)cols; (void)group_size; (void)k_rot; (void)reverse;
    (void)is_routed_expert; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_swizzle_atom_nhd_layout_f16(
    const void* src_f16, void* dst_f16, int32_t* out_atom_bytes,
    int32_t batch_size, int32_t seq_len, int32_t num_heads, int32_t head_dim,
    int64_t src_stride_b, int64_t src_stride_n, int64_t src_stride_h,
    int64_t dst_stride_b, int64_t dst_stride_n, int64_t dst_stride_h,
    int32_t emit_swizzled, es_stream_t stream) {
    (void)src_f16; (void)dst_f16; (void)out_atom_bytes; (void)batch_size;
    (void)seq_len; (void)num_heads; (void)head_dim; (void)src_stride_b;
    (void)src_stride_n; (void)src_stride_h; (void)dst_stride_b;
    (void)dst_stride_n; (void)dst_stride_h; (void)emit_swizzled; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_raised_cosine_2d_bump_bridge_f32(
    const float* write_coords, const float* read_coords,
    const float* retention_logits, const float* backbone_hidden,
    const float* bridge_readout, int32_t* out_write_cells,
    float* out_write_phi, int32_t* out_read_cells, float* out_read_phi,
    float* out_alpha, float* out_hidden, int32_t* out_cache_positions,
    int32_t num_tokens, int32_t hidden_dim, int32_t bump_kind,
    float bridge_gate_logit, int32_t num_soft_tokens,
    int32_t num_prompt_tokens, es_stream_t stream) {
    (void)write_coords; (void)read_coords; (void)retention_logits;
    (void)backbone_hidden; (void)bridge_readout; (void)out_write_cells;
    (void)out_write_phi; (void)out_read_cells; (void)out_read_phi;
    (void)out_alpha; (void)out_hidden; (void)out_cache_positions;
    (void)num_tokens; (void)hidden_dim; (void)bump_kind;
    (void)bridge_gate_logit; (void)num_soft_tokens; (void)num_prompt_tokens;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gpu_algo_r_reservoir_sketch_f16(
    const void* acts_f16, double* abs_sum_f64, double* fire_counts_f64,
    void* sketch_f16, int32_t n_tok, int32_t num_neurons,
    int32_t reservoir_cap, int32_t top_k, int32_t domain_id,
    int32_t num_domains, int64_t m_seen_before, uint64_t rng_seed,
    int32_t store_abs, es_stream_t stream) {
    (void)acts_f16; (void)abs_sum_f64; (void)fire_counts_f64; (void)sketch_f16;
    (void)n_tok; (void)num_neurons; (void)reservoir_cap; (void)top_k;
    (void)domain_id; (void)num_domains; (void)m_seen_before; (void)rng_seed;
    (void)store_abs; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_dflash2_tap_hc_mean_bf16(
    const float* streams_f32, const void* hidden_f16, void* tap_out,
    int bsz, int rows, int num_streams, int hidden_dim,
    int tap_slot, int num_taps, es_stream_t stream) {
    (void)streams_f32; (void)hidden_f16; (void)tap_out;
    (void)bsz; (void)rows; (void)num_streams; (void)hidden_dim;
    (void)tap_slot; (void)num_taps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_dflash2_dynamic_conv_bf16(
    const void* x_in, const void* base_kernel, const void* dyn_proj_out,
    void* x_out, int bsz, int block_size, int hidden_dim,
    int group_size, int kernel_size, int side, es_stream_t stream) {
    (void)x_in; (void)base_kernel; (void)dyn_proj_out; (void)x_out;
    (void)bsz; (void)block_size; (void)hidden_dim;
    (void)group_size; (void)kernel_size; (void)side; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_dflash2_kv_ring_append_bf16(
    const void* k_new, const void* v_new, void* k_ring, void* v_ring,
    const void* k_norm_w, const int32_t* slot_ids, const int32_t* ring_pos,
    int bsz, int n_new, int num_kv_heads, int head_dim, int ring_cap,
    float rope_theta, float rms_eps, es_stream_t stream) {
    (void)k_new; (void)v_new; (void)k_ring; (void)v_ring; (void)k_norm_w;
    (void)slot_ids; (void)ring_pos; (void)bsz; (void)n_new;
    (void)num_kv_heads; (void)head_dim; (void)ring_cap;
    (void)rope_theta; (void)rms_eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_dflash2_kv_ring_append_multi_bf16(
    const void* const* k_news, const void* const* v_news,
    void* const* k_rings, void* const* v_rings,
    const void* const* k_norm_ws, int n_layers,
    const int32_t* slot_ids, const int32_t* ring_pos,
    int bsz, int n_new, int num_kv_heads, int head_dim, int ring_cap,
    float rope_theta, float rms_eps, es_stream_t stream) {
    (void)k_news; (void)v_news; (void)k_rings; (void)v_rings; (void)k_norm_ws;
    (void)n_layers; (void)slot_ids; (void)ring_pos; (void)bsz; (void)n_new;
    (void)num_kv_heads; (void)head_dim; (void)ring_cap;
    (void)rope_theta; (void)rms_eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_dflash2_bidir_sliding_attn_bf16(
    const void* q_in, const void* k_block, const void* v_block,
    const void* k_ring, const void* v_ring,
    const void* q_norm_w, const void* k_norm_w,
    const int32_t* slot_ids, const int32_t* ctx_lens, const int32_t* base_pos,
    void* attn_out, int bsz, int block_size, int num_q_heads, int num_kv_heads,
    int head_dim, int ring_cap, float rope_theta, float rms_eps,
    es_stream_t stream) {
    (void)q_in; (void)k_block; (void)v_block; (void)k_ring; (void)v_ring;
    (void)q_norm_w; (void)k_norm_w; (void)slot_ids; (void)ctx_lens; (void)base_pos;
    (void)attn_out; (void)bsz; (void)block_size; (void)num_q_heads; (void)num_kv_heads;
    (void)head_dim; (void)ring_cap; (void)rope_theta; (void)rms_eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_dflash2_select_chain_bf16(
    const float* logits_f32, const void* proj_hidden,
    const void* pred_cb, const void* succ_cb,
    const int32_t* root_tokens, int32_t* out_tokens,
    float* out_probs, float* out_sum_sq,
    int bsz, int block_size, int vocab_size, int selector_rank, int top_k,
    es_stream_t stream) {
    (void)logits_f32; (void)proj_hidden; (void)pred_cb; (void)succ_cb;
    (void)root_tokens; (void)out_tokens; (void)out_probs; (void)out_sum_sq;
    (void)bsz; (void)block_size; (void)vocab_size; (void)selector_rank; (void)top_k;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_dflash2_select_chain_f16(
    const void* logits_f16, const void* proj_hidden,
    const void* pred_cb, const void* succ_cb,
    const int32_t* root_tokens, int32_t* out_tokens,
    float* out_probs, float* out_sum_sq,
    int bsz, int block_size, int vocab_size, int selector_rank, int top_k,
    int has_root_row, void* scratch_buf, es_stream_t stream) {
    (void)logits_f16; (void)proj_hidden; (void)pred_cb; (void)succ_cb;
    (void)root_tokens; (void)out_tokens; (void)out_probs; (void)out_sum_sq;
    (void)bsz; (void)block_size; (void)vocab_size; (void)selector_rank; (void)top_k;
    (void)has_root_row; (void)scratch_buf; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_dflash2_select_chain_f16_mapped(
    const void* logits_f16, const void* proj_hidden,
    const void* pred_cb, const void* succ_cb,
    const int32_t* root_tokens, const int32_t* vocab_map,
    int32_t* out_tokens, float* out_probs, float* out_sum_sq,
    int bsz, int block_size, int short_vocab_size, int full_vocab_size,
    int selector_rank, int top_k, int has_root_row, void* scratch_buf,
    es_stream_t stream) {
    (void)logits_f16; (void)proj_hidden; (void)pred_cb; (void)succ_cb;
    (void)root_tokens; (void)vocab_map; (void)out_tokens; (void)out_probs;
    (void)out_sum_sq; (void)bsz; (void)block_size; (void)short_vocab_size;
    (void)full_vocab_size; (void)selector_rank; (void)top_k; (void)has_root_row;
    (void)scratch_buf; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_dflash2_draft_lm_head_32k_f16(
    const void* x_f16, const int8_t* draft_w_i8,
    const void* draft_scales_f16, void* out_logits_f16,
    int32_t rows, int32_t k_dim, int32_t draft_vocab_n, es_stream_t stream) {
    (void)x_f16; (void)draft_w_i8; (void)draft_scales_f16; (void)out_logits_f16;
    (void)rows; (void)k_dim; (void)draft_vocab_n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_dflash2_select_tree_bf16(
    const float* logits_f32, const void* proj_hidden,
    const void* pred_cb, const void* succ_cb,
    int32_t root_token, int32_t* out_tokens, int32_t* out_parents,
    float* out_scores, int* out_count,
    int block_size, int vocab_size, int selector_rank, int top_k,
    int max_nodes, int branch_factor, es_stream_t stream) {
    (void)logits_f32; (void)proj_hidden; (void)pred_cb; (void)succ_cb;
    (void)root_token; (void)out_tokens; (void)out_parents; (void)out_scores; (void)out_count;
    (void)block_size; (void)vocab_size; (void)selector_rank; (void)top_k;
    (void)max_nodes; (void)branch_factor; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_dflash2_select_tree_f16_mapped(
    const void* logits_f16, const void* proj_hidden,
    const void* pred_cb, const void* succ_cb,
    int32_t root_token, const int32_t* vocab_map,
    int32_t* out_tokens, int32_t* out_parents,
    float* out_scores, int* out_count,
    int block_size, int short_vocab_size, int full_vocab_size,
    int selector_rank, int top_k, int max_nodes, int branch_factor,
    int has_root_row, void* scratch_buf, es_stream_t stream) {
    (void)logits_f16; (void)proj_hidden; (void)pred_cb; (void)succ_cb;
    (void)root_token; (void)vocab_map; (void)out_tokens; (void)out_parents;
    (void)out_scores; (void)out_count; (void)block_size; (void)short_vocab_size;
    (void)full_vocab_size; (void)selector_rank; (void)top_k; (void)max_nodes;
    (void)branch_factor; (void)has_root_row; (void)scratch_buf; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_dflash2_embed_block_bf16(
    const int32_t* d_root_tokens, int32_t mask_token_id,
    const void* target_embed_f16, void* x_out_bf16,
    int32_t bsz, int32_t block_size, int32_t hidden_dim, int32_t vocab_size,
    es_stream_t stream) {
    (void)d_root_tokens; (void)mask_token_id; (void)target_embed_f16; (void)x_out_bf16;
    (void)bsz; (void)block_size; (void)hidden_dim; (void)vocab_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_dflash2_swiglu_bf16(
    const void* gate_bf16, const void* up_bf16, void* out_bf16,
    int32_t rows, int32_t inter_dim, es_stream_t stream) {
    (void)gate_bf16; (void)up_bf16; (void)out_bf16;
    (void)rows; (void)inter_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_dflash2_residual_add_bf16(
    void* dst_bf16, const void* addend_bf16, int32_t elems, es_stream_t stream) {
    (void)dst_bf16; (void)addend_bf16; (void)elems; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_dflash2_cast_bf16_to_f16(
    const void* src_bf16, void* dst_f16, int32_t elems, es_stream_t stream) {
    (void)src_bf16; (void)dst_f16; (void)elems; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_ple_ngram_gather_f16(
    const int32_t* d_token_ids,
    const int32_t* d_slots,
    int32_t* d_slot_tok_hist,
    const void* table_bf16_dev,
    const int64_t* d_head_offsets,
    const int64_t* d_head_vocab_sizes,
    const int64_t* d_layer_multipliers,
    void* out_f16,
    int32_t rows,
    int32_t ngram_size,
    int32_t heads_per_ngram,
    int32_t num_heads,
    int32_t head_dim,
    int64_t total_rows,
    int64_t eos_token_id,
    int32_t update_hist,
    es_stream_t stream) {
    (void)d_token_ids; (void)d_slots; (void)d_slot_tok_hist; (void)table_bf16_dev;
    (void)d_head_offsets; (void)d_head_vocab_sizes; (void)d_layer_multipliers;
    (void)out_f16; (void)rows; (void)ngram_size; (void)heads_per_ngram;
    (void)num_heads; (void)head_dim; (void)total_rows; (void)eos_token_id;
    (void)update_hist; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_apply_penalties_f32(
    float* logits,
    const int32_t* history,
    const int32_t* hist_lens,
    int32_t rows,
    int32_t vocab_size,
    int32_t hist_stride,
    float rep_penalty,
    float freq_penalty,
    float pres_penalty,
    es_stream_t stream) {
    (void)logits; (void)history; (void)hist_lens; (void)rows;
    (void)vocab_size; (void)hist_stride; (void)rep_penalty;
    (void)freq_penalty; (void)pres_penalty; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_dflash2_apply_presence_penalty_f16(
    void* logits_f16,
    const int32_t* d_unique_ids,
    const int32_t* d_count,
    const float* d_penalty,
    int32_t rows,
    int32_t eff_vocab,
    int32_t short_vocab,
    es_stream_t stream) {
    (void)logits_f16; (void)d_unique_ids; (void)d_count; (void)d_penalty;
    (void)rows; (void)eff_vocab; (void)short_vocab; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_dflash2_dynamic_conv_res_rmsnorm_bf16(
    const void* x_in, const void* base_kernel, const void* dyn_proj_out,
    void* residual_io, const void* norm_w, void* norm_out,
    int bsz, int block_size, int hidden_dim, int group_size, int kernel_size, int side,
    float rms_eps, es_stream_t stream) {
    (void)x_in; (void)base_kernel; (void)dyn_proj_out; (void)residual_io;
    (void)norm_w; (void)norm_out; (void)bsz; (void)block_size;
    (void)hidden_dim; (void)group_size; (void)kernel_size; (void)side;
    (void)rms_eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_dflash2_prealloc_splitk_scratch(
    int max_bsz,
    int block_size,
    int num_q_heads,
    int head_dim,
    int ring_cap,
    es_stream_t stream) {
    (void)max_bsz; (void)block_size; (void)num_q_heads; (void)head_dim;
    (void)ring_cap; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_loopcd_delta_norm_f16(
    const void* h_cur_f16,
    const void* h_ref_f16,
    int32_t n_rows,
    int32_t dim,
    float* out_delta_f32,
    es_stream_t stream) {
    (void)h_cur_f16; (void)h_ref_f16; (void)n_rows; (void)dim;
    (void)out_delta_f32; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_loopcd_delta_norm_f32(
    const float* h_cur_f32,
    const float* h_ref_f32,
    int32_t n_rows,
    int32_t dim,
    float* out_delta_f32,
    es_stream_t stream) {
    (void)h_cur_f32; (void)h_ref_f32; (void)n_rows; (void)dim;
    (void)out_delta_f32; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_loopcd_extrapolate_guarded_f32(
    float* dst,
    const float* h_cur,
    const float* h_ref,
    uint8_t* out_clamped,
    int32_t n_rows,
    int32_t dim,
    float omega,
    float outlier_rms_mult,
    int32_t preserve_rms,
    es_stream_t stream) {
    (void)dst; (void)h_cur; (void)h_ref; (void)out_clamped; (void)n_rows;
    (void)dim; (void)omega; (void)outlier_rms_mult; (void)preserve_rms;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

void es_set_pdl_enabled(int en) {
    (void)en;
}

es_status_t es_swiglu_ephemeral_patch_f16(
    const void* gate,
    const void* up,
    void* out,
    const int32_t* unit_indices,
    const float* scale_gate,
    const float* mix_up_to_gate,
    const float* scale_down,
    int32_t rows,
    int32_t inter_dim,
    int32_t num_edits,
    es_stream_t stream) {
    (void)gate; (void)up; (void)out; (void)unit_indices; (void)scale_gate;
    (void)mix_up_to_gate; (void)scale_down; (void)rows; (void)inter_dim;
    (void)num_edits; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

void es_cublas_release_stream(es_stream_t stream) {
    (void)stream;
}

int es_stream_graph_pin_begin(es_stream_t stream) {
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_stream_graph_pin_end(es_stream_t stream) {
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_common_dual_argmax_f32(
    const float* logits0_f32, const float* logits1_f32,
    int32_t vocab_size, int32_t* out_pair_i32, es_stream_t stream) {
    (void)logits0_f32; (void)logits1_f32; (void)vocab_size;
    (void)out_pair_i32; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_draft_bounded_mixture_bias_f32(
    float* d_logits,
    const uint32_t* d_token_bitmask,
    const int32_t* d_stop_tokens,
    int32_t num_stop_tokens,
    int32_t vocab,
    int32_t cand_id,
    float alpha,
    int32_t* d_out_skipped,
    float* d_out_stats,
    es_stream_t stream) {
    (void)d_logits; (void)d_token_bitmask; (void)d_stop_tokens;
    (void)num_stop_tokens; (void)vocab; (void)cand_id; (void)alpha;
    (void)d_out_skipped; (void)d_out_stats; (void)stream;
    return ES_ERR_UNSUPPORTED;
}
