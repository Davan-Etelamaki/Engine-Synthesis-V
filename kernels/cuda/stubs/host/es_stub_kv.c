#include "es_kernels/kv_attn.h"
#include "es_kernels/kv_cache.h"

/* CPU-only link stubs for KV cache and attention kernels (kv_cache, kv_attn). */

es_status_t es_sealkv_prewarm_scratch(es_stream_t stream) {
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_sealkv_seal_page(
    const void* sealkv_fp16, const int32_t* page_fp16_slot,
    void* k_nvfp4, void* k_scales_e4m3, void* k_mean_fp16,
    void* v_nvfp4, void* v_scales_e4m3,
    int32_t num_pages, int32_t page_size, int32_t num_kv_heads, int32_t head_dim,
    const int32_t* d_page_ids, es_stream_t stream) {
    (void)sealkv_fp16; (void)page_fp16_slot; (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)num_pages; (void)page_size;
    (void)num_kv_heads; (void)head_dim; (void)d_page_ids; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_paged_attn_decode(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc, void* out,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k, es_stream_t stream) {
    (void)q; (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)sealkv_fp16;
    (void)page_fp16_slot; (void)desc; (void)out;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)page_size; (void)sm_scale; (void)d_topk_indices; (void)top_k; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_mirror_page(
    const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, void* sealkv_fp16,
    const EsGraphDesc* desc, int32_t page_idx, int32_t phys, int32_t slot,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size, es_stream_t stream) {
    (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)sealkv_fp16;
    (void)desc; (void)page_idx; (void)phys; (void)slot;
    (void)num_kv_heads; (void)head_dim; (void)page_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_paged_attn_prefill(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc, void* out,
    int32_t total_tokens, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t page_size, float sm_scale, es_stream_t stream) {
    (void)q; (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)sealkv_fp16; (void)page_fp16_slot; (void)desc; (void)out;
    (void)total_tokens; (void)num_q_heads; (void)num_kv_heads;
    (void)head_dim; (void)page_size; (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_append_fp16(
    const void* k_new, const void* v_new, void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size,
    es_stream_t stream) {
    (void)k_new; (void)v_new; (void)sealkv_fp16;
    (void)page_fp16_slot; (void)desc;
    (void)num_kv_heads; (void)head_dim; (void)page_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_append_nvfp4(
    const void* k_new, const void* v_new, void* k_nvfp4,
    void* k_scales_e4m3, const void* k_mean_fp16, void* v_nvfp4,
    void* v_scales_e4m3, const EsGraphDesc* desc,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size,
    es_stream_t stream) {
    (void)k_new; (void)v_new; (void)k_nvfp4;
    (void)k_scales_e4m3; (void)k_mean_fp16; (void)v_nvfp4;
    (void)v_scales_e4m3; (void)desc;
    (void)num_kv_heads; (void)head_dim; (void)page_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_retro_attn_revise_f16(
    void* attn_out, const void* delta_out, const float* alpha_weights,
    int32_t rows, int32_t num_heads, int32_t head_dim, es_stream_t stream) {
    (void)attn_out; (void)delta_out; (void)alpha_weights;
    (void)rows; (void)num_heads; (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_compute_srh_head_scores_f32(
    const void* q, const void* k_sink, float* head_scores,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    es_stream_t stream) {
    (void)q; (void)k_sink; (void)head_scores;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_photon_chunk_compress_f16(
    const void* k_fine, const void* v_fine, void* k_coarse, void* v_coarse,
    int32_t num_chunks, int32_t chunk_size, int32_t num_kv_heads,
    int32_t head_dim, es_stream_t stream) {
    (void)k_fine; (void)v_fine; (void)k_coarse; (void)v_coarse;
    (void)num_chunks; (void)chunk_size; (void)num_kv_heads;
    (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_photon_hier_attn_decode_f16(
    const void* q, const void* k_fine, const void* v_fine,
    const void* k_coarse, const void* v_coarse, void* out,
    int32_t rows, int32_t fine_len, int32_t coarse_len,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    float sm_scale, es_stream_t stream) {
    (void)q; (void)k_fine; (void)v_fine; (void)k_coarse; (void)v_coarse;
    (void)out; (void)rows; (void)fine_len; (void)coarse_len;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_photon_compress_streams_f32(
    const float* streams_in, float* streams_out,
    int32_t rows_in, int32_t tail_keep, int32_t stride,
    int32_t hidden_dim, int32_t hc_mult, es_stream_t stream) {
    (void)streams_in; (void)streams_out;
    (void)rows_in; (void)tail_keep; (void)stride;
    (void)hidden_dim; (void)hc_mult; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_qk_norm_rope_kv_append_v3(
    void* q_f16, void* k_f16, const void* v_f16,
    const void* q_norm_w, const void* k_norm_w,
    const int32_t* d_positions, const int32_t* d_block_table,
    const int32_t* d_page_fp16_slot, int32_t max_blocks,
    void* k_nvfp4, void* k_scales, void* v_nvfp4, void* v_scales,
    void* k_fp16_ring, void* v_fp16_ring, void* k_mean_fp16,
    int32_t rows, int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, int32_t tail_pages, int32_t rotary_dim,
    float theta, float yarn_factor, float yarn_mscale, float orig_max,
    float eps, int32_t unit_offset,
    void* k_pooled_minmax, const int32_t* d_slots, int32_t qsa_max_blocks,
    es_stream_t stream) {
    (void)q_f16; (void)k_f16; (void)v_f16;
    (void)q_norm_w; (void)k_norm_w;
    (void)d_positions; (void)d_block_table; (void)d_page_fp16_slot; (void)max_blocks;
    (void)k_nvfp4; (void)k_scales; (void)v_nvfp4; (void)v_scales;
    (void)k_fp16_ring; (void)v_fp16_ring; (void)k_mean_fp16;
    (void)rows; (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)page_size; (void)tail_pages; (void)rotary_dim;
    (void)theta; (void)yarn_factor; (void)yarn_mscale; (void)orig_max;
    (void)eps; (void)unit_offset; (void)k_pooled_minmax; (void)d_slots; (void)qsa_max_blocks;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_paged_attn_wide_verify(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc, void* out,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    int32_t local_tail_pages, int32_t rows, es_stream_t stream) {
    (void)q; (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)sealkv_fp16;
    (void)page_fp16_slot; (void)desc; (void)out;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)page_size; (void)sm_scale; (void)d_topk_indices; (void)top_k;
    (void)local_tail_pages; (void)rows; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_paged_attn_wide_verify_gated(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc,
    const void* gate_buf, const void* o_suh, void* out_had,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    int32_t local_tail_pages, int32_t rows, es_stream_t stream) {
    (void)q; (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)sealkv_fp16;
    (void)page_fp16_slot; (void)desc;
    (void)gate_buf; (void)o_suh; (void)out_had;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)page_size; (void)sm_scale; (void)d_topk_indices; (void)top_k;
    (void)local_tail_pages; (void)rows; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_paged_attn_decode_mr_ex(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc, void* out,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    int32_t rows, int32_t prefer_shared_kv, es_stream_t stream) {
    (void)q; (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)sealkv_fp16;
    (void)page_fp16_slot; (void)desc; (void)out;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)page_size; (void)sm_scale; (void)d_topk_indices; (void)top_k;
    (void)rows; (void)prefer_shared_kv; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_paged_attn_decode_mr_gated(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc,
    const void* gate_buf, const void* o_suh, void* out_had,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    int32_t rows, int32_t prefer_shared_kv, es_stream_t stream) {
    (void)q; (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)sealkv_fp16;
    (void)page_fp16_slot; (void)desc;
    (void)gate_buf; (void)o_suh; (void)out_had;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)page_size; (void)sm_scale; (void)d_topk_indices; (void)top_k;
    (void)rows; (void)prefer_shared_kv; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_paged_attn_decode_mr(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc, void* out,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    int32_t rows, es_stream_t stream) {
    (void)q; (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)sealkv_fp16;
    (void)page_fp16_slot; (void)desc; (void)out;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)page_size; (void)sm_scale; (void)d_topk_indices; (void)top_k;
    (void)rows; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_flash_attn_prefill_flat_f16(
    const void* q_f16, const void* k_flat_f16, const void* v_flat_f16,
    void* out_f16, int32_t q_len, int32_t kv_len,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    float sm_scale, int32_t causal_offset, es_stream_t stream) {
    (void)q_f16; (void)k_flat_f16; (void)v_flat_f16; (void)out_f16;
    (void)q_len; (void)kv_len; (void)num_q_heads; (void)num_kv_heads;
    (void)head_dim; (void)sm_scale; (void)causal_offset; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_paged_attn_decode_gated_suh_had(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc,
    const void* gate_buf, const void* o_suh, void* out_had,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    es_stream_t stream) {
    (void)q; (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)sealkv_fp16; (void)page_fp16_slot; (void)desc;
    (void)gate_buf; (void)o_suh; (void)out_had; (void)num_q_heads; (void)num_kv_heads;
    (void)head_dim; (void)page_size; (void)sm_scale; (void)d_topk_indices; (void)top_k; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_sealkv_seal_page_kvarn(
    const void* sealkv_fp16, const int32_t* page_fp16_slot,
    void* k_nvfp4, void* k_scales_e4m3, void* k_mean_fp16, void* k_std_fp16,
    void* v_nvfp4, void* v_scales_e4m3,
    int32_t num_pages, int32_t page_size, int32_t num_kv_heads, int32_t head_dim,
    const int32_t* d_page_ids, es_stream_t stream) {
    (void)sealkv_fp16; (void)page_fp16_slot; (void)k_nvfp4; (void)k_scales_e4m3;
    (void)k_mean_fp16; (void)k_std_fp16; (void)v_nvfp4; (void)v_scales_e4m3;
    (void)num_pages; (void)page_size; (void)num_kv_heads; (void)head_dim;
    (void)d_page_ids; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_dequant_kv_layer_f16_kvarn(
    const void* k_nvfp4, const void* k_scales,
    const void* k_mean_fp16, const void* k_std_fp16,
    const void* v_nvfp4, const void* v_scales,
    const void* k_fp16_ring, const void* v_fp16_ring,
    const int32_t* d_block_table, const int32_t* d_page_fp16_slot,
    void* k_flat_f16, void* v_flat_f16,
    int32_t kv_len, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, int32_t tail_pages, es_stream_t stream) {
    (void)k_nvfp4; (void)k_scales; (void)k_mean_fp16; (void)k_std_fp16;
    (void)v_nvfp4; (void)v_scales; (void)k_fp16_ring; (void)v_fp16_ring;
    (void)d_block_table; (void)d_page_fp16_slot; (void)k_flat_f16; (void)v_flat_f16;
    (void)kv_len; (void)num_kv_heads; (void)head_dim; (void)page_size; (void)tail_pages; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_paged_attn_decode_tree(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc, void* out,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices,
    int32_t top_k, int32_t rows, const uint16_t* d_tree_mask, es_stream_t stream) {
    (void)q; (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)sealkv_fp16; (void)page_fp16_slot;
    (void)desc; (void)out; (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)page_size; (void)sm_scale; (void)d_topk_indices; (void)top_k; (void)rows;
    (void)d_tree_mask; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_compact_accepted_path(
    void* k_nvfp4, void* k_scales_e4m3, void* v_nvfp4, void* v_scales_e4m3,
    void* sealkv_fp16, const int32_t* page_fp16_slot, const int32_t* d_block_table,
    const int32_t* d_accept_path, int32_t base_kv, int32_t keep_n, int32_t kv_num_layers,
    int64_t layer_k_stride, int64_t layer_ks_stride, int64_t layer_v_stride,
    int64_t layer_vs_stride, int64_t layer_sk_stride, int32_t max_seq_pages,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size, es_stream_t stream) {
    (void)k_nvfp4; (void)k_scales_e4m3; (void)v_nvfp4; (void)v_scales_e4m3;
    (void)sealkv_fp16; (void)page_fp16_slot; (void)d_block_table; (void)d_accept_path;
    (void)base_kv; (void)keep_n; (void)kv_num_layers; (void)layer_k_stride;
    (void)layer_ks_stride; (void)layer_v_stride; (void)layer_vs_stride; (void)layer_sk_stride;
    (void)max_seq_pages; (void)num_kv_heads; (void)head_dim; (void)page_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_flash_attn_prefill_triangle_f16(
    const void* q_f16, const void* k_flat_f16, const void* v_flat_f16, void* out_f16,
    int32_t q_len, int32_t kv_len, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, float sm_scale, int32_t causal_offset,
    int32_t sink_tokens, int32_t window_tokens, int32_t last_full_tokens, es_stream_t stream) {
    (void)q_f16; (void)k_flat_f16; (void)v_flat_f16; (void)out_f16;
    (void)q_len; (void)kv_len; (void)num_q_heads; (void)num_kv_heads;
    (void)head_dim; (void)sm_scale; (void)causal_offset;
    (void)sink_tokens; (void)window_tokens; (void)last_full_tokens; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_flash_attn_prefill_scored_f16(
    const void* q_f16, const void* k_flat_f16, const void* v_flat_f16, void* out_f16,
    int32_t q_len, int32_t kv_len, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, float sm_scale, int32_t causal_offset,
    float* d_block_scores, es_stream_t stream) {
    (void)q_f16; (void)k_flat_f16; (void)v_flat_f16; (void)out_f16;
    (void)q_len; (void)kv_len; (void)num_q_heads; (void)num_kv_heads;
    (void)head_dim; (void)sm_scale; (void)causal_offset; (void)d_block_scores; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_append_nvfp4_indexed(
    const void* k_new, const void* v_new, void* k_nvfp4, void* k_scales_e4m3,
    const void* k_mean_fp16, void* v_nvfp4, void* v_scales_e4m3,
    const EsGraphDesc* desc, const int32_t* d_positions,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size, es_stream_t stream) {
    (void)k_new; (void)v_new; (void)k_nvfp4; (void)k_scales_e4m3;
    (void)k_mean_fp16; (void)v_nvfp4; (void)v_scales_e4m3; (void)desc;
    (void)d_positions; (void)num_kv_heads; (void)head_dim; (void)page_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_qsa_stage_and_pool_v2(
    const void* k_new, void* k_pooled_minmax, const int32_t* d_seqlens, const int32_t* d_slots,
    int32_t bsz, int32_t new_tokens, int32_t max_blocks,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size, es_stream_t stream) {
    (void)k_new; (void)k_pooled_minmax; (void)d_seqlens; (void)d_slots;
    (void)bsz; (void)new_tokens; (void)max_blocks; (void)num_kv_heads;
    (void)head_dim; (void)page_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_qsa_topk_v3(
    const void* q_f16, const void* k_minmax_f16, const int32_t* d_seqlens, const int32_t* d_slots,
    int32_t* d_topk_indices, int32_t bsz, int32_t max_blocks,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, int32_t topk_n, es_stream_t stream) {
    (void)q_f16; (void)k_minmax_f16; (void)d_seqlens; (void)d_slots;
    (void)d_topk_indices; (void)bsz; (void)max_blocks; (void)num_q_heads;
    (void)num_kv_heads; (void)head_dim; (void)page_size; (void)topk_n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_photon_tail_append_f16(
    const void* k_new, const void* v_new, void* k_fine_ring, void* v_fine_ring,
    const int32_t* d_positions, int32_t rows, int32_t tail_cap,
    int32_t num_kv_heads, int32_t head_dim, es_stream_t stream) {
    (void)k_new; (void)v_new; (void)k_fine_ring; (void)v_fine_ring;
    (void)d_positions; (void)rows; (void)tail_cap; (void)num_kv_heads;
    (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_photon_select_pages_f16(
    const void* q_f16, const void* k_coarse_f16, const int32_t* d_seqlens,
    int32_t* d_topk_pages, int32_t coarse_len, int32_t chunk_size, int32_t page_size,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t topk_pages, es_stream_t stream) {
    (void)q_f16; (void)k_coarse_f16; (void)d_seqlens; (void)d_topk_pages;
    (void)coarse_len; (void)chunk_size; (void)page_size; (void)num_q_heads;
    (void)num_kv_heads; (void)head_dim; (void)topk_pages; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_hydragen_shared_prefix_qsa_f16(
    const void* q_f16, const void* k_nvfp4, const void* k_scales, const void* k_mean,
    const void* v_nvfp4, const void* v_scales, const void* sealkv_fp16, const int32_t* page_fp16_slot,
    const int32_t* shared_page_ids, int n_shared_pages, int shared_len, int B, int num_q_heads,
    int num_kv_heads, int head_dim, int page_size, float scale, void* o_prefix_f16,
    float* lse_prefix_f32, es_stream_t stream) {
    (void)q_f16; (void)k_nvfp4; (void)k_scales; (void)k_mean; (void)v_nvfp4;
    (void)v_scales; (void)sealkv_fp16; (void)page_fp16_slot; (void)shared_page_ids;
    (void)n_shared_pages; (void)shared_len; (void)B; (void)num_q_heads; (void)num_kv_heads;
    (void)head_dim; (void)page_size; (void)scale; (void)o_prefix_f16; (void)lse_prefix_f32;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_hydragen_merge_prefix_suffix_f16(
    const void* o_pfx_f16, const float* lse_pfx, const void* o_sfx_f16, const float* lse_sfx,
    void* o_out_f16, int B, int num_q_heads, int head_dim, es_stream_t stream) {
    (void)o_pfx_f16; (void)lse_pfx; (void)o_sfx_f16; (void)lse_sfx;
    (void)o_out_f16; (void)B; (void)num_q_heads; (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_relaxkv_rerope_k_f16(
    const void* k_in_f16, void* k_out_f16, int num_tokens, int num_kv_heads,
    int head_dim, int rot_dim, int delta_pos, float rope_theta, float yarn_mscale,
    es_stream_t stream) {
    (void)k_in_f16; (void)k_out_f16; (void)num_tokens; (void)num_kv_heads;
    (void)head_dim; (void)rot_dim; (void)delta_pos; (void)rope_theta;
    (void)yarn_mscale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_specache_pack_k_2bit(
    const void* k_page_mean_f16, uint8_t* out_codes_2bit, void* out_scale_zero_f16,
    int num_pages, int num_kv_heads, int head_dim, es_stream_t stream) {
    (void)k_page_mean_f16; (void)out_codes_2bit; (void)out_scale_zero_f16;
    (void)num_pages; (void)num_kv_heads; (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_specache_score_pages_2bit(
    const void* q_f16, const uint8_t* codes_2bit, const void* scale_zero_f16,
    float* out_scores_f32, int num_pages, int num_q_heads, int num_kv_heads,
    int head_dim, es_stream_t stream) {
    (void)q_f16; (void)codes_2bit; (void)scale_zero_f16; (void)out_scores_f32;
    (void)num_pages; (void)num_q_heads; (void)num_kv_heads; (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_pillar_accumulate_scores_f16(
    const float* verify_page_scores, float* ema_page_scores, int num_pages,
    float ema_decay, es_stream_t stream) {
    (void)verify_page_scores; (void)ema_page_scores; (void)num_pages;
    (void)ema_decay; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_pillar_select_topk_pages(
    const float* ema_page_scores, int32_t* out_page_indices, int num_pages,
    int top_k, int sink_pages, int recent_pages, es_stream_t stream) {
    (void)ema_page_scores; (void)out_page_indices; (void)num_pages;
    (void)top_k; (void)sink_pages; (void)recent_pages; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

void es_set_sealkv_max_splits(int32_t max_splits) {
    (void)max_splits;
}

es_status_t es_async_attn_shift_prefill_f16(
    const void* in_f16, void* out_f16, int32_t rows, int32_t hidden_dim,
    int32_t shift_n, es_stream_t stream) {
    (void)in_f16; (void)out_f16; (void)rows; (void)hidden_dim;
    (void)shift_n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_qsa_indexer_compress_4tok_f16(
    void* dst_blocks_f16, const void* src_keys_f16,
    int num_tokens, int n_heads, int head_dim, int compress_ratio,
    es_stream_t stream) {
    (void)dst_blocks_f16; (void)src_keys_f16;
    (void)num_tokens; (void)n_heads; (void)head_dim; (void)compress_ratio;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_qsa_indexer_score_topk_f16(
    int* out_block_ids, float* out_scores, int* hot_page_recency,
    const void* q_idx_f16, const void* k_blocks_f16, const void* head_weights_f16,
    int num_blocks, int n_heads, int head_dim, int top_k,
    int page_blocks, int token_pos, es_stream_t stream) {
    (void)out_block_ids; (void)out_scores; (void)hot_page_recency;
    (void)q_idx_f16; (void)k_blocks_f16; (void)head_weights_f16;
    (void)num_blocks; (void)n_heads; (void)head_dim; (void)top_k;
    (void)page_blocks; (void)token_pos; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_qsa_fused_prepare_ring_f16(
    const void* q_in_f16, const void* k_in_f16,
    const void* q_norm_w_f16, const void* k_norm_w_f16,
    const float* cos_table, const float* sin_table,
    void* q_out_f16, uint8_t* k_out_fp8, float* k_out_scales,
    void* raw_k_ring_f16, uint8_t* k_blocks_fp8, float* k_block_scales,
    int n_tok, int n_heads, int head_dim, int start_pos, float eps,
    es_stream_t stream) {
    (void)q_in_f16; (void)k_in_f16; (void)q_norm_w_f16; (void)k_norm_w_f16;
    (void)cos_table; (void)sin_table; (void)q_out_f16;
    (void)k_out_fp8; (void)k_out_scales; (void)raw_k_ring_f16;
    (void)k_blocks_fp8; (void)k_block_scales;
    (void)n_tok; (void)n_heads; (void)head_dim; (void)start_pos; (void)eps;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_qsa_ring_read_slot_f16(
    const void* raw_k_ring_f16, void* out_k_f16,
    int pos, int n_heads, int head_dim, es_stream_t stream) {
    (void)raw_k_ring_f16; (void)out_k_f16;
    (void)pos; (void)n_heads; (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_qsa_indexer_bm32_fp8_topk(
    const void* q_idx_f16, const uint8_t* k_blk_fp8, const float* k_blk_scales,
    const void* head_weights_f16, int32_t* out_block_ids, float* out_scores,
    float* scratch_scores, void* scratch_meta, size_t scratch_meta_bytes,
    int num_blocks, int n_heads, int head_dim, int top_k, es_stream_t stream) {
    (void)q_idx_f16; (void)k_blk_fp8; (void)k_blk_scales; (void)head_weights_f16;
    (void)out_block_ids; (void)out_scores; (void)scratch_scores;
    (void)scratch_meta; (void)scratch_meta_bytes;
    (void)num_blocks; (void)n_heads; (void)head_dim; (void)top_k; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_qsa_sparse_verify_splitk_f16(
    const void* q_f16, const void* k_cache_f16, const void* v_cache_f16,
    const int32_t* sel_blocks, void* out_f16,
    float* scratch_partial_o, float* scratch_partial_lse,
    int M, int n_heads, int n_kv_heads, int head_dim,
    int top_k, int block_tokens, int num_splits, float sm_scale,
    es_stream_t stream) {
    (void)q_f16; (void)k_cache_f16; (void)v_cache_f16; (void)sel_blocks; (void)out_f16;
    (void)scratch_partial_o; (void)scratch_partial_lse;
    (void)M; (void)n_heads; (void)n_kv_heads; (void)head_dim;
    (void)top_k; (void)block_tokens; (void)num_splits; (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_sku_tuning_plan(
    int32_t sm_major, int32_t sm_minor, int32_t sm_count,
    int32_t seq_len, int32_t head_dim, es_kv_sku_tuning_plan_t* out_plan) {
    (void)sm_minor;
    if (!out_plan || sm_major <= 0 || sm_count <= 0 || seq_len <= 0 || head_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    int32_t waves = sm_count * 4;
    out_plan->decode_wave_target = (waves > 192) ? waves : 192;
    out_plan->l2_arena_mib = (sm_major >= 12) ? ((sm_count >= 180) ? 32 : 24) : 16;
    out_plan->prompt_rows = (seq_len >= 4096) ? 128 : ((seq_len >= 512) ? 64 : 32);
    out_plan->swa_4warp_smem_bytes = 35584;
    out_plan->num_graph_buckets = 6;
    out_plan->graph_buckets[0] = 1;
    out_plan->graph_buckets[1] = 2;
    out_plan->graph_buckets[2] = 4;
    out_plan->graph_buckets[3] = 8;
    out_plan->graph_buckets[4] = 16;
    out_plan->graph_buckets[5] = 32;
    for (int i = 6; i < 10; ++i) out_plan->graph_buckets[i] = 0;
    return ES_OK;
}

es_status_t es_kv_swa_4warp_decode_f16(
    const void* q_f16, const void* k_cache_f16, const void* v_cache_f16, void* out_f16,
    int B, int n_heads, int n_kv_heads, int head_dim, int max_seq, int seq_len,
    int window_size, float sm_scale, es_stream_t stream) {
    (void)q_f16; (void)k_cache_f16; (void)v_cache_f16; (void)out_f16;
    (void)B; (void)n_heads; (void)n_kv_heads; (void)head_dim; (void)max_seq;
    (void)seq_len; (void)window_size; (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_pthfa_int8_attn_f16(
    const void* q_f16, const int8_t* k_i8, const float* k_scale,
    const int8_t* v_i8, const float* v_scale, void* out_f16,
    int B, int seq_q, int seq_k, int n_heads, int n_kv_heads, int head_dim,
    int causal, int q_pos_offset, float sm_scale, es_stream_t stream) {
    (void)q_f16; (void)k_i8; (void)k_scale; (void)v_i8; (void)v_scale; (void)out_f16;
    (void)B; (void)seq_q; (void)seq_k; (void)n_heads; (void)n_kv_heads; (void)head_dim;
    (void)causal; (void)q_pos_offset; (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_swa_4warp_splitkv_f16(
    const void* q_f16, const void* k_cache_f16, const void* v_cache_f16, void* out_f16,
    float* scratch_partial_o, float* scratch_partial_lse,
    int B, int n_heads, int n_kv_heads, int head_dim, int max_seq, int seq_len,
    int window_size, int mode, int max_splits, float sm_scale, es_stream_t stream) {
    (void)q_f16; (void)k_cache_f16; (void)v_cache_f16; (void)out_f16;
    (void)scratch_partial_o; (void)scratch_partial_lse;
    (void)B; (void)n_heads; (void)n_kv_heads; (void)head_dim; (void)max_seq; (void)seq_len;
    (void)window_size; (void)mode; (void)max_splits; (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_sealkv_cptc10_encode_f16(
    const void* src_f16, uint8_t* out_codes, void* out_meta_f16,
    int32_t num_vecs, int32_t head_dim, es_stream_t stream) {
    (void)src_f16; (void)out_codes; (void)out_meta_f16;
    (void)num_vecs; (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_sealkv_cptc10_decode_attn_f16(
    const void* q_f16, const void* sink_k_f16, const void* sink_v_f16,
    const uint8_t* sealed_k_codes, const void* sealed_k_meta_f16,
    const uint8_t* sealed_v_codes, const void* sealed_v_meta_f16,
    const void* ring_k_f16, const void* ring_v_f16, void* out_f16,
    int32_t seq_len, int32_t sink_len, int32_t sealed_tokens,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    float sm_scale, es_stream_t stream) {
    (void)q_f16; (void)sink_k_f16; (void)sink_v_f16;
    (void)sealed_k_codes; (void)sealed_k_meta_f16;
    (void)sealed_v_codes; (void)sealed_v_meta_f16;
    (void)ring_k_f16; (void)ring_v_f16; (void)out_f16;
    (void)seq_len; (void)sink_len; (void)sealed_tokens;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_gqa_splitkv_verify_f16(
    const void* q, const void* k_prefix, const void* v_prefix,
    const void* k_verify, const void* v_verify, const uint64_t* d_tree_mask,
    float* d_split_out, float* d_split_lse, void* out, float* out_lse,
    int32_t bsz, int32_t verify_len, int32_t prefix_len,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t num_prefix_splits, float sm_scale, es_stream_t stream) {
    (void)q; (void)k_prefix; (void)v_prefix; (void)k_verify; (void)v_verify;
    (void)d_tree_mask; (void)d_split_out; (void)d_split_lse; (void)out; (void)out_lse;
    (void)bsz; (void)verify_len; (void)prefix_len;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)num_prefix_splits; (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_photon_lse_compress_f16(
    const void* k_fine, const void* v_fine, const void* q_probe,
    void* k_coarse, void* v_coarse, float* log_m_eff_out,
    int32_t num_chunks, int32_t chunk_size, int32_t num_kv_heads, int32_t head_dim,
    float sm_scale, es_stream_t stream) {
    (void)k_fine; (void)v_fine; (void)q_probe; (void)k_coarse; (void)v_coarse;
    (void)log_m_eff_out; (void)num_chunks; (void)chunk_size; (void)num_kv_heads;
    (void)head_dim; (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_photon_lse_hier_attn_f16(
    const void* q, const void* k_fine, const void* v_fine,
    const void* k_coarse, const void* v_coarse, const float* coarse_log_m_eff,
    void* out, float* lse_out, int32_t rows, int32_t fine_len, int32_t coarse_len,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    float sm_scale, es_stream_t stream) {
    (void)q; (void)k_fine; (void)v_fine; (void)k_coarse; (void)v_coarse;
    (void)coarse_log_m_eff; (void)out; (void)lse_out; (void)rows; (void)fine_len;
    (void)coarse_len; (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_photon_inclusion_exclusion_sub_f16(
    const void* q, void* o_total_io, float* lse_total_io,
    const void* k_coarse_sub, const void* v_coarse_sub, const float* log_m_eff_sub,
    const void* k_fine_add, const void* v_fine_add,
    int32_t rows, int32_t num_promoted, int32_t num_fine_add,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    float sm_scale, es_stream_t stream) {
    (void)q; (void)o_total_io; (void)lse_total_io;
    (void)k_coarse_sub; (void)v_coarse_sub; (void)log_m_eff_sub;
    (void)k_fine_add; (void)v_fine_add; (void)rows; (void)num_promoted;
    (void)num_fine_add; (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_qsa_subblock8_pool_f16(
    const void* k_in_f16, void* k_rope_out_f16, void* k_sub_f16_out, void* k_sub_fp8_out,
    const int32_t* pos_dev, int32_t pos_is_per_token, int32_t num_tokens,
    int32_t num_kv_heads, int32_t head_dim, int32_t rotary_dim,
    float rope_base_theta, es_stream_t stream) {
    (void)k_in_f16; (void)k_rope_out_f16; (void)k_sub_f16_out; (void)k_sub_fp8_out;
    (void)pos_dev; (void)pos_is_per_token; (void)num_tokens; (void)num_kv_heads;
    (void)head_dim; (void)rotary_dim; (void)rope_base_theta; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_qsa_subblock8_max_score_topk_f16(
    const void* q_f16, const void* k_sub_in, const int32_t* d_num_pages,
    float* page_scores_out, int32_t* topk_pages_out, int32_t* selected_k_out,
    int32_t bsz, int32_t max_pages, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t k_is_fp8, float sm_scale, float mass_thresh,
    int32_t min_k, int32_t max_k, int32_t sink_pages, int32_t recent_pages,
    es_stream_t stream) {
    (void)q_f16; (void)k_sub_in; (void)d_num_pages; (void)page_scores_out;
    (void)topk_pages_out; (void)selected_k_out; (void)bsz; (void)max_pages;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim; (void)k_is_fp8;
    (void)sm_scale; (void)mass_thresh; (void)min_k; (void)max_k;
    (void)sink_pages; (void)recent_pages; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gpu_sort_verify_trie_u32(
    const uint32_t* d_root_tokens, const uint32_t* d_candidates,
    uint32_t* d_out_tokens, int32_t* d_out_parents, uint64_t* d_out_mask,
    int32_t* d_out_valid_count, int32_t batch_size, int32_t num_cands,
    int32_t depth_k, int32_t tree_width, es_stream_t stream) {
    (void)d_root_tokens; (void)d_candidates; (void)d_out_tokens;
    (void)d_out_parents; (void)d_out_mask; (void)d_out_valid_count;
    (void)batch_size; (void)num_cands; (void)depth_k; (void)tree_width;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_fa2_bias_ssmax_f16(
    const void* q, const void* k, const void* v, const float* key_bias,
    const float* ssmax_sigma, const int32_t* d_orig_pos, const int32_t* d_kept_pos,
    void* out, int32_t bsz, int32_t seqlen_q, int32_t seqlen_k,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    float sm_scale, int32_t causal, int32_t ssmax_enabled, es_stream_t stream) {
    (void)q; (void)k; (void)v; (void)key_bias; (void)ssmax_sigma;
    (void)d_orig_pos; (void)d_kept_pos; (void)out; (void)bsz;
    (void)seqlen_q; (void)seqlen_k; (void)num_q_heads; (void)num_kv_heads;
    (void)head_dim; (void)sm_scale; (void)causal; (void)ssmax_enabled;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_cumulant_hull_attn_f16(
    const void* q, const void* k_raw, const void* v_raw,
    const void* k_bg_mean, const void* v_bg_mean, const float* k_bg_var,
    const float* bg_n_eff, const uint8_t* bg_excluded, const void* k_bg_peak,
    const void* v_bg_peak, const void* k_rel, const void* k_dc_mean,
    const float* psi_cos, const float* psi_sin, const float* center_cos,
    const float* center_sin, void* out, float* d_page_scores,
    int32_t bsz, int32_t n_raw, int32_t n_bg, int32_t num_q_heads,
    int32_t num_kv_heads, int32_t head_dim, float sm_scale,
    float tau_bg, float c_max, es_stream_t stream) {
    (void)q; (void)k_raw; (void)v_raw; (void)k_bg_mean; (void)v_bg_mean;
    (void)k_bg_var; (void)bg_n_eff; (void)bg_excluded; (void)k_bg_peak;
    (void)v_bg_peak; (void)k_rel; (void)k_dc_mean; (void)psi_cos; (void)psi_sin;
    (void)center_cos; (void)center_sin; (void)out; (void)d_page_scores;
    (void)bsz; (void)n_raw; (void)n_bg; (void)num_q_heads; (void)num_kv_heads;
    (void)head_dim; (void)sm_scale; (void)tau_bg; (void)c_max; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_attn_log2_cond_rescale_f16(
    const void* q, const void* k, const void* v, void* out,
    uint64_t* d_rescale_cnt, uint64_t* d_tile_cnt, int32_t bsz, int32_t q_len,
    int32_t kv_len, int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    float sm_scale, float fp8_v_scale, int32_t causal, int32_t q_offset,
    es_stream_t stream) {
    (void)q; (void)k; (void)v; (void)out; (void)d_rescale_cnt; (void)d_tile_cnt;
    (void)bsz; (void)q_len; (void)kv_len; (void)num_q_heads; (void)num_kv_heads;
    (void)head_dim; (void)sm_scale; (void)fp8_v_scale; (void)causal;
    (void)q_offset; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_attn_splitd_m4n2_f16(
    const void* q, const void* k, const void* v, void* out, int32_t bsz,
    int32_t q_len, int32_t kv_len, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, float sm_scale, int32_t causal, int32_t q_offset,
    es_stream_t stream) {
    (void)q; (void)k; (void)v; (void)out; (void)bsz; (void)q_len; (void)kv_len;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim; (void)sm_scale;
    (void)causal; (void)q_offset; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_cauchy_schwarz_build_err_f16(
    const void* keys_exact, const int8_t* keys_q8, const float* row_scales,
    float* out_err_pad, int32_t num_rows, int32_t dim, es_stream_t stream) {
    (void)keys_exact; (void)keys_q8; (void)row_scales; (void)out_err_pad;
    (void)num_rows; (void)dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_cauchy_schwarz_cert_topk_f16(
    const void* queries, const int8_t* keys_q8, const float* row_scales,
    const float* err_pad, const void* keys_exact, int32_t* out_indices,
    float* out_scores, int32_t* out_refined_cnt, int32_t num_queries,
    int32_t num_rows, int32_t dim, int32_t top_k,
    int32_t disable_cert_refinement, es_stream_t stream) {
    (void)queries; (void)keys_q8; (void)row_scales; (void)err_pad;
    (void)keys_exact; (void)out_indices; (void)out_scores;
    (void)out_refined_cnt; (void)num_queries; (void)num_rows; (void)dim;
    (void)top_k; (void)disable_cert_refinement; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_longrope_freq_switch_guard_f16(
    const void* x, void* out, const int32_t* positions,
    const float* short_factors, const float* long_factors,
    int32_t* d_active_regime, int32_t* d_mismatch_flag, int32_t num_tokens,
    int32_t num_heads, int32_t head_dim, int32_t rotary_dim, float base_theta,
    int32_t original_max_pos, int32_t total_seq_len, int32_t cached_regime_id,
    int32_t lock_long_regime, es_stream_t stream) {
    (void)x; (void)out; (void)positions; (void)short_factors; (void)long_factors;
    (void)d_active_regime; (void)d_mismatch_flag; (void)num_tokens;
    (void)num_heads; (void)head_dim; (void)rotary_dim; (void)base_theta;
    (void)original_max_pos; (void)total_seq_len; (void)cached_regime_id;
    (void)lock_long_regime; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_wht_reg_shuffle_pow2_f16(
    const void* x_in, void* x_out, const float* mean_in, float* mean_out,
    int32_t num_rows, int32_t mean_rows, int32_t d_orig, int32_t d_pad,
    es_stream_t stream) {
    (void)x_in; (void)x_out; (void)mean_in; (void)mean_out; (void)num_rows;
    (void)mean_rows; (void)d_orig; (void)d_pad; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_attn_hybrid_sink_fp16_tail_q_f16(
    const void* q, const void* k_early, const void* v_early,
    const void* k_tail_q, const void* v_tail_q, const void* k_tail_scales,
    const void* v_tail_scales, void* out, float* out_lse, int32_t bsz,
    int32_t q_len, int32_t kv_len, int32_t n_early, int32_t num_q_heads,
    int32_t num_kv_heads, int32_t head_dim, float sm_scale, int32_t causal,
    int32_t q_offset, int32_t tail_mode, es_stream_t stream) {
    (void)q; (void)k_early; (void)v_early; (void)k_tail_q; (void)v_tail_q;
    (void)k_tail_scales; (void)v_tail_scales; (void)out; (void)out_lse;
    (void)bsz; (void)q_len; (void)kv_len; (void)n_early; (void)num_q_heads;
    (void)num_kv_heads; (void)head_dim; (void)sm_scale; (void)causal;
    (void)q_offset; (void)tail_mode; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_attn_hybrid_sink_fp16_tail_q_masked_f16(
    const void* q, const void* k_early, const void* v_early,
    const void* k_tail_q, const void* v_tail_q, const void* k_tail_scales,
    const void* v_tail_scales, void* out, float* out_lse, int32_t bsz,
    int32_t q_len, int32_t kv_len, int32_t n_early, int32_t num_q_heads,
    int32_t num_kv_heads, int32_t head_dim, float sm_scale, int32_t causal,
    int32_t q_offset, int32_t tail_mode, const uint8_t* is_streaming_head,
    int32_t sink_len, int32_t window_len, es_stream_t stream) {
    (void)q; (void)k_early; (void)v_early; (void)k_tail_q; (void)v_tail_q;
    (void)k_tail_scales; (void)v_tail_scales; (void)out; (void)out_lse;
    (void)bsz; (void)q_len; (void)kv_len; (void)n_early; (void)num_q_heads;
    (void)num_kv_heads; (void)head_dim; (void)sm_scale; (void)causal;
    (void)q_offset; (void)tail_mode; (void)is_streaming_head;
    (void)sink_len; (void)window_len; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_kdtree_dual_bound_prune_f32(
    const float* node_centroids, const double* node_radii,
    const float* node_aabb_min, const float* node_aabb_max,
    const int32_t* node_left, const int32_t* node_right,
    const int32_t* node_leaf_offset, const int32_t* node_leaf_count,
    const int32_t* leaf_row_ids, const float* keys, const float* queries,
    int32_t* out_topk_ids, float* out_topk_scores, int32_t* out_decoded_rows,
    int32_t* out_pruned_nodes, int32_t num_queries, int32_t num_keys,
    int32_t num_nodes, int32_t dim, int32_t top_k, es_stream_t stream) {
    (void)node_centroids; (void)node_radii; (void)node_aabb_min;
    (void)node_aabb_max; (void)node_left; (void)node_right;
    (void)node_leaf_offset; (void)node_leaf_count; (void)leaf_row_ids;
    (void)keys; (void)queries; (void)out_topk_ids; (void)out_topk_scores;
    (void)out_decoded_rows; (void)out_pruned_nodes; (void)num_queries;
    (void)num_keys; (void)num_nodes; (void)dim; (void)top_k; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_affine8_lut32_score_f32(
    const uint8_t* codes, const float* scales, const float* precomputed_m,
    const float* queries, float* out_scores, int32_t num_queries,
    int32_t num_keys, int32_t dim, es_stream_t stream) {
    (void)codes; (void)scales; (void)precomputed_m; (void)queries;
    (void)out_scores; (void)num_queries; (void)num_keys; (void)dim;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_nvfp4_paged_prefill_gqa_tc(
    const void* q, const void* k_nvfp4, const void* k_scales, const void* k_mean,
    const void* v_nvfp4, const void* v_scales, const void* page_fp16_buf,
    const int32_t* page_fp16_slot, const int32_t* block_table, void* out,
    int32_t rows, int32_t start_pos, int32_t kv_len, int32_t max_seq_pages,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim, int32_t page_size,
    float sm_scale, const int32_t* topk_indices, int32_t topk_k, es_stream_t stream) {
    (void)q; (void)k_nvfp4; (void)k_scales; (void)k_mean; (void)v_nvfp4; (void)v_scales;
    (void)page_fp16_buf; (void)page_fp16_slot; (void)block_table; (void)out;
    (void)rows; (void)start_pos; (void)kv_len; (void)max_seq_pages;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim; (void)page_size;
    (void)sm_scale; (void)topk_indices; (void)topk_k; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_aqua_kv_anchor_4bit_dequant_f16(
    const uint8_t* codes,
    const float* scales,
    const float* mins,
    void* out_y_f16,
    int32_t num_tokens,
    int32_t dim,
    int32_t group_size,
    es_stream_t stream) {
    (void)codes; (void)scales; (void)mins; (void)out_y_f16; (void)num_tokens;
    (void)dim; (void)group_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_aqua_kv_anchor_4bit_quant_f16(
    const void* y_f16,
    uint8_t* out_codes,
    float* out_scales,
    float* out_mins,
    int32_t num_tokens,
    int32_t dim,
    int32_t group_size,
    es_stream_t stream) {
    (void)y_f16; (void)out_codes; (void)out_scales; (void)out_mins;
    (void)num_tokens; (void)dim; (void)group_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_aqua_kv_dequant_reconstruct_f16(
    const uint8_t* codes,
    const float* scales,
    const void* y_pred_f16,
    void* out_rec_f16,
    int32_t num_tokens,
    int32_t dim,
    int32_t group_size,
    int32_t use_lloyd_max,
    es_stream_t stream) {
    (void)codes; (void)scales; (void)y_pred_f16; (void)out_rec_f16;
    (void)num_tokens; (void)dim; (void)group_size; (void)use_lloyd_max;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_aqua_kv_fused_predict_dequant_f16(
    const void* x_prev_f16,
    const void* weight_f16,
    const void* bias_f16,
    const uint8_t* codes,
    const float* scales,
    const float* mins,
    void* out_rec_f16,
    int32_t num_tokens,
    int32_t d_in,
    int32_t d_out,
    int32_t group_size,
    int32_t mode,
    es_stream_t stream) {
    (void)x_prev_f16; (void)weight_f16; (void)bias_f16; (void)codes;
    (void)scales; (void)mins; (void)out_rec_f16; (void)num_tokens; (void)d_in;
    (void)d_out; (void)group_size; (void)mode; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_aqua_kv_predict_f16(
    const void* x_a_f16,
    const void* x_b_f16,
    const void* weight_f16,
    const void* bias_f16,
    void* out_f16,
    int32_t num_tokens,
    int32_t d_in_a,
    int32_t d_in_b,
    int32_t d_out,
    es_stream_t stream) {
    (void)x_a_f16; (void)x_b_f16; (void)weight_f16; (void)bias_f16;
    (void)out_f16; (void)num_tokens; (void)d_in_a; (void)d_in_b; (void)d_out;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_aqua_kv_quant_residual_2bit(
    const void* y_f16,
    const void* y_pred_f16,
    uint8_t* out_codes,
    float* out_scales,
    void* out_rec_f16,
    int32_t num_tokens,
    int32_t dim,
    int32_t group_size,
    int32_t use_lloyd_max,
    es_stream_t stream) {
    (void)y_f16; (void)y_pred_f16; (void)out_codes; (void)out_scales;
    (void)out_rec_f16; (void)num_tokens; (void)dim; (void)group_size;
    (void)use_lloyd_max; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_qsa_repool_nvfp4_f16(
    const void* k_nvfp4,
    const void* k_scales_e4m3,
    const void* k_mean_fp16,
    const void* sealkv_fp16,
    const int32_t* page_fp16_slot,
    const int32_t* d_block_table,
    void* k_pooled_minmax,
    int32_t slot,
    int32_t seq_len,
    int32_t max_blocks,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    es_stream_t stream) {
    (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16; (void)sealkv_fp16;
    (void)page_fp16_slot; (void)d_block_table; (void)k_pooled_minmax;
    (void)slot; (void)seq_len; (void)max_blocks; (void)num_kv_heads;
    (void)head_dim; (void)page_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_sgf_rerope_slots_f16(
    void* k_f16,
    const float* d_delta_pos,
    int32_t n_slots,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t rot_dim,
    float rope_theta,
    float yarn_factor,
    es_stream_t stream) {
    (void)k_f16; (void)d_delta_pos; (void)n_slots; (void)n_kv_heads;
    (void)head_dim; (void)rot_dim; (void)rope_theta; (void)yarn_factor;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_hot_cache_step_u32(
    uint32_t* hot_tags, uint32_t* dirty_bm, uint32_t* promote_bm,
    int32_t* promote_count, int32_t* promote_slots, uint32_t* promote_blocks,
    const uint32_t* src_rows_u4, uint32_t* dst_host_rows_u4,
    int32_t* out_slots, int32_t* out_promoted, const uint32_t* req_blocks,
    int32_t n_reqs, int32_t num_sets, int32_t pin_blocks,
    int32_t dirty_bm_words, int32_t promote_bm_words, int32_t max_q,
    uint32_t vec4_per_row, uint32_t admit_mode, es_stream_t stream) {
    (void)hot_tags; (void)dirty_bm; (void)promote_bm; (void)promote_count;
    (void)promote_slots; (void)promote_blocks; (void)src_rows_u4; (void)dst_host_rows_u4;
    (void)out_slots; (void)out_promoted; (void)req_blocks; (void)n_reqs;
    (void)num_sets; (void)pin_blocks; (void)dirty_bm_words; (void)promote_bm_words;
    (void)max_q; (void)vec4_per_row; (void)admit_mode; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_nvfp4_pack_row128(
    const float* src_f32, void* dst_packed, float* dst_decoded_f32,
    int32_t n_rows, int32_t scaled_mode, es_stream_t stream) {
    (void)src_f32; (void)dst_packed; (void)dst_decoded_f32;
    (void)n_rows; (void)scaled_mode; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_spec_splitk_attn_128(
    const float* q_f32, const float* k_f32, const float* v_f32,
    float* out_f32, int32_t* out_v_skipped, int32_t n_blocks,
    int32_t block_tokens, int32_t k_splits, float sm_scale,
    int32_t enable_v_skip, es_stream_t stream) {
    (void)q_f32; (void)k_f32; (void)v_f32; (void)out_f32; (void)out_v_skipped;
    (void)n_blocks; (void)block_tokens; (void)k_splits; (void)sm_scale;
    (void)enable_v_skip; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_flash_decode_6tier_f32(
    const float* q_f32, const float* k_f32, const float* v_f32,
    float* out_f32, int32_t seq_len, int32_t head_dim, int32_t num_tiers,
    float sm_scale, es_stream_t stream) {
    (void)q_f32; (void)k_f32; (void)v_f32; (void)out_f32;
    (void)seq_len; (void)head_dim; (void)num_tiers; (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_wavefront_mask_f32(
    const float* seed_key_f32, const float* block_keys_f32,
    uint8_t* out_mask, int32_t num_blocks, int32_t key_dim,
    float coh_tau, es_stream_t stream) {
    (void)seed_key_f32; (void)block_keys_f32; (void)out_mask;
    (void)num_blocks; (void)key_dim; (void)coh_tau; (void)stream;
    return ES_ERR_UNSUPPORTED;
}
