#include "es_kernels/gdn.h"
#include "es_kernels/gemv.h"
#include "es_kernels/kv_cache.h"

/* CPU-only link stubs for ORIN_EMBED_ONLY builds (synthesized KV, GDN, GEMV, MoE, TP/ops). */

size_t es_kv_compact_prerope_scratch_bytes(
    int32_t num_heads, int32_t seq_len, int32_t head_dim) {
    (void)num_heads; (void)seq_len; (void)head_dim;
    return 0;
}

es_status_t es_kv_compact_prerope_f32(
    const float* k_in, const float* v_in, const int32_t* pos_in,
    float* k_out, float* v_out, float* attn_bias_out, int32_t* out_pos,
    void* scratch, size_t scratch_bytes, int32_t num_heads, int32_t seq_len,
    int32_t target_len, int32_t head_dim, float rope_theta, float bias_alpha,
    float bias_max, float sharpen_gamma, es_stream_t stream) {
    (void)k_in; (void)v_in; (void)pos_in; (void)k_out; (void)v_out;
    (void)attn_bias_out; (void)out_pos; (void)scratch; (void)scratch_bytes;
    (void)num_heads; (void)seq_len; (void)target_len; (void)head_dim;
    (void)rope_theta; (void)bias_alpha; (void)bias_max; (void)sharpen_gamma;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_shift_rope_f32(
    float* k_inout, int32_t num_heads, int32_t seq_len, int32_t head_dim,
    int32_t delta_pos, float rope_theta, es_stream_t stream) {
    (void)k_inout; (void)num_heads; (void)seq_len; (void)head_dim;
    (void)delta_pos; (void)rope_theta; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_trellis_encode_i8(
    const float* x_in, int8_t* codes_out, float* scales_out,
    int32_t num_rows, int32_t dim, es_stream_t stream) {
    (void)x_in; (void)codes_out; (void)scales_out;
    (void)num_rows; (void)dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_trellis_decode_f32(
    const int8_t* codes_in, const float* scales_in, float* x_out,
    int32_t num_rows, int32_t dim, es_stream_t stream) {
    (void)codes_in; (void)scales_in; (void)x_out;
    (void)num_rows; (void)dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

size_t es_kv_varbal_quant_scratch_bytes(
    int32_t num_heads, int32_t seq_len, int32_t head_dim) {
    (void)num_heads; (void)seq_len; (void)head_dim;
    return 0;
}

es_status_t es_kv_varbal_quant_k4v2(
    const float* k_in, const float* v_in, uint8_t* k4_out, float* k_scale_out,
    float* k_zp_out, uint8_t* v2_out, float* v_scale_out, float* v_zp_out,
    float* col_scale_out, void* scratch, size_t scratch_bytes,
    int32_t num_heads, int32_t seq_len, int32_t head_dim, es_stream_t stream) {
    (void)k_in; (void)v_in; (void)k4_out; (void)k_scale_out; (void)k_zp_out;
    (void)v2_out; (void)v_scale_out; (void)v_zp_out; (void)col_scale_out;
    (void)scratch; (void)scratch_bytes; (void)num_heads; (void)seq_len;
    (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_varbal_decode_indirect_f32(
    const float* q_in, const uint8_t* k4_pool, const float* k_scale_pool,
    const float* k_zp_pool, const uint8_t* v2_pool, const float* v_scale_pool,
    const float* v_zp_pool, const float* col_scale_pool,
    const int32_t* req_row_ptr, const int32_t* seq_len_ptr, float* out,
    int32_t num_queries, int32_t num_reqs, int32_t num_heads,
    int32_t max_seq_len, int32_t head_dim, float sm_scale, es_stream_t stream) {
    (void)q_in; (void)k4_pool; (void)k_scale_pool; (void)k_zp_pool;
    (void)v2_pool; (void)v_scale_pool; (void)v_zp_pool; (void)col_scale_pool;
    (void)req_row_ptr; (void)seq_len_ptr; (void)out; (void)num_queries;
    (void)num_reqs; (void)num_heads; (void)max_seq_len; (void)head_dim;
    (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_write_vt_nibble_paired(
    const float* v_in, const float* v_scale, const float* v_zp, uint8_t* vt_out,
    int32_t num_heads, int32_t head_dim, int32_t max_seq_len,
    int32_t start_pos, int32_t num_tokens, es_stream_t stream) {
    (void)v_in; (void)v_scale; (void)v_zp; (void)vt_out; (void)num_heads;
    (void)head_dim; (void)max_seq_len; (void)start_pos; (void)num_tokens;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_prepare_wy_wu_smem_f32(
    const float* k, const float* v, const float* beta, const float* g_cumsum,
    float* w_out, float* u_out, int32_t bsz, int32_t num_heads, int32_t seqlen,
    int32_t k_dim, int32_t v_dim, int32_t chunk_size, es_stream_t stream) {
    (void)k; (void)v; (void)beta; (void)g_cumsum; (void)w_out; (void)u_out;
    (void)bsz; (void)num_heads; (void)seqlen; (void)k_dim; (void)v_dim;
    (void)chunk_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_decode_transposed_f32(
    const float* q, const float* k, const float* v, const float* g,
    const float* beta, float* state, float* out, int32_t bsz,
    int32_t num_k_heads, int32_t num_v_heads, int32_t k_dim, int32_t v_dim,
    es_stream_t stream) {
    (void)q; (void)k; (void)v; (void)g; (void)beta; (void)state; (void)out;
    (void)bsz; (void)num_k_heads; (void)num_v_heads; (void)k_dim; (void)v_dim;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_conv_rmsnorm_piggyback_f32(
    const float* x, const float* conv_w, const float* conv_b, float* conv_state,
    const float* norm_w, float* out, const void* prefetch_ptr,
    size_t prefetch_bytes, int32_t bsz, int32_t channels, int32_t apply_silu,
    float eps, es_stream_t stream) {
    (void)x; (void)conv_w; (void)conv_b; (void)conv_state; (void)norm_w;
    (void)out; (void)prefetch_ptr; (void)prefetch_bytes; (void)bsz;
    (void)channels; (void)apply_silu; (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_subspace_project_f32(
    const float* x, const float* q, const float* ref, float* out,
    int32_t rows, int32_t dim, int32_t rank, float beta, int32_t tangential,
    float cap_ratio, es_stream_t stream) {
    (void)x; (void)q; (void)ref; (void)out; (void)rows; (void)dim;
    (void)rank; (void)beta; (void)tangential; (void)cap_ratio; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_swiglu_zshave_f32(
    const float* gate, const float* up, const float* row_scale, float* out,
    int32_t rows, int32_t cols, float default_scale, float shave_c,
    es_stream_t stream) {
    (void)gate; (void)up; (void)row_scale; (void)out; (void)rows; (void)cols;
    (void)default_scale; (void)shave_c; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_residual_steer_add_f32(
    const float* residual, const float* steer_vec, const float* row_gate,
    float* out, int32_t rows, int32_t dim, int32_t layer_idx,
    int32_t band_start, int32_t band_end, float alpha, es_stream_t stream) {
    (void)residual; (void)steer_vec; (void)row_gate; (void)out; (void)rows;
    (void)dim; (void)layer_idx; (void)band_start; (void)band_end;
    (void)alpha; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

size_t es_hist_topk_scratch_bytes(int32_t rows, int32_t n, int32_t k) {
    (void)rows; (void)n; (void)k;
    return 0;
}

es_status_t es_hist_topk_f32(
    const float* scores, float* out_vals, int32_t* out_idx, void* scratch,
    size_t scratch_bytes, int32_t rows, int32_t n, int32_t k,
    es_stream_t stream) {
    (void)scores; (void)out_vals; (void)out_idx; (void)scratch;
    (void)scratch_bytes; (void)rows; (void)n; (void)k; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gemv_shortk_subwarp_f32(
    const void* w_bf16, const void* x_bf16, float* out_f32,
    int32_t bsz, int32_t n_out, int32_t n_in, es_stream_t stream) {
    (void)w_bf16; (void)x_bf16; (void)out_f32;
    (void)bsz; (void)n_out; (void)n_in; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gemv_q4_soa_dp4a_f32(
    const uint8_t* w_qs, const void* w_d_f16, const int8_t* x_q8,
    const float* x_d_f32, float* out_f32, int32_t bsz, int32_t n_out,
    int32_t n_in, es_stream_t stream) {
    (void)w_qs; (void)w_d_f16; (void)x_q8; (void)x_d_f32; (void)out_f32;
    (void)bsz; (void)n_out; (void)n_in; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gemv_q3_soa_dp4a_f32(
    const uint32_t* w_q3, const void* w_d_f16, const int8_t* x_q8,
    const float* x_d_f32, float* out_f32, int32_t bsz, int32_t n_out,
    int32_t n_in, es_stream_t stream) {
    (void)w_q3; (void)w_d_f16; (void)x_q8; (void)x_d_f32; (void)out_f32;
    (void)bsz; (void)n_out; (void)n_in; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gemv_ternary_bf16_f32(
    const uint8_t* w_packed_2b, const float* row_scales, const void* x_bf16,
    float* out_f32, int32_t bsz, int32_t n_out, int32_t n_in,
    es_stream_t stream) {
    (void)w_packed_2b; (void)row_scales; (void)x_bf16; (void)out_f32;
    (void)bsz; (void)n_out; (void)n_in; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_bucket_sort_experts(
    const int32_t* d_expert_ids, int32_t* d_out_sorted_experts,
    int32_t* d_out_sorted_counts, int32_t* d_out_expert_offsets,
    int32_t* d_out_bucket_max, int32_t* d_out_num_active,
    int32_t num_tokens, int32_t top_k, int32_t num_experts,
    es_stream_t stream) {
    (void)d_expert_ids; (void)d_out_sorted_experts; (void)d_out_sorted_counts;
    (void)d_out_expert_offsets; (void)d_out_bucket_max; (void)d_out_num_active;
    (void)num_tokens; (void)top_k; (void)num_experts; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_lru_heat_step(
    const int32_t* d_expert_counts, float* d_heat_ema, uint8_t* d_resident_mask,
    int32_t* d_last_swap_step, int32_t* d_out_evict_id,
    int32_t* d_out_promote_id, float* d_out_swap_gain, int32_t num_experts,
    int32_t current_step, float decay, float min_gain, int32_t min_steps,
    int32_t apply_swap, es_stream_t stream) {
    (void)d_expert_counts; (void)d_heat_ema; (void)d_resident_mask;
    (void)d_last_swap_step; (void)d_out_evict_id; (void)d_out_promote_id;
    (void)d_out_swap_gain; (void)num_experts; (void)current_step;
    (void)decay; (void)min_gain; (void)min_steps; (void)apply_swap;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_mxfp4_e2m1_e8m0_decode_f32(
    const uint8_t* packed_e2m1, const uint8_t* scales_e8m0, float* out_f32,
    int32_t num_blocks, es_stream_t stream) {
    (void)packed_e2m1; (void)scales_e8m0; (void)out_f32;
    (void)num_blocks; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_decode16_f16(
    const uint8_t* packed_e2m1, const void* scales_f16, void* out_f16,
    int32_t num_elems, es_stream_t stream) {
    (void)packed_e2m1; (void)scales_f16; (void)out_f16;
    (void)num_elems; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_mxfp8_decode_bf16(
    const uint8_t* data_e4m3, const uint8_t* scales_e8m0, void* out_bf16,
    int32_t num_blocks, es_stream_t stream) {
    (void)data_e4m3; (void)scales_e8m0; (void)out_bf16;
    (void)num_blocks; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_div_cap_25_f32(
    const float* in_f32, float* out_f32, int32_t n, es_stream_t stream) {
    (void)in_f32; (void)out_f32; (void)n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_mmq_q4_soa_smem9_f32(
    const uint8_t* w_qs, const void* w_d_f16, const int8_t* x_q8,
    const float* x_d_f32, float* out_f32, int32_t bsz, int32_t n_out,
    int32_t n_in, es_stream_t stream) {
    (void)w_qs; (void)w_d_f16; (void)x_q8; (void)x_d_f32; (void)out_f32;
    (void)bsz; (void)n_out; (void)n_in; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_lattice16_unrank_i8(
    const uint64_t* ranks, const uint32_t* cdf_512, int8_t* out_i8,
    int32_t num_blocks, es_stream_t stream) {
    (void)ranks; (void)cdf_512; (void)out_i8; (void)num_blocks; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_entropy_temp_route_f32(
    const float* logits_f32, float* out_temp_f32, float* out_eff_k_f32,
    float* out_probs_f32, int32_t num_tokens, int32_t num_experts,
    float k_target, es_stream_t stream) {
    (void)logits_f32; (void)out_temp_f32; (void)out_eff_k_f32;
    (void)out_probs_f32; (void)num_tokens; (void)num_experts;
    (void)k_target; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_warp_top8_f32(
    const float* scores_f32, int32_t* out_ids_i32, float* out_weights_f32,
    int32_t num_tokens, int32_t num_experts, int32_t renorm,
    es_stream_t stream) {
    (void)scores_f32; (void)out_ids_i32; (void)out_weights_f32;
    (void)num_tokens; (void)num_experts; (void)renorm; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_quant_e2m1_branchless_u8(
    const float* in_f32, uint8_t* out_packed_u8, int32_t n,
    es_stream_t stream) {
    (void)in_f32; (void)out_packed_u8; (void)n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_neumann_inv64_f32(
    const float* a_in, float* t_out, int32_t num_mats, int32_t valid_len,
    es_stream_t stream) {
    (void)a_in; (void)t_out; (void)num_mats; (void)valid_len; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_sparse_state_snap_f32(
    const float* s_chunk_init, const float* k, const float* v_new,
    const float* g_cum, const int32_t* out_rows, float* snap_out,
    int32_t bsz, int32_t num_heads, int32_t seqlen, int32_t k_dim,
    int32_t v_dim, int32_t chunk_size, int32_t max_snaps, es_stream_t stream) {
    (void)s_chunk_init; (void)k; (void)v_new; (void)g_cum; (void)out_rows;
    (void)snap_out; (void)bsz; (void)num_heads; (void)seqlen; (void)k_dim;
    (void)v_dim; (void)chunk_size; (void)max_snaps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_tp_lamport_init_buf_bf16(
    uint16_t* peer_buf, int32_t world_size, int32_t num_elems,
    es_stream_t stream) {
    (void)peer_buf; (void)world_size; (void)num_elems; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_tp_lamport_allreduce_bf16(
    const uint16_t* in_bf16, uint16_t* out_bf16, uint16_t* const* peer_bufs,
    const int32_t* fault_flag, int32_t* fault_triggered, int32_t my_rank,
    int32_t world_size, int32_t num_elems, int32_t step, es_stream_t stream) {
    (void)in_bf16; (void)out_bf16; (void)peer_bufs; (void)fault_flag;
    (void)fault_triggered; (void)my_rank; (void)world_size; (void)num_elems;
    (void)step; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_e4m3x4_to_f32(
    const uint8_t* e4m3_in, float* f32_out, int64_t num_elems,
    float extra_scale, es_stream_t stream) {
    (void)e4m3_in; (void)f32_out; (void)num_elems; (void)extra_scale;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_page_xor_xxhash64(
    const uint8_t* page_data, uint64_t* out_hashes, uint64_t* scratch_partials,
    int32_t num_pages, uint64_t page_bytes, uint32_t layer_id,
    uint32_t head_id, uint32_t base_page_idx, uint32_t kv_tag,
    uint32_t dtype_tag, int32_t blocks_per_page, es_stream_t stream) {
    (void)page_data; (void)out_hashes; (void)scratch_partials; (void)num_pages;
    (void)page_bytes; (void)layer_id; (void)head_id; (void)base_page_idx;
    (void)kv_tag; (void)dtype_tag; (void)blocks_per_page; (void)stream;
    return ES_ERR_UNSUPPORTED;
}
