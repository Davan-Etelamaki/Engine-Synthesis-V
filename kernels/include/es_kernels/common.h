#ifndef ES_KERNELS_COMMON_H
#define ES_KERNELS_COMMON_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Common Host Memory, Cast, DMA, L2 Persist, Green Context, and Shared Helper Kernels */

/* Live toggle for Programmatic Dependent Launch (PDL) on sm_90+ / sm_120a. */
void es_set_pdl_enabled(int en);

/* L2 cache persistence window (cudaAccessPolicyWindow) for hot weight/state residency. */
es_status_t es_set_l2_persist_window(
    void* base_ptr,
    uint64_t num_bytes,
    float hit_ratio,
    es_stream_t stream);

es_status_t es_reset_l2_persist_window(
    es_stream_t stream);

/* Zero-copy mapped pinned host memory allocation/free (Jetson Orin sm_87 unified memory). */
es_status_t es_host_alloc_mapped(
    void** host_ptr,
    void** dev_ptr,
    uint64_t bytes);

es_status_t es_host_free_mapped(
    void* host_ptr);

/* Fail-closed Linux /proc/meminfo MemAvailable query (bytes). */
es_status_t es_host_query_mem_available(
    uint64_t* out_bytes);

/* 2 MiB-aligned, read-only pre-touched, 2 GiB chunked cudaHostRegister with rollback. */
es_status_t es_host_register_chunked(
    void* host_ptr,
    uint64_t bytes,
    uint32_t flags,
    uint64_t* out_registered_chunks);

es_status_t es_host_unregister_chunked(
    void* host_ptr);

/* UVA mapped registration helper for host-resident embedding tables with rollback. */
es_status_t es_host_register_embed_uva(
    void* host_ptr,
    uint64_t bytes,
    void** out_dev_ptr);

/* Bulk GPU BF16 -> FP16 cast for raw BF16 PLE staging. */
es_status_t es_cast_bf16_to_f16(
    const void* src_bf16,
    void* dst_f16,
    int64_t n,
    es_stream_t stream);

int es_memcpy_batch_async(
    void** dsts,
    const void** srcs,
    const uint64_t* sizes,
    int count,
    int kind,
    es_stream_t stream);

int es_green_ctx_create_pair(
    int decode_sms,
    int prefill_sms,
    es_stream_t* out_decode_stream,
    es_stream_t* out_prefill_stream,
    int* out_active);

int es_green_ctx_destroy_pair(es_stream_t decode_stream, es_stream_t prefill_stream);

/* LM-Head Fused NVFP4 & Cluster-Major Readout */
es_status_t es_lmhead_nvfp4_fused_mask_top32(
    const uint8_t* x_q,
    const uint8_t* x_sf,
    const float* x_gs,
    const uint8_t* w_q,
    const uint8_t* w_sf,
    float w_gs,
    const uint32_t* grammar_mask,
    float* out_top32_vals,
    int32_t* out_top32_ids,
    float* scratch_vals,
    int32_t* scratch_ids,
    int B,
    int V,
    int K,
    int num_chunks,
    es_stream_t stream);

es_status_t es_lmhead_cluster_major_readout_f16(
    const void* x_f16,
    const void* centroids_f16,
    const int32_t* cluster_offsets,
    const int32_t* cluster_tok_ids,
    const void* w_clustered_f16,
    const uint32_t* grammar_mask,
    float* out_vals,
    int32_t* out_ids,
    int B,
    int V,
    int K,
    int num_clusters,
    int top_clusters,
    int top_k,
    es_stream_t stream);

/* Split-Vocab Sampler & CPU Exact Nucleus */
es_status_t es_split_vocab_gumbel_sample_f32(
    const float* logits,
    const uint32_t* grammar_mask,
    int32_t* out_token_ids,
    double* out_scores,
    void* scratch_buf,
    size_t scratch_bytes,
    int B,
    int V,
    float temperature,
    int top_k,
    float top_p,
    uint64_t seed,
    const uint64_t* seq_ids,
    const uint64_t* token_positions,
    es_stream_t stream);

es_status_t es_sparse_subvocab_residual_sample_f32(
    const float* p_sub,
    const float* q_sub,
    const int32_t* sub_to_full,
    int32_t* out_full_ids,
    float* out_residual_mass,
    int B,
    int M,
    uint64_t seed,
    const uint64_t* seq_ids,
    const uint64_t* token_positions,
    es_stream_t stream);

es_status_t es_cpu_simd16_argmax_f32(
    const float* logits,
    int V,
    int32_t* out_id,
    float* out_val);

es_status_t es_cpu_exact_nucleus_f32(
    const float* logits,
    int V,
    float temperature,
    int top_k,
    float top_p,
    float min_p,
    double u01,
    int32_t* out_id,
    double* out_prob);

/* Conditional Graph Switch, Three-Stream Overlap & MemOp DMA */
es_status_t es_graph_switch_verify_create(
    es_graph_switch_handle_t* out_handle,
    int32_t* d_width,
    int32_t* d_packet_tokens,
    float* d_out_scores,
    int32_t* d_executed_width);

es_status_t es_graph_switch_verify_launch(
    es_graph_switch_handle_t handle,
    const es_verify_packet_t* host_pinned_packet,
    es_stream_t stream);

es_status_t es_graph_switch_verify_destroy(es_graph_switch_handle_t handle);

es_status_t es_three_stream_overlap_step(
    float* d_main,
    float* d_aux,
    float* d_bg,
    float* d_out,
    int n,
    es_stream_t main_stream,
    es_stream_t aux_stream,
    es_stream_t bg_stream);

es_status_t es_stream_write_value32_dma(
    uint32_t* host_mapped_flag,
    uint32_t value,
    int32_t* out_used_driver_memop,
    es_stream_t stream);

es_status_t es_graph_cost_probe_us(
    es_graph_switch_handle_t handle,
    const es_verify_packet_t* host_pinned_packet,
    int iters,
    float* out_eager_us,
    float* out_graph_us,
    int32_t* out_recommend_graph,
    es_stream_t stream);

es_status_t es_graph_registry_select_profile(
    int32_t sm_major,
    int32_t sm_minor,
    int32_t sm_count,
    es_graph_registry_profile_t* out_profile);

/* Green context trio, graph flushed deps, GDN lossless codec, GQA SplitKV verify */
es_status_t es_green_ctx_create_trio(
    int32_t transfer_sms,
    int32_t aux_sms,
    int32_t coscheduled_sm_count,
    es_stream_t* out_compute_stream,
    es_stream_t* out_transfer_stream,
    es_stream_t* out_aux_stream,
    int32_t* out_active,
    int32_t* out_compute_sms,
    int32_t* out_transfer_sms,
    int32_t* out_aux_sms);

es_status_t es_green_ctx_destroy_trio(
    es_stream_t compute_stream,
    es_stream_t transfer_stream,
    es_stream_t aux_stream);

es_status_t es_graph_add_deps_flushed(
    es_graph_t graph,
    const es_graph_node_t* from_nodes,
    const es_graph_node_t* to_nodes,
    const int32_t* edge_types,
    int32_t num_deps,
    int32_t* out_flush_count);

/* Destroy any cached cuBLAS handle bound to stream before cudaStreamDestroy(stream). */
void es_cublas_release_stream(es_stream_t stream);

/* Refcounted per-(device, stream) CUDA Graph pin brackets.
 * Buffer pinned_by_graph flags clear only when active_captured_graphs hits 0. */
int es_stream_graph_pin_begin(es_stream_t stream);
int es_stream_graph_pin_end(es_stream_t stream);

/* Process-local device allocation accounting (deterministic leak oracle):
 * es_cuda_malloc_tracked/es_cuda_free_tracked wrap cudaMalloc/cudaFree and maintain
 * the live byte/count totals exposed by es_cuda_live_device_bytes/count. */
int es_cuda_malloc_tracked(void** dev_ptr, uint64_t bytes);
int es_cuda_free_tracked(void* dev_ptr);
uint64_t cuda_host_live_device_bytes(void);
uint64_t cuda_host_live_device_count(void);

/* 1-sync dual-token argmax producing 8 B (idx0, idx1) output with NaN/tie guards. */
es_status_t es_common_dual_argmax_f32(
    const float* logits0_f32,
    const float* logits1_f32,
    int32_t vocab_size,
    int32_t* out_pair_i32,
    es_stream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* ES_KERNELS_COMMON_H */
