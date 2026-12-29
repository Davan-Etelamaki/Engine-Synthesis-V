#ifndef ES_KERNELS_TYPES_H
#define ES_KERNELS_TYPES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque CUDA handles (pointer-sized ABI match to cudaStream_t, cudaEvent_t,
 * cudaGraph_t, cudaGraphNode_t, and graph-switch verify handle; zero raw void*). */
typedef struct es_stream_st* es_stream_t;
typedef struct es_event_st* es_event_t;
typedef struct es_graph_st* es_graph_t;
typedef struct es_graph_node_st* es_graph_node_t;
typedef struct es_graph_switch_handle_st* es_graph_switch_handle_t;

/* Status codes returned by all kernel entry points (0 = success). */
typedef enum {
    ES_OK = 0,
    ES_ERR_INVALID_ARG = 1,
    ES_ERR_CUDA = 2,
    ES_ERR_UNSUPPORTED = 3
} es_status_t;

/* Fixed-address device descriptor for bucketed CUDA-graph replay. */
typedef struct EsGraphDesc {
    int32_t active_rows;       /* Actual live rows <= bucket_rows */
    int32_t bucket_rows;       /* Captured graph bucket (e.g. 8, 32, 64) */
    int32_t max_seq_pages;     /* Stride of block_table in pages */
    int32_t extra_tokens;      /* New tokens appended in this pass */
    int32_t* d_cache_seqlens;  /* [bucket_rows] device int32 */
    int32_t* d_block_table;    /* [bucket_rows * max_seq_pages] device int32 */
    int32_t* d_row_ids;        /* [bucket_rows] device int32 */
} EsGraphDesc;

#if !defined(__CUDACC__)
typedef struct es_verify_packet_t {
    int32_t width;        /* 2, 4, or 8 */
    int32_t seq_id;
    int32_t base_pos;
    int32_t flags;
    int32_t draft_ids[8];
} es_verify_packet_t;

typedef struct es_graph_registry_profile_t {
    int32_t sm_arch;              /* e.g. 120, 90, 89, 86, 80 */
    int32_t max_graph_batch;      /* cliff-aware max captured batch */
    int32_t supports_pdl;         /* 1 on sm_90+ */
    int32_t supports_cond_switch; /* 1 on CUDA 12.4+/13.1+ */
    int32_t verify_buckets[3];    /* {2, 4, 8} */
    int32_t l2_persist_mib;       /* SKU L2 persist cap in MiB */
} es_graph_registry_profile_t;

typedef struct es_kv_sku_tuning_plan_t {
    int32_t decode_wave_target;   /* max(192, sms * 4) */
    int32_t l2_arena_mib;         /* per-SKU L2 arena MiB */
    int32_t prompt_rows;          /* dynamic PROMPT_ROWS (32 / 64 / 128) */
    int32_t swa_4warp_smem_bytes; /* static smem bytes (<= 38144) */
    int32_t num_graph_buckets;
    int32_t graph_buckets[10];
} es_kv_sku_tuning_plan_t;
#else
typedef struct es_verify_packet_t es_verify_packet_t;
typedef struct es_graph_registry_profile_t es_graph_registry_profile_t;
typedef struct es_kv_sku_tuning_plan_t es_kv_sku_tuning_plan_t;
#endif

#ifdef __cplusplus
}
#endif

#endif /* ES_KERNELS_TYPES_H */
