#ifndef ES_PROC_BENCH_FDR_TRACE_H
#define ES_PROC_BENCH_FDR_TRACE_H

#include <stdint.h>

#define ES_FDR_KIND_ENTER     0
#define ES_FDR_KIND_EXIT      1
#define ES_FDR_KIND_TAIL_EXIT 2

#define ES_FDR_META_TSC_BASE  1
#define ES_FDR_META_EXTENTS   2
#define ES_FDR_META_CUSTOM    3

typedef struct es_fdr_fn_record_t {
    uint32_t func_id;
    uint16_t delta_tsc_16;
    uint8_t  kind;
    uint8_t  flags;
} es_fdr_fn_record_t;

typedef struct es_fdr_meta_record_t {
    uint8_t  meta_kind;
    uint8_t  reserved;
    uint16_t payload_len;
    uint32_t tid;
    uint64_t value;
} es_fdr_meta_record_t;

typedef struct es_fdr_ring_stats_t {
    uint64_t capacity_bytes;
    uint64_t extents_bytes;
    uint64_t write_pos;
    uint64_t fn_count;
    uint64_t meta_count;
    uint64_t undone_count;
    uint64_t wrap_count;
} es_fdr_ring_stats_t;

typedef struct es_fdr_ring_t es_fdr_ring_t;

es_fdr_ring_t *es_fdr_ring_create(uint64_t capacity_bytes);
void es_fdr_ring_destroy(es_fdr_ring_t *ring);
int es_fdr_record_enter(es_fdr_ring_t *ring, uint32_t func_id, uint64_t tsc);
int es_fdr_record_exit(es_fdr_ring_t *ring, uint32_t func_id, uint64_t tsc, uint64_t undo_threshold_ticks);
int es_fdr_record_meta(es_fdr_ring_t *ring, uint8_t meta_kind, uint32_t tid, uint64_t value);
int es_fdr_get_stats(const es_fdr_ring_t *ring, es_fdr_ring_stats_t *out);
int es_fdr_read_bytes(const es_fdr_ring_t *ring, uint64_t offset, uint8_t *out_buf, uint64_t len);
int es_fdr_fn_record_size(void);
int es_fdr_meta_record_size(void);

#endif
