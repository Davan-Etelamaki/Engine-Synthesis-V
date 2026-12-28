#include "fdr_trace.h"

#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(es_fdr_fn_record_t) == 8, "es_fdr_fn_record_t must be exactly 8 bytes");
_Static_assert(sizeof(es_fdr_meta_record_t) == 16, "es_fdr_meta_record_t must be exactly 16 bytes");

struct es_fdr_ring_t {
    uint8_t            *buf;
    uint64_t            capacity;
    atomic_uint_least64_t write_pos;
    atomic_uint_least64_t extents_bytes;
    atomic_uint_least64_t fn_count;
    atomic_uint_least64_t meta_count;
    atomic_uint_least64_t undone_count;
    atomic_uint_least64_t wrap_count;
    uint64_t            last_tsc;
    uint64_t            last_enter_tsc;
    uint32_t            last_enter_func_id;
    int                 has_last_enter;
    uint64_t            last_enter_pos;
    atomic_flag         lock;
};

static inline void fdr_lock(es_fdr_ring_t *r) {
    while (atomic_flag_test_and_set_explicit(&r->lock, memory_order_acquire)) {
    }
}

static inline void fdr_unlock(es_fdr_ring_t *r) {
    atomic_flag_clear_explicit(&r->lock, memory_order_release);
}

static inline void fdr_write_raw_locked(es_fdr_ring_t *r, const uint8_t *src, uint64_t n) {
    uint64_t pos = atomic_load_explicit(&r->write_pos, memory_order_relaxed);
    if (pos + n > r->capacity) {
        pos = 0;
        r->has_last_enter = 0;
        uint64_t wraps = atomic_load_explicit(&r->wrap_count, memory_order_relaxed);
        atomic_store_explicit(&r->wrap_count, wraps + 1, memory_order_relaxed);
    }
    memcpy(r->buf + pos, src, (size_t)n);
    pos += n;
    atomic_store_explicit(&r->write_pos, pos, memory_order_release);
    uint64_t prev_ext = atomic_load_explicit(&r->extents_bytes, memory_order_relaxed);
    if (pos > prev_ext) {
        atomic_store_explicit(&r->extents_bytes, pos, memory_order_release);
    }
}

es_fdr_ring_t *es_fdr_ring_create(uint64_t capacity_bytes) {
    if (capacity_bytes < 32 || (capacity_bytes % 8) != 0) {
        return NULL;
    }
    es_fdr_ring_t *r = (es_fdr_ring_t *)calloc(1, sizeof(*r));
    if (!r) {
        return NULL;
    }
    r->buf = (uint8_t *)calloc(1, (size_t)capacity_bytes);
    if (!r->buf) {
        free(r);
        return NULL;
    }
    r->capacity = capacity_bytes;
    atomic_init(&r->write_pos, 0);
    atomic_init(&r->extents_bytes, 0);
    atomic_init(&r->fn_count, 0);
    atomic_init(&r->meta_count, 0);
    atomic_init(&r->undone_count, 0);
    atomic_init(&r->wrap_count, 0);
    atomic_flag_clear(&r->lock);
    return r;
}

void es_fdr_ring_destroy(es_fdr_ring_t *ring) {
    if (!ring) {
        return;
    }
    free(ring->buf);
    free(ring);
}

int es_fdr_record_enter(es_fdr_ring_t *ring, uint32_t func_id, uint64_t tsc) {
    if (!ring || !ring->buf) {
        return -1;
    }
    fdr_lock(ring);
    uint64_t delta = tsc >= ring->last_tsc ? (tsc - ring->last_tsc) : 0;
    uint8_t flags = 0;
    if (delta > 0xffffULL) {
        delta = 0xffffULL;
        flags |= 1;
    }
    uint64_t pos_before = atomic_load_explicit(&ring->write_pos, memory_order_relaxed);
    if (pos_before + sizeof(es_fdr_fn_record_t) > ring->capacity) {
        pos_before = 0;
    }
    es_fdr_fn_record_t rec;
    rec.func_id = func_id;
    rec.delta_tsc_16 = (uint16_t)delta;
    rec.kind = ES_FDR_KIND_ENTER;
    rec.flags = flags;
    fdr_write_raw_locked(ring, (const uint8_t *)&rec, sizeof(rec));
    ring->last_tsc = tsc;
    ring->last_enter_tsc = tsc;
    ring->last_enter_func_id = func_id;
    ring->last_enter_pos = pos_before;
    ring->has_last_enter = 1;
    uint64_t fn_n = atomic_load_explicit(&ring->fn_count, memory_order_relaxed);
    atomic_store_explicit(&ring->fn_count, fn_n + 1, memory_order_release);
    fdr_unlock(ring);
    return 0;
}

int es_fdr_record_exit(es_fdr_ring_t *ring, uint32_t func_id, uint64_t tsc, uint64_t undo_threshold_ticks) {
    if (!ring || !ring->buf) {
        return -1;
    }
    fdr_lock(ring);
    uint64_t cur_pos = atomic_load_explicit(&ring->write_pos, memory_order_relaxed);
    if (undo_threshold_ticks > 0 && ring->has_last_enter
        && ring->last_enter_func_id == func_id
        && cur_pos == ring->last_enter_pos + sizeof(es_fdr_fn_record_t)
        && tsc >= ring->last_enter_tsc
        && (tsc - ring->last_enter_tsc) < undo_threshold_ticks) {
        // Short-call undo rewind: drop the paired ENTER record without allocating.
        atomic_store_explicit(&ring->write_pos, ring->last_enter_pos, memory_order_release);
        uint64_t fn_n = atomic_load_explicit(&ring->fn_count, memory_order_relaxed);
        if (fn_n > 0) {
            atomic_store_explicit(&ring->fn_count, fn_n - 1, memory_order_release);
        }
        uint64_t un_n = atomic_load_explicit(&ring->undone_count, memory_order_relaxed);
        atomic_store_explicit(&ring->undone_count, un_n + 1, memory_order_release);
        ring->has_last_enter = 0;
        ring->last_tsc = tsc;
        fdr_unlock(ring);
        return 1;
    }
    uint64_t delta = tsc >= ring->last_tsc ? (tsc - ring->last_tsc) : 0;
    uint8_t flags = 0;
    if (delta > 0xffffULL) {
        delta = 0xffffULL;
        flags |= 1;
    }
    es_fdr_fn_record_t rec;
    rec.func_id = func_id;
    rec.delta_tsc_16 = (uint16_t)delta;
    rec.kind = ES_FDR_KIND_EXIT;
    rec.flags = flags;
    fdr_write_raw_locked(ring, (const uint8_t *)&rec, sizeof(rec));
    ring->last_tsc = tsc;
    ring->has_last_enter = 0;
    uint64_t fn_n = atomic_load_explicit(&ring->fn_count, memory_order_relaxed);
    atomic_store_explicit(&ring->fn_count, fn_n + 1, memory_order_release);
    fdr_unlock(ring);
    return 0;
}

int es_fdr_record_meta(es_fdr_ring_t *ring, uint8_t meta_kind, uint32_t tid, uint64_t value) {
    if (!ring || !ring->buf) {
        return -1;
    }
    fdr_lock(ring);
    es_fdr_meta_record_t rec;
    rec.meta_kind = meta_kind;
    rec.reserved = 0;
    rec.payload_len = 8;
    rec.tid = tid;
    rec.value = value;
    fdr_write_raw_locked(ring, (const uint8_t *)&rec, sizeof(rec));
    ring->has_last_enter = 0;
    uint64_t mn = atomic_load_explicit(&ring->meta_count, memory_order_relaxed);
    atomic_store_explicit(&ring->meta_count, mn + 1, memory_order_release);
    fdr_unlock(ring);
    return 0;
}

int es_fdr_get_stats(const es_fdr_ring_t *ring, es_fdr_ring_stats_t *out) {
    if (!ring || !out) {
        return -1;
    }
    out->capacity_bytes = ring->capacity;
    out->extents_bytes = atomic_load_explicit(&ring->extents_bytes, memory_order_acquire);
    out->write_pos = atomic_load_explicit(&ring->write_pos, memory_order_acquire);
    out->fn_count = atomic_load_explicit(&ring->fn_count, memory_order_acquire);
    out->meta_count = atomic_load_explicit(&ring->meta_count, memory_order_acquire);
    out->undone_count = atomic_load_explicit(&ring->undone_count, memory_order_acquire);
    out->wrap_count = atomic_load_explicit(&ring->wrap_count, memory_order_acquire);
    return 0;
}

int es_fdr_read_bytes(const es_fdr_ring_t *ring, uint64_t offset, uint8_t *out_buf, uint64_t len) {
    if (!ring || !ring->buf || !out_buf) {
        return -1;
    }
    uint64_t ext = atomic_load_explicit(&ring->extents_bytes, memory_order_acquire);
    if (offset > ext || len > ext - offset || offset > ring->capacity || len > ring->capacity - offset) {
        return -2;
    }
    if (len > 0) {
        memcpy(out_buf, ring->buf + offset, (size_t)len);
    }
    return 0;
}

int es_fdr_fn_record_size(void) {
    return (int)sizeof(es_fdr_fn_record_t);
}

int es_fdr_meta_record_size(void) {
    return (int)sizeof(es_fdr_meta_record_t);
}
