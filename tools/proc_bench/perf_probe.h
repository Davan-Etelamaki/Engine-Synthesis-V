#ifndef ES_PROC_BENCH_PERF_PROBE_H
#define ES_PROC_BENCH_PERF_PROBE_H

#include <stdint.h>

#define ES_PERF_STDERR_CAP 4096

typedef struct es_proc_sample_t {
    int64_t  wall_ns;
    int64_t  utime_us;
    int64_t  stime_us;
    int64_t  max_rss_kib;
    int64_t  minflt;
    int64_t  majflt;
    uint64_t cycles;
    uint64_t instructions;
    uint64_t cache_refs;
    uint64_t cache_misses;
    uint64_t branch_misses;
    int      exit_code;
    int      term_signal;
    int      hw_counters_available;
    int      probe_errno;
    int      stderr_len;
    int      stderr_truncated;
    char     stderr_buf[ES_PERF_STDERR_CAP];
} es_proc_sample_t;

int es_perf_probe_run(char *const argv[], es_proc_sample_t *out);
uint64_t es_perf_probe_burn(uint64_t iters);

#endif
