#ifndef ES_PROC_BENCH_GPU_TELEMETRY_H
#define ES_PROC_BENCH_GPU_TELEMETRY_H

#include <stdint.h>

typedef struct es_gpu_snapshot_t {
    int      gpu_available;
    int      device_index;
    uint32_t sm_clock_mhz;
    uint32_t mem_clock_mhz;
    uint32_t temp_c;
    uint32_t power_mw;
    uint64_t throttle_reasons;
} es_gpu_snapshot_t;

int es_gpu_telemetry_init(int device_index);
int es_gpu_telemetry_sample(es_gpu_snapshot_t *out);
int es_gpu_telemetry_ticker_start(int interval_ms);
int es_gpu_telemetry_ticker_stop(es_gpu_snapshot_t *out);
void es_gpu_telemetry_shutdown(void);

#endif
