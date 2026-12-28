#include "gpu_telemetry.h"

#include <dlfcn.h>
#include <pthread.h>
#include <stddef.h>
#include <string.h>
#include <time.h>

typedef void *es_nvml_device_t;
typedef int es_nvml_return_t;

enum {
    ES_NVML_SUCCESS = 0,
    ES_NVML_CLOCK_SM = 1,
    ES_NVML_CLOCK_MEM = 2,
    ES_NVML_TEMP_GPU = 0
};

typedef es_nvml_return_t (*fn_nvml_init_t)(void);
typedef es_nvml_return_t (*fn_nvml_shutdown_t)(void);
typedef es_nvml_return_t (*fn_nvml_get_handle_t)(unsigned int index, es_nvml_device_t *device);
typedef es_nvml_return_t (*fn_nvml_get_clock_t)(es_nvml_device_t device, int clock_type, unsigned int *clock_mhz);
typedef es_nvml_return_t (*fn_nvml_get_temp_t)(es_nvml_device_t device, int sensor_type, unsigned int *temp_c);
typedef es_nvml_return_t (*fn_nvml_get_power_t)(es_nvml_device_t device, unsigned int *power_mw);
typedef es_nvml_return_t (*fn_nvml_get_reasons_t)(es_nvml_device_t device, unsigned long long *reasons);

typedef struct es_nvml_state_t {
    int                   initialized;
    int                   available;
    int                   device_index;
    void                 *dl_handle;
    es_nvml_device_t      device;
    fn_nvml_shutdown_t    shutdown_fn;
    fn_nvml_get_clock_t   get_clock_fn;
    fn_nvml_get_temp_t    get_temp_fn;
    fn_nvml_get_power_t   get_power_fn;
    fn_nvml_get_reasons_t get_reasons_fn;
} es_nvml_state_t;

static es_nvml_state_t g_nvml;

typedef struct es_gpu_ticker_state_t {
    int            running;
    int            interval_ms;
    pthread_t      thread;
    pthread_mutex_t mu;
    int            stop_flag;
    uint32_t       sample_count;
    uint64_t       sm_clock_sum;
    uint64_t       mem_clock_sum;
    uint64_t       power_sum;
    uint32_t       max_temp_c;
    uint64_t       throttle_or;
} es_gpu_ticker_state_t;

static es_gpu_ticker_state_t g_ticker = {
    .running = 0,
    .interval_ms = 50,
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .stop_flag = 0,
};

static void *ticker_thread_fn(void *arg) {
    (void)arg;
    for (;;) {
        es_gpu_snapshot_t snap;
        if (es_gpu_telemetry_sample(&snap)) {
            pthread_mutex_lock(&g_ticker.mu);
            g_ticker.sample_count++;
            g_ticker.sm_clock_sum += snap.sm_clock_mhz;
            g_ticker.mem_clock_sum += snap.mem_clock_mhz;
            g_ticker.power_sum += snap.power_mw;
            if (snap.temp_c > g_ticker.max_temp_c) {
                g_ticker.max_temp_c = snap.temp_c;
            }
            g_ticker.throttle_or |= snap.throttle_reasons;
            int stop = g_ticker.stop_flag;
            pthread_mutex_unlock(&g_ticker.mu);
            if (stop) {
                break;
            }
        } else {
            pthread_mutex_lock(&g_ticker.mu);
            int stop = g_ticker.stop_flag;
            pthread_mutex_unlock(&g_ticker.mu);
            if (stop) {
                break;
            }
        }
        struct timespec ts;
        ts.tv_sec = g_ticker.interval_ms / 1000;
        ts.tv_nsec = (long)(g_ticker.interval_ms % 1000) * 1000000L;
        nanosleep(&ts, NULL);
    }
    return NULL;
}

int es_gpu_telemetry_ticker_start(int interval_ms) {
    if (!g_nvml.initialized) {
        (void)es_gpu_telemetry_init(0);
    }
    if (!g_nvml.available) {
        return 0;
    }
    pthread_mutex_lock(&g_ticker.mu);
    if (g_ticker.running) {
        pthread_mutex_unlock(&g_ticker.mu);
        return 1;
    }
    g_ticker.interval_ms = interval_ms > 0 ? interval_ms : 50;
    g_ticker.stop_flag = 0;
    g_ticker.sample_count = 0;
    g_ticker.sm_clock_sum = 0;
    g_ticker.mem_clock_sum = 0;
    g_ticker.power_sum = 0;
    g_ticker.max_temp_c = 0;
    g_ticker.throttle_or = 0;
    g_ticker.running = 1;
    pthread_mutex_unlock(&g_ticker.mu);

    if (pthread_create(&g_ticker.thread, NULL, ticker_thread_fn, NULL) != 0) {
        pthread_mutex_lock(&g_ticker.mu);
        g_ticker.running = 0;
        pthread_mutex_unlock(&g_ticker.mu);
        return 0;
    }
    return 1;
}

int es_gpu_telemetry_ticker_stop(es_gpu_snapshot_t *out) {
    if (!out) {
        return 0;
    }
    memset(out, 0, sizeof(*out));
    pthread_mutex_lock(&g_ticker.mu);
    if (!g_ticker.running) {
        pthread_mutex_unlock(&g_ticker.mu);
        return 0;
    }
    g_ticker.stop_flag = 1;
    pthread_mutex_unlock(&g_ticker.mu);

    pthread_join(g_ticker.thread, NULL);

    pthread_mutex_lock(&g_ticker.mu);
    g_ticker.running = 0;
    uint32_t n = g_ticker.sample_count;
    if (n > 0) {
        out->gpu_available = 1;
        out->device_index = g_nvml.device_index;
        out->sm_clock_mhz = (uint32_t)(g_ticker.sm_clock_sum / n);
        out->mem_clock_mhz = (uint32_t)(g_ticker.mem_clock_sum / n);
        out->power_mw = (uint32_t)(g_ticker.power_sum / n);
        out->temp_c = g_ticker.max_temp_c;
        out->throttle_reasons = g_ticker.throttle_or;
    }
    pthread_mutex_unlock(&g_ticker.mu);
    return n > 0 ? 1 : 0;
}

int es_gpu_telemetry_init(int device_index) {
    if (g_nvml.initialized) {
        return g_nvml.available;
    }
    memset(&g_nvml, 0, sizeof(g_nvml));
    g_nvml.initialized = 1;
    g_nvml.device_index = device_index >= 0 ? device_index : 0;

    void *lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
    if (!lib) {
        return 0;
    }

    fn_nvml_init_t init_fn = (fn_nvml_init_t)dlsym(lib, "nvmlInit_v2");
    if (!init_fn) {
        init_fn = (fn_nvml_init_t)dlsym(lib, "nvmlInit");
    }
    fn_nvml_shutdown_t shutdown_fn = (fn_nvml_shutdown_t)dlsym(lib, "nvmlShutdown");
    fn_nvml_get_handle_t get_handle_fn = (fn_nvml_get_handle_t)dlsym(lib, "nvmlDeviceGetHandleByIndex_v2");
    if (!get_handle_fn) {
        get_handle_fn = (fn_nvml_get_handle_t)dlsym(lib, "nvmlDeviceGetHandleByIndex");
    }
    fn_nvml_get_clock_t get_clock_fn = (fn_nvml_get_clock_t)dlsym(lib, "nvmlDeviceGetClockInfo");
    fn_nvml_get_temp_t get_temp_fn = (fn_nvml_get_temp_t)dlsym(lib, "nvmlDeviceGetTemperature");
    fn_nvml_get_power_t get_power_fn = (fn_nvml_get_power_t)dlsym(lib, "nvmlDeviceGetPowerUsage");
    fn_nvml_get_reasons_t get_reasons_fn = (fn_nvml_get_reasons_t)dlsym(lib, "nvmlDeviceGetCurrentClocksEventReasons");
    if (!get_reasons_fn) {
        get_reasons_fn = (fn_nvml_get_reasons_t)dlsym(lib, "nvmlDeviceGetCurrentClocksThrottleReasons");
    }

    if (!init_fn || !shutdown_fn || !get_handle_fn) {
        dlclose(lib);
        return 0;
    }

    if (init_fn() != ES_NVML_SUCCESS) {
        dlclose(lib);
        return 0;
    }

    es_nvml_device_t dev = NULL;
    if (get_handle_fn((unsigned int)g_nvml.device_index, &dev) != ES_NVML_SUCCESS || !dev) {
        shutdown_fn();
        dlclose(lib);
        return 0;
    }

    g_nvml.dl_handle = lib;
    g_nvml.device = dev;
    g_nvml.shutdown_fn = shutdown_fn;
    g_nvml.get_clock_fn = get_clock_fn;
    g_nvml.get_temp_fn = get_temp_fn;
    g_nvml.get_power_fn = get_power_fn;
    g_nvml.get_reasons_fn = get_reasons_fn;
    g_nvml.available = 1;
    return 1;
}

int es_gpu_telemetry_sample(es_gpu_snapshot_t *out) {
    if (!out) {
        return 0;
    }
    memset(out, 0, sizeof(*out));
    if (!g_nvml.initialized) {
        (void)es_gpu_telemetry_init(0);
    }
    if (!g_nvml.available || !g_nvml.device) {
        out->gpu_available = 0;
        return 0;
    }

    out->gpu_available = 1;
    out->device_index = g_nvml.device_index;

    unsigned int val = 0;
    if (g_nvml.get_clock_fn && g_nvml.get_clock_fn(g_nvml.device, ES_NVML_CLOCK_SM, &val) == ES_NVML_SUCCESS) {
        out->sm_clock_mhz = (uint32_t)val;
    }
    val = 0;
    if (g_nvml.get_clock_fn && g_nvml.get_clock_fn(g_nvml.device, ES_NVML_CLOCK_MEM, &val) == ES_NVML_SUCCESS) {
        out->mem_clock_mhz = (uint32_t)val;
    }
    val = 0;
    if (g_nvml.get_temp_fn && g_nvml.get_temp_fn(g_nvml.device, ES_NVML_TEMP_GPU, &val) == ES_NVML_SUCCESS) {
        out->temp_c = (uint32_t)val;
    }
    val = 0;
    if (g_nvml.get_power_fn && g_nvml.get_power_fn(g_nvml.device, &val) == ES_NVML_SUCCESS) {
        out->power_mw = (uint32_t)val;
    }
    unsigned long long reasons = 0;
    if (g_nvml.get_reasons_fn && g_nvml.get_reasons_fn(g_nvml.device, &reasons) == ES_NVML_SUCCESS) {
        out->throttle_reasons = (uint64_t)reasons;
    }
    return 1;
}

void es_gpu_telemetry_shutdown(void) {
    if (!g_nvml.initialized) {
        return;
    }
    if (g_nvml.available && g_nvml.shutdown_fn) {
        (void)g_nvml.shutdown_fn();
    }
    if (g_nvml.dl_handle) {
        dlclose(g_nvml.dl_handle);
    }
    memset(&g_nvml, 0, sizeof(g_nvml));
}
