#ifndef ES_MEM_TORTURE_FAULT_INJECT_H
#define ES_MEM_TORTURE_FAULT_INJECT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum es_fi_kind {
	ES_FI_NONE = 0,
	ES_FI_MALLOC = 1,
	ES_FI_POSIX_MEMALIGN = 2,
	ES_FI_OPEN = 3,
	ES_FI_OPENAT = 4,
	ES_FI_PWRITE = 5,
	ES_FI_PWRITE_SHORT = 6,
	ES_FI_FSYNC = 7,
	ES_FI_RENAMEAT2 = 8,
	ES_FI_KIND_COUNT = 9
};

void es_fi_reset(void);
void es_fi_arm(int kind, int fail_at, int err_code);
void es_fi_disarm(void);
int es_fi_call_count(int kind);
int es_fi_triggered_count(void);
int es_fi_corrupt_free_count(void);

void *es_fi_malloc(size_t n);
void *es_fi_calloc(size_t nmemb, size_t size);
void es_fi_free(void *ptr);
int es_fi_live_allocs(void);
size_t es_fi_live_bytes(void);

int es_fi_open_fd_count(void);
int es_fi_test_open_write_sync(const char *path, const char *data, size_t len);

#ifdef __cplusplus
}
#endif

#endif
