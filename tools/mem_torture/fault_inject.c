#define _GNU_SOURCE
#include "fault_inject.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>

#define ES_FI_HDR_MAGIC ((size_t)0x45534649414c4c4fULL)

struct es_fi_hdr {
	size_t magic;
	size_t size;
};

static int g_fi_arm_kind = ES_FI_NONE;
static int g_fi_fail_at = 0;
static int g_fi_err_code = 0;
static int g_fi_calls[ES_FI_KIND_COUNT];
static int g_fi_triggered = 0;
static int g_fi_in_hook = 0;
static int g_fi_fail_next_pwrite = 0;
static int g_fi_corrupt_frees = 0;
static int g_fi_live_allocs = 0;
static size_t g_fi_live_bytes = 0;

extern int __real_open(const char *path, int flags, ...);
extern int __real_openat(int dirfd, const char *path, int flags, ...);
extern ssize_t __real_pwrite(int fd, const void *buf, size_t count, off_t offset);
extern int __real_fsync(int fd);
extern int __real_posix_memalign(void **memptr, size_t alignment, size_t size);
extern int __real_renameat2(int olddirfd, const char *oldpath, int newdirfd, const char *newpath, unsigned int flags);

static int es_fi_should_fail(int kind) {
	if (kind <= ES_FI_NONE || kind >= ES_FI_KIND_COUNT) {
		return 0;
	}
	g_fi_calls[kind]++;
	if (g_fi_arm_kind == kind && g_fi_fail_at > 0 && g_fi_calls[kind] == g_fi_fail_at) {
		g_fi_triggered++;
		return 1;
	}
	return 0;
}

void es_fi_reset(void) {
	g_fi_arm_kind = ES_FI_NONE;
	g_fi_fail_at = 0;
	g_fi_err_code = 0;
	g_fi_triggered = 0;
	g_fi_fail_next_pwrite = 0;
	memset(g_fi_calls, 0, sizeof(g_fi_calls));
}

void es_fi_arm(int kind, int fail_at, int err_code) {
	es_fi_reset();
	if (kind > ES_FI_NONE && kind < ES_FI_KIND_COUNT && fail_at > 0) {
		g_fi_arm_kind = kind;
		g_fi_fail_at = fail_at;
		g_fi_err_code = err_code;
	}
}

void es_fi_disarm(void) {
	g_fi_arm_kind = ES_FI_NONE;
	g_fi_fail_at = 0;
	g_fi_err_code = 0;
	g_fi_fail_next_pwrite = 0;
}

int es_fi_call_count(int kind) {
	if (kind <= ES_FI_NONE || kind >= ES_FI_KIND_COUNT) {
		return 0;
	}
	return g_fi_calls[kind];
}

int es_fi_triggered_count(void) {
	return g_fi_triggered;
}

int es_fi_corrupt_free_count(void) {
	return g_fi_corrupt_frees;
}

void *es_fi_malloc(size_t n) {
	if (es_fi_should_fail(ES_FI_MALLOC)) {
		errno = g_fi_err_code ? g_fi_err_code : ENOMEM;
		return NULL;
	}
	if (n > SIZE_MAX - sizeof(struct es_fi_hdr)) {
		errno = ENOMEM;
		return NULL;
	}
	struct es_fi_hdr *hdr = (struct es_fi_hdr *)malloc(sizeof(struct es_fi_hdr) + n);
	if (hdr == NULL) {
		return NULL;
	}
	hdr->magic = ES_FI_HDR_MAGIC;
	hdr->size = n;
	g_fi_live_allocs++;
	g_fi_live_bytes += n;
	return (void *)(hdr + 1);
}

void *es_fi_calloc(size_t nmemb, size_t size) {
	if (nmemb != 0 && size > SIZE_MAX / nmemb) {
		errno = ENOMEM;
		return NULL;
	}
	size_t total = nmemb * size;
	void *p = es_fi_malloc(total);
	if (p != NULL && total > 0) {
		memset(p, 0, total);
	}
	return p;
}

void es_fi_free(void *ptr) {
	if (ptr == NULL) {
		return;
	}
	struct es_fi_hdr *hdr = ((struct es_fi_hdr *)ptr) - 1;
	if (hdr->magic != ES_FI_HDR_MAGIC) {
		g_fi_corrupt_frees++;
		return;
	}
	hdr->magic = 0;
	if (g_fi_live_allocs > 0) {
		g_fi_live_allocs--;
	}
	if (g_fi_live_bytes >= hdr->size) {
		g_fi_live_bytes -= hdr->size;
	} else {
		g_fi_live_bytes = 0;
	}
	free(hdr);
}

int es_fi_live_allocs(void) {
	return g_fi_live_allocs;
}

size_t es_fi_live_bytes(void) {
	return g_fi_live_bytes;
}

int es_fi_open_fd_count(void) {
	g_fi_in_hook = 1;
	DIR *dir = opendir("/proc/self/fd");
	if (dir == NULL) {
		g_fi_in_hook = 0;
		return -1;
	}
	int count = 0;
	struct dirent *ent = NULL;
	while ((ent = readdir(dir)) != NULL) {
		if (ent->d_name[0] == '.') {
			continue;
		}
		count++;
	}
	closedir(dir);
	g_fi_in_hook = 0;
	/* Subtract the directory stream fd itself while it was open. */
	return count > 0 ? count - 1 : 0;
}

int __wrap_open(const char *path, int flags, ...) {
	mode_t mode = 0;
	int needs_mode = (flags & O_CREAT) != 0;
#ifdef O_TMPFILE
	if ((flags & O_TMPFILE) == O_TMPFILE) {
		needs_mode = 1;
	}
#endif
	if (needs_mode) {
		va_list ap;
		va_start(ap, flags);
		mode = (mode_t)va_arg(ap, int);
		va_end(ap);
	}
	if (!g_fi_in_hook && es_fi_should_fail(ES_FI_OPEN)) {
		errno = g_fi_err_code ? g_fi_err_code : EMFILE;
		return -1;
	}
	if (needs_mode) {
		return __real_open(path, flags, mode);
	}
	return __real_open(path, flags);
}

int __wrap_openat(int dirfd, const char *path, int flags, ...) {
	mode_t mode = 0;
	int needs_mode = (flags & O_CREAT) != 0;
#ifdef O_TMPFILE
	if ((flags & O_TMPFILE) == O_TMPFILE) {
		needs_mode = 1;
	}
#endif
	if (needs_mode) {
		va_list ap;
		va_start(ap, flags);
		mode = (mode_t)va_arg(ap, int);
		va_end(ap);
	}
	if (!g_fi_in_hook && es_fi_should_fail(ES_FI_OPENAT)) {
		errno = g_fi_err_code ? g_fi_err_code : EMFILE;
		return -1;
	}
	if (needs_mode) {
		return __real_openat(dirfd, path, flags, mode);
	}
	return __real_openat(dirfd, path, flags);
}

ssize_t __wrap_pwrite(int fd, const void *buf, size_t count, off_t offset) {
	if (!g_fi_in_hook) {
		if (g_fi_fail_next_pwrite) {
			g_fi_fail_next_pwrite = 0;
			errno = g_fi_err_code ? g_fi_err_code : ENOSPC;
			return -1;
		}
		if (es_fi_should_fail(ES_FI_PWRITE)) {
			errno = g_fi_err_code ? g_fi_err_code : ENOSPC;
			return -1;
		}
		if (es_fi_should_fail(ES_FI_PWRITE_SHORT)) {
			size_t half = count > 1 ? count / 2 : 0;
			g_fi_fail_next_pwrite = 1;
			if (half == 0) {
				errno = g_fi_err_code ? g_fi_err_code : ENOSPC;
				return -1;
			}
			return __real_pwrite(fd, buf, half, offset);
		}
	}
	return __real_pwrite(fd, buf, count, offset);
}

int __wrap_fsync(int fd) {
	if (!g_fi_in_hook && es_fi_should_fail(ES_FI_FSYNC)) {
		errno = g_fi_err_code ? g_fi_err_code : EIO;
		return -1;
	}
	return __real_fsync(fd);
}

int __wrap_posix_memalign(void **memptr, size_t alignment, size_t size) {
	if (!g_fi_in_hook && es_fi_should_fail(ES_FI_POSIX_MEMALIGN)) {
		if (memptr != NULL) {
			*memptr = NULL;
		}
		return g_fi_err_code ? g_fi_err_code : ENOMEM;
	}
	return __real_posix_memalign(memptr, alignment, size);
}

int __wrap_renameat2(int olddirfd, const char *oldpath, int newdirfd, const char *newpath, unsigned int flags) {
	if (!g_fi_in_hook && es_fi_should_fail(ES_FI_RENAMEAT2)) {
		errno = g_fi_err_code ? g_fi_err_code : EIO;
		return -1;
	}
	return __real_renameat2(olddirfd, oldpath, newdirfd, newpath, flags);
}

int es_fi_test_open_write_sync(const char *path, const char *data, size_t len) {
	int fd = open(path, O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
	if (fd < 0) {
		return -1;
	}
	size_t off = 0;
	while (off < len) {
		ssize_t nw = pwrite(fd, data + off, len - off, (off_t)off);
		if (nw <= 0) {
			close(fd);
			unlink(path);
			return -2;
		}
		off += (size_t)nw;
	}
	if (fsync(fd) != 0) {
		close(fd);
		unlink(path);
		return -3;
	}
	if (close(fd) != 0) {
		unlink(path);
		return -4;
	}
	return 0;
}
