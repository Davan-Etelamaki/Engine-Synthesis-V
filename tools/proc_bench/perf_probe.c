#define _GNU_SOURCE
#include "perf_probe.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/perf_event.h>
#include <signal.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static int set_cloexec(int fd) {
    int flags = fcntl(fd, F_GETFD);
    if (flags < 0) {
        return -1;
    }
    return fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
}

static long open_hw_counter(uint64_t config, pid_t pid, int group_fd, int is_leader) {
    struct perf_event_attr pe;
    memset(&pe, 0, sizeof(pe));
    pe.type = PERF_TYPE_HARDWARE;
    pe.size = (uint32_t)sizeof(pe);
    pe.config = config;
    pe.disabled = is_leader ? 1 : 0;
    pe.exclude_kernel = 1;
    pe.exclude_hv = 1;
    pe.inherit = 1;
    pe.enable_on_exec = is_leader ? 1 : 0;
    return syscall(SYS_perf_event_open, &pe, pid, -1, group_fd, PERF_FLAG_FD_CLOEXEC);
}

static uint64_t read_counter_fd(int fd) {
    if (fd < 0) {
        return 0;
    }
    uint64_t val = 0;
    ssize_t n = read(fd, &val, sizeof(val));
    if (n != (ssize_t)sizeof(val)) {
        return 0;
    }
    return val;
}

static int64_t diff_ns(const struct timespec *a, const struct timespec *b) {
    int64_t sec = (int64_t)(b->tv_sec - a->tv_sec);
    int64_t nsec = (int64_t)(b->tv_nsec - a->tv_nsec);
    return sec * 1000000000LL + nsec;
}

static int64_t tv_to_us(const struct timeval *tv) {
    return (int64_t)tv->tv_sec * 1000000LL + (int64_t)tv->tv_usec;
}

int es_perf_probe_run(char *const argv[], es_proc_sample_t *out) {
    if (!argv || !argv[0] || !out) {
        return EINVAL;
    }
    memset(out, 0, sizeof(*out));

    int err_pipe[2] = {-1, -1};
    int exec_pipe[2] = {-1, -1};
    int go_pipe[2] = {-1, -1};

    if (pipe(err_pipe) != 0) {
        out->probe_errno = errno;
        return out->probe_errno;
    }
    if (pipe(exec_pipe) != 0) {
        out->probe_errno = errno;
        close(err_pipe[0]);
        close(err_pipe[1]);
        return out->probe_errno;
    }
    if (pipe(go_pipe) != 0) {
        out->probe_errno = errno;
        close(err_pipe[0]);
        close(err_pipe[1]);
        close(exec_pipe[0]);
        close(exec_pipe[1]);
        return out->probe_errno;
    }

    (void)set_cloexec(err_pipe[0]);
    (void)set_cloexec(exec_pipe[0]);
    (void)set_cloexec(exec_pipe[1]);
    (void)set_cloexec(go_pipe[0]);
    (void)set_cloexec(go_pipe[1]);

    pid_t pid = fork();
    if (pid < 0) {
        out->probe_errno = errno;
        close(err_pipe[0]);
        close(err_pipe[1]);
        close(exec_pipe[0]);
        close(exec_pipe[1]);
        close(go_pipe[0]);
        close(go_pipe[1]);
        return out->probe_errno;
    }

    if (pid == 0) {
        close(err_pipe[0]);
        close(exec_pipe[0]);
        close(go_pipe[1]);

        char ch = 0;
        ssize_t r = 0;
        do {
            r = read(go_pipe[0], &ch, 1);
        } while (r < 0 && errno == EINTR);
        close(go_pipe[0]);

        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            (void)dup2(devnull, STDOUT_FILENO);
            if (devnull > STDERR_FILENO) {
                close(devnull);
            }
        }
        (void)dup2(err_pipe[1], STDERR_FILENO);
        close(err_pipe[1]);

        execvp(argv[0], argv);
        int e = errno;
        (void)write(exec_pipe[1], &e, sizeof(e));
        close(exec_pipe[1]);
        _exit(127);
    }

    close(err_pipe[1]);
    close(exec_pipe[1]);
    close(go_pipe[0]);

    int perf_fds[5] = {-1, -1, -1, -1, -1};
    const uint64_t perf_cfgs[5] = {
        PERF_COUNT_HW_CPU_CYCLES,
        PERF_COUNT_HW_INSTRUCTIONS,
        PERF_COUNT_HW_CACHE_REFERENCES,
        PERF_COUNT_HW_CACHE_MISSES,
        PERF_COUNT_HW_BRANCH_MISSES
    };

    long leader = open_hw_counter(perf_cfgs[0], pid, -1, 1);
    if (leader >= 0) {
        perf_fds[0] = (int)leader;
        out->hw_counters_available = 1;
        out->perf_ioctl_ok = 1;
        for (int i = 1; i < 5; i++) {
            long fd = open_hw_counter(perf_cfgs[i], pid, perf_fds[0], 0);
            if (fd >= 0) {
                perf_fds[i] = (int)fd;
            }
        }
        if (ioctl(perf_fds[0], PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP) != 0) {
            out->perf_ioctl_ok = 0;
        }
    } else {
        out->hw_counters_available = 0;
        out->perf_ioctl_ok = 0;
    }

    struct timespec ts0;
    clock_gettime(CLOCK_MONOTONIC, &ts0);

    close(go_pipe[1]);

    char drain[1024];
    for (;;) {
        ssize_t n = read(err_pipe[0], drain, sizeof(drain));
        if (n > 0) {
            int cap = ES_PERF_STDERR_CAP - 1;
            int avail = cap - out->stderr_len;
            if (avail > 0) {
                int to_copy = (int)n < avail ? (int)n : avail;
                memcpy(out->stderr_buf + out->stderr_len, drain, (size_t)to_copy);
                out->stderr_len += to_copy;
                if ((int)n > to_copy) {
                    out->stderr_truncated = 1;
                }
            } else {
                out->stderr_truncated = 1;
            }
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            break;
        }
    }
    out->stderr_buf[out->stderr_len] = '\0';
    close(err_pipe[0]);

    int status = 0;
    struct rusage ru;
    memset(&ru, 0, sizeof(ru));
    pid_t w = -1;
    do {
        w = wait4(pid, &status, 0, &ru);
    } while (w < 0 && errno == EINTR);

    struct timespec ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts1);

    int child_exec_errno = 0;
    ssize_t en = read(exec_pipe[0], &child_exec_errno, sizeof(child_exec_errno));
    close(exec_pipe[0]);
    if (en == (ssize_t)sizeof(child_exec_errno) && child_exec_errno != 0) {
        out->probe_errno = child_exec_errno;
    } else if (w < 0) {
        out->probe_errno = errno;
    }

    int64_t elapsed = diff_ns(&ts0, &ts1);
    out->wall_ns = elapsed > 0 ? elapsed : 0;
    out->utime_us = tv_to_us(&ru.ru_utime);
    out->stime_us = tv_to_us(&ru.ru_stime);
    out->max_rss_kib = (int64_t)ru.ru_maxrss;
    out->minflt = (int64_t)ru.ru_minflt;
    out->majflt = (int64_t)ru.ru_majflt;

    if (WIFEXITED(status)) {
        out->exit_code = WEXITSTATUS(status);
        out->term_signal = 0;
    } else if (WIFSIGNALED(status)) {
        out->exit_code = -1;
        out->term_signal = WTERMSIG(status);
    } else {
        out->exit_code = -1;
        out->term_signal = 0;
    }

    if (out->hw_counters_available) {
        if (ioctl(perf_fds[0], PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP) != 0) {
            out->perf_ioctl_ok = 0;
        }
        out->cycles = read_counter_fd(perf_fds[0]);
        out->instructions = read_counter_fd(perf_fds[1]);
        out->cache_refs = read_counter_fd(perf_fds[2]);
        out->cache_misses = read_counter_fd(perf_fds[3]);
        out->branch_misses = read_counter_fd(perf_fds[4]);
    }
    for (int i = 0; i < 5; i++) {
        if (perf_fds[i] >= 0) {
            close(perf_fds[i]);
        }
    }

    return out->probe_errno;
}

int es_perf_probe_spawn_pgroup(char *const argv[], int *out_pid) {
    if (!argv || !argv[0] || !out_pid) {
        return EINVAL;
    }
    *out_pid = -1;
    int exec_pipe[2] = {-1, -1};
    if (pipe(exec_pipe) != 0) {
        return errno;
    }
    (void)set_cloexec(exec_pipe[0]);
    (void)set_cloexec(exec_pipe[1]);
    pid_t pid = fork();
    if (pid < 0) {
        int e = errno;
        close(exec_pipe[0]);
        close(exec_pipe[1]);
        return e;
    }
    if (pid == 0) {
        close(exec_pipe[0]);
        (void)setpgid(0, 0);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            (void)dup2(devnull, STDOUT_FILENO);
            (void)dup2(devnull, STDERR_FILENO);
            if (devnull > STDERR_FILENO) {
                close(devnull);
            }
        }
        execvp(argv[0], argv);
        int e = errno;
        (void)write(exec_pipe[1], &e, sizeof(e));
        close(exec_pipe[1]);
        _exit(127);
    }
    (void)setpgid(pid, pid);
    close(exec_pipe[1]);
    int child_err = 0;
    ssize_t n = read(exec_pipe[0], &child_err, sizeof(child_err));
    close(exec_pipe[0]);
    if (n == (ssize_t)sizeof(child_err) && child_err != 0) {
        int st = 0;
        (void)waitpid(pid, &st, 0);
        return child_err;
    }
    *out_pid = (int)pid;
    return 0;
}

int es_perf_probe_poll_child(int pid, int *out_done, int *out_exit_code, int *out_term_sig, int64_t *out_max_rss_kib) {
    if (pid <= 0 || !out_done || !out_exit_code || !out_term_sig || !out_max_rss_kib) {
        return EINVAL;
    }
    *out_done = 0;
    int status = 0;
    struct rusage ru;
    memset(&ru, 0, sizeof(ru));
    pid_t w = wait4((pid_t)pid, &status, WNOHANG, &ru);
    if (w == 0) {
        return 0;
    }
    if (w < 0) {
        return errno;
    }
    *out_done = 1;
    *out_max_rss_kib = (int64_t)ru.ru_maxrss;
    if (WIFEXITED(status)) {
        *out_exit_code = WEXITSTATUS(status);
        *out_term_sig = 0;
    } else if (WIFSIGNALED(status)) {
        *out_exit_code = -1;
        *out_term_sig = WTERMSIG(status);
    } else {
        *out_exit_code = -1;
        *out_term_sig = 0;
    }
    return 0;
}

int es_perf_probe_kill_pgroup(int pid, int grace_ms) {
    if (pid <= 0) {
        return EINVAL;
    }
    (void)kill(-(pid_t)pid, SIGTERM);
    int waited = 0;
    int step = 20;
    while (waited < grace_ms) {
        int st = 0;
        pid_t w = waitpid((pid_t)pid, &st, WNOHANG);
        if (w == (pid_t)pid || w < 0) {
            return 0;
        }
        struct timespec ts;
        ts.tv_sec = 0;
        ts.tv_nsec = (long)step * 1000000L;
        nanosleep(&ts, NULL);
        waited += step;
    }
    (void)kill(-(pid_t)pid, SIGKILL);
    int st = 0;
    (void)waitpid((pid_t)pid, &st, WNOHANG);
    return 0;
}

uint64_t es_perf_probe_burn(uint64_t iters) {
    volatile uint64_t acc = 0x9e3779b97f4a7c15ULL;
    for (uint64_t i = 0; i < iters; i++) {
        uint64_t x = acc ^ (i * 0xbf58476d1ce4e5b9ULL);
        x ^= x >> 30;
        x *= 0x94d049bb133111ebULL;
        acc = x ^ (x >> 31);
    }
    return acc;
}
