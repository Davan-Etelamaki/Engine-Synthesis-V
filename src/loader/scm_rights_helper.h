#ifndef ES_SCM_RIGHTS_HELPER_H
#define ES_SCM_RIGHTS_HELPER_H

#include <stdint.h>

static inline int es_set_recv_timeout_ms(int fd, int timeout_ms);
static inline int es_check_peer_uid(int fd);
static inline int es_is_fuse_fs(const char* path);
static inline int es_unix_listen(const char* path);
static inline int es_unix_connect(const char* path);
static inline int es_unix_accept(int listen_fd);
static inline int es_scm_send_fd(int sock_fd, const uint8_t* payload, int payload_len, int pass_fd);
static inline int es_scm_recv_fd(int sock_fd, uint8_t* out_payload, int max_payload, int* out_fd);

#if !defined(V3CACHE_NATIVE_INTERFACE) || defined(V3CACHE_NATIVE_OWNER)
#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <sys/vfs.h>
#include <unistd.h>

static inline int es_set_recv_timeout_ms(int fd, int timeout_ms) {
    if (fd < 0 || timeout_ms <= 0) return -1;
    struct timeval tv;
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    return setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
}

static inline int es_check_peer_uid(int fd) {
#ifdef __linux__
    if (fd < 0) return -1;
    struct ucred cred;
    socklen_t len = sizeof(cred);
    if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &len) != 0) return -1;
    return (cred.uid == geteuid()) ? 0 : -EACCES;
#else
    (void)fd;
    return -ENOSYS;
#endif
}

static inline int es_is_fuse_fs(const char* path) {
    if (!path || !path[0]) return 0;
    struct statfs st;
    if (statfs(path, &st) != 0) return 0;
    return ((unsigned long)st.f_type == 0x65735546UL) ? 1 : 0;
}

static inline int es_unix_listen(const char* path) {
    if (!path || !path[0]) return -1;
    int sock_type = SOCK_STREAM;
#ifdef SOCK_CLOEXEC
    sock_type |= SOCK_CLOEXEC;
#endif
    int fd = socket(AF_UNIX, sock_type, 0);
    if (fd < 0) return -1;
#ifndef SOCK_CLOEXEC
    if (fcntl(fd, F_SETFD, FD_CLOEXEC) != 0) {
        close(fd);
        return -1;
    }
#endif
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(path) >= sizeof(addr.sun_path)) {
        close(fd);
        return -2;
    }
    strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
    unlink(path);
    mode_t old_umask = umask(0077);
    int bind_rc = bind(fd, (struct sockaddr*)&addr, sizeof(addr));
    umask(old_umask);
    if (bind_rc != 0) {
        close(fd);
        return -3;
    }
    if (chmod(path, 0600) != 0) {
        close(fd);
        unlink(path);
        return -5;
    }
    if (listen(fd, 16) != 0) {
        close(fd);
        unlink(path);
        return -4;
    }
    return fd;
}

static inline int es_unix_connect(const char* path) {
    if (!path || !path[0]) return -1;
    int sock_type = SOCK_STREAM;
#ifdef SOCK_CLOEXEC
    sock_type |= SOCK_CLOEXEC;
#endif
    int fd = socket(AF_UNIX, sock_type, 0);
    if (fd < 0) return -1;
#ifndef SOCK_CLOEXEC
    if (fcntl(fd, F_SETFD, FD_CLOEXEC) != 0) {
        close(fd);
        return -1;
    }
#endif
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(path) >= sizeof(addr.sun_path)) {
        close(fd);
        return -2;
    }
    strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
    if (connect(fd, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -3;
    }
    return fd;
}

static inline int es_unix_accept(int listen_fd) {
    for (;;) {
#if defined(__linux__) && defined(SOCK_CLOEXEC) && defined(_GNU_SOURCE)
        int cfd = accept4(listen_fd, NULL, NULL, SOCK_CLOEXEC);
        if (cfd >= 0) return cfd;
#else
        int cfd = accept(listen_fd, NULL, NULL);
        if (cfd >= 0) {
            if (fcntl(cfd, F_SETFD, FD_CLOEXEC) != 0) {
                close(cfd);
                return -1;
            }
            return cfd;
        }
#endif
        if (errno == EINTR) continue;
        return -1;
    }
}

static inline int es_scm_send_fd(int sock_fd, const uint8_t* payload, int payload_len, int pass_fd) {
    if (sock_fd < 0 || pass_fd < 0 || !payload || payload_len <= 0) return -1;
    struct iovec iov;
    iov.iov_base = (void*)payload;
    iov.iov_len = (size_t)payload_len;

    union {
        char buf[CMSG_SPACE(sizeof(int))];
        struct cmsghdr align;
    } u;
    memset(&u, 0, sizeof(u));

    struct msghdr msg;
    memset(&msg, 0, sizeof(msg));
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = u.buf;
    msg.msg_controllen = sizeof(u.buf);

    struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(cmsg), &pass_fd, sizeof(int));

    ssize_t sent;
    do {
        errno = 0;
        sent = sendmsg(sock_fd, &msg, MSG_NOSIGNAL);
    } while (sent < 0 && errno == EINTR);
    if (sent == (ssize_t)payload_len) return 0;
    if (sent >= 0) return -EIO;
    return -(errno ? errno : 2);
}

static inline int es_scm_recv_fd(int sock_fd, uint8_t* out_payload, int max_payload, int* out_fd) {
    if (out_fd) *out_fd = -1;
    if (sock_fd < 0 || !out_payload || max_payload <= 0 || !out_fd) return -1;
    struct iovec iov;
    iov.iov_base = (void*)out_payload;
    iov.iov_len = (size_t)max_payload;

    union {
        char buf[CMSG_SPACE(sizeof(int))];
        struct cmsghdr align;
    } u;
    memset(&u, 0, sizeof(u));

    struct msghdr msg;
    memset(&msg, 0, sizeof(msg));
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = u.buf;
    msg.msg_controllen = sizeof(u.buf);

    ssize_t n;
    int recv_flags = 0;
#ifdef MSG_CMSG_CLOEXEC
    recv_flags |= MSG_CMSG_CLOEXEC;
#endif
    do {
        errno = 0;
        n = recvmsg(sock_fd, &msg, recv_flags);
    } while (n < 0 && errno == EINTR);
    if (n < 0) return -(errno ? errno : 2);

    int first_fd = -1;
    for (struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg); cmsg != NULL; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
        if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
            if (cmsg->cmsg_len < CMSG_LEN(sizeof(int))) {
                continue;
            }
            size_t data_bytes = (size_t)cmsg->cmsg_len - (size_t)CMSG_LEN(0);
            size_t nfds = data_bytes / sizeof(int);
            const unsigned char* data = CMSG_DATA(cmsg);
            for (size_t i = 0; i < nfds; i++) {
                int fd = -1;
                memcpy(&fd, data + i * sizeof(int), sizeof(int));
                if (fd < 0) continue;
                if (n > 0 && first_fd < 0 && !(msg.msg_flags & MSG_CTRUNC)) {
#ifndef MSG_CMSG_CLOEXEC
                    if (fcntl(fd, F_SETFD, FD_CLOEXEC) != 0) {
                        close(fd);
                        continue;
                    }
#endif
                    first_fd = fd;
                } else {
                    close(fd);
                }
            }
        }
    }
    if (msg.msg_flags & MSG_CTRUNC) {
        if (first_fd >= 0) close(first_fd);
        *out_fd = -1;
        return -EMSGSIZE;
    }
    if (n == 0) {
        *out_fd = -1;
        return 0;
    }
    *out_fd = first_fd;
    return (int)n;
}
#endif /* !defined(V3CACHE_NATIVE_INTERFACE) || defined(V3CACHE_NATIVE_OWNER) */

#endif
